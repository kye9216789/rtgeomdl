use crate::basis::{basis_funs_into, find_span, Side};
use crate::error::NurbsError;
use crate::fitting::normalize_data;
use crate::knot::{generate_uniform, greville_abscissae, validate_knot_vector};
use crate::linalg::{
    relative_gap, solve_dense_llt, solve_dense_lu, solve_dense_qr_lstsq,
    solve_sparse_spd_multi_rhs, surface_fairness_energy_and_grad, surface_fairness_lower_triplets,
    symmetric_eigen_dense, LinalgPar, SmoothRun, SpanTransform, SparseSymbolicPlan,
};
use crate::param::{dist, dot, norm, safe_unit_vec};
use crate::surface::{NurbsSurface, SurfaceProjectionOptions};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceInitMode {
    Auto,
    Plane,
    Cylinder,
    Sphere,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScatteredReparamMode {
    None,
    Pdm,
    Tdm,
    Sdm,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScatteredSurfaceFitOptions {
    pub init_mode: SurfaceInitMode,
    pub smoothing_lambda: f64,
    pub reparam: ScatteredReparamMode,
    pub max_iter: usize,
    pub tol: f64,
}

impl Default for ScatteredSurfaceFitOptions {
    fn default() -> Self {
        Self {
            init_mode: SurfaceInitMode::Auto,
            smoothing_lambda: 0.0,
            reparam: ScatteredReparamMode::Sdm,
            max_iter: 20,
            tol: 1e-10,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScatteredSurfaceFitResult {
    pub surface: NurbsSurface,
    pub params_u: Vec<f64>,
    pub params_v: Vec<f64>,
    pub max_error: f64,
    pub rms_error: f64,
    pub iterations: usize,
    pub converged: bool,
}

const DIRECT_ACCUM_MAX_ELEMS: usize = 4_000_000;
const FALLBACK_TRIPLET_CAP: usize = 2_000_000;
const LM_INIT_DAMPING: f64 = 1e-4;
const LM_MIN_DAMPING: f64 = 1e-14;
const LM_MAX_DAMPING: f64 = 1e8;
const LM_MAX_TRIALS: usize = 12;
const MAX_CENTER_NORM_RATIO: f64 = 1e5;

#[inline]
fn safe_span_positive(lo: f64, hi: f64) -> bool {
    let span = hi - lo;
    if span.is_finite() {
        span > 0.0
    } else {
        let half = 0.5 * hi - 0.5 * lo;
        half.is_finite() && half > 0.0
    }
}

#[inline]
fn safe_norm_ratio(val: f64, lo: f64, hi: f64) -> Option<f64> {
    let span = hi - lo;
    if span.is_finite() {
        if span <= 0.0 {
            return None;
        }
        Some(((val - lo) / span).clamp(0.0, 1.0))
    } else {
        let half = 0.5 * hi - 0.5 * lo;
        if !half.is_finite() || half <= 0.0 {
            return None;
        }
        Some(((0.5 * val - 0.5 * lo) / half).clamp(0.0, 1.0))
    }
}

#[inline]
fn safe_dom_tol(lo: f64, hi: f64) -> f64 {
    let span = hi - lo;
    if span.is_finite() {
        1e-12 * span
    } else {
        2e-12 * (0.5 * hi - 0.5 * lo)
    }
}

#[inline]
pub(super) fn interp_domain(lo: f64, hi: f64, t: f64) -> f64 {
    let tc = t.clamp(0.0, 1.0);
    let span = hi - lo;
    let val = if span.is_finite() {
        lo + tc * span
    } else {
        (1.0 - tc) * lo + tc * hi
    };
    val.clamp(lo, hi)
}

#[inline]
fn point_weight_at(weights: Option<&[f64]>, k: usize) -> f64 {
    weights.map_or(1.0, |ws| ws[k])
}

fn try_vec_zero(len: usize, reason: &'static str) -> Result<Vec<f64>, NurbsError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| NurbsError::InvalidRange { reason })?;
    v.resize(len, 0.0_f64);
    Ok(v)
}

pub(super) fn validate_scattered_options(opts: &ScatteredSurfaceFitOptions) -> Result<(), NurbsError> {
    if !opts.smoothing_lambda.is_finite() || opts.smoothing_lambda < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "smoothing_lambda must be finite and non-negative",
        });
    }
    if !opts.tol.is_finite() || opts.tol < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "tol must be finite and non-negative",
        });
    }
    Ok(())
}

pub(crate) fn resolve_surface_fit_knots(
    degree_u: usize,
    degree_v: usize,
    num_ctrlpts_u: usize,
    num_ctrlpts_v: usize,
    knots_u: Option<&[f64]>,
    knots_v: Option<&[f64]>,
    init_params: Option<(&[f64], &[f64])>,
) -> Result<(Vec<f64>, Vec<f64>), NurbsError> {
    if degree_u == 0 || num_ctrlpts_u <= degree_u {
        return Err(NurbsError::InvalidDegree {
            degree: degree_u,
            num_ctrlpts: num_ctrlpts_u,
        });
    }
    if degree_v == 0 || num_ctrlpts_v <= degree_v {
        return Err(NurbsError::InvalidDegree {
            degree: degree_v,
            num_ctrlpts: num_ctrlpts_v,
        });
    }
    let ku = match knots_u {
        Some(k) => {
            validate_knot_vector(k, degree_u, num_ctrlpts_u, false, true)?;
            k.to_vec()
        }
        None => {
            let mut k = generate_uniform(degree_u, num_ctrlpts_u)?;
            if let Some((us, _)) = init_params {
                let (lo, hi) = finite_minmax(us, "params_u")?;
                if !safe_span_positive(lo, hi) {
                    return Err(NurbsError::InvalidParameters {
                        reason: "init_params params_u must have strictly positive span",
                    });
                }
                for t in &mut k {
                    *t = interp_domain(lo, hi, *t);
                }
            }
            k
        }
    };
    let kv = match knots_v {
        Some(k) => {
            validate_knot_vector(k, degree_v, num_ctrlpts_v, false, true)?;
            k.to_vec()
        }
        None => {
            let mut k = generate_uniform(degree_v, num_ctrlpts_v)?;
            if let Some((_, vs)) = init_params {
                let (lo, hi) = finite_minmax(vs, "params_v")?;
                if !safe_span_positive(lo, hi) {
                    return Err(NurbsError::InvalidParameters {
                        reason: "init_params params_v must have strictly positive span",
                    });
                }
                for t in &mut k {
                    *t = interp_domain(lo, hi, *t);
                }
            }
            k
        }
    };
    Ok((ku, kv))
}

fn finite_minmax(vals: &[f64], context: &'static str) -> Result<(f64, f64), NurbsError> {
    if vals.is_empty() {
        return Err(NurbsError::EmptyControlPoints);
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for (idx, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context,
                index: idx,
                value: v,
            });
        }
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    Ok((lo, hi))
}

fn map_linear_to_domain_active(
    vals: &[f64],
    weights: Option<&[f64]>,
    dom_min: f64,
    dom_max: f64,
    min_span: f64,
) -> Option<Vec<f64>> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for (k, &v) in vals.iter().enumerate() {
        if point_weight_at(weights, k) <= 0.0 {
            continue;
        }
        if !v.is_finite() {
            return None;
        }
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        return None;
    }
    let src_span = hi - lo;
    if !src_span.is_finite() || src_span <= min_span {
        return None;
    }
    let mut out = Vec::with_capacity(vals.len());
    for &v in vals {
        let t = if v.is_finite() {
            ((v - lo) / src_span).clamp(0.0, 1.0)
        } else {
            0.5
        };
        out.push(interp_domain(dom_min, dom_max, t));
    }
    Some(out)
}

fn unwrap_angles_largest_gap_active(angles: &[f64], weights: Option<&[f64]>) -> Option<Vec<f64>> {
    let mut sorted = Vec::with_capacity(angles.len());
    for (k, &a) in angles.iter().enumerate() {
        if point_weight_at(weights, k) > 0.0 {
            if !a.is_finite() {
                return None;
            }
            sorted.push(a);
        }
    }
    if sorted.len() < 2 {
        return None;
    }
    sorted.sort_by(f64::total_cmp);
    let n_act = sorted.len();
    let mut max_gap = -1.0_f64;
    let mut cut = 0.0_f64;
    for i in 0..n_act {
        let a = sorted[i];
        let b = if i + 1 < n_act {
            sorted[i + 1]
        } else {
            sorted[0] + TAU
        };
        let gap = b - a;
        if gap > max_gap {
            max_gap = gap;
            cut = a + 0.5 * gap;
        }
    }
    if cut > PI {
        cut -= TAU;
    }
    let mut unwrapped = Vec::with_capacity(angles.len());
    for &a in angles {
        if !a.is_finite() {
            unwrapped.push(0.0);
            continue;
        }
        let mut shifted = a - cut;
        while shifted < 0.0 {
            shifted += TAU;
        }
        while shifted >= TAU {
            shifted -= TAU;
        }
        unwrapped.push(shifted);
    }
    Some(unwrapped)
}

fn cross3(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn canonicalize_sign(v: &mut [f64]) {
    for &x in v.iter() {
        if x.abs() >= 1e-12 {
            if x < 0.0 {
                for slot in v.iter_mut() {
                    *slot = -*slot;
                }
            }
            return;
        }
    }
}

pub(super) struct WeightedNormalizedData {
    pub(super) points: Vec<f64>,
    pub(super) center: Vec<f64>,
    pub(super) scale: f64,
    active_indices: Vec<usize>,
    has_zero_weights: bool,
}

impl WeightedNormalizedData {
    pub(super) fn unscale_ctrlpts(&self, ctrlpts: &mut [f64], dim: usize) {
        for pt in ctrlpts.chunks_exact_mut(dim) {
            for (d, slot) in pt.iter_mut().enumerate().take(dim) {
                *slot = *slot * self.scale + self.center[d];
            }
        }
    }
}

pub(super) fn normalize_weighted_points(
    points: &[f64],
    dim: usize,
    weights: Option<&[f64]>,
) -> Result<WeightedNormalizedData, NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if points.is_empty() {
        return Err(NurbsError::EmptyControlPoints);
    }
    if points.len() % dim != 0 {
        return Err(NurbsError::InvalidParameters {
            reason: "points length must be a multiple of dim",
        });
    }
    for (idx, &v) in points.iter().enumerate() {
        if !v.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "points",
                index: idx,
                value: v,
            });
        }
    }
    let m = points.len() / dim;
    let Some(ws) = weights else {
        let nd = normalize_data(points, dim)?;
        return Ok(WeightedNormalizedData {
            points: nd.points,
            center: nd.center,
            scale: nd.scale,
            active_indices: (0..m).collect(),
            has_zero_weights: false,
        });
    };
    let mut active_indices = Vec::with_capacity(m);
    let mut active_pts = Vec::with_capacity(points.len());
    for (k, &w) in ws.iter().enumerate() {
        if w > 0.0 {
            active_indices.push(k);
            active_pts.extend_from_slice(&points[k * dim..(k + 1) * dim]);
        }
    }
    if active_indices.is_empty() {
        return Err(NurbsError::InvalidParameters {
            reason: "point_weights must contain at least one positive weight",
        });
    }
    let has_zero_weights = active_indices.len() < m;
    let nd_active = normalize_data(&active_pts, dim)?;
    let mut norm_all = vec![0.0_f64; points.len()];
    for (pos, &k) in active_indices.iter().enumerate() {
        norm_all[k * dim..(k + 1) * dim]
            .copy_from_slice(&nd_active.points[pos * dim..(pos + 1) * dim]);
    }
    if has_zero_weights {
        for (k, &w) in ws.iter().enumerate() {
            if w == 0.0 {
                let src = &points[k * dim..(k + 1) * dim];
                let dst = &mut norm_all[k * dim..(k + 1) * dim];
                for d in 0..dim {
                    let s = (src[d] - nd_active.center[d]) / nd_active.scale;
                    dst[d] = if s.is_finite() { s } else { 0.0 };
                }
            }
        }
    }
    Ok(WeightedNormalizedData {
        points: norm_all,
        center: nd_active.center,
        scale: nd_active.scale,
        active_indices,
        has_zero_weights,
    })
}

pub(super) fn weighted_max_rms(dists: &[f64], weights: Option<&[f64]>) -> (f64, f64) {
    let mut max_d = 0.0_f64;
    let mut w_sum = 0.0_f64;
    for (k, &d) in dists.iter().enumerate() {
        let w = point_weight_at(weights, k);
        if w <= 0.0 {
            continue;
        }
        if d > max_d {
            max_d = d;
        }
        w_sum += w;
    }
    if max_d == 0.0 || w_sum == 0.0 {
        return (0.0, 0.0);
    }
    let mut sum_sq = 0.0_f64;
    for (k, &d) in dists.iter().enumerate() {
        let w = point_weight_at(weights, k);
        if w <= 0.0 {
            continue;
        }
        let r = d / max_d;
        sum_sq += w * r * r;
    }
    (max_d, max_d * (sum_sq / w_sum).sqrt())
}

struct PcaFrame {
    mean: Vec<f64>,
    evecs: Vec<f64>,
}

struct BasisRows2d {
    spans_u: Vec<usize>,
    spans_v: Vec<usize>,
    vals_u: Vec<f64>,
    vals_v: Vec<f64>,
}

struct ProjectedObjective {
    params_u: Vec<f64>,
    params_v: Vec<f64>,
    cost: f64,
    dists: Vec<f64>,
}

fn leading_cov_eigenvector(
    centered: &[f64],
    m: usize,
    dim: usize,
    weights: Option<&[f64]>,
) -> Result<Option<Vec<f64>>, NurbsError> {
    let mut max_r = 0.0_f64;
    let mut w_sum = 0.0_f64;
    for k in 0..m {
        let w = point_weight_at(weights, k);
        if w <= 0.0 {
            continue;
        }
        w_sum += w;
        let r = norm(&centered[k * dim..(k + 1) * dim]);
        if r > max_r {
            max_r = r;
        }
    }
    if max_r == 0.0 || !max_r.is_finite() || w_sum <= 0.0 {
        return Ok(None);
    }
    let inv_w = 1.0 / w_sum;
    let mut cov = vec![0.0_f64; dim * dim];
    for k in 0..m {
        let w = point_weight_at(weights, k);
        if w <= 0.0 {
            continue;
        }
        let wk = w * inv_w;
        let pt = &centered[k * dim..(k + 1) * dim];
        for a in 0..dim {
            let da = pt[a] / max_r;
            let w_da = wk * da;
            for b in 0..=a {
                cov[a * dim + b] += w_da * (pt[b] / max_r);
            }
        }
    }
    for a in 0..dim {
        for b in 0..=a {
            cov[b * dim + a] = cov[a * dim + b];
        }
    }
    let (_, evecs) = symmetric_eigen_dense(&cov, dim, LinalgPar::Seq)?;
    let mut v = vec![0.0_f64; dim];
    for d in 0..dim {
        v[d] = evecs[d * dim + (dim - 1)];
    }
    let mut u = vec![0.0_f64; dim];
    if safe_unit_vec(&v, &mut u).is_none() {
        return Ok(None);
    }
    canonicalize_sign(&mut u);
    Ok(Some(u))
}

fn pca_frame(
    norm_pts: &[f64],
    m: usize,
    dim: usize,
    weights: Option<&[f64]>,
) -> Result<PcaFrame, NurbsError> {
    let mut mean = vec![0.0_f64; dim];
    let mut w_sum = 0.0_f64;
    for k in 0..m {
        let w = point_weight_at(weights, k);
        if w <= 0.0 {
            continue;
        }
        w_sum += w;
        let pt = &norm_pts[k * dim..(k + 1) * dim];
        for d in 0..dim {
            mean[d] += w * pt[d];
        }
    }
    if w_sum <= 0.0 {
        return Err(NurbsError::InvalidParameters {
            reason: "point_weights must contain at least one positive weight",
        });
    }
    let inv_w = 1.0 / w_sum;
    for v in &mut mean {
        *v *= inv_w;
    }

    let mut centered = vec![0.0_f64; m * dim];
    for k in 0..m {
        if point_weight_at(weights, k) <= 0.0 {
            continue;
        }
        let src = &norm_pts[k * dim..(k + 1) * dim];
        let dst = &mut centered[k * dim..(k + 1) * dim];
        for d in 0..dim {
            dst[d] = src[d] - mean[d];
        }
    }

    let mut basis_desc: Vec<Vec<f64>> = Vec::with_capacity(dim);
    let mut work = centered;
    for _ in 0..dim {
        let cand = leading_cov_eigenvector(&work, m, dim, weights)?;
        let mut next_vec = match cand {
            Some(mut v) => {
                for prev in &basis_desc {
                    let p = dot(&v, prev);
                    for d in 0..dim {
                        v[d] -= p * prev[d];
                    }
                }
                let mut u = vec![0.0_f64; dim];
                if safe_unit_vec(&v, &mut u).is_some() {
                    canonicalize_sign(&mut u);
                    Some(u)
                } else {
                    None
                }
            }
            None => None,
        };
        if next_vec.is_none() {
            if dim == 3 && basis_desc.len() == 2 {
                let a = [basis_desc[0][0], basis_desc[0][1], basis_desc[0][2]];
                let b = [basis_desc[1][0], basis_desc[1][1], basis_desc[1][2]];
                let c = cross3(&a, &b);
                let mut u = [0.0_f64; 3];
                if safe_unit_vec(&c, &mut u).is_some() {
                    canonicalize_sign(&mut u);
                    next_vec = Some(u.to_vec());
                }
            }
            if next_vec.is_none() {
                for axis in 0..dim {
                    let mut e = vec![0.0_f64; dim];
                    e[axis] = 1.0;
                    for prev in &basis_desc {
                        let p = dot(&e, prev);
                        for d in 0..dim {
                            e[d] -= p * prev[d];
                        }
                    }
                    let mut u = vec![0.0_f64; dim];
                    if safe_unit_vec(&e, &mut u).is_some() {
                        canonicalize_sign(&mut u);
                        next_vec = Some(u);
                        break;
                    }
                }
            }
        }
        let v = next_vec.ok_or(NurbsError::InvalidParameters {
            reason: "failed to construct orthonormal PCA frame",
        })?;
        for k in 0..m {
            if point_weight_at(weights, k) <= 0.0 {
                continue;
            }
            let row = &mut work[k * dim..(k + 1) * dim];
            let p = dot(row, &v);
            for d in 0..dim {
                row[d] -= p * v[d];
            }
        }
        basis_desc.push(v);
    }

    let mut evecs = vec![0.0_f64; dim * dim];
    for col in 0..dim {
        let src = &basis_desc[dim - 1 - col];
        for row in 0..dim {
            evecs[row * dim + col] = src[row];
        }
    }
    Ok(PcaFrame { mean, evecs })
}

#[allow(clippy::too_many_arguments)]
fn parameterize_plane(
    norm_pts: &[f64],
    m: usize,
    dim: usize,
    weights: Option<&[f64]>,
    mean: &[f64],
    evecs: &[f64],
    u_dom: (f64, f64),
    v_dom: (f64, f64),
) -> Option<(Vec<f64>, Vec<f64>)> {
    if dim < 2 {
        return None;
    }
    let col_u = dim - 1;
    let col_v = dim - 2;
    let mut s_vals = Vec::with_capacity(m);
    let mut t_vals = Vec::with_capacity(m);
    let mut v1_max_abs = 0.0_f64;
    for d in 0..dim {
        v1_max_abs = v1_max_abs.max(evecs[d * dim + col_u].abs());
    }
    let mut s_lo = f64::INFINITY;
    let mut s_hi = f64::NEG_INFINITY;
    for k in 0..m {
        let pt = &norm_pts[k * dim..(k + 1) * dim];
        let mut s = 0.0_f64;
        let mut t = 0.0_f64;
        for d in 0..dim {
            let delta = pt[d] - mean[d];
            s += delta * evecs[d * dim + col_u];
            t += delta * evecs[d * dim + col_v];
        }
        if point_weight_at(weights, k) > 0.0 {
            s_lo = s_lo.min(s);
            s_hi = s_hi.max(s);
        }
        s_vals.push(s);
        t_vals.push(t);
    }
    let s_span = s_hi - s_lo;
    if !s_span.is_finite() || s_span <= 1e-14 {
        return None;
    }
    let leak = (1.0 - v1_max_abs).max(0.0).sqrt();
    let t_min_span = 16.0 * f64::EPSILON * s_span * leak;
    let us = map_linear_to_domain_active(&s_vals, weights, u_dom.0, u_dom.1, 1e-14)?;
    let vs = map_linear_to_domain_active(&t_vals, weights, v_dom.0, v_dom.1, t_min_span)?;
    Some((us, vs))
}

fn fit_circle_center_2d(xs: &[f64], ys: &[f64], weights: Option<&[f64]>) -> Option<(f64, f64)> {
    let mut ata = [0.0_f64; 9];
    let mut atb = [0.0_f64; 3];
    for (k, (&x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
        let w = point_weight_at(weights, k);
        if w <= 0.0 {
            continue;
        }
        let row = [2.0 * x, 2.0 * y, 1.0];
        let rhs = x * x + y * y;
        for r in 0..3 {
            atb[r] += w * row[r] * rhs;
            for c in 0..3 {
                ata[r * 3 + c] += w * row[r] * row[c];
            }
        }
    }
    let sol = solve_dense_lu(&ata, 3, &atb, 1, LinalgPar::Seq).ok()?;
    let (cx, cy) = (sol[0], sol[1]);
    if !cx.is_finite() || !cy.is_finite() || cx.hypot(cy) > MAX_CENTER_NORM_RATIO {
        return None;
    }
    let mut r_sum = 0.0_f64;
    let mut w_sum = 0.0_f64;
    let mut min_r = f64::INFINITY;
    for (k, (&x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
        let w = point_weight_at(weights, k);
        if w <= 0.0 {
            continue;
        }
        let r = (x - cx).hypot(y - cy);
        if !r.is_finite() {
            return None;
        }
        r_sum += w * r;
        w_sum += w;
        min_r = min_r.min(r);
    }
    if w_sum <= 0.0 {
        return None;
    }
    let mean_r = r_sum / w_sum;
    if !mean_r.is_finite() || mean_r <= 1e-10 || min_r < 0.25 * mean_r {
        return None;
    }
    let mut var_r = 0.0_f64;
    for (k, (&x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
        let w = point_weight_at(weights, k);
        if w <= 0.0 {
            continue;
        }
        let dr = (x - cx).hypot(y - cy) - mean_r;
        var_r += w * dr * dr;
    }
    let cv = (var_r / w_sum).sqrt() / mean_r;
    if !cv.is_finite() || cv >= 0.35 {
        return None;
    }
    Some((cx, cy))
}

#[allow(clippy::too_many_arguments)]
fn parameterize_cylinder(
    norm_pts: &[f64],
    m: usize,
    weights: Option<&[f64]>,
    mean: &[f64],
    evecs: &[f64],
    u_dom: (f64, f64),
    v_dom: (f64, f64),
) -> Option<(Vec<f64>, Vec<f64>)> {
    let axes: [[f64; 3]; 3] = [
        [evecs[0], evecs[3], evecs[6]],
        [evecs[1], evecs[4], evecs[7]],
        [evecs[2], evecs[5], evecs[8]],
    ];
    let mut best_score = f64::INFINITY;
    let mut best_params: Option<(Vec<f64>, Vec<f64>)> = None;

    for a_idx in 0..3 {
        let axis = axes[a_idx];
        let b_axis = axes[(a_idx + 1) % 3];
        let mut c_axis = cross3(&axis, &b_axis);
        let cn = norm(&c_axis);
        if cn <= 1e-12 {
            continue;
        }
        for v in &mut c_axis {
            *v /= cn;
        }
        let mut xs = Vec::with_capacity(m);
        let mut ys = Vec::with_capacity(m);
        let mut zs = Vec::with_capacity(m);
        for pt in norm_pts.chunks_exact(3) {
            let d = [pt[0] - mean[0], pt[1] - mean[1], pt[2] - mean[2]];
            xs.push(dot(&d, &b_axis));
            ys.push(dot(&d, &c_axis));
            zs.push(dot(&d, &axis));
        }
        let Some(vs) = map_linear_to_domain_active(&zs, weights, v_dom.0, v_dom.1, 1e-14) else {
            continue;
        };
        let (cx, cy) = fit_circle_center_2d(&xs, &ys, weights).unwrap_or((0.0, 0.0));
        let mut r_sum = 0.0_f64;
        let mut w_sum = 0.0_f64;
        let mut min_r = f64::INFINITY;
        let mut angles = Vec::with_capacity(m);
        for (k, (&x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
            let dx = x - cx;
            let dy = y - cy;
            let r = dx.hypot(dy);
            if point_weight_at(weights, k) > 0.0 {
                let w = point_weight_at(weights, k);
                r_sum += w * r;
                w_sum += w;
                min_r = min_r.min(r);
            }
            angles.push(dy.atan2(dx));
        }
        if w_sum <= 0.0 {
            continue;
        }
        let mean_r = r_sum / w_sum;
        if !mean_r.is_finite() || mean_r <= 1e-10 || min_r < 0.1 * mean_r {
            continue;
        }
        let mut var_r = 0.0_f64;
        for (k, (&x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
            let w = point_weight_at(weights, k);
            if w <= 0.0 {
                continue;
            }
            let dr = (x - cx).hypot(y - cy) - mean_r;
            var_r += w * dr * dr;
        }
        let cv = (var_r / w_sum).sqrt() / mean_r;
        let Some(unwrapped) = unwrap_angles_largest_gap_active(&angles, weights) else {
            continue;
        };
        let Some(us) = map_linear_to_domain_active(&unwrapped, weights, u_dom.0, u_dom.1, 1e-14)
        else {
            continue;
        };
        if cv < best_score {
            best_score = cv;
            best_params = Some((us, vs));
        }
    }
    best_params
}

fn fit_sphere_center_3d(
    norm_pts: &[f64],
    weights: Option<&[f64]>,
    mean: &[f64],
) -> Option<[f64; 3]> {
    let mut ata = [0.0_f64; 16];
    let mut atb = [0.0_f64; 4];
    for (k, pt) in norm_pts.chunks_exact(3).enumerate() {
        let w = point_weight_at(weights, k);
        if w <= 0.0 {
            continue;
        }
        let x = pt[0] - mean[0];
        let y = pt[1] - mean[1];
        let z = pt[2] - mean[2];
        let row = [2.0 * x, 2.0 * y, 2.0 * z, 1.0];
        let rhs = x * x + y * y + z * z;
        for r in 0..4 {
            atb[r] += w * row[r] * rhs;
            for c in 0..4 {
                ata[r * 4 + c] += w * row[r] * row[c];
            }
        }
    }
    let sol = solve_dense_lu(&ata, 4, &atb, 1, LinalgPar::Seq).ok()?;
    let c = [sol[0], sol[1], sol[2]];
    if !c.iter().all(|v| v.is_finite()) || norm(&c) > MAX_CENTER_NORM_RATIO {
        return None;
    }
    let center = [mean[0] + c[0], mean[1] + c[1], mean[2] + c[2]];
    let mut r_sum = 0.0_f64;
    let mut w_sum = 0.0_f64;
    let mut min_r = f64::INFINITY;
    for (k, pt) in norm_pts.chunks_exact(3).enumerate() {
        let w = point_weight_at(weights, k);
        if w <= 0.0 {
            continue;
        }
        let d = [pt[0] - center[0], pt[1] - center[1], pt[2] - center[2]];
        let r = norm(&d);
        if !r.is_finite() {
            return None;
        }
        r_sum += w * r;
        w_sum += w;
        min_r = min_r.min(r);
    }
    if w_sum <= 0.0 {
        return None;
    }
    let mean_r = r_sum / w_sum;
    if !mean_r.is_finite() || mean_r <= 1e-10 || min_r < 0.25 * mean_r {
        return None;
    }
    let mut var_r = 0.0_f64;
    for (k, pt) in norm_pts.chunks_exact(3).enumerate() {
        let w = point_weight_at(weights, k);
        if w <= 0.0 {
            continue;
        }
        let d = [pt[0] - center[0], pt[1] - center[1], pt[2] - center[2]];
        let dr = norm(&d) - mean_r;
        var_r += w * dr * dr;
    }
    let cv = (var_r / w_sum).sqrt() / mean_r;
    if !cv.is_finite() || cv >= 0.35 {
        return None;
    }
    Some(center)
}

#[allow(clippy::too_many_arguments)]
fn parameterize_sphere(
    norm_pts: &[f64],
    m: usize,
    weights: Option<&[f64]>,
    mean: &[f64],
    evecs: &[f64],
    u_dom: (f64, f64),
    v_dom: (f64, f64),
) -> Option<(Vec<f64>, Vec<f64>)> {
    let center = fit_sphere_center_3d(norm_pts, weights, mean)?;
    let mut dirs = Vec::with_capacity(m);
    let mut mean_dir = [0.0_f64; 3];
    let mut w_sum = 0.0_f64;
    for (k, pt) in norm_pts.chunks_exact(3).enumerate() {
        let d = [pt[0] - center[0], pt[1] - center[1], pt[2] - center[2]];
        let mut u = [0.0_f64; 3];
        let w = point_weight_at(weights, k);
        if safe_unit_vec(&d, &mut u).is_none() {
            if w > 0.0 {
                return None;
            }
            dirs.push([1.0, 0.0, 0.0]);
            continue;
        }
        if w > 0.0 {
            for c in 0..3 {
                mean_dir[c] += w * u[c];
            }
            w_sum += w;
        }
        dirs.push(u);
    }
    if w_sum <= 0.0 {
        return None;
    }
    let inv_w = 1.0 / w_sum;
    for v in &mut mean_dir {
        *v *= inv_w;
    }
    let axes: [[f64; 3]; 3] = [
        [evecs[0], evecs[3], evecs[6]],
        [evecs[1], evecs[4], evecs[7]],
        [evecs[2], evecs[5], evecs[8]],
    ];
    let mean_dir_norm = norm(&mean_dir);
    let mut ez = axes[0];
    if mean_dir_norm > 0.1 {
        let mut best_dot = f64::INFINITY;
        for ax in &axes {
            let d = dot(ax, &mean_dir).abs();
            if d < best_dot {
                best_dot = d;
                ez = *ax;
            }
        }
    }
    let mut ex = [0.0_f64; 3];
    let ex_raw = if mean_dir_norm > 0.1 {
        let proj = dot(&mean_dir, &ez);
        [
            mean_dir[0] - proj * ez[0],
            mean_dir[1] - proj * ez[1],
            mean_dir[2] - proj * ez[2],
        ]
    } else {
        let cand = axes[2];
        let proj = dot(&cand, &ez);
        [
            cand[0] - proj * ez[0],
            cand[1] - proj * ez[1],
            cand[2] - proj * ez[2],
        ]
    };
    if safe_unit_vec(&ex_raw, &mut ex).is_none() {
        let fallback = if ez[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let proj = dot(&fallback, &ez);
        let ortho = [
            fallback[0] - proj * ez[0],
            fallback[1] - proj * ez[1],
            fallback[2] - proj * ez[2],
        ];
        safe_unit_vec(&ortho, &mut ex)?;
    }
    let mut ey = cross3(&ez, &ex);
    let eyn = norm(&ey);
    if eyn <= 1e-12 {
        return None;
    }
    for v in &mut ey {
        *v /= eyn;
    }

    let mut az = Vec::with_capacity(m);
    let mut el = Vec::with_capacity(m);
    for u in &dirs {
        let x = dot(u, &ex);
        let y = dot(u, &ey);
        let z = dot(u, &ez).clamp(-1.0, 1.0);
        az.push(y.atan2(x));
        el.push(z.asin().clamp(-FRAC_PI_2, FRAC_PI_2));
    }
    let unwrapped = unwrap_angles_largest_gap_active(&az, weights)?;
    let us = map_linear_to_domain_active(&unwrapped, weights, u_dom.0, u_dom.1, 1e-14)?;
    let vs = map_linear_to_domain_active(&el, weights, v_dom.0, v_dom.1, 1e-14)?;
    Some((us, vs))
}

#[allow(clippy::too_many_arguments)]
fn eval_basis_rows_2d(
    us: &[f64],
    vs: &[f64],
    knots_u: &[f64],
    knots_v: &[f64],
    degree_u: usize,
    degree_v: usize,
    nu: usize,
    nv: usize,
) -> Result<BasisRows2d, NurbsError> {
    let m = us.len();
    let p1 = degree_u + 1;
    let q1 = degree_v + 1;
    let vals_u_len = m.checked_mul(p1).ok_or(NurbsError::InvalidRange {
        reason: "basis row buffer overflows usize",
    })?;
    let vals_v_len = m.checked_mul(q1).ok_or(NurbsError::InvalidRange {
        reason: "basis row buffer overflows usize",
    })?;
    let mut spans_u = Vec::with_capacity(m);
    let mut spans_v = Vec::with_capacity(m);
    let mut vals_u = try_vec_zero(vals_u_len, "basis row buffer exceeds available memory")?;
    let mut vals_v = try_vec_zero(vals_v_len, "basis row buffer exceeds available memory")?;
    let mut left_u = vec![0.0_f64; p1];
    let mut right_u = vec![0.0_f64; p1];
    let mut left_v = vec![0.0_f64; q1];
    let mut right_v = vec![0.0_f64; q1];
    let n_u = nu - 1;
    let n_v = nv - 1;
    for k in 0..m {
        let su = find_span(n_u, degree_u, us[k], knots_u)?;
        let sv = find_span(n_v, degree_v, vs[k], knots_v).map_err(NurbsError::on_v_axis)?;
        spans_u.push(su);
        spans_v.push(sv);
        basis_funs_into(
            su,
            us[k],
            degree_u,
            knots_u,
            &mut vals_u[k * p1..(k + 1) * p1],
            &mut left_u,
            &mut right_u,
        )?;
        basis_funs_into(
            sv,
            vs[k],
            degree_v,
            knots_v,
            &mut vals_v[k * q1..(k + 1) * q1],
            &mut left_v,
            &mut right_v,
        )?;
    }
    Ok(BasisRows2d {
        spans_u,
        spans_v,
        vals_u,
        vals_v,
    })
}

const MIN_BASIS_SUPPORT: f64 = 1e-4;

pub(crate) struct FairnessNullspace {
    basis: Vec<Vec<f64>>,
    anchors: Vec<usize>,
    physical_lambda: f64,
    connected: bool,
}

type KnotBlock = (usize, usize, Vec<(f64, usize)>);

fn collect_knot_blocks(knots: &[f64], degree: usize, n_ctrl: usize) -> Option<Vec<KnotBlock>> {
    let mut blocks = Vec::new();
    let mut block_start = 0usize;
    let mut creases = Vec::new();
    let mut i = degree + 1;
    while i < n_ctrl {
        let val = knots[i];
        let mut mult = 1usize;
        while i + mult < n_ctrl && knots[i + mult] == val {
            mult += 1;
        }
        if mult > degree + 1 {
            return None;
        }
        if mult == degree + 1 {
            if i > block_start {
                blocks.push((block_start, i, std::mem::take(&mut creases)));
            }
            block_start = i;
        } else if mult == degree {
            creases.push((val, i));
        }
        i += mult;
    }
    if n_ctrl > block_start {
        blocks.push((block_start, n_ctrl, creases));
    }
    if blocks.is_empty() {
        None
    } else {
        Some(blocks)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_affine_nullspace(
    knots_u: &[f64],
    knots_v: &[f64],
    degree_u: usize,
    degree_v: usize,
    nu: usize,
    nv: usize,
    fairness: &[(usize, usize, f64)],
    physical_lambda: f64,
    panels: [&[SpanTransform]; 2],
) -> Option<FairnessNullspace> {
    const MAX_NULLSPACE_DIM: usize = 512;
    let n_total = nu.checked_mul(nv)?;
    if n_total == 0 {
        return None;
    }
    let blocks_u = collect_knot_blocks(knots_u, degree_u, nu)?;
    let blocks_v = collect_knot_blocks(knots_v, degree_v, nv)?;
    let mut k_est = 0usize;
    for (u_lo, u_hi, u_creases) in &blocks_u {
        let u_len = u_hi - u_lo;
        for (v_lo, v_hi, v_creases) in &blocks_v {
            let v_len = v_hi - v_lo;
            k_est = k_est.checked_add(1)?;
            if degree_u >= 2 && u_len >= 2 {
                k_est = k_est.checked_add(1 + u_creases.len())?;
            }
            if degree_v >= 2 && v_len >= 2 {
                k_est = k_est.checked_add(1 + v_creases.len())?;
            }
        }
    }
    if k_est == 0 || k_est >= n_total || k_est > MAX_NULLSPACE_DIM {
        return None;
    }
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(k_est);
    for (u_lo, u_hi, u_creases) in &blocks_u {
        for (v_lo, v_hi, v_creases) in &blocks_v {
            let mut c_const = vec![0.0_f64; n_total];
            for i in *u_lo..*u_hi {
                let row_off = i * nv;
                for j in *v_lo..*v_hi {
                    c_const[row_off + j] = 1.0;
                }
            }
            cols.push(c_const);
            // Unit ramps on successive crease intervals remain independent
            // even when a terminal interval is much shorter than its neighbor.
            for (axis, start, end, creases, knots, degree) in [
                (true, *u_lo, *u_hi, u_creases, knots_u, degree_u),
                (false, *v_lo, *v_hi, v_creases, knots_v, degree_v),
            ] {
                if degree < 2 || end - start < 2 {
                    continue;
                }
                // Normalize before averaging to preserve sub-ulp offsets of
                // interior Greville points. Include the exterior knots of
                // unclamped patches so the endpoint ramps stay affine.
                let mut lo = knots[start];
                for hi in creases.iter().map(|x| x.0).chain([knots[end + degree]]) {
                    let local = knots[start..=end + degree]
                        .iter()
                        .map(|&t| safe_norm_ratio(t, lo, hi))
                        .collect::<Option<Vec<_>>>()?;
                    let ramp = greville_abscissae(degree, &local).ok()?;
                    let mut col = vec![0.0; n_total];
                    for i in *u_lo..*u_hi {
                        for j in *v_lo..*v_hi {
                            col[i * nv + j] = ramp[if axis { i } else { j } - start];
                        }
                    }
                    cols.push(col);
                    lo = hi;
                }
            }
        }
    }

    if panels.iter().any(|axis| !axis.is_empty()) {
        for col in &mut cols {
            transform_panel_controls(col, 1, nv, degree_u, degree_v, panels, false);
        }
    }
    let k_null = cols.len();
    for j in 0..k_null {
        for _ in 0..2 {
            for prev in 0..j {
                let p = dot(&cols[j], &cols[prev]);
                let (left, right) = cols.split_at_mut(j);
                let prev_col = &left[prev];
                for (dst, &pv) in right[0].iter_mut().zip(prev_col.iter()) {
                    *dst -= p * pv;
                }
            }
        }
        let nrm = norm(&cols[j]);
        if !nrm.is_finite() || nrm <= 1e-12 {
            return None;
        }
        for v in &mut cols[j] {
            *v /= nrm;
        }
    }

    let mut fair_diags = vec![0.0_f64; n_total];
    for &(r, c, v) in fairness {
        if r == c && r < n_total {
            fair_diags[r] += v;
        }
    }
    let fair_diag = fair_diags.iter().copied().fold(0.0_f64, f64::max);
    if fair_diag > 0.0 {
        for col in &cols {
            let (_, e_col) = surface_fairness_energy_and_grad(col, 1, fairness);
            let max_res = e_col.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            if !max_res.is_finite() || max_res > 1e-7 * fair_diag {
                return None;
            }
        }
    }

    let mut work = cols.clone();
    let mut is_anchor = vec![false; n_total];
    let mut anchors = Vec::with_capacity(k_null);
    for j in 0..k_null {
        let mut max_abs = 0.0_f64;
        for (r, &anchored) in is_anchor.iter().enumerate() {
            if !anchored {
                max_abs = max_abs.max(work[j][r].abs());
            }
        }
        if !max_abs.is_finite() || max_abs <= 1e-12 {
            return None;
        }
        let thresh = 0.5 * max_abs;
        let mut best_r = usize::MAX;
        let mut best_diag = -1.0_f64;
        let mut best_abs = 0.0_f64;
        for (r, &anchored) in is_anchor.iter().enumerate() {
            if anchored {
                continue;
            }
            let av = work[j][r].abs();
            if av >= thresh {
                let fd = fair_diags[r];
                if fd > best_diag || (fd == best_diag && av > best_abs) {
                    best_diag = fd;
                    best_abs = av;
                    best_r = r;
                }
            }
        }
        if best_r == usize::MAX {
            return None;
        }
        is_anchor[best_r] = true;
        anchors.push(best_r);
        let piv = work[j][best_r];
        for col_idx in (j + 1)..k_null {
            let factor = work[col_idx][best_r] / piv;
            if factor != 0.0 {
                for (r, &anchored) in is_anchor.iter().enumerate() {
                    if !anchored {
                        let wj_r = work[j][r];
                        work[col_idx][r] -= factor * wj_r;
                    }
                }
            }
        }
    }
    Some(FairnessNullspace {
        basis: cols,
        anchors,
        physical_lambda,
        connected: blocks_u.len() == 1 && blocks_v.len() == 1,
    })
}

fn project_out_affine_basis(
    vec_nd: &[f64],
    dim: usize,
    basis: &[Vec<f64>],
) -> Vec<f64> {
    let n_total = vec_nd.len() / dim;
    let mut out = vec_nd.to_vec();
    for col in basis {
        for d in 0..dim {
            let mut coeff = 0.0_f64;
            for r in 0..n_total {
                coeff += col[r] * out[r * dim + d];
            }
            for r in 0..n_total {
                out[r * dim + d] -= coeff * col[r];
            }
        }
    }
    out
}

fn deflated_fairness_energy_and_grad(
    ctrlpts: &[f64],
    dim: usize,
    fairness: &[(usize, usize, f64)],
    nullspace: Option<&FairnessNullspace>,
) -> (f64, Vec<f64>) {
    match nullspace {
        Some(ns) => {
            let bend = project_out_affine_basis(ctrlpts, dim, &ns.basis);
            surface_fairness_energy_and_grad(&bend, dim, fairness)
        }
        None => surface_fairness_energy_and_grad(ctrlpts, dim, fairness),
    }
}

struct PdmNormalSystem {
    triplets: Vec<(usize, usize, f64)>,
    rhs: Vec<f64>,
    max_diag: f64,
    has_unsupported_cp: bool,
}

#[allow(clippy::too_many_arguments)]
fn assemble_pdm_normal_triplets(
    rows: &BasisRows2d,
    norm_pts: &[f64],
    weights: Option<&[f64]>,
    dim: usize,
    degree_u: usize,
    degree_v: usize,
    nu: usize,
    nv: usize,
) -> Result<PdmNormalSystem, NurbsError> {
    let m = rows.spans_u.len();
    let n_total = nu.checked_mul(nv).ok_or(NurbsError::InvalidRange {
        reason: "surface control net size overflows usize",
    })?;
    let rhs_len = n_total.checked_mul(dim).ok_or(NurbsError::InvalidRange {
        reason: "surface rhs buffer overflows usize",
    })?;
    let p1 = degree_u + 1;
    let q1 = degree_v + 1;
    let wu = degree_u
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or(NurbsError::InvalidRange {
            reason: "band width overflows usize",
        })?;
    let wv = degree_v
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or(NurbsError::InvalidRange {
            reason: "band width overflows usize",
        })?;
    let slot_per_row = wu.checked_mul(wv);
    let mut rhs = try_vec_zero(rhs_len, "surface rhs buffer exceeds available memory")?;
    let mut diag = try_vec_zero(n_total, "surface diagonal buffer exceeds available memory")?;
    let mut mass = try_vec_zero(n_total, "surface support buffer exceeds available memory")?;
    let mut phi_max = try_vec_zero(n_total, "surface support buffer exceeds available memory")?;

    let direct_elems = slot_per_row.and_then(|s| n_total.checked_mul(s));
    let use_direct = direct_elems.is_some_and(|sz| sz <= DIRECT_ACCUM_MAX_ELEMS);

    if use_direct {
        let slot_per_row = slot_per_row.unwrap();
        let mut band = try_vec_zero(
            direct_elems.unwrap(),
            "normal equation band exceeds available memory",
        )?;
        for k in 0..m {
            let wk = point_weight_at(weights, k);
            if wk == 0.0 {
                continue;
            }
            let iu0 = rows.spans_u[k] - degree_u;
            let iv0 = rows.spans_v[k] - degree_v;
            let bu = &rows.vals_u[k * p1..(k + 1) * p1];
            let bv = &rows.vals_v[k * q1..(k + 1) * q1];
            let pk = &norm_pts[k * dim..(k + 1) * dim];
            for (a, &bu_a) in bu.iter().enumerate() {
                let i1 = iu0 + a;
                if bu_a == 0.0 {
                    continue;
                }
                for (b, &bv_b) in bv.iter().enumerate() {
                    let j1 = iv0 + b;
                    let phi_1 = bu_a * bv_b;
                    if phi_1 == 0.0 {
                        continue;
                    }
                    let r = i1 * nv + j1;
                    let w_phi1 = wk * phi_1;
                    mass[r] += w_phi1;
                    if phi_1 > phi_max[r] {
                        phi_max[r] = phi_1;
                    }
                    let rhs_r = &mut rhs[r * dim..(r + 1) * dim];
                    for d in 0..dim {
                        rhs_r[d] += w_phi1 * pk[d];
                    }
                    let row_off = r * slot_per_row;
                    for (a2, &bu_a2) in bu.iter().enumerate().take(a + 1) {
                        let i2 = iu0 + a2;
                        let di = i2 + degree_u - i1;
                        if bu_a2 == 0.0 {
                            continue;
                        }
                        let b2_lim = if a2 == a { b + 1 } else { q1 };
                        for (b2, &bv_b2) in bv.iter().enumerate().take(b2_lim) {
                            let j2 = iv0 + b2;
                            let phi_2 = bu_a2 * bv_b2;
                            if phi_2 == 0.0 {
                                continue;
                            }
                            let dj = j2 + degree_v - j1;
                            band[row_off + di * wv + dj] += w_phi1 * phi_2;
                        }
                    }
                }
            }
        }
        let mut triplets = Vec::new();
        for i1 in 0..nu {
            for j1 in 0..nv {
                let r = i1 * nv + j1;
                let row_off = r * slot_per_row;
                for di in 0..wu {
                    let Some(i2) = (i1 + di).checked_sub(degree_u) else {
                        continue;
                    };
                    if i2 >= nu {
                        continue;
                    }
                    for dj in 0..wv {
                        let Some(j2) = (j1 + dj).checked_sub(degree_v) else {
                            continue;
                        };
                        if j2 >= nv {
                            continue;
                        }
                        let c = i2 * nv + j2;
                        if r < c {
                            continue;
                        }
                        let v = band[row_off + di * wv + dj];
                        if r == c {
                            diag[r] = v;
                            triplets.push((r, c, v));
                        } else if v != 0.0 {
                            triplets.push((r, c, v));
                        }
                    }
                }
            }
        }
        let max_diag = diag.iter().copied().fold(0.0_f64, f64::max);
        let has_unsupported_cp = (0..n_total).any(|r| {
            mass[r] == 0.0
                || phi_max[r] < MIN_BASIS_SUPPORT
                || (diag[r] <= 1e-12 * max_diag && diag[r] / mass[r] < MIN_BASIS_SUPPORT)
        });
        return Ok(PdmNormalSystem {
            triplets,
            rhs,
            max_diag,
            has_unsupported_cp,
        });
    }

    let active_m = match weights {
        Some(ws) => ws.iter().filter(|&&w| w > 0.0).count(),
        None => m,
    };
    let per_pt = p1
        .checked_mul(q1)
        .and_then(|s| s.checked_mul(s.saturating_add(1)))
        .map_or(FALLBACK_TRIPLET_CAP, |v| v / 2);
    let est = active_m.saturating_mul(per_pt).min(FALLBACK_TRIPLET_CAP);
    let mut triplets = Vec::new();
    triplets
        .try_reserve(est)
        .map_err(|_| NurbsError::InvalidRange {
            reason: "normal equation triplet buffer exceeds available memory",
        })?;
    for k in 0..m {
        let wk = point_weight_at(weights, k);
        if wk == 0.0 {
            continue;
        }
        let iu0 = rows.spans_u[k] - degree_u;
        let iv0 = rows.spans_v[k] - degree_v;
        let bu = &rows.vals_u[k * p1..(k + 1) * p1];
        let bv = &rows.vals_v[k * q1..(k + 1) * q1];
        let pk = &norm_pts[k * dim..(k + 1) * dim];
        for (a, &bu_a) in bu.iter().enumerate() {
            let i1 = iu0 + a;
            for (b, &bv_b) in bv.iter().enumerate() {
                let j1 = iv0 + b;
                let phi_1 = bu_a * bv_b;
                if phi_1 == 0.0 {
                    continue;
                }
                let r = i1 * nv + j1;
                let w_phi1 = wk * phi_1;
                mass[r] += w_phi1;
                if phi_1 > phi_max[r] {
                    phi_max[r] = phi_1;
                }
                for d in 0..dim {
                    rhs[r * dim + d] += w_phi1 * pk[d];
                }
                for (a2, &bu_a2) in bu.iter().enumerate().take(a + 1) {
                    let i2 = iu0 + a2;
                    let b2_lim = if a2 == a { b + 1 } else { q1 };
                    for (b2, &bv_b2) in bv.iter().enumerate().take(b2_lim) {
                        let j2 = iv0 + b2;
                        let phi_2 = bu_a2 * bv_b2;
                        if phi_2 == 0.0 {
                            continue;
                        }
                        let c = i2 * nv + j2;
                        let val = w_phi1 * phi_2;
                        if r == c {
                            diag[r] += val;
                        }
                        triplets.push((r, c, val));
                    }
                }
            }
        }
    }
    let max_diag = diag.iter().copied().fold(0.0_f64, f64::max);
    let has_unsupported_cp = (0..n_total).any(|r| {
        mass[r] == 0.0
            || phi_max[r] < MIN_BASIS_SUPPORT
            || (diag[r] <= 1e-12 * max_diag && diag[r] / mass[r] < MIN_BASIS_SUPPORT)
    });
    Ok(PdmNormalSystem {
        triplets,
        rhs,
        max_diag,
        has_unsupported_cp,
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_pdm_dense_qr(
    rows: &BasisRows2d,
    norm_pts: &[f64],
    weights: Option<&[f64]>,
    dim: usize,
    degree_u: usize,
    degree_v: usize,
    nu: usize,
    nv: usize,
) -> Result<Vec<f64>, NurbsError> {
    const MAX_QR_CTRLPTS: usize = 2048;
    const MAX_QR_ELEMS: usize = 16_000_000;
    let m = rows.spans_u.len();
    let n_total = nu * nv;
    if n_total > MAX_QR_CTRLPTS {
        return Err(NurbsError::SingularSystem { rcond: 0.0 });
    }
    let active_m = match weights {
        Some(ws) => ws.iter().filter(|&&w| w > 0.0).count(),
        None => m,
    };
    if active_m < n_total {
        return Err(NurbsError::SingularSystem { rcond: 0.0 });
    }
    let a_len = active_m
        .checked_mul(n_total)
        .filter(|&len| len <= MAX_QR_ELEMS)
        .ok_or(NurbsError::SingularSystem { rcond: 0.0 })?;
    let b_len = active_m
        .checked_mul(dim)
        .ok_or(NurbsError::SingularSystem { rcond: 0.0 })?;
    let mut a_mat = try_vec_zero(a_len, "dense QR design matrix exceeds available memory")?;
    let mut b_mat = try_vec_zero(b_len, "dense QR rhs exceeds available memory")?;
    let p1 = degree_u + 1;
    let q1 = degree_v + 1;
    let mut row_idx = 0usize;
    for k in 0..m {
        let wk = point_weight_at(weights, k);
        if wk <= 0.0 {
            continue;
        }
        let sw = wk.sqrt();
        let iu0 = rows.spans_u[k] - degree_u;
        let iv0 = rows.spans_v[k] - degree_v;
        let bu = &rows.vals_u[k * p1..(k + 1) * p1];
        let bv = &rows.vals_v[k * q1..(k + 1) * q1];
        let a_row = &mut a_mat[row_idx * n_total..(row_idx + 1) * n_total];
        for (a, &bu_a) in bu.iter().enumerate() {
            if bu_a == 0.0 {
                continue;
            }
            let r_base = (iu0 + a) * nv + iv0;
            let s_bu = sw * bu_a;
            for (b, &bv_b) in bv.iter().enumerate() {
                if bv_b != 0.0 {
                    a_row[r_base + b] += s_bu * bv_b;
                }
            }
        }
        let pk = &norm_pts[k * dim..(k + 1) * dim];
        let b_row = &mut b_mat[row_idx * dim..(row_idx + 1) * dim];
        for d in 0..dim {
            b_row[d] = sw * pk[d];
        }
        row_idx += 1;
    }
    // Uneven sampling can give high-degree basis columns very different
    // norms. Equilibrate the weighted design so the QR diagonal guard tests
    // dependence relative to each column's support. Keep the original
    // support check upstream and undo the change of variables for every RHS.
    let mut scales = vec![0.0_f64; n_total];
    for row in a_mat.chunks_exact(n_total) {
        for (scale, &x) in scales.iter_mut().zip(row) {
            *scale += x * x;
        }
    }
    for scale in &mut scales {
        if !scale.is_finite() || *scale == 0.0 {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
        }
        *scale = scale.sqrt();
    }
    for row in a_mat.chunks_exact_mut(n_total) {
        for (x, scale) in row.iter_mut().zip(&scales) {
            *x /= scale;
        }
    }
    let mut solution = solve_dense_qr_lstsq(&a_mat, active_m, n_total, &b_mat, dim, LinalgPar::Seq)?;
    for (point, scale) in solution.chunks_exact_mut(dim).zip(scales) {
        for x in point {
            *x /= scale;
        }
    }
    Ok(solution)
}

fn fairness_max_abs(fairness: &[(usize, usize, f64)]) -> f64 {
    let mut max_v = 0.0_f64;
    for &(_, _, v) in fairness {
        let av = v.abs();
        if av > max_v {
            max_v = av;
        }
    }
    max_v
}

fn fairness_max_diag(fairness: &[(usize, usize, f64)]) -> f64 {
    let mut max_d = 0.0_f64;
    for &(r, c, v) in fairness {
        if r == c && v > max_d {
            max_d = v;
        }
    }
    max_d
}

fn thin_qr_mgs(cols: &mut [Vec<f64>]) -> Result<Vec<f64>, NurbsError> {
    let k = cols.len();
    let mut r_mat = vec![0.0_f64; k * k];
    for j in 0..k {
        for _ in 0..2 {
            for prev in 0..j {
                let p = dot(&cols[j], &cols[prev]);
                r_mat[prev * k + j] += p;
                let (left, right) = cols.split_at_mut(j);
                let prev_col = &left[prev];
                for (dst, &pv) in right[0].iter_mut().zip(prev_col.iter()) {
                    *dst -= p * pv;
                }
            }
        }
        let nrm = norm(&cols[j]);
        if !nrm.is_finite() || nrm <= 0.0 {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
        }
        r_mat[j * k + j] = nrm;
        for v in &mut cols[j] {
            *v /= nrm;
        }
    }
    let mut r_min = f64::INFINITY;
    let mut r_max = 0.0_f64;
    for j in 0..k {
        let diag = r_mat[j * k + j].abs();
        r_min = r_min.min(diag);
        r_max = r_max.max(diag);
    }
    if !r_max.is_finite() || r_max <= 0.0 || !r_min.is_finite() || r_min <= 1e-13 * r_max {
        return Err(NurbsError::SingularSystem {
            rcond: if r_max > 0.0 { r_min / r_max } else { 0.0 },
        });
    }
    Ok(r_mat)
}

fn solve_upper_triangular(
    r_mat: &[f64],
    k: usize,
    rhs: &[f64],
    dim: usize,
) -> Result<Vec<f64>, NurbsError> {
    let mut out = vec![0.0_f64; k * dim];
    for j in (0..k).rev() {
        let diag = r_mat[j * k + j];
        if !diag.is_finite() || diag == 0.0 {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
        }
        for d in 0..dim {
            let mut acc = rhs[j * dim + d];
            for c in (j + 1)..k {
                acc -= r_mat[j * k + c] * out[c * dim + d];
            }
            let val = acc / diag;
            if !val.is_finite() {
                return Err(NurbsError::SingularSystem { rcond: 0.0 });
            }
            out[j * dim + d] = val;
        }
    }
    Ok(out)
}

type NullspaceDesignCols = (Vec<Vec<f64>>, Vec<f64>, usize);

#[allow(clippy::too_many_arguments)]
fn build_nullspace_design_cols(
    rows: &BasisRows2d,
    norm_pts: &[f64],
    weights: Option<&[f64]>,
    basis: &[Vec<f64>],
    dim: usize,
    degree_u: usize,
    degree_v: usize,
    nv: usize,
) -> Result<NullspaceDesignCols, NurbsError> {
    let m = rows.spans_u.len();
    let k_null = basis.len();
    let active_m = match weights {
        Some(ws) => ws.iter().filter(|&&w| w > 0.0).count(),
        None => m,
    };
    if active_m < k_null {
        return Err(NurbsError::SingularSystem { rcond: 0.0 });
    }
    let mut q_cols = Vec::with_capacity(k_null);
    for _ in 0..k_null {
        q_cols.push(try_vec_zero(
            active_m,
            "deflated design matrix exceeds available memory",
        )?);
    }
    let b_len = active_m
        .checked_mul(dim)
        .ok_or(NurbsError::InvalidRange {
            reason: "deflated rhs buffer overflows usize",
        })?;
    let mut b0 = try_vec_zero(b_len, "deflated rhs buffer exceeds available memory")?;
    let p1 = degree_u + 1;
    let q1 = degree_v + 1;
    let mut row_i = 0usize;
    for k in 0..m {
        let wk = point_weight_at(weights, k);
        if wk <= 0.0 {
            continue;
        }
        let sw = wk.sqrt();
        let iu0 = rows.spans_u[k] - degree_u;
        let iv0 = rows.spans_v[k] - degree_v;
        let bu = &rows.vals_u[k * p1..(k + 1) * p1];
        let bv = &rows.vals_v[k * q1..(k + 1) * q1];
        for (a, &bu_a) in bu.iter().enumerate() {
            if bu_a == 0.0 {
                continue;
            }
            let r_base = (iu0 + a) * nv + iv0;
            for (b, &bv_b) in bv.iter().enumerate() {
                let phi = bu_a * bv_b;
                if phi == 0.0 {
                    continue;
                }
                let r = r_base + b;
                let s_phi = sw * phi;
                for (col_idx, col) in basis.iter().enumerate() {
                    q_cols[col_idx][row_i] += s_phi * col[r];
                }
            }
        }
        let pk = &norm_pts[k * dim..(k + 1) * dim];
        let b_row = &mut b0[row_i * dim..(row_i + 1) * dim];
        for d in 0..dim {
            b_row[d] = sw * pk[d];
        }
        row_i += 1;
    }
    Ok((q_cols, b0, active_m))
}

fn project_out_orthonormal_rows(
    q_cols: &[Vec<f64>],
    mat: &mut [f64],
    active_m: usize,
    ncols: usize,
) -> Vec<f64> {
    let k = q_cols.len();
    let mut qt_mat = vec![0.0_f64; k * ncols];
    for _ in 0..2 {
        for (a, q_col) in q_cols.iter().enumerate() {
            for d in 0..ncols {
                let mut acc = 0.0_f64;
                for i in 0..active_m {
                    acc += q_col[i] * mat[i * ncols + d];
                }
                qt_mat[a * ncols + d] += acc;
                if acc != 0.0 {
                    for i in 0..active_m {
                        mat[i * ncols + d] -= acc * q_col[i];
                    }
                }
            }
        }
    }
    qt_mat
}

#[allow(clippy::too_many_arguments)]
fn combine_nullspace_and_delta(
    basis: &[Vec<f64>],
    coeffs: &[f64],
    delta_p: &[f64],
    n_total: usize,
    dim: usize,
) -> Vec<f64> {
    let mut out = if delta_p.is_empty() {
        vec![0.0_f64; n_total * dim]
    } else {
        delta_p.to_vec()
    };
    for (col_idx, col) in basis.iter().enumerate() {
        let c_row = &coeffs[col_idx * dim..(col_idx + 1) * dim];
        for r in 0..n_total {
            let br = col[r];
            let dst = &mut out[r * dim..(r + 1) * dim];
            for d in 0..dim {
                dst[d] += br * c_row[d];
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn solve_pdm_large_lambda_spectral(
    rows: &BasisRows2d,
    norm_pts: &[f64],
    weights: Option<&[f64]>,
    dim: usize,
    degree_u: usize,
    degree_v: usize,
    nu: usize,
    nv: usize,
    fairness: &[(usize, usize, f64)],
    smoothing_lambda: f64,
) -> Result<Vec<f64>, NurbsError> {
    const MAX_SPECTRAL_CTRLPTS: usize = 256;
    let n_total = nu * nv;
    if n_total > MAX_SPECTRAL_CTRLPTS {
        return Err(NurbsError::SingularSystem { rcond: 0.0 });
    }
    let mut e_dense = try_vec_zero(
        n_total * n_total,
        "spectral fairness matrix exceeds available memory",
    )?;
    for &(r, c, v) in fairness {
        e_dense[r * n_total + c] += v;
        if r != c {
            e_dense[c * n_total + r] += v;
        }
    }
    let (evals, evecs) = symmetric_eigen_dense(&e_dense, n_total, LinalgPar::Seq)?;
    let max_ev = evals.iter().copied().fold(0.0_f64, f64::max);
    if max_ev <= 0.0 {
        return Err(NurbsError::SingularSystem { rcond: 0.0 });
    }
    let tol_ev = 1e-10 * max_ev;
    let mut null_basis: Vec<Vec<f64>> = Vec::new();
    let mut pos_modes: Vec<(f64, Vec<f64>)> = Vec::new();
    for (k, &ev) in evals.iter().enumerate() {
        let mut col = Vec::with_capacity(n_total);
        for r in 0..n_total {
            col.push(evecs[r * n_total + k]);
        }
        if ev <= tol_ev {
            null_basis.push(col);
        } else {
            pos_modes.push((ev, col));
        }
    }
    if null_basis.is_empty() {
        return Err(NurbsError::SingularSystem { rcond: 0.0 });
    }
    let k_null = null_basis.len();
    let (mut q_cols, b0, active_m) = build_nullspace_design_cols(
        rows, norm_pts, weights, &null_basis, dim, degree_u, degree_v, nv,
    )?;
    let r_mat = thin_qr_mgs(&mut q_cols)?;
    let mut r0 = b0.clone();
    let qt_b0 = project_out_orthonormal_rows(&q_cols, &mut r0, active_m, dim);
    let r_pos = pos_modes.len();
    let inv_lam = 1.0 / smoothing_lambda;
    if r_pos == 0 || inv_lam == 0.0 {
        let c0 = solve_upper_triangular(&r_mat, k_null, &qt_b0, dim)?;
        return Ok(combine_nullspace_and_delta(
            &null_basis,
            &c0,
            &[],
            n_total,
            dim,
        ));
    }

    let b_pos_len = active_m
        .checked_mul(r_pos)
        .ok_or(NurbsError::InvalidRange {
            reason: "spectral mode matrix overflows usize",
        })?;
    let mut b_pos = try_vec_zero(b_pos_len, "spectral mode matrix exceeds available memory")?;
    let m = rows.spans_u.len();
    let p1 = degree_u + 1;
    let q1 = degree_v + 1;
    let mut row_i = 0usize;
    for k in 0..m {
        let wk = point_weight_at(weights, k);
        if wk <= 0.0 {
            continue;
        }
        let sw = wk.sqrt();
        let iu0 = rows.spans_u[k] - degree_u;
        let iv0 = rows.spans_v[k] - degree_v;
        let bu = &rows.vals_u[k * p1..(k + 1) * p1];
        let bv = &rows.vals_v[k * q1..(k + 1) * q1];
        let dst_row = &mut b_pos[row_i * r_pos..(row_i + 1) * r_pos];
        for (a, &bu_a) in bu.iter().enumerate() {
            if bu_a == 0.0 {
                continue;
            }
            let r_base = (iu0 + a) * nv + iv0;
            for (b, &bv_b) in bv.iter().enumerate() {
                let phi = bu_a * bv_b;
                if phi == 0.0 {
                    continue;
                }
                let r = r_base + b;
                let s_phi = sw * phi;
                for (mode_idx, (_, col)) in pos_modes.iter().enumerate() {
                    dst_row[mode_idx] += s_phi * col[r];
                }
            }
        }
        row_i += 1;
    }
    let qt_bpos = project_out_orthonormal_rows(&q_cols, &mut b_pos, active_m, r_pos);

    let mut m_plus = try_vec_zero(r_pos * r_pos, "spectral normal matrix exceeds available memory")?;
    for (i, (ev, _)) in pos_modes.iter().enumerate() {
        m_plus[i * r_pos + i] = *ev;
    }
    let mut g_plus = vec![0.0_f64; r_pos * dim];
    for row in 0..active_m {
        let bp = &b_pos[row * r_pos..(row + 1) * r_pos];
        let r0_row = &r0[row * dim..(row + 1) * dim];
        for i in 0..r_pos {
            let bi = bp[i];
            if bi == 0.0 {
                continue;
            }
            for d in 0..dim {
                g_plus[i * dim + d] += bi * r0_row[d];
            }
            let scaled_bi = inv_lam * bi;
            if scaled_bi != 0.0 {
                for j in 0..=i {
                    m_plus[i * r_pos + j] += scaled_bi * bp[j];
                }
            }
        }
    }
    for i in 0..r_pos {
        for j in 0..i {
            m_plus[j * r_pos + i] = m_plus[i * r_pos + j];
        }
    }
    let c_pos_scaled = solve_dense_llt(&m_plus, r_pos, &g_plus, dim, LinalgPar::Seq)?;
    let mut delta_p = vec![0.0_f64; n_total * dim];
    let mut qt_adj = qt_b0;
    for (mode_idx, (_, col)) in pos_modes.iter().enumerate() {
        for d in 0..dim {
            let coeff = inv_lam * c_pos_scaled[mode_idx * dim + d];
            if !coeff.is_finite() {
                return Err(NurbsError::SingularSystem { rcond: 0.0 });
            }
            if coeff == 0.0 {
                continue;
            }
            for r in 0..n_total {
                delta_p[r * dim + d] += coeff * col[r];
            }
            for a in 0..k_null {
                qt_adj[a * dim + d] -= qt_bpos[a * r_pos + mode_idx] * coeff;
            }
        }
    }
    let coeffs = solve_upper_triangular(&r_mat, k_null, &qt_adj, dim)?;
    Ok(combine_nullspace_and_delta(
        &null_basis,
        &coeffs,
        &delta_p,
        n_total,
        dim,
    ))
}

#[allow(clippy::too_many_arguments)]
fn solve_pdm_large_lambda_woodbury(
    rows: &BasisRows2d,
    base_triplets: &[(usize, usize, f64)],
    design: NullspaceDesignCols,
    r_mat: Vec<f64>,
    weights: Option<&[f64]>,
    dim: usize,
    degree_u: usize,
    degree_v: usize,
    nu: usize,
    nv: usize,
    fairness: &[(usize, usize, f64)],
    smoothing_lambda: f64,
    ns: &FairnessNullspace,
) -> Result<Vec<f64>, NurbsError> {
    let n_total = nu * nv;
    let k = ns.basis.len();
    let n_free = n_total.saturating_sub(k);
    let mut full_to_free = vec![usize::MAX; n_total];
    let mut is_anchor = vec![false; n_total];
    for &a in &ns.anchors {
        is_anchor[a] = true;
    }
    let mut free_to_full = Vec::with_capacity(n_free);
    for (r, &anchored) in is_anchor.iter().enumerate() {
        if !anchored {
            full_to_free[r] = free_to_full.len();
            free_to_full.push(r);
        }
    }

    let (q_cols, b0, active_m) = design;
    // Each spatial coordinate is an independent right-hand side. A large
    // affine component must not hide curvature on a smaller axis.
    let column_norms = |data: &[f64]| {
        let mut norms = vec![0.0_f64; dim];
        for row in data.chunks_exact(dim) {
            for (n, &v) in norms.iter_mut().zip(row) {
                *n = n.hypot(v);
            }
        }
        norms
    };
    let data_norms = column_norms(&b0);
    let mut r0 = b0;
    let qt_b0 = project_out_orthonormal_rows(&q_cols, &mut r0, active_m, dim);
    let inv_lam = 1.0 / smoothing_lambda;
    // On a connected unit domain the large-penalty limit is the QR
    // projection onto the analytical nullspace. Never infer that limit
    // merely from a large diagonal on a single narrow panel.
    let at_limit = ns.connected && ns.physical_lambda * f64::EPSILON >= active_m as f64;
    let affine = column_norms(&r0)
        .iter()
        .zip(data_norms)
        .all(|(&residual, scale)| residual <= 32.0 * f64::EPSILON * scale);
    if n_free == 0 || at_limit || affine {
        let c0 = solve_upper_triangular(&r_mat, k, &qt_b0, dim)?;
        return Ok(combine_nullspace_and_delta(
            &ns.basis,
            &c0,
            &[],
            n_total,
            dim,
        ));
    }

    let num_rhs = dim + k;
    let rhs_pack_len = n_free
        .checked_mul(num_rhs)
        .ok_or(NurbsError::InvalidRange {
            reason: "woodbury rhs buffer overflows usize",
        })?;
    let mut rhs_pack = try_vec_zero(rhs_pack_len, "woodbury rhs buffer exceeds available memory")?;
    let m = rows.spans_u.len();
    let p1 = degree_u + 1;
    let q1 = degree_v + 1;
    let mut row_i = 0usize;
    for pt_idx in 0..m {
        let wk = point_weight_at(weights, pt_idx);
        if wk <= 0.0 {
            continue;
        }
        let sw = wk.sqrt();
        let iu0 = rows.spans_u[pt_idx] - degree_u;
        let iv0 = rows.spans_v[pt_idx] - degree_v;
        let bu = &rows.vals_u[pt_idx * p1..(pt_idx + 1) * p1];
        let bv = &rows.vals_v[pt_idx * q1..(pt_idx + 1) * q1];
        let r0_row = &r0[row_i * dim..(row_i + 1) * dim];
        for (a, &bu_a) in bu.iter().enumerate() {
            if bu_a == 0.0 {
                continue;
            }
            let r_base = (iu0 + a) * nv + iv0;
            for (b, &bv_b) in bv.iter().enumerate() {
                let phi = bu_a * bv_b;
                if phi == 0.0 {
                    continue;
                }
                let fi = full_to_free[r_base + b];
                if fi == usize::MAX {
                    continue;
                }
                let s_phi = sw * phi;
                let dst = &mut rhs_pack[fi * num_rhs..(fi + 1) * num_rhs];
                for d in 0..dim {
                    dst[d] += s_phi * r0_row[d];
                }
                for (col_idx, q_col) in q_cols.iter().enumerate() {
                    dst[dim + col_idx] += s_phi * q_col[row_i];
                }
            }
        }
        row_i += 1;
    }

    let mut s_triplets = Vec::new();
    s_triplets
        .try_reserve(fairness.len() + base_triplets.len())
        .map_err(|_| NurbsError::InvalidRange {
            reason: "woodbury sparse buffer exceeds available memory",
        })?;
    for &(r, c, v) in fairness {
        let fr = full_to_free[r];
        let fc = full_to_free[c];
        if fr != usize::MAX && fc != usize::MAX && (v != 0.0 || fr == fc) {
            s_triplets.push((fr, fc, v));
        }
    }
    for &(r, c, v) in base_triplets {
        let fr = full_to_free[r];
        let fc = full_to_free[c];
        if fr != usize::MAX && fc != usize::MAX && v != 0.0 {
            let sv = inv_lam * v;
            if !sv.is_finite() {
                return Err(NurbsError::SingularSystem { rcond: 0.0 });
            }
            if sv != 0.0 {
                s_triplets.push((fr, fc, sv));
            }
        }
    }

    let plan_s = SparseSymbolicPlan::analyze_lower(n_free, &s_triplets)?;
    let fac_s = plan_s.factor_numeric(&s_triplets, LinalgPar::Seq)?;
    let sol_pack = fac_s.solve_multi(&rhs_pack, num_rhs, LinalgPar::Seq)?;

    let mut m_cap = vec![0.0_f64; k * k];
    for a in 0..k {
        m_cap[a * k + a] = 1.0;
    }
    let mut g_cap = vec![0.0_f64; k * dim];
    for fi in 0..n_free {
        let h_row = &rhs_pack[fi * num_rhs + dim..(fi + 1) * num_rhs];
        let zr_row = &sol_pack[fi * num_rhs..fi * num_rhs + dim];
        let zh_row = &sol_pack[fi * num_rhs + dim..(fi + 1) * num_rhs];
        for a in 0..k {
            let ha = h_row[a];
            if ha == 0.0 {
                continue;
            }
            let s_ha = inv_lam * ha;
            if s_ha == 0.0 {
                continue;
            }
            for b in 0..k {
                m_cap[a * k + b] -= s_ha * zh_row[b];
            }
            for d in 0..dim {
                g_cap[a * dim + d] += s_ha * zr_row[d];
            }
        }
    }
    for a in 0..k {
        for b in 0..a {
            let avg = 0.5 * (m_cap[a * k + b] + m_cap[b * k + a]);
            m_cap[a * k + b] = avg;
            m_cap[b * k + a] = avg;
        }
    }
    let w_corr = solve_dense_llt(&m_cap, k, &g_cap, dim, LinalgPar::Seq)?;

    let mut delta_p = vec![0.0_f64; n_total * dim];
    let mut qt_adj = qt_b0;
    for fi in 0..n_free {
        let r = free_to_full[fi];
        let h_row = &rhs_pack[fi * num_rhs + dim..(fi + 1) * num_rhs];
        let zr_row = &sol_pack[fi * num_rhs..fi * num_rhs + dim];
        let zh_row = &sol_pack[fi * num_rhs + dim..(fi + 1) * num_rhs];
        for d in 0..dim {
            let mut acc = zr_row[d];
            for a in 0..k {
                acc += zh_row[a] * w_corr[a * dim + d];
            }
            let dp_val = inv_lam * acc;
            if !dp_val.is_finite() {
                return Err(NurbsError::SingularSystem { rcond: 0.0 });
            }
            delta_p[r * dim + d] = dp_val;
            if dp_val != 0.0 {
                for (a, &ha) in h_row.iter().enumerate() {
                    qt_adj[a * dim + d] -= ha * dp_val;
                }
            }
        }
    }
    let coeffs = solve_upper_triangular(&r_mat, k, &qt_adj, dim)?;
    Ok(combine_nullspace_and_delta(
        &ns.basis,
        &coeffs,
        &delta_p,
        n_total,
        dim,
    ))
}

// A derivative control spans p-1 knot intervals. Group consecutive
// short supports, including those straddling several smooth joins.
fn short_span_transforms(knots: &[f64], p: usize, n: usize) -> Vec<SpanTransform> {
    let mut panels = Vec::new();
    let power = if p == 1 { 1 } else { 3 };
    let gap = |a: usize, b: usize| relative_gap(knots[a], knots[b], knots[p], knots[n]);
    let short =
        |a: usize, b: usize| knots[b] > knots[a] && gap(a, b).powi(power) < f64::EPSILON.sqrt();
    for span in p..n {
        if !short(span, span + 1)
            || knots[span - p + 1] != knots[span]
            || knots[span + p] != knots[span + 1]
        {
            continue;
        }
        let left_free = knots[span - p] == knots[span];
        let right_free = knots[span + p + 1] == knots[span + 1];
        panels.push(SpanTransform {
            span,
            delta: if left_free { 0 } else { p },
            shared: !left_free && !right_free,
            smooth: None,
        });
    }
    if p < 2 {
        return panels;
    }
    // Compare like derivative supports. On a fine uniform mesh every
    // interval can be short in absolute units, yet no local scale
    // disparity exists and the original band must remain sparse.
    let widest = (0..n - 2)
        .map(|i| gap(i + 2, i + p + 1))
        .fold(0.0_f64, f64::max);
    let active = |i: usize| {
        if !short(i + 2, i + p + 1)
            || (gap(i + 2, i + p + 1) / widest).powi(3) >= f64::EPSILON.sqrt()
        {
            return false;
        }
        // A Bezier span already has its own exact chord coordinates.
        let span = knots[i + 2..=i + p + 1].partition_point(|&x| x == knots[i + 2]) + i + 1;
        SpanTransform::find(&panels, span).is_none()
    };
    let mut runs = Vec::new();
    let mut i = 0;
    while i + 2 < n {
        if !active(i) {
            i += 1;
            continue;
        }
        let first = i;
        while i + 2 < n && active(i) {
            i += 1;
        }
        let gaps: Vec<_> = (first..=i)
            .map(|j| gap(j + 1, j + p + 1) / p as f64)
            .collect();
        let run = SmoothRun::new(first, &gaps);
        runs.push(SpanTransform {
            span: run.last(),
            delta: 0,
            shared: false,
            smooth: Some(run),
        });
    }
    panels.extend(runs);
    panels.sort_by_key(|panel| panel.span);
    panels
}

// Interior coordinates are departures from the endpoint chord. They
// vanish identically on the analytical piecewise affine nullspace.
// Restore left to right so a shared difference sees its decoded anchor.
// Encode in reverse order to read both original endpoints.
fn transform_panel_controls(
    cp: &mut [f64],
    dim: usize,
    nv: usize,
    p: usize,
    q: usize,
    panels: [&[SpanTransform]; 2],
    restore: bool,
) {
    for (axis, degree, stride, row_len) in [
        (panels[0], p, nv * dim, cp.len()),
        (panels[1], q, dim, nv * dim),
    ] {
        for k in 0..axis.len() {
            let panel = &axis[if restore { k } else { axis.len() - 1 - k }];
            let mut values = Vec::new();
            for row in cp.chunks_mut(row_len) {
                for d in 0..stride {
                    let index = |j: usize| (panel.span - degree + j) * stride + d;
                    if let Some(run) = &panel.smooth {
                        let at = |i: usize| i * stride + d;
                        // Read the original coefficients before restoring overlapping ramps.
                        if restore {
                            values.clear();
                            values.extend((run.first..=run.last()).map(|j| row[at(j)]));
                            for i in run.first + 1..run.last() {
                                row[at(i)] = (run.first..=run.last())
                                    .map(|j| run.value(i, j) * values[j - run.first])
                                    .sum();
                            }
                        } else {
                            for i in run.first + 1..run.last() {
                                row[at(i)] = 0.0;
                            }
                        }
                        continue;
                    }
                    {
                        let j = panel.delta;
                        let common = row[index(degree - j)];
                        row[index(j)] += if restore { common } else { -common };
                    }
                    for j in 1..degree {
                        if restore {
                            let t = j as f64 / degree as f64;
                            row[index(j)] += (1.0 - t) * row[index(0)] + t * row[index(degree)];
                        } else {
                            row[index(j)] = 0.0;
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_pdm_surface(
    us: &[f64],
    vs: &[f64],
    norm_pts: &[f64],
    weights: Option<&[f64]>,
    dim: usize,
    degree_u: usize,
    degree_v: usize,
    nu: usize,
    nv: usize,
    knots_u: &[f64],
    knots_v: &[f64],
    fairness: &[(usize, usize, f64)],
    smoothing_lambda: f64,
    nullspace: Option<&FairnessNullspace>,
) -> Result<Vec<f64>, NurbsError> {
    let mut rows = eval_basis_rows_2d(us, vs, knots_u, knots_v, degree_u, degree_v, nu, nv)?;
    let u_panels = short_span_transforms(knots_u, degree_u, nu);
    let v_panels = short_span_transforms(knots_v, degree_v, nv);
    let panels = [u_panels.as_slice(), v_panels.as_slice()];
    if let Some(lambda) = nullspace
        .map(|ns| ns.physical_lambda)
        .filter(|&x| x > 0.0 && panels.iter().any(|axis| !axis.is_empty()))
    {
        let wu = SpanTransform::bandwidth(panels[0], degree_u, nu);
        let wv = SpanTransform::bandwidth(panels[1], degree_v, nv);
        for (axis, spans, vals, params, knots, p, width) in [
            (
                panels[0],
                &mut rows.spans_u,
                &mut rows.vals_u,
                us,
                knots_u,
                degree_u,
                wu,
            ),
            (
                panels[1],
                &mut rows.spans_v,
                &mut rows.vals_v,
                vs,
                knots_v,
                degree_v,
                wv,
            ),
        ] {
            for ((&span, basis), &u) in spans.iter().zip(vals.chunks_exact_mut(p + 1)).zip(params) {
                if let Some(panel) = SpanTransform::find(axis, span) {
                    let t = safe_norm_ratio(u, knots[span], knots[span + 1]).ok_or(
                        NurbsError::InvalidRange {
                            reason: "invalid local knot span",
                        },
                    )?;
                    panel.set_basis(basis, t, 0, 0.0);
                }
            }
            if width > p {
                let reason = "extended surface basis exceeds available memory";
                let len = spans
                    .len()
                    .checked_mul(width + 1)
                    .ok_or(NurbsError::InvalidRange { reason })?;
                let mut extended = try_vec_zero(len, reason)?;
                for ((span, raw), out) in spans
                    .iter_mut()
                    .zip(vals.chunks_exact(p + 1))
                    .zip(extended.chunks_exact_mut(width + 1))
                {
                    *span = SpanTransform::extend(axis, *span - p, raw, out) + width;
                }
                *vals = extended;
            }
        }
        let penalty = surface_fairness_lower_triplets(
            knots_u, degree_u, nu, knots_v, degree_v, nv, lambda, panels,
        )?;
        let ns = build_affine_nullspace(
            knots_u,
            knots_v,
            degree_u,
            degree_v,
            nu,
            nv,
            &penalty.entries,
            lambda,
            panels,
        );
        let mut cp = solve_pdm_rows(
            [knots_u, knots_v],
            &rows,
            norm_pts,
            weights,
            dim,
            wu,
            wv,
            nu,
            nv,
            &penalty.entries,
            penalty.multiplier,
            ns.as_ref(),
        )?;
        transform_panel_controls(&mut cp, dim, nv, degree_u, degree_v, panels, true);
        return Ok(cp);
    }
    solve_pdm_rows(
        [knots_u, knots_v],
        &rows,
        norm_pts,
        weights,
        dim,
        degree_u,
        degree_v,
        nu,
        nv,
        fairness,
        smoothing_lambda,
        nullspace,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_pdm_rows(
    knots: [&[f64]; 2],
    rows: &BasisRows2d,
    norm_pts: &[f64],
    weights: Option<&[f64]>,
    dim: usize,
    degree_u: usize,
    degree_v: usize,
    nu: usize,
    nv: usize,
    fairness: &[(usize, usize, f64)],
    smoothing_lambda: f64,
    nullspace: Option<&FairnessNullspace>,
) -> Result<Vec<f64>, NurbsError> {
    let PdmNormalSystem {
        triplets: base_triplets,
        rhs,
        max_diag,
        has_unsupported_cp,
    } = assemble_pdm_normal_triplets(rows, norm_pts, weights, dim, degree_u, degree_v, nu, nv)?;
    let n_total = nu * nv;
    let fair_diag = fairness_max_diag(fairness);
    if smoothing_lambda > 0.0 {
        let extreme_lambda_regime =
            fair_diag > 0.0 && max_diag > 0.0 && smoothing_lambda * fair_diag >= 1e10 * max_diag;
        // A direction unseen by both data and fairness makes the fit
        // non-unique. Test the analytical kernel before any numerical
        // fallback can turn a zero eigenvalue into apparent support.
        let prepare = || -> Result<_, NurbsError> {
            nullspace
                .map(|ns| {
                    let mut design = build_nullspace_design_cols(
                        rows, norm_pts, weights, &ns.basis, dim, degree_u, degree_v, nv,
                    )?;
                    let r_mat = thin_qr_mgs(&mut design.0)?;
                    Ok((ns, design, r_mat))
                })
                .transpose()
        };
        let solve_large = |prepared| {
            if let Some((ns, design, r_mat)) = prepared {
                solve_pdm_large_lambda_woodbury(
                    rows,
                    &base_triplets,
                    design,
                    r_mat,
                    weights,
                    dim,
                    degree_u,
                    degree_v,
                    nu,
                    nv,
                    fairness,
                    smoothing_lambda,
                    ns,
                )
            } else {
                solve_pdm_large_lambda_spectral(
                    rows,
                    norm_pts,
                    weights,
                    dim,
                    degree_u,
                    degree_v,
                    nu,
                    nv,
                    fairness,
                    smoothing_lambda,
                )
            }
        };
        if extreme_lambda_regime {
            if let Ok(sol) = solve_large(prepare()?) {
                return Ok(sol);
            }
        }
        let mut triplets = Vec::new();
        triplets
            .try_reserve_exact(base_triplets.len() + fairness.len())
            .map_err(|_| NurbsError::InvalidRange {
                reason: "sparse system buffer exceeds available memory",
            })?;
        triplets.extend_from_slice(&base_triplets);
        for &(r, c, v) in fairness {
            if v != 0.0 {
                let lv = smoothing_lambda * v;
                if !lv.is_finite() {
                    return Err(NurbsError::InvalidRange {
                        reason: "scaled smoothing_lambda overflowed fairness matrix",
                    });
                }
                triplets.push((r, c, lv));
            }
        }
        return match solve_sparse_spd_multi_rhs(n_total, &triplets, &rhs, dim, LinalgPar::Seq) {
            Ok(sol) => Ok(sol),
            Err(NurbsError::SingularSystem { rcond }) => {
                if !extreme_lambda_regime
                    && fair_diag > 0.0
                    && max_diag > 0.0
                    && smoothing_lambda * fair_diag >= 1e3 * max_diag
                {
                    solve_large(prepare()?)
                } else {
                    Err(NurbsError::SingularSystem { rcond })
                }
            }
            Err(e) => Err(e),
        };
    }

    if !has_unsupported_cp {
        match solve_sparse_spd_multi_rhs(n_total, &base_triplets, &rhs, dim, LinalgPar::Seq) {
            Ok(sol) => return Ok(sol),
            Err(NurbsError::SingularSystem { .. }) => {
                if let Ok(sol) =
                    solve_pdm_dense_qr(rows, norm_pts, weights, dim, degree_u, degree_v, nu, nv)
                {
                    return Ok(sol);
                }
            }
            Err(e) => return Err(e),
        }
    }

    // A full-rank unregularized solve never needs derivative Grams.
    // Assemble them only for the existing hole-bridging fallback.
    let fallback = surface_fairness_lower_triplets(
        knots[0],
        degree_u,
        nu,
        knots[1],
        degree_v,
        nv,
        0.0,
        [&[]; 2],
    )?;
    let fairness = fallback.entries.as_slice();
    let fair_diag = fairness_max_diag(fairness);
    if max_diag > 0.0 && fair_diag > 0.0 {
        let scale_ratio = max_diag / fair_diag;
        for &rel_eps in &[1e-10_f64, 1e-8, 1e-6, 1e-4] {
            let lam = rel_eps * scale_ratio;
            if !lam.is_finite() || lam <= 0.0 {
                continue;
            }
            let mut triplets = Vec::new();
            triplets
                .try_reserve_exact(base_triplets.len() + fairness.len())
                .map_err(|_| NurbsError::InvalidRange {
                    reason: "sparse system buffer exceeds available memory",
                })?;
            triplets.extend_from_slice(&base_triplets);
            for &(r, c, v) in fairness {
                if v != 0.0 {
                    triplets.push((r, c, lam * v));
                }
            }
            if let Ok(sol) = solve_sparse_spd_multi_rhs(n_total, &triplets, &rhs, dim, LinalgPar::Seq)
            {
                return Ok(sol);
            }
        }
    }
    Err(NurbsError::SingularSystem { rcond: 0.0 })
}

fn sym_2x2_eigen(s11: f64, s12: f64, s22: f64) -> (f64, f64, [f64; 2], [f64; 2]) {
    let diff = s11 - s22;
    let theta = 0.5 * (2.0 * s12).atan2(diff);
    let c = theta.cos();
    let s = theta.sin();
    let k1 = c * c * s11 + 2.0 * c * s * s12 + s * s * s22;
    let k2 = s * s * s11 - 2.0 * c * s * s12 + c * c * s22;
    (k1, k2, [c, s], [-s, c])
}

fn collect_crease_knots(knots: &[f64], degree: usize, n_ctrl: usize) -> Vec<f64> {
    let mut creases = Vec::new();
    let mut i = degree + 1;
    while i < n_ctrl {
        let val = knots[i];
        let mut mult = 1usize;
        while i + mult < n_ctrl && knots[i + mult] == val {
            mult += 1;
        }
        if mult >= degree {
            creases.push(val);
        }
        i += mult;
    }
    creases
}

struct MetricSystemNd {
    triplets: Vec<(usize, usize, f64)>,
    diag_indices: Vec<usize>,
    grad: Vec<f64>,
    max_diag: f64,
}

#[allow(clippy::too_many_arguments)]
fn compute_point_metric_nd(
    surface: &NurbsSurface,
    u: f64,
    v: f64,
    q: &[f64],
    dim: usize,
    reparam: ScatteredReparamMode,
    u_dom: (f64, f64),
    v_dom: (f64, f64),
    du_tol: f64,
    dv_tol: f64,
    kinks_u: &[f64],
    kinks_v: &[f64],
    scratch: &mut crate::surface::SurfaceDersScratch,
    metric_out: &mut [f64],
    res_out: &mut [f64],
) -> Result<(), NurbsError> {
    metric_out.fill(0.0);
    for d in 0..dim {
        metric_out[d * dim + d] = 1.0;
    }
    let order = match reparam {
        ScatteredReparamMode::Tdm => 1,
        ScatteredReparamMode::Sdm => 2,
        _ => {
            let p = surface.eval(u, v)?;
            for d in 0..dim {
                res_out[d] = p[d] - q[d];
            }
            return Ok(());
        }
    };
    let side_u = if u >= u_dom.1 { Side::Left } else { Side::Right };
    let side_v = if v >= v_dom.1 { Side::Left } else { Side::Right };
    surface.eval_ders_rescaled_side_into_with_scratch(u, v, order, side_u, side_v, scratch)?;
    let s = order + 1;
    let ders = &scratch.out_buf[..s * s * dim];
    let s00 = &ders[0..dim];
    let s01 = &ders[dim..2 * dim];
    let s10 = &ders[s * dim..(s + 1) * dim];
    for d in 0..dim {
        res_out[d] = s00[d] - q[d];
    }

    let mut t1 = vec![0.0_f64; dim];
    let Some(a) = safe_unit_vec(s10, &mut t1) else {
        return Ok(());
    };
    let mut sv_unit = vec![0.0_f64; dim];
    if safe_unit_vec(s01, &mut sv_unit).is_none() {
        return Ok(());
    }
    let b = dot(s01, &t1);
    let mut t2_raw = vec![0.0_f64; dim];
    for d in 0..dim {
        t2_raw[d] = s01[d] - b * t1[d];
    }
    let mut t2 = vec![0.0_f64; dim];
    let Some(c_len) = safe_unit_vec(&t2_raw, &mut t2) else {
        return Ok(());
    };
    let s01_norm = norm(s01);
    if s01_norm <= 0.0 || c_len / s01_norm <= 1e-10 {
        return Ok(());
    }

    let r_dot_tu = dot(res_out, &t1);
    let r_dot_tv = dot(res_out, &sv_unit);
    let at_kink_u = kinks_u.iter().any(|&uk| (u - uk).abs() <= du_tol);
    let at_kink_v = kinks_v.iter().any(|&vk| (v - vk).abs() <= dv_tol);
    let at_u = at_kink_u
        || ((u - u_dom.0) <= du_tol && r_dot_tu > 0.0)
        || ((u_dom.1 - u) <= du_tol && r_dot_tu < 0.0);
    let at_v = at_kink_v
        || ((v - v_dom.0) <= dv_tol && r_dot_tv > 0.0)
        || ((v_dom.1 - v) <= dv_tol && r_dot_tv < 0.0);

    if at_u && at_v {
        return Ok(());
    }
    if at_u {
        for r in 0..dim {
            for c in 0..dim {
                metric_out[r * dim + c] -= sv_unit[r] * sv_unit[c];
            }
        }
        return Ok(());
    }
    if at_v {
        for r in 0..dim {
            for c in 0..dim {
                metric_out[r * dim + c] -= t1[r] * t1[c];
            }
        }
        return Ok(());
    }

    for r in 0..dim {
        for c in 0..dim {
            metric_out[r * dim + c] -= t1[r] * t1[c] + t2[r] * t2[c];
        }
    }
    if reparam == ScatteredReparamMode::Tdm {
        return Ok(());
    }

    if a <= 1e-12 || c_len <= 1e-12 {
        return Ok(());
    }
    let mut n_dir = vec![0.0_f64; dim];
    let d_n: f64;
    if dim == 3 {
        let raw_n = cross3(
            &[t1[0], t1[1], t1[2]],
            &[t2[0], t2[1], t2[2]],
        );
        if safe_unit_vec(&raw_n, &mut n_dir).is_none() {
            return Ok(());
        }
        d_n = dot(res_out, &n_dir);
    } else {
        let r1 = dot(res_out, &t1);
        let r2 = dot(res_out, &t2);
        let mut r_perp = vec![0.0_f64; dim];
        for d in 0..dim {
            r_perp[d] = res_out[d] - r1 * t1[d] - r2 * t2[d];
        }
        let Some(rn) = safe_unit_vec(&r_perp, &mut n_dir) else {
            return Ok(());
        };
        d_n = rn;
    }

    let s02 = &ders[2 * dim..3 * dim];
    let s11 = &ders[(s + 1) * dim..(s + 2) * dim];
    let s20 = &ders[(2 * s) * dim..(2 * s + 1) * dim];
    let l_ff = dot(s20, &n_dir);
    let m_ff = dot(s11, &n_dir);
    let n_ff = dot(s02, &n_dir);

    let inv_a = 1.0 / a;
    let inv_c = 1.0 / c_len;
    let j00 = inv_a;
    let j01 = -b * inv_a * inv_c;
    let j11 = inv_c;

    let w11 = j00 * j00 * l_ff;
    let w12 = j00 * (j01 * l_ff + j11 * m_ff);
    let w22 = j01 * (j01 * l_ff + j11 * m_ff) + j11 * (j01 * m_ff + j11 * n_ff);
    if !w11.is_finite() || !w12.is_finite() || !w22.is_finite() {
        return Ok(());
    }

    let (k1, k2, v1, v2) = sym_2x2_eigen(w11, w12, w22);
    let gamma = |kappa: f64| -> f64 {
        let dk = d_n * kappa;
        if dk.is_finite() && dk > 0.0 {
            (dk / (1.0 + dk)).clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    let g1 = gamma(k1);
    let g2 = gamma(k2);
    if g1 > 0.0 {
        let mut e1 = vec![0.0_f64; dim];
        for d in 0..dim {
            e1[d] = v1[0] * t1[d] + v1[1] * t2[d];
        }
        for r in 0..dim {
            for c in 0..dim {
                metric_out[r * dim + c] += g1 * e1[r] * e1[c];
            }
        }
    }
    if g2 > 0.0 {
        let mut e2 = vec![0.0_f64; dim];
        for d in 0..dim {
            e2[d] = v2[0] * t1[d] + v2[1] * t2[d];
        }
        for r in 0..dim {
            for c in 0..dim {
                metric_out[r * dim + c] += g2 * e2[r] * e2[c];
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn assemble_metric_system_nd(
    surface: &NurbsSurface,
    us: &[f64],
    vs: &[f64],
    norm_pts: &[f64],
    weights: Option<&[f64]>,
    dim: usize,
    degree_u: usize,
    degree_v: usize,
    nu: usize,
    nv: usize,
    knots_u: &[f64],
    knots_v: &[f64],
    fairness: &[(usize, usize, f64)],
    smoothing_lambda: f64,
    reparam: ScatteredReparamMode,
    nullspace: Option<&FairnessNullspace>,
) -> Result<MetricSystemNd, NurbsError> {
    let rows = eval_basis_rows_2d(us, vs, knots_u, knots_v, degree_u, degree_v, nu, nv)?;
    let m = rows.spans_u.len();
    let n_total = nu * nv;
    let n_sys = n_total.checked_mul(dim).ok_or(NurbsError::InvalidRange {
        reason: "metric system size overflows usize",
    })?;
    let dim_sq = dim.checked_mul(dim).ok_or(NurbsError::InvalidRange {
        reason: "metric block size overflows usize",
    })?;
    let p1 = degree_u + 1;
    let q1 = degree_v + 1;
    let order = if reparam == ScatteredReparamMode::Sdm {
        2
    } else {
        1
    };
    let u_dom = surface.domain_u();
    let v_dom = surface.domain_v();
    let du_tol = safe_dom_tol(u_dom.0, u_dom.1);
    let dv_tol = safe_dom_tol(v_dom.0, v_dom.1);
    let kinks_u = collect_crease_knots(knots_u, degree_u, nu);
    let kinks_v = collect_crease_knots(knots_v, degree_v, nv);
    let mut scratch = surface.new_ders_scratch(order)?;

    let wu = degree_u
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or(NurbsError::InvalidRange {
            reason: "band width overflows usize",
        })?;
    let wv = degree_v
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or(NurbsError::InvalidRange {
            reason: "band width overflows usize",
        })?;
    let slot_per_cp = wu.checked_mul(wv);
    let mut grad = try_vec_zero(n_sys, "metric gradient buffer exceeds available memory")?;
    let mut diag = try_vec_zero(n_sys, "metric diagonal buffer exceeds available memory")?;
    let mut mass = try_vec_zero(n_total, "metric support buffer exceeds available memory")?;
    let mut phi_max = try_vec_zero(n_total, "metric support buffer exceeds available memory")?;
    let mut cp_diag = try_vec_zero(n_total, "metric support buffer exceeds available memory")?;
    let direct_elems = slot_per_cp
        .and_then(|s| n_total.checked_mul(s))
        .and_then(|s| s.checked_mul(dim_sq));
    let use_direct = direct_elems.is_some_and(|sz| sz <= DIRECT_ACCUM_MAX_ELEMS);

    let mut triplets = Vec::new();
    let mut diag_indices = vec![usize::MAX; n_sys];
    let mut metric_k = vec![0.0_f64; dim_sq];
    let mut res_k = vec![0.0_f64; dim];
    let mut mr_k = vec![0.0_f64; dim];

    if use_direct {
        let slot_per_cp = slot_per_cp.unwrap();
        let mut band = try_vec_zero(
            direct_elems.unwrap(),
            "metric band buffer exceeds available memory",
        )?;
        for k in 0..m {
            let wk = point_weight_at(weights, k);
            if wk == 0.0 {
                continue;
            }
            compute_point_metric_nd(
                surface,
                us[k],
                vs[k],
                &norm_pts[k * dim..(k + 1) * dim],
                dim,
                reparam,
                u_dom,
                v_dom,
                du_tol,
                dv_tol,
                &kinks_u,
                &kinks_v,
                &mut scratch,
                &mut metric_k,
                &mut res_k,
            )?;
            for d1 in 0..dim {
                let mut acc = 0.0_f64;
                for d2 in 0..dim {
                    acc += metric_k[d1 * dim + d2] * res_k[d2];
                }
                mr_k[d1] = acc;
            }
            let iu0 = rows.spans_u[k] - degree_u;
            let iv0 = rows.spans_v[k] - degree_v;
            let bu = &rows.vals_u[k * p1..(k + 1) * p1];
            let bv = &rows.vals_v[k * q1..(k + 1) * q1];
            for (a, &bu_a) in bu.iter().enumerate() {
                let i1 = iu0 + a;
                if bu_a == 0.0 {
                    continue;
                }
                for (b, &bv_b) in bv.iter().enumerate() {
                    let j1 = iv0 + b;
                    let phi_1 = bu_a * bv_b;
                    if phi_1 == 0.0 {
                        continue;
                    }
                    let r = i1 * nv + j1;
                    let w_phi1 = wk * phi_1;
                    mass[r] += w_phi1;
                    cp_diag[r] += w_phi1 * phi_1;
                    if phi_1 > phi_max[r] {
                        phi_max[r] = phi_1;
                    }
                    for d in 0..dim {
                        grad[r * dim + d] += w_phi1 * mr_k[d];
                    }
                    let cp_off = r * slot_per_cp;
                    for (a2, &bu_a2) in bu.iter().enumerate().take(a + 1) {
                        let i2 = iu0 + a2;
                        let di = i2 + degree_u - i1;
                        if bu_a2 == 0.0 {
                            continue;
                        }
                        let b2_lim = if a2 == a { b + 1 } else { q1 };
                        for (b2, &bv_b2) in bv.iter().enumerate().take(b2_lim) {
                            let j2 = iv0 + b2;
                            let phi_2 = bu_a2 * bv_b2;
                            if phi_2 == 0.0 {
                                continue;
                            }
                            let dj = j2 + degree_v - j1;
                            let coeff = w_phi1 * phi_2;
                            let blk_off = (cp_off + di * wv + dj) * dim_sq;
                            for idx in 0..dim_sq {
                                band[blk_off + idx] += coeff * metric_k[idx];
                            }
                        }
                    }
                }
            }
        }
        for i1 in 0..nu {
            for j1 in 0..nv {
                let r = i1 * nv + j1;
                let cp_off = r * slot_per_cp;
                for di in 0..wu {
                    let Some(i2) = (i1 + di).checked_sub(degree_u) else {
                        continue;
                    };
                    if i2 >= nu {
                        continue;
                    }
                    for dj in 0..wv {
                        let Some(j2) = (j1 + dj).checked_sub(degree_v) else {
                            continue;
                        };
                        if j2 >= nv {
                            continue;
                        }
                        let c = i2 * nv + j2;
                        if r < c {
                            continue;
                        }
                        let blk_off = (cp_off + di * wv + dj) * dim_sq;
                        for d1 in 0..dim {
                            let rr = r * dim + d1;
                            let d2_lim = if r == c { d1 + 1 } else { dim };
                            for d2 in 0..d2_lim {
                                let cc = c * dim + d2;
                                let v = band[blk_off + d1 * dim + d2];
                                if rr == cc {
                                    diag[rr] = v;
                                    diag_indices[rr] = triplets.len();
                                    triplets.push((rr, cc, v));
                                } else if v != 0.0 {
                                    triplets.push((rr, cc, v));
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        triplets
            .try_reserve(n_sys)
            .map_err(|_| NurbsError::InvalidRange {
                reason: "metric triplet buffer exceeds available memory",
            })?;
        for (rr, slot) in diag_indices.iter_mut().enumerate().take(n_sys) {
            *slot = triplets.len();
            triplets.push((rr, rr, 0.0));
        }
        for k in 0..m {
            let wk = point_weight_at(weights, k);
            if wk == 0.0 {
                continue;
            }
            compute_point_metric_nd(
                surface,
                us[k],
                vs[k],
                &norm_pts[k * dim..(k + 1) * dim],
                dim,
                reparam,
                u_dom,
                v_dom,
                du_tol,
                dv_tol,
                &kinks_u,
                &kinks_v,
                &mut scratch,
                &mut metric_k,
                &mut res_k,
            )?;
            for d1 in 0..dim {
                let mut acc = 0.0_f64;
                for d2 in 0..dim {
                    acc += metric_k[d1 * dim + d2] * res_k[d2];
                }
                mr_k[d1] = acc;
            }
            let iu0 = rows.spans_u[k] - degree_u;
            let iv0 = rows.spans_v[k] - degree_v;
            let bu = &rows.vals_u[k * p1..(k + 1) * p1];
            let bv = &rows.vals_v[k * q1..(k + 1) * q1];
            for (a, &bu_a) in bu.iter().enumerate() {
                let i1 = iu0 + a;
                for (b, &bv_b) in bv.iter().enumerate() {
                    let j1 = iv0 + b;
                    let phi_1 = bu_a * bv_b;
                    if phi_1 == 0.0 {
                        continue;
                    }
                    let r = i1 * nv + j1;
                    let w_phi1 = wk * phi_1;
                    mass[r] += w_phi1;
                    cp_diag[r] += w_phi1 * phi_1;
                    if phi_1 > phi_max[r] {
                        phi_max[r] = phi_1;
                    }
                    for d in 0..dim {
                        grad[r * dim + d] += w_phi1 * mr_k[d];
                    }
                    for (a2, &bu_a2) in bu.iter().enumerate().take(a + 1) {
                        let i2 = iu0 + a2;
                        let b2_lim = if a2 == a { b + 1 } else { q1 };
                        for (b2, &bv_b2) in bv.iter().enumerate().take(b2_lim) {
                            let j2 = iv0 + b2;
                            let phi_2 = bu_a2 * bv_b2;
                            if phi_2 == 0.0 {
                                continue;
                            }
                            let c = i2 * nv + j2;
                            let coeff = w_phi1 * phi_2;
                            for d1 in 0..dim {
                                let rr = r * dim + d1;
                                let d2_lim = if r == c { d1 + 1 } else { dim };
                                for d2 in 0..d2_lim {
                                    let cc = c * dim + d2;
                                    let v = coeff * metric_k[d1 * dim + d2];
                                    if rr == cc {
                                        diag[rr] += v;
                                        triplets[diag_indices[rr]].2 += v;
                                    } else if v != 0.0 {
                                        triplets.push((rr, cc, v));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let max_data_diag = diag.iter().copied().fold(0.0_f64, f64::max);
    let max_cp_diag = cp_diag.iter().copied().fold(0.0_f64, f64::max);
    let mut has_unsupported = false;
    for r in 0..n_total {
        let mut s_cp = 0.0_f64;
        for d in 0..dim {
            s_cp += diag[r * dim + d];
        }
        if s_cp <= 1e-15 * max_data_diag
            || mass[r] == 0.0
            || phi_max[r] < MIN_BASIS_SUPPORT
            || (cp_diag[r] <= 1e-12 * max_cp_diag && cp_diag[r] / mass[r] < MIN_BASIS_SUPPORT)
        {
            has_unsupported = true;
            break;
        }
    }

    if smoothing_lambda > 0.0 {
        // Use the same units on both sides of the LM system if restoring
        // the physical penalty would overflow the matrix.
        let smoothing_lambda = if !(smoothing_lambda * fairness_max_diag(fairness)).is_finite() {
            for (_, _, v) in &mut triplets {
                *v /= smoothing_lambda;
            }
            for v in diag.iter_mut().chain(grad.iter_mut()) {
                *v /= smoothing_lambda;
            }
            1.0
        } else {
            smoothing_lambda
        };
        let (_, ep) =
            deflated_fairness_energy_and_grad(surface.ctrlpts(), dim, fairness, nullspace);
        for (g_slot, &ep_val) in grad.iter_mut().zip(ep.iter()) {
            *g_slot += smoothing_lambda * ep_val;
        }
        for &(r, c, v) in fairness {
            if v == 0.0 {
                continue;
            }
            let lv = smoothing_lambda * v;
            if !lv.is_finite() {
                return Err(NurbsError::InvalidRange {
                    reason: "scaled smoothing_lambda overflowed fairness matrix",
                });
            }
            for d in 0..dim {
                let rr = r * dim + d;
                let cc = c * dim + d;
                if rr == cc {
                    diag[rr] += lv;
                    triplets[diag_indices[rr]].2 += lv;
                } else {
                    triplets.push((rr, cc, lv));
                }
            }
        }
    } else if has_unsupported && max_data_diag > 0.0 {
        let fallback = surface_fairness_lower_triplets(
            knots_u,
            degree_u,
            nu,
            knots_v,
            degree_v,
            nv,
            0.0,
            [&[]; 2],
        )?;
        let fairness = fallback.entries.as_slice();
        let fair_diag = fairness_max_diag(fairness);
        if fair_diag > 0.0 {
            let hole_lam = 1e-10 * (max_data_diag / fair_diag);
            if hole_lam.is_finite() && hole_lam > 0.0 {
                let (_, ep) =
                    deflated_fairness_energy_and_grad(surface.ctrlpts(), dim, fairness, nullspace);
                for (g_slot, &ep_val) in grad.iter_mut().zip(ep.iter()) {
                    *g_slot += hole_lam * ep_val;
                }
                for &(r, c, v) in fairness {
                    if v == 0.0 {
                        continue;
                    }
                    let lv = hole_lam * v;
                    for d in 0..dim {
                        let rr = r * dim + d;
                        let cc = c * dim + d;
                        if rr == cc {
                            diag[rr] += lv;
                            triplets[diag_indices[rr]].2 += lv;
                        } else {
                            triplets.push((rr, cc, lv));
                        }
                    }
                }
            }
        }
    }

    let max_diag = diag.into_iter().fold(0.0_f64, f64::max);
    Ok(MetricSystemNd {
        triplets,
        diag_indices,
        grad,
        max_diag,
    })
}

#[allow(clippy::too_many_arguments)]
fn eval_scattered_objective(
    surface: &NurbsSurface,
    us: &[f64],
    vs: &[f64],
    norm_pts: &[f64],
    weights: Option<&[f64]>,
    fairness: &[(usize, usize, f64)],
    smoothing_lambda: f64,
    nullspace: Option<&FairnessNullspace>,
) -> Result<(f64, Vec<f64>), NurbsError> {
    let dim = surface.dim();
    let m = us.len();
    let evals = surface.eval_batch(us, vs)?;
    let mut dists = vec![0.0_f64; m];
    let mut data_cost = 0.0_f64;
    for k in 0..m {
        let wk = point_weight_at(weights, k);
        if wk <= 0.0 {
            continue;
        }
        let d = dist(&evals[k * dim..(k + 1) * dim], &norm_pts[k * dim..(k + 1) * dim]);
        data_cost += 0.5 * wk * d * d;
        dists[k] = d;
    }
    let reg_cost = if smoothing_lambda > 0.0 {
        let (e_val, _) =
            deflated_fairness_energy_and_grad(surface.ctrlpts(), dim, fairness, nullspace);
        smoothing_lambda * e_val
    } else {
        0.0
    };
    Ok((data_cost + reg_cost, dists))
}

#[allow(clippy::too_many_arguments)]
fn eval_projected_objective(
    surface: &NurbsSurface,
    norm_pts: &[f64],
    init_us: &[f64],
    init_vs: &[f64],
    weights: Option<&[f64]>,
    active_indices: &[usize],
    has_zero_weights: bool,
    fairness: &[(usize, usize, f64)],
    smoothing_lambda: f64,
    nullspace: Option<&FairnessNullspace>,
) -> Result<ProjectedObjective, NurbsError> {
    let dim = surface.dim();
    let m = init_us.len();
    let proj_opts = SurfaceProjectionOptions {
        init_uv: None,
        point_tol: 1e-13,
        cosine_tol: 1e-13,
        max_iter: 32,
        samples_per_span_u: 2,
        samples_per_span_v: 2,
        top_k: 1,
    };
    let (params_u, params_v, dists) = if !has_zero_weights {
        let proj =
            surface.project_points_batch_with_inits(norm_pts, init_us, init_vs, Some(proj_opts))?;
        (proj.params_u, proj.params_v, proj.distances)
    } else {
        let m_act = active_indices.len();
        let mut act_pts = Vec::with_capacity(m_act * dim);
        let mut act_u = Vec::with_capacity(m_act);
        let mut act_v = Vec::with_capacity(m_act);
        for &k in active_indices {
            act_pts.extend_from_slice(&norm_pts[k * dim..(k + 1) * dim]);
            act_u.push(init_us[k]);
            act_v.push(init_vs[k]);
        }
        let proj = surface.project_points_batch_with_inits(
            &act_pts,
            &act_u,
            &act_v,
            Some(proj_opts),
        )?;
        let mut pu = init_us.to_vec();
        let mut pv = init_vs.to_vec();
        let mut ds = vec![0.0_f64; m];
        for (pos, &k) in active_indices.iter().enumerate() {
            pu[k] = proj.params_u[pos];
            pv[k] = proj.params_v[pos];
            ds[k] = proj.distances[pos];
        }
        (pu, pv, ds)
    };
    let mut data_cost = 0.0_f64;
    for (k, &d) in dists.iter().enumerate() {
        let wk = point_weight_at(weights, k);
        if wk > 0.0 {
            data_cost += 0.5 * wk * d * d;
        }
    }
    let reg_cost = if smoothing_lambda > 0.0 {
        let (e_val, _) =
            deflated_fairness_energy_and_grad(surface.ctrlpts(), dim, fairness, nullspace);
        smoothing_lambda * e_val
    } else {
        0.0
    };
    Ok(ProjectedObjective {
        params_u,
        params_v,
        cost: data_cost + reg_cost,
        dists,
    })
}

fn padded_param_domain(knots: &[f64], degree: usize, n_ctrl: usize, use_pad: bool) -> (f64, f64) {
    let dom = (knots[degree], knots[n_ctrl]);
    if !use_pad {
        return dom;
    }
    let Some(first_frac) = safe_norm_ratio(knots[degree + 1], dom.0, dom.1) else {
        return dom;
    };
    let Some(last_pos) = safe_norm_ratio(knots[n_ctrl - 1], dom.0, dom.1) else {
        return dom;
    };
    let last_frac = (1.0 - last_pos).max(0.0);
    let max_pad = 0.04_f64 / (degree as f64 / 3.0).max(1.0);
    let pad = max_pad.min(0.25 * first_frac).min(0.25 * last_frac);
    if pad <= 0.0 {
        dom
    } else {
        (
            interp_domain(dom.0, dom.1, pad),
            interp_domain(dom.0, dom.1, 1.0 - pad),
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn parameterize_scattered_surface(
    norm_pts: &[f64],
    dim: usize,
    degree_u: usize,
    degree_v: usize,
    nu: usize,
    nv: usize,
    knots_u: &[f64],
    knots_v: &[f64],
    init_mode: SurfaceInitMode,
    weights: Option<&[f64]>,
    fairness: &[(usize, usize, f64)],
    smoothing_lambda: f64,
    nullspace: Option<&FairnessNullspace>,
    init_params: Option<(&[f64], &[f64])>,
    initial_surface: Option<&NurbsSurface>,
    raw_points: &[f64],
    use_pad: bool,
) -> Result<(Vec<f64>, Vec<f64>), NurbsError> {
    let m = norm_pts.len() / dim;
    let u_dom = (knots_u[degree_u], knots_u[nu]);
    let v_dom = (knots_v[degree_v], knots_v[nv]);
    let eff_u_dom = padded_param_domain(knots_u, degree_u, nu, use_pad);
    let eff_v_dom = padded_param_domain(knots_v, degree_v, nv, use_pad);

    if let Some((us, vs)) = init_params {
        if us.len() != m || vs.len() != m {
            return Err(NurbsError::InvalidParameters {
                reason: "init_params lengths must match number of points",
            });
        }
        for &u in us {
            if !u.is_finite() || u < u_dom.0 || u > u_dom.1 {
                return Err(NurbsError::ParameterOutOfDomain {
                    u,
                    start: u_dom.0,
                    end: u_dom.1,
                });
            }
        }
        for &v in vs {
            if !v.is_finite() || v < v_dom.0 || v > v_dom.1 {
                return Err(NurbsError::ParameterVOutOfDomain {
                    v,
                    start: v_dom.0,
                    end: v_dom.1,
                });
            }
        }
        return Ok((us.to_vec(), vs.to_vec()));
    }

    if let Some(surf) = initial_surface {
        if surf.dim() != dim {
            return Err(NurbsError::InvalidParameters {
                reason: "initial_surface dimension must match points dimension",
            });
        }
        let proj = surf.project_points_batch(raw_points, None)?;
        let (su_min, su_max) = surf.domain_u();
        let (sv_min, sv_max) = surf.domain_v();
        let mut us = Vec::with_capacity(m);
        for &u in &proj.params_u {
            let t = safe_norm_ratio(u, su_min, su_max).ok_or(NurbsError::InvalidParameters {
                reason: "initial_surface domain_u must have strictly positive span",
            })?;
            us.push(interp_domain(u_dom.0, u_dom.1, t));
        }
        let mut vs = Vec::with_capacity(m);
        for &v in &proj.params_v {
            let t = safe_norm_ratio(v, sv_min, sv_max).ok_or(NurbsError::InvalidParameters {
                reason: "initial_surface domain_v must have strictly positive span",
            })?;
            vs.push(interp_domain(v_dom.0, v_dom.1, t));
        }
        return Ok((us, vs));
    }

    if matches!(init_mode, SurfaceInitMode::Cylinder | SurfaceInitMode::Sphere) && dim != 3 {
        return Err(NurbsError::InvalidParameters {
            reason: "cylinder and sphere init_mode require spatial dimension 3",
        });
    }
    let PcaFrame { mean, evecs } = pca_frame(norm_pts, m, dim, weights)?;

    match init_mode {
        SurfaceInitMode::Plane => {
            parameterize_plane(norm_pts, m, dim, weights, &mean, &evecs, eff_u_dom, eff_v_dom)
                .ok_or(NurbsError::InvalidParameters {
                    reason: "scattered points are degenerate for planar parameterization",
                })
        }
        SurfaceInitMode::Cylinder => parameterize_cylinder(
            norm_pts, m, weights, &mean, &evecs, eff_u_dom, eff_v_dom,
        )
        .or_else(|| {
            parameterize_plane(norm_pts, m, dim, weights, &mean, &evecs, eff_u_dom, eff_v_dom)
        })
        .ok_or(NurbsError::InvalidParameters {
            reason: "scattered points are degenerate for cylindrical parameterization",
        }),
        SurfaceInitMode::Sphere => {
            parameterize_sphere(norm_pts, m, weights, &mean, &evecs, eff_u_dom, eff_v_dom)
                .or_else(|| {
                    parameterize_plane(
                        norm_pts, m, dim, weights, &mean, &evecs, eff_u_dom, eff_v_dom,
                    )
                })
                .ok_or(NurbsError::InvalidParameters {
                    reason: "scattered points are degenerate for spherical parameterization",
                })
        }
        SurfaceInitMode::Auto => {
            if dim != 3 {
                return parameterize_plane(
                    norm_pts, m, dim, weights, &mean, &evecs, eff_u_dom, eff_v_dom,
                )
                .ok_or(NurbsError::InvalidParameters {
                    reason: "scattered points are degenerate for planar parameterization",
                });
            }
            let candidates = [
                (
                    0.95_f64,
                    parameterize_plane(
                        norm_pts, m, dim, weights, &mean, &evecs, eff_u_dom, eff_v_dom,
                    ),
                ),
                (
                    1.0_f64,
                    parameterize_cylinder(
                        norm_pts, m, weights, &mean, &evecs, eff_u_dom, eff_v_dom,
                    ),
                ),
                (
                    1.0_f64,
                    parameterize_sphere(
                        norm_pts, m, weights, &mean, &evecs, eff_u_dom, eff_v_dom,
                    ),
                ),
            ];
            let mut best_score = f64::INFINITY;
            let mut best: Option<(Vec<f64>, Vec<f64>)> = None;
            let mut fatal_err: Option<NurbsError> = None;
            let mut last_singular: Option<NurbsError> = None;
            for (bias, cand) in candidates {
                let Some((us, vs)) = cand else {
                    continue;
                };
                match solve_pdm_surface(
                    &us,
                    &vs,
                    norm_pts,
                    weights,
                    dim,
                    degree_u,
                    degree_v,
                    nu,
                    nv,
                    knots_u,
                    knots_v,
                    fairness,
                    smoothing_lambda,
                    nullspace,
                ) {
                    Ok(cp) => {
                        if let Ok(surf) = NurbsSurface::new(
                            degree_u,
                            degree_v,
                            nu,
                            nv,
                            dim,
                            cp,
                            knots_u.to_vec(),
                            knots_v.to_vec(),
                            None,
                        ) {
                            if let Ok((_, dists)) = eval_scattered_objective(
                                &surf,
                                &us,
                                &vs,
                                norm_pts,
                                weights,
                                fairness,
                                0.0,
                                nullspace,
                            ) {
                                let (_, rms) = weighted_max_rms(&dists, weights);
                                let score = bias * rms;
                                if score.is_finite() && score < best_score {
                                    best_score = score;
                                    best = Some((us, vs));
                                }
                            }
                        }
                    }
                    Err(e @ NurbsError::SingularSystem { .. }) => {
                        if last_singular.is_none() {
                            last_singular = Some(e);
                        }
                    }
                    Err(e) => {
                        if fatal_err.is_none() {
                            fatal_err = Some(e);
                        }
                    }
                }
            }
            if let Some(pair) = best {
                return Ok(pair);
            }
            if let Some(err) = fatal_err {
                return Err(err);
            }
            if let Some(err) = last_singular {
                return Err(err);
            }
            Err(NurbsError::InvalidParameters {
                reason: "scattered points are degenerate for automatic parameterization",
            })
        }
    }
}

pub(crate) fn validate_and_scale_point_weights(
    point_weights: Option<&[f64]>,
    m: usize,
    smoothing_lambda: f64,
) -> Result<(Option<Vec<f64>>, f64), NurbsError> {
    let Some(ws) = point_weights else {
        return Ok((None, smoothing_lambda));
    };
    if ws.len() != m {
        return Err(NurbsError::InvalidWeightsLength {
            expected: m,
            actual: ws.len(),
        });
    }
    let mut max_w = 0.0_f64;
    for (idx, &w) in ws.iter().enumerate() {
        if !w.is_finite() || w < 0.0 {
            return Err(NurbsError::NonPositiveWeight {
                index: idx,
                weight: w,
            });
        }
        if w > max_w {
            max_w = w;
        }
    }
    if max_w == 0.0 {
        return Err(NurbsError::InvalidParameters {
            reason: "point_weights must contain at least one positive weight",
        });
    }
    if max_w == 1.0 {
        return Ok((Some(ws.to_vec()), smoothing_lambda));
    }
    let scaled_ws: Vec<f64> = ws.iter().map(|&w| w / max_w).collect();
    let scaled_lam = if smoothing_lambda == 0.0 {
        0.0
    } else {
        let s = smoothing_lambda / max_w;
        if !s.is_finite() || s == 0.0 {
            return Err(NurbsError::InvalidRange {
                reason: "scaled smoothing_lambda overflowed or underflowed",
            });
        }
        s
    };
    Ok((Some(scaled_ws), scaled_lam))
}

#[allow(clippy::too_many_arguments)]
pub fn fit_scattered_surface(
    points: &[f64],
    dim: usize,
    degree_u: usize,
    degree_v: usize,
    num_ctrlpts_u: usize,
    num_ctrlpts_v: usize,
    opts: Option<&ScatteredSurfaceFitOptions>,
    point_weights: Option<&[f64]>,
    init_params: Option<(&[f64], &[f64])>,
    initial_surface: Option<&NurbsSurface>,
    knots_u: Option<&[f64]>,
    knots_v: Option<&[f64]>,
) -> Result<ScatteredSurfaceFitResult, NurbsError> {
    let options = opts.cloned().unwrap_or_default();
    validate_scattered_options(&options)?;
    if init_params.is_some() && initial_surface.is_some() {
        return Err(NurbsError::InvalidParameters {
            reason: "cannot specify both init_params and initial_surface",
        });
    }
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if points.is_empty() {
        return Err(NurbsError::EmptyControlPoints);
    }
    if points.len() % dim != 0 {
        return Err(NurbsError::InvalidParameters {
            reason: "points length must be a multiple of dim",
        });
    }
    if let Some(surf) = initial_surface {
        if surf.dim() != dim {
            return Err(NurbsError::InvalidParameters {
                reason: "initial_surface dimension must match points dimension",
            });
        }
    }
    if matches!(
        options.reparam,
        ScatteredReparamMode::Tdm | ScatteredReparamMode::Sdm
    ) && dim < 3
    {
        return Err(NurbsError::InvalidParameters {
            reason: "tdm and sdm reparameterization require spatial dimension >= 3",
        });
    }
    const MAX_SCATTERED_CTRLPTS: usize = 4_000_000;
    let m = points.len() / dim;
    let n_total = num_ctrlpts_u
        .checked_mul(num_ctrlpts_v)
        .ok_or(NurbsError::InvalidRange {
            reason: "surface control net size overflows usize",
        })?;
    if n_total > MAX_SCATTERED_CTRLPTS {
        return Err(NurbsError::InvalidRange {
            reason: "surface control net size exceeds available memory",
        });
    }
    let _ = n_total.checked_mul(dim).ok_or(NurbsError::InvalidRange {
        reason: "surface control buffer size overflows usize",
    })?;

    let (scaled_weights, eff_lambda) =
        validate_and_scale_point_weights(point_weights, m, options.smoothing_lambda)?;
    let w_ref = scaled_weights.as_deref();
    let norm_data = normalize_weighted_points(points, dim, w_ref)?;

    let (ku, kv) = resolve_surface_fit_knots(
        degree_u,
        degree_v,
        num_ctrlpts_u,
        num_ctrlpts_v,
        knots_u,
        knots_v,
        init_params,
    )?;
    let (fairness, multiplier) = if eff_lambda == 0.0 {
        (Vec::new(), 0.0)
    } else {
        let penalty = surface_fairness_lower_triplets(
            &ku,
            degree_u,
            num_ctrlpts_u,
            &kv,
            degree_v,
            num_ctrlpts_v,
            eff_lambda,
            [&[]; 2],
        )?;
        (penalty.entries, penalty.multiplier)
    };
    if eff_lambda > 1.0 && !(eff_lambda * fairness_max_abs(&fairness)).is_finite() {
        return Err(NurbsError::InvalidRange {
            reason: "smoothing_lambda multiplied by fairness matrix overflows f64",
        });
    }
    let physical_lambda = eff_lambda;
    let eff_lambda = multiplier;
    let nullspace = build_affine_nullspace(
        &ku,
        &kv,
        degree_u,
        degree_v,
        num_ctrlpts_u,
        num_ctrlpts_v,
        &fairness,
        physical_lambda,
        [&[]; 2],
    );

    let (mut cur_u, mut cur_v) = parameterize_scattered_surface(
        &norm_data.points,
        dim,
        degree_u,
        degree_v,
        num_ctrlpts_u,
        num_ctrlpts_v,
        &ku,
        &kv,
        options.init_mode,
        w_ref,
        &fairness,
        eff_lambda,
        nullspace.as_ref(),
        init_params,
        initial_surface,
        points,
        options.reparam != ScatteredReparamMode::None && options.max_iter > 0,
    )?;

    let mut cur_cp = solve_pdm_surface(
        &cur_u,
        &cur_v,
        &norm_data.points,
        w_ref,
        dim,
        degree_u,
        degree_v,
        num_ctrlpts_u,
        num_ctrlpts_v,
        &ku,
        &kv,
        &fairness,
        eff_lambda,
        nullspace.as_ref(),
    )?;
    let mut cur_surf = NurbsSurface::new(
        degree_u,
        degree_v,
        num_ctrlpts_u,
        num_ctrlpts_v,
        dim,
        cur_cp.clone(),
        ku.clone(),
        kv.clone(),
        None,
    )?;

    if options.reparam == ScatteredReparamMode::None || options.max_iter == 0 {
        let (_, dists) = eval_scattered_objective(
            &cur_surf,
            &cur_u,
            &cur_v,
            &norm_data.points,
            w_ref,
            &fairness,
            eff_lambda,
            nullspace.as_ref(),
        )?;
        let (max_norm, rms_norm) = weighted_max_rms(&dists, w_ref);
        norm_data.unscale_ctrlpts(&mut cur_cp, dim);
        let surface = NurbsSurface::new(
            degree_u,
            degree_v,
            num_ctrlpts_u,
            num_ctrlpts_v,
            dim,
            cur_cp,
            ku,
            kv,
            None,
        )?;
        let (max_error, rms_error) = (max_norm * norm_data.scale, rms_norm * norm_data.scale);
        let converged = options.reparam == ScatteredReparamMode::None || max_norm <= options.tol;
        return Ok(ScatteredSurfaceFitResult {
            surface,
            params_u: cur_u,
            params_v: cur_v,
            max_error,
            rms_error,
            iterations: if options.reparam == ScatteredReparamMode::None {
                1
            } else {
                0
            },
            converged,
        });
    }

    let init_proj = eval_projected_objective(
        &cur_surf,
        &norm_data.points,
        &cur_u,
        &cur_v,
        w_ref,
        &norm_data.active_indices,
        norm_data.has_zero_weights,
        &fairness,
        eff_lambda,
        nullspace.as_ref(),
    )?;
    cur_u = init_proj.params_u;
    cur_v = init_proj.params_v;
    let mut cur_cost = init_proj.cost;
    let mut cur_dists = init_proj.dists;

    let total_weight = match w_ref {
        Some(ws) => ws.iter().copied().filter(|&w| w > 0.0).sum::<f64>(),
        None => m as f64,
    };
    let (init_max_norm, init_rms_norm) = weighted_max_rms(&cur_dists, w_ref);
    let mut iterations = 0usize;
    let mut converged = init_max_norm <= options.tol;
    let mut lm_mu = init_rms_norm.clamp(1e-6, 1e-3);

    if !converged {
        for iter in 0..options.max_iter {
            iterations = iter + 1;

            if options.reparam == ScatteredReparamMode::Pdm {
                let cand_cp = solve_pdm_surface(
                    &cur_u,
                    &cur_v,
                    &norm_data.points,
                    w_ref,
                    dim,
                    degree_u,
                    degree_v,
                    num_ctrlpts_u,
                    num_ctrlpts_v,
                    &ku,
                    &kv,
                    &fairness,
                    eff_lambda,
                    nullspace.as_ref(),
                )?;
                let mut accepted = false;
                let mut next_cp = cur_cp.clone();
                let mut next_surf = cur_surf.clone();
                let mut next_u = cur_u.clone();
                let mut next_v = cur_v.clone();
                let mut next_cost = cur_cost;
                let mut next_dists = cur_dists.clone();

                for &alpha in &[1.0_f64, 0.5, 0.25, 0.125] {
                    let trial_cp: Vec<f64> = if alpha == 1.0 {
                        cand_cp.clone()
                    } else {
                        cur_cp
                            .iter()
                            .zip(cand_cp.iter())
                            .map(|(&a, &b)| a + alpha * (b - a))
                            .collect()
                    };
                    let trial_surf = NurbsSurface::new(
                        degree_u,
                        degree_v,
                        num_ctrlpts_u,
                        num_ctrlpts_v,
                        dim,
                        trial_cp.clone(),
                        ku.clone(),
                        kv.clone(),
                        None,
                    )?;
                    let trial_proj = eval_projected_objective(
                        &trial_surf,
                        &norm_data.points,
                        &cur_u,
                        &cur_v,
                        w_ref,
                        &norm_data.active_indices,
                        norm_data.has_zero_weights,
                        &fairness,
                        eff_lambda,
                        nullspace.as_ref(),
                    )?;
                    if trial_proj.cost <= cur_cost * (1.0 + 1e-15) {
                        accepted = true;
                        next_cp = trial_cp;
                        next_surf = trial_surf;
                        next_u = trial_proj.params_u;
                        next_v = trial_proj.params_v;
                        next_cost = trial_proj.cost;
                        next_dists = trial_proj.dists;
                        break;
                    }
                }

                if !accepted {
                    converged = weighted_max_rms(&cur_dists, w_ref).0 <= options.tol;
                    break;
                }

                let rel_drop = if cur_cost > 0.0 {
                    (cur_cost - next_cost).max(0.0) / cur_cost
                } else {
                    0.0
                };
                let mut max_cp_step = 0.0_f64;
                for (&a, &b) in cur_cp.iter().zip(next_cp.iter()) {
                    let d = (b - a).abs();
                    if d > max_cp_step {
                        max_cp_step = d;
                    }
                }
                cur_cp = next_cp;
                cur_surf = next_surf;
                cur_u = next_u;
                cur_v = next_v;
                cur_cost = next_cost;
                cur_dists = next_dists;

                let (max_norm, _) = weighted_max_rms(&cur_dists, w_ref);
                let rel_tol = options.tol.max(1e-14);
                if max_norm <= options.tol || (rel_drop <= rel_tol && max_cp_step <= options.tol) {
                    converged = true;
                    break;
                }
                continue;
            }

            let mut sys = assemble_metric_system_nd(
                &cur_surf,
                &cur_u,
                &cur_v,
                &norm_data.points,
                w_ref,
                dim,
                degree_u,
                degree_v,
                num_ctrlpts_u,
                num_ctrlpts_v,
                &ku,
                &kv,
                &fairness,
                eff_lambda,
                options.reparam,
                nullspace.as_ref(),
            )?;
            let grad_inf = sys
                .grad
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            let n_sys = sys.grad.len();
            let neg_grad: Vec<f64> = sys.grad.iter().map(|&v| -v).collect();
            let mut accepted = false;
            let mut step_inf = 0.0_f64;
            let mut next_cp = cur_cp.clone();
            let mut next_surf = cur_surf.clone();
            let mut next_u = cur_u.clone();
            let mut next_v = cur_v.clone();
            let mut next_cost = cur_cost;
            let mut next_dists = cur_dists.clone();

            if sys.max_diag > 0.0 {
                let plan = SparseSymbolicPlan::analyze_lower(n_sys, &sys.triplets)?;
                let base_diag: Vec<f64> = sys
                    .diag_indices
                    .iter()
                    .map(|&idx| sys.triplets[idx].2)
                    .collect();
                let diag_floor = 0.1 * sys.max_diag;

                for _ in 0..LM_MAX_TRIALS {
                    let mut finite_diag = true;
                    for (i, &t_idx) in sys.diag_indices.iter().enumerate() {
                        let scale_i = base_diag[i].max(diag_floor);
                        let d_val = base_diag[i] + lm_mu * scale_i;
                        if !d_val.is_finite() {
                            finite_diag = false;
                            break;
                        }
                        sys.triplets[t_idx].2 = d_val;
                    }
                    if !finite_diag {
                        break;
                    }
                    let dp = match plan
                        .factor_numeric(&sys.triplets, LinalgPar::Seq)
                        .and_then(|f| f.solve_multi(&neg_grad, 1, LinalgPar::Seq))
                    {
                        Ok(v) => v,
                        Err(_) => {
                            lm_mu = (lm_mu * 5.0).min(LM_MAX_DAMPING);
                            continue;
                        }
                    };

                    for &alpha in &[1.0_f64, 0.5] {
                        let mut trial_cp = Vec::with_capacity(n_sys);
                        let mut local_step_inf = 0.0_f64;
                        for i in 0..n_sys {
                            let d = alpha * dp[i];
                            trial_cp.push(cur_cp[i] + d);
                            let ad = d.abs();
                            if ad > local_step_inf {
                                local_step_inf = ad;
                            }
                        }
                        let trial_surf = NurbsSurface::new(
                            degree_u,
                            degree_v,
                            num_ctrlpts_u,
                            num_ctrlpts_v,
                            dim,
                            trial_cp.clone(),
                            ku.clone(),
                            kv.clone(),
                            None,
                        )?;
                        let trial_proj = eval_projected_objective(
                            &trial_surf,
                            &norm_data.points,
                            &cur_u,
                            &cur_v,
                            w_ref,
                            &norm_data.active_indices,
                            norm_data.has_zero_weights,
                            &fairness,
                            eff_lambda,
                            nullspace.as_ref(),
                        )?;
                        if trial_proj.cost < cur_cost {
                            let shrink = if alpha == 1.0 { 0.25 } else { 0.7 };
                            lm_mu = (lm_mu * shrink).clamp(LM_MIN_DAMPING, LM_MAX_DAMPING);
                            accepted = true;
                            step_inf = local_step_inf;
                            next_cp = trial_cp;
                            next_surf = trial_surf;
                            next_u = trial_proj.params_u;
                            next_v = trial_proj.params_v;
                            next_cost = trial_proj.cost;
                            next_dists = trial_proj.dists;
                            break;
                        }
                    }
                    if accepted {
                        break;
                    }
                    lm_mu = (lm_mu * 5.0).min(LM_MAX_DAMPING);
                }
            }

            if !accepted {
                if let Ok(pdm_cp) = solve_pdm_surface(
                    &cur_u,
                    &cur_v,
                    &norm_data.points,
                    w_ref,
                    dim,
                    degree_u,
                    degree_v,
                    num_ctrlpts_u,
                    num_ctrlpts_v,
                    &ku,
                    &kv,
                    &fairness,
                    eff_lambda,
                    nullspace.as_ref(),
                ) {
                    let trial_surf = NurbsSurface::new(
                        degree_u,
                        degree_v,
                        num_ctrlpts_u,
                        num_ctrlpts_v,
                        dim,
                        pdm_cp.clone(),
                        ku.clone(),
                        kv.clone(),
                        None,
                    )?;
                    let trial_proj = eval_projected_objective(
                        &trial_surf,
                        &norm_data.points,
                        &cur_u,
                        &cur_v,
                        w_ref,
                        &norm_data.active_indices,
                        norm_data.has_zero_weights,
                        &fairness,
                        eff_lambda,
                        nullspace.as_ref(),
                    )?;
                    if trial_proj.cost < cur_cost {
                        let mut local_step_inf = 0.0_f64;
                        for (&a, &b) in cur_cp.iter().zip(pdm_cp.iter()) {
                            let ad = (b - a).abs();
                            if ad > local_step_inf {
                                local_step_inf = ad;
                            }
                        }
                        accepted = true;
                        step_inf = local_step_inf;
                        next_cp = pdm_cp;
                        next_surf = trial_surf;
                        next_u = trial_proj.params_u;
                        next_v = trial_proj.params_v;
                        next_cost = trial_proj.cost;
                        next_dists = trial_proj.dists;
                        lm_mu = LM_INIT_DAMPING;
                    }
                }
            }

            if !accepted {
                converged = weighted_max_rms(&cur_dists, w_ref).0 <= options.tol
                    || grad_inf / total_weight <= options.tol * 1e-2;
                break;
            }

            let rel_drop = if cur_cost > 0.0 {
                (cur_cost - next_cost).max(0.0) / cur_cost
            } else {
                0.0
            };
            cur_cp = next_cp;
            cur_surf = next_surf;
            cur_u = next_u;
            cur_v = next_v;
            cur_cost = next_cost;
            cur_dists = next_dists;

            let (max_norm, _) = weighted_max_rms(&cur_dists, w_ref);
            let rel_tol = options.tol.max(1e-14);
            if max_norm <= options.tol
                || (rel_drop <= rel_tol && step_inf <= options.tol)
                || (grad_inf / total_weight <= options.tol * 1e-2 && rel_drop <= 1e-3)
            {
                converged = true;
                break;
            }
        }
    }

    let (max_norm, rms_norm) = weighted_max_rms(&cur_dists, w_ref);
    norm_data.unscale_ctrlpts(&mut cur_cp, dim);
    let surface = NurbsSurface::new(
        degree_u,
        degree_v,
        num_ctrlpts_u,
        num_ctrlpts_v,
        dim,
        cur_cp,
        ku,
        kv,
        None,
    )?;

    Ok(ScatteredSurfaceFitResult {
        surface,
        params_u: cur_u,
        params_v: cur_v,
        max_error: max_norm * norm_data.scale,
        rms_error: rms_norm * norm_data.scale,
        iterations,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_qr_distinguishes_uneven_support_from_dependent_columns() {
        // The last two samples separate the v and uv terms. Their small v
        // makes the raw last pivot ~1e-15, versus ~2e-12 after equilibration.
        let knots = [0.0, 0.0, 1.0, 1.0];
        let vs = [0.0, 0.0, 0.001, 0.001];
        for delta in [1e-12, 0.0] {
            let us = [0.0, 1.0, 0.5, 0.5 + delta];
            let rows = eval_basis_rows_2d(&us, &vs, &knots, &knots, 1, 1, 2, 2).unwrap();
            let points: Vec<_> = us.iter().zip(vs).flat_map(|(&u, v)| [u, v]).collect();
            let result = solve_pdm_dense_qr(&rows, &points, None, 2, 1, 1, 2, 2);
            if delta == 0.0 {
                assert!(matches!(result, Err(NurbsError::SingularSystem { .. })));
                continue;
            }
            let cp = result.unwrap();
            for (&u, v) in us.iter().zip(vs) {
                for (d, expected) in [u, v].into_iter().enumerate() {
                    let lo = (1.0 - v) * cp[d] + v * cp[2 + d];
                    let hi = (1.0 - v) * cp[4 + d] + v * cp[6 + d];
                    assert!(((1.0 - u) * lo + u * hi - expected).abs() < 1e-12);
                }
            }
        }
    }
}
