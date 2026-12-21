use crate::basis::{basis_funs_into, find_span, Side};
use crate::error::NurbsError;
use crate::fitting::{normalize_data, scaled_max_rms};
use crate::knot::{generate_uniform, validate_knot_vector};
use crate::linalg::{
    solve_dense_lu, solve_sparse_spd_multi_rhs, surface_fairness_energy_and_grad,
    surface_fairness_lower_triplets, symmetric_eigen_dense, LinalgPar, SparseSymbolicPlan,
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
const LM_INIT_DAMPING: f64 = 1e-4;
const LM_MIN_DAMPING: f64 = 1e-14;
const LM_MAX_DAMPING: f64 = 1e8;
const LM_MAX_TRIALS: usize = 12;

#[inline]
fn interp_domain(lo: f64, hi: f64, t: f64) -> f64 {
    let tc = t.clamp(0.0, 1.0);
    let span = hi - lo;
    let val = if span.is_finite() {
        lo + tc * span
    } else {
        (1.0 - tc) * lo + tc * hi
    };
    val.clamp(lo, hi)
}

fn validate_scattered_options(opts: &ScatteredSurfaceFitOptions) -> Result<(), NurbsError> {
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
                let half_span = 0.5 * hi - 0.5 * lo;
                if !half_span.is_finite() || half_span <= 0.0 {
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
                let half_span = 0.5 * hi - 0.5 * lo;
                if !half_span.is_finite() || half_span <= 0.0 {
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

fn map_linear_to_domain(vals: &[f64], dom_min: f64, dom_max: f64) -> Option<Vec<f64>> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in vals {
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
    let src_span = hi - lo;
    if !src_span.is_finite() || src_span <= 1e-14 {
        return None;
    }
    let mut out = Vec::with_capacity(vals.len());
    for &v in vals {
        let t = ((v - lo) / src_span).clamp(0.0, 1.0);
        out.push(interp_domain(dom_min, dom_max, t));
    }
    Some(out)
}

fn unwrap_angles_largest_gap(angles: &[f64]) -> Option<Vec<f64>> {
    let m = angles.len();
    if m < 2 {
        return None;
    }
    let mut sorted: Vec<f64> = angles.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mut max_gap = -1.0_f64;
    let mut cut = 0.0_f64;
    for i in 0..m {
        let a = sorted[i];
        let b = if i + 1 < m {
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
    let mut unwrapped = Vec::with_capacity(m);
    for &a in angles {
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

fn pca_frame(norm_pts: &[f64], m: usize, dim: usize) -> Result<PcaFrame, NurbsError> {
    let mut mean = vec![0.0_f64; dim];
    for pt in norm_pts.chunks_exact(dim) {
        for d in 0..dim {
            mean[d] += pt[d];
        }
    }
    let inv_m = 1.0 / m as f64;
    for v in &mut mean {
        *v *= inv_m;
    }
    let mut cov = vec![0.0_f64; dim * dim];
    for pt in norm_pts.chunks_exact(dim) {
        for a in 0..dim {
            let da = pt[a] - mean[a];
            for b in 0..=a {
                cov[a * dim + b] += da * (pt[b] - mean[b]);
            }
        }
    }
    for a in 0..dim {
        for b in 0..=a {
            let val = cov[a * dim + b] * inv_m;
            cov[a * dim + b] = val;
            cov[b * dim + a] = val;
        }
    }
    let (_, mut evecs) = symmetric_eigen_dense(&cov, dim, LinalgPar::Seq)?;
    for col in 0..dim {
        let mut sign = 1.0_f64;
        for row in 0..dim {
            let v = evecs[row * dim + col];
            if v.abs() >= 1e-12 {
                if v < 0.0 {
                    sign = -1.0;
                }
                break;
            }
        }
        if sign < 0.0 {
            for row in 0..dim {
                evecs[row * dim + col] = -evecs[row * dim + col];
            }
        }
    }
    Ok(PcaFrame { mean, evecs })
}

fn parameterize_plane(
    norm_pts: &[f64],
    m: usize,
    dim: usize,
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
    for pt in norm_pts.chunks_exact(dim) {
        let mut s = 0.0_f64;
        let mut t = 0.0_f64;
        for d in 0..dim {
            let delta = pt[d] - mean[d];
            s += delta * evecs[d * dim + col_u];
            t += delta * evecs[d * dim + col_v];
        }
        s_vals.push(s);
        t_vals.push(t);
    }
    let us = map_linear_to_domain(&s_vals, u_dom.0, u_dom.1)?;
    let vs = map_linear_to_domain(&t_vals, v_dom.0, v_dom.1)?;
    Some((us, vs))
}

fn fit_circle_center_2d(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    let mut ata = [0.0_f64; 9];
    let mut atb = [0.0_f64; 3];
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let row = [2.0 * x, 2.0 * y, 1.0];
        let rhs = x * x + y * y;
        for r in 0..3 {
            atb[r] += row[r] * rhs;
            for c in 0..3 {
                ata[r * 3 + c] += row[r] * row[c];
            }
        }
    }
    if let Ok(sol) = solve_dense_lu(&ata, 3, &atb, 1, LinalgPar::Seq) {
        let (cx, cy) = (sol[0], sol[1]);
        if cx.is_finite() && cy.is_finite() && cx.hypot(cy) <= 10.0 {
            return (cx, cy);
        }
    }
    (0.0, 0.0)
}

fn parameterize_cylinder(
    norm_pts: &[f64],
    m: usize,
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
        let Some(vs) = map_linear_to_domain(&zs, v_dom.0, v_dom.1) else {
            continue;
        };
        let (cx, cy) = fit_circle_center_2d(&xs, &ys);
        let mut radii = Vec::with_capacity(m);
        let mut angles = Vec::with_capacity(m);
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            let dx = x - cx;
            let dy = y - cy;
            radii.push(dx.hypot(dy));
            angles.push(dy.atan2(dx));
        }
        let mean_r = radii.iter().sum::<f64>() / m as f64;
        if !mean_r.is_finite() || mean_r <= 1e-10 {
            continue;
        }
        let var_r = radii
            .iter()
            .map(|&r| {
                let dr = r - mean_r;
                dr * dr
            })
            .sum::<f64>()
            / m as f64;
        let cv = var_r.sqrt() / mean_r;
        let Some(unwrapped) = unwrap_angles_largest_gap(&angles) else {
            continue;
        };
        let Some(us) = map_linear_to_domain(&unwrapped, u_dom.0, u_dom.1) else {
            continue;
        };
        if cv < best_score {
            best_score = cv;
            best_params = Some((us, vs));
        }
    }
    best_params
}

fn fit_sphere_center_3d(norm_pts: &[f64], mean: &[f64]) -> [f64; 3] {
    let mut ata = [0.0_f64; 16];
    let mut atb = [0.0_f64; 4];
    for pt in norm_pts.chunks_exact(3) {
        let x = pt[0] - mean[0];
        let y = pt[1] - mean[1];
        let z = pt[2] - mean[2];
        let row = [2.0 * x, 2.0 * y, 2.0 * z, 1.0];
        let rhs = x * x + y * y + z * z;
        for r in 0..4 {
            atb[r] += row[r] * rhs;
            for c in 0..4 {
                ata[r * 4 + c] += row[r] * row[c];
            }
        }
    }
    if let Ok(sol) = solve_dense_lu(&ata, 4, &atb, 1, LinalgPar::Seq) {
        let c = [sol[0], sol[1], sol[2]];
        if c.iter().all(|v| v.is_finite()) && norm(&c) <= 10.0 {
            return [mean[0] + c[0], mean[1] + c[1], mean[2] + c[2]];
        }
    }
    [mean[0], mean[1], mean[2]]
}

fn parameterize_sphere(
    norm_pts: &[f64],
    m: usize,
    mean: &[f64],
    evecs: &[f64],
    u_dom: (f64, f64),
    v_dom: (f64, f64),
) -> Option<(Vec<f64>, Vec<f64>)> {
    let center = fit_sphere_center_3d(norm_pts, mean);
    let mut dirs = Vec::with_capacity(m);
    let mut mean_dir = [0.0_f64; 3];
    for pt in norm_pts.chunks_exact(3) {
        let d = [pt[0] - center[0], pt[1] - center[1], pt[2] - center[2]];
        let mut u = [0.0_f64; 3];
        safe_unit_vec(&d, &mut u)?;
        for k in 0..3 {
            mean_dir[k] += u[k];
        }
        dirs.push(u);
    }
    let inv_m = 1.0 / m as f64;
    for v in &mut mean_dir {
        *v *= inv_m;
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
    let unwrapped = unwrap_angles_largest_gap(&az)?;
    let us = map_linear_to_domain(&unwrapped, u_dom.0, u_dom.1)?;
    let vs = map_linear_to_domain(&el, v_dom.0, v_dom.1)?;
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
    let mut spans_u = Vec::with_capacity(m);
    let mut spans_v = Vec::with_capacity(m);
    let mut vals_u = vec![0.0_f64; m * p1];
    let mut vals_v = vec![0.0_f64; m * q1];
    let mut left_u = vec![0.0_f64; p1];
    let mut right_u = vec![0.0_f64; p1];
    let mut left_v = vec![0.0_f64; q1];
    let mut right_v = vec![0.0_f64; q1];
    let n_u = nu - 1;
    let n_v = nv - 1;
    for k in 0..m {
        let su = find_span(n_u, degree_u, us[k], knots_u)?;
        let sv = find_span(n_v, degree_v, vs[k], knots_v)?;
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
) -> (Vec<(usize, usize, f64)>, Vec<f64>, f64) {
    let m = rows.spans_u.len();
    let n_total = nu * nv;
    let p1 = degree_u + 1;
    let q1 = degree_v + 1;
    let wu = 2 * degree_u + 1;
    let wv = 2 * degree_v + 1;
    let slot_per_row = wu * wv;
    let mut rhs = vec![0.0_f64; n_total * dim];
    let mut diag = vec![0.0_f64; n_total];

    let use_direct = n_total
        .checked_mul(slot_per_row)
        .is_some_and(|sz| sz <= DIRECT_ACCUM_MAX_ELEMS);

    if use_direct {
        let mut band = vec![0.0_f64; n_total * slot_per_row];
        for k in 0..m {
            let wk = weights.map_or(1.0, |ws| ws[k]);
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
        let max_diag = diag.into_iter().fold(0.0_f64, f64::max);
        return (triplets, rhs, max_diag);
    }

    let mut triplets = Vec::with_capacity(m * (p1 * q1) * (p1 * q1 + 1) / 2);
    for k in 0..m {
        let wk = weights.map_or(1.0, |ws| ws[k]);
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
    let max_diag = diag.into_iter().fold(0.0_f64, f64::max);
    (triplets, rhs, max_diag)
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
) -> Result<Vec<f64>, NurbsError> {
    let rows = eval_basis_rows_2d(us, vs, knots_u, knots_v, degree_u, degree_v, nu, nv)?;
    let (base_triplets, rhs, max_diag) = assemble_pdm_normal_triplets(
        &rows, norm_pts, weights, dim, degree_u, degree_v, nu, nv,
    );
    let n_total = nu * nv;
    if smoothing_lambda > 0.0 {
        let mut triplets = Vec::with_capacity(base_triplets.len() + fairness.len());
        triplets.extend_from_slice(&base_triplets);
        for &(r, c, v) in fairness {
            if v != 0.0 {
                triplets.push((r, c, smoothing_lambda * v));
            }
        }
        return solve_sparse_spd_multi_rhs(n_total, &triplets, &rhs, dim, LinalgPar::Seq);
    }

    if let Ok(sol) = solve_sparse_spd_multi_rhs(n_total, &base_triplets, &rhs, dim, LinalgPar::Seq) {
        if sol.iter().all(|v| v.is_finite() && v.abs() <= 1e4) {
            return Ok(sol);
        }
    }

    let fair_diag = fairness_max_diag(fairness);
    if max_diag > 0.0 && fair_diag > 0.0 {
        let scale_ratio = max_diag / fair_diag;
        for &rel_eps in &[1e-10_f64, 1e-8, 1e-6] {
            let lam = rel_eps * scale_ratio;
            let mut triplets = Vec::with_capacity(base_triplets.len() + fairness.len());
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

struct MetricSystem3d {
    triplets: Vec<(usize, usize, f64)>,
    diag_indices: Vec<usize>,
    grad: Vec<f64>,
    max_diag: f64,
}

#[allow(clippy::too_many_arguments)]
fn compute_point_metric_3d(
    surface: &NurbsSurface,
    u: f64,
    v: f64,
    q: &[f64],
    reparam: ScatteredReparamMode,
    u_dom: (f64, f64),
    v_dom: (f64, f64),
    du_tol: f64,
    dv_tol: f64,
    scratch: &mut crate::surface::SurfaceDersScratch,
) -> Result<([f64; 6], [f64; 3]), NurbsError> {
    let identity = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let order = match reparam {
        ScatteredReparamMode::Tdm => 1,
        ScatteredReparamMode::Sdm => 2,
        _ => {
            let p = surface.eval(u, v)?;
            return Ok((identity, [p[0] - q[0], p[1] - q[1], p[2] - q[2]]));
        }
    };
    let side_u = if u >= u_dom.1 { Side::Left } else { Side::Right };
    let side_v = if v >= v_dom.1 { Side::Left } else { Side::Right };
    surface.eval_ders_rescaled_side_into_with_scratch(u, v, order, side_u, side_v, scratch)?;
    let s = order + 1;
    let ders = &scratch.out_buf[..s * s * 3];
    let s00 = &ders[0..3];
    let s01 = &ders[3..6];
    let s10 = &ders[s * 3..(s + 1) * 3];
    let r = [s00[0] - q[0], s00[1] - q[1], s00[2] - q[2]];

    let mut t1 = [0.0_f64; 3];
    let Some(a) = safe_unit_vec(s10, &mut t1) else {
        return Ok((identity, r));
    };
    let mut sv_unit = [0.0_f64; 3];
    if safe_unit_vec(s01, &mut sv_unit).is_none() {
        return Ok((identity, r));
    }
    let raw_n = cross3(&t1, &sv_unit);
    let mut n = [0.0_f64; 3];
    let Some(sin_t) = safe_unit_vec(&raw_n, &mut n) else {
        return Ok((identity, r));
    };
    if sin_t <= 1e-10 {
        return Ok((identity, r));
    }

    let r_dot_tu = dot(&r, &t1);
    let r_dot_tv = dot(&r, &sv_unit);
    let at_u = ((u - u_dom.0) <= du_tol && r_dot_tu > 0.0)
        || ((u_dom.1 - u) <= du_tol && r_dot_tu < 0.0);
    let at_v = ((v - v_dom.0) <= dv_tol && r_dot_tv > 0.0)
        || ((v_dom.1 - v) <= dv_tol && r_dot_tv < 0.0);
    if at_u && at_v {
        return Ok((identity, r));
    }
    if at_u {
        return Ok((
            [
                1.0 - sv_unit[0] * sv_unit[0],
                -sv_unit[1] * sv_unit[0],
                1.0 - sv_unit[1] * sv_unit[1],
                -sv_unit[2] * sv_unit[0],
                -sv_unit[2] * sv_unit[1],
                1.0 - sv_unit[2] * sv_unit[2],
            ],
            r,
        ));
    }
    if at_v {
        return Ok((
            [
                1.0 - t1[0] * t1[0],
                -t1[1] * t1[0],
                1.0 - t1[1] * t1[1],
                -t1[2] * t1[0],
                -t1[2] * t1[1],
                1.0 - t1[2] * t1[2],
            ],
            r,
        ));
    }

    let normal_proj = [
        n[0] * n[0],
        n[1] * n[0],
        n[1] * n[1],
        n[2] * n[0],
        n[2] * n[1],
        n[2] * n[2],
    ];
    if reparam == ScatteredReparamMode::Tdm {
        return Ok((normal_proj, r));
    }

    let t2 = cross3(&n, &t1);
    let b = dot(s01, &t1);
    let c_len = dot(s01, &t2);
    if a <= 1e-12 || c_len.abs() <= 1e-12 {
        return Ok((normal_proj, r));
    }
    let s02 = &ders[2 * 3..3 * 3];
    let s11 = &ders[(s + 1) * 3..(s + 2) * 3];
    let s20 = &ders[(2 * s) * 3..(2 * s + 1) * 3];
    let l_ff = dot(s20, &n);
    let m_ff = dot(s11, &n);
    let n_ff = dot(s02, &n);

    let inv_a = 1.0 / a;
    let inv_c = 1.0 / c_len;
    let j00 = inv_a;
    let j01 = -b * inv_a * inv_c;
    let j11 = inv_c;

    let w11 = j00 * j00 * l_ff;
    let w12 = j00 * (j01 * l_ff + j11 * m_ff);
    let w22 = j01 * (j01 * l_ff + j11 * m_ff) + j11 * (j01 * m_ff + j11 * n_ff);
    if !w11.is_finite() || !w12.is_finite() || !w22.is_finite() {
        return Ok((normal_proj, r));
    }

    let (k1, k2, v1, v2) = sym_2x2_eigen(w11, w12, w22);
    let e1 = [
        v1[0] * t1[0] + v1[1] * t2[0],
        v1[0] * t1[1] + v1[1] * t2[1],
        v1[0] * t1[2] + v1[1] * t2[2],
    ];
    let e2 = [
        v2[0] * t1[0] + v2[1] * t2[0],
        v2[0] * t1[1] + v2[1] * t2[1],
        v2[0] * t1[2] + v2[1] * t2[2],
    ];

    let d_n = dot(&r, &n);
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

    Ok((
        [
            n[0] * n[0] + g1 * e1[0] * e1[0] + g2 * e2[0] * e2[0],
            n[1] * n[0] + g1 * e1[1] * e1[0] + g2 * e2[1] * e2[0],
            n[1] * n[1] + g1 * e1[1] * e1[1] + g2 * e2[1] * e2[1],
            n[2] * n[0] + g1 * e1[2] * e1[0] + g2 * e2[2] * e2[0],
            n[2] * n[1] + g1 * e1[2] * e1[1] + g2 * e2[2] * e2[1],
            n[2] * n[2] + g1 * e1[2] * e1[2] + g2 * e2[2] * e2[2],
        ],
        r,
    ))
}

#[inline]
fn sym3_get(m: &[f64; 6], r: usize, c: usize) -> f64 {
    let (rr, cc) = if r >= c { (r, c) } else { (c, r) };
    match (rr, cc) {
        (0, 0) => m[0],
        (1, 0) => m[1],
        (1, 1) => m[2],
        (2, 0) => m[3],
        (2, 1) => m[4],
        _ => m[5],
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_metric_system_3d(
    surface: &NurbsSurface,
    us: &[f64],
    vs: &[f64],
    norm_pts: &[f64],
    weights: Option<&[f64]>,
    degree_u: usize,
    degree_v: usize,
    nu: usize,
    nv: usize,
    knots_u: &[f64],
    knots_v: &[f64],
    fairness: &[(usize, usize, f64)],
    smoothing_lambda: f64,
    reparam: ScatteredReparamMode,
    lm_mu: f64,
) -> Result<MetricSystem3d, NurbsError> {
    let rows = eval_basis_rows_2d(us, vs, knots_u, knots_v, degree_u, degree_v, nu, nv)?;
    let m = rows.spans_u.len();
    let n_total = nu * nv;
    let n_sys = 3 * n_total;
    let p1 = degree_u + 1;
    let q1 = degree_v + 1;
    let order = if reparam == ScatteredReparamMode::Sdm {
        2
    } else {
        1
    };
    let u_dom = surface.domain_u();
    let v_dom = surface.domain_v();
    let du_tol = 2e-12 * (0.5 * u_dom.1 - 0.5 * u_dom.0);
    let dv_tol = 2e-12 * (0.5 * v_dom.1 - 0.5 * v_dom.0);
    let mut scratch = surface.new_ders_scratch(order)?;
    let mut metrics = Vec::with_capacity(m);
    let mut residuals = Vec::with_capacity(m);
    for k in 0..m {
        let (mk, rk) = compute_point_metric_3d(
            surface,
            us[k],
            vs[k],
            &norm_pts[k * 3..(k + 1) * 3],
            reparam,
            u_dom,
            v_dom,
            du_tol,
            dv_tol,
            &mut scratch,
        )?;
        metrics.push(mk);
        residuals.push(rk);
    }

    let wu = 2 * degree_u + 1;
    let wv = 2 * degree_v + 1;
    let slot_per_cp = wu * wv;
    let mut grad = vec![0.0_f64; n_sys];
    let mut diag = vec![0.0_f64; n_sys];
    let use_direct = n_total
        .checked_mul(slot_per_cp)
        .and_then(|s| s.checked_mul(9))
        .is_some_and(|sz| sz <= DIRECT_ACCUM_MAX_ELEMS);

    let mut triplets = Vec::new();
    let mut diag_indices = vec![usize::MAX; n_sys];

    if use_direct {
        let mut band = vec![0.0_f64; n_total * slot_per_cp * 9];
        for k in 0..m {
            let wk = weights.map_or(1.0, |ws| ws[k]);
            if wk == 0.0 {
                continue;
            }
            let mk = &metrics[k];
            let rk = &residuals[k];
            let mr = [
                sym3_get(mk, 0, 0) * rk[0] + sym3_get(mk, 0, 1) * rk[1] + sym3_get(mk, 0, 2) * rk[2],
                sym3_get(mk, 1, 0) * rk[0] + sym3_get(mk, 1, 1) * rk[1] + sym3_get(mk, 1, 2) * rk[2],
                sym3_get(mk, 2, 0) * rk[0] + sym3_get(mk, 2, 1) * rk[1] + sym3_get(mk, 2, 2) * rk[2],
            ];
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
                    for d in 0..3 {
                        grad[r * 3 + d] += w_phi1 * mr[d];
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
                            let blk_off = (cp_off + di * wv + dj) * 9;
                            for d1 in 0..3 {
                                for d2 in 0..3 {
                                    band[blk_off + d1 * 3 + d2] += coeff * sym3_get(mk, d1, d2);
                                }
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
                        let blk_off = (cp_off + di * wv + dj) * 9;
                        for d1 in 0..3 {
                            let rr = r * 3 + d1;
                            let d2_lim = if r == c { d1 + 1 } else { 3 };
                            for d2 in 0..d2_lim {
                                let cc = c * 3 + d2;
                                let v = band[blk_off + d1 * 3 + d2];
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
        for (rr, slot) in diag_indices.iter_mut().enumerate().take(n_sys) {
            *slot = triplets.len();
            triplets.push((rr, rr, 0.0));
        }
        for k in 0..m {
            let wk = weights.map_or(1.0, |ws| ws[k]);
            if wk == 0.0 {
                continue;
            }
            let mk = &metrics[k];
            let rk = &residuals[k];
            let mr = [
                sym3_get(mk, 0, 0) * rk[0] + sym3_get(mk, 0, 1) * rk[1] + sym3_get(mk, 0, 2) * rk[2],
                sym3_get(mk, 1, 0) * rk[0] + sym3_get(mk, 1, 1) * rk[1] + sym3_get(mk, 1, 2) * rk[2],
                sym3_get(mk, 2, 0) * rk[0] + sym3_get(mk, 2, 1) * rk[1] + sym3_get(mk, 2, 2) * rk[2],
            ];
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
                    for d in 0..3 {
                        grad[r * 3 + d] += w_phi1 * mr[d];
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
                            for d1 in 0..3 {
                                let rr = r * 3 + d1;
                                let d2_lim = if r == c { d1 + 1 } else { 3 };
                                for d2 in 0..d2_lim {
                                    let cc = c * 3 + d2;
                                    let v = coeff * sym3_get(mk, d1, d2);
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
    let mut has_unsupported = false;
    for r in 0..n_total {
        let s_cp = diag[r * 3] + diag[r * 3 + 1] + diag[r * 3 + 2];
        if s_cp <= 1e-15 * max_data_diag {
            has_unsupported = true;
            break;
        }
    }

    if smoothing_lambda > 0.0 {
        let (_, ep) = surface_fairness_energy_and_grad(surface.ctrlpts(), 3, fairness);
        for (g_slot, &ep_val) in grad.iter_mut().zip(ep.iter()) {
            *g_slot += smoothing_lambda * ep_val;
        }
        for &(r, c, v) in fairness {
            if v == 0.0 {
                continue;
            }
            let lv = smoothing_lambda * v;
            for d in 0..3 {
                let rr = r * 3 + d;
                let cc = c * 3 + d;
                if rr == cc {
                    diag[rr] += lv;
                    triplets[diag_indices[rr]].2 += lv;
                } else {
                    triplets.push((rr, cc, lv));
                }
            }
        }
    } else if has_unsupported && max_data_diag > 0.0 {
        let fair_diag = fairness_max_diag(fairness);
        if fair_diag > 0.0 {
            let hole_lam = (1e-6 * lm_mu).min(1e-10) * (max_data_diag / fair_diag);
            for &(r, c, v) in fairness {
                if v == 0.0 {
                    continue;
                }
                let lv = hole_lam * v;
                for d in 0..3 {
                    let rr = r * 3 + d;
                    let cc = c * 3 + d;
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

    let max_diag = diag.into_iter().fold(0.0_f64, f64::max).max(1e-12);
    Ok(MetricSystem3d {
        triplets,
        diag_indices,
        grad,
        max_diag,
    })
}

fn eval_scattered_objective(
    surface: &NurbsSurface,
    us: &[f64],
    vs: &[f64],
    norm_pts: &[f64],
    weights: Option<&[f64]>,
    fairness: &[(usize, usize, f64)],
    smoothing_lambda: f64,
) -> Result<(f64, Vec<f64>), NurbsError> {
    let dim = surface.dim();
    let m = us.len();
    let evals = surface.eval_batch(us, vs)?;
    let mut dists = Vec::with_capacity(m);
    let mut data_cost = 0.0_f64;
    for k in 0..m {
        let d = dist(&evals[k * dim..(k + 1) * dim], &norm_pts[k * dim..(k + 1) * dim]);
        let wk = weights.map_or(1.0, |ws| ws[k]);
        data_cost += 0.5 * wk * d * d;
        dists.push(d);
    }
    let reg_cost = if smoothing_lambda > 0.0 {
        let (e_val, _) = surface_fairness_energy_and_grad(surface.ctrlpts(), dim, fairness);
        smoothing_lambda * e_val
    } else {
        0.0
    };
    Ok((data_cost + reg_cost, dists))
}

fn eval_projected_objective(
    surface: &NurbsSurface,
    norm_pts: &[f64],
    init_us: &[f64],
    init_vs: &[f64],
    weights: Option<&[f64]>,
    fairness: &[(usize, usize, f64)],
    smoothing_lambda: f64,
) -> Result<ProjectedObjective, NurbsError> {
    let proj_opts = SurfaceProjectionOptions {
        init_uv: None,
        point_tol: 1e-13,
        cosine_tol: 1e-13,
        max_iter: 32,
        samples_per_span_u: 2,
        samples_per_span_v: 2,
        top_k: 1,
    };
    let proj = surface.project_points_batch_with_inits(norm_pts, init_us, init_vs, Some(proj_opts))?;
    let mut data_cost = 0.0_f64;
    for (k, &d) in proj.distances.iter().enumerate() {
        let wk = weights.map_or(1.0, |ws| ws[k]);
        data_cost += 0.5 * wk * d * d;
    }
    let reg_cost = if smoothing_lambda > 0.0 {
        let (e_val, _) = surface_fairness_energy_and_grad(surface.ctrlpts(), surface.dim(), fairness);
        smoothing_lambda * e_val
    } else {
        0.0
    };
    Ok(ProjectedObjective {
        params_u: proj.params_u,
        params_v: proj.params_v,
        cost: data_cost + reg_cost,
        dists: proj.distances,
    })
}

fn padded_param_domain(knots: &[f64], degree: usize, n_ctrl: usize, use_pad: bool) -> (f64, f64) {
    let dom = (knots[degree], knots[n_ctrl]);
    if !use_pad {
        return dom;
    }
    let half_total = 0.5 * dom.1 - 0.5 * dom.0;
    if !half_total.is_finite() || half_total <= 0.0 {
        return dom;
    }
    let first_frac = ((0.5 * knots[degree + 1] - 0.5 * knots[degree]) / half_total).max(0.0);
    let last_frac = ((0.5 * knots[n_ctrl] - 0.5 * knots[n_ctrl - 1]) / half_total).max(0.0);
    let pad = 0.04_f64.min(0.25 * first_frac).min(0.25 * last_frac);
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
                return Err(NurbsError::ParameterOutOfDomain {
                    u: v,
                    start: v_dom.0,
                    end: v_dom.1,
                });
            }
        }
        return Ok((us.to_vec(), vs.to_vec()));
    }

    if let Some(surf) = initial_surface {
        if surf.dim() != dim {
            return Err(NurbsError::InvalidDimension { dim: surf.dim() });
        }
        let proj = surf.project_points_batch(raw_points, None)?;
        let (su_min, su_max) = surf.domain_u();
        let (sv_min, sv_max) = surf.domain_v();
        let su_half = 0.5 * su_max - 0.5 * su_min;
        let sv_half = 0.5 * sv_max - 0.5 * sv_min;
        let us = proj
            .params_u
            .iter()
            .map(|&u| {
                let t = ((0.5 * u - 0.5 * su_min) / su_half).clamp(0.0, 1.0);
                interp_domain(u_dom.0, u_dom.1, t)
            })
            .collect();
        let vs = proj
            .params_v
            .iter()
            .map(|&v| {
                let t = ((0.5 * v - 0.5 * sv_min) / sv_half).clamp(0.0, 1.0);
                interp_domain(v_dom.0, v_dom.1, t)
            })
            .collect();
        return Ok((us, vs));
    }

    if matches!(init_mode, SurfaceInitMode::Cylinder | SurfaceInitMode::Sphere) && dim != 3 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    let PcaFrame { mean, evecs } = pca_frame(norm_pts, m, dim)?;

    match init_mode {
        SurfaceInitMode::Plane => {
            parameterize_plane(norm_pts, m, dim, &mean, &evecs, eff_u_dom, eff_v_dom).ok_or(
                NurbsError::InvalidParameters {
                    reason: "scattered points are degenerate for planar parameterization",
                },
            )
        }
        SurfaceInitMode::Cylinder => {
            parameterize_cylinder(norm_pts, m, &mean, &evecs, eff_u_dom, eff_v_dom).ok_or(
                NurbsError::InvalidParameters {
                    reason: "scattered points are degenerate for cylindrical parameterization",
                },
            )
        }
        SurfaceInitMode::Sphere => {
            parameterize_sphere(norm_pts, m, &mean, &evecs, eff_u_dom, eff_v_dom).ok_or(
                NurbsError::InvalidParameters {
                    reason: "scattered points are degenerate for spherical parameterization",
                },
            )
        }
        SurfaceInitMode::Auto => {
            if dim != 3 {
                return parameterize_plane(norm_pts, m, dim, &mean, &evecs, eff_u_dom, eff_v_dom)
                    .ok_or(NurbsError::InvalidParameters {
                        reason: "scattered points are degenerate for planar parameterization",
                    });
            }
            let candidates = [
                (
                    0.95_f64,
                    parameterize_plane(norm_pts, m, dim, &mean, &evecs, eff_u_dom, eff_v_dom),
                ),
                (
                    1.0_f64,
                    parameterize_cylinder(norm_pts, m, &mean, &evecs, eff_u_dom, eff_v_dom),
                ),
                (
                    1.0_f64,
                    parameterize_sphere(norm_pts, m, &mean, &evecs, eff_u_dom, eff_v_dom),
                ),
            ];
            let probe_lam = smoothing_lambda.max(1e-6);
            let mut best_score = f64::INFINITY;
            let mut best: Option<(Vec<f64>, Vec<f64>)> = None;
            for (bias, cand) in candidates {
                let Some((us, vs)) = cand else {
                    continue;
                };
                if let Ok(cp) = solve_pdm_surface(
                    &us, &vs, norm_pts, weights, dim, degree_u, degree_v, nu, nv, knots_u, knots_v,
                    fairness, probe_lam,
                ) {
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
                        ) {
                            let (_, rms) = scaled_max_rms(&dists);
                            let score = bias * rms;
                            if score.is_finite() && score < best_score {
                                best_score = score;
                                best = Some((us, vs));
                            }
                        }
                    }
                }
            }
            best.ok_or(NurbsError::InvalidParameters {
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
    if !(1e-100..=1e100).contains(&max_w) {
        let scaled_ws: Vec<f64> = ws.iter().map(|&w| w / max_w).collect();
        let scaled_lam = smoothing_lambda / max_w;
        if !scaled_lam.is_finite() {
            return Err(NurbsError::InvalidRange {
                reason: "scaled smoothing_lambda overflowed",
            });
        }
        Ok((Some(scaled_ws), scaled_lam))
    } else {
        Ok((Some(ws.to_vec()), smoothing_lambda))
    }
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
    let norm_data = normalize_data(points, dim)?;
    let m = norm_data.points.len() / dim;
    let n_total = num_ctrlpts_u
        .checked_mul(num_ctrlpts_v)
        .ok_or(NurbsError::InvalidRange {
            reason: "surface control net size overflows usize",
        })?;
    let _ = n_total.checked_mul(dim).ok_or(NurbsError::InvalidRange {
        reason: "surface control buffer size overflows usize",
    })?;

    let (ku, kv) = resolve_surface_fit_knots(
        degree_u,
        degree_v,
        num_ctrlpts_u,
        num_ctrlpts_v,
        knots_u,
        knots_v,
        init_params,
    )?;
    let (scaled_weights, eff_lambda) =
        validate_and_scale_point_weights(point_weights, m, options.smoothing_lambda)?;
    let w_ref = scaled_weights.as_deref();
    let fairness =
        surface_fairness_lower_triplets(&ku, degree_u, num_ctrlpts_u, &kv, degree_v, num_ctrlpts_v)?;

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
        )?;
        let (max_norm, rms_norm) = scaled_max_rms(&dists);
        norm_data.unscale_ctrlpts(&mut cur_cp);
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
        &fairness,
        eff_lambda,
    )?;
    cur_u = init_proj.params_u;
    cur_v = init_proj.params_v;
    let mut cur_cost = init_proj.cost;
    let mut cur_dists = init_proj.dists;

    let total_weight = match w_ref {
        Some(ws) => ws.iter().sum::<f64>().max(1.0),
        None => (m as f64).max(1.0),
    };
    let (init_max_norm, init_rms_norm) = scaled_max_rms(&cur_dists);
    let mut iterations = 0usize;
    let mut converged = init_max_norm <= options.tol;
    let effective_mode = if dim == 3 {
        options.reparam
    } else {
        ScatteredReparamMode::Pdm
    };
    let mut lm_mu = init_rms_norm.clamp(1e-6, 1e-3);

    if !converged {
        for iter in 0..options.max_iter {
            iterations = iter + 1;

            if effective_mode == ScatteredReparamMode::Pdm {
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
                        &fairness,
                        eff_lambda,
                    )?;
                    if trial_proj.cost <= cur_cost + 1e-15 * cur_cost.max(1.0) {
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
                    converged = scaled_max_rms(&cur_dists).0 <= options.tol;
                    break;
                }

                let cost_drop = (cur_cost - next_cost).max(0.0);
                let rel_drop = cost_drop / cur_cost.max(1e-30);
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

                let (max_norm, _) = scaled_max_rms(&cur_dists);
                let rel_tol = options.tol.max(1e-14);
                if max_norm <= options.tol || (rel_drop <= rel_tol && max_cp_step <= options.tol) {
                    converged = true;
                    break;
                }
                continue;
            }

            let mut sys = assemble_metric_system_3d(
                &cur_surf,
                &cur_u,
                &cur_v,
                &norm_data.points,
                w_ref,
                degree_u,
                degree_v,
                num_ctrlpts_u,
                num_ctrlpts_v,
                &ku,
                &kv,
                &fairness,
                eff_lambda,
                effective_mode,
                lm_mu,
            )?;
            let grad_inf = sys
                .grad
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            let n_sys = sys.grad.len();
            let neg_grad: Vec<f64> = sys.grad.iter().map(|&v| -v).collect();
            let plan = SparseSymbolicPlan::analyze_lower(n_sys, &sys.triplets)?;
            let base_diag: Vec<f64> = sys
                .diag_indices
                .iter()
                .map(|&idx| sys.triplets[idx].2)
                .collect();
            let diag_floor = 0.1 * sys.max_diag;

            let mut accepted = false;
            let mut step_inf = 0.0_f64;
            let mut next_cp = cur_cp.clone();
            let mut next_surf = cur_surf.clone();
            let mut next_u = cur_u.clone();
            let mut next_v = cur_v.clone();
            let mut next_cost = cur_cost;
            let mut next_dists = cur_dists.clone();

            for _ in 0..LM_MAX_TRIALS {
                for (i, &t_idx) in sys.diag_indices.iter().enumerate() {
                    let scale_i = base_diag[i].max(diag_floor);
                    sys.triplets[t_idx].2 = base_diag[i] + lm_mu * scale_i;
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
                        &fairness,
                        eff_lambda,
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
                        &fairness,
                        eff_lambda,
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
                converged = scaled_max_rms(&cur_dists).0 <= options.tol
                    || grad_inf / total_weight <= options.tol * 1e-2;
                break;
            }

            let cost_drop = (cur_cost - next_cost).max(0.0);
            let rel_drop = cost_drop / cur_cost.max(1e-30);
            cur_cp = next_cp;
            cur_surf = next_surf;
            cur_u = next_u;
            cur_v = next_v;
            cur_cost = next_cost;
            cur_dists = next_dists;

            let (max_norm, _) = scaled_max_rms(&cur_dists);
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

    let (max_norm, rms_norm) = scaled_max_rms(&cur_dists);
    norm_data.unscale_ctrlpts(&mut cur_cp);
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
