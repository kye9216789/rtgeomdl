use super::curve_eval::{
    accumulate_curve_ders1_ctrl_vjp, active_curve_weight_divisor, safe_rat_weighted_term, scale_w,
};
use super::surface_eval::{accumulate_surface_ders1_ctrl_vjp, active_patch_weight_divisor};
use super::{
    checked_product_2, validate_finite_slice, CurveProjectVjp, ProjectDistanceVjp,
    SurfaceProjectVjp,
};
use crate::basis::{
    basis_funs_unchecked, find_span_from_hint, find_span_side, find_span_unchecked,
    DersBasisScratch, ScaledF64, Side,
};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::knot::is_periodic_knots;
use crate::parallel::try_map_range_chunks;
use crate::param::{dist as safe_dist, dot, norm as safe_norm, safe_unit_vec};
use crate::roots::solve_2x2_closed_form;
use crate::surface::NurbsSurface;

const SINGULAR_REL_TOL: f64 = 1e-10;
const DIST_ZERO_REL_TOL: f64 = 1e-14;
const BOUNDARY_REL_TOL: f64 = 1e-12;
const KKT_ACTIVE_REL_TOL: f64 = 1e-12;

#[inline]
fn safe_span_width(a: f64, b: f64) -> f64 {
    let w = b - a;
    if w.is_finite() {
        w
    } else {
        0.5 * b - 0.5 * a
    }
}

#[inline]
fn domain_eps_at(x: f64, dom_w: f64) -> f64 {
    (BOUNDARY_REL_TOL * dom_w)
        .max(8.0 * f64::EPSILON * x.abs().max(dom_w))
        .max(f64::MIN_POSITIVE)
}

#[inline]
fn safe_sqrt_prod(a: f64, b: f64) -> f64 {
    let a = a.abs();
    let b = b.abs();
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    hi * (lo / hi).sqrt()
}

fn is_interior_c_minus_1_knot(
    knots: &[f64],
    degree: usize,
    n: usize,
    u: f64,
    u_min: f64,
    u_max: f64,
) -> bool {
    if !(u > u_min && u < u_max) {
        return false;
    }
    let right_span = find_span_unchecked(n, degree, u, knots);
    if knots[right_span] != u || right_span <= degree {
        return false;
    }
    let mut left_span = right_span;
    while left_span > degree && knots[left_span] == u {
        left_span -= 1;
    }
    right_span - left_span > degree
}

#[allow(clippy::too_many_arguments)]
fn eval_curve_point_on_span(
    curve: &NurbsCurve,
    u: f64,
    span: usize,
    basis: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
    out: &mut [f64],
) -> Result<(f64, f64), NurbsError> {
    let p = curve.degree();
    let dim = curve.dim();
    let ctrlpts = curve.ctrlpts();
    basis_funs_unchecked(span, u, p, curve.knots(), basis, left, right);
    let first = span - p;
    out.fill(0.0);
    match curve.weights() {
        None => {
            for (j, &nb) in basis.iter().enumerate() {
                if nb == 0.0 {
                    continue;
                }
                let base = (first + j) * dim;
                for (d, dst) in out.iter_mut().enumerate() {
                    *dst += nb * ctrlpts[base + d];
                }
            }
            Ok((1.0, 1.0))
        }
        Some(ws) => {
            let w_div = active_curve_weight_divisor(basis, ws, first)
                .ok_or(NurbsError::ZeroRationalDenominator { u })?;
            let mut w0 = 0.0_f64;
            for (j, &nb) in basis.iter().enumerate() {
                if nb == 0.0 {
                    continue;
                }
                let cidx = first + j;
                let nw = nb * scale_w(ws[cidx], w_div);
                w0 += nw;
                let base = cidx * dim;
                for (d, dst) in out.iter_mut().enumerate() {
                    *dst += nw * ctrlpts[base + d];
                }
            }
            if !w0.is_finite() || w0 == 0.0 {
                return Err(NurbsError::ZeroRationalDenominator { u });
            }
            let inv_w0 = 1.0 / w0;
            if inv_w0.is_finite() {
                for dst in out.iter_mut() {
                    *dst *= inv_w0;
                }
            } else {
                for dst in out.iter_mut() {
                    *dst /= w0;
                }
            }
            Ok((w0, w_div))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_surface_point_on_spans(
    surface: &NurbsSurface,
    u: f64,
    v: f64,
    span_u: usize,
    span_v: usize,
    bu: &mut [f64],
    lu: &mut [f64],
    ru: &mut [f64],
    bv: &mut [f64],
    lv: &mut [f64],
    rv: &mut [f64],
    out: &mut [f64],
) -> Result<(f64, f64), NurbsError> {
    let pu = surface.degree_u();
    let pv = surface.degree_v();
    let nv = surface.num_ctrlpts_v();
    let dim = surface.dim();
    let ctrlpts = surface.ctrlpts();
    basis_funs_unchecked(span_u, u, pu, surface.knots_u(), bu, lu, ru);
    basis_funs_unchecked(span_v, v, pv, surface.knots_v(), bv, lv, rv);
    let first_u = span_u - pu;
    let first_v = span_v - pv;
    out.fill(0.0);
    match surface.weights() {
        None => {
            for (a, &na) in bu.iter().enumerate() {
                if na == 0.0 {
                    continue;
                }
                let row = first_u + a;
                for (b, &mb) in bv.iter().enumerate() {
                    if mb == 0.0 {
                        continue;
                    }
                    let n_ab = na * mb;
                    let base = (row * nv + first_v + b) * dim;
                    for (d, dst) in out.iter_mut().enumerate() {
                        *dst += n_ab * ctrlpts[base + d];
                    }
                }
            }
            Ok((1.0, 1.0))
        }
        Some(ws) => {
            let w_div = active_patch_weight_divisor(bu, bv, ws, first_u, first_v, nv)
                .ok_or(NurbsError::ZeroRationalDenominator { u })?;
            let mut w0 = 0.0_f64;
            for (a, &na) in bu.iter().enumerate() {
                if na == 0.0 {
                    continue;
                }
                let row = first_u + a;
                for (b, &mb) in bv.iter().enumerate() {
                    if mb == 0.0 {
                        continue;
                    }
                    let cidx = row * nv + first_v + b;
                    let nw = na * mb * scale_w(ws[cidx], w_div);
                    w0 += nw;
                    let base = cidx * dim;
                    for (d, dst) in out.iter_mut().enumerate() {
                        *dst += nw * ctrlpts[base + d];
                    }
                }
            }
            if !w0.is_finite() || w0 == 0.0 {
                return Err(NurbsError::ZeroRationalDenominator { u });
            }
            let inv_w0 = 1.0 / w0;
            if inv_w0.is_finite() {
                for dst in out.iter_mut() {
                    *dst *= inv_w0;
                }
            } else {
                for dst in out.iter_mut() {
                    *dst /= w0;
                }
            }
            Ok((w0, w_div))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decompose_r_dot_s2(
    s2: &[f64],
    u_r: &[f64],
    dist: f64,
    e1: &[f64],
    has_e1: bool,
    e2: &[f64],
    has_e2: bool,
    perp_buf: &mut [f64],
) -> (f64, f64, f64) {
    let p1 = if has_e1 { dot(s2, e1) } else { 0.0 };
    let p2 = if has_e2 { dot(s2, e2) } else { 0.0 };
    for (d, dst) in perp_buf.iter_mut().enumerate() {
        let mut v = s2[d];
        if has_e1 {
            v -= p1 * e1[d];
        }
        if has_e2 {
            v -= p2 * e2[d];
        }
        *dst = v;
    }
    let perp_norm = safe_norm(perp_buf);
    if dist <= 0.0 {
        return (0.0, 0.0, perp_norm);
    }
    let r_e1 = if has_e1 { dot(u_r, e1) } else { 0.0 };
    let r_e2 = if has_e2 { dot(u_r, e2) } else { 0.0 };
    let t_coeff = r_e1 * p1 + r_e2 * p2;
    let n_coeff = dot(u_r, perp_buf);
    (t_coeff, n_coeff, perp_norm)
}

#[inline]
fn scaled_ratio(coeff: f64, num: f64, den: f64) -> f64 {
    if coeff == 0.0 || num == 0.0 {
        return 0.0;
    }
    let ratio = num / den;
    if ratio.is_finite() && ratio != 0.0 {
        let prod = coeff * ratio;
        if prod.is_finite() {
            return prod;
        }
    }
    let cn = coeff * num;
    if cn.is_finite() {
        cn / den
    } else {
        (coeff / den) * num
    }
}

fn curve_is_geometrically_periodic(curve: &NurbsCurve, eps_dom: f64) -> bool {
    let p = curve.degree();
    let n_ctrl = curve.num_ctrlpts();
    if n_ctrl < 2 * p || !is_periodic_knots(curve.knots(), p, eps_dom) {
        return false;
    }
    let dim = curve.dim();
    let ctrlpts = curve.ctrlpts();
    let max_coord = ctrlpts.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let pt_tol = BOUNDARY_REL_TOL * max_coord.max(f64::MIN_POSITIVE);
    let w_tol = curve.weights().map_or(0.0, |ws| {
        BOUNDARY_REL_TOL
            * ws.iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
                .max(f64::MIN_POSITIVE)
    });
    let wrap_start = n_ctrl - p;
    for j in 0..p {
        let a = &ctrlpts[j * dim..(j + 1) * dim];
        let b = &ctrlpts[(wrap_start + j) * dim..(wrap_start + j + 1) * dim];
        if safe_dist(a, b) > pt_tol {
            return false;
        }
        if let Some(w) = curve.weights() {
            if (w[j] - w[wrap_start + j]).abs() > w_tol {
                return false;
            }
        }
    }
    true
}

fn surface_is_geometrically_periodic_u(surface: &NurbsSurface, eps_u: f64) -> bool {
    let p = surface.degree_u();
    let nu = surface.num_ctrlpts_u();
    let nv = surface.num_ctrlpts_v();
    if nu < 2 * p || !is_periodic_knots(surface.knots_u(), p, eps_u) {
        return false;
    }
    let dim = surface.dim();
    let ctrlpts = surface.ctrlpts();
    let max_coord = ctrlpts.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let pt_tol = BOUNDARY_REL_TOL * max_coord.max(f64::MIN_POSITIVE);
    let w_tol = surface.weights().map_or(0.0, |ws| {
        BOUNDARY_REL_TOL
            * ws.iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
                .max(f64::MIN_POSITIVE)
    });
    let wrap_start = nu - p;
    for i in 0..p {
        for j in 0..nv {
            let idx_a = i * nv + j;
            let idx_b = (wrap_start + i) * nv + j;
            let a = &ctrlpts[idx_a * dim..(idx_a + 1) * dim];
            let b = &ctrlpts[idx_b * dim..(idx_b + 1) * dim];
            if safe_dist(a, b) > pt_tol {
                return false;
            }
            if let Some(w) = surface.weights() {
                if (w[idx_a] - w[idx_b]).abs() > w_tol {
                    return false;
                }
            }
        }
    }
    true
}

fn surface_is_geometrically_periodic_v(surface: &NurbsSurface, eps_v: f64) -> bool {
    let q = surface.degree_v();
    let nu = surface.num_ctrlpts_u();
    let nv = surface.num_ctrlpts_v();
    if nv < 2 * q || !is_periodic_knots(surface.knots_v(), q, eps_v) {
        return false;
    }
    let dim = surface.dim();
    let ctrlpts = surface.ctrlpts();
    let max_coord = ctrlpts.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let pt_tol = BOUNDARY_REL_TOL * max_coord.max(f64::MIN_POSITIVE);
    let w_tol = surface.weights().map_or(0.0, |ws| {
        BOUNDARY_REL_TOL
            * ws.iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
                .max(f64::MIN_POSITIVE)
    });
    let wrap_start = nv - q;
    for i in 0..nu {
        for j in 0..q {
            let idx_a = i * nv + j;
            let idx_b = i * nv + wrap_start + j;
            let a = &ctrlpts[idx_a * dim..(idx_a + 1) * dim];
            let b = &ctrlpts[idx_b * dim..(idx_b + 1) * dim];
            if safe_dist(a, b) > pt_tol {
                return false;
            }
            if let Some(w) = surface.weights() {
                if (w[idx_a] - w[idx_b]).abs() > w_tol {
                    return false;
                }
            }
        }
    }
    true
}

fn nearest_interior_kink(
    knots: &[f64],
    u: f64,
    u_min: f64,
    u_max: f64,
    tol: f64,
    min_mult: usize,
) -> Option<f64> {
    if u <= u_min + tol || u >= u_max - tol {
        return None;
    }
    let mut count = 0usize;
    let mut knot_val = 0.0_f64;
    for &k in knots {
        if (k - u).abs() <= tol {
            if count == 0 {
                knot_val = k;
            }
            count += 1;
        }
    }
    if count >= min_mult {
        Some(knot_val)
    } else {
        None
    }
}

fn validate_optional_slice(
    opt: Option<&[f64]>,
    expected: usize,
    context: &'static str,
) -> Result<(), NurbsError> {
    if let Some(s) = opt {
        if s.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: s.len(),
            });
        }
        validate_finite_slice(s, context)?;
    }
    Ok(())
}

#[inline]
fn accumulate_envelope_distance(
    grad_d: f64,
    r_vec: &[f64],
    target: &[f64],
    geom_pt: &[f64],
    squared: bool,
    out_gc: &mut [f64],
    out_gx: &mut [f64],
) {
    if grad_d == 0.0 {
        return;
    }
    if squared {
        let two_g = 2.0 * grad_d;
        for d in 0..r_vec.len() {
            let env_d = two_g * r_vec[d];
            out_gc[d] += env_d;
            out_gx[d] -= env_d;
        }
        return;
    }
    let dist = safe_norm(r_vec);
    let target_norm = safe_norm(target);
    let geom_norm = safe_norm(geom_pt);
    let zero_tol = DIST_ZERO_REL_TOL * target_norm.max(geom_norm).max(f64::MIN_POSITIVE);
    if !dist.is_finite() || dist <= zero_tol {
        return;
    }
    let inv_dist = 1.0 / dist;
    let use_inv = inv_dist.is_finite();
    for d in 0..r_vec.len() {
        let unit_d = if use_inv {
            r_vec[d] * inv_dist
        } else {
            r_vec[d] / dist
        };
        let env_d = grad_d * unit_d;
        out_gc[d] += env_d;
        out_gx[d] -= env_d;
    }
}

#[inline]
fn scaled_cos_dot(a: &[f64], b: &[f64], a_norm: f64, b_norm: f64) -> f64 {
    if a_norm == 0.0 || b_norm == 0.0 || !a_norm.is_finite() || !b_norm.is_finite() {
        return 0.0;
    }
    let inv_a = 1.0 / a_norm;
    let inv_b = 1.0 / b_norm;
    let use_inv_a = inv_a.is_finite();
    let use_inv_b = inv_b.is_finite();
    let mut acc = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let ax = if use_inv_a { x * inv_a } else { x / a_norm };
        let by = if use_inv_b { y * inv_b } else { y / b_norm };
        acc += ax * by;
    }
    acc
}

// The low-level VJPs also accept arbitrary supplied parameters. Only use
// line invariance for a regular interior foot, never for a knot, a collapsed
// chord or an off-stationary iterate. Use the same relative tolerance as KKT.
fn regular_line_foot(
    curve: &NurbsCurve,
    span: usize,
    u: f64,
    target: &[f64],
    residual: &[f64],
    chord: &mut [f64],
    solved: Option<bool>,
) -> bool {
    let knots = curve.knots();
    let Some(w) = curve.weights() else {
        return false;
    };
    if !(knots[span] < u && u < knots[span + 1] && w[span - 1] > 0.0 && w[span] > 0.0) {
        return false;
    }
    let dim = curve.dim();
    let p = curve.ctrlpts();
    for (d, v) in chord.iter_mut().enumerate() {
        *v = p[span * dim + d] - p[(span - 1) * dim + d];
    }
    let length = safe_norm(chord);
    let dist = safe_norm(residual);
    if !length.is_finite() || length == 0.0 || !dist.is_finite() {
        return false;
    }
    let cosine = scaled_cos_dot(chord, residual, length, dist).abs();
    // Near contact, rounding the rational point by a few ulps of the chord
    // can dominate the cosine. Bound the tangential defect in length units.
    // A distant target makes the angle arbitrarily small even for a
    // quarter-chord error. Cap that allowance by the local chord as well.
    let allowance = (KKT_ACTIVE_REL_TOL * dist.min(length)).max(4.0 * f64::EPSILON * length);
    let defect = cosine * dist;
    // A translated rational evaluation can round by several chord ulps.
    // In this narrow band on a single segment, admit only the exact default
    // solve. A nearby caller-supplied iterate still needs its envelope term.
    // Unknown status requires confirmation even when the caller discards
    // weight gradients, since their finite checks are still observable.
    defect <= allowance
        || (defect <= KKT_ACTIVE_REL_TOL * length
            && curve.num_ctrlpts() == 2
            && solved.unwrap_or_else(|| {
                curve
                    .project_point(target, None, None)
                    .is_ok_and(|result| result.converged && result.u == u)
            }))
}

// At fixed Euclidean fraction the inverse rational map has derivatives
// (u-a)(b-u)/(b-a) times (1/w_left, -1/w_right). Retain exponent range
// through the span factors, seed and weight division.
fn add_line_parameter_weights(
    curve: &NurbsCurve,
    span: usize,
    u: f64,
    gu: f64,
    grad: &mut [f64],
) {
    let w = curve.weights().unwrap();
    let knots = curve.knots();
    let left = u - knots[span];
    let right = knots[span + 1] - u;
    // Divide the larger interval first so its fraction lies in [1/2, 1].
    let slope = left.min(right) * (left.max(right) / (knots[span + 1] - knots[span]));
    let seeded = gu * slope;
    if slope.is_normal() && seeded.is_normal() {
        grad[span - 1] += seeded / w[span - 1];
        grad[span] -= seeded / w[span];
        return;
    }
    let s = ScaledF64::from_f64;
    let a = s(curve.knots()[span]);
    let b = s(curve.knots()[span + 1]);
    let slope = s(gu).mul(s(u).sub(a)).mul(b.sub(s(u))).div(b.sub(a));
    grad[span - 1] += slope.div(s(w[span - 1])).to_f64();
    grad[span] -= slope.div(s(w[span])).to_f64();
}

pub fn project_curve_distance_vjp(
    curve: &NurbsCurve,
    targets: &[f64],
    params: &[f64],
    grad_dist: &[f64],
    squared: bool,
) -> Result<ProjectDistanceVjp, NurbsError> {
    project_curve_distance_vjp_saved(
        curve, targets, params, grad_dist, squared, None,
    )
}

/// Internal binding for immutable forward snapshots. Only default projections
/// supply per-row convergence. Direct VJP callers have no such provenance.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn project_curve_distance_vjp_saved(
    curve: &NurbsCurve,
    targets: &[f64],
    params: &[f64],
    grad_dist: &[f64],
    squared: bool,
    default_solve: Option<&[bool]>,
) -> Result<ProjectDistanceVjp, NurbsError> {
    let m = params.len();
    let dim = curve.dim();
    let num_ctrlpts = curve.num_ctrlpts();
    let expected_t = checked_product_2(m, dim, "project_curve_distance_vjp buffer overflows usize")?;
    if targets.len() != expected_t {
        return Err(NurbsError::OutputBufferMismatch {
            expected: expected_t,
            actual: targets.len(),
        });
    }
    if grad_dist.len() != m {
        return Err(NurbsError::OutputBufferMismatch {
            expected: m,
            actual: grad_dist.len(),
        });
    }
    validate_finite_slice(targets, "targets")?;
    validate_finite_slice(grad_dist, "grad_dist")?;

    let (u_min, u_max) = curve.domain();
    for &u in params {
        if !(u >= u_min && u <= u_max) {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
    }

    let is_rat = curve.is_rational();
    if m == 0 {
        return Ok(ProjectDistanceVjp {
            grad_targets: Vec::new(),
            grad_ctrlpts: vec![0.0; num_ctrlpts * dim],
            grad_weights: is_rat.then(|| vec![0.0; num_ctrlpts]),
        });
    }

    let p = curve.degree();
    let p1 = p + 1;
    let n = num_ctrlpts - 1;
    let knots = curve.knots();
    let ctrlpts = curve.ctrlpts();
    let weights = curve.weights();
    let work = p1
        .saturating_mul(p1)
        .saturating_add(p1.saturating_mul(dim + 2))
        .saturating_add(48);

    let partials = try_map_range_chunks(m, work, |start, end| {
        let count = end - start;
        let mut grad_x = vec![0.0_f64; count * dim];
        let mut grad_p = vec![0.0_f64; num_ctrlpts * dim];
        let mut grad_w = is_rat.then(|| vec![0.0_f64; num_ctrlpts]);
        let mut basis = vec![0.0_f64; p1];
        let mut left = vec![0.0_f64; p1];
        let mut right = vec![0.0_f64; p1];
        let mut c_pt = vec![0.0_f64; dim];
        let mut c_alt = vec![0.0_f64; dim];
        let mut r_vec = vec![0.0_f64; dim];
        let mut hint = p;

        for local in 0..count {
            let idx = start + local;
            let u = params[idx];
            let target = &targets[idx * dim..(idx + 1) * dim];
            let (span, w0_val, w_div) =
                if is_interior_c_minus_1_knot(knots, p, n, u, u_min, u_max) {
                    let span_r = find_span_side(n, p, u, knots, Side::Right)?;
                    let span_l = find_span_side(n, p, u, knots, Side::Left)?;
                    let (w0_r, w_div_r) = eval_curve_point_on_span(
                        curve, u, span_r, &mut basis, &mut left, &mut right, &mut c_pt,
                    )?;
                    let d_r = safe_dist(&c_pt, target);
                    let (w0_l, w_div_l) = eval_curve_point_on_span(
                        curve, u, span_l, &mut basis, &mut left, &mut right, &mut c_alt,
                    )?;
                    let d_l = safe_dist(&c_alt, target);
                    if d_l < d_r {
                        c_pt.copy_from_slice(&c_alt);
                        (span_l, w0_l, w_div_l)
                    } else {
                        basis_funs_unchecked(span_r, u, p, knots, &mut basis, &mut left, &mut right);
                        (span_r, w0_r, w_div_r)
                    }
                } else {
                    let span = find_span_from_hint(n, p, u, knots, hint);
                    let (w0, wd) = eval_curve_point_on_span(
                        curve, u, span, &mut basis, &mut left, &mut right, &mut c_pt,
                    )?;
                    (span, w0, wd)
                };
            hint = span;
            let first = span - p;

            for d in 0..dim {
                r_vec[d] = c_pt[d] - target[d];
            }

            let gx_slot = &mut grad_x[local * dim..(local + 1) * dim];
            if let Some(env) =
                super::cubic_envelope::refined(curve, u, target, grad_dist[idx], squared, None)
            {
                env.accumulate(gx_slot, &mut grad_p, grad_w.as_deref_mut());
                continue;
            }
            let mut gc_vec = vec![0.0_f64; dim];
            accumulate_envelope_distance(
                grad_dist[idx],
                &r_vec,
                target,
                &c_pt,
                squared,
                &mut gc_vec,
                gx_slot,
            );
            if gc_vec.iter().all(|&v| v == 0.0) {
                continue;
            }
            let invariant = p == 1
                && regular_line_foot(
                    curve, span, u, target, &r_vec, &mut c_alt,
                    default_solve.and_then(|rows| rows.get(idx).copied()),
                );
            r_vec.copy_from_slice(&gc_vec);

            match weights {
                None => {
                    for (j, &nb) in basis.iter().enumerate() {
                        if nb == 0.0 {
                            continue;
                        }
                        let base = (first + j) * dim;
                        for (d, &gc_d) in r_vec.iter().enumerate() {
                            grad_p[base + d] += nb * gc_d;
                        }
                    }
                }
                Some(ws) => {
                    let gw = grad_w.as_deref_mut().unwrap();
                    for (j, &nb) in basis.iter().enumerate() {
                        if nb == 0.0 {
                            continue;
                        }
                        let cidx = first + j;
                        let base = cidx * dim;
                        let rj = safe_rat_weighted_term(nb, ws[cidx], w_div, w0_val);
                        let mut g_dot_diff = 0.0_f64;
                        for (d, &gc_d) in r_vec.iter().enumerate() {
                            grad_p[base + d] += rj * gc_d;
                            if !invariant {
                                g_dot_diff += gc_d * (ctrlpts[base + d] - c_pt[d]);
                            }
                        }
                        if g_dot_diff != 0.0 {
                            gw[cidx] += scale_w((nb * g_dot_diff) / w0_val, w_div);
                        }
                    }
                }
            }
        }
        Ok((grad_x, grad_p, grad_w))
    })?;

    let mut grad_targets = Vec::with_capacity(expected_t);
    let mut grad_ctrlpts = vec![0.0_f64; num_ctrlpts * dim];
    let mut grad_weights = is_rat.then(|| vec![0.0_f64; num_ctrlpts]);

    for (gx, gp, gw) in partials {
        grad_targets.extend_from_slice(&gx);
        for (dst, src) in grad_ctrlpts.iter_mut().zip(gp.iter()) {
            *dst += *src;
        }
        if let (Some(dst_w), Some(src_w)) = (grad_weights.as_mut(), gw) {
            for (dst, src) in dst_w.iter_mut().zip(src_w.iter()) {
                *dst += *src;
            }
        }
    }

    validate_finite_slice(&grad_targets, "grad_targets")?;
    validate_finite_slice(&grad_ctrlpts, "grad_ctrlpts")?;
    if let Some(ref gw) = grad_weights {
        validate_finite_slice(gw, "grad_weights")?;
    }

    Ok(ProjectDistanceVjp {
        grad_targets,
        grad_ctrlpts,
        grad_weights,
    })
}

pub fn project_surface_distance_vjp(
    surface: &NurbsSurface,
    targets: &[f64],
    params_u: &[f64],
    params_v: &[f64],
    grad_dist: &[f64],
    squared: bool,
) -> Result<ProjectDistanceVjp, NurbsError> {
    if params_u.len() != params_v.len() {
        return Err(NurbsError::OutputBufferMismatch {
            expected: params_u.len(),
            actual: params_v.len(),
        });
    }
    let m = params_u.len();
    let dim = surface.dim();
    let nu = surface.num_ctrlpts_u();
    let nv = surface.num_ctrlpts_v();
    let n_ctrl = nu * nv;
    let expected_t =
        checked_product_2(m, dim, "project_surface_distance_vjp buffer overflows usize")?;
    if targets.len() != expected_t {
        return Err(NurbsError::OutputBufferMismatch {
            expected: expected_t,
            actual: targets.len(),
        });
    }
    if grad_dist.len() != m {
        return Err(NurbsError::OutputBufferMismatch {
            expected: m,
            actual: grad_dist.len(),
        });
    }
    validate_finite_slice(targets, "targets")?;
    validate_finite_slice(grad_dist, "grad_dist")?;

    let (u_min, u_max) = surface.domain_u();
    let (v_min, v_max) = surface.domain_v();
    for &u in params_u {
        if !(u >= u_min && u <= u_max) {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
    }
    for &v in params_v {
        if !(v >= v_min && v <= v_max) {
            return Err(NurbsError::ParameterVOutOfDomain {
                v,
                start: v_min,
                end: v_max,
            });
        }
    }

    let is_rat = surface.is_rational();
    if m == 0 {
        return Ok(ProjectDistanceVjp {
            grad_targets: Vec::new(),
            grad_ctrlpts: vec![0.0; n_ctrl * dim],
            grad_weights: is_rat.then(|| vec![0.0; n_ctrl]),
        });
    }

    let pu = surface.degree_u();
    let pv = surface.degree_v();
    let pu1 = pu + 1;
    let pv1 = pv + 1;
    let knots_u = surface.knots_u();
    let knots_v = surface.knots_v();
    let ctrlpts = surface.ctrlpts();
    let weights = surface.weights();
    let work = pu1
        .saturating_mul(pv1)
        .saturating_mul(dim + 2)
        .saturating_add(96);

    let partials = try_map_range_chunks(m, work, |start, end| {
        let count = end - start;
        let mut grad_x = vec![0.0_f64; count * dim];
        let mut grad_p = vec![0.0_f64; n_ctrl * dim];
        let mut grad_w = is_rat.then(|| vec![0.0_f64; n_ctrl]);
        let mut bu = vec![0.0_f64; pu1];
        let mut lu = vec![0.0_f64; pu1];
        let mut ru = vec![0.0_f64; pu1];
        let mut bv = vec![0.0_f64; pv1];
        let mut lv = vec![0.0_f64; pv1];
        let mut rv = vec![0.0_f64; pv1];
        let mut s_pt = vec![0.0_f64; dim];
        let mut s_alt = vec![0.0_f64; dim];
        let mut r_vec = vec![0.0_f64; dim];
        let mut hint_u = pu;
        let mut hint_v = pv;

        for local in 0..count {
            let idx = start + local;
            let u = params_u[idx];
            let v = params_v[idx];
            let target = &targets[idx * dim..(idx + 1) * dim];
            let disc_u = is_interior_c_minus_1_knot(knots_u, pu, nu - 1, u, u_min, u_max);
            let disc_v = is_interior_c_minus_1_knot(knots_v, pv, nv - 1, v, v_min, v_max);
            let (span_u, span_v, w0_val, w_div) = if disc_u || disc_v {
                let u_sides: &[Side] = if disc_u { &[Side::Right, Side::Left] } else { &[Side::Right] };
                let v_sides: &[Side] = if disc_v { &[Side::Right, Side::Left] } else { &[Side::Right] };
                let mut best_span_u = 0usize;
                let mut best_span_v = 0usize;
                let mut best_w0 = 1.0_f64;
                let mut best_w_div = 1.0_f64;
                let mut best_dist = f64::INFINITY;
                for &su_side in u_sides {
                    let cand_su = find_span_side(nu - 1, pu, u, knots_u, su_side)?;
                    for &sv_side in v_sides {
                        let cand_sv = find_span_side(nv - 1, pv, v, knots_v, sv_side).map_err(NurbsError::on_v_axis)?;
                        let (w0_c, wd_c) = eval_surface_point_on_spans(
                            surface, u, v, cand_su, cand_sv, &mut bu, &mut lu, &mut ru, &mut bv,
                            &mut lv, &mut rv, &mut s_alt,
                        )?;
                        let d_c = safe_dist(&s_alt, target);
                        if d_c < best_dist {
                            best_dist = d_c;
                            best_span_u = cand_su;
                            best_span_v = cand_sv;
                            best_w0 = w0_c;
                            best_w_div = wd_c;
                            s_pt.copy_from_slice(&s_alt);
                        }
                    }
                }
                basis_funs_unchecked(best_span_u, u, pu, knots_u, &mut bu, &mut lu, &mut ru);
                basis_funs_unchecked(best_span_v, v, pv, knots_v, &mut bv, &mut lv, &mut rv);
                (best_span_u, best_span_v, best_w0, best_w_div)
            } else {
                let span_u = find_span_from_hint(nu - 1, pu, u, knots_u, hint_u);
                let span_v = find_span_from_hint(nv - 1, pv, v, knots_v, hint_v);
                let (w0, wd) = eval_surface_point_on_spans(
                    surface, u, v, span_u, span_v, &mut bu, &mut lu, &mut ru, &mut bv, &mut lv,
                    &mut rv, &mut s_pt,
                )?;
                (span_u, span_v, w0, wd)
            };
            hint_u = span_u;
            hint_v = span_v;
            let first_u = span_u - pu;
            let first_v = span_v - pv;

            for d in 0..dim {
                r_vec[d] = s_pt[d] - target[d];
            }

            let gx_slot = &mut grad_x[local * dim..(local + 1) * dim];
            let mut gs_vec = vec![0.0_f64; dim];
            accumulate_envelope_distance(
                grad_dist[idx],
                &r_vec,
                target,
                &s_pt,
                squared,
                &mut gs_vec,
                gx_slot,
            );
            if gs_vec.iter().all(|&v| v == 0.0) {
                continue;
            }
            r_vec.copy_from_slice(&gs_vec);

            match weights {
                None => {
                    for (a, &na) in bu.iter().enumerate() {
                        if na == 0.0 {
                            continue;
                        }
                        let row = first_u + a;
                        for (b, &mb) in bv.iter().enumerate() {
                            if mb == 0.0 {
                                continue;
                            }
                            let n_ab = na * mb;
                            let base = (row * nv + first_v + b) * dim;
                            for (d, &gs_d) in r_vec.iter().enumerate() {
                                grad_p[base + d] += n_ab * gs_d;
                            }
                        }
                    }
                }
                Some(ws) => {
                    let gw = grad_w.as_deref_mut().unwrap();
                    for (a, &na) in bu.iter().enumerate() {
                        if na == 0.0 {
                            continue;
                        }
                        let row = first_u + a;
                        for (b, &mb) in bv.iter().enumerate() {
                            if mb == 0.0 {
                                continue;
                            }
                            let cidx = row * nv + first_v + b;
                            let base = cidx * dim;
                            let n_ab = na * mb;
                            let r_ab = safe_rat_weighted_term(n_ab, ws[cidx], w_div, w0_val);
                            let mut g_dot_diff = 0.0_f64;
                            for (d, &gs_d) in r_vec.iter().enumerate() {
                                grad_p[base + d] += r_ab * gs_d;
                                g_dot_diff += gs_d * (ctrlpts[base + d] - s_pt[d]);
                            }
                            if g_dot_diff != 0.0 {
                                gw[cidx] += scale_w((n_ab * g_dot_diff) / w0_val, w_div);
                            }
                        }
                    }
                }
            }
        }
        Ok((grad_x, grad_p, grad_w))
    })?;

    let mut grad_targets = Vec::with_capacity(expected_t);
    let mut grad_ctrlpts = vec![0.0_f64; n_ctrl * dim];
    let mut grad_weights = is_rat.then(|| vec![0.0_f64; n_ctrl]);

    for (gx, gp, gw) in partials {
        grad_targets.extend_from_slice(&gx);
        for (dst, src) in grad_ctrlpts.iter_mut().zip(gp.iter()) {
            *dst += *src;
        }
        if let (Some(dst_w), Some(src_w)) = (grad_weights.as_mut(), gw) {
            for (dst, src) in dst_w.iter_mut().zip(src_w.iter()) {
                *dst += *src;
            }
        }
    }

    validate_finite_slice(&grad_targets, "grad_targets")?;
    validate_finite_slice(&grad_ctrlpts, "grad_ctrlpts")?;
    if let Some(ref gw) = grad_weights {
        validate_finite_slice(gw, "grad_weights")?;
    }

    Ok(ProjectDistanceVjp {
        grad_targets,
        grad_ctrlpts,
        grad_weights,
    })
}

// Recompute only range-sensitive rows. Keep the inverse Hessian in extended
// exponent form until it has multiplied each tangent or residual component.
#[cold]
fn scaled_curve_adjoint(
    gu: f64,
    gy: Option<&[f64]>,
    tangent: &[f64],
    h_ref: f64,
    h_s: f64,
) -> ScaledF64 {
    let s = ScaledF64::from_f64;
    let mut rhs = s(gu);
    if let Some(seed) = gy {
        for (&g, &t) in seed.iter().zip(tangent) {
            rhs = rhs.add(s(g).mul(s(t)));
        }
    }
    rhs.div(s(-h_s)).div(s(h_ref)).div(s(h_ref))
}

pub fn project_curve_vjp(
    curve: &NurbsCurve,
    targets: &[f64],
    params: &[f64],
    grad_u: Option<&[f64]>,
    grad_points: Option<&[f64]>,
    grad_dist: Option<&[f64]>,
    squared_dist: bool,
) -> Result<CurveProjectVjp, NurbsError> {
    project_curve_vjp_saved(
        curve, targets, params, grad_u, grad_points, grad_dist, squared_dist, None,
    )
}

/// Internal binding for immutable forward snapshots. Only default projections
/// supply per-row convergence. Direct VJP callers have no such provenance.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn project_curve_vjp_saved(
    curve: &NurbsCurve,
    targets: &[f64],
    params: &[f64],
    grad_u: Option<&[f64]>,
    grad_points: Option<&[f64]>,
    grad_dist: Option<&[f64]>,
    squared_dist: bool,
    default_solve: Option<&[bool]>,
) -> Result<CurveProjectVjp, NurbsError> {
    let m = params.len();
    let dim = curve.dim();
    let num_ctrlpts = curve.num_ctrlpts();
    let expected_t = checked_product_2(m, dim, "project_curve_vjp buffer overflows usize")?;
    if targets.len() != expected_t {
        return Err(NurbsError::OutputBufferMismatch {
            expected: expected_t,
            actual: targets.len(),
        });
    }
    validate_finite_slice(targets, "targets")?;
    validate_optional_slice(grad_u, m, "grad_u")?;
    validate_optional_slice(grad_points, expected_t, "grad_points")?;
    validate_optional_slice(grad_dist, m, "grad_dist")?;

    let (u_min, u_max) = curve.domain();
    for &u in params {
        if !(u >= u_min && u <= u_max) {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
    }

    let is_rat = curve.is_rational();
    if m == 0 {
        return Ok(CurveProjectVjp {
            grad_targets: Vec::new(),
            grad_ctrlpts: vec![0.0; num_ctrlpts * dim],
            grad_weights: is_rat.then(|| vec![0.0; num_ctrlpts]),
            clamped: Vec::new(),
            singular: Vec::new(),
        });
    }

    let p = curve.degree();
    let p1 = p + 1;
    let dom_w = safe_span_width(u_min, u_max);
    let eps_dom_global = domain_eps_at(u_min.abs().max(u_max.abs()), dom_w);
    let periodic = curve_is_geometrically_periodic(curve, eps_dom_global);
    let work = p1
        .saturating_mul(p1)
        .saturating_mul(2)
        .saturating_add(p1.saturating_mul(dim * 3 + 4))
        .saturating_add(160);

    let partials = try_map_range_chunks(m, work, |start, end| {
        let count = end - start;
        let mut grad_x = vec![0.0_f64; count * dim];
        let mut grad_p = vec![0.0_f64; num_ctrlpts * dim];
        let mut grad_w = is_rat.then(|| vec![0.0_f64; num_ctrlpts]);
        let mut clamped = vec![false; count];
        let mut singular = vec![false; count];

        let mut ders_scratch = curve.new_ders_scratch(2)?;
        let mut basis_scratch = DersBasisScratch::new(p);
        let mut nders = vec![0.0_f64; 2 * p1];
        let mut hint = p;

        let mut c0 = vec![0.0_f64; dim];
        let mut c1 = vec![0.0_f64; dim];
        let mut c2 = vec![0.0_f64; dim];
        let mut t_hat = vec![0.0_f64; dim];
        let mut c2_perp = vec![0.0_f64; dim];
        let mut c1_left_buf = vec![0.0_f64; dim];
        let mut r_vec = vec![0.0_f64; dim];
        let mut u_r = vec![0.0_f64; dim];
        let mut rk_l = vec![0.0_f64; dim];
        let mut rk_r = vec![0.0_f64; dim];
        let mut diff_buf = vec![0.0_f64; dim];
        let mut gc0 = vec![0.0_f64; dim];
        let mut gc1 = vec![0.0_f64; dim];

        for local in 0..count {
            let idx = start + local;
            let u = params[idx];
            let target = &targets[idx * dim..(idx + 1) * dim];
            let eps_u = domain_eps_at(u, dom_w);
            let side_u =
                if is_interior_c_minus_1_knot(curve.knots(), p, num_ctrlpts - 1, u, u_min, u_max) {
                    let d_r =
                        curve.eval_ders_into_scratch(u, 0, Side::Right, &mut ders_scratch)?;
                    let dist_r = safe_dist(&d_r[0..dim], target);
                    let d_l =
                        curve.eval_ders_into_scratch(u, 0, Side::Left, &mut ders_scratch)?;
                    let dist_l = safe_dist(&d_l[0..dim], target);
                    if dist_l < dist_r {
                        Side::Left
                    } else {
                        Side::Right
                    }
                } else {
                    Side::Right
                };

            let d2 = curve.eval_ders_into_scratch(u, 2, side_u, &mut ders_scratch)?;
            c0.copy_from_slice(&d2[0..dim]);
            c1.copy_from_slice(&d2[dim..2 * dim]);
            c2.copy_from_slice(&d2[2 * dim..3 * dim]);

            for d in 0..dim {
                r_vec[d] = c0[d] - target[d];
            }
            let dist = safe_unit_vec(&r_vec, &mut u_r).unwrap_or(0.0);
            let c1_norm = safe_unit_vec(&c1, &mut t_hat).unwrap_or(0.0);
            let cos_f = scaled_cos_dot(&c1, &r_vec, c1_norm, dist);

            gc0.fill(0.0);
            gc1.fill(0.0);
            let gx_slot = &mut grad_x[local * dim..(local + 1) * dim];

            let gy = grad_points.map(|gp| &gp[idx * dim..(idx + 1) * dim]);
            let mut point_accumulated = false;
            if let Some(gd_slice) = grad_dist {
                // Combine only normal point seeds with the envelope. A
                // tangential seed needs the original joint IFT transpose.
                let normal = gy.filter(|v| dot(v, &c1) == 0.0);
                if let Some(env) = super::cubic_envelope::refined(
                    curve, u, target, gd_slice[idx], squared_dist, normal,
                ) {
                    env.accumulate(gx_slot, &mut grad_p, grad_w.as_deref_mut());
                    point_accumulated = normal.is_some();
                } else {
                    accumulate_envelope_distance(
                        gd_slice[idx],
                        &r_vec,
                        target,
                        &c0,
                        squared_dist,
                        &mut gc0,
                        gx_slot,
                    );
                }
            }

            let gu = grad_u.map_or(0.0, |g| g[idx]);
            let mut bar_u_tot = gu;
            let mut rescale = false;
            let mut residual_factor = None;
            if let Some(seed) = gy {
                for d in 0..dim {
                    if !point_accumulated {
                        gc0[d] += seed[d];
                    }
                    let term = seed[d] * c1[d];
                    rescale |= !term.is_normal() && seed[d] != 0.0 && c1[d] != 0.0;
                    bar_u_tot += term;
                }
            }

            let mut is_clamped = !periodic
                && ((u <= u_min + eps_u && cos_f > KKT_ACTIVE_REL_TOL)
                    || (u >= u_max - eps_u && cos_f < -KKT_ACTIVE_REL_TOL));

            // A large normal residual can hide strict outward activity in
            // the cosine. Compare the tangential length to the endpoint chord.
            if p == 1 && !periodic && !is_clamped && (u == u_min || u == u_max) {
                let first = if u == u_min { 0 } else { num_ctrlpts - 2 };
                let base = first * dim;
                let cp = curve.ctrlpts();
                let chord = safe_dist(&cp[base..base + dim], &cp[base + dim..base + 2 * dim]);
                let outward = if u == u_min { cos_f } else { -cos_f };
                is_clamped = chord > 0.0 && outward * dist > KKT_ACTIVE_REL_TOL * chord;
            }

            if !is_clamped {
                if let Some(kink_u) =
                    nearest_interior_kink(curve.knots(), u, u_min, u_max, eps_u, p)
                {
                    let d1_left =
                        curve.eval_ders_into_scratch(kink_u, 1, Side::Left, &mut ders_scratch)?;
                    let c0_left = d1_left[0..dim].to_vec();
                    c1_left_buf.copy_from_slice(&d1_left[dim..2 * dim]);
                    let d1_right =
                        curve.eval_ders_into_scratch(kink_u, 1, Side::Right, &mut ders_scratch)?;
                    let c0_right = &d1_right[0..dim];
                    let c1_right = &d1_right[dim..2 * dim];
                    for d in 0..dim {
                        rk_l[d] = c0_left[d] - target[d];
                        rk_r[d] = c0_right[d] - target[d];
                        diff_buf[d] = c1_right[d] - c1_left_buf[d];
                    }
                    let dist_l = safe_norm(&rk_l);
                    let dist_r = safe_norm(&rk_r);
                    let c1_l_norm = safe_norm(&c1_left_buf);
                    let c1_r_norm = safe_norm(c1_right);
                    let cos_l = scaled_cos_dot(&c1_left_buf, &rk_l, c1_l_norm, dist_l);
                    let cos_r = scaled_cos_dot(c1_right, &rk_r, c1_r_norm, dist_r);
                    let pos_jump = safe_dist(&c0_left, c0_right);
                    let pos_scale = safe_norm(&c0_left)
                        .max(safe_norm(c0_right))
                        .max(f64::MIN_POSITIVE);
                    let has_pos_jump = pos_jump > 1e-10 * pos_scale;
                    let tan_jump = safe_norm(&diff_buf);
                    if has_pos_jump {
                        let is_right_branch = u > kink_u || (u == kink_u && side_u == Side::Right);
                        if (is_right_branch && cos_r > KKT_ACTIVE_REL_TOL)
                            || (!is_right_branch && cos_l < -KKT_ACTIVE_REL_TOL)
                        {
                            is_clamped = true;
                        }
                    } else if tan_jump > 1e-10 * (c1_r_norm + c1_l_norm)
                        && cos_l <= KKT_ACTIVE_REL_TOL
                        && cos_r >= -KKT_ACTIVE_REL_TOL
                    {
                        is_clamped = true;
                    }
                }
            }

            clamped[local] = is_clamped;

            if !is_clamped {
                let (t_coeff, n_coeff, c2_perp_norm) = decompose_r_dot_s2(
                    &c2,
                    &u_r,
                    dist,
                    &t_hat,
                    c1_norm > 0.0,
                    &[],
                    false,
                    &mut c2_perp,
                );
                let h_ref = c1_norm
                    .max(safe_sqrt_prod(dist, t_coeff))
                    .max(safe_sqrt_prod(dist, c2_perp_norm));
                if !h_ref.is_finite() || h_ref == 0.0 {
                    singular[local] = true;
                } else {
                    let c1_s = c1_norm / h_ref;
                    let c1_s_sq = c1_s * c1_s;
                    let t_part_s = if dist > 0.0 && t_coeff != 0.0 {
                        scaled_ratio(t_coeff / h_ref, dist, h_ref)
                    } else {
                        0.0
                    };
                    let n_part_s = if dist > 0.0 && n_coeff != 0.0 {
                        scaled_ratio(n_coeff / h_ref, dist, h_ref)
                    } else {
                        0.0
                    };
                    let n_abs_s = if dist > 0.0 && c2_perp_norm > 0.0 {
                        (dist / h_ref) * (c2_perp_norm / h_ref)
                    } else {
                        0.0
                    };
                    let h_s = c1_s_sq + t_part_s + n_part_s;
                    let s_h_s = c1_s_sq + t_part_s.abs() + n_abs_s;
                    if !h_s.is_finite() || s_h_s == 0.0 || h_s <= SINGULAR_REL_TOL * s_h_s {
                        singular[local] = true;
                    } else if rescale || bar_u_tot != 0.0 {
                        let rhs = -bar_u_tot / h_s;
                        let coeff = rhs / h_ref;
                        rescale |= !rhs.is_normal() || !coeff.is_normal();
                        if !rescale {
                            for d in 0..dim {
                                let t = c1[d] / h_ref;
                                let r = r_vec[d] / h_ref;
                                diff_buf[d] = coeff * t;
                                gc1[d] = coeff * r;
                                if (c1[d] != 0.0 && (!t.is_normal() || !diff_buf[d].is_normal()))
                                    || (r_vec[d] != 0.0 && (!r.is_normal() || !gc1[d].is_normal()))
                                {
                                    rescale = true;
                                    break;
                                }
                            }
                        }
                        if rescale {
                            let factor = scaled_curve_adjoint(gu, gy, &c1, h_ref, h_s);
                            for d in 0..dim {
                                diff_buf[d] = factor.mul(ScaledF64::from_f64(c1[d])).to_f64();
                            }
                            // Delay rounding the residual term until the basis span
                            // scale is known. A tiny gc1 can still give a normal VJP.
                            gc1.copy_from_slice(&r_vec);
                            residual_factor = Some(factor);
                        }
                        for d in 0..dim {
                            gx_slot[d] -= diff_buf[d];
                            gc0[d] += diff_buf[d];
                        }
                    }
                }
            }

            // Keep clamp/singularity diagnostics even for zero cotangents.
            let active = gc0.iter().any(|&v| v != 0.0) || gc1.iter().any(|&v| v != 0.0);
            let mut row_weights = grad_w.as_deref_mut();
            if p == 1
                && is_rat
                && (active || gu != 0.0)
                && !is_clamped
                && !singular[local]
            {
                let span = find_span_from_hint(num_ctrlpts - 1, p, u, curve.knots(), hint);
                if regular_line_foot(
                    curve, span, u, target, &r_vec, &mut diff_buf,
                    default_solve.and_then(|rows| rows.get(idx).copied()),
                ) {
                    // Point and envelope seeds cannot change the line foot via
                    // weights. Separate gu before large terms can cancel it.
                    if gu != 0.0 {
                        add_line_parameter_weights(curve, span, u, gu, row_weights.unwrap());
                    }
                    row_weights = None;
                }
            }
            if active {
                accumulate_curve_ders1_ctrl_vjp(
                    curve,
                    u,
                    side_u,
                    &gc0,
                    &gc1,
                    residual_factor,
                    &mut basis_scratch,
                    &mut nders,
                    &mut hint,
                    &mut grad_p,
                    row_weights,
                )?;
            }
        }
        Ok((grad_x, grad_p, grad_w, clamped, singular))
    })?;

    let mut grad_targets = Vec::with_capacity(expected_t);
    let mut grad_ctrlpts = vec![0.0_f64; num_ctrlpts * dim];
    let mut grad_weights = is_rat.then(|| vec![0.0_f64; num_ctrlpts]);
    let mut clamped = Vec::with_capacity(m);
    let mut singular = Vec::with_capacity(m);

    for (gx, gp, gw, cl, sg) in partials {
        grad_targets.extend_from_slice(&gx);
        clamped.extend_from_slice(&cl);
        singular.extend_from_slice(&sg);
        for (dst, src) in grad_ctrlpts.iter_mut().zip(gp.iter()) {
            *dst += *src;
        }
        if let (Some(dst_w), Some(src_w)) = (grad_weights.as_mut(), gw) {
            for (dst, src) in dst_w.iter_mut().zip(src_w.iter()) {
                *dst += *src;
            }
        }
    }

    validate_finite_slice(&grad_targets, "grad_targets")?;
    validate_finite_slice(&grad_ctrlpts, "grad_ctrlpts")?;
    if let Some(ref gw) = grad_weights {
        validate_finite_slice(gw, "grad_weights")?;
    }

    Ok(CurveProjectVjp {
        grad_targets,
        grad_ctrlpts,
        grad_weights,
        clamped,
        singular,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn project_surface_vjp(
    surface: &NurbsSurface,
    targets: &[f64],
    params_u: &[f64],
    params_v: &[f64],
    grad_u: Option<&[f64]>,
    grad_v: Option<&[f64]>,
    grad_points: Option<&[f64]>,
    grad_dist: Option<&[f64]>,
    squared_dist: bool,
) -> Result<SurfaceProjectVjp, NurbsError> {
    if params_u.len() != params_v.len() {
        return Err(NurbsError::OutputBufferMismatch {
            expected: params_u.len(),
            actual: params_v.len(),
        });
    }
    let m = params_u.len();
    let dim = surface.dim();
    let nu = surface.num_ctrlpts_u();
    let nv = surface.num_ctrlpts_v();
    let n_ctrl = nu * nv;
    let expected_t = checked_product_2(m, dim, "project_surface_vjp buffer overflows usize")?;
    if targets.len() != expected_t {
        return Err(NurbsError::OutputBufferMismatch {
            expected: expected_t,
            actual: targets.len(),
        });
    }
    validate_finite_slice(targets, "targets")?;
    validate_optional_slice(grad_u, m, "grad_u")?;
    validate_optional_slice(grad_v, m, "grad_v")?;
    validate_optional_slice(grad_points, expected_t, "grad_points")?;
    validate_optional_slice(grad_dist, m, "grad_dist")?;

    let (u_min, u_max) = surface.domain_u();
    let (v_min, v_max) = surface.domain_v();
    for &u in params_u {
        if !(u >= u_min && u <= u_max) {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
    }
    for &v in params_v {
        if !(v >= v_min && v <= v_max) {
            return Err(NurbsError::ParameterVOutOfDomain {
                v,
                start: v_min,
                end: v_max,
            });
        }
    }

    let is_rat = surface.is_rational();
    if m == 0 {
        return Ok(SurfaceProjectVjp {
            grad_targets: Vec::new(),
            grad_ctrlpts: vec![0.0; n_ctrl * dim],
            grad_weights: is_rat.then(|| vec![0.0; n_ctrl]),
            clamped_u: Vec::new(),
            clamped_v: Vec::new(),
            singular: Vec::new(),
        });
    }

    let pu = surface.degree_u();
    let pv = surface.degree_v();
    let pu1 = pu + 1;
    let pv1 = pv + 1;
    let du_dom = safe_span_width(u_min, u_max);
    let dv_dom = safe_span_width(v_min, v_max);
    let eps_u_global = domain_eps_at(u_min.abs().max(u_max.abs()), du_dom);
    let eps_v_global = domain_eps_at(v_min.abs().max(v_max.abs()), dv_dom);
    let periodic_u = surface_is_geometrically_periodic_u(surface, eps_u_global);
    let periodic_v = surface_is_geometrically_periodic_v(surface, eps_v_global);
    let work = pu1
        .saturating_mul(pv1)
        .saturating_mul(dim * 3 + 6)
        .saturating_add(256);

    let partials = try_map_range_chunks(m, work, |start, end| {
        let count = end - start;
        let mut grad_x = vec![0.0_f64; count * dim];
        let mut grad_p = vec![0.0_f64; n_ctrl * dim];
        let mut grad_w = is_rat.then(|| vec![0.0_f64; n_ctrl]);
        let mut clamped_u = vec![false; count];
        let mut clamped_v = vec![false; count];
        let mut singular = vec![false; count];

        let mut ders_scratch = surface.new_ders_scratch(2)?;
        let mut scratch_u = DersBasisScratch::new(pu);
        let mut scratch_v = DersBasisScratch::new(pv);
        let mut nders_u = vec![0.0_f64; 2 * pu1];
        let mut nders_v = vec![0.0_f64; 2 * pv1];
        let mut hint_u = pu;
        let mut hint_v = pv;

        let mut s0 = vec![0.0_f64; dim];
        let mut su = vec![0.0_f64; dim];
        let mut sv = vec![0.0_f64; dim];
        let mut suu = vec![0.0_f64; dim];
        let mut suv = vec![0.0_f64; dim];
        let mut svv = vec![0.0_f64; dim];
        let mut e1 = vec![0.0_f64; dim];
        let mut e2 = vec![0.0_f64; dim];
        let mut v_perp = vec![0.0_f64; dim];
        let mut side_left_buf = vec![0.0_f64; dim];
        let mut r_vec = vec![0.0_f64; dim];
        let mut u_r = vec![0.0_f64; dim];
        let mut rk_l = vec![0.0_f64; dim];
        let mut rk_r = vec![0.0_f64; dim];
        let mut diff_buf = vec![0.0_f64; dim];
        let mut su_d0 = vec![0.0_f64; dim];
        let mut sv_d1 = vec![0.0_f64; dim];
        let mut gs = vec![0.0_f64; dim];
        let mut gsu = vec![0.0_f64; dim];
        let mut gsv = vec![0.0_f64; dim];

        for local in 0..count {
            let idx = start + local;
            let u = params_u[idx];
            let v = params_v[idx];
            let target = &targets[idx * dim..(idx + 1) * dim];
            let eps_u = domain_eps_at(u, du_dom);
            let eps_v = domain_eps_at(v, dv_dom);
            let disc_u = is_interior_c_minus_1_knot(surface.knots_u(), pu, nu - 1, u, u_min, u_max);
            let disc_v = is_interior_c_minus_1_knot(surface.knots_v(), pv, nv - 1, v, v_min, v_max);
            let (side_u, side_v) = if disc_u || disc_v {
                let u_sides: &[Side] = if disc_u { &[Side::Right, Side::Left] } else { &[Side::Right] };
                let v_sides: &[Side] = if disc_v { &[Side::Right, Side::Left] } else { &[Side::Right] };
                let mut best = (Side::Right, Side::Right);
                let mut best_dist = f64::INFINITY;
                for &su_side in u_sides {
                    for &sv_side in v_sides {
                        let d0 = surface.eval_ders_into_scratch(
                            u,
                            v,
                            0,
                            su_side,
                            sv_side,
                            &mut ders_scratch,
                        )?;
                        let dist_c = safe_dist(&d0[0..dim], target);
                        if dist_c < best_dist {
                            best_dist = dist_c;
                            best = (su_side, sv_side);
                        }
                    }
                }
                best
            } else {
                (Side::Right, Side::Right)
            };

            let d2 = surface.eval_ders_into_scratch(
                u,
                v,
                2,
                side_u,
                side_v,
                &mut ders_scratch,
            )?;
            s0.copy_from_slice(&d2[0..dim]);
            sv.copy_from_slice(&d2[dim..2 * dim]);
            svv.copy_from_slice(&d2[2 * dim..3 * dim]);
            su.copy_from_slice(&d2[3 * dim..4 * dim]);
            suv.copy_from_slice(&d2[4 * dim..5 * dim]);
            suu.copy_from_slice(&d2[6 * dim..7 * dim]);

            for d in 0..dim {
                r_vec[d] = s0[d] - target[d];
            }
            let dist = safe_unit_vec(&r_vec, &mut u_r).unwrap_or(0.0);
            let su_norm = safe_norm(&su);
            let sv_norm = safe_norm(&sv);
            let cos_f0 = scaled_cos_dot(&su, &r_vec, su_norm, dist);
            let cos_f1 = scaled_cos_dot(&sv, &r_vec, sv_norm, dist);

            gs.fill(0.0);
            gsu.fill(0.0);
            gsv.fill(0.0);
            let gx_slot = &mut grad_x[local * dim..(local + 1) * dim];

            if let Some(gd_slice) = grad_dist {
                accumulate_envelope_distance(
                    gd_slice[idx],
                    &r_vec,
                    target,
                    &s0,
                    squared_dist,
                    &mut gs,
                    gx_slot,
                );
            }

            let mut bar_u_tot = grad_u.map_or(0.0, |gu| gu[idx]);
            let mut bar_v_tot = grad_v.map_or(0.0, |gv| gv[idx]);
            if let Some(gp_slice) = grad_points {
                let gy = &gp_slice[idx * dim..(idx + 1) * dim];
                for d in 0..dim {
                    gs[d] += gy[d];
                    bar_u_tot += gy[d] * su[d];
                    bar_v_tot += gy[d] * sv[d];
                }
            }

            let mut cu = !periodic_u
                && ((u <= u_min + eps_u && cos_f0 > KKT_ACTIVE_REL_TOL)
                    || (u >= u_max - eps_u && cos_f0 < -KKT_ACTIVE_REL_TOL));
            let mut cv = !periodic_v
                && ((v <= v_min + eps_v && cos_f1 > KKT_ACTIVE_REL_TOL)
                    || (v >= v_max - eps_v && cos_f1 < -KKT_ACTIVE_REL_TOL));

            if !cu {
                if let Some(kink_u) =
                    nearest_interior_kink(surface.knots_u(), u, u_min, u_max, eps_u, pu)
                {
                    let dl = surface.eval_ders_into_scratch(
                        kink_u,
                        v,
                        1,
                        Side::Left,
                        side_v,
                        &mut ders_scratch,
                    )?;
                    let s0_l = dl[0..dim].to_vec();
                    side_left_buf.copy_from_slice(&dl[2 * dim..3 * dim]);
                    let dr = surface.eval_ders_into_scratch(
                        kink_u,
                        v,
                        1,
                        Side::Right,
                        side_v,
                        &mut ders_scratch,
                    )?;
                    let s0_r = &dr[0..dim];
                    let su_r = &dr[2 * dim..3 * dim];
                    for d in 0..dim {
                        rk_l[d] = s0_l[d] - target[d];
                        rk_r[d] = s0_r[d] - target[d];
                        diff_buf[d] = su_r[d] - side_left_buf[d];
                    }
                    let dist_l = safe_norm(&rk_l);
                    let dist_r = safe_norm(&rk_r);
                    let su_l_norm = safe_norm(&side_left_buf);
                    let su_r_norm = safe_norm(su_r);
                    let cos_l = scaled_cos_dot(&side_left_buf, &rk_l, su_l_norm, dist_l);
                    let cos_r = scaled_cos_dot(su_r, &rk_r, su_r_norm, dist_r);
                    let pos_jump = safe_dist(&s0_l, s0_r);
                    let pos_scale = safe_norm(&s0_l)
                        .max(safe_norm(s0_r))
                        .max(f64::MIN_POSITIVE);
                    let has_pos_jump = pos_jump > 1e-10 * pos_scale;
                    let tan_jump = safe_norm(&diff_buf);
                    if has_pos_jump {
                        let is_right_u = u > kink_u || (u == kink_u && side_u == Side::Right);
                        if (is_right_u && cos_r > KKT_ACTIVE_REL_TOL)
                            || (!is_right_u && cos_l < -KKT_ACTIVE_REL_TOL)
                        {
                            cu = true;
                        }
                    } else if tan_jump > 1e-10 * (su_r_norm + su_l_norm)
                        && cos_l <= KKT_ACTIVE_REL_TOL
                        && cos_r >= -KKT_ACTIVE_REL_TOL
                    {
                        cu = true;
                    }
                }
            }

            if !cv {
                if let Some(kink_v) =
                    nearest_interior_kink(surface.knots_v(), v, v_min, v_max, eps_v, pv)
                {
                    let dl = surface.eval_ders_into_scratch(
                        u,
                        kink_v,
                        1,
                        side_u,
                        Side::Left,
                        &mut ders_scratch,
                    )?;
                    let s0_l = dl[0..dim].to_vec();
                    side_left_buf.copy_from_slice(&dl[dim..2 * dim]);
                    let dr = surface.eval_ders_into_scratch(
                        u,
                        kink_v,
                        1,
                        side_u,
                        Side::Right,
                        &mut ders_scratch,
                    )?;
                    let s0_r = &dr[0..dim];
                    let sv_r = &dr[dim..2 * dim];
                    for d in 0..dim {
                        rk_l[d] = s0_l[d] - target[d];
                        rk_r[d] = s0_r[d] - target[d];
                        diff_buf[d] = sv_r[d] - side_left_buf[d];
                    }
                    let dist_l = safe_norm(&rk_l);
                    let dist_r = safe_norm(&rk_r);
                    let sv_l_norm = safe_norm(&side_left_buf);
                    let sv_r_norm = safe_norm(sv_r);
                    let cos_l = scaled_cos_dot(&side_left_buf, &rk_l, sv_l_norm, dist_l);
                    let cos_r = scaled_cos_dot(sv_r, &rk_r, sv_r_norm, dist_r);
                    let pos_jump = safe_dist(&s0_l, s0_r);
                    let pos_scale = safe_norm(&s0_l)
                        .max(safe_norm(s0_r))
                        .max(f64::MIN_POSITIVE);
                    let has_pos_jump = pos_jump > 1e-10 * pos_scale;
                    let tan_jump = safe_norm(&diff_buf);
                    if has_pos_jump {
                        let is_right_v = v > kink_v || (v == kink_v && side_v == Side::Right);
                        if (is_right_v && cos_r > KKT_ACTIVE_REL_TOL)
                            || (!is_right_v && cos_l < -KKT_ACTIVE_REL_TOL)
                        {
                            cv = true;
                        }
                    } else if tan_jump > 1e-10 * (sv_r_norm + sv_l_norm)
                        && cos_l <= KKT_ACTIVE_REL_TOL
                        && cos_r >= -KKT_ACTIVE_REL_TOL
                    {
                        cv = true;
                    }
                }
            }

            clamped_u[local] = cu;
            clamped_v[local] = cv;

            let has_e1 = safe_unit_vec(&su, &mut e1).is_some();
            let has_e2 = if has_e1 {
                let sv_e1 = dot(&sv, &e1);
                for d in 0..dim {
                    v_perp[d] = sv[d] - sv_e1 * e1[d];
                }
                safe_unit_vec(&v_perp, &mut e2)
                    .is_some_and(|vp_norm| vp_norm > 1e-14 * sv_norm)
            } else {
                safe_unit_vec(&sv, &mut e2).is_some()
            };

            let (tu_coeff, nu_coeff, suu_perp_norm) = if !cu && cv {
                let has_eu = safe_unit_vec(&su, &mut v_perp).is_some();
                decompose_r_dot_s2(&suu, &u_r, dist, &v_perp, has_eu, &[], false, &mut diff_buf)
            } else {
                decompose_r_dot_s2(&suu, &u_r, dist, &e1, has_e1, &e2, has_e2, &mut diff_buf)
            };
            let (tv_coeff, nv_coeff, svv_perp_norm) = if cu && !cv {
                let has_ev = safe_unit_vec(&sv, &mut v_perp).is_some();
                decompose_r_dot_s2(&svv, &u_r, dist, &v_perp, has_ev, &[], false, &mut diff_buf)
            } else {
                decompose_r_dot_s2(&svv, &u_r, dist, &e1, has_e1, &e2, has_e2, &mut diff_buf)
            };
            let (tuv_coeff, nuv_coeff, _suv_perp_norm) =
                decompose_r_dot_s2(&suv, &u_r, dist, &e1, has_e1, &e2, has_e2, &mut diff_buf);

            let d0 = su_norm
                .max(safe_sqrt_prod(dist, tu_coeff))
                .max(safe_sqrt_prod(dist, suu_perp_norm));
            let d1 = sv_norm
                .max(safe_sqrt_prod(dist, tv_coeff))
                .max(safe_sqrt_prod(dist, svv_perp_norm));

            let mut th00 = 0.0_f64;
            let mut s_h00 = 0.0_f64;
            if d0 > 0.0 && d0.is_finite() {
                let inv_d0 = 1.0 / d0;
                let use_inv = inv_d0.is_finite();
                let mut g00_n = 0.0_f64;
                for d in 0..dim {
                    let v0 = if use_inv { su[d] * inv_d0 } else { su[d] / d0 };
                    su_d0[d] = v0;
                    g00_n += v0 * v0;
                }
                let t_u_n = if dist > 0.0 && tu_coeff != 0.0 {
                    scaled_ratio(tu_coeff / d0, dist, d0)
                } else {
                    0.0
                };
                let n_u_n = if dist > 0.0 && nu_coeff != 0.0 {
                    scaled_ratio(nu_coeff / d0, dist, d0)
                } else {
                    0.0
                };
                let n_u_abs = if dist > 0.0 && suu_perp_norm > 0.0 {
                    (dist / d0) * (suu_perp_norm / d0)
                } else {
                    0.0
                };
                th00 = g00_n + t_u_n + n_u_n;
                s_h00 = g00_n + t_u_n.abs() + n_u_abs;
            } else {
                su_d0.fill(0.0);
            }

            let mut th11 = 0.0_f64;
            let mut s_h11 = 0.0_f64;
            if d1 > 0.0 && d1.is_finite() {
                let inv_d1 = 1.0 / d1;
                let use_inv = inv_d1.is_finite();
                let mut g11_n = 0.0_f64;
                for d in 0..dim {
                    let v1 = if use_inv { sv[d] * inv_d1 } else { sv[d] / d1 };
                    sv_d1[d] = v1;
                    g11_n += v1 * v1;
                }
                let t_v_n = if dist > 0.0 && tv_coeff != 0.0 {
                    scaled_ratio(tv_coeff / d1, dist, d1)
                } else {
                    0.0
                };
                let n_v_n = if dist > 0.0 && nv_coeff != 0.0 {
                    scaled_ratio(nv_coeff / d1, dist, d1)
                } else {
                    0.0
                };
                let n_v_abs = if dist > 0.0 && svv_perp_norm > 0.0 {
                    (dist / d1) * (svv_perp_norm / d1)
                } else {
                    0.0
                };
                th11 = g11_n + t_v_n + n_v_n;
                s_h11 = g11_n + t_v_n.abs() + n_v_abs;
            } else {
                sv_d1.fill(0.0);
            }

            let mut th01 = 0.0_f64;
            if d0 > 0.0 && d1 > 0.0 && d0.is_finite() && d1.is_finite() {
                let g01_n = dot(&su_d0, &sv_d1);
                let t_uv_n = if dist > 0.0 && tuv_coeff != 0.0 {
                    scaled_ratio(tuv_coeff / d0, dist, d1)
                } else {
                    0.0
                };
                let n_uv_n = if dist > 0.0 && nuv_coeff != 0.0 {
                    scaled_ratio(nuv_coeff / d0, dist, d1)
                } else {
                    0.0
                };
                th01 = g01_n + t_uv_n + n_uv_n;
            }

            let mut lu_n = 0.0_f64;
            let mut lv_n = 0.0_f64;

            match (cu, cv) {
                (true, true) => {}
                (true, false) => {
                    if !th11.is_finite()
                        || d1 == 0.0
                        || s_h11 == 0.0
                        || th11 <= SINGULAR_REL_TOL * s_h11
                    {
                        singular[local] = true;
                    } else if bar_v_tot != 0.0 {
                        let cand = (-bar_v_tot / th11) / d1;
                        if cand.is_finite() {
                            lv_n = cand;
                        } else {
                            singular[local] = true;
                        }
                    }
                }
                (false, true) => {
                    if !th00.is_finite()
                        || d0 == 0.0
                        || s_h00 == 0.0
                        || th00 <= SINGULAR_REL_TOL * s_h00
                    {
                        singular[local] = true;
                    } else if bar_u_tot != 0.0 {
                        let cand = (-bar_u_tot / th00) / d0;
                        if cand.is_finite() {
                            lu_n = cand;
                        } else {
                            singular[local] = true;
                        }
                    }
                }
                (false, false) => {
                    let det_norm = th00 * th11 - th01 * th01;
                    let norm_scale = (th00 * th00 + th01 * th01).max(th01 * th01 + th11 * th11);
                    if !det_norm.is_finite()
                        || d0 == 0.0
                        || d1 == 0.0
                        || !d0.is_finite()
                        || !d1.is_finite()
                        || s_h00 == 0.0
                        || s_h11 == 0.0
                        || th00 <= SINGULAR_REL_TOL * s_h00
                        || th11 <= SINGULAR_REL_TOL * s_h11
                        || det_norm <= SINGULAR_REL_TOL * norm_scale.max(1.0)
                    {
                        singular[local] = true;
                    } else if bar_u_tot != 0.0 || bar_v_tot != 0.0 {
                        let rhs0 = -bar_u_tot / d0;
                        let rhs1 = -bar_v_tot / d1;
                        if rhs0.is_finite() && rhs1.is_finite() {
                            if let Some((cand_u, cand_v)) = solve_2x2_closed_form(
                                th00,
                                th01,
                                th01,
                                th11,
                                rhs0,
                                rhs1,
                                SINGULAR_REL_TOL,
                            ) {
                                if cand_u.is_finite() && cand_v.is_finite() {
                                    lu_n = cand_u;
                                    lv_n = cand_v;
                                } else {
                                    singular[local] = true;
                                }
                            } else {
                                singular[local] = true;
                            }
                        } else {
                            singular[local] = true;
                        }
                    }
                }
            }

            if lu_n != 0.0 || lv_n != 0.0 {
                let ru_coeff = if d0 > 0.0 && dist > 0.0 {
                    scaled_ratio(lu_n, dist, d0)
                } else {
                    0.0
                };
                let rv_coeff = if d1 > 0.0 && dist > 0.0 {
                    scaled_ratio(lv_n, dist, d1)
                } else {
                    0.0
                };
                for d in 0..dim {
                    let tan_comb = lu_n * su_d0[d] + lv_n * sv_d1[d];
                    gx_slot[d] -= tan_comb;
                    gs[d] += tan_comb;
                    gsu[d] = ru_coeff * u_r[d];
                    gsv[d] = rv_coeff * u_r[d];
                }
            }

            if gs.iter().any(|&val| val != 0.0)
                || gsu.iter().any(|&val| val != 0.0)
                || gsv.iter().any(|&val| val != 0.0)
            {
                accumulate_surface_ders1_ctrl_vjp(
                    surface,
                    u,
                    v,
                    side_u,
                    side_v,
                    &gs,
                    &gsu,
                    &gsv,
                    &mut scratch_u,
                    &mut scratch_v,
                    &mut nders_u,
                    &mut nders_v,
                    &mut hint_u,
                    &mut hint_v,
                    &mut grad_p,
                    grad_w.as_deref_mut(),
                )?;
            }
        }
        Ok((grad_x, grad_p, grad_w, clamped_u, clamped_v, singular))
    })?;

    let mut grad_targets = Vec::with_capacity(expected_t);
    let mut grad_ctrlpts = vec![0.0_f64; n_ctrl * dim];
    let mut grad_weights = is_rat.then(|| vec![0.0_f64; n_ctrl]);
    let mut clamped_u = Vec::with_capacity(m);
    let mut clamped_v = Vec::with_capacity(m);
    let mut singular = Vec::with_capacity(m);

    for (gx, gp, gw, cu, cv, sg) in partials {
        grad_targets.extend_from_slice(&gx);
        clamped_u.extend_from_slice(&cu);
        clamped_v.extend_from_slice(&cv);
        for (dst, src) in grad_ctrlpts.iter_mut().zip(gp.iter()) {
            *dst += *src;
        }
        if let (Some(dst_w), Some(src_w)) = (grad_weights.as_mut(), gw) {
            for (dst, src) in dst_w.iter_mut().zip(src_w.iter()) {
                *dst += *src;
            }
        }
        singular.extend_from_slice(&sg);
    }

    validate_finite_slice(&grad_targets, "grad_targets")?;
    validate_finite_slice(&grad_ctrlpts, "grad_ctrlpts")?;
    if let Some(ref gw) = grad_weights {
        validate_finite_slice(gw, "grad_weights")?;
    }

    Ok(SurfaceProjectVjp {
        grad_targets,
        grad_ctrlpts,
        grad_weights,
        clamped_u,
        clamped_v,
        singular,
    })
}
