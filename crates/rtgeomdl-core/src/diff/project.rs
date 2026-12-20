use super::curve_eval::{accumulate_curve_ders1_ctrl_vjp, local_curve_weight_divisor, scale_w};
use super::surface_eval::{accumulate_surface_ders1_ctrl_vjp, patch_surface_weight_divisor};
use super::{
    checked_product_2, validate_finite_slice, CurveProjectVjp, ProjectDistanceVjp,
    SurfaceProjectVjp,
};
use crate::basis::{basis_funs_unchecked, find_span_from_hint, DersBasisScratch, Side};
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

pub fn project_curve_distance_vjp(
    curve: &NurbsCurve,
    targets: &[f64],
    params: &[f64],
    grad_dist: &[f64],
    squared: bool,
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
        let mut r_vec = vec![0.0_f64; dim];
        let mut hint = p;

        for local in 0..count {
            let idx = start + local;
            let u = params[idx];
            let span = find_span_from_hint(n, p, u, knots, hint);
            hint = span;
            basis_funs_unchecked(span, u, p, knots, &mut basis, &mut left, &mut right);
            let first = span - p;

            let mut w0_val = 1.0_f64;
            let mut w_div = 1.0_f64;
            match weights {
                None => {
                    c_pt.fill(0.0);
                    for (j, &nb) in basis.iter().enumerate() {
                        let base = (first + j) * dim;
                        for (d, dst) in c_pt.iter_mut().enumerate() {
                            *dst += nb * ctrlpts[base + d];
                        }
                    }
                }
                Some(ws) => {
                    w_div = local_curve_weight_divisor(ws, first, p1);
                    let mut w0 = 0.0_f64;
                    c_pt.fill(0.0);
                    for (j, &nb) in basis.iter().enumerate() {
                        let cidx = first + j;
                        let nw = nb * scale_w(ws[cidx], w_div);
                        w0 += nw;
                        let base = cidx * dim;
                        for (d, dst) in c_pt.iter_mut().enumerate() {
                            *dst += nw * ctrlpts[base + d];
                        }
                    }
                    if !w0.is_finite() || w0 == 0.0 {
                        return Err(NurbsError::ZeroRationalDenominator { u });
                    }
                    w0_val = w0;
                    let inv_w0 = 1.0 / w0;
                    if inv_w0.is_finite() {
                        for dst in &mut c_pt {
                            *dst *= inv_w0;
                        }
                    } else {
                        for dst in &mut c_pt {
                            *dst /= w0;
                        }
                    }
                }
            }

            let target = &targets[idx * dim..(idx + 1) * dim];
            for d in 0..dim {
                r_vec[d] = c_pt[d] - target[d];
            }

            let gx_slot = &mut grad_x[local * dim..(local + 1) * dim];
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
            r_vec.copy_from_slice(&gc_vec);
            let mut g_dot_c = 0.0_f64;
            for d in 0..dim {
                g_dot_c += r_vec[d] * c_pt[d];
            }

            match weights {
                None => {
                    for (j, &nb) in basis.iter().enumerate() {
                        let base = (first + j) * dim;
                        for (d, &gc_d) in r_vec.iter().enumerate() {
                            grad_p[base + d] += nb * gc_d;
                        }
                    }
                }
                Some(ws) => {
                    let inv_w0 = 1.0 / w0_val;
                    let use_inv = inv_w0.is_finite();
                    let gw = grad_w.as_deref_mut().unwrap();
                    for (j, &nb) in basis.iter().enumerate() {
                        let cidx = first + j;
                        let base = cidx * dim;
                        let wj = scale_w(ws[cidx], w_div);
                        let rj = if use_inv {
                            (nb * wj) * inv_w0
                        } else {
                            (nb * wj) / w0_val
                        };
                        let mut g_dot_p = 0.0_f64;
                        for (d, &gc_d) in r_vec.iter().enumerate() {
                            grad_p[base + d] += rj * gc_d;
                            g_dot_p += gc_d * ctrlpts[base + d];
                        }
                        let num = nb * (g_dot_p - g_dot_c);
                        let contrib = if use_inv { num * inv_w0 } else { num / w0_val };
                        gw[cidx] += scale_w(contrib, w_div);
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
            return Err(NurbsError::ParameterOutOfDomain {
                u: v,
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
        let mut r_vec = vec![0.0_f64; dim];
        let mut hint_u = pu;
        let mut hint_v = pv;

        for local in 0..count {
            let idx = start + local;
            let u = params_u[idx];
            let v = params_v[idx];
            let span_u = find_span_from_hint(nu - 1, pu, u, knots_u, hint_u);
            let span_v = find_span_from_hint(nv - 1, pv, v, knots_v, hint_v);
            hint_u = span_u;
            hint_v = span_v;
            basis_funs_unchecked(span_u, u, pu, knots_u, &mut bu, &mut lu, &mut ru);
            basis_funs_unchecked(span_v, v, pv, knots_v, &mut bv, &mut lv, &mut rv);
            let first_u = span_u - pu;
            let first_v = span_v - pv;

            let mut w0_val = 1.0_f64;
            let mut w_div = 1.0_f64;
            match weights {
                None => {
                    s_pt.fill(0.0);
                    for (a, &na) in bu.iter().enumerate() {
                        let row = first_u + a;
                        for (b, &mb) in bv.iter().enumerate() {
                            let n_ab = na * mb;
                            let base = (row * nv + first_v + b) * dim;
                            for (d, dst) in s_pt.iter_mut().enumerate() {
                                *dst += n_ab * ctrlpts[base + d];
                            }
                        }
                    }
                }
                Some(ws) => {
                    w_div = patch_surface_weight_divisor(ws, first_u, first_v, pu1, pv1, nv);
                    let mut w0 = 0.0_f64;
                    s_pt.fill(0.0);
                    for (a, &na) in bu.iter().enumerate() {
                        let row = first_u + a;
                        for (b, &mb) in bv.iter().enumerate() {
                            let cidx = row * nv + first_v + b;
                            let nw = na * mb * scale_w(ws[cidx], w_div);
                            w0 += nw;
                            let base = cidx * dim;
                            for (d, dst) in s_pt.iter_mut().enumerate() {
                                *dst += nw * ctrlpts[base + d];
                            }
                        }
                    }
                    if !w0.is_finite() || w0 == 0.0 {
                        return Err(NurbsError::ZeroRationalDenominator { u });
                    }
                    w0_val = w0;
                    let inv_w0 = 1.0 / w0;
                    if inv_w0.is_finite() {
                        for dst in &mut s_pt {
                            *dst *= inv_w0;
                        }
                    } else {
                        for dst in &mut s_pt {
                            *dst /= w0;
                        }
                    }
                }
            }

            let target = &targets[idx * dim..(idx + 1) * dim];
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
            let mut g_dot_s = 0.0_f64;
            for d in 0..dim {
                g_dot_s += r_vec[d] * s_pt[d];
            }

            match weights {
                None => {
                    for (a, &na) in bu.iter().enumerate() {
                        let row = first_u + a;
                        for (b, &mb) in bv.iter().enumerate() {
                            let n_ab = na * mb;
                            let base = (row * nv + first_v + b) * dim;
                            for (d, &gs_d) in r_vec.iter().enumerate() {
                                grad_p[base + d] += n_ab * gs_d;
                            }
                        }
                    }
                }
                Some(ws) => {
                    let inv_w0 = 1.0 / w0_val;
                    let use_inv = inv_w0.is_finite();
                    let gw = grad_w.as_deref_mut().unwrap();
                    for (a, &na) in bu.iter().enumerate() {
                        let row = first_u + a;
                        for (b, &mb) in bv.iter().enumerate() {
                            let cidx = row * nv + first_v + b;
                            let base = cidx * dim;
                            let n_ab = na * mb;
                            let w_ij = scale_w(ws[cidx], w_div);
                            let r_ab = if use_inv {
                                (n_ab * w_ij) * inv_w0
                            } else {
                                (n_ab * w_ij) / w0_val
                            };
                            let mut g_dot_p = 0.0_f64;
                            for (d, &gs_d) in r_vec.iter().enumerate() {
                                grad_p[base + d] += r_ab * gs_d;
                                g_dot_p += gs_d * ctrlpts[base + d];
                            }
                            let num = n_ab * (g_dot_p - g_dot_s);
                            let contrib = if use_inv { num * inv_w0 } else { num / w0_val };
                            gw[cidx] += scale_w(contrib, w_div);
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

pub fn project_curve_vjp(
    curve: &NurbsCurve,
    targets: &[f64],
    params: &[f64],
    grad_u: Option<&[f64]>,
    grad_points: Option<&[f64]>,
    grad_dist: Option<&[f64]>,
    squared_dist: bool,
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

            let d2 = curve.eval_ders_into_scratch(u, 2, Side::Right, &mut ders_scratch)?;
            c0.copy_from_slice(&d2[0..dim]);
            c1.copy_from_slice(&d2[dim..2 * dim]);
            c2.copy_from_slice(&d2[2 * dim..3 * dim]);

            for d in 0..dim {
                r_vec[d] = c0[d] - target[d];
            }
            let dist = safe_unit_vec(&r_vec, &mut u_r).unwrap_or(0.0);
            let c1_norm = safe_norm(&c1);
            let c2_norm = safe_norm(&c2);
            let cos_f = scaled_cos_dot(&c1, &r_vec, c1_norm, dist);

            gc0.fill(0.0);
            gc1.fill(0.0);
            let gx_slot = &mut grad_x[local * dim..(local + 1) * dim];

            if let Some(gd_slice) = grad_dist {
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

            let mut bar_u_tot = grad_u.map_or(0.0, |gu| gu[idx]);
            if let Some(gp_slice) = grad_points {
                let gy = &gp_slice[idx * dim..(idx + 1) * dim];
                for d in 0..dim {
                    gc0[d] += gy[d];
                    bar_u_tot += gy[d] * c1[d];
                }
            }

            let mut is_clamped = !periodic
                && ((u <= u_min + eps_u && cos_f > KKT_ACTIVE_REL_TOL)
                    || (u >= u_max - eps_u && cos_f < -KKT_ACTIVE_REL_TOL));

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
                    if (has_pos_jump
                        && ((u >= kink_u && cos_r > KKT_ACTIVE_REL_TOL)
                            || (u < kink_u && cos_l < -KKT_ACTIVE_REL_TOL)))
                        || (tan_jump > 1e-10 * (c1_r_norm + c1_l_norm)
                            && cos_l <= KKT_ACTIVE_REL_TOL
                            && cos_r >= -KKT_ACTIVE_REL_TOL)
                    {
                        is_clamped = true;
                    }
                }
            }

            clamped[local] = is_clamped;

            if !is_clamped {
                let scale = c1_norm.max(c2_norm).max(dist);
                if !scale.is_finite() || scale == 0.0 {
                    singular[local] = true;
                } else {
                    let c1_s_norm = c1_norm / scale;
                    let c2_s_norm = c2_norm / scale;
                    let dist_s = dist / scale;
                    let c1_s_sq = c1_s_norm * c1_s_norm;
                    let r_dot_c2_s = if dist > 0.0 {
                        (dot(&u_r, &c2) / scale) * dist_s
                    } else {
                        0.0
                    };
                    let h_s = c1_s_sq + r_dot_c2_s;
                    let s_h_s = c1_s_sq + c2_s_norm * dist_s;
                    if !h_s.is_finite() || s_h_s == 0.0 || h_s <= SINGULAR_REL_TOL * s_h_s {
                        singular[local] = true;
                    } else if bar_u_tot != 0.0 {
                        let coeff = (-bar_u_tot / h_s) / scale;
                        if !coeff.is_finite() {
                            singular[local] = true;
                        } else {
                            let inv_scale = 1.0 / scale;
                            let use_inv = inv_scale.is_finite();
                            for d in 0..dim {
                                let c1_sd = if use_inv {
                                    c1[d] * inv_scale
                                } else {
                                    c1[d] / scale
                                };
                                let r_sd = if use_inv {
                                    r_vec[d] * inv_scale
                                } else {
                                    r_vec[d] / scale
                                };
                                gx_slot[d] -= coeff * c1_sd;
                                gc0[d] += coeff * c1_sd;
                                gc1[d] = coeff * r_sd;
                            }
                        }
                    }
                }
            }

            if gc0.iter().any(|&v| v != 0.0) || gc1.iter().any(|&v| v != 0.0) {
                accumulate_curve_ders1_ctrl_vjp(
                    curve,
                    u,
                    &gc0,
                    &gc1,
                    &mut basis_scratch,
                    &mut nders,
                    &mut hint,
                    &mut grad_p,
                    grad_w.as_deref_mut(),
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
            return Err(NurbsError::ParameterOutOfDomain {
                u: v,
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

            let d2 = surface.eval_ders_into_scratch(
                u,
                v,
                2,
                Side::Right,
                Side::Right,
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
            let suu_norm = safe_norm(&suu);
            let svv_norm = safe_norm(&svv);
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
                        Side::Right,
                        &mut ders_scratch,
                    )?;
                    let s0_l = dl[0..dim].to_vec();
                    side_left_buf.copy_from_slice(&dl[2 * dim..3 * dim]);
                    let dr = surface.eval_ders_into_scratch(
                        kink_u,
                        v,
                        1,
                        Side::Right,
                        Side::Right,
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
                    if (has_pos_jump
                        && ((u >= kink_u && cos_r > KKT_ACTIVE_REL_TOL)
                            || (u < kink_u && cos_l < -KKT_ACTIVE_REL_TOL)))
                        || (tan_jump > 1e-10 * (su_r_norm + su_l_norm)
                            && cos_l <= KKT_ACTIVE_REL_TOL
                            && cos_r >= -KKT_ACTIVE_REL_TOL)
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
                        Side::Right,
                        Side::Left,
                        &mut ders_scratch,
                    )?;
                    let s0_l = dl[0..dim].to_vec();
                    side_left_buf.copy_from_slice(&dl[dim..2 * dim]);
                    let dr = surface.eval_ders_into_scratch(
                        u,
                        kink_v,
                        1,
                        Side::Right,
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
                    if (has_pos_jump
                        && ((v >= kink_v && cos_r > KKT_ACTIVE_REL_TOL)
                            || (v < kink_v && cos_l < -KKT_ACTIVE_REL_TOL)))
                        || (tan_jump > 1e-10 * (sv_r_norm + sv_l_norm)
                            && cos_l <= KKT_ACTIVE_REL_TOL
                            && cos_r >= -KKT_ACTIVE_REL_TOL)
                    {
                        cv = true;
                    }
                }
            }

            clamped_u[local] = cu;
            clamped_v[local] = cv;

            let scale_u = su_norm.max(suu_norm).max(dist);
            let d0 = if scale_u > 0.0 && scale_u.is_finite() {
                let s_su = su_norm / scale_u;
                scale_u * (s_su * s_su + (suu_norm / scale_u) * (dist / scale_u)).sqrt()
            } else {
                0.0
            };
            let scale_v = sv_norm.max(svv_norm).max(dist);
            let d1 = if scale_v > 0.0 && scale_v.is_finite() {
                let s_sv = sv_norm / scale_v;
                scale_v * (s_sv * s_sv + (svv_norm / scale_v) * (dist / scale_v)).sqrt()
            } else {
                0.0
            };

            let mut th00 = 0.0_f64;
            if d0 > 0.0 && d0.is_finite() {
                let inv_d0 = 1.0 / d0;
                let use_inv = inv_d0.is_finite();
                let mut g00_n = 0.0_f64;
                for d in 0..dim {
                    let v0 = if use_inv { su[d] * inv_d0 } else { su[d] / d0 };
                    su_d0[d] = v0;
                    g00_n += v0 * v0;
                }
                let r_suu_n = if dist > 0.0 {
                    scaled_ratio(dot(&u_r, &suu) / d0, dist, d0)
                } else {
                    0.0
                };
                th00 = g00_n + r_suu_n;
            } else {
                su_d0.fill(0.0);
            }

            let mut th11 = 0.0_f64;
            if d1 > 0.0 && d1.is_finite() {
                let inv_d1 = 1.0 / d1;
                let use_inv = inv_d1.is_finite();
                let mut g11_n = 0.0_f64;
                for d in 0..dim {
                    let v1 = if use_inv { sv[d] * inv_d1 } else { sv[d] / d1 };
                    sv_d1[d] = v1;
                    g11_n += v1 * v1;
                }
                let r_svv_n = if dist > 0.0 {
                    scaled_ratio(dot(&u_r, &svv) / d1, dist, d1)
                } else {
                    0.0
                };
                th11 = g11_n + r_svv_n;
            } else {
                sv_d1.fill(0.0);
            }

            let mut th01 = 0.0_f64;
            if d0 > 0.0 && d1 > 0.0 && d0.is_finite() && d1.is_finite() {
                let g01_n = dot(&su_d0, &sv_d1);
                let r_suv_n = if dist > 0.0 {
                    scaled_ratio(dot(&u_r, &suv) / d0, dist, d1)
                } else {
                    0.0
                };
                th01 = g01_n + r_suv_n;
            }

            let mut lu_n = 0.0_f64;
            let mut lv_n = 0.0_f64;

            match (cu, cv) {
                (true, true) => {}
                (true, false) => {
                    if !th11.is_finite() || d1 == 0.0 || th11 <= SINGULAR_REL_TOL {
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
                    if !th00.is_finite() || d0 == 0.0 || th00 <= SINGULAR_REL_TOL {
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
                        || th00 <= SINGULAR_REL_TOL
                        || th11 <= SINGULAR_REL_TOL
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
