use super::curve_eval::{
    add_scaled_f64, mul_div_pow_k, mul_div_pow_k_pow2, safe_rat_weighted_term,
    safe_rat_weighted_term_div, scale_w, scale_w_div, WeightDiv,
};
use super::{
    checked_product_2, checked_product_3, needs_scaled_axis, validate_finite_slice,
    validate_tangent_inputs, SurfaceEvalVjp,
};
use crate::basis::{
    ders_basis_funs_rescaled_with_scratch, div_pow_k, find_span_from_hint, find_span_side,
    DersBasisScratch, Side,
};
use crate::error::NurbsError;
use crate::homog::{
    binary_exp, cp_needs_weight_norm, cp_scale_bounds, pow2_ceil_scale, pow2_max_scale,
    scale_pow2_i64,
};
use crate::knot::validate_knot_vector;
use crate::parallel::{
    try_for_each_indexed_chunk_mut_2, try_for_each_indexed_chunk_mut_3, try_map_range_chunks,
};
use crate::surface::NurbsSurface;

fn validate_surface_domain_params(
    surface: &NurbsSurface,
    us: &[f64],
    vs: &[f64],
) -> Result<(), NurbsError> {
    let (u_min, u_max) = surface.domain_u();
    let (v_min, v_max) = surface.domain_v();
    for &u in us {
        if !(u >= u_min && u <= u_max) {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
    }
    for &v in vs {
        if !(v >= v_min && v <= v_max) {
            return Err(NurbsError::ParameterVOutOfDomain {
                v,
                start: v_min,
                end: v_max,
            });
        }
    }
    Ok(())
}

#[inline]
fn surface_vjp_work_per_item(surface: &NurbsSurface) -> usize {
    let pu1 = surface.degree_u().saturating_add(1);
    let pv1 = surface.degree_v().saturating_add(1);
    let r = usize::from(surface.is_rational());
    pu1.saturating_mul(pv1)
        .saturating_mul(surface.dim().saturating_add(r).saturating_add(3))
        .saturating_add(128)
}

#[inline]
pub(super) fn active_patch_weight_divisor(
    nu0: &[f64],
    nv0: &[f64],
    weights: &[f64],
    first_u: usize,
    first_v: usize,
    nv: usize,
) -> Option<f64> {
    let mut w_min = f64::INFINITY;
    let mut w_max = 0.0_f64;
    for (a, &na) in nu0.iter().enumerate() {
        if na == 0.0 {
            continue;
        }
        let row_base = (first_u + a) * nv + first_v;
        for (b, &mb) in nv0.iter().enumerate() {
            if mb == 0.0 {
                continue;
            }
            let av = weights[row_base + b].abs();
            if av < w_min {
                w_min = av;
            }
            if av > w_max {
                w_max = av;
            }
        }
    }
    if !w_max.is_finite() || w_max <= 0.0 {
        return None;
    }
    Some(if w_min >= 1e-30 && w_max <= 1e30 {
        1.0
    } else {
        pow2_max_scale(w_max)
    })
}

#[inline]
fn active_patch_weight_div_opt(
    nu0: &[f64],
    nv0: &[f64],
    weights: &[f64],
    first_u: usize,
    first_v: usize,
    nv: usize,
    force_w_norm: bool,
) -> Option<WeightDiv> {
    let mut w_min = f64::INFINITY;
    let mut w_max = 0.0_f64;
    for (a, &na) in nu0.iter().enumerate() {
        if na == 0.0 {
            continue;
        }
        let row_base = (first_u + a) * nv + first_v;
        for (b, &mb) in nv0.iter().enumerate() {
            if mb == 0.0 {
                continue;
            }
            let av = weights[row_base + b].abs();
            if av < w_min {
                w_min = av;
            }
            if av > w_max {
                w_max = av;
            }
        }
    }
    if !w_max.is_finite() || w_max <= 0.0 {
        return None;
    }
    Some(if !force_w_norm && w_min >= 1e-30 && w_max <= 1e30 {
        WeightDiv::ONE
    } else {
        WeightDiv::from_w_max(w_max)
    })
}

#[inline]
fn div_pow_kl(mut val: f64, hu: f64, k: usize, hv: f64, l: usize) -> f64 {
    if val == 0.0 || (hu == 1.0 && hv == 1.0) {
        return val;
    }
    let mut ru = if hu == 1.0 { 0 } else { k };
    let mut rv = if hv == 1.0 { 0 } else { l };
    while ru > 0 && rv > 0 {
        let pick_u = if val.abs() >= 1.0 { hu >= hv } else { hu <= hv };
        if pick_u {
            val /= hu;
            ru -= 1;
        } else {
            val /= hv;
            rv -= 1;
        }
    }
    div_pow_k(div_pow_k(val, hu, ru), hv, rv)
}

#[inline]
fn patch_shift_finite(
    ctrlpts: &[f64],
    first_u: usize,
    first_v: usize,
    pu1: usize,
    pv1: usize,
    nv: usize,
    dim: usize,
) -> bool {
    let base0 = (first_u * nv + first_v) * dim;
    let cp0 = &ctrlpts[base0..base0 + dim];
    for a in 0..pu1 {
        let row_base = (first_u + a) * nv + first_v;
        for b in 0..pv1 {
            let off = (row_base + b) * dim;
            let cp = &ctrlpts[off..off + dim];
            for d in 0..dim {
                if !(cp[d] - cp0[d]).is_finite() {
                    return false;
                }
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn strip_weight_divisor_if_safe(
    weights: &[f64],
    first_u: usize,
    pu1: usize,
    nv: usize,
    j_min: usize,
    j_max: usize,
    max_shifted_cp: f64,
    min_nz_shifted_cp: f64,
    max_abs_grad: f64,
    min_nz_grad: f64,
) -> Option<f64> {
    let mut w_min = f64::INFINITY;
    let mut w_max = 0.0_f64;
    for a in 0..pu1 {
        let row_base = (first_u + a) * nv;
        for &w in &weights[row_base + j_min..=row_base + j_max] {
            let av = w.abs();
            if av < w_min {
                w_min = av;
            }
            if av > w_max {
                w_max = av;
            }
        }
    }
    if !w_max.is_finite() || w_max <= 0.0 || w_min < f64::EPSILON.cbrt() * w_max {
        return None;
    }
    let force = cp_needs_weight_norm(max_shifted_cp, min_nz_shifted_cp);
    let ws = if !force && w_min >= 1e-30 && w_max <= 1e30 {
        1.0
    } else {
        let (s, extra_half, _) = pow2_ceil_scale(w_max);
        if extra_half {
            return None;
        }
        s
    };
    let w_min_s = w_min / ws;
    let w_max_s = w_max / ws;
    if w_min_s < 1e-100 || w_max_s > 1e250 {
        return None;
    }
    if max_shifted_cp > 0.0 {
        let prod = w_max_s * max_shifted_cp;
        if !prod.is_finite() || prod > 1e240 {
            return None;
        }
    }
    if min_nz_shifted_cp.is_finite() && w_min_s * min_nz_shifted_cp < 1e-280 {
        return None;
    }
    if max_abs_grad > 0.0 {
        let g_over_w = max_abs_grad / w_min_s;
        if !g_over_w.is_finite() || g_over_w > 1e240 {
            return None;
        }
        if max_shifted_cp > 0.0 {
            let g_cp = g_over_w * max_shifted_cp;
            let g_cp_ratio = g_cp * (w_max_s / w_min_s);
            if !g_cp.is_finite() || g_cp > 1e240 || !g_cp_ratio.is_finite() || g_cp_ratio > 1e240 {
                return None;
            }
        }
        if min_nz_grad.is_finite()
            && min_nz_shifted_cp.is_finite()
            && (min_nz_grad / w_max_s) * min_nz_shifted_cp < 1e-260
        {
            return None;
        }
    }
    Some(ws)
}

#[allow(clippy::too_many_arguments)]
fn accumulate_surface_point_vjp_precomputed(
    knots_u: &[f64],
    knots_v: &[f64],
    v: f64,
    ctrlpts: &[f64],
    weights: Option<&[f64]>,
    nv: usize,
    dim: usize,
    first_u: usize,
    first_v: usize,
    nu0: &[f64],
    nu1: &[f64],
    nv0: &[f64],
    nv1: &[f64],
    scale_hu: f64,
    scale_hv: f64,
    u: f64,
    force_w_norm: bool,
    grad_s: &[f64],
    s_pt_buf: &mut [f64],
    grad_ctrlpts: &mut [f64],
    grad_weights: Option<&mut [f64]>,
) -> Result<(f64, f64), NurbsError> {
    let pu1 = nu0.len();
    let pv1 = nv0.len();
    if needs_scaled_axis(first_u + pu1 - 1, u, knots_u, nu0, nu1)
        || needs_scaled_axis(first_v + pv1 - 1, v, knots_v, nv0, nv1)
        || super::wide_controls(
            (first_u..first_u + pu1).flat_map(|i| {
                let start = (i * nv + first_v) * dim;
                &ctrlpts[start..start + pv1 * dim]
            }),
            dim,
        )
        || weights.is_some_and(|w| {
            super::stationary_patch((nu0, nu1), (nv0, nv1), &w[first_u * nv + first_v..], nv)
                || super::wide_weights((first_u..first_u + pu1).flat_map(|i| {
                    let start = i * nv + first_v;
                    &w[start..start + pv1]
                }))
        })
    {
        return Ok(super::scaled_point_vjp(
            (knots_u, first_u, pu1 - 1, u),
            (knots_v, first_v, pv1 - 1, v),
            nv,
            ctrlpts,
            weights,
            grad_s,
            grad_ctrlpts,
            grad_weights,
        ));
    }
    let base0 = (first_u * nv + first_v) * dim;
    let cp0 = &ctrlpts[base0..base0 + dim];

    match weights {
        None => {
            let shift = patch_shift_finite(ctrlpts, first_u, first_v, pu1, pv1, nv, dim);
            let mut du_acc = 0.0_f64;
            let mut dv_acc = 0.0_f64;
            let mut du_m = 0.0_f64;
            let mut du_e = 0i64;
            let mut dv_m = 0.0_f64;
            let mut dv_e = 0i64;
            for (d, &gd) in grad_s.iter().enumerate() {
                let base_d = if shift { cp0[d] } else { 0.0 };
                let mut max_d = 0.0_f64;
                for (a, &n_a0) in nu0.iter().enumerate() {
                    let row = first_u + a;
                    for (b, &m_b0) in nv0.iter().enumerate() {
                        let cp_off = (row * nv + first_v + b) * dim + d;
                        if n_a0 != 0.0 && m_b0 != 0.0 {
                            grad_ctrlpts[cp_off] += (n_a0 * m_b0) * gd;
                        }
                        if gd != 0.0 {
                            let av = (ctrlpts[cp_off] - base_d).abs();
                            if av > max_d {
                                max_d = av;
                            }
                        }
                    }
                }
                if gd == 0.0 || max_d == 0.0 {
                    continue;
                }
                let cp_exp_d: i64 = if !shift || !(1e-140..=1e140).contains(&max_d) {
                    binary_exp(max_d) as i64
                } else {
                    0
                };
                let g_exp_d: i64 = if !(1e-140..=1e140).contains(&gd.abs()) {
                    binary_exp(gd.abs()) as i64
                } else {
                    0
                };
                let gd_norm = scale_pow2_i64(gd, -g_exp_d);
                let mut su_d = 0.0_f64;
                let mut sv_d = 0.0_f64;
                for a in 0..pu1 {
                    let row = first_u + a;
                    let n_a0 = nu0[a];
                    let n_a1 = nu1[a];
                    let mut rv0 = 0.0_f64;
                    let mut rv1 = 0.0_f64;
                    for b in 0..pv1 {
                        let cp_off = (row * nv + first_v + b) * dim + d;
                        let p_d = scale_pow2_i64(ctrlpts[cp_off] - base_d, -cp_exp_d);
                        if nv0[b] != 0.0 {
                            rv0 += nv0[b] * p_d;
                        }
                        if nv1[b] != 0.0 {
                            rv1 += nv1[b] * p_d;
                        }
                    }
                    if n_a1 != 0.0 {
                        su_d += n_a1 * rv0;
                    }
                    if n_a0 != 0.0 {
                        sv_d += n_a0 * rv1;
                    }
                }
                if cp_exp_d == 0 && g_exp_d == 0 {
                    du_acc += mul_div_pow_k(gd, su_d, scale_hu, 1);
                    dv_acc += mul_div_pow_k(gd, sv_d, scale_hv, 1);
                } else {
                    let exp_uv = g_exp_d + cp_exp_d;
                    add_scaled_f64(&mut du_m, &mut du_e, gd_norm * su_d, exp_uv);
                    add_scaled_f64(&mut dv_m, &mut dv_e, gd_norm * sv_d, exp_uv);
                }
            }
            if du_m != 0.0 {
                du_acc += mul_div_pow_k_pow2(du_m, 1.0, scale_hu, 1, du_e);
            }
            if dv_m != 0.0 {
                dv_acc += mul_div_pow_k_pow2(dv_m, 1.0, scale_hv, 1, dv_e);
            }
            Ok((du_acc, dv_acc))
        }
        Some(weights) => {
            let shift = patch_shift_finite(ctrlpts, first_u, first_v, pu1, pv1, nv, dim);
            let w_div =
                active_patch_weight_div_opt(nu0, nv0, weights, first_u, first_v, nv, force_w_norm)
                    .ok_or(NurbsError::ZeroRationalDenominator { u })?;
            let mut w0 = 0.0_f64;
            for (a, &n_a0) in nu0.iter().enumerate() {
                if n_a0 == 0.0 {
                    continue;
                }
                let row = first_u + a;
                let mut rw0 = 0.0_f64;
                for (b, &m_b0) in nv0.iter().enumerate() {
                    if m_b0 == 0.0 {
                        continue;
                    }
                    let w_ij = scale_w_div(weights[row * nv + first_v + b], w_div);
                    rw0 += m_b0 * w_ij;
                }
                w0 += n_a0 * rw0;
            }
            if !w0.is_finite() || w0 == 0.0 {
                return Err(NurbsError::ZeroRationalDenominator { u });
            }

            let mut max_g = 0.0_f64;
            let mut min_nz_g = f64::INFINITY;
            for &gd in grad_s {
                let ag = gd.abs();
                if ag > max_g {
                    max_g = ag;
                }
                if ag > 0.0 && ag < min_nz_g {
                    min_nz_g = ag;
                }
            }
            let mut max_cp_patch = 0.0_f64;
            let mut min_nz_cp_patch = f64::INFINITY;
            for a in 0..pu1 {
                let row = first_u + a;
                for b in 0..pv1 {
                    let base = (row * nv + first_v + b) * dim;
                    for d in 0..dim {
                        let base_d = if shift { cp0[d] } else { 0.0 };
                        let av = (ctrlpts[base + d] - base_d).abs();
                        if av > max_cp_patch {
                            max_cp_patch = av;
                        }
                        if av > 0.0 && av < min_nz_cp_patch {
                            min_nz_cp_patch = av;
                        }
                    }
                }
            }
            let needs_scaled_path = !shift
                || w_div.exp2 != 0
                || max_g > 1e140
                || (min_nz_g.is_finite() && min_nz_g < 1e-140)
                || max_cp_patch > 1e140
                || (min_nz_cp_patch.is_finite() && min_nz_cp_patch < 1e-140);

            if !needs_scaled_path {
                for (d, s_d) in s_pt_buf.iter_mut().enumerate() {
                    let base_d = cp0[d];
                    let mut a0_d = 0.0_f64;
                    for (a, &n_a0) in nu0.iter().enumerate() {
                        if n_a0 == 0.0 {
                            continue;
                        }
                        let row = first_u + a;
                        let mut ra0 = 0.0_f64;
                        for (b, &m_b0) in nv0.iter().enumerate() {
                            if m_b0 == 0.0 {
                                continue;
                            }
                            let cidx = row * nv + first_v + b;
                            let wp = scale_w_div(weights[cidx], w_div)
                                * (ctrlpts[cidx * dim + d] - base_d);
                            ra0 += m_b0 * wp;
                        }
                        a0_d += n_a0 * ra0;
                    }
                    *s_d = a0_d / w0;
                }

                let mut du_acc = 0.0_f64;
                let mut dv_acc = 0.0_f64;
                let mut gw_opt = grad_weights;

                for a in 0..pu1 {
                    let row = first_u + a;
                    let n_a0 = nu0[a];
                    let n_a1 = nu1[a];
                    if n_a0 == 0.0 && n_a1 == 0.0 {
                        continue;
                    }
                    for b in 0..pv1 {
                        let m_b0 = nv0[b];
                        let m_b1 = nv1[b];
                        let n00 = n_a0 * m_b0;
                        let n10 = n_a1 * m_b0;
                        let n01 = n_a0 * m_b1;
                        if n00 == 0.0 && n10 == 0.0 && n01 == 0.0 {
                            continue;
                        }
                        let cidx = row * nv + first_v + b;
                        let base = cidx * dim;
                        let w_raw = weights[cidx];
                        if n00 != 0.0 {
                            let r_ab = safe_rat_weighted_term_div(n00, w_raw, w_div, w0);
                            for (d, &gd) in grad_s.iter().enumerate() {
                                grad_ctrlpts[base + d] += r_ab * gd;
                            }
                        }
                        let mut g_dot_diff = 0.0_f64;
                        for (d, &gd) in grad_s.iter().enumerate() {
                            if gd == 0.0 {
                                continue;
                            }
                            g_dot_diff += gd * ((ctrlpts[base + d] - cp0[d]) - s_pt_buf[d]);
                        }
                        if g_dot_diff != 0.0 {
                            if n10 != 0.0 {
                                let prod = n10 * g_dot_diff;
                                if prod.is_normal() {
                                    let term = safe_rat_weighted_term_div(prod, w_raw, w_div, w0);
                                    if term.is_finite() {
                                        du_acc += div_pow_k(term, scale_hu, 1);
                                    } else {
                                        let rn = safe_rat_weighted_term_div(n10, w_raw, w_div, w0);
                                        du_acc += mul_div_pow_k(rn, g_dot_diff, scale_hu, 1);
                                    }
                                } else {
                                    let rn = safe_rat_weighted_term_div(n10, w_raw, w_div, w0);
                                    du_acc += mul_div_pow_k(rn, g_dot_diff, scale_hu, 1);
                                }
                            }
                            if n01 != 0.0 {
                                let prod = n01 * g_dot_diff;
                                if prod.is_normal() {
                                    let term = safe_rat_weighted_term_div(prod, w_raw, w_div, w0);
                                    if term.is_finite() {
                                        dv_acc += div_pow_k(term, scale_hv, 1);
                                    } else {
                                        let rn = safe_rat_weighted_term_div(n01, w_raw, w_div, w0);
                                        dv_acc += mul_div_pow_k(rn, g_dot_diff, scale_hv, 1);
                                    }
                                } else {
                                    let rn = safe_rat_weighted_term_div(n01, w_raw, w_div, w0);
                                    dv_acc += mul_div_pow_k(rn, g_dot_diff, scale_hv, 1);
                                }
                            }
                            if n00 != 0.0 {
                                if let Some(gw) = gw_opt.as_deref_mut() {
                                    gw[cidx] += scale_w_div((n00 * g_dot_diff) / w0, w_div);
                                }
                            }
                        }
                    }
                }
                return Ok((du_acc, dv_acc));
            }

            for (a, &n_a0) in nu0.iter().enumerate() {
                if n_a0 == 0.0 {
                    continue;
                }
                let row = first_u + a;
                for (b, &m_b0) in nv0.iter().enumerate() {
                    if m_b0 == 0.0 {
                        continue;
                    }
                    let cidx = row * nv + first_v + b;
                    let base = cidx * dim;
                    let r_ab = safe_rat_weighted_term_div(n_a0 * m_b0, weights[cidx], w_div, w0);
                    for (d, &gd) in grad_s.iter().enumerate() {
                        grad_ctrlpts[base + d] += r_ab * gd;
                    }
                }
            }

            let mut cp_exp_stack = [i64::MIN; 16];
            let mut cp_exp_vec;
            let cp_exps: &mut [i64] = if dim <= 16 {
                &mut cp_exp_stack[..dim]
            } else {
                cp_exp_vec = vec![i64::MIN; dim];
                &mut cp_exp_vec
            };
            for (d, (&gd, exp_slot)) in grad_s.iter().zip(cp_exps.iter_mut()).enumerate() {
                if gd == 0.0 {
                    s_pt_buf[d] = 0.0;
                    continue;
                }
                let base_d = if shift { cp0[d] } else { 0.0 };
                let mut max_d = 0.0_f64;
                for a in 0..pu1 {
                    let row = first_u + a;
                    for b in 0..pv1 {
                        let av = (ctrlpts[(row * nv + first_v + b) * dim + d] - base_d).abs();
                        if av > max_d {
                            max_d = av;
                        }
                    }
                }
                if max_d == 0.0 {
                    s_pt_buf[d] = 0.0;
                    continue;
                }
                let cp_exp_d = binary_exp(max_d) as i64;
                *exp_slot = cp_exp_d;
                let mut a0_norm = 0.0_f64;
                for (a, &n_a0) in nu0.iter().enumerate() {
                    if n_a0 == 0.0 {
                        continue;
                    }
                    let row = first_u + a;
                    let mut ra0 = 0.0_f64;
                    for (b, &m_b0) in nv0.iter().enumerate() {
                        if m_b0 == 0.0 {
                            continue;
                        }
                        let cidx = row * nv + first_v + b;
                        let p_norm = scale_pow2_i64(ctrlpts[cidx * dim + d] - base_d, -cp_exp_d);
                        ra0 += m_b0 * (scale_w_div(weights[cidx], w_div) * p_norm);
                    }
                    a0_norm += n_a0 * ra0;
                }
                s_pt_buf[d] = a0_norm / w0;
            }

            let w0_e = binary_exp(w0.abs()) as i64;
            let w0_m = scale_pow2_i64(w0, -w0_e);
            let mut du_m = 0.0_f64;
            let mut du_e = 0i64;
            let mut dv_m = 0.0_f64;
            let mut dv_e = 0i64;
            let mut gw_opt = grad_weights;
            for a in 0..pu1 {
                let row = first_u + a;
                let n_a0 = nu0[a];
                let n_a1 = nu1[a];
                if n_a0 == 0.0 && n_a1 == 0.0 {
                    continue;
                }
                for b in 0..pv1 {
                    let m_b0 = nv0[b];
                    let m_b1 = nv1[b];
                    let has_00 = n_a0 != 0.0 && m_b0 != 0.0;
                    let has_10 = n_a1 != 0.0 && m_b0 != 0.0;
                    let has_01 = n_a0 != 0.0 && m_b1 != 0.0;
                    if !has_00 && !has_10 && !has_01 {
                        continue;
                    }
                    let cidx = row * nv + first_v + b;
                    let base = cidx * dim;
                    let mut dot_m = 0.0_f64;
                    let mut dot_e = 0i64;
                    for (d, (&gd, &cp_exp_d)) in grad_s.iter().zip(cp_exps.iter()).enumerate() {
                        if cp_exp_d == i64::MIN {
                            continue;
                        }
                        let base_d = if shift { cp0[d] } else { 0.0 };
                        let p_norm = scale_pow2_i64(ctrlpts[base + d] - base_d, -cp_exp_d);
                        let diff_norm = p_norm - s_pt_buf[d];
                        if diff_norm == 0.0 {
                            continue;
                        }
                        let g_exp_d = binary_exp(gd.abs()) as i64;
                        let gd_norm = scale_pow2_i64(gd, -g_exp_d);
                        add_scaled_f64(
                            &mut dot_m,
                            &mut dot_e,
                            gd_norm * diff_norm,
                            g_exp_d + cp_exp_d,
                        );
                    }
                    if dot_m == 0.0 {
                        continue;
                    }
                    let w_raw = weights[cidx];
                    if has_10 || has_01 {
                        let we = binary_exp(w_raw.abs()) as i64;
                        let wm = scale_pow2_i64(w_raw, -we);
                        let base_e = (we - w0_e - (w_div.exp2 as i64)) + dot_e;
                        if has_10 {
                            let e_a1 = binary_exp(n_a1.abs()) as i64;
                            let e_b0 = binary_exp(m_b0.abs()) as i64;
                            let m10 = scale_pow2_i64(n_a1, -e_a1) * scale_pow2_i64(m_b0, -e_b0);
                            add_scaled_f64(
                                &mut du_m,
                                &mut du_e,
                                ((m10 * wm) / w0_m) * dot_m,
                                base_e + e_a1 + e_b0,
                            );
                        }
                        if has_01 {
                            let e_a0 = binary_exp(n_a0.abs()) as i64;
                            let e_b1 = binary_exp(m_b1.abs()) as i64;
                            let m01 = scale_pow2_i64(n_a0, -e_a0) * scale_pow2_i64(m_b1, -e_b1);
                            add_scaled_f64(
                                &mut dv_m,
                                &mut dv_e,
                                ((m01 * wm) / w0_m) * dot_m,
                                base_e + e_a0 + e_b1,
                            );
                        }
                    }
                    if has_00 {
                        if let Some(gw) = gw_opt.as_deref_mut() {
                            let e_a0 = binary_exp(n_a0.abs()) as i64;
                            let e_b0 = binary_exp(m_b0.abs()) as i64;
                            let m00 = scale_pow2_i64(n_a0, -e_a0) * scale_pow2_i64(m_b0, -e_b0);
                            gw[cidx] += scale_pow2_i64(
                                (m00 * dot_m) / w0_m,
                                dot_e + e_a0 + e_b0 - w0_e - (w_div.exp2 as i64),
                            );
                        }
                    }
                }
            }

            Ok((
                mul_div_pow_k_pow2(du_m, 1.0, scale_hu, 1, du_e),
                mul_div_pow_k_pow2(dv_m, 1.0, scale_hv, 1, dv_e),
            ))
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_surface_point_vjp(
    surface: &NurbsSurface,
    u: f64,
    v: f64,
    grad_s: &[f64],
    force_w_norm: bool,
    scratch_u: &mut DersBasisScratch,
    scratch_v: &mut DersBasisScratch,
    nders_u: &mut [f64],
    nders_v: &mut [f64],
    hint_u: &mut usize,
    hint_v: &mut usize,
    grad_ctrlpts: &mut [f64],
    grad_weights: Option<&mut [f64]>,
) -> Result<(f64, f64), NurbsError> {
    let pu = surface.degree_u();
    let pv = surface.degree_v();
    let pu1 = pu + 1;
    let pv1 = pv + 1;
    let nu = surface.num_ctrlpts_u();
    let nv = surface.num_ctrlpts_v();
    let dim = surface.dim();
    let knots_u = surface.knots_u();
    let knots_v = surface.knots_v();

    let span_u = find_span_from_hint(nu - 1, pu, u, knots_u, *hint_u);
    let span_v = find_span_from_hint(nv - 1, pv, v, knots_v, *hint_v);
    *hint_u = span_u;
    *hint_v = span_v;
    let scale_hu =
        ders_basis_funs_rescaled_with_scratch(span_u, u, pu, 1, knots_u, nders_u, scratch_u);
    let scale_hv =
        ders_basis_funs_rescaled_with_scratch(span_v, v, pv, 1, knots_v, nders_v, scratch_v);

    let first_u = span_u - pu;
    let first_v = span_v - pv;
    let nu0 = &nders_u[0..pu1];
    let nu1 = &nders_u[pu1..2 * pu1];
    let nv0 = &nders_v[0..pv1];
    let nv1 = &nders_v[pv1..2 * pv1];
    let mut s_pt = vec![0.0_f64; dim];
    accumulate_surface_point_vjp_precomputed(
        knots_u,
        knots_v,
        v,
        surface.ctrlpts(),
        surface.weights(),
        nv,
        dim,
        first_u,
        first_v,
        nu0,
        nu1,
        nv0,
        nv1,
        scale_hu,
        scale_hv,
        u,
        force_w_norm,
        grad_s,
        &mut s_pt,
        grad_ctrlpts,
        grad_weights,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_surface_ders1_ctrl_vjp(
    surface: &NurbsSurface,
    u: f64,
    v: f64,
    side_u: Side,
    side_v: Side,
    grad_s: &[f64],
    grad_su: &[f64],
    grad_sv: &[f64],
    scratch_u: &mut DersBasisScratch,
    scratch_v: &mut DersBasisScratch,
    nders_u: &mut [f64],
    nders_v: &mut [f64],
    hint_u: &mut usize,
    hint_v: &mut usize,
    grad_ctrlpts: &mut [f64],
    mut grad_weights: Option<&mut [f64]>,
) -> Result<(), NurbsError> {
    let pu = surface.degree_u();
    let pv = surface.degree_v();
    let pu1 = pu + 1;
    let pv1 = pv + 1;
    let nu = surface.num_ctrlpts_u();
    let nv = surface.num_ctrlpts_v();
    let dim = surface.dim();
    let knots_u = surface.knots_u();
    let knots_v = surface.knots_v();
    let ctrlpts = surface.ctrlpts();

    let span_u = match side_u {
        Side::Right => find_span_from_hint(nu - 1, pu, u, knots_u, *hint_u),
        Side::Left => find_span_side(nu - 1, pu, u, knots_u, Side::Left)?,
    };
    let span_v = match side_v {
        Side::Right => find_span_from_hint(nv - 1, pv, v, knots_v, *hint_v),
        Side::Left => find_span_side(nv - 1, pv, v, knots_v, Side::Left).map_err(NurbsError::on_v_axis)?,
    };
    *hint_u = span_u;
    *hint_v = span_v;
    let scale_hu =
        ders_basis_funs_rescaled_with_scratch(span_u, u, pu, 1, knots_u, nders_u, scratch_u);
    let scale_hv =
        ders_basis_funs_rescaled_with_scratch(span_v, v, pv, 1, knots_v, nders_v, scratch_v);

    let first_u = span_u - pu;
    let first_v = span_v - pv;
    let nu0 = &nders_u[0..pu1];
    let nu1 = &nders_u[pu1..2 * pu1];
    let nv0 = &nders_v[0..pv1];
    let nv1 = &nders_v[pv1..2 * pv1];
    let has_gsu = grad_su.iter().any(|&val| val != 0.0);
    let has_gsv = grad_sv.iter().any(|&val| val != 0.0);
    let shift = (scale_hu != 1.0 || scale_hv != 1.0)
        && patch_shift_finite(ctrlpts, first_u, first_v, pu1, pv1, nv, dim);
    let base0 = (first_u * nv + first_v) * dim;
    let cp0 = &ctrlpts[base0..base0 + dim];

    match surface.weights() {
        None => {
            for a in 0..pu1 {
                let row = first_u + a;
                let n0_a = nu0[a];
                let n1_a = nu1[a];
                for b in 0..pv1 {
                    let cidx = row * nv + first_v + b;
                    let base = cidx * dim;
                    let b00 = n0_a * nv0[b];
                    let b10 = n1_a * nv0[b];
                    let b01 = n0_a * nv1[b];
                    for d in 0..dim {
                        let mut contrib = 0.0_f64;
                        if b00 != 0.0 && grad_s[d] != 0.0 {
                            contrib += b00 * grad_s[d];
                        }
                        if b10 != 0.0 && grad_su[d] != 0.0 {
                            contrib += b10 * div_pow_k(grad_su[d], scale_hu, 1);
                        }
                        if b01 != 0.0 && grad_sv[d] != 0.0 {
                            contrib += b01 * div_pow_k(grad_sv[d], scale_hv, 1);
                        }
                        grad_ctrlpts[base + d] += contrib;
                    }
                }
            }
            Ok(())
        }
        Some(weights) => {
            let w_div = active_patch_weight_divisor(nu0, nv0, weights, first_u, first_v, nv)
                .ok_or(NurbsError::ZeroRationalDenominator { u })?;
            let mut w0 = 0.0_f64;
            let mut wu = 0.0_f64;
            let mut wv = 0.0_f64;
            for a in 0..pu1 {
                let row = first_u + a;
                let mut rw0 = 0.0_f64;
                let mut rw1 = 0.0_f64;
                for b in 0..pv1 {
                    let w_ij = scale_w(weights[row * nv + first_v + b], w_div);
                    if nv0[b] != 0.0 {
                        rw0 += nv0[b] * w_ij;
                    }
                    if has_gsv && nv1[b] != 0.0 {
                        rw1 += nv1[b] * w_ij;
                    }
                }
                if nu0[a] != 0.0 {
                    w0 += nu0[a] * rw0;
                    if has_gsv {
                        wv += nu0[a] * rw1;
                    }
                }
                if has_gsu && nu1[a] != 0.0 {
                    wu += nu1[a] * rw0;
                }
            }
            if !w0.is_finite() || w0 == 0.0 {
                return Err(NurbsError::ZeroRationalDenominator { u });
            }
            let inv_w0 = 1.0 / w0;
            let use_inv = inv_w0.is_finite();
            let wu_inv = if has_gsu {
                if use_inv { wu * inv_w0 } else { wu / w0 }
            } else {
                0.0
            };
            let wv_inv = if has_gsv {
                if use_inv { wv * inv_w0 } else { wv / w0 }
            } else {
                0.0
            };

            let mut bar_a = vec![0.0_f64; dim];
            let mut bar_au = vec![0.0_f64; dim];
            let mut bar_av = vec![0.0_f64; dim];
            let mut bar_w = 0.0_f64;
            let mut bar_wu = 0.0_f64;
            let mut bar_wv = 0.0_f64;

            for d in 0..dim {
                let base_d = if shift { cp0[d] } else { 0.0 };
                let mut a0_d = 0.0_f64;
                let mut au_d = 0.0_f64;
                let mut av_d = 0.0_f64;
                for a in 0..pu1 {
                    let row = first_u + a;
                    let mut ra0 = 0.0_f64;
                    let mut ra1 = 0.0_f64;
                    for b in 0..pv1 {
                        let cidx = row * nv + first_v + b;
                        let wp = scale_w(weights[cidx], w_div) * (ctrlpts[cidx * dim + d] - base_d);
                        if nv0[b] != 0.0 {
                            ra0 += nv0[b] * wp;
                        }
                        if has_gsv && nv1[b] != 0.0 {
                            ra1 += nv1[b] * wp;
                        }
                    }
                    if nu0[a] != 0.0 {
                        a0_d += nu0[a] * ra0;
                        if has_gsv {
                            av_d += nu0[a] * ra1;
                        }
                    }
                    if has_gsu && nu1[a] != 0.0 {
                        au_d += nu1[a] * ra0;
                    }
                }
                let s_d = if use_inv { a0_d * inv_w0 } else { a0_d / w0 };
                let gs = grad_s[d];
                let gsu = if grad_su[d] != 0.0 {
                    div_pow_k(grad_su[d], scale_hu, 1)
                } else {
                    0.0
                };
                let gsv = if grad_sv[d] != 0.0 {
                    div_pow_k(grad_sv[d], scale_hv, 1)
                } else {
                    0.0
                };
                let mut gs_eff = gs;
                if gsu != 0.0 {
                    gs_eff -= wu_inv * gsu;
                }
                if gsv != 0.0 {
                    gs_eff -= wv_inv * gsv;
                }

                bar_au[d] = if gsu != 0.0 {
                    if use_inv { gsu * inv_w0 } else { gsu / w0 }
                } else {
                    0.0
                };
                bar_av[d] = if gsv != 0.0 {
                    if use_inv { gsv * inv_w0 } else { gsv / w0 }
                } else {
                    0.0
                };
                bar_a[d] = if gs_eff != 0.0 {
                    if use_inv { gs_eff * inv_w0 } else { gs_eff / w0 }
                } else {
                    0.0
                };

                let mut w_term = if gs_eff != 0.0 { gs_eff * s_d } else { 0.0 };
                if gsu != 0.0 {
                    let su_d = if use_inv {
                        (au_d - wu * s_d) * inv_w0
                    } else {
                        (au_d - wu * s_d) / w0
                    };
                    bar_wu -= if use_inv {
                        (gsu * s_d) * inv_w0
                    } else {
                        (gsu * s_d) / w0
                    };
                    w_term += gsu * su_d;
                }
                if gsv != 0.0 {
                    let sv_d = if use_inv {
                        (av_d - wv * s_d) * inv_w0
                    } else {
                        (av_d - wv * s_d) / w0
                    };
                    bar_wv -= if use_inv {
                        (gsv * s_d) * inv_w0
                    } else {
                        (gsv * s_d) / w0
                    };
                    w_term += gsv * sv_d;
                }
                if w_term != 0.0 {
                    bar_w -= if use_inv { w_term * inv_w0 } else { w_term / w0 };
                }
            }

            for a in 0..pu1 {
                let row = first_u + a;
                let n0_a = nu0[a];
                let n1_a = nu1[a];
                for b in 0..pv1 {
                    let cidx = row * nv + first_v + b;
                    let base = cidx * dim;
                    let w_ij = scale_w(weights[cidx], w_div);
                    let b00 = n0_a * nv0[b];
                    let b10 = n1_a * nv0[b];
                    let b01 = n0_a * nv1[b];
                    let mut dot0 = 0.0_f64;
                    let mut dotu = 0.0_f64;
                    let mut dotv = 0.0_f64;
                    for d in 0..dim {
                        let base_d = if shift { cp0[d] } else { 0.0 };
                        let pd = ctrlpts[base + d] - base_d;
                        let ba = bar_a[d];
                        let bau = bar_au[d];
                        let bav = bar_av[d];
                        let mut gc = 0.0_f64;
                        if b00 != 0.0 && ba != 0.0 {
                            gc += b00 * ba;
                        }
                        if b10 != 0.0 && bau != 0.0 {
                            gc += b10 * bau;
                        }
                        if b01 != 0.0 && bav != 0.0 {
                            gc += b01 * bav;
                        }
                        if gc != 0.0 {
                            grad_ctrlpts[base + d] += w_ij * gc;
                        }
                        if ba != 0.0 {
                            dot0 += ba * pd;
                        }
                        if bau != 0.0 {
                            dotu += bau * pd;
                        }
                        if bav != 0.0 {
                            dotv += bav * pd;
                        }
                    }
                    if let Some(gw) = grad_weights.as_deref_mut() {
                        let mut contrib = 0.0_f64;
                        if b00 != 0.0 {
                            contrib += b00 * (dot0 + bar_w);
                        }
                        if has_gsu && b10 != 0.0 {
                            contrib += b10 * (dotu + bar_wu);
                        }
                        if has_gsv && b01 != 0.0 {
                            contrib += b01 * (dotv + bar_wv);
                        }
                        gw[cidx] += scale_w(contrib, w_div);
                    }
                }
            }
            Ok(())
        }
    }
}

pub fn surface_eval_vjp(
    surface: &NurbsSurface,
    us: &[f64],
    vs: &[f64],
    grad_out: &[f64],
) -> Result<SurfaceEvalVjp, NurbsError> {
    if us.len() != vs.len() {
        return Err(NurbsError::OutputBufferMismatch {
            expected: us.len(),
            actual: vs.len(),
        });
    }
    let m = us.len();
    let dim = surface.dim();
    let n_ctrl = surface.num_ctrlpts_u() * surface.num_ctrlpts_v();
    let expected = checked_product_2(m, dim, "surface_eval_vjp output size overflows usize")?;
    if grad_out.len() != expected {
        return Err(NurbsError::OutputBufferMismatch {
            expected,
            actual: grad_out.len(),
        });
    }
    validate_surface_domain_params(surface, us, vs)?;
    validate_finite_slice(grad_out, "grad_out")?;

    let is_rat = surface.is_rational();
    if m == 0 {
        return Ok(SurfaceEvalVjp {
            grad_u: Vec::new(),
            grad_v: Vec::new(),
            grad_ctrlpts: vec![0.0; n_ctrl * dim],
            grad_weights: is_rat.then(|| vec![0.0; n_ctrl]),
        });
    }

    let pu = surface.degree_u();
    let pv = surface.degree_v();
    let work = surface_vjp_work_per_item(surface);
    let (max_cp, min_nz_cp) = cp_scale_bounds(surface.ctrlpts());
    let force_w_norm = cp_needs_weight_norm(max_cp, min_nz_cp);

    let partials = try_map_range_chunks(m, work, |start, end| {
        let count = end - start;
        let mut grad_u = vec![0.0_f64; count];
        let mut grad_v = vec![0.0_f64; count];
        let mut grad_p = vec![0.0_f64; n_ctrl * dim];
        let mut grad_w = is_rat.then(|| vec![0.0_f64; n_ctrl]);
        let mut scratch_u = DersBasisScratch::new(pu);
        let mut scratch_v = DersBasisScratch::new(pv);
        let mut nders_u = vec![0.0_f64; 2 * (pu + 1)];
        let mut nders_v = vec![0.0_f64; 2 * (pv + 1)];
        let mut hint_u = pu;
        let mut hint_v = pv;

        for local in 0..count {
            let idx = start + local;
            let gs = &grad_out[idx * dim..(idx + 1) * dim];
            let (du, dv) = accumulate_surface_point_vjp(
                surface,
                us[idx],
                vs[idx],
                gs,
                force_w_norm,
                &mut scratch_u,
                &mut scratch_v,
                &mut nders_u,
                &mut nders_v,
                &mut hint_u,
                &mut hint_v,
                &mut grad_p,
                grad_w.as_deref_mut(),
            )?;
            grad_u[local] = du;
            grad_v[local] = dv;
        }
        Ok((grad_u, grad_v, grad_p, grad_w))
    })?;

    let mut grad_u = Vec::with_capacity(m);
    let mut grad_v = Vec::with_capacity(m);
    let mut grad_ctrlpts = vec![0.0_f64; n_ctrl * dim];
    let mut grad_weights = is_rat.then(|| vec![0.0_f64; n_ctrl]);

    for (gu, gv, gp, gw) in partials {
        grad_u.extend_from_slice(&gu);
        grad_v.extend_from_slice(&gv);
        for (dst, src) in grad_ctrlpts.iter_mut().zip(gp.iter()) {
            *dst += *src;
        }
        if let (Some(dst_w), Some(src_w)) = (grad_weights.as_mut(), gw) {
            for (dst, src) in dst_w.iter_mut().zip(src_w.iter()) {
                *dst += *src;
            }
        }
    }

    validate_finite_slice(&grad_u, "grad_u")?;
    validate_finite_slice(&grad_v, "grad_v")?;
    validate_finite_slice(&grad_ctrlpts, "grad_ctrlpts")?;
    if let Some(ref gw) = grad_weights {
        validate_finite_slice(gw, "grad_weights")?;
    }

    Ok(SurfaceEvalVjp {
        grad_u,
        grad_v,
        grad_ctrlpts,
        grad_weights,
    })
}

pub fn surface_eval_jvp(
    surface: &NurbsSurface,
    us: &[f64],
    vs: &[f64],
    tan_u: Option<&[f64]>,
    tan_v: Option<&[f64]>,
    tan_ctrlpts: Option<&[f64]>,
    tan_weights: Option<&[f64]>,
) -> Result<Vec<f64>, NurbsError> {
    if us.len() != vs.len() {
        return Err(NurbsError::OutputBufferMismatch {
            expected: us.len(),
            actual: vs.len(),
        });
    }
    let m = us.len();
    let dim = surface.dim();
    let n_ctrl = surface.num_ctrlpts_u() * surface.num_ctrlpts_v();
    let out_len = checked_product_2(m, dim, "surface_eval_jvp output size overflows usize")?;
    validate_surface_domain_params(surface, us, vs)?;
    if let Some(tu) = tan_u {
        if tu.len() != m {
            return Err(NurbsError::OutputBufferMismatch {
                expected: m,
                actual: tu.len(),
            });
        }
        validate_finite_slice(tu, "tan_u")?;
    }
    if let Some(tv) = tan_v {
        if tv.len() != m {
            return Err(NurbsError::OutputBufferMismatch {
                expected: m,
                actual: tv.len(),
            });
        }
        validate_finite_slice(tv, "tan_v")?;
    }
    validate_tangent_inputs(
        n_ctrl * dim,
        surface.is_rational().then_some(n_ctrl),
        tan_ctrlpts,
        tan_weights,
    )?;

    if m == 0 {
        return Ok(Vec::new());
    }

    let pu = surface.degree_u();
    let pv = surface.degree_v();
    let pu1 = pu + 1;
    let pv1 = pv + 1;
    let nu = surface.num_ctrlpts_u();
    let nv = surface.num_ctrlpts_v();
    let knots_u = surface.knots_u();
    let knots_v = surface.knots_v();
    let ctrlpts = surface.ctrlpts();
    let weights = surface.weights();
    let work = surface_vjp_work_per_item(surface);

    let chunks = try_map_range_chunks(m, work, |start, end| {
        let count = end - start;
        let mut out = vec![0.0_f64; count * dim];
        let mut scratch_u = DersBasisScratch::new(pu);
        let mut scratch_v = DersBasisScratch::new(pv);
        let mut nders_u = vec![0.0_f64; 2 * pu1];
        let mut nders_v = vec![0.0_f64; 2 * pv1];
        let mut hint_u = pu;
        let mut hint_v = pv;

        for local in 0..count {
            let idx = start + local;
            let u = us[idx];
            let v = vs[idx];
            let du = tan_u.map_or(0.0, |t| t[idx]);
            let dv = tan_v.map_or(0.0, |t| t[idx]);
            let span_u = find_span_from_hint(nu - 1, pu, u, knots_u, hint_u);
            let span_v = find_span_from_hint(nv - 1, pv, v, knots_v, hint_v);
            hint_u = span_u;
            hint_v = span_v;
            let scale_hu = ders_basis_funs_rescaled_with_scratch(
                span_u,
                u,
                pu,
                1,
                knots_u,
                &mut nders_u,
                &mut scratch_u,
            );
            let scale_hv = ders_basis_funs_rescaled_with_scratch(
                span_v,
                v,
                pv,
                1,
                knots_v,
                &mut nders_v,
                &mut scratch_v,
            );

            let first_u = span_u - pu;
            let first_v = span_v - pv;
            let nu0 = &nders_u[0..pu1];
            let nu1 = &nders_u[pu1..2 * pu1];
            let nv0 = &nders_v[0..pv1];
            let nv1 = &nders_v[pv1..2 * pv1];
            let shift = (scale_hu != 1.0 || scale_hv != 1.0)
                && patch_shift_finite(ctrlpts, first_u, first_v, pu1, pv1, nv, dim);
            let base0 = (first_u * nv + first_v) * dim;
            let cp0 = &ctrlpts[base0..base0 + dim];
            let slot = &mut out[local * dim..(local + 1) * dim];

            match weights {
                None => {
                    for (d, dst) in slot.iter_mut().enumerate() {
                        let base_d = if shift { cp0[d] } else { 0.0 };
                        let mut su_d = 0.0_f64;
                        let mut sv_d = 0.0_f64;
                        let mut dp_d = 0.0_f64;
                        for a in 0..pu1 {
                            let row = first_u + a;
                            let mut rv0 = 0.0_f64;
                            let mut rv1 = 0.0_f64;
                            let mut rdp = 0.0_f64;
                            for b in 0..pv1 {
                                let cp_off = (row * nv + first_v + b) * dim + d;
                                let p_d = ctrlpts[cp_off] - base_d;
                                if nv0[b] != 0.0 {
                                    if du != 0.0 {
                                        rv0 += nv0[b] * p_d;
                                    }
                                    if let Some(tp) = tan_ctrlpts {
                                        rdp += nv0[b] * tp[cp_off];
                                    }
                                }
                                if dv != 0.0 && nv1[b] != 0.0 {
                                    rv1 += nv1[b] * p_d;
                                }
                            }
                            if du != 0.0 && nu1[a] != 0.0 {
                                su_d += nu1[a] * rv0;
                            }
                            if nu0[a] != 0.0 {
                                if dv != 0.0 {
                                    sv_d += nu0[a] * rv1;
                                }
                                dp_d += nu0[a] * rdp;
                            }
                        }
                        *dst = div_pow_k(su_d * du, scale_hu, 1)
                            + div_pow_k(sv_d * dv, scale_hv, 1)
                            + dp_d;
                    }
                }
                Some(ws) => {
                    let w_div = active_patch_weight_divisor(nu0, nv0, ws, first_u, first_v, nv)
                        .ok_or(NurbsError::ZeroRationalDenominator { u })?;
                    let mut w0 = 0.0_f64;
                    let mut dw0 = 0.0_f64;
                    for (a, &n_a0) in nu0.iter().enumerate() {
                        if n_a0 == 0.0 {
                            continue;
                        }
                        let row = first_u + a;
                        let mut rw0 = 0.0_f64;
                        let mut rdw = 0.0_f64;
                        for (b, &m_b0) in nv0.iter().enumerate() {
                            if m_b0 == 0.0 {
                                continue;
                            }
                            let cidx = row * nv + first_v + b;
                            let w_ij = scale_w(ws[cidx], w_div);
                            rw0 += m_b0 * w_ij;
                            if let Some(tw) = tan_weights {
                                rdw += m_b0 * scale_w(tw[cidx], w_div);
                            }
                        }
                        w0 += n_a0 * rw0;
                        dw0 += n_a0 * rdw;
                    }
                    if !w0.is_finite() || w0 == 0.0 {
                        return Err(NurbsError::ZeroRationalDenominator { u });
                    }
                    let inv_w0 = 1.0 / w0;
                    let use_inv = inv_w0.is_finite();
                    for (d, dst) in slot.iter_mut().enumerate() {
                        let base_d = if shift { cp0[d] } else { 0.0 };
                        let mut a0_d = 0.0_f64;
                        let mut da_d = 0.0_f64;
                        for (a, &n_a0) in nu0.iter().enumerate() {
                            if n_a0 == 0.0 {
                                continue;
                            }
                            let row = first_u + a;
                            let mut ra0 = 0.0_f64;
                            let mut rda = 0.0_f64;
                            for (b, &m_b0) in nv0.iter().enumerate() {
                                if m_b0 == 0.0 {
                                    continue;
                                }
                                let cidx = row * nv + first_v + b;
                                let cp_off = cidx * dim + d;
                                let w_ij = scale_w(ws[cidx], w_div);
                                let p_d = ctrlpts[cp_off] - base_d;
                                ra0 += m_b0 * (w_ij * p_d);
                                if let Some(tp) = tan_ctrlpts {
                                    rda += (m_b0 * w_ij) * tp[cp_off];
                                }
                                if let Some(tw) = tan_weights {
                                    rda += (m_b0 * scale_w(tw[cidx], w_div)) * p_d;
                                }
                            }
                            a0_d += n_a0 * ra0;
                            da_d += n_a0 * rda;
                        }
                        let s_d = if use_inv { a0_d * inv_w0 } else { a0_d / w0 };
                        let mut su_term = 0.0_f64;
                        let mut sv_term = 0.0_f64;
                        if du != 0.0 || dv != 0.0 {
                            for a in 0..pu1 {
                                let row = first_u + a;
                                let n_a0 = nu0[a];
                                let n_a1 = nu1[a];
                                for b in 0..pv1 {
                                    let n10 = n_a1 * nv0[b];
                                    let n01 = n_a0 * nv1[b];
                                    if (du == 0.0 || n10 == 0.0) && (dv == 0.0 || n01 == 0.0) {
                                        continue;
                                    }
                                    let cidx = row * nv + first_v + b;
                                    let diff_d = (ctrlpts[cidx * dim + d] - base_d) - s_d;
                                    if diff_d == 0.0 {
                                        continue;
                                    }
                                    let w_raw = ws[cidx];
                                    if du != 0.0 && n10 != 0.0 {
                                        su_term += safe_rat_weighted_term(
                                            (n10 * du) * diff_d,
                                            w_raw,
                                            w_div,
                                            w0,
                                        );
                                    }
                                    if dv != 0.0 && n01 != 0.0 {
                                        sv_term += safe_rat_weighted_term(
                                            (n01 * dv) * diff_d,
                                            w_raw,
                                            w_div,
                                            w0,
                                        );
                                    }
                                }
                            }
                        }
                        let ds_pw = if use_inv {
                            (da_d - dw0 * s_d) * inv_w0
                        } else {
                            (da_d - dw0 * s_d) / w0
                        };
                        *dst = div_pow_k(su_term, scale_hu, 1)
                            + div_pow_k(sv_term, scale_hv, 1)
                            + ds_pw;
                    }
                }
            }
        }
        Ok(out)
    })?;

    let mut out = Vec::with_capacity(out_len);
    for chunk in chunks {
        out.extend_from_slice(&chunk);
    }
    validate_finite_slice(&out, "jvp_out")?;
    Ok(out)
}

pub fn surface_eval_grid_vjp(
    surface: &NurbsSurface,
    us: &[f64],
    vs: &[f64],
    grad_out: &[f64],
) -> Result<SurfaceEvalVjp, NurbsError> {
    let mu = us.len();
    let mv = vs.len();
    let dim = surface.dim();
    let nu = surface.num_ctrlpts_u();
    let nv = surface.num_ctrlpts_v();
    let n_ctrl = nu * nv;
    let expected =
        checked_product_3(mu, mv, dim, "surface_eval_grid_vjp output size overflows usize")?;
    if grad_out.len() != expected {
        return Err(NurbsError::OutputBufferMismatch {
            expected,
            actual: grad_out.len(),
        });
    }
    validate_surface_domain_params(surface, us, vs)?;
    validate_finite_slice(grad_out, "grad_out")?;

    let is_rat = surface.is_rational();
    if mu == 0 || mv == 0 {
        return Ok(SurfaceEvalVjp {
            grad_u: vec![0.0; mu],
            grad_v: vec![0.0; mv],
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
    let ncomp = dim + usize::from(is_rat);

    let mut u_spans = vec![0usize; mu];
    let mut u_scales = vec![1.0_f64; mu];
    let mut u_ders = vec![0.0_f64; mu * 2 * pu1];
    {
        let mut scratch = DersBasisScratch::new(pu);
        let mut hint = pu;
        for (r, &u) in us.iter().enumerate() {
            let span = find_span_from_hint(nu - 1, pu, u, knots_u, hint);
            hint = span;
            u_spans[r] = span;
            u_scales[r] = ders_basis_funs_rescaled_with_scratch(
                span,
                u,
                pu,
                1,
                knots_u,
                &mut u_ders[r * 2 * pu1..(r + 1) * 2 * pu1],
                &mut scratch,
            );
        }
    }

    let mut v_spans = vec![0usize; mv];
    let mut v_scales = vec![1.0_f64; mv];
    let mut has_extreme_v_scale = false;
    let mut v_ders = vec![0.0_f64; mv * 2 * pv1];
    {
        let mut scratch = DersBasisScratch::new(pv);
        let mut hint = pv;
        for (c, &v) in vs.iter().enumerate() {
            let span = find_span_from_hint(nv - 1, pv, v, knots_v, hint);
            hint = span;
            v_spans[c] = span;
            let scale_hv = ders_basis_funs_rescaled_with_scratch(
                span,
                v,
                pv,
                1,
                knots_v,
                &mut v_ders[c * 2 * pv1..(c + 1) * 2 * pv1],
                &mut scratch,
            );
            v_scales[c] = scale_hv;
            if scale_hv != 1.0
                || needs_scaled_axis(
                    span,
                    v,
                    knots_v,
                    &v_ders[c * 2 * pv1..c * 2 * pv1 + pv1],
                    &v_ders[c * 2 * pv1 + pv1..(c + 1) * 2 * pv1],
                )
            {
                has_extreme_v_scale = true;
            }
        }
    }

    let work_per_u_row = mv
        .saturating_mul(pv1)
        .saturating_mul(ncomp + 2)
        .saturating_add(nv.saturating_mul(pu1).saturating_mul(ncomp + 2))
        .saturating_add(64);
    let row_g_stride = mv * dim;
    let (max_cp, min_nz_cp) = cp_scale_bounds(ctrlpts);
    let force_w_norm = cp_needs_weight_norm(max_cp, min_nz_cp);

    let partials = try_map_range_chunks(mu, work_per_u_row, |r_start, r_end| {
        let row_count = r_end - r_start;
        let mut grad_u = vec![0.0_f64; row_count];
        let mut grad_v = vec![0.0_f64; mv];
        let mut grad_p = vec![0.0_f64; n_ctrl * dim];
        let mut grad_w = is_rat.then(|| vec![0.0_f64; n_ctrl]);

        let mut r0 = vec![0.0_f64; nv * ncomp];
        let mut r1 = vec![0.0_f64; nv * ncomp];
        let mut ta = vec![0.0_f64; nv * dim];
        let mut tw = vec![0.0_f64; nv];
        let mut s_buf = vec![0.0_f64; dim];
        let mut su_buf = vec![0.0_f64; dim];
        let mut sv_buf = vec![0.0_f64; dim];

        for (local_r, gu_slot) in grad_u.iter_mut().enumerate() {
            let r = r_start + local_r;
            let nu0 = &u_ders[r * 2 * pu1..r * 2 * pu1 + pu1];
            let nu1 = &u_ders[r * 2 * pu1 + pu1..(r + 1) * 2 * pu1];
            let g_row = &grad_out[r * row_g_stride..(r + 1) * row_g_stride];
            *gu_slot = surface_grid_row_vjp_precomputed(
                knots_u,
                knots_v,
                vs,
                ctrlpts,
                weights,
                pu,
                pv,
                nv,
                dim,
                r,
                us[r],
                u_spans[r],
                u_scales[r],
                nu0,
                nu1,
                &v_spans,
                &v_scales,
                &v_ders,
                has_extreme_v_scale,
                force_w_norm,
                g_row,
                &mut r0,
                &mut r1,
                &mut ta,
                &mut tw,
                &mut s_buf,
                &mut su_buf,
                &mut sv_buf,
                &mut grad_v,
                &mut grad_p,
                grad_w.as_deref_mut(),
            )?;
        }
        Ok((grad_u, grad_v, grad_p, grad_w))
    })?;

    let mut grad_u = Vec::with_capacity(mu);
    let mut grad_v = vec![0.0_f64; mv];
    let mut grad_ctrlpts = vec![0.0_f64; n_ctrl * dim];
    let mut grad_weights = is_rat.then(|| vec![0.0_f64; n_ctrl]);

    for (gu, gv, gp, gw) in partials {
        grad_u.extend_from_slice(&gu);
        for (dst, src) in grad_v.iter_mut().zip(gv.iter()) {
            *dst += *src;
        }
        for (dst, src) in grad_ctrlpts.iter_mut().zip(gp.iter()) {
            *dst += *src;
        }
        if let (Some(dst_w), Some(src_w)) = (grad_weights.as_mut(), gw) {
            for (dst, src) in dst_w.iter_mut().zip(src_w.iter()) {
                *dst += *src;
            }
        }
    }

    validate_finite_slice(&grad_u, "grad_u")?;
    validate_finite_slice(&grad_v, "grad_v")?;
    validate_finite_slice(&grad_ctrlpts, "grad_ctrlpts")?;
    if let Some(ref gw) = grad_weights {
        validate_finite_slice(gw, "grad_weights")?;
    }

    Ok(SurfaceEvalVjp {
        grad_u,
        grad_v,
        grad_ctrlpts,
        grad_weights,
    })
}

pub fn surface_eval_ders1_vjp(
    surface: &NurbsSurface,
    us: &[f64],
    vs: &[f64],
    grad_s: &[f64],
    grad_su: &[f64],
    grad_sv: &[f64],
) -> Result<SurfaceEvalVjp, NurbsError> {
    if us.len() != vs.len() {
        return Err(NurbsError::OutputBufferMismatch {
            expected: us.len(),
            actual: vs.len(),
        });
    }
    let m = us.len();
    let dim = surface.dim();
    let n_ctrl = surface.num_ctrlpts_u() * surface.num_ctrlpts_v();
    let expected = checked_product_2(m, dim, "surface_eval_ders1_vjp buffer overflows usize")?;
    for (slice, ctx) in [
        (grad_s, "grad_s"),
        (grad_su, "grad_su"),
        (grad_sv, "grad_sv"),
    ] {
        if slice.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: slice.len(),
            });
        }
        validate_finite_slice(slice, ctx)?;
    }
    validate_surface_domain_params(surface, us, vs)?;

    let is_rat = surface.is_rational();
    if m == 0 {
        return Ok(SurfaceEvalVjp {
            grad_u: Vec::new(),
            grad_v: Vec::new(),
            grad_ctrlpts: vec![0.0; n_ctrl * dim],
            grad_weights: is_rat.then(|| vec![0.0; n_ctrl]),
        });
    }

    let pu = surface.degree_u();
    let pv = surface.degree_v();
    let work = surface_vjp_work_per_item(surface).saturating_mul(2);

    let partials = try_map_range_chunks(m, work, |start, end| {
        let count = end - start;
        let mut grad_u = vec![0.0_f64; count];
        let mut grad_v = vec![0.0_f64; count];
        let mut grad_p = vec![0.0_f64; n_ctrl * dim];
        let mut grad_w = is_rat.then(|| vec![0.0_f64; n_ctrl]);
        let mut scratch_u = DersBasisScratch::new(pu);
        let mut scratch_v = DersBasisScratch::new(pv);
        let mut nders_u = vec![0.0_f64; 2 * (pu + 1)];
        let mut nders_v = vec![0.0_f64; 2 * (pv + 1)];
        let mut hint_u = pu;
        let mut hint_v = pv;
        let mut ders_scratch = surface.new_ders_scratch(2)?;

        for local in 0..count {
            let idx = start + local;
            let u = us[idx];
            let v = vs[idx];
            let gs = &grad_s[idx * dim..(idx + 1) * dim];
            let gsu = &grad_su[idx * dim..(idx + 1) * dim];
            let gsv = &grad_sv[idx * dim..(idx + 1) * dim];

            accumulate_surface_ders1_ctrl_vjp(
                surface,
                u,
                v,
                Side::Right,
                Side::Right,
                gs,
                gsu,
                gsv,
                &mut scratch_u,
                &mut scratch_v,
                &mut nders_u,
                &mut nders_v,
                &mut hint_u,
                &mut hint_v,
                &mut grad_p,
                grad_w.as_deref_mut(),
            )?;

            let (scale_hu, scale_hv) = surface.eval_ders_rescaled_side_into_with_scratch(
                u,
                v,
                2,
                Side::Right,
                Side::Right,
                &mut ders_scratch,
            )?;
            let d2 = &ders_scratch.out_buf;
            let sv = &d2[dim..2 * dim];
            let svv = &d2[2 * dim..3 * dim];
            let su = &d2[3 * dim..4 * dim];
            let suv = &d2[4 * dim..5 * dim];
            let suu = &d2[6 * dim..7 * dim];

            let mut gu = 0.0_f64;
            let mut gv = 0.0_f64;
            for d in 0..dim {
                let gs_d = gs[d];
                let gsu_d = gsu[d];
                let gsv_d = gsv[d];
                if gs_d != 0.0 {
                    gu += div_pow_k(gs_d * su[d], scale_hu, 1);
                    gv += div_pow_k(gs_d * sv[d], scale_hv, 1);
                }
                if gsu_d != 0.0 {
                    gu += div_pow_k(gsu_d * suu[d], scale_hu, 2);
                    gv += div_pow_kl(gsu_d * suv[d], scale_hu, 1, scale_hv, 1);
                }
                if gsv_d != 0.0 {
                    gu += div_pow_kl(gsv_d * suv[d], scale_hu, 1, scale_hv, 1);
                    gv += div_pow_k(gsv_d * svv[d], scale_hv, 2);
                }
            }
            grad_u[local] = gu;
            grad_v[local] = gv;
        }
        Ok((grad_u, grad_v, grad_p, grad_w))
    })?;

    let mut grad_u = Vec::with_capacity(m);
    let mut grad_v = Vec::with_capacity(m);
    let mut grad_ctrlpts = vec![0.0_f64; n_ctrl * dim];
    let mut grad_weights = is_rat.then(|| vec![0.0_f64; n_ctrl]);

    for (gu, gv, gp, gw) in partials {
        grad_u.extend_from_slice(&gu);
        grad_v.extend_from_slice(&gv);
        for (dst, src) in grad_ctrlpts.iter_mut().zip(gp.iter()) {
            *dst += *src;
        }
        if let (Some(dst_w), Some(src_w)) = (grad_weights.as_mut(), gw) {
            for (dst, src) in dst_w.iter_mut().zip(src_w.iter()) {
                *dst += *src;
            }
        }
    }

    validate_finite_slice(&grad_u, "grad_u")?;
    validate_finite_slice(&grad_v, "grad_v")?;
    validate_finite_slice(&grad_ctrlpts, "grad_ctrlpts")?;
    if let Some(ref gw) = grad_weights {
        validate_finite_slice(gw, "grad_weights")?;
    }

    Ok(SurfaceEvalVjp {
        grad_u,
        grad_v,
        grad_ctrlpts,
        grad_weights,
    })
}

enum SurfaceVjpWeights<'a> {
    None,
    Shared(&'a [f64]),
    PerSurface(&'a [f64]),
}

impl<'a> SurfaceVjpWeights<'a> {
    #[inline]
    fn for_surface(&self, idx: usize, n_ctrl: usize) -> Option<&'a [f64]> {
        match *self {
            Self::None => None,
            Self::Shared(w) => Some(w),
            Self::PerSurface(w) => Some(&w[idx * n_ctrl..(idx + 1) * n_ctrl]),
        }
    }

    #[inline]
    fn is_some(&self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    fn is_shared(&self) -> bool {
        matches!(self, Self::Shared(_))
    }
}

struct ValidatedSurfaceVjpBatch<'a> {
    n_ctrl: usize,
    surf_cp_len: usize,
    surf_g_stride: usize,
    w_layout: SurfaceVjpWeights<'a>,
    surf_cp_bounds: Vec<(f64, f64)>,
}

#[allow(clippy::too_many_arguments)]
fn validate_surface_vjp_batch_inputs<'a>(
    knots_u: &[f64],
    knots_v: &[f64],
    degree_u: usize,
    degree_v: usize,
    ctrlpts_batch: &[f64],
    batch_size: usize,
    nu: usize,
    nv: usize,
    dim: usize,
    weights: Option<&'a [f64]>,
    us: &[f64],
    vs: &[f64],
    grad_out: &[f64],
    is_grid: bool,
) -> Result<ValidatedSurfaceVjpBatch<'a>, NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if nu == 0 || nv == 0 {
        return Err(NurbsError::EmptyControlPoints);
    }
    if !is_grid && us.len() != vs.len() {
        return Err(NurbsError::OutputBufferMismatch {
            expected: us.len(),
            actual: vs.len(),
        });
    }
    if nu
        .checked_add(degree_u)
        .and_then(|v| v.checked_add(1))
        .is_none()
        || nv
            .checked_add(degree_v)
            .and_then(|v| v.checked_add(1))
            .is_none()
    {
        return Err(NurbsError::InvalidRange {
            reason: "knot vector length overflows usize",
        });
    }
    let (u_min, u_max) = validate_knot_vector(knots_u, degree_u, nu, false, true)?;
    let (v_min, v_max) = validate_knot_vector(knots_v, degree_v, nv, false, true)?;

    let n_ctrl = checked_product_2(nu, nv, "surface control point count overflows usize")?;
    let surf_cp_len =
        checked_product_2(n_ctrl, dim, "surface control points size overflows usize")?;
    let expected_cp_len = checked_product_2(
        batch_size,
        surf_cp_len,
        "surface control points batch size overflows usize",
    )?;
    if ctrlpts_batch.len() != expected_cp_len {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: ctrlpts_batch.len(),
        });
    }

    let surf_g_stride = if is_grid {
        checked_product_3(
            us.len(),
            vs.len(),
            dim,
            "surface_eval_grid_vjp_batch output size overflows usize",
        )?
    } else {
        checked_product_2(
            us.len(),
            dim,
            "surface_eval_vjp_batch output size overflows usize",
        )?
    };
    let expected_g = checked_product_2(
        batch_size,
        surf_g_stride,
        "surface VJP batch grad_out size overflows usize",
    )?;
    if grad_out.len() != expected_g {
        return Err(NurbsError::OutputBufferMismatch {
            expected: expected_g,
            actual: grad_out.len(),
        });
    }

    let w_layout = match weights {
        None => SurfaceVjpWeights::None,
        Some(w) => {
            let layout = if w.len() == n_ctrl {
                SurfaceVjpWeights::Shared(w)
            } else if batch_size.checked_mul(n_ctrl) == Some(w.len()) {
                SurfaceVjpWeights::PerSurface(w)
            } else {
                let expected = if batch_size == 0 {
                    n_ctrl
                } else {
                    batch_size.saturating_mul(n_ctrl)
                };
                return Err(NurbsError::InvalidWeightsLength {
                    expected,
                    actual: w.len(),
                });
            };
            for (index, &weight) in w.iter().enumerate() {
                if !weight.is_finite() || weight <= 0.0 {
                    return Err(NurbsError::NonPositiveWeight { index, weight });
                }
            }
            layout
        }
    };

    let mut surf_cp_bounds = vec![(0.0_f64, f64::INFINITY); batch_size];
    for (b, slot) in surf_cp_bounds.iter_mut().enumerate() {
        let base = b * surf_cp_len;
        let mut max_v = 0.0_f64;
        let mut min_nz = f64::INFINITY;
        for (local_idx, &value) in ctrlpts_batch[base..base + surf_cp_len].iter().enumerate() {
            if !value.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "ctrlpts",
                    index: base + local_idx,
                    value,
                });
            }
            let a = value.abs();
            if a > max_v {
                max_v = a;
            }
            if a > 0.0 && a < min_nz {
                min_nz = a;
            }
        }
        *slot = (max_v, min_nz);
    }

    for &u in us {
        if !(u >= u_min && u <= u_max) {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
    }
    for &v in vs {
        if !(v >= v_min && v <= v_max) {
            return Err(NurbsError::ParameterVOutOfDomain {
                v,
                start: v_min,
                end: v_max,
            });
        }
    }
    validate_finite_slice(grad_out, "grad_out")?;

    Ok(ValidatedSurfaceVjpBatch {
        n_ctrl,
        surf_cp_len,
        surf_g_stride,
        w_layout,
        surf_cp_bounds,
    })
}

fn alloc_zero_vec(len: usize, reason: &'static str) -> Result<Vec<f64>, NurbsError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| NurbsError::InvalidRange { reason })?;
    v.resize(len, 0.0_f64);
    Ok(v)
}

#[allow(clippy::too_many_arguments)]
fn surface_grid_row_vjp_precomputed(
    knots_u: &[f64],
    knots_v: &[f64],
    vs: &[f64],
    ctrlpts: &[f64],
    weights: Option<&[f64]>,
    pu: usize,
    pv: usize,
    nv: usize,
    dim: usize,
    r: usize,
    u_val: f64,
    span_u: usize,
    scale_hu: f64,
    nu0: &[f64],
    nu1: &[f64],
    v_spans: &[usize],
    v_scales: &[f64],
    v_ders: &[f64],
    has_extreme_v_scale: bool,
    force_w_norm: bool,
    grad_out_row: &[f64],
    r0: &mut [f64],
    r1: &mut [f64],
    ta: &mut [f64],
    tw: &mut [f64],
    s_buf: &mut [f64],
    su_buf: &mut [f64],
    sv_buf: &mut [f64],
    grad_v: &mut [f64],
    grad_p: &mut [f64],
    mut grad_w: Option<&mut [f64]>,
) -> Result<f64, NurbsError> {
    let pu1 = pu + 1;
    let pv1 = pv + 1;
    let mv = v_spans.len();
    let is_rat = weights.is_some();
    let ncomp = dim + usize::from(is_rat);
    let first_u = span_u - pu;

    let mut j_min = nv;
    let mut j_max = 0usize;
    for &sv in v_spans {
        let fv = sv - pv;
        if fv < j_min {
            j_min = fv;
        }
        if sv > j_max {
            j_max = sv;
        }
    }
    let cp_ref = &ctrlpts[(first_u * nv + j_min) * dim..(first_u * nv + j_min) * dim + dim];
    let mut strip_shift_ok = true;
    let mut max_shifted_cp = 0.0_f64;
    let mut min_nz_shifted_cp = f64::INFINITY;
    for a in 0..pu1 {
        let row = first_u + a;
        let row_slice = &ctrlpts[row * nv * dim..(row + 1) * nv * dim];
        for j in j_min..=j_max {
            let base = j * dim;
            for d in 0..dim {
                let diff = row_slice[base + d] - cp_ref[d];
                if !diff.is_finite() {
                    strip_shift_ok = false;
                    break;
                }
                let ad = diff.abs();
                if ad > max_shifted_cp {
                    max_shifted_cp = ad;
                }
                if ad > 0.0 && ad < min_nz_shifted_cp {
                    min_nz_shifted_cp = ad;
                }
            }
            if !strip_shift_ok {
                break;
            }
        }
        if !strip_shift_ok {
            break;
        }
    }

    if strip_shift_ok && j_max > j_min + pv {
        let mut prev_fv = usize::MAX;
        for &sv in v_spans {
            let fv = sv - pv;
            if fv == prev_fv || fv == j_min {
                continue;
            }
            prev_fv = fv;
            let local_anchor = &ctrlpts[(first_u * nv + fv) * dim..(first_u * nv + fv) * dim + dim];
            for d in 0..dim {
                let offset_d = (local_anchor[d] - cp_ref[d]).abs();
                if offset_d == 0.0 {
                    continue;
                }
                let mut local_spread = 0.0_f64;
                for a in 0..pu1 {
                    let row = first_u + a;
                    for b in 0..pv1 {
                        let s = (ctrlpts[(row * nv + fv + b) * dim + d] - local_anchor[d]).abs();
                        if s > local_spread {
                            local_spread = s;
                        }
                    }
                }
                if offset_d > 1024.0 * local_spread {
                    strip_shift_ok = false;
                    break;
                }
            }
            if !strip_shift_ok {
                break;
            }
        }
    }

    let mut max_abs_grad = 0.0_f64;
    let mut min_nz_grad = f64::INFINITY;
    for &g in grad_out_row {
        let ag = g.abs();
        if ag > max_abs_grad {
            max_abs_grad = ag;
        }
        if ag > 0.0 && ag < min_nz_grad {
            min_nz_grad = ag;
        }
    }

    let strip_w_div = if !strip_shift_ok {
        None
    } else {
        weights.and_then(|ws| {
            strip_weight_divisor_if_safe(
                ws,
                first_u,
                pu1,
                nv,
                j_min,
                j_max,
                max_shifted_cp,
                min_nz_shifted_cp,
                max_abs_grad,
                min_nz_grad,
            )
        })
    };
    let nonrat_prod = max_shifted_cp * max_abs_grad;
    let nonrat_overflow_risk = !is_rat
        && max_shifted_cp > 0.0
        && max_abs_grad > 0.0
        && (!nonrat_prod.is_finite() || nonrat_prod > 1e240);

    if scale_hu != 1.0
        || has_extreme_v_scale
        || needs_scaled_axis(span_u, u_val, knots_u, nu0, nu1)
        || super::wide_controls(
            (first_u..first_u + pu1)
                .flat_map(|i| &ctrlpts[(i * nv + j_min) * dim..(i * nv + j_max + 1) * dim]),
            dim,
        )
        || !strip_shift_ok
        || nonrat_overflow_risk
        || (is_rat && strip_w_div.is_none())
    {
        let mut gu_r = 0.0_f64;
        for c in 0..mv {
            let first_v = v_spans[c] - pv;
            let nv0 = &v_ders[c * 2 * pv1..c * 2 * pv1 + pv1];
            let nv1 = &v_ders[c * 2 * pv1 + pv1..(c + 1) * 2 * pv1];
            let gs = &grad_out_row[c * dim..(c + 1) * dim];
            let (du, dv) = accumulate_surface_point_vjp_precomputed(
                knots_u,
                knots_v,
                vs[c],
                ctrlpts,
                weights,
                nv,
                dim,
                first_u,
                first_v,
                nu0,
                nu1,
                nv0,
                nv1,
                scale_hu,
                v_scales[c],
                u_val,
                force_w_norm,
                gs,
                s_buf,
                grad_p,
                grad_w.as_deref_mut(),
            )?;
            gu_r += du;
            grad_v[c] += dv;
        }
        return Ok(gu_r);
    }
    let _ = r;
    let w_div = strip_w_div.unwrap_or(1.0);

    r0[j_min * ncomp..(j_max + 1) * ncomp].fill(0.0);
    r1[j_min * ncomp..(j_max + 1) * ncomp].fill(0.0);
    match weights {
        None => {
            for a in 0..pu1 {
                let row = first_u + a;
                let n0_a = nu0[a];
                let n1_a = nu1[a];
                let row_slice = &ctrlpts[row * nv * dim..(row + 1) * nv * dim];
                for j in j_min..=j_max {
                    let base = j * dim;
                    for d in 0..dim {
                        let val = row_slice[base + d] - cp_ref[d];
                        r0[base + d] += n0_a * val;
                        r1[base + d] += n1_a * val;
                    }
                }
            }
        }
        Some(ws) => {
            for a in 0..pu1 {
                let row = first_u + a;
                let n0_a = nu0[a];
                let n1_a = nu1[a];
                for j in j_min..=j_max {
                    let cidx = row * nv + j;
                    let w_ij = scale_w(ws[cidx], w_div);
                    let dst_off = j * ncomp;
                    let src_off = cidx * dim;
                    for d in 0..dim {
                        let wp = w_ij * (ctrlpts[src_off + d] - cp_ref[d]);
                        r0[dst_off + d] += n0_a * wp;
                        r1[dst_off + d] += n1_a * wp;
                    }
                    r0[dst_off + dim] += n0_a * w_ij;
                    r1[dst_off + dim] += n1_a * w_ij;
                }
            }
        }
    }

    ta[j_min * dim..(j_max + 1) * dim].fill(0.0);
    if is_rat {
        tw[j_min..=j_max].fill(0.0);
    }

    let mut gu_r = 0.0_f64;
    for c in 0..mv {
        let first_v = v_spans[c] - pv;
        let nv0 = &v_ders[c * 2 * pv1..c * 2 * pv1 + pv1];
        let nv1 = &v_ders[c * 2 * pv1 + pv1..(c + 1) * 2 * pv1];
        let gs = &grad_out_row[c * dim..(c + 1) * dim];

        if !is_rat {
            su_buf.fill(0.0);
            sv_buf.fill(0.0);
            for b in 0..pv1 {
                let j = first_v + b;
                let m0 = nv0[b];
                let m1 = nv1[b];
                let off = j * dim;
                for d in 0..dim {
                    su_buf[d] += m0 * r1[off + d];
                    sv_buf[d] += m1 * r0[off + d];
                    ta[off + d] += m0 * gs[d];
                }
            }
            let mut gv_c = 0.0_f64;
            for d in 0..dim {
                gu_r += gs[d] * su_buf[d];
                gv_c += gs[d] * sv_buf[d];
            }
            grad_v[c] += gv_c;
        } else {
            s_buf.fill(0.0);
            su_buf.fill(0.0);
            sv_buf.fill(0.0);
            let mut w0 = 0.0_f64;
            let mut wu = 0.0_f64;
            let mut wv = 0.0_f64;
            for b in 0..pv1 {
                let j = first_v + b;
                let m0 = nv0[b];
                let m1 = nv1[b];
                let off = j * ncomp;
                for d in 0..dim {
                    s_buf[d] += m0 * r0[off + d];
                    su_buf[d] += m0 * r1[off + d];
                    sv_buf[d] += m1 * r0[off + d];
                }
                w0 += m0 * r0[off + dim];
                wu += m0 * r1[off + dim];
                wv += m1 * r0[off + dim];
            }
            if !w0.is_finite() || w0 == 0.0 {
                return Err(NurbsError::ZeroRationalDenominator { u: u_val });
            }
            // Reuse the strip contraction and promote only this sample.
            if super::stationary_quotient(nu0, nu1, w0, wu)
                || super::stationary_quotient(nv0, nv1, w0, wv)
            {
                let (du, dv) = super::scaled_point_vjp(
                    (knots_u, first_u, pu, u_val),
                    (knots_v, first_v, pv, vs[c]),
                    nv,
                    ctrlpts,
                    weights,
                    gs,
                    grad_p,
                    grad_w.as_deref_mut(),
                );
                gu_r += du;
                grad_v[c] += dv;
                continue;
            }
            let inv_w0 = 1.0 / w0;
            let use_inv = inv_w0.is_finite();
            let mut gv_c = 0.0_f64;
            let mut alpha = 0.0_f64;
            for d in 0..dim {
                let s_d = if use_inv {
                    s_buf[d] * inv_w0
                } else {
                    s_buf[d] / w0
                };
                let su_d = if use_inv {
                    (su_buf[d] - wu * s_d) * inv_w0
                } else {
                    (su_buf[d] - wu * s_d) / w0
                };
                let sv_d = if use_inv {
                    (sv_buf[d] - wv * s_d) * inv_w0
                } else {
                    (sv_buf[d] - wv * s_d) / w0
                };
                let gd = gs[d];
                gu_r += gd * su_d;
                gv_c += gd * sv_d;
                let g_tilde = if use_inv { gd * inv_w0 } else { gd / w0 };
                s_buf[d] = g_tilde;
                alpha -= g_tilde * s_d;
            }
            grad_v[c] += gv_c;
            for (b, &m0) in nv0.iter().enumerate() {
                if m0 == 0.0 {
                    continue;
                }
                let j = first_v + b;
                let off = j * dim;
                for (d, &gt) in s_buf.iter().enumerate() {
                    ta[off + d] += m0 * gt;
                }
                tw[j] += m0 * alpha;
            }
        }
    }

    match weights {
        None => {
            let ta_active = &ta[j_min * dim..(j_max + 1) * dim];
            for (a, &n0_a) in nu0.iter().enumerate() {
                let row = first_u + a;
                let row_base = row * nv * dim;
                let dst = &mut grad_p[row_base + j_min * dim..row_base + (j_max + 1) * dim];
                for (d_val, &t_val) in dst.iter_mut().zip(ta_active.iter()) {
                    *d_val += n0_a * t_val;
                }
            }
        }
        Some(ws) => {
            let gw = grad_w.expect("rational surface grid VJP requires grad_w");
            for (a, &n0_a) in nu0.iter().enumerate() {
                let row = first_u + a;
                for (j, &tw_j) in tw[j_min..=j_max]
                    .iter()
                    .enumerate()
                    .map(|(o, t)| (j_min + o, t))
                {
                    let cidx = row * nv + j;
                    let base = cidx * dim;
                    let ta_off = j * dim;
                    let w_ij = scale_w(ws[cidx], w_div);
                    let mut dot_tp = 0.0_f64;
                    for d in 0..dim {
                        let t_d = ta[ta_off + d];
                        grad_p[base + d] += (n0_a * w_ij) * t_d;
                        dot_tp += t_d * (ctrlpts[base + d] - cp_ref[d]);
                    }
                    gw[cidx] += scale_w(n0_a * (dot_tp + tw_j), w_div);
                }
            }
        }
    }

    Ok(gu_r)
}

#[allow(clippy::too_many_arguments)]
pub fn surface_eval_vjp_batch(
    knots_u: &[f64],
    knots_v: &[f64],
    degree_u: usize,
    degree_v: usize,
    ctrlpts_batch: &[f64],
    batch_size: usize,
    nu: usize,
    nv: usize,
    dim: usize,
    weights: Option<&[f64]>,
    us: &[f64],
    vs: &[f64],
    grad_out: &[f64],
) -> Result<SurfaceEvalVjp, NurbsError> {
    let validated = validate_surface_vjp_batch_inputs(
        knots_u,
        knots_v,
        degree_u,
        degree_v,
        ctrlpts_batch,
        batch_size,
        nu,
        nv,
        dim,
        weights,
        us,
        vs,
        grad_out,
        false,
    )?;

    let m = us.len();
    let is_rat = validated.w_layout.is_some();
    let n_ctrl = validated.n_ctrl;
    let surf_cp_len = validated.surf_cp_len;
    let surf_g_stride = validated.surf_g_stride;

    let mut grad_u = alloc_zero_vec(m, "surface_eval_vjp_batch grad_u allocation failed")?;
    let mut grad_v = alloc_zero_vec(m, "surface_eval_vjp_batch grad_v allocation failed")?;
    let mut grad_ctrlpts = alloc_zero_vec(
        batch_size * surf_cp_len,
        "surface_eval_vjp_batch grad_ctrlpts allocation failed",
    )?;
    let gw_work_len = if is_rat {
        batch_size * n_ctrl
    } else {
        0
    };
    let mut grad_weights_work = if is_rat {
        Some(alloc_zero_vec(
            gw_work_len,
            "surface_eval_vjp_batch grad_weights allocation failed",
        )?)
    } else {
        None
    };

    if batch_size == 0 || m == 0 {
        let grad_weights = if is_rat {
            if validated.w_layout.is_shared() {
                Some(alloc_zero_vec(
                    n_ctrl,
                    "surface_eval_vjp_batch grad_weights allocation failed",
                )?)
            } else {
                grad_weights_work
            }
        } else {
            None
        };
        return Ok(SurfaceEvalVjp {
            grad_u,
            grad_v,
            grad_ctrlpts,
            grad_weights,
        });
    }

    let pu1 = degree_u + 1;
    let pv1 = degree_v + 1;
    let tile_cap = (131_072 / batch_size.max(1)).clamp(1, 512).min(m);
    let mut u_spans = vec![0usize; tile_cap];
    let mut v_spans = vec![0usize; tile_cap];
    let mut u_scales = vec![1.0_f64; tile_cap];
    let mut v_scales = vec![1.0_f64; tile_cap];
    let mut u_ders = vec![0.0_f64; tile_cap * 2 * pu1];
    let mut v_ders = vec![0.0_f64; tile_cap * 2 * pv1];
    let mut scratch_u = DersBasisScratch::new(degree_u);
    let mut scratch_v = DersBasisScratch::new(degree_v);
    let mut hint_u = degree_u;
    let mut hint_v = degree_v;

    let mut per_surf_guv = alloc_zero_vec(
        batch_size * 2 * tile_cap,
        "surface_eval_vjp_batch scratch allocation failed",
    )?;

    let r = usize::from(is_rat);
    let mut tile_start = 0usize;
    while tile_start < m {
        let tile_len = tile_cap.min(m - tile_start);
        for t in 0..tile_len {
            let idx = tile_start + t;
            let u = us[idx];
            let v = vs[idx];
            let su = find_span_from_hint(nu - 1, degree_u, u, knots_u, hint_u);
            let sv = find_span_from_hint(nv - 1, degree_v, v, knots_v, hint_v);
            hint_u = su;
            hint_v = sv;
            u_spans[t] = su;
            v_spans[t] = sv;
            u_scales[t] = ders_basis_funs_rescaled_with_scratch(
                su,
                u,
                degree_u,
                1,
                knots_u,
                &mut u_ders[t * 2 * pu1..(t + 1) * 2 * pu1],
                &mut scratch_u,
            );
            v_scales[t] = ders_basis_funs_rescaled_with_scratch(
                sv,
                v,
                degree_v,
                1,
                knots_v,
                &mut v_ders[t * 2 * pv1..(t + 1) * 2 * pv1],
                &mut scratch_v,
            );
        }

        let guv_stride = 2 * tile_len;
        let guv_active = &mut per_surf_guv[..batch_size * guv_stride];
        let work_per_surf = tile_len
            .saturating_mul(pu1)
            .saturating_mul(pv1)
            .saturating_mul(dim.saturating_add(r).saturating_add(3))
            .saturating_add(64);

        let u_spans_s = &u_spans[..tile_len];
        let v_spans_s = &v_spans[..tile_len];
        let u_scales_s = &u_scales[..tile_len];
        let v_scales_s = &v_scales[..tile_len];
        let u_ders_s = &u_ders[..tile_len * 2 * pu1];
        let v_ders_s = &v_ders[..tile_len * 2 * pv1];

        match grad_weights_work.as_mut() {
            None => {
                try_for_each_indexed_chunk_mut_2(
                    batch_size,
                    &mut grad_ctrlpts,
                    surf_cp_len,
                    guv_active,
                    guv_stride,
                    work_per_surf,
                    |start_b, gp_chunk, guv_chunk| {
                        let n_surfs = gp_chunk.len() / surf_cp_len;
                        let mut s_pt_buf = vec![0.0_f64; dim];
                        for local_b in 0..n_surfs {
                            let b = start_b + local_b;
                            let cp_b = &ctrlpts_batch[b * surf_cp_len..(b + 1) * surf_cp_len];
                            let (max_cp, min_nz_cp) = validated.surf_cp_bounds[b];
                            let force_w_norm = cp_needs_weight_norm(max_cp, min_nz_cp);
                            let gp_b = &mut gp_chunk[local_b * surf_cp_len..(local_b + 1) * surf_cp_len];
                            let guv_b = &mut guv_chunk[local_b * guv_stride..(local_b + 1) * guv_stride];
                            let g_base = b * surf_g_stride;
                            for t in 0..tile_len {
                                let idx = tile_start + t;
                                let gs = &grad_out[g_base + idx * dim..g_base + (idx + 1) * dim];
                                let (du, dv) = accumulate_surface_point_vjp_precomputed(
                                    knots_u,
                                    knots_v,
                                    vs[idx],
                                    cp_b,
                                    None,
                                    nv,
                                    dim,
                                    u_spans_s[t] - degree_u,
                                    v_spans_s[t] - degree_v,
                                    &u_ders_s[t * 2 * pu1..t * 2 * pu1 + pu1],
                                    &u_ders_s[t * 2 * pu1 + pu1..(t + 1) * 2 * pu1],
                                    &v_ders_s[t * 2 * pv1..t * 2 * pv1 + pv1],
                                    &v_ders_s[t * 2 * pv1 + pv1..(t + 1) * 2 * pv1],
                                    u_scales_s[t],
                                    v_scales_s[t],
                                    us[idx],
                                    force_w_norm,
                                    gs,
                                    &mut s_pt_buf,
                                    gp_b,
                                    None,
                                )?;
                                guv_b[2 * t] = du;
                                guv_b[2 * t + 1] = dv;
                            }
                        }
                        Ok(())
                    },
                )?;
            }
            Some(gw_work) => {
                try_for_each_indexed_chunk_mut_3(
                    batch_size,
                    &mut grad_ctrlpts,
                    surf_cp_len,
                    gw_work,
                    n_ctrl,
                    guv_active,
                    guv_stride,
                    work_per_surf,
                    |start_b, gp_chunk, gw_chunk, guv_chunk| {
                        let n_surfs = gp_chunk.len() / surf_cp_len;
                        let mut s_pt_buf = vec![0.0_f64; dim];
                        for local_b in 0..n_surfs {
                            let b = start_b + local_b;
                            let cp_b = &ctrlpts_batch[b * surf_cp_len..(b + 1) * surf_cp_len];
                            let w_b = validated.w_layout.for_surface(b, n_ctrl);
                            let (max_cp, min_nz_cp) = validated.surf_cp_bounds[b];
                            let force_w_norm = cp_needs_weight_norm(max_cp, min_nz_cp);
                            let gp_b = &mut gp_chunk[local_b * surf_cp_len..(local_b + 1) * surf_cp_len];
                            let gw_b = &mut gw_chunk[local_b * n_ctrl..(local_b + 1) * n_ctrl];
                            let guv_b = &mut guv_chunk[local_b * guv_stride..(local_b + 1) * guv_stride];
                            let g_base = b * surf_g_stride;
                            for t in 0..tile_len {
                                let idx = tile_start + t;
                                let gs = &grad_out[g_base + idx * dim..g_base + (idx + 1) * dim];
                                let (du, dv) = accumulate_surface_point_vjp_precomputed(
                                    knots_u,
                                    knots_v,
                                    vs[idx],
                                    cp_b,
                                    w_b,
                                    nv,
                                    dim,
                                    u_spans_s[t] - degree_u,
                                    v_spans_s[t] - degree_v,
                                    &u_ders_s[t * 2 * pu1..t * 2 * pu1 + pu1],
                                    &u_ders_s[t * 2 * pu1 + pu1..(t + 1) * 2 * pu1],
                                    &v_ders_s[t * 2 * pv1..t * 2 * pv1 + pv1],
                                    &v_ders_s[t * 2 * pv1 + pv1..(t + 1) * 2 * pv1],
                                    u_scales_s[t],
                                    v_scales_s[t],
                                    us[idx],
                                    force_w_norm,
                                    gs,
                                    &mut s_pt_buf,
                                    gp_b,
                                    Some(gw_b),
                                )?;
                                guv_b[2 * t] = du;
                                guv_b[2 * t + 1] = dv;
                            }
                        }
                        Ok(())
                    },
                )?;
            }
        }

        for b in 0..batch_size {
            let guv_b = &guv_active[b * guv_stride..(b + 1) * guv_stride];
            for t in 0..tile_len {
                grad_u[tile_start + t] += guv_b[2 * t];
                grad_v[tile_start + t] += guv_b[2 * t + 1];
            }
        }
        tile_start += tile_len;
    }

    let grad_weights = match grad_weights_work {
        None => None,
        Some(gw_work) => {
            if validated.w_layout.is_shared() && batch_size > 1 {
                let mut reduced = alloc_zero_vec(
                    n_ctrl,
                    "surface_eval_vjp_batch grad_weights allocation failed",
                )?;
                for b in 0..batch_size {
                    let src = &gw_work[b * n_ctrl..(b + 1) * n_ctrl];
                    for (dst, &val) in reduced.iter_mut().zip(src.iter()) {
                        *dst += val;
                    }
                }
                Some(reduced)
            } else {
                Some(gw_work)
            }
        }
    };

    validate_finite_slice(&grad_u, "grad_u")?;
    validate_finite_slice(&grad_v, "grad_v")?;
    validate_finite_slice(&grad_ctrlpts, "grad_ctrlpts")?;
    if let Some(ref gw) = grad_weights {
        validate_finite_slice(gw, "grad_weights")?;
    }

    Ok(SurfaceEvalVjp {
        grad_u,
        grad_v,
        grad_ctrlpts,
        grad_weights,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn surface_eval_grid_vjp_batch(
    knots_u: &[f64],
    knots_v: &[f64],
    degree_u: usize,
    degree_v: usize,
    ctrlpts_batch: &[f64],
    batch_size: usize,
    nu: usize,
    nv: usize,
    dim: usize,
    weights: Option<&[f64]>,
    us: &[f64],
    vs: &[f64],
    grad_out: &[f64],
) -> Result<SurfaceEvalVjp, NurbsError> {
    let validated = validate_surface_vjp_batch_inputs(
        knots_u,
        knots_v,
        degree_u,
        degree_v,
        ctrlpts_batch,
        batch_size,
        nu,
        nv,
        dim,
        weights,
        us,
        vs,
        grad_out,
        true,
    )?;

    let mu = us.len();
    let mv = vs.len();
    let is_rat = validated.w_layout.is_some();
    let n_ctrl = validated.n_ctrl;
    let surf_cp_len = validated.surf_cp_len;
    let surf_g_stride = validated.surf_g_stride;

    let mut grad_u = alloc_zero_vec(mu, "surface_eval_grid_vjp_batch grad_u allocation failed")?;
    let mut grad_v = alloc_zero_vec(mv, "surface_eval_grid_vjp_batch grad_v allocation failed")?;
    let mut grad_ctrlpts = alloc_zero_vec(
        batch_size * surf_cp_len,
        "surface_eval_grid_vjp_batch grad_ctrlpts allocation failed",
    )?;
    let gw_work_len = if is_rat { batch_size * n_ctrl } else { 0 };
    let mut grad_weights_work = if is_rat {
        Some(alloc_zero_vec(
            gw_work_len,
            "surface_eval_grid_vjp_batch grad_weights allocation failed",
        )?)
    } else {
        None
    };

    if batch_size == 0 || mu == 0 || mv == 0 {
        let grad_weights = if is_rat {
            if validated.w_layout.is_shared() {
                Some(alloc_zero_vec(
                    n_ctrl,
                    "surface_eval_grid_vjp_batch grad_weights allocation failed",
                )?)
            } else {
                grad_weights_work
            }
        } else {
            None
        };
        return Ok(SurfaceEvalVjp {
            grad_u,
            grad_v,
            grad_ctrlpts,
            grad_weights,
        });
    }

    let pu1 = degree_u + 1;
    let pv1 = degree_v + 1;
    let ncomp = dim + usize::from(is_rat);

    let mut u_spans = vec![0usize; mu];
    let mut u_scales = vec![1.0_f64; mu];
    let mut u_ders = vec![0.0_f64; mu * 2 * pu1];
    {
        let mut scratch = DersBasisScratch::new(degree_u);
        let mut hint = degree_u;
        for (r, &u) in us.iter().enumerate() {
            let span = find_span_from_hint(nu - 1, degree_u, u, knots_u, hint);
            hint = span;
            u_spans[r] = span;
            u_scales[r] = ders_basis_funs_rescaled_with_scratch(
                span,
                u,
                degree_u,
                1,
                knots_u,
                &mut u_ders[r * 2 * pu1..(r + 1) * 2 * pu1],
                &mut scratch,
            );
        }
    }

    let mut v_spans = vec![0usize; mv];
    let mut v_scales = vec![1.0_f64; mv];
    let mut has_extreme_v_scale = false;
    let mut v_ders = vec![0.0_f64; mv * 2 * pv1];
    {
        let mut scratch = DersBasisScratch::new(degree_v);
        let mut hint = degree_v;
        for (c, &v) in vs.iter().enumerate() {
            let span = find_span_from_hint(nv - 1, degree_v, v, knots_v, hint);
            hint = span;
            v_spans[c] = span;
            let scale_hv = ders_basis_funs_rescaled_with_scratch(
                span,
                v,
                degree_v,
                1,
                knots_v,
                &mut v_ders[c * 2 * pv1..(c + 1) * 2 * pv1],
                &mut scratch,
            );
            v_scales[c] = scale_hv;
            if scale_hv != 1.0
                || needs_scaled_axis(
                    span,
                    v,
                    knots_v,
                    &v_ders[c * 2 * pv1..c * 2 * pv1 + pv1],
                    &v_ders[c * 2 * pv1 + pv1..(c + 1) * 2 * pv1],
                )
            {
                has_extreme_v_scale = true;
            }
        }
    }

    let guv_stride = mu
        .checked_add(mv)
        .ok_or(NurbsError::InvalidRange {
            reason: "surface_eval_grid_vjp_batch parameter buffer overflows usize",
        })?;
    let guv_total = checked_product_2(
        batch_size,
        guv_stride,
        "surface_eval_grid_vjp_batch parameter buffer overflows usize",
    )?;
    let mut per_surf_guv = alloc_zero_vec(
        guv_total,
        "surface_eval_grid_vjp_batch parameter scratch allocation failed",
    )?;

    let work_per_surf = mu
        .saturating_mul(
            mv.saturating_mul(pv1)
                .saturating_mul(ncomp + 2)
                .saturating_add(nv.saturating_mul(pu1).saturating_mul(ncomp + 2)),
        )
        .saturating_add(64);
    let row_g_stride = mv * dim;

    match grad_weights_work.as_mut() {
        None => {
            try_for_each_indexed_chunk_mut_2(
                batch_size,
                &mut grad_ctrlpts,
                surf_cp_len,
                &mut per_surf_guv,
                guv_stride,
                work_per_surf,
                |start_b, gp_chunk, guv_chunk| {
                    let n_surfs = gp_chunk.len() / surf_cp_len;
                    let mut r0 = vec![0.0_f64; nv * ncomp];
                    let mut r1 = vec![0.0_f64; nv * ncomp];
                    let mut ta = vec![0.0_f64; nv * dim];
                    let mut tw = Vec::new();
                    let mut s_buf = vec![0.0_f64; dim];
                    let mut su_buf = vec![0.0_f64; dim];
                    let mut sv_buf = vec![0.0_f64; dim];
                    for local_b in 0..n_surfs {
                        let b = start_b + local_b;
                        let cp_b = &ctrlpts_batch[b * surf_cp_len..(b + 1) * surf_cp_len];
                        let (max_cp, min_nz_cp) = validated.surf_cp_bounds[b];
                        let force_w_norm = cp_needs_weight_norm(max_cp, min_nz_cp);
                        let gp_b = &mut gp_chunk[local_b * surf_cp_len..(local_b + 1) * surf_cp_len];
                        let (gu_b, gv_b) =
                            guv_chunk[local_b * guv_stride..(local_b + 1) * guv_stride].split_at_mut(mu);
                        let g_base = b * surf_g_stride;
                        for (r, gu_slot) in gu_b.iter_mut().enumerate() {
                            let nu0 = &u_ders[r * 2 * pu1..r * 2 * pu1 + pu1];
                            let nu1 = &u_ders[r * 2 * pu1 + pu1..(r + 1) * 2 * pu1];
                            let g_row = &grad_out[g_base + r * row_g_stride..g_base + (r + 1) * row_g_stride];
                            *gu_slot = surface_grid_row_vjp_precomputed(
                                knots_u,
                                knots_v,
                                vs,
                                cp_b,
                                None,
                                degree_u,
                                degree_v,
                                nv,
                                dim,
                                r,
                                us[r],
                                u_spans[r],
                                u_scales[r],
                                nu0,
                                nu1,
                                &v_spans,
                                &v_scales,
                                &v_ders,
                                has_extreme_v_scale,
                                force_w_norm,
                                g_row,
                                &mut r0,
                                &mut r1,
                                &mut ta,
                                &mut tw,
                                &mut s_buf,
                                &mut su_buf,
                                &mut sv_buf,
                                gv_b,
                                gp_b,
                                None,
                            )?;
                        }
                    }
                    Ok(())
                },
            )?;
        }
        Some(gw_work) => {
            try_for_each_indexed_chunk_mut_3(
                batch_size,
                &mut grad_ctrlpts,
                surf_cp_len,
                gw_work,
                n_ctrl,
                &mut per_surf_guv,
                guv_stride,
                work_per_surf,
                |start_b, gp_chunk, gw_chunk, guv_chunk| {
                    let n_surfs = gp_chunk.len() / surf_cp_len;
                    let mut r0 = vec![0.0_f64; nv * ncomp];
                    let mut r1 = vec![0.0_f64; nv * ncomp];
                    let mut ta = vec![0.0_f64; nv * dim];
                    let mut tw = vec![0.0_f64; nv];
                    let mut s_buf = vec![0.0_f64; dim];
                    let mut su_buf = vec![0.0_f64; dim];
                    let mut sv_buf = vec![0.0_f64; dim];
                    for local_b in 0..n_surfs {
                        let b = start_b + local_b;
                        let cp_b = &ctrlpts_batch[b * surf_cp_len..(b + 1) * surf_cp_len];
                        let w_b = validated.w_layout.for_surface(b, n_ctrl);
                        let (max_cp, min_nz_cp) = validated.surf_cp_bounds[b];
                        let force_w_norm = cp_needs_weight_norm(max_cp, min_nz_cp);
                        let gp_b = &mut gp_chunk[local_b * surf_cp_len..(local_b + 1) * surf_cp_len];
                        let gw_b = &mut gw_chunk[local_b * n_ctrl..(local_b + 1) * n_ctrl];
                        let (gu_b, gv_b) =
                            guv_chunk[local_b * guv_stride..(local_b + 1) * guv_stride].split_at_mut(mu);
                        let g_base = b * surf_g_stride;
                        for (r, gu_slot) in gu_b.iter_mut().enumerate() {
                            let nu0 = &u_ders[r * 2 * pu1..r * 2 * pu1 + pu1];
                            let nu1 = &u_ders[r * 2 * pu1 + pu1..(r + 1) * 2 * pu1];
                            let g_row = &grad_out[g_base + r * row_g_stride..g_base + (r + 1) * row_g_stride];
                            *gu_slot = surface_grid_row_vjp_precomputed(
                                knots_u,
                                knots_v,
                                vs,
                                cp_b,
                                w_b,
                                degree_u,
                                degree_v,
                                nv,
                                dim,
                                r,
                                us[r],
                                u_spans[r],
                                u_scales[r],
                                nu0,
                                nu1,
                                &v_spans,
                                &v_scales,
                                &v_ders,
                                has_extreme_v_scale,
                                force_w_norm,
                                g_row,
                                &mut r0,
                                &mut r1,
                                &mut ta,
                                &mut tw,
                                &mut s_buf,
                                &mut su_buf,
                                &mut sv_buf,
                                gv_b,
                                gp_b,
                                Some(gw_b),
                            )?;
                        }
                    }
                    Ok(())
                },
            )?;
        }
    }

    for b in 0..batch_size {
        let guv_b = &per_surf_guv[b * guv_stride..(b + 1) * guv_stride];
        for (dst, &val) in grad_u.iter_mut().zip(guv_b[..mu].iter()) {
            *dst += val;
        }
        for (dst, &val) in grad_v.iter_mut().zip(guv_b[mu..].iter()) {
            *dst += val;
        }
    }

    let grad_weights = match grad_weights_work {
        None => None,
        Some(gw_work) => {
            if validated.w_layout.is_shared() && batch_size > 1 {
                let mut reduced = alloc_zero_vec(
                    n_ctrl,
                    "surface_eval_grid_vjp_batch grad_weights allocation failed",
                )?;
                for b in 0..batch_size {
                    let src = &gw_work[b * n_ctrl..(b + 1) * n_ctrl];
                    for (dst, &val) in reduced.iter_mut().zip(src.iter()) {
                        *dst += val;
                    }
                }
                Some(reduced)
            } else {
                Some(gw_work)
            }
        }
    };

    validate_finite_slice(&grad_u, "grad_u")?;
    validate_finite_slice(&grad_v, "grad_v")?;
    validate_finite_slice(&grad_ctrlpts, "grad_ctrlpts")?;
    if let Some(ref gw) = grad_weights {
        validate_finite_slice(gw, "grad_weights")?;
    }

    Ok(SurfaceEvalVjp {
        grad_u,
        grad_v,
        grad_ctrlpts,
        grad_weights,
    })
}
