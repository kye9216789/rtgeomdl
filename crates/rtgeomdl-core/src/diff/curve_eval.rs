use super::{checked_product_2, validate_finite_slice, validate_tangent_inputs, CurveEvalVjp};
use crate::basis::{
    ders_basis_funs_rescaled_with_scratch, div_pow_k, find_span_from_hint, find_span_side,
    DersBasisScratch, Side, MAX_DERIV_ORDER,
};
use crate::bezier::binomial;
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::homog::{pow2_max_scale, rat_deriv_quotient_1d_unchecked};
use crate::parallel::try_map_range_chunks;

fn validate_curve_domain_params(curve: &NurbsCurve, params: &[f64]) -> Result<(), NurbsError> {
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
    Ok(())
}

#[inline]
fn curve_vjp_work_per_item(curve: &NurbsCurve, order: usize) -> usize {
    let p1 = curve.degree().saturating_add(1);
    let du1 = order.min(curve.degree()).saturating_add(2);
    let r = usize::from(curve.is_rational());
    p1.saturating_mul(p1)
        .saturating_add(du1.saturating_mul(p1).saturating_mul(curve.dim() + r + 2))
        .saturating_add(64)
}

#[inline]
pub(super) fn active_curve_weight_divisor(
    basis0: &[f64],
    weights: &[f64],
    first: usize,
) -> Option<f64> {
    let mut w_min = f64::INFINITY;
    let mut w_max = 0.0_f64;
    for (j, &nb) in basis0.iter().enumerate() {
        if nb == 0.0 {
            continue;
        }
        let a = weights[first + j].abs();
        if a < w_min {
            w_min = a;
        }
        if a > w_max {
            w_max = a;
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
pub(super) fn safe_rat_weighted_term(coeff: f64, w_raw: f64, w_div: f64, w0: f64) -> f64 {
    if coeff == 0.0 || w_raw == 0.0 {
        return 0.0;
    }
    let wj = scale_w(w_raw, w_div);
    if wj.is_finite() {
        let ratio = wj / w0;
        if ratio.is_finite() {
            let prod = coeff * ratio;
            if prod.is_finite() {
                return prod;
            }
        }
        let cw = coeff * wj;
        if cw.is_finite() {
            return cw / w0;
        }
        return (coeff / w0) * wj;
    }
    let w_scale = pow2_max_scale(w_raw.abs());
    let w_norm = w_raw / w_scale;
    let ratio_scale = w_scale / w_div;
    let c_scaled = if ratio_scale.is_finite() {
        coeff * ratio_scale
    } else {
        (coeff / w_div) * w_scale
    };
    (c_scaled / w0) * w_norm
}

#[inline]
fn span_shift_finite(ctrlpts: &[f64], first_cp: usize, count: usize, dim: usize) -> bool {
    let cp0 = &ctrlpts[first_cp * dim..(first_cp + 1) * dim];
    for j in 1..count {
        let off = (first_cp + j) * dim;
        let cp = &ctrlpts[off..off + dim];
        for d in 0..dim {
            if !(cp[d] - cp0[d]).is_finite() {
                return false;
            }
        }
    }
    true
}

#[inline]
pub(super) fn scale_w(w: f64, divisor: f64) -> f64 {
    if divisor == 1.0 {
        w
    } else {
        w / divisor
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_curve_point_vjp(
    curve: &NurbsCurve,
    u: f64,
    grad_c: &[f64],
    scratch: &mut DersBasisScratch,
    nders: &mut [f64],
    hint: &mut usize,
    grad_ctrlpts: &mut [f64],
    grad_weights: Option<&mut [f64]>,
) -> Result<f64, NurbsError> {
    let p = curve.degree();
    let p1 = p + 1;
    let dim = curve.dim();
    let n = curve.num_ctrlpts() - 1;
    let knots = curve.knots();
    let ctrlpts = curve.ctrlpts();

    let span = find_span_from_hint(n, p, u, knots, *hint);
    *hint = span;
    let scale_h = ders_basis_funs_rescaled_with_scratch(span, u, p, 1, knots, nders, scratch);
    let first = span - p;
    let n0 = &nders[0..p1];
    let n1 = &nders[p1..2 * p1];
    let shift = scale_h != 1.0 && span_shift_finite(ctrlpts, first, p1, dim);
    let cp0 = &ctrlpts[first * dim..(first + 1) * dim];

    match curve.weights() {
        None => {
            let mut du_acc = 0.0_f64;
            for (d, &gd) in grad_c.iter().enumerate() {
                let mut c1_d = 0.0_f64;
                let base_d = if shift { cp0[d] } else { 0.0 };
                for j in 0..p1 {
                    let cp_idx = (first + j) * dim + d;
                    if n1[j] != 0.0 {
                        c1_d += n1[j] * (ctrlpts[cp_idx] - base_d);
                    }
                    if n0[j] != 0.0 {
                        grad_ctrlpts[cp_idx] += n0[j] * gd;
                    }
                }
                du_acc += gd * c1_d;
            }
            Ok(div_pow_k(du_acc, scale_h, 1))
        }
        Some(weights) => {
            let w_div = active_curve_weight_divisor(n0, weights, first)
                .ok_or(NurbsError::ZeroRationalDenominator { u })?;
            let mut w0 = 0.0_f64;
            for (j, &nb0) in n0.iter().enumerate() {
                if nb0 == 0.0 {
                    continue;
                }
                w0 += nb0 * scale_w(weights[first + j], w_div);
            }
            if !w0.is_finite() || w0 == 0.0 {
                return Err(NurbsError::ZeroRationalDenominator { u });
            }

            let mut c_pt = vec![0.0_f64; dim];
            for (d, c_d) in c_pt.iter_mut().enumerate() {
                let base_d = if shift { cp0[d] } else { 0.0 };
                let mut a0_d = 0.0_f64;
                for (j, &nb0) in n0.iter().enumerate() {
                    if nb0 == 0.0 {
                        continue;
                    }
                    let idx = first + j;
                    let wj = scale_w(weights[idx], w_div);
                    let p_d = ctrlpts[idx * dim + d] - base_d;
                    a0_d += (nb0 * wj) * p_d;
                }
                *c_d = a0_d / w0;
            }

            let mut du_acc = 0.0_f64;
            let mut gw_opt = grad_weights;
            for j in 0..p1 {
                let idx = first + j;
                let base = idx * dim;
                let nb0 = n0[j];
                let nb1 = n1[j];
                if nb0 == 0.0 && nb1 == 0.0 {
                    continue;
                }
                let w_raw = weights[idx];
                if nb0 != 0.0 {
                    let rj = safe_rat_weighted_term(nb0, w_raw, w_div, w0);
                    for (d, &gd) in grad_c.iter().enumerate() {
                        grad_ctrlpts[base + d] += rj * gd;
                    }
                }
                let mut g_dot_diff = 0.0_f64;
                for (d, &gd) in grad_c.iter().enumerate() {
                    if gd == 0.0 {
                        continue;
                    }
                    let base_d = if shift { cp0[d] } else { 0.0 };
                    let diff_d = (ctrlpts[base + d] - base_d) - c_pt[d];
                    g_dot_diff += gd * diff_d;
                }
                if g_dot_diff != 0.0 {
                    if nb1 != 0.0 {
                        du_acc += safe_rat_weighted_term(nb1 * g_dot_diff, w_raw, w_div, w0);
                    }
                    if nb0 != 0.0 {
                        if let Some(gw) = gw_opt.as_deref_mut() {
                            let num = nb0 * g_dot_diff;
                            gw[idx] += scale_w(num / w0, w_div);
                        }
                    }
                }
            }

            Ok(div_pow_k(du_acc, scale_h, 1))
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_curve_ders1_ctrl_vjp(
    curve: &NurbsCurve,
    u: f64,
    side: Side,
    grad_c0: &[f64],
    grad_c1: &[f64],
    scratch: &mut DersBasisScratch,
    nders: &mut [f64],
    hint: &mut usize,
    grad_ctrlpts: &mut [f64],
    grad_weights: Option<&mut [f64]>,
) -> Result<(), NurbsError> {
    let p = curve.degree();
    let p1 = p + 1;
    let dim = curve.dim();
    let n = curve.num_ctrlpts() - 1;
    let knots = curve.knots();
    let ctrlpts = curve.ctrlpts();

    let span = match side {
        Side::Right => find_span_from_hint(n, p, u, knots, *hint),
        Side::Left => find_span_side(n, p, u, knots, Side::Left)?,
    };
    *hint = span;
    let scale_h = ders_basis_funs_rescaled_with_scratch(span, u, p, 1, knots, nders, scratch);
    let first = span - p;
    let n0 = &nders[0..p1];
    let n1 = &nders[p1..2 * p1];
    let has_c1 = grad_c1.iter().any(|&v| v != 0.0);
    let shift = scale_h != 1.0 && span_shift_finite(ctrlpts, first, p1, dim);
    let cp0 = &ctrlpts[first * dim..(first + 1) * dim];

    match curve.weights() {
        None => {
            for j in 0..p1 {
                let base = (first + j) * dim;
                let nb0 = n0[j];
                let nb1 = n1[j];
                for d in 0..dim {
                    let mut contrib = 0.0_f64;
                    if nb0 != 0.0 && grad_c0[d] != 0.0 {
                        contrib += nb0 * grad_c0[d];
                    }
                    if nb1 != 0.0 && grad_c1[d] != 0.0 {
                        contrib += nb1 * div_pow_k(grad_c1[d], scale_h, 1);
                    }
                    grad_ctrlpts[base + d] += contrib;
                }
            }
            Ok(())
        }
        Some(weights) => {
            let w_div = active_curve_weight_divisor(n0, weights, first)
                .ok_or(NurbsError::ZeroRationalDenominator { u })?;
            let mut w0 = 0.0_f64;
            let mut w1 = 0.0_f64;
            for j in 0..p1 {
                let wj = scale_w(weights[first + j], w_div);
                if n0[j] != 0.0 {
                    w0 += n0[j] * wj;
                }
                if has_c1 && n1[j] != 0.0 {
                    w1 += n1[j] * wj;
                }
            }
            if !w0.is_finite() || w0 == 0.0 {
                return Err(NurbsError::ZeroRationalDenominator { u });
            }
            let inv_w0 = 1.0 / w0;
            let use_inv = inv_w0.is_finite();
            let w1_inv = if has_c1 {
                if use_inv { w1 * inv_w0 } else { w1 / w0 }
            } else {
                0.0
            };

            let mut bar_a0 = vec![0.0_f64; dim];
            let mut bar_a1 = vec![0.0_f64; dim];
            let mut bar_w0 = 0.0_f64;
            let mut bar_w1 = 0.0_f64;

            for d in 0..dim {
                let base_d = if shift { cp0[d] } else { 0.0 };
                let mut a0_d = 0.0_f64;
                let mut a1_d = 0.0_f64;
                for j in 0..p1 {
                    let idx = first + j;
                    let wj = scale_w(weights[idx], w_div);
                    let p_d = ctrlpts[idx * dim + d] - base_d;
                    if n0[j] != 0.0 {
                        a0_d += (n0[j] * wj) * p_d;
                    }
                    if has_c1 && n1[j] != 0.0 {
                        a1_d += (n1[j] * wj) * p_d;
                    }
                }
                let c0_d = if use_inv { a0_d * inv_w0 } else { a0_d / w0 };
                let g1 = if grad_c1[d] != 0.0 {
                    div_pow_k(grad_c1[d], scale_h, 1)
                } else {
                    0.0
                };
                let g0_eff = if g1 != 0.0 {
                    grad_c0[d] - w1_inv * g1
                } else {
                    grad_c0[d]
                };
                bar_a1[d] = if g1 != 0.0 {
                    if use_inv { g1 * inv_w0 } else { g1 / w0 }
                } else {
                    0.0
                };
                bar_a0[d] = if g0_eff != 0.0 {
                    if use_inv { g0_eff * inv_w0 } else { g0_eff / w0 }
                } else {
                    0.0
                };
                if g1 != 0.0 {
                    let c1_d = if use_inv {
                        (a1_d - w1 * c0_d) * inv_w0
                    } else {
                        (a1_d - w1 * c0_d) / w0
                    };
                    bar_w1 -= if use_inv {
                        (g1 * c0_d) * inv_w0
                    } else {
                        (g1 * c0_d) / w0
                    };
                    bar_w0 -= if use_inv {
                        (g0_eff * c0_d + g1 * c1_d) * inv_w0
                    } else {
                        (g0_eff * c0_d + g1 * c1_d) / w0
                    };
                } else if g0_eff != 0.0 {
                    bar_w0 -= if use_inv {
                        (g0_eff * c0_d) * inv_w0
                    } else {
                        (g0_eff * c0_d) / w0
                    };
                }
            }

            let mut gw_opt = grad_weights;
            for j in 0..p1 {
                let idx = first + j;
                let base = idx * dim;
                let w_raw = weights[idx];
                let wj = scale_w(w_raw, w_div);
                let nb0 = n0[j];
                let nb1 = n1[j];
                let mut dot0 = 0.0_f64;
                let mut dot1 = 0.0_f64;
                for d in 0..dim {
                    let ba0 = bar_a0[d];
                    let ba1 = bar_a1[d];
                    let base_d = if shift { cp0[d] } else { 0.0 };
                    let pd = ctrlpts[base + d] - base_d;
                    let mut gc = 0.0_f64;
                    if nb0 != 0.0 && ba0 != 0.0 {
                        gc += nb0 * ba0;
                    }
                    if nb1 != 0.0 && ba1 != 0.0 {
                        gc += nb1 * ba1;
                    }
                    if gc != 0.0 {
                        grad_ctrlpts[base + d] += wj * gc;
                    }
                    if ba0 != 0.0 {
                        dot0 += ba0 * pd;
                    }
                    if ba1 != 0.0 {
                        dot1 += ba1 * pd;
                    }
                }
                if let Some(gw) = gw_opt.as_deref_mut() {
                    let mut contrib = 0.0_f64;
                    if nb0 != 0.0 {
                        contrib += nb0 * (dot0 + bar_w0);
                    }
                    if has_c1 && nb1 != 0.0 {
                        contrib += nb1 * (dot1 + bar_w1);
                    }
                    gw[idx] += scale_w(contrib, w_div);
                }
            }
            Ok(())
        }
    }
}

/// Compute reverse-mode (VJP) sensitivities of curve evaluation at `params`.
///
/// Propagates upstream cotangents `grad_out` (flat row-major, length `params.len() * curve.dim()`)
/// back to parameter gradients `grad_u`, control-point gradients `grad_ctrlpts`,
/// and optional rational weight gradients `grad_weights`.
///
/// ```rust
/// use rtgeomdl_core::{curve_eval_vjp, generate_uniform, NurbsCurve, NurbsError};
///
/// fn main() -> Result<(), NurbsError> {
///     let knots = generate_uniform(2, 3)?;
///     let curve = NurbsCurve::from_points(2, &[[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]], knots, None)?;
///     let vjp = curve_eval_vjp(&curve, &[0.5], &[0.0, 1.0])?;
///     assert!((vjp.grad_u[0]).abs() < 1e-12);
///     Ok(())
/// }
/// ```
pub fn curve_eval_vjp(
    curve: &NurbsCurve,
    params: &[f64],
    grad_out: &[f64],
) -> Result<CurveEvalVjp, NurbsError> {
    let m = params.len();
    let dim = curve.dim();
    let num_ctrlpts = curve.num_ctrlpts();
    let expected = checked_product_2(m, dim, "curve_eval_vjp output size overflows usize")?;
    if grad_out.len() != expected {
        return Err(NurbsError::OutputBufferMismatch {
            expected,
            actual: grad_out.len(),
        });
    }
    validate_curve_domain_params(curve, params)?;
    validate_finite_slice(grad_out, "grad_out")?;

    let is_rat = curve.is_rational();
    if m == 0 {
        return Ok(CurveEvalVjp {
            grad_u: Vec::new(),
            grad_ctrlpts: vec![0.0; num_ctrlpts * dim],
            grad_weights: is_rat.then(|| vec![0.0; num_ctrlpts]),
        });
    }

    let p = curve.degree();
    let p1 = p + 1;
    let work = curve_vjp_work_per_item(curve, 0);

    let partials = try_map_range_chunks(m, work, |start, end| {
        let count = end - start;
        let mut grad_u = vec![0.0_f64; count];
        let mut grad_p = vec![0.0_f64; num_ctrlpts * dim];
        let mut grad_w = is_rat.then(|| vec![0.0_f64; num_ctrlpts]);
        let mut scratch = DersBasisScratch::new(p);
        let mut nders = vec![0.0_f64; 2 * p1];
        let mut hint = p;

        for (local, gu_slot) in grad_u.iter_mut().enumerate() {
            let idx = start + local;
            let gc = &grad_out[idx * dim..(idx + 1) * dim];
            *gu_slot = accumulate_curve_point_vjp(
                curve,
                params[idx],
                gc,
                &mut scratch,
                &mut nders,
                &mut hint,
                &mut grad_p,
                grad_w.as_deref_mut(),
            )?;
        }
        Ok((grad_u, grad_p, grad_w))
    })?;

    let mut grad_u = Vec::with_capacity(m);
    let mut grad_ctrlpts = vec![0.0_f64; num_ctrlpts * dim];
    let mut grad_weights = is_rat.then(|| vec![0.0_f64; num_ctrlpts]);

    for (gu, gp, gw) in partials {
        grad_u.extend_from_slice(&gu);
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
    validate_finite_slice(&grad_ctrlpts, "grad_ctrlpts")?;
    if let Some(ref gw) = grad_weights {
        validate_finite_slice(gw, "grad_weights")?;
    }

    Ok(CurveEvalVjp {
        grad_u,
        grad_ctrlpts,
        grad_weights,
    })
}

/// Compute forward-mode (JVP) directional derivatives of curve evaluation at `params`.
///
/// Returns flat row-major output tangents of length `params.len() * curve.dim()`.
pub fn curve_eval_jvp(
    curve: &NurbsCurve,
    params: &[f64],
    tan_u: Option<&[f64]>,
    tan_ctrlpts: Option<&[f64]>,
    tan_weights: Option<&[f64]>,
) -> Result<Vec<f64>, NurbsError> {
    let m = params.len();
    let dim = curve.dim();
    let num_ctrlpts = curve.num_ctrlpts();
    let out_len = checked_product_2(m, dim, "curve_eval_jvp output size overflows usize")?;
    validate_curve_domain_params(curve, params)?;
    if let Some(tu) = tan_u {
        if tu.len() != m {
            return Err(NurbsError::OutputBufferMismatch {
                expected: m,
                actual: tu.len(),
            });
        }
        validate_finite_slice(tu, "tan_u")?;
    }
    validate_tangent_inputs(
        num_ctrlpts * dim,
        curve.is_rational().then_some(num_ctrlpts),
        tan_ctrlpts,
        tan_weights,
    )?;

    if m == 0 {
        return Ok(Vec::new());
    }

    let p = curve.degree();
    let p1 = p + 1;
    let n = num_ctrlpts - 1;
    let knots = curve.knots();
    let ctrlpts = curve.ctrlpts();
    let weights = curve.weights();
    let work = curve_vjp_work_per_item(curve, 0);

    let chunks = try_map_range_chunks(m, work, |start, end| {
        let count = end - start;
        let mut out = vec![0.0_f64; count * dim];
        let mut scratch = DersBasisScratch::new(p);
        let mut nders = vec![0.0_f64; 2 * p1];
        let mut hint = p;

        for local in 0..count {
            let idx = start + local;
            let u = params[idx];
            let du = tan_u.map_or(0.0, |t| t[idx]);
            let span = find_span_from_hint(n, p, u, knots, hint);
            hint = span;
            let scale_h =
                ders_basis_funs_rescaled_with_scratch(span, u, p, 1, knots, &mut nders, &mut scratch);
            let first = span - p;
            let n0 = &nders[0..p1];
            let n1 = &nders[p1..2 * p1];
            let shift = scale_h != 1.0 && span_shift_finite(ctrlpts, first, p1, dim);
            let cp0 = &ctrlpts[first * dim..(first + 1) * dim];
            let slot = &mut out[local * dim..(local + 1) * dim];

            match weights {
                None => {
                    for (d, dst) in slot.iter_mut().enumerate() {
                        let base_d = if shift { cp0[d] } else { 0.0 };
                        let mut c1_d = 0.0_f64;
                        let mut dp_d = 0.0_f64;
                        for j in 0..p1 {
                            let cp_off = (first + j) * dim + d;
                            if du != 0.0 && n1[j] != 0.0 {
                                c1_d += n1[j] * (ctrlpts[cp_off] - base_d);
                            }
                            if let Some(tp) = tan_ctrlpts {
                                if n0[j] != 0.0 {
                                    dp_d += n0[j] * tp[cp_off];
                                }
                            }
                        }
                        *dst = div_pow_k(c1_d * du, scale_h, 1) + dp_d;
                    }
                }
                Some(ws) => {
                    let w_div = active_curve_weight_divisor(n0, ws, first)
                        .ok_or(NurbsError::ZeroRationalDenominator { u })?;
                    let mut w0 = 0.0_f64;
                    let mut dw0 = 0.0_f64;
                    for (j, &nb0) in n0.iter().enumerate() {
                        if nb0 == 0.0 {
                            continue;
                        }
                        let cidx = first + j;
                        let wj = scale_w(ws[cidx], w_div);
                        w0 += nb0 * wj;
                        if let Some(tw) = tan_weights {
                            dw0 += nb0 * scale_w(tw[cidx], w_div);
                        }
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
                        for (j, &nb0) in n0.iter().enumerate() {
                            if nb0 == 0.0 {
                                continue;
                            }
                            let cidx = first + j;
                            let cp_off = cidx * dim + d;
                            let wj = scale_w(ws[cidx], w_div);
                            let p_d = ctrlpts[cp_off] - base_d;
                            a0_d += (nb0 * wj) * p_d;
                            if let Some(tp) = tan_ctrlpts {
                                da_d += (nb0 * wj) * tp[cp_off];
                            }
                            if let Some(tw) = tan_weights {
                                da_d += (nb0 * scale_w(tw[cidx], w_div)) * p_d;
                            }
                        }
                        let c_d = if use_inv { a0_d * inv_w0 } else { a0_d / w0 };
                        let mut c1_term = 0.0_f64;
                        if du != 0.0 {
                            for (j, &nb1) in n1.iter().enumerate() {
                                if nb1 == 0.0 {
                                    continue;
                                }
                                let cidx = first + j;
                                let diff_d = (ctrlpts[cidx * dim + d] - base_d) - c_d;
                                if diff_d == 0.0 {
                                    continue;
                                }
                                c1_term += safe_rat_weighted_term(
                                    (nb1 * du) * diff_d,
                                    ws[cidx],
                                    w_div,
                                    w0,
                                );
                            }
                        }
                        let dc_pw = if use_inv {
                            (da_d - dw0 * c_d) * inv_w0
                        } else {
                            (da_d - dw0 * c_d) / w0
                        };
                        *dst = div_pow_k(c1_term, scale_h, 1) + dc_pw;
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

/// Compute reverse-mode (VJP) sensitivities of curve derivatives `0..=order` at `params`.
///
/// Supports arbitrary derivative orders `order >= 0`, including `order > curve.degree()`
/// on rational curves via the exact reverse Leibniz quotient recurrence.
/// `grad_out` has flat layout `[m][k][d]` with length `params.len() * (order + 1) * curve.dim()`.
pub fn curve_eval_ders_vjp(
    curve: &NurbsCurve,
    params: &[f64],
    order: usize,
    grad_out: &[f64],
) -> Result<CurveEvalVjp, NurbsError> {
    if order == 0 {
        return curve_eval_vjp(curve, params, grad_out);
    }
    if order >= MAX_DERIV_ORDER {
        return Err(NurbsError::InvalidRange {
            reason: "derivative order exceeds maximum supported order for VJP",
        });
    }

    let m = params.len();
    let dim = curve.dim();
    let num_ctrlpts = curve.num_ctrlpts();
    let order1 = order + 1;
    let stride = checked_product_2(order1, dim, "curve_eval_ders_vjp stride overflows usize")?;
    let expected = checked_product_2(m, stride, "curve_eval_ders_vjp buffer overflows usize")?;
    if grad_out.len() != expected {
        return Err(NurbsError::OutputBufferMismatch {
            expected,
            actual: grad_out.len(),
        });
    }
    validate_curve_domain_params(curve, params)?;
    validate_finite_slice(grad_out, "grad_out")?;

    let is_rat = curve.is_rational();
    if m == 0 {
        return Ok(CurveEvalVjp {
            grad_u: Vec::new(),
            grad_ctrlpts: vec![0.0; num_ctrlpts * dim],
            grad_weights: is_rat.then(|| vec![0.0; num_ctrlpts]),
        });
    }

    let p = curve.degree();
    let p1 = p + 1;
    let n = num_ctrlpts - 1;
    let du_eval = (order + 1).min(p);
    let du_vjp = order.min(p);
    let knots = curve.knots();
    let ctrlpts = curve.ctrlpts();
    let weights = curve.weights();
    let work = curve_vjp_work_per_item(curve, order);

    let partials = try_map_range_chunks(m, work, |start, end| {
        let count = end - start;
        let mut grad_u = vec![0.0_f64; count];
        let mut grad_p = vec![0.0_f64; num_ctrlpts * dim];
        let mut grad_w = is_rat.then(|| vec![0.0_f64; num_ctrlpts]);
        let mut scratch = DersBasisScratch::new(p);
        let mut nders = vec![0.0_f64; (du_eval + 1) * p1];
        let mut hint = p;

        let mut ad = vec![0.0_f64; (order + 2) * dim];
        let mut wd = vec![0.0_f64; order + 2];
        let mut cd = vec![0.0_f64; (order + 2) * dim];
        let mut bar_c = vec![0.0_f64; order1 * dim];
        let mut bar_a = vec![0.0_f64; (du_vjp + 1) * dim];
        let mut bar_w = vec![0.0_f64; du_vjp + 1];

        for (local, gu_slot) in grad_u.iter_mut().enumerate() {
            let idx = start + local;
            let u = params[idx];
            let g_sample = &grad_out[idx * stride..(idx + 1) * stride];
            let span = find_span_from_hint(n, p, u, knots, hint);
            hint = span;
            let h_scale = ders_basis_funs_rescaled_with_scratch(
                span,
                u,
                p,
                du_eval,
                knots,
                &mut nders,
                &mut scratch,
            );
            let first = span - p;
            let shift = h_scale != 1.0 && span_shift_finite(ctrlpts, first, p1, dim);
            let cp0 = &ctrlpts[first * dim..(first + 1) * dim];

            for k in 0..=order {
                let dst = &mut bar_c[k * dim..(k + 1) * dim];
                let src = &g_sample[k * dim..(k + 1) * dim];
                for d in 0..dim {
                    dst[d] = div_pow_k(src[d], h_scale, k);
                }
            }

            match weights {
                None => {
                    let mut gu_tau = 0.0_f64;
                    for k in 0..=du_vjp {
                        let gk = &bar_c[k * dim..(k + 1) * dim];
                        let src_k = &g_sample[k * dim..(k + 1) * dim];
                        let nk = &nders[k * p1..(k + 1) * p1];
                        for (j, &nb) in nk.iter().enumerate() {
                            if nb == 0.0 {
                                continue;
                            }
                            let base = (first + j) * dim;
                            for (d, &gd) in gk.iter().enumerate() {
                                if gd != 0.0 {
                                    grad_p[base + d] += nb * gd;
                                }
                            }
                        }
                        if k < du_eval {
                            let nk1 = &nders[(k + 1) * p1..(k + 2) * p1];
                            for (d, &gd_raw) in src_k.iter().enumerate() {
                                if gd_raw == 0.0 {
                                    continue;
                                }
                                let base_d = if shift { cp0[d] } else { 0.0 };
                                let mut ck1_d = 0.0_f64;
                                for (j, &nb1) in nk1.iter().enumerate() {
                                    if nb1 != 0.0 {
                                        ck1_d += nb1 * (ctrlpts[(first + j) * dim + d] - base_d);
                                    }
                                }
                                gu_tau += div_pow_k(gd_raw * ck1_d, h_scale, k + 1);
                            }
                        }
                    }
                    *gu_slot = gu_tau;
                }
                Some(ws) => {
                    let w_div = active_curve_weight_divisor(&nders[0..p1], ws, first)
                        .ok_or(NurbsError::ZeroRationalDenominator { u })?;
                    ad.fill(0.0);
                    wd.fill(0.0);
                    for k in 0..=du_eval {
                        let nk = &nders[k * p1..(k + 1) * p1];
                        let mut wk = 0.0_f64;
                        let ad_row = &mut ad[k * dim..(k + 1) * dim];
                        for (j, &nb) in nk.iter().enumerate() {
                            if nb == 0.0 {
                                continue;
                            }
                            let cidx = first + j;
                            let nw = nb * scale_w(ws[cidx], w_div);
                            wk += nw;
                            let cp = &ctrlpts[cidx * dim..(cidx + 1) * dim];
                            for d in 0..dim {
                                let base_d = if shift { cp0[d] } else { 0.0 };
                                ad_row[d] += nw * (cp[d] - base_d);
                            }
                        }
                        wd[k] = wk;
                    }

                    rat_deriv_quotient_1d_unchecked(&ad, &wd, dim, order + 1, u, &mut cd)?;
                    let inv_w0 = 1.0 / wd[0];
                    let use_inv = inv_w0.is_finite();

                    let mut gu_tau = 0.0_f64;
                    for k in 0..=order {
                        let src_k = &g_sample[k * dim..(k + 1) * dim];
                        let ck1 = &cd[(k + 1) * dim..(k + 2) * dim];
                        for (&gd_raw, &c1d) in src_k.iter().zip(ck1.iter()) {
                            if gd_raw != 0.0 {
                                gu_tau += div_pow_k(gd_raw * c1d, h_scale, k + 1);
                            }
                        }
                    }
                    *gu_slot = gu_tau;

                    bar_a.fill(0.0);
                    bar_w.fill(0.0);

                    for k in (0..=order).rev() {
                        let ck_off = k * dim;
                        let mut dot_k = 0.0_f64;
                        for d in 0..dim {
                            let bc_d = bar_c[ck_off + d];
                            if k <= du_vjp {
                                bar_a[ck_off + d] += if use_inv {
                                    bc_d * inv_w0
                                } else {
                                    bc_d / wd[0]
                                };
                            }
                            dot_k += bc_d * cd[ck_off + d];
                        }
                        bar_w[0] -= if use_inv { dot_k * inv_w0 } else { dot_k / wd[0] };

                        let i_max = k.min(du_vjp);
                        for i in 1..=i_max {
                            let binom = binomial(k, i);
                            let prev_off = (k - i) * dim;
                            let mut dot_ki = 0.0_f64;
                            let scale = if use_inv {
                                binom * wd[i] * inv_w0
                            } else {
                                (binom * wd[i]) / wd[0]
                            };
                            for d in 0..dim {
                                let bc_d = bar_c[ck_off + d];
                                dot_ki += bc_d * cd[prev_off + d];
                                bar_c[prev_off + d] -= scale * bc_d;
                            }
                            bar_w[i] -= if use_inv {
                                (binom * inv_w0) * dot_ki
                            } else {
                                (binom * dot_ki) / wd[0]
                            };
                        }
                    }

                    let gw = grad_w.as_deref_mut().unwrap();
                    for j in 0..p1 {
                        let cidx = first + j;
                        let base = cidx * dim;
                        let wj = scale_w(ws[cidx], w_div);
                        let mut gw_acc = 0.0_f64;
                        for k in 0..=du_vjp {
                            let nb = nders[k * p1 + j];
                            if nb == 0.0 {
                                continue;
                            }
                            let ba_row = &bar_a[k * dim..(k + 1) * dim];
                            let mut dot_ap = 0.0_f64;
                            for (d, &ba_d) in ba_row.iter().enumerate() {
                                if ba_d == 0.0 {
                                    continue;
                                }
                                let base_d = if shift { cp0[d] } else { 0.0 };
                                grad_p[base + d] += (wj * nb) * ba_d;
                                dot_ap += ba_d * (ctrlpts[base + d] - base_d);
                            }
                            gw_acc += nb * (dot_ap + bar_w[k]);
                        }
                        gw[cidx] += scale_w(gw_acc, w_div);
                    }
                }
            }
        }
        Ok((grad_u, grad_p, grad_w))
    })?;

    let mut grad_u = Vec::with_capacity(m);
    let mut grad_ctrlpts = vec![0.0_f64; num_ctrlpts * dim];
    let mut grad_weights = is_rat.then(|| vec![0.0_f64; num_ctrlpts]);

    for (gu, gp, gw) in partials {
        grad_u.extend_from_slice(&gu);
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
    validate_finite_slice(&grad_ctrlpts, "grad_ctrlpts")?;
    if let Some(ref gw) = grad_weights {
        validate_finite_slice(gw, "grad_weights")?;
    }

    Ok(CurveEvalVjp {
        grad_u,
        grad_ctrlpts,
        grad_weights,
    })
}

/// Compute forward-mode (JVP) directional derivatives of curve derivatives `0..=order`.
///
/// Returns flat layout `[m][k][d]` of length `params.len() * (order + 1) * curve.dim()`.
pub fn curve_eval_ders_jvp(
    curve: &NurbsCurve,
    params: &[f64],
    order: usize,
    tan_u: Option<&[f64]>,
    tan_ctrlpts: Option<&[f64]>,
    tan_weights: Option<&[f64]>,
) -> Result<Vec<f64>, NurbsError> {
    if order == 0 {
        return curve_eval_jvp(curve, params, tan_u, tan_ctrlpts, tan_weights);
    }
    if order >= MAX_DERIV_ORDER {
        return Err(NurbsError::InvalidRange {
            reason: "derivative order exceeds maximum supported order for JVP",
        });
    }

    let m = params.len();
    let dim = curve.dim();
    let num_ctrlpts = curve.num_ctrlpts();
    let order1 = order + 1;
    let stride = checked_product_2(order1, dim, "curve_eval_ders_jvp stride overflows usize")?;
    let out_len = checked_product_2(m, stride, "curve_eval_ders_jvp buffer overflows usize")?;
    validate_curve_domain_params(curve, params)?;
    if let Some(tu) = tan_u {
        if tu.len() != m {
            return Err(NurbsError::OutputBufferMismatch {
                expected: m,
                actual: tu.len(),
            });
        }
        validate_finite_slice(tu, "tan_u")?;
    }
    validate_tangent_inputs(
        num_ctrlpts * dim,
        curve.is_rational().then_some(num_ctrlpts),
        tan_ctrlpts,
        tan_weights,
    )?;

    if m == 0 {
        return Ok(Vec::new());
    }

    let p = curve.degree();
    let p1 = p + 1;
    let n = num_ctrlpts - 1;
    let du_eval = (order + 1).min(p);
    let du_vjp = order.min(p);
    let knots = curve.knots();
    let ctrlpts = curve.ctrlpts();
    let weights = curve.weights();
    let work = curve_vjp_work_per_item(curve, order);

    let chunks = try_map_range_chunks(m, work, |start, end| {
        let count = end - start;
        let mut out = vec![0.0_f64; count * stride];
        let mut scratch = DersBasisScratch::new(p);
        let mut nders = vec![0.0_f64; (du_eval + 1) * p1];
        let mut hint = p;

        let mut ad = vec![0.0_f64; (order + 2) * dim];
        let mut wd = vec![0.0_f64; order + 2];
        let mut dad = vec![0.0_f64; (du_vjp + 1) * dim];
        let mut dwd = vec![0.0_f64; du_vjp + 1];
        let mut cd = vec![0.0_f64; (order + 2) * dim];
        let mut dcd = vec![0.0_f64; order1 * dim];

        for local in 0..count {
            let idx = start + local;
            let u = params[idx];
            let du = tan_u.map_or(0.0, |t| t[idx]);
            let span = find_span_from_hint(n, p, u, knots, hint);
            hint = span;
            let h_scale = ders_basis_funs_rescaled_with_scratch(
                span,
                u,
                p,
                du_eval,
                knots,
                &mut nders,
                &mut scratch,
            );
            let first = span - p;
            let shift = h_scale != 1.0 && span_shift_finite(ctrlpts, first, p1, dim);
            let cp0 = &ctrlpts[first * dim..(first + 1) * dim];
            let slot = &mut out[local * stride..(local + 1) * stride];

            match weights {
                None => {
                    for k in 0..=du_vjp {
                        let nk = &nders[k * p1..(k + 1) * p1];
                        let out_k = &mut slot[k * dim..(k + 1) * dim];
                        if let Some(tp) = tan_ctrlpts {
                            for (j, &nb) in nk.iter().enumerate() {
                                if nb == 0.0 {
                                    continue;
                                }
                                let base = (first + j) * dim;
                                for (d, dst) in out_k.iter_mut().enumerate() {
                                    *dst += nb * tp[base + d];
                                }
                            }
                            if h_scale != 1.0 && k > 0 {
                                for dst in out_k.iter_mut() {
                                    *dst = div_pow_k(*dst, h_scale, k);
                                }
                            }
                        }
                        if du != 0.0 && k < du_eval {
                            let nk1 = &nders[(k + 1) * p1..(k + 2) * p1];
                            for (d, dst) in out_k.iter_mut().enumerate() {
                                let base_d = if shift { cp0[d] } else { 0.0 };
                                let mut ck1_d = 0.0_f64;
                                for (j, &nb1) in nk1.iter().enumerate() {
                                    if nb1 != 0.0 {
                                        ck1_d += nb1 * (ctrlpts[(first + j) * dim + d] - base_d);
                                    }
                                }
                                *dst += div_pow_k(du * ck1_d, h_scale, k + 1);
                            }
                        }
                    }
                }
                Some(ws) => {
                    let w_div = active_curve_weight_divisor(&nders[0..p1], ws, first)
                        .ok_or(NurbsError::ZeroRationalDenominator { u })?;
                    ad.fill(0.0);
                    wd.fill(0.0);
                    dad.fill(0.0);
                    dwd.fill(0.0);
                    for k in 0..=du_eval {
                        let nk = &nders[k * p1..(k + 1) * p1];
                        let mut wk = 0.0_f64;
                        let ad_row = &mut ad[k * dim..(k + 1) * dim];
                        for (j, &nb) in nk.iter().enumerate() {
                            if nb == 0.0 {
                                continue;
                            }
                            let cidx = first + j;
                            let wj = scale_w(ws[cidx], w_div);
                            let nw = nb * wj;
                            wk += nw;
                            let base = cidx * dim;
                            for d in 0..dim {
                                let base_d = if shift { cp0[d] } else { 0.0 };
                                ad_row[d] += nw * (ctrlpts[base + d] - base_d);
                            }
                            if k <= du_vjp {
                                if let Some(tp) = tan_ctrlpts {
                                    let dad_row = &mut dad[k * dim..(k + 1) * dim];
                                    for (d, dst) in dad_row.iter_mut().enumerate() {
                                        *dst += nw * tp[base + d];
                                    }
                                }
                                if let Some(tw) = tan_weights {
                                    let twj = scale_w(tw[cidx], w_div);
                                    dwd[k] += nb * twj;
                                    let dad_row = &mut dad[k * dim..(k + 1) * dim];
                                    for d in 0..dim {
                                        let base_d = if shift { cp0[d] } else { 0.0 };
                                        dad_row[d] += (nb * twj) * (ctrlpts[base + d] - base_d);
                                    }
                                }
                            }
                        }
                        wd[k] = wk;
                    }

                    rat_deriv_quotient_1d_unchecked(&ad, &wd, dim, order + 1, u, &mut cd)?;
                    let inv_w0 = 1.0 / wd[0];
                    let use_inv = inv_w0.is_finite();
                    dcd.fill(0.0);

                    for k in 0..=order {
                        let ck_off = k * dim;
                        for d in 0..dim {
                            let mut val = if k <= du_vjp { dad[ck_off + d] } else { 0.0 };
                            val -= dwd[0] * cd[ck_off + d];
                            let i_max = k.min(du_vjp);
                            for i in 1..=i_max {
                                let binom = binomial(k, i);
                                let prev_off = (k - i) * dim;
                                val -= binom
                                    * (dwd[i] * cd[prev_off + d] + wd[i] * dcd[prev_off + d]);
                            }
                            let dc_pw = if use_inv { val * inv_w0 } else { val / wd[0] };
                            dcd[ck_off + d] = dc_pw;
                            let term_pw = div_pow_k(dc_pw, h_scale, k);
                            let term_u = if du != 0.0 {
                                div_pow_k(du * cd[(k + 1) * dim + d], h_scale, k + 1)
                            } else {
                                0.0
                            };
                            slot[ck_off + d] = term_pw + term_u;
                        }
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
