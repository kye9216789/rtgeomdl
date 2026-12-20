use super::{checked_product_2, validate_finite_slice, validate_tangent_inputs, CurveEvalVjp};
use crate::basis::{
    ders_basis_funs_with_scratch, find_span_from_hint, DersBasisScratch, MAX_DERIV_ORDER,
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
pub(super) fn local_curve_weight_divisor(weights: &[f64], first: usize, p1: usize) -> f64 {
    let mut w_min = f64::INFINITY;
    let mut w_max = 0.0_f64;
    for &w in &weights[first..first + p1] {
        let a = w.abs();
        if a < w_min {
            w_min = a;
        }
        if a > w_max {
            w_max = a;
        }
    }
    if w_min >= 1e-30 && w_max <= 1e30 {
        1.0
    } else {
        pow2_max_scale(w_max)
    }
}

#[inline]
pub(super) fn scale_w(w: f64, divisor: f64) -> f64 {
    if divisor == 1.0 {
        w
    } else {
        w / divisor
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_ders_basis_rescaled(
    span: usize,
    u: f64,
    p: usize,
    du_eval: usize,
    knots: &[f64],
    nders: &mut [f64],
    scratch: &mut DersBasisScratch,
    local_knots: &mut [f64],
) -> f64 {
    let u0 = knots[span];
    let h = knots[span + 1] - u0;
    if h.is_finite() && (1e-30..=1e30).contains(&h) {
        ders_basis_funs_with_scratch(span, u, p, du_eval, knots, nders, scratch);
        return 1.0;
    }
    let scale_h = if h.is_finite() && h > 0.0 {
        h
    } else {
        0.5 * knots[span + 1] - 0.5 * u0
    };
    if !scale_h.is_finite() || scale_h <= 0.0 {
        ders_basis_funs_with_scratch(span, u, p, du_eval, knots, nders, scratch);
        return 1.0;
    }
    let base = span - p;
    for (i, slot) in local_knots.iter_mut().enumerate().take(2 * p + 2) {
        let diff = knots[base + i] - u0;
        *slot = if diff.is_finite() {
            diff / scale_h
        } else {
            (0.5 * knots[base + i] - 0.5 * u0) / (0.5 * scale_h)
        };
    }
    let u_diff = u - u0;
    let u_loc = if u_diff.is_finite() {
        u_diff / scale_h
    } else {
        (0.5 * u - 0.5 * u0) / (0.5 * scale_h)
    };
    let u_loc = u_loc.clamp(local_knots[p], local_knots[p + 1]);
    ders_basis_funs_with_scratch(p, u_loc, p, du_eval, &local_knots[..2 * p + 2], nders, scratch);
    scale_h
}

#[inline]
fn div_pow_k(mut val: f64, h: f64, k: usize) -> f64 {
    if h == 1.0 || val == 0.0 {
        return val;
    }
    for _ in 0..k {
        val /= h;
    }
    val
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
    ders_basis_funs_with_scratch(span, u, p, 1, knots, nders, scratch);
    let first = span - p;
    let n0 = &nders[0..p1];
    let n1 = &nders[p1..2 * p1];

    match curve.weights() {
        None => {
            let mut du_acc = 0.0_f64;
            for (d, &gd) in grad_c.iter().enumerate() {
                let mut c1_d = 0.0_f64;
                for j in 0..p1 {
                    let cp_idx = (first + j) * dim + d;
                    c1_d += n1[j] * ctrlpts[cp_idx];
                    grad_ctrlpts[cp_idx] += n0[j] * gd;
                }
                du_acc += gd * c1_d;
            }
            Ok(du_acc)
        }
        Some(weights) => {
            let w_div = local_curve_weight_divisor(weights, first, p1);
            let mut w0 = 0.0_f64;
            let mut w1 = 0.0_f64;
            for j in 0..p1 {
                let wj = scale_w(weights[first + j], w_div);
                w0 += n0[j] * wj;
                w1 += n1[j] * wj;
            }
            if !w0.is_finite() || w0 == 0.0 {
                return Err(NurbsError::ZeroRationalDenominator { u });
            }
            let inv_w0 = 1.0 / w0;
            let use_inv = inv_w0.is_finite();

            let mut du_acc = 0.0_f64;
            let mut g_dot_c = 0.0_f64;
            for (d, &gd) in grad_c.iter().enumerate() {
                let mut a0_d = 0.0_f64;
                let mut a1_d = 0.0_f64;
                for j in 0..p1 {
                    let idx = first + j;
                    let wj = scale_w(weights[idx], w_div);
                    let p_d = ctrlpts[idx * dim + d];
                    a0_d += (n0[j] * wj) * p_d;
                    a1_d += (n1[j] * wj) * p_d;
                }
                let c_d = if use_inv { a0_d * inv_w0 } else { a0_d / w0 };
                let c1_d = if use_inv {
                    (a1_d - w1 * c_d) * inv_w0
                } else {
                    (a1_d - w1 * c_d) / w0
                };
                du_acc += gd * c1_d;
                g_dot_c += gd * c_d;

                for (j, &nb0) in n0.iter().enumerate() {
                    let idx = first + j;
                    let wj = scale_w(weights[idx], w_div);
                    let rj = if use_inv {
                        (nb0 * wj) * inv_w0
                    } else {
                        (nb0 * wj) / w0
                    };
                    grad_ctrlpts[idx * dim + d] += rj * gd;
                }
            }

            if let Some(gw) = grad_weights {
                for (j, &nb0) in n0.iter().enumerate() {
                    let idx = first + j;
                    let base = idx * dim;
                    let mut g_dot_p = 0.0_f64;
                    for (d, &gd) in grad_c.iter().enumerate() {
                        g_dot_p += gd * ctrlpts[base + d];
                    }
                    let num = nb0 * (g_dot_p - g_dot_c);
                    let contrib = if use_inv { num * inv_w0 } else { num / w0 };
                    gw[idx] += scale_w(contrib, w_div);
                }
            }

            Ok(du_acc)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_curve_ders1_ctrl_vjp(
    curve: &NurbsCurve,
    u: f64,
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

    let span = find_span_from_hint(n, p, u, knots, *hint);
    *hint = span;
    ders_basis_funs_with_scratch(span, u, p, 1, knots, nders, scratch);
    let first = span - p;
    let n0 = &nders[0..p1];
    let n1 = &nders[p1..2 * p1];

    match curve.weights() {
        None => {
            for j in 0..p1 {
                let base = (first + j) * dim;
                let nb0 = n0[j];
                let nb1 = n1[j];
                for d in 0..dim {
                    grad_ctrlpts[base + d] += nb0 * grad_c0[d] + nb1 * grad_c1[d];
                }
            }
            Ok(())
        }
        Some(weights) => {
            let w_div = local_curve_weight_divisor(weights, first, p1);
            let mut w0 = 0.0_f64;
            let mut w1 = 0.0_f64;
            for j in 0..p1 {
                let wj = scale_w(weights[first + j], w_div);
                w0 += n0[j] * wj;
                w1 += n1[j] * wj;
            }
            if !w0.is_finite() || w0 == 0.0 {
                return Err(NurbsError::ZeroRationalDenominator { u });
            }
            let inv_w0 = 1.0 / w0;
            let use_inv = inv_w0.is_finite();
            let w1_inv = if use_inv { w1 * inv_w0 } else { w1 / w0 };

            let mut bar_a0 = vec![0.0_f64; dim];
            let mut bar_a1 = vec![0.0_f64; dim];
            let mut bar_w0 = 0.0_f64;
            let mut bar_w1 = 0.0_f64;

            for d in 0..dim {
                let mut a0_d = 0.0_f64;
                let mut a1_d = 0.0_f64;
                for j in 0..p1 {
                    let idx = first + j;
                    let wj = scale_w(weights[idx], w_div);
                    let p_d = ctrlpts[idx * dim + d];
                    a0_d += (n0[j] * wj) * p_d;
                    a1_d += (n1[j] * wj) * p_d;
                }
                let c0_d = if use_inv { a0_d * inv_w0 } else { a0_d / w0 };
                let c1_d = if use_inv {
                    (a1_d - w1 * c0_d) * inv_w0
                } else {
                    (a1_d - w1 * c0_d) / w0
                };
                let g1 = grad_c1[d];
                let g0_eff = grad_c0[d] - w1_inv * g1;
                bar_a1[d] = if use_inv { g1 * inv_w0 } else { g1 / w0 };
                bar_a0[d] = if use_inv { g0_eff * inv_w0 } else { g0_eff / w0 };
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
            }

            let mut gw_opt = grad_weights;
            for j in 0..p1 {
                let idx = first + j;
                let base = idx * dim;
                let wj = scale_w(weights[idx], w_div);
                let nb0 = n0[j];
                let nb1 = n1[j];
                let mut dot0 = 0.0_f64;
                let mut dot1 = 0.0_f64;
                for d in 0..dim {
                    let ba0 = bar_a0[d];
                    let ba1 = bar_a1[d];
                    grad_ctrlpts[base + d] += wj * (nb0 * ba0 + nb1 * ba1);
                    let pd = ctrlpts[base + d];
                    dot0 += ba0 * pd;
                    dot1 += ba1 * pd;
                }
                if let Some(gw) = gw_opt.as_deref_mut() {
                    let contrib = nb0 * (dot0 + bar_w0) + nb1 * (dot1 + bar_w1);
                    gw[idx] += scale_w(contrib, w_div);
                }
            }
            Ok(())
        }
    }
}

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
            ders_basis_funs_with_scratch(span, u, p, 1, knots, &mut nders, &mut scratch);
            let first = span - p;
            let n0 = &nders[0..p1];
            let n1 = &nders[p1..2 * p1];
            let slot = &mut out[local * dim..(local + 1) * dim];

            match weights {
                None => {
                    for (d, dst) in slot.iter_mut().enumerate() {
                        let mut c1_d = 0.0_f64;
                        let mut dp_d = 0.0_f64;
                        for j in 0..p1 {
                            let cp_off = (first + j) * dim + d;
                            if du != 0.0 {
                                c1_d += n1[j] * ctrlpts[cp_off];
                            }
                            if let Some(tp) = tan_ctrlpts {
                                dp_d += n0[j] * tp[cp_off];
                            }
                        }
                        *dst = c1_d * du + dp_d;
                    }
                }
                Some(ws) => {
                    let w_div = local_curve_weight_divisor(ws, first, p1);
                    let mut w0 = 0.0_f64;
                    let mut w1 = 0.0_f64;
                    let mut dw0 = 0.0_f64;
                    for j in 0..p1 {
                        let wj = scale_w(ws[first + j], w_div);
                        w0 += n0[j] * wj;
                        w1 += n1[j] * wj;
                        if let Some(tw) = tan_weights {
                            dw0 += n0[j] * scale_w(tw[first + j], w_div);
                        }
                    }
                    if !w0.is_finite() || w0 == 0.0 {
                        return Err(NurbsError::ZeroRationalDenominator { u });
                    }
                    let inv_w0 = 1.0 / w0;
                    let use_inv = inv_w0.is_finite();
                    for (d, dst) in slot.iter_mut().enumerate() {
                        let mut a0_d = 0.0_f64;
                        let mut a1_d = 0.0_f64;
                        let mut da_d = 0.0_f64;
                        for j in 0..p1 {
                            let cidx = first + j;
                            let cp_off = cidx * dim + d;
                            let wj = scale_w(ws[cidx], w_div);
                            let p_d = ctrlpts[cp_off];
                            a0_d += (n0[j] * wj) * p_d;
                            if du != 0.0 {
                                a1_d += (n1[j] * wj) * p_d;
                            }
                            if let Some(tp) = tan_ctrlpts {
                                da_d += (n0[j] * wj) * tp[cp_off];
                            }
                            if let Some(tw) = tan_weights {
                                da_d += (n0[j] * scale_w(tw[cidx], w_div)) * p_d;
                            }
                        }
                        let c_d = if use_inv { a0_d * inv_w0 } else { a0_d / w0 };
                        let c1_d = if du != 0.0 {
                            if use_inv {
                                (a1_d - w1 * c_d) * inv_w0
                            } else {
                                (a1_d - w1 * c_d) / w0
                            }
                        } else {
                            0.0
                        };
                        let dc_pw = if use_inv {
                            (da_d - dw0 * c_d) * inv_w0
                        } else {
                            (da_d - dw0 * c_d) / w0
                        };
                        *dst = c1_d * du + dc_pw;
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
        let mut local_knots = vec![0.0_f64; 2 * p + 2];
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
            let h_scale = eval_ders_basis_rescaled(
                span,
                u,
                p,
                du_eval,
                knots,
                &mut nders,
                &mut scratch,
                &mut local_knots,
            );
            let first = span - p;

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
                        let nk = &nders[k * p1..(k + 1) * p1];
                        for (j, &nb) in nk.iter().enumerate() {
                            let base = (first + j) * dim;
                            for (d, &gd) in gk.iter().enumerate() {
                                grad_p[base + d] += nb * gd;
                            }
                        }
                        if k < du_eval {
                            let nk1 = &nders[(k + 1) * p1..(k + 2) * p1];
                            for (d, &gd) in gk.iter().enumerate() {
                                if gd == 0.0 {
                                    continue;
                                }
                                let mut ck1_d = 0.0_f64;
                                for (j, &nb1) in nk1.iter().enumerate() {
                                    ck1_d += nb1 * ctrlpts[(first + j) * dim + d];
                                }
                                gu_tau += gd * ck1_d;
                            }
                        }
                    }
                    *gu_slot = if h_scale == 1.0 { gu_tau } else { gu_tau / h_scale };
                }
                Some(ws) => {
                    let w_div = local_curve_weight_divisor(ws, first, p1);
                    ad.fill(0.0);
                    wd.fill(0.0);
                    for k in 0..=du_eval {
                        let nk = &nders[k * p1..(k + 1) * p1];
                        let mut wk = 0.0_f64;
                        let ad_row = &mut ad[k * dim..(k + 1) * dim];
                        for (j, &nb) in nk.iter().enumerate() {
                            let cidx = first + j;
                            let nw = nb * scale_w(ws[cidx], w_div);
                            wk += nw;
                            let cp = &ctrlpts[cidx * dim..(cidx + 1) * dim];
                            for (dst, &coord) in ad_row.iter_mut().zip(cp.iter()) {
                                *dst += nw * coord;
                            }
                        }
                        wd[k] = wk;
                    }

                    rat_deriv_quotient_1d_unchecked(&ad, &wd, dim, order + 1, u, &mut cd)?;
                    let inv_w0 = 1.0 / wd[0];
                    let use_inv = inv_w0.is_finite();

                    let mut gu_tau = 0.0_f64;
                    for k in 0..=order {
                        let gk = &bar_c[k * dim..(k + 1) * dim];
                        let ck1 = &cd[(k + 1) * dim..(k + 2) * dim];
                        for (&gd, &c1d) in gk.iter().zip(ck1.iter()) {
                            if gd != 0.0 {
                                gu_tau += gd * c1d;
                            }
                        }
                    }
                    *gu_slot = if h_scale == 1.0 { gu_tau } else { gu_tau / h_scale };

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
                            let ba_row = &bar_a[k * dim..(k + 1) * dim];
                            let mut dot_ap = 0.0_f64;
                            for (d, &ba_d) in ba_row.iter().enumerate() {
                                grad_p[base + d] += (wj * nb) * ba_d;
                                dot_ap += ba_d * ctrlpts[base + d];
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
        let mut local_knots = vec![0.0_f64; 2 * p + 2];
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
            let h_scale = eval_ders_basis_rescaled(
                span,
                u,
                p,
                du_eval,
                knots,
                &mut nders,
                &mut scratch,
                &mut local_knots,
            );
            let du_tau = if h_scale == 1.0 { du } else { du / h_scale };
            let first = span - p;
            let slot = &mut out[local * stride..(local + 1) * stride];

            match weights {
                None => {
                    for k in 0..=du_vjp {
                        let nk = &nders[k * p1..(k + 1) * p1];
                        let out_k = &mut slot[k * dim..(k + 1) * dim];
                        if let Some(tp) = tan_ctrlpts {
                            for (j, &nb) in nk.iter().enumerate() {
                                let base = (first + j) * dim;
                                for (d, dst) in out_k.iter_mut().enumerate() {
                                    *dst += nb * tp[base + d];
                                }
                            }
                        }
                        if du_tau != 0.0 && k < du_eval {
                            let nk1 = &nders[(k + 1) * p1..(k + 2) * p1];
                            for (j, &nb1_raw) in nk1.iter().enumerate() {
                                let base = (first + j) * dim;
                                let nb1 = nb1_raw * du_tau;
                                for (d, dst) in out_k.iter_mut().enumerate() {
                                    *dst += nb1 * ctrlpts[base + d];
                                }
                            }
                        }
                        if h_scale != 1.0 && k > 0 {
                            for dst in out_k.iter_mut() {
                                *dst = div_pow_k(*dst, h_scale, k);
                            }
                        }
                    }
                }
                Some(ws) => {
                    let w_div = local_curve_weight_divisor(ws, first, p1);
                    ad.fill(0.0);
                    wd.fill(0.0);
                    dad.fill(0.0);
                    dwd.fill(0.0);
                    for k in 0..=du_eval {
                        let nk = &nders[k * p1..(k + 1) * p1];
                        let mut wk = 0.0_f64;
                        let ad_row = &mut ad[k * dim..(k + 1) * dim];
                        for (j, &nb) in nk.iter().enumerate() {
                            let cidx = first + j;
                            let wj = scale_w(ws[cidx], w_div);
                            let nw = nb * wj;
                            wk += nw;
                            let base = cidx * dim;
                            for (d, dst) in ad_row.iter_mut().enumerate() {
                                *dst += nw * ctrlpts[base + d];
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
                                    for (d, dst) in dad_row.iter_mut().enumerate() {
                                        *dst += (nb * twj) * ctrlpts[base + d];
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
                            let total = dc_pw + du_tau * cd[(k + 1) * dim + d];
                            slot[ck_off + d] = div_pow_k(total, h_scale, k);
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
