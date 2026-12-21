use super::{checked_product_2, validate_finite_slice, validate_tangent_inputs, CurveEvalVjp};
use crate::basis::{
    ders_basis_funs_rescaled_with_scratch, div_pow_k, find_span_from_hint, find_span_side,
    DersBasisScratch, Side, MAX_DERIV_ORDER,
};
use crate::bezier::binomial;
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::homog::{
    binary_exp, cp_needs_weight_norm, cp_scale_bounds, pow2_ceil_scale, pow2_max_scale,
    rat_deriv_quotient_1d_unchecked, scale_pow2_i64,
};
use crate::knot::validate_knot_vector;
use crate::parallel::{
    try_for_each_indexed_chunk_mut_2, try_for_each_indexed_chunk_mut_3, try_map_range_chunks,
};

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

#[derive(Clone, Copy)]
pub(super) struct WeightDiv {
    pub(super) div: f64,
    pub(super) half: bool,
    pub(super) exp2: i32,
}

impl WeightDiv {
    pub(super) const ONE: Self = Self {
        div: 1.0,
        half: false,
        exp2: 0,
    };

    #[inline]
    pub(super) fn from_w_max(w_max: f64) -> Self {
        let (div, half, exp2) = pow2_ceil_scale(w_max);
        Self { div, half, exp2 }
    }
}

#[inline]
pub(super) fn scale_w_div(val: f64, wd: WeightDiv) -> f64 {
    let v = if wd.div == 1.0 { val } else { val / wd.div };
    if wd.half {
        v * 0.5
    } else {
        v
    }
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
fn active_curve_weight_div_opt(
    basis0: &[f64],
    weights: &[f64],
    first: usize,
    force_w_norm: bool,
) -> Option<WeightDiv> {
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
    Some(if !force_w_norm && w_min >= 1e-30 && w_max <= 1e30 {
        WeightDiv::ONE
    } else {
        WeightDiv::from_w_max(w_max)
    })
}

#[inline]
pub(super) fn safe_rat_weighted_term_div(
    coeff: f64,
    w_raw: f64,
    wd: WeightDiv,
    w0: f64,
) -> f64 {
    if coeff == 0.0 || w_raw == 0.0 {
        return 0.0;
    }
    let wj = scale_w_div(w_raw, wd);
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
    let ratio_scale = w_scale / wd.div;
    let c_scaled = if ratio_scale.is_finite() {
        coeff * ratio_scale
    } else {
        (coeff / wd.div) * w_scale
    };
    (c_scaled / w0) * w_norm
}

#[inline]
pub(super) fn safe_rat_weighted_term(coeff: f64, w_raw: f64, w_div: f64, w0: f64) -> f64 {
    safe_rat_weighted_term_div(
        coeff,
        w_raw,
        WeightDiv {
            div: w_div,
            half: false,
            exp2: 0,
        },
        w0,
    )
}

#[inline]
pub(super) fn mul_div_pow_k(mut a: f64, mut b: f64, h: f64, k: usize) -> f64 {
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    if h == 1.0 || k == 0 {
        return a * b;
    }
    let prod = a * b;
    if prod.is_normal() {
        return div_pow_k(prod, h, k);
    }
    let mut rem = k;
    if h > 1.0 {
        while rem > 0 {
            if a.abs() >= b.abs() {
                a /= h;
            } else {
                b /= h;
            }
            rem -= 1;
            let p = a * b;
            if p.is_normal() {
                return div_pow_k(p, h, rem);
            }
        }
    } else {
        while rem > 0 {
            if a.abs() <= b.abs() {
                a /= h;
            } else {
                b /= h;
            }
            rem -= 1;
            let p = a * b;
            if p.is_normal() {
                return div_pow_k(p, h, rem);
            }
        }
    }
    a * b
}

#[inline]
fn div_pow_k_pow2(val: f64, h: f64, k: usize, exp2: i64) -> f64 {
    if val == 0.0 || !val.is_finite() {
        return val;
    }
    if h == 1.0 || k == 0 {
        return scale_pow2_i64(val, exp2);
    }
    let v_exp = binary_exp(val.abs()) as i64;
    let mut acc = scale_pow2_i64(val, -v_exp);
    let h_exp = binary_exp(h) as i64;
    let h_mant = scale_pow2_i64(h, -h_exp);
    let mut total_exp = v_exp + exp2 - (k as i64) * h_exp;
    for _ in 0..k {
        acc /= h_mant;
        let ae = binary_exp(acc.abs());
        if ae.abs() > 256 {
            acc = scale_pow2_i64(acc, -(ae as i64));
            total_exp += ae as i64;
        }
    }
    scale_pow2_i64(acc, total_exp)
}

#[inline]
fn mul_div_pow_k_pow2(a: f64, b: f64, h: f64, k: usize, exp2: i64) -> f64 {
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    if !a.is_finite() || !b.is_finite() {
        return a * b;
    }
    let prod = a * b;
    if prod.is_normal() {
        return div_pow_k_pow2(prod, h, k, exp2);
    }
    let ea = binary_exp(a.abs()) as i64;
    let eb = binary_exp(b.abs()) as i64;
    let ma = scale_pow2_i64(a, -ea);
    let mb = scale_pow2_i64(b, -eb);
    div_pow_k_pow2(ma * mb, h, k, exp2 + ea + eb)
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
fn accumulate_curve_point_vjp_precomputed(
    ctrlpts: &[f64],
    weights: Option<&[f64]>,
    dim: usize,
    first: usize,
    n0: &[f64],
    n1: &[f64],
    scale_h: f64,
    u: f64,
    force_w_norm: bool,
    grad_c: &[f64],
    c_pt_buf: &mut [f64],
    grad_ctrlpts: &mut [f64],
    grad_weights: Option<&mut [f64]>,
) -> Result<f64, NurbsError> {
    let p1 = n0.len();
    let cp0 = &ctrlpts[first * dim..(first + 1) * dim];

    match weights {
        None => {
            let shift = span_shift_finite(ctrlpts, first, p1, dim);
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
                du_acc += mul_div_pow_k(gd, c1_d, scale_h, 1);
            }
            Ok(du_acc)
        }
        Some(weights) => {
            let shift = span_shift_finite(ctrlpts, first, p1, dim);
            let w_div = active_curve_weight_div_opt(n0, weights, first, force_w_norm)
                .ok_or(NurbsError::ZeroRationalDenominator { u })?;
            let mut w0 = 0.0_f64;
            for (j, &nb0) in n0.iter().enumerate() {
                if nb0 == 0.0 {
                    continue;
                }
                w0 += nb0 * scale_w_div(weights[first + j], w_div);
            }
            if !w0.is_finite() || w0 == 0.0 {
                return Err(NurbsError::ZeroRationalDenominator { u });
            }

            for (d, c_d) in c_pt_buf.iter_mut().enumerate() {
                let base_d = if shift { cp0[d] } else { 0.0 };
                let mut a0_d = 0.0_f64;
                for (j, &nb0) in n0.iter().enumerate() {
                    if nb0 == 0.0 {
                        continue;
                    }
                    let idx = first + j;
                    let wj = scale_w_div(weights[idx], w_div);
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
                    let rj = safe_rat_weighted_term_div(nb0, w_raw, w_div, w0);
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
                    let diff_d = (ctrlpts[base + d] - base_d) - c_pt_buf[d];
                    g_dot_diff += gd * diff_d;
                }
                if g_dot_diff != 0.0 {
                    if nb1 != 0.0 {
                        let prod = nb1 * g_dot_diff;
                        if prod.is_normal() {
                            let term = safe_rat_weighted_term_div(prod, w_raw, w_div, w0);
                            if term.is_finite() {
                                du_acc += div_pow_k(term, scale_h, 1);
                            } else {
                                let rn = safe_rat_weighted_term_div(nb1, w_raw, w_div, w0);
                                du_acc += mul_div_pow_k(rn, g_dot_diff, scale_h, 1);
                            }
                        } else {
                            let rn = safe_rat_weighted_term_div(nb1, w_raw, w_div, w0);
                            du_acc += mul_div_pow_k(rn, g_dot_diff, scale_h, 1);
                        }
                    }
                    if nb0 != 0.0 {
                        if let Some(gw) = gw_opt.as_deref_mut() {
                            let num = nb0 * g_dot_diff;
                            gw[idx] += scale_w_div(num / w0, w_div);
                        }
                    }
                }
            }

            Ok(du_acc)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_curve_point_vjp(
    curve: &NurbsCurve,
    u: f64,
    grad_c: &[f64],
    force_w_norm: bool,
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

    let span = find_span_from_hint(n, p, u, knots, *hint);
    *hint = span;
    let scale_h = ders_basis_funs_rescaled_with_scratch(span, u, p, 1, knots, nders, scratch);
    let first = span - p;
    let n0 = &nders[0..p1];
    let n1 = &nders[p1..2 * p1];
    let mut c_pt = vec![0.0_f64; dim];
    accumulate_curve_point_vjp_precomputed(
        curve.ctrlpts(),
        curve.weights(),
        dim,
        first,
        n0,
        n1,
        scale_h,
        u,
        force_w_norm,
        grad_c,
        &mut c_pt,
        grad_ctrlpts,
        grad_weights,
    )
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
    let (max_cp, min_nz_cp) = cp_scale_bounds(curve.ctrlpts());
    let force_w_norm = cp_needs_weight_norm(max_cp, min_nz_cp);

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
                force_w_norm,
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

#[allow(clippy::too_many_arguments)]
fn accumulate_curve_ders_point_vjp_precomputed(
    ctrlpts: &[f64],
    weights: Option<&[f64]>,
    dim: usize,
    first: usize,
    p1: usize,
    order: usize,
    du_eval: usize,
    _du_vjp: usize,
    nders: &[f64],
    h_scale: f64,
    u: f64,
    force_w_norm: bool,
    g_sample: &[f64],
    ad: &mut [f64],
    wd: &mut [f64],
    cd: &mut [f64],
    bar_c: &mut [f64],
    bar_a: &mut [f64],
    bar_w: &mut [f64],
    grad_p: &mut [f64],
    grad_w: Option<&mut [f64]>,
) -> Result<f64, NurbsError> {
    let mut eff_order_opt = None;
    for k in (0..=order).rev() {
        if g_sample[k * dim..(k + 1) * dim].iter().any(|&v| v != 0.0) {
            eff_order_opt = Some(k);
            break;
        }
    }
    let Some(eff_order) = eff_order_opt else {
        return Ok(0.0);
    };
    if eff_order == 0 && du_eval >= 1 {
        let c_pt_slice = if weights.is_some() {
            &mut cd[..dim]
        } else {
            &mut cd[..0]
        };
        return accumulate_curve_point_vjp_precomputed(
            ctrlpts,
            weights,
            dim,
            first,
            &nders[0..p1],
            &nders[p1..2 * p1],
            h_scale,
            u,
            force_w_norm,
            &g_sample[..dim],
            c_pt_slice,
            grad_p,
            grad_w,
        );
    }

    let deg = p1 - 1;
    let eff_du_vjp = eff_order.min(deg);
    let eff_du_eval = (eff_order + 1).min(deg);
    let cp0 = &ctrlpts[first * dim..(first + 1) * dim];

    match weights {
        None => {
            let shift = span_shift_finite(ctrlpts, first, p1, dim);
            let mut gu_tau = 0.0_f64;
            for k in 0..=eff_du_vjp {
                let src_k = &g_sample[k * dim..(k + 1) * dim];
                let nk = &nders[k * p1..(k + 1) * p1];
                for (d, &gd_raw) in src_k.iter().enumerate() {
                    if gd_raw == 0.0 {
                        continue;
                    }
                    let gd = div_pow_k(gd_raw, h_scale, k);
                    for (j, &nb) in nk.iter().enumerate() {
                        if nb != 0.0 {
                            grad_p[(first + j) * dim + d] += nb * gd;
                        }
                    }
                }
                if k < eff_du_eval {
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
                        gu_tau += mul_div_pow_k(gd_raw, ck1_d, h_scale, k + 1);
                    }
                }
            }
            Ok(gu_tau)
        }
        Some(ws) => {
            let shift = span_shift_finite(ctrlpts, first, p1, dim);
            let w_div = active_curve_weight_div_opt(&nders[0..p1], ws, first, force_w_norm)
                .ok_or(NurbsError::ZeroRationalDenominator { u })?;
            let mut max_shifted_cp = 0.0_f64;
            for j in 0..p1 {
                let cp = &ctrlpts[(first + j) * dim..(first + j + 1) * dim];
                for d in 0..dim {
                    let base_d = if shift { cp0[d] } else { 0.0 };
                    let a = (cp[d] - base_d).abs();
                    if a > max_shifted_cp {
                        max_shifted_cp = a;
                    }
                }
            }
            let cp_exp: i64 = if max_shifted_cp > 0.0
                && (h_scale != 1.0 || !(1e-100..=1e100).contains(&max_shifted_cp))
            {
                binary_exp(max_shifted_cp) as i64
            } else {
                0
            };

            let rows_eval = eff_order + 2;
            ad[..rows_eval * dim].fill(0.0);
            wd[..rows_eval].fill(0.0);
            for k in 0..=eff_du_eval {
                let nk = &nders[k * p1..(k + 1) * p1];
                let mut wk = 0.0_f64;
                let ad_row = &mut ad[k * dim..(k + 1) * dim];
                for (j, &nb) in nk.iter().enumerate() {
                    if nb == 0.0 {
                        continue;
                    }
                    let cidx = first + j;
                    let nw = nb * scale_w_div(ws[cidx], w_div);
                    wk += nw;
                    let cp = &ctrlpts[cidx * dim..(cidx + 1) * dim];
                    for d in 0..dim {
                        let base_d = if shift { cp0[d] } else { 0.0 };
                        let dp = cp[d] - base_d;
                        if dp != 0.0 {
                            let dp_norm = scale_pow2_i64(dp, -cp_exp);
                            ad_row[d] += nw * dp_norm;
                        }
                    }
                }
                wd[k] = wk;
            }

            rat_deriv_quotient_1d_unchecked(
                &ad[..rows_eval * dim],
                &wd[..rows_eval],
                dim,
                eff_order + 1,
                u,
                &mut cd[..rows_eval * dim],
            )?;
            let inv_w0 = 1.0 / wd[0];
            let use_inv = inv_w0.is_finite();

            let mut gu_tau = 0.0_f64;
            let mut max_g = 0.0_f64;
            let mut min_nz_g = f64::INFINITY;
            for k in 0..=eff_order {
                let src_k = &g_sample[k * dim..(k + 1) * dim];
                let ck1 = &cd[(k + 1) * dim..(k + 2) * dim];
                for (&gd_raw, &c1d) in src_k.iter().zip(ck1.iter()) {
                    if gd_raw != 0.0 {
                        let ag = gd_raw.abs();
                        if ag > max_g {
                            max_g = ag;
                        }
                        if ag < min_nz_g {
                            min_nz_g = ag;
                        }
                        if c1d != 0.0 {
                            gu_tau += mul_div_pow_k_pow2(gd_raw, c1d, h_scale, k + 1, cp_exp);
                        }
                    }
                }
            }

            let need_adj_scale =
                h_scale != 1.0 || cp_exp != 0 || max_g > 1e100 || (min_nz_g.is_finite() && min_nz_g < 1e-100);
            let e_adj: i64 = if need_adj_scale {
                let h_exp = if h_scale == 1.0 {
                    0i64
                } else {
                    binary_exp(h_scale) as i64
                };
                let mut e_max = i64::MIN;
                for k in 0..=eff_order {
                    let src_k = &g_sample[k * dim..(k + 1) * dim];
                    for &gv in src_k {
                        if gv != 0.0 {
                            let e = (binary_exp(gv.abs()) as i64) - (k as i64) * h_exp;
                            if e > e_max {
                                e_max = e;
                            }
                        }
                    }
                }
                if e_max == i64::MIN { 0 } else { -e_max }
            } else {
                0
            };

            for k in 0..=eff_order {
                let dst = &mut bar_c[k * dim..(k + 1) * dim];
                let src = &g_sample[k * dim..(k + 1) * dim];
                for d in 0..dim {
                    dst[d] = div_pow_k_pow2(src[d], h_scale, k, e_adj);
                }
            }

            bar_a[..(eff_du_vjp + 1) * dim].fill(0.0);
            bar_w[..=eff_du_vjp].fill(0.0);

            for k in (0..=eff_order).rev() {
                let ck_off = k * dim;
                let mut dot_k = 0.0_f64;
                for d in 0..dim {
                    let bc_d = bar_c[ck_off + d];
                    if bc_d == 0.0 {
                        continue;
                    }
                    if k <= eff_du_vjp {
                        bar_a[ck_off + d] += if use_inv {
                            bc_d * inv_w0
                        } else {
                            bc_d / wd[0]
                        };
                    }
                    let c_d = cd[ck_off + d];
                    if c_d != 0.0 {
                        dot_k += bc_d * c_d;
                    }
                }
                if dot_k != 0.0 {
                    bar_w[0] -= if use_inv { dot_k * inv_w0 } else { dot_k / wd[0] };
                }

                let i_max = k.min(eff_du_vjp);
                for i in 1..=i_max {
                    let binom = binomial(k, i);
                    let prev_off = (k - i) * dim;
                    let mut dot_ki = 0.0_f64;
                    let scale = if wd[i] == 0.0 {
                        0.0
                    } else if use_inv {
                        binom * wd[i] * inv_w0
                    } else {
                        (binom * wd[i]) / wd[0]
                    };
                    for d in 0..dim {
                        let bc_d = bar_c[ck_off + d];
                        if bc_d == 0.0 {
                            continue;
                        }
                        let c_prev = cd[prev_off + d];
                        if c_prev != 0.0 {
                            dot_ki += bc_d * c_prev;
                        }
                        if scale != 0.0 {
                            bar_c[prev_off + d] -= scale * bc_d;
                        }
                    }
                    if dot_ki != 0.0 {
                        bar_w[i] -= if use_inv {
                            (binom * inv_w0) * dot_ki
                        } else {
                            (binom * dot_ki) / wd[0]
                        };
                    }
                }
            }

            let gw = grad_w.expect("rational curve VJP requires grad_w");
            let gw_exp = cp_exp - e_adj - (w_div.exp2 as i64);
            for j in 0..p1 {
                let cidx = first + j;
                let base = cidx * dim;
                let wj = scale_w_div(ws[cidx], w_div);
                let mut gw_acc = 0.0_f64;
                for k in 0..=eff_du_vjp {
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
                        grad_p[base + d] += scale_pow2_i64((wj * nb) * ba_d, -e_adj);
                        let dp = ctrlpts[base + d] - base_d;
                        if dp != 0.0 {
                            dot_ap += ba_d * scale_pow2_i64(dp, -cp_exp);
                        }
                    }
                    let term_w = dot_ap + bar_w[k];
                    if term_w != 0.0 {
                        gw_acc += nb * term_w;
                    }
                }
                if gw_acc != 0.0 {
                    gw[cidx] += scale_pow2_i64(gw_acc, gw_exp);
                }
            }
            Ok(gu_tau)
        }
    }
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
    if order > MAX_DERIV_ORDER {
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
    let (max_cp, min_nz_cp) = cp_scale_bounds(ctrlpts);
    let force_w_norm = cp_needs_weight_norm(max_cp, min_nz_cp);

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
            *gu_slot = accumulate_curve_ders_point_vjp_precomputed(
                ctrlpts,
                weights,
                dim,
                first,
                p1,
                order,
                du_eval,
                du_vjp,
                &nders,
                h_scale,
                u,
                force_w_norm,
                g_sample,
                &mut ad,
                &mut wd,
                &mut cd,
                &mut bar_c,
                &mut bar_a,
                &mut bar_w,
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
    if order > MAX_DERIV_ORDER {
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

enum CurveVjpWeights<'a> {
    None,
    Shared(&'a [f64]),
    PerCurve(&'a [f64]),
}

impl<'a> CurveVjpWeights<'a> {
    #[inline]
    fn for_curve(&self, idx: usize, num_ctrlpts: usize) -> Option<&'a [f64]> {
        match *self {
            Self::None => None,
            Self::Shared(w) => Some(w),
            Self::PerCurve(w) => Some(&w[idx * num_ctrlpts..(idx + 1) * num_ctrlpts]),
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

struct ValidatedCurveVjpBatch<'a> {
    curve_cp_len: usize,
    sample_stride: usize,
    curve_g_stride: usize,
    w_layout: CurveVjpWeights<'a>,
    curve_cp_bounds: Vec<(f64, f64)>,
}

#[allow(clippy::too_many_arguments)]
fn validate_curve_vjp_batch_inputs<'a>(
    knots: &[f64],
    degree: usize,
    ctrlpts_batch: &[f64],
    batch_size: usize,
    num_ctrlpts: usize,
    dim: usize,
    weights: Option<&'a [f64]>,
    params: &[f64],
    order: usize,
    grad_out: &[f64],
) -> Result<ValidatedCurveVjpBatch<'a>, NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if num_ctrlpts == 0 {
        return Err(NurbsError::EmptyControlPoints);
    }
    if order > MAX_DERIV_ORDER {
        return Err(NurbsError::InvalidRange {
            reason: "derivative order exceeds maximum supported order for VJP",
        });
    }
    if num_ctrlpts
        .checked_add(degree)
        .and_then(|v| v.checked_add(1))
        .is_none()
    {
        return Err(NurbsError::InvalidRange {
            reason: "knot vector length overflows usize",
        });
    }
    let (u_min, u_max) = validate_knot_vector(knots, degree, num_ctrlpts, false, true)?;

    let curve_cp_len =
        checked_product_2(num_ctrlpts, dim, "curve control points size overflows usize")?;
    let expected_cp_len = checked_product_2(
        batch_size,
        curve_cp_len,
        "curve control points batch size overflows usize",
    )?;
    if ctrlpts_batch.len() != expected_cp_len {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: ctrlpts_batch.len(),
        });
    }

    let order1 = order + 1;
    let sample_stride = checked_product_2(order1, dim, "curve VJP batch stride overflows usize")?;
    let curve_g_stride = checked_product_2(
        params.len(),
        sample_stride,
        "curve VJP batch output size overflows usize",
    )?;
    let expected_g = checked_product_2(
        batch_size,
        curve_g_stride,
        "curve VJP batch grad_out size overflows usize",
    )?;
    if grad_out.len() != expected_g {
        return Err(NurbsError::OutputBufferMismatch {
            expected: expected_g,
            actual: grad_out.len(),
        });
    }

    let w_layout = match weights {
        None => CurveVjpWeights::None,
        Some(w) => {
            let layout = if w.len() == num_ctrlpts {
                CurveVjpWeights::Shared(w)
            } else if batch_size.checked_mul(num_ctrlpts) == Some(w.len()) {
                CurveVjpWeights::PerCurve(w)
            } else {
                let expected = if batch_size == 0 {
                    num_ctrlpts
                } else {
                    batch_size.saturating_mul(num_ctrlpts)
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

    let mut curve_cp_bounds = vec![(0.0_f64, f64::INFINITY); batch_size];
    for (b, slot) in curve_cp_bounds.iter_mut().enumerate() {
        let base = b * curve_cp_len;
        let mut max_v = 0.0_f64;
        let mut min_nz = f64::INFINITY;
        for (local_idx, &value) in ctrlpts_batch[base..base + curve_cp_len].iter().enumerate() {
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

    for &u in params {
        if !(u >= u_min && u <= u_max) {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
    }
    validate_finite_slice(grad_out, "grad_out")?;

    Ok(ValidatedCurveVjpBatch {
        curve_cp_len,
        sample_stride,
        curve_g_stride,
        w_layout,
        curve_cp_bounds,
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
pub fn curve_eval_vjp_batch(
    knots: &[f64],
    degree: usize,
    ctrlpts_batch: &[f64],
    batch_size: usize,
    num_ctrlpts: usize,
    dim: usize,
    weights: Option<&[f64]>,
    params: &[f64],
    grad_out: &[f64],
) -> Result<CurveEvalVjp, NurbsError> {
    let validated = validate_curve_vjp_batch_inputs(
        knots,
        degree,
        ctrlpts_batch,
        batch_size,
        num_ctrlpts,
        dim,
        weights,
        params,
        0,
        grad_out,
    )?;

    let m = params.len();
    let is_rat = validated.w_layout.is_some();
    let curve_cp_len = validated.curve_cp_len;
    let curve_g_stride = validated.curve_g_stride;

    let mut grad_u = alloc_zero_vec(m, "curve_eval_vjp_batch grad_u allocation failed")?;
    let mut grad_ctrlpts = alloc_zero_vec(
        batch_size * curve_cp_len,
        "curve_eval_vjp_batch grad_ctrlpts allocation failed",
    )?;
    let mut grad_weights_work = if is_rat {
        Some(alloc_zero_vec(
            batch_size * num_ctrlpts,
            "curve_eval_vjp_batch grad_weights allocation failed",
        )?)
    } else {
        None
    };

    if batch_size == 0 || m == 0 {
        let grad_weights = if is_rat {
            if validated.w_layout.is_shared() {
                Some(alloc_zero_vec(
                    num_ctrlpts,
                    "curve_eval_vjp_batch grad_weights allocation failed",
                )?)
            } else {
                grad_weights_work
            }
        } else {
            None
        };
        return Ok(CurveEvalVjp {
            grad_u,
            grad_ctrlpts,
            grad_weights,
        });
    }

    let p1 = degree + 1;
    let n = num_ctrlpts - 1;
    let tile_cap = (262_144 / batch_size.max(1)).clamp(1, 512).min(m);
    let mut spans = vec![0usize; tile_cap];
    let mut scales_h = vec![1.0_f64; tile_cap];
    let mut nders_tile = vec![0.0_f64; tile_cap * 2 * p1];
    let mut scratch = DersBasisScratch::new(degree);
    let mut hint = degree;

    let mut per_curve_gu = alloc_zero_vec(
        batch_size * tile_cap,
        "curve_eval_vjp_batch scratch allocation failed",
    )?;

    let r = usize::from(is_rat);
    let mut tile_start = 0usize;
    while tile_start < m {
        let tile_len = tile_cap.min(m - tile_start);
        for t in 0..tile_len {
            let u = params[tile_start + t];
            let span = find_span_from_hint(n, degree, u, knots, hint);
            hint = span;
            spans[t] = span;
            scales_h[t] = ders_basis_funs_rescaled_with_scratch(
                span,
                u,
                degree,
                1,
                knots,
                &mut nders_tile[t * 2 * p1..(t + 1) * 2 * p1],
                &mut scratch,
            );
        }

        let gu_active = &mut per_curve_gu[..batch_size * tile_len];
        let work_per_curve = tile_len
            .saturating_mul(p1)
            .saturating_mul(dim.saturating_add(r).saturating_add(2))
            .saturating_add(64);
        let spans_s = &spans[..tile_len];
        let scales_s = &scales_h[..tile_len];
        let nders_s = &nders_tile[..tile_len * 2 * p1];

        match grad_weights_work.as_mut() {
            None => {
                try_for_each_indexed_chunk_mut_2(
                    batch_size,
                    &mut grad_ctrlpts,
                    curve_cp_len,
                    gu_active,
                    tile_len,
                    work_per_curve,
                    |start_b, gp_chunk, gu_chunk| {
                        let n_curves = gp_chunk.len() / curve_cp_len;
                        let mut c_pt_buf = vec![0.0_f64; dim];
                        for local_b in 0..n_curves {
                            let b = start_b + local_b;
                            let cp_b = &ctrlpts_batch[b * curve_cp_len..(b + 1) * curve_cp_len];
                            let (max_cp, min_nz_cp) = validated.curve_cp_bounds[b];
                            let force_w_norm = cp_needs_weight_norm(max_cp, min_nz_cp);
                            let gp_b =
                                &mut gp_chunk[local_b * curve_cp_len..(local_b + 1) * curve_cp_len];
                            let gu_b = &mut gu_chunk[local_b * tile_len..(local_b + 1) * tile_len];
                            let g_base = b * curve_g_stride;
                            for t in 0..tile_len {
                                let idx = tile_start + t;
                                let gc = &grad_out[g_base + idx * dim..g_base + (idx + 1) * dim];
                                gu_b[t] = accumulate_curve_point_vjp_precomputed(
                                    cp_b,
                                    None,
                                    dim,
                                    spans_s[t] - degree,
                                    &nders_s[t * 2 * p1..t * 2 * p1 + p1],
                                    &nders_s[t * 2 * p1 + p1..(t + 1) * 2 * p1],
                                    scales_s[t],
                                    params[idx],
                                    force_w_norm,
                                    gc,
                                    &mut c_pt_buf,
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
                    curve_cp_len,
                    gw_work,
                    num_ctrlpts,
                    gu_active,
                    tile_len,
                    work_per_curve,
                    |start_b, gp_chunk, gw_chunk, gu_chunk| {
                        let n_curves = gp_chunk.len() / curve_cp_len;
                        let mut c_pt_buf = vec![0.0_f64; dim];
                        for local_b in 0..n_curves {
                            let b = start_b + local_b;
                            let cp_b = &ctrlpts_batch[b * curve_cp_len..(b + 1) * curve_cp_len];
                            let w_b = validated.w_layout.for_curve(b, num_ctrlpts);
                            let (max_cp, min_nz_cp) = validated.curve_cp_bounds[b];
                            let force_w_norm = cp_needs_weight_norm(max_cp, min_nz_cp);
                            let gp_b =
                                &mut gp_chunk[local_b * curve_cp_len..(local_b + 1) * curve_cp_len];
                            let gw_b =
                                &mut gw_chunk[local_b * num_ctrlpts..(local_b + 1) * num_ctrlpts];
                            let gu_b = &mut gu_chunk[local_b * tile_len..(local_b + 1) * tile_len];
                            let g_base = b * curve_g_stride;
                            for t in 0..tile_len {
                                let idx = tile_start + t;
                                let gc = &grad_out[g_base + idx * dim..g_base + (idx + 1) * dim];
                                gu_b[t] = accumulate_curve_point_vjp_precomputed(
                                    cp_b,
                                    w_b,
                                    dim,
                                    spans_s[t] - degree,
                                    &nders_s[t * 2 * p1..t * 2 * p1 + p1],
                                    &nders_s[t * 2 * p1 + p1..(t + 1) * 2 * p1],
                                    scales_s[t],
                                    params[idx],
                                    force_w_norm,
                                    gc,
                                    &mut c_pt_buf,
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
            let gu_b = &gu_active[b * tile_len..(b + 1) * tile_len];
            for t in 0..tile_len {
                grad_u[tile_start + t] += gu_b[t];
            }
        }
        tile_start += tile_len;
    }

    let grad_weights = match grad_weights_work {
        None => None,
        Some(gw_work) => {
            if validated.w_layout.is_shared() && batch_size > 1 {
                let mut reduced = alloc_zero_vec(
                    num_ctrlpts,
                    "curve_eval_vjp_batch grad_weights allocation failed",
                )?;
                for b in 0..batch_size {
                    let src = &gw_work[b * num_ctrlpts..(b + 1) * num_ctrlpts];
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

#[allow(clippy::too_many_arguments)]
pub fn curve_eval_ders_vjp_batch(
    knots: &[f64],
    degree: usize,
    ctrlpts_batch: &[f64],
    batch_size: usize,
    num_ctrlpts: usize,
    dim: usize,
    weights: Option<&[f64]>,
    params: &[f64],
    order: usize,
    grad_out: &[f64],
) -> Result<CurveEvalVjp, NurbsError> {
    if order == 0 {
        return curve_eval_vjp_batch(
            knots,
            degree,
            ctrlpts_batch,
            batch_size,
            num_ctrlpts,
            dim,
            weights,
            params,
            grad_out,
        );
    }

    let validated = validate_curve_vjp_batch_inputs(
        knots,
        degree,
        ctrlpts_batch,
        batch_size,
        num_ctrlpts,
        dim,
        weights,
        params,
        order,
        grad_out,
    )?;

    let m = params.len();
    let is_rat = validated.w_layout.is_some();
    let curve_cp_len = validated.curve_cp_len;
    let sample_stride = validated.sample_stride;
    let curve_g_stride = validated.curve_g_stride;

    let mut grad_u = alloc_zero_vec(m, "curve_eval_ders_vjp_batch grad_u allocation failed")?;
    let mut grad_ctrlpts = alloc_zero_vec(
        batch_size * curve_cp_len,
        "curve_eval_ders_vjp_batch grad_ctrlpts allocation failed",
    )?;
    let mut grad_weights_work = if is_rat {
        Some(alloc_zero_vec(
            batch_size * num_ctrlpts,
            "curve_eval_ders_vjp_batch grad_weights allocation failed",
        )?)
    } else {
        None
    };

    if batch_size == 0 || m == 0 {
        let grad_weights = if is_rat {
            if validated.w_layout.is_shared() {
                Some(alloc_zero_vec(
                    num_ctrlpts,
                    "curve_eval_ders_vjp_batch grad_weights allocation failed",
                )?)
            } else {
                grad_weights_work
            }
        } else {
            None
        };
        return Ok(CurveEvalVjp {
            grad_u,
            grad_ctrlpts,
            grad_weights,
        });
    }

    let p1 = degree + 1;
    let n = num_ctrlpts - 1;
    let du_eval = (order + 1).min(degree);
    let du_vjp = order.min(degree);
    let order1 = order + 1;
    let nders_row_len = (du_eval + 1) * p1;

    let tile_cap = (262_144 / batch_size.max(1)).clamp(1, 512).min(m);
    let mut spans = vec![0usize; tile_cap];
    let mut scales_h = vec![1.0_f64; tile_cap];
    let mut nders_tile = vec![0.0_f64; tile_cap * nders_row_len];
    let mut scratch = DersBasisScratch::new(degree);
    let mut hint = degree;

    let mut per_curve_gu = alloc_zero_vec(
        batch_size * tile_cap,
        "curve_eval_ders_vjp_batch scratch allocation failed",
    )?;

    let r = usize::from(is_rat);
    let mut tile_start = 0usize;
    while tile_start < m {
        let tile_len = tile_cap.min(m - tile_start);
        for t in 0..tile_len {
            let u = params[tile_start + t];
            let span = find_span_from_hint(n, degree, u, knots, hint);
            hint = span;
            spans[t] = span;
            scales_h[t] = ders_basis_funs_rescaled_with_scratch(
                span,
                u,
                degree,
                du_eval,
                knots,
                &mut nders_tile[t * nders_row_len..(t + 1) * nders_row_len],
                &mut scratch,
            );
        }

        let gu_active = &mut per_curve_gu[..batch_size * tile_len];
        let work_per_curve = tile_len
            .saturating_mul(du_eval + 1)
            .saturating_mul(p1)
            .saturating_mul(dim.saturating_add(r).saturating_add(2))
            .saturating_add(64);
        let spans_s = &spans[..tile_len];
        let scales_s = &scales_h[..tile_len];
        let nders_s = &nders_tile[..tile_len * nders_row_len];

        match grad_weights_work.as_mut() {
            None => {
                try_for_each_indexed_chunk_mut_2(
                    batch_size,
                    &mut grad_ctrlpts,
                    curve_cp_len,
                    gu_active,
                    tile_len,
                    work_per_curve,
                    |start_b, gp_chunk, gu_chunk| {
                        let n_curves = gp_chunk.len() / curve_cp_len;
                        let mut ad = Vec::new();
                        let mut wd = Vec::new();
                        let mut cd = Vec::new();
                        let mut bar_c = vec![0.0_f64; order1 * dim];
                        let mut bar_a = Vec::new();
                        let mut bar_w = Vec::new();
                        for local_b in 0..n_curves {
                            let b = start_b + local_b;
                            let cp_b = &ctrlpts_batch[b * curve_cp_len..(b + 1) * curve_cp_len];
                            let (max_cp, min_nz_cp) = validated.curve_cp_bounds[b];
                            let force_w_norm = cp_needs_weight_norm(max_cp, min_nz_cp);
                            let gp_b =
                                &mut gp_chunk[local_b * curve_cp_len..(local_b + 1) * curve_cp_len];
                            let gu_b = &mut gu_chunk[local_b * tile_len..(local_b + 1) * tile_len];
                            let g_base = b * curve_g_stride;
                            for t in 0..tile_len {
                                let idx = tile_start + t;
                                let g_sample = &grad_out
                                    [g_base + idx * sample_stride..g_base + (idx + 1) * sample_stride];
                                gu_b[t] = accumulate_curve_ders_point_vjp_precomputed(
                                    cp_b,
                                    None,
                                    dim,
                                    spans_s[t] - degree,
                                    p1,
                                    order,
                                    du_eval,
                                    du_vjp,
                                    &nders_s[t * nders_row_len..(t + 1) * nders_row_len],
                                    scales_s[t],
                                    params[idx],
                                    force_w_norm,
                                    g_sample,
                                    &mut ad,
                                    &mut wd,
                                    &mut cd,
                                    &mut bar_c,
                                    &mut bar_a,
                                    &mut bar_w,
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
                    curve_cp_len,
                    gw_work,
                    num_ctrlpts,
                    gu_active,
                    tile_len,
                    work_per_curve,
                    |start_b, gp_chunk, gw_chunk, gu_chunk| {
                        let n_curves = gp_chunk.len() / curve_cp_len;
                        let mut ad = vec![0.0_f64; (order + 2) * dim];
                        let mut wd = vec![0.0_f64; order + 2];
                        let mut cd = vec![0.0_f64; (order + 2) * dim];
                        let mut bar_c = vec![0.0_f64; order1 * dim];
                        let mut bar_a = vec![0.0_f64; (du_vjp + 1) * dim];
                        let mut bar_w = vec![0.0_f64; du_vjp + 1];
                        for local_b in 0..n_curves {
                            let b = start_b + local_b;
                            let cp_b = &ctrlpts_batch[b * curve_cp_len..(b + 1) * curve_cp_len];
                            let w_b = validated.w_layout.for_curve(b, num_ctrlpts);
                            let (max_cp, min_nz_cp) = validated.curve_cp_bounds[b];
                            let force_w_norm = cp_needs_weight_norm(max_cp, min_nz_cp);
                            let gp_b =
                                &mut gp_chunk[local_b * curve_cp_len..(local_b + 1) * curve_cp_len];
                            let gw_b =
                                &mut gw_chunk[local_b * num_ctrlpts..(local_b + 1) * num_ctrlpts];
                            let gu_b = &mut gu_chunk[local_b * tile_len..(local_b + 1) * tile_len];
                            let g_base = b * curve_g_stride;
                            for t in 0..tile_len {
                                let idx = tile_start + t;
                                let g_sample = &grad_out
                                    [g_base + idx * sample_stride..g_base + (idx + 1) * sample_stride];
                                gu_b[t] = accumulate_curve_ders_point_vjp_precomputed(
                                    cp_b,
                                    w_b,
                                    dim,
                                    spans_s[t] - degree,
                                    p1,
                                    order,
                                    du_eval,
                                    du_vjp,
                                    &nders_s[t * nders_row_len..(t + 1) * nders_row_len],
                                    scales_s[t],
                                    params[idx],
                                    force_w_norm,
                                    g_sample,
                                    &mut ad,
                                    &mut wd,
                                    &mut cd,
                                    &mut bar_c,
                                    &mut bar_a,
                                    &mut bar_w,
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
            let gu_b = &gu_active[b * tile_len..(b + 1) * tile_len];
            for t in 0..tile_len {
                grad_u[tile_start + t] += gu_b[t];
            }
        }
        tile_start += tile_len;
    }

    let grad_weights = match grad_weights_work {
        None => None,
        Some(gw_work) => {
            if validated.w_layout.is_shared() && batch_size > 1 {
                let mut reduced = alloc_zero_vec(
                    num_ctrlpts,
                    "curve_eval_ders_vjp_batch grad_weights allocation failed",
                )?;
                for b in 0..batch_size {
                    let src = &gw_work[b * num_ctrlpts..(b + 1) * num_ctrlpts];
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
