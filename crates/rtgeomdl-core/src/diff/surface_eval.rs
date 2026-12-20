use super::curve_eval::scale_w;
use super::{
    checked_product_2, checked_product_3, validate_finite_slice, validate_tangent_inputs,
    SurfaceEvalVjp,
};
use crate::basis::{ders_basis_funs_with_scratch, find_span_from_hint, DersBasisScratch, Side};
use crate::error::NurbsError;
use crate::homog::pow2_max_scale;
use crate::parallel::try_map_range_chunks;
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
            return Err(NurbsError::ParameterOutOfDomain {
                u: v,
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
pub(super) fn patch_surface_weight_divisor(
    weights: &[f64],
    first_u: usize,
    first_v: usize,
    pu1: usize,
    pv1: usize,
    nv: usize,
) -> f64 {
    let mut w_min = f64::INFINITY;
    let mut w_max = 0.0_f64;
    for a in 0..pu1 {
        let row_base = (first_u + a) * nv + first_v;
        for &w in &weights[row_base..row_base + pv1] {
            let av = w.abs();
            if av < w_min {
                w_min = av;
            }
            if av > w_max {
                w_max = av;
            }
        }
    }
    if w_min >= 1e-30 && w_max <= 1e30 {
        1.0
    } else {
        pow2_max_scale(w_max)
    }
}

#[inline]
fn strip_weight_divisor_if_safe(weights: &[f64], first_u: usize, pu1: usize, nv: usize) -> Option<f64> {
    let mut w_min = f64::INFINITY;
    let mut w_max = 0.0_f64;
    for a in 0..pu1 {
        let row_base = (first_u + a) * nv;
        for &w in &weights[row_base..row_base + nv] {
            let av = w.abs();
            if av < w_min {
                w_min = av;
            }
            if av > w_max {
                w_max = av;
            }
        }
    }
    if w_min >= 1e-30 && w_max <= 1e30 {
        return Some(1.0);
    }
    let ws = pow2_max_scale(w_max);
    if w_min / ws >= 1e-250 && w_max / ws <= 1e250 {
        Some(ws)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_surface_point_vjp(
    surface: &NurbsSurface,
    u: f64,
    v: f64,
    grad_s: &[f64],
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
    let ctrlpts = surface.ctrlpts();

    let span_u = find_span_from_hint(nu - 1, pu, u, knots_u, *hint_u);
    let span_v = find_span_from_hint(nv - 1, pv, v, knots_v, *hint_v);
    *hint_u = span_u;
    *hint_v = span_v;
    ders_basis_funs_with_scratch(span_u, u, pu, 1, knots_u, nders_u, scratch_u);
    ders_basis_funs_with_scratch(span_v, v, pv, 1, knots_v, nders_v, scratch_v);

    let first_u = span_u - pu;
    let first_v = span_v - pv;
    let nu0 = &nders_u[0..pu1];
    let nu1 = &nders_u[pu1..2 * pu1];
    let nv0 = &nders_v[0..pv1];
    let nv1 = &nders_v[pv1..2 * pv1];

    match surface.weights() {
        None => {
            let mut du_acc = 0.0_f64;
            let mut dv_acc = 0.0_f64;
            for (d, &gd) in grad_s.iter().enumerate() {
                let mut su_d = 0.0_f64;
                let mut sv_d = 0.0_f64;
                for a in 0..pu1 {
                    let row = first_u + a;
                    let n_a0 = nu0[a];
                    let n_a1 = nu1[a];
                    let mut rv0 = 0.0_f64;
                    let mut rv1 = 0.0_f64;
                    for b in 0..pv1 {
                        let col = first_v + b;
                        let cp_off = (row * nv + col) * dim + d;
                        let p_d = ctrlpts[cp_off];
                        rv0 += nv0[b] * p_d;
                        rv1 += nv1[b] * p_d;
                        grad_ctrlpts[cp_off] += (n_a0 * nv0[b]) * gd;
                    }
                    su_d += n_a1 * rv0;
                    sv_d += n_a0 * rv1;
                }
                du_acc += gd * su_d;
                dv_acc += gd * sv_d;
            }
            Ok((du_acc, dv_acc))
        }
        Some(weights) => {
            let w_div = patch_surface_weight_divisor(weights, first_u, first_v, pu1, pv1, nv);
            let mut w0 = 0.0_f64;
            let mut wu = 0.0_f64;
            let mut wv = 0.0_f64;
            for a in 0..pu1 {
                let row = first_u + a;
                let mut rw0 = 0.0_f64;
                let mut rw1 = 0.0_f64;
                for b in 0..pv1 {
                    let w_ij = scale_w(weights[row * nv + first_v + b], w_div);
                    rw0 += nv0[b] * w_ij;
                    rw1 += nv1[b] * w_ij;
                }
                w0 += nu0[a] * rw0;
                wu += nu1[a] * rw0;
                wv += nu0[a] * rw1;
            }
            if !w0.is_finite() || w0 == 0.0 {
                return Err(NurbsError::ZeroRationalDenominator { u });
            }
            let inv_w0 = 1.0 / w0;
            let use_inv = inv_w0.is_finite();

            let mut du_acc = 0.0_f64;
            let mut dv_acc = 0.0_f64;
            let mut g_dot_s = 0.0_f64;

            for (d, &gd) in grad_s.iter().enumerate() {
                let mut a0_d = 0.0_f64;
                let mut au_d = 0.0_f64;
                let mut av_d = 0.0_f64;
                for a in 0..pu1 {
                    let row = first_u + a;
                    let mut ra0 = 0.0_f64;
                    let mut ra1 = 0.0_f64;
                    for b in 0..pv1 {
                        let cidx = row * nv + first_v + b;
                        let wp = scale_w(weights[cidx], w_div) * ctrlpts[cidx * dim + d];
                        ra0 += nv0[b] * wp;
                        ra1 += nv1[b] * wp;
                    }
                    a0_d += nu0[a] * ra0;
                    au_d += nu1[a] * ra0;
                    av_d += nu0[a] * ra1;
                }
                let s_d = if use_inv { a0_d * inv_w0 } else { a0_d / w0 };
                let su_d = if use_inv {
                    (au_d - wu * s_d) * inv_w0
                } else {
                    (au_d - wu * s_d) / w0
                };
                let sv_d = if use_inv {
                    (av_d - wv * s_d) * inv_w0
                } else {
                    (av_d - wv * s_d) / w0
                };
                du_acc += gd * su_d;
                dv_acc += gd * sv_d;
                g_dot_s += gd * s_d;

                for (a, &n_a0) in nu0.iter().enumerate() {
                    let row = first_u + a;
                    for (b, &m_b0) in nv0.iter().enumerate() {
                        let cidx = row * nv + first_v + b;
                        let w_ij = scale_w(weights[cidx], w_div);
                        let r_ab = if use_inv {
                            (n_a0 * m_b0 * w_ij) * inv_w0
                        } else {
                            (n_a0 * m_b0 * w_ij) / w0
                        };
                        grad_ctrlpts[cidx * dim + d] += r_ab * gd;
                    }
                }
            }

            if let Some(gw) = grad_weights {
                for (a, &n_a0) in nu0.iter().enumerate() {
                    let row = first_u + a;
                    for (b, &m_b0) in nv0.iter().enumerate() {
                        let cidx = row * nv + first_v + b;
                        let base = cidx * dim;
                        let mut g_dot_p = 0.0_f64;
                        for (d, &gd) in grad_s.iter().enumerate() {
                            g_dot_p += gd * ctrlpts[base + d];
                        }
                        let num = (n_a0 * m_b0) * (g_dot_p - g_dot_s);
                        let contrib = if use_inv { num * inv_w0 } else { num / w0 };
                        gw[cidx] += scale_w(contrib, w_div);
                    }
                }
            }

            Ok((du_acc, dv_acc))
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_surface_ders1_ctrl_vjp(
    surface: &NurbsSurface,
    u: f64,
    v: f64,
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

    let span_u = find_span_from_hint(nu - 1, pu, u, knots_u, *hint_u);
    let span_v = find_span_from_hint(nv - 1, pv, v, knots_v, *hint_v);
    *hint_u = span_u;
    *hint_v = span_v;
    ders_basis_funs_with_scratch(span_u, u, pu, 1, knots_u, nders_u, scratch_u);
    ders_basis_funs_with_scratch(span_v, v, pv, 1, knots_v, nders_v, scratch_v);

    let first_u = span_u - pu;
    let first_v = span_v - pv;
    let nu0 = &nders_u[0..pu1];
    let nu1 = &nders_u[pu1..2 * pu1];
    let nv0 = &nders_v[0..pv1];
    let nv1 = &nders_v[pv1..2 * pv1];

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
                        grad_ctrlpts[base + d] +=
                            b00 * grad_s[d] + b10 * grad_su[d] + b01 * grad_sv[d];
                    }
                }
            }
            Ok(())
        }
        Some(weights) => {
            let w_div = patch_surface_weight_divisor(weights, first_u, first_v, pu1, pv1, nv);
            let mut w0 = 0.0_f64;
            let mut wu = 0.0_f64;
            let mut wv = 0.0_f64;
            for a in 0..pu1 {
                let row = first_u + a;
                let mut rw0 = 0.0_f64;
                let mut rw1 = 0.0_f64;
                for b in 0..pv1 {
                    let w_ij = scale_w(weights[row * nv + first_v + b], w_div);
                    rw0 += nv0[b] * w_ij;
                    rw1 += nv1[b] * w_ij;
                }
                w0 += nu0[a] * rw0;
                wu += nu1[a] * rw0;
                wv += nu0[a] * rw1;
            }
            if !w0.is_finite() || w0 == 0.0 {
                return Err(NurbsError::ZeroRationalDenominator { u });
            }
            let inv_w0 = 1.0 / w0;
            let use_inv = inv_w0.is_finite();
            let wu_inv = if use_inv { wu * inv_w0 } else { wu / w0 };
            let wv_inv = if use_inv { wv * inv_w0 } else { wv / w0 };

            let mut bar_a = vec![0.0_f64; dim];
            let mut bar_au = vec![0.0_f64; dim];
            let mut bar_av = vec![0.0_f64; dim];
            let mut bar_w = 0.0_f64;
            let mut bar_wu = 0.0_f64;
            let mut bar_wv = 0.0_f64;

            for d in 0..dim {
                let mut a0_d = 0.0_f64;
                let mut au_d = 0.0_f64;
                let mut av_d = 0.0_f64;
                for a in 0..pu1 {
                    let row = first_u + a;
                    let mut ra0 = 0.0_f64;
                    let mut ra1 = 0.0_f64;
                    for b in 0..pv1 {
                        let cidx = row * nv + first_v + b;
                        let wp = scale_w(weights[cidx], w_div) * ctrlpts[cidx * dim + d];
                        ra0 += nv0[b] * wp;
                        ra1 += nv1[b] * wp;
                    }
                    a0_d += nu0[a] * ra0;
                    au_d += nu1[a] * ra0;
                    av_d += nu0[a] * ra1;
                }
                let s_d = if use_inv { a0_d * inv_w0 } else { a0_d / w0 };
                let su_d = if use_inv {
                    (au_d - wu * s_d) * inv_w0
                } else {
                    (au_d - wu * s_d) / w0
                };
                let sv_d = if use_inv {
                    (av_d - wv * s_d) * inv_w0
                } else {
                    (av_d - wv * s_d) / w0
                };

                let gs = grad_s[d];
                let gsu = grad_su[d];
                let gsv = grad_sv[d];
                let gs_eff = gs - wu_inv * gsu - wv_inv * gsv;

                bar_au[d] = if use_inv { gsu * inv_w0 } else { gsu / w0 };
                bar_av[d] = if use_inv { gsv * inv_w0 } else { gsv / w0 };
                bar_a[d] = if use_inv { gs_eff * inv_w0 } else { gs_eff / w0 };
                bar_wu -= if use_inv {
                    (gsu * s_d) * inv_w0
                } else {
                    (gsu * s_d) / w0
                };
                bar_wv -= if use_inv {
                    (gsv * s_d) * inv_w0
                } else {
                    (gsv * s_d) / w0
                };
                bar_w -= if use_inv {
                    (gs_eff * s_d + gsu * su_d + gsv * sv_d) * inv_w0
                } else {
                    (gs_eff * s_d + gsu * su_d + gsv * sv_d) / w0
                };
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
                        let ba = bar_a[d];
                        let bau = bar_au[d];
                        let bav = bar_av[d];
                        grad_ctrlpts[base + d] += w_ij * (b00 * ba + b10 * bau + b01 * bav);
                        let pd = ctrlpts[base + d];
                        dot0 += ba * pd;
                        dotu += bau * pd;
                        dotv += bav * pd;
                    }
                    if let Some(gw) = grad_weights.as_deref_mut() {
                        let contrib = b00 * (dot0 + bar_w)
                            + b10 * (dotu + bar_wu)
                            + b01 * (dotv + bar_wv);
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
            ders_basis_funs_with_scratch(span_u, u, pu, 1, knots_u, &mut nders_u, &mut scratch_u);
            ders_basis_funs_with_scratch(span_v, v, pv, 1, knots_v, &mut nders_v, &mut scratch_v);

            let first_u = span_u - pu;
            let first_v = span_v - pv;
            let nu0 = &nders_u[0..pu1];
            let nu1 = &nders_u[pu1..2 * pu1];
            let nv0 = &nders_v[0..pv1];
            let nv1 = &nders_v[pv1..2 * pv1];
            let slot = &mut out[local * dim..(local + 1) * dim];

            match weights {
                None => {
                    for (d, dst) in slot.iter_mut().enumerate() {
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
                                let p_d = ctrlpts[cp_off];
                                rv0 += nv0[b] * p_d;
                                rv1 += nv1[b] * p_d;
                                if let Some(tp) = tan_ctrlpts {
                                    rdp += nv0[b] * tp[cp_off];
                                }
                            }
                            su_d += nu1[a] * rv0;
                            sv_d += nu0[a] * rv1;
                            dp_d += nu0[a] * rdp;
                        }
                        *dst = su_d * du + sv_d * dv + dp_d;
                    }
                }
                Some(ws) => {
                    let w_div = patch_surface_weight_divisor(ws, first_u, first_v, pu1, pv1, nv);
                    let mut w0 = 0.0_f64;
                    let mut wu = 0.0_f64;
                    let mut wv = 0.0_f64;
                    let mut dw0 = 0.0_f64;
                    for a in 0..pu1 {
                        let row = first_u + a;
                        let mut rw0 = 0.0_f64;
                        let mut rw1 = 0.0_f64;
                        let mut rdw = 0.0_f64;
                        for b in 0..pv1 {
                            let cidx = row * nv + first_v + b;
                            let w_ij = scale_w(ws[cidx], w_div);
                            rw0 += nv0[b] * w_ij;
                            rw1 += nv1[b] * w_ij;
                            if let Some(tw) = tan_weights {
                                rdw += nv0[b] * scale_w(tw[cidx], w_div);
                            }
                        }
                        w0 += nu0[a] * rw0;
                        wu += nu1[a] * rw0;
                        wv += nu0[a] * rw1;
                        dw0 += nu0[a] * rdw;
                    }
                    if !w0.is_finite() || w0 == 0.0 {
                        return Err(NurbsError::ZeroRationalDenominator { u });
                    }
                    let inv_w0 = 1.0 / w0;
                    let use_inv = inv_w0.is_finite();
                    for (d, dst) in slot.iter_mut().enumerate() {
                        let mut a0_d = 0.0_f64;
                        let mut au_d = 0.0_f64;
                        let mut av_d = 0.0_f64;
                        let mut da_d = 0.0_f64;
                        for a in 0..pu1 {
                            let row = first_u + a;
                            let mut ra0 = 0.0_f64;
                            let mut ra1 = 0.0_f64;
                            let mut rda = 0.0_f64;
                            for b in 0..pv1 {
                                let cidx = row * nv + first_v + b;
                                let cp_off = cidx * dim + d;
                                let w_ij = scale_w(ws[cidx], w_div);
                                let p_d = ctrlpts[cp_off];
                                let wp = w_ij * p_d;
                                ra0 += nv0[b] * wp;
                                ra1 += nv1[b] * wp;
                                if let Some(tp) = tan_ctrlpts {
                                    rda += (nv0[b] * w_ij) * tp[cp_off];
                                }
                                if let Some(tw) = tan_weights {
                                    rda += (nv0[b] * scale_w(tw[cidx], w_div)) * p_d;
                                }
                            }
                            a0_d += nu0[a] * ra0;
                            au_d += nu1[a] * ra0;
                            av_d += nu0[a] * ra1;
                            da_d += nu0[a] * rda;
                        }
                        let s_d = if use_inv { a0_d * inv_w0 } else { a0_d / w0 };
                        let su_d = if use_inv {
                            (au_d - wu * s_d) * inv_w0
                        } else {
                            (au_d - wu * s_d) / w0
                        };
                        let sv_d = if use_inv {
                            (av_d - wv * s_d) * inv_w0
                        } else {
                            (av_d - wv * s_d) / w0
                        };
                        let ds_pw = if use_inv {
                            (da_d - dw0 * s_d) * inv_w0
                        } else {
                            (da_d - dw0 * s_d) / w0
                        };
                        *dst = su_d * du + sv_d * dv + ds_pw;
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
    let mut u_ders = vec![0.0_f64; mu * 2 * pu1];
    {
        let mut scratch = DersBasisScratch::new(pu);
        let mut hint = pu;
        for (r, &u) in us.iter().enumerate() {
            let span = find_span_from_hint(nu - 1, pu, u, knots_u, hint);
            hint = span;
            u_spans[r] = span;
            ders_basis_funs_with_scratch(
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
    let mut v_ders = vec![0.0_f64; mv * 2 * pv1];
    {
        let mut scratch = DersBasisScratch::new(pv);
        let mut hint = pv;
        for (c, &v) in vs.iter().enumerate() {
            let span = find_span_from_hint(nv - 1, pv, v, knots_v, hint);
            hint = span;
            v_spans[c] = span;
            ders_basis_funs_with_scratch(
                span,
                v,
                pv,
                1,
                knots_v,
                &mut v_ders[c * 2 * pv1..(c + 1) * 2 * pv1],
                &mut scratch,
            );
        }
    }

    let work_per_u_row = mv
        .saturating_mul(pv1)
        .saturating_mul(ncomp + 2)
        .saturating_add(nv.saturating_mul(pu1).saturating_mul(ncomp + 2))
        .saturating_add(64);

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
        let mut scratch_u = DersBasisScratch::new(pu);
        let mut scratch_v = DersBasisScratch::new(pv);
        let mut nders_u_fb = vec![0.0_f64; 2 * pu1];
        let mut nders_v_fb = vec![0.0_f64; 2 * pv1];
        let mut hint_u_fb = pu;
        let mut hint_v_fb = pv;

        for (local_r, gu_slot) in grad_u.iter_mut().enumerate() {
            let r = r_start + local_r;
            let span_u = u_spans[r];
            let first_u = span_u - pu;
            let nu0 = &u_ders[r * 2 * pu1..r * 2 * pu1 + pu1];
            let nu1 = &u_ders[r * 2 * pu1 + pu1..(r + 1) * 2 * pu1];

            let strip_w_div = weights.and_then(|ws| strip_weight_divisor_if_safe(ws, first_u, pu1, nv));
            if is_rat && strip_w_div.is_none() {
                let mut gu_r = 0.0_f64;
                for c in 0..mv {
                    let gs = &grad_out[(r * mv + c) * dim..(r * mv + c + 1) * dim];
                    let (du, dv) = accumulate_surface_point_vjp(
                        surface,
                        us[r],
                        vs[c],
                        gs,
                        &mut scratch_u,
                        &mut scratch_v,
                        &mut nders_u_fb,
                        &mut nders_v_fb,
                        &mut hint_u_fb,
                        &mut hint_v_fb,
                        &mut grad_p,
                        grad_w.as_deref_mut(),
                    )?;
                    gu_r += du;
                    grad_v[c] += dv;
                }
                *gu_slot = gu_r;
                continue;
            }
            let w_div = strip_w_div.unwrap_or(1.0);

            r0.fill(0.0);
            r1.fill(0.0);
            match weights {
                None => {
                    for a in 0..pu1 {
                        let row = first_u + a;
                        let n0_a = nu0[a];
                        let n1_a = nu1[a];
                        let row_slice = &ctrlpts[row * nv * dim..(row + 1) * nv * dim];
                        for k in 0..nv * dim {
                            let val = row_slice[k];
                            r0[k] += n0_a * val;
                            r1[k] += n1_a * val;
                        }
                    }
                }
                Some(ws) => {
                    for a in 0..pu1 {
                        let row = first_u + a;
                        let n0_a = nu0[a];
                        let n1_a = nu1[a];
                        for j in 0..nv {
                            let cidx = row * nv + j;
                            let w_ij = scale_w(ws[cidx], w_div);
                            let dst_off = j * ncomp;
                            let src_off = cidx * dim;
                            for d in 0..dim {
                                let wp = w_ij * ctrlpts[src_off + d];
                                r0[dst_off + d] += n0_a * wp;
                                r1[dst_off + d] += n1_a * wp;
                            }
                            r0[dst_off + dim] += n0_a * w_ij;
                            r1[dst_off + dim] += n1_a * w_ij;
                        }
                    }
                }
            }

            ta.fill(0.0);
            if is_rat {
                tw.fill(0.0);
            }

            let mut gu_r = 0.0_f64;
            for c in 0..mv {
                let span_v = v_spans[c];
                let first_v = span_v - pv;
                let nv0 = &v_ders[c * 2 * pv1..c * 2 * pv1 + pv1];
                let nv1 = &v_ders[c * 2 * pv1 + pv1..(c + 1) * 2 * pv1];
                let gs = &grad_out[(r * mv + c) * dim..(r * mv + c + 1) * dim];

                if !is_rat {
                    s_buf.fill(0.0);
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
                        return Err(NurbsError::ZeroRationalDenominator { u: us[r] });
                    }
                    let inv_w0 = 1.0 / w0;
                    let use_inv = inv_w0.is_finite();
                    let mut gv_c = 0.0_f64;
                    let mut alpha = 0.0_f64;
                    for d in 0..dim {
                        let s_d = if use_inv { s_buf[d] * inv_w0 } else { s_buf[d] / w0 };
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
                        let j = first_v + b;
                        let off = j * dim;
                        for (d, &gt) in s_buf.iter().enumerate() {
                            ta[off + d] += m0 * gt;
                        }
                        tw[j] += m0 * alpha;
                    }
                }
            }
            *gu_slot = gu_r;

            match weights {
                None => {
                    for (a, &n0_a) in nu0.iter().enumerate() {
                        let row = first_u + a;
                        let dst = &mut grad_p[row * nv * dim..(row + 1) * nv * dim];
                        for (d_val, &t_val) in dst.iter_mut().zip(ta.iter()) {
                            *d_val += n0_a * t_val;
                        }
                    }
                }
                Some(ws) => {
                    let gw = grad_w.as_deref_mut().unwrap();
                    for (a, &n0_a) in nu0.iter().enumerate() {
                        let row = first_u + a;
                        for (j, &tw_j) in tw.iter().enumerate() {
                            let cidx = row * nv + j;
                            let base = cidx * dim;
                            let ta_off = j * dim;
                            let w_ij = scale_w(ws[cidx], w_div);
                            let mut dot_tp = 0.0_f64;
                            for d in 0..dim {
                                let t_d = ta[ta_off + d];
                                grad_p[base + d] += (n0_a * w_ij) * t_d;
                                dot_tp += t_d * ctrlpts[base + d];
                            }
                            gw[cidx] += scale_w(n0_a * (dot_tp + tw_j), w_div);
                        }
                    }
                }
            }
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

            let d2 = surface.eval_ders_into_scratch(
                u,
                v,
                2,
                Side::Right,
                Side::Right,
                &mut ders_scratch,
            )?;
            let sv = &d2[dim..2 * dim];
            let svv = &d2[2 * dim..3 * dim];
            let su = &d2[3 * dim..4 * dim];
            let suv = &d2[4 * dim..5 * dim];
            let suu = &d2[6 * dim..7 * dim];

            let mut gu = 0.0_f64;
            let mut gv = 0.0_f64;
            for d in 0..dim {
                gu += gs[d] * su[d] + gsu[d] * suu[d] + gsv[d] * suv[d];
                gv += gs[d] * sv[d] + gsu[d] * suv[d] + gsv[d] * svv[d];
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
