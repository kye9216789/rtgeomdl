use crate::bezier::{bezier_to_power_matrix, horner1, power_to_bezier_matrix};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::homog::geometric_weight_scale;
use crate::knot::is_clamped;
use crate::param::safe_midpoint;
use crate::surface::NurbsSurface;

#[derive(Debug, Clone, PartialEq)]
pub struct PowerBasisSegment {
    pub degree: usize,
    pub dim: usize,
    pub u_start: f64,
    pub u_end: f64,
    pub local_domain: bool,
    pub coeffs: Vec<f64>,
    pub weight_coeffs: Option<Vec<f64>>,
}

impl PowerBasisSegment {
    pub fn eval(&self, u: f64) -> Result<Vec<f64>, NurbsError> {
        if !u.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "u",
                index: 0,
                value: u,
            });
        }
        let span = self.u_end - self.u_start;
        if !span.is_finite() || span <= 0.0 {
            return Err(NurbsError::DegenerateDomain {
                start: self.u_start,
                end: self.u_end,
            });
        }
        let t = if self.local_domain {
            (u - self.u_start) / span
        } else {
            u - self.u_start
        };
        let mut pt = horner1(&self.coeffs, self.dim, t)?;
        if let Some(ref wc) = self.weight_coeffs {
            let w_vec = horner1(wc, 1, t)?;
            let w = w_vec[0];
            if !w.is_finite() || w == 0.0 {
                return Err(NurbsError::ZeroRationalDenominator { u });
            }
            for v in &mut pt {
                *v /= w;
            }
        }
        Ok(pt)
    }
}

pub fn bspline_to_piecewise_power(
    curve: &NurbsCurve,
    local_domain: bool,
) -> Result<Vec<PowerBasisSegment>, NurbsError> {
    let clamped = if is_clamped(curve.knots(), curve.degree()) {
        curve.clone()
    } else {
        curve.clamp()?
    };
    let p = clamped.degree();
    let dim = clamped.dim();
    let n = p + 1;
    let m_mat = bezier_to_power_matrix(p);
    let segments = clamped.decompose_bezier()?;
    let mut out = Vec::with_capacity(segments.len());

    for seg in segments {
        let (u_start, u_end) = seg.domain();
        let span = u_end - u_start;
        if !span.is_finite() || span <= 0.0 {
            return Err(NurbsError::DegenerateDomain {
                start: u_start,
                end: u_end,
            });
        }
        let w_scale = match seg.weights() {
            Some(ws) => geometric_weight_scale(ws)?,
            None => 1.0,
        };
        let mut coeffs = vec![0.0_f64; n * dim];
        let mut weight_coeffs = seg.weights().map(|_| vec![0.0_f64; n]);

        for i in 0..n {
            let scale = if local_domain {
                1.0
            } else {
                let s = span.powi(-(i as i32));
                if !s.is_finite() || s == 0.0 {
                    return Err(NurbsError::InvalidRange {
                        reason: "global power-basis conversion overflows or underflows on extreme knot span",
                    });
                }
                s
            };
            for j in 0..=i {
                let mij = m_mat[i * n + j] * scale;
                if !mij.is_finite() {
                    return Err(NurbsError::InvalidRange {
                        reason: "power-basis conversion coefficient overflows finite f64",
                    });
                }
                let wj = seg.weights().map_or(1.0, |ws| {
                    if w_scale == 1.0 {
                        ws[j]
                    } else {
                        ws[j] / w_scale
                    }
                });
                for d in 0..dim {
                    coeffs[i * dim + d] += (mij * wj) * seg.ctrlpts()[j * dim + d];
                }
                if let Some(ref mut wc) = weight_coeffs {
                    wc[i] += mij * wj;
                }
            }
        }

        for (index, &val) in coeffs.iter().enumerate() {
            if !val.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "power_basis_coeffs",
                    index,
                    value: val,
                });
            }
        }
        if let Some(ref wc) = weight_coeffs {
            for (index, &val) in wc.iter().enumerate() {
                if !val.is_finite() {
                    return Err(NurbsError::NonFiniteValue {
                        context: "power_basis_weight_coeffs",
                        index,
                        value: val,
                    });
                }
            }
        }

        out.push(PowerBasisSegment {
            degree: p,
            dim,
            u_start,
            u_end,
            local_domain,
            coeffs,
            weight_coeffs,
        });
    }

    Ok(out)
}

pub fn piecewise_power_to_bspline(
    segments: &[PowerBasisSegment],
    remove_tol: f64,
) -> Result<NurbsCurve, NurbsError> {
    if segments.is_empty() {
        return Err(NurbsError::DegenerateData {
            reason: "at least one power-basis segment is required",
        });
    }
    if !remove_tol.is_finite() {
        return Err(NurbsError::NonFiniteValue {
            context: "remove_tol",
            index: 0,
            value: remove_tol,
        });
    }

    let p = segments[0].degree;
    let dim = segments[0].dim;
    let rational = segments[0].weight_coeffs.is_some();
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if p == 0 {
        return Err(NurbsError::InvalidDegree {
            degree: 0,
            num_ctrlpts: 1,
        });
    }

    let n = p + 1;
    let m_inv = power_to_bezier_matrix(p);
    let nb = segments.len();

    let mut seg_pw: Vec<Vec<f64>> = Vec::with_capacity(nb);
    let mut seg_w: Vec<Vec<f64>> = Vec::with_capacity(nb);
    let mut half_extents = Vec::with_capacity(nb);

    for (idx, seg) in segments.iter().enumerate() {
        if seg.degree != p || seg.dim != dim {
            return Err(NurbsError::InvalidParameters {
                reason: "all power-basis segments must share degree and dim",
            });
        }
        if seg.weight_coeffs.is_some() != rational {
            return Err(NurbsError::InvalidParameters {
                reason: "all power-basis segments must consistently be rational or non-rational",
            });
        }
        if seg.coeffs.len() != n * dim {
            return Err(NurbsError::ControlPointsShapeMismatch {
                dim,
                actual: seg.coeffs.len(),
            });
        }
        for (c_idx, &v) in seg.coeffs.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "power_basis_coeffs",
                    index: c_idx,
                    value: v,
                });
            }
        }
        if let Some(ref wc) = seg.weight_coeffs {
            if wc.len() != n {
                return Err(NurbsError::InvalidWeightsLength {
                    expected: n,
                    actual: wc.len(),
                });
            }
            for (w_idx, &v) in wc.iter().enumerate() {
                if !v.is_finite() {
                    return Err(NurbsError::NonFiniteValue {
                        context: "power_basis_weight_coeffs",
                        index: w_idx,
                        value: v,
                    });
                }
            }
        }
        if !seg.u_start.is_finite() || !seg.u_end.is_finite() || seg.u_end <= seg.u_start {
            return Err(NurbsError::DegenerateDomain {
                start: seg.u_start,
                end: seg.u_end,
            });
        }
        let span = seg.u_end - seg.u_start;
        if !span.is_finite() || span <= 0.0 {
            return Err(NurbsError::DegenerateDomain {
                start: seg.u_start,
                end: seg.u_end,
            });
        }
        if idx > 0 {
            // Compare against adjacent span lengths independently of the parameter origin.
            let prev_end = segments[idx - 1].u_end;
            let gap = (seg.u_start - prev_end).abs();
            let scale = span.min(prev_end - segments[idx - 1].u_start);
            if gap > 1e-9 * scale {
                return Err(NurbsError::InvalidParameters {
                    reason: "power-basis segments must have contiguous parameter domains",
                });
            }
        }

        let mut pw = vec![0.0_f64; n * dim];
        let mut ws = vec![0.0_f64; n];
        let mut half_extent = 0.0_f64;
        for i in 0..n {
            for j in 0..=i {
                let scale = if seg.local_domain {
                    1.0
                } else {
                    let s = span.powi(j as i32);
                    if !s.is_finite() {
                        return Err(NurbsError::InvalidRange {
                            reason: "global power-basis span power overflows finite f64",
                        });
                    }
                    s
                };
                let coeff = m_inv[i * n + j] * scale;
                for d in 0..dim {
                    pw[i * dim + d] += coeff * seg.coeffs[j * dim + d];
                }
                if let Some(ref wc) = seg.weight_coeffs {
                    ws[i] += coeff * wc[j];
                } else {
                    ws[i] = 1.0;
                }
            }
            if rational && (!ws[i].is_finite() || ws[i] <= 0.0) {
                return Err(NurbsError::NonPositiveWeight {
                    index: i,
                    weight: ws[i],
                });
            }
            for d in 0..dim {
                let euclid = pw[i * dim + d] / ws[i];
                if !euclid.is_finite() {
                    return Err(NurbsError::NonFiniteValue {
                        context: "power_basis_ctrlpts",
                        index: i * dim + d,
                        value: euclid,
                    });
                }
                let first = pw[d] / ws[0];
                let delta = euclid - first;
                let half_delta = if delta.is_finite() {
                    0.5 * delta
                } else {
                    0.5 * euclid - 0.5 * first
                };
                half_extent = half_extent.max(half_delta.abs());
            }
        }
        half_extents.push(half_extent);
        seg_pw.push(pw);
        seg_w.push(ws);
    }

    let total_ctrl = nb * p + 1;
    let mut ctrlpts = Vec::with_capacity(total_ctrl * dim);
    let mut weights = if rational {
        Some(Vec::with_capacity(total_ctrl))
    } else {
        None
    };

    for s in 0..nb {
        if s == 0 {
            for i in 0..n {
                let w = seg_w[s][i];
                for d in 0..dim {
                    ctrlpts.push(seg_pw[s][i * dim + d] / w);
                }
                if let Some(ref mut ws) = weights {
                    ws.push(w);
                }
            }
        } else {
            let prev_last_base = (ctrlpts.len() / dim - 1) * dim;
            let w_prev = weights.as_ref().map_or(1.0, |ws| *ws.last().unwrap());
            let w_curr = seg_w[s][0];
            // Measure join mismatch in the local scale of the adjacent control nets.
            let half_extent = half_extents[s - 1].max(half_extents[s]);
            let join_tol = (half_extent * remove_tol.max(1e-9)) * 2.0;
            for d in 0..dim {
                let p_prev = ctrlpts[prev_last_base + d];
                let p_curr = seg_pw[s][d] / w_curr;
                // Rational export/import rounds weighted coordinates before
                // dehomogenizing. Budget for two length-n multiply/add
                // contractions, per coordinate, at the endpoint's scale.
                let roundoff = if rational {
                    (4.0 * n as f64 * f64::EPSILON) * p_prev.abs().max(p_curr.abs())
                } else {
                    0.0
                };
                if (p_prev - p_curr).abs() > join_tol.max(roundoff) {
                    return Err(NurbsError::DegenerateData {
                        reason: "adjacent power-basis segments are discontinuous at shared knot",
                    });
                }
            }
            let ratio = w_prev / w_curr;
            for d in 0..dim {
                let p_prev = ctrlpts[prev_last_base + d];
                let p_curr = seg_pw[s][d] / w_curr;
                ctrlpts[prev_last_base + d] = safe_midpoint(p_prev, p_curr);
            }
            for i in 1..n {
                let w = seg_w[s][i] * ratio;
                let w_orig = seg_w[s][i];
                for d in 0..dim {
                    ctrlpts.push(seg_pw[s][i * dim + d] / w_orig);
                }
                if let Some(ref mut ws) = weights {
                    ws.push(w);
                }
            }
        }
    }

    let mut knots = Vec::with_capacity(total_ctrl + p + 1);
    for _ in 0..=p {
        knots.push(segments[0].u_start);
    }
    let mut interior_joints = Vec::with_capacity(nb.saturating_sub(1));
    for seg in segments.iter().take(nb.saturating_sub(1)) {
        let u_joint = seg.u_end;
        interior_joints.push(u_joint);
        for _ in 0..p {
            knots.push(u_joint);
        }
    }
    for _ in 0..=p {
        knots.push(segments[nb - 1].u_end);
    }

    let mut curve = NurbsCurve::new(p, dim, ctrlpts, knots, weights)?;
    if remove_tol >= 0.0 {
        for &u_joint in &interior_joints {
            let (reduced, _) = curve.remove_knot(u_joint, p, remove_tol)?;
            curve = reduced;
        }
    }
    Ok(curve)
}

fn snap_unit_knots(knots: &[f64], degree: usize, num_ctrlpts: usize, knot_tol: f64) -> Vec<f64> {
    let mut out = knots.to_vec();
    if knot_tol <= 0.0 {
        return out;
    }
    let interior_len = num_ctrlpts.saturating_sub(degree + 1);
    let mut anchor = out[degree];
    for k in out.iter_mut().skip(degree + 1).take(interior_len) {
        if (*k - anchor).abs() <= knot_tol {
            *k = anchor;
        } else {
            anchor = *k;
        }
    }
    for k in out.iter_mut().skip(degree + 1).take(interior_len) {
        if (1.0 - *k).abs() <= knot_tol {
            *k = 1.0;
        }
    }
    let mut run_len = 1usize;
    for idx in 1..out.len() {
        if out[idx] == out[idx - 1] {
            run_len += 1;
            if run_len > degree + 1 {
                return knots.to_vec();
            }
        } else {
            run_len = 1;
        }
    }
    out
}

fn normalize_or_strip_weights(ws: &[f64]) -> Result<Option<Vec<f64>>, NurbsError> {
    let mut w_min = f64::INFINITY;
    let mut w_max = f64::NEG_INFINITY;
    for &w in ws {
        if w < w_min {
            w_min = w;
        }
        if w > w_max {
            w_max = w;
        }
    }
    if w_max > 0.0 && (w_min / w_max) >= 1.0 - 1e-12 {
        return Ok(None);
    }
    let w0 = ws[0];
    let mut by_w0 = Vec::with_capacity(ws.len());
    let mut w0_ok = true;
    for &w in ws {
        let r = w / w0;
        if !r.is_finite() || r <= 0.0 {
            w0_ok = false;
            break;
        }
        by_w0.push(r);
    }
    if w0_ok {
        return Ok(Some(by_w0));
    }
    let scale = geometric_weight_scale(ws)?;
    let normalized: Vec<f64> = ws
        .iter()
        .map(|&w| if scale == 1.0 { w } else { w / scale })
        .collect();
    Ok(Some(normalized))
}

pub fn canonicalize_curve_for_exchange(
    curve: &NurbsCurve,
    knot_tol: f64,
) -> Result<NurbsCurve, NurbsError> {
    if !knot_tol.is_finite() || knot_tol < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "knot_tol must be finite and non-negative",
        });
    }
    let clamped = if is_clamped(curve.knots(), curve.degree()) {
        curve.clone()
    } else {
        curve.clamp()?
    };
    let unit = clamped.reparameterize_linear(0.0, 1.0)?;
    let p = unit.degree();
    let n_ctrl = unit.num_ctrlpts();
    let knots = snap_unit_knots(unit.knots(), p, n_ctrl, knot_tol);
    let weights = match unit.weights() {
        Some(ws) => normalize_or_strip_weights(ws)?,
        None => None,
    };

    NurbsCurve::new(p, unit.dim(), unit.ctrlpts().to_vec(), knots, weights)
}

pub fn canonicalize_surface_for_exchange(
    surface: &NurbsSurface,
    knot_tol: f64,
) -> Result<NurbsSurface, NurbsError> {
    if !knot_tol.is_finite() || knot_tol < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "knot_tol must be finite and non-negative",
        });
    }
    let clamped = surface.clamp()?;
    let unit_u = clamped.reparameterize_linear_u(0.0, 1.0)?;
    let unit = unit_u.reparameterize_linear_v(0.0, 1.0)?;
    let pu = unit.degree_u();
    let pv = unit.degree_v();
    let nu = unit.num_ctrlpts_u();
    let nv = unit.num_ctrlpts_v();
    let knots_u = snap_unit_knots(unit.knots_u(), pu, nu, knot_tol);
    let knots_v = snap_unit_knots(unit.knots_v(), pv, nv, knot_tol);
    let weights = match unit.weights() {
        Some(ws) => normalize_or_strip_weights(ws)?,
        None => None,
    };

    NurbsSurface::new(
        pu,
        pv,
        nu,
        nv,
        unit.dim(),
        unit.ctrlpts().to_vec(),
        knots_u,
        knots_v,
        weights,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conics::make_nurbs_circle;

    #[test]
    fn test_s6_6_bspline_power_roundtrip_c2_and_rational_and_c0_kink() {
        let ctrlpts = vec![
            0.0, 0.0, 0.0, 1.0, 2.0, 0.5, 2.5, 2.5, -0.3, 4.0, 1.0, 0.8, 5.5, 2.2, 0.1, 7.0, 0.0,
            -0.4,
        ];
        let knots = vec![0.0, 0.0, 0.0, 0.0, 0.35, 0.72, 1.0, 1.0, 1.0, 1.0];
        let crv = NurbsCurve::new(3, 3, ctrlpts, knots, None).unwrap();

        for local_domain in [true, false] {
            let segs = bspline_to_piecewise_power(&crv, local_domain).unwrap();
            assert_eq!(segs.len(), 3);
            for seg in &segs {
                for step in 0..=8 {
                    let u = seg.u_start + (seg.u_end - seg.u_start) * (step as f64 / 8.0);
                    let p_pow = seg.eval(u).unwrap();
                    let p_bs = crv.eval(u).unwrap();
                    for d in 0..3 {
                        assert!((p_pow[d] - p_bs[d]).abs() < 1e-12);
                    }
                }
            }
            let recovered = piecewise_power_to_bspline(&segs, 1e-10).unwrap();
            assert_eq!(recovered.knots().len(), crv.knots().len());
            for step in 0..=20 {
                let u = step as f64 / 20.0;
                let a = crv.eval(u).unwrap();
                let b = recovered.eval(u).unwrap();
                for d in 0..3 {
                    assert!((a[d] - b[d]).abs() < 1e-10);
                }
            }
        }

        let circle = make_nurbs_circle(
            &[0.0, 0.0, 0.0],
            &[1.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0],
            2.0,
            0.0,
            std::f64::consts::PI,
        )
        .unwrap();
        let rat_segs = bspline_to_piecewise_power(&circle, false).unwrap();
        for seg in &rat_segs {
            let u = 0.5 * (seg.u_start + seg.u_end);
            let a = seg.eval(u).unwrap();
            let b = circle.eval(u).unwrap();
            for d in 0..3 {
                assert!((a[d] - b[d]).abs() < 1e-12);
            }
        }
        let rec_circle = piecewise_power_to_bspline(&rat_segs, 1e-10).unwrap();
        for step in 0..=20 {
            let u = step as f64 / 20.0;
            let a = circle.eval(u).unwrap();
            let b = rec_circle.eval(u).unwrap();
            for d in 0..3 {
                assert!((a[d] - b[d]).abs() < 1e-10);
            }
        }

        let kink_cp = vec![0.0, 0.0, 1.0, 2.0, 2.0, 0.0, 3.0, 2.0, 4.0, 0.0];
        let kink_kv = vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0];
        let kink_crv = NurbsCurve::new(2, 2, kink_cp, kink_kv, None).unwrap();
        let kink_segs = bspline_to_piecewise_power(&kink_crv, true).unwrap();
        let rec_kink = piecewise_power_to_bspline(&kink_segs, 1e-10).unwrap();
        assert_eq!(rec_kink.knots().len(), kink_crv.knots().len());
    }

    #[test]
    fn test_s12_canonicalize_curve_for_exchange() {
        let ctrlpts = vec![0.0, 0.0, 1.0, 2.0, 2.0, 1.0, 3.0, 0.0, 4.0, 1.5];
        let knots = vec![-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let weights = vec![2.5, 3.0, 1.5, 4.0, 2.0];
        let unclamped = NurbsCurve::new(2, 2, ctrlpts, knots, Some(weights)).unwrap();

        let canon = canonicalize_curve_for_exchange(&unclamped, 1e-12).unwrap();
        assert!(is_clamped(canon.knots(), canon.degree()));
        assert_eq!(canon.domain(), (0.0, 1.0));
        assert!((canon.weights().unwrap()[0] - 1.0).abs() < 1e-15);

        let (u0, u1) = unclamped.domain();
        for step in 0..=16 {
            let t = step as f64 / 16.0;
            let u = u0 + t * (u1 - u0);
            let a = unclamped.eval(u).unwrap();
            let b = canon.eval(t).unwrap();
            assert!((a[0] - b[0]).abs() < 1e-11);
            assert!((a[1] - b[1]).abs() < 1e-11);
        }
    }

    #[test]
    fn test_s12_canonicalize_surface_for_exchange() {
        let nu = 5usize;
        let nv = 4usize;
        let mut ctrlpts = Vec::with_capacity(nu * nv * 3);
        let mut weights = Vec::with_capacity(nu * nv);
        for i in 0..nu {
            for j in 0..nv {
                let x = i as f64 * 1.1;
                let y = j as f64 * 0.9;
                let z = (x * 0.4).sin() + (y * 0.5).cos();
                ctrlpts.extend_from_slice(&[x, y, z]);
                weights.push(1.5 + 0.3 * i as f64 + 0.2 * j as f64);
            }
        }
        let knots_u = vec![-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let knots_v = vec![10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0];
        let unclamped = NurbsSurface::new(
            2,
            2,
            nu,
            nv,
            3,
            ctrlpts.clone(),
            knots_u.clone(),
            knots_v.clone(),
            Some(weights),
        )
        .unwrap();

        let canon = canonicalize_surface_for_exchange(&unclamped, 1e-12).unwrap();
        assert!(canon.is_clamped_u());
        assert!(canon.is_clamped_v());
        assert_eq!(canon.domain_u(), (0.0, 1.0));
        assert_eq!(canon.domain_v(), (0.0, 1.0));
        assert!((canon.weights().unwrap()[0] - 1.0).abs() < 1e-15);

        let (u0, u1) = unclamped.domain_u();
        let (v0, v1) = unclamped.domain_v();
        for su in 0..=8 {
            let tu = su as f64 / 8.0;
            let u = u0 + tu * (u1 - u0);
            for sv in 0..=8 {
                let tv = sv as f64 / 8.0;
                let v = v0 + tv * (v1 - v0);
                let a = unclamped.eval(u, v).unwrap();
                let b = canon.eval(tu, tv).unwrap();
                for d in 0..3 {
                    assert!((a[d] - b[d]).abs() < 1e-11);
                }
            }
        }

        let const_w = vec![7.5; nu * nv];
        let srf_const = NurbsSurface::new(
            2,
            2,
            nu,
            nv,
            3,
            ctrlpts.clone(),
            knots_u.clone(),
            knots_v.clone(),
            Some(const_w),
        )
        .unwrap();
        let canon_const = canonicalize_surface_for_exchange(&srf_const, 1e-12).unwrap();
        assert!(canon_const.weights().is_none());
        assert!(!canon_const.is_rational());

        let near_w: Vec<f64> = (0..nu * nv)
            .map(|k| 1000.0 + (k as f64) * 1e-11)
            .collect();
        let srf_near = NurbsSurface::new(
            2,
            2,
            nu,
            nv,
            3,
            ctrlpts,
            knots_u,
            knots_v,
            Some(near_w),
        )
        .unwrap();
        let canon_near = canonicalize_surface_for_exchange(&srf_near, 1e-12).unwrap();
        assert!(canon_near.weights().is_none());

        assert!(matches!(
            canonicalize_surface_for_exchange(&unclamped, -1.0),
            Err(NurbsError::InvalidRange { .. })
        ));
    }

    fn line_arc(start: f64, end: f64, x: f64) -> PowerBasisSegment {
        PowerBasisSegment {
            degree: 1,
            dim: 2,
            u_start: start,
            u_end: end,
            local_domain: true,
            coeffs: vec![x, 0., 1., 0.],
            weight_coeffs: None,
        }
    }

    #[test]
    fn power_basis_parameter_gaps_and_overlaps_are_translation_invariant() {
        for origin in [0., 2.0_f64.powi(40)] {
            for offset in [1., -0.5, 2.0_f64.powi(-12), -2.0_f64.powi(-12)] {
                let arcs = [
                    line_arc(origin, origin + 1., 0.),
                    line_arc(origin + 1. + offset, origin + 3., 1.),
                ];
                let result = piecewise_power_to_bspline(&arcs, -1.);
                assert!(
                    matches!(result, Err(NurbsError::InvalidParameters { .. })),
                    "origin {origin}, offset {offset}: {result:?}"
                );
            }
            let arcs = [
                line_arc(origin, origin + 1., 0.),
                line_arc(origin + 1., origin + 3., 1.),
            ];
            let curve = piecewise_power_to_bspline(&arcs, -1.).unwrap();
            for (delta, expected) in [(0., 0.), (0.5, 0.5), (1., 1.), (2., 1.5), (3., 2.)] {
                assert_eq!(curve.eval(origin + delta).unwrap(), [expected, 0.]);
            }
        }
    }

    #[test]
    fn power_basis_spatial_join_is_translation_invariant() {
        for x in [0., 2.0_f64.powi(40)] {
            for mismatch in [1., 2.0_f64.powi(-12), -2.0_f64.powi(-12)] {
                let arcs = [line_arc(0., 1., x), line_arc(1., 2., x + 1. + mismatch)];
                let result = piecewise_power_to_bspline(&arcs, -1.);
                assert!(
                    matches!(result, Err(NurbsError::DegenerateData { .. })),
                    "x {x}, mismatch {mismatch}: {result:?}"
                );
            }
            // Explicit rational arcs with equal weights still reject a resolved gap.
            let mut arcs = [line_arc(0., 1., x), line_arc(1., 2., x + 2.)];
            for arc in &mut arcs {
                arc.weight_coeffs = Some(vec![1., 0.]);
            }
            assert!(matches!(
                piecewise_power_to_bspline(&arcs, -1.),
                Err(NurbsError::DegenerateData { .. })
            ));
            let arcs = [line_arc(0., 1., x), line_arc(1., 2., x + 1.)];
            let curve = piecewise_power_to_bspline(&arcs, -1.).unwrap();
            for delta in [0., 0.5, 1., 1.5, 2.] {
                let point = curve.eval(delta).unwrap();
                assert_eq!([point[0] - x, point[1]], [delta, 0.]);
            }
        }
    }
    #[test]
    fn translated_rational_power_roundtrip_preserves_local_geometry() {
        let mut max_err = [0.0_f64; 2];
        for origin in [0., 2.0_f64.powi(40)] {
            for i in 1..=100 {
                let weights = [0.9, i as f64 / 17., 1.1, 0.7, 1.3];
                let curve = NurbsCurve::new(
                    2,
                    2,
                    (0..5)
                        .flat_map(|j| [origin + j as f64, 0.5 * (j % 2) as f64])
                        .collect(),
                    vec![0., 0., 0., 0.5, 0.5, 1., 1., 1.],
                    Some(weights.to_vec()),
                )
                .unwrap();
                for local in [true, false] {
                    let arcs = bspline_to_piecewise_power(&curve, local).unwrap();
                    let recovered = piecewise_power_to_bspline(&arcs, -1.).unwrap_or_else(|e| {
                        panic!("origin {origin}, weights {weights:?}, local={local}: {e}")
                    });
                    for j in 0..=32 {
                        let u = j as f64 / 32.;
                        let start = if u <= 0.5 { 0 } else { 2 };
                        let t = 2. * u - (start / 2) as f64;
                        let b = [(1. - t).powi(2), 2. * t * (1. - t), t * t];
                        let mut expected = [0.; 2];
                        let mut denominator = 0.;
                        for (k, basis) in b.into_iter().enumerate() {
                            let id = start + k;
                            let bw = basis * weights[id];
                            denominator += bw;
                            expected[0] += bw * id as f64;
                            expected[1] += bw * 0.5 * (id % 2) as f64;
                        }
                        let actual = recovered.eval(u).unwrap();
                        let x_ulp = origin.next_up() - origin;
                        for (d, (v, tol)) in
                            [(actual[0] - origin, 8. * x_ulp + 2e-13), (actual[1], 2e-13)]
                                .into_iter()
                                .enumerate()
                        {
                            let err = (v - expected[d] / denominator).abs();
                            assert!(
                                err < tol,
                                "origin {origin}, i {i}, local={local}, u={u}, d={d}, err={err}"
                            );
                            max_err[d] = max_err[d].max(err);
                        }
                    }
                }
            }
        }
        eprintln!("translated power roundtrip maximum coordinate errors: {max_err:?}");
    }
}
