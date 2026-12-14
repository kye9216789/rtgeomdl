use crate::basis::{basis_funs, ders_basis_funs_into, find_span};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::fitting::approximate::CurveConstraint;
use crate::linalg::{solve_dense_llt, LinalgPar};

const SUPPORT_EPS: f64 = 1e-14;

fn active_rational_basis(
    curve: &NurbsCurve,
    u: f64,
) -> Result<(usize, Vec<f64>, Vec<f64>, f64), NurbsError> {
    let p = curve.degree();
    let n_ctrl = curve.num_ctrlpts();
    let span = find_span(n_ctrl - 1, p, u, curve.knots())?;
    let n_vals = basis_funs(span, u, p, curve.knots())?;
    let mut r_vals = vec![0.0_f64; p + 1];
    let w_sum = match curve.weights() {
        Some(weights) => {
            let mut sum = 0.0_f64;
            for j in 0..=p {
                let idx = span - p + j;
                let nw = n_vals[j] * weights[idx];
                r_vals[j] = nw;
                sum += nw;
            }
            if !sum.is_finite() || sum <= 0.0 {
                return Err(NurbsError::ZeroRationalDenominator { u });
            }
            for v in &mut r_vals {
                *v /= sum;
            }
            sum
        }
        None => {
            r_vals.copy_from_slice(&n_vals);
            1.0
        }
    };
    Ok((span, n_vals, r_vals, w_sum))
}

fn validate_target_slice(target: &[f64], dim: usize, context: &'static str) -> Result<(), NurbsError> {
    if target.len() != dim {
        return Err(NurbsError::OutputBufferMismatch {
            expected: dim,
            actual: target.len(),
        });
    }
    for (idx, &v) in target.iter().enumerate() {
        if !v.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context,
                index: idx,
                value: v,
            });
        }
    }
    Ok(())
}

pub fn reposition_point(
    curve: &NurbsCurve,
    u: f64,
    ctrlpt_index: usize,
    target: &[f64],
) -> Result<NurbsCurve, NurbsError> {
    let dim = curve.dim();
    let n_ctrl = curve.num_ctrlpts();
    if ctrlpt_index >= n_ctrl {
        return Err(NurbsError::InvalidBasisIndex {
            index: ctrlpt_index,
            max_index: n_ctrl - 1,
        });
    }
    validate_target_slice(target, dim, "target")?;

    let p = curve.degree();
    let (span, _, r_vals, _) = active_rational_basis(curve, u)?;
    let first = span - p;
    if ctrlpt_index < first || ctrlpt_index > span {
        return Err(NurbsError::InvalidRange {
            reason: "parameter u is outside the support of ctrlpt_index",
        });
    }
    let alpha = r_vals[ctrlpt_index - first];
    if alpha <= SUPPORT_EPS {
        return Err(NurbsError::InvalidRange {
            reason: "rational basis function vanishes at u for ctrlpt_index",
        });
    }

    let current = curve.eval(u)?;
    let mut new_ctrlpts = curve.ctrlpts().to_vec();
    let base = ctrlpt_index * dim;
    for d in 0..dim {
        new_ctrlpts[base + d] += (target[d] - current[d]) / alpha;
    }

    NurbsCurve::new(
        p,
        dim,
        new_ctrlpts,
        curve.knots().to_vec(),
        curve.weights().map(|w| w.to_vec()),
    )
}

pub fn modify_weight(
    curve: &NurbsCurve,
    u: f64,
    ctrlpt_index: usize,
    alpha: f64,
) -> Result<NurbsCurve, NurbsError> {
    let n_ctrl = curve.num_ctrlpts();
    if ctrlpt_index >= n_ctrl {
        return Err(NurbsError::InvalidBasisIndex {
            index: ctrlpt_index,
            max_index: n_ctrl - 1,
        });
    }
    if !alpha.is_finite() {
        return Err(NurbsError::NonFiniteValue {
            context: "alpha",
            index: 0,
            value: alpha,
        });
    }
    if alpha >= 1.0 {
        return Err(NurbsError::InvalidRange {
            reason: "alpha must be strictly less than 1.0 (control point is unreachable with finite weight)",
        });
    }

    let p = curve.degree();
    let (span, _, r_vals, _) = active_rational_basis(curve, u)?;
    let first = span - p;
    if ctrlpt_index < first || ctrlpt_index > span {
        return Err(NurbsError::InvalidRange {
            reason: "parameter u is outside the support of ctrlpt_index",
        });
    }
    let rk = r_vals[ctrlpt_index - first];
    if rk <= SUPPORT_EPS {
        return Err(NurbsError::InvalidRange {
            reason: "rational basis function vanishes at u for ctrlpt_index",
        });
    }

    let denom = rk * (1.0 - alpha);
    let numer = rk + alpha * (1.0 - rk);
    if !numer.is_finite() || !denom.is_finite() || denom <= 0.0 || numer <= 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "requested alpha requires a non-positive weight",
        });
    }

    let mut weights = curve
        .weights()
        .map(|w| w.to_vec())
        .unwrap_or_else(|| vec![1.0_f64; n_ctrl]);
    let new_wk = weights[ctrlpt_index] * (numer / denom);
    if !new_wk.is_finite() || new_wk <= 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "computed modified weight is non-positive or non-finite",
        });
    }
    weights[ctrlpt_index] = new_wk;

    NurbsCurve::new(
        p,
        curve.dim(),
        curve.ctrlpts().to_vec(),
        curve.knots().to_vec(),
        Some(weights),
    )
}

pub fn modify_two_weights(
    curve: &NurbsCurve,
    u: f64,
    first_index: usize,
    beta: f64,
) -> Result<NurbsCurve, NurbsError> {
    let n_ctrl = curve.num_ctrlpts();
    if first_index + 1 >= n_ctrl {
        return Err(NurbsError::InvalidBasisIndex {
            index: first_index + 1,
            max_index: n_ctrl - 1,
        });
    }
    if !beta.is_finite() {
        return Err(NurbsError::NonFiniteValue {
            context: "beta",
            index: 0,
            value: beta,
        });
    }

    let p = curve.degree();
    let (span, n_vals, _, w_sum) = active_rational_basis(curve, u)?;
    let first = span - p;
    if first_index < first || first_index + 1 > span {
        return Err(NurbsError::InvalidRange {
            reason: "parameter u must lie in the common support of first_index and first_index + 1",
        });
    }

    let n0 = n_vals[first_index - first];
    let n1 = n_vals[first_index + 1 - first];
    if n0 <= SUPPORT_EPS || n1 <= SUPPORT_EPS {
        return Err(NurbsError::InvalidRange {
            reason: "basis functions for neighboring control points vanish at u",
        });
    }

    let mut weights = curve
        .weights()
        .map(|w| w.to_vec())
        .unwrap_or_else(|| vec![1.0_f64; n_ctrl]);
    let delta = beta * w_sum;
    let w0_new = weights[first_index] + delta / n0;
    let w1_new = weights[first_index + 1] - delta / n1;
    if !w0_new.is_finite() || !w1_new.is_finite() || w0_new <= 0.0 || w1_new <= 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "requested beta requires non-positive neighboring weights",
        });
    }
    weights[first_index] = w0_new;
    weights[first_index + 1] = w1_new;

    NurbsCurve::new(
        p,
        curve.dim(),
        curve.ctrlpts().to_vec(),
        curve.knots().to_vec(),
        Some(weights),
    )
}

pub fn constrained_modify(
    curve: &NurbsCurve,
    constraints: &[CurveConstraint],
) -> Result<NurbsCurve, NurbsError> {
    if constraints.is_empty() {
        return Ok(curve.clone());
    }

    let p = curve.degree();
    let dim = curve.dim();
    let n_ctrl = curve.num_ctrlpts();
    let m = constraints.len();
    if m > n_ctrl {
        return Err(NurbsError::SingularSystem { rcond: 0.0 });
    }

    let mut a_mat = vec![0.0_f64; m * n_ctrl];
    let mut delta_c = vec![0.0_f64; m * dim];
    let mut ders_buf = vec![0.0_f64; 2 * (p + 1)];

    for (row, constraint) in constraints.iter().enumerate() {
        match constraint {
            CurveConstraint::Point { param, coords } => {
                validate_target_slice(coords, dim, "constraint_coords")?;
                let (span, _, r_vals, _) = active_rational_basis(curve, *param)?;
                let first = span - p;
                for j in 0..=p {
                    a_mat[row * n_ctrl + first + j] = r_vals[j];
                }
                let cur = curve.eval(*param)?;
                for d in 0..dim {
                    delta_c[row * dim + d] = coords[d] - cur[d];
                }
            }
            CurveConstraint::FirstDeriv { param, deriv } => {
                validate_target_slice(deriv, dim, "constraint_deriv")?;
                let span = find_span(n_ctrl - 1, p, *param, curve.knots())?;
                ders_basis_funs_into(span, *param, p, 1, curve.knots(), &mut ders_buf)?;
                let n0 = &ders_buf[..p + 1];
                let n1 = &ders_buf[p + 1..2 * (p + 1)];
                let first = span - p;
                match curve.weights() {
                    Some(weights) => {
                        let mut w0 = 0.0_f64;
                        let mut w1 = 0.0_f64;
                        for j in 0..=p {
                            let wj = weights[first + j];
                            w0 += n0[j] * wj;
                            w1 += n1[j] * wj;
                        }
                        if !w0.is_finite() || w0 <= 0.0 {
                            return Err(NurbsError::ZeroRationalDenominator { u: *param });
                        }
                        let inv_w0_sq = 1.0 / (w0 * w0);
                        for j in 0..=p {
                            let wj = weights[first + j];
                            a_mat[row * n_ctrl + first + j] =
                                (n1[j] * wj * w0 - n0[j] * wj * w1) * inv_w0_sq;
                        }
                    }
                    None => {
                        for j in 0..=p {
                            a_mat[row * n_ctrl + first + j] = n1[j];
                        }
                    }
                }
                let cur_ders = curve.eval_ders(*param, 1)?;
                for d in 0..dim {
                    delta_c[row * dim + d] = deriv[d] - cur_ders[dim + d];
                }
            }
        }
    }

    let mut gram = vec![0.0_f64; m * m];
    for i in 0..m {
        for j in i..m {
            let mut sum = 0.0_f64;
            let row_i = &a_mat[i * n_ctrl..(i + 1) * n_ctrl];
            let row_j = &a_mat[j * n_ctrl..(j + 1) * n_ctrl];
            for k in 0..n_ctrl {
                sum += row_i[k] * row_j[k];
            }
            gram[i * m + j] = sum;
            gram[j * m + i] = sum;
        }
    }

    let y = solve_dense_llt(&gram, m, &delta_c, dim, LinalgPar::Seq)
        .map_err(|_| NurbsError::SingularSystem { rcond: 0.0 })?;

    let mut new_ctrlpts = curve.ctrlpts().to_vec();
    for k in 0..n_ctrl {
        let base = k * dim;
        for row in 0..m {
            let a_rk = a_mat[row * n_ctrl + k];
            if a_rk != 0.0 {
                for d in 0..dim {
                    new_ctrlpts[base + d] += a_rk * y[row * dim + d];
                }
            }
        }
    }

    NurbsCurve::new(
        p,
        dim,
        new_ctrlpts,
        curve.knots().to_vec(),
        curve.weights().map(|w| w.to_vec()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conics::make_nurbs_circle;

    fn sample_cubic_curve() -> NurbsCurve {
        let ctrlpts = vec![
            0.0, 0.0, 0.0, 1.0, 2.0, 0.5, 2.0, 3.0, -0.5, 3.5, 1.0, 1.0, 5.0, 2.0, 0.0, 6.0, 0.0,
            0.5, 7.0, -1.0, 0.0,
        ];
        let knots = vec![0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0];
        let weights = vec![1.0, 1.2, 0.8, 1.5, 0.9, 1.1, 1.0];
        NurbsCurve::new(3, 3, ctrlpts, knots, Some(weights)).unwrap()
    }

    #[test]
    fn test_s11_2_reposition_point_exact_and_local() {
        let crv = sample_cubic_curve();
        let u_bar = 0.5;
        let orig = crv.eval(u_bar).unwrap();
        let target = [orig[0] + 0.3, orig[1] - 0.4, orig[2] + 0.2];
        let moved = reposition_point(&crv, u_bar, 4, &target).unwrap();

        let hit = moved.eval(u_bar).unwrap();
        for d in 0..3 {
            assert!((hit[d] - target[d]).abs() < 1e-12);
        }

        let u_outside = 0.05;
        let p_before = crv.eval(u_outside).unwrap();
        let p_after = moved.eval(u_outside).unwrap();
        for d in 0..3 {
            assert!((p_before[d] - p_after[d]).abs() < 1e-15);
        }

        assert!(matches!(
            reposition_point(&crv, 0.05, 6, &target),
            Err(NurbsError::InvalidRange { .. })
        ));
    }

    #[test]
    fn test_s11_3_1_and_s11_3_2_weight_modification_invariants_and_bounds() {
        let crv = sample_cubic_curve();
        let u_bar = 0.5;
        let c0 = crv.eval(u_bar).unwrap();
        let pk = &crv.ctrlpts()[4 * 3..5 * 3];

        for &alpha in &[0.35, -0.1] {
            let mod_crv = modify_weight(&crv, u_bar, 4, alpha).unwrap();
            let c1 = mod_crv.eval(u_bar).unwrap();
            for d in 0..3 {
                let expected = (1.0 - alpha) * c0[d] + alpha * pk[d];
                assert!((c1[d] - expected).abs() < 1e-12);
            }
            let p_out0 = crv.eval(0.05).unwrap();
            let p_out1 = mod_crv.eval(0.05).unwrap();
            for d in 0..3 {
                assert!((p_out0[d] - p_out1[d]).abs() < 1e-15);
            }
        }

        assert!(matches!(
            modify_weight(&crv, u_bar, 3, 1.0),
            Err(NurbsError::InvalidRange { .. })
        ));
        assert!(matches!(
            modify_weight(&crv, u_bar, 3, -10.0),
            Err(NurbsError::InvalidRange { .. })
        ));

        let k = 3;
        let p_k = &crv.ctrlpts()[k * 3..(k + 1) * 3];
        let p_k1 = &crv.ctrlpts()[(k + 1) * 3..(k + 2) * 3];
        let beta = 0.08;
        let mod2 = modify_two_weights(&crv, u_bar, k, beta).unwrap();
        let c2 = mod2.eval(u_bar).unwrap();
        for d in 0..3 {
            let expected = c0[d] + beta * (p_k[d] - p_k1[d]);
            assert!((c2[d] - expected).abs() < 1e-12);
        }

        assert!(matches!(
            modify_two_weights(&crv, u_bar, k, 2.0),
            Err(NurbsError::InvalidRange { .. })
        ));
    }

    #[test]
    fn test_s11_5_constrained_modify_exact_and_singular_guard() {
        let crv = sample_cubic_curve();
        let u1 = 0.3;
        let u2 = 0.7;
        let p1 = crv.eval(u1).unwrap();
        let d2 = crv.eval_ders(u2, 1).unwrap();
        let target_p1 = vec![p1[0] + 0.15, p1[1] + 0.25, p1[2] - 0.1];
        let target_d2 = vec![d2[3] + 0.2, d2[4] - 0.1, d2[5] + 0.05];

        let constraints = vec![
            CurveConstraint::Point {
                param: u1,
                coords: target_p1.clone(),
            },
            CurveConstraint::FirstDeriv {
                param: u2,
                deriv: target_d2.clone(),
            },
        ];
        let modified = constrained_modify(&crv, &constraints).unwrap();
        let hit_p1 = modified.eval(u1).unwrap();
        let hit_d2 = modified.eval_ders(u2, 1).unwrap();
        for d in 0..3 {
            assert!((hit_p1[d] - target_p1[d]).abs() < 1e-12);
            assert!((hit_d2[3 + d] - target_d2[d]).abs() < 1e-12);
        }

        let circle = make_nurbs_circle(&[0.0, 0.0], &[1.0, 0.0], &[0.0, 1.0], 1.0, 0.0, 1.5).unwrap();
        let c_mid = circle.eval(0.5).unwrap();
        let moved_circle = constrained_modify(
            &circle,
            &[CurveConstraint::Point {
                param: 0.5,
                coords: vec![c_mid[0] + 0.1, c_mid[1] + 0.1],
            }],
        )
        .unwrap();
        let hit_circle = moved_circle.eval(0.5).unwrap();
        assert!((hit_circle[0] - (c_mid[0] + 0.1)).abs() < 1e-12);
        assert!((hit_circle[1] - (c_mid[1] + 0.1)).abs() < 1e-12);

        let conflicting = vec![
            CurveConstraint::Point {
                param: 0.5,
                coords: vec![1.0, 2.0, 3.0],
            },
            CurveConstraint::Point {
                param: 0.5,
                coords: vec![4.0, 5.0, 6.0],
            },
        ];
        assert!(matches!(
            constrained_modify(&crv, &conflicting),
            Err(NurbsError::SingularSystem { .. })
        ));
    }
}
