use super::{validate_target_slice, SUPPORT_EPS};
use crate::basis::{basis_funs, ders_basis_funs_into, find_span};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::fitting::approximate::CurveConstraint;
use crate::homog::pow2_max_scale;
use crate::linalg::{solve_dense_llt, LinalgPar};

#[inline]
fn local_weight_divisor(weights: &[f64]) -> f64 {
    let mut w_min = f64::INFINITY;
    let mut w_max = 0.0_f64;
    for &w in weights {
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
fn scale_w(w: f64, divisor: f64) -> f64 {
    if divisor == 1.0 {
        w
    } else {
        w / divisor
    }
}

type ActiveRationalBasis = (usize, Vec<f64>, Vec<f64>, f64, f64);

fn active_rational_basis(curve: &NurbsCurve, u: f64) -> Result<ActiveRationalBasis, NurbsError> {
    let p = curve.degree();
    let n_ctrl = curve.num_ctrlpts();
    let span = find_span(n_ctrl - 1, p, u, curve.knots())?;
    let n_vals = basis_funs(span, u, p, curve.knots())?;
    let mut r_vals = vec![0.0_f64; p + 1];
    let (w_sum_scaled, w_div) = match curve.weights() {
        Some(weights) => {
            let first = span - p;
            let w_div = local_weight_divisor(&weights[first..=span]);
            let mut sum = 0.0_f64;
            for j in 0..=p {
                let nw = n_vals[j] * scale_w(weights[first + j], w_div);
                r_vals[j] = nw;
                sum += nw;
            }
            if !sum.is_finite() || sum <= 0.0 {
                return Err(NurbsError::ZeroRationalDenominator { u });
            }
            for v in &mut r_vals {
                *v /= sum;
            }
            (sum, w_div)
        }
        None => {
            r_vals.copy_from_slice(&n_vals);
            (1.0, 1.0)
        }
    };
    Ok((span, n_vals, r_vals, w_sum_scaled, w_div))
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
    let (span, _, r_vals, _, _) = active_rational_basis(curve, u)?;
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
    let (span, _, r_vals, _, _) = active_rational_basis(curve, u)?;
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
    let (span, n_vals, _, w_sum_scaled, w_div) = active_rational_basis(curve, u)?;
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
    let delta_scaled = beta * w_sum_scaled;
    let w0_scaled = scale_w(weights[first_index], w_div) + delta_scaled / n0;
    let w1_scaled = scale_w(weights[first_index + 1], w_div) - delta_scaled / n1;
    let w0_new = if w_div == 1.0 {
        w0_scaled
    } else {
        w0_scaled * w_div
    };
    let w1_new = if w_div == 1.0 {
        w1_scaled
    } else {
        w1_scaled * w_div
    };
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
                let (span, _, r_vals, _, _) = active_rational_basis(curve, *param)?;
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
                        let w_div = local_weight_divisor(&weights[first..=span]);
                        let mut w0 = 0.0_f64;
                        let mut w1 = 0.0_f64;
                        for j in 0..=p {
                            let wj = scale_w(weights[first + j], w_div);
                            w0 += n0[j] * wj;
                            w1 += n1[j] * wj;
                        }
                        if !w0.is_finite() || w0 <= 0.0 {
                            return Err(NurbsError::ZeroRationalDenominator { u: *param });
                        }
                        let inv_w0 = 1.0 / w0;
                        let w1_over_w0 = w1 * inv_w0;
                        for j in 0..=p {
                            let wj = scale_w(weights[first + j], w_div);
                            let r0_j = (n0[j] * wj) * inv_w0;
                            a_mat[row * n_ctrl + first + j] =
                                (n1[j] * wj) * inv_w0 - r0_j * w1_over_w0;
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
