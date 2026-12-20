use super::{eval_curve_from_cache, q_to_ctrlpts, solve_q_given_weights, BasisRowCache};
use crate::error::NurbsError;
use crate::linalg::{BandedCholesky, SymBandedMatrix};

#[allow(clippy::too_many_arguments)]
pub(super) fn sk_algebraic_init(
    cache: &BasisRowCache,
    points: &[f64],
    dim: usize,
    degree: usize,
    num_ctrlpts: usize,
    knots: &[f64],
    pin_direct: bool,
    fix_last_weight: bool,
    max_weight_ratio: f64,
    fairness: Option<(&SymBandedMatrix, f64)>,
) -> Result<Vec<f64>, NurbsError> {
    let m = cache.spans.len();
    let stride_var = dim + 1;

    let mut var_of_q = vec![None; num_ctrlpts * dim];
    let mut var_of_w = vec![None; num_ctrlpts];
    let mut next_var = 0usize;
    for i in 0..num_ctrlpts {
        let q_fixed = pin_direct && (i == 0 || i == num_ctrlpts - 1);
        if !q_fixed {
            for d in 0..dim {
                var_of_q[i * dim + d] = Some(next_var);
                next_var += 1;
            }
        }
        let w_fixed = i == 0 || (fix_last_weight && i == num_ctrlpts - 1);
        if !w_fixed {
            var_of_w[i] = Some(next_var);
            next_var += 1;
        }
    }
    let n_vars = next_var;
    if n_vars == 0 {
        return Ok(vec![1.0_f64; num_ctrlpts]);
    }

    let bw = ((degree + 1) * stride_var).min(n_vars.saturating_sub(1));
    let mut weights = vec![1.0_f64; num_ctrlpts];
    let mut best_weights = weights.clone();
    let (q0, _, _) = solve_q_given_weights(
        cache,
        points,
        dim,
        degree,
        num_ctrlpts,
        knots,
        &weights,
        fairness,
        pin_direct,
    )?;
    let p0 = q_to_ctrlpts(&q0, &weights, dim);
    let (eval0, _) = eval_curve_from_cache(cache, &p0, &weights, dim);
    let mut best_sse: f64 = eval0
        .iter()
        .zip(points.iter())
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum();

    let w_min = 1.0 / max_weight_ratio;
    let w_max = max_weight_ratio;
    let last_cp = num_ctrlpts - 1;
    let last_pt = m - 1;

    for _sk_iter in 0..5 {
        let mut h = SymBandedMatrix::new(n_vars, bw);
        let mut rhs = vec![0.0_f64; n_vars];

        for k in 0..m {
            let (col_start, basis) = cache.row(k);
            let mut w_prev = 0.0_f64;
            for (j, &nb) in basis.iter().enumerate() {
                w_prev += weights[col_start + j] * nb;
            }
            let inv_w = if w_prev.abs() > 1e-12 {
                1.0 / w_prev
            } else {
                1.0
            };
            let pt = &points[k * dim..(k + 1) * dim];

            for d in 0..dim {
                let mut entries: Vec<(usize, f64)> = Vec::with_capacity(2 * (degree + 1));
                let mut fixed_val = 0.0_f64;
                for (j, &nb) in basis.iter().enumerate() {
                    let i = col_start + j;
                    let c_q = nb * inv_w;
                    let c_w = -nb * pt[d] * inv_w;
                    if let Some(vq) = var_of_q[i * dim + d] {
                        entries.push((vq, c_q));
                        if let Some(vw) = var_of_w[i] {
                            entries.push((vw, c_w));
                        } else {
                            fixed_val += c_w;
                        }
                    } else if pin_direct && i == last_cp {
                        let p_end = points[last_pt * dim + d];
                        if let Some(vw) = var_of_w[i] {
                            entries.push((vw, c_q * p_end + c_w));
                        } else {
                            fixed_val += c_q * p_end + c_w;
                        }
                    } else {
                        let p_start = points[d];
                        fixed_val += c_q * p_start;
                        if let Some(vw) = var_of_w[i] {
                            entries.push((vw, c_w));
                        } else {
                            fixed_val += c_w;
                        }
                    }
                }
                let b_val = -fixed_val;
                for a in 0..entries.len() {
                    let (ra, va) = entries[a];
                    rhs[ra] += va * b_val;
                    for &(cb, vb) in entries.iter().take(a + 1) {
                        if ra >= cb {
                            h.add_lower(ra, cb, va * vb)?;
                        } else {
                            h.add_lower(cb, ra, va * vb)?;
                        }
                    }
                }
            }
        }

        if let Some((e_mat, lam)) = fairness {
            if lam > 0.0 {
                for i in 0..num_ctrlpts {
                    let j_start = i.saturating_sub(degree);
                    for j in j_start..=i {
                        let e_ij = lam * e_mat.get(i, j) / (weights[i] * weights[j]);
                        if e_ij == 0.0 {
                            continue;
                        }
                        for d in 0..dim {
                            if let (Some(vi), Some(vj)) =
                                (var_of_q[i * dim + d], var_of_q[j * dim + d])
                            {
                                h.add_lower(vi, vj, e_ij)?;
                            }
                        }
                    }
                }
            }
        }

        for r in 0..n_vars {
            h.add_lower(r, r, 1e-10)?;
        }

        let sol = match BandedCholesky::factor(&h) {
            Ok(chol) => chol.solve_multi(&rhs, 1)?,
            Err(_) => break,
        };

        let mut cand_w = vec![1.0_f64; num_ctrlpts];
        let mut all_valid = true;
        for i in 0..num_ctrlpts {
            if let Some(vw) = var_of_w[i] {
                let w_val = sol[vw];
                if !w_val.is_finite() || w_val <= 1e-6 {
                    all_valid = false;
                }
                cand_w[i] = w_val.clamp(w_min, w_max);
            } else {
                cand_w[i] = 1.0;
            }
        }
        if fix_last_weight && last_cp > 0 {
            cand_w[last_cp] = 1.0;
        }
        let scale0 = cand_w[0];
        for w in &mut cand_w {
            *w = (*w / scale0).clamp(w_min, w_max);
        }

        if let Ok((q_cand, _, _)) = solve_q_given_weights(
            cache,
            points,
            dim,
            degree,
            num_ctrlpts,
            knots,
            &cand_w,
            fairness,
            pin_direct,
        ) {
            let p_cand = q_to_ctrlpts(&q_cand, &cand_w, dim);
            let (ev_cand, _) = eval_curve_from_cache(cache, &p_cand, &cand_w, dim);
            let sse: f64 = ev_cand
                .iter()
                .zip(points.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum();
            if sse < best_sse {
                best_sse = sse;
                best_weights = cand_w.clone();
            }
            weights = cand_w;
        }
        if !all_valid {
            break;
        }
    }

    Ok(best_weights)
}
