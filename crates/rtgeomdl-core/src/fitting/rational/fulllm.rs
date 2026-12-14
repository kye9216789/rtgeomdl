use super::lm_common::{
    add_weight_reg_hessian, check_reparam_convergence, compute_point_metric_vectors,
    eval_objective, init_log_weights, lm_predicted_reduction, lm_rejected_converged,
    lm_step_converged, lm_update_damping, projected_grad_norm, reparam_trial_cache,
};
use super::{
    eval_curve_from_cache, q_to_ctrlpts, solve_q_given_weights, BasisRowCache, RationalFitOptions,
    ReparamMode,
};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::linalg::{BandedCholesky, SymBandedMatrix};

#[allow(clippy::too_many_arguments)]
pub(super) fn optimize_full_lm(
    points: &[f64],
    dim: usize,
    degree: usize,
    num_ctrlpts: usize,
    knots: &[f64],
    params: &mut [f64],
    init_weights: &[f64],
    init_ctrlpts: Option<&[f64]>,
    opts: &RationalFitOptions,
    pin_direct: bool,
    fix_last_weight: bool,
    fairness: Option<(&SymBandedMatrix, f64)>,
) -> Result<(Vec<f64>, Vec<f64>, usize, bool), NurbsError> {
    let m = params.len();
    let eta_bound = opts.max_weight_ratio.ln();
    let (mut eta, mut weights) =
        init_log_weights(init_weights, num_ctrlpts, fix_last_weight, eta_bound);

    let mut cache = BasisRowCache::build(params, knots, degree, num_ctrlpts)?;
    let mut ctrlpts = if let Some(cp0) = init_ctrlpts {
        cp0.to_vec()
    } else {
        let (q0, _, _) = solve_q_given_weights(
            &cache,
            points,
            dim,
            degree,
            num_ctrlpts,
            &weights,
            fairness,
            pin_direct,
        )?;
        let cp = q_to_ctrlpts(&q0, &weights, dim);
        if opts.reparam != ReparamMode::None {
            let (new_params, new_cache) = reparam_trial_cache(
                degree, dim, &cp, knots, &weights, points, params, pin_direct,
            )?;
            params.copy_from_slice(&new_params);
            cache = new_cache;
            let (q1, _, _) = solve_q_given_weights(
                &cache,
                points,
                dim,
                degree,
                num_ctrlpts,
                &weights,
                fairness,
                pin_direct,
            )?;
            q_to_ctrlpts(&q1, &weights, dim)
        } else {
            cp
        }
    };

    let (mut evals, mut w_vals) = eval_curve_from_cache(&cache, &ctrlpts, &weights, dim);
    let mut cur_cost = eval_objective(
        &evals,
        points,
        &ctrlpts,
        &eta,
        dim,
        fairness,
        opts.weight_reg_lambda,
    );

    let mut var_of_p = vec![None; num_ctrlpts * dim];
    let mut var_of_eta = vec![None; num_ctrlpts];
    let mut next_var = 0usize;
    for i in 0..num_ctrlpts {
        let p_fixed = pin_direct && (i == 0 || i == num_ctrlpts - 1);
        if !p_fixed {
            for d in 0..dim {
                var_of_p[i * dim + d] = Some(next_var);
                next_var += 1;
            }
        }
        let e_fixed = i == 0 || (fix_last_weight && i == num_ctrlpts - 1);
        if !e_fixed {
            var_of_eta[i] = Some(next_var);
            next_var += 1;
        }
    }
    let n_vars = next_var;
    if n_vars == 0 {
        return Ok((ctrlpts, weights, 1, true));
    }
    let bw = ((degree + 1) * (dim + 1)).min(n_vars.saturating_sub(1));

    let mut mu = 1e-3_f64;
    let mut converged = false;
    let mut iterations = 0usize;

    let max_local = (degree + 1) * (dim + 1);
    let mut rk_buf = vec![0.0_f64; dim];
    let mut pr_buf = vec![0.0_f64; dim];
    let mut local_ids = Vec::with_capacity(max_local);
    let mut local_cols = vec![0.0_f64; max_local * dim];
    let mut local_pcols = vec![0.0_f64; max_local * dim];

    for iter in 0..opts.max_iter {
        iterations = iter + 1;
        let cur_curve = NurbsCurve::new(
            degree,
            dim,
            ctrlpts.clone(),
            knots.to_vec(),
            Some(weights.clone()),
        )?;
        let metric =
            compute_point_metric_vectors(&cur_curve, params, points, opts.reparam, pin_direct)?;

        let mut h = SymBandedMatrix::new(n_vars, bw);
        let mut grad = vec![0.0_f64; n_vars];

        for k in 0..m {
            let (col_start, basis) = cache.row(k);
            let inv_w = 1.0 / w_vals[k];
            let ck = &evals[k * dim..(k + 1) * dim];
            for d in 0..dim {
                rk_buf[d] = ck[d] - points[k * dim + d];
            }

            local_ids.clear();
            for (j, &nb) in basis.iter().enumerate() {
                let i = col_start + j;
                let r_i = nb * weights[i] * inv_w;
                for d in 0..dim {
                    if let Some(vp) = var_of_p[i * dim + d] {
                        let slot = local_ids.len();
                        local_ids.push(vp);
                        let off = slot * dim;
                        for dd in 0..dim {
                            local_cols[off + dd] = 0.0;
                        }
                        local_cols[off + d] = r_i;
                    }
                }
                if let Some(ve) = var_of_eta[i] {
                    let slot = local_ids.len();
                    local_ids.push(ve);
                    let off = slot * dim;
                    for d in 0..dim {
                        local_cols[off + d] = r_i * (ctrlpts[i * dim + d] - ck[d]);
                    }
                }
            }
            let n_loc = local_ids.len();

            if !metric.is_empty() && metric[k].1 > 0.0 {
                let (ref t_unit, _speed, pf) = metric[k];
                let r_dot_t: f64 = rk_buf.iter().zip(t_unit.iter()).map(|(&a, &b)| a * b).sum();
                for d in 0..dim {
                    pr_buf[d] = rk_buf[d] - pf * r_dot_t * t_unit[d];
                }
                for a in 0..n_loc {
                    let off = a * dim;
                    let mut vt = 0.0_f64;
                    for d in 0..dim {
                        vt += local_cols[off + d] * t_unit[d];
                    }
                    for d in 0..dim {
                        local_pcols[off + d] = local_cols[off + d] - pf * vt * t_unit[d];
                    }
                }
                for a in 0..n_loc {
                    let ra = local_ids[a];
                    let off_a = a * dim;
                    let mut ga = 0.0_f64;
                    for d in 0..dim {
                        ga += local_pcols[off_a + d] * pr_buf[d];
                    }
                    grad[ra] += ga;
                    for (b, &cb) in local_ids.iter().enumerate().take(a + 1) {
                        let off_b = b * dim;
                        let mut hab = 0.0_f64;
                        for d in 0..dim {
                            hab += local_cols[off_a + d] * local_pcols[off_b + d];
                        }
                        if ra >= cb {
                            h.add_lower(ra, cb, hab)?;
                        } else {
                            h.add_lower(cb, ra, hab)?;
                        }
                    }
                }
            } else {
                for a in 0..n_loc {
                    let ra = local_ids[a];
                    let off_a = a * dim;
                    let mut ga = 0.0_f64;
                    for d in 0..dim {
                        ga += local_cols[off_a + d] * rk_buf[d];
                    }
                    grad[ra] += ga;
                    for (b, &cb) in local_ids.iter().enumerate().take(a + 1) {
                        let off_b = b * dim;
                        let mut hab = 0.0_f64;
                        for d in 0..dim {
                            hab += local_cols[off_a + d] * local_cols[off_b + d];
                        }
                        if ra >= cb {
                            h.add_lower(ra, cb, hab)?;
                        } else {
                            h.add_lower(cb, ra, hab)?;
                        }
                    }
                }
            }
        }

        if let Some((e_mat, lam)) = fairness {
            if lam > 0.0 {
                let ep = e_mat.matvec(&ctrlpts, dim)?;
                for i in 0..num_ctrlpts {
                    for d in 0..dim {
                        if let Some(vp) = var_of_p[i * dim + d] {
                            grad[vp] += lam * ep[i * dim + d];
                        }
                    }
                    let j_start = i.saturating_sub(degree);
                    for j in j_start..=i {
                        let e_ij = lam * e_mat.get(i, j);
                        if e_ij == 0.0 {
                            continue;
                        }
                        for d in 0..dim {
                            if let (Some(vi), Some(vj)) =
                                (var_of_p[i * dim + d], var_of_p[j * dim + d])
                            {
                                h.add_lower(vi, vj, e_ij)?;
                            }
                        }
                    }
                }
            }
        }

        add_weight_reg_hessian(
            &eta,
            &var_of_eta,
            opts.weight_reg_lambda,
            &mut grad,
            |r, c, v| h.add_lower(r, c, v),
        )?;

        let pgrad_norm = projected_grad_norm(&grad, &eta, &var_of_eta, eta_bound);
        if pgrad_norm <= 1e-2 * opts.tol * (1.0 + cur_cost) {
            if opts.reparam != ReparamMode::None {
                if check_reparam_convergence(&cur_curve, points, params, pin_direct, opts.tol)? {
                    converged = true;
                    break;
                }
                cache = BasisRowCache::build(params, knots, degree, num_ctrlpts)?;
                let (ev_new, wv_new) = eval_curve_from_cache(&cache, &ctrlpts, &weights, dim);
                evals = ev_new;
                w_vals = wv_new;
                cur_cost = eval_objective(
                    &evals,
                    points,
                    &ctrlpts,
                    &eta,
                    dim,
                    fairness,
                    opts.weight_reg_lambda,
                );
                continue;
            }
            converged = true;
            break;
        }

        let neg_grad: Vec<f64> = grad.iter().map(|&v| -v).collect();
        let diag_scales: Vec<f64> = (0..n_vars).map(|r| h.get(r, r).max(1e-6)).collect();
        let param_norm = (ctrlpts.iter().map(|&v| v * v).sum::<f64>()
            + eta.iter().map(|&v| v * v).sum::<f64>())
        .sqrt();
        let mut accepted = false;
        for _lm_try in 0..18 {
            let mut h_damp = h.clone();
            for (r, &scale) in diag_scales.iter().enumerate() {
                h_damp.add_lower(r, r, mu * scale)?;
            }
            let delta = match BandedCholesky::factor(&h_damp) {
                Ok(ch) => ch.solve_multi(&neg_grad, 1)?,
                Err(_) => {
                    mu = (mu * 8.0).clamp(1e-7, 1e12);
                    continue;
                }
            };

            let mut cand_ctrl = ctrlpts.clone();
            let mut cand_eta = eta.clone();
            for i in 0..num_ctrlpts {
                for d in 0..dim {
                    if let Some(vp) = var_of_p[i * dim + d] {
                        cand_ctrl[i * dim + d] += delta[vp];
                    }
                }
                if let Some(ve) = var_of_eta[i] {
                    cand_eta[i] = (eta[i] + delta[ve]).clamp(-eta_bound, eta_bound);
                }
            }
            let cand_w: Vec<f64> = cand_eta.iter().map(|&e| e.exp()).collect();

            let cand_reparam = if opts.reparam != ReparamMode::None {
                Some(reparam_trial_cache(
                    degree, dim, &cand_ctrl, knots, &cand_w, points, params, pin_direct,
                )?)
            } else {
                None
            };
            let eval_cache = cand_reparam.as_ref().map(|(_, c)| c).unwrap_or(&cache);

            let (cand_ev, cand_wvals) = eval_curve_from_cache(eval_cache, &cand_ctrl, &cand_w, dim);
            let cand_cost = eval_objective(
                &cand_ev,
                points,
                &cand_ctrl,
                &cand_eta,
                dim,
                fairness,
                opts.weight_reg_lambda,
            );

            if cand_cost < cur_cost {
                let prev_cost = cur_cost;
                let actual_red = prev_cost - cand_cost;
                let pred_red = lm_predicted_reduction(&delta, &diag_scales, &grad, mu);
                let step_norm = (cand_ctrl
                    .iter()
                    .zip(ctrlpts.iter())
                    .map(|(&a, &b)| (a - b) * (a - b))
                    .sum::<f64>()
                    + cand_eta
                        .iter()
                        .zip(eta.iter())
                        .map(|(&a, &b)| (a - b) * (a - b))
                        .sum::<f64>())
                .sqrt();
                ctrlpts = cand_ctrl;
                eta = cand_eta;
                weights = cand_w;
                if let Some((cand_params, cand_cache)) = cand_reparam {
                    params.copy_from_slice(&cand_params);
                    cache = cand_cache;
                }
                evals = cand_ev;
                w_vals = cand_wvals;
                cur_cost = cand_cost;

                mu = lm_update_damping(mu, actual_red, pred_red);
                accepted = true;
                if lm_step_converged(
                    step_norm, param_norm, prev_cost, cand_cost, pred_red, opts.tol,
                ) {
                    converged = true;
                }
                break;
            }
            mu = (mu * 8.0).clamp(1e-7, 1e12);
            if mu >= 1e12 {
                break;
            }
        }

        if converged || !accepted {
            if !accepted && lm_rejected_converged(pgrad_norm, cur_cost, opts.tol) {
                converged = true;
            }
            break;
        }
    }

    Ok((ctrlpts, weights, iterations, converged))
}
