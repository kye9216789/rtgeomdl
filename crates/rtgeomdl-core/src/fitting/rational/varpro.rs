use super::lm_common::{
    add_weight_reg_hessian, apply_point_metric, check_reparam_convergence,
    compute_point_metric_vectors, eval_objective, fill_point_metric_matrix, free_weight_indices,
    init_log_weights, lm_predicted_reduction, lm_rejected_converged, lm_step_converged,
    lm_update_damping, projected_grad_norm, reparam_trial_cache, solve_q_metric_given_weights,
    update_params_projected, PointMetricTable,
};
use super::{
    eval_curve_from_cache, q_to_ctrlpts, solve_q_given_weights, BasisRowCache, RationalFitOptions,
    ReparamMode,
};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::linalg::{solve_dense_llt, LinalgPar, SymBandedMatrix};

pub(super) const VARPRO_GRAM_DIAG_RATIO_MIN: f64 = 1e-6;

pub(super) fn varpro_4term_hessian(
    h0_lower: &[f64],
    b0: &[f64],
    gz: &[f64],
    z_mat: &[f64],
    n_rows: usize,
    n_eta: usize,
) -> (Vec<f64>, bool) {
    let mut b0_t = vec![0.0_f64; n_eta * n_rows];
    let mut gz_t = vec![0.0_f64; n_eta * n_rows];
    let mut z_t = vec![0.0_f64; n_eta * n_rows];
    for r in 0..n_rows {
        let row = r * n_eta;
        for a in 0..n_eta {
            let dst = a * n_rows + r;
            b0_t[dst] = b0[row + a];
            gz_t[dst] = gz[row + a];
            z_t[dst] = z_mat[row + a];
        }
    }

    let mut h_mat = vec![0.0_f64; n_eta * n_eta];
    for a in 0..n_eta {
        let b0_a = &b0_t[a * n_rows..(a + 1) * n_rows];
        let z_a = &z_t[a * n_rows..(a + 1) * n_rows];
        let gz_a = &gz_t[a * n_rows..(a + 1) * n_rows];
        let mut btz_aa = 0.0_f64;
        let mut ztgz_aa = 0.0_f64;
        for r in 0..n_rows {
            let za = z_a[r];
            btz_aa += b0_a[r] * za;
            ztgz_aa += za * gz_a[r];
        }
        let h0_aa = h0_lower[a * n_eta + a];
        let h_aa = h0_aa - 2.0 * btz_aa + ztgz_aa;
        let s_aa = h0_aa + 2.0 * btz_aa.abs() + ztgz_aa;
        if !h_aa.is_finite() || (s_aa > 0.0 && h_aa < VARPRO_GRAM_DIAG_RATIO_MIN * s_aa) {
            return (Vec::new(), false);
        }
        h_mat[a * n_eta + a] = h_aa;

        for b in 0..a {
            let b0_b = &b0_t[b * n_rows..(b + 1) * n_rows];
            let z_b = &z_t[b * n_rows..(b + 1) * n_rows];
            let gz_b = &gz_t[b * n_rows..(b + 1) * n_rows];
            let mut btz_ab = 0.0_f64;
            let mut btz_ba = 0.0_f64;
            let mut ztgz_ab = 0.0_f64;
            for r in 0..n_rows {
                let za = z_a[r];
                let zb = z_b[r];
                btz_ab += b0_a[r] * zb;
                btz_ba += b0_b[r] * za;
                ztgz_ab += za * gz_b[r];
            }
            h_mat[a * n_eta + b] = h0_lower[a * n_eta + b] - btz_ab - btz_ba + ztgz_ab;
        }
    }
    (h_mat, true)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn assemble_varpro_explicit(
    cache: &BasisRowCache,
    points: &[f64],
    evals: &[f64],
    w_vals: &[f64],
    ctrlpts: &[f64],
    weights: &[f64],
    metric: &PointMetricTable,
    eta_col_of: &[Option<usize>],
    z_mat: &[f64],
    dim: usize,
    n_eta: usize,
    num_ctrlpts: usize,
    pin_direct: bool,
) -> (Vec<f64>, Vec<f64>) {
    let m = cache.spans.len();
    let mut j_eta_raw = vec![0.0_f64; m * dim * n_eta];
    for k in 0..m {
        let (col_start, basis) = cache.row(k);
        let inv_w = 1.0 / w_vals[k];
        let ck = &evals[k * dim..(k + 1) * dim];
        for (j, &nb) in basis.iter().enumerate() {
            let i = col_start + j;
            if let Some(ec) = eta_col_of[i] {
                let r_i = nb * weights[i] * inv_w;
                let is_pinned_last = pin_direct && i == num_ctrlpts - 1;
                for d in 0..dim {
                    j_eta_raw[(k * dim + d) * n_eta + ec] = if is_pinned_last {
                        r_i * (ctrlpts[i * dim + d] - ck[d])
                    } else {
                        -r_i * ck[d]
                    };
                }
            }
        }
    }

    subtract_projected_q_jacobian(
        &mut j_eta_raw,
        z_mat,
        cache,
        w_vals,
        dim,
        n_eta,
        num_ctrlpts,
        pin_direct,
    );

    let mut h_mat = vec![0.0_f64; n_eta * n_eta];
    let mut grad = vec![0.0_f64; n_eta];
    let mut rk_buf = vec![0.0_f64; dim];
    let mut pr_buf = vec![0.0_f64; dim];
    let mut pj_buf = vec![0.0_f64; dim * n_eta];

    for k in 0..m {
        for d in 0..dim {
            rk_buf[d] = evals[k * dim + d] - points[k * dim + d];
        }
        if metric.active(k) {
            let t_unit = metric.t_unit(k);
            let pf = metric.proj_factor(k);
            apply_point_metric(&rk_buf, t_unit, pf, &mut pr_buf);
            for ec in 0..n_eta {
                let mut jt = 0.0_f64;
                for d in 0..dim {
                    jt += j_eta_raw[(k * dim + d) * n_eta + ec] * t_unit[d];
                }
                for d in 0..dim {
                    pj_buf[d * n_eta + ec] =
                        j_eta_raw[(k * dim + d) * n_eta + ec] - pf * jt * t_unit[d];
                }
            }
            for a in 0..n_eta {
                let mut ga = 0.0_f64;
                for d in 0..dim {
                    ga += j_eta_raw[(k * dim + d) * n_eta + a] * pr_buf[d];
                }
                grad[a] += ga;
                for b in 0..=a {
                    let mut hab = 0.0_f64;
                    for d in 0..dim {
                        hab += j_eta_raw[(k * dim + d) * n_eta + a] * pj_buf[d * n_eta + b];
                    }
                    h_mat[a * n_eta + b] += hab;
                }
            }
        } else {
            for a in 0..n_eta {
                let mut ga = 0.0_f64;
                for d in 0..dim {
                    ga += j_eta_raw[(k * dim + d) * n_eta + a] * rk_buf[d];
                }
                grad[a] += ga;
                for b in 0..=a {
                    let mut hab = 0.0_f64;
                    for d in 0..dim {
                        hab += j_eta_raw[(k * dim + d) * n_eta + a]
                            * j_eta_raw[(k * dim + d) * n_eta + b];
                    }
                    h_mat[a * n_eta + b] += hab;
                }
            }
        }
    }

    (h_mat, grad)
}

#[allow(clippy::too_many_arguments)]
fn subtract_fairness_coupling(
    rhs_mat: &mut [f64],
    fairness: Option<(&SymBandedMatrix, f64)>,
    ep: Option<&[f64]>,
    free_eta: &[usize],
    weights: &[f64],
    ctrlpts: &[f64],
    dim: usize,
    degree: usize,
    num_ctrlpts: usize,
    pin_direct: bool,
) {
    let Some((e_mat, lam)) = fairness else {
        return;
    };
    if lam <= 0.0 {
        return;
    }
    let n_eta = free_eta.len();
    for (ec, &l_idx) in free_eta.iter().enumerate() {
        if pin_direct && (l_idx == 0 || l_idx == num_ctrlpts - 1) {
            continue;
        }
        if let Some(ep_slice) = ep {
            let q_row = if pin_direct { l_idx - 1 } else { l_idx };
            let diag_coeff = lam / weights[l_idx];
            for d in 0..dim {
                rhs_mat[(q_row * dim + d) * n_eta + ec] -= diag_coeff * ep_slice[l_idx * dim + d];
            }
        }
        let i_start = l_idx.saturating_sub(degree);
        let i_end = (l_idx + degree + 1).min(num_ctrlpts);
        for (i, &wi) in weights.iter().enumerate().take(i_end).skip(i_start) {
            if pin_direct && (i == 0 || i == num_ctrlpts - 1) {
                continue;
            }
            let e_il = e_mat.get(i, l_idx);
            if e_il == 0.0 {
                continue;
            }
            let q_row = if pin_direct { i - 1 } else { i };
            let coeff = lam * e_il / wi;
            for d in 0..dim {
                rhs_mat[(q_row * dim + d) * n_eta + ec] -= coeff * ctrlpts[l_idx * dim + d];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn subtract_projected_q_jacobian(
    j_eta_raw: &mut [f64],
    z_mat: &[f64],
    cache: &BasisRowCache,
    w_vals: &[f64],
    dim: usize,
    n_eta: usize,
    num_ctrlpts: usize,
    pin_direct: bool,
) {
    let rhs_cols = dim * n_eta;
    for (k, &wk) in w_vals.iter().enumerate() {
        let (col_start, basis) = cache.row(k);
        let inv_w = 1.0 / wk;
        for (j, &nb) in basis.iter().enumerate() {
            let i = col_start + j;
            if pin_direct && (i == 0 || i == num_ctrlpts - 1) {
                continue;
            }
            let q_row = if pin_direct { i - 1 } else { i };
            let phi_i = nb * inv_w;
            for d in 0..dim {
                for ec in 0..n_eta {
                    j_eta_raw[(k * dim + d) * n_eta + ec] -=
                        phi_i * z_mat[q_row * rhs_cols + d * n_eta + ec];
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn optimize_varpro(
    points: &[f64],
    dim: usize,
    degree: usize,
    num_ctrlpts: usize,
    knots: &[f64],
    params: &mut [f64],
    init_weights: &[f64],
    opts: &RationalFitOptions,
    pin_direct: bool,
    fix_last_weight: bool,
    fairness: Option<(&SymBandedMatrix, f64)>,
) -> Result<(Vec<f64>, Vec<f64>, usize, bool), NurbsError> {
    let m = params.len();
    let free_eta = free_weight_indices(num_ctrlpts, fix_last_weight);
    let n_eta = free_eta.len();
    let eta_bound = opts.max_weight_ratio.ln();

    let (mut eta, mut weights) =
        init_log_weights(init_weights, num_ctrlpts, fix_last_weight, eta_bound);
    let mut cache = BasisRowCache::build(params, knots, degree, num_ctrlpts)?;
    let (mut cur_q, mut chol, mut w_vals) = solve_q_given_weights(
        &cache,
        points,
        dim,
        degree,
        num_ctrlpts,
        knots,
        &weights,
        fairness,
        pin_direct,
    )?;
    let mut ctrlpts = q_to_ctrlpts(&cur_q, &weights, dim);

    if opts.reparam != ReparamMode::None {
        let (new_params, new_cache) = reparam_trial_cache(
            degree, dim, &ctrlpts, knots, &weights, points, params, pin_direct,
        )?;
        params.copy_from_slice(&new_params);
        cache = new_cache;
        let (q_p, ch_p, w_p) = solve_q_given_weights(
            &cache,
            points,
            dim,
            degree,
            num_ctrlpts,
            knots,
            &weights,
            fairness,
            pin_direct,
        )?;
        cur_q = q_p;
        chol = ch_p;
        w_vals = w_p;
        ctrlpts = q_to_ctrlpts(&cur_q, &weights, dim);
    }

    let (mut evals, _) = eval_curve_from_cache(&cache, &ctrlpts, &weights, dim);
    let mut cur_cost = eval_objective(
        &evals,
        points,
        &ctrlpts,
        &eta,
        dim,
        fairness,
        opts.weight_reg_lambda,
    );

    if n_eta == 0 && opts.reparam == ReparamMode::None {
        return Ok((ctrlpts, weights, 1, true));
    }

    let mut mu = 1e-3_f64;
    let mut converged = false;
    let mut iterations = 0usize;

    let mut eta_col_of = vec![None; num_ctrlpts];
    for (col, &idx) in free_eta.iter().enumerate() {
        eta_col_of[idx] = Some(col);
    }

    let p1 = degree + 1;
    let mut rk_buf = vec![0.0_f64; dim];
    let mut r_eff_buf = vec![0.0_f64; dim];
    let mut m_mat_buf = vec![0.0_f64; dim * dim];
    let mut neg_ck_buf = vec![0.0_f64; dim];
    let mut m_neg_ck_buf = vec![0.0_f64; dim];
    let mut g_last_buf = vec![0.0_f64; dim];
    let mut mg_last_buf = vec![0.0_f64; dim];
    let mut phi_vals = vec![0.0_f64; p1];
    let mut r_vals = vec![0.0_f64; p1];

    for iter in 0..opts.max_iter {
        iterations = iter + 1;
        let cur_curve = if opts.reparam != ReparamMode::None {
            Some(NurbsCurve::new(
                degree,
                dim,
                ctrlpts.clone(),
                knots.to_vec(),
                Some(weights.clone()),
            )?)
        } else {
            None
        };

        if n_eta == 0 {
            let prev_cost = cur_cost;
            let crv = cur_curve.as_ref().expect("reparam active when n_eta == 0");
            update_params_projected(crv, points, params, pin_direct)?;
            cache = BasisRowCache::build(params, knots, degree, num_ctrlpts)?;
            let (q_new, chol_new, w_new) = solve_q_given_weights(
                &cache,
                points,
                dim,
                degree,
                num_ctrlpts,
                knots,
                &weights,
                fairness,
                pin_direct,
            )?;
            let c_new = q_to_ctrlpts(&q_new, &weights, dim);
            let (ev_new, _) = eval_curve_from_cache(&cache, &c_new, &weights, dim);
            let next_cost = eval_objective(
                &ev_new,
                points,
                &c_new,
                &eta,
                dim,
                fairness,
                opts.weight_reg_lambda,
            );
            cur_q = q_new;
            chol = chol_new;
            w_vals = w_new;
            ctrlpts = c_new;
            evals = ev_new;
            cur_cost = next_cost;
            if (prev_cost - cur_cost).abs() <= opts.tol * (1.0 + prev_cost) {
                converged = true;
                break;
            }
            continue;
        }

        let metric = if let Some(ref crv) = cur_curve {
            compute_point_metric_vectors(crv, params, points, opts.reparam, pin_direct)?
        } else {
            PointMetricTable::empty(dim)
        };

        let use_metric = matches!(opts.reparam, ReparamMode::SchurOdr | ReparamMode::TdmSdm);
        let n_free_q = if pin_direct {
            num_ctrlpts.saturating_sub(2)
        } else {
            num_ctrlpts
        };
        let n_q_rows = n_free_q * dim;

        let mut h0 = vec![0.0_f64; n_eta * n_eta];
        let mut g0 = vec![0.0_f64; n_eta];
        let mut b0 = vec![0.0_f64; n_q_rows * n_eta];
        let mut rhs_res = vec![0.0_f64; n_q_rows * n_eta];
        let mut u_grad = vec![0.0_f64; n_q_rows];
        let mut g_scalar = if !use_metric && n_free_q > 0 {
            SymBandedMatrix::new(n_free_q, degree.min(n_free_q.saturating_sub(1)))
        } else {
            SymBandedMatrix::new(0, 0)
        };
        let mut g_metric = if use_metric && n_free_q > 0 {
            let bw = ((degree + 1) * dim).min(n_q_rows.saturating_sub(1));
            SymBandedMatrix::new(n_q_rows, bw)
        } else {
            SymBandedMatrix::new(0, 0)
        };

        let last_cp = num_ctrlpts - 1;
        if p1 == 4 && dim == 3 && !use_metric && !pin_direct && n_free_q > 0 {
            let mut cur_col = usize::MAX;
            let mut h0_loc = [[0.0_f64; 4]; 4];
            let mut g_loc = [[0.0_f64; 4]; 4];
            let mut b0_loc = [[[0.0_f64; 4]; 3]; 4];
            let mut rhs_res_loc = [[[0.0_f64; 4]; 3]; 4];
            let mut g0_loc = [0.0_f64; 4];
            let mut u_loc = [[0.0_f64; 3]; 4];
            let mut e_map = [None::<usize>; 4];

            let flush_vp = |cs: usize,
                            em: &[Option<usize>; 4],
                            h0_l: &mut [[f64; 4]; 4],
                            g_l: &mut [[f64; 4]; 4],
                            b0_l: &mut [[[f64; 4]; 3]; 4],
                            rr_l: &mut [[[f64; 4]; 3]; 4],
                            g0_l: &mut [f64; 4],
                            u_l: &mut [[f64; 3]; 4],
                            h0_dst: &mut [f64],
                            g_dst: &mut SymBandedMatrix,
                            b0_dst: &mut [f64],
                            rr_dst: &mut [f64],
                            g0_dst: &mut [f64],
                            u_dst: &mut [f64]| {
                for a in 0..4 {
                    let ia = cs + a;
                    u_dst[ia * 3] += u_l[a][0];
                    u_dst[ia * 3 + 1] += u_l[a][1];
                    u_dst[ia * 3 + 2] += u_l[a][2];
                    u_l[a] = [0.0; 3];
                    for (b, slot) in g_l[a][..=a].iter_mut().enumerate() {
                        let gv = *slot;
                        if gv != 0.0 {
                            g_dst.add_lower_unchecked(ia, cs + b, gv);
                            *slot = 0.0;
                        }
                    }
                    if let Some(ea) = em[a] {
                        g0_dst[ea] += g0_l[a];
                        for (b, &eb_opt) in em.iter().enumerate().take(a + 1) {
                            if let Some(eb) = eb_opt {
                                h0_dst[ea * n_eta + eb] += h0_l[a][b];
                            }
                        }
                        for j in 0..4 {
                            let row_base = (cs + j) * 3;
                            b0_dst[row_base * n_eta + ea] += b0_l[j][0][a];
                            b0_dst[(row_base + 1) * n_eta + ea] += b0_l[j][1][a];
                            b0_dst[(row_base + 2) * n_eta + ea] += b0_l[j][2][a];
                            rr_dst[row_base * n_eta + ea] += rr_l[j][0][a];
                            rr_dst[(row_base + 1) * n_eta + ea] += rr_l[j][1][a];
                            rr_dst[(row_base + 2) * n_eta + ea] += rr_l[j][2][a];
                        }
                    }
                    g0_l[a] = 0.0;
                    h0_l[a][..=a].fill(0.0);
                    for j in 0..4 {
                        b0_l[j][0][a] = 0.0;
                        b0_l[j][1][a] = 0.0;
                        b0_l[j][2][a] = 0.0;
                        rr_l[j][0][a] = 0.0;
                        rr_l[j][1][a] = 0.0;
                        rr_l[j][2][a] = 0.0;
                    }
                }
            };

            for (k, &wk) in w_vals.iter().enumerate() {
                let (col_start, basis) = cache.row(k);
                if col_start != cur_col {
                    if cur_col != usize::MAX {
                        flush_vp(
                            cur_col,
                            &e_map,
                            &mut h0_loc,
                            &mut g_loc,
                            &mut b0_loc,
                            &mut rhs_res_loc,
                            &mut g0_loc,
                            &mut u_loc,
                            &mut h0,
                            &mut g_scalar,
                            &mut b0,
                            &mut rhs_res,
                            &mut g0,
                            &mut u_grad,
                        );
                    }
                    cur_col = col_start;
                    e_map.copy_from_slice(&eta_col_of[col_start..col_start + 4]);
                }
                let inv_w = 1.0 / wk;
                let k3 = k * 3;
                let (cx, cy, cz) = (evals[k3], evals[k3 + 1], evals[k3 + 2]);
                let (rx, ry, rz) = (cx - points[k3], cy - points[k3 + 1], cz - points[k3 + 2]);
                let c_sq = cx * cx + cy * cy + cz * cz;
                let neg_c_dot_r = -(cx * rx + cy * ry + cz * rz);

                let mut phi = [0.0_f64; 4];
                let mut rv = [0.0_f64; 4];
                for j in 0..4 {
                    let ph = basis[j] * inv_w;
                    phi[j] = ph;
                    let rj = ph * weights[col_start + j];
                    rv[j] = rj;
                    g0_loc[j] += rj * neg_c_dot_r;
                    u_loc[j][0] += ph * rx;
                    u_loc[j][1] += ph * ry;
                    u_loc[j][2] += ph * rz;
                }
                for a in 0..4 {
                    let r_a = rv[a];
                    let phi_a = phi[a];
                    for b in 0..=a {
                        h0_loc[a][b] += r_a * rv[b] * c_sq;
                        g_loc[a][b] += phi_a * phi[b];
                    }
                    let mcx = -cx * r_a;
                    let mcy = -cy * r_a;
                    let mcz = -cz * r_a;
                    let mrx = -rx * r_a;
                    let mry = -ry * r_a;
                    let mrz = -rz * r_a;
                    for j in 0..4 {
                        let pj = phi[j];
                        b0_loc[j][0][a] += pj * mcx;
                        b0_loc[j][1][a] += pj * mcy;
                        b0_loc[j][2][a] += pj * mcz;
                        rhs_res_loc[j][0][a] += pj * mrx;
                        rhs_res_loc[j][1][a] += pj * mry;
                        rhs_res_loc[j][2][a] += pj * mrz;
                    }
                }
            }
            if cur_col != usize::MAX {
                flush_vp(
                    cur_col,
                    &e_map,
                    &mut h0_loc,
                    &mut g_loc,
                    &mut b0_loc,
                    &mut rhs_res_loc,
                    &mut g0_loc,
                    &mut u_loc,
                    &mut h0,
                    &mut g_scalar,
                    &mut b0,
                    &mut rhs_res,
                    &mut g0,
                    &mut u_grad,
                );
            }
        } else {
            for k in 0..m {
                let (col_start, basis) = cache.row(k);
                let inv_w = 1.0 / w_vals[k];
                let ck = &evals[k * dim..(k + 1) * dim];
                for d in 0..dim {
                    rk_buf[d] = ck[d] - points[k * dim + d];
                    neg_ck_buf[d] = -ck[d];
                }

                let active_m = metric.active(k);
                let (t_unit, pf) = if active_m {
                    (metric.t_unit(k), metric.proj_factor(k))
                } else {
                    (&[][..], 0.0)
                };
                apply_point_metric(&rk_buf, t_unit, pf, &mut r_eff_buf);
                apply_point_metric(&neg_ck_buf, t_unit, pf, &mut m_neg_ck_buf);
                if active_m {
                    fill_point_metric_matrix(t_unit, pf, dim, &mut m_mat_buf);
                }

                let mut c_dot_mc = 0.0_f64;
                let mut neg_c_dot_reff = 0.0_f64;
                for d in 0..dim {
                    c_dot_mc += neg_ck_buf[d] * m_neg_ck_buf[d];
                    neg_c_dot_reff += neg_ck_buf[d] * r_eff_buf[d];
                }

                let has_pinned_last =
                    pin_direct && col_start + p1 > last_cp && eta_col_of[last_cp].is_some();
                let mut gl_dot_mgl = 0.0_f64;
                let mut gl_dot_mc = 0.0_f64;
                let mut gl_dot_reff = 0.0_f64;
                if has_pinned_last {
                    for d in 0..dim {
                        g_last_buf[d] = ctrlpts[last_cp * dim + d] - ck[d];
                    }
                    apply_point_metric(&g_last_buf, t_unit, pf, &mut mg_last_buf);
                    for d in 0..dim {
                        gl_dot_mgl += g_last_buf[d] * mg_last_buf[d];
                        gl_dot_mc += g_last_buf[d] * m_neg_ck_buf[d];
                        gl_dot_reff += g_last_buf[d] * r_eff_buf[d];
                    }
                }

                for (j, &nb) in basis.iter().enumerate() {
                    let i = col_start + j;
                    let phi_j = nb * inv_w;
                    phi_vals[j] = phi_j;
                    r_vals[j] = phi_j * weights[i];
                    if let Some(ec) = eta_col_of[i] {
                        let is_pinned_last = pin_direct && i == last_cp;
                        g0[ec] += r_vals[j]
                            * if is_pinned_last {
                                gl_dot_reff
                            } else {
                                neg_c_dot_reff
                            };
                    }
                    if !(pin_direct && (i == 0 || i == last_cp)) {
                        let q_row = if pin_direct { i - 1 } else { i };
                        for d in 0..dim {
                            u_grad[q_row * dim + d] += phi_j * r_eff_buf[d];
                        }
                    }
                }

                for a in 0..p1 {
                    let ia = col_start + a;
                    if let Some(ea) = eta_col_of[ia] {
                        let a_last = pin_direct && ia == last_cp;
                        let r_a = r_vals[a];
                        for (b, &r_b) in r_vals.iter().enumerate().take(a + 1) {
                            let ib = col_start + b;
                            if let Some(eb) = eta_col_of[ib] {
                                let b_last = pin_direct && ib == last_cp;
                                let quad = match (a_last, b_last) {
                                    (false, false) => c_dot_mc,
                                    (true, true) => gl_dot_mgl,
                                    _ => gl_dot_mc,
                                };
                                h0[ea * n_eta + eb] += r_a * r_b * quad;
                            }
                        }

                        if n_free_q > 0 {
                            let mg_a = if a_last {
                                &mg_last_buf[..dim]
                            } else {
                                &m_neg_ck_buf[..dim]
                            };
                            for (j, &phi_j) in phi_vals.iter().enumerate() {
                                let i = col_start + j;
                                if pin_direct && (i == 0 || i == last_cp) {
                                    continue;
                                }
                                let q_row = if pin_direct { i - 1 } else { i };
                                let pr = phi_j * r_a;
                                for (d, &mgd) in mg_a.iter().enumerate() {
                                    let idx = (q_row * dim + d) * n_eta + ea;
                                    b0[idx] += pr * mgd;
                                    rhs_res[idx] -= pr * r_eff_buf[d];
                                }
                            }
                        }
                    }

                    if n_free_q > 0 && !(pin_direct && (ia == 0 || ia == last_cp)) {
                        let fa = if pin_direct { ia - 1 } else { ia };
                        let phi_a = phi_vals[a];
                        for (b, &phi_b) in phi_vals.iter().enumerate().take(a + 1) {
                            let ib = col_start + b;
                            if pin_direct && (ib == 0 || ib == last_cp) {
                                continue;
                            }
                            let fb = if pin_direct { ib - 1 } else { ib };
                            let phi_ab = phi_a * phi_b;
                            if use_metric {
                                if active_m {
                                    for da in 0..dim {
                                        let ra = fa * dim + da;
                                        let db_end = if fa == fb { da + 1 } else { dim };
                                        let m_row = da * dim;
                                        for db in 0..db_end {
                                            g_metric.add_lower(
                                                ra,
                                                fb * dim + db,
                                                phi_ab * m_mat_buf[m_row + db],
                                            )?;
                                        }
                                    }
                                } else {
                                    for d in 0..dim {
                                        g_metric.add_lower(fa * dim + d, fb * dim + d, phi_ab)?;
                                    }
                                }
                            } else {
                                g_scalar.add_lower(fa, fb, phi_ab)?;
                            }
                        }
                    }
                }
            }
        }

        let ep_cached = if let Some((e_mat, lam)) = fairness {
            if lam > 0.0 && n_free_q > 0 {
                Some(e_mat.matvec(&ctrlpts, dim)?)
            } else {
                None
            }
        } else {
            None
        };

        let mut z_saved: Option<Vec<f64>> = None;
        if n_free_q > 0 {
            let mut rhs: Vec<f64> = if use_metric {
                b0.clone()
            } else {
                b0.iter()
                    .zip(rhs_res.iter())
                    .map(|(&b, &r)| b + r)
                    .collect()
            };
            subtract_fairness_coupling(
                &mut rhs,
                fairness,
                if use_metric {
                    None
                } else {
                    ep_cached.as_deref()
                },
                &free_eta,
                &weights,
                &ctrlpts,
                dim,
                degree,
                num_ctrlpts,
                pin_direct,
            );
            if use_metric {
                let stab_damp = (mu * 1e-2).clamp(1e-10, 1e-4);
                if let Ok((_, m_chol, _)) = solve_q_metric_given_weights(
                    &cache,
                    points,
                    dim,
                    degree,
                    num_ctrlpts,
                    knots,
                    &weights,
                    &metric,
                    fairness,
                    pin_direct,
                    Some((&cur_q, stab_damp)),
                ) {
                    if let Ok(z_mat) = m_chol.solve_q_multi(&rhs, n_eta) {
                        z_saved = Some(z_mat);
                    }
                }
            } else if let Ok(z_mat) = chol.solve_q_multi(&rhs, dim * n_eta) {
                z_saved = Some(z_mat);
            }
        }

        let (mut h_mat, mut grad) = if let Some(ref z_mat) = z_saved {
            let gz = if use_metric {
                g_metric.matvec(z_mat, n_eta)?
            } else {
                g_scalar.matvec(z_mat, dim * n_eta)?
            };
            let (h_4term, well_cond) =
                varpro_4term_hessian(&h0, &b0, &gz, z_mat, n_q_rows, n_eta);
            if well_cond {
                let mut g_vec = g0;
                for (a, ga) in g_vec.iter_mut().enumerate() {
                    let mut corr = 0.0_f64;
                    for (r, &ur) in u_grad.iter().enumerate() {
                        corr += z_mat[r * n_eta + a] * ur;
                    }
                    *ga -= corr;
                }
                (h_4term, g_vec)
            } else {
                assemble_varpro_explicit(
                    &cache,
                    points,
                    &evals,
                    &w_vals,
                    &ctrlpts,
                    &weights,
                    &metric,
                    &eta_col_of,
                    z_mat,
                    dim,
                    n_eta,
                    num_ctrlpts,
                    pin_direct,
                )
            }
        } else {
            (h0, g0)
        };

        if let (Some((e_mat, lam)), Some(ref ep)) = (fairness, ep_cached) {
            if lam > 0.0 && n_free_q > 0 {
                let rhs_cols = dim * n_eta;
                let mut v_full = vec![0.0_f64; num_ctrlpts * rhs_cols];
                if let Some(ref z_mat) = z_saved {
                    for q_row in 0..n_free_q {
                        let i = if pin_direct { q_row + 1 } else { q_row };
                        let inv_wi = 1.0 / weights[i];
                        for d in 0..dim {
                            for a in 0..n_eta {
                                v_full[i * rhs_cols + d * n_eta + a] =
                                    -inv_wi * z_mat[q_row * rhs_cols + d * n_eta + a];
                            }
                        }
                    }
                }
                for (a, &l_idx) in free_eta.iter().enumerate() {
                    if !(pin_direct && (l_idx == 0 || l_idx == num_ctrlpts - 1)) {
                        for d in 0..dim {
                            v_full[l_idx * rhs_cols + d * n_eta + a] -= ctrlpts[l_idx * dim + d];
                        }
                    }
                }
                let ev = e_mat.matvec(&v_full, rhs_cols)?;
                for i in 0..num_ctrlpts {
                    for d in 0..dim {
                        let ep_id = ep[i * dim + d];
                        for a in 0..n_eta {
                            let v_ia = v_full[i * rhs_cols + d * n_eta + a];
                            grad[a] += lam * v_ia * ep_id;
                            for b in 0..=a {
                                h_mat[a * n_eta + b] +=
                                    lam * v_ia * ev[i * rhs_cols + d * n_eta + b];
                            }
                        }
                    }
                }
            }
        }

        add_weight_reg_hessian(
            &eta,
            &eta_col_of,
            opts.weight_reg_lambda,
            &mut grad,
            |r, c, v| {
                h_mat[r * n_eta + c] += v;
                Ok(())
            },
        )?;

        for a in 0..n_eta {
            for b in 0..a {
                h_mat[b * n_eta + a] = h_mat[a * n_eta + b];
            }
        }

        let pgrad_norm = projected_grad_norm(&grad, &eta, &eta_col_of, eta_bound);
        if pgrad_norm <= 1e-2 * opts.tol * (1.0 + cur_cost) {
            if let Some(ref crv) = cur_curve {
                if check_reparam_convergence(crv, points, params, pin_direct, opts.tol)? {
                    converged = true;
                    break;
                }
                cache = BasisRowCache::build(params, knots, degree, num_ctrlpts)?;
                let (q_new, chol_new, w_new) = solve_q_given_weights(
                    &cache,
                    points,
                    dim,
                    degree,
                    num_ctrlpts,
                    knots,
                    &weights,
                    fairness,
                    pin_direct,
                )?;
                cur_q = q_new;
                chol = chol_new;
                w_vals = w_new;
                ctrlpts = q_to_ctrlpts(&cur_q, &weights, dim);
                let (ev_new, _) = eval_curve_from_cache(&cache, &ctrlpts, &weights, dim);
                evals = ev_new;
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

        let mut accepted = false;
        let neg_grad: Vec<f64> = grad.iter().map(|&v| -v).collect();
        let diag_scales: Vec<f64> = (0..n_eta).map(|a| h_mat[a * n_eta + a].max(1e-6)).collect();
        let inv_sqrt_d: Vec<f64> = diag_scales.iter().map(|&s| 1.0 / s.sqrt()).collect();
        let mut h_eq = vec![0.0_f64; n_eta * n_eta];
        for a in 0..n_eta {
            for b in 0..n_eta {
                h_eq[a * n_eta + b] = h_mat[a * n_eta + b] * inv_sqrt_d[a] * inv_sqrt_d[b];
            }
        }
        let neg_grad_eq: Vec<f64> = neg_grad
            .iter()
            .zip(inv_sqrt_d.iter())
            .map(|(&g, &s)| g * s)
            .collect();
        let eta_norm = eta.iter().map(|&v| v * v).sum::<f64>().sqrt();

        for _lm_try in 0..18 {
            let mu_used = mu;
            let mut h_damp = h_eq.clone();
            for a in 0..n_eta {
                h_damp[a * n_eta + a] += mu_used;
            }
            let delta = match solve_dense_llt(&h_damp, n_eta, &neg_grad_eq, 1, LinalgPar::Seq) {
                Ok(mut d) => {
                    for a in 0..n_eta {
                        d[a] *= inv_sqrt_d[a];
                    }
                    d
                }
                Err(_) => {
                    mu = (mu * 8.0).clamp(1e-7, 1e12);
                    continue;
                }
            };

            let mut cand_eta = eta.clone();
            for (ec, &idx) in free_eta.iter().enumerate() {
                cand_eta[idx] = (eta[idx] + delta[ec]).clamp(-eta_bound, eta_bound);
            }
            let cand_w: Vec<f64> = cand_eta.iter().map(|&v| v.exp()).collect();

            let (cand_q, cand_chol, cand_wvals) = if use_metric {
                let damp_q = (mu_used * 1e-2).clamp(1e-6, 1e4);
                match solve_q_metric_given_weights(
                    &cache,
                    points,
                    dim,
                    degree,
                    num_ctrlpts,
                    knots,
                    &cand_w,
                    &metric,
                    fairness,
                    pin_direct,
                    Some((&cur_q, damp_q)),
                ) {
                    Ok(v) => v,
                    Err(_) => {
                        mu = (mu * 8.0).clamp(1e-7, 1e12);
                        continue;
                    }
                }
            } else {
                match solve_q_given_weights(
                    &cache,
                    points,
                    dim,
                    degree,
                    num_ctrlpts,
                    knots,
                    &cand_w,
                    fairness,
                    pin_direct,
                ) {
                    Ok(v) => v,
                    Err(_) => {
                        mu = (mu * 8.0).clamp(1e-7, 1e12);
                        continue;
                    }
                }
            };
            let mut cand_ctrl = q_to_ctrlpts(&cand_q, &cand_w, dim);
            let mut cand_q_final = cand_q;
            let mut cand_chol_final = cand_chol;
            let mut cand_wvals_final = cand_wvals;
            let mut cand_reparam: Option<(Vec<f64>, BasisRowCache)> = None;

            let (cand_ev, cand_cost) = if opts.reparam != ReparamMode::None {
                let (cand_params, cand_cache) = reparam_trial_cache(
                    degree, dim, &cand_ctrl, knots, &cand_w, points, params, pin_direct,
                )?;
                let (mut ev_best, wv_proj) =
                    eval_curve_from_cache(&cand_cache, &cand_ctrl, &cand_w, dim);
                let mut cost_best = eval_objective(
                    &ev_best,
                    points,
                    &cand_ctrl,
                    &cand_eta,
                    dim,
                    fairness,
                    opts.weight_reg_lambda,
                );
                cand_wvals_final = wv_proj;
                if let Ok((q_ref, chol_ref, wv_ref)) = solve_q_given_weights(
                    &cand_cache,
                    points,
                    dim,
                    degree,
                    num_ctrlpts,
                    knots,
                    &cand_w,
                    fairness,
                    pin_direct,
                ) {
                    let ctrl_ref = q_to_ctrlpts(&q_ref, &cand_w, dim);
                    let (ev_ref, _) = eval_curve_from_cache(&cand_cache, &ctrl_ref, &cand_w, dim);
                    let cost_ref = eval_objective(
                        &ev_ref,
                        points,
                        &ctrl_ref,
                        &cand_eta,
                        dim,
                        fairness,
                        opts.weight_reg_lambda,
                    );
                    if !use_metric || cost_ref <= cost_best {
                        cand_q_final = q_ref;
                        cand_chol_final = chol_ref;
                        cand_wvals_final = wv_ref;
                        cand_ctrl = ctrl_ref;
                        ev_best = ev_ref;
                        cost_best = cost_ref;
                    }
                }
                cand_reparam = Some((cand_params, cand_cache));
                (ev_best, cost_best)
            } else {
                let (ev, _) = eval_curve_from_cache(&cache, &cand_ctrl, &cand_w, dim);
                let cost = eval_objective(
                    &ev,
                    points,
                    &cand_ctrl,
                    &cand_eta,
                    dim,
                    fairness,
                    opts.weight_reg_lambda,
                );
                (ev, cost)
            };

            if cand_cost < cur_cost {
                let prev_cost = cur_cost;
                let actual_red = prev_cost - cand_cost;
                let pred_red = lm_predicted_reduction(&delta, &diag_scales, &grad, mu_used);
                let step_norm = (0..n_eta)
                    .map(|ec| {
                        let idx = free_eta[ec];
                        (cand_eta[idx] - eta[idx]).powi(2)
                    })
                    .sum::<f64>()
                    .sqrt();
                let cp_step = cand_ctrl
                    .iter()
                    .zip(ctrlpts.iter())
                    .map(|(&a, &b)| (a - b) * (a - b))
                    .sum::<f64>()
                    .sqrt();
                let total_step = (step_norm * step_norm + cp_step * cp_step).sqrt();
                let cp_norm = ctrlpts.iter().map(|&v| v * v).sum::<f64>().sqrt();
                let param_norm = (eta_norm * eta_norm + cp_norm * cp_norm).sqrt();

                eta = cand_eta;
                weights = cand_w;
                cur_q = cand_q_final;
                if let Some((cand_params, cand_cache)) = cand_reparam {
                    params.copy_from_slice(&cand_params);
                    cache = cand_cache;
                }
                chol = cand_chol_final;
                w_vals = cand_wvals_final;
                ctrlpts = cand_ctrl;
                evals = cand_ev;
                cur_cost = cand_cost;

                mu = lm_update_damping(mu_used, actual_red, pred_red);
                accepted = true;
                if lm_step_converged(
                    total_step,
                    param_norm,
                    prev_cost,
                    cand_cost,
                    pred_red,
                    pgrad_norm,
                    mu_used,
                    opts.tol,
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
