use super::lm_common::{
    add_weight_reg_hessian, apply_point_metric, check_reparam_convergence,
    compute_point_metric_vectors, eval_objective, fill_point_metric_matrix, init_log_weights,
    lm_predicted_reduction, lm_rejected_converged, lm_step_converged, lm_update_damping,
    projected_grad_norm, reparam_trial_cache,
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
            knots,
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
                knots,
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

    let p1 = degree + 1;
    let mut rk_buf = vec![0.0_f64; dim];
    let mut r_eff_buf = vec![0.0_f64; dim];
    let mut m_mat_buf = vec![0.0_f64; dim * dim];
    let mut r_vals = vec![0.0_f64; p1];
    let mut g_vecs = vec![0.0_f64; p1 * dim];
    let mut mg_vecs = vec![0.0_f64; p1 * dim];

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
        let metric = if let Some(ref crv) = cur_curve {
            compute_point_metric_vectors(crv, params, points, opts.reparam, pin_direct)?
        } else {
            super::lm_common::PointMetricTable::empty(dim)
        };

        let mut h = SymBandedMatrix::new(n_vars, bw);
        let mut grad = vec![0.0_f64; n_vars];

        if p1 == 4 && dim == 3 && opts.reparam == ReparamMode::None {
            let mut cur_col_start = usize::MAX;
            let mut loc_n = 0usize;
            let mut loc_vars = [0usize; 16];
            let mut loc_p = [None::<usize>; 4];
            let mut loc_e = [None::<usize>; 4];
            let mut loc_h = [[0.0_f64; 16]; 16];
            let mut loc_g = [0.0_f64; 16];
            let mut all_free_span = false;

            let flush_span = |h_mat: &mut SymBandedMatrix,
                              g_vec: &mut [f64],
                              n_loc: usize,
                              vars: &[usize; 16],
                              lh: &mut [[f64; 16]; 16],
                              lg: &mut [f64; 16]| {
                for r in 0..n_loc {
                    let vr = vars[r];
                    g_vec[vr] += lg[r];
                    lg[r] = 0.0;
                    for (c, &vc) in vars[..=r].iter().enumerate() {
                        let v = lh[r][c];
                        if v != 0.0 {
                            h_mat.add_lower_unchecked(vr, vc, v);
                            lh[r][c] = 0.0;
                        }
                    }
                }
            };

            for (k, &wk) in w_vals.iter().enumerate() {
                let (col_start, basis) = cache.row(k);
                if col_start != cur_col_start {
                    if cur_col_start != usize::MAX {
                        flush_span(&mut h, &mut grad, loc_n, &loc_vars, &mut loc_h, &mut loc_g);
                    }
                    cur_col_start = col_start;
                    loc_n = 0;
                    all_free_span = true;
                    for j in 0..4 {
                        let i = col_start + j;
                        if let Some(vp0) = var_of_p[i * 3] {
                            loc_p[j] = Some(loc_n);
                            loc_vars[loc_n] = vp0;
                            loc_vars[loc_n + 1] = vp0 + 1;
                            loc_vars[loc_n + 2] = vp0 + 2;
                            loc_n += 3;
                        } else {
                            loc_p[j] = None;
                            all_free_span = false;
                        }
                        if let Some(ve) = var_of_eta[i] {
                            loc_e[j] = Some(loc_n);
                            loc_vars[loc_n] = ve;
                            loc_n += 1;
                        } else {
                            loc_e[j] = None;
                            all_free_span = false;
                        }
                    }
                }

                let inv_w = 1.0 / wk;
                let k3 = k * 3;
                let (cx, cy, cz) = (evals[k3], evals[k3 + 1], evals[k3 + 2]);
                let (rx, ry, rz) = (cx - points[k3], cy - points[k3 + 1], cz - points[k3 + 2]);
                let mut rv = [0.0_f64; 4];
                let mut gv = [[0.0_f64; 3]; 4];

                if all_free_span {
                    for j in 0..4 {
                        let i = col_start + j;
                        let r_j = basis[j] * weights[i] * inv_w;
                        rv[j] = r_j;
                        let lp = j * 4;
                        loc_g[lp] += r_j * rx;
                        loc_g[lp + 1] += r_j * ry;
                        loc_g[lp + 2] += r_j * rz;
                        let i3 = i * 3;
                        let gx = ctrlpts[i3] - cx;
                        let gy = ctrlpts[i3 + 1] - cy;
                        let gz = ctrlpts[i3 + 2] - cz;
                        gv[j] = [gx, gy, gz];
                        loc_g[lp + 3] += r_j * (gx * rx + gy * ry + gz * rz);
                    }

                    for a in 0..4 {
                        let r_a = rv[a];
                        let lpa = a * 4;
                        let lea = lpa + 3;
                        let [gax, gay, gaz] = gv[a];
                        for b in 0..=a {
                            let r_ab = r_a * rv[b];
                            let lpb = b * 4;
                            let leb = lpb + 3;
                            let [gbx, gby, gbz] = gv[b];

                            loc_h[lpa][lpb] += r_ab;
                            loc_h[lpa + 1][lpb + 1] += r_ab;
                            loc_h[lpa + 2][lpb + 2] += r_ab;

                            loc_h[lea][lpb] += r_ab * gax;
                            loc_h[lea][lpb + 1] += r_ab * gay;
                            loc_h[lea][lpb + 2] += r_ab * gaz;

                            if a > b {
                                loc_h[lpa][leb] += r_ab * gbx;
                                loc_h[lpa + 1][leb] += r_ab * gby;
                                loc_h[lpa + 2][leb] += r_ab * gbz;
                            }

                            loc_h[lea][leb] += r_ab * (gax * gbx + gay * gby + gaz * gbz);
                        }
                    }
                } else {
                    for j in 0..4 {
                        let i = col_start + j;
                        let r_j = basis[j] * weights[i] * inv_w;
                        rv[j] = r_j;
                        if let Some(lp) = loc_p[j] {
                            loc_g[lp] += r_j * rx;
                            loc_g[lp + 1] += r_j * ry;
                            loc_g[lp + 2] += r_j * rz;
                        }
                        if let Some(le) = loc_e[j] {
                            let i3 = i * 3;
                            let gx = ctrlpts[i3] - cx;
                            let gy = ctrlpts[i3 + 1] - cy;
                            let gz = ctrlpts[i3 + 2] - cz;
                            gv[j] = [gx, gy, gz];
                            loc_g[le] += r_j * (gx * rx + gy * ry + gz * rz);
                        }
                    }

                    for a in 0..4 {
                        let r_a = rv[a];
                        let lpa = loc_p[a];
                        let lea = loc_e[a];
                        let [gax, gay, gaz] = gv[a];
                        for b in 0..=a {
                            let r_ab = r_a * rv[b];
                            let lpb = loc_p[b];
                            let leb = loc_e[b];
                            let [gbx, gby, gbz] = gv[b];
                            if let (Some(pa), Some(pb)) = (lpa, lpb) {
                                loc_h[pa][pb] += r_ab;
                                loc_h[pa + 1][pb + 1] += r_ab;
                                loc_h[pa + 2][pb + 2] += r_ab;
                            }
                            if let (Some(ea), Some(pb)) = (lea, lpb) {
                                loc_h[ea][pb] += r_ab * gax;
                                loc_h[ea][pb + 1] += r_ab * gay;
                                loc_h[ea][pb + 2] += r_ab * gaz;
                            }
                            if a > b {
                                if let (Some(pa), Some(eb)) = (lpa, leb) {
                                    loc_h[pa][eb] += r_ab * gbx;
                                    loc_h[pa + 1][eb] += r_ab * gby;
                                    loc_h[pa + 2][eb] += r_ab * gbz;
                                }
                            }
                            if let (Some(ea), Some(eb)) = (lea, leb) {
                                loc_h[ea][eb] += r_ab * (gax * gbx + gay * gby + gaz * gbz);
                            }
                        }
                    }
                }
            }

            if cur_col_start != usize::MAX {
                flush_span(&mut h, &mut grad, loc_n, &loc_vars, &mut loc_h, &mut loc_g);
            }
        } else if p1 * (dim + 1) <= 16 {
            let mut cur_col_start = usize::MAX;
            let mut loc_n = 0usize;
            let mut loc_vars = [0usize; 16];
            let mut loc_p = [None::<usize>; 8];
            let mut loc_e = [None::<usize>; 8];
            let mut loc_h = [[0.0_f64; 16]; 16];
            let mut loc_g = [0.0_f64; 16];
            let mut all_free_span = false;

            let flush_span = |h_mat: &mut SymBandedMatrix,
                              g_vec: &mut [f64],
                              n_loc: usize,
                              vars: &[usize; 16],
                              lh: &mut [[f64; 16]; 16],
                              lg: &mut [f64; 16]| {
                for r in 0..n_loc {
                    let vr = vars[r];
                    g_vec[vr] += lg[r];
                    lg[r] = 0.0;
                    for (c, &vc) in vars[..=r].iter().enumerate() {
                        let v = lh[r][c];
                        if v != 0.0 {
                            h_mat.add_lower_unchecked(vr, vc, v);
                            lh[r][c] = 0.0;
                        }
                    }
                }
            };

            for k in 0..m {
                let (col_start, basis) = cache.row(k);
                if col_start != cur_col_start {
                    if cur_col_start != usize::MAX {
                        flush_span(&mut h, &mut grad, loc_n, &loc_vars, &mut loc_h, &mut loc_g);
                    }
                    cur_col_start = col_start;
                    loc_n = 0;
                    all_free_span = true;
                    for j in 0..p1 {
                        let i = col_start + j;
                        if let Some(vp0) = var_of_p[i * dim] {
                            loc_p[j] = Some(loc_n);
                            for d in 0..dim {
                                loc_vars[loc_n + d] = vp0 + d;
                            }
                            loc_n += dim;
                        } else {
                            loc_p[j] = None;
                            all_free_span = false;
                        }
                        if let Some(ve) = var_of_eta[i] {
                            loc_e[j] = Some(loc_n);
                            loc_vars[loc_n] = ve;
                            loc_n += 1;
                        } else {
                            loc_e[j] = None;
                            all_free_span = false;
                        }
                    }
                }

                let inv_w = 1.0 / w_vals[k];
                let ck = &evals[k * dim..(k + 1) * dim];
                for d in 0..dim {
                    rk_buf[d] = ck[d] - points[k * dim + d];
                }

                let use_m = metric.active(k);
                let (t_unit, pf) = if use_m {
                    (metric.t_unit(k), metric.proj_factor(k))
                } else {
                    (&[][..], 0.0)
                };
                apply_point_metric(&rk_buf, t_unit, pf, &mut r_eff_buf);
                if use_m {
                    fill_point_metric_matrix(t_unit, pf, dim, &mut m_mat_buf);
                }

                if all_free_span {
                    let stride_cp = dim + 1;
                    for (j, &nb) in basis.iter().enumerate() {
                        let i = col_start + j;
                        let r_j = nb * weights[i] * inv_w;
                        r_vals[j] = r_j;
                        let lp = j * stride_cp;
                        let le = lp + dim;
                        let g_off = j * dim;
                        let mut g_dot_r = 0.0_f64;
                        for d in 0..dim {
                            loc_g[lp + d] += r_j * r_eff_buf[d];
                            let gv = ctrlpts[i * dim + d] - ck[d];
                            g_vecs[g_off + d] = gv;
                            g_dot_r += gv * r_eff_buf[d];
                        }
                        loc_g[le] += r_j * g_dot_r;
                        apply_point_metric(
                            &g_vecs[g_off..g_off + dim],
                            t_unit,
                            pf,
                            &mut mg_vecs[g_off..g_off + dim],
                        );
                    }

                    for a in 0..p1 {
                        let r_a = r_vals[a];
                        let lpa = a * stride_cp;
                        let lea = lpa + dim;
                        let ga_off = a * dim;
                        for (b, &r_b) in r_vals.iter().enumerate().take(a + 1) {
                            let r_ab = r_a * r_b;
                            let lpb = b * stride_cp;
                            let leb = lpb + dim;
                            let gb_off = b * dim;

                            if use_m {
                                for da in 0..dim {
                                    let db_end = if a == b { da + 1 } else { dim };
                                    let m_row = da * dim;
                                    for db in 0..db_end {
                                        loc_h[lpa + da][lpb + db] += r_ab * m_mat_buf[m_row + db];
                                    }
                                }
                            } else {
                                for d in 0..dim {
                                    loc_h[lpa + d][lpb + d] += r_ab;
                                }
                            }

                            for db in 0..dim {
                                loc_h[lea][lpb + db] += r_ab * mg_vecs[ga_off + db];
                            }

                            if a > b {
                                for da in 0..dim {
                                    loc_h[lpa + da][leb] += r_ab * mg_vecs[gb_off + da];
                                }
                            }

                            let mut g_dot_mg = 0.0_f64;
                            for d in 0..dim {
                                g_dot_mg += g_vecs[ga_off + d] * mg_vecs[gb_off + d];
                            }
                            loc_h[lea][leb] += r_ab * g_dot_mg;
                        }
                    }
                } else {
                    for (j, &nb) in basis.iter().enumerate() {
                        let i = col_start + j;
                        let r_j = nb * weights[i] * inv_w;
                        r_vals[j] = r_j;
                        if let Some(lp) = loc_p[j] {
                            for d in 0..dim {
                                loc_g[lp + d] += r_j * r_eff_buf[d];
                            }
                        }
                        if let Some(le) = loc_e[j] {
                            let g_off = j * dim;
                            let mut g_dot_r = 0.0_f64;
                            for d in 0..dim {
                                let gv = ctrlpts[i * dim + d] - ck[d];
                                g_vecs[g_off + d] = gv;
                                g_dot_r += gv * r_eff_buf[d];
                            }
                            loc_g[le] += r_j * g_dot_r;
                            apply_point_metric(
                                &g_vecs[g_off..g_off + dim],
                                t_unit,
                                pf,
                                &mut mg_vecs[g_off..g_off + dim],
                            );
                        }
                    }

                    for a in 0..p1 {
                        let r_a = r_vals[a];
                        let lpa = loc_p[a];
                        let lea = loc_e[a];
                        let ga_off = a * dim;
                        for (b, &r_b) in r_vals.iter().enumerate().take(a + 1) {
                            let r_ab = r_a * r_b;
                            let lpb = loc_p[b];
                            let leb = loc_e[b];
                            let gb_off = b * dim;

                            if let (Some(pa), Some(pb)) = (lpa, lpb) {
                                if use_m {
                                    for da in 0..dim {
                                        let db_end = if a == b { da + 1 } else { dim };
                                        let m_row = da * dim;
                                        for db in 0..db_end {
                                            loc_h[pa + da][pb + db] +=
                                                r_ab * m_mat_buf[m_row + db];
                                        }
                                    }
                                } else {
                                    for d in 0..dim {
                                        loc_h[pa + d][pb + d] += r_ab;
                                    }
                                }
                            }

                            if let (Some(ea), Some(pb)) = (lea, lpb) {
                                for db in 0..dim {
                                    loc_h[ea][pb + db] += r_ab * mg_vecs[ga_off + db];
                                }
                            }

                            if a > b {
                                if let (Some(pa), Some(eb)) = (lpa, leb) {
                                    for da in 0..dim {
                                        loc_h[pa + da][eb] += r_ab * mg_vecs[gb_off + da];
                                    }
                                }
                            }

                            if let (Some(ea), Some(eb)) = (lea, leb) {
                                let mut g_dot_mg = 0.0_f64;
                                for d in 0..dim {
                                    g_dot_mg += g_vecs[ga_off + d] * mg_vecs[gb_off + d];
                                }
                                loc_h[ea][eb] += r_ab * g_dot_mg;
                            }
                        }
                    }
                }
            }

            if cur_col_start != usize::MAX {
                flush_span(&mut h, &mut grad, loc_n, &loc_vars, &mut loc_h, &mut loc_g);
            }
        } else {
            for k in 0..m {
                let (col_start, basis) = cache.row(k);
                let inv_w = 1.0 / w_vals[k];
                let ck = &evals[k * dim..(k + 1) * dim];
                for d in 0..dim {
                    rk_buf[d] = ck[d] - points[k * dim + d];
                }

                let use_m = metric.active(k);
                let (t_unit, pf) = if use_m {
                    (metric.t_unit(k), metric.proj_factor(k))
                } else {
                    (&[][..], 0.0)
                };
                apply_point_metric(&rk_buf, t_unit, pf, &mut r_eff_buf);
                if use_m {
                    fill_point_metric_matrix(t_unit, pf, dim, &mut m_mat_buf);
                }

                for (j, &nb) in basis.iter().enumerate() {
                    let i = col_start + j;
                    let r_j = nb * weights[i] * inv_w;
                    r_vals[j] = r_j;
                    if let Some(vp0) = var_of_p[i * dim] {
                        for d in 0..dim {
                            grad[vp0 + d] += r_j * r_eff_buf[d];
                        }
                    }
                    if let Some(ve) = var_of_eta[i] {
                        let g_off = j * dim;
                        let mut g_dot_r = 0.0_f64;
                        for d in 0..dim {
                            let gv = ctrlpts[i * dim + d] - ck[d];
                            g_vecs[g_off + d] = gv;
                            g_dot_r += gv * r_eff_buf[d];
                        }
                        grad[ve] += r_j * g_dot_r;
                        apply_point_metric(
                            &g_vecs[g_off..g_off + dim],
                            t_unit,
                            pf,
                            &mut mg_vecs[g_off..g_off + dim],
                        );
                    }
                }

                for a in 0..p1 {
                    let ia = col_start + a;
                    let r_a = r_vals[a];
                    let vp_a = var_of_p[ia * dim];
                    let ve_a = var_of_eta[ia];
                    let ga_off = a * dim;

                    for (b, &r_b) in r_vals.iter().enumerate().take(a + 1) {
                        let ib = col_start + b;
                        let r_ab = r_a * r_b;
                        let vp_b = var_of_p[ib * dim];
                        let ve_b = var_of_eta[ib];
                        let gb_off = b * dim;

                        if let (Some(vpa0), Some(vpb0)) = (vp_a, vp_b) {
                            if use_m {
                                for da in 0..dim {
                                    let db_end = if a == b { da + 1 } else { dim };
                                    let m_row = da * dim;
                                    for db in 0..db_end {
                                        h.add_lower(
                                            vpa0 + da,
                                            vpb0 + db,
                                            r_ab * m_mat_buf[m_row + db],
                                        )?;
                                    }
                                }
                            } else {
                                for d in 0..dim {
                                    h.add_lower(vpa0 + d, vpb0 + d, r_ab)?;
                                }
                            }
                        }

                        if let (Some(vea), Some(vpb0)) = (ve_a, vp_b) {
                            for db in 0..dim {
                                h.add_lower(vea, vpb0 + db, r_ab * mg_vecs[ga_off + db])?;
                            }
                        }

                        if a > b {
                            if let (Some(vpa0), Some(veb)) = (vp_a, ve_b) {
                                for da in 0..dim {
                                    h.add_lower(vpa0 + da, veb, r_ab * mg_vecs[gb_off + da])?;
                                }
                            }
                        }

                        if let (Some(vea), Some(veb)) = (ve_a, ve_b) {
                            let mut g_dot_mg = 0.0_f64;
                            for d in 0..dim {
                                g_dot_mg += g_vecs[ga_off + d] * mg_vecs[gb_off + d];
                            }
                            h.add_lower(vea, veb, r_ab * g_dot_mg)?;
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
            if let Some(ref crv) = cur_curve {
                if check_reparam_convergence(crv, points, params, pin_direct, opts.tol)? {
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
        let inv_sqrt_d: Vec<f64> = diag_scales.iter().map(|&s| 1.0 / s.sqrt()).collect();
        let mut h_eq = SymBandedMatrix::new(n_vars, bw);
        for r in 0..n_vars {
            let c_start = r.saturating_sub(bw);
            let sr = inv_sqrt_d[r];
            for (c, &sc) in inv_sqrt_d.iter().enumerate().take(r + 1).skip(c_start) {
                let v = h.get(r, c);
                if v != 0.0 {
                    h_eq.add_lower_unchecked(r, c, v * sr * sc);
                }
            }
        }
        let neg_grad_eq: Vec<f64> = neg_grad
            .iter()
            .zip(inv_sqrt_d.iter())
            .map(|(&g, &s)| g * s)
            .collect();
        let param_norm = (ctrlpts.iter().map(|&v| v * v).sum::<f64>()
            + eta.iter().map(|&v| v * v).sum::<f64>())
        .sqrt();
        let mut accepted = false;
        for _lm_try in 0..18 {
            let mu_used = mu;
            let mut h_damp = h_eq.clone();
            for r in 0..n_vars {
                h_damp.add_lower(r, r, mu_used)?;
            }
            let delta = match BandedCholesky::factor(&h_damp) {
                Ok(ch) => {
                    let mut y = ch.solve_multi(&neg_grad_eq, 1)?;
                    for r in 0..n_vars {
                        y[r] *= inv_sqrt_d[r];
                    }
                    y
                }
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
                let pred_red = lm_predicted_reduction(&delta, &diag_scales, &grad, mu_used);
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

                mu = lm_update_damping(mu_used, actual_red, pred_red);
                accepted = true;
                if lm_step_converged(
                    step_norm,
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
