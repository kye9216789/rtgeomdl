use super::{BasisRowCache, ReparamMode};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::linalg::{BandedCholesky, SymBandedMatrix};
use crate::query::{project_points_batch, ProjectionOptions};

#[inline]
pub(super) fn apply_point_metric(v: &[f64], t_unit: &[f64], pf: f64, out: &mut [f64]) {
    if pf == 0.0 || t_unit.is_empty() {
        out.copy_from_slice(v);
        return;
    }
    let mut dot_vt = 0.0_f64;
    for (&vi, &ti) in v.iter().zip(t_unit.iter()) {
        dot_vt += vi * ti;
    }
    let scale = pf * dot_vt;
    for ((dst, &vi), &ti) in out.iter_mut().zip(v.iter()).zip(t_unit.iter()) {
        *dst = vi - scale * ti;
    }
}

#[inline]
pub(super) fn compute_effective_residual_m2(
    r: &[f64],
    t_unit: &[f64],
    pf: f64,
    out_m2r: &mut [f64],
) {
    if pf == 0.0 || t_unit.is_empty() {
        out_m2r.copy_from_slice(r);
        return;
    }
    let mut dot_rt = 0.0_f64;
    for (&ri, &ti) in r.iter().zip(t_unit.iter()) {
        dot_rt += ri * ti;
    }
    let m2_factor = pf * (2.0 - pf) * dot_rt;
    for ((dst, &ri), &ti) in out_m2r.iter_mut().zip(r.iter()).zip(t_unit.iter()) {
        *dst = ri - m2_factor * ti;
    }
}

#[inline]
pub(super) fn fill_point_metric_matrix(t_unit: &[f64], pf: f64, dim: usize, m_mat: &mut [f64]) {
    for da in 0..dim {
        let ta = pf * t_unit[da];
        for db in 0..dim {
            let base = if da == db { 1.0 } else { 0.0 };
            m_mat[da * dim + db] = base - ta * t_unit[db];
        }
    }
}

pub(super) fn free_weight_indices(num_ctrlpts: usize, fix_last_weight: bool) -> Vec<usize> {
    if num_ctrlpts <= 1 {
        return Vec::new();
    }
    let last_free_end = if fix_last_weight {
        num_ctrlpts - 1
    } else {
        num_ctrlpts
    };
    (1..last_free_end).collect()
}

pub(super) fn init_log_weights(
    init_weights: &[f64],
    num_ctrlpts: usize,
    fix_last_weight: bool,
    eta_bound: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut eta: Vec<f64> = init_weights
        .iter()
        .map(|&w| w.ln().clamp(-eta_bound, eta_bound))
        .collect();
    eta[0] = 0.0;
    if fix_last_weight && num_ctrlpts > 1 {
        eta[num_ctrlpts - 1] = 0.0;
    }
    let weights = eta.iter().map(|&e| e.exp()).collect();
    (eta, weights)
}

pub(super) fn eval_objective(
    evals: &[f64],
    points: &[f64],
    ctrlpts: &[f64],
    eta: &[f64],
    dim: usize,
    fairness: Option<(&SymBandedMatrix, f64)>,
    weight_reg_lambda: f64,
) -> f64 {
    let mut cost = 0.5
        * evals
            .iter()
            .zip(points.iter())
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum::<f64>();

    if let Some((e_mat, lam)) = fairness {
        if lam > 0.0 {
            if let Ok(ep) = e_mat.matvec(ctrlpts, dim) {
                let e_term: f64 = ctrlpts.iter().zip(ep.iter()).map(|(&a, &b)| a * b).sum();
                cost += 0.5 * lam * e_term.max(0.0);
            }
        }
    }

    if weight_reg_lambda > 0.0 && eta.len() > 1 {
        let mut w_reg = 0.0_f64;
        for i in 0..(eta.len() - 1) {
            let diff = eta[i + 1] - eta[i];
            w_reg += diff * diff;
        }
        cost += 0.5 * weight_reg_lambda * w_reg;
    }

    cost
}

pub(super) struct PointMetricTable {
    dim: usize,
    t_units: Vec<f64>,
    speeds: Vec<f64>,
    proj_factors: Vec<f64>,
}

impl PointMetricTable {
    #[inline]
    pub(super) fn empty(dim: usize) -> Self {
        Self {
            dim,
            t_units: Vec::new(),
            speeds: Vec::new(),
            proj_factors: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn active(&self, k: usize) -> bool {
        !self.speeds.is_empty() && self.speeds[k] > 0.0
    }

    #[inline]
    pub(super) fn t_unit(&self, k: usize) -> &[f64] {
        &self.t_units[k * self.dim..(k + 1) * self.dim]
    }

    #[inline]
    pub(super) fn proj_factor(&self, k: usize) -> f64 {
        self.proj_factors[k]
    }
}

pub(super) fn compute_point_metric_vectors(
    curve: &NurbsCurve,
    params: &[f64],
    points: &[f64],
    mode: ReparamMode,
    pin_direct: bool,
) -> Result<PointMetricTable, NurbsError> {
    let m = params.len();
    let dim = curve.dim();
    if !matches!(mode, ReparamMode::SchurOdr | ReparamMode::TdmSdm) {
        return Ok(PointMetricTable {
            dim,
            t_units: Vec::new(),
            speeds: Vec::new(),
            proj_factors: Vec::new(),
        });
    }

    let order = if mode == ReparamMode::TdmSdm { 2 } else { 1 };
    let all_ders = curve.eval_ders_batch(params, order)?;
    let ders_stride = (order + 1) * dim;
    let (dom_a, dom_b) = curve.domain();
    let boundary_tol = 1e-12 * (dom_b - dom_a).max(1.0);
    let mut t_units = vec![0.0_f64; m * dim];
    let mut speeds = vec![0.0_f64; m];
    let mut proj_factors = vec![0.0_f64; m];
    let mut r_buf = vec![0.0_f64; dim];
    let mut a_perp_buf = vec![0.0_f64; dim];

    for (k, &u) in params.iter().enumerate() {
        if (pin_direct && (k == 0 || k + 1 == m))
            || u <= dom_a + boundary_tol
            || u >= dom_b - boundary_tol
        {
            continue;
        }
        let ders = &all_ders[k * ders_stride..(k + 1) * ders_stride];
        let c0 = &ders[0..dim];
        let c1 = &ders[dim..2 * dim];
        let c1_sq: f64 = c1.iter().map(|&v| v * v).sum();
        if c1_sq <= 1e-24 {
            continue;
        }
        let speed = c1_sq.sqrt();
        let inv_speed = 1.0 / speed;
        let t_slot = &mut t_units[k * dim..(k + 1) * dim];
        for (dst, &v) in t_slot.iter_mut().zip(c1.iter()) {
            *dst = v * inv_speed;
        }
        let mut proj_factor = 1.0_f64;
        if mode == ReparamMode::TdmSdm {
            let c2 = &ders[2 * dim..3 * dim];
            let pt = &points[k * dim..(k + 1) * dim];
            let mut dist_sq = 0.0_f64;
            let mut c2_dot_t = 0.0_f64;
            for d in 0..dim {
                let rv = c0[d] - pt[d];
                r_buf[d] = rv;
                dist_sq += rv * rv;
                c2_dot_t += c2[d] * t_slot[d];
            }
            let dist = dist_sq.sqrt();
            let mut a_perp_sq = 0.0_f64;
            for d in 0..dim {
                let av = c2[d] - c2_dot_t * t_slot[d];
                a_perp_buf[d] = av;
                a_perp_sq += av * av;
            }
            let a_perp_norm = a_perp_sq.sqrt();
            let kappa = a_perp_norm / c1_sq;
            if kappa > 1e-12 && dist > 1e-14 {
                let rho = 1.0 / kappa;
                let inv_an = 1.0 / a_perp_norm;
                let mut r_dot_n = 0.0_f64;
                for d in 0..dim {
                    r_dot_n += r_buf[d] * a_perp_buf[d] * inv_an;
                }
                if r_dot_n > 0.0 {
                    proj_factor = rho / (dist + rho);
                }
            }
        }
        speeds[k] = speed;
        proj_factors[k] = proj_factor;
    }
    Ok(PointMetricTable {
        dim,
        t_units,
        speeds,
        proj_factors,
    })
}

pub(super) fn update_params_projected(
    curve: &NurbsCurve,
    points: &[f64],
    params: &mut [f64],
    pin_endpoints: bool,
) -> Result<(), NurbsError> {
    let proj_opts = ProjectionOptions {
        point_tol: 1e-12,
        cosine_tol: 1e-12,
        max_iter: 24,
        ..ProjectionOptions::default()
    };
    let proj = project_points_batch(curve, points, Some(params), Some(proj_opts))?;
    let (dom_a, dom_b) = curve.domain();
    let m = params.len();
    for (k, slot) in params.iter_mut().enumerate() {
        if pin_endpoints && k == 0 {
            *slot = dom_a;
        } else if pin_endpoints && k + 1 == m {
            *slot = dom_b;
        } else {
            *slot = proj.params[k].clamp(dom_a, dom_b);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn reparam_trial_cache(
    degree: usize,
    dim: usize,
    ctrlpts: &[f64],
    knots: &[f64],
    weights: &[f64],
    points: &[f64],
    base_params: &[f64],
    pin_direct: bool,
) -> Result<(Vec<f64>, BasisRowCache), NurbsError> {
    let mut cand_params = base_params.to_vec();
    let trial_crv = NurbsCurve::new(
        degree,
        dim,
        ctrlpts.to_vec(),
        knots.to_vec(),
        Some(weights.to_vec()),
    )?;
    update_params_projected(&trial_crv, points, &mut cand_params, pin_direct)?;
    let cache = BasisRowCache::build(&cand_params, knots, degree, weights.len())?;
    Ok((cand_params, cache))
}

pub(super) fn check_reparam_convergence(
    cur_curve: &NurbsCurve,
    points: &[f64],
    params: &mut [f64],
    pin_direct: bool,
    tol: f64,
) -> Result<bool, NurbsError> {
    let prev_params = params.to_vec();
    update_params_projected(cur_curve, points, params, pin_direct)?;
    let max_du = params
        .iter()
        .zip(prev_params.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    Ok(max_du <= tol.sqrt())
}

pub(super) fn projected_grad_norm(
    grad: &[f64],
    eta: &[f64],
    var_of_eta: &[Option<usize>],
    eta_bound: f64,
) -> f64 {
    let mut is_clamped = vec![false; grad.len()];
    for (idx, opt_v) in var_of_eta.iter().enumerate() {
        if let Some(v) = *opt_v {
            let g = grad[v];
            if (eta[idx] <= -eta_bound + 1e-12 && g > 0.0)
                || (eta[idx] >= eta_bound - 1e-12 && g < 0.0)
            {
                is_clamped[v] = true;
            }
        }
    }
    grad.iter()
        .enumerate()
        .filter(|&(i, _)| !is_clamped[i])
        .map(|(_, &g)| g * g)
        .sum::<f64>()
        .sqrt()
}

pub(super) fn add_weight_reg_hessian<F>(
    eta: &[f64],
    var_of_eta: &[Option<usize>],
    weight_reg_lambda: f64,
    grad: &mut [f64],
    mut add_lower: F,
) -> Result<(), NurbsError>
where
    F: FnMut(usize, usize, f64) -> Result<(), NurbsError>,
{
    if weight_reg_lambda <= 0.0 || eta.len() <= 1 {
        return Ok(());
    }
    let lw = weight_reg_lambda;
    for i in 0..(eta.len() - 1) {
        let diff = eta[i + 1] - eta[i];
        if let Some(v0) = var_of_eta[i] {
            grad[v0] -= lw * diff;
            add_lower(v0, v0, lw)?;
        }
        if let Some(v1) = var_of_eta[i + 1] {
            grad[v1] += lw * diff;
            add_lower(v1, v1, lw)?;
        }
        if let (Some(v0), Some(v1)) = (var_of_eta[i], var_of_eta[i + 1]) {
            let (r, c) = if v0 >= v1 { (v0, v1) } else { (v1, v0) };
            add_lower(r, c, -lw)?;
        }
    }
    Ok(())
}

pub(super) fn lm_predicted_reduction(
    delta: &[f64],
    diag_scales: &[f64],
    grad: &[f64],
    mu: f64,
) -> f64 {
    0.5 * delta
        .iter()
        .zip(diag_scales.iter())
        .zip(grad.iter())
        .map(|((&d, &s), &g)| d * (mu * s * d - g))
        .sum::<f64>()
}

pub(super) fn lm_update_damping(mu: f64, actual_red: f64, pred_red: f64) -> f64 {
    let gain = actual_red / pred_red.max(1e-30);
    if gain > 0.75 {
        (mu * 0.3).max(1e-10)
    } else if gain < 0.25 {
        (mu * 2.0).min(1e12)
    } else {
        mu
    }
}

pub(super) fn lm_step_converged(
    step_norm: f64,
    param_norm: f64,
    prev_cost: f64,
    cand_cost: f64,
    pred_red: f64,
    tol: f64,
) -> bool {
    let rel_improv = (prev_cost - cand_cost) / prev_cost.max(1e-30);
    step_norm <= tol * (1.0 + param_norm)
        || cand_cost <= 0.5e-4 * tol * tol
        || (rel_improv <= tol
            && (step_norm <= tol.sqrt() * (1.0 + param_norm)
                || pred_red <= tol * cand_cost.max(1e-30)))
}

pub(super) fn lm_rejected_converged(pgrad_norm: f64, cur_cost: f64, tol: f64) -> bool {
    pgrad_norm <= tol.sqrt() * (1.0 + cur_cost) || cur_cost <= tol * tol
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_q_metric_given_weights(
    cache: &BasisRowCache,
    points: &[f64],
    dim: usize,
    degree: usize,
    num_ctrlpts: usize,
    weights: &[f64],
    metric: &PointMetricTable,
    fairness: Option<(&SymBandedMatrix, f64)>,
    pin_direct: bool,
    anchor_q: Option<(&[f64], f64)>,
) -> Result<(Vec<f64>, BandedCholesky, Vec<f64>), NurbsError> {
    let m = cache.spans.len();
    let n_free_cp = if pin_direct {
        num_ctrlpts.saturating_sub(2)
    } else {
        num_ctrlpts
    };
    let n_vars = n_free_cp * dim;
    let mut q_pts = vec![0.0_f64; num_ctrlpts * dim];
    if pin_direct {
        let last_cp = num_ctrlpts - 1;
        let last_pt = m - 1;
        for d in 0..dim {
            q_pts[d] = weights[0] * points[d];
            q_pts[last_cp * dim + d] = weights[last_cp] * points[last_pt * dim + d];
        }
    }
    let mut w_denom = vec![0.0_f64; m];
    for (k, w_slot) in w_denom.iter_mut().enumerate() {
        let (col_start, basis) = cache.row(k);
        let mut w_sum = 0.0_f64;
        for (j, &nb) in basis.iter().enumerate() {
            w_sum += weights[col_start + j] * nb;
        }
        if !w_sum.is_finite() || w_sum <= 1e-15 {
            return Err(NurbsError::ZeroRationalDenominator { u: cache.params[k] });
        }
        *w_slot = w_sum;
    }
    if n_vars == 0 {
        let dummy = SymBandedMatrix::new(0, 0);
        return Ok((q_pts, BandedCholesky::factor(&dummy)?, w_denom));
    }

    let bw = ((degree + 1) * dim).min(n_vars.saturating_sub(1));
    let mut sys = SymBandedMatrix::new(n_vars, bw);
    let mut rhs = vec![0.0_f64; n_vars];
    let mut target = vec![0.0_f64; dim];

    for (k, &w_sum) in w_denom.iter().enumerate() {
        let (col_start, basis) = cache.row(k);
        let inv_w = 1.0 / w_sum;
        target.copy_from_slice(&points[k * dim..(k + 1) * dim]);
        if pin_direct {
            for (j, &nb) in basis.iter().enumerate() {
                let i = col_start + j;
                if i == 0 || i == num_ctrlpts - 1 {
                    let phi = nb * inv_w;
                    for d in 0..dim {
                        target[d] -= phi * q_pts[i * dim + d];
                    }
                }
            }
        }
        let use_m = metric.active(k);
        let (t_unit, pf) = if use_m {
            (metric.t_unit(k), metric.proj_factor(k))
        } else {
            (&[][..], 0.0)
        };
        let t_dot_target: f64 = if use_m {
            target.iter().zip(t_unit.iter()).map(|(&a, &b)| a * b).sum()
        } else {
            0.0
        };
        if use_m {
            for d in 0..dim {
                target[d] -= pf * t_dot_target * t_unit[d];
            }
        }

        for (a, &na) in basis.iter().enumerate() {
            let ia = col_start + a;
            if pin_direct && (ia == 0 || ia == num_ctrlpts - 1) {
                continue;
            }
            let fa = if pin_direct { ia - 1 } else { ia };
            let phi_a = na * inv_w;
            for d in 0..dim {
                rhs[fa * dim + d] += phi_a * target[d];
            }
            for (b, &nb) in basis.iter().enumerate().take(a + 1) {
                let ib = col_start + b;
                if pin_direct && (ib == 0 || ib == num_ctrlpts - 1) {
                    continue;
                }
                let fb = if pin_direct { ib - 1 } else { ib };
                let phi_ab = phi_a * (nb * inv_w);
                if use_m {
                    for da in 0..dim {
                        let ra = fa * dim + da;
                        let db_end = if fa == fb { da + 1 } else { dim };
                        let pta = pf * t_unit[da];
                        for (db, &tb) in t_unit.iter().enumerate().take(db_end) {
                            let cb = fb * dim + db;
                            let m_val = (if da == db { 1.0 } else { 0.0 }) - pta * tb;
                            if m_val != 0.0 {
                                sys.add_lower(ra, cb, phi_ab * m_val)?;
                            }
                        }
                    }
                } else {
                    for d in 0..dim {
                        sys.add_lower(fa * dim + d, fb * dim + d, phi_ab)?;
                    }
                }
            }
        }
    }

    if let Some((e_mat, lam)) = fairness {
        if lam > 0.0 {
            for i in 0..num_ctrlpts {
                if pin_direct && (i == 0 || i == num_ctrlpts - 1) {
                    continue;
                }
                let fi = if pin_direct { i - 1 } else { i };
                let j_start = i.saturating_sub(degree);
                let j_end = (i + degree + 1).min(num_ctrlpts);
                for j in j_start..j_end {
                    let e_ij = lam * e_mat.get(i, j) / (weights[i] * weights[j]);
                    if e_ij == 0.0 {
                        continue;
                    }
                    if pin_direct && (j == 0 || j == num_ctrlpts - 1) {
                        for d in 0..dim {
                            rhs[fi * dim + d] -= e_ij * q_pts[j * dim + d];
                        }
                    } else if j <= i {
                        let fj = if pin_direct { j - 1 } else { j };
                        for d in 0..dim {
                            sys.add_lower(fi * dim + d, fj * dim + d, e_ij)?;
                        }
                    }
                }
            }
        }
    }

    if let Some((q_ref, damp)) = anchor_q {
        if damp > 0.0 {
            for fi in 0..n_free_cp {
                let i = if pin_direct { fi + 1 } else { fi };
                for d in 0..dim {
                    let r = fi * dim + d;
                    let scale = sys.get(r, r).max(1e-6);
                    let w_d = damp * scale;
                    sys.add_lower(r, r, w_d)?;
                    rhs[r] += w_d * q_ref[i * dim + d];
                }
            }
        }
    }

    let chol = match BandedCholesky::factor(&sys) {
        Ok(c) => c,
        Err(_) => {
            for r in 0..n_vars {
                sys.add_lower(r, r, 1e-10)?;
            }
            BandedCholesky::factor(&sys)?
        }
    };
    let sol = chol.solve_multi(&rhs, 1)?;
    if pin_direct {
        q_pts[dim..(num_ctrlpts - 1) * dim].copy_from_slice(&sol);
    } else {
        q_pts.copy_from_slice(&sol);
    }
    Ok((q_pts, chol, w_denom))
}
