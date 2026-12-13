use crate::basis::{basis_funs_unchecked, find_span_from_hint};
use crate::conics::{
    classify_implicit_conic, eval_implicit_conic, implicit_to_rational_conic, ConicType,
};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::fitting::{normalize_data, FitResult};
use crate::knot::{approx_knots, is_clamped};
use crate::linalg::{
    check_schoenberg_whitney, fairness_matrix_banded, solve_dense_llt, solve_dense_qr_lstsq,
    symmetric_eigen_dense, BandedCholesky, LinalgPar, SymBandedMatrix,
};
use crate::param::{parameterize_points, ParamMethod};
use crate::query::{project_points_batch, ProjectionOptions};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RationalFitStrategy {
    Auto,
    VarPro,
    FullLm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReparamMode {
    None,
    Alternating,
    TdmSdm,
    SchurOdr,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RationalFitOptions {
    pub param_method: ParamMethod,
    pub strategy: RationalFitStrategy,
    pub reparam: ReparamMode,
    pub pin_endpoints: bool,
    pub smoothing_lambda: f64,
    pub weight_reg_lambda: f64,
    pub max_weight_ratio: f64,
    pub max_iter: usize,
    pub tol: f64,
    pub use_sk_init: bool,
}

impl Default for RationalFitOptions {
    fn default() -> Self {
        Self {
            param_method: ParamMethod::ChordLength,
            strategy: RationalFitStrategy::Auto,
            reparam: ReparamMode::SchurOdr,
            pin_endpoints: true,
            smoothing_lambda: 0.0,
            weight_reg_lambda: 0.0,
            max_weight_ratio: 100.0,
            max_iter: 60,
            tol: 1e-10,
            use_sk_init: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConicFitResult {
    pub curve: NurbsCurve,
    pub conic_type: ConicType,
    pub implicit_coeffs: [f64; 6],
    pub max_error: f64,
    pub rms_error: f64,
    pub converged: bool,
}

fn validate_rational_options(opts: &RationalFitOptions) -> Result<(), NurbsError> {
    if !opts.smoothing_lambda.is_finite() || opts.smoothing_lambda < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "smoothing_lambda must be finite and non-negative",
        });
    }
    if !opts.weight_reg_lambda.is_finite() || opts.weight_reg_lambda < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "weight_reg_lambda must be finite and non-negative",
        });
    }
    if !opts.max_weight_ratio.is_finite() || opts.max_weight_ratio < 1.0 {
        return Err(NurbsError::InvalidRange {
            reason: "max_weight_ratio must be finite and >= 1.0",
        });
    }
    if !opts.tol.is_finite() || opts.tol < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "tol must be finite and non-negative",
        });
    }
    Ok(())
}

fn validate_knots_for_fit(
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Result<(), NurbsError> {
    let expected = num_ctrlpts + degree + 1;
    if knots.len() != expected {
        return Err(NurbsError::InvalidKnotVectorLength {
            expected,
            actual: knots.len(),
        });
    }
    for (idx, &k) in knots.iter().enumerate() {
        if !k.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "knots",
                index: idx,
                value: k,
            });
        }
        if idx > 0 && k < knots[idx - 1] {
            return Err(NurbsError::NonMonotonicKnotVector {
                index: idx,
                prev: knots[idx - 1],
                next: k,
            });
        }
    }
    if knots[num_ctrlpts] <= knots[degree] {
        return Err(NurbsError::DegenerateDomain {
            start: knots[degree],
            end: knots[num_ctrlpts],
        });
    }
    Ok(())
}

fn validate_params_for_fit(params: &[f64], expected: usize) -> Result<(), NurbsError> {
    if params.len() != expected {
        return Err(NurbsError::OutputBufferMismatch {
            expected,
            actual: params.len(),
        });
    }
    for (idx, &u) in params.iter().enumerate() {
        if !u.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "params",
                index: idx,
                value: u,
            });
        }
        if idx > 0 && u < params[idx - 1] {
            return Err(NurbsError::InvalidParameters {
                reason: "parameters must be non-decreasing",
            });
        }
    }
    Ok(())
}

struct BasisRowCache {
    params: Vec<f64>,
    spans: Vec<usize>,
    values: Vec<f64>,
    stride: usize,
}

impl BasisRowCache {
    fn build(
        params: &[f64],
        knots: &[f64],
        degree: usize,
        num_ctrlpts: usize,
    ) -> Result<Self, NurbsError> {
        validate_knots_for_fit(knots, degree, num_ctrlpts)?;
        let u_min = knots[degree];
        let u_max = knots[num_ctrlpts];
        let m = params.len();
        let stride = degree + 1;
        let n = num_ctrlpts - 1;
        let mut spans = Vec::with_capacity(m);
        let mut values = vec![0.0_f64; m * stride];
        let mut left = vec![0.0_f64; stride];
        let mut right = vec![0.0_f64; stride];
        let mut hint = degree;

        for (k, &u) in params.iter().enumerate() {
            if !u.is_finite() || u < u_min || u > u_max {
                return Err(NurbsError::ParameterOutOfDomain {
                    u,
                    start: u_min,
                    end: u_max,
                });
            }
            let span = find_span_from_hint(n, degree, u, knots, hint);
            hint = span;
            spans.push(span);
            basis_funs_unchecked(
                span,
                u,
                degree,
                knots,
                &mut values[k * stride..(k + 1) * stride],
                &mut left,
                &mut right,
            );
        }
        Ok(Self {
            params: params.to_vec(),
            spans,
            values,
            stride,
        })
    }

    #[inline]
    fn row(&self, k: usize) -> (usize, &[f64]) {
        let span = self.spans[k];
        let col_start = span + 1 - self.stride;
        (
            col_start,
            &self.values[k * self.stride..(k + 1) * self.stride],
        )
    }
}

fn eval_curve_from_cache(
    cache: &BasisRowCache,
    ctrlpts: &[f64],
    weights: &[f64],
    dim: usize,
) -> (Vec<f64>, Vec<f64>) {
    let m = cache.spans.len();
    let mut evals = vec![0.0_f64; m * dim];
    let mut w_vals = vec![0.0_f64; m];
    for k in 0..m {
        let (col_start, basis) = cache.row(k);
        let mut w_sum = 0.0_f64;
        for (j, &nb) in basis.iter().enumerate() {
            let i = col_start + j;
            let wn = weights[i] * nb;
            w_sum += wn;
            for d in 0..dim {
                evals[k * dim + d] += wn * ctrlpts[i * dim + d];
            }
        }
        w_vals[k] = w_sum;
        let inv_w = 1.0 / w_sum;
        for d in 0..dim {
            evals[k * dim + d] *= inv_w;
        }
    }
    (evals, w_vals)
}

#[allow(clippy::too_many_arguments)]
fn solve_q_given_weights(
    cache: &BasisRowCache,
    points: &[f64],
    dim: usize,
    degree: usize,
    num_ctrlpts: usize,
    weights: &[f64],
    fairness: Option<(&SymBandedMatrix, f64)>,
    pin_direct: bool,
) -> Result<(Vec<f64>, BandedCholesky, Vec<f64>), NurbsError> {
    let m = cache.spans.len();
    let mut sys = SymBandedMatrix::new(num_ctrlpts, degree);
    let mut rhs = vec![0.0_f64; num_ctrlpts * dim];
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
        let inv_w = 1.0 / w_sum;
        let pt = &points[k * dim..(k + 1) * dim];
        for (a, &na) in basis.iter().enumerate() {
            let row = col_start + a;
            let phi_a = na * inv_w;
            for d in 0..dim {
                rhs[row * dim + d] += phi_a * pt[d];
            }
            for (b, &nb) in basis.iter().enumerate().take(a + 1) {
                let col = col_start + b;
                let phi_b = nb * inv_w;
                sys.add_lower(row, col, phi_a * phi_b)?;
            }
        }
    }

    if let Some((e_mat, lam)) = fairness {
        if lam > 0.0 {
            for i in 0..num_ctrlpts {
                let j_start = i.saturating_sub(degree);
                for j in j_start..=i {
                    let e_ij = e_mat.get(i, j);
                    if e_ij != 0.0 {
                        sys.add_lower(i, j, lam * e_ij / (weights[i] * weights[j]))?;
                    }
                }
            }
        }
    }

    let mut q_pts = vec![0.0_f64; num_ctrlpts * dim];
    if pin_direct {
        let last_cp = num_ctrlpts - 1;
        let last_pt = m - 1;
        for d in 0..dim {
            q_pts[d] = weights[0] * points[d];
            q_pts[last_cp * dim + d] = weights[last_cp] * points[last_pt * dim + d];
        }
        if num_ctrlpts <= 2 {
            let dummy = SymBandedMatrix::new(0, 0);
            let chol = BandedCholesky::factor(&dummy)?;
            return Ok((q_pts, chol, w_denom));
        }
        let n_int = num_ctrlpts - 2;
        let bw = degree.min(n_int.saturating_sub(1));
        let mut sub_sys = SymBandedMatrix::new(n_int, bw);
        let mut rhs_int = vec![0.0_f64; n_int * dim];
        for r in 0..n_int {
            let row_full = r + 1;
            let a_r0 = sys.get(row_full, 0);
            let a_rn = sys.get(row_full, last_cp);
            for d in 0..dim {
                rhs_int[r * dim + d] =
                    rhs[row_full * dim + d] - a_r0 * q_pts[d] - a_rn * q_pts[last_cp * dim + d];
            }
            let c_start = r.saturating_sub(bw);
            for c in c_start..=r {
                sub_sys.add_lower(r, c, sys.get(row_full, c + 1))?;
            }
        }
        let chol = match BandedCholesky::factor(&sub_sys) {
            Ok(c) => c,
            Err(_) => {
                for r in 0..n_int {
                    sub_sys.add_lower(r, r, 1e-12)?;
                }
                BandedCholesky::factor(&sub_sys)?
            }
        };
        let sol = chol.solve_multi(&rhs_int, dim)?;
        q_pts[dim..(num_ctrlpts - 1) * dim].copy_from_slice(&sol);
        return Ok((q_pts, chol, w_denom));
    }

    let chol = match BandedCholesky::factor(&sys) {
        Ok(c) => c,
        Err(_) => {
            if fairness.is_none_or(|(_, lam)| lam == 0.0) {
                let mut design = vec![0.0_f64; m * num_ctrlpts];
                for (k, &w_sum) in w_denom.iter().enumerate() {
                    let (col_start, basis) = cache.row(k);
                    let inv_w = 1.0 / w_sum;
                    for (j, &nb) in basis.iter().enumerate() {
                        design[k * num_ctrlpts + col_start + j] = nb * inv_w;
                    }
                }
                let q_qr =
                    solve_dense_qr_lstsq(&design, m, num_ctrlpts, points, dim, LinalgPar::Seq)?;
                for r in 0..num_ctrlpts {
                    sys.add_lower(r, r, 1e-12)?;
                }
                let chol_reg = BandedCholesky::factor(&sys)?;
                return Ok((q_qr, chol_reg, w_denom));
            }
            for r in 0..num_ctrlpts {
                sys.add_lower(r, r, 1e-12)?;
            }
            BandedCholesky::factor(&sys)?
        }
    };
    let q_sol = chol.solve_multi(&rhs, dim)?;
    Ok((q_sol, chol, w_denom))
}

#[allow(clippy::too_many_arguments)]
fn solve_q_metric_given_weights(
    cache: &BasisRowCache,
    points: &[f64],
    dim: usize,
    degree: usize,
    num_ctrlpts: usize,
    weights: &[f64],
    metric: &[(Vec<f64>, f64, f64)],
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
        let use_m = !metric.is_empty() && metric[k].1 > 0.0;
        let (t_unit, pf) = if use_m {
            (metric[k].0.as_slice(), metric[k].2)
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
                for da in 0..dim {
                    let ra = fa * dim + da;
                    let db_end = if fa == fb { da + 1 } else { dim };
                    for db in 0..db_end {
                        let cb = fb * dim + db;
                        let m_val = if use_m {
                            (if da == db { 1.0 } else { 0.0 }) - pf * t_unit[da] * t_unit[db]
                        } else if da == db {
                            1.0
                        } else {
                            0.0
                        };
                        if m_val != 0.0 {
                            sys.add_lower(ra, cb, phi_ab * m_val)?;
                        }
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

fn q_to_ctrlpts(q_pts: &[f64], weights: &[f64], dim: usize) -> Vec<f64> {
    let n = weights.len();
    let mut ctrlpts = vec![0.0_f64; n * dim];
    for i in 0..n {
        let inv_w = 1.0 / weights[i];
        for d in 0..dim {
            ctrlpts[i * dim + d] = q_pts[i * dim + d] * inv_w;
        }
    }
    ctrlpts
}

#[allow(clippy::too_many_arguments)]
pub fn fit_rational_fixed_weights(
    points: &[f64],
    dim: usize,
    degree: usize,
    weights: &[f64],
    pin_endpoints: bool,
    smoothing_lambda: f64,
    param_method: ParamMethod,
    custom_params: Option<&[f64]>,
    custom_knots: Option<&[f64]>,
) -> Result<FitResult, NurbsError> {
    if !smoothing_lambda.is_finite() || smoothing_lambda < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "smoothing_lambda must be finite and non-negative",
        });
    }
    let norm = normalize_data(points, dim)?;
    let num_pts = norm.points.len() / dim;
    let num_ctrlpts = weights.len();
    if num_ctrlpts == 0 {
        return Err(NurbsError::EmptyControlPoints);
    }
    if degree == 0 || degree >= num_ctrlpts {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts,
        });
    }
    if num_pts < num_ctrlpts {
        return Err(NurbsError::InvalidParameters {
            reason: "number of data points must be at least num_ctrlpts",
        });
    }
    for (idx, &w) in weights.iter().enumerate() {
        if !w.is_finite() || w <= 0.0 {
            return Err(NurbsError::NonPositiveWeight {
                index: idx,
                weight: w,
            });
        }
    }

    let params = match custom_params {
        Some(p) => {
            validate_params_for_fit(p, num_pts)?;
            p.to_vec()
        }
        None => parameterize_points(points, dim, param_method)?,
    };

    let knots = match custom_knots {
        Some(kv) => {
            validate_knots_for_fit(kv, degree, num_ctrlpts)?;
            check_schoenberg_whitney(&params, kv, degree, num_ctrlpts)?;
            kv.to_vec()
        }
        None => approx_knots(degree, num_ctrlpts, &params)?,
    };

    let pin_direct = pin_endpoints
        && is_clamped(&knots, degree)
        && (params[0] - knots[degree]).abs() <= 1e-12
        && (params[num_pts - 1] - knots[num_ctrlpts]).abs() <= 1e-12;

    let cache = BasisRowCache::build(&params, &knots, degree, num_ctrlpts)?;
    let fairness = if smoothing_lambda > 0.0 {
        Some(fairness_matrix_banded(&knots, degree, num_ctrlpts)?)
    } else {
        None
    };
    let (q_pts, _, _) = solve_q_given_weights(
        &cache,
        &norm.points,
        dim,
        degree,
        num_ctrlpts,
        weights,
        fairness.as_ref().map(|e| (e, smoothing_lambda)),
        pin_direct,
    )?;

    let mut ctrlpts = q_to_ctrlpts(&q_pts, weights, dim);
    norm.unscale_ctrlpts(&mut ctrlpts);
    let curve = NurbsCurve::new(degree, dim, ctrlpts, knots, Some(weights.to_vec()))?;
    let (max_error, rms_error) = crate::fitting::compute_eval_errors(&curve, &params, points)?;

    Ok(FitResult {
        curve,
        max_error,
        rms_error,
        iterations: 1,
        converged: true,
    })
}

fn free_weight_indices(num_ctrlpts: usize, fix_last_weight: bool) -> Vec<usize> {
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

pub fn rational_curve_jacobians(
    curve: &NurbsCurve,
    params: &[f64],
    fix_last_weight: bool,
) -> Result<(Vec<f64>, Vec<f64>), NurbsError> {
    let dim = curve.dim();
    let degree = curve.degree();
    let num_ctrlpts = curve.num_ctrlpts();
    let m = params.len();
    let weights: Vec<f64> = match curve.weights() {
        Some(ws) => ws.to_vec(),
        None => vec![1.0_f64; num_ctrlpts],
    };

    let cache = BasisRowCache::build(params, curve.knots(), degree, num_ctrlpts)?;
    let (evals, w_vals) = eval_curve_from_cache(&cache, curve.ctrlpts(), &weights, dim);

    let free_eta: Vec<usize> = if fix_last_weight {
        (1..num_ctrlpts.saturating_sub(1)).collect()
    } else {
        (1..num_ctrlpts).collect()
    };
    let n_p_cols = num_ctrlpts * dim;
    let n_eta_cols = free_eta.len();

    let mut eta_col_of = vec![None; num_ctrlpts];
    for (col, &idx) in free_eta.iter().enumerate() {
        eta_col_of[idx] = Some(col);
    }

    let mut jac_p = vec![0.0_f64; m * dim * n_p_cols];
    let mut jac_eta = vec![0.0_f64; m * dim * n_eta_cols];

    for k in 0..m {
        let (col_start, basis) = cache.row(k);
        let inv_w = 1.0 / w_vals[k];
        let ck = &evals[k * dim..(k + 1) * dim];
        for (j, &nb) in basis.iter().enumerate() {
            let i = col_start + j;
            let r_i = nb * weights[i] * inv_w;
            for d in 0..dim {
                let row = k * dim + d;
                jac_p[row * n_p_cols + i * dim + d] = r_i;
                if let Some(ec) = eta_col_of[i] {
                    jac_eta[row * n_eta_cols + ec] = r_i * (curve.ctrlpts()[i * dim + d] - ck[d]);
                }
            }
        }
    }

    Ok((jac_p, jac_eta))
}

#[allow(clippy::too_many_arguments)]
fn sk_algebraic_init(
    cache: &BasisRowCache,
    points: &[f64],
    dim: usize,
    degree: usize,
    num_ctrlpts: usize,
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

fn eval_objective(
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

fn compute_point_metric_vectors(
    curve: &NurbsCurve,
    params: &[f64],
    points: &[f64],
    mode: ReparamMode,
    pin_direct: bool,
) -> Result<Vec<(Vec<f64>, f64, f64)>, NurbsError> {
    let m = params.len();
    let dim = curve.dim();
    let mut out = Vec::with_capacity(m);
    if !matches!(mode, ReparamMode::SchurOdr | ReparamMode::TdmSdm) {
        return Ok(out);
    }

    let order = if mode == ReparamMode::TdmSdm { 2 } else { 1 };
    let all_ders = curve.eval_ders_batch(params, order)?;
    let ders_stride = (order + 1) * dim;
    let (dom_a, dom_b) = curve.domain();
    let boundary_tol = 1e-12 * (dom_b - dom_a).max(1.0);
    let mut r_buf = vec![0.0_f64; dim];
    let mut a_perp_buf = vec![0.0_f64; dim];

    for (k, &u) in params.iter().enumerate() {
        if (pin_direct && (k == 0 || k + 1 == m))
            || u <= dom_a + boundary_tol
            || u >= dom_b - boundary_tol
        {
            out.push((vec![0.0; dim], 0.0, 0.0));
            continue;
        }
        let ders = &all_ders[k * ders_stride..(k + 1) * ders_stride];
        let c0 = &ders[0..dim];
        let c1 = &ders[dim..2 * dim];
        let c1_sq: f64 = c1.iter().map(|&v| v * v).sum();
        if c1_sq <= 1e-24 {
            out.push((vec![0.0; dim], 0.0, 0.0));
            continue;
        }
        let speed = c1_sq.sqrt();
        let inv_speed = 1.0 / speed;
        let t_unit: Vec<f64> = c1.iter().map(|&v| v * inv_speed).collect();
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
                c2_dot_t += c2[d] * t_unit[d];
            }
            let dist = dist_sq.sqrt();
            let mut a_perp_sq = 0.0_f64;
            for d in 0..dim {
                let av = c2[d] - c2_dot_t * t_unit[d];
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
        out.push((t_unit, speed, proj_factor));
    }
    Ok(out)
}

fn update_params_projected(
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

fn projected_grad_norm(grad: &[f64], eta: &[f64], free_eta: &[usize], eta_bound: f64) -> f64 {
    let mut sum_sq = 0.0_f64;
    for (ec, &idx) in free_eta.iter().enumerate() {
        let g = grad[ec];
        let at_lo = eta[idx] <= -eta_bound + 1e-12 && g > 0.0;
        let at_hi = eta[idx] >= eta_bound - 1e-12 && g < 0.0;
        if !at_lo && !at_hi {
            sum_sq += g * g;
        }
    }
    sum_sq.sqrt()
}

fn projected_grad_norm_full(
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

#[allow(clippy::too_many_arguments)]
fn optimize_varpro(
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

    let mut eta: Vec<f64> = init_weights
        .iter()
        .map(|&w| w.ln().clamp(-eta_bound, eta_bound))
        .collect();
    eta[0] = 0.0;
    if fix_last_weight && num_ctrlpts > 1 {
        eta[num_ctrlpts - 1] = 0.0;
    }

    let weights_from_eta = |e: &[f64]| -> Vec<f64> { e.iter().map(|&v| v.exp()).collect() };
    let mut weights = weights_from_eta(&eta);
    let mut cache = BasisRowCache::build(params, knots, degree, num_ctrlpts)?;
    let (mut cur_q, mut chol, mut w_vals) = solve_q_given_weights(
        &cache,
        points,
        dim,
        degree,
        num_ctrlpts,
        &weights,
        fairness,
        pin_direct,
    )?;
    let mut ctrlpts = q_to_ctrlpts(&cur_q, &weights, dim);

    if opts.reparam != ReparamMode::None {
        let init_crv = NurbsCurve::new(
            degree,
            dim,
            ctrlpts.clone(),
            knots.to_vec(),
            Some(weights.clone()),
        )?;
        update_params_projected(&init_crv, points, params, pin_direct)?;
        cache = BasisRowCache::build(params, knots, degree, num_ctrlpts)?;
        let (q_p, ch_p, w_p) = solve_q_given_weights(
            &cache,
            points,
            dim,
            degree,
            num_ctrlpts,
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

    let mut rk_buf = vec![0.0_f64; dim];
    let mut pr_buf = vec![0.0_f64; dim];
    let mut mj_buf = vec![0.0_f64; dim];
    let mut pj_buf = vec![0.0_f64; dim * n_eta.max(1)];

    for iter in 0..opts.max_iter {
        iterations = iter + 1;
        let cur_curve = NurbsCurve::new(
            degree,
            dim,
            ctrlpts.clone(),
            knots.to_vec(),
            Some(weights.clone()),
        )?;

        if n_eta == 0 {
            let prev_cost = cur_cost;
            update_params_projected(&cur_curve, points, params, pin_direct)?;
            cache = BasisRowCache::build(params, knots, degree, num_ctrlpts)?;
            let (q_new, chol_new, w_new) = solve_q_given_weights(
                &cache,
                points,
                dim,
                degree,
                num_ctrlpts,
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

        let metric =
            compute_point_metric_vectors(&cur_curve, params, points, opts.reparam, pin_direct)?;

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

        let use_metric = matches!(opts.reparam, ReparamMode::SchurOdr | ReparamMode::TdmSdm);
        let mut z_saved: Option<Vec<f64>> = None;
        let n_free_q = if pin_direct {
            num_ctrlpts.saturating_sub(2)
        } else {
            num_ctrlpts
        };
        if n_free_q > 0 {
            if use_metric {
                let stab_damp = (mu * 1e-2).clamp(1e-10, 1e-4);
                if let Ok((_, m_chol, _)) = solve_q_metric_given_weights(
                    &cache,
                    points,
                    dim,
                    degree,
                    num_ctrlpts,
                    &weights,
                    &metric,
                    fairness,
                    pin_direct,
                    Some((&cur_q, stab_damp)),
                ) {
                    let n_vars = n_free_q * dim;
                    let mut phi_m_j = vec![0.0_f64; n_vars * n_eta];
                    for k in 0..m {
                        let (col_start, basis) = cache.row(k);
                        let inv_w = 1.0 / w_vals[k];
                        let active_m = metric[k].1 > 0.0;
                        let (t_unit, pf) = if active_m {
                            (metric[k].0.as_slice(), metric[k].2)
                        } else {
                            (&[][..], 0.0)
                        };
                        for ec in 0..n_eta {
                            for d in 0..dim {
                                mj_buf[d] = j_eta_raw[(k * dim + d) * n_eta + ec];
                            }
                            if active_m {
                                let jt: f64 =
                                    mj_buf.iter().zip(t_unit.iter()).map(|(&a, &b)| a * b).sum();
                                for d in 0..dim {
                                    mj_buf[d] -= pf * jt * t_unit[d];
                                }
                            }
                            for (j, &nb) in basis.iter().enumerate() {
                                let i = col_start + j;
                                if pin_direct && (i == 0 || i == num_ctrlpts - 1) {
                                    continue;
                                }
                                let q_row = if pin_direct { i - 1 } else { i };
                                let phi_i = nb * inv_w;
                                for d in 0..dim {
                                    phi_m_j[(q_row * dim + d) * n_eta + ec] += phi_i * mj_buf[d];
                                }
                            }
                        }
                    }
                    if let Some((e_mat, lam)) = fairness {
                        if lam > 0.0 {
                            for (ec, &l_idx) in free_eta.iter().enumerate() {
                                if pin_direct && (l_idx == 0 || l_idx == num_ctrlpts - 1) {
                                    continue;
                                }
                                let i_start = l_idx.saturating_sub(degree);
                                let i_end = (l_idx + degree + 1).min(num_ctrlpts);
                                for (i, &wi) in weights.iter().enumerate().take(i_end).skip(i_start)
                                {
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
                                        phi_m_j[(q_row * dim + d) * n_eta + ec] -=
                                            coeff * ctrlpts[l_idx * dim + d];
                                    }
                                }
                            }
                        }
                    }
                    if let Ok(z_flat) = m_chol.solve_multi(&phi_m_j, n_eta) {
                        let rhs_cols = dim * n_eta;
                        let mut z_mat = vec![0.0_f64; n_free_q * rhs_cols];
                        for q_row in 0..n_free_q {
                            for d in 0..dim {
                                for ec in 0..n_eta {
                                    z_mat[q_row * rhs_cols + d * n_eta + ec] =
                                        z_flat[(q_row * dim + d) * n_eta + ec];
                                }
                            }
                        }
                        for k in 0..m {
                            let (col_start, basis) = cache.row(k);
                            let inv_w = 1.0 / w_vals[k];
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
                        z_saved = Some(z_mat);
                    }
                }
            } else {
                let rhs_cols = dim * n_eta;
                let mut phi_t_j = vec![0.0_f64; n_free_q * rhs_cols];
                for k in 0..m {
                    let (col_start, basis) = cache.row(k);
                    let inv_w = 1.0 / w_vals[k];
                    for (j, &nb) in basis.iter().enumerate() {
                        let i = col_start + j;
                        if pin_direct && (i == 0 || i == num_ctrlpts - 1) {
                            continue;
                        }
                        let q_row = if pin_direct { i - 1 } else { i };
                        let phi_i = nb * inv_w;
                        for d in 0..dim {
                            for ec in 0..n_eta {
                                phi_t_j[q_row * rhs_cols + d * n_eta + ec] +=
                                    phi_i * j_eta_raw[(k * dim + d) * n_eta + ec];
                            }
                        }
                    }
                }
                if let Some((e_mat, lam)) = fairness {
                    if lam > 0.0 {
                        for (ec, &l_idx) in free_eta.iter().enumerate() {
                            if pin_direct && (l_idx == 0 || l_idx == num_ctrlpts - 1) {
                                continue;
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
                                    phi_t_j[q_row * rhs_cols + d * n_eta + ec] -=
                                        coeff * ctrlpts[l_idx * dim + d];
                                }
                            }
                        }
                    }
                }
                if let Ok(z_mat) = chol.solve_multi(&phi_t_j, rhs_cols) {
                    for k in 0..m {
                        let (col_start, basis) = cache.row(k);
                        let inv_w = 1.0 / w_vals[k];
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
                    z_saved = Some(z_mat);
                }
            }
        }

        let mut h_mat = vec![0.0_f64; n_eta * n_eta];
        let mut grad = vec![0.0_f64; n_eta];

        for k in 0..m {
            for d in 0..dim {
                rk_buf[d] = evals[k * dim + d] - points[k * dim + d];
            }
            if !metric.is_empty() && metric[k].1 > 0.0 {
                let (ref t_unit, _speed, pf) = metric[k];
                let r_dot_t: f64 = rk_buf.iter().zip(t_unit.iter()).map(|(&a, &b)| a * b).sum();
                for d in 0..dim {
                    pr_buf[d] = rk_buf[d] - pf * r_dot_t * t_unit[d];
                }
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
                        ga += pj_buf[d * n_eta + a] * pr_buf[d];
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

        if let Some((e_mat, lam)) = fairness {
            if lam > 0.0 && n_free_q > 0 {
                let ep = e_mat.matvec(&ctrlpts, dim)?;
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

        if opts.weight_reg_lambda > 0.0 {
            let lw = opts.weight_reg_lambda;
            for i in 0..(num_ctrlpts - 1) {
                let diff = eta[i + 1] - eta[i];
                if let Some(c0) = eta_col_of[i] {
                    grad[c0] -= lw * diff;
                    h_mat[c0 * n_eta + c0] += lw;
                }
                if let Some(c1) = eta_col_of[i + 1] {
                    grad[c1] += lw * diff;
                    h_mat[c1 * n_eta + c1] += lw;
                }
                if let (Some(c0), Some(c1)) = (eta_col_of[i], eta_col_of[i + 1]) {
                    let (r, c) = if c0 >= c1 { (c0, c1) } else { (c1, c0) };
                    h_mat[r * n_eta + c] -= lw;
                }
            }
        }

        for a in 0..n_eta {
            for b in 0..a {
                h_mat[b * n_eta + a] = h_mat[a * n_eta + b];
            }
        }

        let pgrad_norm = projected_grad_norm(&grad, &eta, &free_eta, eta_bound);
        if pgrad_norm <= 1e-2 * opts.tol * (1.0 + cur_cost) {
            if opts.reparam != ReparamMode::None {
                let prev_params = params.to_vec();
                update_params_projected(&cur_curve, points, params, pin_direct)?;
                let max_du = params
                    .iter()
                    .zip(prev_params.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                if max_du <= opts.tol.sqrt() {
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
        let eta_norm = eta.iter().map(|&v| v * v).sum::<f64>().sqrt();

        for _lm_try in 0..18 {
            let mut h_damp = h_mat.clone();
            for a in 0..n_eta {
                h_damp[a * n_eta + a] += mu * diag_scales[a];
            }
            let delta = match solve_dense_llt(&h_damp, n_eta, &neg_grad, 1, LinalgPar::Seq) {
                Ok(d) => d,
                Err(_) => {
                    mu = (mu * 8.0).clamp(1e-7, 1e12);
                    continue;
                }
            };

            let mut cand_eta = eta.clone();
            for (ec, &idx) in free_eta.iter().enumerate() {
                cand_eta[idx] = (eta[idx] + delta[ec]).clamp(-eta_bound, eta_bound);
            }
            let cand_w = weights_from_eta(&cand_eta);

            let (cand_q, cand_chol, cand_wvals) = if use_metric {
                let damp_q = (mu * 1e-2).clamp(1e-6, 1e4);
                match solve_q_metric_given_weights(
                    &cache,
                    points,
                    dim,
                    degree,
                    num_ctrlpts,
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
            let mut cand_params = params.to_vec();
            let mut cand_cache_final = BasisRowCache::build(params, knots, degree, num_ctrlpts)?;
            let mut cand_q_final = cand_q;
            let mut cand_chol_final = cand_chol;
            let mut cand_wvals_final = cand_wvals;

            if opts.reparam != ReparamMode::None {
                let trial_crv = NurbsCurve::new(
                    degree,
                    dim,
                    cand_ctrl.clone(),
                    knots.to_vec(),
                    Some(cand_w.clone()),
                )?;
                update_params_projected(&trial_crv, points, &mut cand_params, pin_direct)?;
                cand_cache_final = BasisRowCache::build(&cand_params, knots, degree, num_ctrlpts)?;
                let (ev_proj, wv_proj) =
                    eval_curve_from_cache(&cand_cache_final, &cand_ctrl, &cand_w, dim);
                let cost_proj = eval_objective(
                    &ev_proj,
                    points,
                    &cand_ctrl,
                    &cand_eta,
                    dim,
                    fairness,
                    opts.weight_reg_lambda,
                );
                cand_wvals_final = wv_proj;
                if let Ok((q_ref, chol_ref, wv_ref)) = solve_q_given_weights(
                    &cand_cache_final,
                    points,
                    dim,
                    degree,
                    num_ctrlpts,
                    &cand_w,
                    fairness,
                    pin_direct,
                ) {
                    let ctrl_ref = q_to_ctrlpts(&q_ref, &cand_w, dim);
                    let (ev_ref, _) =
                        eval_curve_from_cache(&cand_cache_final, &ctrl_ref, &cand_w, dim);
                    let cost_ref = eval_objective(
                        &ev_ref,
                        points,
                        &ctrl_ref,
                        &cand_eta,
                        dim,
                        fairness,
                        opts.weight_reg_lambda,
                    );
                    if !use_metric || cost_ref <= cost_proj {
                        cand_q_final = q_ref;
                        cand_chol_final = chol_ref;
                        cand_wvals_final = wv_ref;
                        cand_ctrl = ctrl_ref;
                    }
                }
            }

            let (cand_ev, _) = eval_curve_from_cache(&cand_cache_final, &cand_ctrl, &cand_w, dim);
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
                let actual_red = cur_cost - cand_cost;
                let pred_red: f64 = 0.5
                    * (0..n_eta)
                        .map(|a| delta[a] * (mu * diag_scales[a] * delta[a] - grad[a]))
                        .sum::<f64>();
                let rel_improv = actual_red / cur_cost.max(1e-30);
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
                params.copy_from_slice(&cand_params);
                cache = cand_cache_final;
                chol = cand_chol_final;
                w_vals = cand_wvals_final;
                ctrlpts = cand_ctrl;
                evals = cand_ev;
                cur_cost = cand_cost;

                let gain = actual_red / pred_red.max(1e-30);
                mu = if gain > 0.75 {
                    (mu * 0.3).max(1e-10)
                } else if gain < 0.25 {
                    (mu * 2.0).min(1e12)
                } else {
                    mu
                };
                accepted = true;
                if total_step <= opts.tol * (1.0 + param_norm)
                    || cur_cost <= 0.5e-4 * opts.tol * opts.tol
                    || (rel_improv <= opts.tol
                        && (total_step <= opts.tol.sqrt() * (1.0 + param_norm)
                            || pred_red <= opts.tol * cur_cost.max(1e-30)))
                {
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
            if !accepted
                && (pgrad_norm <= opts.tol.sqrt() * (1.0 + cur_cost)
                    || cur_cost <= opts.tol * opts.tol)
            {
                converged = true;
            }
            break;
        }
    }

    Ok((ctrlpts, weights, iterations, converged))
}

#[allow(clippy::too_many_arguments)]
fn optimize_full_lm(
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
    let mut eta: Vec<f64> = init_weights
        .iter()
        .map(|&w| w.ln().clamp(-eta_bound, eta_bound))
        .collect();
    eta[0] = 0.0;
    if fix_last_weight && num_ctrlpts > 1 {
        eta[num_ctrlpts - 1] = 0.0;
    }

    let mut weights: Vec<f64> = eta.iter().map(|&e| e.exp()).collect();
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
            let init_crv = NurbsCurve::new(
                degree,
                dim,
                cp.clone(),
                knots.to_vec(),
                Some(weights.clone()),
            )?;
            update_params_projected(&init_crv, points, params, pin_direct)?;
            cache = BasisRowCache::build(params, knots, degree, num_ctrlpts)?;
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

        if opts.weight_reg_lambda > 0.0 {
            let lw = opts.weight_reg_lambda;
            for i in 0..(num_ctrlpts - 1) {
                let diff = eta[i + 1] - eta[i];
                if let Some(v0) = var_of_eta[i] {
                    grad[v0] -= lw * diff;
                    h.add_lower(v0, v0, lw)?;
                }
                if let Some(v1) = var_of_eta[i + 1] {
                    grad[v1] += lw * diff;
                    h.add_lower(v1, v1, lw)?;
                }
                if let (Some(v0), Some(v1)) = (var_of_eta[i], var_of_eta[i + 1]) {
                    if v1 >= v0 {
                        h.add_lower(v1, v0, -lw)?;
                    } else {
                        h.add_lower(v0, v1, -lw)?;
                    }
                }
            }
        }

        let pgrad_norm = projected_grad_norm_full(&grad, &eta, &var_of_eta, eta_bound);
        if pgrad_norm <= 1e-2 * opts.tol * (1.0 + cur_cost) {
            if opts.reparam != ReparamMode::None {
                let prev_params = params.to_vec();
                update_params_projected(&cur_curve, points, params, pin_direct)?;
                let max_du = params
                    .iter()
                    .zip(prev_params.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                if max_du <= opts.tol.sqrt() {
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

            let mut cand_params = params.to_vec();
            let cand_cache = if opts.reparam != ReparamMode::None {
                let trial_crv = NurbsCurve::new(
                    degree,
                    dim,
                    cand_ctrl.clone(),
                    knots.to_vec(),
                    Some(cand_w.clone()),
                )?;
                update_params_projected(&trial_crv, points, &mut cand_params, pin_direct)?;
                BasisRowCache::build(&cand_params, knots, degree, num_ctrlpts)?
            } else {
                BasisRowCache::build(params, knots, degree, num_ctrlpts)?
            };

            let (cand_ev, cand_wvals) =
                eval_curve_from_cache(&cand_cache, &cand_ctrl, &cand_w, dim);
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
                let actual_red = cur_cost - cand_cost;
                let pred_red: f64 = 0.5
                    * (0..n_vars)
                        .map(|r| delta[r] * (mu * diag_scales[r] * delta[r] - grad[r]))
                        .sum::<f64>();
                let rel_improv = actual_red / cur_cost.max(1e-30);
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
                params.copy_from_slice(&cand_params);
                cache = cand_cache;
                evals = cand_ev;
                w_vals = cand_wvals;
                cur_cost = cand_cost;

                let gain = actual_red / pred_red.max(1e-30);
                mu = if gain > 0.75 {
                    (mu * 0.3).max(1e-10)
                } else if gain < 0.25 {
                    (mu * 2.0).min(1e12)
                } else {
                    mu
                };
                accepted = true;
                if step_norm <= opts.tol * (1.0 + param_norm)
                    || cur_cost <= 0.5e-4 * opts.tol * opts.tol
                    || (rel_improv <= opts.tol
                        && (step_norm <= opts.tol.sqrt() * (1.0 + param_norm)
                            || pred_red <= opts.tol * cur_cost.max(1e-30)))
                {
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
            if !accepted
                && (pgrad_norm <= opts.tol.sqrt() * (1.0 + cur_cost)
                    || cur_cost <= opts.tol * opts.tol)
            {
                converged = true;
            }
            break;
        }
    }

    Ok((ctrlpts, weights, iterations, converged))
}

#[allow(clippy::too_many_arguments)]
pub fn fit_rational_curve(
    points: &[f64],
    dim: usize,
    degree: usize,
    num_ctrlpts: usize,
    options: Option<RationalFitOptions>,
    custom_params: Option<&[f64]>,
    custom_knots: Option<&[f64]>,
    init_weights: Option<&[f64]>,
) -> Result<FitResult, NurbsError> {
    let opts = options.unwrap_or_default();
    validate_rational_options(&opts)?;
    let norm = normalize_data(points, dim)?;
    let num_pts = norm.points.len() / dim;
    if degree == 0 || degree >= num_ctrlpts {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts,
        });
    }
    if num_pts < num_ctrlpts {
        return Err(NurbsError::InvalidParameters {
            reason: "number of data points must be at least num_ctrlpts",
        });
    }

    let mut params = match custom_params {
        Some(p) => {
            validate_params_for_fit(p, num_pts)?;
            p.to_vec()
        }
        None => parameterize_points(points, dim, opts.param_method)?,
    };

    let knots = match custom_knots {
        Some(kv) => {
            validate_knots_for_fit(kv, degree, num_ctrlpts)?;
            check_schoenberg_whitney(&params, kv, degree, num_ctrlpts)?;
            kv.to_vec()
        }
        None => approx_knots(degree, num_ctrlpts, &params)?,
    };

    let pin_direct = opts.pin_endpoints
        && is_clamped(&knots, degree)
        && (params[0] - knots[degree]).abs() <= 1e-12
        && (params[num_pts - 1] - knots[num_ctrlpts]).abs() <= 1e-12;

    let fix_last_weight = num_ctrlpts == degree + 1 && opts.reparam != ReparamMode::None;

    let fairness = if opts.smoothing_lambda > 0.0 {
        Some(fairness_matrix_banded(&knots, degree, num_ctrlpts)?)
    } else {
        None
    };

    let start_weights = match init_weights {
        Some(ws) => {
            if ws.len() != num_ctrlpts {
                return Err(NurbsError::InvalidWeightsLength {
                    expected: num_ctrlpts,
                    actual: ws.len(),
                });
            }
            for (idx, &w) in ws.iter().enumerate() {
                if !w.is_finite() || w <= 0.0 {
                    return Err(NurbsError::NonPositiveWeight {
                        index: idx,
                        weight: w,
                    });
                }
            }
            let s0 = ws[0];
            ws.iter().map(|&w| w / s0).collect()
        }
        None if opts.use_sk_init => {
            let cache = BasisRowCache::build(&params, &knots, degree, num_ctrlpts)?;
            sk_algebraic_init(
                &cache,
                &norm.points,
                dim,
                degree,
                num_ctrlpts,
                pin_direct,
                fix_last_weight,
                opts.max_weight_ratio,
                fairness.as_ref().map(|e| (e, opts.smoothing_lambda)),
            )?
        }
        None => vec![1.0_f64; num_ctrlpts],
    };

    let use_varpro = match opts.strategy {
        RationalFitStrategy::VarPro => true,
        RationalFitStrategy::FullLm => false,
        RationalFitStrategy::Auto => {
            if opts.reparam == ReparamMode::None {
                num_ctrlpts <= 20
            } else {
                num_ctrlpts <= 4
            }
        }
    };

    let (mut ctrlpts, weights, iterations, converged) = if use_varpro {
        optimize_varpro(
            &norm.points,
            dim,
            degree,
            num_ctrlpts,
            &knots,
            &mut params,
            &start_weights,
            &opts,
            pin_direct,
            fix_last_weight,
            fairness.as_ref().map(|e| (e, opts.smoothing_lambda)),
        )?
    } else {
        optimize_full_lm(
            &norm.points,
            dim,
            degree,
            num_ctrlpts,
            &knots,
            &mut params,
            &start_weights,
            None,
            &opts,
            pin_direct,
            fix_last_weight,
            fairness.as_ref().map(|e| (e, opts.smoothing_lambda)),
        )?
    };

    let curve_norm = NurbsCurve::new(
        degree,
        dim,
        ctrlpts.clone(),
        knots.clone(),
        Some(weights.clone()),
    )?;
    norm.unscale_ctrlpts(&mut ctrlpts);
    let curve = NurbsCurve::new(degree, dim, ctrlpts, knots, Some(weights))?;

    let (max_error, rms_error) = if opts.reparam != ReparamMode::None {
        let proj = project_points_batch(&curve_norm, &norm.points, Some(&params), None)?;
        let mx = proj.distances.iter().copied().fold(0.0_f64, f64::max) * norm.scale;
        let rms = (proj.distances.iter().map(|&d| d * d).sum::<f64>() / num_pts as f64).sqrt()
            * norm.scale;
        (mx, rms)
    } else {
        crate::fitting::compute_eval_errors(&curve, &params, points)?
    };

    Ok(FitResult {
        curve,
        max_error,
        rms_error,
        iterations,
        converged,
    })
}

struct TaubinConicSolution {
    coeffs_orig: [f64; 6],
    coeffs_norm: [f64; 6],
    cx: f64,
    cy: f64,
    scale: f64,
}

fn normalize_conic_vec(mut coeffs: [f64; 6]) -> Result<[f64; 6], NurbsError> {
    let nrm = coeffs.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if !nrm.is_finite() || nrm == 0.0 {
        return Err(NurbsError::DegenerateData {
            reason: "failed to recover non-zero implicit conic",
        });
    }
    let mut sign = 1.0_f64;
    for &v in &coeffs {
        if v.abs() > 1e-12 * nrm {
            if v < 0.0 {
                sign = -1.0;
            }
            break;
        }
    }
    for v in &mut coeffs {
        *v = (*v / nrm) * sign;
    }
    Ok(coeffs)
}

fn taubin_implicit_conic_2d(pts_2d: &[[f64; 2]]) -> Result<TaubinConicSolution, NurbsError> {
    let m = pts_2d.len();
    if m < 5 {
        return Err(NurbsError::InvalidParameters {
            reason: "algebraic conic fit requires at least 5 points",
        });
    }

    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    for p in pts_2d {
        cx += p[0];
        cy += p[1];
    }
    cx /= m as f64;
    cy /= m as f64;

    let mut rms_sq = 0.0_f64;
    for p in pts_2d {
        let dx = p[0] - cx;
        let dy = p[1] - cy;
        rms_sq += dx * dx + dy * dy;
    }
    let scale = (rms_sq / m as f64).sqrt();
    if !scale.is_finite() || scale == 0.0 {
        return Err(NurbsError::DegenerateData {
            reason: "points are collapsed to a single location",
        });
    }
    let inv_s = 1.0 / scale;

    let mut z5_mean = [0.0_f64; 5];
    let mut z5_rows = Vec::with_capacity(m);
    let mut n5 = [0.0_f64; 25];

    for p in pts_2d {
        let x = (p[0] - cx) * inv_s;
        let y = (p[1] - cy) * inv_s;
        let z = [x * x, x * y, y * y, x, y];
        for i in 0..5 {
            z5_mean[i] += z[i];
        }
        z5_rows.push(z);

        let gx = [2.0 * x, y, 0.0, 1.0, 0.0];
        let gy = [0.0, x, 2.0 * y, 0.0, 1.0];
        for i in 0..5 {
            for j in 0..5 {
                n5[i * 5 + j] += gx[i] * gx[j] + gy[i] * gy[j];
            }
        }
    }
    for v in &mut z5_mean {
        *v /= m as f64;
    }
    for v in &mut n5 {
        *v /= m as f64;
    }

    let mut m5 = [0.0_f64; 25];
    for z in &z5_rows {
        let dz = [
            z[0] - z5_mean[0],
            z[1] - z5_mean[1],
            z[2] - z5_mean[2],
            z[3] - z5_mean[3],
            z[4] - z5_mean[4],
        ];
        for i in 0..5 {
            for j in 0..5 {
                m5[i * 5 + j] += dz[i] * dz[j];
            }
        }
    }
    for v in &mut m5 {
        *v /= m as f64;
    }

    let (n_evals, n_evecs) = symmetric_eigen_dense(&n5, 5, LinalgPar::Seq)?;
    let max_ne = n_evals.iter().copied().fold(0.0_f64, f64::max);
    if max_ne <= 1e-15 || n_evals[0] <= 1e-13 * max_ne {
        return Err(NurbsError::DegenerateData {
            reason: "points are collinear or degenerate for conic fitting",
        });
    }

    let mut n_inv_sqrt = [0.0_f64; 25];
    for i in 0..5 {
        for j in 0..5 {
            let mut sum = 0.0_f64;
            for k in 0..5 {
                sum += n_evecs[i * 5 + k] * n_evecs[j * 5 + k] / n_evals[k].sqrt();
            }
            n_inv_sqrt[i * 5 + j] = sum;
        }
    }

    let mut tmp = [0.0_f64; 25];
    for i in 0..5 {
        for j in 0..5 {
            let mut sum = 0.0_f64;
            for k in 0..5 {
                sum += m5[i * 5 + k] * n_inv_sqrt[k * 5 + j];
            }
            tmp[i * 5 + j] = sum;
        }
    }
    let mut s_mat = [0.0_f64; 25];
    for i in 0..5 {
        for j in 0..5 {
            let mut sum = 0.0_f64;
            for k in 0..5 {
                sum += n_inv_sqrt[i * 5 + k] * tmp[k * 5 + j];
            }
            s_mat[i * 5 + j] = sum;
        }
    }

    let (_s_evals, s_evecs) = symmetric_eigen_dense(&s_mat, 5, LinalgPar::Seq)?;
    let mut c5 = [0.0_f64; 5];
    for i in 0..5 {
        let mut sum = 0.0_f64;
        for k in 0..5 {
            sum += n_inv_sqrt[i * 5 + k] * s_evecs[k * 5];
        }
        c5[i] = sum;
    }
    let f_norm: f64 = -(0..5).map(|i| c5[i] * z5_mean[i]).sum::<f64>();
    let coeffs_norm = normalize_conic_vec([c5[0], c5[1], c5[2], c5[3], c5[4], f_norm])?;

    let [an, bn, cn, dn, en, fn_val] = coeffs_norm;
    let inv_s2 = inv_s * inv_s;
    let a = an * inv_s2;
    let b = bn * inv_s2;
    let c = cn * inv_s2;
    let d = -2.0 * a * cx - b * cy + dn * inv_s;
    let e = -b * cx - 2.0 * c * cy + en * inv_s;
    let f = a * cx * cx + b * cx * cy + c * cy * cy - dn * inv_s * cx - en * inv_s * cy + fn_val;
    let coeffs_orig = normalize_conic_vec([a, b, c, d, e, f])?;

    Ok(TaubinConicSolution {
        coeffs_orig,
        coeffs_norm,
        cx,
        cy,
        scale,
    })
}

fn project_point_to_implicit_conic(coeffs: [f64; 6], mut pt: [f64; 2]) -> [f64; 2] {
    let [a, b, c, d, e, _f] = coeffs;
    for _ in 0..10 {
        let val = eval_implicit_conic(coeffs, pt[0], pt[1]);
        let gx = 2.0 * a * pt[0] + b * pt[1] + d;
        let gy = b * pt[0] + 2.0 * c * pt[1] + e;
        let g2 = gx * gx + gy * gy;
        if g2 <= 1e-28 || val.abs() <= 1e-14 * g2.sqrt() {
            break;
        }
        let step = val / g2;
        pt[0] -= step * gx;
        pt[1] -= step * gy;
    }
    pt
}

pub fn fit_conic_arc(
    points: &[f64],
    dim: usize,
    refine: bool,
) -> Result<ConicFitResult, NurbsError> {
    if dim != 2 && dim != 3 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if points.len() % dim != 0 {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: points.len(),
        });
    }
    let num_pts = points.len() / dim;
    if num_pts < 5 {
        return Err(NurbsError::InvalidParameters {
            reason: "fit_conic_arc requires at least 5 points",
        });
    }
    for (idx, &v) in points.iter().enumerate() {
        if !v.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "conic_fit_points",
                index: idx,
                value: v,
            });
        }
    }

    let (origin, ux, uy, pts_2d) = if dim == 2 {
        let mut p2 = Vec::with_capacity(num_pts);
        for k in 0..num_pts {
            p2.push([points[2 * k], points[2 * k + 1]]);
        }
        (vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0], p2)
    } else {
        let mut mean = [0.0_f64; 3];
        for k in 0..num_pts {
            for d in 0..3 {
                mean[d] += points[3 * k + d];
            }
        }
        for v in &mut mean {
            *v /= num_pts as f64;
        }
        let mut cov = [0.0_f64; 9];
        for k in 0..num_pts {
            let dx = [
                points[3 * k] - mean[0],
                points[3 * k + 1] - mean[1],
                points[3 * k + 2] - mean[2],
            ];
            for i in 0..3 {
                for j in 0..3 {
                    cov[i * 3 + j] += dx[i] * dx[j];
                }
            }
        }
        let (_evals, evecs) = symmetric_eigen_dense(&cov, 3, LinalgPar::Seq)?;
        let ax = vec![evecs[2], evecs[5], evecs[8]];
        let ay = vec![evecs[1], evecs[4], evecs[7]];
        let mut p2 = Vec::with_capacity(num_pts);
        for k in 0..num_pts {
            let dx = [
                points[3 * k] - mean[0],
                points[3 * k + 1] - mean[1],
                points[3 * k + 2] - mean[2],
            ];
            let x = dx[0] * ax[0] + dx[1] * ax[1] + dx[2] * ax[2];
            let y = dx[0] * ay[0] + dx[1] * ay[1] + dx[2] * ay[2];
            p2.push([x, y]);
        }
        (mean.to_vec(), ax, ay, p2)
    };

    let taubin = taubin_implicit_conic_2d(&pts_2d)?;
    let coeffs_n = taubin.coeffs_norm;
    let conic_type = classify_implicit_conic(coeffs_n)?;

    let inv_s = 1.0 / taubin.scale;
    let to_norm =
        |p: [f64; 2]| -> [f64; 2] { [(p[0] - taubin.cx) * inv_s, (p[1] - taubin.cy) * inv_s] };
    let p0_proj = project_point_to_implicit_conic(coeffs_n, to_norm(pts_2d[0]));
    let p2_proj = project_point_to_implicit_conic(coeffs_n, to_norm(pts_2d[num_pts - 1]));
    let pmid_proj = project_point_to_implicit_conic(coeffs_n, to_norm(pts_2d[num_pts / 2]));

    let end_gap = ((p0_proj[0] - p2_proj[0]).powi(2) + (p0_proj[1] - p2_proj[1]).powi(2)).sqrt();
    let mid_dist =
        ((p0_proj[0] - pmid_proj[0]).powi(2) + (p0_proj[1] - pmid_proj[1]).powi(2)).sqrt();
    let mut step_sum = 0.0_f64;
    for k in 1..num_pts {
        let a = to_norm(pts_2d[k - 1]);
        let b = to_norm(pts_2d[k]);
        step_sum += ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
    }
    let avg_step = step_sum / (num_pts - 1) as f64;
    let is_closed = end_gap <= 1e-6 * mid_dist
        || (num_pts >= 8 && end_gap <= 2.0 * avg_step && end_gap < 0.25 * mid_dist);

    let curve_2d_norm = if is_closed {
        let p_q1 = project_point_to_implicit_conic(coeffs_n, to_norm(pts_2d[num_pts / 4]));
        let p_q3 = project_point_to_implicit_conic(coeffs_n, to_norm(pts_2d[(3 * num_pts) / 4]));
        let c1 = implicit_to_rational_conic(coeffs_n, p0_proj, pmid_proj, p_q1)?;
        let c2 = implicit_to_rational_conic(coeffs_n, pmid_proj, p0_proj, p_q3)?;
        let mut cp = Vec::new();
        let mut ws = Vec::new();
        let mut kv = vec![0.0, 0.0, 0.0];
        let w1 = c1.weights().unwrap();
        let w2 = c2.weights().unwrap();
        cp.extend_from_slice(c1.ctrlpts());
        ws.extend_from_slice(w1);
        cp.extend_from_slice(&c2.ctrlpts()[2..]);
        ws.extend_from_slice(&w2[1..]);
        let k1 = c1.knots();
        let k2 = c2.knots();
        for &u in &k1[3..k1.len() - 3] {
            kv.push(0.5 * u);
        }
        kv.push(0.5);
        kv.push(0.5);
        for &u in &k2[3..k2.len() - 3] {
            kv.push(0.5 + 0.5 * u);
        }
        kv.extend_from_slice(&[1.0, 1.0, 1.0]);
        NurbsCurve::new(2, 2, cp, kv, Some(ws))?
    } else {
        implicit_to_rational_conic(coeffs_n, p0_proj, p2_proj, pmid_proj)?
    };

    let n_cp = curve_2d_norm.num_ctrlpts();
    let cp_n = curve_2d_norm.ctrlpts();
    let mut curve = if dim == 2 {
        let mut cp2 = Vec::with_capacity(n_cp * 2);
        for i in 0..n_cp {
            cp2.push(taubin.cx + taubin.scale * cp_n[2 * i]);
            cp2.push(taubin.cy + taubin.scale * cp_n[2 * i + 1]);
        }
        NurbsCurve::new(
            2,
            2,
            cp2,
            curve_2d_norm.knots().to_vec(),
            curve_2d_norm.weights().map(|w| w.to_vec()),
        )?
    } else {
        let mut cp3 = Vec::with_capacity(n_cp * 3);
        for i in 0..n_cp {
            let x = taubin.cx + taubin.scale * cp_n[2 * i];
            let y = taubin.cy + taubin.scale * cp_n[2 * i + 1];
            for d in 0..3 {
                cp3.push(origin[d] + x * ux[d] + y * uy[d]);
            }
        }
        NurbsCurve::new(
            2,
            3,
            cp3,
            curve_2d_norm.knots().to_vec(),
            curve_2d_norm.weights().map(|w| w.to_vec()),
        )?
    };

    let proj_opts = ProjectionOptions {
        point_tol: 1e-12 * taubin.scale,
        cosine_tol: 1e-12,
        ..ProjectionOptions::default()
    };
    let proj = project_points_batch(&curve, points, None, Some(proj_opts))?;
    let mut max_error = proj.distances.iter().copied().fold(0.0_f64, f64::max);
    let mut rms_error =
        (proj.distances.iter().map(|&d| d * d).sum::<f64>() / num_pts as f64).sqrt();
    let mut converged = true;

    if refine && max_error > 1e-12 * taubin.scale && num_pts >= curve.num_ctrlpts() {
        let norm_data = normalize_data(points, dim)?;
        let inv_scale = 1.0 / norm_data.scale;
        let mut init_cp_norm = vec![0.0_f64; n_cp * dim];
        let orig_cp = curve.ctrlpts();
        for i in 0..n_cp {
            for d in 0..dim {
                init_cp_norm[i * dim + d] =
                    (orig_cp[i * dim + d] - norm_data.center[d]) * inv_scale;
            }
        }
        let init_w: Vec<f64> = match curve.weights() {
            Some(ws) => {
                let s0 = ws[0];
                ws.iter().map(|&w| w / s0).collect()
            }
            None => vec![1.0_f64; n_cp],
        };
        let ref_opts = RationalFitOptions {
            strategy: RationalFitStrategy::FullLm,
            reparam: ReparamMode::SchurOdr,
            pin_endpoints: false,
            max_iter: 25,
            tol: 1e-10,
            use_sk_init: false,
            ..RationalFitOptions::default()
        };
        let mut ref_params = proj.params.clone();
        let fix_last = n_cp == 3;
        let (mut ref_cp, ref_w, _, ref_conv) = optimize_full_lm(
            &norm_data.points,
            dim,
            2,
            n_cp,
            curve.knots(),
            &mut ref_params,
            &init_w,
            Some(&init_cp_norm),
            &ref_opts,
            false,
            fix_last,
            None,
        )?;
        norm_data.unscale_ctrlpts(&mut ref_cp);
        let cand_curve = NurbsCurve::new(2, dim, ref_cp, curve.knots().to_vec(), Some(ref_w))?;
        let cand_proj =
            project_points_batch(&cand_curve, points, Some(&ref_params), Some(proj_opts))?;
        let cand_max = cand_proj.distances.iter().copied().fold(0.0_f64, f64::max);
        let cand_rms =
            (cand_proj.distances.iter().map(|&d| d * d).sum::<f64>() / num_pts as f64).sqrt();
        converged = ref_conv;
        if cand_rms <= rms_error {
            curve = cand_curve;
            max_error = cand_max;
            rms_error = cand_rms;
        }
    }

    Ok(ConicFitResult {
        curve,
        conic_type,
        implicit_coeffs: taubin.coeffs_orig,
        max_error,
        rms_error,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conics::make_nurbs_circle;
    use crate::linalg::svd_dense;
    use std::f64::consts::FRAC_PI_2;

    #[test]
    fn test_phase7_jacobian_fd_and_mobius_gauge_rank() {
        let circle = make_nurbs_circle(
            &[0.5, -0.2, 1.0],
            &[1.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0],
            2.0,
            0.0,
            FRAC_PI_2,
        )
        .unwrap();
        let params: Vec<f64> = (0..=10).map(|i| i as f64 / 10.0).collect();
        let (jp, je) = rational_curve_jacobians(&circle, &params, false).unwrap();

        let eps = 1e-7;
        let dim = 3usize;
        let m = params.len();
        let n_cp = circle.num_ctrlpts();
        let n_p = n_cp * dim;
        let n_e = n_cp - 1;

        for col in 0..n_p {
            let mut cp_plus = circle.ctrlpts().to_vec();
            let mut cp_minus = circle.ctrlpts().to_vec();
            cp_plus[col] += eps;
            cp_minus[col] -= eps;
            let c_p = NurbsCurve::new(
                2,
                dim,
                cp_plus,
                circle.knots().to_vec(),
                circle.weights().map(|w| w.to_vec()),
            )
            .unwrap();
            let c_m = NurbsCurve::new(
                2,
                dim,
                cp_minus,
                circle.knots().to_vec(),
                circle.weights().map(|w| w.to_vec()),
            )
            .unwrap();
            let ep = c_p.eval_batch(&params).unwrap();
            let em = c_m.eval_batch(&params).unwrap();
            for row in 0..(m * dim) {
                let fd = (ep[row] - em[row]) / (2.0 * eps);
                let an = jp[row * n_p + col];
                assert!((an - fd).abs() <= 1e-6 * (1.0 + fd.abs()));
            }
        }

        for ec in 0..n_e {
            let idx = ec + 1;
            let mut w_plus = circle.weights().unwrap().to_vec();
            let mut w_minus = circle.weights().unwrap().to_vec();
            w_plus[idx] *= eps.exp();
            w_minus[idx] *= (-eps).exp();
            let c_p = NurbsCurve::new(
                2,
                dim,
                circle.ctrlpts().to_vec(),
                circle.knots().to_vec(),
                Some(w_plus),
            )
            .unwrap();
            let c_m = NurbsCurve::new(
                2,
                dim,
                circle.ctrlpts().to_vec(),
                circle.knots().to_vec(),
                Some(w_minus),
            )
            .unwrap();
            let ep = c_p.eval_batch(&params).unwrap();
            let em = c_m.eval_batch(&params).unwrap();
            for row in 0..(m * dim) {
                let fd = (ep[row] - em[row]) / (2.0 * eps);
                let an = je[row * n_e + ec];
                assert!((an - fd).abs() <= 1e-6 * (1.0 + fd.abs()));
            }
        }

        let mobius = circle.reparameterize_mobius(2.0, 0.0, 0.0, 1.0).unwrap();
        let pts_orig = circle.eval_batch(&params).unwrap();
        let proj_m = project_points_batch(&mobius, &pts_orig, None, None).unwrap();
        for &d in &proj_m.distances {
            assert!(d < 1e-12);
        }

        let (_, je_open) = rational_curve_jacobians(&circle, &params, false).unwrap();
        let (_, je_fixed) = rational_curve_jacobians(&circle, &params, true).unwrap();
        let mut proj_open = vec![0.0_f64; m * dim * n_e];
        let mut proj_fixed = vec![0.0_f64; m * dim * (n_e - 1)];
        for (k, &u) in params.iter().enumerate() {
            let t = circle.tangent(u).unwrap();
            for c in 0..n_e {
                let dot_t: f64 = (0..dim)
                    .map(|d| je_open[(k * dim + d) * n_e + c] * t[d])
                    .sum();
                for d in 0..dim {
                    proj_open[(k * dim + d) * n_e + c] =
                        je_open[(k * dim + d) * n_e + c] - dot_t * t[d];
                }
            }
            for c in 0..(n_e - 1) {
                let dot_t: f64 = (0..dim)
                    .map(|d| je_fixed[(k * dim + d) * (n_e - 1) + c] * t[d])
                    .sum();
                for d in 0..dim {
                    proj_fixed[(k * dim + d) * (n_e - 1) + c] =
                        je_fixed[(k * dim + d) * (n_e - 1) + c] - dot_t * t[d];
                }
            }
        }
        let svd_open = svd_dense(&proj_open, m * dim, n_e, LinalgPar::Seq).unwrap();
        let svd_fixed = svd_dense(&proj_fixed, m * dim, n_e - 1, LinalgPar::Seq).unwrap();
        assert!(svd_open.s[1] < 1e-12 * svd_open.s[0]);
        assert!(svd_fixed.s[0] > 1e-6);
    }

    #[test]
    fn test_phase7_exact_circle_recovery_and_conic_fit() {
        let arc =
            make_nurbs_circle(&[0.0, 0.0], &[1.0, 0.0], &[0.0, 1.0], 2.0, 0.0, FRAC_PI_2).unwrap();
        let params: Vec<f64> = (0..=24).map(|i| i as f64 / 24.0).collect();
        let pts = arc.eval_batch(&params).unwrap();

        let fit_fixed = fit_rational_fixed_weights(
            &pts,
            2,
            2,
            arc.weights().unwrap(),
            true,
            0.0,
            ParamMethod::ChordLength,
            Some(&params),
            Some(arc.knots()),
        )
        .unwrap();
        assert!(fit_fixed.max_error < 1e-12);

        let fit_vp = fit_rational_curve(&pts, 2, 2, 3, None, None, None, None).unwrap();
        assert!(fit_vp.converged);
        assert!(
            fit_vp.max_error < 1e-9,
            "varpro max_err={}",
            fit_vp.max_error
        );

        let opts_lm = RationalFitOptions {
            strategy: RationalFitStrategy::FullLm,
            reparam: ReparamMode::SchurOdr,
            ..RationalFitOptions::default()
        };
        let fit_lm = fit_rational_curve(&pts, 2, 2, 3, Some(opts_lm), None, None, None).unwrap();
        assert!(fit_lm.converged);
        assert!(
            fit_lm.max_error < 1e-8,
            "fulllm max_err={}",
            fit_lm.max_error
        );

        let conic = fit_conic_arc(&pts, 2, true).unwrap();
        assert_eq!(conic.conic_type, ConicType::Circle);
        assert!(conic.max_error < 1e-12);
    }

    #[test]
    fn test_phase7_tdm_sdm_convex_and_concave_weights() {
        let circle =
            make_nurbs_circle(&[0.0, 0.0], &[1.0, 0.0], &[0.0, 1.0], 2.0, 0.0, FRAC_PI_2).unwrap();
        let u = [0.5];
        let pt_on = circle.eval(0.5).unwrap();
        let pt_convex = [1.5 * pt_on[0], 1.5 * pt_on[1]];
        let pt_concave = [0.5 * pt_on[0], 0.5 * pt_on[1]];

        let m_convex =
            compute_point_metric_vectors(&circle, &u, &pt_convex, ReparamMode::TdmSdm, false)
                .unwrap();
        let m_concave =
            compute_point_metric_vectors(&circle, &u, &pt_concave, ReparamMode::TdmSdm, false)
                .unwrap();

        let expected_convex_pf = 2.0 / (1.0 + 2.0);
        assert!(
            (m_convex[0].2 - expected_convex_pf).abs() < 1e-10,
            "convex proj_factor={} expected={}",
            m_convex[0].2,
            expected_convex_pf
        );
        assert!(
            (m_concave[0].2 - 1.0).abs() < 1e-12,
            "concave proj_factor={} expected=1.0",
            m_concave[0].2
        );
    }

    #[test]
    fn test_phase7_eigen_ascending_order() {
        let mat = [5.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, -3.0];
        let (evals, evecs) = symmetric_eigen_dense(&mat, 3, LinalgPar::Seq).unwrap();
        assert!(evals[0] <= evals[1] && evals[1] <= evals[2]);
        assert!((evals[0] + 3.0).abs() < 1e-12);
        for col in 0..3 {
            let v = [evecs[col], evecs[3 + col], evecs[6 + col]];
            for row in 0..3 {
                let av = mat[row * 3] * v[0] + mat[row * 3 + 1] * v[1] + mat[row * 3 + 2] * v[2];
                assert!((av - evals[col] * v[row]).abs() < 1e-12);
            }
        }
    }
}
