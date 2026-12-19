mod conic_fit;
mod fulllm;
mod lm_common;
mod sk_init;
mod varpro;

#[cfg(test)]
mod tests;

pub use conic_fit::fit_conic_arc;

use fulllm::optimize_full_lm;
use lm_common::free_weight_indices;
use sk_init::sk_algebraic_init;
use varpro::optimize_varpro;

use crate::basis::{basis_funs_cached, find_span_from_hint, span_recip_len};
use crate::conics::ConicType;
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::fitting::{normalize_data, FitResult};
use crate::knot::{approx_knots, is_clamped, validate_knot_vector};
use crate::linalg::{
    check_schoenberg_whitney, fairness_matrix_banded, solve_dense_qr_lstsq, BandedCholesky,
    LinalgPar, SymBandedMatrix,
};
use crate::param::{
    parameterize_points, validate_params_nondecreasing as validate_params_for_fit, ParamMethod,
};
use crate::query::project_points_batch;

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
    validate_knot_vector(knots, degree, num_ctrlpts, false, true)?;
    Ok(())
}

pub(super) struct BasisRowCache {
    pub(super) params: Vec<f64>,
    pub(super) spans: Vec<usize>,
    values: Vec<f64>,
    stride: usize,
}

impl BasisRowCache {
    pub(super) fn build(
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
        let mut recip = vec![0.0_f64; span_recip_len(degree)];
        let mut cached_span = usize::MAX;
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
            basis_funs_cached(
                span,
                u,
                degree,
                knots,
                &mut values[k * stride..(k + 1) * stride],
                &mut left,
                &mut right,
                &mut recip,
                &mut cached_span,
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
    pub(super) fn row(&self, k: usize) -> (usize, &[f64]) {
        let span = self.spans[k];
        let col_start = span + 1 - self.stride;
        (
            col_start,
            &self.values[k * self.stride..(k + 1) * self.stride],
        )
    }
}

pub(super) fn eval_curve_from_cache(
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
pub(super) fn solve_q_given_weights(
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

pub(super) fn q_to_ctrlpts(q_pts: &[f64], weights: &[f64], dim: usize) -> Vec<f64> {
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

    let free_eta = free_weight_indices(num_ctrlpts, fix_last_weight);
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
                num_ctrlpts <= 32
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
