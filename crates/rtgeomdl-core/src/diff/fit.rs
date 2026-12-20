use super::{checked_product_2, checked_product_3, validate_finite_slice};
use crate::basis::{basis_funs_unchecked, find_span_from_hint};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::fitting::normalize_data;
use crate::knot::{approx_knots, average_knots, is_clamped, validate_knot_vector};
use crate::linalg::{
    check_schoenberg_whitney, collocation_banded, fairness_matrix_banded, fairness_sqrt_rows,
    normal_equations_banded, BandedCholesky, BandedLu, LinalgPar, SymBandedMatrix, ThinQrPlan,
};
use crate::param::{
    parameterize_grid, parameterize_points, validate_params_nondecreasing, ParamMethod,
};
use crate::surface::NurbsSurface;

#[derive(Debug, Clone)]
enum CurveLsqSolver {
    DirectInterpolate(BandedLu),
    UnpinnedCholesky(BandedCholesky),
    PinnedCholesky {
        chol: Option<BandedCholesky>,
        a_int_0: Vec<f64>,
        a_int_last: Vec<f64>,
    },
    UnpinnedQr {
        qr: ThinQrPlan,
        total_rows: usize,
    },
    PinnedQr {
        qr: Option<ThinQrPlan>,
        total_rows: usize,
        col0: Vec<f64>,
        col_last: Vec<f64>,
    },
}

/// Pre-factorized differentiable linear B-spline curve least-squares plan.
///
/// Stores a reusable banded LU, banded Cholesky, or thin-QR factorization for
/// fixed `(params, knots)` so forward [`CurveLsqDiffPlan::solve`] and reverse
/// [`CurveLsqDiffPlan::vjp`] calls propagate exact sensitivities `dP/dQ`
/// without re-factorizing.
///
/// ```rust
/// use rtgeomdl_core::{CurveLsqDiffPlan, NurbsError, ParamMethod};
///
/// fn main() -> Result<(), NurbsError> {
///     let mut pts = Vec::with_capacity(20);
///     for i in 0..10 {
///         let t = i as f64 / 9.0;
///         pts.push(t);
///         pts.push((3.0 * t).sin());
///     }
///     let (plan, curve) = CurveLsqDiffPlan::from_points(
///         &pts, 2, 3, 6, ParamMethod::ChordLength, None, true, 1e-3, None, None,
///     )?;
///     let cp = plan.solve(&pts, 2)?;
///     assert_eq!(cp.len(), curve.ctrlpts().len());
///     let grad_q = plan.vjp(&vec![1.0; cp.len()], 2)?;
///     assert_eq!(grad_q.len(), pts.len());
///     Ok(())
/// }
/// ```
#[derive(Debug, Clone)]
pub struct CurveLsqDiffPlan {
    degree: usize,
    num_ctrlpts: usize,
    num_points: usize,
    params: Vec<f64>,
    knots: Vec<f64>,
    point_weights: Option<Vec<f64>>,
    pin_endpoints: bool,
    smoothing_lambda: f64,
    solver: CurveLsqSolver,
}

/// Pre-factorized differentiable separable B-spline surface least-squares plan.
///
/// Combines independent U and V [`CurveLsqDiffPlan`] factorizations for fast
/// forward [`SurfaceLsqDiffPlan::solve`] and reverse [`SurfaceLsqDiffPlan::vjp`].
#[derive(Debug, Clone)]
pub struct SurfaceLsqDiffPlan {
    plan_u: CurveLsqDiffPlan,
    plan_v: CurveLsqDiffPlan,
}

#[inline]
fn safe_span_width(a: f64, b: f64) -> f64 {
    let w = b - a;
    if w.is_finite() {
        w
    } else {
        0.5 * b - 0.5 * a
    }
}

fn extract_interior_sym_banded(full: &SymBandedMatrix) -> Result<SymBandedMatrix, NurbsError> {
    let n_full = full.dim();
    let n_int = n_full - 2;
    let bw = full.bandwidth().min(n_int.saturating_sub(1));
    let mut sub = SymBandedMatrix::new(n_int, bw);
    for r in 0..n_int {
        let c_start = r.saturating_sub(bw);
        for c in c_start..=r {
            sub.add_lower(r, c, full.get(r + 1, c + 1))?;
        }
    }
    Ok(sub)
}

fn assemble_ntw_rhs(
    params: &[f64],
    point_weights: Option<&[f64]>,
    points: &[f64],
    n_rhs: usize,
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Vec<f64> {
    let n = num_ctrlpts - 1;
    let p1 = degree + 1;
    let mut rhs = vec![0.0_f64; num_ctrlpts * n_rhs];
    let mut basis = vec![0.0_f64; p1];
    let mut left = vec![0.0_f64; p1];
    let mut right = vec![0.0_f64; p1];
    let mut hint = degree;

    for (k, &u) in params.iter().enumerate() {
        let w = point_weights.map_or(1.0, |ws| ws[k]);
        if w == 0.0 {
            continue;
        }
        let span = find_span_from_hint(n, degree, u, knots, hint);
        hint = span;
        basis_funs_unchecked(span, u, degree, knots, &mut basis, &mut left, &mut right);
        let first = span - degree;
        let pt = &points[k * n_rhs..(k + 1) * n_rhs];
        for (a, &na) in basis.iter().enumerate() {
            let row = first + a;
            let wa = w * na;
            let dst = &mut rhs[row * n_rhs..(row + 1) * n_rhs];
            for (d_val, &p_val) in dst.iter_mut().zip(pt.iter()) {
                *d_val += wa * p_val;
            }
        }
    }
    rhs
}

fn multiply_wb_z(
    params: &[f64],
    point_weights: Option<&[f64]>,
    z: &[f64],
    n_rhs: usize,
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Vec<f64> {
    let m = params.len();
    let n = num_ctrlpts - 1;
    let p1 = degree + 1;
    let mut out = vec![0.0_f64; m * n_rhs];
    let mut basis = vec![0.0_f64; p1];
    let mut left = vec![0.0_f64; p1];
    let mut right = vec![0.0_f64; p1];
    let mut hint = degree;

    for (k, &u) in params.iter().enumerate() {
        let w = point_weights.map_or(1.0, |ws| ws[k]);
        if w == 0.0 {
            continue;
        }
        let span = find_span_from_hint(n, degree, u, knots, hint);
        hint = span;
        basis_funs_unchecked(span, u, degree, knots, &mut basis, &mut left, &mut right);
        let first = span - degree;
        let dst = &mut out[k * n_rhs..(k + 1) * n_rhs];
        for (a, &na) in basis.iter().enumerate() {
            let row = first + a;
            let wa = w * na;
            let z_row = &z[row * n_rhs..(row + 1) * n_rhs];
            for (d_val, &z_val) in dst.iter_mut().zip(z_row.iter()) {
                *d_val += wa * z_val;
            }
        }
    }
    out
}

fn build_stacked_qr_solver(
    params: &[f64],
    point_weights: Option<&[f64]>,
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
    pin_endpoints: bool,
    smoothing_lambda: f64,
) -> Result<CurveLsqSolver, NurbsError> {
    let m = params.len();
    let n = num_ctrlpts - 1;
    let p1 = degree + 1;
    let (f_rows_data, f_nrows) = if smoothing_lambda > 0.0 {
        fairness_sqrt_rows(knots, degree, num_ctrlpts)?
    } else {
        (Vec::new(), 0)
    };
    let sqrt_lam = smoothing_lambda.sqrt();
    let total_rows = m + f_nrows;

    if pin_endpoints {
        if num_ctrlpts == 2 {
            return Ok(CurveLsqSolver::PinnedQr {
                qr: None,
                total_rows,
                col0: Vec::new(),
                col_last: Vec::new(),
            });
        }
        let n_int = num_ctrlpts - 2;
        let last_cp = num_ctrlpts - 1;
        let mut a_int = vec![0.0_f64; total_rows * n_int];
        let mut col0 = vec![0.0_f64; total_rows];
        let mut col_last = vec![0.0_f64; total_rows];
        let mut basis = vec![0.0_f64; p1];
        let mut left = vec![0.0_f64; p1];
        let mut right = vec![0.0_f64; p1];
        let mut hint = degree;

        for (k, &u) in params.iter().enumerate() {
            let sw = point_weights.map_or(1.0, |ws| ws[k].sqrt());
            if sw == 0.0 {
                continue;
            }
            let span = find_span_from_hint(n, degree, u, knots, hint);
            hint = span;
            basis_funs_unchecked(span, u, degree, knots, &mut basis, &mut left, &mut right);
            let first = span - degree;
            for (a, &na) in basis.iter().enumerate() {
                let col = first + a;
                let v = sw * na;
                if col == 0 {
                    col0[k] = v;
                } else if col == last_cp {
                    col_last[k] = v;
                } else {
                    a_int[k * n_int + (col - 1)] = v;
                }
            }
        }
        for r in 0..f_nrows {
            let f_row = &f_rows_data[r * num_ctrlpts..(r + 1) * num_ctrlpts];
            col0[m + r] = sqrt_lam * f_row[0];
            col_last[m + r] = sqrt_lam * f_row[last_cp];
            let dst = &mut a_int[(m + r) * n_int..(m + r + 1) * n_int];
            for c in 0..n_int {
                dst[c] = sqrt_lam * f_row[c + 1];
            }
        }
        let qr = ThinQrPlan::factor(&a_int, total_rows, n_int, LinalgPar::Seq)?;
        Ok(CurveLsqSolver::PinnedQr {
            qr: Some(qr),
            total_rows,
            col0,
            col_last,
        })
    } else {
        let mut a_mat = vec![0.0_f64; total_rows * num_ctrlpts];
        let mut basis = vec![0.0_f64; p1];
        let mut left = vec![0.0_f64; p1];
        let mut right = vec![0.0_f64; p1];
        let mut hint = degree;
        for (k, &u) in params.iter().enumerate() {
            let sw = point_weights.map_or(1.0, |ws| ws[k].sqrt());
            if sw == 0.0 {
                continue;
            }
            let span = find_span_from_hint(n, degree, u, knots, hint);
            hint = span;
            basis_funs_unchecked(span, u, degree, knots, &mut basis, &mut left, &mut right);
            let first = span - degree;
            for (a, &na) in basis.iter().enumerate() {
                a_mat[k * num_ctrlpts + first + a] = sw * na;
            }
        }
        for r in 0..f_nrows {
            let f_row = &f_rows_data[r * num_ctrlpts..(r + 1) * num_ctrlpts];
            let dst = &mut a_mat[(m + r) * num_ctrlpts..(m + r + 1) * num_ctrlpts];
            for (d_slot, &fv) in dst.iter_mut().zip(f_row.iter()) {
                *d_slot = sqrt_lam * fv;
            }
        }
        let qr = ThinQrPlan::factor(&a_mat, total_rows, num_ctrlpts, LinalgPar::Seq)?;
        Ok(CurveLsqSolver::UnpinnedQr { qr, total_rows })
    }
}

fn transpose_uv(buf: &[f64], nu: usize, nv: usize, dim: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; nu * nv * dim];
    for i in 0..nu {
        for j in 0..nv {
            let src = (i * nv + j) * dim;
            let dst = (j * nu + i) * dim;
            out[dst..dst + dim].copy_from_slice(&buf[src..src + dim]);
        }
    }
    out
}

impl CurveLsqDiffPlan {
    /// Pre-factorize a differentiable linear B-spline curve LSQ system for fixed `(params, knots)`.
    pub fn new(
        params: &[f64],
        knots: &[f64],
        degree: usize,
        num_ctrlpts: usize,
        point_weights: Option<&[f64]>,
        pin_endpoints: bool,
        smoothing_lambda: f64,
    ) -> Result<Self, NurbsError> {
        if degree == 0 || degree >= num_ctrlpts {
            return Err(NurbsError::InvalidDegree {
                degree,
                num_ctrlpts,
            });
        }
        let m = params.len();
        if m < num_ctrlpts {
            return Err(NurbsError::InvalidParameters {
                reason: "number of data points must be at least num_ctrlpts",
            });
        }
        if !smoothing_lambda.is_finite() || smoothing_lambda < 0.0 {
            return Err(NurbsError::InvalidRange {
                reason: "smoothing_lambda must be finite and non-negative",
            });
        }
        validate_params_nondecreasing(params, m)?;
        validate_knot_vector(knots, degree, num_ctrlpts, false, true)?;

        let mut w_min_pos = f64::INFINITY;
        let mut w_max = 0.0_f64;
        if let Some(ws) = point_weights {
            if ws.len() != m {
                return Err(NurbsError::InvalidWeightsLength {
                    expected: m,
                    actual: ws.len(),
                });
            }
            for (index, &w) in ws.iter().enumerate() {
                if !w.is_finite() || w < 0.0 {
                    return Err(NurbsError::NonFiniteValue {
                        context: "point_weights",
                        index,
                        value: w,
                    });
                }
                if w > 0.0 {
                    w_min_pos = w_min_pos.min(w);
                    w_max = w_max.max(w);
                }
            }
        }

        let u_min = knots[degree];
        let u_max = knots[num_ctrlpts];
        for &u in params {
            if !(u >= u_min && u <= u_max) {
                return Err(NurbsError::ParameterOutOfDomain {
                    u,
                    start: u_min,
                    end: u_max,
                });
            }
        }

        if pin_endpoints {
            let dom_w = safe_span_width(u_min, u_max);
            let dom_tol =
                (1e-12 * dom_w).max(8.0 * f64::EPSILON * u_min.abs().max(u_max.abs()).max(dom_w));
            if !is_clamped(knots, degree)
                || (params[0] - u_min).abs() > dom_tol
                || (params[m - 1] - u_max).abs() > dom_tol
            {
                return Err(NurbsError::InvalidParameters {
                    reason: "pin_endpoints requires clamped knots with boundary params matching domain endpoints",
                });
            }
        }

        let all_pos_weights = point_weights.is_none_or(|ws| ws.iter().all(|&w| w > 0.0));
        let high_weight_ratio = w_max > 0.0 && w_min_pos < f64::INFINITY && (w_max / w_min_pos) >= 1e6;
        let prefer_qr = smoothing_lambda >= 1e8 || high_weight_ratio;

        let solver = if m == num_ctrlpts && smoothing_lambda == 0.0 && all_pos_weights {
            check_schoenberg_whitney(params, knots, degree, num_ctrlpts)?;
            let mat = collocation_banded(params, knots, degree, num_ctrlpts)?;
            CurveLsqSolver::DirectInterpolate(BandedLu::factor(&mat)?)
        } else if prefer_qr {
            build_stacked_qr_solver(
                params,
                point_weights,
                knots,
                degree,
                num_ctrlpts,
                pin_endpoints,
                smoothing_lambda,
            )?
        } else {
            let banded_attempt = (|| -> Result<CurveLsqSolver, NurbsError> {
                let mut sys =
                    normal_equations_banded(params, point_weights, knots, degree, num_ctrlpts)?;
                if smoothing_lambda > 0.0 {
                    let fairness = fairness_matrix_banded(knots, degree, num_ctrlpts)?;
                    sys.add_scaled_inplace(&fairness, smoothing_lambda)?;
                }
                if pin_endpoints {
                    if num_ctrlpts == 2 {
                        Ok(CurveLsqSolver::PinnedCholesky {
                            chol: None,
                            a_int_0: Vec::new(),
                            a_int_last: Vec::new(),
                        })
                    } else {
                        let n_int = num_ctrlpts - 2;
                        let last_cp = num_ctrlpts - 1;
                        let mut a_int_0 = Vec::with_capacity(n_int);
                        let mut a_int_last = Vec::with_capacity(n_int);
                        for r in 0..n_int {
                            let row_full = r + 1;
                            a_int_0.push(sys.get(row_full, 0));
                            a_int_last.push(sys.get(row_full, last_cp));
                        }
                        let sub_sys = extract_interior_sym_banded(&sys)?;
                        let chol = BandedCholesky::factor(&sub_sys)?;
                        Ok(CurveLsqSolver::PinnedCholesky {
                            chol: Some(chol),
                            a_int_0,
                            a_int_last,
                        })
                    }
                } else {
                    Ok(CurveLsqSolver::UnpinnedCholesky(BandedCholesky::factor(
                        &sys,
                    )?))
                }
            })();

            match banded_attempt {
                Ok(s) => s,
                Err(_) => build_stacked_qr_solver(
                    params,
                    point_weights,
                    knots,
                    degree,
                    num_ctrlpts,
                    pin_endpoints,
                    smoothing_lambda,
                )?,
            }
        };

        Ok(Self {
            degree,
            num_ctrlpts,
            num_points: m,
            params: params.to_vec(),
            knots: knots.to_vec(),
            point_weights: point_weights.map(|w| w.to_vec()),
            pin_endpoints,
            smoothing_lambda,
            solver,
        })
    }

    /// Parameterize `points`, build a reusable [`CurveLsqDiffPlan`], and return `(plan, fitted_curve)`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_points(
        points: &[f64],
        dim: usize,
        degree: usize,
        num_ctrlpts: usize,
        param_method: ParamMethod,
        point_weights: Option<&[f64]>,
        pin_endpoints: bool,
        smoothing_lambda: f64,
        custom_params: Option<&[f64]>,
        custom_knots: Option<&[f64]>,
    ) -> Result<(Self, NurbsCurve), NurbsError> {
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

        let params = match custom_params {
            Some(p) => {
                validate_params_nondecreasing(p, num_pts)?;
                p.to_vec()
            }
            None => parameterize_points(&norm.points, dim, param_method)?,
        };
        let knots = match custom_knots {
            Some(kv) => kv.to_vec(),
            None if num_pts == num_ctrlpts => average_knots(degree, &params)?,
            None => approx_knots(degree, num_ctrlpts, &params)?,
        };

        let plan = Self::new(
            &params,
            &knots,
            degree,
            num_ctrlpts,
            point_weights,
            pin_endpoints,
            smoothing_lambda,
        )?;
        let mut ctrlpts = plan.solve_raw(&norm.points, dim)?;
        norm.unscale_ctrlpts(&mut ctrlpts);
        validate_finite_slice(&ctrlpts, "solved_ctrlpts")?;
        let curve = NurbsCurve::new(degree, dim, ctrlpts, knots, None)?;
        Ok((plan, curve))
    }

    #[inline]
    pub fn degree(&self) -> usize {
        self.degree
    }

    #[inline]
    pub fn num_ctrlpts(&self) -> usize {
        self.num_ctrlpts
    }

    #[inline]
    pub fn num_points(&self) -> usize {
        self.num_points
    }

    #[inline]
    pub fn params(&self) -> &[f64] {
        &self.params
    }

    #[inline]
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    #[inline]
    pub fn pin_endpoints(&self) -> bool {
        self.pin_endpoints
    }

    #[inline]
    pub fn smoothing_lambda(&self) -> f64 {
        self.smoothing_lambda
    }

    pub(crate) fn solve_raw(&self, points: &[f64], n_rhs: usize) -> Result<Vec<f64>, NurbsError> {
        if n_rhs == 0 {
            return Err(NurbsError::InvalidDimension { dim: 0 });
        }
        let expected =
            checked_product_2(self.num_points, n_rhs, "LSQ solve buffer size overflows usize")?;
        if points.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: points.len(),
            });
        }
        validate_finite_slice(points, "points")?;

        match &self.solver {
            CurveLsqSolver::DirectInterpolate(lu) => lu.solve_multi(points, n_rhs),
            CurveLsqSolver::UnpinnedCholesky(chol) => {
                let rhs = assemble_ntw_rhs(
                    &self.params,
                    self.point_weights.as_deref(),
                    points,
                    n_rhs,
                    &self.knots,
                    self.degree,
                    self.num_ctrlpts,
                );
                chol.solve_multi(&rhs, n_rhs)
            }
            CurveLsqSolver::PinnedCholesky {
                chol,
                a_int_0,
                a_int_last,
            } => {
                let mut ctrlpts = vec![0.0_f64; self.num_ctrlpts * n_rhs];
                let last_pt = self.num_points - 1;
                let last_cp = self.num_ctrlpts - 1;
                ctrlpts[0..n_rhs].copy_from_slice(&points[0..n_rhs]);
                ctrlpts[last_cp * n_rhs..self.num_ctrlpts * n_rhs]
                    .copy_from_slice(&points[last_pt * n_rhs..(last_pt + 1) * n_rhs]);

                if let Some(ch) = chol {
                    let n_int = self.num_ctrlpts - 2;
                    let rhs_full = assemble_ntw_rhs(
                        &self.params,
                        self.point_weights.as_deref(),
                        points,
                        n_rhs,
                        &self.knots,
                        self.degree,
                        self.num_ctrlpts,
                    );
                    let mut rhs_int = vec![0.0_f64; n_int * n_rhs];
                    let p0 = &ctrlpts[0..n_rhs];
                    let pn = &ctrlpts[last_cp * n_rhs..self.num_ctrlpts * n_rhs];
                    for r in 0..n_int {
                        let row_full = r + 1;
                        let a0 = a_int_0[r];
                        let an = a_int_last[r];
                        let src = &rhs_full[row_full * n_rhs..(row_full + 1) * n_rhs];
                        let dst = &mut rhs_int[r * n_rhs..(r + 1) * n_rhs];
                        for c in 0..n_rhs {
                            dst[c] = src[c] - a0 * p0[c] - an * pn[c];
                        }
                    }
                    let sol = ch.solve_multi(&rhs_int, n_rhs)?;
                    ctrlpts[n_rhs..last_cp * n_rhs].copy_from_slice(&sol);
                }
                Ok(ctrlpts)
            }
            CurveLsqSolver::UnpinnedQr { qr, total_rows } => {
                let mut b_mat = vec![0.0_f64; total_rows * n_rhs];
                for k in 0..self.num_points {
                    let sw = self.point_weights.as_deref().map_or(1.0, |ws| ws[k].sqrt());
                    let src = &points[k * n_rhs..(k + 1) * n_rhs];
                    let dst = &mut b_mat[k * n_rhs..(k + 1) * n_rhs];
                    for (d_val, &p_val) in dst.iter_mut().zip(src.iter()) {
                        *d_val = sw * p_val;
                    }
                }
                qr.solve_lstsq(&b_mat, n_rhs)
            }
            CurveLsqSolver::PinnedQr {
                qr,
                total_rows,
                col0,
                col_last,
            } => {
                let mut ctrlpts = vec![0.0_f64; self.num_ctrlpts * n_rhs];
                let last_pt = self.num_points - 1;
                let last_cp = self.num_ctrlpts - 1;
                ctrlpts[0..n_rhs].copy_from_slice(&points[0..n_rhs]);
                ctrlpts[last_cp * n_rhs..self.num_ctrlpts * n_rhs]
                    .copy_from_slice(&points[last_pt * n_rhs..(last_pt + 1) * n_rhs]);

                if let Some(qr_plan) = qr {
                    let p0 = &ctrlpts[0..n_rhs];
                    let pn = &ctrlpts[last_cp * n_rhs..self.num_ctrlpts * n_rhs];
                    let mut b_mat = vec![0.0_f64; total_rows * n_rhs];
                    for k in 0..self.num_points {
                        let sw = self.point_weights.as_deref().map_or(1.0, |ws| ws[k].sqrt());
                        let src = &points[k * n_rhs..(k + 1) * n_rhs];
                        let dst = &mut b_mat[k * n_rhs..(k + 1) * n_rhs];
                        for (d_val, &p_val) in dst.iter_mut().zip(src.iter()) {
                            *d_val = sw * p_val;
                        }
                    }
                    for r in 0..*total_rows {
                        let c0 = col0[r];
                        let cl = col_last[r];
                        if c0 != 0.0 || cl != 0.0 {
                            let dst = &mut b_mat[r * n_rhs..(r + 1) * n_rhs];
                            for c in 0..n_rhs {
                                dst[c] -= c0 * p0[c] + cl * pn[c];
                            }
                        }
                    }
                    let sol = qr_plan.solve_lstsq(&b_mat, n_rhs)?;
                    ctrlpts[n_rhs..last_cp * n_rhs].copy_from_slice(&sol);
                }
                Ok(ctrlpts)
            }
        }
    }

    /// Solve for flat row-major control points (`num_ctrlpts() * dim`) from `points`.
    pub fn solve(&self, points: &[f64], dim: usize) -> Result<Vec<f64>, NurbsError> {
        let norm = normalize_data(points, dim)?;
        let expected =
            checked_product_2(self.num_points, dim, "LSQ solve buffer size overflows usize")?;
        if points.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: points.len(),
            });
        }
        let mut ctrlpts = self.solve_raw(&norm.points, dim)?;
        norm.unscale_ctrlpts(&mut ctrlpts);
        validate_finite_slice(&ctrlpts, "solved_ctrlpts")?;
        Ok(ctrlpts)
    }

    /// Propagate upstream control-point cotangents `grad_ctrlpts` back to `grad_points`.
    pub fn vjp(&self, grad_ctrlpts: &[f64], n_rhs: usize) -> Result<Vec<f64>, NurbsError> {
        if n_rhs == 0 {
            return Err(NurbsError::InvalidDimension { dim: 0 });
        }
        let expected =
            checked_product_2(self.num_ctrlpts, n_rhs, "LSQ VJP buffer size overflows usize")?;
        if grad_ctrlpts.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: grad_ctrlpts.len(),
            });
        }
        validate_finite_slice(grad_ctrlpts, "grad_ctrlpts")?;

        let out = match &self.solver {
            CurveLsqSolver::DirectInterpolate(lu) => lu.solve_transpose_multi(grad_ctrlpts, n_rhs)?,
            CurveLsqSolver::UnpinnedCholesky(chol) => {
                let z = chol.solve_multi(grad_ctrlpts, n_rhs)?;
                multiply_wb_z(
                    &self.params,
                    self.point_weights.as_deref(),
                    &z,
                    n_rhs,
                    &self.knots,
                    self.degree,
                    self.num_ctrlpts,
                )
            }
            CurveLsqSolver::PinnedCholesky {
                chol,
                a_int_0,
                a_int_last,
            } => {
                let last_pt = self.num_points - 1;
                let last_cp = self.num_ctrlpts - 1;
                let mut grad_q = if let Some(ch) = chol {
                    let n_int = self.num_ctrlpts - 2;
                    let z_int = ch.solve_multi(&grad_ctrlpts[n_rhs..last_cp * n_rhs], n_rhs)?;
                    let mut z_full = vec![0.0_f64; self.num_ctrlpts * n_rhs];
                    z_full[n_rhs..last_cp * n_rhs].copy_from_slice(&z_int);
                    let mut gq = multiply_wb_z(
                        &self.params,
                        self.point_weights.as_deref(),
                        &z_full,
                        n_rhs,
                        &self.knots,
                        self.degree,
                        self.num_ctrlpts,
                    );
                    for r in 0..n_int {
                        let a0 = a_int_0[r];
                        let an = a_int_last[r];
                        let zr = &z_int[r * n_rhs..(r + 1) * n_rhs];
                        for c in 0..n_rhs {
                            gq[c] -= a0 * zr[c];
                            gq[last_pt * n_rhs + c] -= an * zr[c];
                        }
                    }
                    gq
                } else {
                    vec![0.0_f64; self.num_points * n_rhs]
                };

                for c in 0..n_rhs {
                    grad_q[c] += grad_ctrlpts[c];
                    grad_q[last_pt * n_rhs + c] += grad_ctrlpts[last_cp * n_rhs + c];
                }
                grad_q
            }
            CurveLsqSolver::UnpinnedQr { qr, .. } => {
                let y = qr.apply_q_inv_rt(grad_ctrlpts, n_rhs)?;
                let mut gq = vec![0.0_f64; self.num_points * n_rhs];
                for k in 0..self.num_points {
                    let sw = self.point_weights.as_deref().map_or(1.0, |ws| ws[k].sqrt());
                    let src = &y[k * n_rhs..(k + 1) * n_rhs];
                    let dst = &mut gq[k * n_rhs..(k + 1) * n_rhs];
                    for (d_val, &y_val) in dst.iter_mut().zip(src.iter()) {
                        *d_val = sw * y_val;
                    }
                }
                gq
            }
            CurveLsqSolver::PinnedQr {
                qr,
                total_rows,
                col0,
                col_last,
            } => {
                let last_pt = self.num_points - 1;
                let last_cp = self.num_ctrlpts - 1;
                let mut grad_q = vec![0.0_f64; self.num_points * n_rhs];
                if let Some(qr_plan) = qr {
                    let y = qr_plan.apply_q_inv_rt(&grad_ctrlpts[n_rhs..last_cp * n_rhs], n_rhs)?;
                    for k in 0..self.num_points {
                        let sw = self.point_weights.as_deref().map_or(1.0, |ws| ws[k].sqrt());
                        let src = &y[k * n_rhs..(k + 1) * n_rhs];
                        let dst = &mut grad_q[k * n_rhs..(k + 1) * n_rhs];
                        for (d_val, &y_val) in dst.iter_mut().zip(src.iter()) {
                            *d_val = sw * y_val;
                        }
                    }
                    for r in 0..*total_rows {
                        let c0 = col0[r];
                        let cl = col_last[r];
                        if c0 != 0.0 || cl != 0.0 {
                            let y_row = &y[r * n_rhs..(r + 1) * n_rhs];
                            for c in 0..n_rhs {
                                grad_q[c] -= c0 * y_row[c];
                                grad_q[last_pt * n_rhs + c] -= cl * y_row[c];
                            }
                        }
                    }
                }
                for c in 0..n_rhs {
                    grad_q[c] += grad_ctrlpts[c];
                    grad_q[last_pt * n_rhs + c] += grad_ctrlpts[last_cp * n_rhs + c];
                }
                grad_q
            }
        };
        validate_finite_slice(&out, "grad_points")?;
        Ok(out)
    }
}

impl SurfaceLsqDiffPlan {
    /// Pre-factorize separable U and V differentiable B-spline surface LSQ plans.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        params_u: &[f64],
        params_v: &[f64],
        knots_u: &[f64],
        knots_v: &[f64],
        degree_u: usize,
        degree_v: usize,
        num_ctrlpts_u: usize,
        num_ctrlpts_v: usize,
        pin_endpoints: bool,
        smoothing_lambda: f64,
    ) -> Result<Self, NurbsError> {
        let plan_u = CurveLsqDiffPlan::new(
            params_u,
            knots_u,
            degree_u,
            num_ctrlpts_u,
            None,
            pin_endpoints,
            smoothing_lambda,
        )?;
        let plan_v = CurveLsqDiffPlan::new(
            params_v,
            knots_v,
            degree_v,
            num_ctrlpts_v,
            None,
            pin_endpoints,
            smoothing_lambda,
        )?;
        Ok(Self { plan_u, plan_v })
    }

    /// Parameterize `grid`, build a reusable [`SurfaceLsqDiffPlan`], and return `(plan, fitted_surface)`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_grid(
        grid: &[f64],
        nu_pts: usize,
        nv_pts: usize,
        dim: usize,
        degree_u: usize,
        degree_v: usize,
        num_ctrlpts_u: usize,
        num_ctrlpts_v: usize,
        param_method: ParamMethod,
        pin_endpoints: bool,
        smoothing_lambda: f64,
        custom_params_u: Option<&[f64]>,
        custom_params_v: Option<&[f64]>,
        custom_knots_u: Option<&[f64]>,
        custom_knots_v: Option<&[f64]>,
    ) -> Result<(Self, NurbsSurface), NurbsError> {
        if dim == 0 {
            return Err(NurbsError::InvalidDimension { dim });
        }
        let expected =
            checked_product_3(nu_pts, nv_pts, dim, "surface LSQ grid size overflows usize")?;
        if grid.len() != expected {
            return Err(NurbsError::ControlPointsShapeMismatch {
                dim,
                actual: grid.len(),
            });
        }
        if degree_u == 0 || degree_u >= num_ctrlpts_u {
            return Err(NurbsError::InvalidDegree {
                degree: degree_u,
                num_ctrlpts: num_ctrlpts_u,
            });
        }
        if degree_v == 0 || degree_v >= num_ctrlpts_v {
            return Err(NurbsError::InvalidDegree {
                degree: degree_v,
                num_ctrlpts: num_ctrlpts_v,
            });
        }
        if nu_pts < num_ctrlpts_u || nv_pts < num_ctrlpts_v {
            return Err(NurbsError::InvalidParameters {
                reason: "number of grid points along each axis must be at least num_ctrlpts",
            });
        }

        let norm = normalize_data(grid, dim)?;
        let (params_u, params_v) = match (custom_params_u, custom_params_v) {
            (Some(pu), Some(pv)) => {
                validate_params_nondecreasing(pu, nu_pts)?;
                validate_params_nondecreasing(pv, nv_pts)?;
                (pu.to_vec(), pv.to_vec())
            }
            (pu_opt, pv_opt) => {
                let (auto_u, auto_v) =
                    parameterize_grid(&norm.points, nu_pts, nv_pts, dim, param_method)?;
                let pu = match pu_opt {
                    Some(p) => {
                        validate_params_nondecreasing(p, nu_pts)?;
                        p.to_vec()
                    }
                    None => auto_u,
                };
                let pv = match pv_opt {
                    Some(p) => {
                        validate_params_nondecreasing(p, nv_pts)?;
                        p.to_vec()
                    }
                    None => auto_v,
                };
                (pu, pv)
            }
        };

        let knots_u = match custom_knots_u {
            Some(ku) => ku.to_vec(),
            None if nu_pts == num_ctrlpts_u => average_knots(degree_u, &params_u)?,
            None => approx_knots(degree_u, num_ctrlpts_u, &params_u)?,
        };
        let knots_v = match custom_knots_v {
            Some(kv) => kv.to_vec(),
            None if nv_pts == num_ctrlpts_v => average_knots(degree_v, &params_v)?,
            None => approx_knots(degree_v, num_ctrlpts_v, &params_v)?,
        };

        let plan = Self::new(
            &params_u,
            &params_v,
            &knots_u,
            &knots_v,
            degree_u,
            degree_v,
            num_ctrlpts_u,
            num_ctrlpts_v,
            pin_endpoints,
            smoothing_lambda,
        )?;
        let r_buf = plan.plan_u.solve_raw(&norm.points, nv_pts * dim)?;
        let r_t = transpose_uv(&r_buf, num_ctrlpts_u, nv_pts, dim);
        let p_t = plan.plan_v.solve_raw(&r_t, num_ctrlpts_u * dim)?;
        let mut ctrlpts = transpose_uv(&p_t, num_ctrlpts_v, num_ctrlpts_u, dim);
        norm.unscale_ctrlpts(&mut ctrlpts);
        validate_finite_slice(&ctrlpts, "solved_ctrlpts")?;

        let surface = NurbsSurface::new(
            degree_u,
            degree_v,
            num_ctrlpts_u,
            num_ctrlpts_v,
            dim,
            ctrlpts,
            knots_u,
            knots_v,
            None,
        )?;
        Ok((plan, surface))
    }

    #[inline]
    pub fn degree_u(&self) -> usize {
        self.plan_u.degree()
    }

    #[inline]
    pub fn degree_v(&self) -> usize {
        self.plan_v.degree()
    }

    #[inline]
    pub fn num_ctrlpts_u(&self) -> usize {
        self.plan_u.num_ctrlpts()
    }

    #[inline]
    pub fn num_ctrlpts_v(&self) -> usize {
        self.plan_v.num_ctrlpts()
    }

    #[inline]
    pub fn num_points_u(&self) -> usize {
        self.plan_u.num_points()
    }

    #[inline]
    pub fn num_points_v(&self) -> usize {
        self.plan_v.num_points()
    }

    #[inline]
    pub fn params_u(&self) -> &[f64] {
        self.plan_u.params()
    }

    #[inline]
    pub fn params_v(&self) -> &[f64] {
        self.plan_v.params()
    }

    #[inline]
    pub fn knots_u(&self) -> &[f64] {
        self.plan_u.knots()
    }

    #[inline]
    pub fn knots_v(&self) -> &[f64] {
        self.plan_v.knots()
    }

    #[inline]
    pub fn pin_endpoints(&self) -> bool {
        self.plan_u.pin_endpoints()
    }

    #[inline]
    pub fn smoothing_lambda(&self) -> f64 {
        self.plan_u.smoothing_lambda()
    }

    /// Solve for flat row-major control net (`num_ctrlpts_u() * num_ctrlpts_v() * dim`) from `grid`.
    pub fn solve(&self, grid: &[f64], dim: usize) -> Result<Vec<f64>, NurbsError> {
        if dim == 0 {
            return Err(NurbsError::InvalidDimension { dim });
        }
        let nu_pts = self.plan_u.num_points();
        let nv_pts = self.plan_v.num_points();
        let nu_ctrl = self.plan_u.num_ctrlpts();
        let nv_ctrl = self.plan_v.num_ctrlpts();
        let expected =
            checked_product_3(nu_pts, nv_pts, dim, "surface LSQ solve size overflows usize")?;
        if grid.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: grid.len(),
            });
        }
        let norm = normalize_data(grid, dim)?;
        let r_buf = self.plan_u.solve_raw(&norm.points, nv_pts * dim)?;
        let r_t = transpose_uv(&r_buf, nu_ctrl, nv_pts, dim);
        let p_t = self.plan_v.solve_raw(&r_t, nu_ctrl * dim)?;
        let mut ctrlpts = transpose_uv(&p_t, nv_ctrl, nu_ctrl, dim);
        norm.unscale_ctrlpts(&mut ctrlpts);
        validate_finite_slice(&ctrlpts, "solved_ctrlpts")?;
        Ok(ctrlpts)
    }

    /// Propagate upstream control-net cotangents `grad_ctrlpts` back to `grad_grid`.
    pub fn vjp(&self, grad_ctrlpts: &[f64], dim: usize) -> Result<Vec<f64>, NurbsError> {
        if dim == 0 {
            return Err(NurbsError::InvalidDimension { dim });
        }
        let nu_ctrl = self.plan_u.num_ctrlpts();
        let nv_ctrl = self.plan_v.num_ctrlpts();
        let nv_pts = self.plan_v.num_points();
        let expected =
            checked_product_3(nu_ctrl, nv_ctrl, dim, "surface LSQ VJP size overflows usize")?;
        if grad_ctrlpts.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: grad_ctrlpts.len(),
            });
        }
        validate_finite_slice(grad_ctrlpts, "grad_ctrlpts")?;

        let gp_t = transpose_uv(grad_ctrlpts, nu_ctrl, nv_ctrl, dim);
        let gr_t = self.plan_v.vjp(&gp_t, nu_ctrl * dim)?;
        let gr = transpose_uv(&gr_t, nv_pts, nu_ctrl, dim);
        self.plan_u.vjp(&gr, nv_pts * dim)
    }
}
