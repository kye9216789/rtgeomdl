use crate::basis::{basis_funs_into, ders_basis_funs_into, find_span};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::fitting::interpolate::{interpolate_curve, interpolate_multi};
use crate::fitting::reduce::remove_knots_bounded_with_errors;
use crate::fitting::{compute_eval_errors, normalize_data, scaled_max_rms, FitOptions, FitResult};
use crate::knot::{approx_knots, is_clamped, unique_knots_and_mults, validate_knot_vector};
use crate::linalg::{
    check_schoenberg_whitney, fairness_matrix_banded, fairness_sqrt_rows, normal_equations_banded,
    solve_dense_constrained_qr, solve_dense_llt, solve_dense_lu, solve_dense_qr_lstsq,
    BandedCholesky, LinalgPar, SymBandedMatrix,
};
use crate::param::{
    deduplicate_consecutive_points, parameterize_points, safe_midpoint,
    validate_params_nondecreasing,
};
use crate::query::{project_points_batch, ProjectionOptions};

#[derive(Debug, Clone, PartialEq)]
pub enum CurveConstraint {
    Point { param: f64, coords: Vec<f64> },
    FirstDeriv { param: f64, deriv: Vec<f64> },
}

fn validate_fit_options(options: &FitOptions) -> Result<(), NurbsError> {
    if options.periodic {
        return Err(NurbsError::InvalidParameters {
            reason:
                "periodic approximation is not supported; use interpolate_curve with periodic=true",
        });
    }
    if !options.smoothing_lambda.is_finite() || options.smoothing_lambda < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "smoothing_lambda must be finite and non-negative",
        });
    }
    if !options.tol.is_finite() || options.tol < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "tol must be finite and non-negative",
        });
    }
    Ok(())
}

fn validate_custom_knots(
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Result<(), NurbsError> {
    validate_knot_vector(knots, degree, num_ctrlpts, false, true)?;
    Ok(())
}

fn assemble_ntw_rhs(
    params: &[f64],
    point_weights: Option<&[f64]>,
    points: &[f64],
    dim: usize,
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Result<Vec<f64>, NurbsError> {
    let n = num_ctrlpts - 1;
    let mut rhs = vec![0.0_f64; num_ctrlpts * dim];
    let mut basis = vec![0.0_f64; degree + 1];
    let mut left = vec![0.0_f64; degree + 1];
    let mut right = vec![0.0_f64; degree + 1];

    for (k, &u) in params.iter().enumerate() {
        let w = point_weights.map_or(1.0, |ws| ws[k]);
        if w == 0.0 {
            continue;
        }
        let span = find_span(n, degree, u, knots)?;
        basis_funs_into(span, u, degree, knots, &mut basis, &mut left, &mut right)?;
        let col_start = span - degree;
        let pt = &points[k * dim..(k + 1) * dim];
        for (a, &na) in basis.iter().enumerate() {
            let row = col_start + a;
            let wa = w * na;
            for d in 0..dim {
                rhs[row * dim + d] += wa * pt[d];
            }
        }
    }
    Ok(rhs)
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

fn assemble_dense_design(
    params: &[f64],
    point_weights: Option<&[f64]>,
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Result<Vec<f64>, NurbsError> {
    let m = params.len();
    let n = num_ctrlpts - 1;
    let mut mat = vec![0.0_f64; m * num_ctrlpts];
    let mut basis = vec![0.0_f64; degree + 1];
    let mut left = vec![0.0_f64; degree + 1];
    let mut right = vec![0.0_f64; degree + 1];
    for (k, &u) in params.iter().enumerate() {
        let sw = point_weights.map_or(1.0, |ws| ws[k].sqrt());
        if sw == 0.0 {
            continue;
        }
        let span = find_span(n, degree, u, knots)?;
        basis_funs_into(span, u, degree, knots, &mut basis, &mut left, &mut right)?;
        let col_start = span - degree;
        for (j, &val) in basis.iter().enumerate() {
            mat[k * num_ctrlpts + col_start + j] = sw * val;
        }
    }
    Ok(mat)
}

#[allow(clippy::too_many_arguments)]
fn assemble_stacked_design_and_rhs(
    params: &[f64],
    point_weights: Option<&[f64]>,
    points: &[f64],
    dim: usize,
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
    smoothing_lambda: f64,
) -> Result<(Vec<f64>, Vec<f64>, usize), NurbsError> {
    let m = params.len();
    let mut a_mat = assemble_dense_design(params, point_weights, knots, degree, num_ctrlpts)?;
    let mut b_rhs = vec![0.0_f64; m * dim];
    for k in 0..m {
        let sw = point_weights.map_or(1.0, |ws| ws[k].sqrt());
        for d in 0..dim {
            b_rhs[k * dim + d] = sw * points[k * dim + d];
        }
    }
    let mut total_rows = m;
    if smoothing_lambda > 0.0 {
        let (f_rows, n_f_rows) = fairness_sqrt_rows(knots, degree, num_ctrlpts)?;
        if n_f_rows > 0 {
            let s_lam = smoothing_lambda.sqrt();
            a_mat.reserve(n_f_rows * num_ctrlpts);
            for v in f_rows {
                a_mat.push(s_lam * v);
            }
            b_rhs.resize((m + n_f_rows) * dim, 0.0);
            total_rows += n_f_rows;
        }
    }
    Ok((a_mat, b_rhs, total_rows))
}

pub fn approximate_curve(
    points: &[f64],
    dim: usize,
    degree: usize,
    num_ctrlpts: usize,
    options: Option<FitOptions>,
    custom_params: Option<&[f64]>,
    custom_knots: Option<&[f64]>,
) -> Result<FitResult, NurbsError> {
    let opts = options.unwrap_or_default();
    validate_fit_options(&opts)?;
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
        None => parameterize_points(points, dim, opts.param_method)?,
    };

    if num_pts == num_ctrlpts && opts.smoothing_lambda == 0.0 && custom_knots.is_none() {
        crate::param::validate_params_strict(&params, num_pts)?;
        let knots = crate::knot::average_knots(degree, &params)?;
        let mut ctrlpts = interpolate_multi(&params, &knots, degree, &norm.points, dim)?;
        norm.unscale_lsq_curve(&mut ctrlpts, points, [opts.pin_endpoints; 2]);
        let curve = NurbsCurve::new(degree, dim, ctrlpts, knots, None)?;
        let (max_error, rms_error) = compute_eval_errors(&curve, &params, points)?;
        return Ok(FitResult {
            curve,
            max_error,
            rms_error,
            iterations: 1,
            converged: true,
        });
    }

    let knots = match custom_knots {
        Some(kv) => {
            validate_custom_knots(kv, degree, num_ctrlpts)?;
            check_schoenberg_whitney(&params, kv, degree, num_ctrlpts)?;
            kv.to_vec()
        }
        None => approx_knots(degree, num_ctrlpts, &params)?,
    };

    // Domain-relative proximity does not imply an identity basis row on
    // a tiny end span. Interior parameters require actual point constraints.
    let can_direct_pin = is_clamped(&knots, degree)
        && params[0] == knots[degree]
        && params[num_pts - 1] == knots[num_ctrlpts];
    if opts.pin_endpoints && !can_direct_pin {
        let constraints = vec![
            CurveConstraint::Point {
                param: params[0],
                coords: points[0..dim].to_vec(),
            },
            CurveConstraint::Point {
                param: params[num_pts - 1],
                coords: points[(num_pts - 1) * dim..num_pts * dim].to_vec(),
            },
        ];
        return approximate_curve_constrained(
            points,
            dim,
            degree,
            num_ctrlpts,
            None,
            &constraints,
            Some(opts),
            Some(&params),
            Some(&knots),
        );
    }

    let mut sys = normal_equations_banded(&params, None, &knots, degree, num_ctrlpts)?;
    if opts.smoothing_lambda > 0.0 {
        let e = fairness_matrix_banded(&knots, degree, num_ctrlpts)?;
        sys.add_scaled_inplace(&e, opts.smoothing_lambda)?;
    }

    let mut ctrlpts = vec![0.0_f64; num_ctrlpts * dim];
    if opts.pin_endpoints {
        let last_pt = num_pts - 1;
        let last_cp = num_ctrlpts - 1;
        ctrlpts[0..dim].copy_from_slice(&norm.points[0..dim]);
        ctrlpts[last_cp * dim..num_ctrlpts * dim]
            .copy_from_slice(&norm.points[last_pt * dim..(last_pt + 1) * dim]);

        if num_ctrlpts > 2 {
            let n_int = num_ctrlpts - 2;
            let rhs_full = assemble_ntw_rhs(
                &params,
                None,
                &norm.points,
                dim,
                &knots,
                degree,
                num_ctrlpts,
            )?;
            let mut rhs_int = vec![0.0_f64; n_int * dim];
            for r in 0..n_int {
                let row_full = r + 1;
                let a_r0 = sys.get(row_full, 0);
                let a_rn = sys.get(row_full, last_cp);
                for d in 0..dim {
                    rhs_int[r * dim + d] = rhs_full[row_full * dim + d]
                        - a_r0 * ctrlpts[d]
                        - a_rn * ctrlpts[last_cp * dim + d];
                }
            }
            let sub_sys = extract_interior_sym_banded(&sys)?;
            let sol = match BandedCholesky::factor(&sub_sys) {
                Ok(chol) => chol.solve_multi(&rhs_int, dim)?,
                Err(_) => {
                    let (a_full, mut b_full, total_rows) = assemble_stacked_design_and_rhs(
                        &params,
                        None,
                        &norm.points,
                        dim,
                        &knots,
                        degree,
                        num_ctrlpts,
                        opts.smoothing_lambda,
                    )?;
                    let mut a_int = vec![0.0_f64; total_rows * n_int];
                    for row in 0..total_rows {
                        let a_row0 = a_full[row * num_ctrlpts];
                        let a_rown = a_full[row * num_ctrlpts + last_cp];
                        for d in 0..dim {
                            b_full[row * dim + d] -=
                                a_row0 * ctrlpts[d] + a_rown * ctrlpts[last_cp * dim + d];
                        }
                        a_int[row * n_int..(row + 1) * n_int]
                            .copy_from_slice(&a_full[row * num_ctrlpts + 1..row * num_ctrlpts + last_cp]);
                    }
                    solve_dense_qr_lstsq(&a_int, total_rows, n_int, &b_full, dim, LinalgPar::Seq)?
                }
            };
            ctrlpts[dim..(num_ctrlpts - 1) * dim].copy_from_slice(&sol);
        }
    } else {
        let rhs = assemble_ntw_rhs(
            &params,
            None,
            &norm.points,
            dim,
            &knots,
            degree,
            num_ctrlpts,
        )?;
        ctrlpts = match BandedCholesky::factor(&sys) {
            Ok(chol) => chol.solve_multi(&rhs, dim)?,
            Err(_) => {
                let (a_full, b_full, total_rows) = assemble_stacked_design_and_rhs(
                    &params,
                    None,
                    &norm.points,
                    dim,
                    &knots,
                    degree,
                    num_ctrlpts,
                    opts.smoothing_lambda,
                )?;
                solve_dense_qr_lstsq(
                    &a_full,
                    total_rows,
                    num_ctrlpts,
                    &b_full,
                    dim,
                    LinalgPar::Seq,
                )?
            }
        };
    }

    norm.unscale_lsq_curve(&mut ctrlpts, points, [opts.pin_endpoints; 2]);
    let curve = NurbsCurve::new(degree, dim, ctrlpts, knots, None)?;
    let (max_error, rms_error) = compute_eval_errors(&curve, &params, points)?;

    Ok(FitResult {
        curve,
        max_error,
        rms_error,
        iterations: 1,
        converged: true,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn approximate_curve_constrained(
    points: &[f64],
    dim: usize,
    degree: usize,
    num_ctrlpts: usize,
    point_weights: Option<&[f64]>,
    constraints: &[CurveConstraint],
    options: Option<FitOptions>,
    custom_params: Option<&[f64]>,
    custom_knots: Option<&[f64]>,
) -> Result<FitResult, NurbsError> {
    let opts = options.unwrap_or_default();
    validate_fit_options(&opts)?;
    let norm = normalize_data(points, dim)?;
    let num_pts = norm.points.len() / dim;

    if degree == 0 || degree >= num_ctrlpts {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts,
        });
    }
    if let Some(ws) = point_weights {
        if ws.len() != num_pts {
            return Err(NurbsError::InvalidWeightsLength {
                expected: num_pts,
                actual: ws.len(),
            });
        }
        for (idx, &w) in ws.iter().enumerate() {
            if !w.is_finite() || w < 0.0 {
                return Err(NurbsError::NonPositiveWeight {
                    index: idx,
                    weight: w,
                });
            }
        }
    }

    let params = match custom_params {
        Some(p) => {
            validate_params_nondecreasing(p, num_pts)?;
            p.to_vec()
        }
        None => parameterize_points(points, dim, opts.param_method)?,
    };

    let knots = match custom_knots {
        Some(kv) => {
            validate_custom_knots(kv, degree, num_ctrlpts)?;
            kv.to_vec()
        }
        None => approx_knots(degree, num_ctrlpts, &params)?,
    };

    let n = num_ctrlpts - 1;
    let mut m_mat = Vec::new();
    let mut t_rhs = Vec::new();
    let mut unique = Vec::<(usize, usize, &[f64])>::new();
    let mut basis = vec![0.0_f64; degree + 1];
    let mut left = vec![0.0_f64; degree + 1];
    let mut right = vec![0.0_f64; degree + 1];
    let mut ders = vec![0.0_f64; 2 * (degree + 1)];

    for cons in constraints {
        let (span, values, target, scaled) = match cons {
            CurveConstraint::Point { param, coords } => {
                let scaled = norm.scale_point(coords)?;
                let span = find_span(n, degree, *param, &knots)?;
                basis_funs_into(
                    span, *param, degree, &knots, &mut basis, &mut left, &mut right,
                )?;
                (span, basis.as_slice(), coords.as_slice(), scaled)
            }
            CurveConstraint::FirstDeriv { param, deriv } => {
                let scaled = norm.scale_vector(deriv)?;
                let span = find_span(n, degree, *param, &knots)?;
                ders_basis_funs_into(span, *param, degree, 1, &knots, &mut ders)?;
                (span, &ders[degree + 1..], deriv.as_slice(), scaled)
            }
        };

        // Compare assembled equations exactly, including their column
        // indices. Short knot spans can give distinct rows at nearby
        // parameters, while constant derivatives can give identical rows.
        let start = values.iter().position(|&x| x != 0.);
        let end = values.iter().rposition(|&x| x != 0.);
        let (first, last, values) = match (start, end) {
            (Some(a), Some(b)) => (span - degree + a, span - degree + b + 1, &values[a..=b]),
            _ => (0, 0, &[][..]),
        };
        if let Some((row, &(_, _, previous))) =
            unique.iter().enumerate().find(|&(row, &(a, b, _))| {
                a == first
                    && b == last
                    && m_mat[row * num_ctrlpts + a..row * num_ctrlpts + b] == *values
            })
        {
            // Check the original targets too: normalization can round
            // different hard targets to the same floating-point value.
            if previous != target || t_rhs[row * dim..(row + 1) * dim] != scaled {
                return Err(NurbsError::SingularSystem { rcond: 0.0 });
            }
            continue;
        }
        if unique.len() == num_ctrlpts {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
        }
        let start = m_mat.len();
        m_mat.resize(start + num_ctrlpts, 0.);
        m_mat[start + first..start + last].copy_from_slice(values);
        unique.push((first, last, target));
        t_rhs.extend(scaled);
    }
    let k_cons = unique.len();

    let mut ctrlpts = if k_cons == num_ctrlpts {
        solve_dense_lu(&m_mat, num_ctrlpts, &t_rhs, dim, LinalgPar::Seq)?
    } else {
        let mut ntn = normal_equations_banded(&params, point_weights, &knots, degree, num_ctrlpts)?;
        if opts.smoothing_lambda > 0.0 {
            let energy = fairness_matrix_banded(&knots, degree, num_ctrlpts)?;
            ntn.add_scaled_inplace(&energy, opts.smoothing_lambda)?;
        }
        let b_rhs = assemble_ntw_rhs(
            &params,
            point_weights,
            &norm.points,
            dim,
            &knots,
            degree,
            num_ctrlpts,
        )?;

        let solve_stacked_constrained = || -> Result<Vec<f64>, NurbsError> {
            let (a_full, b_full, total_rows) = assemble_stacked_design_and_rhs(
                &params,
                point_weights,
                &norm.points,
                dim,
                &knots,
                degree,
                num_ctrlpts,
                opts.smoothing_lambda,
            )?;
            if total_rows < num_ctrlpts - k_cons {
                return Err(NurbsError::SingularSystem { rcond: 0.0 });
            }
            solve_dense_constrained_qr(
                &a_full,
                total_rows,
                num_ctrlpts,
                &b_full,
                &m_mat,
                k_cons,
                &t_rhs,
                dim,
                LinalgPar::Seq,
            )
        };

        if k_cons == 0 {
            match BandedCholesky::factor(&ntn) {
                Ok(chol) => chol.solve_multi(&b_rhs, dim)?,
                Err(_) => solve_stacked_constrained()?,
            }
        } else if let Ok(chol) = BandedCholesky::factor(&ntn) {
            let mut m_t = vec![0.0_f64; num_ctrlpts * k_cons];
            for row in 0..k_cons {
                for col in 0..num_ctrlpts {
                    m_t[col * k_cons + row] = m_mat[row * num_ctrlpts + col];
                }
            }
            let y_mat = chol.solve_multi(&m_t, k_cons)?;
            let p0 = chol.solve_multi(&b_rhs, dim)?;

            let mut schur = vec![0.0_f64; k_cons * k_cons];
            for i in 0..k_cons {
                for j in 0..k_cons {
                    let mut sum = 0.0_f64;
                    for col in 0..num_ctrlpts {
                        sum += m_mat[i * num_ctrlpts + col] * y_mat[col * k_cons + j];
                    }
                    schur[i * k_cons + j] = sum;
                }
            }

            let mut schur_rhs = vec![0.0_f64; k_cons * dim];
            for i in 0..k_cons {
                for d in 0..dim {
                    let mut mp = 0.0_f64;
                    for col in 0..num_ctrlpts {
                        mp += m_mat[i * num_ctrlpts + col] * p0[col * dim + d];
                    }
                    schur_rhs[i * dim + d] = mp - t_rhs[i * dim + d];
                }
            }

            let mult_res = solve_dense_llt(&schur, k_cons, &schur_rhs, dim, LinalgPar::Seq)
                .or_else(|_| solve_dense_lu(&schur, k_cons, &schur_rhs, dim, LinalgPar::Seq));

            match mult_res {
                Ok(multipliers) => {
                    let mut p_out = p0;
                    for col in 0..num_ctrlpts {
                        for d in 0..dim {
                            let mut corr = 0.0_f64;
                            for j in 0..k_cons {
                                corr += y_mat[col * k_cons + j] * multipliers[j * dim + d];
                            }
                            p_out[col * dim + d] -= corr;
                        }
                    }
                    p_out
                }
                Err(_) => solve_stacked_constrained()?,
            }
        } else {
            solve_stacked_constrained()?
        }
    };

    norm.unscale_ctrlpts(&mut ctrlpts);
    let curve = NurbsCurve::new(degree, dim, ctrlpts, knots, None)?;
    let (max_error, rms_error) = compute_eval_errors(&curve, &params, points)?;

    Ok(FitResult {
        curve,
        max_error,
        rms_error,
        iterations: 1,
        converged: true,
    })
}

fn elevate_knot_vector_once(knots: &[f64]) -> Result<Vec<f64>, NurbsError> {
    let unique = unique_knots_and_mults(knots)?;
    let mut out = Vec::with_capacity(knots.len() + unique.len());
    for (u, mult) in unique {
        out.extend(std::iter::repeat_n(u, mult + 1));
    }
    Ok(out)
}

fn insert_midpoint_in_worst_span(
    knots: &[f64],
    degree: usize,
    worst_u: f64,
) -> Result<Vec<f64>, NurbsError> {
    let num_ctrlpts = knots.len() - degree - 1;
    let span = find_span(num_ctrlpts - 1, degree, worst_u, knots)?;
    let mid = safe_midpoint(knots[span], knots[span + 1]);
    let mut out = Vec::with_capacity(knots.len() + 1);
    let pos = knots.partition_point(|&k| k <= mid);
    out.extend_from_slice(&knots[..pos]);
    out.push(mid);
    out.extend_from_slice(&knots[pos..]);
    Ok(out)
}

fn fit_pinned_on_knots(
    points: &[f64],
    dim: usize,
    degree: usize,
    params: &[f64],
    knots: &[f64],
    options: &FitOptions,
) -> Result<NurbsCurve, NurbsError> {
    let num_pts = points.len() / dim;
    let num_ctrlpts = knots.len() - degree - 1;
    if num_ctrlpts >= num_pts {
        return interpolate_curve(
            points,
            dim,
            degree,
            options.param_method,
            false,
            Some(params),
            None,
        );
    }

    let valid_knots = if check_schoenberg_whitney(params, knots, degree, num_ctrlpts).is_ok() {
        knots.to_vec()
    } else {
        approx_knots(degree, num_ctrlpts, params)?
    };

    let constraints = vec![
        CurveConstraint::Point {
            param: params[0],
            coords: points[0..dim].to_vec(),
        },
        CurveConstraint::Point {
            param: params[num_pts - 1],
            coords: points[(num_pts - 1) * dim..num_pts * dim].to_vec(),
        },
    ];
    let res = approximate_curve_constrained(
        points,
        dim,
        degree,
        num_ctrlpts,
        None,
        &constraints,
        Some(options.clone()),
        Some(params),
        Some(&valid_knots),
    )?;
    Ok(res.curve)
}

fn update_strict_monotone_params(params: &mut [f64], projected: &[f64], dom_a: f64, dom_b: f64) {
    let n = params.len();
    if n < 2 {
        return;
    }
    let prev = params.to_vec();
    params[0] = dom_a;
    params[n - 1] = dom_b;
    for k in 1..(n - 1) {
        let lo = params[k - 1];
        let hi = prev[k + 1].min(dom_b);
        let cand = projected[k].clamp(dom_a, dom_b);
        if cand > lo && cand < hi {
            params[k] = cand;
        } else if prev[k] > lo && prev[k] < hi {
            params[k] = prev[k];
        } else {
            params[k] = safe_midpoint(lo, hi);
        }
    }
}

pub fn approximate_curve_to_tolerance(
    points: &[f64],
    dim: usize,
    degree: usize,
    max_error: f64,
    options: Option<FitOptions>,
) -> Result<FitResult, NurbsError> {
    if !max_error.is_finite() || max_error < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "max_error must be finite and non-negative",
        });
    }
    let opts = options.unwrap_or_default();
    validate_fit_options(&opts)?;

    let raw_norm = normalize_data(points, dim)?;
    let clean_norm = deduplicate_consecutive_points(&raw_norm.points, dim, 1e-14)?;
    let num_pts = clean_norm.len() / dim;
    if degree == 0 || degree >= num_pts {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts: num_pts,
        });
    }
    let norm_max_error = {
        let ratio = max_error / raw_norm.scale;
        if ratio.is_finite() {
            ratio
        } else {
            f64::MAX
        }
    };

    let proj_tol = if opts.tol > 0.0 {
        opts.tol.min(1e-10)
    } else {
        1e-12
    };
    let proj_opts = ProjectionOptions {
        point_tol: proj_tol,
        cosine_tol: proj_tol,
        ..ProjectionOptions::default()
    };

    let mut params = parameterize_points(&clean_norm, dim, opts.param_method)?;
    let mut poly_knots = Vec::with_capacity(num_pts + 2);
    poly_knots.push(params[0]);
    poly_knots.extend_from_slice(&params);
    poly_knots.push(params[num_pts - 1]);
    let mut cur_curve = NurbsCurve::new(1, dim, clean_norm.clone(), poly_knots, None)?;
    let mut point_errors = vec![0.0_f64; num_pts];

    let mut iterations = 0usize;
    for deg in 1..=degree {
        iterations += 1;
        let (reduced, errs) = remove_knots_bounded_with_errors(
            &cur_curve,
            &params,
            norm_max_error,
            Some(&point_errors),
        )?;
        cur_curve = reduced;
        point_errors = errs;
        if deg == degree {
            break;
        }
        let next_deg = deg + 1;
        let elevated_knots = elevate_knot_vector_once(cur_curve.knots())?;
        cur_curve =
            fit_pinned_on_knots(&clean_norm, dim, next_deg, &params, &elevated_knots, &opts)?;

        let mut proj =
            project_points_batch(&cur_curve, &clean_norm, Some(&params), Some(proj_opts))?;
        let (dom_a, dom_b) = cur_curve.domain();
        update_strict_monotone_params(&mut params, &proj.params, dom_a, dom_b);

        for _ in 1..opts.param_correct_iters {
            let cur_max = proj.distances.iter().copied().fold(0.0_f64, f64::max);
            if cur_max <= norm_max_error {
                break;
            }
            let refined = fit_pinned_on_knots(
                &clean_norm,
                dim,
                next_deg,
                &params,
                cur_curve.knots(),
                &opts,
            )?;
            let ref_proj =
                project_points_batch(&refined, &clean_norm, Some(&params), Some(proj_opts))?;
            let ref_max = ref_proj.distances.iter().copied().fold(0.0_f64, f64::max);
            if ref_max < cur_max {
                cur_curve = refined;
                proj = ref_proj;
                let (da, db) = cur_curve.domain();
                update_strict_monotone_params(&mut params, &proj.params, da, db);
            } else {
                break;
            }
        }
        point_errors.copy_from_slice(&proj.distances);
    }

    let (mut final_curve, _) = remove_knots_bounded_with_errors(
        &cur_curve,
        &params,
        norm_max_error,
        Some(&point_errors),
    )?;
    let mut proj =
        project_points_batch(&final_curve, &clean_norm, Some(&params), Some(proj_opts))?;
    let mut worst_idx = 0usize;
    let mut max_proj_err = 0.0_f64;
    for (k, &d) in proj.distances.iter().enumerate() {
        if d > max_proj_err {
            max_proj_err = d;
            worst_idx = k;
        }
    }

    let max_refine_steps = opts.max_iter.max(1);
    let mut refine_step = 0usize;
    while max_proj_err > norm_max_error
        && final_curve.num_ctrlpts() < num_pts
        && refine_step < max_refine_steps
    {
        refine_step += 1;
        iterations += 1;
        let next_knots =
            insert_midpoint_in_worst_span(final_curve.knots(), degree, proj.params[worst_idx])?;
        let candidate =
            fit_pinned_on_knots(&clean_norm, dim, degree, &params, &next_knots, &opts)?;
        let cand_proj =
            project_points_batch(&candidate, &clean_norm, Some(&params), Some(proj_opts))?;
        let mut cand_max = 0.0_f64;
        let mut cand_worst = 0usize;
        for (k, &d) in cand_proj.distances.iter().enumerate() {
            if d > cand_max {
                cand_max = d;
                cand_worst = k;
            }
        }
        final_curve = candidate;
        proj = cand_proj;
        max_proj_err = cand_max;
        worst_idx = cand_worst;

        let (dom_a, dom_b) = final_curve.domain();
        update_strict_monotone_params(&mut params, &proj.params, dom_a, dom_b);
    }

    let (compressed, _) = remove_knots_bounded_with_errors(
        &final_curve,
        &params,
        norm_max_error,
        Some(&proj.distances),
    )?;
    let comp_proj =
        project_points_batch(&compressed, &clean_norm, Some(&params), Some(proj_opts))?;
    let comp_max = comp_proj.distances.iter().copied().fold(0.0_f64, f64::max);
    if comp_max <= norm_max_error || comp_max <= max_proj_err {
        final_curve = compressed;
        proj = comp_proj;
    }

    let (norm_max_out, norm_rms_out) = scaled_max_rms(&proj.distances);
    let max_error_out = norm_max_out * raw_norm.scale;
    let rms_error_out = norm_rms_out * raw_norm.scale;
    let exact_slack = if max_error == 0.0 {
        1e-13 * raw_norm.scale
    } else {
        0.0
    };
    let converged = max_error_out <= max_error + exact_slack;

    let mut ctrlpts = final_curve.ctrlpts().to_vec();
    raw_norm.unscale_ctrlpts(&mut ctrlpts);
    let out_curve = NurbsCurve::new(degree, dim, ctrlpts, final_curve.knots().to_vec(), None)?;

    Ok(FitResult {
        curve: out_curve,
        max_error: max_error_out,
        rms_error: rms_error_out,
        iterations,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_s9_4_1_a9_6_and_a9_10_global_approximation() {
        let m = 40usize;
        let mut pts = Vec::with_capacity((m + 1) * 2);
        for k in 0..=m {
            let t = k as f64 / m as f64;
            pts.push(4.0 * t);
            pts.push((2.0 * std::f64::consts::PI * t).sin());
        }

        let res_pin = approximate_curve(&pts, 2, 3, 10, None, None, None).unwrap();
        assert_eq!(res_pin.curve.num_ctrlpts(), 10);
        assert!(res_pin.max_error < 0.05);
        assert!((res_pin.curve.eval(0.0).unwrap()[0] - pts[0]).abs() < 1e-12);
        assert!((res_pin.curve.eval(1.0).unwrap()[0] - pts[2 * m]).abs() < 1e-12);

        let opts_unpin = FitOptions {
            pin_endpoints: false,
            ..Default::default()
        };
        let res_unpin = approximate_curve(&pts, 2, 3, 10, Some(opts_unpin), None, None).unwrap();
        assert!(res_unpin.rms_error <= res_pin.rms_error + 1e-12);

        let opts_smooth = FitOptions {
            smoothing_lambda: 1e6,
            ..Default::default()
        };
        let res_line = approximate_curve(&pts, 2, 3, 10, Some(opts_smooth), None, None).unwrap();
        let mid_y = res_line.curve.eval(0.5).unwrap()[1];
        assert!(mid_y.abs() < 1e-3);

        let constraints = vec![
            CurveConstraint::Point {
                param: 0.0,
                coords: vec![pts[0], pts[1]],
            },
            CurveConstraint::FirstDeriv {
                param: 0.0,
                deriv: vec![4.0, 2.0 * std::f64::consts::PI],
            },
            CurveConstraint::Point {
                param: 1.0,
                coords: vec![pts[2 * m], pts[2 * m + 1]],
            },
        ];
        let cons_res =
            approximate_curve_constrained(&pts, 2, 3, 10, None, &constraints, None, None, None)
                .unwrap();
        let d0 = cons_res.curve.eval_ders(0.0, 1).unwrap();
        assert!((d0[0] - pts[0]).abs() < 1e-11 && (d0[1] - pts[1]).abs() < 1e-11);
        assert!((d0[2] - 4.0).abs() < 1e-10);
        assert!((d0[3] - 2.0 * std::f64::consts::PI).abs() < 1e-10);

        let mut prev_res = f64::INFINITY;
        for w_val in [1.0, 50.0, 5000.0] {
            let mut weights = vec![1.0_f64; m + 1];
            weights[10] = w_val;
            let r =
                approximate_curve_constrained(&pts, 2, 3, 8, Some(&weights), &[], None, None, None)
                    .unwrap();
            let params = parameterize_points(&pts, 2, opts_default_method()).unwrap();
            let ev = r.curve.eval(params[10]).unwrap();
            let err = ((ev[0] - pts[20]).powi(2) + (ev[1] - pts[21]).powi(2)).sqrt();
            assert!(err <= prev_res + 1e-12);
            prev_res = err;
        }

        let dup_cons = vec![
            CurveConstraint::Point {
                param: 0.5,
                coords: vec![1.0, 0.0],
            },
            CurveConstraint::Point {
                param: 0.5,
                coords: vec![2.0, 0.0],
            },
        ];
        assert!(matches!(
            approximate_curve_constrained(&pts, 2, 3, 8, None, &dup_cons, None, None, None),
            Err(NurbsError::SingularSystem { .. })
        ));

        for tol in [1e-2, 1e-4] {
            let tol_res = approximate_curve_to_tolerance(&pts, 2, 3, tol, None).unwrap();
            assert!(tol_res.converged, "tol={tol}, err={}", tol_res.max_error);
            assert!(tol_res.max_error <= tol);
            assert_eq!(tol_res.curve.degree(), 3);
            assert!(tol_res.curve.num_ctrlpts() < m + 1);
        }

        let bez_res = approximate_curve_to_tolerance(&pts, 2, 3, 1e6, None).unwrap();
        assert_eq!(bez_res.curve.num_ctrlpts(), 4);

        let periodic_opts = FitOptions {
            periodic: true,
            ..FitOptions::default()
        };
        assert!(matches!(
            approximate_curve(&pts, 2, 3, 10, Some(periodic_opts.clone()), None, None),
            Err(NurbsError::InvalidParameters { .. })
        ));
        let small = &pts[0..12];
        assert!(matches!(
            approximate_curve(small, 2, 3, 6, Some(periodic_opts), None, None),
            Err(NurbsError::InvalidParameters { .. })
        ));

        let unclamped = vec![-0.3, -0.2, -0.1, 0.0, 0.25, 0.5, 0.75, 1.0, 1.1, 1.2, 1.3];
        let params_in: Vec<f64> = (0..=m).map(|k| 0.05 + 0.9 * k as f64 / m as f64).collect();
        let res_unclamped =
            approximate_curve(&pts, 2, 3, 7, None, Some(&params_in), Some(&unclamped)).unwrap();
        let ev0 = res_unclamped.curve.eval(params_in[0]).unwrap();
        let evn = res_unclamped.curve.eval(params_in[m]).unwrap();
        assert!((ev0[0] - pts[0]).abs() < 1e-11 && (ev0[1] - pts[1]).abs() < 1e-11);
        assert!((evn[0] - pts[2 * m]).abs() < 1e-11 && (evn[1] - pts[2 * m + 1]).abs() < 1e-11);

        let zero_w = vec![0.0_f64; m + 1];
        let kkt_cons = vec![
            CurveConstraint::Point {
                param: 0.0,
                coords: vec![0.0, 0.0],
            },
            CurveConstraint::Point {
                param: 0.25,
                coords: vec![1.0, 1.0],
            },
            CurveConstraint::Point {
                param: 0.5,
                coords: vec![2.0, 0.0],
            },
            CurveConstraint::Point {
                param: 0.75,
                coords: vec![3.0, -1.0],
            },
            CurveConstraint::Point {
                param: 1.0,
                coords: vec![4.0, 0.0],
            },
            CurveConstraint::FirstDeriv {
                param: 0.0,
                deriv: vec![4.0, 2.0],
            },
        ];
        let kkt_res = approximate_curve_constrained(
            &pts,
            2,
            3,
            6,
            Some(&zero_w),
            &kkt_cons,
            None,
            None,
            None,
        )
        .unwrap();
        assert!((kkt_res.curve.eval(0.5).unwrap()[0] - 2.0).abs() < 1e-11);
    }

    fn opts_default_method() -> crate::param::ParamMethod {
        FitOptions::default().param_method
    }
}

#[cfg(test)]
mod verification_198 {
    use super::*;

    #[test]
    fn adjacent_point_constraints_are_not_duplicates() {
        // The requested endpoint conditions imply a constant zero line.
        // A rank-revealing rejection is also valid at this separation.
        let t = f64::EPSILON;
        let constraints = [0., t].map(|param| CurveConstraint::Point {
            param,
            coords: vec![0.],
        });
        match approximate_curve_constrained(
            &[0., 1., 2_f64.powi(52)],
            1,
            1,
            2,
            None,
            &constraints,
            None,
            Some(&[0., t, 1.]),
            Some(&[0., 0., 1., 1.]),
        ) {
            Ok(fit) => {
                let cp = fit.curve.ctrlpts();
                assert!(cp[0].abs() < 1e-12, "{cp:?}");
                let second = (1. - t) * cp[0] + t * cp[1];
                assert!(
                    second.abs() < 1e-12,
                    "second constraint residual {second:e}"
                );
            }
            Err(NurbsError::SingularSystem { .. }) => {}
            Err(e) => panic!("{e}"),
        }
    }

    #[test]
    fn nearby_point_constraints_on_a_short_span_can_be_well_conditioned() {
        let t = f64::EPSILON;
        let constraints = [(0., 0.), (t, 0.), (1., 3.)].map(|(param, x)| CurveConstraint::Point {
            param,
            coords: vec![x],
        });
        // The first two rows are (1,0,0) and (1/2,1/2,0). The small
        // parameter separation does not make those rows nearly dependent.
        let fit = approximate_curve_constrained(
            &[0., 1., 2., 3.],
            1,
            1,
            3,
            None,
            &constraints,
            None,
            Some(&[0., t, 2. * t, 1.]),
            Some(&[0., 0., 2. * t, 1., 1.]),
        )
        .unwrap();
        for (&actual, expected) in fit.curve.ctrlpts().iter().zip([0., 0., 3.]) {
            assert!((actual - expected).abs() < 1e-14, "{actual} != {expected}");
        }
    }

    #[test]
    fn redundant_derivative_equations_at_distinct_parameters() {
        let param = 0.25_f64;
        let params = [0., param, 0.5, 1.];
        let data = [0., 0.5, 1., 2.];
        let knots = [0., 0., 1., 1.];
        let solve = |constraints: &[CurveConstraint]| {
            approximate_curve_constrained(
                &data,
                1,
                1,
                2,
                None,
                constraints,
                None,
                Some(&params),
                Some(&knots),
            )
        };
        let mut redundant = [0, 1, 2, 16].map(|offset| CurveConstraint::FirstDeriv {
            param: f64::from_bits(param.to_bits() + offset),
            deriv: vec![2.],
        });
        // The two-row case must not enter a singular square solve. Four
        // copies also exceed the nominal constraint count before deduplication.
        for count in [2, 4] {
            let fit = solve(&redundant[..count]).unwrap();
            let cp = fit.curve.ctrlpts();
            assert!(cp[0].abs() < 2e-15 && (cp[1] - 2.).abs() < 2e-15, "{cp:?}");
        }
        if let CurveConstraint::FirstDeriv { deriv, .. } = &mut redundant[1] {
            deriv[0] = f64::from_bits(2_f64.to_bits() + 1);
        }
        assert!(matches!(
            solve(&redundant[..2]),
            Err(NurbsError::SingularSystem { .. })
        ));
    }

    #[test]
    fn reduced_qr_fits_two_rhs_in_the_constraint_null_space() {
        // The active observations see only P1/P2, leaving two exact zero
        // columns in the full Gram matrix. The constraints set
        // P0 = 2L - P1 and P3 = 2R - P2. The three observations in the
        // middle interval have an added residual proportional to (1,-1,1),
        // orthogonal to both line columns under weights (1,2,1).
        let constraints = [(0.125, vec![2., -3.]), (0.875, vec![4., 5.])]
            .map(|(param, coords)| CurveConstraint::Point { param, coords });
        let result = approximate_curve_constrained(
            &[9., 9., 1.5, 2., 0., 9.5, 2.5, 3., -8., -8.],
            2,
            1,
            4,
            Some(&[0., 1., 2., 1., 0.]),
            &constraints,
            None,
            Some(&[0., 0.375, 0.5, 0.625, 1.]),
            Some(&[0., 0., 0.25, 0.75, 1., 1.]),
        )
        .unwrap();
        for (&actual, expected) in result
            .curve
            .ctrlpts()
            .iter()
            .zip([4., -11., 0., 5., 2., 7., 6., 3.])
        {
            assert!((actual - expected).abs() < 2e-13, "{actual} != {expected}");
        }
    }
}
