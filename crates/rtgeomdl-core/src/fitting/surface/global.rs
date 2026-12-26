use super::{compute_surface_eval_errors, SurfaceFitResult};
use crate::basis::{basis_funs_into, find_span};
use crate::error::NurbsError;
use crate::fitting::{normalize_data, FitOptions};
use crate::knot::{approx_knots, average_knots, validate_knot_vector};
use crate::linalg::{
    check_schoenberg_whitney, collocation_banded, fairness_matrix_banded, fairness_sqrt_rows,
    normal_equations_banded, solve_dense_llt, solve_dense_lu, solve_dense_qr_lstsq,
    BandedCholesky, BandedLu, BandedMatrix, LinalgPar, SymBandedMatrix,
};
use crate::param::{parameterize_grid, validate_params_strict, ParamMethod};
use crate::surface::NurbsSurface;

fn transpose_uv(buf: &[f64], rows: usize, cols: usize, dim: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols * dim];
    for r in 0..rows {
        for c in 0..cols {
            let src = (r * cols + c) * dim;
            let dst = (c * rows + r) * dim;
            out[dst..dst + dim].copy_from_slice(&buf[src..src + dim]);
        }
    }
    out
}

fn banded_to_dense(mat: &BandedMatrix) -> Vec<f64> {
    let n = mat.dim();
    let mut dense = vec![0.0_f64; n * n];
    for i in 0..n {
        let j_start = i.saturating_sub(mat.kl());
        let j_end = (i + mat.ku() + 1).min(n);
        for j in j_start..j_end {
            dense[i * n + j] = mat.get(i, j);
        }
    }
    dense
}

fn sym_banded_to_dense(mat: &SymBandedMatrix) -> Vec<f64> {
    let n = mat.dim();
    let bw = mat.bandwidth();
    let mut dense = vec![0.0_f64; n * n];
    for i in 0..n {
        let j_start = i.saturating_sub(bw);
        let j_end = (i + bw + 1).min(n);
        for j in j_start..j_end {
            dense[i * n + j] = mat.get(i, j);
        }
    }
    dense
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

fn assemble_nt_rhs(
    params: &[f64],
    rhs: &[f64],
    n_rhs: usize,
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Result<Vec<f64>, NurbsError> {
    let n = num_ctrlpts - 1;
    let mut out = vec![0.0_f64; num_ctrlpts * n_rhs];
    let mut basis = vec![0.0_f64; degree + 1];
    let mut left = vec![0.0_f64; degree + 1];
    let mut right = vec![0.0_f64; degree + 1];

    for (k, &u) in params.iter().enumerate() {
        let span = find_span(n, degree, u, knots)?;
        basis_funs_into(span, u, degree, knots, &mut basis, &mut left, &mut right)?;
        let col_start = span - degree;
        let src_row = &rhs[k * n_rhs..(k + 1) * n_rhs];
        for (a, &na) in basis.iter().enumerate() {
            if na == 0.0 {
                continue;
            }
            let dst_row = &mut out[(col_start + a) * n_rhs..(col_start + a + 1) * n_rhs];
            for (dst, &src) in dst_row.iter_mut().zip(src_row.iter()) {
                *dst += na * src;
            }
        }
    }
    Ok(out)
}

fn solve_collocation_multi_rhs(
    params: &[f64],
    knots: &[f64],
    degree: usize,
    rhs: &[f64],
    n_rhs: usize,
) -> Result<Vec<f64>, NurbsError> {
    let n = params.len();
    validate_params_strict(params, n)?;
    check_schoenberg_whitney(params, knots, degree, n)?;
    let mat = collocation_banded(params, knots, degree, n)?;
    match BandedLu::factor(&mat) {
        Ok(lu) => lu.solve_multi(rhs, n_rhs),
        Err(_) => {
            let dense = banded_to_dense(&mat);
            solve_dense_lu(&dense, n, rhs, n_rhs, LinalgPar::Seq)
        }
    }
}

fn solve_sym_banded_multi_rhs(
    sys: &SymBandedMatrix,
    rhs: &[f64],
    n_rhs: usize,
) -> Result<Vec<f64>, NurbsError> {
    match BandedCholesky::factor(sys) {
        Ok(chol) => chol.solve_multi(rhs, n_rhs),
        Err(_) => {
            let dense = sym_banded_to_dense(sys);
            solve_dense_llt(&dense, sys.dim(), rhs, n_rhs, LinalgPar::Seq)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_lsq_axis_qr_multi_rhs(
    params: &[f64],
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
    rhs: &[f64],
    n_rhs: usize,
    pin_endpoints: bool,
    smoothing_lambda: f64,
) -> Result<Vec<f64>, NurbsError> {
    let m = params.len();
    let n = num_ctrlpts - 1;
    let (mut f_rows_data, f_nrows) = if smoothing_lambda > 0.0 {
        fairness_sqrt_rows(knots, degree, num_ctrlpts)?
    } else {
        (Vec::new(), 0)
    };
    if f_nrows > 0 {
        let sqrt_lam = smoothing_lambda.sqrt();
        for val in &mut f_rows_data {
            *val *= sqrt_lam;
        }
    }
    let total_rows = m + f_nrows;

    if pin_endpoints {
        let mut out = vec![0.0_f64; num_ctrlpts * n_rhs];
        let last_cp = num_ctrlpts - 1;
        out[0..n_rhs].copy_from_slice(&rhs[0..n_rhs]);
        out[last_cp * n_rhs..num_ctrlpts * n_rhs]
            .copy_from_slice(&rhs[(m - 1) * n_rhs..m * n_rhs]);
        if num_ctrlpts == 2 {
            return Ok(out);
        }
        let n_int = num_ctrlpts - 2;
        let p0 = &out[0..n_rhs];
        let pn = &out[last_cp * n_rhs..num_ctrlpts * n_rhs];
        let mut a_mat = vec![0.0_f64; total_rows * n_int];
        let mut b_mat = vec![0.0_f64; total_rows * n_rhs];
        let mut basis = vec![0.0_f64; degree + 1];
        let mut left = vec![0.0_f64; degree + 1];
        let mut right = vec![0.0_f64; degree + 1];

        for (k, &u) in params.iter().enumerate() {
            let span = find_span(n, degree, u, knots)?;
            basis_funs_into(span, u, degree, knots, &mut basis, &mut left, &mut right)?;
            let col_start = span - degree;
            let dst_b = &mut b_mat[k * n_rhs..(k + 1) * n_rhs];
            dst_b.copy_from_slice(&rhs[k * n_rhs..(k + 1) * n_rhs]);
            for (a, &na) in basis.iter().enumerate() {
                if na == 0.0 {
                    continue;
                }
                let col = col_start + a;
                if col == 0 {
                    for c in 0..n_rhs {
                        dst_b[c] -= na * p0[c];
                    }
                } else if col == last_cp {
                    for c in 0..n_rhs {
                        dst_b[c] -= na * pn[c];
                    }
                } else {
                    a_mat[k * n_int + (col - 1)] = na;
                }
            }
        }
        for r in 0..f_nrows {
            let f_row = &f_rows_data[r * num_ctrlpts..(r + 1) * num_ctrlpts];
            let a_row = &mut a_mat[(m + r) * n_int..(m + r + 1) * n_int];
            a_row.copy_from_slice(&f_row[1..last_cp]);
            let f0 = f_row[0];
            let fn_last = f_row[last_cp];
            let dst_b = &mut b_mat[(m + r) * n_rhs..(m + r + 1) * n_rhs];
            if f0 != 0.0 {
                for c in 0..n_rhs {
                    dst_b[c] -= f0 * p0[c];
                }
            }
            if fn_last != 0.0 {
                for c in 0..n_rhs {
                    dst_b[c] -= fn_last * pn[c];
                }
            }
        }
        let sol = solve_dense_qr_lstsq(&a_mat, total_rows, n_int, &b_mat, n_rhs, LinalgPar::Seq)?;
        out[n_rhs..last_cp * n_rhs].copy_from_slice(&sol);
        return Ok(out);
    }

    let mut a_mat = vec![0.0_f64; total_rows * num_ctrlpts];
    let mut b_mat = vec![0.0_f64; total_rows * n_rhs];
    let mut basis = vec![0.0_f64; degree + 1];
    let mut left = vec![0.0_f64; degree + 1];
    let mut right = vec![0.0_f64; degree + 1];
    for (k, &u) in params.iter().enumerate() {
        let span = find_span(n, degree, u, knots)?;
        basis_funs_into(span, u, degree, knots, &mut basis, &mut left, &mut right)?;
        let col_start = span - degree;
        for (a, &na) in basis.iter().enumerate() {
            a_mat[k * num_ctrlpts + col_start + a] = na;
        }
        b_mat[k * n_rhs..(k + 1) * n_rhs].copy_from_slice(&rhs[k * n_rhs..(k + 1) * n_rhs]);
    }
    if f_nrows > 0 {
        a_mat[m * num_ctrlpts..].copy_from_slice(&f_rows_data);
    }
    solve_dense_qr_lstsq(
        &a_mat,
        total_rows,
        num_ctrlpts,
        &b_mat,
        n_rhs,
        LinalgPar::Seq,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_lsq_axis_multi_rhs(
    params: &[f64],
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
    rhs: &[f64],
    n_rhs: usize,
    pin_endpoints: bool,
    smoothing_lambda: f64,
) -> Result<Vec<f64>, NurbsError> {
    let m = params.len();
    // Piecewise-linear basis functions have no spanwise second-derivative penalty.
    let smoothing_lambda = if degree <= 1 { 0.0 } else { smoothing_lambda };
    if num_ctrlpts == m && smoothing_lambda == 0.0 {
        return solve_collocation_multi_rhs(params, knots, degree, rhs, n_rhs);
    }
    // The normal equations lose data precision as the fairness penalty
    // grows on the normalized parameter domain. Switch while the data
    // still resolves the affine nullspace of the penalty.
    if smoothing_lambda >= 1e6 {
        return solve_lsq_axis_qr_multi_rhs(
            params,
            knots,
            degree,
            num_ctrlpts,
            rhs,
            n_rhs,
            pin_endpoints,
            smoothing_lambda,
        );
    }

    let mut sys = normal_equations_banded(params, None, knots, degree, num_ctrlpts)?;
    if smoothing_lambda > 0.0 {
        let fairness = fairness_matrix_banded(knots, degree, num_ctrlpts)?;
        sys.add_scaled_inplace(&fairness, smoothing_lambda)?;
    }

    let banded_res = if pin_endpoints {
        let mut out = vec![0.0_f64; num_ctrlpts * n_rhs];
        let last_cp = num_ctrlpts - 1;
        out[0..n_rhs].copy_from_slice(&rhs[0..n_rhs]);
        out[last_cp * n_rhs..num_ctrlpts * n_rhs]
            .copy_from_slice(&rhs[(m - 1) * n_rhs..m * n_rhs]);

        if num_ctrlpts == 2 {
            return Ok(out);
        }

        let n_int = num_ctrlpts - 2;
        let rhs_full = assemble_nt_rhs(params, rhs, n_rhs, knots, degree, num_ctrlpts)?;
        let mut rhs_int = vec![0.0_f64; n_int * n_rhs];
        let p0 = &out[0..n_rhs];
        let pn = &out[last_cp * n_rhs..num_ctrlpts * n_rhs];

        for r in 0..n_int {
            let row_full = r + 1;
            let a_r0 = sys.get(row_full, 0);
            let a_rn = sys.get(row_full, last_cp);
            let full_row = &rhs_full[row_full * n_rhs..(row_full + 1) * n_rhs];
            let int_row = &mut rhs_int[r * n_rhs..(r + 1) * n_rhs];
            for c in 0..n_rhs {
                int_row[c] = full_row[c] - a_r0 * p0[c] - a_rn * pn[c];
            }
        }

        let sub_sys = extract_interior_sym_banded(&sys)?;
        solve_sym_banded_multi_rhs(&sub_sys, &rhs_int, n_rhs).map(|sol| {
            out[n_rhs..last_cp * n_rhs].copy_from_slice(&sol);
            out
        })
    } else {
        let nt_rhs = assemble_nt_rhs(params, rhs, n_rhs, knots, degree, num_ctrlpts)?;
        solve_sym_banded_multi_rhs(&sys, &nt_rhs, n_rhs)
    };

    match banded_res {
        Ok(sol) => Ok(sol),
        Err(_) => solve_lsq_axis_qr_multi_rhs(
            params,
            knots,
            degree,
            num_ctrlpts,
            rhs,
            n_rhs,
            pin_endpoints,
            smoothing_lambda,
        ),
    }
}

fn validate_grid_shape(grid: &[f64], nu: usize, nv: usize, dim: usize) -> Result<(), NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if nu == 0 || nv == 0 {
        return Err(NurbsError::EmptyControlPoints);
    }
    let expected = nu.checked_mul(nv).and_then(|n| n.checked_mul(dim)).ok_or(
        NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: grid.len(),
        },
    )?;
    if grid.len() != expected {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: grid.len(),
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn interpolate_surface_with_params(
    grid: &[f64],
    nu: usize,
    nv: usize,
    dim: usize,
    degree_u: usize,
    degree_v: usize,
    params_u: &[f64],
    params_v: &[f64],
    knots_u: &[f64],
    knots_v: &[f64],
) -> Result<NurbsSurface, NurbsError> {
    validate_grid_shape(grid, nu, nv, dim)?;
    if degree_u == 0 || degree_u >= nu {
        return Err(NurbsError::InvalidDegree {
            degree: degree_u,
            num_ctrlpts: nu,
        });
    }
    if degree_v == 0 || degree_v >= nv {
        return Err(NurbsError::InvalidDegree {
            degree: degree_v,
            num_ctrlpts: nv,
        });
    }
    if params_u.len() != nu {
        return Err(NurbsError::OutputBufferMismatch {
            expected: nu,
            actual: params_u.len(),
        });
    }
    if params_v.len() != nv {
        return Err(NurbsError::OutputBufferMismatch {
            expected: nv,
            actual: params_v.len(),
        });
    }
    validate_knot_vector(knots_u, degree_u, nu, false, true)?;
    validate_knot_vector(knots_v, degree_v, nv, false, true)?;

    let norm = normalize_data(grid, dim)?;
    let r_buf = solve_collocation_multi_rhs(params_u, knots_u, degree_u, &norm.points, nv * dim)?;
    let r_transposed = transpose_uv(&r_buf, nu, nv, dim);
    let p_transposed =
        solve_collocation_multi_rhs(params_v, knots_v, degree_v, &r_transposed, nu * dim).map_err(NurbsError::on_v_axis)?;
    let mut ctrlpts = transpose_uv(&p_transposed, nv, nu, dim);
    norm.unscale_ctrlpts(&mut ctrlpts);

    NurbsSurface::new(
        degree_u,
        degree_v,
        nu,
        nv,
        dim,
        ctrlpts,
        knots_u.to_vec(),
        knots_v.to_vec(),
        None,
    )
}

pub fn interpolate_surface(
    grid: &[f64],
    nu: usize,
    nv: usize,
    dim: usize,
    degree_u: usize,
    degree_v: usize,
    method: ParamMethod,
) -> Result<NurbsSurface, NurbsError> {
    validate_grid_shape(grid, nu, nv, dim)?;
    if degree_u == 0 || degree_u >= nu {
        return Err(NurbsError::InvalidDegree {
            degree: degree_u,
            num_ctrlpts: nu,
        });
    }
    if degree_v == 0 || degree_v >= nv {
        return Err(NurbsError::InvalidDegree {
            degree: degree_v,
            num_ctrlpts: nv,
        });
    }
    let norm = normalize_data(grid, dim)?;
    let (params_u, params_v) = parameterize_grid(&norm.points, nu, nv, dim, method)?;
    let knots_u = average_knots(degree_u, &params_u)?;
    let knots_v = average_knots(degree_v, &params_v)?;

    interpolate_surface_with_params(
        grid, nu, nv, dim, degree_u, degree_v, &params_u, &params_v, &knots_u, &knots_v,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn approximate_surface(
    grid: &[f64],
    nu_pts: usize,
    nv_pts: usize,
    dim: usize,
    degree_u: usize,
    degree_v: usize,
    num_ctrlpts_u: usize,
    num_ctrlpts_v: usize,
    options: &FitOptions,
) -> Result<SurfaceFitResult, NurbsError> {
    validate_grid_shape(grid, nu_pts, nv_pts, dim)?;
    if options.periodic {
        return Err(NurbsError::InvalidParameters {
            reason: "periodic surface approximation is not supported",
        });
    }
    if !options.smoothing_lambda.is_finite() || options.smoothing_lambda < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "smoothing_lambda must be finite and non-negative",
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
    let (params_u, params_v) =
        parameterize_grid(&norm.points, nu_pts, nv_pts, dim, options.param_method)?;

    let knots_u = if num_ctrlpts_u == nu_pts {
        average_knots(degree_u, &params_u)?
    } else {
        approx_knots(degree_u, num_ctrlpts_u, &params_u)?
    };
    let knots_v = if num_ctrlpts_v == nv_pts {
        average_knots(degree_v, &params_v)?
    } else {
        approx_knots(degree_v, num_ctrlpts_v, &params_v)?
    };

    let r_buf = solve_lsq_axis_multi_rhs(
        &params_u,
        &knots_u,
        degree_u,
        num_ctrlpts_u,
        &norm.points,
        nv_pts * dim,
        options.pin_endpoints,
        options.smoothing_lambda,
    )?;
    let r_transposed = transpose_uv(&r_buf, num_ctrlpts_u, nv_pts, dim);
    let p_transposed = solve_lsq_axis_multi_rhs(
        &params_v,
        &knots_v,
        degree_v,
        num_ctrlpts_v,
        &r_transposed,
        num_ctrlpts_u * dim,
        options.pin_endpoints,
        options.smoothing_lambda,
    ).map_err(NurbsError::on_v_axis)?;
    let mut ctrlpts = transpose_uv(&p_transposed, num_ctrlpts_v, num_ctrlpts_u, dim);
    norm.unscale_lsq_surface(
        &mut ctrlpts,
        grid,
        num_ctrlpts_v,
        nv_pts,
        [[options.pin_endpoints; 2]; 2],
    );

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
    let (max_error, rms_error) = compute_surface_eval_errors(&surface, &params_u, &params_v, grid)?;

    Ok(SurfaceFitResult {
        surface,
        max_error,
        rms_error,
    })
}

#[cfg(test)]
#[test]
fn validation_197_smoothing_transition() {
    let params = [0.0, 0.25, 0.5, 0.75, 1.0];
    let knots = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let rhs: Vec<_> = params
        .iter()
        .flat_map(|&u| {
            let x = u - 0.5;
            [1.0 + 3.0 * x + 4.0 * x * x, -2.0 + 2.0 * x - 3.0 * x * x]
        })
        .collect();
    for lambda in [
        1e6_f64.next_down(),
        1e6,
        1e6_f64.next_up(),
        1e12_f64.next_down(),
        1e12,
        1e12_f64.next_up(),
    ] {
        for pin in [false, true] {
            let result =
                solve_lsq_axis_multi_rhs(&params, &knots, 2, 3, &rhs, 2, pin, lambda).unwrap();
            for (d, (offset, slope, curvature)) in
                [(1.0, 3.0, 4.0), (-2.0, 2.0, -3.0)].into_iter().enumerate()
            {
                // In x=u-1/2, the unpinned modes 1, x and x²-E[x²]
                // are orthogonal on this sample grid. For pinned endpoints
                // the sole free mode is x²-1/4. Both have penalty 4*lambda.
                let center = if pin { 0.25 } else { 0.125 };
                let ss: f64 = params
                    .iter()
                    .map(|&u| ((u - 0.5_f64).powi(2) - center).powi(2))
                    .sum();
                let quad = curvature * ss / (ss + 4.0 * lambda);
                for (j, x) in [-0.5, 0.0, 0.5].into_iter().enumerate() {
                    let square = if j == 1 { -0.25 } else { 0.25 };
                    let expected =
                        offset + slope * x + curvature * center + quad * (square - center);
                    let err = (result[j * 2 + d] - expected).abs();
                    assert!(
                        err < 1e-8,
                        "lambda={lambda:?}, pin={pin}, d={d}, j={j}: {err:e}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn validation_197_linear_axis_ignores_zero_fairness() {
    let params = [0.0, 0.125, 0.375, 0.625, 0.875, 1.0];
    let knots = [0.0, 0.0, 0.375, 0.75, 1.0, 1.0];
    let rhs = [
        1.0, -3.0, 2.0, 7.0, -1.0, 5.0, 4.0, -2.0, 0.0, -5.0, 3.0, 0.0,
    ];
    for pin in [false, true] {
        let unsmoothed =
            solve_lsq_axis_multi_rhs(&params, &knots, 1, 4, &rhs, 2, pin, 0.0).unwrap();
        for lambda in [1e6, 1e12, f64::MAX] {
            let fit =
                solve_lsq_axis_multi_rhs(&params, &knots, 1, 4, &rhs, 2, pin, lambda).unwrap();
            assert_eq!(fit, unsmoothed, "pin={pin} lambda={lambda}");
        }
    }
}

#[cfg(test)]
#[test]
fn validation_197_multispan_smoothing_transition() {
    let params = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0];
    let knots = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0];
    let xs: Vec<_> = params.iter().map(|&u| u - 0.5_f64).collect();
    let mean_x2 = xs.iter().map(|x| x * x).sum::<f64>() / xs.len() as f64;
    let odd_projection =
        xs.iter().map(|x| x * x * x.abs()).sum::<f64>() / (mean_x2 * xs.len() as f64);
    // Four orthogonal data modes. Both nonaffine modes have integral
    // squared second derivative 4, and their cross integral vanishes.
    let even = |x: f64| x * x - mean_x2;
    let odd = |x: f64| x * x.abs() - odd_projection * x;
    let even_ss: f64 = xs.iter().map(|&x| even(x).powi(2)).sum();
    let odd_ss: f64 = xs.iter().map(|&x| odd(x).powi(2)).sum();
    let rhs: Vec<_> = xs
        .iter()
        .flat_map(|&x| {
            [
                1.0 + 3.0 * x + 4.0 * even(x) + 6.0 * odd(x),
                -2.0 + 2.0 * x - 3.0 * even(x) - 2.0 * odd(x),
            ]
        })
        .collect();
    for lambda in [1e6_f64.next_down(), 1e6, 1e6_f64.next_up()] {
        let result =
            solve_lsq_axis_multi_rhs(&params, &knots, 2, 4, &rhs, 2, false, lambda).unwrap();
        for (d, (a, b, c, e)) in [(1.0, 3.0, 4.0, 6.0), (-2.0, 2.0, -3.0, -2.0)]
            .into_iter()
            .enumerate()
        {
            let c = c * even_ss / (even_ss + 4.0 * lambda);
            let e = e * odd_ss / (odd_ss + 4.0 * lambda);
            let value = |x| a + b * x + c * even(x) + e * odd(x);
            let derivative = |x: f64| b + 2.0 * c * x + e * (2.0 * x.abs() - odd_projection);
            // Endpoints and endpoint derivatives specify this C1 quadratic spline.
            let expected = [
                value(-0.5),
                value(-0.5) + derivative(-0.5) / 4.0,
                value(0.5) - derivative(0.5) / 4.0,
                value(0.5),
            ];
            for (i, want) in expected.into_iter().enumerate() {
                let err = (result[i * 2 + d] - want).abs();
                assert!(
                    err < 2e-8,
                    "lambda={lambda:?}, control={i}, channel={d}: {err:e}"
                );
            }
        }
    }
}
