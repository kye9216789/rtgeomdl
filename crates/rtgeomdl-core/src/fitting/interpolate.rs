use crate::basis::{basis_funs_into, ders_basis_funs_into, find_span};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::fitting::normalize_data;
use crate::knot::{average_knots, average_knots_with_end_ders};
use crate::linalg::{
    check_schoenberg_whitney, collocation_banded, solve_cyclic_banded, solve_tridiagonal, BandedLu,
    BandedMatrix, BandedPivLu,
};
use crate::param::{parameterize_closed_points, parameterize_points, ParamMethod};

fn validate_strict_params(params: &[f64], expected_len: usize) -> Result<(), NurbsError> {
    if params.len() != expected_len {
        return Err(NurbsError::OutputBufferMismatch {
            expected: expected_len,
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
        if idx > 0 && u <= params[idx - 1] {
            return Err(NurbsError::InvalidParameters {
                reason: "parameters must be strictly increasing",
            });
        }
    }
    Ok(())
}

pub fn interpolate_multi(
    params: &[f64],
    knots: &[f64],
    degree: usize,
    rhs: &[f64],
    num_rhs: usize,
) -> Result<Vec<f64>, NurbsError> {
    let num_ctrlpts = params.len();
    if num_ctrlpts == 0 {
        return Err(NurbsError::EmptyControlPoints);
    }
    if degree == 0 || degree >= num_ctrlpts {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts,
        });
    }
    if num_rhs == 0 {
        return Err(NurbsError::InvalidDimension { dim: 0 });
    }
    if rhs.len() != num_ctrlpts * num_rhs {
        return Err(NurbsError::OutputBufferMismatch {
            expected: num_ctrlpts * num_rhs,
            actual: rhs.len(),
        });
    }
    validate_strict_params(params, num_ctrlpts)?;
    check_schoenberg_whitney(params, knots, degree, num_ctrlpts)?;
    let mat = collocation_banded(params, knots, degree, num_ctrlpts)?;
    match BandedLu::factor(&mat) {
        Ok(lu) => lu.solve_multi(rhs, num_rhs),
        Err(_) => BandedPivLu::factor(&mat)?.solve_multi(rhs, num_rhs),
    }
}

fn interpolate_periodic_curve(
    points: &[f64],
    dim: usize,
    degree: usize,
    method: ParamMethod,
) -> Result<NurbsCurve, NurbsError> {
    let norm = normalize_data(points, dim)?;
    let raw_count = norm.points.len() / dim;
    if raw_count < 3 {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts: raw_count,
        });
    }

    let first = &norm.points[0..dim];
    let last = &norm.points[(raw_count - 1) * dim..raw_count * dim];
    let close_dist_sq: f64 = first
        .iter()
        .zip(last.iter())
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum();
    let unique_count = if close_dist_sq <= 1e-24 {
        raw_count - 1
    } else {
        raw_count
    };
    if unique_count <= degree || unique_count < 3 {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts: unique_count,
        });
    }

    let unique_pts = &norm.points[0..unique_count * dim];
    let params = parameterize_closed_points(unique_pts, dim, method)?;

    let base_knots: Vec<f64> = if degree % 2 == 1 {
        let mut bk = Vec::with_capacity(unique_count + 1);
        bk.extend_from_slice(&params);
        bk.push(1.0);
        bk
    } else {
        let mut bk = Vec::with_capacity(unique_count + 1);
        let t0 = 0.5 * (params[unique_count - 1] - 1.0);
        bk.push(t0);
        for k in 1..unique_count {
            bk.push(0.5 * (params[k - 1] + params[k]));
        }
        bk.push(t0 + 1.0);
        bk
    };

    let total_ctrlpts = unique_count + degree;
    let m = total_ctrlpts + degree + 1;
    let mut knots = vec![0.0_f64; m];
    for (k, &uk) in base_knots.iter().enumerate() {
        knots[degree + k] = uk;
    }
    for j in 1..=degree {
        let src_left = unique_count - j;
        knots[degree - j] = base_knots[src_left] - 1.0;
        knots[degree + unique_count + j] = base_knots[j] + 1.0;
    }

    let shift = degree / 2;
    let kl = shift;
    let ku = degree - shift;
    let mut band = BandedMatrix::new(unique_count, kl, ku);
    let mut wrapped: Vec<(usize, usize, f64)> = Vec::new();
    let mut basis = vec![0.0_f64; degree + 1];
    let mut left = vec![0.0_f64; degree + 1];
    let mut right = vec![0.0_f64; degree + 1];
    let n_total = total_ctrlpts - 1;
    for (row, &u) in params.iter().enumerate() {
        let span = find_span(n_total, degree, u, &knots)?;
        basis_funs_into(span, u, degree, &knots, &mut basis, &mut left, &mut right)?;
        let col_start = span - degree;
        for (j, &val) in basis.iter().enumerate() {
            if val == 0.0 {
                continue;
            }
            let col = (col_start + j) % unique_count;
            let p_col = (col + unique_count - shift) % unique_count;
            if p_col <= row + ku && row <= p_col + kl {
                let cur = band.get(row, p_col);
                band.set(row, p_col, cur + val)?;
            } else {
                wrapped.push((row, p_col, val));
            }
        }
    }

    let shifted = solve_cyclic_banded(&band, &wrapped, unique_pts, dim)?;
    let mut unique_ctrlpts = vec![0.0_f64; unique_count * dim];
    for p_col in 0..unique_count {
        let col = (p_col + shift) % unique_count;
        unique_ctrlpts[col * dim..(col + 1) * dim]
            .copy_from_slice(&shifted[p_col * dim..(p_col + 1) * dim]);
    }
    norm.unscale_ctrlpts(&mut unique_ctrlpts);

    let mut wrapped_ctrlpts = Vec::with_capacity(total_ctrlpts * dim);
    wrapped_ctrlpts.extend_from_slice(&unique_ctrlpts);
    wrapped_ctrlpts.extend_from_slice(&unique_ctrlpts[0..degree * dim]);

    NurbsCurve::new(degree, dim, wrapped_ctrlpts, knots, None)
}

pub fn interpolate_curve(
    points: &[f64],
    dim: usize,
    degree: usize,
    method: ParamMethod,
    periodic: bool,
    custom_params: Option<&[f64]>,
    custom_knots: Option<&[f64]>,
) -> Result<NurbsCurve, NurbsError> {
    if periodic {
        if custom_params.is_some() || custom_knots.is_some() {
            return Err(NurbsError::InvalidParameters {
                reason:
                    "custom_params and custom_knots are not supported for periodic interpolation",
            });
        }
        return interpolate_periodic_curve(points, dim, degree, method);
    }

    let norm = normalize_data(points, dim)?;
    let num_pts = norm.points.len() / dim;
    if degree == 0 || degree >= num_pts {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts: num_pts,
        });
    }

    let params = match custom_params {
        Some(p) => {
            validate_strict_params(p, num_pts)?;
            p.to_vec()
        }
        None => parameterize_points(points, dim, method)?,
    };

    let knots = match custom_knots {
        Some(kv) => kv.to_vec(),
        None => average_knots(degree, &params)?,
    };

    let mut ctrlpts = interpolate_multi(&params, &knots, degree, &norm.points, dim)?;
    norm.unscale_ctrlpts(&mut ctrlpts);

    NurbsCurve::new(degree, dim, ctrlpts, knots, None)
}

pub fn interpolate_cubic_with_tangents(
    points: &[f64],
    dim: usize,
    d0: &[f64],
    dn: &[f64],
    method: ParamMethod,
    custom_params: Option<&[f64]>,
) -> Result<NurbsCurve, NurbsError> {
    let norm = normalize_data(points, dim)?;
    let num_pts = norm.points.len() / dim;
    if num_pts < 2 {
        return Err(NurbsError::InvalidDegree {
            degree: 3,
            num_ctrlpts: num_pts,
        });
    }
    let d0_norm = norm.scale_vector(d0)?;
    let dn_norm = norm.scale_vector(dn)?;

    let params = match custom_params {
        Some(p) => {
            validate_strict_params(p, num_pts)?;
            p.to_vec()
        }
        None => parameterize_points(points, dim, method)?,
    };

    let n = num_pts - 1;
    let num_ctrlpts = num_pts + 2;
    let mut knots = Vec::with_capacity(num_ctrlpts + 4);
    knots.extend(std::iter::repeat_n(params[0], 3));
    knots.extend_from_slice(&params);
    knots.extend(std::iter::repeat_n(params[n], 3));

    let mut ctrlpts = vec![0.0_f64; num_ctrlpts * dim];
    ctrlpts[0..dim].copy_from_slice(&norm.points[0..dim]);
    ctrlpts[(num_ctrlpts - 1) * dim..num_ctrlpts * dim]
        .copy_from_slice(&norm.points[n * dim..(n + 1) * dim]);

    let s0 = (knots[4] - knots[3]) / 3.0;
    let sn = (knots[n + 3] - knots[n + 2]) / 3.0;
    for d in 0..dim {
        ctrlpts[dim + d] = norm.points[d] + s0 * d0_norm[d];
        ctrlpts[(num_ctrlpts - 2) * dim + d] = norm.points[n * dim + d] - sn * dn_norm[d];
    }

    if n == 2 {
        let mut basis = [0.0_f64; 4];
        let mut left = [0.0_f64; 4];
        let mut right = [0.0_f64; 4];
        basis_funs_into(4, params[1], 3, &knots, &mut basis, &mut left, &mut right)?;
        let inv_n2 = 1.0 / basis[1];
        for d in 0..dim {
            let rhs_d = norm.points[dim + d]
                - basis[0] * ctrlpts[dim + d]
                - basis[2] * ctrlpts[3 * dim + d];
            ctrlpts[2 * dim + d] = rhs_d * inv_n2;
        }
    } else if n >= 3 {
        let num_unknowns = n - 1;
        let mut sub = vec![0.0_f64; num_unknowns - 1];
        let mut diag = vec![0.0_f64; num_unknowns];
        let mut sup = vec![0.0_f64; num_unknowns - 1];
        let mut rhs = vec![0.0_f64; num_unknowns * dim];
        let mut basis = [0.0_f64; 4];
        let mut left = [0.0_f64; 4];
        let mut right = [0.0_f64; 4];

        for r in 0..num_unknowns {
            let k = r + 1;
            let span = k + 3;
            basis_funs_into(
                span, params[k], 3, &knots, &mut basis, &mut left, &mut right,
            )?;
            let a_k = basis[0];
            let b_k = basis[1];
            let c_k = basis[2];
            diag[r] = b_k;
            if r > 0 {
                sub[r - 1] = a_k;
            }
            if r + 1 < num_unknowns {
                sup[r] = c_k;
            }
            for d in 0..dim {
                let mut val = norm.points[k * dim + d];
                if r == 0 {
                    val -= a_k * ctrlpts[dim + d];
                }
                if r + 1 == num_unknowns {
                    val -= c_k * ctrlpts[(num_ctrlpts - 2) * dim + d];
                }
                rhs[r * dim + d] = val;
            }
        }

        let sol = solve_tridiagonal(&sub, &diag, &sup, &rhs, dim)?;
        ctrlpts[2 * dim..(2 + num_unknowns) * dim].copy_from_slice(&sol);
    }

    norm.unscale_ctrlpts(&mut ctrlpts);
    NurbsCurve::new(3, dim, ctrlpts, knots, None)
}

pub fn interpolate_curve_end_derivs(
    points: &[f64],
    dim: usize,
    degree: usize,
    d0: &[f64],
    dn: &[f64],
    method: ParamMethod,
    custom_params: Option<&[f64]>,
) -> Result<NurbsCurve, NurbsError> {
    let norm = normalize_data(points, dim)?;
    let num_pts = norm.points.len() / dim;
    let num_ctrlpts = num_pts + 2;
    if degree < 2 || degree >= num_ctrlpts {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts,
        });
    }
    let d0_norm = norm.scale_vector(d0)?;
    let dn_norm = norm.scale_vector(dn)?;

    let params = match custom_params {
        Some(p) => {
            validate_strict_params(p, num_pts)?;
            p.to_vec()
        }
        None => parameterize_points(points, dim, method)?,
    };

    let n = num_pts - 1;
    let knots = average_knots_with_end_ders(degree, &params)?;

    let mut mat = BandedMatrix::new(num_ctrlpts, degree + 1, degree + 1);
    let mut rhs = vec![0.0_f64; num_ctrlpts * dim];
    let mut basis = vec![0.0_f64; degree + 1];
    let mut left = vec![0.0_f64; degree + 1];
    let mut right = vec![0.0_f64; degree + 1];
    let mut ders = vec![0.0_f64; 2 * (degree + 1)];

    mat.set(0, 0, 1.0)?;
    rhs[0..dim].copy_from_slice(&norm.points[0..dim]);

    ders_basis_funs_into(degree, params[0], degree, 1, &knots, &mut ders)?;
    for j in 0..=degree {
        let v = ders[(degree + 1) + j];
        if v != 0.0 {
            mat.set(1, j, v)?;
        }
    }
    rhs[dim..2 * dim].copy_from_slice(&d0_norm);

    let last_ctrl = num_ctrlpts - 1;
    for k in 1..n {
        let span = find_span(last_ctrl, degree, params[k], &knots)?;
        basis_funs_into(
            span, params[k], degree, &knots, &mut basis, &mut left, &mut right,
        )?;
        let col_start = span - degree;
        for (j, &val) in basis.iter().enumerate() {
            mat.set(k + 1, col_start + j, val)?;
        }
        rhs[(k + 1) * dim..(k + 2) * dim].copy_from_slice(&norm.points[k * dim..(k + 1) * dim]);
    }

    let end_span = find_span(last_ctrl, degree, params[n], &knots)?;
    ders_basis_funs_into(end_span, params[n], degree, 1, &knots, &mut ders)?;
    let end_col_start = end_span - degree;
    for j in 0..=degree {
        let v = ders[(degree + 1) + j];
        if v != 0.0 {
            mat.set(num_ctrlpts - 2, end_col_start + j, v)?;
        }
    }
    rhs[(num_ctrlpts - 2) * dim..(num_ctrlpts - 1) * dim].copy_from_slice(&dn_norm);

    mat.set(last_ctrl, last_ctrl, 1.0)?;
    rhs[last_ctrl * dim..num_ctrlpts * dim].copy_from_slice(&norm.points[n * dim..(n + 1) * dim]);

    let mut ctrlpts = BandedPivLu::factor(&mat)?.solve_multi(&rhs, dim)?;
    norm.unscale_ctrlpts(&mut ctrlpts);

    NurbsCurve::new(degree, dim, ctrlpts, knots, None)
}

pub fn interpolate_curve_hermite(
    points: &[f64],
    dim: usize,
    derivs: &[f64],
    degree: usize,
    method: ParamMethod,
    custom_params: Option<&[f64]>,
) -> Result<NurbsCurve, NurbsError> {
    let norm = normalize_data(points, dim)?;
    let num_pts = norm.points.len() / dim;
    if num_pts < 2 {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts: num_pts,
        });
    }
    if derivs.len() != points.len() {
        return Err(NurbsError::OutputBufferMismatch {
            expected: points.len(),
            actual: derivs.len(),
        });
    }
    if degree != 2 && degree != 3 {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts: 2 * num_pts,
        });
    }

    let mut derivs_norm = Vec::with_capacity(derivs.len());
    for chunk in derivs.chunks_exact(dim) {
        derivs_norm.extend_from_slice(&norm.scale_vector(chunk)?);
    }

    let params = match custom_params {
        Some(p) => {
            validate_strict_params(p, num_pts)?;
            p.to_vec()
        }
        None => parameterize_points(points, dim, method)?,
    };

    let n = num_pts - 1;
    let num_ctrlpts = 2 * num_pts;
    let mut knots = Vec::with_capacity(num_ctrlpts + degree + 1);
    knots.extend(std::iter::repeat_n(params[0], degree + 1));
    if degree == 3 {
        for &u in &params[1..n] {
            knots.push(u);
            knots.push(u);
        }
    } else {
        for k in 0..n {
            knots.push(0.5 * (params[k] + params[k + 1]));
            if k + 1 < n {
                knots.push(params[k + 1]);
            }
        }
    }
    knots.extend(std::iter::repeat_n(params[n], degree + 1));

    let bw = degree + 2;
    let mut mat = BandedMatrix::new(num_ctrlpts, bw, bw);
    let mut rhs = vec![0.0_f64; num_ctrlpts * dim];
    let mut ders = vec![0.0_f64; 2 * (degree + 1)];
    let last_ctrl = num_ctrlpts - 1;

    for (k, &u) in params.iter().enumerate() {
        let span = find_span(last_ctrl, degree, u, &knots)?;
        ders_basis_funs_into(span, u, degree, 1, &knots, &mut ders)?;
        let col_start = span - degree;
        let row_p = 2 * k;
        let row_d = 2 * k + 1;
        for j in 0..=degree {
            let n0 = ders[j];
            let n1 = ders[(degree + 1) + j];
            if n0 != 0.0 {
                mat.set(row_p, col_start + j, n0)?;
            }
            if n1 != 0.0 {
                mat.set(row_d, col_start + j, n1)?;
            }
        }
        rhs[row_p * dim..(row_p + 1) * dim].copy_from_slice(&norm.points[k * dim..(k + 1) * dim]);
        rhs[row_d * dim..(row_d + 1) * dim].copy_from_slice(&derivs_norm[k * dim..(k + 1) * dim]);
    }

    let mut ctrlpts = BandedPivLu::factor(&mat)?.solve_multi(&rhs, dim)?;
    norm.unscale_ctrlpts(&mut ctrlpts);

    NurbsCurve::new(degree, dim, ctrlpts, knots, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::knot::generate_uniform;

    #[test]
    fn test_a9_1_example_9_1_periodic_and_errors() {
        let pts = [0.0, 0.0, 3.0, 4.0, -1.0, 4.0, -4.0, 0.0, -4.0, -3.0];
        let crv =
            interpolate_curve(&pts, 2, 3, ParamMethod::ChordLength, false, None, None).unwrap();
        let params = parameterize_points(&pts, 2, ParamMethod::ChordLength).unwrap();
        assert!((crv.knots()[4] - 28.0 / 51.0).abs() < 1e-14);
        for (k, &u) in params.iter().enumerate() {
            let eval = crv.eval(u).unwrap();
            assert!((eval[0] - pts[2 * k]).abs() < 1e-12);
            assert!((eval[1] - pts[2 * k + 1]).abs() < 1e-12);
        }

        let bez_pts = [0.0, 0.0, 1.0, 2.0, 2.0, -1.0, 3.0, 1.0];
        let bez =
            interpolate_curve(&bez_pts, 2, 3, ParamMethod::ChordLength, false, None, None).unwrap();
        assert_eq!(bez.num_ctrlpts(), 4);

        let dup_pts = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 0.0];
        assert!(matches!(
            interpolate_curve(&dup_pts, 2, 2, ParamMethod::ChordLength, false, None, None),
            Err(NurbsError::DuplicatePoints { .. })
        ));

        let pts6 = [0.0, 0.0, 1.0, 1.0, 2.0, 0.0, 3.0, 2.0, 4.0, 1.0, 5.0, 0.0];
        let bad_knots = vec![0.0, 0.0, 0.0, 0.0, 0.1, 0.2, 1.0, 1.0, 1.0, 1.0];
        assert!(matches!(
            interpolate_curve(
                &pts6,
                2,
                3,
                ParamMethod::ChordLength,
                false,
                Some(&[0.0, 0.5, 0.6, 0.7, 0.8, 1.0]),
                Some(&bad_knots),
            ),
            Err(NurbsError::SchoenbergWhitney { index: 1 })
        ));

        let ring: Vec<f64> = (0..6)
            .flat_map(|i| {
                let ang = 2.0 * std::f64::consts::PI * (i as f64 / 6.0);
                [ang.cos() * 2.0, ang.sin() * 1.5]
            })
            .collect();
        for p in [2usize, 3] {
            let per =
                interpolate_curve(&ring, 2, p, ParamMethod::ChordLength, true, None, None).unwrap();
            assert!(per.is_periodic(1e-11));
            let per_params =
                parameterize_closed_points(&ring, 2, ParamMethod::ChordLength).unwrap();
            for k in 0..6 {
                let ev = per.eval(per_params[k]).unwrap();
                assert!((ev[0] - ring[2 * k]).abs() < 1e-11, "p={p}, k={k}");
                assert!((ev[1] - ring[2 * k + 1]).abs() < 1e-11, "p={p}, k={k}");
            }
        }
    }

    #[test]
    fn test_a9_2_end_derivs_and_hermite_exact_reproduction() {
        let base_pts = [0.0, 0.0, 1.0, 2.5, 2.2, -0.8, 3.8, 1.6, 5.0, 0.2, 6.4, 2.1];
        let params = [0.0, 0.12, 0.15, 0.61, 0.94, 1.0];
        let d0 = [1.5, 4.0];
        let dn = [2.0, -1.5];

        let c_tri = interpolate_cubic_with_tangents(
            &base_pts,
            2,
            &d0,
            &dn,
            ParamMethod::ChordLength,
            Some(&params),
        )
        .unwrap();
        for (k, &u) in params.iter().enumerate() {
            let ev = c_tri.eval(u).unwrap();
            assert!((ev[0] - base_pts[2 * k]).abs() < 1e-11);
            assert!((ev[1] - base_pts[2 * k + 1]).abs() < 1e-11);
        }
        let d_start = c_tri.eval_ders(0.0, 1).unwrap();
        let d_end = c_tri.eval_ders(1.0, 1).unwrap();
        assert!((d_start[2] - d0[0]).abs() < 1e-11);
        assert!((d_start[3] - d0[1]).abs() < 1e-11);
        assert!((d_end[2] - dn[0]).abs() < 1e-11);
        assert!((d_end[3] - dn[1]).abs() < 1e-11);

        let two_pts = [0.0, 0.0, 3.0, 1.0];
        let c_two =
            interpolate_cubic_with_tangents(&two_pts, 2, &d0, &dn, ParamMethod::ChordLength, None)
                .unwrap();
        assert_eq!(c_two.num_ctrlpts(), 4);
        assert!((c_two.eval_ders(0.0, 1).unwrap()[2] - d0[0]).abs() < 1e-12);
        assert!((c_two.eval_ders(1.0, 1).unwrap()[3] - dn[1]).abs() < 1e-12);

        for p in 2..=5 {
            let c_end = interpolate_curve_end_derivs(
                &base_pts,
                2,
                p,
                &d0,
                &dn,
                ParamMethod::ChordLength,
                Some(&params),
            )
            .unwrap();
            for (k, &u) in params.iter().enumerate() {
                let ev = c_end.eval(u).unwrap();
                assert!((ev[0] - base_pts[2 * k]).abs() < 1e-10, "p={p}, k={k}");
                assert!((ev[1] - base_pts[2 * k + 1]).abs() < 1e-10, "p={p}, k={k}");
            }
            let ds = c_end.eval_ders(0.0, 1).unwrap();
            let de = c_end.eval_ders(1.0, 1).unwrap();
            assert!((ds[2] - d0[0]).abs() < 1e-10 && (ds[3] - d0[1]).abs() < 1e-10);
            assert!((de[2] - dn[0]).abs() < 1e-10 && (de[3] - dn[1]).abs() < 1e-10);
        }

        let derivs = [0.0, 0.0, 1.0, 0.5, 1.2, -0.7, 0.8, 1.1, 1.4, -0.4, 0.9, 1.8];
        for p in [2usize, 3] {
            let ch = interpolate_curve_hermite(
                &base_pts,
                2,
                &derivs,
                p,
                ParamMethod::ChordLength,
                Some(&params),
            )
            .unwrap();
            for (k, &u) in params.iter().enumerate() {
                let ev = ch.eval_ders(u, 1).unwrap();
                assert!((ev[0] - base_pts[2 * k]).abs() < 1e-10, "p={p}, k={k}");
                assert!((ev[1] - base_pts[2 * k + 1]).abs() < 1e-10, "p={p}, k={k}");
                assert!((ev[2] - derivs[2 * k]).abs() < 1e-10, "p={p}, k={k}");
                assert!((ev[3] - derivs[2 * k + 1]).abs() < 1e-10, "p={p}, k={k}");
            }
        }

        let kv = generate_uniform(3, 6).unwrap();
        let ref_crv = NurbsCurve::new(3, 2, base_pts.to_vec(), kv, None).unwrap();
        let sample_u = [0.0, 0.25, 0.5, 0.75, 1.0];
        let mut s_pts = Vec::new();
        for &u in &sample_u {
            s_pts.extend_from_slice(&ref_crv.eval(u).unwrap());
        }
        let d_0 = &ref_crv.eval_ders(0.0, 1).unwrap()[2..4];
        let d_1 = &ref_crv.eval_ders(1.0, 1).unwrap()[2..4];
        let repro = interpolate_curve_end_derivs(
            &s_pts,
            2,
            3,
            d_0,
            d_1,
            ParamMethod::ChordLength,
            Some(&sample_u),
        )
        .unwrap();
        assert!((repro.eval(0.5).unwrap()[0] - ref_crv.eval(0.5).unwrap()[0]).abs() < 1e-11);
    }
}
