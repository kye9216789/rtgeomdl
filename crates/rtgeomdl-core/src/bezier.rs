use crate::error::NurbsError;

const STACK_DEGREE_LIMIT: usize = 16;

const BINOMIAL_17: [[f64; 17]; 17] = {
    let mut table = [[0.0_f64; 17]; 17];
    let mut n = 0usize;
    while n <= 16 {
        table[n][0] = 1.0;
        table[n][n] = 1.0;
        let mut k = 1usize;
        while k < n {
            table[n][k] = table[n - 1][k - 1] + table[n - 1][k];
            k += 1;
        }
        n += 1;
    }
    table
};

#[inline]
pub fn binomial(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    if n <= 16 {
        return BINOMIAL_17[n][k];
    }
    let k_eff = k.min(n - k);
    let mut result = 1.0_f64;
    for i in 1..=k_eff {
        let num = (n - k_eff + i) as f64;
        let den = i as f64;
        if result > 1e300 {
            result = (result / den) * num;
        } else {
            result = result * num / den;
        }
    }
    result
}

pub fn horner1_into(coeffs: &[f64], dim: usize, u: f64, out: &mut [f64]) -> Result<(), NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if coeffs.is_empty() {
        return Err(NurbsError::EmptyControlPoints);
    }
    if coeffs.len() % dim != 0 {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: coeffs.len(),
        });
    }
    if !u.is_finite() {
        return Err(NurbsError::NonFiniteValue {
            context: "u",
            index: 0,
            value: u,
        });
    }
    if out.len() != dim {
        return Err(NurbsError::OutputBufferMismatch {
            expected: dim,
            actual: out.len(),
        });
    }

    let n = coeffs.len() / dim - 1;
    let last_offset = n * dim;
    out.copy_from_slice(&coeffs[last_offset..last_offset + dim]);
    for i in (0..n).rev() {
        let base = i * dim;
        for d in 0..dim {
            out[d] = out[d] * u + coeffs[base + d];
        }
    }
    Ok(())
}

pub fn horner1(coeffs: &[f64], dim: usize, u: f64) -> Result<Vec<f64>, NurbsError> {
    let mut out = vec![0.0; dim];
    horner1_into(coeffs, dim, u, &mut out)?;
    Ok(out)
}

pub fn bernstein(i: usize, n: usize, u: f64) -> Result<f64, NurbsError> {
    if i > n {
        return Err(NurbsError::InvalidBasisIndex {
            index: i,
            max_index: n,
        });
    }
    if !u.is_finite() {
        return Err(NurbsError::NonFiniteValue {
            context: "u",
            index: 0,
            value: u,
        });
    }

    let u1 = 1.0 - u;
    if n <= STACK_DEGREE_LIMIT {
        let mut temp = [0.0_f64; STACK_DEGREE_LIMIT + 1];
        temp[n - i] = 1.0;
        for k in 1..=n {
            for j in (k..=n).rev() {
                temp[j] = u1 * temp[j] + u * temp[j - 1];
            }
        }
        Ok(temp[n])
    } else {
        let mut temp = vec![0.0_f64; n + 1];
        temp[n - i] = 1.0;
        for k in 1..=n {
            for j in (k..=n).rev() {
                temp[j] = u1 * temp[j] + u * temp[j - 1];
            }
        }
        Ok(temp[n])
    }
}

pub fn all_bernstein_into(n: usize, u: f64, out: &mut [f64]) -> Result<(), NurbsError> {
    if !u.is_finite() {
        return Err(NurbsError::NonFiniteValue {
            context: "u",
            index: 0,
            value: u,
        });
    }
    if out.len() != n + 1 {
        return Err(NurbsError::OutputBufferMismatch {
            expected: n + 1,
            actual: out.len(),
        });
    }

    out[0] = 1.0;
    let u1 = 1.0 - u;
    for j in 1..=n {
        let mut saved = 0.0;
        for slot in out.iter_mut().take(j) {
            let temp = *slot;
            *slot = saved + u1 * temp;
            saved = u * temp;
        }
        out[j] = saved;
    }
    Ok(())
}

pub fn all_bernstein(n: usize, u: f64) -> Result<Vec<f64>, NurbsError> {
    let mut out = vec![0.0; n + 1];
    all_bernstein_into(n, u, &mut out)?;
    Ok(out)
}

pub fn point_on_bezier_curve_into(
    ctrlpts: &[f64],
    dim: usize,
    u: f64,
    out: &mut [f64],
) -> Result<(), NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if ctrlpts.is_empty() {
        return Err(NurbsError::EmptyControlPoints);
    }
    if ctrlpts.len() % dim != 0 {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: ctrlpts.len(),
        });
    }
    if out.len() != dim {
        return Err(NurbsError::OutputBufferMismatch {
            expected: dim,
            actual: out.len(),
        });
    }

    let num_pts = ctrlpts.len() / dim;
    let n = num_pts - 1;
    out.fill(0.0);

    if n <= STACK_DEGREE_LIMIT {
        let mut b = [0.0_f64; STACK_DEGREE_LIMIT + 1];
        all_bernstein_into(n, u, &mut b[..=n])?;
        for (i, &bi) in b[..=n].iter().enumerate() {
            let base = i * dim;
            for d in 0..dim {
                out[d] += bi * ctrlpts[base + d];
            }
        }
    } else {
        let b = all_bernstein(n, u)?;
        for (i, &bi) in b.iter().enumerate() {
            let base = i * dim;
            for d in 0..dim {
                out[d] += bi * ctrlpts[base + d];
            }
        }
    }
    Ok(())
}

pub fn point_on_bezier_curve(ctrlpts: &[f64], dim: usize, u: f64) -> Result<Vec<f64>, NurbsError> {
    let mut out = vec![0.0; dim];
    point_on_bezier_curve_into(ctrlpts, dim, u, &mut out)?;
    Ok(out)
}

pub fn de_casteljau1_into(
    ctrlpts: &[f64],
    dim: usize,
    u: f64,
    out: &mut [f64],
) -> Result<(), NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if ctrlpts.is_empty() {
        return Err(NurbsError::EmptyControlPoints);
    }
    if ctrlpts.len() % dim != 0 {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: ctrlpts.len(),
        });
    }
    if !u.is_finite() {
        return Err(NurbsError::NonFiniteValue {
            context: "u",
            index: 0,
            value: u,
        });
    }
    if out.len() != dim {
        return Err(NurbsError::OutputBufferMismatch {
            expected: dim,
            actual: out.len(),
        });
    }

    let num_pts = ctrlpts.len() / dim;
    let n = num_pts - 1;
    let u1 = 1.0 - u;

    let mut q = ctrlpts.to_vec();
    for k in 1..=n {
        for i in 0..=(n - k) {
            let base = i * dim;
            let next = (i + 1) * dim;
            for d in 0..dim {
                q[base + d] = u1 * q[base + d] + u * q[next + d];
            }
        }
    }
    out.copy_from_slice(&q[..dim]);
    Ok(())
}

pub fn de_casteljau1(ctrlpts: &[f64], dim: usize, u: f64) -> Result<Vec<f64>, NurbsError> {
    let mut out = vec![0.0; dim];
    de_casteljau1_into(ctrlpts, dim, u, &mut out)?;
    Ok(out)
}

pub fn horner2(
    coeffs: &[f64],
    nu: usize,
    nv: usize,
    dim: usize,
    u: f64,
    v: f64,
) -> Result<Vec<f64>, NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if nu == 0 || nv == 0 {
        return Err(NurbsError::EmptyControlPoints);
    }
    let expected = nu.checked_mul(nv).and_then(|x| x.checked_mul(dim)).ok_or(
        NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: coeffs.len(),
        },
    )?;
    if coeffs.len() != expected {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: coeffs.len(),
        });
    }

    let row_stride = nv * dim;
    let mut u_coeffs = vec![0.0_f64; nu * dim];
    for i in 0..nu {
        let row = &coeffs[i * row_stride..(i + 1) * row_stride];
        horner1_into(row, dim, v, &mut u_coeffs[i * dim..(i + 1) * dim])?;
    }
    horner1(&u_coeffs, dim, u)
}

pub fn de_casteljau2(
    ctrlpts: &[f64],
    nu: usize,
    nv: usize,
    dim: usize,
    u: f64,
    v: f64,
) -> Result<Vec<f64>, NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if nu == 0 || nv == 0 {
        return Err(NurbsError::EmptyControlPoints);
    }
    let expected = nu.checked_mul(nv).and_then(|x| x.checked_mul(dim)).ok_or(
        NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: ctrlpts.len(),
        },
    )?;
    if ctrlpts.len() != expected {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: ctrlpts.len(),
        });
    }

    let row_stride = nv * dim;
    let mut u_ctrlpts = vec![0.0_f64; nu * dim];
    for i in 0..nu {
        let row = &ctrlpts[i * row_stride..(i + 1) * row_stride];
        de_casteljau1_into(row, dim, v, &mut u_ctrlpts[i * dim..(i + 1) * dim])?;
    }
    de_casteljau1(&u_ctrlpts, dim, u)
}

pub fn bezier_to_power_matrix(degree: usize) -> Vec<f64> {
    let n = degree + 1;
    let mut mat = vec![0.0_f64; n * n];
    for i in 0..n {
        let bin_p_i = binomial(degree, i);
        for j in 0..=i {
            let sign = if (i - j) % 2 == 0 { 1.0 } else { -1.0 };
            mat[i * n + j] = sign * bin_p_i * binomial(i, j);
        }
    }
    mat
}

pub fn power_to_bezier_matrix(degree: usize) -> Vec<f64> {
    let n = degree + 1;
    let mut mat = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            mat[i * n + j] = binomial(i, j) / binomial(degree, j);
        }
    }
    mat
}

pub(crate) fn decompose_segments_into(
    pw: &[f64],
    ncomp: usize,
    knots: &[f64],
    degree: usize,
    out_flat: &mut Vec<f64>,
    out_bounds: &mut Vec<(f64, f64)>,
) -> usize {
    let num_ctrlpts = pw.len() / ncomp;
    let n = num_ctrlpts - 1;
    let m = n + degree + 1;
    let seg_len = (degree + 1) * ncomp;
    let mut a = degree;
    let mut b = degree + 1;

    let mut curr = vec![0.0_f64; seg_len];
    curr.copy_from_slice(&pw[..seg_len]);
    let mut next = vec![0.0_f64; seg_len];
    let mut alphas = vec![0.0_f64; degree];

    let start_segs = out_bounds.len();

    while b < m {
        let i_start = b;
        while b < m && knots[b + 1] == knots[b] {
            b += 1;
        }
        let mult = b - i_start + 1;
        let u_a = knots[a];
        let u_b = knots[b];

        if mult < degree {
            let numer = u_b - u_a;
            for j in ((mult + 1)..=degree).rev() {
                let denom = knots[a + j] - u_a;
                alphas[j - mult - 1] = if numer.is_finite() && denom.is_finite() {
                    numer / denom
                } else {
                    (0.5 * u_b - 0.5 * u_a) / (0.5 * knots[a + j] - 0.5 * u_a)
                };
            }
            let r = degree - mult;
            for j in 1..=r {
                let save = r - j;
                let s = mult + j;
                for k in (s..=degree).rev() {
                    let alpha = alphas[k - s];
                    let one_minus = 1.0 - alpha;
                    let dst = k * ncomp;
                    let prev = (k - 1) * ncomp;
                    for c in 0..ncomp {
                        curr[dst + c] = alpha * curr[dst + c] + one_minus * curr[prev + c];
                    }
                }
                if b < m {
                    let next_off = save * ncomp;
                    let last_off = degree * ncomp;
                    next[next_off..next_off + ncomp]
                        .copy_from_slice(&curr[last_off..last_off + ncomp]);
                }
            }
        }

        out_flat.extend_from_slice(&curr);
        out_bounds.push((u_a, u_b));

        if b < m {
            for i in degree.saturating_sub(mult)..=degree {
                let src = (b - degree + i) * ncomp;
                let dst = i * ncomp;
                next[dst..dst + ncomp].copy_from_slice(&pw[src..src + ncomp]);
            }
            std::mem::swap(&mut curr, &mut next);
            a = b;
            b += 1;
        }
    }

    out_bounds.len() - start_segs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_binomial_table_and_dynamic_fallback() {
        assert_eq!(binomial(0, 0), 1.0);
        assert_eq!(binomial(5, 2), 10.0);
        assert_eq!(binomial(5, 6), 0.0);
        assert_eq!(binomial(16, 8), 12_870.0);

        assert!((binomial(20, 10) - 184_756.0).abs() < 1e-9);
        assert!((binomial(30, 15) - 155_117_520.0).abs() < 1e-6);

        for n in 1..=25 {
            for k in 1..n {
                let lhs = binomial(n, k);
                let rhs = binomial(n - 1, k - 1) + binomial(n - 1, k);
                assert!((lhs - rhs).abs() <= 1e-9 * lhs.max(1.0));
            }
        }

        for n in [1024usize, 1025] {
            for k in 505..=520 {
                let c = binomial(n, k);
                assert!(c.is_finite() && c > 0.0);
            }
            let mid = binomial(n, n / 2);
            let prev = binomial(n - 1, n / 2 - 1) + binomial(n - 1, n / 2);
            assert!((mid - prev).abs() <= 1e-12 * mid);
        }
    }

    #[test]
    fn test_horner1_and_horner2_exact_polynomials() {
        let coeffs = [1.0, -1.0, 2.0, 0.0, 3.0, 0.5];
        for &u in &[-2.0, 0.0, 0.25, 1.0, 3.5] {
            let pt = horner1(&coeffs, 2, u).unwrap();
            let ex = 1.0 + 2.0 * u + 3.0 * u * u;
            let ey = -1.0 + 0.5 * u * u;
            assert!((pt[0] - ex).abs() < 1e-13);
            assert!((pt[1] - ey).abs() < 1e-13);
        }

        let surf_coeffs = [1.0, 2.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 5.0];
        for &u in &[0.0, 0.3, 1.0, -0.5] {
            for &v in &[0.0, 0.7, 1.0, 2.0] {
                let pt = horner2(&surf_coeffs, 3, 3, 1, u, v).unwrap();
                let expected = 1.0 + 2.0 * v + 3.0 * u + 4.0 * u * v + 5.0 * u * u * v * v;
                assert!((pt[0] - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_bernstein_and_all_bernstein_identities() {
        for n in [0usize, 1, 3, 7, 20] {
            for &u in &[0.0, 0.17, 0.5, 0.83, 1.0] {
                let all = all_bernstein(n, u).unwrap();
                let sum: f64 = all.iter().sum();
                assert!(
                    (sum - 1.0).abs() < 1e-14,
                    "partition of unity failed for n={n}, u={u}"
                );

                for (i, &bi) in all.iter().enumerate() {
                    let single = bernstein(i, n, u).unwrap();
                    assert!((single - bi).abs() < 1e-14);

                    let sym = bernstein(n - i, n, 1.0 - u).unwrap();
                    assert!((single - sym).abs() < 1e-14);
                }
            }
        }
        assert!(bernstein(4, 3, 0.5).is_err());
    }

    #[test]
    fn test_bezier_curve_and_surface_a1_4_a1_5_a1_7_parity() {
        let ctrlpts = [0.0, 0.0, 0.0, 1.0, 2.0, 0.5, 3.0, 1.5, -1.0, 4.0, 0.0, 2.0];
        for &u in &[0.0, 0.1, 0.37, 0.5, 0.9, 1.0, 1.25] {
            let p_bern = point_on_bezier_curve(&ctrlpts, 3, u).unwrap();
            let p_dc = de_casteljau1(&ctrlpts, 3, u).unwrap();
            for d in 0..3 {
                assert!((p_bern[d] - p_dc[d]).abs() < 1e-14);
            }
        }

        let surf_pts = [
            0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 1.0, 0.0, 1.0, 1.0, 1.0, 1.5, 2.0, 0.0, 0.0, 2.0, 1.0,
            0.5,
        ];

        for &u in &[0.0, 0.25, 0.6, 1.0] {
            for &v in &[0.0, 0.4, 1.0] {
                let s = de_casteljau2(&surf_pts, 3, 2, 3, u, v).unwrap();
                assert!((s[0] - 2.0 * u).abs() < 1e-14);
                assert!((s[1] - v).abs() < 1e-14);
                assert!((s[2] - (2.0 * u * (1.0 - u) + 0.5 * v)).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn test_a6_1_and_a6_2_bezier_power_matrices() {
        assert_eq!(bezier_to_power_matrix(0), vec![1.0]);
        assert_eq!(power_to_bezier_matrix(0), vec![1.0]);
        assert_eq!(bezier_to_power_matrix(1), vec![1.0, 0.0, -1.0, 1.0]);
        assert_eq!(power_to_bezier_matrix(1), vec![1.0, 0.0, 1.0, 1.0]);

        let m3 = bezier_to_power_matrix(3);
        let expected_m3 = [
            1.0, 0.0, 0.0, 0.0, -3.0, 3.0, 0.0, 0.0, 3.0, -6.0, 3.0, 0.0, -1.0, 3.0, -3.0, 1.0,
        ];
        assert_eq!(m3, expected_m3);

        for p in 0..=8 {
            let n = p + 1;
            let m = bezier_to_power_matrix(p);
            let minv = power_to_bezier_matrix(p);
            for i in 0..n {
                assert!((minv[i * n] - 1.0).abs() < 1e-14);
                assert!((minv[p * n + i] - 1.0).abs() < 1e-14);
                for j in 0..n {
                    let mut acc = 0.0;
                    for k in 0..n {
                        acc += m[i * n + k] * minv[k * n + j];
                    }
                    let target = if i == j { 1.0 } else { 0.0 };
                    assert!((acc - target).abs() < 1e-12);
                }
            }
        }

        let ctrlpts = [0.0, 1.0, 1.0, 3.0, 2.5, -1.0, 4.0, 2.0];
        let mut power_coeffs = vec![0.0; 8];
        for i in 0..4 {
            for j in 0..4 {
                let mij = m3[i * 4 + j];
                for d in 0..2 {
                    power_coeffs[i * 2 + d] += mij * ctrlpts[j * 2 + d];
                }
            }
        }
        for &u in &[0.0, 0.2, 0.5, 0.85, 1.0] {
            let p_horner = horner1(&power_coeffs, 2, u).unwrap();
            let p_bezier = point_on_bezier_curve(&ctrlpts, 2, u).unwrap();
            for d in 0..2 {
                assert!((p_horner[d] - p_bezier[d]).abs() < 1e-13);
            }
        }
    }
}
