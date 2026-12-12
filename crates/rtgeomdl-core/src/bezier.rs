//! Power-basis, Bernstein polynomial, Bézier curve/surface, and binomial primitives.
//!
//! Independently implemented from *The NURBS Book* (Piegl & Tiller, 2nd ed.), Chapter 1:
//! - Algorithm A1.1 (`horner1`): Power-basis curve evaluation via Horner's method
//! - Algorithm A1.2 (`bernstein`): Single Bernstein polynomial $B_{i,n}(u)$
//! - Algorithm A1.3 (`all_bernstein`): All $n$-th degree Bernstein polynomials $B_{0..=n,n}(u)$
//! - Algorithm A1.4 (`point_on_bezier_curve`): Bézier curve evaluation via Bernstein basis
//! - Algorithm A1.5 (`de_casteljau1`): Bézier curve evaluation via de Casteljau's algorithm
//! - Algorithm A1.6 (`horner2`): Power-basis tensor-product surface via nested Horner
//! - Algorithm A1.7 (`de_casteljau2`): Bézier tensor-product surface via nested de Casteljau
//! - Exact binomial coefficients `binomial(n, k)` (const 17×17 table + dynamic fallback for `n > 16`)

use crate::error::NurbsError;

/// Stack buffer limit for common polynomial degrees (avoids heap allocations for `n <= 16`).
const STACK_DEGREE_LIMIT: usize = 16;

/// Precomputed Pascal's triangle `BINOMIAL_17[n][k] = C(n, k)` for `0 <= k <= n <= 16`.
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

/// Returns the binomial coefficient $\binom{n}{k}$ as `f64`.
///
/// Uses an O(1) precomputed table for `n <= 16` and an overflow-resistant multiplicative
/// fallback for `n > 16`. Returns `0.0` when `k > n`.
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
        result = result * ((n - k_eff + i) as f64) / (i as f64);
    }
    result
}

/// Evaluates a `dim`-dimensional power-basis curve $C(u) = \sum_{i=0}^{n} a_i u^i$
/// into `out` using Horner's method (*The NURBS Book*, Algorithm A1.1).
///
/// `coeffs` is stored in flat row-major layout `[a0_0, ..., a0_{dim-1}, ..., an_{dim-1}]`
/// of length `(degree + 1) * dim`.
pub fn horner1_into(
    coeffs: &[f64],
    dim: usize,
    u: f64,
    out: &mut [f64],
) -> Result<(), NurbsError> {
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

/// Evaluates a `dim`-dimensional power-basis curve via Horner's method (Algorithm A1.1).
pub fn horner1(coeffs: &[f64], dim: usize, u: f64) -> Result<Vec<f64>, NurbsError> {
    let mut out = vec![0.0; dim];
    horner1_into(coeffs, dim, u, &mut out)?;
    Ok(out)
}

/// Evaluates a single $n$-th degree Bernstein polynomial $B_{i,n}(u)$
/// (*The NURBS Book*, Algorithm A1.2).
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

/// Computes all $n + 1$ Bernstein polynomials $B_{0,n}(u), \dots, B_{n,n}(u)$ into `out`
/// (*The NURBS Book*, Algorithm A1.3).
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

/// Computes all $n + 1$ Bernstein polynomials $B_{0..=n,n}(u)$ (Algorithm A1.3).
pub fn all_bernstein(n: usize, u: f64) -> Result<Vec<f64>, NurbsError> {
    let mut out = vec![0.0; n + 1];
    all_bernstein_into(n, u, &mut out)?;
    Ok(out)
}

/// Evaluates a `dim`-dimensional Bézier curve at parameter `u` via the Bernstein basis
/// (*The NURBS Book*, Algorithm A1.4).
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

/// Evaluates a `dim`-dimensional Bézier curve at parameter `u` via Bernstein basis (Algorithm A1.4).
pub fn point_on_bezier_curve(ctrlpts: &[f64], dim: usize, u: f64) -> Result<Vec<f64>, NurbsError> {
    let mut out = vec![0.0; dim];
    point_on_bezier_curve_into(ctrlpts, dim, u, &mut out)?;
    Ok(out)
}

/// Evaluates a `dim`-dimensional Bézier curve at parameter `u` via de Casteljau's algorithm
/// (*The NURBS Book*, Algorithm A1.5).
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

/// Evaluates a `dim`-dimensional Bézier curve via de Casteljau's algorithm (Algorithm A1.5).
pub fn de_casteljau1(ctrlpts: &[f64], dim: usize, u: f64) -> Result<Vec<f64>, NurbsError> {
    let mut out = vec![0.0; dim];
    de_casteljau1_into(ctrlpts, dim, u, &mut out)?;
    Ok(out)
}

/// Evaluates a power-basis tensor-product surface $S(u, v) = \sum_{i=0}^{n}\sum_{j=0}^{m} a_{i,j} u^i v^j$
/// using nested Horner's method (*The NURBS Book*, Algorithm A1.6).
///
/// `coeffs` uses flat row-major layout `(i * nv + j) * dim` of length `nu * nv * dim`,
/// where `nu = n + 1` and `nv = m + 1`.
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

/// Evaluates a tensor-product Bézier surface at `(u, v)` via nested de Casteljau's algorithm
/// (*The NURBS Book*, Algorithm A1.7).
///
/// `ctrlpts` uses flat row-major layout `(i * nv + j) * dim` of length `nu * nv * dim`.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_binomial_table_and_dynamic_fallback() {
        assert_eq!(binomial(0, 0), 1.0);
        assert_eq!(binomial(5, 2), 10.0);
        assert_eq!(binomial(5, 6), 0.0);
        assert_eq!(binomial(16, 8), 12_870.0);
        // Dynamic fallback n > 16
        assert!((binomial(20, 10) - 184_756.0).abs() < 1e-9);
        assert!((binomial(30, 15) - 155_117_520.0).abs() < 1e-6);
        // Pascal identity across boundary n = 16 -> 17 -> 20
        for n in 1..=25 {
            for k in 1..n {
                let lhs = binomial(n, k);
                let rhs = binomial(n - 1, k - 1) + binomial(n - 1, k);
                assert!((lhs - rhs).abs() <= 1e-9 * lhs.max(1.0));
            }
        }
    }

    #[test]
    fn test_horner1_and_horner2_exact_polynomials() {
        // C(u) = (1 + 2u + 3u^2, -1 + 0.5u^2)
        let coeffs = [1.0, -1.0, 2.0, 0.0, 3.0, 0.5];
        for &u in &[-2.0, 0.0, 0.25, 1.0, 3.5] {
            let pt = horner1(&coeffs, 2, u).unwrap();
            let ex = 1.0 + 2.0 * u + 3.0 * u * u;
            let ey = -1.0 + 0.5 * u * u;
            assert!((pt[0] - ex).abs() < 1e-13);
            assert!((pt[1] - ey).abs() < 1e-13);
        }

        // S(u, v) = (1 + 2v + 3u + 4uv + 5u^2 v^2)
        // nu = 3 (u^0, u^1, u^2), nv = 3 (v^0, v^1, v^2), dim = 1
        let surf_coeffs = [
            1.0, 2.0, 0.0, // u^0 * (1 + 2v)
            3.0, 4.0, 0.0, // u^1 * (3 + 4v)
            0.0, 0.0, 5.0, // u^2 * (5v^2)
        ];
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
                assert!((sum - 1.0).abs() < 1e-14, "partition of unity failed for n={n}, u={u}");

                for (i, &bi) in all.iter().enumerate() {
                    let single = bernstein(i, n, u).unwrap();
                    assert!((single - bi).abs() < 1e-14);
                    // Symmetry: B_{i,n}(u) == B_{n-i,n}(1 - u)
                    let sym = bernstein(n - i, n, 1.0 - u).unwrap();
                    assert!((single - sym).abs() < 1e-14);
                }
            }
        }
        assert!(bernstein(4, 3, 0.5).is_err());
    }

    #[test]
    fn test_bezier_curve_and_surface_a1_4_a1_5_a1_7_parity() {
        let ctrlpts = [
            0.0, 0.0, 0.0, //
            1.0, 2.0, 0.5, //
            3.0, 1.5, -1.0, //
            4.0, 0.0, 2.0, //
        ];
        for &u in &[0.0, 0.1, 0.37, 0.5, 0.9, 1.0, 1.25] {
            let p_bern = point_on_bezier_curve(&ctrlpts, 3, u).unwrap();
            let p_dc = de_casteljau1(&ctrlpts, 3, u).unwrap();
            for d in 0..3 {
                assert!((p_bern[d] - p_dc[d]).abs() < 1e-14);
            }
        }

        // Bilinear/quadratic tensor Bézier surface (nu=3, nv=2, dim=3)
        let surf_pts = [
            0.0, 0.0, 0.0, 0.0, 1.0, 0.5, // i = 0
            1.0, 0.0, 1.0, 1.0, 1.0, 1.5, // i = 1
            2.0, 0.0, 0.0, 2.0, 1.0, 0.5, // i = 2
        ];
        // Analytic: x = 2u, y = v, z = 2u(1-u) + 0.5v
        for &u in &[0.0, 0.25, 0.6, 1.0] {
            for &v in &[0.0, 0.4, 1.0] {
                let s = de_casteljau2(&surf_pts, 3, 2, 3, u, v).unwrap();
                assert!((s[0] - 2.0 * u).abs() < 1e-14);
                assert!((s[1] - v).abs() < 1e-14);
                assert!((s[2] - (2.0 * u * (1.0 - u) + 0.5 * v)).abs() < 1e-14);
            }
        }
    }
}
