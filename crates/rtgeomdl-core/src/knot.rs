//! Knot vector generation, averaging, inspection, and normalization utilities.
//!
//! Independently implemented from *The NURBS Book* (Piegl & Tiller, 2nd ed.):
//! - Clamped uniform & periodic knot generation
//! - Eq. 9.8: Interpolation knot averaging ([`average_knots`])
//! - §9.2.2 / Eq. 9.11–9.12: End-derivative knot averaging ([`average_knots_with_end_ders`])
//! - Eq. 9.68–9.69: Least-squares approximation knots ([`approx_knots`])
//! - Greville abscissae, exact multiplicity, and explicit close-knot sanitization

use crate::error::NurbsError;

/// Validates that `knots` is non-empty, finite, and non-decreasing.
pub(crate) fn validate_non_decreasing(knots: &[f64]) -> Result<(), NurbsError> {
    if knots.is_empty() {
        return Err(NurbsError::InvalidKnotVectorLength {
            expected: 1,
            actual: 0,
        });
    }
    for (idx, &v) in knots.iter().enumerate() {
        if !v.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "knots",
                index: idx,
                value: v,
            });
        }
        if idx > 0 && knots[idx - 1] > v {
            return Err(NurbsError::NonMonotonicKnotVector {
                index: idx - 1,
                prev: knots[idx - 1],
                next: v,
            });
        }
    }
    Ok(())
}

/// Validates a sorted parameter array `params` (length `>= 2`, finite, strictly increasing).
fn validate_params(params: &[f64]) -> Result<(), NurbsError> {
    if params.len() < 2 {
        return Err(NurbsError::InvalidParameters {
            reason: "at least 2 parameter values are required",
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
        if idx > 0 && params[idx - 1] >= u {
            return Err(NurbsError::InvalidParameters {
                reason: "parameters must be strictly increasing",
            });
        }
    }
    Ok(())
}

/// Generates a clamped uniform knot vector on `[0.0, 1.0]` of length `num_ctrlpts + degree + 1`.
pub fn generate_uniform(degree: usize, num_ctrlpts: usize) -> Result<Vec<f64>, NurbsError> {
    if degree == 0 || degree >= num_ctrlpts {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts,
        });
    }
    let m = num_ctrlpts + degree + 1;
    let num_spans = num_ctrlpts - degree;
    let mut knots = Vec::with_capacity(m);

    knots.extend(std::iter::repeat_n(0.0, degree + 1));
    for j in 1..num_spans {
        knots.push(j as f64 / num_spans as f64);
    }
    knots.extend(std::iter::repeat_n(1.0, degree + 1));
    Ok(knots)
}

/// Generates an unclamped uniform (periodic-compatible) knot vector of length
/// `num_ctrlpts + degree + 1` whose active parameter domain `[knots[degree], knots[num_ctrlpts]]`
/// is exactly `[0.0, 1.0]`.
pub fn generate_periodic(degree: usize, num_ctrlpts: usize) -> Result<Vec<f64>, NurbsError> {
    if degree == 0 || degree >= num_ctrlpts {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts,
        });
    }
    let m = num_ctrlpts + degree + 1;
    let num_spans = (num_ctrlpts - degree) as f64;
    let mut knots = Vec::with_capacity(m);
    for k in 0..m {
        knots.push((k as isize - degree as isize) as f64 / num_spans);
    }
    Ok(knots)
}

/// Returns `true` if `knots` is clamped at both ends for `degree`
/// (first `degree + 1` knots are equal and last `degree + 1` knots are equal).
pub fn is_clamped(knots: &[f64], degree: usize) -> bool {
    if knots.len() < 2 * (degree + 1) {
        return false;
    }
    let u0 = knots[0];
    let um = knots[knots.len() - 1];
    knots[..=degree].iter().all(|&u| u == u0)
        && knots[knots.len() - degree - 1..].iter().all(|&u| u == um)
}

/// Affinely normalizes a knot vector in place so its endpoints map to `[0.0, 1.0]`.
pub fn normalize(knots: &mut [f64]) -> Result<(), NurbsError> {
    validate_non_decreasing(knots)?;
    let start = knots[0];
    let end = knots[knots.len() - 1];
    if start >= end {
        return Err(NurbsError::DegenerateDomain { start, end });
    }
    let inv_span = 1.0 / (end - start);
    for k in knots.iter_mut() {
        *k = (*k - start) * inv_span;
    }
    // Pin exact endpoints against floating-point rounding drift.
    knots[0] = 0.0;
    knots[knots.len() - 1] = 1.0;
    Ok(())
}

/// Computes a clamped knot vector by parameter averaging (*The NURBS Book*, Eq. 9.8).
///
/// For `n + 1` parameters `params` (`params.len() == n + 1 > degree`), returns a knot vector
/// of length `n + degree + 2` with `u_{j + p} = (1 / p) * sum_{i = j}^{j + p - 1} params[i]`.
pub fn average_knots(degree: usize, params: &[f64]) -> Result<Vec<f64>, NurbsError> {
    validate_params(params)?;
    let num_ctrlpts = params.len();
    if degree == 0 || degree >= num_ctrlpts {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts,
        });
    }
    let n = num_ctrlpts - 1;
    let u_start = params[0];
    let u_end = params[n];

    let mut knots = Vec::with_capacity(num_ctrlpts + degree + 1);
    knots.extend(std::iter::repeat_n(u_start, degree + 1));

    let inv_p = 1.0 / degree as f64;
    for j in 1..=(n - degree) {
        let sum: f64 = params[j..(j + degree)].iter().sum();
        knots.push(sum * inv_p);
    }

    knots.extend(std::iter::repeat_n(u_end, degree + 1));
    Ok(knots)
}

/// Computes a clamped knot vector for global curve interpolation with end derivatives specified
/// (*The NURBS Book*, §9.2.2, Eq. 9.11–9.12 / Eq. 9.21–9.22).
///
/// For `n + 1` data parameters `params` plus 2 end derivatives (`num_ctrlpts = n + 3`),
/// returns a knot vector of length `(n + 3) + degree + 1` with `n + 2 - degree` interior knots:
/// `u_{j + p} = (1 / p) * sum_{i = j - 1}^{j + p - 2} params[i]` for `j = 1..=(n + 2 - p)`.
pub fn average_knots_with_end_ders(degree: usize, params: &[f64]) -> Result<Vec<f64>, NurbsError> {
    validate_params(params)?;
    let n_pts = params.len();
    let num_ctrlpts = n_pts + 2;
    if degree < 2 || degree >= num_ctrlpts {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts,
        });
    }
    let n = n_pts - 1;
    let u_start = params[0];
    let u_end = params[n];

    let mut knots = Vec::with_capacity(num_ctrlpts + degree + 1);
    knots.extend(std::iter::repeat_n(u_start, degree + 1));

    let num_interior = num_ctrlpts - degree - 1; // n + 2 - p
    let inv_p = 1.0 / degree as f64;
    for j in 1..=num_interior {
        // Window params[(j - 1)..(j - 1 + p)] — valid since (num_interior - 1 + p) = n + 1 = params.len()
        let start = j - 1;
        let sum: f64 = params[start..(start + degree)].iter().sum();
        knots.push(sum * inv_p);
    }

    knots.extend(std::iter::repeat_n(u_end, degree + 1));
    Ok(knots)
}

/// Computes a clamped knot vector for global least-squares curve approximation
/// (*The NURBS Book*, §9.4.1, Eq. 9.68–9.69).
///
/// Guarantees every knot span contains at least one data parameter (Schoenberg–Whitney condition)
/// when `params.len() > num_ctrlpts`. When `params.len() == num_ctrlpts`, automatically falls
/// back to [`average_knots`] (Eq. 9.8).
pub fn approx_knots(
    degree: usize,
    num_ctrlpts: usize,
    params: &[f64],
) -> Result<Vec<f64>, NurbsError> {
    validate_params(params)?;
    if degree == 0 || degree >= num_ctrlpts {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts,
        });
    }
    if params.len() < num_ctrlpts {
        return Err(NurbsError::InvalidParameters {
            reason: "number of data parameters must be >= num_ctrlpts",
        });
    }
    if params.len() == num_ctrlpts {
        return average_knots(degree, params);
    }

    let m = params.len() - 1;
    let n = num_ctrlpts - 1;
    let u_start = params[0];
    let u_end = params[m];

    let mut knots = Vec::with_capacity(num_ctrlpts + degree + 1);
    knots.extend(std::iter::repeat_n(u_start, degree + 1));

    let num_spans = n - degree + 1;
    let d = (m + 1) as f64 / num_spans as f64;
    for j in 1..=(n - degree) {
        let jd = (j as f64) * d;
        let i = jd.floor() as usize;
        let alpha = jd - i as f64;
        knots.push((1.0 - alpha) * params[i - 1] + alpha * params[i]);
    }

    knots.extend(std::iter::repeat_n(u_end, degree + 1));
    Ok(knots)
}

/// Computes the Greville abscissae (knot averages) `xi_i = (1 / p) * sum_{j=1}^p knots[i + j]`
/// for `i = 0..num_ctrlpts` where `num_ctrlpts = knots.len() - degree - 1`.
pub fn greville_abscissae(degree: usize, knots: &[f64]) -> Result<Vec<f64>, NurbsError> {
    validate_non_decreasing(knots)?;
    if degree == 0 || knots.len() <= degree + 1 {
        return Err(NurbsError::InvalidKnotVectorLength {
            expected: degree + 2,
            actual: knots.len(),
        });
    }
    let num_ctrlpts = knots.len() - degree - 1;
    let inv_p = 1.0 / degree as f64;
    let mut abscissae = Vec::with_capacity(num_ctrlpts);
    for i in 0..num_ctrlpts {
        let sum: f64 = knots[(i + 1)..=(i + degree)].iter().sum();
        abscissae.push(sum * inv_p);
    }
    Ok(abscissae)
}

/// Returns the exact multiplicity of `u` in `knots` (using exact `==` comparison).
pub fn multiplicity(knots: &[f64], u: f64) -> usize {
    knots.iter().filter(|&&k| k == u).count()
}

/// Returns the distinct knot values and their exact multiplicities in order.
pub fn unique_knots_and_mults(knots: &[f64]) -> Result<Vec<(f64, usize)>, NurbsError> {
    validate_non_decreasing(knots)?;
    let mut result: Vec<(f64, usize)> = Vec::new();
    for &k in knots {
        if let Some(last) = result.last_mut() {
            if last.0 == k {
                last.1 += 1;
                continue;
            }
        }
        result.push((k, 1));
    }
    Ok(result)
}

/// Explicit user-input sanitizer that merges consecutive knots within `tol` of each cluster's
/// leading knot value while keeping exact outer endpoints.
pub fn merge_close_knots(knots: &mut [f64], tol: f64) -> Result<(), NurbsError> {
    validate_non_decreasing(knots)?;
    if !tol.is_finite() || tol < 0.0 {
        return Err(NurbsError::InvalidParameters {
            reason: "tolerance must be finite and non-negative",
        });
    }
    if knots.len() <= 1 || tol == 0.0 {
        return Ok(());
    }

    let last_val = knots[knots.len() - 1];
    let mut anchor = knots[0];
    for k in knots.iter_mut().skip(1) {
        if (*k - anchor).abs() <= tol {
            *k = anchor;
        } else if (last_val - *k).abs() <= tol {
            *k = last_val;
            anchor = last_val;
        } else {
            anchor = *k;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::{basis_funs, find_span};

    #[test]
    fn test_generate_uniform_and_periodic_and_is_clamped() {
        let u = generate_uniform(3, 6).unwrap();
        assert_eq!(u.len(), 10);
        assert!(is_clamped(&u, 3));
        assert_eq!(&u[..4], &[0.0, 0.0, 0.0, 0.0]);
        assert_eq!(&u[6..], &[1.0, 1.0, 1.0, 1.0]);
        assert!((u[4] - 1.0 / 3.0).abs() < 1e-15);
        assert!((u[5] - 2.0 / 3.0).abs() < 1e-15);

        let p = generate_periodic(3, 6).unwrap();
        assert_eq!(p.len(), 10);
        assert!(!is_clamped(&p, 3));
        assert!((p[3] - 0.0).abs() < 1e-15);
        assert!((p[6] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn test_average_knots_example_9_1() {
        // Piegl & Tiller Ex. 9.1: u_bar = {0, 5/17, 9/17, 14/17, 1}, p = 3
        // Expected U = {0, 0, 0, 0, 28/51, 1, 1, 1, 1}
        let params = [0.0, 5.0 / 17.0, 9.0 / 17.0, 14.0 / 17.0, 1.0];
        let u = average_knots(3, &params).unwrap();
        assert_eq!(u.len(), 9);
        assert!((u[4] - 28.0 / 51.0).abs() < 1e-15);
    }

    #[test]
    fn test_average_knots_with_end_ders() {
        let params = [0.0, 0.25, 0.6, 1.0]; // n = 3 (4 pts) -> 6 ctrlpts
        let u3 = average_knots_with_end_ders(3, &params).unwrap();
        assert_eq!(u3.len(), 6 + 3 + 1); // 10
        assert!(is_clamped(&u3, 3));
        assert!((u3[4] - (0.0 + 0.25 + 0.6) / 3.0).abs() < 1e-15);
        assert!((u3[5] - (0.25 + 0.6 + 1.0) / 3.0).abs() < 1e-15);

        let u2 = average_knots_with_end_ders(2, &params).unwrap();
        assert_eq!(u2.len(), 6 + 2 + 1); // 9 (3 interior midpoints)
        assert!((u2[3] - 0.125).abs() < 1e-15);
        assert!((u2[4] - 0.425).abs() < 1e-15);
        assert!((u2[5] - 0.8).abs() < 1e-15);
    }

    #[test]
    fn test_approx_knots_satisfies_schoenberg_whitney() {
        // Test across multiple (p, num_ctrlpts, m_pts) combinations with non-uniform params
        for p in 1..=5 {
            for num_ctrlpts in (p + 1)..=(p + 6) {
                for m_pts in [num_ctrlpts, num_ctrlpts + 1, num_ctrlpts + 5, num_ctrlpts + 20] {
                    // Non-uniform strictly increasing params on [0, 1]
                    let params: Vec<f64> = (0..m_pts)
                        .map(|k| {
                            let t = k as f64 / (m_pts - 1) as f64;
                            0.5 * t + 0.5 * t * t
                        })
                        .collect();
                    let u = approx_knots(p, num_ctrlpts, &params).unwrap();
                    assert_eq!(u.len(), num_ctrlpts + p + 1);
                    assert!(is_clamped(&u, p));

                    // Verify every non-empty knot span [u_j, u_{j+1}] contains >= 1 parameter
                    for j in p..num_ctrlpts {
                        let lo = u[j];
                        let hi = u[j + 1];
                        let has_param = params.iter().any(|&t| {
                            if j == num_ctrlpts - 1 {
                                t >= lo && t <= hi
                            } else {
                                t >= lo && t < hi
                            }
                        });
                        assert!(
                            has_param,
                            "empty span [{lo}, {hi}] for p={p}, n+1={num_ctrlpts}, m+1={m_pts}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_greville_linear_precision() {
        // On any clamped knot vector, sum_i xi_i * N_{i,p}(u) == u exactly!
        let knots = [0.0, 0.0, 0.0, 0.0, 0.2, 0.55, 0.55, 0.8, 1.0, 1.0, 1.0, 1.0];
        let p = 3;
        let n = knots.len() - p - 2; // 7
        let xi = greville_abscissae(p, &knots).unwrap();
        assert_eq!(xi.len(), n + 1);

        for k in 0..=40 {
            let u = k as f64 / 40.0;
            let span = find_span(n, p, u, &knots).unwrap();
            let bf = basis_funs(span, u, p, &knots).unwrap();
            let recon: f64 = bf
                .iter()
                .enumerate()
                .map(|(j, &nj)| nj * xi[span - p + j])
                .sum();
            assert!((recon - u).abs() < 1e-14, "u={u}, recon={recon}");
        }
    }

    #[test]
    fn test_normalize_multiplicity_and_merge() {
        let mut knots = vec![2.0, 2.0, 2.0, 3.5, 3.5 + 1e-12, 5.0, 5.0, 5.0];
        assert_eq!(multiplicity(&knots, 3.5), 1);
        merge_close_knots(&mut knots, 1e-9).unwrap();
        assert_eq!(multiplicity(&knots, 3.5), 2);

        let uniq = unique_knots_and_mults(&knots).unwrap();
        assert_eq!(uniq, vec![(2.0, 3), (3.5, 2), (5.0, 3)]);

        normalize(&mut knots).unwrap();
        assert_eq!(knots[0], 0.0);
        assert_eq!(knots[7], 1.0);
        assert!((knots[3] - 0.5).abs() < 1e-15);
    }
}
