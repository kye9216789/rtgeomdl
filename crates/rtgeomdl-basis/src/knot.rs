use crate::error::BasisError;

fn validate_non_decreasing(knots: &[f64]) -> Result<(), BasisError> {
    if knots.is_empty() {
        return Err(BasisError::InvalidKnotVectorLength {
            expected: 1,
            actual: 0,
        });
    }
    for (idx, &v) in knots.iter().enumerate() {
        if !v.is_finite() {
            return Err(BasisError::NonFiniteValue {
                context: "knots",
                index: idx,
                value: v,
            });
        }
        if idx > 0 && knots[idx - 1] > v {
            return Err(BasisError::NonMonotonicKnotVector {
                index: idx - 1,
                prev: knots[idx - 1],
                next: v,
            });
        }
    }
    Ok(())
}

fn knot_length(num_ctrlpts: usize, degree: usize) -> Result<usize, BasisError> {
    num_ctrlpts
        .checked_add(degree)
        .and_then(|s| s.checked_add(1))
        .ok_or(BasisError::InvalidRange {
            reason: "knot vector length overflows usize",
        })
}

/// Checks length, finite nondecreasing knots and a nonempty active domain.
/// Returns the domain endpoints. Optional multiplicity checks allow at most `degree + 1` repeats.
pub fn validate_knot_vector(
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
    allow_degree_zero: bool,
    check_multiplicity: bool,
) -> Result<(f64, f64), BasisError> {
    if (!allow_degree_zero && degree == 0) || degree >= num_ctrlpts {
        return Err(BasisError::InvalidDegree {
            degree,
            num_ctrlpts,
        });
    }
    let expected = knot_length(num_ctrlpts, degree)?;
    if knots.len() != expected {
        return Err(BasisError::InvalidKnotVectorLength {
            expected,
            actual: knots.len(),
        });
    }
    validate_non_decreasing(knots)?;
    let u_min = knots[degree];
    let u_max = knots[num_ctrlpts];
    if u_min >= u_max {
        return Err(BasisError::DegenerateDomain {
            start: u_min,
            end: u_max,
        });
    }
    if check_multiplicity {
        let mut run_len = 1usize;
        for idx in 1..knots.len() {
            if knots[idx] == knots[idx - 1] {
                run_len += 1;
                if run_len > degree + 1 {
                    return Err(BasisError::KnotMultiplicityTooHigh {
                        knot: knots[idx],
                        multiplicity: run_len,
                        max_allowed: degree + 1,
                    });
                }
            } else {
                run_len = 1;
            }
        }
    }
    Ok((u_min, u_max))
}

fn validate_params(params: &[f64]) -> Result<(), BasisError> {
    if params.len() < 2 {
        return Err(BasisError::InvalidParameters {
            reason: "at least 2 parameter values are required",
        });
    }
    for (idx, &u) in params.iter().enumerate() {
        if !u.is_finite() {
            return Err(BasisError::NonFiniteValue {
                context: "params",
                index: idx,
                value: u,
            });
        }
        if idx > 0 && params[idx - 1] >= u {
            return Err(BasisError::InvalidParameters {
                reason: "parameters must be strictly increasing",
            });
        }
    }
    Ok(())
}

const MAX_KNOT_LEN: usize = 64_000_000;

pub fn generate_uniform(degree: usize, num_ctrlpts: usize) -> Result<Vec<f64>, BasisError> {
    if degree == 0 || degree >= num_ctrlpts {
        return Err(BasisError::InvalidDegree {
            degree,
            num_ctrlpts,
        });
    }
    let m = knot_length(num_ctrlpts, degree)?;
    if m > MAX_KNOT_LEN {
        return Err(BasisError::InvalidRange {
            reason: "knot vector size exceeds available memory",
        });
    }
    let num_spans = num_ctrlpts - degree;
    let mut knots = Vec::new();
    knots
        .try_reserve_exact(m)
        .map_err(|_| BasisError::InvalidRange {
            reason: "knot vector size exceeds available memory",
        })?;

    knots.extend(std::iter::repeat_n(0.0, degree + 1));
    for j in 1..num_spans {
        knots.push(j as f64 / num_spans as f64);
    }
    knots.extend(std::iter::repeat_n(1.0, degree + 1));
    Ok(knots)
}

pub fn generate_periodic(degree: usize, num_ctrlpts: usize) -> Result<Vec<f64>, BasisError> {
    if degree == 0 || degree >= num_ctrlpts {
        return Err(BasisError::InvalidDegree {
            degree,
            num_ctrlpts,
        });
    }
    let m = knot_length(num_ctrlpts, degree)?;
    if m > MAX_KNOT_LEN {
        return Err(BasisError::InvalidRange {
            reason: "knot vector size exceeds available memory",
        });
    }
    let num_spans = (num_ctrlpts - degree) as f64;
    let mut knots = Vec::new();
    knots
        .try_reserve_exact(m)
        .map_err(|_| BasisError::InvalidRange {
            reason: "knot vector size exceeds available memory",
        })?;
    for k in 0..m {
        knots.push((k as isize - degree as isize) as f64 / num_spans);
    }
    Ok(knots)
}

pub fn is_clamped(knots: &[f64], degree: usize) -> bool {
    if degree >= knots.len() / 2 {
        return false;
    }
    let u0 = knots[0];
    let um = knots[knots.len() - 1];
    knots[..=degree].iter().all(|&u| u == u0)
        && knots[knots.len() - degree - 1..].iter().all(|&u| u == um)
}

pub fn is_periodic_knots(knots: &[f64], degree: usize, tol: f64) -> bool {
    if degree == 0 || !tol.is_finite() || tol < 0.0 || degree >= knots.len() / 2 {
        return false;
    }
    if validate_non_decreasing(knots).is_err() {
        return false;
    }
    let m = knots.len() - 1;
    let n = m - degree - 1;
    if knots[degree] >= knots[n + 1] {
        return false;
    }
    for j in 0..degree {
        let left_outer = knots[degree - j] - knots[degree - j - 1];
        let right_inner = knots[n + 1 - j] - knots[n - j];
        if left_outer <= 0.0 || (left_outer - right_inner).abs() > tol {
            return false;
        }
        let right_outer = knots[n + 2 + j] - knots[n + 1 + j];
        let left_inner = knots[degree + 1 + j] - knots[degree + j];
        if right_outer <= 0.0 || (right_outer - left_inner).abs() > tol {
            return false;
        }
    }
    true
}

pub fn normalize(knots: &mut [f64]) -> Result<(), BasisError> {
    validate_non_decreasing(knots)?;
    let start = knots[0];
    let end = knots[knots.len() - 1];
    if start >= end {
        return Err(BasisError::DegenerateDomain { start, end });
    }
    let span = end - start;
    if span.is_finite() {
        for k in knots.iter_mut() {
            *k = ((*k - start) / span).clamp(0.0, 1.0);
        }
    } else {
        let half_start = 0.5 * start;
        let half_span = 0.5 * end - half_start;
        for k in knots.iter_mut() {
            *k = ((0.5 * *k - half_start) / half_span).clamp(0.0, 1.0);
        }
    }

    knots[0] = 0.0;
    knots[knots.len() - 1] = 1.0;
    Ok(())
}

#[inline]
fn safe_mean(slice: &[f64]) -> f64 {
    let base = slice[0];
    let mut diff_sum = 0.0_f64;
    let mut overflow = false;
    for &v in &slice[1..] {
        let d = v - base;
        if !d.is_finite() {
            overflow = true;
            break;
        }
        diff_sum += d;
        if !diff_sum.is_finite() {
            overflow = true;
            break;
        }
    }
    if !overflow {
        base + diff_sum / slice.len() as f64
    } else {
        let inv_n = 1.0 / slice.len() as f64;
        slice.iter().map(|&v| v * inv_n).sum()
    }
}

pub fn average_knots(degree: usize, params: &[f64]) -> Result<Vec<f64>, BasisError> {
    validate_params(params)?;
    let num_ctrlpts = params.len();
    if degree == 0 || degree >= num_ctrlpts {
        return Err(BasisError::InvalidDegree {
            degree,
            num_ctrlpts,
        });
    }
    let n = num_ctrlpts - 1;
    let u_start = params[0];
    let u_end = params[n];

    let mut knots = Vec::with_capacity(num_ctrlpts + degree + 1);
    knots.extend(std::iter::repeat_n(u_start, degree + 1));

    for j in 1..=(n - degree) {
        knots.push(safe_mean(&params[j..(j + degree)]));
    }

    knots.extend(std::iter::repeat_n(u_end, degree + 1));
    Ok(knots)
}

pub fn average_knots_with_end_ders(degree: usize, params: &[f64]) -> Result<Vec<f64>, BasisError> {
    validate_params(params)?;
    let n_pts = params.len();
    let num_ctrlpts = n_pts + 2;
    if degree < 2 || degree >= num_ctrlpts {
        return Err(BasisError::InvalidDegree {
            degree,
            num_ctrlpts,
        });
    }
    let n = n_pts - 1;
    let u_start = params[0];
    let u_end = params[n];

    let mut knots = Vec::with_capacity(num_ctrlpts + degree + 1);
    knots.extend(std::iter::repeat_n(u_start, degree + 1));

    let num_interior = num_ctrlpts - degree - 1;
    for j in 1..=num_interior {
        let start = j - 1;
        knots.push(safe_mean(&params[start..(start + degree)]));
    }

    knots.extend(std::iter::repeat_n(u_end, degree + 1));
    Ok(knots)
}

pub fn approx_knots(
    degree: usize,
    num_ctrlpts: usize,
    params: &[f64],
) -> Result<Vec<f64>, BasisError> {
    validate_params(params)?;
    if degree == 0 || degree >= num_ctrlpts {
        return Err(BasisError::InvalidDegree {
            degree,
            num_ctrlpts,
        });
    }
    if params.len() < num_ctrlpts {
        return Err(BasisError::InvalidParameters {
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

pub fn greville_abscissae(degree: usize, knots: &[f64]) -> Result<Vec<f64>, BasisError> {
    validate_non_decreasing(knots)?;
    if degree == 0 || knots.len() <= degree.saturating_add(1) {
        return Err(BasisError::InvalidKnotVectorLength {
            expected: degree.saturating_add(2),
            actual: knots.len(),
        });
    }
    let num_ctrlpts = knots.len() - degree - 1;
    let mut abscissae = Vec::with_capacity(num_ctrlpts);
    for i in 0..num_ctrlpts {
        abscissae.push(safe_mean(&knots[(i + 1)..=(i + degree)]));
    }
    Ok(abscissae)
}

pub fn multiplicity(knots: &[f64], u: f64) -> usize {
    knots.iter().filter(|&&k| k == u).count()
}

pub fn unique_knots_and_mults(knots: &[f64]) -> Result<Vec<(f64, usize)>, BasisError> {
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

pub fn merge_close_knots(knots: &mut [f64], tol: f64) -> Result<(), BasisError> {
    validate_non_decreasing(knots)?;
    if !tol.is_finite() || tol < 0.0 {
        return Err(BasisError::InvalidParameters {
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
        let params = [0.0, 5.0 / 17.0, 9.0 / 17.0, 14.0 / 17.0, 1.0];
        let u = average_knots(3, &params).unwrap();
        assert_eq!(u.len(), 9);
        assert!((u[4] - 28.0 / 51.0).abs() < 1e-15);
    }

    #[test]
    fn test_average_knots_with_end_ders() {
        let params = [0.0, 0.25, 0.6, 1.0];
        let u3 = average_knots_with_end_ders(3, &params).unwrap();
        assert_eq!(u3.len(), 6 + 3 + 1);
        assert!(is_clamped(&u3, 3));
        assert!((u3[4] - (0.0 + 0.25 + 0.6) / 3.0).abs() < 1e-15);
        assert!((u3[5] - (0.25 + 0.6 + 1.0) / 3.0).abs() < 1e-15);

        let u2 = average_knots_with_end_ders(2, &params).unwrap();
        assert_eq!(u2.len(), 6 + 2 + 1);
        assert!((u2[3] - 0.125).abs() < 1e-15);
        assert!((u2[4] - 0.425).abs() < 1e-15);
        assert!((u2[5] - 0.8).abs() < 1e-15);
    }

    #[test]
    fn test_approx_knots_satisfies_schoenberg_whitney() {
        for p in 1..=5 {
            for num_ctrlpts in (p + 1)..=(p + 6) {
                for m_pts in [
                    num_ctrlpts,
                    num_ctrlpts + 1,
                    num_ctrlpts + 5,
                    num_ctrlpts + 20,
                ] {
                    let params: Vec<f64> = (0..m_pts)
                        .map(|k| {
                            let t = k as f64 / (m_pts - 1) as f64;
                            0.5 * t + 0.5 * t * t
                        })
                        .collect();
                    let u = approx_knots(p, num_ctrlpts, &params).unwrap();
                    assert_eq!(u.len(), num_ctrlpts + p + 1);
                    assert!(is_clamped(&u, p));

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
        let knots = [0.0, 0.0, 0.0, 0.0, 0.2, 0.55, 0.55, 0.8, 1.0, 1.0, 1.0, 1.0];
        let p = 3;
        let n = knots.len() - p - 2;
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

    #[test]
    fn validation_rejects_overflowing_length() {
        for count in [usize::MAX, usize::MAX - 1] {
            assert_eq!(
                validate_knot_vector(&[], 1, count, false, true),
                Err(BasisError::InvalidRange {
                    reason: "knot vector length overflows usize"
                })
            );
        }
    }
}
