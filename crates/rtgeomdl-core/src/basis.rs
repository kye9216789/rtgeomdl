//! B-spline knot span search and Cox-de Boor basis function evaluation.
//!
//! Independently implemented from *The NURBS Book* (Piegl & Tiller, 2nd ed., Chapter 2):
//! - Algorithm A2.1: [`find_span`], [`find_span_side`], [`find_span_mult`], [`find_span_unchecked`]
//! - Algorithm A2.2: [`basis_funs`], [`basis_funs_into`]
//! - Section 2.5: [`all_basis_funs`], [`all_basis_funs_into`]
//! - Algorithm A2.3: [`ders_basis_funs`], [`ders_basis_funs_into`]
//! - Algorithm A2.4: [`one_basis_fun`]
//! - Algorithm A2.5: [`ders_one_basis_fun`]

use crate::error::NurbsError;

/// Stack scratch limit for common curve/surface degrees (`p <= 16`).
const STACK_DEGREE_LIMIT: usize = 16;

/// Evaluation side when querying a knot span at a knot value.
///
/// At a knot of multiplicity `m`, derivatives of order `> p - m` are discontinuous:
/// - [`Side::Right`] (default, matching A2.1 [`find_span`]) evaluates the right-hand limit
///   using span `i` with `knots[i] <= u < knots[i + 1]` (or `i = n` at `u = knots[n + 1]`).
/// - [`Side::Left`] evaluates the left-hand limit using span `i` with
///   `knots[i] < u <= knots[i + 1]` (or the leftmost valid span at `u = knots[degree]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    /// Left-hand limit (`knots[i] < u <= knots[i + 1]`).
    Left,
    /// Right-hand limit (`knots[i] <= u < knots[i + 1]`, standard A2.1 convention).
    Right,
}

/// Finds the knot span index `i` such that `knots[i] <= u < knots[i + 1]`
/// (or `i == n` when `u == knots[n + 1]`).
///
/// Implements binary search from *The NURBS Book*, Algorithm A2.1.
///
/// Note: Standalone `find_span` runs in `O(log n)` time and validates only the domain endpoints
/// and the knot entries visited along the binary search path; it does **not** perform a full
/// `O(m)` monotonicity scan (full knot-vector validation is performed by [`crate::NurbsCurve::new`]).
///
/// # Arguments
/// - `n`: Highest control point index (`num_ctrlpts - 1`).
/// - `degree`: Curve degree `p`.
/// - `u`: Evaluation parameter within `[knots[degree], knots[n + 1]]`.
/// - `knots`: Non-decreasing knot vector of length at least `n + degree + 2`.
pub fn find_span(n: usize, degree: usize, u: f64, knots: &[f64]) -> Result<usize, NurbsError> {
    let min_len = n + degree + 2;
    if knots.len() < min_len {
        return Err(NurbsError::InvalidKnotVectorLength {
            expected: min_len,
            actual: knots.len(),
        });
    }

    let u_min = knots[degree];
    let u_max = knots[n + 1];
    if !u_min.is_finite() || !u_max.is_finite() || u_min >= u_max {
        return Err(NurbsError::DegenerateDomain {
            start: u_min,
            end: u_max,
        });
    }
    if !u.is_finite() || u < u_min || u > u_max {
        return Err(NurbsError::ParameterOutOfDomain {
            u,
            start: u_min,
            end: u_max,
        });
    }

    // Special case at the upper boundary of the parameter domain.
    if u == u_max {
        // Walk left if the knot at `n + 1` has multiplicity higher than `p + 1`
        // (i.e., `knots[span] == u_max`), while keeping `span >= degree`.
        let mut span = n;
        while span > degree && knots[span] == u_max {
            span -= 1;
        }
        return Ok(span);
    }

    let mut low = degree;
    let mut high = n + 1;
    while low < high {
        let mid = low + (high - low) / 2;
        if !knots[mid].is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "knots",
                index: mid,
                value: knots[mid],
            });
        }
        if !knots[mid + 1].is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "knots",
                index: mid + 1,
                value: knots[mid + 1],
            });
        }
        if knots[mid] > knots[mid + 1] {
            return Err(NurbsError::NonMonotonicKnotVector {
                index: mid,
                prev: knots[mid],
                next: knots[mid + 1],
            });
        }
        if u < knots[mid] {
            high = mid;
        } else if u >= knots[mid + 1] {
            low = mid + 1;
        } else {
            return Ok(mid);
        }
    }

    let idx = low.min(knots.len().saturating_sub(2));
    Err(NurbsError::NonMonotonicKnotVector {
        index: idx,
        prev: knots[idx],
        next: knots[idx + 1],
    })
}

/// Fast unchecked knot span search for pre-validated knot vectors and in-domain `u`.
///
/// Caller must guarantee `knots` is finite, non-decreasing, has length `>= n + degree + 2`,
/// `knots[degree] < knots[n + 1]`, and `knots[degree] <= u <= knots[n + 1]`.
#[inline]
pub fn find_span_unchecked(n: usize, degree: usize, u: f64, knots: &[f64]) -> usize {
    let u_max = knots[n + 1];
    if u >= u_max {
        let mut span = n;
        while span > degree && knots[span] == u_max {
            span -= 1;
        }
        return span;
    }

    let mut low = degree;
    let mut high = n + 1;
    while low < high {
        let mid = low + (high - low) / 2;
        if u < knots[mid] {
            high = mid;
        } else if u >= knots[mid + 1] {
            low = mid + 1;
        } else {
            return mid;
        }
    }
    low.min(n)
}

/// Fast unchecked knot span search starting from a caller-provided `hint` span.
///
/// For sorted or piecewise-monotonic evaluation batches (e.g. `linspace`, grids, trajectories),
/// checks `hint` and `hint + 1` in O(1) before falling back to [`find_span_unchecked`].
///
/// Caller must guarantee `knots` is finite, non-decreasing, has length `>= n + degree + 2`,
/// `knots[degree] < knots[n + 1]`, and `knots[degree] <= u <= knots[n + 1]`.
#[inline]
pub fn find_span_from_hint(
    n: usize,
    degree: usize,
    u: f64,
    knots: &[f64],
    hint: usize,
) -> usize {
    if hint >= degree && hint <= n {
        if u >= knots[hint] && u < knots[hint + 1] {
            return hint;
        }
        let next = hint + 1;
        if next <= n && u >= knots[next] && u < knots[next + 1] {
            return next;
        }
    }
    find_span_unchecked(n, degree, u, knots)
}

/// Fast unchecked Cox-de Boor basis evaluation for pre-validated knot vectors and scratch buffers.
///
/// Caller must guarantee `basis.len() > degree`, `left.len() > degree`, `right.len() > degree`,
/// and `degree <= span` with `span + degree < knots.len()`.
#[inline]
pub(crate) fn basis_funs_unchecked(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
    basis: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) {
    basis[0] = 1.0;
    for j in 1..=degree {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            let temp = if denom == 0.0 { 0.0 } else { basis[r] / denom };
            basis[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        basis[j] = saved;
    }
}

/// Finds the knot span index with explicit left/right limit convention at knots.
///
/// - [`Side::Right`] is identical to [`find_span`] (`knots[i] <= u < knots[i + 1]`).
/// - [`Side::Left`] returns the span `i` with `knots[i] < u <= knots[i + 1]` for `u > knots[degree]`,
///   and the leftmost non-empty span at `u == knots[degree]`.
pub fn find_span_side(
    n: usize,
    degree: usize,
    u: f64,
    knots: &[f64],
    side: Side,
) -> Result<usize, NurbsError> {
    let span = find_span(n, degree, u, knots)?;
    match side {
        Side::Right => Ok(span),
        Side::Left => {
            if u == knots[degree] {
                return Ok(span);
            }
            let mut left_span = span;
            if knots[left_span] == u {
                while left_span > degree && knots[left_span] == u {
                    left_span -= 1;
                }
            }
            Ok(left_span)
        }
    }
}

/// Finds `(span, multiplicity)` at parameter `u` using exact knot equality (`==`).
///
/// `span` matches [`find_span`]; `multiplicity` is the exact count of knots equal to `u`
/// (0 if `u` is strictly interior to a knot span).
pub fn find_span_mult(
    n: usize,
    degree: usize,
    u: f64,
    knots: &[f64],
) -> Result<(usize, usize), NurbsError> {
    let span = find_span(n, degree, u, knots)?;
    let mult = if knots[span] == u {
        let mut lo = span;
        while lo > 0 && knots[lo - 1] == u {
            lo -= 1;
        }
        let mut hi = span + 1;
        while hi < knots.len() && knots[hi] == u {
            hi += 1;
        }
        hi - lo
    } else if span + 1 < knots.len() && knots[span + 1] == u {
        let mut hi = span + 1;
        while hi < knots.len() && knots[hi] == u {
            hi += 1;
        }
        hi - (span + 1)
    } else {
        0
    };
    Ok((span, mult))
}

/// Computes the `degree + 1` non-vanishing B-spline basis functions
/// `N_{span - degree, degree}(u) ..= N_{span, degree}(u)` into caller-provided
/// scratch buffers to avoid heap allocations in hot loops.
///
/// Implements the Cox-de Boor triangular recurrence (*The NURBS Book*, Algorithm A2.2).
pub fn basis_funs_into(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
    basis: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) -> Result<(), NurbsError> {
    let required = degree + 1;
    if basis.len() < required {
        return Err(NurbsError::OutputBufferMismatch {
            expected: required,
            actual: basis.len(),
        });
    }
    if left.len() < required {
        return Err(NurbsError::OutputBufferMismatch {
            expected: required,
            actual: left.len(),
        });
    }
    if right.len() < required {
        return Err(NurbsError::OutputBufferMismatch {
            expected: required,
            actual: right.len(),
        });
    }
    if span < degree || span + degree >= knots.len() {
        return Err(NurbsError::InvalidSpan {
            span,
            degree,
            knots_len: knots.len(),
        });
    }

    basis[0] = 1.0;
    for j in 1..=degree {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            let temp = if denom == 0.0 { 0.0 } else { basis[r] / denom };
            basis[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        basis[j] = saved;
    }

    Ok(())
}

/// Computes the `degree + 1` non-vanishing B-spline basis functions at `u`.
///
/// Convenience allocating wrapper around [`basis_funs_into`] (*The NURBS Book*, Algorithm A2.2).
pub fn basis_funs(span: usize, u: f64, degree: usize, knots: &[f64]) -> Result<Vec<f64>, NurbsError> {
    let len = degree + 1;
    let mut basis = vec![0.0; len];
    let mut left = vec![0.0; len];
    let mut right = vec![0.0; len];
    basis_funs_into(span, u, degree, knots, &mut basis, &mut left, &mut right)?;
    Ok(basis)
}

/// Computes all non-vanishing B-spline basis functions for every degree `j = 0..=degree`
/// simultaneously into a caller-provided flat row-major `(degree + 1) x (degree + 1)` buffer.
///
/// Entry `out[r * (degree + 1) + j]` stores `N_{span - j + r, j}(u)` for `0 <= r <= j <= degree`
/// (and `0.0` for `r > j`), exposing the basis table of *The NURBS Book*, §2.5 (`AllBasisFuns`,
/// required by Algorithms A3.4 and A3.8).
pub fn all_basis_funs_into(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
    out: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) -> Result<(), NurbsError> {
    let stride = degree + 1;
    let required_out = stride * stride;
    if out.len() < required_out {
        return Err(NurbsError::OutputBufferMismatch {
            expected: required_out,
            actual: out.len(),
        });
    }
    if left.len() < stride {
        return Err(NurbsError::OutputBufferMismatch {
            expected: stride,
            actual: left.len(),
        });
    }
    if right.len() < stride {
        return Err(NurbsError::OutputBufferMismatch {
            expected: stride,
            actual: right.len(),
        });
    }
    if span < degree || span + degree >= knots.len() {
        return Err(NurbsError::InvalidSpan {
            span,
            degree,
            knots_len: knots.len(),
        });
    }

    out[..required_out].fill(0.0);
    out[0] = 1.0;

    for j in 1..=degree {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            let temp = if denom == 0.0 {
                0.0
            } else {
                out[r * stride + (j - 1)] / denom
            };
            out[r * stride + j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        out[j * stride + j] = saved;
    }

    Ok(())
}

/// Computes all non-vanishing B-spline basis functions for degrees `0..=degree` at `u`.
///
/// Returns a flat row-major `Vec<f64>` of shape `(degree + 1, degree + 1)` where column `j`
/// (`out[r * (degree + 1) + j]` for `r = 0..=j`) equals `basis_funs(span, u, j, knots)`.
pub fn all_basis_funs(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
) -> Result<Vec<f64>, NurbsError> {
    let stride = degree + 1;
    let mut out = vec![0.0; stride * stride];
    if degree <= STACK_DEGREE_LIMIT {
        let mut left = [0.0; STACK_DEGREE_LIMIT + 1];
        let mut right = [0.0; STACK_DEGREE_LIMIT + 1];
        all_basis_funs_into(span, u, degree, knots, &mut out, &mut left, &mut right)?;
    } else {
        let mut left = vec![0.0; stride];
        let mut right = vec![0.0; stride];
        all_basis_funs_into(span, u, degree, knots, &mut out, &mut left, &mut right)?;
    }
    Ok(out)
}

/// Computes non-vanishing B-spline basis functions and their derivatives up to `order`
/// into a caller-provided flat row-major buffer of length `(order + 1) * (degree + 1)`.
///
/// Implements *The NURBS Book*, Algorithm A2.3 (`DersBasisFuns`, p.72, Eq. 2.10).
///
/// Entry `ders[k * (degree + 1) + j]` stores the `k`-th derivative of `N_{span - degree + j, degree}(u)`.
/// Rows with `k > degree` are identically zero-filled. Uses stack scratch for `degree <= 16`.
pub fn ders_basis_funs_into(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
    ders: &mut [f64],
) -> Result<(), NurbsError> {
    let stride = degree + 1;
    let required = (order + 1) * stride;
    if ders.len() < required {
        return Err(NurbsError::OutputBufferMismatch {
            expected: required,
            actual: ders.len(),
        });
    }
    if span < degree || span + degree >= knots.len() {
        return Err(NurbsError::InvalidSpan {
            span,
            degree,
            knots_len: knots.len(),
        });
    }

    if degree <= STACK_DEGREE_LIMIT {
        let mut ndu = [0.0; (STACK_DEGREE_LIMIT + 1) * (STACK_DEGREE_LIMIT + 1)];
        let mut a = [0.0; 2 * (STACK_DEGREE_LIMIT + 1)];
        let mut left = [0.0; STACK_DEGREE_LIMIT + 1];
        let mut right = [0.0; STACK_DEGREE_LIMIT + 1];
        ders_basis_funs_kernel(
            span,
            u,
            degree,
            order,
            knots,
            &mut ders[..required],
            &mut ndu[..stride * stride],
            &mut a[..2 * stride],
            &mut left[..stride],
            &mut right[..stride],
        );
    } else {
        let mut ndu = vec![0.0; stride * stride];
        let mut a = vec![0.0; 2 * stride];
        let mut left = vec![0.0; stride];
        let mut right = vec![0.0; stride];
        ders_basis_funs_kernel(
            span,
            u,
            degree,
            order,
            knots,
            &mut ders[..required],
            &mut ndu,
            &mut a,
            &mut left,
            &mut right,
        );
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn ders_basis_funs_kernel(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
    ders: &mut [f64],
    ndu: &mut [f64],
    a: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) {
    let stride = degree + 1;
    let du = order.min(degree);
    ders.fill(0.0);

    // Build triangular table `ndu`: upper triangle = basis functions, lower triangle = knot diffs.
    ndu[0] = 1.0;
    for j in 1..=degree {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            ndu[j * stride + r] = denom;
            let temp = if denom == 0.0 {
                0.0
            } else {
                ndu[r * stride + (j - 1)] / denom
            };
            ndu[r * stride + j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        ndu[j * stride + j] = saved;
    }

    // Load 0th derivative basis functions.
    for j in 0..=degree {
        ders[j] = ndu[j * stride + degree];
    }

    if du == 0 {
        return;
    }

    // Compute derivatives k = 1..=du per Eq. 2.10.
    for r in 0..=degree {
        let mut s1 = 0usize;
        let mut s2 = 1usize;
        a[0] = 1.0;

        for k in 1..=du {
            let mut d = 0.0;
            let rk = r as isize - k as isize;
            let pk = degree as isize - k as isize;

            if r >= k {
                let rk_u = rk as usize;
                let pk_u = pk as usize;
                let denom = ndu[(pk_u + 1) * stride + rk_u];
                let val = if denom == 0.0 {
                    0.0
                } else {
                    a[s1 * stride] / denom
                };
                a[s2 * stride] = val;
                d = val * ndu[rk_u * stride + pk_u];
            }

            let j1 = if rk >= -1 { 1usize } else { (-rk) as usize };
            let j2 = if (r as isize - 1) <= pk {
                k - 1
            } else {
                degree - r
            };

            for j in j1..=j2 {
                let idx = (rk + j as isize) as usize;
                let pk_u = pk as usize;
                let denom = ndu[(pk_u + 1) * stride + idx];
                let val = if denom == 0.0 {
                    0.0
                } else {
                    (a[s1 * stride + j] - a[s1 * stride + j - 1]) / denom
                };
                a[s2 * stride + j] = val;
                d += val * ndu[idx * stride + pk_u];
            }

            if r <= pk as usize {
                let pk_u = pk as usize;
                let denom = ndu[(pk_u + 1) * stride + r];
                let val = if denom == 0.0 {
                    0.0
                } else {
                    -a[s1 * stride + k - 1] / denom
                };
                a[s2 * stride + k] = val;
                d += val * ndu[r * stride + pk_u];
            }

            ders[k * stride + r] = d;
            std::mem::swap(&mut s1, &mut s2);
        }
    }

    // Multiply through by factorial scaling p! / (p - k)!.
    let mut r_fac = degree as f64;
    for k in 1..=du {
        let row = &mut ders[k * stride..(k + 1) * stride];
        for val in row.iter_mut() {
            *val *= r_fac;
        }
        r_fac *= (degree - k) as f64;
    }
}

/// Computes non-vanishing B-spline basis functions and derivatives up to `order`.
///
/// Convenience allocating wrapper around [`ders_basis_funs_into`] (*The NURBS Book*, Algorithm A2.3).
/// Returns a flat row-major `Vec<f64>` of shape `(order + 1, degree + 1)`.
pub fn ders_basis_funs(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
) -> Result<Vec<f64>, NurbsError> {
    let mut ders = vec![0.0; (order + 1) * (degree + 1)];
    ders_basis_funs_into(span, u, degree, order, knots, &mut ders)?;
    Ok(ders)
}

/// Evaluates a single B-spline basis function `N_{i, degree}(u)` directly over its local
/// support `[knots[i], knots[i + degree + 1])`.
///
/// Implements *The NURBS Book*, Algorithm A2.4 (`OneBasisFun`, p.74) with explicit `0/0 := 0` guards.
///
/// # Endpoint Convention
/// Matches the printed book and `geomdl.helpers.basis_function_one`:
/// - Returns `1.0` for the clamped endpoint special cases `(i == 0 && u == knots[0])` or
///   `(i == m - degree - 1 && u == knots[m])` (where `m = knots.len() - 1`).
/// - For **unclamped** knot vectors, because the special case keys on `knots[0]` / `knots[m]`,
///   evaluating the last basis function at `u = knots[n + 1]` (`< knots[m]`) follows the
///   half-open local support `[knots[i], knots[i + p + 1])` rather than the A2.2 left limit.
pub fn one_basis_fun(degree: usize, knots: &[f64], i: usize, u: f64) -> Result<f64, NurbsError> {
    if knots.len() < degree + 2 {
        return Err(NurbsError::InvalidKnotVectorLength {
            expected: degree + 2,
            actual: knots.len(),
        });
    }
    let m = knots.len() - 1;
    let max_index = m - degree - 1;
    if i > max_index {
        return Err(NurbsError::InvalidBasisIndex {
            index: i,
            max_index,
        });
    }

    if !u.is_finite() {
        return Ok(0.0);
    }

    // Special clamped endpoint cases (A2.4, p.74).
    if (i == 0 && u == knots[0]) || (i == max_index && u == knots[m]) {
        return Ok(1.0);
    }

    // Local support check.
    if u < knots[i] || u >= knots[i + degree + 1] {
        return Ok(0.0);
    }

    if degree <= STACK_DEGREE_LIMIT {
        let mut n_buf = [0.0; STACK_DEGREE_LIMIT + 1];
        Ok(one_basis_fun_kernel(
            degree,
            knots,
            i,
            u,
            &mut n_buf[..=degree],
        ))
    } else {
        let mut n_buf = vec![0.0; degree + 1];
        Ok(one_basis_fun_kernel(degree, knots, i, u, &mut n_buf))
    }
}

fn one_basis_fun_kernel(degree: usize, knots: &[f64], i: usize, u: f64, n_buf: &mut [f64]) -> f64 {
    for j in 0..=degree {
        n_buf[j] = if u >= knots[i + j] && u < knots[i + j + 1] {
            1.0
        } else {
            0.0
        };
    }

    for k in 1..=degree {
        let mut saved = if n_buf[0] == 0.0 {
            0.0
        } else {
            let denom = knots[i + k] - knots[i];
            if denom == 0.0 {
                0.0
            } else {
                ((u - knots[i]) * n_buf[0]) / denom
            }
        };

        for j in 0..=(degree - k) {
            let u_left = knots[i + j + 1];
            let u_right = knots[i + j + k + 1];
            if n_buf[j + 1] == 0.0 {
                n_buf[j] = saved;
                saved = 0.0;
            } else {
                let denom = u_right - u_left;
                let temp = if denom == 0.0 {
                    0.0
                } else {
                    n_buf[j + 1] / denom
                };
                n_buf[j] = saved + (u_right - u) * temp;
                saved = (u - u_left) * temp;
            }
        }
    }

    n_buf[0]
}

/// Evaluates a single B-spline basis function `N_{i, degree}(u)` and its derivatives
/// `N_{i, degree}^{(k)}(u)` for `k = 0..=order`.
///
/// Implements *The NURBS Book*, Algorithm A2.5 (`DersOneBasisFun`, p.76, Eq. 2.9).
///
/// # Endpoint Quirk (Matches Printed Book & `geomdl.helpers.basis_function_ders_one`)
/// Unlike [`one_basis_fun`] (A2.4), printed Algorithm A2.5 has **no** special case at the upper
/// endpoint `u == knots[m], i == n`, so `u >= knots[i + degree + 1]` triggers immediately and
/// returns all zeros `[0.0; order + 1]`. This behavior is intentionally preserved verbatim for
/// textbook and `geomdl` parity; for left-limit endpoint derivatives use [`ders_basis_funs`] (A2.3)
/// with [`find_span`].
pub fn ders_one_basis_fun(
    degree: usize,
    knots: &[f64],
    i: usize,
    u: f64,
    order: usize,
) -> Result<Vec<f64>, NurbsError> {
    if knots.len() < degree + 2 {
        return Err(NurbsError::InvalidKnotVectorLength {
            expected: degree + 2,
            actual: knots.len(),
        });
    }
    let m = knots.len() - 1;
    let max_index = m - degree - 1;
    if i > max_index {
        return Err(NurbsError::InvalidBasisIndex {
            index: i,
            max_index,
        });
    }

    let mut ders = vec![0.0; order + 1];
    if !u.is_finite() || u < knots[i] || u >= knots[i + degree + 1] {
        return Ok(ders);
    }

    let stride = degree + 1;
    if degree <= STACK_DEGREE_LIMIT {
        let mut n_tbl = [0.0; (STACK_DEGREE_LIMIT + 1) * (STACK_DEGREE_LIMIT + 1)];
        let mut nd = [0.0; STACK_DEGREE_LIMIT + 1];
        ders_one_basis_fun_kernel(
            degree,
            knots,
            i,
            u,
            order,
            &mut ders,
            &mut n_tbl[..stride * stride],
            &mut nd[..stride],
        );
    } else {
        let mut n_tbl = vec![0.0; stride * stride];
        let mut nd = vec![0.0; stride];
        ders_one_basis_fun_kernel(degree, knots, i, u, order, &mut ders, &mut n_tbl, &mut nd);
    }

    Ok(ders)
}

#[allow(clippy::too_many_arguments)]
fn ders_one_basis_fun_kernel(
    degree: usize,
    knots: &[f64],
    i: usize,
    u: f64,
    order: usize,
    ders: &mut [f64],
    n_tbl: &mut [f64],
    nd: &mut [f64],
) {
    let stride = degree + 1;

    // Initialize degree-0 column.
    for j in 0..=degree {
        n_tbl[j * stride] = if u >= knots[i + j] && u < knots[i + j + 1] {
            1.0
        } else {
            0.0
        };
    }

    // Build full triangular table of basis functions.
    for k in 1..=degree {
        let mut saved = if n_tbl[k - 1] == 0.0 {
            0.0
        } else {
            let denom = knots[i + k] - knots[i];
            if denom == 0.0 {
                0.0
            } else {
                ((u - knots[i]) * n_tbl[k - 1]) / denom
            }
        };

        for j in 0..=(degree - k) {
            let u_left = knots[i + j + 1];
            let u_right = knots[i + j + k + 1];
            let next_val = n_tbl[(j + 1) * stride + (k - 1)];
            if next_val == 0.0 {
                n_tbl[j * stride + k] = saved;
                saved = 0.0;
            } else {
                let denom = u_right - u_left;
                let temp = if denom == 0.0 { 0.0 } else { next_val / denom };
                n_tbl[j * stride + k] = saved + (u_right - u) * temp;
                saved = (u - u_left) * temp;
            }
        }
    }

    // 0th derivative = basis value.
    ders[0] = n_tbl[degree];

    let du = order.min(degree);
    for k in 1..=du {
        // Load column (degree - k) into `nd[0..=k]`.
        for j in 0..=k {
            nd[j] = n_tbl[j * stride + (degree - k)];
        }
        // Compute k-th derivative via Eq. 2.9 using book's numerator zero-guards.
        for jj in 1..=k {
            let mut saved = if nd[0] == 0.0 {
                0.0
            } else {
                let denom = knots[i + degree - k + jj] - knots[i];
                if denom == 0.0 { 0.0 } else { nd[0] / denom }
            };
            let factor = (degree - k + jj) as f64;
            for j in 0..=(k - jj) {
                let u_left = knots[i + j + 1];
                let u_right = knots[i + j + degree - k + jj + 1];
                if nd[j + 1] == 0.0 {
                    nd[j] = factor * saved;
                    saved = 0.0;
                } else {
                    let denom = u_right - u_left;
                    let temp = if denom == 0.0 { 0.0 } else { nd[j + 1] / denom };
                    nd[j] = factor * (saved - temp);
                    saved = temp;
                }
            }
        }
        ders[k] = nd[0];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_find_span_clamped_cubic() {
        let knots = [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0];
        assert_eq!(find_span(4, 3, 0.0, &knots).unwrap(), 3);
        assert_eq!(find_span(4, 3, 0.25, &knots).unwrap(), 3);
        assert_eq!(find_span(4, 3, 0.5, &knots).unwrap(), 4);
        assert_eq!(find_span(4, 3, 0.75, &knots).unwrap(), 4);
        assert_eq!(find_span(4, 3, 1.0, &knots).unwrap(), 4);

        for &u in &[0.0, 0.25, 0.5, 0.75, 1.0] {
            assert_eq!(
                find_span_unchecked(4, 3, u, &knots),
                find_span(4, 3, u, &knots).unwrap()
            );
        }
    }

    #[test]
    fn test_find_span_repeated_internal_knot_and_side_and_mult() {
        // n = 4, p = 2, repeated internal knot at 0.5 (mult = 2)
        let knots = [0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0];
        assert_eq!(find_span(4, 2, 0.0, &knots).unwrap(), 2);
        assert_eq!(find_span(4, 2, 0.4999, &knots).unwrap(), 2);
        assert_eq!(find_span(4, 2, 0.5, &knots).unwrap(), 4);
        assert_eq!(find_span(4, 2, 1.0, &knots).unwrap(), 4);

        // Side::Left vs Side::Right at repeated interior knot
        assert_eq!(find_span_side(4, 2, 0.0, &knots, Side::Left).unwrap(), 2);
        assert_eq!(find_span_side(4, 2, 0.0, &knots, Side::Right).unwrap(), 2);
        assert_eq!(find_span_side(4, 2, 0.5, &knots, Side::Left).unwrap(), 2);
        assert_eq!(find_span_side(4, 2, 0.5, &knots, Side::Right).unwrap(), 4);
        assert_eq!(find_span_side(4, 2, 0.25, &knots, Side::Left).unwrap(), 2);
        assert_eq!(find_span_side(4, 2, 1.0, &knots, Side::Left).unwrap(), 4);

        // Exact multiplicity
        assert_eq!(find_span_mult(4, 2, 0.0, &knots).unwrap(), (2, 3));
        assert_eq!(find_span_mult(4, 2, 0.25, &knots).unwrap(), (2, 0));
        assert_eq!(find_span_mult(4, 2, 0.5, &knots).unwrap(), (4, 2));
        assert_eq!(find_span_mult(4, 2, 1.0, &knots).unwrap(), (4, 3));
    }

    #[test]
    fn test_find_span_out_of_domain() {
        let knots = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        assert!(matches!(
            find_span(2, 2, -0.01, &knots),
            Err(NurbsError::ParameterOutOfDomain { .. })
        ));
        assert!(matches!(
            find_span(2, 2, 1.01, &knots),
            Err(NurbsError::ParameterOutOfDomain { .. })
        ));
        assert!(matches!(
            find_span(2, 2, f64::NAN, &knots),
            Err(NurbsError::ParameterOutOfDomain { .. })
        ));
        assert!(matches!(
            find_span(2, 2, f64::INFINITY, &knots),
            Err(NurbsError::ParameterOutOfDomain { .. })
        ));
        assert!(matches!(
            find_span(2, 2, f64::NEG_INFINITY, &knots),
            Err(NurbsError::ParameterOutOfDomain { .. })
        ));
    }

    #[test]
    fn test_find_span_error_paths() {
        let short_knots = [0.0, 0.0, 1.0, 1.0];
        assert!(matches!(
            find_span(2, 2, 0.5, &short_knots),
            Err(NurbsError::InvalidKnotVectorLength {
                expected: 6,
                actual: 4
            })
        ));

        let equal_domain = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        assert!(matches!(
            find_span(2, 2, 1.0, &equal_domain),
            Err(NurbsError::DegenerateDomain { .. })
        ));
        let inverted_domain = [0.0, 0.0, 2.0, 1.0, 1.0, 1.0];
        assert!(matches!(
            find_span(2, 2, 1.5, &inverted_domain),
            Err(NurbsError::DegenerateDomain { .. })
        ));
        let nan_domain = [0.0, 0.0, f64::NAN, 1.0, 1.0, 1.0];
        assert!(matches!(
            find_span(2, 2, 0.5, &nan_domain),
            Err(NurbsError::DegenerateDomain { .. })
        ));
        let inf_domain = [0.0, 0.0, 0.0, f64::INFINITY, f64::INFINITY, f64::INFINITY];
        assert!(matches!(
            find_span(2, 2, 0.5, &inf_domain),
            Err(NurbsError::DegenerateDomain { .. })
        ));

        let non_monotonic = [0.0, 0.0, 0.0, 0.8, 0.2, 1.0, 1.0, 1.0];
        assert!(matches!(
            find_span(4, 2, 0.5, &non_monotonic),
            Err(NurbsError::NonMonotonicKnotVector { index: 3, .. })
        ));

        let nan_interior = [0.0, 0.0, 0.0, f64::NAN, 1.0, 1.0, 1.0];
        assert!(matches!(
            find_span(3, 2, 0.5, &nan_interior),
            Err(NurbsError::NonFiniteValue {
                context: "knots",
                index: 3,
                ..
            })
        ));
    }

    #[test]
    fn test_basis_funs_partition_of_unity_and_exact_values() {
        // Example from Piegl & Tiller (Example 2.3): p = 2, U = {0,0,0,1,2,3,4,4,5,5,5}, u = 2.5
        let knots = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0];
        let span = find_span(7, 2, 2.5, &knots).unwrap();
        assert_eq!(span, 4);

        let n = basis_funs(span, 2.5, 2, &knots).unwrap();
        assert!((n[0] - 0.125).abs() < 1e-14);
        assert!((n[1] - 0.75).abs() < 1e-14);
        assert!((n[2] - 0.125).abs() < 1e-14);
        let sum: f64 = n.iter().sum();
        assert!((sum - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_basis_funs_degree_zero_and_c0_multiplicity_exact() {
        let knots_p0 = [0.0, 0.5, 1.0];
        let span0 = find_span(1, 0, 0.25, &knots_p0).unwrap();
        assert_eq!(span0, 0);
        let b0 = basis_funs(span0, 0.25, 0, &knots_p0).unwrap();
        assert_eq!(b0, vec![1.0]);

        let knots_c0 = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0];
        let span = find_span(6, 3, 0.5, &knots_c0).unwrap();
        assert_eq!(span, 6);
        let b = basis_funs(span, 0.5, 3, &knots_c0).unwrap();
        assert_eq!(b, vec![1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_basis_funs_high_degree_above_stack_limit() {
        let p = 18;
        let mut knots = vec![0.0; p + 1];
        knots.extend(std::iter::repeat_n(1.0, p + 1));

        let u = 0.5;
        let span = find_span(p, p, u, &knots).unwrap();
        assert_eq!(span, p);
        let b = basis_funs(span, u, p, &knots).unwrap();
        assert_eq!(b.len(), p + 1);
        assert!(b.iter().all(|&v| v >= 0.0));
        let sum: f64 = b.iter().sum();
        assert!((sum - 1.0).abs() < 1e-14);
        let expected_end = 0.5_f64.powi(p as i32);
        assert!((b[0] - expected_end).abs() < 1e-15);
        assert!((b[p] - expected_end).abs() < 1e-15);
    }

    #[test]
    fn test_basis_funs_validation_errors() {
        let knots = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];

        assert!(matches!(
            basis_funs(1, 0.5, 2, &knots),
            Err(NurbsError::InvalidSpan {
                span: 1,
                degree: 2,
                knots_len: 6
            })
        ));
        assert!(matches!(
            basis_funs(4, 0.5, 2, &knots),
            Err(NurbsError::InvalidSpan {
                span: 4,
                degree: 2,
                knots_len: 6
            })
        ));

        let mut ok3 = [0.0; 3];
        let mut short2 = [0.0; 2];
        assert!(matches!(
            basis_funs_into(2, 0.5, 2, &knots, &mut short2, &mut ok3, &mut [0.0; 3]),
            Err(NurbsError::OutputBufferMismatch {
                expected: 3,
                actual: 2
            })
        ));
        assert!(matches!(
            basis_funs_into(2, 0.5, 2, &knots, &mut ok3, &mut short2, &mut [0.0; 3]),
            Err(NurbsError::OutputBufferMismatch {
                expected: 3,
                actual: 2
            })
        ));
        assert!(matches!(
            basis_funs_into(2, 0.5, 2, &knots, &mut ok3, &mut [0.0; 3], &mut short2),
            Err(NurbsError::OutputBufferMismatch {
                expected: 3,
                actual: 2
            })
        ));
    }

    #[test]
    fn test_all_basis_funs_matches_basis_funs_per_degree() {
        // Ex. 2.3: U = {0,0,0,1,2,3,4,4,5,5,5}, u = 2.5, p = 2, span = 4
        let knots = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0];
        let p = 2;
        let span = find_span(7, p, 2.5, &knots).unwrap();
        let tbl = all_basis_funs(span, 2.5, p, &knots).unwrap();
        let stride = p + 1;

        for j in 0..=p {
            let expected = basis_funs(span, 2.5, j, &knots).unwrap();
            let mut sum = 0.0;
            for r in 0..=j {
                let val = tbl[r * stride + j];
                assert!((val - expected[r]).abs() < 1e-15);
                assert!(val >= 0.0);
                sum += val;
            }
            assert!((sum - 1.0).abs() < 1e-14);
            for r in (j + 1)..=p {
                assert_eq!(tbl[r * stride + j], 0.0);
            }
        }

        // Degree 0
        let tbl0 = all_basis_funs(0, 0.25, 0, &[0.0, 0.5, 1.0]).unwrap();
        assert_eq!(tbl0, vec![1.0]);
    }

    #[test]
    fn test_ders_basis_funs_example_2_3_and_properties() {
        // Piegl & Tiller Ex. 2.3: U = {0,0,0,1,2,3,4,4,5,5,5}, u = 2.5, p = 2, span = 4
        let knots = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0];
        let span = find_span(7, 2, 2.5, &knots).unwrap();
        // Request order = 4 > degree = 2 to test zero-fill for k > p
        let ders = ders_basis_funs(span, 2.5, 2, 4, &knots).unwrap();
        let stride = 3;

        // k = 0: [0.125, 0.75, 0.125]
        assert!((ders[0] - 0.125).abs() < 1e-14);
        assert!((ders[1] - 0.75).abs() < 1e-14);
        assert!((ders[2] - 0.125).abs() < 1e-14);

        // k = 1: [-0.5, 0.0, 0.5]
        assert!((ders[stride] - (-0.5)).abs() < 1e-14);
        assert!(ders[stride + 1].abs() < 1e-14);
        assert!((ders[stride + 2] - 0.5).abs() < 1e-14);

        // k = 2: [1.0, -2.0, 1.0] (constant across span [2, 3))
        assert!((ders[2 * stride] - 1.0).abs() < 1e-14);
        assert!((ders[2 * stride + 1] - (-2.0)).abs() < 1e-14);
        assert!((ders[2 * stride + 2] - 1.0).abs() < 1e-14);

        // Verify k = p row is constant at another point in the same span
        let ders_other = ders_basis_funs(span, 2.8, 2, 2, &knots).unwrap();
        for j in 0..3 {
            assert!((ders_other[2 * stride + j] - ders[2 * stride + j]).abs() < 1e-14);
        }

        // k = 3, 4 (> p) must be identically 0.0
        for k in 3..=4 {
            for j in 0..3 {
                assert_eq!(ders[k * stride + j], 0.0);
            }
        }

        // Partition of unity derivatives: sum_j N^(k) == 0 for k >= 1
        for k in 1..=2 {
            let s: f64 = ders[k * stride..(k + 1) * stride].iter().sum();
            assert!(s.abs() < 1e-14);
        }

        // order == 0 matches basis_funs
        let d0 = ders_basis_funs(span, 2.5, 2, 0, &knots).unwrap();
        let bf = basis_funs(span, 2.5, 2, &knots).unwrap();
        assert_eq!(d0, bf);
    }

    #[test]
    fn test_one_basis_fun_and_ders_one_basis_fun_parity() {
        let knots = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0];
        let p = 2;
        let n = knots.len() - p - 2; // 7

        // Check interior parameter against A2.2 and A2.3 for all i = 0..=n
        for &u in &[0.0, 0.5, 2.5, 4.0, 4.5] {
            let span = find_span(n, p, u, &knots).unwrap();
            let bf = basis_funs(span, u, p, &knots).unwrap();
            let ders_all = ders_basis_funs(span, u, p, 3, &knots).unwrap();
            let stride = p + 1;

            for i in 0..=n {
                let v = one_basis_fun(p, &knots, i, u).unwrap();
                let dv = ders_one_basis_fun(p, &knots, i, u, 3).unwrap();
                if i + p >= span && i <= span {
                    let j = i + p - span;
                    assert!((v - bf[j]).abs() < 1e-14, "u={u}, i={i}");
                    for k in 0..=3 {
                        assert!(
                            (dv[k] - ders_all[k * stride + j]).abs() < 1e-14,
                            "u={u}, i={i}, k={k}"
                        );
                    }
                } else {
                    assert_eq!(v, 0.0);
                    assert_eq!(dv, vec![0.0; 4]);
                }
            }
        }

        // Upper endpoint u = U[m]: A2.4 returns 1.0 for i = n, while printed A2.5 returns all zeros!
        let u_max = knots[knots.len() - 1];
        assert_eq!(one_basis_fun(p, &knots, n, u_max).unwrap(), 1.0);
        assert_eq!(
            ders_one_basis_fun(p, &knots, n, u_max, 2).unwrap(),
            vec![0.0, 0.0, 0.0]
        );

        // Upper boundary with multiplicity > p + 1 triggers the walk-left branch:
        // p = 2, n = 3 (4 ctrlpts), U = [0, 0, 0, 1, 1, 1, 1] -> u_max = U[4] = 1.0, U[3] = 1.0 -> span = 2
        let extra_end = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        assert_eq!(find_span(3, 2, 1.0, &extra_end).unwrap(), 2);
        assert_eq!(find_span_unchecked(3, 2, 1.0, &extra_end), 2);

        // Unclamped knot vector contract for A2.4:
        // U = [0..7], p = 2, n = 4: u = 5.0 = U[n+1] lies inside N_{4,2}'s support [4, 7) -> 0.5,
        // matching A2.2; while at u = U[m] = 7.0 (outside [u_p, u_{n+1}]), book's U[m] shortcut returns 1.0.
        let unclamped = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        assert!((one_basis_fun(2, &unclamped, 4, 5.0).unwrap() - 0.5).abs() < 1e-14);
        assert!((one_basis_fun(2, &unclamped, 3, 5.0).unwrap() - 0.5).abs() < 1e-14);
        assert_eq!(one_basis_fun(2, &unclamped, 2, 5.0).unwrap(), 0.0);
        assert_eq!(one_basis_fun(2, &unclamped, 4, 7.0).unwrap(), 1.0);

        // InvalidBasisIndex error
        assert!(matches!(
            one_basis_fun(p, &knots, n + 1, 2.5),
            Err(NurbsError::InvalidBasisIndex { .. })
        ));
        assert!(matches!(
            ders_one_basis_fun(p, &knots, n + 1, 2.5, 2),
            Err(NurbsError::InvalidBasisIndex { .. })
        ));
    }
}
