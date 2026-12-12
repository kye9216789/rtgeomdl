//! NURBS and B-spline curve representation and parallel evaluation.
//!
//! Independently implemented from *The NURBS Book* (Piegl & Tiller, 2nd ed.):
//! - Algorithm A3.1 (non-rational B-spline curve point)
//! - Algorithm A4.1 (rational NURBS curve point via homogeneous coordinates)

use rayon::prelude::*;

use crate::basis::{basis_funs_into, find_span};
use crate::error::NurbsError;

/// Stack buffer capacity for common curve degrees (avoids per-point heap allocations).
const STACK_DEGREE_LIMIT: usize = 16;

/// Minimum batch size before engaging Rayon parallelism.
const PARALLEL_THRESHOLD: usize = 512;

/// Number of parameter samples processed per Rayon work chunk.
const PARALLEL_CHUNK_SIZE: usize = 128;

/// A general `D`-dimensional B-spline or rational NURBS curve.
///
/// Control points are stored in contiguous row-major order `[p0_x, p0_y, ..., p1_x, p1_y, ...]`
/// of length `num_ctrlpts * dim` for cache locality and zero-copy interop with NumPy arrays.
#[derive(Debug, Clone, PartialEq)]
pub struct NurbsCurve {
    degree: usize,
    dim: usize,
    ctrlpts: Vec<f64>,
    knots: Vec<f64>,
    weights: Option<Vec<f64>>,
}

impl NurbsCurve {
    /// Constructs a validated `NurbsCurve` from a flat row-major control-point buffer.
    ///
    /// # Arguments
    /// - `degree`: Polynomial degree `p >= 1` (`degree < num_ctrlpts`).
    /// - `dim`: Spatial dimension `D >= 1` (e.g., 2 for 2D, 3 for 3D).
    /// - `ctrlpts`: Flat row-major control points of length `num_ctrlpts * dim`.
    /// - `knots`: Non-decreasing knot vector of length `num_ctrlpts + degree + 1`.
    /// - `weights`: Optional strictly positive weights of length `num_ctrlpts`.
    ///   Pass `None` for a non-rational B-spline curve.
    pub fn new(
        degree: usize,
        dim: usize,
        ctrlpts: Vec<f64>,
        knots: Vec<f64>,
        weights: Option<Vec<f64>>,
    ) -> Result<Self, NurbsError> {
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

        let num_ctrlpts = ctrlpts.len() / dim;
        if degree == 0 || degree >= num_ctrlpts {
            return Err(NurbsError::InvalidDegree {
                degree,
                num_ctrlpts,
            });
        }

        for (index, &value) in ctrlpts.iter().enumerate() {
            if !value.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "ctrlpts",
                    index,
                    value,
                });
            }
        }

        let expected_knots = num_ctrlpts + degree + 1;
        if knots.len() != expected_knots {
            return Err(NurbsError::InvalidKnotVectorLength {
                expected: expected_knots,
                actual: knots.len(),
            });
        }
        for (index, &value) in knots.iter().enumerate() {
            if !value.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "knots",
                    index,
                    value,
                });
            }
            if index > 0 && knots[index - 1] > value {
                return Err(NurbsError::NonMonotonicKnotVector {
                    index: index - 1,
                    prev: knots[index - 1],
                    next: value,
                });
            }
        }

        let u_min = knots[degree];
        let u_max = knots[num_ctrlpts];
        if u_min >= u_max {
            return Err(NurbsError::DegenerateDomain {
                start: u_min,
                end: u_max,
            });
        }

        // Enforce maximum knot multiplicity <= degree + 1 (rejects zero-support basis
        // functions that make collocation matrices singular and break knot ops).
        let mut run_len = 1usize;
        for idx in 1..knots.len() {
            if knots[idx] == knots[idx - 1] {
                run_len += 1;
                if run_len > degree + 1 {
                    return Err(NurbsError::KnotMultiplicityTooHigh {
                        knot: knots[idx],
                        multiplicity: run_len,
                        max_allowed: degree + 1,
                    });
                }
            } else {
                run_len = 1;
            }
        }

        if let Some(ref w) = weights {
            if w.len() != num_ctrlpts {
                return Err(NurbsError::InvalidWeightsLength {
                    expected: num_ctrlpts,
                    actual: w.len(),
                });
            }
            for (index, &weight) in w.iter().enumerate() {
                if !weight.is_finite() || weight <= 0.0 {
                    return Err(NurbsError::NonPositiveWeight { index, weight });
                }
            }
        }

        Ok(Self {
            degree,
            dim,
            ctrlpts,
            knots,
            weights,
        })
    }

    /// Convenience constructor from fixed-dimension control point arrays (e.g. `&[[f64; 3]]`).
    pub fn from_points<const D: usize>(
        degree: usize,
        points: &[[f64; D]],
        knots: Vec<f64>,
        weights: Option<Vec<f64>>,
    ) -> Result<Self, NurbsError> {
        let mut flat = Vec::with_capacity(points.len() * D);
        for pt in points {
            flat.extend_from_slice(pt);
        }
        Self::new(degree, D, flat, knots, weights)
    }

    /// Curve polynomial degree `p`.
    #[inline]
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Spatial dimension `D`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of control points (`n + 1`).
    #[inline]
    pub fn num_ctrlpts(&self) -> usize {
        self.ctrlpts.len() / self.dim
    }

    /// Returns `true` if this curve has explicit rational weights.
    #[inline]
    pub fn is_rational(&self) -> bool {
        self.weights.is_some()
    }

    /// Returns `true` if the knot vector is clamped at both ends (multiplicity `degree + 1`).
    #[inline]
    pub fn is_clamped(&self) -> bool {
        crate::knot::is_clamped(&self.knots, self.degree)
    }

    /// Valid evaluation parameter domain `(u_min, u_max)`.
    #[inline]
    pub fn domain(&self) -> (f64, f64) {
        (self.knots[self.degree], self.knots[self.num_ctrlpts()])
    }

    /// Flat row-major control points slice of length `num_ctrlpts * dim`.
    #[inline]
    pub fn ctrlpts(&self) -> &[f64] {
        &self.ctrlpts
    }

    /// Knot vector slice.
    #[inline]
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    /// Optional weights slice.
    #[inline]
    pub fn weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }

    /// Evaluates the curve at a single parameter `u`, returning a point of length `dim`.
    pub fn eval(&self, u: f64) -> Result<Vec<f64>, NurbsError> {
        let mut out = vec![0.0; self.dim];
        self.eval_into(u, &mut out)?;
        Ok(out)
    }

    /// Evaluates the curve at a single parameter `u` into `out` (length must be `dim`).
    pub fn eval_into(&self, u: f64, out: &mut [f64]) -> Result<(), NurbsError> {
        if out.len() != self.dim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: self.dim,
                actual: out.len(),
            });
        }

        if self.degree <= STACK_DEGREE_LIMIT {
            let mut basis = [0.0; STACK_DEGREE_LIMIT + 1];
            let mut left = [0.0; STACK_DEGREE_LIMIT + 1];
            let mut right = [0.0; STACK_DEGREE_LIMIT + 1];
            self.eval_with_scratch(u, out, &mut basis, &mut left, &mut right)
        } else {
            let len = self.degree + 1;
            let mut basis = vec![0.0; len];
            let mut left = vec![0.0; len];
            let mut right = vec![0.0; len];
            self.eval_with_scratch(u, out, &mut basis, &mut left, &mut right)
        }
    }

    /// Evaluates the curve at every parameter in `params`, returning a flat row-major
    /// `Vec<f64>` of length `params.len() * dim`.
    ///
    /// Uses Rayon parallelism automatically for large batches.
    pub fn eval_batch(&self, params: &[f64]) -> Result<Vec<f64>, NurbsError> {
        let mut out = vec![0.0; params.len() * self.dim];
        self.eval_batch_into(params, &mut out)?;
        Ok(out)
    }

    /// Evaluates the curve at every parameter in `params` into `out`
    /// (length must equal `params.len() * dim`).
    ///
    /// Uses Rayon parallelism automatically when `params.len() >= 512`.
    pub fn eval_batch_into(&self, params: &[f64], out: &mut [f64]) -> Result<(), NurbsError> {
        let expected = params.len() * self.dim;
        if out.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: out.len(),
            });
        }
        if params.is_empty() {
            return Ok(());
        }

        if params.len() < PARALLEL_THRESHOLD {
            self.eval_chunk(params, out)
        } else {
            let out_chunk_len = PARALLEL_CHUNK_SIZE * self.dim;
            params
                .par_chunks(PARALLEL_CHUNK_SIZE)
                .zip(out.par_chunks_mut(out_chunk_len))
                .try_for_each(|(u_chunk, out_chunk)| self.eval_chunk(u_chunk, out_chunk))
        }
    }

    fn eval_chunk(&self, params: &[f64], out: &mut [f64]) -> Result<(), NurbsError> {
        if self.degree <= STACK_DEGREE_LIMIT {
            let mut basis = [0.0; STACK_DEGREE_LIMIT + 1];
            let mut left = [0.0; STACK_DEGREE_LIMIT + 1];
            let mut right = [0.0; STACK_DEGREE_LIMIT + 1];
            for (&u, pt_out) in params.iter().zip(out.chunks_exact_mut(self.dim)) {
                self.eval_with_scratch(u, pt_out, &mut basis, &mut left, &mut right)?;
            }
        } else {
            let len = self.degree + 1;
            let mut basis = vec![0.0; len];
            let mut left = vec![0.0; len];
            let mut right = vec![0.0; len];
            for (&u, pt_out) in params.iter().zip(out.chunks_exact_mut(self.dim)) {
                self.eval_with_scratch(u, pt_out, &mut basis, &mut left, &mut right)?;
            }
        }
        Ok(())
    }

    #[inline]
    fn eval_with_scratch(
        &self,
        u: f64,
        out: &mut [f64],
        basis: &mut [f64],
        left: &mut [f64],
        right: &mut [f64],
    ) -> Result<(), NurbsError> {
        let n = self.num_ctrlpts() - 1;
        let p = self.degree;
        let span = find_span(n, p, u, &self.knots)?;
        basis_funs_into(span, u, p, &self.knots, basis, left, right)?;

        out.fill(0.0);
        let first_cp = span - p;
        let dim = self.dim;

        match &self.weights {
            None => {
                for (j, &n_j) in basis[..=p].iter().enumerate() {
                    let cp_offset = (first_cp + j) * dim;
                    let cp = &self.ctrlpts[cp_offset..cp_offset + dim];
                    for (acc, &coord) in out.iter_mut().zip(cp.iter()) {
                        *acc += n_j * coord;
                    }
                }
            }
            Some(weights) => {
                let mut w_sum = 0.0;
                for (j, &n_j) in basis[..=p].iter().enumerate() {
                    let cp_idx = first_cp + j;
                    let nw = n_j * weights[cp_idx];
                    w_sum += nw;
                    let cp_offset = cp_idx * dim;
                    let cp = &self.ctrlpts[cp_offset..cp_offset + dim];
                    for (acc, &coord) in out.iter_mut().zip(cp.iter()) {
                        *acc += nw * coord;
                    }
                }
                if !w_sum.is_finite() || w_sum == 0.0 {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                }
                let inv_w = 1.0 / w_sum;
                for acc in out.iter_mut() {
                    *acc *= inv_w;
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_1_SQRT_2;

    #[test]
    fn test_2d_rational_quarter_circle_exact() {
        let curve = NurbsCurve::from_points(
            2,
            &[[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            Some(vec![1.0, FRAC_1_SQRT_2, 1.0]),
        )
        .unwrap();

        // Check endpoints
        let p0 = curve.eval(0.0).unwrap();
        let p1 = curve.eval(1.0).unwrap();
        assert!((p0[0] - 1.0).abs() < 1e-14 && p0[1].abs() < 1e-14);
        assert!(p1[0].abs() < 1e-14 && (p1[1] - 1.0).abs() < 1e-14);

        // Check midpoint = (sqrt(2)/2, sqrt(2)/2)
        let pm = curve.eval(0.5).unwrap();
        assert!((pm[0] - FRAC_1_SQRT_2).abs() < 1e-14);
        assert!((pm[1] - FRAC_1_SQRT_2).abs() < 1e-14);

        // Verify unit radius across 1000 points (also exercises Rayon parallel path)
        let n = 1000;
        let params: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        let pts = curve.eval_batch(&params).unwrap();
        assert_eq!(pts.len(), n * 2);

        for (i, chunk) in pts.chunks_exact(2).enumerate() {
            let r = (chunk[0] * chunk[0] + chunk[1] * chunk[1]).sqrt();
            assert!(
                (r - 1.0).abs() < 1e-14,
                "point {i}: radius {r} != 1.0 (pt = {chunk:?})"
            );
            // Batch must match single eval
            let single = curve.eval(params[i]).unwrap();
            assert!((chunk[0] - single[0]).abs() < 1e-15);
            assert!((chunk[1] - single[1]).abs() < 1e-15);
        }
    }

    #[test]
    fn test_3d_non_rational_cubic_bspline() {
        let curve = NurbsCurve::from_points(
            3,
            &[
                [0.0, 0.0, 0.0],
                [1.0, 2.0, 0.5],
                [2.0, 0.0, 1.0],
                [3.0, 2.0, 1.5],
                [4.0, 0.0, 2.0],
            ],
            vec![0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap();

        assert!(!curve.is_rational());
        assert_eq!(curve.domain(), (0.0, 1.0));
        assert_eq!(curve.eval(0.0).unwrap(), vec![0.0, 0.0, 0.0]);
        assert_eq!(curve.eval(1.0).unwrap(), vec![4.0, 0.0, 2.0]);

        // Analytic interior span values:
        // At u = 0.5 (knots = {0,0,0,0, 0.5, 1,1,1,1}), non-zero basis on span 4 are
        // N_{1,3}(0.5) = 0.25, N_{2,3}(0.5) = 0.5, N_{3,3}(0.5) = 0.25, N_{4,3}(0.5) = 0.0.
        let p_mid = curve.eval(0.5).unwrap();
        assert!((p_mid[0] - 2.0).abs() < 1e-14);
        assert!((p_mid[1] - 1.0).abs() < 1e-14);
        assert!((p_mid[2] - 1.0).abs() < 1e-14);

        // At u = 0.25 (span 3): N_{0,3}=1/8, N_{1,3}=19/32, N_{2,3}=1/4, N_{3,3}=1/32
        // x = 19/32 + 2/4 + 3/32 = 38/32 = 1.1875
        // y = 2*(19/32) + 2*(1/32) = 40/32 = 1.25
        // z = 0.5*(19/32) + 1.0*(1/4) + 1.5*(1/32) = 19/32 = 0.59375
        let p_q1 = curve.eval(0.25).unwrap();
        assert!((p_q1[0] - 1.1875).abs() < 1e-14);
        assert!((p_q1[1] - 1.25).abs() < 1e-14);
        assert!((p_q1[2] - 0.59375).abs() < 1e-14);
    }

    #[test]
    fn test_degree_1_polyline_and_unclamped_and_high_degree() {
        // Degree 1 polyline
        let poly = NurbsCurve::from_points(
            1,
            &[[0.0, 0.0], [2.0, 4.0], [6.0, 0.0]],
            vec![0.0, 0.0, 0.5, 1.0, 1.0],
            None,
        )
        .unwrap();
        let p = poly.eval(0.25).unwrap();
        assert!((p[0] - 1.0).abs() < 1e-14);
        assert!((p[1] - 2.0).abs() < 1e-14);
        let p2 = poly.eval(0.75).unwrap();
        assert!((p2[0] - 4.0).abs() < 1e-14);
        assert!((p2[1] - 2.0).abs() < 1e-14);

        // Unclamped uniform quadratic B-spline on domain [2, 5]:
        // U = [0, 1, 2, 3, 4, 5, 6, 7], n = 4 (5 ctrlpts), p = 2
        // At u = 2.0: N_{0,2}(2)=0.5, N_{1,2}(2)=0.5, N_{2,2}(2)=0 -> midpoint of P0, P1
        // At u = 5.0: N_{3,2}(5)=0.5, N_{4,2}(5)=0.5 -> midpoint of P3, P4
        let unclamped = NurbsCurve::from_points(
            2,
            &[[0.0, 0.0], [2.0, 4.0], [4.0, 0.0], [6.0, 4.0], [8.0, 0.0]],
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            None,
        )
        .unwrap();
        assert_eq!(unclamped.domain(), (2.0, 5.0));
        let u_start = unclamped.eval(2.0).unwrap();
        assert!((u_start[0] - 1.0).abs() < 1e-14);
        assert!((u_start[1] - 2.0).abs() < 1e-14);
        let u_end = unclamped.eval(5.0).unwrap();
        assert!((u_end[0] - 7.0).abs() < 1e-14);
        assert!((u_end[1] - 2.0).abs() < 1e-14);

        // High degree p = 17 (> STACK_DEGREE_LIMIT = 16) exercises heap scratch path
        // Linear control polygon P_i = [i / p, 2 * i / p] reproduces line C(u) = [u, 2u] exactly!
        let p = 17;
        let pts: Vec<[f64; 2]> = (0..=p)
            .map(|i| {
                let t = i as f64 / p as f64;
                [t, 2.0 * t]
            })
            .collect();
        let mut knots = vec![0.0; p + 1];
        knots.extend(std::iter::repeat_n(1.0, p + 1));
        let high_deg = NurbsCurve::from_points(p, &pts, knots, None).unwrap();

        let params: Vec<f64> = (0..600).map(|i| i as f64 / 599.0).collect();
        let batch = high_deg.eval_batch(&params).unwrap();
        for (i, &u) in params.iter().enumerate() {
            let x = batch[2 * i];
            let y = batch[2 * i + 1];
            assert!((x - u).abs() < 1e-13);
            assert!((y - 2.0 * u).abs() < 1e-13);
        }
        let single = high_deg.eval(0.37).unwrap();
        assert!((single[0] - 0.37).abs() < 1e-13);
        assert!((single[1] - 0.74).abs() < 1e-13);
    }

    #[test]
    fn test_rational_invariants_and_extreme_weights() {
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 2.5, 0.5],
            [2.5, 1.0, 2.0],
            [4.0, -1.0, 1.5],
            [5.5, 2.0, 3.0],
        ];
        let knots = vec![0.0, 0.0, 0.0, 0.0, 0.4, 1.0, 1.0, 1.0, 1.0];

        // 1. Uniform weights == non-rational to machine precision (1e-15)
        let non_rat = NurbsCurve::from_points(3, &pts, knots.clone(), None).unwrap();
        let unit_w = NurbsCurve::from_points(3, &pts, knots.clone(), Some(vec![1.0; 5])).unwrap();
        let const_w = NurbsCurve::from_points(3, &pts, knots.clone(), Some(vec![3.7; 5])).unwrap();

        for k in 0..=20 {
            let u = k as f64 / 20.0;
            let p_nr = non_rat.eval(u).unwrap();
            let p_uw = unit_w.eval(u).unwrap();
            let p_cw = const_w.eval(u).unwrap();
            for d in 0..3 {
                assert!((p_nr[d] - p_uw[d]).abs() <= 1e-15);
                assert!((p_nr[d] - p_cw[d]).abs() <= 1e-14);
            }
        }

        // 2. Weight scale invariance: w_i -> c * w_i leaves C(u) unchanged
        let base_w = vec![1.0, 0.4, 2.7, 0.9, 1.5];
        let c_base = NurbsCurve::from_points(3, &pts, knots.clone(), Some(base_w.clone())).unwrap();
        for &scale in &[1e-6_f64, 7.3_f64, 1e6_f64] {
            let scaled_w: Vec<f64> = base_w.iter().map(|&w| w * scale).collect();
            let c_scaled = NurbsCurve::from_points(3, &pts, knots.clone(), Some(scaled_w)).unwrap();
            for k in 0..=20 {
                let u = k as f64 / 20.0;
                let a = c_base.eval(u).unwrap();
                let b = c_scaled.eval(u).unwrap();
                for d in 0..3 {
                    assert!((a[d] - b[d]).abs() < 1e-13);
                }
            }
        }

        // 3. Extreme weight ratio w = [1.0, 1e8, 1.0]
        let w_hi = 1e8_f64;
        let extreme = NurbsCurve::from_points(
            2,
            &[[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            Some(vec![1.0, w_hi, 1.0]),
        )
        .unwrap();
        // Exact endpoints
        assert_eq!(extreme.eval(0.0).unwrap(), vec![0.0, 0.0]);
        assert_eq!(extreme.eval(1.0).unwrap(), vec![2.0, 0.0]);
        // At u = 0.5: basis = [0.25, 0.5, 0.25] -> C(0.5) = (0.25*P0 + 0.5*w_hi*P1 + 0.25*P2) / (0.5 + 0.5*w_hi)
        let mid = extreme.eval(0.5).unwrap();
        let denom = 0.5 + 0.5 * w_hi;
        let expected_x = (0.5 * w_hi * 1.0 + 0.25 * 2.0) / denom;
        let expected_y = (0.5 * w_hi * 2.0) / denom;
        assert!((mid[0] - expected_x).abs() < 1e-14);
        assert!((mid[1] - expected_y).abs() < 1e-14);

        // 4. Defensive ZeroRationalDenominator guard via subnormal underflow
        let tiny = f64::from_bits(1); // ~5e-324, finite and strictly > 0.0
        let subnormal = NurbsCurve::from_points(
            2,
            &[[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            Some(vec![tiny, tiny, tiny]),
        )
        .unwrap();
        assert!(matches!(
            subnormal.eval(0.5),
            Err(NurbsError::ZeroRationalDenominator { u }) if u == 0.5
        ));
    }

    #[test]
    fn test_validation_errors() {
        // Non-positive weight
        let err = NurbsCurve::from_points(
            2,
            &[[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            Some(vec![1.0, 0.0, 1.0]),
        )
        .unwrap_err();
        assert!(matches!(err, NurbsError::NonPositiveWeight { index: 1, .. }));

        // Non-monotonic knots
        let err = NurbsCurve::from_points(
            2,
            &[[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]],
            vec![0.0, 0.0, 0.5, 0.2, 1.0, 1.0],
            None,
        )
        .unwrap_err();
        assert!(matches!(err, NurbsError::NonMonotonicKnotVector { .. }));

        // Knot multiplicity > degree + 1
        let err = NurbsCurve::from_points(
            2,
            &[[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            NurbsError::KnotMultiplicityTooHigh {
                multiplicity: 4,
                max_allowed: 3,
                ..
            }
        ));

        // InvalidDimension, ControlPointsShapeMismatch, InvalidWeightsLength, DegenerateDomain, NaN ctrlpts
        assert!(matches!(
            NurbsCurve::new(1, 0, vec![0.0, 1.0], vec![0.0, 0.0, 1.0, 1.0], None),
            Err(NurbsError::InvalidDimension { dim: 0 })
        ));
        assert!(matches!(
            NurbsCurve::new(1, 2, vec![0.0, 1.0, 2.0], vec![0.0, 0.0, 1.0, 1.0], None),
            Err(NurbsError::ControlPointsShapeMismatch { dim: 2, actual: 3 })
        ));
        assert!(matches!(
            NurbsCurve::from_points(
                2,
                &[[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]],
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                Some(vec![1.0, 1.0]),
            ),
            Err(NurbsError::InvalidWeightsLength {
                expected: 3,
                actual: 2
            })
        ));
        assert!(matches!(
            NurbsCurve::from_points(
                2,
                &[[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]],
                vec![0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                None,
            ),
            Err(NurbsError::DegenerateDomain { .. })
        ));
        assert!(matches!(
            NurbsCurve::from_points(
                2,
                &[[0.0, f64::NAN], [1.0, 1.0], [2.0, 0.0]],
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                None,
            ),
            Err(NurbsError::NonFiniteValue {
                context: "ctrlpts",
                index: 1,
                ..
            })
        ));

        // eval_into / eval_batch_into OutputBufferMismatch & parallel batch error propagation
        let valid = NurbsCurve::from_points(
            2,
            &[[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap();
        assert!(valid.is_clamped());
        let mut short_out = [0.0; 1];
        assert!(matches!(
            valid.eval_into(0.5, &mut short_out),
            Err(NurbsError::OutputBufferMismatch {
                expected: 2,
                actual: 1
            })
        ));
        assert!(matches!(
            valid.eval_batch_into(&[0.0, 0.5], &mut short_out),
            Err(NurbsError::OutputBufferMismatch {
                expected: 4,
                actual: 1
            })
        ));

        let mut bad_parallel: Vec<f64> = (0..600).map(|i| i as f64 / 599.0).collect();
        bad_parallel[400] = 1.5;
        assert!(matches!(
            valid.eval_batch(&bad_parallel),
            Err(NurbsError::ParameterOutOfDomain { .. })
        ));
    }

    #[test]
    fn test_dim_1_dim_4_rayon_boundaries_and_rational_high_degree() {
        // dim = 1 quadratic
        let c1 = NurbsCurve::from_points(
            2,
            &[[0.0], [1.0], [2.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap();
        assert!((c1.eval(0.5).unwrap()[0] - 1.0).abs() < 1e-14);

        // dim = 4 rational curve at Rayon threshold boundaries (511, 512, 513, 640)
        let c4 = NurbsCurve::from_points(
            2,
            &[[0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            Some(vec![1.0, 2.0, 1.0]),
        )
        .unwrap();
        for n in [511usize, 512, 513, 640] {
            let params: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
            let batch = c4.eval_batch(&params).unwrap();
            assert_eq!(batch.len(), n * 4);
            for (idx, &u) in params.iter().enumerate().step_by(73) {
                let single = c4.eval(u).unwrap();
                for d in 0..4 {
                    assert!((batch[idx * 4 + d] - single[d]).abs() < 1e-15);
                }
            }
        }

        // Rational p = 17 (heap scratch path + rational weights)
        let p = 17;
        let pts: Vec<[f64; 2]> = (0..=p)
            .map(|i| {
                let t = i as f64 / p as f64;
                [t, t * t]
            })
            .collect();
        let mut knots = vec![0.0; p + 1];
        knots.extend(std::iter::repeat_n(1.0, p + 1));
        let weights: Vec<f64> = (0..=p).map(|i| 1.0 + 0.1 * (i as f64)).collect();
        let r17 = NurbsCurve::from_points(p, &pts, knots, Some(weights)).unwrap();
        let p0 = r17.eval(0.0).unwrap();
        let p1 = r17.eval(1.0).unwrap();
        assert!((p0[0] - 0.0).abs() < 1e-14 && (p0[1] - 0.0).abs() < 1e-14);
        assert!((p1[0] - 1.0).abs() < 1e-14 && (p1[1] - 1.0).abs() < 1e-14);
        let params: Vec<f64> = (0..520).map(|i| i as f64 / 519.0).collect();
        let batch = r17.eval_batch(&params).unwrap();
        let single_mid = r17.eval(params[260]).unwrap();
        assert!((batch[260 * 2] - single_mid[0]).abs() < 1e-15);
        assert!((batch[260 * 2 + 1] - single_mid[1]).abs() < 1e-15);
    }
}
