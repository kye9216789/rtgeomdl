//! NURBS and B-spline curve representation, parallel evaluation, derivatives, and differential geometry.
//!
//! Independently implemented from *The NURBS Book* (Piegl & Tiller, 2nd ed.):
//! - Algorithm A3.1 (non-rational B-spline curve point)
//! - Algorithm A3.2 (`eval_ders` — B-spline curve derivatives via `DersBasisFuns`)
//! - Algorithm A3.3 (`deriv_ctrlpts`, `derivative_curve` — derivative control points / hodograph)
//! - Algorithm A3.4 (`eval_ders_via_cpts` — curve derivatives via `AllBasisFuns` + A3.3)
//! - Algorithm A4.1 (rational NURBS curve point via homogeneous coordinates)
//! - Algorithm A4.2 (`eval_ders` — rational curve derivatives, tangent, curvature, arc length)

use rayon::prelude::*;

use crate::basis::{
    all_basis_funs_into, basis_funs_unchecked, ders_basis_funs_into, find_span_from_hint,
    find_span_side, Side,
};
use crate::error::NurbsError;
use crate::homog::{lift_strided, rat_deriv_quotient_1d};
use crate::quad::adaptive_gauss_kronrod;
use crate::roots::safeguarded_newton_1d;

/// Stack buffer capacity for common curve degrees (avoids per-point heap allocations).
const STACK_DEGREE_LIMIT: usize = 16;

/// Minimum batch size before engaging Rayon parallelism (tuned so thread wakeup overhead
/// never slows down medium batches of 500–2,000 points).
const PARALLEL_THRESHOLD: usize = 2_048;

/// Number of parameter samples processed per Rayon work chunk.
const PARALLEL_CHUNK_SIZE: usize = 256;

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
            let mut hint = self.degree;
            self.eval_with_scratch(u, out, &mut basis, &mut left, &mut right, &mut hint)
        } else {
            let len = self.degree + 1;
            let mut basis = vec![0.0; len];
            let mut left = vec![0.0; len];
            let mut right = vec![0.0; len];
            let mut hint = self.degree;
            self.eval_with_scratch(u, out, &mut basis, &mut left, &mut right, &mut hint)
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
    /// Uses Rayon parallelism automatically when `params.len() >= 2048`.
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
        let mut hint = self.degree;
        if self.degree <= STACK_DEGREE_LIMIT {
            let mut basis = [0.0; STACK_DEGREE_LIMIT + 1];
            let mut left = [0.0; STACK_DEGREE_LIMIT + 1];
            let mut right = [0.0; STACK_DEGREE_LIMIT + 1];
            for (&u, pt_out) in params.iter().zip(out.chunks_exact_mut(self.dim)) {
                self.eval_with_scratch(u, pt_out, &mut basis, &mut left, &mut right, &mut hint)?;
            }
        } else {
            let len = self.degree + 1;
            let mut basis = vec![0.0; len];
            let mut left = vec![0.0; len];
            let mut right = vec![0.0; len];
            for (&u, pt_out) in params.iter().zip(out.chunks_exact_mut(self.dim)) {
                self.eval_with_scratch(u, pt_out, &mut basis, &mut left, &mut right, &mut hint)?;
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
        hint: &mut usize,
    ) -> Result<(), NurbsError> {
        let num_ctrlpts = self.num_ctrlpts();
        let n = num_ctrlpts - 1;
        let p = self.degree;
        let u_min = self.knots[p];
        let u_max = self.knots[num_ctrlpts];
        // Single NaN-safe domain guard (knots were already validated once in NurbsCurve::new).
        if !(u >= u_min && u <= u_max) {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }

        // DESIGN-EXCUSE: E3 — O(1) hint-accelerated unchecked span search + unchecked basis loop.
        let span = find_span_from_hint(n, p, u, &self.knots, *hint);
        *hint = span;
        basis_funs_unchecked(span, u, p, &self.knots, basis, left, right);

        let first_cp = span - p;
        let dim = self.dim;
        let basis_slice = &basis[..=p];

        match (&self.weights, dim) {
            (None, 3) => {
                let (mut x, mut y, mut z) = (0.0, 0.0, 0.0);
                for (j, &n_j) in basis_slice.iter().enumerate() {
                    let off = (first_cp + j) * 3;
                    x += n_j * self.ctrlpts[off];
                    y += n_j * self.ctrlpts[off + 1];
                    z += n_j * self.ctrlpts[off + 2];
                }
                out[0] = x;
                out[1] = y;
                out[2] = z;
            }
            (None, 2) => {
                let (mut x, mut y) = (0.0, 0.0);
                for (j, &n_j) in basis_slice.iter().enumerate() {
                    let off = (first_cp + j) * 2;
                    x += n_j * self.ctrlpts[off];
                    y += n_j * self.ctrlpts[off + 1];
                }
                out[0] = x;
                out[1] = y;
            }
            (None, _) => {
                out.fill(0.0);
                for (j, &n_j) in basis_slice.iter().enumerate() {
                    let cp_offset = (first_cp + j) * dim;
                    let cp = &self.ctrlpts[cp_offset..cp_offset + dim];
                    for (acc, &coord) in out.iter_mut().zip(cp.iter()) {
                        *acc += n_j * coord;
                    }
                }
            }
            (Some(weights), 3) => {
                // DESIGN-EXCUSE: E1 — span-local weighted sum without lifting the entire curve.
                let (mut x, mut y, mut z, mut w_sum) = (0.0, 0.0, 0.0, 0.0);
                for (j, &n_j) in basis_slice.iter().enumerate() {
                    let cp_idx = first_cp + j;
                    let nw = n_j * weights[cp_idx];
                    w_sum += nw;
                    let off = cp_idx * 3;
                    x += nw * self.ctrlpts[off];
                    y += nw * self.ctrlpts[off + 1];
                    z += nw * self.ctrlpts[off + 2];
                }
                if !w_sum.is_finite() || w_sum == 0.0 {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                }
                let inv_w = 1.0 / w_sum;
                out[0] = x * inv_w;
                out[1] = y * inv_w;
                out[2] = z * inv_w;
            }
            (Some(weights), 2) => {
                // DESIGN-EXCUSE: E1 — span-local weighted sum without lifting the entire curve.
                let (mut x, mut y, mut w_sum) = (0.0, 0.0, 0.0);
                for (j, &n_j) in basis_slice.iter().enumerate() {
                    let cp_idx = first_cp + j;
                    let nw = n_j * weights[cp_idx];
                    w_sum += nw;
                    let off = cp_idx * 2;
                    x += nw * self.ctrlpts[off];
                    y += nw * self.ctrlpts[off + 1];
                }
                if !w_sum.is_finite() || w_sum == 0.0 {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                }
                let inv_w = 1.0 / w_sum;
                out[0] = x * inv_w;
                out[1] = y * inv_w;
            }
            (Some(weights), _) => {
                // DESIGN-EXCUSE: E1 — span-local weighted sum without lifting the entire curve.
                out.fill(0.0);
                let mut w_sum = 0.0;
                for (j, &n_j) in basis_slice.iter().enumerate() {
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

    /// Evaluates the curve and its derivatives $C^{(0)}(u), \dots, C^{(\text{order})}(u)$
    /// using the default right-limit convention (`Side::Right`), returning a flat row-major
    /// `Vec<f64>` of shape `(order + 1, dim)`.
    ///
    /// Implements Algorithm A3.2 (non-rational) and Algorithm A4.2 (rational, via
    /// `homog::rat_deriv_quotient_1d`). For non-rational curves, rows `k > degree` are zero;
    /// for rational curves, higher derivatives `k > degree` are generally non-zero and computed exactly.
    pub fn eval_ders(&self, u: f64, order: usize) -> Result<Vec<f64>, NurbsError> {
        self.eval_ders_side(u, order, Side::Right)
    }

    /// Evaluates the curve and derivatives up to `order` using explicit limit direction `side`
    /// (`Side::Left` or `Side::Right` — distinguishes left/right derivatives at repeated interior knots).
    pub fn eval_ders_side(
        &self,
        u: f64,
        order: usize,
        side: Side,
    ) -> Result<Vec<f64>, NurbsError> {
        let mut out = vec![0.0; (order + 1) * self.dim];
        self.eval_ders_side_into(u, order, side, &mut out)?;
        Ok(out)
    }

    /// Evaluates the curve and derivatives up to `order` into `out` (length `(order + 1) * dim`).
    pub fn eval_ders_into(
        &self,
        u: f64,
        order: usize,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        self.eval_ders_side_into(u, order, Side::Right, out)
    }

    /// Evaluates the curve and derivatives up to `order` into `out` with explicit limit `side`.
    pub fn eval_ders_side_into(
        &self,
        u: f64,
        order: usize,
        side: Side,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let expected = (order + 1) * self.dim;
        if out.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: out.len(),
            });
        }

        let p = self.degree;
        let du = order.min(p);
        let ders_len = (du + 1) * (p + 1);
        let mut ders_buf = vec![0.0_f64; ders_len];
        let mut ad_buf = if self.weights.is_some() {
            vec![0.0_f64; expected]
        } else {
            Vec::new()
        };
        let mut wd_buf = if self.weights.is_some() {
            vec![0.0_f64; order + 1]
        } else {
            Vec::new()
        };

        self.eval_ders_with_scratch(u, order, side, out, &mut ders_buf, &mut ad_buf, &mut wd_buf)
    }

    /// Evaluates curve derivatives up to `order` at every parameter in `params`,
    /// returning a flat row-major `Vec<f64>` of shape `(params.len(), order + 1, dim)`.
    ///
    /// Automatically engages Rayon parallelism for large batches.
    pub fn eval_ders_batch(&self, params: &[f64], order: usize) -> Result<Vec<f64>, NurbsError> {
        let stride = (order + 1) * self.dim;
        let mut out = vec![0.0; params.len() * stride];
        self.eval_ders_batch_into(params, order, &mut out)?;
        Ok(out)
    }

    /// Evaluates curve derivatives up to `order` for every parameter in `params` into `out`
    /// (length `params.len() * (order + 1) * dim`).
    pub fn eval_ders_batch_into(
        &self,
        params: &[f64],
        order: usize,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let stride = (order + 1) * self.dim;
        let expected = params.len() * stride;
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
            self.eval_ders_chunk(params, order, out)
        } else {
            let out_chunk_len = PARALLEL_CHUNK_SIZE * stride;
            params
                .par_chunks(PARALLEL_CHUNK_SIZE)
                .zip(out.par_chunks_mut(out_chunk_len))
                .try_for_each(|(u_chunk, out_chunk)| self.eval_ders_chunk(u_chunk, order, out_chunk))
        }
    }

    fn eval_ders_chunk(
        &self,
        params: &[f64],
        order: usize,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let p = self.degree;
        let du = order.min(p);
        let stride = (order + 1) * self.dim;
        let mut ders_buf = vec![0.0_f64; (du + 1) * (p + 1)];
        let mut ad_buf = if self.weights.is_some() {
            vec![0.0_f64; stride]
        } else {
            Vec::new()
        };
        let mut wd_buf = if self.weights.is_some() {
            vec![0.0_f64; order + 1]
        } else {
            Vec::new()
        };

        let mut hint = p;
        for (&u, sample_out) in params.iter().zip(out.chunks_exact_mut(stride)) {
            self.eval_ders_with_scratch_hint(
                u,
                order,
                Side::Right,
                sample_out,
                &mut ders_buf,
                &mut ad_buf,
                &mut wd_buf,
                &mut hint,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_ders_with_scratch(
        &self,
        u: f64,
        order: usize,
        side: Side,
        out: &mut [f64],
        ders_buf: &mut [f64],
        ad_buf: &mut [f64],
        wd_buf: &mut [f64],
    ) -> Result<(), NurbsError> {
        let mut hint = self.degree;
        self.eval_ders_with_scratch_hint(u, order, side, out, ders_buf, ad_buf, wd_buf, &mut hint)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_ders_with_scratch_hint(
        &self,
        u: f64,
        order: usize,
        side: Side,
        out: &mut [f64],
        ders_buf: &mut [f64],
        ad_buf: &mut [f64],
        wd_buf: &mut [f64],
        hint: &mut usize,
    ) -> Result<(), NurbsError> {
        let num_ctrlpts = self.num_ctrlpts();
        let n = num_ctrlpts - 1;
        let p = self.degree;
        let dim = self.dim;
        let du = order.min(p);
        let span = match side {
            Side::Right => {
                let u_min = self.knots[p];
                let u_max = self.knots[num_ctrlpts];
                if !(u >= u_min && u <= u_max) {
                    return Err(NurbsError::ParameterOutOfDomain {
                        u,
                        start: u_min,
                        end: u_max,
                    });
                }
                // DESIGN-EXCUSE: E3 — O(1) hint-accelerated unchecked span search on pre-validated knots.
                let s = find_span_from_hint(n, p, u, &self.knots, *hint);
                *hint = s;
                s
            }
            Side::Left => find_span_side(n, p, u, &self.knots, Side::Left)?,
        };
        ders_basis_funs_into(span, u, p, du, &self.knots, ders_buf)?;

        let first_cp = span - p;
        let basis_stride = p + 1;

        match &self.weights {
            None => {
                out.fill(0.0);
                for k in 0..=du {
                    let row_out = &mut out[k * dim..(k + 1) * dim];
                    let ders_row = &ders_buf[k * basis_stride..(k + 1) * basis_stride];
                    for (j, &nd) in ders_row.iter().enumerate() {
                        let cp_off = (first_cp + j) * dim;
                        let cp = &self.ctrlpts[cp_off..cp_off + dim];
                        for (acc, &coord) in row_out.iter_mut().zip(cp.iter()) {
                            *acc += nd * coord;
                        }
                    }
                }
                Ok(())
            }
            Some(weights) => {
                // DESIGN-EXCUSE: E1 — compute span-local weighted sums A^(k) and w^(k) on the fly
                // without lifting the full curve, then delegate to canonical homog::rat_deriv_quotient_1d.
                ad_buf.fill(0.0);
                wd_buf.fill(0.0);
                for k in 0..=du {
                    let ad_row = &mut ad_buf[k * dim..(k + 1) * dim];
                    let ders_row = &ders_buf[k * basis_stride..(k + 1) * basis_stride];
                    let mut w_k = 0.0;
                    for (j, &nd) in ders_row.iter().enumerate() {
                        let cp_idx = first_cp + j;
                        let nw = nd * weights[cp_idx];
                        w_k += nw;
                        let cp_off = cp_idx * dim;
                        let cp = &self.ctrlpts[cp_off..cp_off + dim];
                        for (acc, &coord) in ad_row.iter_mut().zip(cp.iter()) {
                            *acc += nw * coord;
                        }
                    }
                    wd_buf[k] = w_k;
                }
                rat_deriv_quotient_1d(ad_buf, wd_buf, dim, order, u, out)
            }
        }
    }

    /// Computes the unit tangent vector $T(u) = C'(u) / \|C'(u)\|$ (default `Side::Right`).
    ///
    /// Returns [`NurbsError::ZeroTangent`] if $\|C'(u)\| = 0$ (e.g. cusp or coincident control points).
    pub fn tangent(&self, u: f64) -> Result<Vec<f64>, NurbsError> {
        self.tangent_side(u, Side::Right)
    }

    /// Computes the unit tangent vector $T(u)$ with explicit limit direction `side`.
    pub fn tangent_side(&self, u: f64, side: Side) -> Result<Vec<f64>, NurbsError> {
        let ders = self.eval_ders_side(u, 1, side)?;
        let c1 = &ders[self.dim..2 * self.dim];
        let norm_sq: f64 = c1.iter().map(|&v| v * v).sum();
        let norm = norm_sq.sqrt();
        if !norm.is_finite() || norm == 0.0 {
            return Err(NurbsError::ZeroTangent { u });
        }
        let inv_norm = 1.0 / norm;
        Ok(c1.iter().map(|&v| v * inv_norm).collect())
    }

    /// Computes the scalar curvature $\kappa(u) = \|C''(u) - (C''(u)\cdot T(u)) T(u)\| / \|C'(u)\|^2$
    /// valid in any spatial dimension `dim >= 1` (default `Side::Right`).
    ///
    /// Returns [`NurbsError::ZeroTangent`] if $\|C'(u)\| = 0$.
    pub fn curvature(&self, u: f64) -> Result<f64, NurbsError> {
        self.curvature_side(u, Side::Right)
    }

    /// Computes the scalar curvature $\kappa(u)$ with explicit limit direction `side`.
    pub fn curvature_side(&self, u: f64, side: Side) -> Result<f64, NurbsError> {
        let ders = self.eval_ders_side(u, 2, side)?;
        let c1 = &ders[self.dim..2 * self.dim];
        let c2 = &ders[2 * self.dim..3 * self.dim];

        let speed_sq: f64 = c1.iter().map(|&v| v * v).sum();
        let speed = speed_sq.sqrt();
        if !speed.is_finite() || speed == 0.0 {
            return Err(NurbsError::ZeroTangent { u });
        }
        let inv_speed = 1.0 / speed;

        // c2_dot_t = C'' . T
        let mut c2_dot_t = 0.0;
        for d in 0..self.dim {
            c2_dot_t += c2[d] * (c1[d] * inv_speed);
        }

        // a_perp = C'' - (C'' . T) * T
        let mut perp_sq = 0.0;
        for d in 0..self.dim {
            let t_d = c1[d] * inv_speed;
            let perp_d = c2[d] - c2_dot_t * t_d;
            perp_sq += perp_d * perp_d;
        }

        Ok(perp_sq.sqrt() / speed_sq)
    }

    /// Computes control points of derivative curves $P_i^{(0)}, \dots, P_i^{(\text{order})}$
    /// on control-point index subrange `[r1, r2]` (*The NURBS Book*, Algorithm A3.3, p. 98, Eq. 3.8).
    ///
    /// - For non-rational curves, each row `pk[k]` has length `(r2 - r1 - k + 1) * dim` (Euclidean).
    /// - For rational curves (`DESIGN.md` §3.2), `A3.3` operates on homogeneous control points
    ///   $P_i^w = (w_i P_i, w_i)$, so each row `pk[k]` has length `(r2 - r1 - k + 1) * (dim + 1)`.
    /// - Supports `0 <= order <= degree` (the `order == degree` row holds piecewise-constant values).
    pub fn deriv_ctrlpts(
        &self,
        order: usize,
        r1: usize,
        r2: usize,
    ) -> Result<Vec<Vec<f64>>, NurbsError> {
        let n = self.num_ctrlpts() - 1;
        let p = self.degree;
        if order > p {
            return Err(NurbsError::InvalidDerivativeOrder {
                order,
                min_order: 0,
                max_order: p,
            });
        }
        if r1 > r2 || r2 > n {
            return Err(NurbsError::InvalidRange {
                reason: "deriv_ctrlpts requires 0 <= r1 <= r2 <= n",
            });
        }
        let r = r2 - r1;
        if r < order {
            return Err(NurbsError::InvalidRange {
                reason: "deriv_ctrlpts requires r2 - r1 >= order",
            });
        }

        let dim = self.dim;
        let ncomp = dim + usize::from(self.weights.is_some());
        let mut pk: Vec<Vec<f64>> = Vec::with_capacity(order + 1);

        // Row k = 0: slice of Euclidean control points or lifted homogeneous Pw
        let count0 = r + 1;
        let row0 = match &self.weights {
            None => self.ctrlpts[r1 * dim..(r2 + 1) * dim].to_vec(),
            Some(weights) => {
                let mut pw = vec![0.0_f64; count0 * ncomp];
                lift_strided(
                    &self.ctrlpts[r1 * dim..(r2 + 1) * dim],
                    &weights[r1..=r2],
                    dim,
                    &mut pw,
                )?;
                pw
            }
        };
        pk.push(row0);

        for k in 1..=order {
            let tmp = (p - k + 1) as f64;
            let count = r - k + 1;
            let mut row = vec![0.0_f64; count * ncomp];
            let prev = &pk[k - 1];
            for i in 0..count {
                let denom = self.knots[r1 + i + p + 1] - self.knots[r1 + i + k];
                if denom > 0.0 {
                    let scale = tmp / denom;
                    let dst = i * ncomp;
                    let p0 = i * ncomp;
                    let p1 = (i + 1) * ncomp;
                    for c in 0..ncomp {
                        row[dst + c] = scale * (prev[p1 + c] - prev[p0 + c]);
                    }
                }
            }
            pk.push(row);
        }

        Ok(pk)
    }

    /// Constructs the `order`-th hodograph B-spline curve for a **non-rational** curve
    /// (*The NURBS Book*, Algorithm A3.3).
    ///
    /// - Rejects rational NURBS curves with [`NurbsError::UnsupportedRational`] because the
    ///   derivative of a rational curve is not a NURBS curve of degree `p - order` over the same weights.
    /// - Keeps the `NurbsCurve` `degree >= 1` invariant: supports `0 <= order < degree`.
    ///   For `order >= degree`, use [`Self::deriv_ctrlpts`] or [`Self::eval_ders`].
    pub fn derivative_curve(&self, order: usize) -> Result<NurbsCurve, NurbsError> {
        if self.is_rational() {
            return Err(NurbsError::UnsupportedRational {
                operation: "derivative_curve",
            });
        }
        if order == 0 {
            return Ok(self.clone());
        }
        if order >= self.degree {
            return Err(NurbsError::InvalidDerivativeOrder {
                order,
                min_order: 0,
                max_order: self.degree - 1,
            });
        }

        let n = self.num_ctrlpts() - 1;
        let mut pk = self.deriv_ctrlpts(order, 0, n)?;
        let ctrlpts = pk.pop().expect("pk has order + 1 rows");
        let knots = self.knots[order..self.knots.len() - order].to_vec();
        NurbsCurve::new(self.degree - order, self.dim, ctrlpts, knots, None)
    }

    /// Evaluates the curve and its derivatives up to `order` via derivative control points
    /// (Algorithm A3.3) and `AllBasisFuns` (§2.5) — *The NURBS Book*, Algorithm A3.4 (p. 99).
    ///
    /// For rational curves (`DESIGN.md` §3.2), evaluates homogeneous derivatives on `Pw`
    /// and applies `homog::rat_deriv_quotient_1d` (matching [`Self::eval_ders`] to machine precision).
    pub fn eval_ders_via_cpts(&self, u: f64, order: usize) -> Result<Vec<f64>, NurbsError> {
        self.eval_ders_via_cpts_side(u, order, Side::Right)
    }

    /// Algorithm A3.4 with explicit limit direction `side`.
    pub fn eval_ders_via_cpts_side(
        &self,
        u: f64,
        order: usize,
        side: Side,
    ) -> Result<Vec<f64>, NurbsError> {
        let n = self.num_ctrlpts() - 1;
        let p = self.degree;
        let dim = self.dim;
        let du = order.min(p);
        let span = find_span_side(n, p, u, &self.knots, side)?;

        let stride = p + 1;
        let mut all_n = vec![0.0_f64; stride * stride];
        if p <= STACK_DEGREE_LIMIT {
            let mut left = [0.0; STACK_DEGREE_LIMIT + 1];
            let mut right = [0.0; STACK_DEGREE_LIMIT + 1];
            all_basis_funs_into(span, u, p, &self.knots, &mut all_n, &mut left, &mut right)?;
        } else {
            let mut left = vec![0.0; stride];
            let mut right = vec![0.0; stride];
            all_basis_funs_into(span, u, p, &self.knots, &mut all_n, &mut left, &mut right)?;
        }

        let pk = self.deriv_ctrlpts(du, span - p, span)?;
        let mut out = vec![0.0_f64; (order + 1) * dim];

        if !self.is_rational() {
            for k in 0..=du {
                let deg = p - k;
                let row_out = &mut out[k * dim..(k + 1) * dim];
                let pk_row = &pk[k];
                for j in 0..=deg {
                    let n_val = all_n[j * stride + deg];
                    let off = j * dim;
                    for d in 0..dim {
                        row_out[d] += n_val * pk_row[off + d];
                    }
                }
            }
            Ok(out)
        } else {
            let ncomp = dim + 1;
            let mut ad = vec![0.0_f64; (order + 1) * dim];
            let mut wd = vec![0.0_f64; order + 1];
            for k in 0..=du {
                let deg = p - k;
                let ad_row = &mut ad[k * dim..(k + 1) * dim];
                let pk_row = &pk[k];
                let mut w_k = 0.0;
                for j in 0..=deg {
                    let n_val = all_n[j * stride + deg];
                    let off = j * ncomp;
                    for d in 0..dim {
                        ad_row[d] += n_val * pk_row[off + d];
                    }
                    w_k += n_val * pk_row[off + dim];
                }
                wd[k] = w_k;
            }
            rat_deriv_quotient_1d(&ad, &wd, dim, order, u, &mut out)?;
            Ok(out)
        }
    }

    /// Computes speed $\|C'(u)\|$ using reusable scratch buffers (internal helper for quadrature & roots).
    fn speed_at_with_scratch(
        &self,
        u: f64,
        side: Side,
        out_ders: &mut [f64],
        ders_buf: &mut [f64],
        ad_buf: &mut [f64],
        wd_buf: &mut [f64],
    ) -> Result<f64, NurbsError> {
        self.eval_ders_with_scratch(u, 1, side, out_ders, ders_buf, ad_buf, wd_buf)?;
        let c1 = &out_ders[self.dim..2 * self.dim];
        let speed_sq: f64 = c1.iter().map(|&v| v * v).sum();
        Ok(speed_sq.sqrt())
    }

    /// Collects strictly increasing knot breakpoints spanning `[u0, u1]` so adaptive quadrature
    /// never integrates across reduced-continuity knot kinks (`DESIGN.md` V3).
    fn span_breakpoints(&self, u0: f64, u1: f64) -> Vec<f64> {
        let mut pts = Vec::new();
        pts.push(u0);
        for &k in &self.knots[self.degree..=self.num_ctrlpts()] {
            if k > u0 && k < u1 && *pts.last().unwrap() < k {
                pts.push(k);
            }
        }
        if *pts.last().unwrap() < u1 {
            pts.push(u1);
        }
        pts
    }

    /// Computes the arc length $L(u_0, u_1) = \int_{u_0}^{u_1} \|C'(u)\|\,du$ via per-span
    /// adaptive Gauss–Kronrod (`G7/K15`) quadrature (`DESIGN.md` V3).
    pub fn arc_length(&self, u0: f64, u1: f64, tol: f64) -> Result<f64, NurbsError> {
        let (u_min, u_max) = self.domain();
        if !u0.is_finite() || u0 < u_min || u0 > u_max {
            return Err(NurbsError::ParameterOutOfDomain {
                u: u0,
                start: u_min,
                end: u_max,
            });
        }
        if !u1.is_finite() || u1 < u_min || u1 > u_max {
            return Err(NurbsError::ParameterOutOfDomain {
                u: u1,
                start: u_min,
                end: u_max,
            });
        }
        if u0 > u1 {
            return Err(NurbsError::InvalidRange {
                reason: "arc_length requires u0 <= u1",
            });
        }
        if !tol.is_finite() || tol <= 0.0 {
            return Err(NurbsError::InvalidQuadrature {
                reason: "arc_length tolerance must be finite and strictly positive",
            });
        }
        if u0 == u1 {
            return Ok(0.0);
        }

        let breaks = self.span_breakpoints(u0, u1);
        let total_du = u1 - u0;
        let p = self.degree;
        let dim = self.dim;
        let mut out_ders = vec![0.0_f64; 2 * dim];
        let mut ders_buf = vec![0.0_f64; 2 * (p + 1)];
        let mut ad_buf = if self.weights.is_some() {
            vec![0.0_f64; 2 * dim]
        } else {
            Vec::new()
        };
        let mut wd_buf = if self.weights.is_some() {
            vec![0.0_f64; 2]
        } else {
            Vec::new()
        };

        let mut total = 0.0;
        for w in breaks.windows(2) {
            let (a, b) = (w[0], w[1]);
            let sub_tol = (tol * (b - a) / total_du).max(1e-15);
            let mut eval_err: Option<NurbsError> = None;
            let res = adaptive_gauss_kronrod(
                |u| match self.speed_at_with_scratch(
                    u,
                    Side::Right,
                    &mut out_ders,
                    &mut ders_buf,
                    &mut ad_buf,
                    &mut wd_buf,
                ) {
                    Ok(spd) => spd,
                    Err(e) => {
                        if eval_err.is_none() {
                            eval_err = Some(e);
                        }
                        0.0
                    }
                },
                a,
                b,
                sub_tol,
                20,
            )?;
            if let Some(e) = eval_err {
                return Err(e);
            }
            total += res.value;
        }

        Ok(total)
    }

    /// Computes total arc length over the full curve domain `[u_min, u_max]`.
    pub fn total_arc_length(&self, tol: f64) -> Result<f64, NurbsError> {
        let (u_min, u_max) = self.domain();
        self.arc_length(u_min, u_max, tol)
    }

    /// Finds the parameter $u \in [u_{\min}, u_{\max}]$ such that $L(u_{\min}, u) = s$,
    /// using per-span cumulative bracketing and `roots::safeguarded_newton_1d`.
    pub fn param_at_length(&self, target_length: f64, tol: f64) -> Result<f64, NurbsError> {
        if !target_length.is_finite() || target_length < 0.0 {
            return Err(NurbsError::InvalidRange {
                reason: "target_length must be finite and non-negative",
            });
        }
        if !tol.is_finite() || tol <= 0.0 {
            return Err(NurbsError::InvalidQuadrature {
                reason: "param_at_length tolerance must be finite and strictly positive",
            });
        }

        let (u_min, u_max) = self.domain();
        if target_length == 0.0 {
            return Ok(u_min);
        }

        let breaks = self.span_breakpoints(u_min, u_max);
        let quad_tol = (tol * 0.1).clamp(1e-15, 1e-12);

        let mut cum_len = 0.0_f64;
        let mut bracket: Option<(f64, f64, f64, f64)> = None;
        for w in breaks.windows(2) {
            let (a, b) = (w[0], w[1]);
            let seg_len = self.arc_length(a, b, quad_tol)?;
            let next_cum = cum_len + seg_len;
            if bracket.is_none() && target_length <= next_cum {
                bracket = Some((a, b, target_length - cum_len, seg_len));
                break;
            }
            cum_len = next_cum;
        }

        let (a, b, local_target, seg_len) = match bracket {
            Some(br) => br,
            None => {
                // Allow tiny floating-point overshoot at exact total arc length
                if target_length <= cum_len + 1e-10 * cum_len.max(1.0) {
                    return Ok(u_max);
                }
                return Err(NurbsError::InvalidRange {
                    reason: "target_length exceeds total curve arc length",
                });
            }
        };

        if seg_len == 0.0 {
            return Ok(a);
        }

        let u0 = a + (b - a) * (local_target / seg_len).clamp(0.0, 1.0);
        let p = self.degree;
        let dim = self.dim;
        let mut out_ders = vec![0.0_f64; 2 * dim];
        let mut ders_buf = vec![0.0_f64; 2 * (p + 1)];
        let mut ad_buf = if self.weights.is_some() {
            vec![0.0_f64; 2 * dim]
        } else {
            Vec::new()
        };
        let mut wd_buf = if self.weights.is_some() {
            vec![0.0_f64; 2]
        } else {
            Vec::new()
        };

        let root = safeguarded_newton_1d(
            |u| {
                let f = self.arc_length(a, u, quad_tol)? - local_target;
                let side = if u == b { Side::Left } else { Side::Right };
                let df = self.speed_at_with_scratch(
                    u,
                    side,
                    &mut out_ders,
                    &mut ders_buf,
                    &mut ad_buf,
                    &mut wd_buf,
                )?;
                Ok((f, df))
            },
            a,
            b,
            u0,
            tol * 1e-2,
            tol,
            64,
        )?;

        if !root.converged {
            return Err(NurbsError::ConvergenceFailure {
                reason: "param_at_length Newton-bisection did not converge",
                iterations: root.iterations,
            });
        }
        Ok(root.x)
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

    #[test]
    fn test_phase3_bspline_ders_a3_2_a3_3_a3_4_and_hodograph() {
        // Non-uniform cubic B-spline with widely varying span lengths (catches off-by-k bugs)
        let pts = [
            [0.0, 0.0, 0.0],
            [0.5, 2.0, 0.2],
            [1.5, -1.0, 1.0],
            [3.0, 3.0, 1.8],
            [5.0, 1.0, 2.5],
            [7.0, -2.0, 3.0],
        ];
        let knots = vec![0.0, 0.0, 0.0, 0.0, 0.05, 0.7, 1.0, 1.0, 1.0, 1.0];
        let curve = NurbsCurve::from_points(3, &pts, knots, None).unwrap();

        // Analytic endpoint derivative: C'(0) = p / (u_{p+1} - u_1) * (P1 - P0)
        let d0 = curve.eval_ders(0.0, 5).unwrap();
        let expected_c1 = [
            3.0 / 0.05 * (pts[1][0] - pts[0][0]),
            3.0 / 0.05 * (pts[1][1] - pts[0][1]),
            3.0 / 0.05 * (pts[1][2] - pts[0][2]),
        ];
        for d in 0..3 {
            assert!((d0[3 + d] - expected_c1[d]).abs() < 1e-11);
            // Non-rational derivatives k > p must be zero
            assert_eq!(d0[4 * 3 + d], 0.0);
            assert_eq!(d0[5 * 3 + d], 0.0);
        }

        // A3.2 == A3.4 parity and hodograph derivative_curve(1), derivative_curve(2) parity
        let h1 = curve.derivative_curve(1).unwrap();
        let h2 = curve.derivative_curve(2).unwrap();
        assert_eq!(h1.degree(), 2);
        assert_eq!(h2.degree(), 1);
        assert_eq!(curve.derivative_curve(0).unwrap(), curve);
        assert!(matches!(
            curve.derivative_curve(3),
            Err(NurbsError::InvalidDerivativeOrder {
                order: 3,
                min_order: 0,
                max_order: 2
            })
        ));

        for &u in &[0.0, 0.02, 0.05, 0.3, 0.7, 0.9, 1.0] {
            let a32 = curve.eval_ders(u, 4).unwrap();
            let a34 = curve.eval_ders_via_cpts(u, 4).unwrap();
            let p_h1 = h1.eval(u).unwrap();
            let p_h2 = h2.eval(u).unwrap();
            for k in 0..=4 {
                let row32 = &a32[k * 3..(k + 1) * 3];
                let row34 = &a34[k * 3..(k + 1) * 3];
                let scale = row32
                    .iter()
                    .map(|v| v.abs())
                    .fold(1.0_f64, f64::max);
                for d in 0..3 {
                    assert!(
                        (row32[d] - row34[d]).abs() <= 1e-11 * scale,
                        "A3.2 vs A3.4 mismatch at u={u}, k={k}, d={d}"
                    );
                }
            }
            for d in 0..3 {
                assert!((a32[3 + d] - p_h1[d]).abs() <= 1e-11 * p_h1[d].abs().max(1.0));
                assert!((a32[6 + d] - p_h2[d]).abs() <= 1e-10 * p_h2[d].abs().max(1.0));
            }
        }

        // Batch derivatives sequential & Rayon parity
        let params: Vec<f64> = (0..600).map(|i| i as f64 / 599.0).collect();
        let batch = curve.eval_ders_batch(&params, 3).unwrap();
        assert_eq!(batch.len(), 600 * 4 * 3);
        for &idx in &[0usize, 127, 300, 511, 512, 599] {
            let single = curve.eval_ders(params[idx], 3).unwrap();
            let slice = &batch[idx * 12..(idx + 1) * 12];
            for j in 0..12 {
                assert!((slice[j] - single[j]).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn test_phase3_multiplicity_kink_and_a3_3_zero_denom_guard() {
        // Cubic with multiplicity-3 interior knot at u = 0.5 (C^0 kink; A3.3 denom == 0 for k=2,3)
        let pts = [
            [0.0, 0.0],
            [0.5, 1.5],
            [1.0, 0.5],
            [2.0, 2.0],
            [3.0, 0.0],
            [3.5, 2.5],
            [4.0, 1.0],
        ];
        let knots = vec![0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0];
        let curve = NurbsCurve::from_points(3, &pts, knots, None).unwrap();

        // A3.3 must not produce NaN/Inf when denom == 0 at k=2, 3
        let pk = curve.deriv_ctrlpts(3, 0, 6).unwrap();
        for row in &pk {
            assert!(row.iter().all(|v| v.is_finite()));
        }

        // Left vs right limits at u = 0.5 must differ in C'(0.5) and match A3.4 on both sides
        let dl = curve.eval_ders_side(0.5, 3, Side::Left).unwrap();
        let dr = curve.eval_ders_side(0.5, 3, Side::Right).unwrap();
        assert!((dl[0] - dr[0]).abs() < 1e-14 && (dl[1] - dr[1]).abs() < 1e-14); // C^0 continuous
        assert!((dl[2] - dr[2]).abs() > 1e-2 || (dl[3] - dr[3]).abs() > 1e-2); // C^1 discontinuous

        let dl_a34 = curve.eval_ders_via_cpts_side(0.5, 3, Side::Left).unwrap();
        let dr_a34 = curve.eval_ders_via_cpts_side(0.5, 3, Side::Right).unwrap();
        for j in 0..dl.len() {
            assert!((dl[j] - dl_a34[j]).abs() < 1e-11);
            assert!((dr[j] - dr_a34[j]).abs() < 1e-11);
        }
    }

    #[test]
    fn test_phase3_rational_circle_golden_ders_curvature_arc_length_and_param_at_length() {
        // Exact 90-degree quarter circle of radius R = 1
        let curve = NurbsCurve::from_points(
            2,
            &[[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            Some(vec![1.0, FRAC_1_SQRT_2, 1.0]),
        )
        .unwrap();

        // Rational derivative_curve must return UnsupportedRational
        assert!(matches!(
            curve.derivative_curve(1),
            Err(NurbsError::UnsupportedRational {
                operation: "derivative_curve"
            })
        ));

        // Golden Taylor-quotient values at u = 0.3 up to order 4 (d > p: non-zero!)
        let d = curve.eval_ders(0.3, 4).unwrap();
        let d_a34 = curve.eval_ders_via_cpts(0.3, 4).unwrap();
        let golden = [
            (0.897376, 0.441267),
            (-0.711582, 1.447095),
            (-2.523688, -0.760849),
            (0.828975, -6.409424),
            (21.114469, -0.751377),
        ];
        for (k, &(gx, gy)) in golden.iter().enumerate() {
            assert!((d[k * 2] - gx).abs() < 1e-5, "k={k} x: {} vs {gx}", d[k * 2]);
            assert!((d[k * 2 + 1] - gy).abs() < 1e-5, "k={k} y: {} vs {gy}", d[k * 2 + 1]);
            assert!((d[k * 2] - d_a34[k * 2]).abs() < 1e-12);
            assert!((d[k * 2 + 1] - d_a34[k * 2 + 1]).abs() < 1e-12);
        }

        // Exact analytic C'(0) = 2 * w1 * (P1 - P0) = (0, sqrt(2)), non-constant speed!
        let d0 = curve.eval_ders(0.0, 1).unwrap();
        let d_mid = curve.eval_ders(0.5, 1).unwrap();
        assert!(d0[2].abs() < 1e-14);
        assert!((d0[3] - std::f64::consts::SQRT_2).abs() < 1e-14);
        let speed0 = d0[2].hypot(d0[3]);
        let speed_mid = d_mid[2].hypot(d_mid[3]);
        assert!((speed0 - speed_mid).abs() > 0.05);

        // Orthogonality C(u) . C'(u) = 0, unit tangent, and exact curvature kappa = 1.0
        for &u in &[0.0, 0.15, 0.3, 0.5, 0.85, 1.0] {
            let du = curve.eval_ders(u, 1).unwrap();
            let dot = du[0] * du[2] + du[1] * du[3];
            assert!(dot.abs() < 1e-14);
            let t = curve.tangent(u).unwrap();
            assert!((t[0].hypot(t[1]) - 1.0).abs() < 1e-14);
            let kappa = curve.curvature(u).unwrap();
            assert!((kappa - 1.0).abs() < 1e-12, "u={u}: kappa={kappa}");
        }

        // Scale invariance w_i -> 7.5 * w_i
        let scaled = NurbsCurve::from_points(
            2,
            &[[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            Some(vec![7.5, 7.5 * FRAC_1_SQRT_2, 7.5]),
        )
        .unwrap();
        let d_scaled = scaled.eval_ders(0.3, 4).unwrap();
        for i in 0..d.len() {
            assert!((d[i] - d_scaled[i]).abs() < 1e-12);
        }

        // Exact arc length = pi / 2 and param_at_length round-trip
        let total = curve.total_arc_length(1e-12).unwrap();
        assert!((total - std::f64::consts::FRAC_PI_2).abs() < 1e-12);

        for &frac in &[0.0, 0.25, 0.5, 0.75, 1.0] {
            let target_s = frac * total;
            let u_found = curve.param_at_length(target_s, 1e-11).unwrap();
            let s_check = curve.arc_length(0.0, u_found, 1e-12).unwrap();
            assert!((s_check - target_s).abs() < 1e-10);
            // At exact midpoint s = pi/4, u must be 0.5 (symmetry of quarter circle)
            if (frac - 0.5).abs() < 1e-12 {
                assert!((u_found - 0.5).abs() < 1e-10);
            }
        }

        // Zero tangent (coincident P0 == P1) returns ZeroTangent
        let cusp = NurbsCurve::from_points(
            2,
            &[[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap();
        assert!(matches!(cusp.tangent(0.0), Err(NurbsError::ZeroTangent { .. })));
        assert!(matches!(cusp.curvature(0.0), Err(NurbsError::ZeroTangent { .. })));
    }
}
