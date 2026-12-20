mod ders;
mod eval;
mod geometry;
mod prepared;
#[cfg(test)]
mod tests;

pub use prepared::PreparedCurve;

use crate::basis::DersBasisScratch;
use crate::error::NurbsError;
use crate::knot::validate_knot_vector;

pub(super) const STACK_DEGREE_LIMIT: usize = 16;

fn compute_curve_fingerprint(
    degree: usize,
    dim: usize,
    ctrlpts: &[f64],
    knots: &[f64],
    weights: Option<&[f64]>,
) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;
    let mut h = FNV_OFFSET;
    let mix = |state: &mut u64, v: u64| {
        *state ^= v;
        *state = state.wrapping_mul(FNV_PRIME);
    };
    mix(&mut h, degree as u64);
    mix(&mut h, dim as u64);
    mix(&mut h, ctrlpts.len() as u64);
    mix(&mut h, knots.len() as u64);
    mix(&mut h, u64::from(weights.is_some()));
    for &v in ctrlpts {
        mix(&mut h, if v == 0.0 { 0 } else { v.to_bits() });
    }
    for &k in knots {
        mix(&mut h, if k == 0.0 { 0 } else { k.to_bits() });
    }
    if let Some(ws) = weights {
        for &w in ws {
            mix(&mut h, if w == 0.0 { 0 } else { w.to_bits() });
        }
    }
    h
}

/// Immutable B-spline or rational NURBS curve stored in contiguous row-major `f64` layout.
///
/// Control points are stored flat with length `num_ctrlpts * dim`. Rational
/// curves carry an optional vector of strictly positive finite weights of
/// length `num_ctrlpts`.
#[derive(Debug, Clone, PartialEq)]
pub struct NurbsCurve {
    degree: usize,
    dim: usize,
    ctrlpts: Vec<f64>,
    knots: Vec<f64>,
    weights: Option<Vec<f64>>,
    fingerprint: u64,
}

pub(crate) struct CurveDersScratch {
    pub(super) ders_buf: Vec<f64>,
    pub(super) ad_buf: Vec<f64>,
    pub(super) wd_buf: Vec<f64>,
    pub(super) out_buf: Vec<f64>,
    pub(super) basis_scratch: DersBasisScratch,
    pub(super) hint: usize,
}

impl NurbsCurve {
    /// Construct and validate a NURBS curve from a flat row-major control-point buffer.
    ///
    /// Returns [`NurbsError`] if dimensions, degree, knot vector length/monotonicity,
    /// or rational weight positivity invariants are violated.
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
        for (index, &value) in ctrlpts.iter().enumerate() {
            if !value.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "ctrlpts",
                    index,
                    value,
                });
            }
        }

        validate_knot_vector(&knots, degree, num_ctrlpts, false, true)?;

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

        let fingerprint =
            compute_curve_fingerprint(degree, dim, &ctrlpts, &knots, weights.as_deref());

        Ok(Self {
            degree,
            dim,
            ctrlpts,
            knots,
            weights,
            fingerprint,
        })
    }

    /// Convenience constructor accepting fixed-dimension point slices `&[[f64; D]]`.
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

    #[inline]
    pub fn degree(&self) -> usize {
        self.degree
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn num_ctrlpts(&self) -> usize {
        self.ctrlpts.len() / self.dim
    }

    #[inline]
    pub fn is_rational(&self) -> bool {
        self.weights.is_some()
    }

    #[inline]
    pub fn is_clamped(&self) -> bool {
        crate::knot::is_clamped(&self.knots, self.degree)
    }

    #[inline]
    pub(crate) fn num_nonzero_spans(&self) -> usize {
        let mut count = 0usize;
        for i in self.degree..self.num_ctrlpts() {
            if self.knots[i + 1] > self.knots[i] {
                count += 1;
            }
        }
        count
    }

    /// Active parameter domain `(knots[degree], knots[num_ctrlpts])`.
    #[inline]
    pub fn domain(&self) -> (f64, f64) {
        (self.knots[self.degree], self.knots[self.num_ctrlpts()])
    }

    /// Flat row-major control points slice of length `num_ctrlpts() * dim()`.
    #[inline]
    pub fn ctrlpts(&self) -> &[f64] {
        &self.ctrlpts
    }

    /// Non-decreasing knot vector slice of length `num_ctrlpts() + degree() + 1`.
    #[inline]
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    /// Build a span-local Bernstein [`PreparedCurve`] cache for repeated evaluation.
    #[inline]
    pub fn prepare(&self, max_order: usize) -> Option<PreparedCurve> {
        PreparedCurve::try_build(self, max_order)
    }

    /// Optional strictly positive rational weights slice of length `num_ctrlpts()`.
    #[inline]
    pub fn weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }

    #[inline]
    pub(super) fn fingerprint(&self) -> u64 {
        self.fingerprint
    }
}
