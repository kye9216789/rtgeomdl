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

#[derive(Debug, Clone, PartialEq)]
pub struct NurbsCurve {
    degree: usize,
    dim: usize,
    ctrlpts: Vec<f64>,
    knots: Vec<f64>,
    weights: Option<Vec<f64>>,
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

        Ok(Self {
            degree,
            dim,
            ctrlpts,
            knots,
            weights,
        })
    }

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

    #[inline]
    pub fn domain(&self) -> (f64, f64) {
        (self.knots[self.degree], self.knots[self.num_ctrlpts()])
    }

    #[inline]
    pub fn ctrlpts(&self) -> &[f64] {
        &self.ctrlpts
    }

    #[inline]
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    #[inline]
    pub fn prepare(&self, max_order: usize) -> Option<PreparedCurve> {
        PreparedCurve::try_build(self, max_order)
    }

    #[inline]
    pub fn weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }
}
