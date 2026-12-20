mod ders;
mod eval;
mod geometry;
mod tessellate;
#[cfg(test)]
mod tests;

use crate::basis::DersBasisScratch;
use crate::error::NurbsError;
use crate::knot::{is_clamped, validate_knot_vector};
use crate::query::Aabb;

pub(super) const STACK_DEGREE_LIMIT: usize = 16;

/// Immutable tensor-product B-spline or rational NURBS surface.
///
/// Control points are stored in contiguous row-major order `(u, v, coord)` of
/// length `num_ctrlpts_u * num_ctrlpts_v * dim`.
#[derive(Debug, Clone, PartialEq)]
pub struct NurbsSurface {
    degree_u: usize,
    degree_v: usize,
    dim: usize,
    num_ctrlpts_u: usize,
    num_ctrlpts_v: usize,
    ctrlpts: Vec<f64>,
    knots_u: Vec<f64>,
    knots_v: Vec<f64>,
    weights: Option<Vec<f64>>,
}

pub(crate) struct SurfaceDersScratch {
    pub(super) ders_u: Vec<f64>,
    pub(super) ders_v: Vec<f64>,
    pub(super) temp_a: Vec<f64>,
    pub(super) temp_w: Vec<f64>,
    pub(super) ad_buf: Vec<f64>,
    pub(super) wd_buf: Vec<f64>,
    pub(super) out_buf: Vec<f64>,
    pub(super) basis_u: DersBasisScratch,
    pub(super) basis_v: DersBasisScratch,
    pub(super) hint_u: usize,
    pub(super) hint_v: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceCurvature {
    pub gaussian: f64,
    pub mean: f64,
    pub principal_min: f64,
    pub principal_max: f64,
    pub normal: [f64; 3],
    pub degenerate: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceTangentInversion {
    pub du: f64,
    pub dv: f64,
    pub normal_residual: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceProjectionOptions {
    pub init_uv: Option<(f64, f64)>,
    pub point_tol: f64,
    pub cosine_tol: f64,
    pub max_iter: usize,
    pub samples_per_span_u: usize,
    pub samples_per_span_v: usize,
    pub top_k: usize,
}

impl Default for SurfaceProjectionOptions {
    fn default() -> Self {
        Self {
            init_uv: None,
            point_tol: 1e-12,
            cosine_tol: 1e-12,
            max_iter: 64,
            samples_per_span_u: 0,
            samples_per_span_v: 0,
            top_k: 4,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceProjectionResult {
    pub u: f64,
    pub v: f64,
    pub point: Vec<f64>,
    pub distance: f64,
    pub iterations: usize,
    pub converged: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BatchSurfaceProjection {
    pub params_u: Vec<f64>,
    pub params_v: Vec<f64>,
    pub points: Vec<f64>,
    pub distances: Vec<f64>,
    pub iterations: Vec<usize>,
    pub converged: Vec<bool>,
    pub dim: usize,
}

/// Untrimmed triangle mesh produced by [`NurbsSurface::tessellate_uniform`] or
/// [`NurbsSurface::tessellate_adaptive`].
#[derive(Debug, Clone, PartialEq)]
pub struct TriangleMesh {
    /// Flat 3D vertex coordinates of length `num_vertices * dim`.
    pub vertices: Vec<f64>,
    /// Flat unit surface normals of length `num_vertices * 3`.
    pub normals: Vec<f64>,
    /// Flat `(u, v)` surface parameters of length `num_vertices * 2`.
    pub uvs: Vec<f64>,
    /// Flat counter-clockwise triangle vertex indices of length `num_faces * 3`.
    pub faces: Vec<u32>,
    /// Spatial dimension of each vertex.
    pub dim: usize,
}

impl NurbsSurface {
    /// Construct and validate a tensor-product NURBS surface from flat row-major buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        degree_u: usize,
        degree_v: usize,
        num_ctrlpts_u: usize,
        num_ctrlpts_v: usize,
        dim: usize,
        ctrlpts: Vec<f64>,
        knots_u: Vec<f64>,
        knots_v: Vec<f64>,
        weights: Option<Vec<f64>>,
    ) -> Result<Self, NurbsError> {
        if dim == 0 {
            return Err(NurbsError::InvalidDimension { dim });
        }
        if num_ctrlpts_u == 0 || num_ctrlpts_v == 0 || ctrlpts.is_empty() {
            return Err(NurbsError::EmptyControlPoints);
        }
        let n_total = num_ctrlpts_u
            .checked_mul(num_ctrlpts_v)
            .ok_or(NurbsError::ControlPointsShapeMismatch {
                dim,
                actual: ctrlpts.len(),
            })?;
        let expected_len =
            n_total
                .checked_mul(dim)
                .ok_or(NurbsError::ControlPointsShapeMismatch {
                    dim,
                    actual: ctrlpts.len(),
                })?;
        if ctrlpts.len() != expected_len {
            return Err(NurbsError::ControlPointsShapeMismatch {
                dim,
                actual: ctrlpts.len(),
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

        validate_knot_vector(&knots_u, degree_u, num_ctrlpts_u, false, true)?;
        validate_knot_vector(&knots_v, degree_v, num_ctrlpts_v, false, true)?;

        if let Some(ref w) = weights {
            if w.len() != n_total {
                return Err(NurbsError::InvalidWeightsLength {
                    expected: n_total,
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
            degree_u,
            degree_v,
            dim,
            num_ctrlpts_u,
            num_ctrlpts_v,
            ctrlpts,
            knots_u,
            knots_v,
            weights,
        })
    }

    #[inline]
    pub fn degree_u(&self) -> usize {
        self.degree_u
    }

    #[inline]
    pub fn degree_v(&self) -> usize {
        self.degree_v
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn num_ctrlpts_u(&self) -> usize {
        self.num_ctrlpts_u
    }

    #[inline]
    pub fn num_ctrlpts_v(&self) -> usize {
        self.num_ctrlpts_v
    }

    #[inline]
    pub fn ctrlpts(&self) -> &[f64] {
        &self.ctrlpts
    }

    #[inline]
    pub fn knots_u(&self) -> &[f64] {
        &self.knots_u
    }

    #[inline]
    pub fn knots_v(&self) -> &[f64] {
        &self.knots_v
    }

    #[inline]
    pub fn weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }

    #[inline]
    pub fn is_rational(&self) -> bool {
        self.weights.is_some()
    }

    #[inline]
    pub fn domain_u(&self) -> (f64, f64) {
        (self.knots_u[self.degree_u], self.knots_u[self.num_ctrlpts_u])
    }

    #[inline]
    pub fn domain_v(&self) -> (f64, f64) {
        (self.knots_v[self.degree_v], self.knots_v[self.num_ctrlpts_v])
    }

    #[inline]
    pub fn is_clamped_u(&self) -> bool {
        is_clamped(&self.knots_u, self.degree_u)
    }

    #[inline]
    pub fn is_clamped_v(&self) -> bool {
        is_clamped(&self.knots_v, self.degree_v)
    }

    pub fn hull_aabb(&self) -> Result<Aabb, NurbsError> {
        Aabb::from_points(&self.ctrlpts, self.dim)
    }
}
