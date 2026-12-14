mod aabb;
mod candidates;
mod project;
#[cfg(test)]
mod tests;

use crate::curve::NurbsCurve;
use crate::error::NurbsError;

pub use aabb::{hull_aabb, Aabb};
pub use project::{project_point, project_points_batch};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectionOptions {
    pub point_tol: f64,
    pub cosine_tol: f64,
    pub max_iter: usize,
    pub samples_per_span: usize,
    pub top_k: usize,
    pub periodic: Option<bool>,
}

impl Default for ProjectionOptions {
    fn default() -> Self {
        Self {
            point_tol: 1e-12,
            cosine_tol: 1e-12,
            max_iter: 64,
            samples_per_span: 0,
            top_k: 4,
            periodic: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProjectionResult {
    pub u: f64,
    pub point: Vec<f64>,
    pub distance: f64,
    pub iterations: usize,
    pub converged: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BatchProjection {
    pub params: Vec<f64>,
    pub points: Vec<f64>,
    pub distances: Vec<f64>,
    pub iterations: Vec<usize>,
    pub converged: Vec<bool>,
}

impl NurbsCurve {
    pub fn hull_aabb(&self) -> Aabb {
        hull_aabb(self)
    }

    pub fn project_point(
        &self,
        target: &[f64],
        init_u: Option<f64>,
        options: Option<ProjectionOptions>,
    ) -> Result<ProjectionResult, NurbsError> {
        project_point(self, target, init_u, options)
    }

    pub fn project_points_batch(
        &self,
        targets: &[f64],
        init_u: Option<&[f64]>,
        options: Option<ProjectionOptions>,
    ) -> Result<BatchProjection, NurbsError> {
        project_points_batch(self, targets, init_u, options)
    }
}
