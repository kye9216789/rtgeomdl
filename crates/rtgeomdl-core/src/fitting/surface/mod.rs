mod global;
mod local;
#[cfg(test)]
mod tests;

pub use global::{approximate_surface, interpolate_surface, interpolate_surface_with_params};
pub use local::local_interpolate_surface;

use crate::error::NurbsError;
use crate::surface::NurbsSurface;

#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceFitResult {
    pub surface: NurbsSurface,
    pub max_error: f64,
    pub rms_error: f64,
}

pub fn compute_surface_eval_errors(
    surface: &NurbsSurface,
    params_u: &[f64],
    params_v: &[f64],
    grid: &[f64],
) -> Result<(f64, f64), NurbsError> {
    let dim = surface.dim();
    let total_pts = params_u
        .len()
        .checked_mul(params_v.len())
        .ok_or(NurbsError::InvalidRange {
            reason: "surface evaluation grid size overflows usize",
        })?;
    let expected = total_pts.checked_mul(dim).ok_or(NurbsError::InvalidRange {
        reason: "surface evaluation grid buffer size overflows usize",
    })?;
    if grid.len() != expected {
        return Err(NurbsError::OutputBufferMismatch {
            expected,
            actual: grid.len(),
        });
    }
    if total_pts == 0 {
        return Ok((0.0, 0.0));
    }
    let evals = surface.eval_grid(params_u, params_v)?;
    let mut max_err = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for idx in 0..total_pts {
        let base = idx * dim;
        let mut d_sq = 0.0_f64;
        for d in 0..dim {
            let diff = evals[base + d] - grid[base + d];
            d_sq += diff * diff;
        }
        let dist = d_sq.sqrt();
        if dist > max_err {
            max_err = dist;
        }
        sum_sq += d_sq;
    }
    Ok((max_err, (sum_sq / total_pts as f64).sqrt()))
}
