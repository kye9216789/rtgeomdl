mod curve;
mod operators;
mod surface;
#[cfg(test)]
mod tests;

use crate::error::NurbsError;

pub use curve::{constrained_modify, modify_two_weights, modify_weight, reposition_point};
pub use operators::{
    bend_curve, bend_surface, flatten_curve_to_plane, flatten_surface_to_plane, warp_curve,
    warp_surface,
};
pub use surface::{
    constrained_modify_surface, modify_surface_weight, reposition_surface_point, SurfaceConstraint,
};

pub(super) const SUPPORT_EPS: f64 = 1e-14;

pub(super) fn validate_target_slice(
    target: &[f64],
    dim: usize,
    context: &'static str,
) -> Result<(), NurbsError> {
    if target.len() != dim {
        return Err(NurbsError::OutputBufferMismatch {
            expected: dim,
            actual: target.len(),
        });
    }
    for (idx, &v) in target.iter().enumerate() {
        if !v.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context,
                index: idx,
                value: v,
            });
        }
    }
    Ok(())
}
