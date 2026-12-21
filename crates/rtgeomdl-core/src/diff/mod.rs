mod curve_eval;
mod fit;
mod project;
mod surface_eval;
#[cfg(test)]
mod tests;

use crate::error::NurbsError;

pub use curve_eval::{
    curve_eval_ders_jvp, curve_eval_ders_vjp, curve_eval_ders_vjp_batch, curve_eval_jvp,
    curve_eval_vjp, curve_eval_vjp_batch,
};
pub use fit::{CurveLsqDiffPlan, SurfaceLsqDiffPlan};
pub use project::{
    project_curve_distance_vjp, project_curve_vjp, project_surface_distance_vjp,
    project_surface_vjp,
};
pub use surface_eval::{
    surface_eval_ders1_vjp, surface_eval_grid_vjp, surface_eval_grid_vjp_batch, surface_eval_jvp,
    surface_eval_vjp, surface_eval_vjp_batch,
};

#[derive(Debug, Clone, PartialEq)]
pub struct CurveEvalVjp {
    pub grad_u: Vec<f64>,
    pub grad_ctrlpts: Vec<f64>,
    pub grad_weights: Option<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceEvalVjp {
    pub grad_u: Vec<f64>,
    pub grad_v: Vec<f64>,
    pub grad_ctrlpts: Vec<f64>,
    pub grad_weights: Option<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProjectDistanceVjp {
    pub grad_targets: Vec<f64>,
    pub grad_ctrlpts: Vec<f64>,
    pub grad_weights: Option<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CurveProjectVjp {
    pub grad_targets: Vec<f64>,
    pub grad_ctrlpts: Vec<f64>,
    pub grad_weights: Option<Vec<f64>>,
    pub clamped: Vec<bool>,
    pub singular: Vec<bool>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceProjectVjp {
    pub grad_targets: Vec<f64>,
    pub grad_ctrlpts: Vec<f64>,
    pub grad_weights: Option<Vec<f64>>,
    pub clamped_u: Vec<bool>,
    pub clamped_v: Vec<bool>,
    pub singular: Vec<bool>,
}

pub(crate) fn validate_finite_slice(
    values: &[f64],
    context: &'static str,
) -> Result<(), NurbsError> {
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context,
                index,
                value,
            });
        }
    }
    Ok(())
}

pub(crate) fn validate_tangent_inputs(
    expected_p: usize,
    expected_w: Option<usize>,
    tan_ctrlpts: Option<&[f64]>,
    tan_weights: Option<&[f64]>,
) -> Result<(), NurbsError> {
    if let Some(tp) = tan_ctrlpts {
        if tp.len() != expected_p {
            return Err(NurbsError::OutputBufferMismatch {
                expected: expected_p,
                actual: tp.len(),
            });
        }
        validate_finite_slice(tp, "tan_ctrlpts")?;
    }
    match (expected_w, tan_weights) {
        (Some(nw), Some(tw)) => {
            if tw.len() != nw {
                return Err(NurbsError::InvalidWeightsLength {
                    expected: nw,
                    actual: tw.len(),
                });
            }
            validate_finite_slice(tw, "tan_weights")?;
        }
        (None, Some(_)) => {
            return Err(NurbsError::InvalidParameters {
                reason: "weight tangents provided for a non-rational geometry",
            });
        }
        _ => {}
    }
    Ok(())
}

pub(crate) fn checked_product_2(
    a: usize,
    b: usize,
    reason: &'static str,
) -> Result<usize, NurbsError> {
    a.checked_mul(b)
        .ok_or(NurbsError::InvalidRange { reason })
}

pub(crate) fn checked_product_3(
    a: usize,
    b: usize,
    c: usize,
    reason: &'static str,
) -> Result<usize, NurbsError> {
    a.checked_mul(b)
        .and_then(|ab| ab.checked_mul(c))
        .ok_or(NurbsError::InvalidRange { reason })
}
