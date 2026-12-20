mod curve_eval;
mod fit;
mod project;
mod surface_eval;
#[cfg(test)]
mod tests;

use crate::error::NurbsError;

pub use curve_eval::{
    curve_eval_ders_jvp, curve_eval_ders_vjp, curve_eval_jvp, curve_eval_vjp,
};
pub use fit::{CurveLsqDiffPlan, SurfaceLsqDiffPlan};
pub use project::{
    project_curve_distance_vjp, project_curve_vjp, project_surface_distance_vjp,
    project_surface_vjp,
};
pub use surface_eval::{
    surface_eval_ders1_vjp, surface_eval_grid_vjp, surface_eval_jvp, surface_eval_vjp,
};

/// Reverse-mode (VJP) gradients returned by [`curve_eval_vjp`] and [`curve_eval_ders_vjp`].
#[derive(Debug, Clone, PartialEq)]
pub struct CurveEvalVjp {
    /// Gradient with respect to evaluation parameters `params` (length `M`).
    pub grad_u: Vec<f64>,
    /// Flat row-major gradient with respect to control points (length `num_ctrlpts * dim`).
    pub grad_ctrlpts: Vec<f64>,
    /// Gradient with respect to rational weights (length `num_ctrlpts`), or `None` if non-rational.
    pub grad_weights: Option<Vec<f64>>,
}

/// Reverse-mode (VJP) gradients returned by [`surface_eval_vjp`], [`surface_eval_grid_vjp`],
/// and [`surface_eval_ders1_vjp`].
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceEvalVjp {
    /// Gradient with respect to U parameters (`M` for scattered, `Mu` for grid).
    pub grad_u: Vec<f64>,
    /// Gradient with respect to V parameters (`M` for scattered, `Mv` for grid).
    pub grad_v: Vec<f64>,
    /// Flat row-major gradient with respect to the control net (`nu * nv * dim`).
    pub grad_ctrlpts: Vec<f64>,
    /// Gradient with respect to rational weights (`nu * nv`), or `None` if non-rational.
    pub grad_weights: Option<Vec<f64>>,
}

/// Envelope-theorem VJP gradients returned by [`project_curve_distance_vjp`] and
/// [`project_surface_distance_vjp`].
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectDistanceVjp {
    /// Flat row-major gradient with respect to target points (`N * dim`).
    pub grad_targets: Vec<f64>,
    /// Flat row-major gradient with respect to control points / control net.
    pub grad_ctrlpts: Vec<f64>,
    /// Gradient with respect to rational weights, or `None` if non-rational.
    pub grad_weights: Option<Vec<f64>>,
}

/// KKT Implicit Function Theorem VJP gradients returned by [`project_curve_vjp`].
#[derive(Debug, Clone, PartialEq)]
pub struct CurveProjectVjp {
    /// Flat row-major gradient with respect to target points (`N * dim`).
    pub grad_targets: Vec<f64>,
    /// Flat row-major gradient with respect to curve control points (`num_ctrlpts * dim`).
    pub grad_ctrlpts: Vec<f64>,
    /// Gradient with respect to rational weights (`num_ctrlpts`), or `None` if non-rational.
    pub grad_weights: Option<Vec<f64>>,
    /// Per-query mask indicating parameter clamping at domain endpoints or interior C0 kinks.
    pub clamped: Vec<bool>,
    /// Per-query mask indicating focal-point / medial-axis Hessian singularity masking.
    pub singular: Vec<bool>,
}

/// 4-state KKT Implicit Function Theorem VJP gradients returned by [`project_surface_vjp`].
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceProjectVjp {
    /// Flat row-major gradient with respect to target points (`N * dim`).
    pub grad_targets: Vec<f64>,
    /// Flat row-major gradient with respect to the surface control net (`nu * nv * dim`).
    pub grad_ctrlpts: Vec<f64>,
    /// Gradient with respect to rational weights (`nu * nv`), or `None` if non-rational.
    pub grad_weights: Option<Vec<f64>>,
    /// Per-query mask indicating U-direction boundary or kink clamping.
    pub clamped_u: Vec<bool>,
    /// Per-query mask indicating V-direction boundary or kink clamping.
    pub clamped_v: Vec<bool>,
    /// Per-query mask indicating reduced Hessian singularity masking.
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
