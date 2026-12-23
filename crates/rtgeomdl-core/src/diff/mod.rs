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

/// Evaluate the adjoint before rounding tiny tensor products. A curve is
/// the one-column case with constant v basis. Retain the parameter units
/// of the original knots throughout the contraction.
#[cold]
#[allow(clippy::too_many_arguments)]
fn scaled_point_vjp(
    u: (&[f64], usize, usize, f64),
    v: Option<(&[f64], usize, usize, f64)>,
    nv: usize,
    cp: &[f64],
    weights: Option<&[f64]>,
    g: &[f64],
    gp: &mut [f64],
    mut gw: Option<&mut [f64]>,
) -> (f64, f64) {
    use crate::basis::{scaled_basis_jet, ScaledF64 as S};
    let axis = |(knots, first, p, t)| scaled_basis_jet(first + p, t, knots, p, 1);
    let a = axis(u);
    let one = S::from_f64(1.0);
    let b = v.map(axis).unwrap_or_else(|| vec![one, S::ZERO]);
    let m = a.len() / 2;
    let n = b.len() / 2;
    let first = u.1 * nv + v.map_or(0, |x| x.1);
    let dim = g.len();
    let mut terms = Vec::with_capacity(m * n);
    let mut denom = S::ZERO;
    let mut peak = S::ZERO;
    let mut anchor = first;
    for i in 0..m {
        for j in 0..n {
            let idx = first + i * nv + j;
            let w = weights.map_or(one, |ws| S::from_f64(ws[idx]));
            let basis = a[i].mul(b[j]);
            let r = basis.mul(w);
            if r.larger_abs(peak) {
                peak = r;
                anchor = idx;
            }
            denom = denom.add(r);
            terms.push((
                idx,
                basis,
                r,
                a[i + m].mul(b[j]).mul(w),
                a[i].mul(b[j + n]).mul(w),
            ));
        }
    }
    let mut gu = S::ZERO;
    let mut gv = S::ZERO;
    for (d, &gd) in g.iter().enumerate() {
        let origin = S::from_f64(cp[anchor * dim + d]);
        let delta = |idx: usize| S::from_f64(cp[idx * dim + d]).sub(origin);
        let mean = terms
            .iter()
            .fold(S::ZERO, |acc, &(idx, _, r, _, _)| {
                acc.add(r.mul(delta(idx)))
            })
            .div(denom);
        let factor = S::from_f64(gd).div(denom);
        for &(idx, basis, r, ru, rv) in &terms {
            let adj = factor.mul(delta(idx).sub(mean));
            gp[idx * dim + d] += factor.mul(r).to_f64();
            if let Some(ref mut bar) = gw {
                bar[idx] += adj.mul(basis).to_f64();
            }
            gu = gu.add(adj.mul(ru));
            gv = gv.add(adj.mul(rv));
        }
    }
    (gu.to_f64(), gv.to_f64())
}
