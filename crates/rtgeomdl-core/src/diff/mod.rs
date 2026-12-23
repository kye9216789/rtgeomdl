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

// A dominant contribution can round the mean to its own control
// before the small residual is multiplied by its weight. Switch
// precision when weight contrast can consume half the significand.
fn wide_weights<'a>(weights: impl Iterator<Item = &'a f64>) -> bool {
    let (min, max) = weights.fold((f64::INFINITY, 0.0_f64), |(lo, hi), &w| {
        (lo.min(w), hi.max(w))
    });
    min < f64::EPSILON.sqrt() * max
}

// If the product of two normal axis factors could be subnormal, at
// least one is smaller than sqrt(MIN_POSITIVE). Screen each grid axis
// once, including its derivative, without forming the tensor product.
fn needs_scaled_axis(span: usize, t: f64, knots: &[f64], value: &[f64], deriv: &[f64]) -> bool {
    use crate::simd::dominant_basis;
    // A value-based shift is unreliable when that basis is stationary.
    let stationary = !deriv.is_empty()
        && deriv[dominant_basis(value)].abs()
            < f64::EPSILON.sqrt() * deriv[dominant_basis(deriv)].abs();
    stationary
        || crate::basis::needs_scaled_basis(span, t, knots, value)
        || value
            .iter()
            .chain(deriv)
            .any(|&x| x != 0.0 && x.abs() < f64::MIN_POSITIVE.sqrt())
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
    gw: Option<&mut [f64]>,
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
    for (i, &ai) in a[..m].iter().enumerate() {
        for (j, &bj) in b[..n].iter().enumerate() {
            let idx = first + i * nv + j;
            let w = weights.map_or(one, |ws| S::from_f64(ws[idx]));
            let basis = ai.mul(bj);
            let r = basis.mul(w);
            if r.larger_abs(peak) {
                peak = r;
                anchor = idx;
            }
            denom = denom.add(r);
            terms.push((idx, basis, r));
        }
    }
    let pivot_u = crate::homog::largest_scaled(&a[m..]);
    let pivot_v = crate::homog::largest_scaled(&b[n..]);
    let weight = |idx: usize| weights.map_or(1.0, |w| w[idx]);
    let mut bar_w = gw.as_ref().map(|_| vec![S::ZERO; terms.len()]);
    let mut gu = S::ZERO;
    let mut gv = S::ZERO;
    for (d, &gd) in g.iter().enumerate() {
        let origin = S::from_f64(cp[anchor * dim + d]);
        let delta = |idx: usize| S::from_f64(cp[idx * dim + d]).sub(origin);
        let mean = terms
            .iter()
            .fold(S::ZERO, |acc, &(idx, _, r)| acc.add(r.mul(delta(idx))))
            .div(denom);
        let factor = S::from_f64(gd).div(denom);
        // Subtract a constant along each derivative row, whose sum is
        // zero. Expand w_i(P_i-C) - w_j(P_j-C) around the larger weight
        // to avoid subtracting two values dominated by the same mean.
        let difference = |idx: usize, pivot: usize| {
            let (wi, wp) = (weight(idx), weight(pivot));
            let dx = S::from_f64(cp[idx * dim + d]).sub(S::from_f64(cp[pivot * dim + d]));
            let dw = S::from_f64(wi).sub(S::from_f64(wp));
            let residual = delta(if wi > wp { idx } else { pivot }).sub(mean);
            dx.mul(S::from_f64(wi.min(wp))).add(dw.mul(residual))
        };
        for (pos, &(idx, basis, r)) in terms.iter().enumerate() {
            let (i, j) = (pos / n, pos % n);
            gp[idx * dim + d] += factor.mul(r).to_f64();
            if let Some(ref mut bar) = bar_w {
                bar[pos] = bar[pos].add(factor.mul(delta(idx).sub(mean)).mul(basis));
            }
            let du = difference(idx, first + pivot_u * nv + j);
            let dv = difference(idx, first + i * nv + pivot_v);
            gu = gu.add(factor.mul(a[m + i]).mul(b[j]).mul(du));
            gv = gv.add(factor.mul(a[i]).mul(b[n + j]).mul(dv));
        }
    }
    if let (Some(dst), Some(bar)) = (gw, bar_w) {
        for ((idx, _, _), w) in terms.into_iter().zip(bar) {
            dst[idx] += w.to_f64();
        }
    }
    (gu.to_f64(), gv.to_f64())
}
