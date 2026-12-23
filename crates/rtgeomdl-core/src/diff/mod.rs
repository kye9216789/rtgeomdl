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
// precision when weight contrast can consume a third of the significand.
fn wide_weights<'a>(weights: impl Iterator<Item = &'a f64>) -> bool {
    let (min, max) = weights.fold((f64::INFINITY, 0.0_f64), |(lo, hi), &w| {
        (lo.min(w), hi.max(w))
    });
    min < f64::EPSILON.cbrt() * max
}

// Independent coordinate units do not indicate a loss of precision
// within a coordinate. Only inspect individual axes after a wide span.
fn wide_controls<'a>(controls: impl Iterator<Item = &'a f64> + Clone, dim: usize) -> bool {
    wide_range(controls.clone())
        && (dim == 1 || (0..dim).any(|d| wide_range(controls.clone().skip(d).step_by(dim))))
}

fn wide_range<'a>(controls: impl Iterator<Item = &'a f64>) -> bool {
    let (min, max) = controls.fold((f64::INFINITY, 0.0_f64), |(lo, hi), &x| {
        let v = x.abs();
        (if v == 0.0 { lo } else { lo.min(v) }, hi.max(v))
    });
    min < f64::EPSILON.sqrt() * max
}

use crate::homog::stationary_quotient;

fn stationary_curve(value: &[f64], deriv: &[f64], weights: &[f64]) -> bool {
    let dot = |row: &[f64]| row.iter().zip(weights).map(|(b, w)| b * w).sum();
    stationary_quotient(value, deriv, dot(value), dot(deriv))
}

fn stationary_patch(u: (&[f64], &[f64]), v: (&[f64], &[f64]), weights: &[f64], nv: usize) -> bool {
    let (mut w, mut du, mut dv) = (0.0, 0.0, 0.0);
    for (i, (&a, &da)) in u.0.iter().zip(u.1).enumerate() {
        let (mut row, mut drow) = (0.0, 0.0);
        for (j, (&b, &db)) in v.0.iter().zip(v.1).enumerate() {
            let weight = weights[i * nv + j];
            row += b * weight;
            drow += db * weight;
        }
        w += a * row;
        du += da * row;
        dv += a * drow;
    }
    stationary_quotient(u.0, u.1, w, du) || stationary_quotient(v.0, v.1, w, dv)
}

// Prefer the shifted mean only for controls close to the chosen origin.
// Translating a small control by a large unrelated origin can erase it.
fn point_residual(
    x: crate::basis::ScaledF64,
    origin: crate::basis::ScaledF64,
    mean: crate::basis::ScaledF64,
    shifted: crate::basis::ScaledF64,
) -> crate::basis::ScaledF64 {
    let offset = x.sub(origin);
    let direct = x.sub(mean);
    if x.larger_abs(offset)
        && x.mul(crate::basis::ScaledF64::from_f64(f64::EPSILON.sqrt()))
            .larger_abs(direct)
    {
        offset.sub(shifted)
    } else {
        direct
    }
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

/// Collapse the transverse basis before contracting the directional
/// rational derivative. A stationary rational coefficient must multiply
/// its control only after quotient differentiation.
fn tensor_tangent(
    axis: &[crate::basis::ScaledF64],
    transverse: &[crate::basis::ScaledF64],
    index: impl Fn(usize, usize) -> usize,
    cp: &[f64],
    weights: Option<&[f64]>,
    g: &[f64],
) -> crate::basis::ScaledF64 {
    use crate::basis::ScaledF64 as S;
    use crate::homog::{largest_scaled, scaled_quotient_rows, scaled_sum};
    let n = axis.len() / 2;
    let dim = g.len();
    let mut rows = axis.to_vec();
    let mut line = vec![S::ZERO; transverse.len()];
    let mut mass = Vec::with_capacity(n);
    let mut points = vec![S::ZERO; n * dim];
    // Rank-one weights factor as w(i,0) w(0,j) / w(0,0).
    // Compare exact binary64 products in scaled double-double form so
    // neither near-separable inputs nor extreme exponents cause snapping.
    let weight = |i, j| S::from_f64(weights.map_or(1.0, |w| w[index(i, j)]));
    let separable = weights.is_none()
        || (1..n).all(|i| {
            (1..transverse.len()).all(|j| {
                let lhs = weight(i, j).mul(weight(0, 0));
                let rhs = weight(i, 0).mul(weight(0, j));
                !lhs.sub(rhs).larger_abs(S::ZERO)
            })
        });
    for i in 0..n {
        for (j, &v) in transverse.iter().enumerate() {
            line[j] = v.mul(weight(if separable { 0 } else { i }, j));
        }
        let total = scaled_sum(line.iter().copied());
        mass.push(if separable { weight(i, 0) } else { total });
        let anchor = largest_scaled(&line);

        for d in 0..dim {
            let x = |j| S::from_f64(cp[index(i, j) * dim + d]);
            // A translated sum can discard the middle term of [M,x,-M].
            // For same-sign controls, translate to preserve constants exactly.
            let base = cp[index(i, anchor) * dim + d];
            let origin = if (0..line.len())
                .any(|j| cp[index(i, j) * dim + d].is_sign_negative() != base.is_sign_negative())
            {
                S::ZERO
            } else {
                x(anchor)
            };
            let shift = scaled_sum(
                line.iter()
                    .enumerate()
                    .map(|(j, &v)| v.mul(x(j).sub(origin))),
            );
            points[i * dim + d] = origin.add(shift.div(total));
        }
    }
    if !separable {
        crate::homog::tensor_quotient_derivative(&mut rows, transverse, &mass, weight);
    } else if weights.is_some() {
        scaled_quotient_rows(&mut rows, &mass, 1);
    }
    let derivative = &rows[n..];
    let pivot = largest_scaled(derivative);
    scaled_sum(g.iter().enumerate().map(|(d, &gd)| {
        let origin = points[pivot * dim + d];
        let tangent = scaled_sum(
            derivative
                .iter()
                .enumerate()
                .map(|(i, &r)| r.mul(points[i * dim + d].sub(origin))),
        );
        tangent.mul(S::from_f64(gd))
    }))
}

/// Evaluate the surface adjoint before rounding tiny tensor products.
#[cold]
#[allow(clippy::too_many_arguments)]
fn scaled_point_vjp(
    u: (&[f64], usize, usize, f64),
    v: (&[f64], usize, usize, f64),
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
    let b = axis(v);
    let m = a.len() / 2;
    let n = b.len() / 2;
    let first = u.1 * nv + v.1;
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
    let gu = tensor_tangent(&a, &b[..n], |i, j| first + i * nv + j, cp, weights, g);
    let gv = tensor_tangent(&b, &a[..m], |j, i| first + i * nv + j, cp, weights, g);
    let mut bar_w = gw.as_ref().map(|_| vec![S::ZERO; terms.len()]);
    for (d, &gd) in g.iter().enumerate() {
        let origin = S::from_f64(cp[anchor * dim + d]);
        let x = |idx: usize| S::from_f64(cp[idx * dim + d]);
        let average = |base| {
            crate::homog::scaled_sum(terms.iter().map(|&(idx, _, r)| r.mul(x(idx).sub(base))))
                .div(denom)
        };
        let mean = average(S::ZERO);
        let shifted = average(origin);
        let factor = S::from_f64(gd).div(denom);
        for (pos, &(idx, basis, r)) in terms.iter().enumerate() {
            gp[idx * dim + d] += factor.mul(r).to_f64();
            if let Some(ref mut bar) = bar_w {
                bar[pos] = bar[pos].add(
                    factor
                        .mul(point_residual(x(idx), origin, mean, shifted))
                        .mul(basis),
                );
            }
        }
    }
    if let (Some(dst), Some(bar)) = (gw, bar_w) {
        for ((idx, _, _), w) in terms.into_iter().zip(bar) {
            dst[idx] += w.to_f64();
        }
    }
    (gu.to_f64(), gv.to_f64())
}
