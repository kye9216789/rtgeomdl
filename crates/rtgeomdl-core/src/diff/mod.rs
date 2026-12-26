mod cubic_envelope;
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
#[doc(hidden)]
pub use project::{project_curve_distance_vjp_saved, project_curve_vjp_saved};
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

/// Exceptional A4.4 contraction on common integer grids. The basis
/// denominators cancel, including for genuinely nonseparable weights.
/// Form the scalar objective g·S so no tensor Jacobian is materialized.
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
    mut gw: Option<&mut [f64]>,
) -> (f64, f64) {
    use crate::basis::{integer_basis_jet, integer_grid, ScaledF64 as S};
    use num_bigint::BigInt;
    let (a, eu) = integer_basis_jet(u.1, u.2, u.0, u.3, 1);
    let (b, ev) = integer_basis_jet(v.1, v.2, v.0, v.3, 1);
    let (m, n, dim) = (u.2 + 1, v.2 + 1, g.len());
    let index = |k: usize| (u.1 + k / n) * nv + v.1 + k % n;
    let (w, ew) = integer_grid((0..m * n).map(|k| weights.map_or(1.0, |ws| ws[index(k)])));
    let (points, ec) = integer_grid((0..m * n).flat_map(|k| {
        let start = index(k) * dim;
        cp[start..start + dim].iter().copied()
    }));
    let (bar, eg) = integer_grid(g.iter().copied());
    let objective: Vec<BigInt> = points
        .chunks_exact(dim)
        .map(|x| x.iter().zip(&bar).map(|(z, h)| z * h).sum())
        .collect();
    let mut den = BigInt::ZERO;
    let mut num = BigInt::ZERO;
    for k in 0..m * n {
        let r = &a[k / n] * &b[k % n] * &w[k];
        den += &r;
        num += r * &objective[k];
    }
    let denom = S::from_integer(&den, 0);
    let square = S::from_integer(&(&den * &den), 0);
    let mut du = BigInt::ZERO;
    let mut dv = BigInt::ZERO;
    for k in 0..m * n {
        let (i, j, idx) = (k / n, k % n, index(k));
        let basis = &a[i] * &b[j];
        let residual = &objective[k] * &den - &num;
        let weighted = &residual * &w[k];
        du += &a[m + i] * &b[j] * &weighted;
        dv += &a[i] * &b[n + j] * weighted;
        let r = S::from_integer(&(&basis * &w[k]), 0).div(denom);
        for (d, &gd) in g.iter().enumerate() {
            gp[idx * dim + d] += r.mul(S::from_f64(gd)).to_f64();
        }
        if let Some(ref mut dst) = gw {
            dst[idx] += S::from_integer(&(basis * residual), ec + eg - ew)
                .div(square)
                .to_f64();
        }
    }
    (
        S::from_integer(&du, ec + eg - eu).div(square).to_f64(),
        S::from_integer(&dv, ec + eg - ev).div(square).to_f64(),
    )
}
