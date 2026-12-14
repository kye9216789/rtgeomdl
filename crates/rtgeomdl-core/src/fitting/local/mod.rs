mod approx;
mod interp;
mod tangents;

#[cfg(test)]
mod tests;

pub use approx::{approx_local_cubic, approx_local_rat_quadratic};
pub use interp::{interp_local_cubic, interp_local_parabolic, interp_local_rat_quadratic};
pub use tangents::{estimate_tangents, TangentMethod};

use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::param::dot;
use crate::roots::solve_2x2_closed_form;

pub(super) struct RatQuadSeg {
    pub r: Vec<f64>,
    pub w1: f64,
    pub end: Vec<f64>,
    pub du: f64,
    pub c1_join: bool,
}

pub(super) struct TangentRayIntersection {
    pub midpoint: Vec<f64>,
    pub gap: f64,
    pub t01: f64,
}

pub(super) fn intersect_tangent_rays(
    q0: &[f64],
    q1: &[f64],
    t0: &[f64],
    t1: &[f64],
    chord: &[f64],
    bounds: (f64, f64, f64),
) -> Option<TangentRayIntersection> {
    let (min_g, max_g, max_gap) = bounds;
    let t01 = dot(t0, t1);
    let rhs0 = dot(t0, chord);
    let rhs1 = dot(t1, chord);
    let (g0, g1) = solve_2x2_closed_form(1.0, t01, t01, 1.0, rhs0, rhs1, 1e-10)?;
    if !(g0 > min_g && g1 > min_g && g0 < max_g && g1 < max_g) {
        return None;
    }
    let dim = q0.len();
    let mut midpoint = vec![0.0_f64; dim];
    let mut gap_sq = 0.0_f64;
    for d in 0..dim {
        let a = q0[d] + g0 * t0[d];
        let b = q1[d] - g1 * t1[d];
        let diff = a - b;
        gap_sq += diff * diff;
        midpoint[d] = 0.5 * (a + b);
    }
    let gap = gap_sq.sqrt();
    if gap <= max_gap {
        Some(TangentRayIntersection { midpoint, gap, t01 })
    } else {
        None
    }
}

pub(super) fn assemble_rat_quad_segs(
    start: &[f64],
    dim: usize,
    segs: &[RatQuadSeg],
) -> Result<NurbsCurve, NurbsError> {
    if segs.is_empty() {
        return Err(NurbsError::EmptyControlPoints);
    }
    let total_u: f64 = segs.iter().map(|s| s.du).sum();
    let inv_total = if total_u > 0.0 { 1.0 / total_u } else { 1.0 };

    let mut ctrlpts = Vec::new();
    let mut weights = Vec::new();
    let mut knots = vec![0.0, 0.0, 0.0];

    ctrlpts.extend_from_slice(start);
    weights.push(1.0);

    let mut acc_u = 0.0_f64;
    let last_idx = segs.len() - 1;
    for (idx, seg) in segs.iter().enumerate() {
        ctrlpts.extend_from_slice(&seg.r);
        weights.push(seg.w1);
        acc_u += seg.du * inv_total;
        let u_val = if idx == last_idx { 1.0 } else { acc_u };
        if idx == last_idx {
            ctrlpts.extend_from_slice(&seg.end);
            weights.push(1.0);
            knots.extend_from_slice(&[1.0, 1.0, 1.0]);
        } else if seg.c1_join {
            knots.push(u_val);
        } else {
            ctrlpts.extend_from_slice(&seg.end);
            weights.push(1.0);
            knots.push(u_val);
            knots.push(u_val);
        }
    }

    NurbsCurve::new(2, dim, ctrlpts, knots, Some(weights))
}
