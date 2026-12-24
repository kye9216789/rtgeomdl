//! Extend the sparse control system with two local columns per observation.
//! The sparse factorization handles the UV blocks and their control coupling
//! together, without constructing a dense observation-by-control Jacobian.
use super::assembly::System;
use crate::{NurbsError, NurbsSurface};

// With finite domain length we work in the native interval. Halve both
// endpoints only if subtracting them would overflow.
fn domain_scale((lo, hi): (f64, f64)) -> (f64, f64) {
    let coord = if (hi - lo).is_finite() { 1. } else { 0.5 };
    (coord, coord * hi - coord * lo)
}

pub(super) fn augment(
    sys: &mut System,
    s: &NurbsSurface,
    points: &[f64],
    u: &[f64],
    v: &[f64],
    weights: &[f64],
    grid: Option<(usize, usize)>,
) -> Result<(), NurbsError> {
    let basis = s.basis_matrix_csr(u, v, 0, 0, true)?;
    let jets = s.eval_ders_batch(u, v, 1)?;
    let domains = [s.domain_u(), s.domain_v()];
    let scales = domains.map(domain_scale);
    for (i, jet) in jets.chunks_exact(12).enumerate() {
        let base = sys.gradient.len();
        sys.gradient.extend([0., 0.]);
        let w = weights[i];
        if w == 0. {
            continue;
        }
        let fixed = grid.map_or([false; 2], |(rows, cols)| {
            [
                i / cols == 0 || i / cols == rows - 1,
                i % cols == 0 || i % cols == cols - 1,
            ]
        });
        let mut free = [false; 2];
        let mut columns = [[0.; 3]; 2];
        for (axis, (t, (lo, hi), tangent)) in [
            (u[i], domains[0], &jet[6..9]),
            (v[i], domains[1], &jet[3..6]),
        ]
        .into_iter()
        .enumerate()
        {
            if fixed[axis] {
                continue;
            }
            // Chain rule for a step measured as a fraction of the
            // domain. Damping and stopping use these same column units.
            let (coord, width) = scales[axis];
            let column = &mut columns[axis];
            for (out, x) in column.iter_mut().zip(tangent) {
                *out = width * x / coord;
            }
            let dot = |other: &[f64]| {
                column
                    .iter()
                    .enumerate()
                    .map(|(k, x)| x * (other[k] - jet[k]))
                    .sum::<f64>()
            };
            let g = -w * dot(&points[3 * i..]);
            // At a box bound suppress only outward descent. A cloud extremum
            // has no prescribed correspondence to a true patch edge.
            if (t == lo && g > 0.) || (t == hi && g < 0.) {
                continue;
            }
            free[axis] = true;
            let row = base + axis;
            sys.gradient[row] = g;
            sys.lower
                .push((row, row, w * column.iter().map(|x| x * x).sum::<f64>()));
            for k in basis.indptr[i]..basis.indptr[i + 1] {
                let id = basis.indices[k];
                let a = w * basis.data[k];
                for (c, x) in column.iter().enumerate() {
                    sys.lower.push((row, 4 * id + c, a * x));
                }
                sys.lower
                    .push((row, 4 * id + 3, a * dot(&s.ctrlpts()[3 * id..])));
            }
        }
        if free == [true, true] {
            sys.lower.push((
                base + 1,
                base,
                w * (0..3).map(|k| columns[0][k] * columns[1][k]).sum::<f64>(),
            ));
        }
    }
    Ok(())
}

// Clamp the joint predictor, then correct cloud correspondences on the
// nonlinear trial surface. Only accept pointwise improvements. Grid edges
// have one-sided constraints that an unconstrained projection could violate.
pub(super) fn trial(
    candidate: &NurbsSurface,
    points: &[f64],
    weights: &[f64],
    u: &[f64],
    v: &[f64],
    delta: &mut [f64],
    cloud: bool,
) -> Result<(super::Params, bool), NurbsError> {
    let mut clipped = false;
    let mut us = u.to_vec();
    let mut vs = v.to_vec();
    let domains = [candidate.domain_u(), candidate.domain_v()];
    let scales = domains.map(domain_scale);
    for (i, d) in delta.chunks_exact_mut(2).enumerate() {
        for (((step, (coord, width)), t), (lo, hi)) in d
            .iter_mut()
            .zip(scales)
            .zip([&mut us[i], &mut vs[i]])
            .zip(domains)
        {
            if *step == 0. {
                continue;
            }
            let previous = coord * *t;
            let raw = step.mul_add(width, previous) / coord;
            let x = raw.clamp(lo, hi);
            clipped |= raw != x;
            // Feed the feasible predictor back into the quadratic model
            // in the same dimensionless coordinate used by its Jacobian.
            *step = (coord * x - previous) / width;
            *t = x;
        }
    }
    if cloud {
        let proj = candidate.project_points_batch_with_inits(
            points,
            &us,
            &vs,
            Some(crate::surface::SurfaceProjectionOptions {
                point_tol: 16. * f64::EPSILON,
                ..Default::default()
            }),
        )?;
        let current = candidate.eval_batch(&us, &vs)?;
        for (i, (p, q)) in current
            .chunks_exact(3)
            .zip(points.chunks_exact(3))
            .enumerate()
        {
            if weights[i] > 0. && proj.distances[i] < crate::param::dist(p, q) {
                us[i] = proj.params_u[i];
                vs[i] = proj.params_v[i];
            }
        }
    }

    Ok(((us, vs), clipped))
}

#[cfg(test)]
mod verification_198 {
    use super::*;

    #[test]
    fn clipped_trial_returns_dimensionless_displacements_to_the_model() {
        let width = 2_f64.powi(-520);
        for (wu, wv) in [(1., 1.), (width, 1.), (1., width), (width, width)] {
            let surface = NurbsSurface::new(
                1,
                1,
                2,
                2,
                3,
                vec![0.; 12],
                vec![0., 0., wu, wu],
                vec![0., 0., wv, wv],
                None,
            )
            .unwrap();
            let mut delta = [-0.75, 0.75, 0.25, -0.25, 0., 0.];
            let ((u, v), clipped) = trial(
                &surface,
                &[0.; 9],
                &[1., 1., 0.],
                &[wu / 4., wu / 4., wu / 4.],
                &[wv / 2., wv / 2., wv / 2.],
                &mut delta,
                false,
            )
            .unwrap();
            // Every input and result is exactly representable on these
            // power-of-two charts, including both boundaries.
            assert!(clipped);
            assert_eq!(u, [0., wu / 2., wu / 4.]);
            assert_eq!(v, [wv, wv / 4., wv / 2.]);
            assert_eq!(delta, [-0.25, 0.5, 0.25, -0.25, 0., 0.]);
        }
    }
}
