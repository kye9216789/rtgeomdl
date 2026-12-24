//! Extend the sparse control system with two local columns per observation.
//! The sparse factorization handles the UV blocks and their control coupling
//! together, without constructing a dense observation-by-control Jacobian.
use super::assembly::System;
use crate::{NurbsError, NurbsSurface};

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
        for (axis, (t, (lo, hi), tangent)) in [
            (u[i], s.domain_u(), &jet[6..9]),
            (v[i], s.domain_v(), &jet[3..6]),
        ]
        .into_iter()
        .enumerate()
        {
            let dot = |other: &[f64]| {
                tangent
                    .iter()
                    .enumerate()
                    .map(|(k, x)| x * (other[k] - jet[k]))
                    .sum::<f64>()
            };
            let g = -w * dot(&points[3 * i..]);
            // At a box bound suppress only outward descent. A cloud extremum
            // has no prescribed correspondence to a true patch edge.
            if fixed[axis] || (t == lo && g > 0.) || (t == hi && g < 0.) {
                continue;
            }
            free[axis] = true;
            let row = base + axis;
            sys.gradient[row] = g;
            sys.lower
                .push((row, row, w * tangent.iter().map(|x| x * x).sum::<f64>()));
            for k in basis.indptr[i]..basis.indptr[i + 1] {
                let id = basis.indices[k];
                let a = w * basis.data[k];
                for (c, x) in tangent.iter().enumerate() {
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
                w * (0..3).map(|k| jet[3 + k] * jet[6 + k]).sum::<f64>(),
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
    for (i, d) in delta.chunks_exact_mut(2).enumerate() {
        for ((step, t), (lo, hi)) in d
            .iter_mut()
            .zip([&mut us[i], &mut vs[i]])
            .zip([candidate.domain_u(), candidate.domain_v()])
        {
            let raw = *t + *step;
            let x = raw.clamp(lo, hi);
            clipped |= raw != x;
            *step = x - *t;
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
