//! Fixed or jointly optimized UV refinement in the caller's centered, normalized XYZ frame.
use super::assembly::{assemble, System};
use crate::error::NurbsError;
use crate::linalg::{solve_sparse_spd_multi_rhs, LinalgPar, SparseSymbolicPlan};
use crate::surface::NurbsSurface;

fn rebuild(s: &NurbsSurface, xyz: Vec<f64>, weights: Vec<f64>) -> Result<NurbsSurface, NurbsError> {
    NurbsSurface::new(
        s.degree_u(),
        s.degree_v(),
        s.num_ctrlpts_u(),
        s.num_ctrlpts_v(),
        3,
        xyz,
        s.knots_u().to_vec(),
        s.knots_v().to_vec(),
        Some(weights),
    )
}

// Remove the unidentifiable common log offset before exponentiation. Reject
// unrepresentable ratios instead of clamping and changing the search direction.
fn centered(mut logs: Vec<f64>) -> Result<Vec<f64>, NurbsError> {
    let mean = logs.iter().sum::<f64>() / logs.len() as f64;
    for (index, w) in logs.iter_mut().enumerate() {
        *w = (*w - mean).exp();
        if !w.is_finite() || *w <= 0.0 {
            return Err(NurbsError::NonPositiveWeight { index, weight: *w });
        }
    }
    Ok(logs)
}

// At fixed weights both data and fairness residuals are linear in XYZ.
// One scalar Gram matrix serves all three coordinates. Only project at
// initialization: subsequent joint LM steps retain the local sparse pattern.
fn project_controls(s: &NurbsSurface, sys: &System) -> Result<Option<NurbsSurface>, NurbsError> {
    let gram: Vec<_> = sys
        .lower
        .iter()
        .filter(|&&(i, j, _)| i % 4 == 0 && j % 4 == 0)
        .map(|&(i, j, x)| (i / 4, j / 4, x))
        .collect();
    let rhs: Vec<_> = sys
        .gradient
        .chunks_exact(4)
        .flat_map(|g| [-g[0], -g[1], -g[2]])
        .collect();
    let delta = match solve_sparse_spd_multi_rhs(rhs.len() / 3, &gram, &rhs, 3, LinalgPar::Seq) {
        Ok(d) => d,
        // Unobserved controls or a deficient sampling grid need damping.
        Err(NurbsError::SingularSystem { .. }) => return Ok(None),
        Err(e) => return Err(e),
    };
    let xyz = s.ctrlpts().iter().zip(delta).map(|(p, d)| p + d).collect();
    rebuild(s, xyz, s.weights().unwrap().to_vec()).map(Some)
}

fn trial(s: &NurbsSurface, delta: &[f64]) -> Result<Option<NurbsSurface>, NurbsError> {
    let mut xyz = s.ctrlpts().to_vec();
    let mut logs = Vec::with_capacity(delta.len() / 4);
    for ((p, &w), d) in xyz
        .chunks_exact_mut(3)
        .zip(s.weights().unwrap())
        .zip(delta.chunks_exact(4))
    {
        for k in 0..3 {
            p[k] += d[k];
        }
        logs.push(w.ln() + d[3]);
    }
    // Trust region in relative weight space. Re-damp large steps so a
    // nearly invisible control cannot disappear in a single iteration.
    let mean = logs.iter().sum::<f64>() / logs.len() as f64;
    if logs
        .iter()
        .zip(s.weights().unwrap())
        .any(|(a, w)| (a - mean - w.ln()).abs() > 2.0)
    {
        return Ok(None);
    }
    rebuild(s, xyz, centered(logs)?).map(Some)
}

pub(super) enum Phase {
    Fixed,
    WarmStart,
    Joint,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn optimize(
    initial: &NurbsSurface,
    points: &[f64],
    u: &mut [f64],
    v: &mut [f64],
    weights: &[f64],
    lambda: f64,
    max_iter: usize,
    tol: f64,
    phase: Phase,
    grid: Option<(usize, usize)>,
    resolution_cost: f64,
) -> Result<(NurbsSurface, usize, bool), NurbsError> {
    if initial.dim() != 3 {
        return Err(NurbsError::InvalidDimension { dim: initial.dim() });
    }
    let n = initial.ctrlpts().len() / 3;
    let logs = initial
        .weights()
        .map_or_else(|| vec![0.; n], |w| w.iter().map(|x| x.ln()).collect());
    let mut s = rebuild(initial, initial.ctrlpts().to_vec(), centered(logs)?)?;
    let evaluate = |surface: &NurbsSurface, u: &[f64], v: &[f64], linearize| {
        let sys = assemble(surface, points, u, v, weights, lambda, linearize)?;
        if !sys.cost.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "rational surface objective",
                index: 0,
                value: sys.cost,
            });
        }
        Ok(sys)
    };
    let joint = matches!(phase, Phase::Joint);
    let mut can_refine = matches!(phase, Phase::Fixed) && lambda == 0.;
    let mut mu = 1e-4_f64;
    for iter in 0..max_iter {
        let mut sys = evaluate(&s, u, v, true)?;
        if iter == 0 && sys.cost > 0.0 {
            if let Some(p) = project_controls(&s, &sys)? {
                if evaluate(&p, u, v, false)?.cost < sys.cost {
                    s = p;
                    sys = evaluate(&s, u, v, true)?;
                }
            }
        }
        let controls = sys.gradient.len();
        if joint {
            super::uv::augment(&mut sys, &s, points, u, v, weights, grid)?;
        }
        let m = sys.gradient.len();
        let mut diag = vec![0.; m];
        for &(i, j, x) in &sys.lower {
            if i == j {
                diag[i] += x;
            }
        }
        let peak = diag.iter().copied().fold(0., f64::max);
        // Relative diagonal damping preserves uniform objective scaling.
        // The floor also gives unsupported columns a positive pivot.
        for d in &mut diag {
            *d = d.max(peak * f64::EPSILON).max(f64::MIN_POSITIVE);
        }
        let mut grad = 0.0_f64;
        for (index, (&g, &d)) in sys.gradient.iter().zip(&diag).enumerate() {
            let value = g / d.sqrt();
            if !value.is_finite() || !d.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "rational surface scaled gradient",
                    index,
                    value,
                });
            }
            grad = grad.max(value.abs());
        }
        // Maximum residual/Jacobian-column cosine, with a roundoff floor
        // for exact data in normalized coordinates.
        if grad <= tol * sys.cost.sqrt() {
            return Ok((s, iter, true));
        }
        let roundoff = 8. * f64::EPSILON;
        let at_floor = grad <= roundoff * peak.sqrt();
        if at_floor {
            // A small column gradient can hide a resolvable residual in a
            // weakly sampled region. Try one more damped step only when the
            // weighted RMS exceeds roundoff and a single-column decrease
            // (grad² / 2) exceeds the rounding error in the objective.
            if !can_refine
                || iter + 1 == max_iter
                || sys.cost <= 0.5 * roundoff * roundoff * weights.iter().sum::<f64>()
                || grad <= (2. * f64::EPSILON).sqrt() * sys.cost.sqrt()
            {
                return Ok((s, iter, true));
            }
            can_refine = false;
        }
        // Unobserved seam motion can reduce the residual of quantized
        // inputs while opening a gap. A resolution stop is not stationarity.
        if sys.cost <= resolution_cost {
            return Ok((s, iter, false));
        }
        let rhs: Vec<_> = sys.gradient.iter().map(|g| -g).collect();
        let offset = sys.lower.len();
        sys.lower.extend((0..m).map(|i| (i, i, 1.)));
        let plan = SparseSymbolicPlan::analyze_lower(m, &sys.lower)?;
        let mut accepted = false;
        let mut solved = false;
        let attempts = if at_floor { 1 } else { 20 };
        for _ in 0..attempts {
            for (entry, d) in sys.lower[offset..].iter_mut().zip(&diag) {
                entry.2 = mu * d;
            }
            let used = mu;
            mu *= 10.;
            let mut delta = match plan
                .factor_numeric(&sys.lower, LinalgPar::Seq)
                .and_then(|f| f.solve_multi(&rhs, 1, LinalgPar::Seq))
            {
                Ok(d) => d,
                Err(NurbsError::SingularSystem { .. }) => continue,
                Err(e) => return Err(e),
            };
            solved = true;
            let Some(candidate) = trial(&s, &delta[..controls])? else {
                continue;
            };
            let (next, clipped) = if joint {
                let (params, clipped) = super::uv::trial(
                    &candidate,
                    points,
                    weights,
                    u,
                    v,
                    &mut delta[controls..],
                    grid.is_none(),
                )?;
                (Some(params), clipped)
            } else {
                (None, false)
            };
            let (tu, tv) = next
                .as_ref()
                .map_or((&u[..], &v[..]), |(a, b)| (&a[..], &b[..]));
            let reduction = sys.cost - evaluate(&candidate, tu, tv, false)?.cost;
            if reduction <= 0. {
                continue;
            }
            // Compare the nonlinear (conditionally projected) cost with
            // the joint linear model at the feasible predictor. A clipped
            // predictor no longer satisfies the damped normal equations.
            let predicted = if clipped {
                let linear = delta.iter().zip(&rhs).map(|(x, b)| x * b).sum::<f64>();
                linear
                    - sys.lower[..offset]
                        .iter()
                        .map(|&(i, j, h)| {
                            let term = h * delta[i] * delta[j];
                            if i == j {
                                0.5 * term
                            } else {
                                term
                            }
                        })
                        .sum::<f64>()
            } else {
                0.5 * delta
                    .iter()
                    .zip(&rhs)
                    .zip(&diag)
                    .map(|((&x, &b), &d)| x * (b + used * d * x))
                    .sum::<f64>()
            };
            let ratio = if predicted > 0. {
                reduction / predicted
            } else {
                0.
            };
            mu = (used
                * if ratio > 0.75 {
                    0.2
                } else if ratio < 0.25 {
                    4.
                } else {
                    1.
                })
            .max(if joint { 64. * f64::EPSILON } else { 1e-12 });
            if let Some((us, vs)) = next {
                u.copy_from_slice(&us);
                v.copy_from_slice(&vs);
            }
            s = candidate;
            accepted = true;
            // Heavy damping alone can make both the step and decrease tiny.
            if used < 1. && reduction <= tol * sys.cost && delta.iter().all(|x| x.abs() <= tol) {
                return Ok((s, iter + 1, true));
            }
            break;
        }
        if at_floor && !accepted {
            // Keep the original stationary iterate if refinement failed.
            return Ok((s, iter + 1, true));
        }
        if !solved {
            return Err(NurbsError::SingularSystem { rcond: 0. });
        }
        if !accepted {
            return Ok((s, iter + 1, false));
        }
    }
    Ok((s, max_iter, false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_1_SQRT_2;

    fn cylinder_start(weights: Option<Vec<f64>>) -> NurbsSurface {
        let mut xyz = vec![
            1., 0., 0., 1., 0., 1., 1., 1., 0., 1., 1., 1., 0., 1., 0., 0., 1., 1.,
        ];
        for (k, p) in xyz.iter_mut().enumerate() {
            *p += 0.08 * (k as f64 + 1.).sin();
        }
        NurbsSurface::new(
            2,
            1,
            3,
            2,
            3,
            xyz,
            vec![0., 0., 0., 1., 1., 1.],
            vec![0., 0., 1., 1.],
            weights,
        )
        .unwrap()
    }

    fn cylinder(u: f64, v: f64) -> [f64; 3] {
        let a = (1. - u).powi(2);
        let b = 2. * FRAC_1_SQRT_2 * u * (1. - u);
        let c = u * u;
        [(a + b) / (a + b + c), (b + c) / (a + b + c), v]
    }

    #[test]
    fn recovers_quarter_cylinder_from_perturbed_polynomial_net() {
        let (mut u, mut v, mut points) = (vec![], vec![], vec![]);
        for i in 0..11 {
            for j in 0..6 {
                let (x, y) = (i as f64 / 10., j as f64 / 5.);
                u.push(x);
                v.push(y);
                points.extend(cylinder(x, y));
            }
        }
        for start in [None, Some(vec![1e100; 6])] {
            let (s, it, converged) = optimize(
                &cylinder_start(start),
                &points,
                &mut u,
                &mut v,
                &vec![1.; points.len() / 3],
                0.,
                30,
                1e-11,
                Phase::Fixed,
                None,
                0.,
            )
            .unwrap();
            assert!(converged && it > 0, "iterations={it}");
            let w = s.weights().unwrap();
            assert!(w.iter().all(|x| x.is_finite() && *x > 0.));
            assert!(w.iter().map(|x| x.ln()).sum::<f64>().abs() < 1e-13);
            let mut max_error = 0.0_f64;
            for i in 0..23 {
                for j in 0..9 {
                    let (x, y) = ((i as f64 + 0.5) / 23., (j as f64 + 0.5) / 9.);
                    let p = s.eval(x, y).unwrap();
                    let q = cylinder(x, y);
                    let err = (p[0] - q[0]).hypot(p[1] - q[1]).hypot(p[2] - q[2]);
                    max_error = max_error.max(err);
                }
            }
            assert!(max_error < 1e-9, "max_error={max_error:e}");
        }
    }

    #[test]
    fn joint_grid_keeps_explicit_edge_coordinates_and_masked_pair() {
        let mut points = Vec::new();
        let mut u = Vec::new();
        let mut v = Vec::new();
        for i in 0..9 {
            for j in 0..5 {
                let x = i as f64 / 8.;
                let y = j as f64 / 4.;
                points.extend(cylinder(x, y));
                u.push(0.1 + 0.8 * x * x);
                v.push(0.2 + 0.6 * y);
            }
        }
        let mut weights = vec![1.; 45];
        weights[12] = 0.;
        let initial = (u.clone(), v.clone());
        let (_, used, _) = optimize(
            &cylinder_start(None),
            &points,
            &mut u,
            &mut v,
            &weights,
            0.,
            5,
            1e-11,
            Phase::Joint,
            Some((9, 5)),
            0.,
        )
        .unwrap();
        assert!(used > 0);
        for i in 0..45 {
            if i / 5 == 0 || i / 5 == 8 || i == 12 {
                assert_eq!(u[i], initial.0[i]);
            }
            if i % 5 == 0 || i % 5 == 4 || i == 12 {
                assert_eq!(v[i], initial.1[i]);
            }
        }
        assert!((u[20] - initial.0[20]).abs() > 1e-6);
    }

    #[test]
    fn fair_fit_reduces_full_cost_even_when_data_are_exact() {
        let start = cylinder_start(Some(vec![1., 1., FRAC_1_SQRT_2, FRAC_1_SQRT_2, 1., 1.]));
        let u = [0., 0., 0.5, 0.5, 1., 1.];
        let v = [0., 1., 0., 1., 0., 1.];
        let points: Vec<_> = u
            .iter()
            .zip(v)
            .flat_map(|(&x, y)| start.eval(x, y).unwrap())
            .collect();
        let cost = |s| {
            assemble(s, &points, &u, &v, &[1.; 6], 0.01, false)
                .unwrap()
                .cost
        };
        let (fit, _, _) = optimize(
            &start,
            &points,
            &mut { u },
            &mut { v },
            &[1.; 6],
            0.01,
            5,
            1e-10,
            Phase::Fixed,
            None,
            0.,
        )
        .unwrap();
        assert!(cost(&fit) < cost(&start));
    }

    #[test]
    fn deficient_sampling_damps_unobserved_controls_and_respects_budget() {
        let start = cylinder_start(None);
        let run = |limit| {
            optimize(
                &start,
                &[1., 0., 0.],
                &mut [0.],
                &mut [0.],
                &[1.],
                0.,
                limit,
                1e-12,
                Phase::Fixed,
                None,
                0.,
            )
            .unwrap()
        };
        let (unchanged, it, ok) = run(0);
        assert_eq!((it, ok), (0, false));
        assert_eq!(unchanged.ctrlpts(), start.ctrlpts());
        let (fit, _, ok) = run(20);
        assert!(ok);
        assert_eq!(&fit.ctrlpts()[3..], &start.ctrlpts()[3..]);
        for (x, y) in fit.eval(0., 0.).unwrap().iter().zip([1., 0., 0.]) {
            assert!((x - y).abs() < 1e-12);
        }
    }
}
