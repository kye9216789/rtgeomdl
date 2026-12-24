//! Joint fitting in a centered, isotropically scaled Euclidean frame.
mod assembly;
mod axis;
mod chart;
mod solver;
mod uv;

use super::{scattered, ScatteredSurfaceFitOptions, ScatteredSurfaceFitResult, SurfaceInitMode};
use crate::param::{dist, parameterize_grid, ParamMethod};
use crate::{NurbsError, NurbsSurface};

#[derive(Debug, Clone, PartialEq)]
pub struct RationalSurfaceFitOptions {
    pub init_mode: SurfaceInitMode,
    pub smoothing_lambda: f64,
    pub reparameterize: bool,
    pub max_iter: usize,
    pub tol: f64,
}

impl Default for RationalSurfaceFitOptions {
    fn default() -> Self {
        Self {
            init_mode: SurfaceInitMode::Auto,
            smoothing_lambda: 0.,
            reparameterize: false,
            max_iter: 60,
            tol: 1e-11,
        }
    }
}

type Params = (Vec<f64>, Vec<f64>);

fn grid_params(
    shape: (usize, usize),
    points: &[f64],
    params: Option<(&[f64], &[f64])>,
    domains: [(f64, f64); 2],
) -> Result<Params, NurbsError> {
    let (rows, cols) = shape;
    let axes;
    let (us, vs) = if let Some((u, v)) = params {
        if u.len() != rows || v.len() != cols {
            return Err(NurbsError::InvalidParameters {
                reason: "grid parameters must match the two grid axes",
            });
        }
        (u, v)
    } else {
        let (mut u, mut v) = parameterize_grid(points, rows, cols, 3, ParamMethod::ChordLength)?;
        for (axis, (lo, hi)) in [&mut u, &mut v].into_iter().zip(domains) {
            for t in axis {
                *t = scattered::interp_domain(lo, hi, *t);
            }
        }
        axes = (u, v);
        (axes.0.as_slice(), axes.1.as_slice())
    };
    Ok((
        us.iter()
            .flat_map(|&t| std::iter::repeat_n(t, cols))
            .collect(),
        vs.repeat(rows),
    ))
}

/// Jointly fit a rational 3D surface. Grid parameters are axis vectors and
/// cloud parameters are paired. Returned pairs always follow the input order.
/// The optional initial surface must have the requested degrees and control net.
/// With reparameterization each grid edge retains its initial normal
/// coordinate. Cloud extrema do not identify true patch boundaries, and
/// fitting can extend the patch beyond the observed points.
/// A stationary solution need not be unique.
#[allow(clippy::too_many_arguments)]
pub fn fit_rational_surface(
    points: &[f64],
    grid_shape: Option<(usize, usize)>,
    degree_u: usize,
    degree_v: usize,
    num_ctrlpts_u: usize,
    num_ctrlpts_v: usize,
    opts: Option<&RationalSurfaceFitOptions>,
    point_weights: Option<&[f64]>,
    init_params: Option<(&[f64], &[f64])>,
    initial_surface: Option<&NurbsSurface>,
    knots_u: Option<&[f64]>,
    knots_v: Option<&[f64]>,
) -> Result<ScatteredSurfaceFitResult, NurbsError> {
    let opt = opts.cloned().unwrap_or_default();
    scattered::validate_scattered_options(&ScatteredSurfaceFitOptions {
        smoothing_lambda: opt.smoothing_lambda,
        tol: opt.tol,
        ..Default::default()
    })?;
    if opt.max_iter == 0 {
        return Err(NurbsError::InvalidRange {
            reason: "max_iter must be positive",
        });
    }
    let (nu, nv) = (num_ctrlpts_u, num_ctrlpts_v);
    let count = nu
        .checked_mul(nv)
        .filter(|&n| n > 0 && n <= 4_000_000)
        .ok_or(NurbsError::InvalidRange {
            reason: "invalid rational surface control net size",
        })?;
    if let Some(s) = initial_surface {
        if s.dim() != 3
            || (
                s.degree_u(),
                s.degree_v(),
                s.num_ctrlpts_u(),
                s.num_ctrlpts_v(),
            ) != (degree_u, degree_v, nu, nv)
            || knots_u.is_some_and(|k| k != s.knots_u())
            || knots_v.is_some_and(|k| k != s.knots_v())
        {
            return Err(NurbsError::InvalidParameters {
                reason: "initial_surface must match the requested 3D spline space",
            });
        }
    }
    let m = points.len() / 3;
    let (ws, lambda) =
        scattered::validate_and_scale_point_weights(point_weights, m, opt.smoothing_lambda)?;
    let norm = scattered::normalize_weighted_points(points, 3, ws.as_deref())?;
    let (ku, kv) = scattered::resolve_surface_fit_knots(
        degree_u,
        degree_v,
        nu,
        nv,
        knots_u.or_else(|| initial_surface.map(NurbsSurface::knots_u)),
        knots_v.or_else(|| initial_surface.map(NurbsSurface::knots_v)),
        init_params,
    )?;
    if let Some((rows, cols)) = grid_shape {
        if rows < 2 || cols < 2 || rows.checked_mul(cols) != Some(points.len() / 3) {
            return Err(NurbsError::InvalidParameters {
                reason:
                    "grid shape must match the 3D points and contain at least two samples per axis",
            });
        }
    }
    let weights = ws.unwrap_or_else(|| vec![1.; m]);
    let cold = opt.reparameterize && init_params.is_none() && initial_surface.is_none();
    let mut resolution_cost = 0.;
    let revolution = if cold
        && opt.init_mode == SurfaceInitMode::Auto
        && degree_u == 2
        && (1..=2).contains(&degree_v)
    {
        let sphere = if grid_shape.is_none() && degree_v == 2 {
            let offset = norm.center.iter().fold(0_f64, |r, &x| r.hypot(x));
            let roundoff = (f64::EPSILON * offset) / norm.scale;
            let map = chart::sphere_cloud_params(&norm.points, roundoff, &weights, &ku, &kv);
            // Below half precision in the translated input, resolving UV
            // motion from residuals at the coordinate spacing is unreliable.
            if map.is_some() && lambda == 0. && roundoff > f64::EPSILON.sqrt() {
                resolution_cost = 0.5 * weights.iter().sum::<f64>() * roundoff.powi(2);
            }
            map
        } else {
            None
        };
        sphere.or_else(|| {
            axis::revolution_axis(&norm.points, &weights).and_then(|axis| {
                chart::revolution_params(
                    &norm.points,
                    &weights,
                    axis,
                    grid_shape,
                    degree_u,
                    degree_v,
                    &ku,
                    &kv,
                )
            })
        })
    } else {
        None
    };
    let grid = grid_shape
        .filter(|_| revolution.is_none())
        .map(|shape| {
            grid_params(
                shape,
                &norm.points,
                init_params,
                [(ku[degree_u], ku[nu]), (kv[degree_v], kv[nv])],
            )
        })
        .transpose()?;
    let uv = revolution
        .as_ref()
        .or(grid.as_ref())
        .map(|(u, v)| (u.as_slice(), v.as_slice()))
        .or(init_params);
    let (mut u, mut v) = scattered::parameterize_scattered_surface(
        &norm.points,
        3,
        degree_u,
        degree_v,
        nu,
        nv,
        &ku,
        &kv,
        opt.init_mode,
        point_weights.map(|_| weights.as_slice()),
        &[],
        0.,
        None,
        uv,
        initial_surface,
        points,
        false,
    )?;
    // Scatter extrema are observed samples, not prescribed patch edges.
    // Leave one nominal sample spacing for correcting the initial map, capped
    // at a quarter of the first/last knot cell to retain boundary support.
    if cold && grid_shape.is_none() && revolution.is_none() {
        let spacing = 1. / (weights.iter().filter(|&&x| x > 0.).count() as f64).sqrt();
        for (axis, knots, p, n) in [(&mut u, &ku, degree_u, nu), (&mut v, &kv, degree_v, nv)] {
            let (lo, hi) = (knots[p], knots[n]);
            let margin =
                spacing.min(0.25 * ((knots[p + 1] - lo).min(hi - knots[n - 1]) / (hi - lo)));
            let mid = scattered::interp_domain(lo, hi, 0.5);
            for t in axis {
                *t += (mid - *t) * (2. * margin);
            }
        }
    }
    // A cold start obtains XYZ from the solver's conditional linear fit.
    let mut xyz = vec![0.; 3 * count];
    if let Some(s) = initial_surface {
        for (i, (&value, out)) in s.ctrlpts().iter().zip(&mut xyz).enumerate() {
            *out = crate::fitting::shifted_scaled(
                value,
                norm.center[i % 3],
                norm.scale,
                1. / norm.scale,
            );
        }
    }
    let surface = NurbsSurface::new(
        degree_u,
        degree_v,
        nu,
        nv,
        3,
        xyz,
        ku,
        kv,
        initial_surface.and_then(|s| s.weights().map(<[f64]>::to_vec)),
    )?;
    let mut optimize = |seed: &NurbsSurface, budget, joint| {
        solver::optimize(
            seed,
            &norm.points,
            &mut u,
            &mut v,
            &weights,
            lambda,
            budget,
            opt.tol,
            if joint {
                solver::Phase::Joint
            } else if opt.reparameterize {
                solver::Phase::WarmStart
            } else {
                solver::Phase::Fixed
            },
            grid_shape,
            if joint { resolution_cost } else { 0. },
        )
    };
    // Keep supplied or inferred UVs while the initially polynomial net acquires
    // rational weights. Otherwise UV motion absorbs the arc error. The
    // exact-profile checks take five steps. Allow eight, reserving at least
    // one joint iteration to assess stationarity in the full space.
    let warm_start = revolution.is_some()
        || (opt.reparameterize && init_params.is_some() && initial_surface.is_none());
    let (surface, used) = if warm_start && opt.max_iter > 1 {
        let (seed, used, _) = optimize(&surface, (opt.max_iter - 1).min(8), false)?;
        (seed, used)
    } else {
        (surface, 0)
    };
    let (surface, joint_steps, converged) =
        optimize(&surface, opt.max_iter - used, opt.reparameterize)?;
    let iterations = used + joint_steps;
    let mut cp = surface.ctrlpts().to_vec();
    norm.unscale_ctrlpts(&mut cp, 3);
    let surface = NurbsSurface::new(
        degree_u,
        degree_v,
        nu,
        nv,
        3,
        cp,
        surface.knots_u().to_vec(),
        surface.knots_v().to_vec(),
        surface.weights().map(<[f64]>::to_vec),
    )?;
    let actual = surface.eval_batch(&u, &v)?;
    let dists: Vec<_> = actual
        .chunks_exact(3)
        .zip(points.chunks_exact(3))
        .map(|(a, b)| dist(a, b))
        .collect();
    let (max_error, rms_error) = scattered::weighted_max_rms(&dists, Some(&weights));
    Ok(ScatteredSurfaceFitResult {
        surface,
        params_u: u,
        params_v: v,
        max_error,
        rms_error,
        iterations,
        converged,
    })
}

#[cfg(test)]
mod verification_198 {
    use super::*;

    #[test]
    fn grid_mask_excludes_objective_but_auto_axes_still_use_the_observation() {
        let x = [0., 0.25, 0.5, 0.75];
        let y = [0., 0.25, 0.5, 0.75, 1.];
        let params = [0., 1. / 3., 2. / 3., 1.];
        let clean: Vec<_> = x
            .iter()
            .flat_map(|&a| y.map(|b| [a, b, 0.]))
            .flatten()
            .collect();
        let mut corrupt = clean.clone();
        let height = 1e6_f64;
        corrupt[5] = height;
        let mut weights = [1.; 20];
        weights[1] = 0.;
        let run = |points: &[f64], uv| {
            fit_rational_surface(
                points,
                Some((4, 5)),
                1,
                1,
                2,
                2,
                None,
                Some(&weights),
                uv,
                None,
                None,
                None,
            )
            .unwrap()
        };
        let baseline = run(&clean, None);
        let auto = run(&corrupt, None);
        // One column and one row have changed. In the affected column,
        // the first chord has length h, and the other two have length .25.
        let h = height.hypot(0.25);
        let expected_u = (4. / 3. + h / (h + 0.5)) / 5.;
        let expected_v = (0.75 + h / (2. * h + 0.5)) / 4.;
        assert!((baseline.params_u[5] - 1. / 3.).abs() < 2e-15);
        assert!((baseline.params_v[6] - 0.25).abs() < 2e-15);
        assert!((auto.params_u[5] - expected_u).abs() < 2e-15);
        assert!((auto.params_v[6] - expected_v).abs() < 2e-15);
        for points in [&clean, &corrupt] {
            let explicit = run(points, Some((&params, &y)));
            assert!(explicit.max_error < 1e-13 && explicit.rms_error < 1e-13);
            assert_eq!(explicit.params_u[5], params[1]);
            assert_eq!(explicit.params_v[1], y[1]);
            let p = explicit.surface.eval(0.37, 0.61).unwrap();
            assert!((p[0] - 0.75 * 0.37).abs() < 1e-13);
            assert!((p[1] - 0.61).abs() < 1e-13);
            assert!(p[2].abs() < 1e-13);
        }
    }

    #[test]
    fn joint_fit_moves_uv_on_single_spans_across_domain_scales() {
        let t = [0., 0.25, 0.5, 0.75, 1.];
        let points: Vec<_> = t
            .iter()
            .flat_map(|&x| t.map(|y| [x, y, 0.25 * x * y]))
            .flatten()
            .collect();
        let widths = [32, 100, 499, 520].map(|e| 2_f64.powi(-e));
        let mut domains = vec![(1., 1.)];
        for width in widths {
            domains.extend([(width, width), (width, 1.), (1., width)]);
        }
        domains.extend([(widths[0], widths[3]), (widths[3], widths[1])]);
        let mut worst = 0.0_f64;
        for (wu, wv) in domains {
            let ku = [0., 0., wu, wu];
            let kv = [0., 0., wv, wv];
            let u = [0., 0.18 * wu, 0.56 * wu, 0.79 * wu, wu];
            let v = [0., 0.29 * wv, 0.44 * wv, 0.69 * wv, wv];
            let seed = NurbsSurface::new(
                1,
                1,
                2,
                2,
                3,
                vec![0., 0., 0., 0., 1., 0., 1., 0., 0., 1., 1., 0.25],
                ku.to_vec(),
                kv.to_vec(),
                None,
            )
            .unwrap();
            let fit = fit_rational_surface(
                &points,
                Some((5, 5)),
                1,
                1,
                2,
                2,
                Some(&RationalSurfaceFitOptions {
                    reparameterize: true,
                    ..Default::default()
                }),
                None,
                Some((&u, &v)),
                Some(&seed),
                None,
                None,
            )
            .unwrap();
            assert!(fit.iterations > 0);
            let surface = &fit.surface;
            let weights = surface.weights().unwrap();
            let evaluate = |u: f64, v: f64| {
                let basis = [(1. - u) * (1. - v), (1. - u) * v, u * (1. - v), u * v];
                let mut out = [0.; 3];
                let mut denominator = 0.;
                for ((b, w), p) in basis
                    .into_iter()
                    .zip(weights)
                    .zip(surface.ctrlpts().chunks_exact(3))
                {
                    let a = b * w;
                    denominator += a;
                    for (x, p) in out.iter_mut().zip(p) {
                        *x += a * p;
                    }
                }
                out.map(|x| x / denominator)
            };
            let mut max = 0.0_f64;
            for (i, point) in points.chunks_exact(3).enumerate() {
                let x = fit.params_u[i] / wu;
                let y = fit.params_v[i] / wv;
                assert!((0. ..=1.).contains(&x) && (0. ..=1.).contains(&y));
                let q = evaluate(x, y);
                let error = (q[0] - point[0])
                    .hypot(q[1] - point[1])
                    .hypot(q[2] - point[2]);
                assert!(error.is_finite());
                max = max.max(error);
            }
            eprintln!(
                "widths=({wu:e},{wv:e}), iterations={}, max={max:e}",
                fit.iterations
            );
            worst = worst.max(max);
            assert!((max - fit.max_error).abs() < 2e-15);
            for (axis_width, initial, result) in
                [(wu, u[2], fit.params_u[12]), (wv, v[2], fit.params_v[12])]
            {
                let motion = ((result - initial) / axis_width).abs();
                assert!(motion > 1e-3, "widths=({wu:e},{wv:e}), motion={motion:e}");
            }
            let p = evaluate(0.37, 0.61);
            // The chart is gauge-dependent, but its entire image obeys z=xy/4.
            assert!((p[2] - 0.25 * p[0] * p[1]).abs() < 1e-9);
        }
        assert!(worst < 1e-9, "max observation residual {worst:e}");
    }
}
