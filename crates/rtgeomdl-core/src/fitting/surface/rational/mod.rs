//! Joint fitting in a centered, isotropically scaled Euclidean frame.
mod assembly;
mod solver;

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
    if rows < 2 || cols < 2 || rows.checked_mul(cols) != Some(points.len() / 3) {
        return Err(NurbsError::InvalidParameters {
            reason: "grid shape must match the 3D points and contain at least two samples per axis",
        });
    }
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

// Never replace a known parameter pair with a more distant projection, even
// when several equally plausible seeds meet on a collapsed edge.
fn refine_uv(
    s: &NurbsSurface,
    points: &[f64],
    weights: &[f64],
    u: &mut [f64],
    v: &mut [f64],
) -> Result<f64, NurbsError> {
    let proj = s.project_points_batch_with_inits(points, u, v, None)?;
    let prev = s.eval_batch(u, v)?;
    let mut gain = 0.0_f64;
    for (i, (old, point)) in prev.chunks_exact(3).zip(points.chunks_exact(3)).enumerate() {
        if weights[i] == 0. {
            continue;
        }
        let d = dist(old, point);
        if proj.distances[i] < d {
            gain = gain.max(d - proj.distances[i]);
            u[i] = proj.params_u[i];
            v[i] = proj.params_v[i];
        }
    }
    Ok(gain)
}

/// Jointly fit a rational 3D surface. Grid parameters are axis vectors and
/// cloud parameters are paired. Returned pairs always follow the input order.
/// The optional initial surface must have the requested degrees and control net.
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
    let grid = grid_shape
        .map(|shape| {
            grid_params(
                shape,
                &norm.points,
                init_params,
                [(ku[degree_u], ku[nu]), (kv[degree_v], kv[nv])],
            )
        })
        .transpose()?;
    let uv = grid
        .as_ref()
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
        ws.as_deref(),
        &[],
        0.,
        None,
        uv,
        initial_surface,
        points,
        false,
    )?;
    let weights = ws.unwrap_or_else(|| vec![1.; m]);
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
    let mut surface = NurbsSurface::new(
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
    let mut iterations = 0;
    let mut converged = false;
    while iterations < opt.max_iter {
        let remaining = opt.max_iter - iterations;
        // Alternate bounded fixed-UV solves with safeguarded projection.
        let budget = if opt.reparameterize {
            remaining.min(6)
        } else {
            remaining
        };
        let (next, used, stationary) = solver::optimize(
            &surface,
            &norm.points,
            &u,
            &v,
            &weights,
            lambda,
            budget,
            opt.tol,
        )?;
        surface = next;
        iterations += used;
        if !opt.reparameterize {
            converged = stationary;
            break;
        }
        let gain = refine_uv(&surface, &norm.points, &weights, &mut u, &mut v)?;
        if stationary && gain <= opt.tol {
            converged = true;
            break;
        }
        if used == 0 {
            iterations += 1;
        }
    }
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
