#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::{
    BatchSurfaceProjection, NurbsSurface, SurfaceCurvature, SurfaceDersScratch,
    SurfaceProjectionOptions, SurfaceProjectionResult, SurfaceTangentInversion,
};
use crate::basis::Side;
use crate::error::NurbsError;
#[cfg(feature = "parallel")]
use crate::parallel::plan_parallel_chunk;
use crate::parallel::try_for_each_chunk_2;
use crate::param::{dist_sq, dot, norm};
use crate::roots::{safeguarded_newton_1d, solve_2x2_closed_form};

#[inline]
fn cross3(a: &[f64], b: &[f64]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn pole_limit_normal(primary: &[f64], secondary: &[f64], flip: bool) -> Option<[f64; 3]> {
    let cross = if flip {
        cross3(secondary, primary)
    } else {
        cross3(primary, secondary)
    };
    let len = norm(&cross);
    let scale = norm(primary) * norm(secondary);
    (len.is_finite() && len > 1e-12 * scale && len > 0.0)
        .then(|| [cross[0] / len, cross[1] / len, cross[2] / len])
}

fn validate_projection_options(opts: &SurfaceProjectionOptions) -> Result<(), NurbsError> {
    if let Some((u0, v0)) = opts.init_uv {
        for (index, value) in [(0, u0), (1, v0)] {
            if !value.is_finite() {
                return Err(NurbsError::NonFiniteValue { context: "init_uv", index, value });
            }
        }
    }
    let checks = [
        (!opts.point_tol.is_finite() || opts.point_tol < 0.0, "point_tol must be finite and non-negative"),
        (!opts.cosine_tol.is_finite() || opts.cosine_tol < 0.0, "cosine_tol must be finite and non-negative"),
        (opts.max_iter == 0, "max_iter must be at least 1"),
        (opts.top_k == 0, "top_k must be at least 1"),
    ];
    for (bad, reason) in checks {
        if bad {
            return Err(NurbsError::InvalidRange { reason });
        }
    }
    Ok(())
}

fn validate_target_point(point: &[f64], dim: usize) -> Result<(), NurbsError> {
    if point.len() != dim {
        return Err(NurbsError::OutputBufferMismatch { expected: dim, actual: point.len() });
    }
    for (index, &value) in point.iter().enumerate() {
        if !value.is_finite() {
            return Err(NurbsError::NonFiniteValue { context: "target_point", index, value });
        }
    }
    Ok(())
}

fn build_span_samples(knots: &[f64], degree: usize, num_ctrlpts: usize, per_span: usize) -> Vec<f64> {
    let sp = if per_span == 0 { (degree + 2).max(4) } else { per_span.max(1) };
    let mut samples = Vec::new();
    let mut last_b = None;
    for pair in knots[degree..=num_ctrlpts].windows(2) {
        if pair[1] > pair[0] {
            let step = (pair[1] - pair[0]) / sp as f64;
            samples.extend((0..sp).map(|k| pair[0] + k as f64 * step));
            last_b = Some(pair[1]);
        }
    }
    if let Some(b) = last_b {
        samples.push(b);
    }
    samples
}

struct SurfaceProjectionCache<'a> {
    surface: &'a NurbsSurface,
    options: SurfaceProjectionOptions,
    u_min: f64,
    u_max: f64,
    v_min: f64,
    v_max: f64,
    sample_us: Vec<f64>,
    sample_vs: Vec<f64>,
    sample_points: Vec<f64>,
}

impl<'a> SurfaceProjectionCache<'a> {
    fn new(surface: &'a NurbsSurface, options: SurfaceProjectionOptions) -> Result<Self, NurbsError> {
        validate_projection_options(&options)?;
        let (u_min, u_max) = surface.domain_u();
        let (v_min, v_max) = surface.domain_v();
        let sample_us = build_span_samples(
            surface.knots_u(), surface.degree_u(), surface.num_ctrlpts_u(), options.samples_per_span_u,
        );
        let sample_vs = build_span_samples(
            surface.knots_v(), surface.degree_v(), surface.num_ctrlpts_v(), options.samples_per_span_v,
        );
        let sample_points = surface.eval_grid(&sample_us, &sample_vs)?;
        Ok(Self {
            surface, options, u_min, u_max, v_min, v_max, sample_us, sample_vs, sample_points,
        })
    }
}

#[derive(Clone, Copy)]
struct LocalSurfaceResult {
    u: f64,
    v: f64,
    dist_sq: f64,
    iterations: usize,
    converged: bool,
}

#[derive(Clone, Copy)]
struct SurfaceEval2 {
    dist_sq: f64,
    dist: f64,
    f0: f64,
    f1: f64,
    su_norm: f64,
    sv_norm: f64,
    g00: f64,
    g01: f64,
    g11: f64,
    j00: f64,
    j01: f64,
    j11: f64,
}

#[derive(Clone, Copy)]
enum BoundaryEdge {
    FixedU(f64),
    FixedV(f64),
}

struct ProjectionScratch {
    ders_scratch: SurfaceDersScratch,
    point_buf: Vec<f64>,
    grid_dists: Vec<f64>,
    candidates: Vec<(f64, usize)>,
    global_top: Vec<(f64, usize)>,
}

impl ProjectionScratch {
    fn new(cache: &SurfaceProjectionCache<'_>) -> Result<Self, NurbsError> {
        Ok(Self {
            ders_scratch: cache.surface.new_ders_scratch(2)?,
            point_buf: vec![0.0_f64; cache.surface.dim()],
            grid_dists: vec![0.0_f64; cache.sample_us.len() * cache.sample_vs.len()],
            candidates: Vec::with_capacity(cache.options.top_k),
            global_top: Vec::with_capacity(cache.options.top_k),
        })
    }
}

fn eval_surface_newton(
    surface: &NurbsSurface,
    u: f64,
    v: f64,
    target: &[f64],
    scratch: &mut SurfaceDersScratch,
) -> Result<SurfaceEval2, NurbsError> {
    let dim = surface.dim();
    let d = surface.eval_ders_into_scratch(u, v, 2, Side::Right, Side::Right, scratch)?;
    let (s, sv, svv) = (&d[0..dim], &d[dim..2 * dim], &d[2 * dim..3 * dim]);
    let (su, suv, suu) = (&d[3 * dim..4 * dim], &d[4 * dim..5 * dim], &d[6 * dim..7 * dim]);

    let (mut d_sq, mut f0, mut f1) = (0.0, 0.0, 0.0);
    let (mut r_suu, mut r_suv, mut r_svv) = (0.0, 0.0, 0.0);
    let (mut g00, mut g01, mut g11) = (0.0, 0.0, 0.0);
    for i in 0..dim {
        let (r, ud, vd) = (s[i] - target[i], su[i], sv[i]);
        d_sq += r * r;
        f0 += r * ud;
        f1 += r * vd;
        r_suu += r * suu[i];
        r_suv += r * suv[i];
        r_svv += r * svv[i];
        g00 += ud * ud;
        g01 += ud * vd;
        g11 += vd * vd;
    }

    Ok(SurfaceEval2 {
        dist_sq: d_sq, dist: d_sq.sqrt(), f0, f1,
        su_norm: g00.sqrt(), sv_norm: g11.sqrt(),
        g00, g01, g11, j00: g00 + r_suu, j01: g01 + r_suv, j11: g11 + r_svv,
    })
}

#[inline]
fn is_kkt_stationary(ev: &SurfaceEval2, u: f64, v: f64, cache: &SurfaceProjectionCache<'_>) -> bool {
    if ev.dist <= cache.options.point_tol {
        return true;
    }
    let u_orth = ev.su_norm <= 1e-12 * ev.sv_norm
        || ev.f0.abs() <= cache.options.cosine_tol * ev.dist * ev.su_norm;
    let v_orth = ev.sv_norm <= 1e-12 * ev.su_norm
        || ev.f1.abs() <= cache.options.cosine_tol * ev.dist * ev.sv_norm;
    let u_ok = u_orth || (u <= cache.u_min && ev.f0 >= 0.0) || (u >= cache.u_max && ev.f0 <= 0.0);
    let v_ok = v_orth || (v <= cache.v_min && ev.f1 >= 0.0) || (v >= cache.v_max && ev.f1 <= 0.0);
    u_ok && v_ok
}

fn eval_boundary_1d(
    surface: &NurbsSurface,
    edge: BoundaryEdge,
    t: f64,
    target: &[f64],
    scratch: &mut SurfaceDersScratch,
) -> Result<(f64, f64, f64, f64), NurbsError> {
    let (u, v) = match edge {
        BoundaryEdge::FixedU(u_fix) => (u_fix, t),
        BoundaryEdge::FixedV(v_fix) => (t, v_fix),
    };
    let ev = eval_surface_newton(surface, u, v, target, scratch)?;
    Ok(match edge {
        BoundaryEdge::FixedU(_) => (ev.dist_sq, ev.f1, ev.j11, ev.sv_norm),
        BoundaryEdge::FixedV(_) => (ev.dist_sq, ev.f0, ev.j00, ev.su_norm),
    })
}

fn refine_boundary_1d(
    cache: &SurfaceProjectionCache<'_>,
    edge: BoundaryEdge,
    t_init: f64,
    target: &[f64],
    scratch: &mut SurfaceDersScratch,
) -> Result<(f64, f64, usize), NurbsError> {
    let (t_min, t_max) = match edge {
        BoundaryEdge::FixedU(_) => (cache.v_min, cache.v_max),
        BoundaryEdge::FixedV(_) => (cache.u_min, cache.u_max),
    };
    let width = (t_max - t_min).max(1e-15);
    let mut t = t_init.clamp(t_min, t_max);
    let (mut d_sq, mut f, mut df, mut tan_norm) =
        eval_boundary_1d(cache.surface, edge, t, target, scratch)?;

    for iter in 0..cache.options.max_iter {
        let dist = d_sq.sqrt();
        if dist <= cache.options.point_tol
            || tan_norm == 0.0
            || f.abs() <= cache.options.cosine_tol * dist * tan_norm
            || (t <= t_min && f >= 0.0)
            || (t >= t_max && f <= 0.0)
        {
            return Ok((t, d_sq, iter));
        }
        let tan_sq = tan_norm * tan_norm;
        let step = if df > 1e-14 * tan_sq { -f / df } else { -f / tan_sq };
        if !step.is_finite() {
            return Ok((t, d_sq, iter));
        }
        let step = step.clamp(-0.5 * width, 0.5 * width);
        let (mut alpha, mut accepted) = (1.0_f64, false);
        let flat_tol = 32.0 * f64::EPSILON * (d_sq + dist * tan_norm * width);
        for _ in 0..24 {
            let cand = (t + alpha * step).clamp(t_min, t_max);
            let (c_dsq, c_f, c_df, c_tn) = eval_boundary_1d(cache.surface, edge, cand, target, scratch)?;
            let (lo, hi, f_lo, f_hi) = if cand < t { (cand, t, c_f, f) } else { (t, cand, f, c_f) };
            if hi > lo && f_lo < 0.0 && f_hi > 0.0 {
                let root = safeguarded_newton_1d(
                    |x| {
                        let (_, fx, dfx, _) = eval_boundary_1d(cache.surface, edge, x, target, scratch)?;
                        Ok((fx, dfx))
                    },
                    lo, hi, cand, 1e-13 * width, 0.0, cache.options.max_iter,
                )?;
                let xr = root.x.clamp(t_min, t_max);
                let (xr_dsq, _, _, _) = eval_boundary_1d(cache.surface, edge, xr, target, scratch)?;
                if xr_dsq <= d_sq {
                    return Ok((xr, xr_dsq, iter + 1 + root.iterations));
                }
            }
            if c_dsq < d_sq || (c_dsq <= d_sq + flat_tol && c_f.abs() < f.abs()) {
                let dt = (cand - t).abs();
                (t, d_sq, f, df, tan_norm, accepted) = (cand, c_dsq, c_f, c_df, c_tn, true);
                if dt * tan_norm <= cache.options.point_tol && dt <= 1e-12 * width {
                    return Ok((t, d_sq, iter + 1));
                }
                break;
            }
            if (cand - t).abs() <= 1e-14 * width {
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            return Ok((t, d_sq, iter + 1));
        }
    }
    Ok((t, d_sq, cache.options.max_iter))
}

fn compute_newton_direction(ev: &SurfaceEval2) -> (f64, f64) {
    let j_det = ev.j00 * ev.j11 - ev.j01 * ev.j01;
    let j_scale = ev.j00 * ev.j00 + ev.j11 * ev.j11;
    let lam = 1e-6 * (ev.g00 + ev.g11);
    let tries = [
        (ev.j00 > 0.0 && j_det > 1e-14 * j_scale)
            .then(|| solve_2x2_closed_form(ev.j00, ev.j01, ev.j01, ev.j11, -ev.f0, -ev.f1, 1e-14))
            .flatten(),
        solve_2x2_closed_form(ev.g00, ev.g01, ev.g01, ev.g11, -ev.f0, -ev.f1, 1e-12),
        solve_2x2_closed_form(ev.g00 + lam, ev.g01, ev.g01, ev.g11 + lam, -ev.f0, -ev.f1, 1e-14),
    ];
    for dir in tries.into_iter().flatten() {
        if ev.f0 * dir.0 + ev.f1 * dir.1 < 0.0 {
            return dir;
        }
    }
    (
        if ev.g00 > 0.0 { -ev.f0 / ev.g00 } else { 0.0 },
        if ev.g11 > 0.0 { -ev.f1 / ev.g11 } else { 0.0 },
    )
}

fn snap_to_boundary(
    cache: &SurfaceProjectionCache<'_>,
    edge: BoundaryEdge,
    u: &mut f64,
    v: &mut f64,
    target: &[f64],
    scratch: &mut SurfaceDersScratch,
) -> Result<(f64, usize), NurbsError> {
    match edge {
        BoundaryEdge::FixedU(u_fix) => {
            let (v_new, d_sq, iters) = refine_boundary_1d(cache, edge, *v, target, scratch)?;
            (*u, *v) = (u_fix, v_new);
            Ok((d_sq, iters))
        }
        BoundaryEdge::FixedV(v_fix) => {
            let (u_new, d_sq, iters) = refine_boundary_1d(cache, edge, *u, target, scratch)?;
            (*u, *v) = (u_new, v_fix);
            Ok((d_sq, iters))
        }
    }
}

fn refine_2d_newton(
    cache: &SurfaceProjectionCache<'_>,
    u_init: f64,
    v_init: f64,
    target: &[f64],
    ws: &mut ProjectionScratch,
) -> Result<LocalSurfaceResult, NurbsError> {
    let (du_dom, dv_dom) = ((cache.u_max - cache.u_min).max(1e-15), (cache.v_max - cache.v_min).max(1e-15));
    let dom_diag = du_dom.hypot(dv_dom);
    let (mut u, mut v) = (u_init.clamp(cache.u_min, cache.u_max), v_init.clamp(cache.v_min, cache.v_max));
    let mut ev = eval_surface_newton(cache.surface, u, v, target, &mut ws.ders_scratch)?;
    let mut total_iters = 0usize;
    let done = |u, v, dist_sq, iterations, converged| LocalSurfaceResult {
        u, v, dist_sq, iterations, converged,
    };

    for iter in 0..cache.options.max_iter {
        total_iters = iter;
        if is_kkt_stationary(&ev, u, v, cache) {
            return Ok(done(u, v, ev.dist_sq, total_iters, true));
        }

        let u_out = (u <= cache.u_min && ev.f0 > 0.0) || (u >= cache.u_max && ev.f0 < 0.0);
        let v_out = (v <= cache.v_min && ev.f1 > 0.0) || (v >= cache.v_max && ev.f1 < 0.0);
        if u_out ^ v_out {
            let edge = if u_out {
                BoundaryEdge::FixedU(if u <= cache.u_min { cache.u_min } else { cache.u_max })
            } else {
                BoundaryEdge::FixedV(if v <= cache.v_min { cache.v_min } else { cache.v_max })
            };
            let (_, b_iters) = snap_to_boundary(cache, edge, &mut u, &mut v, target, &mut ws.ders_scratch)?;
            total_iters += b_iters.max(1);
            ev = eval_surface_newton(cache.surface, u, v, target, &mut ws.ders_scratch)?;
            if is_kkt_stationary(&ev, u, v, cache) {
                return Ok(done(u, v, ev.dist_sq, total_iters, true));
            }
        }

        let (mut du, mut dv) = compute_newton_direction(&ev);
        if !du.is_finite() || !dv.is_finite() {
            return Ok(done(u, v, ev.dist_sq, total_iters, false));
        }
        let cap = (du.abs() / (0.5 * du_dom)).max(dv.abs() / (0.5 * dv_dom)).max(1.0);
        (du, dv) = (du / cap, dv / cap);

        let (mut alpha, mut accepted, mut hit_u, mut hit_v) = (1.0_f64, false, false, false);
        let (mut next_u, mut next_v) = (u, v);
        let geom_scale = ev.su_norm * du_dom + ev.sv_norm * dv_dom;
        let flat_tol = 32.0 * f64::EPSILON * (ev.dist_sq + ev.dist * geom_scale);
        let cur_grad = ev.f0.hypot(ev.f1);
        for _ in 0..24 {
            let (raw_u, raw_v) = (u + alpha * du, v + alpha * dv);
            let (cand_u, cand_v) = (raw_u.clamp(cache.u_min, cache.u_max), raw_v.clamp(cache.v_min, cache.v_max));
            cache.surface.eval_into(cand_u, cand_v, &mut ws.point_buf)?;
            let cand_dsq = dist_sq(&ws.point_buf, target);
            let mut improved = cand_dsq < ev.dist_sq;
            if !improved && cand_dsq <= ev.dist_sq + flat_tol {
                let c_ev = eval_surface_newton(cache.surface, cand_u, cand_v, target, &mut ws.ders_scratch)?;
                improved = is_kkt_stationary(&c_ev, cand_u, cand_v, cache) || c_ev.f0.hypot(c_ev.f1) < cur_grad;
            }
            if improved {
                (next_u, next_v, accepted) = (cand_u, cand_v, true);
                (hit_u, hit_v) = (raw_u <= cache.u_min || raw_u >= cache.u_max, raw_v <= cache.v_min || raw_v >= cache.v_max);
                break;
            }
            if (cand_u - u).hypot(cand_v - v) <= 1e-15 * dom_diag {
                break;
            }
            alpha *= 0.5;
        }

        if !accepted {
            let mut rescued = false;
            for edge in [
                (u <= cache.u_min || u >= cache.u_max).then_some(BoundaryEdge::FixedU(u)),
                (v <= cache.v_min || v >= cache.v_max).then_some(BoundaryEdge::FixedV(v)),
            ]
            .into_iter()
            .flatten()
            {
                let (mut bu, mut bv) = (u, v);
                let (b_dsq, b_iters) = snap_to_boundary(cache, edge, &mut bu, &mut bv, target, &mut ws.ders_scratch)?;
                if b_dsq < ev.dist_sq {
                    (u, v, total_iters, rescued) = (bu, bv, total_iters + b_iters, true);
                    ev = eval_surface_newton(cache.surface, u, v, target, &mut ws.ders_scratch)?;
                    break;
                }
            }
            if rescued {
                continue;
            }
            let machine_dist = 64.0 * f64::EPSILON * (geom_scale + norm(target));
            let converged = is_kkt_stationary(&ev, u, v, cache) || ev.dist <= machine_dist;
            return Ok(done(u, v, ev.dist_sq, total_iters + 1, converged));
        }

        let (step_u, step_v) = ((next_u - u).abs(), (next_v - v).abs());
        let step_spatial = step_u * ev.su_norm + step_v * ev.sv_norm;
        (u, v) = (next_u, next_v);
        if let Some(edge) = hit_u
            .then_some(BoundaryEdge::FixedU(u))
            .or_else(|| hit_v.then_some(BoundaryEdge::FixedV(v)))
        {
            total_iters += snap_to_boundary(cache, edge, &mut u, &mut v, target, &mut ws.ders_scratch)?.1;
        }
        ev = eval_surface_newton(cache.surface, u, v, target, &mut ws.ders_scratch)?;
        let machine_dist = 64.0 * f64::EPSILON * (geom_scale + norm(target));
        let param_step = step_u.hypot(step_v);
        if is_kkt_stationary(&ev, u, v, cache)
            || (step_spatial <= cache.options.point_tol && param_step <= 1e-12 * dom_diag)
            || (param_step <= 8.0 * f64::EPSILON * dom_diag && ev.dist <= machine_dist)
        {
            return Ok(done(u, v, ev.dist_sq, total_iters + 1, true));
        }
    }
    Ok(done(u, v, ev.dist_sq, total_iters + 1, is_kkt_stationary(&ev, u, v, cache)))
}

#[inline]
fn pair_lt(a: (f64, usize), b: (f64, usize)) -> bool {
    matches!(
        a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)),
        std::cmp::Ordering::Less
    )
}

#[inline]
fn insert_top_k(list: &mut Vec<(f64, usize)>, top_k: usize, item: (f64, usize)) {
    if list.len() == top_k && !pair_lt(item, list[top_k - 1]) {
        return;
    }
    let mut pos = list.len();
    if pos < top_k {
        list.push(item);
    } else {
        pos = top_k - 1;
        list[pos] = item;
    }
    while pos > 0 && pair_lt(list[pos], list[pos - 1]) {
        list.swap(pos, pos - 1);
        pos -= 1;
    }
}

fn select_grid_candidates(
    cache: &SurfaceProjectionCache<'_>,
    target: &[f64],
    ws: &mut ProjectionScratch,
) {
    let (nu_s, nv_s) = (cache.sample_us.len(), cache.sample_vs.len());
    let dim = cache.surface.dim();
    if dim == 3 {
        let (tx, ty, tz) = (target[0], target[1], target[2]);
        for (dst, pt) in ws.grid_dists.iter_mut().zip(cache.sample_points.chunks_exact(3)) {
            let (dx, dy, dz) = (pt[0] - tx, pt[1] - ty, pt[2] - tz);
            *dst = dx * dx + dy * dy + dz * dz;
        }
    } else {
        for (dst, pt) in ws.grid_dists.iter_mut().zip(cache.sample_points.chunks_exact(dim)) {
            *dst = dist_sq(pt, target);
        }
    }

    let top_k = cache.options.top_k;
    ws.candidates.clear();
    ws.global_top.clear();
    let dists = &ws.grid_dists;

    for iu in 0..nu_s {
        let row_off = iu * nv_s;
        let has_prev_u = iu > 0;
        let has_next_u = iu + 1 < nu_s;
        for jv in 0..nv_s {
            let idx = row_off + jv;
            let d = dists[idx];
            insert_top_k(&mut ws.global_top, top_k, (d, idx));

            if jv > 0 && dists[idx - 1] < d {
                continue;
            }
            if jv + 1 < nv_s && dists[idx + 1] < d {
                continue;
            }
            let j_lo = jv.saturating_sub(1);
            let j_hi = (jv + 1).min(nv_s - 1);
            let mut is_min = true;
            if has_prev_u {
                let prev_row = row_off - nv_s;
                for nj in j_lo..=j_hi {
                    if dists[prev_row + nj] < d {
                        is_min = false;
                        break;
                    }
                }
            }
            if is_min && has_next_u {
                let next_row = row_off + nv_s;
                for nj in j_lo..=j_hi {
                    if dists[next_row + nj] < d {
                        is_min = false;
                        break;
                    }
                }
            }
            if is_min {
                insert_top_k(&mut ws.candidates, top_k, (d, idx));
            }
        }
    }

    if ws.candidates.len() < top_k {
        for &pair in &ws.global_top {
            if ws.candidates.len() >= top_k {
                break;
            }
            if !ws.candidates.iter().any(|&(_, existing)| existing == pair.1) {
                ws.candidates.push(pair);
            }
        }
    }
}

fn project_single_with_cache(
    cache: &SurfaceProjectionCache<'_>,
    target: &[f64],
    ws: &mut ProjectionScratch,
) -> Result<LocalSurfaceResult, NurbsError> {
    select_grid_candidates(cache, target, ws);
    let nv_s = cache.sample_vs.len();
    let mut best: Option<LocalSurfaceResult> = None;
    let mut consider = |cand: LocalSurfaceResult| {
        best = Some(match best {
            None => cand,
            Some(prev) => {
                let tie_tol = 16.0 * f64::EPSILON * prev.dist_sq;
                if cand.dist_sq + tie_tol < prev.dist_sq
                    || ((cand.dist_sq - prev.dist_sq).abs() <= tie_tol && cand.converged && !prev.converged)
                {
                    cand
                } else {
                    prev
                }
            }
        });
    };
    if let Some((u0, v0)) = cache.options.init_uv {
        consider(refine_2d_newton(cache, u0, v0, target, ws)?);
    }
    for c_idx in 0..ws.candidates.len() {
        let flat_idx = ws.candidates[c_idx].1;
        consider(refine_2d_newton(
            cache,
            cache.sample_us[flat_idx / nv_s],
            cache.sample_vs[flat_idx % nv_s],
            target,
            ws,
        )?);
    }
    Ok(best.expect("at least one candidate is always present"))
}

impl NurbsSurface {
    fn normal_with_scratch(
        &self,
        u: f64,
        v: f64,
        side_u: Side,
        side_v: Side,
        scratch: &mut SurfaceDersScratch,
    ) -> Result<[f64; 3], NurbsError> {
        if self.dim != 3 {
            return Err(NurbsError::InvalidDimension { dim: self.dim });
        }
        let d1 = self.eval_ders_into_scratch(u, v, 1, side_u, side_v, scratch)?;
        let (sv, su) = ([d1[3], d1[4], d1[5]], [d1[6], d1[7], d1[8]]);
        let n = cross3(&su, &sv);
        let (n_norm, su_norm, sv_norm) = (norm(&n), norm(&su), norm(&sv));
        let su_collapsed = su_norm <= 1e-12 * sv_norm;
        let sv_collapsed = sv_norm <= 1e-12 * su_norm;
        if !su_collapsed && !sv_collapsed && n_norm.is_finite() && n_norm > 1e-12 * su_norm * sv_norm {
            return Ok([n[0] / n_norm, n[1] / n_norm, n[2] / n_norm]);
        }

        let d2 = self.eval_ders_into_scratch(u, v, 2, side_u, side_v, scratch)?;
        let (sv2, svv, su2, suv, suu) = (&d2[3..6], &d2[6..9], &d2[9..12], &d2[12..15], &d2[18..21]);
        let (u_min, u_max) = self.domain_u();
        let (v_min, v_max) = self.domain_v();
        let (near_u_min, near_v_min) = ((u - u_min) <= (u_max - u), (v - v_min) <= (v_max - v));

        if su_collapsed && sv_norm > 0.0 {
            if let Some(unit) = pole_limit_normal(suv, sv2, !near_v_min)
                .or_else(|| pole_limit_normal(suu, sv2, !near_u_min))
            {
                return Ok(unit);
            }
        }
        if sv_collapsed && su_norm > 0.0 {
            if let Some(unit) = pole_limit_normal(su2, suv, !near_u_min)
                .or_else(|| pole_limit_normal(su2, svv, !near_v_min))
            {
                return Ok(unit);
            }
        }
        Err(NurbsError::ZeroTangent { u })
    }

    pub fn normal(&self, u: f64, v: f64) -> Result<[f64; 3], NurbsError> {
        self.normal_side(u, v, Side::Right, Side::Right)
    }

    pub fn normal_side(&self, u: f64, v: f64, side_u: Side, side_v: Side) -> Result<[f64; 3], NurbsError> {
        if self.dim != 3 {
            return Err(NurbsError::InvalidDimension { dim: self.dim });
        }
        let mut scratch = self.new_ders_scratch(2)?;
        self.normal_with_scratch(u, v, side_u, side_v, &mut scratch)
    }

    pub fn normal_batch(&self, us: &[f64], vs: &[f64]) -> Result<Vec<f64>, NurbsError> {
        if self.dim != 3 {
            return Err(NurbsError::InvalidDimension { dim: self.dim });
        }
        if us.len() != vs.len() {
            return Err(NurbsError::InvalidParameters {
                reason: "u and v parameter slices must have equal length",
            });
        }
        let total = us.len().checked_mul(3).ok_or(NurbsError::InvalidRange {
            reason: "normal batch output size overflows usize",
        })?;
        let mut out = vec![0.0_f64; total];
        if us.is_empty() {
            return Ok(out);
        }
        try_for_each_chunk_2(
            us,
            vs,
            &mut out,
            3,
            self.eval_ders_work_per_item(1),
            |uc, vc, oc| self.normal_chunk(uc, vc, oc),
        )?;
        Ok(out)
    }

    fn normal_chunk(&self, us: &[f64], vs: &[f64], out: &mut [f64]) -> Result<(), NurbsError> {
        let mut scratch = self.new_ders_scratch(2)?;
        for ((&u, &v), slot) in us.iter().zip(vs.iter()).zip(out.chunks_exact_mut(3)) {
            slot.copy_from_slice(&self.normal_with_scratch(u, v, Side::Right, Side::Right, &mut scratch)?);
        }
        Ok(())
    }

    pub fn curvature(&self, u: f64, v: f64) -> Result<SurfaceCurvature, NurbsError> {
        if self.dim != 3 {
            return Err(NurbsError::InvalidDimension { dim: self.dim });
        }
        let d = self.eval_ders(u, v, 2)?;
        let (sv, svv, su, suv, suu) = (&d[3..6], &d[6..9], &d[9..12], &d[12..15], &d[18..21]);
        let (e, f, g) = (dot(su, su), dot(su, sv), dot(sv, sv));
        let denom = e * g - f * f;
        if !denom.is_finite()
            || e <= 1e-24 * g
            || g <= 1e-24 * e
            || denom <= 1e-24 * (e * g)
        {
            return Ok(SurfaceCurvature {
                gaussian: 0.0, mean: 0.0, principal_min: 0.0, principal_max: 0.0,
                normal: self.normal(u, v).unwrap_or([0.0, 0.0, 0.0]), degenerate: true,
            });
        }
        let n_raw = cross3(su, sv);
        let n_len = norm(&n_raw);
        let n = [n_raw[0] / n_len, n_raw[1] / n_len, n_raw[2] / n_len];
        let (l, m, nn) = (dot(suu, &n), dot(suv, &n), dot(svv, &n));
        let gaussian = (l * nn - m * m) / denom;
        let mean = (e * nn - 2.0 * f * m + g * l) / (2.0 * denom);
        let disc = (mean * mean - gaussian).max(0.0).sqrt();
        Ok(SurfaceCurvature {
            gaussian, mean, principal_min: mean - disc, principal_max: mean + disc,
            normal: n, degenerate: false,
        })
    }

    pub fn invert_tangent(
        &self,
        u: f64,
        v: f64,
        tangent: &[f64],
    ) -> Result<SurfaceTangentInversion, NurbsError> {
        let dim = self.dim;
        if tangent.len() != dim {
            return Err(NurbsError::OutputBufferMismatch { expected: dim, actual: tangent.len() });
        }
        for (index, &value) in tangent.iter().enumerate() {
            if !value.is_finite() {
                return Err(NurbsError::NonFiniteValue { context: "tangent", index, value });
            }
        }
        let ders = self.eval_ders(u, v, 1)?;
        let (sv, su) = (&ders[dim..2 * dim], &ders[2 * dim..3 * dim]);
        let (norm_u, norm_v) = (norm(su), norm(sv));
        let swapped = norm_v > norm_u;
        let (a1, a2, r11) = if swapped { (sv, su, norm_v) } else { (su, sv, norm_u) };
        if !r11.is_finite() || r11 <= 1e-14 {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
        }
        let inv_r11 = 1.0 / r11;
        let q1: Vec<f64> = a1.iter().map(|&x| x * inv_r11).collect();
        let mut r12 = dot(&q1, a2);
        let mut v2: Vec<f64> = a2.iter().zip(q1.iter()).map(|(&x, &q)| x - r12 * q).collect();
        let corr = dot(&q1, &v2);
        r12 += corr;
        for (val, &q) in v2.iter_mut().zip(q1.iter()) {
            *val -= corr * q;
        }
        let r22 = norm(&v2);
        let rcond = r22 / r11.max(1e-30);
        if !r22.is_finite() || r22 <= 1e-12 * r11 {
            return Err(NurbsError::SingularSystem { rcond });
        }
        let inv_r22 = 1.0 / r22;
        for val in &mut v2 {
            *val *= inv_r22;
        }
        let x2 = dot(&v2, tangent) * inv_r22;
        let x1 = (dot(&q1, tangent) - r12 * x2) * inv_r11;
        let (du, dv) = if swapped { (x2, x1) } else { (x1, x2) };
        let res_sq: f64 = (0..dim).map(|d| (tangent[d] - (du * su[d] + dv * sv[d])).powi(2)).sum();
        Ok(SurfaceTangentInversion { du, dv, normal_residual: res_sq.sqrt() })
    }

    pub fn project_point(
        &self,
        target: &[f64],
        options: Option<SurfaceProjectionOptions>,
    ) -> Result<SurfaceProjectionResult, NurbsError> {
        validate_target_point(target, self.dim)?;
        let cache = SurfaceProjectionCache::new(self, options.unwrap_or_default())?;
        let mut ws = ProjectionScratch::new(&cache)?;
        let res = project_single_with_cache(&cache, target, &mut ws)?;
        let point = self.eval(res.u, res.v)?;
        Ok(SurfaceProjectionResult {
            u: res.u, v: res.v, distance: dist_sq(&point, target).sqrt(),
            point, iterations: res.iterations, converged: res.converged,
        })
    }

    pub fn project_points_batch(
        &self,
        targets: &[f64],
        options: Option<SurfaceProjectionOptions>,
    ) -> Result<BatchSurfaceProjection, NurbsError> {
        let dim = self.dim;
        if targets.len() % dim != 0 {
            return Err(NurbsError::ControlPointsShapeMismatch { dim, actual: targets.len() });
        }
        let n_targets = targets.len() / dim;
        let opts = options.unwrap_or_default();
        validate_projection_options(&opts)?;
        if n_targets == 0 {
            return Ok(BatchSurfaceProjection {
                params_u: Vec::new(), params_v: Vec::new(), points: Vec::new(),
                distances: Vec::new(), iterations: Vec::new(), converged: Vec::new(), dim,
            });
        }
        let cache = SurfaceProjectionCache::new(self, opts)?;
        let (mut params_u, mut params_v) = (vec![0.0_f64; n_targets], vec![0.0_f64; n_targets]);
        let (mut points, mut distances) = (vec![0.0_f64; targets.len()], vec![0.0_f64; n_targets]);
        let (mut iterations, mut converged) = (vec![0usize; n_targets], vec![false; n_targets]);
        let work_per_item = (cache.sample_us.len() * cache.sample_vs.len() * dim * 2)
            .saturating_add(opts.top_k.saturating_mul(8).saturating_mul(self.eval_ders_work_per_item(2)));

        #[cfg(feature = "parallel")]
        let parallel_chunk = plan_parallel_chunk(n_targets, work_per_item);
        #[cfg(not(feature = "parallel"))]
        let _ = work_per_item;

        #[cfg(feature = "parallel")]
        if let Some(chunk_size) = parallel_chunk {
            params_u
                .par_chunks_mut(chunk_size)
                .zip(params_v.par_chunks_mut(chunk_size))
                .zip(points.par_chunks_mut(chunk_size * dim))
                .zip(distances.par_chunks_mut(chunk_size))
                .zip(iterations.par_chunks_mut(chunk_size))
                .zip(converged.par_chunks_mut(chunk_size))
                .enumerate()
                .try_for_each(|(chunk_idx, (((((pu, pv), pt), dist), it), cv))| {
                    let start = chunk_idx * chunk_size;
                    let t_chunk = &targets[start * dim..(start + pu.len()) * dim];
                    project_surface_chunk(&cache, t_chunk, pu, pv, pt, dist, it, cv)
                })?;
            return Ok(BatchSurfaceProjection {
                params_u, params_v, points, distances, iterations, converged, dim,
            });
        }

        project_surface_chunk(
            &cache, targets, &mut params_u, &mut params_v, &mut points,
            &mut distances, &mut iterations, &mut converged,
        )?;
        Ok(BatchSurfaceProjection {
            params_u, params_v, points, distances, iterations, converged, dim,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn project_surface_chunk(
    cache: &SurfaceProjectionCache<'_>,
    targets: &[f64],
    params_u: &mut [f64],
    params_v: &mut [f64],
    points: &mut [f64],
    distances: &mut [f64],
    iterations: &mut [usize],
    converged: &mut [bool],
) -> Result<(), NurbsError> {
    let dim = cache.surface.dim();
    let mut ws = ProjectionScratch::new(cache)?;
    for i in 0..params_u.len() {
        let target = &targets[i * dim..(i + 1) * dim];
        validate_target_point(target, dim)?;
        let res = project_single_with_cache(cache, target, &mut ws)?;
        let pt_slot = &mut points[i * dim..(i + 1) * dim];
        cache.surface.eval_into(res.u, res.v, pt_slot)?;
        (params_u[i], params_v[i], distances[i], iterations[i], converged[i]) =
            (res.u, res.v, dist_sq(pt_slot, target).sqrt(), res.iterations, res.converged);
    }
    Ok(())
}
