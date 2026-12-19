use super::candidates::{
    collect_and_sort_span_candidates, eval_point_ders, is_stationary_minimum, side_in_span,
    validate_options, validate_point, CurveProjectionCache, PointEval, QueryScratch, SpanCandidate,
};
use super::{BatchProjection, ProjectionOptions, ProjectionResult};
use crate::basis::Side;
use crate::curve::{CurveDersScratch, NurbsCurve};
use crate::error::NurbsError;
#[cfg(feature = "parallel")]
use crate::parallel::plan_parallel_chunk;
use crate::param::dist_sq;
use crate::roots::safeguarded_newton_1d;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[derive(Clone, Copy)]
struct LocalResult {
    u: f64,
    dist_sq: f64,
    iterations: usize,
    converged: bool,
}

#[derive(Clone, Copy)]
struct RefineDomain {
    bound_a: f64,
    bound_b: f64,
    single_span: bool,
    allow_wrap: bool,
}

#[allow(clippy::too_many_arguments)]
fn refine_bracket_in_span(
    cache: &CurveProjectionCache<'_>,
    span_a: f64,
    span_b: f64,
    lo: f64,
    hi: f64,
    x0: f64,
    target: &[f64],
    scratch: &mut CurveDersScratch,
    seg_hint: &mut usize,
    ders_buf: &mut [f64],
) -> Result<LocalResult, NurbsError> {
    let options = &cache.options;
    let tol_x = 1e-13 * (span_b - span_a).max(1e-15);
    let root = safeguarded_newton_1d(
        |u| {
            let u_clamped = u.clamp(span_a, span_b);
            let side = side_in_span(u_clamped, span_a, span_b);
            let ev = eval_point_ders(cache, u_clamped, side, target, scratch, seg_hint, ders_buf)?;
            Ok((ev.f, ev.df))
        },
        lo,
        hi,
        x0,
        tol_x,
        0.0,
        options.max_iter,
    )?;

    let u_r = root.x.clamp(span_a, span_b);
    let ev_r = eval_point_ders(
        cache,
        u_r,
        side_in_span(u_r, span_a, span_b),
        target,
        scratch,
        seg_hint,
        ders_buf,
    )?;
    let ev_lo = eval_point_ders(
        cache,
        lo,
        side_in_span(lo, span_a, span_b),
        target,
        scratch,
        seg_hint,
        ders_buf,
    )?;
    let ev_hi = eval_point_ders(
        cache,
        hi,
        side_in_span(hi, span_a, span_b),
        target,
        scratch,
        seg_hint,
        ders_buf,
    )?;

    let mut best_u = u_r;
    let mut best_ev = ev_r;
    let mut picked_root = true;
    let span_scale = (span_b - span_a) * best_ev.c1_norm;
    let tie_eps = 16.0 * f64::EPSILON * (best_ev.dist_sq + best_ev.dist * span_scale);
    if ev_lo.dist_sq + tie_eps < best_ev.dist_sq {
        best_u = lo;
        best_ev = ev_lo;
        picked_root = false;
    }
    if ev_hi.dist_sq + tie_eps < best_ev.dist_sq {
        best_u = hi;
        best_ev = ev_hi;
        picked_root = false;
    }

    let boundary_min =
        (best_u <= span_a && best_ev.f > 0.0) || (best_u >= span_b && best_ev.f < 0.0);
    Ok(LocalResult {
        u: best_u,
        dist_sq: best_ev.dist_sq,
        iterations: root.iterations,
        converged: (picked_root && root.converged)
            || is_stationary_minimum(&best_ev, options)
            || boundary_min,
    })
}

fn refine_damped_newton(
    cache: &CurveProjectionCache<'_>,
    domain: RefineDomain,
    u_init: f64,
    target: &[f64],
    scratch: &mut CurveDersScratch,
    seg_hint: &mut usize,
    ders_buf: &mut [f64],
) -> Result<LocalResult, NurbsError> {
    let curve = cache.curve;
    let options = &cache.options;
    let width = (domain.bound_b - domain.bound_a).max(1e-15);
    let clamp_u = |val: f64| -> f64 {
        if domain.allow_wrap {
            cache.wrap_or_clamp(val)
        } else {
            val.clamp(domain.bound_a, domain.bound_b)
        }
    };

    let mut u = clamp_u(u_init);
    let eval_at = |param: f64,
                   scratch_in: &mut CurveDersScratch,
                   hint_in: &mut usize,
                   buf_in: &mut [f64]|
     -> Result<(PointEval, Option<PointEval>), NurbsError> {
        if domain.single_span {
            let side = side_in_span(param, domain.bound_a, domain.bound_b);
            return Ok((
                eval_point_ders(cache, param, side, target, scratch_in, hint_in, buf_in)?,
                None,
            ));
        }
        if domain.allow_wrap && (param <= cache.dom_a || param >= cache.dom_b) {
            let ev_r = eval_point_ders(
                cache,
                cache.dom_a,
                Side::Right,
                target,
                scratch_in,
                hint_in,
                buf_in,
            )?;
            let ev_l = eval_point_ders(
                cache,
                cache.dom_b,
                Side::Left,
                target,
                scratch_in,
                hint_in,
                buf_in,
            )?;
            return Ok((ev_r, Some(ev_l)));
        }
        let side_r = if param >= cache.dom_b {
            Side::Left
        } else {
            Side::Right
        };
        let ev_r = eval_point_ders(cache, param, side_r, target, scratch_in, hint_in, buf_in)?;
        let is_interior_knot = if param > cache.dom_a && param < cache.dom_b {
            if let Some(ref prep) = cache.prepared {
                let (sa, sb) = prep.segment_bounds(*hint_in);
                param == sa || param == sb
            } else {
                curve
                    .knots()
                    .binary_search_by(|k| k.total_cmp(&param))
                    .is_ok()
            }
        } else {
            false
        };
        if is_interior_knot {
            let ev_l = eval_point_ders(
                cache,
                param,
                Side::Left,
                target,
                scratch_in,
                hint_in,
                buf_in,
            )?;
            Ok((ev_r, Some(ev_l)))
        } else {
            Ok((ev_r, None))
        }
    };

    let (mut ev, mut ev_left_opt) = eval_at(u, scratch, seg_hint, ders_buf)?;

    for iter in 0..options.max_iter {
        if ev.dist <= options.point_tol {
            return Ok(LocalResult {
                u,
                dist_sq: ev.dist_sq,
                iterations: iter,
                converged: true,
            });
        }

        if let Some(ev_l) = ev_left_opt {
            if ev_l.f <= 0.0 && ev.f >= 0.0 {
                return Ok(LocalResult {
                    u,
                    dist_sq: ev.dist_sq,
                    iterations: iter,
                    converged: true,
                });
            }
            if ev_l.f > 0.0 && ev.f >= 0.0 {
                ev = ev_l;
            }
        }

        if is_stationary_minimum(&ev, options) {
            return Ok(LocalResult {
                u,
                dist_sq: ev.dist_sq,
                iterations: iter,
                converged: true,
            });
        }

        if !domain.allow_wrap
            && ((u <= domain.bound_a && ev.f > 0.0) || (u >= domain.bound_b && ev.f < 0.0))
        {
            return Ok(LocalResult {
                u,
                dist_sq: ev.dist_sq,
                iterations: iter,
                converged: true,
            });
        }

        let mut step = if ev.df > 1e-14 * ev.c1_norm_sq {
            -ev.f / ev.df
        } else if ev.f != 0.0 && ev.c1_norm_sq > 0.0 {
            -ev.f / ev.c1_norm_sq
        } else {
            let probe = 1e-4 * width;
            let u_plus = clamp_u(u + probe);
            let u_minus = clamp_u(u - probe);
            let (ev_p, _) = eval_at(u_plus, scratch, seg_hint, ders_buf)?;
            let (ev_m, _) = eval_at(u_minus, scratch, seg_hint, ders_buf)?;
            if ev_p.dist_sq < ev.dist_sq && ev_p.dist_sq <= ev_m.dist_sq {
                probe
            } else if ev_m.dist_sq < ev.dist_sq {
                -probe
            } else {
                return Ok(LocalResult {
                    u,
                    dist_sq: ev.dist_sq,
                    iterations: iter,
                    converged: true,
                });
            }
        };

        if !step.is_finite() {
            return Ok(LocalResult {
                u,
                dist_sq: ev.dist_sq,
                iterations: iter,
                converged: false,
            });
        }

        let max_step = 0.5 * width;
        if step.abs() > max_step {
            step = step.signum() * max_step;
        }

        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut u_next = u;
        let mut ev_next = ev;
        let mut ev_next_left = None;

        for _ in 0..32 {
            let cand_raw = u + alpha * step;
            let cand = clamp_u(cand_raw);
            let actual_du = if domain.allow_wrap {
                alpha * step
            } else {
                cand - u
            };
            let (cand_ev, cand_ev_l) = eval_at(cand, scratch, seg_hint, ders_buf)?;

            if domain.single_span {
                let (lo, hi, f_lo, f_hi) = if cand < u {
                    (cand, u, cand_ev.f, ev.f)
                } else {
                    (u, cand, ev.f, cand_ev.f)
                };
                if hi > lo && f_lo < 0.0 && f_hi > 0.0 {
                    let mut br = refine_bracket_in_span(
                        cache,
                        domain.bound_a,
                        domain.bound_b,
                        lo,
                        hi,
                        cand,
                        target,
                        scratch,
                        seg_hint,
                        ders_buf,
                    )?;
                    br.iterations += iter + 1;
                    return Ok(br);
                }
            } else {
                let (sa, sb) = if let Some(ref prep) = cache.prepared {
                    let h = (*seg_hint).min(prep.num_segments() - 1);
                    let (ha, hb) = prep.segment_bounds(h);
                    if u >= ha && u <= hb {
                        (ha, hb)
                    } else {
                        cache.find_span_interval(u)
                    }
                } else {
                    cache.find_span_interval(u)
                };
                if cand_raw >= sa && cand_raw <= sb {
                    let ev_u_span = if u > sa && u < sb {
                        ev
                    } else {
                        eval_point_ders(
                            cache,
                            u,
                            side_in_span(u, sa, sb),
                            target,
                            scratch,
                            seg_hint,
                            ders_buf,
                        )?
                    };
                    let ev_c_span = if cand > sa && cand < sb {
                        cand_ev
                    } else {
                        eval_point_ders(
                            cache,
                            cand,
                            side_in_span(cand, sa, sb),
                            target,
                            scratch,
                            seg_hint,
                            ders_buf,
                        )?
                    };
                    let (lo, hi, f_lo, f_hi) = if cand < u {
                        (cand, u, ev_c_span.f, ev_u_span.f)
                    } else {
                        (u, cand, ev_u_span.f, ev_c_span.f)
                    };
                    if hi > lo && f_lo < 0.0 && f_hi > 0.0 {
                        let mut br = refine_bracket_in_span(
                            cache, sa, sb, lo, hi, cand, target, scratch, seg_hint, ders_buf,
                        )?;
                        br.iterations += iter + 1;
                        return Ok(br);
                    }
                } else {
                    let crossed = if cand_raw > sb && sb > u {
                        Some(clamp_u(sb))
                    } else if cand_raw < sa && sa < u {
                        Some(clamp_u(sa))
                    } else {
                        None
                    };
                    if let Some(knot_u) = crossed {
                        let (k_ev, k_ev_l) = eval_at(knot_u, scratch, seg_hint, ders_buf)?;
                        if k_ev.dist_sq < ev.dist_sq && k_ev.dist_sq <= cand_ev.dist_sq {
                            u_next = knot_u;
                            ev_next = k_ev;
                            ev_next_left = k_ev_l;
                            accepted = true;
                            break;
                        }
                    }
                }
            }

            if cand_ev.dist_sq < ev.dist_sq {
                u_next = cand;
                ev_next = cand_ev;
                ev_next_left = cand_ev_l;
                accepted = true;
                if actual_du.abs() * ev.c1_norm <= options.point_tol
                    && actual_du.abs() <= 1e-12 * width
                {
                    return Ok(LocalResult {
                        u: u_next,
                        dist_sq: ev_next.dist_sq,
                        iterations: iter + 1,
                        converged: true,
                    });
                }
                break;
            }

            if actual_du.abs() * ev.c1_norm <= options.point_tol && actual_du.abs() <= 1e-13 * width
            {
                if cand_ev.dist_sq <= ev.dist_sq {
                    u = cand;
                    ev = cand_ev;
                }
                return Ok(LocalResult {
                    u,
                    dist_sq: ev.dist_sq,
                    iterations: iter + 1,
                    converged: true,
                });
            }
            alpha *= 0.5;
        }

        let target_norm = target.iter().map(|&v| v * v).sum::<f64>().sqrt();
        let machine_dist = 64.0 * f64::EPSILON * (ev.c1_norm * width + target_norm);
        if !accepted {
            return Ok(LocalResult {
                u,
                dist_sq: ev.dist_sq,
                iterations: iter + 1,
                converged: is_stationary_minimum(&ev, options) || ev.dist <= machine_dist,
            });
        }

        let param_step = if domain.allow_wrap {
            (alpha * step).abs()
        } else {
            (u_next - u).abs()
        };
        let step_dist = param_step * ev.c1_norm;
        u = u_next;
        ev = ev_next;
        ev_left_opt = ev_next_left;

        if (step_dist <= options.point_tol && is_stationary_minimum(&ev, options))
            || (param_step <= 8.0 * f64::EPSILON * width && ev.dist <= machine_dist)
        {
            return Ok(LocalResult {
                u,
                dist_sq: ev.dist_sq,
                iterations: iter + 1,
                converged: true,
            });
        }
    }

    Ok(LocalResult {
        u,
        dist_sq: ev.dist_sq,
        iterations: options.max_iter,
        converged: is_stationary_minimum(&ev, options),
    })
}

fn refine_span_candidate(
    cache: &CurveProjectionCache<'_>,
    cand: SpanCandidate,
    target: &[f64],
    scratch: &mut CurveDersScratch,
    seg_hint: &mut usize,
    ders_buf: &mut [f64],
) -> Result<LocalResult, NurbsError> {
    let (span_a, span_b) = cache.spans[cand.span_idx];
    let base = cand.span_idx * cache.samples_per_span;
    let u0 = cache.sample_params[base + cand.u0_idx];
    let win_l = cache.sample_params[base + cand.win_l_idx];
    let win_r = cache.sample_params[base + cand.win_r_idx];

    let ev_l = eval_point_ders(
        cache,
        win_l,
        side_in_span(win_l, span_a, span_b),
        target,
        scratch,
        seg_hint,
        ders_buf,
    )?;
    let ev_r = eval_point_ders(
        cache,
        win_r,
        side_in_span(win_r, span_a, span_b),
        target,
        scratch,
        seg_hint,
        ders_buf,
    )?;

    if win_r > win_l && ev_l.f < 0.0 && ev_r.f > 0.0 {
        return refine_bracket_in_span(
            cache, span_a, span_b, win_l, win_r, u0, target, scratch, seg_hint, ders_buf,
        );
    }

    let mut res = refine_damped_newton(
        cache,
        RefineDomain {
            bound_a: span_a,
            bound_b: span_b,
            single_span: true,
            allow_wrap: false,
        },
        u0,
        target,
        scratch,
        seg_hint,
        ders_buf,
    )?;
    let span_scale = (span_b - span_a) * ev_l.c1_norm.max(ev_r.c1_norm);
    let tie_eps = 16.0 * f64::EPSILON * (res.dist_sq + res.dist_sq.sqrt() * span_scale);
    if ev_l.dist_sq + tie_eps < res.dist_sq {
        res = LocalResult {
            u: win_l,
            dist_sq: ev_l.dist_sq,
            iterations: res.iterations,
            converged: res.converged || (win_l == span_a && ev_l.f > 0.0),
        };
    }
    if ev_r.dist_sq + tie_eps < res.dist_sq {
        res = LocalResult {
            u: win_r,
            dist_sq: ev_r.dist_sq,
            iterations: res.iterations,
            converged: res.converged || (win_r == span_b && ev_r.f < 0.0),
        };
    }
    Ok(res)
}

fn project_single_global(
    cache: &CurveProjectionCache<'_>,
    target: &[f64],
    ws: &mut QueryScratch,
) -> Result<LocalResult, NurbsError> {
    let (best_sample_dist_sq, best_sample_u) = collect_and_sort_span_candidates(cache, target, ws);

    let mut best = LocalResult {
        u: best_sample_u,
        dist_sq: best_sample_dist_sq,
        iterations: 0,
        converged: best_sample_dist_sq <= cache.options.point_tol * cache.options.point_tol,
    };

    let mut refined_count = 0usize;
    let mut prev_boundary_u: Option<f64> = None;
    for &cand in ws.candidates.iter() {
        if refined_count >= cache.options.top_k {
            break;
        }
        if cand.is_boundary {
            if let Some(prev_u) = prev_boundary_u {
                if (cand.param_key - prev_u).abs() <= 1e-15 {
                    continue;
                }
            }
            prev_boundary_u = Some(cand.param_key);
        }
        if ws.span_aabb_dists[cand.span_idx] > best.dist_sq * (1.0 + 1e-12) + 1e-24
            && cand.dist_sq > best.dist_sq
        {
            continue;
        }
        refined_count += 1;
        let refined = refine_span_candidate(
            cache,
            cand,
            target,
            &mut ws.ders_scratch,
            &mut ws.seg_hint,
            &mut ws.ders_buf,
        )?;
        let tie_tol = 16.0 * f64::EPSILON * best.dist_sq;
        if refined.dist_sq + tie_tol < best.dist_sq
            || ((refined.dist_sq - best.dist_sq).abs() <= tie_tol
                && ((refined.converged && !best.converged)
                    || (refined.converged == best.converged && refined.u < best.u)))
        {
            best = refined;
        }
    }

    Ok(best)
}

#[allow(clippy::too_many_arguments)]
fn project_chunk(
    cache: &CurveProjectionCache<'_>,
    targets: &[f64],
    init_u: Option<&[f64]>,
    params_out: &mut [f64],
    points_out: &mut [f64],
    distances_out: &mut [f64],
    iterations_out: &mut [usize],
    converged_out: &mut [bool],
) -> Result<(), NurbsError> {
    let curve = cache.curve;
    let dim = curve.dim();
    let mut ws = QueryScratch::new(cache)?;

    for i in 0..params_out.len() {
        let target = &targets[i * dim..(i + 1) * dim];
        validate_point(target, dim)?;
        let res = match init_u {
            Some(inits) => {
                let u0 = inits[i];
                if !u0.is_finite() {
                    return Err(NurbsError::NonFiniteValue {
                        context: "init_u",
                        index: i,
                        value: u0,
                    });
                }
                refine_damped_newton(
                    cache,
                    RefineDomain {
                        bound_a: cache.dom_a,
                        bound_b: cache.dom_b,
                        single_span: false,
                        allow_wrap: cache.is_closed,
                    },
                    u0,
                    target,
                    &mut ws.ders_scratch,
                    &mut ws.seg_hint,
                    &mut ws.ders_buf,
                )?
            }
            None => project_single_global(cache, target, &mut ws)?,
        };

        let side = if res.u >= cache.dom_b {
            Side::Left
        } else {
            Side::Right
        };
        match &cache.prepared {
            Some(prep) => {
                prep.eval_ders_side_into(
                    res.u,
                    0,
                    side,
                    &mut ws.ders_buf[0..dim],
                    &mut ws.seg_hint,
                )?;
            }
            None => {
                curve.eval_ders_side_with_scratch(
                    res.u,
                    0,
                    side,
                    &mut ws.ders_buf[0..dim],
                    &mut ws.ders_scratch,
                )?;
            }
        }
        params_out[i] = res.u;
        points_out[i * dim..(i + 1) * dim].copy_from_slice(&ws.ders_buf[0..dim]);
        distances_out[i] = dist_sq(&ws.ders_buf[0..dim], target).sqrt();
        iterations_out[i] = res.iterations;
        converged_out[i] = res.converged;
    }

    Ok(())
}

pub fn project_point(
    curve: &NurbsCurve,
    target: &[f64],
    init_u: Option<f64>,
    options: Option<ProjectionOptions>,
) -> Result<ProjectionResult, NurbsError> {
    let dim = curve.dim();
    validate_point(target, dim)?;
    if let Some(u0) = init_u {
        if !u0.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "init_u",
                index: 0,
                value: u0,
            });
        }
    }
    let opts = options.unwrap_or_default();
    let cache = CurveProjectionCache::new(curve, opts, init_u.is_none(), false)?;
    let mut param = [0.0_f64; 1];
    let mut point = vec![0.0_f64; dim];
    let mut distance = [0.0_f64; 1];
    let mut iterations = [0usize; 1];
    let mut converged = [false; 1];
    let init_arr = init_u.map(|u| [u]);
    project_chunk(
        &cache,
        target,
        init_arr.as_ref().map(|a| &a[..]),
        &mut param,
        &mut point,
        &mut distance,
        &mut iterations,
        &mut converged,
    )?;

    Ok(ProjectionResult {
        u: param[0],
        point,
        distance: distance[0],
        iterations: iterations[0],
        converged: converged[0],
    })
}

pub fn project_points_batch(
    curve: &NurbsCurve,
    targets: &[f64],
    init_u: Option<&[f64]>,
    options: Option<ProjectionOptions>,
) -> Result<BatchProjection, NurbsError> {
    let dim = curve.dim();
    if targets.len() % dim != 0 {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: targets.len(),
        });
    }
    let n_targets = targets.len() / dim;
    if let Some(inits) = init_u {
        if inits.len() != n_targets {
            return Err(NurbsError::OutputBufferMismatch {
                expected: n_targets,
                actual: inits.len(),
            });
        }
    }

    let opts = options.unwrap_or_default();
    validate_options(&opts)?;

    if n_targets == 0 {
        return Ok(BatchProjection {
            params: Vec::new(),
            points: Vec::new(),
            distances: Vec::new(),
            iterations: Vec::new(),
            converged: Vec::new(),
        });
    }

    let build_prepared = n_targets >= curve.num_nonzero_spans();
    let cache = CurveProjectionCache::new(curve, opts, init_u.is_none(), build_prepared)?;

    let mut params = vec![0.0_f64; n_targets];
    let mut points = vec![0.0_f64; targets.len()];
    let mut distances = vec![0.0_f64; n_targets];
    let mut iterations = vec![0usize; n_targets];
    let mut converged = vec![false; n_targets];

    let ders_work = curve.eval_ders_work_per_item(2);
    let work_per_item = if init_u.is_some() {
        ders_work.saturating_mul(10)
    } else {
        let scan_work = cache.sample_params.len().saturating_mul(dim * 2);
        let refine_work = opts.top_k.saturating_mul(10).saturating_mul(ders_work);
        scan_work.saturating_add(refine_work)
    };

    #[cfg(feature = "parallel")]
    if let Some(chunk_size) = plan_parallel_chunk(n_targets, work_per_item) {
        params
            .par_chunks_mut(chunk_size)
            .zip(points.par_chunks_mut(chunk_size * dim))
            .zip(distances.par_chunks_mut(chunk_size))
            .zip(iterations.par_chunks_mut(chunk_size))
            .zip(converged.par_chunks_mut(chunk_size))
            .enumerate()
            .try_for_each(
                |(chunk_idx, ((((p_out, pt_out), d_out), it_out), cv_out))| {
                    let start = chunk_idx * chunk_size;
                    let count = p_out.len();
                    let target_chunk = &targets[start * dim..(start + count) * dim];
                    let init_chunk = init_u.map(|s| &s[start..start + count]);
                    project_chunk(
                        &cache,
                        target_chunk,
                        init_chunk,
                        p_out,
                        pt_out,
                        d_out,
                        it_out,
                        cv_out,
                    )
                },
            )?;
        return Ok(BatchProjection {
            params,
            points,
            distances,
            iterations,
            converged,
        });
    }
    #[cfg(not(feature = "parallel"))]
    let _ = work_per_item;

    project_chunk(
        &cache,
        targets,
        init_u,
        &mut params,
        &mut points,
        &mut distances,
        &mut iterations,
        &mut converged,
    )?;

    Ok(BatchProjection {
        params,
        points,
        distances,
        iterations,
        converged,
    })
}
