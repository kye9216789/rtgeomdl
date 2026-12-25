use super::candidates::{
    collect_and_sort_span_candidates, eval_point_ders, is_stationary_minimum, safe_span_width,
    side_in_span, validate_options, validate_point, CurveProjectionCache, PointEval, QueryScratch,
    SpanCandidate,
};
use super::{BatchProjection, ProjectionOptions, ProjectionResult};
use crate::basis::{find_span_side, ScaledF64, Side};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
#[cfg(feature = "parallel")]
use crate::parallel::plan_parallel_chunk;
use crate::param::{dist as safe_dist, norm as safe_norm};
use crate::roots::safeguarded_newton_1d;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[derive(Clone, Copy)]
struct LocalResult {
    u: f64,
    side: Side,
    dist: f64,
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

#[inline]
fn scaled_step_dist(du: f64, scale_h: f64, c1_norm: f64) -> f64 {
    let scaled_du = if scale_h > 0.0 && scale_h.is_finite() {
        du.abs() / scale_h
    } else {
        du.abs()
    };
    scaled_du * c1_norm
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
    ws: &mut QueryScratch,
) -> Result<LocalResult, NurbsError> {
    let options = &cache.options;
    let span_w = safe_span_width(span_a, span_b);
    let ulp_floor = 4.0 * f64::EPSILON * span_a.abs().max(span_b.abs());
    let tol_x = (1e-13 * span_w).max(ulp_floor).max(f64::from_bits(1));
    let raw_bw = hi - lo;
    let (half_mode, step_w) = if raw_bw.is_finite() {
        (false, raw_bw)
    } else {
        (true, 0.5 * hi - 0.5 * lo)
    };
    let map_u = |t: f64| -> f64 {
        if t <= 0.0 {
            lo
        } else if t >= 1.0 {
            hi
        } else if half_mode {
            let delta = t * step_w;
            ((lo + delta) + delta).clamp(lo, hi)
        } else {
            (lo + t * step_w).clamp(lo, hi)
        }
    };
    let t0 = if step_w > 0.0 && step_w.is_finite() {
        if half_mode {
            ((0.5 * x0 - 0.5 * lo) / step_w).clamp(0.0, 1.0)
        } else {
            ((x0 - lo) / step_w).clamp(0.0, 1.0)
        }
    } else {
        0.5
    };
    let tol_t = if step_w > 0.0 && step_w.is_finite() {
        let denom = if half_mode { 2.0 * step_w } else { step_w };
        let raw_t = if denom.is_finite() {
            tol_x / denom
        } else {
            (0.5 * tol_x) / step_w
        };
        raw_t.clamp(4.0 * f64::EPSILON, 0.25)
    } else {
        4.0 * f64::EPSILON
    };
    let root = safeguarded_newton_1d(
        |t| {
            let u_clamped = map_u(t).clamp(span_a, span_b);
            let side = side_in_span(u_clamped, span_a, span_b);
            let ev = eval_point_ders(cache, u_clamped, side, target, ws)?;
            let f_t = if step_w > 0.0 && step_w.is_finite() {
                let ratio = if half_mode {
                    0.5 * (ev.scale_h / step_w)
                } else {
                    ev.scale_h / step_w
                };
                if ratio.is_finite() {
                    ev.f * ratio
                } else {
                    ev.f
                }
            } else {
                ev.f
            };
            Ok((f_t, ev.df))
        },
        0.0,
        1.0,
        t0,
        tol_t,
        0.0,
        options.max_iter,
    )?;

    let u_r = map_u(root.x).clamp(span_a, span_b);
    let side_r = side_in_span(u_r, span_a, span_b);
    let ev_r = eval_point_ders(cache, u_r, side_r, target, ws)?;
    let side_lo = side_in_span(lo, span_a, span_b);
    let ev_lo = eval_point_ders(cache, lo, side_lo, target, ws)?;
    let side_hi = side_in_span(hi, span_a, span_b);
    let ev_hi = eval_point_ders(cache, hi, side_hi, target, ws)?;

    let mut best_u = u_r;
    let mut best_side = side_r;
    let mut best_ev = ev_r;
    let mut picked_root = true;
    let span_scale = scaled_step_dist(span_w, best_ev.scale_h, best_ev.c1_norm);
    let tie_eps = 16.0 * f64::EPSILON * (best_ev.dist + span_scale);
    if ev_lo.dist + tie_eps < best_ev.dist {
        best_u = lo;
        best_side = side_lo;
        best_ev = ev_lo;
        picked_root = false;
    }
    if ev_hi.dist + tie_eps < best_ev.dist {
        best_u = hi;
        best_side = side_hi;
        best_ev = ev_hi;
        picked_root = false;
    }

    let boundary_min =
        (best_u <= span_a && best_ev.f > 0.0) || (best_u >= span_b && best_ev.f < 0.0);
    Ok(LocalResult {
        u: best_u,
        side: best_side,
        dist: best_ev.dist,
        iterations: root.iterations,
        converged: best_ev.dist.is_finite()
            && best_ev.c1_norm.is_finite()
            && ((picked_root && root.converged)
                || is_stationary_minimum(&best_ev, cache)
                || boundary_min),
    })
}

fn refine_damped_newton(
    cache: &CurveProjectionCache<'_>,
    domain: RefineDomain,
    u_init: f64,
    target: &[f64],
    ws: &mut QueryScratch,
) -> Result<LocalResult, NurbsError> {
    let curve = cache.curve;
    let options = &cache.options;
    let width = safe_span_width(domain.bound_a, domain.bound_b).max(f64::from_bits(1));
    let clamp_u = |val: f64| -> f64 {
        if domain.allow_wrap {
            cache.wrap_or_clamp(val)
        } else {
            val.clamp(domain.bound_a, domain.bound_b)
        }
    };

    let mut u = clamp_u(u_init);
    let eval_at = |param: f64,
                   ws_in: &mut QueryScratch|
     -> Result<(PointEval, Side, Option<PointEval>), NurbsError> {
        if domain.single_span {
            let side = side_in_span(param, domain.bound_a, domain.bound_b);
            return Ok((
                eval_point_ders(cache, param, side, target, ws_in)?,
                side,
                None,
            ));
        }
        if domain.allow_wrap && (param <= cache.dom_a || param >= cache.dom_b) {
            let ev_r = eval_point_ders(cache, cache.dom_a, Side::Right, target, ws_in)?;
            let ev_l = eval_point_ders(cache, cache.dom_b, Side::Left, target, ws_in)?;
            return Ok((ev_r, Side::Right, Some(ev_l)));
        }
        let side_r = if param >= cache.dom_b {
            Side::Left
        } else {
            Side::Right
        };
        let ev_r = eval_point_ders(cache, param, side_r, target, ws_in)?;
        let is_interior_knot = if param > cache.dom_a && param < cache.dom_b {
            if let Some(ref prep) = cache.prepared {
                let (sa, sb) = prep.segment_bounds(ws_in.seg_hint);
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
            let ev_l = eval_point_ders(cache, param, Side::Left, target, ws_in)?;
            Ok((ev_r, side_r, Some(ev_l)))
        } else {
            Ok((ev_r, side_r, None))
        }
    };

    let (mut ev, mut active_side, mut ev_left_opt) = eval_at(u, ws)?;

    for iter in 0..options.max_iter {
        if let Some(ev_l) = ev_left_opt {
            let jump_tol = 16.0 * f64::EPSILON * (ev.dist.max(ev_l.dist) + cache.geom_scale);
            if ev_l.dist + jump_tol < ev.dist {
                ev = ev_l;
                active_side = Side::Left;
            } else if (ev_l.dist - ev.dist).abs() <= jump_tol {
                if ev_l.f <= 0.0 && ev.f >= 0.0 && ev.dist.is_finite() {
                    return Ok(LocalResult {
                        u,
                        side: active_side,
                        dist: ev.dist,
                        iterations: iter,
                        converged: true,
                    });
                }
                if ev_l.f > 0.0 && ev.f >= 0.0 {
                    ev = ev_l;
                    active_side = Side::Left;
                }
            }
        }

        if ev.dist.is_finite() && ev.dist <= cache.eff_point_tol {
            return Ok(LocalResult {
                u,
                side: active_side,
                dist: ev.dist,
                iterations: iter,
                converged: true,
            });
        }

        if is_stationary_minimum(&ev, cache) {
            return Ok(LocalResult {
                u,
                side: active_side,
                dist: ev.dist,
                iterations: iter,
                converged: true,
            });
        }

        if !domain.allow_wrap
            && ev.dist.is_finite()
            && ((u <= domain.bound_a && ev.f > 0.0) || (u >= domain.bound_b && ev.f < 0.0))
        {
            return Ok(LocalResult {
                u,
                side: active_side,
                dist: ev.dist,
                iterations: iter,
                converged: true,
            });
        }

        let mut step = if !ev.c1_norm.is_finite() {
            return Ok(LocalResult {
                u,
                side: active_side,
                dist: ev.dist,
                iterations: iter,
                converged: false,
            });
        } else if ev.df > 1e-14 {
            (-ev.f / ev.df) * ev.scale_h
        } else if ev.f != 0.0 {
            -ev.f * ev.scale_h
        } else {
            let probe = 1e-4 * width;
            let u_plus = clamp_u(u + probe);
            let u_minus = clamp_u(u - probe);
            let (ev_p, _, _) = eval_at(u_plus, ws)?;
            let (ev_m, _, _) = eval_at(u_minus, ws)?;
            if ev_p.dist < ev.dist && ev_p.dist <= ev_m.dist {
                probe
            } else if ev_m.dist < ev.dist {
                -probe
            } else {
                return Ok(LocalResult {
                    u,
                    side: active_side,
                    dist: ev.dist,
                    iterations: iter,
                    converged: ev.dist.is_finite() && ev.c1_norm.is_finite(),
                });
            }
        };

        if !step.is_finite() {
            return Ok(LocalResult {
                u,
                side: active_side,
                dist: ev.dist,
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
        let mut side_next = active_side;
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
            let (cand_ev, cand_side, cand_ev_l) = eval_at(cand, ws)?;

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
                        ws,
                    )?;
                    br.iterations += iter + 1;
                    return Ok(br);
                }
            } else {
                let (sa, sb) = if let Some(ref prep) = cache.prepared {
                    let h = ws.seg_hint.min(prep.num_segments() - 1);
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
                        eval_point_ders(cache, u, side_in_span(u, sa, sb), target, ws)?
                    };
                    let ev_c_span = if cand > sa && cand < sb {
                        cand_ev
                    } else {
                        eval_point_ders(cache, cand, side_in_span(cand, sa, sb), target, ws)?
                    };
                    let (lo, hi, f_lo, f_hi) = if cand < u {
                        (cand, u, ev_c_span.f, ev_u_span.f)
                    } else {
                        (u, cand, ev_u_span.f, ev_c_span.f)
                    };
                    if hi > lo && f_lo < 0.0 && f_hi > 0.0 {
                        let mut br =
                            refine_bracket_in_span(cache, sa, sb, lo, hi, cand, target, ws)?;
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
                        let (k_ev, k_side, k_ev_l) = eval_at(knot_u, ws)?;
                        let (best_k_ev, best_k_side) = match k_ev_l {
                            Some(kl) if kl.dist < k_ev.dist => (kl, Side::Left),
                            _ => (k_ev, k_side),
                        };
                        if best_k_ev.dist < ev.dist && best_k_ev.dist <= cand_ev.dist {
                            u_next = knot_u;
                            side_next = best_k_side;
                            ev_next = k_ev;
                            ev_next_left = k_ev_l;
                            accepted = true;
                            break;
                        }
                    }
                }
            }

            let flat_floor_ok = cand_ev.dist <= ev.dist + 16.0 * f64::EPSILON * ev.dist
                && cand_ev.cos_err < 0.5 * ev.cos_err
                && cand_ev.df >= -1e-12;
            if cand_ev.dist < ev.dist || flat_floor_ok {
                u_next = cand;
                side_next = cand_side;
                ev_next = cand_ev;
                ev_next_left = cand_ev_l;
                accepted = true;
                if scaled_step_dist(actual_du, ev.scale_h, ev.c1_norm) <= cache.eff_point_tol
                    && actual_du.abs() <= 1e-12 * width
                    && ev_next.dist.is_finite()
                    && ev_next.c1_norm.is_finite()
                {
                    return Ok(LocalResult {
                        u: u_next,
                        side: side_next,
                        dist: ev_next.dist,
                        iterations: iter + 1,
                        converged: true,
                    });
                }
                break;
            }

            if scaled_step_dist(actual_du, ev.scale_h, ev.c1_norm) <= cache.eff_point_tol
                && actual_du.abs() <= 1e-13 * width
            {
                if cand_ev.dist <= ev.dist {
                    u = cand;
                    active_side = cand_side;
                    ev = cand_ev;
                }
                return Ok(LocalResult {
                    u,
                    side: active_side,
                    dist: ev.dist,
                    iterations: iter + 1,
                    converged: ev.dist.is_finite() && ev.c1_norm.is_finite(),
                });
            }
            alpha *= 0.5;
        }

        let target_norm = safe_norm(target);
        let machine_dist =
            64.0 * f64::EPSILON * (scaled_step_dist(width, ev.scale_h, ev.c1_norm) + target_norm);
        if !accepted {
            return Ok(LocalResult {
                u,
                side: active_side,
                dist: ev.dist,
                iterations: iter + 1,
                converged: ev.dist.is_finite()
                    && ev.c1_norm.is_finite()
                    && (is_stationary_minimum(&ev, cache) || ev.dist <= machine_dist),
            });
        }

        let param_step = if domain.allow_wrap {
            (alpha * step).abs()
        } else {
            (u_next - u).abs()
        };
        let step_dist = scaled_step_dist(param_step, ev.scale_h, ev.c1_norm);
        u = u_next;
        active_side = side_next;
        ev = ev_next;
        ev_left_opt = ev_next_left;

        if ev.dist.is_finite()
            && ev.c1_norm.is_finite()
            && ((step_dist <= cache.eff_point_tol && is_stationary_minimum(&ev, cache))
                || (param_step <= 8.0 * f64::EPSILON * width && ev.dist <= machine_dist))
        {
            return Ok(LocalResult {
                u,
                side: active_side,
                dist: ev.dist,
                iterations: iter + 1,
                converged: true,
            });
        }
    }

    Ok(LocalResult {
        u,
        side: active_side,
        dist: ev.dist,
        iterations: options.max_iter,
        converged: is_stationary_minimum(&ev, cache),
    })
}

fn refine_span_candidate(
    cache: &CurveProjectionCache<'_>,
    cand: SpanCandidate,
    target: &[f64],
    ws: &mut QueryScratch,
) -> Result<LocalResult, NurbsError> {
    let (span_a, span_b) = cache.spans[cand.span_idx];
    let base = cand.span_idx * cache.samples_per_span;
    let u0 = cache.sample_params[base + cand.u0_idx];
    let win_l = cache.sample_params[base + cand.win_l_idx];
    let win_r = cache.sample_params[base + cand.win_r_idx];

    let side_l = side_in_span(win_l, span_a, span_b);
    let ev_l = eval_point_ders(cache, win_l, side_l, target, ws)?;
    let side_r = side_in_span(win_r, span_a, span_b);
    let ev_r = eval_point_ders(cache, win_r, side_r, target, ws)?;

    if win_r > win_l && ev_l.f < 0.0 && ev_r.f > 0.0 {
        return refine_bracket_in_span(cache, span_a, span_b, win_l, win_r, u0, target, ws);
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
        ws,
    )?;
    let span_w = safe_span_width(span_a, span_b);
    let span_scale = scaled_step_dist(span_w, ev_l.scale_h, ev_l.c1_norm)
        .max(scaled_step_dist(span_w, ev_r.scale_h, ev_r.c1_norm));
    let tie_eps = 16.0 * f64::EPSILON * (res.dist + span_scale);
    if ev_l.dist + tie_eps < res.dist {
        res = LocalResult {
            u: win_l,
            side: side_l,
            dist: ev_l.dist,
            iterations: res.iterations,
            converged: ev_l.dist.is_finite()
                && (res.converged || (win_l == span_a && ev_l.f > 0.0)),
        };
    }
    if ev_r.dist + tie_eps < res.dist {
        res = LocalResult {
            u: win_r,
            side: side_r,
            dist: ev_r.dist,
            iterations: res.iterations,
            converged: ev_r.dist.is_finite()
                && (res.converged || (win_r == span_b && ev_r.f < 0.0)),
        };
    }
    Ok(res)
}

fn project_single_global(
    cache: &CurveProjectionCache<'_>,
    target: &[f64],
    ws: &mut QueryScratch,
) -> Result<LocalResult, NurbsError> {
    let (best_sample_dist, best_sample_u, best_sample_side) =
        collect_and_sort_span_candidates(cache, target, ws);

    let mut best = LocalResult {
        u: best_sample_u,
        side: best_sample_side,
        dist: best_sample_dist,
        iterations: 0,
        converged: best_sample_dist.is_finite() && best_sample_dist <= cache.eff_point_tol,
    };

    let boundary_dedup_tol = (1e-14 * cache.dom_width).max(f64::from_bits(1));
    let dist_jump_tol = 1e-12 * cache.geom_scale;
    let mut refined_count = 0usize;
    let mut prev_boundary: Option<(f64, f64)> = None;
    let num_cands = ws.candidates.len();
    for idx in 0..num_cands {
        let cand = ws.candidates[idx];
        if refined_count >= cache.options.top_k {
            break;
        }
        if cand.is_boundary {
            if let Some((prev_u, prev_d)) = prev_boundary {
                if (cand.param_key - prev_u).abs() <= boundary_dedup_tol
                    && (cand.dist - prev_d).abs() <= dist_jump_tol
                {
                    continue;
                }
            }
            prev_boundary = Some((cand.param_key, cand.dist));
        }
        if ws.span_aabb_dists[cand.span_idx] > best.dist * (1.0 + 1e-12) && cand.dist > best.dist {
            continue;
        }
        refined_count += 1;
        let refined = refine_span_candidate(cache, cand, target, ws)?;
        let tie_tol = 16.0 * f64::EPSILON * best.dist;
        if refined.dist + tie_tol < best.dist
            || ((refined.dist - best.dist).abs() <= tie_tol
                && ((refined.converged && !best.converged)
                    || (refined.converged == best.converged && refined.u < best.u)))
        {
            best = refined;
        }
    }

    Ok(best)
}

// A seeded foot can continue across a simple knot only when both
// nonzero chords have the same direction. Compare scaled cross products
// without an angular tolerance that could bridge a genuine kink.
fn straight_join(curve: &NurbsCurve, join: usize) -> bool {
    let k = curve.knots();
    if !(k[join] < k[join + 1] && k[join + 1] < k[join + 2]) {
        return false;
    }
    let dim = curve.dim();
    let p = curve.ctrlpts();
    let delta = |i: usize, d: usize| {
        ScaledF64::from_f64(p[i * dim + d]).sub(ScaledF64::from_f64(p[(i - 1) * dim + d]))
    };
    let Some(axis) = (0..dim).find(|&d| delta(join, d).larger_abs(ScaledF64::ZERO)) else {
        return false;
    };
    let a = delta(join, axis);
    let b = delta(join + 1, axis);
    b.larger_abs(ScaledF64::ZERO)
        && a.to_f64().is_sign_positive() == b.to_f64().is_sign_positive()
        && (0..dim).all(|d| {
            !a.mul(delta(join + 1, d))
                .sub(b.mul(delta(join, d)))
                .larger_abs(ScaledF64::ZERO)
        })
}

// Far from a line, different feet can have identical rounded distances and a
// poor initial guess can pass the cosine test. Project onto the chord directly.
// Compare squared distances relative to the first control to cancel the common
// target norm before rounding. Keep the first span on an exact tie.
fn distant_line_foot(
    cache: &CurveProjectionCache<'_>,
    target: &[f64],
    seeded: bool,
    result: LocalResult,
) -> Option<LocalResult> {
    let curve = cache.curve;
    let dim = curve.dim();
    let knots = curve.knots();
    let points = curve.ctrlpts();
    let n = curve.num_ctrlpts() - 1;
    let s = ScaledF64::from_f64;
    let mut best = None;
    let mut best_score = ScaledF64::ZERO;
    // Magnitudes may round to zero before division on very short chords.
    let positive = |x: ScaledF64| x.larger_abs(ScaledF64::ZERO) && x.to_f64().is_sign_positive();
    let mut span = if seeded {
        find_span_side(n, 1, result.u, knots, result.side).ok()?
    } else {
        1
    };
    // Walk only toward the seeded foot. Bound the walk even if rounded
    // projections disagree on the side of a join.
    for _ in 0..n {
        let (a, b) = (knots[span], knots[span + 1]);
        if a == b {
            span += 1;
            continue;
        }
        let (wl, wr) = curve.weights().map_or((1.0, 1.0), |w| (w[span - 1], w[span]));
        if wl <= 0.0 || wr <= 0.0 {
            return None;
        }
        let left = &points[(span - 1) * dim..span * dim];
        let right = &points[span * dim..(span + 1) * dim];
        let mut from_left = ScaledF64::ZERO;
        let mut from_right = ScaledF64::ZERO;
        for d in 0..dim {
            let delta = s(right[d]).sub(s(left[d]));
            from_left = from_left.add(s(target[d]).sub(s(left[d])).mul(delta));
            from_right = from_right.add(s(right[d]).sub(s(target[d])).mul(delta));
        }
        let (u, fraction) = if !positive(from_left) {
            if !positive(from_right) {
                return None;
            }
            (a, ScaledF64::ZERO)
        } else if !positive(from_right) {
            (b, s(1.0))
        } else {
            let l = from_left.mul(s(wl));
            let r = from_right.mul(s(wr));
            let u = s(a).mul(r).add(s(b).mul(l)).div(l.add(r)).to_f64();
            (u.clamp(a, b), from_left.div(from_left.add(from_right)))
        };
        if seeded && ((u == a && a > cache.dom_a) || (u == b && b < cache.dom_b)) {
            let join = if u == a { span - 1 } else { span };
            if !straight_join(curve, join) {
                return None;
            }
            if !positive(from_left) && from_left.larger_abs(ScaledF64::ZERO) {
                span -= 1;
                continue;
            }
            if !positive(from_right) && from_right.larger_abs(ScaledF64::ZERO) {
                span += 1;
                continue;
            }
        }
        let mut score = ScaledF64::ZERO;
        for d in 0..dim {
            let offset = s(left[d]).sub(s(points[d]))
                .add(fraction.mul(s(right[d]).sub(s(left[d]))));
            let delta = s(target[d]).sub(s(points[d]));
            score = score.add(offset.mul(offset.sub(delta).sub(delta)));
        }
        if best.is_none() || positive(best_score.sub(score)) {
            // A narrow parameter interval can round an interior foot onto
            // a different point. Check the fraction actually representable.
            let numerator = s(u).sub(s(a)).mul(s(wr));
            let denominator = numerator.add(s(b).sub(s(u)).mul(s(wl)));
            let defect = numerator.div(denominator).sub(fraction).to_f64().abs();
            best_score = score;
            best = Some(LocalResult {
                u,
                side: side_in_span(u, a, b),
                converged: defect <= cache.options.cosine_tol.max(4.0 * f64::EPSILON),
                ..result
            });
        }
        if seeded {
            break;
        }
        span += 1;
    }
    best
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
                    &mut ws,
                )?
            }
            None => project_single_global(cache, target, &mut ws)?,
        };

        let res = if curve.degree() == 1
            && !cache.is_closed
            && res.dist.is_finite()
            && res.dist > cache.geom_scale.max(cache.eff_point_tol)
        {
            distant_line_foot(cache, target, init_u.is_some(), res).unwrap_or(res)
        } else {
            res
        };
        let side = res.side;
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
        distances_out[i] = safe_dist(&ws.ders_buf[0..dim], target);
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
    let cache = CurveProjectionCache::new(curve, options, init_u.is_none(), false)?;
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
    let cache = CurveProjectionCache::new(curve, options, init_u.is_none(), build_prepared)?;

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
