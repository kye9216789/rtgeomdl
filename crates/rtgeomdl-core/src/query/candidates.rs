use super::aabb::{build_span_aabbs, hull_aabb, Aabb};
use super::ProjectionOptions;
use crate::basis::Side;
use crate::curve::{CurveDersScratch, NurbsCurve, PreparedCurve};
use crate::error::NurbsError;
use crate::knot::is_periodic_knots;
use crate::param::{dist as safe_dist, dot, safe_midpoint, safe_unit_vec};

#[inline]
pub(super) fn safe_span_width(a: f64, b: f64) -> f64 {
    let w = b - a;
    if w.is_finite() {
        w.abs()
    } else {
        2.0 * (0.5 * b - 0.5 * a).abs()
    }
}

#[inline]
fn safe_lerp(a: f64, b: f64, frac: f64) -> f64 {
    let w = b - a;
    if w.is_finite() {
        a + w * frac
    } else {
        (1.0 - frac) * a + frac * b
    }
}

#[inline]
fn safe_unit_diff(a: &[f64], b: &[f64], out: &mut [f64]) -> Option<f64> {
    let mut max_abs = 0.0_f64;
    let mut overflow = false;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d.is_nan() {
            return None;
        }
        if d.is_infinite() {
            overflow = true;
            break;
        }
        if d > max_abs {
            max_abs = d;
        }
    }
    if !overflow {
        if max_abs == 0.0 {
            return None;
        }
        let mut sum = 0.0_f64;
        for ((&x, &y), dst) in a.iter().zip(b.iter()).zip(out.iter_mut()) {
            let s = (x - y) / max_abs;
            *dst = s;
            sum += s * s;
        }
        let sn = sum.sqrt();
        if sn == 0.0 || !sn.is_finite() {
            return None;
        }
        for dst in out.iter_mut().take(a.len()) {
            *dst /= sn;
        }
        return Some(max_abs * sn);
    }
    let mut half_max = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dh = (0.5 * x - 0.5 * y).abs();
        if !dh.is_finite() {
            return None;
        }
        if dh > half_max {
            half_max = dh;
        }
    }
    if half_max == 0.0 {
        return None;
    }
    let mut sum = 0.0_f64;
    for ((&x, &y), dst) in a.iter().zip(b.iter()).zip(out.iter_mut()) {
        let s = (0.5 * x - 0.5 * y) / half_max;
        *dst = s;
        sum += s * s;
    }
    let sn = sum.sqrt();
    if sn == 0.0 || !sn.is_finite() {
        return None;
    }
    for dst in out.iter_mut().take(a.len()) {
        *dst /= sn;
    }
    Some(2.0 * (half_max * sn))
}

fn curve_span_needs_rescale(curve: &NurbsCurve) -> bool {
    let p = curve.degree();
    let n = curve.num_ctrlpts();
    let knots = curve.knots();
    for i in p..n {
        let ka = knots[i];
        let kb = knots[i + 1];
        if kb > ka {
            let h = kb - ka;
            if !h.is_finite() || !(1e-30..=1e30).contains(&h) || ka.abs().max(kb.abs()) > 1e4 * h {
                return true;
            }
        }
    }
    false
}

fn curve_is_periodic_relative(curve: &NurbsCurve, geom_scale: f64, dom_width: f64) -> bool {
    let p = curve.degree();
    let num_ctrlpts = curve.num_ctrlpts();
    if num_ctrlpts < 2 * p || geom_scale == 0.0 {
        return false;
    }
    let knot_tol = (1e-12 * dom_width).max(4.0 * f64::EPSILON * dom_width);
    if !is_periodic_knots(curve.knots(), p, knot_tol) {
        return false;
    }
    let dim = curve.dim();
    let ctrlpts = curve.ctrlpts();
    let wrap_start = num_ctrlpts - p;
    let pt_tol = 1e-12 * geom_scale;
    for j in 0..p {
        let a = &ctrlpts[j * dim..(j + 1) * dim];
        let b = &ctrlpts[(wrap_start + j) * dim..(wrap_start + j + 1) * dim];
        if safe_dist(a, b) > pt_tol {
            return false;
        }
    }
    if let Some(w) = curve.weights() {
        let w_max = w.iter().copied().fold(0.0_f64, f64::max);
        let w_tol = 1e-12 * w_max;
        for j in 0..p {
            if (w[j] - w[wrap_start + j]).abs() > w_tol {
                return false;
            }
        }
    }
    true
}

fn control_polygon_min_turn_cos(curve: &NurbsCurve) -> f64 {
    let dim = curve.dim();
    let n = curve.num_ctrlpts();
    if n < 3 {
        return 1.0;
    }
    let ctrlpts = curve.ctrlpts();
    let mut prev_u = vec![0.0_f64; dim];
    let mut cur_u = vec![0.0_f64; dim];
    let mut has_prev = false;
    let mut min_cos = 1.0_f64;
    for i in 0..(n - 1) {
        let a = &ctrlpts[i * dim..(i + 1) * dim];
        let b = &ctrlpts[(i + 1) * dim..(i + 2) * dim];
        if safe_unit_diff(b, a, &mut cur_u).is_some() {
            if has_prev {
                let c = dot(&prev_u, &cur_u);
                if c < min_cos {
                    min_cos = c;
                }
            }
            prev_u.copy_from_slice(&cur_u);
            has_prev = true;
        }
    }
    min_cos
}

pub(super) struct CurveProjectionCache<'a> {
    pub(super) curve: &'a NurbsCurve,
    pub(super) prepared: Option<PreparedCurve>,
    pub(super) options: ProjectionOptions,
    pub(super) eff_point_tol: f64,
    pub(super) geom_scale: f64,
    pub(super) dom_a: f64,
    pub(super) dom_b: f64,
    pub(super) dom_width: f64,
    pub(super) is_closed: bool,
    pub(super) spans: Vec<(f64, f64)>,
    pub(super) span_aabbs: Vec<Aabb>,
    pub(super) samples_per_span: usize,
    pub(super) sample_params: Vec<f64>,
    pub(super) sample_points: Vec<f64>,
    pub(super) sample_tangents: Vec<f64>,
}

#[derive(Clone, Copy)]
pub(super) struct PointEval {
    pub(super) dist: f64,
    pub(super) c1_norm: f64,
    pub(super) cos_err: f64,
    pub(super) f: f64,
    pub(super) df: f64,
    pub(super) scale_h: f64,
}

#[derive(Clone, Copy)]
pub(super) struct SpanCandidate {
    pub(super) dist: f64,
    pub(super) param_key: f64,
    pub(super) span_idx: usize,
    pub(super) win_l_idx: usize,
    pub(super) win_r_idx: usize,
    pub(super) u0_idx: usize,
    pub(super) is_boundary: bool,
}

pub(super) struct QueryScratch {
    pub(super) ders_scratch: CurveDersScratch,
    pub(super) seg_hint: usize,
    pub(super) ders_buf: Vec<f64>,
    pub(super) span_aabb_dists: Vec<f64>,
    pub(super) span_order: Vec<usize>,
    pub(super) sample_dists: Vec<f64>,
    pub(super) sample_f: Vec<f64>,
    pub(super) unit_diff_buf: Vec<f64>,
    pub(super) unit_t_buf: Vec<f64>,
    pub(super) unit_a_buf: Vec<f64>,
    pub(super) candidates: Vec<SpanCandidate>,
}

impl QueryScratch {
    pub(super) fn new(cache: &CurveProjectionCache<'_>) -> Result<Self, NurbsError> {
        let dim = cache.curve.dim();
        Ok(Self {
            ders_scratch: cache.curve.new_ders_scratch(2)?,
            seg_hint: 0,
            ders_buf: vec![0.0_f64; 3 * dim],
            span_aabb_dists: vec![0.0_f64; cache.spans.len()],
            span_order: (0..cache.spans.len()).collect(),
            sample_dists: vec![0.0_f64; cache.samples_per_span],
            sample_f: vec![0.0_f64; cache.samples_per_span],
            unit_diff_buf: vec![0.0_f64; dim],
            unit_t_buf: vec![0.0_f64; dim],
            unit_a_buf: vec![0.0_f64; dim],
            candidates: Vec::new(),
        })
    }
}

pub(super) fn validate_options(options: &ProjectionOptions) -> Result<(), NurbsError> {
    if !options.point_tol.is_finite() || options.point_tol < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "point_tol must be finite and non-negative",
        });
    }
    if !options.cosine_tol.is_finite() || options.cosine_tol < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "cosine_tol must be finite and non-negative",
        });
    }
    if options.max_iter == 0 {
        return Err(NurbsError::InvalidRange {
            reason: "max_iter must be at least 1",
        });
    }
    if options.top_k == 0 {
        return Err(NurbsError::InvalidRange {
            reason: "top_k must be at least 1",
        });
    }
    Ok(())
}

pub(super) fn validate_point(point: &[f64], dim: usize) -> Result<(), NurbsError> {
    if point.len() != dim {
        return Err(NurbsError::OutputBufferMismatch {
            expected: dim,
            actual: point.len(),
        });
    }
    for (idx, &v) in point.iter().enumerate() {
        if !v.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "target_point",
                index: idx,
                value: v,
            });
        }
    }
    Ok(())
}

impl<'a> CurveProjectionCache<'a> {
    pub(super) fn new(
        curve: &'a NurbsCurve,
        options_opt: Option<ProjectionOptions>,
        need_global_samples: bool,
        build_prepared: bool,
    ) -> Result<Self, NurbsError> {
        let options = options_opt.unwrap_or_default();
        validate_options(&options)?;
        let (dom_a, dom_b) = curve.domain();
        let dom_width = safe_span_width(dom_a, dom_b);
        let p = curve.degree();
        let num_ctrlpts = curve.num_ctrlpts();
        let knots = curve.knots();

        let aabb = hull_aabb(curve);
        let geom_scale = safe_dist(&aabb.min, &aabb.max);
        let eff_point_tol = match options_opt {
            Some(opts) => opts.point_tol,
            None => {
                if geom_scale > 0.0 && geom_scale.is_finite() {
                    let tol = 1e-12 * geom_scale;
                    if tol > 0.0 {
                        tol
                    } else {
                        (geom_scale * 1e-3).max(f64::from_bits(1))
                    }
                } else {
                    1e-12
                }
            }
        };

        let prepared = if (need_global_samples || build_prepared)
            && !curve_span_needs_rescale(curve)
            && (geom_scale == 0.0 || (1e-80..=1e80).contains(&geom_scale))
        {
            PreparedCurve::try_build(curve, 2)
        } else {
            None
        };

        let is_closed = match options.periodic {
            Some(flag) => flag,
            None => {
                if geom_scale == 0.0 {
                    false
                } else if curve_is_periodic_relative(curve, geom_scale, dom_width) {
                    true
                } else {
                    let pa = curve.eval(dom_a)?;
                    let pb = curve.eval(dom_b)?;
                    let close_tol = 1e-12 * geom_scale;
                    safe_dist(&pa, &pb) <= close_tol
                }
            }
        };

        let mut spans = Vec::new();
        for i in p..num_ctrlpts {
            let a = knots[i];
            let b = knots[i + 1];
            if b > a {
                spans.push((a, b));
            }
        }

        if !need_global_samples {
            return Ok(Self {
                curve,
                prepared,
                options,
                eff_point_tol,
                geom_scale,
                dom_a,
                dom_b,
                dom_width,
                is_closed,
                spans,
                span_aabbs: Vec::new(),
                samples_per_span: 0,
                sample_params: Vec::new(),
                sample_points: Vec::new(),
                sample_tangents: Vec::new(),
            });
        }

        let span_aabbs = build_span_aabbs(curve, &spans)?;
        let samples_per_span = if options.samples_per_span > 0 {
            options.samples_per_span.max(2)
        } else if p == 1 {
            2
        } else {
            let min_turn_cos = control_polygon_min_turn_cos(curve);
            let turn_floor = if min_turn_cos < 0.0 {
                24
            } else if min_turn_cos < 0.5 {
                16
            } else {
                8
            };
            let base_samples = (2 * p + 1).max(turn_floor);
            let extra = match curve.weights() {
                Some(ws) => {
                    let mut w_min = f64::INFINITY;
                    let mut w_max = 0.0_f64;
                    for &w in ws {
                        if w < w_min {
                            w_min = w;
                        }
                        if w > w_max {
                            w_max = w;
                        }
                    }
                    let ratio = if w_min > 0.0 {
                        w_max / w_min
                    } else {
                        f64::INFINITY
                    };
                    if ratio > 4.0 {
                        (ratio.log2().ceil() as usize).saturating_mul(2)
                    } else {
                        0
                    }
                }
                None => 0,
            };
            base_samples.saturating_add(extra).min(64)
        };

        let dim = curve.dim();
        let total_samples = spans.len() * samples_per_span;
        let mut sample_params = Vec::with_capacity(total_samples);
        let mut sample_points = vec![0.0_f64; total_samples * dim];
        let mut sample_tangents = vec![0.0_f64; total_samples * dim];
        let denom = (samples_per_span - 1) as f64;
        if let Some(ref prep) = prepared {
            let mut ders1 = vec![0.0_f64; 2 * dim];
            for (s_idx, &(a, b)) in spans.iter().enumerate() {
                let base = s_idx * samples_per_span;
                for j in 0..samples_per_span {
                    let (u, t) = if j == 0 {
                        (a, 0.0)
                    } else if j + 1 == samples_per_span {
                        (b, 1.0)
                    } else {
                        let frac = j as f64 / denom;
                        (safe_lerp(a, b, frac), frac)
                    };
                    sample_params.push(u);
                    prep.eval_ders_in_segment_into(s_idx, u, t, 1, &mut ders1)?;
                    let off = (base + j) * dim;
                    sample_points[off..off + dim].copy_from_slice(&ders1[0..dim]);
                    sample_tangents[off..off + dim].copy_from_slice(&ders1[dim..2 * dim]);
                }
            }
        } else {
            let mut scratch = curve.new_ders_scratch(1)?;
            for (s_idx, &(a, b)) in spans.iter().enumerate() {
                let base = s_idx * samples_per_span;
                for j in 0..samples_per_span {
                    let u = if j == 0 {
                        a
                    } else if j + 1 == samples_per_span {
                        b
                    } else {
                        safe_lerp(a, b, j as f64 / denom)
                    };
                    sample_params.push(u);
                    let side = if j + 1 == samples_per_span {
                        Side::Left
                    } else {
                        Side::Right
                    };
                    let _scale_h =
                        curve.eval_ders_rescaled_side_into_with_scratch(u, 1, side, &mut scratch)?;
                    let off = (base + j) * dim;
                    sample_points[off..off + dim].copy_from_slice(&scratch.out_buf[0..dim]);
                    sample_tangents[off..off + dim].copy_from_slice(&scratch.out_buf[dim..2 * dim]);
                }
            }
        }

        Ok(Self {
            curve,
            prepared,
            options,
            eff_point_tol,
            geom_scale,
            dom_a,
            dom_b,
            dom_width,
            is_closed,
            spans,
            span_aabbs,
            samples_per_span,
            sample_params,
            sample_points,
            sample_tangents,
        })
    }

    #[inline]
    pub(super) fn wrap_or_clamp(&self, u: f64) -> f64 {
        if self.is_closed {
            let period = self.dom_b - self.dom_a;
            if period.is_finite() && period > 0.0 {
                let shifted = (u - self.dom_a).rem_euclid(period);
                let wrapped = self.dom_a + shifted;
                if wrapped >= self.dom_b {
                    self.dom_a
                } else {
                    wrapped
                }
            } else {
                u.clamp(self.dom_a, self.dom_b)
            }
        } else {
            u.clamp(self.dom_a, self.dom_b)
        }
    }

    #[inline]
    pub(super) fn find_span_interval(&self, u: f64) -> (f64, f64) {
        let idx = self
            .spans
            .partition_point(|&(_a, b)| b <= u)
            .min(self.spans.len() - 1);
        self.spans[idx]
    }
}

#[inline]
pub(super) fn eval_point_ders(
    cache: &CurveProjectionCache<'_>,
    u: f64,
    side: Side,
    target: &[f64],
    ws: &mut QueryScratch,
) -> Result<PointEval, NurbsError> {
    let dim = cache.curve.dim();
    let (scale_h, ders): (f64, &[f64]) = match &cache.prepared {
        Some(prep) => {
            prep.eval_ders_side_into(u, 2, side, &mut ws.ders_buf, &mut ws.seg_hint)?;
            (1.0, &ws.ders_buf)
        }
        None => {
            let sh = cache
                .curve
                .eval_ders_rescaled_side_into_with_scratch(u, 2, side, &mut ws.ders_scratch)?;
            (sh, &ws.ders_scratch.out_buf[..3 * dim])
        }
    };
    let c0 = &ders[0..dim];
    let c1 = &ders[dim..2 * dim];
    let c2 = &ders[2 * dim..3 * dim];

    let dist_opt = safe_unit_diff(c0, target, &mut ws.unit_diff_buf);
    let c1_opt = safe_unit_vec(c1, &mut ws.unit_t_buf);
    let c2_opt = safe_unit_vec(c2, &mut ws.unit_a_buf);

    let dist = dist_opt.unwrap_or_else(|| safe_dist(c0, target));
    let Some(c1_norm) = c1_opt else {
        if c1.iter().all(|x| x.is_finite()) {
            return Ok(PointEval {
                dist,
                c1_norm: 0.0,
                cos_err: if dist == 0.0 { 0.0 } else { 1.0 },
                f: 0.0,
                df: 0.0,
                scale_h,
            });
        }
        let nonfinite_norm = if c1.iter().any(|x| x.is_nan()) {
            f64::NAN
        } else {
            f64::INFINITY
        };
        return Ok(PointEval {
            dist,
            c1_norm: nonfinite_norm,
            cos_err: 1.0,
            f: f64::NAN,
            df: f64::NAN,
            scale_h,
        });
    };
    if dist == 0.0 || !dist.is_finite() {
        return Ok(PointEval {
            dist,
            c1_norm,
            cos_err: 0.0,
            f: 0.0,
            df: 1.0,
            scale_h,
        });
    }

    let cos_signed = dot(&ws.unit_t_buf, &ws.unit_diff_buf);
    let r_d = dist / c1_norm;
    let f = cos_signed * r_d;
    let df = if let Some(c2_norm) = c2_opt {
        let curvature_term = dot(&ws.unit_a_buf, &ws.unit_diff_buf) * ((c2_norm / c1_norm) * r_d);
        if curvature_term.is_finite() {
            1.0 + curvature_term
        } else {
            1.0
        }
    } else {
        1.0
    };

    Ok(PointEval {
        dist,
        c1_norm,
        cos_err: cos_signed.abs(),
        f,
        df,
        scale_h,
    })
}

#[inline]
pub(super) fn side_in_span(u: f64, span_a: f64, span_b: f64) -> Side {
    if u >= span_b && span_b > span_a {
        Side::Left
    } else {
        Side::Right
    }
}

#[inline]
pub(super) fn is_stationary_minimum(ev: &PointEval, cache: &CurveProjectionCache<'_>) -> bool {
    if !ev.dist.is_finite() || !ev.c1_norm.is_finite() {
        return false;
    }
    if ev.dist <= cache.eff_point_tol {
        return true;
    }
    if ev.c1_norm == 0.0 {
        return false;
    }
    let cos_ok = ev.cos_err <= cache.options.cosine_tol;
    let curvature_ok = ev.df >= -1e-12;
    cos_ok && curvature_ok
}

pub(super) fn collect_and_sort_span_candidates(
    cache: &CurveProjectionCache<'_>,
    target: &[f64],
    ws: &mut QueryScratch,
) -> (f64, f64, Side) {
    let dim = cache.curve.dim();
    let num_spans = cache.spans.len();
    let m = cache.samples_per_span;

    for s in 0..num_spans {
        ws.span_aabb_dists[s] = cache.span_aabbs[s].distance_unchecked(target);
        ws.span_order[s] = s;
    }
    ws.span_order
        .sort_by(|&a, &b| ws.span_aabb_dists[a].total_cmp(&ws.span_aabb_dists[b]));

    let mut best_sample_dist = f64::INFINITY;
    let mut best_sample_u = cache.dom_a;
    let mut best_sample_side = Side::Right;
    ws.candidates.clear();

    for &s in ws.span_order.iter() {
        let prune_limit = best_sample_dist * (1.0 + 1e-12);
        if ws.span_aabb_dists[s] > prune_limit {
            break;
        }
        let base = s * m;
        for j in 0..m {
            let pt_off = (base + j) * dim;
            let pt = &cache.sample_points[pt_off..pt_off + dim];
            let tan = &cache.sample_tangents[pt_off..pt_off + dim];
            let dist_opt = safe_unit_diff(pt, target, &mut ws.unit_diff_buf);
            let d = dist_opt.unwrap_or_else(|| safe_dist(pt, target));
            let f_val = if dist_opt.is_some() {
                if safe_unit_vec(tan, &mut ws.unit_t_buf).is_some() {
                    dot(&ws.unit_t_buf, &ws.unit_diff_buf)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            ws.sample_dists[j] = d;
            ws.sample_f[j] = f_val;
            let u_j = cache.sample_params[base + j];
            if d < best_sample_dist || (d == best_sample_dist && u_j < best_sample_u) {
                best_sample_dist = d;
                best_sample_u = u_j;
                best_sample_side = if j + 1 == m {
                    Side::Left
                } else {
                    Side::Right
                };
            }
        }

        for j in 0..(m - 1) {
            let sign_change = ws.sample_f[j] < 0.0 && ws.sample_f[j + 1] > 0.0;
            let mut sharp_turn = false;
            if !sign_change && ws.sample_dists[j].min(ws.sample_dists[j + 1]) <= 2.0 * best_sample_dist {
                let t0 = &cache.sample_tangents[(base + j) * dim..(base + j + 1) * dim];
                let t1 = &cache.sample_tangents[(base + j + 1) * dim..(base + j + 2) * dim];
                if safe_unit_vec(t0, &mut ws.unit_t_buf).is_some()
                    && safe_unit_vec(t1, &mut ws.unit_a_buf).is_some()
                    && dot(&ws.unit_t_buf, &ws.unit_a_buf) < 0.5
                {
                    sharp_turn = true;
                }
            }
            if sign_change || sharp_turn {
                let u0_idx = if ws.sample_dists[j] <= ws.sample_dists[j + 1] {
                    j
                } else {
                    j + 1
                };
                ws.candidates.push(SpanCandidate {
                    dist: ws.sample_dists[j].min(ws.sample_dists[j + 1]),
                    param_key: safe_midpoint(
                        cache.sample_params[base + j],
                        cache.sample_params[base + j + 1],
                    ),
                    span_idx: s,
                    win_l_idx: j,
                    win_r_idx: j + 1,
                    u0_idx,
                    is_boundary: false,
                });
            }
        }

        for j in 0..m {
            let eps_j = 16.0 * f64::EPSILON * ws.sample_dists[j];
            if j == 0 {
                if ws.sample_f[0] >= 0.0 && ws.sample_dists[0] <= ws.sample_dists[1] + eps_j {
                    ws.candidates.push(SpanCandidate {
                        dist: ws.sample_dists[0],
                        param_key: cache.sample_params[base],
                        span_idx: s,
                        win_l_idx: 0,
                        win_r_idx: 1,
                        u0_idx: 0,
                        is_boundary: true,
                    });
                }
            } else if j + 1 == m {
                if ws.sample_f[j] <= 0.0 && ws.sample_dists[j] <= ws.sample_dists[j - 1] + eps_j {
                    ws.candidates.push(SpanCandidate {
                        dist: ws.sample_dists[j],
                        param_key: cache.sample_params[base + j],
                        span_idx: s,
                        win_l_idx: j - 1,
                        win_r_idx: j,
                        u0_idx: j,
                        is_boundary: true,
                    });
                }
            } else {
                let covered_left = ws.sample_f[j - 1] < 0.0 && ws.sample_f[j] > 0.0;
                let covered_right = ws.sample_f[j] < 0.0 && ws.sample_f[j + 1] > 0.0;
                if !covered_left
                    && !covered_right
                    && ws.sample_dists[j] <= ws.sample_dists[j - 1]
                    && ws.sample_dists[j] <= ws.sample_dists[j + 1]
                {
                    ws.candidates.push(SpanCandidate {
                        dist: ws.sample_dists[j],
                        param_key: cache.sample_params[base + j],
                        span_idx: s,
                        win_l_idx: j - 1,
                        win_r_idx: j + 1,
                        u0_idx: j,
                        is_boundary: false,
                    });
                }
            }
        }
    }

    let min_tie_cutoff = best_sample_dist + 16.0 * f64::EPSILON * best_sample_dist;
    ws.candidates.sort_by(|a, b| {
        let a_min = a.dist <= min_tie_cutoff;
        let b_min = b.dist <= min_tie_cutoff;
        b_min.cmp(&a_min).then_with(|| {
            if a_min {
                a.param_key.total_cmp(&b.param_key)
            } else {
                a.dist
                    .total_cmp(&b.dist)
                    .then_with(|| a.param_key.total_cmp(&b.param_key))
            }
        })
    });

    (best_sample_dist, best_sample_u, best_sample_side)
}
