use super::aabb::{build_span_aabbs, Aabb};
use super::ProjectionOptions;
use crate::basis::Side;
use crate::curve::{CurveDersScratch, NurbsCurve, PreparedCurve};
use crate::error::NurbsError;
use crate::param::dist_sq;

pub(super) struct CurveProjectionCache<'a> {
    pub(super) curve: &'a NurbsCurve,
    pub(super) prepared: Option<PreparedCurve>,
    pub(super) options: ProjectionOptions,
    pub(super) dom_a: f64,
    pub(super) dom_b: f64,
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
    pub(super) dist_sq: f64,
    pub(super) dist: f64,
    pub(super) c1_norm_sq: f64,
    pub(super) c1_norm: f64,
    pub(super) f: f64,
    pub(super) df: f64,
}

#[derive(Clone, Copy)]
pub(super) struct SpanCandidate {
    pub(super) dist_sq: f64,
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
        options: ProjectionOptions,
        need_global_samples: bool,
        build_prepared: bool,
    ) -> Result<Self, NurbsError> {
        validate_options(&options)?;
        let (dom_a, dom_b) = curve.domain();
        let p = curve.degree();
        let num_ctrlpts = curve.num_ctrlpts();
        let knots = curve.knots();

        let prepared = if need_global_samples || build_prepared {
            PreparedCurve::try_build(curve, 2)
        } else {
            None
        };

        let is_closed = match options.periodic {
            Some(flag) => flag,
            None => {
                if curve.is_periodic(1e-12) {
                    true
                } else {
                    let pa = curve.eval(dom_a)?;
                    let pb = curve.eval(dom_b)?;
                    let close_tol = options.point_tol.max(1e-12);
                    dist_sq(&pa, &pb) <= close_tol * close_tol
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
                dom_a,
                dom_b,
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
            let base_samples = (2 * p + 1).max(8);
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
                    let ratio = w_max / w_min.max(f64::MIN_POSITIVE);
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
        let mut ders1 = vec![0.0_f64; 2 * dim];
        let denom = (samples_per_span - 1) as f64;
        if let Some(ref prep) = prepared {
            for (s_idx, &(a, b)) in spans.iter().enumerate() {
                let base = s_idx * samples_per_span;
                for j in 0..samples_per_span {
                    let (u, t) = if j == 0 {
                        (a, 0.0)
                    } else if j + 1 == samples_per_span {
                        (b, 1.0)
                    } else {
                        let frac = j as f64 / denom;
                        (a + (b - a) * frac, frac)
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
                        a + (b - a) * (j as f64 / denom)
                    };
                    sample_params.push(u);
                    let side = if j + 1 == samples_per_span {
                        Side::Left
                    } else {
                        Side::Right
                    };
                    curve.eval_ders_side_with_scratch(u, 1, side, &mut ders1, &mut scratch)?;
                    let off = (base + j) * dim;
                    sample_points[off..off + dim].copy_from_slice(&ders1[0..dim]);
                    sample_tangents[off..off + dim].copy_from_slice(&ders1[dim..2 * dim]);
                }
            }
        }

        Ok(Self {
            curve,
            prepared,
            options,
            dom_a,
            dom_b,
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
    scratch: &mut CurveDersScratch,
    seg_hint: &mut usize,
    ders_buf: &mut [f64],
) -> Result<PointEval, NurbsError> {
    match &cache.prepared {
        Some(prep) => prep.eval_ders_side_into(u, 2, side, ders_buf, seg_hint)?,
        None => cache
            .curve
            .eval_ders_side_with_scratch(u, 2, side, ders_buf, scratch)?,
    }
    let dim = cache.curve.dim();
    let c0 = &ders_buf[0..dim];
    let c1 = &ders_buf[dim..2 * dim];
    let c2 = &ders_buf[2 * dim..3 * dim];

    let mut d_sq = 0.0_f64;
    let mut c1_norm_sq = 0.0_f64;
    let mut f = 0.0_f64;
    let mut c2_dot_d = 0.0_f64;

    for d in 0..dim {
        let diff = c0[d] - target[d];
        let v1 = c1[d];
        let v2 = c2[d];
        d_sq += diff * diff;
        c1_norm_sq += v1 * v1;
        f += v1 * diff;
        c2_dot_d += v2 * diff;
    }

    Ok(PointEval {
        dist_sq: d_sq,
        dist: d_sq.sqrt(),
        c1_norm_sq,
        c1_norm: c1_norm_sq.sqrt(),
        f,
        df: c2_dot_d + c1_norm_sq,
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
pub(super) fn is_stationary_minimum(ev: &PointEval, options: &ProjectionOptions) -> bool {
    if ev.dist <= options.point_tol {
        return true;
    }
    if ev.c1_norm == 0.0 {
        return false;
    }
    let cos_ok = ev.f.abs() <= options.cosine_tol * ev.c1_norm * ev.dist;
    let curvature_ok = ev.df >= -1e-12 * ev.c1_norm_sq.max(1.0);
    cos_ok && curvature_ok
}

pub(super) fn collect_and_sort_span_candidates(
    cache: &CurveProjectionCache<'_>,
    target: &[f64],
    ws: &mut QueryScratch,
) -> (f64, f64) {
    let dim = cache.curve.dim();
    let num_spans = cache.spans.len();
    let m = cache.samples_per_span;

    for s in 0..num_spans {
        ws.span_aabb_dists[s] = cache.span_aabbs[s].distance_sq_unchecked(target);
        ws.span_order[s] = s;
    }
    ws.span_order
        .sort_by(|&a, &b| ws.span_aabb_dists[a].total_cmp(&ws.span_aabb_dists[b]));

    let mut best_sample_dist_sq = f64::INFINITY;
    let mut best_sample_u = cache.dom_a;
    ws.candidates.clear();

    for &s in ws.span_order.iter() {
        let prune_limit = best_sample_dist_sq * (1.0 + 1e-12) + 1e-24;
        if ws.span_aabb_dists[s] > prune_limit {
            break;
        }
        let base = s * m;
        for j in 0..m {
            let pt_off = (base + j) * dim;
            let pt = &cache.sample_points[pt_off..pt_off + dim];
            let tan = &cache.sample_tangents[pt_off..pt_off + dim];
            let mut d_sq = 0.0_f64;
            let mut f_val = 0.0_f64;
            for d in 0..dim {
                let diff = pt[d] - target[d];
                d_sq += diff * diff;
                f_val += tan[d] * diff;
            }
            ws.sample_dists[j] = d_sq;
            ws.sample_f[j] = f_val;
            let u_j = cache.sample_params[base + j];
            if d_sq < best_sample_dist_sq || (d_sq == best_sample_dist_sq && u_j < best_sample_u) {
                best_sample_dist_sq = d_sq;
                best_sample_u = u_j;
            }
        }

        for j in 0..(m - 1) {
            if ws.sample_f[j] < 0.0 && ws.sample_f[j + 1] > 0.0 {
                let u0_idx = if ws.sample_dists[j] <= ws.sample_dists[j + 1] {
                    j
                } else {
                    j + 1
                };
                ws.candidates.push(SpanCandidate {
                    dist_sq: ws.sample_dists[j].min(ws.sample_dists[j + 1]),
                    param_key: 0.5
                        * (cache.sample_params[base + j] + cache.sample_params[base + j + 1]),
                    span_idx: s,
                    win_l_idx: j,
                    win_r_idx: j + 1,
                    u0_idx,
                    is_boundary: false,
                });
            }
        }

        for j in 0..m {
            let eps_j = 16.0 * f64::EPSILON * ws.sample_dists[j].max(1.0);
            if j == 0 {
                if ws.sample_f[0] >= 0.0 && ws.sample_dists[0] <= ws.sample_dists[1] + eps_j {
                    ws.candidates.push(SpanCandidate {
                        dist_sq: ws.sample_dists[0],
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
                        dist_sq: ws.sample_dists[j],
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
                        dist_sq: ws.sample_dists[j],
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

    let min_tie_cutoff = best_sample_dist_sq + 16.0 * f64::EPSILON * best_sample_dist_sq.max(1.0);
    ws.candidates.sort_by(|a, b| {
        let a_min = a.dist_sq <= min_tie_cutoff;
        let b_min = b.dist_sq <= min_tie_cutoff;
        b_min.cmp(&a_min).then_with(|| {
            if a_min {
                a.param_key.total_cmp(&b.param_key)
            } else {
                a.dist_sq
                    .total_cmp(&b.dist_sq)
                    .then_with(|| a.param_key.total_cmp(&b.param_key))
            }
        })
    });

    (best_sample_dist_sq, best_sample_u)
}
