use crate::basis::{find_span_unchecked, Side};
use crate::curve::{CurveDersScratch, NurbsCurve};
use crate::curve_ops::decompose_bezier_kernel;
use crate::error::NurbsError;
use crate::homog::lift_strided;
use crate::parallel::plan_parallel_chunk;
use crate::roots::safeguarded_newton_1d;
use rayon::prelude::*;

#[derive(Debug, Clone, PartialEq)]
pub struct Aabb {
    pub min: Vec<f64>,
    pub max: Vec<f64>,
}

impl Aabb {
    pub fn from_points(points: &[f64], dim: usize) -> Result<Self, NurbsError> {
        if dim == 0 {
            return Err(NurbsError::InvalidDimension { dim });
        }
        if points.is_empty() {
            return Err(NurbsError::EmptyControlPoints);
        }
        if points.len() % dim != 0 {
            return Err(NurbsError::ControlPointsShapeMismatch {
                dim,
                actual: points.len(),
            });
        }
        let mut min = vec![f64::INFINITY; dim];
        let mut max = vec![f64::NEG_INFINITY; dim];
        for (idx, &v) in points.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "aabb_points",
                    index: idx,
                    value: v,
                });
            }
            let d = idx % dim;
            if v < min[d] {
                min[d] = v;
            }
            if v > max[d] {
                max[d] = v;
            }
        }
        Ok(Self { min, max })
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.min.len()
    }

    pub fn distance_sq_to_point(&self, point: &[f64]) -> Result<f64, NurbsError> {
        let dim = self.min.len();
        if point.len() != dim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: dim,
                actual: point.len(),
            });
        }
        let mut sum = 0.0_f64;
        for (idx, &v) in point.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "query_point",
                    index: idx,
                    value: v,
                });
            }
            let delta = if v < self.min[idx] {
                self.min[idx] - v
            } else if v > self.max[idx] {
                v - self.max[idx]
            } else {
                0.0
            };
            sum += delta * delta;
        }
        Ok(sum)
    }

    pub fn distance_to_point(&self, point: &[f64]) -> Result<f64, NurbsError> {
        Ok(self.distance_sq_to_point(point)?.sqrt())
    }

    pub fn contains_point(&self, point: &[f64]) -> Result<bool, NurbsError> {
        let dim = self.min.len();
        if point.len() != dim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: dim,
                actual: point.len(),
            });
        }
        for (idx, &v) in point.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "query_point",
                    index: idx,
                    value: v,
                });
            }
            if v < self.min[idx] || v > self.max[idx] {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn intersects(&self, other: &Aabb) -> Result<bool, NurbsError> {
        let dim = self.min.len();
        if other.min.len() != dim || other.max.len() != dim {
            return Err(NurbsError::InvalidDimension {
                dim: other.min.len(),
            });
        }
        for d in 0..dim {
            if self.max[d] < other.min[d] || other.max[d] < self.min[d] {
                return Ok(false);
            }
        }
        Ok(true)
    }

    #[inline]
    fn distance_sq_unchecked(&self, point: &[f64]) -> f64 {
        let mut sum = 0.0_f64;
        for ((&lo, &hi), &v) in self.min.iter().zip(self.max.iter()).zip(point.iter()) {
            let delta = if v < lo {
                lo - v
            } else if v > hi {
                v - hi
            } else {
                0.0
            };
            sum += delta * delta;
        }
        sum
    }
}

pub fn hull_aabb(curve: &NurbsCurve) -> Aabb {
    let dim = curve.dim();
    let mut min = vec![f64::INFINITY; dim];
    let mut max = vec![f64::NEG_INFINITY; dim];
    for pt in curve.ctrlpts().chunks_exact(dim) {
        for d in 0..dim {
            let v = pt[d];
            if v < min[d] {
                min[d] = v;
            }
            if v > max[d] {
                max[d] = v;
            }
        }
    }
    Aabb { min, max }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectionOptions {
    pub point_tol: f64,
    pub cosine_tol: f64,
    pub max_iter: usize,
    pub samples_per_span: usize,
    pub top_k: usize,
    pub periodic: Option<bool>,
}

impl Default for ProjectionOptions {
    fn default() -> Self {
        Self {
            point_tol: 1e-12,
            cosine_tol: 1e-12,
            max_iter: 64,
            samples_per_span: 0,
            top_k: 4,
            periodic: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProjectionResult {
    pub u: f64,
    pub point: Vec<f64>,
    pub distance: f64,
    pub iterations: usize,
    pub converged: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BatchProjection {
    pub params: Vec<f64>,
    pub points: Vec<f64>,
    pub distances: Vec<f64>,
    pub iterations: Vec<usize>,
    pub converged: Vec<bool>,
}

struct CurveProjectionCache<'a> {
    curve: &'a NurbsCurve,
    options: ProjectionOptions,
    dom_a: f64,
    dom_b: f64,
    is_closed: bool,
    spans: Vec<(f64, f64)>,
    span_aabbs: Vec<Aabb>,
    samples_per_span: usize,
    sample_params: Vec<f64>,
    sample_points: Vec<f64>,
    sample_tangents: Vec<f64>,
}

#[derive(Clone, Copy)]
struct PointEval {
    dist_sq: f64,
    dist: f64,
    c1_norm_sq: f64,
    c1_norm: f64,
    f: f64,
    df: f64,
}

#[derive(Clone, Copy)]
struct LocalResult {
    u: f64,
    dist_sq: f64,
    iterations: usize,
    converged: bool,
}

fn validate_options(options: &ProjectionOptions) -> Result<(), NurbsError> {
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

fn validate_point(point: &[f64], dim: usize) -> Result<(), NurbsError> {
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

#[inline]
fn dist_sq_slices(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&va, &vb)| {
            let d = va - vb;
            d * d
        })
        .sum()
}

fn build_span_aabbs(curve: &NurbsCurve, spans: &[(f64, f64)]) -> Result<Vec<Aabb>, NurbsError> {
    let dim = curve.dim();
    let p = curve.degree();
    let knots = curve.knots();
    let n = curve.num_ctrlpts() - 1;

    if curve.is_clamped() && spans.len() > 1 {
        let segments = if let Some(weights) = curve.weights() {
            let ncomp = dim + 1;
            let mut pw = vec![0.0_f64; curve.num_ctrlpts() * ncomp];
            lift_strided(curve.ctrlpts(), weights, dim, &mut pw)?;
            decompose_bezier_kernel(&pw, ncomp, knots, p)?
        } else {
            decompose_bezier_kernel(curve.ctrlpts(), dim, knots, p)?
        };

        if segments.len() == spans.len() {
            let mut aabbs = Vec::with_capacity(segments.len());
            let rational = curve.is_rational();
            let ncomp = dim + usize::from(rational);
            for seg in segments {
                let mut min = vec![f64::INFINITY; dim];
                let mut max = vec![f64::NEG_INFINITY; dim];
                for chunk in seg.pw.chunks_exact(ncomp) {
                    let inv_w = if rational { 1.0 / chunk[dim] } else { 1.0 };
                    for d in 0..dim {
                        let v = chunk[d] * inv_w;
                        if v < min[d] {
                            min[d] = v;
                        }
                        if v > max[d] {
                            max[d] = v;
                        }
                    }
                }
                aabbs.push(Aabb { min, max });
            }
            return Ok(aabbs);
        }
    }

    let ctrlpts = curve.ctrlpts();
    let mut aabbs = Vec::with_capacity(spans.len());
    for &(u_a, _u_b) in spans {
        let span = find_span_unchecked(n, p, u_a, knots);
        let start = span - p;
        let mut min = vec![f64::INFINITY; dim];
        let mut max = vec![f64::NEG_INFINITY; dim];
        for i in start..=span {
            let pt = &ctrlpts[i * dim..(i + 1) * dim];
            for d in 0..dim {
                let v = pt[d];
                if v < min[d] {
                    min[d] = v;
                }
                if v > max[d] {
                    max[d] = v;
                }
            }
        }
        aabbs.push(Aabb { min, max });
    }
    Ok(aabbs)
}

impl<'a> CurveProjectionCache<'a> {
    fn new(
        curve: &'a NurbsCurve,
        options: ProjectionOptions,
        need_global_samples: bool,
    ) -> Result<Self, NurbsError> {
        validate_options(&options)?;
        let (dom_a, dom_b) = curve.domain();
        let p = curve.degree();
        let num_ctrlpts = curve.num_ctrlpts();
        let knots = curve.knots();

        let is_closed = match options.periodic {
            Some(flag) => flag,
            None => {
                if curve.is_periodic(1e-12) {
                    true
                } else {
                    let pa = curve.eval(dom_a)?;
                    let pb = curve.eval(dom_b)?;
                    let close_tol = options.point_tol.max(1e-12);
                    dist_sq_slices(&pa, &pb) <= close_tol * close_tol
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
        let mut scratch = curve.new_ders_scratch(1)?;
        let mut ders1 = vec![0.0_f64; 2 * dim];
        let denom = (samples_per_span - 1) as f64;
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

        Ok(Self {
            curve,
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
    fn wrap_or_clamp(&self, u: f64) -> f64 {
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
    fn find_span_interval(&self, u: f64) -> (f64, f64) {
        let idx = self
            .spans
            .partition_point(|&(_a, b)| b <= u)
            .min(self.spans.len() - 1);
        self.spans[idx]
    }
}

#[inline]
fn eval_point_ders(
    curve: &NurbsCurve,
    u: f64,
    side: Side,
    target: &[f64],
    scratch: &mut CurveDersScratch,
    ders_buf: &mut [f64],
) -> Result<PointEval, NurbsError> {
    curve.eval_ders_side_with_scratch(u, 2, side, ders_buf, scratch)?;
    let dim = curve.dim();
    let c0 = &ders_buf[0..dim];
    let c1 = &ders_buf[dim..2 * dim];
    let c2 = &ders_buf[2 * dim..3 * dim];

    let mut dist_sq = 0.0_f64;
    let mut c1_norm_sq = 0.0_f64;
    let mut f = 0.0_f64;
    let mut c2_dot_d = 0.0_f64;

    for d in 0..dim {
        let diff = c0[d] - target[d];
        let v1 = c1[d];
        let v2 = c2[d];
        dist_sq += diff * diff;
        c1_norm_sq += v1 * v1;
        f += v1 * diff;
        c2_dot_d += v2 * diff;
    }

    Ok(PointEval {
        dist_sq,
        dist: dist_sq.sqrt(),
        c1_norm_sq,
        c1_norm: c1_norm_sq.sqrt(),
        f,
        df: c2_dot_d + c1_norm_sq,
    })
}

#[inline]
fn side_in_span(u: f64, span_a: f64, span_b: f64) -> Side {
    if u >= span_b && span_b > span_a {
        Side::Left
    } else {
        Side::Right
    }
}

#[inline]
fn is_stationary_minimum(ev: &PointEval, options: &ProjectionOptions) -> bool {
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

#[allow(clippy::too_many_arguments)]
fn refine_bracket_in_span(
    curve: &NurbsCurve,
    span_a: f64,
    span_b: f64,
    lo: f64,
    hi: f64,
    x0: f64,
    target: &[f64],
    options: &ProjectionOptions,
    scratch: &mut CurveDersScratch,
    ders_buf: &mut [f64],
) -> Result<LocalResult, NurbsError> {
    let tol_x = 1e-13 * (span_b - span_a).max(1e-15);
    let root = safeguarded_newton_1d(
        |u| {
            let u_clamped = u.clamp(span_a, span_b);
            let side = side_in_span(u_clamped, span_a, span_b);
            let ev = eval_point_ders(curve, u_clamped, side, target, scratch, ders_buf)?;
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
        curve,
        u_r,
        side_in_span(u_r, span_a, span_b),
        target,
        scratch,
        ders_buf,
    )?;
    let ev_lo = eval_point_ders(
        curve,
        lo,
        side_in_span(lo, span_a, span_b),
        target,
        scratch,
        ders_buf,
    )?;
    let ev_hi = eval_point_ders(
        curve,
        hi,
        side_in_span(hi, span_a, span_b),
        target,
        scratch,
        ders_buf,
    )?;

    let mut best_u = u_r;
    let mut best_ev = ev_r;
    let mut picked_root = true;
    let tie_eps = 16.0 * f64::EPSILON * best_ev.dist_sq.max(1.0);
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

#[derive(Clone, Copy)]
struct SpanCandidate {
    dist_sq: f64,
    param_key: f64,
    span_idx: usize,
    win_l_idx: usize,
    win_r_idx: usize,
    u0_idx: usize,
    is_boundary: bool,
}

struct QueryScratch {
    ders_scratch: CurveDersScratch,
    ders_buf: Vec<f64>,
    span_aabb_dists: Vec<f64>,
    span_order: Vec<usize>,
    sample_dists: Vec<f64>,
    sample_f: Vec<f64>,
    candidates: Vec<SpanCandidate>,
}

impl QueryScratch {
    fn new(cache: &CurveProjectionCache<'_>) -> Result<Self, NurbsError> {
        let dim = cache.curve.dim();
        Ok(Self {
            ders_scratch: cache.curve.new_ders_scratch(2)?,
            ders_buf: vec![0.0_f64; 3 * dim],
            span_aabb_dists: vec![0.0_f64; cache.spans.len()],
            span_order: (0..cache.spans.len()).collect(),
            sample_dists: vec![0.0_f64; cache.samples_per_span],
            sample_f: vec![0.0_f64; cache.samples_per_span],
            candidates: Vec::new(),
        })
    }
}

#[derive(Clone, Copy)]
struct RefineDomain {
    bound_a: f64,
    bound_b: f64,
    single_span: bool,
    allow_wrap: bool,
}

fn refine_damped_newton(
    cache: &CurveProjectionCache<'_>,
    domain: RefineDomain,
    u_init: f64,
    target: &[f64],
    scratch: &mut CurveDersScratch,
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
                   buf_in: &mut [f64]|
     -> Result<(PointEval, Option<PointEval>), NurbsError> {
        if domain.single_span {
            let side = side_in_span(param, domain.bound_a, domain.bound_b);
            return Ok((
                eval_point_ders(curve, param, side, target, scratch_in, buf_in)?,
                None,
            ));
        }
        if domain.allow_wrap && (param <= cache.dom_a || param >= cache.dom_b) {
            let ev_r =
                eval_point_ders(curve, cache.dom_a, Side::Right, target, scratch_in, buf_in)?;
            let ev_l = eval_point_ders(curve, cache.dom_b, Side::Left, target, scratch_in, buf_in)?;
            return Ok((ev_r, Some(ev_l)));
        }
        let side_r = if param >= cache.dom_b {
            Side::Left
        } else {
            Side::Right
        };
        let ev_r = eval_point_ders(curve, param, side_r, target, scratch_in, buf_in)?;
        let is_interior_knot = param > cache.dom_a
            && param < cache.dom_b
            && curve
                .knots()
                .binary_search_by(|k| k.total_cmp(&param))
                .is_ok();
        if is_interior_knot {
            let ev_l = eval_point_ders(curve, param, Side::Left, target, scratch_in, buf_in)?;
            Ok((ev_r, Some(ev_l)))
        } else {
            Ok((ev_r, None))
        }
    };

    let (mut ev, mut ev_left_opt) = eval_at(u, scratch, ders_buf)?;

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

        let mut step = if ev.df > 1e-14 * ev.c1_norm_sq.max(1.0) {
            -ev.f / ev.df
        } else if ev.f != 0.0 && ev.c1_norm_sq > 0.0 {
            -ev.f / ev.c1_norm_sq
        } else {
            let probe = 1e-4 * width;
            let u_plus = clamp_u(u + probe);
            let u_minus = clamp_u(u - probe);
            let (ev_p, _) = eval_at(u_plus, scratch, ders_buf)?;
            let (ev_m, _) = eval_at(u_minus, scratch, ders_buf)?;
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
            let (cand_ev, cand_ev_l) = eval_at(cand, scratch, ders_buf)?;

            if domain.single_span {
                let (lo, hi, f_lo, f_hi) = if cand < u {
                    (cand, u, cand_ev.f, ev.f)
                } else {
                    (u, cand, ev.f, cand_ev.f)
                };
                if hi > lo && f_lo < 0.0 && f_hi > 0.0 {
                    let mut br = refine_bracket_in_span(
                        curve,
                        domain.bound_a,
                        domain.bound_b,
                        lo,
                        hi,
                        cand,
                        target,
                        options,
                        scratch,
                        ders_buf,
                    )?;
                    br.iterations += iter + 1;
                    return Ok(br);
                }
            } else {
                let (sa, sb) = cache.find_span_interval(u);
                if cand_raw >= sa && cand_raw <= sb {
                    let ev_u_span = if u > sa && u < sb {
                        ev
                    } else {
                        eval_point_ders(
                            curve,
                            u,
                            side_in_span(u, sa, sb),
                            target,
                            scratch,
                            ders_buf,
                        )?
                    };
                    let ev_c_span = if cand > sa && cand < sb {
                        cand_ev
                    } else {
                        eval_point_ders(
                            curve,
                            cand,
                            side_in_span(cand, sa, sb),
                            target,
                            scratch,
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
                            curve, sa, sb, lo, hi, cand, target, options, scratch, ders_buf,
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
                        let (k_ev, k_ev_l) = eval_at(knot_u, scratch, ders_buf)?;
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

        if !accepted {
            return Ok(LocalResult {
                u,
                dist_sq: ev.dist_sq,
                iterations: iter + 1,
                converged: is_stationary_minimum(&ev, options),
            });
        }

        let step_dist = if domain.allow_wrap {
            (alpha * step).abs() * ev.c1_norm
        } else {
            (u_next - u).abs() * ev.c1_norm
        };
        u = u_next;
        ev = ev_next;
        ev_left_opt = ev_next_left;

        if step_dist <= options.point_tol && is_stationary_minimum(&ev, options) {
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
    ders_buf: &mut [f64],
) -> Result<LocalResult, NurbsError> {
    let (span_a, span_b) = cache.spans[cand.span_idx];
    let base = cand.span_idx * cache.samples_per_span;
    let u0 = cache.sample_params[base + cand.u0_idx];
    let win_l = cache.sample_params[base + cand.win_l_idx];
    let win_r = cache.sample_params[base + cand.win_r_idx];

    let ev_l = eval_point_ders(
        cache.curve,
        win_l,
        side_in_span(win_l, span_a, span_b),
        target,
        scratch,
        ders_buf,
    )?;
    let ev_r = eval_point_ders(
        cache.curve,
        win_r,
        side_in_span(win_r, span_a, span_b),
        target,
        scratch,
        ders_buf,
    )?;

    if win_r > win_l && ev_l.f < 0.0 && ev_r.f > 0.0 {
        return refine_bracket_in_span(
            cache.curve,
            span_a,
            span_b,
            win_l,
            win_r,
            u0,
            target,
            &cache.options,
            scratch,
            ders_buf,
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
        ders_buf,
    )?;
    let tie_eps = 16.0 * f64::EPSILON * res.dist_sq.max(1.0);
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
        let refined =
            refine_span_candidate(cache, cand, target, &mut ws.ders_scratch, &mut ws.ders_buf)?;
        let tie_tol = 16.0 * f64::EPSILON * best.dist_sq.max(1.0);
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
        curve.eval_ders_side_with_scratch(
            res.u,
            0,
            side,
            &mut ws.ders_buf[0..dim],
            &mut ws.ders_scratch,
        )?;
        params_out[i] = res.u;
        points_out[i * dim..(i + 1) * dim].copy_from_slice(&ws.ders_buf[0..dim]);
        distances_out[i] = dist_sq_slices(&ws.ders_buf[0..dim], target).sqrt();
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
    let cache = CurveProjectionCache::new(curve, opts, init_u.is_none())?;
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

    let cache = CurveProjectionCache::new(curve, opts, init_u.is_none())?;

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

    match plan_parallel_chunk(n_targets, work_per_item) {
        None => project_chunk(
            &cache,
            targets,
            init_u,
            &mut params,
            &mut points,
            &mut distances,
            &mut iterations,
            &mut converged,
        )?,
        Some(chunk_size) => {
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
        }
    }

    Ok(BatchProjection {
        params,
        points,
        distances,
        iterations,
        converged,
    })
}

impl NurbsCurve {
    pub fn hull_aabb(&self) -> Aabb {
        hull_aabb(self)
    }

    pub fn project_point(
        &self,
        target: &[f64],
        init_u: Option<f64>,
        options: Option<ProjectionOptions>,
    ) -> Result<ProjectionResult, NurbsError> {
        project_point(self, target, init_u, options)
    }

    pub fn project_points_batch(
        &self,
        targets: &[f64],
        init_u: Option<&[f64]>,
        options: Option<ProjectionOptions>,
    ) -> Result<BatchProjection, NurbsError> {
        project_points_batch(self, targets, init_u, options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::knot::generate_periodic;
    use std::f64::consts::FRAC_1_SQRT_2;

    fn full_circle_curve(radius: f64) -> NurbsCurve {
        let r = radius;
        let pts = [
            [r, 0.0],
            [r, r],
            [0.0, r],
            [-r, r],
            [-r, 0.0],
            [-r, -r],
            [0.0, -r],
            [r, -r],
            [r, 0.0],
        ];
        let knots = vec![
            0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
        ];
        let weights = vec![
            1.0,
            FRAC_1_SQRT_2,
            1.0,
            FRAC_1_SQRT_2,
            1.0,
            FRAC_1_SQRT_2,
            1.0,
            FRAC_1_SQRT_2,
            1.0,
        ];
        NurbsCurve::from_points(2, &pts, knots, Some(weights)).unwrap()
    }

    fn full_ellipse_curve(a: f64, b: f64) -> NurbsCurve {
        let pts = [
            [a, 0.0],
            [a, b],
            [0.0, b],
            [-a, b],
            [-a, 0.0],
            [-a, -b],
            [0.0, -b],
            [a, -b],
            [a, 0.0],
        ];
        let knots = vec![
            0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
        ];
        let weights = vec![
            1.0,
            FRAC_1_SQRT_2,
            1.0,
            FRAC_1_SQRT_2,
            1.0,
            FRAC_1_SQRT_2,
            1.0,
            FRAC_1_SQRT_2,
            1.0,
        ];
        NurbsCurve::from_points(2, &pts, knots, Some(weights)).unwrap()
    }

    fn parabola_curve() -> NurbsCurve {
        NurbsCurve::from_points(
            2,
            &[[-2.0, 4.0], [0.0, -4.0], [2.0, 4.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap()
    }

    #[test]
    fn test_hull_aabb_and_distance_queries() {
        let circle = full_circle_curve(2.5);
        let aabb = circle.hull_aabb();
        assert_eq!(aabb.min, vec![-2.5, -2.5]);
        assert_eq!(aabb.max, vec![2.5, 2.5]);
        assert!(aabb.contains_point(&[0.0, 0.0]).unwrap());
        assert!(!aabb.contains_point(&[3.0, 0.0]).unwrap());
        assert!((aabb.distance_to_point(&[5.5, 6.5]).unwrap() - 5.0).abs() < 1e-14);
        assert_eq!(aabb.distance_to_point(&[1.0, -1.0]).unwrap(), 0.0);

        let other = Aabb::from_points(&[2.5, 2.5, 4.0, 4.0], 2).unwrap();
        assert!(aabb.intersects(&other).unwrap());
        let disjoint = Aabb::from_points(&[3.0, 3.0, 4.0, 4.0], 2).unwrap();
        assert!(!aabb.intersects(&disjoint).unwrap());
    }

    #[test]
    fn test_project_point_inversion_circle_center_evolute_c0_kink_and_parabola() {
        let circle = full_circle_curve(2.0);
        for &u in &[0.0, 0.1, 0.25, 0.37, 0.5, 0.63, 0.88, 1.0] {
            let p = circle.eval(u).unwrap();
            let res = circle.project_point(&p, None, None).unwrap();
            assert!(res.converged);
            assert!(res.distance < 1e-12, "u={u}, dist={}", res.distance);
            let pt_err = dist_sq_slices(&res.point, &p).sqrt();
            assert!(pt_err < 1e-12);
        }

        let center_res = circle.project_point(&[0.0, 0.0], None, None).unwrap();
        assert!(center_res.converged);
        assert!((center_res.distance - 2.0).abs() < 1e-12);

        let ellipse = full_ellipse_curve(2.0, 1.0);
        let evolute_cusp = [1.5, 0.0];
        let ev_res = ellipse.project_point(&evolute_cusp, None, None).unwrap();
        assert!(ev_res.converged);
        assert!((ev_res.distance - 0.5).abs() < 1e-12);
        assert!((ev_res.point[0] - 2.0).abs() < 1e-6 && ev_res.point[1].abs() < 1e-6);

        let rotated_ellipse = ellipse
            .transform_affine(
                &[
                    30.0_f64.to_radians().cos(),
                    -30.0_f64.to_radians().sin(),
                    30.0_f64.to_radians().sin(),
                    30.0_f64.to_radians().cos(),
                ],
                &[0.0, 0.0],
            )
            .unwrap();
        let rot_cusp = [
            1.5 * 30.0_f64.to_radians().cos(),
            1.5 * 30.0_f64.to_radians().sin(),
        ];
        let rot_res = rotated_ellipse
            .project_point(&rot_cusp, None, None)
            .unwrap();
        assert!(rot_res.converged);
        assert!((rot_res.distance - 0.5).abs() < 1e-12);

        let c0_corner = NurbsCurve::from_points(
            2,
            &[[0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [1.5, 0.5], [2.0, 0.0]],
            vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap();
        let kink_res = c0_corner.project_point(&[1.0, 2.0], None, None).unwrap();
        assert!(kink_res.converged);
        assert!((kink_res.u - 0.5).abs() < 1e-12);
        assert!((kink_res.distance - 1.0).abs() < 1e-12);

        let end_res = c0_corner.project_point(&[-1.0, -1.0], None, None).unwrap();
        assert!(end_res.converged);
        assert!(end_res.u.abs() < 1e-12);
        assert!((end_res.distance - 2.0_f64.sqrt()).abs() < 1e-12);

        let parabola = parabola_curve();
        let beyond_res = parabola.project_point(&[0.0, 2.0], None, None).unwrap();
        assert!(beyond_res.converged);
        let expected_dist = 1.75_f64.sqrt();
        assert!((beyond_res.distance - expected_dist).abs() < 1e-12);
        assert!((beyond_res.point[0].abs() - 1.5_f64.sqrt()).abs() < 1e-10);
        assert!((beyond_res.point[1] - 1.5).abs() < 1e-10);

        let warm_from_max = parabola
            .project_point(&[0.01, 2.0], Some(0.5), None)
            .unwrap();
        assert!(warm_from_max.converged);
        assert!(warm_from_max.distance < 1.75_f64.sqrt());
    }

    #[test]
    fn test_periodic_wrap_constant_curve_and_batch_rayon_parity() {
        let p = 3usize;
        let base_pts = [
            [2.0, 0.0],
            [1.0, 1.8],
            [-1.2, 1.5],
            [-2.0, -0.4],
            [-0.5, -1.9],
            [1.4, -1.3],
        ];
        let mut wrapped = Vec::new();
        wrapped.extend_from_slice(&base_pts);
        wrapped.extend_from_slice(&base_pts[..p]);
        let knots = generate_periodic(p, wrapped.len()).unwrap();
        let periodic = NurbsCurve::from_points(p, &wrapped, knots, None).unwrap();
        let (a, b) = periodic.domain();
        let target_near_start = periodic.eval(a + 0.02 * (b - a)).unwrap();
        let warm_across_seam = periodic
            .project_point(&target_near_start, Some(b - 0.015 * (b - a)), None)
            .unwrap();
        assert!(warm_across_seam.converged);
        assert!(warm_across_seam.distance < 1e-11);

        let constant = NurbsCurve::from_points(
            2,
            &[[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap();
        let const_res = constant
            .project_point(&[4.0, 6.0, 3.0], None, None)
            .unwrap();
        assert!(const_res.converged);
        assert!((const_res.distance - 5.0).abs() < 1e-12);

        let crv3d = NurbsCurve::from_points(
            3,
            &[
                [0.0, 0.0, 0.0],
                [0.8, 2.2, 0.5],
                [1.9, -0.7, 1.4],
                [3.4, 2.5, 2.1],
                [4.8, 0.2, 1.0],
                [6.2, -1.3, 2.9],
            ],
            vec![0.0, 0.0, 0.0, 0.0, 0.3, 0.72, 1.0, 1.0, 1.0, 1.0],
            Some(vec![1.0, 0.75, 1.4, 0.85, 1.25, 1.0]),
        )
        .unwrap();

        let n = 128usize;
        let mut targets = Vec::with_capacity(n * 3);
        let mut inits = Vec::with_capacity(n);
        for i in 0..n {
            let u = i as f64 / (n - 1) as f64;
            let pt = crv3d.eval(u).unwrap();
            targets.push(pt[0] + 0.05 * (i as f64).sin());
            targets.push(pt[1] + 0.05 * (i as f64).cos());
            targets.push(pt[2] - 0.03 * (0.5 * i as f64).sin());
            inits.push((u + 0.015 * (i as f64).cos()).clamp(0.0, 1.0));
        }

        let pool_1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let pool_4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();

        let seq_cold = pool_1.install(|| crv3d.project_points_batch(&targets, None, None).unwrap());
        let par_cold = pool_4.install(|| crv3d.project_points_batch(&targets, None, None).unwrap());
        assert_eq!(seq_cold, par_cold);

        let seq_warm = pool_1.install(|| {
            crv3d
                .project_points_batch(&targets, Some(&inits), None)
                .unwrap()
        });
        let par_warm = pool_4.install(|| {
            crv3d
                .project_points_batch(&targets, Some(&inits), None)
                .unwrap()
        });
        assert_eq!(seq_warm, par_warm);

        for i in 0..n {
            assert!(par_cold.converged[i]);
            assert!(par_warm.converged[i]);
            assert!(
                (par_cold.distances[i] - par_warm.distances[i]).abs() < 1e-10,
                "i={i}: cold={} vs warm={}",
                par_cold.distances[i],
                par_warm.distances[i]
            );
        }
    }

    #[test]
    fn test_cusp_escape_polyline_empty_batch_and_validation_errors() {
        let cusp = NurbsCurve::from_points(
            3,
            &[[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [2.0, 1.0]],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap();
        let escaped = cusp.project_point(&[2.0, 1.0], Some(0.0), None).unwrap();
        assert!(escaped.converged);
        assert!(escaped.distance < 1e-11);
        assert!((escaped.u - 1.0).abs() < 1e-11);

        let poly = NurbsCurve::from_points(
            1,
            &[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]],
            vec![0.0, 0.0, 0.5, 1.0, 1.0],
            None,
        )
        .unwrap();
        let p_mid = poly.project_point(&[1.0, 0.5], None, None).unwrap();
        assert!(p_mid.converged);
        assert!((p_mid.u - 0.25).abs() < 1e-12);
        assert!((p_mid.distance - 0.5).abs() < 1e-12);

        let empty = poly.project_points_batch(&[], None, None).unwrap();
        assert!(empty.params.is_empty());
        assert!(empty.points.is_empty());

        assert!(matches!(
            poly.project_point(&[1.0], None, None),
            Err(NurbsError::OutputBufferMismatch { .. })
        ));
        assert!(matches!(
            poly.project_point(&[f64::NAN, 0.0], None, None),
            Err(NurbsError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            poly.project_point(&[0.0, 0.0], Some(f64::INFINITY), None),
            Err(NurbsError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            poly.project_points_batch(&[0.0, 0.0, 1.0], None, None),
            Err(NurbsError::ControlPointsShapeMismatch { .. })
        ));
        assert!(matches!(
            poly.project_points_batch(&[0.0, 0.0, 1.0, 1.0], Some(&[0.0]), None),
            Err(NurbsError::OutputBufferMismatch { .. })
        ));
        assert!(matches!(
            poly.project_point(
                &[0.0, 0.0],
                None,
                Some(ProjectionOptions {
                    point_tol: -1.0,
                    ..Default::default()
                })
            ),
            Err(NurbsError::InvalidRange { .. })
        ));
    }

    #[test]
    fn test_phase5_review_multilobe_extreme_weights_unclamped_seam_kink_and_nonconvergence() {
        let circle = full_circle_curve(2.0);
        let center_res = circle.project_point(&[0.0, 0.0], None, None).unwrap();
        assert!(center_res.converged);
        assert!((center_res.distance - 2.0).abs() < 1e-12);
        assert!(center_res.u.abs() < 1e-12);

        let figure8 = NurbsCurve::from_points(
            3,
            &[
                [0.0, 0.0],
                [1.2, 1.5],
                [2.2, 0.0],
                [1.2, -1.5],
                [0.0, 0.0],
                [-1.2, 1.5],
                [-2.2, 0.0],
                [-1.2, -1.5],
                [0.0, 0.0],
            ],
            vec![
                0.0, 0.0, 0.0, 0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0, 1.0, 1.0, 1.0,
            ],
            None,
        )
        .unwrap();
        let near_cross = [0.05, 0.02];
        let f8_res = figure8.project_point(&near_cross, None, None).unwrap();
        assert!(f8_res.converged);
        assert!(f8_res.distance < 0.06);

        let ellipse = full_ellipse_curve(2.0, 1.0);
        let evolute_interior = [0.5, 0.0];
        let ev_int = ellipse
            .project_point(&evolute_interior, None, None)
            .unwrap();
        assert!(ev_int.converged);
        let expected_d_sq = 11.0_f64 / 12.0;
        assert!((ev_int.distance - expected_d_sq.sqrt()).abs() < 1e-11);

        let heavy_rat = NurbsCurve::from_points(
            2,
            &[[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            Some(vec![1.0, 1000.0, 1.0]),
        )
        .unwrap();
        let apex_target = [1.0, 2.1];
        let heavy_res = heavy_rat.project_point(&apex_target, None, None).unwrap();
        assert!(heavy_res.converged);
        let true_apex = heavy_rat.eval(0.5).unwrap();
        let true_dist = dist_sq_slices(&true_apex, &apex_target).sqrt();
        assert!((heavy_res.distance - true_dist).abs() < 1e-11);

        let unclamped_open = NurbsCurve::from_points(
            3,
            &[
                [0.0, 0.0],
                [1.0, 2.0],
                [2.0, -1.0],
                [3.0, 1.5],
                [4.0, 0.0],
                [5.0, 2.0],
            ],
            vec![-0.3, -0.2, -0.1, 0.0, 0.35, 0.7, 1.0, 1.1, 1.2, 1.3],
            None,
        )
        .unwrap();
        assert!(!unclamped_open.is_clamped());
        assert!(!unclamped_open.is_periodic(1e-12));
        let u_true = 0.52;
        let pt_unclamped = unclamped_open.eval(u_true).unwrap();
        let u_res = unclamped_open
            .project_point(&pt_unclamped, None, None)
            .unwrap();
        assert!(u_res.converged);
        assert!(u_res.distance < 1e-12);
        assert!((u_res.u - u_true).abs() < 1e-12);

        let c0_corner = NurbsCurve::from_points(
            2,
            &[[0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [1.5, 0.5], [2.0, 0.0]],
            vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap();
        for &init_u in &[0.15, 0.5, 0.85] {
            let r_kink = c0_corner
                .project_point(&[1.0, 2.0], Some(init_u), None)
                .unwrap();
            assert!(r_kink.converged, "init_u={init_u}");
            assert!((r_kink.u - 0.5).abs() < 1e-12, "init_u={init_u}");
            assert!((r_kink.distance - 1.0).abs() < 1e-12, "init_u={init_u}");
        }
        let cross_lr = c0_corner
            .project_point(&[1.6, 0.45], Some(0.2), None)
            .unwrap();
        assert!(cross_lr.converged);
        assert!(cross_lr.u > 0.5);
        let cross_rl = c0_corner
            .project_point(&[0.4, 0.45], Some(0.8), None)
            .unwrap();
        assert!(cross_rl.converged);
        assert!(cross_rl.u < 0.5);

        let p = 3usize;
        let base_pts = [
            [2.0, 0.0],
            [1.0, 1.8],
            [-1.2, 1.5],
            [-2.0, -0.4],
            [-0.5, -1.9],
            [1.4, -1.3],
        ];
        let mut wrapped = Vec::new();
        wrapped.extend_from_slice(&base_pts);
        wrapped.extend_from_slice(&base_pts[..p]);
        let periodic = NurbsCurve::from_points(
            p,
            &wrapped,
            generate_periodic(p, wrapped.len()).unwrap(),
            None,
        )
        .unwrap();
        let (a, b) = periodic.domain();
        let pt_near_end = periodic.eval(b - 0.015 * (b - a)).unwrap();
        let wrap_ab = periodic
            .project_point(&pt_near_end, Some(a + 0.01 * (b - a)), None)
            .unwrap();
        assert!(wrap_ab.converged);
        assert!(wrap_ab.distance < 1e-11);

        let closed_seam_kink = NurbsCurve::from_points(
            2,
            &[[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [1.0, -1.0], [0.0, 0.0]],
            vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap();
        let seam_target = [-1.0, 0.0];
        let seam_cold = closed_seam_kink
            .project_point(&seam_target, None, None)
            .unwrap();
        let seam_warm_a = closed_seam_kink
            .project_point(&seam_target, Some(0.05), None)
            .unwrap();
        let seam_warm_b = closed_seam_kink
            .project_point(&seam_target, Some(0.95), None)
            .unwrap();
        let seam_warm_exact = closed_seam_kink
            .project_point(&seam_target, Some(0.0), None)
            .unwrap();
        for res in [&seam_cold, &seam_warm_a, &seam_warm_b, &seam_warm_exact] {
            assert!(res.converged);
            assert!((res.distance - 1.0).abs() < 1e-12);
        }

        let top1_opts = ProjectionOptions {
            top_k: 1,
            ..Default::default()
        };
        let top1_kink = c0_corner
            .project_point(&[1.0, 2.0], None, Some(top1_opts))
            .unwrap();
        assert!(top1_kink.converged);
        assert!((top1_kink.u - 0.5).abs() < 1e-12);

        let parabola = parabola_curve();
        let non_conv = parabola
            .project_point(
                &[2.0, 4.0],
                Some(0.05),
                Some(ProjectionOptions {
                    max_iter: 1,
                    ..Default::default()
                }),
            )
            .unwrap();
        assert!(!non_conv.converged);
        assert_eq!(non_conv.iterations, 1);
    }
}
