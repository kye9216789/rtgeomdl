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
use crate::param::{dist, dot, half_dist, norm, safe_unit_vec};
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
fn unit_cross3(a: &[f64], b: &[f64]) -> Option<[f64; 3]> {
    let mut ua = [0.0_f64; 3];
    let mut ub = [0.0_f64; 3];
    safe_unit_vec(a, &mut ua)?;
    safe_unit_vec(b, &mut ub)?;
    let raw = cross3(&ua, &ub);
    let mut out = [0.0_f64; 3];
    let sin_theta = safe_unit_vec(&raw, &mut out)?;
    (sin_theta > 1e-12).then_some(out)
}

#[inline]
fn pole_limit_normal(primary: &[f64], secondary: &[f64], flip: bool) -> Option<[f64; 3]> {
    if flip {
        unit_cross3(secondary, primary)
    } else {
        unit_cross3(primary, secondary)
    }
}

#[inline]
fn safe_span_width(a: f64, b: f64) -> f64 {
    let w = b - a;
    if w.is_finite() {
        w
    } else {
        0.5 * b - 0.5 * a
    }
}

#[inline]
fn scaled_ratio(coeff: f64, num: f64, den: f64) -> f64 {
    if coeff == 0.0 || num == 0.0 {
        return 0.0;
    }
    let ratio = num / den;
    if ratio.is_finite() && ratio != 0.0 {
        let prod = coeff * ratio;
        if prod.is_finite() {
            return prod;
        }
    }
    let cn = coeff * num;
    if cn.is_finite() {
        cn / den
    } else {
        (coeff / den) * num
    }
}

#[inline]
fn scaled_step(x_tilde: f64, dist_val: f64, tan_norm_tilde: f64, scale_h: f64) -> f64 {
    let dt = scaled_ratio(x_tilde, dist_val, tan_norm_tilde);
    if scale_h == 1.0 {
        return dt;
    }
    let s = dt * scale_h;
    if s.is_finite() {
        s
    } else {
        scaled_ratio(x_tilde * scale_h, dist_val, tan_norm_tilde)
    }
}

#[inline]
fn scaled_step_dist(step: f64, scale_h: f64, tan_norm_tilde: f64) -> f64 {
    let scaled_du = if scale_h > 0.0 && scale_h.is_finite() {
        step.abs() / scale_h
    } else {
        step.abs()
    };
    scaled_du * tan_norm_tilde
}

#[inline]
fn safe_unit_vec_or_nonfinite(v: &[f64], out: &mut [f64]) -> f64 {
    if let Some(n) = safe_unit_vec(v, out) {
        return n;
    }
    if v.iter().any(|x| x.is_nan()) {
        f64::NAN
    } else if v.iter().any(|x| x.is_infinite()) {
        f64::INFINITY
    } else {
        0.0
    }
}

#[inline]
fn safe_unit_diff(a: &[f64], b: &[f64], out: &mut [f64]) -> Option<f64> {
    let mut max_abs = 0.0_f64;
    let mut overflow = false;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d.is_nan() {
            out.fill(0.0);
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
            out.fill(0.0);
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
            out.fill(0.0);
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
            out.fill(0.0);
            return None;
        }
        if dh > half_max {
            half_max = dh;
        }
    }
    if half_max == 0.0 {
        out.fill(0.0);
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
        out.fill(0.0);
        return None;
    }
    for dst in out.iter_mut().take(a.len()) {
        *dst /= sn;
    }
    Some(2.0 * (half_max * sn))
}

fn surface_geom_scale(surface: &NurbsSurface) -> f64 {
    let dim = surface.dim();
    let ctrlpts = surface.ctrlpts();
    let mut lo = vec![f64::INFINITY; dim];
    let mut hi = vec![f64::NEG_INFINITY; dim];
    for pt in ctrlpts.chunks_exact(dim) {
        for d in 0..dim {
            if pt[d] < lo[d] {
                lo[d] = pt[d];
            }
            if pt[d] > hi[d] {
                hi[d] = pt[d];
            }
        }
    }
    let half = half_dist(&lo, &hi);
    if half > 0.0 {
        let full = 2.0 * half;
        if full.is_finite() {
            full
        } else {
            half
        }
    } else {
        ctrlpts.chunks_exact(dim).map(norm).fold(0.0_f64, f64::max)
    }
}

fn surface_axis_scales(surface: &NurbsSurface) -> (f64, f64) {
    let dim = surface.dim();
    let nu = surface.num_ctrlpts_u();
    let nv = surface.num_ctrlpts_v();
    let ctrlpts = surface.ctrlpts();
    let mut scale_u = 0.0_f64;
    for i in 0..nu.saturating_sub(1) {
        for j in 0..nv {
            let a = (i * nv + j) * dim;
            let b = ((i + 1) * nv + j) * dim;
            let d = dist(&ctrlpts[a..a + dim], &ctrlpts[b..b + dim]);
            if d.is_finite() && d > scale_u {
                scale_u = d;
            }
        }
    }
    let mut scale_v = 0.0_f64;
    for i in 0..nu {
        for j in 0..nv.saturating_sub(1) {
            let a = (i * nv + j) * dim;
            let b = (i * nv + (j + 1)) * dim;
            let d = dist(&ctrlpts[a..a + dim], &ctrlpts[b..b + dim]);
            if d.is_finite() && d > scale_v {
                scale_v = d;
            }
        }
    }
    (scale_u, scale_v)
}

#[inline]
fn rescaled_axis_is_collapsed(
    tan_norm_tilde: f64,
    axis_scale: f64,
    dom_width: f64,
    scale_h: f64,
    tol: f64,
) -> bool {
    if !tan_norm_tilde.is_finite() {
        return false;
    }
    if tan_norm_tilde == 0.0 {
        return true;
    }
    if axis_scale > 0.0 && dom_width > 0.0 && scale_h > 0.0 && scale_h.is_finite() {
        let dom_ratio = dom_width / scale_h;
        if dom_ratio.is_finite() {
            scaled_ratio(1.0, tan_norm_tilde, axis_scale) * dom_ratio <= tol
        } else {
            false
        }
    } else {
        false
    }
}

fn validate_projection_options(opts: &SurfaceProjectionOptions) -> Result<(), NurbsError> {
    validate_refinement_options(opts)?;
    if opts.top_k == 0 {
        return Err(NurbsError::InvalidRange {
            reason: "top_k must be at least 1",
        });
    }
    Ok(())
}

fn validate_refinement_options(opts: &SurfaceProjectionOptions) -> Result<(), NurbsError> {
    if let Some((u0, v0)) = opts.init_uv {
        for (index, value) in [(0, u0), (1, v0)] {
            if !value.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "init_uv",
                    index,
                    value,
                });
            }
        }
    }
    let checks = [
        (
            !opts.point_tol.is_finite() || opts.point_tol < 0.0,
            "point_tol must be finite and non-negative",
        ),
        (
            !opts.cosine_tol.is_finite() || opts.cosine_tol < 0.0,
            "cosine_tol must be finite and non-negative",
        ),
        (opts.max_iter == 0, "max_iter must be at least 1"),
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
        return Err(NurbsError::OutputBufferMismatch {
            expected: dim,
            actual: point.len(),
        });
    }
    for (index, &value) in point.iter().enumerate() {
        if !value.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "target_point",
                index,
                value,
            });
        }
    }
    Ok(())
}

fn partition_c0_intervals(knots: &[f64], degree: usize, num_ctrlpts: usize) -> Vec<(f64, f64)> {
    let a = knots[degree];
    let b = knots[num_ctrlpts];
    let mut intervals = Vec::new();
    let mut cur_start = a;
    let mut idx = degree + 1;
    while idx < num_ctrlpts {
        let val = knots[idx];
        let mut end = idx + 1;
        while end < num_ctrlpts && knots[end] == val {
            end += 1;
        }
        let mult = end - idx;
        if val > cur_start && val < b && mult > degree {
            intervals.push((cur_start, val));
            cur_start = val;
        }
        idx = end;
    }
    if b > cur_start {
        intervals.push((cur_start, b));
    }
    intervals
}

fn seed_interval(
    knots: &[f64],
    degree: usize,
    n: usize,
    seed: f64,
) -> Result<(f64, f64), NurbsError> {
    let end = knots[n];
    partition_c0_intervals(knots, degree, n)
        .into_iter()
        .find(|&(lo, hi)| lo <= seed && (seed < hi || (hi == end && seed == end)))
        .ok_or(NurbsError::InvalidRange {
            reason: "init_uv must lie in the surface domain",
        })
}

fn build_interval_samples(
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
    lo: f64,
    hi: f64,
    per_span: usize,
) -> Vec<f64> {
    let sp = if per_span == 0 {
        (degree + 2).max(4)
    } else {
        per_span.max(1)
    };
    let mut samples = Vec::new();
    let mut last_b = None;
    for pair in knots[degree..=num_ctrlpts].windows(2) {
        if pair[1] > pair[0] && pair[0] >= lo && pair[1] <= hi {
            let diff = pair[1] - pair[0];
            if diff.is_finite() {
                let step = diff / sp as f64;
                samples.extend((0..sp).map(|k| pair[0] + k as f64 * step));
            } else {
                let half_step = (0.5 * pair[1] - 0.5 * pair[0]) / sp as f64;
                samples.extend((0..sp).map(|k| {
                    let delta = k as f64 * half_step;
                    (pair[0] + delta) + delta
                }));
            }
            last_b = Some(pair[1]);
        }
    }
    if let Some(b) = last_b {
        samples.push(b);
    }
    samples
}

#[derive(Clone, Copy)]
struct SurfaceCell {
    u_min: f64,
    u_max: f64,
    v_min: f64,
    v_max: f64,
    right_break_u: bool,
    right_break_v: bool,
}

impl SurfaceCell {
    #[inline]
    fn side_u(&self, u: f64) -> Side {
        if self.right_break_u && u >= self.u_max {
            Side::Left
        } else {
            Side::Right
        }
    }

    #[inline]
    fn side_v(&self, v: f64) -> Side {
        if self.right_break_v && v >= self.v_max {
            Side::Left
        } else {
            Side::Right
        }
    }

    #[inline]
    fn contains(&self, u: f64, v: f64) -> bool {
        u >= self.u_min && u <= self.u_max && v >= self.v_min && v <= self.v_max
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static GRID_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct CellGrid {
    cell: SurfaceCell,
    sample_us: Vec<f64>,
    sample_vs: Vec<f64>,
    sample_points: Vec<f64>,
    collapsed_edges: [bool; 4],
}

struct SurfaceProjectionCache<'a> {
    surface: &'a NurbsSurface,
    options: SurfaceProjectionOptions,
    eff_point_tol: f64,
    geom_scale: f64,
    scale_u: f64,
    scale_v: f64,
    du_dom: f64,
    dv_dom: f64,
    cells: Vec<CellGrid>,
    max_grid_len: usize,
    total_grid_len: usize,
}

impl<'a> SurfaceProjectionCache<'a> {
    fn without_grid(
        surface: &'a NurbsSurface,
        options_opt: Option<SurfaceProjectionOptions>,
    ) -> Self {
        let options = options_opt.unwrap_or_default();
        let (u_min, u_max) = surface.domain_u();
        let (v_min, v_max) = surface.domain_v();
        let du_dom = safe_span_width(u_min, u_max);
        let dv_dom = safe_span_width(v_min, v_max);
        let geom_scale = surface_geom_scale(surface);
        let (scale_u, scale_v) = surface_axis_scales(surface);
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

        Self {
            surface,
            options,
            eff_point_tol,
            geom_scale,
            scale_u,
            scale_v,
            du_dom,
            dv_dom,
            cells: Vec::new(),
            max_grid_len: 0,
            total_grid_len: 0,
        }
    }

    fn new(
        surface: &'a NurbsSurface,
        options_opt: Option<SurfaceProjectionOptions>,
    ) -> Result<Self, NurbsError> {
        let options = options_opt.unwrap_or_default();
        validate_projection_options(&options)?;
        let setup = Self::without_grid(surface, options_opt);
        let geom_scale = setup.geom_scale;
        let (_, u_max) = surface.domain_u();
        let (_, v_max) = surface.domain_v();
        #[cfg(test)]
        GRID_BUILDS.with(|count| count.set(count.get() + 1));
        let u_intervals = partition_c0_intervals(
            surface.knots_u(),
            surface.degree_u(),
            surface.num_ctrlpts_u(),
        );
        let v_intervals = partition_c0_intervals(
            surface.knots_v(),
            surface.degree_v(),
            surface.num_ctrlpts_v(),
        );
        let dim = surface.dim();
        let mut cells = Vec::with_capacity(u_intervals.len() * v_intervals.len());
        let mut max_grid_len = 0usize;
        let mut total_grid_len = 0usize;
        let mut scratch = surface.new_ders_scratch(0)?;

        for &(ua, ub) in &u_intervals {
            let sample_us = build_interval_samples(
                surface.knots_u(),
                surface.degree_u(),
                surface.num_ctrlpts_u(),
                ua,
                ub,
                options.samples_per_span_u,
            );
            let right_break_u = ub < u_max;
            for &(va, vb) in &v_intervals {
                let sample_vs = build_interval_samples(
                    surface.knots_v(),
                    surface.degree_v(),
                    surface.num_ctrlpts_v(),
                    va,
                    vb,
                    options.samples_per_span_v,
                );
                let right_break_v = vb < v_max;
                let mut sample_points = surface.eval_grid(&sample_us, &sample_vs)?;
                let nu_s = sample_us.len();
                let nv_s = sample_vs.len();
                if right_break_u && nu_s > 0 {
                    let iu = nu_s - 1;
                    let u_val = sample_us[iu];
                    for (jv, &v_val) in sample_vs.iter().enumerate() {
                        let sv = if right_break_v && jv + 1 == nv_s {
                            Side::Left
                        } else {
                            Side::Right
                        };
                        let d0 = surface.eval_ders_into_scratch(
                            u_val,
                            v_val,
                            0,
                            Side::Left,
                            sv,
                            &mut scratch,
                        )?;
                        let off = (iu * nv_s + jv) * dim;
                        sample_points[off..off + dim].copy_from_slice(&d0[..dim]);
                    }
                }
                if right_break_v && nv_s > 0 {
                    let jv = nv_s - 1;
                    let v_val = sample_vs[jv];
                    for (iu, &u_val) in sample_us.iter().enumerate() {
                        let su = if right_break_u && iu + 1 == nu_s {
                            Side::Left
                        } else {
                            Side::Right
                        };
                        let d0 = surface.eval_ders_into_scratch(
                            u_val,
                            v_val,
                            0,
                            su,
                            Side::Left,
                            &mut scratch,
                        )?;
                        let off = (iu * nv_s + jv) * dim;
                        sample_points[off..off + dim].copy_from_slice(&d0[..dim]);
                    }
                }
                let grid_len = nu_s * nv_s;
                max_grid_len = max_grid_len.max(grid_len);
                total_grid_len = total_grid_len.saturating_add(grid_len);
                // A fitted pole may retain a small ring. Compare its sampled
                // spread with the next grid line: below sqrt(epsilon) in
                // length, its squared spread is below relative FP64 resolution
                // at that scale. This only adds starts, never snaps geometry.
                let pole_tol = 32.0 * f64::EPSILON * geom_scale;
                let point = |i: usize| &sample_points[i * dim..(i + 1) * dim];
                let collapsed = |start, inward, stride, count| {
                    let spread = |base| {
                        (1..count)
                            .map(|k| dist(point(base), point(base + k * stride)))
                            .fold(0.0_f64, f64::max)
                    };
                    let edge = spread(start);
                    edge <= pole_tol || edge <= f64::EPSILON.sqrt() * spread(inward)
                };
                let collapsed_edges = [
                    collapsed(0, nv_s, 1, nv_s),
                    collapsed(grid_len - nv_s, grid_len - 2 * nv_s, 1, nv_s),
                    collapsed(0, 1, nv_s, nu_s),
                    collapsed(nv_s - 1, nv_s - 2, nv_s, nu_s),
                ];
                cells.push(CellGrid {
                    collapsed_edges,
                    cell: SurfaceCell {
                        u_min: ua,
                        u_max: ub,
                        v_min: va,
                        v_max: vb,
                        right_break_u,
                        right_break_v,
                    },
                    sample_us: sample_us.clone(),
                    sample_vs,
                    sample_points,
                });
            }
        }

        Ok(Self {
            cells,
            max_grid_len,
            total_grid_len,
            ..setup
        })
    }
}

#[derive(Clone, Copy)]
struct LocalSurfaceResult {
    u: f64,
    v: f64,
    side_u: Side,
    side_v: Side,
    dist: f64,
    iterations: usize,
    converged: bool,
}

#[derive(Clone, Copy)]
struct SurfaceEval2 {
    dist: f64,
    su_norm: f64,
    sv_norm: f64,
    cos_u: f64,
    cos_v: f64,
    g_uv: f64,
    k_uu: f64,
    k_uv: f64,
    k_vv: f64,
    a_uu_proj: f64,
    a_vv_proj: f64,
    scale_hu: f64,
    scale_hv: f64,
}

#[derive(Clone, Copy)]
enum BoundaryEdge {
    FixedU(f64),
    FixedV(f64),
}

struct LocalSearch {
    remaining: usize,
    best: Option<(f64, f64, f64)>,
}

impl LocalSearch {
    fn consider(&mut self, u: f64, v: f64, distance: f64) {
        if distance.is_finite() && self.best.is_none_or(|(_, _, best)| distance < best) {
            self.best = Some((u, v, distance));
        }
    }
}

struct ProjectionScratch {
    local: Option<LocalSearch>,
    ders_scratch: SurfaceDersScratch,
    point_buf: Vec<f64>,
    u_r: Vec<f64>,
    u_su: Vec<f64>,
    u_sv: Vec<f64>,
    grid_dists: Vec<f64>,
    candidates: Vec<(f64, usize)>,
    global_top: Vec<(f64, usize)>,
}

impl ProjectionScratch {
    fn begin_step(&mut self) -> bool {
        if let Some(search) = &mut self.local {
            if search.remaining == 0 {
                return false;
            }
            search.remaining -= 1;
        }
        true
    }

    fn remaining(&self, limit: usize) -> usize {
        self.local.as_ref().map_or(limit, |search| search.remaining)
    }

    fn new(cache: &SurfaceProjectionCache<'_>) -> Result<Self, NurbsError> {
        let dim = cache.surface.dim();
        let ranked = cache.options.top_k.min(cache.max_grid_len);
        Ok(Self {
            local: None,
            ders_scratch: cache.surface.new_ders_scratch(2)?,
            point_buf: vec![0.0_f64; dim],
            u_r: vec![0.0_f64; dim],
            u_su: vec![0.0_f64; dim],
            u_sv: vec![0.0_f64; dim],
            grid_dists: vec![0.0_f64; cache.max_grid_len],
            candidates: Vec::with_capacity(ranked.saturating_add(3)),
            global_top: Vec::with_capacity(ranked.max(3)),
        })
    }
}

fn eval_point_in_cell(
    surface: &NurbsSurface,
    u: f64,
    v: f64,
    cell: SurfaceCell,
    ws: &mut ProjectionScratch,
) -> Result<(), NurbsError> {
    let side_u = cell.side_u(u);
    let side_v = cell.side_v(v);
    if matches!(side_u, Side::Right) && matches!(side_v, Side::Right) {
        surface.eval_into(u, v, &mut ws.point_buf)
    } else {
        let dim = surface.dim();
        let d0 = surface.eval_ders_into_scratch(u, v, 0, side_u, side_v, &mut ws.ders_scratch)?;
        ws.point_buf.copy_from_slice(&d0[..dim]);
        Ok(())
    }
}

fn eval_surface_newton(
    surface: &NurbsSurface,
    u: f64,
    v: f64,
    cell: SurfaceCell,
    target: &[f64],
    ws: &mut ProjectionScratch,
) -> Result<SurfaceEval2, NurbsError> {
    let dim = surface.dim();
    let side_u = cell.side_u(u);
    let side_v = cell.side_v(v);
    let (scale_hu, scale_hv) = surface.eval_ders_rescaled_side_into_with_scratch(
        u,
        v,
        2,
        side_u,
        side_v,
        &mut ws.ders_scratch,
    )?;
    let d = &ws.ders_scratch.out_buf;
    let (s, sv, svv) = (&d[0..dim], &d[dim..2 * dim], &d[2 * dim..3 * dim]);
    let (su, suv, suu) = (
        &d[3 * dim..4 * dim],
        &d[4 * dim..5 * dim],
        &d[6 * dim..7 * dim],
    );

    let dist_val = safe_unit_diff(s, target, &mut ws.u_r).unwrap_or_else(|| dist(s, target));
    if let Some(search) = &mut ws.local {
        search.consider(u, v, dist_val);
    }
    let su_norm = safe_unit_vec_or_nonfinite(su, &mut ws.u_su);
    let sv_norm = safe_unit_vec_or_nonfinite(sv, &mut ws.u_sv);
    let su_ok = su_norm > 0.0 && su_norm.is_finite();
    let sv_ok = sv_norm > 0.0 && sv_norm.is_finite();

    let cos_u = if dist_val > 0.0 && dist_val.is_finite() && su_ok {
        dot(&ws.u_r, &ws.u_su)
    } else {
        0.0
    };
    let cos_v = if dist_val > 0.0 && dist_val.is_finite() && sv_ok {
        dot(&ws.u_r, &ws.u_sv)
    } else {
        0.0
    };
    let g_uv = if su_ok && sv_ok {
        dot(&ws.u_su, &ws.u_sv)
    } else {
        0.0
    };

    let (k_uu, a_uu_proj) = if dist_val.is_finite() && dist_val > 0.0 && su_ok {
        let r_suu = dot(&ws.u_r, suu);
        let k = scaled_ratio(r_suu / su_norm, dist_val, su_norm);
        let a_proj = dot(&ws.u_su, suu) / su_norm;
        (k, a_proj)
    } else {
        (0.0, 0.0)
    };
    let (k_vv, a_vv_proj) = if dist_val.is_finite() && dist_val > 0.0 && sv_ok {
        let r_svv = dot(&ws.u_r, svv);
        let k = scaled_ratio(r_svv / sv_norm, dist_val, sv_norm);
        let a_proj = dot(&ws.u_sv, svv) / sv_norm;
        (k, a_proj)
    } else {
        (0.0, 0.0)
    };
    let k_uv = if dist_val.is_finite() && dist_val > 0.0 && su_ok && sv_ok {
        let r_suv = dot(&ws.u_r, suv);
        scaled_ratio(r_suv / su_norm, dist_val, sv_norm)
    } else {
        0.0
    };

    Ok(SurfaceEval2 {
        dist: dist_val,
        su_norm,
        sv_norm,
        cos_u,
        cos_v,
        g_uv,
        k_uu,
        k_uv,
        k_vv,
        a_uu_proj,
        a_vv_proj,
        scale_hu,
        scale_hv,
    })
}

#[inline]
fn is_kkt_stationary(
    ev: &SurfaceEval2,
    u: f64,
    v: f64,
    cell: SurfaceCell,
    cache: &SurfaceProjectionCache<'_>,
) -> bool {
    if !ev.dist.is_finite() || !ev.su_norm.is_finite() || !ev.sv_norm.is_finite() {
        return false;
    }
    if ev.dist <= cache.eff_point_tol {
        return true;
    }
    let u_deg =
        rescaled_axis_is_collapsed(ev.su_norm, cache.scale_u, cache.du_dom, ev.scale_hu, 1e-13);
    let v_deg =
        rescaled_axis_is_collapsed(ev.sv_norm, cache.scale_v, cache.dv_dom, ev.scale_hv, 1e-13);
    let u_orth = u_deg || ev.cos_u.abs() <= cache.options.cosine_tol;
    let v_orth = v_deg || ev.cos_v.abs() <= cache.options.cosine_tol;
    let u_ok = u_orth
        || (u <= cell.u_min && ev.cos_u >= 0.0)
        || (u >= cell.u_max && ev.cos_u <= 0.0);
    let v_ok = v_orth
        || (v <= cell.v_min && ev.cos_v >= 0.0)
        || (v >= cell.v_max && ev.cos_v <= 0.0);
    u_ok && v_ok
}

fn eval_boundary_1d(
    surface: &NurbsSurface,
    edge: BoundaryEdge,
    t: f64,
    cell: SurfaceCell,
    target: &[f64],
    ws: &mut ProjectionScratch,
) -> Result<(f64, f64, f64, f64, f64, f64), NurbsError> {
    let (u, v) = match edge {
        BoundaryEdge::FixedU(u_fix) => (u_fix, t),
        BoundaryEdge::FixedV(v_fix) => (t, v_fix),
    };
    let ev = eval_surface_newton(surface, u, v, cell, target, ws)?;
    Ok(match edge {
        BoundaryEdge::FixedU(_) => (
            ev.dist,
            ev.cos_v,
            ev.k_vv,
            ev.sv_norm,
            ev.a_vv_proj,
            ev.scale_hv,
        ),
        BoundaryEdge::FixedV(_) => (
            ev.dist,
            ev.cos_u,
            ev.k_uu,
            ev.su_norm,
            ev.a_uu_proj,
            ev.scale_hu,
        ),
    })
}

fn refine_boundary_1d(
    cache: &SurfaceProjectionCache<'_>,
    edge: BoundaryEdge,
    t_init: f64,
    cell: SurfaceCell,
    target: &[f64],
    ws: &mut ProjectionScratch,
) -> Result<(f64, f64, usize), NurbsError> {
    let (t_min, t_max, axis_scale, full_dom) = match edge {
        BoundaryEdge::FixedU(_) => (cell.v_min, cell.v_max, cache.scale_v, cache.dv_dom),
        BoundaryEdge::FixedV(_) => (cell.u_min, cell.u_max, cache.scale_u, cache.du_dom),
    };
    let width = safe_span_width(t_min, t_max);
    let mut t = t_init.clamp(t_min, t_max);
    let (mut cur_dist, mut cos_t, mut k_tt, mut tan_norm, _, mut scale_h) =
        eval_boundary_1d(cache.surface, edge, t, cell, target, ws)?;

    for iter in 0..cache.options.max_iter {
        if !cur_dist.is_finite() || !tan_norm.is_finite() {
            return Ok((t, cur_dist, iter));
        }
        let tan_deg = rescaled_axis_is_collapsed(tan_norm, axis_scale, full_dom, scale_h, 1e-13);
        if cur_dist <= cache.eff_point_tol
            || tan_deg
            || cos_t.abs() <= cache.options.cosine_tol
            || (t <= t_min && cos_t >= 0.0)
            || (t >= t_max && cos_t <= 0.0)
        {
            return Ok((t, cur_dist, iter));
        }
        if !ws.begin_step() {
            return Ok((t, cur_dist, iter));
        }
        let j_eq = 1.0 + k_tt;
        let step_tilde = if j_eq.is_finite() && j_eq > 1e-14 {
            -cos_t / j_eq
        } else {
            -cos_t
        };
        let step = scaled_step(step_tilde, cur_dist, tan_norm, scale_h);
        if !step.is_finite() {
            return Ok((t, cur_dist, iter));
        }
        let max_step = 0.5 * width;
        let step = step.clamp(-max_step, max_step);
        let (mut alpha, mut accepted) = (1.0_f64, false);
        let target_scale = cache.geom_scale.max(norm(target));
        let flat_tol = 32.0 * f64::EPSILON * cur_dist.max(target_scale);
        for _ in 0..24 {
            let cand = (t + alpha * step).clamp(t_min, t_max);
            let (c_dist, c_cos, c_k, c_tn, _, c_sh) =
                eval_boundary_1d(cache.surface, edge, cand, cell, target, ws)?;
            let (lo, hi, f_lo, f_hi) = if cand < t {
                (cand, t, c_cos, cos_t)
            } else {
                (t, cand, cos_t, c_cos)
            };
            let root_limit = ws.remaining(cache.options.max_iter);
            if hi > lo && f_lo < 0.0 && f_hi > 0.0 && root_limit > 0 {
                let raw_bw = hi - lo;
                let (half_mode, step_w) = if raw_bw.is_finite() {
                    (false, raw_bw)
                } else {
                    (true, 0.5 * hi - 0.5 * lo)
                };
                let map_x = |u_t: f64| -> f64 {
                    if u_t <= 0.0 {
                        lo
                    } else if u_t >= 1.0 {
                        hi
                    } else if half_mode {
                        let delta = u_t * step_w;
                        ((lo + delta) + delta).clamp(lo, hi)
                    } else {
                        (lo + u_t * step_w).clamp(lo, hi)
                    }
                };
                let t0 = if step_w > 0.0 && step_w.is_finite() {
                    if half_mode {
                        ((0.5 * cand - 0.5 * lo) / step_w).clamp(0.0, 1.0)
                    } else {
                        ((cand - lo) / step_w).clamp(0.0, 1.0)
                    }
                } else {
                    0.5
                };
                let tol_t = if step_w > 0.0 && step_w.is_finite() {
                    let denom = if half_mode { 2.0 * step_w } else { step_w };
                    let raw_t = if denom.is_finite() {
                        (1e-13 * width) / denom
                    } else {
                        (0.5e-13 * width) / step_w
                    };
                    raw_t.clamp(4.0 * f64::EPSILON, 0.25)
                } else {
                    4.0 * f64::EPSILON
                };
                let root = safeguarded_newton_1d(
                    |u_t| {
                        let x = map_x(u_t);
                        let (dx, cx, kx, tnx, ax, shx) =
                            eval_boundary_1d(cache.surface, edge, x, cell, target, ws)?;
                        let dc_tilde = if dx > 0.0 && dx.is_finite() && tnx > 0.0 && tnx.is_finite()
                        {
                            let num = if kx.is_finite() {
                                (1.0 + kx - cx * cx).max(1e-14)
                            } else {
                                1.0
                            };
                            let term1 = scaled_ratio(num, tnx, dx);
                            let term2 = if ax.is_finite() { cx * ax } else { 0.0 };
                            let dval = term1 - term2;
                            if dval.is_finite() && dval > 0.0 {
                                dval
                            } else {
                                term1
                            }
                        } else {
                            0.0
                        };
                        let dc = if shx > 0.0 && shx.is_finite() && step_w > 0.0 && step_w.is_finite()
                        {
                            let ratio = if half_mode {
                                2.0 * (step_w / shx)
                            } else {
                                step_w / shx
                            };
                            if ratio.is_finite() {
                                dc_tilde * ratio
                            } else {
                                dc_tilde
                            }
                        } else {
                            dc_tilde
                        };
                        Ok((cx, dc))
                    },
                    0.0,
                    1.0,
                    t0,
                    tol_t,
                    cache.options.cosine_tol,
                    root_limit,
                )?;
                if let Some(search) = &mut ws.local {
                    search.remaining -= root.iterations;
                }
                let xr = map_x(root.x).clamp(t_min, t_max);
                let (xr_dist, _, _, _, _, _) =
                    eval_boundary_1d(cache.surface, edge, xr, cell, target, ws)?;
                if xr_dist <= cur_dist + flat_tol {
                    return Ok((xr, xr_dist, iter + 1 + root.iterations));
                }
            }
            if c_dist < cur_dist || (c_dist <= cur_dist + flat_tol && c_cos.abs() < cos_t.abs()) {
                let dt = (cand - t).abs();
                let dt_spatial = scaled_step_dist(dt, scale_h, tan_norm);
                (t, cur_dist, cos_t, k_tt, tan_norm, scale_h, accepted) =
                    (cand, c_dist, c_cos, c_k, c_tn, c_sh, true);
                if dt_spatial <= cache.eff_point_tol && dt <= 1e-12 * width {
                    return Ok((t, cur_dist, iter + 1));
                }
                break;
            }
            if (cand - t).abs() <= 1e-14 * width {
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            return Ok((t, cur_dist, iter + 1));
        }
    }
    Ok((t, cur_dist, cache.options.max_iter))
}

fn compute_newton_direction(ev: &SurfaceEval2) -> (f64, f64) {
    if !ev.dist.is_finite() || ev.dist == 0.0 {
        return (0.0, 0.0);
    }
    let has_u = ev.su_norm > 0.0 && ev.su_norm.is_finite();
    let has_v = ev.sv_norm > 0.0 && ev.sv_norm.is_finite();
    if !has_u && !has_v {
        return (0.0, 0.0);
    }
    if !has_u {
        let j11 = 1.0 + ev.k_vv;
        let y_tilde = if j11.is_finite() && j11 > 1e-14 {
            -ev.cos_v / j11
        } else {
            -ev.cos_v
        };
        return (0.0, scaled_step(y_tilde, ev.dist, ev.sv_norm, ev.scale_hv));
    }
    if !has_v {
        let j00 = 1.0 + ev.k_uu;
        let x_tilde = if j00.is_finite() && j00 > 1e-14 {
            -ev.cos_u / j00
        } else {
            -ev.cos_u
        };
        return (scaled_step(x_tilde, ev.dist, ev.su_norm, ev.scale_hu), 0.0);
    }

    let j00 = 1.0 + ev.k_uu;
    let j01 = ev.g_uv + ev.k_uv;
    let j11 = 1.0 + ev.k_vv;
    let j_finite = j00.is_finite() && j01.is_finite() && j11.is_finite();
    let newton_try = if j_finite && j00 > 0.0 && j11 > 0.0 {
        let m = j00.abs().max(j11.abs()).max(j01.abs());
        let (s00, s01, s11) = (j00 / m, j01 / m, j11 / m);
        let j_det = s00 * s11 - s01 * s01;
        let j_scale = s00 * s00 + s11 * s11;
        (j_det > 1e-14 * j_scale)
            .then(|| solve_2x2_closed_form(j00, j01, j01, j11, -ev.cos_u, -ev.cos_v, 1e-14))
            .flatten()
    } else {
        None
    };

    let tries = [
        newton_try,
        solve_2x2_closed_form(1.0, ev.g_uv, ev.g_uv, 1.0, -ev.cos_u, -ev.cos_v, 1e-12),
        solve_2x2_closed_form(
            1.0 + 1e-6,
            ev.g_uv,
            ev.g_uv,
            1.0 + 1e-6,
            -ev.cos_u,
            -ev.cos_v,
            1e-14,
        ),
    ];
    for (x_tilde, y_tilde) in tries.into_iter().flatten() {
        if ev.cos_u * x_tilde + ev.cos_v * y_tilde < 0.0 {
            let du = scaled_step(x_tilde, ev.dist, ev.su_norm, ev.scale_hu);
            let dv = scaled_step(y_tilde, ev.dist, ev.sv_norm, ev.scale_hv);
            if du.is_finite() && dv.is_finite() {
                return (du, dv);
            }
        }
    }
    (
        scaled_step(-ev.cos_u, ev.dist, ev.su_norm, ev.scale_hu),
        scaled_step(-ev.cos_v, ev.dist, ev.sv_norm, ev.scale_hv),
    )
}

fn snap_to_boundary(
    cache: &SurfaceProjectionCache<'_>,
    edge: BoundaryEdge,
    cell: SurfaceCell,
    u: &mut f64,
    v: &mut f64,
    target: &[f64],
    ws: &mut ProjectionScratch,
) -> Result<(f64, usize), NurbsError> {
    match edge {
        BoundaryEdge::FixedU(u_fix) => {
            let (v_new, dist_val, iters) = refine_boundary_1d(cache, edge, *v, cell, target, ws)?;
            (*u, *v) = (u_fix, v_new);
            Ok((dist_val, iters))
        }
        BoundaryEdge::FixedV(v_fix) => {
            let (u_new, dist_val, iters) = refine_boundary_1d(cache, edge, *u, cell, target, ws)?;
            (*u, *v) = (u_new, v_fix);
            Ok((dist_val, iters))
        }
    }
}

fn refine_2d_newton(
    cache: &SurfaceProjectionCache<'_>,
    cell: SurfaceCell,
    u_init: f64,
    v_init: f64,
    target: &[f64],
    ws: &mut ProjectionScratch,
) -> Result<LocalSurfaceResult, NurbsError> {
    let du_cell = safe_span_width(cell.u_min, cell.u_max);
    let dv_cell = safe_span_width(cell.v_min, cell.v_max);
    let (mut u, mut v) = (
        u_init.clamp(cell.u_min, cell.u_max),
        v_init.clamp(cell.v_min, cell.v_max),
    );
    let mut ev = eval_surface_newton(cache.surface, u, v, cell, target, ws)?;
    let mut total_iters = 0usize;
    let target_scale = cache.geom_scale.max(norm(target));
    let machine_dist = if target_scale.is_finite() {
        64.0 * f64::EPSILON * target_scale
    } else {
        -1.0
    };
    let done = |u: f64, v: f64, dist_val: f64, iterations: usize, converged: bool| {
        LocalSurfaceResult {
            u,
            v,
            side_u: cell.side_u(u),
            side_v: cell.side_v(v),
            dist: dist_val,
            iterations,
            converged: converged && dist_val.is_finite(),
        }
    };

    for iter in 0..cache.options.max_iter {
        total_iters = iter;
        if is_kkt_stationary(&ev, u, v, cell, cache) {
            return Ok(done(u, v, ev.dist, total_iters, true));
        }

        let u_out = (u <= cell.u_min && ev.cos_u > 0.0) || (u >= cell.u_max && ev.cos_u < 0.0);
        let v_out = (v <= cell.v_min && ev.cos_v > 0.0) || (v >= cell.v_max && ev.cos_v < 0.0);
        if u_out ^ v_out {
            let edge = if u_out {
                BoundaryEdge::FixedU(if u <= cell.u_min {
                    cell.u_min
                } else {
                    cell.u_max
                })
            } else {
                BoundaryEdge::FixedV(if v <= cell.v_min {
                    cell.v_min
                } else {
                    cell.v_max
                })
            };
            let (_, b_iters) = snap_to_boundary(cache, edge, cell, &mut u, &mut v, target, ws)?;
            total_iters += b_iters.max(1);
            ev = eval_surface_newton(cache.surface, u, v, cell, target, ws)?;
            if is_kkt_stationary(&ev, u, v, cell, cache) {
                return Ok(done(u, v, ev.dist, total_iters, true));
            }
        }

        if !ws.begin_step() {
            return Ok(done(u, v, ev.dist, total_iters, false));
        }
        let (mut du, mut dv) = compute_newton_direction(&ev);
        if !du.is_finite() || !dv.is_finite() {
            return Ok(done(u, v, ev.dist, total_iters, false));
        }
        let ru = if du_cell > 0.0 {
            du.abs() / (0.5 * du_cell)
        } else {
            0.0
        };
        let rv = if dv_cell > 0.0 {
            dv.abs() / (0.5 * dv_cell)
        } else {
            0.0
        };
        let cap = ru.max(rv).max(1.0);
        (du, dv) = (du / cap, dv / cap);

        let (mut alpha, mut accepted, mut hit_u, mut hit_v) = (1.0_f64, false, false, false);
        let (mut next_u, mut next_v) = (u, v);
        let flat_tol = 32.0 * f64::EPSILON * ev.dist.max(target_scale);
        let cur_cos = ev.cos_u.hypot(ev.cos_v);
        for _ in 0..24 {
            let (raw_u, raw_v) = (u + alpha * du, v + alpha * dv);
            let (cand_u, cand_v) = (
                raw_u.clamp(cell.u_min, cell.u_max),
                raw_v.clamp(cell.v_min, cell.v_max),
            );
            eval_point_in_cell(cache.surface, cand_u, cand_v, cell, ws)?;
            let cand_dist = dist(&ws.point_buf, target);
            if let Some(search) = &mut ws.local {
                search.consider(cand_u, cand_v, cand_dist);
            }
            let mut improved = cand_dist < ev.dist;
            if !improved && cand_dist <= ev.dist + flat_tol {
                let c_ev = eval_surface_newton(cache.surface, cand_u, cand_v, cell, target, ws)?;
                improved = is_kkt_stationary(&c_ev, cand_u, cand_v, cell, cache)
                    || c_ev.cos_u.hypot(c_ev.cos_v) < cur_cos;
            }
            if improved {
                (next_u, next_v, accepted) = (cand_u, cand_v, true);
                (hit_u, hit_v) = (
                    raw_u <= cell.u_min || raw_u >= cell.u_max,
                    raw_v <= cell.v_min || raw_v >= cell.v_max,
                );
                break;
            }
            let norm_step = ((cand_u - u) / du_cell).hypot((cand_v - v) / dv_cell);
            if norm_step <= 1e-15 {
                break;
            }
            alpha *= 0.5;
        }

        if !accepted {
            let mut rescued = false;
            for edge in [
                (u <= cell.u_min || u >= cell.u_max).then_some(BoundaryEdge::FixedU(u)),
                (v <= cell.v_min || v >= cell.v_max).then_some(BoundaryEdge::FixedV(v)),
            ]
            .into_iter()
            .flatten()
            {
                let (mut bu, mut bv) = (u, v);
                let (b_dist, b_iters) =
                    snap_to_boundary(cache, edge, cell, &mut bu, &mut bv, target, ws)?;
                if b_dist < ev.dist {
                    (u, v, total_iters, rescued) = (bu, bv, total_iters + b_iters, true);
                    ev = eval_surface_newton(cache.surface, u, v, cell, target, ws)?;
                    break;
                }
            }
            if rescued {
                continue;
            }
            let converged = is_kkt_stationary(&ev, u, v, cell, cache)
                || (ws.local.is_none()
                    && ev.su_norm.is_finite()
                    && ev.sv_norm.is_finite()
                    && ev.dist <= machine_dist);
            return Ok(done(u, v, ev.dist, total_iters + 1, converged));
        }

        let (step_u, step_v) = ((next_u - u).abs(), (next_v - v).abs());
        let step_spatial = scaled_step_dist(step_u, ev.scale_hu, ev.su_norm)
            + scaled_step_dist(step_v, ev.scale_hv, ev.sv_norm);
        (u, v) = (next_u, next_v);
        if let Some(edge) = hit_u
            .then_some(BoundaryEdge::FixedU(u))
            .or_else(|| hit_v.then_some(BoundaryEdge::FixedV(v)))
        {
            total_iters += snap_to_boundary(cache, edge, cell, &mut u, &mut v, target, ws)?.1;
        }
        ev = eval_surface_newton(cache.surface, u, v, cell, target, ws)?;
        let norm_param_step = (step_u / du_cell).hypot(step_v / dv_cell);
        let finite_tan = ev.su_norm.is_finite() && ev.sv_norm.is_finite();
        if is_kkt_stationary(&ev, u, v, cell, cache)
            || (ws.local.is_none()
                && finite_tan
                && ((step_spatial <= cache.eff_point_tol && norm_param_step <= 1e-12)
                    || (norm_param_step <= 8.0 * f64::EPSILON && ev.dist <= machine_dist)))
        {
            return Ok(done(u, v, ev.dist, total_iters + 1, true));
        }
    }
    Ok(done(
        u,
        v,
        ev.dist,
        total_iters + 1,
        is_kkt_stationary(&ev, u, v, cell, cache),
    ))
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
    cell_grid: &CellGrid,
    dim: usize,
    top_k: usize,
    target: &[f64],
    ws: &mut ProjectionScratch,
) {
    let (nu_s, nv_s) = (cell_grid.sample_us.len(), cell_grid.sample_vs.len());
    let grid_len = nu_s * nv_s;
    let dists_mut = &mut ws.grid_dists[..grid_len];
    for (dst, pt) in dists_mut
        .iter_mut()
        .zip(cell_grid.sample_points.chunks_exact(dim))
    {
        *dst = dist(pt, target);
    }

    ws.candidates.clear();
    ws.global_top.clear();
    let dists = &ws.grid_dists[..grid_len];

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
    // Coincident edge points can have different transverse derivatives.
    // Preserve every ranked start in order. When the entire multi-start
    // set crowds one edge, append the two closest samples one
    // grid line inward so both sides of a seam can compete.
    if ws.candidates.len() >= 2 {
        for (edge, &collapsed) in cell_grid.collapsed_edges.iter().enumerate() {
            let (count, stride, boundary, inward) = match edge {
                0 => (nv_s, 1, 0, nv_s),
                1 => (nv_s, 1, grid_len - nv_s, grid_len - 2 * nv_s),
                2 => (nu_s, nv_s, 0, 1),
                _ => (nu_s, nv_s, nv_s - 1, nv_s - 2),
            };
            if ws.candidates.iter().all(|&(_, i)| match edge {
                0 => i < nv_s,
                1 => i >= grid_len - nv_s,
                2 => i % nv_s == 0,
                _ => i % nv_s == nv_s - 1,
            }) {
                ws.global_top.clear();
                for k in 0..count {
                    let i = inward + k * stride;
                    insert_top_k(&mut ws.global_top, 3, (dists[i], i));
                }
                // Noise can open a pole enough to fail the geometric
                // collapse test. If even the farthest edge sample beats
                // the nearest inward sample, distance ranking alone
                // excludes that entire line regardless of its direction.
                if !collapsed
                    && !(0..count).all(|k| dists[boundary + k * stride] < ws.global_top[0].0)
                {
                    break;
                }
                // Both endpoints can step onto the same boundary minimum
                // on a sparse grid. Also try the closest interior start then.
                let last = inward + (count - 1) * stride;
                let both_ends = ws.global_top[..2]
                    .iter()
                    .all(|&(_, i)| i == inward || i == last);
                if !both_ends {
                    ws.global_top.truncate(2);
                }
                ws.candidates.extend_from_slice(&ws.global_top);
                break;
            }
        }
    }
}

fn project_single_with_cache(
    cache: &SurfaceProjectionCache<'_>,
    target: &[f64],
    init_override: Option<(f64, f64)>,
    ws: &mut ProjectionScratch,
) -> Result<LocalSurfaceResult, NurbsError> {
    let dim = cache.surface.dim();
    let top_k = cache.options.top_k;
    let mut best: Option<LocalSurfaceResult> = None;
    let mut consider = |cand: LocalSurfaceResult| {
        best = Some(match best {
            None => cand,
            Some(prev) => {
                let tie_tol = 16.0 * f64::EPSILON * prev.dist;
                if cand.dist + tie_tol < prev.dist
                    || ((cand.dist - prev.dist).abs() <= tie_tol
                        && cand.converged
                        && !prev.converged)
                {
                    cand
                } else {
                    prev
                }
            }
        });
    };

    if let Some((u0, v0)) = init_override.or(cache.options.init_uv) {
        let mut matched_any = false;
        for cell_grid in &cache.cells {
            if cell_grid.cell.contains(u0, v0) {
                matched_any = true;
                consider(refine_2d_newton(cache, cell_grid.cell, u0, v0, target, ws)?);
            }
        }
        if !matched_any {
            if let Some(first) = cache.cells.first() {
                consider(refine_2d_newton(cache, first.cell, u0, v0, target, ws)?);
            }
        }
    }

    for cell_grid in &cache.cells {
        select_grid_candidates(cell_grid, dim, top_k, target, ws);
        let nv_s = cell_grid.sample_vs.len();
        for c_idx in 0..ws.candidates.len() {
            let flat_idx = ws.candidates[c_idx].1;
            consider(refine_2d_newton(
                cache,
                cell_grid.cell,
                cell_grid.sample_us[flat_idx / nv_s],
                cell_grid.sample_vs[flat_idx % nv_s],
                target,
                ws,
            )?);
        }
    }
    Ok(best.expect("at least one candidate is always present"))
}

impl NurbsSurface {
    #[allow(clippy::too_many_arguments)]
    fn normal_with_scratch(
        &self,
        u: f64,
        v: f64,
        side_u: Side,
        side_v: Side,
        scale_u: f64,
        scale_v: f64,
        du_dom: f64,
        dv_dom: f64,
        scratch: &mut SurfaceDersScratch,
    ) -> Result<[f64; 3], NurbsError> {
        if self.dim != 3 {
            return Err(NurbsError::InvalidDimension { dim: self.dim });
        }
        let (scale_hu, scale_hv) =
            self.eval_ders_rescaled_side_into_with_scratch(u, v, 1, side_u, side_v, scratch)?;
        let (sv, su) = (
            [scratch.out_buf[3], scratch.out_buf[4], scratch.out_buf[5]],
            [scratch.out_buf[6], scratch.out_buf[7], scratch.out_buf[8]],
        );
        let (su_norm, sv_norm) = (norm(&su), norm(&sv));
        let su_collapsed = rescaled_axis_is_collapsed(su_norm, scale_u, du_dom, scale_hu, 1e-12);
        let sv_collapsed = rescaled_axis_is_collapsed(sv_norm, scale_v, dv_dom, scale_hv, 1e-12);
        if !su_collapsed && !sv_collapsed {
            if let Some(unit) = unit_cross3(&su, &sv) {
                return Ok(unit);
            }
        }

        let (_scale_hu2, _scale_hv2) =
            self.eval_ders_rescaled_side_into_with_scratch(u, v, 2, side_u, side_v, scratch)?;
        let d2 = &scratch.out_buf;
        let (sv2, svv, su2, suv, suu) = (
            &d2[3..6],
            &d2[6..9],
            &d2[9..12],
            &d2[12..15],
            &d2[18..21],
        );
        let (u_min, u_max) = self.domain_u();
        let (v_min, v_max) = self.domain_v();
        let (near_u_min, near_v_min) = ((u - u_min) <= (u_max - u), (v - v_min) <= (v_max - v));

        if su_collapsed && sv_norm > 0.0 && sv_norm.is_finite() {
            if let Some(unit) = pole_limit_normal(suv, sv2, !near_v_min)
                .or_else(|| pole_limit_normal(suu, sv2, !near_u_min))
            {
                return Ok(unit);
            }
        }
        if sv_collapsed && su_norm > 0.0 && su_norm.is_finite() {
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

    pub fn normal_side(
        &self,
        u: f64,
        v: f64,
        side_u: Side,
        side_v: Side,
    ) -> Result<[f64; 3], NurbsError> {
        if self.dim != 3 {
            return Err(NurbsError::InvalidDimension { dim: self.dim });
        }
        let (scale_u, scale_v) = surface_axis_scales(self);
        let (u_min, u_max) = self.domain_u();
        let (v_min, v_max) = self.domain_v();
        let du_dom = safe_span_width(u_min, u_max);
        let dv_dom = safe_span_width(v_min, v_max);
        let mut scratch = self.new_ders_scratch(2)?;
        self.normal_with_scratch(
            u,
            v,
            side_u,
            side_v,
            scale_u,
            scale_v,
            du_dom,
            dv_dom,
            &mut scratch,
        )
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
        let (scale_u, scale_v) = surface_axis_scales(self);
        let (u_min, u_max) = self.domain_u();
        let (v_min, v_max) = self.domain_v();
        let du_dom = safe_span_width(u_min, u_max);
        let dv_dom = safe_span_width(v_min, v_max);
        try_for_each_chunk_2(
            us,
            vs,
            &mut out,
            3,
            self.eval_ders_work_per_item(1),
            |uc, vc, oc| self.normal_chunk(uc, vc, scale_u, scale_v, du_dom, dv_dom, oc),
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn normal_chunk(
        &self,
        us: &[f64],
        vs: &[f64],
        scale_u: f64,
        scale_v: f64,
        du_dom: f64,
        dv_dom: f64,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let mut scratch = self.new_ders_scratch(2)?;
        for ((&u, &v), slot) in us.iter().zip(vs.iter()).zip(out.chunks_exact_mut(3)) {
            slot.copy_from_slice(&self.normal_with_scratch(
                u,
                v,
                Side::Right,
                Side::Right,
                scale_u,
                scale_v,
                du_dom,
                dv_dom,
                &mut scratch,
            )?);
        }
        Ok(())
    }

    pub fn curvature(&self, u: f64, v: f64) -> Result<SurfaceCurvature, NurbsError> {
        if self.dim != 3 {
            return Err(NurbsError::InvalidDimension { dim: self.dim });
        }
        let mut scratch = self.new_ders_scratch(2)?;
        let (scale_hu, scale_hv) = self.eval_ders_rescaled_side_into_with_scratch(
            u,
            v,
            2,
            Side::Right,
            Side::Right,
            &mut scratch,
        )?;
        let d = &scratch.out_buf;
        let (sv, svv, su, suv, suu) = (
            &d[3..6],
            &d[6..9],
            &d[9..12],
            &d[12..15],
            &d[18..21],
        );
        let (scale_u, scale_v) = surface_axis_scales(self);
        let (u_min, u_max) = self.domain_u();
        let (v_min, v_max) = self.domain_v();
        let du_dom = safe_span_width(u_min, u_max);
        let dv_dom = safe_span_width(v_min, v_max);

        let mut u_su = [0.0_f64; 3];
        let mut u_sv = [0.0_f64; 3];
        let nu = safe_unit_vec_or_nonfinite(su, &mut u_su);
        let nv = safe_unit_vec_or_nonfinite(sv, &mut u_sv);
        let su_collapsed = rescaled_axis_is_collapsed(nu, scale_u, du_dom, scale_hu, 1e-12);
        let sv_collapsed = rescaled_axis_is_collapsed(nv, scale_v, dv_dom, scale_hv, 1e-12);

        let raw_n = cross3(&u_su, &u_sv);
        let mut n = [0.0_f64; 3];
        let sin_uv = safe_unit_vec(&raw_n, &mut n).unwrap_or(0.0);
        if !nu.is_finite() || !nv.is_finite() || su_collapsed || sv_collapsed || sin_uv <= 1e-12 {
            return Ok(SurfaceCurvature {
                gaussian: 0.0,
                mean: 0.0,
                principal_min: 0.0,
                principal_max: 0.0,
                normal: self.normal(u, v).unwrap_or([0.0, 0.0, 0.0]),
                degenerate: true,
            });
        }

        let cos_uv = dot(&u_su, &u_sv);
        let sin_sq = sin_uv * sin_uv;
        let l_t = (dot(suu, &n) / nu) / nu;
        let m_t = (dot(suv, &n) / nu) / nv;
        let n_t = (dot(svv, &n) / nv) / nv;
        if !l_t.is_finite() || !m_t.is_finite() || !n_t.is_finite() {
            return Ok(SurfaceCurvature {
                gaussian: 0.0,
                mean: 0.0,
                principal_min: 0.0,
                principal_max: 0.0,
                normal: n,
                degenerate: true,
            });
        }

        let m_s = l_t.abs().max(m_t.abs()).max(n_t.abs());
        if m_s == 0.0 {
            return Ok(SurfaceCurvature {
                gaussian: 0.0,
                mean: 0.0,
                principal_min: 0.0,
                principal_max: 0.0,
                normal: n,
                degenerate: false,
            });
        }
        let ls = l_t / m_s;
        let ms = m_t / m_s;
        let ns = n_t / m_s;
        let h_s = (ns - 2.0 * cos_uv * ms + ls) / (2.0 * sin_sq);
        let k_s = (ls * ns - ms * ms) / sin_sq;
        let disc_s = (h_s * h_s - k_s).max(0.0).sqrt();
        let mean = m_s * h_s;
        let principal_min = m_s * (h_s - disc_s);
        let principal_max = m_s * (h_s + disc_s);
        let gaussian = (m_s * k_s) * m_s;
        Ok(SurfaceCurvature {
            gaussian,
            mean,
            principal_min,
            principal_max,
            normal: n,
            degenerate: false,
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
            return Err(NurbsError::OutputBufferMismatch {
                expected: dim,
                actual: tangent.len(),
            });
        }
        for (index, &value) in tangent.iter().enumerate() {
            if !value.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "tangent",
                    index,
                    value,
                });
            }
        }
        let mut scratch = self.new_ders_scratch(1)?;
        let (scale_hu, scale_hv) = self.eval_ders_rescaled_side_into_with_scratch(
            u,
            v,
            1,
            Side::Right,
            Side::Right,
            &mut scratch,
        )?;
        let ders = &scratch.out_buf;
        let (sv, su) = (&ders[dim..2 * dim], &ders[2 * dim..3 * dim]);
        let (scale_u, scale_v) = surface_axis_scales(self);
        let (u_min, u_max) = self.domain_u();
        let (v_min, v_max) = self.domain_v();
        let du_dom = safe_span_width(u_min, u_max);
        let dv_dom = safe_span_width(v_min, v_max);

        let mut q1 = vec![0.0_f64; dim];
        let mut u_sv = vec![0.0_f64; dim];
        let norm_u = safe_unit_vec(su, &mut q1).ok_or(NurbsError::SingularSystem { rcond: 0.0 })?;
        let norm_v =
            safe_unit_vec(sv, &mut u_sv).ok_or(NurbsError::SingularSystem { rcond: 0.0 })?;
        if rescaled_axis_is_collapsed(norm_u, scale_u, du_dom, scale_hu, 1e-14)
            || rescaled_axis_is_collapsed(norm_v, scale_v, dv_dom, scale_hv, 1e-14)
        {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
        }

        let mut c12 = dot(&q1, &u_sv);
        let mut q2: Vec<f64> = u_sv
            .iter()
            .zip(q1.iter())
            .map(|(&x, &q)| x - c12 * q)
            .collect();
        let corr = dot(&q1, &q2);
        c12 += corr;
        for (val, &q) in q2.iter_mut().zip(q1.iter()) {
            *val -= corr * q;
        }
        let sin_theta = norm(&q2);
        if !sin_theta.is_finite() || sin_theta <= 1e-12 {
            return Err(NurbsError::SingularSystem { rcond: sin_theta });
        }
        let inv_sin = 1.0 / sin_theta;
        for val in &mut q2 {
            *val *= inv_sin;
        }

        let mut u_t = vec![0.0_f64; dim];
        let Some(t_norm) = safe_unit_vec(tangent, &mut u_t) else {
            return Ok(SurfaceTangentInversion {
                du: 0.0,
                dv: 0.0,
                normal_residual: 0.0,
            });
        };
        let p1 = dot(&q1, &u_t);
        let p2 = dot(&q2, &u_t);
        let beta_u = p2 * inv_sin;
        let alpha_u = p1 - c12 * beta_u;
        let du = scaled_step(alpha_u, t_norm, norm_u, scale_hu);
        let dv = scaled_step(beta_u, t_norm, norm_v, scale_hv);
        if !du.is_finite() || !dv.is_finite() {
            return Err(NurbsError::SingularSystem { rcond: sin_theta });
        }
        let mut rem = vec![0.0_f64; dim];
        for d in 0..dim {
            rem[d] = u_t[d] - p1 * q1[d] - p2 * q2[d];
        }
        let normal_residual = t_norm * norm(&rem);
        Ok(SurfaceTangentInversion {
            du,
            dv,
            normal_residual,
        })
    }

    pub fn project_point(
        &self,
        target: &[f64],
        options: Option<SurfaceProjectionOptions>,
    ) -> Result<SurfaceProjectionResult, NurbsError> {
        validate_target_point(target, self.dim)?;
        let cache = SurfaceProjectionCache::new(self, options)?;
        let mut ws = ProjectionScratch::new(&cache)?;
        let res = project_single_with_cache(&cache, target, None, &mut ws)?;
        self.projection_result(target, res)
    }

    pub fn project_point_local(
        &self,
        target: &[f64],
        opts: SurfaceProjectionOptions,
    ) -> Result<SurfaceProjectionResult, NurbsError> {
        validate_target_point(target, self.dim)?;
        validate_refinement_options(&opts)?;
        let (u, v) = opts.init_uv.ok_or(NurbsError::InvalidRange {
            reason: "local projection requires init_uv",
        })?;
        let (u_min, u_max) =
            seed_interval(self.knots_u(), self.degree_u(), self.num_ctrlpts_u(), u)?;
        let (v_min, v_max) =
            seed_interval(self.knots_v(), self.degree_v(), self.num_ctrlpts_v(), v)?;
        let cell = SurfaceCell {
            u_min,
            u_max,
            v_min,
            v_max,
            right_break_u: u_max < self.domain_u().1,
            right_break_v: v_max < self.domain_v().1,
        };
        let cache = SurfaceProjectionCache::without_grid(self, Some(opts));
        let mut ws = ProjectionScratch::new(&cache)?;
        ws.local = Some(LocalSearch {
            remaining: opts.max_iter,
            best: None,
        });
        let mut res = refine_2d_newton(&cache, cell, u, v, target, &mut ws)?;
        let search = ws.local.take().unwrap();
        res.iterations = opts.max_iter - search.remaining;
        if !res.converged {
            let (u, v, distance) = search.best.ok_or(NurbsError::ConvergenceFailure {
                reason: "local projection found no finite distance",
                iterations: res.iterations,
            })?;
            res.u = u;
            res.v = v;
            res.dist = distance;
            res.side_u = cell.side_u(u);
            res.side_v = cell.side_v(v);
        }
        self.projection_result(target, res)
    }

    fn projection_result(
        &self,
        target: &[f64],
        res: LocalSurfaceResult,
    ) -> Result<SurfaceProjectionResult, NurbsError> {
        let point = if matches!(res.side_u, Side::Right) && matches!(res.side_v, Side::Right) {
            self.eval(res.u, res.v)?
        } else {
            self.eval_ders_side(res.u, res.v, 0, res.side_u, res.side_v)?
        };
        Ok(SurfaceProjectionResult {
            u: res.u,
            v: res.v,
            distance: dist(&point, target),
            point,
            iterations: res.iterations,
            converged: res.converged,
        })
    }

    pub fn project_points_batch(
        &self,
        targets: &[f64],
        options: Option<SurfaceProjectionOptions>,
    ) -> Result<BatchSurfaceProjection, NurbsError> {
        self.project_points_batch_impl(targets, None, options)
    }

    pub(crate) fn project_points_batch_with_inits(
        &self,
        targets: &[f64],
        init_us: &[f64],
        init_vs: &[f64],
        options: Option<SurfaceProjectionOptions>,
    ) -> Result<BatchSurfaceProjection, NurbsError> {
        let dim = self.dim;
        if targets.len() % dim != 0 {
            return Err(NurbsError::ControlPointsShapeMismatch {
                dim,
                actual: targets.len(),
            });
        }
        let n_targets = targets.len() / dim;
        if init_us.len() != n_targets || init_vs.len() != n_targets {
            return Err(NurbsError::InvalidParameters {
                reason: "init_us and init_vs must match target point count",
            });
        }
        for (idx, &u) in init_us.iter().enumerate() {
            if !u.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "init_us",
                    index: idx,
                    value: u,
                });
            }
        }
        for (idx, &v) in init_vs.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "init_vs",
                    index: idx,
                    value: v,
                });
            }
        }
        self.project_points_batch_impl(targets, Some((init_us, init_vs)), options)
    }

    fn project_points_batch_impl(
        &self,
        targets: &[f64],
        inits: Option<(&[f64], &[f64])>,
        options: Option<SurfaceProjectionOptions>,
    ) -> Result<BatchSurfaceProjection, NurbsError> {
        let dim = self.dim;
        if targets.len() % dim != 0 {
            return Err(NurbsError::ControlPointsShapeMismatch {
                dim,
                actual: targets.len(),
            });
        }
        let n_targets = targets.len() / dim;
        let opts_val = options.unwrap_or_default();
        validate_projection_options(&opts_val)?;
        if n_targets == 0 {
            return Ok(BatchSurfaceProjection {
                params_u: Vec::new(),
                params_v: Vec::new(),
                points: Vec::new(),
                distances: Vec::new(),
                iterations: Vec::new(),
                converged: Vec::new(),
                dim,
            });
        }
        let cache = SurfaceProjectionCache::new(self, options)?;
        let (mut params_u, mut params_v) = (vec![0.0_f64; n_targets], vec![0.0_f64; n_targets]);
        let (mut points, mut distances) = (vec![0.0_f64; targets.len()], vec![0.0_f64; n_targets]);
        let (mut iterations, mut converged) = (vec![0usize; n_targets], vec![false; n_targets]);
        let work_per_item = (cache.total_grid_len * dim * 2).saturating_add(
            opts_val
                .top_k
                .min(cache.max_grid_len)
                .saturating_mul(8)
                .saturating_mul(self.eval_ders_work_per_item(2)),
        );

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
                .try_for_each(|(chunk_idx, (((((pu, pv), pt), dist_out), it), cv))| {
                    let start = chunk_idx * chunk_size;
                    let len = pu.len();
                    let t_chunk = &targets[start * dim..(start + len) * dim];
                    let init_chunk = inits.map(|(iu, iv)| (&iu[start..start + len], &iv[start..start + len]));
                    project_surface_chunk(&cache, t_chunk, init_chunk, pu, pv, pt, dist_out, it, cv)
                })?;
            return Ok(BatchSurfaceProjection {
                params_u,
                params_v,
                points,
                distances,
                iterations,
                converged,
                dim,
            });
        }

        project_surface_chunk(
            &cache,
            targets,
            inits,
            &mut params_u,
            &mut params_v,
            &mut points,
            &mut distances,
            &mut iterations,
            &mut converged,
        )?;
        Ok(BatchSurfaceProjection {
            params_u,
            params_v,
            points,
            distances,
            iterations,
            converged,
            dim,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn project_surface_chunk(
    cache: &SurfaceProjectionCache<'_>,
    targets: &[f64],
    inits: Option<(&[f64], &[f64])>,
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
        let init_override = inits.map(|(iu, iv)| (iu[i], iv[i]));
        let mut res = project_single_with_cache(cache, target, init_override, &mut ws)?;
        // Fitting collocates returned UVs with right-sided evaluation.
        if inits.is_some() {
            if matches!(res.side_u, Side::Left) {
                res.u = res.u.next_down();
                res.side_u = Side::Right;
            }
            if matches!(res.side_v, Side::Left) {
                res.v = res.v.next_down();
                res.side_v = Side::Right;
            }
        }
        let pt_slot = &mut points[i * dim..(i + 1) * dim];
        if matches!(res.side_u, Side::Right) && matches!(res.side_v, Side::Right) {
            cache.surface.eval_into(res.u, res.v, pt_slot)?;
        } else {
            let d0 = cache.surface.eval_ders_into_scratch(
                res.u,
                res.v,
                0,
                res.side_u,
                res.side_v,
                &mut ws.ders_scratch,
            )?;
            pt_slot.copy_from_slice(&d0[..dim]);
        }
        (
            params_u[i],
            params_v[i],
            distances[i],
            iterations[i],
            converged[i],
        ) = (
            res.u,
            res.v,
            dist(pt_slot, target),
            res.iterations,
            res.converged,
        );
    }
    Ok(())
}

#[cfg(test)]
mod geometry_scale_tests {
    use super::*;

    fn make_cubic_surface(h_u: f64) -> NurbsSurface {
        let mut pts = Vec::with_capacity(16 * 3);
        for i in 0..4 {
            let x = i as f64 / 3.0;
            for j in 0..4 {
                let y = j as f64 / 3.0;
                let z = 0.25 * (x - 0.5).powi(2) + 0.4 * y * (1.0 - x) - 0.15 * y * y;
                pts.extend_from_slice(&[x, y, z]);
            }
        }
        NurbsSurface::new(
            3,
            3,
            4,
            4,
            3,
            pts,
            vec![0.0, 0.0, 0.0, 0.0, h_u, h_u, h_u, h_u],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap()
    }

    #[test]
    fn test_f12_rescaled_surface_normal_curvature_invert_and_projection() {
        let unit = make_cubic_surface(1.0);
        let n_ref = unit.normal(0.5, 0.5).unwrap();
        let k_ref = unit.curvature(0.5, 0.5).unwrap();
        assert!(!k_ref.degenerate);
        let t_vec = [0.3, -0.2, 0.0];
        let inv_ref = unit.invert_tangent(0.5, 0.5, &t_vec).unwrap();

        let target = [0.38, 0.62, 0.35];
        let proj_ref = unit.project_point(&target, None).unwrap();
        assert!(proj_ref.converged);

        let b_target = [-0.2, 0.45, 0.1];
        let b_ref = unit.project_point(&b_target, None).unwrap();
        assert!(b_ref.converged);

        for &h_u in &[1e-310_f64, 1e-154_f64, 1e300_f64] {
            let srf = make_cubic_surface(h_u);
            let n_s = srf.normal(0.5 * h_u, 0.5).unwrap();
            let k_s = srf.curvature(0.5 * h_u, 0.5).unwrap();
            assert!(!k_s.degenerate, "h_u={h_u} falsely degenerate");
            for d in 0..3 {
                assert!(
                    (n_s[d] - n_ref[d]).abs() < 1e-12,
                    "h_u={h_u} normal[{d}]={} vs {}",
                    n_s[d],
                    n_ref[d]
                );
                assert!(
                    (k_s.normal[d] - k_ref.normal[d]).abs() < 1e-12,
                    "h_u={h_u} k.normal[{d}]={} vs {}",
                    k_s.normal[d],
                    k_ref.normal[d]
                );
            }
            assert!((k_s.gaussian - k_ref.gaussian).abs() < 1e-11);
            assert!((k_s.mean - k_ref.mean).abs() < 1e-11);
            assert!((k_s.principal_min - k_ref.principal_min).abs() < 1e-11);
            assert!((k_s.principal_max - k_ref.principal_max).abs() < 1e-11);

            let inv_s = srf.invert_tangent(0.5 * h_u, 0.5, &t_vec).unwrap();
            assert!(
                ((inv_s.du / h_u) - inv_ref.du).abs() < 1e-12,
                "h_u={h_u} inv du/h={} vs {}",
                inv_s.du / h_u,
                inv_ref.du
            );
            assert!((inv_s.dv - inv_ref.dv).abs() < 1e-12);
            assert!((inv_s.normal_residual - inv_ref.normal_residual).abs() < 1e-12);

            let proj_s = srf.project_point(&target, None).unwrap();
            assert!(proj_s.converged, "h_u={h_u} not converged");
            assert!(
                ((proj_s.u / h_u) - proj_ref.u).abs() < 1e-12,
                "h_u={h_u} u/h={} vs {}",
                proj_s.u / h_u,
                proj_ref.u
            );
            assert!((proj_s.v - proj_ref.v).abs() < 1e-12);
            assert!((proj_s.distance - proj_ref.distance).abs() < 1e-12);

            let warm_opts = SurfaceProjectionOptions {
                init_uv: Some((0.15 * h_u, 0.2)),
                ..Default::default()
            };
            let warm_s = srf.project_point(&target, Some(warm_opts)).unwrap();
            assert!(warm_s.converged, "h_u={h_u} warm not converged");
            assert!(((warm_s.u / h_u) - proj_ref.u).abs() < 1e-12);
            assert!((warm_s.v - proj_ref.v).abs() < 1e-12);

            let b_s = srf.project_point(&b_target, None).unwrap();
            assert!(b_s.converged, "h_u={h_u} boundary not converged");
            assert!(((b_s.u / h_u) - b_ref.u).abs() < 1e-12);
            assert!((b_s.v - b_ref.v).abs() < 1e-12);
            assert!((b_s.distance - b_ref.distance).abs() < 1e-12);
        }
    }

    #[test]
    fn test_f13_subnormal_surface_point_tol_not_clamped() {
        let s = 1e-310_f64;
        let srf = NurbsSurface::new(
            1,
            1,
            2,
            2,
            3,
            vec![
                0.0, 0.0, 0.0, 0.0, s, 0.0, s, 0.0, 0.0, s, s, 0.0,
            ],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            None,
        )
        .unwrap();
        let tgt = [0.7 * s, 0.6 * s, 0.2 * s];

        let default_res = srf.project_point(&tgt, None).unwrap();
        assert!(default_res.converged);
        assert!(
            (default_res.u - 0.7).abs() < 1e-11,
            "default u={}",
            default_res.u
        );
        assert!(
            (default_res.v - 0.6).abs() < 1e-11,
            "default v={}",
            default_res.v
        );
        assert!(
            (default_res.distance / s - 0.2).abs() < 1e-11,
            "default dist/s={}",
            default_res.distance / s
        );

        for &pt_tol in &[1e-12 * s, 1e-3 * s] {
            let opts = SurfaceProjectionOptions {
                point_tol: pt_tol,
                init_uv: Some((0.1, 0.1)),
                ..Default::default()
            };
            let res = srf.project_point(&tgt, Some(opts)).unwrap();
            assert!(res.converged);
            assert!(res.iterations > 0, "pt_tol={pt_tol} halted at iter 0");
            assert!((res.u - 0.7).abs() < 1e-11, "pt_tol={pt_tol} u={}", res.u);
            assert!((res.v - 0.6).abs() < 1e-11, "pt_tol={pt_tol} v={}", res.v);
            assert!(
                (res.distance / s - 0.2).abs() < 1e-11,
                "pt_tol={pt_tol} dist/s={}",
                res.distance / s
            );
        }
    }
}

#[cfg(test)]
#[test]
fn validation_197_higher_order_pole_normal() {
    // S(u,v)=(uv²,v,0), so S_u × S_v=(0,0,v²). The second jet
    // does not determine the normal at v=0 under the current API.
    let surface = NurbsSurface::new(
        1,
        2,
        2,
        3,
        3,
        vec![
            0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 1.0, 1.0,
            0.0,
        ],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    for u in [0.0, 0.375, 1.0] {
        for v in [0.25, 2_f64.powi(-15), 2_f64.powi(-30)] {
            assert_eq!(surface.normal(u, v).unwrap(), [0.0, 0.0, 1.0]);
        }
        assert!(matches!(
            surface.normal(u, 0.0),
            Err(NurbsError::ZeroTangent { .. })
        ));
    }
}
