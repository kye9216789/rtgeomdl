use rayon::prelude::*;

use super::{CurveDersScratch, NurbsCurve, PreparedCurve};
use crate::basis::Side;
use crate::error::NurbsError;
use crate::parallel::plan_parallel_chunk;
use crate::quad::{adaptive_gauss_kronrod, adaptive_gauss_kronrod_batch15};
use crate::roots::safeguarded_newton_1d;

struct SpanArcBracket {
    a: f64,
    b: f64,
    seg_len: f64,
}

impl NurbsCurve {
    fn normalize_tangent_into(c1: &[f64], u: f64, out: &mut [f64]) -> Result<(), NurbsError> {
        let norm_sq: f64 = c1.iter().map(|&v| v * v).sum();
        let norm = norm_sq.sqrt();
        if !norm.is_finite() || norm == 0.0 {
            return Err(NurbsError::ZeroTangent { u });
        }
        let inv_norm = 1.0 / norm;
        for (dst, &src) in out.iter_mut().zip(c1.iter()) {
            *dst = src * inv_norm;
        }
        Ok(())
    }

    fn curvature_from_ders(c1: &[f64], c2: &[f64], u: f64) -> Result<f64, NurbsError> {
        let speed_sq: f64 = c1.iter().map(|&v| v * v).sum();
        let speed = speed_sq.sqrt();
        if !speed.is_finite() || speed == 0.0 {
            return Err(NurbsError::ZeroTangent { u });
        }
        let inv_speed = 1.0 / speed;

        let mut c2_dot_t = 0.0;
        for (&v1, &v2) in c1.iter().zip(c2.iter()) {
            c2_dot_t += v2 * (v1 * inv_speed);
        }

        let mut perp_sq = 0.0;
        for (&v1, &v2) in c1.iter().zip(c2.iter()) {
            let perp_d = v2 - c2_dot_t * (v1 * inv_speed);
            perp_sq += perp_d * perp_d;
        }

        Ok(perp_sq.sqrt() / speed_sq)
    }

    fn signed_curvature_2d_from_ders(c1: &[f64], c2: &[f64], u: f64) -> Result<f64, NurbsError> {
        let speed_sq = c1[0] * c1[0] + c1[1] * c1[1];
        let speed = speed_sq.sqrt();
        if !speed.is_finite() || speed == 0.0 {
            return Err(NurbsError::ZeroTangent { u });
        }
        Ok((c1[0] * c2[1] - c1[1] * c2[0]) / (speed_sq * speed))
    }

    pub fn tangent(&self, u: f64) -> Result<Vec<f64>, NurbsError> {
        self.tangent_side(u, Side::Right)
    }

    pub fn tangent_side(&self, u: f64, side: Side) -> Result<Vec<f64>, NurbsError> {
        let ders = self.eval_ders_side(u, 1, side)?;
        let mut out = vec![0.0_f64; self.dim];
        Self::normalize_tangent_into(&ders[self.dim..2 * self.dim], u, &mut out)?;
        Ok(out)
    }

    pub fn tangent_batch(&self, params: &[f64]) -> Result<Vec<f64>, NurbsError> {
        self.tangent_batch_side(params, Side::Right)
    }

    pub fn tangent_batch_side(&self, params: &[f64], side: Side) -> Result<Vec<f64>, NurbsError> {
        let mut out = vec![0.0_f64; params.len() * self.dim];
        self.tangent_batch_side_into(params, side, &mut out)?;
        Ok(out)
    }

    pub fn tangent_batch_into(&self, params: &[f64], out: &mut [f64]) -> Result<(), NurbsError> {
        self.tangent_batch_side_into(params, Side::Right, out)
    }

    pub fn tangent_batch_side_into(
        &self,
        params: &[f64],
        side: Side,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let expected = params.len() * self.dim;
        if out.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: out.len(),
            });
        }
        if params.is_empty() {
            return Ok(());
        }

        let dim = self.dim;
        let work = self.eval_ders_work_per_item(1);
        let prepared = if params.len() >= self.num_nonzero_spans() {
            PreparedCurve::try_build(self, 1)
        } else {
            None
        };
        if let Some(ref prep) = prepared {
            return match plan_parallel_chunk(params.len(), work) {
                None => self.tangent_chunk_prepared(prep, params, side, out),
                Some(chunk_size) => {
                    let out_chunk_len = chunk_size * dim;
                    params
                        .par_chunks(chunk_size)
                        .zip(out.par_chunks_mut(out_chunk_len))
                        .try_for_each(|(p_chunk, out_chunk)| {
                            self.tangent_chunk_prepared(prep, p_chunk, side, out_chunk)
                        })
                }
            };
        }
        match plan_parallel_chunk(params.len(), work) {
            None => self.tangent_chunk(params, side, out),
            Some(chunk_size) => {
                let out_chunk_len = chunk_size * dim;
                params
                    .par_chunks(chunk_size)
                    .zip(out.par_chunks_mut(out_chunk_len))
                    .try_for_each(|(p_chunk, out_chunk)| {
                        self.tangent_chunk(p_chunk, side, out_chunk)
                    })
            }
        }
    }

    fn tangent_chunk_prepared(
        &self,
        prep: &PreparedCurve,
        params: &[f64],
        side: Side,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let dim = self.dim;
        let mut hint = 0usize;
        if dim <= 4 {
            let mut ders = [0.0_f64; 8];
            let d_slice = &mut ders[..2 * dim];
            for (&u, sample_out) in params.iter().zip(out.chunks_exact_mut(dim)) {
                prep.eval_ders_side_into(u, 1, side, d_slice, &mut hint)?;
                Self::normalize_tangent_into(&d_slice[dim..2 * dim], u, sample_out)?;
            }
        } else {
            let mut ders = vec![0.0_f64; 2 * dim];
            for (&u, sample_out) in params.iter().zip(out.chunks_exact_mut(dim)) {
                prep.eval_ders_side_into(u, 1, side, &mut ders, &mut hint)?;
                Self::normalize_tangent_into(&ders[dim..2 * dim], u, sample_out)?;
            }
        }
        Ok(())
    }

    fn tangent_chunk(&self, params: &[f64], side: Side, out: &mut [f64]) -> Result<(), NurbsError> {
        let dim = self.dim;
        let mut scratch = self.new_ders_scratch(1)?;
        for (&u, sample_out) in params.iter().zip(out.chunks_exact_mut(dim)) {
            let ders = self.eval_ders_into_scratch(u, 1, side, &mut scratch)?;
            Self::normalize_tangent_into(&ders[dim..2 * dim], u, sample_out)?;
        }
        Ok(())
    }

    pub fn curvature(&self, u: f64) -> Result<f64, NurbsError> {
        self.curvature_side(u, Side::Right)
    }

    pub fn curvature_side(&self, u: f64, side: Side) -> Result<f64, NurbsError> {
        let ders = self.eval_ders_side(u, 2, side)?;
        Self::curvature_from_ders(
            &ders[self.dim..2 * self.dim],
            &ders[2 * self.dim..3 * self.dim],
            u,
        )
    }

    pub fn curvature_batch(&self, params: &[f64]) -> Result<Vec<f64>, NurbsError> {
        self.curvature_batch_side(params, Side::Right)
    }

    pub fn curvature_batch_side(&self, params: &[f64], side: Side) -> Result<Vec<f64>, NurbsError> {
        let mut out = vec![0.0_f64; params.len()];
        self.curvature_batch_side_into(params, side, &mut out)?;
        Ok(out)
    }

    pub fn curvature_batch_into(&self, params: &[f64], out: &mut [f64]) -> Result<(), NurbsError> {
        self.curvature_batch_side_into(params, Side::Right, out)
    }

    pub fn curvature_batch_side_into(
        &self,
        params: &[f64],
        side: Side,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        if out.len() != params.len() {
            return Err(NurbsError::OutputBufferMismatch {
                expected: params.len(),
                actual: out.len(),
            });
        }
        if params.is_empty() {
            return Ok(());
        }

        let work = self.eval_ders_work_per_item(2);
        let prepared = if params.len() >= self.num_nonzero_spans() {
            PreparedCurve::try_build(self, 2)
        } else {
            None
        };
        if let Some(ref prep) = prepared {
            return match plan_parallel_chunk(params.len(), work) {
                None => self.curvature_chunk_prepared(prep, params, side, out, false),
                Some(chunk_size) => params
                    .par_chunks(chunk_size)
                    .zip(out.par_chunks_mut(chunk_size))
                    .try_for_each(|(p_chunk, out_chunk)| {
                        self.curvature_chunk_prepared(prep, p_chunk, side, out_chunk, false)
                    }),
            };
        }
        match plan_parallel_chunk(params.len(), work) {
            None => self.curvature_chunk(params, side, out, false),
            Some(chunk_size) => params
                .par_chunks(chunk_size)
                .zip(out.par_chunks_mut(chunk_size))
                .try_for_each(|(p_chunk, out_chunk)| {
                    self.curvature_chunk(p_chunk, side, out_chunk, false)
                }),
        }
    }

    pub fn signed_curvature_2d(&self, u: f64) -> Result<f64, NurbsError> {
        self.signed_curvature_2d_side(u, Side::Right)
    }

    pub fn signed_curvature_2d_side(&self, u: f64, side: Side) -> Result<f64, NurbsError> {
        if self.dim != 2 {
            return Err(NurbsError::InvalidDimension { dim: self.dim });
        }
        let ders = self.eval_ders_side(u, 2, side)?;
        Self::signed_curvature_2d_from_ders(&ders[2..4], &ders[4..6], u)
    }

    pub fn signed_curvature_2d_batch(&self, params: &[f64]) -> Result<Vec<f64>, NurbsError> {
        self.signed_curvature_2d_batch_side(params, Side::Right)
    }

    pub fn signed_curvature_2d_batch_side(
        &self,
        params: &[f64],
        side: Side,
    ) -> Result<Vec<f64>, NurbsError> {
        let mut out = vec![0.0_f64; params.len()];
        self.signed_curvature_2d_batch_side_into(params, side, &mut out)?;
        Ok(out)
    }

    pub fn signed_curvature_2d_batch_into(
        &self,
        params: &[f64],
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        self.signed_curvature_2d_batch_side_into(params, Side::Right, out)
    }

    pub fn signed_curvature_2d_batch_side_into(
        &self,
        params: &[f64],
        side: Side,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        if self.dim != 2 {
            return Err(NurbsError::InvalidDimension { dim: self.dim });
        }
        if out.len() != params.len() {
            return Err(NurbsError::OutputBufferMismatch {
                expected: params.len(),
                actual: out.len(),
            });
        }
        if params.is_empty() {
            return Ok(());
        }

        let work = self.eval_ders_work_per_item(2);
        let prepared = if params.len() >= self.num_nonzero_spans() {
            PreparedCurve::try_build(self, 2)
        } else {
            None
        };
        if let Some(ref prep) = prepared {
            return match plan_parallel_chunk(params.len(), work) {
                None => self.curvature_chunk_prepared(prep, params, side, out, true),
                Some(chunk_size) => params
                    .par_chunks(chunk_size)
                    .zip(out.par_chunks_mut(chunk_size))
                    .try_for_each(|(p_chunk, out_chunk)| {
                        self.curvature_chunk_prepared(prep, p_chunk, side, out_chunk, true)
                    }),
            };
        }
        match plan_parallel_chunk(params.len(), work) {
            None => self.curvature_chunk(params, side, out, true),
            Some(chunk_size) => params
                .par_chunks(chunk_size)
                .zip(out.par_chunks_mut(chunk_size))
                .try_for_each(|(p_chunk, out_chunk)| {
                    self.curvature_chunk(p_chunk, side, out_chunk, true)
                }),
        }
    }

    fn curvature_chunk_prepared(
        &self,
        prep: &PreparedCurve,
        params: &[f64],
        side: Side,
        out: &mut [f64],
        signed_2d: bool,
    ) -> Result<(), NurbsError> {
        let dim = self.dim;
        let mut hint = 0usize;
        if dim <= 4 {
            let mut ders = [0.0_f64; 12];
            let d_slice = &mut ders[..3 * dim];
            for (&u, slot) in params.iter().zip(out.iter_mut()) {
                prep.eval_ders_side_into(u, 2, side, d_slice, &mut hint)?;
                let c1 = &d_slice[dim..2 * dim];
                let c2 = &d_slice[2 * dim..3 * dim];
                *slot = if signed_2d {
                    Self::signed_curvature_2d_from_ders(c1, c2, u)?
                } else {
                    Self::curvature_from_ders(c1, c2, u)?
                };
            }
        } else {
            let mut ders = vec![0.0_f64; 3 * dim];
            for (&u, slot) in params.iter().zip(out.iter_mut()) {
                prep.eval_ders_side_into(u, 2, side, &mut ders, &mut hint)?;
                let c1 = &ders[dim..2 * dim];
                let c2 = &ders[2 * dim..3 * dim];
                *slot = if signed_2d {
                    Self::signed_curvature_2d_from_ders(c1, c2, u)?
                } else {
                    Self::curvature_from_ders(c1, c2, u)?
                };
            }
        }
        Ok(())
    }

    fn curvature_chunk(
        &self,
        params: &[f64],
        side: Side,
        out: &mut [f64],
        signed_2d: bool,
    ) -> Result<(), NurbsError> {
        let dim = self.dim;
        let mut scratch = self.new_ders_scratch(2)?;
        for (&u, slot) in params.iter().zip(out.iter_mut()) {
            let ders = self.eval_ders_into_scratch(u, 2, side, &mut scratch)?;
            let c1 = &ders[dim..2 * dim];
            let c2 = &ders[2 * dim..3 * dim];
            *slot = if signed_2d {
                Self::signed_curvature_2d_from_ders(c1, c2, u)?
            } else {
                Self::curvature_from_ders(c1, c2, u)?
            };
        }
        Ok(())
    }

    fn speed_at_with_scratch(
        &self,
        u: f64,
        side: Side,
        scratch: &mut CurveDersScratch,
    ) -> Result<f64, NurbsError> {
        let ders = self.eval_ders_into_scratch(u, 1, side, scratch)?;
        let c1 = &ders[self.dim..2 * self.dim];
        let speed_sq: f64 = c1.iter().map(|&v| v * v).sum();
        Ok(speed_sq.sqrt())
    }

    fn span_breakpoints(&self, u0: f64, u1: f64) -> Vec<f64> {
        let mut pts = Vec::new();
        pts.push(u0);
        for &k in &self.knots[self.degree..=self.num_ctrlpts()] {
            if k > u0 && k < u1 && *pts.last().unwrap() < k {
                pts.push(k);
            }
        }
        if *pts.last().unwrap() < u1 {
            pts.push(u1);
        }
        pts
    }

    fn has_zero_control_polygon(&self) -> bool {
        let first = &self.ctrlpts[..self.dim];
        self.ctrlpts
            .chunks_exact(self.dim)
            .skip(1)
            .all(|pt| pt == first)
    }

    fn arc_length_span_with_scratch(
        &self,
        a: f64,
        b: f64,
        tol: f64,
        scratch: &mut CurveDersScratch,
    ) -> Result<f64, NurbsError> {
        if a == b {
            return Ok(0.0);
        }
        let mut eval_err: Option<NurbsError> = None;
        let res = adaptive_gauss_kronrod(
            |u| match self.speed_at_with_scratch(u, Side::Right, scratch) {
                Ok(spd) => spd,
                Err(e) => {
                    if eval_err.is_none() {
                        eval_err = Some(e);
                    }
                    0.0
                }
            },
            a,
            b,
            tol,
            20,
        )?;
        if let Some(e) = eval_err {
            return Err(e);
        }
        Ok(res.value)
    }

    fn arc_length_span_prepared(
        prep: &PreparedCurve,
        seg: usize,
        a: f64,
        b: f64,
        tol: f64,
    ) -> Result<f64, NurbsError> {
        if a == b {
            return Ok(0.0);
        }
        let res = adaptive_gauss_kronrod_batch15(
            |nodes, speeds| prep.speeds_in_segment_15(seg, nodes, speeds),
            a,
            b,
            tol,
            20,
        )?;
        Ok(res.value)
    }

    fn solve_span_arc_length_prepared(
        prep: &PreparedCurve,
        seg: usize,
        span: SpanArcBracket,
        local_target: f64,
        u0: f64,
        tol: f64,
        quad_tol: f64,
    ) -> Result<f64, NurbsError> {
        if span.seg_len == 0.0 || local_target <= 0.0 {
            return Ok(span.a);
        }
        if local_target >= span.seg_len {
            return Ok(span.b);
        }
        let root = safeguarded_newton_1d(
            |u| {
                let f = Self::arc_length_span_prepared(prep, seg, span.a, u, quad_tol)?
                    - local_target;
                let df = prep.speed_in_segment(seg, u)?;
                Ok((f, df))
            },
            span.a,
            span.b,
            u0,
            tol * 1e-2,
            tol,
            64,
        )?;
        if !root.converged {
            return Err(NurbsError::ConvergenceFailure {
                reason: "arc-length Newton-bisection did not converge",
                iterations: root.iterations,
            });
        }
        Ok(root.x)
    }

    pub fn arc_length_with_prepared(
        &self,
        prep: &PreparedCurve,
        u0: f64,
        u1: f64,
        tol: f64,
    ) -> Result<f64, NurbsError> {
        if prep.max_order() < 1 {
            return self.arc_length(u0, u1, tol);
        }
        let (u_min, u_max) = self.domain();
        if !u0.is_finite() || u0 < u_min || u0 > u_max {
            return Err(NurbsError::ParameterOutOfDomain {
                u: u0,
                start: u_min,
                end: u_max,
            });
        }
        if !u1.is_finite() || u1 < u_min || u1 > u_max {
            return Err(NurbsError::ParameterOutOfDomain {
                u: u1,
                start: u_min,
                end: u_max,
            });
        }
        if u0 > u1 {
            return Err(NurbsError::InvalidRange {
                reason: "arc_length requires u0 <= u1",
            });
        }
        if !tol.is_finite() || tol <= 0.0 {
            return Err(NurbsError::InvalidQuadrature {
                reason: "arc_length tolerance must be finite and strictly positive",
            });
        }
        if u0 == u1 || self.has_zero_control_polygon() {
            return Ok(0.0);
        }
        let total_du = u1 - u0;
        let mut total = 0.0;
        for seg in 0..prep.num_segments() {
            let (sa, sb) = prep.segment_bounds(seg);
            let a = sa.max(u0);
            let b = sb.min(u1);
            if b > a {
                let sub_tol = (tol * (b - a) / total_du).max(1e-15);
                total += Self::arc_length_span_prepared(prep, seg, a, b, sub_tol)?;
            }
        }
        Ok(total)
    }

    pub fn arc_length(&self, u0: f64, u1: f64, tol: f64) -> Result<f64, NurbsError> {
        let (u_min, u_max) = self.domain();
        if !u0.is_finite() || u0 < u_min || u0 > u_max {
            return Err(NurbsError::ParameterOutOfDomain {
                u: u0,
                start: u_min,
                end: u_max,
            });
        }
        if !u1.is_finite() || u1 < u_min || u1 > u_max {
            return Err(NurbsError::ParameterOutOfDomain {
                u: u1,
                start: u_min,
                end: u_max,
            });
        }
        if u0 > u1 {
            return Err(NurbsError::InvalidRange {
                reason: "arc_length requires u0 <= u1",
            });
        }
        if !tol.is_finite() || tol <= 0.0 {
            return Err(NurbsError::InvalidQuadrature {
                reason: "arc_length tolerance must be finite and strictly positive",
            });
        }
        if u0 == u1 || self.has_zero_control_polygon() {
            return Ok(0.0);
        }

        let total_du = u1 - u0;
        if let Some(prep) = PreparedCurve::try_build(self, 1) {
            let mut total = 0.0;
            for seg in 0..prep.num_segments() {
                let (sa, sb) = prep.segment_bounds(seg);
                let a = sa.max(u0);
                let b = sb.min(u1);
                if b > a {
                    let sub_tol = (tol * (b - a) / total_du).max(1e-15);
                    total += Self::arc_length_span_prepared(&prep, seg, a, b, sub_tol)?;
                }
            }
            return Ok(total);
        }

        let breaks = self.span_breakpoints(u0, u1);
        let mut scratch = self.new_ders_scratch(1)?;

        let mut total = 0.0;
        for w in breaks.windows(2) {
            let (a, b) = (w[0], w[1]);
            let sub_tol = (tol * (b - a) / total_du).max(1e-15);
            total += self.arc_length_span_with_scratch(a, b, sub_tol, &mut scratch)?;
        }

        Ok(total)
    }

    pub fn total_arc_length(&self, tol: f64) -> Result<f64, NurbsError> {
        let (u_min, u_max) = self.domain();
        self.arc_length(u_min, u_max, tol)
    }

    fn solve_span_arc_length(
        &self,
        span: SpanArcBracket,
        local_target: f64,
        u0: f64,
        tol: f64,
        quad_tol: f64,
        scratch: &mut CurveDersScratch,
    ) -> Result<f64, NurbsError> {
        if span.seg_len == 0.0 || local_target <= 0.0 {
            return Ok(span.a);
        }
        if local_target >= span.seg_len {
            return Ok(span.b);
        }

        let root = safeguarded_newton_1d(
            |u| {
                let f = self.arc_length_span_with_scratch(span.a, u, quad_tol, scratch)?
                    - local_target;
                let side = if u == span.b { Side::Left } else { Side::Right };
                let df = self.speed_at_with_scratch(u, side, scratch)?;
                Ok((f, df))
            },
            span.a,
            span.b,
            u0,
            tol * 1e-2,
            tol,
            64,
        )?;

        if !root.converged {
            return Err(NurbsError::ConvergenceFailure {
                reason: "arc-length Newton-bisection did not converge",
                iterations: root.iterations,
            });
        }
        Ok(root.x)
    }

    pub fn param_at_length(&self, target_length: f64, tol: f64) -> Result<f64, NurbsError> {
        if !target_length.is_finite() || target_length < 0.0 {
            return Err(NurbsError::InvalidRange {
                reason: "target_length must be finite and non-negative",
            });
        }
        if !tol.is_finite() || tol <= 0.0 {
            return Err(NurbsError::InvalidQuadrature {
                reason: "param_at_length tolerance must be finite and strictly positive",
            });
        }

        let (u_min, u_max) = self.domain();
        if target_length == 0.0 {
            return Ok(u_min);
        }

        let quad_tol = (tol * 0.1).clamp(1e-15, 1e-12);
        let zero_poly = self.has_zero_control_polygon();

        if let Some(prep) = PreparedCurve::try_build(self, 1) {
            let mut cum_len = 0.0_f64;
            let mut bracket: Option<(usize, SpanArcBracket, f64)> = None;
            for seg in 0..prep.num_segments() {
                let (a, b) = prep.segment_bounds(seg);
                let seg_len = if zero_poly {
                    0.0
                } else {
                    Self::arc_length_span_prepared(&prep, seg, a, b, quad_tol)?
                };
                let next_cum = cum_len + seg_len;
                if bracket.is_none() && target_length <= next_cum {
                    bracket = Some((seg, SpanArcBracket { a, b, seg_len }, target_length - cum_len));
                    break;
                }
                cum_len = next_cum;
            }

            let (seg, span, local_target) = match bracket {
                Some(br) => br,
                None => {
                    if target_length <= cum_len + 1e-10 * cum_len.max(1.0) {
                        return Ok(u_max);
                    }
                    return Err(NurbsError::InvalidRange {
                        reason: "target_length exceeds total curve arc length",
                    });
                }
            };

            let u0 = span.a
                + (span.b - span.a)
                    * (local_target / span.seg_len.max(f64::MIN_POSITIVE)).clamp(0.0, 1.0);
            return Self::solve_span_arc_length_prepared(
                &prep,
                seg,
                span,
                local_target,
                u0,
                tol,
                quad_tol,
            );
        }

        let breaks = self.span_breakpoints(u_min, u_max);
        let mut scratch = self.new_ders_scratch(1)?;

        let mut cum_len = 0.0_f64;
        let mut bracket: Option<(SpanArcBracket, f64)> = None;
        for w in breaks.windows(2) {
            let (a, b) = (w[0], w[1]);
            let seg_len = if zero_poly {
                0.0
            } else {
                self.arc_length_span_with_scratch(a, b, quad_tol, &mut scratch)?
            };
            let next_cum = cum_len + seg_len;
            if bracket.is_none() && target_length <= next_cum {
                bracket = Some((SpanArcBracket { a, b, seg_len }, target_length - cum_len));
                break;
            }
            cum_len = next_cum;
        }

        let (span, local_target) = match bracket {
            Some(br) => br,
            None => {
                if target_length <= cum_len + 1e-10 * cum_len.max(1.0) {
                    return Ok(u_max);
                }
                return Err(NurbsError::InvalidRange {
                    reason: "target_length exceeds total curve arc length",
                });
            }
        };

        let u0 = span.a
            + (span.b - span.a) * (local_target / span.seg_len.max(f64::MIN_POSITIVE)).clamp(0.0, 1.0);

        self.solve_span_arc_length(span, local_target, u0, tol, quad_tol, &mut scratch)
    }

    fn arc_length_params_with_prepared(
        &self,
        num_samples: usize,
        tol: f64,
        prep: Option<&PreparedCurve>,
    ) -> Result<Vec<f64>, NurbsError> {
        if num_samples < 2 {
            return Err(NurbsError::InvalidRange {
                reason: "num_samples must be at least 2",
            });
        }
        if !tol.is_finite() || tol <= 0.0 {
            return Err(NurbsError::InvalidQuadrature {
                reason: "resample_arc_length tolerance must be finite and strictly positive",
            });
        }

        let (u_min, u_max) = self.domain();
        if self.has_zero_control_polygon() {
            return Err(NurbsError::DegenerateData {
                reason: "curve has zero total arc length",
            });
        }

        let quad_tol = (tol * 0.1).clamp(1e-15, 1e-12);

        if let Some(prep) = prep {
            let num_segs = prep.num_segments();
            let mut span_lens = Vec::with_capacity(num_segs);
            let mut total_len = 0.0_f64;
            for seg in 0..num_segs {
                let (a, b) = prep.segment_bounds(seg);
                let seg_len = Self::arc_length_span_prepared(prep, seg, a, b, quad_tol)?;
                span_lens.push(seg_len);
                total_len += seg_len;
            }
            if !total_len.is_finite() || total_len == 0.0 {
                return Err(NurbsError::DegenerateData {
                    reason: "curve has zero total arc length",
                });
            }

            let interior_count = num_samples - 2;
            let resample_work = self.eval_ders_work_per_item(1).saturating_mul(24);
            if let Some(chunk_size) = plan_parallel_chunk(interior_count, resample_work) {
                let mut tasks: Vec<(usize, f64, f64, f64, f64)> = Vec::with_capacity(interior_count);
                let mut seg_idx = 0usize;
                let mut cum_len = 0.0_f64;
                let denom = (num_samples - 1) as f64;
                for k in 1..(num_samples - 1) {
                    let target = total_len * (k as f64 / denom);
                    while seg_idx + 1 < num_segs && cum_len + span_lens[seg_idx] < target {
                        cum_len += span_lens[seg_idx];
                        seg_idx += 1;
                    }
                    let (a, b) = prep.segment_bounds(seg_idx);
                    let seg_len = span_lens[seg_idx];
                    let local_target = (target - cum_len).clamp(0.0, seg_len);
                    tasks.push((seg_idx, a, b, seg_len, local_target));
                }

                let mut params = vec![0.0_f64; num_samples];
                params[0] = u_min;
                params[num_samples - 1] = u_max;
                let interior = &mut params[1..num_samples - 1];
                tasks
                    .par_chunks(chunk_size)
                    .zip(interior.par_chunks_mut(chunk_size))
                    .try_for_each(|(t_chunk, out_chunk)| {
                        let mut prev_seg = usize::MAX;
                        let mut prev_u = 0.0_f64;
                        let mut prev_local = 0.0_f64;
                        for (&(seg_idx, a, b, seg_len, local_target), dst) in
                            t_chunk.iter().zip(out_chunk.iter_mut())
                        {
                            let u0 = if seg_idx == prev_seg {
                                let rem_len = (seg_len - prev_local).max(f64::MIN_POSITIVE);
                                let frac = ((local_target - prev_local) / rem_len).clamp(0.0, 1.0);
                                prev_u + (b - prev_u) * frac
                            } else {
                                let frac = (local_target / seg_len.max(f64::MIN_POSITIVE))
                                    .clamp(0.0, 1.0);
                                a + (b - a) * frac
                            };
                            let u = Self::solve_span_arc_length_prepared(
                                prep,
                                seg_idx,
                                SpanArcBracket { a, b, seg_len },
                                local_target,
                                u0,
                                tol,
                                quad_tol,
                            )?;
                            *dst = u;
                            prev_seg = seg_idx;
                            prev_u = u;
                            prev_local = local_target;
                        }
                        Ok::<(), NurbsError>(())
                    })?;
                return Ok(params);
            }

            let mut params = Vec::with_capacity(num_samples);
            params.push(u_min);

            let mut seg_idx = 0usize;
            let mut cum_len = 0.0_f64;
            let mut prev_u = prep.segment_bounds(0).0;
            let mut prev_local = 0.0_f64;
            let denom = (num_samples - 1) as f64;

            for k in 1..(num_samples - 1) {
                let target = total_len * (k as f64 / denom);
                while seg_idx + 1 < num_segs && cum_len + span_lens[seg_idx] < target {
                    cum_len += span_lens[seg_idx];
                    seg_idx += 1;
                    prev_u = prep.segment_bounds(seg_idx).0;
                    prev_local = 0.0;
                }

                let (a, b) = prep.segment_bounds(seg_idx);
                let seg_len = span_lens[seg_idx];
                let local_target = (target - cum_len).clamp(0.0, seg_len);
                let rem_len = (seg_len - prev_local).max(f64::MIN_POSITIVE);
                let frac = ((local_target - prev_local) / rem_len).clamp(0.0, 1.0);
                let u0 = prev_u + (b - prev_u) * frac;

                let u = Self::solve_span_arc_length_prepared(
                    prep,
                    seg_idx,
                    SpanArcBracket { a, b, seg_len },
                    local_target,
                    u0,
                    tol,
                    quad_tol,
                )?;
                params.push(u);
                prev_u = u;
                prev_local = local_target;
            }

            params.push(u_max);
            return Ok(params);
        }

        let breaks = self.span_breakpoints(u_min, u_max);
        let mut scratch = self.new_ders_scratch(1)?;

        let mut span_lens = Vec::with_capacity(breaks.len().saturating_sub(1));
        let mut total_len = 0.0_f64;
        for w in breaks.windows(2) {
            let seg_len = self.arc_length_span_with_scratch(w[0], w[1], quad_tol, &mut scratch)?;
            span_lens.push(seg_len);
            total_len += seg_len;
        }
        if !total_len.is_finite() || total_len == 0.0 {
            return Err(NurbsError::DegenerateData {
                reason: "curve has zero total arc length",
            });
        }

        let mut params = Vec::with_capacity(num_samples);
        params.push(u_min);

        let num_segs = span_lens.len();
        let mut seg_idx = 0usize;
        let mut cum_len = 0.0_f64;
        let mut prev_u = breaks[0];
        let mut prev_local = 0.0_f64;
        let denom = (num_samples - 1) as f64;

        for k in 1..(num_samples - 1) {
            let target = total_len * (k as f64 / denom);
            while seg_idx + 1 < num_segs && cum_len + span_lens[seg_idx] < target {
                cum_len += span_lens[seg_idx];
                seg_idx += 1;
                prev_u = breaks[seg_idx];
                prev_local = 0.0;
            }

            let a = breaks[seg_idx];
            let b = breaks[seg_idx + 1];
            let seg_len = span_lens[seg_idx];
            let local_target = (target - cum_len).clamp(0.0, seg_len);
            let rem_len = (seg_len - prev_local).max(f64::MIN_POSITIVE);
            let frac = ((local_target - prev_local) / rem_len).clamp(0.0, 1.0);
            let u0 = prev_u + (b - prev_u) * frac;

            let u = self.solve_span_arc_length(
                SpanArcBracket { a, b, seg_len },
                local_target,
                u0,
                tol,
                quad_tol,
                &mut scratch,
            )?;
            params.push(u);
            prev_u = u;
            prev_local = local_target;
        }

        params.push(u_max);
        Ok(params)
    }

    pub fn arc_length_params(&self, num_samples: usize, tol: f64) -> Result<Vec<f64>, NurbsError> {
        let prep = PreparedCurve::try_build(self, 1);
        self.arc_length_params_with_prepared(num_samples, tol, prep.as_ref())
    }

    pub fn resample_arc_length_with_prepared(
        &self,
        prep: &PreparedCurve,
        num_samples: usize,
        tol: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), NurbsError> {
        if prep.max_order() < 1 {
            return self.resample_arc_length(num_samples, tol);
        }
        let params = self.arc_length_params_with_prepared(num_samples, tol, Some(prep))?;
        let mut points = vec![0.0_f64; params.len() * self.dim];
        self.eval_batch_with_prepared_into(prep, &params, &mut points)?;
        Ok((params, points))
    }

    pub fn resample_arc_length(
        &self,
        num_samples: usize,
        tol: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), NurbsError> {
        let prep = PreparedCurve::try_build(self, 1);
        let params = self.arc_length_params_with_prepared(num_samples, tol, prep.as_ref())?;
        let points = if let Some(ref p) = prep {
            let mut out = vec![0.0_f64; params.len() * self.dim];
            match plan_parallel_chunk(params.len(), self.eval_work_per_item()) {
                None => p.eval_chunk(&params, &mut out)?,
                Some(chunk_size) => {
                    let out_chunk_len = chunk_size * self.dim;
                    params
                        .par_chunks(chunk_size)
                        .zip(out.par_chunks_mut(out_chunk_len))
                        .try_for_each(|(u_chunk, out_chunk)| p.eval_chunk(u_chunk, out_chunk))?;
                }
            }
            out
        } else {
            self.eval_batch(&params)?
        };
        Ok((params, points))
    }
}
