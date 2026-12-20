use super::{CurveDersScratch, NurbsCurve, PreparedCurve};
use crate::basis::Side;
use crate::error::NurbsError;
use crate::parallel::try_for_each_chunk_1;
use crate::param::{norm as safe_norm, safe_unit_vec};
use crate::quad::{adaptive_gauss_kronrod, adaptive_gauss_kronrod_batch15};
use crate::roots::safeguarded_newton_1d;

#[inline]
fn span_fraction(a: f64, b: f64, u0: f64, u1: f64) -> f64 {
    let du = b - a;
    let total_du = u1 - u0;
    let frac = if du.is_finite() && total_du.is_finite() && total_du > 0.0 {
        du / total_du
    } else {
        (0.5 * b - 0.5 * a) / (0.5 * u1 - 0.5 * u0)
    };
    if frac.is_finite() && frac > 0.0 {
        frac.min(1.0)
    } else {
        1.0
    }
}

#[inline]
fn span_x_tol(a: f64, b: f64, seg_len: f64, f_tol: f64) -> f64 {
    let du = b - a;
    let span_w = if du.is_finite() {
        du.abs()
    } else {
        2.0 * (0.5 * b - 0.5 * a).abs()
    };
    let rel_tol = (f_tol / seg_len.max(f64::MIN_POSITIVE)).clamp(1e-14, 1e-4);
    let ulp_floor = 4.0 * f64::EPSILON * a.abs().max(b.abs());
    (span_w * rel_tol * 1e-2).max(ulp_floor).max(f64::MIN_POSITIVE)
}

#[inline]
fn lerp_u(a: f64, b: f64, frac: f64) -> f64 {
    let du = b - a;
    if du.is_finite() {
        a + du * frac
    } else {
        (1.0 - frac) * a + frac * b
    }
}

struct SpanArcBracket {
    a: f64,
    b: f64,
    seg_len: f64,
}

impl NurbsCurve {
    fn normalize_tangent_into(c1: &[f64], u: f64, out: &mut [f64]) -> Result<(), NurbsError> {
        if safe_unit_vec(c1, out).is_none() {
            return Err(NurbsError::ZeroTangent { u });
        }
        Ok(())
    }

    fn curvature_from_ders(c1: &[f64], c2: &[f64], u: f64) -> Result<f64, NurbsError> {
        let dim = c1.len();
        if dim <= 4 {
            let mut t = [0.0_f64; 4];
            let Some(speed) = safe_unit_vec(c1, &mut t[..dim]) else {
                return Err(NurbsError::ZeroTangent { u });
            };
            let mut c2_dot_t = 0.0;
            for d in 0..dim {
                c2_dot_t += c2[d] * t[d];
            }
            let mut perp = [0.0_f64; 4];
            for d in 0..dim {
                perp[d] = c2[d] - c2_dot_t * t[d];
            }
            let perp_norm = safe_norm(&perp[..dim]);
            Ok((perp_norm / speed) / speed)
        } else {
            let mut t = vec![0.0_f64; dim];
            let Some(speed) = safe_unit_vec(c1, &mut t) else {
                return Err(NurbsError::ZeroTangent { u });
            };
            let mut c2_dot_t = 0.0;
            for d in 0..dim {
                c2_dot_t += c2[d] * t[d];
            }
            let mut perp = vec![0.0_f64; dim];
            for d in 0..dim {
                perp[d] = c2[d] - c2_dot_t * t[d];
            }
            let perp_norm = safe_norm(&perp);
            Ok((perp_norm / speed) / speed)
        }
    }

    fn signed_curvature_2d_from_ders(c1: &[f64], c2: &[f64], u: f64) -> Result<f64, NurbsError> {
        let mut t = [0.0_f64; 2];
        let Some(speed) = safe_unit_vec(&c1[..2], &mut t) else {
            return Err(NurbsError::ZeroTangent { u });
        };
        let cross = t[0] * c2[1] - t[1] * c2[0];
        Ok((cross / speed) / speed)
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
            return try_for_each_chunk_1(params, out, dim, work, |p_chunk, out_chunk| {
                self.tangent_chunk_prepared(prep, p_chunk, side, out_chunk)
            });
        }
        try_for_each_chunk_1(params, out, dim, work, |p_chunk, out_chunk| {
            self.tangent_chunk(p_chunk, side, out_chunk)
        })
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
            return try_for_each_chunk_1(params, out, 1, work, |p_chunk, out_chunk| {
                self.curvature_chunk_prepared(prep, p_chunk, side, out_chunk, false)
            });
        }
        try_for_each_chunk_1(params, out, 1, work, |p_chunk, out_chunk| {
            self.curvature_chunk(p_chunk, side, out_chunk, false)
        })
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
            return try_for_each_chunk_1(params, out, 1, work, |p_chunk, out_chunk| {
                self.curvature_chunk_prepared(prep, p_chunk, side, out_chunk, true)
            });
        }
        try_for_each_chunk_1(params, out, 1, work, |p_chunk, out_chunk| {
            self.curvature_chunk(p_chunk, side, out_chunk, true)
        })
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
        Ok(safe_norm(c1))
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
        let h = b - a;
        let max_abs_ab = a.abs().max(b.abs());
        if !h.is_finite() || !(1e-30..=1e30).contains(&h) || max_abs_ab > 1e4 * h {
            let p = self.degree;
            let n = self.num_ctrlpts() - 1;
            let span = crate::basis::find_span_side(n, p, a, &self.knots, Side::Right)?;
            let base = span - p;
            let rescaled = if h.is_finite() && h > 0.0 {
                let mut max_neighbor = h;
                for i in 0..(2 * p + 2) {
                    let dk = (self.knots[base + i] - a).abs();
                    if dk.is_finite() && dk > max_neighbor {
                        max_neighbor = dk;
                    }
                }
                let scale = if max_neighbor / h <= 1e200 {
                    h
                } else {
                    max_neighbor * 1e-150
                };
                if scale.is_finite() && scale > 0.0 {
                    let mut local_knots = Vec::with_capacity(2 * p + 2);
                    for i in 0..(2 * p + 2) {
                        let k_val = self.knots[base + i];
                        let d_raw = k_val - a;
                        let scaled = if d_raw.is_finite() {
                            d_raw / scale
                        } else {
                            (0.5 * k_val - 0.5 * a) / (0.5 * scale)
                        };
                        local_knots.push(scaled);
                    }
                    let t_start = 0.0_f64.clamp(local_knots[p], local_knots[p + 1]);
                    let t_end = (h / scale).clamp(local_knots[p], local_knots[p + 1]);
                    Some((local_knots, t_start, t_end))
                } else {
                    None
                }
            } else {
                let half_sub = 0.5 * b - 0.5 * a;
                if half_sub.is_finite() && half_sub > 0.0 {
                    let mut max_neighbor_half = half_sub;
                    for i in 0..(2 * p + 2) {
                        let dh = (0.5 * self.knots[base + i] - 0.5 * a).abs();
                        if dh.is_finite() && dh > max_neighbor_half {
                            max_neighbor_half = dh;
                        }
                    }
                    let scale_half = if max_neighbor_half / half_sub <= 1e200 {
                        half_sub
                    } else {
                        max_neighbor_half * 1e-150
                    };
                    if scale_half.is_finite() && scale_half > 0.0 {
                        let mut local_knots = Vec::with_capacity(2 * p + 2);
                        for i in 0..(2 * p + 2) {
                            let k_val = self.knots[base + i];
                            let d_raw = k_val - a;
                            let scaled = if d_raw.is_finite() {
                                (0.5 * d_raw) / scale_half
                            } else {
                                (0.5 * k_val - 0.5 * a) / scale_half
                            };
                            local_knots.push(scaled);
                        }
                        let t_start = 0.0_f64.clamp(local_knots[p], local_knots[p + 1]);
                        let t_end = (half_sub / scale_half).clamp(local_knots[p], local_knots[p + 1]);
                        Some((local_knots, t_start, t_end))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some((local_knots, t_start, t_end)) = rescaled {
                let local_cp = self.ctrlpts[base * self.dim..(span + 1) * self.dim].to_vec();
                let local_w = self.weights.as_ref().map(|w| w[base..=span].to_vec());
                if let Ok(local_crv) = NurbsCurve::new(p, self.dim, local_cp, local_knots, local_w)
                {
                    let mut local_scratch = local_crv.new_ders_scratch(1)?;
                    let mut eval_err: Option<NurbsError> = None;
                    let res = adaptive_gauss_kronrod(
                        |t| match local_crv.speed_at_with_scratch(
                            t,
                            Side::Right,
                            &mut local_scratch,
                        ) {
                            Ok(spd) => spd,
                            Err(e) => {
                                if eval_err.is_none() {
                                    eval_err = Some(e);
                                }
                                0.0
                            }
                        },
                        t_start,
                        t_end,
                        tol,
                        20,
                    )?;
                    if let Some(e) = eval_err {
                        return Err(e);
                    }
                    return Ok(res.value);
                }
            }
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
        let (sa, sb) = prep.segment_bounds(seg);
        let h = sb - sa;
        let t_a = if a <= sa { 0.0 } else { ((a - sa) / h).clamp(0.0, 1.0) };
        let t_b = if b >= sb { 1.0 } else { ((b - sa) / h).clamp(0.0, 1.0) };
        if t_b <= t_a {
            return Ok(0.0);
        }
        let t_tol = (tol / h).clamp(f64::MIN_POSITIVE, f64::MAX);
        let res = adaptive_gauss_kronrod_batch15(
            |t_nodes, speeds| prep.speeds_in_segment_t_15(seg, t_nodes, speeds),
            t_a,
            t_b,
            t_tol,
            20,
        )?;
        Ok(res.value * h)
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
        let x_tol = span_x_tol(span.a, span.b, span.seg_len, tol);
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
            x_tol,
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
        prep.validate_curve(self)?;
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
        let mut total = 0.0;
        for seg in 0..prep.num_segments() {
            let (sa, sb) = prep.segment_bounds(seg);
            let a = sa.max(u0);
            let b = sb.min(u1);
            if b > a {
                let frac = span_fraction(a, b, u0, u1);
                let sub_tol = (tol * frac).max(tol * 1e-6).max(f64::MIN_POSITIVE);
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

        if let Some(prep) = PreparedCurve::try_build(self, 1) {
            let mut total = 0.0;
            for seg in 0..prep.num_segments() {
                let (sa, sb) = prep.segment_bounds(seg);
                let a = sa.max(u0);
                let b = sb.min(u1);
                if b > a {
                    let frac = span_fraction(a, b, u0, u1);
                    let sub_tol = (tol * frac).max(tol * 1e-6).max(f64::MIN_POSITIVE);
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
            let frac = span_fraction(a, b, u0, u1);
            let sub_tol = (tol * frac).max(tol * 1e-6).max(f64::MIN_POSITIVE);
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

        let x_tol = span_x_tol(span.a, span.b, span.seg_len, tol);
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
            x_tol,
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

        let quad_tol = (tol * 0.05).max(f64::MIN_POSITIVE);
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
                    if target_length <= cum_len * (1.0 + 1e-10) {
                        return Ok(u_max);
                    }
                    return Err(NurbsError::InvalidRange {
                        reason: "target_length exceeds total curve arc length",
                    });
                }
            };

            let frac = (local_target / span.seg_len.max(f64::MIN_POSITIVE)).clamp(0.0, 1.0);
            let u0 = lerp_u(span.a, span.b, frac);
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
                if target_length <= cum_len * (1.0 + 1e-10) {
                    return Ok(u_max);
                }
                return Err(NurbsError::InvalidRange {
                    reason: "target_length exceeds total curve arc length",
                });
            }
        };

        let frac = (local_target / span.seg_len.max(f64::MIN_POSITIVE)).clamp(0.0, 1.0);
        let u0 = lerp_u(span.a, span.b, frac);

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

        let quad_tol = (tol * 0.05).max(f64::MIN_POSITIVE);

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

            #[cfg(feature = "parallel")]
            {
                let interior_count = num_samples - 2;
                let resample_work = self.eval_ders_work_per_item(1).saturating_mul(24);
                if crate::parallel::plan_parallel_chunk(interior_count, resample_work).is_some() {
                    let mut tasks: Vec<(usize, f64, f64, f64, f64)> =
                        Vec::with_capacity(interior_count);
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
                    try_for_each_chunk_1(&tasks, interior, 1, resample_work, |t_chunk, out_chunk| {
                        for (&(seg_idx, a, b, seg_len, local_target), dst) in
                            t_chunk.iter().zip(out_chunk.iter_mut())
                        {
                            let frac = (local_target / seg_len.max(f64::MIN_POSITIVE))
                                .clamp(0.0, 1.0);
                            let u0 = lerp_u(a, b, frac);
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
                        }
                        Ok::<(), NurbsError>(())
                    })?;
                    return Ok(params);
                }
            }

            let mut params = Vec::with_capacity(num_samples);
            params.push(u_min);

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
                let frac = (local_target / seg_len.max(f64::MIN_POSITIVE)).clamp(0.0, 1.0);
                let u0 = lerp_u(a, b, frac);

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
            let u0 = lerp_u(prev_u, b, frac);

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
        prep.validate_curve(self)?;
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
            try_for_each_chunk_1(
                &params,
                &mut out,
                self.dim,
                self.eval_work_per_item(),
                |u_chunk, out_chunk| p.eval_chunk(u_chunk, out_chunk),
            )?;
            out
        } else {
            self.eval_batch(&params)?
        };
        Ok((params, points))
    }
}
