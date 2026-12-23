use super::{CurveDersScratch, NurbsCurve, PreparedCurve};
use crate::basis::{ScaledF64, Side};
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
    let rel_tol = if seg_len > 0.0 {
        (f_tol / seg_len).clamp(1e-14, 1e-4)
    } else {
        1e-14
    };
    let ulp_floor = 4.0 * f64::EPSILON * a.abs().max(b.abs());
    (span_w * rel_tol * 1e-2)
        .max(ulp_floor)
        .max(f64::from_bits(1))
}

#[inline]
fn exact_pow2_divisor(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return 1.0;
    }
    let exp = (x.log2().floor() as i32).clamp(-1074, 1023);
    if exp >= -1022 {
        f64::from_bits(((exp + 1023) as u64) << 52)
    } else {
        f64::from_bits(1_u64 << ((exp + 1074) as u32))
    }
}

#[inline]
fn scaled_positive_tol(tol: f64, divisor: f64) -> f64 {
    let scaled = tol / divisor;
    if scaled.is_nan() || scaled <= 0.0 {
        1e-15
    } else if scaled.is_infinite() {
        f64::MAX
    } else {
        scaled
    }
}

#[inline]
fn scale_sub_tol(tol: f64, frac: f64) -> f64 {
    let scaled = tol * frac;
    if scaled > 0.0 && scaled.is_finite() {
        scaled
    } else {
        tol
    }
}

#[inline]
fn span_needs_rescale(
    coord_scale: f64,
    w_min: f64,
    w_max: f64,
    h: f64,
    max_abs_ab: f64,
) -> bool {
    if !h.is_finite()
        || !(1e-80..=1e80).contains(&coord_scale)
        || !(1e-30..=1e30).contains(&h)
        || !(1e-80..=1e80).contains(&w_min)
        || !(1e-80..=1e80).contains(&w_max)
        || max_abs_ab > 1e4 * h
    {
        return true;
    }
    let log_rate = coord_scale.log2() - h.log2();
    !(-260.0..=260.0).contains(&log_rate)
}

struct RescaledSpanCurve {
    curve: NurbsCurve,
    coord_divisor: f64,
    knot_origin: f64,
    knot_divisor: f64,
    half_mode: bool,
    t_start: f64,
    t_end: f64,
}

impl RescaledSpanCurve {
    #[inline]
    fn map_to_t(&self, u: f64) -> f64 {
        if self.half_mode {
            let d = u - self.knot_origin;
            if d.is_finite() {
                (0.5 * d) / self.knot_divisor
            } else {
                (0.5 * u - 0.5 * self.knot_origin) / self.knot_divisor
            }
        } else {
            let d = u - self.knot_origin;
            if d.is_finite() {
                d / self.knot_divisor
            } else {
                (0.5 * u - 0.5 * self.knot_origin) / (0.5 * self.knot_divisor)
            }
        }
    }

    #[inline]
    fn map_from_t(&self, t: f64) -> f64 {
        let step = t * self.knot_divisor;
        if self.half_mode {
            (self.knot_origin + step) + step
        } else {
            self.knot_origin + step
        }
    }
}

enum RescaledSpan {
    Zero,
    Curve(RescaledSpanCurve),
    Fallback,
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

    // At a clamped endpoint let V=P1-P0 and A=P2-P0 in inward order.
    // C'=alpha V and C''=beta A + gamma V. Form V wedge A before
    // rounding the weighted derivatives: gamma cancels identically.
    // beta/alpha² = (p-1)/p * h1/h2 * w0*w2/w1², where h1,h2
    // measure the first two knot distances from the endpoint.
    fn endpoint_curvature(&self, u: f64, signed: bool) -> Option<Result<f64, NurbsError>> {
        let p = self.degree;
        let n = self.num_ctrlpts();
        let (start, end) = self.domain();
        let reverse = if u == start && self.knots[0] == start {
            false
        } else if u == end && self.knots[self.knots.len() - 1] == end {
            true
        } else {
            return None;
        };
        if p < 2 {
            return None;
        }
        let s = ScaledF64::from_f64;
        let idx = |i| if reverse { n - 1 - i } else { i };
        let distance = |i| {
            if reverse {
                s(u).sub(s(self.knots[n - i]))
            } else {
                s(self.knots[p + i]).sub(s(u))
            }
        };
        let h1 = distance(1);
        if !h1.larger_abs(ScaledF64::ZERO) {
            return None;
        }
        let mut factor = s((p - 1) as f64).div(s(p as f64)).mul(h1).div(distance(2));
        if let Some(w) = &self.weights {
            let w1 = s(w[idx(1)]);
            factor = factor.mul(s(w[idx(0)])).mul(s(w[idx(2)])).div(w1.mul(w1));
        }
        if signed && reverse {
            factor = factor.mul(s(-1.0));
        }
        let point = |i: usize, j: usize| s(self.ctrlpts[idx(i) * self.dim + j]);
        let delta = |i, j| point(i, j).sub(point(0, j));
        let mut stack = [0.; 4];
        let mut heap;
        let v = if self.dim <= 4 {
            &mut stack[..self.dim]
        } else {
            heap = vec![0.; self.dim];
            &mut heap[..]
        };
        // Only the direction uses rounded differences. Keep the scale and
        // minors in extended range even if a subtraction exceeds f64::MAX.
        let mut largest = ScaledF64::ZERO;
        for j in 0..self.dim {
            let x = delta(1, j);
            if x.larger_abs(largest) {
                largest = if x.to_f64().is_sign_negative() {
                    s(-1.).mul(x)
                } else {
                    x
                };
            }
        }
        if !largest.larger_abs(ScaledF64::ZERO) {
            return Some(Err(NurbsError::ZeroTangent { u }));
        }
        for (j, x) in v.iter_mut().enumerate() {
            *x = delta(1, j).div(largest).to_f64();
        }
        // With v = V / largest the cubic speed divisor loses largest³.
        factor = factor.div(largest.mul(largest).mul(largest));
        Some(self.curvature_from_minors(v, u, signed, |i, j| {
            delta(1, i)
                .mul(delta(2, j))
                .sub(delta(1, j).mul(delta(2, i)))
                .mul(factor)
        }))
    }

    fn curvature_at(
        &self,
        u: f64,
        side: Side,
        signed: bool,
        ders: &[f64],
    ) -> Result<f64, NurbsError> {
        if let Some(result) = self.endpoint_curvature(u, signed) {
            return result;
        }
        let v = &ders[self.dim..2 * self.dim];
        let a = &ders[2 * self.dim..3 * self.dim];
        let s = ScaledF64::from_f64;
        let k = self.curvature_from_minors(v, u, signed, |i, j| {
            s(v[i]).mul(s(a[j])).sub(s(v[j]).mul(s(a[i])))
        })?;
        if self.degree >= 2 {
            let speed = v[crate::simd::dominant_basis(v)].abs();
            let accel = a[crate::simd::dominant_basis(a)].abs();
            // Revisit only near-parallel jets (at least half the significand
            // lost) whose curvature roundoff can be amplified by >12 bits
            // in local control-polygon units. Neither test sets k to zero.
            if k.abs() * speed * speed < f64::EPSILON.sqrt() * accel {
                let p = self.degree;
                let first =
                    crate::basis::find_span_side(self.num_ctrlpts() - 1, p, u, &self.knots, side)?
                        - p;
                let cp = &self.ctrlpts[first * self.dim..(first + p + 1) * self.dim];
                let extent = cp
                    .iter()
                    .enumerate()
                    .fold(0.0_f64, |m, (i, x)| m.max((x - cp[i % self.dim]).abs()));
                if s(accel)
                    .mul(s(extent))
                    .larger_abs(s(speed).mul(s(speed)).mul(s(4096.)))
                {
                    return self.exact_curvature(u, first, cp, signed);
                }
            }
        }
        Ok(k)
    }

    // The integer quotient visitor gives numerator rows V and A over W²
    // and W³. Parameter units cancel in curvature, leaving W / coord_unit.
    // Contract and form the minors before converting to floating point.
    #[cold]
    fn exact_curvature(
        &self,
        u: f64,
        first: usize,
        cp: &[f64],
        signed: bool,
    ) -> Result<f64, NurbsError> {
        use num_bigint::BigInt;
        let p = self.degree;
        let (rows, unit) = crate::basis::integer_basis_jet(first, p, &self.knots, u, 2);
        let (grid, coord_unit) = crate::basis::integer_grid(cp.iter().copied());
        let ones;
        let weights = if let Some(w) = &self.weights {
            &w[first..=first + p]
        } else {
            ones = vec![1.; p + 1];
            &ones
        };
        let mut jet = Vec::<BigInt>::with_capacity(2 * self.dim);
        let mut w = ScaledF64::ZERO;
        crate::homog::integer_quotient_rows(
            rows,
            unit,
            weights,
            2,
            Some(&mut |k, row, power, _| {
                if k == 0 {
                    w = ScaledF64::from_integer(power, -coord_unit);
                } else {
                    for d in 0..self.dim {
                        jet.push(
                            row.iter()
                                .zip(grid[d..].iter().step_by(self.dim))
                                .map(|(a, b)| a * b)
                                .sum(),
                        );
                    }
                }
            }),
        );
        let (v, a) = jet.split_at(self.dim);
        let bits = v.iter().map(BigInt::bits).max().unwrap_or(0) as i32;
        let direction: Vec<_> = v
            .iter()
            .map(|x| ScaledF64::from_integer(x, -bits).to_f64())
            .collect();
        self.curvature_from_minors(&direction, u, signed, |i, j| {
            ScaledF64::from_integer(&(&v[i] * &a[j] - &v[j] * &a[i]), -3 * bits).mul(w)
        })
    }

    fn curvature_from_minors(
        &self,
        v: &[f64],
        u: f64,
        signed: bool,
        minor: impl Fn(usize, usize) -> ScaledF64,
    ) -> Result<f64, NurbsError> {
        let dim = v.len();
        let mut stack = [0.0; 8];
        let mut heap;
        let buf = if dim <= 4 {
            &mut stack[..2 * dim]
        } else {
            heap = vec![0.0; 2 * dim];
            &mut heap[..]
        };
        let (t, r) = buf.split_at_mut(dim);
        safe_unit_vec(v, t).ok_or(NurbsError::ZeroTangent { u })?;
        // Positive weights change the speed along a linear span only.
        // Validate the selected one-sided tangent before using this identity.
        if self.degree == 1 {
            return Ok(0.0);
        }
        let p = crate::simd::dominant_basis(v);
        let s = ScaledF64::from_f64;
        let pivot = s(v[p]);
        let speed = pivot.div(s(t[p]));
        if dim == 2 {
            let k = minor(0, 1).div(speed.mul(speed).mul(speed)).to_f64();
            return Ok(if signed { k } else { k.abs() });
        }
        // r = v[p] a - a[p] v. Its perpendicular part is v[p] a_perp.
        let divisor = pivot.mul(speed).mul(speed);
        let mut scale = 1.;
        for (i, x) in r.iter_mut().enumerate() {
            *x = minor(p, i).div(divisor).to_f64();
            if x.abs() > f64::MAX / (dim as f64 * 2.) {
                // The unprojected row or its dot product may overflow even
                // when the projected norm fits. Retry in power-of-two units.
                scale = f64::from_bits((1023 + 512) << 52);
                break;
            }
        }
        if scale != 1. {
            let scaled = divisor.mul(s(scale));
            for (i, x) in r.iter_mut().enumerate() {
                *x = minor(p, i).div(scaled).to_f64();
                if x.is_infinite() {
                    return Ok(f64::INFINITY);
                }
            }
        }
        let along = crate::param::dot(r, t);
        for (x, &ti) in r.iter_mut().zip(t.iter()) {
            *x -= along * ti;
        }
        Ok(safe_norm(r) * scale)
    }

    pub fn tangent(&self, u: f64) -> Result<Vec<f64>, NurbsError> {
        self.tangent_side(u, Side::Right)
    }

    pub fn tangent_side(&self, u: f64, side: Side) -> Result<Vec<f64>, NurbsError> {
        let mut scratch = self.new_ders_scratch(1)?;
        let _scale_h = self.eval_ders_rescaled_side_into_with_scratch(u, 1, side, &mut scratch)?;
        let dim = self.dim;
        let mut out = vec![0.0_f64; dim];
        Self::normalize_tangent_into(&scratch.out_buf[dim..2 * dim], u, &mut out)?;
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
        let prepared = if params.len() >= self.num_nonzero_spans() && !self.curve_needs_rescale(1.0) {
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
            let _scale_h =
                self.eval_ders_rescaled_side_into_with_scratch(u, 1, side, &mut scratch)?;
            Self::normalize_tangent_into(&scratch.out_buf[dim..2 * dim], u, sample_out)?;
        }
        Ok(())
    }

    pub fn curvature(&self, u: f64) -> Result<f64, NurbsError> {
        self.curvature_side(u, Side::Right)
    }

    pub fn curvature_side(&self, u: f64, side: Side) -> Result<f64, NurbsError> {
        let mut scratch = self.new_ders_scratch(2)?;
        let _scale_h = self.eval_ders_rescaled_side_into_with_scratch(u, 2, side, &mut scratch)?;
        self.curvature_at(u, side, false, &scratch.out_buf)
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
        let prepared = if params.len() >= self.num_nonzero_spans() && !self.curve_needs_rescale(1.0) {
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
        let mut scratch = self.new_ders_scratch(2)?;
        let _scale_h = self.eval_ders_rescaled_side_into_with_scratch(u, 2, side, &mut scratch)?;
        self.curvature_at(u, side, true, &scratch.out_buf)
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
        let prepared = if params.len() >= self.num_nonzero_spans() && !self.curve_needs_rescale(1.0) {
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
        let mut stack = [0.; 12];
        let mut heap;
        let ders = if dim <= 4 {
            &mut stack[..3 * dim]
        } else {
            heap = vec![0.; 3 * dim];
            &mut heap[..]
        };
        for (&u, slot) in params.iter().zip(out.iter_mut()) {
            prep.eval_ders_side_into(u, 2, side, ders, &mut hint)?;
            *slot = self.curvature_at(u, side, signed_2d, ders)?;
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
        let mut scratch = self.new_ders_scratch(2)?;
        for (&u, slot) in params.iter().zip(out.iter_mut()) {
            let _scale_h =
                self.eval_ders_rescaled_side_into_with_scratch(u, 2, side, &mut scratch)?;
            *slot = self.curvature_at(u, side, signed_2d, &scratch.out_buf)?;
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

    fn curve_coord_and_weight_scale(&self) -> (f64, f64, f64) {
        let mut max_p = 0.0_f64;
        for pt in self.ctrlpts.chunks_exact(self.dim) {
            let r = safe_norm(pt);
            if r > max_p {
                max_p = r;
            }
        }
        let (w_min, w_max) = match self.weights {
            Some(ref ws) => {
                let mut lo = f64::INFINITY;
                let mut hi = 0.0_f64;
                for &w in ws {
                    if w < lo {
                        lo = w;
                    }
                    if w > hi {
                        hi = w;
                    }
                }
                (lo, hi)
            }
            None => (1.0, 1.0),
        };
        (max_p, w_min, w_max)
    }

    fn curve_needs_rescale(&self, tol: f64) -> bool {
        if tol <= 1e-290 {
            return true;
        }
        let (coord_scale, w_min, w_max) = self.curve_coord_and_weight_scale();
        if coord_scale == 0.0 {
            return false;
        }
        if !(1e-80..=1e80).contains(&coord_scale)
            || !(1e-80..=1e80).contains(&w_min)
            || !(1e-80..=1e80).contains(&w_max)
        {
            return true;
        }
        for i in self.degree..self.num_ctrlpts() {
            let ka = self.knots[i];
            let kb = self.knots[i + 1];
            if kb > ka {
                let h = kb - ka;
                if span_needs_rescale(coord_scale, w_min, w_max, h, ka.abs().max(kb.abs())) {
                    return true;
                }
            }
        }
        false
    }

    fn build_rescaled_span_curve(&self, a: f64, b: f64) -> Result<RescaledSpan, NurbsError> {
        let p = self.degree;
        let n = self.num_ctrlpts() - 1;
        let span = crate::basis::find_span_side(n, p, a, &self.knots, Side::Right)?;
        let base = span - p;
        let cp_slice = &self.ctrlpts[base * self.dim..(span + 1) * self.dim];
        let first_pt = &cp_slice[..self.dim];
        if cp_slice.chunks_exact(self.dim).skip(1).all(|pt| pt == first_pt) {
            return Ok(RescaledSpan::Zero);
        }

        let h = b - a;
        let h_span = self.knots[span + 1] - self.knots[span];
        let (local_knots, knot_divisor, half_mode, t_start, t_end) =
            if h.is_finite() && h > 0.0 && h_span.is_finite() && h_span > 0.0 {
                let mut max_neighbor = h_span;
                for i in 0..(2 * p + 2) {
                    let dk = (self.knots[base + i] - a).abs();
                    if dk.is_finite() && dk > max_neighbor {
                        max_neighbor = dk;
                    }
                }
                let base_scale = exact_pow2_divisor(h_span);
                let scale = if max_neighbor / base_scale <= 1e200 {
                    base_scale
                } else {
                    max_neighbor * 1e-150
                };
                if !scale.is_finite() || scale <= 0.0 {
                    return Ok(RescaledSpan::Fallback);
                }
                let mut knots_out = Vec::with_capacity(2 * p + 2);
                for i in 0..(2 * p + 2) {
                    let k_val = self.knots[base + i];
                    let d_raw = k_val - a;
                    let scaled = if d_raw.is_finite() {
                        d_raw / scale
                    } else {
                        (0.5 * k_val - 0.5 * a) / (0.5 * scale)
                    };
                    knots_out.push(scaled);
                }
                let ts = 0.0_f64.clamp(knots_out[p], knots_out[p + 1]);
                let te = (h / scale).clamp(knots_out[p], knots_out[p + 1]);
                (knots_out, scale, false, ts, te)
            } else {
                let half_sub = 0.5 * b - 0.5 * a;
                let half_span = 0.5 * self.knots[span + 1] - 0.5 * self.knots[span];
                if !half_sub.is_finite()
                    || half_sub <= 0.0
                    || !half_span.is_finite()
                    || half_span <= 0.0
                {
                    return Ok(RescaledSpan::Fallback);
                }
                let mut max_neighbor_half = half_span;
                for i in 0..(2 * p + 2) {
                    let dh = (0.5 * self.knots[base + i] - 0.5 * a).abs();
                    if dh.is_finite() && dh > max_neighbor_half {
                        max_neighbor_half = dh;
                    }
                }
                let base_scale_half = exact_pow2_divisor(half_span);
                let scale_half = if max_neighbor_half / base_scale_half <= 1e200 {
                    base_scale_half
                } else {
                    max_neighbor_half * 1e-150
                };
                if !scale_half.is_finite() || scale_half <= 0.0 {
                    return Ok(RescaledSpan::Fallback);
                }
                let mut knots_out = Vec::with_capacity(2 * p + 2);
                for i in 0..(2 * p + 2) {
                    let k_val = self.knots[base + i];
                    let d_raw = k_val - a;
                    let scaled = if d_raw.is_finite() {
                        (0.5 * d_raw) / scale_half
                    } else {
                        (0.5 * k_val - 0.5 * a) / scale_half
                    };
                    knots_out.push(scaled);
                }
                let ts = 0.0_f64.clamp(knots_out[p], knots_out[p + 1]);
                let te = (half_sub / scale_half).clamp(knots_out[p], knots_out[p + 1]);
                (knots_out, scale_half, true, ts, te)
            };

        if t_end <= t_start || !local_knots.iter().all(|k| k.is_finite()) {
            return Ok(RescaledSpan::Zero);
        }

        let mut local_max_p = 0.0_f64;
        for pt in cp_slice.chunks_exact(self.dim) {
            let r = safe_norm(pt);
            if r > local_max_p {
                local_max_p = r;
            }
        }
        let coord_divisor = exact_pow2_divisor(local_max_p);
        let local_cp: Vec<f64> = cp_slice.iter().map(|&v| v / coord_divisor).collect();
        let local_w = self.weights.as_ref().map(|ws| {
            let w_slice = &ws[base..=span];
            let max_w = w_slice.iter().copied().fold(0.0_f64, f64::max);
            let w_div = exact_pow2_divisor(max_w);
            let scaled: Vec<f64> = w_slice.iter().map(|&w| w / w_div).collect();
            if scaled.iter().all(|&w| w > 0.0 && w.is_finite()) {
                scaled
            } else {
                w_slice.to_vec()
            }
        });

        match NurbsCurve::new(p, self.dim, local_cp, local_knots, local_w) {
            Ok(curve) => Ok(RescaledSpan::Curve(RescaledSpanCurve {
                curve,
                coord_divisor,
                knot_origin: a,
                knot_divisor,
                half_mode,
                t_start,
                t_end,
            })),
            Err(_) => Ok(RescaledSpan::Fallback),
        }
    }

    fn arc_length_span_raw(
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
        if !res.value.is_finite() {
            return Err(NurbsError::InvalidQuadrature {
                reason: "arc_length quadrature produced a non-finite value",
            });
        }
        Ok(res.value)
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
        let (coord_scale, w_min, w_max) = self.curve_coord_and_weight_scale();
        if coord_scale == 0.0 {
            return Ok(0.0);
        }
        let h = b - a;
        let max_abs_ab = a.abs().max(b.abs());
        if span_needs_rescale(coord_scale, w_min, w_max, h, max_abs_ab) {
            match self.build_rescaled_span_curve(a, b)? {
                RescaledSpan::Zero => return Ok(0.0),
                RescaledSpan::Curve(rs) => {
                    let mut local_scratch = rs.curve.new_ders_scratch(1)?;
                    let local_tol = scaled_positive_tol(tol, rs.coord_divisor);
                    let val = rs.curve.arc_length_span_raw(
                        rs.t_start,
                        rs.t_end,
                        local_tol,
                        &mut local_scratch,
                    )?;
                    return Ok(val * rs.coord_divisor);
                }
                RescaledSpan::Fallback => {}
            }
        }
        self.arc_length_span_raw(a, b, tol, scratch)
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
        let t_tol = {
            let s = tol / h;
            if s > 0.0 && s.is_finite() {
                s
            } else if s.is_infinite() {
                f64::MAX
            } else {
                tol
            }
        };
        let res = adaptive_gauss_kronrod_batch15(
            |t_nodes, speeds| prep.speeds_in_segment_t_15(seg, t_nodes, speeds),
            t_a,
            t_b,
            t_tol,
            20,
        )?;
        if !res.value.is_finite() {
            return Err(NurbsError::InvalidQuadrature {
                reason: "arc_length quadrature produced a non-finite value",
            });
        }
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
        if prep.max_order() < 1 || self.curve_needs_rescale(tol) {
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
                let sub_tol = scale_sub_tol(tol, frac);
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

        if !self.curve_needs_rescale(tol) {
            if let Some(prep) = PreparedCurve::try_build(self, 1) {
                let mut total = 0.0;
                for seg in 0..prep.num_segments() {
                    let (sa, sb) = prep.segment_bounds(seg);
                    let a = sa.max(u0);
                    let b = sb.min(u1);
                    if b > a {
                        let frac = span_fraction(a, b, u0, u1);
                        let sub_tol = scale_sub_tol(tol, frac);
                        total += Self::arc_length_span_prepared(&prep, seg, a, b, sub_tol)?;
                    }
                }
                return Ok(total);
            }
        }

        let breaks = self.span_breakpoints(u0, u1);
        let mut scratch = self.new_ders_scratch(1)?;

        let mut total = 0.0;
        for w in breaks.windows(2) {
            let (a, b) = (w[0], w[1]);
            let frac = span_fraction(a, b, u0, u1);
            let sub_tol = scale_sub_tol(tol, frac);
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

        let (coord_scale, w_min, w_max) = self.curve_coord_and_weight_scale();
        let h = span.b - span.a;
        let max_abs_ab = span.a.abs().max(span.b.abs());
        if span_needs_rescale(coord_scale, w_min, w_max, h, max_abs_ab) {
            if let RescaledSpan::Curve(rs) = self.build_rescaled_span_curve(span.a, span.b)? {
                let mut local_scratch = rs.curve.new_ders_scratch(1)?;
                let target_local = local_target / rs.coord_divisor;
                let seg_len_local = span.seg_len / rs.coord_divisor;
                let tol_local = scaled_positive_tol(tol, rs.coord_divisor);
                let quad_tol_local = scaled_positive_tol(quad_tol, rs.coord_divisor);
                let u0_local = rs.map_to_t(u0).clamp(rs.t_start, rs.t_end);
                let x_tol_local = span_x_tol(rs.t_start, rs.t_end, seg_len_local, tol_local);
                let root = safeguarded_newton_1d(
                    |t| {
                        let f = rs.curve.arc_length_span_raw(
                            rs.t_start,
                            t,
                            quad_tol_local,
                            &mut local_scratch,
                        )? - target_local;
                        let side = if t == rs.t_end {
                            Side::Left
                        } else {
                            Side::Right
                        };
                        let df = rs
                            .curve
                            .speed_at_with_scratch(t, side, &mut local_scratch)?;
                        Ok((f, df))
                    },
                    rs.t_start,
                    rs.t_end,
                    u0_local,
                    x_tol_local,
                    tol_local,
                    64,
                )?;
                if !root.converged {
                    return Err(NurbsError::ConvergenceFailure {
                        reason: "arc-length Newton-bisection did not converge",
                        iterations: root.iterations,
                    });
                }
                return Ok(rs.map_from_t(root.x).clamp(span.a, span.b));
            }
        }

        let x_tol = span_x_tol(span.a, span.b, span.seg_len, tol);
        let root = safeguarded_newton_1d(
            |u| {
                let f = self.arc_length_span_raw(span.a, u, quad_tol, scratch)? - local_target;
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

        let quad_tol = scale_sub_tol(tol, 0.05);
        let zero_poly = self.has_zero_control_polygon();

        if !self.curve_needs_rescale(tol) {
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
                        bracket = Some((
                            seg,
                            SpanArcBracket { a, b, seg_len },
                            target_length - cum_len,
                        ));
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

                let frac = if span.seg_len > 0.0 {
                    (local_target / span.seg_len).clamp(0.0, 1.0)
                } else {
                    0.0
                };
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

        let frac = if span.seg_len > 0.0 {
            (local_target / span.seg_len).clamp(0.0, 1.0)
        } else {
            0.0
        };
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

        let quad_tol = scale_sub_tol(tol, 0.05);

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
                            let frac = if seg_len > 0.0 {
                                (local_target / seg_len).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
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
                let frac = if seg_len > 0.0 {
                    (local_target / seg_len).clamp(0.0, 1.0)
                } else {
                    0.0
                };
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
            let rem_len = seg_len - prev_local;
            let frac = if rem_len > 0.0 {
                ((local_target - prev_local) / rem_len).clamp(0.0, 1.0)
            } else {
                0.0
            };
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
        let prep = if self.curve_needs_rescale(tol) {
            None
        } else {
            PreparedCurve::try_build(self, 1)
        };
        self.arc_length_params_with_prepared(num_samples, tol, prep.as_ref())
    }

    pub fn resample_arc_length_with_prepared(
        &self,
        prep: &PreparedCurve,
        num_samples: usize,
        tol: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), NurbsError> {
        prep.validate_curve(self)?;
        if prep.max_order() < 1 || self.curve_needs_rescale(tol) {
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
        let prep = if self.curve_needs_rescale(tol) {
            None
        } else {
            PreparedCurve::try_build(self, 1)
        };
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

#[cfg(test)]
mod arc_length_scale_tests {
    use super::*;

    #[test]
    fn test_f10_small_scale_and_sharp_rational_arc_length() {
        let s = 1e-10_f64;
        let unit = NurbsCurve::from_points(
            2,
            &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap();
        let small = NurbsCurve::from_points(
            2,
            &[[0.0, 0.0], [s, 0.0], [s, s]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap();
        let tol_unit = 1e-10;
        let tol_small = tol_unit * s;
        let l_unit = unit.total_arc_length(tol_unit).unwrap();
        let l_small = small.total_arc_length(tol_small).unwrap();
        assert!(((l_small / s) - l_unit).abs() < 1e-11);

        let u_half = small.param_at_length(0.5 * l_small, tol_small).unwrap();
        assert!((u_half - 0.5).abs() < 1e-9, "u_half={u_half}");
        let params = small.arc_length_params(5, tol_small).unwrap();
        assert_eq!(params.len(), 5);
        for w in params.windows(2) {
            assert!(w[1] > w[0] + 0.05, "params={params:?}");
        }

        let sharp_unit = NurbsCurve::from_points(
            2,
            &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            Some(vec![1.0, 1e4, 1.0]),
        )
        .unwrap();
        let sharp_small = NurbsCurve::from_points(
            2,
            &[[0.0, 0.0], [s, 0.0], [s, s]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            Some(vec![1.0, 1e4, 1.0]),
        )
        .unwrap();
        let l_sharp_unit = sharp_unit.total_arc_length(1e-10).unwrap();
        let l_sharp_small = sharp_small.total_arc_length(1e-10 * s).unwrap();
        let rel_err = ((l_sharp_small / s) - l_sharp_unit).abs() / l_sharp_unit;
        assert!(rel_err < 1e-9, "rel_err={rel_err}");
    }

    #[test]
    fn test_f11_extreme_coord_to_span_ratios_and_subnormal() {
        let unit = NurbsCurve::from_points(
            2,
            &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap();
        let l_unit = unit.total_arc_length(1e-12).unwrap();

        for &(s, h) in &[(1e295_f64, 1e-25_f64), (1e-300_f64, 1e25_f64), (1e-310_f64, 1.0_f64)] {
            let crv = NurbsCurve::from_points(
                2,
                &[[0.0, 0.0], [s, 0.0], [s, s]],
                vec![0.0, 0.0, 0.0, h, h, h],
                None,
            )
            .unwrap();
            let tol = (1e-10 * s).max(f64::from_bits(1));
            let len = crv.total_arc_length(tol).unwrap();
            assert!(len.is_finite() && len > 0.0, "s={s}, h={h}: len={len}");
            let rel_err = (len / s - l_unit).abs() / l_unit;
            assert!(rel_err < 1e-8, "s={s}, h={h}: rel_err={rel_err}");

            let u_half = crv.param_at_length(0.5 * len, tol).unwrap();
            assert!(
                (u_half / h - 0.5).abs() < 1e-6,
                "s={s}, h={h}: u_half/h={}",
                u_half / h
            );
        }
    }
}

#[cfg(test)]
mod geometry_scale_tests {
    use super::*;

    #[test]
    fn test_f12_rescaled_curve_tangent_and_curvature() {
        let ctrlpts = [[0.0, 0.0], [0.3, 1.4], [1.1, 0.8], [2.0, -0.5]];
        let unit = NurbsCurve::from_points(
            3,
            &ctrlpts,
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap();
        let unit_3d = NurbsCurve::from_points(
            3,
            &[
                [0.0, 0.0, 0.0],
                [0.3, 1.4, 0.5],
                [1.1, 0.8, 1.2],
                [2.0, -0.5, 0.7],
            ],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap();

        for &h in &[1e-310_f64, 1e-154_f64, 1e300_f64] {
            let knots = vec![0.0, 0.0, 0.0, 0.0, h, h, h, h];
            let scaled = NurbsCurve::from_points(3, &ctrlpts, knots.clone(), None).unwrap();
            let scaled_3d = NurbsCurve::from_points(
                3,
                &[
                    [0.0, 0.0, 0.0],
                    [0.3, 1.4, 0.5],
                    [1.1, 0.8, 1.2],
                    [2.0, -0.5, 0.7],
                ],
                knots,
                None,
            )
            .unwrap();

            let u_ref = 0.5;
            let u_s = u_ref * h;

            let t_ref = unit.tangent(u_ref).unwrap();
            let t_s = scaled.tangent(u_s).unwrap();
            for d in 0..2 {
                assert!(
                    (t_s[d] - t_ref[d]).abs() < 1e-12,
                    "h={h} d={d} t_s={} t_ref={}",
                    t_s[d],
                    t_ref[d]
                );
            }

            let k_ref = unit.curvature(u_ref).unwrap();
            let k_s = scaled.curvature(u_s).unwrap();
            assert!((k_s - k_ref).abs() < 1e-12, "h={h} k_s={k_s} k_ref={k_ref}");

            let sk_ref = unit.signed_curvature_2d(u_ref).unwrap();
            let sk_s = scaled.signed_curvature_2d(u_s).unwrap();
            assert!(
                (sk_s - sk_ref).abs() < 1e-12,
                "h={h} sk_s={sk_s} sk_ref={sk_ref}"
            );

            let tb_ref = unit_3d.tangent_batch(&[0.25, 0.5, 0.75]).unwrap();
            let tb_s = scaled_3d
                .tangent_batch(&[0.25 * h, 0.5 * h, 0.75 * h])
                .unwrap();
            for (a, b) in tb_s.iter().zip(tb_ref.iter()) {
                assert!((a - b).abs() < 1e-12, "h={h} tb_s={a} tb_ref={b}");
            }

            let kb_ref = unit_3d.curvature_batch(&[0.25, 0.5, 0.75]).unwrap();
            let kb_s = scaled_3d
                .curvature_batch(&[0.25 * h, 0.5 * h, 0.75 * h])
                .unwrap();
            for (a, b) in kb_s.iter().zip(kb_ref.iter()) {
                assert!((a - b).abs() < 1e-12, "h={h} kb_s={a} kb_ref={b}");
            }

            let skb_ref = unit.signed_curvature_2d_batch(&[0.25, 0.5, 0.75]).unwrap();
            let skb_s = scaled
                .signed_curvature_2d_batch(&[0.25 * h, 0.5 * h, 0.75 * h])
                .unwrap();
            for (a, b) in skb_s.iter().zip(skb_ref.iter()) {
                assert!((a - b).abs() < 1e-12, "h={h} skb_s={a} skb_ref={b}");
            }
        }
    }
}
