use super::{CurveDersScratch, NurbsCurve, PreparedCurve, STACK_DEGREE_LIMIT};
use crate::basis::{
    all_basis_funs_into, ders_basis_funs_into, ders_basis_funs_rescaled_with_scratch, div_pow_k,
    find_span_from_hint, find_span_side, needs_ders_rescale, needs_scaled_basis, scaled_basis_jet,
    DersBasisScratch, Side, MAX_DERIV_ORDER,
};
use crate::error::NurbsError;
use crate::homog::{
    cp_needs_weight_norm, cp_scale_bounds, geometric_weight_scale, lift_strided_scaled,
    pow2_ceil_scale, rat_deriv_quotient_1d_unchecked, scaled_curve_jet,
};
use crate::knot::validate_knot_vector;
use crate::parallel::{try_for_each_chunk_1, try_for_each_indexed_chunk_mut};
use crate::simd::{contract_basis_ders_tile, dominant_basis};

const DERS_BASIS_OVERHEAD_WORK: usize = 24;

#[derive(Clone, Copy)]
enum JetUnits {
    Physical,
    Local,
}

#[inline]
fn active_weight_scale_ceil(
    basis0: &[f64],
    weights: &[f64],
    first: usize,
    force_normalize: bool,
) -> Option<(f64, bool, usize)> {
    // Use the largest rational basis contribution as the translation
    // origin. In particular, clamped endpoints use their active control.
    let mut anchor = 0;
    let mut peak = 0.0;
    let mut w_min = f64::INFINITY;
    let mut w_max = 0.0_f64;
    for (j, &n_j) in basis0.iter().enumerate() {
        if n_j != 0.0 {
            let wj = weights[first + j];
            let score = n_j * wj;
            if score > peak {
                peak = score;
                anchor = j;
            }
            if wj < w_min {
                w_min = wj;
            }
            if wj > w_max {
                w_max = wj;
            }
        }
    }
    if !w_max.is_finite() || w_max <= 0.0 {
        return None;
    }
    if !force_normalize && w_min >= 1e-30 && w_max <= 1e30 {
        Some((1.0, false, anchor))
    } else {
        let (s, extra_half, _) = pow2_ceil_scale(w_max);
        if peak < f64::MIN_POSITIVE {
            // Compare before subnormal rounding discards the ratios.
            peak = 0.0;
            for (j, &n) in basis0.iter().enumerate() {
                if n != 0.0 {
                    let score = n * (weights[first + j] / s);
                    if score > peak {
                        peak = score;
                        anchor = j;
                    }
                }
            }
        }
        Some((s, extra_half, anchor))
    }
}

#[inline]
fn scale_w_ceil(w: f64, scale: f64, inv_scale: f64, use_mul: bool, extra_half: bool) -> f64 {
    let v = scale_w(w, scale, inv_scale, use_mul);
    if extra_half {
        v * 0.5
    } else {
        v
    }
}

// Losing half the significand in a control difference can turn an
// adjacent-to-stationary derivative into an order-one relative error.
fn wide_control_range((max, min): (f64, f64)) -> bool {
    min < max * f64::EPSILON.sqrt()
}

#[inline]
fn scale_w(w: f64, scale: f64, inv_scale: f64, use_mul: bool) -> f64 {
    if scale == 1.0 {
        w
    } else if use_mul {
        w * inv_scale
    } else {
        w / scale
    }
}

#[inline]
fn span_shift_finite(ctrlpts: &[f64], first_cp: usize, count: usize, cp0: &[f64]) -> bool {
    let dim = cp0.len();
    for j in 0..count {
        let off = (first_cp + j) * dim;
        let cp = &ctrlpts[off..off + dim];
        for d in 0..dim {
            if !(cp[d] - cp0[d]).is_finite() {
                return false;
            }
        }
    }
    true
}

#[inline]
fn span_pts_equal(ctrlpts: &[f64], first_cp: usize, count: usize, dim: usize) -> bool {
    let cp0 = &ctrlpts[first_cp * dim..(first_cp + 1) * dim];
    for j in 1..count {
        let off = (first_cp + j) * dim;
        if &ctrlpts[off..off + dim] != cp0 {
            return false;
        }
    }
    true
}

#[inline]
fn unscale_curve_ders(
    out: &mut [f64],
    dim: usize,
    order: usize,
    scale_h: f64,
    context: &'static str,
) -> Result<(), NurbsError> {
    if scale_h == 1.0 {
        return Ok(());
    }
    for k in 1..=order {
        let row = &mut out[k * dim..(k + 1) * dim];
        for (d, val) in row.iter_mut().enumerate() {
            let unscaled = div_pow_k(*val, scale_h, k);
            if !unscaled.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context,
                    index: k * dim + d,
                    value: unscaled,
                });
            }
            *val = unscaled;
        }
    }
    Ok(())
}

impl NurbsCurve {
    // Geometry consumers retain local units for scale-invariant ratios.
    // Only physical derivative APIs should round a rescaled jet here.
    fn finish_physical_jet(
        &self,
        u: f64,
        side: Side,
        out: &mut [f64],
        order: usize,
        scale_h: f64,
    ) -> Result<(), NurbsError> {
        if near_physical_underflow(out, self.dim, scale_h) {
            let p = self.degree;
            let span = find_span_side(self.num_ctrlpts() - 1, p, u, &self.knots, side)?;
            extended_sample(
                &self.knots,
                u,
                span - p,
                p + 1,
                &self.ctrlpts,
                self.weights.as_deref(),
                self.dim,
                out,
                "eval_ders",
            )?;
            return Ok(());
        }
        unscale_curve_ders(out, self.dim, order, scale_h, "eval_ders")
    }

    #[inline]
    pub(crate) fn eval_ders_work_per_item(&self, order: usize) -> usize {
        let p1 = self.degree.saturating_add(1);
        let du1 = order.min(self.degree).saturating_add(1);
        let r = usize::from(self.weights.is_some());
        let order1 = order.saturating_add(1);

        let basis_work = p1
            .saturating_mul(p1)
            .saturating_add(du1.saturating_mul(du1).saturating_mul(p1));
        let accum_work = du1
            .saturating_mul(p1)
            .saturating_mul(self.dim.saturating_add(r));
        let quotient_work = if r == 1 {
            order1.saturating_mul(order1).saturating_mul(self.dim)
        } else {
            0
        };
        basis_work
            .saturating_add(accum_work)
            .saturating_add(quotient_work)
            .saturating_add(DERS_BASIS_OVERHEAD_WORK)
    }

    #[inline]
    pub(super) fn ders_stride(&self, order: usize) -> Result<usize, NurbsError> {
        if order > MAX_DERIV_ORDER {
            return Err(NurbsError::InvalidRange {
                reason: "derivative order exceeds maximum supported order (1024)",
            });
        }
        order
            .checked_add(1)
            .and_then(|rows| rows.checked_mul(self.dim))
            .ok_or(NurbsError::InvalidRange {
                reason: "derivative order or output size overflows usize",
            })
    }

    pub(crate) fn new_ders_scratch(&self, order: usize) -> Result<CurveDersScratch, NurbsError> {
        let stride = self.ders_stride(order)?;
        let du = order.min(self.degree);
        let ders_len = (du + 1) * (self.degree + 1);
        let (ad_buf, wd_buf) = if self.weights.is_some() {
            (vec![0.0_f64; stride], vec![0.0_f64; order + 1])
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(CurveDersScratch {
            ders_buf: vec![0.0_f64; ders_len],
            ad_buf,
            wd_buf,
            out_buf: Vec::new(),
            basis_scratch: DersBasisScratch::new(self.degree),
            hint: self.degree,
        })
    }

    pub fn eval_ders(&self, u: f64, order: usize) -> Result<Vec<f64>, NurbsError> {
        self.eval_ders_side(u, order, Side::Right)
    }

    pub fn eval_ders_side(&self, u: f64, order: usize, side: Side) -> Result<Vec<f64>, NurbsError> {
        let stride = self.ders_stride(order)?;
        let mut out = vec![0.0; stride];
        self.eval_ders_side_into(u, order, side, &mut out)?;
        Ok(out)
    }

    pub fn eval_ders_into(&self, u: f64, order: usize, out: &mut [f64]) -> Result<(), NurbsError> {
        self.eval_ders_side_into(u, order, Side::Right, out)
    }

    pub fn eval_ders_side_into(
        &self,
        u: f64,
        order: usize,
        side: Side,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let expected = self.ders_stride(order)?;
        if out.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: out.len(),
            });
        }
        let du = order.min(self.degree);
        let ders_len = (du + 1) * (self.degree + 1);
        let mut hint = self.degree;
        if ders_len <= 16 && expected <= 20 && order <= 4 {
            let mut ders_buf = [0.0_f64; 16];
            let mut ad_buf = [0.0_f64; 20];
            let mut wd_buf = [0.0_f64; 5];
            let scale_h = self.eval_ders_rescaled_with_buffers(
                JetUnits::Physical,
                u,
                order,
                side,
                out,
                &mut ders_buf[..ders_len],
                &mut ad_buf[..expected],
                &mut wd_buf[..=order],
                None,
                &mut hint,
            )?;
            return self.finish_physical_jet(u, side, out, order, scale_h);
        }
        if ders_len <= 85 && expected <= 20 && order <= 4 {
            let mut ders_buf = [0.0_f64; 85];
            let mut ad_buf = [0.0_f64; 20];
            let mut wd_buf = [0.0_f64; 5];
            let scale_h = self.eval_ders_rescaled_with_buffers(
                JetUnits::Physical,
                u,
                order,
                side,
                out,
                &mut ders_buf[..ders_len],
                &mut ad_buf[..expected],
                &mut wd_buf[..=order],
                None,
                &mut hint,
            )?;
            return self.finish_physical_jet(u, side, out, order, scale_h);
        }
        let mut scratch = self.new_ders_scratch(order)?;
        self.eval_ders_side_with_scratch(u, order, side, out, &mut scratch)
    }

    pub fn eval_ders_batch(&self, params: &[f64], order: usize) -> Result<Vec<f64>, NurbsError> {
        let stride = self.ders_stride(order)?;
        let total = params
            .len()
            .checked_mul(stride)
            .ok_or(NurbsError::InvalidRange {
                reason: "derivative batch output size overflows usize",
            })?;
        let mut out = vec![0.0; total];
        self.eval_ders_batch_into(params, order, &mut out)?;
        Ok(out)
    }

    pub fn eval_ders_batch_with_prepared_into(
        &self,
        prep: &PreparedCurve,
        params: &[f64],
        order: usize,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        prep.validate_curve(self)?;
        if order.min(self.degree) > prep.max_order() {
            return self.eval_ders_batch_into(params, order, out);
        }
        let stride = self.ders_stride(order)?;
        let expected = params
            .len()
            .checked_mul(stride)
            .ok_or(NurbsError::InvalidRange {
                reason: "derivative batch output size overflows usize",
            })?;
        if out.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: out.len(),
            });
        }
        if params.is_empty() {
            return Ok(());
        }
        try_for_each_chunk_1(
            params,
            out,
            stride,
            self.eval_ders_work_per_item(order),
            |u_chunk, out_chunk| prep.eval_ders_chunk(u_chunk, order, out_chunk),
        )
    }

    pub fn eval_ders_batch_into(
        &self,
        params: &[f64],
        order: usize,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let stride = self.ders_stride(order)?;
        let expected = params
            .len()
            .checked_mul(stride)
            .ok_or(NurbsError::InvalidRange {
                reason: "derivative batch output size overflows usize",
            })?;
        if out.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: out.len(),
            });
        }
        if params.is_empty() {
            return Ok(());
        }

        let prepared = if params.len() >= self.num_nonzero_spans() {
            PreparedCurve::try_build(self, order)
        } else {
            None
        };

        if let Some(ref prep) = prepared {
            return try_for_each_chunk_1(
                params,
                out,
                stride,
                self.eval_ders_work_per_item(order),
                |u_chunk, out_chunk| prep.eval_ders_chunk(u_chunk, order, out_chunk),
            );
        }

        try_for_each_chunk_1(
            params,
            out,
            stride,
            self.eval_ders_work_per_item(order),
            |u_chunk, out_chunk| self.eval_ders_chunk(u_chunk, order, out_chunk),
        )
    }

    pub(crate) fn eval_ders_chunk(
        &self,
        params: &[f64],
        order: usize,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let stride = self.ders_stride(order)?;
        let mut scratch = self.new_ders_scratch(order)?;
        for (&u, sample_out) in params.iter().zip(out.chunks_exact_mut(stride)) {
            self.eval_ders_side_with_scratch(u, order, Side::Right, sample_out, &mut scratch)?;
        }
        Ok(())
    }

    pub(crate) fn eval_ders_side_with_scratch(
        &self,
        u: f64,
        order: usize,
        side: Side,
        out: &mut [f64],
        scratch: &mut CurveDersScratch,
    ) -> Result<(), NurbsError> {
        let expected = self.ders_stride(order)?;
        if out.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: out.len(),
            });
        }
        let du = order.min(self.degree);
        let ders_len = (du + 1) * (self.degree + 1);
        if scratch.ders_buf.len() < ders_len {
            scratch.ders_buf.resize(ders_len, 0.0);
        }
        scratch.basis_scratch.ensure_degree(self.degree);
        let scale_h = if self.weights.is_some() {
            if scratch.ad_buf.len() < expected {
                scratch.ad_buf.resize(expected, 0.0);
            }
            if scratch.wd_buf.len() < order + 1 {
                scratch.wd_buf.resize(order + 1, 0.0);
            }
            self.eval_ders_rescaled_with_buffers(
                JetUnits::Physical,
                u,
                order,
                side,
                out,
                &mut scratch.ders_buf[..ders_len],
                &mut scratch.ad_buf[..expected],
                &mut scratch.wd_buf[..=order],
                Some(&mut scratch.basis_scratch),
                &mut scratch.hint,
            )?
        } else {
            self.eval_ders_rescaled_with_buffers(
                JetUnits::Physical,
                u,
                order,
                side,
                out,
                &mut scratch.ders_buf[..ders_len],
                &mut scratch.ad_buf,
                &mut scratch.wd_buf,
                Some(&mut scratch.basis_scratch),
                &mut scratch.hint,
            )?
        };
        self.finish_physical_jet(u, side, out, order, scale_h)
    }

    pub(crate) fn eval_ders_rescaled_side_into_with_scratch(
        &self,
        u: f64,
        order: usize,
        side: Side,
        scratch: &mut CurveDersScratch,
    ) -> Result<f64, NurbsError> {
        self.eval_scratch_jet(u, order, side, scratch, JetUnits::Local)
    }

    fn eval_scratch_jet(
        &self,
        u: f64,
        order: usize,
        side: Side,
        scratch: &mut CurveDersScratch,
        units: JetUnits,
    ) -> Result<f64, NurbsError> {
        let expected = self.ders_stride(order)?;
        let du = order.min(self.degree);
        let ders_len = (du + 1) * (self.degree + 1);
        if scratch.out_buf.len() < expected {
            scratch.out_buf.resize(expected, 0.0);
        }
        if scratch.ders_buf.len() < ders_len {
            scratch.ders_buf.resize(ders_len, 0.0);
        }
        scratch.basis_scratch.ensure_degree(self.degree);
        if self.weights.is_some() {
            if scratch.ad_buf.len() < expected {
                scratch.ad_buf.resize(expected, 0.0);
            }
            if scratch.wd_buf.len() < order + 1 {
                scratch.wd_buf.resize(order + 1, 0.0);
            }
            self.eval_ders_rescaled_with_buffers(
                units,
                u,
                order,
                side,
                &mut scratch.out_buf[..expected],
                &mut scratch.ders_buf[..ders_len],
                &mut scratch.ad_buf[..expected],
                &mut scratch.wd_buf[..=order],
                Some(&mut scratch.basis_scratch),
                &mut scratch.hint,
            )
        } else {
            self.eval_ders_rescaled_with_buffers(
                units,
                u,
                order,
                side,
                &mut scratch.out_buf[..expected],
                &mut scratch.ders_buf[..ders_len],
                &mut scratch.ad_buf,
                &mut scratch.wd_buf,
                Some(&mut scratch.basis_scratch),
                &mut scratch.hint,
            )
        }
    }

    pub(crate) fn eval_ders_into_scratch<'a>(
        &self,
        u: f64,
        order: usize,
        side: Side,
        scratch: &'a mut CurveDersScratch,
    ) -> Result<&'a [f64], NurbsError> {
        let expected = self.ders_stride(order)?;
        let scale_h = self.eval_scratch_jet(u, order, side, scratch, JetUnits::Physical)?;
        self.finish_physical_jet(u, side, &mut scratch.out_buf[..expected], order, scale_h)?;
        Ok(&scratch.out_buf[..expected])
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_ders_rescaled_with_buffers(
        &self,
        units: JetUnits,
        u: f64,
        order: usize,
        side: Side,
        out: &mut [f64],
        ders_buf: &mut [f64],
        ad_buf: &mut [f64],
        wd_buf: &mut [f64],
        basis_scratch: Option<&mut DersBasisScratch>,
        hint: &mut usize,
    ) -> Result<f64, NurbsError> {
        let num_ctrlpts = self.num_ctrlpts();
        let n = num_ctrlpts - 1;
        let p = self.degree;
        let dim = self.dim;
        let du = order.min(p);
        let span = match side {
            Side::Right => {
                let u_min = self.knots[p];
                let u_max = self.knots[num_ctrlpts];
                if !(u >= u_min && u <= u_max) {
                    return Err(NurbsError::ParameterOutOfDomain {
                        u,
                        start: u_min,
                        end: u_max,
                    });
                }

                let s = find_span_from_hint(n, p, u, &self.knots, *hint);
                *hint = s;
                s
            }
            Side::Left => find_span_side(n, p, u, &self.knots, Side::Left)?,
        };
        let scale_h = match basis_scratch {
            Some(bs) => ders_basis_funs_rescaled_with_scratch(
                span,
                u,
                p,
                du,
                &self.knots,
                ders_buf,
                bs,
            ),
            None => {
                if !needs_ders_rescale(span, p, du, &self.knots) {
                    ders_basis_funs_into(span, u, p, du, &self.knots, ders_buf)?;
                    1.0
                } else {
                    let mut local_bs = DersBasisScratch::new(p);
                    ders_basis_funs_rescaled_with_scratch(
                        span,
                        u,
                        p,
                        du,
                        &self.knots,
                        ders_buf,
                        &mut local_bs,
                    )
                }
            }
        };

        let first_cp = span - p;
        let basis_stride = p + 1;
        let cp = &self.ctrlpts[first_cp * dim..(span + 1) * dim];
        let bounds = cp_scale_bounds(cp);
        // The basis range check alone cannot see a small coordinate
        // divided by a large span (or vice versa). Reserve half the
        // exponent range for products when choosing local units.
        let local_scale = if scale_h == 1.0
            && (bounds.1 < f64::MIN_POSITIVE.sqrt() || bounds.0 > f64::MAX.sqrt())
        {
            self.knots[span + 1] - self.knots[span]
        } else {
            scale_h
        };
        // A physical derivative may overflow or vanish even when the
        // local jet is finite. Keep h^k inside the scaled contraction
        // before any refinement exit can round the physical derivative.
        if matches!(units, JetUnits::Local) && local_scale != 1.0 {
            let rows = crate::homog::curve_shape_rows(
                first_cp,
                &self.knots,
                u,
                basis_stride,
                order,
                self.weights.as_ref().map(|w| &w[first_cp..=span]),
                cp,
                dim,
            );
            scaled_curve_jet(rows, cp, dim, out, "eval_ders", local_scale)?;
            return Ok(local_scale);
        }
        if wide_control_range(bounds)
            || needs_extended_jet(span, u, &self.knots, basis_stride, ders_buf)
        {
            return extended_sample(
                &self.knots,
                u,
                first_cp,
                basis_stride,
                &self.ctrlpts,
                self.weights.as_deref(),
                dim,
                out,
                "eval_ders",
            );
        }
        match &self.weights {
            None => {
                if !contract_polynomial_jet(
                    &self.ctrlpts,
                    first_cp,
                    basis_stride,
                    dim,
                    ders_buf,
                    scale_h != 1.0,
                    out,
                ) {
                    return extended_sample(
                        &self.knots,
                        u,
                        first_cp,
                        basis_stride,
                        &self.ctrlpts,
                        None,
                        dim,
                        out,
                        "eval_ders",
                    );
                }
                let u_min = self.knots[p];
                let u_max = self.knots[num_ctrlpts];
                if u == u_min && self.knots[0] == u_min {
                    out[..dim].copy_from_slice(&self.ctrlpts[..dim]);
                } else if u == u_max && self.knots[self.knots.len() - 1] == u_max {
                    let last = (num_ctrlpts - 1) * dim;
                    out[..dim].copy_from_slice(&self.ctrlpts[last..last + dim]);
                }
                Ok(scale_h)
            }
            Some(weights) => {
                let force_w_norm = cp_needs_weight_norm(bounds.0, bounds.1);
                let sparse = order >= 2
                    && crate::homog::single_control_axis(
                        &self.ctrlpts[first_cp * dim..(span + 1) * dim],
                        dim,
                    );
                let scale_h = rational_sample(
                    sparse, false,
                    &self.knots,
                    u, &self.ctrlpts, weights, first_cp, basis_stride, ders_buf, du, order, dim,
                    force_w_norm, scale_h, ad_buf, wd_buf, out, "eval_ders",
                )?;
                let u_min = self.knots[p];
                let u_max = self.knots[num_ctrlpts];
                if u == u_min && self.knots[0] == u_min {
                    out[..dim].copy_from_slice(&self.ctrlpts[..dim]);
                } else if u == u_max && self.knots[self.knots.len() - 1] == u_max {
                    let last = (num_ctrlpts - 1) * dim;
                    out[..dim].copy_from_slice(&self.ctrlpts[last..last + dim]);
                }
                Ok(scale_h)
            }
        }
    }

    pub fn deriv_ctrlpts(
        &self,
        order: usize,
        r1: usize,
        r2: usize,
    ) -> Result<Vec<Vec<f64>>, NurbsError> {
        self.deriv_ctrlpts_scaled(order, r1, r2, 1.0)
    }

    pub(crate) fn deriv_ctrlpts_scaled(
        &self,
        order: usize,
        r1: usize,
        r2: usize,
        w_scale: f64,
    ) -> Result<Vec<Vec<f64>>, NurbsError> {
        let n = self.num_ctrlpts() - 1;
        let p = self.degree;
        if order > p {
            return Err(NurbsError::InvalidDerivativeOrder {
                order,
                min_order: 0,
                max_order: p,
            });
        }
        if r1 > r2 || r2 > n {
            return Err(NurbsError::InvalidRange {
                reason: "deriv_ctrlpts requires 0 <= r1 <= r2 <= n",
            });
        }
        let r = r2 - r1;
        if r < order {
            return Err(NurbsError::InvalidRange {
                reason: "deriv_ctrlpts requires r2 - r1 >= order",
            });
        }

        let dim = self.dim;
        let ncomp = dim + usize::from(self.weights.is_some());
        let mut pk: Vec<Vec<f64>> = Vec::with_capacity(order + 1);

        let count0 = r + 1;
        let row0 = match &self.weights {
            None => self.ctrlpts[r1 * dim..(r2 + 1) * dim].to_vec(),
            Some(weights) => {
                let mut pw = vec![0.0_f64; count0 * ncomp];
                lift_strided_scaled(
                    &self.ctrlpts[r1 * dim..(r2 + 1) * dim],
                    &weights[r1..=r2],
                    dim,
                    None,
                    w_scale,
                    &mut pw,
                )?;
                pw
            }
        };
        pk.push(row0);

        for k in 1..=order {
            let tmp = (p - k + 1) as f64;
            let count = r - k + 1;
            let mut row = vec![0.0_f64; count * ncomp];
            let prev = &pk[k - 1];
            for i in 0..count {
                let u_hi = self.knots[r1 + i + p + 1];
                let u_lo = self.knots[r1 + i + k];
                if u_hi <= u_lo {
                    continue;
                }
                let denom = u_hi - u_lo;
                let dst = i * ncomp;
                let p0 = i * ncomp;
                let p1 = (i + 1) * ncomp;
                if denom.is_finite() {
                    let scale = tmp / denom;
                    if scale.is_finite() {
                        for c in 0..ncomp {
                            row[dst + c] = scale * (prev[p1 + c] - prev[p0 + c]);
                        }
                    } else {
                        for c in 0..ncomp {
                            row[dst + c] = tmp * ((prev[p1 + c] - prev[p0 + c]) / denom);
                        }
                    }
                } else {
                    let half_denom = 0.5 * u_hi - 0.5 * u_lo;
                    let half_scale = (0.5 * tmp) / half_denom;
                    for c in 0..ncomp {
                        row[dst + c] = half_scale * (prev[p1 + c] - prev[p0 + c]);
                    }
                }
            }
            pk.push(row);
        }

        Ok(pk)
    }

    pub fn derivative_curve(&self, order: usize) -> Result<NurbsCurve, NurbsError> {
        if self.is_rational() {
            return Err(NurbsError::UnsupportedRational {
                operation: "derivative_curve",
            });
        }
        if order == 0 {
            return Ok(self.clone());
        }
        if order >= self.degree {
            return Err(NurbsError::InvalidDerivativeOrder {
                order,
                min_order: 0,
                max_order: self.degree - 1,
            });
        }

        let n = self.num_ctrlpts() - 1;
        let mut pk = self.deriv_ctrlpts(order, 0, n)?;
        let ctrlpts = pk.pop().expect("pk has order + 1 rows");
        let knots = self.knots[order..self.knots.len() - order].to_vec();
        NurbsCurve::new(self.degree - order, self.dim, ctrlpts, knots, None)
    }

    pub fn eval_ders_via_cpts(&self, u: f64, order: usize) -> Result<Vec<f64>, NurbsError> {
        self.eval_ders_via_cpts_side(u, order, Side::Right)
    }

    pub fn eval_ders_via_cpts_side(
        &self,
        u: f64,
        order: usize,
        side: Side,
    ) -> Result<Vec<f64>, NurbsError> {
        let out_len = self.ders_stride(order)?;
        let n = self.num_ctrlpts() - 1;
        let p = self.degree;
        let dim = self.dim;
        let du = order.min(p);
        let span = find_span_side(n, p, u, &self.knots, side)?;

        let stride = p + 1;
        let mut all_n = vec![0.0_f64; stride * stride];
        if p <= STACK_DEGREE_LIMIT {
            let mut left = [0.0; STACK_DEGREE_LIMIT + 1];
            let mut right = [0.0; STACK_DEGREE_LIMIT + 1];
            all_basis_funs_into(span, u, p, &self.knots, &mut all_n, &mut left, &mut right)?;
        } else {
            let mut left = vec![0.0; stride];
            let mut right = vec![0.0; stride];
            all_basis_funs_into(span, u, p, &self.knots, &mut all_n, &mut left, &mut right)?;
        }

        let w_scale = match self.weights.as_deref() {
            Some(w) => geometric_weight_scale(&w[span - p..=span])?,
            None => 1.0,
        };
        let pk = self.deriv_ctrlpts_scaled(du, span - p, span, w_scale)?;
        let mut out = vec![0.0_f64; out_len];

        if !self.is_rational() {
            for k in 0..=du {
                let deg = p - k;
                let row_out = &mut out[k * dim..(k + 1) * dim];
                let pk_row = &pk[k];
                for j in 0..=deg {
                    let n_val = all_n[j * stride + deg];
                    let off = j * dim;
                    for d in 0..dim {
                        row_out[d] += n_val * pk_row[off + d];
                    }
                }
            }
            Ok(out)
        } else {
            let ncomp = dim + 1;
            let mut ad = vec![0.0_f64; (order + 1) * dim];
            let mut wd = vec![0.0_f64; order + 1];
            for k in 0..=du {
                let deg = p - k;
                let ad_row = &mut ad[k * dim..(k + 1) * dim];
                let pk_row = &pk[k];
                let mut w_k = 0.0;
                for j in 0..=deg {
                    let n_val = all_n[j * stride + deg];
                    if n_val == 0.0 {
                        continue;
                    }
                    let off = j * ncomp;
                    for d in 0..dim {
                        ad_row[d] += n_val * pk_row[off + d];
                    }
                    w_k += n_val * pk_row[off + dim];
                }
                wd[k] = w_k;
            }
            rat_deriv_quotient_1d_unchecked(&ad, &wd, dim, order, u, &mut out)?;
            Ok(out)
        }
    }
}

enum CurveBatchWeights<'a> {
    None,
    Shared(&'a [f64]),
    PerCurve(&'a [f64]),
}

impl<'a> CurveBatchWeights<'a> {
    #[inline]
    fn for_curve(&self, curve_idx: usize, num_ctrlpts: usize) -> Option<&'a [f64]> {
        match *self {
            Self::None => None,
            Self::Shared(w) => Some(w),
            Self::PerCurve(w) => Some(&w[curve_idx * num_ctrlpts..(curve_idx + 1) * num_ctrlpts]),
        }
    }

    #[inline]
    fn is_some(&self) -> bool {
        !matches!(self, Self::None)
    }
}

struct ValidatedCurveBatch<'a> {
    u_min: f64,
    u_max: f64,
    curve_cp_len: usize,
    sample_stride: usize,
    curve_out_stride: usize,
    w_layout: CurveBatchWeights<'a>,
    curve_cp_bounds: Vec<(f64, f64)>,
}

#[allow(clippy::too_many_arguments)]
fn validate_curve_batch_inputs<'a>(
    knots: &[f64],
    degree: usize,
    ctrlpts_batch: &[f64],
    batch_size: usize,
    num_ctrlpts: usize,
    dim: usize,
    weights: Option<&'a [f64]>,
    params: &[f64],
    order: usize,
) -> Result<ValidatedCurveBatch<'a>, NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if num_ctrlpts == 0 {
        return Err(NurbsError::EmptyControlPoints);
    }
    if order > MAX_DERIV_ORDER {
        return Err(NurbsError::InvalidRange {
            reason: "derivative order exceeds maximum supported order (1024)",
        });
    }
    if num_ctrlpts
        .checked_add(degree)
        .and_then(|v| v.checked_add(1))
        .is_none()
    {
        return Err(NurbsError::InvalidRange {
            reason: "knot vector length overflows usize",
        });
    }
    let domain = validate_knot_vector(knots, degree, num_ctrlpts, false, true)?;

    let curve_cp_len = num_ctrlpts
        .checked_mul(dim)
        .ok_or(NurbsError::InvalidRange {
            reason: "control points size overflows usize",
        })?;
    let expected_cp_len =
        batch_size
            .checked_mul(curve_cp_len)
            .ok_or(NurbsError::InvalidRange {
                reason: "control points batch size overflows usize",
            })?;
    if ctrlpts_batch.len() != expected_cp_len {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: ctrlpts_batch.len(),
        });
    }

    let sample_stride = order
        .checked_add(1)
        .and_then(|rows| rows.checked_mul(dim))
        .ok_or(NurbsError::InvalidRange {
            reason: "derivative order or output size overflows usize",
        })?;
    let curve_out_stride = params
        .len()
        .checked_mul(sample_stride)
        .ok_or(NurbsError::InvalidRange {
            reason: "derivative batch output size overflows usize",
        })?;
    batch_size
        .checked_mul(curve_out_stride)
        .ok_or(NurbsError::InvalidRange {
            reason: "derivative batch output size overflows usize",
        })?;

    let w_layout = match weights {
        None => CurveBatchWeights::None,
        Some(w) => {
            let layout = if w.len() == num_ctrlpts {
                CurveBatchWeights::Shared(w)
            } else if batch_size.checked_mul(num_ctrlpts) == Some(w.len()) {
                CurveBatchWeights::PerCurve(w)
            } else {
                let expected = if batch_size == 0 {
                    num_ctrlpts
                } else {
                    batch_size.saturating_mul(num_ctrlpts)
                };
                return Err(NurbsError::InvalidWeightsLength {
                    expected,
                    actual: w.len(),
                });
            };
            for (index, &weight) in w.iter().enumerate() {
                if !weight.is_finite() || weight <= 0.0 {
                    return Err(NurbsError::NonPositiveWeight { index, weight });
                }
            }
            layout
        }
    };

    let mut curve_cp_bounds = vec![(0.0_f64, f64::INFINITY); batch_size];
    for (b, slot) in curve_cp_bounds.iter_mut().enumerate() {
        let base = b * curve_cp_len;
        let mut max_v = 0.0_f64;
        let mut min_nz = f64::INFINITY;
        for (local_idx, &value) in ctrlpts_batch[base..base + curve_cp_len].iter().enumerate() {
            if !value.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "ctrlpts",
                    index: base + local_idx,
                    value,
                });
            }
            let abs_v = value.abs();
            if abs_v > max_v {
                max_v = abs_v;
            }
            if abs_v > 0.0 && abs_v < min_nz {
                min_nz = abs_v;
            }
        }
        *slot = (max_v, min_nz);
    }

    let (u_min, u_max) = domain;
    for &u in params {
        if !(u >= u_min && u <= u_max) {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
    }

    Ok(ValidatedCurveBatch {
        u_min,
        u_max,
        curve_cp_len,
        sample_stride,
        curve_out_stride,
        w_layout,
        curve_cp_bounds,
    })
}

#[derive(Clone, Copy, Default)]
struct SampleFlags {
    endpoint: u8,
    extended: bool,
    refined: bool,
}

// Relative cancellation in a derivative of a substantial basis function
// can consume half the binary64 significand near a stationary point.
// Weight by the value basis to avoid treating ordinary support tails
// as cancellation. The guard only selects precision, never clips a term.
fn needs_extended_jet(span: usize, u: f64, knots: &[f64], n: usize, jet: &[f64]) -> bool {
    let basis = &jet[..n];
    needs_scaled_basis(span, u, knots, basis)
        || jet[n..].chunks_exact(n).any(|row| {
            let peak = row[dominant_basis(row)].abs();
            !peak.is_finite()
                || row
                    .iter()
                    .zip(basis)
                    .any(|(&v, &b)| v != 0.0 && v.abs() < f64::EPSILON.sqrt() * peak * b)
        })
}

fn near_physical_underflow(sample_out: &[f64], dim: usize, scale_h: f64) -> bool {
    // A normal local derivative can also become subnormal on return
    // to physical units. Check the growing normal threshold before
    // rounding away the low part of the local quotient.
    // Include the first normal binade so an upward rounding error
    // at the boundary cannot suppress refinement of the last row.
    if scale_h > 1.0 {
        let mut threshold = 2.0 * f64::MIN_POSITIVE;
        for row in sample_out.chunks_exact(dim).skip(1) {
            threshold *= scale_h;
            if row.iter().any(|&x| x != 0.0 && x.abs() <= threshold) {
                return true;
            }
        }
    }
    false
}

/// A non-normal product can recover after restoring physical units.
/// Signal the caller before that information is lost in a rounded row.
fn contract_polynomial_jet(
    cp: &[f64],
    first: usize,
    n: usize,
    dim: usize,
    jet: &[f64],
    shift: bool,
    out: &mut [f64],
) -> bool {
    out.fill(0.0);
    for (k, (row, dst)) in jet
        .chunks_exact(n)
        .zip(out.chunks_exact_mut(dim))
        .enumerate()
    {
        let offset = (first + dominant_basis(row)) * dim;
        let origin = &cp[offset..offset + dim];
        let center = shift && span_shift_finite(cp, first, n, origin);
        for (j, &nd) in row.iter().enumerate() {
            if nd == 0.0 {
                continue;
            }
            for d in 0..dim {
                let x = cp[(first + j) * dim + d];
                let v = if center { x - origin[d] } else { x };
                let term = nd * v;
                if v != 0.0 && (!term.is_finite() || term.abs() < 2.0 * f64::MIN_POSITIVE) {
                    return false;
                }
                dst[d] += term;
            }
        }
        if center && k == 0 {
            for d in 0..dim {
                dst[d] += origin[d];
            }
        }
        if dst.iter().any(|&x| {
            !x.is_finite() || (x != 0.0 && x.abs() < 2.0 * f64::MIN_POSITIVE)
        }) {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn eval_curve_tile_nonrat_safe(
    knots: &[f64],
    params_tile: &[f64],
    spans: &[usize],
    scales_h: &[f64],
    sample_flags: &[SampleFlags],
    ders_tile: &[f64],
    ctrlpts: &[f64],
    num_ctrlpts: usize,
    degree: usize,
    du: usize,
    order: usize,
    dim: usize,
    out: &mut [f64],
) -> Result<(), NurbsError> {
    let basis_stride = degree + 1;
    let ders_sample_stride = (du + 1) * basis_stride;
    let sample_stride = (order + 1) * dim;
    let last_cp = (num_ctrlpts - 1) * dim;

    for i in 0..spans.len() {
        let first_cp = spans[i] - degree;
        let scale_h = scales_h[i];
        let ders_sample = &ders_tile[i * ders_sample_stride..(i + 1) * ders_sample_stride];
        let sample_out = &mut out[i * sample_stride..(i + 1) * sample_stride];
        sample_out.fill(0.0);

        let u = params_tile[i];
        if sample_flags[i].extended
            || !contract_polynomial_jet(
                ctrlpts,
                first_cp,
                basis_stride,
                dim,
                ders_sample,
                true,
                sample_out,
            )
            || near_physical_underflow(sample_out, dim, scale_h)
        {
            extended_sample(
                knots,
                u,
                first_cp,
                basis_stride,
                ctrlpts,
                None,
                dim,
                sample_out,
                "eval_ders_curves_batch",
            )?;
            continue;
        }
        unscale_curve_ders(sample_out, dim, order, scale_h, "eval_ders_curves_batch")?;
        for (idx, slot) in sample_out.iter_mut().enumerate() {
            let val = *slot;
            if !val.is_finite() {
                if idx >= dim && span_pts_equal(ctrlpts, first_cp, basis_stride, dim) {
                    *slot = 0.0;
                } else {
                    return Err(NurbsError::NonFiniteValue {
                        context: "eval_ders_curves_batch",
                        index: idx,
                        value: val,
                    });
                }
            }
        }
        match sample_flags[i].endpoint {
            1 => sample_out[..dim].copy_from_slice(&ctrlpts[..dim]),
            2 => sample_out[..dim].copy_from_slice(&ctrlpts[last_cp..last_cp + dim]),
            _ => {}
        }
    }
    Ok(())
}

#[cold]
#[allow(clippy::too_many_arguments)]
fn extended_sample(
    knots: &[f64],
    u: f64,
    first: usize,
    n: usize,
    ctrlpts: &[f64],
    weights: Option<&[f64]>,
    dim: usize,
    out: &mut [f64],
    context: &'static str,
) -> Result<f64, NurbsError> {
    let cp = &ctrlpts[first * dim..(first + n) * dim];
    let rows = crate::homog::curve_shape_rows(
        first,
        knots,
        u,
        n,
        out.len() / dim - 1,
        weights.map(|w| &w[first..first + n]),
        cp,
        dim,
    );
    let midpoints = scaled_curve_jet(rows, cp, dim, out, context, 1.0)?;
    if !midpoints.is_empty() {
        let ones;
        let local_weights = match weights {
            Some(w) => &w[first..first + n],
            None => {
                ones = vec![1.0; n];
                &ones
            }
        };
        let last = midpoints[midpoints.len() - 1] / dim;
        let (basis, unit) = crate::basis::integer_basis_jet(first, n - 1, knots, u, last.min(n - 1));
        crate::homog::round_curve_midpoints(basis, unit, local_weights, cp, &midpoints, out);
    }
    Ok(1.0)
}

// Sparse support alone is harmless. Recompute only if cancellation
// in W C^(k) = A^(k) - sum binom(k,i) W^(i) C^(k-i) can erase
// more than 12 bits (4096 eps is about 9e-13 per rounded term).
// Include the shifted position at order zero.
#[inline(never)]
fn sparse_cancellation(
    local: &[f64],
    dim: usize,
    du: usize,
    order: usize,
    ad_buf: &[f64],
    wd_buf: &[f64],
    sample_out: &[f64],
) -> bool {
    for d in 0..dim {
        if !crate::homog::single_coordinate(&local[d..], dim) {
            continue;
        }
        for k in 2..=order {
            let pos = k * dim + d;
            let lhs = (sample_out[pos] * wd_buf[0]).abs();
            let mut bound = ad_buf[pos].abs();
            for i in 1..=k.min(du) {
                let prev = sample_out[pos - i * dim];
                let term = (crate::bezier::binomial(k, i) * wd_buf[i] * prev).abs();
                if term < f64::MIN_POSITIVE && wd_buf[i] != 0.0 && prev != 0.0 {
                    return true;
                }
                bound += term;
            }
            if lhs * 4096.0 < bound {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn rational_sample(
    sparse: bool,
    refined: bool,
    knots: &[f64],
    u: f64,
    ctrlpts: &[f64],
    weights: &[f64],
    first_cp: usize,
    basis_stride: usize,
    ders_sample: &[f64],
    du: usize,
    order: usize,
    dim: usize,
    force_w_norm: bool,
    scale_h: f64,
    ad_buf: &mut [f64],
    wd_buf: &mut [f64],
    sample_out: &mut [f64],
    context: &'static str,
) -> Result<f64, NurbsError> {
    let extended = |out: &mut [f64]| {
        extended_sample(
            knots,
            u,
            first_cp,
            basis_stride,
            ctrlpts,
            Some(weights),
            dim,
            out,
            context,
        )
    };
    let Some((scale, extra_half, anchor)) = active_weight_scale_ceil(
        &ders_sample[..basis_stride],
        weights,
        first_cp,
        force_w_norm,
    ) else {
        return Err(NurbsError::ZeroRationalDenominator { u });
    };
    let offset = (first_cp + anchor) * dim;
    let cp0 = &ctrlpts[offset..offset + dim];
    // The ordinary control bound already excludes overflow in a difference.
    let shift_ok = !force_w_norm || span_shift_finite(ctrlpts, first_cp, basis_stride, cp0);
    let inv_scale = 1.0 / scale;
    let use_mul = inv_scale.is_finite();
    ad_buf.fill(0.0);
    wd_buf.fill(0.0);
    let mut lost_scale = false;

    let span_weights_equal = weights[first_cp..first_cp + basis_stride]
        .iter()
        .all(|&w| w == weights[first_cp]);

    for k in 0..=du {
        let ad_row = &mut ad_buf[k * dim..(k + 1) * dim];
        let ders_row = &ders_sample[k * basis_stride..(k + 1) * basis_stride];
        let mut w_k = 0.0;
        let mut weight_norm = 0.0;
        for (j, &nd) in ders_row.iter().enumerate() {
            if nd == 0.0 {
                continue;
            }
            let cp_idx = first_cp + j;
            let wj = scale_w_ceil(weights[cp_idx], scale, inv_scale, use_mul, extra_half);
            let nw = nd * wj;
            lost_scale |= nw.abs() < f64::MIN_POSITIVE || wj < f64::MIN_POSITIVE;
            if !wj.is_finite() || !nw.is_finite() {
                return extended(sample_out);
            }
            if k == 0 || !span_weights_equal {
                w_k += nw;
                weight_norm += nw.abs();
            }
            if shift_ok && j == anchor {
                continue;
            }
            let cp_off = cp_idx * dim;
            let cp = &ctrlpts[cp_off..cp_off + dim];
            if shift_ok {
                for d in 0..dim {
                    let delta = cp[d] - cp0[d];
                    let term = nw * delta;
                    lost_scale |= delta != 0.0 && term.abs() < f64::MIN_POSITIVE;
                    ad_row[d] += term;
                }
            } else {
                for (acc, &coord) in ad_row.iter_mut().zip(cp.iter()) {
                    let term = nw * coord;
                    lost_scale |= coord != 0.0 && term.abs() < f64::MIN_POSITIVE;
                    *acc += term;
                }
            }
        }
        // A stationary anchor can erase an entire derivative when
        // subtracting it from the other controls. Use derivative-specific
        // rational basis rows in that case.
        // Beyond the numerator degree, even a tiny spurious W^(k)
        // seeds every subsequent quotient row. Recompute on the exact
        // grid when the contraction loses half its significand or more.
        let cancelled_weight = order > du
            && k > 0
            && !span_weights_equal
            && weight_norm > 0.0
            && w_k.abs() <= f64::EPSILON.sqrt() * weight_norm;
        if lost_scale
            || cancelled_weight
            || !w_k.is_finite()
            || ad_row.iter().any(|v| !v.is_finite())
            || (k == 1
                && !span_weights_equal
                && crate::homog::stationary_quotient(
                    &ders_sample[..basis_stride],
                    ders_row,
                    wd_buf[0],
                    w_k,
                ))
            || (k > 0 && ders_row[anchor] == 0.0 && w_k == 0.0)
            || (refined
                && k > 0
                && ders_row[anchor].abs()
                    < f64::EPSILON.sqrt() * ders_row[dominant_basis(ders_row)].abs())
        {
            return extended(sample_out);
        }
        wd_buf[k] = w_k;
    }
    if wd_buf[0] == 0.0 {
        return extended(sample_out);
    }
    rat_deriv_quotient_1d_unchecked(ad_buf, wd_buf, dim, order, u, sample_out)?;
    // Beyond the polynomial degree, all remaining terms come from
    // lower quotient rows. Reusing a rounded subnormal can change
    // even the zero/nonzero decision on the next derivative.
    if !span_weights_equal
        && sample_out
            .iter()
            .any(|&x| x != 0.0 && x.abs() < 2.0 * f64::MIN_POSITIVE)
    {
        return extended(sample_out);
    }
    if sparse
        && !span_weights_equal
        && sparse_cancellation(
            &ctrlpts[first_cp * dim..(first_cp + basis_stride) * dim],
            dim,
            du,
            order,
            ad_buf,
            wd_buf,
            sample_out,
        )
    {
        return extended(sample_out);
    }
    if shift_ok {
        for d in 0..dim {
            sample_out[d] += cp0[d];
        }
    }
    if sample_out.iter().any(|v| !v.is_finite()) {
        return extended(sample_out);
    }
    Ok(scale_h)
}

#[allow(clippy::too_many_arguments)]
fn eval_curve_tile_rational(
    knots: &[f64],
    params_tile: &[f64],
    spans: &[usize],
    scales_h: &[f64],
    sample_flags: &[SampleFlags],
    ders_tile: &[f64],
    ctrlpts: &[f64],
    weights: &[f64],
    num_ctrlpts: usize,
    degree: usize,
    du: usize,
    order: usize,
    dim: usize,
    curve_cp_bounds: (f64, f64),
    out: &mut [f64],
) -> Result<(), NurbsError> {
    let basis_stride = degree + 1;
    let ders_sample_stride = (du + 1) * basis_stride;
    let sample_stride = (order + 1) * dim;
    let last_cp = (num_ctrlpts - 1) * dim;
    let force_w_norm = cp_needs_weight_norm(curve_cp_bounds.0, curve_cp_bounds.1);
    let mut ad_buf = vec![0.0_f64; sample_stride];
    let mut wd_buf = vec![0.0_f64; order + 1];

    // Consecutive parameters on a span share the same control support.
    let mut previous = None;
    let mut single_axis = false;
    for i in 0..spans.len() {
        let u = params_tile[i];
        let first_cp = spans[i] - degree;
        let scale_h = scales_h[i];
        let ders_sample = &ders_tile[i * ders_sample_stride..(i + 1) * ders_sample_stride];
        let sample_out = &mut out[i * sample_stride..(i + 1) * sample_stride];
        if order >= 2 && previous != Some(first_cp) {
            previous = Some(first_cp);
            single_axis = crate::homog::single_control_axis(
                &ctrlpts[first_cp * dim..(first_cp + basis_stride) * dim],
                dim,
            );
        }
        if sample_flags[i].extended {
            extended_sample(
                knots,
                u,
                first_cp,
                basis_stride,
                ctrlpts,
                Some(weights),
                dim,
                sample_out,
                "eval_ders_curves_batch",
            )?;
            continue;
        }
        let remaining_scale = rational_sample(
            single_axis,
            sample_flags[i].refined,
            knots,
            u, ctrlpts, weights, first_cp, basis_stride, ders_sample, du, order, dim,
            force_w_norm, scale_h, &mut ad_buf, &mut wd_buf, sample_out, "eval_ders_curves_batch",
        )?;
        if near_physical_underflow(sample_out, dim, remaining_scale) {
            extended_sample(
                knots,
                u,
                first_cp,
                basis_stride,
                ctrlpts,
                Some(weights),
                dim,
                sample_out,
                "eval_ders_curves_batch",
            )?;
        } else {
            unscale_curve_ders(sample_out, dim, order, remaining_scale, "eval_ders_curves_batch")?;
        }

        match sample_flags[i].endpoint {
            1 => sample_out[..dim].copy_from_slice(&ctrlpts[..dim]),
            2 => sample_out[..dim].copy_from_slice(&ctrlpts[last_cp..last_cp + dim]),
            _ => {}
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_curve_tile(
    anchors: &[usize],
    knots: &[f64],
    params_tile: &[f64],
    spans: &[usize],
    scales_h: &[f64],
    sample_flags: &[SampleFlags],
    ders_tile: &[f64],
    ctrlpts: &[f64],
    weights: Option<&[f64]>,
    num_ctrlpts: usize,
    degree: usize,
    du: usize,
    order: usize,
    dim: usize,
    curve_cp_bounds: (f64, f64),
    tile_needs_safe_nonrat: bool,
    min_abs_ders: f64,
    has_special_samples: bool,
    out: &mut [f64],
) -> Result<(), NurbsError> {
    if wide_control_range(curve_cp_bounds) {
        let stride = (order + 1) * dim;
        for ((&span, &u), sample) in spans
            .iter()
            .zip(params_tile)
            .zip(out.chunks_exact_mut(stride))
        {
            extended_sample(
                knots,
                u,
                span - degree,
                degree + 1,
                ctrlpts,
                weights,
                dim,
                sample,
                "eval_ders_curves_batch",
            )?;
        }
        return Ok(());
    }
    if let Some(w) = weights {
        return eval_curve_tile_rational(
            knots,
            params_tile,
            spans,
            scales_h,
            sample_flags,
            ders_tile,
            ctrlpts,
            w,
            num_ctrlpts,
            degree,
            du,
            order,
            dim,
            curve_cp_bounds,
            out,
        );
    }
    // The SIMD contraction cannot recover a product rounded into
    // the subnormal range. Bound all nonzero products in this tile.
    if tile_needs_safe_nonrat
        || curve_cp_bounds.0 > 1e150
        || min_abs_ders * curve_cp_bounds.1 < 2.0 * f64::MIN_POSITIVE
    {
        return eval_curve_tile_nonrat_safe(
            knots,
            params_tile,
            spans,
            scales_h,
            sample_flags,
            ders_tile,
            ctrlpts,
            num_ctrlpts,
            degree,
            du,
            order,
            dim,
            out,
        );
    }
    contract_basis_ders_tile(
        anchors, spans, ders_tile, ctrlpts, degree, du, order, dim, out,
    );
    if has_special_samples {
        let sample_stride = (order + 1) * dim;
        let last_cp = (num_ctrlpts - 1) * dim;
        for (i, &flag) in sample_flags.iter().enumerate() {
            if flag.extended {
                let off = i * sample_stride;
                extended_sample(
                    knots,
                    params_tile[i],
                    spans[i] - degree,
                    degree + 1,
                    ctrlpts,
                    None,
                    dim,
                    &mut out[off..off + sample_stride],
                    "eval_ders_curves_batch",
                )?;
            } else if flag.endpoint == 1 {
                let off = i * sample_stride;
                out[off..off + dim].copy_from_slice(&ctrlpts[..dim]);
            } else if flag.endpoint == 2 {
                let off = i * sample_stride;
                out[off..off + dim].copy_from_slice(&ctrlpts[last_cp..last_cp + dim]);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_ders_curves_batch_validated_into(
    knots: &[f64],
    degree: usize,
    ctrlpts_batch: &[f64],
    batch_size: usize,
    num_ctrlpts: usize,
    dim: usize,
    params: &[f64],
    order: usize,
    side: Side,
    validated: &ValidatedCurveBatch<'_>,
    out: &mut [f64],
) -> Result<(), NurbsError> {
    let ValidatedCurveBatch {
        u_min,
        u_max,
        curve_cp_len,
        sample_stride,
        curve_out_stride,
        w_layout,
        curve_cp_bounds,
    } = validated;
    let u_min = *u_min;
    let u_max = *u_max;
    let curve_cp_len = *curve_cp_len;
    let sample_stride = *sample_stride;
    let curve_out_stride = *curve_out_stride;

    let expected_out_len = batch_size * curve_out_stride;
    if out.len() != expected_out_len {
        return Err(NurbsError::OutputBufferMismatch {
            expected: expected_out_len,
            actual: out.len(),
        });
    }
    if batch_size == 0 || params.is_empty() {
        return Ok(());
    }

    let n = num_ctrlpts - 1;
    let du = order.min(degree);
    let basis_stride = degree + 1;
    let ders_sample_stride = (du + 1) * basis_stride;
    let tile_cap = (262_144 / (8 * ders_sample_stride).max(1))
        .clamp(1, 1024)
        .min(params.len());
    let clamped_start = knots[0] == u_min;
    let clamped_end = knots[knots.len() - 1] == u_max;

    // A derivative row has the same translation origin for every
    // polynomial curve. Share the search across the batch.
    let mut anchors = vec![0usize; tile_cap * du];
    let mut spans = vec![0usize; tile_cap];
    let mut scales_h = vec![1.0_f64; tile_cap];
    let mut sample_flags = vec![SampleFlags::default(); tile_cap];
    let mut ders_tile = vec![0.0_f64; tile_cap * ders_sample_stride];
    let mut basis_scratch = DersBasisScratch::new(degree);
    let mut hint = degree;

    let r = usize::from(w_layout.is_some());
    let work_per_sample = (du + 1)
        .saturating_mul(basis_stride)
        .saturating_mul(dim.saturating_add(r))
        .saturating_add(if r == 1 {
            (order + 1).saturating_mul(order + 1).saturating_mul(dim)
        } else {
            0
        })
        .saturating_add(8);

    let mut tile_start = 0usize;
    while tile_start < params.len() {
        let tile_end = (tile_start + tile_cap).min(params.len());
        let tile_len = tile_end - tile_start;
        let params_tile = &params[tile_start..tile_end];
        let mut all_unit_scale = true;
        let mut has_special_samples = false;
        let mut max_abs_ders = 0.0_f64;
        let mut min_abs_ders = f64::INFINITY;

        for (i, &u) in params_tile.iter().enumerate() {
            let span = match side {
                Side::Right => {
                    let s = find_span_from_hint(n, degree, u, knots, hint);
                    hint = s;
                    s
                }
                Side::Left => find_span_side(n, degree, u, knots, Side::Left)?,
            };
            spans[i] = span;
            let dst = &mut ders_tile[i * ders_sample_stride..(i + 1) * ders_sample_stride];
            let sh = ders_basis_funs_rescaled_with_scratch(
                span,
                u,
                degree,
                du,
                knots,
                dst,
                &mut basis_scratch,
            );
            scales_h[i] = sh;
            let refined = needs_extended_jet(span, u, knots, basis_stride, dst);
            let mut extended = refined;
            // If only cancellation affected the basis, round the
            // corrected rows once here and reuse them for every curve in this tile.
            if extended && sh == 1.0 && !needs_scaled_basis(span, u, knots, &dst[..basis_stride]) {
                let rows = scaled_basis_jet(span, u, knots, degree, du);
                extended = false;
                for (slot, v) in dst.iter_mut().zip(rows) {
                    *slot = v.to_f64();
                    extended |= !slot.is_finite()
                        || (!slot.is_normal() && v.larger_abs(crate::basis::ScaledF64::ZERO));
                }
            }
            if !w_layout.is_some() {
                for (a, row) in anchors[i * du..(i + 1) * du]
                    .iter_mut()
                    .zip(dst[basis_stride..].chunks_exact(basis_stride))
                {
                    *a = dominant_basis(row);
                }
            }
            has_special_samples |= extended;
            if sh != 1.0 {
                all_unit_scale = false;
            }
            for &val in dst.iter() {
                let a = val.abs();
                if a > 0.0 && a < min_abs_ders {
                    min_abs_ders = a;
                }
                if a > max_abs_ders {
                    max_abs_ders = a;
                }
            }
            let flag = if clamped_start && u == u_min {
                has_special_samples = true;
                1
            } else if clamped_end && u == u_max {
                has_special_samples = true;
                2
            } else {
                0
            };
            sample_flags[i] = SampleFlags {
                endpoint: flag,
                extended,
                refined,
            };
        }

        let tile_needs_safe_nonrat = !all_unit_scale || max_abs_ders > 1e150;
        let spans_slice = &spans[..tile_len];
        let scales_slice = &scales_h[..tile_len];
        let flags_slice = &sample_flags[..tile_len];
        let ders_slice = &ders_tile[..tile_len * ders_sample_stride];

        if batch_size >= 2 {
            let work_per_curve_tile = tile_len.saturating_mul(work_per_sample);
            try_for_each_indexed_chunk_mut(
                batch_size,
                out,
                curve_out_stride,
                work_per_curve_tile,
                |start_b, out_chunk| {
                    let n_curves = out_chunk.len() / curve_out_stride;
                    for local_b in 0..n_curves {
                        let b = start_b + local_b;
                        let cp_b = &ctrlpts_batch[b * curve_cp_len..(b + 1) * curve_cp_len];
                        let w_b = w_layout.for_curve(b, num_ctrlpts);
                        let tile_off = local_b * curve_out_stride + tile_start * sample_stride;
                        let tile_out = &mut out_chunk[tile_off..tile_off + tile_len * sample_stride];
                        eval_curve_tile(
                            &anchors[..tile_len * du],
                            knots,
                            params_tile,
                            spans_slice,
                            scales_slice,
                            flags_slice,
                            ders_slice,
                            cp_b,
                            w_b,
                            num_ctrlpts,
                            degree,
                            du,
                            order,
                            dim,
                            curve_cp_bounds[b],
                            tile_needs_safe_nonrat,
                            min_abs_ders,
                            has_special_samples,
                            tile_out,
                        )?;
                    }
                    Ok(())
                },
            )?;
        } else {
            let cp_0 = &ctrlpts_batch[..curve_cp_len];
            let w_0 = w_layout.for_curve(0, num_ctrlpts);
            let cp_bounds_0 = curve_cp_bounds[0];
            let tile_out = &mut out[tile_start * sample_stride..tile_end * sample_stride];
            try_for_each_indexed_chunk_mut(
                tile_len,
                tile_out,
                sample_stride,
                work_per_sample,
                |start_i, out_sub| {
                    let sub_len = out_sub.len() / sample_stride;
                    let end_i = start_i + sub_len;
                    eval_curve_tile(
                        &anchors[start_i * du..end_i * du],
                        knots,
                        &params_tile[start_i..end_i],
                        &spans_slice[start_i..end_i],
                        &scales_slice[start_i..end_i],
                        &flags_slice[start_i..end_i],
                        &ders_slice[start_i * ders_sample_stride..end_i * ders_sample_stride],
                        cp_0,
                        w_0,
                        num_ctrlpts,
                        degree,
                        du,
                        order,
                        dim,
                        cp_bounds_0,
                        tile_needs_safe_nonrat,
                        min_abs_ders,
                        has_special_samples,
                        out_sub,
                    )
                },
            )?;
        }

        tile_start = tile_end;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn eval_ders_curves_batch_into(
    knots: &[f64],
    degree: usize,
    ctrlpts_batch: &[f64],
    batch_size: usize,
    num_ctrlpts: usize,
    dim: usize,
    weights: Option<&[f64]>,
    params: &[f64],
    order: usize,
    side: Side,
    out: &mut [f64],
) -> Result<(), NurbsError> {
    let validated = validate_curve_batch_inputs(
        knots,
        degree,
        ctrlpts_batch,
        batch_size,
        num_ctrlpts,
        dim,
        weights,
        params,
        order,
    )?;
    eval_ders_curves_batch_validated_into(
        knots,
        degree,
        ctrlpts_batch,
        batch_size,
        num_ctrlpts,
        dim,
        params,
        order,
        side,
        &validated,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn eval_ders_curves_batch_side(
    knots: &[f64],
    degree: usize,
    ctrlpts_batch: &[f64],
    batch_size: usize,
    num_ctrlpts: usize,
    dim: usize,
    weights: Option<&[f64]>,
    params: &[f64],
    order: usize,
    side: Side,
) -> Result<Vec<f64>, NurbsError> {
    let validated = validate_curve_batch_inputs(
        knots,
        degree,
        ctrlpts_batch,
        batch_size,
        num_ctrlpts,
        dim,
        weights,
        params,
        order,
    )?;
    let total = batch_size * validated.curve_out_stride;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| NurbsError::InvalidRange {
            reason: "derivative batch output allocation exceeds available capacity",
        })?;
    out.resize(total, 0.0_f64);
    eval_ders_curves_batch_validated_into(
        knots,
        degree,
        ctrlpts_batch,
        batch_size,
        num_ctrlpts,
        dim,
        params,
        order,
        side,
        &validated,
        &mut out,
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn eval_ders_curves_batch(
    knots: &[f64],
    degree: usize,
    ctrlpts_batch: &[f64],
    batch_size: usize,
    num_ctrlpts: usize,
    dim: usize,
    weights: Option<&[f64]>,
    params: &[f64],
    order: usize,
) -> Result<Vec<f64>, NurbsError> {
    eval_ders_curves_batch_side(
        knots,
        degree,
        ctrlpts_batch,
        batch_size,
        num_ctrlpts,
        dim,
        weights,
        params,
        order,
        Side::Right,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extreme_span_ders_constant_proportional_and_subnormal() {
        let h = 1e-160_f64;
        let knots_c = vec![0.0, 0.0, 0.0, 0.0, h, h, h, h];
        let const_crv = NurbsCurve::from_points(
            3,
            &[[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
            knots_c.clone(),
            None,
        )
        .unwrap();
        for &t in &[0.3, 0.5] {
            let d = const_crv.eval_ders(t * h, 2).unwrap();
            assert_eq!(d, vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
            let db = const_crv.eval_ders_batch(&[t * h], 2).unwrap();
            assert_eq!(&db[2..], &[0.0, 0.0, 0.0, 0.0]);
            assert!((db[0] - 1.0).abs() <= 1e-15);
            assert!((db[1] - 1.0).abs() <= 1e-15);
        }

        let prop_crv = NurbsCurve::from_points(
            3,
            &[[0.0, 0.0], [h, h], [2.0 * h, -h], [3.0 * h, 0.0]],
            knots_c,
            None,
        )
        .unwrap();
        let dp = prop_crv.eval_ders(0.25 * h, 2).unwrap();
        let dpb = prop_crv.eval_ders_batch(&[0.25 * h], 2).unwrap();
        assert!(dp.iter().all(|v| v.is_finite()));
        assert!((dp[4] - 0.0).abs() <= 1e145);
        assert!((dp[5] - (-9.0e160)).abs() / 9.0e160 < 1e-13);
        for i in 0..dp.len() {
            let row_scale = {
                let row = i / 2;
                dp[row * 2].abs().max(dp[row * 2 + 1].abs()).max(1.0)
            };
            assert!(
                (dp[i] - dpb[i]).abs() <= 1e-13 * row_scale,
                "i={i} dp={dp:?} dpb={dpb:?}"
            );
        }

        let h_sub = 1e-310_f64;
        let sub_unit = NurbsCurve::from_points(
            1,
            &[[0.0, 0.0], [h_sub, 0.0]],
            vec![0.0, 0.0, h_sub, h_sub],
            None,
        )
        .unwrap();
        let ds = sub_unit.eval_ders(0.5 * h_sub, 1).unwrap();
        assert_eq!(ds, vec![0.5 * h_sub, 0.0, 1.0, 0.0]);
        let dsb = sub_unit.eval_ders_batch(&[0.5 * h_sub], 1).unwrap();
        assert_eq!(dsb, ds);

        let sub_overflow = NurbsCurve::from_points(
            1,
            &[[0.0, 0.0], [1.0, 0.0]],
            vec![0.0, 0.0, h_sub, h_sub],
            None,
        )
        .unwrap();
        assert!(matches!(
            sub_overflow.eval_ders(0.5 * h_sub, 1),
            Err(NurbsError::NonFiniteValue { .. })
        ));
        let mut scratch = sub_overflow.new_ders_scratch(1).unwrap();
        let scale_h = sub_overflow
            .eval_ders_rescaled_side_into_with_scratch(0.5 * h_sub, 1, Side::Right, &mut scratch)
            .unwrap();
        assert_eq!(scale_h, h_sub);
        assert!((scratch.out_buf[0] - 0.5).abs() < 1e-13);
        assert_eq!(&scratch.out_buf[1..4], &[0.0, 1.0, 0.0]);

        let const_rat = NurbsCurve::from_points(
            3,
            &[[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0]],
            vec![0.0, 0.0, 0.0, 0.0, h, h, h, h],
            Some(vec![1.0, 2.5, 0.7, 1.3]),
        )
        .unwrap();
        let dr = const_rat.eval_ders(0.3 * h, 2).unwrap();
        assert_eq!(dr, vec![1.0, 2.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_f9_active_basis_only_weight_scaling_curve() {
        let crv = NurbsCurve::from_points(
            1,
            &[[0.0, 0.0], [1.0, 2.0], [3.0, 0.0]],
            vec![0.0, 0.0, 0.5, 1.0, 1.0],
            Some(vec![1e200, 1e-200, 1e200]),
        )
        .unwrap();
        assert_eq!(crv.eval(0.5).unwrap(), vec![1.0, 2.0]);
        assert_eq!(crv.eval_batch(&[0.5]).unwrap(), vec![1.0, 2.0]);
        assert_eq!(crv.eval_ders(0.5, 0).unwrap(), vec![1.0, 2.0]);
        let csr0 = crv.basis_matrix_csr(&[0.5], 0, true).unwrap();
        assert_eq!(csr0.data, vec![1.0, 0.0]);

        assert!(matches!(
            crv.eval_ders(0.5, 1),
            Err(NurbsError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            crv.basis_matrix_csr(&[0.5], 1, true),
            Err(NurbsError::NonFiniteValue { .. })
        ));

        let const_extreme = NurbsCurve::from_points(
            1,
            &[[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]],
            vec![0.0, 0.0, 0.5, 1.0, 1.0],
            Some(vec![1e200, 1e-200, 1e200]),
        )
        .unwrap();
        assert_eq!(
            const_extreme.eval_ders(0.5, 1).unwrap(),
            vec![1.0, 2.0, 0.0, 0.0]
        );
    }

    #[test]
    fn test_eval_ders_curves_batch_parity_and_edge_cases() {
        let degree = 5usize;
        let num_ctrlpts = 18usize;
        let dim = 7usize;
        let batch_size = 8usize;
        let knots = crate::knot::generate_uniform(degree, num_ctrlpts).unwrap();

        let mut ctrlpts_batch = Vec::with_capacity(batch_size * num_ctrlpts * dim);
        let mut weights_batch = Vec::with_capacity(batch_size * num_ctrlpts);
        for b in 0..batch_size {
            for m in 0..num_ctrlpts {
                for d in 0..dim {
                    let phase = (b * 13 + m * 7 + d * 3) as f64 * 0.17;
                    ctrlpts_batch.push(phase.sin() + 0.25 * (phase * 0.5).cos());
                }
                weights_batch.push(0.5 + 1.5 * (((b * 5 + m * 11) % 17) as f64 / 16.0));
            }
        }
        let params: Vec<f64> = (0..65).map(|i| i as f64 / 64.0).collect();

        for &order in &[0usize, 2, 4, 7] {
            let out = eval_ders_curves_batch(
                &knots,
                degree,
                &ctrlpts_batch,
                batch_size,
                num_ctrlpts,
                dim,
                None,
                &params,
                order,
            )
            .unwrap();
            let stride = params.len() * (order + 1) * dim;
            for b in 0..batch_size {
                let cp = ctrlpts_batch[b * num_ctrlpts * dim..(b + 1) * num_ctrlpts * dim].to_vec();
                let crv = NurbsCurve::new(degree, dim, cp, knots.clone(), None).unwrap();
                let expected = crv.eval_ders_batch(&params, order).unwrap();
                let actual = &out[b * stride..(b + 1) * stride];
                let mut diff_sq = 0.0_f64;
                let mut ref_sq = 0.0_f64;
                for (&a, &e) in actual.iter().zip(expected.iter()) {
                    diff_sq += (a - e) * (a - e);
                    ref_sq += e * e;
                }
                let rel_l2 = (diff_sq / ref_sq.max(1e-30)).sqrt();
                assert!(
                    rel_l2 < 1e-14,
                    "non-rational order={order} b={b} rel_l2={rel_l2}"
                );
            }

            let out_shared = eval_ders_curves_batch(
                &knots,
                degree,
                &ctrlpts_batch,
                batch_size,
                num_ctrlpts,
                dim,
                Some(&weights_batch[..num_ctrlpts]),
                &params,
                order,
            )
            .unwrap();
            for b in 0..batch_size {
                let cp = ctrlpts_batch[b * num_ctrlpts * dim..(b + 1) * num_ctrlpts * dim].to_vec();
                let crv = NurbsCurve::new(
                    degree,
                    dim,
                    cp,
                    knots.clone(),
                    Some(weights_batch[..num_ctrlpts].to_vec()),
                )
                .unwrap();
                let expected = crv.eval_ders_batch(&params, order).unwrap();
                let actual = &out_shared[b * stride..(b + 1) * stride];
                for (&a, &e) in actual.iter().zip(expected.iter()) {
                    assert!(
                        (a - e).abs() <= 1e-11 * e.abs().max(1.0),
                        "shared rational order={order} b={b}: actual={a}, expected={e}"
                    );
                }
            }

            let out_batched = eval_ders_curves_batch(
                &knots,
                degree,
                &ctrlpts_batch,
                batch_size,
                num_ctrlpts,
                dim,
                Some(&weights_batch),
                &params,
                order,
            )
            .unwrap();
            for b in 0..batch_size {
                let cp = ctrlpts_batch[b * num_ctrlpts * dim..(b + 1) * num_ctrlpts * dim].to_vec();
                let w = weights_batch[b * num_ctrlpts..(b + 1) * num_ctrlpts].to_vec();
                let crv = NurbsCurve::new(degree, dim, cp, knots.clone(), Some(w)).unwrap();
                let expected = crv.eval_ders_batch(&params, order).unwrap();
                let actual = &out_batched[b * stride..(b + 1) * stride];
                for (&a, &e) in actual.iter().zip(expected.iter()) {
                    assert!(
                        (a - e).abs() <= 1e-11 * e.abs().max(1.0),
                        "batched rational order={order} b={b}: actual={a}, expected={e}"
                    );
                }
            }
        }

        let empty_b = eval_ders_curves_batch(&knots, degree, &[], 0, num_ctrlpts, dim, None, &params, 2).unwrap();
        assert!(empty_b.is_empty());
        assert!(matches!(
            eval_ders_curves_batch(&knots, degree, &[], 0, num_ctrlpts, dim, None, &[-0.1], 2),
            Err(NurbsError::ParameterOutOfDomain { .. })
        ));
        assert!(matches!(
            eval_ders_curves_batch(&knots, degree, &[], 0, num_ctrlpts, dim, None, &[f64::NAN], 2),
            Err(NurbsError::ParameterOutOfDomain { .. })
        ));
        let empty_n = eval_ders_curves_batch(
            &knots,
            degree,
            &ctrlpts_batch,
            batch_size,
            num_ctrlpts,
            dim,
            None,
            &[],
            2,
        )
        .unwrap();
        assert!(empty_n.is_empty());

        let h = 1e-160_f64;
        let extreme_knots = vec![0.0, 0.0, 0.0, 0.0, h, h, h, h];
        let extreme_cp = vec![
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0,
        ];
        let extreme_out = eval_ders_curves_batch(
            &extreme_knots,
            3,
            &extreme_cp,
            2,
            4,
            2,
            None,
            &[0.5 * h],
            2,
        )
        .unwrap();
        assert_eq!(&extreme_out[..6], &[1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        assert!((extreme_out[6] - 1.5).abs() < 1e-14);
        assert!((extreme_out[8] - 3.0 / h).abs() / (3.0 / h) < 1e-14);
    }
}
