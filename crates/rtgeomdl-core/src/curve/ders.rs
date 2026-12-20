use super::{CurveDersScratch, NurbsCurve, PreparedCurve, STACK_DEGREE_LIMIT};
use crate::basis::{
    all_basis_funs_into, ders_basis_funs_into, ders_basis_funs_rescaled_with_scratch, div_pow_k,
    find_span_from_hint, find_span_side, needs_ders_rescale, DersBasisScratch, Side,
    MAX_DERIV_ORDER,
};
use crate::error::NurbsError;
use crate::homog::{
    geometric_weight_scale, lift_strided_scaled, pow2_max_scale, rat_deriv_quotient_1d_unchecked,
};
use crate::parallel::try_for_each_chunk_1;

const DERS_BASIS_OVERHEAD_WORK: usize = 24;

#[inline]
fn active_weight_scale(basis0: &[f64], weights: &[f64], first: usize) -> Option<f64> {
    let mut w_min = f64::INFINITY;
    let mut w_max = 0.0_f64;
    for (j, &n_j) in basis0.iter().enumerate() {
        if n_j != 0.0 {
            let wj = weights[first + j];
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
    Some(if w_min >= 1e-30 && w_max <= 1e30 {
        1.0
    } else {
        pow2_max_scale(w_max)
    })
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
fn span_shift_finite(ctrlpts: &[f64], first_cp: usize, count: usize, dim: usize) -> bool {
    let cp0 = &ctrlpts[first_cp * dim..(first_cp + 1) * dim];
    for j in 1..count {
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
                    context: "eval_ders",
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
            return unscale_curve_ders(out, self.dim, order, scale_h);
        }
        if ders_len <= 85 && expected <= 20 && order <= 4 {
            let mut ders_buf = [0.0_f64; 85];
            let mut ad_buf = [0.0_f64; 20];
            let mut wd_buf = [0.0_f64; 5];
            let scale_h = self.eval_ders_rescaled_with_buffers(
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
            return unscale_curve_ders(out, self.dim, order, scale_h);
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
        unscale_curve_ders(out, self.dim, order, scale_h)
    }

    pub(crate) fn eval_ders_rescaled_side_into_with_scratch(
        &self,
        u: f64,
        order: usize,
        side: Side,
        scratch: &mut CurveDersScratch,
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
        let scale_h = self.eval_ders_rescaled_side_into_with_scratch(u, order, side, scratch)?;
        unscale_curve_ders(&mut scratch.out_buf[..expected], self.dim, order, scale_h)?;
        Ok(&scratch.out_buf[..expected])
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_ders_rescaled_with_buffers(
        &self,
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
        let shift_ok = scale_h != 1.0 && span_shift_finite(&self.ctrlpts, first_cp, basis_stride, dim);
        let cp0 = &self.ctrlpts[first_cp * dim..(first_cp + 1) * dim];

        match &self.weights {
            None => {
                out.fill(0.0);
                for k in 0..=du {
                    let row_out = &mut out[k * dim..(k + 1) * dim];
                    let ders_row = &ders_buf[k * basis_stride..(k + 1) * basis_stride];
                    for (j, &nd) in ders_row.iter().enumerate() {
                        if nd == 0.0 {
                            continue;
                        }
                        let cp_off = (first_cp + j) * dim;
                        let cp = &self.ctrlpts[cp_off..cp_off + dim];
                        if shift_ok {
                            for d in 0..dim {
                                row_out[d] += nd * (cp[d] - cp0[d]);
                            }
                        } else {
                            for (acc, &coord) in row_out.iter_mut().zip(cp.iter()) {
                                *acc += nd * coord;
                            }
                        }
                    }
                }
                if shift_ok {
                    for d in 0..dim {
                        out[d] += cp0[d];
                    }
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
                let Some(scale) = active_weight_scale(&ders_buf[..basis_stride], weights, first_cp)
                else {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                };
                let inv_scale = 1.0 / scale;
                let use_mul = inv_scale.is_finite();
                ad_buf.fill(0.0);
                wd_buf.fill(0.0);
                let mut deriv_overflow = false;
                let mut overflow_idx = 0usize;
                for k in 0..=du {
                    let ad_row = &mut ad_buf[k * dim..(k + 1) * dim];
                    let ders_row = &ders_buf[k * basis_stride..(k + 1) * basis_stride];
                    let mut w_k = 0.0;
                    for (j, &nd) in ders_row.iter().enumerate() {
                        if nd == 0.0 {
                            continue;
                        }
                        let cp_idx = first_cp + j;
                        let wj = scale_w(weights[cp_idx], scale, inv_scale, use_mul);
                        let nw = nd * wj;
                        if !wj.is_finite() || !nw.is_finite() {
                            deriv_overflow = true;
                            overflow_idx = cp_idx;
                            break;
                        }
                        w_k += nw;
                        let cp_off = cp_idx * dim;
                        let cp = &self.ctrlpts[cp_off..cp_off + dim];
                        if shift_ok {
                            for d in 0..dim {
                                ad_row[d] += nw * (cp[d] - cp0[d]);
                            }
                        } else {
                            for (acc, &coord) in ad_row.iter_mut().zip(cp.iter()) {
                                *acc += nw * coord;
                            }
                        }
                    }
                    if deriv_overflow {
                        break;
                    }
                    if !w_k.is_finite() || ad_row.iter().any(|v| !v.is_finite()) {
                        deriv_overflow = true;
                        overflow_idx = k * dim;
                        break;
                    }
                    wd_buf[k] = w_k;
                }
                if deriv_overflow {
                    let w0 = wd_buf[0];
                    if !w0.is_finite() || w0 == 0.0 {
                        return Err(NurbsError::ZeroRationalDenominator { u });
                    }
                    if span_pts_equal(&self.ctrlpts, first_cp, basis_stride, dim) {
                        out[..dim].copy_from_slice(cp0);
                        out[dim..].fill(0.0);
                        return Ok(scale_h);
                    }
                    return Err(NurbsError::NonFiniteValue {
                        context: "eval_ders",
                        index: overflow_idx,
                        value: f64::INFINITY,
                    });
                }
                rat_deriv_quotient_1d_unchecked(ad_buf, wd_buf, dim, order, u, out)?;
                if shift_ok {
                    for d in 0..dim {
                        out[d] += cp0[d];
                    }
                }
                if scale_h != 1.0 || scale != 1.0 {
                    for (idx, slot) in out.iter_mut().enumerate() {
                        let val = *slot;
                        if !val.is_finite() {
                            if idx >= dim
                                && span_pts_equal(&self.ctrlpts, first_cp, basis_stride, dim)
                            {
                                *slot = 0.0;
                            } else {
                                return Err(NurbsError::NonFiniteValue {
                                    context: "eval_ders",
                                    index: idx,
                                    value: val,
                                });
                            }
                        }
                    }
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
}
