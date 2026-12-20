use super::{CurveDersScratch, NurbsCurve, PreparedCurve, STACK_DEGREE_LIMIT};
use crate::basis::{
    all_basis_funs_into, ders_basis_funs_into, ders_basis_funs_with_scratch, find_span_from_hint,
    find_span_side, DersBasisScratch, Side, MAX_DERIV_ORDER,
};
use crate::error::NurbsError;
use crate::homog::{
    geometric_weight_scale, lift_strided_scaled, pow2_max_scale, rat_deriv_quotient_1d_unchecked,
};
use crate::parallel::try_for_each_chunk_1;

const DERS_BASIS_OVERHEAD_WORK: usize = 24;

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
            return self.eval_ders_with_buffers(
                u,
                order,
                side,
                out,
                &mut ders_buf[..ders_len],
                &mut ad_buf[..expected],
                &mut wd_buf[..=order],
                None,
                &mut hint,
            );
        }
        if ders_len <= 85 && expected <= 20 && order <= 4 {
            let mut ders_buf = [0.0_f64; 85];
            let mut ad_buf = [0.0_f64; 20];
            let mut wd_buf = [0.0_f64; 5];
            return self.eval_ders_with_buffers(
                u,
                order,
                side,
                out,
                &mut ders_buf[..ders_len],
                &mut ad_buf[..expected],
                &mut wd_buf[..=order],
                None,
                &mut hint,
            );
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
        if self.weights.is_some() {
            if scratch.ad_buf.len() < expected {
                scratch.ad_buf.resize(expected, 0.0);
            }
            if scratch.wd_buf.len() < order + 1 {
                scratch.wd_buf.resize(order + 1, 0.0);
            }
            self.eval_ders_with_buffers(
                u,
                order,
                side,
                out,
                &mut scratch.ders_buf[..ders_len],
                &mut scratch.ad_buf[..expected],
                &mut scratch.wd_buf[..=order],
                Some(&mut scratch.basis_scratch),
                &mut scratch.hint,
            )
        } else {
            self.eval_ders_with_buffers(
                u,
                order,
                side,
                out,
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
            self.eval_ders_with_buffers(
                u,
                order,
                side,
                &mut scratch.out_buf[..expected],
                &mut scratch.ders_buf[..ders_len],
                &mut scratch.ad_buf[..expected],
                &mut scratch.wd_buf[..=order],
                Some(&mut scratch.basis_scratch),
                &mut scratch.hint,
            )?;
        } else {
            self.eval_ders_with_buffers(
                u,
                order,
                side,
                &mut scratch.out_buf[..expected],
                &mut scratch.ders_buf[..ders_len],
                &mut scratch.ad_buf,
                &mut scratch.wd_buf,
                Some(&mut scratch.basis_scratch),
                &mut scratch.hint,
            )?;
        }
        Ok(&scratch.out_buf[..expected])
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_ders_with_buffers(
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
    ) -> Result<(), NurbsError> {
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
        match basis_scratch {
            Some(bs) => ders_basis_funs_with_scratch(span, u, p, du, &self.knots, ders_buf, bs),
            None => ders_basis_funs_into(span, u, p, du, &self.knots, ders_buf)?,
        }

        let first_cp = span - p;
        let basis_stride = p + 1;

        match &self.weights {
            None => {
                out.fill(0.0);
                for k in 0..=du {
                    let row_out = &mut out[k * dim..(k + 1) * dim];
                    let ders_row = &ders_buf[k * basis_stride..(k + 1) * basis_stride];
                    for (j, &nd) in ders_row.iter().enumerate() {
                        let cp_off = (first_cp + j) * dim;
                        let cp = &self.ctrlpts[cp_off..cp_off + dim];
                        for (acc, &coord) in row_out.iter_mut().zip(cp.iter()) {
                            *acc += nd * coord;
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
                Ok(())
            }
            Some(weights) => {
                let mut w_min = f64::INFINITY;
                let mut w_max = 0.0_f64;
                for &wj in &weights[first_cp..first_cp + basis_stride] {
                    if wj < w_min {
                        w_min = wj;
                    }
                    if wj > w_max {
                        w_max = wj;
                    }
                }
                if !w_max.is_finite() || w_max <= 0.0 {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                }
                let scale = if w_min >= 1e-30 && w_max <= 1e30 {
                    1.0
                } else {
                    pow2_max_scale(w_max)
                };
                let inv_scale = 1.0 / scale;
                let use_mul = inv_scale.is_finite();
                ad_buf.fill(0.0);
                wd_buf.fill(0.0);
                for k in 0..=du {
                    let ad_row = &mut ad_buf[k * dim..(k + 1) * dim];
                    let ders_row = &ders_buf[k * basis_stride..(k + 1) * basis_stride];
                    let mut w_k = 0.0;
                    for (j, &nd) in ders_row.iter().enumerate() {
                        let cp_idx = first_cp + j;
                        let wj = if scale == 1.0 {
                            weights[cp_idx]
                        } else if use_mul {
                            weights[cp_idx] * inv_scale
                        } else {
                            weights[cp_idx] / scale
                        };
                        let nw = nd * wj;
                        w_k += nw;
                        let cp_off = cp_idx * dim;
                        let cp = &self.ctrlpts[cp_off..cp_off + dim];
                        for (acc, &coord) in ad_row.iter_mut().zip(cp.iter()) {
                            *acc += nw * coord;
                        }
                    }
                    wd_buf[k] = w_k;
                }
                rat_deriv_quotient_1d_unchecked(ad_buf, wd_buf, dim, order, u, out)?;
                let u_min = self.knots[p];
                let u_max = self.knots[num_ctrlpts];
                if u == u_min && self.knots[0] == u_min {
                    out[..dim].copy_from_slice(&self.ctrlpts[..dim]);
                } else if u == u_max && self.knots[self.knots.len() - 1] == u_max {
                    let last = (num_ctrlpts - 1) * dim;
                    out[..dim].copy_from_slice(&self.ctrlpts[last..last + dim]);
                }
                Ok(())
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
