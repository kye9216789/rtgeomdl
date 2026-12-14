use rayon::prelude::*;

use super::{NurbsSurface, STACK_DEGREE_LIMIT};
use crate::basis::{basis_funs_unchecked, find_span_from_hint};
use crate::error::NurbsError;
use crate::parallel::plan_parallel_chunk;

impl NurbsSurface {
    #[inline]
    pub(super) fn eval_work_per_item(&self) -> usize {
        let p1 = self.degree_u.saturating_add(1);
        let q1 = self.degree_v.saturating_add(1);
        let r = usize::from(self.weights.is_some());
        p1.saturating_mul(p1)
            .saturating_add(q1.saturating_mul(q1))
            .saturating_add(
                p1.saturating_mul(q1)
                    .saturating_mul(self.dim.saturating_add(r)),
            )
            .saturating_add(32)
    }

    #[inline]
    fn grid_contract_work_per_item(&self) -> usize {
        let p1 = self.degree_u.saturating_add(1);
        let q1 = self.degree_v.saturating_add(1);
        let r = usize::from(self.weights.is_some());
        p1.saturating_mul(q1)
            .saturating_mul(self.dim.saturating_add(r))
            .saturating_add(16)
    }

    pub fn eval(&self, u: f64, v: f64) -> Result<Vec<f64>, NurbsError> {
        let mut out = vec![0.0_f64; self.dim];
        self.eval_into(u, v, &mut out)?;
        Ok(out)
    }

    pub fn eval_into(&self, u: f64, v: f64, out: &mut [f64]) -> Result<(), NurbsError> {
        if out.len() != self.dim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: self.dim,
                actual: out.len(),
            });
        }
        let mut hint_u = self.degree_u;
        let mut hint_v = self.degree_v;
        if self.degree_u <= STACK_DEGREE_LIMIT && self.degree_v <= STACK_DEGREE_LIMIT {
            let mut bu = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            let mut lu = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            let mut ru = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            let mut bv = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            let mut lv = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            let mut rv = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            self.eval_with_scratch(
                u,
                v,
                out,
                &mut bu,
                &mut lu,
                &mut ru,
                &mut bv,
                &mut lv,
                &mut rv,
                &mut hint_u,
                &mut hint_v,
            )
        } else {
            let p1 = self.degree_u + 1;
            let q1 = self.degree_v + 1;
            let mut bu = vec![0.0_f64; p1];
            let mut lu = vec![0.0_f64; p1];
            let mut ru = vec![0.0_f64; p1];
            let mut bv = vec![0.0_f64; q1];
            let mut lv = vec![0.0_f64; q1];
            let mut rv = vec![0.0_f64; q1];
            self.eval_with_scratch(
                u,
                v,
                out,
                &mut bu,
                &mut lu,
                &mut ru,
                &mut bv,
                &mut lv,
                &mut rv,
                &mut hint_u,
                &mut hint_v,
            )
        }
    }

    pub fn eval_batch(&self, us: &[f64], vs: &[f64]) -> Result<Vec<f64>, NurbsError> {
        if us.len() != vs.len() {
            return Err(NurbsError::InvalidParameters {
                reason: "u and v parameter slices must have equal length",
            });
        }
        let total = us
            .len()
            .checked_mul(self.dim)
            .ok_or(NurbsError::InvalidRange {
                reason: "surface batch output size overflows usize",
            })?;
        let mut out = vec![0.0_f64; total];
        self.eval_batch_into(us, vs, &mut out)?;
        Ok(out)
    }

    pub fn eval_batch_into(
        &self,
        us: &[f64],
        vs: &[f64],
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        if us.len() != vs.len() {
            return Err(NurbsError::InvalidParameters {
                reason: "u and v parameter slices must have equal length",
            });
        }
        let expected = us
            .len()
            .checked_mul(self.dim)
            .ok_or(NurbsError::InvalidRange {
                reason: "surface batch output size overflows usize",
            })?;
        if out.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: out.len(),
            });
        }
        if us.is_empty() {
            return Ok(());
        }

        match plan_parallel_chunk(us.len(), self.eval_work_per_item()) {
            None => self.eval_batch_chunk(us, vs, out),
            Some(chunk_size) => {
                let out_chunk_len = chunk_size * self.dim;
                us.par_chunks(chunk_size)
                    .zip(vs.par_chunks(chunk_size))
                    .zip(out.par_chunks_mut(out_chunk_len))
                    .try_for_each(|((u_chunk, v_chunk), out_chunk)| {
                        self.eval_batch_chunk(u_chunk, v_chunk, out_chunk)
                    })
            }
        }
    }

    fn eval_batch_chunk(&self, us: &[f64], vs: &[f64], out: &mut [f64]) -> Result<(), NurbsError> {
        let mut hint_u = self.degree_u;
        let mut hint_v = self.degree_v;
        if self.degree_u <= STACK_DEGREE_LIMIT && self.degree_v <= STACK_DEGREE_LIMIT {
            let mut bu = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            let mut lu = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            let mut ru = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            let mut bv = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            let mut lv = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            let mut rv = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            for ((&u, &v), pt_out) in us
                .iter()
                .zip(vs.iter())
                .zip(out.chunks_exact_mut(self.dim))
            {
                self.eval_with_scratch(
                    u,
                    v,
                    pt_out,
                    &mut bu,
                    &mut lu,
                    &mut ru,
                    &mut bv,
                    &mut lv,
                    &mut rv,
                    &mut hint_u,
                    &mut hint_v,
                )?;
            }
        } else {
            let p1 = self.degree_u + 1;
            let q1 = self.degree_v + 1;
            let mut bu = vec![0.0_f64; p1];
            let mut lu = vec![0.0_f64; p1];
            let mut ru = vec![0.0_f64; p1];
            let mut bv = vec![0.0_f64; q1];
            let mut lv = vec![0.0_f64; q1];
            let mut rv = vec![0.0_f64; q1];
            for ((&u, &v), pt_out) in us
                .iter()
                .zip(vs.iter())
                .zip(out.chunks_exact_mut(self.dim))
            {
                self.eval_with_scratch(
                    u,
                    v,
                    pt_out,
                    &mut bu,
                    &mut lu,
                    &mut ru,
                    &mut bv,
                    &mut lv,
                    &mut rv,
                    &mut hint_u,
                    &mut hint_v,
                )?;
            }
        }
        Ok(())
    }

    pub fn eval_grid(&self, us: &[f64], vs: &[f64]) -> Result<Vec<f64>, NurbsError> {
        let total = us
            .len()
            .checked_mul(vs.len())
            .and_then(|n| n.checked_mul(self.dim))
            .ok_or(NurbsError::InvalidRange {
                reason: "surface grid output size overflows usize",
            })?;
        let mut out = vec![0.0_f64; total];
        self.eval_grid_into(us, vs, &mut out)?;
        Ok(out)
    }

    pub fn eval_grid_into(
        &self,
        us: &[f64],
        vs: &[f64],
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let total_pts = us
            .len()
            .checked_mul(vs.len())
            .ok_or(NurbsError::InvalidRange {
                reason: "surface grid size overflows usize",
            })?;
        let expected = total_pts
            .checked_mul(self.dim)
            .ok_or(NurbsError::InvalidRange {
                reason: "surface grid output size overflows usize",
            })?;
        if out.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: out.len(),
            });
        }
        if total_pts == 0 {
            return Ok(());
        }

        let (spans_u, nu_vals) =
            precompute_basis_1d(us, self.num_ctrlpts_u, self.degree_u, &self.knots_u)?;
        let (spans_v, nv_vals) =
            precompute_basis_1d(vs, self.num_ctrlpts_v, self.degree_v, &self.knots_v)?;

        let p1 = self.degree_u + 1;
        let q1 = self.degree_v + 1;
        let nv_len = vs.len();
        let dim = self.dim;

        match plan_parallel_chunk(total_pts, self.grid_contract_work_per_item()) {
            None => {
                for (flat_idx, pt_out) in out.chunks_exact_mut(dim).enumerate() {
                    let iu = flat_idx / nv_len;
                    let jv = flat_idx % nv_len;
                    self.contract_point(
                        spans_u[iu],
                        &nu_vals[iu * p1..(iu + 1) * p1],
                        spans_v[jv],
                        &nv_vals[jv * q1..(jv + 1) * q1],
                        us[iu],
                        pt_out,
                    )?;
                }
                Ok(())
            }
            Some(chunk_size) => {
                let out_chunk_len = chunk_size * dim;
                out.par_chunks_mut(out_chunk_len)
                    .enumerate()
                    .try_for_each(|(chunk_idx, out_chunk)| {
                        let base_idx = chunk_idx * chunk_size;
                        for (local_idx, pt_out) in out_chunk.chunks_exact_mut(dim).enumerate() {
                            let flat_idx = base_idx + local_idx;
                            let iu = flat_idx / nv_len;
                            let jv = flat_idx % nv_len;
                            self.contract_point(
                                spans_u[iu],
                                &nu_vals[iu * p1..(iu + 1) * p1],
                                spans_v[jv],
                                &nv_vals[jv * q1..(jv + 1) * q1],
                                us[iu],
                                pt_out,
                            )?;
                        }
                        Ok(())
                    })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn eval_with_scratch(
        &self,
        u: f64,
        v: f64,
        out: &mut [f64],
        bu: &mut [f64],
        lu: &mut [f64],
        ru: &mut [f64],
        bv: &mut [f64],
        lv: &mut [f64],
        rv: &mut [f64],
        hint_u: &mut usize,
        hint_v: &mut usize,
    ) -> Result<(), NurbsError> {
        let p = self.degree_u;
        let q = self.degree_v;
        let (u_min, u_max) = self.domain_u();
        if !(u >= u_min && u <= u_max) {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
        let (v_min, v_max) = self.domain_v();
        if !(v >= v_min && v <= v_max) {
            return Err(NurbsError::ParameterOutOfDomain {
                u: v,
                start: v_min,
                end: v_max,
            });
        }

        let span_u = find_span_from_hint(self.num_ctrlpts_u - 1, p, u, &self.knots_u, *hint_u);
        *hint_u = span_u;
        let span_v = find_span_from_hint(self.num_ctrlpts_v - 1, q, v, &self.knots_v, *hint_v);
        *hint_v = span_v;

        basis_funs_unchecked(span_u, u, p, &self.knots_u, bu, lu, ru);
        basis_funs_unchecked(span_v, v, q, &self.knots_v, bv, lv, rv);

        self.contract_point(span_u, &bu[..=p], span_v, &bv[..=q], u, out)
    }

    #[inline]
    fn contract_point(
        &self,
        span_u: usize,
        bu: &[f64],
        span_v: usize,
        bv: &[f64],
        u: f64,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let first_u = span_u - self.degree_u;
        let first_v = span_v - self.degree_v;
        let nv = self.num_ctrlpts_v;
        let dim = self.dim;

        match (&self.weights, dim) {
            (None, 3) => {
                let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
                for (l, &nu_l) in bu.iter().enumerate() {
                    let row_base = (first_u + l) * nv + first_v;
                    let (mut rx, mut ry, mut rz) = (0.0, 0.0, 0.0);
                    for (k, &nv_k) in bv.iter().enumerate() {
                        let off = (row_base + k) * 3;
                        rx += nv_k * self.ctrlpts[off];
                        ry += nv_k * self.ctrlpts[off + 1];
                        rz += nv_k * self.ctrlpts[off + 2];
                    }
                    sx += nu_l * rx;
                    sy += nu_l * ry;
                    sz += nu_l * rz;
                }
                out[0] = sx;
                out[1] = sy;
                out[2] = sz;
                Ok(())
            }
            (None, _) => {
                out.fill(0.0);
                for (l, &nu_l) in bu.iter().enumerate() {
                    let row_base = (first_u + l) * nv + first_v;
                    for (k, &nv_k) in bv.iter().enumerate() {
                        let w = nu_l * nv_k;
                        let off = (row_base + k) * dim;
                        let cp = &self.ctrlpts[off..off + dim];
                        for (acc, &coord) in out.iter_mut().zip(cp.iter()) {
                            *acc += w * coord;
                        }
                    }
                }
                Ok(())
            }
            (Some(weights), 3) => {
                let (mut sx, mut sy, mut sz, mut sw) = (0.0, 0.0, 0.0, 0.0);
                for (l, &nu_l) in bu.iter().enumerate() {
                    let row_base = (first_u + l) * nv + first_v;
                    let (mut rx, mut ry, mut rz, mut rw) = (0.0, 0.0, 0.0, 0.0);
                    for (k, &nv_k) in bv.iter().enumerate() {
                        let cp_idx = row_base + k;
                        let bw = nv_k * weights[cp_idx];
                        rw += bw;
                        let off = cp_idx * 3;
                        rx += bw * self.ctrlpts[off];
                        ry += bw * self.ctrlpts[off + 1];
                        rz += bw * self.ctrlpts[off + 2];
                    }
                    sx += nu_l * rx;
                    sy += nu_l * ry;
                    sz += nu_l * rz;
                    sw += nu_l * rw;
                }
                if !sw.is_finite() || sw == 0.0 {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                }
                let inv_w = 1.0 / sw;
                out[0] = sx * inv_w;
                out[1] = sy * inv_w;
                out[2] = sz * inv_w;
                Ok(())
            }
            (Some(weights), _) => {
                out.fill(0.0);
                let mut w_sum = 0.0;
                for (l, &nu_l) in bu.iter().enumerate() {
                    let row_base = (first_u + l) * nv + first_v;
                    for (k, &nv_k) in bv.iter().enumerate() {
                        let cp_idx = row_base + k;
                        let nw = nu_l * nv_k * weights[cp_idx];
                        w_sum += nw;
                        let off = cp_idx * dim;
                        let cp = &self.ctrlpts[off..off + dim];
                        for (acc, &coord) in out.iter_mut().zip(cp.iter()) {
                            *acc += nw * coord;
                        }
                    }
                }
                if !w_sum.is_finite() || w_sum == 0.0 {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                }
                let inv_w = 1.0 / w_sum;
                for acc in out.iter_mut() {
                    *acc *= inv_w;
                }
                Ok(())
            }
        }
    }
}

fn precompute_basis_1d(
    params: &[f64],
    num_ctrlpts: usize,
    degree: usize,
    knots: &[f64],
) -> Result<(Vec<usize>, Vec<f64>), NurbsError> {
    let p1 = degree + 1;
    let u_min = knots[degree];
    let u_max = knots[num_ctrlpts];
    let n = num_ctrlpts - 1;

    let mut spans = Vec::with_capacity(params.len());
    let mut vals = vec![0.0_f64; params.len() * p1];
    let mut hint = degree;

    if degree <= STACK_DEGREE_LIMIT {
        let mut left = [0.0_f64; STACK_DEGREE_LIMIT + 1];
        let mut right = [0.0_f64; STACK_DEGREE_LIMIT + 1];
        for (idx, &t) in params.iter().enumerate() {
            if !(t >= u_min && t <= u_max) {
                return Err(NurbsError::ParameterOutOfDomain {
                    u: t,
                    start: u_min,
                    end: u_max,
                });
            }
            let span = find_span_from_hint(n, degree, t, knots, hint);
            hint = span;
            spans.push(span);
            let slot = &mut vals[idx * p1..(idx + 1) * p1];
            basis_funs_unchecked(span, t, degree, knots, slot, &mut left, &mut right);
        }
    } else {
        let mut left = vec![0.0_f64; p1];
        let mut right = vec![0.0_f64; p1];
        for (idx, &t) in params.iter().enumerate() {
            if !(t >= u_min && t <= u_max) {
                return Err(NurbsError::ParameterOutOfDomain {
                    u: t,
                    start: u_min,
                    end: u_max,
                });
            }
            let span = find_span_from_hint(n, degree, t, knots, hint);
            hint = span;
            spans.push(span);
            let slot = &mut vals[idx * p1..(idx + 1) * p1];
            basis_funs_unchecked(span, t, degree, knots, slot, &mut left, &mut right);
        }
    }

    Ok((spans, vals))
}
