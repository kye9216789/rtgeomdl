use rayon::prelude::*;

use super::{NurbsSurface, STACK_DEGREE_LIMIT};
use crate::basis::{
    basis_funs_cached, basis_funs_unchecked, find_span_from_hint, span_recip_len,
};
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
    fn grid_contract_work_per_item(&self, nu_eval: usize, touched_u: usize) -> usize {
        let p1 = self.degree_u.saturating_add(1);
        let q1 = self.degree_v.saturating_add(1);
        let ncomp = self.dim.saturating_add(usize::from(self.weights.is_some()));
        let precompute_amortized = touched_u
            .saturating_mul(q1)
            .saturating_mul(ncomp)
            .div_ceil(nu_eval.max(1));
        p1.saturating_mul(ncomp)
            .saturating_add(16)
            .saturating_add(precompute_amortized)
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
        let mut cached_span_u = usize::MAX;
        let mut cached_span_v = usize::MAX;
        if self.degree_u <= 3 && self.degree_v <= 3 {
            let mut bu = [0.0_f64; 4];
            let mut lu = [0.0_f64; 4];
            let mut ru = [0.0_f64; 4];
            let mut rec_u = [0.0_f64; 6];
            let mut bv = [0.0_f64; 4];
            let mut lv = [0.0_f64; 4];
            let mut rv = [0.0_f64; 4];
            let mut rec_v = [0.0_f64; 6];
            for ((&u, &v), pt_out) in us
                .iter()
                .zip(vs.iter())
                .zip(out.chunks_exact_mut(self.dim))
            {
                self.eval_with_cached_recip(
                    u,
                    v,
                    pt_out,
                    &mut bu,
                    &mut lu,
                    &mut ru,
                    &mut rec_u,
                    &mut cached_span_u,
                    &mut bv,
                    &mut lv,
                    &mut rv,
                    &mut rec_v,
                    &mut cached_span_v,
                    &mut hint_u,
                    &mut hint_v,
                )?;
            }
        } else if self.degree_u <= STACK_DEGREE_LIMIT && self.degree_v <= STACK_DEGREE_LIMIT {
            let mut bu = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            let mut lu = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            let mut ru = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            let mut rec_u = [0.0_f64; STACK_DEGREE_LIMIT * (STACK_DEGREE_LIMIT + 1) / 2];
            let mut bv = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            let mut lv = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            let mut rv = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            let mut rec_v = [0.0_f64; STACK_DEGREE_LIMIT * (STACK_DEGREE_LIMIT + 1) / 2];
            for ((&u, &v), pt_out) in us
                .iter()
                .zip(vs.iter())
                .zip(out.chunks_exact_mut(self.dim))
            {
                self.eval_with_cached_recip(
                    u,
                    v,
                    pt_out,
                    &mut bu,
                    &mut lu,
                    &mut ru,
                    &mut rec_u,
                    &mut cached_span_u,
                    &mut bv,
                    &mut lv,
                    &mut rv,
                    &mut rec_v,
                    &mut cached_span_v,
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
            let mut rec_u = vec![0.0_f64; span_recip_len(self.degree_u)];
            let mut bv = vec![0.0_f64; q1];
            let mut lv = vec![0.0_f64; q1];
            let mut rv = vec![0.0_f64; q1];
            let mut rec_v = vec![0.0_f64; span_recip_len(self.degree_v)];
            for ((&u, &v), pt_out) in us
                .iter()
                .zip(vs.iter())
                .zip(out.chunks_exact_mut(self.dim))
            {
                self.eval_with_cached_recip(
                    u,
                    v,
                    pt_out,
                    &mut bu,
                    &mut lu,
                    &mut ru,
                    &mut rec_u,
                    &mut cached_span_u,
                    &mut bv,
                    &mut lv,
                    &mut rv,
                    &mut rec_v,
                    &mut cached_span_v,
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

        let p = self.degree_u;
        let p1 = p + 1;
        let q1 = self.degree_v + 1;
        let nu_eval = us.len();
        let nv_eval = vs.len();
        let dim = self.dim;
        let ncomp = dim + usize::from(self.weights.is_some());

        let mut touched_mask = vec![false; self.num_ctrlpts_u];
        for &span_u in &spans_u {
            let first_u = span_u - p;
            touched_mask[first_u..=span_u].fill(true);
        }
        let mut touched_rows = Vec::with_capacity(self.num_ctrlpts_u);
        let mut row_to_compact = vec![usize::MAX; self.num_ctrlpts_u];
        for (r, &used) in touched_mask.iter().enumerate() {
            if used {
                row_to_compact[r] = touched_rows.len();
                touched_rows.push(r);
            }
        }
        let r_u = touched_rows.len();
        let compact_first_u: Vec<usize> = spans_u
            .iter()
            .map(|&span_u| row_to_compact[span_u - p])
            .collect();

        let row_stride = r_u * ncomp;
        let work_per_item = self.grid_contract_work_per_item(nu_eval, r_u);

        match plan_parallel_chunk(total_pts, work_per_item) {
            None => {
                let v_tile = (4096 / row_stride.max(1)).clamp(8, 64).min(nv_eval);
                let mut r_tile = vec![0.0_f64; v_tile * row_stride];
                let mut jv_start = 0;
                while jv_start < nv_eval {
                    let tile_len = v_tile.min(nv_eval - jv_start);
                    self.fill_v_contracted_rows(
                        &touched_rows,
                        &spans_v[jv_start..jv_start + tile_len],
                        &nv_vals[jv_start * q1..(jv_start + tile_len) * q1],
                        &mut r_tile[..tile_len * row_stride],
                    );
                    for iu in 0..nu_eval {
                        let bu = &nu_vals[iu * p1..(iu + 1) * p1];
                        let first_c = compact_first_u[iu];
                        let u_val = us[iu];
                        let out_row = &mut out
                            [(iu * nv_eval + jv_start) * dim..(iu * nv_eval + jv_start + tile_len) * dim];
                        for (jv_local, pt_out) in out_row.chunks_exact_mut(dim).enumerate() {
                            let r_base = (jv_local * r_u + first_c) * ncomp;
                            self.contract_u_from_r(
                                bu,
                                &r_tile[r_base..r_base + p1 * ncomp],
                                u_val,
                                pt_out,
                            )?;
                        }
                    }
                    jv_start += tile_len;
                }
                Ok(())
            }
            Some(chunk_size) => {
                let full_r_elems = nv_eval.saturating_mul(row_stride);
                if full_r_elems <= 262_144 {
                    let mut r_full = vec![0.0_f64; full_r_elems];
                    let pre_work = r_u.saturating_mul(q1).saturating_mul(ncomp);
                    match plan_parallel_chunk(nv_eval, pre_work) {
                        None => {
                            self.fill_v_contracted_rows(&touched_rows, &spans_v, &nv_vals, &mut r_full);
                        }
                        Some(v_chunk) => {
                            r_full
                                .par_chunks_mut(v_chunk * row_stride)
                                .enumerate()
                                .for_each(|(c_idx, r_chunk)| {
                                    let j0 = c_idx * v_chunk;
                                    let j_len = r_chunk.len() / row_stride;
                                    self.fill_v_contracted_rows(
                                        &touched_rows,
                                        &spans_v[j0..j0 + j_len],
                                        &nv_vals[j0 * q1..(j0 + j_len) * q1],
                                        r_chunk,
                                    );
                                });
                        }
                    }

                    let out_chunk_len = chunk_size * dim;
                    out.par_chunks_mut(out_chunk_len)
                        .enumerate()
                        .try_for_each(|(chunk_idx, out_chunk)| {
                            let base_idx = chunk_idx * chunk_size;
                            for (local_idx, pt_out) in out_chunk.chunks_exact_mut(dim).enumerate() {
                                let flat_idx = base_idx + local_idx;
                                let iu = flat_idx / nv_eval;
                                let jv = flat_idx % nv_eval;
                                let first_c = compact_first_u[iu];
                                let r_base = (jv * r_u + first_c) * ncomp;
                                self.contract_u_from_r(
                                    &nu_vals[iu * p1..(iu + 1) * p1],
                                    &r_full[r_base..r_base + p1 * ncomp],
                                    us[iu],
                                    pt_out,
                                )?;
                            }
                            Ok(())
                        })
                } else {
                    let out_chunk_len = chunk_size * dim;
                    out.par_chunks_mut(out_chunk_len)
                        .enumerate()
                        .try_for_each(|(chunk_idx, out_chunk)| {
                            let base_idx = chunk_idx * chunk_size;
                            for (local_idx, pt_out) in out_chunk.chunks_exact_mut(dim).enumerate() {
                                let flat_idx = base_idx + local_idx;
                                let iu = flat_idx / nv_eval;
                                let jv = flat_idx % nv_eval;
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
    }

    fn fill_v_contracted_rows(
        &self,
        touched_rows: &[usize],
        spans_v: &[usize],
        nv_vals: &[f64],
        r_out: &mut [f64],
    ) {
        let q = self.degree_v;
        let q1 = q + 1;
        let nv = self.num_ctrlpts_v;
        let dim = self.dim;
        let r_u = touched_rows.len();
        let ncomp = dim + usize::from(self.weights.is_some());
        let row_stride = r_u * ncomp;

        match (&self.weights, dim) {
            (None, 3) => {
                for (jv_local, (&span_v, r_slice)) in spans_v
                    .iter()
                    .zip(r_out.chunks_exact_mut(row_stride))
                    .enumerate()
                {
                    let first_v = span_v - q;
                    let bv = &nv_vals[jv_local * q1..(jv_local + 1) * q1];
                    for (ci, &u_row) in touched_rows.iter().enumerate() {
                        let row_base = u_row * nv + first_v;
                        let (mut rx, mut ry, mut rz) = (0.0, 0.0, 0.0);
                        for (k, &nv_k) in bv.iter().enumerate() {
                            let off = (row_base + k) * 3;
                            rx += nv_k * self.ctrlpts[off];
                            ry += nv_k * self.ctrlpts[off + 1];
                            rz += nv_k * self.ctrlpts[off + 2];
                        }
                        let dst = ci * 3;
                        r_slice[dst] = rx;
                        r_slice[dst + 1] = ry;
                        r_slice[dst + 2] = rz;
                    }
                }
            }
            (None, _) => {
                r_out.fill(0.0);
                for (jv_local, (&span_v, r_slice)) in spans_v
                    .iter()
                    .zip(r_out.chunks_exact_mut(row_stride))
                    .enumerate()
                {
                    let first_v = span_v - q;
                    let bv = &nv_vals[jv_local * q1..(jv_local + 1) * q1];
                    for (ci, &u_row) in touched_rows.iter().enumerate() {
                        let row_base = u_row * nv + first_v;
                        let dst = &mut r_slice[ci * dim..(ci + 1) * dim];
                        for (k, &nv_k) in bv.iter().enumerate() {
                            let off = (row_base + k) * dim;
                            let cp = &self.ctrlpts[off..off + dim];
                            for (acc, &coord) in dst.iter_mut().zip(cp.iter()) {
                                *acc += nv_k * coord;
                            }
                        }
                    }
                }
            }
            (Some(weights), 3) => {
                for (jv_local, (&span_v, r_slice)) in spans_v
                    .iter()
                    .zip(r_out.chunks_exact_mut(row_stride))
                    .enumerate()
                {
                    let first_v = span_v - q;
                    let bv = &nv_vals[jv_local * q1..(jv_local + 1) * q1];
                    for (ci, &u_row) in touched_rows.iter().enumerate() {
                        let row_base = u_row * nv + first_v;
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
                        let dst = ci * 4;
                        r_slice[dst] = rx;
                        r_slice[dst + 1] = ry;
                        r_slice[dst + 2] = rz;
                        r_slice[dst + 3] = rw;
                    }
                }
            }
            (Some(weights), _) => {
                r_out.fill(0.0);
                for (jv_local, (&span_v, r_slice)) in spans_v
                    .iter()
                    .zip(r_out.chunks_exact_mut(row_stride))
                    .enumerate()
                {
                    let first_v = span_v - q;
                    let bv = &nv_vals[jv_local * q1..(jv_local + 1) * q1];
                    for (ci, &u_row) in touched_rows.iter().enumerate() {
                        let row_base = u_row * nv + first_v;
                        let dst = &mut r_slice[ci * ncomp..(ci + 1) * ncomp];
                        let mut rw = 0.0;
                        for (k, &nv_k) in bv.iter().enumerate() {
                            let cp_idx = row_base + k;
                            let bw = nv_k * weights[cp_idx];
                            rw += bw;
                            let off = cp_idx * dim;
                            let cp = &self.ctrlpts[off..off + dim];
                            for (acc, &coord) in dst[..dim].iter_mut().zip(cp.iter()) {
                                *acc += bw * coord;
                            }
                        }
                        dst[dim] = rw;
                    }
                }
            }
        }
    }

    #[inline]
    fn contract_u_from_r(
        &self,
        bu: &[f64],
        r_span: &[f64],
        u: f64,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let dim = self.dim;
        match (&self.weights, dim) {
            (None, 3) => {
                let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
                for (l, &nu_l) in bu.iter().enumerate() {
                    let off = l * 3;
                    sx += nu_l * r_span[off];
                    sy += nu_l * r_span[off + 1];
                    sz += nu_l * r_span[off + 2];
                }
                out[0] = sx;
                out[1] = sy;
                out[2] = sz;
                Ok(())
            }
            (None, _) => {
                out.fill(0.0);
                for (l, &nu_l) in bu.iter().enumerate() {
                    let src = &r_span[l * dim..(l + 1) * dim];
                    for (acc, &val) in out.iter_mut().zip(src.iter()) {
                        *acc += nu_l * val;
                    }
                }
                Ok(())
            }
            (Some(_), 3) => {
                let (mut sx, mut sy, mut sz, mut sw) = (0.0, 0.0, 0.0, 0.0);
                for (l, &nu_l) in bu.iter().enumerate() {
                    let off = l * 4;
                    sx += nu_l * r_span[off];
                    sy += nu_l * r_span[off + 1];
                    sz += nu_l * r_span[off + 2];
                    sw += nu_l * r_span[off + 3];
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
            (Some(_), _) => {
                let ncomp = dim + 1;
                out.fill(0.0);
                let mut sw = 0.0;
                for (l, &nu_l) in bu.iter().enumerate() {
                    let src = &r_span[l * ncomp..(l + 1) * ncomp];
                    for (acc, &val) in out.iter_mut().zip(src[..dim].iter()) {
                        *acc += nu_l * val;
                    }
                    sw += nu_l * src[dim];
                }
                if !sw.is_finite() || sw == 0.0 {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                }
                let inv_w = 1.0 / sw;
                for acc in out.iter_mut() {
                    *acc *= inv_w;
                }
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn eval_with_cached_recip(
        &self,
        u: f64,
        v: f64,
        out: &mut [f64],
        bu: &mut [f64],
        lu: &mut [f64],
        ru: &mut [f64],
        rec_u: &mut [f64],
        cached_span_u: &mut usize,
        bv: &mut [f64],
        lv: &mut [f64],
        rv: &mut [f64],
        rec_v: &mut [f64],
        cached_span_v: &mut usize,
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

        basis_funs_cached(
            span_u,
            u,
            p,
            &self.knots_u,
            bu,
            lu,
            ru,
            rec_u,
            cached_span_u,
        );
        basis_funs_cached(
            span_v,
            v,
            q,
            &self.knots_v,
            bv,
            lv,
            rv,
            rec_v,
            cached_span_v,
        );

        self.contract_point(span_u, &bu[..=p], span_v, &bv[..=q], u, out)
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
                let mut r_row = [0.0_f64; 8];
                let mut r_vec;
                let r_buf: &mut [f64] = if dim <= 8 {
                    &mut r_row[..dim]
                } else {
                    r_vec = vec![0.0_f64; dim];
                    &mut r_vec
                };
                for (l, &nu_l) in bu.iter().enumerate() {
                    let row_base = (first_u + l) * nv + first_v;
                    r_buf.fill(0.0);
                    for (k, &nv_k) in bv.iter().enumerate() {
                        let off = (row_base + k) * dim;
                        let cp = &self.ctrlpts[off..off + dim];
                        for (acc, &coord) in r_buf.iter_mut().zip(cp.iter()) {
                            *acc += nv_k * coord;
                        }
                    }
                    for (acc, &val) in out.iter_mut().zip(r_buf.iter()) {
                        *acc += nu_l * val;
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
                let mut r_row = [0.0_f64; 8];
                let mut r_vec;
                let r_buf: &mut [f64] = if dim <= 8 {
                    &mut r_row[..dim]
                } else {
                    r_vec = vec![0.0_f64; dim];
                    &mut r_vec
                };
                for (l, &nu_l) in bu.iter().enumerate() {
                    let row_base = (first_u + l) * nv + first_v;
                    r_buf.fill(0.0);
                    let mut rw = 0.0;
                    for (k, &nv_k) in bv.iter().enumerate() {
                        let cp_idx = row_base + k;
                        let bw = nv_k * weights[cp_idx];
                        rw += bw;
                        let off = cp_idx * dim;
                        let cp = &self.ctrlpts[off..off + dim];
                        for (acc, &coord) in r_buf.iter_mut().zip(cp.iter()) {
                            *acc += bw * coord;
                        }
                    }
                    for (acc, &val) in out.iter_mut().zip(r_buf.iter()) {
                        *acc += nu_l * val;
                    }
                    w_sum += nu_l * rw;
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

    let mut cached_span = usize::MAX;
    if degree <= 3 {
        let mut left = [0.0_f64; 4];
        let mut right = [0.0_f64; 4];
        let mut recip = [0.0_f64; 6];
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
            basis_funs_cached(
                span,
                t,
                degree,
                knots,
                slot,
                &mut left,
                &mut right,
                &mut recip,
                &mut cached_span,
            );
        }
    } else if degree <= STACK_DEGREE_LIMIT {
        let mut left = [0.0_f64; STACK_DEGREE_LIMIT + 1];
        let mut right = [0.0_f64; STACK_DEGREE_LIMIT + 1];
        let mut recip = [0.0_f64; STACK_DEGREE_LIMIT * (STACK_DEGREE_LIMIT + 1) / 2];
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
            basis_funs_cached(
                span,
                t,
                degree,
                knots,
                slot,
                &mut left,
                &mut right,
                &mut recip,
                &mut cached_span,
            );
        }
    } else {
        let mut left = vec![0.0_f64; p1];
        let mut right = vec![0.0_f64; p1];
        let mut recip = vec![0.0_f64; span_recip_len(degree)];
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
            basis_funs_cached(
                span,
                t,
                degree,
                knots,
                slot,
                &mut left,
                &mut right,
                &mut recip,
                &mut cached_span,
            );
        }
    }

    Ok((spans, vals))
}
