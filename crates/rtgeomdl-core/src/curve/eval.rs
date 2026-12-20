use super::{NurbsCurve, PreparedCurve, STACK_DEGREE_LIMIT};
use crate::basis::{
    basis_funs_cached, basis_funs_into, basis_funs_unchecked, basis_matrix_csr,
    ders_basis_funs_with_scratch, find_span_from_hint, span_recip_len, CsrMatrix, DersBasisScratch,
    MAX_DERIV_ORDER,
};
use crate::error::NurbsError;
use crate::homog::{pow2_max_scale, rat_deriv_quotient_1d_unchecked};
use crate::parallel::try_for_each_chunk_1;

impl NurbsCurve {
    pub fn eval(&self, u: f64) -> Result<Vec<f64>, NurbsError> {
        let mut out = vec![0.0; self.dim];
        self.eval_into(u, &mut out)?;
        Ok(out)
    }

    pub fn eval_into(&self, u: f64, out: &mut [f64]) -> Result<(), NurbsError> {
        if out.len() != self.dim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: self.dim,
                actual: out.len(),
            });
        }

        if self.degree <= STACK_DEGREE_LIMIT {
            let mut basis = [0.0; STACK_DEGREE_LIMIT + 1];
            let mut left = [0.0; STACK_DEGREE_LIMIT + 1];
            let mut right = [0.0; STACK_DEGREE_LIMIT + 1];
            let mut hint = self.degree;
            self.eval_with_scratch(u, out, &mut basis, &mut left, &mut right, &mut hint)
        } else {
            let len = self.degree + 1;
            let mut basis = vec![0.0; len];
            let mut left = vec![0.0; len];
            let mut right = vec![0.0; len];
            let mut hint = self.degree;
            self.eval_with_scratch(u, out, &mut basis, &mut left, &mut right, &mut hint)
        }
    }

    pub fn eval_batch(&self, params: &[f64]) -> Result<Vec<f64>, NurbsError> {
        let mut out = vec![0.0; params.len() * self.dim];
        self.eval_batch_into(params, &mut out)?;
        Ok(out)
    }

    pub fn basis_matrix_csr(
        &self,
        params: &[f64],
        deriv_order: usize,
        rational: bool,
    ) -> Result<CsrMatrix, NurbsError> {
        let Some(weights) = self.weights.as_deref().filter(|_| rational) else {
            return basis_matrix_csr(&self.knots, self.degree, params, deriv_order);
        };

        let nrows = params.len();
        let ncols = self.num_ctrlpts();
        if nrows == 0 {
            return Ok(CsrMatrix {
                data: Vec::new(),
                indices: Vec::new(),
                indptr: vec![0],
                nrows: 0,
                ncols,
            });
        }

        let (u_min, u_max) = self.domain();
        for &u in params {
            if !u.is_finite() || u < u_min || u > u_max {
                return Err(NurbsError::ParameterOutOfDomain {
                    u,
                    start: u_min,
                    end: u_max,
                });
            }
        }

        let p = self.degree;
        let p1 = p + 1;
        let n = ncols - 1;
        if deriv_order > MAX_DERIV_ORDER {
            return Err(NurbsError::InvalidRange {
                reason: "rational basis derivative order exceeds maximum supported order (1024)",
            });
        }
        let table_len = (deriv_order + 1)
            .checked_mul(p1)
            .ok_or(NurbsError::InvalidRange {
                reason: "rational basis derivative workspace overflows usize",
            })?;
        let nnz = nrows.checked_mul(p1).ok_or(NurbsError::InvalidRange {
            reason: "sparse basis matrix size overflows usize",
        })?;
        let mut data = Vec::with_capacity(nnz);
        let mut indices = Vec::with_capacity(nnz);
        let mut indptr = Vec::with_capacity(nrows + 1);
        indptr.push(0);

        let mut hint = p;
        if deriv_order == 0 {
            let mut basis = vec![0.0_f64; p1];
            let mut left = vec![0.0_f64; p1];
            let mut right = vec![0.0_f64; p1];
            for &u in params {
                let span = find_span_from_hint(n, p, u, &self.knots, hint);
                hint = span;
                basis_funs_into(span, u, p, &self.knots, &mut basis, &mut left, &mut right)?;
                let first = span - p;
                let mut w_min = f64::INFINITY;
                let mut w_max = 0.0_f64;
                for (j, &nb) in basis.iter().enumerate() {
                    if nb != 0.0 {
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
                    return Err(NurbsError::ZeroRationalDenominator { u });
                }
                let scale = if w_min >= 1e-30 && w_max <= 1e30 {
                    1.0
                } else {
                    pow2_max_scale(w_max)
                };
                let inv_scale = 1.0 / scale;
                let use_mul = inv_scale.is_finite();
                let mut w_sum = 0.0_f64;
                for (j, &nb) in basis.iter().enumerate() {
                    let wj = if scale == 1.0 {
                        weights[first + j]
                    } else if use_mul {
                        weights[first + j] * inv_scale
                    } else {
                        weights[first + j] / scale
                    };
                    w_sum += nb * wj;
                }
                if w_sum <= 0.0 || !w_sum.is_finite() {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                }
                let inv_w = 1.0 / w_sum;
                let use_inv_w = inv_w.is_finite();
                for (j, &nb) in basis.iter().enumerate() {
                    let wj = if scale == 1.0 {
                        weights[first + j]
                    } else if use_mul {
                        weights[first + j] * inv_scale
                    } else {
                        weights[first + j] / scale
                    };
                    let nw = nb * wj;
                    data.push(if use_inv_w { nw * inv_w } else { nw / w_sum });
                    indices.push(first + j);
                }
                indptr.push(data.len());
            }
        } else {
            let du = deriv_order.min(p);
            let mut scratch = DersBasisScratch::new(p);
            let mut nders = vec![0.0_f64; (du + 1) * p1];
            let mut ad = vec![0.0_f64; table_len];
            let mut wd = vec![0.0_f64; deriv_order + 1];
            let mut rd = vec![0.0_f64; table_len];
            let row_off = deriv_order * p1;

            for &u in params {
                let span = find_span_from_hint(n, p, u, &self.knots, hint);
                hint = span;
                ders_basis_funs_with_scratch(
                    span,
                    u,
                    p,
                    du,
                    &self.knots,
                    &mut nders,
                    &mut scratch,
                );
                let first = span - p;
                let mut w_min = f64::INFINITY;
                let mut w_max = 0.0_f64;
                for &wj in &weights[first..first + p1] {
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
                ad.fill(0.0);
                wd.fill(0.0);
                for k in 0..=du {
                    let mut w_k = 0.0_f64;
                    for j in 0..p1 {
                        let wj = if scale == 1.0 {
                            weights[first + j]
                        } else if use_mul {
                            weights[first + j] * inv_scale
                        } else {
                            weights[first + j] / scale
                        };
                        let wn = nders[k * p1 + j] * wj;
                        ad[k * p1 + j] = wn;
                        w_k += wn;
                    }
                    wd[k] = w_k;
                }
                rat_deriv_quotient_1d_unchecked(&ad, &wd, p1, deriv_order, u, &mut rd)?;
                data.extend_from_slice(&rd[row_off..row_off + p1]);
                for j in 0..p1 {
                    indices.push(first + j);
                }
                indptr.push(data.len());
            }
        }

        Ok(CsrMatrix {
            data,
            indices,
            indptr,
            nrows,
            ncols,
        })
    }

    #[inline]
    pub(super) fn eval_work_per_item(&self) -> usize {
        let p1 = self.degree.saturating_add(1);
        let r = usize::from(self.weights.is_some());
        p1.saturating_mul(self.dim.saturating_add(r))
            .saturating_add(4)
    }

    pub fn eval_batch_with_prepared_into(
        &self,
        prep: &PreparedCurve,
        params: &[f64],
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        prep.validate_curve(self)?;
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
        try_for_each_chunk_1(
            params,
            out,
            self.dim,
            self.eval_work_per_item(),
            |u_chunk, out_chunk| prep.eval_chunk(u_chunk, out_chunk),
        )
    }

    pub fn eval_batch_into(&self, params: &[f64], out: &mut [f64]) -> Result<(), NurbsError> {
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

        let prepared = if params.len() >= 2 * self.num_nonzero_spans() {
            PreparedCurve::try_build(self, 0)
        } else {
            None
        };

        if let Some(ref prep) = prepared {
            return try_for_each_chunk_1(
                params,
                out,
                self.dim,
                self.eval_work_per_item(),
                |u_chunk, out_chunk| prep.eval_chunk(u_chunk, out_chunk),
            );
        }

        try_for_each_chunk_1(
            params,
            out,
            self.dim,
            self.eval_work_per_item(),
            |u_chunk, out_chunk| self.eval_chunk(u_chunk, out_chunk),
        )
    }

    pub(crate) fn eval_chunk(&self, params: &[f64], out: &mut [f64]) -> Result<(), NurbsError> {
        let mut hint = self.degree;
        let mut cached_span = usize::MAX;
        if self.degree <= 3 {
            let mut basis = [0.0; 4];
            let mut left = [0.0; 4];
            let mut right = [0.0; 4];
            let mut recip = [0.0; 6];
            for (&u, pt_out) in params.iter().zip(out.chunks_exact_mut(self.dim)) {
                self.eval_with_cached_recip(
                    u,
                    pt_out,
                    &mut basis,
                    &mut left,
                    &mut right,
                    &mut recip,
                    &mut cached_span,
                    &mut hint,
                )?;
            }
        } else if self.degree <= STACK_DEGREE_LIMIT {
            let mut basis = [0.0; STACK_DEGREE_LIMIT + 1];
            let mut left = [0.0; STACK_DEGREE_LIMIT + 1];
            let mut right = [0.0; STACK_DEGREE_LIMIT + 1];
            let mut recip = [0.0; STACK_DEGREE_LIMIT * (STACK_DEGREE_LIMIT + 1) / 2];
            for (&u, pt_out) in params.iter().zip(out.chunks_exact_mut(self.dim)) {
                self.eval_with_cached_recip(
                    u,
                    pt_out,
                    &mut basis,
                    &mut left,
                    &mut right,
                    &mut recip,
                    &mut cached_span,
                    &mut hint,
                )?;
            }
        } else {
            let len = self.degree + 1;
            let mut basis = vec![0.0; len];
            let mut left = vec![0.0; len];
            let mut right = vec![0.0; len];
            let mut recip = vec![0.0; span_recip_len(self.degree)];
            for (&u, pt_out) in params.iter().zip(out.chunks_exact_mut(self.dim)) {
                self.eval_with_cached_recip(
                    u,
                    pt_out,
                    &mut basis,
                    &mut left,
                    &mut right,
                    &mut recip,
                    &mut cached_span,
                    &mut hint,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn eval_with_cached_recip(
        &self,
        u: f64,
        out: &mut [f64],
        basis: &mut [f64],
        left: &mut [f64],
        right: &mut [f64],
        recip: &mut [f64],
        cached_span: &mut usize,
        hint: &mut usize,
    ) -> Result<(), NurbsError> {
        let num_ctrlpts = self.num_ctrlpts();
        let n = num_ctrlpts - 1;
        let p = self.degree;
        let u_min = self.knots[p];
        let u_max = self.knots[num_ctrlpts];

        if !(u >= u_min && u <= u_max) {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
        if u == u_min && self.knots[0] == u_min {
            out.copy_from_slice(&self.ctrlpts[..self.dim]);
            return Ok(());
        }
        if u == u_max && self.knots[self.knots.len() - 1] == u_max {
            out.copy_from_slice(&self.ctrlpts[n * self.dim..]);
            return Ok(());
        }

        let span = find_span_from_hint(n, p, u, &self.knots, *hint);
        *hint = span;
        basis_funs_cached(
            span,
            u,
            p,
            &self.knots,
            basis,
            left,
            right,
            recip,
            cached_span,
        );
        self.contract_eval(span, u, &basis[..=p], out)
    }

    #[inline]
    fn eval_with_scratch(
        &self,
        u: f64,
        out: &mut [f64],
        basis: &mut [f64],
        left: &mut [f64],
        right: &mut [f64],
        hint: &mut usize,
    ) -> Result<(), NurbsError> {
        let num_ctrlpts = self.num_ctrlpts();
        let n = num_ctrlpts - 1;
        let p = self.degree;
        let u_min = self.knots[p];
        let u_max = self.knots[num_ctrlpts];

        if !(u >= u_min && u <= u_max) {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
        if u == u_min && self.knots[0] == u_min {
            out.copy_from_slice(&self.ctrlpts[..self.dim]);
            return Ok(());
        }
        if u == u_max && self.knots[self.knots.len() - 1] == u_max {
            out.copy_from_slice(&self.ctrlpts[n * self.dim..]);
            return Ok(());
        }

        let span = find_span_from_hint(n, p, u, &self.knots, *hint);
        *hint = span;
        basis_funs_unchecked(span, u, p, &self.knots, basis, left, right);
        self.contract_eval(span, u, &basis[..=p], out)
    }

    #[inline]
    fn contract_eval(
        &self,
        span: usize,
        u: f64,
        basis_slice: &[f64],
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let first_cp = span - self.degree;
        let dim = self.dim;

        match (&self.weights, dim) {
            (None, 3) => {
                let (mut x, mut y, mut z) = (0.0, 0.0, 0.0);
                for (j, &n_j) in basis_slice.iter().enumerate() {
                    let off = (first_cp + j) * 3;
                    x += n_j * self.ctrlpts[off];
                    y += n_j * self.ctrlpts[off + 1];
                    z += n_j * self.ctrlpts[off + 2];
                }
                out[0] = x;
                out[1] = y;
                out[2] = z;
            }
            (None, 2) => {
                let (mut x, mut y) = (0.0, 0.0);
                for (j, &n_j) in basis_slice.iter().enumerate() {
                    let off = (first_cp + j) * 2;
                    x += n_j * self.ctrlpts[off];
                    y += n_j * self.ctrlpts[off + 1];
                }
                out[0] = x;
                out[1] = y;
            }
            (None, _) => {
                out.fill(0.0);
                for (j, &n_j) in basis_slice.iter().enumerate() {
                    let cp_offset = (first_cp + j) * dim;
                    let cp = &self.ctrlpts[cp_offset..cp_offset + dim];
                    for (acc, &coord) in out.iter_mut().zip(cp.iter()) {
                        *acc += n_j * coord;
                    }
                }
            }
            (Some(weights), 3) => {
                let mut w_min = f64::INFINITY;
                let mut w_max = 0.0_f64;
                for (j, &n_j) in basis_slice.iter().enumerate() {
                    if n_j != 0.0 {
                        let wj = weights[first_cp + j];
                        if wj < w_min {
                            w_min = wj;
                        }
                        if wj > w_max {
                            w_max = wj;
                        }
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
                let (mut x, mut y, mut z, mut w_sum) = (0.0, 0.0, 0.0, 0.0);
                for (j, &n_j) in basis_slice.iter().enumerate() {
                    let cp_idx = first_cp + j;
                    let wj = if scale == 1.0 {
                        weights[cp_idx]
                    } else if use_mul {
                        weights[cp_idx] * inv_scale
                    } else {
                        weights[cp_idx] / scale
                    };
                    let nw = n_j * wj;
                    w_sum += nw;
                    let off = cp_idx * 3;
                    x += nw * self.ctrlpts[off];
                    y += nw * self.ctrlpts[off + 1];
                    z += nw * self.ctrlpts[off + 2];
                }
                if !w_sum.is_finite() || w_sum == 0.0 {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                }
                let inv_w = 1.0 / w_sum;
                if inv_w.is_finite() {
                    out[0] = x * inv_w;
                    out[1] = y * inv_w;
                    out[2] = z * inv_w;
                } else {
                    out[0] = x / w_sum;
                    out[1] = y / w_sum;
                    out[2] = z / w_sum;
                }
            }
            (Some(weights), 2) => {
                let mut w_min = f64::INFINITY;
                let mut w_max = 0.0_f64;
                for (j, &n_j) in basis_slice.iter().enumerate() {
                    if n_j != 0.0 {
                        let wj = weights[first_cp + j];
                        if wj < w_min {
                            w_min = wj;
                        }
                        if wj > w_max {
                            w_max = wj;
                        }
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
                let (mut x, mut y, mut w_sum) = (0.0, 0.0, 0.0);
                for (j, &n_j) in basis_slice.iter().enumerate() {
                    let cp_idx = first_cp + j;
                    let wj = if scale == 1.0 {
                        weights[cp_idx]
                    } else if use_mul {
                        weights[cp_idx] * inv_scale
                    } else {
                        weights[cp_idx] / scale
                    };
                    let nw = n_j * wj;
                    w_sum += nw;
                    let off = cp_idx * 2;
                    x += nw * self.ctrlpts[off];
                    y += nw * self.ctrlpts[off + 1];
                }
                if !w_sum.is_finite() || w_sum == 0.0 {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                }
                let inv_w = 1.0 / w_sum;
                if inv_w.is_finite() {
                    out[0] = x * inv_w;
                    out[1] = y * inv_w;
                } else {
                    out[0] = x / w_sum;
                    out[1] = y / w_sum;
                }
            }
            (Some(weights), _) => {
                let mut w_min = f64::INFINITY;
                let mut w_max = 0.0_f64;
                for (j, &n_j) in basis_slice.iter().enumerate() {
                    if n_j != 0.0 {
                        let wj = weights[first_cp + j];
                        if wj < w_min {
                            w_min = wj;
                        }
                        if wj > w_max {
                            w_max = wj;
                        }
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
                out.fill(0.0);
                let mut w_sum = 0.0;
                for (j, &n_j) in basis_slice.iter().enumerate() {
                    let cp_idx = first_cp + j;
                    let wj = if scale == 1.0 {
                        weights[cp_idx]
                    } else if use_mul {
                        weights[cp_idx] * inv_scale
                    } else {
                        weights[cp_idx] / scale
                    };
                    let nw = n_j * wj;
                    w_sum += nw;
                    let cp_offset = cp_idx * dim;
                    let cp = &self.ctrlpts[cp_offset..cp_offset + dim];
                    for (acc, &coord) in out.iter_mut().zip(cp.iter()) {
                        *acc += nw * coord;
                    }
                }
                if !w_sum.is_finite() || w_sum == 0.0 {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                }
                let inv_w = 1.0 / w_sum;
                if inv_w.is_finite() {
                    for acc in out.iter_mut() {
                        *acc *= inv_w;
                    }
                } else {
                    for acc in out.iter_mut() {
                        *acc /= w_sum;
                    }
                }
            }
        }

        Ok(())
    }
}
