#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::{NurbsSurface, STACK_DEGREE_LIMIT};
use crate::basis::{
    basis_funs_cached, basis_funs_deg3_with_recip, basis_funs_into, basis_funs_unchecked,
    basis_funs_with_recip, basis_matrix_csr, ders_basis_funs_rescaled_with_scratch, div_pow_k,
    fill_span_reciprocals, find_span_from_hint, span_recip_len, CsrMatrix, DersBasisScratch,
    MAX_SURFACE_DERIV_ORDER,
};
use crate::error::NurbsError;
use crate::homog::{
    cp_needs_weight_norm, cp_scale_bounds, pow2_ceil_scale, pow2_max_scale,
    rat_deriv_quotient_2d_unchecked,
};
use crate::knot::validate_knot_vector;
#[cfg(feature = "parallel")]
use crate::parallel::plan_parallel_chunk;
use crate::parallel::{try_for_each_chunk_2, try_for_each_indexed_chunk_mut};
use crate::simd::{contract_grid_tile_cubic_bs_d3, contract_grid_tile_cubic_rat_d3};

const GRID_V_TILE: usize = 64;

#[inline]
fn active_patch_weight_scale(
    bu: &[f64],
    bv: &[f64],
    weights: &[f64],
    first_u: usize,
    first_v: usize,
    nv: usize,
) -> Option<f64> {
    let mut w_min = f64::INFINITY;
    let mut w_max = 0.0_f64;
    for (l, &nu_l) in bu.iter().enumerate() {
        if nu_l == 0.0 {
            continue;
        }
        let row_base = (first_u + l) * nv + first_v;
        for (k, &nv_k) in bv.iter().enumerate() {
            if nv_k == 0.0 {
                continue;
            }
            let a = weights[row_base + k].abs();
            if a < w_min {
                w_min = a;
            }
            if a > w_max {
                w_max = a;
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
fn div_pow_kl(mut val: f64, hu: f64, k: usize, hv: f64, l: usize) -> f64 {
    if val == 0.0 || (hu == 1.0 && hv == 1.0) {
        return val;
    }
    let mut ru = if hu == 1.0 { 0 } else { k };
    let mut rv = if hv == 1.0 { 0 } else { l };
    while ru > 0 && rv > 0 {
        let pick_u = if val.abs() >= 1.0 { hu >= hv } else { hu <= hv };
        if pick_u {
            val /= hu;
            ru -= 1;
        } else {
            val /= hv;
            rv -= 1;
        }
    }
    div_pow_k(div_pow_k(val, hu, ru), hv, rv)
}

#[inline]
fn active_patch_weight_scale_opt(
    bu: &[f64],
    bv: &[f64],
    weights: &[f64],
    first_u: usize,
    first_v: usize,
    nv: usize,
    force_w_norm: bool,
) -> Option<(f64, bool)> {
    let mut w_min = f64::INFINITY;
    let mut w_max = 0.0_f64;
    for (l, &nu_l) in bu.iter().enumerate() {
        if nu_l == 0.0 {
            continue;
        }
        let row_base = (first_u + l) * nv + first_v;
        for (k, &nv_k) in bv.iter().enumerate() {
            if nv_k == 0.0 {
                continue;
            }
            let a = weights[row_base + k].abs();
            if a < w_min {
                w_min = a;
            }
            if a > w_max {
                w_max = a;
            }
        }
    }
    if !w_max.is_finite() || w_max <= 0.0 {
        return None;
    }
    if !force_w_norm && w_min >= 1e-30 && w_max <= 1e30 {
        Some((1.0, false))
    } else {
        let (s, extra_half, _) = pow2_ceil_scale(w_max);
        Some((s, extra_half))
    }
}

#[inline]
fn scale_w_ceil(w: f64, divisor: f64, extra_half: bool) -> f64 {
    let v = if divisor == 1.0 { w } else { w / divisor };
    if extra_half {
        v * 0.5
    } else {
        v
    }
}

#[inline]
fn scale_w(w: f64, divisor: f64) -> f64 {
    if divisor == 1.0 {
        w
    } else {
        w / divisor
    }
}

#[inline]
fn global_weight_scale_if_safe(
    weights: &[f64],
    max_abs_cp: f64,
    min_nz_cp: f64,
) -> Option<f64> {
    let mut w_max = 0.0_f64;
    let mut w_min = f64::INFINITY;
    for &w in weights {
        let a = w.abs();
        if a > w_max {
            w_max = a;
        }
        if a > 0.0 && a < w_min {
            w_min = a;
        }
    }
    if !w_max.is_finite() || w_max <= 0.0 {
        return None;
    }
    let force = cp_needs_weight_norm(max_abs_cp, min_nz_cp);
    let ws = if !force && w_min >= 1e-30 && w_max <= 1e30 {
        1.0
    } else {
        let (s, extra_half, _) = pow2_ceil_scale(w_max);
        if extra_half {
            return None;
        }
        s
    };
    let w_min_s = w_min / ws;
    let w_max_s = w_max / ws;
    if w_min_s < 1e-250 || w_max_s > 1e250 {
        return None;
    }
    if max_abs_cp > 0.0 {
        let prod = w_max_s * max_abs_cp;
        if !prod.is_finite() || prod > 1e250 {
            return None;
        }
    }
    if min_nz_cp.is_finite() && w_min_s * min_nz_cp < 1e-280 {
        return None;
    }
    Some(ws)
}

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
            .div_ceil(2)
            .saturating_add(4)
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

    pub fn basis_matrices_csr(
        &self,
        us: &[f64],
        vs: &[f64],
        deriv_u: usize,
        deriv_v: usize,
    ) -> Result<(CsrMatrix, CsrMatrix), NurbsError> {
        let bu = basis_matrix_csr(&self.knots_u, self.degree_u, us, deriv_u)?;
        let bv = basis_matrix_csr(&self.knots_v, self.degree_v, vs, deriv_v).map_err(NurbsError::on_v_axis)?;
        Ok((bu, bv))
    }

    pub fn basis_matrix_csr(
        &self,
        us: &[f64],
        vs: &[f64],
        deriv_u: usize,
        deriv_v: usize,
        rational: bool,
    ) -> Result<CsrMatrix, NurbsError> {
        if us.len() != vs.len() {
            return Err(NurbsError::InvalidParameters {
                reason: "u and v parameter slices must have equal length",
            });
        }
        let nrows = us.len();
        let ncols = self.num_ctrlpts_u * self.num_ctrlpts_v;
        if nrows == 0 {
            return Ok(CsrMatrix {
                data: Vec::new(),
                indices: Vec::new(),
                indptr: vec![0],
                nrows: 0,
                ncols,
            });
        }

        let (u_min, u_max) = self.domain_u();
        let (v_min, v_max) = self.domain_v();
        for (&u, &v) in us.iter().zip(vs.iter()) {
            if !u.is_finite() || u < u_min || u > u_max {
                return Err(NurbsError::ParameterOutOfDomain {
                    u,
                    start: u_min,
                    end: u_max,
                });
            }
            if !v.is_finite() || v < v_min || v > v_max {
                return Err(NurbsError::ParameterVOutOfDomain {
                    v,
                    start: v_min,
                    end: v_max,
                });
            }
        }

        let p = self.degree_u;
        let q = self.degree_v;
        let p1 = p + 1;
        let q1 = q + 1;
        let local_nnz = p1 * q1;
        let nu = self.num_ctrlpts_u;
        let nv = self.num_ctrlpts_v;
        let n_u = nu - 1;
        let n_v = nv - 1;
        let weights = self.weights.as_deref().filter(|_| rational);

        if weights.is_none() && (deriv_u > p || deriv_v > q) {
            return Ok(CsrMatrix {
                data: Vec::new(),
                indices: Vec::new(),
                indptr: vec![0; nrows + 1],
                nrows,
                ncols,
            });
        }
        if weights.is_some()
            && (deriv_u > MAX_SURFACE_DERIV_ORDER || deriv_v > MAX_SURFACE_DERIV_ORDER)
        {
            return Err(NurbsError::InvalidRange {
                reason: "surface rational basis derivative order exceeds maximum supported order (256)",
            });
        }

        let nnz = nrows.checked_mul(local_nnz).ok_or(NurbsError::InvalidRange {
            reason: "surface sparse basis matrix size overflows usize",
        })?;
        let mut data = Vec::with_capacity(nnz);
        let mut indices = Vec::with_capacity(nnz);
        let mut indptr = Vec::with_capacity(nrows + 1);
        indptr.push(0);

        let mut hu = p;
        let mut hv = q;
        if deriv_u == 0 && deriv_v == 0 {
            let mut bu = vec![0.0_f64; p1];
            let mut bv = vec![0.0_f64; q1];
            let mut lu = vec![0.0_f64; p1];
            let mut ru = vec![0.0_f64; p1];
            let mut lv = vec![0.0_f64; q1];
            let mut rv = vec![0.0_f64; q1];
            for (&u, &v) in us.iter().zip(vs.iter()) {
                let su = find_span_from_hint(n_u, p, u, &self.knots_u, hu);
                let sv = find_span_from_hint(n_v, q, v, &self.knots_v, hv);
                hu = su;
                hv = sv;
                basis_funs_into(su, u, p, &self.knots_u, &mut bu, &mut lu, &mut ru)?;
                basis_funs_into(sv, v, q, &self.knots_v, &mut bv, &mut lv, &mut rv)?;
                let first_u = su - p;
                let first_v = sv - q;
                if let Some(w) = weights {
                    let Some(ws) = active_patch_weight_scale(&bu, &bv, w, first_u, first_v, nv)
                    else {
                        return Err(NurbsError::ZeroRationalDenominator { u });
                    };
                    let mut w_sum = 0.0_f64;
                    for (a, &na) in bu.iter().enumerate() {
                        if na == 0.0 {
                            continue;
                        }
                        let row_base = (first_u + a) * nv + first_v;
                        for (b, &nb) in bv.iter().enumerate() {
                            if nb == 0.0 {
                                continue;
                            }
                            w_sum += na * nb * scale_w(w[row_base + b], ws);
                        }
                    }
                    if w_sum <= 0.0 || !w_sum.is_finite() {
                        return Err(NurbsError::ZeroRationalDenominator { u });
                    }
                    let inv_w = 1.0 / w_sum;
                    for (a, &na) in bu.iter().enumerate() {
                        let row_base = (first_u + a) * nv + first_v;
                        for (b, &nb) in bv.iter().enumerate() {
                            let col = row_base + b;
                            let val = if na == 0.0 || nb == 0.0 {
                                0.0
                            } else {
                                let num = na * nb * scale_w(w[col], ws);
                                if inv_w.is_finite() {
                                    num * inv_w
                                } else {
                                    num / w_sum
                                }
                            };
                            data.push(val);
                            indices.push(col);
                        }
                    }
                } else {
                    for (a, &na) in bu.iter().enumerate() {
                        let row_base = (first_u + a) * nv + first_v;
                        for (b, &nb) in bv.iter().enumerate() {
                            data.push(na * nb);
                            indices.push(row_base + b);
                        }
                    }
                }
                indptr.push(data.len());
            }
        } else if let Some(w) = weights {
            let du = deriv_u.min(p);
            let dv = deriv_v.min(q);
            let mut su_scratch = DersBasisScratch::new(p);
            let mut sv_scratch = DersBasisScratch::new(q);
            let mut nu_ders = vec![0.0_f64; (du + 1) * p1];
            let mut nv_ders = vec![0.0_f64; (dv + 1) * q1];
            let nu_grid = deriv_u + 1;
            let nv_grid = deriv_v + 1;
            let grid_cells = nu_grid.checked_mul(nv_grid).ok_or(NurbsError::InvalidRange {
                reason: "surface rational basis derivative grid overflows usize",
            })?;
            let table_len = grid_cells
                .checked_mul(local_nnz)
                .ok_or(NurbsError::InvalidRange {
                    reason: "surface rational basis derivative workspace overflows usize",
                })?;
            let mut ad = vec![0.0_f64; table_len];
            let mut wd = vec![0.0_f64; grid_cells];
            let mut rd = vec![0.0_f64; table_len];
            let target_off = (deriv_u * nv_grid + deriv_v) * local_nnz;

            for (&u, &v) in us.iter().zip(vs.iter()) {
                let su = find_span_from_hint(n_u, p, u, &self.knots_u, hu);
                let sv = find_span_from_hint(n_v, q, v, &self.knots_v, hv);
                hu = su;
                hv = sv;
                let scale_hu = ders_basis_funs_rescaled_with_scratch(
                    su,
                    u,
                    p,
                    du,
                    &self.knots_u,
                    &mut nu_ders,
                    &mut su_scratch,
                );
                let scale_hv = ders_basis_funs_rescaled_with_scratch(
                    sv,
                    v,
                    q,
                    dv,
                    &self.knots_v,
                    &mut nv_ders,
                    &mut sv_scratch,
                );
                let first_u = su - p;
                let first_v = sv - q;
                let Some(ws) = active_patch_weight_scale(
                    &nu_ders[..p1],
                    &nv_ders[..q1],
                    w,
                    first_u,
                    first_v,
                    nv,
                ) else {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                };
                ad.fill(0.0);
                wd.fill(0.0);
                for k in 0..=du {
                    for l in 0..=dv {
                        let cell_base = (k * nv_grid + l) * local_nnz;
                        let mut w_kl = 0.0_f64;
                        for a in 0..p1 {
                            let na = nu_ders[k * p1 + a];
                            if na == 0.0 {
                                continue;
                            }
                            let row_base = (first_u + a) * nv + first_v;
                            for b in 0..q1 {
                                let nb = nv_ders[l * q1 + b];
                                if nb == 0.0 {
                                    continue;
                                }
                                let col = row_base + b;
                                let wj = scale_w(w[col], ws);
                                if !wj.is_finite() {
                                    return Err(NurbsError::NonFiniteValue {
                                        context: "basis_matrix_csr",
                                        index: col,
                                        value: wj,
                                    });
                                }
                                let wn = na * nb * wj;
                                ad[cell_base + a * q1 + b] = wn;
                                w_kl += wn;
                            }
                        }
                        wd[k * nv_grid + l] = w_kl;
                    }
                }
                rat_deriv_quotient_2d_unchecked(&ad, &wd, local_nnz, deriv_u, deriv_v, u, &mut rd)?;
                if scale_hu == 1.0 && scale_hv == 1.0 {
                    data.extend_from_slice(&rd[target_off..target_off + local_nnz]);
                } else {
                    for j in 0..local_nnz {
                        let unscaled =
                            div_pow_kl(rd[target_off + j], scale_hu, deriv_u, scale_hv, deriv_v);
                        if !unscaled.is_finite() {
                            return Err(NurbsError::NonFiniteValue {
                                context: "basis_matrix_csr",
                                index: j,
                                value: unscaled,
                            });
                        }
                        data.push(unscaled);
                    }
                }
                for a in 0..p1 {
                    let row_base = (first_u + a) * nv + first_v;
                    for b in 0..q1 {
                        indices.push(row_base + b);
                    }
                }
                indptr.push(data.len());
            }
        } else {
            let mut su_scratch = DersBasisScratch::new(p);
            let mut sv_scratch = DersBasisScratch::new(q);
            let mut nu_ders = vec![0.0_f64; (deriv_u + 1) * p1];
            let mut nv_ders = vec![0.0_f64; (deriv_v + 1) * q1];
            let u_off = deriv_u * p1;
            let v_off = deriv_v * q1;
            for (&u, &v) in us.iter().zip(vs.iter()) {
                let su = find_span_from_hint(n_u, p, u, &self.knots_u, hu);
                let sv = find_span_from_hint(n_v, q, v, &self.knots_v, hv);
                hu = su;
                hv = sv;
                let scale_hu = ders_basis_funs_rescaled_with_scratch(
                    su,
                    u,
                    p,
                    deriv_u,
                    &self.knots_u,
                    &mut nu_ders,
                    &mut su_scratch,
                );
                let scale_hv = ders_basis_funs_rescaled_with_scratch(
                    sv,
                    v,
                    q,
                    deriv_v,
                    &self.knots_v,
                    &mut nv_ders,
                    &mut sv_scratch,
                );
                let first_u = su - p;
                let first_v = sv - q;
                let bu = &nu_ders[u_off..u_off + p1];
                let bv = &nv_ders[v_off..v_off + q1];
                for (a, &na) in bu.iter().enumerate() {
                    let row_base = (first_u + a) * nv + first_v;
                    for (b, &nb) in bv.iter().enumerate() {
                        let val = if scale_hu == 1.0 && scale_hv == 1.0 {
                            na * nb
                        } else {
                            div_pow_kl(na * nb, scale_hu, deriv_u, scale_hv, deriv_v)
                        };
                        if !val.is_finite() {
                            return Err(NurbsError::NonFiniteValue {
                                context: "basis_matrix_csr",
                                index: row_base + b,
                                value: val,
                            });
                        }
                        data.push(val);
                        indices.push(row_base + b);
                    }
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

        if us.len() >= 256
            && us.len() <= u32::MAX as usize
            && self.degree_u <= 3
            && self.degree_v <= 3
            && self.dim == 3
        {
            let n_su = self.num_ctrlpts_u - self.degree_u;
            let n_sv = self.num_ctrlpts_v - self.degree_v;
            if n_su.saturating_mul(n_sv) <= 4096 {
                return self.eval_batch_span_sorted_d3(us, vs, out);
            }
        }

        // For wide rational fields (including packed shared weights), a
        // single scan can prove that no active patch needs control scaling.
        // Only scan when the sampled supports cover at least as many entries
        // as the full net. An extreme elsewhere must not force local scaling.
        let patch_size = (self.degree_u + 1) * (self.degree_v + 1);
        let controls_safe = self.dim != 3
            && self.weights.is_some()
            && us.len().saturating_mul(patch_size) >= self.num_ctrlpts_u * self.num_ctrlpts_v
            && {
                let (max, min) = cp_scale_bounds(&self.ctrlpts);
                !cp_needs_weight_norm(max, min)
            };

        try_for_each_chunk_2(
            us,
            vs,
            out,
            self.dim,
            self.eval_work_per_item(),
            |u_chunk, v_chunk, out_chunk| {
                self.eval_batch_chunk(u_chunk, v_chunk, out_chunk, controls_safe)
            },
        )
    }

    fn eval_batch_span_sorted_d3(
        &self,
        us: &[f64],
        vs: &[f64],
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let n = us.len();
        let p = self.degree_u;
        let q = self.degree_v;
        let (u_min, u_max) = self.domain_u();
        let (v_min, v_max) = self.domain_v();
        let n_su = self.num_ctrlpts_u - p;
        let n_sv = self.num_ctrlpts_v - q;
        let n_buckets = n_su * n_sv;

        let mut counts = vec![0usize; n_buckets + 1];
        let mut keys = vec![0u16; n];
        let mut hint_u = p;
        let mut hint_v = q;
        for i in 0..n {
            let u = us[i];
            if !(u >= u_min && u <= u_max) {
                return Err(NurbsError::ParameterOutOfDomain {
                    u,
                    start: u_min,
                    end: u_max,
                });
            }
            let v = vs[i];
            if !(v >= v_min && v <= v_max) {
                return Err(NurbsError::ParameterVOutOfDomain {
                    v,
                    start: v_min,
                    end: v_max,
                });
            }
            let su = find_span_from_hint(self.num_ctrlpts_u - 1, p, u, &self.knots_u, hint_u);
            hint_u = su;
            let sv = find_span_from_hint(self.num_ctrlpts_v - 1, q, v, &self.knots_v, hint_v);
            hint_v = sv;
            let b = (su - p) * n_sv + (sv - q);
            keys[i] = b as u16;
            counts[b + 1] += 1;
        }

        let mut offsets = vec![0usize; n_buckets + 1];
        for b in 0..n_buckets {
            offsets[b + 1] = offsets[b] + counts[b + 1];
        }
        let mut write_pos = offsets[..n_buckets].to_vec();
        let mut order = vec![0u32; n];
        for (i, &k) in keys.iter().enumerate() {
            let pos = write_pos[k as usize];
            order[pos] = i as u32;
            write_pos[k as usize] = pos + 1;
        }

        let total_cps = self.num_ctrlpts_u * self.num_ctrlpts_v;
        let mut packed_net = Vec::with_capacity(total_cps);
        match &self.weights {
            Some(w) => {
                for (cp, &wi) in self.ctrlpts.chunks_exact(3).zip(w.iter()) {
                    packed_net.push([cp[0], cp[1], cp[2], wi]);
                }
            }
            None => {
                for cp in self.ctrlpts.chunks_exact(3) {
                    packed_net.push([cp[0], cp[1], cp[2], 1.0]);
                }
            }
        }

        let non_empty: Vec<usize> = (0..n_buckets)
            .filter(|&b| offsets[b + 1] > offsets[b])
            .collect();

        let eval_bucket_into = |b: usize,
                                write_pt: &mut dyn FnMut(usize, [f64; 3])|
         -> Result<(), NurbsError> {
            let su = b / n_sv + p;
            let sv = b % n_sv + q;
            let first_u = su - p;
            let first_v = sv - q;
            let nv = self.num_ctrlpts_v;
            let p1 = p + 1;
            let q1 = q + 1;

            let mut patch = [[0.0_f64; 4]; 16];
            let mut w_min = f64::INFINITY;
            let mut w_max = 0.0_f64;
            let mut cp_max = 0.0_f64;
            let mut cp_min_nz = f64::INFINITY;
            for l in 0..p1 {
                let row = (first_u + l) * nv + first_v;
                for k in 0..q1 {
                    let pt = packed_net[row + k];
                    patch[l * 4 + k] = pt;
                    let a = pt[3].abs();
                    if a < w_min {
                        w_min = a;
                    }
                    if a > w_max {
                        w_max = a;
                    }
                    for &c in &pt[..3] {
                        let ac = c.abs();
                        if ac > cp_max {
                            cp_max = ac;
                        }
                        if ac > 0.0 && ac < cp_min_nz {
                            cp_min_nz = ac;
                        }
                    }
                }
            }
            let rational = self.weights.is_some();
            if rational && (w_min < 1e-30 || w_max > 1e30 || cp_needs_weight_norm(cp_max, cp_min_nz)) {
                let (ws, extra_half, _) = pow2_ceil_scale(w_max);
                if ws != 1.0 || extra_half {
                    for l in 0..p1 {
                        for k in 0..q1 {
                            patch[l * 4 + k][3] = scale_w_ceil(patch[l * 4 + k][3], ws, extra_half);
                        }
                    }
                }
            }

            let mut rec_u = [0.0_f64; 6];
            let mut rec_v = [0.0_f64; 6];
            fill_span_reciprocals(su, p, &self.knots_u, &mut rec_u);
            fill_span_reciprocals(sv, q, &self.knots_v, &mut rec_v);

            let bucket_indices = &order[offsets[b]..offsets[b + 1]];

            if p == 3 && q == 3 {
                if rational {
                    for (local_i, &orig_u32) in bucket_indices.iter().enumerate() {
                        let idx = orig_u32 as usize;
                        let u = us[idx];
                        let v = vs[idx];
                        let bu = basis_funs_deg3_with_recip(su, u, &self.knots_u, &rec_u);
                        let bv = basis_funs_deg3_with_recip(sv, v, &self.knots_v, &rec_v);
                        let (mut sx, mut sy, mut sz, mut sw) = (0.0, 0.0, 0.0, 0.0);
                        for l in 0..4 {
                            let nu_l = bu[l];
                            let p0 = patch[l * 4];
                            let p1p = patch[l * 4 + 1];
                            let p2 = patch[l * 4 + 2];
                            let p3 = patch[l * 4 + 3];
                            let bw0 = bv[0] * p0[3];
                            let bw1 = bv[1] * p1p[3];
                            let bw2 = bv[2] * p2[3];
                            let bw3 = bv[3] * p3[3];
                            let rw = ((0.0 + bw0) + bw1) + bw2 + bw3;
                            let rx =
                                ((0.0 + bw0 * p0[0]) + bw1 * p1p[0]) + bw2 * p2[0] + bw3 * p3[0];
                            let ry =
                                ((0.0 + bw0 * p0[1]) + bw1 * p1p[1]) + bw2 * p2[1] + bw3 * p3[1];
                            let rz =
                                ((0.0 + bw0 * p0[2]) + bw1 * p1p[2]) + bw2 * p2[2] + bw3 * p3[2];
                            sx += nu_l * rx;
                            sy += nu_l * ry;
                            sz += nu_l * rz;
                            sw += nu_l * rw;
                        }
                        if !sw.is_finite() || sw == 0.0 {
                            let mut pt = [0.0_f64; 3];
                            self.contract_point(su, &bu, sv, &bv, u, &mut pt)?;
                            write_pt(local_i, pt);
                        } else {
                            let inv_w = 1.0 / sw;
                            let out_pt = if inv_w.is_finite() {
                                [sx * inv_w, sy * inv_w, sz * inv_w]
                            } else {
                                [sx / sw, sy / sw, sz / sw]
                            };
                            write_pt(local_i, out_pt);
                        }
                    }
                } else {
                    for (local_i, &orig_u32) in bucket_indices.iter().enumerate() {
                        let idx = orig_u32 as usize;
                        let u = us[idx];
                        let v = vs[idx];
                        let bu = basis_funs_deg3_with_recip(su, u, &self.knots_u, &rec_u);
                        let bv = basis_funs_deg3_with_recip(sv, v, &self.knots_v, &rec_v);
                        let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
                        for l in 0..4 {
                            let nu_l = bu[l];
                            let p0 = patch[l * 4];
                            let p1p = patch[l * 4 + 1];
                            let p2 = patch[l * 4 + 2];
                            let p3 = patch[l * 4 + 3];
                            let rx = ((0.0 + bv[0] * p0[0]) + bv[1] * p1p[0])
                                + bv[2] * p2[0]
                                + bv[3] * p3[0];
                            let ry = ((0.0 + bv[0] * p0[1]) + bv[1] * p1p[1])
                                + bv[2] * p2[1]
                                + bv[3] * p3[1];
                            let rz = ((0.0 + bv[0] * p0[2]) + bv[1] * p1p[2])
                                + bv[2] * p2[2]
                                + bv[3] * p3[2];
                            sx += nu_l * rx;
                            sy += nu_l * ry;
                            sz += nu_l * rz;
                        }
                        write_pt(local_i, [sx, sy, sz]);
                    }
                }
                return Ok(());
            }

            let mut bu = [0.0_f64; 4];
            let mut lu = [0.0_f64; 4];
            let mut ru = [0.0_f64; 4];
            let mut bv = [0.0_f64; 4];
            let mut lv = [0.0_f64; 4];
            let mut rv = [0.0_f64; 4];

            for (local_i, &orig_u32) in bucket_indices.iter().enumerate() {
                let idx = orig_u32 as usize;
                let u = us[idx];
                let v = vs[idx];
                basis_funs_with_recip(
                    su,
                    u,
                    p,
                    &self.knots_u,
                    &rec_u,
                    &mut bu,
                    &mut lu,
                    &mut ru,
                );
                basis_funs_with_recip(
                    sv,
                    v,
                    q,
                    &self.knots_v,
                    &rec_v,
                    &mut bv,
                    &mut lv,
                    &mut rv,
                );

                if rational {
                    let (mut sx, mut sy, mut sz, mut sw) = (0.0, 0.0, 0.0, 0.0);
                    for l in 0..p1 {
                        let nu_l = bu[l];
                        let (mut rx, mut ry, mut rz, mut rw) = (0.0, 0.0, 0.0, 0.0);
                        for k in 0..q1 {
                            let pk = patch[l * 4 + k];
                            let bw = bv[k] * pk[3];
                            rw += bw;
                            rx += bw * pk[0];
                            ry += bw * pk[1];
                            rz += bw * pk[2];
                        }
                        sx += nu_l * rx;
                        sy += nu_l * ry;
                        sz += nu_l * rz;
                        sw += nu_l * rw;
                    }
                    if !sw.is_finite() || sw == 0.0 {
                        let mut pt = [0.0_f64; 3];
                        self.contract_point(su, &bu[..p1], sv, &bv[..q1], u, &mut pt)?;
                        write_pt(local_i, pt);
                    } else {
                        let inv_w = 1.0 / sw;
                        let out_pt = if inv_w.is_finite() {
                            [sx * inv_w, sy * inv_w, sz * inv_w]
                        } else {
                            [sx / sw, sy / sw, sz / sw]
                        };
                        write_pt(local_i, out_pt);
                    }
                } else {
                    let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
                    for l in 0..p1 {
                        let nu_l = bu[l];
                        let (mut rx, mut ry, mut rz) = (0.0, 0.0, 0.0);
                        for k in 0..q1 {
                            let pk = patch[l * 4 + k];
                            let nv_k = bv[k];
                            rx += nv_k * pk[0];
                            ry += nv_k * pk[1];
                            rz += nv_k * pk[2];
                        }
                        sx += nu_l * rx;
                        sy += nu_l * ry;
                        sz += nu_l * rz;
                    }
                    write_pt(local_i, [sx, sy, sz]);
                }
            }
            Ok(())
        };

        #[cfg(feature = "parallel")]
        if plan_parallel_chunk(n, self.eval_work_per_item()).is_some() && non_empty.len() >= 2 {
            let chunk_buckets = non_empty.len().div_ceil(16).max(1);
            let group_results: Vec<Vec<(u32, [f64; 3])>> = non_empty
                .par_chunks(chunk_buckets)
                .map(|b_chunk| {
                    let cap: usize = b_chunk
                        .iter()
                        .map(|&b| offsets[b + 1] - offsets[b])
                        .sum();
                    let mut group = Vec::with_capacity(cap);
                    for &b in b_chunk {
                        let idxs = &order[offsets[b]..offsets[b + 1]];
                        eval_bucket_into(b, &mut |local_i, pt| group.push((idxs[local_i], pt)))?;
                    }
                    Ok(group)
                })
                .collect::<Result<Vec<_>, NurbsError>>()?;
            for group in group_results {
                for (orig_u32, pt) in group {
                    let off = (orig_u32 as usize) * 3;
                    out[off] = pt[0];
                    out[off + 1] = pt[1];
                    out[off + 2] = pt[2];
                }
            }
            return Ok(());
        }

        for &b in &non_empty {
            let idxs = &order[offsets[b]..offsets[b + 1]];
            eval_bucket_into(b, &mut |local_i, pt| {
                let off = (idxs[local_i] as usize) * 3;
                out[off] = pt[0];
                out[off + 1] = pt[1];
                out[off + 2] = pt[2];
            })?;
        }
        Ok(())
    }

    fn eval_batch_chunk(
        &self,
        us: &[f64],
        vs: &[f64],
        out: &mut [f64],
        controls_safe: bool,
    ) -> Result<(), NurbsError> {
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
                    controls_safe,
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
                    controls_safe,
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
                    controls_safe,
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
            // Match batch and VJP validation without building unused basis tables.
            validate_grid_axis(us, self.domain_u())?;
            return validate_grid_axis(vs, self.domain_v()).map_err(NurbsError::on_v_axis);
        }

        let (spans_u, nu_vals) =
            precompute_basis_1d(us, self.num_ctrlpts_u, self.degree_u, &self.knots_u)?;
        let (spans_v, nv_vals) =
            precompute_basis_1d(vs, self.num_ctrlpts_v, self.degree_v, &self.knots_v).map_err(NurbsError::on_v_axis)?;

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
        let (max_abs_cp, min_nz_cp) = cp_scale_bounds(&self.ctrlpts);
        let force_w_norm = cp_needs_weight_norm(max_abs_cp, min_nz_cp);
        let grid_w_scale = match self.weights.as_deref() {
            Some(w) => global_weight_scale_if_safe(w, max_abs_cp, min_nz_cp),
            None => Some(1.0),
        };

        if grid_w_scale.is_none() {
            for iu in 0..nu_eval {
                let bu = &nu_vals[iu * p1..(iu + 1) * p1];
                let first_u = spans_u[iu] - p;
                let u_val = us[iu];
                for jv in 0..nv_eval {
                    let bv = &nv_vals[jv * q1..(jv + 1) * q1];
                    let off = (iu * nv_eval + jv) * dim;
                    contract_surface_point_precomputed(
                        &self.ctrlpts,
                        self.weights.as_deref(),
                        self.num_ctrlpts_v,
                        dim,
                        first_u,
                        spans_v[jv] - self.degree_v,
                        bu,
                        bv,
                        u_val,
                        force_w_norm,
                        "NurbsSurface::eval_grid_into",
                        &mut out[off..off + dim],
                    )?;
                }
            }
            return Ok(());
        }
        let w_scale = grid_w_scale.unwrap_or(1.0);

        #[cfg(feature = "parallel")]
        if let Some(chunk_size) = plan_parallel_chunk(total_pts, work_per_item) {
            let full_r_elems = nv_eval.saturating_mul(row_stride);
            let u_block = chunk_size.div_ceil(nv_eval).max(1);
            if full_r_elems <= 524_288 && nu_eval >= 2 {
                let n_tiles = nv_eval.div_ceil(GRID_V_TILE);
                let pre_work = r_u.saturating_mul(q1).saturating_mul(ncomp);
                let r_tiles: Vec<Vec<f64>> =
                    if plan_parallel_chunk(nv_eval, pre_work).is_some() {
                        (0..n_tiles)
                            .into_par_iter()
                            .map(|t_idx| {
                                let j0 = t_idx * GRID_V_TILE;
                                let t_len = GRID_V_TILE.min(nv_eval - j0);
                                let mut buf = vec![0.0_f64; row_stride * t_len];
                                self.fill_v_contracted_rows_soa(
                                    &touched_rows,
                                    &spans_v[j0..j0 + t_len],
                                    &nv_vals[j0 * q1..(j0 + t_len) * q1],
                                    t_len,
                                    w_scale,
                                    &mut buf,
                                );
                                buf
                            })
                            .collect()
                    } else {
                        (0..n_tiles)
                            .map(|t_idx| {
                                let j0 = t_idx * GRID_V_TILE;
                                let t_len = GRID_V_TILE.min(nv_eval - j0);
                                let mut buf = vec![0.0_f64; row_stride * t_len];
                                self.fill_v_contracted_rows_soa(
                                    &touched_rows,
                                    &spans_v[j0..j0 + t_len],
                                    &nv_vals[j0 * q1..(j0 + t_len) * q1],
                                    t_len,
                                    w_scale,
                                    &mut buf,
                                );
                                buf
                            })
                            .collect()
                    };
                let row_out_len = nv_eval * dim;
                return out
                    .par_chunks_mut(u_block * row_out_len)
                    .enumerate()
                    .try_for_each(|(b_idx, out_block)| {
                        let iu_start = b_idx * u_block;
                        let block_rows = out_block.len() / row_out_len;
                        for (t_idx, r_tile) in r_tiles.iter().enumerate() {
                            let j0 = t_idx * GRID_V_TILE;
                            let t_len = GRID_V_TILE.min(nv_eval - j0);
                            if p1 == 4 && dim == 3 {
                                let nu_slice =
                                    &nu_vals[iu_start * 4..(iu_start + block_rows) * 4];
                                let cf_slice =
                                    &compact_first_u[iu_start..iu_start + block_rows];
                                if self.weights.is_some() {
                                    if contract_grid_tile_cubic_rat_d3(
                                        &us[iu_start..iu_start + block_rows],
                                        nu_slice,
                                        cf_slice,
                                        r_tile,
                                        t_len,
                                        row_out_len,
                                        j0 * 3,
                                        out_block,
                                    )
                                    .is_err()
                                    {
                                        for local_u in 0..block_rows {
                                            let iu = iu_start + local_u;
                                            let bu = &nu_vals[iu * 4..(iu + 1) * 4];
                                            let su = spans_u[iu];
                                            let u_val = us[iu];
                                            for local_v in 0..t_len {
                                                let jv = j0 + local_v;
                                                let bv = &nv_vals[jv * q1..(jv + 1) * q1];
                                                let dst_off = local_u * row_out_len + jv * 3;
                                                self.contract_point(
                                                    su,
                                                    bu,
                                                    spans_v[jv],
                                                    bv,
                                                    u_val,
                                                    &mut out_block[dst_off..dst_off + 3],
                                                )?;
                                            }
                                        }
                                    }
                                } else {
                                    contract_grid_tile_cubic_bs_d3(
                                        nu_slice,
                                        cf_slice,
                                        r_tile,
                                        t_len,
                                        row_out_len,
                                        j0 * 3,
                                        out_block,
                                    );
                                }
                            } else {
                                for local_u in 0..block_rows {
                                    let iu = iu_start + local_u;
                                    let bu = &nu_vals[iu * p1..(iu + 1) * p1];
                                    let first_c = compact_first_u[iu];
                                    let dst_off = local_u * row_out_len + j0 * dim;
                                    if self
                                        .contract_u_tile_soa(
                                            bu,
                                            &r_tile[first_c * ncomp * t_len
                                                ..(first_c + p1) * ncomp * t_len],
                                            t_len,
                                            us[iu],
                                            &mut out_block[dst_off..dst_off + t_len * dim],
                                        )
                                        .is_err()
                                    {
                                        let su = spans_u[iu];
                                        let u_val = us[iu];
                                        for local_v in 0..t_len {
                                            let jv = j0 + local_v;
                                            let bv = &nv_vals[jv * q1..(jv + 1) * q1];
                                            let pt_off = dst_off + local_v * dim;
                                            self.contract_point(
                                                su,
                                                bu,
                                                spans_v[jv],
                                                bv,
                                                u_val,
                                                &mut out_block[pt_off..pt_off + dim],
                                            )?;
                                        }
                                    }
                                }
                            }
                        }
                        Ok(())
                    });
            }
            let out_chunk_len = chunk_size * dim;
            return out
                .par_chunks_mut(out_chunk_len)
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
                });
        }
        #[cfg(not(feature = "parallel"))]
        let _ = (total_pts, work_per_item);

        let v_tile = GRID_V_TILE.min(nv_eval);
        let mut r_tile = vec![0.0_f64; row_stride * v_tile];
        let mut jv_start = 0;
        while jv_start < nv_eval {
            let tile_len = v_tile.min(nv_eval - jv_start);
            self.fill_v_contracted_rows_soa(
                &touched_rows,
                &spans_v[jv_start..jv_start + tile_len],
                &nv_vals[jv_start * q1..(jv_start + tile_len) * q1],
                tile_len,
                w_scale,
                &mut r_tile[..row_stride * tile_len],
            );
            if p1 == 4 && dim == 3 {
                if self.weights.is_some() {
                    if contract_grid_tile_cubic_rat_d3(
                        us,
                        &nu_vals,
                        &compact_first_u,
                        &r_tile[..row_stride * tile_len],
                        tile_len,
                        nv_eval * 3,
                        jv_start * 3,
                        out,
                    )
                    .is_err()
                    {
                        for iu in 0..nu_eval {
                            let bu = &nu_vals[iu * 4..(iu + 1) * 4];
                            let su = spans_u[iu];
                            let u_val = us[iu];
                            for local_v in 0..tile_len {
                                let jv = jv_start + local_v;
                                let bv = &nv_vals[jv * q1..(jv + 1) * q1];
                                let dst_off = (iu * nv_eval + jv) * 3;
                                self.contract_point(
                                    su,
                                    bu,
                                    spans_v[jv],
                                    bv,
                                    u_val,
                                    &mut out[dst_off..dst_off + 3],
                                )?;
                            }
                        }
                    }
                } else {
                    contract_grid_tile_cubic_bs_d3(
                        &nu_vals,
                        &compact_first_u,
                        &r_tile[..row_stride * tile_len],
                        tile_len,
                        nv_eval * 3,
                        jv_start * 3,
                        out,
                    );
                }
            } else {
                for iu in 0..nu_eval {
                    let bu = &nu_vals[iu * p1..(iu + 1) * p1];
                    let first_c = compact_first_u[iu];
                    let u_val = us[iu];
                    let out_row = &mut out[(iu * nv_eval + jv_start) * dim
                        ..(iu * nv_eval + jv_start + tile_len) * dim];
                    if self
                        .contract_u_tile_soa(
                            bu,
                            &r_tile[first_c * ncomp * tile_len..(first_c + p1) * ncomp * tile_len],
                            tile_len,
                            u_val,
                            out_row,
                        )
                        .is_err()
                    {
                        let su = spans_u[iu];
                        for local_v in 0..tile_len {
                            let jv = jv_start + local_v;
                            let bv = &nv_vals[jv * q1..(jv + 1) * q1];
                            let pt_off = local_v * dim;
                            self.contract_point(
                                su,
                                bu,
                                spans_v[jv],
                                bv,
                                u_val,
                                &mut out_row[pt_off..pt_off + dim],
                            )?;
                        }
                    }
                }
            }
            jv_start += tile_len;
        }
        Ok(())
    }

    fn fill_v_contracted_rows_soa(
        &self,
        touched_rows: &[usize],
        spans_v: &[usize],
        nv_vals: &[f64],
        tile_len: usize,
        w_scale: f64,
        r_out: &mut [f64],
    ) {
        let q = self.degree_v;
        let q1 = q + 1;
        let nv = self.num_ctrlpts_v;
        let dim = self.dim;
        let ncomp = dim + usize::from(self.weights.is_some());

        match (&self.weights, dim) {
            (None, 3) => {
                for (ci, &u_row) in touched_rows.iter().enumerate() {
                    let row_off = u_row * nv;
                    let base = ci * 3 * tile_len;
                    let (rx_dst, rest) = r_out[base..base + 3 * tile_len].split_at_mut(tile_len);
                    let (ry_dst, rz_dst) = rest.split_at_mut(tile_len);
                    for jv_local in 0..tile_len {
                        let first_v = spans_v[jv_local] - q;
                        let bv = &nv_vals[jv_local * q1..(jv_local + 1) * q1];
                        let row_base = row_off + first_v;
                        let (mut rx, mut ry, mut rz) = (0.0, 0.0, 0.0);
                        for (k, &nv_k) in bv.iter().enumerate() {
                            let off = (row_base + k) * 3;
                            rx += nv_k * self.ctrlpts[off];
                            ry += nv_k * self.ctrlpts[off + 1];
                            rz += nv_k * self.ctrlpts[off + 2];
                        }
                        rx_dst[jv_local] = rx;
                        ry_dst[jv_local] = ry;
                        rz_dst[jv_local] = rz;
                    }
                }
            }
            (Some(weights), 3) => {
                for (ci, &u_row) in touched_rows.iter().enumerate() {
                    let row_off = u_row * nv;
                    let base = ci * 4 * tile_len;
                    let (rx_dst, rest) = r_out[base..base + 4 * tile_len].split_at_mut(tile_len);
                    let (ry_dst, rest) = rest.split_at_mut(tile_len);
                    let (rz_dst, rw_dst) = rest.split_at_mut(tile_len);
                    for jv_local in 0..tile_len {
                        let first_v = spans_v[jv_local] - q;
                        let bv = &nv_vals[jv_local * q1..(jv_local + 1) * q1];
                        let row_base = row_off + first_v;
                        let (mut rx, mut ry, mut rz, mut rw) = (0.0, 0.0, 0.0, 0.0);
                        for (k, &nv_k) in bv.iter().enumerate() {
                            let cp_idx = row_base + k;
                            let bw = nv_k * scale_w(weights[cp_idx], w_scale);
                            rw += bw;
                            let off = cp_idx * 3;
                            rx += bw * self.ctrlpts[off];
                            ry += bw * self.ctrlpts[off + 1];
                            rz += bw * self.ctrlpts[off + 2];
                        }
                        rx_dst[jv_local] = rx;
                        ry_dst[jv_local] = ry;
                        rz_dst[jv_local] = rz;
                        rw_dst[jv_local] = rw;
                    }
                }
            }
            (None, _) => {
                r_out.fill(0.0);
                for (ci, &u_row) in touched_rows.iter().enumerate() {
                    let row_off = u_row * nv;
                    let ci_base = ci * dim * tile_len;
                    for jv_local in 0..tile_len {
                        let first_v = spans_v[jv_local] - q;
                        let bv = &nv_vals[jv_local * q1..(jv_local + 1) * q1];
                        let row_base = row_off + first_v;
                        for (k, &nv_k) in bv.iter().enumerate() {
                            let off = (row_base + k) * dim;
                            for d in 0..dim {
                                r_out[ci_base + d * tile_len + jv_local] +=
                                    nv_k * self.ctrlpts[off + d];
                            }
                        }
                    }
                }
            }
            (Some(weights), _) => {
                r_out.fill(0.0);
                for (ci, &u_row) in touched_rows.iter().enumerate() {
                    let row_off = u_row * nv;
                    let ci_base = ci * ncomp * tile_len;
                    for jv_local in 0..tile_len {
                        let first_v = spans_v[jv_local] - q;
                        let bv = &nv_vals[jv_local * q1..(jv_local + 1) * q1];
                        let row_base = row_off + first_v;
                        let mut rw = 0.0;
                        for (k, &nv_k) in bv.iter().enumerate() {
                            let cp_idx = row_base + k;
                            let bw = nv_k * scale_w(weights[cp_idx], w_scale);
                            rw += bw;
                            let off = cp_idx * dim;
                            for d in 0..dim {
                                r_out[ci_base + d * tile_len + jv_local] +=
                                    bw * self.ctrlpts[off + d];
                            }
                        }
                        r_out[ci_base + dim * tile_len + jv_local] = rw;
                    }
                }
            }
        }
    }

    #[inline]
    fn contract_u_tile_soa(
        &self,
        bu: &[f64],
        r_span: &[f64],
        tile_len: usize,
        u: f64,
        out_row: &mut [f64],
    ) -> Result<(), NurbsError> {
        let dim = self.dim;
        let p1 = bu.len();
        match (&self.weights, dim) {
            (None, 3) => {
                let mut sx = [0.0_f64; GRID_V_TILE];
                let mut sy = [0.0_f64; GRID_V_TILE];
                let mut sz = [0.0_f64; GRID_V_TILE];
                if p1 == 4 {
                    let (b0, b1, b2, b3) = (bu[0], bu[1], bu[2], bu[3]);
                    let s = tile_len;
                    let (r0x, r0y, r0z) = (&r_span[0..s], &r_span[s..2 * s], &r_span[2 * s..3 * s]);
                    let (r1x, r1y, r1z) = (
                        &r_span[3 * s..4 * s],
                        &r_span[4 * s..5 * s],
                        &r_span[5 * s..6 * s],
                    );
                    let (r2x, r2y, r2z) = (
                        &r_span[6 * s..7 * s],
                        &r_span[7 * s..8 * s],
                        &r_span[8 * s..9 * s],
                    );
                    let (r3x, r3y, r3z) = (
                        &r_span[9 * s..10 * s],
                        &r_span[10 * s..11 * s],
                        &r_span[11 * s..12 * s],
                    );
                    for j in 0..s {
                        sx[j] = ((0.0 + b0 * r0x[j]) + b1 * r1x[j]) + b2 * r2x[j] + b3 * r3x[j];
                        sy[j] = ((0.0 + b0 * r0y[j]) + b1 * r1y[j]) + b2 * r2y[j] + b3 * r3y[j];
                        sz[j] = ((0.0 + b0 * r0z[j]) + b1 * r1z[j]) + b2 * r2z[j] + b3 * r3z[j];
                    }
                } else {
                    for (l, &nu_l) in bu.iter().enumerate() {
                        let base = l * 3 * tile_len;
                        let rx = &r_span[base..base + tile_len];
                        let ry = &r_span[base + tile_len..base + 2 * tile_len];
                        let rz = &r_span[base + 2 * tile_len..base + 3 * tile_len];
                        for j in 0..tile_len {
                            sx[j] += nu_l * rx[j];
                            sy[j] += nu_l * ry[j];
                            sz[j] += nu_l * rz[j];
                        }
                    }
                }
                for (j, pt) in out_row.chunks_exact_mut(3).enumerate() {
                    pt[0] = sx[j];
                    pt[1] = sy[j];
                    pt[2] = sz[j];
                }
                Ok(())
            }
            (Some(_), 3) => {
                let mut sx = [0.0_f64; GRID_V_TILE];
                let mut sy = [0.0_f64; GRID_V_TILE];
                let mut sz = [0.0_f64; GRID_V_TILE];
                let mut sw = [0.0_f64; GRID_V_TILE];
                if p1 == 4 {
                    let (b0, b1, b2, b3) = (bu[0], bu[1], bu[2], bu[3]);
                    let s = tile_len;
                    let (r0x, r0y, r0z, r0w) = (
                        &r_span[0..s],
                        &r_span[s..2 * s],
                        &r_span[2 * s..3 * s],
                        &r_span[3 * s..4 * s],
                    );
                    let (r1x, r1y, r1z, r1w) = (
                        &r_span[4 * s..5 * s],
                        &r_span[5 * s..6 * s],
                        &r_span[6 * s..7 * s],
                        &r_span[7 * s..8 * s],
                    );
                    let (r2x, r2y, r2z, r2w) = (
                        &r_span[8 * s..9 * s],
                        &r_span[9 * s..10 * s],
                        &r_span[10 * s..11 * s],
                        &r_span[11 * s..12 * s],
                    );
                    let (r3x, r3y, r3z, r3w) = (
                        &r_span[12 * s..13 * s],
                        &r_span[13 * s..14 * s],
                        &r_span[14 * s..15 * s],
                        &r_span[15 * s..16 * s],
                    );
                    for j in 0..s {
                        sx[j] = ((0.0 + b0 * r0x[j]) + b1 * r1x[j]) + b2 * r2x[j] + b3 * r3x[j];
                        sy[j] = ((0.0 + b0 * r0y[j]) + b1 * r1y[j]) + b2 * r2y[j] + b3 * r3y[j];
                        sz[j] = ((0.0 + b0 * r0z[j]) + b1 * r1z[j]) + b2 * r2z[j] + b3 * r3z[j];
                        sw[j] = ((0.0 + b0 * r0w[j]) + b1 * r1w[j]) + b2 * r2w[j] + b3 * r3w[j];
                    }
                } else {
                    for (l, &nu_l) in bu.iter().enumerate() {
                        let base = l * 4 * tile_len;
                        let rx = &r_span[base..base + tile_len];
                        let ry = &r_span[base + tile_len..base + 2 * tile_len];
                        let rz = &r_span[base + 2 * tile_len..base + 3 * tile_len];
                        let rw = &r_span[base + 3 * tile_len..base + 4 * tile_len];
                        for j in 0..tile_len {
                            sx[j] += nu_l * rx[j];
                            sy[j] += nu_l * ry[j];
                            sz[j] += nu_l * rz[j];
                            sw[j] += nu_l * rw[j];
                        }
                    }
                }
                let mut all_ok = true;
                for &w in &sw[..tile_len] {
                    all_ok &= w.is_finite() && w != 0.0;
                }
                if !all_ok {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                }
                for (j, pt) in out_row.chunks_exact_mut(3).enumerate() {
                    let iw = 1.0 / sw[j];
                    if iw.is_finite() {
                        pt[0] = sx[j] * iw;
                        pt[1] = sy[j] * iw;
                        pt[2] = sz[j] * iw;
                    } else {
                        pt[0] = sx[j] / sw[j];
                        pt[1] = sy[j] / sw[j];
                        pt[2] = sz[j] / sw[j];
                    }
                }
                Ok(())
            }
            (None, _) => {
                out_row.fill(0.0);
                for (l, &nu_l) in bu.iter().enumerate() {
                    let base = l * dim * tile_len;
                    for d in 0..dim {
                        let r_d = &r_span[base + d * tile_len..base + (d + 1) * tile_len];
                        for j in 0..tile_len {
                            out_row[j * dim + d] += nu_l * r_d[j];
                        }
                    }
                }
                Ok(())
            }
            (Some(_), _) => {
                let ncomp = dim + 1;
                out_row.fill(0.0);
                let mut sw = [0.0_f64; GRID_V_TILE];
                for (l, &nu_l) in bu.iter().enumerate() {
                    let base = l * ncomp * tile_len;
                    for d in 0..dim {
                        let r_d = &r_span[base + d * tile_len..base + (d + 1) * tile_len];
                        for j in 0..tile_len {
                            out_row[j * dim + d] += nu_l * r_d[j];
                        }
                    }
                    let r_w = &r_span[base + dim * tile_len..base + ncomp * tile_len];
                    for j in 0..tile_len {
                        sw[j] += nu_l * r_w[j];
                    }
                }
                let mut all_ok = true;
                for &w in &sw[..tile_len] {
                    all_ok &= w.is_finite() && w != 0.0;
                }
                if !all_ok {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                }
                for (j, pt) in out_row.chunks_exact_mut(dim).enumerate() {
                    let iw = 1.0 / sw[j];
                    if iw.is_finite() {
                        for acc in pt.iter_mut() {
                            *acc *= iw;
                        }
                    } else {
                        for acc in pt.iter_mut() {
                            *acc /= sw[j];
                        }
                    }
                }
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn eval_with_cached_recip(
        &self,
        controls_safe: bool,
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
            return Err(NurbsError::ParameterVOutOfDomain {
                v,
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

        self.contract_point_with_bounds(span_u, &bu[..=p], span_v, &bv[..=q], u, out, controls_safe)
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
            return Err(NurbsError::ParameterVOutOfDomain {
                v,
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
        self.contract_point_with_bounds(span_u, bu, span_v, bv, u, out, false)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn contract_point_with_bounds(
        &self,
        span_u: usize,
        bu: &[f64],
        span_v: usize,
        bv: &[f64],
        u: f64,
        out: &mut [f64],
        controls_safe: bool,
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
                let mut cp_max = 0.0_f64;
                let mut cp_min_nz = f64::INFINITY;
                for (l, &nu_l) in bu.iter().enumerate() {
                    if nu_l == 0.0 {
                        continue;
                    }
                    let row_base = (first_u + l) * nv + first_v;
                    for (k, &nv_k) in bv.iter().enumerate() {
                        if nv_k == 0.0 {
                            continue;
                        }
                        let off = (row_base + k) * 3;
                        for &c in &self.ctrlpts[off..off + 3] {
                            let ac = c.abs();
                            if ac > cp_max {
                                cp_max = ac;
                            }
                            if ac > 0.0 && ac < cp_min_nz {
                                cp_min_nz = ac;
                            }
                        }
                    }
                }
                let force = cp_needs_weight_norm(cp_max, cp_min_nz);
                let Some((ws, extra_half)) =
                    active_patch_weight_scale_opt(bu, bv, weights, first_u, first_v, nv, force)
                else {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                };
                let (mut sx, mut sy, mut sz, mut sw) = (0.0, 0.0, 0.0, 0.0);
                for (l, &nu_l) in bu.iter().enumerate() {
                    if nu_l == 0.0 {
                        continue;
                    }
                    let row_base = (first_u + l) * nv + first_v;
                    let (mut rx, mut ry, mut rz, mut rw) = (0.0, 0.0, 0.0, 0.0);
                    for (k, &nv_k) in bv.iter().enumerate() {
                        if nv_k == 0.0 {
                            continue;
                        }
                        let cp_idx = row_base + k;
                        let bw = nv_k * scale_w_ceil(weights[cp_idx], ws, extra_half);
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
                if inv_w.is_finite() {
                    out[0] = sx * inv_w;
                    out[1] = sy * inv_w;
                    out[2] = sz * inv_w;
                } else {
                    out[0] = sx / sw;
                    out[1] = sy / sw;
                    out[2] = sz / sw;
                }
                Ok(())
            }
            (Some(weights), _) => {
                let force = !controls_safe && {
                    let mut cp_max = 0.0_f64;
                    let mut cp_min_nz = f64::INFINITY;
                    for (l, &nu_l) in bu.iter().enumerate() {
                        if nu_l == 0.0 {
                            continue;
                        }
                        let row_base = (first_u + l) * nv + first_v;
                        for (k, &nv_k) in bv.iter().enumerate() {
                            if nv_k == 0.0 {
                                continue;
                            }
                            let off = (row_base + k) * dim;
                            for &c in &self.ctrlpts[off..off + dim] {
                                let ac = c.abs();
                                if ac > cp_max {
                                    cp_max = ac;
                                }
                                if ac > 0.0 && ac < cp_min_nz {
                                    cp_min_nz = ac;
                                }
                            }
                        }
                    }
                    cp_needs_weight_norm(cp_max, cp_min_nz)
                };
                let Some((ws, extra_half)) =
                    active_patch_weight_scale_opt(bu, bv, weights, first_u, first_v, nv, force)
                else {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                };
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
                    if nu_l == 0.0 {
                        continue;
                    }
                    let row_base = (first_u + l) * nv + first_v;
                    r_buf.fill(0.0);
                    let mut rw = 0.0;
                    for (k, &nv_k) in bv.iter().enumerate() {
                        if nv_k == 0.0 {
                            continue;
                        }
                        let cp_idx = row_base + k;
                        let bw = nv_k * scale_w_ceil(weights[cp_idx], ws, extra_half);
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
                if inv_w.is_finite() {
                    for acc in out.iter_mut() {
                        *acc *= inv_w;
                    }
                } else {
                    for acc in out.iter_mut() {
                        *acc /= w_sum;
                    }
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

enum SurfaceBatchWeights<'a> {
    None,
    Shared(&'a [f64]),
    PerSurface(&'a [f64]),
}

impl<'a> SurfaceBatchWeights<'a> {
    #[inline]
    fn for_surface(&self, idx: usize, n_ctrl: usize) -> Option<&'a [f64]> {
        match *self {
            Self::None => None,
            Self::Shared(w) => Some(w),
            Self::PerSurface(w) => Some(&w[idx * n_ctrl..(idx + 1) * n_ctrl]),
        }
    }

    #[inline]
    fn is_some(&self) -> bool {
        !matches!(self, Self::None)
    }
}

fn validate_grid_axis(params: &[f64], (start, end): (f64, f64)) -> Result<(), NurbsError> {
    for &u in params {
        if !(u >= start && u <= end) {
            return Err(NurbsError::ParameterOutOfDomain { u, start, end });
        }
    }
    Ok(())
}

struct ValidatedSurfaceBatch<'a> {
    n_ctrl: usize,
    surf_cp_len: usize,
    w_layout: SurfaceBatchWeights<'a>,
    surf_cp_bounds: Vec<(f64, f64)>,
}

#[allow(clippy::too_many_arguments)]
fn validate_surface_batch_inputs<'a>(
    knots_u: &[f64],
    knots_v: &[f64],
    degree_u: usize,
    degree_v: usize,
    ctrlpts_batch: &[f64],
    batch_size: usize,
    nu: usize,
    nv: usize,
    dim: usize,
    weights: Option<&'a [f64]>,
    us: &[f64],
    vs: &[f64],
    require_same_uv_len: bool,
) -> Result<ValidatedSurfaceBatch<'a>, NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if nu == 0 || nv == 0 {
        return Err(NurbsError::EmptyControlPoints);
    }
    if require_same_uv_len && us.len() != vs.len() {
        return Err(NurbsError::InvalidParameters {
            reason: "u and v parameter slices must have equal length",
        });
    }
    if nu
        .checked_add(degree_u)
        .and_then(|v| v.checked_add(1))
        .is_none()
        || nv
            .checked_add(degree_v)
            .and_then(|v| v.checked_add(1))
            .is_none()
    {
        return Err(NurbsError::InvalidRange {
            reason: "knot vector length overflows usize",
        });
    }
    let (u_min, u_max) = validate_knot_vector(knots_u, degree_u, nu, false, true)?;
    let (v_min, v_max) = validate_knot_vector(knots_v, degree_v, nv, false, true)?;

    let n_ctrl = nu.checked_mul(nv).ok_or(NurbsError::InvalidRange {
        reason: "surface control point count overflows usize",
    })?;
    let surf_cp_len = n_ctrl.checked_mul(dim).ok_or(NurbsError::InvalidRange {
        reason: "surface control points size overflows usize",
    })?;
    let expected_cp_len = batch_size
        .checked_mul(surf_cp_len)
        .ok_or(NurbsError::InvalidRange {
            reason: "surface control points batch size overflows usize",
        })?;
    if ctrlpts_batch.len() != expected_cp_len {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: ctrlpts_batch.len(),
        });
    }

    let w_layout = match weights {
        None => SurfaceBatchWeights::None,
        Some(w) => {
            let layout = if w.len() == n_ctrl {
                SurfaceBatchWeights::Shared(w)
            } else if batch_size.checked_mul(n_ctrl) == Some(w.len()) {
                SurfaceBatchWeights::PerSurface(w)
            } else {
                let expected = if batch_size == 0 {
                    n_ctrl
                } else {
                    batch_size.saturating_mul(n_ctrl)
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

    let mut surf_cp_bounds = vec![(0.0_f64, f64::INFINITY); batch_size];
    for (b, slot) in surf_cp_bounds.iter_mut().enumerate() {
        let base = b * surf_cp_len;
        let mut max_v = 0.0_f64;
        let mut min_nz = f64::INFINITY;
        for (local_idx, &value) in ctrlpts_batch[base..base + surf_cp_len].iter().enumerate() {
            if !value.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "ctrlpts",
                    index: base + local_idx,
                    value,
                });
            }
            let a = value.abs();
            if a > max_v {
                max_v = a;
            }
            if a > 0.0 && a < min_nz {
                min_nz = a;
            }
        }
        *slot = (max_v, min_nz);
    }

    validate_grid_axis(us, (u_min, u_max))?;
    validate_grid_axis(vs, (v_min, v_max)).map_err(NurbsError::on_v_axis)?;

    Ok(ValidatedSurfaceBatch {
        n_ctrl,
        surf_cp_len,
        w_layout,
        surf_cp_bounds,
    })
}

#[allow(clippy::too_many_arguments)]
fn contract_surface_point_precomputed(
    ctrlpts: &[f64],
    weights: Option<&[f64]>,
    nv: usize,
    dim: usize,
    first_u: usize,
    first_v: usize,
    bu: &[f64],
    bv: &[f64],
    u: f64,
    force_w_norm: bool,
    context: &'static str,
    out: &mut [f64],
) -> Result<(), NurbsError> {
    out.fill(0.0);
    match weights {
        None => {
            let base0 = (first_u * nv + first_v) * dim;
            let cp0 = &ctrlpts[base0..base0 + dim];
            let mut shift_ok = force_w_norm;
            if shift_ok {
                for (l, &nu_l) in bu.iter().enumerate() {
                    if nu_l == 0.0 {
                        continue;
                    }
                    let row_base = (first_u + l) * nv + first_v;
                    for (k, &nv_k) in bv.iter().enumerate() {
                        if nv_k == 0.0 {
                            continue;
                        }
                        let off = (row_base + k) * dim;
                        for d in 0..dim {
                            if !(ctrlpts[off + d] - cp0[d]).is_finite() {
                                shift_ok = false;
                                break;
                            }
                        }
                        if !shift_ok {
                            break;
                        }
                    }
                    if !shift_ok {
                        break;
                    }
                }
            }
            for (l, &nu_l) in bu.iter().enumerate() {
                if nu_l == 0.0 {
                    continue;
                }
                let row_base = (first_u + l) * nv + first_v;
                for (k, &nv_k) in bv.iter().enumerate() {
                    if nv_k == 0.0 {
                        continue;
                    }
                    let coeff = nu_l * nv_k;
                    let off = (row_base + k) * dim;
                    if shift_ok {
                        for d in 0..dim {
                            out[d] += coeff * (ctrlpts[off + d] - cp0[d]);
                        }
                    } else {
                        for d in 0..dim {
                            out[d] += coeff * ctrlpts[off + d];
                        }
                    }
                }
            }
            for (d, slot) in out.iter_mut().enumerate() {
                if shift_ok {
                    *slot += cp0[d];
                }
                if !slot.is_finite() {
                    return Err(NurbsError::NonFiniteValue {
                        context,
                        index: d,
                        value: *slot,
                    });
                }
            }
            Ok(())
        }
        Some(ws) => {
            let (scale, extra_half) =
                active_patch_weight_scale_opt(bu, bv, ws, first_u, first_v, nv, force_w_norm)
                    .ok_or(NurbsError::ZeroRationalDenominator { u })?;
            let base0 = (first_u * nv + first_v) * dim;
            let cp0 = &ctrlpts[base0..base0 + dim];
            let mut shift_ok = true;
            for (l, &nu_l) in bu.iter().enumerate() {
                if nu_l == 0.0 {
                    continue;
                }
                let row_base = (first_u + l) * nv + first_v;
                for (k, &nv_k) in bv.iter().enumerate() {
                    if nv_k == 0.0 {
                        continue;
                    }
                    let off = (row_base + k) * dim;
                    for d in 0..dim {
                        if !(ctrlpts[off + d] - cp0[d]).is_finite() {
                            shift_ok = false;
                            break;
                        }
                    }
                    if !shift_ok {
                        break;
                    }
                }
                if !shift_ok {
                    break;
                }
            }
            let mut w_sum = 0.0_f64;
            for (l, &nu_l) in bu.iter().enumerate() {
                if nu_l == 0.0 {
                    continue;
                }
                let row_base = (first_u + l) * nv + first_v;
                for (k, &nv_k) in bv.iter().enumerate() {
                    if nv_k == 0.0 {
                        continue;
                    }
                    let cidx = row_base + k;
                    let w_ij = scale_w_ceil(ws[cidx], scale, extra_half);
                    let coeff = (nu_l * nv_k) * w_ij;
                    w_sum += coeff;
                    let off = cidx * dim;
                    if shift_ok {
                        for d in 0..dim {
                            out[d] += coeff * (ctrlpts[off + d] - cp0[d]);
                        }
                    } else {
                        for d in 0..dim {
                            out[d] += coeff * ctrlpts[off + d];
                        }
                    }
                }
            }
            if !w_sum.is_finite() || w_sum == 0.0 {
                return Err(NurbsError::ZeroRationalDenominator { u });
            }
            for (d, slot) in out.iter_mut().enumerate() {
                let mut val = *slot / w_sum;
                if shift_ok {
                    val += cp0[d];
                }
                if !val.is_finite() {
                    return Err(NurbsError::NonFiniteValue {
                        context,
                        index: d,
                        value: val,
                    });
                }
                *slot = val;
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn eval_surfaces_batch(
    knots_u: &[f64],
    knots_v: &[f64],
    degree_u: usize,
    degree_v: usize,
    ctrlpts_batch: &[f64],
    batch_size: usize,
    nu: usize,
    nv: usize,
    dim: usize,
    weights: Option<&[f64]>,
    us: &[f64],
    vs: &[f64],
) -> Result<Vec<f64>, NurbsError> {
    let validated = validate_surface_batch_inputs(
        knots_u,
        knots_v,
        degree_u,
        degree_v,
        ctrlpts_batch,
        batch_size,
        nu,
        nv,
        dim,
        weights,
        us,
        vs,
        true,
    )?;
    let m = us.len();
    let surf_out_stride = m.checked_mul(dim).ok_or(NurbsError::InvalidRange {
        reason: "surface batch output size overflows usize",
    })?;
    let total = batch_size
        .checked_mul(surf_out_stride)
        .ok_or(NurbsError::InvalidRange {
            reason: "surface batch output size overflows usize",
        })?;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| NurbsError::InvalidRange {
            reason: "surface batch output allocation exceeds available capacity",
        })?;
    out.resize(total, 0.0_f64);
    if batch_size == 0 || m == 0 {
        return Ok(out);
    }

    let p1 = degree_u + 1;
    let q1 = degree_v + 1;
    let (u_spans, u_vals) = precompute_basis_1d(us, nu, degree_u, knots_u)?;
    let (v_spans, v_vals) = precompute_basis_1d(vs, nv, degree_v, knots_v).map_err(NurbsError::on_v_axis)?;

    let r = usize::from(validated.w_layout.is_some());
    let work_per_surf = m
        .saturating_mul(p1)
        .saturating_mul(q1)
        .saturating_mul(dim.saturating_add(r))
        .saturating_add(32);

    try_for_each_indexed_chunk_mut(
        batch_size,
        &mut out,
        surf_out_stride,
        work_per_surf,
        |start_b, out_chunk| {
            let n_surfs = out_chunk.len() / surf_out_stride;
            for local_b in 0..n_surfs {
                let b = start_b + local_b;
                let cp_b = &ctrlpts_batch[b * validated.surf_cp_len..(b + 1) * validated.surf_cp_len];
                let w_b = validated.w_layout.for_surface(b, validated.n_ctrl);
                let (max_cp, min_nz_cp) = validated.surf_cp_bounds[b];
                let force_w_norm = cp_needs_weight_norm(max_cp, min_nz_cp);
                let surf_out =
                    &mut out_chunk[local_b * surf_out_stride..(local_b + 1) * surf_out_stride];
                for i in 0..m {
                    let first_u = u_spans[i] - degree_u;
                    let first_v = v_spans[i] - degree_v;
                    let bu = &u_vals[i * p1..(i + 1) * p1];
                    let bv = &v_vals[i * q1..(i + 1) * q1];
                    contract_surface_point_precomputed(
                        cp_b,
                        w_b,
                        nv,
                        dim,
                        first_u,
                        first_v,
                        bu,
                        bv,
                        us[i],
                        force_w_norm,
                        "eval_surfaces_batch",
                        &mut surf_out[i * dim..(i + 1) * dim],
                    )?;
                }
            }
            Ok(())
        },
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn eval_surfaces_grid_batch(
    knots_u: &[f64],
    knots_v: &[f64],
    degree_u: usize,
    degree_v: usize,
    ctrlpts_batch: &[f64],
    batch_size: usize,
    nu: usize,
    nv: usize,
    dim: usize,
    weights: Option<&[f64]>,
    us: &[f64],
    vs: &[f64],
) -> Result<Vec<f64>, NurbsError> {
    let validated = validate_surface_batch_inputs(
        knots_u,
        knots_v,
        degree_u,
        degree_v,
        ctrlpts_batch,
        batch_size,
        nu,
        nv,
        dim,
        weights,
        us,
        vs,
        false,
    )?;
    let mu = us.len();
    let mv = vs.len();
    let surf_out_stride = mu
        .checked_mul(mv)
        .and_then(|v| v.checked_mul(dim))
        .ok_or(NurbsError::InvalidRange {
            reason: "surface grid batch output size overflows usize",
        })?;
    let total = batch_size
        .checked_mul(surf_out_stride)
        .ok_or(NurbsError::InvalidRange {
            reason: "surface grid batch output size overflows usize",
        })?;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| NurbsError::InvalidRange {
            reason: "surface grid batch output allocation exceeds available capacity",
        })?;
    out.resize(total, 0.0_f64);
    if batch_size == 0 || mu == 0 || mv == 0 {
        return Ok(out);
    }

    let p1 = degree_u + 1;
    let q1 = degree_v + 1;
    let (u_spans, u_vals) = precompute_basis_1d(us, nu, degree_u, knots_u)?;
    let (v_spans, v_vals) = precompute_basis_1d(vs, nv, degree_v, knots_v).map_err(NurbsError::on_v_axis)?;

    let mut row_touched = vec![false; nu];
    for &su in &u_spans {
        let first_u = su - degree_u;
        row_touched[first_u..first_u + p1].fill(true);
    }
    let mut compact_rows = Vec::with_capacity(nu);
    let mut row_to_compact = vec![0usize; nu];
    for (row, &touched) in row_touched.iter().enumerate() {
        if touched {
            row_to_compact[row] = compact_rows.len();
            compact_rows.push(row);
        }
    }
    let n_compact = compact_rows.len();

    let is_rat = validated.w_layout.is_some();
    let ncomp = dim + usize::from(is_rat);
    let work_per_surf = n_compact
        .saturating_mul(mv)
        .saturating_mul(q1)
        .saturating_mul(ncomp)
        .saturating_add(mu.saturating_mul(mv).saturating_mul(p1).saturating_mul(ncomp))
        .saturating_add(32);

    try_for_each_indexed_chunk_mut(
        batch_size,
        &mut out,
        surf_out_stride,
        work_per_surf,
        |start_b, out_chunk| {
            let n_surfs = out_chunk.len() / surf_out_stride;
            let mut r_buf = vec![0.0_f64; n_compact * mv * ncomp];
            let mut acc = vec![0.0_f64; ncomp];
            for local_b in 0..n_surfs {
                let b = start_b + local_b;
                let cp_b = &ctrlpts_batch[b * validated.surf_cp_len..(b + 1) * validated.surf_cp_len];
                let w_b = validated.w_layout.for_surface(b, validated.n_ctrl);
                let (max_cp, min_nz_cp) = validated.surf_cp_bounds[b];
                let force_w_norm = cp_needs_weight_norm(max_cp, min_nz_cp);
                let surf_out =
                    &mut out_chunk[local_b * surf_out_stride..(local_b + 1) * surf_out_stride];

                let safe_w_scale = match w_b {
                    None => (!force_w_norm).then_some(1.0),
                    Some(ws) => global_weight_scale_if_safe(ws, max_cp, min_nz_cp),
                };

                if let Some(w_scale) = safe_w_scale {
                    r_buf.fill(0.0);
                    match w_b {
                        None => {
                            for (ci, &row) in compact_rows.iter().enumerate() {
                                let row_off = row * nv;
                                let r_row_base = ci * mv * dim;
                                for c in 0..mv {
                                    let first_v = v_spans[c] - degree_v;
                                    let bv = &v_vals[c * q1..(c + 1) * q1];
                                    let dst = &mut r_buf[r_row_base + c * dim..r_row_base + (c + 1) * dim];
                                    for (k, &nv_k) in bv.iter().enumerate() {
                                        if nv_k == 0.0 {
                                            continue;
                                        }
                                        let cp_off = (row_off + first_v + k) * dim;
                                        for d in 0..dim {
                                            dst[d] += nv_k * cp_b[cp_off + d];
                                        }
                                    }
                                }
                            }
                            for r_idx in 0..mu {
                                let first_u = u_spans[r_idx] - degree_u;
                                let bu = &u_vals[r_idx * p1..(r_idx + 1) * p1];
                                let out_row = &mut surf_out[r_idx * mv * dim..(r_idx + 1) * mv * dim];
                                out_row.fill(0.0);
                                for (l, &nu_l) in bu.iter().enumerate() {
                                    if nu_l == 0.0 {
                                        continue;
                                    }
                                    let ci = row_to_compact[first_u + l];
                                    let r_slice = &r_buf[ci * mv * dim..(ci + 1) * mv * dim];
                                    for (dst_v, &src_v) in out_row.iter_mut().zip(r_slice.iter()) {
                                        *dst_v += nu_l * src_v;
                                    }
                                }
                            }
                        }
                        Some(ws) => {
                            for (ci, &row) in compact_rows.iter().enumerate() {
                                let row_off = row * nv;
                                let r_row_base = ci * mv * ncomp;
                                for c in 0..mv {
                                    let first_v = v_spans[c] - degree_v;
                                    let bv = &v_vals[c * q1..(c + 1) * q1];
                                    let dst = &mut r_buf[r_row_base + c * ncomp..r_row_base + (c + 1) * ncomp];
                                    for (k, &nv_k) in bv.iter().enumerate() {
                                        if nv_k == 0.0 {
                                            continue;
                                        }
                                        let cidx = row_off + first_v + k;
                                        let w_scaled = scale_w(ws[cidx], w_scale);
                                        let nw = nv_k * w_scaled;
                                        let cp_off = cidx * dim;
                                        for d in 0..dim {
                                            dst[d] += nw * cp_b[cp_off + d];
                                        }
                                        dst[dim] += nw;
                                    }
                                }
                            }
                            for r_idx in 0..mu {
                                let first_u = u_spans[r_idx] - degree_u;
                                let bu = &u_vals[r_idx * p1..(r_idx + 1) * p1];
                                for c in 0..mv {
                                    acc.fill(0.0);
                                    for (l, &nu_l) in bu.iter().enumerate() {
                                        if nu_l == 0.0 {
                                            continue;
                                        }
                                        let ci = row_to_compact[first_u + l];
                                        let src = &r_buf[(ci * mv + c) * ncomp..(ci * mv + c + 1) * ncomp];
                                        for d in 0..ncomp {
                                            acc[d] += nu_l * src[d];
                                        }
                                    }
                                    let w0 = acc[dim];
                                    if !w0.is_finite() || w0 == 0.0 {
                                        return Err(NurbsError::ZeroRationalDenominator {
                                            u: us[r_idx],
                                        });
                                    }
                                    let dst = &mut surf_out[(r_idx * mv + c) * dim..(r_idx * mv + c + 1) * dim];
                                    for d in 0..dim {
                                        let val = acc[d] / w0;
                                        if !val.is_finite() {
                                            return Err(NurbsError::NonFiniteValue {
                                                context: "eval_surfaces_grid_batch",
                                                index: d,
                                                value: val,
                                            });
                                        }
                                        dst[d] = val;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for r_idx in 0..mu {
                        let first_u = u_spans[r_idx] - degree_u;
                        let bu = &u_vals[r_idx * p1..(r_idx + 1) * p1];
                        for c in 0..mv {
                            let first_v = v_spans[c] - degree_v;
                            let bv = &v_vals[c * q1..(c + 1) * q1];
                            contract_surface_point_precomputed(
                                cp_b,
                                w_b,
                                nv,
                                dim,
                                first_u,
                                first_v,
                                bu,
                                bv,
                                us[r_idx],
                                force_w_norm,
                                "eval_surfaces_grid_batch",
                                &mut surf_out[(r_idx * mv + c) * dim..(r_idx * mv + c + 1) * dim],
                            )?;
                        }
                    }
                }
            }
            Ok(())
        },
    )?;

    Ok(out)
}
