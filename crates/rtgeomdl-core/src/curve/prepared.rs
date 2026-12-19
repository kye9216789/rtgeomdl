use super::NurbsCurve;
use crate::basis::Side;
use crate::bezier::{binomial, decompose_segments_into};
use crate::error::NurbsError;
use crate::homog::{lift_strided, rat_deriv_quotient_1d_unchecked};
use crate::simd::{eval_cubic_run_bs_d3, eval_cubic_run_rat_d3};

pub(crate) const PREPARED_MAX_DEGREE: usize = 32;

#[inline(always)]
fn fmadd(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

pub struct PreparedCurve {
    curve_fingerprint: u64,
    num_ctrlpts: usize,
    degree: usize,
    dim: usize,
    rational: bool,
    ncomp: usize,
    max_order: usize,
    dom_a: f64,
    dom_b: f64,
    u_starts: Vec<f64>,
    u_ends: Vec<f64>,
    inv_hs: Vec<f64>,
    order_offsets: Vec<usize>,
    seg_stride: usize,
    coeffs: Vec<f64>,
}

impl PreparedCurve {
    pub(crate) fn try_build(curve: &NurbsCurve, max_order: usize) -> Option<Self> {
        let p = curve.degree();
        if p > PREPARED_MAX_DEGREE || !curve.is_clamped() {
            return None;
        }
        let dim = curve.dim();
        let rational = curve.is_rational();
        let ncomp = dim + usize::from(rational);
        let k_max = max_order.min(p);
        let knots = curve.knots();

        let mut order_offsets = Vec::with_capacity(k_max + 2);
        let mut off = 0usize;
        for k in 0..=k_max {
            order_offsets.push(off);
            off += (p + 1 - k) * ncomp;
        }
        order_offsets.push(off);
        let seg_stride = off;

        let pk_owned: Vec<Vec<f64>>;
        let mut pw0_owned = Vec::new();
        let pw0: &[f64] = if k_max == 0 {
            pk_owned = Vec::new();
            match curve.weights() {
                None => curve.ctrlpts(),
                Some(weights) => {
                    pw0_owned.resize(curve.num_ctrlpts() * ncomp, 0.0);
                    lift_strided(curve.ctrlpts(), weights, dim, &mut pw0_owned).ok()?;
                    &pw0_owned
                }
            }
        } else {
            pk_owned = curve.deriv_ctrlpts(k_max, 0, curve.num_ctrlpts() - 1).ok()?;
            &pk_owned[0]
        };

        let mut raw_segs = Vec::new();
        let mut raw_bounds = Vec::new();
        let raw_count =
            decompose_segments_into(pw0, ncomp, knots, p, &mut raw_segs, &mut raw_bounds);
        if raw_count == 0 {
            return None;
        }

        let mut u_starts = Vec::with_capacity(raw_count);
        let mut u_ends = Vec::with_capacity(raw_count);
        let mut inv_hs = Vec::with_capacity(raw_count);
        let mut valid_indices = Vec::with_capacity(raw_count);
        for (s_idx, &(u0, u1)) in raw_bounds.iter().enumerate() {
            let h = u1 - u0;
            if h > 0.0 && h.is_finite() {
                u_starts.push(u0);
                u_ends.push(u1);
                inv_hs.push(1.0 / h);
                valid_indices.push(s_idx);
            }
        }
        let n_seg = u_starts.len();
        if n_seg == 0 {
            return None;
        }

        let mut coeffs = vec![0.0_f64; n_seg * seg_stride];
        let raw_seg_len0 = (p + 1) * ncomp;
        for (out_s, &raw_s) in valid_indices.iter().enumerate() {
            let src_base = raw_s * raw_seg_len0;
            let dst_base = out_s * seg_stride;
            for i in 0..=p {
                let b_coeff = binomial(p, i);
                let src_i = src_base + i * ncomp;
                let dst_i = dst_base + i * ncomp;
                for c in 0..ncomp {
                    coeffs[dst_i + c] = b_coeff * raw_segs[src_i + c];
                }
            }
        }

        for k in 1..=k_max {
            let deg_k = p - k;
            let knots_k = &knots[k..knots.len() - k];
            let ord_off = order_offsets[k];
            if deg_k == 0 {
                let mut out_s = 0usize;
                for i in 0..(knots_k.len() - 1) {
                    let h = knots_k[i + 1] - knots_k[i];
                    if h <= 0.0 || !h.is_finite() {
                        continue;
                    }
                    if out_s >= n_seg {
                        return None;
                    }
                    let src = i * ncomp;
                    let dst = out_s * seg_stride + ord_off;
                    coeffs[dst..dst + ncomp].copy_from_slice(&pk_owned[k][src..src + ncomp]);
                    out_s += 1;
                }
                if out_s != n_seg {
                    return None;
                }
                continue;
            }
            raw_segs.clear();
            raw_bounds.clear();
            decompose_segments_into(
                &pk_owned[k],
                ncomp,
                knots_k,
                deg_k,
                &mut raw_segs,
                &mut raw_bounds,
            );
            let raw_seg_len_k = (deg_k + 1) * ncomp;
            let mut out_s = 0usize;
            for (raw_s, &(u0, u1)) in raw_bounds.iter().enumerate() {
                let h = u1 - u0;
                if h <= 0.0 || !h.is_finite() {
                    continue;
                }
                if out_s >= n_seg {
                    return None;
                }
                let src_base = raw_s * raw_seg_len_k;
                let dst_base = out_s * seg_stride + ord_off;
                for i in 0..=deg_k {
                    let b_coeff = binomial(deg_k, i);
                    let src_i = src_base + i * ncomp;
                    let dst_i = dst_base + i * ncomp;
                    for c in 0..ncomp {
                        coeffs[dst_i + c] = b_coeff * raw_segs[src_i + c];
                    }
                }
                out_s += 1;
            }
            if out_s != n_seg {
                return None;
            }
        }

        let (dom_a, dom_b) = curve.domain();
        Some(Self {
            curve_fingerprint: curve.fingerprint(),
            num_ctrlpts: curve.num_ctrlpts(),
            degree: p,
            dim,
            rational,
            ncomp,
            max_order: k_max,
            dom_a,
            dom_b,
            u_starts,
            u_ends,
            inv_hs,
            order_offsets,
            seg_stride,
            coeffs,
        })
    }

    #[inline]
    pub(super) fn validate_curve(&self, curve: &NurbsCurve) -> Result<(), NurbsError> {
        if self.curve_fingerprint == curve.fingerprint()
            && self.degree == curve.degree()
            && self.dim == curve.dim()
            && self.rational == curve.is_rational()
            && self.num_ctrlpts == curve.num_ctrlpts()
        {
            Ok(())
        } else {
            Err(NurbsError::InvalidParameters {
                reason: "PreparedCurve does not belong to the target NurbsCurve",
            })
        }
    }

    #[inline]
    pub(crate) fn num_segments(&self) -> usize {
        self.u_starts.len()
    }

    #[inline]
    pub fn max_order(&self) -> usize {
        self.max_order
    }

    #[inline]
    pub(crate) fn segment_bounds(&self, seg: usize) -> (f64, f64) {
        (self.u_starts[seg], self.u_ends[seg])
    }

    #[inline]
    pub(crate) fn locate_segment(
        &self,
        u: f64,
        side: Side,
        hint: &mut usize,
    ) -> Result<(usize, f64), NurbsError> {
        if !(u >= self.dom_a && u <= self.dom_b) {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: self.dom_a,
                end: self.dom_b,
            });
        }
        let n_seg = self.u_starts.len();
        let last = n_seg - 1;
        match side {
            Side::Right => {
                if u == self.dom_b {
                    *hint = last;
                    return Ok((last, 1.0));
                }
                let h = (*hint).min(last);
                let seg = if u >= self.u_starts[h] && u < self.u_ends[h] {
                    h
                } else if h < last && u >= self.u_starts[h + 1] && u < self.u_ends[h + 1] {
                    h + 1
                } else {
                    self.u_ends.partition_point(|&e| e <= u).min(last)
                };
                *hint = seg;
                let t = if u == self.u_starts[seg] {
                    0.0
                } else {
                    ((u - self.u_starts[seg]) * self.inv_hs[seg]).clamp(0.0, 1.0)
                };
                Ok((seg, t))
            }
            Side::Left => {
                if u == self.dom_a {
                    *hint = 0;
                    return Ok((0, 0.0));
                }
                let h = (*hint).min(last);
                let seg = if u > self.u_starts[h] && u <= self.u_ends[h] {
                    h
                } else if h > 0 && u > self.u_starts[h - 1] && u <= self.u_ends[h - 1] {
                    h - 1
                } else {
                    self.u_ends.partition_point(|&e| e < u).min(last)
                };
                *hint = seg;
                let t = if u == self.u_ends[seg] {
                    1.0
                } else {
                    ((u - self.u_starts[seg]) * self.inv_hs[seg]).clamp(0.0, 1.0)
                };
                Ok((seg, t))
            }
        }
    }

    #[inline]
    pub(crate) fn eval_in_segment_into(
        &self,
        seg: usize,
        u: f64,
        t: f64,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let c0 = &self.coeffs[seg * self.seg_stride..];
        let s = 1.0 - t;

        match (self.degree, self.rational, self.dim) {
            (3, false, 3) => {
                let s2 = s * s;
                let t2 = t * t;
                let (b0, b1, b2, b3) = (s2 * s, s2 * t, s * t2, t2 * t);
                out[0] = fmadd(b3, c0[9], fmadd(b2, c0[6], fmadd(b1, c0[3], b0 * c0[0])));
                out[1] = fmadd(b3, c0[10], fmadd(b2, c0[7], fmadd(b1, c0[4], b0 * c0[1])));
                out[2] = fmadd(b3, c0[11], fmadd(b2, c0[8], fmadd(b1, c0[5], b0 * c0[2])));
                Ok(())
            }
            (3, true, 3) => {
                let s2 = s * s;
                let t2 = t * t;
                let (b0, b1, b2, b3) = (s2 * s, s2 * t, s * t2, t2 * t);
                let x = fmadd(b3, c0[12], fmadd(b2, c0[8], fmadd(b1, c0[4], b0 * c0[0])));
                let y = fmadd(b3, c0[13], fmadd(b2, c0[9], fmadd(b1, c0[5], b0 * c0[1])));
                let z = fmadd(b3, c0[14], fmadd(b2, c0[10], fmadd(b1, c0[6], b0 * c0[2])));
                let w = fmadd(b3, c0[15], fmadd(b2, c0[11], fmadd(b1, c0[7], b0 * c0[3])));
                if !w.is_finite() || w == 0.0 {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                }
                let inv_w = 1.0 / w;
                out[0] = x * inv_w;
                out[1] = y * inv_w;
                out[2] = z * inv_w;
                Ok(())
            }
            (3, false, 2) => {
                let s2 = s * s;
                let t2 = t * t;
                let (b0, b1, b2, b3) = (s2 * s, s2 * t, s * t2, t2 * t);
                out[0] = fmadd(b3, c0[6], fmadd(b2, c0[4], fmadd(b1, c0[2], b0 * c0[0])));
                out[1] = fmadd(b3, c0[7], fmadd(b2, c0[5], fmadd(b1, c0[3], b0 * c0[1])));
                Ok(())
            }
            (3, true, 2) => {
                let s2 = s * s;
                let t2 = t * t;
                let (b0, b1, b2, b3) = (s2 * s, s2 * t, s * t2, t2 * t);
                let x = fmadd(b3, c0[9], fmadd(b2, c0[6], fmadd(b1, c0[3], b0 * c0[0])));
                let y = fmadd(b3, c0[10], fmadd(b2, c0[7], fmadd(b1, c0[4], b0 * c0[1])));
                let w = fmadd(b3, c0[11], fmadd(b2, c0[8], fmadd(b1, c0[5], b0 * c0[2])));
                if !w.is_finite() || w == 0.0 {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                }
                let inv_w = 1.0 / w;
                out[0] = x * inv_w;
                out[1] = y * inv_w;
                Ok(())
            }
            (2, false, 3) => {
                let (b0, b1, b2) = (s * s, s * t, t * t);
                out[0] = fmadd(b2, c0[6], fmadd(b1, c0[3], b0 * c0[0]));
                out[1] = fmadd(b2, c0[7], fmadd(b1, c0[4], b0 * c0[1]));
                out[2] = fmadd(b2, c0[8], fmadd(b1, c0[5], b0 * c0[2]));
                Ok(())
            }
            (2, true, 3) => {
                let (b0, b1, b2) = (s * s, s * t, t * t);
                let x = fmadd(b2, c0[8], fmadd(b1, c0[4], b0 * c0[0]));
                let y = fmadd(b2, c0[9], fmadd(b1, c0[5], b0 * c0[1]));
                let z = fmadd(b2, c0[10], fmadd(b1, c0[6], b0 * c0[2]));
                let w = fmadd(b2, c0[11], fmadd(b1, c0[7], b0 * c0[3]));
                if !w.is_finite() || w == 0.0 {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                }
                let inv_w = 1.0 / w;
                out[0] = x * inv_w;
                out[1] = y * inv_w;
                out[2] = z * inv_w;
                Ok(())
            }
            (2, true, 2) => {
                let (b0, b1, b2) = (s * s, s * t, t * t);
                let x = fmadd(b2, c0[6], fmadd(b1, c0[3], b0 * c0[0]));
                let y = fmadd(b2, c0[7], fmadd(b1, c0[4], b0 * c0[1]));
                let w = fmadd(b2, c0[8], fmadd(b1, c0[5], b0 * c0[2]));
                if !w.is_finite() || w == 0.0 {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                }
                let inv_w = 1.0 / w;
                out[0] = x * inv_w;
                out[1] = y * inv_w;
                Ok(())
            }
            _ => {
                let p = self.degree;
                let mut t_pow = [0.0_f64; PREPARED_MAX_DEGREE + 1];
                let mut s_pow = [0.0_f64; PREPARED_MAX_DEGREE + 1];
                fill_st_powers(p, s, t, &mut s_pow, &mut t_pow);
                if !self.rational {
                    contract_prescaled_bernstein(p, self.dim, c0, &s_pow, &t_pow, out);
                    Ok(())
                } else {
                    let dim = self.dim;
                    let mut w_sum = 0.0;
                    out.fill(0.0);
                    for i in 0..=p {
                        let w_b = s_pow[p - i] * t_pow[i];
                        let base = i * self.ncomp;
                        for d in 0..dim {
                            out[d] = fmadd(w_b, c0[base + d], out[d]);
                        }
                        w_sum = fmadd(w_b, c0[base + dim], w_sum);
                    }
                    if !w_sum.is_finite() || w_sum == 0.0 {
                        return Err(NurbsError::ZeroRationalDenominator { u });
                    }
                    let inv_w = 1.0 / w_sum;
                    for v in out.iter_mut() {
                        *v *= inv_w;
                    }
                    Ok(())
                }
            }
        }
    }

    fn eval_segment_run(
        &self,
        seg: usize,
        us: &[f64],
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let u_start = self.u_starts[seg];
        let inv_h = self.inv_hs[seg];
        let c_slice = &self.coeffs[seg * self.seg_stride..];

        match (self.degree, self.rational, self.dim) {
            (3, false, 3) => {
                let c: [f64; 12] = c_slice[..12].try_into().unwrap();
                eval_cubic_run_bs_d3(u_start, inv_h, &c, us, out);
                Ok(())
            }
            (3, true, 3) => {
                let c: [f64; 16] = c_slice[..16].try_into().unwrap();
                eval_cubic_run_rat_d3(u_start, inv_h, &c, us, out)
            }
            (3, false, 2) => {
                let c: [f64; 8] = c_slice[..8].try_into().unwrap();
                let mut u_chunks = us.chunks_exact(4);
                let mut o_chunks = out.chunks_exact_mut(8);
                for (uc, oc) in (&mut u_chunks).zip(&mut o_chunks) {
                    let mut x = [0.0_f64; 4];
                    let mut y = [0.0_f64; 4];
                    for l in 0..4 {
                        let t = ((uc[l] - u_start) * inv_h).clamp(0.0, 1.0);
                        let s = 1.0 - t;
                        let s2 = s * s;
                        let t2 = t * t;
                        let (b0, b1, b2, b3) = (s2 * s, s2 * t, s * t2, t2 * t);
                        x[l] = fmadd(b3, c[6], fmadd(b2, c[4], fmadd(b1, c[2], b0 * c[0])));
                        y[l] = fmadd(b3, c[7], fmadd(b2, c[5], fmadd(b1, c[3], b0 * c[1])));
                    }
                    for l in 0..4 {
                        oc[2 * l] = x[l];
                        oc[2 * l + 1] = y[l];
                    }
                }
                for (&u, slot) in u_chunks
                    .remainder()
                    .iter()
                    .zip(o_chunks.into_remainder().chunks_exact_mut(2))
                {
                    let t = ((u - u_start) * inv_h).clamp(0.0, 1.0);
                    self.eval_in_segment_into(seg, u, t, slot)?;
                }
                Ok(())
            }
            (3, true, 2) => {
                let c: [f64; 12] = c_slice[..12].try_into().unwrap();
                let mut u_chunks = us.chunks_exact(4);
                let mut o_chunks = out.chunks_exact_mut(8);
                for (uc, oc) in (&mut u_chunks).zip(&mut o_chunks) {
                    let mut x = [0.0_f64; 4];
                    let mut y = [0.0_f64; 4];
                    let mut w = [0.0_f64; 4];
                    for l in 0..4 {
                        let t = ((uc[l] - u_start) * inv_h).clamp(0.0, 1.0);
                        let s = 1.0 - t;
                        let s2 = s * s;
                        let t2 = t * t;
                        let (b0, b1, b2, b3) = (s2 * s, s2 * t, s * t2, t2 * t);
                        x[l] = fmadd(b3, c[9], fmadd(b2, c[6], fmadd(b1, c[3], b0 * c[0])));
                        y[l] = fmadd(b3, c[10], fmadd(b2, c[7], fmadd(b1, c[4], b0 * c[1])));
                        w[l] = fmadd(b3, c[11], fmadd(b2, c[8], fmadd(b1, c[5], b0 * c[2])));
                    }
                    let all_ok = w[0].is_finite()
                        && w[0] != 0.0
                        && w[1].is_finite()
                        && w[1] != 0.0
                        && w[2].is_finite()
                        && w[2] != 0.0
                        && w[3].is_finite()
                        && w[3] != 0.0;
                    if !all_ok {
                        for l in 0..4 {
                            if !w[l].is_finite() || w[l] == 0.0 {
                                return Err(NurbsError::ZeroRationalDenominator { u: uc[l] });
                            }
                        }
                    }
                    let mut inv_w = [0.0_f64; 4];
                    for l in 0..4 {
                        inv_w[l] = 1.0 / w[l];
                    }
                    for l in 0..4 {
                        let iw = inv_w[l];
                        oc[2 * l] = x[l] * iw;
                        oc[2 * l + 1] = y[l] * iw;
                    }
                }
                for (&u, slot) in u_chunks
                    .remainder()
                    .iter()
                    .zip(o_chunks.into_remainder().chunks_exact_mut(2))
                {
                    let t = ((u - u_start) * inv_h).clamp(0.0, 1.0);
                    self.eval_in_segment_into(seg, u, t, slot)?;
                }
                Ok(())
            }
            (2, false, 3) => {
                let c: [f64; 9] = c_slice[..9].try_into().unwrap();
                let mut u_chunks = us.chunks_exact(4);
                let mut o_chunks = out.chunks_exact_mut(12);
                for (uc, oc) in (&mut u_chunks).zip(&mut o_chunks) {
                    let mut x = [0.0_f64; 4];
                    let mut y = [0.0_f64; 4];
                    let mut z = [0.0_f64; 4];
                    for l in 0..4 {
                        let t = ((uc[l] - u_start) * inv_h).clamp(0.0, 1.0);
                        let s = 1.0 - t;
                        let (b0, b1, b2) = (s * s, s * t, t * t);
                        x[l] = fmadd(b2, c[6], fmadd(b1, c[3], b0 * c[0]));
                        y[l] = fmadd(b2, c[7], fmadd(b1, c[4], b0 * c[1]));
                        z[l] = fmadd(b2, c[8], fmadd(b1, c[5], b0 * c[2]));
                    }
                    for l in 0..4 {
                        oc[3 * l] = x[l];
                        oc[3 * l + 1] = y[l];
                        oc[3 * l + 2] = z[l];
                    }
                }
                for (&u, slot) in u_chunks
                    .remainder()
                    .iter()
                    .zip(o_chunks.into_remainder().chunks_exact_mut(3))
                {
                    let t = ((u - u_start) * inv_h).clamp(0.0, 1.0);
                    self.eval_in_segment_into(seg, u, t, slot)?;
                }
                Ok(())
            }
            (2, true, 3) => {
                let c: [f64; 12] = c_slice[..12].try_into().unwrap();
                let mut u_chunks = us.chunks_exact(4);
                let mut o_chunks = out.chunks_exact_mut(12);
                for (uc, oc) in (&mut u_chunks).zip(&mut o_chunks) {
                    let mut x = [0.0_f64; 4];
                    let mut y = [0.0_f64; 4];
                    let mut z = [0.0_f64; 4];
                    let mut w = [0.0_f64; 4];
                    for l in 0..4 {
                        let t = ((uc[l] - u_start) * inv_h).clamp(0.0, 1.0);
                        let s = 1.0 - t;
                        let (b0, b1, b2) = (s * s, s * t, t * t);
                        x[l] = fmadd(b2, c[8], fmadd(b1, c[4], b0 * c[0]));
                        y[l] = fmadd(b2, c[9], fmadd(b1, c[5], b0 * c[1]));
                        z[l] = fmadd(b2, c[10], fmadd(b1, c[6], b0 * c[2]));
                        w[l] = fmadd(b2, c[11], fmadd(b1, c[7], b0 * c[3]));
                    }
                    let all_ok = w[0].is_finite()
                        && w[0] != 0.0
                        && w[1].is_finite()
                        && w[1] != 0.0
                        && w[2].is_finite()
                        && w[2] != 0.0
                        && w[3].is_finite()
                        && w[3] != 0.0;
                    if !all_ok {
                        for l in 0..4 {
                            if !w[l].is_finite() || w[l] == 0.0 {
                                return Err(NurbsError::ZeroRationalDenominator { u: uc[l] });
                            }
                        }
                    }
                    let mut inv_w = [0.0_f64; 4];
                    for l in 0..4 {
                        inv_w[l] = 1.0 / w[l];
                    }
                    for l in 0..4 {
                        let iw = inv_w[l];
                        oc[3 * l] = x[l] * iw;
                        oc[3 * l + 1] = y[l] * iw;
                        oc[3 * l + 2] = z[l] * iw;
                    }
                }
                for (&u, slot) in u_chunks
                    .remainder()
                    .iter()
                    .zip(o_chunks.into_remainder().chunks_exact_mut(3))
                {
                    let t = ((u - u_start) * inv_h).clamp(0.0, 1.0);
                    self.eval_in_segment_into(seg, u, t, slot)?;
                }
                Ok(())
            }
            (2, true, 2) => {
                let c: [f64; 9] = c_slice[..9].try_into().unwrap();
                let mut u_chunks = us.chunks_exact(4);
                let mut o_chunks = out.chunks_exact_mut(8);
                for (uc, oc) in (&mut u_chunks).zip(&mut o_chunks) {
                    let mut x = [0.0_f64; 4];
                    let mut y = [0.0_f64; 4];
                    let mut w = [0.0_f64; 4];
                    for l in 0..4 {
                        let t = ((uc[l] - u_start) * inv_h).clamp(0.0, 1.0);
                        let s = 1.0 - t;
                        let (b0, b1, b2) = (s * s, s * t, t * t);
                        x[l] = fmadd(b2, c[6], fmadd(b1, c[3], b0 * c[0]));
                        y[l] = fmadd(b2, c[7], fmadd(b1, c[4], b0 * c[1]));
                        w[l] = fmadd(b2, c[8], fmadd(b1, c[5], b0 * c[2]));
                    }
                    let all_ok = w[0].is_finite()
                        && w[0] != 0.0
                        && w[1].is_finite()
                        && w[1] != 0.0
                        && w[2].is_finite()
                        && w[2] != 0.0
                        && w[3].is_finite()
                        && w[3] != 0.0;
                    if !all_ok {
                        for l in 0..4 {
                            if !w[l].is_finite() || w[l] == 0.0 {
                                return Err(NurbsError::ZeroRationalDenominator { u: uc[l] });
                            }
                        }
                    }
                    let mut inv_w = [0.0_f64; 4];
                    for l in 0..4 {
                        inv_w[l] = 1.0 / w[l];
                    }
                    for l in 0..4 {
                        let iw = inv_w[l];
                        oc[2 * l] = x[l] * iw;
                        oc[2 * l + 1] = y[l] * iw;
                    }
                }
                for (&u, slot) in u_chunks
                    .remainder()
                    .iter()
                    .zip(o_chunks.into_remainder().chunks_exact_mut(2))
                {
                    let t = ((u - u_start) * inv_h).clamp(0.0, 1.0);
                    self.eval_in_segment_into(seg, u, t, slot)?;
                }
                Ok(())
            }
            _ => {
                for (&u, slot) in us.iter().zip(out.chunks_exact_mut(self.dim)) {
                    let t = ((u - u_start) * inv_h).clamp(0.0, 1.0);
                    self.eval_in_segment_into(seg, u, t, slot)?;
                }
                Ok(())
            }
        }
    }

    pub(crate) fn eval_chunk(&self, params: &[f64], out: &mut [f64]) -> Result<(), NurbsError> {
        let n = params.len();
        let dim = self.dim;
        let mut hint = 0usize;
        let mut idx = 0usize;
        while idx < n {
            let u0 = params[idx];
            let (seg, t0) = self.locate_segment(u0, Side::Right, &mut hint)?;
            if u0 == self.dom_b {
                self.eval_in_segment_into(seg, u0, t0, &mut out[idx * dim..(idx + 1) * dim])?;
                idx += 1;
                continue;
            }
            let seg_a = self.u_starts[seg];
            let seg_b = self.u_ends[seg];
            let mut end = idx + 1;
            while end < n {
                let uk = params[end];
                if uk >= seg_a && uk < seg_b {
                    end += 1;
                } else {
                    break;
                }
            }
            self.eval_segment_run(seg, &params[idx..end], &mut out[idx * dim..end * dim])?;
            idx = end;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn eval_ders_side_into(
        &self,
        u: f64,
        order: usize,
        side: Side,
        out: &mut [f64],
        hint: &mut usize,
    ) -> Result<(), NurbsError> {
        let (seg, t) = self.locate_segment(u, side, hint)?;
        self.eval_ders_in_segment_into(seg, u, t, order, out)
    }

    #[inline]
    pub(crate) fn eval_ders_in_segment_into(
        &self,
        seg: usize,
        u: f64,
        t: f64,
        order: usize,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let p = self.degree;
        let s = 1.0 - t;
        let seg_base = seg * self.seg_stride;
        if p <= 3 {
            let s2 = s * s;
            let t2 = t * t;
            let s_pow = [1.0, s, s2, s2 * s];
            let t_pow = [1.0, t, t2, t2 * t];
            self.eval_ders_with_powers(seg_base, u, order, &s_pow, &t_pow, out)
        } else if p <= 7 {
            let mut s_pow = [0.0_f64; 8];
            let mut t_pow = [0.0_f64; 8];
            fill_st_powers(p, s, t, &mut s_pow, &mut t_pow);
            self.eval_ders_with_powers(seg_base, u, order, &s_pow, &t_pow, out)
        } else {
            let mut s_pow = [0.0_f64; PREPARED_MAX_DEGREE + 1];
            let mut t_pow = [0.0_f64; PREPARED_MAX_DEGREE + 1];
            fill_st_powers(p, s, t, &mut s_pow, &mut t_pow);
            self.eval_ders_with_powers(seg_base, u, order, &s_pow, &t_pow, out)
        }
    }

    #[inline]
    fn eval_ders_with_powers(
        &self,
        seg_base: usize,
        u: f64,
        order: usize,
        s_pow: &[f64],
        t_pow: &[f64],
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let p = self.degree;
        let dim = self.dim;
        let du = order.min(p).min(self.max_order);

        if !self.rational {
            for k in 0..=du {
                let deg_k = p - k;
                let ck = &self.coeffs[seg_base + self.order_offsets[k]..];
                let row = &mut out[k * dim..(k + 1) * dim];
                contract_prescaled_bernstein(deg_k, dim, ck, s_pow, t_pow, row);
            }
            if order > du {
                out[(du + 1) * dim..].fill(0.0);
            }
            Ok(())
        } else {
            let rows = order + 1;
            let expected = rows * dim;
            if rows <= 5 && expected <= 20 {
                let mut ad_buf = [0.0_f64; 20];
                let mut wd_buf = [0.0_f64; 5];
                let ad = &mut ad_buf[..expected];
                let wd = &mut wd_buf[..rows];
                self.eval_homog_ders(seg_base, du, s_pow, t_pow, ad, wd);
                rat_deriv_quotient_1d_unchecked(ad, wd, dim, order, u, out)
            } else {
                let mut ad = vec![0.0_f64; expected];
                let mut wd = vec![0.0_f64; rows];
                self.eval_homog_ders(seg_base, du, s_pow, t_pow, &mut ad, &mut wd);
                rat_deriv_quotient_1d_unchecked(&ad, &wd, dim, order, u, out)
            }
        }
    }

    #[inline]
    fn eval_homog_ders(
        &self,
        seg_base: usize,
        du: usize,
        s_pow: &[f64],
        t_pow: &[f64],
        ad: &mut [f64],
        wd: &mut [f64],
    ) {
        let p = self.degree;
        let dim = self.dim;
        let ncomp = self.ncomp;
        for k in 0..=du {
            let deg_k = p - k;
            let ck = &self.coeffs[seg_base + self.order_offsets[k]..];
            let ad_row = &mut ad[k * dim..(k + 1) * dim];
            match (deg_k, dim) {
                (3, 3) => {
                    let b0 = s_pow[3];
                    let b1 = s_pow[2] * t_pow[1];
                    let b2 = s_pow[1] * t_pow[2];
                    let b3 = t_pow[3];
                    ad_row[0] = fmadd(b3, ck[12], fmadd(b2, ck[8], fmadd(b1, ck[4], b0 * ck[0])));
                    ad_row[1] = fmadd(b3, ck[13], fmadd(b2, ck[9], fmadd(b1, ck[5], b0 * ck[1])));
                    ad_row[2] = fmadd(b3, ck[14], fmadd(b2, ck[10], fmadd(b1, ck[6], b0 * ck[2])));
                    wd[k] = fmadd(b3, ck[15], fmadd(b2, ck[11], fmadd(b1, ck[7], b0 * ck[3])));
                }
                (2, 3) => {
                    let b0 = s_pow[2];
                    let b1 = s_pow[1] * t_pow[1];
                    let b2 = t_pow[2];
                    ad_row[0] = fmadd(b2, ck[8], fmadd(b1, ck[4], b0 * ck[0]));
                    ad_row[1] = fmadd(b2, ck[9], fmadd(b1, ck[5], b0 * ck[1]));
                    ad_row[2] = fmadd(b2, ck[10], fmadd(b1, ck[6], b0 * ck[2]));
                    wd[k] = fmadd(b2, ck[11], fmadd(b1, ck[7], b0 * ck[3]));
                }
                (1, 3) => {
                    let b0 = s_pow[1];
                    let b1 = t_pow[1];
                    ad_row[0] = fmadd(b1, ck[4], b0 * ck[0]);
                    ad_row[1] = fmadd(b1, ck[5], b0 * ck[1]);
                    ad_row[2] = fmadd(b1, ck[6], b0 * ck[2]);
                    wd[k] = fmadd(b1, ck[7], b0 * ck[3]);
                }
                (0, 3) => {
                    ad_row[0] = ck[0];
                    ad_row[1] = ck[1];
                    ad_row[2] = ck[2];
                    wd[k] = ck[3];
                }
                (3, 2) => {
                    let b0 = s_pow[3];
                    let b1 = s_pow[2] * t_pow[1];
                    let b2 = s_pow[1] * t_pow[2];
                    let b3 = t_pow[3];
                    ad_row[0] = fmadd(b3, ck[9], fmadd(b2, ck[6], fmadd(b1, ck[3], b0 * ck[0])));
                    ad_row[1] = fmadd(b3, ck[10], fmadd(b2, ck[7], fmadd(b1, ck[4], b0 * ck[1])));
                    wd[k] = fmadd(b3, ck[11], fmadd(b2, ck[8], fmadd(b1, ck[5], b0 * ck[2])));
                }
                (2, 2) => {
                    let b0 = s_pow[2];
                    let b1 = s_pow[1] * t_pow[1];
                    let b2 = t_pow[2];
                    ad_row[0] = fmadd(b2, ck[6], fmadd(b1, ck[3], b0 * ck[0]));
                    ad_row[1] = fmadd(b2, ck[7], fmadd(b1, ck[4], b0 * ck[1]));
                    wd[k] = fmadd(b2, ck[8], fmadd(b1, ck[5], b0 * ck[2]));
                }
                (1, 2) => {
                    let b0 = s_pow[1];
                    let b1 = t_pow[1];
                    ad_row[0] = fmadd(b1, ck[3], b0 * ck[0]);
                    ad_row[1] = fmadd(b1, ck[4], b0 * ck[1]);
                    wd[k] = fmadd(b1, ck[5], b0 * ck[2]);
                }
                (0, 2) => {
                    ad_row[0] = ck[0];
                    ad_row[1] = ck[1];
                    wd[k] = ck[2];
                }
                _ => {
                    ad_row.fill(0.0);
                    let mut w_k = 0.0;
                    for i in 0..=deg_k {
                        let w_b = s_pow[deg_k - i] * t_pow[i];
                        let base = i * ncomp;
                        for d in 0..dim {
                            ad_row[d] = fmadd(w_b, ck[base + d], ad_row[d]);
                        }
                        w_k = fmadd(w_b, ck[base + dim], w_k);
                    }
                    wd[k] = w_k;
                }
            }
        }
    }

    pub(crate) fn eval_ders_chunk(
        &self,
        params: &[f64],
        order: usize,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let stride = (order + 1) * self.dim;
        let n = params.len();
        let mut hint = 0usize;
        let mut idx = 0usize;
        while idx < n {
            let u0 = params[idx];
            let (seg, t0) = self.locate_segment(u0, Side::Right, &mut hint)?;
            if u0 == self.dom_b {
                self.eval_ders_in_segment_into(
                    seg,
                    u0,
                    t0,
                    order,
                    &mut out[idx * stride..(idx + 1) * stride],
                )?;
                idx += 1;
                continue;
            }
            let seg_a = self.u_starts[seg];
            let seg_b = self.u_ends[seg];
            let inv_h = self.inv_hs[seg];
            let mut end = idx + 1;
            while end < n {
                let uk = params[end];
                if uk >= seg_a && uk < seg_b {
                    end += 1;
                } else {
                    break;
                }
            }
            for (&u, sample_out) in params[idx..end]
                .iter()
                .zip(out[idx * stride..end * stride].chunks_exact_mut(stride))
            {
                let t = ((u - seg_a) * inv_h).clamp(0.0, 1.0);
                self.eval_ders_in_segment_into(seg, u, t, order, sample_out)?;
            }
            idx = end;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn speed_in_segment(&self, seg: usize, u: f64) -> Result<f64, NurbsError> {
        let t = ((u - self.u_starts[seg]) * self.inv_hs[seg]).clamp(0.0, 1.0);
        let s = 1.0 - t;
        let seg_base = seg * self.seg_stride;
        let dim = self.dim;

        if !self.rational {
            let deg_1 = self.degree - 1;
            let c1 = &self.coeffs[seg_base + self.order_offsets[1]..];
            let eval_v = |v_out: &mut [f64]| {
                if deg_1 <= 3 {
                    let s2 = s * s;
                    let t2 = t * t;
                    let s_pow = [1.0, s, s2, s2 * s];
                    let t_pow = [1.0, t, t2, t2 * t];
                    contract_prescaled_bernstein(deg_1, dim, c1, &s_pow, &t_pow, v_out);
                } else if deg_1 <= 7 {
                    let mut s_pow = [0.0_f64; 8];
                    let mut t_pow = [0.0_f64; 8];
                    fill_st_powers(deg_1, s, t, &mut s_pow, &mut t_pow);
                    contract_prescaled_bernstein(deg_1, dim, c1, &s_pow, &t_pow, v_out);
                } else {
                    let mut s_pow = [0.0_f64; PREPARED_MAX_DEGREE + 1];
                    let mut t_pow = [0.0_f64; PREPARED_MAX_DEGREE + 1];
                    fill_st_powers(deg_1, s, t, &mut s_pow, &mut t_pow);
                    contract_prescaled_bernstein(deg_1, dim, c1, &s_pow, &t_pow, v_out);
                }
            };
            if dim <= 4 {
                let mut v = [0.0_f64; 4];
                eval_v(&mut v[..dim]);
                let mut sq = 0.0;
                for &x in &v[..dim] {
                    sq = fmadd(x, x, sq);
                }
                Ok(sq.sqrt())
            } else {
                let mut v = vec![0.0_f64; dim];
                eval_v(&mut v);
                let sq: f64 = v.iter().map(|&x| x * x).sum();
                Ok(sq.sqrt())
            }
        } else if dim <= 4 {
            let mut out = [0.0_f64; 8];
            self.eval_ders_in_segment_into(seg, u, t, 1, &mut out[..2 * dim])?;
            let mut sq = 0.0;
            for &x in &out[dim..2 * dim] {
                sq = fmadd(x, x, sq);
            }
            Ok(sq.sqrt())
        } else {
            let mut out = vec![0.0_f64; 2 * dim];
            self.eval_ders_in_segment_into(seg, u, t, 1, &mut out)?;
            let sq: f64 = out[dim..2 * dim].iter().map(|&x| x * x).sum();
            Ok(sq.sqrt())
        }
    }

    #[inline]
    pub(crate) fn speeds_in_segment_15(
        &self,
        seg: usize,
        nodes: &[f64; 15],
        speeds: &mut [f64; 15],
    ) -> Result<(), NurbsError> {
        let u_start = self.u_starts[seg];
        let inv_h = self.inv_hs[seg];
        let seg_base = seg * self.seg_stride;
        match (self.degree, self.rational, self.dim) {
            (3, true, 3) => {
                let c0: [f64; 16] = self.coeffs[seg_base..seg_base + 16].try_into().unwrap();
                let off1 = seg_base + self.order_offsets[1];
                let c1: [f64; 12] = self.coeffs[off1..off1 + 12].try_into().unwrap();
                let mut w0 = [0.0_f64; 15];
                let mut ax0 = [0.0_f64; 15];
                let mut ay0 = [0.0_f64; 15];
                let mut az0 = [0.0_f64; 15];
                let mut w1 = [0.0_f64; 15];
                let mut ax1 = [0.0_f64; 15];
                let mut ay1 = [0.0_f64; 15];
                let mut az1 = [0.0_f64; 15];
                for i in 0..15 {
                    let t = ((nodes[i] - u_start) * inv_h).clamp(0.0, 1.0);
                    let s = 1.0 - t;
                    let s2 = s * s;
                    let t2 = t * t;
                    let (b0, b1, b2, b3) = (s2 * s, s2 * t, s * t2, t2 * t);
                    ax0[i] = fmadd(b3, c0[12], fmadd(b2, c0[8], fmadd(b1, c0[4], b0 * c0[0])));
                    ay0[i] = fmadd(b3, c0[13], fmadd(b2, c0[9], fmadd(b1, c0[5], b0 * c0[1])));
                    az0[i] = fmadd(b3, c0[14], fmadd(b2, c0[10], fmadd(b1, c0[6], b0 * c0[2])));
                    w0[i] = fmadd(b3, c0[15], fmadd(b2, c0[11], fmadd(b1, c0[7], b0 * c0[3])));
                    let q1 = s * t;
                    ax1[i] = fmadd(t2, c1[8], fmadd(q1, c1[4], s2 * c1[0]));
                    ay1[i] = fmadd(t2, c1[9], fmadd(q1, c1[5], s2 * c1[1]));
                    az1[i] = fmadd(t2, c1[10], fmadd(q1, c1[6], s2 * c1[2]));
                    w1[i] = fmadd(t2, c1[11], fmadd(q1, c1[7], s2 * c1[3]));
                }
                let mut all_ok = true;
                for &w in &w0 {
                    all_ok &= w.is_finite() && w != 0.0;
                }
                if !all_ok {
                    for i in 0..15 {
                        if !w0[i].is_finite() || w0[i] == 0.0 {
                            return Err(NurbsError::ZeroRationalDenominator { u: nodes[i] });
                        }
                    }
                }
                for i in 0..15 {
                    let iw = 1.0 / w0[i];
                    let dx = fmadd(-w1[i], ax0[i] * iw, ax1[i]) * iw;
                    let dy = fmadd(-w1[i], ay0[i] * iw, ay1[i]) * iw;
                    let dz = fmadd(-w1[i], az0[i] * iw, az1[i]) * iw;
                    speeds[i] = fmadd(dz, dz, fmadd(dy, dy, dx * dx)).sqrt();
                }
                Ok(())
            }
            (3, false, 3) => {
                let off1 = seg_base + self.order_offsets[1];
                let c1: [f64; 9] = self.coeffs[off1..off1 + 9].try_into().unwrap();
                for i in 0..15 {
                    let t = ((nodes[i] - u_start) * inv_h).clamp(0.0, 1.0);
                    let s = 1.0 - t;
                    let (b0, b1, b2) = (s * s, s * t, t * t);
                    let dx = fmadd(b2, c1[6], fmadd(b1, c1[3], b0 * c1[0]));
                    let dy = fmadd(b2, c1[7], fmadd(b1, c1[4], b0 * c1[1]));
                    let dz = fmadd(b2, c1[8], fmadd(b1, c1[5], b0 * c1[2]));
                    speeds[i] = fmadd(dz, dz, fmadd(dy, dy, dx * dx)).sqrt();
                }
                Ok(())
            }
            (2, true, 3) => {
                let c0: [f64; 12] = self.coeffs[seg_base..seg_base + 12].try_into().unwrap();
                let off1 = seg_base + self.order_offsets[1];
                let c1: [f64; 8] = self.coeffs[off1..off1 + 8].try_into().unwrap();
                let mut w0 = [0.0_f64; 15];
                let mut ax0 = [0.0_f64; 15];
                let mut ay0 = [0.0_f64; 15];
                let mut az0 = [0.0_f64; 15];
                let mut w1 = [0.0_f64; 15];
                let mut ax1 = [0.0_f64; 15];
                let mut ay1 = [0.0_f64; 15];
                let mut az1 = [0.0_f64; 15];
                for i in 0..15 {
                    let t = ((nodes[i] - u_start) * inv_h).clamp(0.0, 1.0);
                    let s = 1.0 - t;
                    let (b0, b1, b2) = (s * s, s * t, t * t);
                    ax0[i] = fmadd(b2, c0[8], fmadd(b1, c0[4], b0 * c0[0]));
                    ay0[i] = fmadd(b2, c0[9], fmadd(b1, c0[5], b0 * c0[1]));
                    az0[i] = fmadd(b2, c0[10], fmadd(b1, c0[6], b0 * c0[2]));
                    w0[i] = fmadd(b2, c0[11], fmadd(b1, c0[7], b0 * c0[3]));
                    ax1[i] = fmadd(t, c1[4], s * c1[0]);
                    ay1[i] = fmadd(t, c1[5], s * c1[1]);
                    az1[i] = fmadd(t, c1[6], s * c1[2]);
                    w1[i] = fmadd(t, c1[7], s * c1[3]);
                }
                let mut all_ok = true;
                for &w in &w0 {
                    all_ok &= w.is_finite() && w != 0.0;
                }
                if !all_ok {
                    for i in 0..15 {
                        if !w0[i].is_finite() || w0[i] == 0.0 {
                            return Err(NurbsError::ZeroRationalDenominator { u: nodes[i] });
                        }
                    }
                }
                for i in 0..15 {
                    let iw = 1.0 / w0[i];
                    let dx = fmadd(-w1[i], ax0[i] * iw, ax1[i]) * iw;
                    let dy = fmadd(-w1[i], ay0[i] * iw, ay1[i]) * iw;
                    let dz = fmadd(-w1[i], az0[i] * iw, az1[i]) * iw;
                    speeds[i] = fmadd(dz, dz, fmadd(dy, dy, dx * dx)).sqrt();
                }
                Ok(())
            }
            _ => {
                for i in 0..15 {
                    speeds[i] = self.speed_in_segment(seg, nodes[i])?;
                }
                Ok(())
            }
        }
    }
}

#[inline]
fn fill_st_powers(p: usize, s: f64, t: f64, s_pow: &mut [f64], t_pow: &mut [f64]) {
    s_pow[0] = 1.0;
    t_pow[0] = 1.0;
    for i in 1..=p {
        s_pow[i] = s_pow[i - 1] * s;
        t_pow[i] = t_pow[i - 1] * t;
    }
}

#[inline]
fn contract_prescaled_bernstein(
    deg: usize,
    dim: usize,
    coeffs: &[f64],
    s_pow: &[f64],
    t_pow: &[f64],
    out: &mut [f64],
) {
    match (deg, dim) {
        (3, 3) => {
            let b0 = s_pow[3];
            let b1 = s_pow[2] * t_pow[1];
            let b2 = s_pow[1] * t_pow[2];
            let b3 = t_pow[3];
            out[0] = fmadd(b3, coeffs[9], fmadd(b2, coeffs[6], fmadd(b1, coeffs[3], b0 * coeffs[0])));
            out[1] = fmadd(b3, coeffs[10], fmadd(b2, coeffs[7], fmadd(b1, coeffs[4], b0 * coeffs[1])));
            out[2] = fmadd(b3, coeffs[11], fmadd(b2, coeffs[8], fmadd(b1, coeffs[5], b0 * coeffs[2])));
        }
        (2, 3) => {
            let b0 = s_pow[2];
            let b1 = s_pow[1] * t_pow[1];
            let b2 = t_pow[2];
            out[0] = fmadd(b2, coeffs[6], fmadd(b1, coeffs[3], b0 * coeffs[0]));
            out[1] = fmadd(b2, coeffs[7], fmadd(b1, coeffs[4], b0 * coeffs[1]));
            out[2] = fmadd(b2, coeffs[8], fmadd(b1, coeffs[5], b0 * coeffs[2]));
        }
        (1, 3) => {
            let b0 = s_pow[1];
            let b1 = t_pow[1];
            out[0] = fmadd(b1, coeffs[3], b0 * coeffs[0]);
            out[1] = fmadd(b1, coeffs[4], b0 * coeffs[1]);
            out[2] = fmadd(b1, coeffs[5], b0 * coeffs[2]);
        }
        (0, 3) => {
            out[0] = coeffs[0];
            out[1] = coeffs[1];
            out[2] = coeffs[2];
        }
        (3, 2) => {
            let b0 = s_pow[3];
            let b1 = s_pow[2] * t_pow[1];
            let b2 = s_pow[1] * t_pow[2];
            let b3 = t_pow[3];
            out[0] = fmadd(b3, coeffs[6], fmadd(b2, coeffs[4], fmadd(b1, coeffs[2], b0 * coeffs[0])));
            out[1] = fmadd(b3, coeffs[7], fmadd(b2, coeffs[5], fmadd(b1, coeffs[3], b0 * coeffs[1])));
        }
        (2, 2) => {
            let b0 = s_pow[2];
            let b1 = s_pow[1] * t_pow[1];
            let b2 = t_pow[2];
            out[0] = fmadd(b2, coeffs[4], fmadd(b1, coeffs[2], b0 * coeffs[0]));
            out[1] = fmadd(b2, coeffs[5], fmadd(b1, coeffs[3], b0 * coeffs[1]));
        }
        (1, 2) => {
            let b0 = s_pow[1];
            let b1 = t_pow[1];
            out[0] = fmadd(b1, coeffs[2], b0 * coeffs[0]);
            out[1] = fmadd(b1, coeffs[3], b0 * coeffs[1]);
        }
        (0, 2) => {
            out[0] = coeffs[0];
            out[1] = coeffs[1];
        }
        _ => {
            out.fill(0.0);
            for i in 0..=deg {
                let w_b = s_pow[deg - i] * t_pow[i];
                let base = i * dim;
                for d in 0..dim {
                    out[d] = fmadd(w_b, coeffs[base + d], out[d]);
                }
            }
        }
    }
}
