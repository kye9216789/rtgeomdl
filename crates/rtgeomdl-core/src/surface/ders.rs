use super::{NurbsSurface, SurfaceDersScratch, STACK_DEGREE_LIMIT};
use crate::basis::{
    all_basis_funs_into, ders_basis_funs_into, ders_basis_funs_rescaled_with_scratch, div_pow_k,
    find_span_from_hint, find_span_side, needs_ders_rescale, DersBasisScratch, Side,
    MAX_SURFACE_DERIV_ORDER,
};
use crate::error::NurbsError;
use crate::homog::{lift_strided_scaled, pow2_max_scale, rat_deriv_quotient_2d_unchecked};
use crate::parallel::try_for_each_chunk_2;

const DERS_BASIS_OVERHEAD: usize = 48;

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
    for (r, &nu_val) in bu.iter().enumerate() {
        if nu_val == 0.0 {
            continue;
        }
        let row_base = (first_u + r) * nv + first_v;
        for (s, &nv_val) in bv.iter().enumerate() {
            if nv_val == 0.0 {
                continue;
            }
            let a = weights[row_base + s].abs();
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
fn patch_weight_scale(
    weights: &[f64],
    first_u: usize,
    first_v: usize,
    p1: usize,
    q1: usize,
    nv: usize,
) -> f64 {
    let mut w_min = f64::INFINITY;
    let mut w_max = 0.0_f64;
    for r in 0..p1 {
        let row_base = (first_u + r) * nv + first_v;
        for &w in &weights[row_base..row_base + q1] {
            let a = w.abs();
            if a < w_min {
                w_min = a;
            }
            if a > w_max {
                w_max = a;
            }
        }
    }
    if w_min >= 1e-30 && w_max <= 1e30 {
        1.0
    } else {
        pow2_max_scale(w_max)
    }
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
fn patch_shift_finite(
    ctrlpts: &[f64],
    first_u: usize,
    first_v: usize,
    p1: usize,
    q1: usize,
    nv: usize,
    dim: usize,
) -> bool {
    let base0 = (first_u * nv + first_v) * dim;
    let cp0 = &ctrlpts[base0..base0 + dim];
    for r in 0..p1 {
        let row_base = (first_u + r) * nv + first_v;
        for s in 0..q1 {
            let off = (row_base + s) * dim;
            let cp = &ctrlpts[off..off + dim];
            for d in 0..dim {
                if !(cp[d] - cp0[d]).is_finite() {
                    return false;
                }
            }
        }
    }
    true
}

#[inline]
fn patch_pts_equal(
    ctrlpts: &[f64],
    first_u: usize,
    first_v: usize,
    p1: usize,
    q1: usize,
    nv: usize,
    dim: usize,
) -> bool {
    let base0 = (first_u * nv + first_v) * dim;
    let cp0 = &ctrlpts[base0..base0 + dim];
    for r in 0..p1 {
        let row_base = (first_u + r) * nv + first_v;
        for s in 0..q1 {
            let off = (row_base + s) * dim;
            if &ctrlpts[off..off + dim] != cp0 {
                return false;
            }
        }
    }
    true
}

#[inline]
fn unscale_surface_ders(
    out: &mut [f64],
    dim: usize,
    order: usize,
    scale_hu: f64,
    scale_hv: f64,
) -> Result<(), NurbsError> {
    if scale_hu == 1.0 && scale_hv == 1.0 {
        return Ok(());
    }
    let rows = order + 1;
    for k in 0..=order {
        let max_l = order - k;
        for l in 0..=max_l {
            if k == 0 && l == 0 {
                continue;
            }
            let base = (k * rows + l) * dim;
            for d in 0..dim {
                let unscaled = div_pow_kl(out[base + d], scale_hu, k, scale_hv, l);
                if !unscaled.is_finite() {
                    return Err(NurbsError::NonFiniteValue {
                        context: "eval_ders",
                        index: base + d,
                        value: unscaled,
                    });
                }
                out[base + d] = unscaled;
            }
        }
    }
    Ok(())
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
fn scaled_diff_step(tmp: f64, k_hi: f64, k_lo: f64, p1_val: f64, p0_val: f64) -> f64 {
    let denom = k_hi - k_lo;
    if denom > 0.0 {
        let diff = p1_val - p0_val;
        if denom.is_finite() {
            let scale = tmp / denom;
            if scale.is_finite() {
                scale * diff
            } else {
                (tmp * diff) / denom
            }
        } else {
            let half_denom = 0.5 * k_hi - 0.5 * k_lo;
            if half_denom > 0.0 {
                (0.5 * tmp * diff) / half_denom
            } else {
                0.0
            }
        }
    } else {
        0.0
    }
}

fn zero_upper_triangle(out: &mut [f64], order: usize, dim: usize) {
    let rows = order + 1;
    for k in 1..=order {
        for l in (order + 1 - k)..=order {
            let dst = (k * rows + l) * dim;
            out[dst..dst + dim].fill(0.0);
        }
    }
}

impl NurbsSurface {
    #[inline]
    pub(super) fn ders_stride(&self, order: usize) -> Result<usize, NurbsError> {
        if order > MAX_SURFACE_DERIV_ORDER {
            return Err(NurbsError::InvalidRange {
                reason: "surface derivative order exceeds maximum supported order (256)",
            });
        }
        let rows = order.checked_add(1).ok_or(NurbsError::InvalidRange {
            reason: "derivative order overflows usize",
        })?;
        rows.checked_mul(rows)
            .and_then(|cells| cells.checked_mul(self.dim))
            .ok_or(NurbsError::InvalidRange {
                reason: "surface derivative output size overflows usize",
            })
    }

    #[inline]
    pub(super) fn eval_ders_work_per_item(&self, order: usize) -> usize {
        let p1 = self.degree_u.saturating_add(1);
        let q1 = self.degree_v.saturating_add(1);
        let du1 = order.min(self.degree_u).saturating_add(1);
        let dv1 = order.min(self.degree_v).saturating_add(1);
        let rows = order.saturating_add(1);
        let r = usize::from(self.weights.is_some());

        let basis_u = p1
            .saturating_mul(p1)
            .saturating_add(du1.saturating_mul(du1).saturating_mul(p1));
        let basis_v = q1
            .saturating_mul(q1)
            .saturating_add(dv1.saturating_mul(dv1).saturating_mul(q1));
        let contract = du1
            .saturating_mul(p1)
            .saturating_mul(q1)
            .saturating_mul(self.dim.saturating_add(r));
        let quotient = if r == 1 {
            rows.saturating_mul(rows)
                .saturating_mul(rows)
                .saturating_mul(self.dim)
        } else {
            0
        };
        basis_u
            .saturating_add(basis_v)
            .saturating_add(contract)
            .saturating_add(quotient)
            .saturating_add(DERS_BASIS_OVERHEAD)
    }

    pub(crate) fn new_ders_scratch(&self, order: usize) -> Result<SurfaceDersScratch, NurbsError> {
        let stride = self.ders_stride(order)?;
        let rows = order + 1;
        let du = order.min(self.degree_u);
        let dv = order.min(self.degree_v);
        let ders_u_len = (du + 1) * (self.degree_u + 1);
        let ders_v_len = (dv + 1) * (self.degree_v + 1);
        let q1 = self.degree_v + 1;
        let (temp_w, ad_buf, wd_buf) = if self.weights.is_some() {
            (
                vec![0.0_f64; q1],
                vec![0.0_f64; stride],
                vec![0.0_f64; rows * rows],
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        Ok(SurfaceDersScratch {
            ders_u: vec![0.0_f64; ders_u_len],
            ders_v: vec![0.0_f64; ders_v_len],
            temp_a: vec![0.0_f64; q1 * self.dim],
            temp_w,
            ad_buf,
            wd_buf,
            out_buf: Vec::new(),
            basis_u: DersBasisScratch::new(self.degree_u),
            basis_v: DersBasisScratch::new(self.degree_v),
            hint_u: self.degree_u,
            hint_v: self.degree_v,
        })
    }

    pub fn eval_ders(&self, u: f64, v: f64, order: usize) -> Result<Vec<f64>, NurbsError> {
        self.eval_ders_side(u, v, order, Side::Right, Side::Right)
    }

    pub fn eval_ders_side(
        &self,
        u: f64,
        v: f64,
        order: usize,
        side_u: Side,
        side_v: Side,
    ) -> Result<Vec<f64>, NurbsError> {
        let stride = self.ders_stride(order)?;
        let mut out = vec![0.0_f64; stride];
        self.eval_ders_side_into(u, v, order, side_u, side_v, &mut out)?;
        Ok(out)
    }

    pub fn eval_ders_into(
        &self,
        u: f64,
        v: f64,
        order: usize,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        self.eval_ders_side_into(u, v, order, Side::Right, Side::Right, out)
    }

    pub fn eval_ders_side_into(
        &self,
        u: f64,
        v: f64,
        order: usize,
        side_u: Side,
        side_v: Side,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let expected = self.ders_stride(order)?;
        if out.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: out.len(),
            });
        }
        let p = self.degree_u;
        let q = self.degree_v;
        let du = order.min(p);
        let dv = order.min(q);
        let ders_u_len = (du + 1) * (p + 1);
        let ders_v_len = (dv + 1) * (q + 1);
        let q1 = q + 1;
        let temp_a_len = q1 * self.dim;
        let rows = order + 1;
        let grid_len = rows * rows;
        if ders_u_len <= 16
            && ders_v_len <= 16
            && temp_a_len <= 16
            && q1 <= 4
            && expected <= 64
            && grid_len <= 16
        {
            let mut ders_u = [0.0_f64; 16];
            let mut ders_v = [0.0_f64; 16];
            let mut temp_a = [0.0_f64; 16];
            let mut temp_w = [0.0_f64; 4];
            let mut ad_buf = [0.0_f64; 64];
            let mut wd_buf = [0.0_f64; 16];
            let mut hint_u = p;
            let mut hint_v = q;
            let (scale_hu, scale_hv) = self.eval_ders_rescaled_with_buffers(
                u,
                v,
                order,
                side_u,
                side_v,
                out,
                &mut ders_u[..ders_u_len],
                &mut ders_v[..ders_v_len],
                &mut temp_a[..temp_a_len],
                &mut temp_w[..q1],
                &mut ad_buf[..expected],
                &mut wd_buf[..grid_len],
                None,
                None,
                &mut hint_u,
                &mut hint_v,
            )?;
            return unscale_surface_ders(out, self.dim, order, scale_hu, scale_hv);
        }
        let mut scratch = self.new_ders_scratch(order)?;
        self.eval_ders_side_with_scratch(u, v, order, side_u, side_v, out, &mut scratch)
    }

    pub fn eval_ders_batch(
        &self,
        us: &[f64],
        vs: &[f64],
        order: usize,
    ) -> Result<Vec<f64>, NurbsError> {
        if us.len() != vs.len() {
            return Err(NurbsError::InvalidParameters {
                reason: "u and v parameter slices must have equal length",
            });
        }
        let stride = self.ders_stride(order)?;
        let total = us
            .len()
            .checked_mul(stride)
            .ok_or(NurbsError::InvalidRange {
                reason: "surface derivative batch output size overflows usize",
            })?;
        let mut out = vec![0.0_f64; total];
        self.eval_ders_batch_into(us, vs, order, &mut out)?;
        Ok(out)
    }

    pub fn eval_ders_batch_into(
        &self,
        us: &[f64],
        vs: &[f64],
        order: usize,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        if us.len() != vs.len() {
            return Err(NurbsError::InvalidParameters {
                reason: "u and v parameter slices must have equal length",
            });
        }
        let stride = self.ders_stride(order)?;
        let expected = us
            .len()
            .checked_mul(stride)
            .ok_or(NurbsError::InvalidRange {
                reason: "surface derivative batch output size overflows usize",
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

        try_for_each_chunk_2(
            us,
            vs,
            out,
            stride,
            self.eval_ders_work_per_item(order),
            |u_chunk, v_chunk, out_chunk| self.eval_ders_chunk(u_chunk, v_chunk, order, out_chunk),
        )
    }

    fn eval_ders_chunk(
        &self,
        us: &[f64],
        vs: &[f64],
        order: usize,
        out: &mut [f64],
    ) -> Result<(), NurbsError> {
        let stride = self.ders_stride(order)?;
        let mut scratch = self.new_ders_scratch(order)?;
        for ((&u, &v), sample_out) in us.iter().zip(vs.iter()).zip(out.chunks_exact_mut(stride)) {
            self.eval_ders_side_with_scratch(
                u,
                v,
                order,
                Side::Right,
                Side::Right,
                sample_out,
                &mut scratch,
            )?;
        }
        Ok(())
    }

    pub(crate) fn eval_ders_rescaled_side_into_with_scratch(
        &self,
        u: f64,
        v: f64,
        order: usize,
        side_u: Side,
        side_v: Side,
        scratch: &mut SurfaceDersScratch,
    ) -> Result<(f64, f64), NurbsError> {
        let expected = self.ders_stride(order)?;
        if scratch.out_buf.len() < expected {
            scratch.out_buf.resize(expected, 0.0);
        }
        let mut out_buf = std::mem::take(&mut scratch.out_buf);
        let res = self.eval_ders_rescaled_side_with_scratch(
            u,
            v,
            order,
            side_u,
            side_v,
            &mut out_buf[..expected],
            scratch,
        );
        scratch.out_buf = out_buf;
        res
    }

    pub(crate) fn eval_ders_into_scratch<'a>(
        &self,
        u: f64,
        v: f64,
        order: usize,
        side_u: Side,
        side_v: Side,
        scratch: &'a mut SurfaceDersScratch,
    ) -> Result<&'a [f64], NurbsError> {
        let expected = self.ders_stride(order)?;
        let (scale_hu, scale_hv) =
            self.eval_ders_rescaled_side_into_with_scratch(u, v, order, side_u, side_v, scratch)?;
        unscale_surface_ders(
            &mut scratch.out_buf[..expected],
            self.dim,
            order,
            scale_hu,
            scale_hv,
        )?;
        Ok(&scratch.out_buf[..expected])
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_ders_side_with_scratch(
        &self,
        u: f64,
        v: f64,
        order: usize,
        side_u: Side,
        side_v: Side,
        out: &mut [f64],
        scratch: &mut SurfaceDersScratch,
    ) -> Result<(), NurbsError> {
        let (scale_hu, scale_hv) = self.eval_ders_rescaled_side_with_scratch(
            u, v, order, side_u, side_v, out, scratch,
        )?;
        unscale_surface_ders(out, self.dim, order, scale_hu, scale_hv)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_ders_rescaled_side_with_scratch(
        &self,
        u: f64,
        v: f64,
        order: usize,
        side_u: Side,
        side_v: Side,
        out: &mut [f64],
        scratch: &mut SurfaceDersScratch,
    ) -> Result<(f64, f64), NurbsError> {
        let expected = self.ders_stride(order)?;
        if out.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: out.len(),
            });
        }
        let p = self.degree_u;
        let q = self.degree_v;
        let du = order.min(p);
        let dv = order.min(q);
        let p1 = p + 1;
        let q1 = q + 1;
        let ders_u_len = (du + 1) * p1;
        let ders_v_len = (dv + 1) * q1;
        let temp_a_len = q1 * self.dim;
        if scratch.ders_u.len() < ders_u_len {
            scratch.ders_u.resize(ders_u_len, 0.0);
        }
        if scratch.ders_v.len() < ders_v_len {
            scratch.ders_v.resize(ders_v_len, 0.0);
        }
        if scratch.temp_a.len() < temp_a_len {
            scratch.temp_a.resize(temp_a_len, 0.0);
        }
        scratch.basis_u.ensure_degree(p);
        scratch.basis_v.ensure_degree(q);

        if self.weights.is_some() {
            let rows = order + 1;
            let grid_len = rows * rows;
            if scratch.temp_w.len() < q1 {
                scratch.temp_w.resize(q1, 0.0);
            }
            if scratch.ad_buf.len() < expected {
                scratch.ad_buf.resize(expected, 0.0);
            }
            if scratch.wd_buf.len() < grid_len {
                scratch.wd_buf.resize(grid_len, 0.0);
            }
            self.eval_ders_rescaled_with_buffers(
                u,
                v,
                order,
                side_u,
                side_v,
                out,
                &mut scratch.ders_u[..ders_u_len],
                &mut scratch.ders_v[..ders_v_len],
                &mut scratch.temp_a[..temp_a_len],
                &mut scratch.temp_w[..q1],
                &mut scratch.ad_buf[..expected],
                &mut scratch.wd_buf[..grid_len],
                Some(&mut scratch.basis_u),
                Some(&mut scratch.basis_v),
                &mut scratch.hint_u,
                &mut scratch.hint_v,
            )
        } else {
            self.eval_ders_rescaled_with_buffers(
                u,
                v,
                order,
                side_u,
                side_v,
                out,
                &mut scratch.ders_u[..ders_u_len],
                &mut scratch.ders_v[..ders_v_len],
                &mut scratch.temp_a[..temp_a_len],
                &mut scratch.temp_w,
                &mut scratch.ad_buf,
                &mut scratch.wd_buf,
                Some(&mut scratch.basis_u),
                Some(&mut scratch.basis_v),
                &mut scratch.hint_u,
                &mut scratch.hint_v,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_ders_rescaled_with_buffers(
        &self,
        u: f64,
        v: f64,
        order: usize,
        side_u: Side,
        side_v: Side,
        out: &mut [f64],
        ders_u: &mut [f64],
        ders_v: &mut [f64],
        temp_a: &mut [f64],
        temp_w: &mut [f64],
        ad: &mut [f64],
        wd: &mut [f64],
        basis_u: Option<&mut DersBasisScratch>,
        basis_v: Option<&mut DersBasisScratch>,
        hint_u: &mut usize,
        hint_v: &mut usize,
    ) -> Result<(f64, f64), NurbsError> {
        let p = self.degree_u;
        let q = self.degree_v;
        let nu = self.num_ctrlpts_u;
        let nv = self.num_ctrlpts_v;
        let dim = self.dim;
        let du = order.min(p);
        let dv = order.min(q);
        let rows = order + 1;

        let span_u = match side_u {
            Side::Right => {
                let (u_min, u_max) = self.domain_u();
                if !(u >= u_min && u <= u_max) {
                    return Err(NurbsError::ParameterOutOfDomain {
                        u,
                        start: u_min,
                        end: u_max,
                    });
                }
                let s = find_span_from_hint(nu - 1, p, u, &self.knots_u, *hint_u);
                *hint_u = s;
                s
            }
            Side::Left => find_span_side(nu - 1, p, u, &self.knots_u, Side::Left)?,
        };
        let span_v = match side_v {
            Side::Right => {
                let (v_min, v_max) = self.domain_v();
                if !(v >= v_min && v <= v_max) {
                    return Err(NurbsError::ParameterVOutOfDomain {
                        v,
                        start: v_min,
                        end: v_max,
                    });
                }
                let s = find_span_from_hint(nv - 1, q, v, &self.knots_v, *hint_v);
                *hint_v = s;
                s
            }
            Side::Left => find_span_side(nv - 1, q, v, &self.knots_v, Side::Left).map_err(NurbsError::on_v_axis)?,
        };

        let p1 = p + 1;
        let q1 = q + 1;

        let scale_hu = match basis_u {
            Some(bu) => ders_basis_funs_rescaled_with_scratch(
                span_u,
                u,
                p,
                du,
                &self.knots_u,
                ders_u,
                bu,
            ),
            None => {
                if !needs_ders_rescale(span_u, p, du, &self.knots_u) {
                    ders_basis_funs_into(span_u, u, p, du, &self.knots_u, ders_u)?;
                    1.0
                } else {
                    let mut local_bu = DersBasisScratch::new(p);
                    ders_basis_funs_rescaled_with_scratch(
                        span_u,
                        u,
                        p,
                        du,
                        &self.knots_u,
                        ders_u,
                        &mut local_bu,
                    )
                }
            }
        };
        let scale_hv = match basis_v {
            Some(bv) => ders_basis_funs_rescaled_with_scratch(
                span_v,
                v,
                q,
                dv,
                &self.knots_v,
                ders_v,
                bv,
            ),
            None => {
                if !needs_ders_rescale(span_v, q, dv, &self.knots_v) {
                    ders_basis_funs_into(span_v, v, q, dv, &self.knots_v, ders_v)?;
                    1.0
                } else {
                    let mut local_bv = DersBasisScratch::new(q);
                    ders_basis_funs_rescaled_with_scratch(
                        span_v,
                        v,
                        q,
                        dv,
                        &self.knots_v,
                        ders_v,
                        &mut local_bv,
                    )
                }
            }
        };

        let first_u = span_u - p;
        let first_v = span_v - q;
        let rescaled = scale_hu != 1.0 || scale_hv != 1.0;
        let shift_ok = rescaled && patch_shift_finite(&self.ctrlpts, first_u, first_v, p1, q1, nv, dim);
        let cp0_base = (first_u * nv + first_v) * dim;
        let cp0 = &self.ctrlpts[cp0_base..cp0_base + dim];

        match &self.weights {
            None => {
                if p <= 3 && q <= 3 && dim == 3 && order <= 2 && !shift_ok {
                    out.fill(0.0);
                    for k in 0..=du {
                        let mut ta = [[0.0_f64; 3]; 4];
                        let nu_row = &ders_u[k * p1..(k + 1) * p1];
                        for (r, &nu_val) in nu_row.iter().enumerate() {
                            if nu_val == 0.0 {
                                continue;
                            }
                            let row_base = (first_u + r) * nv + first_v;
                            for (s, ta_s) in ta.iter_mut().enumerate().take(q1) {
                                let cp_off = (row_base + s) * 3;
                                ta_s[0] += nu_val * self.ctrlpts[cp_off];
                                ta_s[1] += nu_val * self.ctrlpts[cp_off + 1];
                                ta_s[2] += nu_val * self.ctrlpts[cp_off + 2];
                            }
                        }
                        let max_l = (order - k).min(dv);
                        for l in 0..=max_l {
                            let nv_row = &ders_v[l * q1..(l + 1) * q1];
                            let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
                            for (s, &nv_val) in nv_row.iter().enumerate() {
                                if nv_val == 0.0 {
                                    continue;
                                }
                                sx += nv_val * ta[s][0];
                                sy += nv_val * ta[s][1];
                                sz += nv_val * ta[s][2];
                            }
                            let dst = (k * rows + l) * 3;
                            out[dst] = sx;
                            out[dst + 1] = sy;
                            out[dst + 2] = sz;
                        }
                    }
                    return Ok((scale_hu, scale_hv));
                }
                out.fill(0.0);
                for k in 0..=du {
                    temp_a.fill(0.0);
                    let nu_row = &ders_u[k * p1..(k + 1) * p1];
                    for (r, &nu_val) in nu_row.iter().enumerate() {
                        if nu_val == 0.0 {
                            continue;
                        }
                        let row_base = (first_u + r) * nv + first_v;
                        for s in 0..q1 {
                            let cp_off = (row_base + s) * dim;
                            let cp = &self.ctrlpts[cp_off..cp_off + dim];
                            let dst = &mut temp_a[s * dim..(s + 1) * dim];
                            if shift_ok {
                                for d in 0..dim {
                                    dst[d] += nu_val * (cp[d] - cp0[d]);
                                }
                            } else {
                                for (acc, &coord) in dst.iter_mut().zip(cp.iter()) {
                                    *acc += nu_val * coord;
                                }
                            }
                        }
                    }

                    let max_l = (order - k).min(dv);
                    for l in 0..=max_l {
                        let nv_row = &ders_v[l * q1..(l + 1) * q1];
                        let dst = &mut out[(k * rows + l) * dim..(k * rows + l + 1) * dim];
                        for (s, &nv_val) in nv_row.iter().enumerate() {
                            if nv_val == 0.0 {
                                continue;
                            }
                            let src = &temp_a[s * dim..(s + 1) * dim];
                            for (acc, &val) in dst.iter_mut().zip(src.iter()) {
                                *acc += nv_val * val;
                            }
                        }
                    }
                }
                if shift_ok {
                    for d in 0..dim {
                        out[d] += cp0[d];
                    }
                }
                Ok((scale_hu, scale_hv))
            }
            Some(weights) => {
                let Some(ws) = active_patch_weight_scale(
                    &ders_u[..p1],
                    &ders_v[..q1],
                    weights,
                    first_u,
                    first_v,
                    nv,
                ) else {
                    return Err(NurbsError::ZeroRationalDenominator { u });
                };
                if p <= 3 && q <= 3 && dim == 3 && order <= 2 {
                    let mut ad_s = [0.0_f64; 27];
                    let mut wd_s = [0.0_f64; 9];
                    let mut deriv_overflow = false;
                    let mut overflow_idx = 0usize;
                    for k in 0..=du {
                        let mut ta = [[0.0_f64; 4]; 4];
                        let nu_row = &ders_u[k * p1..(k + 1) * p1];
                        for (r, &nu_val) in nu_row.iter().enumerate() {
                            if nu_val == 0.0 {
                                continue;
                            }
                            let row_base = (first_u + r) * nv + first_v;
                            for (s, ta_s) in ta.iter_mut().enumerate().take(q1) {
                                let cp_idx = row_base + s;
                                let nw = nu_val * scale_w(weights[cp_idx], ws);
                                let cp_off = cp_idx * 3;
                                if shift_ok {
                                    ta_s[0] += nw * (self.ctrlpts[cp_off] - cp0[0]);
                                    ta_s[1] += nw * (self.ctrlpts[cp_off + 1] - cp0[1]);
                                    ta_s[2] += nw * (self.ctrlpts[cp_off + 2] - cp0[2]);
                                } else {
                                    ta_s[0] += nw * self.ctrlpts[cp_off];
                                    ta_s[1] += nw * self.ctrlpts[cp_off + 1];
                                    ta_s[2] += nw * self.ctrlpts[cp_off + 2];
                                }
                                ta_s[3] += nw;
                            }
                        }
                        let max_l = (order - k).min(dv);
                        for l in 0..=max_l {
                            let nv_row = &ders_v[l * q1..(l + 1) * q1];
                            let (mut ax, mut ay, mut az, mut w_kl) = (0.0, 0.0, 0.0, 0.0);
                            for (s, &nv_val) in nv_row.iter().enumerate() {
                                if nv_val == 0.0 {
                                    continue;
                                }
                                ax += nv_val * ta[s][0];
                                ay += nv_val * ta[s][1];
                                az += nv_val * ta[s][2];
                                w_kl += nv_val * ta[s][3];
                            }
                            let cell = k * rows + l;
                            if !ax.is_finite()
                                || !ay.is_finite()
                                || !az.is_finite()
                                || !w_kl.is_finite()
                            {
                                deriv_overflow = true;
                                overflow_idx = cell * 3;
                                break;
                            }
                            ad_s[cell * 3] = ax;
                            ad_s[cell * 3 + 1] = ay;
                            ad_s[cell * 3 + 2] = az;
                            wd_s[cell] = w_kl;
                        }
                        if deriv_overflow {
                            break;
                        }
                    }
                    if deriv_overflow {
                        if !wd_s[0].is_finite() || wd_s[0] == 0.0 {
                            return Err(NurbsError::ZeroRationalDenominator { u });
                        }
                        if patch_pts_equal(&self.ctrlpts, first_u, first_v, p1, q1, nv, 3) {
                            out.fill(0.0);
                            out[..3].copy_from_slice(cp0);
                            return Ok((scale_hu, scale_hv));
                        }
                        return Err(NurbsError::NonFiniteValue {
                            context: "eval_ders",
                            index: overflow_idx,
                            value: f64::INFINITY,
                        });
                    }
                    let grid_len = rows * rows;
                    rat_deriv_quotient_2d_unchecked(
                        &ad_s[..grid_len * 3],
                        &wd_s[..grid_len],
                        3,
                        order,
                        order,
                        u,
                        out,
                    )?;
                    zero_upper_triangle(out, order, 3);
                    if shift_ok {
                        out[0] += cp0[0];
                        out[1] += cp0[1];
                        out[2] += cp0[2];
                    }
                    if rescaled || ws != 1.0 {
                        for (idx, slot) in out.iter_mut().enumerate() {
                            let val = *slot;
                            if !val.is_finite() {
                                if idx >= 3
                                    && patch_pts_equal(&self.ctrlpts, first_u, first_v, p1, q1, nv, 3)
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
                    return Ok((scale_hu, scale_hv));
                }
                ad.fill(0.0);
                wd.fill(0.0);
                let mut deriv_overflow = false;
                let mut overflow_idx = 0usize;

                for k in 0..=du {
                    temp_a.fill(0.0);
                    temp_w.fill(0.0);
                    let nu_row = &ders_u[k * p1..(k + 1) * p1];
                    for (r, &nu_val) in nu_row.iter().enumerate() {
                        if nu_val == 0.0 {
                            continue;
                        }
                        let row_base = (first_u + r) * nv + first_v;
                        for (s, tw_slot) in temp_w.iter_mut().enumerate() {
                            let cp_idx = row_base + s;
                            let nw = nu_val * scale_w(weights[cp_idx], ws);
                            *tw_slot += nw;
                            let cp_off = cp_idx * dim;
                            let cp = &self.ctrlpts[cp_off..cp_off + dim];
                            let dst = &mut temp_a[s * dim..(s + 1) * dim];
                            if shift_ok {
                                for d in 0..dim {
                                    dst[d] += nw * (cp[d] - cp0[d]);
                                }
                            } else {
                                for (acc, &coord) in dst.iter_mut().zip(cp.iter()) {
                                    *acc += nw * coord;
                                }
                            }
                        }
                    }

                    let max_l = (order - k).min(dv);
                    for l in 0..=max_l {
                        let nv_row = &ders_v[l * q1..(l + 1) * q1];
                        let cell = k * rows + l;
                        let dst_a = &mut ad[cell * dim..(cell + 1) * dim];
                        let mut w_kl = 0.0;
                        for (s, &nv_val) in nv_row.iter().enumerate() {
                            if nv_val == 0.0 {
                                continue;
                            }
                            w_kl += nv_val * temp_w[s];
                            let src = &temp_a[s * dim..(s + 1) * dim];
                            for (acc, &val) in dst_a.iter_mut().zip(src.iter()) {
                                *acc += nv_val * val;
                            }
                        }
                        if !w_kl.is_finite() || dst_a.iter().any(|v| !v.is_finite()) {
                            deriv_overflow = true;
                            overflow_idx = cell * dim;
                            break;
                        }
                        wd[cell] = w_kl;
                    }
                    if deriv_overflow {
                        break;
                    }
                }
                if deriv_overflow {
                    if !wd[0].is_finite() || wd[0] == 0.0 {
                        return Err(NurbsError::ZeroRationalDenominator { u });
                    }
                    if patch_pts_equal(&self.ctrlpts, first_u, first_v, p1, q1, nv, dim) {
                        out.fill(0.0);
                        out[..dim].copy_from_slice(cp0);
                        return Ok((scale_hu, scale_hv));
                    }
                    return Err(NurbsError::NonFiniteValue {
                        context: "eval_ders",
                        index: overflow_idx,
                        value: f64::INFINITY,
                    });
                }

                rat_deriv_quotient_2d_unchecked(ad, wd, dim, order, order, u, out)?;
                zero_upper_triangle(out, order, dim);
                if shift_ok {
                    for d in 0..dim {
                        out[d] += cp0[d];
                    }
                }
                if rescaled || ws != 1.0 {
                    for (idx, slot) in out.iter_mut().enumerate() {
                        let val = *slot;
                        if !val.is_finite() {
                            if idx >= dim
                                && patch_pts_equal(&self.ctrlpts, first_u, first_v, p1, q1, nv, dim)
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
                Ok((scale_hu, scale_hv))
            }
        }
    }

    pub fn deriv_ctrlpts(&self, order: usize) -> Result<Vec<Vec<f64>>, NurbsError> {
        self.deriv_ctrlpts_scaled(order, 1.0)
    }

    fn deriv_ctrlpts_scaled(&self, order: usize, w_scale: f64) -> Result<Vec<Vec<f64>>, NurbsError> {
        if order > MAX_SURFACE_DERIV_ORDER {
            return Err(NurbsError::InvalidRange {
                reason: "surface derivative order exceeds maximum supported order (256)",
            });
        }
        let rows = order.checked_add(1).ok_or(NurbsError::InvalidRange {
            reason: "derivative order overflows usize",
        })?;
        let total_cells = rows.checked_mul(rows).ok_or(NurbsError::InvalidRange {
            reason: "derivative control points table overflows usize",
        })?;

        let p = self.degree_u;
        let q = self.degree_v;
        let nu = self.num_ctrlpts_u;
        let nv = self.num_ctrlpts_v;
        let dim = self.dim;
        let ncomp = dim + usize::from(self.weights.is_some());
        let du = order.min(p);

        let mut pkl: Vec<Vec<f64>> = vec![Vec::new(); total_cells];

        let base = match &self.weights {
            None => self.ctrlpts.clone(),
            Some(weights) => {
                let mut pw = vec![0.0_f64; nu * nv * ncomp];
                lift_strided_scaled(&self.ctrlpts, weights, dim, None, w_scale, &mut pw)?;
                pw
            }
        };
        pkl[0] = base;

        let v_row_stride = nv * ncomp;
        for k in 1..=du {
            let tmp = (p - k + 1) as f64;
            let cur_nu = nu - k;
            let mut cur = vec![0.0_f64; cur_nu * v_row_stride];
            let prev = &pkl[(k - 1) * rows];
            for i in 0..cur_nu {
                let k_hi = self.knots_u[i + p + 1];
                let k_lo = self.knots_u[i + k];
                if k_hi > k_lo {
                    let dst_off = i * v_row_stride;
                    let p0_off = i * v_row_stride;
                    let p1_off = (i + 1) * v_row_stride;
                    for c in 0..v_row_stride {
                        cur[dst_off + c] =
                            scaled_diff_step(tmp, k_hi, k_lo, prev[p1_off + c], prev[p0_off + c]);
                    }
                }
            }
            pkl[k * rows] = cur;
        }

        for k in 0..=du {
            let max_l = (order - k).min(q);
            let cur_nu = nu - k;
            for l in 1..=max_l {
                let tmp = (q - l + 1) as f64;
                let prev_nv = nv - (l - 1);
                let cur_nv = nv - l;
                let mut cur = vec![0.0_f64; cur_nu * cur_nv * ncomp];
                let prev = &pkl[k * rows + (l - 1)];
                for i in 0..cur_nu {
                    let prev_row = i * prev_nv;
                    let cur_row = i * cur_nv;
                    for j in 0..cur_nv {
                        let k_hi = self.knots_v[j + q + 1];
                        let k_lo = self.knots_v[j + l];
                        if k_hi > k_lo {
                            let dst = (cur_row + j) * ncomp;
                            let p0 = (prev_row + j) * ncomp;
                            let p1 = (prev_row + j + 1) * ncomp;
                            for c in 0..ncomp {
                                cur[dst + c] =
                                    scaled_diff_step(tmp, k_hi, k_lo, prev[p1 + c], prev[p0 + c]);
                            }
                        }
                    }
                }
                pkl[k * rows + l] = cur;
            }
        }

        Ok(pkl)
    }

    pub fn eval_ders_via_cpts(&self, u: f64, v: f64, order: usize) -> Result<Vec<f64>, NurbsError> {
        self.eval_ders_via_cpts_side(u, v, order, Side::Right, Side::Right)
    }

    pub fn eval_ders_via_cpts_side(
        &self,
        u: f64,
        v: f64,
        order: usize,
        side_u: Side,
        side_v: Side,
    ) -> Result<Vec<f64>, NurbsError> {
        let out_len = self.ders_stride(order)?;
        let p = self.degree_u;
        let q = self.degree_v;
        let nu = self.num_ctrlpts_u;
        let nv = self.num_ctrlpts_v;
        let dim = self.dim;
        let du = order.min(p);
        let dv = order.min(q);
        let rows = order + 1;

        let span_u = find_span_side(nu - 1, p, u, &self.knots_u, side_u)?;
        let span_v = find_span_side(nv - 1, q, v, &self.knots_v, side_v).map_err(NurbsError::on_v_axis)?;

        let p1 = p + 1;
        let q1 = q + 1;
        let mut all_nu = vec![0.0_f64; p1 * p1];
        let mut all_nv = vec![0.0_f64; q1 * q1];
        if p <= STACK_DEGREE_LIMIT {
            let mut left = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            let mut right = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            all_basis_funs_into(span_u, u, p, &self.knots_u, &mut all_nu, &mut left, &mut right)?;
        } else {
            let mut left = vec![0.0_f64; p1];
            let mut right = vec![0.0_f64; p1];
            all_basis_funs_into(span_u, u, p, &self.knots_u, &mut all_nu, &mut left, &mut right)?;
        }
        if q <= STACK_DEGREE_LIMIT {
            let mut left = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            let mut right = [0.0_f64; STACK_DEGREE_LIMIT + 1];
            all_basis_funs_into(span_v, v, q, &self.knots_v, &mut all_nv, &mut left, &mut right)?;
        } else {
            let mut left = vec![0.0_f64; q1];
            let mut right = vec![0.0_f64; q1];
            all_basis_funs_into(span_v, v, q, &self.knots_v, &mut all_nv, &mut left, &mut right)?;
        }

        let first_u = span_u - p;
        let first_v = span_v - q;
        let w_scale = self
            .weights
            .as_deref()
            .map_or(1.0, |w| patch_weight_scale(w, first_u, first_v, p1, q1, nv));
        let pkl = self.deriv_ctrlpts_scaled(order, w_scale)?;
        let mut out = vec![0.0_f64; out_len];

        if !self.is_rational() {
            for k in 0..=du {
                let deg_u = p - k;
                let max_l = (order - k).min(dv);
                for l in 0..=max_l {
                    let deg_v = q - l;
                    let cur_nv = nv - l;
                    let net = &pkl[k * rows + l];
                    let dst = &mut out[(k * rows + l) * dim..(k * rows + l + 1) * dim];
                    for r in 0..=deg_u {
                        let nu_val = all_nu[r * p1 + deg_u];
                        let row_base = (first_u + r) * cur_nv + first_v;
                        for s in 0..=deg_v {
                            let w = nu_val * all_nv[s * q1 + deg_v];
                            let off = (row_base + s) * dim;
                            for d in 0..dim {
                                dst[d] += w * net[off + d];
                            }
                        }
                    }
                }
            }
            Ok(out)
        } else {
            let ncomp = dim + 1;
            let mut ad = vec![0.0_f64; out_len];
            let mut wd = vec![0.0_f64; rows * rows];
            for k in 0..=du {
                let deg_u = p - k;
                let max_l = (order - k).min(dv);
                for l in 0..=max_l {
                    let deg_v = q - l;
                    let cur_nv = nv - l;
                    let net = &pkl[k * rows + l];
                    let cell = k * rows + l;
                    let dst_a = &mut ad[cell * dim..(cell + 1) * dim];
                    let mut w_kl = 0.0;
                    for r in 0..=deg_u {
                        let nu_val = all_nu[r * p1 + deg_u];
                        if nu_val == 0.0 {
                            continue;
                        }
                        let row_base = (first_u + r) * cur_nv + first_v;
                        for s in 0..=deg_v {
                            let weight_b = nu_val * all_nv[s * q1 + deg_v];
                            if weight_b == 0.0 {
                                continue;
                            }
                            let off = (row_base + s) * ncomp;
                            for d in 0..dim {
                                dst_a[d] += weight_b * net[off + d];
                            }
                            w_kl += weight_b * net[off + dim];
                        }
                    }
                    wd[cell] = w_kl;
                }
            }
            rat_deriv_quotient_2d_unchecked(&ad, &wd, dim, order, order, u, &mut out)?;
            zero_upper_triangle(&mut out, order, dim);
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extreme_span_ders_surface_constant_subnormal_and_opposing_scales() {
        let h = 1e-160_f64;
        let kv = vec![0.0, 0.0, 0.0, 0.0, h, h, h, h];
        let mut const_cp = Vec::with_capacity(16 * 3);
        for _ in 0..16 {
            const_cp.extend_from_slice(&[1.0, 2.0, 3.0]);
        }
        let s_const = NurbsSurface::new(3, 3, 4, 4, 3, const_cp, kv.clone(), kv.clone(), None).unwrap();
        let d = s_const.eval_ders(0.3 * h, 0.7 * h, 2).unwrap();
        assert_eq!(&d[..3], &[1.0, 2.0, 3.0]);
        assert!(d[3..].iter().all(|&v| v == 0.0));

        let s_const_rat = NurbsSurface::new(
            3,
            3,
            4,
            4,
            3,
            s_const.ctrlpts().to_vec(),
            kv.clone(),
            kv,
            Some((0..16).map(|i| 1.0 + 0.1 * i as f64).collect()),
        )
        .unwrap();
        let dr = s_const_rat.eval_ders(0.3 * h, 0.7 * h, 2).unwrap();
        assert_eq!(&dr[..3], &[1.0, 2.0, 3.0]);
        assert!(dr[3..].iter().all(|&v| v == 0.0));

        let h_sub = 1e-310_f64;
        let kv_sub = vec![0.0, 0.0, h_sub, h_sub];
        let s_sub = NurbsSurface::new(
            1,
            1,
            2,
            2,
            3,
            vec![
                0.0, 0.0, 0.0,
                0.0, h_sub, 0.0,
                h_sub, 0.0, 0.0,
                h_sub, h_sub, 0.0,
            ],
            kv_sub.clone(),
            kv_sub,
            None,
        )
        .unwrap();
        let ds = s_sub.eval_ders(0.5 * h_sub, 0.5 * h_sub, 1).unwrap();
        assert_eq!(&ds[..3], &[0.5 * h_sub, 0.5 * h_sub, 0.0]);
        assert_eq!(&ds[3..6], &[0.0, 1.0, 0.0]);
        assert_eq!(&ds[6..9], &[1.0, 0.0, 0.0]);

        let hu = 1e-200_f64;
        let hv = 1e200_f64;
        let s_opp = NurbsSurface::new(
            1,
            1,
            2,
            2,
            3,
            vec![
                0.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
                0.0, 0.0, 1.0,
            ],
            vec![0.0, 0.0, hu, hu],
            vec![0.0, 0.0, hv, hv],
            None,
        )
        .unwrap();
        let d_opp = s_opp.eval_ders(0.5 * hu, 0.5 * hv, 2).unwrap();
        assert_eq!(d_opp[2], 0.25);
        assert_eq!(d_opp[3 + 2], 0.5e-200);
        assert_eq!(d_opp[3 * 3 + 2], 0.5e200);
        assert_eq!(d_opp[4 * 3 + 2], 1.0);
        assert_eq!(div_pow_kl(1e200, hu, 1, hv, 1), 1e200);
        assert_eq!(div_pow_kl(1e-200, hv, 1, hu, 1), 1e-200);
    }

    #[test]
    fn test_f9_active_basis_only_weight_scaling_surface() {
        let knots = vec![0.0, 0.0, 0.5, 1.0, 1.0];
        let mut cp = Vec::with_capacity(9 * 3);
        for i in 0..3 {
            for j in 0..3 {
                cp.extend_from_slice(&[i as f64, j as f64, (i + j) as f64]);
            }
        }
        let weights = vec![1e200, 1e200, 1e200, 1e200, 1e-200, 1e200, 1e200, 1e200, 1e200];
        let srf = NurbsSurface::new(1, 1, 3, 3, 3, cp, knots.clone(), knots, Some(weights)).unwrap();
        assert_eq!(srf.eval(0.5, 0.5).unwrap(), vec![1.0, 1.0, 2.0]);
        assert_eq!(srf.eval_batch(&[0.5], &[0.5]).unwrap(), vec![1.0, 1.0, 2.0]);
        assert_eq!(srf.eval_grid(&[0.5], &[0.5]).unwrap(), vec![1.0, 1.0, 2.0]);
        assert_eq!(srf.eval_ders(0.5, 0.5, 0).unwrap(), vec![1.0, 1.0, 2.0]);
        let csr = srf.basis_matrix_csr(&[0.5], &[0.5], 0, 0, true).unwrap();
        assert_eq!(csr.data, vec![1.0, 0.0, 0.0, 0.0]);
    }
}
