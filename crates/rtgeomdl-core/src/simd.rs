use pulp::{Arch, Simd, WithSimd};

use crate::error::NurbsError;

const GRID_V_TILE: usize = 64;

struct CubicRunBsD3<'a> {
    u_start: f64,
    inv_h: f64,
    c: &'a [f64; 12],
    us: &'a [f64],
    out: &'a mut [f64],
}

impl WithSimd for CubicRunBsD3<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (u_vecs, u_rem) = S::as_simd_f64s(self.us);
        let lanes = core::mem::size_of::<S::f64s>() / core::mem::size_of::<f64>();
        let c = self.c;

        let v_u0 = simd.splat_f64s(self.u_start);
        let v_ih = simd.splat_f64s(self.inv_h);
        let v_zero = simd.splat_f64s(0.0);
        let v_one = simd.splat_f64s(1.0);

        let c0x = simd.splat_f64s(c[0]);
        let c0y = simd.splat_f64s(c[1]);
        let c0z = simd.splat_f64s(c[2]);
        let c1x = simd.splat_f64s(c[3]);
        let c1y = simd.splat_f64s(c[4]);
        let c1z = simd.splat_f64s(c[5]);
        let c2x = simd.splat_f64s(c[6]);
        let c2y = simd.splat_f64s(c[7]);
        let c2z = simd.splat_f64s(c[8]);
        let c3x = simd.splat_f64s(c[9]);
        let c3y = simd.splat_f64s(c[10]);
        let c3z = simd.splat_f64s(c[11]);

        let mut bx = [0.0_f64; 16];
        let mut by = [0.0_f64; 16];
        let mut bz = [0.0_f64; 16];
        let mut out_off = 0usize;

        for &u_vec in u_vecs {
            let t_raw = simd.mul_f64s(simd.sub_f64s(u_vec, v_u0), v_ih);
            let t = simd.min_f64s(simd.max_f64s(t_raw, v_zero), v_one);
            let s = simd.sub_f64s(v_one, t);
            let s2 = simd.mul_f64s(s, s);
            let t2 = simd.mul_f64s(t, t);
            let b0 = simd.mul_f64s(s2, s);
            let b1 = simd.mul_f64s(s2, t);
            let b2 = simd.mul_f64s(s, t2);
            let b3 = simd.mul_f64s(t2, t);

            let x = simd.mul_add_f64s(
                b3,
                c3x,
                simd.mul_add_f64s(b2, c2x, simd.mul_add_f64s(b1, c1x, simd.mul_f64s(b0, c0x))),
            );
            let y = simd.mul_add_f64s(
                b3,
                c3y,
                simd.mul_add_f64s(b2, c2y, simd.mul_add_f64s(b1, c1y, simd.mul_f64s(b0, c0y))),
            );
            let z = simd.mul_add_f64s(
                b3,
                c3z,
                simd.mul_add_f64s(b2, c2z, simd.mul_add_f64s(b1, c1z, simd.mul_f64s(b0, c0z))),
            );

            S::as_mut_simd_f64s(&mut bx).0[0] = x;
            S::as_mut_simd_f64s(&mut by).0[0] = y;
            S::as_mut_simd_f64s(&mut bz).0[0] = z;

            for l in 0..lanes {
                self.out[out_off] = bx[l];
                self.out[out_off + 1] = by[l];
                self.out[out_off + 2] = bz[l];
                out_off += 3;
            }
        }

        if !u_rem.is_empty() {
            let mut tail_u = [self.u_start; 16];
            tail_u[..u_rem.len()].copy_from_slice(u_rem);
            let u_vec = S::as_simd_f64s(&tail_u).0[0];
            let t_raw = simd.mul_f64s(simd.sub_f64s(u_vec, v_u0), v_ih);
            let t = simd.min_f64s(simd.max_f64s(t_raw, v_zero), v_one);
            let s = simd.sub_f64s(v_one, t);
            let s2 = simd.mul_f64s(s, s);
            let t2 = simd.mul_f64s(t, t);
            let b0 = simd.mul_f64s(s2, s);
            let b1 = simd.mul_f64s(s2, t);
            let b2 = simd.mul_f64s(s, t2);
            let b3 = simd.mul_f64s(t2, t);

            let x = simd.mul_add_f64s(
                b3,
                c3x,
                simd.mul_add_f64s(b2, c2x, simd.mul_add_f64s(b1, c1x, simd.mul_f64s(b0, c0x))),
            );
            let y = simd.mul_add_f64s(
                b3,
                c3y,
                simd.mul_add_f64s(b2, c2y, simd.mul_add_f64s(b1, c1y, simd.mul_f64s(b0, c0y))),
            );
            let z = simd.mul_add_f64s(
                b3,
                c3z,
                simd.mul_add_f64s(b2, c2z, simd.mul_add_f64s(b1, c1z, simd.mul_f64s(b0, c0z))),
            );

            S::as_mut_simd_f64s(&mut bx).0[0] = x;
            S::as_mut_simd_f64s(&mut by).0[0] = y;
            S::as_mut_simd_f64s(&mut bz).0[0] = z;

            for l in 0..u_rem.len() {
                self.out[out_off] = bx[l];
                self.out[out_off + 1] = by[l];
                self.out[out_off + 2] = bz[l];
                out_off += 3;
            }
        }
    }
}

struct CubicRunRatD3<'a> {
    u_start: f64,
    inv_h: f64,
    c: &'a [f64; 16],
    us: &'a [f64],
    out: &'a mut [f64],
}

impl WithSimd for CubicRunRatD3<'_> {
    type Output = Result<(), NurbsError>;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (u_vecs, u_rem) = S::as_simd_f64s(self.us);
        let lanes = core::mem::size_of::<S::f64s>() / core::mem::size_of::<f64>();
        let c = self.c;

        let v_u0 = simd.splat_f64s(self.u_start);
        let v_ih = simd.splat_f64s(self.inv_h);
        let v_zero = simd.splat_f64s(0.0);
        let v_one = simd.splat_f64s(1.0);

        let c0x = simd.splat_f64s(c[0]);
        let c0y = simd.splat_f64s(c[1]);
        let c0z = simd.splat_f64s(c[2]);
        let c0w = simd.splat_f64s(c[3]);
        let c1x = simd.splat_f64s(c[4]);
        let c1y = simd.splat_f64s(c[5]);
        let c1z = simd.splat_f64s(c[6]);
        let c1w = simd.splat_f64s(c[7]);
        let c2x = simd.splat_f64s(c[8]);
        let c2y = simd.splat_f64s(c[9]);
        let c2z = simd.splat_f64s(c[10]);
        let c2w = simd.splat_f64s(c[11]);
        let c3x = simd.splat_f64s(c[12]);
        let c3y = simd.splat_f64s(c[13]);
        let c3z = simd.splat_f64s(c[14]);
        let c3w = simd.splat_f64s(c[15]);

        let mut bx = [0.0_f64; 16];
        let mut by = [0.0_f64; 16];
        let mut bz = [0.0_f64; 16];
        let mut bw = [0.0_f64; 16];
        let mut out_off = 0usize;
        let mut u_idx = 0usize;

        for &u_vec in u_vecs {
            let t_raw = simd.mul_f64s(simd.sub_f64s(u_vec, v_u0), v_ih);
            let t = simd.min_f64s(simd.max_f64s(t_raw, v_zero), v_one);
            let s = simd.sub_f64s(v_one, t);
            let s2 = simd.mul_f64s(s, s);
            let t2 = simd.mul_f64s(t, t);
            let b0 = simd.mul_f64s(s2, s);
            let b1 = simd.mul_f64s(s2, t);
            let b2 = simd.mul_f64s(s, t2);
            let b3 = simd.mul_f64s(t2, t);

            let x = simd.mul_add_f64s(
                b3,
                c3x,
                simd.mul_add_f64s(b2, c2x, simd.mul_add_f64s(b1, c1x, simd.mul_f64s(b0, c0x))),
            );
            let y = simd.mul_add_f64s(
                b3,
                c3y,
                simd.mul_add_f64s(b2, c2y, simd.mul_add_f64s(b1, c1y, simd.mul_f64s(b0, c0y))),
            );
            let z = simd.mul_add_f64s(
                b3,
                c3z,
                simd.mul_add_f64s(b2, c2z, simd.mul_add_f64s(b1, c1z, simd.mul_f64s(b0, c0z))),
            );
            let w = simd.mul_add_f64s(
                b3,
                c3w,
                simd.mul_add_f64s(b2, c2w, simd.mul_add_f64s(b1, c1w, simd.mul_f64s(b0, c0w))),
            );

            S::as_mut_simd_f64s(&mut bw).0[0] = w;
            let mut all_ok = true;
            let mut all_inv_ok = true;
            for &wl in &bw[..lanes] {
                all_ok &= wl.is_finite() && wl != 0.0;
                all_inv_ok &= wl.abs() > 1e-300;
            }
            if !all_ok {
                for (l, &wl) in bw[..lanes].iter().enumerate() {
                    if !wl.is_finite() || wl == 0.0 {
                        return Err(NurbsError::ZeroRationalDenominator {
                            u: self.us[u_idx + l],
                        });
                    }
                }
            }

            if all_inv_ok {
                let inv_w = simd.div_f64s(v_one, w);
                S::as_mut_simd_f64s(&mut bx).0[0] = simd.mul_f64s(x, inv_w);
                S::as_mut_simd_f64s(&mut by).0[0] = simd.mul_f64s(y, inv_w);
                S::as_mut_simd_f64s(&mut bz).0[0] = simd.mul_f64s(z, inv_w);
            } else {
                S::as_mut_simd_f64s(&mut bx).0[0] = simd.div_f64s(x, w);
                S::as_mut_simd_f64s(&mut by).0[0] = simd.div_f64s(y, w);
                S::as_mut_simd_f64s(&mut bz).0[0] = simd.div_f64s(z, w);
            }

            for l in 0..lanes {
                self.out[out_off] = bx[l];
                self.out[out_off + 1] = by[l];
                self.out[out_off + 2] = bz[l];
                out_off += 3;
            }
            u_idx += lanes;
        }

        if !u_rem.is_empty() {
            let count = u_rem.len();
            let mut tail_u = [self.u_start; 16];
            tail_u[..count].copy_from_slice(u_rem);
            let u_vec = S::as_simd_f64s(&tail_u).0[0];
            let t_raw = simd.mul_f64s(simd.sub_f64s(u_vec, v_u0), v_ih);
            let t = simd.min_f64s(simd.max_f64s(t_raw, v_zero), v_one);
            let s = simd.sub_f64s(v_one, t);
            let s2 = simd.mul_f64s(s, s);
            let t2 = simd.mul_f64s(t, t);
            let b0 = simd.mul_f64s(s2, s);
            let b1 = simd.mul_f64s(s2, t);
            let b2 = simd.mul_f64s(s, t2);
            let b3 = simd.mul_f64s(t2, t);

            let x = simd.mul_add_f64s(
                b3,
                c3x,
                simd.mul_add_f64s(b2, c2x, simd.mul_add_f64s(b1, c1x, simd.mul_f64s(b0, c0x))),
            );
            let y = simd.mul_add_f64s(
                b3,
                c3y,
                simd.mul_add_f64s(b2, c2y, simd.mul_add_f64s(b1, c1y, simd.mul_f64s(b0, c0y))),
            );
            let z = simd.mul_add_f64s(
                b3,
                c3z,
                simd.mul_add_f64s(b2, c2z, simd.mul_add_f64s(b1, c1z, simd.mul_f64s(b0, c0z))),
            );
            let w = simd.mul_add_f64s(
                b3,
                c3w,
                simd.mul_add_f64s(b2, c2w, simd.mul_add_f64s(b1, c1w, simd.mul_f64s(b0, c0w))),
            );

            S::as_mut_simd_f64s(&mut bw).0[0] = w;
            let mut all_ok = true;
            let mut all_inv_ok = true;
            for &wl in &bw[..count] {
                all_ok &= wl.is_finite() && wl != 0.0;
                all_inv_ok &= wl.abs() > 1e-300;
            }
            if !all_ok {
                for (l, &wl) in bw[..count].iter().enumerate() {
                    if !wl.is_finite() || wl == 0.0 {
                        return Err(NurbsError::ZeroRationalDenominator {
                            u: self.us[u_idx + l],
                        });
                    }
                }
            }

            if all_inv_ok {
                let inv_w = simd.div_f64s(v_one, w);
                S::as_mut_simd_f64s(&mut bx).0[0] = simd.mul_f64s(x, inv_w);
                S::as_mut_simd_f64s(&mut by).0[0] = simd.mul_f64s(y, inv_w);
                S::as_mut_simd_f64s(&mut bz).0[0] = simd.mul_f64s(z, inv_w);
            } else {
                S::as_mut_simd_f64s(&mut bx).0[0] = simd.div_f64s(x, w);
                S::as_mut_simd_f64s(&mut by).0[0] = simd.div_f64s(y, w);
                S::as_mut_simd_f64s(&mut bz).0[0] = simd.div_f64s(z, w);
            }

            for l in 0..count {
                self.out[out_off] = bx[l];
                self.out[out_off + 1] = by[l];
                self.out[out_off + 2] = bz[l];
                out_off += 3;
            }
        }
        Ok(())
    }
}

#[inline]
pub(crate) fn eval_cubic_run_bs_d3(
    u_start: f64,
    inv_h: f64,
    c: &[f64; 12],
    us: &[f64],
    out: &mut [f64],
) {
    Arch::new().dispatch(CubicRunBsD3 {
        u_start,
        inv_h,
        c,
        us,
        out,
    });
}

#[inline]
pub(crate) fn eval_cubic_run_rat_d3(
    u_start: f64,
    inv_h: f64,
    c: &[f64; 16],
    us: &[f64],
    out: &mut [f64],
) -> Result<(), NurbsError> {
    Arch::new().dispatch(CubicRunRatD3 {
        u_start,
        inv_h,
        c,
        us,
        out,
    })
}

struct GridTileCubicBsD3<'a> {
    nu_vals: &'a [f64],
    compact_first_u: &'a [usize],
    r_tile: &'a [f64],
    tile_len: usize,
    row_out_stride: usize,
    tile_out_offset: usize,
    out_block: &'a mut [f64],
}

impl WithSimd for GridTileCubicBsD3<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let s = self.tile_len;
        let v_zero = simd.splat_f64s(0.0);
        let mut sx = [0.0_f64; GRID_V_TILE];
        let mut sy = [0.0_f64; GRID_V_TILE];
        let mut sz = [0.0_f64; GRID_V_TILE];

        for (local_u, &first_c) in self.compact_first_u.iter().enumerate() {
            let bu = &self.nu_vals[local_u * 4..(local_u + 1) * 4];
            let (b0, b1, b2, b3) = (bu[0], bu[1], bu[2], bu[3]);
            let vb0 = simd.splat_f64s(b0);
            let vb1 = simd.splat_f64s(b1);
            let vb2 = simd.splat_f64s(b2);
            let vb3 = simd.splat_f64s(b3);

            let r_span = &self.r_tile[first_c * 3 * s..(first_c + 4) * 3 * s];

            for (comp, dst) in [
                (&mut sx[..s], 0usize),
                (&mut sy[..s], 1usize),
                (&mut sz[..s], 2usize),
            ] {
                let (r0v, r0t) =
                    S::as_simd_f64s(&r_span[comp_off(0, dst, s)..comp_off(0, dst, s) + s]);
                let (r1v, r1t) =
                    S::as_simd_f64s(&r_span[comp_off(1, dst, s)..comp_off(1, dst, s) + s]);
                let (r2v, r2t) =
                    S::as_simd_f64s(&r_span[comp_off(2, dst, s)..comp_off(2, dst, s) + s]);
                let (r3v, r3t) =
                    S::as_simd_f64s(&r_span[comp_off(3, dst, s)..comp_off(3, dst, s) + s]);
                let (dv, dt) = S::as_mut_simd_f64s(comp);

                for i in 0..dv.len() {
                    let a0 = simd.add_f64s(v_zero, simd.mul_f64s(vb0, r0v[i]));
                    let a1 = simd.add_f64s(a0, simd.mul_f64s(vb1, r1v[i]));
                    let a2 = simd.add_f64s(a1, simd.mul_f64s(vb2, r2v[i]));
                    dv[i] = simd.add_f64s(a2, simd.mul_f64s(vb3, r3v[i]));
                }
                for i in 0..dt.len() {
                    dt[i] = ((0.0 + b0 * r0t[i]) + b1 * r1t[i]) + b2 * r2t[i] + b3 * r3t[i];
                }
            }

            let dst_off = local_u * self.row_out_stride + self.tile_out_offset;
            let out_row = &mut self.out_block[dst_off..dst_off + s * 3];
            for (j, pt) in out_row.chunks_exact_mut(3).enumerate() {
                pt[0] = sx[j];
                pt[1] = sy[j];
                pt[2] = sz[j];
            }
        }
    }
}

#[inline(always)]
fn comp_off(l: usize, c: usize, s: usize) -> usize {
    (l * 3 + c) * s
}

#[inline(always)]
fn comp_off4(l: usize, c: usize, s: usize) -> usize {
    (l * 4 + c) * s
}

struct GridTileCubicRatD3<'a> {
    us: &'a [f64],
    nu_vals: &'a [f64],
    compact_first_u: &'a [usize],
    r_tile: &'a [f64],
    tile_len: usize,
    row_out_stride: usize,
    tile_out_offset: usize,
    out_block: &'a mut [f64],
}

impl WithSimd for GridTileCubicRatD3<'_> {
    type Output = Result<(), NurbsError>;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let s = self.tile_len;
        let v_zero = simd.splat_f64s(0.0);
        let v_one = simd.splat_f64s(1.0);
        let mut sx = [0.0_f64; GRID_V_TILE];
        let mut sy = [0.0_f64; GRID_V_TILE];
        let mut sz = [0.0_f64; GRID_V_TILE];
        let mut sw = [0.0_f64; GRID_V_TILE];
        let mut inv_w = [0.0_f64; GRID_V_TILE];

        for (local_u, &first_c) in self.compact_first_u.iter().enumerate() {
            let bu = &self.nu_vals[local_u * 4..(local_u + 1) * 4];
            let (b0, b1, b2, b3) = (bu[0], bu[1], bu[2], bu[3]);
            let vb0 = simd.splat_f64s(b0);
            let vb1 = simd.splat_f64s(b1);
            let vb2 = simd.splat_f64s(b2);
            let vb3 = simd.splat_f64s(b3);

            let r_span = &self.r_tile[first_c * 4 * s..(first_c + 4) * 4 * s];

            for (comp, dst) in [
                (&mut sx[..s], 0usize),
                (&mut sy[..s], 1usize),
                (&mut sz[..s], 2usize),
                (&mut sw[..s], 3usize),
            ] {
                let (r0v, r0t) =
                    S::as_simd_f64s(&r_span[comp_off4(0, dst, s)..comp_off4(0, dst, s) + s]);
                let (r1v, r1t) =
                    S::as_simd_f64s(&r_span[comp_off4(1, dst, s)..comp_off4(1, dst, s) + s]);
                let (r2v, r2t) =
                    S::as_simd_f64s(&r_span[comp_off4(2, dst, s)..comp_off4(2, dst, s) + s]);
                let (r3v, r3t) =
                    S::as_simd_f64s(&r_span[comp_off4(3, dst, s)..comp_off4(3, dst, s) + s]);
                let (dv, dt) = S::as_mut_simd_f64s(comp);

                for i in 0..dv.len() {
                    let a0 = simd.add_f64s(v_zero, simd.mul_f64s(vb0, r0v[i]));
                    let a1 = simd.add_f64s(a0, simd.mul_f64s(vb1, r1v[i]));
                    let a2 = simd.add_f64s(a1, simd.mul_f64s(vb2, r2v[i]));
                    dv[i] = simd.add_f64s(a2, simd.mul_f64s(vb3, r3v[i]));
                }
                for i in 0..dt.len() {
                    dt[i] = ((0.0 + b0 * r0t[i]) + b1 * r1t[i]) + b2 * r2t[i] + b3 * r3t[i];
                }
            }

            let mut all_ok = true;
            let mut all_inv_ok = true;
            for &w in &sw[..s] {
                all_ok &= w.is_finite() && w != 0.0;
                all_inv_ok &= w.abs() > 1e-300;
            }
            if !all_ok {
                return Err(NurbsError::ZeroRationalDenominator {
                    u: self.us[local_u],
                });
            }

            let dst_off = local_u * self.row_out_stride + self.tile_out_offset;
            let out_row = &mut self.out_block[dst_off..dst_off + s * 3];
            if all_inv_ok {
                let (wv, wt) = S::as_simd_f64s(&sw[..s]);
                let (iv, it) = S::as_mut_simd_f64s(&mut inv_w[..s]);
                for i in 0..iv.len() {
                    iv[i] = simd.div_f64s(v_one, wv[i]);
                }
                for i in 0..it.len() {
                    it[i] = 1.0 / wt[i];
                }
                for (j, pt) in out_row.chunks_exact_mut(3).enumerate() {
                    let iw = inv_w[j];
                    pt[0] = sx[j] * iw;
                    pt[1] = sy[j] * iw;
                    pt[2] = sz[j] * iw;
                }
            } else {
                for (j, pt) in out_row.chunks_exact_mut(3).enumerate() {
                    let wj = sw[j];
                    pt[0] = sx[j] / wj;
                    pt[1] = sy[j] / wj;
                    pt[2] = sz[j] / wj;
                }
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn contract_grid_tile_cubic_bs_d3(
    nu_vals: &[f64],
    compact_first_u: &[usize],
    r_tile: &[f64],
    tile_len: usize,
    row_out_stride: usize,
    tile_out_offset: usize,
    out_block: &mut [f64],
) {
    Arch::new().dispatch(GridTileCubicBsD3 {
        nu_vals,
        compact_first_u,
        r_tile,
        tile_len,
        row_out_stride,
        tile_out_offset,
        out_block,
    });
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn contract_grid_tile_cubic_rat_d3(
    us: &[f64],
    nu_vals: &[f64],
    compact_first_u: &[usize],
    r_tile: &[f64],
    tile_len: usize,
    row_out_stride: usize,
    tile_out_offset: usize,
    out_block: &mut [f64],
) -> Result<(), NurbsError> {
    Arch::new().dispatch(GridTileCubicRatD3 {
        us,
        nu_vals,
        compact_first_u,
        r_tile,
        tile_len,
        row_out_stride,
        tile_out_offset,
        out_block,
    })
}

// The first control can be inactive, even for nonzero derivatives.
// Centering on it then subtracting nearly equal large offsets can
// destroy every significant bit of a well-conditioned local result.
#[inline]
pub(crate) fn dominant_basis(basis: &[f64]) -> usize {
    let mut anchor = 0;
    for j in 1..basis.len() {
        if basis[j].abs() > basis[anchor].abs() {
            anchor = j;
        }
    }
    anchor
}

struct ContractBasisDersTile<'a> {
    anchors: &'a [usize],
    spans: &'a [usize],
    ders: &'a [f64],
    ctrlpts: &'a [f64],
    degree: usize,
    du: usize,
    order: usize,
    dim: usize,
    out: &'a mut [f64],
}

impl WithSimd for ContractBasisDersTile<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let p = self.degree;
        let basis_stride = p + 1;
        let du1 = self.du + 1;
        let ders_sample_stride = du1 * basis_stride;
        let dim = self.dim;
        let sample_out_stride = (self.order + 1) * dim;
        let zero_tail = self.order > self.du;
        let tail_off = du1 * dim;

        for (i, &span) in self.spans.iter().enumerate() {
            let first_cp = span - p;
            let ders_sample = &self.ders[i * ders_sample_stride..(i + 1) * ders_sample_stride];
            let sample_out = &mut self.out[i * sample_out_stride..(i + 1) * sample_out_stride];
            {
                let row_out = &mut sample_out[..dim];
                let ders_row = &ders_sample[..basis_stride];
                let (ov, ot) = S::as_mut_simd_f64s(row_out);
                let mut initialized = false;
                for (j, &nd) in ders_row.iter().enumerate() {
                    if nd == 0.0 {
                        continue;
                    }
                    let cp_off = (first_cp + j) * dim;
                    let cp = &self.ctrlpts[cp_off..cp_off + dim];
                    let (cv, ct) = S::as_simd_f64s(cp);
                    let vnd = simd.splat_f64s(nd);
                    if !initialized {
                        for idx in 0..ov.len() {
                            ov[idx] = simd.mul_f64s(vnd, cv[idx]);
                        }
                        for idx in 0..ot.len() {
                            ot[idx] = nd * ct[idx];
                        }
                        initialized = true;
                    } else {
                        for idx in 0..ov.len() {
                            ov[idx] = simd.add_f64s(ov[idx], simd.mul_f64s(vnd, cv[idx]));
                        }
                        for idx in 0..ot.len() {
                            ot[idx] += nd * ct[idx];
                        }
                    }
                }
                if !initialized {
                    row_out.fill(0.0);
                }
            }

            for k in 1..du1 {
                let row_out = &mut sample_out[k * dim..(k + 1) * dim];
                let ders_row = &ders_sample[k * basis_stride..(k + 1) * basis_stride];
                let anchor = self.anchors[i * self.du + k - 1];
                let offset = (first_cp + anchor) * dim;
                let (c0v, c0t) = S::as_simd_f64s(&self.ctrlpts[offset..offset + dim]);
                let (ov, ot) = S::as_mut_simd_f64s(row_out);
                let mut initialized = false;
                for (j, &nd) in ders_row.iter().enumerate() {
                    if j == anchor || nd == 0.0 {
                        continue;
                    }
                    let cp_off = (first_cp + j) * dim;
                    let cp = &self.ctrlpts[cp_off..cp_off + dim];
                    let (cv, ct) = S::as_simd_f64s(cp);
                    let vnd = simd.splat_f64s(nd);
                    if !initialized {
                        for idx in 0..ov.len() {
                            ov[idx] = simd.mul_f64s(vnd, simd.sub_f64s(cv[idx], c0v[idx]));
                        }
                        for idx in 0..ot.len() {
                            ot[idx] = nd * (ct[idx] - c0t[idx]);
                        }
                        initialized = true;
                    } else {
                        for idx in 0..ov.len() {
                            ov[idx] = simd.add_f64s(
                                ov[idx],
                                simd.mul_f64s(vnd, simd.sub_f64s(cv[idx], c0v[idx])),
                            );
                        }
                        for idx in 0..ot.len() {
                            ot[idx] += nd * (ct[idx] - c0t[idx]);
                        }
                    }
                }
                if !initialized {
                    row_out.fill(0.0);
                }
            }
            if zero_tail {
                sample_out[tail_off..].fill(0.0);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn contract_basis_ders_tile(
    anchors: &[usize],
    spans: &[usize],
    ders: &[f64],
    ctrlpts: &[f64],
    degree: usize,
    du: usize,
    order: usize,
    dim: usize,
    out: &mut [f64],
) {
    Arch::new().dispatch(ContractBasisDersTile {
        anchors,
        spans,
        ders,
        ctrlpts,
        degree,
        du,
        order,
        dim,
        out,
    });
}
