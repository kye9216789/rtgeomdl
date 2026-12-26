use super::{transpose_flat_grid, HomogSurface};
use crate::basis::find_span_mult;
use crate::curve_ops::{
    clamp_kernel, decompose_bezier_kernel, insert_knot_kernel, refine_knots_kernel, unclamp_kernel,
};
use crate::error::NurbsError;
use crate::knot::is_periodic_knots;
use crate::param::dist;
use crate::surface::NurbsSurface;

// Once a knot reaches degree multiplicity, its two pieces share one
// control point. A fully repeated knot already has distinct endpoint controls.
fn split_refined_knots(
    knots: &[f64],
    degree: usize,
    span: usize,
    mult: usize,
    t: f64,
) -> (usize, usize, Vec<f64>, Vec<f64>) {
    let right_start = span - degree;
    if mult > degree {
        (
            right_start,
            right_start,
            knots[..=span].to_vec(),
            knots[right_start..].to_vec(),
        )
    } else {
        let mut left = knots[..=span].to_vec();
        left.push(t);
        let mut right = Vec::with_capacity(knots.len() - right_start);
        right.push(t);
        right.extend_from_slice(&knots[right_start + 1..]);
        (right_start + 1, right_start, left, right)
    }
}

impl NurbsSurface {
    pub fn is_periodic_u(&self, tol: f64) -> bool {
        let p = self.degree_u();
        let nu = self.num_ctrlpts_u();
        let nv = self.num_ctrlpts_v();
        if nu < 2 * p || !is_periodic_knots(self.knots_u(), p, tol) {
            return false;
        }
        let dim = self.dim();
        let ctrlpts = self.ctrlpts();
        let wrap_start = nu - p;
        for i in 0..p {
            for j in 0..nv {
                let idx_a = i * nv + j;
                let idx_b = (wrap_start + i) * nv + j;
                let a = &ctrlpts[idx_a * dim..(idx_a + 1) * dim];
                let b = &ctrlpts[idx_b * dim..(idx_b + 1) * dim];
                if dist(a, b) > tol {
                    return false;
                }
                if let Some(w) = self.weights() {
                    if (w[idx_a] - w[idx_b]).abs() > tol {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub fn is_periodic_v(&self, tol: f64) -> bool {
        let q = self.degree_v();
        let nu = self.num_ctrlpts_u();
        let nv = self.num_ctrlpts_v();
        if nv < 2 * q || !is_periodic_knots(self.knots_v(), q, tol) {
            return false;
        }
        let dim = self.dim();
        let ctrlpts = self.ctrlpts();
        let wrap_start = nv - q;
        for i in 0..nu {
            for j in 0..q {
                let idx_a = i * nv + j;
                let idx_b = i * nv + wrap_start + j;
                let a = &ctrlpts[idx_a * dim..(idx_a + 1) * dim];
                let b = &ctrlpts[idx_b * dim..(idx_b + 1) * dim];
                if dist(a, b) > tol {
                    return false;
                }
                if let Some(w) = self.weights() {
                    if (w[idx_a] - w[idx_b]).abs() > tol {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub fn insert_knot_u(&self, u: f64, times: usize) -> Result<NurbsSurface, NurbsError> {
        let (u_min, u_max) = self.domain_u();
        if !u.is_finite() || u < u_min || u > u_max {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
        if times == 0 || (self.is_clamped_u() && (u == u_min || u == u_max)) {
            return Ok(self.clone());
        }
        let hs = HomogSurface::from_surface(self)?;
        let (out, ()) = hs.apply_u(|pw, ncomp, knots, deg| {
            let (npw, nkn) = insert_knot_kernel(pw, ncomp, knots, deg, u, times)?;
            Ok((npw, nkn, deg, ()))
        })?;
        out.to_surface()
    }

    pub fn insert_knot_v(&self, v: f64, times: usize) -> Result<NurbsSurface, NurbsError> {
        let (v_min, v_max) = self.domain_v();
        if !v.is_finite() || v < v_min || v > v_max {
            return Err(NurbsError::ParameterVOutOfDomain {
                v,
                start: v_min,
                end: v_max,
            });
        }
        if times == 0 || (self.is_clamped_v() && (v == v_min || v == v_max)) {
            return Ok(self.clone());
        }
        let hs = HomogSurface::from_surface(self)?;
        let (out, ()) = hs.apply_v(|pw, ncomp, knots, deg| {
            let (npw, nkn) = insert_knot_kernel(pw, ncomp, knots, deg, v, times)?;
            Ok((npw, nkn, deg, ()))
        })?;
        out.to_surface()
    }

    pub fn refine_knots_u(&self, new_knots: &[f64]) -> Result<NurbsSurface, NurbsError> {
        if new_knots.is_empty() {
            return Ok(self.clone());
        }
        let hs = HomogSurface::from_surface(self)?;
        let (out, ()) = hs.apply_u(|pw, ncomp, knots, deg| {
            let (npw, nkn) = refine_knots_kernel(pw, ncomp, knots, deg, new_knots)?;
            Ok((npw, nkn, deg, ()))
        })?;
        out.to_surface()
    }

    pub fn refine_knots_v(&self, new_knots: &[f64]) -> Result<NurbsSurface, NurbsError> {
        if new_knots.is_empty() {
            return Ok(self.clone());
        }
        let hs = HomogSurface::from_surface(self)?;
        let (out, ()) = hs.apply_v(|pw, ncomp, knots, deg| {
            let (npw, nkn) = refine_knots_kernel(pw, ncomp, knots, deg, new_knots)?;
            Ok((npw, nkn, deg, ()))
        })?;
        out.to_surface()
    }

    pub fn refine_knots(
        &self,
        new_knots_u: &[f64],
        new_knots_v: &[f64],
    ) -> Result<NurbsSurface, NurbsError> {
        if new_knots_u.is_empty() && new_knots_v.is_empty() {
            return Ok(self.clone());
        }
        let mut hs = HomogSurface::from_surface(self)?;
        if !new_knots_u.is_empty() {
            let (next, ()) = hs.apply_u(|pw, ncomp, knots, deg| {
                let (npw, nkn) = refine_knots_kernel(pw, ncomp, knots, deg, new_knots_u)?;
                Ok((npw, nkn, deg, ()))
            })?;
            hs = next;
        }
        if !new_knots_v.is_empty() {
            let (next, ()) = hs.apply_v(|pw, ncomp, knots, deg| {
                let (npw, nkn) = refine_knots_kernel(pw, ncomp, knots, deg, new_knots_v)?;
                Ok((npw, nkn, deg, ()))
            })?;
            hs = next;
        }
        hs.to_surface()
    }

    pub fn split_u(&self, u: f64) -> Result<(NurbsSurface, NurbsSurface), NurbsError> {
        let (u_min, u_max) = self.domain_u();
        if !u.is_finite() || u <= u_min || u >= u_max {
            return Err(NurbsError::InvalidRange {
                reason: "split parameter must lie strictly inside the surface u domain",
            });
        }
        let p = self.degree_u();
        let n = self.num_ctrlpts_u() - 1;
        let (k, s) = find_span_mult(n, p, u, self.knots_u())?;
        let r = p.saturating_sub(s);

        let hs = HomogSurface::from_surface(self)?;
        let ncomp = hs.nv * hs.chunk_len();
        let (ins_pw, ins_knots) = insert_knot_kernel(&hs.pw, ncomp, &hs.knots_u, p, u, r)?;

        let (left_nu, right_start, left_knots, right_knots) =
            split_refined_knots(&ins_knots, p, k + r, s + r, u);
        let left_pw = ins_pw[..left_nu * ncomp].to_vec();
        let right_pw = ins_pw[right_start * ncomp..].to_vec();
        let right_nu = right_pw.len() / ncomp;

        let left = HomogSurface {
            degree_u: p,
            degree_v: hs.degree_v,
            dim: hs.dim,
            rational: hs.rational,
            nu: left_nu,
            nv: hs.nv,
            pw: left_pw,
            knots_u: left_knots,
            knots_v: hs.knots_v.clone(),
            origin: hs.origin.clone(),
            w_scale: hs.w_scale,
        }
        .to_surface()?;
        let right = HomogSurface {
            degree_u: p,
            degree_v: hs.degree_v,
            dim: hs.dim,
            rational: hs.rational,
            nu: right_nu,
            nv: hs.nv,
            pw: right_pw,
            knots_u: right_knots,
            knots_v: hs.knots_v,
            origin: hs.origin,
            w_scale: hs.w_scale,
        }
        .to_surface()?;
        Ok((left, right))
    }

    pub fn split_v(&self, v: f64) -> Result<(NurbsSurface, NurbsSurface), NurbsError> {
        let (v_min, v_max) = self.domain_v();
        if !v.is_finite() || v <= v_min || v >= v_max {
            return Err(NurbsError::InvalidRange {
                reason: "split parameter must lie strictly inside the surface v domain",
            });
        }
        let q = self.degree_v();
        let n = self.num_ctrlpts_v() - 1;
        let (k, s) = find_span_mult(n, q, v, self.knots_v()).map_err(NurbsError::on_v_axis)?;
        let r = q.saturating_sub(s);

        let hs = HomogSurface::from_surface(self)?;
        let chunk_len = hs.chunk_len();
        let pw_t = transpose_flat_grid(&hs.pw, hs.nu, hs.nv, chunk_len);
        let ncomp = hs.nu * chunk_len;
        let (ins_pw_t, ins_knots) = insert_knot_kernel(&pw_t, ncomp, &hs.knots_v, q, v, r)?;

        let (left_nv, right_start, left_knots, right_knots) =
            split_refined_knots(&ins_knots, q, k + r, s + r, v);
        let left_pw = transpose_flat_grid(&ins_pw_t[..left_nv * ncomp], left_nv, hs.nu, chunk_len);
        let right_pw_t = &ins_pw_t[right_start * ncomp..];
        let right_nv = right_pw_t.len() / ncomp;
        let right_pw = transpose_flat_grid(right_pw_t, right_nv, hs.nu, chunk_len);

        let left = HomogSurface {
            degree_u: hs.degree_u,
            degree_v: q,
            dim: hs.dim,
            rational: hs.rational,
            nu: hs.nu,
            nv: left_nv,
            pw: left_pw,
            knots_u: hs.knots_u.clone(),
            knots_v: left_knots,
            origin: hs.origin.clone(),
            w_scale: hs.w_scale,
        }
        .to_surface()?;
        let right = HomogSurface {
            degree_u: hs.degree_u,
            degree_v: q,
            dim: hs.dim,
            rational: hs.rational,
            nu: hs.nu,
            nv: right_nv,
            pw: right_pw,
            knots_u: hs.knots_u,
            knots_v: right_knots,
            origin: hs.origin,
            w_scale: hs.w_scale,
        }
        .to_surface()?;
        Ok((left, right))
    }

    pub fn decompose_bezier(&self) -> Result<Vec<Vec<NurbsSurface>>, NurbsError> {
        if !self.is_clamped_u() || !self.is_clamped_v() {
            return Err(NurbsError::UnclampedKnots);
        }
        let hs = HomogSurface::from_surface(self)?;
        let p = hs.degree_u;
        let q = hs.degree_v;
        let chunk_len = hs.chunk_len();
        let ncomp_u = hs.nv * chunk_len;
        let u_segs = decompose_bezier_kernel(&hs.pw, ncomp_u, &hs.knots_u, p)?;
        let ncomp_v = (p + 1) * chunk_len;

        let mut grid = Vec::with_capacity(u_segs.len());
        for u_seg in u_segs {
            let mut knots_u = Vec::with_capacity(2 * (p + 1));
            knots_u.extend(std::iter::repeat_n(u_seg.u0, p + 1));
            knots_u.extend(std::iter::repeat_n(u_seg.u1, p + 1));

            let strip_t = transpose_flat_grid(&u_seg.pw, p + 1, hs.nv, chunk_len);
            let v_segs = decompose_bezier_kernel(&strip_t, ncomp_v, &hs.knots_v, q)?;
            let mut row = Vec::with_capacity(v_segs.len());
            for v_seg in v_segs {
                let patch_pw = transpose_flat_grid(&v_seg.pw, q + 1, p + 1, chunk_len);
                let mut knots_v = Vec::with_capacity(2 * (q + 1));
                knots_v.extend(std::iter::repeat_n(v_seg.u0, q + 1));
                knots_v.extend(std::iter::repeat_n(v_seg.u1, q + 1));
                let patch = HomogSurface {
                    degree_u: p,
                    degree_v: q,
                    dim: hs.dim,
                    rational: hs.rational,
                    nu: p + 1,
                    nv: q + 1,
                    pw: patch_pw,
                    knots_u: knots_u.clone(),
                    knots_v,
                    origin: hs.origin.clone(),
                    w_scale: hs.w_scale,
                }
                .to_surface()?;
                row.push(patch);
            }
            grid.push(row);
        }
        Ok(grid)
    }

    pub fn clamp_u(&self) -> Result<NurbsSurface, NurbsError> {
        if self.is_clamped_u() {
            return Ok(self.clone());
        }
        let hs = HomogSurface::from_surface(self)?;
        let (out, ()) = hs.apply_u(|pw, ncomp, knots, deg| {
            let (npw, nkn) = clamp_kernel(pw, ncomp, knots, deg)?;
            Ok((npw, nkn, deg, ()))
        })?;
        out.to_surface()
    }

    pub fn clamp_v(&self) -> Result<NurbsSurface, NurbsError> {
        if self.is_clamped_v() {
            return Ok(self.clone());
        }
        let hs = HomogSurface::from_surface(self)?;
        let (out, ()) = hs.apply_v(|pw, ncomp, knots, deg| {
            let (npw, nkn) = clamp_kernel(pw, ncomp, knots, deg)?;
            Ok((npw, nkn, deg, ()))
        })?;
        out.to_surface()
    }

    pub fn clamp(&self) -> Result<NurbsSurface, NurbsError> {
        if self.is_clamped_u() && self.is_clamped_v() {
            return Ok(self.clone());
        }
        let mut hs = HomogSurface::from_surface(self)?;
        if !self.is_clamped_u() {
            let (next, ()) = hs.apply_u(|pw, ncomp, knots, deg| {
                let (npw, nkn) = clamp_kernel(pw, ncomp, knots, deg)?;
                Ok((npw, nkn, deg, ()))
            })?;
            hs = next;
        }
        if !self.is_clamped_v() {
            let (next, ()) = hs.apply_v(|pw, ncomp, knots, deg| {
                let (npw, nkn) = clamp_kernel(pw, ncomp, knots, deg)?;
                Ok((npw, nkn, deg, ()))
            })?;
            hs = next;
        }
        hs.to_surface()
    }

    pub fn unclamp_u(&self) -> Result<NurbsSurface, NurbsError> {
        let hs = HomogSurface::from_surface(self)?;
        let (out, ()) = hs.apply_u(|pw, ncomp, knots, deg| {
            let (npw, nkn) = unclamp_kernel(pw, ncomp, knots, deg)?;
            Ok((npw, nkn, deg, ()))
        })?;
        out.to_surface()
    }

    pub fn unclamp_v(&self) -> Result<NurbsSurface, NurbsError> {
        let hs = HomogSurface::from_surface(self)?;
        let (out, ()) = hs.apply_v(|pw, ncomp, knots, deg| {
            let (npw, nkn) = unclamp_kernel(pw, ncomp, knots, deg)?;
            Ok((npw, nkn, deg, ()))
        })?;
        out.to_surface()
    }

    pub fn unclamp(&self) -> Result<NurbsSurface, NurbsError> {
        let hs = HomogSurface::from_surface(self)?;
        let (hs_u, ()) = hs.apply_u(|pw, ncomp, knots, deg| {
            let (npw, nkn) = unclamp_kernel(pw, ncomp, knots, deg)?;
            Ok((npw, nkn, deg, ()))
        })?;
        let (hs_uv, ()) = hs_u.apply_v(|pw, ncomp, knots, deg| {
            let (npw, nkn) = unclamp_kernel(pw, ncomp, knots, deg)?;
            Ok((npw, nkn, deg, ()))
        })?;
        hs_uv.to_surface()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_full_multiplicity_in_both_directions() {
        let knots = vec![0., 0., 0.5, 0.5, 1., 1.];
        let mut points = Vec::new();
        for x in [0., 1., 10., 11.] {
            for y in [0., 1., 20., 21.] {
                points.extend([x, y, x + 2. * y]);
            }
        }
        let surface =
            NurbsSurface::new(1, 1, 4, 4, 3, points, knots.clone(), knots.clone(), None).unwrap();
        for along_u in [true, false] {
            let (left, right) = if along_u {
                surface.split_u(0.5)
            } else {
                surface.split_v(0.5)
            }
            .unwrap();
            for (patch, lo, hi, jump) in [
                (left, 0., 0.5, 0.),
                (right, 0.5, 1., if along_u { 9. } else { 19. }),
            ] {
                let (split_knots, other_knots) = if along_u {
                    (patch.knots_u(), patch.knots_v())
                } else {
                    (patch.knots_v(), patch.knots_u())
                };
                assert_eq!(split_knots, &[lo, lo, hi, hi]);
                assert_eq!(other_knots, knots);
                for t in [lo, 0.5 * (lo + hi), hi] {
                    for (s, other_jump) in [(0.25, 0.), (0.75, if along_u { 19. } else { 9. })] {
                        let split_coord = 2. * t + jump;
                        let other_coord = 2. * s + other_jump;
                        let (u, v, x, y) = if along_u {
                            (t, s, split_coord, other_coord)
                        } else {
                            (s, t, other_coord, split_coord)
                        };
                        let point = patch.eval(u, v).unwrap();
                        for (actual, expected) in point.iter().zip([x, y, x + 2. * y]) {
                            assert!((actual - expected).abs() < 1e-13);
                        }
                    }
                }
            }
        }
    }
}
