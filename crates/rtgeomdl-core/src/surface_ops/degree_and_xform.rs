use super::{restore_scaled_weights, transpose_flat_grid, HomogSurface};
use crate::basis::find_span_mult;
use crate::curve::NurbsCurve;
use crate::curve_ops::{
    degree_reduce_kernel, elevate_degree_kernel, eval_corner_cut_kernel, remove_knot_kernel,
    reverse_kernel, unshift_points,
};
use crate::error::NurbsError;
use crate::homog::{geometric_weight_scale, lift_strided_scaled, project_strided};
use crate::knot::is_clamped;
use crate::surface::NurbsSurface;

fn remap_knots_linear(
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
    s_min: f64,
    s_max: f64,
) -> Result<Vec<f64>, NurbsError> {
    if !s_min.is_finite() || !s_max.is_finite() || s_min >= s_max {
        return Err(NurbsError::DegenerateDomain {
            start: s_min,
            end: s_max,
        });
    }
    let u_min = knots[degree];
    let u_max = knots[num_ctrlpts];
    let du = u_max - u_min;
    let ds = s_max - s_min;
    let mut new_knots: Vec<f64> = knots
        .iter()
        .map(|&u| {
            let t = if du.is_finite() {
                let num = u - u_min;
                if num.is_finite() {
                    num / du
                } else {
                    (0.5 * u - 0.5 * u_min) / (0.5 * du)
                }
            } else {
                (0.5 * u - 0.5 * u_min) / (0.5 * u_max - 0.5 * u_min)
            };
            if ds.is_finite() {
                s_min + t * ds
            } else {
                let h = t * (0.5 * s_max - 0.5 * s_min);
                (s_min + h) + h
            }
        })
        .collect();
    if is_clamped(knots, degree) {
        for k in &mut new_knots[..=degree] {
            *k = s_min;
        }
        for k in &mut new_knots[num_ctrlpts..] {
            *k = s_max;
        }
    } else {
        new_knots[degree] = s_min;
        new_knots[num_ctrlpts] = s_max;
    }
    Ok(new_knots)
}

impl NurbsSurface {
    pub fn remove_knot_u(
        &self,
        u: f64,
        num: usize,
        tol: f64,
    ) -> Result<(NurbsSurface, usize), NurbsError> {
        if !u.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "u",
                index: 0,
                value: u,
            });
        }
        if !tol.is_finite() || tol < 0.0 {
            return Err(NurbsError::InvalidRange {
                reason: "knot removal tolerance must be finite and non-negative",
            });
        }
        let (u_min, u_max) = self.domain_u();
        if num == 0 || u <= u_min || u >= u_max {
            return Ok((self.clone(), 0));
        }

        let p = self.degree_u();
        let n = self.num_ctrlpts_u() - 1;
        let (r, s) = find_span_mult(n, p, u, self.knots_u())?;
        if s == 0 || self.knots_u()[r] != u {
            return Ok((self.clone(), 0));
        }

        let (hs, metric) = HomogSurface::from_surface_centered(self)?;
        let (out, removed) = hs.apply_u(|pw, ncomp, knots, deg| {
            let (npw, nkn, rem) = remove_knot_kernel(pw, ncomp, knots, deg, r, s, num, tol, metric)?;
            Ok((npw, nkn, deg, rem))
        })?;
        if removed == 0 {
            return Ok((self.clone(), 0));
        }
        Ok((out.to_surface()?, removed))
    }

    pub fn remove_knot_v(
        &self,
        v: f64,
        num: usize,
        tol: f64,
    ) -> Result<(NurbsSurface, usize), NurbsError> {
        if !v.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "v",
                index: 0,
                value: v,
            });
        }
        if !tol.is_finite() || tol < 0.0 {
            return Err(NurbsError::InvalidRange {
                reason: "knot removal tolerance must be finite and non-negative",
            });
        }
        let (v_min, v_max) = self.domain_v();
        if num == 0 || v <= v_min || v >= v_max {
            return Ok((self.clone(), 0));
        }

        let q = self.degree_v();
        let n = self.num_ctrlpts_v() - 1;
        let (r, s) = find_span_mult(n, q, v, self.knots_v()).map_err(NurbsError::on_v_axis)?;
        if s == 0 || self.knots_v()[r] != v {
            return Ok((self.clone(), 0));
        }

        let (hs, metric) = HomogSurface::from_surface_centered(self)?;
        let (out, removed) = hs.apply_v(|pw, ncomp, knots, deg| {
            let (npw, nkn, rem) = remove_knot_kernel(pw, ncomp, knots, deg, r, s, num, tol, metric)?;
            Ok((npw, nkn, deg, rem))
        })?;
        if removed == 0 {
            return Ok((self.clone(), 0));
        }
        Ok((out.to_surface()?, removed))
    }

    pub fn elevate_degree_u(&self, times: usize) -> Result<NurbsSurface, NurbsError> {
        if times == 0 {
            if !self.is_clamped_u() {
                return Err(NurbsError::UnclampedKnots);
            }
            return Ok(self.clone());
        }
        let (hs, metric) = HomogSurface::from_surface_centered(self)?;
        let (out, ()) = hs.apply_u(|pw, ncomp, knots, deg| {
            let (npw, nkn) = elevate_degree_kernel(pw, ncomp, knots, deg, times, metric)?;
            Ok((npw, nkn, deg + times, ()))
        })?;
        out.to_surface()
    }

    pub fn elevate_degree_v(&self, times: usize) -> Result<NurbsSurface, NurbsError> {
        if times == 0 {
            if !self.is_clamped_v() {
                return Err(NurbsError::UnclampedKnots);
            }
            return Ok(self.clone());
        }
        let (hs, metric) = HomogSurface::from_surface_centered(self)?;
        let (out, ()) = hs.apply_v(|pw, ncomp, knots, deg| {
            let (npw, nkn) = elevate_degree_kernel(pw, ncomp, knots, deg, times, metric)?;
            Ok((npw, nkn, deg + times, ()))
        })?;
        out.to_surface()
    }

    pub fn degree_reduce_u(&self, tol: f64) -> Result<(NurbsSurface, f64), NurbsError> {
        if !tol.is_finite() || tol < 0.0 {
            return Err(NurbsError::InvalidRange {
                reason: "degree reduction tolerance must be finite and non-negative",
            });
        }
        let (hs, metric) = HomogSurface::from_surface_centered(self)?;
        let (out, max_err) = hs.apply_u(|pw, ncomp, knots, deg| {
            let (npw, nkn, err) = degree_reduce_kernel(pw, ncomp, knots, deg, tol, metric)?;
            Ok((npw, nkn, deg - 1, err))
        })?;
        Ok((out.to_surface()?, max_err))
    }

    pub fn degree_reduce_v(&self, tol: f64) -> Result<(NurbsSurface, f64), NurbsError> {
        if !tol.is_finite() || tol < 0.0 {
            return Err(NurbsError::InvalidRange {
                reason: "degree reduction tolerance must be finite and non-negative",
            });
        }
        let (hs, metric) = HomogSurface::from_surface_centered(self)?;
        let (out, max_err) = hs.apply_v(|pw, ncomp, knots, deg| {
            let (npw, nkn, err) = degree_reduce_kernel(pw, ncomp, knots, deg, tol, metric)?;
            Ok((npw, nkn, deg - 1, err))
        })?;
        Ok((out.to_surface()?, max_err))
    }

    pub fn reverse_u(&self) -> Result<NurbsSurface, NurbsError> {
        let hs = HomogSurface::from_surface(self)?;
        let (out, ()) = hs.apply_u(|pw, ncomp, knots, deg| {
            let (npw, nkn) = reverse_kernel(pw, ncomp, knots, deg)?;
            Ok((npw, nkn, deg, ()))
        })?;
        out.to_surface()
    }

    pub fn reverse_v(&self) -> Result<NurbsSurface, NurbsError> {
        let hs = HomogSurface::from_surface(self)?;
        let (out, ()) = hs.apply_v(|pw, ncomp, knots, deg| {
            let (npw, nkn) = reverse_kernel(pw, ncomp, knots, deg)?;
            Ok((npw, nkn, deg, ()))
        })?;
        out.to_surface()
    }

    pub fn swap_uv(&self) -> Result<NurbsSurface, NurbsError> {
        let nu = self.num_ctrlpts_u();
        let nv = self.num_ctrlpts_v();
        let dim = self.dim();
        let ctrlpts = transpose_flat_grid(self.ctrlpts(), nu, nv, dim);
        let weights = self.weights().map(|w| transpose_flat_grid(w, nu, nv, 1));
        NurbsSurface::new(
            self.degree_v(),
            self.degree_u(),
            nv,
            nu,
            dim,
            ctrlpts,
            self.knots_v().to_vec(),
            self.knots_u().to_vec(),
            weights,
        )
    }

    pub fn reparameterize_linear_u(
        &self,
        s_min: f64,
        s_max: f64,
    ) -> Result<NurbsSurface, NurbsError> {
        let new_knots_u = remap_knots_linear(
            self.knots_u(),
            self.degree_u(),
            self.num_ctrlpts_u(),
            s_min,
            s_max,
        )?;
        NurbsSurface::new(
            self.degree_u(),
            self.degree_v(),
            self.num_ctrlpts_u(),
            self.num_ctrlpts_v(),
            self.dim(),
            self.ctrlpts().to_vec(),
            new_knots_u,
            self.knots_v().to_vec(),
            self.weights().map(|w| w.to_vec()),
        )
    }

    pub fn reparameterize_linear_v(
        &self,
        t_min: f64,
        t_max: f64,
    ) -> Result<NurbsSurface, NurbsError> {
        let new_knots_v = remap_knots_linear(
            self.knots_v(),
            self.degree_v(),
            self.num_ctrlpts_v(),
            t_min,
            t_max,
        )?;
        NurbsSurface::new(
            self.degree_u(),
            self.degree_v(),
            self.num_ctrlpts_u(),
            self.num_ctrlpts_v(),
            self.dim(),
            self.ctrlpts().to_vec(),
            self.knots_u().to_vec(),
            new_knots_v,
            self.weights().map(|w| w.to_vec()),
        )
    }

    pub fn transform_affine(
        &self,
        matrix: &[f64],
        translation: &[f64],
    ) -> Result<NurbsSurface, NurbsError> {
        let dim = self.dim();
        if matrix.len() != dim * dim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: dim * dim,
                actual: matrix.len(),
            });
        }
        if translation.len() != dim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: dim,
                actual: translation.len(),
            });
        }
        for (idx, &v) in matrix.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "affine_matrix",
                    index: idx,
                    value: v,
                });
            }
        }
        for (idx, &v) in translation.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "translation",
                    index: idx,
                    value: v,
                });
            }
        }

        let n_total = self.num_ctrlpts_u() * self.num_ctrlpts_v();
        let src = self.ctrlpts();
        let mut out_ctrlpts = vec![0.0_f64; src.len()];
        for i in 0..n_total {
            let p_in = &src[i * dim..(i + 1) * dim];
            let p_out = &mut out_ctrlpts[i * dim..(i + 1) * dim];
            for r in 0..dim {
                let row = &matrix[r * dim..(r + 1) * dim];
                let mut acc = translation[r];
                for c in 0..dim {
                    acc += row[c] * p_in[c];
                }
                p_out[r] = acc;
            }
        }

        NurbsSurface::new(
            self.degree_u(),
            self.degree_v(),
            self.num_ctrlpts_u(),
            self.num_ctrlpts_v(),
            dim,
            out_ctrlpts,
            self.knots_u().to_vec(),
            self.knots_v().to_vec(),
            self.weights().map(|w| w.to_vec()),
        )
    }

    pub fn transform_projective(&self, matrix: &[f64]) -> Result<NurbsSurface, NurbsError> {
        let dim = self.dim();
        let hdim = dim + 1;
        if matrix.len() != hdim * hdim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: hdim * hdim,
                actual: matrix.len(),
            });
        }
        for (idx, &v) in matrix.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "projective_matrix",
                    index: idx,
                    value: v,
                });
            }
        }

        let n_total = self.num_ctrlpts_u() * self.num_ctrlpts_v();
        let mut pw_in = vec![0.0_f64; n_total * hdim];
        let w_scale = match self.weights() {
            Some(w) => {
                let ws = geometric_weight_scale(w)?;
                lift_strided_scaled(self.ctrlpts(), w, dim, None, ws, &mut pw_in)?;
                ws
            }
            None => {
                let ones = vec![1.0_f64; n_total];
                lift_strided_scaled(self.ctrlpts(), &ones, dim, None, 1.0, &mut pw_in)?;
                1.0
            }
        };

        let mut pw_out = vec![0.0_f64; n_total * hdim];
        for i in 0..n_total {
            let v_in = &pw_in[i * hdim..(i + 1) * hdim];
            let v_out = &mut pw_out[i * hdim..(i + 1) * hdim];
            for r in 0..hdim {
                let row = &matrix[r * hdim..(r + 1) * hdim];
                let mut acc = 0.0;
                for c in 0..hdim {
                    acc += row[c] * v_in[c];
                }
                v_out[r] = acc;
            }
        }

        let mut out_ctrlpts = vec![0.0_f64; n_total * dim];
        let mut out_weights = vec![0.0_f64; n_total];
        project_strided(&pw_out, dim, &mut out_ctrlpts, &mut out_weights)?;
        restore_scaled_weights(&mut out_weights, w_scale);

        let w0 = out_weights[0];
        let all_equal = out_weights
            .iter()
            .all(|&w| (w - w0).abs() <= 1e-14 * w0.abs());
        let weights_opt = if all_equal && !self.is_rational() {
            None
        } else {
            Some(out_weights)
        };

        NurbsSurface::new(
            self.degree_u(),
            self.degree_v(),
            self.num_ctrlpts_u(),
            self.num_ctrlpts_v(),
            dim,
            out_ctrlpts,
            self.knots_u().to_vec(),
            self.knots_v().to_vec(),
            weights_opt,
        )
    }

    pub fn extract_iso_u(&self, u: f64) -> Result<NurbsCurve, NurbsError> {
        let hs = HomogSurface::from_surface(self)?;
        let ncomp = hs.nv * hs.chunk_len();
        let row_pw = eval_corner_cut_kernel(&hs.pw, ncomp, &hs.knots_u, hs.degree_u, u)?;
        if !hs.rational {
            return NurbsCurve::new(hs.degree_v, hs.dim, row_pw, hs.knots_v, None);
        }
        let mut ctrlpts = vec![0.0_f64; hs.nv * hs.dim];
        let mut weights = vec![0.0_f64; hs.nv];
        project_strided(&row_pw, hs.dim, &mut ctrlpts, &mut weights)?;
        if let Some(ref orig) = hs.origin {
            unshift_points(&mut ctrlpts, hs.dim, orig);
        }
        restore_scaled_weights(&mut weights, hs.w_scale);
        NurbsCurve::new(hs.degree_v, hs.dim, ctrlpts, hs.knots_v, Some(weights))
    }

    pub fn extract_iso_v(&self, v: f64) -> Result<NurbsCurve, NurbsError> {
        let hs = HomogSurface::from_surface(self)?;
        let chunk_len = hs.chunk_len();
        let pw_t = transpose_flat_grid(&hs.pw, hs.nu, hs.nv, chunk_len);
        let ncomp = hs.nu * chunk_len;
        let col_pw = eval_corner_cut_kernel(&pw_t, ncomp, &hs.knots_v, hs.degree_v, v).map_err(NurbsError::on_v_axis)?;
        if !hs.rational {
            return NurbsCurve::new(hs.degree_u, hs.dim, col_pw, hs.knots_u, None);
        }
        let mut ctrlpts = vec![0.0_f64; hs.nu * hs.dim];
        let mut weights = vec![0.0_f64; hs.nu];
        project_strided(&col_pw, hs.dim, &mut ctrlpts, &mut weights)?;
        if let Some(ref orig) = hs.origin {
            unshift_points(&mut ctrlpts, hs.dim, orig);
        }
        restore_scaled_weights(&mut weights, hs.w_scale);
        NurbsCurve::new(hs.degree_u, hs.dim, ctrlpts, hs.knots_u, Some(weights))
    }
}
