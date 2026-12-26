mod degree_and_xform;
mod knots;
#[cfg(test)]
mod tests;

use crate::curve_ops::{center_points, unshift_points, ChunkMetric};
use crate::error::NurbsError;
use crate::homog::{geometric_weight_scale, lift_strided_scaled, project_strided};
use crate::param::norm;
use crate::surface::NurbsSurface;

pub(super) struct HomogSurface {
    pub(super) degree_u: usize,
    pub(super) degree_v: usize,
    pub(super) dim: usize,
    pub(super) rational: bool,
    pub(super) nu: usize,
    pub(super) nv: usize,
    pub(super) pw: Vec<f64>,
    pub(super) knots_u: Vec<f64>,
    pub(super) knots_v: Vec<f64>,
    pub(super) origin: Option<Vec<f64>>,
    pub(super) w_scale: f64,
}

pub(super) fn restore_scaled_weights(weights: &mut [f64], w_scale: f64) {
    if w_scale != 1.0
        && w_scale.is_finite()
        && w_scale > 0.0
        && weights.iter().all(|&w| {
            let r = w * w_scale;
            r.is_finite() && r > 0.0
        })
    {
        for w in weights.iter_mut() {
            *w *= w_scale;
        }
    }
}

impl HomogSurface {
    pub(super) fn from_surface(srf: &NurbsSurface) -> Result<Self, NurbsError> {
        let dim = srf.dim();
        let nu = srf.num_ctrlpts_u();
        let nv = srf.num_ctrlpts_v();
        match srf.weights() {
            Some(weights) => {
                let (shifted, origin, _) = center_points(srf.ctrlpts(), dim);
                let w_scale = geometric_weight_scale(weights)?;
                let mut pw = vec![0.0_f64; nu * nv * (dim + 1)];
                lift_strided_scaled(&shifted, weights, dim, None, w_scale, &mut pw)?;
                Ok(Self {
                    degree_u: srf.degree_u(),
                    degree_v: srf.degree_v(),
                    dim,
                    rational: true,
                    nu,
                    nv,
                    pw,
                    knots_u: srf.knots_u().to_vec(),
                    knots_v: srf.knots_v().to_vec(),
                    origin: Some(origin),
                    w_scale,
                })
            }
            None => Ok(Self {
                degree_u: srf.degree_u(),
                degree_v: srf.degree_v(),
                dim,
                rational: false,
                nu,
                nv,
                pw: srf.ctrlpts().to_vec(),
                knots_u: srf.knots_u().to_vec(),
                knots_v: srf.knots_v().to_vec(),
                origin: None,
                w_scale: 1.0,
            }),
        }
    }

    pub(super) fn from_surface_centered(
        srf: &NurbsSurface,
    ) -> Result<(Self, ChunkMetric), NurbsError> {
        match srf.weights() {
            Some(weights) => {
                let dim = srf.dim();
                let nu = srf.num_ctrlpts_u();
                let nv = srf.num_ctrlpts_v();
                let (shifted, origin, max_radius) = center_points(srf.ctrlpts(), dim);
                let w_scale = geometric_weight_scale(weights)?;
                let w_min = weights
                    .iter()
                    .map(|&w| w / w_scale)
                    .fold(f64::INFINITY, f64::min);
                let mut pw = vec![0.0_f64; nu * nv * (dim + 1)];
                lift_strided_scaled(&shifted, weights, dim, None, w_scale, &mut pw)?;
                let hs = Self {
                    degree_u: srf.degree_u(),
                    degree_v: srf.degree_v(),
                    dim,
                    rational: true,
                    nu,
                    nv,
                    pw,
                    knots_u: srf.knots_u().to_vec(),
                    knots_v: srf.knots_v().to_vec(),
                    origin: Some(origin),
                    w_scale,
                };
                let metric = ChunkMetric {
                    chunk_len: dim + 1,
                    rational: true,
                    global_w_min: w_min,
                    global_max_p: max_radius,
                };
                Ok((hs, metric))
            }
            None => Ok((Self::from_surface(srf)?, surface_chunk_metric(srf))),
        }
    }

    pub(super) fn to_surface(&self) -> Result<NurbsSurface, NurbsError> {
        if !self.rational {
            let mut ctrlpts = self.pw.clone();
            if let Some(ref orig) = self.origin {
                unshift_points(&mut ctrlpts, self.dim, orig);
            }
            return NurbsSurface::new(
                self.degree_u,
                self.degree_v,
                self.nu,
                self.nv,
                self.dim,
                ctrlpts,
                self.knots_u.clone(),
                self.knots_v.clone(),
                None,
            );
        }
        let n_total = self.nu * self.nv;
        let mut ctrlpts = vec![0.0_f64; n_total * self.dim];
        let mut weights = vec![0.0_f64; n_total];
        project_strided(&self.pw, self.dim, &mut ctrlpts, &mut weights)?;
        if let Some(ref orig) = self.origin {
            unshift_points(&mut ctrlpts, self.dim, orig);
        }
        restore_scaled_weights(&mut weights, self.w_scale);
        NurbsSurface::new(
            self.degree_u,
            self.degree_v,
            self.nu,
            self.nv,
            self.dim,
            ctrlpts,
            self.knots_u.clone(),
            self.knots_v.clone(),
            Some(weights),
        )
    }

    #[inline]
    pub(super) fn chunk_len(&self) -> usize {
        self.dim + usize::from(self.rational)
    }

    pub(super) fn apply_u<F, R>(&self, op: F) -> Result<(Self, R), NurbsError>
    where
        F: FnOnce(&[f64], usize, &[f64], usize) -> Result<(Vec<f64>, Vec<f64>, usize, R), NurbsError>,
    {
        let ncomp = self.nv * self.chunk_len();
        let (new_pw, new_knots_u, new_degree_u, extra) =
            op(&self.pw, ncomp, &self.knots_u, self.degree_u)?;
        let new_nu = new_pw.len() / ncomp;
        Ok((
            Self {
                degree_u: new_degree_u,
                degree_v: self.degree_v,
                dim: self.dim,
                rational: self.rational,
                nu: new_nu,
                nv: self.nv,
                pw: new_pw,
                knots_u: new_knots_u,
                knots_v: self.knots_v.clone(),
                origin: self.origin.clone(),
                w_scale: self.w_scale,
            },
            extra,
        ))
    }

    pub(super) fn apply_v<F, R>(&self, op: F) -> Result<(Self, R), NurbsError>
    where
        F: FnOnce(&[f64], usize, &[f64], usize) -> Result<(Vec<f64>, Vec<f64>, usize, R), NurbsError>,
    {
        let chunk_len = self.chunk_len();
        let pw_t = transpose_flat_grid(&self.pw, self.nu, self.nv, chunk_len);
        let ncomp = self.nu * chunk_len;
        let (out_pw_t, new_knots_v, new_degree_v, extra) =
            op(&pw_t, ncomp, &self.knots_v, self.degree_v).map_err(NurbsError::on_v_axis)?;
        let new_nv = out_pw_t.len() / ncomp;
        let out_pw = transpose_flat_grid(&out_pw_t, new_nv, self.nu, chunk_len);
        Ok((
            Self {
                degree_u: self.degree_u,
                degree_v: new_degree_v,
                dim: self.dim,
                rational: self.rational,
                nu: self.nu,
                nv: new_nv,
                pw: out_pw,
                knots_u: self.knots_u.clone(),
                knots_v: new_knots_v,
                origin: self.origin.clone(),
                w_scale: self.w_scale,
            },
            extra,
        ))
    }
}

pub(super) fn transpose_flat_grid(
    src: &[f64],
    rows: usize,
    cols: usize,
    chunk_len: usize,
) -> Vec<f64> {
    let mut dst = vec![0.0_f64; rows * cols * chunk_len];
    for i in 0..rows {
        for j in 0..cols {
            let s = (i * cols + j) * chunk_len;
            let d = (j * rows + i) * chunk_len;
            dst[d..d + chunk_len].copy_from_slice(&src[s..s + chunk_len]);
        }
    }
    dst
}

pub(super) fn surface_chunk_metric(surface: &NurbsSurface) -> ChunkMetric {
    let dim = surface.dim();
    let mut max_p = 0.0_f64;
    for pt in surface.ctrlpts().chunks_exact(dim) {
        let r = norm(pt);
        if r > max_p {
            max_p = r;
        }
    }
    match surface.weights() {
        Some(weights) => {
            let w_min = weights.iter().copied().fold(f64::INFINITY, f64::min);
            ChunkMetric {
                chunk_len: dim + 1,
                rational: true,
                global_w_min: w_min,
                global_max_p: max_p,
            }
        }
        None => ChunkMetric {
            chunk_len: dim,
            rational: false,
            global_w_min: 1.0,
            global_max_p: max_p,
        },
    }
}
