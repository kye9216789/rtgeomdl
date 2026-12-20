mod compat;
mod degree_kernels;
mod kernels;
mod wrappers;
#[cfg(test)]
mod tests;

use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::param::{dist as safe_dist, norm as safe_norm};

pub use compat::make_compatible;
#[cfg(test)]
pub use degree_kernels::degree_reduce_bezier_kernel;
pub use degree_kernels::{
    degree_reduce_kernel, elevate_degree_kernel, removal_bound, removal_commit, removal_try,
    remove_knot_kernel,
};
pub use kernels::{
    clamp_kernel, decompose_bezier_kernel, eval_corner_cut_kernel, insert_knot_kernel,
    refine_knots_kernel, reverse_kernel, unclamp_kernel,
};

pub(crate) fn center_points(ctrlpts: &[f64], dim: usize) -> (Vec<f64>, Vec<f64>, f64) {
    let n_pts = ctrlpts.len() / dim;
    let mut origin = vec![0.0_f64; dim];
    let inv_n = 1.0 / (n_pts as f64);
    for pt in ctrlpts.chunks_exact(dim) {
        for d in 0..dim {
            origin[d] += pt[d] * inv_n;
        }
    }
    let mut shifted = vec![0.0_f64; ctrlpts.len()];
    let mut max_radius = 0.0_f64;
    for (src, dst) in ctrlpts.chunks_exact(dim).zip(shifted.chunks_exact_mut(dim)) {
        for d in 0..dim {
            dst[d] = src[d] - origin[d];
        }
        let r = safe_norm(dst);
        if r > max_radius {
            max_radius = r;
        }
    }
    (shifted, origin, max_radius)
}

pub(crate) fn unshift_points(ctrlpts: &mut [f64], dim: usize, origin: &[f64]) {
    for pt in ctrlpts.chunks_exact_mut(dim) {
        for d in 0..dim {
            pt[d] += origin[d];
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunkMetric {
    pub chunk_len: usize,
    pub rational: bool,
    pub global_w_min: f64,
    pub global_max_p: f64,
}

impl ChunkMetric {
    pub fn from_curve(curve: &NurbsCurve) -> Self {
        let dim = curve.dim();
        let mut max_p = 0.0_f64;
        for pt in curve.ctrlpts().chunks_exact(dim) {
            let norm = safe_norm(pt);
            if norm > max_p {
                max_p = norm;
            }
        }
        match curve.weights() {
            Some(weights) => {
                let w_min = weights.iter().copied().fold(f64::INFINITY, f64::min);
                Self {
                    chunk_len: dim + 1,
                    rational: true,
                    global_w_min: w_min,
                    global_max_p: max_p,
                }
            }
            None => Self {
                chunk_len: dim,
                rational: false,
                global_w_min: 1.0,
                global_max_p: max_p,
            },
        }
    }

    pub fn from_homogeneous_buffer(
        pw: &[f64],
        dim: usize,
        rational: bool,
    ) -> Result<Self, NurbsError> {
        if dim == 0 {
            return Err(NurbsError::InvalidDimension { dim });
        }
        let chunk_len = dim + usize::from(rational);
        if pw.is_empty() {
            return Err(NurbsError::EmptyControlPoints);
        }
        if pw.len() % chunk_len != 0 {
            return Err(NurbsError::ControlPointsShapeMismatch {
                dim: chunk_len,
                actual: pw.len(),
            });
        }
        let mut w_min = if rational { f64::INFINITY } else { 1.0 };
        let mut max_p = 0.0_f64;
        for (idx, chunk) in pw.chunks_exact(chunk_len).enumerate() {
            if rational {
                let w = chunk[dim];
                if !w.is_finite() || w <= 0.0 {
                    return Err(NurbsError::NonPositiveWeight {
                        index: idx,
                        weight: w,
                    });
                }
                if w < w_min {
                    w_min = w;
                }
                let p_norm = safe_norm(&chunk[..dim]) / w;
                if p_norm > max_p {
                    max_p = p_norm;
                }
            } else {
                let norm = safe_norm(chunk);
                if norm > max_p {
                    max_p = norm;
                }
            }
        }
        Ok(Self {
            chunk_len,
            rational,
            global_w_min: w_min,
            global_max_p: max_p,
        })
    }

    #[inline]
    pub fn homog_tol(&self, tol: f64) -> f64 {
        tol
    }

    #[inline]
    pub fn euclidean_err_bound(&self, homog_err: f64) -> f64 {
        homog_err
    }

    #[inline]
    pub fn max_chunk_distance(&self, a: &[f64], b: &[f64]) -> f64 {
        let mut max_d = 0.0_f64;
        if self.rational {
            let dim = self.chunk_len - 1;
            for (ca, cb) in a
                .chunks_exact(self.chunk_len)
                .zip(b.chunks_exact(self.chunk_len))
            {
                let d_sp = safe_dist(&ca[..dim], &cb[..dim]);
                let dw = (ca[dim] - cb[dim]).abs();
                let d = if d_sp == 0.0 && dw == 0.0 {
                    0.0
                } else {
                    let w_denom = if ca[dim] > 0.0 && cb[dim] > 0.0 {
                        self.global_w_min.min(ca[dim]).min(cb[dim])
                    } else {
                        self.global_w_min
                    };
                    (d_sp / w_denom) + (dw / w_denom) * self.global_max_p
                };
                if d > max_d {
                    max_d = d;
                }
            }
        } else {
            for (ca, cb) in a
                .chunks_exact(self.chunk_len)
                .zip(b.chunks_exact(self.chunk_len))
            {
                let d = safe_dist(ca, cb);
                if d > max_d {
                    max_d = d;
                }
            }
        }
        max_d
    }

    #[inline]
    pub fn first_non_positive_weight(&self, super_pt: &[f64]) -> Option<f64> {
        if !self.rational {
            return None;
        }
        let w_idx = self.chunk_len - 1;
        super_pt
            .chunks_exact(self.chunk_len)
            .map(|chunk| chunk[w_idx])
            .find(|&w| !w.is_finite() || w <= 0.0)
    }

    #[inline]
    pub fn all_weights_positive(&self, super_pt: &[f64]) -> bool {
        self.first_non_positive_weight(super_pt).is_none()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RemovalPlan {
    pub removals: usize,
    pub r: usize,
    pub s: usize,
    pub max_homog_err: f64,
    pub pw_work: Vec<f64>,
    pub knots_work: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BezierSegment {
    pub pw: Vec<f64>,
    pub u0: f64,
    pub u1: f64,
}
