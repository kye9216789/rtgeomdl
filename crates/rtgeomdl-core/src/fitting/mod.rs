pub mod approximate;
pub mod interpolate;
pub mod local;
pub mod rational;
pub mod reduce;
pub mod surface;

use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::param::ParamMethod;

#[derive(Debug, Clone, PartialEq)]
pub struct FitOptions {
    pub param_method: ParamMethod,
    pub pin_endpoints: bool,
    pub smoothing_lambda: f64,
    pub periodic: bool,
    pub max_iter: usize,
    pub tol: f64,
    pub param_correct_iters: usize,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            param_method: ParamMethod::ChordLength,
            pin_endpoints: true,
            smoothing_lambda: 0.0,
            periodic: false,
            max_iter: 32,
            tol: 1e-6,
            param_correct_iters: 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FitResult {
    pub curve: NurbsCurve,
    pub max_error: f64,
    pub rms_error: f64,
    pub iterations: usize,
    pub converged: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedData {
    pub points: Vec<f64>,
    pub dim: usize,
    pub center: Vec<f64>,
    pub scale: f64,
}

impl NormalizedData {
    pub fn scale_point(&self, point: &[f64]) -> Result<Vec<f64>, NurbsError> {
        if point.len() != self.dim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: self.dim,
                actual: point.len(),
            });
        }
        let inv = 1.0 / self.scale;
        let mut out = Vec::with_capacity(self.dim);
        for (idx, (&v, &c)) in point.iter().zip(self.center.iter()).enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "constraint_point",
                    index: idx,
                    value: v,
                });
            }
            out.push((v - c) * inv);
        }
        Ok(out)
    }

    pub fn scale_vector(&self, vec_in: &[f64]) -> Result<Vec<f64>, NurbsError> {
        if vec_in.len() != self.dim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: self.dim,
                actual: vec_in.len(),
            });
        }
        let inv = 1.0 / self.scale;
        let mut out = Vec::with_capacity(self.dim);
        for (idx, &v) in vec_in.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "derivative_vector",
                    index: idx,
                    value: v,
                });
            }
            out.push(v * inv);
        }
        Ok(out)
    }

    pub fn unscale_ctrlpts(&self, ctrlpts: &mut [f64]) {
        for pt in ctrlpts.chunks_exact_mut(self.dim) {
            for (val, &c) in pt.iter_mut().zip(self.center.iter()) {
                *val = *val * self.scale + c;
            }
        }
    }

    #[inline]
    pub fn scale_tol(&self, tol: f64) -> f64 {
        tol / self.scale
    }
}

pub fn normalize_data(points: &[f64], dim: usize) -> Result<NormalizedData, NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if points.is_empty() {
        return Err(NurbsError::EmptyControlPoints);
    }
    if points.len() % dim != 0 {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: points.len(),
        });
    }
    let mut min = vec![f64::INFINITY; dim];
    let mut max = vec![f64::NEG_INFINITY; dim];
    for (idx, &v) in points.iter().enumerate() {
        if !v.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "fit_points",
                index: idx,
                value: v,
            });
        }
        let d = idx % dim;
        if v < min[d] {
            min[d] = v;
        }
        if v > max[d] {
            max[d] = v;
        }
    }
    let mut center = vec![0.0_f64; dim];
    let mut half_span = 0.0_f64;
    for d in 0..dim {
        center[d] = 0.5 * (min[d] + max[d]);
        half_span = half_span.max(0.5 * (max[d] - min[d]));
    }
    let scale = if half_span > 1e-15 { half_span } else { 1.0 };
    let inv = 1.0 / scale;
    let mut norm_pts = Vec::with_capacity(points.len());
    for pt in points.chunks_exact(dim) {
        for d in 0..dim {
            norm_pts.push((pt[d] - center[d]) * inv);
        }
    }
    Ok(NormalizedData {
        points: norm_pts,
        dim,
        center,
        scale,
    })
}

pub fn compute_eval_errors(
    curve: &NurbsCurve,
    params: &[f64],
    points: &[f64],
) -> Result<(f64, f64), NurbsError> {
    let dim = curve.dim();
    let n = params.len();
    if points.len() != n * dim {
        return Err(NurbsError::OutputBufferMismatch {
            expected: n * dim,
            actual: points.len(),
        });
    }
    if n == 0 {
        return Ok((0.0, 0.0));
    }
    let evals = curve.eval_batch(params)?;
    let mut max_err = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for i in 0..n {
        let mut d_sq = 0.0_f64;
        for d in 0..dim {
            let diff = evals[i * dim + d] - points[i * dim + d];
            d_sq += diff * diff;
        }
        let dist = d_sq.sqrt();
        if dist > max_err {
            max_err = dist;
        }
        sum_sq += d_sq;
    }
    Ok((max_err, (sum_sq / n as f64).sqrt()))
}
