pub mod approximate;
pub mod interpolate;
pub mod local;
pub mod rational;
pub mod reduce;
pub mod surface;

use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::param::{dist, safe_midpoint, ParamMethod};

#[inline]
fn divide_by_scale(diff: f64, scale: f64, inv: f64) -> f64 {
    if inv.is_finite() {
        diff * inv
    } else {
        diff / scale
    }
}

#[inline]
fn shifted_scaled(v: f64, center: f64, scale: f64, inv: f64) -> f64 {
    let diff = v - center;
    if diff.is_finite() {
        divide_by_scale(diff, scale, inv)
    } else if inv.is_finite() {
        v * inv - center * inv
    } else {
        v / scale - center / scale
    }
}

pub(crate) fn scaled_max_rms(values: &[f64]) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let mut max_val = 0.0_f64;
    for &v in values {
        if !v.is_finite() {
            return (v, v);
        }
        if v > max_val {
            max_val = v;
        }
    }
    if max_val == 0.0 {
        return (0.0, 0.0);
    }
    let inv = 1.0 / max_val;
    let sum_sq: f64 = if inv.is_finite() {
        values
            .iter()
            .map(|&v| {
                let r = v * inv;
                r * r
            })
            .sum()
    } else {
        values
            .iter()
            .map(|&v| {
                let r = v / max_val;
                r * r
            })
            .sum()
    };
    (max_val, max_val * (sum_sq / values.len() as f64).sqrt())
}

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
            out.push(shifted_scaled(v, c, self.scale, inv));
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
            out.push(divide_by_scale(v, self.scale, inv));
        }
        Ok(out)
    }

    // Centering may erase small coordinates next to a large extremum.
    // Only the free controls should depend on that floating-point round trip.
    fn restore_pins(&self, ctrlpts: &mut [f64], points: &[f64], pins: [bool; 2]) {
        if pins[0] {
            ctrlpts[..self.dim].copy_from_slice(&points[..self.dim]);
        }
        if pins[1] {
            let last = ctrlpts.len() - self.dim;
            ctrlpts[last..].copy_from_slice(&points[points.len() - self.dim..]);
        }
    }

    pub(crate) fn unscale_lsq_curve(&self, ctrlpts: &mut [f64], points: &[f64], pins: [bool; 2]) {
        self.unscale_ctrlpts(ctrlpts);
        self.restore_pins(ctrlpts, points, pins);
    }

    pub(crate) fn unscale_lsq_surface(
        &self,
        ctrlpts: &mut [f64],
        grid: &[f64],
        nv_ctrl: usize,
        nv_pts: usize,
        [u, v]: [[bool; 2]; 2],
    ) {
        self.unscale_ctrlpts(ctrlpts);
        // Only intersections of pinned U and V rows are input samples.
        let cp_row = nv_ctrl * self.dim;
        let data_row = nv_pts * self.dim;
        if u[0] {
            self.restore_pins(&mut ctrlpts[..cp_row], &grid[..data_row], v);
        }
        if u[1] {
            let last = ctrlpts.len() - cp_row;
            self.restore_pins(&mut ctrlpts[last..], &grid[grid.len() - data_row..], v);
        }
    }

    pub fn unscale_ctrlpts(&self, ctrlpts: &mut [f64]) {
        for pt in ctrlpts.chunks_exact_mut(self.dim) {
            for (val, &c) in pt.iter_mut().zip(self.center.iter()) {
                *val = *val * self.scale + c;
            }
        }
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
        center[d] = safe_midpoint(min[d], max[d]);
        let diff = max[d] - min[d];
        let span_half = if diff.is_finite() {
            0.5 * diff
        } else {
            0.5 * max[d] - 0.5 * min[d]
        };
        if span_half > half_span {
            half_span = span_half;
        }
    }
    let scale = if half_span > 0.0 && half_span.is_finite() {
        half_span
    } else {
        1.0
    };
    let inv = 1.0 / scale;
    let mut norm_pts = Vec::with_capacity(points.len());
    for pt in points.chunks_exact(dim) {
        for d in 0..dim {
            norm_pts.push(shifted_scaled(pt[d], center[d], scale, inv));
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
    let mut dists = Vec::with_capacity(n);
    for i in 0..n {
        dists.push(dist(
            &evals[i * dim..(i + 1) * dim],
            &points[i * dim..(i + 1) * dim],
        ));
    }
    Ok(scaled_max_rms(&dists))
}
