use crate::basis::find_span_unchecked;
use crate::curve::NurbsCurve;
use crate::curve_ops::{center_points, decompose_bezier_kernel};
use crate::error::NurbsError;
use crate::homog::{exact_pow2, geometric_weight_scale, lift_strided_scaled};

#[inline]
fn box_delta_dist(min: &[f64], max: &[f64], point: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;
    let mut overflow = false;
    for ((&lo, &hi), &v) in min.iter().zip(max.iter()).zip(point.iter()) {
        let delta = if v < lo {
            lo - v
        } else if v > hi {
            v - hi
        } else {
            0.0
        };
        if delta.is_nan() {
            return f64::NAN;
        }
        if delta.is_infinite() {
            overflow = true;
            break;
        }
        if delta > max_abs {
            max_abs = delta;
        }
    }
    if !overflow {
        if max_abs == 0.0 {
            return 0.0;
        }
        let mut sum = 0.0_f64;
        for ((&lo, &hi), &v) in min.iter().zip(max.iter()).zip(point.iter()) {
            let delta = if v < lo {
                lo - v
            } else if v > hi {
                v - hi
            } else {
                0.0
            };
            let s = delta / max_abs;
            sum += s * s;
        }
        return max_abs * sum.sqrt();
    }
    let mut half_max = 0.0_f64;
    for ((&lo, &hi), &v) in min.iter().zip(max.iter()).zip(point.iter()) {
        let dh = if v < lo {
            0.5 * lo - 0.5 * v
        } else if v > hi {
            0.5 * v - 0.5 * hi
        } else {
            0.0
        };
        if !dh.is_finite() {
            return dh;
        }
        if dh > half_max {
            half_max = dh;
        }
    }
    if half_max == 0.0 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for ((&lo, &hi), &v) in min.iter().zip(max.iter()).zip(point.iter()) {
        let dh = if v < lo {
            0.5 * lo - 0.5 * v
        } else if v > hi {
            0.5 * v - 0.5 * hi
        } else {
            0.0
        };
        let s = dh / half_max;
        sum += s * s;
    }
    2.0 * (half_max * sum.sqrt())
}

#[derive(Debug, Clone, PartialEq)]
pub struct Aabb {
    pub min: Vec<f64>,
    pub max: Vec<f64>,
}

impl Aabb {
    pub fn from_points(points: &[f64], dim: usize) -> Result<Self, NurbsError> {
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
                    context: "aabb_points",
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
        Ok(Self { min, max })
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.min.len()
    }

    pub fn distance_sq_to_point(&self, point: &[f64]) -> Result<f64, NurbsError> {
        let dim = self.min.len();
        if point.len() != dim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: dim,
                actual: point.len(),
            });
        }
        let mut sum = 0.0_f64;
        for (idx, &v) in point.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "query_point",
                    index: idx,
                    value: v,
                });
            }
            let delta = if v < self.min[idx] {
                self.min[idx] - v
            } else if v > self.max[idx] {
                v - self.max[idx]
            } else {
                0.0
            };
            sum += delta * delta;
        }
        Ok(sum)
    }

    pub fn distance_to_point(&self, point: &[f64]) -> Result<f64, NurbsError> {
        let dim = self.min.len();
        if point.len() != dim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: dim,
                actual: point.len(),
            });
        }
        for (idx, &v) in point.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "query_point",
                    index: idx,
                    value: v,
                });
            }
        }
        Ok(box_delta_dist(&self.min, &self.max, point))
    }

    pub fn contains_point(&self, point: &[f64]) -> Result<bool, NurbsError> {
        let dim = self.min.len();
        if point.len() != dim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: dim,
                actual: point.len(),
            });
        }
        for (idx, &v) in point.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "query_point",
                    index: idx,
                    value: v,
                });
            }
            if v < self.min[idx] || v > self.max[idx] {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn intersects(&self, other: &Aabb) -> Result<bool, NurbsError> {
        let dim = self.min.len();
        if other.min.len() != dim || other.max.len() != dim {
            return Err(NurbsError::InvalidDimension {
                dim: other.min.len(),
            });
        }
        for d in 0..dim {
            if self.max[d] < other.min[d] || other.max[d] < self.min[d] {
                return Ok(false);
            }
        }
        Ok(true)
    }

    #[inline]
    pub(super) fn distance_unchecked(&self, point: &[f64]) -> f64 {
        box_delta_dist(&self.min, &self.max, point)
    }
}

pub fn hull_aabb(curve: &NurbsCurve) -> Aabb {
    let dim = curve.dim();
    let mut min = vec![f64::INFINITY; dim];
    let mut max = vec![f64::NEG_INFINITY; dim];
    for pt in curve.ctrlpts().chunks_exact(dim) {
        for d in 0..dim {
            let v = pt[d];
            if v < min[d] {
                min[d] = v;
            }
            if v > max[d] {
                max[d] = v;
            }
        }
    }
    Aabb { min, max }
}

pub(super) fn build_span_aabbs(
    curve: &NurbsCurve,
    spans: &[(f64, f64)],
) -> Result<Vec<Aabb>, NurbsError> {
    let dim = curve.dim();
    let p = curve.degree();
    let knots = curve.knots();
    let n = curve.num_ctrlpts() - 1;

    if curve.is_clamped() && spans.len() > 1 {
        let (origin_opt, coord_scale, segments_res) = if let Some(weights) = curve.weights() {
            let (mut shifted, origin, max_r) = center_points(curve.ctrlpts(), dim);
            let c_scale = if max_r > 0.0 && max_r.is_finite() {
                let exp = max_r.log2().floor() as i32;
                exact_pow2(exp)
            } else {
                1.0
            };
            if c_scale != 1.0 {
                for v in &mut shifted {
                    *v /= c_scale;
                }
            }
            let w_scale = geometric_weight_scale(weights)?;
            let ncomp = dim + 1;
            let mut pw = vec![0.0_f64; curve.num_ctrlpts() * ncomp];
            lift_strided_scaled(&shifted, weights, dim, None, w_scale, &mut pw)?;
            (
                Some(origin),
                c_scale,
                decompose_bezier_kernel(&pw, ncomp, knots, p),
            )
        } else {
            (
                None,
                1.0,
                decompose_bezier_kernel(curve.ctrlpts(), dim, knots, p),
            )
        };

        if let Ok(segments) = segments_res {
            if segments.len() == spans.len() {
                let mut aabbs = Vec::with_capacity(segments.len());
                let rational = curve.is_rational();
                let ncomp = dim + usize::from(rational);
                let mut all_valid = true;
                for seg in segments {
                    let mut min = vec![f64::INFINITY; dim];
                    let mut max = vec![f64::NEG_INFINITY; dim];
                    for chunk in seg.pw.chunks_exact(ncomp) {
                        let w = if rational { chunk[dim] } else { 1.0 };
                        if !w.is_finite() || w <= 0.0 {
                            all_valid = false;
                            break;
                        }
                        for d in 0..dim {
                            let base = if rational { chunk[d] / w } else { chunk[d] };
                            let v = match origin_opt.as_deref() {
                                Some(orig) => base * coord_scale + orig[d],
                                None => base,
                            };
                            if !v.is_finite() {
                                all_valid = false;
                                break;
                            }
                            if v < min[d] {
                                min[d] = v;
                            }
                            if v > max[d] {
                                max[d] = v;
                            }
                        }
                        if !all_valid {
                            break;
                        }
                    }
                    if !all_valid {
                        break;
                    }
                    aabbs.push(Aabb { min, max });
                }
                if all_valid {
                    return Ok(aabbs);
                }
            }
        }
    }

    let ctrlpts = curve.ctrlpts();
    let mut aabbs = Vec::with_capacity(spans.len());
    for &(u_a, _u_b) in spans {
        let span = find_span_unchecked(n, p, u_a, knots);
        let start = span - p;
        let mut min = vec![f64::INFINITY; dim];
        let mut max = vec![f64::NEG_INFINITY; dim];
        for i in start..=span {
            let pt = &ctrlpts[i * dim..(i + 1) * dim];
            for d in 0..dim {
                let v = pt[d];
                if v < min[d] {
                    min[d] = v;
                }
                if v > max[d] {
                    max[d] = v;
                }
            }
        }
        aabbs.push(Aabb { min, max });
    }
    Ok(aabbs)
}
