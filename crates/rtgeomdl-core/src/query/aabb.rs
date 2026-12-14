use crate::basis::find_span_unchecked;
use crate::curve::NurbsCurve;
use crate::curve_ops::decompose_bezier_kernel;
use crate::error::NurbsError;
use crate::homog::lift_strided;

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
        Ok(self.distance_sq_to_point(point)?.sqrt())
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
    pub(super) fn distance_sq_unchecked(&self, point: &[f64]) -> f64 {
        let mut sum = 0.0_f64;
        for ((&lo, &hi), &v) in self.min.iter().zip(self.max.iter()).zip(point.iter()) {
            let delta = if v < lo {
                lo - v
            } else if v > hi {
                v - hi
            } else {
                0.0
            };
            sum += delta * delta;
        }
        sum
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
        let segments = if let Some(weights) = curve.weights() {
            let ncomp = dim + 1;
            let mut pw = vec![0.0_f64; curve.num_ctrlpts() * ncomp];
            lift_strided(curve.ctrlpts(), weights, dim, &mut pw)?;
            decompose_bezier_kernel(&pw, ncomp, knots, p)?
        } else {
            decompose_bezier_kernel(curve.ctrlpts(), dim, knots, p)?
        };

        if segments.len() == spans.len() {
            let mut aabbs = Vec::with_capacity(segments.len());
            let rational = curve.is_rational();
            let ncomp = dim + usize::from(rational);
            for seg in segments {
                let mut min = vec![f64::INFINITY; dim];
                let mut max = vec![f64::NEG_INFINITY; dim];
                for chunk in seg.pw.chunks_exact(ncomp) {
                    let inv_w = if rational { 1.0 / chunk[dim] } else { 1.0 };
                    for d in 0..dim {
                        let v = chunk[d] * inv_w;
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
            return Ok(aabbs);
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
