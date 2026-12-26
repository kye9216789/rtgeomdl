//! Row-insertion QR for short, possibly overlapping spline supports.
use super::RCOND_TOL;
use crate::error::NurbsError;

#[derive(Debug, Clone)]
struct Rotation {
    input: usize,
    column: usize,
    c: f64,
    s: f64,
}

impl Rotation {
    fn apply(&self, upper: &mut [f64], lower: &mut [f64], inverse: bool) {
        let s = if inverse { -self.s } else { self.s };
        for (x, y) in upper.iter_mut().zip(lower) {
            (*x, *y) = (self.c * *x + s * *y, self.c * *y - s * *x);
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct BandedQr {
    rows: usize,
    // Row i begins at diagonal i. Retain just the filled upper band.
    upper: Vec<Vec<f64>>,
    rotations: Vec<Rotation>,
}

impl BandedQr {
    pub(crate) fn factor(
        mut rows: Vec<(usize, usize, Vec<f64>)>,
        n: usize,
    ) -> Result<Self, NurbsError> {
        // In increasing order of right edge, previous R rows never extend
        // past the incoming row. Each rotation therefore stays in its band.
        rows.sort_unstable_by_key(|(id, first, row)| (first + row.len(), *id));
        let mut upper = vec![Vec::<f64>::new(); n];
        let mut rotations = Vec::with_capacity(rows.iter().map(|r| r.2.len()).sum());
        let m = rows.len();
        for (input, first, mut row) in rows {
            for k in 0..row.len() {
                if row[k] == 0.0 {
                    continue;
                }
                let column = first + k;
                let r = &mut upper[column];
                r.resize(row.len() - k, 0.0);
                let norm = r[0].hypot(row[k]);
                if !norm.is_finite() {
                    return Err(NurbsError::NonFiniteValue {
                        context: "banded_qr_factor",
                        index: column,
                        value: norm,
                    });
                }
                let rot = Rotation {
                    input,
                    column,
                    c: r[0] / norm,
                    s: row[k] / norm,
                };
                rot.apply(&mut r[1..], &mut row[k + 1..], false);
                r[0] = norm;
                rotations.push(rot);
            }
        }
        let mut min = f64::INFINITY;
        let mut max = 0.0_f64;
        for row in &upper {
            let diag = row.first().copied().unwrap_or(0.0);
            min = min.min(diag);
            max = max.max(diag);
        }
        let rcond = if max == 0.0 { 0.0 } else { min / max };
        if rcond <= RCOND_TOL {
            return Err(NurbsError::SingularSystem { rcond });
        }
        let rcond = Self::estimate_rcond(&upper, max);
        if rcond <= RCOND_TOL {
            return Err(NurbsError::SingularSystem { rcond });
        }
        Ok(Self {
            rows: m,
            upper,
            rotations,
        })
    }

    // Equal pivots can hide exponential growth in back substitution.
    // For T = R / max_diag, solve T x = b, greedily choosing each b_i
    // from {-1, 1} to maximize |x_i| given the already solved suffix.
    // Thus ||x||_inf <= ||T^-1||_inf, with equality for bidiagonal T.
    // This screens for growth, not a certificate of good conditioning.
    fn estimate_rcond(upper: &[Vec<f64>], max_diag: f64) -> f64 {
        let mut x = vec![0.0; upper.len()];
        let mut norm = 0.0_f64;
        let mut growth = 0.0_f64;
        for (i, row) in upper.iter().enumerate().rev() {
            let diag = row[0] / max_diag;
            let mut row_sum = diag;
            let mut dot = 0.0;
            for (j, &entry) in row.iter().enumerate().skip(1) {
                let value = entry / max_diag;
                row_sum += value.abs();
                dot += value * x[i + j];
            }
            x[i] = (-1.0_f64.copysign(dot) - dot) / diag;
            if !x[i].is_finite() {
                return 0.0;
            }
            growth = growth.max(x[i].abs());
            norm = norm.max(row_sum);
        }
        1.0 / (norm * growth)
    }

    fn triangular(&self, x: &mut [f64], dim: usize, transpose: bool) {
        for step in 0..self.upper.len() {
            let i = if transpose {
                step
            } else {
                self.upper.len() - 1 - step
            };
            let row = &self.upper[i];
            for d in 0..dim {
                let pos = i * dim + d;
                if transpose {
                    x[pos] /= row[0];
                }
                for (j, &value) in row.iter().enumerate().skip(1) {
                    let other = pos + j * dim;
                    if transpose {
                        x[other] -= value * x[pos];
                    } else {
                        x[pos] -= value * x[other];
                    }
                }
                if !transpose {
                    x[pos] /= row[0];
                }
            }
        }
    }

    pub(crate) fn solve_lstsq(&self, rhs: &[f64], dim: usize) -> Vec<f64> {
        let mut x = vec![0.0; self.upper.len() * dim];
        let mut row = vec![0.0; dim];
        let mut previous = None;
        for rot in &self.rotations {
            if previous != Some(rot.input) {
                row.copy_from_slice(&rhs[rot.input * dim..(rot.input + 1) * dim]);
                previous = Some(rot.input);
            }
            rot.apply(&mut x[rot.column * dim..][..dim], &mut row, false);
        }
        self.triangular(&mut x, dim, false);
        x
    }

    pub(crate) fn transpose(&self, seed: &[f64], dim: usize) -> Vec<f64> {
        let mut x = seed.to_vec();
        self.triangular(&mut x, dim, true);
        let mut out = vec![0.0; self.rows * dim];
        for rot in self.rotations.iter().rev() {
            rot.apply(
                &mut x[rot.column * dim..][..dim],
                &mut out[rot.input * dim..][..dim],
                true,
            );
        }
        out
    }

    pub(crate) fn solve_normal(&self, seed: &[f64], dim: usize) -> Vec<f64> {
        let mut x = seed.to_vec();
        self.triangular(&mut x, dim, true);
        self.triangular(&mut x, dim, false);
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn growth_check_handles_both_signs_and_extreme_uniform_scaling() {
        // The infinity condition is 2*(3^40-1) regardless of scale or sign.
        for scale in [1e-300, 1.0, 1e300] {
            for sign in [-1.0, 1.0] {
                let rows = (0..40)
                    .map(|i| {
                        let mut row = vec![scale];
                        if i < 39 {
                            row.push(sign * 3.0 * scale);
                        }
                        (i, i, row)
                    })
                    .collect();
                let Err(NurbsError::SingularSystem { rcond }) = BandedQr::factor(rows, 40) else {
                    panic!("expected a condition diagnostic");
                };
                let condition = 2.0 * (3.0_f64.powi(40) - 1.0);
                assert!((rcond * condition - 1.0).abs() < 100.0 * f64::EPSILON);
            }
        }
    }

    #[test]
    fn tall_local_design_retains_only_band_and_rotations() {
        let (m, n) = (8192, 256);
        let rows = (0..m)
            .map(|i| {
                (
                    i,
                    i % (n - 1),
                    if i % 2 == 0 {
                        vec![1., 2.]
                    } else {
                        vec![2., 1.]
                    },
                )
            })
            .collect();
        let qr = BandedQr::factor(rows, n).unwrap();
        assert!(qr.upper.iter().all(|r| r.len() <= 2));
        assert!(qr.rotations.len() <= 2 * m);
        let x = qr.solve_lstsq(&vec![3.; m], 1);
        assert!(x.iter().all(|v| (v - 1.).abs() < 1e-13));
        assert!(matches!(
            BandedQr::factor(vec![(0, 0, vec![1., 2.]), (1, 0, vec![2., 4.])], 2),
            Err(NurbsError::SingularSystem { .. })
        ));
    }
}
