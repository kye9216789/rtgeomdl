//! Homogeneous-coordinate lifting, projection, working buffers, and rational derivative quotients.
//!
//! Independently implemented from *The NURBS Book* (Piegl & Tiller, 2nd ed.), Chapter 4:
//! - Homogeneous representation $P_i^w = (w_i P_i, w_i) \in \mathbb{R}^{D+1}$ (`lift_strided`, `project_strided`, `HomogCurve`)
//! - Algorithm A4.2 / Eq. 4.8 (`rat_deriv_quotient_1d`): Rational curve derivatives $C^{(k)}(u)$
//! - Algorithm A4.4 / Eq. 4.20 (`rat_deriv_quotient_2d`): Bivariate rational surface derivatives $S^{(k,l)}(u, v)$

use crate::bezier::binomial;
use crate::error::NurbsError;

/// Internal homogeneous/Euclidean working representation for chained manipulation pipelines
/// (`make_compatible`, `A9.10`, `A5.11`; `DESIGN.md` D1).
///
/// When `rational == true`, each control point occupies `dim + 1` contiguous floats `[w*x_0, ..., w*x_{D-1}, w]`.
/// When `rational == false`, each control point occupies `dim` contiguous floats `[x_0, ..., x_{D-1}]`.
#[derive(Debug, Clone, PartialEq)]
pub struct HomogCurve {
    pub degree: usize,
    pub dim: usize,
    pub rational: bool,
    pub pw: Vec<f64>,
    pub knots: Vec<f64>,
}

impl HomogCurve {
    /// Number of scalar components per control point (`dim + 1` if rational, else `dim`).
    #[inline]
    pub fn ncomp(&self) -> usize {
        self.dim + usize::from(self.rational)
    }

    /// Number of control points.
    #[inline]
    pub fn num_ctrlpts(&self) -> usize {
        self.pw.len() / self.ncomp()
    }

    /// Constructs a `HomogCurve` from Euclidean control points and optional positive weights.
    pub fn from_euclidean(
        degree: usize,
        dim: usize,
        ctrlpts: &[f64],
        knots: Vec<f64>,
        weights: Option<&[f64]>,
    ) -> Result<Self, NurbsError> {
        if dim == 0 {
            return Err(NurbsError::InvalidDimension { dim });
        }
        if ctrlpts.is_empty() {
            return Err(NurbsError::EmptyControlPoints);
        }
        if ctrlpts.len() % dim != 0 {
            return Err(NurbsError::ControlPointsShapeMismatch {
                dim,
                actual: ctrlpts.len(),
            });
        }
        let n_pts = ctrlpts.len() / dim;
        match weights {
            Some(w) => {
                let mut pw = vec![0.0_f64; n_pts * (dim + 1)];
                lift_strided(ctrlpts, w, dim, &mut pw)?;
                Ok(Self {
                    degree,
                    dim,
                    rational: true,
                    pw,
                    knots,
                })
            }
            None => Ok(Self {
                degree,
                dim,
                rational: false,
                pw: ctrlpts.to_vec(),
                knots,
            }),
        }
    }

    /// Projects this working buffer back to Euclidean `(ctrlpts, Option<weights>)`.
    pub fn to_euclidean(&self) -> Result<(Vec<f64>, Option<Vec<f64>>), NurbsError> {
        if !self.rational {
            return Ok((self.pw.clone(), None));
        }
        let n_pts = self.num_ctrlpts();
        let mut ctrlpts = vec![0.0_f64; n_pts * self.dim];
        let mut weights = vec![0.0_f64; n_pts];
        project_strided(&self.pw, self.dim, &mut ctrlpts, &mut weights)?;
        Ok((ctrlpts, Some(weights)))
    }
}

/// Lifts Euclidean control points `ctrlpts` (`n_pts * dim`) and positive `weights` (`n_pts`)
/// into flat homogeneous coordinates `out` (`n_pts * (dim + 1)`): `[w*P_0, ..., w*P_{D-1}, w]`.
pub fn lift_strided(
    ctrlpts: &[f64],
    weights: &[f64],
    dim: usize,
    out: &mut [f64],
) -> Result<(), NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if ctrlpts.len() % dim != 0 {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: ctrlpts.len(),
        });
    }
    let n_pts = ctrlpts.len() / dim;
    if weights.len() != n_pts {
        return Err(NurbsError::InvalidWeightsLength {
            expected: n_pts,
            actual: weights.len(),
        });
    }
    let ncomp = dim + 1;
    let expected_out = n_pts * ncomp;
    if out.len() != expected_out {
        return Err(NurbsError::OutputBufferMismatch {
            expected: expected_out,
            actual: out.len(),
        });
    }

    for (i, &w) in weights.iter().enumerate() {
        if !w.is_finite() || w <= 0.0 {
            return Err(NurbsError::NonPositiveWeight {
                index: i,
                weight: w,
            });
        }
        let src = i * dim;
        let dst = i * ncomp;
        for d in 0..dim {
            out[dst + d] = ctrlpts[src + d] * w;
        }
        out[dst + dim] = w;
    }
    Ok(())
}

/// Projects flat homogeneous points `pw` (`n_pts * (dim + 1)`) back into Euclidean
/// `ctrlpts_out` (`n_pts * dim`) and `weights_out` (`n_pts`).
///
/// Rejects non-positive or non-finite weights with [`NurbsError::NonPositiveWeight`].
pub fn project_strided(
    pw: &[f64],
    dim: usize,
    ctrlpts_out: &mut [f64],
    weights_out: &mut [f64],
) -> Result<(), NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    let ncomp = dim + 1;
    if pw.len() % ncomp != 0 {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim: ncomp,
            actual: pw.len(),
        });
    }
    let n_pts = pw.len() / ncomp;
    if ctrlpts_out.len() != n_pts * dim {
        return Err(NurbsError::OutputBufferMismatch {
            expected: n_pts * dim,
            actual: ctrlpts_out.len(),
        });
    }
    if weights_out.len() != n_pts {
        return Err(NurbsError::OutputBufferMismatch {
            expected: n_pts,
            actual: weights_out.len(),
        });
    }

    for (i, w_slot) in weights_out.iter_mut().enumerate() {
        let src = i * ncomp;
        let w = pw[src + dim];
        if !w.is_finite() || w <= 0.0 {
            return Err(NurbsError::NonPositiveWeight {
                index: i,
                weight: w,
            });
        }
        let inv_w = 1.0 / w;
        let dst = i * dim;
        for d in 0..dim {
            ctrlpts_out[dst + d] = pw[src + d] * inv_w;
        }
        *w_slot = w;
    }
    Ok(())
}

/// Applies the 1D rational derivative quotient rule (*The NURBS Book*, Algorithm A4.2 / Eq. 4.8):
///
/// $$C^{(k)}(u) = \frac{1}{w(u)} \left( A^{(k)}(u) - \sum_{i=1}^{k} \binom{k}{i} w^{(i)}(u) C^{(k-i)}(u) \right)$$
///
/// - `ad_flat`: weighted numerator derivatives $A^{(0..=\text{order})}(u)$ of length `(order + 1) * dim`.
/// - `wd`: denominator weight derivatives $w^{(0..=\text{order})}(u)$ of length `order + 1`.
/// - `out`: output Euclidean derivatives $C^{(0..=\text{order})}(u)$ of length `(order + 1) * dim`.
/// - `u`: parameter value for error diagnostics if $w(u) = 0$.
pub fn rat_deriv_quotient_1d(
    ad_flat: &[f64],
    wd: &[f64],
    dim: usize,
    order: usize,
    u: f64,
    out: &mut [f64],
) -> Result<(), NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    let rows = order + 1;
    let expected = rows * dim;
    if ad_flat.len() != expected {
        return Err(NurbsError::OutputBufferMismatch {
            expected,
            actual: ad_flat.len(),
        });
    }
    if wd.len() != rows {
        return Err(NurbsError::OutputBufferMismatch {
            expected: rows,
            actual: wd.len(),
        });
    }
    if out.len() != expected {
        return Err(NurbsError::OutputBufferMismatch {
            expected,
            actual: out.len(),
        });
    }

    let w0 = wd[0];
    if !w0.is_finite() || w0 == 0.0 {
        return Err(NurbsError::ZeroRationalDenominator { u });
    }
    let inv_w0 = 1.0 / w0;

    for k in 0..=order {
        let row_k = k * dim;
        out[row_k..row_k + dim].copy_from_slice(&ad_flat[row_k..row_k + dim]);
        for (i, &wi) in wd.iter().enumerate().take(k + 1).skip(1) {
            if wi == 0.0 {
                continue;
            }
            let coeff = binomial(k, i) * wi;
            let row_prev = (k - i) * dim;
            for d in 0..dim {
                out[row_k + d] -= coeff * out[row_prev + d];
            }
        }
        for d in 0..dim {
            out[row_k + d] *= inv_w0;
        }
    }
    Ok(())
}

/// Applies the 2D bivariate rational derivative quotient rule
/// (*The NURBS Book*, Algorithm A4.4 / Eq. 4.20):
///
/// $$S^{(k,l)} = \frac{1}{w^{(0,0)}} \left( A^{(k,l)} - \sum_{i=1}^{k}\binom{k}{i} w^{(i,0)} S^{(k-i,l)}
///   - \sum_{j=1}^{l}\binom{l}{j} w^{(0,j)} S^{(k,l-j)}
///   - \sum_{i=1}^{k}\sum_{j=1}^{l}\binom{k}{i}\binom{l}{j} w^{(i,j)} S^{(k-i,l-j)} \right)$$
///
/// Flat layout:
/// - `ad_flat` & `out`: `((k * (d_v + 1)) + l) * dim`, length `(d_u + 1) * (d_v + 1) * dim`.
/// - `wd_flat`: `k * (d_v + 1) + l`, length `(d_u + 1) * (d_v + 1)`.
#[allow(clippy::too_many_arguments)]
pub fn rat_deriv_quotient_2d(
    ad_flat: &[f64],
    wd_flat: &[f64],
    dim: usize,
    d_u: usize,
    d_v: usize,
    u: f64,
    out: &mut [f64],
) -> Result<(), NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    let nu = d_u + 1;
    let nv = d_v + 1;
    let grid_len = nu * nv;
    let expected = grid_len * dim;
    if ad_flat.len() != expected || out.len() != expected {
        return Err(NurbsError::OutputBufferMismatch {
            expected,
            actual: if ad_flat.len() != expected {
                ad_flat.len()
            } else {
                out.len()
            },
        });
    }
    if wd_flat.len() != grid_len {
        return Err(NurbsError::OutputBufferMismatch {
            expected: grid_len,
            actual: wd_flat.len(),
        });
    }

    let w00 = wd_flat[0];
    if !w00.is_finite() || w00 == 0.0 {
        return Err(NurbsError::ZeroRationalDenominator { u });
    }
    let inv_w00 = 1.0 / w00;

    for k in 0..=d_u {
        for l in 0..=d_v {
            let dst = (k * nv + l) * dim;
            out[dst..dst + dim].copy_from_slice(&ad_flat[dst..dst + dim]);

            // - sum_{j=1..=l} C(l, j) * w^(0, j) * S^(k, l-j)
            for (j, &w0j) in wd_flat.iter().enumerate().take(l + 1).skip(1) {
                if w0j == 0.0 {
                    continue;
                }
                let coeff = binomial(l, j) * w0j;
                let prev = (k * nv + (l - j)) * dim;
                for d in 0..dim {
                    out[dst + d] -= coeff * out[prev + d];
                }
            }

            // - sum_{i=1..=k} C(k, i) * [ w^(i,0)*S^(k-i,l) + sum_{j=1..=l} C(l,j)*w^(i,j)*S^(k-i,l-j) ]
            for i in 1..=k {
                let c_ki = binomial(k, i);
                let wi0 = wd_flat[i * nv];
                if wi0 != 0.0 {
                    let coeff = c_ki * wi0;
                    let prev = ((k - i) * nv + l) * dim;
                    for d in 0..dim {
                        out[dst + d] -= coeff * out[prev + d];
                    }
                }
                for j in 1..=l {
                    let wij = wd_flat[i * nv + j];
                    if wij == 0.0 {
                        continue;
                    }
                    let coeff = c_ki * binomial(l, j) * wij;
                    let prev = ((k - i) * nv + (l - j)) * dim;
                    for d in 0..dim {
                        out[dst + d] -= coeff * out[prev + d];
                    }
                }
            }

            for d in 0..dim {
                out[dst + d] *= inv_w00;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lift_and_project_roundtrip_and_nonpositive_weight() {
        let pts = [1.0, 2.0, 3.0, -4.0, 5.0, 6.0];
        let w = [0.5, 2.5];
        let mut pw = [0.0; 8];
        lift_strided(&pts, &w, 3, &mut pw).unwrap();
        assert_eq!(pw, [0.5, 1.0, 1.5, 0.5, -10.0, 12.5, 15.0, 2.5]);

        let mut pts_back = [0.0; 6];
        let mut w_back = [0.0; 2];
        project_strided(&pw, 3, &mut pts_back, &mut w_back).unwrap();
        for i in 0..6 {
            assert!((pts_back[i] - pts[i]).abs() < 1e-15);
        }
        assert_eq!(w_back, w);

        // Non-positive weight rejected
        let bad_pw = [1.0, 2.0, 0.0];
        let mut out_p = [0.0; 2];
        let mut out_w = [0.0; 1];
        assert!(matches!(
            project_strided(&bad_pw, 2, &mut out_p, &mut out_w),
            Err(NurbsError::NonPositiveWeight { index: 0, .. })
        ));
    }

    #[test]
    fn test_rat_deriv_quotient_1d_exact_rational_function() {
        // f(u) = (1 + u^2) / (1 + 2u) at u = 0.5
        // A(u) = 1 + u^2 -> A(0.5)=1.25, A'=1.0, A''=2.0, A'''=0, A''''=0
        // w(u) = 1 + 2u  -> w(0.5)=2.0,  w'=2.0, w''=0,   w'''=0, w''''=0
        let ad = [1.25, 1.0, 2.0, 0.0, 0.0];
        let wd = [2.0, 2.0, 0.0, 0.0, 0.0];
        let mut out = [0.0; 5];
        rat_deriv_quotient_1d(&ad, &wd, 1, 4, 0.5, &mut out).unwrap();

        // Analytic: f(u) = u/2 - 1/4 + (5/4)/(1+2u)
        // f(0.5) = 5/8 = 0.625
        // f'(0.5) = 1/2 - (5/4)*2/(2^2) = 0.5 - 0.625 = -0.125
        // f''(0.5) = (5/4)*8/(2^3) = 1.25
        // f'''(0.5) = -(5/4)*48/(2^4) = -3.75
        // f''''(0.5) = (5/4)*384/(2^5) = 15.0
        assert!((out[0] - 0.625).abs() < 1e-14);
        assert!((out[1] - (-0.125)).abs() < 1e-14);
        assert!((out[2] - 1.25).abs() < 1e-14);
        assert!((out[3] - (-3.75)).abs() < 1e-14);
        assert!((out[4] - 15.0).abs() < 1e-14);
    }

    #[test]
    fn test_rat_deriv_quotient_2d_matches_finite_differences() {
        // S(u, v) = (u + v + u*v) / (1 + 0.5*u + 0.3*v + 0.2*u*v)
        let eval_s = |u: f64, v: f64| (u + v + u * v) / (1.0 + 0.5 * u + 0.3 * v + 0.2 * u * v);
        let (u0, v0) = (0.4, 0.7);
        // Build exact A^(k,l) and w^(k,l) for d_u = 2, d_v = 2
        let a_grid = [
            u0 + v0 + u0 * v0,
            1.0 + u0,
            0.0, // k=0: l=0,1,2
            1.0 + v0,
            1.0,
            0.0, // k=1: l=0,1,2
            0.0,
            0.0,
            0.0, // k=2
        ];
        let w_grid = [
            1.0 + 0.5 * u0 + 0.3 * v0 + 0.2 * u0 * v0,
            0.3 + 0.2 * u0,
            0.0,
            0.5 + 0.2 * v0,
            0.2,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let mut out = [0.0; 9];
        rat_deriv_quotient_2d(&a_grid, &w_grid, 1, 2, 2, u0, &mut out).unwrap();

        let h = 1e-4;
        let s00 = eval_s(u0, v0);
        let su = (eval_s(u0 + h, v0) - eval_s(u0 - h, v0)) / (2.0 * h);
        let sv = (eval_s(u0, v0 + h) - eval_s(u0, v0 - h)) / (2.0 * h);
        let suv = (eval_s(u0 + h, v0 + h) - eval_s(u0 + h, v0 - h) - eval_s(u0 - h, v0 + h)
            + eval_s(u0 - h, v0 - h))
            / (4.0 * h * h);
        let suu = (eval_s(u0 + h, v0) - 2.0 * s00 + eval_s(u0 - h, v0)) / (h * h);
        let svv = (eval_s(u0, v0 + h) - 2.0 * s00 + eval_s(u0, v0 - h)) / (h * h);

        // Exact analytic check for S_uv = (A_uv - w_v*S_u - w_u*S_v - w_uv*S) / w
        let exact_w = w_grid[0];
        let exact_su = (a_grid[3] - w_grid[3] * s00) / exact_w;
        let exact_sv = (a_grid[1] - w_grid[1] * s00) / exact_w;
        let exact_suv = (a_grid[4] - w_grid[1] * exact_su - w_grid[3] * exact_sv - w_grid[4] * s00) / exact_w;

        assert!((out[0] - s00).abs() < 1e-14);
        assert!((out[1] - exact_sv).abs() < 1e-14);
        assert!((out[3] - exact_su).abs() < 1e-14);
        assert!((out[4] - exact_suv).abs() < 1e-14);
        assert!((out[1] - sv).abs() < 1e-8);
        assert!((out[3] - su).abs() < 1e-8);
        assert!((out[4] - suv).abs() < 1e-7);
        assert!((out[6] - suu).abs() < 1e-6);
        assert!((out[2] - svv).abs() < 1e-6);
    }
}
