//! Safeguarded 1D and 2D root-finding primitives.
//!
//! Canonical L0 (Rank 1) owner shared by:
//! - `curve::param_at_length` (Phase 3)
//! - `query::project_point` (Phase 5)
//! - `fitting::approximate` Hoschek parameter correction / `A9.10` (Phase 6)
//! - `fitting::rational` TDM/SDM foot-point updates (Phase 7)
//! - `surface` §6.1 surface point projection & §6.2 tangent inversion (Phase 8, `DESIGN.md` E14)

use crate::error::NurbsError;

/// Result of a 1D safeguarded Newton–bisection solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RootResult1D {
    pub x: f64,
    pub f_val: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// Result of a 2D box-constrained safeguarded Newton solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RootResult2D {
    pub u: f64,
    pub v: f64,
    pub residual: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// Finds a root of a smooth scalar function `f(x) = 0` inside bracket `[a, b]` using
/// safeguarded Newton–bisection (guaranteed bracket containment + quadratic convergence
/// near simple roots).
///
/// `f_and_df(x)` returns `Result<(f(x), f'(x)), NurbsError>`.
/// Requires `a <= b` and `f(a) * f(b) <= 0.0` (bracketed sign change or exact endpoint root).
#[allow(clippy::too_many_arguments)]
pub fn safeguarded_newton_1d<F>(
    mut f_and_df: F,
    a: f64,
    b: f64,
    x0: f64,
    tol_x: f64,
    tol_f: f64,
    max_iter: usize,
) -> Result<RootResult1D, NurbsError>
where
    F: FnMut(f64) -> Result<(f64, f64), NurbsError>,
{
    if !a.is_finite() || !b.is_finite() || !x0.is_finite() {
        return Err(NurbsError::InvalidRange {
            reason: "root bracket and initial guess must be finite",
        });
    }
    if a > b {
        return Err(NurbsError::InvalidRange {
            reason: "root bracket requires a <= b",
        });
    }
    if !tol_x.is_finite() || tol_x < 0.0 || !tol_f.is_finite() || tol_f < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "tolerances must be finite and non-negative",
        });
    }

    let (fa, _) = f_and_df(a)?;
    if fa.abs() <= tol_f {
        return Ok(RootResult1D {
            x: a,
            f_val: fa,
            iterations: 0,
            converged: true,
        });
    }
    if a == b {
        return Err(NurbsError::ConvergenceFailure {
            reason: "zero-width bracket does not contain a root",
            iterations: 0,
        });
    }

    let (fb, _) = f_and_df(b)?;
    if fb.abs() <= tol_f {
        return Ok(RootResult1D {
            x: b,
            f_val: fb,
            iterations: 0,
            converged: true,
        });
    }

    if (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return Err(NurbsError::InvalidRange {
            reason: "root is not bracketed on [a, b] (f(a) and f(b) have the same sign)",
        });
    }

    // Orient bracket so f(xl) < 0 < f(xh)
    let (mut xl, mut xh) = if fa < 0.0 { (a, b) } else { (b, a) };

    let mut x = if x0 > a && x0 < b {
        x0
    } else {
        0.5 * (a + b)
    };
    let mut dx_old = (b - a).abs();
    let mut dx = dx_old;
    let (mut f, mut df) = f_and_df(x)?;

    for iter in 1..=max_iter {
        if f.abs() <= tol_f {
            return Ok(RootResult1D {
                x,
                f_val: f,
                iterations: iter - 1,
                converged: true,
            });
        }

        // Tighten bracket with current evaluation
        if f < 0.0 {
            xl = x;
        } else {
            xh = x;
        }

        // Take bisection if Newton would leave the bracket or is not converging fast enough
        let out_of_range = ((x - xh) * df - f) * ((x - xl) * df - f) >= 0.0;
        let too_slow = (2.0 * f).abs() > (dx_old * df).abs();
        let bad_deriv = !df.is_finite() || df == 0.0;

        if out_of_range || too_slow || bad_deriv {
            dx_old = dx;
            dx = 0.5 * (xh - xl);
            x = xl + dx;
            if (xl - x).abs() <= f64::EPSILON * x.abs().max(1.0) {
                return Ok(RootResult1D {
                    x,
                    f_val: f,
                    iterations: iter,
                    converged: true,
                });
            }
        } else {
            dx_old = dx;
            dx = f / df;
            let prev = x;
            x -= dx;
            if (prev - x).abs() <= f64::EPSILON * x.abs().max(1.0) {
                return Ok(RootResult1D {
                    x,
                    f_val: f,
                    iterations: iter,
                    converged: true,
                });
            }
        }

        let (f_next, df_next) = f_and_df(x)?;
        f = f_next;
        df = df_next;

        if dx.abs() <= tol_x || f.abs() <= tol_f || (xh - xl).abs() <= tol_x {
            return Ok(RootResult1D {
                x,
                f_val: f,
                iterations: iter,
                converged: true,
            });
        }
    }

    Ok(RootResult1D {
        x,
        f_val: f,
        iterations: max_iter,
        converged: false,
    })
}

/// Solves a 2×2 linear system `A * [x0, x1]^T = [b0, b1]^T` in closed form (~20 flops,
/// zero heap allocation, no Rayon/faer overhead; `DESIGN.md` E14).
///
/// Returns `None` if the matrix is singular relative to `rel_eps` (`|det| <= rel_eps * scale`).
#[inline]
pub fn solve_2x2_closed_form(
    a00: f64,
    a01: f64,
    a10: f64,
    a11: f64,
    b0: f64,
    b1: f64,
    rel_eps: f64,
) -> Option<(f64, f64)> {
    let scale = (a00 * a00 + a01 * a01).max(a10 * a10 + a11 * a11);
    if !scale.is_finite() || scale == 0.0 {
        return None;
    }
    let det = a00 * a11 - a01 * a10;
    if !det.is_finite() || det.abs() <= rel_eps * scale {
        return None;
    }
    let x0 = (a11 * b0 - a01 * b1) / det;
    let x1 = (-a10 * b0 + a00 * b1) / det;
    if x0.is_finite() && x1.is_finite() {
        Some((x0, x1))
    } else {
        None
    }
}

/// Box-constrained damped 2D Newton solver using `solve_2x2_closed_form` with
/// Armijo backtracking line search.
///
/// `f_and_j(u, v)` returns `((f0, f1), (j00, j01, j10, j11))`.
#[allow(clippy::too_many_arguments)]
pub fn safeguarded_newton_2d<F>(
    mut f_and_j: F,
    u_bounds: (f64, f64),
    v_bounds: (f64, f64),
    u0: f64,
    v0: f64,
    tol_step: f64,
    tol_res: f64,
    max_iter: usize,
) -> Result<RootResult2D, NurbsError>
where
    F: FnMut(f64, f64) -> Result<((f64, f64), (f64, f64, f64, f64)), NurbsError>,
{
    let (u_min, u_max) = u_bounds;
    let (v_min, v_max) = v_bounds;
    if u_min > u_max || v_min > v_max {
        return Err(NurbsError::InvalidRange {
            reason: "2D solver bounds must satisfy min <= max",
        });
    }

    let mut u = u0.clamp(u_min, u_max);
    let mut v = v0.clamp(v_min, v_max);
    let ((mut f0, mut f1), mut j) = f_and_j(u, v)?;
    let mut res = f0.hypot(f1);

    for iter in 1..=max_iter {
        if res <= tol_res {
            return Ok(RootResult2D {
                u,
                v,
                residual: res,
                iterations: iter - 1,
                converged: true,
            });
        }

        let Some((du, dv)) = solve_2x2_closed_form(j.0, j.1, j.2, j.3, -f0, -f1, 1e-14) else {
            return Ok(RootResult2D {
                u,
                v,
                residual: res,
                iterations: iter - 1,
                converged: false,
            });
        };

        // Backtracking line search with box projection
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        for _ in 0..20 {
            let nu = (u + alpha * du).clamp(u_min, u_max);
            let nv = (v + alpha * dv).clamp(v_min, v_max);
            let ((nf0, nf1), nj) = f_and_j(nu, nv)?;
            let nres = nf0.hypot(nf1);
            let step_norm = (nu - u).hypot(nv - v);

            if nres < res || step_norm <= tol_step {
                u = nu;
                v = nv;
                f0 = nf0;
                f1 = nf1;
                j = nj;
                res = nres;
                accepted = true;
                if step_norm <= tol_step || res <= tol_res {
                    return Ok(RootResult2D {
                        u,
                        v,
                        residual: res,
                        iterations: iter,
                        converged: res <= tol_res || step_norm <= tol_step,
                    });
                }
                break;
            }
            alpha *= 0.5;
        }

        if !accepted {
            return Ok(RootResult2D {
                u,
                v,
                residual: res,
                iterations: iter,
                converged: false,
            });
        }
    }

    Ok(RootResult2D {
        u,
        v,
        residual: res,
        iterations: max_iter,
        converged: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safeguarded_newton_1d_smooth_and_flat() {
        // Smooth root: x^3 - 2 = 0 on [1, 2]
        let r = safeguarded_newton_1d(
            |x| Ok((x * x * x - 2.0, 3.0 * x * x)),
            1.0,
            2.0,
            1.9,
            1e-14,
            1e-14,
            64,
        )
        .unwrap();
        assert!(r.converged);
        assert!((r.x - 2.0_f64.cbrt()).abs() < 1e-13);
        assert!(r.iterations <= 10);

        // Flat / zero-derivative saddle: (x - 0.5)^3 = 0 (Newton alone is slow, bisection safeguards it)
        let r_flat = safeguarded_newton_1d(
            |x| {
                let d = x - 0.5;
                Ok((d * d * d, 3.0 * d * d))
            },
            0.0,
            1.0,
            0.01,
            1e-12,
            1e-15,
            100,
        )
        .unwrap();
        assert!(r_flat.converged);
        assert!((r_flat.x - 0.5).abs() < 1e-5);

        // Exact endpoint root
        let r_end = safeguarded_newton_1d(|x| Ok((x - 1.0, 1.0)), 1.0, 2.0, 1.5, 1e-12, 1e-12, 10)
            .unwrap();
        assert!(r_end.converged);
        assert_eq!(r_end.x, 1.0);
        assert_eq!(r_end.iterations, 0);
    }

    #[test]
    fn test_solve_2x2_and_newton_2d() {
        let (x, y) = solve_2x2_closed_form(2.0, 1.0, 1.0, 3.0, 5.0, 5.0, 1e-14).unwrap();
        assert!((x - 2.0).abs() < 1e-14);
        assert!((y - 1.0).abs() < 1e-14);
        assert!(solve_2x2_closed_form(1.0, 2.0, 2.0, 4.0, 1.0, 2.0, 1e-14).is_none());

        // Solve u^2 + v^2 - 1 = 0, u - v = 0 in [0, 2]^2 -> (1/sqrt(2), 1/sqrt(2))
        let r = safeguarded_newton_2d(
            |u, v| Ok(((u * u + v * v - 1.0, u - v), (2.0 * u, 2.0 * v, 1.0, -1.0))),
            (0.0, 2.0),
            (0.0, 2.0),
            0.2,
            0.9,
            1e-13,
            1e-13,
            32,
        )
        .unwrap();
        assert!(r.converged);
        let expected = std::f64::consts::FRAC_1_SQRT_2;
        assert!((r.u - expected).abs() < 1e-12);
        assert!((r.v - expected).abs() < 1e-12);
    }
}
