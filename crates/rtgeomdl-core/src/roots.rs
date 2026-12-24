use crate::error::NurbsError;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RootResult1D {
    pub x: f64,
    pub f_val: f64,
    pub iterations: usize,
    pub converged: bool,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RootResult2D {
    pub u: f64,
    pub v: f64,
    pub residual: f64,
    pub iterations: usize,
    pub converged: bool,
}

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

    let (mut xl, mut xh) = if fa < 0.0 { (a, b) } else { (b, a) };

    let mid0 = if (a + b).is_finite() {
        0.5 * (a + b)
    } else {
        0.5 * a + 0.5 * b
    };
    let mut x = if x0 > a && x0 < b { x0 } else { mid0 };
    let mut dx_old = if (b - a).is_finite() {
        (b - a).abs()
    } else {
        f64::MAX
    };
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

        if f < 0.0 {
            xl = x;
        } else {
            xh = x;
        }

        let (lo_br, hi_br) = if xl <= xh { (xl, xh) } else { (xh, xl) };
        let bad_deriv = !df.is_finite() || df == 0.0 || !f.is_finite();
        let (use_bisect, step, x_cand) = if bad_deriv {
            (true, 0.0, 0.0)
        } else {
            let s = f / df;
            let cand = x - s;
            let out_of_range = !cand.is_finite() || cand <= lo_br || cand >= hi_br;
            let too_slow = !s.is_finite() || s.abs() > 0.5 * dx_old;
            (out_of_range || too_slow, s, cand)
        };

        let prev = x;
        let at_ulp_limit = if use_bisect {
            dx_old = dx;
            let diff = xh - xl;
            dx = if diff.is_finite() {
                0.5 * diff
            } else {
                0.5 * xh - 0.5 * xl
            };
            x = xl + dx;
            let x_ulp = 2.0 * f64::EPSILON * x.abs();
            x == xl || x == xh || (xl - x).abs() <= x_ulp
        } else {
            dx_old = dx;
            dx = step;
            x = x_cand;
            let x_ulp = 2.0 * f64::EPSILON * x.abs();
            x == prev || (prev - x).abs() <= x_ulp
        };

        if x != prev {
            (f, df) = f_and_df(x)?;
        }

        let span_width = (xh - xl).abs();
        if at_ulp_limit
            || dx.abs() <= tol_x
            || f.abs() <= tol_f
            || (span_width.is_finite() && span_width <= tol_x)
        {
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
    let r0 = a00.abs().max(a01.abs());
    let r1 = a10.abs().max(a11.abs());
    if !r0.is_finite() || r0 == 0.0 || !r1.is_finite() || r1 == 0.0 {
        return None;
    }
    let u00 = a00 / r0;
    let u01 = a01 / r0;
    let u10 = a10 / r1;
    let u11 = a11 / r1;

    let c0 = u00.abs().max(u10.abs());
    let c1 = u01.abs().max(u11.abs());
    if c0 == 0.0 || c1 == 0.0 {
        return None;
    }
    let m00 = u00 / c0;
    let m01 = u01 / c1;
    let m10 = u10 / c0;
    let m11 = u11 / c1;

    let det = m00 * m11 - m01 * m10;
    if !det.is_finite() || det.abs() <= rel_eps {
        return None;
    }

    let y0 = b0 / r0;
    let y1 = b1 / r1;
    if !y0.is_finite() || !y1.is_finite() {
        return None;
    }
    let b_scale = y0.abs().max(y1.abs());
    if b_scale == 0.0 {
        return Some((0.0, 0.0));
    }
    let z0 = y0 / b_scale;
    let z1 = y1 / b_scale;

    let t0 = (m11 * z0 - m01 * z1) / det;
    let t1 = (-m10 * z0 + m00 * z1) / det;
    let x0 = if (t0 * b_scale).is_finite() {
        (t0 * b_scale) / c0
    } else {
        (t0 / c0) * b_scale
    };
    let x1 = if (t1 * b_scale).is_finite() {
        (t1 * b_scale) / c1
    } else {
        (t1 / c1) * b_scale
    };
    if x0.is_finite() && x1.is_finite() {
        Some((x0, x1))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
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
    if !u_min.is_finite()
        || !u_max.is_finite()
        || !v_min.is_finite()
        || !v_max.is_finite()
        || u_min > u_max
        || v_min > v_max
    {
        return Err(NurbsError::InvalidRange {
            reason: "2D solver bounds must be finite and satisfy min <= max",
        });
    }
    if !u0.is_finite()
        || !v0.is_finite()
        || !tol_step.is_finite()
        || tol_step < 0.0
        || !tol_res.is_finite()
        || tol_res < 0.0
    {
        return Err(NurbsError::InvalidRange {
            reason: "2D solver initial point and tolerances must be finite and non-negative",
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

        let mut alpha = 1.0_f64;
        let mut accepted = false;
        for _ in 0..20 {
            let nu = (u + alpha * du).clamp(u_min, u_max);
            let nv = (v + alpha * dv).clamp(v_min, v_max);
            let ((nf0, nf1), nj) = f_and_j(nu, nv)?;
            let nres = nf0.hypot(nf1);
            let step_norm = (nu - u).hypot(nv - v);

            if nres < res {
                u = nu;
                v = nv;
                f0 = nf0;
                f1 = nf1;
                j = nj;
                res = nres;
                accepted = true;
                if res <= tol_res {
                    return Ok(RootResult2D {
                        u,
                        v,
                        residual: res,
                        iterations: iter,
                        converged: true,
                    });
                }
                if step_norm <= tol_step {
                    return Ok(RootResult2D {
                        u,
                        v,
                        residual: res,
                        iterations: iter,
                        converged: false,
                    });
                }
                break;
            }
            if step_norm <= tol_step {
                return Ok(RootResult2D {
                    u,
                    v,
                    residual: res,
                    iterations: iter,
                    converged: res <= tol_res,
                });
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
    fn validation_195_ulp_exit_residual_matches_returned_point() {
        let a = 1.0;
        let b = a + 2.0_f64.powi(-48);
        let x0 = a + 2.0_f64.powi(-50);
        let r = x0.next_up();
        let newton = safeguarded_newton_1d(|x| Ok((x - r, 1.0)), a, b, x0, 0.0, 0.0, 2).unwrap();
        assert_eq!(newton.x, r);
        assert_eq!(newton.f_val, 0.0);
        assert!(newton.converged);

        // With Newton disabled, the updated bracket two ULPs wide reaches
        // its exact midpoint in one bisection and takes the ULP exit there.
        let bisect = safeguarded_newton_1d(
            |x| Ok((x - r, 0.0)),
            x0.next_down(),
            r.next_up(),
            x0,
            0.0,
            0.0,
            2,
        )
        .unwrap();
        assert_eq!(bisect.x, r);
        assert_eq!(bisect.f_val, 0.0);
        assert!(bisect.converged);
    }

    #[test]
    fn test_safeguarded_newton_1d_smooth_and_flat() {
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

        let r_end =
            safeguarded_newton_1d(|x| Ok((x - 1.0, 1.0)), 1.0, 2.0, 1.5, 1e-12, 1e-12, 10).unwrap();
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

        assert!(matches!(
            safeguarded_newton_2d(
                |u, v| Ok(((u, v), (1.0, 0.0, 0.0, 1.0))),
                (f64::NAN, 1.0),
                (0.0, 1.0),
                0.5,
                0.5,
                1e-12,
                1e-12,
                10,
            ),
            Err(NurbsError::InvalidRange { .. })
        ));

        let r_bound = safeguarded_newton_2d(
            |u, v| Ok(((u - 1.0, v - 1.0), (1.0, 0.0, 0.0, 1.0))),
            (0.0, 0.5),
            (0.0, 0.5),
            0.25,
            0.25,
            1e-12,
            1e-12,
            16,
        )
        .unwrap();
        assert!(!r_bound.converged);
        assert!((r_bound.u - 0.5).abs() < 1e-14);
        assert!((r_bound.v - 0.5).abs() < 1e-14);
    }
}
