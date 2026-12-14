use super::{cross3, dot3, norm3, normalize3, validate_finite_slice};
use crate::bezier::binomial;
use crate::conics::make_one_conic_arc;
use crate::curve::NurbsCurve;
use crate::curve_ops::make_compatible;
use crate::error::NurbsError;
use crate::param::{dot, norm};
use crate::roots::solve_2x2_closed_form;
use crate::surface::NurbsSurface;
use std::f64::consts::{FRAC_PI_2, PI};

pub fn make_bilinear_surface(
    p00: &[f64],
    p10: &[f64],
    p01: &[f64],
    p11: &[f64],
) -> Result<NurbsSurface, NurbsError> {
    let dim = p00.len();
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    for (pt, name) in [(p00, "p00"), (p10, "p10"), (p01, "p01"), (p11, "p11")] {
        if pt.len() != dim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: dim,
                actual: pt.len(),
            });
        }
        validate_finite_slice(pt, name)?;
    }
    let mut ctrlpts = Vec::with_capacity(4 * dim);
    ctrlpts.extend_from_slice(p00);
    ctrlpts.extend_from_slice(p01);
    ctrlpts.extend_from_slice(p10);
    ctrlpts.extend_from_slice(p11);
    NurbsSurface::new(
        1,
        1,
        2,
        2,
        dim,
        ctrlpts,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        None,
    )
}

pub fn make_extruded_surface(
    profile: &NurbsCurve,
    direction: &[f64],
    distance: f64,
) -> Result<NurbsSurface, NurbsError> {
    let dim = profile.dim();
    if direction.len() != dim {
        return Err(NurbsError::OutputBufferMismatch {
            expected: dim,
            actual: direction.len(),
        });
    }
    validate_finite_slice(direction, "direction")?;
    if !distance.is_finite() {
        return Err(NurbsError::NonFiniteValue {
            context: "distance",
            index: 0,
            value: distance,
        });
    }
    let disp: Vec<f64> = direction.iter().map(|&d| distance * d).collect();
    if norm(&disp) <= 1e-15 {
        return Err(NurbsError::DegenerateData {
            reason: "extrusion displacement vector must be non-zero",
        });
    }

    let nu = profile.num_ctrlpts();
    let src = profile.ctrlpts();
    let mut ctrlpts = Vec::with_capacity(nu * 2 * dim);
    for i in 0..nu {
        let p = &src[i * dim..(i + 1) * dim];
        ctrlpts.extend_from_slice(p);
        for d in 0..dim {
            ctrlpts.push(p[d] + disp[d]);
        }
    }
    let weights = profile.weights().map(|w| {
        let mut ws = Vec::with_capacity(nu * 2);
        for &wi in w {
            ws.push(wi);
            ws.push(wi);
        }
        ws
    });
    NurbsSurface::new(
        profile.degree(),
        1,
        nu,
        2,
        dim,
        ctrlpts,
        profile.knots().to_vec(),
        vec![0.0, 0.0, 1.0, 1.0],
        weights,
    )
}

pub fn make_ruled_surface(
    curve0: &NurbsCurve,
    curve1: &NurbsCurve,
) -> Result<NurbsSurface, NurbsError> {
    let dim = curve0.dim();
    if curve1.dim() != dim {
        return Err(NurbsError::InvalidDimension { dim: curve1.dim() });
    }
    let compat = make_compatible(&[curve0.clone(), curve1.clone()], 1e-12)?;
    let c0 = &compat[0];
    let c1 = &compat[1];
    let nu = c0.num_ctrlpts();

    let mut ctrlpts = Vec::with_capacity(nu * 2 * dim);
    let p0 = c0.ctrlpts();
    let p1 = c1.ctrlpts();
    for i in 0..nu {
        ctrlpts.extend_from_slice(&p0[i * dim..(i + 1) * dim]);
        ctrlpts.extend_from_slice(&p1[i * dim..(i + 1) * dim]);
    }
    let weights = match (c0.weights(), c1.weights()) {
        (Some(w0), Some(w1)) => {
            let mut ws = Vec::with_capacity(nu * 2);
            for i in 0..nu {
                ws.push(w0[i]);
                ws.push(w1[i]);
            }
            Some(ws)
        }
        _ => None,
    };
    NurbsSurface::new(
        c0.degree(),
        1,
        nu,
        2,
        dim,
        ctrlpts,
        c0.knots().to_vec(),
        vec![0.0, 0.0, 1.0, 1.0],
        weights,
    )
}

pub fn make_revolved_surface(
    profile: &NurbsCurve,
    axis_origin: &[f64],
    axis_dir: &[f64],
    angle: f64,
) -> Result<NurbsSurface, NurbsError> {
    if profile.dim() != 3 {
        return Err(NurbsError::InvalidDimension { dim: profile.dim() });
    }
    if axis_origin.len() != 3 {
        return Err(NurbsError::OutputBufferMismatch {
            expected: 3,
            actual: axis_origin.len(),
        });
    }
    if axis_dir.len() != 3 {
        return Err(NurbsError::OutputBufferMismatch {
            expected: 3,
            actual: axis_dir.len(),
        });
    }
    validate_finite_slice(axis_origin, "axis_origin")?;
    validate_finite_slice(axis_dir, "axis_dir")?;
    if !angle.is_finite() {
        return Err(NurbsError::NonFiniteValue {
            context: "angle",
            index: 0,
            value: angle,
        });
    }
    let two_pi = 2.0 * PI;
    let abs_angle = angle.abs();
    if abs_angle <= 1e-12 || abs_angle > two_pi + 1e-12 {
        return Err(NurbsError::InvalidRange {
            reason: "revolution angle magnitude must lie in (0, 2*pi]",
        });
    }
    let eff_angle = if abs_angle > two_pi {
        angle.signum() * two_pi
    } else {
        angle
    };
    let eff_abs = eff_angle.abs();
    let t_hat = normalize3(
        [axis_dir[0], axis_dir[1], axis_dir[2]],
        1e-15,
        "revolution axis direction must be non-zero",
    )?;
    let s_origin = [axis_origin[0], axis_origin[1], axis_origin[2]];

    let narcs = if eff_abs <= FRAC_PI_2 + 1e-12 {
        1usize
    } else if eff_abs <= PI + 1e-12 {
        2usize
    } else if eff_abs <= 3.0 * FRAC_PI_2 + 1e-12 {
        3usize
    } else {
        4usize
    };
    let dtheta = eff_angle / narcs as f64;
    let wm = (0.5 * dtheta).cos();
    let nu = 2 * narcs + 1;
    let nv = profile.num_ctrlpts();
    let full_rev = (eff_abs - two_pi).abs() <= 1e-12;

    let mut knots_u = Vec::with_capacity(nu + 3);
    knots_u.extend_from_slice(&[0.0, 0.0, 0.0]);
    for k in 1..narcs {
        let u = k as f64 / narcs as f64;
        knots_u.push(u);
        knots_u.push(u);
    }
    knots_u.extend_from_slice(&[1.0, 1.0, 1.0]);

    let w_arc: Vec<f64> = (0..nu)
        .map(|i| if i % 2 == 0 { 1.0 } else { wm })
        .collect();
    let mut ctrlpts = vec![0.0_f64; nu * nv * 3];
    let mut weights = vec![0.0_f64; nu * nv];

    let src = profile.ctrlpts();
    for j in 0..nv {
        let pj = [src[j * 3], src[j * 3 + 1], src[j * 3 + 2]];
        let wj = profile.weights().map_or(1.0, |w| w[j]);
        let diff = [pj[0] - s_origin[0], pj[1] - s_origin[1], pj[2] - s_origin[2]];
        let proj = dot3(diff, t_hat);
        let oj = [
            s_origin[0] + proj * t_hat[0],
            s_origin[1] + proj * t_hat[1],
            s_origin[2] + proj * t_hat[2],
        ];
        let vr = [pj[0] - oj[0], pj[1] - oj[1], pj[2] - oj[2]];
        let rj = norm3(vr);

        if rj <= 1e-14 {
            for (i, &wa) in w_arc.iter().enumerate() {
                let idx = i * nv + j;
                ctrlpts[idx * 3..idx * 3 + 3].copy_from_slice(&pj);
                weights[idx] = wa * wj;
            }
            continue;
        }

        let inv_r = 1.0 / rj;
        let x_hat = [vr[0] * inv_r, vr[1] * inv_r, vr[2] * inv_r];
        let y_hat = cross3(t_hat, x_hat);
        let mid_r = rj / wm;

        for k in 0..narcs {
            let i0 = 2 * k;
            let p0 = if k == 0 {
                pj
            } else {
                let (sa, ca) = (k as f64 * dtheta).sin_cos();
                [
                    oj[0] + rj * (ca * x_hat[0] + sa * y_hat[0]),
                    oj[1] + rj * (ca * x_hat[1] + sa * y_hat[1]),
                    oj[2] + rj * (ca * x_hat[2] + sa * y_hat[2]),
                ]
            };
            let idx0 = i0 * nv + j;
            ctrlpts[idx0 * 3..idx0 * 3 + 3].copy_from_slice(&p0);
            weights[idx0] = wj;

            let i1 = i0 + 1;
            let (sm, cm) = ((k as f64 + 0.5) * dtheta).sin_cos();
            let pm = [
                oj[0] + mid_r * (cm * x_hat[0] + sm * y_hat[0]),
                oj[1] + mid_r * (cm * x_hat[1] + sm * y_hat[1]),
                oj[2] + mid_r * (cm * x_hat[2] + sm * y_hat[2]),
            ];
            let idx1 = i1 * nv + j;
            ctrlpts[idx1 * 3..idx1 * 3 + 3].copy_from_slice(&pm);
            weights[idx1] = wm * wj;
        }

        let i_last = 2 * narcs;
        let p_last = if full_rev {
            pj
        } else {
            let (sa, ca) = eff_angle.sin_cos();
            [
                oj[0] + rj * (ca * x_hat[0] + sa * y_hat[0]),
                oj[1] + rj * (ca * x_hat[1] + sa * y_hat[1]),
                oj[2] + rj * (ca * x_hat[2] + sa * y_hat[2]),
            ]
        };
        let idx_last = i_last * nv + j;
        ctrlpts[idx_last * 3..idx_last * 3 + 3].copy_from_slice(&p_last);
        weights[idx_last] = wj;
    }

    NurbsSurface::new(
        2,
        profile.degree(),
        nu,
        nv,
        3,
        ctrlpts,
        knots_u,
        profile.knots().to_vec(),
        Some(weights),
    )
}

fn bernstein_mul_2x2(a: [f64; 3], b: [f64; 3]) -> [f64; 5] {
    let mut out = [0.0_f64; 5];
    for (k, out_k) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for (r, &ar) in a.iter().enumerate() {
            if k >= r && k - r <= 2 {
                let s = k - r;
                acc += binomial(2, r) * binomial(2, s) * ar * b[s];
            }
        }
        *out_k = acc / binomial(4, k);
    }
    out
}

pub fn make_spherical_triangle(
    center: &[f64],
    radius: f64,
    dir_a: &[f64],
    dir_b: &[f64],
    dir_c: &[f64],
) -> Result<NurbsSurface, NurbsError> {
    for (arr, name) in [
        (center, "center"),
        (dir_a, "dir_a"),
        (dir_b, "dir_b"),
        (dir_c, "dir_c"),
    ] {
        if arr.len() != 3 {
            return Err(NurbsError::OutputBufferMismatch {
                expected: 3,
                actual: arr.len(),
            });
        }
        validate_finite_slice(arr, name)?;
    }
    if !radius.is_finite() || radius <= 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "sphere radius must be finite and strictly positive",
        });
    }

    let a_u = normalize3(
        [dir_a[0], dir_a[1], dir_a[2]],
        1e-15,
        "dir_a must be non-zero",
    )?;
    let b_u = normalize3(
        [dir_b[0], dir_b[1], dir_b[2]],
        1e-15,
        "dir_b must be non-zero",
    )?;
    let c_u = normalize3(
        [dir_c[0], dir_c[1], dir_c[2]],
        1e-15,
        "dir_c must be non-zero",
    )?;

    let det = dot3(a_u, cross3(b_u, c_u)).abs();
    if det <= 1e-10 {
        return Err(NurbsError::DegenerateData {
            reason: "spherical triangle directions must not be coplanar",
        });
    }
    if 1.0 + dot3(a_u, c_u) <= 1e-6 || 1.0 + dot3(b_u, c_u) <= 1e-6 {
        return Err(NurbsError::DegenerateData {
            reason: "dir_a and dir_b must not be antipodal to dir_c",
        });
    }
    let ab_sum = [a_u[0] + b_u[0], a_u[1] + b_u[1], a_u[2] + b_u[2]];
    let m_u = normalize3(
        ab_sum,
        1e-6,
        "dir_a and dir_b must not be antipodal to each other",
    )?;
    if 1.0 + dot3(m_u, c_u) <= 1e-6 {
        return Err(NurbsError::DegenerateData {
            reason: "spherical triangle midpoint must not be antipodal to dir_c",
        });
    }

    let e3 = c_u;
    let a_dot_e3 = dot3(a_u, e3);
    let a_perp = [
        a_u[0] - a_dot_e3 * e3[0],
        a_u[1] - a_dot_e3 * e3[1],
        a_u[2] - a_dot_e3 * e3[2],
    ];
    let e1 = normalize3(a_perp, 1e-12, "dir_a is collinear with dir_c")?;
    let e2 = cross3(e3, e1);

    let stereographic = |q: [f64; 3]| -> [f64; 2] {
        let denom = 1.0 + dot3(q, e3);
        [dot3(q, e1) / denom, dot3(q, e2) / denom]
    };
    let a2 = stereographic(a_u);
    let b2 = stereographic(b_u);
    let m2 = stereographic(m_u);

    let a2_sq = a2[0] * a2[0] + a2[1] * a2[1];
    let m2_sq = m2[0] * m2[0] + m2[1] * m2[1];
    let b2_sq = b2[0] * b2[0] + b2[1] * b2[1];
    let (ox, oy) = solve_2x2_closed_form(
        2.0 * (m2[0] - a2[0]),
        2.0 * (m2[1] - a2[1]),
        2.0 * (b2[0] - a2[0]),
        2.0 * (b2[1] - a2[1]),
        m2_sq - a2_sq,
        b2_sq - a2_sq,
        1e-12,
    )
    .ok_or(NurbsError::DegenerateData {
        reason: "stereographic projection of great circle arc is degenerate",
    })?;

    let ra = [a2[0] - ox, a2[1] - oy];
    let rb = [b2[0] - ox, b2[1] - oy];
    let mut ta = [-ra[1], ra[0]];
    if ta[0] * (m2[0] - a2[0]) + ta[1] * (m2[1] - a2[1]) < 0.0 {
        ta = [-ta[0], -ta[1]];
    }
    let mut tb = [-rb[1], rb[0]];
    if tb[0] * (b2[0] - m2[0]) + tb[1] * (b2[1] - m2[1]) < 0.0 {
        tb = [-tb[0], -tb[1]];
    }

    let arc = make_one_conic_arc(&a2, &ta, &b2, &tb, &m2)?;
    if !arc.w1.is_finite() || arc.w1 <= 1e-12 {
        return Err(NurbsError::DegenerateData {
            reason: "stereographic spherical arc requires a strictly positive conic weight",
        });
    }

    let gx = [arc.p0[0], arc.w1 * arc.p1[0], arc.p2[0]];
    let gy = [arc.p0[1], arc.w1 * arc.p1[1], arc.p2[1]];
    let gw = [1.0, arc.w1, 1.0];

    let px = bernstein_mul_2x2(gx, gw);
    let py = bernstein_mul_2x2(gy, gw);
    let rw = bernstein_mul_2x2(gw, gw);
    let gx2 = bernstein_mul_2x2(gx, gx);
    let gy2 = bernstein_mul_2x2(gy, gy);
    let mut sq = [0.0_f64; 5];
    for k in 0..5 {
        sq[k] = gx2[k] + gy2[k];
    }

    let to_world = |lx: f64, ly: f64, lz: f64| -> [f64; 3] {
        [
            center[0] + radius * (lx * e1[0] + ly * e2[0] + lz * e3[0]),
            center[1] + radius * (lx * e1[1] + ly * e2[1] + lz * e3[1]),
            center[2] + radius * (lx * e1[2] + ly * e2[2] + lz * e3[2]),
        ]
    };

    let mut ctrlpts = vec![0.0_f64; 5 * 3 * 3];
    let mut weights = vec![0.0_f64; 5 * 3];
    for k in 0..5 {
        let w0 = rw[k] + sq[k];
        let p0 = to_world(2.0 * px[k] / w0, 2.0 * py[k] / w0, (rw[k] - sq[k]) / w0);
        let idx0 = k * 3;
        ctrlpts[idx0 * 3..idx0 * 3 + 3].copy_from_slice(&p0);
        weights[idx0] = w0;

        let w1 = rw[k];
        let p1 = to_world(px[k] / w1, py[k] / w1, 1.0);
        let idx1 = k * 3 + 1;
        ctrlpts[idx1 * 3..idx1 * 3 + 3].copy_from_slice(&p1);
        weights[idx1] = w1;

        let p2 = to_world(0.0, 0.0, 1.0);
        let idx2 = k * 3 + 2;
        ctrlpts[idx2 * 3..idx2 * 3 + 3].copy_from_slice(&p2);
        weights[idx2] = w1;
    }

    NurbsSurface::new(
        4,
        2,
        5,
        3,
        3,
        ctrlpts,
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        Some(weights),
    )
}

pub fn scale_surface_nonuniform(
    surface: &NurbsSurface,
    center: &[f64],
    scales: &[f64],
    frame: Option<&[f64]>,
) -> Result<NurbsSurface, NurbsError> {
    let dim = surface.dim();
    if center.len() != dim {
        return Err(NurbsError::OutputBufferMismatch {
            expected: dim,
            actual: center.len(),
        });
    }
    if scales.len() != dim {
        return Err(NurbsError::OutputBufferMismatch {
            expected: dim,
            actual: scales.len(),
        });
    }
    validate_finite_slice(center, "center")?;
    validate_finite_slice(scales, "scales")?;

    let mut a = vec![0.0_f64; dim * dim];
    let mut t = vec![0.0_f64; dim];

    match frame {
        Some(f) => {
            if f.len() != dim * dim {
                return Err(NurbsError::OutputBufferMismatch {
                    expected: dim * dim,
                    actual: f.len(),
                });
            }
            validate_finite_slice(f, "frame")?;
            let mut axes = vec![0.0_f64; dim * dim];
            for k in 0..dim {
                let row = &f[k * dim..(k + 1) * dim];
                let len = norm(row);
                if len <= 1e-15 {
                    return Err(NurbsError::DegenerateData {
                        reason: "scaling frame axis must be non-zero",
                    });
                }
                let inv = 1.0 / len;
                for d in 0..dim {
                    axes[k * dim + d] = row[d] * inv;
                }
            }
            for i in 0..dim {
                let ri = &axes[i * dim..(i + 1) * dim];
                for j in (i + 1)..dim {
                    let rj = &axes[j * dim..(j + 1) * dim];
                    if dot(ri, rj).abs() > 1e-6 {
                        return Err(NurbsError::InvalidParameters {
                            reason: "scaling frame axes must be mutually orthogonal",
                        });
                    }
                }
            }
            for k in 0..dim {
                let rk = &axes[k * dim..(k + 1) * dim];
                let sk = scales[k];
                for r in 0..dim {
                    for c in 0..dim {
                        a[r * dim + c] += sk * rk[r] * rk[c];
                    }
                }
            }
            for r in 0..dim {
                let mut ac = 0.0_f64;
                for c in 0..dim {
                    ac += a[r * dim + c] * center[c];
                }
                t[r] = center[r] - ac;
            }
        }
        None => {
            for d in 0..dim {
                a[d * dim + d] = scales[d];
                t[d] = (1.0 - scales[d]) * center[d];
            }
        }
    }

    surface.transform_affine(&a, &t)
}
