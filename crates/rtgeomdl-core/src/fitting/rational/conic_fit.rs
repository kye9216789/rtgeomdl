use super::fulllm::optimize_full_lm;
use super::{ConicFitResult, RationalFitOptions, RationalFitStrategy, ReparamMode};
use crate::conics::{
    classify_implicit_conic, eval_implicit_conic, implicit_to_rational_conic,
    normalize_implicit_coeffs, transform_implicit_from_normalized,
};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::fitting::{normalize_data, scaled_max_rms};
use crate::linalg::{symmetric_eigen_dense, LinalgPar};
use crate::query::{project_points_batch, ProjectionOptions};

#[inline]
fn safe_div_scale(v: f64, scale: f64, inv: f64) -> f64 {
    if inv.is_finite() {
        v * inv
    } else {
        v / scale
    }
}

#[inline]
fn safe_shifted_div(v: f64, center: f64, scale: f64, inv: f64) -> f64 {
    let diff = v - center;
    if diff.is_finite() {
        safe_div_scale(diff, scale, inv)
    } else if inv.is_finite() {
        v * inv - center * inv
    } else {
        v / scale - center / scale
    }
}

struct TaubinConicSolution {
    coeffs_orig: [f64; 6],
    coeffs_norm: [f64; 6],
    cx: f64,
    cy: f64,
    scale: f64,
}

fn taubin_implicit_conic_2d(pts_2d: &[[f64; 2]]) -> Result<TaubinConicSolution, NurbsError> {
    let m = pts_2d.len();
    if m < 5 {
        return Err(NurbsError::InvalidParameters {
            reason: "algebraic conic fit requires at least 5 points",
        });
    }

    let inv_m = 1.0 / m as f64;
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    for p in pts_2d {
        cx += p[0] * inv_m;
        cy += p[1] * inv_m;
    }

    let mut max_abs = 0.0_f64;
    for p in pts_2d {
        let dx = p[0] - cx;
        let dy = p[1] - cy;
        let ax = if dx.is_finite() {
            dx.abs()
        } else {
            (0.5 * p[0] - 0.5 * cx).abs()
        };
        let ay = if dy.is_finite() {
            dy.abs()
        } else {
            (0.5 * p[1] - 0.5 * cy).abs()
        };
        max_abs = max_abs.max(ax.max(ay));
    }
    if !max_abs.is_finite() || max_abs == 0.0 {
        return Err(NurbsError::DegenerateData {
            reason: "points are collapsed to a single location",
        });
    }
    let inv_max = 1.0 / max_abs;
    let mut rms_sq = 0.0_f64;
    for p in pts_2d {
        let sx = safe_shifted_div(p[0], cx, max_abs, inv_max);
        let sy = safe_shifted_div(p[1], cy, max_abs, inv_max);
        rms_sq += sx * sx + sy * sy;
    }
    let scale = max_abs * (rms_sq * inv_m).sqrt();
    if !scale.is_finite() || scale == 0.0 {
        return Err(NurbsError::DegenerateData {
            reason: "points are collapsed to a single location",
        });
    }
    let inv_s = 1.0 / scale;

    let mut z5_mean = [0.0_f64; 5];
    let mut z5_rows = Vec::with_capacity(m);
    let mut n5 = [0.0_f64; 25];

    for p in pts_2d {
        let x = safe_shifted_div(p[0], cx, scale, inv_s);
        let y = safe_shifted_div(p[1], cy, scale, inv_s);
        let z = [x * x, x * y, y * y, x, y];
        for i in 0..5 {
            z5_mean[i] += z[i];
        }
        z5_rows.push(z);

        let gx = [2.0 * x, y, 0.0, 1.0, 0.0];
        let gy = [0.0, x, 2.0 * y, 0.0, 1.0];
        for i in 0..5 {
            for j in 0..5 {
                n5[i * 5 + j] += gx[i] * gx[j] + gy[i] * gy[j];
            }
        }
    }
    for v in &mut z5_mean {
        *v /= m as f64;
    }
    for v in &mut n5 {
        *v /= m as f64;
    }

    let mut m5 = [0.0_f64; 25];
    for z in &z5_rows {
        let dz = [
            z[0] - z5_mean[0],
            z[1] - z5_mean[1],
            z[2] - z5_mean[2],
            z[3] - z5_mean[3],
            z[4] - z5_mean[4],
        ];
        for i in 0..5 {
            for j in 0..5 {
                m5[i * 5 + j] += dz[i] * dz[j];
            }
        }
    }
    for v in &mut m5 {
        *v /= m as f64;
    }

    let (n_evals, n_evecs) = symmetric_eigen_dense(&n5, 5, LinalgPar::Seq)?;
    let max_ne = n_evals.iter().copied().fold(0.0_f64, f64::max);
    if max_ne <= 1e-15 || n_evals[0] <= 1e-13 * max_ne {
        return Err(NurbsError::DegenerateData {
            reason: "points are collinear or degenerate for conic fitting",
        });
    }

    let mut n_inv_sqrt = [0.0_f64; 25];
    for i in 0..5 {
        for j in 0..5 {
            let mut sum = 0.0_f64;
            for k in 0..5 {
                sum += n_evecs[i * 5 + k] * n_evecs[j * 5 + k] / n_evals[k].sqrt();
            }
            n_inv_sqrt[i * 5 + j] = sum;
        }
    }

    let mut tmp = [0.0_f64; 25];
    for i in 0..5 {
        for j in 0..5 {
            let mut sum = 0.0_f64;
            for k in 0..5 {
                sum += m5[i * 5 + k] * n_inv_sqrt[k * 5 + j];
            }
            tmp[i * 5 + j] = sum;
        }
    }
    let mut s_mat = [0.0_f64; 25];
    for i in 0..5 {
        for j in 0..5 {
            let mut sum = 0.0_f64;
            for k in 0..5 {
                sum += n_inv_sqrt[i * 5 + k] * tmp[k * 5 + j];
            }
            s_mat[i * 5 + j] = sum;
        }
    }

    let (_s_evals, s_evecs) = symmetric_eigen_dense(&s_mat, 5, LinalgPar::Seq)?;
    let mut c5 = [0.0_f64; 5];
    for i in 0..5 {
        let mut sum = 0.0_f64;
        for k in 0..5 {
            sum += n_inv_sqrt[i * 5 + k] * s_evecs[k * 5];
        }
        c5[i] = sum;
    }
    let f_norm: f64 = -(0..5).map(|i| c5[i] * z5_mean[i]).sum::<f64>();
    let coeffs_norm = normalize_implicit_coeffs([c5[0], c5[1], c5[2], c5[3], c5[4], f_norm])?;
    let coeffs_orig = transform_implicit_from_normalized(coeffs_norm, cx, cy, scale)?;

    Ok(TaubinConicSolution {
        coeffs_orig,
        coeffs_norm,
        cx,
        cy,
        scale,
    })
}

fn project_point_to_implicit_conic(coeffs: [f64; 6], mut pt: [f64; 2]) -> [f64; 2] {
    let [a, b, c, d, e, _f] = coeffs;
    for _ in 0..10 {
        let val = eval_implicit_conic(coeffs, pt[0], pt[1]);
        let gx = 2.0 * a * pt[0] + b * pt[1] + d;
        let gy = b * pt[0] + 2.0 * c * pt[1] + e;
        let g2 = gx * gx + gy * gy;
        if g2 <= 1e-28 || val.abs() <= 1e-14 * g2.sqrt() {
            break;
        }
        let step = val / g2;
        pt[0] -= step * gx;
        pt[1] -= step * gy;
    }
    pt
}

pub fn fit_conic_arc(
    points: &[f64],
    dim: usize,
    refine: bool,
) -> Result<ConicFitResult, NurbsError> {
    if dim != 2 && dim != 3 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if points.len() % dim != 0 {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: points.len(),
        });
    }
    let num_pts = points.len() / dim;
    if num_pts < 5 {
        return Err(NurbsError::InvalidParameters {
            reason: "fit_conic_arc requires at least 5 points",
        });
    }
    for (idx, &v) in points.iter().enumerate() {
        if !v.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "conic_fit_points",
                index: idx,
                value: v,
            });
        }
    }

    let (origin, ux, uy, pts_2d) = if dim == 2 {
        let mut p2 = Vec::with_capacity(num_pts);
        for k in 0..num_pts {
            p2.push([points[2 * k], points[2 * k + 1]]);
        }
        (vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0], p2)
    } else {
        let inv_n = 1.0 / num_pts as f64;
        let mut mean = [0.0_f64; 3];
        for k in 0..num_pts {
            for d in 0..3 {
                mean[d] += points[3 * k + d] * inv_n;
            }
        }
        let mut max_abs = 0.0_f64;
        for k in 0..num_pts {
            for d in 0..3 {
                let diff = points[3 * k + d] - mean[d];
                let a = if diff.is_finite() {
                    diff.abs()
                } else {
                    (0.5 * points[3 * k + d] - 0.5 * mean[d]).abs()
                };
                if a > max_abs {
                    max_abs = a;
                }
            }
        }
        if !max_abs.is_finite() || max_abs == 0.0 {
            return Err(NurbsError::DegenerateData {
                reason: "points are collapsed to a single location",
            });
        }
        let inv_max = 1.0 / max_abs;
        let mut cov = [0.0_f64; 9];
        for k in 0..num_pts {
            let dx = [
                safe_shifted_div(points[3 * k], mean[0], max_abs, inv_max),
                safe_shifted_div(points[3 * k + 1], mean[1], max_abs, inv_max),
                safe_shifted_div(points[3 * k + 2], mean[2], max_abs, inv_max),
            ];
            for i in 0..3 {
                for j in 0..3 {
                    cov[i * 3 + j] += dx[i] * dx[j];
                }
            }
        }
        let (_evals, evecs) = symmetric_eigen_dense(&cov, 3, LinalgPar::Seq)?;
        let ax = vec![evecs[2], evecs[5], evecs[8]];
        let ay = vec![evecs[1], evecs[4], evecs[7]];
        let mut p2 = Vec::with_capacity(num_pts);
        for k in 0..num_pts {
            let dx = [
                points[3 * k] - mean[0],
                points[3 * k + 1] - mean[1],
                points[3 * k + 2] - mean[2],
            ];
            let x = dx[0] * ax[0] + dx[1] * ax[1] + dx[2] * ax[2];
            let y = dx[0] * ay[0] + dx[1] * ay[1] + dx[2] * ay[2];
            p2.push([x, y]);
        }
        (mean.to_vec(), ax, ay, p2)
    };

    let taubin = taubin_implicit_conic_2d(&pts_2d)?;
    let coeffs_n = taubin.coeffs_norm;
    let conic_type = classify_implicit_conic(coeffs_n)?;

    let inv_s = 1.0 / taubin.scale;
    let to_norm = |p: [f64; 2]| -> [f64; 2] {
        [
            safe_shifted_div(p[0], taubin.cx, taubin.scale, inv_s),
            safe_shifted_div(p[1], taubin.cy, taubin.scale, inv_s),
        ]
    };
    let p0_proj = project_point_to_implicit_conic(coeffs_n, to_norm(pts_2d[0]));
    let p2_proj = project_point_to_implicit_conic(coeffs_n, to_norm(pts_2d[num_pts - 1]));
    let pmid_proj = project_point_to_implicit_conic(coeffs_n, to_norm(pts_2d[num_pts / 2]));

    let end_gap = ((p0_proj[0] - p2_proj[0]).powi(2) + (p0_proj[1] - p2_proj[1]).powi(2)).sqrt();
    let mid_dist =
        ((p0_proj[0] - pmid_proj[0]).powi(2) + (p0_proj[1] - pmid_proj[1]).powi(2)).sqrt();
    let mut step_sum = 0.0_f64;
    for k in 1..num_pts {
        let a = to_norm(pts_2d[k - 1]);
        let b = to_norm(pts_2d[k]);
        step_sum += ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
    }
    let avg_step = step_sum / (num_pts - 1) as f64;
    let is_closed = end_gap <= 1e-6 * mid_dist
        || (num_pts >= 8 && end_gap <= 2.0 * avg_step && end_gap < 0.25 * mid_dist);

    let curve_2d_norm = if is_closed {
        let p_q1 = project_point_to_implicit_conic(coeffs_n, to_norm(pts_2d[num_pts / 4]));
        let p_q3 = project_point_to_implicit_conic(coeffs_n, to_norm(pts_2d[(3 * num_pts) / 4]));
        let c1 = implicit_to_rational_conic(coeffs_n, p0_proj, pmid_proj, p_q1)?;
        let c2 = implicit_to_rational_conic(coeffs_n, pmid_proj, p0_proj, p_q3)?;
        let mut cp = Vec::new();
        let mut ws = Vec::new();
        let mut kv = vec![0.0, 0.0, 0.0];
        let w1 = c1.weights().unwrap();
        let w2 = c2.weights().unwrap();
        cp.extend_from_slice(c1.ctrlpts());
        ws.extend_from_slice(w1);
        cp.extend_from_slice(&c2.ctrlpts()[2..]);
        ws.extend_from_slice(&w2[1..]);
        let k1 = c1.knots();
        let k2 = c2.knots();
        for &u in &k1[3..k1.len() - 3] {
            kv.push(0.5 * u);
        }
        kv.push(0.5);
        kv.push(0.5);
        for &u in &k2[3..k2.len() - 3] {
            kv.push(0.5 + 0.5 * u);
        }
        kv.extend_from_slice(&[1.0, 1.0, 1.0]);
        NurbsCurve::new(2, 2, cp, kv, Some(ws))?
    } else {
        implicit_to_rational_conic(coeffs_n, p0_proj, p2_proj, pmid_proj)?
    };

    let n_cp = curve_2d_norm.num_ctrlpts();
    let cp_n = curve_2d_norm.ctrlpts();
    let mut curve = if dim == 2 {
        let mut cp2 = Vec::with_capacity(n_cp * 2);
        for i in 0..n_cp {
            cp2.push(taubin.cx + taubin.scale * cp_n[2 * i]);
            cp2.push(taubin.cy + taubin.scale * cp_n[2 * i + 1]);
        }
        NurbsCurve::new(
            2,
            2,
            cp2,
            curve_2d_norm.knots().to_vec(),
            curve_2d_norm.weights().map(|w| w.to_vec()),
        )?
    } else {
        let mut cp3 = Vec::with_capacity(n_cp * 3);
        for i in 0..n_cp {
            let x = taubin.cx + taubin.scale * cp_n[2 * i];
            let y = taubin.cy + taubin.scale * cp_n[2 * i + 1];
            for d in 0..3 {
                cp3.push(origin[d] + x * ux[d] + y * uy[d]);
            }
        }
        NurbsCurve::new(
            2,
            3,
            cp3,
            curve_2d_norm.knots().to_vec(),
            curve_2d_norm.weights().map(|w| w.to_vec()),
        )?
    };

    let proj_opts = ProjectionOptions {
        point_tol: 1e-12 * taubin.scale,
        cosine_tol: 1e-12,
        ..ProjectionOptions::default()
    };
    let proj = project_points_batch(&curve, points, None, Some(proj_opts))?;
    let (mut max_error, mut rms_error) = scaled_max_rms(&proj.distances);
    let mut converged = true;

    if refine && max_error > 1e-12 * taubin.scale && num_pts >= curve.num_ctrlpts() {
        let norm_data = normalize_data(points, dim)?;
        let inv_scale = 1.0 / norm_data.scale;
        let mut init_cp_norm = vec![0.0_f64; n_cp * dim];
        let orig_cp = curve.ctrlpts();
        for i in 0..n_cp {
            for d in 0..dim {
                init_cp_norm[i * dim + d] = safe_shifted_div(
                    orig_cp[i * dim + d],
                    norm_data.center[d],
                    norm_data.scale,
                    inv_scale,
                );
            }
        }
        let init_w: Vec<f64> = match curve.weights() {
            Some(ws) => {
                let s0 = ws[0];
                ws.iter().map(|&w| w / s0).collect()
            }
            None => vec![1.0_f64; n_cp],
        };
        let min_w = init_w.iter().copied().fold(f64::INFINITY, f64::min);
        let max_w = init_w.iter().copied().fold(0.0_f64, f64::max);
        let init_ratio = if min_w > 0.0 { max_w / min_w } else { 1.0 };
        let ref_opts = RationalFitOptions {
            strategy: RationalFitStrategy::FullLm,
            reparam: ReparamMode::SchurOdr,
            pin_endpoints: false,
            max_weight_ratio: 100.0_f64.max(2.0 * init_ratio),
            max_iter: 25,
            tol: 1e-10,
            use_sk_init: false,
            ..RationalFitOptions::default()
        };
        let mut ref_params = proj.params.clone();
        let fix_last = n_cp == 3;
        let (mut ref_cp, ref_w, _, ref_conv) = optimize_full_lm(
            &norm_data.points,
            dim,
            2,
            n_cp,
            curve.knots(),
            &mut ref_params,
            &init_w,
            Some(&init_cp_norm),
            &ref_opts,
            false,
            fix_last,
            None,
        )?;
        norm_data.unscale_ctrlpts(&mut ref_cp);
        let cand_curve = NurbsCurve::new(2, dim, ref_cp, curve.knots().to_vec(), Some(ref_w))?;
        let cand_proj =
            project_points_batch(&cand_curve, points, Some(&ref_params), Some(proj_opts))?;
        let (cand_max, cand_rms) = scaled_max_rms(&cand_proj.distances);
        if cand_rms < rms_error || (cand_rms <= rms_error && ref_conv) {
            curve = cand_curve;
            max_error = cand_max;
            rms_error = cand_rms;
            converged = ref_conv;
        }
    }

    Ok(ConicFitResult {
        curve,
        conic_type,
        implicit_coeffs: taubin.coeffs_orig,
        max_error,
        rms_error,
        converged,
    })
}
