use crate::error::NurbsError;
use crate::homog::pow2_max_scale;
use crate::param::{dist, dot, norm, safe_unit_vec};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TangentMethod {
    Bessel,
    Akima5Point,
}

fn chord_norms_and_sin(a: &[f64], b: &[f64]) -> (f64, f64, f64) {
    let dim = a.len();
    let mut ua = vec![0.0_f64; dim];
    let mut ub = vec![0.0_f64; dim];
    let Some(na) = safe_unit_vec(a, &mut ua) else {
        return (0.0, 0.0, 0.0);
    };
    let Some(nb) = safe_unit_vec(b, &mut ub) else {
        return (0.0, 0.0, 0.0);
    };
    let cos_ab = dot(&ua, &ub);
    let mut perp = vec![0.0_f64; dim];
    for d in 0..dim {
        perp[d] = ub[d] - cos_ab * ua[d];
    }
    (na, nb, norm(&perp))
}

fn normalize_vec_with_scale(v: &[f64], ref_scale: f64, fallback_unit: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; v.len()];
    let n = safe_unit_vec(v, &mut out).unwrap_or(0.0);
    if n > 0.0 && n > 1e-12 * ref_scale {
        out
    } else if !fallback_unit.is_empty() {
        fallback_unit.to_vec()
    } else {
        if !out.is_empty() {
            out[0] = 1.0;
        }
        out
    }
}

pub fn estimate_tangents(
    points: &[f64],
    dim: usize,
    method: TangentMethod,
) -> Result<Vec<f64>, NurbsError> {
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
    for (idx, &v) in points.iter().enumerate() {
        if !v.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "tangent_points",
                index: idx,
                value: v,
            });
        }
    }

    let num_pts = points.len() / dim;
    if num_pts < 2 {
        return Err(NurbsError::DegenerateData {
            reason: "at least 2 points are required to estimate tangents",
        });
    }

    let n = num_pts - 1;
    let mut use_quarter = false;
    for &v in points {
        if v.abs() > 1e307 {
            use_quarter = true;
            break;
        }
    }

    let mut chords = Vec::with_capacity(n);
    let mut unit_chords = Vec::with_capacity(n);
    let mut chord_lens = Vec::with_capacity(n);
    for k in 0..n {
        let mut q = vec![0.0_f64; dim];
        for d in 0..dim {
            q[d] = if use_quarter {
                0.25 * points[(k + 1) * dim + d] - 0.25 * points[k * dim + d]
            } else {
                points[(k + 1) * dim + d] - points[k * dim + d]
            };
        }
        let mut uq = vec![0.0_f64; dim];
        let Some(len) = safe_unit_vec(&q, &mut uq) else {
            return Err(NurbsError::DuplicatePoints { index: k + 1 });
        };
        chords.push(q);
        unit_chords.push(uq);
        chord_lens.push(len);
    }

    if n == 1 {
        let mut out = Vec::with_capacity(2 * dim);
        out.extend_from_slice(&unit_chords[0]);
        out.extend_from_slice(&unit_chords[0]);
        return Ok(out);
    }

    let mut tangents = vec![0.0_f64; num_pts * dim];
    match method {
        TangentMethod::Bessel => {
            let mut raw = vec![vec![0.0_f64; dim]; num_pts];
            for k in 1..n {
                let d_prev = chord_lens[k - 1];
                let d_next = chord_lens[k];
                let m_len = d_prev.max(d_next);
                let dp = d_prev / m_len;
                let dn = d_next / m_len;
                let denom = dp + dn;
                let w_prev = dn / denom;
                let w_next = dp / denom;
                for d in 0..dim {
                    raw[k][d] = w_prev * unit_chords[k - 1][d] + w_next * unit_chords[k][d];
                }
            }
            for d in 0..dim {
                raw[0][d] = 2.0 * unit_chords[0][d] - raw[1][d];
                raw[n][d] = 2.0 * unit_chords[n - 1][d] - raw[n - 1][d];
            }
            for k in 0..num_pts {
                let fallback = if k < n {
                    &unit_chords[k]
                } else {
                    &unit_chords[n - 1]
                };
                let unit = normalize_vec_with_scale(&raw[k], 1.0, fallback);
                tangents[k * dim..(k + 1) * dim].copy_from_slice(&unit);
            }
        }
        TangentMethod::Akima5Point => {
            if n == 2 {
                return estimate_tangents(points, dim, TangentMethod::Bessel);
            }
            let max_chord_len = chord_lens.iter().copied().fold(0.0_f64, f64::max);
            let chord_scale = pow2_max_scale(max_chord_len);
            let scaled_chords: Vec<Vec<f64>> = chords
                .iter()
                .map(|c| c.iter().map(|&v| v / chord_scale).collect())
                .collect();
            let mut ext = Vec::with_capacity(n + 4);
            let mut q0 = vec![0.0_f64; dim];
            let mut qm1 = vec![0.0_f64; dim];
            let mut qn1 = vec![0.0_f64; dim];
            let mut qn2 = vec![0.0_f64; dim];
            for d in 0..dim {
                q0[d] = 2.0 * scaled_chords[0][d] - scaled_chords[1][d];
                qm1[d] = 2.0 * q0[d] - scaled_chords[0][d];
                qn1[d] = 2.0 * scaled_chords[n - 1][d] - scaled_chords[n - 2][d];
                qn2[d] = 2.0 * qn1[d] - scaled_chords[n - 1][d];
            }
            ext.push(qm1);
            ext.push(q0);
            ext.extend(scaled_chords);
            ext.push(qn1);
            ext.push(qn2);

            for k in 0..num_pts {
                let idx = k + 2;
                let (na_l, nb_l, sin_l) = chord_norms_and_sin(&ext[idx - 2], &ext[idx - 1]);
                let (na_r, nb_r, sin_r) = chord_norms_and_sin(&ext[idx], &ext[idx + 1]);
                let local_max = na_l.max(nb_l).max(na_r).max(nb_r);
                let alpha = if local_max > 0.0 {
                    let s_left = (na_l / local_max) * (nb_l / local_max);
                    let s_right = (na_r / local_max) * (nb_r / local_max);
                    let c_left = s_left * sin_l;
                    let c_right = s_right * sin_r;
                    let scale = s_left + s_right;
                    let denom = c_left + c_right;
                    if scale > 0.0 && denom > 1e-12 * scale {
                        c_left / denom
                    } else {
                        0.5
                    }
                } else {
                    0.5
                };
                let v: Vec<f64> = (0..dim)
                    .map(|d| (1.0 - alpha) * ext[idx - 1][d] + alpha * ext[idx][d])
                    .collect();
                let fallback = if k < n {
                    &unit_chords[k]
                } else {
                    &unit_chords[n - 1]
                };
                let unit = normalize_vec_with_scale(&v, nb_l.max(na_r), fallback);
                tangents[k * dim..(k + 1) * dim].copy_from_slice(&unit);
            }
        }
    }

    Ok(tangents)
}

fn cumulative_chord_lengths(pts: &[f64], dim: usize) -> Vec<f64> {
    let num_pts = pts.len() / dim;
    let mut cum = vec![0.0_f64; num_pts];
    for k in 1..num_pts {
        let a = &pts[(k - 1) * dim..k * dim];
        let b = &pts[k * dim..(k + 1) * dim];
        cum[k] = cum[k - 1] + dist(a, b);
    }
    cum
}

pub(super) fn point_to_segment_dist(pt: &[f64], a: &[f64], b: &[f64]) -> f64 {
    let dim = pt.len();
    let ab: Vec<f64> = (0..dim).map(|d| b[d] - a[d]).collect();
    let mut u_ab = vec![0.0_f64; dim];
    let ab_len = safe_unit_vec(&ab, &mut u_ab).unwrap_or(0.0);
    let t = if ab_len > 0.0 {
        let ap: Vec<f64> = (0..dim).map(|d| pt[d] - a[d]).collect();
        (dot(&ap, &u_ab) / ab_len).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut diff = vec![0.0_f64; dim];
    for d in 0..dim {
        diff[d] = pt[d] - (a[d] + t * ab[d]);
    }
    norm(&diff)
}

pub(super) fn detect_corners_and_inflections(
    pts: &[f64],
    dim: usize,
    corner_angle_deg: f64,
    norm_tol: f64,
) -> Vec<usize> {
    let num_pts = pts.len() / dim;
    let cos_thresh = corner_angle_deg.to_radians().cos();
    let mut splits = vec![0usize];
    let cum = cumulative_chord_lengths(pts, dim);
    let window = 4.0 * norm_tol;

    let mut prev_turn_2d = 0.0_f64;
    let mut prev_binormal_3d: Option<[f64; 3]> = None;
    let mut up = vec![0.0_f64; dim];
    let mut un = vec![0.0_f64; dim];

    for k in 1..(num_pts - 1) {
        let mut pk = k - 1;
        while pk > 0 && cum[k] - cum[pk] < window {
            pk -= 1;
        }
        let mut nk = k + 1;
        while nk + 1 < num_pts && cum[nk] - cum[k] < window {
            nk += 1;
        }
        let vp: Vec<f64> = (0..dim)
            .map(|d| pts[k * dim + d] - pts[pk * dim + d])
            .collect();
        let vn: Vec<f64> = (0..dim)
            .map(|d| pts[nk * dim + d] - pts[k * dim + d])
            .collect();
        let lp = safe_unit_vec(&vp, &mut up).unwrap_or(0.0);
        let ln = safe_unit_vec(&vn, &mut un).unwrap_or(0.0);
        if lp <= 0.0 || ln <= 0.0 {
            continue;
        }
        let perp_dev = point_to_segment_dist(
            &pts[k * dim..(k + 1) * dim],
            &pts[pk * dim..(pk + 1) * dim],
            &pts[nk * dim..(nk + 1) * dim],
        );
        if norm_tol > 0.0 && perp_dev <= norm_tol {
            continue;
        }
        let cos_a = dot(&up, &un).clamp(-1.0, 1.0);
        if cos_a < cos_thresh {
            if *splits.last().unwrap() < k {
                splits.push(k);
            }
            prev_turn_2d = 0.0;
            prev_binormal_3d = None;
            continue;
        }
        if dim == 2 {
            let turn = up[0] * un[1] - up[1] * un[0];
            if turn.abs() > 1e-4 {
                if prev_turn_2d != 0.0 && turn * prev_turn_2d < 0.0 && *splits.last().unwrap() < k {
                    splits.push(k);
                }
                prev_turn_2d = turn;
            }
        } else if dim == 3 {
            let bx = up[1] * un[2] - up[2] * un[1];
            let by = up[2] * un[0] - up[0] * un[2];
            let bz = up[0] * un[1] - up[1] * un[0];
            let bn = (bx * bx + by * by + bz * bz).sqrt();
            if bn > 1e-4 {
                let cur = [bx / bn, by / bn, bz / bn];
                if let Some(prev) = prev_binormal_3d {
                    let bdot = prev[0] * cur[0] + prev[1] * cur[1] + prev[2] * cur[2];
                    if bdot < -0.5 && *splits.last().unwrap() < k {
                        splits.push(k);
                    }
                }
                prev_binormal_3d = Some(cur);
            }
        }
    }
    if *splits.last().unwrap() != num_pts - 1 {
        splits.push(num_pts - 1);
    }

    if splits.len() == 2 && num_pts > 2 {
        let end_dist = dist(&pts[(num_pts - 1) * dim..num_pts * dim], &pts[..dim]);
        if end_dist <= 1e-12 {
            let mut best_dist = -1.0_f64;
            let mut farthest = num_pts / 2;
            for k in 1..(num_pts - 1) {
                let d = dist(&pts[k * dim..(k + 1) * dim], &pts[..dim]);
                if d > best_dist {
                    best_dist = d;
                    farthest = k;
                }
            }
            splits.insert(1, farthest);
        }
    }
    splits
}

pub(super) fn estimate_tangents_for_approx(
    pts: &[f64],
    dim: usize,
    method: TangentMethod,
    norm_tol: f64,
) -> Result<Vec<f64>, NurbsError> {
    let num_pts = pts.len() / dim;
    if num_pts <= 2 || norm_tol <= 0.0 {
        return estimate_tangents(pts, dim, method);
    }
    let cum = cumulative_chord_lengths(pts, dim);
    let avg_step = cum[num_pts - 1] / (num_pts - 1) as f64;
    if avg_step >= 4.0 * norm_tol {
        return estimate_tangents(pts, dim, method);
    }
    let window = 3.0 * norm_tol;
    let mut tans = vec![0.0_f64; num_pts * dim];
    let mut unit_buf = vec![0.0_f64; dim];
    for k in 0..num_pts {
        let mut p_idx = k;
        while p_idx > 0 && cum[k] - cum[p_idx] < window {
            p_idx -= 1;
        }
        let mut n_idx = k;
        while n_idx + 1 < num_pts && cum[n_idx] - cum[k] < window {
            n_idx += 1;
        }
        let t_vec: Vec<f64> = if p_idx < k && n_idx > k {
            let dp = cum[k] - cum[p_idx];
            let dn = cum[n_idx] - cum[k];
            let denom = dp + dn;
            let alpha = if denom > 0.0 { dp / denom } else { 0.5 };
            (0..dim)
                .map(|d| {
                    let vp = if dp > 0.0 {
                        (pts[k * dim + d] - pts[p_idx * dim + d]) / dp
                    } else {
                        0.0
                    };
                    let vn = if dn > 0.0 {
                        (pts[n_idx * dim + d] - pts[k * dim + d]) / dn
                    } else {
                        0.0
                    };
                    (1.0 - alpha) * vp + alpha * vn
                })
                .collect()
        } else if n_idx > k {
            (0..dim)
                .map(|d| pts[n_idx * dim + d] - pts[k * dim + d])
                .collect()
        } else {
            (0..dim)
                .map(|d| pts[k * dim + d] - pts[p_idx * dim + d])
                .collect()
        };
        if safe_unit_vec(&t_vec, &mut unit_buf).is_some() {
            tans[k * dim..(k + 1) * dim].copy_from_slice(&unit_buf);
        } else {
            tans[k * dim] = 1.0;
        }
    }
    Ok(tans)
}
