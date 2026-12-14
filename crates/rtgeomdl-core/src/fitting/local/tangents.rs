use crate::error::NurbsError;
use crate::param::{dist_sq, dot, norm, norm_sq};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TangentMethod {
    Bessel,
    Akima5Point,
}

#[inline]
fn cross_mag(a: &[f64], b: &[f64]) -> f64 {
    let ab = dot(a, b);
    (norm_sq(a) * norm_sq(b) - ab * ab).max(0.0).sqrt()
}

fn normalize_vec(v: &[f64], fallback: &[f64]) -> Vec<f64> {
    let n = norm(v);
    let nf = norm(fallback);
    if n > 0.0 && n > 1e-12 * nf {
        v.iter().map(|&x| x / n).collect()
    } else if nf > 0.0 {
        fallback.iter().map(|&x| x / nf).collect()
    } else {
        let mut out = vec![0.0_f64; v.len()];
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
    let mut chords = Vec::with_capacity(n);
    let mut chord_lens = Vec::with_capacity(n);
    for k in 0..n {
        let mut q = vec![0.0_f64; dim];
        for d in 0..dim {
            q[d] = points[(k + 1) * dim + d] - points[k * dim + d];
        }
        let len = norm(&q);
        if len == 0.0 {
            return Err(NurbsError::DuplicatePoints { index: k + 1 });
        }
        chords.push(q);
        chord_lens.push(len);
    }

    if n == 1 {
        let t = normalize_vec(&chords[0], &chords[0]);
        let mut out = Vec::with_capacity(2 * dim);
        out.extend_from_slice(&t);
        out.extend_from_slice(&t);
        return Ok(out);
    }

    let mut tangents = vec![0.0_f64; num_pts * dim];
    match method {
        TangentMethod::Bessel => {
            let mut raw = vec![vec![0.0_f64; dim]; num_pts];
            for k in 1..n {
                let d_prev = chord_lens[k - 1];
                let d_next = chord_lens[k];
                let denom = d_prev + d_next;
                let w_prev = d_next / denom;
                let w_next = d_prev / denom;
                for d in 0..dim {
                    raw[k][d] =
                        w_prev * (chords[k - 1][d] / d_prev) + w_next * (chords[k][d] / d_next);
                }
            }
            for d in 0..dim {
                raw[0][d] = 2.0 * (chords[0][d] / chord_lens[0]) - raw[1][d];
                raw[n][d] = 2.0 * (chords[n - 1][d] / chord_lens[n - 1]) - raw[n - 1][d];
            }
            for k in 0..num_pts {
                let fallback = if k < n { &chords[k] } else { &chords[n - 1] };
                let unit = normalize_vec(&raw[k], fallback);
                tangents[k * dim..(k + 1) * dim].copy_from_slice(&unit);
            }
        }
        TangentMethod::Akima5Point => {
            if n == 2 {
                return estimate_tangents(points, dim, TangentMethod::Bessel);
            }
            let mut ext = Vec::with_capacity(n + 4);
            let mut q0 = vec![0.0_f64; dim];
            let mut qm1 = vec![0.0_f64; dim];
            let mut qn1 = vec![0.0_f64; dim];
            let mut qn2 = vec![0.0_f64; dim];
            for d in 0..dim {
                q0[d] = 2.0 * chords[0][d] - chords[1][d];
                qm1[d] = 2.0 * q0[d] - chords[0][d];
                qn1[d] = 2.0 * chords[n - 1][d] - chords[n - 2][d];
                qn2[d] = 2.0 * qn1[d] - chords[n - 1][d];
            }
            ext.push(qm1);
            ext.push(q0);
            ext.extend(chords.iter().cloned());
            ext.push(qn1);
            ext.push(qn2);

            for k in 0..num_pts {
                let idx = k + 2;
                let c_left = cross_mag(&ext[idx - 2], &ext[idx - 1]);
                let c_right = cross_mag(&ext[idx], &ext[idx + 1]);
                let s_left = norm(&ext[idx - 2]) * norm(&ext[idx - 1]);
                let s_right = norm(&ext[idx]) * norm(&ext[idx + 1]);
                let scale = s_left + s_right;
                let denom = c_left + c_right;
                let alpha = if scale > 0.0 && denom > 1e-12 * scale {
                    c_left / denom
                } else {
                    0.5
                };
                let v: Vec<f64> = (0..dim)
                    .map(|d| (1.0 - alpha) * ext[idx - 1][d] + alpha * ext[idx][d])
                    .collect();
                let fallback = if k < n { &chords[k] } else { &chords[n - 1] };
                let unit = normalize_vec(&v, fallback);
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
        cum[k] = cum[k - 1] + dist_sq(a, b).sqrt();
    }
    cum
}

pub(super) fn point_to_segment_dist(pt: &[f64], a: &[f64], b: &[f64]) -> f64 {
    let dim = pt.len();
    let ab: Vec<f64> = (0..dim).map(|d| b[d] - a[d]).collect();
    let ab_sq = norm_sq(&ab);
    let t = if ab_sq > 0.0 {
        let ap: Vec<f64> = (0..dim).map(|d| pt[d] - a[d]).collect();
        (dot(&ap, &ab) / ab_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut d_sq = 0.0_f64;
    for d in 0..dim {
        let diff = pt[d] - (a[d] + t * ab[d]);
        d_sq += diff * diff;
    }
    d_sq.sqrt()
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
        let lp = norm(&vp);
        let ln = norm(&vn);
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
        let cos_a = (dot(&vp, &vn) / (lp * ln)).clamp(-1.0, 1.0);
        if cos_a < cos_thresh {
            if *splits.last().unwrap() < k {
                splits.push(k);
            }
            prev_turn_2d = 0.0;
            prev_binormal_3d = None;
            continue;
        }
        if dim == 2 {
            let turn = (vp[0] * vn[1] - vp[1] * vn[0]) / (lp * ln);
            if turn.abs() > 1e-4 {
                if prev_turn_2d != 0.0 && turn * prev_turn_2d < 0.0 && *splits.last().unwrap() < k {
                    splits.push(k);
                }
                prev_turn_2d = turn;
            }
        } else if dim == 3 {
            let bx = (vp[1] * vn[2] - vp[2] * vn[1]) / (lp * ln);
            let by = (vp[2] * vn[0] - vp[0] * vn[2]) / (lp * ln);
            let bz = (vp[0] * vn[1] - vp[1] * vn[0]) / (lp * ln);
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
        let end_dist = dist_sq(&pts[(num_pts - 1) * dim..num_pts * dim], &pts[..dim]).sqrt();
        if end_dist <= 1e-12 {
            let mut best_dist = -1.0_f64;
            let mut farthest = num_pts / 2;
            for k in 1..(num_pts - 1) {
                let d_sq = dist_sq(&pts[k * dim..(k + 1) * dim], &pts[..dim]);
                if d_sq > best_dist {
                    best_dist = d_sq;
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
                    let vp = (pts[k * dim + d] - pts[p_idx * dim + d]) / dp.max(1e-15);
                    let vn = (pts[n_idx * dim + d] - pts[k * dim + d]) / dn.max(1e-15);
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
        let len = norm(&t_vec);
        if len > 0.0 {
            for d in 0..dim {
                tans[k * dim + d] = t_vec[d] / len;
            }
        } else {
            tans[k * dim] = 1.0;
        }
    }
    Ok(tans)
}
