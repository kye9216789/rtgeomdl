use super::tangents::{
    detect_corners_and_inflections, estimate_tangents_for_approx, point_to_segment_dist,
};
use super::{
    assemble_rat_quad_segs, estimate_tangents, intersect_tangent_rays, RatQuadSeg, TangentMethod,
};
use crate::conics::{make_one_conic_arc, ConicBezierArc};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::fitting::{normalize_data, scaled_max_rms, FitResult};
use crate::param::{deduplicate_consecutive_points, dist, dot, norm, norm_sq, safe_unit_vec};
use crate::query::project_points_batch;
use crate::roots::solve_2x2_closed_form;

fn validate_approx_args(max_error: f64, corner_angle_deg: f64) -> Result<(), NurbsError> {
    if !max_error.is_finite() || max_error < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "max_error must be finite and non-negative",
        });
    }
    if !corner_angle_deg.is_finite() || corner_angle_deg <= 0.0 || corner_angle_deg > 180.0 {
        return Err(NurbsError::InvalidRange {
            reason: "corner_angle_deg must be in (0, 180]",
        });
    }
    Ok(())
}

fn chord_params_slice(pts: &[f64], dim: usize, ks: usize, ke: usize) -> Vec<f64> {
    let count = ke - ks + 1;
    let mut u = vec![0.0_f64; count];
    let mut total = 0.0_f64;
    for idx in 1..count {
        let prev = &pts[(ks + idx - 1) * dim..(ks + idx) * dim];
        let cur = &pts[(ks + idx) * dim..(ks + idx + 1) * dim];
        total += dist(cur, prev);
        u[idx] = total;
    }
    if total > 0.0 {
        for slot in &mut u {
            *slot /= total;
        }
        u[count - 1] = 1.0;
    } else {
        for (idx, slot) in u.iter_mut().enumerate() {
            *slot = idx as f64 / (count - 1).max(1) as f64;
        }
    }
    u
}

#[derive(Clone)]
struct CubicBezierPiece {
    p0: Vec<f64>,
    p1: Vec<f64>,
    p2: Vec<f64>,
    p3: Vec<f64>,
    alpha: f64,
    beta: f64,
    corner_after: bool,
}

fn eval_cubic_bezier(piece: &CubicBezierPiece, t: f64, out: &mut [f64]) {
    let mt = 1.0 - t;
    let b0 = mt * mt * mt;
    let b1 = 3.0 * mt * mt * t;
    let b2 = 3.0 * mt * t * t;
    let b3 = t * t * t;
    for (d, slot) in out.iter_mut().enumerate() {
        *slot = b0 * piece.p0[d] + b1 * piece.p1[d] + b2 * piece.p2[d] + b3 * piece.p3[d];
    }
}

fn eval_cubic_bezier_ders(
    piece: &CubicBezierPiece,
    t: f64,
    c0: &mut [f64],
    c1: &mut [f64],
    c2: &mut [f64],
) {
    let mt = 1.0 - t;
    let b0 = mt * mt * mt;
    let b1 = 3.0 * mt * mt * t;
    let b2 = 3.0 * mt * t * t;
    let b3 = t * t * t;

    let d0 = -3.0 * mt * mt;
    let d1 = 3.0 * mt * (1.0 - 3.0 * t);
    let d2 = 3.0 * t * (2.0 - 3.0 * t);
    let d3 = 3.0 * t * t;

    let dd0 = 6.0 * mt;
    let dd1 = 6.0 * (3.0 * t - 2.0);
    let dd2 = 6.0 * (1.0 - 3.0 * t);
    let dd3 = 6.0 * t;

    for d in 0..c0.len() {
        let p0 = piece.p0[d];
        let p1 = piece.p1[d];
        let p2 = piece.p2[d];
        let p3 = piece.p3[d];
        c0[d] = b0 * p0 + b1 * p1 + b2 * p2 + b3 * p3;
        c1[d] = d0 * p0 + d1 * p1 + d2 * p2 + d3 * p3;
        c2[d] = dd0 * p0 + dd1 * p1 + dd2 * p2 + dd3 * p3;
    }
}

fn fit_single_cubic_piece(
    pts: &[f64],
    dim: usize,
    t_start: &[f64],
    t_end: &[f64],
    ks: usize,
    ke: usize,
) -> (CubicBezierPiece, f64, usize) {
    let p0 = pts[ks * dim..(ks + 1) * dim].to_vec();
    let p3 = pts[ke * dim..(ke + 1) * dim].to_vec();
    let count = ke - ks + 1;
    let chord: Vec<f64> = (0..dim).map(|d| p3[d] - p0[d]).collect();
    let chord_len = norm(&chord);

    if count <= 2 {
        let third = chord_len / 3.0;
        let p1: Vec<f64> = (0..dim).map(|d| p0[d] + third * t_start[d]).collect();
        let p2: Vec<f64> = (0..dim).map(|d| p3[d] - third * t_end[d]).collect();
        return (
            CubicBezierPiece {
                p0,
                p1,
                p2,
                p3,
                alpha: third,
                beta: third,
                corner_after: false,
            },
            0.0,
            ks,
        );
    }

    let mut params = chord_params_slice(pts, dim, ks, ke);

    let solve_ab = |us: &[f64]| -> (f64, f64) {
        let mut c00 = 0.0_f64;
        let mut c01 = 0.0_f64;
        let mut c11 = 0.0_f64;
        let mut x0 = 0.0_f64;
        let mut x1 = 0.0_f64;
        let mut rhs = vec![0.0_f64; dim];

        for (i, &t) in us.iter().enumerate().take(count - 1).skip(1) {
            let mt = 1.0 - t;
            let b0 = mt * mt * mt;
            let b1 = 3.0 * mt * mt * t;
            let b2 = 3.0 * mt * t * t;
            let b3 = t * t * t;
            let a_scale = b1;
            let b_scale = -b2;
            for d in 0..dim {
                rhs[d] = pts[(ks + i) * dim + d] - ((b0 + b1) * p0[d] + (b2 + b3) * p3[d]);
            }
            c00 += a_scale * a_scale * norm_sq(t_start);
            c01 += a_scale * b_scale * dot(t_start, t_end);
            c11 += b_scale * b_scale * norm_sq(t_end);
            x0 += a_scale * dot(t_start, &rhs);
            x1 += b_scale * dot(t_end, &rhs);
        }

        solve_2x2_closed_form(c00, c01, c01, c11, x0, x1, 1e-12)
            .unwrap_or((chord_len / 3.0, chord_len / 3.0))
    };

    let build_piece = |alpha: f64, beta: f64| -> CubicBezierPiece {
        let p1: Vec<f64> = (0..dim).map(|d| p0[d] + alpha * t_start[d]).collect();
        let p2: Vec<f64> = (0..dim).map(|d| p3[d] - beta * t_end[d]).collect();
        CubicBezierPiece {
            p0: p0.clone(),
            p1,
            p2,
            p3: p3.clone(),
            alpha,
            beta,
            corner_after: false,
        }
    };

    let (mut alpha, mut beta) = solve_ab(&params);
    let mut piece = build_piece(alpha, beta);
    let mut c0 = vec![0.0_f64; dim];
    let mut c1 = vec![0.0_f64; dim];
    let mut c2 = vec![0.0_f64; dim];

    if alpha > 0.0 && beta > 0.0 {
        for _ in 0..2 {
            for (i, u_slot) in params.iter_mut().enumerate().take(count - 1).skip(1) {
                eval_cubic_bezier_ders(&piece, *u_slot, &mut c0, &mut c1, &mut c2);
                let q = &pts[(ks + i) * dim..(ks + i + 1) * dim];
                let mut f = 0.0_f64;
                let mut df = 0.0_f64;
                for d in 0..dim {
                    let diff = c0[d] - q[d];
                    f += c1[d] * diff;
                    df += c2[d] * diff + c1[d] * c1[d];
                }
                if df.abs() > 1e-14 {
                    *u_slot = (*u_slot - f / df).clamp(0.0, 1.0);
                }
            }
            let (na, nb) = solve_ab(&params);
            if na > 0.0 && nb > 0.0 {
                alpha = na;
                beta = nb;
                piece = build_piece(alpha, beta);
            }
        }
    }

    let mut max_err = 0.0_f64;
    let mut worst_idx = ks + count / 2;
    let mut eval_buf = vec![0.0_f64; dim];
    for (i, &t) in params.iter().enumerate().take(count - 1).skip(1) {
        eval_cubic_bezier(&piece, t, &mut eval_buf);
        let q = &pts[(ks + i) * dim..(ks + i + 1) * dim];
        let d = dist(&eval_buf, q);
        if d > max_err {
            max_err = d;
            worst_idx = ks + i;
        }
    }

    (piece, max_err, worst_idx)
}

#[allow(clippy::too_many_arguments)]
fn fit_run_recursive(
    pts: &[f64],
    tangents: &[f64],
    dim: usize,
    ks: usize,
    ke: usize,
    max_error: f64,
    out: &mut Vec<CubicBezierPiece>,
) {
    let t_s = &tangents[ks * dim..(ks + 1) * dim];
    let t_e = &tangents[ke * dim..(ke + 1) * dim];
    let (piece, err, worst_idx) = fit_single_cubic_piece(pts, dim, t_s, t_e, ks, ke);

    let positive_handles = piece.alpha > 1e-12 && piece.beta > 1e-12;
    if ke - ks <= 1 || (positive_handles && err <= max_error) {
        if ke - ks <= 1 && !positive_handles {
            let chord: Vec<f64> = (0..dim).map(|d| piece.p3[d] - piece.p0[d]).collect();
            let third = norm(&chord) / 3.0;
            let p1: Vec<f64> = (0..dim).map(|d| piece.p0[d] + chord[d] / 3.0).collect();
            let p2: Vec<f64> = (0..dim).map(|d| piece.p3[d] - chord[d] / 3.0).collect();
            out.push(CubicBezierPiece {
                p0: piece.p0,
                p1,
                p2,
                p3: piece.p3,
                alpha: third,
                beta: third,
                corner_after: false,
            });
        } else {
            out.push(piece);
        }
        return;
    }

    let split = worst_idx.clamp(ks + 1, ke - 1);
    fit_run_recursive(pts, tangents, dim, ks, split, max_error, out);
    fit_run_recursive(pts, tangents, dim, split, ke, max_error, out);
}

pub fn approx_local_cubic(
    points: &[f64],
    dim: usize,
    max_error: f64,
    method: TangentMethod,
    corner_angle_deg: f64,
) -> Result<FitResult, NurbsError> {
    validate_approx_args(max_error, corner_angle_deg)?;
    let raw_norm = normalize_data(points, dim)?;
    let clean_norm = deduplicate_consecutive_points(&raw_norm.points, dim, 1e-14)?;
    let num_pts = clean_norm.len() / dim;
    if num_pts < 2 {
        return Err(NurbsError::DegenerateData {
            reason: "at least 2 distinct points are required",
        });
    }
    let norm_max_error = {
        let ratio = max_error / raw_norm.scale;
        if ratio.is_finite() {
            ratio
        } else {
            f64::MAX
        }
    };

    let cos_thresh = corner_angle_deg.to_radians().cos();
    let mut split_indices = vec![0usize];
    let mut u_prev = vec![0.0_f64; dim];
    let mut u_next = vec![0.0_f64; dim];
    for k in 1..(num_pts - 1) {
        let v_prev: Vec<f64> = (0..dim)
            .map(|d| clean_norm[k * dim + d] - clean_norm[(k - 1) * dim + d])
            .collect();
        let v_next: Vec<f64> = (0..dim)
            .map(|d| clean_norm[(k + 1) * dim + d] - clean_norm[k * dim + d])
            .collect();
        if safe_unit_vec(&v_prev, &mut u_prev).is_some()
            && safe_unit_vec(&v_next, &mut u_next).is_some()
        {
            let cos_ang = dot(&u_prev, &u_next).clamp(-1.0, 1.0);
            if cos_ang < cos_thresh {
                split_indices.push(k);
            }
        }
    }
    split_indices.push(num_pts - 1);

    let mut pieces: Vec<CubicBezierPiece> = Vec::new();
    let num_runs = split_indices.len() - 1;
    for run_idx in 0..num_runs {
        let r_start = split_indices[run_idx];
        let r_end = split_indices[run_idx + 1];
        let sub_pts = &clean_norm[r_start * dim..(r_end + 1) * dim];
        let sub_tans = estimate_tangents(sub_pts, dim, method)?;
        let before_len = pieces.len();
        fit_run_recursive(
            sub_pts,
            &sub_tans,
            dim,
            0,
            r_end - r_start,
            norm_max_error,
            &mut pieces,
        );
        if run_idx + 1 < num_runs && pieces.len() > before_len {
            if let Some(last) = pieces.last_mut() {
                last.corner_after = true;
            }
        }
    }

    let mut span_du = vec![1.0_f64; pieces.len()];
    let mut double_join = vec![false; pieces.len().saturating_sub(1)];
    for j in 0..pieces.len().saturating_sub(1) {
        if pieces[j].corner_after {
            span_du[j + 1] = 1.0;
            double_join[j] = false;
        } else {
            let ratio = pieces[j + 1].alpha / pieces[j].beta.max(1e-15);
            let next_du = span_du[j] * ratio;
            if ratio.is_finite()
                && (0.05..=20.0).contains(&ratio)
                && (1e-4..=1e4).contains(&next_du)
            {
                span_du[j + 1] = next_du;
                double_join[j] = true;
            } else {
                span_du[j + 1] = 1.0;
                double_join[j] = false;
            }
        }
    }

    let total_du: f64 = span_du.iter().sum();
    let mut ctrlpts = Vec::new();
    let mut knots = vec![0.0, 0.0, 0.0, 0.0];
    ctrlpts.extend_from_slice(&pieces[0].p0);

    let mut acc_u = 0.0_f64;
    let num_pieces = pieces.len();
    for (idx, piece) in pieces.iter().enumerate() {
        ctrlpts.extend_from_slice(&piece.p1);
        ctrlpts.extend_from_slice(&piece.p2);
        acc_u += span_du[idx] / total_du;
        let u_val = if idx + 1 == num_pieces { 1.0 } else { acc_u };
        if idx + 1 == num_pieces {
            ctrlpts.extend_from_slice(&piece.p3);
            knots.extend_from_slice(&[1.0, 1.0, 1.0, 1.0]);
        } else if double_join[idx] {
            knots.push(u_val);
            knots.push(u_val);
        } else {
            ctrlpts.extend_from_slice(&piece.p3);
            knots.push(u_val);
            knots.push(u_val);
            knots.push(u_val);
        }
    }

    let curve_norm = NurbsCurve::new(3, dim, ctrlpts.clone(), knots.clone(), None)?;
    raw_norm.unscale_ctrlpts(&mut ctrlpts);
    let curve = NurbsCurve::new(3, dim, ctrlpts, knots, None)?;
    let proj = project_points_batch(&curve_norm, &clean_norm, None, None)?;
    let (norm_max_proj, norm_rms_proj) = scaled_max_rms(&proj.distances);
    let max_proj = norm_max_proj * raw_norm.scale;
    let rms_proj = norm_rms_proj * raw_norm.scale;
    let slack = if max_error == 0.0 {
        1e-12 * raw_norm.scale
    } else {
        1e-12 * max_error
    };

    Ok(FitResult {
        curve,
        max_error: max_proj,
        rms_error: rms_proj,
        iterations: num_pieces,
        converged: max_proj <= max_error + slack,
    })
}

fn optimal_rat_quad_weight(
    pts: &[f64],
    dim: usize,
    ks: usize,
    ke: usize,
    r: &[f64],
    u_params: &[f64],
) -> Option<f64> {
    let q0 = &pts[ks * dim..(ks + 1) * dim];
    let q1 = &pts[ke * dim..(ke + 1) * dim];
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for k in (ks + 1)..ke {
        let u = u_params[k - ks];
        let b0 = (1.0 - u) * (1.0 - u);
        let b1 = 2.0 * u * (1.0 - u);
        let b2 = u * u;
        let pk = &pts[k * dim..(k + 1) * dim];
        for d in 0..dim {
            let a = b1 * (r[d] - pk[d]);
            let b = b0 * (pk[d] - q0[d]) + b2 * (pk[d] - q1[d]);
            num += a * b;
            den += a * a;
        }
    }
    if den <= 1e-24 {
        return None;
    }
    let w = num / den;
    if w.is_finite() && w > 0.05 && w < 5.0 {
        Some(w)
    } else {
        None
    }
}

fn eval_rat_quad_candidate(
    pts: &[f64],
    dim: usize,
    ks: usize,
    ke: usize,
    r: &[f64],
    w1: f64,
) -> Result<(f64, usize), NurbsError> {
    let q0 = &pts[ks * dim..(ks + 1) * dim];
    let q1 = &pts[ke * dim..(ke + 1) * dim];
    let arc_crv = ConicBezierArc {
        p0: q0.to_vec(),
        p1: r.to_vec(),
        p2: q1.to_vec(),
        w1,
        dim,
    }
    .to_nurbs_curve()?;
    let sub_slice = &pts[ks * dim..(ke + 1) * dim];
    let proj = project_points_batch(&arc_crv, sub_slice, None, None)?;
    let mut worst_err = 0.0_f64;
    let mut worst_local = (ke - ks) / 2;
    for (local_idx, &d) in proj.distances.iter().enumerate() {
        if d > worst_err {
            worst_err = d;
            worst_local = local_idx;
        }
    }
    Ok((worst_err, worst_local))
}

fn fit_rat_quad_recursive(
    pts: &[f64],
    tangents: &[f64],
    dim: usize,
    ks: usize,
    ke: usize,
    max_error: f64,
    out: &mut Vec<RatQuadSeg>,
) -> Result<(), NurbsError> {
    let q0 = &pts[ks * dim..(ks + 1) * dim];
    let q1 = &pts[ke * dim..(ke + 1) * dim];
    let t0 = &tangents[ks * dim..(ks + 1) * dim];
    let t1 = &tangents[ke * dim..(ke + 1) * dim];
    let chord: Vec<f64> = (0..dim).map(|d| q1[d] - q0[d]).collect();
    let chord_len = norm(&chord);

    if chord_len <= 1e-14 {
        if ke - ks <= 1 {
            return Ok(());
        }
        let mut best_dist = -1.0_f64;
        let mut split = (ks + ke) / 2;
        for k in (ks + 1)..ke {
            let d = dist(&pts[k * dim..(k + 1) * dim], q0);
            if d > best_dist {
                best_dist = d;
                split = k;
            }
        }
        fit_rat_quad_recursive(pts, tangents, dim, ks, split, max_error, out)?;
        fit_rat_quad_recursive(pts, tangents, dim, split, ke, max_error, out)?;
        return Ok(());
    }

    let mut max_line_err = 0.0_f64;
    let mut worst_line_local = (ke - ks) / 2;
    for k in (ks + 1)..ke {
        let d = point_to_segment_dist(&pts[k * dim..(k + 1) * dim], q0, q1);
        if d > max_line_err {
            max_line_err = d;
            worst_line_local = k - ks;
        }
    }
    if max_line_err <= max_error {
        let mid: Vec<f64> = (0..dim).map(|d| 0.5 * (q0[d] + q1[d])).collect();
        out.push(RatQuadSeg {
            r: mid,
            w1: 1.0,
            end: q1.to_vec(),
            du: chord_len,
            c1_join: false,
        });
        return Ok(());
    }

    let u_params = chord_params_slice(pts, dim, ks, ke);
    let mut best_err = f64::INFINITY;
    let mut best_split_local = worst_line_local;
    let gap_tol = (2.0 * max_error).max(1e-6 * chord_len);

    if let Some(hit) = intersect_tangent_rays(
        q0,
        q1,
        t0,
        t1,
        &chord,
        (1e-12 * chord_len, 20.0 * chord_len, gap_tol),
    ) {
        let mut w_opt: Option<f64> = None;
        if hit.gap <= 1e-6 * chord_len {
            let mut w_sum = 0.0_f64;
            let mut w_cnt = 0usize;
            let mut valid_all = true;
            for k in (ks + 1)..ke {
                let pk = &pts[k * dim..(k + 1) * dim];
                match make_one_conic_arc(q0, t0, q1, t1, pk) {
                    Ok(arc) if arc.w1 > 0.05 && arc.w1 < 5.0 && arc.w1.is_finite() => {
                        w_sum += arc.w1;
                        w_cnt += 1;
                    }
                    _ => {
                        valid_all = false;
                    }
                }
            }
            if valid_all && w_cnt > 0 {
                w_opt = Some(w_sum / w_cnt as f64);
            }
        }
        if w_opt.is_none() {
            w_opt = optimal_rat_quad_weight(pts, dim, ks, ke, &hit.midpoint, &u_params);
        }
        if let Some(w1) = w_opt {
            let (worst_err, worst_local) =
                eval_rat_quad_candidate(pts, dim, ks, ke, &hit.midpoint, w1)?;
            if worst_err <= max_error {
                out.push(RatQuadSeg {
                    r: hit.midpoint,
                    w1,
                    end: q1.to_vec(),
                    du: chord_len,
                    c1_join: false,
                });
                return Ok(());
            }
            if worst_err < best_err {
                best_err = worst_err;
                best_split_local = worst_local;
            }
        }
    }

    if ke - ks >= 2 {
        let mut r_lsq = vec![0.0_f64; dim];
        let mut b1_sq_sum = 0.0_f64;
        for k in (ks + 1)..ke {
            let u = u_params[k - ks];
            let b0 = (1.0 - u) * (1.0 - u);
            let b1 = 2.0 * u * (1.0 - u);
            let b2 = u * u;
            let pk = &pts[k * dim..(k + 1) * dim];
            b1_sq_sum += b1 * b1;
            for d in 0..dim {
                r_lsq[d] += b1 * (pk[d] - b0 * q0[d] - b2 * q1[d]);
            }
        }
        if b1_sq_sum > 1e-24 {
            for v in &mut r_lsq {
                *v /= b1_sq_sum;
            }
            let w1_lsq = optimal_rat_quad_weight(pts, dim, ks, ke, &r_lsq, &u_params)
                .unwrap_or(1.0)
                .clamp(0.1, 3.0);
            let (worst_err, worst_local) =
                eval_rat_quad_candidate(pts, dim, ks, ke, &r_lsq, w1_lsq)?;
            if worst_err <= max_error {
                out.push(RatQuadSeg {
                    r: r_lsq,
                    w1: w1_lsq,
                    end: q1.to_vec(),
                    du: chord_len,
                    c1_join: false,
                });
                return Ok(());
            }
            if worst_err < best_err {
                best_split_local = worst_local;
            }
        }
    }

    if ke - ks <= 1 {
        let mid: Vec<f64> = (0..dim).map(|d| 0.5 * (q0[d] + q1[d])).collect();
        out.push(RatQuadSeg {
            r: mid,
            w1: 1.0,
            end: q1.to_vec(),
            du: chord_len,
            c1_join: false,
        });
        return Ok(());
    }
    let split = (ks + best_split_local).clamp(ks + 1, ke - 1);
    fit_rat_quad_recursive(pts, tangents, dim, ks, split, max_error, out)?;
    fit_rat_quad_recursive(pts, tangents, dim, split, ke, max_error, out)?;
    Ok(())
}

pub fn approx_local_rat_quadratic(
    points: &[f64],
    dim: usize,
    max_error: f64,
    method: TangentMethod,
    corner_angle_deg: f64,
) -> Result<FitResult, NurbsError> {
    validate_approx_args(max_error, corner_angle_deg)?;
    let raw_norm = normalize_data(points, dim)?;
    let clean_norm = deduplicate_consecutive_points(&raw_norm.points, dim, 1e-14)?;
    let num_pts = clean_norm.len() / dim;
    if num_pts < 2 {
        return Err(NurbsError::DegenerateData {
            reason: "at least 2 distinct points are required",
        });
    }
    let norm_tol = max_error / raw_norm.scale;

    let split_indices =
        detect_corners_and_inflections(&clean_norm, dim, corner_angle_deg, norm_tol);
    let mut segs: Vec<RatQuadSeg> = Vec::new();
    for run_idx in 0..(split_indices.len() - 1) {
        let r_start = split_indices[run_idx];
        let r_end = split_indices[run_idx + 1];
        let sub_pts = &clean_norm[r_start * dim..(r_end + 1) * dim];
        let sub_tans = estimate_tangents_for_approx(sub_pts, dim, method, norm_tol)?;
        fit_rat_quad_recursive(
            sub_pts,
            &sub_tans,
            dim,
            0,
            r_end - r_start,
            norm_tol,
            &mut segs,
        )?;
    }

    let curve_norm = assemble_rat_quad_segs(&clean_norm[0..dim], dim, &segs)?;
    let mut ctrlpts = curve_norm.ctrlpts().to_vec();
    raw_norm.unscale_ctrlpts(&mut ctrlpts);
    let curve = NurbsCurve::new(
        2,
        dim,
        ctrlpts,
        curve_norm.knots().to_vec(),
        curve_norm.weights().map(|w| w.to_vec()),
    )?;

    let proj = project_points_batch(&curve_norm, &clean_norm, None, None)?;
    let (norm_max_proj, norm_rms_proj) = scaled_max_rms(&proj.distances);
    let max_proj = norm_max_proj * raw_norm.scale;
    let rms_proj = norm_rms_proj * raw_norm.scale;
    let slack = if max_error == 0.0 {
        1e-12 * raw_norm.scale
    } else {
        1e-12 * max_error
    };

    Ok(FitResult {
        curve,
        max_error: max_proj,
        rms_error: rms_proj,
        iterations: segs.len(),
        converged: max_proj <= max_error + slack,
    })
}
