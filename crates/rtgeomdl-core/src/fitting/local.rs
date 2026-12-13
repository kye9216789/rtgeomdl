use crate::conics::{make_one_conic_arc, ConicBezierArc};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::fitting::{normalize_data, FitResult};
use crate::param::deduplicate_consecutive_points;
use crate::query::project_points_batch;
use crate::roots::solve_2x2_closed_form;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TangentMethod {
    Bessel,
    Akima5Point,
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn norm_sq(a: &[f64]) -> f64 {
    a.iter().map(|&x| x * x).sum()
}

#[inline]
fn norm(a: &[f64]) -> f64 {
    norm_sq(a).sqrt()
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

pub fn interp_local_parabolic(
    points: &[f64],
    dim: usize,
    method: TangentMethod,
) -> Result<NurbsCurve, NurbsError> {
    let tangents = estimate_tangents(points, dim, method)?;
    let num_pts = points.len() / dim;
    let n = num_pts - 1;

    struct QuadSeg {
        r: Vec<f64>,
        end: Vec<f64>,
        du: f64,
        c1_join: bool,
    }

    let mut segs: Vec<QuadSeg> = Vec::with_capacity(n * 2);
    let mut total_u = 0.0_f64;

    for k in 0..n {
        let q0 = &points[k * dim..(k + 1) * dim];
        let q1 = &points[(k + 1) * dim..(k + 2) * dim];
        let t0 = &tangents[k * dim..(k + 1) * dim];
        let t1 = &tangents[(k + 1) * dim..(k + 2) * dim];

        let mut chord = vec![0.0_f64; dim];
        for d in 0..dim {
            chord[d] = q1[d] - q0[d];
        }
        let chord_len = norm(&chord);
        let chord_dir: Vec<f64> = chord.iter().map(|&v| v / chord_len).collect();

        let col0 = dot(t0, &chord_dir) > 1.0 - 1e-12;
        let col1 = dot(t1, &chord_dir) > 1.0 - 1e-12;

        if col0 && col1 {
            let mid: Vec<f64> = q0
                .iter()
                .zip(q1.iter())
                .map(|(&a, &b)| 0.5 * (a + b))
                .collect();
            segs.push(QuadSeg {
                r: mid,
                end: q1.to_vec(),
                du: chord_len,
                c1_join: false,
            });
            total_u += chord_len;
            continue;
        }

        let t01 = dot(t0, t1);
        let rhs0 = dot(t0, &chord);
        let rhs1 = dot(t1, &chord);
        let ray_sol = solve_2x2_closed_form(1.0, t01, t01, 1.0, rhs0, rhs1, 1e-10);

        let mut used_single = false;
        if let Some((g0, g1)) = ray_sol {
            if g0 > 1e-9 * chord_len
                && g1 > 1e-9 * chord_len
                && g0 < 5.0 * chord_len
                && g1 < 5.0 * chord_len
            {
                let mut p_a = vec![0.0_f64; dim];
                let mut p_b = vec![0.0_f64; dim];
                let mut gap_sq = 0.0_f64;
                for d in 0..dim {
                    p_a[d] = q0[d] + g0 * t0[d];
                    p_b[d] = q1[d] - g1 * t1[d];
                    let diff = p_a[d] - p_b[d];
                    gap_sq += diff * diff;
                }
                if gap_sq.sqrt() <= 1e-8 * chord_len {
                    let r_mid: Vec<f64> = p_a
                        .iter()
                        .zip(p_b.iter())
                        .map(|(&a, &b)| 0.5 * (a + b))
                        .collect();
                    segs.push(QuadSeg {
                        r: r_mid,
                        end: q1.to_vec(),
                        du: chord_len,
                        c1_join: false,
                    });
                    total_u += chord_len;
                    used_single = true;
                }
            }
        }

        if !used_single {
            let h = 0.25 * chord_len;
            let mut r_a = vec![0.0_f64; dim];
            let mut r_b = vec![0.0_f64; dim];
            let mut mid = vec![0.0_f64; dim];
            for d in 0..dim {
                r_a[d] = q0[d] + h * t0[d];
                r_b[d] = q1[d] - h * t1[d];
                mid[d] = 0.5 * (r_a[d] + r_b[d]);
            }
            let half_u = 0.5 * chord_len;
            segs.push(QuadSeg {
                r: r_a,
                end: mid,
                du: half_u,
                c1_join: true,
            });
            segs.push(QuadSeg {
                r: r_b,
                end: q1.to_vec(),
                du: half_u,
                c1_join: false,
            });
            total_u += chord_len;
        }
    }

    let mut ctrlpts = Vec::new();
    let mut knots = vec![0.0, 0.0, 0.0];
    ctrlpts.extend_from_slice(&points[0..dim]);

    let mut acc_u = 0.0_f64;
    let num_segs = segs.len();
    for (idx, seg) in segs.iter().enumerate() {
        ctrlpts.extend_from_slice(&seg.r);
        acc_u += seg.du / total_u;
        let u_val = if idx + 1 == num_segs { 1.0 } else { acc_u };
        if idx + 1 == num_segs {
            ctrlpts.extend_from_slice(&seg.end);
            knots.extend_from_slice(&[1.0, 1.0, 1.0]);
        } else if seg.c1_join {
            knots.push(u_val);
        } else {
            ctrlpts.extend_from_slice(&seg.end);
            knots.push(u_val);
            knots.push(u_val);
        }
    }

    NurbsCurve::new(2, dim, ctrlpts, knots, None)
}

fn solve_cubic_speed_alpha(chord: &[f64], t0: &[f64], t1: &[f64]) -> f64 {
    let d = norm(chord);
    let mut t_sum = vec![0.0_f64; chord.len()];
    for i in 0..chord.len() {
        t_sum[i] = t0[i] + t1[i];
    }
    let a = 16.0 - norm_sq(&t_sum);
    let b = 12.0 * dot(chord, &t_sum);
    let c = -36.0 * d * d;
    let disc = b * b - 4.0 * a * c;
    if a > 1e-12 && disc >= 0.0 {
        let alpha = (-b + disc.sqrt()) / (2.0 * a);
        if alpha.is_finite() && alpha > 1e-12 * d {
            return alpha;
        }
    }
    d
}

pub fn interp_local_cubic(
    points: &[f64],
    dim: usize,
    method: TangentMethod,
) -> Result<NurbsCurve, NurbsError> {
    let tangents = estimate_tangents(points, dim, method)?;
    let num_pts = points.len() / dim;
    let n = num_pts - 1;

    let mut alphas = Vec::with_capacity(n);
    let mut total_alpha = 0.0_f64;
    let mut ctrlpts = Vec::with_capacity((2 * n + 2) * dim);
    ctrlpts.extend_from_slice(&points[0..dim]);

    for k in 0..n {
        let q0 = &points[k * dim..(k + 1) * dim];
        let q1 = &points[(k + 1) * dim..(k + 2) * dim];
        let t0 = &tangents[k * dim..(k + 1) * dim];
        let t1 = &tangents[(k + 1) * dim..(k + 2) * dim];

        let mut chord = vec![0.0_f64; dim];
        for d in 0..dim {
            chord[d] = q1[d] - q0[d];
        }
        let alpha = solve_cubic_speed_alpha(&chord, t0, t1);
        alphas.push(alpha);
        total_alpha += alpha;

        let scale = alpha / 3.0;
        for d in 0..dim {
            ctrlpts.push(q0[d] + scale * t0[d]);
        }
        for d in 0..dim {
            ctrlpts.push(q1[d] - scale * t1[d]);
        }
    }
    ctrlpts.extend_from_slice(&points[n * dim..(n + 1) * dim]);

    let mut knots = Vec::with_capacity(2 * n + 6);
    knots.extend_from_slice(&[0.0, 0.0, 0.0, 0.0]);
    let mut acc = 0.0_f64;
    for &a in &alphas[..n - 1] {
        acc += a / total_alpha;
        knots.push(acc);
        knots.push(acc);
    }
    knots.extend_from_slice(&[1.0, 1.0, 1.0, 1.0]);

    NurbsCurve::new(3, dim, ctrlpts, knots, None)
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
    let mut chord = vec![0.0_f64; dim];
    for d in 0..dim {
        chord[d] = p3[d] - p0[d];
    }
    let chord_len = norm(&chord);

    if count <= 2 {
        let third = chord_len / 3.0;
        let mut p1 = vec![0.0_f64; dim];
        let mut p2 = vec![0.0_f64; dim];
        for d in 0..dim {
            p1[d] = p0[d] + third * t_start[d];
            p2[d] = p3[d] - third * t_end[d];
        }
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

    let mut params = vec![0.0_f64; count];
    let mut total_len = 0.0_f64;
    for i in 1..count {
        let mut seg_sq = 0.0_f64;
        for d in 0..dim {
            let diff = pts[(ks + i) * dim + d] - pts[(ks + i - 1) * dim + d];
            seg_sq += diff * diff;
        }
        total_len += seg_sq.sqrt();
        params[i] = total_len;
    }
    if total_len > 0.0 {
        for val in &mut params {
            *val /= total_len;
        }
    }
    params[count - 1] = 1.0;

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

        if let Some((alpha, beta)) = solve_2x2_closed_form(c00, c01, c01, c11, x0, x1, 1e-12) {
            (alpha, beta)
        } else {
            let fallback = chord_len / 3.0;
            (fallback, fallback)
        }
    };

    let build_piece = |alpha: f64, beta: f64| -> CubicBezierPiece {
        let mut p1 = vec![0.0_f64; dim];
        let mut p2 = vec![0.0_f64; dim];
        for d in 0..dim {
            p1[d] = p0[d] + alpha * t_start[d];
            p2[d] = p3[d] - beta * t_end[d];
        }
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
                    let next_t = (*u_slot - f / df).clamp(0.0, 1.0);
                    *u_slot = next_t;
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
        let mut d_sq = 0.0_f64;
        for d in 0..dim {
            let diff = eval_buf[d] - q[d];
            d_sq += diff * diff;
        }
        let dist = d_sq.sqrt();
        if dist > max_err {
            max_err = dist;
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
            let mut p1 = vec![0.0_f64; dim];
            let mut p2 = vec![0.0_f64; dim];
            for d in 0..dim {
                p1[d] = piece.p0[d] + chord[d] / 3.0;
                p2[d] = piece.p3[d] - chord[d] / 3.0;
            }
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
    let raw_norm = normalize_data(points, dim)?;
    let clean = deduplicate_consecutive_points(points, dim, 1e-14 * raw_norm.scale)?;
    let num_pts = clean.len() / dim;
    if num_pts < 2 {
        return Err(NurbsError::DegenerateData {
            reason: "at least 2 distinct points are required",
        });
    }

    let cos_thresh = corner_angle_deg.to_radians().cos();
    let mut split_indices = vec![0usize];
    for k in 1..(num_pts - 1) {
        let mut v_prev = vec![0.0_f64; dim];
        let mut v_next = vec![0.0_f64; dim];
        for d in 0..dim {
            v_prev[d] = clean[k * dim + d] - clean[(k - 1) * dim + d];
            v_next[d] = clean[(k + 1) * dim + d] - clean[k * dim + d];
        }
        let n1 = norm(&v_prev);
        let n2 = norm(&v_next);
        if n1 > 0.0 && n2 > 0.0 {
            let cos_ang = (dot(&v_prev, &v_next) / (n1 * n2)).clamp(-1.0, 1.0);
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
        let sub_pts = &clean[r_start * dim..(r_end + 1) * dim];
        let sub_tans = estimate_tangents(sub_pts, dim, method)?;
        let before_len = pieces.len();
        fit_run_recursive(
            sub_pts,
            &sub_tans,
            dim,
            0,
            r_end - r_start,
            max_error,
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

    let curve = NurbsCurve::new(3, dim, ctrlpts, knots, None)?;
    let proj = project_points_batch(&curve, &clean, None, None)?;
    let max_proj = proj.distances.iter().copied().fold(0.0_f64, f64::max);
    let rms_proj = (proj.distances.iter().map(|&d| d * d).sum::<f64>() / num_pts as f64).sqrt();

    Ok(FitResult {
        curve,
        max_error: max_proj,
        rms_error: rms_proj,
        iterations: num_pieces,
        converged: max_proj <= max_error + 1e-12,
    })
}

struct RatQuadSeg {
    r: Vec<f64>,
    w1: f64,
    end: Vec<f64>,
    du: f64,
    c1_join: bool,
}

fn assemble_rat_quad_segs(
    start: &[f64],
    dim: usize,
    segs: &[RatQuadSeg],
) -> Result<NurbsCurve, NurbsError> {
    if segs.is_empty() {
        return Err(NurbsError::EmptyControlPoints);
    }
    let total_u: f64 = segs.iter().map(|s| s.du).sum();
    let inv_total = if total_u > 0.0 { 1.0 / total_u } else { 1.0 };

    let mut ctrlpts = Vec::new();
    let mut weights = Vec::new();
    let mut knots = vec![0.0, 0.0, 0.0];

    ctrlpts.extend_from_slice(start);
    weights.push(1.0);

    let mut acc_u = 0.0_f64;
    let last_idx = segs.len() - 1;
    for (idx, seg) in segs.iter().enumerate() {
        ctrlpts.extend_from_slice(&seg.r);
        weights.push(seg.w1);
        acc_u += seg.du * inv_total;
        let u_val = if idx == last_idx { 1.0 } else { acc_u };
        if idx == last_idx {
            ctrlpts.extend_from_slice(&seg.end);
            weights.push(1.0);
            knots.extend_from_slice(&[1.0, 1.0, 1.0]);
        } else if seg.c1_join {
            knots.push(u_val);
        } else {
            ctrlpts.extend_from_slice(&seg.end);
            weights.push(1.0);
            knots.push(u_val);
            knots.push(u_val);
        }
    }

    NurbsCurve::new(2, dim, ctrlpts, knots, Some(weights))
}

fn split_rat_quad_chord(
    q0: &[f64],
    q1: &[f64],
    t0: &[f64],
    t1: &[f64],
    dim: usize,
    chord_len: f64,
    segs: &mut Vec<RatQuadSeg>,
) {
    let g_fallback = 0.25 * chord_len;
    let r0: Vec<f64> = (0..dim).map(|d| q0[d] + g_fallback * t0[d]).collect();
    let r1: Vec<f64> = (0..dim).map(|d| q1[d] - g_fallback * t1[d]).collect();
    let mid: Vec<f64> = (0..dim).map(|d| 0.5 * (r0[d] + r1[d])).collect();
    let half_u = 0.5 * chord_len;
    segs.push(RatQuadSeg {
        r: r0,
        w1: 1.0,
        end: mid,
        du: half_u,
        c1_join: true,
    });
    segs.push(RatQuadSeg {
        r: r1,
        w1: 1.0,
        end: q1.to_vec(),
        du: half_u,
        c1_join: false,
    });
}

pub fn interp_local_rat_quadratic(
    points: &[f64],
    dim: usize,
    method: TangentMethod,
) -> Result<NurbsCurve, NurbsError> {
    let tangents = estimate_tangents(points, dim, method)?;
    let num_pts = points.len() / dim;
    let n = num_pts - 1;
    let mut segs: Vec<RatQuadSeg> = Vec::with_capacity(n * 2);

    for k in 0..n {
        let q0 = &points[k * dim..(k + 1) * dim];
        let q1 = &points[(k + 1) * dim..(k + 2) * dim];
        let t0 = &tangents[k * dim..(k + 1) * dim];
        let t1 = &tangents[(k + 1) * dim..(k + 2) * dim];

        let chord: Vec<f64> = (0..dim).map(|d| q1[d] - q0[d]).collect();
        let chord_len = norm(&chord);
        let chord_dir: Vec<f64> = chord.iter().map(|&v| v / chord_len).collect();

        let col0 = dot(t0, &chord_dir) > 1.0 - 1e-12;
        let col1 = dot(t1, &chord_dir) > 1.0 - 1e-12;
        if col0 && col1 {
            let mid: Vec<f64> = (0..dim).map(|d| 0.5 * (q0[d] + q1[d])).collect();
            segs.push(RatQuadSeg {
                r: mid,
                w1: 1.0,
                end: q1.to_vec(),
                du: chord_len,
                c1_join: false,
            });
            continue;
        }

        let t01 = dot(t0, t1);
        let rhs0 = dot(t0, &chord);
        let rhs1 = dot(t1, &chord);
        let ray_sol = solve_2x2_closed_form(1.0, t01, t01, 1.0, rhs0, rhs1, 1e-10);

        let mut single_arc = None;
        if let Some((g0, g1)) = ray_sol {
            if g0 > 1e-12 * chord_len
                && g1 > 1e-12 * chord_len
                && g0 < 5.0 * chord_len
                && g1 < 5.0 * chord_len
            {
                let mut r_a = vec![0.0_f64; dim];
                let mut r_b = vec![0.0_f64; dim];
                let mut gap_sq = 0.0_f64;
                for d in 0..dim {
                    r_a[d] = q0[d] + g0 * t0[d];
                    r_b[d] = q1[d] - g1 * t1[d];
                    let e = r_a[d] - r_b[d];
                    gap_sq += e * e;
                }
                if gap_sq.sqrt() <= 1e-8 * chord_len {
                    let r: Vec<f64> = (0..dim).map(|d| 0.5 * (r_a[d] + r_b[d])).collect();
                    let cos_half = (0.5 * (1.0 + t01.clamp(-1.0, 1.0))).sqrt();
                    let w1 = cos_half.clamp(0.05, 1.0);
                    single_arc = Some((r, w1));
                }
            }
        }

        if let Some((r, w1)) = single_arc {
            segs.push(RatQuadSeg {
                r,
                w1,
                end: q1.to_vec(),
                du: chord_len,
                c1_join: false,
            });
        } else {
            split_rat_quad_chord(q0, q1, t0, t1, dim, chord_len, &mut segs);
        }
    }

    assemble_rat_quad_segs(&points[0..dim], dim, &segs)
}

fn point_to_segment_dist(pt: &[f64], a: &[f64], b: &[f64]) -> f64 {
    let dim = pt.len();
    let ab: Vec<f64> = (0..dim).map(|d| b[d] - a[d]).collect();
    let ab_sq = norm_sq(&ab);
    let t = if ab_sq > 0.0 {
        let ap: Vec<f64> = (0..dim).map(|d| pt[d] - a[d]).collect();
        (dot(&ap, &ab) / ab_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut dist_sq = 0.0_f64;
    for d in 0..dim {
        let diff = pt[d] - (a[d] + t * ab[d]);
        dist_sq += diff * diff;
    }
    dist_sq.sqrt()
}

fn chord_params_slice(pts: &[f64], dim: usize, ks: usize, ke: usize) -> Vec<f64> {
    let count = ke - ks + 1;
    let mut u = vec![0.0_f64; count];
    let mut total = 0.0_f64;
    for idx in 1..count {
        let prev = &pts[(ks + idx - 1) * dim..(ks + idx) * dim];
        let cur = &pts[(ks + idx) * dim..(ks + idx + 1) * dim];
        let d: f64 = (0..dim)
            .map(|c| (cur[c] - prev[c]).powi(2))
            .sum::<f64>()
            .sqrt();
        total += d;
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

fn estimate_tangents_for_approx(
    pts: &[f64],
    dim: usize,
    method: TangentMethod,
    norm_tol: f64,
) -> Result<Vec<f64>, NurbsError> {
    let num_pts = pts.len() / dim;
    if num_pts <= 2 || norm_tol <= 0.0 {
        return estimate_tangents(pts, dim, method);
    }
    let mut cum = vec![0.0_f64; num_pts];
    for k in 1..num_pts {
        let a = &pts[(k - 1) * dim..k * dim];
        let b = &pts[k * dim..(k + 1) * dim];
        let d: f64 = (0..dim).map(|c| (b[c] - a[c]).powi(2)).sum::<f64>().sqrt();
        cum[k] = cum[k - 1] + d;
    }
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
            let pk = &pts[k * dim..(k + 1) * dim];
            let d_sq: f64 = (0..dim).map(|c| (pk[c] - q0[c]).powi(2)).sum();
            if d_sq > best_dist {
                best_dist = d_sq;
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
    let t01 = dot(t0, t1);
    let rhs0 = dot(t0, &chord);
    let rhs1 = dot(t1, &chord);
    let ray_sol = solve_2x2_closed_form(1.0, t01, t01, 1.0, rhs0, rhs1, 1e-10);

    let mut best_err = f64::INFINITY;
    let mut best_split_local = worst_line_local;

    if let Some((g0, g1)) = ray_sol {
        if g0 > 1e-12 * chord_len
            && g1 > 1e-12 * chord_len
            && g0 < 20.0 * chord_len
            && g1 < 20.0 * chord_len
        {
            let mut r_a = vec![0.0_f64; dim];
            let mut r_b = vec![0.0_f64; dim];
            let mut gap_sq = 0.0_f64;
            for d in 0..dim {
                r_a[d] = q0[d] + g0 * t0[d];
                r_b[d] = q1[d] - g1 * t1[d];
                let e = r_a[d] - r_b[d];
                gap_sq += e * e;
            }
            let gap = gap_sq.sqrt();
            let gap_tol = (2.0 * max_error).max(1e-6 * chord_len);
            if gap <= gap_tol {
                let r: Vec<f64> = (0..dim).map(|d| 0.5 * (r_a[d] + r_b[d])).collect();
                let mut w_opt: Option<f64> = None;
                if gap <= 1e-6 * chord_len {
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
                    w_opt = optimal_rat_quad_weight(pts, dim, ks, ke, &r, &u_params);
                }
                if let Some(w1) = w_opt {
                    let (worst_err, worst_local) =
                        eval_rat_quad_candidate(pts, dim, ks, ke, &r, w1)?;
                    if worst_err <= max_error {
                        out.push(RatQuadSeg {
                            r,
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

fn detect_corners_and_inflections(
    pts: &[f64],
    dim: usize,
    corner_angle_deg: f64,
    norm_tol: f64,
) -> Vec<usize> {
    let num_pts = pts.len() / dim;
    let cos_thresh = corner_angle_deg.to_radians().cos();
    let mut splits = vec![0usize];

    let mut cum = vec![0.0_f64; num_pts];
    for k in 1..num_pts {
        let a = &pts[(k - 1) * dim..k * dim];
        let b = &pts[k * dim..(k + 1) * dim];
        let d: f64 = (0..dim).map(|c| (b[c] - a[c]).powi(2)).sum::<f64>().sqrt();
        cum[k] = cum[k - 1] + d;
    }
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
        let end_dist: f64 = (0..dim)
            .map(|d| (pts[(num_pts - 1) * dim + d] - pts[d]).powi(2))
            .sum::<f64>()
            .sqrt();
        if end_dist <= 1e-12 {
            let mut best_dist = -1.0_f64;
            let mut farthest = num_pts / 2;
            for k in 1..(num_pts - 1) {
                let d_sq: f64 = (0..dim).map(|c| (pts[k * dim + c] - pts[c]).powi(2)).sum();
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

pub fn approx_local_rat_quadratic(
    points: &[f64],
    dim: usize,
    max_error: f64,
    method: TangentMethod,
    corner_angle_deg: f64,
) -> Result<FitResult, NurbsError> {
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
    let max_proj = proj.distances.iter().copied().fold(0.0_f64, f64::max) * raw_norm.scale;
    let rms_proj = (proj.distances.iter().map(|&d| d * d).sum::<f64>() / num_pts as f64).sqrt()
        * raw_norm.scale;
    let slack = 1e-12 * raw_norm.scale;

    Ok(FitResult {
        curve,
        max_error: max_proj,
        rms_error: rms_proj,
        iterations: segs.len(),
        converged: max_proj <= max_error + slack,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::Side;

    #[test]
    fn test_s9_3_local_interp_locality_collinearity_and_a9_12_corners() {
        let mut pts = Vec::new();
        for k in 0..9 {
            let x = k as f64;
            let y = (0.7 * x).sin() * 1.5;
            pts.push(x);
            pts.push(y);
        }

        let para = interp_local_parabolic(&pts, 2, TangentMethod::Akima5Point).unwrap();
        assert_eq!(para.degree(), 2);
        let proj_p = project_points_batch(&para, &pts, None, None).unwrap();
        for &d in &proj_p.distances {
            assert!(d < 1e-11, "parabolic interp dist={d}");
        }

        let cubic = interp_local_cubic(&pts, 2, TangentMethod::Akima5Point).unwrap();
        assert_eq!(cubic.degree(), 3);
        let proj_c = project_points_batch(&cubic, &pts, None, None).unwrap();
        for &d in &proj_c.distances {
            assert!(d < 1e-11, "cubic interp dist={d}");
        }

        let mut pts_pert = pts.clone();
        pts_pert[4 * 2 + 1] += 0.5;
        let cubic_pert = interp_local_cubic(&pts_pert, 2, TangentMethod::Akima5Point).unwrap();
        for d in 0..2 {
            assert_eq!(cubic.ctrlpts()[d], cubic_pert.ctrlpts()[d]);
            assert_eq!(cubic.ctrlpts()[2 + d], cubic_pert.ctrlpts()[2 + d]);
            let last_off = (cubic.num_ctrlpts() - 1) * 2 + d;
            assert_eq!(cubic.ctrlpts()[last_off], cubic_pert.ctrlpts()[last_off]);
        }

        let col_pts = [0.0, 0.0, 1.0, 2.0, 2.5, 5.0, 4.0, 8.0, 5.0, 10.0];
        let col_para = interp_local_parabolic(&col_pts, 2, TangentMethod::Akima5Point).unwrap();
        let col_cubic = interp_local_cubic(&col_pts, 2, TangentMethod::Akima5Point).unwrap();
        for k in 0..=20 {
            let u = k as f64 / 20.0;
            let pp = col_para.eval(u).unwrap();
            let pc = col_cubic.eval(u).unwrap();
            assert!((pp[1] - 2.0 * pp[0]).abs() < 1e-12);
            assert!((pc[1] - 2.0 * pc[0]).abs() < 1e-12);
        }

        let bez_ref = NurbsCurve::from_points(
            3,
            &[[0.0, 0.0], [1.0, 2.0], [2.5, -0.5], [4.0, 1.5]],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap();
        let bez_samples = bez_ref
            .eval_batch(&(0..=30).map(|i| i as f64 / 30.0).collect::<Vec<_>>())
            .unwrap();
        let exact_approx =
            approx_local_cubic(&bez_samples, 2, 1e-3, TangentMethod::Bessel, 45.0).unwrap();
        assert!(exact_approx.converged);
        assert!(exact_approx.max_error <= 1e-3);

        let mut l_shape = Vec::new();
        for i in 0..=10 {
            l_shape.push(i as f64 * 0.2);
            l_shape.push(0.0);
        }
        for i in 1..=10 {
            l_shape.push(2.0);
            l_shape.push(i as f64 * 0.2);
        }
        let l_res =
            approx_local_cubic(&l_shape, 2, 1e-4, TangentMethod::Akima5Point, 45.0).unwrap();
        assert!(l_res.converged);
        assert!(l_res.max_error < 1e-10);
        let uniq = crate::knot::unique_knots_and_mults(l_res.curve.knots()).unwrap();
        let has_triple_corner = uniq[1..uniq.len() - 1].iter().any(|&(_, m)| m == 3);
        assert!(has_triple_corner);
        let corner_u = uniq[1..uniq.len() - 1]
            .iter()
            .find(|&&(_, m)| m == 3)
            .unwrap()
            .0;
        let t_left = l_res.curve.tangent_side(corner_u, Side::Left).unwrap();
        let t_right = l_res.curve.tangent_side(corner_u, Side::Right).unwrap();
        assert!((t_left[0] - 1.0).abs() < 1e-10 && t_left[1].abs() < 1e-10);
        assert!(t_right[0].abs() < 1e-10 && (t_right[1] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_s9_3_3_and_a9_11_local_rat_quadratic() {
        let mut arc_pts = Vec::new();
        for k in 0..=24 {
            let theta = 0.5 * std::f64::consts::PI * (k as f64 / 24.0);
            arc_pts.push(2.0 * theta.cos());
            arc_pts.push(2.0 * theta.sin());
        }
        let rq_interp =
            interp_local_rat_quadratic(&arc_pts, 2, TangentMethod::Akima5Point).unwrap();
        assert_eq!(rq_interp.degree(), 2);
        assert!(rq_interp.is_rational());
        assert!(rq_interp.weights().unwrap().iter().all(|&w| w > 0.0));
        let proj_i = project_points_batch(&rq_interp, &arc_pts, None, None).unwrap();
        for &d in &proj_i.distances {
            assert!(d < 1e-10);
        }

        let rq_approx =
            approx_local_rat_quadratic(&arc_pts, 2, 1e-3, TangentMethod::Akima5Point, 45.0)
                .unwrap();
        assert!(rq_approx.converged);
        assert_eq!(rq_approx.curve.degree(), 2);
        assert!(rq_approx.max_error <= 1e-3 + 1e-10);
        assert!(rq_approx.curve.num_ctrlpts() < 25);

        let mut s_curve = Vec::new();
        for k in 0..=30 {
            let x = k as f64 * 0.2;
            s_curve.push(x);
            s_curve.push((0.5 * std::f64::consts::PI * x / 3.0).sin());
        }
        let s_res = approx_local_rat_quadratic(&s_curve, 2, 1e-3, TangentMethod::Akima5Point, 45.0)
            .unwrap();
        assert!(s_res.converged);
        assert!(s_res.curve.weights().unwrap().iter().all(|&w| w > 0.0));
        assert!(s_res.max_error <= 1e-3 + 1e-10);
    }
}
