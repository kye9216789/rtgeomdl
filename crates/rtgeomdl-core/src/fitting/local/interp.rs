use super::{
    assemble_rat_quad_segs, estimate_tangents, intersect_tangent_rays, RatQuadSeg, TangentMethod,
};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::param::{dot, norm, norm_sq};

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

        if let Some(hit) = intersect_tangent_rays(
            q0,
            q1,
            t0,
            t1,
            &chord,
            (1e-9 * chord_len, 5.0 * chord_len, 1e-8 * chord_len),
        ) {
            segs.push(QuadSeg {
                r: hit.midpoint,
                end: q1.to_vec(),
                du: chord_len,
                c1_join: false,
            });
            total_u += chord_len;
        } else {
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

        if let Some(hit) = intersect_tangent_rays(
            q0,
            q1,
            t0,
            t1,
            &chord,
            (1e-12 * chord_len, 5.0 * chord_len, 1e-8 * chord_len),
        ) {
            let cos_half = (0.5 * (1.0 + hit.t01.clamp(-1.0, 1.0))).sqrt();
            let w1 = cos_half.clamp(0.05, 1.0);
            segs.push(RatQuadSeg {
                r: hit.midpoint,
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
