use super::{
    assemble_rat_quad_segs, estimate_tangents, intersect_tangent_rays, RatQuadSeg, TangentMethod,
};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::param::{dot, norm_sq, safe_midpoint, safe_unit_vec};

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
    let mut max_du = 0.0_f64;

    for k in 0..n {
        let q0 = &points[k * dim..(k + 1) * dim];
        let q1 = &points[(k + 1) * dim..(k + 2) * dim];
        let t0 = &tangents[k * dim..(k + 1) * dim];
        let t1 = &tangents[(k + 1) * dim..(k + 2) * dim];

        let mut chord = vec![0.0_f64; dim];
        for d in 0..dim {
            chord[d] = q1[d] - q0[d];
        }
        let mut chord_dir = vec![0.0_f64; dim];
        let chord_len = safe_unit_vec(&chord, &mut chord_dir).unwrap_or(0.0);

        let col0 = dot(t0, &chord_dir) > 1.0 - 1e-12;
        let col1 = dot(t1, &chord_dir) > 1.0 - 1e-12;

        if col0 && col1 {
            let mid: Vec<f64> = q0
                .iter()
                .zip(q1.iter())
                .map(|(&a, &b)| safe_midpoint(a, b))
                .collect();
            segs.push(QuadSeg {
                r: mid,
                end: q1.to_vec(),
                du: chord_len,
                c1_join: false,
            });
            max_du = max_du.max(chord_len);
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
            max_du = max_du.max(chord_len);
        } else {
            let h = 0.25 * chord_len;
            let mut r_a = vec![0.0_f64; dim];
            let mut r_b = vec![0.0_f64; dim];
            let mut mid = vec![0.0_f64; dim];
            for d in 0..dim {
                r_a[d] = q0[d] + h * t0[d];
                r_b[d] = q1[d] - h * t1[d];
                mid[d] = safe_midpoint(r_a[d], r_b[d]);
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
            max_du = max_du.max(half_u);
        }
    }

    let scaled_total: f64 = if max_du > 0.0 {
        segs.iter().map(|s| s.du / max_du).sum()
    } else {
        1.0
    };

    let mut ctrlpts = Vec::new();
    let mut knots = vec![0.0, 0.0, 0.0];
    ctrlpts.extend_from_slice(&points[0..dim]);

    let mut acc_u = 0.0_f64;
    let num_segs = segs.len();
    for (idx, seg) in segs.iter().enumerate() {
        ctrlpts.extend_from_slice(&seg.r);
        if max_du > 0.0 {
            acc_u += (seg.du / max_du) / scaled_total;
        }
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
    let mut u_chord = vec![0.0_f64; chord.len()];
    let Some(d) = safe_unit_vec(chord, &mut u_chord) else {
        return 0.0;
    };
    let mut t_sum = vec![0.0_f64; chord.len()];
    for i in 0..chord.len() {
        t_sum[i] = t0[i] + t1[i];
    }
    let a = 16.0 - norm_sq(&t_sum);
    let b_u = 12.0 * dot(&u_chord, &t_sum);
    let disc_u = b_u * b_u + 144.0 * a;
    if a > 1e-12 && disc_u >= 0.0 {
        let ratio = (-b_u + disc_u.sqrt()) / (2.0 * a);
        let alpha = d * ratio;
        if alpha.is_finite() && ratio > 1e-12 {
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
    let mut max_alpha = 0.0_f64;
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
        max_alpha = max_alpha.max(alpha);

        let scale = alpha / 3.0;
        for d in 0..dim {
            ctrlpts.push(q0[d] + scale * t0[d]);
        }
        for d in 0..dim {
            ctrlpts.push(q1[d] - scale * t1[d]);
        }
    }
    ctrlpts.extend_from_slice(&points[n * dim..(n + 1) * dim]);

    let scaled_total: f64 = if max_alpha > 0.0 {
        alphas.iter().map(|&a| a / max_alpha).sum()
    } else {
        1.0
    };

    let mut knots = Vec::with_capacity(2 * n + 6);
    knots.extend_from_slice(&[0.0, 0.0, 0.0, 0.0]);
    let mut acc = 0.0_f64;
    for &a in &alphas[..n - 1] {
        if max_alpha > 0.0 {
            acc += (a / max_alpha) / scaled_total;
        }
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
    let mid: Vec<f64> = (0..dim).map(|d| safe_midpoint(r0[d], r1[d])).collect();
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
        let mut chord_dir = vec![0.0_f64; dim];
        let chord_len = safe_unit_vec(&chord, &mut chord_dir).unwrap_or(0.0);

        let col0 = dot(t0, &chord_dir) > 1.0 - 1e-12;
        let col1 = dot(t1, &chord_dir) > 1.0 - 1e-12;
        if col0 && col1 {
            let mid: Vec<f64> = (0..dim).map(|d| safe_midpoint(q0[d], q1[d])).collect();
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
