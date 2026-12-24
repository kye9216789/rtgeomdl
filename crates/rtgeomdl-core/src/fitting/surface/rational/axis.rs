//! Recognize exact low-degree surfaces of revolution in normalized XYZ.
//! The cutoffs below are conservative recognition heuristics for roundoff-level
//! residuals on unit-scale data. Decline noisy or ill-conditioned candidates
//! so the caller can retain its general initialization.
//! Positive weights select support. Their magnitudes do not change the zero set.
use crate::linalg::{svd_dense, LinalgPar};
use crate::param::{dot, norm};

type V3 = [f64; 3];

fn cross([x, y, z]: V3, [u, v, w]: V3) -> V3 {
    [y * w - z * v, z * u - x * w, x * v - y * u]
}

// All monomials in three variables through degree four (35 columns).
fn powers(x: &[f64]) -> [[f64; 5]; 3] {
    std::array::from_fn(|i| {
        let a = x[i];
        let b = a * a;
        [1., a, b, a * b, b * b]
    })
}

/// The velocity field a × x + b must be tangent to F = 0 at every
/// observation. Its angular part gives the axis direction. For unit a,
/// a × b is the point on the axis nearest the coordinate origin.
fn symmetry(rows: &[f64]) -> Option<(V3, V3)> {
    let sv = svd_dense(rows, rows.len() / 6, 6, LinalgPar::Seq).ok()?;
    let s = &sv.s;
    // Allow a little gradient error from implicitization, but require
    // separated singular values. A sphere has three free rotations.
    if s[0] <= 0. || s[5] > 1e-9 * s[0] || s[3] < 1e-5 * s[0] {
        return None;
    }
    let column = |j: usize| -> [f64; 6] { std::array::from_fn(|i| sv.v[i * 6 + j]) };
    let mut motion = column(5);
    if s[4] <= 1e-9 * s[0] {
        // A circular cylinder also admits axial translation. Select
        // the larger angular component and discard axial drift via ×.
        let other = column(4);
        if norm(&other[..3]) > norm(&motion[..3]) {
            motion = other;
        }
    } else if s[4] < 1e-5 * s[0] {
        return None;
    }
    let length = norm(&motion[..3]);
    // Reject translations and axes more than roughly ten unit spans away.
    if length < 0.1 {
        return None;
    }
    let a = std::array::from_fn(|i| motion[i] / length);
    let b = std::array::from_fn(|i| motion[i + 3] / length);
    let c = cross(a, b);
    // Verify pure rotation even when the SVD returned a screw motion.
    let velocity = cross(c, a);
    let error = rows
        .chunks_exact(6)
        .map(|r| (dot(&r[..3], &a) + dot(&r[3..], &velocity)).powi(2))
        .sum::<f64>()
        .sqrt();
    (error <= 1e-9 * s[0]).then_some((c, a))
}

pub(super) fn revolution_axis(points: &[f64], weights: &[f64]) -> Option<(V3, V3)> {
    let active = || {
        points
            .chunks_exact(3)
            .zip(weights)
            .filter(|(_, w)| **w > 0.)
            .map(|(p, _)| p)
    };
    // Deterministic reservoir to avoid locking onto one column of a grid.
    // Cap the tall SVD while still checking the zero set on every active row.
    const LIMIT: usize = 512;
    let mut sample = Vec::with_capacity(LIMIT);
    let mut state = 1u64;
    for (i, p) in active().enumerate() {
        if i < LIMIT {
            sample.push(p);
        } else {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let j = ((state as u128 * (i + 1) as u128) >> 64) as usize;
            if j < LIMIT {
                sample[j] = p;
            }
        }
    }
    let m = sample.len();
    if m < 20 {
        return None;
    }
    let mut terms = Vec::with_capacity(35);
    for d in 0..=4 {
        for i in 0..=d {
            for j in 0..=d - i {
                terms.push([i, j, d - i - j]);
            }
        }
        if d == 0 || d == 3 {
            continue;
        }
        let n = terms.len();
        // Require at least two observations per monomial to avoid interpolation.
        if m < 2 * n {
            return None;
        }
        let mut matrix = Vec::with_capacity(m * n);
        for x in &sample {
            let [px, py, pz] = powers(x);
            matrix.extend(terms.iter().map(|&[i, j, k]| px[i] * py[j] * pz[k]));
        }
        let sv = svd_dense(&matrix, m, n, LinalgPar::Seq).ok()?;
        if d == 1 {
            // Reject near-planar support before higher powers hide its rank.
            if sv.s[3] <= 1e-5 * sv.s[0] {
                return None;
            }
            continue;
        }
        // A line profile gives a quadric. Eliminating signed radius
        // from a general conic profile gives at most a quartic.
        if sv.s[n - 1] > 1e-12 * sv.s[0] {
            continue;
        }
        // Nonunique or poorly determined implicit equation.
        if sv.s[n - 2] < 1e-8 * sv.s[0] {
            return None;
        }
        let coeff: Vec<_> = sv.v.chunks_exact(n).map(|r| r[n - 1]).collect();
        let mut rows = Vec::with_capacity(6 * m);
        for &x in &sample {
            let [px, py, pz] = powers(x);
            let mut g = [0.; 3];
            for (&[i, j, k], &c) in terms.iter().zip(&coeff) {
                if i > 0 {
                    g[0] += c * i as f64 * px[i - 1] * py[j] * pz[k];
                }
                if j > 0 {
                    g[1] += c * j as f64 * px[i] * py[j - 1] * pz[k];
                }
                if k > 0 {
                    g[2] += c * k as f64 * px[i] * py[j] * pz[k - 1];
                }
            }
            rows.extend(cross([x[0], x[1], x[2]], g));
            rows.extend(g);
        }
        let axis = symmetry(&rows)?;
        // With unit coefficient norm and bounded coordinates, this absolute
        // algebraic check allows for accumulation over up to 35 terms.
        for x in active() {
            let [px, py, pz] = powers(x);
            let f = terms
                .iter()
                .zip(&coeff)
                .map(|(&[i, j, k], c)| c * px[i] * py[j] * pz[k])
                .sum::<f64>();
            if f.abs() > 1e-11 {
                return None;
            }
        }
        return Some(axis);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    // Rational orthonormal frame. The offset is perpendicular to its axis.
    const AXIS: V3 = [2. / 3., -1. / 3., 2. / 3.];
    const OFFSET: V3 = [0.08, 0., -0.08];

    fn samples(sweep: f64, profile: impl Fn(f64) -> (f64, f64)) -> (Vec<f64>, Vec<f64>) {
        let mut points = Vec::new();
        let mut weights = Vec::new();
        let e = [1. / 3., -2. / 3., -2. / 3.];
        let f = cross(AXIS, e);
        for i in 0..37 {
            for j in 0..23 {
                let u = (i as f64 / 36.).powf(1.4);
                let v = j as f64 / 22.;
                if (u - 0.43).powi(2) + (v - 0.38).powi(2) < 0.02 {
                    continue;
                }
                let (s, c) = (sweep * u).sin_cos();
                let (r, z) = profile(v);
                for k in 0..3 {
                    points.push(OFFSET[k] + z * AXIS[k] + r * (c * e[k] + s * f[k]));
                }
                weights.push(0.1 + 0.9 * v);
            }
        }
        (points, weights)
    }

    #[test]
    fn rotated_revolutions_with_holes_and_ignored_outliers() {
        for (mut points, mut weights) in [
            samples(TAU, |v| (0.7 * (1. - v), v - 0.5)),
            samples(TAU, |v| (0.56, v - 0.5)),
            samples(TAU, |v| {
                (0.6 + 0.19 * (v * TAU).cos(), 0.19 * (v * TAU).sin())
            }),
            samples(TAU / 4., |v| {
                (0.45 + v - 1.2 * v * v, 0.5 * (v + v * v) - 0.5)
            }),
        ] {
            let (c, a) = revolution_axis(&points, &weights).unwrap();
            assert!((norm(&a) - 1.).abs() < 1e-14);
            assert!(norm(&cross(a, AXIS)) < 1e-10);
            for k in 0..3 {
                assert!((c[k] - OFFSET[k]).abs() < 1e-10);
            }
            points.splice(3..3, [1e300; 3]);
            weights.insert(1, 0.);
            assert_eq!(revolution_axis(&points, &weights), Some((c, a)));
            weights[1] = 1.;
            points[3..6].fill(0.93);
            assert!(revolution_axis(&points, &weights).is_none());
        }
    }

    #[test]
    fn rejects_ambiguous_flat_and_nonrotational_clouds() {
        let (mut p, w) = samples(TAU, |v| ((v * TAU / 2.).sin(), (v * TAU / 2.).cos()));
        assert!(revolution_axis(&p, &w).is_none());
        for x in p.chunks_exact_mut(3) {
            x[0] *= 0.67;
            x[2] *= 0.83;
        }
        assert!(revolution_axis(&p, &w).is_none()); // triaxial ellipsoid
        for x in p.chunks_exact_mut(3) {
            x[2] += (7. * x[1]).sin() * 0.1;
        }
        assert!(revolution_axis(&p, &w).is_none());
        let (flat, w) = samples(TAU, |v| (0.3 + 0.4 * v, 1e-9 * v));
        assert!(revolution_axis(&flat, &w).is_none());
        assert!(revolution_axis(&flat, &vec![0.; w.len()]).is_none());
    }
}
