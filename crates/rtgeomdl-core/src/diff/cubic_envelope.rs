//! Bounded roundoff correction for high-gain interior cubic envelopes.
use crate::{basis::find_span_unchecked, curve::NurbsCurve};
use std::ops::{Add, Div, Mul, Sub};

// Two-component arithmetic for geometry only. Never split the cotangent.
#[derive(Clone, Copy, Default)]
struct Pair(f64, f64);

impl Add for Pair {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        let s = self.0 + b.0;
        let t = s - self.0;
        let e = (self.0 - (s - t)) + (b.0 - t) + (self.1 + b.1);
        let z = s + e;
        Self(z, (s - z) + e)
    }
}
impl Sub for Pair {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self + Self(-b.0, -b.1)
    }
}
impl Mul for Pair {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        let p = self.0 * b.0;
        Self(p, self.0.mul_add(b.0, -p) + self.0 * b.1 + self.1 * b.0)
    }
}
impl Div for Pair {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        let q = Self(self.0 / b.0, 0.);
        q + Self((self - b * q).0 / b.0, 0.)
    }
}

// Cox-de Boor value, first and second derivatives on one open span.
fn rows(k: &[f64], span: usize, u: f64) -> [[Pair; 3]; 4] {
    let mut b = [[Pair::default(); 3]; 4];
    b[3][0] = Pair(1., 0.);
    for degree in 1..=3 {
        for i in 3 - degree..=3 {
            let mut out = [Pair::default(); 3];
            for (j, row) in b.iter().enumerate().skip(i).take(2) {
                if j == 3 - degree {
                    continue;
                }
                let l = span - 3 + j;
                let hi = Pair(k[l + degree], 0.);
                let lo = Pair(k[l], 0.);
                let (num, sign) = if j == i {
                    (Pair(u, 0.) - lo, 1.)
                } else {
                    (hi - Pair(u, 0.), -1.)
                };
                let a = num / (hi - lo);
                let d = Pair(sign, 0.) / (hi - lo);
                for (m, value) in out.iter_mut().enumerate() {
                    *value = *value + a * row[m];
                    if m > 0 {
                        *value = *value + Pair(m as f64, 0.) * d * row[m - 1];
                    }
                }
            }
            b[i] = out;
        }
    }
    b
}

pub(super) struct Envelope {
    first: usize,
    row: [f64; 4],
    normal: [f64; 4],
    point: [f64; 4],
    weights: [f64; 4],
}
impl Envelope {
    pub(super) fn accumulate(self, x: &mut [f64], p: &mut [f64], w: Option<&mut [f64]>) {
        let dim = x.len();
        for (d, g) in x.iter_mut().enumerate() {
            *g -= self.normal[d];
            let combined = self.normal[d] + self.point[d];
            for i in 0..4 {
                // Cancel opposing seeds before scaling. For a sum outside
                // f64 range, scale each finite contribution first instead.
                p[(self.first + i) * dim + d] += if combined.is_finite() {
                    self.row[i] * combined
                } else {
                    self.row[i] * self.normal[d] + self.row[i] * self.point[d]
                };
            }
        }
        if let Some(w) = w {
            for i in 0..4 {
                w[self.first + i] += self.weights[i];
            }
        }
    }
}

pub(super) fn refined(
    curve: &NurbsCurve,
    u: f64,
    x: &[f64],
    seed: f64,
    squared: bool,
    point: Option<&[f64]>,
) -> Option<Envelope> {
    // Budget 32 unit-scale roundoffs for four cubic terms, up to four
    // coordinates and the two reductions. This only selects arithmetic.
    if curve.degree() != 3
        || seed.abs() <= 1e-13 / (32. * f64::EPSILON)
        || x.len() > 4
        || x.iter().any(|v| v.abs() > 256.)
    {
        return None;
    }
    let k = curve.knots();
    let n = curve.num_ctrlpts();
    if n > 16 || k[3] != 0. || k[n] != 1. {
        return None;
    }
    let span = find_span_unchecked(n - 1, 3, u, k);
    let width = k[span + 1] - k[span];
    if width < 1. / 128. || (u - k[span]).min(k[span + 1] - u) <= 1e-10 * width {
        return None;
    }
    let first = span - 3;
    let p = &curve.ctrlpts()[first * x.len()..(first + 4) * x.len()];
    let w = curve
        .weights()
        .map_or(&[1.; 4][..], |v| &v[first..first + 4]);
    if p.iter().any(|v| v.abs() > 256.) || w.iter().any(|v| !(0.25..=4.).contains(v)) {
        return None;
    }
    let b = rows(k, span, u);
    let mut mass = [Pair::default(); 3];
    let mut num = [[Pair::default(); 4]; 3];
    for i in 0..4 {
        for m in 0..3 {
            let a = b[i][m] * Pair(w[i], 0.);
            mass[m] = mass[m] + a;
            for (d, &t) in x.iter().enumerate() {
                num[m][d] = num[m][d] + a * (Pair(p[i * x.len() + d], 0.) - Pair(t, 0.));
            }
        }
    }
    let mut g = Pair::default();
    let (mut speed2, mut curvature, mut dist2, mut acc2) = (0., 0., 0., 0.);
    let mut r = [Pair::default(); 4];
    let mut vel = [Pair::default(); 4];
    for d in 0..x.len() {
        r[d] = num[0][d] / mass[0];
        vel[d] = (num[1][d] - r[d] * mass[1]) / mass[0];
        let a = (num[2][d] - r[d] * mass[2] - Pair(2., 0.) * vel[d] * mass[1]) / mass[0];
        g = g + r[d] * vel[d];
        speed2 += vel[d].0 * vel[d].0;
        curvature += r[d].0 * a.0;
        acc2 += a.0 * a.0;
        dist2 += r[d].0 * r[d].0;
    }
    let h = speed2 + curvature;
    let dist = dist2.sqrt();
    // The solver rounds both the global parameter and the local span
    // coordinate. Near zero a global ulp can be arbitrarily smaller than
    // the span's FP64 resolution. Allow the existing four rounding units
    // at the coarser scale, still requiring exact solver provenance below.
    let spacing = f64::from_bits(u.to_bits() + 1) - u;
    let radius = 4. * spacing.max(width * f64::EPSILON);
    if !(dist > 1e-7
        && speed2 > 1e-10
        && h > 1e-8 * (speed2 + dist * acc2.sqrt())
        && g.0.abs() <= radius * h)
    {
        return None;
    }
    // A caller can supply even a one-ulp displacement intentionally.
    // Certify the exact bits against the bounded default solve, never
    // substitute its parameter or change a seeded branch.
    let proof = curve.project_point(x, None, None).ok()?;
    if !proof.converged || proof.u.to_bits() != u.to_bits() {
        return None;
    }
    let step = g / Pair(h, 0.);
    let mut out = Envelope {
        first,
        row: [0.; 4],
        normal: [0.; 4],
        point: [0.; 4],
        weights: [0.; 4],
    };
    let mut norm2 = Pair::default();
    for d in 0..x.len() {
        r[d] = r[d] - step * vel[d];
        out.normal[d] = seed * if squared { 2. * r[d].0 } else { r[d].0 / dist };
        out.point[d] = point.map_or(0., |v| v[d]);
        norm2 = norm2 + r[d] * r[d];
    }
    // Keep the normalization residual when the two explicit seeds oppose.
    // A rounded unit vector can otherwise leave a gain-sized ulp after cancellation.
    let length = Pair(dist, 0.);
    let norm = length + (norm2 - length * length) / Pair(2. * dist, 0.);
    let point = point.filter(|v| v.iter().any(|&g| g != 0.));
    for i in 0..4 {
        let mut dot = Pair::default();
        let mut explicit = Pair::default();
        for (d, &t) in x.iter().enumerate() {
            let delta = Pair(p[i * x.len() + d], 0.) - Pair(t, 0.) - r[d];
            dot = dot + r[d] * delta;
            if let Some(gy) = point {
                explicit = explicit + Pair(gy[d], 0.) * delta;
            }
        }
        let basis = (b[i][0] / mass[0]).0;
        out.row[i] = basis * w[i];
        out.weights[i] = if point.is_some() {
            let distance = if squared {
                Pair(2., 0.) * dot
            } else {
                dot / norm
            };
            let combined = explicit + Pair(seed, 0.) * distance;
            if !combined.0.is_finite() {
                return None;
            }
            basis * combined.0
        } else {
            seed * (basis * if squared { 2. * dot.0 } else { dot.0 / dist })
        };
    }
    Some(out)
}
