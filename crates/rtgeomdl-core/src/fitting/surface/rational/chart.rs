//! Geometry-derived charts for exact surfaces of revolution. Grid rows are
//! parallels' angular samples, columns are meridian samples. Clouds have no
//! preferred seam or orientation and only determine the observed extent.
use super::super::scattered::interp_domain;
use crate::knot::is_clamped;
use crate::linalg::{solve_dense_qr_lstsq, LinalgPar};
use crate::param::dot;
use std::f64::consts::{PI, TAU};

// Recognition tolerance on isotropically normalized data. Allow an axis
// estimate with about half the binary64 significant digits remaining.
const TOL: f64 = 1.5e-8;

/// Each circular piece needs independent endpoint tangents in homogeneous
/// space. A simple interior knot in a quadratic spline does not allow this.
fn breaks(knots: &[f64], degree: usize) -> Option<Vec<f64>> {
    if !is_clamped(knots, degree) {
        return None;
    }
    let mut out = vec![knots[0]];
    for group in knots[degree + 1..knots.len() - degree - 1].chunk_by(|a, b| a == b) {
        if group.len() != degree {
            return None;
        }
        out.push(group[0]);
    }
    out.push(*knots.last()?);
    out.windows(2).all(|w| w[0] < w[1]).then_some(out)
}

fn wrapped(x: f64) -> f64 {
    x.sin().atan2(x.cos())
}

/// Invert the half-angle chord of a rational quadratic Bézier arc.
fn arc_parameter(angle: f64, span: f64, edges: &[f64]) -> f64 {
    let i = ((angle / span) as usize).min(edges.len() - 2);
    let half = 0.5 * (angle - i as f64 * span).clamp(0., span);
    let s = half.sin();
    interp_domain(edges[i], edges[i + 1], s / (s + (0.5 * span - half).sin()))
}

fn circular(
    mut angles: Vec<f64>,
    edges: &[f64],
    grid: bool,
    require_closed: bool,
) -> Option<Vec<f64>> {
    let n = edges.len() - 1;
    let sweep = if grid {
        // Preserve both copies of a seam, even when atan2 assigns opposite signs.
        let mut prev = angles[0];
        let mut total = 0.;
        for a in &mut angles {
            let step = wrapped(*a - prev);
            if step.abs() >= PI - TOL || step * total < 0. {
                return None;
            }
            prev = *a;
            total += step;
            *a = total.abs();
        }
        if (total.abs() - TAU).abs() < TOL {
            TAU
        } else {
            total.abs()
        }
    } else {
        let mut sorted = angles.clone();
        sorted.sort_unstable_by(f64::total_cmp);
        sorted.push(sorted[0] + TAU);
        let mut gaps = sorted.windows(2).map(|w| (w[1] - w[0], w[0]));
        let (mut largest, mut left) = gaps.next()?;
        let mut second = 0_f64;
        for (gap, start) in gaps {
            if gap > largest {
                second = largest;
                largest = gap;
                left = start;
            } else {
                second = second.max(gap);
            }
        }
        // Heuristic topology test. Require dense angular coverage for a
        // loop, or a clearly isolated missing sector for an open patch.
        let (origin, sweep) = if largest < PI / 6. && n >= 3 {
            (left + largest / 2., TAU)
        } else if largest > PI / 3. && largest > 3. * second {
            (left + largest, TAU - largest)
        } else {
            return None;
        };
        for a in &mut angles {
            *a = (*a - origin).rem_euclid(TAU);
            if *a > sweep && TAU - *a < TOL {
                *a = 0.;
            }
        }
        sweep
    };
    let span = sweep / n as f64;
    if !(TOL..PI - TOL).contains(&span) || sweep > TAU || (require_closed && sweep != TAU) {
        return None;
    }
    for a in &mut angles {
        *a = arc_parameter(*a, span, edges);
    }
    if grid {
        angles[0] = edges[0];
        *angles.last_mut()? = edges[n];
        if angles.windows(2).any(|p| p[0] >= p[1]) {
            return None;
        }
    }
    Some(angles)
}

fn range(x: &[f64]) -> (f64, f64) {
    x.iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &t| {
            (lo.min(t), hi.max(t))
        })
}

fn meridian(r: &[f64], z: &[f64], edges: &[f64], degree: usize, grid: bool) -> Option<Vec<f64>> {
    let m = r.len();
    let qr = |a: &[f64], rhs: &[f64]| {
        solve_dense_qr_lstsq(a, m, a.len() / m, rhs, 1, LinalgPar::Seq).ok()
    };
    if edges.len() > 2 {
        if degree != 2 || edges.len() < 4 {
            return None;
        }
        let a: Vec<_> = r
            .iter()
            .zip(z)
            .flat_map(|(&x, &y)| [2. * x, 2. * y, 1.])
            .collect();
        let rhs: Vec<_> = r.iter().zip(z).map(|(&x, &y)| x * x + y * y).collect();
        let c = qr(&a, &rhs)?;
        let radius = (c[2] + c[0] * c[0] + c[1] * c[1]).sqrt();
        if !(radius > TOL && c[0] > radius + TOL) {
            return None;
        }
        let mut angles = Vec::with_capacity(m);
        for (&x, &y) in r.iter().zip(z) {
            let (x, y) = (x - c[0], y - c[1]);
            if (x.hypot(y) - radius).abs() > TOL {
                return None;
            }
            angles.push(y.atan2(x));
        }
        return circular(angles, edges, grid, true);
    }
    let (r0, r1) = range(r);
    let (z0, z1) = range(z);
    let mut t = if degree == 1 {
        if r1 - r0 > z1 - z0 {
            r.to_vec()
        } else {
            z.to_vec()
        }
    } else {
        // For a polynomial quadratic meridian, its implicit quadratic
        // part is (x+b*y)^2. Thus x+b*y is affine in the unknown parameter.
        // Normalize the larger diagonal coefficient to one to avoid a
        // division by a vanishing component of the parabola's normal.
        [(r, z), (z, r)].into_iter().find_map(|(x, y)| {
            let a: Vec<_> = x
                .iter()
                .zip(y)
                .flat_map(|(&x, &y)| [2. * x * y, y * y, x, y, 1.])
                .collect();
            let rhs: Vec<_> = x.iter().map(|x| -x * x).collect();
            let b = qr(&a, &rhs)?[0];
            (b.abs() <= 1. + TOL).then(|| x.iter().zip(y).map(|(&x, &y)| x + b * y).collect())
        })?
    };
    let (lo, hi) = range(&t);
    if hi - lo <= TOL {
        return None;
    }
    let reverse = grid && t[0] > t[m - 1];
    for v in &mut t {
        *v = if reverse {
            (hi - *v) / (hi - lo)
        } else {
            (*v - lo) / (hi - lo)
        };
    }
    if grid && t.windows(2).any(|p| p[0] >= p[1]) {
        return None;
    }
    // Validate both coordinates against the inferred affine parameter.
    let mut a = Vec::with_capacity(m * (degree + 1));
    for &v in &t {
        a.extend([1., v]);
        if degree == 2 {
            a.push(v * v);
        }
    }
    for coord in [r, z] {
        let coeff = qr(&a, coord)?;
        if a.chunks_exact(degree + 1)
            .zip(coord)
            .any(|(row, &y)| !(0.0..=TOL).contains(&(dot(row, &coeff) - y).abs()))
        {
            return None;
        }
    }
    for v in &mut t {
        *v = interp_domain(edges[0], edges[1], *v);
    }
    Some(t)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn revolution_params(
    points: &[f64],
    weights: &[f64],
    (origin, d): ([f64; 3], [f64; 3]),
    grid: Option<(usize, usize)>,
    degree_u: usize,
    degree_v: usize,
    ku: &[f64],
    kv: &[f64],
) -> Option<(Vec<f64>, Vec<f64>)> {
    if degree_u != 2 || !(1..=2).contains(&degree_v) {
        return None;
    }
    let eu = breaks(ku, degree_u)?;
    let ev = breaks(kv, degree_v)?;
    let active: Vec<_> = weights
        .iter()
        .enumerate()
        .filter_map(|(i, &w)| (w > 0.).then_some(i))
        .collect();
    let (rows, cols) = grid.unwrap_or((active.len(), active.len()));
    if rows < 3 || cols < degree_v + 2 {
        return None;
    }
    // Build a right-handed orthonormal frame from the least aligned axis.
    let k = (0..3).min_by(|&i, &j| d[i].abs().total_cmp(&d[j].abs()))?;
    let (i, j) = ((k + 1) % 3, (k + 2) % 3);
    let len = d[i].hypot(d[j]);
    let mut longitude = vec![None::<f64>; rows];
    let mut r = vec![f64::NAN; cols];
    let mut z = vec![0.; cols];
    for (idx, &p) in active.iter().enumerate() {
        let (row, col) = if grid.is_some() {
            (p / cols, p % cols)
        } else {
            (idx, idx)
        };
        let delta: [f64; 3] = std::array::from_fn(|q| points[3 * p + q] - origin[q]);
        let h = dot(&delta, &d);
        let x = (d[j] * delta[i] - d[i] * delta[j]) / len;
        let y = (d[k] * h - delta[k]) / len;
        let radius = x.hypot(y);
        if !radius.is_finite() || !h.is_finite() {
            return None;
        }
        if r[col].is_nan() {
            (r[col], z[col]) = (radius, h);
        } else if (r[col] - radius).hypot(z[col] - h) > TOL {
            return None;
        }
        if radius > TOL {
            let a = y.atan2(x);
            let first = *longitude[row].get_or_insert(a);
            if radius * wrapped(a - first).abs() > TOL {
                return None;
            }
        }
    }
    if r.iter().any(|x| x.is_nan()) || (grid.is_some() && longitude.contains(&None)) {
        return None;
    }
    let angles: Vec<_> = longitude.iter().flatten().copied().collect();
    if angles.len() < 3 {
        return None;
    }
    let u = circular(angles, &eu, grid.is_some(), false)?;
    let v = meridian(&r, &z, &ev, degree_v, grid.is_some())?;
    if grid.is_some() {
        return Some((
            (0..weights.len()).map(|p| u[p / cols]).collect(),
            (0..weights.len()).map(|p| v[p % cols]).collect(),
        ));
    }
    // Masked samples and isolated apexes have no observed longitude.
    let mut out_u = vec![eu[0]; weights.len()];
    let mut out_v = vec![ev[0]; weights.len()];
    let mut next = u.into_iter();
    for (idx, p) in active.into_iter().enumerate() {
        if longitude[idx].is_some() {
            out_u[p] = next.next()?;
        }
        out_v[p] = v[idx];
    }
    Some((out_u, out_v))
}

/// A sphere has no distinguished axis. Use the world z axis and the entire
/// angular domain, even when neither pole nor the seam has been sampled.
/// Positive weights define support, independent of their relative magnitudes.
pub(super) fn sphere_cloud_params(
    points: &[f64],
    input_roundoff: f64,
    weights: &[f64],
    ku: &[f64],
    kv: &[f64],
) -> Option<(Vec<f64>, Vec<f64>)> {
    let eu = breaks(ku, 2)?;
    let ev = breaks(kv, 2)?;
    // Positive arc weights require each sweep to be strictly below pi.
    if eu.len() < 4 || ev.len() < 3 {
        return None;
    }
    let active = || {
        points
            .chunks_exact(3)
            .zip(weights)
            .enumerate()
            .filter_map(|(i, (p, &w))| (w > 0.).then_some((i, p)))
    };
    if active().count() < (ku.len() - 3).checked_mul(kv.len() - 3)? {
        return None;
    }

    // Extremes along cube face, edge and corner directions give a bounded
    // 26-row QR system. The same support points test for empty spherical caps.
    let mut design = Vec::with_capacity(26 * 4);
    let mut rhs = Vec::with_capacity(26);
    let mut supports = Vec::with_capacity(26);
    for x in -1..=1 {
        for y in -1..=1 {
            for z in -1..=1 {
                if [x, y, z] == [0; 3] {
                    continue;
                }
                let d = [x as f64, y as f64, z as f64];
                let (h, p) = active()
                    .map(|(_, p)| (dot(p, &d), p))
                    .max_by(|a, b| a.0.total_cmp(&b.0))?;
                design.extend([2. * p[0], 2. * p[1], 2. * p[2], 1.]);
                rhs.push(dot(p, p));
                supports.push((d, h));
            }
        }
    }
    let c = solve_dense_qr_lstsq(&design, rhs.len(), 4, &rhs, 1, LinalgPar::Seq).ok()?;
    let center = &c[..3];
    let radius = (c[3] + dot(center, center)).sqrt();
    if !radius.is_finite() || radius <= TOL {
        return None;
    }
    // Heuristic: require a sample within 30 degrees of every probe.
    // This rejects hemispheres and broad missing sectors, but a small
    // unobserved cap cannot be distinguished from a sampling hole.
    for (d, h) in supports {
        if h - dot(center, &d) < radius * (0.75 * dot(&d, &d)).sqrt() {
            return None;
        }
    }
    let mut u = vec![eu[0]; weights.len()];
    let mut v = vec![ev[0]; weights.len()];
    // A point and the support-derived center both inherit the rounding
    // of translated coordinates. Decline recognition if that allowance
    // would exceed one part per million of the fitted radius.
    let radial_tol = (2. * input_roundoff).max(TOL * radius);
    if radial_tol > 1e-6 * radius {
        return None;
    }
    let du = TAU / (eu.len() - 1) as f64;
    let dv = PI / (ev.len() - 1) as f64;
    for (i, p) in active() {
        let (x, y, z) = (p[0] - c[0], p[1] - c[1], p[2] - c[2]);
        let rho = x.hypot(y);
        let r = rho.hypot(z);
        if !r.is_finite() || (r - radius).abs() > radial_tol {
            return None;
        }
        u[i] = arc_parameter(y.atan2(x).rem_euclid(TAU), du, &eu);
        v[i] = arc_parameter(rho.atan2(-z), dv, &ev);
    }
    Some((u, v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_uses_full_latitude_and_rejects_partial_or_off_locus_data() {
        let ku = [-2., -2., -2., 0., 0., 1., 1., 4., 4., 5., 5., 5.];
        let kv = [3., 3., 3., 4., 4., 7., 7., 7.];
        let mut points = Vec::new();
        let mut weights = Vec::new();
        for i in 0..24 {
            let a = (i as f64 + 0.25) * TAU / 24.;
            for j in 1..12 {
                let b = j as f64 * PI / 12.;
                points.extend([
                    0.1 + b.sin() * a.cos(),
                    0.2 + b.sin() * a.sin(),
                    0.3 - b.cos(),
                ]);
                weights.push(1.);
            }
        }
        points.extend([1e308; 3]);
        weights.push(0.);
        let (u, v) = sphere_cloud_params(&points, 0., &weights, &ku, &kv).unwrap();
        let angle = |t: f64| 2. * t.atan2(2_f64.sqrt() * (1. - t) + t);
        let decode = |t: f64, edges: &[f64]| {
            let k = edges.windows(2).position(|w| t <= w[1]).unwrap();
            k as f64 * PI / 2. + angle((t - edges[k]) / (edges[k + 1] - edges[k]))
        };
        for i in 0..264 {
            let a = decode(u[i], &[-2., 0., 1., 4., 5.]);
            let b = decode(v[i], &[3., 4., 7.]);
            assert!((a - ((i / 11) as f64 + 0.25) * TAU / 24.).abs() < 1e-13);
            assert!((b - (i % 11 + 1) as f64 * PI / 12.).abs() < 1e-13);
        }
        assert_eq!((u[264], v[264]), (-2., 3.));
        assert!(
            sphere_cloud_params(&points, 0., &weights, &ku, &[0., 0., 0., 1., 1., 1.]).is_none()
        );
        points[0] += 1e-4;
        assert!(sphere_cloud_params(&points, 0., &weights, &ku, &kv).is_none());
        points[0] -= 1e-4;
        weights[..132].fill(0.);
        assert!(sphere_cloud_params(&points, 0., &weights, &ku, &kv).is_none());
    }

    #[test]
    fn grid_preserves_seam_nonuniform_spans_and_collapsed_edge() {
        let ku = [-2., -2., -2., 0., 0., 1., 1., 4., 4., 5., 5., 5.];
        let kv = [3., 3., 7., 7.];
        let mut points = Vec::new();
        for i in 0..=16 {
            let a = 2.9 - i as f64 * PI / 8.;
            for h in [0., 0.4, 1.] {
                points.extend([(1. - h) * a.cos(), (1. - h) * a.sin(), h]);
            }
        }
        let mut w = vec![1.; 51];
        w[0] = 0.;
        points[..3].fill(1e30);
        for sign in [1., -1.] {
            let (u, v) = revolution_params(
                &points,
                &w,
                ([0.; 3], [0., 0., sign]),
                Some((17, 3)),
                2,
                1,
                &ku,
                &kv,
            )
            .unwrap();
            assert_eq!((u[0], u[50], v[0], v[50]), (-2., 5., 3., 7.));
            assert!((v[1] - 4.6).abs() < 1e-13);
            for (i, t) in [-2., 0., 1., 4., 5.].iter().enumerate() {
                assert!((u[12 * i] - t).abs() < 1e-13);
            }
            let s = (PI / 16.).sin() / ((PI / 16.).sin() + (3. * PI / 16.).sin());
            assert!((u[3] - (-2. + 2. * s)).abs() < 1e-13);
        }
        w[0] = 1.;
        assert!(revolution_params(
            &points,
            &w,
            ([0.; 3], [0., 0., 1.]),
            Some((17, 3)),
            2,
            1,
            &ku,
            &kv
        )
        .is_none());
    }

    #[test]
    fn cloud_parabola_crossing_branch_cut() {
        let knots = [0., 0., 0., 1., 1., 1.];
        let mut points = Vec::new();
        for i in 0..101 {
            let t = i as f64 / 100.;
            let a = 2.5 + 1.3 * ((i * 37) % 101) as f64 / 100.;
            let r = 1. + t - 0.6 * t * t;
            points.extend([r * a.cos(), r * a.sin(), t + 0.4 * t * t]);
        }
        let (u, v) = revolution_params(
            &points,
            &[1.; 101],
            ([0.; 3], [0., 0., -1.]),
            None,
            2,
            2,
            &knots,
            &knots,
        )
        .unwrap();
        for (i, (&x, &y)) in u.iter().zip(&v).enumerate() {
            let a = 2. * x.atan2((1. - x) / 0.65_f64.sin() + x / 0.65_f64.tan());
            assert!((a - 1.3 * (1. - ((i * 37) % 101) as f64 / 100.)).abs() < 1e-12);
            assert!((y - (1. - i as f64 / 100.)).abs() < 1e-12);
        }
    }

    #[test]
    fn reject_incompatible_spaces_and_ambiguous_coverage() {
        assert!(breaks(&[0., 0., 0., 0.5, 1., 1., 1.], 2).is_none());
        assert!(circular(
            vec![0., 1., 2., 3., 4., 5.],
            &[0., 1., 2., 3., 4.],
            false,
            false
        )
        .is_none());
        assert!(circular(vec![0., 1., 0.5], &[0., 1.], true, false).is_none());
        assert!(meridian(&[1., 2., 1.], &[0., 1., 2.], &[0., 1.], 1, true).is_none());
    }

    #[test]
    fn ring_meridian_keeps_both_grid_edges() {
        let angles: Vec<_> = (0..=32).map(|i| 2.9 + i as f64 * TAU / 32.).collect();
        let r: Vec<_> = angles.iter().map(|a| 1.1 + 0.3 * a.cos()).collect();
        let z: Vec<_> = angles.iter().map(|a| 0.7 + 0.3 * a.sin()).collect();
        let v = meridian(&r, &z, &[1., 2., 3., 4., 5.], 2, true).unwrap();
        assert_eq!((v[0], v[32]), (1., 5.));
        assert!((v[12] - 2.5).abs() < 1e-13);
    }
}
