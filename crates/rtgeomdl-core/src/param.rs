use crate::error::NurbsError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParamMethod {
    Uniform,

    ChordLength,

    Centripetal,
}

#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
pub(crate) fn norm_sq(a: &[f64]) -> f64 {
    a.iter().map(|&x| x * x).sum()
}

#[inline]
pub(crate) fn norm(a: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;
    for &x in a {
        let ax = x.abs();
        if !ax.is_finite() {
            return ax;
        }
        if ax > max_abs {
            max_abs = ax;
        }
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for &x in a {
        let s = x / max_abs;
        sum += s * s;
    }
    max_abs * sum.sqrt()
}

#[inline]
pub(crate) fn dist(a: &[f64], b: &[f64]) -> f64 {
    let (scale, scaled_norm, delta_factor) = chord_components(a, b);
    let length = scale * scaled_norm;
    if delta_factor == 1.0 {
        length
    } else {
        2.0 * length
    }
}

// The chord is scale * scaled_norm / delta_factor. Keep these factors
// separate for powers of the length and for unit directions.
#[inline]
pub(crate) fn chord_components(a: &[f64], b: &[f64]) -> (f64, f64, f64) {
    let mut max_abs = 0.0_f64;
    let mut overflow = false;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d.is_nan() {
            return (f64::NAN, 1.0, 1.0);
        }
        if d.is_infinite() {
            overflow = true;
            break;
        }
        if d > max_abs {
            max_abs = d;
        }
    }
    if !overflow {
        if max_abs == 0.0 {
            return (0.0, 1.0, 1.0);
        }
        let mut sum = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let s = (x - y) / max_abs;
            sum += s * s;
        }
        return (max_abs, sum.sqrt(), 1.0);
    }
    let (scale, scaled_norm) = half_dist_components(a, b);
    (scale, scaled_norm, 0.5)
}

#[inline]
pub(crate) fn half_dist(a: &[f64], b: &[f64]) -> f64 {
    let (scale, scaled_norm) = half_dist_components(a, b);
    scale * scaled_norm
}

#[inline]
fn half_dist_components(a: &[f64], b: &[f64]) -> (f64, f64) {
    let mut half_max = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dh = (0.5 * x - 0.5 * y).abs();
        if !dh.is_finite() {
            return (dh, 1.0);
        }
        if dh > half_max {
            half_max = dh;
        }
    }
    if half_max == 0.0 {
        return (0.0, 1.0);
    }
    let mut sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let s = (0.5 * x - 0.5 * y) / half_max;
        sum += s * s;
    }
    (half_max, sum.sqrt())
}

#[inline]
pub(crate) fn safe_unit_vec(v: &[f64], out: &mut [f64]) -> Option<f64> {
    let mut max_abs = 0.0_f64;
    for &x in v {
        let ax = x.abs();
        if !ax.is_finite() {
            return None;
        }
        if ax > max_abs {
            max_abs = ax;
        }
    }
    if max_abs == 0.0 {
        return None;
    }
    let mut sum = 0.0_f64;
    for (&x, dst) in v.iter().zip(out.iter_mut()) {
        let s = x / max_abs;
        *dst = s;
        sum += s * s;
    }
    let scaled_norm = sum.sqrt();
    if scaled_norm == 0.0 || !scaled_norm.is_finite() {
        return None;
    }
    for dst in out.iter_mut().take(v.len()) {
        *dst /= scaled_norm;
    }
    Some(max_abs * scaled_norm)
}

#[inline]
pub(crate) fn safe_midpoint(a: f64, b: f64) -> f64 {
    let sum = a + b;
    if sum.is_finite() {
        0.5 * sum
    } else {
        0.5 * a + 0.5 * b
    }
}

#[cfg(test)]
#[inline]
pub(crate) fn dist_sq(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

#[inline]
fn segment_distance(a: &[f64], b: &[f64]) -> f64 {
    dist(a, b)
}

fn parameterization_step(a: &[f64], b: &[f64], method: ParamMethod) -> f64 {
    match method {
        ParamMethod::ChordLength => segment_distance(a, b),
        ParamMethod::Centripetal => {
            let (scale, scaled_norm, delta_factor) = chord_components(a, b);
            centripetal_step(scale, scaled_norm, delta_factor)
        }
        ParamMethod::Uniform => unreachable!(),
    }
}

#[inline]
pub(crate) fn centripetal_step(scale: f64, scaled_norm: f64, delta_factor: f64) -> f64 {
    let length = scale * scaled_norm;
    if delta_factor == 1.0 && length.is_normal() {
        length.sqrt()
    } else {
        // Take the square roots before rounding the full chord length.
        scale.sqrt() * (scaled_norm / delta_factor).sqrt()
    }
}

fn normalize_chords_and_total(chords: &mut [f64]) -> f64 {
    let mut max_c = 0.0_f64;
    for &c in chords.iter() {
        if !c.is_finite() {
            return f64::NAN;
        }
        if c > max_c {
            max_c = c;
        }
    }
    if max_c == 0.0 {
        return 0.0;
    }
    let mut total = 0.0_f64;
    for c in chords.iter_mut() {
        *c /= max_c;
        total += *c;
    }
    total
}

#[inline]
pub(crate) fn validate_points_buffer(
    points: &[f64],
    dim: usize,
    min_pts: usize,
) -> Result<usize, NurbsError> {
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
    for (index, &value) in points.iter().enumerate() {
        if !value.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "points",
                index,
                value,
            });
        }
    }
    let n_pts = points.len() / dim;
    if n_pts < min_pts {
        return Err(NurbsError::DegenerateData {
            reason: "insufficient data points",
        });
    }
    Ok(n_pts)
}

pub(crate) fn validate_params_strict(params: &[f64], expected: usize) -> Result<(), NurbsError> {
    if params.len() != expected {
        return Err(NurbsError::OutputBufferMismatch {
            expected,
            actual: params.len(),
        });
    }
    for (idx, &u) in params.iter().enumerate() {
        if !u.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "params",
                index: idx,
                value: u,
            });
        }
        if idx > 0 && u <= params[idx - 1] {
            return Err(NurbsError::InvalidParameters {
                reason: "parameters must be strictly increasing",
            });
        }
    }
    Ok(())
}

pub(crate) fn validate_params_nondecreasing(
    params: &[f64],
    expected: usize,
) -> Result<(), NurbsError> {
    if params.len() != expected {
        return Err(NurbsError::OutputBufferMismatch {
            expected,
            actual: params.len(),
        });
    }
    for (idx, &u) in params.iter().enumerate() {
        if !u.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "params",
                index: idx,
                value: u,
            });
        }
        if idx > 0 && u < params[idx - 1] {
            return Err(NurbsError::InvalidParameters {
                reason: "parameters must be non-decreasing",
            });
        }
    }
    Ok(())
}

pub fn deduplicate_consecutive_points(
    points: &[f64],
    dim: usize,
    tol: f64,
) -> Result<Vec<f64>, NurbsError> {
    if !tol.is_finite() || tol < 0.0 {
        return Err(NurbsError::InvalidParameters {
            reason: "tolerance must be finite and non-negative",
        });
    }
    let n_pts = validate_points_buffer(points, dim, 1)?;
    let mut out = Vec::with_capacity(points.len());
    out.extend_from_slice(&points[..dim]);

    let mut prev_start = 0usize;
    for k in 1..n_pts {
        let cur_start = k * dim;
        let dist = segment_distance(
            &points[prev_start..prev_start + dim],
            &points[cur_start..cur_start + dim],
        );
        if dist > tol {
            out.extend_from_slice(&points[cur_start..cur_start + dim]);
            prev_start = cur_start;
        }
    }
    Ok(out)
}

pub fn parameterize_points(
    points: &[f64],
    dim: usize,
    method: ParamMethod,
) -> Result<Vec<f64>, NurbsError> {
    let n_pts = validate_points_buffer(points, dim, 2)?;
    let n = n_pts - 1;

    if method == ParamMethod::Uniform {
        let mut u = Vec::with_capacity(n_pts);
        for k in 0..n_pts {
            u.push(k as f64 / n as f64);
        }
        u[n] = 1.0;
        return Ok(u);
    }

    let mut chords = Vec::with_capacity(n);
    let mut use_half = false;
    for k in 1..n_pts {
        let a = &points[(k - 1) * dim..k * dim];
        let b = &points[k * dim..(k + 1) * dim];
        let step = parameterization_step(a, b, method);
        if step == 0.0 {
            return Err(NurbsError::DuplicatePoints { index: k });
        }
        if !step.is_finite() {
            use_half = true;
            break;
        }
        chords.push(step);
    }
    if use_half {
        chords.clear();
        for k in 1..n_pts {
            let a = &points[(k - 1) * dim..k * dim];
            let b = &points[k * dim..(k + 1) * dim];
            let d = half_dist(a, b);
            if d == 0.0 {
                return Err(NurbsError::DuplicatePoints { index: k });
            }
            chords.push(d);
        }
    }

    let total = normalize_chords_and_total(&mut chords);
    if total == 0.0 || !total.is_finite() {
        return Err(NurbsError::DegenerateData {
            reason: "total chord length is zero or non-finite",
        });
    }

    let mut u = Vec::with_capacity(n_pts);
    u.push(0.0);
    let mut acc = 0.0;
    for (idx, &step) in chords[..n - 1].iter().enumerate() {
        acc += step;
        let uk = acc / total;
        if !uk.is_finite() || uk <= u[idx] || uk >= 1.0 {
            return Err(NurbsError::DuplicatePoints { index: idx + 1 });
        }
        u.push(uk);
    }
    u.push(1.0);
    Ok(u)
}

pub fn parameterize_closed_points(
    points: &[f64],
    dim: usize,
    method: ParamMethod,
) -> Result<Vec<f64>, NurbsError> {
    let n_pts = validate_points_buffer(points, dim, 3)?;

    if method == ParamMethod::Uniform {
        return Ok((0..n_pts).map(|k| k as f64 / n_pts as f64).collect());
    }

    let mut chords = Vec::with_capacity(n_pts);
    let mut use_half = false;
    for k in 0..n_pts {
        let next = (k + 1) % n_pts;
        let a = &points[k * dim..(k + 1) * dim];
        let b = &points[next * dim..(next + 1) * dim];
        let step = parameterization_step(a, b, method);
        if step == 0.0 {
            return Err(NurbsError::DuplicatePoints {
                index: if next == 0 { n_pts - 1 } else { next },
            });
        }
        if !step.is_finite() {
            use_half = true;
            break;
        }
        chords.push(step);
    }
    if use_half {
        chords.clear();
        for k in 0..n_pts {
            let next = (k + 1) % n_pts;
            let a = &points[k * dim..(k + 1) * dim];
            let b = &points[next * dim..(next + 1) * dim];
            let d = half_dist(a, b);
            if d == 0.0 {
                return Err(NurbsError::DuplicatePoints {
                    index: if next == 0 { n_pts - 1 } else { next },
                });
            }
            chords.push(d);
        }
    }

    let total = normalize_chords_and_total(&mut chords);
    if total == 0.0 || !total.is_finite() {
        return Err(NurbsError::DegenerateData {
            reason: "total closed chord length is zero or non-finite",
        });
    }

    let mut u = Vec::with_capacity(n_pts);
    u.push(0.0);
    let mut acc = 0.0;
    for (idx, &step) in chords[..n_pts - 1].iter().enumerate() {
        acc += step;
        let uk = acc / total;
        if !uk.is_finite() || uk <= u[idx] || uk >= 1.0 {
            return Err(NurbsError::DuplicatePoints { index: idx + 1 });
        }
        u.push(uk);
    }
    Ok(u)
}

pub fn parameterize_grid(
    points: &[f64],
    nu: usize,
    nv: usize,
    dim: usize,
    method: ParamMethod,
) -> Result<(Vec<f64>, Vec<f64>), NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if nu < 2 || nv < 2 {
        return Err(NurbsError::DegenerateData {
            reason: "surface grid requires at least 2x2 points",
        });
    }
    let expected =
        nu.checked_mul(nv)
            .and_then(|n| n.checked_mul(dim))
            .ok_or(NurbsError::DegenerateData {
                reason: "surface grid dimensions overflow",
            })?;
    if points.len() != expected {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: points.len(),
        });
    }
    for (index, &value) in points.iter().enumerate() {
        if !value.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "points",
                index,
                value,
            });
        }
    }

    if method == ParamMethod::Uniform {
        let mut uk: Vec<f64> = (0..nu).map(|k| k as f64 / (nu - 1) as f64).collect();
        let mut vl: Vec<f64> = (0..nv).map(|l| l as f64 / (nv - 1) as f64).collect();
        uk[nu - 1] = 1.0;
        vl[nv - 1] = 1.0;
        return Ok((uk, vl));
    }

    let mut uk = vec![0.0; nu];
    let mut cds_u = vec![0.0; nu - 1];
    let mut num_u = 0usize;

    for l in 0..nv {
        let mut use_half = false;
        for (k, cd) in cds_u.iter_mut().enumerate() {
            let a_off = (k * nv + l) * dim;
            let b_off = ((k + 1) * nv + l) * dim;
            let step = parameterization_step(
                &points[a_off..a_off + dim],
                &points[b_off..b_off + dim],
                method,
            );
            if !step.is_finite() {
                use_half = true;
                break;
            }
            *cd = step;
        }
        if use_half {
            for (k, cd) in cds_u.iter_mut().enumerate() {
                let a_off = (k * nv + l) * dim;
                let b_off = ((k + 1) * nv + l) * dim;
                *cd = half_dist(&points[a_off..a_off + dim], &points[b_off..b_off + dim]);
            }
        }
        let total = normalize_chords_and_total(&mut cds_u);
        if total == 0.0 || !total.is_finite() {
            continue;
        }
        num_u += 1;
        let mut d = 0.0;
        for k in 1..(nu - 1) {
            d += cds_u[k - 1];
            uk[k] += d / total;
        }
    }

    if num_u == 0 {
        return Err(NurbsError::DegenerateData {
            reason: "all u-direction columns have zero chord length",
        });
    }
    let inv_num_u = 1.0 / num_u as f64;
    for val in uk.iter_mut().take(nu - 1).skip(1) {
        *val *= inv_num_u;
    }
    uk[0] = 0.0;
    uk[nu - 1] = 1.0;

    for k in 1..nu {
        if !uk[k].is_finite() || uk[k] <= uk[k - 1] {
            return Err(NurbsError::DuplicatePoints { index: k });
        }
    }

    let mut vl = vec![0.0; nv];
    let mut cds_v = vec![0.0; nv - 1];
    let mut num_v = 0usize;

    for k in 0..nu {
        let mut use_half = false;
        for (l, cd) in cds_v.iter_mut().enumerate() {
            let a_off = (k * nv + l) * dim;
            let b_off = (k * nv + l + 1) * dim;
            let step = parameterization_step(
                &points[a_off..a_off + dim],
                &points[b_off..b_off + dim],
                method,
            );
            if !step.is_finite() {
                use_half = true;
                break;
            }
            *cd = step;
        }
        if use_half {
            for (l, cd) in cds_v.iter_mut().enumerate() {
                let a_off = (k * nv + l) * dim;
                let b_off = (k * nv + l + 1) * dim;
                *cd = half_dist(&points[a_off..a_off + dim], &points[b_off..b_off + dim]);
            }
        }
        let total = normalize_chords_and_total(&mut cds_v);
        if total == 0.0 || !total.is_finite() {
            continue;
        }
        num_v += 1;
        let mut d = 0.0;
        for l in 1..(nv - 1) {
            d += cds_v[l - 1];
            vl[l] += d / total;
        }
    }

    if num_v == 0 {
        return Err(NurbsError::DegenerateData {
            reason: "all v-direction rows have zero chord length",
        });
    }
    let inv_num_v = 1.0 / num_v as f64;
    for val in vl.iter_mut().take(nv - 1).skip(1) {
        *val *= inv_num_v;
    }
    vl[0] = 0.0;
    vl[nv - 1] = 1.0;

    for l in 1..nv {
        if !vl[l].is_finite() || vl[l] <= vl[l - 1] {
            return Err(NurbsError::DuplicatePoints { index: l });
        }
    }

    Ok((uk, vl))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_195_multiaxis_subnormal_chords() {
        let delta = f64::from_bits(1);
        let h = 1e308_f64;
        let method = ParamMethod::Centripetal;
        let root_two = 2.0_f64.sqrt();
        let mixed = [0.0, 0.0, delta, delta, -h, -h, h, h];
        let params = parameterize_points(&mixed, 2, method).unwrap();
        assert_eq!(params.len(), 4);
        assert_eq!((params[0], params[3]), (0.0, 1.0));
        // Each nonzero change is parallel to (1,1), so the common
        // factor 2^(1/4) cancels from the normalized centripetal steps.
        let first = (delta.sqrt() / h.sqrt()) / (1.0 + root_two);
        assert!(params[1] > 0.0);
        assert!((params[1] - first).abs() <= 2.0 * delta, "{params:?}");
        assert!((params[2] - 1.0 / (1.0 + root_two)).abs() <= 4.0 * f64::EPSILON);

        let tiny = [0.0, 0.0, delta, delta, 2.0 * delta, delta];
        let params = parameterize_points(&tiny, 2, method).unwrap();
        let fourth_root_two = root_two.sqrt();
        let first = fourth_root_two / (1.0 + fourth_root_two);
        assert_eq!(params.len(), 3);
        assert_eq!((params[0], params[2]), (0.0, 1.0));
        assert!(
            (params[1] - first).abs() <= 4.0 * f64::EPSILON,
            "{params:?}"
        );
    }

    #[test]
    fn validation_195_centripetal_chord_with_overflowing_half_norm() {
        let h = 1.0e308;
        let points = [-h, -h, -h, -h, h, h, h, h, 0.0, 0.0, 0.0, 0.0];
        let params = parameterize_points(&points, 4, ParamMethod::Centripetal).unwrap();
        // The chords are 4h and 2h, so the first step is sqrt(2) times the second.
        let expected = 2.0_f64.sqrt() / (1.0 + 2.0_f64.sqrt());
        assert_eq!(params.len(), 3);
        assert_eq!((params[0], params[2]), (0.0, 1.0));
        assert!((params[1] - expected).abs() <= 4.0 * f64::EPSILON);
    }

    #[test]
    fn validation_195_centripetal_mixed_chords() {
        let tiny = f64::from_bits(1);
        let large = 1e308_f64;
        let points = [0.0, tiny, -large, large];
        let params = parameterize_points(&points, 1, ParamMethod::Centripetal).unwrap();
        let root_two = 2.0_f64.sqrt();
        // Chord square roots are sqrt(tiny), 1e154 and sqrt(2)*1e154.
        // The tiny correction to the two large chords rounds away.
        let expected = (tiny.sqrt() / 1e154) / (1.0 + root_two);
        assert_eq!(params.len(), 4);
        assert_eq!(params[0], 0.0);
        assert_eq!(params[3], 1.0);
        assert!(expected > 0.0 && params[1] > 0.0);
        assert!((params[1] - expected).abs() <= 2.0 * tiny, "{params:?}");
        assert!((params[2] - 1.0 / (1.0 + root_two)).abs() <= 4.0 * f64::EPSILON);

        let closed = parameterize_closed_points(&points, 1, ParamMethod::Centripetal).unwrap();
        assert_eq!(closed.len(), 4);
        assert_eq!(closed[0], 0.0);
        let closed_expected = (tiny.sqrt() / 1e154) / (2.0 + root_two);
        assert!(closed[1] > 0.0);
        assert!(
            (closed[1] - closed_expected).abs() <= 2.0 * tiny,
            "{closed:?}"
        );
        assert!((closed[2] - 1.0 / (2.0 + root_two)).abs() <= 4.0 * f64::EPSILON);
        assert!((closed[3] - (1.0 + root_two) / (2.0 + root_two)).abs() <= 4.0 * f64::EPSILON);

        let grid = points.map(|x| [x, 0.0, x, 1.0]).concat();
        let (u, v) = parameterize_grid(&grid, 4, 2, 2, ParamMethod::Centripetal).unwrap();
        assert_eq!(u.len(), 4);
        assert_eq!((u[0], u[3]), (0.0, 1.0));
        assert!(u[1] > 0.0);
        assert!((u[1] - expected).abs() <= 2.0 * tiny, "{u:?}");
        assert!((u[2] - 1.0 / (1.0 + root_two)).abs() <= 4.0 * f64::EPSILON);
        assert_eq!(v, [0.0, 1.0]);

        // For chord-length weighting the first normalized gap rounds to zero.
        assert!(matches!(
            parameterize_points(&points, 1, ParamMethod::ChordLength),
            Err(NurbsError::DuplicatePoints { index: 1 })
        ));
    }

    #[test]
    fn test_parameterize_points_example_9_1_and_collinear() {
        let q = [0.0, 0.0, 3.0, 4.0, -1.0, 4.0, -4.0, 0.0, -4.0, -3.0];
        let u = parameterize_points(&q, 2, ParamMethod::ChordLength).unwrap();
        let expected = [0.0, 5.0 / 17.0, 9.0 / 17.0, 14.0 / 17.0, 1.0];
        for (a, b) in u.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-15);
        }

        let line = [0.0, 0.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0, 8.0, 8.0];
        for method in [
            ParamMethod::Uniform,
            ParamMethod::ChordLength,
            ParamMethod::Centripetal,
        ] {
            let ul = parameterize_points(&line, 2, method).unwrap();
            for (k, &uk) in ul.iter().enumerate() {
                assert!((uk - k as f64 / 4.0).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn test_duplicate_points_rejection_and_dedup() {
        let pts = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 0.0];
        assert!(matches!(
            parameterize_points(&pts, 2, ParamMethod::ChordLength),
            Err(NurbsError::DuplicatePoints { index: 2 })
        ));
        let clean = deduplicate_consecutive_points(&pts, 2, 1e-12).unwrap();
        assert_eq!(clean, vec![0.0, 0.0, 1.0, 0.0, 2.0, 0.0]);
        let u = parameterize_points(&clean, 2, ParamMethod::ChordLength).unwrap();
        assert_eq!(u, vec![0.0, 0.5, 1.0]);
    }

    #[test]
    fn test_parameterize_closed_points() {
        let sq = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
        for method in [
            ParamMethod::Uniform,
            ParamMethod::ChordLength,
            ParamMethod::Centripetal,
        ] {
            let u = parameterize_closed_points(&sq, 2, method).unwrap();
            assert_eq!(u.len(), 4);
            for (k, &uk) in u.iter().enumerate() {
                assert!((uk - k as f64 * 0.25).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn test_parameterize_grid_collapsed_pole_row_hand_computed() {
        let grid = [
            0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 1.0, 0.0,
            1.0, 3.0, 0.0, 1.0, 4.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 4.0, 0.0, 0.0, 6.0,
            0.0, 0.0,
        ];
        let (uk, vl) = parameterize_grid(&grid, 3, 4, 3, ParamMethod::ChordLength).unwrap();

        let expected_v = [0.0, 7.0 / 24.0, 17.0 / 24.0, 1.0];
        for (a, b) in vl.iter().zip(expected_v.iter()) {
            assert!((a - b).abs() < 1e-14, "v mismatch: {a} vs {b}");
        }

        let u1_col2 = 10.0_f64.sqrt() / (10.0_f64.sqrt() + 2.0_f64.sqrt());
        let u1_col3 = 17.0_f64.sqrt() / (17.0_f64.sqrt() + 5.0_f64.sqrt());
        let expected_u1 = 0.25 * (0.5 + 0.5 + u1_col2 + u1_col3);
        assert_eq!(uk[0], 0.0);
        assert!((uk[1] - expected_u1).abs() < 1e-14);
        assert_eq!(uk[2], 1.0);
    }

    #[test]
    fn test_parameterize_grid_all_degenerate_errors() {
        let all_same = vec![1.0; 2 * 2 * 3];
        assert!(matches!(
            parameterize_grid(&all_same, 2, 2, 3, ParamMethod::ChordLength),
            Err(NurbsError::DegenerateData { .. })
        ));
    }
}
