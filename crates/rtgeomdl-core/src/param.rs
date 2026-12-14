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
    norm_sq(a).sqrt()
}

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
    dist_sq(a, b).sqrt()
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
    let mut total = 0.0;
    for k in 1..n_pts {
        let a = &points[(k - 1) * dim..k * dim];
        let b = &points[k * dim..(k + 1) * dim];
        let dist = segment_distance(a, b);
        if dist == 0.0 {
            return Err(NurbsError::DuplicatePoints { index: k });
        }
        let step = match method {
            ParamMethod::ChordLength => dist,
            ParamMethod::Centripetal => dist.sqrt(),
            ParamMethod::Uniform => unreachable!(),
        };
        chords.push(step);
        total += step;
    }

    if total == 0.0 || !total.is_finite() {
        return Err(NurbsError::DegenerateData {
            reason: "total chord length is zero or non-finite",
        });
    }

    let mut u = Vec::with_capacity(n_pts);
    u.push(0.0);
    let mut acc = 0.0;
    for &step in &chords[..n - 1] {
        acc += step;
        u.push(acc / total);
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
    let mut total = 0.0;
    for k in 0..n_pts {
        let next = (k + 1) % n_pts;
        let a = &points[k * dim..(k + 1) * dim];
        let b = &points[next * dim..(next + 1) * dim];
        let dist = segment_distance(a, b);
        if dist == 0.0 {
            return Err(NurbsError::DuplicatePoints {
                index: if next == 0 { n_pts - 1 } else { next },
            });
        }
        let step = match method {
            ParamMethod::ChordLength => dist,
            ParamMethod::Centripetal => dist.sqrt(),
            ParamMethod::Uniform => unreachable!(),
        };
        chords.push(step);
        total += step;
    }

    if total == 0.0 || !total.is_finite() {
        return Err(NurbsError::DegenerateData {
            reason: "total closed chord length is zero or non-finite",
        });
    }

    let mut u = Vec::with_capacity(n_pts);
    u.push(0.0);
    let mut acc = 0.0;
    for &step in &chords[..n_pts - 1] {
        acc += step;
        u.push(acc / total);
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
    let mut cds_u = vec![0.0; nu];
    let mut num_u = 0usize;

    for l in 0..nv {
        let mut total = 0.0;
        for (k, cd) in cds_u.iter_mut().enumerate().take(nu).skip(1) {
            let a_off = ((k - 1) * nv + l) * dim;
            let b_off = (k * nv + l) * dim;
            let dist = segment_distance(&points[a_off..a_off + dim], &points[b_off..b_off + dim]);
            let step = match method {
                ParamMethod::ChordLength => dist,
                ParamMethod::Centripetal => dist.sqrt(),
                ParamMethod::Uniform => unreachable!(),
            };
            *cd = step;
            total += step;
        }
        if total == 0.0 {
            continue;
        }
        num_u += 1;
        let mut d = 0.0;
        for k in 1..(nu - 1) {
            d += cds_u[k];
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
        if uk[k] <= uk[k - 1] {
            return Err(NurbsError::DuplicatePoints { index: k });
        }
    }

    let mut vl = vec![0.0; nv];
    let mut cds_v = vec![0.0; nv];
    let mut num_v = 0usize;

    for k in 0..nu {
        let mut total = 0.0;
        for (l, cd) in cds_v.iter_mut().enumerate().take(nv).skip(1) {
            let a_off = (k * nv + (l - 1)) * dim;
            let b_off = (k * nv + l) * dim;
            let dist = segment_distance(&points[a_off..a_off + dim], &points[b_off..b_off + dim]);
            let step = match method {
                ParamMethod::ChordLength => dist,
                ParamMethod::Centripetal => dist.sqrt(),
                ParamMethod::Uniform => unreachable!(),
            };
            *cd = step;
            total += step;
        }
        if total == 0.0 {
            continue;
        }
        num_v += 1;
        let mut d = 0.0;
        for l in 1..(nv - 1) {
            d += cds_v[l];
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
        if vl[l] <= vl[l - 1] {
            return Err(NurbsError::DuplicatePoints { index: l });
        }
    }

    Ok((uk, vl))
}

#[cfg(test)]
mod tests {
    use super::*;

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
