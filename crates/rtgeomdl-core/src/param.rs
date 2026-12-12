//! Curve and surface-grid data parameterization methods.
//!
//! Independently implemented from *The NURBS Book* (Piegl & Tiller, 2nd ed., Chapter 9):
//! - Eq. 9.4–9.6: Uniform, chord-length, and centripetal curve parameterization ([`parameterize_points`])
//! - Closed/periodic curve parameterization ([`parameterize_closed_points`])
//! - Algorithm A9.3 (`SurfMeshParams`, p.377, Eq. 9.31): Surface grid parameterization
//!   with proper `1 / num` averaging over non-degenerate rows/columns ([`parameterize_grid`])

use crate::error::NurbsError;

/// Parameterization method for ordered point sequences and surface grids.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParamMethod {
    /// Equally spaced parameters (Eq. 9.4).
    Uniform,
    /// Cumulative Euclidean chord-length parameterization (Eq. 9.5; textbook default for A9.3).
    ChordLength,
    /// Cumulative square-root chord-length (centripetal) parameterization (Eq. 9.6; Lee 1989).
    Centripetal,
}

#[inline]
fn segment_distance(a: &[f64], b: &[f64]) -> f64 {
    let mut sum_sq = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = y - x;
        sum_sq += d * d;
    }
    sum_sq.sqrt()
}

#[inline]
fn validate_points_buffer(points: &[f64], dim: usize, min_pts: usize) -> Result<usize, NurbsError> {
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
            reason: "at least 2 data points are required",
        });
    }
    Ok(n_pts)
}

/// Removes consecutive points whose Euclidean distance is `<= tol`.
///
/// Always keeps the first point; returns a flat row-major `Vec<f64>` of length `kept * dim`.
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

/// Computes normalized curve parameters `u_bar` in `[0.0, 1.0]` for an ordered sequence of
/// `D`-dimensional points (*The NURBS Book*, Eq. 9.4–9.6).
///
/// Rejects consecutive coincident points with [`NurbsError::DuplicatePoints`]. Use
/// [`deduplicate_consecutive_points`] beforehand if duplicate removal is desired.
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

/// Computes periodic curve parameters in `[0.0, 1.0)` for `n_pts >= 3` unique closed-loop points,
/// including the closing chord from the last point back to the first point.
///
/// Returns `n_pts` strictly increasing parameters starting at `0.0` (with implied period `1.0`).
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

/// Computes averaged `(u_params, v_params)` for an `(nu, nv)` grid of `D`-dimensional points
/// stored in flat row-major layout `(k * nv + l) * dim`.
///
/// Implements *The NURBS Book*, Algorithm A9.3 (`SurfMeshParams`, p.377, Eq. 9.31).
///
/// Degenerate (zero-length / collapsed pole) columns or rows are skipped and excluded from the
/// averaging divisor `num`, matching the printed textbook algorithm (unlike `geomdl`, which raises
/// `ZeroDivisionError`). Returns an error only if *all* columns (`num_u == 0`) or *all* rows
/// (`num_v == 0`) are degenerate, or if consecutive averaged parameters coincide.
///
/// *Note:* Printed Algorithm A9.3 uses [`ParamMethod::ChordLength`]; [`ParamMethod::Centripetal`]
/// and [`ParamMethod::Uniform`] are supported as extensions.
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
    let expected = nu
        .checked_mul(nv)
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

    // Pass 1: u-direction (average over non-degenerate columns l = 0..nv)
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

    // Pass 2: v-direction (average over non-degenerate rows k = 0..nu)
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
        // Piegl & Tiller Ex. 9.1: Q = (0,0),(3,4),(-1,4),(-4,0),(-4,-3)
        // Chords = 5, 4, 5, 3 -> total = 17 -> u_bar = {0, 5/17, 9/17, 14/17, 1}
        let q = [0.0, 0.0, 3.0, 4.0, -1.0, 4.0, -4.0, 0.0, -4.0, -3.0];
        let u = parameterize_points(&q, 2, ParamMethod::ChordLength).unwrap();
        let expected = [0.0, 5.0 / 17.0, 9.0 / 17.0, 14.0 / 17.0, 1.0];
        for (a, b) in u.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-15);
        }

        // Collinear equispaced points yield exact uniform parameters for both chord & centripetal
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
        // Unit square: 4 equal chords -> [0.0, 0.25, 0.5, 0.75]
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
        // 3 x 4 grid (nu = 3, nv = 4, dim = 3) with row k = 0 collapsed to a north pole (0, 0, 2)
        // Row k = 0: (0,0,2), (0,0,2), (0,0,2), (0,0,2)  -> v-chord length = 0 (SKIPPED! num_v = 2)
        // Row k = 1: (0,0,1), (1,0,1), (3,0,1), (4,0,1)  -> v-chords 1, 2, 1 (total 4) -> v = [0, 0.25, 0.75, 1]
        // Row k = 2: (0,0,0), (2,0,0), (4,0,0), (6,0,0)  -> v-chords 2, 2, 2 (total 6) -> v = [0, 1/3, 2/3, 1]
        // Average over num_v = 2 non-degenerate rows:
        //   vl[1] = 0.5 * (0.25 + 1/3) = 7/24
        //   vl[2] = 0.5 * (0.75 + 2/3) = 17/24
        //
        // Columns (all 4 non-degenerate, num_u = 4):
        //   l = 0: (0,0,2)->(0,0,1)->(0,0,0): d1=1, d2=1 -> u1 = 0.5
        //   l = 1: (0,0,2)->(1,0,1)->(2,0,0): d1=sqrt(2), d2=sqrt(2) -> u1 = 0.5
        //   l = 2: (0,0,2)->(3,0,1)->(4,0,0): d1=sqrt(10), d2=sqrt(2) -> u1 = sqrt(10)/(sqrt(10)+sqrt(2))
        //   l = 3: (0,0,2)->(4,0,1)->(6,0,0): d1=sqrt(17), d2=sqrt(5) -> u1 = sqrt(17)/(sqrt(17)+sqrt(5))
        let grid = [
            // k = 0 (collapsed pole row)
            0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0,
            // k = 1
            0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 3.0, 0.0, 1.0, 4.0, 0.0, 1.0,
            // k = 2
            0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 4.0, 0.0, 0.0, 6.0, 0.0, 0.0,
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
