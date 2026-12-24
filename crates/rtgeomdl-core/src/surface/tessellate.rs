use super::{NurbsSurface, TriangleMesh};
use crate::basis::Side;
use crate::error::NurbsError;
use crate::knot::unique_knots_and_mults;
use crate::param::{norm, safe_midpoint, safe_unit_vec};
use std::ops::Range;

const DEGENERATE_AREA_REL: f64 = 1e-14;
const DEGENERATE_ANGLE_SIN: f64 = 1e-12;
const MAX_TESSELLATION_VERTS: usize = 16_777_216;

fn tri_nondegenerate_3d(a: &[f64], b: &[f64], c: &[f64], bbox_diag: f64) -> bool {
    if !bbox_diag.is_finite() || bbox_diag <= 0.0 {
        return false;
    }
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let mut u_ab = [0.0_f64; 3];
    let mut u_ac = [0.0_f64; 3];
    let Some(ab_len) = safe_unit_vec(&ab, &mut u_ab) else {
        return false;
    };
    let Some(ac_len) = safe_unit_vec(&ac, &mut u_ac) else {
        return false;
    };
    let cross_u = [
        u_ab[1] * u_ac[2] - u_ab[2] * u_ac[1],
        u_ab[2] * u_ac[0] - u_ab[0] * u_ac[2],
        u_ab[0] * u_ac[1] - u_ab[1] * u_ac[0],
    ];
    let sin_theta = norm(&cross_u);
    if !sin_theta.is_finite() || sin_theta <= DEGENERATE_ANGLE_SIN {
        return false;
    }
    let rel_area = (ab_len / bbox_diag) * (ac_len / bbox_diag) * sin_theta;
    rel_area.is_finite() && rel_area > DEGENERATE_AREA_REL
}

fn vertices_bbox_diag<'a>(vertices: impl Iterator<Item = &'a [f64]>) -> f64 {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for p in vertices {
        for d in 0..3 {
            if p[d] < min[d] {
                min[d] = p[d];
            }
            if p[d] > max[d] {
                max[d] = p[d];
            }
        }
    }
    let dx = max[0] - min[0];
    let dy = max[1] - min[1];
    let dz = max[2] - min[2];
    if dx.is_finite() && dy.is_finite() && dz.is_finite() {
        norm(&[dx, dy, dz])
    } else {
        2.0 * norm(&[
            0.5 * max[0] - 0.5 * min[0],
            0.5 * max[1] - 0.5 * min[1],
            0.5 * max[2] - 0.5 * min[2],
        ])
    }
}

fn validate_grid_counts(nu: usize, nv: usize) -> Result<(usize, usize, usize), NurbsError> {
    if nu < 2 || nv < 2 {
        return Err(NurbsError::InvalidParameters {
            reason: "tessellation grid requires nu >= 2 and nv >= 2",
        });
    }
    let n_verts = nu.checked_mul(nv).ok_or(NurbsError::InvalidRange {
        reason: "tessellation vertex count overflows usize",
    })?;
    if n_verts > u32::MAX as usize || n_verts > MAX_TESSELLATION_VERTS {
        return Err(NurbsError::InvalidRange {
            reason: "tessellation vertex count exceeds supported limit",
        });
    }
    let uv_len = n_verts.checked_mul(2).ok_or(NurbsError::InvalidRange {
        reason: "tessellation UV buffer size overflows usize",
    })?;
    let _vert_len = n_verts.checked_mul(3).ok_or(NurbsError::InvalidRange {
        reason: "tessellation vertex buffer size overflows usize",
    })?;
    let face_idx_len = (nu - 1)
        .checked_mul(nv - 1)
        .and_then(|quads| quads.checked_mul(6))
        .ok_or(NurbsError::InvalidRange {
            reason: "tessellation face buffer size overflows usize",
        })?;
    Ok((n_verts, uv_len, face_idx_len))
}

fn dist_midpoint(p0: &[f64], p1: &[f64], mid: &[f64]) -> f64 {
    let diff = [
        mid[0] - safe_midpoint(p0[0], p1[0]),
        mid[1] - safe_midpoint(p0[1], p1[1]),
        mid[2] - safe_midpoint(p0[2], p1[2]),
    ];
    norm(&diff)
}

fn dist_quad_center(p00: &[f64], p01: &[f64], p10: &[f64], p11: &[f64], mid: &[f64]) -> f64 {
    let diff = [
        mid[0] - safe_midpoint(safe_midpoint(p00[0], p01[0]), safe_midpoint(p10[0], p11[0])),
        mid[1] - safe_midpoint(safe_midpoint(p00[1], p01[1]), safe_midpoint(p10[1], p11[1])),
        mid[2] - safe_midpoint(safe_midpoint(p00[2], p01[2]), safe_midpoint(p10[2], p11[2])),
    ];
    norm(&diff)
}

// Displacement between the bilinear center and the emitted diagonal midpoint.
// Exact for the bilinear corner interpolant even if the UV center rounds to an edge.
fn bilinear_diagonal_error(p00: &[f64], p01: &[f64], p10: &[f64], p11: &[f64]) -> f64 {
    let delta = std::array::from_fn::<_, 3, _>(|d| {
        let a = p01[d] - p00[d];
        let b = p11[d] - p10[d];
        if a.is_finite() && b.is_finite() {
            0.25 * a - 0.25 * b
        } else {
            (0.25 * p01[d] - 0.25 * p00[d]) - (0.25 * p11[d] - 0.25 * p10[d])
        }
    });
    norm(&delta)
}

fn linspace_domain(start: f64, end: f64, count: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(count);
    let denom = (count - 1) as f64;
    let span = end - start;
    let span_finite = span.is_finite();
    for i in 0..count {
        if i == 0 {
            out.push(start);
        } else if i + 1 == count {
            out.push(end);
        } else {
            let t = i as f64 / denom;
            if span_finite {
                out.push(start + span * t);
            } else {
                out.push((1.0 - t) * start + t * end);
            }
        }
    }
    out
}

fn initial_span_grid(
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Result<Vec<f64>, NurbsError> {
    let u_min = knots[degree];
    let u_max = knots[num_ctrlpts];
    let base: Vec<f64> = unique_knots_and_mults(knots)?
        .into_iter()
        .map(|(k, _)| k)
        .filter(|&k| k >= u_min && k <= u_max)
        .collect();

    let mut out = Vec::with_capacity(base.len() * 2);
    for w in base.windows(2) {
        out.push(w[0]);
        let mid = safe_midpoint(w[0], w[1]);
        if w[0] < mid && mid < w[1] {
            out.push(mid);
        }
    }
    out.push(u_max);
    Ok(out)
}

// A full break has two vertices at the same parameter, ordered left then right.
// No cell spans the zero-width interval between those vertices.
fn add_breaks(
    grid: Vec<f64>,
    knots: &[f64],
    degree: usize,
    n: usize,
) -> Result<Vec<f64>, NurbsError> {
    let mut rest = grid.as_slice();
    let mut out = Vec::new();
    for (k, mult) in unique_knots_and_mults(knots)? {
        if mult <= degree || k <= knots[degree] || k >= knots[n] {
            continue;
        }
        let i = rest.partition_point(|&t| t < k);
        out.extend_from_slice(&rest[..i]);
        out.extend([k, k]);
        rest = &rest[rest.partition_point(|&t| t <= k)..];
    }
    if out.is_empty() {
        return Ok(grid);
    }
    out.extend_from_slice(rest);
    Ok(out)
}

fn grid_sides(grid: &[f64], knots: &[f64], degree: usize, n: usize) -> Vec<Side> {
    grid.iter()
        .enumerate()
        .map(|(i, t)| {
            if grid.get(i + 1) == Some(t) && *t > knots[degree] && *t < knots[n] {
                let first = knots.partition_point(|k| k < t);
                if knots.get(first + degree) == Some(t) {
                    return Side::Left;
                }
            }
            Side::Right
        })
        .collect()
}

fn patch_ranges(sides: &[Side]) -> Vec<Range<usize>> {
    let mut start = 0;
    let mut ranges = Vec::new();
    for (i, side) in sides.iter().enumerate() {
        if *side == Side::Left {
            ranges.push(start..i + 1);
            start = i + 1;
        }
    }
    ranges.push(start..sides.len());
    ranges
}

impl NurbsSurface {
    fn eval_tessellation_grid(
        &self,
        us: &[f64],
        vs: &[f64],
        sides_u: &[Side],
        sides_v: &[Side],
    ) -> Result<Vec<f64>, NurbsError> {
        let mut grid = self.eval_grid(us, vs)?;
        if sides_u.contains(&Side::Left) || sides_v.contains(&Side::Left) {
            let mut scratch = self.new_ders_scratch(0)?;
            for (i, (&u, &su)) in us.iter().zip(sides_u).enumerate() {
                for (j, (&v, &sv)) in vs.iter().zip(sides_v).enumerate() {
                    if su == Side::Left || sv == Side::Left {
                        let offset = (i * vs.len() + j) * 3;
                        self.eval_ders_side_with_scratch(
                            u,
                            v,
                            0,
                            su,
                            sv,
                            &mut grid[offset..offset + 3],
                            &mut scratch,
                        )?;
                    }
                }
            }
        }
        Ok(grid)
    }

    fn tessellate_from_grid(&self, us: &[f64], vs: &[f64]) -> Result<TriangleMesh, NurbsError> {
        let nu = us.len();
        let nv = vs.len();
        let (n_verts, uv_len, face_idx_len) = validate_grid_counts(nu, nv)?;

        let mut u_flat = Vec::new();
        let mut v_flat = Vec::new();
        let mut uvs = Vec::new();
        let mut faces = Vec::new();
        u_flat.try_reserve_exact(n_verts).map_err(|_| NurbsError::InvalidRange {
            reason: "tessellation allocation exceeds available capacity",
        })?;
        v_flat.try_reserve_exact(n_verts).map_err(|_| NurbsError::InvalidRange {
            reason: "tessellation allocation exceeds available capacity",
        })?;
        uvs.try_reserve_exact(uv_len).map_err(|_| NurbsError::InvalidRange {
            reason: "tessellation allocation exceeds available capacity",
        })?;
        faces.try_reserve_exact(face_idx_len).map_err(|_| NurbsError::InvalidRange {
            reason: "tessellation allocation exceeds available capacity",
        })?;

        let sides_u = grid_sides(us, &self.knots_u, self.degree_u, self.num_ctrlpts_u);
        let sides_v = grid_sides(vs, &self.knots_v, self.degree_v, self.num_ctrlpts_v);
        let vertices = self.eval_tessellation_grid(us, vs, &sides_u, &sides_v)?;
        for &u in us {
            for &v in vs {
                u_flat.push(u);
                v_flat.push(v);
                uvs.push(u);
                uvs.push(v);
            }
        }
        let mut normals = self.normal_batch(&u_flat, &v_flat)?;
        if sides_u.contains(&Side::Left) || sides_v.contains(&Side::Left) {
            for (i, (&u, &su)) in us.iter().zip(&sides_u).enumerate() {
                for (j, (&v, &sv)) in vs.iter().zip(&sides_v).enumerate() {
                    if su == Side::Left || sv == Side::Left {
                        let offset = (i * nv + j) * 3;
                        normals[offset..offset + 3]
                            .copy_from_slice(&self.normal_side(u, v, su, sv)?);
                    }
                }
            }
        }

        let ranges_v = patch_ranges(&sides_v);
        for rows in patch_ranges(&sides_u) {
            for cols in &ranges_v {
                // Pre-existing relative area filtering applies within each connected patch.
                let patch_vertices = rows.clone().flat_map(|i| {
                    vertices[(i * nv + cols.start) * 3..(i * nv + cols.end) * 3].chunks_exact(3)
                });
                let bbox_diag = vertices_bbox_diag(patch_vertices);
                for i in rows.start..rows.end - 1 {
                    if us[i] == us[i + 1] {
                        continue;
                    }
                    for j in cols.start..cols.end - 1 {
                        if vs[j] == vs[j + 1] {
                            continue;
                        }
                        let i00 = i * nv + j;
                        let i01 = i00 + 1;
                        let i10 = i00 + nv;
                        let i11 = i10 + 1;

                        let p00 = &vertices[i00 * 3..i00 * 3 + 3];
                        let p01 = &vertices[i01 * 3..i01 * 3 + 3];
                        let p10 = &vertices[i10 * 3..i10 * 3 + 3];
                        let p11 = &vertices[i11 * 3..i11 * 3 + 3];

                        if tri_nondegenerate_3d(p00, p10, p11, bbox_diag) {
                            faces.extend([i00 as u32, i10 as u32, i11 as u32]);
                        }
                        if tri_nondegenerate_3d(p00, p11, p01, bbox_diag) {
                            faces.extend([i00 as u32, i11 as u32, i01 as u32]);
                        }
                    }
                }
            }
        }

        Ok(TriangleMesh {
            vertices,
            normals,
            uvs,
            faces,
            dim: 3,
        })
    }

    /// Sample a uniform parameter grid, adding both traces at each fully repeated interior knot.
    /// Vertices on either side of a break share UV coordinates and have separate face indices.
    pub fn tessellate_uniform(&self, nu: usize, nv: usize) -> Result<TriangleMesh, NurbsError> {
        if self.dim != 3 {
            return Err(NurbsError::InvalidDimension { dim: self.dim });
        }
        validate_grid_counts(nu, nv)?;
        let (u0, u1) = self.domain_u();
        let (v0, v1) = self.domain_v();
        let us = add_breaks(
            linspace_domain(u0, u1, nu),
            &self.knots_u,
            self.degree_u,
            self.num_ctrlpts_u,
        )?;
        let vs = add_breaks(
            linspace_domain(v0, v1, nv),
            &self.knots_v,
            self.degree_v,
            self.num_ctrlpts_v,
        )?;
        self.tessellate_from_grid(&us, &vs)
    }

    /// Refine a conforming parameter grid using sampled chord errors, up to `max_depth` rounds.
    /// Full breaks keep separate vertices for the two one-sided limits.
    pub fn tessellate_adaptive(
        &self,
        chord_tol: f64,
        max_depth: usize,
    ) -> Result<TriangleMesh, NurbsError> {
        if self.dim != 3 {
            return Err(NurbsError::InvalidDimension { dim: self.dim });
        }
        if !chord_tol.is_finite() || chord_tol <= 0.0 {
            return Err(NurbsError::InvalidParameters {
                reason: "chord_tol must be finite and strictly positive",
            });
        }
        if max_depth > 12 {
            return Err(NurbsError::InvalidParameters {
                reason: "max_depth must be <= 12",
            });
        }

        let mut us = add_breaks(
            initial_span_grid(&self.knots_u, self.degree_u, self.num_ctrlpts_u)?,
            &self.knots_u,
            self.degree_u,
            self.num_ctrlpts_u,
        )?;
        let mut vs = add_breaks(
            initial_span_grid(&self.knots_v, self.degree_v, self.num_ctrlpts_v)?,
            &self.knots_v,
            self.degree_v,
            self.num_ctrlpts_v,
        )?;

        for _ in 0..max_depth {
            let nu = us.len();
            let nv = vs.len();
            validate_grid_counts(nu, nv)?;
            let sides_u = grid_sides(&us, &self.knots_u, self.degree_u, self.num_ctrlpts_u);
            let sides_v = grid_sides(&vs, &self.knots_v, self.degree_v, self.num_ctrlpts_v);
            let grid = self.eval_tessellation_grid(&us, &vs, &sides_u, &sides_v)?;

            let mid_u: Vec<f64> = us.windows(2).map(|w| safe_midpoint(w[0], w[1])).collect();
            let mid_v: Vec<f64> = vs.windows(2).map(|w| safe_midpoint(w[0], w[1])).collect();

            let mid_sides_u = vec![Side::Right; mid_u.len()];
            let mid_sides_v = vec![Side::Right; mid_v.len()];
            let u_mids_grid = self.eval_tessellation_grid(&mid_u, &vs, &mid_sides_u, &sides_v)?;
            let v_mids_grid = self.eval_tessellation_grid(&us, &mid_v, &sides_u, &mid_sides_v)?;
            let centers_grid = self.eval_grid(&mid_u, &mid_v)?;

            let bisectable_u = |i: usize| us[i] < mid_u[i] && mid_u[i] < us[i + 1];
            let bisectable_v = |j: usize| vs[j] < mid_v[j] && mid_v[j] < vs[j + 1];
            let mut split_u = vec![false; nu - 1];
            let mut split_v = vec![false; nv - 1];

            for i in 0..(nu - 1) {
                if !bisectable_u(i) {
                    continue;
                }
                for j in 0..nv {
                    let p0 = &grid[(i * nv + j) * 3..(i * nv + j) * 3 + 3];
                    let p1 = &grid[((i + 1) * nv + j) * 3..((i + 1) * nv + j) * 3 + 3];
                    let pm = &u_mids_grid[(i * nv + j) * 3..(i * nv + j) * 3 + 3];
                    if dist_midpoint(p0, p1, pm) > chord_tol {
                        split_u[i] = true;
                        break;
                    }
                }
            }

            let nv_m = nv - 1;
            for j in 0..nv_m {
                if !bisectable_v(j) {
                    continue;
                }
                for i in 0..nu {
                    let p0 = &grid[(i * nv + j) * 3..(i * nv + j) * 3 + 3];
                    let p1 = &grid[(i * nv + j + 1) * 3..(i * nv + j + 1) * 3 + 3];
                    let pm = &v_mids_grid[(i * nv_m + j) * 3..(i * nv_m + j) * 3 + 3];
                    if dist_midpoint(p0, p1, pm) > chord_tol {
                        split_v[j] = true;
                        break;
                    }
                }
            }

            for i in 0..(nu - 1) {
                for j in 0..nv_m {
                    let refine_u = bisectable_u(i) && !split_u[i];
                    let refine_v = bisectable_v(j) && !split_v[j];
                    if (!refine_u && !refine_v) || us[i] == us[i + 1] || vs[j] == vs[j + 1] {
                        continue;
                    }
                    let p00 = &grid[(i * nv + j) * 3..(i * nv + j) * 3 + 3];
                    let p01 = &grid[(i * nv + j + 1) * 3..(i * nv + j + 1) * 3 + 3];
                    let p10 = &grid[((i + 1) * nv + j) * 3..((i + 1) * nv + j) * 3 + 3];
                    let p11 = &grid[((i + 1) * nv + j + 1) * 3..((i + 1) * nv + j + 1) * 3 + 3];
                    let needs_refinement = if bisectable_u(i) && bisectable_v(j) {
                        let pc = &centers_grid[(i * nv_m + j) * 3..(i * nv_m + j) * 3 + 3];
                        // Both output triangles share the p00--p11 diagonal.
                        dist_midpoint(p00, p11, pc) > chord_tol
                            || dist_quad_center(p00, p01, p10, p11, pc) > chord_tol
                    } else {
                        bilinear_diagonal_error(p00, p01, p10, p11) > chord_tol
                    };
                    if needs_refinement {
                        split_u[i] |= refine_u;
                        split_v[j] |= refine_v;
                    }
                }
            }

            let any_u = split_u.iter().any(|&s| s);
            let any_v = split_v.iter().any(|&s| s);
            if !any_u && !any_v {
                break;
            }

            if any_u {
                let mut next_u = Vec::with_capacity(nu + split_u.iter().filter(|&&s| s).count());
                for i in 0..(nu - 1) {
                    next_u.push(us[i]);
                    if split_u[i] {
                        next_u.push(mid_u[i]);
                    }
                }
                next_u.push(us[nu - 1]);
                us = next_u;
            }
            if any_v {
                let mut next_v = Vec::with_capacity(nv + split_v.iter().filter(|&&s| s).count());
                for j in 0..nv_m {
                    next_v.push(vs[j]);
                    if split_v[j] {
                        next_v.push(mid_v[j]);
                    }
                }
                next_v.push(vs[nv - 1]);
                vs = next_v;
            }
        }

        self.tessellate_from_grid(&us, &vs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn bilinear(z11: f64) -> NurbsSurface {
        NurbsSurface::new(
            1,
            1,
            2,
            2,
            3,
            vec![0., 0., 0., 0., 1., 0., 1., 0., 0., 1., 1., z11],
            vec![0., 0., 1., 1.],
            vec![0., 0., 1., 1.],
            None,
        )
        .unwrap()
    }

    #[test]
    fn adaptive_saddle_checks_emitted_triangle_interpolants() {
        let tol = 1e-4;
        let surface = bilinear(1.);
        let coarse = surface.tessellate_adaptive(tol, 0).unwrap();
        assert_eq!(coarse.faces.len(), 8 * 3);
        let plane = bilinear(0.).tessellate_adaptive(tol, 6).unwrap();
        assert_eq!(plane.faces.len(), 8 * 3);
        let mesh = surface.tessellate_adaptive(tol, 6).unwrap();
        let mut edges = BTreeMap::new();
        let mut max_err = 0.0_f64;
        let mut area = 0.;
        for face in mesh.faces.chunks_exact(3) {
            let ids = [face[0] as usize, face[1] as usize, face[2] as usize];
            let [a, b, c] = ids.map(|i| [mesh.uvs[2 * i], mesh.uvs[2 * i + 1]]);
            let signed_area = 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
            assert!(signed_area > 0.);
            area += signed_area;
            for (i, j) in [(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
                *edges.entry((i.min(j), i.max(j))).or_insert(0) += 1;
            }
            for weights in [[0.5, 0.5, 0.], [0., 0.5, 0.5], [0.5, 0., 0.5], [1. / 3.; 3]] {
                let u = (0..3)
                    .map(|k| weights[k] * mesh.uvs[2 * ids[k]])
                    .sum::<f64>();
                let v = (0..3)
                    .map(|k| weights[k] * mesh.uvs[2 * ids[k] + 1])
                    .sum::<f64>();
                let z = (0..3)
                    .map(|k| weights[k] * mesh.vertices[3 * ids[k] + 2])
                    .sum::<f64>();
                let err = (z - u * v).abs();
                assert!(err.is_finite());
                max_err = max_err.max(err);
            }
        }
        eprintln!("saddle maximum sampled height error: {max_err}");
        assert!(max_err <= tol, "maximum triangle error {max_err}");
        assert!((area - 1.).abs() <= 4. * f64::EPSILON);
        for ((i, j), count) in edges {
            let on_boundary = (0..2).any(|axis| {
                let a = mesh.uvs[2 * i + axis];
                let b = mesh.uvs[2 * j + axis];
                a == b && (a == 0. || a == 1.)
            });
            assert_eq!(count, if on_boundary { 1 } else { 2 });
        }
    }

    #[test]
    fn tessellation_keeps_both_sides_of_a_crossing_full_break() {
        let knots = vec![0., 0., 0.5, 0.5, 1., 1.];
        let mut points = Vec::new();
        for x in [0., 1., 10., 11.] {
            for y in [0., 1., 20., 21.] {
                let du = if x >= 10. { 2. } else { 0. };
                let dv = if y >= 20. { -1. } else { 0. };
                points.extend([x, y, du * x + dv * y]);
            }
        }
        let surface = NurbsSurface::new(1, 1, 4, 4, 3, points, knots.clone(), knots, None).unwrap();
        for mesh in [
            surface.tessellate_uniform(4, 4).unwrap(),
            surface.tessellate_adaptive(1e-6, 2).unwrap(),
        ] {
            let mut area = [0.0_f64; 4];
            for face in mesh.faces.chunks_exact(3) {
                let [a, b, c] = [face[0], face[1], face[2]].map(|id| {
                    let i = id as usize;
                    let u = mesh.uvs[2 * i];
                    let v = mesh.uvs[2 * i + 1];
                    let x = mesh.vertices[3 * i];
                    let y = mesh.vertices[3 * i + 1];
                    let right_u = x >= 10.;
                    let right_v = y >= 20.;
                    let du: f64 = if right_u { 2. } else { 0. };
                    let dv: f64 = if right_v { -1. } else { 0. };
                    let norm = (du * du + dv * dv + 1.).sqrt();
                    assert!((mesh.vertices[3 * i + 2] - (du * x + dv * y)).abs() < 1e-13);
                    for (actual, expected) in mesh.normals[3 * i..3 * i + 3].iter().zip([
                        -du / norm,
                        -dv / norm,
                        1. / norm,
                    ]) {
                        assert!((actual - expected).abs() < 1e-13);
                    }
                    assert!((x - (2. * u + if right_u { 9. } else { 0. })).abs() < 1e-13);
                    assert!((y - (2. * v + if right_v { 19. } else { 0. })).abs() < 1e-13);
                    (x, y, 2 * usize::from(right_u) + usize::from(right_v))
                });
                assert!(a.2 == b.2 && a.2 == c.2, "face bridges a full knot break");
                let signed = 0.5 * ((b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0));
                assert!(signed > 0.);
                area[a.2] += signed;
            }
            for a in area {
                assert!((a - 1.).abs() < 1e-13, "component area {a}");
            }
        }
    }
    #[test]
    fn tessellation_preserves_small_patches_far_apart() {
        let offset = 2.0_f64.powi(40);
        let mut points = Vec::new();
        for x in [0., 1., offset, offset + 1.] {
            for y in [0., 1.] {
                points.extend([x, y, 0.]);
            }
        }
        let surface = NurbsSurface::new(
            1,
            1,
            4,
            2,
            3,
            points,
            vec![0., 0., 0.5, 0.5, 1., 1.],
            vec![0., 0., 1., 1.],
            None,
        )
        .unwrap();
        for mesh in [
            surface.tessellate_uniform(2, 2).unwrap(),
            surface.tessellate_adaptive(1e-4, 2).unwrap(),
        ] {
            let mut area = [0.0_f64; 2];
            for face in mesh.faces.chunks_exact(3) {
                let [a, b, c] = [face[0], face[1], face[2]].map(|i| {
                    let i = i as usize;
                    [mesh.vertices[3 * i], mesh.vertices[3 * i + 1]]
                });
                let side = usize::from(a[0] >= offset);
                assert_eq!(usize::from(b[0] >= offset), side);
                assert_eq!(usize::from(c[0] >= offset), side);
                let signed = 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
                assert!(signed > 0.);
                area[side] += signed;
            }
            assert_eq!(area, [1., 1.]);
        }
    }
    #[test]
    fn adaptive_mixed_term_refines_either_axis_when_the_other_is_exhausted() {
        let origin = 2.0_f64.powi(40);
        let ulp = origin.next_up() - origin;
        for width in [ulp, 4. * ulp] {
            for narrow_u in [true, false] {
                for saddle in [true, false] {
                    let narrow = vec![origin, origin, origin + width, origin + width];
                    let wide = vec![0., 0., 1., 1.];
                    let z11 = f64::from(u8::from(saddle));
                    let (ku, kv) = if narrow_u {
                        (narrow, wide)
                    } else {
                        (wide, narrow)
                    };
                    let surface = NurbsSurface::new(
                        1,
                        1,
                        2,
                        2,
                        3,
                        vec![0., 0., 0., 0., 1., 0., 1., 0., 0., 1., 1., z11],
                        ku,
                        kv,
                        None,
                    )
                    .unwrap();
                    let tol = 1e-4;
                    let coarse = surface.tessellate_adaptive(tol, 0).unwrap();
                    let mesh = surface.tessellate_adaptive(tol, 6).unwrap();
                    if !saddle {
                        assert_eq!(mesh.faces, coarse.faces);
                        assert_eq!(mesh.uvs, coarse.uvs);
                        continue;
                    }
                    let mut max_error = 0.0_f64;
                    let mut area = 0.;
                    for face in mesh.faces.chunks_exact(3) {
                        let [a, b, c] = [face[0], face[1], face[2]].map(|id| {
                            let i = id as usize;
                            let mut uv = [mesh.uvs[2 * i], mesh.uvs[2 * i + 1]];
                            let axis = usize::from(!narrow_u);
                            uv[axis] = (uv[axis] - origin) / width;
                            [uv[0], uv[1], mesh.vertices[3 * i + 2]]
                        });
                        let signed =
                            0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
                        assert!(signed > 0.);
                        area += signed;
                        for (a, b) in [(a, b), (b, c), (c, a)] {
                            let u = 0.5 * (a[0] + b[0]);
                            let v = 0.5 * (a[1] + b[1]);
                            let err = (0.5 * (a[2] + b[2]) - u * v).abs();
                            assert!(err.is_finite());
                            max_error = max_error.max(err);
                        }
                    }
                    assert_eq!(area, 1.);
                    // The depth cap allows 128 intervals in the wide axis.
                    let expected = 0.25 * ulp / width / 128.;
                    eprintln!("width {width}, narrow U {narrow_u}: max triangle error {max_error}");
                    assert_eq!(max_error, expected);
                }
            }
        }
    }
}
