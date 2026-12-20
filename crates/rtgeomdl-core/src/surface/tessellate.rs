use super::{NurbsSurface, TriangleMesh};
use crate::error::NurbsError;
use crate::knot::unique_knots_and_mults;
use crate::param::{norm, safe_midpoint, safe_unit_vec};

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

fn vertices_bbox_diag(vertices: &[f64]) -> f64 {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for p in vertices.chunks_exact(3) {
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

fn initial_span_grid(knots: &[f64], degree: usize, num_ctrlpts: usize) -> Result<Vec<f64>, NurbsError> {
    let u_min = knots[degree];
    let u_max = knots[num_ctrlpts];
    let half_span = (0.5 * u_max - 0.5 * u_min).abs();
    let knot_tol = 2e-12 * half_span;
    let uniq = unique_knots_and_mults(knots)?;
    let mut base: Vec<f64> = uniq
        .into_iter()
        .map(|(k, _)| k)
        .filter(|&k| k >= u_min - knot_tol && k <= u_max + knot_tol)
        .map(|k| k.clamp(u_min, u_max))
        .collect();
    if base.is_empty() || (base[0] - u_min).abs() > knot_tol {
        base.insert(0, u_min);
    } else {
        base[0] = u_min;
    }
    if (base[base.len() - 1] - u_max).abs() > knot_tol {
        base.push(u_max);
    } else {
        let last = base.len() - 1;
        base[last] = u_max;
    }
    base.dedup_by(|a, b| (*a - *b).abs() <= knot_tol);

    let mut out = Vec::with_capacity(base.len() * 2);
    for w in base.windows(2) {
        out.push(w[0]);
        out.push(safe_midpoint(w[0], w[1]));
    }
    out.push(base[base.len() - 1]);
    Ok(out)
}

impl NurbsSurface {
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

        let vertices = self.eval_grid(us, vs)?;
        for &u in us {
            for &v in vs {
                u_flat.push(u);
                v_flat.push(v);
                uvs.push(u);
                uvs.push(v);
            }
        }
        let normals = self.normal_batch(&u_flat, &v_flat)?;

        let bbox_diag = vertices_bbox_diag(&vertices);
        for i in 0..(nu - 1) {
            for j in 0..(nv - 1) {
                let i00 = i * nv + j;
                let i01 = i * nv + (j + 1);
                let i10 = (i + 1) * nv + j;
                let i11 = (i + 1) * nv + (j + 1);

                let p00 = &vertices[i00 * 3..i00 * 3 + 3];
                let p01 = &vertices[i01 * 3..i01 * 3 + 3];
                let p10 = &vertices[i10 * 3..i10 * 3 + 3];
                let p11 = &vertices[i11 * 3..i11 * 3 + 3];

                if tri_nondegenerate_3d(p00, p10, p11, bbox_diag) {
                    faces.push(i00 as u32);
                    faces.push(i10 as u32);
                    faces.push(i11 as u32);
                }
                if tri_nondegenerate_3d(p00, p11, p01, bbox_diag) {
                    faces.push(i00 as u32);
                    faces.push(i11 as u32);
                    faces.push(i01 as u32);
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

    pub fn tessellate_uniform(&self, nu: usize, nv: usize) -> Result<TriangleMesh, NurbsError> {
        if self.dim != 3 {
            return Err(NurbsError::InvalidDimension { dim: self.dim });
        }
        validate_grid_counts(nu, nv)?;
        let (u0, u1) = self.domain_u();
        let (v0, v1) = self.domain_v();
        let us = linspace_domain(u0, u1, nu);
        let vs = linspace_domain(v0, v1, nv);
        self.tessellate_from_grid(&us, &vs)
    }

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

        let mut us = initial_span_grid(&self.knots_u, self.degree_u, self.num_ctrlpts_u)?;
        let mut vs = initial_span_grid(&self.knots_v, self.degree_v, self.num_ctrlpts_v)?;

        for _ in 0..max_depth {
            let nu = us.len();
            let nv = vs.len();
            validate_grid_counts(nu, nv)?;
            let grid = self.eval_grid(&us, &vs)?;

            let mid_u: Vec<f64> = us.windows(2).map(|w| safe_midpoint(w[0], w[1])).collect();
            let mid_v: Vec<f64> = vs.windows(2).map(|w| safe_midpoint(w[0], w[1])).collect();

            let u_mids_grid = self.eval_grid(&mid_u, &vs)?;
            let v_mids_grid = self.eval_grid(&us, &mid_v)?;
            let centers_grid = self.eval_grid(&mid_u, &mid_v)?;

            let mut split_u = vec![false; nu - 1];
            let mut split_v = vec![false; nv - 1];

            for i in 0..(nu - 1) {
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
                    if split_u[i] && split_v[j] {
                        continue;
                    }
                    let p00 = &grid[(i * nv + j) * 3..(i * nv + j) * 3 + 3];
                    let p01 = &grid[(i * nv + j + 1) * 3..(i * nv + j + 1) * 3 + 3];
                    let p10 = &grid[((i + 1) * nv + j) * 3..((i + 1) * nv + j) * 3 + 3];
                    let p11 = &grid[((i + 1) * nv + j + 1) * 3..((i + 1) * nv + j + 1) * 3 + 3];
                    let pc = &centers_grid[(i * nv_m + j) * 3..(i * nv_m + j) * 3 + 3];
                    if dist_quad_center(p00, p01, p10, p11, pc) > chord_tol {
                        split_u[i] = true;
                        split_v[j] = true;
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
