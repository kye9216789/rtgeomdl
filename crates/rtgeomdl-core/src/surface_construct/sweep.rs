use super::{cross3, dot3, norm3, validate_finite_slice};
use crate::curve::NurbsCurve;
use crate::curve_ops::make_compatible;
use crate::error::NurbsError;
use crate::homog::{lift_strided, project_strided};
use crate::knot::{average_knots, greville_abscissae};
use crate::linalg::{
    check_schoenberg_whitney, collocation_banded, solve_dense_lu, BandedLu, BandedMatrix, LinalgPar,
};
use crate::param::{dist_sq, norm, validate_params_strict};
use crate::surface::NurbsSurface;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SweepFrameMode {
    RotationMinimizing,
    Frenet,
}

fn banded_to_dense(mat: &BandedMatrix) -> Vec<f64> {
    let n = mat.dim();
    let mut dense = vec![0.0_f64; n * n];
    for i in 0..n {
        let j_start = i.saturating_sub(mat.kl());
        let j_end = (i + mat.ku() + 1).min(n);
        for j in j_start..j_end {
            dense[i * n + j] = mat.get(i, j);
        }
    }
    dense
}

fn transpose_uv(buf: &[f64], rows: usize, cols: usize, chunk_len: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols * chunk_len];
    for r in 0..rows {
        for c in 0..cols {
            let src = (r * cols + c) * chunk_len;
            let dst = (c * rows + r) * chunk_len;
            out[dst..dst + chunk_len].copy_from_slice(&buf[src..src + chunk_len]);
        }
    }
    out
}

pub fn make_swung_surface(
    profile: &NurbsCurve,
    trajectory: &NurbsCurve,
    alpha: f64,
) -> Result<NurbsSurface, NurbsError> {
    if profile.dim() != 3 {
        return Err(NurbsError::InvalidDimension { dim: profile.dim() });
    }
    if trajectory.dim() != 3 {
        return Err(NurbsError::InvalidDimension {
            dim: trajectory.dim(),
        });
    }
    if !alpha.is_finite() {
        return Err(NurbsError::NonFiniteValue {
            context: "alpha",
            index: 0,
            value: alpha,
        });
    }
    if alpha.abs() <= 1e-15 {
        return Err(NurbsError::InvalidRange {
            reason: "swing scale factor alpha must be non-zero",
        });
    }

    let p_src = profile.ctrlpts();
    let t_src = trajectory.ctrlpts();
    let scale_p = p_src
        .chunks_exact(3)
        .map(norm)
        .fold(1.0_f64, f64::max);
    let scale_t = t_src
        .chunks_exact(3)
        .map(norm)
        .fold(1.0_f64, f64::max);

    for pt in p_src.chunks_exact(3) {
        if pt[1].abs() > 1e-9 * scale_p {
            return Err(NurbsError::InvalidParameters {
                reason: "swung profile curve must lie in the xz-plane (y == 0)",
            });
        }
    }
    for pt in t_src.chunks_exact(3) {
        if pt[2].abs() > 1e-9 * scale_t {
            return Err(NurbsError::InvalidParameters {
                reason: "swung trajectory curve must lie in the xy-plane (z == 0)",
            });
        }
    }

    let nu = profile.num_ctrlpts();
    let nv = trajectory.num_ctrlpts();
    let rational = profile.is_rational() || trajectory.is_rational();
    let mut ctrlpts = vec![0.0_f64; nu * nv * 3];
    let mut weights = if rational {
        Some(vec![0.0_f64; nu * nv])
    } else {
        None
    };

    for i in 0..nu {
        let px = p_src[i * 3];
        let pz = p_src[i * 3 + 2];
        let wp = profile.weights().map_or(1.0, |w| w[i]);
        for j in 0..nv {
            let tx = t_src[j * 3];
            let ty = t_src[j * 3 + 1];
            let wt = trajectory.weights().map_or(1.0, |w| w[j]);
            let idx = i * nv + j;
            ctrlpts[idx * 3] = alpha * px * tx;
            ctrlpts[idx * 3 + 1] = alpha * px * ty;
            ctrlpts[idx * 3 + 2] = pz;
            if let Some(ref mut ws) = weights {
                ws[idx] = wp * wt;
            }
        }
    }

    NurbsSurface::new(
        profile.degree(),
        trajectory.degree(),
        nu,
        nv,
        3,
        ctrlpts,
        profile.knots().to_vec(),
        trajectory.knots().to_vec(),
        weights,
    )
}

fn default_loft_v_params(compat: &[NurbsCurve]) -> Vec<f64> {
    let k_count = compat.len();
    let nu = compat[0].num_ctrlpts();
    let dim = compat[0].dim();

    let mut v_bar = vec![0.0_f64; k_count];
    let mut valid_cols = 0usize;
    let mut chords = vec![0.0_f64; k_count - 1];

    for i in 0..nu {
        let mut total = 0.0_f64;
        for k in 1..k_count {
            let p_prev = &compat[k - 1].ctrlpts()[i * dim..(i + 1) * dim];
            let p_cur = &compat[k].ctrlpts()[i * dim..(i + 1) * dim];
            let d = dist_sq(p_prev, p_cur).sqrt();
            chords[k - 1] = d;
            total += d;
        }
        if total > 1e-15 {
            valid_cols += 1;
            let inv_total = 1.0 / total;
            let mut cum = 0.0_f64;
            for k in 1..(k_count - 1) {
                cum += chords[k - 1];
                v_bar[k] += cum * inv_total;
            }
        }
    }

    if valid_cols == 0 {
        for (k, vk) in v_bar.iter_mut().enumerate() {
            *vk = k as f64 / (k_count - 1) as f64;
        }
    } else {
        let inv_cols = 1.0 / valid_cols as f64;
        v_bar[0] = 0.0;
        for vk in &mut v_bar[1..(k_count - 1)] {
            *vk *= inv_cols;
        }
        v_bar[k_count - 1] = 1.0;
    }
    v_bar
}

pub fn loft_curves(
    sections: &[NurbsCurve],
    degree_v: usize,
    v_params: Option<&[f64]>,
) -> Result<NurbsSurface, NurbsError> {
    let k_count = sections.len();
    if k_count < 2 {
        return Err(NurbsError::DegenerateData {
            reason: "at least two section curves are required for lofting",
        });
    }
    if degree_v == 0 || degree_v >= k_count {
        return Err(NurbsError::InvalidDegree {
            degree: degree_v,
            num_ctrlpts: k_count,
        });
    }

    let compat = make_compatible(sections, 1e-12)?;
    let dim = compat[0].dim();
    let nu = compat[0].num_ctrlpts();
    let degree_u = compat[0].degree();
    let knots_u = compat[0].knots().to_vec();
    let rational = compat[0].is_rational();

    let v_bar = match v_params {
        Some(vp) => {
            validate_params_strict(vp, k_count)?;
            vp.to_vec()
        }
        None => {
            let params = default_loft_v_params(&compat);
            validate_params_strict(&params, k_count)?;
            params
        }
    };

    let knots_v = average_knots(degree_v, &v_bar)?;
    check_schoenberg_whitney(&v_bar, &knots_v, degree_v, k_count)?;
    let mat = collocation_banded(&v_bar, &knots_v, degree_v, k_count)?;

    let ncomp = dim + usize::from(rational);
    let n_rhs = nu * ncomp;
    let mut rhs = vec![0.0_f64; k_count * n_rhs];
    for (k, crv) in compat.iter().enumerate() {
        let dst = &mut rhs[k * n_rhs..(k + 1) * n_rhs];
        if rational {
            let w = crv.weights().ok_or(NurbsError::InvalidWeightsLength {
                expected: nu,
                actual: 0,
            })?;
            lift_strided(crv.ctrlpts(), w, dim, dst)?;
        } else {
            dst.copy_from_slice(crv.ctrlpts());
        }
    }

    let sol_v_major = match BandedLu::factor(&mat) {
        Ok(lu) => lu.solve_multi(&rhs, n_rhs)?,
        Err(_) => {
            let dense = banded_to_dense(&mat);
            solve_dense_lu(&dense, k_count, &rhs, n_rhs, LinalgPar::Seq)?
        }
    };
    let sol_u_major = transpose_uv(&sol_v_major, k_count, nu, ncomp);

    if rational {
        let n_total = nu * k_count;
        let mut ctrlpts = vec![0.0_f64; n_total * dim];
        let mut weights = vec![0.0_f64; n_total];
        project_strided(&sol_u_major, dim, &mut ctrlpts, &mut weights)?;
        NurbsSurface::new(
            degree_u,
            degree_v,
            nu,
            k_count,
            dim,
            ctrlpts,
            knots_u,
            knots_v,
            Some(weights),
        )
    } else {
        NurbsSurface::new(
            degree_u,
            degree_v,
            nu,
            k_count,
            dim,
            sol_u_major,
            knots_u,
            knots_v,
            None,
        )
    }
}

fn orthogonal_unit_fallback(z: [f64; 3]) -> [f64; 3] {
    let ax = z[0].abs();
    let ay = z[1].abs();
    let az = z[2].abs();
    let ref_vec = if ax <= ay && ax <= az {
        [1.0, 0.0, 0.0]
    } else if ay <= az {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let d = dot3(ref_vec, z);
    let perp = [
        ref_vec[0] - d * z[0],
        ref_vec[1] - d * z[1],
        ref_vec[2] - d * z[2],
    ];
    let inv = 1.0 / norm3(perp);
    [perp[0] * inv, perp[1] * inv, perp[2] * inv]
}

fn curvature_normal(d2: [f64; 3], z: [f64; 3]) -> Option<[f64; 3]> {
    let proj = dot3(d2, z);
    let perp = [
        d2[0] - proj * z[0],
        d2[1] - proj * z[1],
        d2[2] - proj * z[2],
    ];
    let len = norm3(perp);
    if len > 1e-10 {
        let inv = 1.0 / len;
        Some([perp[0] * inv, perp[1] * inv, perp[2] * inv])
    } else {
        None
    }
}

fn reorthonormalize_x(x_raw: [f64; 3], z: [f64; 3]) -> [f64; 3] {
    let proj = dot3(x_raw, z);
    let perp = [
        x_raw[0] - proj * z[0],
        x_raw[1] - proj * z[1],
        x_raw[2] - proj * z[2],
    ];
    let len = norm3(perp);
    if len > 1e-12 {
        let inv = 1.0 / len;
        [perp[0] * inv, perp[1] * inv, perp[2] * inv]
    } else {
        orthogonal_unit_fallback(z)
    }
}

type Frame3 = ([f64; 3], [f64; 3], [f64; 3]);

pub(super) fn compute_moving_frames(
    trajectory: &NurbsCurve,
    params: &[f64],
    mode: SweepFrameMode,
) -> Result<Vec<Frame3>, NurbsError> {
    if params.is_empty() {
        return Ok(Vec::new());
    }
    let mut positions = Vec::with_capacity(params.len());
    let mut tangents = Vec::with_capacity(params.len());
    let mut second_ders = Vec::with_capacity(params.len());

    for &v in params {
        let ders = trajectory.eval_ders(v, 2)?;
        let pos = [ders[0], ders[1], ders[2]];
        let d1 = [ders[3], ders[4], ders[5]];
        let d2 = [ders[6], ders[7], ders[8]];
        let len1 = norm3(d1);
        if !len1.is_finite() || len1 <= 1e-14 {
            return Err(NurbsError::ZeroTangent { u: v });
        }
        let inv1 = 1.0 / len1;
        positions.push(pos);
        tangents.push([d1[0] * inv1, d1[1] * inv1, d1[2] * inv1]);
        second_ders.push(d2);
    }

    let mut frames = Vec::with_capacity(params.len());
    let mut x_prev =
        curvature_normal(second_ders[0], tangents[0]).unwrap_or_else(|| orthogonal_unit_fallback(tangents[0]));
    let y0 = cross3(tangents[0], x_prev);
    frames.push((x_prev, y0, tangents[0]));

    for k in 1..params.len() {
        let z_cur = tangents[k];
        let x_cur = match mode {
            SweepFrameMode::RotationMinimizing => {
                let v1 = [
                    positions[k][0] - positions[k - 1][0],
                    positions[k][1] - positions[k - 1][1],
                    positions[k][2] - positions[k - 1][2],
                ];
                let c1 = dot3(v1, v1);
                if c1 <= 1e-24 {
                    reorthonormalize_x(x_prev, z_cur)
                } else {
                    let s_x = 2.0 * dot3(v1, x_prev) / c1;
                    let r_l = [
                        x_prev[0] - s_x * v1[0],
                        x_prev[1] - s_x * v1[1],
                        x_prev[2] - s_x * v1[2],
                    ];
                    let z_prev = tangents[k - 1];
                    let s_t = 2.0 * dot3(v1, z_prev) / c1;
                    let t_l = [
                        z_prev[0] - s_t * v1[0],
                        z_prev[1] - s_t * v1[1],
                        z_prev[2] - s_t * v1[2],
                    ];
                    let v2 = [z_cur[0] - t_l[0], z_cur[1] - t_l[1], z_cur[2] - t_l[2]];
                    let c2 = dot3(v2, v2);
                    let x_raw = if c2 > 1e-24 {
                        let s_r = 2.0 * dot3(v2, r_l) / c2;
                        [
                            r_l[0] - s_r * v2[0],
                            r_l[1] - s_r * v2[1],
                            r_l[2] - s_r * v2[2],
                        ]
                    } else {
                        r_l
                    };
                    reorthonormalize_x(x_raw, z_cur)
                }
            }
            SweepFrameMode::Frenet => curvature_normal(second_ders[k], z_cur)
                .unwrap_or_else(|| reorthonormalize_x(x_prev, z_cur)),
        };
        let y_cur = cross3(z_cur, x_cur);
        frames.push((x_cur, y_cur, z_cur));
        x_prev = x_cur;
    }

    Ok(frames)
}

pub fn make_sweep_surface_interp(
    section: &NurbsCurve,
    trajectory: &NurbsCurve,
    num_sections: usize,
    degree_v: usize,
    frame_mode: SweepFrameMode,
    scales: Option<&[f64]>,
) -> Result<NurbsSurface, NurbsError> {
    if section.dim() != 3 {
        return Err(NurbsError::InvalidDimension { dim: section.dim() });
    }
    if trajectory.dim() != 3 {
        return Err(NurbsError::InvalidDimension {
            dim: trajectory.dim(),
        });
    }
    if num_sections < 2 {
        return Err(NurbsError::DegenerateData {
            reason: "at least two sweep sections are required",
        });
    }
    if degree_v == 0 || degree_v >= num_sections {
        return Err(NurbsError::InvalidDegree {
            degree: degree_v,
            num_ctrlpts: num_sections,
        });
    }
    if let Some(sc) = scales {
        if sc.len() != num_sections {
            return Err(NurbsError::OutputBufferMismatch {
                expected: num_sections,
                actual: sc.len(),
            });
        }
        validate_finite_slice(sc, "scales")?;
        if sc.iter().any(|&s| s <= 0.0) {
            return Err(NurbsError::InvalidRange {
                reason: "sweep scale factors must be strictly positive",
            });
        }
    }

    let (v0, v1) = trajectory.domain();
    let v_params: Vec<f64> = (0..num_sections)
        .map(|k| {
            if k + 1 == num_sections {
                v1
            } else {
                v0 + (v1 - v0) * (k as f64 / (num_sections - 1) as f64)
            }
        })
        .collect();
    let frames = compute_moving_frames(trajectory, &v_params, frame_mode)?;

    let mut placed = Vec::with_capacity(num_sections);
    for (k, (&vk, &(xk, yk, zk))) in v_params.iter().zip(frames.iter()).enumerate() {
        let t_pos = trajectory.eval(vk)?;
        let sk = scales.map_or(1.0, |sc| sc[k]);
        let mat = [
            sk * xk[0],
            sk * yk[0],
            sk * zk[0],
            sk * xk[1],
            sk * yk[1],
            sk * zk[1],
            sk * xk[2],
            sk * yk[2],
            sk * zk[2],
        ];
        placed.push(section.transform_affine(&mat, &t_pos)?);
    }

    loft_curves(&placed, degree_v, Some(&v_params))
}

pub fn make_sweep_surface_translational(
    section: &NurbsCurve,
    trajectory: &NurbsCurve,
    ref_point: Option<&[f64]>,
) -> Result<NurbsSurface, NurbsError> {
    let dim = section.dim();
    if trajectory.dim() != dim {
        return Err(NurbsError::InvalidDimension {
            dim: trajectory.dim(),
        });
    }
    let ref_pt = match ref_point {
        Some(rp) => {
            if rp.len() != dim {
                return Err(NurbsError::OutputBufferMismatch {
                    expected: dim,
                    actual: rp.len(),
                });
            }
            validate_finite_slice(rp, "ref_point")?;
            rp.to_vec()
        }
        None => trajectory.eval(trajectory.domain().0)?,
    };

    let nu = section.num_ctrlpts();
    let nv = trajectory.num_ctrlpts();
    let rational = section.is_rational() || trajectory.is_rational();
    let p_sec = section.ctrlpts();
    let p_traj = trajectory.ctrlpts();

    let mut ctrlpts = vec![0.0_f64; nu * nv * dim];
    let mut weights = if rational {
        Some(vec![0.0_f64; nu * nv])
    } else {
        None
    };

    for i in 0..nu {
        let wi = section.weights().map_or(1.0, |w| w[i]);
        let si = &p_sec[i * dim..(i + 1) * dim];
        for j in 0..nv {
            let wj = trajectory.weights().map_or(1.0, |w| w[j]);
            let tj = &p_traj[j * dim..(j + 1) * dim];
            let idx = i * nv + j;
            let dst = &mut ctrlpts[idx * dim..(idx + 1) * dim];
            for d in 0..dim {
                dst[d] = si[d] + tj[d] - ref_pt[d];
            }
            if let Some(ref mut ws) = weights {
                ws[idx] = wi * wj;
            }
        }
    }

    NurbsSurface::new(
        section.degree(),
        trajectory.degree(),
        nu,
        nv,
        dim,
        ctrlpts,
        section.knots().to_vec(),
        trajectory.knots().to_vec(),
        weights,
    )
}

fn select_bisection_knots(knots: &[f64], degree: usize, count: usize) -> Vec<f64> {
    let n_ctrl = knots.len() - degree - 1;
    let mut active: Vec<f64> = knots[degree..=n_ctrl].to_vec();
    active.dedup();
    let mut inserted = Vec::with_capacity(count);
    for _ in 0..count {
        let mut best_idx = 0usize;
        let mut best_len = -1.0_f64;
        for s in 0..(active.len() - 1) {
            let span_len = active[s + 1] - active[s];
            if span_len > best_len {
                best_len = span_len;
                best_idx = s;
            }
        }
        let mid = 0.5 * (active[best_idx] + active[best_idx + 1]);
        inserted.push(mid);
        active.insert(best_idx + 1, mid);
    }
    inserted.sort_by(|a, b| a.total_cmp(b));
    inserted
}

fn sample_scale_at(scales: &[f64], t: f64) -> f64 {
    if scales.len() == 1 {
        return scales[0];
    }
    let pos = t.clamp(0.0, 1.0) * (scales.len() - 1) as f64;
    let lo = (pos.floor() as usize).min(scales.len() - 2);
    let frac = pos - lo as f64;
    scales[lo] * (1.0 - frac) + scales[lo + 1] * frac
}

pub fn make_sweep_surface_noninterp(
    section: &NurbsCurve,
    trajectory: &NurbsCurve,
    num_frames: usize,
    frame_mode: SweepFrameMode,
    scales: Option<&[f64]>,
) -> Result<NurbsSurface, NurbsError> {
    if section.dim() != 3 {
        return Err(NurbsError::InvalidDimension { dim: section.dim() });
    }
    if trajectory.dim() != 3 {
        return Err(NurbsError::InvalidDimension {
            dim: trajectory.dim(),
        });
    }
    if num_frames < 2 {
        return Err(NurbsError::DegenerateData {
            reason: "at least two sweep frames are required",
        });
    }
    if let Some(sc) = scales {
        if sc.is_empty() {
            return Err(NurbsError::InvalidParameters {
                reason: "scales must not be empty",
            });
        }
        validate_finite_slice(sc, "scales")?;
        if sc.iter().any(|&s| s <= 0.0) {
            return Err(NurbsError::InvalidRange {
                reason: "sweep scale factors must be strictly positive",
            });
        }
    }

    let mut traj = trajectory.clamp()?;
    if num_frames > traj.num_ctrlpts() {
        let needed = num_frames - traj.num_ctrlpts();
        let ins = select_bisection_knots(traj.knots(), traj.degree(), needed);
        traj = traj.refine_knots(&ins)?;
    }

    let (v0, v1) = traj.domain();
    let inv_span = 1.0 / (v1 - v0);
    let mut greville = greville_abscissae(traj.degree(), traj.knots())?;
    for g in &mut greville {
        *g = g.clamp(v0, v1);
    }
    let frames = compute_moving_frames(&traj, &greville, frame_mode)?;

    let nu = section.num_ctrlpts();
    let nv = traj.num_ctrlpts();
    let rational = section.is_rational() || traj.is_rational();
    let p_sec = section.ctrlpts();
    let p_traj = traj.ctrlpts();

    let mut ctrlpts = vec![0.0_f64; nu * nv * 3];
    let mut weights = if rational {
        Some(vec![0.0_f64; nu * nv])
    } else {
        None
    };

    for j in 0..nv {
        let (xj, yj, zj) = frames[j];
        let tj = [p_traj[j * 3], p_traj[j * 3 + 1], p_traj[j * 3 + 2]];
        let wj = traj.weights().map_or(1.0, |w| w[j]);
        let sj = match scales {
            Some(sc) if sc.len() == nv => sc[j],
            Some(sc) => sample_scale_at(sc, (greville[j] - v0) * inv_span),
            None => 1.0,
        };
        for i in 0..nu {
            let sx = p_sec[i * 3];
            let sy = p_sec[i * 3 + 1];
            let sz = p_sec[i * 3 + 2];
            let wi = section.weights().map_or(1.0, |w| w[i]);
            let idx = i * nv + j;
            ctrlpts[idx * 3] = tj[0] + sj * (sx * xj[0] + sy * yj[0] + sz * zj[0]);
            ctrlpts[idx * 3 + 1] = tj[1] + sj * (sx * xj[1] + sy * yj[1] + sz * zj[1]);
            ctrlpts[idx * 3 + 2] = tj[2] + sj * (sx * xj[2] + sy * yj[2] + sz * zj[2]);
            if let Some(ref mut ws) = weights {
                ws[idx] = wi * wj;
            }
        }
    }

    NurbsSurface::new(
        section.degree(),
        traj.degree(),
        nu,
        nv,
        3,
        ctrlpts,
        section.knots().to_vec(),
        traj.knots().to_vec(),
        weights,
    )
}
