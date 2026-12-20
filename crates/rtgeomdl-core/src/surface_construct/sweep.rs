use super::{cross3, dot3, norm3, validate_finite_slice};
use crate::curve::NurbsCurve;
use crate::curve_ops::{
    center_points, elevate_degree_kernel, make_compatible, refine_knots_kernel, unshift_points,
    ChunkMetric,
};
use crate::error::NurbsError;
use crate::fitting::normalize_data;
use crate::homog::{geometric_weight_scale, lift_strided_scaled, project_strided};
use crate::knot::{average_knots, greville_abscissae};
use crate::linalg::{
    check_schoenberg_whitney, collocation_banded, solve_dense_lu, BandedLu, BandedMatrix, LinalgPar,
};
use crate::param::{dist, norm, safe_midpoint, safe_unit_vec, validate_params_strict};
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
    if alpha == 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "swing scale factor alpha must be non-zero",
        });
    }

    let p_src = profile.ctrlpts();
    let t_src = trajectory.ctrlpts();
    let scale_p = p_src.chunks_exact(3).map(norm).fold(0.0_f64, f64::max);
    let scale_t = t_src.chunks_exact(3).map(norm).fold(0.0_f64, f64::max);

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
    let sp = match profile.weights() {
        Some(w) => geometric_weight_scale(w)?,
        None => 1.0,
    };
    let st = match trajectory.weights() {
        Some(w) => geometric_weight_scale(w)?,
        None => 1.0,
    };
    let mut ctrlpts = vec![0.0_f64; nu * nv * 3];
    let mut weights = if rational {
        Some(vec![0.0_f64; nu * nv])
    } else {
        None
    };

    for i in 0..nu {
        let px = p_src[i * 3];
        let pz = p_src[i * 3 + 2];
        let wp = profile.weights().map_or(1.0, |w| {
            if sp == 1.0 {
                w[i]
            } else {
                w[i] / sp
            }
        });
        for j in 0..nv {
            let tx = t_src[j * 3];
            let ty = t_src[j * 3 + 1];
            let wt = trajectory.weights().map_or(1.0, |w| {
                if st == 1.0 {
                    w[j]
                } else {
                    w[j] / st
                }
            });
            let idx = i * nv + j;
            ctrlpts[idx * 3] = (alpha * px) * tx;
            ctrlpts[idx * 3 + 1] = (alpha * px) * ty;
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
        let mut max_d = 0.0_f64;
        for k in 1..k_count {
            let p_prev = &compat[k - 1].ctrlpts()[i * dim..(i + 1) * dim];
            let p_cur = &compat[k].ctrlpts()[i * dim..(i + 1) * dim];
            let d = dist(p_prev, p_cur);
            chords[k - 1] = d;
            if d > max_d {
                max_d = d;
            }
        }
        if max_d > 0.0 && max_d.is_finite() {
            let mut total_scaled = 0.0_f64;
            for c in &mut chords {
                *c /= max_d;
                total_scaled += *c;
            }
            if total_scaled > 0.0 {
                valid_cols += 1;
                let mut cum = 0.0_f64;
                for k in 1..(k_count - 1) {
                    cum += chords[k - 1];
                    v_bar[k] += cum / total_scaled;
                }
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

fn solve_collocation_banded_or_dense(
    mat: &BandedMatrix,
    k_count: usize,
    rhs: &[f64],
    n_rhs: usize,
) -> Result<Vec<f64>, NurbsError> {
    match BandedLu::factor(mat) {
        Ok(lu) => lu.solve_multi(rhs, n_rhs),
        Err(_) => {
            let dense = banded_to_dense(mat);
            solve_dense_lu(&dense, k_count, rhs, n_rhs, LinalgPar::Seq)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn loft_rational_positivity_preserving(
    compat: &[NurbsCurve],
    mat: &BandedMatrix,
    v_bar: &[f64],
    knots_u: Vec<f64>,
    knots_v: &[f64],
    degree_u: usize,
    degree_v: usize,
    w_scale: f64,
) -> Result<NurbsSurface, NurbsError> {
    let k_count = compat.len();
    let dim = compat[0].dim();
    let nu = compat[0].num_ctrlpts();
    let n_rhs_p = nu * dim;

    let mut euclid_all = Vec::with_capacity(k_count * n_rhs_p);
    for crv in compat {
        euclid_all.extend_from_slice(crv.ctrlpts());
    }
    let norm_p = normalize_data(&euclid_all, dim)?;
    let sol_p_norm = solve_collocation_banded_or_dense(mat, k_count, &norm_p.points, n_rhs_p)?;
    let mut sol_p = sol_p_norm;
    norm_p.unscale_ctrlpts(&mut sol_p);

    let mut to_insert_p = Vec::new();
    for &vk in &v_bar[1..k_count - 1] {
        let cur_mult = knots_v.iter().filter(|&&kv| kv == vk).count();
        if degree_v > cur_mult {
            to_insert_p.extend(std::iter::repeat_n(vk, degree_v - cur_mult));
        }
    }
    let (p_v_major, knots_p) = if to_insert_p.is_empty() {
        (sol_p, knots_v.to_vec())
    } else {
        refine_knots_kernel(&sol_p, n_rhs_p, knots_v, degree_v, &to_insert_p)?
    };

    let mut w_lin = vec![0.0_f64; k_count * nu];
    for (k, crv) in compat.iter().enumerate() {
        let ws = crv.weights().ok_or(NurbsError::InvalidWeightsLength {
            expected: nu,
            actual: 0,
        })?;
        for i in 0..nu {
            w_lin[k * nu + i] = if w_scale == 1.0 {
                ws[i]
            } else {
                ws[i] / w_scale
            };
        }
    }
    let mut knots_w_lin = Vec::with_capacity(k_count + 2);
    knots_w_lin.push(v_bar[0]);
    knots_w_lin.extend_from_slice(v_bar);
    knots_w_lin.push(v_bar[k_count - 1]);

    let metric_w = ChunkMetric {
        chunk_len: nu,
        rational: false,
        global_w_min: 1.0,
        global_max_p: 1.0,
    };
    let (w_elev, knots_w_elev) = if degree_v > 1 {
        elevate_degree_kernel(&w_lin, nu, &knots_w_lin, 1, degree_v - 1, metric_w)?
    } else {
        (w_lin, knots_w_lin)
    };

    let mut to_insert_w = Vec::new();
    let mut idx = degree_v + 1;
    let end = knots_v.len() - degree_v - 1;
    while idx < end {
        let val = knots_v[idx];
        let mut run = 1usize;
        while idx + run < end && knots_v[idx + run] == val {
            run += 1;
        }
        let target_mult = knots_p.iter().filter(|&&kp| kp == val).count();
        let cur_mult = knots_w_elev.iter().filter(|&&kw| kw == val).count();
        if target_mult > cur_mult {
            to_insert_w.extend(std::iter::repeat_n(val, target_mult - cur_mult));
        }
        idx += run;
    }

    let (w_v_major, knots_w) = if to_insert_w.is_empty() {
        (w_elev, knots_w_elev)
    } else {
        refine_knots_kernel(&w_elev, nu, &knots_w_elev, degree_v, &to_insert_w)?
    };

    let nv_out = p_v_major.len() / n_rhs_p;
    let ctrlpts = transpose_uv(&p_v_major, nv_out, nu, dim);
    let mut weights = transpose_uv(&w_v_major, nv_out, nu, 1);
    if w_scale != 1.0
        && w_scale.is_finite()
        && w_scale > 0.0
        && weights.iter().all(|&w| {
            let r = w * w_scale;
            r.is_finite() && r > 0.0
        })
    {
        for w in &mut weights {
            *w *= w_scale;
        }
    }

    let _ = knots_w;
    NurbsSurface::new(
        degree_u,
        degree_v,
        nu,
        nv_out,
        dim,
        ctrlpts,
        knots_u,
        knots_p,
        Some(weights),
    )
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

    if !rational {
        let n_rhs = nu * dim;
        let mut raw = Vec::with_capacity(k_count * n_rhs);
        for crv in &compat {
            raw.extend_from_slice(crv.ctrlpts());
        }
        let norm_p = normalize_data(&raw, dim)?;
        let sol_v_major = solve_collocation_banded_or_dense(&mat, k_count, &norm_p.points, n_rhs)?;
        let mut sol_u_major = transpose_uv(&sol_v_major, k_count, nu, dim);
        norm_p.unscale_ctrlpts(&mut sol_u_major);
        return NurbsSurface::new(
            degree_u,
            degree_v,
            nu,
            k_count,
            dim,
            sol_u_major,
            knots_u,
            knots_v,
            None,
        );
    }

    let mut all_ctrl = Vec::with_capacity(k_count * nu * dim);
    let mut all_weights = Vec::with_capacity(k_count * nu);
    for crv in &compat {
        all_ctrl.extend_from_slice(crv.ctrlpts());
        let w = crv.weights().ok_or(NurbsError::InvalidWeightsLength {
            expected: nu,
            actual: 0,
        })?;
        all_weights.extend_from_slice(w);
    }
    let (shifted, origin, _) = center_points(&all_ctrl, dim);
    let w_scale = geometric_weight_scale(&all_weights)?;

    let ncomp = dim + 1;
    let n_rhs = nu * ncomp;
    let mut rhs = vec![0.0_f64; k_count * n_rhs];
    for k in 0..k_count {
        let dst = &mut rhs[k * n_rhs..(k + 1) * n_rhs];
        let p_slice = &shifted[k * nu * dim..(k + 1) * nu * dim];
        let w_slice = &all_weights[k * nu..(k + 1) * nu];
        lift_strided_scaled(p_slice, w_slice, dim, None, w_scale, dst)?;
    }

    let sol_v_major = solve_collocation_banded_or_dense(&mat, k_count, &rhs, n_rhs)?;
    let sol_u_major = transpose_uv(&sol_v_major, k_count, nu, ncomp);

    let n_total = nu * k_count;
    let mut ctrlpts = vec![0.0_f64; n_total * dim];
    let mut weights = vec![0.0_f64; n_total];
    let proj_ok = project_strided(&sol_u_major, dim, &mut ctrlpts, &mut weights).is_ok()
        && weights.iter().all(|&w| w.is_finite() && w > 0.0)
        && ctrlpts.iter().all(|&c| c.is_finite());

    if proj_ok {
        unshift_points(&mut ctrlpts, dim, &origin);
        if w_scale != 1.0
            && w_scale.is_finite()
            && w_scale > 0.0
            && weights.iter().all(|&w| {
                let r = w * w_scale;
                r.is_finite() && r > 0.0
            })
        {
            for w in &mut weights {
                *w *= w_scale;
            }
        }
        return NurbsSurface::new(
            degree_u,
            degree_v,
            nu,
            k_count,
            dim,
            ctrlpts,
            knots_u,
            knots_v,
            Some(weights),
        );
    }

    loft_rational_positivity_preserving(
        &compat, &mat, &v_bar, knots_u, &knots_v, degree_u, degree_v, w_scale,
    )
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
    let mut out = [0.0_f64; 3];
    safe_unit_vec(&perp, &mut out);
    out
}

fn curvature_normal(d2: [f64; 3], z: [f64; 3]) -> Option<[f64; 3]> {
    let mut d2_u = [0.0_f64; 3];
    safe_unit_vec(&d2, &mut d2_u)?;
    let proj = dot3(d2_u, z);
    let perp = [
        d2_u[0] - proj * z[0],
        d2_u[1] - proj * z[1],
        d2_u[2] - proj * z[2],
    ];
    let mut out = [0.0_f64; 3];
    let len = safe_unit_vec(&perp, &mut out)?;
    (len > 1e-10).then_some(out)
}

fn reorthonormalize_x(x_raw: [f64; 3], z: [f64; 3]) -> [f64; 3] {
    let proj = dot3(x_raw, z);
    let perp = [
        x_raw[0] - proj * z[0],
        x_raw[1] - proj * z[1],
        x_raw[2] - proj * z[2],
    ];
    let mut out = [0.0_f64; 3];
    if let Some(len) = safe_unit_vec(&perp, &mut out) {
        if len > 1e-12 {
            return out;
        }
    }
    orthogonal_unit_fallback(z)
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
        let mut t_hat = [0.0_f64; 3];
        if safe_unit_vec(&d1, &mut t_hat).is_none() {
            return Err(NurbsError::ZeroTangent { u: v });
        }
        positions.push(pos);
        tangents.push(t_hat);
        second_ders.push(d2);
    }

    let mut frames = Vec::with_capacity(params.len());
    let mut x_prev = curvature_normal(second_ders[0], tangents[0])
        .unwrap_or_else(|| orthogonal_unit_fallback(tangents[0]));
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
                let mut u1 = [0.0_f64; 3];
                if safe_unit_vec(&v1, &mut u1).is_none() {
                    reorthonormalize_x(x_prev, z_cur)
                } else {
                    let s_x = 2.0 * dot3(u1, x_prev);
                    let r_l = [
                        x_prev[0] - s_x * u1[0],
                        x_prev[1] - s_x * u1[1],
                        x_prev[2] - s_x * u1[2],
                    ];
                    let z_prev = tangents[k - 1];
                    let s_t = 2.0 * dot3(u1, z_prev);
                    let t_l = [
                        z_prev[0] - s_t * u1[0],
                        z_prev[1] - s_t * u1[1],
                        z_prev[2] - s_t * u1[2],
                    ];
                    let v2 = [z_cur[0] - t_l[0], z_cur[1] - t_l[1], z_cur[2] - t_l[2]];
                    let mut u2 = [0.0_f64; 3];
                    let x_raw = if let Some(len2) = safe_unit_vec(&v2, &mut u2) {
                        if len2 > 1e-12 {
                            let s_r = 2.0 * dot3(u2, r_l);
                            [
                                r_l[0] - s_r * u2[0],
                                r_l[1] - s_r * u2[1],
                                r_l[2] - s_r * u2[2],
                            ]
                        } else {
                            r_l
                        }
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

    let _ = norm3;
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
    let dv = v1 - v0;
    let v_params: Vec<f64> = (0..num_sections)
        .map(|k| {
            if k + 1 == num_sections {
                v1
            } else {
                let frac = k as f64 / (num_sections - 1) as f64;
                if dv.is_finite() {
                    v0 + dv * frac
                } else {
                    let h = (0.5 * v1 - 0.5 * v0) * frac;
                    (v0 + h) + h
                }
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
    let s_sec = match section.weights() {
        Some(w) => geometric_weight_scale(w)?,
        None => 1.0,
    };
    let s_traj = match trajectory.weights() {
        Some(w) => geometric_weight_scale(w)?,
        None => 1.0,
    };
    let p_sec = section.ctrlpts();
    let p_traj = trajectory.ctrlpts();

    let mut ctrlpts = vec![0.0_f64; nu * nv * dim];
    let mut weights = if rational {
        Some(vec![0.0_f64; nu * nv])
    } else {
        None
    };

    for i in 0..nu {
        let wi = section.weights().map_or(1.0, |w| {
            if s_sec == 1.0 {
                w[i]
            } else {
                w[i] / s_sec
            }
        });
        let si = &p_sec[i * dim..(i + 1) * dim];
        for j in 0..nv {
            let wj = trajectory.weights().map_or(1.0, |w| {
                if s_traj == 1.0 {
                    w[j]
                } else {
                    w[j] / s_traj
                }
            });
            let tj = &p_traj[j * dim..(j + 1) * dim];
            let idx = i * nv + j;
            let dst = &mut ctrlpts[idx * dim..(idx + 1) * dim];
            for d in 0..dim {
                dst[d] = si[d] + (tj[d] - ref_pt[d]);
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
            let diff = active[s + 1] - active[s];
            let span_len = if diff.is_finite() {
                diff
            } else {
                0.5 * active[s + 1] - 0.5 * active[s]
            };
            if span_len > best_len {
                best_len = span_len;
                best_idx = s;
            }
        }
        let mid = safe_midpoint(active[best_idx], active[best_idx + 1]);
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
    let dv = v1 - v0;
    let mut greville = greville_abscissae(traj.degree(), traj.knots())?;
    for g in &mut greville {
        *g = g.clamp(v0, v1);
    }
    let frames = compute_moving_frames(&traj, &greville, frame_mode)?;

    let nu = section.num_ctrlpts();
    let nv = traj.num_ctrlpts();
    let rational = section.is_rational() || traj.is_rational();
    let s_sec = match section.weights() {
        Some(w) => geometric_weight_scale(w)?,
        None => 1.0,
    };
    let s_traj = match traj.weights() {
        Some(w) => geometric_weight_scale(w)?,
        None => 1.0,
    };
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
        let wj = traj.weights().map_or(1.0, |w| {
            if s_traj == 1.0 {
                w[j]
            } else {
                w[j] / s_traj
            }
        });
        let frac = if dv.is_finite() {
            (greville[j] - v0) / dv
        } else {
            (0.5 * greville[j] - 0.5 * v0) / (0.5 * v1 - 0.5 * v0)
        };
        let sj = match scales {
            Some(sc) if sc.len() == nv => sc[j],
            Some(sc) => sample_scale_at(sc, frac),
            None => 1.0,
        };
        for i in 0..nu {
            let sx = p_sec[i * 3];
            let sy = p_sec[i * 3 + 1];
            let sz = p_sec[i * 3 + 2];
            let wi = section.weights().map_or(1.0, |w| {
                if s_sec == 1.0 {
                    w[i]
                } else {
                    w[i] / s_sec
                }
            });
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
