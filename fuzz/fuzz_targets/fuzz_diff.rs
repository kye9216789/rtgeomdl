#![no_main]

use libfuzzer_sys::fuzz_target;
use rtgeomdl_core::{
    curve_eval_ders_jvp, curve_eval_ders_vjp, curve_eval_jvp, curve_eval_vjp,
    project_curve_distance_vjp, project_curve_vjp, project_surface_distance_vjp,
    project_surface_vjp, surface_eval_ders1_vjp, surface_eval_grid_vjp, surface_eval_jvp,
    surface_eval_vjp, CurveLsqDiffPlan, NurbsCurve, NurbsSurface, ParamMethod, SurfaceLsqDiffPlan,
};

fn read_f64_vec(bytes: &[u8], count: usize) -> (Vec<f64>, &[u8]) {
    let take = (count * 8).min(bytes.len() - (bytes.len() % 8));
    let mut out = Vec::with_capacity(take / 8);
    for chunk in bytes[..take].chunks_exact(8) {
        out.push(f64::from_le_bytes(chunk.try_into().unwrap()));
    }
    (out, &bytes[take..])
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 6 {
        return;
    }
    let mode = data[0] % 3;
    let degree = ((data[1] as usize) % 5) + 1;
    let dim = ((data[2] as usize) % 4) + 1;
    let n_ctrl = ((data[3] as usize) % 7) + 2;
    let rational = (data[4] & 1) != 0;
    let order = (data[5] as usize) % 5;
    let rest = &data[6..];

    match mode {
        0 => {
            let (ctrlpts, rest) = read_f64_vec(rest, n_ctrl.saturating_mul(dim));
            let (knots, rest) = read_f64_vec(rest, n_ctrl + degree + 1);
            let (weights, rest) = if rational {
                let (w, r) = read_f64_vec(rest, n_ctrl);
                (Some(w), r)
            } else {
                (None, rest)
            };
            let (extra, _) = read_f64_vec(rest, 16);
            if let Ok(curve) = NurbsCurve::new(degree, dim, ctrlpts, knots, weights) {
                let (u0, u1) = curve.domain();
                let u_mid = 0.5 * (u0 + u1);
                let u_bad = extra.first().copied().unwrap_or(u_mid);
                let params = [u0, u_mid, u1, u_bad];
                let g_out: Vec<f64> = (0..params.len() * dim)
                    .map(|i| extra.get(i % extra.len().max(1)).copied().unwrap_or(1.0))
                    .collect();
                if let Ok(v) = curve_eval_vjp(&curve, &params, &g_out) {
                    assert!(v.grad_u.iter().all(|x| x.is_finite()));
                    assert!(v.grad_ctrlpts.iter().all(|x| x.is_finite()));
                    if let Some(gw) = v.grad_weights {
                        assert!(gw.iter().all(|x| x.is_finite()));
                    }
                }

                let d_u = [0.1, -0.2, 0.3, u_bad];
                let d_p = vec![0.25; curve.num_ctrlpts() * dim];
                let d_w = if curve.is_rational() {
                    Some(vec![0.1; curve.num_ctrlpts()])
                } else {
                    None
                };
                if let Ok(j) =
                    curve_eval_jvp(&curve, &params, Some(&d_u), Some(&d_p), d_w.as_deref())
                {
                    assert!(j.iter().all(|x| x.is_finite()));
                }

                let g_ders = vec![1.0; params.len() * (order + 1) * dim];
                if let Ok(v) = curve_eval_ders_vjp(&curve, &params, order, &g_ders) {
                    assert!(v.grad_u.iter().all(|x| x.is_finite()));
                    assert!(v.grad_ctrlpts.iter().all(|x| x.is_finite()));
                }
                if let Ok(j) = curve_eval_ders_jvp(
                    &curve,
                    &params,
                    order,
                    Some(&d_u),
                    Some(&d_p),
                    d_w.as_deref(),
                ) {
                    assert!(j.iter().all(|x| x.is_finite()));
                }

                let targets: Vec<f64> = (0..2 * dim)
                    .map(|i| extra.get(i).copied().unwrap_or(0.0))
                    .collect();
                let u_stars = [u_mid, u_bad];
                for sq in [false, true] {
                    if let Ok(v) =
                        project_curve_distance_vjp(&curve, &targets, &u_stars, &[1.0, -0.5], sq)
                    {
                        assert!(v.grad_targets.iter().all(|x| x.is_finite()));
                        assert!(v.grad_ctrlpts.iter().all(|x| x.is_finite()));
                    }
                }
                if let Ok(v) = project_curve_vjp(
                    &curve,
                    &targets,
                    &u_stars,
                    Some(&[1.0, -0.5]),
                    Some(&targets),
                    Some(&[0.5, 1.0]),
                    false,
                ) {
                    assert!(v.grad_targets.iter().all(|x| x.is_finite()));
                    assert!(v.grad_ctrlpts.iter().all(|x| x.is_finite()));
                }
            }
        }
        1 => {
            let deg_u = degree.min(3);
            let deg_v = ((data[5] as usize) % 3) + 1;
            let nu = (n_ctrl % 5).max(deg_u + 1);
            let nv = ((data[4] as usize >> 1) % 4).max(deg_v + 1);
            let (ctrlpts, rest) = read_f64_vec(rest, nu * nv * dim);
            let (ku, rest) = read_f64_vec(rest, nu + deg_u + 1);
            let (kv, rest) = read_f64_vec(rest, nv + deg_v + 1);
            let (weights, rest) = if rational {
                let (w, r) = read_f64_vec(rest, nu * nv);
                (Some(w), r)
            } else {
                (None, rest)
            };
            let (extra, _) = read_f64_vec(rest, 12);
            if let Ok(surf) = NurbsSurface::new(deg_u, deg_v, nu, nv, dim, ctrlpts, ku, kv, weights)
            {
                let (u0, u1) = surf.domain_u();
                let (v0, v1) = surf.domain_v();
                let u_mid = 0.5 * (u0 + u1);
                let v_mid = 0.5 * (v0 + v1);
                let us = [u0, u_mid, extra.first().copied().unwrap_or(u1)];
                let vs = [v0, v_mid, extra.get(1).copied().unwrap_or(v1)];
                let g_out = vec![1.0; us.len() * dim];
                if let Ok(v) = surface_eval_vjp(&surf, &us, &vs, &g_out) {
                    assert!(v.grad_u.iter().all(|x| x.is_finite()));
                    assert!(v.grad_v.iter().all(|x| x.is_finite()));
                    assert!(v.grad_ctrlpts.iter().all(|x| x.is_finite()));
                    if let Some(gw) = v.grad_weights {
                        assert!(gw.iter().all(|x| x.is_finite()));
                    }
                }

                let d_u = [0.1, -0.2, 0.3];
                let d_v = [-0.1, 0.2, -0.3];
                let d_p = vec![0.1; nu * nv * dim];
                let d_w = if surf.is_rational() {
                    Some(vec![0.05; nu * nv])
                } else {
                    None
                };
                if let Ok(j) = surface_eval_jvp(
                    &surf,
                    &us,
                    &vs,
                    Some(&d_u),
                    Some(&d_v),
                    Some(&d_p),
                    d_w.as_deref(),
                ) {
                    assert!(j.iter().all(|x| x.is_finite()));
                }

                let g_grid = vec![1.0; 2 * 2 * dim];
                if let Ok(v) = surface_eval_grid_vjp(&surf, &[u0, u_mid], &[v0, v_mid], &g_grid) {
                    assert!(v.grad_u.iter().all(|x| x.is_finite()));
                    assert!(v.grad_v.iter().all(|x| x.is_finite()));
                    assert!(v.grad_ctrlpts.iter().all(|x| x.is_finite()));
                    if let Some(gw) = v.grad_weights {
                        assert!(gw.iter().all(|x| x.is_finite()));
                    }
                }
                let g_s = vec![1.0; us.len() * dim];
                let g_su = vec![0.5; us.len() * dim];
                let g_sv = vec![-0.5; us.len() * dim];
                if let Ok(v) = surface_eval_ders1_vjp(&surf, &us, &vs, &g_s, &g_su, &g_sv) {
                    assert!(v.grad_u.iter().all(|x| x.is_finite()));
                    assert!(v.grad_v.iter().all(|x| x.is_finite()));
                    assert!(v.grad_ctrlpts.iter().all(|x| x.is_finite()));
                    if let Some(gw) = v.grad_weights {
                        assert!(gw.iter().all(|x| x.is_finite()));
                    }
                }

                let targets: Vec<f64> = (0..2 * dim)
                    .map(|i| extra.get(i).copied().unwrap_or(0.0))
                    .collect();
                if let Ok(v) = project_surface_distance_vjp(
                    &surf,
                    &targets,
                    &[u_mid, u0],
                    &[v_mid, v1],
                    &[1.0, -1.0],
                    true,
                ) {
                    assert!(v.grad_targets.iter().all(|x| x.is_finite()));
                    assert!(v.grad_ctrlpts.iter().all(|x| x.is_finite()));
                    if let Some(gw) = v.grad_weights {
                        assert!(gw.iter().all(|x| x.is_finite()));
                    }
                }
                if let Ok(v) = project_surface_vjp(
                    &surf,
                    &targets,
                    &[u_mid, u0],
                    &[v_mid, v1],
                    Some(&[1.0, 0.5]),
                    Some(&[-0.5, 1.0]),
                    Some(&targets),
                    Some(&[0.5, -0.5]),
                    false,
                ) {
                    assert!(v.grad_targets.iter().all(|x| x.is_finite()));
                    assert!(v.grad_ctrlpts.iter().all(|x| x.is_finite()));
                    if let Some(gw) = v.grad_weights {
                        assert!(gw.iter().all(|x| x.is_finite()));
                    }
                }
            }
        }
        _ => {
            let m = n_ctrl + ((data[5] as usize) % 6);
            let (pts, rest) = read_f64_vec(rest, m * dim);
            let (g_ctrl, rest) = read_f64_vec(rest, n_ctrl * dim);
            let (pw_raw, rest) = read_f64_vec(rest, m);
            let (extra, _) = read_f64_vec(rest, 2);
            let lam = extra.first().copied().unwrap_or(0.0);
            let pin = (data[4] & 2) != 0;
            let use_pw = (data[4] & 4) != 0 && pw_raw.len() == m;
            let pw_opt = use_pw.then_some(pw_raw.as_slice());
            if pts.len() == m * dim && g_ctrl.len() == n_ctrl * dim {
                if let Ok((plan, _)) = CurveLsqDiffPlan::from_points(
                    &pts,
                    dim,
                    degree,
                    n_ctrl,
                    ParamMethod::ChordLength,
                    pw_opt,
                    pin,
                    lam,
                    None,
                    None,
                ) {
                    if let Ok(s) = plan.solve(&pts, dim) {
                        assert!(s.iter().all(|x| x.is_finite()));
                    }
                    if let Ok(v) = plan.vjp(&g_ctrl, dim) {
                        assert!(v.iter().all(|x| x.is_finite()));
                    }
                }
            }

            let deg_u = degree.min(3);
            let deg_v = ((data[5] as usize) % 2) + 1;
            let nu_c = (n_ctrl % 4).max(deg_u + 1);
            let nv_c = ((data[4] as usize >> 2) % 3).max(deg_v + 1);
            let nu_p = nu_c + 1;
            let nv_p = nv_c + 1;
            if pts.len() >= nu_p * nv_p * dim {
                let grid = &pts[..nu_p * nv_p * dim];
                if let Ok((plan, _)) = SurfaceLsqDiffPlan::from_grid(
                    grid,
                    nu_p,
                    nv_p,
                    dim,
                    deg_u,
                    deg_v,
                    nu_c,
                    nv_c,
                    ParamMethod::ChordLength,
                    pin,
                    lam,
                    None,
                    None,
                    None,
                    None,
                ) {
                    if let Ok(s) = plan.solve(grid, dim) {
                        assert!(s.iter().all(|x| x.is_finite()));
                    }
                    let g_s = vec![1.0; nu_c * nv_c * dim];
                    if let Ok(v) = plan.vjp(&g_s, dim) {
                        assert!(v.iter().all(|x| x.is_finite()));
                    }
                }
            }
        }
    }
});
