use super::{
    approximate_surface, compute_surface_eval_errors, fit_scattered_surface, interpolate_surface,
    interpolate_surface_with_params, local_interpolate_surface, ScatteredReparamMode,
    ScatteredSurfaceFitOptions, SurfaceInitMode,
};
use crate::basis::Side;
use crate::error::NurbsError;
use crate::fitting::local::TangentMethod;
use crate::fitting::FitOptions;
use crate::knot::generate_uniform;
use crate::param::{parameterize_grid, ParamMethod};
use crate::surface::NurbsSurface;

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert!(!a.is_empty());
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            assert!(
                x.is_finite() && y.is_finite(),
                "non-finite comparison: {x}, {y}"
            );
            (x - y).abs()
        })
        .fold(0.0_f64, f64::max)
}

#[test]
fn test_a9_4_interpolate_surface_exact_grid_and_ctrlnet_recovery() {
    let nu = 5usize;
    let nv = 6usize;
    let dim = 3usize;
    let degree_u = 2usize;
    let degree_v = 3usize;

    let mut grid = Vec::with_capacity(nu * nv * dim);
    for k in 0..nu {
        let x = k as f64 * 1.2 + 0.1 * (k as f64).sin();
        for l in 0..nv {
            let y = l as f64 * 0.9;
            let z = 0.5 * (0.7 * x).sin() * (0.6 * y).cos() + 0.08 * x * y;
            grid.extend_from_slice(&[x, y, z]);
        }
    }

    let surf = interpolate_surface(
        &grid,
        nu,
        nv,
        dim,
        degree_u,
        degree_v,
        ParamMethod::ChordLength,
    )
    .unwrap();
    assert_eq!(surf.degree_u(), degree_u);
    assert_eq!(surf.degree_v(), degree_v);
    assert_eq!(surf.num_ctrlpts_u(), nu);
    assert_eq!(surf.num_ctrlpts_v(), nv);

    let (params_u, params_v) =
        parameterize_grid(&grid, nu, nv, dim, ParamMethod::ChordLength).unwrap();
    let (max_err, rms_err) =
        compute_surface_eval_errors(&surf, &params_u, &params_v, &grid).unwrap();
    assert!(max_err < 1e-12, "max_err={max_err}");
    assert!(rms_err < 1e-12, "rms_err={rms_err}");

    let knots_u = generate_uniform(degree_u, nu).unwrap();
    let knots_v = generate_uniform(degree_v, nv).unwrap();
    let mut ref_ctrlpts = Vec::with_capacity(nu * nv * dim);
    for i in 0..nu {
        for j in 0..nv {
            let x = i as f64 * 0.8 - 1.5;
            let y = j as f64 * 1.1 + 0.5;
            let z = ((i as f64 - 2.0).powi(2) - 0.4 * (j as f64 - 2.5).powi(2)) * 0.25;
            ref_ctrlpts.extend_from_slice(&[x, y, z]);
        }
    }
    let ref_surf = NurbsSurface::new(
        degree_u,
        degree_v,
        nu,
        nv,
        dim,
        ref_ctrlpts.clone(),
        knots_u.clone(),
        knots_v.clone(),
        None,
    )
    .unwrap();

    let sample_u: Vec<f64> = (0..nu).map(|k| k as f64 / (nu - 1) as f64).collect();
    let sample_v: Vec<f64> = (0..nv).map(|l| l as f64 / (nv - 1) as f64).collect();
    let sampled_grid = ref_surf.eval_grid(&sample_u, &sample_v).unwrap();
    let recovered = interpolate_surface_with_params(
        &sampled_grid,
        nu,
        nv,
        dim,
        degree_u,
        degree_v,
        &sample_u,
        &sample_v,
        &knots_u,
        &knots_v,
    )
    .unwrap();
    let ctrl_diff = max_abs_diff(recovered.ctrlpts(), &ref_ctrlpts);
    assert!(ctrl_diff < 1e-10, "ctrl_diff={ctrl_diff}");

    assert!(matches!(
        interpolate_surface(
            &grid[..3 * nv * dim],
            3,
            nv,
            dim,
            3,
            2,
            ParamMethod::Uniform
        ),
        Err(NurbsError::InvalidDegree {
            degree: 3,
            num_ctrlpts: 3
        })
    ));
    assert!(matches!(
        interpolate_surface(&grid, nu, nv, dim, 2, 6, ParamMethod::Uniform),
        Err(NurbsError::InvalidDegree {
            degree: 6,
            num_ctrlpts: 6
        })
    ));
}

#[test]
fn test_a9_7_approximate_surface_corners_exact_match_a9_4_and_poles() {
    let nu_pts = 7usize;
    let nv_pts = 8usize;
    let dim = 3usize;
    let degree_u = 2usize;
    let degree_v = 3usize;

    let mut grid = Vec::with_capacity(nu_pts * nv_pts * dim);
    for k in 0..nu_pts {
        let x = k as f64 * 0.7;
        for l in 0..nv_pts {
            let y = l as f64 * 0.6;
            let z = 0.4 * (0.8 * x).cos() + 0.3 * (0.9 * y).sin() + 0.05 * x * y;
            grid.extend_from_slice(&[x, y, z]);
        }
    }

    let opts = FitOptions::default();
    let exact_res = approximate_surface(
        &grid, nu_pts, nv_pts, dim, degree_u, degree_v, nu_pts, nv_pts, &opts,
    )
    .unwrap();
    let interp_surf = interpolate_surface(
        &grid,
        nu_pts,
        nv_pts,
        dim,
        degree_u,
        degree_v,
        opts.param_method,
    )
    .unwrap();
    let match_diff = max_abs_diff(exact_res.surface.ctrlpts(), interp_surf.ctrlpts());
    assert!(match_diff < 1e-11, "match_diff={match_diff}");
    assert!(
        exact_res.max_error < 1e-11,
        "max_error={}",
        exact_res.max_error
    );

    let approx_res =
        approximate_surface(&grid, nu_pts, nv_pts, dim, degree_u, degree_v, 4, 5, &opts).unwrap();
    assert_eq!(approx_res.surface.num_ctrlpts_u(), 4);
    assert_eq!(approx_res.surface.num_ctrlpts_v(), 5);
    assert!(approx_res.rms_error <= approx_res.max_error + 1e-15);

    let corners = [
        (0.0, 0.0, 0usize, 0usize),
        (0.0, 1.0, 0, nv_pts - 1),
        (1.0, 0.0, nu_pts - 1, 0),
        (1.0, 1.0, nu_pts - 1, nv_pts - 1),
    ];
    for (u, v, k, l) in corners {
        let ev = approx_res.surface.eval(u, v).unwrap();
        let off = (k * nv_pts + l) * dim;
        let err = max_abs_diff(&ev, &grid[off..off + dim]);
        assert!(err < 1e-12, "corner ({k},{l}) err={err}");
    }

    let smooth_opts = FitOptions {
        smoothing_lambda: 0.05,
        ..FitOptions::default()
    };
    let smooth_res = approximate_surface(
        &grid,
        nu_pts,
        nv_pts,
        dim,
        degree_u,
        degree_v,
        4,
        5,
        &smooth_opts,
    )
    .unwrap();
    assert!(smooth_res.max_error.is_finite());
    assert!(smooth_res.rms_error >= approx_res.rms_error - 1e-12);
    for (u, v, k, l) in corners {
        let ev = smooth_res.surface.eval(u, v).unwrap();
        let off = (k * nv_pts + l) * dim;
        let err = max_abs_diff(&ev, &grid[off..off + dim]);
        assert!(err < 1e-12, "smooth corner ({k},{l}) err={err}");
    }

    let unpinned_opts = FitOptions {
        pin_endpoints: false,
        smoothing_lambda: 0.01,
        ..FitOptions::default()
    };
    let unpinned_res = approximate_surface(
        &grid,
        nu_pts,
        nv_pts,
        dim,
        degree_u,
        degree_v,
        4,
        5,
        &unpinned_opts,
    )
    .unwrap();
    assert!(unpinned_res.max_error.is_finite());

    let pole_nu = 5usize;
    let pole_nv = 6usize;
    let mut pole_grid = Vec::with_capacity(pole_nu * pole_nv * dim);
    for k in 0..pole_nu {
        let r = k as f64 / (pole_nu - 1) as f64;
        let z = 1.0 - r * r;
        for l in 0..pole_nv {
            let theta = 0.5 * std::f64::consts::PI * (l as f64 / (pole_nv - 1) as f64);
            pole_grid.extend_from_slice(&[r * theta.cos(), r * theta.sin(), z]);
        }
    }
    let pole_res =
        approximate_surface(&pole_grid, pole_nu, pole_nv, dim, 2, 2, 4, 4, &opts).unwrap();
    for v_idx in 0..=4 {
        let v = v_idx as f64 / 4.0;
        let ev = pole_res.surface.eval(0.0, v).unwrap();
        let pole_err = max_abs_diff(&ev, &[0.0, 0.0, 1.0]);
        assert!(pole_err < 1e-12, "pole_err={pole_err} at v={v}");
    }
}

#[test]
fn test_a9_5_local_interpolate_surface_size_planar_c1_and_locality() {
    for method in [TangentMethod::Bessel, TangentMethod::Akima5Point] {
        for (nu, nv) in [(2usize, 2usize), (3, 3), (5, 6)] {
            let dim = 3usize;
            let mut planar_grid = Vec::with_capacity(nu * nv * dim);
            for k in 0..nu {
                for l in 0..nv {
                    let x = k as f64 * 1.1 + 0.2 * l as f64;
                    let y = l as f64 * 0.8 - 0.1 * k as f64;
                    let z = 2.0 * x - 3.0 * y + 5.0;
                    planar_grid.extend_from_slice(&[x, y, z]);
                }
            }
            let surf = local_interpolate_surface(&planar_grid, nu, nv, dim, method).unwrap();
            assert_eq!(surf.degree_u(), 3);
            assert_eq!(surf.degree_v(), 3);
            assert_eq!(surf.num_ctrlpts_u(), 2 * (nu - 1) + 2);
            assert_eq!(surf.num_ctrlpts_v(), 2 * (nv - 1) + 2);
            assert_eq!(surf.knots_u().len(), 2 * nu + 4);
            assert_eq!(surf.knots_v().len(), 2 * nv + 4);

            let (u_bar, v_bar) =
                parameterize_grid(&planar_grid, nu, nv, dim, ParamMethod::ChordLength).unwrap();
            for (k, &uk) in u_bar.iter().enumerate().take(nu - 1).skip(1) {
                assert_eq!(surf.knots_u()[2 * k + 2], uk);
                assert_eq!(surf.knots_u()[2 * k + 3], uk);
            }
            for (l, &vl) in v_bar.iter().enumerate().take(nv - 1).skip(1) {
                assert_eq!(surf.knots_v()[2 * l + 2], vl);
                assert_eq!(surf.knots_v()[2 * l + 3], vl);
            }

            let (max_err, _) =
                compute_surface_eval_errors(&surf, &u_bar, &v_bar, &planar_grid).unwrap();
            assert!(max_err < 1e-12, "planar max_err={max_err}");

            for i in 0..=8 {
                let u = i as f64 / 8.0;
                for j in 0..=8 {
                    let v = j as f64 / 8.0;
                    let pt = surf.eval(u, v).unwrap();
                    let plane_res = (pt[2] - (2.0 * pt[0] - 3.0 * pt[1] + 5.0)).abs();
                    assert!(plane_res < 1e-13, "plane_res={plane_res}");
                }
            }
        }

        let nu = 7usize;
        let nv = 7usize;
        let dim = 3usize;
        let mut curved_grid = Vec::with_capacity(nu * nv * dim);
        for k in 0..nu {
            let x = k as f64;
            for l in 0..nv {
                let y = l as f64;
                let z = 0.4 * (0.6 * x).sin() + 0.3 * (0.5 * y).cos();
                curved_grid.extend_from_slice(&[x, y, z]);
            }
        }

        let base_surf = local_interpolate_surface(&curved_grid, nu, nv, dim, method).unwrap();
        let (u_bar, v_bar) =
            parameterize_grid(&curved_grid, nu, nv, dim, ParamMethod::ChordLength).unwrap();
        let (max_err, _) =
            compute_surface_eval_errors(&base_surf, &u_bar, &v_bar, &curved_grid).unwrap();
        assert!(max_err < 1e-12, "curved max_err={max_err}");

        for &uk in &u_bar[1..(nu - 1)] {
            for &v_test in &[0.13, 0.47, 0.82] {
                let left = base_surf
                    .eval_ders_side(uk, v_test, 1, Side::Left, Side::Right)
                    .unwrap();
                let right = base_surf
                    .eval_ders_side(uk, v_test, 1, Side::Right, Side::Right)
                    .unwrap();
                let diff = max_abs_diff(&left, &right);
                assert!(diff < 1e-11, "C1 u-knot diff={diff} at uk={uk}, v={v_test}");
            }
        }
        for &vl in &v_bar[1..(nv - 1)] {
            for &u_test in &[0.17, 0.53, 0.89] {
                let left = base_surf
                    .eval_ders_side(u_test, vl, 1, Side::Right, Side::Left)
                    .unwrap();
                let right = base_surf
                    .eval_ders_side(u_test, vl, 1, Side::Right, Side::Right)
                    .unwrap();
                let diff = max_abs_diff(&left, &right);
                assert!(diff < 1e-11, "C1 v-knot diff={diff} at u={u_test}, vl={vl}");
            }
        }

        let mut perturbed_grid = curved_grid.clone();
        perturbed_grid[(5 * nv + 5) * dim + 2] += 0.75;
        let pert_surf = local_interpolate_surface(&perturbed_grid, nu, nv, dim, method).unwrap();
        let (pert_u, pert_v) =
            parameterize_grid(&perturbed_grid, nu, nv, dim, ParamMethod::ChordLength).unwrap();

        let ncp_v = base_surf.num_ctrlpts_v();
        for i in 0..4 {
            for j in 0..4 {
                let off = (i * ncp_v + j) * dim;
                let diff = max_abs_diff(
                    &base_surf.ctrlpts()[off..off + dim],
                    &pert_surf.ctrlpts()[off..off + dim],
                );
                assert!(diff < 1e-15, "distant patch ctrlpt ({i},{j}) diff={diff}");
            }
        }
        for s in [0.2, 0.5, 0.8] {
            for t in [0.25, 0.6, 0.85] {
                let p_base = base_surf.eval(s * u_bar[1], t * v_bar[1]).unwrap();
                let p_pert = pert_surf.eval(s * pert_u[1], t * pert_v[1]).unwrap();
                let diff = max_abs_diff(&p_base, &p_pert);
                assert!(diff < 1e-15, "distant patch eval ({s},{t}) diff={diff}");
            }
        }
    }
}

#[test]
fn test_fit_scattered_surface_held_out_exact_recovery_holes_and_invariance() {
    let mut grid = Vec::with_capacity(4 * 4 * 3);
    for i in 0..4 {
        let x = i as f64 / 3.0;
        for j in 0..4 {
            let y = j as f64 / 3.0;
            let z = 0.35 * (x - 0.4).powi(2) - 0.25 * (y - 0.5).powi(2) + 0.3 * x * y;
            grid.extend_from_slice(&[x, y, z]);
        }
    }
    let gt = interpolate_surface(&grid, 4, 4, 3, 3, 3, ParamMethod::Uniform).unwrap();

    let mut state = 0x1234_5678_9abc_def0_u64;
    let mut next_u01 = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };

    let mut us_gt = vec![0.0, 0.0, 1.0, 1.0];
    let mut vs_gt = vec![0.0, 1.0, 0.0, 1.0];
    for _ in 0..450 {
        let u = next_u01();
        let v = next_u01();
        let r2 = (u - 0.5).powi(2) + (v - 0.5).powi(2);
        if r2 < 0.14 * 0.14 {
            continue;
        }
        us_gt.push(u);
        vs_gt.push(v);
    }
    let pts = gt.eval_batch(&us_gt, &vs_gt).unwrap();

    let held_u: Vec<f64> = (0..13).map(|i| 0.05 + 0.9 * i as f64 / 12.0).collect();
    let held_v: Vec<f64> = (0..13).map(|j| 0.05 + 0.9 * j as f64 / 12.0).collect();
    let held_pts = gt.eval_grid(&held_u, &held_v).unwrap();

    for &(scale, shift) in &[(1.0, 0.0), (1e-5, 0.0), (1e5, 0.0), (1.0, 1e4)] {
        let mut t_pts = Vec::with_capacity(pts.len());
        for &c in &pts {
            t_pts.push(c * scale + shift);
        }
        let mut t_held = Vec::with_capacity(held_pts.len());
        for &c in &held_pts {
            t_held.push(c * scale + shift);
        }
        let opts = ScatteredSurfaceFitOptions {
            init_mode: SurfaceInitMode::Auto,
            smoothing_lambda: 0.0,
            reparam: ScatteredReparamMode::Sdm,
            max_iter: 30,
            tol: 1e-10,
        };
        let res =
            fit_scattered_surface(&t_pts, 3, 2, 2, 3, 3, Some(&opts), None, None, None, None, None)
                .unwrap();
        assert!(
            res.converged,
            "scale={scale} shift={shift} not converged: max={} rms={} iters={}",
            res.max_error, res.rms_error, res.iterations
        );
        let proj = res.surface.project_points_batch(&t_held, None).unwrap();
        assert_eq!(proj.distances.len(), t_held.len() / 3);
        assert!(!proj.distances.is_empty());
        let max_held = proj.distances.into_iter().fold(0.0_f64, |max, distance| {
            assert!(distance.is_finite() && distance >= 0.0);
            max.max(distance)
        });
        assert!(
            max_held / scale < 1e-9,
            "scale={scale} shift={shift} held-out max_err/scale={}",
            max_held / scale
        );
    }
}

#[test]
fn test_fit_scattered_surface_cylinder_sphere_giant_hole_and_validation() {
    let mut cyl_pts = Vec::new();
    for i in 0..16 {
        let theta = 2.2 + 2.4 * (i as f64 / 15.0);
        for j in 0..10 {
            let z = -0.5 + 2.0 * (j as f64 / 9.0);
            cyl_pts.extend_from_slice(&[theta.cos(), theta.sin(), z]);
        }
    }
    let cyl_opts = ScatteredSurfaceFitOptions {
        init_mode: SurfaceInitMode::Cylinder,
        smoothing_lambda: 0.0,
        reparam: ScatteredReparamMode::Sdm,
        max_iter: 20,
        tol: 1e-9,
    };
    let cyl_res = fit_scattered_surface(
        &cyl_pts,
        3,
        3,
        2,
        8,
        4,
        Some(&cyl_opts),
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(cyl_res.max_error < 1e-3, "cyl max_error={}", cyl_res.max_error);

    let mut sph_pts = Vec::new();
    for i in 0..14 {
        let phi = -0.8 + 1.6 * (i as f64 / 13.0);
        for j in 0..14 {
            let el = -0.7 + 1.4 * (j as f64 / 13.0);
            sph_pts.extend_from_slice(&[el.cos() * phi.cos(), el.cos() * phi.sin(), el.sin()]);
        }
    }
    let sph_opts = ScatteredSurfaceFitOptions {
        init_mode: SurfaceInitMode::Sphere,
        smoothing_lambda: 0.0,
        reparam: ScatteredReparamMode::Tdm,
        max_iter: 20,
        tol: 1e-9,
    };
    let sph_res = fit_scattered_surface(
        &sph_pts,
        3,
        3,
        3,
        6,
        6,
        Some(&sph_opts),
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(sph_res.max_error < 1e-3, "sph max_error={}", sph_res.max_error);

    let mut hole_pts = Vec::new();
    for i in 0..15 {
        let x = i as f64 / 14.0;
        for j in 0..15 {
            let y = j as f64 / 14.0;
            if (x - 0.5).abs() < 0.32 && (y - 0.5).abs() < 0.32 {
                continue;
            }
            hole_pts.extend_from_slice(&[x, y, 0.2 * x - 0.1 * y + 0.5]);
        }
    }
    let hole_res = fit_scattered_surface(
        &hole_pts,
        3,
        2,
        2,
        8,
        8,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(hole_res.max_error < 1e-10, "giant hole plane err={}", hole_res.max_error);

    assert!(matches!(
        fit_scattered_surface(&[], 3, 2, 2, 4, 4, None, None, None, None, None, None),
        Err(NurbsError::EmptyControlPoints)
    ));
    assert!(matches!(
        fit_scattered_surface(
            &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            2,
            2,
            2,
            4,
            4,
            Some(&ScatteredSurfaceFitOptions {
                init_mode: SurfaceInitMode::Cylinder,
                reparam: ScatteredReparamMode::Pdm,
                ..Default::default()
            }),
            None,
            None,
            None,
            None,
            None,
        ),
        Err(NurbsError::InvalidParameters { .. })
    ));
    assert!(matches!(
        fit_scattered_surface(
            &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            2,
            1,
            1,
            2,
            2,
            Some(&ScatteredSurfaceFitOptions {
                init_mode: SurfaceInitMode::Plane,
                reparam: ScatteredReparamMode::Sdm,
                ..Default::default()
            }),
            None,
            None,
            None,
            None,
            None,
        ),
        Err(NurbsError::InvalidParameters { .. })
    ));
    assert!(matches!(
        fit_scattered_surface(
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.2],
            3,
            2,
            2,
            150_000,
            150_000,
            None,
            None,
            None,
            None,
            None,
            None,
        ),
        Err(NurbsError::InvalidRange { .. })
    ));
    let init_3d = NurbsSurface::new(
        1,
        1,
        2,
        2,
        3,
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
        vec![0.0, 0.0, f64::from_bits(1), f64::from_bits(1)],
        vec![0.0, 0.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let err_dim = fit_scattered_surface(
        &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        2,
        1,
        1,
        2,
        2,
        None,
        None,
        None,
        Some(&init_3d),
        None,
        None,
    )
    .unwrap_err();
    assert!(matches!(
        err_dim,
        NurbsError::InvalidParameters {
            reason: "initial_surface dimension must match points dimension"
        }
    ));
    let mut sub_pts = Vec::with_capacity(60 * 3);
    for i in 0..10 {
        for j in 0..6 {
            let u = i as f64 / 9.0;
            let v = j as f64 / 5.0;
            sub_pts.extend_from_slice(&[u, v, 0.2 * u * v]);
        }
    }
    let sub_res = fit_scattered_surface(
        &sub_pts,
        3,
        2,
        2,
        3,
        3,
        Some(&ScatteredSurfaceFitOptions {
            reparam: ScatteredReparamMode::Sdm,
            max_iter: 5,
            ..Default::default()
        }),
        None,
        None,
        Some(&init_3d),
        None,
        None,
    )
    .unwrap();
    assert_eq!(sub_res.surface.ctrlpts().len(), 3 * 3 * 3);
    assert!(sub_res.surface.ctrlpts().iter().all(|v| v.is_finite()));

    let mut plane_pts = Vec::with_capacity(200 * 3);
    for i in 0..20 {
        for j in 0..10 {
            let u = (i as f64 + 0.5) / 20.0;
            let v = (j as f64 + 0.5) / 10.0;
            plane_pts.extend_from_slice(&[u, v, 0.5 * u - 0.3 * v + 1.0]);
        }
    }
    let k_tiny = vec![0.0, 0.0, 0.0, 1e-160, 1.0, 1.0, 1.0];
    for lam in [0.0, 1e-6] {
        let r_dt = fit_scattered_surface(
            &plane_pts,
            3,
            2,
            2,
            4,
            4,
            Some(&ScatteredSurfaceFitOptions {
                init_mode: SurfaceInitMode::Plane,
                smoothing_lambda: lam,
                reparam: ScatteredReparamMode::None,
                ..Default::default()
            }),
            None,
            None,
            None,
            Some(&k_tiny),
            Some(&k_tiny),
        )
        .unwrap();
        assert_eq!(r_dt.surface.ctrlpts().len(), 4 * 4 * 3);
        assert!(r_dt.surface.ctrlpts().iter().all(|v| v.is_finite()));
        assert!(r_dt.max_error < 1e-6);
    }

    let r_big_lam = fit_scattered_surface(
        &sub_pts,
        3,
        3,
        3,
        5,
        5,
        Some(&ScatteredSurfaceFitOptions {
            init_mode: SurfaceInitMode::Auto,
            smoothing_lambda: 1e15,
            reparam: ScatteredReparamMode::Sdm,
            max_iter: 10,
            ..Default::default()
        }),
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(r_big_lam.surface.ctrlpts().len(), 5 * 5 * 3);
    assert!(r_big_lam.surface.ctrlpts().iter().all(|v| v.is_finite()));
    assert!(r_big_lam.max_error < 0.1);

    let mut parab_pts = Vec::with_capacity(200 * 3);
    for i in 0..20 {
        for j in 0..10 {
            let u = (i as f64 + 0.5) / 20.0;
            let v = (j as f64 + 0.5) / 10.0;
            parab_pts.extend_from_slice(&[u, v, 0.3 * u * u - 0.2 * v * v + 0.1 * u * v]);
        }
    }
    let ku_fillet = vec![0.0, 0.0, 0.0, 1e-4, 1.0, 1.0, 1.0];
    let kv_unif = vec![0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0];
    for lam in [1e-3, 1e-2, 1e-1, 1.0, 1e15] {
        let r_fil = fit_scattered_surface(
            &parab_pts,
            3,
            2,
            2,
            4,
            4,
            Some(&ScatteredSurfaceFitOptions {
                init_mode: SurfaceInitMode::Plane,
                smoothing_lambda: lam,
                reparam: ScatteredReparamMode::None,
                ..Default::default()
            }),
            None,
            None,
            None,
            Some(&ku_fillet),
            Some(&kv_unif),
        )
        .unwrap();
        assert!(r_fil.max_error < 0.1, "fillet lam={lam}: {}", r_fil.max_error);
        assert_eq!(r_fil.surface.ctrlpts().len(), 4 * 4 * 3);
        let max_cp = r_fil.surface.ctrlpts().iter().fold(0.0_f64, |acc, &v| {
            assert!(v.is_finite());
            acc.max(v.abs())
        });
        assert!(max_cp < 5.0, "fillet lam={lam}: max_cp={max_cp}");
    }

    let k1_tiny = vec![0.0, 0.0, 1e-200, 1.0, 1.0];
    let r_bilin_tiny = fit_scattered_surface(
        &plane_pts,
        3,
        1,
        1,
        3,
        3,
        Some(&ScatteredSurfaceFitOptions {
            init_mode: SurfaceInitMode::Plane,
            smoothing_lambda: 1e15,
            reparam: ScatteredReparamMode::None,
            ..Default::default()
        }),
        None,
        None,
        None,
        Some(&k1_tiny),
        Some(&k1_tiny),
    )
    .unwrap();
    assert_eq!(r_bilin_tiny.surface.ctrlpts().len(), 3 * 3 * 3);
    let max_cp_b = r_bilin_tiny
        .surface
        .ctrlpts()
        .iter()
        .fold(0.0_f64, |acc, &v| {
            assert!(v.is_finite());
            acc.max(v.abs())
        });
    assert!(r_bilin_tiny.max_error < 1.0 && max_cp_b < 2.0);
}
