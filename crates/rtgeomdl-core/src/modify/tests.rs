use super::*;
use crate::conics::make_nurbs_circle;
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::fitting::approximate::CurveConstraint;
use crate::surface::NurbsSurface;

fn sample_cubic_curve() -> NurbsCurve {
    let ctrlpts = vec![
        0.0, 0.0, 0.0, 1.0, 2.0, 0.5, 2.0, 3.0, -0.5, 3.5, 1.0, 1.0, 5.0, 2.0, 0.0, 6.0, 0.0, 0.5,
        7.0, -1.0, 0.0,
    ];
    let knots = vec![0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0];
    let weights = vec![1.0, 1.2, 0.8, 1.5, 0.9, 1.1, 1.0];
    NurbsCurve::new(3, 3, ctrlpts, knots, Some(weights)).unwrap()
}

fn sample_bicubic_surface(rational: bool) -> NurbsSurface {
    let nu = 6;
    let nv = 6;
    let mut ctrlpts = Vec::with_capacity(nu * nv * 3);
    let mut weights = Vec::with_capacity(nu * nv);
    for i in 0..nu {
        for j in 0..nv {
            let x = i as f64;
            let y = j as f64;
            let z = 0.4 * ((i as f64) * 0.7).sin() + 0.3 * ((j as f64) * 0.9).cos() + 0.1 * x * y;
            ctrlpts.extend_from_slice(&[x, y, z]);
            let w = 0.8 + 0.15 * ((i + 2 * j) % 5) as f64;
            weights.push(w);
        }
    }
    let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0, 1.0, 1.0];
    NurbsSurface::new(
        3,
        3,
        nu,
        nv,
        3,
        ctrlpts,
        knots.clone(),
        knots,
        if rational { Some(weights) } else { None },
    )
    .unwrap()
}

#[test]
fn test_s11_2_reposition_point_exact_and_local() {
    let crv = sample_cubic_curve();
    let u_bar = 0.5;
    let orig = crv.eval(u_bar).unwrap();
    let target = [orig[0] + 0.3, orig[1] - 0.4, orig[2] + 0.2];
    let moved = reposition_point(&crv, u_bar, 4, &target).unwrap();

    let hit = moved.eval(u_bar).unwrap();
    for d in 0..3 {
        assert!((hit[d] - target[d]).abs() < 1e-12);
    }

    let u_outside = 0.05;
    let p_before = crv.eval(u_outside).unwrap();
    let p_after = moved.eval(u_outside).unwrap();
    for d in 0..3 {
        assert!((p_before[d] - p_after[d]).abs() < 1e-15);
    }

    assert!(matches!(
        reposition_point(&crv, 0.05, 6, &target),
        Err(NurbsError::InvalidRange { .. })
    ));
}

#[test]
fn test_s11_3_1_and_s11_3_2_weight_modification_invariants_and_bounds() {
    let crv = sample_cubic_curve();
    let u_bar = 0.5;
    let c0 = crv.eval(u_bar).unwrap();
    let pk = &crv.ctrlpts()[4 * 3..5 * 3];

    for &alpha in &[0.35, -0.1] {
        let mod_crv = modify_weight(&crv, u_bar, 4, alpha).unwrap();
        let c1 = mod_crv.eval(u_bar).unwrap();
        for d in 0..3 {
            let expected = (1.0 - alpha) * c0[d] + alpha * pk[d];
            assert!((c1[d] - expected).abs() < 1e-12);
        }
        let p_out0 = crv.eval(0.05).unwrap();
        let p_out1 = mod_crv.eval(0.05).unwrap();
        for d in 0..3 {
            assert!((p_out0[d] - p_out1[d]).abs() < 1e-15);
        }
    }

    assert!(matches!(
        modify_weight(&crv, u_bar, 3, 1.0),
        Err(NurbsError::InvalidRange { .. })
    ));
    assert!(matches!(
        modify_weight(&crv, u_bar, 3, -10.0),
        Err(NurbsError::InvalidRange { .. })
    ));

    let k = 3;
    let p_k = &crv.ctrlpts()[k * 3..(k + 1) * 3];
    let p_k1 = &crv.ctrlpts()[(k + 1) * 3..(k + 2) * 3];
    let beta = 0.08;
    let mod2 = modify_two_weights(&crv, u_bar, k, beta).unwrap();
    let c2 = mod2.eval(u_bar).unwrap();
    for d in 0..3 {
        let expected = c0[d] + beta * (p_k[d] - p_k1[d]);
        assert!((c2[d] - expected).abs() < 1e-12);
    }

    assert!(matches!(
        modify_two_weights(&crv, u_bar, k, 2.0),
        Err(NurbsError::InvalidRange { .. })
    ));
}

#[test]
fn test_s11_5_constrained_modify_exact_and_singular_guard() {
    let crv = sample_cubic_curve();
    let u1 = 0.3;
    let u2 = 0.7;
    let p1 = crv.eval(u1).unwrap();
    let d2 = crv.eval_ders(u2, 1).unwrap();
    let target_p1 = vec![p1[0] + 0.15, p1[1] + 0.25, p1[2] - 0.1];
    let target_d2 = vec![d2[3] + 0.2, d2[4] - 0.1, d2[5] + 0.05];

    let constraints = vec![
        CurveConstraint::Point {
            param: u1,
            coords: target_p1.clone(),
        },
        CurveConstraint::FirstDeriv {
            param: u2,
            deriv: target_d2.clone(),
        },
    ];
    let modified = constrained_modify(&crv, &constraints).unwrap();
    let hit_p1 = modified.eval(u1).unwrap();
    let hit_d2 = modified.eval_ders(u2, 1).unwrap();
    for d in 0..3 {
        assert!((hit_p1[d] - target_p1[d]).abs() < 1e-12);
        assert!((hit_d2[3 + d] - target_d2[d]).abs() < 1e-12);
    }

    let circle = make_nurbs_circle(&[0.0, 0.0], &[1.0, 0.0], &[0.0, 1.0], 1.0, 0.0, 1.5).unwrap();
    let c_mid = circle.eval(0.5).unwrap();
    let moved_circle = constrained_modify(
        &circle,
        &[CurveConstraint::Point {
            param: 0.5,
            coords: vec![c_mid[0] + 0.1, c_mid[1] + 0.1],
        }],
    )
    .unwrap();
    let hit_circle = moved_circle.eval(0.5).unwrap();
    assert!((hit_circle[0] - (c_mid[0] + 0.1)).abs() < 1e-12);
    assert!((hit_circle[1] - (c_mid[1] + 0.1)).abs() < 1e-12);

    let conflicting = vec![
        CurveConstraint::Point {
            param: 0.5,
            coords: vec![1.0, 2.0, 3.0],
        },
        CurveConstraint::Point {
            param: 0.5,
            coords: vec![4.0, 5.0, 6.0],
        },
    ];
    assert!(matches!(
        constrained_modify(&crv, &conflicting),
        Err(NurbsError::SingularSystem { .. })
    ));
}

#[test]
fn test_s11_surface_reposition_weight_and_constrained() {
    for &rational in &[false, true] {
        let srf = sample_bicubic_surface(rational);
        let (u_bar, v_bar) = (0.7, 0.7);
        let (idx_u, idx_v) = (4, 4);
        let orig = srf.eval(u_bar, v_bar).unwrap();
        let target = [orig[0] + 0.25, orig[1] - 0.35, orig[2] + 0.45];

        let moved = reposition_surface_point(&srf, u_bar, v_bar, idx_u, idx_v, &target).unwrap();
        let hit = moved.eval(u_bar, v_bar).unwrap();
        for d in 0..3 {
            assert!((hit[d] - target[d]).abs() < 1e-12);
        }

        let out_before = srf.eval(0.05, 0.05).unwrap();
        let out_after = moved.eval(0.05, 0.05).unwrap();
        for d in 0..3 {
            assert!((out_before[d] - out_after[d]).abs() < 1e-15);
        }

        assert!(matches!(
            reposition_surface_point(&srf, 0.05, 0.05, 5, 5, &target),
            Err(NurbsError::InvalidRange { .. })
        ));

        let nv = srf.num_ctrlpts_v();
        let pk_off = (idx_u * nv + idx_v) * 3;
        let pk = &srf.ctrlpts()[pk_off..pk_off + 3];
        for &alpha in &[0.3, -0.05] {
            let mod_srf = modify_surface_weight(&srf, u_bar, v_bar, idx_u, idx_v, alpha).unwrap();
            let s1 = mod_srf.eval(u_bar, v_bar).unwrap();
            for d in 0..3 {
                let expected = (1.0 - alpha) * orig[d] + alpha * pk[d];
                assert!((s1[d] - expected).abs() < 1e-12);
            }
            let out_w = mod_srf.eval(0.05, 0.05).unwrap();
            for d in 0..3 {
                assert!((out_before[d] - out_w[d]).abs() < 1e-15);
            }
        }

        assert!(matches!(
            modify_surface_weight(&srf, u_bar, v_bar, idx_u, idx_v, 1.0),
            Err(NurbsError::InvalidRange { .. })
        ));
        assert!(matches!(
            modify_surface_weight(&srf, u_bar, v_bar, idx_u, idx_v, -10.0),
            Err(NurbsError::InvalidRange { .. })
        ));
        assert!(matches!(
            modify_surface_weight(&srf, 0.05, 0.05, 5, 5, 0.2),
            Err(NurbsError::InvalidRange { .. })
        ));

        let p1 = srf.eval(0.25, 0.3).unwrap();
        let d_u = srf.eval_ders(0.6, 0.4, 1).unwrap();
        let d_v = srf.eval_ders(0.4, 0.7, 1).unwrap();
        let d_uv = srf.eval_ders(0.55, 0.55, 2).unwrap();

        let t_p1 = vec![p1[0] + 0.1, p1[1] - 0.15, p1[2] + 0.2];
        let t_du = vec![d_u[2 * 3] + 0.25, d_u[2 * 3 + 1] - 0.1, d_u[2 * 3 + 2] + 0.3];
        let t_dv = vec![d_v[3] - 0.2, d_v[4] + 0.15, d_v[5] - 0.25];
        let t_duv = vec![
            d_uv[(3 + 1) * 3] + 0.1,
            d_uv[(3 + 1) * 3 + 1] - 0.05,
            d_uv[(3 + 1) * 3 + 2] + 0.2,
        ];

        let constraints = vec![
            SurfaceConstraint {
                u: 0.25,
                v: 0.3,
                order_u: 0,
                order_v: 0,
                target: t_p1.clone(),
            },
            SurfaceConstraint {
                u: 0.6,
                v: 0.4,
                order_u: 1,
                order_v: 0,
                target: t_du.clone(),
            },
            SurfaceConstraint {
                u: 0.4,
                v: 0.7,
                order_u: 0,
                order_v: 1,
                target: t_dv.clone(),
            },
            SurfaceConstraint {
                u: 0.55,
                v: 0.55,
                order_u: 1,
                order_v: 1,
                target: t_duv.clone(),
            },
        ];

        let constrained = constrained_modify_surface(&srf, &constraints).unwrap();
        let hit_p1 = constrained.eval(0.25, 0.3).unwrap();
        let hit_du = constrained.eval_ders(0.6, 0.4, 1).unwrap();
        let hit_dv = constrained.eval_ders(0.4, 0.7, 1).unwrap();
        let hit_duv = constrained.eval_ders(0.55, 0.55, 2).unwrap();

        for d in 0..3 {
            assert!((hit_p1[d] - t_p1[d]).abs() < 1e-11);
            assert!((hit_du[2 * 3 + d] - t_du[d]).abs() < 1e-11);
            assert!((hit_dv[3 + d] - t_dv[d]).abs() < 1e-11);
            assert!((hit_duv[(3 + 1) * 3 + d] - t_duv[d]).abs() < 1e-11);
        }

        let conflicting = vec![
            SurfaceConstraint {
                u: 0.5,
                v: 0.5,
                order_u: 0,
                order_v: 0,
                target: vec![1.0, 2.0, 3.0],
            },
            SurfaceConstraint {
                u: 0.5,
                v: 0.5,
                order_u: 0,
                order_v: 0,
                target: vec![4.0, 5.0, 6.0],
            },
        ];
        assert!(matches!(
            constrained_modify_surface(&srf, &conflicting),
            Err(NurbsError::SingularSystem { .. })
        ));
    }
}

#[test]
fn test_s11_4_warp_flatten_and_bend_curve_and_surface() {
    let crv = sample_cubic_curve();
    let srf = sample_bicubic_surface(true);

    let z0 = 0.25;
    let flat_crv =
        flatten_curve_to_plane(&crv, 0.2, 0.8, &[0.0, 0.0, z0], &[0.0, 0.0, 2.0], true).unwrap();
    for &u in &[0.45, 0.5, 0.55] {
        let pt = flat_crv.eval(u).unwrap();
        assert!((pt[2] - z0).abs() < 1e-14, "u={u}, z={}", pt[2]);
    }
    for &u in &[0.0, 0.05, 0.15, 0.85, 0.95, 1.0] {
        let before = crv.eval(u).unwrap();
        let after = flat_crv.eval(u).unwrap();
        for d in 0..3 {
            assert!((before[d] - after[d]).abs() < 1e-14);
        }
    }
    assert!(matches!(
        flatten_curve_to_plane(&crv, 0.2, 0.8, &[0.0, 0.0, z0], &[0.0, 0.0, 0.0], true),
        Err(NurbsError::InvalidRange { .. })
    ));

    let flat_srf = flatten_surface_to_plane(
        &srf,
        (0.2, 0.8),
        (0.2, 0.8),
        &[0.0, 0.0, z0],
        &[0.0, 0.0, -3.0],
        true,
    )
    .unwrap();
    for &u in &[0.45, 0.5, 0.55] {
        for &v in &[0.45, 0.5, 0.55] {
            let pt = flat_srf.eval(u, v).unwrap();
            assert!((pt[2] - z0).abs() < 1e-14, "u={u}, v={v}, z={}", pt[2]);
        }
    }
    for &(u, v) in &[(0.05, 0.5), (0.95, 0.5), (0.5, 0.05), (0.5, 0.95), (0.1, 0.9)] {
        let before = srf.eval(u, v).unwrap();
        let after = flat_srf.eval(u, v).unwrap();
        for d in 0..3 {
            assert!((before[d] - after[d]).abs() < 1e-14);
        }
    }
    assert!(matches!(
        flatten_surface_to_plane(
            &srf,
            (0.2, 0.8),
            (0.2, 0.8),
            &[0.0, 0.0, z0],
            &[0.0, 0.0, 0.0],
            true
        ),
        Err(NurbsError::InvalidRange { .. })
    ));

    let warped_crv = warp_curve(&crv, 0.2, 0.8, &[0.0, 0.0, 1.0], 1.5, 6).unwrap();
    let mid_before = crv.eval(0.5).unwrap();
    let mid_after = warped_crv.eval(0.5).unwrap();
    assert!((mid_after[2] - mid_before[2]) > 0.5);
    assert!((mid_after[0] - mid_before[0]).abs() < 1e-14);
    for &u in &[0.0, 0.05, 0.19, 0.81, 0.95, 1.0] {
        let before = crv.eval(u).unwrap();
        let after = warped_crv.eval(u).unwrap();
        for d in 0..3 {
            assert!((before[d] - after[d]).abs() < 1e-14);
        }
    }

    let warped_srf = warp_surface(&srf, (0.2, 0.8), (0.2, 0.8), &[0.0, 0.0, 2.0], 1.2, 6, 6).unwrap();
    let smid_before = srf.eval(0.5, 0.5).unwrap();
    let smid_after = warped_srf.eval(0.5, 0.5).unwrap();
    assert!((smid_after[2] - smid_before[2]) > 0.3);
    assert!((smid_after[0] - smid_before[0]).abs() < 1e-14);
    for &(u, v) in &[(0.1, 0.5), (0.9, 0.5), (0.5, 0.1), (0.5, 0.9), (0.05, 0.95)] {
        let before = srf.eval(u, v).unwrap();
        let after = warped_srf.eval(u, v).unwrap();
        for d in 0..3 {
            assert!((before[d] - after[d]).abs() < 1e-14);
        }
    }

    let attractor = [3.5, 1.5, 5.0];
    let bent_crv = bend_curve(&crv, 0.2, 0.8, &attractor, 0.6, 6).unwrap();
    let bmid_after = bent_crv.eval(0.5).unwrap();
    assert!((bmid_after[2] - mid_before[2]) > 0.5);
    for &u in &[0.0, 0.1, 0.19, 0.81, 0.9, 1.0] {
        let before = crv.eval(u).unwrap();
        let after = bent_crv.eval(u).unwrap();
        for d in 0..3 {
            assert!((before[d] - after[d]).abs() < 1e-14);
        }
    }
    assert!(matches!(
        bend_curve(&crv, 0.2, 0.8, &attractor, -0.1, 4),
        Err(NurbsError::InvalidRange { .. })
    ));
    assert!(matches!(
        bend_curve(&crv, 0.2, 0.8, &attractor, 1.1, 4),
        Err(NurbsError::InvalidRange { .. })
    ));

    let bent_srf = bend_surface(&srf, (0.2, 0.8), (0.2, 0.8), &[2.5, 2.5, 6.0], 0.7, 6, 6).unwrap();
    let bsmid_after = bent_srf.eval(0.5, 0.5).unwrap();
    assert!((bsmid_after[2] - smid_before[2]) > 0.5);
    for &(u, v) in &[(0.1, 0.5), (0.9, 0.5), (0.5, 0.1), (0.5, 0.9), (0.05, 0.05)] {
        let before = srf.eval(u, v).unwrap();
        let after = bent_srf.eval(u, v).unwrap();
        for d in 0..3 {
            assert!((before[d] - after[d]).abs() < 1e-14);
        }
    }
    assert!(matches!(
        bend_surface(&srf, (0.2, 0.8), (0.2, 0.8), &[2.5, 2.5, 6.0], -0.01, 4, 4),
        Err(NurbsError::InvalidRange { .. })
    ));
    assert!(matches!(
        bend_surface(&srf, (0.2, 0.8), (0.2, 0.8), &[2.5, 2.5, 6.0], 1.5, 4, 4),
        Err(NurbsError::InvalidRange { .. })
    ));

    let dense_crv = crv
        .refine_knots(&[0.25, 0.3, 0.35, 0.4, 0.45, 0.55, 0.6, 0.65, 0.7])
        .unwrap();
    let flat_exact =
        flatten_curve_to_plane(&dense_crv, 0.2, 0.8, &[0.0, 0.0, z0], &[0.0, 0.0, 1.0], false)
            .unwrap();
    let warp_exact = warp_curve(&dense_crv, 0.2, 0.8, &[0.0, 0.0, 1.0], 1.0, 0).unwrap();
    let bend_exact = bend_curve(&dense_crv, 0.2, 0.8, &attractor, 0.5, 0).unwrap();
    for &u in &[0.0, 0.05, 0.15, 0.19, 0.81, 0.9, 1.0] {
        let base = dense_crv.eval(u).unwrap();
        assert_eq!(flat_exact.eval(u).unwrap(), base);
        assert_eq!(warp_exact.eval(u).unwrap(), base);
        assert_eq!(bend_exact.eval(u).unwrap(), base);
    }
}

#[test]
fn validation_197_surface_close_constraints() {
    check_surface_minimum_displacement(1.0);
}

#[test]
fn validation_197_surface_short_span() {
    check_surface_minimum_displacement(2_f64.powi(-520));
}

fn check_surface_minimum_displacement(width: f64) {
    let surface = NurbsSurface::new(
        1,
        1,
        2,
        2,
        2,
        vec![0.0; 8],
        vec![0.0, 0.0, width, width],
        vec![0.0, 0.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let delta = 2_f64.powi(-30);
    let constraints = if width == 1.0 {
        vec![
            SurfaceConstraint {
                u: 0.5 - delta,
                v: 0.5,
                order_u: 0,
                order_v: 0,
                target: vec![1.0 - 2.0 * delta, -2.0 - 3.0 * delta],
            },
            SurfaceConstraint {
                u: 0.5 + delta,
                v: 0.5,
                order_u: 0,
                order_v: 0,
                target: vec![1.0 + 2.0 * delta, -2.0 + 3.0 * delta],
            },
        ]
    } else {
        vec![SurfaceConstraint {
            u: width * 0.5,
            v: 0.5,
            order_u: 1,
            order_v: 0,
            target: vec![2.0 / width, 3.0 / width],
        }]
    };
    // The constraint right singular vectors are the normalized constant
    // and U-antisymmetric vectors. The V-antisymmetric modes are null.
    let mean = if width == 1.0 { [1.0, -2.0] } else { [0.0; 2] };
    let result = constrained_modify_surface(&surface, &constraints).unwrap();
    let slope = [2.0, 3.0];
    let coeff_tol = if width == 1.0 { 5e-7 } else { 2e-15 };
    for (i, row) in result.ctrlpts().chunks_exact(2).enumerate() {
        for d in 0..2 {
            let expected = mean[d] + (if i < 2 { -0.5 } else { 0.5 }) * slope[d];
            assert!((row[d] - expected).abs() < coeff_tol, "{width}: {row:?}");
        }
    }
    for c in constraints {
        let t = c.u / width;
        for d in 0..2 {
            let p = result.ctrlpts();
            let left = 0.5 * (p[d] + p[2 + d]);
            let right = 0.5 * (p[4 + d] + p[6 + d]);
            let (actual, expected) = if c.order_u == 0 {
                ((1.0 - t) * left + t * right, c.target[d])
            } else {
                (right - left, width * c.target[d])
            };
            assert!(
                (actual - expected).abs() < 3e-15,
                "{width}: {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn validation_197_local_support_minimum_displacement() {
    // A degree-one, multi-span 5x4 net. The first two sites share two
    // control sites. The third is disjoint and has only one nonzero basis.
    let knots_u = vec![0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0];
    let knots_v = vec![0.0, 0.0, 0.25, 0.75, 1.0, 1.0];
    let old = vec![-0.0_f64; 40];
    let surface = NurbsSurface::new(1, 1, 5, 4, 2, old.clone(), knots_u, knots_v, None).unwrap();
    let constraints = [
        SurfaceConstraint {
            u: 0.125,
            v: 0.125,
            order_u: 0,
            order_v: 0,
            target: vec![1.0, -2.0],
        },
        SurfaceConstraint {
            u: 0.375,
            v: 0.125,
            order_u: 0,
            order_v: 0,
            target: vec![2.0, 1.0],
        },
        SurfaceConstraint {
            u: 1.0,
            v: 1.0,
            order_u: 0,
            order_v: 0,
            target: vec![4.0, 3.0],
        },
    ];
    let out = constrained_modify_surface(&surface, &constraints).unwrap();
    let cp = out.ctrlpts();
    for (i, p) in cp.chunks_exact(2).enumerate() {
        // A^T y gives the minimum norm. The first 2x2 Gram block has
        // diagonal 1/4 and off-diagonal 1/8, so 1/4 y = [0,2] or
        // [-10/3,8/3] for the two RHS. The endpoint block is identity.
        let expected = match i {
            0 | 1 => [0.0, -10.0 / 3.0],
            4 | 5 => [2.0, -2.0 / 3.0],
            8 | 9 => [2.0, 8.0 / 3.0],
            19 => [4.0, 3.0],
            _ => {
                assert_eq!(p[0].to_bits(), old[2 * i].to_bits(), "inactive control {i}");
                assert_eq!(
                    p[1].to_bits(),
                    old[2 * i + 1].to_bits(),
                    "inactive control {i}"
                );
                continue;
            }
        };
        for (x, y) in p.iter().zip(expected) {
            assert!((x - y).abs() < 5e-15, "control {i}: {x} vs {y}");
        }
    }
    for constraint in constraints {
        let value = out.eval(constraint.u, constraint.v).unwrap();
        for (x, y) in value.iter().zip(constraint.target) {
            assert!((x - y).abs() < 3e-15, "constraint residual: {x} vs {y}");
        }
    }
}
