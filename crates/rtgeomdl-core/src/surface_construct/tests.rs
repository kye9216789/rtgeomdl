use super::*;
use crate::conics::make_nurbs_circle;
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::fitting::interpolate::interpolate_curve;
use crate::param::{dist_sq, ParamMethod};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

fn dist(a: &[f64], b: &[f64]) -> f64 {
    dist_sq(a, b).sqrt()
}

fn line_curve(p0: [f64; 3], p1: [f64; 3]) -> NurbsCurve {
    NurbsCurve::from_points(1, &[p0, p1], vec![0.0, 0.0, 1.0, 1.0], None).unwrap()
}

fn unit_sphere_surface() -> NurbsSurface {
    let meridian = make_nurbs_circle(
        &[0.0, 0.0, 0.0],
        &[0.0, 0.0, -1.0],
        &[1.0, 0.0, 0.0],
        1.0,
        0.0,
        PI,
    )
    .unwrap();
    make_revolved_surface(&meridian, &[0.0, 0.0, 0.0], &[0.0, 0.0, 1.0], 2.0 * PI).unwrap()
}

#[test]
fn test_bilinear_extruded_and_ruled_surfaces() {
    let p00 = [0.0, 0.0, 0.0];
    let p10 = [2.0, 0.0, 1.0];
    let p01 = [0.0, 3.0, 2.0];
    let p11 = [2.0, 3.0, -1.0];
    let bil = make_bilinear_surface(&p00, &p10, &p01, &p11).unwrap();
    assert!(dist(&bil.eval(0.0, 0.0).unwrap(), &p00) < 1e-14);
    assert!(dist(&bil.eval(1.0, 0.0).unwrap(), &p10) < 1e-14);
    assert!(dist(&bil.eval(0.0, 1.0).unwrap(), &p01) < 1e-14);
    assert!(dist(&bil.eval(1.0, 1.0).unwrap(), &p11) < 1e-14);

    for iu in 0..=5 {
        let u = iu as f64 / 5.0;
        for iv in 0..=5 {
            let v = iv as f64 / 5.0;
            let got = bil.eval(u, v).unwrap();
            let mut exp = [0.0; 3];
            for d in 0..3 {
                exp[d] = (1.0 - u) * (1.0 - v) * p00[d]
                    + u * (1.0 - v) * p10[d]
                    + (1.0 - u) * v * p01[d]
                    + u * v * p11[d];
            }
            assert!(dist(&got, &exp) < 1e-14);
        }
    }

    let profile = make_nurbs_circle(
        &[0.0, 0.0, 0.0],
        &[1.0, 0.0, 0.0],
        &[0.0, 1.0, 0.0],
        2.0,
        0.0,
        PI,
    )
    .unwrap();
    let dir = [0.0, 0.5, 1.0];
    let dist_scale = 3.0;
    let ext = make_extruded_surface(&profile, &dir, dist_scale).unwrap();
    for iu in 0..=8 {
        let u = iu as f64 / 8.0;
        let base = profile.eval(u).unwrap();
        for iv in 0..=4 {
            let v = iv as f64 / 4.0;
            let got = ext.eval(u, v).unwrap();
            let exp = [
                base[0] + v * dist_scale * dir[0],
                base[1] + v * dist_scale * dir[1],
                base[2] + v * dist_scale * dir[2],
            ];
            assert!(dist(&got, &exp) < 1e-13);
        }
    }
    assert!(matches!(
        make_extruded_surface(&profile, &[0.0, 0.0, 0.0], 2.0),
        Err(NurbsError::DegenerateData { .. })
    ));
    assert!(matches!(
        make_extruded_surface(&profile, &[0.0, 0.0, 1.0], 0.0),
        Err(NurbsError::DegenerateData { .. })
    ));

    let c0_nr = NurbsCurve::from_points(
        1,
        &[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        vec![0.0, 0.0, 2.0, 2.0],
        None,
    )
    .unwrap();
    let c1_nr = NurbsCurve::from_points(
        3,
        &[
            [0.0, 1.0, 2.0],
            [0.7, 1.5, 2.5],
            [1.3, 0.5, 2.2],
            [2.0, 1.0, 2.0],
        ],
        vec![1.0, 1.0, 1.0, 1.0, 4.0, 4.0, 4.0, 4.0],
        None,
    )
    .unwrap();
    let ruled_nr = make_ruled_surface(&c0_nr, &c1_nr).unwrap();
    assert!(!ruled_nr.is_rational());
    for iu in 0..=8 {
        let u = iu as f64 / 8.0;
        let q0 = c0_nr.eval(2.0 * u).unwrap();
        let q1 = c1_nr.eval(1.0 + 3.0 * u).unwrap();
        for iv in 0..=4 {
            let v = iv as f64 / 4.0;
            let got = ruled_nr.eval(u, v).unwrap();
            let exp = [
                (1.0 - v) * q0[0] + v * q1[0],
                (1.0 - v) * q0[1] + v * q1[1],
                (1.0 - v) * q0[2] + v * q1[2],
            ];
            assert!(dist(&got, &exp) < 1e-12);
        }
    }

    let c1_rat = make_nurbs_circle(
        &[1.0, 0.0, 3.0],
        &[-1.0, 0.0, 0.0],
        &[0.0, 1.0, 0.0],
        1.0,
        0.0,
        PI,
    )
    .unwrap();
    let ruled_rat = make_ruled_surface(&c0_nr, &c1_rat).unwrap();
    assert!(ruled_rat.is_rational());
    for iu in 0..=8 {
        let u = iu as f64 / 8.0;
        let q0 = c0_nr.eval(2.0 * u).unwrap();
        let q1 = c1_rat.eval(u).unwrap();
        assert!(dist(&ruled_rat.eval(u, 0.0).unwrap(), &q0) < 1e-13);
        assert!(dist(&ruled_rat.eval(u, 1.0).unwrap(), &q1) < 1e-13);
        let seg = [q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2]];
        let seg_len_sq = dot3(seg, seg);
        for iv in 1..4 {
            let v = iv as f64 / 4.0;
            let got = ruled_rat.eval(u, v).unwrap();
            let rel = [got[0] - q0[0], got[1] - q0[1], got[2] - q0[2]];
            let alpha = dot3(rel, seg) / seg_len_sq;
            assert!(alpha > 0.0 && alpha < 1.0);
            let on_seg = [
                q0[0] + alpha * seg[0],
                q0[1] + alpha * seg[1],
                q0[2] + alpha * seg[2],
            ];
            assert!(dist(&got, &on_seg) < 1e-13);
        }
    }
}

#[test]
fn test_revolved_cylinder_cone_sphere_torus_and_partial() {
    let cyl_prof = line_curve([2.0, 0.0, -1.0], [2.0, 0.0, 3.0]);
    let cyl = make_revolved_surface(&cyl_prof, &[0.0, 0.0, 0.0], &[0.0, 0.0, 1.0], 2.0 * PI)
        .unwrap();
    for iu in 0..=12 {
        let u = iu as f64 / 12.0;
        for iv in 0..=6 {
            let v = iv as f64 / 6.0;
            let p = cyl.eval(u, v).unwrap();
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            assert!((r - 2.0).abs() < 1e-13);
            assert!((p[2] - (-1.0 + 4.0 * v)).abs() < 1e-13);
        }
    }
    for iv in 0..=6 {
        let v = iv as f64 / 6.0;
        assert!(dist(&cyl.eval(0.0, v).unwrap(), &cyl.eval(1.0, v).unwrap()) < 1e-14);
    }

    let cone_prof = line_curve([0.0, 0.0, 4.0], [2.0, 0.0, 0.0]);
    let cone = make_revolved_surface(&cone_prof, &[0.0, 0.0, 0.0], &[0.0, 0.0, 1.0], 2.0 * PI)
        .unwrap();
    for iu in 0..=10 {
        let u = iu as f64 / 10.0;
        assert!(dist(&cone.eval(u, 0.0).unwrap(), &[0.0, 0.0, 4.0]) < 1e-14);
        for iv in 0..=6 {
            let v = iv as f64 / 6.0;
            let p = cone.eval(u, v).unwrap();
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            assert!((r - 0.5 * (4.0 - p[2])).abs() < 1e-13);
        }
    }

    let sphere = unit_sphere_surface();
    for iu in 0..=12 {
        let u = iu as f64 / 12.0;
        assert!(dist(&sphere.eval(u, 0.0).unwrap(), &[0.0, 0.0, -1.0]) < 1e-14);
        assert!(dist(&sphere.eval(u, 1.0).unwrap(), &[0.0, 0.0, 1.0]) < 1e-14);
        for iv in 0..=8 {
            let v = iv as f64 / 8.0;
            let p = sphere.eval(u, v).unwrap();
            let rad = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            assert!((rad - 1.0).abs() < 1e-13);
        }
    }

    let major_r = 3.0;
    let minor_r = 0.8;
    let torus_prof = make_nurbs_circle(
        &[major_r, 0.0, 0.0],
        &[1.0, 0.0, 0.0],
        &[0.0, 0.0, 1.0],
        minor_r,
        0.0,
        2.0 * PI,
    )
    .unwrap();
    let torus = make_revolved_surface(&torus_prof, &[0.0, 0.0, 0.0], &[0.0, 0.0, 1.0], 2.0 * PI)
        .unwrap();
    for iu in 0..=12 {
        let u = iu as f64 / 12.0;
        for iv in 0..=12 {
            let v = iv as f64 / 12.0;
            let p = torus.eval(u, v).unwrap();
            let rho = (p[0] * p[0] + p[1] * p[1]).sqrt();
            let res = ((rho - major_r).powi(2) + p[2] * p[2]).sqrt() - minor_r;
            assert!(res.abs() < 1e-13);
        }
    }

    let partial =
        make_revolved_surface(&cyl_prof, &[0.0, 0.0, 0.0], &[0.0, 0.0, 1.0], -FRAC_PI_2).unwrap();
    let end_pt = partial.eval(1.0, 0.0).unwrap();
    assert!(dist(&end_pt, &[0.0, -2.0, -1.0]) < 1e-13);
}

#[test]
fn test_spherical_triangle_octant_arbitrary_and_degenerate() {
    let center = [1.0, -2.0, 0.5];
    let radius = 2.5;
    let octant = make_spherical_triangle(
        &center,
        radius,
        &[1.0, 0.0, 0.0],
        &[0.0, 1.0, 0.0],
        &[0.0, 0.0, 1.0],
    )
    .unwrap();
    assert_eq!(octant.degree_u(), 4);
    assert_eq!(octant.degree_v(), 2);

    for iu in 0..=10 {
        let u = iu as f64 / 10.0;
        let p_ab = octant.eval(u, 0.0).unwrap();
        assert!((p_ab[2] - center[2]).abs() < 1e-12);
        let p_c = octant.eval(u, 1.0).unwrap();
        assert!(dist(&p_c, &[center[0], center[1], center[2] + radius]) < 1e-13);
        for iv in 0..=10 {
            let v = iv as f64 / 10.0;
            let p = octant.eval(u, v).unwrap();
            assert!((dist(&p, &center) - radius).abs() < 1e-13);
        }
    }
    for iv in 0..=10 {
        let v = iv as f64 / 10.0;
        assert!((octant.eval(0.0, v).unwrap()[1] - center[1]).abs() < 1e-12);
        assert!((octant.eval(1.0, v).unwrap()[0] - center[0]).abs() < 1e-12);
    }

    for iu in 1..10 {
        let u = iu as f64 / 10.0;
        let n = octant.normal(u, 1.0 - 1e-5).unwrap();
        assert!(n[2].abs() > 1.0 - 1e-6);
    }

    let da = [1.0, 0.1, 0.2];
    let db = [0.2, 1.0, -0.15];
    let dc = [-0.1, 0.15, 1.0];
    let tri = make_spherical_triangle(&[0.0, 0.0, 0.0], 1.0, &da, &db, &dc).unwrap();
    let ua = normalize3(da, 1e-15, "").unwrap();
    let ub = normalize3(db, 1e-15, "").unwrap();
    let uc = normalize3(dc, 1e-15, "").unwrap();
    let n_ab = normalize3(cross3(ua, ub), 1e-15, "").unwrap();
    let n_ac = normalize3(cross3(ua, uc), 1e-15, "").unwrap();
    let n_bc = normalize3(cross3(ub, uc), 1e-15, "").unwrap();
    for iu in 0..=8 {
        let u = iu as f64 / 8.0;
        let p0 = tri.eval(u, 0.0).unwrap();
        assert!(dot3([p0[0], p0[1], p0[2]], n_ab).abs() < 1e-12);
        let pc = tri.eval(u, 1.0).unwrap();
        assert!(dist(&pc, &uc) < 1e-13);
        for iv in 0..=8 {
            let v = iv as f64 / 8.0;
            let p = tri.eval(u, v).unwrap();
            assert!((norm3([p[0], p[1], p[2]]) - 1.0).abs() < 1e-13);
        }
    }
    for iv in 0..=8 {
        let v = iv as f64 / 8.0;
        let pac = tri.eval(0.0, v).unwrap();
        let pbc = tri.eval(1.0, v).unwrap();
        assert!(dot3([pac[0], pac[1], pac[2]], n_ac).abs() < 1e-12);
        assert!(dot3([pbc[0], pbc[1], pbc[2]], n_bc).abs() < 1e-12);
    }
    for iu in 1..8 {
        let u = iu as f64 / 8.0;
        let n = tri.normal(u, 1.0 - 1e-5).unwrap();
        assert!(dot3(n, uc).abs() > 1.0 - 1e-6);
    }

    assert!(matches!(
        make_spherical_triangle(
            &[0.0, 0.0, 0.0],
            1.0,
            &[1.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0],
            &[1.0, 1.0, 0.0]
        ),
        Err(NurbsError::DegenerateData { .. })
    ));
}

#[test]
fn test_scale_surface_nonuniform_ellipsoid_normals_frame_and_errors() {
    let sphere = unit_sphere_surface();
    let scales = [3.0, 2.0, 1.5];
    let ell = scale_surface_nonuniform(&sphere, &[0.0, 0.0, 0.0], &scales, None).unwrap();

    for iu in 1..8 {
        let u = iu as f64 / 8.0;
        for iv in 1..8 {
            let v = iv as f64 / 8.0;
            let p = ell.eval(u, v).unwrap();
            let quad = (p[0] / 3.0).powi(2) + (p[1] / 2.0).powi(2) + (p[2] / 1.5).powi(2);
            assert!((quad - 1.0).abs() < 1e-13);

            let ns = sphere.normal(u, v).unwrap();
            let ne = ell.normal(u, v).unwrap();
            let inv_t_n = normalize3(
                [ns[0] / scales[0], ns[1] / scales[1], ns[2] / scales[2]],
                1e-15,
                "",
            )
            .unwrap();
            assert!((dot3(ne, inv_t_n).abs() - 1.0).abs() < 1e-12);
        }
    }

    let c = FRAC_PI_4.cos();
    let s = FRAC_PI_4.sin();
    let frame = [c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0];
    let center = [1.0, 2.0, -1.0];
    let shifted_sphere = sphere
        .transform_affine(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], &center)
        .unwrap();
    let rot_ell =
        scale_surface_nonuniform(&shifted_sphere, &center, &[2.0, 1.0, 0.5], Some(&frame)).unwrap();
    let p = rot_ell.eval(0.25, 0.5).unwrap();
    let rel = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
    let lx = c * rel[0] + s * rel[1];
    let ly = -s * rel[0] + c * rel[1];
    let lz = rel[2];
    assert!(((lx / 2.0).powi(2) + ly * ly + (lz / 0.5).powi(2) - 1.0).abs() < 1e-13);

    let reflected = scale_surface_nonuniform(&sphere, &[0.0, 0.0, 0.0], &[-1.0, 1.0, 1.0], None)
        .unwrap();
    let p_orig = sphere.eval(0.15, 0.35).unwrap();
    let p_ref = reflected.eval(0.15, 0.35).unwrap();
    assert!(dist(&p_ref, &[-p_orig[0], p_orig[1], p_orig[2]]) < 1e-13);

    let flat = scale_surface_nonuniform(&sphere, &[0.0, 0.0, 2.0], &[1.0, 1.0, 0.0], None).unwrap();
    assert!((flat.eval(0.3, 0.4).unwrap()[2] - 2.0).abs() < 1e-14);

    let bad_frame = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    assert!(matches!(
        scale_surface_nonuniform(&sphere, &[0.0, 0.0, 0.0], &[1.0, 2.0, 3.0], Some(&bad_frame)),
        Err(NurbsError::InvalidParameters { .. })
    ));
}

#[test]
fn test_swung_surface_and_loft_curves() {
    let profile = NurbsCurve::from_points(
        2,
        &[[1.0, 0.0, 0.0], [2.5, 0.0, 1.5], [1.2, 0.0, 3.0]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let circle_xy = make_nurbs_circle(
        &[0.0, 0.0, 0.0],
        &[1.0, 0.0, 0.0],
        &[0.0, 1.0, 0.0],
        1.0,
        0.0,
        2.0 * PI,
    )
    .unwrap();
    let swung = make_swung_surface(&profile, &circle_xy, 1.0).unwrap();
    let rev = make_revolved_surface(&profile, &[0.0, 0.0, 0.0], &[0.0, 0.0, 1.0], 2.0 * PI)
        .unwrap()
        .swap_uv()
        .unwrap();
    for iu in 0..=8 {
        let u = iu as f64 / 8.0;
        for iv in 0..=8 {
            let v = iv as f64 / 8.0;
            assert!(dist(&swung.eval(u, v).unwrap(), &rev.eval(u, v).unwrap()) < 1e-12);
        }
    }

    let bad_prof = line_curve([1.0, 0.2, 0.0], [2.0, 0.0, 1.0]);
    assert!(matches!(
        make_swung_surface(&bad_prof, &circle_xy, 1.0),
        Err(NurbsError::InvalidParameters { .. })
    ));

    let s0 = NurbsCurve::from_points(
        1,
        &[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        vec![0.0, 0.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let s1 = NurbsCurve::from_points(
        2,
        &[[0.0, 0.0, 0.0], [1.0, 0.8, 1.0], [2.0, 0.0, 1.2]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        Some(vec![1.0, 1.5, 1.0]),
    )
    .unwrap();
    let s2 = NurbsCurve::from_points(
        3,
        &[
            [0.0, 0.0, 0.0],
            [0.6, -0.5, 2.5],
            [1.4, 0.5, 2.7],
            [2.0, 0.0, 3.0],
        ],
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let s3 = NurbsCurve::from_points(
        2,
        &[[0.0, 0.0, 0.0], [1.0, 1.0, 4.2], [2.0, 0.0, 4.5]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();

    let v_params = [0.0, 0.2, 0.65, 1.0];
    let lofted = loft_curves(&[s0.clone(), s1.clone(), s2.clone(), s3.clone()], 3, Some(&v_params))
        .unwrap();
    assert!(lofted.is_rational());
    for (crv, &vk) in [&s0, &s1, &s2, &s3].iter().zip(v_params.iter()) {
        for iu in 0..=8 {
            let u = iu as f64 / 8.0;
            assert!(dist(&lofted.eval(u, vk).unwrap(), &crv.eval(u).unwrap()) < 1e-11);
        }
    }

    let auto_loft = loft_curves(&[s0, s1, s2, s3], 2, None).unwrap();
    assert_eq!(auto_loft.degree_v(), 2);
}

#[test]
fn test_sweep_interp_noninterp_and_translational() {
    let section_circle = make_nurbs_circle(
        &[0.0, 0.0, 0.0],
        &[1.0, 0.0, 0.0],
        &[0.0, 1.0, 0.0],
        0.5,
        0.0,
        2.0 * PI,
    )
    .unwrap();
    let straight_traj = line_curve([0.0, 0.0, 0.0], [0.0, 0.0, 5.0]);
    let cyl = make_sweep_surface_interp(
        &section_circle,
        &straight_traj,
        5,
        3,
        SweepFrameMode::RotationMinimizing,
        None,
    )
    .unwrap();
    for iu in 0..=8 {
        let u = iu as f64 / 8.0;
        for iv in 0..=8 {
            let v = iv as f64 / 8.0;
            let p = cyl.eval(u, v).unwrap();
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            assert!((r - 0.5).abs() < 1e-12);
            assert!((p[2] - 5.0 * v).abs() < 1e-12);
        }
    }

    let major_r = 3.0;
    let minor_r = 0.5;
    let torus_traj = make_nurbs_circle(
        &[0.0, 0.0, 0.0],
        &[1.0, 0.0, 0.0],
        &[0.0, 1.0, 0.0],
        major_r,
        0.0,
        2.0 * PI,
    )
    .unwrap();
    let mut torus_errs = Vec::new();
    for &k_sec in &[8usize, 16, 32] {
        let sw = make_sweep_surface_interp(
            &section_circle,
            &torus_traj,
            k_sec,
            3,
            SweepFrameMode::RotationMinimizing,
            None,
        )
        .unwrap();
        let mut max_err = 0.0_f64;
        for iu in 0..=8 {
            let u = iu as f64 / 8.0;
            for iv in 0..=35 {
                let v = (iv as f64 + 0.5) / 36.0;
                let p = sw.eval(u, v).unwrap();
                let rho = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let err = (((rho - major_r).powi(2) + p[2] * p[2]).sqrt() - minor_r).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        torus_errs.push(max_err);
    }
    assert!(torus_errs[1] < torus_errs[0]);
    assert!(torus_errs[2] < torus_errs[1]);
    assert!(torus_errs[2] < 1e-3);

    let s_pts = [
        -2.0, -1.0, 0.0,
        -1.0, -0.6, 0.2,
        0.0, 0.0, 0.0,
        1.0, 0.6, -0.2,
        2.0, 1.0, 0.0,
    ];
    let s_curve =
        interpolate_curve(&s_pts, 3, 3, ParamMethod::ChordLength, false, None, None).unwrap();
    let v_dense: Vec<f64> = (0..=20).map(|k| k as f64 / 20.0).collect();
    let rmf = sweep::compute_moving_frames(&s_curve, &v_dense, SweepFrameMode::RotationMinimizing)
        .unwrap();
    for k in 1..rmf.len() {
        assert!(dot3(rmf[k - 1].0, rmf[k].0) > 0.9);
    }

    let nonrat_sec = NurbsCurve::from_points(
        2,
        &[[0.0, 0.0, 0.0], [1.0, 0.5, 0.0], [2.0, 0.0, 0.0]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let nonrat_traj = NurbsCurve::from_points(
        2,
        &[[1.0, 2.0, 0.0], [1.5, 2.0, 1.5], [2.0, 3.0, 3.0]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let trans_default = make_sweep_surface_translational(&nonrat_sec, &nonrat_traj, None).unwrap();
    let t0 = nonrat_traj.eval(0.0).unwrap();
    for iu in 0..=6 {
        let u = iu as f64 / 6.0;
        let cu = nonrat_sec.eval(u).unwrap();
        for iv in 0..=6 {
            let v = iv as f64 / 6.0;
            let tv = nonrat_traj.eval(v).unwrap();
            let exp = [cu[0] + tv[0] - t0[0], cu[1] + tv[1] - t0[1], cu[2] + tv[2] - t0[2]];
            assert!(dist(&trans_default.eval(u, v).unwrap(), &exp) < 1e-14);
        }
    }

    let custom_ref = [0.5, -0.5, 1.0];
    let trans_rat =
        make_sweep_surface_translational(&section_circle, &torus_traj, Some(&custom_ref)).unwrap();
    assert!(trans_rat.is_rational());
    for iu in 0..=6 {
        let u = iu as f64 / 6.0;
        let cu = section_circle.eval(u).unwrap();
        for iv in 0..=6 {
            let v = iv as f64 / 6.0;
            let tv = torus_traj.eval(v).unwrap();
            let exp = [
                cu[0] + tv[0] - custom_ref[0],
                cu[1] + tv[1] - custom_ref[1],
                cu[2] + tv[2] - custom_ref[2],
            ];
            assert!(dist(&trans_rat.eval(u, v).unwrap(), &exp) < 1e-14);
        }
    }

    let radial_sec = line_curve([0.0, 0.0, 0.0], [0.4, 0.0, 0.0]);
    let noninterp_lo = make_sweep_surface_noninterp(
        &radial_sec,
        &torus_traj,
        12,
        SweepFrameMode::RotationMinimizing,
        None,
    )
    .unwrap();
    let noninterp_hi = make_sweep_surface_noninterp(
        &radial_sec,
        &torus_traj,
        36,
        SweepFrameMode::RotationMinimizing,
        None,
    )
    .unwrap();
    for iv in 0..=10 {
        let v = iv as f64 / 10.0;
        assert!(dist(&noninterp_hi.eval(0.0, v).unwrap(), &torus_traj.eval(v).unwrap()) < 1e-13);
    }
    let radius_err = |srf: &NurbsSurface| -> f64 {
        let mut mx = 0.0_f64;
        for iv in 0..=24 {
            let v = iv as f64 / 24.0;
            let p0 = srf.eval(0.0, v).unwrap();
            let p1 = srf.eval(1.0, v).unwrap();
            let e = (dist(&p0, &p1) - 0.4).abs();
            if e > mx {
                mx = e;
            }
        }
        mx
    };
    assert!(radius_err(&noninterp_hi) < radius_err(&noninterp_lo));
}

#[test]
fn test_coons_and_gordon_surfaces() {
    let f = |u: f64, v: f64| -> [f64; 3] {
        let z = 0.4 * (PI * u).sin() * (1.0 - v)
            + 0.3 * u * (1.0 - u) * v
            + 0.25 * (PI * v).sin() * (1.0 - u)
            + 0.2 * u * v;
        [2.0 * u, 3.0 * v, z]
    };

    let sample_u = |v_fixed: f64| -> NurbsCurve {
        let mut pts = Vec::new();
        for i in 0..=5 {
            pts.extend_from_slice(&f(i as f64 / 5.0, v_fixed));
        }
        interpolate_curve(&pts, 3, 3, ParamMethod::Uniform, false, None, None).unwrap()
    };
    let sample_v = |u_fixed: f64| -> NurbsCurve {
        let mut pts = Vec::new();
        for j in 0..=5 {
            pts.extend_from_slice(&f(u_fixed, j as f64 / 5.0));
        }
        interpolate_curve(&pts, 3, 3, ParamMethod::Uniform, false, None, None).unwrap()
    };

    let c0 = sample_u(0.0);
    let c1 = sample_u(1.0);
    let d0 = sample_v(0.0);
    let d1 = sample_v(1.0);

    let coons = make_coons_surface(&c0, &c1, &d0, &d1, 1e-10).unwrap();
    assert!(coons.max_corner_twist_mismatch > 0.0);
    for k in 0..=10 {
        let t = k as f64 / 10.0;
        assert!(dist(&coons.surface.eval(t, 0.0).unwrap(), &c0.eval(t).unwrap()) < 1e-12);
        assert!(dist(&coons.surface.eval(t, 1.0).unwrap(), &c1.eval(t).unwrap()) < 1e-12);
        assert!(dist(&coons.surface.eval(0.0, t).unwrap(), &d0.eval(t).unwrap()) < 1e-12);
        assert!(dist(&coons.surface.eval(1.0, t).unwrap(), &d1.eval(t).unwrap()) < 1e-12);
    }

    let b_c0 = line_curve([0.0, 0.0, 0.0], [2.0, 0.0, 1.0]);
    let b_c1 = line_curve([0.0, 3.0, 2.0], [2.0, 3.0, -1.0]);
    let b_d0 = line_curve([0.0, 0.0, 0.0], [0.0, 3.0, 2.0]);
    let b_d1 = line_curve([2.0, 0.0, 1.0], [2.0, 3.0, -1.0]);
    let bil_coons = make_coons_surface(&b_c0, &b_c1, &b_d0, &b_d1, 1e-12).unwrap();
    let bil_ref = make_bilinear_surface(
        &[0.0, 0.0, 0.0],
        &[2.0, 0.0, 1.0],
        &[0.0, 3.0, 2.0],
        &[2.0, 3.0, -1.0],
    )
    .unwrap();
    assert!(bil_coons.max_corner_twist_mismatch < 1e-14);
    for iu in 0..=5 {
        let u = iu as f64 / 5.0;
        for iv in 0..=5 {
            let v = iv as f64 / 5.0;
            assert!(dist(&bil_coons.surface.eval(u, v).unwrap(), &bil_ref.eval(u, v).unwrap()) < 1e-13);
        }
    }

    let bad_c1 = line_curve([0.0, 3.0, 2.5], [2.0, 3.0, -1.0]);
    assert!(matches!(
        make_coons_surface(&b_c0, &bad_c1, &b_d0, &b_d1, 1e-6),
        Err(NurbsError::InvalidParameters { .. })
    ));

    let gordon_2x2 =
        make_gordon_surface(&[c0.clone(), c1.clone()], &[d0.clone(), d1.clone()], &[0.0, 1.0], &[0.0, 1.0], 1e-10)
            .unwrap();
    for iu in 0..=6 {
        let u = iu as f64 / 6.0;
        for iv in 0..=6 {
            let v = iv as f64 / 6.0;
            assert!(dist(&gordon_2x2.eval(u, v).unwrap(), &coons.surface.eval(u, v).unwrap()) < 1e-12);
        }
    }

    let u_params = [0.0, 0.4, 1.0];
    let v_params = [0.0, 0.3, 0.7, 1.0];
    let mut base_grid = Vec::new();
    for i in 0..5 {
        let u = i as f64 / 4.0;
        for j in 0..5 {
            let v = j as f64 / 4.0;
            base_grid.extend_from_slice(&f(u, v));
        }
    }
    let base_srf = crate::fitting::surface::interpolate_surface(
        &base_grid,
        5,
        5,
        3,
        3,
        3,
        ParamMethod::Uniform,
    )
    .unwrap();
    let u_curves: Vec<NurbsCurve> = v_params
        .iter()
        .map(|&vk| base_srf.extract_iso_v(vk).unwrap())
        .collect();
    let v_curves: Vec<NurbsCurve> = u_params
        .iter()
        .map(|&ul| base_srf.extract_iso_u(ul).unwrap())
        .collect();

    let gordon = make_gordon_surface(&u_curves, &v_curves, &u_params, &v_params, 1e-10).unwrap();
    for (k, &vk) in v_params.iter().enumerate() {
        for iu in 0..=10 {
            let u = iu as f64 / 10.0;
            assert!(dist(&gordon.eval(u, vk).unwrap(), &u_curves[k].eval(u).unwrap()) < 1e-11);
        }
    }
    for (l, &ul) in u_params.iter().enumerate() {
        for iv in 0..=10 {
            let v = iv as f64 / 10.0;
            assert!(dist(&gordon.eval(ul, v).unwrap(), &v_curves[l].eval(v).unwrap()) < 1e-11);
        }
    }

    let mut perturbed_v = v_curves.clone();
    let shifted = perturbed_v[1]
        .transform_affine(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], &[0.0, 0.0, 1e-6])
        .unwrap();
    perturbed_v[1] = shifted;
    assert!(matches!(
        make_gordon_surface(&u_curves, &perturbed_v, &u_params, &v_params, 1e-9),
        Err(NurbsError::DegenerateData { .. })
    ));
}

#[test]
fn validation_197_stationary_sweep_frame() {
    // C(v)=(0,0,(2v-1)^3). Its tangent has constant direction except
    // at the central station, where both first and second jets vanish.
    let trajectory = NurbsCurve::from_points(
        3,
        &[
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
        ],
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let section = line_curve([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    for mode in [SweepFrameMode::Frenet, SweepFrameMode::RotationMinimizing] {
        assert!(matches!(
            make_sweep_surface_interp(&section, &trajectory, 3, 2, mode, None),
            Err(NurbsError::ZeroTangent { u: 0.5 })
        ));
        // Four stations avoid the stationary point. The frame convention for
        // an initially straight +z tangent picks +x as the section x-axis.
        let sweep = make_sweep_surface_interp(&section, &trajectory, 4, 3, mode, None).unwrap();
        for v in [0.0, 0.375, 0.5, 0.83, 1.0] {
            let point = sweep.eval(0.75, v).unwrap();
            assert!(
                dist(&point, &[0.75, 0.0, (2.0 * v - 1.0).powi(3)]) < 3e-14,
                "{point:?}"
            );
        }
    }
}

#[test]
fn validation_197_network_interior_tangents() {
    // z=u²(1+2v)+v³(3-u) belongs to both the Coons blend space
    // and the tensor polynomial space of this non-square Gordon network.
    let u_curve = |v: f64| {
        let pts: Vec<_> = (0..=2)
            .map(|i| {
                let u = i as f64 / 2.0;
                [
                    u,
                    v,
                    if i == 2 { 1.0 + 2.0 * v } else { 0.0 } + v.powi(3) * (3.0 - u),
                ]
            })
            .collect();
        NurbsCurve::from_points(2, &pts, vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0], None).unwrap()
    };
    let v_curve = |u: f64| {
        let pts: Vec<_> = (0..=3)
            .map(|j| {
                let v = j as f64 / 3.0;
                [
                    u,
                    v,
                    u * u * (1.0 + 2.0 * v) + if j == 3 { 3.0 - u } else { 0.0 },
                ]
            })
            .collect();
        NurbsCurve::from_points(3, &pts, vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], None)
            .unwrap()
    };
    let us = [0.0, 0.375, 1.0];
    let vs = [0.0, 0.125, 0.625, 1.0];
    let u_curves = vs.map(u_curve);
    let v_curves = us.map(v_curve);
    let coons = make_coons_surface(
        &u_curves[0],
        &u_curves[3],
        &v_curves[0],
        &v_curves[2],
        1e-12,
    )
    .unwrap();
    let gordon = make_gordon_surface(&u_curves, &v_curves, &us, &vs, 1e-12).unwrap();
    for surface in [coons.surface, gordon] {
        for (u, v) in [(0.21875_f64, 0.53_f64), (0.79, 0.42)] {
            let expected = [
                u,
                v,
                u * u * (1.0 + 2.0 * v) + v.powi(3) * (3.0 - u),
                0.0,
                1.0,
                2.0 * u * u + 3.0 * v * v * (3.0 - u),
                1.0,
                0.0,
                2.0 * u * (1.0 + 2.0 * v) - v.powi(3),
            ];
            let actual = surface.eval_ders(u, v, 1).unwrap();
            for (x, y) in actual[..9].iter().zip(expected) {
                assert!((x - y).abs() < 5e-14, "u={u}, v={v}: {x} vs {y}");
            }
        }
    }
}
