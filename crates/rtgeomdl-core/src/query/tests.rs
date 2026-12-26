use super::*;
use crate::knot::generate_periodic;
use crate::param::dist_sq;
use std::f64::consts::FRAC_1_SQRT_2;

fn full_circle_curve(radius: f64) -> NurbsCurve {
    let r = radius;
    let pts = [
        [r, 0.0],
        [r, r],
        [0.0, r],
        [-r, r],
        [-r, 0.0],
        [-r, -r],
        [0.0, -r],
        [r, -r],
        [r, 0.0],
    ];
    let knots = vec![
        0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
    ];
    let weights = vec![
        1.0,
        FRAC_1_SQRT_2,
        1.0,
        FRAC_1_SQRT_2,
        1.0,
        FRAC_1_SQRT_2,
        1.0,
        FRAC_1_SQRT_2,
        1.0,
    ];
    NurbsCurve::from_points(2, &pts, knots, Some(weights)).unwrap()
}

fn full_ellipse_curve(a: f64, b: f64) -> NurbsCurve {
    let pts = [
        [a, 0.0],
        [a, b],
        [0.0, b],
        [-a, b],
        [-a, 0.0],
        [-a, -b],
        [0.0, -b],
        [a, -b],
        [a, 0.0],
    ];
    let knots = vec![
        0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
    ];
    let weights = vec![
        1.0,
        FRAC_1_SQRT_2,
        1.0,
        FRAC_1_SQRT_2,
        1.0,
        FRAC_1_SQRT_2,
        1.0,
        FRAC_1_SQRT_2,
        1.0,
    ];
    NurbsCurve::from_points(2, &pts, knots, Some(weights)).unwrap()
}

fn parabola_curve() -> NurbsCurve {
    NurbsCurve::from_points(
        2,
        &[[-2.0, 4.0], [0.0, -4.0], [2.0, 4.0]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap()
}

#[test]
fn test_hull_aabb_and_distance_queries() {
    let circle = full_circle_curve(2.5);
    let aabb = circle.hull_aabb();
    assert_eq!(aabb.min, vec![-2.5, -2.5]);
    assert_eq!(aabb.max, vec![2.5, 2.5]);
    assert!(aabb.contains_point(&[0.0, 0.0]).unwrap());
    assert!(!aabb.contains_point(&[3.0, 0.0]).unwrap());
    assert!((aabb.distance_to_point(&[5.5, 6.5]).unwrap() - 5.0).abs() < 1e-14);
    assert_eq!(aabb.distance_to_point(&[1.0, -1.0]).unwrap(), 0.0);

    let other = Aabb::from_points(&[2.5, 2.5, 4.0, 4.0], 2).unwrap();
    assert!(aabb.intersects(&other).unwrap());
    let disjoint = Aabb::from_points(&[3.0, 3.0, 4.0, 4.0], 2).unwrap();
    assert!(!aabb.intersects(&disjoint).unwrap());
}

#[test]
fn test_project_point_inversion_circle_center_evolute_c0_kink_and_parabola() {
    let circle = full_circle_curve(2.0);
    for &u in &[0.0, 0.1, 0.25, 0.37, 0.5, 0.63, 0.88, 1.0] {
        let p = circle.eval(u).unwrap();
        let res = circle.project_point(&p, None, None).unwrap();
        assert!(res.converged);
        assert!(res.distance < 1e-12, "u={u}, dist={}", res.distance);
        let pt_err = dist_sq(&res.point, &p).sqrt();
        assert!(pt_err < 1e-12);
    }

    let center_res = circle.project_point(&[0.0, 0.0], None, None).unwrap();
    assert!(center_res.converged);
    assert!((center_res.distance - 2.0).abs() < 1e-12);

    let ellipse = full_ellipse_curve(2.0, 1.0);
    let evolute_cusp = [1.5, 0.0];
    let ev_res = ellipse.project_point(&evolute_cusp, None, None).unwrap();
    assert!(ev_res.converged);
    assert!((ev_res.distance - 0.5).abs() < 1e-12);
    assert!((ev_res.point[0] - 2.0).abs() < 1e-6 && ev_res.point[1].abs() < 1e-6);

    let rotated_ellipse = ellipse
        .transform_affine(
            &[
                30.0_f64.to_radians().cos(),
                -30.0_f64.to_radians().sin(),
                30.0_f64.to_radians().sin(),
                30.0_f64.to_radians().cos(),
            ],
            &[0.0, 0.0],
        )
        .unwrap();
    let rot_cusp = [
        1.5 * 30.0_f64.to_radians().cos(),
        1.5 * 30.0_f64.to_radians().sin(),
    ];
    let rot_res = rotated_ellipse
        .project_point(&rot_cusp, None, None)
        .unwrap();
    assert!(rot_res.converged);
    assert!((rot_res.distance - 0.5).abs() < 1e-12);

    let c0_corner = NurbsCurve::from_points(
        2,
        &[[0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [1.5, 0.5], [2.0, 0.0]],
        vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let kink_res = c0_corner.project_point(&[1.0, 2.0], None, None).unwrap();
    assert!(kink_res.converged);
    assert!((kink_res.u - 0.5).abs() < 1e-12);
    assert!((kink_res.distance - 1.0).abs() < 1e-12);

    let end_res = c0_corner.project_point(&[-1.0, -1.0], None, None).unwrap();
    assert!(end_res.converged);
    assert!(end_res.u.abs() < 1e-12);
    assert!((end_res.distance - 2.0_f64.sqrt()).abs() < 1e-12);

    let parabola = parabola_curve();
    let beyond_res = parabola.project_point(&[0.0, 2.0], None, None).unwrap();
    assert!(beyond_res.converged);
    let expected_dist = 1.75_f64.sqrt();
    assert!((beyond_res.distance - expected_dist).abs() < 1e-12);
    assert!((beyond_res.point[0].abs() - 1.5_f64.sqrt()).abs() < 1e-10);
    assert!((beyond_res.point[1] - 1.5).abs() < 1e-10);

    let warm_from_max = parabola
        .project_point(&[0.01, 2.0], Some(0.5), None)
        .unwrap();
    assert!(warm_from_max.converged);
    assert!(warm_from_max.distance < 1.75_f64.sqrt());
}

#[test]
fn test_periodic_wrap_constant_curve_and_batch_rayon_parity() {
    let p = 3usize;
    let base_pts = [
        [2.0, 0.0],
        [1.0, 1.8],
        [-1.2, 1.5],
        [-2.0, -0.4],
        [-0.5, -1.9],
        [1.4, -1.3],
    ];
    let mut wrapped = Vec::new();
    wrapped.extend_from_slice(&base_pts);
    wrapped.extend_from_slice(&base_pts[..p]);
    let knots = generate_periodic(p, wrapped.len()).unwrap();
    let periodic = NurbsCurve::from_points(p, &wrapped, knots, None).unwrap();
    let (a, b) = periodic.domain();
    let target_near_start = periodic.eval(a + 0.02 * (b - a)).unwrap();
    let warm_across_seam = periodic
        .project_point(&target_near_start, Some(b - 0.015 * (b - a)), None)
        .unwrap();
    assert!(warm_across_seam.converged);
    assert!(warm_across_seam.distance < 1e-11);

    let constant = NurbsCurve::from_points(
        2,
        &[[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let const_res = constant
        .project_point(&[4.0, 6.0, 3.0], None, None)
        .unwrap();
    assert!(const_res.converged);
    assert!((const_res.distance - 5.0).abs() < 1e-12);

    let crv3d = NurbsCurve::from_points(
        3,
        &[
            [0.0, 0.0, 0.0],
            [0.8, 2.2, 0.5],
            [1.9, -0.7, 1.4],
            [3.4, 2.5, 2.1],
            [4.8, 0.2, 1.0],
            [6.2, -1.3, 2.9],
        ],
        vec![0.0, 0.0, 0.0, 0.0, 0.3, 0.72, 1.0, 1.0, 1.0, 1.0],
        Some(vec![1.0, 0.75, 1.4, 0.85, 1.25, 1.0]),
    )
    .unwrap();

    let n = 128usize;
    let mut targets = Vec::with_capacity(n * 3);
    let mut inits = Vec::with_capacity(n);
    for i in 0..n {
        let u = i as f64 / (n - 1) as f64;
        let pt = crv3d.eval(u).unwrap();
        targets.push(pt[0] + 0.05 * (i as f64).sin());
        targets.push(pt[1] + 0.05 * (i as f64).cos());
        targets.push(pt[2] - 0.03 * (0.5 * i as f64).sin());
        inits.push((u + 0.015 * (i as f64).cos()).clamp(0.0, 1.0));
    }

    #[cfg(feature = "parallel")]
    let (par_cold, par_warm) = {
        let pool_1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let pool_4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();

        let seq_cold = pool_1.install(|| crv3d.project_points_batch(&targets, None, None).unwrap());
        let par_cold = pool_4.install(|| crv3d.project_points_batch(&targets, None, None).unwrap());
        assert_eq!(seq_cold, par_cold);

        let seq_warm = pool_1.install(|| {
            crv3d
                .project_points_batch(&targets, Some(&inits), None)
                .unwrap()
        });
        let par_warm = pool_4.install(|| {
            crv3d
                .project_points_batch(&targets, Some(&inits), None)
                .unwrap()
        });
        assert_eq!(seq_warm, par_warm);
        (par_cold, par_warm)
    };
    #[cfg(not(feature = "parallel"))]
    let (par_cold, par_warm) = {
        let seq_cold = crv3d.project_points_batch(&targets, None, None).unwrap();
        let seq_warm = crv3d
            .project_points_batch(&targets, Some(&inits), None)
            .unwrap();
        (seq_cold, seq_warm)
    };

    for i in 0..n {
        assert!(par_cold.converged[i]);
        assert!(par_warm.converged[i]);
        assert!(
            (par_cold.distances[i] - par_warm.distances[i]).abs() < 1e-10,
            "i={i}: cold={} vs warm={}",
            par_cold.distances[i],
            par_warm.distances[i]
        );
    }
}

#[test]
fn test_cusp_escape_polyline_empty_batch_and_validation_errors() {
    let cusp = NurbsCurve::from_points(
        3,
        &[[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [2.0, 1.0]],
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let escaped = cusp.project_point(&[2.0, 1.0], Some(0.0), None).unwrap();
    assert!(escaped.converged);
    assert!(escaped.distance < 1e-11);
    assert!((escaped.u - 1.0).abs() < 1e-11);

    let poly = NurbsCurve::from_points(
        1,
        &[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]],
        vec![0.0, 0.0, 0.5, 1.0, 1.0],
        None,
    )
    .unwrap();
    let p_mid = poly.project_point(&[1.0, 0.5], None, None).unwrap();
    assert!(p_mid.converged);
    assert!((p_mid.u - 0.25).abs() < 1e-12);
    assert!((p_mid.distance - 0.5).abs() < 1e-12);

    let empty = poly.project_points_batch(&[], None, None).unwrap();
    assert!(empty.params.is_empty());
    assert!(empty.points.is_empty());

    assert!(matches!(
        poly.project_point(&[1.0], None, None),
        Err(NurbsError::OutputBufferMismatch { .. })
    ));
    assert!(matches!(
        poly.project_point(&[f64::NAN, 0.0], None, None),
        Err(NurbsError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        poly.project_point(&[0.0, 0.0], Some(f64::INFINITY), None),
        Err(NurbsError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        poly.project_points_batch(&[0.0, 0.0, 1.0], None, None),
        Err(NurbsError::ControlPointsShapeMismatch { .. })
    ));
    assert!(matches!(
        poly.project_points_batch(&[0.0, 0.0, 1.0, 1.0], Some(&[0.0]), None),
        Err(NurbsError::OutputBufferMismatch { .. })
    ));
    assert!(matches!(
        poly.project_point(
            &[0.0, 0.0],
            None,
            Some(ProjectionOptions {
                point_tol: -1.0,
                ..Default::default()
            })
        ),
        Err(NurbsError::InvalidRange { .. })
    ));
}

#[test]
fn test_phase5_review_multilobe_extreme_weights_unclamped_seam_kink_and_nonconvergence() {
    let circle = full_circle_curve(2.0);
    let center_res = circle.project_point(&[0.0, 0.0], None, None).unwrap();
    assert!(center_res.converged);
    assert!((center_res.distance - 2.0).abs() < 1e-12);
    assert!(center_res.u.abs() < 1e-12);

    let figure8 = NurbsCurve::from_points(
        3,
        &[
            [0.0, 0.0],
            [1.2, 1.5],
            [2.2, 0.0],
            [1.2, -1.5],
            [0.0, 0.0],
            [-1.2, 1.5],
            [-2.2, 0.0],
            [-1.2, -1.5],
            [0.0, 0.0],
        ],
        vec![
            0.0, 0.0, 0.0, 0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0, 1.0, 1.0, 1.0,
        ],
        None,
    )
    .unwrap();
    let near_cross = [0.05, 0.02];
    let f8_res = figure8.project_point(&near_cross, None, None).unwrap();
    assert!(f8_res.converged);
    assert!(f8_res.distance < 0.06);

    let ellipse = full_ellipse_curve(2.0, 1.0);
    let evolute_interior = [0.5, 0.0];
    let ev_int = ellipse
        .project_point(&evolute_interior, None, None)
        .unwrap();
    assert!(ev_int.converged);
    let expected_d_sq = 11.0_f64 / 12.0;
    assert!((ev_int.distance - expected_d_sq.sqrt()).abs() < 1e-11);

    let heavy_rat = NurbsCurve::from_points(
        2,
        &[[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        Some(vec![1.0, 1000.0, 1.0]),
    )
    .unwrap();
    let apex_target = [1.0, 2.1];
    let heavy_res = heavy_rat.project_point(&apex_target, None, None).unwrap();
    assert!(heavy_res.converged);
    let true_apex = heavy_rat.eval(0.5).unwrap();
    let true_dist = dist_sq(&true_apex, &apex_target).sqrt();
    assert!((heavy_res.distance - true_dist).abs() < 1e-11);

    let unclamped_open = NurbsCurve::from_points(
        3,
        &[
            [0.0, 0.0],
            [1.0, 2.0],
            [2.0, -1.0],
            [3.0, 1.5],
            [4.0, 0.0],
            [5.0, 2.0],
        ],
        vec![-0.3, -0.2, -0.1, 0.0, 0.35, 0.7, 1.0, 1.1, 1.2, 1.3],
        None,
    )
    .unwrap();
    assert!(!unclamped_open.is_clamped());
    assert!(!unclamped_open.is_periodic(1e-12));
    let u_true = 0.52;
    let pt_unclamped = unclamped_open.eval(u_true).unwrap();
    let u_res = unclamped_open
        .project_point(&pt_unclamped, None, None)
        .unwrap();
    assert!(u_res.converged);
    assert!(u_res.distance < 1e-12);
    assert!((u_res.u - u_true).abs() < 1e-12);

    let c0_corner = NurbsCurve::from_points(
        2,
        &[[0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [1.5, 0.5], [2.0, 0.0]],
        vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    for &init_u in &[0.15, 0.5, 0.85] {
        let r_kink = c0_corner
            .project_point(&[1.0, 2.0], Some(init_u), None)
            .unwrap();
        assert!(r_kink.converged, "init_u={init_u}");
        assert!((r_kink.u - 0.5).abs() < 1e-12, "init_u={init_u}");
        assert!((r_kink.distance - 1.0).abs() < 1e-12, "init_u={init_u}");
    }
    let cross_lr = c0_corner
        .project_point(&[1.6, 0.45], Some(0.2), None)
        .unwrap();
    assert!(cross_lr.converged);
    assert!(cross_lr.u > 0.5);
    let cross_rl = c0_corner
        .project_point(&[0.4, 0.45], Some(0.8), None)
        .unwrap();
    assert!(cross_rl.converged);
    assert!(cross_rl.u < 0.5);

    let p = 3usize;
    let base_pts = [
        [2.0, 0.0],
        [1.0, 1.8],
        [-1.2, 1.5],
        [-2.0, -0.4],
        [-0.5, -1.9],
        [1.4, -1.3],
    ];
    let mut wrapped = Vec::new();
    wrapped.extend_from_slice(&base_pts);
    wrapped.extend_from_slice(&base_pts[..p]);
    let periodic = NurbsCurve::from_points(
        p,
        &wrapped,
        generate_periodic(p, wrapped.len()).unwrap(),
        None,
    )
    .unwrap();
    let (a, b) = periodic.domain();
    let pt_near_end = periodic.eval(b - 0.015 * (b - a)).unwrap();
    let wrap_ab = periodic
        .project_point(&pt_near_end, Some(a + 0.01 * (b - a)), None)
        .unwrap();
    assert!(wrap_ab.converged);
    assert!(wrap_ab.distance < 1e-11);

    let closed_seam_kink = NurbsCurve::from_points(
        2,
        &[[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [1.0, -1.0], [0.0, 0.0]],
        vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let seam_target = [-1.0, 0.0];
    let seam_cold = closed_seam_kink
        .project_point(&seam_target, None, None)
        .unwrap();
    let seam_warm_a = closed_seam_kink
        .project_point(&seam_target, Some(0.05), None)
        .unwrap();
    let seam_warm_b = closed_seam_kink
        .project_point(&seam_target, Some(0.95), None)
        .unwrap();
    let seam_warm_exact = closed_seam_kink
        .project_point(&seam_target, Some(0.0), None)
        .unwrap();
    for res in [&seam_cold, &seam_warm_a, &seam_warm_b, &seam_warm_exact] {
        assert!(res.converged);
        assert!((res.distance - 1.0).abs() < 1e-12);
    }

    let top1_opts = ProjectionOptions {
        top_k: 1,
        ..Default::default()
    };
    let top1_kink = c0_corner
        .project_point(&[1.0, 2.0], None, Some(top1_opts))
        .unwrap();
    assert!(top1_kink.converged);
    assert!((top1_kink.u - 0.5).abs() < 1e-12);

    let parabola = parabola_curve();
    let non_conv = parabola
        .project_point(
            &[2.0, 4.0],
            Some(0.05),
            Some(ProjectionOptions {
                max_iter: 1,
                ..Default::default()
            }),
        )
        .unwrap();
    assert!(!non_conv.converged);
    assert_eq!(non_conv.iterations, 1);
}

#[test]
fn test_f12_subnormal_and_huge_knot_span_curve_projection() {
    let ctrlpts = [[0.0, 0.0], [0.3, 1.4], [1.1, 0.8], [2.0, -0.5]];
    let unit = NurbsCurve::from_points(
        3,
        &ctrlpts,
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let target = [0.75, 0.55];
    let ref_res = unit.project_point(&target, None, None).unwrap();
    assert!(ref_res.converged);

    for &h in &[1e-310_f64, 1e-154_f64, 1e300_f64] {
        let crv = NurbsCurve::from_points(
            3,
            &ctrlpts,
            vec![0.0, 0.0, 0.0, 0.0, h, h, h, h],
            None,
        )
        .unwrap();
        let cold = crv.project_point(&target, None, None).unwrap();
        assert!(cold.converged, "h={h} cold not converged");
        assert!(
            ((cold.u / h) - ref_res.u).abs() < 1e-12,
            "h={h} cold u/h={} vs ref={}",
            cold.u / h,
            ref_res.u
        );
        assert!(
            (cold.distance - ref_res.distance).abs() < 1e-12,
            "h={h} cold dist={} vs ref={}",
            cold.distance,
            ref_res.distance
        );

        let warm = crv.project_point(&target, Some(0.1 * h), None).unwrap();
        assert!(warm.converged, "h={h} warm not converged");
        assert!(
            ((warm.u / h) - ref_res.u).abs() < 1e-12,
            "h={h} warm u/h={} vs ref={}",
            warm.u / h,
            ref_res.u
        );
        assert!(
            (warm.distance - ref_res.distance).abs() < 1e-12,
            "h={h} warm dist={} vs ref={}",
            warm.distance,
            ref_res.distance
        );
    }
}

#[test]
fn test_f13_subnormal_geometry_point_tol_not_clamped() {
    let s = 1e-310_f64;
    let crv = NurbsCurve::from_points(
        1,
        &[[0.0, 0.0], [s, 0.0]],
        vec![0.0, 0.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let tgt = [0.7 * s, 0.2 * s];

    let default_res = crv.project_point(&tgt, Some(0.1), None).unwrap();
    assert!(default_res.converged);
    assert!(default_res.iterations > 0, "default halted at iter 0");
    assert!(
        (default_res.u - 0.7).abs() < 1e-11,
        "default u={}",
        default_res.u
    );
    assert!(
        (default_res.distance / s - 0.2).abs() < 1e-11,
        "default dist/s={}",
        default_res.distance / s
    );

    for &pt_tol in &[1e-12 * s, 1e-3 * s] {
        let opts = ProjectionOptions {
            point_tol: pt_tol,
            ..Default::default()
        };
        let res = crv.project_point(&tgt, Some(0.1), Some(opts)).unwrap();
        assert!(res.converged);
        assert!(res.iterations > 0, "pt_tol={pt_tol} halted at iter 0");
        assert!((res.u - 0.7).abs() < 1e-11, "pt_tol={pt_tol} u={}", res.u);
        assert!(
            (res.distance / s - 0.2).abs() < 1e-11,
            "pt_tol={pt_tol} dist/s={}",
            res.distance / s
        );
    }
}

#[test]
fn projection_independent_limits_contact_and_equal_distance() {
    // Two horizontal pieces, C_left=(2u,0) and C_right=(9+2u,0).
    let broken = NurbsCurve::new(
        1,
        2,
        vec![0., 0., 1., 0., 10., 0., 11., 0.],
        vec![0., 0., 0.5, 0.5, 1., 1.],
        None,
    )
    .unwrap();
    let targets = [[2., 1.], [9., 1.], [5.5, 0.], [0.625, 1.], [10.375, 1.]];
    let flat: Vec<_> = targets.into_iter().flatten().collect();
    let batch = broken.project_points_batch(&flat, None, None).unwrap();
    for (i, target) in targets.iter().enumerate() {
        let l = target[0].clamp(0., 1.);
        let r = target[0].clamp(10., 11.);
        let distance = |x: f64| (x - target[0]).hypot(target[1]);
        let expected = distance(l).min(distance(r));
        let scalar = broken.project_point(target, None, None).unwrap();
        for (u, point, d, converged) in [
            (
                scalar.u,
                scalar.point.as_slice(),
                scalar.distance,
                scalar.converged,
            ),
            (
                batch.params[i],
                &batch.points[2 * i..2 * i + 2],
                batch.distances[i],
                batch.converged[i],
            ),
        ] {
            assert!(converged, "target: {target:?}");
            assert!((d - expected).abs() < 1e-13);
            assert!((distance(point[0]) - d).abs() < 1e-13);
            assert!(point[1].abs() < 1e-13);
            assert!([(l, l / 2.), (r, (r - 9.) / 2.)]
                .iter()
                .any(|&(x, param)| { (point[0] - x).abs() < 1e-13 && (u - param).abs() < 1e-13 }));
        }
    }

    // Quadratic Bernstein points for (t,(t-3/8)^2), tangent to y=0 at t=3/8.
    let tangent = NurbsCurve::new(
        2,
        2,
        vec![0., 9. / 64., 0.5, -15. / 64., 1., 25. / 64.],
        vec![0., 0., 0., 1., 1., 1.],
        None,
    )
    .unwrap();
    for (target, expected_distance) in [([0.375, 0.], 0.), ([0.375, -0.25], 0.25)] {
        let result = tangent.project_point(&target, None, None).unwrap();
        assert!(result.converged, "{result:?}");
        assert!((result.u - 0.375).abs() < 1e-12, "{result:?}");
        assert!((result.point[0] - 0.375).abs() < 1e-12 && result.point[1].abs() < 1e-13);
        assert!((result.distance - expected_distance).abs() < 1e-13);
    }

    // Two interior stationary minima on parallel horizontal pieces.
    let parallel = NurbsCurve::new(
        1,
        2,
        vec![0., -1., 1., -1., 0., 1., 1., 1.],
        vec![0., 0., 0.5, 0.5, 1., 1.],
        None,
    )
    .unwrap();
    let result = parallel.project_point(&[0.375, 0.], None, None).unwrap();
    assert!(
        result.converged && (result.distance - 1.).abs() < 1e-13,
        "{result:?}"
    );
    assert!((result.point[0] - 0.375).abs() < 1e-13);
    let expected_u = if result.point[1] < 0. { 0.1875 } else { 0.6875 };
    assert!((result.u - expected_u).abs() < 1e-13);
    assert!((result.point[1].abs() - 1.).abs() < 1e-13);
}

#[test]
fn last_step_open_pins_and_unresolved_interior() {
    let curve = NurbsCurve::from_points(
        2,
        &[[0., 0.], [1., 1.5], [2., 0.]],
        vec![0., 0., 0., 1., 1., 1.],
        Some(vec![1., 2., 1.]),
    )
    .unwrap();
    let run = |max_iter| {
        curve
            .project_points_batch(
                &[-1., -0.2, 3., -0.2, 0.55, 0.25],
                Some(&[0.2, 0.8, 0.92]),
                Some(ProjectionOptions {
                    max_iter,
                    ..Default::default()
                }),
            )
            .unwrap()
    };
    let one = run(1);
    let two = run(2);
    assert_eq!(one.iterations, [1; 3]);
    assert_eq!(one.params[..2], [0., 1.]);
    assert_eq!(one.points[..4], two.points[..4]);
    assert_eq!(one.distances[..2], two.distances[..2]);
    assert_eq!(one.converged, [true, true, false]);
}

#[test]
fn last_step_corner_and_wrapped_seam_require_both_sides() {
    let curve = NurbsCurve::from_points(
        1,
        &[[0., 0.], [1., 0.], [0., 1.], [0., 0.]],
        vec![0., 0., 0.25, 0.75, 1., 1.],
        None,
    )
    .unwrap();
    let opts = ProjectionOptions {
        max_iter: 1,
        ..Default::default()
    };
    for (target, expected, converged) in [
        ([1.5, -0.5], 0.25, true),
        ([-0.25, -0.25], 0., true),
        ([0., 0.5], 0., false),
    ] {
        let r = curve
            .project_point(&target, Some(0.125), Some(opts))
            .unwrap();
        assert_eq!(r.u, expected, "{target:?} {r:?}");
        assert_eq!(r.converged, converged, "{target:?} {r:?}");
        assert_eq!(r.iterations, 1);
    }
}

#[test]
fn distant_rational_line_uses_projected_fraction() {
    let c = NurbsCurve::from_points(
        1,
        &[[1., 0.], [0., 0.]],
        vec![2., 2., 6., 6.],
        Some(vec![2., 6.]),
    )
    .unwrap();
    for initial in [None, Some(4.)] {
        for (x, expected) in [(0.75, 2.4), (1.25, 2.), (-0.25, 6.)] {
            let a = c.project_point(&[x, 2f64.powi(42)], initial, None).unwrap();
            assert!(a.converged);
            assert!((a.u - expected).abs() < 1e-14);
            assert!((a.point[0] - x.clamp(0., 1.)).abs() < 1e-14);
        }
    }
}
