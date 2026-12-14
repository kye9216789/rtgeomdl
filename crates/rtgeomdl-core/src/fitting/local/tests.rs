use super::*;
use crate::basis::Side;
use crate::curve::NurbsCurve;
use crate::query::project_points_batch;

#[test]
fn test_s9_3_local_interp_locality_collinearity_and_a9_12_corners() {
    let mut pts = Vec::new();
    for k in 0..9 {
        let x = k as f64;
        let y = (0.7 * x).sin() * 1.5;
        pts.push(x);
        pts.push(y);
    }

    let para = interp_local_parabolic(&pts, 2, TangentMethod::Akima5Point).unwrap();
    assert_eq!(para.degree(), 2);
    let proj_p = project_points_batch(&para, &pts, None, None).unwrap();
    for &d in &proj_p.distances {
        assert!(d < 1e-11, "parabolic interp dist={d}");
    }

    let cubic = interp_local_cubic(&pts, 2, TangentMethod::Akima5Point).unwrap();
    assert_eq!(cubic.degree(), 3);
    let proj_c = project_points_batch(&cubic, &pts, None, None).unwrap();
    for &d in &proj_c.distances {
        assert!(d < 1e-11, "cubic interp dist={d}");
    }

    let mut pts_pert = pts.clone();
    pts_pert[4 * 2 + 1] += 0.5;
    let cubic_pert = interp_local_cubic(&pts_pert, 2, TangentMethod::Akima5Point).unwrap();
    for d in 0..2 {
        assert_eq!(cubic.ctrlpts()[d], cubic_pert.ctrlpts()[d]);
        assert_eq!(cubic.ctrlpts()[2 + d], cubic_pert.ctrlpts()[2 + d]);
        let last_off = (cubic.num_ctrlpts() - 1) * 2 + d;
        assert_eq!(cubic.ctrlpts()[last_off], cubic_pert.ctrlpts()[last_off]);
    }

    let col_pts = [0.0, 0.0, 1.0, 2.0, 2.5, 5.0, 4.0, 8.0, 5.0, 10.0];
    let col_para = interp_local_parabolic(&col_pts, 2, TangentMethod::Akima5Point).unwrap();
    let col_cubic = interp_local_cubic(&col_pts, 2, TangentMethod::Akima5Point).unwrap();
    for k in 0..=20 {
        let u = k as f64 / 20.0;
        let pp = col_para.eval(u).unwrap();
        let pc = col_cubic.eval(u).unwrap();
        assert!((pp[1] - 2.0 * pp[0]).abs() < 1e-12);
        assert!((pc[1] - 2.0 * pc[0]).abs() < 1e-12);
    }

    let bez_ref = NurbsCurve::from_points(
        3,
        &[[0.0, 0.0], [1.0, 2.0], [2.5, -0.5], [4.0, 1.5]],
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let bez_samples = bez_ref
        .eval_batch(&(0..=30).map(|i| i as f64 / 30.0).collect::<Vec<_>>())
        .unwrap();
    let exact_approx =
        approx_local_cubic(&bez_samples, 2, 1e-3, TangentMethod::Bessel, 45.0).unwrap();
    assert!(exact_approx.converged);
    assert!(exact_approx.max_error <= 1e-3);

    let mut l_shape = Vec::new();
    for i in 0..=10 {
        l_shape.push(i as f64 * 0.2);
        l_shape.push(0.0);
    }
    for i in 1..=10 {
        l_shape.push(2.0);
        l_shape.push(i as f64 * 0.2);
    }
    let l_res = approx_local_cubic(&l_shape, 2, 1e-4, TangentMethod::Akima5Point, 45.0).unwrap();
    assert!(l_res.converged);
    assert!(l_res.max_error < 1e-10);
    let uniq = crate::knot::unique_knots_and_mults(l_res.curve.knots()).unwrap();
    let has_triple_corner = uniq[1..uniq.len() - 1].iter().any(|&(_, m)| m == 3);
    assert!(has_triple_corner);
    let corner_u = uniq[1..uniq.len() - 1]
        .iter()
        .find(|&&(_, m)| m == 3)
        .unwrap()
        .0;
    let t_left = l_res.curve.tangent_side(corner_u, Side::Left).unwrap();
    let t_right = l_res.curve.tangent_side(corner_u, Side::Right).unwrap();
    assert!((t_left[0] - 1.0).abs() < 1e-10 && t_left[1].abs() < 1e-10);
    assert!(t_right[0].abs() < 1e-10 && (t_right[1] - 1.0).abs() < 1e-10);
}

#[test]
fn test_s9_3_3_and_a9_11_local_rat_quadratic() {
    let mut arc_pts = Vec::new();
    for k in 0..=24 {
        let theta = 0.5 * std::f64::consts::PI * (k as f64 / 24.0);
        arc_pts.push(2.0 * theta.cos());
        arc_pts.push(2.0 * theta.sin());
    }
    let rq_interp = interp_local_rat_quadratic(&arc_pts, 2, TangentMethod::Akima5Point).unwrap();
    assert_eq!(rq_interp.degree(), 2);
    assert!(rq_interp.is_rational());
    assert!(rq_interp.weights().unwrap().iter().all(|&w| w > 0.0));
    let proj_i = project_points_batch(&rq_interp, &arc_pts, None, None).unwrap();
    for &d in &proj_i.distances {
        assert!(d < 1e-10);
    }

    let rq_approx =
        approx_local_rat_quadratic(&arc_pts, 2, 1e-3, TangentMethod::Akima5Point, 45.0).unwrap();
    assert!(rq_approx.converged);
    assert_eq!(rq_approx.curve.degree(), 2);
    assert!(rq_approx.max_error <= 1e-3 + 1e-10);
    assert!(rq_approx.curve.num_ctrlpts() < 25);

    let mut s_curve = Vec::new();
    for k in 0..=30 {
        let x = k as f64 * 0.2;
        s_curve.push(x);
        s_curve.push((0.5 * std::f64::consts::PI * x / 3.0).sin());
    }
    let s_res =
        approx_local_rat_quadratic(&s_curve, 2, 1e-3, TangentMethod::Akima5Point, 45.0).unwrap();
    assert!(s_res.converged);
    assert!(s_res.curve.weights().unwrap().iter().all(|&w| w > 0.0));
    assert!(s_res.max_error <= 1e-3 + 1e-10);
}
