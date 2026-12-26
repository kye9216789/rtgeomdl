use super::*;
use crate::basis::Side;
use crate::conics::make_nurbs_circle;
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::surface::NurbsSurface;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn sample_curve(degree: usize, dim: usize, rational: bool, scale: f64) -> NurbsCurve {
    let n = degree + 4;
    let mut knots = vec![0.0; degree + 1];
    for i in 1..(n - degree) {
        knots.push(i as f64 / (n - degree) as f64);
    }
    knots.extend(std::iter::repeat_n(1.0, degree + 1));

    let mut ctrlpts = Vec::with_capacity(n * dim);
    let mut weights = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64 / (n - 1) as f64;
        for d in 0..dim {
            let v = scale * (t * (d as f64 + 1.0) + 0.35 * ((i * 5 + d * 3) as f64).sin());
            ctrlpts.push(v);
        }
        weights.push(0.4 + 1.8 * ((i as f64) * 0.9 + 0.2).sin().abs());
    }
    NurbsCurve::new(degree, dim, ctrlpts, knots, rational.then_some(weights)).unwrap()
}

fn sample_surface(pu: usize, pv: usize, dim: usize, rational: bool) -> NurbsSurface {
    let nu = pu + 3;
    let nv = pv + 2;
    let mut ku = vec![0.0; pu + 1];
    for i in 1..(nu - pu) {
        ku.push(i as f64 / (nu - pu) as f64);
    }
    ku.extend(std::iter::repeat_n(1.0, pu + 1));

    let mut kv = vec![0.0; pv + 1];
    for j in 1..(nv - pv) {
        kv.push(j as f64 / (nv - pv) as f64);
    }
    kv.extend(std::iter::repeat_n(1.0, pv + 1));

    let mut ctrlpts = Vec::with_capacity(nu * nv * dim);
    let mut weights = Vec::with_capacity(nu * nv);
    for i in 0..nu {
        for j in 0..nv {
            let u = i as f64 / (nu - 1) as f64;
            let v = j as f64 / (nv - 1) as f64;
            for d in 0..dim {
                let base = match d {
                    0 => 2.0 * u - 0.5 * v,
                    1 => 1.5 * v + 0.3 * (u * 3.0).cos(),
                    _ => 0.4 * ((i * 3 + j * 5 + d) as f64).sin() + 0.2 * u * v,
                };
                ctrlpts.push(base);
            }
            weights.push(0.5 + 1.5 * ((i * 2 + j * 3) as f64 * 0.6).cos().abs());
        }
    }
    NurbsSurface::new(pu, pv, nu, nv, dim, ctrlpts, ku, kv, rational.then_some(weights)).unwrap()
}

#[test]
fn test_curve_eval_vjp_jvp_fd_adjoint_and_weight_invariance() {
    let params = [0.05, 0.21, 0.47, 0.73, 0.94];
    for &degree in &[1usize, 2, 3, 5] {
        for &dim in &[1usize, 2, 3, 4] {
            for &rational in &[false, true] {
                for &scale in &[1e-5, 1.0, 1e5] {
                    if degree == 5 && scale != 1.0 {
                        continue;
                    }
                    let curve = sample_curve(degree, dim, rational, scale);
                    let grad_out: Vec<f64> = (0..params.len() * dim)
                        .map(|i| ((i as f64 + 1.0) * 0.73).sin())
                        .collect();

                    let vjp = curve_eval_vjp(&curve, &params, &grad_out).unwrap();
                    assert_eq!(vjp.grad_u.len(), params.len());
                    assert_eq!(vjp.grad_ctrlpts.len(), curve.ctrlpts().len());
                    assert_eq!(vjp.grad_weights.is_some(), rational);

                    let tan_u: Vec<f64> = (0..params.len())
                        .map(|i| ((i as f64 + 2.0) * 0.51).cos())
                        .collect();
                    let tan_p: Vec<f64> = (0..curve.ctrlpts().len())
                        .map(|i| scale * ((i as f64 + 1.0) * 0.29).sin())
                        .collect();
                    let tan_w = rational.then(|| {
                        (0..curve.num_ctrlpts())
                            .map(|i| ((i as f64 + 3.0) * 0.43).cos())
                            .collect::<Vec<_>>()
                    });

                    let jvp = curve_eval_jvp(
                        &curve,
                        &params,
                        Some(&tan_u),
                        Some(&tan_p),
                        tan_w.as_deref(),
                    )
                    .unwrap();

                    let lhs = dot(&grad_out, &jvp);
                    let mut rhs = dot(&vjp.grad_u, &tan_u) + dot(&vjp.grad_ctrlpts, &tan_p);
                    if let (Some(gw), Some(tw)) = (vjp.grad_weights.as_deref(), tan_w.as_deref()) {
                        rhs += dot(gw, tw);
                        let inv_check = dot(curve.weights().unwrap(), gw).abs();
                        let gw_norm = gw.iter().map(|v| v.abs()).sum::<f64>().max(1.0);
                        assert!(
                            inv_check <= 1e-12 * gw_norm,
                            "weight scale invariance violated: {inv_check} (norm={gw_norm})"
                        );
                    }
                    let adj_scale = lhs.abs().max(rhs.abs()).max(1.0);
                    assert!(
                        (lhs - rhs).abs() <= 1e-12 * adj_scale,
                        "adjoint mismatch p={degree} dim={dim} rat={rational} scale={scale}: {lhs} vs {rhs}"
                    );

                    if scale == 1.0 && dim <= 3 {
                        let eps = 1e-6;
                        for k in 0..params.len() {
                            let mut p_plus = params;
                            let mut p_minus = params;
                            p_plus[k] += eps;
                            p_minus[k] -= eps;
                            let f_plus = dot(&grad_out, &curve.eval_batch(&p_plus).unwrap());
                            let f_minus = dot(&grad_out, &curve.eval_batch(&p_minus).unwrap());
                            let fd = (f_plus - f_minus) / (2.0 * eps);
                            let sc = fd.abs().max(vjp.grad_u[k].abs()).max(1.0);
                            assert!(
                                (vjp.grad_u[k] - fd).abs() <= 1e-6 * sc,
                                "grad_u FD mismatch p={degree} dim={dim} rat={rational} k={k}: {} vs {fd}",
                                vjp.grad_u[k]
                            );
                        }

                        for j in 0..curve.ctrlpts().len() {
                            let mut cp_plus = curve.ctrlpts().to_vec();
                            let mut cp_minus = curve.ctrlpts().to_vec();
                            cp_plus[j] += eps;
                            cp_minus[j] -= eps;
                            let c_plus = NurbsCurve::new(
                                degree,
                                dim,
                                cp_plus,
                                curve.knots().to_vec(),
                                curve.weights().map(|w| w.to_vec()),
                            )
                            .unwrap();
                            let c_minus = NurbsCurve::new(
                                degree,
                                dim,
                                cp_minus,
                                curve.knots().to_vec(),
                                curve.weights().map(|w| w.to_vec()),
                            )
                            .unwrap();
                            let fd = (dot(&grad_out, &c_plus.eval_batch(&params).unwrap())
                                - dot(&grad_out, &c_minus.eval_batch(&params).unwrap()))
                                / (2.0 * eps);
                            let sc = fd.abs().max(vjp.grad_ctrlpts[j].abs()).max(1.0);
                            assert!(
                                (vjp.grad_ctrlpts[j] - fd).abs() <= 1e-6 * sc,
                                "grad_p FD mismatch p={degree} dim={dim} rat={rational} j={j}: {} vs {fd}",
                                vjp.grad_ctrlpts[j]
                            );
                        }

                        if let Some(ws) = curve.weights() {
                            let gw = vjp.grad_weights.as_deref().unwrap();
                            for j in 0..ws.len() {
                                let mut w_plus = ws.to_vec();
                                let mut w_minus = ws.to_vec();
                                w_plus[j] += eps;
                                w_minus[j] -= eps;
                                let c_plus = NurbsCurve::new(
                                    degree,
                                    dim,
                                    curve.ctrlpts().to_vec(),
                                    curve.knots().to_vec(),
                                    Some(w_plus),
                                )
                                .unwrap();
                                let c_minus = NurbsCurve::new(
                                    degree,
                                    dim,
                                    curve.ctrlpts().to_vec(),
                                    curve.knots().to_vec(),
                                    Some(w_minus),
                                )
                                .unwrap();
                                let fd = (dot(&grad_out, &c_plus.eval_batch(&params).unwrap())
                                    - dot(&grad_out, &c_minus.eval_batch(&params).unwrap()))
                                    / (2.0 * eps);
                                let sc = fd.abs().max(gw[j].abs()).max(1.0);
                                assert!(
                                    (gw[j] - fd).abs() <= 1e-6 * sc,
                                    "grad_w FD mismatch p={degree} dim={dim} j={j}: {} vs {fd}",
                                    gw[j]
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_curve_eval_ders_vjp_jvp_including_order_gt_degree_on_rational_circle() {
    let circle = make_nurbs_circle(
        &[0.0, 0.0, 0.0],
        &[1.0, 0.0, 0.0],
        &[0.0, 1.0, 0.0],
        2.5,
        0.0,
        std::f64::consts::TAU,
    )
    .unwrap();
    let bspline = sample_curve(3, 3, false, 1.0);
    let params = [0.08, 0.37, 0.62, 0.89];

    for (label, curve, orders) in [
        ("rat_circle_p2", &circle, &[0usize, 1, 2, 3, 4][..]),
        ("bspline_p3", &bspline, &[0usize, 1, 2, 3, 4][..]),
    ] {
        let dim = curve.dim();
        let rational = curve.is_rational();
        for &order in orders {
            let stride = (order + 1) * dim;
            let grad_out: Vec<f64> = (0..params.len() * stride)
                .map(|i| ((i as f64 + 1.0) * 0.61).sin())
                .collect();

            let vjp = curve_eval_ders_vjp(curve, &params, order, &grad_out).unwrap();
            let tan_u: Vec<f64> = (0..params.len())
                .map(|i| ((i as f64 + 1.0) * 0.33).cos())
                .collect();
            let tan_p: Vec<f64> = (0..curve.ctrlpts().len())
                .map(|i| ((i as f64 + 2.0) * 0.47).sin())
                .collect();
            let tan_w = rational.then(|| {
                (0..curve.num_ctrlpts())
                    .map(|i| ((i as f64 + 1.0) * 0.23).cos())
                    .collect::<Vec<_>>()
            });

            let jvp = curve_eval_ders_jvp(
                curve,
                &params,
                order,
                Some(&tan_u),
                Some(&tan_p),
                tan_w.as_deref(),
            )
            .unwrap();

            let lhs = dot(&grad_out, &jvp);
            let mut rhs = dot(&vjp.grad_u, &tan_u) + dot(&vjp.grad_ctrlpts, &tan_p);
            if let (Some(gw), Some(tw)) = (vjp.grad_weights.as_deref(), tan_w.as_deref()) {
                rhs += dot(gw, tw);
                let inv_check = dot(curve.weights().unwrap(), gw).abs();
                let gw_norm = gw.iter().map(|v| v.abs()).sum::<f64>().max(1.0);
                assert!(
                    inv_check <= 1e-11 * gw_norm,
                    "{label} order={order} weight scale invariance: {inv_check}"
                );
            }
            let sc = lhs.abs().max(rhs.abs()).max(1.0);
            assert!(
                (lhs - rhs).abs() <= 1e-11 * sc,
                "{label} order={order} adjoint mismatch: {lhs} vs {rhs}"
            );

            let eps = 1e-6;
            let eval_scalar = |c: &NurbsCurve, ps: &[f64]| {
                dot(&grad_out, &c.eval_ders_batch(ps, order).unwrap())
            };

            let mut p_plus = params;
            let mut p_minus = params;
            p_plus[1] += eps;
            p_minus[1] -= eps;
            let fd_u = (eval_scalar(curve, &p_plus) - eval_scalar(curve, &p_minus)) / (2.0 * eps);
            let sc_u = fd_u.abs().max(vjp.grad_u[1].abs()).max(1.0);
            assert!(
                (vjp.grad_u[1] - fd_u).abs() <= 1e-5 * sc_u,
                "{label} order={order} grad_u FD: {} vs {fd_u}",
                vjp.grad_u[1]
            );

            for j in [0usize, 3, curve.ctrlpts().len() - 1] {
                let mut cp_plus = curve.ctrlpts().to_vec();
                let mut cp_minus = curve.ctrlpts().to_vec();
                cp_plus[j] += eps;
                cp_minus[j] -= eps;
                let c_plus = NurbsCurve::new(
                    curve.degree(),
                    dim,
                    cp_plus,
                    curve.knots().to_vec(),
                    curve.weights().map(|w| w.to_vec()),
                )
                .unwrap();
                let c_minus = NurbsCurve::new(
                    curve.degree(),
                    dim,
                    cp_minus,
                    curve.knots().to_vec(),
                    curve.weights().map(|w| w.to_vec()),
                )
                .unwrap();
                let fd_p = (eval_scalar(&c_plus, &params) - eval_scalar(&c_minus, &params))
                    / (2.0 * eps);
                let sc_p = fd_p.abs().max(vjp.grad_ctrlpts[j].abs()).max(1.0);
                assert!(
                    (vjp.grad_ctrlpts[j] - fd_p).abs() <= 1e-5 * sc_p,
                    "{label} order={order} grad_p[{j}] FD: {} vs {fd_p}",
                    vjp.grad_ctrlpts[j]
                );
            }

            if let Some(ws) = curve.weights() {
                let gw = vjp.grad_weights.as_deref().unwrap();
                for j in [0usize, 2, ws.len() - 1] {
                    let mut w_plus = ws.to_vec();
                    let mut w_minus = ws.to_vec();
                    w_plus[j] += eps;
                    w_minus[j] -= eps;
                    let c_plus = NurbsCurve::new(
                        curve.degree(),
                        dim,
                        curve.ctrlpts().to_vec(),
                        curve.knots().to_vec(),
                        Some(w_plus),
                    )
                    .unwrap();
                    let c_minus = NurbsCurve::new(
                        curve.degree(),
                        dim,
                        curve.ctrlpts().to_vec(),
                        curve.knots().to_vec(),
                        Some(w_minus),
                    )
                    .unwrap();
                    let fd_w = (eval_scalar(&c_plus, &params) - eval_scalar(&c_minus, &params))
                        / (2.0 * eps);
                    let sc_w = fd_w.abs().max(gw[j].abs()).max(1.0);
                    assert!(
                        (gw[j] - fd_w).abs() <= 1e-5 * sc_w,
                        "{label} order={order} grad_w[{j}] FD: {} vs {fd_w}",
                        gw[j]
                    );
                }
            }
        }
    }
}

#[test]
fn test_curve_vjp_c0_kink_right_limit_and_error_guards() {
    let knots = vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0];
    let ctrlpts = vec![0.0, 0.0, 0.5, 1.0, 1.0, 0.0, 1.5, -1.0, 2.0, 0.5];
    let curve = NurbsCurve::new(2, 2, ctrlpts, knots, None).unwrap();
    let grad_out = [0.7, -1.3];
    let vjp = curve_eval_vjp(&curve, &[0.5], &grad_out).unwrap();
    let eps = 1e-7;
    let f0 = dot(&grad_out, &curve.eval(0.5).unwrap());
    let f_right = dot(&grad_out, &curve.eval(0.5 + eps).unwrap());
    let fd_right = (f_right - f0) / eps;
    assert!((vjp.grad_u[0] - fd_right).abs() < 1e-5);

    let empty = curve_eval_vjp(&curve, &[], &[]).unwrap();
    assert!(empty.grad_u.is_empty());
    assert_eq!(empty.grad_ctrlpts, vec![0.0; 10]);
    assert!(empty.grad_weights.is_none());

    assert!(matches!(
        curve_eval_vjp(&curve, &[1.1], &grad_out),
        Err(NurbsError::ParameterOutOfDomain { .. })
    ));
    assert!(matches!(
        curve_eval_vjp(&curve, &[0.5], &[f64::NAN, 1.0]),
        Err(NurbsError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        curve_eval_vjp(&curve, &[0.5], &[1.0]),
        Err(NurbsError::OutputBufferMismatch { .. })
    ));
    assert!(matches!(
        curve_eval_jvp(&curve, &[0.5], None, None, Some(&[1.0; 5])),
        Err(NurbsError::InvalidParameters { .. })
    ));
}

#[test]
fn empty_grid_checks_match_vjp() {
    let s = sample_surface(2, 1, 3, true);
    for (us, vs) in [(&[0.5][..], &[][..]), (&[][..], &[0.5][..])] {
        let out = s.eval_grid(us, vs).unwrap();
        let grad = surface_eval_grid_vjp(&s, us, vs, &out).unwrap();
        assert_eq!(grad.grad_u, vec![0.0; us.len()]);
        assert_eq!(grad.grad_v, vec![0.0; vs.len()]);
        assert_eq!(grad.grad_ctrlpts, vec![0.0; s.ctrlpts().len()]);
        assert_eq!(grad.grad_weights.unwrap(), vec![0.0; s.weights().unwrap().len()]);
    }
    for (us, vs) in [(&[2.0][..], &[][..]), (&[][..], &[2.0][..])] {
        let err = s.eval_grid(us, vs).unwrap_err();
        if us.is_empty() {
            assert!(matches!(err, NurbsError::ParameterVOutOfDomain { .. }));
        } else {
            assert!(matches!(err, NurbsError::ParameterOutOfDomain { .. }));
        }
        assert_eq!(surface_eval_grid_vjp(&s, us, vs, &[]).unwrap_err(), err);
    }
}

#[test]
fn test_surface_eval_batch_grid_and_ders1_vjp_jvp_fd_and_adjoint() {
    let us = [0.07, 0.34, 0.68, 0.91];
    let vs = [0.11, 0.45, 0.79];

    for &rational in &[false, true] {
        let surf = sample_surface(2, 3, 3, rational);
        let dim = surf.dim();

        let mut flat_u = Vec::new();
        let mut flat_v = Vec::new();
        for &u in &us {
            for &v in &vs {
                flat_u.push(u);
                flat_v.push(v);
            }
        }
        let grad_grid: Vec<f64> = (0..us.len() * vs.len() * dim)
            .map(|i| ((i as f64 + 1.0) * 0.57).sin())
            .collect();

        let batch_vjp = surface_eval_vjp(&surf, &flat_u, &flat_v, &grad_grid).unwrap();
        let grid_vjp = surface_eval_grid_vjp(&surf, &us, &vs, &grad_grid).unwrap();

        for r in 0..us.len() {
            let sum_u: f64 = (0..vs.len()).map(|c| batch_vjp.grad_u[r * vs.len() + c]).sum();
            assert!((grid_vjp.grad_u[r] - sum_u).abs() <= 1e-13 * sum_u.abs().max(1.0));
        }
        for c in 0..vs.len() {
            let sum_v: f64 = (0..us.len()).map(|r| batch_vjp.grad_v[r * vs.len() + c]).sum();
            assert!((grid_vjp.grad_v[c] - sum_v).abs() <= 1e-13 * sum_v.abs().max(1.0));
        }
        for (a, b) in grid_vjp.grad_ctrlpts.iter().zip(batch_vjp.grad_ctrlpts.iter()) {
            assert!((a - b).abs() <= 1e-13 * b.abs().max(1.0));
        }
        if let (Some(gw1), Some(gw2)) = (&grid_vjp.grad_weights, &batch_vjp.grad_weights) {
            for (a, b) in gw1.iter().zip(gw2.iter()) {
                assert!((a - b).abs() <= 1e-13 * b.abs().max(1.0));
            }
            let inv = dot(surf.weights().unwrap(), gw1).abs();
            let norm = gw1.iter().map(|v| v.abs()).sum::<f64>().max(1.0);
            assert!(inv <= 1e-12 * norm);
        }

        let tan_u: Vec<f64> = (0..flat_u.len()).map(|i| ((i as f64 + 1.0) * 0.41).cos()).collect();
        let tan_v: Vec<f64> = (0..flat_v.len()).map(|i| ((i as f64 + 2.0) * 0.63).sin()).collect();
        let tan_p: Vec<f64> = (0..surf.ctrlpts().len())
            .map(|i| ((i as f64 + 1.0) * 0.19).sin())
            .collect();
        let tan_w = rational.then(|| {
            (0..surf.num_ctrlpts_u() * surf.num_ctrlpts_v())
                .map(|i| ((i as f64 + 1.0) * 0.37).cos())
                .collect::<Vec<_>>()
        });
        let jvp = surface_eval_jvp(
            &surf,
            &flat_u,
            &flat_v,
            Some(&tan_u),
            Some(&tan_v),
            Some(&tan_p),
            tan_w.as_deref(),
        )
        .unwrap();
        let lhs = dot(&grad_grid, &jvp);
        let mut rhs = dot(&batch_vjp.grad_u, &tan_u)
            + dot(&batch_vjp.grad_v, &tan_v)
            + dot(&batch_vjp.grad_ctrlpts, &tan_p);
        if let (Some(gw), Some(tw)) = (batch_vjp.grad_weights.as_deref(), tan_w.as_deref()) {
            rhs += dot(gw, tw);
        }
        assert!((lhs - rhs).abs() <= 1e-12 * lhs.abs().max(rhs.abs()).max(1.0));

        let eps = 1e-6;
        let grad_s: Vec<f64> = (0..flat_u.len() * dim)
            .map(|i| ((i as f64 + 1.0) * 0.31).sin())
            .collect();
        let grad_su: Vec<f64> = (0..flat_u.len() * dim)
            .map(|i| ((i as f64 + 2.0) * 0.53).cos())
            .collect();
        let grad_sv: Vec<f64> = (0..flat_u.len() * dim)
            .map(|i| ((i as f64 + 3.0) * 0.71).sin())
            .collect();

        let d1_vjp =
            surface_eval_ders1_vjp(&surf, &flat_u, &flat_v, &grad_s, &grad_su, &grad_sv).unwrap();
        if let Some(gw) = d1_vjp.grad_weights.as_deref() {
            let inv = dot(surf.weights().unwrap(), gw).abs();
            let norm = gw.iter().map(|v| v.abs()).sum::<f64>().max(1.0);
            assert!(
                inv <= 1e-11 * norm,
                "surface ders1 weight scale invariance violated: {inv}"
            );
        }

        let eval_d1_obj = |s: &NurbsSurface, pu_arr: &[f64], pv_arr: &[f64]| {
            let mut acc = 0.0_f64;
            for k in 0..pu_arr.len() {
                let d = s.eval_ders(pu_arr[k], pv_arr[k], 1).unwrap();
                let s0 = &d[0..dim];
                let sv0 = &d[dim..2 * dim];
                let su0 = &d[2 * dim..3 * dim];
                acc += dot(&grad_s[k * dim..(k + 1) * dim], s0)
                    + dot(&grad_su[k * dim..(k + 1) * dim], su0)
                    + dot(&grad_sv[k * dim..(k + 1) * dim], sv0);
            }
            acc
        };

        let mut u_p = flat_u.clone();
        let mut u_m = flat_u.clone();
        u_p[4] += eps;
        u_m[4] -= eps;
        let fd_u = (eval_d1_obj(&surf, &u_p, &flat_v) - eval_d1_obj(&surf, &u_m, &flat_v))
            / (2.0 * eps);
        assert!(
            (d1_vjp.grad_u[4] - fd_u).abs() <= 1e-5 * fd_u.abs().max(1.0),
            "surface ders1 grad_u FD: {} vs {fd_u}",
            d1_vjp.grad_u[4]
        );

        let mut v_p = flat_v.clone();
        let mut v_m = flat_v.clone();
        v_p[4] += eps;
        v_m[4] -= eps;
        let fd_v = (eval_d1_obj(&surf, &flat_u, &v_p) - eval_d1_obj(&surf, &flat_u, &v_m))
            / (2.0 * eps);
        assert!(
            (d1_vjp.grad_v[4] - fd_v).abs() <= 1e-5 * fd_v.abs().max(1.0),
            "surface ders1 grad_v FD: {} vs {fd_v}",
            d1_vjp.grad_v[4]
        );

        for j in [0usize, 11, surf.ctrlpts().len() - 1] {
            let mut cp_p = surf.ctrlpts().to_vec();
            let mut cp_m = surf.ctrlpts().to_vec();
            cp_p[j] += eps;
            cp_m[j] -= eps;
            let sp = NurbsSurface::new(
                surf.degree_u(),
                surf.degree_v(),
                surf.num_ctrlpts_u(),
                surf.num_ctrlpts_v(),
                dim,
                cp_p,
                surf.knots_u().to_vec(),
                surf.knots_v().to_vec(),
                surf.weights().map(|w| w.to_vec()),
            )
            .unwrap();
            let sm = NurbsSurface::new(
                surf.degree_u(),
                surf.degree_v(),
                surf.num_ctrlpts_u(),
                surf.num_ctrlpts_v(),
                dim,
                cp_m,
                surf.knots_u().to_vec(),
                surf.knots_v().to_vec(),
                surf.weights().map(|w| w.to_vec()),
            )
            .unwrap();
            let fd_p = (eval_d1_obj(&sp, &flat_u, &flat_v) - eval_d1_obj(&sm, &flat_u, &flat_v))
                / (2.0 * eps);
            assert!(
                (d1_vjp.grad_ctrlpts[j] - fd_p).abs() <= 1e-5 * fd_p.abs().max(1.0),
                "surface ders1 grad_p[{j}] FD: {} vs {fd_p}",
                d1_vjp.grad_ctrlpts[j]
            );
        }

        if let Some(ws) = surf.weights() {
            let gw = d1_vjp.grad_weights.as_deref().unwrap();
            for j in [0usize, 5, ws.len() - 1] {
                let mut w_p = ws.to_vec();
                let mut w_m = ws.to_vec();
                w_p[j] += eps;
                w_m[j] -= eps;
                let sp = NurbsSurface::new(
                    surf.degree_u(),
                    surf.degree_v(),
                    surf.num_ctrlpts_u(),
                    surf.num_ctrlpts_v(),
                    dim,
                    surf.ctrlpts().to_vec(),
                    surf.knots_u().to_vec(),
                    surf.knots_v().to_vec(),
                    Some(w_p),
                )
                .unwrap();
                let sm = NurbsSurface::new(
                    surf.degree_u(),
                    surf.degree_v(),
                    surf.num_ctrlpts_u(),
                    surf.num_ctrlpts_v(),
                    dim,
                    surf.ctrlpts().to_vec(),
                    surf.knots_u().to_vec(),
                    surf.knots_v().to_vec(),
                    Some(w_m),
                )
                .unwrap();
                let fd_w = (eval_d1_obj(&sp, &flat_u, &flat_v)
                    - eval_d1_obj(&sm, &flat_u, &flat_v))
                    / (2.0 * eps);
                assert!(
                    (gw[j] - fd_w).abs() <= 1e-5 * fd_w.abs().max(1.0),
                    "surface ders1 grad_w[{j}] FD: {} vs {fd_w}",
                    gw[j]
                );
            }
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn test_diff_eval_rayon_parity_and_determinism() {
    let curve = sample_curve(3, 3, true, 1.0);
    let m = 4096usize;
    let params: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
    let grad_out: Vec<f64> = (0..m * 3).map(|i| ((i as f64) * 0.13).sin()).collect();

    let pool_1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let pool_4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let r1 = pool_1.install(|| curve_eval_vjp(&curve, &params, &grad_out).unwrap());
    let r4_a = pool_4.install(|| curve_eval_vjp(&curve, &params, &grad_out).unwrap());
    let r4_b = pool_4.install(|| curve_eval_vjp(&curve, &params, &grad_out).unwrap());

    assert_eq!(r4_a, r4_b);
    assert_eq!(r1.grad_u, r4_a.grad_u);
    for (a, b) in r1.grad_ctrlpts.iter().zip(r4_a.grad_ctrlpts.iter()) {
        assert!((a - b).abs() <= 1e-11 * a.abs().max(1.0));
    }
    for (a, b) in r1
        .grad_weights
        .as_deref()
        .unwrap()
        .iter()
        .zip(r4_a.grad_weights.as_deref().unwrap().iter())
    {
        assert!((a - b).abs() <= 1e-11 * a.abs().max(1.0));
    }
}

#[test]
fn test_project_curve_envelope_and_ift_circle_oracle_fd_boundary_kink_and_singular() {
    let radius = 2.5;
    let circle = make_nurbs_circle(
        &[0.0, 0.0, 0.0],
        &[1.0, 0.0, 0.0],
        &[0.0, 1.0, 0.0],
        radius,
        0.0,
        std::f64::consts::PI,
    )
    .unwrap();
    let dim = circle.dim();

    let targets = [3.6, 2.2, 0.4, 0.8, 1.1, -0.3];
    let proj = circle.project_points_batch(&targets, None, None).unwrap();
    let grad_d = [1.3, -0.7];

    for &squared in &[false, true] {
        let env = project_curve_distance_vjp(&circle, &targets, &proj.params, &grad_d, squared)
            .unwrap();
        let gw = env.grad_weights.as_deref().unwrap();
        let inv = dot(circle.weights().unwrap(), gw).abs();
        let gw_norm = gw.iter().map(|v| v.abs()).sum::<f64>().max(1.0);
        assert!(inv <= 1e-12 * gw_norm);

        let eval_obj = |c: &NurbsCurve, xs: &[f64]| {
            let pr = c.project_points_batch(xs, Some(&proj.params), None).unwrap();
            let mut acc = 0.0;
            for (k, &gd_k) in grad_d.iter().enumerate() {
                let val = if squared {
                    pr.distances[k] * pr.distances[k]
                } else {
                    pr.distances[k]
                };
                acc += gd_k * val;
            }
            acc
        };

        let eps = 1e-6;
        for i in 0..targets.len() {
            let mut xp = targets;
            let mut xm = targets;
            xp[i] += eps;
            xm[i] -= eps;
            let fd = (eval_obj(&circle, &xp) - eval_obj(&circle, &xm)) / (2.0 * eps);
            assert!(
                (env.grad_targets[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0),
                "circle env grad_x[{i}] sq={squared}: {} vs {fd}",
                env.grad_targets[i]
            );
        }
        for j in 0..circle.ctrlpts().len() {
            let mut cp = circle.ctrlpts().to_vec();
            let mut cm = circle.ctrlpts().to_vec();
            cp[j] += eps;
            cm[j] -= eps;
            let c_p = NurbsCurve::new(
                circle.degree(),
                dim,
                cp,
                circle.knots().to_vec(),
                circle.weights().map(|w| w.to_vec()),
            )
            .unwrap();
            let c_m = NurbsCurve::new(
                circle.degree(),
                dim,
                cm,
                circle.knots().to_vec(),
                circle.weights().map(|w| w.to_vec()),
            )
            .unwrap();
            let fd = (eval_obj(&c_p, &targets) - eval_obj(&c_m, &targets)) / (2.0 * eps);
            assert!(
                (env.grad_ctrlpts[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0),
                "circle env grad_p[{j}] sq={squared}: {} vs {fd}",
                env.grad_ctrlpts[j]
            );
        }
        for j in 0..circle.num_ctrlpts() {
            let mut wp = circle.weights().unwrap().to_vec();
            let mut wm = circle.weights().unwrap().to_vec();
            wp[j] += eps;
            wm[j] -= eps;
            let c_p = NurbsCurve::new(
                circle.degree(),
                dim,
                circle.ctrlpts().to_vec(),
                circle.knots().to_vec(),
                Some(wp),
            )
            .unwrap();
            let c_m = NurbsCurve::new(
                circle.degree(),
                dim,
                circle.ctrlpts().to_vec(),
                circle.knots().to_vec(),
                Some(wm),
            )
            .unwrap();
            let fd = (eval_obj(&c_p, &targets) - eval_obj(&c_m, &targets)) / (2.0 * eps);
            assert!(
                (gw[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0),
                "circle env grad_w[{j}] sq={squared}: {} vs {fd}",
                gw[j]
            );
        }
    }

    let grad_u = [0.9, -1.1];
    let grad_pts = [0.4, -0.6, 0.3, -0.5, 0.8, 0.2];
    let ift = project_curve_vjp(
        &circle,
        &targets,
        &proj.params,
        Some(&grad_u),
        Some(&grad_pts),
        Some(&grad_d),
        false,
    )
    .unwrap();
    assert_eq!(ift.clamped, vec![false, false]);
    assert_eq!(ift.singular, vec![false, false]);

    let eval_ift_obj = |c: &NurbsCurve, xs: &[f64]| {
        let pr = c.project_points_batch(xs, Some(&proj.params), None).unwrap();
        dot(&grad_u, &pr.params) + dot(&grad_pts, &pr.points) + dot(&grad_d, &pr.distances)
    };
    let eps = 1e-6;
    for i in 0..targets.len() {
        let mut xp = targets;
        let mut xm = targets;
        xp[i] += eps;
        xm[i] -= eps;
        let fd = (eval_ift_obj(&circle, &xp) - eval_ift_obj(&circle, &xm)) / (2.0 * eps);
        assert!(
            (ift.grad_targets[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0),
            "circle IFT grad_x[{i}]: {} vs {fd}",
            ift.grad_targets[i]
        );
    }
    for j in [0usize, 4, 7, circle.ctrlpts().len() - 1] {
        let mut cp = circle.ctrlpts().to_vec();
        let mut cm = circle.ctrlpts().to_vec();
        cp[j] += eps;
        cm[j] -= eps;
        let c_p = NurbsCurve::new(
            circle.degree(),
            dim,
            cp,
            circle.knots().to_vec(),
            circle.weights().map(|w| w.to_vec()),
        )
        .unwrap();
        let c_m = NurbsCurve::new(
            circle.degree(),
            dim,
            cm,
            circle.knots().to_vec(),
            circle.weights().map(|w| w.to_vec()),
        )
        .unwrap();
        let fd = (eval_ift_obj(&c_p, &targets) - eval_ift_obj(&c_m, &targets)) / (2.0 * eps);
        assert!(
            (ift.grad_ctrlpts[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0),
            "circle IFT grad_p[{j}]: {} vs {fd}",
            ift.grad_ctrlpts[j]
        );
    }
    let gw_ift = ift.grad_weights.as_deref().unwrap();
    for j in 0..circle.num_ctrlpts() {
        let mut wp = circle.weights().unwrap().to_vec();
        let mut wm = circle.weights().unwrap().to_vec();
        wp[j] += eps;
        wm[j] -= eps;
        let c_p = NurbsCurve::new(
            circle.degree(),
            dim,
            circle.ctrlpts().to_vec(),
            circle.knots().to_vec(),
            Some(wp),
        )
        .unwrap();
        let c_m = NurbsCurve::new(
            circle.degree(),
            dim,
            circle.ctrlpts().to_vec(),
            circle.knots().to_vec(),
            Some(wm),
        )
        .unwrap();
        let fd = (eval_ift_obj(&c_p, &targets) - eval_ift_obj(&c_m, &targets)) / (2.0 * eps);
        assert!(
            (gw_ift[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0),
            "circle IFT grad_w[{j}]: {} vs {fd}",
            gw_ift[j]
        );
    }

    let center = [0.0, 0.0, 0.0];
    let focal = project_curve_vjp(
        &circle,
        &center,
        &[0.35],
        Some(&[1.0]),
        None,
        None,
        false,
    )
    .unwrap();
    assert_eq!(focal.singular, vec![true]);
    assert!(focal.grad_targets.iter().all(|v| v.is_finite() && *v == 0.0));

    let on_pt = circle.eval(0.4).unwrap();
    let on_env = project_curve_distance_vjp(&circle, &on_pt, &[0.4], &[1.0], false).unwrap();
    assert!(on_env.grad_targets.iter().all(|v| v.is_finite() && *v == 0.0));
    assert!(on_env.grad_ctrlpts.iter().all(|v| v.is_finite() && *v == 0.0));

    let past_end = [3.5, -1.5, 0.0];
    let pr_end = circle.project_points_batch(&past_end, None, None).unwrap();
    assert!(pr_end.params[0] <= 1e-12);
    let end_ift = project_curve_vjp(
        &circle,
        &past_end,
        &pr_end.params,
        Some(&[1.0]),
        None,
        Some(&[1.0]),
        false,
    )
    .unwrap();
    assert_eq!(end_ift.clamped, vec![true]);
    let end_env = project_curve_distance_vjp(&circle, &past_end, &pr_end.params, &[1.0], false)
        .unwrap();
    for d in 0..3 {
        assert!((end_ift.grad_targets[d] - end_env.grad_targets[d]).abs() <= 1e-13);
    }

    let kink_curve = NurbsCurve::new(
        2,
        2,
        vec![0.0, 0.0, 0.5, 0.8, 1.0, 0.0, 1.5, 0.8, 2.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let kink_target = [1.0, -0.6];
    let pr_kink = kink_curve.project_points_batch(&kink_target, None, None).unwrap();
    assert!((pr_kink.params[0] - 0.5).abs() < 1e-10);
    let kink_ift = project_curve_vjp(
        &kink_curve,
        &kink_target,
        &pr_kink.params,
        Some(&[1.0]),
        None,
        Some(&[1.0]),
        false,
    )
    .unwrap();
    assert_eq!(kink_ift.clamped, vec![true]);
    assert!((kink_ift.grad_targets[0]).abs() <= 1e-12);
    assert!((kink_ift.grad_targets[1] - (-1.0)).abs() <= 1e-12);
}

#[test]
fn test_project_surface_envelope_and_ift_interior_edge_corner_and_on_surface() {
    for &rational in &[false, true] {
        let surf = sample_surface(2, 2, 3, rational);
        let dim = surf.dim();

        let s_int = surf.eval(0.42, 0.58).unwrap();
        let n_int = surf.normal(0.42, 0.58).unwrap();
        let x_int = [
            s_int[0] + 0.35 * n_int[0],
            s_int[1] + 0.35 * n_int[1],
            s_int[2] + 0.35 * n_int[2],
        ];

        let s_u0 = surf.eval(0.0, 0.37).unwrap();
        let d_u0 = surf.eval_ders(0.0, 0.37, 1).unwrap();
        let sv_u0 = &d_u0[dim..2 * dim];
        let su_u0 = &d_u0[2 * dim..3 * dim];
        let alpha_u = dot(su_u0, sv_u0) / dot(sv_u0, sv_u0);
        let x_u_edge = [
            s_u0[0] - 0.25 * (su_u0[0] - alpha_u * sv_u0[0]),
            s_u0[1] - 0.25 * (su_u0[1] - alpha_u * sv_u0[1]),
            s_u0[2] - 0.25 * (su_u0[2] - alpha_u * sv_u0[2]),
        ];

        let s_v1 = surf.eval(0.43, 1.0).unwrap();
        let d_v1 = surf.eval_ders(0.43, 1.0, 1).unwrap();
        let sv_v1 = &d_v1[dim..2 * dim];
        let su_v1 = &d_v1[2 * dim..3 * dim];
        let alpha_v = dot(sv_v1, su_v1) / dot(su_v1, su_v1);
        let x_v_edge = [
            s_v1[0] + 0.25 * (sv_v1[0] - alpha_v * su_v1[0]),
            s_v1[1] + 0.25 * (sv_v1[1] - alpha_v * su_v1[1]),
            s_v1[2] + 0.25 * (sv_v1[2] - alpha_v * su_v1[2]),
        ];

        let s_c00 = surf.eval(0.0, 0.0).unwrap();
        let x_corner = [s_c00[0] - 1.5, s_c00[1] - 1.5, s_c00[2] - 0.5];

        let mut targets = Vec::new();
        targets.extend_from_slice(&x_int);
        targets.extend_from_slice(&x_u_edge);
        targets.extend_from_slice(&x_v_edge);
        targets.extend_from_slice(&x_corner);

        let proj = surf.project_points_batch(&targets, None).unwrap();
        let grad_u = [0.7, -0.4, 0.5, 0.9];
        let grad_v = [-0.6, 0.8, -0.3, -0.5];
        let grad_pts: Vec<f64> = (0..targets.len())
            .map(|i| ((i as f64 + 1.0) * 0.43).sin())
            .collect();
        let grad_d = [1.1, -0.9, 0.6, 0.8];

        let env = project_surface_distance_vjp(
            &surf,
            &targets,
            &proj.params_u,
            &proj.params_v,
            &grad_d,
            true,
        )
        .unwrap();
        let ift = project_surface_vjp(
            &surf,
            &targets,
            &proj.params_u,
            &proj.params_v,
            Some(&grad_u),
            Some(&grad_v),
            Some(&grad_pts),
            Some(&grad_d),
            false,
        )
        .unwrap();

        assert_eq!(ift.clamped_u, vec![false, true, false, true]);
        assert_eq!(ift.clamped_v, vec![false, false, true, true]);
        assert_eq!(ift.singular, vec![false, false, false, false]);

        if let Some(gw) = ift.grad_weights.as_deref() {
            let inv = dot(surf.weights().unwrap(), gw).abs();
            let norm = gw.iter().map(|v| v.abs()).sum::<f64>().max(1.0);
            assert!(inv <= 1e-11 * norm);
        }

        let eps = 1e-6;
        let eval_env_obj = |s: &NurbsSurface, xs: &[f64]| {
            let pr = s.project_points_batch(xs, None).unwrap();
            (0..4)
                .map(|k| grad_d[k] * pr.distances[k] * pr.distances[k])
                .sum::<f64>()
        };
        let eval_ift_obj = |s: &NurbsSurface, xs: &[f64]| {
            let pr = s.project_points_batch(xs, None).unwrap();
            dot(&grad_u, &pr.params_u)
                + dot(&grad_v, &pr.params_v)
                + dot(&grad_pts, &pr.points)
                + dot(&grad_d, &pr.distances)
        };

        for i in 0..targets.len() {
            let mut xp = targets.clone();
            let mut xm = targets.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let fd_env = (eval_env_obj(&surf, &xp) - eval_env_obj(&surf, &xm)) / (2.0 * eps);
            assert!(
                (env.grad_targets[i] - fd_env).abs() <= 1e-4 * fd_env.abs().max(1.0),
                "surf env grad_x[{i}] rat={rational}: {} vs {fd_env}",
                env.grad_targets[i]
            );
            let fd_ift = (eval_ift_obj(&surf, &xp) - eval_ift_obj(&surf, &xm)) / (2.0 * eps);
            assert!(
                (ift.grad_targets[i] - fd_ift).abs() <= 1e-4 * fd_ift.abs().max(1.0),
                "surf IFT grad_x[{i}] rat={rational}: {} vs {fd_ift}",
                ift.grad_targets[i]
            );
        }

        for j in [0usize, 7, 19, surf.ctrlpts().len() - 1] {
            let mut cp = surf.ctrlpts().to_vec();
            let mut cm = surf.ctrlpts().to_vec();
            cp[j] += eps;
            cm[j] -= eps;
            let sp = NurbsSurface::new(
                surf.degree_u(),
                surf.degree_v(),
                surf.num_ctrlpts_u(),
                surf.num_ctrlpts_v(),
                dim,
                cp,
                surf.knots_u().to_vec(),
                surf.knots_v().to_vec(),
                surf.weights().map(|w| w.to_vec()),
            )
            .unwrap();
            let sm = NurbsSurface::new(
                surf.degree_u(),
                surf.degree_v(),
                surf.num_ctrlpts_u(),
                surf.num_ctrlpts_v(),
                dim,
                cm,
                surf.knots_u().to_vec(),
                surf.knots_v().to_vec(),
                surf.weights().map(|w| w.to_vec()),
            )
            .unwrap();
            let fd_ift = (eval_ift_obj(&sp, &targets) - eval_ift_obj(&sm, &targets)) / (2.0 * eps);
            assert!(
                (ift.grad_ctrlpts[j] - fd_ift).abs() <= 1e-4 * fd_ift.abs().max(1.0),
                "surf IFT grad_p[{j}] rat={rational}: {} vs {fd_ift}",
                ift.grad_ctrlpts[j]
            );
        }

        if let Some(ws) = surf.weights() {
            let gw = ift.grad_weights.as_deref().unwrap();
            for j in [0usize, 6, ws.len() - 1] {
                let mut wp = ws.to_vec();
                let mut wm = ws.to_vec();
                wp[j] += eps;
                wm[j] -= eps;
                let sp = NurbsSurface::new(
                    surf.degree_u(),
                    surf.degree_v(),
                    surf.num_ctrlpts_u(),
                    surf.num_ctrlpts_v(),
                    dim,
                    surf.ctrlpts().to_vec(),
                    surf.knots_u().to_vec(),
                    surf.knots_v().to_vec(),
                    Some(wp),
                )
                .unwrap();
                let sm = NurbsSurface::new(
                    surf.degree_u(),
                    surf.degree_v(),
                    surf.num_ctrlpts_u(),
                    surf.num_ctrlpts_v(),
                    dim,
                    surf.ctrlpts().to_vec(),
                    surf.knots_u().to_vec(),
                    surf.knots_v().to_vec(),
                    Some(wm),
                )
                .unwrap();
                let fd_w =
                    (eval_ift_obj(&sp, &targets) - eval_ift_obj(&sm, &targets)) / (2.0 * eps);
                assert!(
                    (gw[j] - fd_w).abs() <= 1e-4 * fd_w.abs().max(1.0),
                    "surf IFT grad_w[{j}]: {} vs {fd_w}",
                    gw[j]
                );
            }
        }

        let on_env =
            project_surface_distance_vjp(&surf, &s_int, &[0.42], &[0.58], &[1.0], false).unwrap();
        assert!(on_env.grad_targets.iter().all(|v| v.is_finite() && *v == 0.0));
        assert!(on_env.grad_ctrlpts.iter().all(|v| v.is_finite() && *v == 0.0));
    }
}

#[test]
fn test_curve_lsq_diff_plan_matches_approximate_curve_adjoint_and_fd() {
    use crate::fitting::approximate::approximate_curve;
    use crate::fitting::FitOptions;
    use crate::param::ParamMethod;

    let dim = 3usize;
    let m = 21usize;
    let mut points = Vec::with_capacity(m * dim);
    for k in 0..m {
        let t = k as f64 / (m - 1) as f64;
        points.push(2.0 * t + 0.1 * (t * 7.0).sin());
        points.push((t * 4.5).sin() + 0.2 * t);
        points.push(0.5 * (t * 3.0).cos() - 0.15 * t * t);
    }

    let cases = [
        (3usize, 8usize, false, 0.0_f64, false),
        (3, 8, true, 0.0, false),
        (3, 8, false, 0.05, false),
        (3, 8, true, 0.05, false),
        (3, 8, false, 0.02, true),
        (3, 8, true, 0.02, true),
        (3, m, false, 0.0, false),
        (3, m, true, 0.0, false),
        (1, 2, true, 0.0, false),
    ];

    let weights: Vec<f64> = (0..m).map(|k| 0.5 + ((k as f64) * 0.7).sin().abs()).collect();

    for &(degree, n_ctrl, pin, lam, use_w) in &cases {
        let pw = use_w.then_some(weights.as_slice());
        let (plan, curve) = CurveLsqDiffPlan::from_points(
            &points,
            dim,
            degree,
            n_ctrl,
            ParamMethod::ChordLength,
            pw,
            pin,
            lam,
            None,
            None,
        )
        .unwrap();

        if !use_w {
            let opts = FitOptions {
                param_method: ParamMethod::ChordLength,
                pin_endpoints: pin,
                smoothing_lambda: lam,
                ..FitOptions::default()
            };
            let ref_fit = approximate_curve(
                &points,
                dim,
                degree,
                n_ctrl,
                Some(opts),
                Some(plan.params()),
                Some(plan.knots()),
            )
            .unwrap();
            for (a, b) in curve.ctrlpts().iter().zip(ref_fit.curve.ctrlpts().iter()) {
                assert!(
                    (a - b).abs() <= 1e-12 * a.abs().max(1.0),
                    "LSQ parity mismatch deg={degree} n={n_ctrl} pin={pin} lam={lam}: {a} vs {b}"
                );
            }
        }

        let grad_p: Vec<f64> = (0..n_ctrl * dim)
            .map(|i| ((i as f64 + 1.0) * 0.67).sin())
            .collect();
        let dq: Vec<f64> = (0..m * dim)
            .map(|i| ((i as f64 + 2.0) * 0.41).cos())
            .collect();

        let grad_q = plan.vjp(&grad_p, dim).unwrap();
        let dp = plan.solve(&dq, dim).unwrap();
        let lhs = dot(&grad_p, &dp);
        let rhs = dot(&grad_q, &dq);
        let sc = lhs.abs().max(rhs.abs()).max(1.0);
        assert!(
            (lhs - rhs).abs() <= 1e-12 * sc,
            "LSQ curve adjoint mismatch deg={degree} n={n_ctrl} pin={pin} lam={lam} w={use_w}: {lhs} vs {rhs}"
        );

        let eps = 1e-6;
        for idx in [0usize, 1, 9, points.len() - 2, points.len() - 1] {
            let mut qp = points.clone();
            let mut qm = points.clone();
            qp[idx] += eps;
            qm[idx] -= eps;
            let fp = dot(&grad_p, &plan.solve(&qp, dim).unwrap());
            let fm = dot(&grad_p, &plan.solve(&qm, dim).unwrap());
            let fd = (fp - fm) / (2.0 * eps);
            assert!(
                (grad_q[idx] - fd).abs() <= 1e-7 * fd.abs().max(1.0),
                "LSQ curve FD mismatch idx={idx} deg={degree} n={n_ctrl} pin={pin} lam={lam} w={use_w}: {} vs {fd}",
                grad_q[idx]
            );
        }
    }
}

#[test]
fn test_surface_lsq_diff_plan_matches_approximate_surface_adjoint_and_fd() {
    use crate::fitting::surface::approximate_surface;
    use crate::fitting::FitOptions;
    use crate::param::ParamMethod;

    let nu_pts = 9usize;
    let nv_pts = 8usize;
    let dim = 3usize;
    let mut grid = Vec::with_capacity(nu_pts * nv_pts * dim);
    for i in 0..nu_pts {
        let u = i as f64 / (nu_pts - 1) as f64;
        for j in 0..nv_pts {
            let v = j as f64 / (nv_pts - 1) as f64;
            grid.push(2.0 * u + 0.1 * (v * 3.0).sin());
            grid.push(1.5 * v - 0.1 * (u * 2.5).cos());
            grid.push(0.4 * (u * 3.0).sin() * (v * 3.0).cos() + 0.2 * u * v);
        }
    }

    let cases = [
        (2usize, 3usize, 5usize, 5usize, false, 0.0_f64),
        (2, 3, 5, 5, true, 0.0),
        (2, 3, 5, 5, false, 0.03),
        (2, 3, 5, 5, true, 0.03),
        (2, 2, nu_pts, nv_pts, false, 0.0),
        (2, 2, nu_pts, 5, true, 0.01),
    ];

    for &(pu, pv, nu_c, nv_c, pin, lam) in &cases {
        let (plan, surf) = SurfaceLsqDiffPlan::from_grid(
            &grid,
            nu_pts,
            nv_pts,
            dim,
            pu,
            pv,
            nu_c,
            nv_c,
            ParamMethod::ChordLength,
            pin,
            lam,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let opts = FitOptions {
            param_method: ParamMethod::ChordLength,
            pin_endpoints: pin,
            smoothing_lambda: lam,
            ..FitOptions::default()
        };
        let ref_fit =
            approximate_surface(&grid, nu_pts, nv_pts, dim, pu, pv, nu_c, nv_c, &opts).unwrap();
        for (a, b) in surf.ctrlpts().iter().zip(ref_fit.surface.ctrlpts().iter()) {
            assert!(
                (a - b).abs() <= 1e-11 * a.abs().max(1.0),
                "surface LSQ parity mismatch pin={pin} lam={lam} nu={nu_c} nv={nv_c}: {a} vs {b}"
            );
        }

        let grad_p: Vec<f64> = (0..nu_c * nv_c * dim)
            .map(|i| ((i as f64 + 1.0) * 0.59).sin())
            .collect();
        let dgrid: Vec<f64> = (0..grid.len())
            .map(|i| ((i as f64 + 3.0) * 0.37).cos())
            .collect();

        let grad_q = plan.vjp(&grad_p, dim).unwrap();
        let dp = plan.solve(&dgrid, dim).unwrap();
        let lhs = dot(&grad_p, &dp);
        let rhs = dot(&grad_q, &dgrid);
        let sc = lhs.abs().max(rhs.abs()).max(1.0);
        assert!(
            (lhs - rhs).abs() <= 1e-12 * sc,
            "surface LSQ adjoint mismatch pin={pin} lam={lam} nu={nu_c} nv={nv_c}: {lhs} vs {rhs}"
        );

        let eps = 1e-6;
        for idx in [0usize, 5, 37, grid.len() - 1] {
            let mut gp = grid.clone();
            let mut gm = grid.clone();
            gp[idx] += eps;
            gm[idx] -= eps;
            let fp = dot(&grad_p, &plan.solve(&gp, dim).unwrap());
            let fm = dot(&grad_p, &plan.solve(&gm, dim).unwrap());
            let fd = (fp - fm) / (2.0 * eps);
            assert!(
                (grad_q[idx] - fd).abs() <= 1e-7 * fd.abs().max(1.0),
                "surface LSQ FD mismatch idx={idx} pin={pin} lam={lam}: {} vs {fd}",
                grad_q[idx]
            );
        }
        assert_eq!(plan.pin_endpoints(), pin);
        assert_eq!(plan.smoothing_lambda(), lam);
    }
}

#[test]
fn test_carbon_audit_p0_and_p1_regressions() {
    let kv_open = crate::knot::generate_periodic(3, 6).unwrap();
    let cp_open = vec![
        0.0, 0.0, 1.0, 0.5, 2.0, 0.0, 3.0, 0.5, 4.0, 0.0, 5.0, 0.5,
    ];
    let open_crv = NurbsCurve::new(3, 2, cp_open, kv_open.clone(), None).unwrap();
    assert!(!open_crv.is_periodic(1e-12));
    let target_open = [-3.0, 0.0];
    let pr_open = open_crv.project_points_batch(&target_open, None, None).unwrap();
    let vjp_open = project_curve_vjp(
        &open_crv,
        &target_open,
        &pr_open.params,
        Some(&[1.0]),
        None,
        None,
        false,
    )
    .unwrap();
    assert_eq!(vjp_open.clamped, vec![true]);
    assert!(vjp_open.grad_targets.iter().all(|&v| v.abs() <= 1e-15));

    let kink_crv = NurbsCurve::new(
        2,
        2,
        vec![0.0, 0.0, 0.5, 0.8, 1.0, 0.0, 1.5, 0.8, 2.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let t_kink = [1.0, -0.6];
    let r_exact = project_curve_vjp(
        &kink_crv,
        &t_kink,
        &[0.5],
        Some(&[1.0]),
        None,
        Some(&[1.0]),
        false,
    )
    .unwrap();
    let r_left = project_curve_vjp(
        &kink_crv,
        &t_kink,
        &[0.5 - 1e-13],
        Some(&[1.0]),
        None,
        Some(&[1.0]),
        false,
    )
    .unwrap();
    assert_eq!(r_exact.clamped, vec![true]);
    assert_eq!(r_left.clamped, vec![true]);
    for (a, b) in r_exact.grad_targets.iter().zip(r_left.grad_targets.iter()) {
        assert!((a - b).abs() <= 1e-11, "left-of-kink mismatch: {a} vs {b}");
    }

    let ku_strip = vec![0.0, 0.0, 1.0, 1.0];
    let kv_strip = vec![0.0, 0.0, 1.0, 1.0];
    let strip = NurbsSurface::new(
        1,
        1,
        2,
        2,
        3,
        vec![
            0.0, 0.0, 0.0, 0.0, 1e-3, 0.0, 1e3, 0.0, 0.0, 1e3, 1e-3, 0.0,
        ],
        ku_strip,
        kv_strip,
        None,
    )
    .unwrap();
    let t_strip = [500.0, 5e-4, 1.0];
    let s_v1 = project_surface_vjp(
        &strip,
        &t_strip,
        &[0.5],
        &[0.5],
        None,
        None,
        None,
        Some(&[1.0]),
        false,
    )
    .unwrap();
    let s_v2 = project_surface_vjp(
        &strip,
        &t_strip,
        &[0.5],
        &[0.5],
        Some(&[1.0]),
        Some(&[1.0]),
        None,
        None,
        false,
    )
    .unwrap();
    assert_eq!(s_v1.singular, vec![false]);
    assert_eq!(s_v2.singular, vec![false]);
    assert!((s_v2.grad_targets[0] - 1e-3).abs() <= 1e-12);
    assert!((s_v2.grad_targets[1] - 1e3).abs() <= 1e-9);
    assert!(s_v2.grad_targets[2].abs() <= 1e-12);

    let pts_huge = vec![
        -1e308, -1e308, -5e307, -2e307, -1e307, 1e307, 1e307, -1e307, 5e307, 2e307, 1e308, 1e308,
    ];
    let t_huge: Vec<f64> = (0..6).map(|i| i as f64 / 5.0).collect();
    let k_huge = crate::knot::approx_knots(2, 4, &t_huge).unwrap();
    let plan_huge = CurveLsqDiffPlan::new(&t_huge, &k_huge, 2, 4, None, true, 0.0).unwrap();
    let solved_huge = plan_huge.solve(&pts_huge, 2).unwrap();
    assert!(solved_huge.iter().all(|v| v.is_finite()));

    let narrow = NurbsCurve::new(
        2,
        2,
        vec![0.0, 0.0, 0.5, 1.0, 1.0, 0.0],
        vec![0.0, 0.0, 0.0, 1e-5, 1e-5, 1e-5],
        None,
    )
    .unwrap();
    let len_large_tol = narrow.arc_length(0.0, 1e-5, 1e306).unwrap();
    assert!(len_large_tol.is_finite() && len_large_tol > 1.0);

    let rat_end = NurbsCurve::new(
        2,
        2,
        vec![1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        Some(vec![3.0, 7.0, 11.0]),
    )
    .unwrap();
    let d0_start = rat_end.eval_ders(0.0, 2).unwrap();
    let d0_end = rat_end.eval_ders(1.0, 2).unwrap();
    assert_eq!(&d0_start[..2], &[1.0, 0.0]);
    assert_eq!(&d0_end[..2], &[0.0, 1.0]);

    let disc_crv = NurbsCurve::new(
        1,
        2,
        vec![-2.0, 0.0, 0.0, 0.0, 0.0, 10.0, 2.0, 10.0],
        vec![0.0, 0.0, 0.5, 0.5, 1.0, 1.0],
        None,
    )
    .unwrap();
    let r_disc = project_curve_vjp(
        &disc_crv,
        &[-1.0, 10.0],
        &[0.5],
        Some(&[1.0]),
        None,
        None,
        false,
    )
    .unwrap();
    assert_eq!(r_disc.clamped, vec![true]);
    assert!(r_disc.grad_targets.iter().all(|&v| v.abs() <= 1e-15));
}

#[test]
fn test_f1_carbon1_rescaled_ders_batch_vs_single_parity() {
    let knots = vec![-1.0, -1.0, -1.0, -1.0, 0.0, 1e-40, 1e-40, 1e-40, 1e-40];
    let ctrlpts = vec![0.0, 0.0, 0.25, 1.0, 0.5, -0.4, 0.75, 0.8, 1.0, 0.2];
    let weights = vec![1.0, 1.7, 0.8, 2.3, 1.1];
    let params = [-0.5, 0.5e-40];
    let params_rev = [0.5e-40, -0.5];

    for &rational in &[false, true] {
        let crv = NurbsCurve::new(
            3,
            2,
            ctrlpts.clone(),
            knots.clone(),
            rational.then(|| weights.clone()),
        )
        .unwrap();
        for &order in &[1usize, 2, 3] {
            let stride = (order + 1) * 2;
            let grad_out: Vec<f64> = (0..params.len() * stride)
                .map(|i| {
                    let k = (i % stride) / 2;
                    if k == 0 {
                        ((i as f64 + 1.0) * 0.71).sin()
                    } else {
                        0.0
                    }
                })
                .collect();
            let tan_u = [0.6, -0.3];
            let tan_p: Vec<f64> = (0..ctrlpts.len())
                .map(|i| ((i as f64 + 2.0) * 0.37).cos())
                .collect();
            let tan_w = rational.then(|| {
                (0..weights.len())
                    .map(|i| ((i as f64 + 1.0) * 0.29).sin())
                    .collect::<Vec<_>>()
            });

            let vjp_batch = curve_eval_ders_vjp(&crv, &params, order, &grad_out).unwrap();
            let vjp_0 = curve_eval_ders_vjp(&crv, &[params[0]], order, &grad_out[..stride]).unwrap();
            let vjp_1 = curve_eval_ders_vjp(&crv, &[params[1]], order, &grad_out[stride..]).unwrap();
            assert_eq!(vjp_batch.grad_u[0].to_bits(), vjp_0.grad_u[0].to_bits());
            assert_eq!(vjp_batch.grad_u[1].to_bits(), vjp_1.grad_u[0].to_bits());
            for j in 0..ctrlpts.len() {
                assert_eq!(
                    vjp_batch.grad_ctrlpts[j].to_bits(),
                    (vjp_0.grad_ctrlpts[j] + vjp_1.grad_ctrlpts[j]).to_bits()
                );
            }
            if let Some(gw) = vjp_batch.grad_weights.as_deref() {
                let gw0 = vjp_0.grad_weights.as_deref().unwrap();
                let gw1 = vjp_1.grad_weights.as_deref().unwrap();
                for j in 0..weights.len() {
                    assert_eq!(gw[j].to_bits(), (gw0[j] + gw1[j]).to_bits());
                }
            }

            let jvp_batch = curve_eval_ders_jvp(
                &crv,
                &params,
                order,
                Some(&tan_u),
                Some(&tan_p),
                tan_w.as_deref(),
            )
            .unwrap();
            let jvp_0 = curve_eval_ders_jvp(
                &crv,
                &[params[0]],
                order,
                Some(&[tan_u[0]]),
                Some(&tan_p),
                tan_w.as_deref(),
            )
            .unwrap();
            let jvp_1 = curve_eval_ders_jvp(
                &crv,
                &[params[1]],
                order,
                Some(&[tan_u[1]]),
                Some(&tan_p),
                tan_w.as_deref(),
            )
            .unwrap();
            for i in 0..stride {
                assert_eq!(jvp_batch[i].to_bits(), jvp_0[i].to_bits());
                assert_eq!(jvp_batch[stride + i].to_bits(), jvp_1[i].to_bits());
            }

            let jvp_rev = curve_eval_ders_jvp(
                &crv,
                &params_rev,
                order,
                Some(&[tan_u[1], tan_u[0]]),
                Some(&tan_p),
                tan_w.as_deref(),
            )
            .unwrap();
            for i in 0..stride {
                assert_eq!(jvp_rev[i].to_bits(), jvp_1[i].to_bits());
                assert_eq!(jvp_rev[stride + i].to_bits(), jvp_0[i].to_bits());
            }
        }
    }
}

#[test]
fn test_f2_c_minus_1_jump_selects_closest_branch_all_4_vjps() {
    let disc_crv = NurbsCurve::new(
        1,
        2,
        vec![-2.0, 0.0, 0.0, 0.0, 0.0, 10.0, 2.0, 10.0],
        vec![0.0, 0.0, 0.5, 0.5, 1.0, 1.0],
        None,
    )
    .unwrap();

    let t_left_int = [0.0, 0.5];
    let dist_l = project_curve_distance_vjp(&disc_crv, &t_left_int, &[0.5], &[1.0], false).unwrap();
    assert!((dist_l.grad_targets[0]).abs() <= 1e-14);
    assert!((dist_l.grad_targets[1] - 1.0).abs() <= 1e-14);
    assert!(dist_l.grad_ctrlpts[..2].iter().all(|&v| v.abs() <= 1e-14));
    assert!((dist_l.grad_ctrlpts[2]).abs() <= 1e-14);
    assert!((dist_l.grad_ctrlpts[3] - (-1.0)).abs() <= 1e-14);
    assert!(dist_l.grad_ctrlpts[4..].iter().all(|&v| v == 0.0));

    let ift_l = project_curve_vjp(
        &disc_crv,
        &t_left_int,
        &[0.5],
        Some(&[1.0]),
        None,
        Some(&[1.0]),
        false,
    )
    .unwrap();
    assert_eq!(ift_l.clamped, vec![false]);
    assert_eq!(ift_l.singular, vec![false]);
    assert!((ift_l.grad_targets[0] - 0.25).abs() <= 1e-14);
    assert!((ift_l.grad_targets[1] - 1.0).abs() <= 1e-14);
    assert!(ift_l.grad_ctrlpts[4..].iter().all(|&v| v == 0.0));

    let t_left_clamp = [1.0, 0.0];
    let ift_lc = project_curve_vjp(
        &disc_crv,
        &t_left_clamp,
        &[0.5],
        Some(&[1.0]),
        None,
        Some(&[1.0]),
        false,
    )
    .unwrap();
    assert_eq!(ift_lc.clamped, vec![true]);
    assert!((ift_lc.grad_targets[0] - 1.0).abs() <= 1e-14);
    assert!((ift_lc.grad_targets[1]).abs() <= 1e-14);
    assert!(ift_lc.grad_ctrlpts[4..].iter().all(|&v| v == 0.0));

    let t_right_int = [0.0, 9.5];
    let dist_r = project_curve_distance_vjp(&disc_crv, &t_right_int, &[0.5], &[1.0], false).unwrap();
    assert!((dist_r.grad_targets[0]).abs() <= 1e-14);
    assert!((dist_r.grad_targets[1] - (-1.0)).abs() <= 1e-14);
    assert!(dist_r.grad_ctrlpts[..4].iter().all(|&v| v == 0.0));
    assert!((dist_r.grad_ctrlpts[5] - 1.0).abs() <= 1e-14);

    let ift_r = project_curve_vjp(
        &disc_crv,
        &t_right_int,
        &[0.5],
        Some(&[1.0]),
        None,
        Some(&[1.0]),
        false,
    )
    .unwrap();
    assert_eq!(ift_r.clamped, vec![false]);
    assert!((ift_r.grad_targets[0] - 0.25).abs() <= 1e-14);
    assert!((ift_r.grad_targets[1] - (-1.0)).abs() <= 1e-14);
    assert!(ift_r.grad_ctrlpts[..4].iter().all(|&v| v == 0.0));

    let disc_p2 = NurbsCurve::new(
        2,
        2,
        vec![
            -2.0, 0.0, -1.0, 1.0, 0.0, 0.0,
            0.0, 10.0, 1.0, 11.0, 2.0, 10.0,
        ],
        vec![0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let t_p2_l = [0.2, 0.2];
    let pr_p2_l = project_curve_vjp(
        &disc_p2,
        &t_p2_l,
        &[0.5],
        Some(&[1.0]),
        None,
        None,
        false,
    )
    .unwrap();
    assert!(pr_p2_l.grad_ctrlpts[6..].iter().all(|&v| v == 0.0));
    assert_eq!(pr_p2_l.clamped, vec![false]);
    let eps = 1e-6;
    let c0 = disc_p2.eval_ders_side(0.5, 2, Side::Left).unwrap();
    let r_p2 = [c0[0] - t_p2_l[0], c0[1] - t_p2_l[1]];
    let h_p2 = c0[2] * c0[2] + c0[3] * c0[3] + r_p2[0] * c0[4] + r_p2[1] * c0[5];
    assert!((pr_p2_l.grad_targets[0] - c0[2] / h_p2).abs() <= 1e-12);
    assert!((pr_p2_l.grad_targets[1] - c0[3] / h_p2).abs() <= 1e-12);
    let cp_plus = {
        let mut cp = disc_p2.ctrlpts().to_vec();
        cp[4] += eps;
        NurbsCurve::new(2, 2, cp, disc_p2.knots().to_vec(), None).unwrap()
    };
    let u_plus = cp_plus
        .project_points_batch(&t_p2_l, Some(&[0.5 - 1e-6]), None)
        .unwrap()
        .params[0];
    assert!(u_plus < 0.5);
    let fd_p = (u_plus - 0.5) / eps;
    assert!(
        (pr_p2_l.grad_ctrlpts[4] - fd_p).abs() <= 1e-4,
        "f2 p2 grad_p[4]={} fd_p={fd_p} u_plus={u_plus}",
        pr_p2_l.grad_ctrlpts[4]
    );
    let left_only = NurbsCurve::new(
        2,
        2,
        vec![-2.0, 0.0, -1.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.5, 0.5, 0.5],
        None,
    )
    .unwrap();
    let pr_left_only = project_curve_vjp(
        &left_only,
        &t_p2_l,
        &[0.5],
        Some(&[1.0]),
        None,
        None,
        false,
    )
    .unwrap();
    for j in 0..6 {
        assert!((pr_p2_l.grad_ctrlpts[j] - pr_left_only.grad_ctrlpts[j]).abs() <= 1e-14);
    }

    let ku = vec![0.0, 0.0, 0.5, 0.5, 1.0, 1.0];
    let kv = vec![0.0, 0.0, 0.5, 0.5, 1.0, 1.0];
    let nu = 4usize;
    let nv = 4usize;
    let mut s_cp = vec![0.0_f64; nu * nv * 3];
    for i in 0..nu {
        for j in 0..nv {
            let x = match i {
                0 => -2.0,
                1 => 0.0,
                2 => 0.0,
                _ => 2.0,
            };
            let y = match j {
                0 => -2.0,
                1 => 0.0,
                2 => 0.0,
                _ => 2.0,
            };
            let z = (if i >= 2 { 10.0 } else { 0.0 }) + (if j >= 2 { 20.0 } else { 0.0 });
            let off = (i * nv + j) * 3;
            s_cp[off] = x;
            s_cp[off + 1] = y;
            s_cp[off + 2] = z;
        }
    }
    let disc_surf = NurbsSurface::new(1, 1, nu, nv, 3, s_cp, ku, kv, None).unwrap();

    let quad_targets = [
        ([0.0, 0.0, 1.0], 0usize, 0usize, 1.0),
        ([0.0, 0.0, 21.0], 0usize, 2usize, 1.0),
        ([0.0, 0.0, 9.0], 2usize, 0usize, -1.0),
        ([0.0, 0.0, 29.0], 2usize, 2usize, -1.0),
    ];
    for (target, qi, qj, expected_gz) in quad_targets {
        let env = project_surface_distance_vjp(&disc_surf, &target, &[0.5], &[0.5], &[1.0], false)
            .unwrap();
        assert!((env.grad_targets[0]).abs() <= 1e-14);
        assert!((env.grad_targets[1]).abs() <= 1e-14);
        assert!((env.grad_targets[2] - expected_gz).abs() <= 1e-14);
        let mut outside_max = 0.0_f64;
        for i in 0..nu {
            for j in 0..nv {
                let in_quad = i >= qi && i < qi + 2 && j >= qj && j < qj + 2;
                if !in_quad {
                    let off = (i * nv + j) * 3;
                    for d in 0..3 {
                        outside_max = outside_max.max(env.grad_ctrlpts[off + d].abs());
                    }
                }
            }
        }
        assert_eq!(outside_max, 0.0);

        let ift = project_surface_vjp(
            &disc_surf,
            &target,
            &[0.5],
            &[0.5],
            Some(&[1.0]),
            Some(&[2.0]),
            None,
            Some(&[1.0]),
            false,
        )
        .unwrap();
        assert_eq!(ift.clamped_u, vec![false]);
        assert_eq!(ift.clamped_v, vec![false]);
        assert_eq!(ift.singular, vec![false]);
        assert!((ift.grad_targets[0] - 0.25).abs() <= 1e-14);
        assert!((ift.grad_targets[1] - 0.5).abs() <= 1e-14);
        assert!((ift.grad_targets[2] - expected_gz).abs() <= 1e-14);
        let mut ift_outside = 0.0_f64;
        for i in 0..nu {
            for j in 0..nv {
                let in_quad = i >= qi && i < qi + 2 && j >= qj && j < qj + 2;
                if !in_quad {
                    let off = (i * nv + j) * 3;
                    for d in 0..3 {
                        ift_outside = ift_outside.max(ift.grad_ctrlpts[off + d].abs());
                    }
                }
            }
        }
        assert_eq!(ift_outside, 0.0);
    }
}

#[test]
fn test_f7_subnormal_unit_rate_and_constant_surface_ders1() {
    let h = 1e-310_f64;
    let crv = NurbsCurve::new(1, 2, vec![0.0, 0.0, h, 0.0], vec![0.0, 0.0, h, h], None).unwrap();
    let vjp_c = curve_eval_vjp(&crv, &[0.5 * h], &[1.0, 0.0]).unwrap();
    assert!((vjp_c.grad_u[0] - 1.0).abs() <= 1e-14);
    assert!((vjp_c.grad_ctrlpts[0] - 0.5).abs() <= 1e-12);
    assert_eq!(vjp_c.grad_ctrlpts[1], 0.0);
    assert!((vjp_c.grad_ctrlpts[2] - 0.5).abs() <= 1e-12);
    assert_eq!(vjp_c.grad_ctrlpts[3], 0.0);
    let jvp_c = curve_eval_jvp(&crv, &[0.5 * h], Some(&[1.0]), None, None).unwrap();
    assert!((jvp_c[0] - 1.0).abs() <= 1e-14);
    assert_eq!(jvp_c[1], 0.0);

    let rcrv = NurbsCurve::new(
        1,
        2,
        vec![0.0, 0.0, h, 0.0],
        vec![0.0, 0.0, h, h],
        Some(vec![1.0, 1.0]),
    )
    .unwrap();
    let vjp_rc = curve_eval_vjp(&rcrv, &[0.5 * h], &[1.0, 0.0]).unwrap();
    assert!((vjp_rc.grad_u[0] - 1.0).abs() <= 1e-14);
    let jvp_rc = curve_eval_jvp(&rcrv, &[0.5 * h], Some(&[1.0]), None, None).unwrap();
    assert!((jvp_rc[0] - 1.0).abs() <= 1e-14);

    let surf = NurbsSurface::new(
        1,
        1,
        2,
        2,
        3,
        vec![0.0, 0.0, 0.0, 0.0, h, 0.0, h, 0.0, 0.0, h, h, 0.0],
        vec![0.0, 0.0, h, h],
        vec![0.0, 0.0, h, h],
        None,
    )
    .unwrap();
    let sv = surface_eval_vjp(&surf, &[0.5 * h], &[0.5 * h], &[1.0, 2.0, 0.0]).unwrap();
    assert!((sv.grad_u[0] - 1.0).abs() <= 1e-14);
    assert!((sv.grad_v[0] - 2.0).abs() <= 1e-14);
    let sg = surface_eval_grid_vjp(&surf, &[0.5 * h], &[0.5 * h], &[1.0, 2.0, 0.0]).unwrap();
    assert!((sg.grad_u[0] - 1.0).abs() <= 1e-14);
    assert!((sg.grad_v[0] - 2.0).abs() <= 1e-14);
    let sj = surface_eval_jvp(
        &surf,
        &[0.5 * h],
        &[0.5 * h],
        Some(&[1.0]),
        Some(&[1.0]),
        None,
        None,
    )
    .unwrap();
    assert!((sj[0] - 1.0).abs() <= 1e-14);
    assert!((sj[1] - 1.0).abs() <= 1e-14);
    assert_eq!(sj[2], 0.0);
    let sd = surface_eval_ders1_vjp(
        &surf,
        &[0.5 * h],
        &[0.5 * h],
        &[1.0, 2.0, 0.0],
        &[0.0, 0.0, 0.0],
        &[0.0, 0.0, 0.0],
    )
    .unwrap();
    assert!((sd.grad_u[0] - 1.0).abs() <= 1e-14);
    assert!((sd.grad_v[0] - 2.0).abs() <= 1e-14);

    let hc = 1e-160_f64;
    let csurf = NurbsSurface::new(
        1,
        1,
        2,
        2,
        3,
        vec![5.0, 6.0, 7.0, 5.0, 6.0, 7.0, 5.0, 6.0, 7.0, 5.0, 6.0, 7.0],
        vec![0.0, 0.0, hc, hc],
        vec![0.0, 0.0, hc, hc],
        None,
    )
    .unwrap();
    let cd = surface_eval_ders1_vjp(
        &csurf,
        &[0.5 * hc],
        &[0.5 * hc],
        &[1.0, 1.0, 1.0],
        &[1.0, 1.0, 1.0],
        &[1.0, 1.0, 1.0],
    )
    .unwrap();
    assert_eq!(cd.grad_u, vec![0.0]);
    assert_eq!(cd.grad_v, vec![0.0]);
    assert!(cd.grad_ctrlpts.iter().all(|v| v.is_finite()));
}

#[test]
fn test_f8_flat_line_and_plane_far_target_and_focal_singularity() {
    let line = NurbsCurve::new(
        2,
        2,
        vec![0.0, 0.0, 0.5, 0.0, 1.5, 0.0],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let line_res = project_curve_vjp(
        &line,
        &[0.625, 1e11],
        &[0.5],
        Some(&[1.0]),
        None,
        None,
        false,
    )
    .unwrap();
    assert_eq!(line_res.singular, vec![false]);
    assert!((line_res.grad_targets[0] - (2.0 / 3.0)).abs() <= 1e-12);
    assert!(line_res.grad_targets[1].abs() <= 1e-12);

    let th = 0.73_f64;
    let (s, c) = th.sin_cos();
    let rot2 = |x: f64, y: f64| [c * x - s * y, s * x + c * y];
    let p0 = rot2(0.0, 0.0);
    let p1 = rot2(0.5, 0.0);
    let p2 = rot2(1.5, 0.0);
    let rline = NurbsCurve::new(
        2,
        2,
        vec![p0[0], p0[1], p1[0], p1[1], p2[0], p2[1]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let rt = rot2(0.625, 1e11);
    let rline_res = project_curve_vjp(&rline, &rt, &[0.5], Some(&[1.0]), None, None, false).unwrap();
    assert_eq!(rline_res.singular, vec![false]);
    let exp_g = rot2(2.0 / 3.0, 0.0);
    assert!((rline_res.grad_targets[0] - exp_g[0]).abs() <= 1e-11);
    assert!((rline_res.grad_targets[1] - exp_g[1]).abs() <= 1e-11);

    let plane = NurbsSurface::new(
        2,
        1,
        3,
        2,
        3,
        vec![
            0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
            0.5, 0.0, 0.0, 0.5, 1.0, 0.0,
            1.5, 0.0, 0.0, 1.5, 1.0, 0.0,
        ],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let pl_res = project_surface_vjp(
        &plane,
        &[0.625, 0.5, 1e11],
        &[0.5],
        &[0.5],
        Some(&[1.0]),
        Some(&[1.0]),
        None,
        None,
        false,
    )
    .unwrap();
    assert_eq!(pl_res.singular, vec![false]);
    assert!((pl_res.grad_targets[0] - (2.0 / 3.0)).abs() <= 1e-12);
    assert!((pl_res.grad_targets[1] - 1.0).abs() <= 1e-12);
    assert!(pl_res.grad_targets[2].abs() <= 1e-12);

    let e_u = [1.0 / 3.0_f64.sqrt(), 1.0 / 3.0_f64.sqrt(), 1.0 / 3.0_f64.sqrt()];
    let e_v = [-1.0 / 2.0_f64.sqrt(), 1.0 / 2.0_f64.sqrt(), 0.0];
    let e_n = [-1.0 / 6.0_f64.sqrt(), -1.0 / 6.0_f64.sqrt(), 2.0 / 6.0_f64.sqrt()];
    let rot3 = |x: f64, y: f64, z: f64| {
        [
            x * e_u[0] + y * e_v[0] + z * e_n[0],
            x * e_u[1] + y * e_v[1] + z * e_n[1],
            x * e_u[2] + y * e_v[2] + z * e_n[2],
        ]
    };
    let mut rpl_cp = Vec::new();
    for &(x, y) in &[(0.0, 0.0), (0.0, 1.0), (0.5, 0.0), (0.5, 1.0), (1.5, 0.0), (1.5, 1.0)] {
        rpl_cp.extend_from_slice(&rot3(x, y, 0.0));
    }
    let rplane = NurbsSurface::new(
        2,
        1,
        3,
        2,
        3,
        rpl_cp,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let rpl_t = rot3(0.625, 0.5, 1e11);
    let rpl_res = project_surface_vjp(
        &rplane,
        &rpl_t,
        &[0.5],
        &[0.5],
        Some(&[1.0]),
        Some(&[1.0]),
        None,
        None,
        false,
    )
    .unwrap();
    assert_eq!(rpl_res.singular, vec![false]);
    let exp_p = rot3(2.0 / 3.0, 1.0, 0.0);
    for (d, &exp_d) in exp_p.iter().enumerate() {
        assert!((rpl_res.grad_targets[d] - exp_d).abs() <= 1e-5);
    }

    let circle = make_nurbs_circle(
        &[0.0, 0.0, 0.0],
        &[1.0, 0.0, 0.0],
        &[0.0, 1.0, 0.0],
        1.0,
        0.0,
        std::f64::consts::FRAC_PI_2,
    )
    .unwrap();
    let cf = project_curve_vjp(
        &circle,
        &[0.0, 0.0, 0.0],
        &[0.5],
        Some(&[1.0]),
        None,
        None,
        false,
    )
    .unwrap();
    assert_eq!(cf.singular, vec![true]);

    let w_arc = 2.0_f64.sqrt() / 2.0;
    let sphere_pts = vec![
        1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
    ];
    let sphere_ws = vec![1.0, w_arc, 1.0, w_arc, w_arc * w_arc, w_arc, 1.0, w_arc, 1.0];
    let sphere = NurbsSurface::new(
        2,
        2,
        3,
        3,
        3,
        sphere_pts,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        Some(sphere_ws),
    )
    .unwrap();
    let sf = project_surface_vjp(
        &sphere,
        &[0.0, 0.0, 0.0],
        &[0.5],
        &[0.5],
        Some(&[1.0]),
        Some(&[1.0]),
        None,
        None,
        false,
    )
    .unwrap();
    assert_eq!(sf.singular, vec![true]);
}

#[test]
fn test_f9_active_basis_weight_scaling_extreme_inactive_weights() {
    let crv = NurbsCurve::new(
        1,
        2,
        vec![0.0, 0.0, 1.0, 2.0, 3.0, 0.0],
        vec![0.0, 0.0, 0.5, 1.0, 1.0],
        Some(vec![1e200, 1e-200, 1e200]),
    )
    .unwrap();
    let vjp = curve_eval_vjp(&crv, &[0.5], &[1.0, 1.0]).unwrap();
    assert_eq!(vjp.grad_u, vec![0.0]);
    assert_eq!(vjp.grad_ctrlpts, vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0]);
    assert_eq!(vjp.grad_weights.as_deref().unwrap(), &[0.0, 0.0, 0.0]);

    let proj = project_curve_distance_vjp(&crv, &[1.0, 1.0], &[0.5], &[1.0], false).unwrap();
    assert_eq!(proj.grad_targets, vec![0.0, -1.0]);
    assert_eq!(proj.grad_ctrlpts, vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    assert_eq!(proj.grad_weights.as_deref().unwrap(), &[0.0, 0.0, 0.0]);

    let surf = NurbsSurface::new(
        1,
        1,
        3,
        3,
        3,
        vec![
            0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0,
            1.0, 0.0, 0.0, 1.0, 1.0, 2.0, 1.0, 2.0, 0.0,
            2.0, 0.0, 0.0, 2.0, 1.0, 0.0, 2.0, 2.0, 0.0,
        ],
        vec![0.0, 0.0, 0.5, 1.0, 1.0],
        vec![0.0, 0.0, 0.5, 1.0, 1.0],
        Some(vec![1e200, 1e200, 1e200, 1e200, 1e-200, 1e200, 1e200, 1e200, 1e200]),
    )
    .unwrap();
    let sv = surface_eval_vjp(&surf, &[0.5], &[0.5], &[2.0, 2.0, 1.0]).unwrap();
    assert_eq!(sv.grad_u, vec![0.0]);
    assert_eq!(sv.grad_v, vec![0.0]);
    let sg = surface_eval_grid_vjp(&surf, &[0.5], &[0.5], &[2.0, 2.0, 1.0]).unwrap();
    assert_eq!(sg.grad_u, vec![0.0]);
    assert_eq!(sg.grad_v, vec![0.0]);
    let sp = project_surface_distance_vjp(&surf, &[1.0, 1.0, 1.0], &[0.5], &[0.5], &[1.0], false)
        .unwrap();
    assert_eq!(sp.grad_targets, vec![0.0, 0.0, -1.0]);
}

#[test]
fn test_lsq_vjp_full_matches_fd_all_modes_curve_and_surface() {
    use crate::knot::generate_uniform;
    use crate::param::ParamMethod;
    let m = 12usize;
    let dim = 3usize;
    let mut pts = Vec::with_capacity(m * dim);
    for i in 0..m {
        let t = i as f64 / (m - 1) as f64;
        pts.push(t + 0.07 * (3.0 * t).sin());
        pts.push((t * std::f64::consts::PI).sin());
        pts.push(0.2 * (t * std::f64::consts::PI).cos());
    }
    let eps = 1e-6;

    let cases: &[(usize, usize, ParamMethod, bool, f64, bool, bool)] = &[
        (3, 7, ParamMethod::ChordLength, true, 0.0, false, false),
        (3, 7, ParamMethod::Centripetal, true, 0.0, false, false),
        (3, 7, ParamMethod::ChordLength, false, 0.0, false, false),
        (3, 7, ParamMethod::ChordLength, true, 0.05, false, false),
        (3, 7, ParamMethod::Centripetal, false, 0.08, false, false),
        (3, 12, ParamMethod::ChordLength, true, 0.0, false, false),
        (3, 12, ParamMethod::Centripetal, false, 0.0, false, false),
        (3, 7, ParamMethod::ChordLength, true, 1e9, false, false),
        (3, 7, ParamMethod::ChordLength, false, 1e9, false, false),
        (3, 7, ParamMethod::ChordLength, true, 0.02, true, false),
        (3, 7, ParamMethod::ChordLength, true, 0.0, false, true),
    ];

    for &(deg, n_ctrl, method, pin, lam, use_weights, use_custom_knots) in cases {
        let pw = use_weights.then(|| {
            (0..m)
                .map(|i| 0.5 + 1.5 * ((i as f64 + 1.0) * 0.43).sin().abs())
                .collect::<Vec<_>>()
        });
        let fixed_knots = use_custom_knots.then(|| generate_uniform(deg, n_ctrl).unwrap());
        let (plan, crv) = CurveLsqDiffPlan::from_points(
            &pts,
            dim,
            deg,
            n_ctrl,
            method,
            pw.as_deref(),
            pin,
            lam,
            None,
            fixed_knots.as_deref(),
        )
        .unwrap();
        let gp: Vec<f64> = (0..n_ctrl * dim)
            .map(|i| ((i as f64 + 1.0) * 0.61).sin())
            .collect();
        let g_params: Vec<f64> = (0..m).map(|i| 0.3 * ((i as f64 + 2.0) * 0.47).cos()).collect();
        let g_knots: Vec<f64> = (0..plan.knots().len())
            .map(|i| 0.4 * ((i as f64 + 3.0) * 0.53).sin())
            .collect();
        let analytic = plan
            .vjp_full(
                &pts,
                &gp,
                dim,
                method,
                false,
                use_custom_knots,
                Some(&g_params),
                Some(&g_knots),
            )
            .unwrap();

        let eval_loss = |q: &[f64]| -> f64 {
            let (pl, c) = CurveLsqDiffPlan::from_points(
                q,
                dim,
                deg,
                n_ctrl,
                method,
                pw.as_deref(),
                pin,
                lam,
                None,
                fixed_knots.as_deref(),
            )
            .unwrap();
            let mut val: f64 = c
                .ctrlpts()
                .iter()
                .zip(gp.iter())
                .map(|(&a, &b)| a * b)
                .sum();
            val += pl
                .params()
                .iter()
                .zip(g_params.iter())
                .map(|(&a, &b)| a * b)
                .sum::<f64>();
            val += pl
                .knots()
                .iter()
                .zip(g_knots.iter())
                .map(|(&a, &b)| a * b)
                .sum::<f64>();
            val
        };

        let _ = crv;
        for idx in 0..pts.len() {
            let mut qp = pts.clone();
            let mut qm = pts.clone();
            qp[idx] += eps;
            qm[idx] -= eps;
            let fd = (eval_loss(&qp) - eval_loss(&qm)) / (2.0 * eps);
            let err = (analytic[idx] - fd).abs();
            let scale = fd.abs().max(analytic[idx].abs()).max(1.0);
            assert!(
                err <= 5e-5 * scale,
                "curve vjp_full mismatch case=(n_ctrl={n_ctrl}, method={method:?}, pin={pin}, lam={lam}, w={use_weights}, ck={use_custom_knots}) idx={idx}: analytic={} fd={} err={err}",
                analytic[idx],
                fd
            );
        }
    }

    let nu_pts = 6usize;
    let nv_pts = 5usize;
    let mut grid = Vec::with_capacity(nu_pts * nv_pts * dim);
    for i in 0..nu_pts {
        let u = i as f64 / (nu_pts - 1) as f64;
        for j in 0..nv_pts {
            let v = j as f64 / (nv_pts - 1) as f64;
            grid.push(u + 0.08 * (2.5 * u + v).sin());
            grid.push(v + 0.06 * (u - 2.0 * v).cos());
            grid.push(0.4 * (std::f64::consts::PI * u).sin() * (std::f64::consts::PI * v).cos());
        }
    }

    for &(method, pin, lam, nu_c, nv_c) in &[
        (ParamMethod::ChordLength, true, 0.0, 4usize, 4usize),
        (ParamMethod::Centripetal, false, 0.03, 4usize, 4usize),
        (ParamMethod::ChordLength, true, 0.0, 6usize, 5usize),
    ] {
        let (splan, _surf) = SurfaceLsqDiffPlan::from_grid(
            &grid, nu_pts, nv_pts, dim, 2, 2, nu_c, nv_c, method, pin, lam, None, None, None, None,
        )
        .unwrap();
        let gp: Vec<f64> = (0..nu_c * nv_c * dim)
            .map(|i| ((i as f64 + 1.0) * 0.57).sin())
            .collect();
        let gpu: Vec<f64> = (0..nu_pts).map(|i| 0.2 * ((i as f64 + 1.0) * 0.31).cos()).collect();
        let gpv: Vec<f64> = (0..nv_pts).map(|i| 0.2 * ((i as f64 + 2.0) * 0.41).sin()).collect();
        let gku: Vec<f64> = (0..splan.knots_u().len())
            .map(|i| 0.3 * ((i as f64 + 1.0) * 0.67).sin())
            .collect();
        let gkv: Vec<f64> = (0..splan.knots_v().len())
            .map(|i| 0.3 * ((i as f64 + 2.0) * 0.73).cos())
            .collect();
        let analytic = splan
            .vjp_full(
                &grid,
                &gp,
                dim,
                method,
                false,
                false,
                false,
                false,
                Some(&gpu),
                Some(&gpv),
                Some(&gku),
                Some(&gkv),
            )
            .unwrap();

        let eval_loss = |g: &[f64]| -> f64 {
            let (pl, s) = SurfaceLsqDiffPlan::from_grid(
                g, nu_pts, nv_pts, dim, 2, 2, nu_c, nv_c, method, pin, lam, None, None, None, None,
            )
            .unwrap();
            let mut val: f64 = s.ctrlpts().iter().zip(gp.iter()).map(|(&a, &b)| a * b).sum();
            val += pl.params_u().iter().zip(gpu.iter()).map(|(&a, &b)| a * b).sum::<f64>();
            val += pl.params_v().iter().zip(gpv.iter()).map(|(&a, &b)| a * b).sum::<f64>();
            val += pl.knots_u().iter().zip(gku.iter()).map(|(&a, &b)| a * b).sum::<f64>();
            val += pl.knots_v().iter().zip(gkv.iter()).map(|(&a, &b)| a * b).sum::<f64>();
            val
        };

        for idx in (0..grid.len()).step_by(3) {
            let mut gp_grid = grid.clone();
            let mut gm_grid = grid.clone();
            gp_grid[idx] += eps;
            gm_grid[idx] -= eps;
            let fd = (eval_loss(&gp_grid) - eval_loss(&gm_grid)) / (2.0 * eps);
            let err = (analytic[idx] - fd).abs();
            let scale = fd.abs().max(analytic[idx].abs()).max(1.0);
            assert!(
                err <= 5e-5 * scale,
                "surface vjp_full mismatch ({method:?}, pin={pin}, lam={lam}) idx={idx}: analytic={} fd={} err={err}",
                analytic[idx],
                fd
            );
        }
    }
}

#[test]
fn test_batched_eval_and_vjp_parity_shared_per_item_and_edges() {
    use crate::surface::{eval_surfaces_batch, eval_surfaces_grid_batch};

    let degree = 3;
    let n_ctrl = 7;
    let dim = 3;
    let knots = crate::knot::generate_uniform(degree, n_ctrl).unwrap();
    let batch_size = 5;
    let params: Vec<f64> = (0..13).map(|i| i as f64 / 12.0).collect();

    let mut cp_batch = Vec::with_capacity(batch_size * n_ctrl * dim);
    let mut w_batch = Vec::with_capacity(batch_size * n_ctrl);
    let mut w_shared = Vec::with_capacity(n_ctrl);
    for j in 0..n_ctrl {
        w_shared.push(0.7 + 0.3 * (j as f64 * 0.8).sin().abs());
    }
    for b in 0..batch_size {
        for j in 0..n_ctrl {
            let t = j as f64 / (n_ctrl - 1) as f64;
            cp_batch.push(t + 0.1 * (b as f64));
            cp_batch.push(((b + 1) as f64 * 0.5 + t * 2.0).sin());
            cp_batch.push(((b + 2) as f64 * 0.3 - t).cos());
            w_batch.push(0.5 + 0.4 * ((b * n_ctrl + j + 1) as f64 * 0.7).sin().abs());
        }
    }

    let g_c: Vec<f64> = (0..batch_size * params.len() * dim)
        .map(|i| ((i + 1) as f64 * 0.41).sin())
        .collect();
    for mode in 0..3 {
        let w_opt = match mode {
            0 => None,
            1 => Some(w_shared.as_slice()),
            _ => Some(w_batch.as_slice()),
        };
        let vjp = curve_eval_vjp_batch(
            &knots,
            degree,
            &cp_batch,
            batch_size,
            n_ctrl,
            dim,
            w_opt,
            &params,
            &g_c,
        )
        .unwrap();
        let mut ref_gu = vec![0.0_f64; params.len()];
        let mut ref_gp = Vec::with_capacity(cp_batch.len());
        let mut ref_gw = if mode == 1 {
            vec![0.0_f64; n_ctrl]
        } else {
            Vec::new()
        };
        for b in 0..batch_size {
            let cp_b = cp_batch[b * n_ctrl * dim..(b + 1) * n_ctrl * dim].to_vec();
            let w_b = match mode {
                0 => None,
                1 => Some(w_shared.clone()),
                _ => Some(w_batch[b * n_ctrl..(b + 1) * n_ctrl].to_vec()),
            };
            let crv = NurbsCurve::new(degree, dim, cp_b, knots.clone(), w_b).unwrap();
            let gb = &g_c[b * params.len() * dim..(b + 1) * params.len() * dim];
            let r = curve_eval_vjp(&crv, &params, gb).unwrap();
            for (dst, &src) in ref_gu.iter_mut().zip(r.grad_u.iter()) {
                *dst += src;
            }
            ref_gp.extend_from_slice(&r.grad_ctrlpts);
            if mode == 1 {
                for (dst, &src) in ref_gw.iter_mut().zip(r.grad_weights.as_ref().unwrap().iter()) {
                    *dst += src;
                }
            } else if mode == 2 {
                ref_gw.extend_from_slice(r.grad_weights.as_ref().unwrap());
            }
        }
        for (a, b) in vjp.grad_u.iter().zip(ref_gu.iter()) {
            assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0));
        }
        for (a, b) in vjp.grad_ctrlpts.iter().zip(ref_gp.iter()) {
            assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0));
        }
        if mode == 0 {
            assert!(vjp.grad_weights.is_none());
        } else {
            let gw = vjp.grad_weights.as_ref().unwrap();
            assert_eq!(gw.len(), ref_gw.len());
            for (a, b) in gw.iter().zip(ref_gw.iter()) {
                assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0));
            }
        }

        for order in [0usize, 1, 2, 4] {
            let g_d: Vec<f64> = (0..batch_size * params.len() * (order + 1) * dim)
                .map(|i| ((i + 3) as f64 * 0.29).cos())
                .collect();
            let dvjp = curve_eval_ders_vjp_batch(
                &knots,
                degree,
                &cp_batch,
                batch_size,
                n_ctrl,
                dim,
                w_opt,
                &params,
                order,
                &g_d,
            )
            .unwrap();
            let mut d_ref_gu = vec![0.0_f64; params.len()];
            let mut d_ref_gp = Vec::with_capacity(cp_batch.len());
            let mut d_ref_gw = if mode == 1 {
                vec![0.0_f64; n_ctrl]
            } else {
                Vec::new()
            };
            let stride_b = params.len() * (order + 1) * dim;
            for b in 0..batch_size {
                let cp_b = cp_batch[b * n_ctrl * dim..(b + 1) * n_ctrl * dim].to_vec();
                let w_b = match mode {
                    0 => None,
                    1 => Some(w_shared.clone()),
                    _ => Some(w_batch[b * n_ctrl..(b + 1) * n_ctrl].to_vec()),
                };
                let crv = NurbsCurve::new(degree, dim, cp_b, knots.clone(), w_b).unwrap();
                let r = curve_eval_ders_vjp(
                    &crv,
                    &params,
                    order,
                    &g_d[b * stride_b..(b + 1) * stride_b],
                )
                .unwrap();
                for (dst, &src) in d_ref_gu.iter_mut().zip(r.grad_u.iter()) {
                    *dst += src;
                }
                d_ref_gp.extend_from_slice(&r.grad_ctrlpts);
                if mode == 1 {
                    for (dst, &src) in d_ref_gw
                        .iter_mut()
                        .zip(r.grad_weights.as_ref().unwrap().iter())
                    {
                        *dst += src;
                    }
                } else if mode == 2 {
                    d_ref_gw.extend_from_slice(r.grad_weights.as_ref().unwrap());
                }
            }
            for (a, b) in dvjp.grad_u.iter().zip(d_ref_gu.iter()) {
                assert!((a - b).abs() <= 1e-11 * b.abs().max(1.0));
            }
            for (a, b) in dvjp.grad_ctrlpts.iter().zip(d_ref_gp.iter()) {
                assert!((a - b).abs() <= 1e-11 * b.abs().max(1.0));
            }
            if mode > 0 {
                let gw = dvjp.grad_weights.as_ref().unwrap();
                assert_eq!(gw.len(), d_ref_gw.len());
                for (a, b) in gw.iter().zip(d_ref_gw.iter()) {
                    assert!((a - b).abs() <= 1e-11 * b.abs().max(1.0));
                }
            }
        }
    }

    let pu = 2;
    let pv = 3;
    let nu = 5;
    let nv = 6;
    let ku = crate::knot::generate_uniform(pu, nu).unwrap();
    let kv = crate::knot::generate_uniform(pv, nv).unwrap();
    let s_batch = 4;
    let us: Vec<f64> = (0..7).map(|i| i as f64 / 6.0).collect();
    let vs: Vec<f64> = (0..7).map(|i| (i as f64 / 6.0).powf(1.1)).collect();
    let vs_grid: Vec<f64> = (0..5).map(|i| i as f64 / 4.0).collect();

    let mut scp_batch = Vec::with_capacity(s_batch * nu * nv * dim);
    let mut sw_batch = Vec::with_capacity(s_batch * nu * nv);
    let mut sw_shared = Vec::with_capacity(nu * nv);
    for idx in 0..nu * nv {
        sw_shared.push(0.6 + 0.5 * ((idx + 1) as f64 * 0.43).sin().abs());
    }
    for b in 0..s_batch {
        for i in 0..nu {
            for j in 0..nv {
                scp_batch.push(i as f64 * 0.4 + 0.1 * b as f64);
                scp_batch.push(j as f64 * 0.35 - 0.05 * b as f64);
                scp_batch.push(((b + 1) as f64 * 0.3 + i as f64 * 0.5 + j as f64 * 0.2).sin());
                sw_batch.push(0.4 + 0.8 * (((b * nu * nv + i * nv + j + 1) as f64) * 0.53).cos().abs());
            }
        }
    }
    let gs_pts: Vec<f64> = (0..s_batch * us.len() * dim)
        .map(|i| ((i + 2) as f64 * 0.37).sin())
        .collect();
    let gs_grid: Vec<f64> = (0..s_batch * us.len() * vs_grid.len() * dim)
        .map(|i| ((i + 5) as f64 * 0.31).cos())
        .collect();

    for mode in 0..3 {
        let w_opt = match mode {
            0 => None,
            1 => Some(sw_shared.as_slice()),
            _ => Some(sw_batch.as_slice()),
        };
        let pts_b = eval_surfaces_batch(
            &ku, &kv, pu, pv, &scp_batch, s_batch, nu, nv, dim, w_opt, &us, &vs,
        )
        .unwrap();
        let grid_b = eval_surfaces_grid_batch(
            &ku, &kv, pu, pv, &scp_batch, s_batch, nu, nv, dim, w_opt, &us, &vs_grid,
        )
        .unwrap();
        let vjp_pts = surface_eval_vjp_batch(
            &ku, &kv, pu, pv, &scp_batch, s_batch, nu, nv, dim, w_opt, &us, &vs, &gs_pts,
        )
        .unwrap();
        let vjp_grid = surface_eval_grid_vjp_batch(
            &ku, &kv, pu, pv, &scp_batch, s_batch, nu, nv, dim, w_opt, &us, &vs_grid, &gs_grid,
        )
        .unwrap();

        let mut ref_pts = Vec::new();
        let mut ref_grid = Vec::new();
        let mut ref_pu = vec![0.0_f64; us.len()];
        let mut ref_pv = vec![0.0_f64; vs.len()];
        let mut ref_pp = Vec::new();
        let mut ref_pw = if mode == 1 { vec![0.0; nu * nv] } else { Vec::new() };
        let mut ref_gu = vec![0.0_f64; us.len()];
        let mut ref_gv = vec![0.0_f64; vs_grid.len()];
        let mut ref_gp = Vec::new();
        let mut ref_gw = if mode == 1 { vec![0.0; nu * nv] } else { Vec::new() };

        for b in 0..s_batch {
            let cp_b = scp_batch[b * nu * nv * dim..(b + 1) * nu * nv * dim].to_vec();
            let w_b = match mode {
                0 => None,
                1 => Some(sw_shared.clone()),
                _ => Some(sw_batch[b * nu * nv..(b + 1) * nu * nv].to_vec()),
            };
            let surf = NurbsSurface::new(pu, pv, nu, nv, dim, cp_b, ku.clone(), kv.clone(), w_b)
                .unwrap();
            ref_pts.extend_from_slice(&surf.eval_batch(&us, &vs).unwrap());
            ref_grid.extend_from_slice(&surf.eval_grid(&us, &vs_grid).unwrap());
            let vp = surface_eval_vjp(
                &surf,
                &us,
                &vs,
                &gs_pts[b * us.len() * dim..(b + 1) * us.len() * dim],
            )
            .unwrap();
            for i in 0..us.len() {
                ref_pu[i] += vp.grad_u[i];
                ref_pv[i] += vp.grad_v[i];
            }
            ref_pp.extend_from_slice(&vp.grad_ctrlpts);
            if mode == 1 {
                for (dst, &src) in ref_pw.iter_mut().zip(vp.grad_weights.as_ref().unwrap().iter()) {
                    *dst += src;
                }
            } else if mode == 2 {
                ref_pw.extend_from_slice(vp.grad_weights.as_ref().unwrap());
            }

            let vg = surface_eval_grid_vjp(
                &surf,
                &us,
                &vs_grid,
                &gs_grid[b * us.len() * vs_grid.len() * dim..(b + 1) * us.len() * vs_grid.len() * dim],
            )
            .unwrap();
            for (dst, &src) in ref_gu.iter_mut().zip(vg.grad_u.iter()) {
                *dst += src;
            }
            for (dst, &src) in ref_gv.iter_mut().zip(vg.grad_v.iter()) {
                *dst += src;
            }
            ref_gp.extend_from_slice(&vg.grad_ctrlpts);
            if mode == 1 {
                for (dst, &src) in ref_gw.iter_mut().zip(vg.grad_weights.as_ref().unwrap().iter()) {
                    *dst += src;
                }
            } else if mode == 2 {
                ref_gw.extend_from_slice(vg.grad_weights.as_ref().unwrap());
            }
        }

        for (a, b) in pts_b.iter().zip(ref_pts.iter()) {
            assert!((a - b).abs() <= 1e-13 * b.abs().max(1.0));
        }
        for (a, b) in grid_b.iter().zip(ref_grid.iter()) {
            assert!((a - b).abs() <= 1e-13 * b.abs().max(1.0));
        }
        for (a, b) in vjp_pts.grad_u.iter().zip(ref_pu.iter()) {
            assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0));
        }
        for (a, b) in vjp_pts.grad_v.iter().zip(ref_pv.iter()) {
            assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0));
        }
        for (a, b) in vjp_pts.grad_ctrlpts.iter().zip(ref_pp.iter()) {
            assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0));
        }
        for (a, b) in vjp_grid.grad_u.iter().zip(ref_gu.iter()) {
            assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0));
        }
        for (a, b) in vjp_grid.grad_v.iter().zip(ref_gv.iter()) {
            assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0));
        }
        for (a, b) in vjp_grid.grad_ctrlpts.iter().zip(ref_gp.iter()) {
            assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0));
        }
        if mode > 0 {
            for (a, b) in vjp_pts.grad_weights.as_ref().unwrap().iter().zip(ref_pw.iter()) {
                assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0));
            }
            for (a, b) in vjp_grid.grad_weights.as_ref().unwrap().iter().zip(ref_gw.iter()) {
                assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0));
            }
        }
    }

    let empty_c = curve_eval_vjp_batch(&knots, degree, &[], 0, n_ctrl, dim, Some(&[]), &params, &[]).unwrap();
    assert_eq!(empty_c.grad_u, vec![0.0; params.len()]);
    assert!(empty_c.grad_ctrlpts.is_empty());
    assert_eq!(empty_c.grad_weights, Some(Vec::new()));

    let empty_c_sh =
        curve_eval_vjp_batch(&knots, degree, &[], 0, n_ctrl, dim, Some(&w_shared), &params, &[]).unwrap();
    assert_eq!(empty_c_sh.grad_weights, Some(vec![0.0; n_ctrl]));

    let empty_s =
        eval_surfaces_batch(&ku, &kv, pu, pv, &[], 0, nu, nv, dim, Some(&[]), &us, &vs).unwrap();
    assert!(empty_s.is_empty());

    let empty_sg = surface_eval_grid_vjp_batch(
        &ku, &kv, pu, pv, &[], 0, nu, nv, dim, Some(&sw_shared), &us, &vs_grid, &[],
    )
    .unwrap();
    assert_eq!(empty_sg.grad_u, vec![0.0; us.len()]);
    assert_eq!(empty_sg.grad_v, vec![0.0; vs_grid.len()]);
    assert!(empty_sg.grad_ctrlpts.is_empty());
    assert_eq!(empty_sg.grad_weights, Some(vec![0.0; nu * nv]));

    assert!(curve_eval_vjp_batch(
        &knots,
        degree,
        &cp_batch,
        batch_size,
        n_ctrl,
        dim,
        Some(&vec![-1.0; batch_size * n_ctrl]),
        &params,
        &g_c,
    )
    .is_err());
    assert!(eval_surfaces_batch(
        &ku, &kv, pu, pv, &scp_batch, s_batch, nu, nv, dim, None, &us, &vs_grid,
    )
    .is_err());
}

#[test]
fn validation_199_projection_at_parabola_focus_and_neighboring_minima() {
    // C(u)=(t,t²), t=2u-1. For x=(0,y), the objective derivative
    // in t is t(1+2t²-2y), with a quartic minimum at y=1/2.
    let curve = NurbsCurve::new(
        2,
        2,
        vec![-1.0, 1.0, 0.0, -1.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let delta = 2.0_f64.powi(-20);
    for (y, t, hess_t) in [
        (0.5 - delta, 0.0, 2.0 * delta),
        (0.5, 0.0, 0.0),
        (0.5 + delta, -delta.sqrt(), 4.0 * delta),
        (0.5 + delta, delta.sqrt(), 4.0 * delta),
    ] {
        let u = (1.0 + t) / 2.0;
        let tangent = [1.0, 2.0 * t];
        let radial = [-t, y - t * t];
        let basis = [(1.0 - u).powi(2), 2.0 * u * (1.0 - u), u * u];
        let db_dt = [u - 1.0, 1.0 - 2.0 * u, u];

        for (seed_u, seed_point, seed_d) in [
            (1.0, [0.0, 0.0], 0.0),
            (0.0, [0.25, -0.75], 0.0),
            (0.0, [0.0, 0.0], 1.0),
        ] {
            let actual = project_curve_vjp(
                &curve,
                &[0.0, y],
                &[u],
                Some(&[seed_u]),
                Some(&seed_point),
                Some(&[seed_d]),
                true,
            )
            .unwrap();
            assert_eq!(actual.clamped, [false]);
            assert_eq!(actual.singular, [hess_t == 0.0]);
            let correction = if hess_t == 0.0 {
                0.0
            } else {
                (0.5 * seed_u + dot(&seed_point, &tangent)) / hess_t
            };
            for d in 0..2 {
                let expected_target = correction * tangent[d] + 2.0 * seed_d * radial[d];
                let actual_target = actual.grad_targets[d];
                assert!(
                    (actual_target - expected_target).abs() <= 2e-10 * expected_target.abs(),
                    "y={y}, t={t}, target axis {d}: {actual_target:e} vs {expected_target:e}"
                );
                for i in 0..3 {
                    let direct = basis[i] * (seed_point[d] - 2.0 * seed_d * radial[d]);
                    let implicit = correction * (radial[d] * db_dt[i] - tangent[d] * basis[i]);
                    let expected = direct + implicit;
                    let actual = actual.grad_ctrlpts[2 * i + d];
                    assert!(
                        (actual - expected).abs() <= 2e-10 * (direct.abs() + implicit.abs()),
                        "y={y}, t={t}, control {i} axis {d}: {actual:e} vs {expected:e}"
                    );
                }
            }
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn validation_199_native_vjp_rayon_threshold() {
    use crate::parallel::{LAST_RANGE_CHUNK_COUNT, MIN_PARALLEL_WORK};

    let line = NurbsCurve::new(1, 1, vec![1.0, 3.0], vec![0.0, 0.0, 1.0, 1.0], None).unwrap();
    let knots = vec![0.0, 0.0, 1.0, 1.0];
    let patch = NurbsSurface::new(
        1,
        1,
        2,
        2,
        1,
        vec![0.0, 0.0, 0.0, 8.0],
        knots.clone(),
        knots,
        None,
    )
    .unwrap();

    // A two-worker scoped pool enables the actual parallel branch even when
    // the global pool and test runner are configured for a single thread.
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(|| {
            // The linear scalar curve costs 80 units/item, the scalar bilinear
            // patch 144. The counts straddle the 240000-unit planner threshold.
            for work in [80, 144] {
                let at_or_above = MIN_PARALLEL_WORK.div_ceil(work);
                for (count, expected_chunks) in [(at_or_above - 1, 1), (at_or_above, 2)] {
                    let us: Vec<f64> = (0..count)
                        .map(|i| if i % 2 == 0 { 0.25 } else { 0.75 })
                        .collect();
                    let seed: Vec<f64> = (0..count)
                        .map(|i| if i % 3 == 0 { -1.0 } else { 2.0 })
                        .collect();
                    LAST_RANGE_CHUNK_COUNT.set(0);
                    if work == 80 {
                        let actual = curve_eval_vjp(&line, &us, &seed).unwrap();
                        let expected_u: Vec<_> = seed.iter().map(|&g| 2.0 * g).collect();
                        assert_eq!(actual.grad_u, expected_u);
                        let expected_p = [
                            us.iter().zip(&seed).map(|(&u, &g)| (1.0 - u) * g).sum(),
                            dot(&us, &seed),
                        ];
                        assert_eq!(actual.grad_ctrlpts, expected_p);
                    } else {
                        let vs: Vec<f64> = (0..count)
                            .map(|i| if i % 5 == 0 { 0.125 } else { 0.5 })
                            .collect();
                        let actual = surface_eval_vjp(&patch, &us, &vs, &seed).unwrap();
                        let mut expected_p = [0.0; 4];
                        let mut expected_u = Vec::with_capacity(count);
                        let mut expected_v = Vec::with_capacity(count);
                        for ((&u, &v), &g) in us.iter().zip(&vs).zip(&seed) {
                            expected_u.push(8.0 * v * g);
                            expected_v.push(8.0 * u * g);
                            for (dst, b) in expected_p.iter_mut().zip([
                                (1.0 - u) * (1.0 - v),
                                (1.0 - u) * v,
                                u * (1.0 - v),
                                u * v,
                            ]) {
                                *dst += b * g;
                            }
                        }
                        assert_eq!(actual.grad_u, expected_u);
                        assert_eq!(actual.grad_v, expected_v);
                        assert_eq!(actual.grad_ctrlpts, expected_p);
                    }
                    assert_eq!(
                        LAST_RANGE_CHUNK_COUNT.get(),
                        expected_chunks,
                        "work={work}, count={count}"
                    );
                }
            }
        });
}

fn station_gradient_203(points: &[f64], seed: f64, method: crate::ParamMethod) -> Vec<f64> {
    let (plan, _) = CurveLsqDiffPlan::from_points(
        points,
        2,
        1,
        2,
        method,
        None,
        false,
        0.0,
        None,
        Some(&[0.0, 0.0, 1.0, 1.0]),
    )
    .unwrap();
    plan.vjp_full(
        points,
        &[0.0; 4],
        2,
        method,
        false,
        true,
        Some(&[0.0, seed, 0.0]),
        None,
    )
    .unwrap()
}

#[test]
fn curve_station_203_subnormal_scale() {
    let k = f64::from_bits(1);
    let g = station_gradient_203(
        &[0.0, 0.0, 2.0 * k, k, 3.0 * k, -2.0 * k],
        k,
        crate::ParamMethod::Centripetal,
    );
    // u = sqrt(L1)/(sqrt(L1)+sqrt(L2)), du = u(1-u)/2 d log(L1/L2).
    let u = 1.0 / (1.0 + 2_f64.sqrt().sqrt());
    let a = u * (1.0 - u) / 2.0;
    for (actual, factor) in g.iter().zip([-0.4, -0.2, 0.5, -0.1, -0.1, 0.3]) {
        assert!((actual - a * factor).abs() <= 8.0 * f64::EPSILON * a);
    }
}

#[test]
fn curve_station_203_transverse() {
    let k = f64::from_bits(1);
    for (method, exponent) in [
        (crate::ParamMethod::Centripetal, -62),
        (crate::ParamMethod::ChordLength, -61),
    ] {
        let g = station_gradient_203(&[0.0, 0.0, 16.0, k, 32.0, k], 2_f64.powi(1023), method);
        // Equal chords give seed * u(1-u) * power * k / 16^2.
        let expected = 2_f64.powi(exponent);
        assert_eq!([g[1], g[3], g[5]], [-expected, expected, 0.0]);
    }
}

#[test]
fn regular_curve_point_seed_range() {
    for (length, width, exponent) in [
        (2., 1., 1023),
        (2f64.powi(1022), 1., 2),
        (1., 2f64.powi(-1020), 4),
        (1., 2f64.powi(-1020), -100),
        (2f64.powi(-500), 1., -600),
    ] {
        let line = NurbsCurve::from_points(
            1,
            &[[0., 0.], [length, 0.]],
            vec![0., 0., width, width],
            None,
        )
        .unwrap();
        for sign in [1., -1.] {
            let q = sign * 2f64.powi(exponent);
            let v = project_curve_vjp(
                &line,
                &[length / 4., length / 4.],
                &[width / 4.],
                None,
                Some(&[q, 0.]),
                None,
                false,
            )
            .unwrap();
            assert_eq!(v.singular, [false]);
            assert_eq!(v.clamped, [false]);
            assert_eq!(v.grad_targets, [q, 0.]);
            assert_eq!(v.grad_ctrlpts, [0., -q / 4., 0., q / 4.]);
        }
    }
}

#[test]
fn linear_projection_weights_ignore_geometric_seeds() {
    let curve = NurbsCurve::from_points(
        1,
        &[[34., 32.], [33., 32.], [32., 288.]],
        vec![0., 0., 0.625, 1., 1.],
        Some(vec![2., 1., 1.]),
    )
    .unwrap();
    let x = [33.5, 32.25, 34.25, 32.25];
    let a = curve.project_points_batch(&x, None, None).unwrap();
    assert_eq!(a.converged, [true, true]);
    for q in [2f64.powi(50), -2f64.powi(50)] {
        let gd = [-q, q];
        let gu = [q.signum(), -q.signum()];
        let only = project_curve_distance_vjp(&curve, &x, &a.params, &gd, false).unwrap();
        assert_eq!(only.grad_weights.unwrap(), [0.; 3]);
        let full = project_curve_vjp(
            &curve, &x, &a.params, Some(&gu), None, Some(&gd), false,
        )
        .unwrap();
        let dw = full.grad_weights.unwrap();
        assert!((dw[0] - gu[0] * 5. / 72.).abs() < 2e-15);
        assert!((dw[1] + gu[0] * 5. / 36.).abs() < 2e-15);
        assert_eq!(dw[2], 0.);
    }
}
