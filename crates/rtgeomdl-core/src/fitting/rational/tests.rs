use super::lm_common::compute_point_metric_vectors;
use super::*;
use crate::conics::{make_nurbs_circle, ConicType};
use crate::curve::NurbsCurve;
use crate::linalg::{svd_dense, symmetric_eigen_dense, LinalgPar};
use crate::param::ParamMethod;
use crate::query::project_points_batch;
use std::f64::consts::FRAC_PI_2;

#[test]
fn test_phase7_jacobian_fd_and_mobius_gauge_rank() {
    let circle = make_nurbs_circle(
        &[0.5, -0.2, 1.0],
        &[1.0, 0.0, 0.0],
        &[0.0, 1.0, 0.0],
        2.0,
        0.0,
        FRAC_PI_2,
    )
    .unwrap();
    let params: Vec<f64> = (0..=10).map(|i| i as f64 / 10.0).collect();
    let (jp, je) = rational_curve_jacobians(&circle, &params, false).unwrap();

    let eps = 1e-7;
    let dim = 3usize;
    let m = params.len();
    let n_cp = circle.num_ctrlpts();
    let n_p = n_cp * dim;
    let n_e = n_cp - 1;

    for col in 0..n_p {
        let mut cp_plus = circle.ctrlpts().to_vec();
        let mut cp_minus = circle.ctrlpts().to_vec();
        cp_plus[col] += eps;
        cp_minus[col] -= eps;
        let c_p = NurbsCurve::new(
            2,
            dim,
            cp_plus,
            circle.knots().to_vec(),
            circle.weights().map(|w| w.to_vec()),
        )
        .unwrap();
        let c_m = NurbsCurve::new(
            2,
            dim,
            cp_minus,
            circle.knots().to_vec(),
            circle.weights().map(|w| w.to_vec()),
        )
        .unwrap();
        let ep = c_p.eval_batch(&params).unwrap();
        let em = c_m.eval_batch(&params).unwrap();
        for row in 0..(m * dim) {
            let fd = (ep[row] - em[row]) / (2.0 * eps);
            let an = jp[row * n_p + col];
            assert!((an - fd).abs() <= 1e-6 * (1.0 + fd.abs()));
        }
    }

    for ec in 0..n_e {
        let idx = ec + 1;
        let mut w_plus = circle.weights().unwrap().to_vec();
        let mut w_minus = circle.weights().unwrap().to_vec();
        w_plus[idx] *= eps.exp();
        w_minus[idx] *= (-eps).exp();
        let c_p = NurbsCurve::new(
            2,
            dim,
            circle.ctrlpts().to_vec(),
            circle.knots().to_vec(),
            Some(w_plus),
        )
        .unwrap();
        let c_m = NurbsCurve::new(
            2,
            dim,
            circle.ctrlpts().to_vec(),
            circle.knots().to_vec(),
            Some(w_minus),
        )
        .unwrap();
        let ep = c_p.eval_batch(&params).unwrap();
        let em = c_m.eval_batch(&params).unwrap();
        for row in 0..(m * dim) {
            let fd = (ep[row] - em[row]) / (2.0 * eps);
            let an = je[row * n_e + ec];
            assert!((an - fd).abs() <= 1e-6 * (1.0 + fd.abs()));
        }
    }

    let mobius = circle.reparameterize_mobius(2.0, 0.0, 0.0, 1.0).unwrap();
    let pts_orig = circle.eval_batch(&params).unwrap();
    let proj_m = project_points_batch(&mobius, &pts_orig, None, None).unwrap();
    for &d in &proj_m.distances {
        assert!(d < 1e-12);
    }

    let (_, je_open) = rational_curve_jacobians(&circle, &params, false).unwrap();
    let (_, je_fixed) = rational_curve_jacobians(&circle, &params, true).unwrap();
    let mut proj_open = vec![0.0_f64; m * dim * n_e];
    let mut proj_fixed = vec![0.0_f64; m * dim * (n_e - 1)];
    for (k, &u) in params.iter().enumerate() {
        let t = circle.tangent(u).unwrap();
        for c in 0..n_e {
            let dot_t: f64 = (0..dim)
                .map(|d| je_open[(k * dim + d) * n_e + c] * t[d])
                .sum();
            for d in 0..dim {
                proj_open[(k * dim + d) * n_e + c] =
                    je_open[(k * dim + d) * n_e + c] - dot_t * t[d];
            }
        }
        for c in 0..(n_e - 1) {
            let dot_t: f64 = (0..dim)
                .map(|d| je_fixed[(k * dim + d) * (n_e - 1) + c] * t[d])
                .sum();
            for d in 0..dim {
                proj_fixed[(k * dim + d) * (n_e - 1) + c] =
                    je_fixed[(k * dim + d) * (n_e - 1) + c] - dot_t * t[d];
            }
        }
    }
    let svd_open = svd_dense(&proj_open, m * dim, n_e, LinalgPar::Seq).unwrap();
    let svd_fixed = svd_dense(&proj_fixed, m * dim, n_e - 1, LinalgPar::Seq).unwrap();
    assert!(svd_open.s[1] < 1e-12 * svd_open.s[0]);
    assert!(svd_fixed.s[0] > 1e-6);
}

#[test]
fn test_phase7_exact_circle_recovery_and_conic_fit() {
    let arc =
        make_nurbs_circle(&[0.0, 0.0], &[1.0, 0.0], &[0.0, 1.0], 2.0, 0.0, FRAC_PI_2).unwrap();
    let params: Vec<f64> = (0..=24).map(|i| i as f64 / 24.0).collect();
    let pts = arc.eval_batch(&params).unwrap();

    let fit_fixed = fit_rational_fixed_weights(
        &pts,
        2,
        2,
        arc.weights().unwrap(),
        true,
        0.0,
        ParamMethod::ChordLength,
        Some(&params),
        Some(arc.knots()),
    )
    .unwrap();
    assert!(fit_fixed.max_error < 1e-12);

    let fit_vp = fit_rational_curve(&pts, 2, 2, 3, None, None, None, None).unwrap();
    assert!(fit_vp.converged);
    assert!(
        fit_vp.max_error < 1e-9,
        "varpro max_err={}",
        fit_vp.max_error
    );

    let opts_lm = RationalFitOptions {
        strategy: RationalFitStrategy::FullLm,
        reparam: ReparamMode::SchurOdr,
        ..RationalFitOptions::default()
    };
    let fit_lm = fit_rational_curve(&pts, 2, 2, 3, Some(opts_lm), None, None, None).unwrap();
    assert!(fit_lm.converged);
    assert!(
        fit_lm.max_error < 1e-8,
        "fulllm max_err={}",
        fit_lm.max_error
    );

    let conic = fit_conic_arc(&pts, 2, true).unwrap();
    assert_eq!(conic.conic_type, ConicType::Circle);
    assert!(conic.max_error < 1e-12);
}

#[test]
fn test_phase7_tdm_sdm_convex_and_concave_weights() {
    let circle =
        make_nurbs_circle(&[0.0, 0.0], &[1.0, 0.0], &[0.0, 1.0], 2.0, 0.0, FRAC_PI_2).unwrap();
    let u = [0.5];
    let pt_on = circle.eval(0.5).unwrap();
    let pt_convex = [1.5 * pt_on[0], 1.5 * pt_on[1]];
    let pt_concave = [0.5 * pt_on[0], 0.5 * pt_on[1]];

    let m_convex =
        compute_point_metric_vectors(&circle, &u, &pt_convex, ReparamMode::TdmSdm, false).unwrap();
    let m_concave =
        compute_point_metric_vectors(&circle, &u, &pt_concave, ReparamMode::TdmSdm, false).unwrap();

    let expected_convex_pf = 2.0 / (1.0 + 2.0);
    assert!(
        (m_convex[0].2 - expected_convex_pf).abs() < 1e-10,
        "convex proj_factor={} expected={}",
        m_convex[0].2,
        expected_convex_pf
    );
    assert!(
        (m_concave[0].2 - 1.0).abs() < 1e-12,
        "concave proj_factor={} expected=1.0",
        m_concave[0].2
    );
}

#[test]
fn test_phase7_eigen_ascending_order() {
    let mat = [5.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, -3.0];
    let (evals, evecs) = symmetric_eigen_dense(&mat, 3, LinalgPar::Seq).unwrap();
    assert!(evals[0] <= evals[1] && evals[1] <= evals[2]);
    assert!((evals[0] + 3.0).abs() < 1e-12);
    for col in 0..3 {
        let v = [evecs[col], evecs[3 + col], evecs[6 + col]];
        for row in 0..3 {
            let av = mat[row * 3] * v[0] + mat[row * 3 + 1] * v[1] + mat[row * 3 + 2] * v[2];
            assert!((av - evals[col] * v[row]).abs() < 1e-12);
        }
    }
}
