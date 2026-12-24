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
        (m_convex.proj_factor(0) - expected_convex_pf).abs() < 1e-10,
        "convex proj_factor={} expected={}",
        m_convex.proj_factor(0),
        expected_convex_pf
    );
    assert!(
        (m_concave.proj_factor(0) - 1.0).abs() < 1e-12,
        "concave proj_factor={} expected=1.0",
        m_concave.proj_factor(0)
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

#[test]
fn test_varpro_4term_gram_identity_and_conditioning_guard() {
    use super::varpro::varpro_4term_hessian;

    let m = 12usize;
    let n_q = 4usize;
    let n_eta = 3usize;
    let mut phi = vec![0.0_f64; m * n_q];
    let mut j0 = vec![0.0_f64; m * n_eta];
    let mut z = vec![0.0_f64; n_q * n_eta];

    for r in 0..m {
        for c in 0..n_q {
            phi[r * n_q + c] = ((r * 3 + c * 5 + 1) as f64 * 0.37).sin();
        }
        for c in 0..n_eta {
            j0[r * n_eta + c] = ((r * 7 + c * 2 + 3) as f64 * 0.29).cos();
        }
    }
    for r in 0..n_q {
        for c in 0..n_eta {
            z[r * n_eta + c] = 0.25 * ((r + 2 * c + 1) as f64 * 0.61).sin();
        }
    }

    let mut j_exp = j0.clone();
    for r in 0..m {
        for a in 0..n_eta {
            for q in 0..n_q {
                j_exp[r * n_eta + a] -= phi[r * n_q + q] * z[q * n_eta + a];
            }
        }
    }
    let mut h_exp = vec![0.0_f64; n_eta * n_eta];
    for a in 0..n_eta {
        for b in 0..=a {
            let mut s = 0.0;
            for r in 0..m {
                s += j_exp[r * n_eta + a] * j_exp[r * n_eta + b];
            }
            h_exp[a * n_eta + b] = s;
        }
    }

    let mut h0 = vec![0.0_f64; n_eta * n_eta];
    for a in 0..n_eta {
        for b in 0..=a {
            let mut s = 0.0;
            for r in 0..m {
                s += j0[r * n_eta + a] * j0[r * n_eta + b];
            }
            h0[a * n_eta + b] = s;
        }
    }
    let mut b0 = vec![0.0_f64; n_q * n_eta];
    for q in 0..n_q {
        for a in 0..n_eta {
            let mut s = 0.0;
            for r in 0..m {
                s += phi[r * n_q + q] * j0[r * n_eta + a];
            }
            b0[q * n_eta + a] = s;
        }
    }
    let mut g = vec![0.0_f64; n_q * n_q];
    for q1 in 0..n_q {
        for q2 in 0..n_q {
            let mut s = 0.0;
            for r in 0..m {
                s += phi[r * n_q + q1] * phi[r * n_q + q2];
            }
            g[q1 * n_q + q2] = s;
        }
    }
    let mut gz = vec![0.0_f64; n_q * n_eta];
    for q1 in 0..n_q {
        for a in 0..n_eta {
            let mut s = 0.0;
            for q2 in 0..n_q {
                s += g[q1 * n_q + q2] * z[q2 * n_eta + a];
            }
            gz[q1 * n_eta + a] = s;
        }
    }

    let (h_4term, ok) = varpro_4term_hessian(&h0, &b0, &gz, &z, n_q, n_eta);
    assert!(ok);
    for a in 0..n_eta {
        for b in 0..=a {
            assert!(
                (h_4term[a * n_eta + b] - h_exp[a * n_eta + b]).abs() < 1e-12,
                "4-term mismatch at ({a},{b}): {} vs {}",
                h_4term[a * n_eta + b],
                h_exp[a * n_eta + b]
            );
        }
    }

    let mut j0_cancel = vec![0.0_f64; m * n_eta];
    for r in 0..m {
        for a in 0..n_eta {
            let mut s = 0.0;
            for q in 0..n_q {
                s += phi[r * n_q + q] * z[q * n_eta + a];
            }
            j0_cancel[r * n_eta + a] = s + 1e-5 * j0[r * n_eta + a];
        }
    }
    let mut h0_c = vec![0.0_f64; n_eta * n_eta];
    let mut b0_c = vec![0.0_f64; n_q * n_eta];
    for a in 0..n_eta {
        for b in 0..=a {
            let mut s = 0.0;
            for r in 0..m {
                s += j0_cancel[r * n_eta + a] * j0_cancel[r * n_eta + b];
            }
            h0_c[a * n_eta + b] = s;
        }
    }
    for q in 0..n_q {
        for a in 0..n_eta {
            let mut s = 0.0;
            for r in 0..m {
                s += phi[r * n_q + q] * j0_cancel[r * n_eta + a];
            }
            b0_c[q * n_eta + a] = s;
        }
    }
    let (_, ok_cancel) = varpro_4term_hessian(&h0_c, &b0_c, &gz, &z, n_q, n_eta);
    assert!(!ok_cancel);
}

#[test]
fn test_tdm_sdm_gradient_matches_sdm_quadratic_model_fd() {
    use super::lm_common::apply_point_metric;
    use super::varpro::assemble_varpro_explicit;
    use super::{eval_curve_from_cache, q_to_ctrlpts, BasisRowCache};

    let arc = make_nurbs_circle(
        &[0.0, 0.0],
        &[1.0, 0.0],
        &[0.0, 1.0],
        2.0,
        0.0,
        0.75 * std::f64::consts::PI,
    )
    .unwrap();
    let dim = arc.dim();
    let deg = arc.degree();
    let num_cp = arc.num_ctrlpts();
    let knots = arc.knots();
    let base_cp = arc.ctrlpts();
    let base_w = arc.weights().unwrap();
    let mut base_q = vec![0.0_f64; num_cp * dim];
    for i in 0..num_cp {
        for d in 0..dim {
            base_q[i * dim + d] = base_cp[i * dim + d] * base_w[i];
        }
    }

    let m = 15usize;
    let params: Vec<f64> = (0..m).map(|k| (k as f64 + 0.5) / (m as f64)).collect();
    let mut pts = Vec::with_capacity(m * dim);
    for (k, &u) in params.iter().enumerate() {
        let p = arc.eval(u).unwrap();
        let d1 = arc.eval_ders(u, 1).unwrap();
        let tn = (d1[2] * d1[2] + d1[3] * d1[3]).sqrt();
        let shift_t = 0.2 * ((k as f64) * 0.7).sin();
        pts.push(1.35 * p[0] + shift_t * d1[2] / tn);
        pts.push(1.35 * p[1] + shift_t * d1[3] / tn);
    }

    let metric = compute_point_metric_vectors(&arc, &params, &pts, ReparamMode::TdmSdm, false)
        .unwrap();
    let has_strict_sdm = (0..m)
        .any(|k| metric.active(k) && metric.proj_factor(k) > 0.05 && metric.proj_factor(k) < 0.95);
    assert!(has_strict_sdm);

    let cache = BasisRowCache::build(&params, knots, deg, num_cp).unwrap();
    let (evals, w_vals) = eval_curve_from_cache(&cache, base_cp, base_w, dim);
    let eta_col_of: Vec<Option<usize>> = (0..num_cp)
        .map(|i| if i == 0 { None } else { Some(i - 1) })
        .collect();
    let n_eta = num_cp - 1;
    let z_zero = vec![0.0_f64; num_cp * dim * n_eta];

    let (_, grad) = assemble_varpro_explicit(
        &cache,
        &pts,
        &evals,
        &w_vals,
        base_cp,
        base_w,
        &metric,
        &eta_col_of,
        &z_zero,
        dim,
        n_eta,
        num_cp,
        false,
    );

    let sdm_energy = |weights: &[f64]| -> f64 {
        let cp = q_to_ctrlpts(&base_q, weights, dim);
        let (ev, _) = eval_curve_from_cache(&cache, &cp, weights, dim);
        let mut total = 0.0_f64;
        let mut rk = vec![0.0_f64; dim];
        let mut mrk = vec![0.0_f64; dim];
        for k in 0..m {
            for d in 0..dim {
                rk[d] = ev[k * dim + d] - pts[k * dim + d];
            }
            if metric.active(k) {
                apply_point_metric(&rk, metric.t_unit(k), metric.proj_factor(k), &mut mrk);
            } else {
                mrk.copy_from_slice(&rk);
            }
            for d in 0..dim {
                total += 0.5 * rk[d] * mrk[d];
            }
        }
        total
    };

    let eps = 1e-7_f64;
    for a in 0..n_eta {
        let mut w_plus = base_w.to_vec();
        let mut w_minus = base_w.to_vec();
        w_plus[a + 1] = base_w[a + 1] * eps.exp();
        w_minus[a + 1] = base_w[a + 1] * (-eps).exp();
        let fd = (sdm_energy(&w_plus) - sdm_energy(&w_minus)) / (2.0 * eps);
        assert!(
            (grad[a] - fd).abs() <= 1e-6 * fd.abs().max(1.0),
            "SDM gradient mismatch at eta[{a}]: grad={} fd={fd}",
            grad[a]
        );
    }

    let theta: Vec<f64> = (0..40)
        .map(|k| (k as f64) / 39.0 * 0.75 * std::f64::consts::PI)
        .collect();
    let mut arc_pts = Vec::with_capacity(theta.len() * 2);
    for &t in &theta {
        arc_pts.push(2.0 * t.cos());
        arc_pts.push(2.0 * t.sin());
    }
    for strat in [RationalFitStrategy::VarPro, RationalFitStrategy::FullLm] {
        let opts = RationalFitOptions {
            strategy: strat,
            reparam: ReparamMode::TdmSdm,
            ..RationalFitOptions::default()
        };
        let res = fit_rational_curve(&arc_pts, 2, 2, 5, Some(opts), None, None, None).unwrap();
        assert!(res.rms_error < 1e-6, "strat={strat:?} rms={}", res.rms_error);
    }
}

#[test]
fn validation_199_tiny_rational_jacobians() {
    let tiny = f64::from_bits(16); // 2^-1070
    for (weights, cases) in [
        ([tiny, tiny], [(0.0, 0.0), (0.3, 0.3), (1.0, 1.0)]),
        ([tiny, 1.0], [(0.0, 0.0), (tiny, 0.5), (1.0, 1.0)]),
    ] {
        let curve = NurbsCurve::new(
            1,
            1,
            vec![1.0, 3.0],
            vec![0.0, 0.0, 1.0, 1.0],
            Some(weights.to_vec()),
        )
        .unwrap();
        for (u, right) in cases {
            for fixed in [false, true] {
                let (p, eta) = super::rational_curve_jacobians(&curve, &[u], fixed).unwrap();
                let left = 1.0 - right;
                let cross = 2.0 * left * right;
                let expected_eta = if fixed { vec![] } else { vec![cross] };
                assert_eq!(p.len(), 2);
                assert_eq!(eta.len(), expected_eta.len());
                for (actual, expected) in p
                    .into_iter()
                    .zip([left, right])
                    .chain(eta.into_iter().zip(expected_eta))
                {
                    assert!(
                        (actual - expected).abs() <= 8.0 * f64::EPSILON,
                        "u={u:e}, weights={weights:?}: {actual:e} vs {expected:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn validation_199_jacobian_normal_total_tiny_mass() {
    let u = 2.0_f64.powi(-54);
    let control = 2.0_f64.powi(1020);
    for weight in [f64::MIN_POSITIVE, 1.0, f64::from_bits(1)] {
        let curve = NurbsCurve::new(
            1,
            1,
            vec![0.0, control],
            vec![0.0, 0.0, 1.0, 1.0],
            Some(vec![weight; 2]),
        )
        .unwrap();
        let (p, eta) = super::rational_curve_jacobians(&curve, &[u], false).unwrap();
        // Equal weights give the linear Bernstein row and eta_1 = u(1-u)P_1.
        assert_eq!(p, [1.0, u]);
        assert_eq!(eta, [u * control]);
    }
}

#[test]
fn validation_199_jacobian_log_product_outlives_rounded_influence() {
    let tiny = f64::from_bits(1);
    let control = 2.0_f64.powi(1020);
    let curve = NurbsCurve::new(
        1,
        1,
        vec![0.0, control],
        vec![0.0, 0.0, 1.0, 1.0],
        Some(vec![4.0 * tiny, tiny]),
    )
    .unwrap();
    let (p, eta) = super::rational_curve_jacobians(&curve, &[tiny], false).unwrap();
    // The exact right influence is about tiny/4, but times 2^1020 it is about 2^-56.
    assert_eq!(p, [1.0, 0.0]);
    assert_eq!(eta, [2.0_f64.powi(-56)]);
}
