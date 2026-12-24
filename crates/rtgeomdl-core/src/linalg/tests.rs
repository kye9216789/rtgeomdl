use super::*;
use crate::error::NurbsError;
use crate::knot::generate_uniform;

#[test]
fn test_tridiagonal_banded_lu_piv_lu_cholesky_and_faer_dense_solvers() {
    let sub = [1.0, 2.0, -1.0];
    let diag = [4.0, 5.0, 6.0, 3.0];
    let sup = [-1.0, 1.0, 2.0];
    let x_true = [1.0, -2.0, 3.0, 0.5, -1.5, 2.5, 4.0, -0.25];
    let mut rhs = vec![0.0; 8];
    for i in 0..4 {
        for c in 0..2 {
            let mut s = diag[i] * x_true[i * 2 + c];
            if i > 0 {
                s += sub[i - 1] * x_true[(i - 1) * 2 + c];
            }
            if i + 1 < 4 {
                s += sup[i] * x_true[(i + 1) * 2 + c];
            }
            rhs[i * 2 + c] = s;
        }
    }
    let x_tri = solve_tridiagonal(&sub, &diag, &sup, &rhs, 2).unwrap();
    for (a, b) in x_tri.iter().zip(x_true.iter()) {
        assert!((a - b).abs() < 1e-13);
    }

    let mut band = BandedMatrix::new(4, 1, 1);
    for i in 0..4 {
        band.set(i, i, diag[i]).unwrap();
        if i > 0 {
            band.set(i, i - 1, sub[i - 1]).unwrap();
        }
        if i + 1 < 4 {
            band.set(i, i + 1, sup[i]).unwrap();
        }
    }
    let lu = BandedLu::factor(&band).unwrap();
    let x_lu = lu.solve_multi(&rhs, 2).unwrap();
    let plu = BandedPivLu::factor(&band).unwrap();
    let x_plu = plu.solve_multi(&rhs, 2).unwrap();
    for i in 0..8 {
        assert!((x_lu[i] - x_true[i]).abs() < 1e-13);
        assert!((x_plu[i] - x_true[i]).abs() < 1e-13);
    }

    let mut zero_pivot_band = BandedMatrix::new(3, 1, 1);
    zero_pivot_band.set(0, 0, 0.0).unwrap();
    zero_pivot_band.set(0, 1, 1.0).unwrap();
    zero_pivot_band.set(1, 0, 1.0).unwrap();
    zero_pivot_band.set(1, 1, 2.0).unwrap();
    zero_pivot_band.set(1, 2, 1.0).unwrap();
    zero_pivot_band.set(2, 1, 1.0).unwrap();
    zero_pivot_band.set(2, 2, 3.0).unwrap();
    assert!(matches!(
        BandedLu::factor(&zero_pivot_band),
        Err(NurbsError::SingularSystem { .. })
    ));
    let rhs3 = [2.0, 8.0, 11.0];
    let x_piv = BandedPivLu::factor(&zero_pivot_band)
        .unwrap()
        .solve_multi(&rhs3, 1)
        .unwrap();
    let check3 = zero_pivot_band.matvec(&x_piv, 1).unwrap();
    for (a, b) in check3.iter().zip(rhs3.iter()) {
        assert!((a - b).abs() < 1e-13);
    }

    let mut sym = SymBandedMatrix::new(4, 2);
    sym.add_lower(0, 0, 6.0).unwrap();
    sym.add_lower(1, 0, 1.0).unwrap();
    sym.add_lower(1, 1, 5.0).unwrap();
    sym.add_lower(2, 0, 0.5).unwrap();
    sym.add_lower(2, 1, 1.2).unwrap();
    sym.add_lower(2, 2, 7.0).unwrap();
    sym.add_lower(3, 1, -0.4).unwrap();
    sym.add_lower(3, 2, 0.8).unwrap();
    sym.add_lower(3, 3, 4.5).unwrap();
    let rhs_sym = sym.matvec(&x_true, 2).unwrap();
    let chol = BandedCholesky::factor(&sym).unwrap();
    let x_chol = chol.solve_multi(&rhs_sym, 2).unwrap();
    for (a, b) in x_chol.iter().zip(x_true.iter()) {
        assert!((a - b).abs() < 1e-13);
    }

    let mut dense = vec![0.0_f64; 16];
    for i in 0..4 {
        for j in 0..4 {
            dense[i * 4 + j] = sym.get(i, j);
        }
    }
    let x_dense_lu = solve_dense_lu(&dense, 4, &rhs_sym, 2, LinalgPar::Seq).unwrap();
    let x_dense_llt = solve_dense_llt(&dense, 4, &rhs_sym, 2, LinalgPar::Seq).unwrap();
    let x_dense_qr = solve_dense_qr_lstsq(&dense, 4, 4, &rhs_sym, 2, LinalgPar::Seq).unwrap();
    for i in 0..8 {
        assert!((x_dense_lu[i] - x_true[i]).abs() < 1e-13);
        assert!((x_dense_llt[i] - x_true[i]).abs() < 1e-13);
        assert!((x_dense_qr[i] - x_true[i]).abs() < 1e-13);
    }
}

#[test]
fn test_fairness_matrix_cubic_exact_and_degree_1_zero() {
    let kv_lin = generate_uniform(1, 4).unwrap();
    let e_lin = fairness_matrix_banded(&kv_lin, 1, 4).unwrap();
    for i in 0..4 {
        for j in 0..4 {
            assert_eq!(e_lin.get(i, j), 0.0);
        }
    }

    let kv_bezier = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let e_bez = fairness_matrix_banded(&kv_bezier, 3, 4).unwrap();
    assert!((e_bez.get(0, 0) - 12.0).abs() < 1e-12);
    assert!((e_bez.get(0, 1) - (-18.0)).abs() < 1e-12);
    assert!((e_bez.get(0, 2) - 0.0).abs() < 1e-12);
    assert!((e_bez.get(0, 3) - 6.0).abs() < 1e-12);
    assert!((e_bez.get(1, 1) - 36.0).abs() < 1e-12);
    assert!((e_bez.get(1, 2) - (-18.0)).abs() < 1e-12);

    let linear_pts = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
    let ep = e_bez.matvec(&linear_pts, 1).unwrap();
    for v in ep {
        assert!(v.abs() < 1e-12);
    }

    let kv_quad = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let e_quad = fairness_matrix_banded(&kv_quad, 2, 3).unwrap();
    assert!((e_quad.get(0, 0) - 4.0).abs() < 1e-12);
    assert!((e_quad.get(0, 1) - (-8.0)).abs() < 1e-12);
    assert!((e_quad.get(0, 2) - 4.0).abs() < 1e-12);
    assert!((e_quad.get(1, 1) - 16.0).abs() < 1e-12);

    let kv_p4 = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 1.0, 1.0, 1.0, 1.0, 1.0];
    let e_p4 = fairness_matrix_banded(&kv_p4, 4, 6).unwrap();
    let grev = crate::knot::greville_abscissae(4, &kv_p4).unwrap();
    let ep4 = e_p4.matvec(&grev, 1).unwrap();
    for v in ep4 {
        assert!(v.abs() < 1e-11);
    }

    let kv_high = generate_uniform(19, 22).unwrap();
    let e_high = fairness_matrix_banded(&kv_high, 19, 22).unwrap();
    let grev_high = crate::knot::greville_abscissae(19, &kv_high).unwrap();
    let ep_high = e_high.matvec(&grev_high, 1).unwrap();
    for v in ep_high {
        assert!(v.abs() < 1e-8);
    }
}

#[test]
fn test_banded_piv_lu_wide_bands_cyclic_woodbury_and_guards() {
    assert!(matches!(
        check_schoenberg_whitney(&[], &[0.0, 1.0], 1, 0),
        Err(NurbsError::EmptyControlPoints)
    ));
    assert!(matches!(
        collocation_banded(&[], &[0.0, 1.0], 1, 0),
        Err(NurbsError::EmptyControlPoints)
    ));
    assert!(matches!(
        normal_equations_banded(&[], None, &[0.0, 1.0], 1, 0),
        Err(NurbsError::EmptyControlPoints)
    ));
    assert!(matches!(
        fairness_matrix_banded(&[0.0, 1.0], 1, 0),
        Err(NurbsError::EmptyControlPoints)
    ));
    #[cfg(feature = "parallel")]
    assert!(matches!(
        solve_dense_lu(&[1.0], 1, &[1.0], 1, LinalgPar::Threads(0)),
        Err(NurbsError::InvalidParameters { .. })
    ));
    assert!(matches!(
        solve_dense_qr_lstsq(&[1.0, 2.0], 1, 2, &[1.0], 1, LinalgPar::Seq),
        Err(NurbsError::InvalidParameters { .. })
    ));
    assert!(matches!(
        solve_dense_lu(&[1.0, 2.0, 2.0, 4.0], 2, &[1.0, 2.0], 1, LinalgPar::Seq),
        Err(NurbsError::SingularSystem { .. })
    ));
    assert!(matches!(
        solve_dense_llt(&[1.0, 2.0, 2.0, 1.0], 2, &[1.0, 2.0], 1, LinalgPar::Seq),
        Err(NurbsError::SingularSystem { .. })
    ));
    assert!(matches!(
        solve_dense_qr_lstsq(
            &[1.0, 2.0, 2.0, 4.0, 3.0, 6.0],
            3,
            2,
            &[1.0, 2.0, 3.0],
            1,
            LinalgPar::Seq
        ),
        Err(NurbsError::SingularSystem { .. })
    ));

    for &(kl, ku) in &[(2usize, 2usize), (3, 2), (2, 5)] {
        let n = 18usize;
        let mut band = BandedMatrix::new(n, kl, ku);
        let mut dense = vec![0.0_f64; n * n];
        let mut state = 0x9E37_79B9_7F4A_7C15_u64 ^ ((kl as u64) << 8) ^ (ku as u64);
        let mut next_val = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 11) as f64) / ((1_u64 << 53) as f64);
            2.0 * u - 1.0
        };
        for i in 0..n {
            let j_start = i.saturating_sub(kl);
            let j_end = (i + ku + 1).min(n);
            for j in j_start..j_end {
                let mut v = next_val();
                if i == j && i % 3 == 0 {
                    v = 0.0;
                } else if i == j {
                    v += 2.0;
                }
                band.set(i, j, v).unwrap();
                dense[i * n + j] = v;
            }
        }
        let x_true: Vec<f64> = (0..(n * 2)).map(|k| ((k % 7) as f64) - 3.0).collect();
        let rhs = band.matvec(&x_true, 2).unwrap();
        let x_piv = BandedPivLu::factor(&band)
            .unwrap()
            .solve_multi(&rhs, 2)
            .unwrap();
        let x_ref = solve_dense_lu(&dense, n, &rhs, 2, LinalgPar::Seq).unwrap();
        for (a, b) in x_piv.iter().zip(x_ref.iter()) {
            assert!((a - b).abs() < 1e-11);
        }
    }

    let n_cyc = 30usize;
    let mut cyc_band = BandedMatrix::new(n_cyc, 1, 1);
    let mut cyc_dense = vec![0.0_f64; n_cyc * n_cyc];
    let mut wrapped = Vec::new();
    for i in 0..n_cyc {
        cyc_band.set(i, i, 4.0).unwrap();
        cyc_dense[i * n_cyc + i] = 4.0;
        let prev = (i + n_cyc - 1) % n_cyc;
        let next = (i + 1) % n_cyc;
        if i > 0 {
            cyc_band.set(i, prev, 1.0).unwrap();
        } else {
            wrapped.push((i, prev, 1.0));
        }
        if i + 1 < n_cyc {
            cyc_band.set(i, next, 1.0).unwrap();
        } else {
            wrapped.push((i, next, 1.0));
        }
        cyc_dense[i * n_cyc + prev] += 1.0;
        cyc_dense[i * n_cyc + next] += 1.0;
    }
    let rhs_cyc: Vec<f64> = (0..n_cyc * 2).map(|k| (k as f64 * 0.3).sin()).collect();
    let x_wb = solve_cyclic_banded(&cyc_band, &wrapped, &rhs_cyc, 2).unwrap();
    let x_ref = solve_dense_lu(&cyc_dense, n_cyc, &rhs_cyc, 2, LinalgPar::Seq).unwrap();
    for (a, b) in x_wb.iter().zip(x_ref.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    let knots_rep = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0];
    let params_over = [0.0, 0.15, 0.35, 0.5, 0.65, 0.85, 1.0];
    assert!(check_schoenberg_whitney(&params_over, &knots_rep, 3, 6).is_ok());
}

#[test]
fn test_sparse_cholesky_plan_and_surface_fairness_invariants() {
    let n = 16usize;
    let mut triplets = Vec::new();
    let mut dense = vec![0.0_f64; n * n];
    for i in 0..n {
        let diag = 5.0 + 0.1 * i as f64;
        triplets.push((i, i, diag));
        dense[i * n + i] = diag;
        if i > 0 {
            triplets.push((i, i - 1, -1.2));
            dense[i * n + (i - 1)] = -1.2;
            dense[(i - 1) * n + i] = -1.2;
        }
        if i >= 4 {
            triplets.push((i, i - 4, -0.7));
            dense[i * n + (i - 4)] = -0.7;
            dense[(i - 4) * n + i] = -0.7;
        }
    }
    let rhs: Vec<f64> = (0..(n * 3)).map(|k| ((k as f64) * 0.37).sin()).collect();
    let x_sparse = solve_sparse_spd_multi_rhs(n, &triplets, &rhs, 3, LinalgPar::Seq).unwrap();
    let x_dense = solve_dense_llt(&dense, n, &rhs, 3, LinalgPar::Seq).unwrap();
    for (a, b) in x_sparse.iter().zip(x_dense.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    let plan = SparseSymbolicPlan::analyze_lower(n, &triplets).unwrap();
    let factor = plan.factor_numeric(&triplets, LinalgPar::Seq).unwrap();
    let x_plan = factor.solve_multi(&rhs, 3, LinalgPar::Seq).unwrap();
    for (a, b) in x_plan.iter().zip(x_dense.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    let ku = crate::knot::generate_uniform(3, 6).unwrap();
    let kv = crate::knot::generate_uniform(3, 5).unwrap();
    let fair = surface_fairness_lower_triplets(&ku, 3, 6, &kv, 3, 5, 1.0, [&[]; 2])
        .unwrap()
        .entries;
    let mut plane_cp = Vec::with_capacity(6 * 5 * 3);
    let gu = crate::knot::greville_abscissae(3, &ku).unwrap();
    let gv = crate::knot::greville_abscissae(3, &kv).unwrap();
    for &u in &gu {
        for &v in &gv {
            plane_cp.extend_from_slice(&[2.0 * u - v + 1.5, -u + 3.0 * v, 0.5 * u + 0.25 * v - 4.0]);
        }
    }
    let (energy, grad) = surface_fairness_energy_and_grad(&plane_cp, 3, &fair);
    assert!(energy <= 1e-11, "plane fairness energy={energy}");
    assert!(grad.iter().all(|g| g.abs() < 1e-11));

    let mut quad_cp = Vec::with_capacity(6 * 5 * 3);
    let q_u: Vec<f64> = (0..6)
        .map(|i| {
            (ku[i + 1] * ku[i + 2] + ku[i + 1] * ku[i + 3] + ku[i + 2] * ku[i + 3]) / 3.0
        })
        .collect();
    let q_v: Vec<f64> = (0..5)
        .map(|j| {
            (kv[j + 1] * kv[j + 2] + kv[j + 1] * kv[j + 3] + kv[j + 2] * kv[j + 3]) / 3.0
        })
        .collect();
    for i in 0..6 {
        for j in 0..5 {
            quad_cp.extend_from_slice(&[gu[i], gv[j], q_u[i] + q_v[j]]);
        }
    }
    let (q_energy, _) = surface_fairness_energy_and_grad(&quad_cp, 3, &fair);
    assert!((q_energy - 4.0).abs() < 1e-11, "paraboloid fairness energy={q_energy}");

    let mismatched_triplets = vec![(0, 0, 4.0), (1, 1, 4.0), (1, 0, -0.5)];
    let small_plan = SparseSymbolicPlan::analyze_lower(2, &[(0, 0, 4.0), (1, 1, 4.0)]).unwrap();
    assert!(matches!(
        small_plan.factor_numeric(&mismatched_triplets, LinalgPar::Seq),
        Err(NurbsError::InvalidRange { .. })
    ));

    let rank_def = vec![(0, 0, 1.0), (1, 0, 1.0), (1, 1, 1.0 + 1e-16)];
    assert!(matches!(
        solve_sparse_spd_multi_rhs(2, &rank_def, &[1.0, 1.0], 1, LinalgPar::Seq),
        Err(NurbsError::SingularSystem { .. })
    ));

    let ku_tiny = vec![0.0, 0.0, 0.0, 1e-160, 1.0, 1.0, 1.0];
    let kv_unit = crate::knot::generate_uniform(2, 3).unwrap();
    let fair_tiny = surface_fairness_lower_triplets(&ku_tiny, 2, 4, &kv_unit, 2, 3, 1.0, [&[]; 2])
        .unwrap()
        .entries;
    assert!(fair_tiny.iter().all(|&(_, _, v)| v.is_finite()));
    let gu_t = crate::knot::greville_abscissae(2, &ku_tiny).unwrap();
    let gv_t = crate::knot::greville_abscissae(2, &kv_unit).unwrap();
    let mut plane_tiny = Vec::with_capacity(4 * 3 * 3);
    for &u in &gu_t {
        for &v in &gv_t {
            plane_tiny.extend_from_slice(&[u, v, 2.0 * u - 3.0 * v + 1.0]);
        }
    }
    let (e_tiny, _) = surface_fairness_energy_and_grad(&plane_tiny, 3, &fair_tiny);
    let fair_tiny_max = fair_tiny
        .iter()
        .map(|&(_, _, v)| v.abs())
        .fold(1.0_f64, f64::max);
    assert!(
        e_tiny <= 1e-11 * fair_tiny_max,
        "tiny-span plane fairness energy={e_tiny} scale={fair_tiny_max}"
    );

    assert!(matches!(
        SymBandedMatrix::try_new(4_500_001, 4_500_000),
        Err(NurbsError::InvalidRange { .. })
    ));
}

#[test]
fn validation_197_qr_diagonal_ratio_and_permutations() {
    for exponent in [-10, -30] {
        let d = 2_f64.powi(exponent);
        // det(A^T A) = d^4, hence sigma_min/sigma_max = d^2/sigma_max^2.
        let sigma_max_sq = (1.0 + 2.0 * d * d + (1.0 + 4.0 * d * d).sqrt()) / 2.0;
        let ratio = d * d / sigma_max_sq;
        assert!(ratio < 1.0e-5);
        for swap in [false, true] {
            let a = if swap {
                [1.0, d, d, 0.0, 0.0, 0.0]
            } else {
                [d, 1.0, 0.0, d, 0.0, 0.0]
            };
            // Noise along the second row is amplified by 1/d^2; noise in
            // the third row is orthogonal to both columns.
            let noise = 4.0 * d * d;
            let b = [3.0 + 2.0 * d, -1.0 + d, 3.0 * d + noise, -d, 0.125, -0.25];
            let result = solve_dense_qr_lstsq(&a, 3, 2, &b, 2, LinalgPar::Seq);
            let extreme_permutation = swap && exponent == -30;
            let x = match result {
                Err(NurbsError::SingularSystem { .. }) if extreme_permutation => continue,
                other => other.unwrap(),
            };
            let expected = [-2.0, 1.0, 3.0 + 4.0 * d, -1.0];
            for j in 0..2 {
                for c in 0..2 {
                    let index = 2 * if swap { 1 - j } else { j } + c;
                    if !extreme_permutation {
                        assert!((x[index] - expected[2 * j + c]).abs() < 2e-9, "{x:?}");
                    }
                }
            }
            for c in 0..2 {
                for i in 0..2 {
                    let residual = a[2 * i] * x[c] + a[2 * i + 1] * x[2 + c] - b[2 * i + c];
                    assert!(residual.abs() < 8.0 * f64::EPSILON, "{residual}");
                }
            }
        }
    }
}
