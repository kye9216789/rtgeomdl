use crate::error::NurbsError;
use crate::knot::{generate_periodic, generate_uniform, unique_knots_and_mults};
use crate::surface::NurbsSurface;

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| a + (b - a) * (i as f64 / (n - 1) as f64))
        .collect()
}

fn max_grid_diff(a: &NurbsSurface, b: &NurbsSurface, nu_s: usize, nv_s: usize) -> f64 {
    let (u0, u1) = a.domain_u();
    let (v0, v1) = a.domain_v();
    let us = linspace(u0, u1, nu_s);
    let vs = linspace(v0, v1, nv_s);
    let ga = a.eval_grid(&us, &vs).unwrap();
    let gb = b.eval_grid(&us, &vs).unwrap();
    assert_eq!(a.dim(), b.dim());
    let expected_len = us.len() * vs.len() * a.dim();
    assert!(expected_len > 0);
    assert_eq!(ga.len(), expected_len);
    assert_eq!(gb.len(), expected_len);
    ga.iter()
        .zip(gb.iter())
        .map(|(&x, &y)| {
            assert!(
                x.is_finite() && y.is_finite(),
                "non-finite comparison: {x}, {y}"
            );
            (x - y).abs()
        })
        .fold(0.0_f64, f64::max)
}

fn make_test_surface(
    deg_u: usize,
    deg_v: usize,
    nu: usize,
    nv: usize,
    rational: bool,
) -> NurbsSurface {
    let mut ctrlpts = Vec::with_capacity(nu * nv * 3);
    let mut weights = Vec::with_capacity(nu * nv);
    for i in 0..nu {
        for j in 0..nv {
            let x = i as f64 * 1.25;
            let y = j as f64 * 0.85;
            let z = 0.7 * (0.5 * x).sin() + 0.4 * (0.6 * y).cos() + 0.05 * x * y;
            ctrlpts.extend_from_slice(&[x, y, z]);
            weights.push(1.0 + 0.35 * ((i + 2 * j) as f64).sin().abs());
        }
    }
    let knots_u = generate_uniform(deg_u, nu).unwrap();
    let knots_v = generate_uniform(deg_v, nv).unwrap();
    NurbsSurface::new(
        deg_u,
        deg_v,
        nu,
        nv,
        3,
        ctrlpts,
        knots_u,
        knots_v,
        if rational { Some(weights) } else { None },
    )
    .unwrap()
}

fn make_unclamped_surface(rational: bool) -> NurbsSurface {
    let nu = 6usize;
    let nv = 5usize;
    let deg_u = 3usize;
    let deg_v = 2usize;
    let mut ctrlpts = Vec::with_capacity(nu * nv * 3);
    let mut weights = Vec::with_capacity(nu * nv);
    for i in 0..nu {
        for j in 0..nv {
            let x = i as f64;
            let y = j as f64;
            let z = (x * 0.4).cos() * (y * 0.5).sin();
            ctrlpts.extend_from_slice(&[x, y, z]);
            weights.push(1.2 + 0.25 * (i as f64 * 0.3 + j as f64 * 0.4));
        }
    }
    let knots_u: Vec<f64> = (0..(nu + deg_u + 1)).map(|k| k as f64 - 2.0).collect();
    let knots_v: Vec<f64> = (0..(nv + deg_v + 1)).map(|k| k as f64 * 0.5).collect();
    NurbsSurface::new(
        deg_u,
        deg_v,
        nu,
        nv,
        3,
        ctrlpts,
        knots_u,
        knots_v,
        if rational { Some(weights) } else { None },
    )
    .unwrap()
}

#[test]
fn test_a5_3_insert_knot_u_and_v_invariance_and_errors() {
    for rational in [false, true] {
        let srf = make_test_surface(3, 2, 6, 5, rational);

        let ins_u = srf.insert_knot_u(0.37, 2).unwrap();
        let mut expected_knots = srf.knots_u().to_vec();
        expected_knots.extend([0.37; 2]);
        expected_knots.sort_by(f64::total_cmp);
        assert_eq!(ins_u.knots_u(), expected_knots);
        assert_eq!(ins_u.knots_v(), srf.knots_v());
        assert_eq!(ins_u.num_ctrlpts_u(), srf.num_ctrlpts_u() + 2);
        assert_eq!(ins_u.num_ctrlpts_v(), srf.num_ctrlpts_v());
        assert!(max_grid_diff(&srf, &ins_u, 11, 11) < 1e-12);

        let ins_v = srf.insert_knot_v(0.62, 2).unwrap();
        let mut expected_knots = srf.knots_v().to_vec();
        expected_knots.extend([0.62; 2]);
        expected_knots.sort_by(f64::total_cmp);
        assert_eq!(ins_v.knots_v(), expected_knots);
        assert_eq!(ins_v.knots_u(), srf.knots_u());
        assert_eq!(ins_v.num_ctrlpts_u(), srf.num_ctrlpts_u());
        assert_eq!(ins_v.num_ctrlpts_v(), srf.num_ctrlpts_v() + 2);
        assert!(max_grid_diff(&srf, &ins_v, 11, 11) < 1e-12);

        let noop_u = srf.insert_knot_u(0.0, 1).unwrap();
        assert_eq!(noop_u, srf);
        let noop_u_end = srf.insert_knot_u(1.0, 2).unwrap();
        assert_eq!(noop_u_end, srf);
        let noop_v = srf.insert_knot_v(1.0, 1).unwrap();
        assert_eq!(noop_v, srf);
        assert_eq!(srf.insert_knot_u(0.5, 0).unwrap(), srf);
        assert_eq!(srf.insert_knot_v(0.5, 0).unwrap(), srf);

        assert!(matches!(
            srf.insert_knot_u(0.5, 4),
            Err(NurbsError::InvalidMultiplicity { .. })
        ));
        assert!(matches!(
            srf.insert_knot_v(0.5, 3),
            Err(NurbsError::InvalidMultiplicity { .. })
        ));
        assert!(matches!(
            srf.insert_knot_u(-0.1, 1),
            Err(NurbsError::ParameterOutOfDomain { .. })
        ));
        assert!(matches!(
            srf.insert_knot_v(1.1, 1),
            Err(NurbsError::ParameterVOutOfDomain { .. })
        ));
    }
}

#[test]
fn test_a5_5_refine_knots_u_v_and_simultaneous() {
    for rational in [false, true] {
        let srf = make_test_surface(3, 2, 6, 5, rational);
        let ku_add = [0.15, 0.45, 0.45, 0.85];
        let kv_add = [0.2, 0.75];

        let ref_u = srf.refine_knots_u(&ku_add).unwrap();
        let ref_v = srf.refine_knots_v(&kv_add).unwrap();
        let ref_both = srf.refine_knots(&ku_add, &kv_add).unwrap();

        let mut seq = srf.clone();
        for &u in &ku_add {
            seq = seq.insert_knot_u(u, 1).unwrap();
        }
        for &v in &kv_add {
            seq = seq.insert_knot_v(v, 1).unwrap();
        }

        assert_eq!(ref_u.num_ctrlpts_u(), srf.num_ctrlpts_u() + ku_add.len());
        assert_eq!(ref_v.num_ctrlpts_v(), srf.num_ctrlpts_v() + kv_add.len());
        assert_eq!(ref_both.num_ctrlpts_u(), seq.num_ctrlpts_u());
        assert_eq!(ref_both.num_ctrlpts_v(), seq.num_ctrlpts_v());
        assert_eq!(ref_both.knots_u(), seq.knots_u());
        assert_eq!(ref_both.knots_v(), seq.knots_v());
        assert_eq!(ref_u.knots_u(), seq.knots_u());
        assert_eq!(ref_v.knots_v(), seq.knots_v());
        assert_eq!(ref_u.knots_v(), srf.knots_v());
        assert_eq!(ref_v.knots_u(), srf.knots_u());
        assert!(max_grid_diff(&srf, &ref_u, 11, 11) < 1e-12);
        assert!(max_grid_diff(&srf, &ref_v, 11, 11) < 1e-12);
        assert!(max_grid_diff(&srf, &ref_both, 11, 11) < 1e-12);
        assert!(max_grid_diff(&seq, &ref_both, 11, 11) < 1e-12);

        assert_eq!(srf.refine_knots_u(&[]).unwrap(), srf);
        assert_eq!(srf.refine_knots_v(&[]).unwrap(), srf);
        assert_eq!(srf.refine_knots(&[], &[]).unwrap(), srf);
    }
}

#[test]
fn test_split_u_and_split_v_clamped_and_unclamped() {
    for srf in [make_test_surface(3, 2, 6, 5, true), make_unclamped_surface(true)] {
        let (u0, u1) = srf.domain_u();
        let (v0, v1) = srf.domain_v();
        let u_mid = u0 + 0.43 * (u1 - u0);
        let v_mid = v0 + 0.57 * (v1 - v0);

        let (lu, ru) = srf.split_u(u_mid).unwrap();
        assert_eq!(lu.domain_u(), (u0, u_mid));
        assert_eq!(ru.domain_u(), (u_mid, u1));
        for &u in &linspace(u0, u_mid, 9) {
            for &v in &linspace(v0, v1, 7) {
                let a = srf.eval(u, v).unwrap();
                let b = lu.eval(u, v).unwrap();
                for d in 0..3 {
                    assert!((a[d] - b[d]).abs() < 1e-12);
                }
            }
        }
        for &u in &linspace(u_mid, u1, 9) {
            for &v in &linspace(v0, v1, 7) {
                let a = srf.eval(u, v).unwrap();
                let b = ru.eval(u, v).unwrap();
                for d in 0..3 {
                    assert!((a[d] - b[d]).abs() < 1e-12);
                }
            }
        }

        let (lv, rv) = srf.split_v(v_mid).unwrap();
        assert_eq!(lv.domain_v(), (v0, v_mid));
        assert_eq!(rv.domain_v(), (v_mid, v1));
        for &u in &linspace(u0, u1, 7) {
            for &v in &linspace(v0, v_mid, 9) {
                let a = srf.eval(u, v).unwrap();
                let b = lv.eval(u, v).unwrap();
                for d in 0..3 {
                    assert!((a[d] - b[d]).abs() < 1e-12);
                }
            }
        }
        for &u in &linspace(u0, u1, 7) {
            for &v in &linspace(v_mid, v1, 9) {
                let a = srf.eval(u, v).unwrap();
                let b = rv.eval(u, v).unwrap();
                for d in 0..3 {
                    assert!((a[d] - b[d]).abs() < 1e-12);
                }
            }
        }

        assert!(matches!(
            srf.split_u(u0),
            Err(NurbsError::InvalidRange { .. })
        ));
        assert!(matches!(
            srf.split_v(v1),
            Err(NurbsError::InvalidRange { .. })
        ));
    }
}

#[test]
fn test_a5_7_decompose_bezier_structure_boundaries_and_edge_cases() {
    let base = make_test_surface(3, 2, 6, 5, true);
    let with_mult = base
        .insert_knot_u(0.5, 2)
        .unwrap()
        .insert_knot_v(0.5, 2)
        .unwrap();

    for srf in [&base, &with_mult] {
        let patches = srf.decompose_bezier().unwrap();
        let n_bu = unique_knots_and_mults(srf.knots_u()).unwrap().len() - 1;
        let n_bv = unique_knots_and_mults(srf.knots_v()).unwrap().len() - 1;
        assert_eq!(patches.len(), n_bu);
        for row in &patches {
            assert_eq!(row.len(), n_bv);
            for patch in row {
                assert_eq!(patch.num_ctrlpts_u(), srf.degree_u() + 1);
                assert_eq!(patch.num_ctrlpts_v(), srf.degree_v() + 1);
                let (pu0, pu1) = patch.domain_u();
                let (pv0, pv1) = patch.domain_v();
                for &u in &linspace(pu0, pu1, 5) {
                    for &v in &linspace(pv0, pv1, 5) {
                        let a = srf.eval(u, v).unwrap();
                        let b = patch.eval(u, v).unwrap();
                        for d in 0..3 {
                            assert!((a[d] - b[d]).abs() < 1e-12);
                        }
                    }
                }
            }
        }
        for i in 0..n_bu {
            for j in 0..n_bv {
                if i + 1 < n_bu {
                    let p_left = &patches[i][j];
                    let p_right = &patches[i + 1][j];
                    let u_b = p_left.domain_u().1;
                    let (v0, v1) = p_left.domain_v();
                    for &v in &linspace(v0, v1, 5) {
                        let a = p_left.eval(u_b, v).unwrap();
                        let b = p_right.eval(u_b, v).unwrap();
                        for d in 0..3 {
                            assert!((a[d] - b[d]).abs() < 1e-12);
                        }
                    }
                }
                if j + 1 < n_bv {
                    let p_bot = &patches[i][j];
                    let p_top = &patches[i][j + 1];
                    let (u0, u1) = p_bot.domain_u();
                    let v_b = p_bot.domain_v().1;
                    for &u in &linspace(u0, u1, 5) {
                        let a = p_bot.eval(u, v_b).unwrap();
                        let b = p_top.eval(u, v_b).unwrap();
                        for d in 0..3 {
                            assert!((a[d] - b[d]).abs() < 1e-12);
                        }
                    }
                }
            }
        }
    }

    let single_patch = make_test_surface(2, 3, 3, 4, false);
    let single_dec = single_patch.decompose_bezier().unwrap();
    assert_eq!(single_dec.len(), 1);
    assert_eq!(single_dec[0].len(), 1);
    assert!(max_grid_diff(&single_patch, &single_dec[0][0], 7, 7) < 1e-12);

    let unclamped = make_unclamped_surface(false);
    assert!(matches!(
        unclamped.decompose_bezier(),
        Err(NurbsError::UnclampedKnots)
    ));
}

#[test]
fn test_a5_10_elevate_degree_u_and_v_counts_invariance_and_bezier_crosscheck() {
    for rational in [false, true] {
        let srf = make_test_surface(2, 3, 5, 6, rational);
        let k_int_u = unique_knots_and_mults(srf.knots_u()).unwrap().len() - 2;
        let k_int_v = unique_knots_and_mults(srf.knots_v()).unwrap().len() - 2;

        assert_eq!(srf.elevate_degree_u(0).unwrap(), srf);
        assert_eq!(srf.elevate_degree_v(0).unwrap(), srf);

        for t in [1usize, 2] {
            let eu = srf.elevate_degree_u(t).unwrap();
            assert_eq!(eu.degree_u(), srf.degree_u() + t);
            assert_eq!(eu.degree_v(), srf.degree_v());
            assert_eq!(eu.num_ctrlpts_u(), srf.num_ctrlpts_u() + t * (k_int_u + 1));
            assert!(max_grid_diff(&srf, &eu, 11, 11) < 1e-12);

            let ev = srf.elevate_degree_v(t).unwrap();
            assert_eq!(ev.degree_u(), srf.degree_u());
            assert_eq!(ev.degree_v(), srf.degree_v() + t);
            assert_eq!(ev.num_ctrlpts_v(), srf.num_ctrlpts_v() + t * (k_int_v + 1));
            assert!(max_grid_diff(&srf, &ev, 11, 11) < 1e-12);

            let dec_orig = srf.decompose_bezier().unwrap();
            let dec_eu = eu.decompose_bezier().unwrap();
            assert_eq!(dec_orig.len(), k_int_u + 1);
            assert_eq!(dec_eu.len(), k_int_u + 1);
            for (r0, r1) in dec_orig.iter().zip(dec_eu.iter()) {
                assert_eq!(r0.len(), k_int_v + 1);
                assert_eq!(r1.len(), k_int_v + 1);
                for (p0, p1) in r0.iter().zip(r1.iter()) {
                    assert!(max_grid_diff(p0, p1, 5, 5) < 1e-12);
                }
            }
        }
    }

    let unclamped = make_unclamped_surface(false);
    assert!(matches!(
        unclamped.elevate_degree_u(0),
        Err(NurbsError::UnclampedKnots)
    ));
    assert!(matches!(
        unclamped.elevate_degree_v(1),
        Err(NurbsError::UnclampedKnots)
    ));
}

#[test]
fn test_s5_4_remove_knot_u_and_v_roundtrip_and_single_line_blocking() {
    for rational in [false, true] {
        let srf = make_test_surface(3, 2, 6, 5, rational);

        let ins_u = srf.insert_knot_u(0.41, 2).unwrap();
        let (rem_u, count_u) = ins_u.remove_knot_u(0.41, 2, 1e-10).unwrap();
        assert_eq!(count_u, 2);
        assert_eq!(rem_u.knots_u(), srf.knots_u());
        assert_eq!(rem_u.knots_v(), srf.knots_v());
        assert_eq!(rem_u.num_ctrlpts_u(), srf.num_ctrlpts_u());
        assert!(max_grid_diff(&srf, &rem_u, 11, 11) < 1e-12);

        let ins_v = srf.insert_knot_v(0.58, 2).unwrap();
        let (rem_v, count_v) = ins_v.remove_knot_v(0.58, 2, 1e-10).unwrap();
        assert_eq!(count_v, 2);
        assert_eq!(rem_v.knots_v(), srf.knots_v());
        assert_eq!(rem_v.knots_u(), srf.knots_u());
        assert_eq!(rem_v.num_ctrlpts_v(), srf.num_ctrlpts_v());
        assert!(max_grid_diff(&srf, &rem_v, 11, 11) < 1e-12);

        let mut perturbed_cp = ins_u.ctrlpts().to_vec();
        let mid_u = ins_u.num_ctrlpts_u() / 2;
        let col_idx = ins_u.num_ctrlpts_v() - 1;
        perturbed_cp[(mid_u * ins_u.num_ctrlpts_v() + col_idx) * 3 + 2] += 0.5;
        let blocked_u = NurbsSurface::new(
            ins_u.degree_u(),
            ins_u.degree_v(),
            ins_u.num_ctrlpts_u(),
            ins_u.num_ctrlpts_v(),
            ins_u.dim(),
            perturbed_cp,
            ins_u.knots_u().to_vec(),
            ins_u.knots_v().to_vec(),
            ins_u.weights().map(|w| w.to_vec()),
        )
        .unwrap();
        let (after_u, c_u) = blocked_u.remove_knot_u(0.41, 2, 1e-6).unwrap();
        assert_eq!(c_u, 0);
        assert_eq!(after_u, blocked_u);

        let mut perturbed_cp_v = ins_v.ctrlpts().to_vec();
        let row_idx = ins_v.num_ctrlpts_u() - 1;
        let mid_v = ins_v.num_ctrlpts_v() / 2;
        perturbed_cp_v[(row_idx * ins_v.num_ctrlpts_v() + mid_v) * 3 + 2] += 0.5;
        let blocked_v = NurbsSurface::new(
            ins_v.degree_u(),
            ins_v.degree_v(),
            ins_v.num_ctrlpts_u(),
            ins_v.num_ctrlpts_v(),
            ins_v.dim(),
            perturbed_cp_v,
            ins_v.knots_u().to_vec(),
            ins_v.knots_v().to_vec(),
            ins_v.weights().map(|w| w.to_vec()),
        )
        .unwrap();
        let (after_v, c_v) = blocked_v.remove_knot_v(0.58, 2, 1e-6).unwrap();
        assert_eq!(c_v, 0);
        assert_eq!(after_v, blocked_v);
    }
}

#[test]
fn test_s5_6_degree_reduce_u_and_v_roundtrip_blocking_and_errors() {
    for rational in [false, true] {
        for p in 3..=6 {
            let base_u = make_test_surface(p - 1, 2, p + 2, 4, rational);
            let elev_u = base_u.elevate_degree_u(1).unwrap();
            assert_eq!(elev_u.degree_u(), p);
            let (red_u, err_u) = elev_u.degree_reduce_u(1e-8).unwrap();
            assert_eq!(red_u.degree_u(), p - 1);
            assert!(err_u < 1e-11);
            assert!(max_grid_diff(&base_u, &red_u, 9, 9) < 1e-11);

            let base_v = make_test_surface(2, p - 1, 4, p + 2, rational);
            let elev_v = base_v.elevate_degree_v(1).unwrap();
            assert_eq!(elev_v.degree_v(), p);
            let (red_v, err_v) = elev_v.degree_reduce_v(1e-8).unwrap();
            assert_eq!(red_v.degree_v(), p - 1);
            assert!(err_v < 1e-11);
            assert!(max_grid_diff(&base_v, &red_v, 9, 9) < 1e-11);
        }
    }

    let base = make_test_surface(2, 2, 5, 5, true);
    let elev = base.elevate_degree_u(1).unwrap();
    let mut bad_cp = elev.ctrlpts().to_vec();
    let mid_u = elev.num_ctrlpts_u() / 2;
    bad_cp[(mid_u * elev.num_ctrlpts_v()) * 3 + 2] += 1.5;
    let perturbed = NurbsSurface::new(
        elev.degree_u(),
        elev.degree_v(),
        elev.num_ctrlpts_u(),
        elev.num_ctrlpts_v(),
        elev.dim(),
        bad_cp,
        elev.knots_u().to_vec(),
        elev.knots_v().to_vec(),
        elev.weights().map(|w| w.to_vec()),
    )
    .unwrap();
    assert!(matches!(
        perturbed.degree_reduce_u(1e-6),
        Err(NurbsError::ConvergenceFailure { .. })
    ));

    let lin_u = make_test_surface(1, 2, 3, 4, false);
    assert!(matches!(
        lin_u.degree_reduce_u(1e-3),
        Err(NurbsError::InvalidDegree { degree: 1, .. })
    ));
    let lin_v = make_test_surface(2, 1, 4, 3, false);
    assert!(matches!(
        lin_v.degree_reduce_v(1e-3),
        Err(NurbsError::InvalidDegree { degree: 1, .. })
    ));
}

#[test]
fn test_s12_2_clamp_unclamp_periodic_and_negative_weight_guard() {
    for rational in [false, true] {
        let nu = 6usize;
        let nv = 5usize;
        let mut cp = Vec::with_capacity(nu * nv * 3);
        let mut ws = Vec::with_capacity(nu * nv);
        for i in 0..nu {
            for j in 0..nv {
                let x = i as f64;
                let y = j as f64;
                let z = 0.5 * (0.4 * x).sin() + 0.3 * (0.5 * y).cos();
                cp.extend_from_slice(&[x, y, z]);
                ws.push(1.0 + 0.03 * i as f64 + 0.02 * j as f64);
            }
        }
        let srf = NurbsSurface::new(
            3,
            2,
            nu,
            nv,
            3,
            cp,
            generate_uniform(3, nu).unwrap(),
            generate_uniform(2, nv).unwrap(),
            if rational { Some(ws) } else { None },
        )
        .unwrap();

        let unclamped_u = srf.unclamp_u().unwrap();
        assert!(!unclamped_u.is_clamped_u());
        assert!(unclamped_u.is_clamped_v());
        assert!(max_grid_diff(&srf, &unclamped_u, 11, 11) < 1e-12);

        let reclamped_u = unclamped_u.clamp_u().unwrap();
        assert!(reclamped_u.is_clamped_u());
        assert!(max_grid_diff(&srf, &reclamped_u, 11, 11) < 1e-12);

        let unclamped_v = srf.unclamp_v().unwrap();
        assert!(unclamped_v.is_clamped_u());
        assert!(!unclamped_v.is_clamped_v());
        assert!(max_grid_diff(&srf, &unclamped_v, 11, 11) < 1e-12);

        let reclamped_v = unclamped_v.clamp_v().unwrap();
        assert!(reclamped_v.is_clamped_v());
        assert!(max_grid_diff(&srf, &reclamped_v, 11, 11) < 1e-12);

        let unclamped_both = srf.unclamp().unwrap();
        assert!(!unclamped_both.is_clamped_u());
        assert!(!unclamped_both.is_clamped_v());
        assert!(max_grid_diff(&srf, &unclamped_both, 11, 11) < 1e-12);

        let reclamped_both = unclamped_both.clamp().unwrap();
        assert!(reclamped_both.is_clamped_u());
        assert!(reclamped_both.is_clamped_v());
        assert!(max_grid_diff(&srf, &reclamped_both, 11, 11) < 1e-12);
    }

    let deg1 = make_test_surface(1, 1, 4, 4, false);
    let unclamped_1 = deg1.unclamp().unwrap();
    assert!(!unclamped_1.is_clamped_u());
    assert!(!unclamped_1.is_clamped_v());
    assert!(unclamped_1.knots_u()[0] < unclamped_1.knots_u()[1]);
    assert!(unclamped_1.knots_v()[0] < unclamped_1.knots_v()[1]);
    assert!(max_grid_diff(&deg1, &unclamped_1, 9, 9) < 1e-12);
    let reclamped_1 = unclamped_1.clamp().unwrap();
    assert!(reclamped_1.is_clamped_u());
    assert!(reclamped_1.is_clamped_v());
    assert!(max_grid_diff(&deg1, &reclamped_1, 9, 9) < 1e-12);

    let nu = 6usize;
    let nv = 5usize;
    let p = 2usize;
    let q = 2usize;
    let mut per_cp = Vec::with_capacity(nu * nv * 3);
    let mut per_w = Vec::with_capacity(nu * nv);
    let base_u = nu - p;
    let base_v = nv - q;
    for i in 0..nu {
        let iu = i % base_u;
        let theta = 2.0 * std::f64::consts::PI * (iu as f64 / base_u as f64);
        for j in 0..nv {
            let jv = j % base_v;
            let phi = 2.0 * std::f64::consts::PI * (jv as f64 / base_v as f64);
            let r = 2.0 + 0.5 * phi.cos();
            per_cp.extend_from_slice(&[r * theta.cos(), r * theta.sin(), 0.5 * phi.sin()]);
            per_w.push(1.0 + 0.2 * theta.cos() * phi.cos());
        }
    }
    let ku_per = generate_periodic(p, nu).unwrap();
    let kv_per = generate_periodic(q, nv).unwrap();
    let torus = NurbsSurface::new(p, q, nu, nv, 3, per_cp, ku_per, kv_per, Some(per_w)).unwrap();
    assert!(torus.is_periodic_u(1e-12));
    assert!(torus.is_periodic_v(1e-12));
    let clamped_torus = torus.clamp().unwrap();
    assert!(!clamped_torus.is_periodic_u(1e-12));
    assert!(!clamped_torus.is_periodic_v(1e-12));
    assert!(max_grid_diff(&torus, &clamped_torus, 11, 11) < 1e-12);

    let mut steep_w = vec![1.0_f64; 4 * 3];
    for j in 0..3 {
        steep_w[j] = 0.05;
        steep_w[3 + j] = 10.0;
    }
    let mut steep_cp = Vec::with_capacity(4 * 3 * 3);
    for i in 0..4 {
        for j in 0..3 {
            steep_cp.extend_from_slice(&[i as f64, j as f64, 0.0]);
        }
    }
    let steep = NurbsSurface::new(
        2,
        2,
        4,
        3,
        3,
        steep_cp,
        generate_uniform(2, 4).unwrap(),
        generate_uniform(2, 3).unwrap(),
        Some(steep_w),
    )
    .unwrap();
    assert!(matches!(
        steep.unclamp_u(),
        Err(NurbsError::NonPositiveWeight { .. })
    ));
}

#[test]
fn test_s6_3_to_6_5_reverse_swap_reparam_transforms_and_isocurves() {
    let srf = make_test_surface(3, 2, 6, 5, true);
    let (u0, u1) = srf.domain_u();
    let (v0, v1) = srf.domain_v();

    let rev_u = srf.reverse_u().unwrap();
    let rev_v = srf.reverse_v().unwrap();
    for &u in &linspace(u0, u1, 7) {
        for &v in &linspace(v0, v1, 7) {
            let orig = srf.eval(u, v).unwrap();
            let pu = rev_u.eval(u0 + u1 - u, v).unwrap();
            let pv = rev_v.eval(u, v0 + v1 - v).unwrap();
            for d in 0..3 {
                assert!((orig[d] - pu[d]).abs() < 1e-12);
                assert!((orig[d] - pv[d]).abs() < 1e-12);
            }
        }
    }

    let swapped = srf.swap_uv().unwrap();
    assert_eq!(swapped.degree_u(), srf.degree_v());
    assert_eq!(swapped.degree_v(), srf.degree_u());
    for &u in &linspace(u0, u1, 7) {
        for &v in &linspace(v0, v1, 7) {
            let orig = srf.eval(u, v).unwrap();
            let sw = swapped.eval(v, u).unwrap();
            for d in 0..3 {
                assert!((orig[d] - sw[d]).abs() < 1e-12);
            }
        }
    }

    let rep = srf
        .reparameterize_linear_u(-2.0, 5.0)
        .unwrap()
        .reparameterize_linear_v(1.0, 4.0)
        .unwrap();
    assert_eq!(rep.domain_u(), (-2.0, 5.0));
    assert_eq!(rep.domain_v(), (1.0, 4.0));
    for su in 0..=6 {
        let tu = su as f64 / 6.0;
        for sv in 0..=6 {
            let tv = sv as f64 / 6.0;
            let a = srf.eval(u0 + tu * (u1 - u0), v0 + tv * (v1 - v0)).unwrap();
            let b = rep.eval(-2.0 + tu * 7.0, 1.0 + tv * 3.0).unwrap();
            for d in 0..3 {
                assert!((a[d] - b[d]).abs() < 1e-12);
            }
        }
    }

    let mat = [2.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 3.0, 0.0];
    let tr = [1.5, -2.5, 4.0];
    let aff = srf.transform_affine(&mat, &tr).unwrap();
    for &u in &linspace(u0, u1, 5) {
        for &v in &linspace(v0, v1, 5) {
            let p = srf.eval(u, v).unwrap();
            let q = aff.eval(u, v).unwrap();
            let expected = [2.0 * p[0] + 1.5, -p[2] - 2.5, 3.0 * p[1] + 4.0];
            for d in 0..3 {
                assert!((q[d] - expected[d]).abs() < 1e-12);
            }
        }
    }

    let proj_mat = [
        1.0, 0.0, 0.0, 0.5,
        0.0, 1.0, 0.0, -0.25,
        0.0, 0.0, 1.0, 1.0,
        0.05, 0.02, 0.01, 2.0,
    ];
    let proj = srf.transform_projective(&proj_mat).unwrap();
    for &u in &linspace(u0, u1, 5) {
        for &v in &linspace(v0, v1, 5) {
            let p = srf.eval(u, v).unwrap();
            let q = proj.eval(u, v).unwrap();
            let denom = 0.05 * p[0] + 0.02 * p[1] + 0.01 * p[2] + 2.0;
            let expected = [
                (p[0] + 0.5) / denom,
                (p[1] - 0.25) / denom,
                (p[2] + 1.0) / denom,
            ];
            for d in 0..3 {
                assert!((q[d] - expected[d]).abs() < 1e-12);
            }
        }
    }

    let iso_u = srf.extract_iso_u(0.37).unwrap();
    for &v in &linspace(v0, v1, 9) {
        let a = srf.eval(0.37, v).unwrap();
        let b = iso_u.eval(v).unwrap();
        for d in 0..3 {
            assert!((a[d] - b[d]).abs() < 1e-12);
        }
    }
    let iso_v = srf.extract_iso_v(0.64).unwrap();
    for &u in &linspace(u0, u1, 9) {
        let a = srf.eval(u, 0.64).unwrap();
        let b = iso_v.eval(u).unwrap();
        for d in 0..3 {
            assert!((a[d] - b[d]).abs() < 1e-12);
        }
    }
}
