use std::f64::consts::FRAC_1_SQRT_2;

use super::wrappers::curve_to_homog;
use super::*;
use crate::basis::find_span_mult;
use crate::homog::HomogCurve;
use crate::knot::{generate_periodic, generate_uniform, is_periodic_knots};

fn sample_rational_cubic() -> NurbsCurve {
    NurbsCurve::from_points(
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
    .unwrap()
}

fn sample_quarter_circle() -> NurbsCurve {
    NurbsCurve::from_points(
        2,
        &[[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        Some(vec![1.0, FRAC_1_SQRT_2, 1.0]),
    )
    .unwrap()
}

fn assert_curves_geometrically_equal(a: &NurbsCurve, b: &NurbsCurve, tol: f64) {
    let (u0, u1) = a.domain();
    let (v0, v1) = b.domain();
    assert!((u0 - v0).abs() < 1e-12 && (u1 - v1).abs() < 1e-12);
    let params: Vec<f64> = (0..=40)
        .map(|i| u0 + (u1 - u0) * (i as f64 / 40.0))
        .collect();
    let pa = a.eval_batch(&params).unwrap();
    let pb = b.eval_batch(&params).unwrap();
    for (va, vb) in pa.iter().zip(pb.iter()) {
        assert!((va - vb).abs() <= tol, "{va} vs {vb}");
    }
}

#[test]
fn test_a5_1_insert_knot_a5_2_corner_cut_and_split() {
    let crv = sample_rational_cubic();

    assert_eq!(crv.insert_knot(0.5, 0).unwrap(), crv);
    assert_eq!(crv.insert_knot(0.0, 2).unwrap(), crv);
    assert_eq!(crv.insert_knot(1.0, 3).unwrap(), crv);

    let ins1 = crv.insert_knot(0.5, 2).unwrap();
    assert_eq!(ins1.num_ctrlpts(), crv.num_ctrlpts() + 2);
    assert_curves_geometrically_equal(&crv, &ins1, 1e-12);

    let ins_existing = crv.insert_knot(0.3, 2).unwrap();
    assert_eq!(ins_existing.num_ctrlpts(), crv.num_ctrlpts() + 2);
    assert_curves_geometrically_equal(&crv, &ins_existing, 1e-12);
    assert!(matches!(
        ins_existing.insert_knot(0.3, 1),
        Err(NurbsError::InvalidMultiplicity { .. })
    ));

    for &u in &[0.0, 0.15, 0.3, 0.5, 0.72, 1.0] {
        let p_eval = ins_existing.eval(u).unwrap();
        let p_cc = ins_existing.eval_corner_cut(u).unwrap();
        for (a, b) in p_eval.iter().zip(p_cc.iter()) {
            assert!((a - b).abs() < 1e-13, "u={u}: {a} vs {b}");
        }
    }

    let unclamped = NurbsCurve::from_points(
        3,
        &[
            [0.0, 0.0],
            [1.0, 2.0],
            [2.5, -1.0],
            [4.0, 1.5],
            [5.5, 0.0],
            [7.0, 2.0],
        ],
        generate_periodic(3, 6).unwrap(),
        Some(vec![1.0, 1.2, 0.8, 1.5, 0.9, 1.1]),
    )
    .unwrap();
    let (u0, u1) = unclamped.domain();
    for &u in &[u0, 0.5 * (u0 + u1), u1] {
        let p_eval = unclamped.eval(u).unwrap();
        let p_cc = unclamped.eval_corner_cut(u).unwrap();
        for (a, b) in p_eval.iter().zip(p_cc.iter()) {
            assert!((a - b).abs() < 1e-13, "unclamped u={u}: {a} vs {b}");
        }
    }

    let (left, right) = crv.split(0.45).unwrap();
    assert_eq!(left.domain(), (0.0, 0.45));
    assert_eq!(right.domain(), (0.45, 1.0));
    for i in 0..=20 {
        let ul = 0.45 * (i as f64 / 20.0);
        let ur = 0.45 + 0.55 * (i as f64 / 20.0);
        for (a, b) in crv
            .eval(ul)
            .unwrap()
            .iter()
            .zip(left.eval(ul).unwrap().iter())
        {
            assert!((a - b).abs() < 1e-12);
        }
        for (a, b) in crv
            .eval(ur)
            .unwrap()
            .iter()
            .zip(right.eval(ur).unwrap().iter())
        {
            assert!((a - b).abs() < 1e-12);
        }
    }

    let (ul_left, ul_right) = unclamped.split(0.5 * (u0 + u1)).unwrap();
    let mid = 0.5 * (u0 + u1);
    for (a, b) in unclamped
        .eval(mid)
        .unwrap()
        .iter()
        .zip(ul_left.eval(mid).unwrap().iter())
    {
        assert!((a - b).abs() < 1e-12);
    }
    for (a, b) in unclamped
        .eval(mid)
        .unwrap()
        .iter()
        .zip(ul_right.eval(mid).unwrap().iter())
    {
        assert!((a - b).abs() < 1e-12);
    }
}

#[test]
fn test_a5_4_refine_knots_and_a5_6_decompose_bezier() {
    let crv = sample_rational_cubic();
    let x = [0.15, 0.3, 0.3, 0.55, 0.85];
    let refined = crv.refine_knots(&x).unwrap();

    let mut seq = crv.clone();
    for &u in &x {
        seq = seq.insert_knot(u, 1).unwrap();
    }
    assert_eq!(refined.knots(), seq.knots());
    for (a, b) in refined.ctrlpts().iter().zip(seq.ctrlpts().iter()) {
        assert!((a - b).abs() < 1e-12);
    }
    for (a, b) in refined
        .weights()
        .unwrap()
        .iter()
        .zip(seq.weights().unwrap().iter())
    {
        assert!((a - b).abs() < 1e-12);
    }

    let segs = crv.decompose_bezier().unwrap();
    assert_eq!(segs.len(), 3);
    for (idx, seg) in segs.iter().enumerate() {
        assert_eq!(seg.num_ctrlpts(), crv.degree() + 1);
        let (a, b) = seg.domain();
        for k in 0..=10 {
            let u = a + (b - a) * (k as f64 / 10.0);
            for (va, vb) in crv.eval(u).unwrap().iter().zip(seg.eval(u).unwrap().iter()) {
                assert!((va - vb).abs() < 1e-12);
            }
        }
        if idx + 1 < segs.len() {
            let p_end = seg.eval(b).unwrap();
            let p_next = segs[idx + 1].eval(b).unwrap();
            for (va, vb) in p_end.iter().zip(p_next.iter()) {
                assert!((va - vb).abs() < 1e-13);
            }
        }
    }

    let single = sample_quarter_circle();
    let single_segs = single.decompose_bezier().unwrap();
    assert_eq!(single_segs.len(), 1);
    assert_eq!(single_segs[0], single);
}

#[test]
fn test_a5_8_remove_knot_roundtrip_compaction_and_weight_guard() {
    let crv = sample_rational_cubic();

    for &(u, r) in &[(0.5, 1usize), (0.5, 2usize), (0.5, 3usize), (0.3, 2usize)] {
        let inserted = crv.insert_knot(u, r).unwrap();
        let (recovered, removed) = inserted.remove_knot(u, r, 1e-10).unwrap();
        assert_eq!(removed, r, "u={u}, r={r}");
        assert_eq!(recovered.knots(), crv.knots());
        for (a, b) in recovered.ctrlpts().iter().zip(crv.ctrlpts().iter()) {
            assert!((a - b).abs() < 1e-10, "{a} vs {b}");
        }
        for (a, b) in recovered
            .weights()
            .unwrap()
            .iter()
            .zip(crv.weights().unwrap().iter())
        {
            assert!((a - b).abs() < 1e-10, "{a} vs {b}");
        }
    }

    let (unchanged, removed_none) = crv.remove_knot(0.3, 1, 1e-10).unwrap();
    assert_eq!(removed_none, 0);
    assert_eq!(unchanged, crv);

    let (_, removed_bound_end) = crv.remove_knot(0.0, 1, 1e-10).unwrap();
    assert_eq!(removed_bound_end, 0);
    let (_, removed_absent) = crv.remove_knot(0.41, 1, 1e-10).unwrap();
    assert_eq!(removed_absent, 0);

    let neg_weight_curve = NurbsCurve::from_points(
        2,
        &[[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0]],
        vec![0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0],
        Some(vec![10.0, 0.05, 0.05, 10.0]),
    )
    .unwrap();
    let (kept, removed_neg) = neg_weight_curve.remove_knot(0.5, 1, 1e6).unwrap();
    assert_eq!(removed_neg, 0);
    assert_eq!(kept, neg_weight_curve);

    let hc = curve_to_homog(&crv.insert_knot(0.5, 1).unwrap()).unwrap();
    let metric = ChunkMetric::from_curve(&crv);
    let (r, s) = find_span_mult(hc.num_ctrlpts() - 1, hc.degree, 0.5, &hc.knots).unwrap();
    let bnd = removal_bound(&hc.pw, hc.ncomp(), &hc.knots, hc.degree, r, s, metric).unwrap();
    assert!(bnd < 1e-12);
}

#[test]
fn test_a5_9_elevate_degree_a5_11_degree_reduce_and_make_compatible() {
    let crv = sample_rational_cubic();
    let e1 = crv.elevate_degree(1).unwrap();
    let e1_twice = e1.elevate_degree(1).unwrap();
    let e2 = crv.elevate_degree(2).unwrap();

    assert_eq!(e1.degree(), 4);
    assert_eq!(e2.degree(), 5);
    assert_eq!(e1.num_ctrlpts(), crv.num_ctrlpts() + 3);
    assert_eq!(e2.num_ctrlpts(), crv.num_ctrlpts() + 6);
    assert_curves_geometrically_equal(&crv, &e1, 1e-12);
    assert_curves_geometrically_equal(&crv, &e2, 1e-12);

    assert_eq!(e1_twice.knots(), e2.knots());
    for (a, b) in e1_twice.ctrlpts().iter().zip(e2.ctrlpts().iter()) {
        assert!((a - b).abs() < 1e-11, "{a} vs {b}");
    }

    for p in 3..=8 {
        let n_pts = p + 3;
        let ctrlpts: Vec<f64> = (0..n_pts)
            .flat_map(|i| {
                let t = i as f64;
                [t, (t * 0.7).sin() * 2.0, (t * 0.4).cos()]
            })
            .collect();
        let weights: Vec<f64> = (0..n_pts)
            .map(|i| 0.8 + 0.3 * ((i as f64) * 1.1).sin().abs())
            .collect();
        let knots = generate_uniform(p, n_pts).unwrap();
        let base = NurbsCurve::new(p, 3, ctrlpts, knots, Some(weights)).unwrap();
        let elevated = base.elevate_degree(1).unwrap();
        let (reduced, err) = elevated.degree_reduce(1e-8).unwrap();
        assert_eq!(reduced.degree(), p);
        assert!(err < 1e-10, "p={p}: reported err={err}");
        assert_curves_geometrically_equal(&base, &reduced, 1e-10);
    }

    for p in [3usize, 5, 7] {
        let r = (p - 1) / 2;
        let mut bpts = vec![0.0_f64; (p + 1) * 2];
        for i in 0..=p {
            bpts[2 * i] = i as f64 / p as f64;
            bpts[2 * i + 1] = if i == r + 1 { 1.0 } else { 0.0 };
        }
        let mut knots = vec![0.0; p + 1];
        knots.extend(std::iter::repeat_n(1.0, p + 1));
        let orig = NurbsCurve::new(p, 2, bpts.clone(), knots, None).unwrap();
        let metric = ChunkMetric::from_curve(&orig);
        let (rbpts, bound) = degree_reduce_bezier_kernel(&bpts, 2, p, metric).unwrap();
        let mut rknots = vec![0.0; p];
        rknots.extend(std::iter::repeat_n(1.0, p));
        let red = NurbsCurve::new(p - 1, 2, rbpts, rknots, None).unwrap();

        let mut actual_dev = 0.0_f64;
        for k in 0..=400 {
            let u = k as f64 / 400.0;
            let po = orig.eval(u).unwrap();
            let pr = red.eval(u).unwrap();
            let d = ((po[0] - pr[0]).powi(2) + (po[1] - pr[1]).powi(2)).sqrt();
            if d > actual_dev {
                actual_dev = d;
            }
        }
        assert!(
            actual_dev <= bound + 1e-12 && bound <= 1.001 * actual_dev,
            "p={p}: actual={actual_dev}, bound={bound}"
        );
    }

    let c1 = sample_quarter_circle()
        .reparameterize_linear(2.0, 5.0)
        .unwrap();
    let c2 = NurbsCurve::from_points(
        3,
        &[[0.0, 0.0], [1.0, 1.0], [2.0, -1.0], [3.0, 0.5], [4.0, 0.0]],
        vec![0.0, 0.0, 0.0, 0.0, 0.4, 1.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let compat = make_compatible(&[c1.clone(), c2.clone()], 1e-12).unwrap();
    assert_eq!(compat[0].degree(), 3);
    assert_eq!(compat[1].degree(), 3);
    assert_eq!(compat[0].knots(), compat[1].knots());
    assert!(compat[0].is_rational() && compat[1].is_rational());
    assert_curves_geometrically_equal(
        &c1.reparameterize_linear(0.0, 1.0).unwrap(),
        &compat[0],
        1e-12,
    );
    assert_curves_geometrically_equal(&c2, &compat[1], 1e-12);
}

#[test]
fn test_a12_1_unclamp_clamp_periodic_reverse_transform_and_mobius() {
    let p = 3usize;
    let base_pts = [
        [1.0, 0.0],
        [0.5, 1.2],
        [-0.8, 0.9],
        [-1.1, -0.6],
        [0.4, -1.0],
    ];
    let mut wrapped = Vec::new();
    wrapped.extend_from_slice(&base_pts);
    wrapped.extend_from_slice(&base_pts[..p]);
    let knots = generate_periodic(p, wrapped.len()).unwrap();
    let periodic = NurbsCurve::from_points(p, &wrapped, knots, None).unwrap();
    assert!(periodic.is_periodic(1e-12));

    let clamped = periodic.clamp().unwrap();
    assert!(clamped.is_clamped());
    assert_curves_geometrically_equal(&periodic, &clamped, 1e-12);

    let unclamped = clamped.unclamp().unwrap();
    assert!(unclamped.is_periodic(1e-11));
    for (a, b) in periodic.ctrlpts().iter().zip(unclamped.ctrlpts().iter()) {
        assert!((a - b).abs() < 1e-11, "{a} vs {b}");
    }
    for (a, b) in periodic.knots().iter().zip(unclamped.knots().iter()) {
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }

    let poly = NurbsCurve::from_points(
        1,
        &[[0.0, 0.0], [2.0, 1.0], [4.0, 0.0]],
        vec![0.0, 0.0, 0.5, 1.0, 1.0],
        None,
    )
    .unwrap();
    let poly_unclamped = poly.unclamp().unwrap();
    assert!(poly_unclamped.knots()[0] < 0.0);
    assert!(poly_unclamped.knots()[4] > 1.0);
    assert_curves_geometrically_equal(&poly, &poly_unclamped, 1e-13);

    let crv = sample_rational_cubic()
        .reparameterize_linear(-2.5, 7.0)
        .unwrap();
    let rev = crv.reverse().unwrap();
    let (a, b) = crv.domain();
    for k in 0..=20 {
        let u = a + (b - a) * (k as f64 / 20.0);
        for (va, vb) in crv
            .eval(a + b - u)
            .unwrap()
            .iter()
            .zip(rev.eval(u).unwrap().iter())
        {
            assert!((va - vb).abs() < 1e-12);
        }
    }

    let rot_shear = [1.2, -0.5, 0.3, 0.4, 0.9, -0.2, 0.0, 0.0, 0.0];
    let trans = [1.5, -2.0, 0.75];
    let aff = crv.transform_affine(&rot_shear, &trans).unwrap();
    for k in 0..=10 {
        let u = a + (b - a) * (k as f64 / 10.0);
        let p_in = crv.eval(u).unwrap();
        let p_out = aff.eval(u).unwrap();
        let exp = [
            rot_shear[0] * p_in[0] + rot_shear[1] * p_in[1] + rot_shear[2] * p_in[2] + trans[0],
            rot_shear[3] * p_in[0] + rot_shear[4] * p_in[1] + rot_shear[5] * p_in[2] + trans[1],
            trans[2],
        ];
        for (va, vb) in p_out.iter().zip(exp.iter()) {
            assert!((va - vb).abs() < 1e-12);
        }
    }

    let proj_mat = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.25, 2.0,
    ];
    let proj = crv.transform_projective(&proj_mat).unwrap();
    for k in 0..=10 {
        let u = a + (b - a) * (k as f64 / 10.0);
        let p_in = crv.eval(u).unwrap();
        let p_out = proj.eval(u).unwrap();
        let w_p = 0.25 * p_in[2] + 2.0;
        let exp = [p_in[0] / w_p, p_in[1] / w_p, (0.5 * p_in[2] + 1.0) / w_p];
        for (va, vb) in p_out.iter().zip(exp.iter()) {
            assert!((va - vb).abs() < 1e-12);
        }
    }

    let qcirc = sample_quarter_circle();
    let c = 2.5_f64;
    let mob_single = qcirc.reparameterize_mobius(c, 0.0, c - 1.0, 1.0).unwrap();
    let w_orig = qcirc.weights().unwrap();
    let w_mob = mob_single.weights().unwrap();
    for i in 0..3 {
        let expected_ratio = c.powi(i as i32) * (w_orig[i] / w_orig[0]);
        assert!(((w_mob[i] / w_mob[0]) - expected_ratio).abs() < 1e-12);
    }

    let multi = sample_rational_cubic();
    let (ma, mb, mg, md) = (2.2, 0.1, 0.8, 1.3);
    let mob_multi = multi.reparameterize_mobius(ma, mb, mg, md).unwrap();
    let (s0, s1) = mob_multi.domain();
    for k in 0..=20 {
        let s = s0 + (s1 - s0) * (k as f64 / 20.0);
        let u = (ma * s + mb) / (mg * s + md);
        for (va, vb) in multi
            .eval(u)
            .unwrap()
            .iter()
            .zip(mob_multi.eval(s).unwrap().iter())
        {
            assert!((va - vb).abs() < 1e-12, "s={s}, u={u}: {va} vs {vb}");
        }
    }
}

#[test]
fn test_phase4_review_snapping_multichunk_a5_8_odd_parity_and_edge_cases() {
    let ca = NurbsCurve::from_points(
        3,
        &[[0.0, 0.0], [1.0, 1.5], [2.0, -0.5], [3.0, 1.2], [4.0, 0.0]],
        vec![0.0, 0.0, 0.0, 0.0, 0.500_000_1, 1.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let cb = NurbsCurve::from_points(
        2,
        &[[0.0, 1.0], [1.2, 2.4], [2.6, 0.4], [4.0, 1.0]],
        vec![2.0, 2.0, 2.0, 4.0, 6.0, 6.0, 6.0],
        Some(vec![1.0, 0.85, 1.3, 1.0]),
    )
    .unwrap();
    let ab = make_compatible(&[ca.clone(), cb.clone()], 1e-5).unwrap();
    let ba = make_compatible(&[cb.clone(), ca.clone()], 1e-5).unwrap();
    assert_eq!(ab[0].degree(), 3);
    assert_eq!(ab[1].degree(), 3);
    assert!(ab[0].is_rational() && ab[1].is_rational());
    assert_eq!(ab[0].knots(), ab[1].knots());
    assert_eq!(ab[0].knots(), ba[0].knots());
    assert_eq!(ba[0].knots(), ba[1].knots());
    assert_curves_geometrically_equal(&ca, &ab[0], 1e-5);
    assert_curves_geometrically_equal(&cb.reparameterize_linear(0.0, 1.0).unwrap(), &ab[1], 1e-5);

    let knots_shared = vec![0.0, 0.0, 0.0, 0.0, 0.35, 0.7, 1.0, 1.0, 1.0, 1.0];
    let stack_curves = [
        NurbsCurve::from_points(
            3,
            &[
                [0.0, 0.0],
                [0.9, 1.4],
                [1.8, -0.6],
                [3.1, 1.7],
                [4.2, 0.3],
                [5.5, -0.8],
            ],
            knots_shared.clone(),
            Some(vec![1.0, 0.8, 1.3, 0.9, 1.15, 1.0]),
        )
        .unwrap(),
        NurbsCurve::from_points(
            3,
            &[
                [0.2, 1.0],
                [1.1, 2.2],
                [2.4, 0.5],
                [3.5, 2.8],
                [4.6, 1.1],
                [5.8, 0.4],
            ],
            knots_shared.clone(),
            Some(vec![1.0, 1.25, 0.75, 1.4, 0.85, 1.0]),
        )
        .unwrap(),
        NurbsCurve::from_points(
            3,
            &[
                [-0.4, -1.0],
                [0.7, 0.3],
                [1.9, -1.5],
                [3.0, 0.9],
                [4.4, -0.7],
                [5.1, -1.9],
            ],
            knots_shared.clone(),
            Some(vec![1.0, 0.95, 1.1, 0.7, 1.35, 1.0]),
        )
        .unwrap(),
    ];
    let hcs: Vec<HomogCurve> = stack_curves
        .iter()
        .map(|c| curve_to_homog(c).unwrap())
        .collect();
    let n_pts = hcs[0].num_ctrlpts();
    let chunk_len = 3usize;
    let ncomp = chunk_len * stack_curves.len();
    let mut pw_stack = vec![0.0_f64; n_pts * ncomp];
    for i in 0..n_pts {
        for (k, hc) in hcs.iter().enumerate() {
            let src = i * chunk_len;
            let dst = i * ncomp + k * chunk_len;
            pw_stack[dst..dst + chunk_len].copy_from_slice(&hc.pw[src..src + chunk_len]);
        }
    }
    let stack_metric = ChunkMetric::from_homogeneous_buffer(&pw_stack, 2, true).unwrap();

    let (ins_stack_pw, ins_stack_kv) =
        insert_knot_kernel(&pw_stack, ncomp, &knots_shared, 3, 0.5, 2).unwrap();
    for (k, hc) in hcs.iter().enumerate() {
        let (ins_single_pw, ins_single_kv) =
            insert_knot_kernel(&hc.pw, chunk_len, &knots_shared, 3, 0.5, 2).unwrap();
        assert_eq!(ins_stack_kv, ins_single_kv);
        let n_new = ins_single_pw.len() / chunk_len;
        for i in 0..n_new {
            for c in 0..chunk_len {
                let va = ins_stack_pw[i * ncomp + k * chunk_len + c];
                let vb = ins_single_pw[i * chunk_len + c];
                assert!((va - vb).abs() < 1e-12);
            }
        }
    }

    let (r_ins, s_ins) =
        find_span_mult(ins_stack_pw.len() / ncomp - 1, 3, 0.5, &ins_stack_kv).unwrap();
    let (rem_stack_pw, rem_stack_kv, rem_count) = remove_knot_kernel(
        &ins_stack_pw,
        ncomp,
        &ins_stack_kv,
        3,
        r_ins,
        s_ins,
        2,
        1e-9,
        stack_metric,
    )
    .unwrap();
    assert_eq!(rem_count, 2);
    assert_eq!(rem_stack_kv, knots_shared);
    for (va, vb) in rem_stack_pw.iter().zip(pw_stack.iter()) {
        assert!((va - vb).abs() < 1e-10);
    }

    let (elev_stack_pw, elev_stack_kv) =
        elevate_degree_kernel(&pw_stack, ncomp, &knots_shared, 3, 1, stack_metric).unwrap();
    for (k, hc) in hcs.iter().enumerate() {
        let m_k = ChunkMetric::from_curve(&stack_curves[k]);
        let (elev_single_pw, elev_single_kv) =
            elevate_degree_kernel(&hc.pw, chunk_len, &knots_shared, 3, 1, m_k).unwrap();
        assert_eq!(elev_stack_kv, elev_single_kv);
        let n_new = elev_single_pw.len() / chunk_len;
        for i in 0..n_new {
            for c in 0..chunk_len {
                let va = elev_stack_pw[i * ncomp + k * chunk_len + c];
                let vb = elev_single_pw[i * chunk_len + c];
                assert!((va - vb).abs() < 1e-11);
            }
        }
    }

    let elev_metric = ChunkMetric::from_homogeneous_buffer(&elev_stack_pw, 2, true).unwrap();
    let (red_stack_pw, red_stack_kv, red_err) =
        degree_reduce_kernel(&elev_stack_pw, ncomp, &elev_stack_kv, 4, 1e-7, elev_metric).unwrap();
    assert!(red_err < 1e-9);
    assert_eq!(red_stack_kv, knots_shared);
    for (va, vb) in red_stack_pw.iter().zip(pw_stack.iter()) {
        assert!((va - vb).abs() < 1e-9);
    }

    let bad_bezier_stack = vec![
        0.0, 0.0, 1.0, 0.0, 0.0, 10.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.1, 1.0, 1.0, 1.0,
        2.0, 1.0, 1.0, 2.0, 1.0, 0.1, 2.0, 1.0, 1.0, 3.0, 0.0, 1.0, 3.0, 0.0, 10.0, 3.0, 0.0, 1.0,
    ];
    let bad_metric = ChunkMetric::from_homogeneous_buffer(&bad_bezier_stack, 2, true).unwrap();
    let bad_res = degree_reduce_bezier_kernel(&bad_bezier_stack, 9, 3, bad_metric);
    match bad_res {
        Err(NurbsError::NonPositiveWeight { weight, .. }) => assert!(weight <= 0.0),
        other => panic!("expected NonPositiveWeight, got {other:?}"),
    }

    let base_double = sample_rational_cubic().insert_knot(0.5, 2).unwrap();
    let mut perturbed_pts = base_double.ctrlpts().to_vec();
    perturbed_pts[4 * 3 + 1] += 2e-3;
    let odd_crv = NurbsCurve::new(
        base_double.degree(),
        base_double.dim(),
        perturbed_pts,
        base_double.knots().to_vec(),
        base_double.weights().map(|w| w.to_vec()),
    )
    .unwrap();
    let odd_hc = curve_to_homog(&odd_crv).unwrap();
    let odd_metric = ChunkMetric::from_curve(&odd_crv);
    let (r_odd, s_odd) =
        find_span_mult(odd_hc.num_ctrlpts() - 1, odd_hc.degree, 0.5, &odd_hc.knots).unwrap();
    assert_eq!(s_odd, 2);
    let bnd_odd = removal_bound(
        &odd_hc.pw,
        odd_hc.ncomp(),
        &odd_hc.knots,
        odd_hc.degree,
        r_odd,
        s_odd,
        odd_metric,
    )
    .unwrap();
    assert!(bnd_odd > 1e-5 && bnd_odd < 1e-1);
    let (_, rem_tight) = odd_crv.remove_knot(0.5, 1, 1e-6).unwrap();
    assert_eq!(rem_tight, 0);
    let (odd_removed, rem_loose) = odd_crv.remove_knot(0.5, 1, 1e-1).unwrap();
    assert_eq!(rem_loose, 1);
    let mut max_dev_odd = 0.0_f64;
    for k in 0..=200 {
        let u = k as f64 / 200.0;
        let pa = odd_crv.eval(u).unwrap();
        let pb = odd_removed.eval(u).unwrap();
        let d = pa
            .iter()
            .zip(pb.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        if d > max_dev_odd {
            max_dev_odd = d;
        }
    }
    assert!(max_dev_odd > 1e-6 && max_dev_odd <= 1e-1);

    let base_triple = sample_rational_cubic().insert_knot(0.5, 3).unwrap();
    let mut triple_pts = base_triple.ctrlpts().to_vec();
    triple_pts[4 * 3] += 1.5e-3;
    let triple_crv = NurbsCurve::new(
        base_triple.degree(),
        base_triple.dim(),
        triple_pts,
        base_triple.knots().to_vec(),
        base_triple.weights().map(|w| w.to_vec()),
    )
    .unwrap();
    let (triple_removed, rem_two) = triple_crv.remove_knot(0.5, 2, 0.2).unwrap();
    assert_eq!(rem_two, 2);
    assert_eq!(triple_removed.num_ctrlpts(), triple_crv.num_ctrlpts() - 2);
    assert_curves_geometrically_equal(&triple_crv, &triple_removed, 0.2);

    let qcirc = sample_quarter_circle();
    let elev20 = qcirc.elevate_degree(18).unwrap();
    assert_eq!(elev20.degree(), 20);
    assert_curves_geometrically_equal(&qcirc, &elev20, 1e-12);

    let linear = NurbsCurve::from_points(
        1,
        &[[0.0, 0.0], [1.5, 2.0], [3.0, 0.5]],
        vec![0.0, 0.0, 0.4, 1.0, 1.0],
        None,
    )
    .unwrap();
    assert!(matches!(
        linear.degree_reduce(1.0),
        Err(NurbsError::InvalidDegree { degree: 1, .. })
    ));
    let quad_from_lin = linear.elevate_degree(1).unwrap();
    let (red_p2, err_p2) = quad_from_lin.degree_reduce(1e-8).unwrap();
    assert_eq!(red_p2.degree(), 1);
    assert!(err_p2 < 1e-12);
    assert_curves_geometrically_equal(&linear, &red_p2, 1e-12);

    let short_bezier = NurbsCurve::from_points(
        3,
        &[[0.0, 0.0], [1.0, 2.0], [2.0, -1.0], [3.0, 1.0]],
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        Some(vec![1.0, 0.95, 1.05, 1.0]),
    )
    .unwrap();
    let short_unclamped = short_bezier.unclamp().unwrap();
    assert!(!short_unclamped.is_clamped());
    assert_curves_geometrically_equal(&short_bezier, &short_unclamped, 1e-12);
    let short_reclamped = short_unclamped.clamp().unwrap();
    assert!(short_reclamped.is_clamped());
    assert_curves_geometrically_equal(&short_bezier, &short_reclamped, 1e-12);

    let short_bezier_neg_unclamp = NurbsCurve::from_points(
        3,
        &[[0.0, 0.0], [1.0, 2.0], [2.0, -1.0], [3.0, 1.0]],
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        Some(vec![1.0, 0.8, 1.2, 1.0]),
    )
    .unwrap();
    assert!(matches!(
        short_bezier_neg_unclamp.unclamp(),
        Err(NurbsError::NonPositiveWeight { index: 3, weight }) if weight < 0.0
    ));

    let partial_clamped = NurbsCurve::from_points(
        3,
        &[
            [0.0, 0.0],
            [1.0, 1.5],
            [2.0, -0.5],
            [3.0, 1.2],
            [4.0, 0.0],
            [5.0, 1.0],
        ],
        vec![0.0, 0.0, 0.0, 0.0, 0.4, 0.75, 1.0, 1.3, 1.6, 1.9],
        None,
    )
    .unwrap();
    assert!(!partial_clamped.is_clamped());
    let clamped_from_partial = partial_clamped.clamp().unwrap();
    assert!(clamped_from_partial.is_clamped());
    assert_curves_geometrically_equal(&partial_clamped, &clamped_from_partial, 1e-12);

    let mut near_periodic_kv = generate_periodic(3, 8).unwrap();
    near_periodic_kv[0] -= 5e-7;
    assert!(is_periodic_knots(&near_periodic_kv, 3, 1e-6));
    assert!(!is_periodic_knots(&near_periodic_kv, 3, 1e-7));

    let multi = sample_rational_cubic();
    assert!(matches!(
        multi.reparameterize_mobius(0.3, 0.0, 1.0, 1.0),
        Err(NurbsError::InvalidRange { .. })
    ));
    let extreme_c = 100.0_f64;
    let mob_extreme = qcirc
        .reparameterize_mobius(extreme_c, 0.0, extreme_c - 1.0, 1.0)
        .unwrap();
    for k in 0..=20 {
        let s = k as f64 / 20.0;
        let u = (extreme_c * s) / ((extreme_c - 1.0) * s + 1.0);
        for (va, vb) in qcirc
            .eval(u)
            .unwrap()
            .iter()
            .zip(mob_extreme.eval(s).unwrap().iter())
        {
            assert!((va - vb).abs() < 1e-11, "s={s}: {va} vs {vb}");
        }
    }
    let nonrat_lin = ca.reparameterize_mobius(2.0, 0.5, 0.0, 1.0).unwrap();
    assert!(!nonrat_lin.is_rational());
}

#[test]
fn test_f14_rational_linear_error_bound_across_scales() {
    for &s in &[1.0_f64, 1e6, 1e10, 1e11, 1e100] {
        let qcirc = NurbsCurve::from_points(
            2,
            &[[s, 0.0], [s, s], [0.0, s]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            Some(vec![1.0, FRAC_1_SQRT_2, 1.0]),
        )
        .unwrap();

        let ins = qcirc.insert_knot(0.4, 1).unwrap();
        let (rec, removed) = ins.remove_knot(0.4, 1, 1e-6 * s).unwrap();
        assert_eq!(removed, 1, "scale={s}: knot removal failed");
        assert_eq!(rec.knots(), qcirc.knots());

        let elev = qcirc.elevate_degree(1).unwrap();
        let (red, err) = elev.degree_reduce(1e-6 * s).unwrap();
        assert_eq!(red.degree(), 2, "scale={s}: degree reduce failed");
        assert!(
            err / s < 1e-12,
            "scale={s}: relative bound err/s={} exceeds 1e-12",
            err / s
        );
    }
}
