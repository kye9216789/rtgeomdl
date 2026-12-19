#![forbid(unsafe_code)]

use rtgeomdl_core::{
    fit_rational_curve, generate_uniform, NurbsCurve, NurbsSurface, ProjectionOptions,
    RationalFitOptions, SurfaceProjectionOptions,
};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn f64_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    fn f64_range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64_unit()
    }

    fn usize_range(&mut self, lo: usize, hi_incl: usize) -> usize {
        lo + (self.next_u64() as usize % (hi_incl - lo + 1))
    }

    fn bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }
}

fn random_clamped_knots(rng: &mut Rng, degree: usize, num_ctrlpts: usize) -> Vec<f64> {
    let n_interior = num_ctrlpts - degree - 1;
    let u0 = rng.f64_range(-5.0, 5.0);
    let span = rng.f64_range(0.5, 10.0);
    let u1 = u0 + span;

    let mut interior = Vec::with_capacity(n_interior);
    for _ in 0..n_interior {
        interior.push(rng.f64_range(u0 + 0.05 * span, u1 - 0.05 * span));
    }
    interior.sort_by(|a, b| a.total_cmp(b));

    let mut knots = Vec::with_capacity(num_ctrlpts + degree + 1);
    for _ in 0..=degree {
        knots.push(u0);
    }
    knots.extend(interior);
    for _ in 0..=degree {
        knots.push(u1);
    }
    knots
}

fn random_curve(rng: &mut Rng, degree: usize, dim: usize, rational: bool) -> NurbsCurve {
    let num_ctrlpts = rng.usize_range(degree + 1, degree + 7);
    let scale = 10.0_f64.powf(rng.f64_range(-2.0, 2.0));
    let mut ctrlpts = Vec::with_capacity(num_ctrlpts * dim);
    for i in 0..num_ctrlpts {
        for d in 0..dim {
            let base = if d == 0 {
                (i as f64 / num_ctrlpts as f64) * 4.0
            } else {
                0.0
            };
            ctrlpts.push((base + rng.f64_range(-2.0, 2.0)) * scale);
        }
    }
    let knots = random_clamped_knots(rng, degree, num_ctrlpts);
    let weights = if rational {
        Some((0..num_ctrlpts).map(|_| rng.f64_range(0.25, 4.0)).collect())
    } else {
        None
    };
    NurbsCurve::new(degree, dim, ctrlpts, knots, weights).expect("random valid curve")
}

fn random_surface(rng: &mut Rng, p: usize, q: usize, rational: bool) -> NurbsSurface {
    let nu = rng.usize_range(p + 1, p + 4);
    let nv = rng.usize_range(q + 1, q + 4);
    let mut ctrlpts = Vec::with_capacity(nu * nv * 3);
    for i in 0..nu {
        for j in 0..nv {
            ctrlpts.push(i as f64 + rng.f64_range(-0.2, 0.2));
            ctrlpts.push(j as f64 + rng.f64_range(-0.2, 0.2));
            ctrlpts.push(rng.f64_range(-1.5, 1.5));
        }
    }
    let ku = random_clamped_knots(rng, p, nu);
    let kv = random_clamped_knots(rng, q, nv);
    let weights = if rational {
        Some((0..nu * nv).map(|_| rng.f64_range(0.3, 3.0)).collect())
    } else {
        None
    };
    NurbsSurface::new(p, q, nu, nv, 3, ctrlpts, ku, kv, weights).expect("random valid surface")
}

fn sample_domain(u0: f64, u1: f64, count: usize) -> Vec<f64> {
    (0..count)
        .map(|i| u0 + (u1 - u0) * (i as f64 / (count - 1) as f64))
        .collect()
}

fn max_curve_diff(a: &NurbsCurve, b: &NurbsCurve, n_samples: usize) -> f64 {
    let (u0, u1) = a.domain();
    let us = sample_domain(u0, u1, n_samples);
    let pa = a.eval_batch(&us).expect("eval a");
    let pb = b.eval_batch(&us).expect("eval b");
    pa.iter()
        .zip(pb.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn curve_scale(c: &NurbsCurve) -> f64 {
    c.ctrlpts()
        .iter()
        .map(|v| v.abs())
        .fold(1.0_f64, f64::max)
}

#[test]
fn test_proptest_curve_affine_partition_and_convex_hull_invariants() {
    let mut rng = Rng::new(0x00C0_FFEE_0001);
    for case in 0..80 {
        let deg = rng.usize_range(1, 5);
        let dim = rng.usize_range(1, 4);
        let rational = rng.bool();
        let c = random_curve(&mut rng, deg, dim, rational);
        let (u0, u1) = c.domain();
        let us = sample_domain(u0, u1, 25);
        let scale = curve_scale(&c);

        let csr = c.basis_matrix_csr(&us, 0, rational).expect("basis_matrix");
        for row in 0..us.len() {
            let s = csr.indptr[row];
            let e = csr.indptr[row + 1];
            let sum: f64 = csr.data[s..e].iter().sum();
            assert!((sum - 1.0).abs() < 1e-12, "case {case} row {row} sum={sum}");
            for &val in &csr.data[s..e] {
                assert!((-1e-14..=1.0 + 1e-14).contains(&val));
            }
        }

        let pts = c.eval_batch(&us).expect("eval");
        let mut mins = vec![f64::INFINITY; dim];
        let mut maxs = vec![f64::NEG_INFINITY; dim];
        for cp in c.ctrlpts().chunks_exact(dim) {
            for d in 0..dim {
                mins[d] = mins[d].min(cp[d]);
                maxs[d] = maxs[d].max(cp[d]);
            }
        }
        for pt in pts.chunks_exact(dim) {
            for d in 0..dim {
                assert!(
                    pt[d] >= mins[d] - 1e-10 * scale && pt[d] <= maxs[d] + 1e-10 * scale,
                    "case {case} convex hull violated"
                );
            }
        }

        let mut mat = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            for j in 0..dim {
                mat[i * dim + j] = if i == j {
                    rng.f64_range(0.5, 2.0)
                } else {
                    rng.f64_range(-0.5, 0.5)
                };
            }
        }
        let trans: Vec<f64> = (0..dim).map(|_| rng.f64_range(-3.0, 3.0)).collect();
        let c_aff = c.transform_affine(&mat, &trans).expect("transform_affine");
        let pts_aff = c_aff.eval_batch(&us).expect("eval aff");
        for (p_orig, p_aff) in pts.chunks_exact(dim).zip(pts_aff.chunks_exact(dim)) {
            for i in 0..dim {
                let mut expected = trans[i];
                for j in 0..dim {
                    expected += mat[i * dim + j] * p_orig[j];
                }
                assert!(
                    (p_aff[i] - expected).abs() < 1e-10 * scale.max(1.0),
                    "case {case} affine invariance violated"
                );
            }
        }
    }
}

#[test]
fn test_proptest_curve_manipulation_and_mobius_invariants() {
    let mut rng = Rng::new(0x00C0_FFEE_0002);
    for case in 0..60 {
        let deg = rng.usize_range(2, 4);
        let dim = rng.usize_range(2, 3);
        let rational = rng.bool();
        let c = random_curve(&mut rng, deg, dim, rational);
        let (u0, u1) = c.domain();
        let scale = curve_scale(&c);

        let u_ins = rng.f64_range(u0 + 0.15 * (u1 - u0), u1 - 0.15 * (u1 - u0));
        let inserted = c.insert_knot(u_ins, 1).expect("insert_knot");
        assert!(
            max_curve_diff(&c, &inserted, 21) < 1e-10 * scale,
            "case {case} insert_knot changed geometry"
        );

        let (removed, num_rem) = inserted
            .remove_knot(u_ins, 1, 1e-8 * scale)
            .expect("remove_knot");
        assert!(num_rem >= 1, "case {case} failed to remove inserted knot");
        assert!(
            max_curve_diff(&c, &removed, 21) < 1e-7 * scale,
            "case {case} remove_knot drift"
        );

        let extra_knots = vec![
            u0 + 0.23 * (u1 - u0),
            u0 + 0.51 * (u1 - u0),
            u0 + 0.77 * (u1 - u0),
        ];
        let refined = c.refine_knots(&extra_knots).expect("refine_knots");
        assert!(
            max_curve_diff(&c, &refined, 21) < 1e-10 * scale,
            "case {case} refine_knots changed geometry"
        );

        let elevated = c.elevate_degree(1).expect("elevate_degree");
        assert_eq!(elevated.degree(), c.degree() + 1);
        assert!(
            max_curve_diff(&c, &elevated, 21) < 1e-10 * scale,
            "case {case} elevate_degree changed geometry"
        );
        let (reduced, max_err) = elevated.degree_reduce(1e-6 * scale).expect("degree_reduce");
        assert_eq!(reduced.degree(), c.degree());
        assert!(max_err < 1e-7 * scale);
        assert!(max_curve_diff(&c, &reduced, 21) < 1e-7 * scale);

        let (left, right) = c.split(u_ins).expect("split");
        let u_l = 0.5 * (u0 + u_ins);
        let u_r = 0.5 * (u_ins + u1);
        let pl_orig = c.eval(u_l).expect("eval left orig");
        let pl_split = left.eval(u_l).expect("eval left split");
        let pr_orig = c.eval(u_r).expect("eval right orig");
        let pr_split = right.eval(u_r).expect("eval right split");
        for d in 0..dim {
            assert!((pl_orig[d] - pl_split[d]).abs() < 1e-10 * scale);
            assert!((pr_orig[d] - pr_split[d]).abs() < 1e-10 * scale);
        }

        let rev2 = c.reverse().expect("rev1").reverse().expect("rev2");
        assert!(max_curve_diff(&c, &rev2, 21) < 1e-11 * scale);

        if rational {
            let alpha = rng.f64_range(0.3, 3.0);
            let scaled_w: Vec<f64> = c.weights().unwrap().iter().map(|&w| w * alpha).collect();
            let c_scaled = NurbsCurve::new(
                c.degree(),
                c.dim(),
                c.ctrlpts().to_vec(),
                c.knots().to_vec(),
                Some(scaled_w),
            )
            .expect("scaled weights curve");
            assert!(max_curve_diff(&c, &c_scaled, 21) < 1e-11 * scale);
        }

        let u_q = rng.f64_range(u0 + 0.1 * (u1 - u0), u1 - 0.1 * (u1 - u0));
        let q = c.eval(u_q).expect("eval query");
        let proj = c
            .project_point(&q, Some(u_q), Some(ProjectionOptions::default()))
            .expect("project_point");
        assert!(
            proj.distance < 1e-9 * scale,
            "case {case} projection distance={}",
            proj.distance
        );
    }
}

#[test]
fn test_proptest_surface_invariants() {
    let mut rng = Rng::new(0x00C0_FFEE_0003);
    for case in 0..24 {
        let p = rng.usize_range(1, 3);
        let q = rng.usize_range(1, 3);
        let rational = rng.bool();
        let s = random_surface(&mut rng, p, q, rational);
        let (u0, u1) = s.domain_u();
        let (v0, v1) = s.domain_v();
        let us = sample_domain(u0, u1, 7);
        let vs = sample_domain(v0, v1, 7);

        let g_orig = s.eval_grid(&us, &vs).expect("eval_grid");

        let u_mid = 0.5 * (u0 + u1);
        let v_mid = 0.5 * (v0 + v1);
        let s_ins = s
            .insert_knot_u(u_mid, 1)
            .expect("ins_u")
            .insert_knot_v(v_mid, 1)
            .expect("ins_v");
        let g_ins = s_ins.eval_grid(&us, &vs).expect("eval_grid ins");
        for (a, b) in g_orig.iter().zip(g_ins.iter()) {
            assert!((a - b).abs() < 1e-10, "case {case} surface insert_knot drift");
        }

        let s_elev = s
            .elevate_degree_u(1)
            .expect("elev_u")
            .elevate_degree_v(1)
            .expect("elev_v");
        let g_elev = s_elev.eval_grid(&us, &vs).expect("eval_grid elev");
        for (a, b) in g_orig.iter().zip(g_elev.iter()) {
            assert!((a - b).abs() < 1e-10, "case {case} surface elevate drift");
        }

        let s_rev2 = s
            .reverse_u()
            .expect("ru1")
            .reverse_u()
            .expect("ru2")
            .reverse_v()
            .expect("rv1")
            .reverse_v()
            .expect("rv2");
        let g_rev2 = s_rev2.eval_grid(&us, &vs).expect("eval_grid rev2");
        for (a, b) in g_orig.iter().zip(g_rev2.iter()) {
            assert!((a - b).abs() < 1e-11, "case {case} surface reverse2 drift");
        }

        let q_pt = s.eval(u_mid, v_mid).expect("eval mid");
        let proj = s
            .project_point(
                &q_pt,
                Some(SurfaceProjectionOptions {
                    init_uv: Some((u_mid, v_mid)),
                    ..SurfaceProjectionOptions::default()
                }),
            )
            .expect("surface project_point");
        assert!(
            proj.distance < 1e-9,
            "case {case} surface projection distance={}",
            proj.distance
        );
    }
}

#[test]
fn test_zero_panic_adversarial_fuzz_torture() {
    let weird_f64 = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        1e-308,
        -1e-308,
        1e150,
        -1e150,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
    ];
    let mut rng = Rng::new(0xBAD_5EED_CAFE);

    for _ in 0..400 {
        let deg = rng.usize_range(0, 6);
        let dim = rng.usize_range(0, 4);
        let n_cp = rng.usize_range(0, 8);
        let n_k = rng.usize_range(0, 14);
        let cp: Vec<f64> = (0..n_cp * dim.max(1))
            .map(|_| weird_f64[rng.usize_range(0, weird_f64.len() - 1)])
            .collect();
        let knots: Vec<f64> = (0..n_k)
            .map(|_| weird_f64[rng.usize_range(0, weird_f64.len() - 1)])
            .collect();
        let weights = if rng.bool() {
            Some(
                (0..n_cp)
                    .map(|_| weird_f64[rng.usize_range(0, weird_f64.len() - 1)])
                    .collect(),
            )
        } else {
            None
        };

        let u = weird_f64[rng.usize_range(0, weird_f64.len() - 1)];
        let res = std::panic::catch_unwind(|| {
            if let Ok(curve) = NurbsCurve::new(deg, dim, cp.clone(), knots.clone(), weights.clone())
            {
                let (u0, u1) = curve.domain();
                let _ = curve.eval(u);
                let _ = curve.eval(0.5 * (u0 + u1));
                let _ = curve.eval_ders(0.5 * (u0 + u1), 3);
                let _ = curve.insert_knot(u, 1);
                let _ = curve.remove_knot(u, 1, 1e-6);
                let _ = curve.basis_matrix_csr(&[u0, u, u1], 1, true);
                let target: Vec<f64> = (0..curve.dim()).map(|_| u).collect();
                let _ = curve.project_point(&target, Some(u), None);
            }
        });
        assert!(res.is_ok(), "panic detected on adversarial curve input");
    }

    for _ in 0..80 {
        let dim = rng.usize_range(1, 3);
        let n_pts = rng.usize_range(0, 12);
        let pts: Vec<f64> = (0..n_pts * dim)
            .map(|_| weird_f64[rng.usize_range(0, weird_f64.len() - 1)])
            .collect();
        let deg = rng.usize_range(0, 4);
        let n_cp = rng.usize_range(0, 6);
        let res = std::panic::catch_unwind(|| {
            let _ = fit_rational_curve(
                &pts,
                dim,
                deg,
                n_cp,
                Some(RationalFitOptions::default()),
                None,
                None,
                None,
            );
        });
        assert!(res.is_ok(), "panic detected on adversarial fit_rational_curve input");
    }

    let unclamped_boundary_mult_p = NurbsCurve::new(
        3,
        1,
        vec![0.0, 1.0, 2.0, 3.0],
        vec![-1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0],
        Some(vec![1.0, 1.0, 1.0, 1.0]),
    )
    .expect("valid unclamped curve with boundary multiplicity p");
    assert!(unclamped_boundary_mult_p.insert_knot(0.0, 1).is_err());
    assert!(unclamped_boundary_mult_p.insert_knot(1.0, 1).is_ok());
    let _ = unclamped_boundary_mult_p.refine_knots(&[0.0]);
    let _ = unclamped_boundary_mult_p.clamp();
    let _ = unclamped_boundary_mult_p.remove_knot(0.0, 1, 1e-6);

    let valid_kv = generate_uniform(2, 3).unwrap();
    let valid_surf = NurbsSurface::new(
        2,
        2,
        3,
        3,
        3,
        vec![0.0; 27],
        valid_kv.clone(),
        valid_kv,
        None,
    )
    .unwrap();
    for &tol in &weird_f64 {
        let res = std::panic::catch_unwind(|| {
            let _ = valid_surf.tessellate_adaptive(tol, 3);
        });
        assert!(res.is_ok(), "panic on adversarial tessellate_adaptive tol={tol}");
    }
}
