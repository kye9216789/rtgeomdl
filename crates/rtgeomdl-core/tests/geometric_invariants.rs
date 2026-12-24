#![forbid(unsafe_code)]

use rtgeomdl_core::{
    fit_rational_curve, generate_uniform, NurbsCurve, NurbsSurface, ProjectionOptions,
    RationalFitOptions, SurfaceProjectionOptions,
};
#[cfg(feature = "diff")]
use rtgeomdl_core::{
    curve_eval_ders_jvp, curve_eval_ders_vjp, curve_eval_jvp, curve_eval_vjp,
    project_curve_distance_vjp, project_curve_vjp, project_surface_distance_vjp,
    project_surface_vjp, surface_eval_ders1_vjp, surface_eval_grid_vjp, surface_eval_jvp,
    surface_eval_vjp, CurveLsqDiffPlan, ParamMethod, SurfaceLsqDiffPlan,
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
    max_checked_diff(&pa, &pb, us.len() * a.dim())
}

fn max_checked_diff(a: &[f64], b: &[f64], expected_len: usize) -> f64 {
    assert!(expected_len > 0);
    assert_eq!(a.len(), expected_len);
    assert_eq!(b.len(), expected_len);
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            assert!(
                x.is_finite() && y.is_finite(),
                "non-finite comparison: {x}, {y}"
            );
            (x - y).abs()
        })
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
        assert_eq!(pts.len(), us.len() * dim);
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
        assert_eq!(pts_aff.len(), us.len() * dim);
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
        assert_eq!(inserted.knots().len(), c.knots().len() + 1);
        assert!(
            max_curve_diff(&c, &inserted, 21) < 1e-10 * scale,
            "case {case} insert_knot changed geometry"
        );

        let (removed, num_rem) = inserted
            .remove_knot(u_ins, 1, 1e-8 * scale)
            .expect("remove_knot");
        assert_eq!(num_rem, 1, "case {case} failed to remove exactly one knot");
        assert_eq!(
            removed.knots(),
            c.knots(),
            "case {case} removal knot vector"
        );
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
        assert_eq!(refined.knots().len(), c.knots().len() + extra_knots.len());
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

        let rev = c.reverse().expect("rev1");
        let us = sample_domain(u0, u1, 21);
        let reflected: Vec<f64> = us.iter().map(|&u| u0 + (u1 - u)).collect();
        assert_eq!(rev.knots().len(), c.knots().len());
        assert!(
            max_checked_diff(
                &c.eval_batch(&us).unwrap(),
                &rev.eval_batch(&reflected).unwrap(),
                us.len() * dim,
            ) < 1e-11 * scale,
            "case {case} single curve reversal"
        );
        let rev2 = rev.reverse().expect("rev2");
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

        let grid_len = us.len() * vs.len() * s.dim();
        let g_orig = s.eval_grid(&us, &vs).expect("eval_grid");

        let u_mid = 0.5 * (u0 + u1);
        let v_mid = 0.5 * (v0 + v1);
        let s_ins = s
            .insert_knot_u(u_mid, 1)
            .expect("ins_u")
            .insert_knot_v(v_mid, 1)
            .expect("ins_v");
        assert_eq!(s_ins.knots_u().len(), s.knots_u().len() + 1);
        assert_eq!(s_ins.knots_v().len(), s.knots_v().len() + 1);
        let g_ins = s_ins.eval_grid(&us, &vs).expect("eval_grid ins");
        assert!(
            max_checked_diff(&g_orig, &g_ins, grid_len) < 1e-10,
            "case {case} surface insert_knot drift"
        );

        let s_elev = s
            .elevate_degree_u(1)
            .expect("elev_u")
            .elevate_degree_v(1)
            .expect("elev_v");
        let g_elev = s_elev.eval_grid(&us, &vs).expect("eval_grid elev");
        assert!(
            max_checked_diff(&g_orig, &g_elev, grid_len) < 1e-10,
            "case {case} surface elevate drift"
        );

        let rev_u = s.reverse_u().expect("ru1");
        let rev_v = s.reverse_v().expect("rv1");
        let reflected_u: Vec<f64> = us.iter().map(|&u| u0 + (u1 - u)).collect();
        let reflected_v: Vec<f64> = vs.iter().map(|&v| v0 + (v1 - v)).collect();
        for (axis, grid) in [
            ("u", rev_u.eval_grid(&reflected_u, &vs).unwrap()),
            ("v", rev_v.eval_grid(&us, &reflected_v).unwrap()),
        ] {
            assert!(
                max_checked_diff(&g_orig, &grid, grid_len) < 1e-11,
                "case {case} surface single {axis} reversal"
            );
        }
        let s_rev2 = rev_u
            .reverse_u()
            .expect("ru2")
            .reverse_v()
            .expect("rv1")
            .reverse_v()
            .expect("rv2");
        let g_rev2 = s_rev2.eval_grid(&us, &vs).expect("eval_grid rev2");
        assert!(
            max_checked_diff(&g_orig, &g_rev2, grid_len) < 1e-11,
            "case {case} surface reverse2 drift"
        );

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

#[cfg(feature = "diff")]
#[test]
fn test_adversarial_diff_zero_panic() {
    let mut rng = Rng::new(0xD1FF_F022_1234_5678);
    let weird_f64 = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        1e-308,
        -1e-308,
        1e-15,
        1.0,
        -1.0,
        0.5,
        1e150,
        -1e150,
        1e308,
        -1e308,
    ];

    for _ in 0..160 {
        let deg = rng.usize_range(1, 4);
        let dim = rng.usize_range(1, 4);
        let n_cp = rng.usize_range(deg + 1, deg + 5);
        let rational = (rng.next_u64() & 1) != 0;
        let kv = generate_uniform(deg, n_cp).unwrap();
        let ctrlpts: Vec<f64> = (0..n_cp * dim)
            .map(|_| {
                if (rng.next_u64() & 7) == 0 {
                    weird_f64[rng.usize_range(0, weird_f64.len() - 1)]
                } else {
                    rng.f64_range(-5.0, 5.0)
                }
            })
            .collect();
        let weights = if rational {
            Some(
                (0..n_cp)
                    .map(|_| {
                        if (rng.next_u64() & 7) == 0 {
                            weird_f64[rng.usize_range(0, weird_f64.len() - 1)]
                        } else {
                            rng.f64_range(0.05, 5.0)
                        }
                    })
                    .collect(),
            )
        } else {
            None
        };
        let u_rand = weird_f64[rng.usize_range(0, weird_f64.len() - 1)];
        let g_rand = weird_f64[rng.usize_range(0, weird_f64.len() - 1)];
        let order = rng.usize_range(0, 5);
        let res = std::panic::catch_unwind(|| {
            if let Ok(curve) = NurbsCurve::new(deg, dim, ctrlpts, kv, weights) {
                let (u0, u1) = curve.domain();
                let u_mid = 0.5 * (u0 + u1);
                let params = [u0, u_mid, u1, u_rand];
                let g_out = vec![g_rand; params.len() * dim];
                let _ = curve_eval_vjp(&curve, &params, &g_out);
                let d_u = [0.1, g_rand, -0.1, u_rand];
                let d_p = vec![0.1; curve.num_ctrlpts() * dim];
                let d_w = curve.is_rational().then(|| vec![0.1; curve.num_ctrlpts()]);
                let _ = curve_eval_jvp(&curve, &params, Some(&d_u), Some(&d_p), d_w.as_deref());
                let g_ders = vec![1.0; params.len() * (order + 1) * dim];
                let _ = curve_eval_ders_vjp(&curve, &params, order, &g_ders);
                let _ = curve_eval_ders_jvp(
                    &curve,
                    &params,
                    order,
                    Some(&d_u),
                    Some(&d_p),
                    d_w.as_deref(),
                );
                let targets = vec![u_rand; 2 * dim];
                for sq in [false, true] {
                    if let Ok(v) =
                        project_curve_distance_vjp(&curve, &targets, &[u_mid, u_rand], &[1.0, g_rand], sq)
                    {
                        assert_eq!(v.grad_targets.len(), targets.len());
                        assert_eq!(v.grad_ctrlpts.len(), curve.ctrlpts().len());
                        assert!(v.grad_targets.iter().all(|x| x.is_finite()));
                        assert!(v.grad_ctrlpts.iter().all(|x| x.is_finite()));
                    }
                }
                if let Ok(v) = project_curve_vjp(
                    &curve,
                    &targets,
                    &[u_mid, u_rand],
                    Some(&[1.0, g_rand]),
                    Some(&targets),
                    Some(&[0.5, -0.5]),
                    false,
                ) {
                    assert_eq!(v.grad_targets.len(), targets.len());
                    assert_eq!(v.grad_ctrlpts.len(), curve.ctrlpts().len());
                    assert!(v.grad_targets.iter().all(|x| x.is_finite()));
                    assert!(v.grad_ctrlpts.iter().all(|x| x.is_finite()));
                }
            }
        });
        assert!(res.is_ok(), "panic in adversarial diff curve test");
    }

    for _ in 0..80 {
        let pu = rng.usize_range(1, 3);
        let pv = rng.usize_range(1, 3);
        let nu = rng.usize_range(pu + 1, pu + 3);
        let nv = rng.usize_range(pv + 1, pv + 3);
        let dim = rng.usize_range(1, 3);
        let rational = (rng.next_u64() & 1) != 0;
        let ku = generate_uniform(pu, nu).unwrap();
        let kv = generate_uniform(pv, nv).unwrap();
        let ctrlpts: Vec<f64> = (0..nu * nv * dim).map(|_| rng.f64_range(-2.0, 2.0)).collect();
        let weights = rational.then(|| (0..nu * nv).map(|_| rng.f64_range(0.1, 3.0)).collect());
        let u_bad = weird_f64[rng.usize_range(0, weird_f64.len() - 1)];
        let v_bad = weird_f64[rng.usize_range(0, weird_f64.len() - 1)];
        let res = std::panic::catch_unwind(|| {
            if let Ok(surf) = NurbsSurface::new(pu, pv, nu, nv, dim, ctrlpts, ku, kv, weights) {
                let (u0, u1) = surf.domain_u();
                let (v0, v1) = surf.domain_v();
                let um = 0.5 * (u0 + u1);
                let vm = 0.5 * (v0 + v1);
                let us = [u0, um, u_bad];
                let vs = [v0, vm, v_bad];
                let _ = surface_eval_vjp(&surf, &us, &vs, &vec![1.0; 3 * dim]);
                let _ = surface_eval_jvp(
                    &surf,
                    &us,
                    &vs,
                    Some(&[0.1, u_bad, -0.1]),
                    Some(&[-0.1, v_bad, 0.1]),
                    Some(&vec![0.1; nu * nv * dim]),
                    surf.is_rational().then(|| vec![0.05; nu * nv]).as_deref(),
                );
                let _ = surface_eval_grid_vjp(&surf, &[u0, um], &[v0, vm], &vec![1.0; 4 * dim]);
                let g_s = vec![1.0; 3 * dim];
                let g_su = vec![0.5; 3 * dim];
                let g_sv = vec![-0.5; 3 * dim];
                let _ = surface_eval_ders1_vjp(&surf, &us, &vs, &g_s, &g_su, &g_sv);
                let targets = vec![u_bad; 2 * dim];
                let _ = project_surface_distance_vjp(&surf, &targets, &[um, u0], &[vm, v1], &[1.0, -1.0], false);
                let _ = project_surface_vjp(
                    &surf,
                    &targets,
                    &[um, u0],
                    &[vm, v1],
                    Some(&[1.0, v_bad]),
                    Some(&[u_bad, 1.0]),
                    Some(&targets),
                    Some(&[1.0, -1.0]),
                    true,
                );
            }
        });
        assert!(res.is_ok(), "panic in adversarial diff surface test");
    }

    for _ in 0..80 {
        let deg = rng.usize_range(1, 3);
        let dim = rng.usize_range(1, 3);
        let n_cp = rng.usize_range(deg + 1, deg + 4);
        let m = rng.usize_range(n_cp, n_cp + 5);
        let pts: Vec<f64> = (0..m * dim)
            .map(|_| weird_f64[rng.usize_range(0, weird_f64.len() - 1)])
            .collect();
        let g_ctrl: Vec<f64> = (0..n_cp * dim)
            .map(|_| weird_f64[rng.usize_range(0, weird_f64.len() - 1)])
            .collect();
        let lam = weird_f64[rng.usize_range(0, weird_f64.len() - 1)];
        let pin = (rng.next_u64() & 1) != 0;
        let use_pw = (rng.next_u64() & 1) != 0;
        let pw_vec: Vec<f64> = (0..m)
            .map(|_| weird_f64[rng.usize_range(0, weird_f64.len() - 1)])
            .collect();
        let res = std::panic::catch_unwind(|| {
            if let Ok((plan, _)) = CurveLsqDiffPlan::from_points(
                &pts,
                dim,
                deg,
                n_cp,
                ParamMethod::ChordLength,
                use_pw.then_some(pw_vec.as_slice()),
                pin,
                lam,
                None,
                None,
            ) {
                if let Ok(s) = plan.solve(&pts, dim) {
                    assert_eq!(s.len(), g_ctrl.len());
                    assert!(s.iter().all(|x| x.is_finite()));
                }
                if let Ok(v) = plan.vjp(&g_ctrl, dim) {
                    assert_eq!(v.len(), pts.len());
                    assert!(v.iter().all(|x| x.is_finite()));
                }
            }
            let nu_p = n_cp + 1;
            let nv_p = n_cp + 1;
            let grid: Vec<f64> = (0..nu_p * nv_p * dim)
                .map(|i| pts[i % pts.len()])
                .collect();
            if let Ok((plan, _)) = SurfaceLsqDiffPlan::from_grid(
                &grid,
                nu_p,
                nv_p,
                dim,
                deg,
                deg,
                n_cp,
                n_cp,
                ParamMethod::ChordLength,
                pin,
                lam,
                None,
                None,
                None,
                None,
            ) {
                if let Ok(s) = plan.solve(&grid, dim) {
                    assert_eq!(s.len(), n_cp * n_cp * dim);
                    assert!(s.iter().all(|x| x.is_finite()));
                }
                if let Ok(v) = plan.vjp(&vec![1.0; n_cp * n_cp * dim], dim) {
                    assert_eq!(v.len(), grid.len());
                    assert!(v.iter().all(|x| x.is_finite()));
                }
            }
        });
        assert!(res.is_ok(), "panic in adversarial diff LSQ test");
    }
}

#[test]
fn test_extreme_numerical_stability_core_regressions() {
    let p = 32;
    let n = p + 6;
    let mut cp32 = Vec::with_capacity(n * 3);
    let mut w32 = Vec::with_capacity(n);
    for i in 0..n {
        let f = i as f64;
        cp32.push(f);
        cp32.push((0.3 * f).sin());
        cp32.push((0.5 * f).cos());
        w32.push(1.0 + 0.25 * (i % 5) as f64);
    }
    let kv32 = generate_uniform(p, n).expect("uniform p32 knots");
    let c32 = NurbsCurve::new(p, 3, cp32, kv32, Some(w32)).expect("p32 curve");
    let c32_el = c32.elevate_degree(1).expect("p32 elevate_degree");
    assert_eq!(c32_el.ctrlpts().len(), c32_el.num_ctrlpts() * c32.dim());
    assert!(c32_el.ctrlpts().iter().all(|v| v.is_finite()));
    let us32 = sample_domain(0.0, 1.0, 33);
    let p_orig = c32.eval_batch(&us32).expect("eval p32");
    let p_elev = c32_el.eval_batch(&us32).expect("eval p32 elevated");
    assert_eq!(p_orig.len(), us32.len() * c32.dim());
    assert_eq!(p_elev.len(), p_orig.len());
    for (&a, &b) in p_orig.iter().zip(p_elev.iter()) {
        assert!((a - b).abs() < 1e-10, "p32 elevate mismatch: {a} vs {b}");
    }

    let c_jump = NurbsCurve::new(
        2,
        2,
        vec![0.0, 0.0, 0.5, 1.0, 1.0, 0.0, 1.0, 5.0, 1.5, 6.0, 2.0, 5.0],
        vec![0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0],
        None,
    )
    .expect("c^-1 curve");
    let pr = c_jump
        .project_point(&[1.0, 0.0], None, None)
        .expect("project c^-1");
    assert!(pr.converged && pr.distance < 1e-12 && (pr.u - 0.5).abs() < 1e-12);
    let el_jump = c_jump.elevate_degree(1).expect("elevate c^-1");
    assert!((el_jump.eval(0.5).expect("eval right")[1] - 5.0).abs() < 1e-12);

    for &sc in &[1e-300_f64, 1e-160, 1e160, 1e300] {
        let crv = NurbsCurve::new(
            2,
            2,
            vec![0.0, 0.0, 0.5 * sc, 0.5 * sc, sc, 0.0],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            None,
        )
        .expect("scaled curve");
        let mid = crv.eval(0.5).expect("eval");
        assert_eq!(mid.len(), crv.dim());
        assert!(mid.iter().all(|v| v.is_finite()));
        #[cfg(feature = "diff")]
        {
            let tgt = [mid[0], mid[1] + 0.2 * sc];
            let pv = project_curve_vjp(
                &crv,
                &tgt,
                &[0.5],
                Some(&[1.0]),
                Some(&[0.0, 1.0]),
                Some(&[1.0]),
                false,
            )
            .expect("project_curve_vjp");
            assert_eq!(pv.grad_targets.len(), tgt.len());
            assert!(!pv.singular[0] && pv.grad_targets.iter().all(|v| v.is_finite()));
        }

        let srf = NurbsSurface::new(
            1,
            1,
            2,
            2,
            3,
            vec![0.0, 0.0, 0.0, 0.0, sc, 0.0, sc, 0.0, 0.0, sc, sc, 0.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            None,
        )
        .expect("scaled surface");
        let sp = srf
            .project_point(&[0.37 * sc, 0.63 * sc, 0.25 * sc], None)
            .expect("project surface");
        assert!(sp.converged && sp.distance.is_finite() && (sp.u - 0.37).abs() < 1e-10);
        #[cfg(feature = "diff")]
        {
            let sv = project_surface_vjp(
                &srf,
                &[0.5 * sc, 0.5 * sc, 0.3 * sc],
                &[0.5],
                &[0.5],
                Some(&[1.0]),
                Some(&[1.0]),
                None,
                Some(&[1.0]),
                false,
            )
            .expect("project_surface_vjp");
            assert_eq!(sv.grad_targets.len(), srf.dim());
            assert!(!sv.singular[0] && sv.grad_targets.iter().all(|v| v.is_finite()));
        }
    }

    #[cfg(feature = "diff")]
    {
        let pu = sample_domain(0.0, 1.0, 10);
        let pv = sample_domain(0.0, 1.0, 9);
        let ku = generate_uniform(3, 5).expect("ku");
        let kv = generate_uniform(2, 4).expect("kv");
        let splan = SurfaceLsqDiffPlan::new(&pu, &pv, &ku, &kv, 3, 2, 5, 4, false, 1e12)
            .expect("surface lsq plan lam=1e12");
        let mut rng = Rng::new(42);
        let dg: Vec<f64> = (0..10 * 9 * 3).map(|_| rng.f64_range(-1.0, 1.0)).collect();
        let gg: Vec<f64> = (0..5 * 4 * 3).map(|_| rng.f64_range(-1.0, 1.0)).collect();
        let sol = splan.solve(&dg, 3).expect("solve");
        let adj = splan.vjp(&gg, 3).expect("vjp");
        assert_eq!(sol.len(), gg.len());
        assert_eq!(adj.len(), dg.len());
        let lhs: f64 = sol.iter().zip(gg.iter()).map(|(&a, &b)| a * b).sum();
        let rhs: f64 = dg.iter().zip(adj.iter()).map(|(&a, &b)| a * b).sum();
        assert!(
            (lhs - rhs).abs() / lhs.abs().max(rhs.abs()).max(1.0) < 1e-9,
            "SurfaceLsqDiffPlan lam=1e12 adjoint mismatch: lhs={lhs} rhs={rhs}"
        );
    }
}
