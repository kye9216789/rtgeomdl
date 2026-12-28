use std::f64::consts::FRAC_1_SQRT_2;

use super::*;
use crate::basis::Side;
use crate::error::NurbsError;
use crate::knot::generate_uniform;
use crate::param::{dist_sq, dot, norm};

fn make_circle_xy() -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let s = FRAC_1_SQRT_2;
    let cx = vec![1.0, 1.0, 0.0, -1.0, -1.0, -1.0, 0.0, 1.0, 1.0];
    let cy = vec![0.0, 1.0, 1.0, 1.0, 0.0, -1.0, -1.0, -1.0, 0.0];
    let cw = vec![1.0, s, 1.0, s, 1.0, s, 1.0, s, 1.0];
    let knots = vec![
        0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
    ];
    (cx, cy, cw, knots)
}

fn make_rational_cylinder(radius: f64, height: f64) -> NurbsSurface {
    let (cx, cy, cw, knots_u) = make_circle_xy();
    let nu = cx.len();
    let nv = 2;
    let knots_v = vec![0.0, 0.0, 1.0, 1.0];
    let mut ctrlpts = Vec::with_capacity(nu * nv * 3);
    let mut weights = Vec::with_capacity(nu * nv);
    for i in 0..nu {
        for j in 0..nv {
            ctrlpts.push(radius * cx[i]);
            ctrlpts.push(radius * cy[i]);
            ctrlpts.push(j as f64 * height);
            weights.push(cw[i]);
        }
    }
    NurbsSurface::new(2, 1, nu, nv, 3, ctrlpts, knots_u, knots_v, Some(weights)).unwrap()
}

fn make_rational_sphere(radius: f64) -> NurbsSurface {
    let (cx, cy, cw, knots_u) = make_circle_xy();
    let s = FRAC_1_SQRT_2;
    let m_rho = [0.0, radius, radius, radius, 0.0];
    let m_z = [-radius, -radius, 0.0, radius, radius];
    let m_w = [1.0, s, 1.0, s, 1.0];
    let knots_v = vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0];
    let nu = cx.len();
    let nv = m_rho.len();
    let mut ctrlpts = Vec::with_capacity(nu * nv * 3);
    let mut weights = Vec::with_capacity(nu * nv);
    for i in 0..nu {
        for j in 0..nv {
            ctrlpts.push(cx[i] * m_rho[j]);
            ctrlpts.push(cy[i] * m_rho[j]);
            ctrlpts.push(m_z[j]);
            weights.push(cw[i] * m_w[j]);
        }
    }
    NurbsSurface::new(2, 2, nu, nv, 3, ctrlpts, knots_u, knots_v, Some(weights)).unwrap()
}

fn make_rational_torus(major_r: f64, minor_r: f64) -> NurbsSurface {
    let (cx, cy, cw, knots_u) = make_circle_xy();
    let (mcx, mcy, mcw, knots_v) = make_circle_xy();
    let nu = cx.len();
    let nv = mcx.len();
    let mut ctrlpts = Vec::with_capacity(nu * nv * 3);
    let mut weights = Vec::with_capacity(nu * nv);
    for i in 0..nu {
        for j in 0..nv {
            let rho = major_r + minor_r * mcx[j];
            ctrlpts.push(cx[i] * rho);
            ctrlpts.push(cy[i] * rho);
            ctrlpts.push(minor_r * mcy[j]);
            weights.push(cw[i] * mcw[j]);
        }
    }
    NurbsSurface::new(2, 2, nu, nv, 3, ctrlpts, knots_u, knots_v, Some(weights)).unwrap()
}

fn make_asymmetric_surface(rational: bool) -> NurbsSurface {
    let nu = 5;
    let nv = 4;
    let p = 3;
    let q = 2;
    let knots_u = vec![0.0, 0.0, 0.0, 0.0, 0.45, 1.0, 1.0, 1.0, 1.0];
    let knots_v = vec![0.0, 0.0, 0.0, 0.6, 1.0, 1.0, 1.0];
    let mut ctrlpts = Vec::with_capacity(nu * nv * 3);
    let mut weights = Vec::with_capacity(nu * nv);
    for i in 0..nu {
        for j in 0..nv {
            let x = i as f64 * 1.1 + 0.15 * (j as f64);
            let y = j as f64 * 1.3 - 0.1 * (i as f64);
            let z = 0.6 * ((i as f64 * 0.8).sin() + (j as f64 * 0.9).cos()) + 0.08 * (i * j) as f64;
            ctrlpts.push(x);
            ctrlpts.push(y);
            ctrlpts.push(z);
            weights.push(0.7 + 0.25 * ((i + 2 * j) % 5) as f64);
        }
    }
    NurbsSurface::new(
        p,
        q,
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

fn make_saddle_surface() -> NurbsSurface {
    let nu = 5;
    let nv = 5;
    let p = 3;
    let q = 3;
    let knots_u = generate_uniform(p, nu).unwrap();
    let knots_v = generate_uniform(q, nv).unwrap();
    let mut ctrlpts = Vec::with_capacity(nu * nv * 3);
    for i in 0..nu {
        let x = -1.0 + 2.0 * (i as f64) / (nu - 1) as f64;
        for j in 0..nv {
            let y = -1.0 + 2.0 * (j as f64) / (nv - 1) as f64;
            let z = 0.8 * (x * x - y * y) + 0.35 * (x * x * x - 3.0 * x * y * y);
            ctrlpts.push(x);
            ctrlpts.push(y);
            ctrlpts.push(z);
        }
    }
    NurbsSurface::new(p, q, nu, nv, 3, ctrlpts, knots_u, knots_v, None).unwrap()
}

#[test]
fn test_constructor_validation_and_accessors() {
    let s = make_asymmetric_surface(true);
    assert_eq!(s.degree_u(), 3);
    assert_eq!(s.degree_v(), 2);
    assert_eq!(s.dim(), 3);
    assert_eq!(s.num_ctrlpts_u(), 5);
    assert_eq!(s.num_ctrlpts_v(), 4);
    assert!(s.is_rational());
    assert!(s.is_clamped_u());
    assert!(s.is_clamped_v());
    assert_eq!(s.domain_u(), (0.0, 1.0));
    assert_eq!(s.domain_v(), (0.0, 1.0));
    assert_eq!(s.ctrlpts().len(), 5 * 4 * 3);
    assert_eq!(s.weights().unwrap().len(), 5 * 4);

    let aabb = s.hull_aabb().unwrap();
    let pt = s.eval(0.37, 0.62).unwrap();
    assert!(aabb.contains_point(&pt).unwrap());

    assert!(matches!(
        NurbsSurface::new(
            1,
            1,
            2,
            2,
            0,
            vec![],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            None
        ),
        Err(NurbsError::InvalidDimension { dim: 0 })
    ));
    assert!(matches!(
        NurbsSurface::new(
            1,
            1,
            2,
            2,
            3,
            vec![0.0; 11],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            None
        ),
        Err(NurbsError::ControlPointsShapeMismatch { .. })
    ));
    assert!(matches!(
        NurbsSurface::new(
            1,
            1,
            2,
            2,
            3,
            vec![0.0; 12],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            Some(vec![1.0, 1.0, -0.5, 1.0])
        ),
        Err(NurbsError::NonPositiveWeight { index: 2, .. })
    ));
    assert!(matches!(
        s.eval(-0.1, 0.5),
        Err(NurbsError::ParameterOutOfDomain { .. })
    ));
    assert!(matches!(
        s.eval(0.5, 1.1),
        Err(NurbsError::ParameterVOutOfDomain { .. })
    ));
}

#[test]
fn test_a35_corner_interpolation_asymmetric_and_grid_batch_parity() {
    let s = make_asymmetric_surface(false);
    let nu = s.num_ctrlpts_u();
    let nv = s.num_ctrlpts_v();
    let cp = s.ctrlpts();

    let corners = [
        (0.0, 0.0, 0),
        (0.0, 1.0, nv - 1),
        (1.0, 0.0, (nu - 1) * nv),
        (1.0, 1.0, (nu - 1) * nv + (nv - 1)),
    ];
    for &(u, v, cp_idx) in &corners {
        let p = s.eval(u, v).unwrap();
        let expected = &cp[cp_idx * 3..(cp_idx + 1) * 3];
        assert!(dist_sq(&p, expected).sqrt() < 1e-14);
    }

    let us: Vec<f64> = (0..17).map(|i| i as f64 / 16.0).collect();
    let vs: Vec<f64> = (0..13).map(|j| j as f64 / 12.0).collect();
    let grid = s.eval_grid(&us, &vs).unwrap();

    let mut batch_u = Vec::with_capacity(us.len() * vs.len());
    let mut batch_v = Vec::with_capacity(us.len() * vs.len());
    for &u in &us {
        for &v in &vs {
            batch_u.push(u);
            batch_v.push(v);
        }
    }
    let batch = s.eval_batch(&batch_u, &batch_v).unwrap();
    assert_eq!(grid.len(), batch.len());
    for (a, b) in grid.iter().zip(batch.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let s_rat = make_asymmetric_surface(true);
    let grid_rat = s_rat.eval_grid(&us, &vs).unwrap();
    let batch_rat = s_rat.eval_batch(&batch_u, &batch_v).unwrap();
    for (a, b) in grid_rat.iter().zip(batch_rat.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let big_vs: Vec<f64> = (0..4000).map(|j| j as f64 / 3999.0).collect();
    let slice_grid = s.eval_grid(&[0.37], &big_vs).unwrap();
    let slice_batch = s.eval_batch(&vec![0.37; big_vs.len()], &big_vs).unwrap();
    for (a, b) in slice_grid.iter().zip(slice_batch.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let us_par: Vec<f64> = (0..64).map(|i| i as f64 / 63.0).collect();
    let vs_par: Vec<f64> = (0..64).map(|j| j as f64 / 63.0).collect();
    let mut bu_par = Vec::with_capacity(64 * 64);
    let mut bv_par = Vec::with_capacity(64 * 64);
    for &u in &us_par {
        for &v in &vs_par {
            bu_par.push(u);
            bv_par.push(v);
        }
    }
    let grid_par = s_rat.eval_grid(&us_par, &vs_par).unwrap();
    let batch_par = s_rat.eval_batch(&bu_par, &bv_par).unwrap();
    for (a, b) in grid_par.iter().zip(batch_par.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let deg_hi = 17usize;
    let n_hi = deg_hi + 2;
    let ku_hi = generate_uniform(deg_hi, n_hi).unwrap();
    let kv_hi = vec![0.0, 0.0, 1.0, 1.0];
    let mut cp_hi = Vec::with_capacity(n_hi * 2 * 3);
    for i in 0..n_hi {
        for j in 0..2 {
            cp_hi.push(i as f64);
            cp_hi.push(j as f64);
            cp_hi.push((i as f64 * 0.3).sin() + j as f64 * 0.5);
        }
    }
    let s_hi = NurbsSurface::new(deg_hi, 1, n_hi, 2, 3, cp_hi, ku_hi, kv_hi, None).unwrap();
    let p_hi = s_hi.eval(0.5, 0.5).unwrap();
    let g_hi = s_hi.eval_grid(&[0.5], &[0.5]).unwrap();
    assert!(dist_sq(&p_hi, &g_hi).sqrt() < 1e-13);
}

#[test]
fn test_a36_corner_mixed_partial_finite_diff_and_order_gt_degree() {
    let s = make_asymmetric_surface(false);
    let p = s.degree_u();
    let q = s.degree_v();
    let nv = s.num_ctrlpts_v();
    let cp = s.ctrlpts();
    let ku = s.knots_u();
    let kv = s.knots_v();

    let d00 = s.eval_ders(0.0, 0.0, 2).unwrap();
    let scale_u = p as f64 / (ku[p + 1] - ku[1]);
    let scale_v = q as f64 / (kv[q + 1] - kv[1]);

    let p00 = &cp[0..3];
    let p01 = &cp[3..6];
    let p10 = &cp[(nv * 3)..(nv * 3 + 3)];
    let p11 = &cp[((nv + 1) * 3)..((nv + 1) * 3 + 3)];

    for d in 0..3 {
        let su_exact = scale_u * (p10[d] - p00[d]);
        let sv_exact = scale_v * (p01[d] - p00[d]);
        let suv_exact = scale_u * scale_v * (p11[d] - p10[d] - p01[d] + p00[d]);
        assert!((d00[9 + d] - su_exact).abs() < 1e-13);
        assert!((d00[3 + d] - sv_exact).abs() < 1e-13);
        assert!((d00[12 + d] - suv_exact).abs() < 1e-13);
    }

    let (u0, v0) = (0.37, 0.42);
    let h = 1e-5;
    let ders = s.eval_ders(u0, v0, 2).unwrap();
    let s00 = s.eval(u0, v0).unwrap();
    let spu = s.eval(u0 + h, v0).unwrap();
    let smu = s.eval(u0 - h, v0).unwrap();
    let spv = s.eval(u0, v0 + h).unwrap();
    let smv = s.eval(u0, v0 - h).unwrap();
    let spp = s.eval(u0 + h, v0 + h).unwrap();
    let spm = s.eval(u0 + h, v0 - h).unwrap();
    let smp = s.eval(u0 - h, v0 + h).unwrap();
    let smm = s.eval(u0 - h, v0 - h).unwrap();

    for d in 0..3 {
        let fd_su = (spu[d] - smu[d]) / (2.0 * h);
        let fd_sv = (spv[d] - smv[d]) / (2.0 * h);
        let fd_suu = (spu[d] - 2.0 * s00[d] + smu[d]) / (h * h);
        let fd_svv = (spv[d] - 2.0 * s00[d] + smv[d]) / (h * h);
        let fd_suv = (spp[d] - spm[d] - smp[d] + smm[d]) / (4.0 * h * h);

        assert!((ders[9 + d] - fd_su).abs() < 1e-7);
        assert!((ders[3 + d] - fd_sv).abs() < 1e-7);
        assert!((ders[18 + d] - fd_suu).abs() < 1e-5);
        assert!((ders[6 + d] - fd_svv).abs() < 1e-5);
        assert!((ders[12 + d] - fd_suv).abs() < 1e-5);
    }

    let order = 5;
    let rows = order + 1;
    let high = s.eval_ders(u0, v0, order).unwrap();
    for k in 0..=order {
        for l in 0..=order {
            if k > p || l > q || k + l > order {
                let off = (k * rows + l) * 3;
                assert_eq!(&high[off..off + 3], &[0.0, 0.0, 0.0]);
            }
        }
    }

    let batch = s.eval_ders_batch(&[u0, 0.72], &[v0, 0.28], 2).unwrap();
    let single2 = s.eval_ders(0.72, 0.28, 2).unwrap();
    let stride = 9 * 3;
    for i in 0..stride {
        assert!((batch[i] - ders[i]).abs() < 1e-14);
        assert!((batch[stride + i] - single2[i]).abs() < 1e-14);
    }

    let c0_surf = NurbsSurface::new(
        1,
        1,
        3,
        2,
        3,
        vec![
            0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 0.0, 0.0, 2.0, 1.0,
            0.0,
        ],
        vec![0.0, 0.0, 0.5, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let dl = c0_surf
        .eval_ders_side(0.5, 0.5, 1, Side::Left, Side::Right)
        .unwrap();
    let dr = c0_surf
        .eval_ders_side(0.5, 0.5, 1, Side::Right, Side::Right)
        .unwrap();
    assert!((dl[8] - 2.0).abs() < 1e-13);
    assert!((dr[8] - (-2.0)).abs() < 1e-13);
}

#[test]
fn test_a37_a38_parity_and_uv_vs_vu_commutativity() {
    for &rational in &[false, true] {
        let s = make_asymmetric_surface(rational);
        let order = 4;
        let rows = order + 1;
        let samples = [(0.0, 0.0), (0.23, 0.41), (0.45, 0.6), (0.78, 0.85), (1.0, 1.0)];

        for &(u, v) in &samples {
            let d1 = s.eval_ders(u, v, order).unwrap();
            let d2 = s.eval_ders_via_cpts(u, v, order).unwrap();
            assert_eq!(d1.len(), d2.len());
            for (a, b) in d1.iter().zip(d2.iter()) {
                let tol = 1e-11 * a.abs().max(b.abs()).max(1.0);
                assert!(
                    (a - b).abs() < tol,
                    "rational={rational}, u={u}, v={v}, a={a}, b={b}"
                );
            }
            for k in 1..=order {
                for l in (order + 1 - k)..=order {
                    let off = (k * rows + l) * 3;
                    assert_eq!(&d1[off..off + 3], &[0.0, 0.0, 0.0]);
                    assert_eq!(&d2[off..off + 3], &[0.0, 0.0, 0.0]);
                }
            }
        }

        let pkl_uv = s.deriv_ctrlpts(order).unwrap();
        let nu = s.num_ctrlpts_u();
        let nv = s.num_ctrlpts_v();
        let p = s.degree_u();
        let q = s.degree_v();
        let ku = s.knots_u();
        let kv = s.knots_v();
        let ncomp = s.dim() + usize::from(rational);

        let mut pkl_vu = vec![Vec::new(); rows * rows];
        pkl_vu[0] = pkl_uv[0].clone();
        for l in 1..=order.min(q) {
            let tmp = (q - l + 1) as f64;
            let prev_nv = nv - (l - 1);
            let cur_nv = nv - l;
            let prev = &pkl_vu[l - 1];
            let mut cur = vec![0.0_f64; nu * cur_nv * ncomp];
            for i in 0..nu {
                for j in 0..cur_nv {
                    let denom = kv[j + q + 1] - kv[j + l];
                    if denom > 0.0 {
                        let sc = tmp / denom;
                        for c in 0..ncomp {
                            cur[(i * cur_nv + j) * ncomp + c] = sc
                                * (prev[(i * prev_nv + j + 1) * ncomp + c]
                                    - prev[(i * prev_nv + j) * ncomp + c]);
                        }
                    }
                }
            }
            pkl_vu[l] = cur;
        }
        for l in 0..=order.min(q) {
            let cur_nv = nv - l;
            let stride = cur_nv * ncomp;
            for k in 1..=(order - l).min(p) {
                let tmp = (p - k + 1) as f64;
                let cur_nu = nu - k;
                let prev = &pkl_vu[(k - 1) * rows + l];
                let mut cur = vec![0.0_f64; cur_nu * stride];
                for i in 0..cur_nu {
                    let denom = ku[i + p + 1] - ku[i + k];
                    if denom > 0.0 {
                        let sc = tmp / denom;
                        for c in 0..stride {
                            cur[i * stride + c] =
                                sc * (prev[(i + 1) * stride + c] - prev[i * stride + c]);
                        }
                    }
                }
                pkl_vu[k * rows + l] = cur;
            }
        }

        for idx in 0..(rows * rows) {
            assert_eq!(pkl_uv[idx].len(), pkl_vu[idx].len());
            for (a, b) in pkl_uv[idx].iter().zip(pkl_vu[idx].iter()) {
                let tol = 1e-13 * a.abs().max(b.abs()).max(1.0);
                assert!((a - b).abs() < tol, "idx={idx}, a={a}, b={b}");
            }
        }
    }
}

#[test]
fn test_a43_a44_exact_cylinder_sphere_torus_and_weight_invariance() {
    let r_cyl = 2.5;
    let h_cyl = 4.0;
    let cyl = make_rational_cylinder(r_cyl, h_cyl);
    for &u in &[0.0, 0.13, 0.31, 0.58, 0.87, 1.0] {
        for &v in &[0.0, 0.25, 0.7, 1.0] {
            let pt = cyl.eval(u, v).unwrap();
            let rad = pt[0].hypot(pt[1]);
            assert!((rad - r_cyl).abs() < 1e-13);
            assert!((pt[2] - v * h_cyl).abs() < 1e-13);
            let n = cyl.normal(u, v).unwrap();
            assert!((n[0] - pt[0] / r_cyl).abs() < 1e-13);
            assert!((n[1] - pt[1] / r_cyl).abs() < 1e-13);
            assert!(n[2].abs() < 1e-13);
            let k = cyl.curvature(u, v).unwrap();
            assert!(!k.degenerate);
            assert!(k.gaussian.abs() < 1e-12);
            assert!((k.mean.abs() - 0.5 / r_cyl).abs() < 1e-12);
        }
    }

    let scaled_w: Vec<f64> = cyl.weights().unwrap().iter().map(|&w| w * 7.3).collect();
    let cyl_scaled = NurbsSurface::new(
        cyl.degree_u(),
        cyl.degree_v(),
        cyl.num_ctrlpts_u(),
        cyl.num_ctrlpts_v(),
        cyl.dim(),
        cyl.ctrlpts().to_vec(),
        cyl.knots_u().to_vec(),
        cyl.knots_v().to_vec(),
        Some(scaled_w),
    )
    .unwrap();
    let d_orig = cyl.eval_ders(0.33, 0.61, 2).unwrap();
    let d_scaled = cyl_scaled.eval_ders(0.33, 0.61, 2).unwrap();
    for (a, b) in d_orig.iter().zip(d_scaled.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    let r_sph = 3.0;
    let sph = make_rational_sphere(r_sph);
    for &u in &[0.0, 0.12, 0.37, 0.61, 0.89] {
        for &v in &[0.15, 0.35, 0.5, 0.72, 0.88] {
            let pt = sph.eval(u, v).unwrap();
            assert!((norm(&pt) - r_sph).abs() < 1e-13);
            let n = sph.normal(u, v).unwrap();
            for d in 0..3 {
                assert!((n[d] - pt[d] / r_sph).abs() < 1e-12);
            }
            let c = sph.curvature(u, v).unwrap();
            assert!(!c.degenerate);
            assert!((c.gaussian - 1.0 / (r_sph * r_sph)).abs() < 1e-11);
            assert!((c.mean.abs() - 1.0 / r_sph).abs() < 1e-11);
        }
        let n_south = sph.normal(u, 0.0).unwrap();
        let n_north = sph.normal(u, 1.0).unwrap();
        assert!(dist_sq(&n_south, &[0.0, 0.0, -1.0]).sqrt() < 1e-12);
        assert!(dist_sq(&n_north, &[0.0, 0.0, 1.0]).sqrt() < 1e-12);

        let c_pole = sph.curvature(u, 1.0).unwrap();
        assert!(c_pole.degenerate);
        assert!(dist_sq(&c_pole.normal, &[0.0, 0.0, 1.0]).sqrt() < 1e-12);
    }

    let major_r = 4.0;
    let minor_r = 1.2;
    let torus = make_rational_torus(major_r, minor_r);
    for &u in &[0.05, 0.31, 0.67] {
        for &v in &[0.0, 0.14, 0.25, 0.5, 0.75, 0.91] {
            let pt = torus.eval(u, v).unwrap();
            let rho = pt[0].hypot(pt[1]);
            let implicit = (rho - major_r).powi(2) + pt[2] * pt[2] - minor_r * minor_r;
            assert!(implicit.abs() < 1e-13);
        }
        let k_outer = torus.curvature(u, 0.0).unwrap();
        let k_top = torus.curvature(u, 0.25).unwrap();
        let k_inner = torus.curvature(u, 0.5).unwrap();
        let k_bottom = torus.curvature(u, 0.75).unwrap();
        assert!(k_outer.gaussian > 0.0);
        assert!((k_outer.gaussian - 1.0 / (minor_r * (major_r + minor_r))).abs() < 1e-11);
        assert!(k_inner.gaussian < 0.0);
        assert!((k_inner.gaussian - (-1.0 / (minor_r * (major_r - minor_r)))).abs() < 1e-11);
        assert!(k_top.gaussian.abs() < 1e-11);
        assert!(k_bottom.gaussian.abs() < 1e-11);
    }

    let us = vec![0.1, 0.35, 0.62, 0.88];
    let vs = vec![0.0, 0.3, 0.7, 1.0];
    let nb = sph.normal_batch(&us, &vs).unwrap();
    for (idx, (&u, &v)) in us.iter().zip(vs.iter()).enumerate() {
        let n1 = sph.normal(u, v).unwrap();
        assert!(dist_sq(&nb[idx * 3..(idx + 1) * 3], &n1).sqrt() < 1e-14);
    }
}

#[test]
fn test_section_62_invert_tangent() {
    let s = make_asymmetric_surface(true);
    let (u, v) = (0.37, 0.58);
    let ders = s.eval_ders(u, v, 1).unwrap();
    let sv = &ders[3..6];
    let su = &ders[6..9];
    let n = s.normal(u, v).unwrap();

    let (du_true, dv_true) = (1.75, -0.85);
    let mut tan = [0.0; 3];
    for d in 0..3 {
        tan[d] = du_true * su[d] + dv_true * sv[d];
    }
    let inv = s.invert_tangent(u, v, &tan).unwrap();
    assert!((inv.du - du_true).abs() < 1e-13);
    assert!((inv.dv - dv_true).abs() < 1e-13);
    assert!(inv.normal_residual < 1e-13);

    let normal_amp = 2.3;
    let mut off_tan = [0.0; 3];
    for d in 0..3 {
        off_tan[d] = tan[d] + normal_amp * n[d];
    }
    let inv_off = s.invert_tangent(u, v, &off_tan).unwrap();
    assert!((inv_off.du - du_true).abs() < 1e-13);
    assert!((inv_off.dv - dv_true).abs() < 1e-13);
    assert!((inv_off.normal_residual - normal_amp).abs() < 1e-13);

    let inv_zero = s.invert_tangent(u, v, &[0.0, 0.0, 0.0]).unwrap();
    assert_eq!(inv_zero.du, 0.0);
    assert_eq!(inv_zero.dv, 0.0);
    assert_eq!(inv_zero.normal_residual, 0.0);

    let aniso = NurbsSurface::new(
        1,
        1,
        2,
        2,
        3,
        vec![
            0.0, 0.0, 0.0, 0.0, 1e-1, 0.0, 1e5, 0.0, 0.0, 1e5, 1e-1, 0.0,
        ],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let t_aniso = [1e5 * 0.42, 1e-1 * (-3.5), 0.7];
    let inv_a = aniso.invert_tangent(0.5, 0.5, &t_aniso).unwrap();
    assert!((inv_a.du - 0.42).abs() < 1e-12);
    assert!((inv_a.dv - (-3.5)).abs() < 1e-12);
    assert!((inv_a.normal_residual - 0.7).abs() < 1e-12);

    let sph = make_rational_sphere(2.0);
    assert!(matches!(
        sph.invert_tangent(0.25, 0.0, &[1.0, 0.0, 0.0]),
        Err(NurbsError::SingularSystem { .. })
    ));
    assert!(matches!(
        sph.invert_tangent(0.25, 1.0, &[0.0, 1.0, 0.0]),
        Err(NurbsError::SingularSystem { .. })
    ));
}

#[test]
fn test_section_61_project_point_and_batch_parity() {
    let s = make_asymmetric_surface(true);
    let (u_true, v_true) = (0.37, 0.64);
    let p_on = s.eval(u_true, v_true).unwrap();
    let res_on = s.project_point(&p_on, None).unwrap();
    assert!(res_on.converged);
    assert!(res_on.distance < 1e-12);
    assert!((res_on.u - u_true).abs() < 1e-11);
    assert!((res_on.v - v_true).abs() < 1e-11);

    let r_sph = 2.0;
    let sph = make_rational_sphere(r_sph);
    let p_sph = sph.eval(0.31, 0.67).unwrap();
    let q_sph = [p_sph[0] * 2.5, p_sph[1] * 2.5, p_sph[2] * 2.5];
    let res_sph = sph.project_point(&q_sph, None).unwrap();
    assert!(res_sph.converged);
    assert!((res_sph.distance - 1.5 * r_sph).abs() < 1e-11);
    assert!(dist_sq(&res_sph.point, &p_sph).sqrt() < 1e-11);

    let r_cyl = 1.8;
    let h_cyl = 3.0;
    let cyl = make_rational_cylinder(r_cyl, h_cyl);
    let p_cyl = cyl.eval(0.42, 0.55).unwrap();
    let q_cyl = [p_cyl[0] * 1.8, p_cyl[1] * 1.8, p_cyl[2]];
    let res_cyl = cyl.project_point(&q_cyl, None).unwrap();
    assert!(res_cyl.converged);
    assert!((res_cyl.distance - 0.8 * r_cyl).abs() < 1e-11);
    assert!(dist_sq(&res_cyl.point, &p_cyl).sqrt() < 1e-11);

    let sheared = NurbsSurface::new(
        1,
        1,
        2,
        2,
        3,
        vec![
            0.0, 0.0, 0.0, 0.5, 1.0, 0.0, 1.0, 0.0, 0.0, 1.5, 1.0, 0.0,
        ],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    let q_edge = [2.2, 0.4, 0.3];
    let res_edge = sheared.project_point(&q_edge, None).unwrap();
    assert!(res_edge.converged);
    assert!((res_edge.u - 1.0).abs() < 1e-12);
    let edge_ders = sheared.eval_ders(res_edge.u, res_edge.v, 1).unwrap();
    let sv_edge = &edge_ders[3..6];
    let diff_edge = [
        res_edge.point[0] - q_edge[0],
        res_edge.point[1] - q_edge[1],
        res_edge.point[2] - q_edge[2],
    ];
    assert!(dot(&diff_edge, sv_edge).abs() < 1e-11);

    let q_corner = [3.0, 2.5, -0.7];
    let res_corner = sheared.project_point(&q_corner, None).unwrap();
    assert!(res_corner.converged);
    assert!((res_corner.u - 1.0).abs() < 1e-12);
    assert!((res_corner.v - 1.0).abs() < 1e-12);
    let expected_corner = [1.5, 1.0, 0.0];
    assert!((res_corner.distance - dist_sq(&expected_corner, &q_corner).sqrt()).abs() < 1e-12);

    let saddle = make_saddle_surface();
    let q_saddle = [0.65, -0.55, 0.25];
    let res_saddle = saddle.project_point(&q_saddle, None).unwrap();
    assert!(res_saddle.converged);
    let saddle_ders = saddle.eval_ders(res_saddle.u, res_saddle.v, 1).unwrap();
    let diff_s = [
        res_saddle.point[0] - q_saddle[0],
        res_saddle.point[1] - q_saddle[1],
        res_saddle.point[2] - q_saddle[2],
    ];
    assert!(dot(&diff_s, &saddle_ders[3..6]).abs() < 1e-10);
    assert!(dot(&diff_s, &saddle_ders[6..9]).abs() < 1e-10);
    for iu in 0..=20 {
        for jv in 0..=20 {
            let pt = saddle.eval(iu as f64 / 20.0, jv as f64 / 20.0).unwrap();
            let d = dist_sq(&pt, &q_saddle).sqrt();
            assert!(res_saddle.distance <= d + 1e-11);
        }
    }

    let mut targets = Vec::with_capacity(64 * 3);
    for k in 0..64 {
        let u = (k % 8) as f64 / 7.0;
        let v = (k / 8) as f64 / 7.0;
        let pt = s.eval(u, v).unwrap();
        let n = s.normal(u, v).unwrap();
        let offset = 0.08 * ((k as f64 * 0.7).sin());
        targets.push(pt[0] + offset * n[0]);
        targets.push(pt[1] + offset * n[1]);
        targets.push(pt[2] + offset * n[2]);
    }
    let batch = s.project_points_batch(&targets, None).unwrap();
    assert_eq!(batch.dim, 3);
    assert_eq!(batch.params_u.len(), 64);
    for k in 0..64 {
        let target = &targets[k * 3..(k + 1) * 3];
        let single = s.project_point(target, None).unwrap();
        assert!(batch.converged[k]);
        assert!((batch.distances[k] - single.distance).abs() < 1e-12);
        assert!((batch.params_u[k] - single.u).abs() < 1e-11);
        assert!((batch.params_v[k] - single.v).abs() < 1e-11);
    }
}

#[test]
fn wide_rational_batch_preserves_local_weight_scaling() {
    // Compare the batch bounds shortcut with single-point local scans.
    // At u=0 the far row has no support, even if it contains an extreme.
    let params = [0.0, 0.25, 0.5, 0.75, 1.0];
    for extreme in [2.0, 1e-250, 1e300] {
        let mut controls: Vec<_> = (0..6 * 12).map(|i| (i as f64 - 20.0) / 8.0).collect();
        controls[5 * 12] = extreme;
        let surface = NurbsSurface::new(
            1,
            1,
            3,
            2,
            12,
            controls,
            generate_uniform(1, 3).unwrap(),
            generate_uniform(1, 2).unwrap(),
            Some(vec![1.0, 0.5, 2.0, 1.25, 3.0, 1e20]),
        )
        .unwrap();
        let batch = surface.eval_batch(&params, &params).unwrap();
        for (&u, point) in params.iter().zip(batch.chunks_exact(12)) {
            let expected = surface.eval(u, u).unwrap();
            assert!(point.iter().all(|v| v.is_finite()));
            // Dyadic knots and samples use the same exact basis coefficients.
            assert_eq!(point, expected);
        }
    }
}

#[test]
fn empty_grid_checks_remaining_axis_after_output_length() {
    let s = NurbsSurface::new(
        1,
        1,
        2,
        2,
        1,
        vec![0.0; 4],
        vec![-2.0, -2.0, -1.0, -1.0],
        vec![3.0, 3.0, 5.0, 5.0],
        None,
    )
    .unwrap();
    assert!(s.eval_grid(&[], &[]).unwrap().is_empty());
    assert!(s.eval_grid(&[-2.0, -1.0], &[]).unwrap().is_empty());
    assert!(s.eval_grid(&[], &[3.0, 5.0]).unwrap().is_empty());
    assert!(matches!(
        s.eval_grid_into(&[0.0], &[], &mut [0.0]),
        Err(NurbsError::OutputBufferMismatch {
            expected: 0,
            actual: 1
        })
    ));
    assert!(matches!(
        s.eval_grid(&[-1.5, 0.0, 1.0], &[]),
        Err(NurbsError::ParameterOutOfDomain {
            u: 0.0,
            start: -2.0,
            end: -1.0
        })
    ));
    assert!(matches!(
        s.eval_grid(&[], &[4.0, f64::NAN, 6.0]),
        Err(NurbsError::ParameterVOutOfDomain { v, start: 3.0, end: 5.0 }) if v.is_nan()
    ));
}

#[test]
fn surface_axis_errors() {
    let ku = vec![-4., -4., 1., 1.];
    let kv = vec![5., 5., 11., 11.];
    let curve = crate::NurbsCurve::new(1, 1, vec![0., 1.], ku.clone(), None).unwrap();
    let u_error = curve.eval(2.).unwrap_err();
    assert!(matches!(u_error, NurbsError::ParameterOutOfDomain { .. }));
    assert_eq!(
        u_error.to_string(),
        "parameter u = 2 is outside the valid domain [-4, 1]"
    );
    for weights in [None, Some(vec![1., 2., 3., 4.])] {
        let s =
            NurbsSurface::new(1, 1, 2, 2, 1, vec![0.; 4], ku.clone(), kv.clone(), weights).unwrap();
        assert_eq!(s.eval(2., 7.).unwrap_err(), u_error);
        for err in [
            s.eval(0., 12.).unwrap_err(),
            s.eval_batch(&[0.], &[12.]).unwrap_err(),
            s.eval_grid(&[0.], &[12.]).unwrap_err(),
            s.eval_ders_batch(&[0.], &[12.], 1).unwrap_err(),
            s.basis_matrix_csr(&[0.], &[12.], 0, 0, true).unwrap_err(),
        ] {
            assert_eq!(
                err.to_string(),
                "parameter v = 12 is outside the valid domain [5, 11]"
            );
        }
    }
}

fn projection_strip(profile: &[(f64, f64)], knots: Vec<f64>) -> NurbsSurface {
    let points = profile
        .iter()
        .flat_map(|&(x, z)| [x, 0.0, z, x, 1.0, z])
        .collect();
    NurbsSurface::new(
        1,
        1,
        profile.len(),
        2,
        3,
        points,
        knots,
        vec![0.0, 0.0, 1.0, 1.0],
        None,
    )
    .unwrap()
}

fn seeded(u: f64, v: f64) -> SurfaceProjectionOptions {
    SurfaceProjectionOptions {
        init_uv: Some((u, v)),
        ..Default::default()
    }
}

#[test]
fn local_projection_plane_without_grid() {
    let plane = projection_strip(&[(0., 0.), (1., 0.)], vec![0., 0., 1., 1.]);
    let opts = SurfaceProjectionOptions {
        samples_per_span_u: usize::MAX,
        samples_per_span_v: usize::MAX,
        top_k: 0,
        ..seeded(0.46, 0.52)
    };
    let builds = geometry::GRID_BUILDS.get();
    for x in [-0.7_f64, 0.23, 1.6] {
        for y in [-0.2_f64, 0.88, 1.4] {
            let target = [x, y, 0.3];
            let res = plane.project_point_local(&target, opts).unwrap();
            let (u, v) = (x.clamp(0., 1.), y.clamp(0., 1.));
            assert!(res.converged && res.iterations <= 64, "{res:?}");
            assert!((res.u - u).abs() < 1e-11 && (res.v - v).abs() < 1e-11);
            assert!((res.distance - (x - u).hypot(y - v).hypot(0.3)).abs() < 1e-11);
            assert_eq!(res, plane.project_point_local(&target, opts).unwrap());
        }
    }
    assert_eq!(geometry::GRID_BUILDS.get(), builds);
    plane.project_point(&[0.3, 0.6, 0.1], None).unwrap();
    assert_eq!(geometry::GRID_BUILDS.get(), builds + 1);
}

#[test]
fn local_projection_validates_seed_target_and_limits() {
    let s = projection_strip(&[(0., 0.), (1., 0.)], vec![2., 2., 5., 5.]);
    let target = [0.5, 0.5, 0.];
    let valid = seeded(3., 0.5);
    for opts in [
        SurfaceProjectionOptions::default(),
        seeded(f64::NAN, 0.5),
        seeded(3., f64::INFINITY),
        seeded(1.99, 0.),
        seeded(5.01, 0.),
        seeded(3., -0.1),
        seeded(3., 1.01),
        SurfaceProjectionOptions {
            max_iter: 0,
            ..valid
        },
        SurfaceProjectionOptions {
            point_tol: -1.,
            ..valid
        },
        SurfaceProjectionOptions {
            cosine_tol: f64::NAN,
            ..valid
        },
    ] {
        assert!(s.project_point_local(&target, opts).is_err(), "{opts:?}");
    }
    assert!(s.project_point_local(&target[..2], valid).is_err());
    assert!(s
        .project_point_local(&[0., f64::NEG_INFINITY, 0.], valid)
        .is_err());
    let res = s.project_point_local(&target, valid).unwrap();
    assert!(res.converged && (res.u - 3.5).abs() < 1e-11);
}

#[test]
fn local_projection_break_limits() {
    let s = projection_strip(
        &[(0., 0.), (1., 0.), (4., 0.), (5., 0.)],
        vec![0., 0., 0.5, 0.5, 1., 1.],
    );
    for (seed, x, u, expected) in [(0.25, 4., 0.5, 1.), (0.5, 1., 0.5, 4.), (1., 6., 1., 5.)] {
        let res = s
            .project_point_local(&[x, 0.7, 0.], seeded(seed, 0.4))
            .unwrap();
        assert!(res.converged && res.u == u, "{res:?}");
        assert!((res.point[0] - expected).abs() < 1e-11);
        assert!((res.distance - (x - expected).abs()).abs() < 1e-11);
    }
}

#[test]
fn local_projection_c0_fold_stays_in_seeded_basin() {
    let s = projection_strip(&[(1., 0.), (0., 0.), (1., 0.5)], vec![0., 0., 0.5, 1., 1.]);
    let target = [0.75, 0.4, 0.];
    let opts = seeded(0.84, 0.5);
    let local = s.project_point_local(&target, opts).unwrap();
    let global = s.project_point(&target, Some(opts)).unwrap();
    assert!(local.converged && (local.u - 0.8).abs() < 1e-11 && local.distance > 0.3);
    assert!(global.converged && (global.u - 0.125).abs() < 1e-11 && global.distance < 1e-11);
    let across = s
        .project_point_local(&[0.5, 0.4, 0.25], seeded(0.5, 0.4))
        .unwrap();
    assert!(across.converged && (across.u - 0.75).abs() < 1e-11);
}

#[test]
fn local_projection_shares_newton_edge_and_root_budget() {
    let s = make_rational_cylinder(1., 1.);
    let builds = geometry::GRID_BUILDS.get();
    let mut target = s.eval(0.19, 1.).unwrap();
    target[2] = 2.;
    for v in [0.8, 1.] {
        let mut previous = f64::INFINITY;
        for max_iter in [1, 2, 3, 4, 64] {
            let opts = SurfaceProjectionOptions {
                max_iter,
                ..seeded(0.12, v)
            };
            let res = s.project_point_local(&target, opts).unwrap();
            assert!(
                res.iterations <= max_iter && res.distance <= previous + 1e-14,
                "{res:?}"
            );
            previous = res.distance;
            if max_iter == 1 {
                assert_eq!(res.iterations, 1);
                assert!(!res.converged);
            }
            if max_iter == 64 {
                assert!(
                    res.converged && (res.u - 0.19).abs() < 1e-11 && res.v == 1.,
                    "{res:?}"
                );
            }
        }
    }
    assert_eq!(geometry::GRID_BUILDS.get(), builds);
}
