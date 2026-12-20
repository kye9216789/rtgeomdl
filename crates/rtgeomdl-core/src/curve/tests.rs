use std::f64::consts::FRAC_1_SQRT_2;

use super::*;
use crate::basis::Side;

fn quarter_circle() -> NurbsCurve {
    NurbsCurve::from_points(
        2,
        &[[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        Some(vec![1.0, FRAC_1_SQRT_2, 1.0]),
    )
    .unwrap()
}

fn scaled_quarter_circle(scale: f64) -> NurbsCurve {
    NurbsCurve::from_points(
        2,
        &[[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        Some(vec![scale, scale * FRAC_1_SQRT_2, scale]),
    )
    .unwrap()
}

#[cfg(feature = "parallel")]
fn build_pools() -> (rayon::ThreadPool, rayon::ThreadPool) {
    let pool_1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let pool_4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    (pool_1, pool_4)
}

#[test]
fn test_2d_rational_quarter_circle_exact() {
    let curve = quarter_circle();

    let p0 = curve.eval(0.0).unwrap();
    let p1 = curve.eval(1.0).unwrap();
    assert!((p0[0] - 1.0).abs() < 1e-14 && p0[1].abs() < 1e-14);
    assert!(p1[0].abs() < 1e-14 && (p1[1] - 1.0).abs() < 1e-14);

    let pm = curve.eval(0.5).unwrap();
    assert!((pm[0] - FRAC_1_SQRT_2).abs() < 1e-14);
    assert!((pm[1] - FRAC_1_SQRT_2).abs() < 1e-14);

    let n = 1000;
    let params: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
    let pts = curve.eval_batch(&params).unwrap();
    assert_eq!(pts.len(), n * 2);

    for (i, chunk) in pts.chunks_exact(2).enumerate() {
        let r = (chunk[0] * chunk[0] + chunk[1] * chunk[1]).sqrt();
        assert!(
            (r - 1.0).abs() < 1e-14,
            "point {i}: radius {r} != 1.0 (pt = {chunk:?})"
        );
        let single = curve.eval(params[i]).unwrap();
        assert!((chunk[0] - single[0]).abs() < 1e-15);
        assert!((chunk[1] - single[1]).abs() < 1e-15);
    }
}

#[test]
fn test_3d_non_rational_cubic_bspline() {
    let curve = NurbsCurve::from_points(
        3,
        &[
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 0.5],
            [2.0, 0.0, 1.0],
            [3.0, 2.0, 1.5],
            [4.0, 0.0, 2.0],
        ],
        vec![0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();

    assert!(!curve.is_rational());
    assert_eq!(curve.domain(), (0.0, 1.0));
    assert_eq!(curve.eval(0.0).unwrap(), vec![0.0, 0.0, 0.0]);
    assert_eq!(curve.eval(1.0).unwrap(), vec![4.0, 0.0, 2.0]);

    let p_mid = curve.eval(0.5).unwrap();
    assert!((p_mid[0] - 2.0).abs() < 1e-14);
    assert!((p_mid[1] - 1.0).abs() < 1e-14);
    assert!((p_mid[2] - 1.0).abs() < 1e-14);

    let p_q1 = curve.eval(0.25).unwrap();
    assert!((p_q1[0] - 1.1875).abs() < 1e-14);
    assert!((p_q1[1] - 1.25).abs() < 1e-14);
    assert!((p_q1[2] - 0.59375).abs() < 1e-14);
}

#[test]
fn test_degree_1_polyline_and_unclamped_and_high_degree() {
    let poly = NurbsCurve::from_points(
        1,
        &[[0.0, 0.0], [2.0, 4.0], [6.0, 0.0]],
        vec![0.0, 0.0, 0.5, 1.0, 1.0],
        None,
    )
    .unwrap();
    let p = poly.eval(0.25).unwrap();
    assert!((p[0] - 1.0).abs() < 1e-14);
    assert!((p[1] - 2.0).abs() < 1e-14);
    let p2 = poly.eval(0.75).unwrap();
    assert!((p2[0] - 4.0).abs() < 1e-14);
    assert!((p2[1] - 2.0).abs() < 1e-14);

    let unclamped = NurbsCurve::from_points(
        2,
        &[[0.0, 0.0], [2.0, 4.0], [4.0, 0.0], [6.0, 4.0], [8.0, 0.0]],
        vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        None,
    )
    .unwrap();
    assert_eq!(unclamped.domain(), (2.0, 5.0));
    let u_start = unclamped.eval(2.0).unwrap();
    assert!((u_start[0] - 1.0).abs() < 1e-14);
    assert!((u_start[1] - 2.0).abs() < 1e-14);
    let u_end = unclamped.eval(5.0).unwrap();
    assert!((u_end[0] - 7.0).abs() < 1e-14);
    assert!((u_end[1] - 2.0).abs() < 1e-14);

    let p = 17;
    let pts: Vec<[f64; 2]> = (0..=p)
        .map(|i| {
            let t = i as f64 / p as f64;
            [t, 2.0 * t]
        })
        .collect();
    let mut knots = vec![0.0; p + 1];
    knots.extend(std::iter::repeat_n(1.0, p + 1));
    let high_deg = NurbsCurve::from_points(p, &pts, knots, None).unwrap();

    let params: Vec<f64> = (0..600).map(|i| i as f64 / 599.0).collect();
    let batch = high_deg.eval_batch(&params).unwrap();
    for (i, &u) in params.iter().enumerate() {
        assert!((batch[2 * i] - u).abs() < 1e-13);
        assert!((batch[2 * i + 1] - 2.0 * u).abs() < 1e-13);
    }
    let single = high_deg.eval(0.37).unwrap();
    assert!((single[0] - 0.37).abs() < 1e-13);
    assert!((single[1] - 0.74).abs() < 1e-13);
}

#[test]
fn test_rational_invariants_and_extreme_weights() {
    let pts = [
        [0.0, 0.0, 0.0],
        [1.0, 2.5, 0.5],
        [2.5, 1.0, 2.0],
        [4.0, -1.0, 1.5],
        [5.5, 2.0, 3.0],
    ];
    let knots = vec![0.0, 0.0, 0.0, 0.0, 0.4, 1.0, 1.0, 1.0, 1.0];

    let non_rat = NurbsCurve::from_points(3, &pts, knots.clone(), None).unwrap();
    let unit_w = NurbsCurve::from_points(3, &pts, knots.clone(), Some(vec![1.0; 5])).unwrap();
    let const_w = NurbsCurve::from_points(3, &pts, knots.clone(), Some(vec![3.7; 5])).unwrap();

    for k in 0..=20 {
        let u = k as f64 / 20.0;
        let p_nr = non_rat.eval(u).unwrap();
        let p_uw = unit_w.eval(u).unwrap();
        let p_cw = const_w.eval(u).unwrap();
        for d in 0..3 {
            assert!((p_nr[d] - p_uw[d]).abs() <= 1e-15);
            assert!((p_nr[d] - p_cw[d]).abs() <= 1e-14);
        }
    }

    let base_w = vec![1.0, 0.4, 2.7, 0.9, 1.5];
    let c_base = NurbsCurve::from_points(3, &pts, knots.clone(), Some(base_w.clone())).unwrap();
    for &scale in &[1e-6_f64, 7.3_f64, 1e6_f64] {
        let scaled_w: Vec<f64> = base_w.iter().map(|&w| w * scale).collect();
        let c_scaled = NurbsCurve::from_points(3, &pts, knots.clone(), Some(scaled_w)).unwrap();
        for k in 0..=20 {
            let u = k as f64 / 20.0;
            let a = c_base.eval(u).unwrap();
            let b = c_scaled.eval(u).unwrap();
            for d in 0..3 {
                assert!((a[d] - b[d]).abs() < 1e-13);
            }
        }
    }

    let w_hi = 1e8_f64;
    let extreme = NurbsCurve::from_points(
        2,
        &[[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        Some(vec![1.0, w_hi, 1.0]),
    )
    .unwrap();
    assert_eq!(extreme.eval(0.0).unwrap(), vec![0.0, 0.0]);
    assert_eq!(extreme.eval(1.0).unwrap(), vec![2.0, 0.0]);
    let mid = extreme.eval(0.5).unwrap();
    let denom = 0.5 + 0.5 * w_hi;
    assert!((mid[0] - (0.5 * w_hi + 0.5) / denom).abs() < 1e-14);
    assert!((mid[1] - w_hi / denom).abs() < 1e-14);

    let tiny = f64::from_bits(1);
    let subnormal = NurbsCurve::from_points(
        2,
        &[[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        Some(vec![tiny, tiny, tiny]),
    )
    .unwrap();
    let sub_mid = subnormal.eval(0.5).unwrap();
    assert!((sub_mid[0] - 1.0).abs() < 1e-14);
    assert!((sub_mid[1] - 0.5).abs() < 1e-14);
}

#[test]
fn test_validation_errors() {
    let base_pts = [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]];
    let base_knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];

    assert!(matches!(
        NurbsCurve::from_points(2, &base_pts, base_knots.clone(), Some(vec![1.0, 0.0, 1.0])),
        Err(NurbsError::NonPositiveWeight { index: 1, .. })
    ));
    assert!(matches!(
        NurbsCurve::from_points(2, &base_pts, vec![0.0, 0.0, 0.5, 0.2, 1.0, 1.0], None),
        Err(NurbsError::NonMonotonicKnotVector { .. })
    ));
    assert!(matches!(
        NurbsCurve::from_points(
            2,
            &[[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            None,
        ),
        Err(NurbsError::KnotMultiplicityTooHigh {
            multiplicity: 4,
            max_allowed: 3,
            ..
        })
    ));
    assert!(matches!(
        NurbsCurve::new(1, 0, vec![0.0, 1.0], vec![0.0, 0.0, 1.0, 1.0], None),
        Err(NurbsError::InvalidDimension { dim: 0 })
    ));
    assert!(matches!(
        NurbsCurve::new(1, 2, vec![0.0, 1.0, 2.0], vec![0.0, 0.0, 1.0, 1.0], None),
        Err(NurbsError::ControlPointsShapeMismatch { dim: 2, actual: 3 })
    ));
    assert!(matches!(
        NurbsCurve::from_points(2, &base_pts, base_knots.clone(), Some(vec![1.0, 1.0])),
        Err(NurbsError::InvalidWeightsLength {
            expected: 3,
            actual: 2
        })
    ));
    assert!(matches!(
        NurbsCurve::from_points(2, &base_pts, vec![0.0, 0.0, 1.0, 1.0, 1.0, 1.0], None),
        Err(NurbsError::DegenerateDomain { .. })
    ));
    assert!(matches!(
        NurbsCurve::from_points(
            2,
            &[[0.0, f64::NAN], [1.0, 1.0], [2.0, 0.0]],
            base_knots.clone(),
            None,
        ),
        Err(NurbsError::NonFiniteValue {
            context: "ctrlpts",
            index: 1,
            ..
        })
    ));

    let valid = NurbsCurve::from_points(2, &base_pts, base_knots, None).unwrap();
    assert!(valid.is_clamped());
    let mut short_out = [0.0; 1];
    assert!(matches!(
        valid.eval_into(0.5, &mut short_out),
        Err(NurbsError::OutputBufferMismatch {
            expected: 2,
            actual: 1
        })
    ));
    assert!(matches!(
        valid.eval_batch_into(&[0.0, 0.5], &mut short_out),
        Err(NurbsError::OutputBufferMismatch {
            expected: 4,
            actual: 1
        })
    ));

    let mut bad_parallel: Vec<f64> = (0..3_200).map(|i| i as f64 / 3_199.0).collect();
    bad_parallel[2_400] = 1.5;
    assert!(matches!(
        valid.eval_batch(&bad_parallel),
        Err(NurbsError::ParameterOutOfDomain { .. })
    ));
}

#[test]
fn test_dim_1_dim_4_rayon_boundaries_and_rational_high_degree() {
    let c1 = NurbsCurve::from_points(
        2,
        &[[0.0], [1.0], [2.0]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    assert!((c1.eval(0.5).unwrap()[0] - 1.0).abs() < 1e-14);

    let c4 = NurbsCurve::from_points(
        2,
        &[
            [0.0, 1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 3.0, 4.0, 5.0],
        ],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        Some(vec![1.0, 2.0, 1.0]),
    )
    .unwrap();
    let thresh = crate::parallel::MIN_PARALLEL_WORK.div_ceil(c4.eval_work_per_item());
    for n in [thresh - 1, thresh, thresh + 1, thresh + 500] {
        let params: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        let batch = c4.eval_batch(&params).unwrap();
        assert_eq!(batch.len(), n * 4);
        for (idx, &u) in params.iter().enumerate().step_by(73) {
            let single = c4.eval(u).unwrap();
            for d in 0..4 {
                assert!((batch[idx * 4 + d] - single[d]).abs() < 1e-15);
            }
        }
    }

    let p = 17;
    let pts: Vec<[f64; 2]> = (0..=p)
        .map(|i| {
            let t = i as f64 / p as f64;
            [t, t * t]
        })
        .collect();
    let mut knots = vec![0.0; p + 1];
    knots.extend(std::iter::repeat_n(1.0, p + 1));
    let weights: Vec<f64> = (0..=p).map(|i| 1.0 + 0.1 * (i as f64)).collect();
    let r17 = NurbsCurve::from_points(p, &pts, knots, Some(weights)).unwrap();
    let p0 = r17.eval(0.0).unwrap();
    let p1 = r17.eval(1.0).unwrap();
    assert!((p0[0] - 0.0).abs() < 1e-14 && (p0[1] - 0.0).abs() < 1e-14);
    assert!((p1[0] - 1.0).abs() < 1e-14 && (p1[1] - 1.0).abs() < 1e-14);
    let params: Vec<f64> = (0..520).map(|i| i as f64 / 519.0).collect();
    let batch = r17.eval_batch(&params).unwrap();
    let single_mid = r17.eval(params[260]).unwrap();
    assert!((batch[260 * 2] - single_mid[0]).abs() < 1e-15);
    assert!((batch[260 * 2 + 1] - single_mid[1]).abs() < 1e-15);
}

#[test]
fn test_phase3_bspline_ders_a3_2_a3_3_a3_4_and_hodograph() {
    let pts = [
        [0.0, 0.0, 0.0],
        [0.5, 2.0, 0.2],
        [1.5, -1.0, 1.0],
        [3.0, 3.0, 1.8],
        [5.0, 1.0, 2.5],
        [7.0, -2.0, 3.0],
    ];
    let knots = vec![0.0, 0.0, 0.0, 0.0, 0.05, 0.7, 1.0, 1.0, 1.0, 1.0];
    let curve = NurbsCurve::from_points(3, &pts, knots, None).unwrap();

    let d0 = curve.eval_ders(0.0, 5).unwrap();
    let expected_c1 = [
        3.0 / 0.05 * (pts[1][0] - pts[0][0]),
        3.0 / 0.05 * (pts[1][1] - pts[0][1]),
        3.0 / 0.05 * (pts[1][2] - pts[0][2]),
    ];
    for d in 0..3 {
        assert!((d0[3 + d] - expected_c1[d]).abs() < 1e-11);
        assert_eq!(d0[4 * 3 + d], 0.0);
        assert_eq!(d0[5 * 3 + d], 0.0);
    }

    let h1 = curve.derivative_curve(1).unwrap();
    let h2 = curve.derivative_curve(2).unwrap();
    assert_eq!(h1.degree(), 2);
    assert_eq!(h2.degree(), 1);
    assert_eq!(curve.derivative_curve(0).unwrap(), curve);
    assert!(matches!(
        curve.derivative_curve(3),
        Err(NurbsError::InvalidDerivativeOrder {
            order: 3,
            min_order: 0,
            max_order: 2
        })
    ));

    for &u in &[0.0, 0.02, 0.05, 0.3, 0.7, 0.9, 1.0] {
        let a32 = curve.eval_ders(u, 4).unwrap();
        let a34 = curve.eval_ders_via_cpts(u, 4).unwrap();
        let p_h1 = h1.eval(u).unwrap();
        let p_h2 = h2.eval(u).unwrap();
        for k in 0..=4 {
            let row32 = &a32[k * 3..(k + 1) * 3];
            let row34 = &a34[k * 3..(k + 1) * 3];
            let scale = row32.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
            for d in 0..3 {
                assert!(
                    (row32[d] - row34[d]).abs() <= 1e-11 * scale,
                    "A3.2 vs A3.4 mismatch at u={u}, k={k}, d={d}"
                );
            }
        }
        for d in 0..3 {
            assert!((a32[3 + d] - p_h1[d]).abs() <= 1e-11 * p_h1[d].abs().max(1.0));
            assert!((a32[6 + d] - p_h2[d]).abs() <= 1e-10 * p_h2[d].abs().max(1.0));
        }
    }

    let params: Vec<f64> = (0..600).map(|i| i as f64 / 599.0).collect();
    let batch = curve.eval_ders_batch(&params, 3).unwrap();
    assert_eq!(batch.len(), 600 * 4 * 3);
    for &idx in &[0usize, 127, 300, 511, 512, 599] {
        let single = curve.eval_ders(params[idx], 3).unwrap();
        let slice = &batch[idx * 12..(idx + 1) * 12];
        for j in 0..12 {
            assert!((slice[j] - single[j]).abs() <= 1e-12 * single[j].abs().max(1.0));
        }
    }
}

#[test]
fn test_phase3_multiplicity_kink_and_a3_3_zero_denom_guard() {
    let pts = [
        [0.0, 0.0],
        [0.5, 1.5],
        [1.0, 0.5],
        [2.0, 2.0],
        [3.0, 0.0],
        [3.5, 2.5],
        [4.0, 1.0],
    ];
    let knots = vec![0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0];
    let curve = NurbsCurve::from_points(3, &pts, knots, None).unwrap();

    let pk = curve.deriv_ctrlpts(3, 0, 6).unwrap();
    for row in &pk {
        assert!(row.iter().all(|v| v.is_finite()));
    }

    let dl = curve.eval_ders_side(0.5, 3, Side::Left).unwrap();
    let dr = curve.eval_ders_side(0.5, 3, Side::Right).unwrap();
    assert!((dl[0] - dr[0]).abs() < 1e-14 && (dl[1] - dr[1]).abs() < 1e-14);
    assert!((dl[2] - dr[2]).abs() > 1e-2 || (dl[3] - dr[3]).abs() > 1e-2);

    let dl_a34 = curve.eval_ders_via_cpts_side(0.5, 3, Side::Left).unwrap();
    let dr_a34 = curve.eval_ders_via_cpts_side(0.5, 3, Side::Right).unwrap();
    for j in 0..dl.len() {
        assert!((dl[j] - dl_a34[j]).abs() < 1e-11);
        assert!((dr[j] - dr_a34[j]).abs() < 1e-11);
    }
}

#[test]
fn test_phase3_rational_circle_golden_ders_curvature_arc_length_and_param_at_length() {
    let curve = quarter_circle();

    assert!(matches!(
        curve.derivative_curve(1),
        Err(NurbsError::UnsupportedRational {
            operation: "derivative_curve"
        })
    ));

    let d = curve.eval_ders(0.3, 4).unwrap();
    let d_a34 = curve.eval_ders_via_cpts(0.3, 4).unwrap();
    let golden = [
        (0.897376, 0.441267),
        (-0.711582, 1.447095),
        (-2.523688, -0.760849),
        (0.828975, -6.409424),
        (21.114469, -0.751377),
    ];
    for (k, &(gx, gy)) in golden.iter().enumerate() {
        assert!((d[k * 2] - gx).abs() < 1e-5, "k={k} x: {} vs {gx}", d[k * 2]);
        assert!(
            (d[k * 2 + 1] - gy).abs() < 1e-5,
            "k={k} y: {} vs {gy}",
            d[k * 2 + 1]
        );
        assert!((d[k * 2] - d_a34[k * 2]).abs() < 1e-12);
        assert!((d[k * 2 + 1] - d_a34[k * 2 + 1]).abs() < 1e-12);
    }

    let d0 = curve.eval_ders(0.0, 1).unwrap();
    let d_mid = curve.eval_ders(0.5, 1).unwrap();
    assert!(d0[2].abs() < 1e-14);
    assert!((d0[3] - std::f64::consts::SQRT_2).abs() < 1e-14);
    assert!((d0[2].hypot(d0[3]) - d_mid[2].hypot(d_mid[3])).abs() > 0.05);

    for &u in &[0.0, 0.15, 0.3, 0.5, 0.85, 1.0] {
        let du = curve.eval_ders(u, 1).unwrap();
        assert!((du[0] * du[2] + du[1] * du[3]).abs() < 1e-14);
        let t = curve.tangent(u).unwrap();
        assert!((t[0].hypot(t[1]) - 1.0).abs() < 1e-14);
        let kappa = curve.curvature(u).unwrap();
        assert!((kappa - 1.0).abs() < 1e-12, "u={u}: kappa={kappa}");
    }

    let scaled = scaled_quarter_circle(7.5);
    let d_scaled = scaled.eval_ders(0.3, 4).unwrap();
    for i in 0..d.len() {
        assert!((d[i] - d_scaled[i]).abs() < 1e-12);
    }

    let total = curve.total_arc_length(1e-12).unwrap();
    assert!((total - std::f64::consts::FRAC_PI_2).abs() < 1e-12);

    for &frac in &[0.0, 0.25, 0.5, 0.75, 1.0] {
        let target_s = frac * total;
        let u_found = curve.param_at_length(target_s, 1e-11).unwrap();
        let s_check = curve.arc_length(0.0, u_found, 1e-12).unwrap();
        assert!((s_check - target_s).abs() < 1e-10);
        if (frac - 0.5).abs() < 1e-12 {
            assert!((u_found - 0.5).abs() < 1e-10);
        }
    }

    let cusp = NurbsCurve::from_points(
        2,
        &[[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    assert!(matches!(cusp.tangent(0.0), Err(NurbsError::ZeroTangent { .. })));
    assert!(matches!(cusp.curvature(0.0), Err(NurbsError::ZeroTangent { .. })));
}

#[cfg(feature = "parallel")]
#[test]
fn test_work_based_parallel_bitwise_parity_seq_vs_rayon() {
    let curve = NurbsCurve::from_points(
        3,
        &[
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 0.5],
            [2.5, -1.0, 1.0],
            [4.0, 3.0, 1.5],
            [6.0, 0.5, 2.0],
            [8.0, -1.5, 2.5],
        ],
        vec![0.0, 0.0, 0.0, 0.0, 0.25, 0.7, 1.0, 1.0, 1.0, 1.0],
        Some(vec![1.0, 0.8, 1.5, 0.6, 1.2, 1.0]),
    )
    .unwrap();

    let (pool_1, pool_4) = build_pools();

    let eval_work = curve.eval_work_per_item();
    let eval_thresh = crate::parallel::MIN_PARALLEL_WORK.div_ceil(eval_work);
    assert_eq!(
        crate::parallel::plan_chunks_with_threads(eval_thresh - 1, eval_work, 4),
        None
    );
    for &n in &[
        eval_thresh - 1,
        eval_thresh,
        eval_thresh + 1,
        eval_thresh * 3,
    ] {
        if n >= eval_thresh {
            assert!(crate::parallel::plan_chunks_with_threads(n, eval_work, 4).is_some());
        }
        let params: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        let seq = pool_1.install(|| curve.eval_batch(&params).unwrap());
        let par = pool_4.install(|| curve.eval_batch(&params).unwrap());
        assert_eq!(seq.len(), par.len());
        for (i, (a, b)) in seq.iter().zip(par.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "eval_batch bitwise mismatch at n={n}, idx={i}: {a} vs {b}"
            );
        }
    }

    let ders_work = curve.eval_ders_work_per_item(3);
    let ders_thresh = crate::parallel::MIN_PARALLEL_WORK.div_ceil(ders_work);
    assert!(ders_thresh < eval_thresh / 3);
    assert_eq!(
        crate::parallel::plan_chunks_with_threads(ders_thresh - 1, ders_work, 4),
        None
    );
    for &n in &[
        ders_thresh - 1,
        ders_thresh,
        ders_thresh + 1,
        ders_thresh * 4,
    ] {
        if n >= ders_thresh {
            assert!(crate::parallel::plan_chunks_with_threads(n, ders_work, 4).is_some());
        }
        let params: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        let seq = pool_1.install(|| curve.eval_ders_batch(&params, 3).unwrap());
        let par = pool_4.install(|| curve.eval_ders_batch(&params, 3).unwrap());
        assert_eq!(seq.len(), par.len());
        for (i, (a, b)) in seq.iter().zip(par.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "eval_ders_batch bitwise mismatch at n={n}, idx={i}: {a} vs {b}"
            );
        }
    }

    assert!(matches!(
        curve.eval_ders_batch(&[0.0, 0.5], usize::MAX),
        Err(NurbsError::InvalidRange { .. })
    ));
}

#[test]
fn test_phase3_batch_diff_geom_signed_curvature_and_resampling() {
    let ccw = quarter_circle();
    let cw = NurbsCurve::from_points(
        2,
        &[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        Some(vec![1.0, FRAC_1_SQRT_2, 1.0]),
    )
    .unwrap();
    let curve_3d = NurbsCurve::from_points(
        2,
        &[[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        Some(vec![1.0, FRAC_1_SQRT_2, 1.0]),
    )
    .unwrap();

    let d0 = ccw.eval_ders(0.0, 1).unwrap();
    let d_mid = ccw.eval_ders(0.5, 1).unwrap();
    let speed0 = (d0[2] * d0[2] + d0[3] * d0[3]).sqrt();
    let speed_mid = (d_mid[2] * d_mid[2] + d_mid[3] * d_mid[3]).sqrt();
    assert!((speed0 - speed_mid).abs() > 0.1);

    let scaled = scaled_quarter_circle(7.5);
    let d_orig = ccw.eval_ders(0.3, 5).unwrap();
    let d_scaled = scaled.eval_ders(0.3, 5).unwrap();
    for (a, b) in d_orig.iter().zip(d_scaled.iter()) {
        assert!((a - b).abs() < 1e-11, "{a} vs {b}");
    }

    let high_order = ccw.eval_ders(0.3, 18).unwrap();
    assert_eq!(high_order.len(), 19 * 2);
    assert!(high_order.iter().all(|v| v.is_finite()));

    assert!(ccw.tangent_batch(&[]).unwrap().is_empty());
    assert!(ccw.curvature_batch(&[]).unwrap().is_empty());
    assert!(ccw.signed_curvature_2d_batch(&[]).unwrap().is_empty());

    let n = crate::parallel::MIN_PARALLEL_WORK
        .div_ceil(ccw.eval_ders_work_per_item(1))
        .max(1024);
    assert!(
        crate::parallel::plan_chunks_with_threads(n, ccw.eval_ders_work_per_item(1), 4).is_some()
    );
    assert!(
        crate::parallel::plan_chunks_with_threads(n, ccw.eval_ders_work_per_item(2), 4).is_some()
    );
    let params: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();

    #[cfg(feature = "parallel")]
    let (t_seq, k_seq, sk_ccw, sk_cw) = {
        let (pool_1, pool_4) = build_pools();
        let t_seq = pool_1.install(|| ccw.tangent_batch(&params).unwrap());
        let t_par = pool_4.install(|| ccw.tangent_batch(&params).unwrap());
        for (a, b) in t_seq.iter().zip(t_par.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let k_seq = pool_1.install(|| ccw.curvature_batch(&params).unwrap());
        let k_par = pool_4.install(|| ccw.curvature_batch(&params).unwrap());
        for (a, b) in k_seq.iter().zip(k_par.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let sk_ccw = pool_4.install(|| ccw.signed_curvature_2d_batch(&params).unwrap());
        let sk_cw = pool_4.install(|| cw.signed_curvature_2d_batch(&params).unwrap());
        (t_seq, k_seq, sk_ccw, sk_cw)
    };
    #[cfg(not(feature = "parallel"))]
    let (t_seq, k_seq, sk_ccw, sk_cw) = (
        ccw.tangent_batch(&params).unwrap(),
        ccw.curvature_batch(&params).unwrap(),
        ccw.signed_curvature_2d_batch(&params).unwrap(),
        cw.signed_curvature_2d_batch(&params).unwrap(),
    );

    assert_eq!(t_seq.len(), n * 2);
    for (i, &u) in params.iter().enumerate() {
        let p = ccw.eval(u).unwrap();
        let t = &t_seq[2 * i..2 * i + 2];
        assert!(((t[0] * t[0] + t[1] * t[1]).sqrt() - 1.0).abs() < 1e-13);
        assert!((p[0] * t[0] + p[1] * t[1]).abs() < 1e-12);
    }

    for &a in &k_seq {
        assert!((a - 1.0).abs() < 1e-11);
    }

    for (&kc, &kw) in sk_ccw.iter().zip(sk_cw.iter()) {
        assert!((kc - 1.0).abs() < 1e-11);
        assert!((kw + 1.0).abs() < 1e-11);
    }

    assert!(matches!(
        curve_3d.signed_curvature_2d(0.5),
        Err(NurbsError::InvalidDimension { dim: 3 })
    ));
    assert!(matches!(
        curve_3d.signed_curvature_2d_batch(&[]),
        Err(NurbsError::InvalidDimension { dim: 3 })
    ));

    let mut bad_buf = vec![0.0; 3];
    assert!(matches!(
        ccw.tangent_batch_into(&[0.0, 0.5], &mut bad_buf),
        Err(NurbsError::OutputBufferMismatch {
            expected: 4,
            actual: 3
        })
    ));
    assert!(matches!(
        ccw.curvature_batch_into(&[0.0, 0.5], &mut bad_buf),
        Err(NurbsError::OutputBufferMismatch {
            expected: 2,
            actual: 3
        })
    ));

    let (rs_u, rs_pts) = ccw.resample_arc_length(9, 1e-11).unwrap();
    assert_eq!(rs_u.len(), 9);
    assert_eq!(rs_pts.len(), 18);
    assert_eq!(rs_u[0], 0.0);
    assert_eq!(rs_u[8], 1.0);
    let step_angle = std::f64::consts::FRAC_PI_2 / 8.0;
    for (i, &u) in rs_u.iter().enumerate() {
        let theta = i as f64 * step_angle;
        assert!((rs_pts[2 * i] - theta.cos()).abs() < 1e-10);
        assert!((rs_pts[2 * i + 1] - theta.sin()).abs() < 1e-10);
        if i > 0 {
            let seg = ccw.arc_length(rs_u[i - 1], u, 1e-12).unwrap();
            assert!((seg - step_angle).abs() < 1e-10);
        }
    }

    let cusp = NurbsCurve::from_points(
        2,
        &[[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    assert!(matches!(cusp.tangent(0.0), Err(NurbsError::ZeroTangent { .. })));
    assert!(matches!(
        cusp.tangent_batch(&[0.5, 0.0]),
        Err(NurbsError::ZeroTangent { .. })
    ));
    assert!(matches!(cusp.curvature(0.0), Err(NurbsError::ZeroTangent { .. })));
    assert!(matches!(
        cusp.curvature_batch(&[0.5, 0.0]),
        Err(NurbsError::ZeroTangent { .. })
    ));
    assert!(matches!(
        cusp.signed_curvature_2d(0.0),
        Err(NurbsError::ZeroTangent { .. })
    ));
    assert!(matches!(
        cusp.signed_curvature_2d_batch(&[0.5, 0.0]),
        Err(NurbsError::ZeroTangent { .. })
    ));

    let degenerate = NurbsCurve::from_points(
        2,
        &[[2.0, 3.0], [2.0, 3.0], [2.0, 3.0]],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        None,
    )
    .unwrap();
    assert!(matches!(
        degenerate.resample_arc_length(5, 1e-10),
        Err(NurbsError::DegenerateData { .. })
    ));
    assert!(matches!(
        ccw.resample_arc_length(1, 1e-10),
        Err(NurbsError::InvalidRange { .. })
    ));
    assert!(matches!(
        ccw.resample_arc_length(5, 0.0),
        Err(NurbsError::InvalidQuadrature { .. })
    ));
}

#[test]
fn test_prepared_curve_matches_cox_de_boor_across_degrees_dims_weights_and_sides() {
    for p in 1..=20 {
        let mut knots = vec![0.0; p + 1];
        knots.push(0.15);
        knots.push(0.150_001);
        knots.extend(std::iter::repeat_n(0.5, p.min(3)));
        knots.push(0.82);
        knots.extend(std::iter::repeat_n(1.0, p + 1));
        let num_cp = knots.len() - p - 1;

        for &dim in &[1usize, 2, 3, 4] {
            if p > 6 && dim != 3 {
                continue;
            }
            for &rational in &[false, true] {
                let mut ctrlpts = Vec::with_capacity(num_cp * dim);
                let mut weights = Vec::with_capacity(num_cp);
                for i in 0..num_cp {
                    let t = i as f64 / (num_cp - 1).max(1) as f64;
                    for d in 0..dim {
                        ctrlpts.push(((i * 7 + d * 3) as f64 * 0.41).sin() + t * (d + 1) as f64);
                    }
                    let w = match i % 4 {
                        0 => 1e-3,
                        1 => 1.0,
                        2 => 37.5,
                        _ => 1e3,
                    };
                    weights.push(w);
                }

                let curve = NurbsCurve::new(
                    p,
                    dim,
                    ctrlpts,
                    knots.clone(),
                    if rational { Some(weights) } else { None },
                )
                .unwrap();

                let order = (p + 1).min(3);
                let prep = PreparedCurve::try_build(&curve, order).unwrap();

                let mut params = Vec::new();
                params.push(0.0);
                for step in 1..40 {
                    params.push(step as f64 / 40.0);
                }
                params.push(0.15);
                params.push(0.150_000_5);
                params.push(0.150_001);
                params.push(0.5);
                params.push(0.82);
                params.push(1.0);

                let mut ref_eval = vec![0.0; params.len() * dim];
                curve.eval_chunk(&params, &mut ref_eval).unwrap();
                let mut got_eval = vec![0.0; params.len() * dim];
                prep.eval_chunk(&params, &mut got_eval).unwrap();

                for d in 0..dim {
                    assert_eq!(got_eval[d].to_bits(), ref_eval[d].to_bits());
                    let last = (params.len() - 1) * dim + d;
                    assert_eq!(got_eval[last].to_bits(), ref_eval[last].to_bits());
                }

                let tol_eval = if rational { 1e-9 } else { 1e-11 };
                for (idx, (&g, &r)) in got_eval.iter().zip(ref_eval.iter()).enumerate() {
                    let scale = r.abs().max(1.0);
                    assert!(
                        (g - r).abs() <= tol_eval * scale,
                        "eval p={p} dim={dim} rat={rational} idx={idx}: {g} vs {r}"
                    );
                }

                let stride = (order + 1) * dim;
                let mut ref_ders = vec![0.0; stride];
                let mut got_ders = vec![0.0; stride];
                let mut hint = 0usize;
                for &side in &[Side::Right, Side::Left] {
                    for &u in &[0.0, 0.15, 0.31, 0.5, 0.82, 1.0] {
                        curve.eval_ders_side_into(u, order, side, &mut ref_ders).unwrap();
                        prep.eval_ders_side_into(u, order, side, &mut got_ders, &mut hint)
                            .unwrap();
                        for k in 0..=order {
                            let row_r = &ref_ders[k * dim..(k + 1) * dim];
                            let row_g = &got_ders[k * dim..(k + 1) * dim];
                            let scale = row_r.iter().fold(1.0_f64, |acc, v| acc.max(v.abs()));
                            let tol_d = if rational { 1e-6 } else { 1e-8 };
                            for d in 0..dim {
                                assert!(
                                    (row_g[d] - row_r[d]).abs() <= tol_d * scale,
                                    "ders p={p} dim={dim} rat={rational} side={side:?} u={u} k={k} d={d} scale={scale}: {} vs {}",
                                    row_g[d],
                                    row_r[d]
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
fn test_prepared_curve_rejects_mismatched_curve_across_all_entry_points() {
    let kv = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let a2 = NurbsCurve::from_points(
        3,
        &[[0.0, 0.0], [1.0, 1.0], [2.0, -1.0], [3.0, 0.0]],
        kv.clone(),
        None,
    )
    .unwrap();
    let b2 = NurbsCurve::from_points(
        3,
        &[[0.0, 0.0], [100.0, 100.0], [200.0, -100.0], [300.0, 0.0]],
        kv.clone(),
        None,
    )
    .unwrap();
    let b3 = NurbsCurve::from_points(
        3,
        &[
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [2.0, -1.0, 0.5],
            [3.0, 0.0, 0.0],
        ],
        kv,
        None,
    )
    .unwrap();

    let prep_b2 = b2.prepare(3).unwrap();
    let prep_b3 = b3.prepare(3).unwrap();
    let params = [0.0, 0.25, 0.5, 0.75, 1.0];
    let mut out_eval = vec![0.0; params.len() * 2];
    let mut out_ders = vec![0.0; params.len() * 4 * 2];

    for bad_prep in [&prep_b2, &prep_b3] {
        assert!(matches!(
            a2.eval_batch_with_prepared_into(bad_prep, &params, &mut out_eval),
            Err(NurbsError::InvalidParameters { .. })
        ));
        assert!(matches!(
            a2.eval_ders_batch_with_prepared_into(bad_prep, &params, 3, &mut out_ders),
            Err(NurbsError::InvalidParameters { .. })
        ));
        assert!(matches!(
            a2.arc_length_with_prepared(bad_prep, 0.0, 1.0, 1e-10),
            Err(NurbsError::InvalidParameters { .. })
        ));
        assert!(matches!(
            a2.resample_arc_length_with_prepared(bad_prep, 10, 1e-10),
            Err(NurbsError::InvalidParameters { .. })
        ));
    }

    let prep_a2 = a2.prepare(3).unwrap();
    assert!(a2.eval_batch_with_prepared_into(&prep_a2, &params, &mut out_eval).is_ok());
    assert!(a2.eval_ders_batch_with_prepared_into(&prep_a2, &params, 3, &mut out_ders).is_ok());
    assert!(a2.arc_length_with_prepared(&prep_a2, 0.0, 1.0, 1e-10).is_ok());
    assert!(a2.resample_arc_length_with_prepared(&prep_a2, 10, 1e-10).is_ok());

    #[cfg(feature = "parallel")]
    {
        let pool_1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let pool_4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let rs1 = pool_1.install(|| b3.resample_arc_length(500, 1e-10).unwrap());
        let rs4 = pool_4.install(|| b3.resample_arc_length(500, 1e-10).unwrap());
        assert_eq!(rs1, rs4);
    }
}

#[test]
fn test_prepared_planar_quadratic_nonrational_and_exact_clamped_endpoints() {
    let kv = vec![0.0, 0.0, 0.0, 13.0, 31.0, 49.0, 49.0, 49.0];
    let ctrlpts = vec![
        1.3, -2.7, 4.1, 3.9, 7.2, -1.5, 11.4, 5.8, 16.9, -4.2,
    ];
    let curve = NurbsCurve::new(2, 2, ctrlpts.clone(), kv, None).unwrap();
    let prep = curve.prepare(0).unwrap();

    let mut params: Vec<f64> = (0..37).map(|i| 49.0 * (i as f64) / 36.0).collect();
    params.push(0.0);
    params.push(49.0);

    let batch = curve.eval_batch(&params).unwrap();
    let mut direct = vec![0.0; params.len() * 2];
    curve.eval_chunk(&params, &mut direct).unwrap();
    let mut prepared = vec![0.0; params.len() * 2];
    curve
        .eval_batch_with_prepared_into(&prep, &params, &mut prepared)
        .unwrap();

    for (i, &u) in params.iter().enumerate() {
        let single = curve.eval(u).unwrap();
        for d in 0..2 {
            assert!((batch[i * 2 + d] - single[d]).abs() <= 1e-13);
            assert!((prepared[i * 2 + d] - direct[i * 2 + d]).abs() <= 1e-13);
        }
    }

    let p0 = &ctrlpts[..2];
    let pn = &ctrlpts[8..10];
    assert_eq!(curve.eval(0.0).unwrap(), p0);
    assert_eq!(curve.eval(49.0).unwrap(), pn);
    assert_eq!(&direct[..2], p0);
    assert_eq!(&prepared[..2], p0);
    assert_eq!(&batch[..2], p0);
    let last_off = (params.len() - 1) * 2;
    assert_eq!(&direct[last_off..last_off + 2], pn);
    assert_eq!(&prepared[last_off..last_off + 2], pn);
    assert_eq!(&batch[last_off..last_off + 2], pn);

    let kv_off = vec![0.001, 0.001, 0.001, 0.37, 0.73, 1.001, 1.001, 1.001];
    let weights = vec![0.3, 1.7, 4.9, 0.8, 2.3];
    let rat = NurbsCurve::new(2, 2, ctrlpts.clone(), kv_off, Some(weights)).unwrap();
    let rat_prep = rat.prepare(0).unwrap();
    let mut rat_out = vec![0.0; 6];
    rat.eval_batch_with_prepared_into(&rat_prep, &[0.001, 0.5, 1.001], &mut rat_out)
        .unwrap();
    assert_eq!(rat.eval(0.001).unwrap(), p0);
    assert_eq!(rat.eval(1.001).unwrap(), pn);
    assert_eq!(&rat_out[..2], p0);
    assert_eq!(&rat_out[4..6], pn);
}

#[test]
fn test_arc_length_offset_domain_terminates_fast_and_accurately() {
    let p = 9usize;
    let dim = 5usize;
    let n = 14usize;
    let mut ctrlpts = Vec::with_capacity(n * dim);
    let mut weights = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64 / (n - 1) as f64;
        for d in 0..dim {
            ctrlpts.push(1000.0 * ((i * 5 + d * 7) as f64 * 0.37).sin() + 500.0 * t);
        }
        weights.push(0.5 + 2.0 * ((i as f64) * 0.7).sin().abs());
    }

    let mut knots_unit = vec![0.0; p + 1];
    for i in 1..(n - p) {
        knots_unit.push(i as f64 / (n - p) as f64);
    }
    knots_unit.extend(std::iter::repeat_n(1.0, p + 1));

    let shift = -3000.0_f64;
    let span_w = 1e-4_f64;
    let knots_offset: Vec<f64> = knots_unit.iter().map(|&k| shift + k * span_w).collect();

    let ref_curve =
        NurbsCurve::new(p, dim, ctrlpts.clone(), knots_unit, Some(weights.clone())).unwrap();
    let off_curve =
        NurbsCurve::new(p, dim, ctrlpts.clone(), knots_offset, Some(weights.clone())).unwrap();

    let ref_len = ref_curve.total_arc_length(1e-10).unwrap();
    let start = std::time::Instant::now();
    let off_len = off_curve.total_arc_length(1e-10).unwrap();
    let elapsed = start.elapsed();

    assert!(
        elapsed.as_millis() < 200,
        "offset-domain arc_length took {elapsed:?}"
    );
    let rel = (off_len - ref_len).abs() / ref_len.abs().max(1.0);
    assert!(
        rel < 1e-9,
        "offset arc_length mismatch: off={off_len}, ref={ref_len}, rel={rel}"
    );

    let unclamped_unit: Vec<f64> = (0..(n + p + 1)).map(|i| i as f64 / (n + p) as f64).collect();
    let unclamped_off: Vec<f64> = unclamped_unit
        .iter()
        .map(|&k| shift + k * span_w)
        .collect();
    let u_ref = NurbsCurve::new(p, dim, ctrlpts.clone(), unclamped_unit, Some(weights.clone()))
        .unwrap();
    let u_off = NurbsCurve::new(p, dim, ctrlpts, unclamped_off, Some(weights)).unwrap();
    let u_ref_len = u_ref.total_arc_length(1e-10).unwrap();
    let u_start = std::time::Instant::now();
    let u_off_len = u_off.total_arc_length(1e-10).unwrap();
    let u_elapsed = u_start.elapsed();
    assert!(
        u_elapsed.as_millis() < 200,
        "unclamped offset-domain arc_length took {u_elapsed:?}"
    );
    let u_rel = (u_off_len - u_ref_len).abs() / u_ref_len.abs().max(1.0);
    assert!(
        u_rel < 1e-6,
        "unclamped offset arc_length mismatch: off={u_off_len}, ref={u_ref_len}, rel={u_rel}"
    );
}
