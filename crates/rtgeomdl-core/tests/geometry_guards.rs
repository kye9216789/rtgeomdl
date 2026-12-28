use rtgeomdl_core::{NurbsCurve, NurbsError, NurbsSurface};

const K: [f64; 4] = [0., 0., 1., 1.];

fn line(scale: f64, weight: f64) -> Result<NurbsCurve, NurbsError> {
    NurbsCurve::new(
        1,
        2,
        vec![0., 0., scale, 0.],
        K.to_vec(),
        Some(vec![1., weight]),
    )
}

fn patch(points: [[f64; 3]; 4], weight: f64) -> Result<NurbsSurface, NurbsError> {
    NurbsSurface::new(
        1,
        1,
        2,
        2,
        3,
        points.concat(),
        K.to_vec(),
        K.to_vec(),
        Some(vec![1., weight, 1., 1.]),
    )
}

const O: [f64; 3] = [0.; 3];
const X: [f64; 3] = [1., 0., 0.];
const Y: [f64; 3] = [0., 1., 0.];
const XY: [f64; 3] = [1., 1., 0.];

#[test]
fn tiny_regular_and_stationary_tangents() {
    for scale in [1e-12, 1e-30] {
        let c = line(scale, 1.).unwrap();
        assert_eq!(c.tangent(0.5).unwrap(), [1., 0.]);
        assert_eq!(c.curvature(0.5).unwrap(), 0.);
    }
    let c = line(0., 1.).unwrap();
    assert!(matches!(
        c.tangent(0.5),
        Err(NurbsError::ZeroTangent { .. })
    ));
    assert!(matches!(
        c.curvature(0.5),
        Err(NurbsError::ZeroTangent { .. })
    ));
}

fn check_flat(s: &NurbsSurface, u: f64, degenerate: bool) {
    let c = s.curvature(u, 0.5).unwrap();
    assert_eq!(c.degenerate, degenerate);
    assert_eq!(
        [c.gaussian, c.mean, c.principal_min, c.principal_max],
        [0.; 4]
    );
    assert!(c.normal.iter().all(|x| x.is_finite()));
}

#[test]
fn pole_limit_and_collapsed_axes() {
    let pole = patch([O, O, X, XY], 1.).unwrap();
    check_flat(&pole, 0., true);
    check_flat(&pole, 1e-6, false);
    assert_eq!(pole.normal(0., 0.5).unwrap(), [0., 0., 1.]);
    for points in [[O, O, X, X], [O, Y, O, Y]] {
        check_flat(&patch(points, 1.).unwrap(), 0.5, true);
    }
}

#[test]
fn normalized_cross_sine_threshold() {
    for scale in [1e-12, 1., 1e12] {
        for slope in [0., 0.5e-12, 1e-12, 2e-12] {
            let y = scale * slope;
            let s = patch([O, [scale, y, 0.], X, [1. + scale, y, 0.]], 1.).unwrap();
            check_flat(&s, 0., slope <= 1e-12);
        }
    }
}

#[test]
fn weights_must_be_positive_and_finite() {
    for w in [0., -1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            line(1., w),
            Err(NurbsError::NonPositiveWeight { index: 1, .. })
        ));
        assert!(matches!(
            patch([O, Y, X, XY], w),
            Err(NurbsError::NonPositiveWeight { index: 1, .. })
        ));
    }
}

#[test]
fn closed_domain_without_snapping() {
    let c = line(1., 1.).unwrap();
    let s = patch([O, Y, X, XY], 1.).unwrap();
    for u in [0., 1.] {
        assert_eq!(c.eval(u).unwrap(), [u, 0.]);
        for v in [0., 1.] {
            assert_eq!(s.eval(u, v).unwrap(), [u, v, 0.]);
        }
    }
    for t in [
        -f64::EPSILON,
        1. + 4. * f64::EPSILON,
        -f64::from_bits(1),
        f64::from_bits(1f64.to_bits() + 1),
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        assert!(c.eval(t).is_err());
        assert!(s.eval(t, 0.5).is_err());
        assert!(s.eval(0.5, t).is_err());
    }
}
