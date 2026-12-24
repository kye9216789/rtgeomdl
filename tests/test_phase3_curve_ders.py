import math

import numpy as np
import pytest
from geomdl import BSpline, NURBS
from scipy.interpolate import BSpline as ScipyBSpline

import rtgeomdl
from rtgeomdl import NurbsCurve


def test_bezier_and_power_basis_a1_1_to_a1_7():
    assert rtgeomdl.binomial(10, 3) == 120.0
    assert rtgeomdl.binomial(20, 10) == pytest.approx(184_756.0, rel=1e-12)
    assert rtgeomdl.binomial(5, 8) == 0.0

    coeffs = np.array([[1.0, -2.0], [3.0, 0.5], [-1.5, 4.0], [0.25, -1.0]], dtype=np.float64)
    for u in (-1.5, 0.0, 0.4, 1.0, 2.2):
        pt = rtgeomdl.horner1(coeffs, u)
        expected = sum(coeffs[i] * (u**i) for i in range(len(coeffs)))
        assert np.allclose(pt, expected, atol=1e-13, rtol=0.0)

    for n in (0, 1, 4, 18):
        for u in (0.0, 0.23, 0.5, 0.87, 1.0):
            all_b = rtgeomdl.all_bernstein(n, u)
            assert math.isclose(float(np.sum(all_b)), 1.0, rel_tol=0.0, abs_tol=1e-14)
            for i in range(n + 1):
                assert math.isclose(rtgeomdl.bernstein(i, n, u), float(all_b[i]), rel_tol=0.0, abs_tol=1e-14)
                assert math.isclose(
                    rtgeomdl.bernstein(i, n, u),
                    rtgeomdl.bernstein(n - i, n, 1.0 - u),
                    rel_tol=0.0, abs_tol=1e-14,
                )

    ctrlpts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 2.0, 0.5], [2.5, 1.5, -1.0], [4.0, 0.0, 2.0]],
        dtype=np.float64,
    )
    knots = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    crv = NurbsCurve(3, ctrlpts, knots)
    for u in np.linspace(0.0, 1.0, 11):
        p_a14 = rtgeomdl.point_on_bezier_curve(ctrlpts, float(u))
        p_a15 = rtgeomdl.de_casteljau1(ctrlpts, float(u))
        p_crv = crv.eval(float(u))
        assert np.allclose(p_a14, p_a15, atol=1e-14, rtol=0.0)
        assert np.allclose(p_a14, p_crv, atol=1e-14, rtol=0.0)

    surf_coeffs = np.zeros((3, 2, 2), dtype=np.float64)
    surf_coeffs[0, 0] = [1.0, 2.0]
    surf_coeffs[1, 0] = [2.0, -1.0]
    surf_coeffs[0, 1] = [0.5, 3.0]
    surf_coeffs[2, 1] = [-1.0, 0.25]
    for u, v in [(0.0, 0.0), (0.3, 0.7), (1.0, 0.5)]:
        got = rtgeomdl.horner2(surf_coeffs, u, v)
        exp = np.array(
            [
                1.0 + 2.0 * u + 0.5 * v - 1.0 * (u**2) * v,
                2.0 - 1.0 * u + 3.0 * v + 0.25 * (u**2) * v,
            ]
        )
        assert np.allclose(got, exp, atol=1e-13, rtol=0.0)

    with pytest.raises(ValueError, match="C-contiguous"):
        rtgeomdl.point_on_bezier_curve(np.asfortranarray(ctrlpts), 0.5)
    with pytest.raises(ValueError, match="C-contiguous"):
        rtgeomdl.de_casteljau2(np.asfortranarray(surf_coeffs), 0.5, 0.5)


def test_bspline_curve_ders_a3_2_a3_3_a3_4_parity_geomdl_and_scipy():
    ctrlpts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.6, 2.1, 0.3],
            [1.4, -0.8, 1.1],
            [2.9, 2.7, 1.9],
            [4.5, 0.4, 2.4],
            [6.0, -1.5, 3.2],
        ],
        dtype=np.float64,
    )
    knots = np.array([0.0, 0.0, 0.0, 0.0, 0.1, 0.65, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    p = 3
    n = len(ctrlpts) - 1

    rt = NurbsCurve(p, ctrlpts, knots)
    gd = BSpline.Curve()
    gd.degree = p
    gd.ctrlpts = ctrlpts.tolist()
    gd.knotvector = knots.tolist()
    sp = ScipyBSpline(knots, ctrlpts, p)

    pk = rt.deriv_ctrlpts(p)
    assert len(pk) == p + 1
    for k in range(1, p + 1):
        sp_dk = sp.derivative(k)
        assert np.allclose(pk[k], sp_dk.c[: n + 1 - k], atol=1e-11, rtol=1e-11)

    for k in range(p):
        hk = rt.derivative_curve(k)
        assert hk.degree == p - k
        sp_dk = sp.derivative(k)
        assert np.allclose(hk.knots, knots[k : len(knots) - k], rtol=0.0, atol=1e-15)
        u_test = np.linspace(0.0, 1.0, 25, dtype=np.float64)
        assert np.allclose(hk.eval_batch(u_test), sp_dk(u_test), atol=1e-10, rtol=1e-10)
    with pytest.raises(ValueError, match="derivative order"):
        rt.derivative_curve(p)

    order = 5
    for u in (0.0, 0.04, 0.1, 0.37, 0.65, 0.91, 1.0):
        d32 = rt.eval_ders(u, order)
        d34 = rt.eval_ders_via_cpts(u, order)
        gd_d = np.asarray(gd.derivatives(u, order=order), dtype=np.float64)
        assert d32.shape == (order + 1, 3)
        assert np.allclose(d32, gd_d, atol=1e-9, rtol=1e-10)
        assert np.allclose(d32, d34, atol=1e-10, rtol=1e-11)
        for k in range(p + 1):
            assert np.allclose(d32[k], sp.derivative(k)(u), atol=1e-10, rtol=1e-10)
        assert np.all(d32[p + 1 :] == 0.0)

    u_batch = np.linspace(0.0, 1.0, 600, dtype=np.float64)
    batch = rt.eval_ders_batch(u_batch, 3)
    assert batch.shape == (600, 4, 3)
    for k in range(4):
        assert np.allclose(batch[:, k, :], sp.derivative(k)(u_batch), atol=1e-10, rtol=1e-10)

    with pytest.raises(ValueError, match="overflows"):
        rt.eval_ders_batch(np.array([0.0, 0.5], dtype=np.float64), (1 << 63) - 1)


def test_rational_circle_a4_2_golden_geomdl_fd_curvature_and_arc_length():
    s = math.sqrt(2.0) / 2.0
    ctrlpts = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    weights = np.array([1.0, s, 1.0], dtype=np.float64)
    knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)

    rt = NurbsCurve(2, ctrlpts, knots, weights)
    gd = NURBS.Curve()
    gd.degree = 2
    gd.ctrlpts = ctrlpts.tolist()
    gd.weights = weights.tolist()
    gd.knotvector = knots.tolist()

    with pytest.raises(ValueError, match="rational"):
        rt.derivative_curve(1)

    for u in (0.0, 0.15, 0.3, 0.5, 0.78, 1.0):
        d_rt = rt.eval_ders(u, 4)
        d_a34 = rt.eval_ders_via_cpts(u, 4)
        d_gd = np.asarray(gd.derivatives(u, order=4), dtype=np.float64)
        assert np.allclose(d_rt, d_gd, atol=1e-10, rtol=1e-10)
        assert np.allclose(d_rt, d_a34, atol=1e-12, rtol=1e-12)
        assert np.linalg.norm(d_rt[3]) > 0.1
        assert np.linalg.norm(d_rt[4]) > 0.1

    u0, h = 0.37, 1e-5
    d_u0 = rt.eval_ders(u0, 2)
    fd_c1 = (rt.eval(u0 + h) - rt.eval(u0 - h)) / (2.0 * h)
    fd_c2 = (rt.eval(u0 + h) - 2.0 * rt.eval(u0) + rt.eval(u0 - h)) / (h * h)
    assert np.allclose(d_u0[1], fd_c1, rtol=1e-6, atol=1e-7)
    assert np.allclose(d_u0[2], fd_c2, rtol=1e-5, atol=1e-5)

    assert rt.curvature(0.3) == pytest.approx(1.0, abs=1e-12)
    assert np.linalg.norm(rt.tangent(0.3)) == pytest.approx(1.0, abs=1e-14)
    total_len = rt.arc_length(tol=1e-12)
    assert total_len == pytest.approx(math.pi / 2.0, abs=1e-12)

    for target_s in np.linspace(0.0, total_len, 9):
        u_s = rt.param_at_length(float(target_s), tol=1e-11)
        assert rt.arc_length(0.0, u_s, tol=1e-12) == pytest.approx(float(target_s), abs=1e-10)


def test_c0_interior_knot_left_right_and_arc_length_kink():
    ctrlpts = np.array(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [3.0, 1.0], [3.0, 2.0], [3.0, 3.0]],
        dtype=np.float64,
    )
    knots = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    rt = NurbsCurve(3, ctrlpts, knots)

    for side in ("left", "right"):
        np.testing.assert_array_equal(rt.eval_ders(0.5, 0, side=side)[0], [3.0, 0.0])

    tl = rt.tangent(0.5, side="left")
    tr = rt.tangent(0.5, side="right")
    assert np.allclose(tl, [1.0, 0.0], rtol=0.0, atol=1e-12)
    assert np.allclose(tr, [0.0, 1.0], rtol=0.0, atol=1e-12)

    assert rt.arc_length(tol=1e-12) == pytest.approx(6.0, abs=1e-11)
    u_corner = rt.param_at_length(3.0, tol=1e-11)
    assert u_corner == pytest.approx(0.5, abs=1e-10)

    u_kink_batch = np.array([0.5, 0.5], dtype=np.float64)
    assert np.allclose(rt.tangent_batch(u_kink_batch, side="left"), [[1.0, 0.0], [1.0, 0.0]], rtol=0.0, atol=1e-12)
    assert np.allclose(rt.tangent_batch(u_kink_batch, side="right"), [[0.0, 1.0], [0.0, 1.0]], rtol=0.0, atol=1e-12)

    rs_u, rs_pts = rt.resample_arc_length(7, tol=1e-11)
    assert rs_u.shape == (7,)
    assert rs_pts.shape == (7, 2)
    assert rs_u[3] == pytest.approx(0.5, abs=1e-10)
    assert np.allclose(rs_pts[3], [3.0, 0.0], rtol=0.0, atol=1e-10)


def test_phase3_batch_diff_geom_signed_curvature_resampling_and_edge_cases():
    s = math.sqrt(2.0) / 2.0
    ccw = NurbsCurve(
        2,
        np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
        np.array([1.0, s, 1.0], dtype=np.float64),
    )
    cw = NurbsCurve(
        2,
        np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
        np.array([1.0, s, 1.0], dtype=np.float64),
    )
    scaled = NurbsCurve(
        2,
        np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
        np.array([5.25, 5.25 * s, 5.25], dtype=np.float64),
    )

    assert np.linalg.norm(ccw.eval_ders(0.0, 1)[1]) != pytest.approx(
        np.linalg.norm(ccw.eval_ders(0.5, 1)[1]), abs=1e-2
    )
    assert np.allclose(ccw.eval_ders(0.3, 5), scaled.eval_ders(0.3, 5), atol=1e-11, rtol=1e-11)

    high_order = ccw.eval_ders(0.3, 18)
    assert high_order.shape == (19, 2)
    assert np.all(np.isfinite(high_order))

    u = np.linspace(0.0, 1.0, 1024, dtype=np.float64)
    tangents = ccw.tangent_batch(u)
    assert tangents.shape == (1024, 2)
    assert np.allclose(np.linalg.norm(tangents, axis=1), 1.0, rtol=0.0, atol=1e-13)
    pts = ccw.eval_batch(u)
    assert np.allclose(np.sum(pts * tangents, axis=1), 0.0, rtol=0.0, atol=1e-12)

    curv = ccw.curvature_batch(u)
    assert curv.shape == (1024,)
    assert np.allclose(curv, 1.0, rtol=0.0, atol=1e-11)

    assert ccw.signed_curvature_2d(0.3) == pytest.approx(1.0, abs=1e-12)
    assert cw.signed_curvature_2d(0.3) == pytest.approx(-1.0, abs=1e-12)
    assert np.allclose(ccw.signed_curvature_2d_batch(u), 1.0, rtol=0.0, atol=1e-11)
    assert np.allclose(cw.signed_curvature_2d_batch(u), -1.0, rtol=0.0, atol=1e-11)

    rs_u_only = ccw.arc_length_params(17, tol=1e-11)
    rs_u, rs_pts = ccw.resample_arc_length(17, tol=1e-11)
    assert np.allclose(rs_u_only, rs_u, atol=0.0, rtol=0.0)
    angles = np.linspace(0.0, math.pi / 2.0, 17)
    expected_pts = np.column_stack([np.cos(angles), np.sin(angles)])
    assert np.allclose(rs_pts, expected_pts, rtol=0.0, atol=1e-10)

    curve_3d = NurbsCurve(
        2,
        np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
    )
    with pytest.raises(ValueError, match="dimension"):
        curve_3d.signed_curvature_2d(0.5)
    with pytest.raises(ValueError, match="dimension"):
        curve_3d.signed_curvature_2d_batch(np.array([0.5], dtype=np.float64))

    cusp = NurbsCurve(
        2,
        np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
    )
    with pytest.raises(ValueError, match="tangent"):
        cusp.tangent(0.0)
    with pytest.raises(ValueError, match="tangent"):
        cusp.tangent_batch(np.array([0.5, 0.0], dtype=np.float64))
    with pytest.raises(ValueError, match="tangent"):
        cusp.curvature(0.0)
    with pytest.raises(ValueError, match="tangent"):
        cusp.curvature_batch(np.array([0.5, 0.0], dtype=np.float64))
    with pytest.raises(ValueError, match="tangent"):
        cusp.signed_curvature_2d(0.0)
    with pytest.raises(ValueError, match="tangent"):
        cusp.signed_curvature_2d_batch(np.array([0.5, 0.0], dtype=np.float64))

    with pytest.raises(ValueError, match="num_samples"):
        ccw.resample_arc_length(1)
    with pytest.raises(ValueError, match="C-contiguous"):
        ccw.tangent_batch(u[::2])
    with pytest.raises(ValueError, match="C-contiguous"):
        ccw.curvature_batch(u[::2])


@pytest.mark.parametrize("dim", [2, 3, 7])
@pytest.mark.parametrize("drift", [1., np.nextafter(1., 0.), np.nextafter(1., 2.)])
def test_slow_endpoint_curvature(dim, drift):
    step = 2.**-27
    cp = np.zeros((3, dim))
    cp[1, :2] = step
    cp[2, :2] = (1., drift)
    # det(C',C'') = 4 step (drift - 1). Reversing flips orientation.
    expected = 4 * step * (drift - 1) / (2 * math.sqrt(2) * step)**3
    for sign, u in [(1, 0.), (-1, 1.)]:
        c = NurbsCurve(2, cp[::sign].copy(), np.repeat([0., 1.], 3))
        for got in (c.curvature(u), c.curvature_batch(np.array([u]))[0]):
            assert got == pytest.approx(abs(expected), rel=2e-14, abs=0.)
        if dim == 2:
            for got in (c.signed_curvature_2d(u), c.signed_curvature_2d_batch(np.array([u]))[0]):
                assert got == pytest.approx(sign * expected, rel=2e-14, abs=0.)


@pytest.mark.parametrize("exp", [274, 649])
def test_curvature_preserves_transverse_acceleration(exp):
    cp = np.array([[0., 0.], [2.**-401, 0.], [2.**exp, 2.**-801]])
    c = NurbsCurve(2, cp, np.repeat([0., 1.], 3))
    assert c.curvature(0.) == pytest.approx(1., rel=1e-14)
    assert c.signed_curvature_2d(0.) == pytest.approx(1., rel=1e-14)


@pytest.mark.parametrize("size,width", [(-1000, 74), (-1000, 75), (1000, -30)])
def test_tangent_uses_both_coordinate_and_parameter_scale(size, width):
    h = 2.**width
    c = NurbsCurve(1, np.array([[0., 0.], [2.**size, 2.**(size-1)]]), np.repeat([0., h], 2))
    for got in (c.tangent(h/2), c.tangent_batch(np.array([h/2]))[0]):
        np.testing.assert_allclose(got, np.array([2., 1.])/np.sqrt(5), rtol=1e-15)


@pytest.mark.parametrize("dim", [2, 3, 7])
@pytest.mark.parametrize("y", [np.nextafter(3., 0.), 3., np.nextafter(3., 4.)])
def test_rational_endpoint_curvature_preserves_minor(dim, y):
    s = 2.**-27
    cp = np.zeros((3, dim))
    cp[:, :2] = [[0., 0.], [s, 3*s], [1., y]]
    w = np.array([3., 1., 2.])
    # At the start v=2/3 P1 and a=4/3 P2 plus a multiple of v.
    expected = 3 * (y - 3) / (s*s * 10**1.5)
    for sign, u in [(1, 0.), (-1, 1.)]:
        c = NurbsCurve(2, cp[::sign].copy(), np.repeat([0., 1.], 3),
                       weights=w[::sign].copy())
        for got in (c.curvature(u), c.curvature_batch(np.array([u]))[0]):
            assert got == pytest.approx(abs(expected), rel=2e-14, abs=0.)
        if dim == 2:
            for got in (c.signed_curvature_2d(u), c.signed_curvature_2d_batch(np.array([u]))[0]):
                assert got == pytest.approx(sign * expected, rel=2e-14, abs=0.)


@pytest.mark.parametrize("dim", [3, 7])
def test_curvature_projects_before_overflow(dim):
    cp = np.zeros((3, dim))
    cp[1, :2] = 2.**-513
    cp[2, :2] = [-.6, .6]
    c = NurbsCurve(2, cp, np.repeat([0., 1.], 3))
    expected = math.ldexp(.6 * math.sqrt(2), 1024)
    for got in (c.curvature(0.), c.curvature_batch(np.array([0.]))[0]):
        assert got == pytest.approx(expected, rel=2e-14)


@pytest.mark.parametrize("y", [np.nextafter(3., 0.), 3., np.nextafter(3., 4.)])
def test_rational_slow_interior_curvature(y):
    s = 2.**-27
    cp = np.array([[0., 0.], [s, 3*s], [1., y]])
    w = np.array([3., 1., 2.])
    # For rational quadratic Bernstein curves det(C', C'') =
    # 4*w0*w1*w2*det(P1-P0, P2-P0)/W(t)^3.
    t = np.array([2.**-53, 2.**-32, s, 4*s])
    W = 3*(1-t)**2 + 2*t*(1-t) + 2*t**2
    v = (6*(1-t)**2*s + 12*t*(1-t) + 4*t**2*(1-s)) / W**2
    expected = 24*s*(y-3) / W**3 / (v * math.sqrt(10))**3
    for sign in (1, -1):
        c = NurbsCurve(2, cp[::sign].copy(), np.repeat([0., 1.], 3),
                       weights=w[::sign].copy())
        u = t if sign == 1 else 1-t
        for got in (c.signed_curvature_2d_batch(u), [c.signed_curvature_2d(x) for x in u]):
            np.testing.assert_allclose(got, sign*expected, rtol=2e-14, atol=0.)


@pytest.mark.parametrize("op", ["curvature", "signed_curvature_2d"])
def test_linear_rational_curvature_extreme_weights(op):
    c = NurbsCurve(1, [[0., 0.], [1., 3.]], [0., 0., 1., 1.], weights=[3., 2.**-52])
    u = np.array([0., 2.**-26, .5, 1.])
    scalar = [getattr(c, op)(x) for x in u]
    batch = getattr(c, op + "_batch")(u)
    np.testing.assert_array_equal(scalar, np.zeros_like(u))
    np.testing.assert_array_equal(batch, np.zeros_like(u))


@pytest.mark.parametrize("op", ["curvature", "signed_curvature_2d"])
@pytest.mark.parametrize("batch_size", [0, 1, 2])
def test_linear_rational_curvature_validates_selected_span(op, batch_size):
    c = NurbsCurve(1, [[0., 0.], [0., 0.], [1., 3.]], [0., 0., .5, 1., 1.],
                   weights=[1., 3., 2.**-52])
    evaluate = getattr(c, op + ("_batch" if batch_size else ""))

    def sample(u):
        return np.full(batch_size, u) if batch_size else u

    np.testing.assert_array_equal(evaluate(sample(.5), side="right"), sample(0.))
    with pytest.raises(ValueError, match="tangent"):
        evaluate(sample(.5), side="left")
    with pytest.raises(ValueError, match="tangent"):
        evaluate(sample(.25))
    for invalid in (-1., np.nan):
        with pytest.raises(ValueError):
            evaluate(sample(invalid))
