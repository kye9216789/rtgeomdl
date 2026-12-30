import math

import numpy as np
import pytest
from geomdl import BSpline as GeomdlBSpline
from geomdl import NURBS as GeomdlNURBS
from geomdl import fitting as geomdl_fitting
from geomdl import helpers as geomdl_helpers
from geomdl import knotvector as geomdl_kv
from geomdl import operations as geomdl_ops

import rtgeomdl as rg
from rtgeomdl import compat


def test_exchange_public_exports():
    assert compat.exchange.__all__ == ["export_json", "import_json"]
    exports = {}
    exec("from rtgeomdl.compat.exchange import *", {}, exports)
    assert exports == {
        "export_json": compat.exchange.export_json,
        "import_json": compat.exchange.import_json,
    }


def test_exchange_rational_curve_round_trip(tmp_path):
    curve = compat.NURBS.Curve()
    curve.degree = 2
    curve.ctrlpts = [[0.0, 0.0], [1.0, 2.0], [3.0, 1.0], [4.0, 0.0]]
    curve.weights = [1.0, 0.5, 2.0, 1.0]
    curve.knotvector = [0.0, 0.0, 0.0, 0.375, 1.0, 1.0, 1.0]
    curve.delta = 0.125

    path = tmp_path / "curve.json"
    compat.exchange.export_json(curve, path)
    (restored,) = compat.exchange.import_json(path)

    assert isinstance(restored, compat.NURBS.Curve)
    assert restored.degree == curve.degree
    assert restored.delta == curve.delta
    np.testing.assert_array_equal(restored.knotvector, curve.knotvector)
    np.testing.assert_array_equal(restored.ctrlpts, curve.ctrlpts)
    np.testing.assert_array_equal(restored.weights, curve.weights)


def test_a6_1_a6_2_power_matrices_and_horner_parity():
    np.testing.assert_array_equal(rg.bezier_to_power_matrix(0), [[1.0]])
    np.testing.assert_array_equal(rg.power_to_bezier_matrix(0), [[1.0]])
    m3 = rg.bezier_to_power_matrix(3)
    expected_m3 = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [-3.0, 3.0, 0.0, 0.0],
            [3.0, -6.0, 3.0, 0.0],
            [-1.0, 3.0, -3.0, 1.0],
        ],
        dtype=np.float64,
    )
    assert np.allclose(m3, expected_m3, atol=1e-14, rtol=0)

    for p in range(0, 9):
        m = rg.bezier_to_power_matrix(p)
        minv = rg.power_to_bezier_matrix(p)
        assert np.allclose(m @ minv, np.eye(p + 1), atol=1e-12, rtol=0)
        assert np.allclose(minv[:, 0], 1.0, atol=1e-14, rtol=0)
        assert np.allclose(minv[p, :], 1.0, atol=1e-14, rtol=0)

    ctrlpts = np.array([[0.0, 1.0], [1.0, 3.0], [2.5, -1.0], [4.0, 2.0]], dtype=np.float64)
    coeffs = np.ascontiguousarray(m3 @ ctrlpts, dtype=np.float64)
    for u in [0.0, 0.2, 0.5, 0.85, 1.0]:
        assert np.allclose(rg.horner1(coeffs, u), rg.point_on_bezier_curve(ctrlpts, u), atol=1e-13, rtol=0)


def test_s6_6_bspline_piecewise_power_roundtrip_and_canonicalize():
    ctrlpts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 0.5],
            [2.5, 2.5, -0.3],
            [4.0, 1.0, 0.8],
            [5.5, 2.2, 0.1],
            [7.0, 0.0, -0.4],
        ],
        dtype=np.float64,
    )
    knots = np.array([0.0, 0.0, 0.0, 0.0, 0.35, 0.72, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    crv = rg.NurbsCurve(3, ctrlpts, knots)

    for local_domain in (True, False):
        segs = rg.bspline_to_piecewise_power(crv, local_domain=local_domain)
        assert len(segs) == 3
        assert "PowerBasisSegment" in repr(segs[0])
        for seg in segs:
            for u in np.linspace(seg.u_start, seg.u_end, 7):
                assert np.allclose(seg.eval(float(u)), crv.eval(float(u)), atol=1e-12, rtol=0)

        recovered = rg.piecewise_power_to_bspline(segs, remove_tol=1e-10)
        assert recovered.knots.shape == crv.knots.shape
        us = np.linspace(0.0, 1.0, 25)
        assert np.allclose(recovered.eval_batch(us), crv.eval_batch(us), atol=1e-10, rtol=0)

    circle = rg.make_nurbs_circle(
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        2.0,
        0.0,
        math.pi,
    )
    rat_segs = rg.bspline_to_piecewise_power(circle, local_domain=False)
    for seg in rat_segs:
        u_mid = 0.5 * (seg.u_start + seg.u_end)
        assert np.allclose(seg.eval(u_mid), circle.eval(u_mid), atol=1e-12, rtol=0)
    rec_circle = rg.piecewise_power_to_bspline(rat_segs, remove_tol=1e-10)
    us = np.linspace(0.0, 1.0, 25)
    assert np.allclose(rec_circle.eval_batch(us), circle.eval_batch(us), atol=1e-10, rtol=0)

    unclamped_cp = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 1.0], [3.0, 0.0], [4.0, 1.5]])
    unclamped_kv = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    unclamped_w = np.array([2.5, 3.0, 1.5, 4.0, 2.0])
    unclamped = rg.NurbsCurve(2, unclamped_cp, unclamped_kv, unclamped_w)
    canon = rg.canonicalize_curve_for_exchange(unclamped, knot_tol=1e-12)
    assert canon.is_clamped
    assert canon.domain == (0.0, 1.0)
    assert math.isclose(float(canon.weights[0]), 1.0, abs_tol=1e-15, rel_tol=0)
    u0, u1 = unclamped.domain
    t_vals = np.linspace(0.0, 1.0, 17)
    assert np.allclose(canon.eval_batch(t_vals), unclamped.eval_batch(u0 + t_vals * (u1 - u0)), atol=1e-11, rtol=0)


def test_ch11_curve_shape_modification_tools():
    ctrlpts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 0.5],
            [2.0, 3.0, -0.5],
            [3.5, 1.0, 1.0],
            [5.0, 2.0, 0.0],
            [6.0, 0.0, 0.5],
            [7.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    knots = np.array([0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    weights = np.array([1.0, 1.2, 0.8, 1.5, 0.9, 1.1, 1.0], dtype=np.float64)
    crv = rg.NurbsCurve(3, ctrlpts, knots, weights)

    u_bar = 0.5
    c0 = crv.eval(u_bar)
    target = c0 + np.array([0.25, -0.35, 0.15])
    moved = rg.reposition_point(crv, u_bar, 4, target)
    assert np.allclose(moved.eval(u_bar), target, atol=1e-12, rtol=0)
    assert np.allclose(moved.eval(0.05), crv.eval(0.05), atol=1e-15, rtol=0)

    alpha = 0.3
    mod_w = rg.modify_weight(crv, u_bar, 4, alpha)
    expected_w = (1.0 - alpha) * c0 + alpha * ctrlpts[4]
    assert np.allclose(mod_w.eval(u_bar), expected_w, atol=1e-12, rtol=0)
    with pytest.raises(rg.DomainError):
        rg.modify_weight(crv, u_bar, 3, 1.0)
    with pytest.raises(rg.DomainError):
        rg.modify_weight(crv, u_bar, 3, -10.0)

    beta = 0.06
    mod_2w = rg.modify_two_weights(crv, u_bar, 3, beta)
    expected_2w = c0 + beta * (ctrlpts[3] - ctrlpts[4])
    assert np.allclose(mod_2w.eval(u_bar), expected_2w, atol=1e-12, rtol=0)

    p1 = crv.eval(0.3) + np.array([0.1, 0.2, -0.05])
    d2 = crv.eval_ders(0.7, 1)[1] + np.array([0.15, -0.1, 0.05])
    mod_c = rg.constrained_modify(
        crv,
        point_constraints=[(0.3, p1)],
        deriv_constraints=[(0.7, d2)],
    )
    assert np.allclose(mod_c.eval(0.3), p1, atol=1e-12, rtol=0)
    assert np.allclose(mod_c.eval_ders(0.7, 1)[1], d2, atol=1e-12, rtol=0)

    with pytest.raises(rg.SingularSystemError):
        rg.constrained_modify(
            crv,
            point_constraints=[(0.5, np.array([1.0, 2.0, 3.0])), (0.5, np.array([4.0, 5.0, 6.0]))],
        )


def test_geomdl_compat_layer_parity():
    pts_bs = [[0.0, 0.0, 0.0], [1.0, 2.0, 0.5], [2.5, 1.5, -0.5], [4.0, 0.0, 1.0], [5.0, 2.0, 0.0]]
    kv_bs = compat.knotvector.generate(3, len(pts_bs))
    assert np.allclose(kv_bs, geomdl_kv.generate(3, len(pts_bs)), atol=1e-14, rtol=0)
    assert compat.knotvector.check(3, kv_bs, len(pts_bs))

    c_rt = compat.BSpline.Curve()
    c_rt.degree = 3
    c_rt.ctrlpts = pts_bs
    c_rt.knotvector = kv_bs
    c_rt.sample_size = 21

    c_g = GeomdlBSpline.Curve()
    c_g.degree = 3
    c_g.ctrlpts = pts_bs
    c_g.knotvector = kv_bs
    c_g.sample_size = 21

    assert np.allclose(c_rt.evalpts, c_g.evalpts, atol=1e-12, rtol=0)
    assert np.allclose(c_rt.evaluate_single(0.37), c_g.evaluate_single(0.37), atol=1e-12, rtol=0)
    assert np.allclose(c_rt.derivatives(0.42, order=2), c_g.derivatives(0.42, order=2), atol=1e-10, rtol=0)
    assert np.allclose(c_rt.bbox, c_g.bbox, atol=1e-12, rtol=0)
    t_rt = compat.operations.tangent(c_rt, 0.42, normalize=True)
    t_g = geomdl_ops.tangent(c_g, 0.42, normalize=True)
    assert np.allclose(t_rt[0], t_g[0], atol=1e-12, rtol=0)
    assert np.allclose(t_rt[1], t_g[1], atol=1e-10, rtol=0)

    w_q = math.sqrt(0.5)
    n_rt = compat.NURBS.Curve()
    n_rt.degree = 2
    n_rt.ctrlptsw = [[1.0, 0.0, 1.0], [w_q, w_q, w_q], [0.0, 1.0, 1.0]]
    n_rt.knotvector = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]

    n_g = GeomdlNURBS.Curve()
    n_g.degree = 2
    n_g.ctrlptsw = [[1.0, 0.0, 1.0], [w_q, w_q, w_q], [0.0, 1.0, 1.0]]
    n_g.knotvector = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]

    us = [0.0, 0.25, 0.5, 0.75, 1.0]
    assert np.allclose(n_rt.evaluate_list(us), n_g.evaluate_list(us), atol=1e-12, rtol=0)
    assert np.allclose(n_rt.weights, [1.0, w_q, 1.0], atol=1e-14, rtol=0)
    assert math.isclose(compat.operations.length_curve(n_rt), math.pi / 2.0, abs_tol=1e-9, rel_tol=0)

    ins_rt = compat.operations.insert_knot(n_rt, 0.5, num=1)
    ins_g = geomdl_ops.insert_knot(n_g, [0.5], [1])
    assert np.allclose(ins_rt.evaluate_list(us), ins_g.evaluate_list(us), atol=1e-12, rtol=0)
    rem_rt = compat.operations.remove_knot(ins_rt, 0.5, num=1, tol=1e-10)
    assert len(rem_rt.ctrlpts) == 3
    assert np.allclose(rem_rt.evaluate_list(us), n_rt.evaluate_list(us), atol=1e-10, rtol=0)

    left_rt, right_rt = compat.operations.split_curve(c_rt, 0.4)
    left_g, right_g = geomdl_ops.split_curve(c_g, 0.4)
    assert np.allclose(left_rt.evaluate_single(0.2), left_g.evaluate_single(0.2), atol=1e-12, rtol=0)
    assert np.allclose(right_rt.evaluate_single(0.7), right_g.evaluate_single(0.7), atol=1e-12, rtol=0)

    dec_rt = compat.operations.decompose_curve(c_rt)
    dec_g = geomdl_ops.decompose_curve(c_g)
    assert len(dec_rt) == len(dec_g)

    elev_rt = compat.operations.elevate_degree(n_rt, t=1)
    assert elev_rt.degree == 3
    assert np.allclose(elev_rt.evaluate_list(us), n_rt.evaluate_list(us), atol=1e-12, rtol=0)
    red_rt = compat.operations.reduce_degree(elev_rt, tol=1e-9)
    assert red_rt.degree == 2
    assert np.allclose(red_rt.evaluate_list(us), n_rt.evaluate_list(us), atol=1e-9, rtol=0)

    span_rt = compat.helpers.find_span_binsearch(3, kv_bs, len(pts_bs), 0.42)
    span_g = geomdl_helpers.find_span_binsearch(3, kv_bs, len(pts_bs), 0.42)
    assert span_rt == span_g
    assert np.allclose(
        compat.helpers.basis_function(3, kv_bs, span_rt, 0.42),
        geomdl_helpers.basis_function(3, kv_bs, span_g, 0.42),
        atol=1e-14, rtol=0,
    )
    assert np.allclose(
        compat.helpers.basis_function_ders(3, kv_bs, span_rt, 0.42, 2),
        geomdl_helpers.basis_function_ders(3, kv_bs, span_g, 0.42, 2),
        atol=1e-12, rtol=0,
    )

    interp_rt = compat.fitting.interpolate_curve(pts_bs, 3, centripetal=True)
    interp_g = geomdl_fitting.interpolate_curve(pts_bs, 3, centripetal=True)
    assert np.allclose(interp_rt.evaluate_list(us), interp_g.evaluate_list(us), atol=1e-10, rtol=0)

    approx_pts = [[t, math.sin(t), math.cos(0.5 * t)] for t in np.linspace(0.0, 4.0, 25)]
    approx_rt = compat.fitting.approximate_curve(approx_pts, 3, ctrlpts_size=8, centripetal=True)
    approx_g = geomdl_fitting.approximate_curve(approx_pts, 3, ctrlpts_size=8, centripetal=True)
    assert np.allclose(approx_rt.evaluate_list(us), approx_g.evaluate_list(us), atol=1e-9, rtol=0)
