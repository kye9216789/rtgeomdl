from __future__ import annotations

import json
import math
import threading
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import rtgeomdl as rg
from rtgeomdl.compat import BSpline, exchange as compat_exchange, knotvector as compat_kv


def test_part1_c_minus_1_elevate_and_degree_reduce_preserve_jump() -> None:
    knots = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    pts = np.array([[float(i), float((i % 2) * 3), 0.5 * i] for i in range(8)], dtype=np.float64)
    crv = rg.NurbsCurve(3, pts, knots)
    el = crv.elevate_degree(1)
    assert int(np.sum(np.isclose(el.knots, 0.5, rtol=0.0, atol=1e-15))) == 5
    np.testing.assert_allclose(el.eval(0.5), crv.eval(0.5), equal_nan=False, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        el.eval_ders(0.5, 0, side="left")[0],
        crv.eval_ders(0.5, 0, side="left")[0], equal_nan=False,
        rtol=0.0, atol=1e-12,
    )
    us = np.array([0.0, 0.25, 0.49, 0.5, 0.51, 0.75, 1.0], dtype=np.float64)
    np.testing.assert_allclose(el.eval_batch(us), crv.eval_batch(us), equal_nan=False, rtol=0.0, atol=1e-12)

    c_left = rg.NurbsCurve(
        2,
        np.array([[0.0, 0.0, 0.0], [0.5, 1.0, 0.0], [1.0, 0.0, 0.0]]),
        np.array([0.0, 0.0, 0.0, 0.5, 0.5, 0.5]),
    ).elevate_degree(1)
    c_right = rg.NurbsCurve(
        2,
        np.array([[1.0, 5.0, 0.0], [1.5, 6.0, 0.0], [2.0, 5.0, 0.0]]),
        np.array([0.5, 0.5, 0.5, 1.0, 1.0, 1.0]),
    ).elevate_degree(1)
    cj = rg.NurbsCurve(3, np.ascontiguousarray(np.vstack([c_left.ctrlpts, c_right.ctrlpts])), knots)
    dr, rep = cj.degree_reduce(1e-6)
    assert rep <= 1e-6
    assert int(np.sum(np.isclose(dr.knots, 0.5, rtol=0.0, atol=1e-15))) == 3
    np.testing.assert_allclose(dr.eval(0.5), cj.eval(0.5), equal_nan=False, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        dr.eval_ders(0.5, 0, side="left")[0],
        cj.eval_ders(0.5, 0, side="left")[0], equal_nan=False,
        rtol=0.0, atol=1e-12,
    )

    s_cp = np.zeros((8, 2, 3), dtype=np.float64)
    for i in range(8):
        s_cp[i, 0] = pts[i]
        s_cp[i, 1] = pts[i] + np.array([0.0, 0.0, 1.0])
    srf = rg.NurbsSurface(3, 1, s_cp, knots, np.array([0.0, 0.0, 1.0, 1.0]))
    s_el = srf.elevate_degree_u(1)
    np.testing.assert_allclose(s_el.eval(0.5, 0.5), srf.eval(0.5, 0.5), equal_nan=False, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        s_el.eval_ders(0.5, 0.5, 0, side_u="left")[0, 0],
        srf.eval_ders(0.5, 0.5, 0, side_u="left")[0, 0], equal_nan=False,
        rtol=0.0, atol=1e-12,
    )


def test_part1_extreme_knot_spans_subnormal_and_infinite_width() -> None:
    pts5 = np.array(
        [[0.0, 0.0, 0.0], [1.0, 2.0, 0.5], [2.0, -1.0, 1.0], [3.0, 1.5, -0.5], [4.0, 0.0, 0.2]],
        dtype=np.float64,
    )
    knots_inf = np.array(
        [-1.5e308, -1.5e308, -1.5e308, -1.5e308, -1e308, 1e308, 1e308, 1e308, 1e308],
        dtype=np.float64,
    )
    crv_inf = rg.NurbsCurve(3, pts5, knots_inf)
    us_inf = np.array([-1.25e308, -1e308, -0.5e308, 0.0, 0.5e308, 1e308], dtype=np.float64)
    batch_inf = crv_inf.eval_batch(us_inf)
    scalar_inf = np.array([crv_inf.eval(float(u)) for u in us_inf])
    assert np.all(np.isfinite(batch_inf))
    np.testing.assert_allclose(batch_inf, scalar_inf, equal_nan=False, rtol=0.0, atol=1e-12)
    al_inf = crv_inf.arc_length(-1.5e308, 1e308, 1e-10)
    assert math.isfinite(al_inf) and al_inf > 4.0

    pts4 = pts5[:4]
    ks_sym = np.array([-1e308] * 4 + [1e308] * 4, dtype=np.float64)
    crv_sym = rg.NurbsCurve(3, pts4, ks_sym)
    np.testing.assert_allclose(crv_sym.eval(0.0), [1.5, 0.5625, 0.5], equal_nan=False, rtol=0.0, atol=1e-12)
    al_sym = crv_sym.arc_length(-1e308, 1e308, 1e-10)
    al_unit = rg.NurbsCurve(3, pts4, np.array([0.0] * 4 + [1.0] * 4)).arc_length(0.0, 1.0, 1e-10)
    assert abs(al_sym - al_unit) < 1e-9

    ks_sub = np.array([0.0, 0.0, 0.0, 0.0, 1e-310, 1e-310, 1e-310, 1e-310], dtype=np.float64)
    crv_sub = rg.NurbsCurve(3, pts4, ks_sub)
    np.testing.assert_allclose(rg.basis_funs(3, 5e-311, 3, ks_sub), [0.125, 0.375, 0.375, 0.125], equal_nan=False, rtol=0.0, atol=1e-13)
    assert abs(rg.one_basis_fun(3, ks_sub, 1, 5e-311) - 0.375) < 1e-13
    us_sub = np.array([0.0, 2.5e-311, 5e-311, 7.5e-311, 1e-310], dtype=np.float64)
    np.testing.assert_allclose(crv_sub.eval(5e-311), [1.5, 0.5625, 0.5], equal_nan=False, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(crv_sub.eval_batch(us_sub)[2], [1.5, 0.5625, 0.5], equal_nan=False, rtol=0.0, atol=1e-12)
    al_sub = crv_sub.arc_length(0.0, 1e-310, 1e-10)
    assert abs(al_sub - al_unit) < 1e-9

    s_cp = np.zeros((4, 2, 3), dtype=np.float64)
    for i in range(4):
        s_cp[i, 0] = pts4[i]
        s_cp[i, 1] = pts4[i] + np.array([0.0, 0.0, 1.0])
    srf_sub = rg.NurbsSurface(3, 1, s_cp, ks_sub, np.array([0.0, 0.0, 1.0, 1.0]))
    assert np.all(np.isfinite(srf_sub.eval(5e-311, 0.5)))
    assert np.all(np.isfinite(srf_sub.eval_grid(us_sub, np.array([0.0, 0.5, 1.0]))))


def test_part1_subnormal_and_overflowing_weights_and_high_degree_p32() -> None:
    pts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 2.0, 0.5], [2.0, 0.0, 1.0], [3.0, 1.5, -0.5], [4.0, 0.5, 0.2]],
        dtype=np.float64,
    )
    ks = np.array([0.0, 0.0, 0.0, 0.0, 0.4, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    w_base = np.array([1.0, 2.0, 1.5, 3.0, 1.0], dtype=np.float64)
    ref = rg.NurbsCurve(3, pts, ks, w_base)
    us = np.linspace(0.0, 1.0, 25, dtype=np.float64)
    ref_ev = ref.eval_batch(us)
    for w_scale in (1e-315, 1e-310, 1e307):
        weights = w_base * w_scale
        crv = rg.NurbsCurve(3, pts, ks, weights)
        # Scaling can round subnormal input weights before the constructor
        # sees them. An exact power-of-two lift preserves the stored ratios.
        _, exponent = np.frexp(weights.max())
        normalized = rg.NurbsCurve(3, pts, ks, np.ldexp(weights, -exponent))
        ref_mid = normalized.eval(0.5)
        ref_batch = normalized.eval_batch(us)
        ref_d2 = normalized.eval_ders(0.5, 2)
        ref_al = normalized.arc_length(0.0, 1.0, 1e-10)
        abs_options = {"rtol": 0.0, "equal_nan": False}
        np.testing.assert_allclose(crv.eval(0.5), ref_mid, atol=1e-11, **abs_options)
        np.testing.assert_allclose(crv.eval_batch(us), ref_batch, atol=1e-11, **abs_options)
        np.testing.assert_allclose(crv.eval_ders(0.5, 2), ref_d2, atol=1e-10, **abs_options)
        np.testing.assert_allclose(crv.eval_ders_via_cpts(0.5, 2), ref_d2, atol=1e-10, **abs_options)
        assert abs(crv.arc_length(0.0, 1.0, 1e-10) - ref_al) < 1e-8
        b_data, b_idx, b_ptr, b_sh = crv.basis_matrix_csr(np.array([0.5]), 0, True)
        assert np.all(np.isfinite(b_data))
        np.testing.assert_allclose(
            (csr_matrix((b_data, b_idx, b_ptr), shape=b_sh) @ pts)[0],
            ref_mid, atol=1e-11, **abs_options,
        )
        ins = crv.insert_knot(0.25, 1)
        normalized_ins = normalized.insert_knot(0.25, 1)
        # Check the new weights against the representable rounded result,
        # allowing one ULP for the internal normalization and conversion.
        ref_weights = np.ldexp(normalized_ins.weights, exponent)
        assert ins.weights.shape == ref_weights.shape
        assert np.all(np.abs(ins.weights - ref_weights) <= np.spacing(ref_weights))
        np.testing.assert_allclose(ins.ctrlpts, normalized_ins.ctrlpts, atol=1e-11, **abs_options)
        # Isolate rounding of the returned weights from geometric drift.
        quantized_ref = rg.NurbsCurve(
            3, normalized_ins.ctrlpts, normalized_ins.knots, np.ldexp(ins.weights, -exponent)
        )
        np.testing.assert_allclose(
            ins.eval_batch(us), quantized_ref.eval_batch(us), atol=1e-11, **abs_options
        )
        np.testing.assert_allclose(
            normalized_ins.eval_batch(us), ref_batch, atol=1e-11, **abs_options
        )

    c_prod = rg.NurbsCurve(3, pts * 1e110, ks, w_base * 1e200)
    np.testing.assert_allclose(c_prod.eval(0.5) * 1e-110, ref.eval(0.5), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(c_prod.eval_batch(us) * 1e-110, ref_ev, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(c_prod.insert_knot(0.25, 1).eval(0.5) * 1e-110, ref.eval(0.5), rtol=1e-11)
    np.testing.assert_allclose(c_prod.elevate_degree(1).eval(0.5) * 1e-110, ref.eval(0.5), rtol=1e-11)

    p = 32
    pts32 = np.array([[float(i), math.sin(i * 0.7), math.cos(i * 0.5)] for i in range(p + 3)], dtype=np.float64)
    ws32 = np.array([1.0 + 0.5 * ((i % 3) + 1) for i in range(p + 3)], dtype=np.float64)
    kv32 = np.concatenate([np.zeros(p + 1), np.linspace(0.0, 1.0, 4)[1:-1], np.ones(p + 1)])
    us32 = np.linspace(0.0, 1.0, 41, dtype=np.float64)
    cb32 = rg.NurbsCurve(p, pts32 * 1e300, kv32)
    assert np.all(np.isfinite(cb32.eval_batch(us32)))
    np.testing.assert_allclose(cb32.eval_batch(us32)[20], cb32.eval(0.5), rtol=1e-12)
    cr32 = rg.NurbsCurve(p, pts32, kv32, ws32 * 1e300)
    assert np.all(np.isfinite(cr32.eval_batch(us32)))
    np.testing.assert_allclose(cr32.eval_batch(us32)[20], cr32.eval(0.5), rtol=1e-12)
    cr32_el = rg.NurbsCurve(p, pts32, kv32, ws32).elevate_degree(1)
    assert np.all(np.isfinite(cr32_el.ctrlpts))
    np.testing.assert_allclose(
        cr32_el.eval_batch(us32),
        rg.NurbsCurve(p, pts32, kv32, ws32).eval_batch(us32), equal_nan=False,
        rtol=0.0, atol=1e-5,
    )


def test_part1_projective_ops_scales_exchange_modify_and_tessellate() -> None:
    crv = rg.NurbsCurve(2, np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]), np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]))
    h_mat = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1e-190, 0.0, 1e-200]], dtype=np.float64)
    tp = crv.transform_projective(h_mat)
    assert tp.is_rational
    w_mid = 1e-190 + 1e-200
    np.testing.assert_allclose(tp.eval(0.5), [1.0 / w_mid, 0.5 / w_mid], rtol=1e-12)

    pts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 2.0, 0.5], [2.0, -0.5, 1.0], [3.0, 1.5, -0.5], [4.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    ks = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    ref3 = rg.NurbsCurve(3, pts, ks)
    ref2 = rg.NurbsCurve(3, np.ascontiguousarray(pts[:, :2]), ks)
    al_ref = ref3.arc_length(0.0, 1.0, 1e-11)
    sc_ref = ref2.signed_curvature_2d(0.35)
    t_ref = ref3.tangent(0.35)
    for sc in (1e-160, 1e-150, 1e150, 1e160):
        c3 = rg.NurbsCurve(3, pts * sc, ks)
        c2 = rg.NurbsCurve(3, pts[:, :2] * sc, ks)
        al = c3.arc_length(0.0, 1.0, 1e-10 * sc)
        assert math.isfinite(al) and abs(al - al_ref * sc) / (al_ref * sc) < 1e-8
        scv = c2.signed_curvature_2d(0.35)
        assert math.isfinite(scv) and abs(scv - sc_ref / sc) / abs(sc_ref / sc) < 1e-10
        np.testing.assert_allclose(c3.tangent(0.35), t_ref, equal_nan=False, rtol=0.0, atol=1e-12)

    pts4 = np.array([[float(i), math.sin(i), 0.0] for i in range(5)], dtype=np.float64)
    c_tiny_pow = rg.NurbsCurve(4, pts4, np.array([0.0] * 5 + [1e-100] * 5))
    with pytest.raises(rg.NurbsError):
        rg.bspline_to_piecewise_power(c_tiny_pow, False)
    segs_loc = rg.bspline_to_piecewise_power(c_tiny_pow, True)
    assert np.all(np.isfinite(segs_loc[0].coeffs))

    ca = rg.NurbsCurve(1, np.array([[0.0, 0.0, 0.0], [1e-15, 0.0, 0.0]]), np.array([0.0, 0.0, 1.0, 1.0]))
    cb = rg.NurbsCurve(1, np.array([[5e-12, 5e-12, 5e-12], [6e-12, 5e-12, 5e-12]]), np.array([1.0, 1.0, 2.0, 2.0]))
    with pytest.raises(rg.NurbsError):
        rg.piecewise_power_to_bspline([rg.bspline_to_piecewise_power(ca, True)[0], rg.bspline_to_piecewise_power(cb, True)[0]], 1e-15)

    pts20 = pts * 1e20
    ws_tiny = np.array([1e-300, 1.5e-300, 1e-300, 2e-300, 1e-300], dtype=np.float64)
    ins = rg.NurbsCurve(3, pts20, ks, ws_tiny).insert_knot(0.25, 1)
    p_mod_in = ins.ctrlpts.copy()
    p_mod_in[2] += 1e10
    _, n_tiny_in = rg.NurbsCurve(3, p_mod_in, ins.knots, ins.weights).remove_knot(0.25, 1, 1e12)
    _, n_unit_in = rg.NurbsCurve(3, p_mod_in, ins.knots, ins.weights * 1e300).remove_knot(0.25, 1, 1e12)
    assert n_tiny_in == n_unit_in == 1
    p_mod_out = ins.ctrlpts.copy()
    p_mod_out[2] += 1e14
    _, n_tiny = rg.NurbsCurve(3, p_mod_out, ins.knots, ins.weights).remove_knot(0.25, 1, 1e12)
    _, n_unit = rg.NurbsCurve(3, p_mod_out, ins.knots, ins.weights * 1e300).remove_knot(0.25, 1, 1e12)
    assert n_tiny == n_unit == 0

    ks_nr = np.array([0.0, 0.0, 0.0, 0.0, 1e-15, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    c_nr = rg.NurbsCurve(3, pts, ks_nr)
    u_nr = math.nextafter(1e-15, -math.inf)
    d_sc = c_nr.eval_ders(u_nr, 3)[2]
    d_bt = c_nr.eval_ders_batch(np.array([0.0, u_nr, 1e-15, 0.5, 1.0]), 3)[1, 2]
    np.testing.assert_allclose(d_bt, d_sc, rtol=1e-11)

    for w_sc in (1e-200, 1.0, 1e200):
        cm = rg.NurbsCurve(3, pts, ks, np.array([1.0, 2.0, 0.5, 3.0, 1.5]) * w_sc)
        tgt_d = cm.eval_ders(0.5, 1)[1] + np.array([0.1, 0.0, 0.0])
        res_m = rg.constrained_modify(cm, deriv_constraints=[(0.5, tgt_d)])
        np.testing.assert_allclose(res_m.eval_ders(0.5, 1)[1], tgt_d, equal_nan=False, rtol=0.0, atol=1e-10)

    c_wr = rg.NurbsCurve(3, pts, ks, np.array([1e-200, 1.0, 1e200, 1.0, 1e-200]))
    can = rg.canonicalize_curve_for_exchange(c_wr, 1e-12)
    assert np.all(np.isfinite(can.weights))

    ks_hi = np.array([1e308] * 4 + [1.25e308] + [1.5e308] * 4, dtype=np.float64)
    rev_hi = rg.NurbsCurve(3, pts, ks_hi).reverse()
    assert np.all(np.isfinite(rev_hi.knots))
    np.testing.assert_allclose(rev_hi.knots[4], 1.25e308, rtol=1e-14)

    for a, b, mid in ((0.0, 1e-310, 5e-311), (-1e308, 1e308, 0.0)):
        ce = rg.NurbsCurve(3, pts, np.array([a] * 4 + [mid] + [b] * 4))
        comp = rg.make_compatible([ce, ce], 1e-12)
        assert np.all(np.isfinite(comp[0].knots))
        assert np.all(np.isfinite(rg.canonicalize_curve_for_exchange(ce, 1e-12).knots))

    spts = np.zeros((4, 2, 3), dtype=np.float64)
    for i in range(4):
        spts[i, 0] = [float(i), 0.0, math.sin(i)]
        spts[i, 1] = [float(i), 1.0, math.sin(i)]
    for a, b in ((-1e308, 1e308), (1e308, 1.5e308)):
        s_ex = rg.NurbsSurface(3, 1, spts, np.array([a] * 4 + [b] * 4), np.array([0.0, 0.0, 1.0, 1.0]))
        mesh = s_ex.tessellate_adaptive(0.1, 2)
        assert mesh.num_faces > 0 and np.all(np.isfinite(mesh.vertices))

    p30 = 30
    pts30 = np.array([[float(i), math.sin(i), 0.0] for i in range(p30 + 1)], dtype=np.float64)
    c30 = rg.NurbsCurve(p30, pts30, np.array([0.0] * (p30 + 1) + [1.0] * (p30 + 1)))
    mob = c30.reparameterize_mobius(1.0, 0.0, 1.0 - 1e-12, 1.0)
    assert np.all(np.isfinite(mob.weights))

    pts8 = np.array([[float(i), 1.0, 0.0] for i in range(8)], dtype=np.float64)
    k_nano = np.array([0.0, 0.0, 0.0, 0.0, 0.2e-15, 0.4e-15, 0.6e-15, 0.8e-15, 1e-15, 1e-15, 1e-15, 1e-15])
    flat_n = rg.flatten_curve_to_plane(
        rg.NurbsCurve(3, pts8, k_nano), 0.4e-15, 0.6e-15, np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), False
    )
    assert flat_n.ctrlpts[0, 1] == 1.0 and flat_n.ctrlpts[-1, 1] == 1.0
    for d_sc in (1e-16, 1e160):
        w_out = rg.warp_curve(
            rg.NurbsCurve(3, pts[:4], np.array([0.0] * 4 + [1.0] * 4)),
            0.2,
            0.8,
            np.array([0.0, d_sc, 0.0]),
            1.0,
            2,
        )
        assert np.all(np.isfinite(w_out.ctrlpts))

    uc_nr = c_nr.unclamp()
    assert float(np.linalg.norm(uc_nr.eval(0.5) - c_nr.eval(0.5))) < 1e-10
    ao, bo = 1e12, 1e12 + 1e-3
    cw = rg.NurbsCurve(3, np.array([[0.0, 0.0, 0.0], [0.2, 1.0, 0.0], [0.8, -1.0, 0.0], [1.0, 0.0, 0.0]]), np.array([ao] * 4 + [bo] * 4))
    assert abs(cw.unclamp().arc_length(ao, bo, 1e-11) - cw.arc_length(ao, bo, 1e-11)) < 1e-8

    ak = rg.average_knots(3, np.array([1e308, 1.1e308, 1.2e308, 1.3e308, 1.4e308]))
    gr = rg.greville_abscissae(3, np.array([1e308] * 4 + [1.2e308] + [1.4e308] * 4))
    assert np.all(np.isfinite(ak)) and np.all(np.isfinite(gr))

    c_dom_tiny = rg.NurbsCurve(3, pts, ks * 1e-20)
    u_half = c_dom_tiny.param_at_length(0.5 * al_ref, 1e-9)
    assert abs(c_dom_tiny.arc_length(0.0, u_half, 1e-11) - 0.5 * al_ref) < 1e-7

    c_re = rg.NurbsCurve(3, pts, ks * 1e-200).reparameterize_linear(0.0, 1e200)
    assert np.all(np.isfinite(c_re.knots))
    c_off = rg.NurbsCurve(3, pts + 1e12, ks, np.array([1.0, 2.0, 0.5, 3.0, 1.5]))
    ins_off = c_off.insert_knot(0.25, 1)
    us_off = np.linspace(0.0, 1.0, 21, dtype=np.float64)
    assert float(np.max(np.abs(ins_off.eval_batch(us_off) - c_off.eval_batch(us_off)))) < 1e-2


def test_part2_projection_conics_and_surface_construction_extremes() -> None:
    ctrl_j = np.array([[0.0, 0.0], [0.5, 1.0], [1.0, 0.0], [1.0, 5.0], [1.5, 6.0], [2.0, 5.0]], dtype=np.float64)
    knots_j = np.array([0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
    cj = rg.NurbsCurve(2, ctrl_j, knots_j)
    pj = cj.project_point(np.array([1.0, 0.0]))
    assert pj.converged and abs(pj.u - 0.5) < 1e-12 and pj.distance < 1e-12
    np.testing.assert_allclose(pj.point, [1.0, 0.0], equal_nan=False, rtol=0.0, atol=1e-12)

    for s in (1e-300, 1e-165, 1e-13, 1e160, 1e307):
        cl = rg.NurbsCurve(1, np.array([[0.0, 0.0], [s, 0.0]]), np.array([0.0, 0.0, 1.0, 1.0]))
        pr = cl.project_point(np.array([0.37 * s, 0.25 * s]))
        assert pr.converged and abs(pr.u - 0.37) < 1e-11
        assert math.isfinite(pr.distance) and abs(pr.distance - 0.25 * s) <= 1e-11 * s

        sp = rg.NurbsSurface(
            1,
            1,
            np.array([[[0.0, 0.0, 0.0], [0.0, s, 0.0]], [[s, 0.0, 0.0], [s, s, 0.0]]]),
            np.array([0.0, 0.0, 1.0, 1.0]),
            np.array([0.0, 0.0, 1.0, 1.0]),
        )
        sr = sp.project_point(np.array([0.37 * s, 0.63 * s, 0.25 * s]))
        assert sr.converged and abs(sr.u - 0.37) < 1e-10 and abs(sr.v - 0.63) < 1e-10
        assert math.isfinite(sr.distance) and abs(sr.distance - 0.25 * s) <= 1e-10 * s

    s_aniso = rg.NurbsSurface(
        1,
        1,
        np.array([[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1e9, 0.0, 0.0], [1e9, 1.0, 0.0]]]),
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.array([0.0, 0.0, 1.0, 1.0]),
    )
    ra = s_aniso.project_point(np.array([0.37e9, 0.63, 0.1]))
    assert ra.converged and abs(ra.u - 0.37) < 1e-10 and abs(ra.v - 0.63) < 1e-10

    s_aniso12 = rg.NurbsSurface(
        1,
        1,
        np.array([[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1e12, 0.0, 0.0], [1e12, 1.0, 0.0]]]),
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.array([0.0, 0.0, 1.0, 1.0]),
    )
    inv12 = s_aniso12.invert_tangent(0.5, 0.5, np.array([2e12, 3.0, 0.0]))
    assert abs(inv12.du - 2.0) < 1e-10 and abs(inv12.dv - 3.0) < 1e-10

    for sc in (1e-16, 1e160, 1e200):
        pl = rg.NurbsSurface(
            1,
            1,
            np.array([[[0.0, 0.0, 0.0], [0.0, sc, 0.0]], [[sc, 0.0, 0.0], [sc, sc, 0.0]]]),
            np.array([0.0, 0.0, 1.0, 1.0]),
            np.array([0.0, 0.0, 1.0, 1.0]),
        )
        inv = pl.invert_tangent(0.5, 0.5, np.array([sc, -2.0 * sc, 0.0]))
        assert math.isfinite(inv.du) and math.isfinite(inv.dv) and math.isfinite(inv.normal_residual)
        assert abs(inv.du - 1.0) < 1e-10 and abs(inv.dv + 2.0) < 1e-10

    for ws in (1e-310, 1e-200, 1e200):
        assert abs(rg.conic_shape_factor(ws, ws, ws) - 1.0) < 1e-14
        assert (
            rg.classify_conic_bezier(
                np.array([0.0, 0.0]),
                np.array([0.5, 1.0]),
                np.array([1.0, 0.0]),
                ws,
                ws,
                ws,
            )
            == "parabola"
        )
        assert (
            rg.classify_conic_bezier(
                np.array([0.0, 0.0]),
                np.array([0.5, 1.0]),
                np.array([1.0, 0.0]),
                ws,
                2.0 * ws,
                ws,
            )
            == "hyperbola"
        )

    for sc in (1e-100, 1e160):
        circ = rg.make_nurbs_circle(
            np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, 1.0]), sc, 0.0, 0.5 * math.pi
        )
        imp = rg.rational_conic_to_implicit(circ)
        assert np.all(np.isfinite(imp))
        assert rg.classify_implicit_conic(imp) == "circle"

    for ax_sc in (1e-16, 1e160):
        c_ax = rg.make_nurbs_circle(
            np.zeros(3),
            np.array([ax_sc, 0.0, 0.0]),
            np.array([0.0, ax_sc, 0.0]),
            1.0,
            0.0,
            math.pi,
        )
        assert np.all(np.isfinite(c_ax.eval(0.5)))

    c_lin = rg.NurbsCurve(1, np.array([[1e160, 0.0, 0.0], [1e160, 0.0, 1e160]]), np.array([0.0, 0.0, 1.0, 1.0]))
    rev160 = rg.make_revolved_surface(c_lin, np.zeros(3), np.array([0.0, 0.0, 1e160]), 0.5 * math.pi)
    assert np.all(np.isfinite(rev160.ctrlpts))

    c_cyl_tiny = rg.NurbsCurve(1, np.array([[1e-14, 0.0, 0.0], [1e-14, 0.0, 1e-14]]), np.array([0.0, 0.0, 1.0, 1.0]))
    rev_tiny = rg.make_revolved_surface(c_cyl_tiny, np.zeros(3), np.array([0.0, 0.0, 1.0]), math.pi)
    pt_mid = rev_tiny.eval(0.5, 0.5)
    assert abs(float(np.linalg.norm(pt_mid[:2])) - 1e-14) < 1e-24

    tri = rg.make_spherical_triangle(
        np.zeros(3),
        1.0,
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([1.0, 1.0, 1e-6]),
    )
    assert np.all(np.isfinite(tri.ctrlpts))
    tri_ev = tri.eval_grid(np.linspace(0.0, 1.0, 5), np.linspace(0.0, 1.0, 5))
    np.testing.assert_allclose(np.linalg.norm(tri_ev, axis=-1), 1.0, equal_nan=False, rtol=0.0, atol=1e-10)

    c1 = rg.NurbsCurve(2, np.array([[0.0, 0.0, 0.0], [0.5, 1.0, 0.0], [1.0, 0.0, 0.0]]), np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]), weights=np.array([1.0, 1e-8, 1.0]))
    c2 = rg.NurbsCurve(3, np.array([[0.0, 0.0, 1.0], [0.3, 1.0, 1.0], [0.7, 1.0, 1.0], [1.0, 0.0, 1.0]]), np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]))
    c3 = rg.NurbsCurve(2, np.array([[0.0, 0.0, 2.0], [0.5, 1.0, 2.0], [1.0, 0.0, 2.0]]), np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]), weights=np.array([1.0, 1e8, 1.0]))
    loft_pos = rg.loft_curves([c1, c2, c3], 2)
    assert np.all(np.isfinite(loft_pos.ctrlpts))
    assert loft_pos.weights is not None and np.all(loft_pos.weights > 0.0)

    s_155 = 1e155
    l1 = rg.NurbsCurve(1, np.array([[0.0, 0.0, 0.0], [s_155, 0.0, 0.0]]), np.array([0.0, 0.0, 1.0, 1.0]))
    l2 = rg.NurbsCurve(1, np.array([[0.0, s_155, 0.0], [s_155, s_155, 0.0]]), np.array([0.0, 0.0, 1.0, 1.0]))
    l3 = rg.NurbsCurve(1, np.array([[0.0, 2.0 * s_155, s_155], [s_155, 2.0 * s_155, s_155]]), np.array([0.0, 0.0, 1.0, 1.0]))
    loft155 = rg.loft_curves([l1, l2, l3], 2)
    assert np.all(np.isfinite(loft155.ctrlpts))

    xs = np.linspace(0.0, 1.0, 80, dtype=np.float64)
    hf = rg.interpolate_curve(np.ascontiguousarray(np.column_stack([xs, np.sin(20.0 * math.pi * xs)])), 3)
    hf_res = hf.project_point(np.array([0.00464254, 0.97399257]))
    assert hf_res.converged and hf_res.distance < 0.018

    sc_c = 1e-12
    bc0 = rg.NurbsCurve(1, np.array([[0.0, 0.0, 0.0], [sc_c, 0.0, 0.0]]), np.array([0.0, 0.0, 1.0, 1.0]))
    bc1 = rg.NurbsCurve(1, np.array([[0.0, sc_c, 0.0], [sc_c, sc_c, 0.0]]), np.array([0.0, 0.0, 1.0, 1.0]))
    bd0 = rg.NurbsCurve(1, np.array([[0.0, 0.0, 1e-11], [0.0, sc_c, 0.0]]), np.array([0.0, 0.0, 1.0, 1.0]))
    bd1 = rg.NurbsCurve(1, np.array([[sc_c, 0.0, 0.0], [sc_c, sc_c, 0.0]]), np.array([0.0, 0.0, 1.0, 1.0]))
    with pytest.raises(rg.NurbsError):
        rg.make_coons_surface(bc0, bc1, bd0, bd1)

    aabb_hi = rg.NurbsCurve(1, np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([0.0, 0.0, 1.0, 1.0])).hull_aabb()
    assert math.isfinite(aabb_hi.distance_to_point(np.array([2e160, 0.0])))
    aabb_lo = rg.NurbsCurve(1, np.array([[0.0, 0.0], [1e-165, 0.0]]), np.array([0.0, 0.0, 1.0, 1.0])).hull_aabb()
    assert abs(aabb_lo.distance_to_point(np.array([0.0, 2e-165])) - 2e-165) < 1e-175


def test_part3_param_linalg_and_fitting_extremes() -> None:
    u = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    v = np.linspace(0.0, 1.0, 6, dtype=np.float64)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    grid = np.ascontiguousarray(np.stack([uu, vv, 0.1 * np.sin(math.pi * uu) * np.cos(math.pi * vv)], axis=-1))
    uk_ref, vl_ref = rg.parameterize_grid(grid, method="chord")
    for sc in (1e-200, 1e160, 1e200):
        uk, vl = rg.parameterize_grid(grid * sc, method="chord")
        assert np.all(np.isfinite(uk)) and np.all(np.isfinite(vl))
        np.testing.assert_allclose(uk, uk_ref, equal_nan=False, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(vl, vl_ref, equal_nan=False, rtol=0.0, atol=1e-12)
        uk_c, vl_c = rg.parameterize_grid(grid * sc, method="centripetal")
        assert np.all(np.isfinite(uk_c)) and np.all(np.isfinite(vl_c))

    sol_sub = rg.solve_tridiagonal(
        np.array([-1e-315, -1e-315]),
        np.array([4e-315, 4e-315, 4e-315]),
        np.array([-1e-315, -1e-315]),
        np.array([[3e-315], [2e-315], [3e-315]]),
    )
    np.testing.assert_allclose(sol_sub, [[1.0], [1.0], [1.0]], equal_nan=False, rtol=0.0, atol=1e-10)

    sol_piv = rg.solve_tridiagonal(
        np.array([1.0, 1.0]),
        np.array([1e-14, 2.0, 1.0]),
        np.array([1.0, 1.0]),
        np.array([[1.0 + 1e-14], [4.0], [2.0]]),
    )
    np.testing.assert_allclose(sol_piv, [[1.0], [1.0], [1.0]], equal_nan=False, rtol=0.0, atol=1e-12)

    base_cp = np.array([[0.0, 0.0], [1.0, 2.2], [2.3, -0.5], [3.7, 2.4], [5.1, 0.3], [6.4, 1.9]], dtype=np.float64)
    kv = np.array([0.0, 0.0, 0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    us = np.linspace(0.0, 1.0, 41, dtype=np.float64)
    c_tiny = rg.NurbsCurve(3, base_cp * 1e-14, kv)
    red_tiny, _ = rg.remove_knots_bounded(c_tiny, us, 0.0)
    assert red_tiny.num_ctrlpts == c_tiny.num_ctrlpts

    ins = rg.NurbsCurve(3, base_cp, kv).insert_knot(0.5, 1)
    cp_p = np.asarray(ins.ctrlpts).copy()
    cp_p[3, 1] += 1e-4
    pert_tr = rg.NurbsCurve(3, cp_p + 1e10, ins.knots)
    red_tr, _ = rg.remove_knots_bounded(pert_tr, us, 1e-6)
    assert red_tr.num_ctrlpts == pert_tr.num_ctrlpts

    cp7 = np.array(
        [[0.0, 0.0, 0.0], [0.5, 1.5, 0.3], [1.5, 1.8, -0.4], [2.5, 0.2, 0.8], [3.2, -0.8, 0.2], [4.0, 0.5, -0.5], [5.0, 1.2, 0.6]],
        dtype=np.float64,
    )
    kv7 = np.array([0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    pts7 = np.ascontiguousarray(rg.NurbsCurve(3, cp7, kv7, np.array([1.0, 3.0, 0.4, 2.5, 0.5, 1.8, 1.0])).eval_batch(np.linspace(0.0, 1.0, 60)))
    ref_fw = rg.fit_rational_fixed_weights(pts7, 3, np.ones(7))
    for ws in (1e-300, 1e-15, 1e160, 1e300):
        r_fw = rg.fit_rational_fixed_weights(pts7, 3, np.full(7, ws))
        np.testing.assert_allclose(r_fw.curve.ctrlpts, ref_fw.curve.ctrlpts, equal_nan=False, rtol=0.0, atol=1e-11)

    t15 = np.linspace(0.0, 1.0, 15, dtype=np.float64)
    pts15 = np.ascontiguousarray(np.column_stack([t15, np.sin(math.pi * t15), 0.3 * np.cos(2.0 * math.pi * t15)]))
    for method in ("bessel", "akima"):
        t_ref = rg.estimate_tangents(pts15, method)
        for sc in (1e-160, 1e155):
            t_sc = rg.estimate_tangents(pts15 * sc, method)
            np.testing.assert_allclose(np.linalg.norm(t_sc, axis=1), 1.0, equal_nan=False, rtol=0.0, atol=1e-13)
            np.testing.assert_allclose(t_sc, t_ref, equal_nan=False, rtol=0.0, atol=1e-12)

    u10 = np.linspace(0.0, 1.0, 10, dtype=np.float64)
    v12 = np.linspace(0.0, 1.0, 12, dtype=np.float64)
    uu10, vv12 = np.meshgrid(u10, v12, indexing="ij")
    g10 = np.ascontiguousarray(np.stack([uu10, vv12, 0.2 * np.sin(math.pi * uu10) * np.sin(math.pi * vv12)], axis=-1))
    s_app160 = rg.approximate_surface(g10 * 1e160, 3, 3, 6, 7)
    assert math.isfinite(s_app160.max_error) and math.isfinite(s_app160.rms_error)

    s_app_lam = rg.approximate_surface(g10, 3, 3, 6, 7, pin_endpoints=False, smoothing_lambda=1e12)
    assert np.all(np.isfinite(s_app_lam.surface.ctrlpts))

    dedup_tiny = rg.deduplicate_consecutive_points(
        np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [2.0, 0.0]]) * 1e-200,
        tol=0.0,
    )
    assert dedup_tiny.shape == (3, 2)

    th10 = np.linspace(0.0, 2.0 * math.pi, 10, endpoint=False, dtype=np.float64)
    ring10 = np.ascontiguousarray(np.column_stack([np.cos(th10), np.sin(th10)]))
    per_tiny = rg.interpolate_curve(ring10 * 1e-16, 3, periodic=True)
    assert per_tiny.num_ctrlpts == 13

    with pytest.raises(rg.SingularSystemError):
        rg.approximate_curve_constrained(
            np.ascontiguousarray(pts15[:, :2]),
            3,
            8,
            deriv_constraints=[(0.0, np.array([0.0, 0.0])), (0.0, np.array([1e-13, 0.0]))],
        )

    th_arc = np.linspace(0.0, math.pi, 40, dtype=np.float64)
    arc_pts = np.ascontiguousarray(np.column_stack([np.cos(th_arc), np.sin(th_arc)]))
    al_1 = rg.approx_local_cubic(arc_pts, 1e-3, method="bessel")
    al_tiny = rg.approx_local_cubic(arc_pts * 1e-13, 1e-16, method="bessel")
    assert al_tiny.curve.num_ctrlpts == al_1.curve.num_ctrlpts
    assert al_tiny.max_error <= 1e-16 * (1.0 + 1e-6)

    for fn in (rg.interp_local_parabolic, rg.interp_local_cubic, rg.interp_local_rat_quadratic):
        c_big = fn(pts15 * 1e155, method="bessel")
        assert np.all(np.isfinite(c_big.ctrlpts))

    assert np.all(np.isfinite(rg.local_interpolate_surface(g10 * 1e160, tangent_method="bessel").ctrlpts))
    g_dup = g10.copy()
    g_dup[3, 5] = g_dup[3, 4]
    s_dup = rg.local_interpolate_surface(g_dup, tangent_method="bessel")
    uk_d, vl_d = rg.parameterize_grid(g_dup)
    dv_nondup = s_dup.eval_ders(float(uk_d[3]), float(vl_d[1]), 1)[0, 1]
    assert float(np.linalg.norm(dv_nondup)) > 0.1

    t30 = np.linspace(0.0, 1.0, 30, dtype=np.float64)
    pts30 = np.ascontiguousarray(np.column_stack([t30, np.sin(2.0 * math.pi * t30)]))
    assert np.all(np.isfinite(rg.approximate_curve(pts30, 3, 12, pin_endpoints=False, smoothing_lambda=1e14).curve.ctrlpts))
    assert np.all(
        np.isfinite(
            rg.approximate_curve_constrained(
                pts30,
                3,
                10,
                point_constraints=[(0.0, pts30[0]), (1.0, pts30[-1])],
                smoothing_lambda=1e12,
            ).curve.ctrlpts
        )
    )
    assert np.all(np.isfinite(rg.fit_rational_curve(pts7, 3, 7, pin_endpoints=False, smoothing_lambda=1e14).curve.ctrlpts))

    for pin_flag in (True, False):
        r_vp = rg.fit_rational_curve(
            pts7,
            3,
            7,
            pin_endpoints=pin_flag,
            strategy="varpro",
            reparam="none",
            smoothing_lambda=0.1,
            weight_reg_lambda=1e-2,
            max_iter=200,
            tol=1e-12,
        )
        r_fl = rg.fit_rational_curve(
            pts7,
            3,
            7,
            pin_endpoints=pin_flag,
            strategy="full_lm",
            reparam="none",
            smoothing_lambda=0.1,
            weight_reg_lambda=1e-2,
            max_iter=200,
            tol=1e-12,
        )
        assert r_vp.converged and r_fl.converged
        np.testing.assert_allclose(r_vp.curve.weights, r_fl.curve.weights, rtol=1e-4, atol=1e-4)

    th_c = np.linspace(0.0, 1.2, 30, dtype=np.float64)
    for sc in (1e-160, 1e160):
        c2d = np.ascontiguousarray(np.column_stack([np.cos(th_c), np.sin(th_c)]) * sc)
        fc2 = rg.fit_conic_arc(c2d, refine=False)
        assert fc2.conic_type == "circle" and fc2.max_error <= 1e-10 * sc
        c3d = np.ascontiguousarray(np.column_stack([np.cos(th_c), np.sin(th_c), np.zeros_like(th_c)]) * sc)
        fc3 = rg.fit_conic_arc(c3d, refine=False)
        assert fc3.conic_type == "circle" and fc3.max_error <= 1e-10 * sc

    u_cl = np.concatenate([np.linspace(0.0, 1e-6, 10, endpoint=False), np.linspace(1e-6, 1.0, 20, endpoint=False)]) * 2.0 * math.pi
    pts_cl = np.ascontiguousarray(np.column_stack([np.cos(u_cl), np.sin(u_cl)]))
    up_cl = rg.parameterize_closed_points(pts_cl, method="chord")
    for p_cl in (3, 5):
        c_cl = rg.interpolate_curve(pts_cl, degree=p_cl, method="chord", periodic=True)
        assert float(np.max(np.abs(c_cl.eval_batch(up_cl) - pts_cl))) < 1e-10
    for p_cl in (7, 9):
        with pytest.raises(rg.SingularSystemError):
            rg.interpolate_curve(pts_cl, degree=p_cl, method="chord", periodic=True)

    u_cl2 = np.concatenate([np.linspace(0.0, 1e-2, 10, endpoint=False), np.linspace(1e-2, 1.0, 20, endpoint=False)]) * 2.0 * math.pi
    pts_cl2 = np.ascontiguousarray(np.column_stack([np.cos(u_cl2), np.sin(u_cl2)]))
    up_cl2 = rg.parameterize_closed_points(pts_cl2, method="chord")
    for p_cl in (3, 5, 7, 9):
        c_cl2 = rg.interpolate_curve(pts_cl2, degree=p_cl, method="chord", periodic=True)
        assert float(np.max(np.abs(c_cl2.eval_batch(up_cl2) - pts_cl2))) < 1e-9


def test_part4_diff_ffi_compat_and_stack_extremes(tmp_path: Path) -> None:
    kv = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    base_c = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 0.0]], dtype=np.float64)
    s_base = np.array([[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]], dtype=np.float64)
    kv1 = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    for sc in (1e-300, 1e-200, 1e-160, 1e160, 1e200, 1e300):
        crv = rg.NurbsCurve(2, base_c * sc, kv)
        tgt = (crv.eval(0.5) + np.array([0.0, 0.2 * sc])).reshape(1, 2)
        rv = rg.project_curve_vjp(
            crv, tgt, np.array([0.5]), grad_u=np.array([1.0]), grad_points=np.array([[0.0, 1.0]]), grad_dist=np.array([1.0])
        )
        assert list(rv.singular) == [False] and np.all(np.isfinite(rv.grad_targets))
        assert abs(rv.grad_targets[0, 1] - 1.0) < 1e-12

        srf = rg.NurbsSurface(1, 1, s_base * sc, kv1, kv1)
        stgt = np.array([[0.5 * sc, 0.5 * sc, 0.3 * sc]], dtype=np.float64)
        sv = rg.project_surface_vjp(
            srf, stgt, np.array([0.5]), np.array([0.5]), grad_u=np.array([1.0]), grad_v=np.array([1.0]), grad_dist=np.array([1.0])
        )
        assert list(sv.singular) == [False] and np.all(np.isfinite(sv.grad_targets))
        assert abs(sv.grad_targets[0, 2] - 1.0) < 1e-12

    kv_per = rg.generate_periodic_knots(2, 5)
    u0 = float(kv_per[2])
    c_open = rg.NurbsCurve(2, np.array([[0.0, 0.0], [0.25, 1.0], [0.5, 0.0], [0.75, 1.0], [1.0, 0.0]]) * 1e-45, kv_per)
    c0, c1 = c_open.eval_ders(u0, 1)
    r_open = rg.project_curve_vjp(c_open, (c0 - 0.5 * c1).reshape(1, 2), np.array([u0]), grad_u=np.array([1.0]))
    assert list(r_open.clamped) == [True] and list(r_open.singular) == [False]

    c_jump = rg.NurbsCurve(1, np.array([[0.0, 0.0], [0.4, 0.0], [0.6, 0.0], [1.0, 0.0]]) * 1e-45, np.array([0.0, 0.0, 0.5, 0.5, 1.0, 1.0]))
    r_jump = rg.project_curve_vjp(c_jump, np.array([[0.55e-45, 0.1e-45]]), np.array([0.5]), grad_u=np.array([1.0]))
    assert list(r_jump.clamped) == [True]
    np.testing.assert_allclose(r_jump.grad_targets, np.zeros((1, 2)), equal_nan=False, rtol=0.0, atol=1e-15)

    kv_off = np.array([1e8, 1e8, 1e8, 1e8 + 0.5, 1e8 + 0.5, 1e8 + 1.0, 1e8 + 1.0, 1e8 + 1.0], dtype=np.float64)
    c_off = rg.NurbsCurve(2, np.array([[0.0, 0.0], [0.5, 1.0], [1.0, 0.0], [1.5, 1.0], [2.0, 0.0]]), kv_off)
    u_left_ulp = float(np.nextafter(1e8 + 0.5, -math.inf))
    assert list(rg.project_curve_vjp(c_off, np.array([[1.0, -0.5]]), np.array([u_left_ulp]), grad_u=np.array([1.0])).clamped) == [True]

    ps_tiny = np.linspace(0.0, 1e-8, 15, dtype=np.float64)
    ps_tiny[0] = 1e-13
    with pytest.raises(rg.NurbsError):
        rg.CurveLsqDiffPlan(ps_tiny, 1e-8 * rg.generate_uniform_knots(3, 6), 3, 6, pin_endpoints=True)

    ps6 = np.linspace(0.0, 1.0, 6, dtype=np.float64)
    kv6 = rg.average_knots(3, ps6)
    plan_w = rg.CurveLsqDiffPlan(ps6, kv6, 3, 6, point_weights=np.geomspace(1e-6, 1e6, 6), pin_endpoints=False)
    b_data, b_idx, b_ptr, b_sh = rg.basis_matrix_csr(kv6, 3, ps6, 0)
    b_dense = csr_matrix((b_data, b_idx, b_ptr), shape=b_sh).toarray()
    rng = np.random.default_rng(7)
    q6 = np.ascontiguousarray(rng.standard_normal((6, 3)))
    sol6 = plan_w.solve(q6)
    ref6 = np.linalg.solve(b_dense, q6)
    assert float(np.linalg.norm(sol6 - ref6) / np.linalg.norm(ref6)) < 1e-13

    sp_lam = rg.SurfaceLsqDiffPlan(
        np.linspace(0.0, 1.0, 10),
        np.linspace(0.0, 1.0, 9),
        rg.generate_uniform_knots(3, 5),
        rg.generate_uniform_knots(2, 4),
        3,
        2,
        5,
        4,
        pin_endpoints=False,
        smoothing_lambda=1e12,
    )
    dg = np.ascontiguousarray(rng.standard_normal((10, 9, 3)))
    gg = np.ascontiguousarray(rng.standard_normal((5, 4, 3)))
    lhs = float(np.sum(sp_lam.solve(dg) * gg))
    rhs = float(np.sum(dg * sp_lam.vjp(gg)))
    assert abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1.0) < 1e-8

    plan_t, _ = rg.CurveLsqDiffPlan.from_points(np.ascontiguousarray(np.column_stack([ps6, np.sin(ps6)])) * 1e-300, 3, 5)
    assert np.all(np.isfinite(plan_t.params))

    c_dw_sub = rg.NurbsCurve(2, base_c, kv, np.array([1.0, 2.0, 1.5]) * 1e-315)
    with pytest.raises(rg.NurbsError):
        rg.curve_eval_vjp(c_dw_sub, np.array([0.5]), np.array([[1.0, 1.0]]))
    assert np.all(np.isfinite(rg.curve_eval_ders_jvp(c_dw_sub, np.array([0.5]), 4, tan_u=np.array([1.0]))))

    for w_sc in (1e-308, 1e-305, 1e305):
        c_dw = rg.NurbsCurve(2, base_c, kv, np.array([1.0, 2.0, 1.5]) * w_sc)
        dv = rg.curve_eval_vjp(c_dw, np.array([0.5]), np.array([[1.0, 1.0]]))
        assert np.all(np.isfinite(dv.grad_u)) and np.all(np.isfinite(dv.grad_ctrlpts))
        assert dv.grad_weights is not None and np.all(np.isfinite(dv.grad_weights))
        dj = rg.curve_eval_ders_jvp(c_dw, np.array([0.5]), 4, tan_u=np.array([1.0]))
        assert np.all(np.isfinite(dj))

    c_d_tiny = rg.NurbsCurve(2, base_c, kv * 1e-150, np.array([1.0, 2.0, 1.5]))
    gd_scaled = np.array([[[1.0, 1.0], [1e-150, 1e-150], [1e-300, 1e-300]]], dtype=np.float64)
    dv_t = rg.curve_eval_ders_vjp(c_d_tiny, np.array([0.5e-150]), 2, gd_scaled)
    assert np.all(np.isfinite(dv_t.grad_u)) and np.all(np.isfinite(dv_t.grad_ctrlpts))

    with pytest.raises(ValueError):
        rg.PowerBasisSegment(5, 0.0, 1.0, np.array([[1.0, 2.0], [3.0, 4.0]]))
    with pytest.raises(ValueError):
        rg.PowerBasisSegment(2, 0.0, 1.0, np.zeros((3, 0)))
    with pytest.raises(ValueError):
        rg.PowerBasisSegment(2, float("nan"), 1.0, np.zeros((3, 2)))
    with pytest.raises(ValueError):
        rg.PowerBasisSegment(2, 0.0, 1.0, np.zeros((3, 2)), np.array([1.0]))
    with pytest.raises(ValueError):
        rg.bezier_to_power_matrix(2**64 - 1)
    with pytest.raises(ValueError):
        rg.power_to_bezier_matrix(2**64 - 1)
    with pytest.raises(ValueError):
        rg.curve_eval_ders_jvp(rg.NurbsCurve(2, base_c, kv), np.array([0.5]), 2**64 - 1)

    for sc in (1e-200, 1e200):
        cb = BSpline.Curve()
        cb.degree = 2
        cb.ctrlpts = [[0.0, 0.0], [0.5 * sc, 1.0 * sc], [1.0 * sc, 0.0]]
        cb.knotvector = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        _, t_vec = cb.tangent(0.25, normalize=True)
        np.testing.assert_allclose(t_vec, [math.sqrt(0.5), math.sqrt(0.5)], equal_nan=False, rtol=0.0, atol=1e-14)
    with pytest.raises(ValueError):
        cb = BSpline.Curve()
        cb.delta = 1e-100

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        kv_n = compat_kv.normalize([-1e308, -0.5e308, 0.0, 0.5e308, 1e308])
    assert len(caught) == 0
    np.testing.assert_allclose(kv_n, [0.0, 0.25, 0.5, 0.75, 1.0], equal_nan=False, rtol=0.0, atol=1e-14)

    bad_json = tmp_path / "empty_surf.json"
    bad_json.write_text(
        json.dumps(
            {
                "shape": {
                    "type": "surface",
                    "count": 1,
                    "data": [
                        {
                            "rational": False,
                            "degree_u": 1,
                            "degree_v": 1,
                            "size_u": 2,
                            "size_v": 2,
                            "knotvector_u": [0.0, 0.0, 1.0, 1.0],
                            "knotvector_v": [0.0, 0.0, 1.0, 1.0],
                            "control_points": {"points": []},
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-empty"):
        compat_exchange.import_json(bad_json)

    box: list[Exception | None] = [None]

    def _run_1mb() -> None:
        try:
            p = 32
            n = p + 6
            cp = np.array([[float(i), math.sin(0.3 * i), math.cos(0.5 * i)] for i in range(n)], dtype=np.float64)
            w = np.array([1.0 + 0.25 * (i % 5) for i in range(n)], dtype=np.float64)
            c32 = rg.NurbsCurve(p, cp, rg.generate_uniform_knots(p, n), w)
            assert np.all(np.isfinite(c32.eval_batch(np.linspace(0.0, 1.0, 256))))
            assert np.all(np.isfinite(c32.elevate_degree(1).ctrlpts))
            assert len(c32.decompose_bezier()) >= 1
        except Exception as exc:
            box[0] = exc

    prev_stack = threading.stack_size(1024 * 1024)
    try:
        thr = threading.Thread(target=_run_1mb)
        thr.start()
        thr.join()
    finally:
        threading.stack_size(prev_stack)
    assert box[0] is None, f"1MB stack worker failed: {box[0]}"


def test_rtgeomdl_114_interrogate_regressions() -> None:
    knots_f1 = np.array(
        [-1.0, -1.0, -1.0, -1.0, 0.0, 1e-40, 1e-40, 1e-40, 1e-40], dtype=np.float64
    )
    cp_f1 = np.array(
        [[0.0, 0.0], [0.2, 1.0], [0.5, -0.5], [0.8, 0.5], [1.0, 0.0]], dtype=np.float64
    )
    crv_f1 = rg.NurbsCurve(3, cp_f1, knots_f1)
    g_batch = np.zeros((2, 2, 2), dtype=np.float64)
    g_batch[1, 0, 0] = 1.0
    vjp_b = rg.curve_eval_ders_vjp(crv_f1, np.array([-0.5, 0.5e-40]), 1, g_batch)
    vjp_s = rg.curve_eval_ders_vjp(crv_f1, np.array([0.5e-40]), 1, g_batch[1:2])
    np.testing.assert_allclose(vjp_b.grad_ctrlpts, vjp_s.grad_ctrlpts, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vjp_b.grad_u[1], vjp_s.grad_u[0], rtol=1e-12, atol=1e-12)
    jvp_b = rg.curve_eval_ders_jvp(
        crv_f1, np.array([-0.5, 0.5e-40]), 1, np.array([0.0, 1e-40]), np.zeros_like(cp_f1), None
    )
    jvp_s = rg.curve_eval_ders_jvp(
        crv_f1, np.array([0.5e-40]), 1, np.array([1e-40]), np.zeros_like(cp_f1), None
    )
    np.testing.assert_allclose(jvp_b[1, 0], jvp_s[0, 0], rtol=1e-12, atol=1e-12)

    knots_c1 = np.array([0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
    cp_c1 = np.array(
        [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [0.0, 10.0], [0.5, 10.0], [1.0, 10.0]],
        dtype=np.float64,
    )
    crv_c1 = rg.NurbsCurve(2, cp_c1, knots_c1)
    tgt_c1 = np.array([[2.0, 0.0]], dtype=np.float64)
    p_c1 = crv_c1.project_points_batch(tgt_c1)
    dvjp_c1 = rg.project_curve_distance_vjp(crv_c1, tgt_c1, p_c1.params, np.array([1.0]), squared=True)
    np.testing.assert_allclose(dvjp_c1.grad_targets[0], [2.0, 0.0], equal_nan=False, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(dvjp_c1.grad_ctrlpts[2], [-2.0, 0.0], equal_nan=False, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(dvjp_c1.grad_ctrlpts[3], [0.0, 0.0], equal_nan=False, rtol=0.0, atol=1e-12)
    pvjp_c1 = rg.project_curve_vjp(crv_c1, tgt_c1, p_c1.params, grad_points=np.array([[1.0, 0.0]]))
    np.testing.assert_allclose(pvjp_c1.grad_ctrlpts[2], [1.0, 0.0], equal_nan=False, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(pvjp_c1.grad_ctrlpts[3], [0.0, 0.0], equal_nan=False, rtol=0.0, atol=1e-12)

    kv_s1 = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    scp_c1 = np.zeros((6, 2, 3), dtype=np.float64)
    for j, y in enumerate([0.0, 1.0]):
        scp_c1[:3, j] = [[0.0, y, 0.0], [0.5, y, 0.0], [1.0, y, 0.0]]
        scp_c1[3:, j] = [[0.0, y, 10.0], [0.5, y, 10.0], [1.0, y, 10.0]]
    srf_c1 = rg.NurbsSurface(2, 1, scp_c1, knots_c1, kv_s1)
    stgt_c1 = np.array([[2.0, 0.5, 0.0]], dtype=np.float64)
    sp_c1 = srf_c1.project_points_batch(stgt_c1)
    sdvjp_c1 = rg.project_surface_distance_vjp(
        srf_c1, stgt_c1, sp_c1.params_u, sp_c1.params_v, np.array([1.0]), squared=True
    )
    np.testing.assert_allclose(sdvjp_c1.grad_targets[0], [2.0, 0.0, 0.0], equal_nan=False, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(sdvjp_c1.grad_ctrlpts[2, :, 0], [-1.0, -1.0], equal_nan=False, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(sdvjp_c1.grad_ctrlpts[3, :, 0], [0.0, 0.0], equal_nan=False, rtol=0.0, atol=1e-12)

    h160 = 1e-160
    kn160 = np.array([0.0, 0.0, 0.0, 0.0, h160, h160, h160, h160], dtype=np.float64)
    cc160 = rg.NurbsCurve(3, np.ones((4, 2), dtype=np.float64), kn160)
    np.testing.assert_allclose(cc160.eval_ders(0.5 * h160, 2)[2], [0.0, 0.0], equal_nan=False, rtol=0.0, atol=1e-15)
    cp160 = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 1.0], [4.0, 0.0]], dtype=np.float64) * h160
    cprop = rg.NurbsCurve(3, cp160, kn160)
    np.testing.assert_allclose(
        cprop.eval_ders(0.5 * h160, 2)[2],
        cprop.eval_ders_batch(np.array([0.5 * h160]), 2)[0, 2],
        rtol=1e-12,
    )
    sc160 = rg.NurbsSurface(3, 1, np.ones((4, 2, 3), dtype=np.float64), kn160, kv_s1)
    np.testing.assert_allclose(sc160.eval_ders(0.5 * h160, 0.5, 2)[2, 0], [0.0, 0.0, 0.0], equal_nan=False, rtol=0.0, atol=1e-15)
    sv160 = rg.surface_eval_ders1_vjp(
        sc160,
        np.array([0.5 * h160]),
        np.array([0.5]),
        np.array([[1.0, 0.0, 0.0]]),
        np.zeros((1, 3)),
        np.zeros((1, 3)),
    )
    np.testing.assert_allclose(sv160.grad_u, [0.0], equal_nan=False, rtol=0.0, atol=1e-15)

    h310 = 1e-310
    kn310 = np.array([0.0, 0.0, h310, h310], dtype=np.float64)
    c310 = rg.NurbsCurve(1, np.array([[0.0, 0.0], [h310, 0.0]]), kn310)
    u310 = np.array([0.5 * h310], dtype=np.float64)
    np.testing.assert_allclose(c310.eval_ders(0.5 * h310, 1)[1], [1.0, 0.0], rtol=1e-10)
    np.testing.assert_allclose(
        rg.curve_eval_vjp(c310, u310, np.array([[1.0, 0.0]])).grad_u, [1.0], rtol=1e-10
    )
    np.testing.assert_allclose(
        rg.curve_eval_jvp(c310, u310, tan_u=np.array([1.0])), [[1.0, 0.0]], rtol=1e-10
    )
    s310 = rg.NurbsSurface(
        1, 1, np.array([[[0.0, 0.0], [0.0, h310]], [[h310, 0.0], [h310, h310]]]), kn310, kn310
    )
    np.testing.assert_allclose(
        rg.surface_eval_vjp(s310, u310, u310, np.array([[1.0, 1.0]])).grad_u, [1.0], rtol=1e-10
    )
    np.testing.assert_allclose(
        rg.surface_eval_grid_vjp(s310, u310, u310, np.array([[[1.0, 1.0]]])).grad_v,
        [1.0],
        rtol=1e-10,
    )

    kv_f8 = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    c_flat = rg.NurbsCurve(2, np.array([[0.0, 0.0], [0.5, 0.0], [1.5, 0.0]]), kv_f8)
    t_flat = np.array([[0.625, 1e11]], dtype=np.float64)
    pf8 = c_flat.project_points_batch(t_flat)
    vf8 = rg.project_curve_vjp(c_flat, t_flat, pf8.params, grad_u=np.array([1.0]))
    assert not bool(vf8.singular[0])
    np.testing.assert_allclose(vf8.grad_targets[0], [2.0 / 3.0, 0.0], rtol=1e-12, atol=1e-12)
    s_flat = rg.NurbsSurface(
        2,
        1,
        np.array(
            [
                [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                [[0.5, 0.0, 0.0], [0.5, 1.0, 0.0]],
                [[1.5, 0.0, 0.0], [1.5, 1.0, 0.0]],
            ]
        ),
        kv_f8,
        kv_s1,
    )
    st_flat = np.array([[0.625, 0.5, 1e11]], dtype=np.float64)
    spf8 = s_flat.project_points_batch(st_flat)
    svf8 = rg.project_surface_vjp(
        s_flat, st_flat, spf8.params_u, spf8.params_v, grad_u=np.array([1.0]), grad_v=np.array([1.0])
    )
    assert not bool(svf8.singular[0])
    np.testing.assert_allclose(svf8.grad_targets[0], [2.0 / 3.0, 1.0, 0.0], rtol=1e-12, atol=1e-12)

    c_mix = rg.NurbsCurve(
        1,
        np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 0.0]]),
        np.array([0.0, 0.0, 0.5, 1.0, 1.0]),
        np.array([1e200, 1e-200, 1e200]),
    )
    np.testing.assert_allclose(c_mix.eval(0.5), [1.0, 2.0], equal_nan=False, rtol=0.0, atol=1e-14)
    v_mix = rg.curve_eval_vjp(c_mix, np.array([0.5]), np.array([[1.0, 1.0]]))
    np.testing.assert_allclose(v_mix.grad_ctrlpts[1], [1.0, 1.0], equal_nan=False, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(v_mix.grad_u, [0.0], equal_nan=False, rtol=0.0, atol=1e-14)

    s10 = 1e-10
    c_s10 = rg.NurbsCurve(2, np.array([[0.0, 0.0], [s10, 0.0], [s10, s10]]), kv_f8)
    l_s10 = c_s10.arc_length()
    np.testing.assert_allclose(c_s10.param_at_length(0.5 * l_s10), 0.5, rtol=1e-7, atol=1e-7)
    cp_sharp = np.array([[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]])
    w_sharp = np.array([1.0, 1e4, 1.0])
    l1_sharp = rg.NurbsCurve(2, cp_sharp, kv_f8, w_sharp).arc_length()
    ls_sharp = rg.NurbsCurve(2, cp_sharp * s10, kv_f8, w_sharp).arc_length()
    np.testing.assert_allclose(ls_sharp / s10, l1_sharp, rtol=1e-7)

    cp_arc = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 1.0], [4.0, 0.0]], dtype=np.float64)
    kv_arc = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    ref_len = rg.NurbsCurve(3, cp_arc, kv_arc).arc_length()
    l_ov = rg.NurbsCurve(3, cp_arc * 1e295, kv_arc * 1e-25).arc_length()
    l_un = rg.NurbsCurve(3, cp_arc * 1e-300, kv_arc * 1e25).arc_length()
    np.testing.assert_allclose(l_ov / 1e295, ref_len, rtol=1e-9)
    np.testing.assert_allclose(l_un / 1e-300, ref_len, rtol=1e-9)

    ku_sub = kv_arc * 1e-310
    base_x = [0.0, 0.3, 0.7, 1.0]
    base_z = [0.0, 0.4, -0.2, 0.1]
    srf_cp12 = np.zeros((4, 2, 3), dtype=np.float64)
    for i in range(4):
        for j, y in enumerate([0.0, 1.0]):
            srf_cp12[i, j] = [base_x[i], y, base_z[i]]
    srf_sub = rg.NurbsSurface(3, 1, srf_cp12, ku_sub, kv_s1)
    srf_unit = rg.NurbsSurface(3, 1, srf_cp12, kv_arc, kv_s1)
    t3d = np.array([0.42, 0.37, 0.25], dtype=np.float64)
    rs_sub = srf_sub.project_point(t3d)
    rs_unit = srf_unit.project_point(t3d)
    assert rs_sub.converged
    np.testing.assert_allclose(rs_sub.distance, rs_unit.distance, equal_nan=False, rtol=0.0, atol=1e-12)
    assert not srf_sub.curvature(0.5e-310, 0.5).degenerate
    crv_sub = rg.NurbsCurve(3, np.ascontiguousarray(np.column_stack([base_x, base_z])), ku_sub)
    crv_unit = rg.NurbsCurve(3, np.ascontiguousarray(np.column_stack([base_x, base_z])), kv_arc)
    rc_sub = crv_sub.project_point(np.array([0.42, 0.25]))
    rc_unit = crv_unit.project_point(np.array([0.42, 0.25]))
    assert rc_sub.converged
    np.testing.assert_allclose(rc_sub.distance, rc_unit.distance, equal_nan=False, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(crv_sub.tangent(0.5e-310), crv_unit.tangent(0.5), equal_nan=False, rtol=0.0, atol=1e-12)

    c_f13 = rg.NurbsCurve(1, np.array([[0.0, 0.0], [h310, 0.0]]), kv_s1)
    r_f13 = c_f13.project_point(np.array([0.7 * h310, 0.2 * h310]), init_u=0.1)
    assert r_f13.converged
    np.testing.assert_allclose(r_f13.u, 0.7, equal_nan=False, rtol=0.0, atol=1e-6)

    for exp in (0, 6, 11, 50):
        sc = 10.0 ** exp
        arc = rg.make_nurbs_circle(
            np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), sc, 0.0, math.pi / 2.0
        )
        _, rem = arc.insert_knot(0.5, 1).remove_knot(0.5, 1, 1e-6 * sc)
        assert rem == 1
        elev = arc.elevate_degree(1)
        _, err_def = elev.degree_reduce()
        assert err_def <= 1e-10 * sc

    assert compat_kv.normalize([0.0, 0.0, 5e-324, 5e-324]) == [0.0, 0.0, 1.0, 1.0]
    np.testing.assert_allclose(
        compat_kv.normalize([0.0, 0.0, 5e-324, 1.5e-323, 1.5e-323]),
        [0.0, 0.0, 1.0 / 3.0, 1.0, 1.0], equal_nan=False,
        rtol=0.0, atol=1e-15,
    )
