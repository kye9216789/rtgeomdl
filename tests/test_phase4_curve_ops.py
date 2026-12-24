import math

import numpy as np
import pytest
from geomdl import BSpline, NURBS, helpers, operations
from scipy.interpolate import BSpline as ScipyBSpline

import rtgeomdl
from rtgeomdl import NurbsCurve


def _sample_rational_cubic():
    ctrlpts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.8, 2.2, 0.5],
            [1.9, -0.7, 1.4],
            [3.4, 2.5, 2.1],
            [4.8, 0.2, 1.0],
            [6.2, -1.3, 2.9],
        ],
        dtype=np.float64,
    )
    knots = np.array([0.0, 0.0, 0.0, 0.0, 0.3, 0.72, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    weights = np.array([1.0, 0.75, 1.4, 0.85, 1.25, 1.0], dtype=np.float64)
    return NurbsCurve(3, ctrlpts, knots, weights), ctrlpts, knots, weights


def test_a5_1_insert_knot_a5_2_corner_cut_and_split_match_geomdl():
    rt, ctrlpts, knots, weights = _sample_rational_cubic()
    gd = NURBS.Curve()
    gd.degree = 3
    gd.ctrlpts = ctrlpts.tolist()
    gd.weights = weights.tolist()
    gd.knotvector = knots.tolist()

    rt_ins = rt.insert_knot(0.5, 2)
    gd_ins = operations.insert_knot(gd, [0.5], [2])
    assert rt_ins.num_ctrlpts == len(gd_ins.ctrlpts)
    assert np.allclose(rt_ins.knots, gd_ins.knotvector, rtol=0.0, atol=1e-14)
    assert np.allclose(rt_ins.ctrlpts, gd_ins.ctrlpts, rtol=0.0, atol=1e-12)
    assert np.allclose(rt_ins.weights, gd_ins.weights, rtol=0.0, atol=1e-12)

    u_grid = np.linspace(0.0, 1.0, 41, dtype=np.float64)
    assert np.allclose(rt.eval_batch(u_grid), rt_ins.eval_batch(u_grid), rtol=0.0, atol=1e-12)

    assert np.array_equal(rt.insert_knot(0.0, 2).knots, rt.knots)
    assert np.array_equal(rt.insert_knot(1.0, 2).knots, rt.knots)
    assert np.array_equal(rt.insert_knot(0.5, 0).ctrlpts, rt.ctrlpts)

    rt_kink = rt.insert_knot(0.3, 2)
    assert rt_kink.num_ctrlpts == rt.num_ctrlpts + 2
    with pytest.raises(ValueError, match="multiplicity"):
        rt_kink.insert_knot(0.3, 1)

    for u in (0.0, 0.17, 0.3, 0.5, 0.72, 1.0):
        assert np.allclose(rt_kink.eval(u), rt_kink.eval_corner_cut(u), rtol=0.0, atol=1e-13)

    unclamped = NurbsCurve(
        3,
        ctrlpts,
        rtgeomdl.generate_periodic_knots(3, len(ctrlpts)),
        weights,
    )
    u0, u1 = unclamped.domain
    for u in (u0, 0.5 * (u0 + u1), u1):
        assert np.allclose(unclamped.eval(u), unclamped.eval_corner_cut(u), rtol=0.0, atol=1e-13)

    left, right = rt.split(0.45)
    assert left.domain == (0.0, 0.45)
    assert right.domain == (0.45, 1.0)
    ul = np.linspace(0.0, 0.45, 25, dtype=np.float64)
    ur = np.linspace(0.45, 1.0, 25, dtype=np.float64)
    assert np.allclose(rt.eval_batch(ul), left.eval_batch(ul), rtol=0.0, atol=1e-12)
    assert np.allclose(rt.eval_batch(ur), right.eval_batch(ur), rtol=0.0, atol=1e-12)
    with pytest.raises(ValueError, match="split"):
        rt.split(0.0)


def test_a5_4_refine_knots_and_a5_6_decompose_bezier_match_geomdl():
    rt, ctrlpts, knots, weights = _sample_rational_cubic()
    x = np.array([0.12, 0.3, 0.3, 0.52, 0.88], dtype=np.float64)
    rt_ref = rt.refine_knots(x)

    gd_seq = NURBS.Curve()
    gd_seq.degree = 3
    gd_seq.ctrlpts = ctrlpts.tolist()
    gd_seq.weights = weights.tolist()
    gd_seq.knotvector = knots.tolist()
    for u_val, mult in [(0.12, 1), (0.3, 2), (0.52, 1), (0.88, 1)]:
        operations.insert_knot(gd_seq, [u_val], [mult])

    assert np.allclose(rt_ref.knots, gd_seq.knotvector, rtol=0.0, atol=1e-14)
    assert np.allclose(rt_ref.ctrlpts, gd_seq.ctrlpts, rtol=0.0, atol=1e-12)
    assert np.allclose(rt_ref.weights, gd_seq.weights, rtol=0.0, atol=1e-12)

    gd = NURBS.Curve()
    gd.degree = 3
    gd.ctrlpts = ctrlpts.tolist()
    gd.weights = weights.tolist()
    gd.knotvector = knots.tolist()

    ctrlptsw = np.column_stack([ctrlpts * weights[:, None], weights]).tolist()
    gd_pw, gd_kv = helpers.knot_refinement(3, knots.tolist(), ctrlptsw, density=1)
    gd_pw = np.asarray(gd_pw, dtype=np.float64)
    gd_w = gd_pw[:, -1]
    gd_p = gd_pw[:, :-1] / gd_w[:, None]
    x_mid = np.array(
        [0.15, 0.15, 0.15, 0.3, 0.3, 0.51, 0.51, 0.51, 0.72, 0.72, 0.86, 0.86, 0.86],
        dtype=np.float64,
    )
    rt_mid = rt.refine_knots(x_mid)
    assert np.allclose(rt_mid.knots, gd_kv, rtol=0.0, atol=1e-14)
    assert np.allclose(rt_mid.ctrlpts, gd_p, rtol=0.0, atol=1e-12)
    assert np.allclose(rt_mid.weights, gd_w, rtol=0.0, atol=1e-12)

    u_grid = np.linspace(0.0, 1.0, 41, dtype=np.float64)
    assert np.allclose(rt.eval_batch(u_grid), rt_ref.eval_batch(u_grid), rtol=0.0, atol=1e-12)

    with pytest.raises(ValueError, match="non-decreasing"):
        rt.refine_knots(np.array([0.6, 0.4], dtype=np.float64))
    with pytest.raises(ValueError, match="C-contiguous"):
        rt.refine_knots(x[::2])

    gd_segs = operations.decompose_curve(gd)
    rt_segs = rt.decompose_bezier()

    assert len(rt_segs) == len(gd_segs) == 3
    for rs, gs in zip(rt_segs, gd_segs):
        assert np.allclose(rs.ctrlpts, gs.ctrlpts, rtol=0.0, atol=1e-12)
        assert np.allclose(rs.weights, gs.weights, rtol=0.0, atol=1e-12)
        a, b = rs.domain
        us = np.linspace(a, b, 15, dtype=np.float64)
        assert np.allclose(rt.eval_batch(us), rs.eval_batch(us), rtol=0.0, atol=1e-12)


def test_a5_8_remove_knot_a5_9_elevate_a5_11_reduce_and_make_compatible():
    rt, _, _, _ = _sample_rational_cubic()

    for u, r in [(0.5, 1), (0.5, 2), (0.5, 3), (0.3, 2)]:
        ins = rt.insert_knot(u, r)
        rec, removed = ins.remove_knot(u, r, tol=1e-10)
        assert removed == r
        assert np.allclose(rec.knots, rt.knots, rtol=0.0, atol=1e-14)
        assert np.allclose(rec.ctrlpts, rt.ctrlpts, rtol=0.0, atol=1e-10)
        assert np.allclose(rec.weights, rt.weights, rtol=0.0, atol=1e-10)

    unchanged, count = rt.remove_knot(0.3, 1, tol=1e-10)
    assert count == 0
    assert np.array_equal(unchanged.ctrlpts, rt.ctrlpts)
    assert np.array_equal(unchanged.knots, rt.knots)

    neg_w = NurbsCurve(
        2,
        np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0], dtype=np.float64),
        np.array([10.0, 0.05, 0.05, 10.0], dtype=np.float64),
    )
    kept, removed_neg = neg_w.remove_knot(0.5, 1, tol=1e6)
    assert removed_neg == 0
    assert np.array_equal(kept.weights, neg_w.weights)

    e1 = rt.elevate_degree(1)
    e2 = rt.elevate_degree(2)
    e1_twice = e1.elevate_degree(1)
    assert e1.degree == 4
    assert e2.degree == 5
    assert e1.num_ctrlpts == rt.num_ctrlpts + 3
    assert e2.num_ctrlpts == rt.num_ctrlpts + 6
    assert np.allclose(e1_twice.ctrlpts, e2.ctrlpts, rtol=0.0, atol=1e-11)
    assert np.allclose(e1_twice.weights, e2.weights, rtol=0.0, atol=1e-11)
    assert np.allclose(e1_twice.knots, e2.knots, rtol=0.0, atol=1e-14)

    u_grid = np.linspace(0.0, 1.0, 41, dtype=np.float64)
    assert np.allclose(rt.eval_batch(u_grid), e2.eval_batch(u_grid), rtol=0.0, atol=1e-12)
    assert np.allclose(rt.eval_ders_batch(u_grid, 2), e2.eval_ders_batch(u_grid, 2), rtol=0.0, atol=1e-10)

    for p in range(3, 9):
        n_pts = p + 3
        t = np.arange(n_pts, dtype=np.float64)
        pts = np.column_stack([t, np.sin(0.7 * t), np.cos(0.4 * t)])
        w = 0.8 + 0.3 * np.abs(np.sin(1.1 * t))
        kv = rtgeomdl.generate_uniform_knots(p, n_pts)
        base = NurbsCurve(p, pts, kv, w)
        elev = base.elevate_degree(1)
        red, err = elev.degree_reduce(tol=1e-8)
        assert red.degree == p
        assert err < 1e-10
        assert np.allclose(base.eval_batch(u_grid), red.eval_batch(u_grid), rtol=0.0, atol=1e-10)

    s = math.sqrt(2.0) / 2.0
    arc = NurbsCurve(
        2,
        np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
        np.array([1.0, s, 1.0], dtype=np.float64),
    ).reparameterize_linear(2.0, 6.0)
    cubic_2d = NurbsCurve(
        3,
        np.array([[0.0, 0.0], [1.0, 2.0], [2.0, -1.0], [3.0, 1.0], [4.0, 0.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 0.0, 0.35, 1.0, 1.0, 1.0, 1.0], dtype=np.float64),
    )
    c_arc, c_cub = rtgeomdl.make_compatible([arc, cubic_2d])
    assert c_arc.degree == c_cub.degree == 3
    assert np.allclose(c_arc.knots, c_cub.knots, rtol=0.0, atol=1e-14)
    assert c_arc.is_rational and c_cub.is_rational
    assert np.allclose(
        arc.reparameterize_linear(0.0, 1.0).eval_batch(u_grid),
        c_arc.eval_batch(u_grid),
        rtol=0.0, atol=1e-12,
    )
    assert np.allclose(cubic_2d.eval_batch(u_grid), c_cub.eval_batch(u_grid), rtol=0.0, atol=1e-12)


def test_a12_1_clamp_unclamp_periodic_reverse_transform_and_mobius():
    p = 3
    base_pts = np.array(
        [[1.0, 0.0], [0.5, 1.2], [-0.8, 0.9], [-1.1, -0.6], [0.4, -1.0]],
        dtype=np.float64,
    )
    wrapped = np.vstack([base_pts, base_pts[:p]])
    kv_per = rtgeomdl.generate_periodic_knots(p, len(wrapped))
    assert rtgeomdl.is_periodic_knots(kv_per, p)
    periodic = NurbsCurve(p, wrapped, kv_per)
    assert periodic.is_periodic()

    clamped = periodic.clamp()
    assert clamped.is_clamped
    u_grid = np.linspace(0.0, 1.0, 41, dtype=np.float64)
    assert np.allclose(periodic.eval_batch(u_grid), clamped.eval_batch(u_grid), rtol=0.0, atol=1e-12)

    unclamped = clamped.unclamp()
    assert unclamped.is_periodic(1e-11)
    assert np.allclose(unclamped.ctrlpts, periodic.ctrlpts, rtol=0.0, atol=1e-11)
    assert np.allclose(unclamped.knots, periodic.knots, rtol=0.0, atol=1e-12)

    sp_unclamped = ScipyBSpline(unclamped.knots, unclamped.ctrlpts, p)
    assert np.allclose(sp_unclamped(u_grid), clamped.eval_batch(u_grid), rtol=0.0, atol=1e-12)

    rt, _, _, _ = _sample_rational_cubic()
    rt_dom = rt.reparameterize_linear(-2.5, 7.0)
    rev = rt_dom.reverse()
    a, b = rt_dom.domain
    us = np.linspace(a, b, 31, dtype=np.float64)
    assert np.allclose(rev.eval_batch(us), rt_dom.eval_batch((a + b) - us), rtol=0.0, atol=1e-12)
    rt_dyadic = rt.reparameterize_linear(-2.0, 6.0)
    rev2 = rt_dyadic.reverse().reverse()
    assert np.array_equal(rev2.ctrlpts, rt_dyadic.ctrlpts)
    assert np.array_equal(rev2.knots, rt_dyadic.knots)

    mat_aff = np.array([[0.8, -0.6, 0.1], [0.6, 0.8, -0.2], [0.0, 0.0, 0.0]], dtype=np.float64)
    trans = np.array([1.2, -0.7, 3.0], dtype=np.float64)
    aff = rt.transform_affine(mat_aff, trans)
    pts = rt.eval_batch(u_grid)
    assert np.allclose(aff.eval_batch(u_grid), pts @ mat_aff.T + trans, rtol=0.0, atol=1e-12)

    mat_proj = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.5, 1.0],
            [0.0, 0.0, 0.25, 2.0],
        ],
        dtype=np.float64,
    )
    nonrat = NurbsCurve(3, rt.ctrlpts, rt.knots)
    proj = nonrat.transform_projective(mat_proj)
    assert proj.is_rational
    p_in = nonrat.eval_batch(u_grid)
    hom = np.column_stack([p_in, np.ones(len(u_grid))]) @ mat_proj.T
    expected_proj = hom[:, :3] / hom[:, 3:4]
    assert np.allclose(proj.eval_batch(u_grid), expected_proj, rtol=0.0, atol=1e-12)

    bad_proj = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0, 0.5],
        ],
        dtype=np.float64,
    )
    with pytest.raises(ValueError, match="weight"):
        nonrat.transform_projective(bad_proj)

    ma, mb, mg, md = 2.2, 0.1, 0.8, 1.3
    mob = rt.reparameterize_mobius(ma, mb, mg, md)
    s0, s1 = mob.domain
    ss = np.linspace(s0, s1, 31, dtype=np.float64)
    uu = (ma * ss + mb) / (mg * ss + md)
    assert np.allclose(mob.eval_batch(ss), rt.eval_batch(uu), rtol=0.0, atol=1e-12)

    mob_nonrat = nonrat.reparameterize_mobius(ma, mb, mg, md)
    assert mob_nonrat.is_rational
    assert np.allclose(mob_nonrat.eval_batch(ss), nonrat.eval_batch(uu), rtol=0.0, atol=1e-12)

    with pytest.raises(ValueError, match="Mobius"):
        rt.reparameterize_mobius(1.0, 0.0, 0.0, -1.0)
    with pytest.raises(ValueError, match="pole"):
        rt.reparameterize_mobius(0.3, 0.0, 1.0, 1.0)

    lin_mob = nonrat.reparameterize_mobius(2.0, 0.5, 0.0, 1.0)
    assert not lin_mob.is_rational

    ca = NurbsCurve(
        3,
        np.array([[0.0, 0.0], [1.0, 1.5], [2.0, -0.5], [3.0, 1.2], [4.0, 0.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 0.0, 0.500_000_1, 1.0, 1.0, 1.0, 1.0], dtype=np.float64),
    )
    cb = NurbsCurve(
        2,
        np.array([[0.0, 1.0], [1.2, 2.4], [2.6, 0.4], [4.0, 1.0]], dtype=np.float64),
        np.array([2.0, 2.0, 2.0, 4.0, 6.0, 6.0, 6.0], dtype=np.float64),
        np.array([1.0, 0.85, 1.3, 1.0], dtype=np.float64),
    )
    ab = rtgeomdl.make_compatible([ca, cb], knot_tol=1e-5)
    ba = rtgeomdl.make_compatible([cb, ca], knot_tol=1e-5)
    assert ab[0].degree == 3 and ab[1].degree == 3
    assert np.array_equal(ab[0].knots, ab[1].knots)
    assert np.array_equal(ab[0].knots, ba[0].knots)
    assert np.array_equal(ba[0].knots, ba[1].knots)
    assert ab[0].is_rational and ab[1].is_rational
    assert np.allclose(ab[0].eval_batch(u_grid), ca.eval_batch(u_grid), rtol=0.0, atol=1e-5)
    assert np.allclose(
        ab[1].eval_batch(u_grid),
        cb.reparameterize_linear(0.0, 1.0).eval_batch(u_grid),
        rtol=0.0, atol=1e-5,
    )

    elev20 = NurbsCurve(
        2,
        np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
        np.array([1.0, math.sqrt(2.0) / 2.0, 1.0], dtype=np.float64),
    ).elevate_degree(18)
    assert elev20.degree == 20
    assert np.allclose(np.linalg.norm(elev20.eval_batch(u_grid), axis=1), 1.0, rtol=0.0, atol=1e-12)
