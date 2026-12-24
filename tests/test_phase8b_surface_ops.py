from __future__ import annotations

import math

import numpy as np
import pytest
from geomdl import BSpline as geomdl_BSpline
from geomdl import NURBS as geomdl_NURBS
from geomdl import operations as geomdl_operations

import rtgeomdl as rg
from rtgeomdl.compat import BSpline as compat_BSpline
from rtgeomdl.compat import NURBS as compat_NURBS
from rtgeomdl.compat import operations as compat_operations


def _make_bspline_surface() -> tuple[rg.NurbsSurface, geomdl_BSpline.Surface]:
    nu, nv = 5, 6
    ctrlpts = np.zeros((nu, nv, 3), dtype=np.float64)
    for i in range(nu):
        for j in range(nv):
            x = 1.1 * float(i) + 0.12 * math.sin(float(j))
            y = 0.85 * float(j) + 0.08 * float(i)
            z = 0.45 * math.sin(0.8 * float(i) + 0.6 * float(j)) + 0.05 * float(i * j)
            ctrlpts[i, j] = [x, y, z]
    knots_u = np.array([0.0, 0.0, 0.0, 0.35, 0.72, 1.0, 1.0, 1.0], dtype=np.float64)
    knots_v = np.array([0.0, 0.0, 0.0, 0.0, 0.4, 0.78, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    rt_srf = rg.NurbsSurface(2, 3, ctrlpts, knots_u, knots_v)
    g_srf = geomdl_BSpline.Surface()
    g_srf.degree_u = 2
    g_srf.degree_v = 3
    g_srf.ctrlpts2d = ctrlpts.tolist()
    g_srf.knotvector_u = knots_u.tolist()
    g_srf.knotvector_v = knots_v.tolist()
    return rt_srf, g_srf


def _make_rational_surface() -> tuple[rg.NurbsSurface, geomdl_NURBS.Surface]:
    nu, nv = 5, 5
    ctrlpts = np.zeros((nu, nv, 3), dtype=np.float64)
    weights = np.zeros((nu, nv), dtype=np.float64)
    for i in range(nu):
        for j in range(nv):
            x = 1.3 * float(i) - 0.1 * float(j)
            y = 0.9 * float(j) + 0.15 * math.cos(float(i))
            z = 0.6 * math.cos(0.7 * float(i) - 0.5 * float(j)) + 0.2 * float(i)
            ctrlpts[i, j] = [x, y, z]
            weights[i, j] = 0.75 + 0.25 * float(i) + 0.18 * float(j)
    knots_u = np.array([0.0, 0.0, 0.0, 0.3, 0.7, 1.0, 1.0, 1.0], dtype=np.float64)
    knots_v = np.array([0.0, 0.0, 0.0, 0.0, 0.55, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    rt_srf = rg.NurbsSurface(2, 3, ctrlpts, knots_u, knots_v, weights)
    g_srf = geomdl_NURBS.Surface()
    g_srf.degree_u = 2
    g_srf.degree_v = 3
    g_srf.ctrlpts_size_u = nu
    g_srf.ctrlpts_size_v = nv
    g_srf.ctrlpts = ctrlpts.reshape(-1, 3).tolist()
    g_srf.weights = weights.reshape(-1).tolist()
    g_srf.knotvector_u = knots_u.tolist()
    g_srf.knotvector_v = knots_v.tolist()
    return rt_srf, g_srf


def _make_unclamped_rational_surface() -> rg.NurbsSurface:
    nu, nv = 6, 5
    ctrlpts = np.zeros((nu, nv, 3), dtype=np.float64)
    weights = np.zeros((nu, nv), dtype=np.float64)
    for i in range(nu):
        for j in range(nv):
            ctrlpts[i, j] = [
                float(i) * 1.1,
                float(j) * 0.9,
                0.5 * math.sin(0.6 * float(i)) + 0.4 * math.cos(0.7 * float(j)),
            ]
            weights[i, j] = 1.0 + 0.15 * float(i) + 0.1 * float(j)
    knots_u = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    knots_v = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0], dtype=np.float64)
    return rg.NurbsSurface(2, 3, ctrlpts, knots_u, knots_v, weights)


def _assert_surface_geometry_close(
    a: rg.NurbsSurface,
    b: rg.NurbsSurface,
    atol: float = 1e-12,
    nu: int = 11,
    nv: int = 11,
) -> None:
    u0, u1 = a.domain_u
    v0, v1 = a.domain_v
    assert a.domain_u == pytest.approx(b.domain_u, abs=1e-13)
    assert a.domain_v == pytest.approx(b.domain_v, abs=1e-13)
    us = np.ascontiguousarray(np.linspace(u0, u1, nu), dtype=np.float64)
    vs = np.ascontiguousarray(np.linspace(v0, v1, nv), dtype=np.float64)
    ga = a.eval_grid(us, vs)
    gb = b.eval_grid(us, vs)
    assert np.allclose(ga, gb, atol=atol, rtol=0)


def _to_compat_surface(srf: rg.NurbsSurface) -> compat_BSpline.Surface:
    if srf.is_rational:
        return compat_NURBS.Surface.from_rtgeomdl(srf)
    return compat_BSpline.Surface.from_rtgeomdl(srf)


def test_insert_knot_uv_invariance_geomdl_parity_and_errors():
    rat_rt, rat_g = _make_rational_surface()
    bs_rt, _ = _make_bspline_surface()

    ins_u = rat_rt.insert_knot_u(0.5, 2)
    assert ins_u.num_ctrlpts_u == rat_rt.num_ctrlpts_u + 2
    assert ins_u.num_ctrlpts_v == rat_rt.num_ctrlpts_v
    _assert_surface_geometry_close(rat_rt, ins_u, atol=1e-12)

    ins_v = rat_rt.insert_knot_v(0.25, 2)
    assert ins_v.num_ctrlpts_u == rat_rt.num_ctrlpts_u
    assert ins_v.num_ctrlpts_v == rat_rt.num_ctrlpts_v + 2
    _assert_surface_geometry_close(rat_rt, ins_v, atol=1e-12)

    ins_bs = bs_rt.insert_knot_u(0.5).insert_knot_v(0.2)
    _assert_surface_geometry_close(bs_rt, ins_bs, atol=1e-12)

    g_copy = geomdl_operations.insert_knot(rat_g, [0.5, 0.25], [2, 2], inplace=False)
    rt_both = rat_rt.insert_knot_u(0.5, 2).insert_knot_v(0.25, 2)
    assert np.allclose(rt_both.knots_u, np.array(g_copy.knotvector_u), atol=1e-12, rtol=0)
    assert np.allclose(rt_both.knots_v, np.array(g_copy.knotvector_v), atol=1e-12, rtol=0)
    us = np.linspace(0.0, 1.0, 7)
    vs = np.linspace(0.0, 1.0, 7)
    for u in us:
        for v in vs:
            p_rt = rt_both.eval(float(u), float(v))
            p_g = np.array(g_copy.evaluate_single((float(u), float(v))), dtype=np.float64)
            assert np.allclose(p_rt, p_g, atol=1e-9, rtol=0)

    noop_u0 = rat_rt.insert_knot_u(0.0, 1)
    noop_u1 = rat_rt.insert_knot_u(1.0, 2)
    noop_v0 = rat_rt.insert_knot_v(0.0, 1)
    noop_v1 = rat_rt.insert_knot_v(1.0, 1)
    assert np.array_equal(noop_u0.ctrlpts, rat_rt.ctrlpts)
    assert np.array_equal(noop_u1.ctrlpts, rat_rt.ctrlpts)
    assert np.array_equal(noop_v0.ctrlpts, rat_rt.ctrlpts)
    assert np.array_equal(noop_v1.ctrlpts, rat_rt.ctrlpts)

    with pytest.raises(rg.NurbsError):
        rat_rt.insert_knot_u(0.3, 2)
    with pytest.raises(rg.NurbsError):
        rat_rt.insert_knot_v(0.55, 3)
    with pytest.raises(rg.DomainError):
        rat_rt.insert_knot_u(-0.1, 1)
    with pytest.raises(rg.DomainError):
        rat_rt.insert_knot_v(1.2, 1)


def test_refine_knots_invariance_equivalence_asymmetric_and_empty():
    rat_rt, _ = _make_rational_surface()
    add_u = np.array([0.15, 0.45, 0.45, 0.85], dtype=np.float64)
    add_v = np.array([0.2, 0.55, 0.82], dtype=np.float64)

    ref_u = rat_rt.refine_knots_u(add_u)
    ref_v = rat_rt.refine_knots_v(add_v)
    ref_uv = rat_rt.refine_knots(add_u, add_v)
    _assert_surface_geometry_close(rat_rt, ref_u, atol=1e-12)
    _assert_surface_geometry_close(rat_rt, ref_v, atol=1e-12)
    _assert_surface_geometry_close(rat_rt, ref_uv, atol=1e-12)

    seq = rat_rt
    for u in add_u:
        seq = seq.insert_knot_u(float(u), 1)
    for v in add_v:
        seq = seq.insert_knot_v(float(v), 1)
    assert np.allclose(ref_uv.knots_u, seq.knots_u, atol=1e-14, rtol=0)
    assert np.allclose(ref_uv.knots_v, seq.knots_v, atol=1e-14, rtol=0)
    assert np.allclose(ref_uv.ctrlpts, seq.ctrlpts, atol=1e-12, rtol=0)
    assert ref_uv.weights is not None and seq.weights is not None
    assert np.allclose(ref_uv.weights, seq.weights, atol=1e-12, rtol=0)

    empty = np.array([], dtype=np.float64)
    assert np.array_equal(rat_rt.refine_knots_u(empty).ctrlpts, rat_rt.ctrlpts)
    assert np.array_equal(rat_rt.refine_knots_v(empty).ctrlpts, rat_rt.ctrlpts)
    assert np.array_equal(rat_rt.refine_knots().ctrlpts, rat_rt.ctrlpts)
    assert np.allclose(rat_rt.refine_knots(new_knots_u=add_u).ctrlpts, ref_u.ctrlpts, atol=1e-14, rtol=0)
    assert np.allclose(rat_rt.refine_knots(new_knots_v=add_v).ctrlpts, ref_v.ctrlpts, atol=1e-14, rtol=0)


def test_split_uv_clamped_unclamped_and_geomdl_parity():
    rat_rt, rat_g = _make_rational_surface()
    u_split, v_split = 0.42, 0.61

    lu, ru = rat_rt.split_u(u_split)
    assert lu.domain_u == pytest.approx((0.0, u_split), abs=1e-14)
    assert ru.domain_u == pytest.approx((u_split, 1.0), abs=1e-14)
    vs = np.linspace(0.0, 1.0, 9, dtype=np.float64)
    ul = np.linspace(0.0, u_split, 7, dtype=np.float64)
    ur = np.linspace(u_split, 1.0, 7, dtype=np.float64)
    assert np.allclose(lu.eval_grid(ul, vs), rat_rt.eval_grid(ul, vs), atol=1e-12, rtol=0)
    assert np.allclose(ru.eval_grid(ur, vs), rat_rt.eval_grid(ur, vs), atol=1e-12, rtol=0)

    lv, rv = rat_rt.split_v(v_split)
    assert lv.domain_v == pytest.approx((0.0, v_split), abs=1e-14)
    assert rv.domain_v == pytest.approx((v_split, 1.0), abs=1e-14)
    us = np.linspace(0.0, 1.0, 9, dtype=np.float64)
    vl = np.linspace(0.0, v_split, 7, dtype=np.float64)
    vr = np.linspace(v_split, 1.0, 7, dtype=np.float64)
    assert np.allclose(lv.eval_grid(us, vl), rat_rt.eval_grid(us, vl), atol=1e-12, rtol=0)
    assert np.allclose(rv.eval_grid(us, vr), rat_rt.eval_grid(us, vr), atol=1e-12, rtol=0)

    unclamped = _make_unclamped_rational_surface()
    u0, u1 = unclamped.domain_u
    v0, v1 = unclamped.domain_v
    um = 0.5 * (u0 + u1)
    vm = 0.5 * (v0 + v1)
    ulu, uru = unclamped.split_u(um)
    assert np.allclose(
        ulu.eval_grid(np.linspace(u0, um, 6), np.linspace(v0, v1, 6)),
        unclamped.eval_grid(np.linspace(u0, um, 6), np.linspace(v0, v1, 6)),
        atol=1e-12, rtol=0,
    )
    assert np.allclose(
        uru.eval_grid(np.linspace(um, u1, 6), np.linspace(v0, v1, 6)),
        unclamped.eval_grid(np.linspace(um, u1, 6), np.linspace(v0, v1, 6)),
        atol=1e-12, rtol=0,
    )
    ulv, urv = unclamped.split_v(vm)
    assert np.allclose(
        ulv.eval_grid(np.linspace(u0, u1, 6), np.linspace(v0, vm, 6)),
        unclamped.eval_grid(np.linspace(u0, u1, 6), np.linspace(v0, vm, 6)),
        atol=1e-12, rtol=0,
    )
    assert np.allclose(
        urv.eval_grid(np.linspace(u0, u1, 6), np.linspace(vm, v1, 6)),
        unclamped.eval_grid(np.linspace(u0, u1, 6), np.linspace(vm, v1, 6)),
        atol=1e-12, rtol=0,
    )

    c_rat = _to_compat_surface(rat_rt)
    c_u = compat_operations.split_surface_u(c_rat, u_split)
    g_u = geomdl_operations.split_surface_u(rat_g, u_split)
    c_v = compat_operations.split_surface_v(c_rat, v_split)
    g_v = geomdl_operations.split_surface_v(rat_g, v_split)
    for cs, gs in (*zip(c_u, g_u), *zip(c_v, g_v)):
        assert cs.domain == [(0.0, 1.0), (0.0, 1.0)]
        for u in (0.0, 0.35, 0.7, 1.0):
            for v in (0.0, 0.4, 0.8, 1.0):
                assert np.allclose(
                    cs.evaluate_single((u, v)),
                    gs.evaluate_single((u, v)),
                    atol=1e-9, rtol=0,
                )

    with pytest.raises(rg.DomainError):
        rat_rt.split_u(0.0)
    with pytest.raises(rg.DomainError):
        rat_rt.split_v(1.0)


def test_decompose_bezier_structure_invariance_geomdl_parity_and_unclamped():
    rat_rt, rat_g = _make_rational_surface()
    patches = rat_rt.decompose_bezier()
    n_bu, n_bv = 3, 2
    assert len(patches) == n_bu
    assert all(len(row) == n_bv for row in patches)

    for i in range(n_bu):
        for j in range(n_bv):
            patch = patches[i][j]
            assert patch.degree_u == rat_rt.degree_u
            assert patch.degree_v == rat_rt.degree_v
            assert patch.num_ctrlpts_u == rat_rt.degree_u + 1
            assert patch.num_ctrlpts_v == rat_rt.degree_v + 1
            u0, u1 = patch.domain_u
            v0, v1 = patch.domain_v
            us = np.linspace(u0, u1, 5, dtype=np.float64)
            vs = np.linspace(v0, v1, 5, dtype=np.float64)
            assert np.allclose(patch.eval_grid(us, vs), rat_rt.eval_grid(us, vs), atol=1e-12, rtol=0)

    for i in range(n_bu - 1):
        for j in range(n_bv):
            assert np.allclose(patches[i][j].ctrlpts[-1, :, :], patches[i + 1][j].ctrlpts[0, :, :], atol=1e-12, rtol=0)
    for i in range(n_bu):
        for j in range(n_bv - 1):
            assert np.allclose(patches[i][j].ctrlpts[:, -1, :], patches[i][j + 1].ctrlpts[:, 0, :], atol=1e-12, rtol=0)

    g_patches = geomdl_operations.decompose_surface(rat_g)
    c_patches = compat_operations.decompose_surface(_to_compat_surface(rat_rt))
    assert len(c_patches) == len(g_patches) == n_bu * n_bv
    for cp, gp in zip(c_patches, g_patches):
        assert cp.domain == [(0.0, 1.0), (0.0, 1.0)]
        assert np.allclose(np.array(cp.ctrlpts), np.array(gp.ctrlpts), atol=1e-9, rtol=0)
        for u in (0.0, 0.3, 0.75, 1.0):
            for v in (0.0, 0.45, 0.85, 1.0):
                assert np.allclose(
                    cp.evaluate_single((u, v)),
                    gp.evaluate_single((u, v)),
                    atol=1e-9, rtol=0,
                )

    unclamped = _make_unclamped_rational_surface()
    with pytest.raises(rg.NurbsError):
        unclamped.decompose_bezier()


def test_elevate_degree_uv_structure_invariance_and_bezier_crosscheck():
    rat_rt, _ = _make_rational_surface()
    bs_rt, _ = _make_bspline_surface()

    for srf in (bs_rt, rat_rt):
        eu = srf.elevate_degree_u(2)
        assert eu.degree_u == srf.degree_u + 2
        assert eu.degree_v == srf.degree_v
        assert eu.num_ctrlpts_u == srf.num_ctrlpts_u + 2 * 3
        assert eu.num_ctrlpts_v == srf.num_ctrlpts_v
        _assert_surface_geometry_close(srf, eu, atol=1e-12)

        ev = srf.elevate_degree_v(1)
        assert ev.degree_u == srf.degree_u
        assert ev.degree_v == srf.degree_v + 1
        _assert_surface_geometry_close(srf, ev, atol=1e-12)

        noop_u = srf.elevate_degree_u(0)
        noop_v = srf.elevate_degree_v(0)
        assert np.array_equal(noop_u.ctrlpts, srf.ctrlpts)
        assert np.array_equal(noop_v.ctrlpts, srf.ctrlpts)

    elev_then_decomp = rat_rt.elevate_degree_u(1).elevate_degree_v(2).decompose_bezier()
    decomp_then_elev = [
        [p.elevate_degree_u(1).elevate_degree_v(2) for p in row]
        for row in rat_rt.decompose_bezier()
    ]
    for row_a, row_b in zip(elev_then_decomp, decomp_then_elev):
        for pa, pb in zip(row_a, row_b):
            assert np.allclose(pa.ctrlpts, pb.ctrlpts, atol=1e-11, rtol=0)
            assert pa.weights is not None and pb.weights is not None
            assert np.allclose(pa.weights, pb.weights, atol=1e-11, rtol=0)

    unclamped = _make_unclamped_rational_surface()
    with pytest.raises(rg.NurbsError):
        unclamped.elevate_degree_u(1)
    with pytest.raises(rg.NurbsError):
        unclamped.elevate_degree_v(0)


def test_remove_knot_uv_roundtrip_perturbation_block_and_noops():
    bs_rt, _ = _make_bspline_surface()
    rat_rt, _ = _make_rational_surface()

    for srf in (bs_rt, rat_rt):
        ins_u = srf.insert_knot_u(0.5, 2)
        rec_u, rem_u = ins_u.remove_knot_u(0.5, num=2, tol=1e-11)
        assert rem_u == 2
        assert np.allclose(rec_u.ctrlpts, srf.ctrlpts, atol=1e-11, rtol=0)
        assert np.allclose(rec_u.knots_u, srf.knots_u, atol=1e-14, rtol=0)
        _assert_surface_geometry_close(srf, rec_u, atol=1e-12)

        ins_v = srf.insert_knot_v(0.25, 2)
        rec_v, rem_v = ins_v.remove_knot_v(0.25, num=2, tol=1e-11)
        assert rem_v == 2
        assert np.allclose(rec_v.ctrlpts, srf.ctrlpts, atol=1e-11, rtol=0)
        assert np.allclose(rec_v.knots_v, srf.knots_v, atol=1e-14, rtol=0)
        _assert_surface_geometry_close(srf, rec_v, atol=1e-12)

    ins_u = rat_rt.insert_knot_u(0.5, 1)
    perturbed_cp = ins_u.ctrlpts.copy()
    perturbed_cp[2, 3, 2] += 0.25
    perturbed = rg.NurbsSurface(
        ins_u.degree_u,
        ins_u.degree_v,
        perturbed_cp,
        ins_u.knots_u,
        ins_u.knots_v,
        ins_u.weights,
    )
    blocked_u, rem_blocked_u = perturbed.remove_knot_u(0.5, num=1, tol=1e-6)
    assert rem_blocked_u == 0
    assert np.array_equal(blocked_u.ctrlpts, perturbed.ctrlpts)
    assert np.array_equal(blocked_u.knots_u, perturbed.knots_u)
    assert blocked_u.weights is not None and perturbed.weights is not None
    assert np.array_equal(blocked_u.weights, perturbed.weights)

    ins_v = rat_rt.insert_knot_v(0.25, 1)
    perturbed_v_cp = ins_v.ctrlpts.copy()
    perturbed_v_cp[1, 2, 1] -= 0.3
    perturbed_v = rg.NurbsSurface(
        ins_v.degree_u,
        ins_v.degree_v,
        perturbed_v_cp,
        ins_v.knots_u,
        ins_v.knots_v,
        ins_v.weights,
    )
    blocked_v, rem_blocked_v = perturbed_v.remove_knot_v(0.25, num=1, tol=1e-6)
    assert rem_blocked_v == 0
    assert np.array_equal(blocked_v.ctrlpts, perturbed_v.ctrlpts)

    for u_noop in (0.0, 1.0, 0.41):
        out, rem = rat_rt.remove_knot_u(u_noop, num=1, tol=1e-12)
        assert rem == 0
        assert np.array_equal(out.ctrlpts, rat_rt.ctrlpts)
    for v_noop in (0.0, 1.0, 0.33):
        out, rem = rat_rt.remove_knot_v(v_noop, num=1, tol=1e-12)
        assert rem == 0
        assert np.array_equal(out.ctrlpts, rat_rt.ctrlpts)


def test_degree_reduce_uv_roundtrip_perturbation_and_degree_one():
    bs_rt, _ = _make_bspline_surface()
    rat_rt, _ = _make_rational_surface()

    for base in (bs_rt, rat_rt):
        base_v = base.swap_uv()
        for target_deg in range(3, 7):
            srf_u = base.elevate_degree_u(target_deg - base.degree_u)
            assert srf_u.degree_u == target_deg
            red_u, err_u = srf_u.degree_reduce_u(tol=1e-9)
            assert red_u.degree_u == target_deg - 1
            assert err_u < 1e-11
            _assert_surface_geometry_close(srf_u, red_u, atol=1e-11)

            srf_v = base_v.elevate_degree_v(target_deg - base_v.degree_v)
            assert srf_v.degree_v == target_deg
            red_v, err_v = srf_v.degree_reduce_v(tol=1e-9)
            assert red_v.degree_v == target_deg - 1
            assert err_v < 1e-11
            _assert_surface_geometry_close(srf_v, red_v, atol=1e-11)

    elev = rat_rt.elevate_degree_u(1)
    bad_cp = elev.ctrlpts.copy()
    bad_cp[2, 2, 0] += 0.35
    bad_srf = rg.NurbsSurface(
        elev.degree_u,
        elev.degree_v,
        bad_cp,
        elev.knots_u,
        elev.knots_v,
        elev.weights,
    )
    with pytest.raises(rg.ConvergenceError):
        bad_srf.degree_reduce_u(tol=1e-8)

    elev_v = rat_rt.elevate_degree_v(1)
    bad_v_cp = elev_v.ctrlpts.copy()
    bad_v_cp[1, 2, 2] -= 0.4
    bad_v_srf = rg.NurbsSurface(
        elev_v.degree_u,
        elev_v.degree_v,
        bad_v_cp,
        elev_v.knots_u,
        elev_v.knots_v,
        elev_v.weights,
    )
    with pytest.raises(rg.ConvergenceError):
        bad_v_srf.degree_reduce_v(tol=1e-8)

    cp11 = np.array(
        [[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0], [1.0, 1.0, 0.5]]],
        dtype=np.float64,
    )
    k1 = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    bilin = rg.NurbsSurface(1, 1, cp11, k1, k1)
    with pytest.raises(rg.NurbsError):
        bilin.degree_reduce_u(tol=1e-6)
    with pytest.raises(rg.NurbsError):
        bilin.degree_reduce_v(tol=1e-6)


def test_clamp_unclamp_periodic_asymmetric_deg1_and_nonpositive_weight():
    bs_rt, _ = _make_bspline_surface()
    mild_w = np.ones((bs_rt.num_ctrlpts_u, bs_rt.num_ctrlpts_v), dtype=np.float64)
    for i in range(bs_rt.num_ctrlpts_u):
        for j in range(bs_rt.num_ctrlpts_v):
            mild_w[i, j] = 1.0 + 0.04 * float(i) + 0.03 * float(j)
    rat_mild = rg.NurbsSurface(
        bs_rt.degree_u,
        bs_rt.degree_v,
        bs_rt.ctrlpts,
        bs_rt.knots_u,
        bs_rt.knots_v,
        mild_w,
    )

    for srf in (bs_rt, rat_mild):
        unclamped = srf.unclamp()
        assert not unclamped.is_clamped_u
        assert not unclamped.is_clamped_v
        _assert_surface_geometry_close(srf, unclamped, atol=1e-12)

        reclamped = unclamped.clamp()
        assert reclamped.is_clamped_u
        assert reclamped.is_clamped_v
        _assert_surface_geometry_close(srf, reclamped, atol=1e-12)
        assert np.allclose(reclamped.ctrlpts, srf.ctrlpts, atol=1e-11, rtol=0)

        asym_u = srf.unclamp_u()
        assert not asym_u.is_clamped_u
        assert asym_u.is_clamped_v
        _assert_surface_geometry_close(srf, asym_u, atol=1e-12)
        assert asym_u.clamp_u().is_clamped_u

        asym_v = srf.unclamp_v()
        assert asym_v.is_clamped_u
        assert not asym_v.is_clamped_v
        _assert_surface_geometry_close(srf, asym_v, atol=1e-12)
        assert asym_v.clamp_v().is_clamped_v

    cp_d1 = np.array(
        [
            [[0.0, 0.0, 0.0], [0.0, 1.0, 0.2], [0.0, 2.0, 0.0]],
            [[1.0, 0.0, 0.3], [1.0, 1.0, 0.6], [1.0, 2.0, 0.1]],
            [[2.0, 0.0, 0.0], [2.0, 1.0, 0.1], [2.0, 2.0, -0.2]],
        ],
        dtype=np.float64,
    )
    k_d1 = np.array([0.0, 0.0, 0.5, 1.0, 1.0], dtype=np.float64)
    srf_d1 = rg.NurbsSurface(1, 1, cp_d1, k_d1, k_d1)
    srf_d1_un = srf_d1.unclamp()
    _assert_surface_geometry_close(srf_d1, srf_d1_un, atol=1e-12)
    _assert_surface_geometry_close(srf_d1, srf_d1_un.clamp(), atol=1e-12)

    p, q = 2, 2
    base_u = 4
    nu_p = base_u + p
    nv_p = 4
    cp_per = np.zeros((nu_p, nv_p, 3), dtype=np.float64)
    for i in range(nu_p):
        theta = 2.0 * math.pi * float(i % base_u) / float(base_u)
        for j in range(nv_p):
            cp_per[i, j] = [math.cos(theta), math.sin(theta), float(j)]
    ku_per = rg.generate_periodic_knots(p, nu_p)
    kv_clamp = rg.generate_uniform_knots(q, nv_p)
    per_u_srf = rg.NurbsSurface(p, q, cp_per, ku_per, kv_clamp)
    assert per_u_srf.is_periodic_u()
    assert not per_u_srf.is_periodic_v()
    assert not bs_rt.is_periodic_u()
    assert not bs_rt.is_periodic_v()

    per_v_srf = per_u_srf.swap_uv()
    assert per_v_srf.is_periodic_v()
    assert not per_v_srf.is_periodic_u()

    cp_bad_w = np.zeros((4, 3, 3), dtype=np.float64)
    for i in range(4):
        for j in range(3):
            cp_bad_w[i, j] = [float(i), float(j), 0.0]
    w_bad = np.array(
        [[1.0, 1.0, 1.0], [10.0, 10.0, 10.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
        dtype=np.float64,
    )
    ku_bad = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
    kv_bad = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    srf_bad_w = rg.NurbsSurface(2, 2, cp_bad_w, ku_bad, kv_bad, w_bad)
    with pytest.raises(rg.NurbsError):
        srf_bad_w.unclamp_u()
    with pytest.raises(rg.NurbsError):
        srf_bad_w.swap_uv().unclamp_v()


def test_canonicalize_surface_and_curve_for_exchange():
    unclamped = _make_unclamped_rational_surface()
    canon = rg.canonicalize_surface_for_exchange(unclamped)
    assert canon.is_clamped_u
    assert canon.is_clamped_v
    assert canon.domain_u == (0.0, 1.0)
    assert canon.domain_v == (0.0, 1.0)
    assert canon.weights is not None
    assert canon.weights[0, 0] == pytest.approx(1.0, abs=1e-15)

    u0, u1 = unclamped.domain_u
    v0, v1 = unclamped.domain_v
    ts = np.linspace(0.0, 1.0, 9, dtype=np.float64)
    us_orig = np.ascontiguousarray(u0 + ts * (u1 - u0), dtype=np.float64)
    vs_orig = np.ascontiguousarray(v0 + ts * (v1 - v0), dtype=np.float64)
    assert np.allclose(unclamped.eval_grid(us_orig, vs_orig), canon.eval_grid(ts, ts), atol=1e-11, rtol=0)

    const_w = np.full((unclamped.num_ctrlpts_u, unclamped.num_ctrlpts_v), 7.5, dtype=np.float64)
    srf_const = rg.NurbsSurface(
        unclamped.degree_u,
        unclamped.degree_v,
        unclamped.ctrlpts,
        unclamped.knots_u,
        unclamped.knots_v,
        const_w,
    )
    canon_const = rg.canonicalize_surface_for_exchange(srf_const)
    assert canon_const.weights is None
    assert not canon_const.is_rational
    assert np.allclose(srf_const.eval_grid(us_orig, vs_orig), canon_const.eval_grid(ts, ts), atol=1e-11, rtol=0)

    jitter_w = np.full_like(const_w, 100.0)
    jitter_w[0, 0] = 100.0 + 5e-11
    srf_jitter = rg.NurbsSurface(
        unclamped.degree_u,
        unclamped.degree_v,
        unclamped.ctrlpts,
        unclamped.knots_u,
        unclamped.knots_v,
        jitter_w,
    )
    assert rg.canonicalize_surface_for_exchange(srf_jitter).weights is None

    bs_clamped, _ = _make_bspline_surface()
    tiny_nonconst_w = np.full(
        (bs_clamped.num_ctrlpts_u, bs_clamped.num_ctrlpts_v),
        1e-13,
        dtype=np.float64,
    )
    tiny_nonconst_w[1, 1] = 2e-13
    srf_tiny = rg.NurbsSurface(
        bs_clamped.degree_u,
        bs_clamped.degree_v,
        bs_clamped.ctrlpts,
        bs_clamped.knots_u,
        bs_clamped.knots_v,
        tiny_nonconst_w,
    )
    canon_tiny = rg.canonicalize_surface_for_exchange(srf_tiny)
    assert canon_tiny.weights is not None
    assert canon_tiny.is_rational
    assert canon_tiny.weights[0, 0] == pytest.approx(1.0, abs=1e-15)
    assert canon_tiny.weights[1, 1] == pytest.approx(2.0, rel=1e-12)
    _assert_surface_geometry_close(srf_tiny, canon_tiny, atol=1e-12)

    crv_cp = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 1.0], [3.0, 0.0]], dtype=np.float64)
    crv_kv = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
    crv_const = rg.NurbsCurve(2, crv_cp, crv_kv, np.full(4, 7.5, dtype=np.float64))
    crv_const_c = rg.canonicalize_curve_for_exchange(crv_const)
    assert crv_const_c.weights is None
    assert np.allclose(crv_const.eval_batch(ts), crv_const_c.eval_batch(ts), atol=1e-12, rtol=0)

    crv_tiny = rg.NurbsCurve(
        2,
        crv_cp,
        crv_kv,
        np.array([1e-13, 2e-13, 1e-13, 1e-13], dtype=np.float64),
    )
    crv_tiny_c = rg.canonicalize_curve_for_exchange(crv_tiny)
    assert crv_tiny_c.weights is not None
    assert crv_tiny_c.weights[0] == pytest.approx(1.0, abs=1e-15)
    assert crv_tiny_c.weights[1] == pytest.approx(2.0, rel=1e-12)

    with pytest.raises(rg.DomainError):
        rg.canonicalize_surface_for_exchange(unclamped, knot_tol=-1e-6)


def test_reverse_swap_reparam_transforms_iso_and_f_contiguous():
    rat_rt, _ = _make_rational_surface()

    rev_u = rat_rt.reverse_u()
    rev_v = rat_rt.reverse_v()
    for u in (0.0, 0.27, 0.63, 1.0):
        for v in (0.0, 0.31, 0.84, 1.0):
            assert np.allclose(rev_u.eval(u, v), rat_rt.eval(1.0 - u, v), atol=1e-12, rtol=0)
            assert np.allclose(rev_v.eval(u, v), rat_rt.eval(u, 1.0 - v), atol=1e-12, rtol=0)

    swapped = rat_rt.swap_uv()
    assert swapped.degree_u == rat_rt.degree_v
    assert swapped.degree_v == rat_rt.degree_u
    for u in (0.0, 0.27, 0.63, 1.0):
        for v in (0.0, 0.31, 0.84, 1.0):
            assert np.allclose(swapped.eval(v, u), rat_rt.eval(u, v), atol=1e-12, rtol=0)

    rep = rat_rt.reparameterize_linear_u(-2.0, 6.0).reparameterize_linear_v(3.0, 11.0)
    assert rep.domain_u == pytest.approx((-2.0, 6.0), abs=1e-14)
    assert rep.domain_v == pytest.approx((3.0, 11.0), abs=1e-14)
    for t in (0.0, 0.3, 0.75, 1.0):
        assert np.allclose(
            rep.eval(-2.0 + 8.0 * t, 3.0 + 8.0 * t),
            rat_rt.eval(t, t),
            atol=1e-12, rtol=0,
        )

    angle = 0.6
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 2.0]], dtype=np.float64)
    trans = np.array([1.5, -2.0, 0.75], dtype=np.float64)
    aff = rat_rt.transform_affine(rot, trans)
    for u in (0.15, 0.55, 0.9):
        for v in (0.2, 0.7):
            expected = rot @ rat_rt.eval(u, v) + trans
            assert np.allclose(aff.eval(u, v), expected, atol=1e-12, rtol=0)

    proj_mat = np.array(
        [
            [1.0, 0.0, 0.0, 0.5],
            [0.0, 1.2, 0.0, -0.3],
            [0.0, 0.0, 0.8, 0.2],
            [0.05, 0.02, 0.01, 1.5],
        ],
        dtype=np.float64,
    )
    proj = rat_rt.transform_projective(proj_mat)
    for u in (0.1, 0.48, 0.85):
        for v in (0.2, 0.66):
            p = rat_rt.eval(u, v)
            hp = proj_mat @ np.array([p[0], p[1], p[2], 1.0], dtype=np.float64)
            expected = hp[:3] / hp[3]
            assert np.allclose(proj.eval(u, v), expected, atol=1e-12, rtol=0)

    for u_iso in (0.0, 0.43, 1.0):
        iso_u = rat_rt.extract_iso_u(u_iso)
        assert iso_u.degree == rat_rt.degree_v
        for v in (0.0, 0.25, 0.6, 1.0):
            assert np.allclose(iso_u.eval(v), rat_rt.eval(u_iso, v), atol=1e-12, rtol=0)
    for v_iso in (0.0, 0.52, 1.0):
        iso_v = rat_rt.extract_iso_v(v_iso)
        assert iso_v.degree == rat_rt.degree_u
        for u in (0.0, 0.25, 0.6, 1.0):
            assert np.allclose(iso_v.eval(u), rat_rt.eval(u, v_iso), atol=1e-12, rtol=0)

    f_rot = np.asfortranarray(rot)
    with pytest.raises(ValueError):
        rat_rt.transform_affine(f_rot, trans)
    f_proj = np.asfortranarray(proj_mat)
    with pytest.raises(ValueError):
        rat_rt.transform_projective(f_proj)
    non_c_knots = np.array([0.1, 0.2, 0.4, 0.6], dtype=np.float64)[::2]
    with pytest.raises(ValueError):
        rat_rt.refine_knots_u(non_c_knots)
    with pytest.raises(ValueError):
        rat_rt.refine_knots_v(non_c_knots)


def test_compat_operations_surface_suite():
    bs_rt, bs_g = _make_bspline_surface()
    rat_rt, rat_g = _make_rational_surface()

    c_bs = _to_compat_surface(bs_rt)
    c_rat = _to_compat_surface(rat_rt)

    ins_c = compat_operations.insert_knot(c_rat, [0.5, 0.25], [2, 1], inplace=False)
    assert ins_c.ctrlpts_size_u == c_rat.ctrlpts_size_u + 2
    assert ins_c.ctrlpts_size_v == c_rat.ctrlpts_size_v + 1
    assert np.allclose(ins_c.evaluate_single((0.37, 0.61)), c_rat.evaluate_single((0.37, 0.61)), atol=1e-12, rtol=0)

    rem_c = compat_operations.remove_knot(ins_c, [0.5, 0.25], [2, 1], tol=1e-11, inplace=False)
    assert rem_c.ctrlpts_size_u == c_rat.ctrlpts_size_u
    assert rem_c.ctrlpts_size_v == c_rat.ctrlpts_size_v
    assert np.allclose(rem_c.evaluate_single((0.37, 0.61)), c_rat.evaluate_single((0.37, 0.61)), atol=1e-11, rtol=0)

    c_inplace = _to_compat_surface(bs_rt)
    returned = compat_operations.insert_knot(c_inplace, [0.5, None], [1, 0], inplace=True)
    assert returned is c_inplace
    assert c_inplace.ctrlpts_size_u == bs_rt.num_ctrlpts_u + 1

    elev_c = compat_operations.elevate_degree(c_rat, [1, 2], inplace=False)
    assert elev_c.degree_u == c_rat.degree_u + 1
    assert elev_c.degree_v == c_rat.degree_v + 2
    assert np.allclose(elev_c.evaluate_single((0.41, 0.63)), c_rat.evaluate_single((0.41, 0.63)), atol=1e-12, rtol=0)

    red_u = compat_operations.reduce_degree(elev_c, tol=1e-9, direction="u")
    assert red_u.degree_u == c_rat.degree_u
    assert red_u.degree_v == c_rat.degree_v + 2
    red_v = compat_operations.reduce_degree(red_u, tol=1e-9, direction="v")
    assert red_v.degree_v == c_rat.degree_v + 1
    assert np.allclose(red_v.evaluate_single((0.41, 0.63)), c_rat.evaluate_single((0.41, 0.63)), atol=1e-11, rtol=0)

    elev_both = compat_operations.elevate_degree(c_bs, 1)
    assert elev_both.degree_u == c_bs.degree_u + 1
    assert elev_both.degree_v == c_bs.degree_v + 1
    red_both = compat_operations.reduce_degree(elev_both, tol=1e-9)
    assert red_both.degree_u == c_bs.degree_u
    assert red_both.degree_v == c_bs.degree_v
    assert np.allclose(red_both.evaluate_single((0.41, 0.63)), c_bs.evaluate_single((0.41, 0.63)), atol=1e-11, rtol=0)

    tr_c = compat_operations.transpose(c_bs, inplace=False)
    tr_g = geomdl_operations.transpose(bs_g, inplace=False)
    assert tr_c.degree_u == tr_g.degree_u
    assert tr_c.degree_v == tr_g.degree_v
    assert np.allclose(tr_c.evaluate_single((0.62, 0.31)), tr_g.evaluate_single((0.62, 0.31)), atol=1e-12, rtol=0)

    tr_rat = compat_operations.transpose(c_rat, inplace=False)
    assert np.allclose(tr_rat.evaluate_single((0.62, 0.31)), c_rat.evaluate_single((0.31, 0.62)), atol=1e-12, rtol=0)

    shift = [2.5, -1.25, 4.0]
    sh_c = compat_operations.translate(c_rat, shift, inplace=False)
    sh_g = geomdl_operations.translate(rat_g, shift, inplace=False)
    assert np.allclose(sh_c.evaluate_single((0.35, 0.72)), sh_g.evaluate_single((0.35, 0.72)), atol=1e-12, rtol=0)
