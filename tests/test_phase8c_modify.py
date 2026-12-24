import math

import numpy as np
import pytest

import rtgeomdl as rg


def _make_patch(rational: bool = False) -> rg.NurbsSurface:
    nu, nv = 7, 7
    ctrlpts = np.zeros((nu, nv, 3), dtype=np.float64)
    for i in range(nu):
        for j in range(nv):
            ctrlpts[i, j] = [
                float(i),
                float(j),
                0.35 * math.sin(0.8 * i) + 0.25 * math.cos(0.7 * j),
            ]
    ku = rg.generate_uniform_knots(3, nu)
    kv = rg.generate_uniform_knots(3, nv)
    if rational:
        weights = np.ones((nu, nv), dtype=np.float64)
        for i in range(nu):
            for j in range(nv):
                weights[i, j] = 1.0 + 0.15 * math.sin(i + j)
        return rg.NurbsSurface(3, 3, ctrlpts, ku, kv, weights)
    return rg.NurbsSurface(3, 3, ctrlpts, ku, kv)


def _make_curve_3d(rational: bool = False) -> rg.NurbsCurve:
    n = 9
    ctrlpts = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        ctrlpts[i] = [float(i), math.sin(0.6 * i), 0.5 + 0.4 * math.cos(0.5 * i)]
    knots = rg.generate_uniform_knots(3, n)
    if rational:
        weights = np.array([1.0 + 0.1 * (i % 3) for i in range(n)], dtype=np.float64)
        return rg.NurbsCurve(3, ctrlpts, knots, weights)
    return rg.NurbsCurve(3, ctrlpts, knots)


def test_surface_reposition_and_weight_modification():
    for rational in (False, True):
        srf = _make_patch(rational=rational)
        u_bar, v_bar = 0.5, 0.5
        s0 = srf.eval(u_bar, v_bar)
        target = s0 + np.array([0.2, -0.3, 0.45], dtype=np.float64)

        moved = rg.reposition_surface_point(srf, u_bar, v_bar, 3, 3, target)
        assert np.allclose(moved.eval(u_bar, v_bar), target, atol=1e-12, rtol=0)
        assert np.allclose(moved.eval(0.0, 0.0), srf.eval(0.0, 0.0), atol=1e-15, rtol=0)
        assert np.allclose(moved.eval(1.0, 1.0), srf.eval(1.0, 1.0), atol=1e-15, rtol=0)

        with pytest.raises(rg.DomainError):
            rg.reposition_surface_point(srf, 0.05, 0.05, 6, 6, target)

        alpha = 0.25
        weighted = rg.modify_surface_weight(srf, u_bar, v_bar, 3, 3, alpha)
        expected = (1.0 - alpha) * s0 + alpha * srf.ctrlpts[3, 3]
        assert np.allclose(weighted.eval(u_bar, v_bar), expected, atol=1e-12, rtol=0)
        assert np.allclose(weighted.eval(0.0, 0.0), srf.eval(0.0, 0.0), atol=1e-15, rtol=0)
        assert np.allclose(weighted.eval(1.0, 1.0), srf.eval(1.0, 1.0), atol=1e-15, rtol=0)

        with pytest.raises(rg.DomainError):
            rg.modify_surface_weight(srf, u_bar, v_bar, 3, 3, 1.0)
        with pytest.raises(rg.DomainError):
            rg.modify_surface_weight(srf, u_bar, v_bar, 3, 3, -50.0)
        with pytest.raises(rg.DomainError):
            rg.modify_surface_weight(srf, 0.05, 0.05, 6, 6, 0.2)


def test_constrained_modify_surface_nonrational_rational_and_singular():
    for rational in (False, True):
        srf = _make_patch(rational=rational)
        p1 = srf.eval(0.25, 0.3) + np.array([0.1, -0.05, 0.2], dtype=np.float64)
        p2 = srf.eval(0.75, 0.7) + np.array([-0.08, 0.12, -0.15], dtype=np.float64)
        du_cur = srf.eval_ders(0.5, 0.5, 1)[1, 0]
        dv_cur = srf.eval_ders(0.5, 0.5, 1)[0, 1]
        duv_cur = srf.eval_ders(0.5, 0.5, 2)[1, 1]

        du_target = du_cur + np.array([0.05, 0.0, 0.15], dtype=np.float64)
        dv_target = dv_cur + np.array([0.0, -0.05, -0.12], dtype=np.float64)
        duv_target = duv_cur + np.array([0.02, -0.03, 0.1], dtype=np.float64)

        constraints = [
            (0.25, 0.3, 0, 0, p1),
            (0.75, 0.7, 0, 0, p2),
            (0.5, 0.5, 1, 0, du_target),
            (0.5, 0.5, 0, 1, dv_target),
            (0.5, 0.5, 1, 1, duv_target),
        ]
        mod = rg.constrained_modify_surface(srf, constraints)
        assert np.allclose(mod.eval(0.25, 0.3), p1, atol=1e-11, rtol=0)
        assert np.allclose(mod.eval(0.75, 0.7), p2, atol=1e-11, rtol=0)
        ders_mid = mod.eval_ders(0.5, 0.5, 2)
        assert np.allclose(ders_mid[1, 0], du_target, atol=1e-11, rtol=0)
        assert np.allclose(ders_mid[0, 1], dv_target, atol=1e-11, rtol=0)
        assert np.allclose(ders_mid[1, 1], duv_target, atol=1e-11, rtol=0)

    srf = _make_patch(rational=False)
    with pytest.raises(rg.SingularSystemError):
        rg.constrained_modify_surface(
            srf,
            [
                (0.5, 0.5, 0, 0, np.array([1.0, 2.0, 3.0])),
                (0.5, 0.5, 0, 0, np.array([4.0, 5.0, 6.0])),
            ],
        )


def test_warp_flatten_and_bend_curve_and_surface():
    crv = _make_curve_3d(rational=False)
    direction = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    warped_c = rg.warp_curve(crv, 0.2, 0.8, direction, 0.75, refine_knots_count=6)
    assert warped_c.eval(0.5)[2] > crv.eval(0.5)[2] + 0.1
    for u_out in (0.0, 0.1, 0.19, 0.81, 0.9, 1.0):
        assert np.allclose(warped_c.eval(u_out), crv.eval(u_out), atol=1e-14, rtol=0)
    with pytest.raises(rg.DomainError):
        rg.warp_curve(crv, 0.2, 0.8, np.array([0.0, 0.0, 0.0]), 0.5)

    srf = _make_patch(rational=False)
    warped_s = rg.warp_surface(
        srf, (0.2, 0.8), (0.2, 0.8), direction, 0.6, refine_u=5, refine_v=5
    )
    assert warped_s.eval(0.5, 0.5)[2] > srf.eval(0.5, 0.5)[2] + 0.05
    for u_out, v_out in [(0.05, 0.5), (0.95, 0.5), (0.5, 0.05), (0.5, 0.95)]:
        assert np.allclose(warped_s.eval(u_out, v_out), srf.eval(u_out, v_out), atol=1e-14, rtol=0)

    plane_origin = np.array([0.0, 0.0, 0.2], dtype=np.float64)
    plane_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    flat_c = rg.flatten_curve_to_plane(crv, 0.2, 0.8, plane_origin, plane_normal, auto_refine=True)
    for u_in in np.linspace(0.45, 0.55, 7):
        assert abs(float(flat_c.eval(float(u_in))[2]) - 0.2) < 1e-14
    for u_out in (0.0, 0.1, 0.19, 0.81, 0.9, 1.0):
        assert float(np.linalg.norm(flat_c.eval(u_out) - crv.eval(u_out))) < 1e-14
    with pytest.raises(rg.DomainError):
        rg.flatten_curve_to_plane(
            crv, 0.2, 0.8, plane_origin, np.array([0.0, 0.0, 0.0])
        )

    flat_s = rg.flatten_surface_to_plane(
        srf, (0.15, 0.85), (0.15, 0.85), plane_origin, plane_normal, auto_refine=True
    )
    for u_in in np.linspace(0.45, 0.55, 5):
        for v_in in np.linspace(0.45, 0.55, 5):
            assert abs(float(flat_s.eval(float(u_in), float(v_in))[2]) - 0.2) < 1e-14
    for u_out, v_out in [(0.05, 0.5), (0.95, 0.5), (0.5, 0.05), (0.5, 0.95)]:
        assert float(np.linalg.norm(flat_s.eval(u_out, v_out) - srf.eval(u_out, v_out))) < 1e-14
    with pytest.raises(rg.DomainError):
        rg.flatten_surface_to_plane(
            srf, (0.2, 0.8), (0.2, 0.8), plane_origin, np.array([0.0, 0.0, 0.0])
        )

    attractor = np.array([4.0, 0.0, 5.0], dtype=np.float64)
    bent_c = rg.bend_curve(crv, 0.2, 0.8, attractor, 0.5, refine_knots_count=6)
    d_before = float(np.linalg.norm(crv.eval(0.5) - attractor))
    d_after = float(np.linalg.norm(bent_c.eval(0.5) - attractor))
    assert d_after < d_before
    for u_out in (0.0, 0.1, 0.19, 0.81, 0.9, 1.0):
        assert np.allclose(bent_c.eval(u_out), crv.eval(u_out), atol=1e-14, rtol=0)
    with pytest.raises(rg.DomainError):
        rg.bend_curve(crv, 0.2, 0.8, attractor, -0.1)
    with pytest.raises(rg.DomainError):
        rg.bend_curve(crv, 0.2, 0.8, attractor, 1.1)

    attr_s = np.array([3.0, 3.0, 4.0], dtype=np.float64)
    bent_s = rg.bend_surface(srf, (0.2, 0.8), (0.2, 0.8), attr_s, 0.5, refine_u=5, refine_v=5)
    assert float(np.linalg.norm(bent_s.eval(0.5, 0.5) - attr_s)) < float(
        np.linalg.norm(srf.eval(0.5, 0.5) - attr_s)
    )
    for u_out, v_out in [(0.05, 0.5), (0.95, 0.5), (0.5, 0.05), (0.5, 0.95)]:
        assert np.allclose(bent_s.eval(u_out, v_out), srf.eval(u_out, v_out), atol=1e-14, rtol=0)
    with pytest.raises(rg.DomainError):
        rg.bend_surface(srf, (0.2, 0.8), (0.2, 0.8), attr_s, -0.01)
    with pytest.raises(rg.DomainError):
        rg.bend_surface(srf, (0.2, 0.8), (0.2, 0.8), attr_s, 1.01)
