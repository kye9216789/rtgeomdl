from __future__ import annotations

import math

import numpy as np
import pytest

import rtgeomdl as rt


def _make_curve(rational: bool = True) -> rt.NurbsCurve:
    knots = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    ctrlpts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.4, 1.1, 0.2],
            [1.1, 0.8, -0.3],
            [1.8, -0.5, 0.4],
            [2.4, 0.2, 0.1],
        ],
        dtype=np.float64,
    )
    weights = np.array([1.0, 1.8, 0.7, 1.4, 0.9], dtype=np.float64) if rational else None
    return rt.NurbsCurve(3, ctrlpts, knots, weights)


def _make_surface(rational: bool = True) -> rt.NurbsSurface:
    ku = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
    kv = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    nu, nv = 4, 3
    ctrlpts = np.zeros((nu, nv, 3), dtype=np.float64)
    weights = np.ones((nu, nv), dtype=np.float64)
    for i in range(nu):
        u = i / (nu - 1)
        for j in range(nv):
            v = j / (nv - 1)
            ctrlpts[i, j] = [2.0 * u, 1.5 * v, 0.35 * np.sin(3.0 * u) * np.cos(2.0 * v)]
            weights[i, j] = 0.7 + 0.6 * abs(np.cos(i + 2 * j))
    return rt.NurbsSurface(2, 2, ctrlpts, ku, kv, weights if rational else None)


@pytest.mark.parametrize("rational", [False, True])
def test_core_curve_eval_and_ders_vjp_jvp_parity(rational: bool) -> None:
    curve = _make_curve(rational)
    params = np.array([0.12, 0.37, 0.63, 0.88], dtype=np.float64)
    grad_out = np.linspace(-0.7, 0.9, params.size * 3, dtype=np.float64).reshape(-1, 3)

    vjp = rt.curve_eval_vjp(curve, params, grad_out)
    assert not vjp.grad_u.flags.writeable
    assert not vjp.grad_ctrlpts.flags.writeable
    assert vjp.grad_u.shape == (4,)
    assert vjp.grad_ctrlpts.shape == (5, 3)
    assert (vjp.grad_weights is not None) == rational

    tan_u = np.array([0.2, -0.3, 0.5, -0.1], dtype=np.float64)
    tan_p = np.sin(np.arange(15, dtype=np.float64)).reshape(5, 3)
    tan_w = np.cos(np.arange(5, dtype=np.float64)) if rational else None
    jvp = rt.curve_eval_jvp(curve, params, tan_u, tan_p, tan_w)

    lhs = float(np.sum(grad_out * jvp))
    rhs = float(np.sum(vjp.grad_u * tan_u) + np.sum(vjp.grad_ctrlpts * tan_p))
    if rational:
        assert vjp.grad_weights is not None and tan_w is not None
        rhs += float(np.sum(vjp.grad_weights * tan_w))
        assert abs(float(np.dot(curve.weights, vjp.grad_weights))) < 1e-12
    assert abs(lhs - rhs) < 1e-12 * max(1.0, abs(lhs), abs(rhs))

    grad_ders = np.cos(np.arange(4 * 3 * 3, dtype=np.float64)).reshape(4, 3, 3)
    vjp_d = rt.curve_eval_ders_vjp(curve, params, 2, grad_ders)
    jvp_d = rt.curve_eval_ders_jvp(curve, params, 2, tan_u, tan_p, tan_w)
    lhs_d = float(np.sum(grad_ders * jvp_d))
    rhs_d = float(np.sum(vjp_d.grad_u * tan_u) + np.sum(vjp_d.grad_ctrlpts * tan_p))
    if rational:
        assert vjp_d.grad_weights is not None and tan_w is not None
        rhs_d += float(np.sum(vjp_d.grad_weights * tan_w))
    assert abs(lhs_d - rhs_d) < 1e-11 * max(1.0, abs(lhs_d), abs(rhs_d))

    from scipy.interpolate import BSpline

    # A cubic is polynomial inside each of these sampled knot spans.
    # Evaluate its basis at u + i*h*du through the exact local Taylor
    # polynomial, then propagate the control/weight perturbations through
    # the rational quotient. The small complex step avoids subtraction.
    basis = BSpline(curve.knots, np.eye(tan_p.shape[0]), curve.degree)
    h = 1e-24
    delta = 1j * h * tan_u[:, None]
    controls = curve.ctrlpts + 1j * h * tan_p
    weights = curve.weights + 1j * h * tan_w if rational else np.ones(len(tan_p))
    jets = []
    mass_derivatives = []
    for k in range(3):
        row = sum(basis(params, nu=k + j) * delta**j / math.factorial(j)
                  for j in range(curve.degree - k + 1))
        weighted = row * weights
        num = weighted @ controls
        mass_derivatives.append(weighted.sum(axis=-1, keepdims=True))
        for j in range(1, k + 1):
            num -= math.comb(k, j) * mass_derivatives[j] * jets[k - j]
        jets.append(num / mass_derivatives[0])
    expected = np.stack(jets, axis=1).imag / h
    np.testing.assert_allclose(jvp, expected[:, 0, :], atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(jvp_d, expected, atol=1e-11, rtol=1e-13)


@pytest.mark.parametrize("rational", [False, True])
def test_core_surface_eval_grid_ders1_and_projection_vjp(rational: bool) -> None:
    surf = _make_surface(rational)
    us = np.array([0.15, 0.45, 0.85], dtype=np.float64)
    vs = np.array([0.2, 0.7], dtype=np.float64)
    grad_grid = np.sin(np.arange(3 * 2 * 3, dtype=np.float64) + 1.0).reshape(3, 2, 3)

    gvjp = rt.surface_eval_grid_vjp(surf, us, vs, grad_grid)
    flat_u = np.repeat(us, vs.size)
    flat_v = np.tile(vs, us.size)
    bvjp = rt.surface_eval_vjp(surf, flat_u, flat_v, np.ascontiguousarray(grad_grid.reshape(-1, 3)))

    np.testing.assert_allclose(gvjp.grad_ctrlpts, bvjp.grad_ctrlpts, atol=1e-13, rtol=1e-13)
    if rational:
        assert gvjp.grad_weights is not None and bvjp.grad_weights is not None
        np.testing.assert_allclose(gvjp.grad_weights, bvjp.grad_weights, atol=1e-13, rtol=1e-13)

    targets = np.array([[0.7, 0.5, 0.8], [1.4, 0.9, -0.4]], dtype=np.float64)
    proj = surf.project_points_batch(targets)
    grad_d = np.array([1.0, -0.5], dtype=np.float64)
    dvjp = rt.project_surface_distance_vjp(
        surf,
        targets,
        np.ascontiguousarray(proj.params_u),
        np.ascontiguousarray(proj.params_v),
        grad_d,
        squared=True,
    )
    pvjp = rt.project_surface_vjp(
        surf,
        targets,
        np.ascontiguousarray(proj.params_u),
        np.ascontiguousarray(proj.params_v),
        grad_dist=grad_d,
        squared_dist=True,
    )
    np.testing.assert_allclose(dvjp.grad_targets, pvjp.grad_targets, atol=1e-13, rtol=0)
    np.testing.assert_allclose(dvjp.grad_ctrlpts, pvjp.grad_ctrlpts, atol=1e-13, rtol=0)
    assert pvjp.singular.shape == (2,)
    assert not np.any(pvjp.singular)


def test_core_lsq_diff_plans_and_f_contiguous_rejection() -> None:
    t = np.linspace(0.0, 1.0, 16, dtype=np.float64)
    pts = np.ascontiguousarray(np.column_stack([t, np.sin(3.0 * t), np.cos(2.0 * t)]))
    plan, curve = rt.CurveLsqDiffPlan.from_points(pts, 3, 7, pin_endpoints=True, smoothing_lambda=0.01)
    solved = plan.solve(pts)
    np.testing.assert_allclose(solved, curve.ctrlpts, atol=1e-13, rtol=0)

    gp = np.sin(np.arange(7 * 3, dtype=np.float64)).reshape(7, 3)
    dq = np.cos(np.arange(16 * 3, dtype=np.float64)).reshape(16, 3)
    gq = plan.vjp(gp)
    dp = plan.solve(dq)
    assert abs(float(np.sum(gp * dp)) - float(np.sum(gq * dq))) < 1e-12

    u = np.linspace(0.0, 1.0, 7, dtype=np.float64)
    v = np.linspace(0.0, 1.0, 6, dtype=np.float64)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    grid = np.ascontiguousarray(np.stack([uu, vv, np.sin(uu) * np.cos(vv)], axis=-1))
    splan, surf = rt.SurfaceLsqDiffPlan.from_grid(grid, 2, 2, 5, 4, pin_endpoints=False, smoothing_lambda=0.02)
    np.testing.assert_allclose(splan.solve(grid), surf.ctrlpts, atol=1e-13, rtol=0)

    f_pts = np.asfortranarray(pts)
    with pytest.raises(ValueError, match="C-contiguous"):
        plan.solve(f_pts)
    with pytest.raises(ValueError, match="C-contiguous"):
        rt.curve_eval_vjp(curve, np.array([0.2, 0.6]), np.asfortranarray(np.ones((2, 3))))
    assert splan.pin_endpoints is False
    assert splan.smoothing_lambda == 0.02


def test_core_diff_ffi_shape_validation_and_audit_regressions() -> None:
    crv_6x2 = rt.NurbsCurve(
        3,
        np.array([[0.0, 0.0], [1.0, 0.5], [2.0, 0.0], [3.0, 0.5], [4.0, 0.0], [5.0, 0.5]]),
        rt.generate_periodic_knots(3, 6),
    )
    u1 = np.array([0.5], dtype=np.float64)
    with pytest.raises(ValueError, match="tan_ctrlpts"):
        rt.curve_eval_jvp(crv_6x2, u1, tan_ctrlpts=np.ones((4, 3), dtype=np.float64))
    with pytest.raises(ValueError, match="tan_ctrlpts"):
        rt.curve_eval_ders_jvp(crv_6x2, u1, 2, tan_ctrlpts=np.ones((4, 3), dtype=np.float64))

    u3 = np.array([0.2, 0.5, 0.8], dtype=np.float64)
    targets_3x2 = np.array([[0.1, 0.2], [2.0, 0.1], [4.5, 0.2]], dtype=np.float64)
    with pytest.raises(ValueError, match="grad_points"):
        rt.project_curve_vjp(crv_6x2, targets_3x2, u3, grad_points=np.ones((2, 3), dtype=np.float64))

    ku = rt.generate_uniform_knots(2, 4)
    kv = rt.generate_uniform_knots(2, 3)
    surf_4x3x2 = rt.NurbsSurface(
        2,
        2,
        np.zeros((4, 3, 2), dtype=np.float64),
        ku,
        kv,
        np.ones((4, 3), dtype=np.float64),
    )
    v3 = np.array([0.2, 0.5, 0.8], dtype=np.float64)
    with pytest.raises(ValueError, match="tan_ctrlpts"):
        rt.surface_eval_jvp(
            surf_4x3x2, u3, v3, tan_ctrlpts=np.ones((3, 4, 2), dtype=np.float64)
        )
    with pytest.raises(ValueError, match="tan_weights"):
        rt.surface_eval_jvp(
            surf_4x3x2, u3, v3, tan_weights=np.ones((3, 4), dtype=np.float64)
        )
    with pytest.raises(ValueError, match="grad_s"):
        rt.surface_eval_ders1_vjp(
            surf_4x3x2,
            u3,
            v3,
            np.ones((2, 3), dtype=np.float64),
            np.ones((3, 2), dtype=np.float64),
            np.ones((3, 2), dtype=np.float64),
        )
    with pytest.raises(ValueError, match="grad_points"):
        rt.project_surface_vjp(
            surf_4x3x2, targets_3x2, u3, v3, grad_points=np.ones((2, 3), dtype=np.float64)
        )

    target_open = np.array([[-3.0, 0.0]], dtype=np.float64)
    proj_open = crv_6x2.project_points_batch(target_open)
    vjp_open = rt.project_curve_vjp(
        crv_6x2, target_open, np.ascontiguousarray(proj_open.params), grad_u=np.array([1.0])
    )
    assert list(vjp_open.clamped) == [True]
    np.testing.assert_allclose(vjp_open.grad_targets, np.zeros((1, 2)), atol=1e-15, rtol=0)

    kink_crv = rt.NurbsCurve(
        2,
        np.array([[0.0, 0.0], [0.5, 0.8], [1.0, 0.0], [1.5, 0.8], [2.0, 0.0]]),
        np.array([0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0]),
    )
    t_kink = np.array([[1.0, -0.6]], dtype=np.float64)
    r_exact = rt.project_curve_vjp(
        kink_crv, t_kink, np.array([0.5]), grad_u=np.array([1.0]), grad_dist=np.array([1.0])
    )
    r_left = rt.project_curve_vjp(
        kink_crv,
        t_kink,
        np.array([0.5 - 1e-13]),
        grad_u=np.array([1.0]),
        grad_dist=np.array([1.0]),
    )
    assert list(r_exact.clamped) == [True]
    assert list(r_left.clamped) == [True]
    np.testing.assert_allclose(r_left.grad_targets, r_exact.grad_targets, atol=1e-11, rtol=0)

    strip = rt.NurbsSurface(
        1,
        1,
        np.array(
            [[[0.0, 0.0, 0.0], [0.0, 1e-3, 0.0]], [[1e3, 0.0, 0.0], [1e3, 1e-3, 0.0]]],
            dtype=np.float64,
        ),
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.array([0.0, 0.0, 1.0, 1.0]),
    )
    t_strip = np.array([[500.0, 5e-4, 1.0]], dtype=np.float64)
    v1 = rt.project_surface_vjp(
        strip, t_strip, np.array([0.5]), np.array([0.5]), grad_dist=np.array([1.0])
    )
    v2 = rt.project_surface_vjp(
        strip,
        t_strip,
        np.array([0.5]),
        np.array([0.5]),
        grad_u=np.array([1.0]),
        grad_v=np.array([1.0]),
    )
    assert list(v1.singular) == [False]
    assert list(v2.singular) == [False]
    np.testing.assert_allclose(v2.grad_targets, np.array([[1e-3, 1e3, 0.0]]), atol=1e-10, rtol=0)

    pts_huge = np.array(
        [[-1e308, -1e308], [-5e307, -2e307], [-1e307, 1e307], [1e307, -1e307], [5e307, 2e307], [1e308, 1e308]],
        dtype=np.float64,
    )
    t6 = np.linspace(0.0, 1.0, 6)
    plan_huge = rt.CurveLsqDiffPlan(t6, rt.approx_knots(2, 4, t6), 2, 4)
    solved_huge = plan_huge.solve(pts_huge)
    assert np.all(np.isfinite(solved_huge))

    narrow = rt.NurbsCurve(
        2,
        np.array([[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]]),
        np.array([0.0, 0.0, 0.0, 1e-5, 1e-5, 1e-5]),
    )
    assert np.isfinite(narrow.arc_length(0.0, 1e-5, 1e306))
