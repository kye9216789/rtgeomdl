"""Cubic envelope regressions against tangent-aligned controls."""

import numpy as np
import pytest
import rtgeomdl as rg


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("axis", [(1.0, 0.0), (3.0, 1.0)])
@pytest.mark.parametrize("squared", [False, True])
def test_cubic_stationary_envelope(axis, reverse, squared):
    from scipy.interpolate import BSpline
    from scipy.optimize import brentq

    k = np.r_[[0.0] * 4, 0.25, 0.5, [1.0] * 4]
    w = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.0])
    s = np.arange(6.0)
    p = s[:, None] * axis
    horizontal = axis[1] == 0
    p[0, 1] = 255 if horizontal else 200
    foot, offset = (4.21, 0.25) if horizontal else (4.25, 0.125)
    normal = np.array([-axis[1], axis[0]])
    target = foot * np.array(axis) + offset * normal
    b = BSpline(k, np.eye(6), 3)
    u = brentq(lambda t: b(t) @ (w * (s - foot)), 0.5, 1.0, xtol=1e-15)
    # Inverse on the winning straight span. All its weight perturbations
    # move the point along the tangent, leaving optimal distance unchanged.
    dw = -b(u) * (s - foot) / (b(u, 1) @ (w * (s - foot)))
    if reverse:
        p, w, k, dw = p[::-1].copy(), w[::-1].copy(), 1 - k[::-1].copy(), -dw[::-1]
    curve = rg.NurbsCurve(3, p, k, w)
    x = target[None]
    z = curve.project_points_batch(x)
    assert z.converged[0]
    for q in [1.0, 2.0**50, -(2.0**50)]:
        d = np.array([q])
        only = rg.project_curve_distance_vjp(curve, x, z.params, d, squared=squared)
        expected = q * (
            2 * offset * normal if squared else normal / np.linalg.norm(normal)
        )
        np.testing.assert_allclose(
            only.grad_targets[0], expected, atol=2e-13, rtol=2e-13
        )
        np.testing.assert_allclose(only.grad_weights, 0, atol=2e-13, rtol=0)
        for g in [0.0, 1.0, -1.0]:
            full = rg.project_curve_vjp(
                curve,
                x,
                z.params,
                grad_u=np.array([g]),
                grad_dist=d,
                squared_dist=squared,
            )
            assert not full.clamped[0] and not full.singular[0]
            np.testing.assert_allclose(full.grad_weights, g * dw, atol=2e-13, rtol=0)


def test_supplied_nearby_parameter_keeps_tangential_residual():
    k = np.r_[[0.0] * 4, [1.0] * 4]
    p = np.column_stack((np.arange(4.0), np.zeros(4)))
    curve = rg.NurbsCurve(3, p, k, np.ones(4))
    # C(u)=(3u,0). This supplied point is two ulps past the true foot.
    x = np.array([[1.5, 0.25]])
    u = np.array([0.5 + 2.0**-52])
    seed = np.array([2.0**50])
    for result in (
        rg.project_curve_distance_vjp(curve, x, u, seed),
        rg.project_curve_vjp(curve, x, u, grad_dist=seed),
    ):
        np.testing.assert_allclose(result.grad_targets[0, 0], -3.0, rtol=2e-13, atol=0)
