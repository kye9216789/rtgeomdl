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


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("gu", [0.0, 1.0, -1.0])
def test_cubic_point_distance_cancellation(sign, gu):
    p = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 0.0], [3.0, 1.0]])
    w = np.array([1.0, 2.0, 2.0, 1.0])
    curve = rg.NurbsCurve(3, p, [0.0] * 4 + [1.0] * 4, w)
    x = np.array([[1.5, 0.375]])
    z = curve.project_points_batch(x)
    assert z.params[0] == 0.5
    # At the symmetric foot, C'=(15/7,0), C''=(0,192/49).
    # The normal part of dC is independent of the implicit parameter.
    b = np.array([1.0, 3.0, 3.0, 1.0]) / 8
    db = np.array([-3.0, -3.0, 3.0, 3.0]) / 4
    r = 1 / 7 - 0.375
    speed = 15 / 7
    h = speed**2 + r * (192 / 49)
    delta = p - [1.5, 1 / 7]
    du = -(b * delta[:, 0] * speed + db * r * delta[:, 1]) / (1.75 * h)
    for e in (0, 4, 40, 50, 52):
        q = sign * 2.0**e
        for point in (q, -q):
            v = rg.project_curve_vjp(
                curve,
                x,
                z.params,
                grad_u=np.array([gu]),
                grad_points=np.array([[0.0, point]]),
                grad_dist=np.array([q]),
            )
            assert not v.clamped[0] and not v.singular[0]
            expected = gu * du + (point - q) * b * delta[:, 1] / 1.75
            np.testing.assert_allclose(v.grad_weights, expected, atol=2e-13, rtol=2e-13)
            np.testing.assert_allclose(
                v.grad_targets[0], [gu * speed / h, q], atol=2e-13, rtol=2e-13
            )
            if not gu and point == q:
                np.testing.assert_array_equal(v.grad_ctrlpts, np.zeros_like(p))


def test_cubic_zero_point_seed_in_mixed_batch():
    k = np.r_[[0.0] * 4, 0.25, 0.5, [1.0] * 4]
    p = np.column_stack((np.arange(6.0), [255.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    w = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.0])
    curve = rg.NurbsCurve(3, p, k, w)
    x = np.array([[6.0, 0.25], [4.21, 0.25]])
    u = curve.project_points_batch(x).params
    # A pinned sibling has a point seed and no weight sensitivity.
    for q in [2.0**50, -(2.0**50)]:
        v = rg.project_curve_vjp(
            curve,
            x,
            u,
            grad_points=np.array([[1.0, 2.0], [0.0, -0.0]]),
            grad_dist=np.array([0.0, q]),
        )
        assert v.clamped.tolist() == [True, False]
        np.testing.assert_allclose(v.grad_weights, 0.0, atol=2e-13, rtol=0)
        np.testing.assert_allclose(v.grad_targets[1, 0], 0.0, atol=2e-13, rtol=0)


def test_small_point_seed_preserves_horizontal_distance_envelope():
    k = np.r_[[0.0] * 4, 0.25, 0.5, [1.0] * 4]
    p = np.column_stack((np.arange(6.0), [255.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    curve = rg.NurbsCurve(3, p, k, np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.0]))
    x = np.array([[4.21, 0.25]])
    u = curve.project_points_batch(x).params
    for point in [2.0**-30, 1.0]:
        v = rg.project_curve_vjp(
            curve,
            x,
            u,
            grad_points=np.array([[0.0, point]]),
            grad_dist=np.array([2.0**50]),
        )
        np.testing.assert_allclose(v.grad_weights, 0.0, atol=2e-13, rtol=0)
        np.testing.assert_allclose(v.grad_targets[0, 0], 0.0, atol=2e-13, rtol=0)


@pytest.mark.parametrize("slope,height", [(1.0, 200.0), (3.0, 0.0), (2.0, 200.0)])
def test_cubic_reversed_span_roundoff(slope, height):
    # Linux x86-64 supplied default feet were five global ulps from the
    # rounded roots. The first span still has width 1/2 in either build.
    axis = np.array([slope, 1.0])
    p = np.arange(5.0, -1.0, -1.0)[:, None] * axis
    p[-1, 1] = height
    w = np.array([2.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    curve = rg.NurbsCurve(3, p, np.r_[[0.0] * 4, 0.5, 0.75, [1.0] * 4], w)
    target = 4.25 * axis + 0.125 * np.array([-1.0, slope])
    x = target[None]
    projected = curve.project_points_batch(x)
    assert projected.converged[0]
    assert 0.0 < projected.params[0] < 0.5
    # Every weight perturbation stays on the line, so the optimal
    # distance derivative vanishes independently of the parameter.
    for q in [2.0**52, -(2.0**52)]:
        d = np.array([q])
        for squared in (False, True):
            only = rg.project_curve_distance_vjp(
                curve, x, projected.params, d, squared=squared
            )
            full = rg.project_curve_vjp(
                curve, x, projected.params, grad_dist=d, squared_dist=squared
            )
            for result in (only, full):
                np.testing.assert_allclose(result.grad_weights, 0.0, atol=2e-13, rtol=0)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_reinforcing_cubic_seeds_scale_before_overflow(sign):
    # On this horizontal line each control receives at most 6/7 of q,
    # although the sum of the two normal contributions exceeds float64.
    p = np.column_stack((np.arange(4.), np.zeros(4)))
    curve = rg.NurbsCurve(3, p, np.repeat([0., 1.], 4), np.array([1., 2., 2., 1.]))
    q = sign * 2.**1023
    v = rg.project_curve_vjp(
        curve, np.array([[1.5, .375]]), np.array([.5]),
        grad_points=np.array([[0., -q]]), grad_dist=np.array([q]),
    )
    np.testing.assert_array_equal(v.grad_targets, [[0., q]])
    np.testing.assert_array_equal(v.grad_weights, np.zeros(4))
    np.testing.assert_array_equal(v.grad_ctrlpts[:, 0], np.zeros(4))
    np.testing.assert_allclose(v.grad_ctrlpts[:, 1] / q, -np.array([1., 6., 6., 1.]) / 7,
                               rtol=4e-16, atol=0.)

    # Three such rows exceed the range even after the basis scaling.
    with pytest.raises(ValueError, match="non-finite.*grad_ctrlpts"):
        rg.project_curve_vjp(
            curve, np.tile([1.5, .375], (3, 1)), np.full(3, .5),
            grad_points=np.tile([0., -q], (3, 1)), grad_dist=np.full(3, q),
        )
