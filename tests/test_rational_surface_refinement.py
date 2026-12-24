"""Fixed-UV refinement across a missing disk in a spherical point cloud."""

import numpy as np
import pytest
from scipy.interpolate import BSpline

import rtgeomdl as rt
from test_rational_surface_recovery import _samples, _xyz


@pytest.mark.parametrize("radius", [1.0, 1e5])
def test_sphere_hole_refinement_within_budget(radius):
    u, v, points = _samples("sphere", scattered=True)
    center = radius * np.array([3.0, -2.0, 5.0])
    data = np.ascontiguousarray(radius * points[:, [1, 2, 0]] + center)
    ku = np.repeat(np.linspace(0, 1, 5), [3, 2, 2, 2, 3])
    kv = np.repeat([0.0, 0.5, 1.0], [3, 2, 3])

    def fit(budget):
        result = rt.fit_rational_surface(
            data,
            2,
            2,
            9,
            5,
            params_u=u,
            params_v=v,
            knots_u=ku,
            knots_v=kv,
            max_iter=budget,
            tol=1e-13,
        )
        assert result.iterations <= budget
        return result

    assert not fit(1).converged
    result = fit(8)
    assert result.converged
    surface = result.surface
    assert np.all(np.isfinite(surface.weights) & (surface.weights > 0))

    # Probe the interior and rim of the unsampled disk plus the parameter
    # boundaries, using the known chart to avoid native projection stops.
    angle = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    radial = np.array([0.06, 0.12])[:, None]
    edge = np.linspace(0, 1, 17)
    x = np.r_[23.5 / 48, 23.5 / 48, (0.5 + radial * np.cos(angle)).ravel(),
              np.zeros_like(edge), np.ones_like(edge), edge, edge]
    y = np.r_[19.5 / 40, 16.5 / 40, (0.5 + radial * np.sin(angle)).ravel(),
              edge, edge, np.zeros_like(edge), np.ones_like(edge)]
    bu = BSpline(ku, np.eye(9), 2)(x)
    bv = BSpline(kv, np.eye(5), 2)(y)
    basis = bu[:, :, None] * bv[:, None, :] * surface.weights
    basis /= basis.sum(axis=(1, 2), keepdims=True)
    actual = np.einsum("nij,ijd->nd", basis, surface.ctrlpts - center)
    target = radius * _xyz("sphere", x, y)[:, [1, 2, 0]]
    # The same relative accuracy gives the 1e-9 physical gate at radius 1e5.
    assert np.linalg.norm(actual - target, axis=1).max() < 1e-14 * radius


def test_fixed_uv_refinement_on_irregular_freeform_patch():
    # A missing disk weakens local support even without seams or poles.
    rng = np.random.default_rng(179)
    ku = np.array([0.0] * 4 + [0.2, 0.63] + [1.0] * 4)
    kv = np.array([0.0] * 3 + [0.28, 0.7] + [1.0] * 3)
    bu = BSpline(ku, np.eye(6), 3)
    bv = BSpline(kv, np.eye(5), 2)

    def evaluate(u, v, ctrl, weights):
        basis = bu(u)[:, :, None] * bv(v)[:, None, :] * weights
        basis /= basis.sum(axis=(1, 2), keepdims=True)
        return np.einsum("nij,ijd->nd", basis, ctrl)

    ctrl = rng.uniform(-1, 1, (6, 5, 3))
    weights = np.exp(rng.uniform(-0.45, 0.45, (6, 5)))
    u, v = rng.random((2, 640))
    keep = (u - 0.5) ** 2 + (v - 0.5) ** 2 > 0.08**2
    u, v = u[keep], v[keep]
    offset = np.array([3.0, -2.0, 5.0])
    fit = rt.fit_rational_surface(
        np.ascontiguousarray(evaluate(u, v, ctrl, weights) + offset),
        3,
        2,
        6,
        5,
        params_u=u,
        params_v=v,
        knots_u=ku,
        knots_v=kv,
        tol=1e-13,
        max_iter=20,
    )
    x, y = rng.random((2, 213))
    actual = evaluate(x, y, fit.surface.ctrlpts - offset, fit.surface.weights)
    expected = evaluate(x, y, ctrl, weights)
    assert fit.converged and fit.iterations <= 20
    assert np.linalg.norm(actual - expected, axis=1).max() < 5e-14
