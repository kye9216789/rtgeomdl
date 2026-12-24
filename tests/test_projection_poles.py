"""Projection of analytic points near collapsed edges (RTGEOMDL-163)."""

import numpy as np
import pytest

from rtgeomdl import NurbsSurface
from test_rational_surface_recovery import _constructed, _held


@pytest.mark.parametrize("shape", ["sphere", "cone"])
def test_default_projection_near_poles(shape):
    surface = _constructed(shape)
    _, _, xyz = _held(shape)
    targets = xyz.reshape(-1, 3)
    batch = surface.project_points_batch(targets)
    assert batch.distances.max() < 1e-9
    np.testing.assert_allclose(batch.points, targets, atol=1e-9, rtol=0)
    for i in (0, 39, 479, 959, 1439, 1919):
        scalar = surface.project_point(targets[i])
        assert (scalar.u, scalar.v, scalar.distance, scalar.converged) == (
            batch.params_u[i], batch.params_v[i], batch.distances[i], batch.converged[i]
        )
        np.testing.assert_allclose(
            surface.eval(scalar.u, scalar.v), targets[i], atol=1e-9, rtol=0
        )


@pytest.mark.parametrize("shape,z", [("sphere", -1), ("sphere", 1), ("cone", 2)])
def test_pole_remains_a_boundary_candidate(shape, z):
    surface = _constructed(shape)
    for offset in (0, np.sign(z) * 0.25):
        result = surface.project_point(np.array([0.0, 0.0, z + offset]))
        np.testing.assert_allclose(result.point, [0, 0, z], atol=1e-12, rtol=0)
        assert abs(result.distance - abs(offset)) < 1e-12


def test_transposed_sphere():
    sphere = _constructed("sphere").swap_uv()
    targets = np.ascontiguousarray(_held("sphere")[2][:, [0, -1]].reshape(-1, 3))
    assert sphere.project_points_batch(targets).distances.max() < 1e-9


def test_constant_patch():
    knots = [0, 0, 1, 1]
    patch = NurbsSurface(1, 1, np.zeros((2, 2, 3)), knots, knots)
    result = patch.project_point(np.array([0.0, 0.0, 3.0]))
    assert result.distance == 3.0
    np.testing.assert_array_equal(result.point, np.zeros(3))
