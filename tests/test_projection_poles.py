"""Projection of analytic points near collapsed edges (RTGEOMDL-163)."""

import numpy as np
import pytest

from rtgeomdl import NurbsSurface
from test_rational_surface_recovery import _constructed, _fixed_fit, _held, _samples, _xyz


@pytest.mark.parametrize("shape", ["sphere", "cone"])
def test_default_projection_near_poles(shape):
    surface = _constructed(shape)
    _, _, xyz = _held(shape)
    targets = xyz.reshape(-1, 3)
    batch = surface.project_points_batch(targets)
    assert batch.distances.max() < 1e-9
    np.testing.assert_allclose(batch.points, targets, atol=1e-9, rtol=0)
    evaluated = surface.eval_batch(batch.params_u, batch.params_v)
    np.testing.assert_allclose(evaluated, batch.points, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        batch.distances, np.linalg.norm(evaluated - targets, axis=1), atol=1e-12, rtol=0
    )
    for i in (0, 39, 479, 959, 1439, 1919):
        scalar = surface.project_point(targets[i])
        assert (scalar.u, scalar.v, scalar.distance, scalar.converged) == (
            batch.params_u[i],
            batch.params_v[i],
            batch.distances[i],
            batch.converged[i],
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
        expected_v = 0.0 if z < 0 else 1.0
        assert abs(result.v - expected_v) < 1e-12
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


def test_coincident_starts_can_have_different_transverse_derivatives():
    # The v=0 edge collapses, but u=.5 and .75 reach a basin missed by
    # the two nearest inward samples. Contract Bernstein bases independently.
    ctrl = np.array(
        [
            [
                [0, 0, 0],
                [0.23821630447741896, -0.1589437284658731, 0.35],
                [0.6770636817854152, 0.06757161119187483, 1],
            ],
            [
                [0, 0, 0],
                [-0.4694980831985111, 1.109416662353938, 0.35],
                [0.5955750067622222, -1.3784831544638763, 1],
            ],
            [
                [0, 0, 0],
                [1.2951438824128196, -0.8699851804170005, 0.35],
                [2.4304891260229264, -1.5287901316451606, 1],
            ],
        ]
    )
    knots = [0, 0, 0, 1, 1, 1]
    surface = NurbsSurface(2, 2, ctrl, knots, knots)

    def basis(t):
        return [(1 - t) ** 2, 2 * t * (1 - t), t**2]

    u, v = 0.9550391676446001, 0.022312849834722166
    target = np.einsum("i,j,ijc->c", basis(u), basis(v), ctrl)
    result = surface.project_point(target)
    batch = surface.project_points_batch(target[None, :])
    assert (result.u, result.v, result.distance) == (
        batch.params_u[0],
        batch.params_v[0],
        batch.distances[0],
    )
    assert np.linalg.norm(surface.eval(result.u, result.v) - target) < 1e-9


@pytest.mark.parametrize("samples_u", [1, 0])
def test_sparse_sphere_preserves_south_pole_starts(samples_u):
    surface = _constructed("sphere")
    targets = _xyz(
        "sphere", np.array([0.977, 0.993, 0.9999]), np.array([0.04, 0.09, 0.04])
    )
    result = surface.project_points_batch(
        targets, samples_per_span_u=samples_u, samples_per_span_v=1
    )
    points = surface.eval_batch(result.params_u, result.params_v)
    assert np.max(np.linalg.norm(points - targets, axis=1)) < 1e-9


def test_ranked_start_storage_is_bounded_by_available_samples():
    surface = _constructed("sphere")
    target = _xyz("sphere", np.array([0.22]), np.array([0.04]))[0]
    options = dict(samples_per_span_u=1, samples_per_span_v=1)
    expected = surface.project_point(target, top_k=100, **options)
    actual = surface.project_point(target, top_k=np.iinfo(np.intp).max, **options)
    assert (actual.u, actual.v, actual.distance) == (
        expected.u,
        expected.v,
        expected.distance,
    )


def test_scattered_sphere_near_fitted_pole():
    # RTGEOMDL-176. Preserve the coordinate order of the independent fit.
    def transform(points):
        return points[..., [1, 2, 0]] + np.array([3.0, -2.0, 5.0])

    u, v, points = _samples("sphere", True)
    fitted = _fixed_fit("sphere", u, v, transform(points))
    a, b, held = _held("sphere")
    indices = [919, 959, 997, 998, 999, 1037, 1038, 1039]
    rows, cols = np.unravel_index(indices, held.shape[:2])
    targets = np.ascontiguousarray(transform(held[rows, cols]))
    feasible = fitted.eval_batch(a[rows], b[cols])
    assert np.max(np.linalg.norm(feasible - targets, axis=1)) < 1e-9
    batch = fitted.project_points_batch(targets)
    projected = fitted.eval_batch(batch.params_u, batch.params_v)
    assert np.max(np.linalg.norm(projected - targets, axis=1)) < 1e-9


@pytest.mark.parametrize("scale", [1.0, 1e3])
def test_nearly_collapsed_edge_in_either_direction(scale):
    # A deterministic perturbation avoids dependence on fit roundoff.
    sphere = _constructed("sphere")
    ctrl = sphere.ctrlpts.copy()
    ctrl[:, -1, 0] = np.linspace(0, 1e-11, len(ctrl))
    surface = NurbsSurface(
        2, 2, scale * ctrl, sphere.knots_u, sphere.knots_v, sphere.weights
    )
    target = scale * _xyz("sphere", np.array([0.51]), np.array([0.9625]))[0]
    for patch in (surface, surface.swap_uv()):
        result = patch.project_point(target)
        assert np.linalg.norm(patch.eval(result.u, result.v) - target) < 1e-9 * scale


def test_noisy_cone_crowded_apex_starts():
    # RTGEOMDL-178. Noise opens the apex, but its entire sampled edge
    # outranks the closest inward sample on the original failing fit.
    def transform(points):
        return points[..., [1, 2, 0]] + np.array([3.0, -2.0, 5.0])

    u, v, points = _samples("cone", True)
    noisy = transform(points) + 1e-4 * np.random.default_rng(175).normal(size=points.shape)
    fitted = _fixed_fit("cone", u, v, noisy)
    a, b, held = _held("cone")
    # Include both sides of the seam and the opposite meridian. The noisy
    # fit need only match the feasible distance at the known parameters.
    rows = np.array([0, 24, 47])
    targets = np.ascontiguousarray(transform(held[rows, 35]))
    feasible = fitted.eval_batch(a[rows], np.full(len(rows), b[35]))
    bound = np.linalg.norm(feasible - targets, axis=1)
    for patch in (fitted, fitted.swap_uv()):
        batch = patch.project_points_batch(targets)
        projected = patch.eval_batch(batch.params_u, batch.params_v)
        assert np.all(np.linalg.norm(projected - targets, axis=1) <= bound + 1e-9)
        scalar = patch.project_point(targets[1])
        assert np.linalg.norm(patch.eval(scalar.u, scalar.v) - targets[1]) <= bound[1] + 1e-9
