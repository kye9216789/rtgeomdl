"""Python contract for joint rational surface fitting."""

import inspect

import numpy as np
import pytest

import rtgeomdl as rt


def test_rational_surface_signature():
    assert "fit_rational_surface" in rt.__all__
    assert str(inspect.signature(rt.fit_rational_surface)) == (
        "(points, degree_u, degree_v, num_ctrlpts_u, num_ctrlpts_v, *, "
        "init_mode='auto', smoothing_lambda=0.0, reparameterize=False, max_iter=60, "
        "tol=1e-11, point_weights=None, params_u=None, params_v=None, "
        "initial_surface=None, knots_u=None, knots_v=None)"
    )
    with pytest.raises(TypeError):
        rt.fit_rational_surface(np.zeros((12, 3)), 1, 1, 2, 2, "plane")


def test_grid_axes_and_paired_cloud_with_initial_surface():
    u, v = np.linspace(0.0, 1.0, 7), np.linspace(0.0, 1.0, 9)
    x, y = np.meshgrid(u, v, indexing="ij")
    grid = np.stack((x, y, x * y), axis=-1)
    knots = np.array([0.0, 0.0, 1.0, 1.0])
    fit = rt.fit_rational_surface(
        grid,
        1,
        1,
        2,
        2,
        params_u=u,
        params_v=v,
        knots_u=knots,
        knots_v=knots,
        point_weights=np.ones(x.size),
    )
    assert isinstance(fit, rt.ScatteredSurfaceFitResult)
    np.testing.assert_array_equal(fit.params_u, x.ravel())
    np.testing.assert_array_equal(fit.params_v, y.ravel())
    assert not fit.params_u.flags.writeable and not fit.params_v.flags.writeable
    order = np.random.default_rng(160).permutation(x.size)
    cloud = grid.reshape(-1, 3)[order]
    paired = rt.fit_rational_surface(
        cloud,
        1,
        1,
        2,
        2,
        params_u=x.ravel()[order],
        params_v=y.ravel()[order],
        initial_surface=fit.surface,
    )
    np.testing.assert_array_equal(paired.params_u, x.ravel()[order])
    np.testing.assert_array_equal(paired.params_v, y.ravel()[order])
    for result, points in ((fit, grid.reshape(-1, 3)), (paired, cloud)):
        predicted = result.surface.eval_batch(result.params_u, result.params_v)
        # Unit-scale bilinear patch, exact in this basis with unit control weights.
        assert np.linalg.norm(predicted - points, axis=1).max() < 1e-9
        assert 0 <= result.rms_error <= result.max_error < 1e-9


@pytest.mark.parametrize(
    "points, error",
    [
        (np.zeros((12, 3), dtype=np.float32), TypeError),
        (np.zeros((4, 5, 3), dtype=np.int64), TypeError),
        (np.zeros(36), TypeError),
        ([[0.0, 0.0, 0.0]], TypeError),
        (np.zeros((12, 2)), ValueError),
        (np.zeros((4, 5, 4)), ValueError),
        (np.asfortranarray(np.zeros((12, 3))), ValueError),
        (np.zeros((4, 10, 3))[:, ::2], ValueError),
    ],
)
def test_points_boundary(points, error):
    with pytest.raises(error):
        rt.fit_rational_surface(points, 1, 1, 2, 2)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"init_mode": "unknown"}, ValueError),
        ({"max_iter": True}, TypeError),
        ({"tol": np.bool_(False)}, TypeError),
        ({"smoothing_lambda": True}, TypeError),
        ({"reparameterize": 1}, TypeError),
        ({"initial_surface": object()}, TypeError),
        ({"params_u": np.ones(4)}, ValueError),
        ({"params_u": np.ones(20), "params_v": np.ones(20)}, ValueError),
        ({"params_u": np.ones(4), "params_v": np.ones(5, np.float32)}, TypeError),
        ({"point_weights": np.ones((4, 5))}, TypeError),
        ({"point_weights": np.ones(19)}, ValueError),
        ({"point_weights": np.ones(40)[::2]}, ValueError),
        ({"knots_u": np.ones(8)[::2]}, ValueError),
        ({"knots_v": [0.0, 0.0, 1.0, 1.0]}, TypeError),
    ],
)
def test_options_boundary(kwargs, error):
    with pytest.raises(error):
        rt.fit_rational_surface(np.zeros((4, 5, 3)), 1, 1, 2, 2, **kwargs)


def test_cloud_boundary():
    points = np.zeros((20, 3))
    with pytest.raises(ValueError, match="params_u and params_v"):
        rt.fit_rational_surface(
            points, 1, 1, 2, 2, params_u=np.ones(4), params_v=np.ones(5)
        )
    with pytest.raises(TypeError):
        rt.fit_rational_surface(points, True, 1, 2, 2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tol": np.nan},
        {"smoothing_lambda": -1.0},
        {"point_weights": np.zeros(20)},
        {"point_weights": np.full(20, -1.0)},
        {"knots_u": np.ones(2)},
    ],
)
def test_invalid_fit_inputs(kwargs):
    u, v = np.linspace(0.0, 1.0, 4), np.linspace(0.0, 1.0, 5)
    x, y = np.meshgrid(u, v, indexing="ij")
    with pytest.raises(rt.NurbsError):
        rt.fit_rational_surface(
            np.stack((x, y, x * y), axis=-1),
            1,
            1,
            2,
            2,
            params_u=u,
            params_v=v,
            **kwargs,
        )


def test_auto_cloud_and_active_weight_diagnostics():
    u, v = np.random.default_rng(159).random((2, 200))
    plane = np.column_stack((u, 2 * v, u + v))
    fit = rt.fit_rational_surface(plane, 1, 1, 2, 2, reparameterize=True)
    assert fit.max_error < 1e-11
    weights = np.linspace(0.1, 2.0, u.size)
    weights[0] = 0.0
    plane[0, 2] += 100
    plane[1, 2] += 0.1
    fit = rt.fit_rational_surface(
        plane, 1, 1, 2, 2, params_u=u, params_v=v,
        point_weights=weights, smoothing_lambda=0.01,
    )
    errors = np.linalg.norm(fit.surface.eval_batch(u, v) - plane, axis=1)
    assert errors[0] > 99
    assert fit.max_error == pytest.approx(errors[1:].max(), abs=1e-12)
    assert fit.rms_error == pytest.approx(
        np.sqrt(np.average(errors**2, weights=weights)), abs=1e-12
    )


def test_reject_incompatible_seed_and_zero_budget():
    t = np.linspace(0, 1, 5)
    x, y = np.meshgrid(t, t, indexing="ij")
    points = np.stack((x, y, x * y), axis=-1)
    seed = rt.fit_rational_surface(points, 1, 1, 2, 2).surface
    with pytest.raises(rt.NurbsError, match="initial_surface"):
        rt.fit_rational_surface(points, 1, 1, 2, 3, initial_surface=seed)
    with pytest.raises(rt.NurbsError, match="max_iter"):
        rt.fit_rational_surface(points, 1, 1, 2, 2, max_iter=0)
