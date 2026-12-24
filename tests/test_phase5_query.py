import math

import numpy as np
import pytest
from scipy.interpolate import PPoly
from scipy.optimize import minimize_scalar

import rtgeomdl
from rtgeomdl import Aabb, BatchProjection, NurbsCurve, ProjectionResult


def _scipy_global_project(curve: NurbsCurve, target: np.ndarray) -> tuple[float, float]:
    knots = curve.knots
    p = curve.degree
    n = curve.num_ctrlpts
    weights = curve.weights
    if weights is None:
        weights = np.ones(n)
    homogeneous = np.column_stack([curve.ctrlpts * weights[:, None], weights])
    coefficients = np.stack(
        [PPoly.from_spline((knots, column, p)).c for column in homogeneous.T],
        axis=-1,
    )
    best_u = float(knots[p])
    best_d = math.inf

    for i in range(p, n):
        a, b = float(knots[i]), float(knots[i + 1])
        if a == b:
            continue

        # Use the same span polynomial at both ends to include its two
        # one-sided endpoint values even when an adjacent span jumps.
        def distance(u: float) -> float:
            point = np.zeros(homogeneous.shape[1])
            for coefficient in coefficients[:, i, :]:
                point = point * (u - a) + coefficient
            return float(np.linalg.norm(point[:-1] / point[-1] - target))

        grid = np.linspace(a, b, 25)
        for u in grid:
            d = distance(u)
            if d < best_d:
                best_d = d
                best_u = float(u)

        for left, right in zip(grid[:-1], grid[1:], strict=True):
            res = minimize_scalar(
                distance,
                bounds=(float(left), float(right)),
                method="bounded",
                options={"xatol": 1e-13},
            )
            d = float(res.fun)
            if d < best_d:
                best_d = d
                best_u = float(res.x)

    return best_u, best_d


def _full_circle(radius: float = 2.0) -> NurbsCurve:
    r = radius
    s = math.sqrt(2.0) / 2.0
    ctrlpts = np.array(
        [
            [r, 0.0],
            [r, r],
            [0.0, r],
            [-r, r],
            [-r, 0.0],
            [-r, -r],
            [0.0, -r],
            [r, -r],
            [r, 0.0],
        ],
        dtype=np.float64,
    )
    knots = np.array(
        [0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0],
        dtype=np.float64,
    )
    weights = np.array([1.0, s, 1.0, s, 1.0, s, 1.0, s, 1.0], dtype=np.float64)
    return NurbsCurve(2, ctrlpts, knots, weights)


def _full_ellipse(a: float = 2.0, b: float = 1.0) -> NurbsCurve:
    s = math.sqrt(2.0) / 2.0
    ctrlpts = np.array(
        [
            [a, 0.0],
            [a, b],
            [0.0, b],
            [-a, b],
            [-a, 0.0],
            [-a, -b],
            [0.0, -b],
            [a, -b],
            [a, 0.0],
        ],
        dtype=np.float64,
    )
    knots = np.array(
        [0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0],
        dtype=np.float64,
    )
    weights = np.array([1.0, s, 1.0, s, 1.0, s, 1.0, s, 1.0], dtype=np.float64)
    return NurbsCurve(2, ctrlpts, knots, weights)


def test_hull_aabb_convex_hull_and_queries() -> None:
    crv = NurbsCurve(
        3,
        np.array(
            [
                [0.0, 0.0, -1.0],
                [1.0, 3.0, 0.5],
                [2.5, -1.5, 2.0],
                [4.0, 2.0, -0.5],
                [5.5, 0.5, 1.5],
            ],
            dtype=np.float64,
        ),
        np.array([0.0, 0.0, 0.0, 0.0, 0.45, 1.0, 1.0, 1.0, 1.0], dtype=np.float64),
        np.array([1.0, 0.7, 1.6, 0.9, 1.0], dtype=np.float64),
    )

    box = crv.hull_aabb()
    box_fn = rtgeomdl.hull_aabb(crv)
    assert isinstance(box, Aabb)
    assert box.dim == 3
    assert np.array_equal(box.min, box_fn.min)
    assert np.array_equal(box.max, box_fn.max)
    assert np.array_equal(box.min, np.array([0.0, -1.5, -1.0]))
    assert np.array_equal(box.max, np.array([5.5, 3.0, 2.0]))

    us = np.linspace(0.0, 1.0, 200, dtype=np.float64)
    pts = crv.eval_batch(us)
    for pt in pts:
        assert box.contains_point(pt)
        assert box.distance_to_point(pt) == 0.0

    outside = np.array([8.5, 7.0, 2.0], dtype=np.float64)
    assert not box.contains_point(outside)
    assert math.isclose(box.distance_sq_to_point(outside), 25.0, rel_tol=0.0, abs_tol=1e-14)
    assert math.isclose(box.distance_to_point(outside), 5.0, rel_tol=0.0, abs_tol=1e-14)

    shifted = crv.transform_affine(
        np.eye(3, dtype=np.float64),
        np.array([10.0, 0.0, 0.0], dtype=np.float64),
    )
    assert not box.intersects(shifted.hull_aabb())
    assert box.intersects(crv.hull_aabb())


def test_project_point_matches_scipy_oracle_3d_rational_and_polyline() -> None:
    crv = NurbsCurve(
        3,
        np.array(
            [
                [0.0, 0.0, 0.0],
                [0.8, 2.2, 0.5],
                [1.9, -0.7, 1.4],
                [3.4, 2.5, 2.1],
                [4.8, 0.2, 1.0],
                [6.2, -1.3, 2.9],
            ],
            dtype=np.float64,
        ),
        np.array([0.0, 0.0, 0.0, 0.0, 0.3, 0.72, 1.0, 1.0, 1.0, 1.0], dtype=np.float64),
        np.array([1.0, 0.75, 1.4, 0.85, 1.25, 1.0], dtype=np.float64),
    )

    rng = np.random.default_rng(42)
    sample_us = np.linspace(0.0, 1.0, 15, dtype=np.float64)
    on_curve = crv.eval_batch(sample_us)
    off_curve = on_curve + rng.normal(scale=0.6, size=on_curve.shape)
    far_pts = np.array(
        [[-2.0, -2.0, -2.0], [9.0, -4.0, 6.0], [3.0, 5.0, -1.0]],
        dtype=np.float64,
    )
    for u_true, target in zip(sample_us, on_curve):
        res = crv.project_point(target)
        assert isinstance(res, ProjectionResult)
        assert res.converged
        assert res.distance < 1e-12
        assert abs(res.u - float(u_true)) < 1e-12
        assert np.allclose(res.point, target, rtol=0.0, atol=1e-12)

    all_targets = np.ascontiguousarray(np.vstack([off_curve, far_pts]))

    for target in all_targets:
        res = crv.project_point(target)
        assert isinstance(res, ProjectionResult)
        assert res.converged
        ref_u, ref_d = _scipy_global_project(crv, target)
        assert res.distance <= ref_d + 1e-12
        assert abs(res.distance - ref_d) < 1e-9
        assert np.allclose(res.point, crv.eval(res.u), rtol=0.0, atol=1e-12)
        if 1e-6 < res.u < 1.0 - 1e-6 and res.distance > 1e-9:
            ders = crv.eval_ders(res.u, 1)
            cos_err = abs(float(np.dot(ders[1], res.point - target))) / (
                float(np.linalg.norm(ders[1])) * res.distance
            )
            assert cos_err < 1e-9
        if abs(res.u - ref_u) > 1e-6:
            assert abs(res.distance - ref_d) < 1e-10

    polyline = NurbsCurve(
        1,
        np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]], dtype=np.float64),
        np.array([0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0], dtype=np.float64),
    )
    mid_res = polyline.project_point(np.array([1.0, -0.5], dtype=np.float64))
    assert mid_res.converged
    assert math.isclose(mid_res.u, 1.0 / 6.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(mid_res.distance, 0.5, rel_tol=0.0, abs_tol=1e-12)
    corner_res = polyline.project_point(np.array([3.0, -1.0], dtype=np.float64))
    assert corner_res.converged
    assert math.isclose(corner_res.u, 1.0 / 3.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(corner_res.distance, math.sqrt(2.0), rel_tol=0.0, abs_tol=1e-12)


def test_project_point_sharp_bug_catching_cases() -> None:
    circle = _full_circle(2.5)
    center = circle.project_point(np.array([0.0, 0.0], dtype=np.float64))
    assert center.converged
    assert math.isclose(center.distance, 2.5, rel_tol=0.0, abs_tol=1e-12)

    ellipse = _full_ellipse(2.0, 1.0)
    cusp = np.array([1.5, 0.0], dtype=np.float64)
    ev = ellipse.project_point(cusp)
    assert ev.converged
    assert math.isclose(ev.distance, 0.5, rel_tol=0.0, abs_tol=1e-12)
    assert np.allclose(ev.point, np.array([2.0, 0.0]), rtol=0.0, atol=1e-6)

    theta = math.radians(37.0)
    rot = np.array(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        dtype=np.float64,
    )
    rot_ellipse = ellipse.transform_affine(rot, np.zeros(2, dtype=np.float64))
    rot_cusp = rot @ cusp
    rot_ev = rot_ellipse.project_point(rot_cusp)
    assert rot_ev.converged
    assert math.isclose(rot_ev.distance, 0.5, rel_tol=0.0, abs_tol=1e-12)
    assert np.allclose(rot_ev.point, rot @ np.array([2.0, 0.0]), rtol=0.0, atol=1e-5)

    c0_kink = NurbsCurve(
        2,
        np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [1.5, 0.5], [2.0, 0.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0], dtype=np.float64),
    )
    kink_cold = c0_kink.project_point(np.array([1.0, 2.2], dtype=np.float64))
    kink_warm = c0_kink.project_point(np.array([1.0, 2.2], dtype=np.float64), init_u=0.15)
    assert kink_cold.converged and kink_warm.converged
    assert math.isclose(kink_cold.u, 0.5, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(kink_warm.u, 0.5, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(kink_cold.distance, 1.2, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(kink_warm.distance, 1.2, rel_tol=0.0, abs_tol=1e-12)

    parabola = NurbsCurve(
        2,
        np.array([[-2.0, 4.0], [0.0, -4.0], [2.0, 4.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
    )
    beyond = parabola.project_point(np.array([0.0, 2.0], dtype=np.float64))
    assert beyond.converged
    assert math.isclose(beyond.distance, math.sqrt(1.75), rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(abs(float(beyond.point[0])), math.sqrt(1.5), rel_tol=0.0, abs_tol=1e-10)
    assert math.isclose(float(beyond.point[1]), 1.5, rel_tol=0.0, abs_tol=1e-10)

    warm_from_max = parabola.project_point(np.array([0.01, 2.0], dtype=np.float64), init_u=0.5)
    assert warm_from_max.converged
    ref_u, ref_d = _scipy_global_project(parabola, np.array([0.01, 2.0], dtype=np.float64))
    assert abs(warm_from_max.distance - ref_d) < 1e-10
    assert abs(warm_from_max.u - ref_u) < 1e-8


def test_periodic_wrap_batch_soa_and_validation_errors() -> None:
    from scipy.interpolate import BSpline

    p = 3
    base = np.array(
        [
            [2.0, 0.0],
            [1.0, 1.8],
            [-1.2, 1.5],
            [-2.0, -0.4],
            [-0.5, -1.9],
            [1.4, -1.3],
        ],
        dtype=np.float64,
    )
    wrapped = np.ascontiguousarray(np.vstack([base, base[:p]]))
    kv = rtgeomdl.generate_periodic_knots(p, len(wrapped))
    periodic = NurbsCurve(p, wrapped, kv)
    a, b = periodic.domain
    target = periodic.eval(a + 0.015 * (b - a))

    wrapped_res = periodic.project_point(target, init_u=b - 0.01 * (b - a))
    assert wrapped_res.converged
    assert wrapped_res.distance < 1e-11

    clamped_open = periodic.project_point(target, init_u=b - 0.01 * (b - a), periodic=False)
    assert clamped_open.converged
    assert clamped_open.u <= b and clamped_open.u >= a

    radius = 1.5
    circle = _full_circle(radius)
    n_batch = 256
    us = np.linspace(0.0, 1.0, n_batch, endpoint=False, dtype=np.float64)
    pts = circle.eval_batch(us)
    radii = 1.0 + 0.35 * np.sin(7.0 * np.pi * us)
    targets = np.ascontiguousarray(pts * radii[:, None])
    inits = np.ascontiguousarray((us + 0.01 * np.cos(5.0 * us)) % 1.0)

    batch_cold = circle.project_points_batch(targets)
    batch_warm = circle.project_points_batch(targets, init_u=inits)
    assert isinstance(batch_cold, BatchProjection)
    assert len(batch_cold) == n_batch
    assert batch_cold.params.shape == (n_batch,)
    assert batch_cold.points.shape == (n_batch, 2)
    assert batch_cold.distances.shape == (n_batch,)
    assert batch_cold.iterations.shape == (n_batch,)
    assert batch_cold.converged.shape == (n_batch,)
    assert np.all(batch_cold.converged)
    assert np.all(batch_warm.converged)
    assert np.allclose(batch_cold.distances, batch_warm.distances, rtol=0.0, atol=1e-10)
    # On a circle the minimizer is radial. A distance tie of delta can
    # hide a chord of length sqrt(R/r * delta * (2*d_min + delta)).
    target_radius = np.linalg.norm(targets, axis=1)
    min_distance = np.abs(target_radius - radius)
    ref_points = targets * (radius / target_radius)[:, None]
    delta = 16 * np.finfo(np.float64).eps * min_distance
    chord_budget = np.sqrt(radius / target_radius * delta * (2 * min_distance + delta))
    weights = circle.weights
    homogeneous = np.column_stack([circle.ctrlpts * weights[:, None], weights])
    scipy_circle = BSpline(circle.knots, homogeneous, circle.degree, extrapolate=False)
    u0, u1 = circle.domain
    # Independent Cartesian evaluation and residual norm differ only by
    # floating-point roundoff, on the length scale of this fixture.
    roundoff_budget = 64 * np.finfo(np.float64).eps * np.maximum(radius, target_radius)
    # This fixture's warm projection resolves the tangent component to about
    # 2.4e-10 radii. Allow 1e-9 of the length scale to cover solver variation.
    tangent_budget = 1e-9 * np.maximum(radius, target_radius)
    for batch in (batch_cold, batch_warm):
        assert batch.params.shape == (n_batch,)
        assert np.all(np.isfinite(batch.params))
        assert np.all((u0 <= batch.params) & (batch.params <= u1))
        assert batch.points.shape == ref_points.shape
        assert batch.distances.shape == min_distance.shape

        evaluated_homogeneous = scipy_circle(batch.params)
        evaluated = evaluated_homogeneous[:, :2] / evaluated_homogeneous[:, 2, None]
        point_error = np.linalg.norm(batch.points - evaluated, axis=1)
        assert np.all(point_error <= roundoff_budget), ("parameter/point", point_error.max())
        residual = batch.points - targets
        distance_error = np.abs(batch.distances - np.linalg.norm(residual, axis=1))
        assert np.all(distance_error <= roundoff_budget), ("residual norm", distance_error.max())

        tangent = evaluated[:, [1, 0]] * [-1.0, 1.0]
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        tangent_residual = np.abs(np.sum(tangent * residual, axis=1))
        assert np.all(tangent_residual <= tangent_budget), ("tangential residual", tangent_residual.max())

        np.testing.assert_allclose(
            batch.distances, min_distance, rtol=0.0, atol=1e-10, equal_nan=False
        )
        chord_error = np.linalg.norm(batch.points - ref_points, axis=1)
        assert np.all(chord_error <= 1e-10 + chord_budget), np.max(chord_error - chord_budget)
    assert np.allclose(batch_cold.points, batch_warm.points, rtol=1e-5, atol=1e-10)

    for idx in (0, 17, 128, 255):
        single = circle.project_point(targets[idx])
        assert abs(float(batch_cold.distances[idx]) - single.distance) < 1e-12

    empty = circle.project_points_batch(np.empty((0, 2), dtype=np.float64))
    assert len(empty) == 0
    assert empty.points.shape == (0, 2)

    with pytest.raises(ValueError, match="C-contiguous"):
        circle.project_points_batch(np.asfortranarray(targets))
    with pytest.raises(ValueError, match="shape"):
        circle.project_points_batch(np.zeros((4, 3), dtype=np.float64))
    with pytest.raises(ValueError, match="mismatch"):
        circle.project_points_batch(targets[:4], init_u=np.zeros(2, dtype=np.float64))
    with pytest.raises(ValueError, match="non-finite"):
        circle.project_point(np.array([np.nan, 0.0], dtype=np.float64))
    with pytest.raises(ValueError, match="non-finite"):
        circle.project_point(np.array([1.0, 0.0], dtype=np.float64), init_u=float("inf"))
    with pytest.raises(ValueError, match="point_tol"):
        circle.project_point(np.array([1.0, 0.0], dtype=np.float64), point_tol=-1.0)
    with pytest.raises(ValueError, match="max_iter"):
        circle.project_point(np.array([1.0, 0.0], dtype=np.float64), max_iter=0)
    with pytest.raises(ValueError, match="top_k"):
        circle.project_point(np.array([1.0, 0.0], dtype=np.float64), top_k=0)


def test_phase5_review_edge_cases_and_scipy_parity() -> None:
    circle = _full_circle(2.5)
    center = circle.project_point(np.array([0.0, 0.0], dtype=np.float64))
    assert center.converged
    assert math.isclose(center.distance, 2.5, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(center.u, 0.0, rel_tol=0.0, abs_tol=1e-12)

    figure8 = NurbsCurve(
        3,
        np.array(
            [
                [0.0, 0.0],
                [1.2, 1.5],
                [2.2, 0.0],
                [1.2, -1.5],
                [0.0, 0.0],
                [-1.2, 1.5],
                [-2.2, 0.0],
                [-1.2, -1.5],
                [0.0, 0.0],
            ],
            dtype=np.float64,
        ),
        np.array(
            [0.0, 0.0, 0.0, 0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0, 1.0, 1.0, 1.0],
            dtype=np.float64,
        ),
    )
    for target in (
        np.array([0.05, 0.02], dtype=np.float64),
        np.array([-0.15, 0.3], dtype=np.float64),
    ):
        res = figure8.project_point(target)
        _, ref_d = _scipy_global_project(figure8, target)
        assert res.converged
        assert abs(res.distance - ref_d) < 1e-9

    ellipse = _full_ellipse(2.0, 1.0)
    ev_int_target = np.array([0.5, 0.0], dtype=np.float64)
    ev_int = ellipse.project_point(ev_int_target)
    _, ref_ev_d = _scipy_global_project(ellipse, ev_int_target)
    assert ev_int.converged
    assert abs(ev_int.distance - ref_ev_d) < 1e-9

    heavy_rat = NurbsCurve(
        2,
        np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
        np.array([1.0, 1000.0, 1.0], dtype=np.float64),
    )
    heavy_target = np.array([1.0, 2.1], dtype=np.float64)
    heavy_res = heavy_rat.project_point(heavy_target)
    _, ref_heavy_d = _scipy_global_project(heavy_rat, heavy_target)
    assert heavy_res.converged
    assert abs(heavy_res.distance - ref_heavy_d) < 1e-9

    unclamped = NurbsCurve(
        3,
        np.array(
            [[0.0, 0.0], [1.0, 2.0], [2.0, -1.0], [3.0, 1.5], [4.0, 0.0], [5.0, 2.0]],
            dtype=np.float64,
        ),
        np.array([-0.3, -0.2, -0.1, 0.0, 0.35, 0.7, 1.0, 1.1, 1.2, 1.3], dtype=np.float64),
    )
    assert not unclamped.is_clamped
    u_target = np.array([2.2, 0.9], dtype=np.float64)
    u_res = unclamped.project_point(u_target)
    _, ref_u_d = _scipy_global_project(unclamped, u_target)
    assert u_res.converged
    assert abs(u_res.distance - ref_u_d) < 1e-9

    p = 3
    base = np.array(
        [
            [2.0, 0.0],
            [1.0, 1.8],
            [-1.2, 1.5],
            [-2.0, -0.4],
            [-0.5, -1.9],
            [1.4, -1.3],
        ],
        dtype=np.float64,
    )
    wrapped = np.ascontiguousarray(np.vstack([base, base[:p]]))
    periodic = NurbsCurve(p, wrapped, rtgeomdl.generate_periodic_knots(p, len(wrapped)))
    a, b = periodic.domain
    target_end = periodic.eval(b - 0.015 * (b - a))
    wrap_ab = periodic.project_point(target_end, init_u=a + 0.01 * (b - a))
    assert wrap_ab.converged
    assert wrap_ab.distance < 1e-11

    closed_kink = NurbsCurve(
        2,
        np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [1.0, -1.0], [0.0, 0.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0], dtype=np.float64),
    )
    seam_target = np.array([-1.0, 0.0], dtype=np.float64)
    for init_u in (None, 0.0, 0.05, 0.95):
        seam_res = closed_kink.project_point(seam_target, init_u=init_u)
        assert seam_res.converged
        assert math.isclose(seam_res.distance, 1.0, rel_tol=0.0, abs_tol=1e-12)

    parabola = NurbsCurve(
        2,
        np.array([[-2.0, 4.0], [0.0, -4.0], [2.0, 4.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
    )
    non_conv = parabola.project_point(
        np.array([2.0, 4.0], dtype=np.float64),
        init_u=0.05,
        max_iter=1,
    )
    assert not non_conv.converged
    assert non_conv.iterations == 1
