"""Check the example's held-out geometry independently of native projection."""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.interpolate import BSpline


@pytest.fixture(scope="module")
def example(load_example):
    return load_example("freeform_recovery.py")


def evaluate(surface, u, v):
    nu, nv = surface.ctrlpts.shape[:2]
    bu = BSpline(surface.knots_u, np.eye(nu), surface.degree_u)(u)
    bv = BSpline(surface.knots_v, np.eye(nv), surface.degree_v)(v)
    basis = bu[:, :, None] * bv[:, None, :] * surface.weights
    return np.einsum("nij,ijd->nd", basis, surface.ctrlpts) / basis.sum((1, 2))[:, None]


def bind_fit(native_fit, args, kwargs):
    bound = inspect.signature(native_fit).bind(*args, **kwargs)
    bound.apply_defaults()
    return bound.arguments


def checked_fit(native_fit, args, kwargs, options, knots, max_iter, inferred):
    assert tuple(options[name] for name in (
        "degree_u", "degree_v", "num_ctrlpts_u", "num_ctrlpts_v",
    )) == (3, 2, 6, 5)
    assert options["init_mode"] == "plane"
    assert options["reparameterize"] == inferred
    assert options["max_iter"] == max_iter
    assert options["smoothing_lambda"] == 0.0
    assert options["tol"] == 1e-11
    assert options["point_weights"] is None
    np.testing.assert_array_equal(options["knots_u"], knots[0])
    np.testing.assert_array_equal(options["knots_v"], knots[1])
    arrays = [options[name] for name in ("points", "params_u", "params_v", "knots_u", "knots_v")]
    snapshots = [(array, array.copy()) for array in arrays if array is not None]
    fit = native_fit(*args, **kwargs)
    for array, before in snapshots:
        np.testing.assert_array_equal(array, before)
    surface = fit.surface
    assert (surface.degree_u, surface.degree_v) == (3, 2)
    np.testing.assert_array_equal(surface.knots_u, knots[0])
    np.testing.assert_array_equal(surface.knots_v, knots[1])
    assert surface.ctrlpts.shape == (6, 5, 3)
    assert surface.weights.shape == (6, 5)
    assert np.all(surface.weights > 0)
    for params in (fit.params_u, fit.params_v):
        assert params.shape == (len(options["points"]),)
        assert np.all((0 <= params) & (params <= 1))
    return fit


def checked_assess(monkeypatch, assess, surface, targets, tol):
    expected = targets.copy()
    project = type(surface).project_points_batch
    candidates = []

    def record_projection(self, *args, **kwargs):
        bound = inspect.signature(project).bind(self, *args, **kwargs)
        bound.apply_defaults()
        options = bound.arguments
        assert self is surface
        np.testing.assert_array_equal(options["targets"], expected)
        assert options["point_tol"] == tol
        assert options["cosine_tol"] == 1e-12
        assert options["max_iter"] == 64
        assert options["samples_per_span_u"] == options["samples_per_span_v"] == 0
        assert options["top_k"] == 4
        result = project(self, *args, **kwargs)
        candidates.append((result.params_u.copy(), result.params_v.copy(), result.converged.copy()))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(type(surface), "project_points_batch", record_projection)
        distances, flags = assess(surface, targets, point_tol=tol)
    np.testing.assert_array_equal(targets, expected)
    ((u, v, converged),) = candidates
    for params in (u, v):
        assert params.shape == (len(expected),)
        assert np.all((0 <= params) & (params <= 1))
    residuals = np.linalg.norm(evaluate(surface, u, v) - expected, axis=1)
    np.testing.assert_allclose(distances, residuals, atol=1e-12, rtol=0, equal_nan=False)
    np.testing.assert_array_equal(flags, converged)
    return distances, flags, residuals


def test_missing_disk_recovery(example):
    knots = example.KU.copy(), example.KV.copy()
    uv, clean, noisy, held, targets = example.sample_patch()
    assert clean.shape == noisy.shape == (len(uv[0]), 3)
    assert targets.shape == (len(held[0]), 3)
    uv_rows = np.concatenate((np.column_stack(uv), np.column_stack(held)))
    assert len(uv_rows) == len(np.unique(uv_rows, axis=0)) == 320
    assert np.all((0 <= uv_rows) & (uv_rows <= 1))
    assert np.all(np.hypot(uv[0] - 0.5, uv[1] - 0.5) >= 0.16)
    assert len(targets) > 0 and np.all(np.hypot(held[0] - 0.5, held[1] - 0.5) < 0.16)
    assert 0.015 < np.std(noisy - clean) < 0.025
    fit = example.recover(clean, uv)
    assert fit.converged
    np.testing.assert_array_equal(fit.params_u, uv[0])
    np.testing.assert_array_equal(fit.params_v, uv[1])
    np.testing.assert_array_equal(fit.surface.knots_u, knots[0])
    np.testing.assert_array_equal(fit.surface.knots_v, knots[1])
    assert np.all(fit.surface.weights > 0) and np.ptp(fit.surface.weights) > 0.1
    errors = np.linalg.norm(evaluate(fit.surface, *held) - targets, axis=1)
    assert errors.max() < 1e-9  # millimetres, clean known-UV fixture only


def test_noisy_fit_keeps_all_local_candidates(example, monkeypatch):
    knots = example.KU.copy(), example.KV.copy()
    uv, _, noisy, _, targets = example.sample_patch()
    expected = noisy.copy(), uv[0].copy(), uv[1].copy()
    native_fit = example.rt.fit_rational_surface
    fits = []

    def record_fit(*args, **kwargs):
        options = bind_fit(native_fit, args, kwargs)
        fit = checked_fit(native_fit, args, kwargs, options, knots, max_iter=1, inferred=False)
        assert options["initial_surface"] is None
        for key, before in zip(("points", "params_u", "params_v"), expected):
            np.testing.assert_array_equal(options[key], before)
        np.testing.assert_array_equal(fit.params_u, expected[1])
        np.testing.assert_array_equal(fit.params_v, expected[2])
        fits.append(fit)
        return fit

    monkeypatch.setattr(example.rt, "fit_rational_surface", record_fit)
    fit = example.recover(noisy, uv, max_iter=1)
    assert len(fits) == 1 and fit is fits[0]
    for array, before in zip((noisy, *uv), expected):
        np.testing.assert_array_equal(array, before)
    assert not fit.converged and fit.iterations == 1
    for tol in (None, 1e-13):
        checked_assess(monkeypatch, example.assess, fit.surface, targets, tol)
    np.testing.assert_array_equal(example.KU, knots[0])
    np.testing.assert_array_equal(example.KV, knots[1])

    u, v = np.array([0.31, 0.17, 0.79]), np.array([0.71, 0.37, 0.61])
    converged = np.array([True, False, True])
    queries = np.zeros((3, 3))

    class Surface:
        def project_points_batch(self, points, *, point_tol):
            np.testing.assert_array_equal(points, queries)
            assert point_tol == 1e-13
            return SimpleNamespace(params_u=u, params_v=v, converged=converged,
                                   distances=np.full(3, np.inf))

        def eval_batch(self, params_u, params_v):
            np.testing.assert_array_equal(params_u, u)
            np.testing.assert_array_equal(params_v, v)
            return np.column_stack((u, v, np.ones_like(u)))

    distances, flags = example.assess(Surface(), queries, point_tol=1e-13)
    np.testing.assert_array_equal(flags, converged)
    np.testing.assert_allclose(distances, np.sqrt(u**2 + v**2 + 1), atol=1e-12, rtol=0)


def test_example_reports_both_initializations_and_tolerances(example, capsys, monkeypatch):
    knots = example.KU.copy(), example.KV.copy()
    sample = example.sample_patch()
    uv, clean, noisy, held, targets = sample
    native_fit = example.rt.fit_rational_surface
    inputs = [(a, a.copy()) for a in (*uv, clean, noisy, *held, targets)]
    test_uv = tuple(a.copy() for a in held)
    native_assess = example.assess
    labels = (
        "clean, known UV",
        "noisy, known UV",
        "noisy, inferred UV",
        "noisy, inferred UV + flat seed",
    )
    expected_pairs = [
        np.column_stack((points, *uv)) for points in (clean, noisy)
    ]
    expected_noisy = noisy.copy()
    expected_targets = targets.copy()
    fits = []
    tolerances = []
    known_errors = []
    expected_rows = [
        f"{len(clean)} observations, {len(targets)} held out in the hole (mm)",
        "Noisy scans have 0.02 mm standard deviation per coordinate.",
    ]

    def sorted_rows(rows):
        return rows[np.lexsort(rows.T)]

    def record_fit(*args, **kwargs):
        index = len(fits)
        options = bind_fit(native_fit, args, kwargs)
        points = options["points"]
        u, v = options["params_u"], options["params_v"]
        if index < 2:
            # Compare whole XYZ/UV rows so permutations cannot break pairing.
            assert u is not None and v is not None
            np.testing.assert_array_equal(
                sorted_rows(np.column_stack((points, u, v))),
                sorted_rows(expected_pairs[index]),
            )
        else:
            assert u is None and v is None
            np.testing.assert_array_equal(sorted_rows(points), sorted_rows(expected_noisy))

        seed = options["initial_surface"]
        if index == 3:
            assert seed is not None
            x, y = np.meshgrid(np.linspace(0, 120, 6), np.linspace(0, 80, 5), indexing="ij")
            seed_weights = None if seed.weights is None else seed.weights.copy()

            def check_seed():
                assert (seed.degree_u, seed.degree_v) == (3, 2)
                np.testing.assert_array_equal(seed.weights, seed_weights)
                if seed_weights is not None:
                    np.testing.assert_array_equal(seed_weights, np.ones_like(x))
                expected = np.stack((x, y, np.zeros_like(x)), axis=-1)
                np.testing.assert_array_equal(seed.ctrlpts, expected)
                np.testing.assert_array_equal(seed.knots_u, knots[0])
                np.testing.assert_array_equal(seed.knots_v, knots[1])

            check_seed()
        else:
            assert seed is None

        fit = checked_fit(native_fit, args, kwargs, options, knots, max_iter=30, inferred=index >= 2)
        if seed is not None:
            check_seed()
        xyz = evaluate(fit.surface, fit.params_u, fit.params_v)
        squared_distances = np.sum((xyz - points) ** 2, axis=1)
        rms = np.sqrt(np.average(squared_distances, weights=options["point_weights"]))
        np.testing.assert_allclose(fit.rms_error, rms, atol=1e-12, rtol=0, equal_nan=False)
        fits.append(fit)
        expected_rows.append("")
        expected_rows.append(
            f"{labels[index]}: converged={fit.converged}, steps={fit.iterations}, "
            f"training RMS={fit.rms_error:.3g}"
        )
        if not fit.converged:
            expected_rows.append(
                "Check UV pairing and compare the residual with the noise level."
                if index < 2 else "Check coverage and try a seed aligned to the scan."
            )
        if index < 2:
            np.testing.assert_array_equal(fit.params_u, u)
            np.testing.assert_array_equal(fit.params_v, v)
            # Reproduce display rounding from the actual evaluator. Independent
            # geometry is checked above, including errors near roundoff.
            errors = np.linalg.norm(fit.surface.eval_batch(*test_uv) - expected_targets, axis=1)
            known_errors.append(errors)
            expected_rows.append(f"  known-UV max={errors.max():.3g}")
        return fit

    def record_assess(surface, points, *, point_tol=None):
        fitted = fits[-1].surface
        np.testing.assert_array_equal(surface.ctrlpts, fitted.ctrlpts)
        np.testing.assert_array_equal(surface.weights, fitted.weights)
        np.testing.assert_array_equal(surface.knots_u, fitted.knots_u)
        np.testing.assert_array_equal(surface.knots_v, fitted.knots_v)
        np.testing.assert_array_equal(points, expected_targets)
        tolerances.append(point_tol)
        distances, flags, residuals = checked_assess(
            monkeypatch, native_assess, surface, points, point_tol
        )
        if len(fits) > 2:
            assert residuals.max() < 0.20, f"held-out max: {residuals.max():.6g} mm"
        expected_rows.append(
            f"  point_tol={point_tol}: median={np.median(distances):.3g}, max={distances.max():.3g}, "
            f"unconverged={len(flags) - flags.sum()}/{len(flags)}"
        )
        if len(fits) <= 2 and np.any(distances > known_errors[-1] + 1e-9):
            expected_rows.append(
                "  A known UV is closer by >1e-9 mm. Retry project_point with init_uv."
            )
        if not flags.all():
            expected_rows.append("  Inspect returned UVs and retry with more projection starts.")
        return distances, flags

    monkeypatch.setattr(example, "sample_patch", lambda: sample)
    monkeypatch.setattr(example.rt, "fit_rational_surface", record_fit)
    monkeypatch.setattr(example, "assess", record_assess)
    example.main()
    rows = capsys.readouterr().out.splitlines()
    for array, before in inputs:
        np.testing.assert_array_equal(array, before)
    np.testing.assert_array_equal(example.KU, knots[0])
    np.testing.assert_array_equal(example.KV, knots[1])
    assert len(fits) == len(labels)
    assert tolerances == [None, 1e-13] * len(labels)
    assert rows == expected_rows


def test_example_warns_when_known_uv_is_closer(example, capsys, monkeypatch):
    sample = example.sample_patch()
    targets = sample[-1]
    surface = SimpleNamespace(eval_batch=lambda u, v: targets.copy())
    fit = SimpleNamespace(surface=surface, converged=True, iterations=1, rms_error=0.0)

    def assess(surface, points, *, point_tol):
        distances = np.zeros(len(points))
        distances[0] = 2e-9 if point_tol is None else 1e-9
        flags = np.ones(len(points), dtype=bool)
        flags[-1] = point_tol is None
        return distances, flags

    monkeypatch.setattr(example, "sample_patch", lambda: sample)
    monkeypatch.setattr(example, "recover", lambda *args: fit)
    monkeypatch.setattr(example, "assess", assess)
    example.main()
    rows = capsys.readouterr().out.splitlines()
    closer = "  A known UV is closer by >1e-9 mm. Retry project_point with init_uv."
    retry = "  Inspect returned UVs and retry with more projection starts."
    assert rows.count(closer) == 2
    assert rows.count(retry) == 4
    projections = [i for i, row in enumerate(rows) if row.startswith("  point_tol=")]
    assert len(projections) == 8
    for index, line in enumerate(projections):
        if index % 2:
            assert rows[line + 1] == retry
        elif index < 4:
            assert rows[line + 1] == closer
