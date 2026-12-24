"""Check the example's held-out geometry independently of native projection."""

import inspect
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import BSpline

from test_showcases import _load_example

example = _load_example("freeform_recovery.py")


def evaluate(surface, u, v):
    nu, nv = surface.ctrlpts.shape[:2]
    bu = BSpline(surface.knots_u, np.eye(nu), surface.degree_u)(u)
    bv = BSpline(surface.knots_v, np.eye(nv), surface.degree_v)(v)
    basis = bu[:, :, None] * bv[:, None, :] * surface.weights
    return np.einsum("nij,ijd->nd", basis, surface.ctrlpts) / basis.sum((1, 2))[:, None]


def test_missing_disk_recovery():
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
    np.testing.assert_array_equal(fit.surface.knots_u, example.KU)
    np.testing.assert_array_equal(fit.surface.knots_v, example.KV)
    assert np.all(fit.surface.weights > 0) and np.ptp(fit.surface.weights) > 0.1
    errors = np.linalg.norm(evaluate(fit.surface, *held) - targets, axis=1)
    assert errors.max() < 1e-9  # millimetres, clean known-UV fixture only


def test_noisy_fit_keeps_all_local_candidates():
    uv, _, noisy, _, targets = example.sample_patch()
    fit = example.recover(noisy, uv, max_iter=1)
    assert not fit.converged and fit.iterations == 1
    for tol in (None, 1e-13):
        distances, flags = example.assess(fit.surface, targets, point_tol=tol)
        result = fit.surface.project_points_batch(targets, point_tol=tol)
        xyz = evaluate(fit.surface, result.params_u, result.params_v)
        np.testing.assert_allclose(
            distances, np.linalg.norm(xyz - targets, axis=1), atol=1e-12, rtol=0, equal_nan=False
        )
        np.testing.assert_array_equal(flags, result.converged)


    # Native convergence of individual candidates can vary. Force a mixed
    # result to check order and preservation of an unconverged candidate.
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


def test_example_reports_both_initializations_and_tolerances(capsys, monkeypatch):
    sample = example.sample_patch()
    uv, clean, noisy, held, targets = sample
    native_fit = example.rt.fit_rational_surface
    fit_signature = inspect.signature(native_fit)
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
    expected_rows = []

    def sorted_rows(rows):
        return rows[np.lexsort(rows.T)]

    def record_fit(*args, **kwargs):
        bound = fit_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        options = bound.arguments
        index = len(fits)
        assert tuple(options[name] for name in (
            "degree_u", "degree_v", "num_ctrlpts_u", "num_ctrlpts_v",
        )) == (3, 2, 6, 5)
        assert options["init_mode"] == "plane"
        assert options["reparameterize"] == (index >= 2)
        np.testing.assert_array_equal(options["knots_u"], example.KU)
        np.testing.assert_array_equal(options["knots_v"], example.KV)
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
            assert (seed.degree_u, seed.degree_v) == (3, 2)
            if seed.weights is not None:
                np.testing.assert_array_equal(seed.weights, np.ones_like(x))
            np.testing.assert_array_equal(seed.ctrlpts, np.stack((x, y, np.zeros_like(x)), axis=-1))
            np.testing.assert_array_equal(seed.knots_u, example.KU)
            np.testing.assert_array_equal(seed.knots_v, example.KV)
        else:
            assert seed is None

        fit = native_fit(*args, **kwargs)
        for params in (fit.params_u, fit.params_v):
            assert params.shape == (len(points),)
            assert np.all((0 <= params) & (params <= 1))
        xyz = evaluate(fit.surface, fit.params_u, fit.params_v)
        squared_distances = np.sum((xyz - points) ** 2, axis=1)
        rms = np.sqrt(np.average(squared_distances, weights=options["point_weights"]))
        np.testing.assert_allclose(fit.rms_error, rms, atol=1e-12, rtol=0, equal_nan=False)
        fits.append(fit)
        np.testing.assert_array_equal(fit.surface.knots_u, example.KU)
        np.testing.assert_array_equal(fit.surface.knots_v, example.KV)
        expected_rows.append(
            f"{labels[index]}: converged={fit.converged}, steps={fit.iterations}, "
            f"training RMS={fit.rms_error:.3g}"
        )
        if index < 2:
            np.testing.assert_array_equal(fit.params_u, u)
            np.testing.assert_array_equal(fit.params_v, v)
            # Reproduce display rounding from the actual evaluator. Independent
            # geometry is checked above, including errors near roundoff.
            errors = np.linalg.norm(fit.surface.eval_batch(*held) - targets, axis=1)
            expected_rows.append(f"known-UV max={errors.max():.3g}")
        return fit

    def record_assess(surface, points, *, point_tol=None):
        fitted = fits[-1].surface
        np.testing.assert_array_equal(surface.ctrlpts, fitted.ctrlpts)
        np.testing.assert_array_equal(surface.weights, fitted.weights)
        np.testing.assert_array_equal(surface.knots_u, fitted.knots_u)
        np.testing.assert_array_equal(surface.knots_v, fitted.knots_v)
        np.testing.assert_array_equal(points, expected_targets)
        tolerances.append(point_tol)
        distances, flags = native_assess(surface, points, point_tol=point_tol)
        if len(fits) > 2:
            candidate = surface.project_points_batch(points, point_tol=point_tol)
            xyz = evaluate(surface, candidate.params_u, candidate.params_v)
            residuals = np.linalg.norm(xyz - expected_targets, axis=1)
            np.testing.assert_allclose(distances, residuals, atol=1e-12, rtol=0, equal_nan=False)
            # A sub-mm recovery target for this 120 x 80 mm fixture: ten times
            # the per-coordinate scan noise, at every sampled holdout point.
            assert residuals.max() < 0.20, f"held-out max: {residuals.max():.6g} mm"
        expected_rows.append(
            f"point_tol={point_tol}: median={np.median(distances):.3g}, max={distances.max():.3g}, "
            f"unconverged={len(flags) - flags.sum()}/{len(flags)}"
        )
        return distances, flags

    monkeypatch.setattr(example, "sample_patch", lambda: sample)
    monkeypatch.setattr(example.rt, "fit_rational_surface", record_fit)
    monkeypatch.setattr(example, "assess", record_assess)
    example.main()
    rows = capsys.readouterr().out.splitlines()
    assert rows[0] == f"{len(clean)} observations, {len(targets)} held out in the hole (mm)"
    assert rows[1] == "Noisy scans have 0.02 mm standard deviation per coordinate."
    assert len(fits) == len(labels)
    assert tolerances == [None, 1e-13] * len(labels)
    assert [
        row.strip() for row in rows
        if any(key in row for key in ("training RMS=", "known-UV max=", "point_tol="))
    ] == expected_rows
