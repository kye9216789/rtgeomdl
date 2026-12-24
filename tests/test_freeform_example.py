"""Check the example's held-out geometry independently of native projection."""

import numpy as np
from scipy.interpolate import BSpline

from test_showcases import _load_example

example = _load_example("freeform_recovery.py")


def evaluate(surface, u, v):
    bu = BSpline(example.KU, np.eye(6), 3)(u)
    bv = BSpline(example.KV, np.eye(5), 2)(v)
    basis = bu[:, :, None] * bv[:, None, :] * surface.weights
    return np.einsum("nij,ijd->nd", basis, surface.ctrlpts) / basis.sum((1, 2))[:, None]


def test_missing_disk_recovery():
    uv, clean, noisy, held, targets = example.sample_patch()
    assert np.all(np.hypot(uv[0] - 0.5, uv[1] - 0.5) >= 0.16)
    assert len(targets) > 0 and np.all(np.hypot(held[0] - 0.5, held[1] - 0.5) < 0.16)
    assert 0.015 < np.std(noisy - clean) < 0.025
    fit = example.recover(clean, uv)
    assert fit.converged
    np.testing.assert_array_equal(fit.params_u, uv[0])
    np.testing.assert_array_equal(fit.params_v, uv[1])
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
            distances, np.linalg.norm(xyz - targets, axis=1), atol=1e-12, rtol=0
        )
        np.testing.assert_array_equal(flags, result.converged)


def test_example_reports_both_initializations_and_tolerances(capsys):
    example.main()
    text = capsys.readouterr().out
    assert text.count("known-UV max=") == 2
    assert "noisy, inferred UV + flat seed" in text
    assert text.count("point_tol=None") == text.count("point_tol=1e-13") == 4
    assert text.count("unconverged=") == 8
