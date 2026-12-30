from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import math
from pathlib import Path
import pickle
import runpy
import subprocess
import sys
import threading

import numpy as np
import pytest

import rtgeomdl as rg

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_nonrational_curve() -> rg.NurbsCurve:
    cp = np.array(
        [[0.0, 0.0, 0.0], [1.0, 2.0, 0.5], [2.5, -1.0, 1.5], [4.0, 0.5, 2.0]],
        dtype=np.float64,
    )
    kv = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    return rg.NurbsCurve(3, cp, kv)


def _make_rational_curve() -> rg.NurbsCurve:
    cp = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    w = np.array([1.0, math.sqrt(2.0) / 2.0, 1.0], dtype=np.float64)
    kv = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    return rg.NurbsCurve(2, cp, kv, w)


def _make_nonrational_surface() -> rg.NurbsSurface:
    u = np.linspace(0.0, 3.0, 5, dtype=np.float64)
    v = np.linspace(0.0, 2.0, 4, dtype=np.float64)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    cp = np.ascontiguousarray(np.stack([uu, vv, np.sin(uu) * np.cos(vv)], axis=-1), dtype=np.float64)
    kvu = rg.generate_uniform_knots(3, 5)
    kvv = rg.generate_uniform_knots(2, 4)
    return rg.NurbsSurface(3, 2, cp, kvu, kvv)


def _make_rational_surface() -> rg.NurbsSurface:
    profile = _make_nonrational_curve()
    return rg.make_revolved_surface(
        profile,
        np.array([0.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
        math.pi,
    )


@pytest.mark.parametrize("bridge", ["jax", "torch"])
def test_bridge_preserves_transitive_import_error(bridge, monkeypatch):
    original_import = __import__
    missing = ModuleNotFoundError("No module named 'scipy'", name="scipy")

    def import_bridge(name, *args, **kwargs):
        if name == bridge:
            raise missing
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", import_bridge)
    with pytest.raises(ModuleNotFoundError) as error:
        runpy.run_path(str(Path(rg.__file__).parent / bridge / "__init__.py"))
    assert error.value is missing


def test_version_and_repr():
    assert rg.__version__ == "0.6.1"

    c_bs = _make_nonrational_curve()
    c_rat = _make_rational_curve()
    assert repr(c_bs) == "NurbsCurve(degree=3, dim=3, num_ctrlpts=4, rational=false, domain=(0, 1))"
    assert repr(c_rat) == "NurbsCurve(degree=2, dim=2, num_ctrlpts=3, rational=true, domain=(0, 1))"

    s_bs = _make_nonrational_surface()
    s_rat = _make_rational_surface()
    assert repr(s_bs) == (
        "NurbsSurface(degree_u=3, degree_v=2, dim=3, shape=(5, 4), rational=false, "
        "domain_u=(0, 1), domain_v=(0, 1))"
    )
    assert "NurbsSurface(" in repr(s_rat)
    assert "rational=true" in repr(s_rat)


def test_pickle_and_copy_roundtrip_curves():
    us = np.linspace(0.0, 1.0, 64, dtype=np.float64)
    for curve in (_make_nonrational_curve(), _make_rational_curve()):
        expected = curve.eval_batch(us)
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            restored = pickle.loads(pickle.dumps(curve, protocol=protocol))
            assert restored.degree == curve.degree
            assert restored.dim == curve.dim
            assert restored.is_rational == curve.is_rational
            np.testing.assert_array_equal(restored.ctrlpts, curve.ctrlpts)
            np.testing.assert_array_equal(restored.knots, curve.knots)
            if curve.weights is None:
                assert restored.weights is None
            else:
                assert restored.weights is not None
                np.testing.assert_array_equal(restored.weights, curve.weights)
            np.testing.assert_array_equal(restored.eval_batch(us), expected)

        for cloned in (copy.copy(curve), copy.deepcopy(curve)):
            assert cloned is not curve
            assert cloned.domain == curve.domain
            np.testing.assert_array_equal(cloned.eval_batch(us), expected)


def test_pickle_and_copy_roundtrip_surfaces():
    us = np.linspace(0.0, 1.0, 12, dtype=np.float64)
    vs = np.linspace(0.0, 1.0, 10, dtype=np.float64)
    for surface in (_make_nonrational_surface(), _make_rational_surface()):
        expected = surface.eval_grid(us, vs)
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            restored = pickle.loads(pickle.dumps(surface, protocol=protocol))
            assert restored.degree_u == surface.degree_u
            assert restored.degree_v == surface.degree_v
            assert restored.dim == surface.dim
            assert restored.is_rational == surface.is_rational
            np.testing.assert_array_equal(restored.ctrlpts, surface.ctrlpts)
            np.testing.assert_array_equal(restored.knots_u, surface.knots_u)
            np.testing.assert_array_equal(restored.knots_v, surface.knots_v)
            if surface.weights is None:
                assert restored.weights is None
            else:
                assert restored.weights is not None
                np.testing.assert_array_equal(restored.weights, surface.weights)
            np.testing.assert_array_equal(restored.eval_grid(us, vs), expected)

        for cloned in (copy.copy(surface), copy.deepcopy(surface)):
            assert cloned is not surface
            assert (cloned.domain_u, cloned.domain_v) == (surface.domain_u, surface.domain_v)
            np.testing.assert_array_equal(cloned.eval_grid(us, vs), expected)


def test_multithreaded_concurrent_eval_and_fit():
    # Bound executor shutdown even if a worker deadlocks in native code.
    subprocess.run(
        [
            sys.executable, "-c",
            "import runpy, sys; runpy.run_path(sys.argv[1])['_run_concurrent_eval_and_fit']()",
            __file__,
        ],
        check=True, timeout=60,
    )


def _run_concurrent_eval_and_fit():
    curve = _make_rational_curve()
    surface = _make_rational_surface()
    us_c = np.linspace(0.0, 1.0, 2048, dtype=np.float64)
    fit_queries = np.ascontiguousarray(us_c[::32])
    us_s = np.linspace(0.0, 1.0, 32, dtype=np.float64)
    vs_s = np.linspace(0.0, 1.0, 32, dtype=np.float64)
    theta = np.linspace(0.0, math.pi / 2.0, 64, dtype=np.float64)
    arc_samples = np.ascontiguousarray(np.column_stack([np.cos(theta), np.sin(theta)]), dtype=np.float64)

    ref_c = curve.eval_batch(us_c)
    ref_s = surface.eval_grid(us_s, vs_s)
    ref_fit = rg.fit_rational_curve(arc_samples, 2, 3)

    start = threading.Barrier(8)

    def worker() -> None:
        start.wait(timeout=15)
        out_c = curve.eval_batch(us_c)
        out_s = surface.eval_grid(us_s, vs_s)
        fit = rg.fit_rational_curve(arc_samples, 2, 3)
        np.testing.assert_array_equal(out_c, ref_c)
        np.testing.assert_array_equal(out_s, ref_s)
        assert abs(fit.max_error - ref_fit.max_error) <= 1e-12
        assert fit.converged == ref_fit.converged
        assert fit.iterations == ref_fit.iterations
        np.testing.assert_array_equal(fit.curve.knots, ref_fit.curve.knots)
        np.testing.assert_allclose(
            fit.curve.eval_batch(fit_queries), ref_fit.curve.eval_batch(fit_queries),
            atol=1e-12, rtol=0, equal_nan=False,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(worker) for _ in range(16)]
        for future in futures:
            future.result(timeout=30)


def test_scope_and_citation_files_exist():
    scope_text = (REPO_ROOT / "SCOPE.md").read_text(encoding="utf-8")
    assert "Explicit Non-Goals" in scope_text
    assert "Oracle-First" in scope_text

    citation_text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    for required_key in ("cff-version: 1.2.0", "title:", "version: \"0.6.1\"", "license: MIT", "repository-code:"):
        assert required_key in citation_text
