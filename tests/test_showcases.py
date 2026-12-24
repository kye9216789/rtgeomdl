from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_example(filename: str):
    path = REPO_ROOT / "examples" / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cnc_toolpath_feedrate_showcase():
    mod = _load_example("cnc_toolpath_feedrate.py")
    summary = mod.schedule_cnc_toolpath(num_samples=120, v_max=120.0, a_lat_max=2500.0)
    assert summary["fit_rms_error"] < 0.05
    assert summary["total_length"] > 100.0
    assert summary["max_lateral_accel"] <= 2500.0 + 1e-6
    assert summary["min_feedrate"] > 0.0
    assert summary["max_feedrate"] <= 120.0 + 1e-12
    assert 0 <= summary["max_step_deviation"] < 0.25
    assert summary["nominal_ds"] == pytest.approx(summary["total_length"] / 119, abs=1e-12, rel=0)
    assert summary["min_feedrate"] <= summary["max_feedrate"]
    assert summary["fit_rms_error"] >= 0
    assert summary["max_lateral_accel"] >= 0
    assert summary["gcode_line_count"] == 121


def test_robotics_1khz_projection_showcase(monkeypatch):
    mod = _load_example("robotics_1khz_projection.py")
    # Verify the timing calculation with a deterministic clock. Geometry
    # assertions below are independent of machine throughput.
    timestamps = iter([0., 0.001, 0.004])
    monkeypatch.setattr(mod, "time", SimpleNamespace(perf_counter=lambda: next(timestamps)))
    metrics = mod.run_robotics_1khz_demo(n_curve_queries=32, n_surf_queries=16)
    assert metrics["curve_converged_ratio"] == 1.0
    assert metrics["surface_converged_ratio"] == 1.0
    assert metrics["curve_proj_ms"] == pytest.approx(1., abs=1e-12, rel=0)
    assert metrics["surface_proj_ms"] == pytest.approx(3., abs=1e-12, rel=0)
    # The known UV is feasible, at a distance of sqrt(0.01**2 * 2 + 0.005**2).
    assert 0.0 < metrics["max_tracking_error"] <= 0.015 + 1e-12
    assert metrics["min_obstacle_clearance"] > 0.0
