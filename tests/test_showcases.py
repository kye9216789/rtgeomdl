from __future__ import annotations

import importlib.util
from pathlib import Path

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
    assert summary["max_step_deviation"] < 0.25
    assert summary["gcode_line_count"] == 121


def test_robotics_1khz_projection_showcase():
    mod = _load_example("robotics_1khz_projection.py")
    metrics = mod.run_robotics_1khz_demo(n_curve_queries=32, n_surf_queries=16)
    assert metrics["curve_converged_ratio"] == 1.0
    assert metrics["surface_converged_ratio"] == 1.0
    assert metrics["max_tracking_error"] < 0.02
    assert metrics["min_obstacle_clearance"] > 0.0


def test_diff_trajectory_opt_numpy_showcase():
    mod = _load_example("diff_trajectory_opt_numpy.py")
    metrics = mod.optimize_obstacle_avoidance_trajectory()
    assert metrics["converged"] is True
    assert metrics["final_loss"] < 0.25 * metrics["initial_loss"]
    assert metrics["final_clearance"] > metrics["initial_clearance"] + 0.4
    assert metrics["final_clearance"] >= 0.70
    assert metrics["endpoint_error"] < 1e-12
    assert metrics["arc_length"] > 4.0


def test_diff_curve_fitting_torch_showcase():
    pytest.importorskip("torch")
    mod = _load_example("diff_curve_fitting_torch.py")
    metrics = mod.fit_rational_shape_torch(steps=100)
    assert metrics["finite_grads"] is True
    assert metrics["final_loss"] < 0.1 * metrics["initial_loss"]
    assert metrics["final_rms_proj_dist"] < 0.05
    assert metrics["min_weight"] > 0.1
