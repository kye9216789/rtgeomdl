"""Real-time 1 kHz robotics trajectory tracking and obstacle clearance showcase.

Interpolates a 3D cubic B-spline end-effector trajectory, constructs a revolved
rational NURBS obstacle surface, and benchmarks parallel batch closest-point
projection onto both geometries within a 1 ms control loop budget.
"""

from __future__ import annotations

import math
import time

import numpy as np

import rtgeomdl as rg


def run_robotics_1khz_demo(*, n_curve_queries: int = 64, n_surf_queries: int = 32) -> dict[str, float]:
    """Run batch curve-tracking and surface-obstacle projection queries.

    Parameters
    ----------
    n_curve_queries : int, default=64
        Number of 3D end-effector query positions projected onto the trajectory curve.
    n_surf_queries : int, default=32
        Number of trajectory sample positions projected onto the revolved obstacle surface.

    Returns
    -------
    dict[str, float]
        Latency and accuracy metrics: ``curve_proj_ms``, ``surface_proj_ms``,
        ``curve_converged_ratio``, ``surface_converged_ratio``,
        ``min_obstacle_clearance``, and ``max_tracking_error``.
    """
    t_ctrl = np.linspace(0.0, 1.0, 14, dtype=np.float64)
    traj_pts = np.ascontiguousarray(
        np.column_stack(
            [
                0.8 * t_ctrl,
                0.35 * np.sin(2.0 * math.pi * t_ctrl),
                0.45 + 0.18 * np.cos(math.pi * t_ctrl),
            ]
        ),
        dtype=np.float64,
    )
    trajectory = rg.interpolate_curve(traj_pts, 3)

    profile = rg.make_nurbs_circle(
        np.array([0.4, 0.0, 0.2], dtype=np.float64),
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
        0.15,
        0.0,
        math.pi,
    )
    obstacle = rg.make_revolved_surface(
        profile,
        np.array([0.4, 0.0, 0.2], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
        2.0 * math.pi,
    )

    u_true = np.linspace(0.05, 0.95, n_curve_queries, dtype=np.float64)
    ee_queries = np.ascontiguousarray(
        trajectory.eval_batch(u_true) + np.array([0.01, -0.01, 0.005], dtype=np.float64),
        dtype=np.float64,
    )
    surf_queries = np.ascontiguousarray(
        trajectory.eval_batch(np.linspace(0.1, 0.9, n_surf_queries, dtype=np.float64)),
        dtype=np.float64,
    )

    trajectory.project_points_batch(ee_queries)
    obstacle.project_points_batch(surf_queries)

    t0 = time.perf_counter()
    c_proj = trajectory.project_points_batch(ee_queries)
    t1 = time.perf_counter()
    s_proj = obstacle.project_points_batch(surf_queries)
    t2 = time.perf_counter()

    return {
        "curve_proj_ms": (t1 - t0) * 1e3,
        "surface_proj_ms": (t2 - t1) * 1e3,
        "curve_converged_ratio": float(np.mean(c_proj.converged)),
        "surface_converged_ratio": float(np.mean(s_proj.converged)),
        "min_obstacle_clearance": float(np.min(s_proj.distances)),
        "max_tracking_error": float(np.max(c_proj.distances)),
    }


def main() -> None:
    """Run the 1 kHz robotics projection showcase and print timing metrics."""
    metrics = run_robotics_1khz_demo()
    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()
