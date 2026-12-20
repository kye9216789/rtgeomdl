"""Framework-free differentiable obstacle-avoidance trajectory optimization showcase.

Optimizes interior control points of a 2D cubic B-spline trajectory between pinned
start and goal endpoints using SciPy's ``L-BFGS-B`` driven exclusively by
``rtgeomdl``'s pure-Rust analytic VJP kernels:

- ``project_curve_distance_vjp`` (Envelope theorem) for continuous obstacle clearance
- ``curve_eval_ders_vjp`` for velocity and acceleration/bending-energy regularization

Requires only ``rtgeomdl``, ``numpy``, and ``scipy`` (no PyTorch or JAX).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

import rtgeomdl as rg


def optimize_obstacle_avoidance_trajectory(
    *,
    num_ctrlpts: int = 8,
    num_eval_samples: int = 64,
    safe_radius: float = 0.75,
    obstacle_weight: float = 40.0,
    velocity_weight: float = 1e-2,
    accel_weight: float = 5e-3,
) -> dict[str, float | bool | int]:
    """Optimize a smooth obstacle-avoiding cubic B-spline trajectory with analytic VJPs.

    Parameters
    ----------
    num_ctrlpts : int, default=8
        Total number of cubic B-spline control points (endpoints remain pinned).
    num_eval_samples : int, default=64
        Number of parameter samples used to integrate velocity and acceleration penalties.
    safe_radius : float, default=0.75
        Minimum required Euclidean clearance from each circular obstacle center.
    obstacle_weight : float, default=40.0
        Quadratic penalty coefficient on obstacle margin violation.
    velocity_weight : float, default=1e-2
        Weight on mean squared first derivative ``||C'(u)||^2``.
    accel_weight : float, default=5e-3
        Weight on mean squared second derivative ``||C''(u)||^2``.

    Returns
    -------
    dict[str, float | bool | int]
        Optimization summary including ``converged``, ``iterations``,
        ``initial_loss``, ``final_loss``, ``initial_clearance``,
        ``final_clearance``, ``endpoint_error``, and ``arc_length``.
    """
    degree = 3
    knots = rg.generate_uniform_knots(degree, num_ctrlpts)
    u_eval = np.linspace(0.0, 1.0, num_eval_samples, dtype=np.float64)

    start = np.array([0.0, 0.0], dtype=np.float64)
    goal = np.array([4.0, 0.0], dtype=np.float64)
    obstacles = np.ascontiguousarray(
        np.array([[1.5, 0.08], [2.6, -0.06]], dtype=np.float64),
        dtype=np.float64,
    )

    n_interior = num_ctrlpts - 2
    x0 = np.column_stack(
        [
            np.linspace(0.5, 3.5, n_interior, dtype=np.float64),
            np.full(n_interior, 0.12, dtype=np.float64),
        ]
    ).ravel()

    def assemble_ctrlpts(x_flat: np.ndarray) -> np.ndarray:
        interior = x_flat.reshape(n_interior, 2)
        return np.ascontiguousarray(np.vstack([start, interior, goal]), dtype=np.float64)

    def objective_and_grad(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        ctrlpts = assemble_ctrlpts(x_flat)
        curve = rg.NurbsCurve(degree, ctrlpts, knots)

        proj = curve.project_points_batch(obstacles)
        violation = np.maximum(0.0, safe_radius - proj.distances)
        loss_obs = float(obstacle_weight * np.sum(violation**2))
        grad_dist = np.ascontiguousarray(-2.0 * obstacle_weight * violation, dtype=np.float64)
        vjp_obs = rg.project_curve_distance_vjp(
            curve, obstacles, proj.params, grad_dist, squared=False
        )

        ders = curve.eval_ders_batch(u_eval, order=2)
        denom = float(num_eval_samples * 2)
        loss_vel = float(velocity_weight * np.mean(ders[:, 1, :] ** 2))
        loss_acc = float(accel_weight * np.mean(ders[:, 2, :] ** 2))

        grad_ders = np.zeros_like(ders)
        grad_ders[:, 1, :] = (2.0 * velocity_weight / denom) * ders[:, 1, :]
        grad_ders[:, 2, :] = (2.0 * accel_weight / denom) * ders[:, 2, :]
        vjp_reg = rg.curve_eval_ders_vjp(curve, u_eval, order=2, grad_out=grad_ders)

        total_grad_cp = vjp_obs.grad_ctrlpts + vjp_reg.grad_ctrlpts
        return loss_obs + loss_vel + loss_acc, total_grad_cp[1:-1].ravel().copy()

    init_curve = rg.NurbsCurve(degree, assemble_ctrlpts(x0), knots)
    init_clearance = float(np.min(init_curve.project_points_batch(obstacles).distances))
    init_loss, _ = objective_and_grad(x0)

    res = minimize(
        objective_and_grad,
        x0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 120, "ftol": 1e-12},
    )

    opt_ctrlpts = assemble_ctrlpts(res.x)
    opt_curve = rg.NurbsCurve(degree, opt_ctrlpts, knots)
    final_clearance = float(np.min(opt_curve.project_points_batch(obstacles).distances))
    endpoint_err = float(
        max(
            np.linalg.norm(opt_curve.eval(0.0) - start),
            np.linalg.norm(opt_curve.eval(1.0) - goal),
        )
    )

    return {
        "converged": bool(res.success),
        "iterations": int(res.nit),
        "initial_loss": float(init_loss),
        "final_loss": float(res.fun),
        "initial_clearance": init_clearance,
        "final_clearance": final_clearance,
        "endpoint_error": endpoint_err,
        "arc_length": float(opt_curve.arc_length()),
    }


def main() -> None:
    """Run the framework-free differentiable trajectory showcase and print metrics."""
    metrics = optimize_obstacle_avoidance_trajectory()
    for key, value in metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
