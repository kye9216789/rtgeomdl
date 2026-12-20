"""PyTorch hybrid Tier 1 + Tier 2 differentiable rational NURBS shape fitting showcase.

Combines three ``rtgeomdl.torch`` primitives in a single end-to-end autograd loop:

- ``fit_curve_lsq_with_plan`` (Tier 2 differentiable linear LSQ) to project noisy
  latent data points onto B-spline control points
- ``NurbsCurveLayer`` (Tier 1 GPU/MPS-native layer, ``deriv_order=2``) to evaluate
  the rational NURBS curve and its second-derivative fairness penalty
- ``project_curve_distance`` (Tier 2 Envelope-theorem projection) to minimize
  parameterization-free squared distance to the target point cloud

Weights are parameterized via ``F.softplus(raw_weights) + 0.1`` so they remain
strictly positive throughout optimization.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import rtgeomdl as rg
from rtgeomdl.torch import NurbsCurveLayer, fit_curve_lsq_with_plan, project_curve_distance


def fit_rational_shape_torch(
    *,
    num_ctrlpts: int = 6,
    num_targets: int = 40,
    steps: int = 120,
    lr: float = 5e-2,
) -> dict[str, float | bool]:
    """Fit a rational cubic NURBS curve to a quarter-ellipse cloud in PyTorch.

    Parameters
    ----------
    num_ctrlpts : int, default=6
        Number of NURBS control points.
    num_targets : int, default=40
        Number of target samples along the reference quarter-ellipse.
    steps : int, default=120
        Number of Adam optimization steps.
    lr : float, default=5e-2
        Adam learning rate.

    Returns
    -------
    dict[str, float | bool]
        Summary dictionary with ``initial_loss``, ``final_loss``,
        ``final_rms_proj_dist``, ``min_weight``, ``max_weight``, and ``finite_grads``.
    """
    torch.manual_seed(0)
    degree = 3

    theta = np.linspace(0.0, math.pi / 2.0, num_targets, dtype=np.float64)
    target_np = np.ascontiguousarray(
        np.column_stack([2.0 * np.cos(theta), np.sin(theta)]),
        dtype=np.float64,
    )
    targets = torch.tensor(target_np, dtype=torch.float64)

    init_samples = np.ascontiguousarray(
        np.column_stack(
            [
                np.linspace(2.0, 0.0, 16, dtype=np.float64),
                np.linspace(0.0, 1.0, 16, dtype=np.float64),
            ]
        ),
        dtype=np.float64,
    )
    lsq_plan, _ = rg.CurveLsqDiffPlan.from_points(
        init_samples,
        degree=degree,
        num_ctrlpts=num_ctrlpts,
        pin_endpoints=True,
        smoothing_lambda=1e-4,
    )
    knots = np.asarray(lsq_plan.knots, dtype=np.float64)
    u_grid = np.linspace(0.0, 1.0, num_targets, dtype=np.float64)
    curve_layer = NurbsCurveLayer(knots, degree, u_grid, deriv_order=2, dtype=torch.float64)

    latent_samples = nn.Parameter(torch.tensor(init_samples, dtype=torch.float64))
    raw_weights = nn.Parameter(torch.zeros(num_ctrlpts, dtype=torch.float64))
    optimizer = torch.optim.Adam([latent_samples, raw_weights], lr=lr)

    initial_loss = 0.0
    final_loss = 0.0
    finite_grads = True

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        ctrlpts = fit_curve_lsq_with_plan(latent_samples, lsq_plan)
        weights = F.softplus(raw_weights) + 0.1

        ders = curve_layer(ctrlpts, weights)
        pts = ders[:, 0, :]
        c2 = ders[:, 2, :]

        proj_d2 = project_curve_distance(
            targets, ctrlpts, knots, degree, weights=weights, squared=True
        ).mean()
        end_loss = (pts[0] - targets[0]).pow(2).sum() + (pts[-1] - targets[-1]).pow(2).sum()
        smooth_loss = 1e-4 * c2.pow(2).mean()
        loss = proj_d2 + 0.5 * end_loss + smooth_loss

        loss.backward()
        if latent_samples.grad is None or raw_weights.grad is None:
            finite_grads = False
        elif not (torch.isfinite(latent_samples.grad).all() and torch.isfinite(raw_weights.grad).all()):
            finite_grads = False

        loss_val = float(loss.detach())
        if step == 0:
            initial_loss = loss_val
        final_loss = loss_val
        optimizer.step()

    with torch.no_grad():
        final_cp = fit_curve_lsq_with_plan(latent_samples, lsq_plan)
        final_w = F.softplus(raw_weights) + 0.1
        final_rms = float(
            project_curve_distance(
                targets, final_cp, knots, degree, weights=final_w, squared=True
            )
            .mean()
            .sqrt()
        )

    return {
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "final_rms_proj_dist": final_rms,
        "min_weight": float(final_w.min()),
        "max_weight": float(final_w.max()),
        "finite_grads": finite_grads,
    }


def main() -> None:
    """Run the PyTorch differentiable rational curve fitting showcase."""
    metrics = fit_rational_shape_torch()
    for key, value in metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
