"""Retry failed planar Bézier paths on CPU. Run with the Torch extra installed."""

from typing import NamedTuple

import numpy as np
import torch

from rtgeomdl.optim import ALMConfig, LBFGSConfig, solve_batched_alm
from rtgeomdl.torch import NurbsCurveLayer

# A point moves from (-1, 0) to (1, 0) around a disk centered at the origin.
RADIUS, SPEED, ACCEL = 0.30, 1.5, 1.0  # m, m/s, m/s²
CAUSES = ("collision", "speed", "acceleration")


class Result(NamedTuple):
    rows: torch.Tensor
    accepted: torch.Tensor
    row_steps: int


def physical_excess(rows):
    """Continuous maxima in physical units for this quadratic and positive duration."""
    h, duration = rows.unbind(-1)
    # x = 2u-1, y = h(1-x²). Minimize z + h²(1-z)² over z = x² in [0, 1].
    z = (1 - 0.5 / h.square().clamp_min(0.5)).clamp(0, 1)
    distance = (z + h.square() * (1 - z).square()).sqrt()
    # Speed peaks at the endpoints. Acceleration is constant.
    speed = (4 + 16 * h.square()).sqrt() / duration
    accel = 8 * h.abs() / duration.square()
    excess = torch.stack((RADIUS - distance, speed - SPEED, accel - ACCEL), -1)
    valid = rows.isfinite().all(-1) & (duration > 0)
    return torch.where(valid[:, None], excess.clamp_min(0), torch.inf)


def solve(rows, steps):
    layer = NurbsCurveLayer(
        [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        2,
        np.linspace(0, 1, 17),
        deriv_order=2,
        dtype=torch.float64,
    )

    def constraints(x):
        h, duration = x.unbind(-1)
        zero = torch.zeros_like(h)
        one = torch.ones_like(h)
        controls = torch.stack((-one, zero, zero, 2 * h, one, zero), -1).view(-1, 3, 2)
        pos, vel, acc = layer(controls).unbind(-2)
        t = duration[:, None]
        return torch.cat(
            (
                1 - pos.square().sum(-1) / RADIUS**2,
                vel.norm(dim=-1) / (t * SPEED) - 1,
                acc.norm(dim=-1) / (t.square() * ACCEL) - 1,
            ),
            -1,
        )

    # Either side of the disk is acceptable. The straight path is stationary by symmetry.
    result, info = solve_batched_alm(
        rows,
        lambda x: (x[:, 0].square() - 0.16).square() + (x[:, 1] - 2.2).square(),
        constraints,
        project_fn=lambda x: torch.stack((x[:, 0], x[:, 1].clamp_min(0.5)), -1),
        lbfgs_cfg=LBFGSConfig(max_step_inf=0.2),
        alm_cfg=ALMConfig(outer_iters=1, inner_iters=steps),
        feasibility_tol=0.0,
    )
    accepted = info["diagnostics"]["feasible"] & (physical_excess(result) == 0).all(-1)
    return Result(result, accepted, len(rows) * int(info["total_inner_steps"]))


def compare():
    starts = torch.tensor(
        [[0.4, 2.2], [-0.4, 2.2], [0.0, 2.2], [0.4, 1.0]], dtype=torch.float64
    )
    first = solve(starts, 1)
    # Both alternatives start fresh, with the same cap on row × inner steps.
    uniform = solve(first.rows, 2)
    retried = first.rows.clone()
    accepted = first.accepted.clone()
    failed = (~accepted).nonzero().flatten()
    spent = 0
    if failed.numel():
        seed = first.rows[failed].clone()
        excess = physical_excess(seed)
        # Break symmetry at a collision. Give dynamically infeasible paths more time.
        seed[excess[:, 0] > 0, 0] = 1.1 * RADIUS
        seed[excess[:, 1:].amax(-1) > 0, 1] *= 1.5
        candidate = solve(seed, uniform.row_steps // len(failed))
        recovered = failed[candidate.accepted]
        retried[recovered] = candidate.rows[candidate.accepted]
        accepted[recovered] = True
        spent = candidate.row_steps
    return first, uniform, Result(retried, accepted, spent)


if __name__ == "__main__":
    first, uniform, selective = compare()
    for i, errors in enumerate(physical_excess(first.rows)):
        if not first.accepted[i]:
            print(
                f"row {i}:", [name for name, error in zip(CAUSES, errors) if error > 0]
            )
    print(
        "Worst excess in m, m/s, m/s² respectively. Work excludes setup and diagnostics."
    )
    for label, result in (
        ("first", first),
        ("uniform", uniform),
        ("selective", selective),
    ):
        worst = physical_excess(result.rows).amax(0)
        total = result.row_steps + (0 if label == "first" else first.row_steps)
        print(
            f"{label}: {int(result.accepted.sum())}/{len(result.rows)} accepted, "
            f"{total} row-steps, worst {[round(v, 5) for v in worst.tolist()]}"
        )
