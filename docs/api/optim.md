# Batched constrained optimization (`rtgeomdl.optim`)

This API was introduced in 0.4.0. The retry example requires the 0.4.1 checkout. From the repository
root, run `python -m pip install ".[torch]"`.

The solver runs batched L-BFGS
with an augmented Lagrangian for inequalities expressed as `g(x) <= 0`.
It takes an initial tensor of shape `(B, D)`. Write row-independent callbacks
that accept `(N, D)` and return objective values `(N,)` and constraints
`(N, C)`. Line search can evaluate several candidates per row at once.

## From spline controls to constraints

Use `hodograph_matrix(knots, degree, order)` to map polynomial controls
to derivative controls. For an affine traversal of a parameter interval
of length `param_span` in positive time `duration`, order `k` scales by
`(param_span / duration)**k`. Apply
`ConvexHullBounds.scale_derivatives(ders, duration, param_span=...)` to
sampled derivatives shaped `(..., N, K+1, D)`. Position is unchanged.
Avoid applying the factor twice.

Construct `ConvexHullBounds(knots, degree, q_lower, q_upper, v_max, a_max)`
with per-coordinate limits and optional `j_max`. Call
`violations(ctrlpts, duration, weights)` and concatenate its values along
the last axis for a solver callback. The keys are `pos`, `vel`, `acc`,
optional `jerk` and, with weights, `w_step` and `w_span`. Positive residuals
indicate failed bounds. Conservative bounds can reject a feasible trajectory.
For rational curves use positive weights, keep `rational_safety_margin=True`
and check both weight residuals even when using `bounded_weights(raw_u)`.
Polynomial derivative controls alone cannot bound a varying rational denominator.

`ALMConfig` and `LBFGSConfig` configure the outer and inner schedules.
For explicit state management, `AugmentedLagrangianState` maintains the
inequality penalties and multipliers, and `BatchedLBFGS.step_` performs
one update. Reset state before reusing it for an unrelated problem.

## Check the returned rows

The default iteration budget can leave a finite solution outside its limits.
For example, minimizing half the squared distance to 4 subject to `x <= 1`
has an exact solution of 1. Both starts below give 1.1875 with the default
settings on CPU in float64.

```python
import torch
from rtgeomdl.optim import solve_batched_alm

x, info = solve_batched_alm(
    torch.tensor([[0.0], [1.0]], dtype=torch.float64),
    lambda z: 0.5 * (z[:, 0] - 4.0).square(),
    lambda z: z - 1.0,
    feasibility_tol=1e-6,
)
d = info["diagnostics"]
# Keep a previously verified feasible point for each rejected row.
fallback = torch.zeros_like(x)
safe_x = torch.where(d["feasible"][:, None], x, fallback)
# Both rows fall back to zero because the violation is 0.1875.
```

Choose a finite, nonnegative absolute tolerance in the units of the supplied
residuals. For FP32 comparisons the solver rounds the tolerance down to
the nearest representable value so rounding cannot relax the limit.
Scale constraints with different units before combining them or
check each limit separately. Recheck physical limits after any downstream
transformation.

**MPS precision limit.** On Apple MPS, reductions and comparisons can treat
FP32 subnormals (nonzero magnitudes below `2**-126`, about `1.18e-38`) as
zero. This can affect both `max_violation` and `feasible`. For example,
a stored residual of `2**-149` can pass a zero tolerance. If the distinction
matters, rescale the constraints and tolerance into the normal range before
evaluation or recompute the final residuals on the CPU in float64 from the
returned coordinates. Moving the reduced maximum alone cannot recover a
residual lost during reduction.

## Return values

By default `feasibility_tol=None` returns `(x, info)` with only `capture_ms`,
`solve_ms` and `total_inner_steps` in `info`. Passing a tolerance adds
`info["diagnostics"]`. Each entry is a detached tensor of shape `(B,)` on
the input device.

| Field | Meaning |
| --- | --- |
| `finite` | All final coordinates, the objective and every constraint are finite. |
| `max_violation` | Largest positive raw constraint residual, before ALM normalization. Zero for satisfied or absent constraints, positive infinity for any nonfinite constraint. |
| `feasible` | The row is finite and its maximum violation is at most the tolerance. |
| `budget_exhausted` | Always true. The solver ran its fixed schedule, including a possible zero-step budget. |
| `convergence_known` | Always false. The solver does not test stationarity or convergence. |

Diagnostics evaluate the objective and any constraints once more under
`torch.no_grad()` after solving, outside CUDA graph capture and timing.
Use deterministic callbacks. Empty batches skip callbacks. These checks
cover the final point only. They cannot detect all intermediate failures or
certify optimality.

## Retry failed trajectories on CPU

With the Torch extra installed, run `python examples/trajectory_retry.py`
from the repository root. Each row specifies the midpoint height and travel
time of a quadratic Bézier path from (−1, 0) to (1, 0) metres. The point
must clear a disk of radius 0.30 m at the origin, stay below 1.5 m/s and
limit acceleration to 1 m/s². Equality is allowed.

The solver checks 17 samples. Before accepting a row, the example also
checks the entire path independently. With midpoint height `h`, the path
satisfies `y = h(1 - x²)`. Minimizing `z + h²(1 - z)²` for `z = x²` in
[0, 1] gives the squared distance to the origin. Speed peaks at the
endpoints and acceleration is constant. These formulas assume this path
family and uniform parameter speed. The example evaluates these analytic
formulas in FP64. Rounding can hide tiny violations at a limit, so passing
the checks does not certify safety.

After one step per row, row 2 crosses the disk and row 3 violates all
three limits. A straight path has zero lateral gradient by symmetry.
The selective retry sets the midpoint height of colliding paths to 0.33 m
and multiplies travel time by 1.5 for speed or acceleration failures.
It replaces a row only
when both solver diagnostics and the independent checks pass.

| Strategy | Accepted | Total row-steps | Worst penetration (m) | Worst speed excess (m/s) | Worst acceleration excess (m/s²) |
| --- | ---: | ---: | ---: | ---: | ---: |
| First solve | 2/4 | 4 | 0.30 | 0.34719 | 0.17659 |
| Restart all rows | 2/4 | 12 | 0.30 | 0.27934 | 0.01468 |
| Retry failed rows | 4/4 | 12 | 0 | 0 | 0 |

Both restarts use fresh solver state. The uniform restart gives four rows
two more inner steps each. The selective restart gives two rows four each.
This counts row-steps only. Setup, diagnostics and batching costs vary, so
equal row-step counts do not establish equal runtime.

For these two failed CPU rows, repairing the starting points alone was
enough. In a separate check, `solve(repaired, 0)` accepted both rows (2/2).
Giving each unmodified failed row four more steps with
`solve(first.rows[~first.accepted], 4)` recovered neither (0/2).
The example therefore gives no evidence that reallocating steps alone
improves feasibility.
