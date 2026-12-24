# Batched constrained optimization (`rtgeomdl.optim`)

This API is part of the unpublished 0.4.0 source tree. From the repository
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
