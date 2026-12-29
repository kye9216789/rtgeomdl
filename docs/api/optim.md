# Batched constrained optimization (`rtgeomdl.optim`)

This API was introduced in 0.4.0 and extended in `0.5.0` with `BatchedALMSession`, `ConvexHullBounds.warm_buffers`, `ConvexHullBounds.violations_and_energy`, and `torch.compile(fullgraph=True)` support. From the repository
root, run `python -m pip install ".[torch]"` (`torch >= 2.4`).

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
Avoid applying the factor twice. For `torch.compile(fullgraph=True)` with
changing durations, pass a **finite positive device `Tensor`** duration;
changing Python `float` durations specialize and fail `fullgraph=True` on
the `math.isfinite` guard in `python/rtgeomdl/optim/bounds.py:673`.

Call `bounds.warm_buffers(device, dtype)` once after moving the module to
prime polynomial and rational buffers before CUDA Graph capture.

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

## API reference

### Solver and trajectory signatures

::: rtgeomdl.optim.hodograph_matrix
::: rtgeomdl.optim.ConvexHullBounds
::: rtgeomdl.optim.AugmentedLagrangianState
::: rtgeomdl.optim.BatchedLBFGS
::: rtgeomdl.optim.solve_batched_alm
::: rtgeomdl.optim.BatchedALMSession

### `ALMConfig`

::: rtgeomdl.optim.ALMConfig

Frozen dataclass controlling the outer augmented Lagrangian schedule:

| Field | Type | Default | Constraint |
| --- | --- | --- | --- |
| `outer_iters` | `int` | `4` | `>= 1` |
| `inner_iters` | `int` | `25` | `>= 0` |
| `rho_init` | `float` | `1.0` | finite, `> 0` |
| `rho_growth` | `float` | `4.0` | finite, `>= 1.0` |
| `rho_max` | `float` | `256.0` | finite, `>= rho_init` |
| `mu_max` | `float` | `1e4` | finite, `>= 0` |
| `viol_decrease_ratio` | `float` | `0.5` | `[0.0, 1.0]` |
| `reset_lbfgs_on_outer` | `bool` | `True` | — |
| `normalize_residuals` | `bool` | `False` | — |

### `LBFGSConfig`

::: rtgeomdl.optim.LBFGSConfig

Frozen dataclass controlling the inner batched L-BFGS solver:

| Field | Type | Default | Constraint |
| --- | --- | --- | --- |
| `history_size` | `int` | `6` | `>= 1` |
| `alphas` | `tuple[float, ...]` | `(0.04, 0.12, 0.30, 0.60, 1.0)` | non-empty sequence of positive finite floats |
| `c1_armijo` | `float` | `1e-4` | `[0.0, 1.0)` |
| `max_step_inf` | `float` | `0.35` | `> 0` or `+inf` |
| `sy_eps` | `float` | `1e-10` | finite, `> 0` |
| `yy_eps` | `float` | `1e-12` | finite, `> 0` |
| `gamma_min` | `float` | `1e-4` | finite, `> 0`, `<= gamma_max` |
| `gamma_max` | `float` | `50.0` | finite, `> 0`, `>= gamma_min` |

### `ConvexHullBounds.violations_and_energy`

```python
bounds.violations_and_energy(
    ctrlpts: Tensor,
    duration: float | Tensor = 1.0,
    weights: Tensor | None = None,
    *,
    rational_safety_margin: bool = True,
    max_log_weight_step: float = 0.08,
    max_log_weight_span: float = 0.25,
) -> tuple[dict[str, Tensor], tuple[Tensor, Tensor]]
```

Returns `(violations_dict, (vel_energy, acc_energy))` in one pass, avoiding duplicate derivative-control matrix multiplies. `vel_energy` and `acc_energy` match the batch shape and dtype of `smoothness_energy(ctrlpts, duration)` even when `weights` introduces extra batch axes or higher precision.

### `solve_batched_alm`

```python
solve_batched_alm(
    x_init: Tensor,
    objective_fn: Callable[[Tensor], Tensor],
    constraints_fn: Callable[[Tensor], Tensor] | None = None,
    *,
    project_fn: Callable[[Tensor], Tensor] | None = None,
    trial_eval_fn: Callable[[Tensor], tuple[Tensor, Tensor]] | None = None,
    lbfgs_cfg: LBFGSConfig | None = None,
    alm_cfg: ALMConfig | None = None,
    use_cuda_graph: bool = False,
    warmup_iters: int = 2,
    feasibility_tol: float | None = None,
) -> tuple[Tensor, dict[str, Any]]
```

Creates a `BatchedALMSession`, warms and captures when `use_cuda_graph=True` on CUDA, executes the fixed schedule, and returns `(x, info)`. `warmup_iters` (`>= 0`) controls the number of side-stream warmup iterations executed before CUDA Graph capture.

### `BatchedALMSession`

```python
BatchedALMSession(
    x_init: Tensor,
    objective_fn: Callable[[Tensor], Tensor],
    constraints_fn: Callable[[Tensor], Tensor] | None = None,
    *,
    project_fn: Callable[[Tensor], Tensor] | None = None,
    trial_eval_fn: Callable[[Tensor], tuple[Tensor, Tensor]] | None = None,
    lbfgs_cfg: LBFGSConfig | None = None,
    alm_cfg: ALMConfig | None = None,
    use_cuda_graph: bool = False,
    warmup_iters: int = 2,
    feasibility_tol: float | None = None,
)
```

Fixed-shape, single-stream reusable session for repeated independent problems on the same CUDA stream (or eager CPU/MPS). Call `warmup()`, `capture()`, and then `replay(x_init, *, compute_diagnostics=False, timing_events=None)`. Keep captured callback tensors alive and update problem data in place on the binding stream before `replay()`.

On RTX 4090 CUDA (`RTGEOMDL-230`), `BatchedALMSession(use_cuda_graph=True)` delivered **`8.34×–12.41×`** speedup over eager replay (`B=16/32`, `outer=4/8`, `inner=15/25`) with exact `0.00e+00` diff, break-even **`< 1` replay** (`0.02–0.07`), and calibrated CUPTI **`HtoD=0 / DtoH=0 / sync=0`** during replay.

- `warmup() -> None` — Runs `warmup_iters` iterations on a side stream once when CUDA Graph capture is enabled; no-op in eager mode.
- `capture() -> None` — Calls `warmup()` if needed and captures reusable inner and outer `torch.cuda.CUDAGraph` instances.
- `replay(x_init, *, compute_diagnostics=False, timing_events=None) -> tuple[Tensor, dict[str, Any]]` — Copies `x_init` into internal `x_buf`, resets state, executes the schedule (optionally recording caller-owned CUDA timing events around the iterations only), and returns a cloned solution and optional `{"diagnostics": ...}`.
- `diagnostics() -> dict[str, Tensor]` — Evaluates final per-row diagnostics on the last solved `x_buf` before modifying callback inputs.

## Share line-search work

In 0.5.3, both `solve_batched_alm` and `BatchedALMSession` accept the optional
keyword `trial_eval_fn` when `constraints_fn` is supplied. The default
(`None`) keeps the separate calls. The solver calls `trial_eval_fn(x)` only
for no-grad line-search candidates, even with a single alpha. Setup,
gradient evaluation, multiplier updates and final diagnostics continue to
use the original callbacks. Empty batches skip all callbacks.

The input contains the candidates **after** any projection, with shape
`(N, D)` where `N = B * K`. Return a tuple of two real floating-point tensors
`(objective, raw_constraints)` of shapes `(N,)` and `(N, C)` on the input
device and in the input dtype. The solver applies normalization and the
augmented Lagrangian penalty. Keep rows in batch order with the K alphas
of each row contiguous in configured order. Preserve residual column order.

The caller must ensure deterministic agreement with both separate callbacks,
including rounding under mixed precision and behavior on invalid inputs,
NaNs and infinities. If the separate outputs use a different dtype from
the candidates, keep the separate path. The solver checks metadata only.
Keep the callback graph-safe with fixed shapes and control flow, no host
synchronization and no Python branching on tensor values.

For polynomial controls flattened into `x_init`, the following shares the
derivative products of a `ConvexHullBounds` instance named `bounds` without
changing the backward pass. Here `bounds` has no jerk limit.

```python
def residuals(v):
    return torch.cat((v["pos"], v["vel"], v["acc"]), dim=-1)

def objective(x):
    return bounds.smoothness_energy(x.reshape(-1, n_ctrl, dof), duration)[1]

def constraints(x):
    return residuals(bounds.violations(x.reshape(-1, n_ctrl, dof), duration))

def trial(x):
    v, (_, acc) = bounds.violations_and_energy(x.reshape(-1, n_ctrl, dof), duration)
    return acc, residuals(v)

session = BatchedALMSession(x_init, objective, constraints, trial_eval_fn=trial)
```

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
