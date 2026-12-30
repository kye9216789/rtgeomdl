# JAX Bridge (`rtgeomdl.jax`)

Install with `pip install "rtgeomdl[jax]"` (CPU, `jax >= 0.4.38`), or `pip install "rtgeomdl[jax-cuda12]"` (`jax[cuda12] >= 0.4.38`) / `"rtgeomdl[jax-cuda13]"` (`jax[cuda13] >= 0.8.0`) for Linux NVIDIA GPUs.

The `[jax]` extra requires `scipy>=1.13`. Core and `[torch]` do not require SciPy. On Linux, `[jax-cuda12]` supports Python 3.10+ and `[jax-cuda13]` requires Python 3.11+. Selecting `[jax-cuda13]` on Python 3.10 installs no extra dependencies.

See [Differentiable NURBS](../differentiable.md) for `x32`/`x64` notes, break-even tables, and tutorials.

All three JAX extras install SciPy on their supported platforms for JAX sparse BCOO operators.

---

## JAX Mode & Transform Semantics (`v0.5.0`)

Execution, AD order, invalid-target handling, and callback behavior depend on whether a local CPU backend is visible (`JAX_PLATFORMS=cuda` vs `cuda,cpu` / `cpu`):

| Aspect | `JAX_PLATFORMS=cuda` (CPU-free) | `cuda,cpu` / `cpu` (CPU-enabled) |
| :--- | :--- | :--- |
| **Tier 1 fixed layers** (`make_*_eval_fn`) | Pure JAX; **JVP + VJP** (higher-order AD); `0` callbacks | Pure JAX; **JVP + VJP** (higher-order AD); `0` callbacks |
| **Resident curves, bank and basis** | Pure JAX with JVP, VJP and higher-order AD, zero callbacks | Same |
| **Shared raw knots with 1D curve queries and surface eval** | Supported CPU-free paths: `custom_jvp` + transpose (**JVP + VJP**), invalid outputs masked to `NaN`; `0` callbacks | Checked `custom_vjp` (**reverse-only**; host dynamic evaluation rejects forward AD) with `lax.cond` host fallback (`pure_callback`) |
| **Tier 2 projection** (`project_*`) | Eligible nonempty batches use callback-free, reverse-only `custom_vjp`. Ineligible geometry is rejected. | Same device path for eligible nonempty batches. Ineligible geometry (e.g. degree 9) uses host `pure_callback`. |
| **Nonfinite projection targets** | Concrete eager calls raise `NurbsError`. Traced targets on the eligible nonempty device path use the mask described below. | Same eager checks and device mask. Host projection rejects nonfinite targets, even under `jit`. |
| **Tier 2 fixed-plan LSQ** (`fit_*_lsq_with_plan`) | Pure JAX within `64 MiB` per-axis operator cache (`jax.lax.Precision.HIGHEST`, **`custom_jvp`**, JVP + VJP); `0` callbacks; oversized plans require CPU and raise | Pure JAX within `64 MiB` per-axis cache (**`custom_jvp`**, JVP + VJP); oversized `> 64 MiB` plans fall back to host `pure_callback` (`custom_vjp`, reverse-only) |
| **LSQ with inferred parameters or knots** (`fit_*_lsq`) | Raises without a local CPU | Host `pure_callback`, unbatched, reverse-only `custom_vjp` |
| **Empty checked evaluation or projection** (`B=0` / `N=0`) | Valid concrete inputs return empty results. Dynamic validation requiring a CPU callback raises. | Valid inputs return empty results. Traced checks on remaining inputs use `jax.debug.callback`. |

For eligible nonempty device projection only, traced nonfinite targets are
replaced by a detached first control point before solving. The device path
masks those rows to `NaN` without callbacks and isolates shared control and
weight gradients from invalid rows. Host projection can surface `NurbsError`
inside a runtime error at synchronization. The wrapper depends on the transform.

With explicit parameters and knots on every axis, `fit_*_lsq` follows the
fixed-plan row. Cached LSQ accepts `B=0` without validation callbacks.

### Reproducible GPU Verification Commands

On Linux with CUDA Torch, Triton, and `jax-cuda12`/`jax-cuda13` installed on a clean checkout:

```bash
uv run --no-sync python scripts/require_tests.py cuda
uv run --no-sync python scripts/require_jax_cuda_tests.py
```

`require_tests.py cuda` forces CPU for JAX fallback tests; the companion `require_jax_cuda_tests.py` runs `tests/test_jax_cuda_only_tier2.py` in fresh processes with `JAX_PLATFORMS=cuda` and `JAX_ENABLE_X64=0` then `1`, rejecting any local CPU device and any skip. Both archive revisioned JSON reports under `target/required-archive/`.

---

## Summary

### Tier 1 — Pure-JAX Fixed-Parameter Evaluators (`jit` / `vmap` / 2nd-Order AD)

| Symbol | Description |
| :--- | :--- |
| `make_curve_eval_fn` | Build a pure-JAX callable evaluating batched curves and derivatives `0..deriv_order` at fixed `params`. |
| `make_surface_eval_fn` | Build a pure-JAX callable evaluating batched grid (`grid=True`) or scattered (`grid=False`) tensor-product surfaces. |
| `basis_matrix_jax_bcoo` | Sparse `jax.experimental.sparse.BCOO` B-spline basis matrix `(len(params), M)`. |

### Tier 2 — Dynamic Operators (Device-Resident Paths + Host Fallbacks)

| Symbol | Description |
| :--- | :--- |
| `eval_curve`, `eval_curve_ders` | Differentiable curve evaluation and derivatives w.r.t. `(u, ctrlpts, weights)` with arbitrary leading batch dims and `B=0`. Resident curves also support higher-order AD. |
| `eval_surface`, `eval_surface_grid` | Differentiable scattered and grid surface evaluation w.r.t. `(u, v, ctrlpts, weights)` with arbitrary leading batch dims and `B=0` (1st-order AD). |
| `project_curve_distance`, `project_surface_distance` | Pure-JAX device-resident envelope-theorem point-to-NURBS distance (zero callbacks on eligible non-empty batches) with host fallback only when a local CPU is available (1st-order AD). |
| `project_curve`, `project_surface` | Pure-JAX device-resident 4-state KKT-IFT foot-point projection (zero callbacks on eligible non-empty batches) returning `(params, points, distances)` or `(params_u, params_v, points, distances)` (1st-order AD). |
| `fit_curve_lsq`, `fit_surface_lsq` | Explicit parameters and knots on all axes select fixed-plan LSQ. Inferring either requires a local CPU for the reverse-only implicit VJP. |
| `fit_curve_lsq_with_plan`, `fit_surface_lsq_with_plan` | Pure-JAX device-resident linear B-spline LSQ (`custom_jvp`, zero callbacks within `64 MiB` per-axis operator cache) supporting arbitrary leading batch dims including `B=0`. |

---

## Tier 1: Pure-JAX Fixed-Parameter Evaluators

### `make_curve_eval_fn`

::: rtgeomdl.jax.make_curve_eval_fn

Build a pure-JAX curve evaluation function `eval_fn(ctrlpts, weights=None)` compatible with `jax.jit`, `jax.vmap`, `jax.grad`, and `jax.hessian`.

**Parameters**

- `knots : array_like of float64, shape (M + degree + 1,)` — Non-decreasing knot vector.
- `degree : int` — Curve degree $p \ge 1$.
- `params : array_like of float64, shape (N,)` — Fixed evaluation parameters inside the active domain.
- `deriv_order : int, default 0` — Highest derivative order $K \ge 0$ to compute.
- `out_dtype : dtype_like, optional` — Cast forward output to this real floating-point dtype (e.g., `jnp.float32`).

**Returns**

- `eval_fn : Callable[[jax.Array, jax.Array | None], jax.Array]` — Accepts `ctrlpts` `(..., M, D)` and optional broadcastable `weights` `(..., M)`, returning `(..., N, D)` when `deriv_order == 0` or `(..., N, deriv_order + 1, D)` when `deriv_order > 0`.

**Raises**

- `TypeError` — If `out_dtype` is not a real floating-point dtype.
- `ValueError` — If `ctrlpts.shape[-2] != M` or `weights.shape[-1] != M`.

**Notes**

- Uses dense `jnp.matmul` when `M <= 128` and `N * (K + 1) * M <= 262_144`; otherwise uses banded gather + `jnp.einsum`.
- Call `jax.config.update("jax_enable_x64", True)` before constructing arrays for `float64` precision and `jax.test_util.check_grads`.

**Examples**

```python
>>> import jax, jax.numpy as jnp, numpy as np
>>> from rtgeomdl import jax as rtj
>>> knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
>>> eval_fn = jax.jit(rtj.make_curve_eval_fn(knots, degree=2, params=np.linspace(0.0, 1.0, 16)))
>>> ctrl = jnp.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
>>> eval_fn(ctrl).shape
(16, 2)

```

### `make_surface_eval_fn`

::: rtgeomdl.jax.make_surface_eval_fn

Build a pure-JAX surface evaluation function `eval_fn(ctrlpts, weights=None)` for Cartesian grids (`grid=True`) or scattered pairs (`grid=False`).

**Returns**

- `eval_fn` — Accepts `ctrlpts` `(..., Nu, Nv, D)` and optional `weights` `(..., Nu, Nv)`, returning `(..., len(us), len(vs), D)` if `grid=True`, else `(..., len(us), D)`.

### `basis_matrix_jax_bcoo`

::: rtgeomdl.jax.basis_matrix_jax_bcoo

Return a sparse `jax.experimental.sparse.BCOO` B-spline basis matrix of shape `(len(params), M)`.

### Derivative control matrices

::: rtgeomdl.jax.hodograph_matrix
::: rtgeomdl.jax.hodograph_matrix_jax_bcoo

---

## Tier 2: Dynamic Operators (Device-Resident Paths + Host Fallbacks)

### Dynamic Evaluation

::: rtgeomdl.jax.eval_curve
::: rtgeomdl.jax.eval_curve_ders
::: rtgeomdl.jax.eval_surface
::: rtgeomdl.jax.eval_surface_grid

### Resident curves and banks

See the [CPU, PyTorch and JAX comparison](index.md#migrating-curve-code-between-cpu-pytorch-and-jax)
and [JAX fit example](index.md#jax-fit-and-evaluation). Unpack the three JAX
arrays and prepare the returned knots before tracing. Use `make_curve_eval_fn`
for fixed queries, `eval_curve` with 2D `u` for per-curve grids, or
`make_curve_bank_fn` for one changing query per curve. The bank callable
keeps controls and optional rational weights as inputs.

`eval_curve` and `eval_curve_ders` use pure JAX when the query or knot
array has rank two or higher, or when you pass a prepared plan. This also
works with a local CPU backend. For a one-dimensional query and shared raw
knots, the checked path described below still applies.

For controls `A + (N, D)`, optional weights `C + (N,)`, knots
`H + (N + degree + 1,)` and queries `U + (Q,)`, the prefixes A, C, H and U
broadcast from the right to R. Values have shape `R + (Q, D)`. Derivatives
through order k have shape `R + (Q, k+1, D)`, including the order axis for
k = 0. Empty batches and queries have zero pullbacks.

```python
import jax
import jax.numpy as jnp
import rtgeomdl.jax as rtj

p = jnp.array([[[0.], [1.], [2.]], [[1.], [0.], [1.]]])
plan = rtj.prepare_curve_knots([0, 0, 0, 1, 1, 1], 2, dtype=p.dtype)
u = jnp.array([[0.1, 0.4], [0.6, 0.8]])
trajectories = rtj.eval_curve_ders(u, p, plan, 2, order=1)
bank = jax.jit(rtj.make_curve_bank_fn(plan, 2, input_map="sigmoid"))
values = bank(u, p)
assert trajectories.shape == (2, 2, 2, 1)
assert values.shape == (2, 2, 1)
```

`eval_curve_bank(u, ctrlpts, knots, degree, weights=None, *, order=None,
input_map="none")` takes one query per curve. Controls end in `(M, N, D)`,
queries in `(M,)` or `(1,)`, and weights in `(M, N)` or `(1, N)`, or use
shared `(N,)` weights. Knots are shared or shaped `(M, L)`. Example prefixes
broadcast, so both shared and per-example controls work when batch size
equals M. The result ends in `(M, D)` or `(M, k+1, D)`.
`make_curve_bank_fn(knots, degree, *, order=None, input_map="none")`
binds knots before tracing and takes `(u, ctrlpts, weights=None)` on each call.
For host sequences the builder uses the default JAX floating precision.
Use an explicit plan to choose another precision.

`bspline_basis(u, knots, degree, *, order=None, format="local",
layout="queries", input_map="none")` supports degree zero. Local output
is `(span, rows)` with columns `span-degree` through `span`.
`format="dense"` returns just the rows with N columns. Explicit order adds
an axis before the columns. Use `layout="bank"` for one query per curve.
Interior ties choose the right span and the upper endpoint chooses the
last nonempty left span in work precision. Derivatives at breaks are one-sided.

Prepare constant knots outside transforms with
`prepare_curve_knots(knots, degree, *, dtype, device=None)`. Setup rejects
invalid vectors and spans lost on conversion. Plan precision must match the
promoted floating inputs (at least float32, float64 requires X64). Raw JAX
knots are validated on device. Invalid knot vectors, nonfinite controls or
nonpositive or nonfinite weights invalidate their curves. Nonfinite or
out-of-domain mapped queries invalidate individual samples. Invalid rows
return NaN with zero pullback. There is no endpoint snapping or host recovery
for extreme scales. Small spans and large weight ratios can overflow jets.
Hold knots fixed for JVP, VJP and higher derivatives of queries and parameters.

`input_map(x, lo, hi, mode="none")` accepts `none`, `clamp`, `sigmoid`,
`tanh`, `atan` (alias `real.arctan`), `real.rational`, `nonneg.rational`
or a traceable shape-preserving callable returning normalized values in
[0, 1]. Clamp retains unit slope at equality. Saturating built-ins use
exact limits with zero slope at infinity. Negative inputs to
`nonneg.rational` give NaN. Returned derivative rows refer to mapped
coordinates. AD through the map includes its chain rule.

Control transforms operate per coordinate along the penultimate axis.

- `monotone_control_points(theta, *, decreasing=False, min_step=0.0)`
  integrates signed softplus steps from the first control.
- `bounded_control_points(theta, low, high)` uses sigmoid interpolation.
- `convex_control_points(theta, knots, degree, *, concave=False)` integrates
  a monotone hodograph using knot widths. Polynomial degree must be at
  least two and interior multiplicity at most degree minus one. Invalid
  device knot vectors give NaN. Rational weights and nonlinear input maps
  can invalidate convexity in the original coordinate.

::: rtgeomdl.jax.prepare_curve_knots
::: rtgeomdl.jax.eval_curve_bank
::: rtgeomdl.jax.make_curve_bank_fn
::: rtgeomdl.jax.bspline_basis
::: rtgeomdl.jax.input_map
::: rtgeomdl.jax.monotone_control_points
::: rtgeomdl.jax.bounded_control_points
::: rtgeomdl.jax.convex_control_points

### Checked shared-knot curves and surfaces

Curves recompute local basis rows from the current parameters using JAX
operations for degrees 1 through 5 and derivative orders 0 through 3.
Interior knots use the right span and the upper endpoint uses the last
nonempty span. Rational derivatives can remain nonzero above degree.
The fast path uses matching float32 or float64 inputs, in-domain parameters,
control magnitudes up to 4096 and optional weights in `[1/16, 16]`. Static
knots must be exactly representable in that dtype, have magnitude at most
256 and have nonzero spacings of at least 1/256. These bounds limit the
unrolled recurrence and intermediate range. They do not guarantee relative
accuracy under cancellation or for extreme cotangents. Use x64 when
float32 derivative rounding matters.

Both `eval_surface` and `eval_surface_grid` apply the same bounds to each axis (degrees 1–5).
Each changing pair gathers its local control patch. Workspace scales with
batch size, pair count, patch area and coordinate count.
Grid forward evaluation contracts the U support at each V control first. It then
gathers the V support from those strips. For M by N samples and Q controls
in V, temporary coordinate counts per batch and channel scale with
`M*(degree_u+1)*Q + M*N*(degree_v+1)`. Grid parameter gradients differentiate
each axis before reducing the other to preserve small directional changes.
The reverse pass also uses the corresponding strips with U and V exchanged.
It sums over the opposite sample axis and all broadcast batches.

Other inputs, including samples requiring endpoint snapping, use the CPU
float64 callback when a local CPU backend is enabled (or mask/reject in
CPU-free `JAX_PLATFORMS=cuda` mode; see the mode table above). The fallback
validates even when a traced result is unused. One out-of-range batch or
mapped lane selects the fallback for the whole call on CPU-enabled paths.
Both branches can appear in a compiled graph. Check actual callback
execution and backend transfers separately.
CPU-enabled host dynamic evaluation uses reverse-only `custom_vjp`;
supported CPU-free dynamic paths use `custom_jvp` and transpose (forward +
reverse AD).

**Notes**

- Accepts arbitrary leading batch dims `(*batch, ...)` and empty batches `B=0`. Shared, singleton and per-item weights broadcast over control batches.
- Valid empty inputs return empty arrays. For a 2D curve, zero samples give `(0, 2)` and an empty control batch with one sample gives `(0, 1, 2)`. Zero targets give `(0,)` for unbatched curve distance.
- Remaining inputs still undergo validation. Invalid domains, controls or weights can raise `DomainError` or `NurbsError` eagerly. With a local CPU, traced checks use `jax.debug.callback` (`debug_callback` in the JAX expression). Failures may surface at synchronization. CPU-free `JAX_PLATFORMS=cuda` rejects checks that require this callback.

### Projection Distance & Full KKT-IFT Projection

::: rtgeomdl.jax.project_curve_distance
::: rtgeomdl.jax.project_surface_distance
::: rtgeomdl.jax.project_curve
::: rtgeomdl.jax.project_surface

Targets `(..., N_targets, D)`, curve controls `(..., M, D)` or surface controls
`(..., Nu, Nv, D)` and optional weights without the coordinate axis broadcast
over leading dimensions, including empty batches. Each parameter and distance
has shape `(*batch, N_targets)` and points append the axis `D`.

For eligible non-empty batches (clamped knot vectors, degrees `1–8`, `float32`
or `float64`, valid finite tolerances and `max_iter >= 1`, plus finite `init_u`
if supplied), `project_curve`, `project_curve_distance`, `project_surface`,
and `project_surface_distance` run **pure-JAX device-resident** on CPU and GPU
with custom IFT/envelope VJPs and **zero host callbacks**. Ineligible geometry
such as degree 9 requires a local CPU (`JAX_PLATFORMS=cuda,cpu` or `cpu`)
for host `pure_callback` and is rejected in CPU-free `JAX_PLATFORMS=cuda`.
Empty batches follow the separate validation rules above. On TF32-capable
GPUs, call `jax.config.update("jax_enable_x64", True)` when `float64` precision
is needed.

**Returns**

- `project_curve_distance`, `project_surface_distance` — `jax.Array` of shape `(*batch, N_targets)`.
- `project_curve` — 3-tuple `(params, points, distances)`.
- `project_surface` — 4-tuple `(params_u, params_v, points, distances)`.

### Differentiable Linear Least-Squares Fitting

::: rtgeomdl.jax.fit_curve_lsq
::: rtgeomdl.jax.fit_curve_lsq_with_plan
::: rtgeomdl.jax.fit_surface_lsq
::: rtgeomdl.jax.fit_surface_lsq_with_plan

**Execution & Batching**

- `fit_curve_lsq_with_plan` and `fit_surface_lsq_with_plan` run **pure-JAX device-resident** on CPU and GPU (**zero host callbacks**) within the `64 MiB` per-axis operator cache, using `jax.lax.Precision.HIGHEST` and `jax.custom_jvp` (compatible with `jax.jit`, `jax.vmap`, forward- and reverse-mode AD). Both accept arbitrary leading batch dimensions including `B=0`.
- `fit_curve_lsq` and `fit_surface_lsq` delegate to the fixed-plan solver when both parameters and knots are supplied for every axis.
- Oversized operators (`> 64 MiB` on any axis) and fits that infer parameters or knots require a local CPU (`JAX_PLATFORMS=cuda,cpu` or `cpu`) for host `pure_callback` with first-order, reverse-only `custom_vjp`. CPU-free `JAX_PLATFORMS=cuda` rejects these paths.

**Returns**

- `fit_curve_lsq` — 3-tuple **`(ctrlpts, knots, params)`** of `jax.Array` (`knots` before `params`).
- `fit_surface_lsq` — 5-tuple **`(ctrlpts, knots_u, knots_v, params_u, params_v)`** of `jax.Array`.
- `fit_curve_lsq_with_plan`, `fit_surface_lsq_with_plan` — `ctrlpts` `jax.Array` differentiated linearly at fixed `(params, knots)`.
