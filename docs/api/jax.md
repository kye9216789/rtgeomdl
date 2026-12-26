# JAX Bridge (`rtgeomdl.jax`)

Install with `pip install "rtgeomdl[jax]"` (CPU, `jax >= 0.4.25`), or `pip install "rtgeomdl[jax-cuda12]"` / `"rtgeomdl[jax-cuda13]"` for Linux NVIDIA GPUs. See [Differentiable NURBS](../differentiable.md) for `x32`/`x64` notes and tutorials.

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
| `eval_curve`, `eval_curve_ders` | Differentiable curve evaluation and derivatives w.r.t. `(u, ctrlpts, weights)` with arbitrary leading batch dims and `B=0` (1st-order AD). |
| `eval_surface`, `eval_surface_grid` | Differentiable scattered and grid surface evaluation w.r.t. `(u, v, ctrlpts, weights)` with arbitrary leading batch dims and `B=0` (1st-order AD). |
| `project_curve_distance`, `project_surface_distance` | Pure-JAX device-resident envelope-theorem point-to-NURBS distance (zero callbacks on eligible non-empty batches) with host fallback (1st-order AD). |
| `project_curve`, `project_surface` | Pure-JAX device-resident 4-state KKT-IFT foot-point projection (zero callbacks on eligible non-empty batches) returning `(params, points, distances)` or `(params_u, params_v, points, distances)` (1st-order AD). |
| `fit_curve_lsq`, `fit_surface_lsq` | Differentiable linear B-spline LSQ with exact implicit VJP through auto-parameterization and knots (host `pure_callback`, 1st-order AD). |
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

---

## Tier 2: Dynamic Operators (Device-Resident Paths + Host Fallbacks)

### Dynamic Evaluation

::: rtgeomdl.jax.eval_curve
::: rtgeomdl.jax.eval_curve_ders
::: rtgeomdl.jax.eval_surface
::: rtgeomdl.jax.eval_surface_grid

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
float64 callback. The fallback validates even when a traced result is unused.
One out-of-range batch or mapped lane selects the fallback for the whole
call. Both branches can appear in a compiled graph. Check actual callback
execution and backend transfers separately.
Dynamic evaluation supports first-order reverse AD only.

**Notes**

- Accepts arbitrary leading batch dims `(*batch, ...)` and empty batches `B=0`. Shared, singleton and per-item weights broadcast over control batches.
- On concrete eager `B=0` inputs, invalid domains or weights raise `DomainError`/`NurbsError` directly. Inside `jax.jit`/`jax.grad`/`jax.vmap`, validation runs through `jax.debug.callback` and raises `JaxRuntimeError`.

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
with custom IFT/envelope VJPs and **zero host callbacks**. Ineligible inputs
and empty-batch validation use the host `pure_callback` fallback. On TF32-capable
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
- Oversized `*_with_plan` operators (`> 64 MiB` per axis) and auto-parameterized `fit_curve_lsq` / `fit_surface_lsq` (unbatched) fall back to host `pure_callback` with 1st-order `custom_vjp`.

**Returns**

- `fit_curve_lsq` — 3-tuple **`(ctrlpts, knots, params)`** of `jax.Array` (`knots` before `params`).
- `fit_surface_lsq` — 5-tuple **`(ctrlpts, knots_u, knots_v, params_u, params_v)`** of `jax.Array`.
- `fit_curve_lsq_with_plan`, `fit_surface_lsq_with_plan` — `ctrlpts` `jax.Array` differentiated linearly at fixed `(params, knots)`.
