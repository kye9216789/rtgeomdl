# JAX Bridge (`rtgeomdl.jax`)

Install with `pip install "rtgeomdl[jax]"` (requires `jax >= 0.4.25`). See the [Differentiable NURBS Guide](../differentiable.md) for `x32` / `x64` guidance, `jax.lax.scan` examples, and PyTorch parity notes.

---

## Tier 1: Pure-JAX Fixed-Parameter Evaluators (`jit` / `vmap` / 2nd-Order AD)

::: rtgeomdl.jax.make_curve_eval_fn
::: rtgeomdl.jax.make_surface_eval_fn
::: rtgeomdl.jax.basis_matrix_jax_bcoo

---

## Tier 2: `pure_callback` + `custom_vjp` Operators (1st-Order AD)

### Dynamic Evaluation

::: rtgeomdl.jax.eval_curve
::: rtgeomdl.jax.eval_curve_ders
::: rtgeomdl.jax.eval_surface
::: rtgeomdl.jax.eval_surface_grid

### Projection Distance & Full KKT-IFT Projection

::: rtgeomdl.jax.project_curve_distance
::: rtgeomdl.jax.project_surface_distance
::: rtgeomdl.jax.project_curve
::: rtgeomdl.jax.project_surface

### Differentiable Linear Least-Squares Fitting

::: rtgeomdl.jax.fit_curve_lsq
::: rtgeomdl.jax.fit_curve_lsq_with_plan
::: rtgeomdl.jax.fit_surface_lsq
::: rtgeomdl.jax.fit_surface_lsq_with_plan
