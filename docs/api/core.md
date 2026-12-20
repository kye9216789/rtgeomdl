# Core Engine (`rtgeomdl`)

All core classes, fitting/projection functions, analytic VJP/JVP kernels, and exceptions are re-exported from `rtgeomdl._core` at the top level of `rtgeomdl`.

---

## Summary

### Geometry & Mesh Types

| Symbol | Description |
| :--- | :--- |
| `NurbsCurve` | Immutable B-spline or rational NURBS curve in $\mathbb{R}^d$ with SIMD/Rayon evaluation, derivatives, arc length, manipulation, and projection. |
| `NurbsSurface` | Immutable tensor-product B-spline or rational NURBS surface with grid/scattered evaluation, derivatives, curvature, projection, and tessellation. |
| `TriangleMesh` | Read-only untrimmed surface mesh container (`vertices`, `normals`, `uvs`, `faces`). |
| `FitResult` | Curve fitting result (`curve`, `max_error`, `rms_error`, `iterations`, `converged`). |
| `ProjectionResult`, `BatchProjection` | Single-point and batch curve closest-point projection results. |

### Differentiable Kernels (Pure-Rust CPU `float64`)

| Symbol | Description |
| :--- | :--- |
| `curve_eval_vjp`, `curve_eval_jvp` | Reverse- and forward-mode analytic derivatives of curve evaluation w.r.t. `(u, ctrlpts, weights)`. |
| `curve_eval_ders_vjp`, `curve_eval_ders_jvp` | Reverse- and forward-mode analytic derivatives of arbitrary-order curve derivatives (including `order > degree` on rational curves). |
| `surface_eval_vjp`, `surface_eval_jvp`, `surface_eval_grid_vjp`, `surface_eval_ders1_vjp` | Reverse- and forward-mode analytic derivatives of surface evaluation and 1st-order partials. |
| `project_curve_distance_vjp`, `project_surface_distance_vjp` | Envelope-theorem gradients of point-to-curve and point-to-surface distance. |
| `project_curve_vjp`, `project_surface_vjp` | 4-state KKT-IFT gradients of foot-point parameters, coordinates, and distances with `clamped` / `singular` masks. |
| `CurveLsqDiffPlan`, `SurfaceLsqDiffPlan` | Pre-factorized differentiable linear B-spline LSQ solvers (`solve`, `vjp`). |

### Exceptions

| Symbol | Description |
| :--- | :--- |
| `NurbsError` | Base domain exception (subclasses `ValueError`). |
| `DomainError` | Parameter or arc-length value outside the active domain. |
| `SingularSystemError` | Singular linear system or violated Schoenberg–Whitney condition. |
| `ConvergenceError` | Iterative solver or degree reduction failed to converge within `max_iter`. |
| `UnsupportedRationalError` | Polynomial-only operation called on a rational NURBS. |

---

## Geometry & Result Types

### `NurbsCurve`

::: rtgeomdl._core.NurbsCurve
    options:
      members:
        - eval
        - eval_batch
        - eval_ders
        - eval_ders_batch
        - basis_matrix_csr
        - arc_length
        - param_at_length
        - arc_length_params
        - resample_arc_length
        - project_point
        - project_points_batch

Construct an immutable B-spline or rational NURBS curve in $\mathbb{R}^d$.

**Parameters**

- `degree : int` — Curve degree $p \ge 1$.
- `ctrlpts : ndarray of float64, shape (M, D)` — C-contiguous control points.
- `knots : ndarray of float64, shape (M + p + 1,)` — C-contiguous non-decreasing knot vector.
- `weights : ndarray of float64, shape (M,), optional` — C-contiguous strictly positive finite weights. If `None`, evaluates on the non-rational B-spline path.

**Raises**

- `ValueError` — If any NumPy input is not C-contiguous `float64`.
- `NurbsError` — If `degree < 1`, `len(knots) != M + p + 1`, knots are not non-decreasing, or any weight is `<= 0` or non-finite.
- `DomainError` — On evaluation outside `[knots[p], knots[M]]`.

**Notes**

- `arc_length(u0=None, u1=None, tol=None)` requires `tol` as a keyword argument. Passing `curve.arc_length(1e-10)` sets `u0 = 1e-10`.
- `eval_batch` and `eval_ders_batch` accept an optional preallocated `out=` array (writeable, C-contiguous `float64`, exact output shape).

**See Also**

- `NurbsSurface`, `fit_rational_curve`, `interpolate_curve`, `basis_matrix`

**Examples**

```python
>>> import math, numpy as np, rtgeomdl as rg
>>> ctrl = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
>>> w = np.array([1.0, math.sqrt(2.0) / 2.0, 1.0], dtype=np.float64)
>>> knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
>>> curve = rg.NurbsCurve(2, ctrl, knots, w)
>>> round(curve.arc_length(tol=1e-12), 10)
1.5707963268
```

### `NurbsSurface`

::: rtgeomdl._core.NurbsSurface
    options:
      members:
        - eval
        - eval_batch
        - eval_grid
        - eval_ders
        - eval_ders_batch
        - tessellate_uniform
        - tessellate_adaptive
        - project_point
        - project_points_batch

Construct an immutable tensor-product B-spline or rational NURBS surface.

**Parameters**

- `degree_u, degree_v : int` — Surface degrees $p_u, p_v \ge 1$.
- `ctrlpts : ndarray of float64, shape (Nu, Nv, D)` — C-contiguous control net.
- `knots_u, knots_v : ndarray of float64` — C-contiguous non-decreasing knot vectors of length `Nu + degree_u + 1` and `Nv + degree_v + 1`.
- `weights : ndarray of float64, shape (Nu, Nv), optional` — Strictly positive finite rational weights.

**Returns**

- `eval_grid(us, vs)` returns `ndarray of float64, shape (len(us), len(vs), D)`.
- `tessellate_uniform(nu, nv)` and `tessellate_adaptive(chord_tol, max_depth)` return `TriangleMesh`.

**Raises**

- `ValueError` — If any array input is not C-contiguous `float64`.
- `NurbsError` / `DomainError` — On invalid knot dimensions, non-positive weights, or out-of-domain parameters.

**Examples**

```python
>>> import numpy as np, rtgeomdl as rg
>>> u = np.linspace(0.0, 1.0, 4, dtype=np.float64)
>>> v = np.linspace(0.0, 1.0, 4, dtype=np.float64)
>>> uu, vv = np.meshgrid(u, v, indexing="ij")
>>> cp = np.ascontiguousarray(np.stack([uu, vv, uu * vv], axis=-1), dtype=np.float64)
>>> surf = rg.NurbsSurface(2, 2, cp, rg.generate_uniform_knots(2, 4), rg.generate_uniform_knots(2, 4))
>>> surf.eval_grid(np.linspace(0.0, 1.0, 5), np.linspace(0.0, 1.0, 6)).shape
(5, 6, 3)
```

### Result Containers

::: rtgeomdl._core.TriangleMesh
::: rtgeomdl._core.FitResult
::: rtgeomdl._core.ProjectionResult
::: rtgeomdl._core.BatchProjection

**Notes**

- Array attributes (`vertices`, `normals`, `uvs`, `faces`, `point`, `params`, `points`, `distances`) are returned read-only (`flags.writeable == False`). Call `.copy()` before mutating in place.

---

## Differentiable NURBS Kernels

### Evaluation & Derivative VJP / JVP

::: rtgeomdl._core.curve_eval_vjp
::: rtgeomdl._core.curve_eval_jvp
::: rtgeomdl._core.curve_eval_ders_vjp
::: rtgeomdl._core.curve_eval_ders_jvp
::: rtgeomdl._core.surface_eval_vjp
::: rtgeomdl._core.surface_eval_jvp
::: rtgeomdl._core.surface_eval_grid_vjp
::: rtgeomdl._core.surface_eval_ders1_vjp

Compute exact 1st-order reverse-mode (VJP) or forward-mode (JVP) sensitivities in pure-Rust `float64`.

**Parameters**

- `curve : NurbsCurve` / `surface : NurbsSurface` — Target geometry.
- `params` / `us, vs : ndarray of float64, shape (N,)` — Evaluation parameters inside the active domain.
- `order : int` — Derivative order $K \ge 0$ (`curve_eval_ders_*`); rational curves support $K > p$ via the Leibniz quotient recurrence.
- `grad_out : ndarray of float64` — Upstream cotangent matching the forward output shape (`(N, D)` for `eval`, `(N, order + 1, D)` for `eval_ders`, `(len(us), len(vs), D)` for `eval_grid`).

**Returns**

- VJP functions return `CurveEvalVjp` (`grad_u`, `grad_ctrlpts`, `grad_weights`) or `SurfaceEvalVjp` (`grad_u`, `grad_v`, `grad_ctrlpts`, `grad_weights`). `grad_weights` is `None` for non-rational geometries.
- JVP functions return `ndarray of float64` matching the forward output shape.

### Projection VJP (Envelope Theorem & KKT-IFT)

::: rtgeomdl._core.project_curve_distance_vjp
::: rtgeomdl._core.project_surface_distance_vjp
::: rtgeomdl._core.project_curve_vjp
::: rtgeomdl._core.project_surface_vjp

Compute analytic gradients of point-to-curve and point-to-surface projection.

**Parameters**

- `curve : NurbsCurve` / `surface : NurbsSurface` — Target geometry.
- `targets : ndarray of float64, shape (N, D)` — Query points.
- `params` / `params_u, params_v : ndarray of float64, shape (N,)` — Optimal foot-point parameters from `project_points_batch`.
- `grad_dist`, `grad_u`, `grad_v`, `grad_points : ndarray of float64` — Upstream cotangents.
- `squared` / `squared_dist : bool, default False` — If `True`, differentiates squared distance $d^2$ ($C^1$-smooth at $d = 0$); if `False`, returns the Clarke zero subgradient (`0.0`) when $d \le 10^{-14} \cdot \text{scale}$.

**Returns**

- Distance VJPs return `CurveProjectDistanceVjp` / `SurfaceProjectDistanceVjp` (`grad_targets`, `grad_ctrlpts`, `grad_weights`).
- Full projection VJPs return `CurveProjectVjp` / `SurfaceProjectVjp` (adding boolean `clamped` / `clamped_u` / `clamped_v` and `singular` masks).

**Examples**

```python
>>> import numpy as np, rtgeomdl as rg
>>> knots = rg.generate_uniform_knots(2, 3)
>>> ctrl = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
>>> curve = rg.NurbsCurve(2, ctrl, knots)
>>> targets = np.array([[0.6, 0.6], [0.2, 0.8]], dtype=np.float64)
>>> proj = curve.project_points_batch(targets)
>>> vjp = rg.project_curve_distance_vjp(curve, targets, proj.params, np.ones(2, dtype=np.float64), squared=True)
>>> vjp.grad_ctrlpts.shape, vjp.grad_targets.shape
((3, 2), (2, 2))
```

### Differentiable Linear LSQ Plans

::: rtgeomdl._core.CurveLsqDiffPlan
    options:
      members:
        - from_points
        - solve
        - vjp
        - degree
        - num_ctrlpts
        - num_points
        - pin_endpoints
        - smoothing_lambda
        - params
        - knots

::: rtgeomdl._core.SurfaceLsqDiffPlan
    options:
      members:
        - from_grid
        - solve
        - vjp
        - degree_u
        - degree_v
        - num_ctrlpts_u
        - num_ctrlpts_v
        - num_points_u
        - num_points_v
        - pin_endpoints
        - smoothing_lambda
        - params_u
        - params_v
        - knots_u
        - knots_v

Pre-factorize a linear B-spline least-squares solver (banded LU, banded Cholesky, or `ThinQrPlan`) for repeated forward (`solve`) and backward (`vjp`) passes at fixed `(params, knots)`.

**Returns**

- `CurveLsqDiffPlan.from_points(...)` returns `(plan, curve)`.
- `SurfaceLsqDiffPlan.from_grid(...)` returns `(plan, surface)`.
- `plan.solve(points)` returns fitted control points `(num_ctrlpts, D)` or `(num_ctrlpts_u, num_ctrlpts_v, D)`.
- `plan.vjp(grad_ctrlpts)` returns `grad_points` with the exact shape of `points` / `grid`.

### VJP Result Containers

::: rtgeomdl._core.CurveEvalVjp
::: rtgeomdl._core.SurfaceEvalVjp
::: rtgeomdl._core.CurveProjectDistanceVjp
::: rtgeomdl._core.SurfaceProjectDistanceVjp
::: rtgeomdl._core.CurveProjectVjp
::: rtgeomdl._core.SurfaceProjectVjp

---

## Exceptions

::: rtgeomdl._core.NurbsError
::: rtgeomdl._core.DomainError
::: rtgeomdl._core.SingularSystemError
::: rtgeomdl._core.ConvergenceError
::: rtgeomdl._core.UnsupportedRationalError
