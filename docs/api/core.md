# Core Engine (`rtgeomdl`)

All core classes, fitting/construction/modification functions, basis/knot primitives, analytic VJP/JVP kernels, and exceptions are re-exported from `rtgeomdl._core` at the top level of `rtgeomdl`.

---

## Summary

::: rtgeomdl._core.__version__

### Geometry & Result Types

| Symbol | Description |
| :--- | :--- |
| `NurbsCurve` | Immutable B-spline or rational NURBS curve in $\mathbb{R}^d$ with SIMD/Rayon evaluation, derivatives, arc length, manipulation, and projection. |
| `NurbsSurface` | Immutable tensor-product B-spline or rational NURBS surface with grid/scattered evaluation, derivatives, curvature, projection, and tessellation. |
| `TriangleMesh` | Read-only untrimmed surface mesh container (`vertices`, `normals`, `uvs`, `faces`). |
| `Aabb`, `SurfaceCurvature`, `SurfaceTangentInversion` | Bounding box, principal/Gaussian/mean curvature, and surface tangent-inversion results. |
| `FitResult`, `SurfaceFitResult`, `ConicFitResult`, `CoonsSurfaceResult` | Curve, surface, conic, and Coons-patch fitting/construction result containers. |
| `ProjectionResult`, `BatchProjection`, `SurfaceProjectionResult`, `BatchSurfaceProjection` | Single-point and batch curve/surface closest-point projection results. |
| `PowerBasisSegment`, `ConicBezierArc` | Piecewise power-basis and rational quadratic Bézier conic segment types. |

### Curve & Surface Fitting

| Symbol | Description |
| :--- | :--- |
| `interpolate_curve`, `interpolate_curve_end_derivs`, `interpolate_curve_hermite`, `interpolate_cubic_with_tangents` | Global curve interpolation (A9.1–A9.2, endpoint derivatives, Hermite, and cubic tangent interpolation). |
| `approximate_curve`, `approximate_curve_constrained`, `approximate_curve_to_tolerance`, `remove_knots_bounded` | Global least-squares approximation, constrained approximation, adaptive error-bounded approximation, and bounded knot removal. |
| `interp_local_cubic`, `interp_local_parabolic`, `interp_local_rat_quadratic`, `approx_local_cubic`, `approx_local_rat_quadratic`, `estimate_tangents` | Local curve interpolation/approximation and tangent estimation. |
| `fit_rational_curve`, `fit_rational_fixed_weights`, `rational_curve_jacobians`, `fit_conic_arc` | Joint nonlinear rational NURBS fitting (VarPro / banded LM + Schur ODR), fixed-weight rational LSQ, analytic Jacobians, and conic arc fitting. |
| `interpolate_surface`, `approximate_surface`, `local_interpolate_surface` | Global tensor-product surface interpolation (A9.4), approximation (A9.7), and local surface interpolation. |
| `fit_rational_surface` | Jointly fit control points and positive NURBS weights to a 3D grid or point cloud. |
| `fit_scattered_surface` | Weighted B-spline surface fitting with optional smoothing and parameter refinement. |

#### Checking a fitted surface on very short spans

Check positions in the model's length units against the application's geometric tolerance.
For fixed parameters, also compare the weighted objective against an independent solution.
A change to a disconnected patch must preserve the solution on unchanged patches.
A rejected full-rank fit or lost smoothing warrants investigation even when the reported RMS is small.

One precision limit applies when recovering a second derivative from returned binary64
controls. For one coordinate of a quadratic Bézier segment of normalized width $h$,
the second derivative is $2(P_0-2P_1+P_2)/h^2$. If the three control errors are
bounded by $e_0,e_1,e_2$, the corresponding absolute uncertainty in the derivative
is at most $2(e_0+2e_1+e_2)/h^2$. For the signed derivative multiplied by
$\sqrt{\lambda h}$, the bound becomes

$$
B = 2(e_0+2e_1+e_2)\sqrt{\lambda}/h^{3/2}.
$$

Use half a local ULP per control **only for rounding an exact reference once**.
For a computed fit, include independently measured solver error in each $e_i$.
Evaluate the difference in higher precision to separate storage error from subtraction error.
At $h=2^{-45}$ and $\lambda=1000$, a second-difference error of $5.55\times10^{-17}$
before the factor of two contributes about $7.33\times10^5$ to this weighted derivative.

For engineering acceptance, keep the requested derivative tolerance fixed. If $B$ exceeds
that tolerance, the rounded controls alone cannot certify it. Verify the derivative with
a higher-precision representation or report it as unresolved. A discrepancy above $B$
cannot be explained by those control errors. This bound applies only to the specified
quadratic segment and gives no allowance for position error, solver failure or objective loss.

### Conics, Surface Construction & Shape Modification

| Symbol | Description |
| :--- | :--- |
| `make_nurbs_circle`, `make_higher_order_circle`, `make_one_conic_arc`, `make_open_conic`, `make_spherical_triangle` | Exact rational NURBS conics, circles, arcs, and spherical triangles. |
| `conic_shape_factor`, `classify_conic_bezier`, `classify_implicit_conic`, `implicit_to_rational_conic`, `rational_conic_to_implicit` | Conic shape factor, classification, and implicit/rational conversion. |
| `make_bilinear_surface`, `make_ruled_surface`, `make_extruded_surface`, `make_revolved_surface`, `make_swung_surface`, `loft_curves` | Standard CAD tensor-product surface constructors. |
| `make_sweep_surface_translational`, `make_sweep_surface_interp`, `make_sweep_surface_noninterp`, `make_coons_surface`, `make_gordon_surface`, `make_compatible` | Swept, Coons, Gordon surfaces, and curve compatibility alignment. |
| `modify_weight`, `modify_two_weights`, `modify_surface_weight`, `reposition_point`, `reposition_surface_point`, `constrained_modify`, `constrained_modify_surface` | Ch. 11 weight and point-repositioning shape modification. |
| `warp_curve`, `warp_surface`, `bend_curve`, `bend_surface`, `flatten_curve_to_plane`, `flatten_surface_to_plane`, `scale_surface_nonuniform` | Ch. 11 warping, bending, flattening, and non-uniform scaling. |

### Basis, Knot, Parameterization, Bézier & Exchange Primitives

| Symbol | Description |
| :--- | :--- |
| `find_span`, `find_span_side`, `find_span_mult`, `knot_multiplicity`, `basis_funs`, `all_basis_funs`, `ders_basis_funs`, `one_basis_fun`, `ders_one_basis_fun` | Knot-span search and B-spline basis/derivative algorithms (A2.1–A2.5). |
| `generate_uniform_knots`, `generate_periodic_knots`, `average_knots`, `average_knots_with_end_ders`, `approx_knots`, `is_clamped`, `is_periodic_knots`, `greville_abscissae`, `merge_close_knots` | Clamped/periodic knot generators, averaging, Greville abscissae, and knot utilities. |
| `parameterize_points`, `parameterize_closed_points`, `parameterize_grid`, `deduplicate_consecutive_points`, `hull_aabb`, `knot_removal_error_bound`, `solve_tridiagonal` | Curve/surface parameterization, deduplication, AABB, knot-removal error bound, and tridiagonal solver. |
| `binomial`, `bernstein`, `all_bernstein`, `de_casteljau1`, `de_casteljau2`, `horner1`, `horner2`, `point_on_bezier_curve`, `bezier_to_power_matrix`, `power_to_bezier_matrix`, `bspline_to_piecewise_power`, `piecewise_power_to_bspline`, `canonicalize_curve_for_exchange`, `canonicalize_surface_for_exchange` | Bernstein/Bézier evaluation, power-basis conversion (A12.1), and canonical exchange normalization. |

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

## Batch evaluation and fitting

These CPU kernels take C-contiguous NumPy `float64` arrays. Convert strided
slices with `np.ascontiguousarray(x, dtype=np.float64)`. Inputs are borrowed
during the call. Keep them unchanged until it returns, including from other
threads. Evaluators allocate fresh arrays unless you pass `out`.

Each batch shares degrees, knot vectors and sample parameters. For each
axis with N controls and degree p, pass N+p+1 knots in nondecreasing order
and sample in the active interval `[knots[p], knots[N]]`. B counts batch
items and D counts Euclidean coordinates. Omit weights for polynomial
splines. For rational splines supply a weight per control, optionally
with a leading batch axis. Invalid shapes and out-of-domain samples raise
exceptions. There is no implicit broadcasting of upstream gradients.

### Curve derivatives and reverse mode

::: rtgeomdl._core.eval_ders_curves_batch
::: rtgeomdl._core.curve_eval_vjp_batch
::: rtgeomdl._core.curve_eval_ders_vjp_batch

`eval_ders_curves_batch` takes controls (B,N,D), parameters (M,) and
optional weights (N,) or (B,N). The result (B,M,k+1,D) stores position
at derivative index 0 and the r-th derivative with respect to the original
parameter at index r. For reuse, supply a writable, C-contiguous `float64`
`out` of exactly this shape, disjoint from the inputs. The call returns
that same array.

A vector-Jacobian product (VJP) differentiates the sum of the forward
values multiplied elementwise by `grad_out`. Knots and degrees stay fixed.
Use `curve_eval_vjp_batch` for positions (B,M,D) and
`curve_eval_ders_vjp_batch` for the full derivative array. Each returns
a `CurveEvalBatchVjp` with read-only `float64` arrays. `grad_ctrlpts`
matches the controls and `grad_u` sums contributions across curves into
(M,). `grad_weights` matches the input weights, summing over curves for
shared weights, or is `None` when omitted.

At interior knots the default span is on the right. The forward curve
derivative call also accepts `side="left"`. Batch VJPs use the default
span. At a kink, interpret the result as a one-sided calculation.
A two-sided parameter derivative may not exist. Differentiating the
k-th derivative with respect to the parameter uses order k+1.

```python
import numpy as np
import rtgeomdl as rt

knots = np.array([0., 0., 1., 1.])
u = np.array([0.25, 0.75])
controls = np.array([[[0., 0.], [2., 1.]], [[0., 0.], [3., 1.]]])
args = (knots, 1, controls, u)
out = np.empty((2, 2, 2, 2))
assert rt.eval_ders_curves_batch(*args, 1, out=out) is out
np.testing.assert_allclose(out[:, 0, 1], [[2., 1.], [3., 1.]])
pos = rt.curve_eval_vjp_batch(*args, np.ones((2, 2, 2)))
full = rt.curve_eval_ders_vjp_batch(*args, 1, np.ones_like(out))
np.testing.assert_allclose(pos.grad_u, [7., 7.])
np.testing.assert_allclose(full.grad_u, pos.grad_u)  # constant first derivatives
```

### Surface pairs and grids

::: rtgeomdl._core.eval_surfaces_batch
::: rtgeomdl._core.eval_surfaces_grid_batch
::: rtgeomdl._core.surface_eval_vjp_batch
::: rtgeomdl._core.surface_eval_grid_vjp_batch

Pass controls (B,Nu,Nv,D) with v varying fastest among control indices.
Weights have shape (Nu,Nv) or (B,Nu,Nv).

| Forward call | Samples | Output and matching `grad_out` | Reverse call |
| --- | --- | --- | --- |
| `eval_surfaces_batch` | M pairs (us[i], vs[i]) of equal-length vectors | (B,M,D) | `surface_eval_vjp_batch` |
| `eval_surfaces_grid_batch` | All U × V combinations of us and vs | (B,U,V,D) | `surface_eval_grid_vjp_batch` |

Both reverse calls return a `SurfaceEvalBatchVjp` with read-only `float64`
arrays. Control and weight gradients follow the curve ownership and
reduction rules. `grad_u` and `grad_v` match their input vectors. Each
grid parameter accumulates across the opposite axis and all surfaces.

```python
import numpy as np
import rtgeomdl as rt

k = np.array([0., 0., 1., 1.])
net = np.array([[[[0., 0.], [0., 1.]], [[1., 0.], [1., 1.]]]])
args = (k, k, 1, 1, net)
u, v = np.array([0.2, 0.6]), np.array([0.1, 0.4, 0.8])
pairs = rt.eval_surfaces_batch(*args, u, v[:2])
grid = rt.eval_surfaces_grid_batch(*args, u, v)
np.testing.assert_allclose(pairs, grid[:, [0, 1], [0, 1]])
a = rt.surface_eval_vjp_batch(*args, u, v[:2], np.ones_like(pairs))
b = rt.surface_eval_grid_vjp_batch(*args, u, v, np.ones_like(grid))
np.testing.assert_allclose(a.grad_u, [1., 1.])
np.testing.assert_allclose(b.grad_u, [3., 3.])
```

### Derivative control points

::: rtgeomdl._core.hodograph_matrix_csr

`hodograph_matrix_csr` returns fresh CSR buffers
`(data, indices, indptr, shape)` with dtypes `float64`, `int64`, `int64`
and matrix shape (N−k,N) for order 0 ≤ k ≤ degree. Order zero gives the
identity. `hodograph_matrix` accepts real array-like knots and returns a
dense matrix by default. Choose either `sparse=True` for SciPy CSR or
`as_csr_tuple=True` for the raw tuple. Setting both raises `ValueError`.
For rational curves apply the operator to homogeneous controls. Obtaining
Euclidean derivatives also requires the quotient rule.

```python
import numpy as np
import rtgeomdl as rt

k = np.array([0., 0., 1., 1.])
matrix = rt.hodograph_matrix(k, 1)
np.testing.assert_allclose(matrix @ np.array([[1., 2.], [4., 6.]]), [[3., 4.]])
data, indices, indptr, shape = rt.hodograph_matrix_csr(k, 1)
assert shape == matrix.shape == (1, 2)
```

### Rational surface fitting

`fit_rational_surface(points, degree_u, degree_v, num_ctrlpts_u, num_ctrlpts_v, *, init_mode="auto", smoothing_lambda=0.0, reparameterize=False, max_iter=60, tol=1e-11, point_weights=None, params_u=None, params_v=None, initial_surface=None, knots_u=None, knots_v=None)`
jointly fits control points and positive control weights. Use C-contiguous
`float64` NumPy arrays for all array arguments.

| Input | `params_u`, `params_v` | Optional `point_weights` |
| --- | --- | --- |
| Grid `(Nu, Nv, 3)` | Axis vectors `(Nu,)`, `(Nv,)` | Flat `(Nu*Nv,)`, v varying fastest |
| Cloud `(M, 3)` | Paired vectors `(M,)`, `(M,)` | Flat `(M,)` |

Supply both parameter vectors or omit both for automatic initialization.
An `initial_surface` may accompany explicit UVs. Supplied UVs stay fixed
unless you set `reparameterize=True`. For exact recovery experiments,
supply the original knots and UVs. The nonlinear solve can still fail to
converge. Sample weights must be nonnegative with at least one positive
entry. They determine each observation's influence on the fit.

With `reparameterize=True`, `init_mode="auto"` and no supplied UVs or
initial surface, the fitter first checks for a surface of revolution in
compatible spline spaces. It estimates the axis from positive-weight
samples and checks the symmetry across their full support. For a quadratic
angular direction and a supported linear, parabolic or circular profile,
it can infer UVs from angles and meridian coordinates. This heuristic
works best on exact, densely sampled surfaces with separate Bézier spans.
Missing sectors can make an open sweep indistinguishable from a closed
one.

For spherical clouds with compatible quadratic spans, the fitter can use
the world z axis and initialize the entire sphere. It estimates the center
and radius from directional extrema and checks every positive-weight point.
The coverage test requires a sample within 30 degrees of each of 26 probe
directions. The radial test accounts for roundoff in heavily translated
coordinates. It declines this initialization if the estimated allowance
exceeds one part per million of the radius. This is a recognition threshold,
not an error bound on the fit. The heuristic can fill a small missing cap
even when the intended surface is trimmed. Supply UVs and knots to specify a partial patch.

For a recognized spherical cloud without smoothing, the fitter estimates
the normalized input resolution as binary64 epsilon times the length of
the centering offset divided by the normalization scale. If that estimate
exceeds the square root of epsilon, joint refinement stops when the
weighted RMS residual reaches that resolution. Further UV updates can
open an unobserved seam while fitting coordinate rounding. This stop
returns `converged=False` unless the stationarity test also passes.

With joint refinement and no initial surface, a recognized map or explicit
UVs allow up to eight iterations of the supplied budget to fit controls and
weights at fixed UVs. At least one iteration is reserved for joint
refinement and the full convergence check.

When no such map is found and UVs are absent, grids use chord lengths
along each axis. Clouds use the scattered initializer selected by `init_mode`, or projection onto the
supplied initial surface. For grids, chord lengths include all grid
coordinates, even if an observation has zero weight. Supply axes explicitly
to keep masked outliers from changing the parameterization. An initial
surface must match the requested degrees, control counts and any supplied
knots. Missing knots default to those of the initial surface, or to uniform
knots on the supplied parameter range (otherwise the unit interval).

The solver starts with a conditional linear control fit, then applies
sparse Levenberg–Marquardt steps to XYZ and centered log weights.
The weight scale is arbitrary. A positive `smoothing_lambda` penalizes the
integral of squared Euclidean second derivatives on the normalized parameter
domain, counting the mixed derivative twice. Gauss quadrature uses local
knot coordinates and subdivides each span where the rational denominator
varies rapidly. The same rule applies to trial costs and derivatives.
It integrates within spans and does not penalize jumps across knots.
Subdivision is bounded and can raise an error when the denominator varies
too sharply. Check accuracy separately for extreme weight ratios and tightly
clustered knots. With zero smoothing the solver skips quadrature entirely.

The iteration budget must be positive. With `reparameterize=True`, the
sparse solve adds two parameter variables per observation and bounds trial
UVs to the knot domain. On the first and last grid rows, the initial u
coordinate stays fixed. The first and last columns similarly retain v.
This also applies to explicit grid axes. Interior pairs can move independently.

For a cloud using the general initializer without UVs or a starting
surface, refinement starts with a margin at each end of each parameter axis. The margin is the domain
length divided by the square root of the positive-weight sample count,
capped at one quarter of the narrower boundary span. A projection corrects
each trial cloud pair only if it reduces that point's distance. The full
objective must decrease before the solver accepts the step. Unobserved
cloud boundaries can extrapolate beyond the data. Convergence is local
and does not establish uniqueness or recover an unobserved boundary.

The returned `ScatteredSurfaceFitResult` has flat, read-only UV vectors
in input order. Check `converged`, `iterations` and the error diagnostics
described below. This example fits a grid, then uses the result to
initialize a cloud fit at the same parameter pairs.

```python
import numpy as np
import rtgeomdl as rt

u, v = np.linspace(0., 1., 7), np.linspace(0., 1., 9)
x, y = np.meshgrid(u, v, indexing="ij")
grid = np.stack((x, y, x * y), axis=-1)
knots = np.array([0., 0., 1., 1.])
fit = rt.fit_rational_surface(grid, 1, 1, 2, 2, params_u=u, params_v=v,
                              knots_u=knots, knots_v=knots)
points = grid.reshape(-1, 3)
cloud = rt.fit_rational_surface(points, 1, 1, 2, 2, initial_surface=fit.surface,
                                params_u=fit.params_u, params_v=fit.params_v)
predicted = cloud.surface.eval_batch(cloud.params_u, cloud.params_v)
assert np.linalg.norm(predicted - points, axis=1).max() < 1e-9
```

#### Recovering a freeform patch with a missing region

Run `python examples/freeform_recovery.py` from the repository root with
`rtgeomdl` installed. The example simulates a 120 × 80 mm patch with
nonuniform knots and positive, unequal weights. It holds out the 27 points
inside a disk of radius 0.16 centered at (0.5, 0.5) in normalized UV space.
The other 293 observations receive independent noise (0.02 mm standard
deviation per coordinate) for the noisy fits. All four fits use the same
spline space and a 30-step budget.

- **Known UVs.** Keep measured pairs fixed and check the clean holdout at
  its original UVs. This measures correspondence error. If the clean fit
  fails, check the order of the paired vectors and the knot domains before
  changing the iteration limit. Compare noisy residuals in millimetres
  with the measurement uncertainty.
- **Unknown UVs.** Compare plane initialization with one manually supplied
  flat patch aligned to the workpiece. The example scores both against
  the same clean XYZ targets. If a fit stops without convergence, inspect
  coverage around the gap and the orientation of the starting patch.
- **Local projection.** Each row reports the median, maximum and number
  of unconverged projections with both the default tolerance and
  `point_tol=1e-13` mm. The distances include every returned candidate
  and are upper bounds on the shortest distances. A closer known UV
  exposes a missed candidate even when the projection reports convergence.
  Retry that target with `surface.project_point(target, init_uv=(u, v))`
  or increase `top_k`. Tightening the stopping tolerance alone cannot
  select the correct local minimum.

In one synthetic run, all three noisy fits reported `converged=False`.
The known-UV fit stopped after 10 steps. Both inferred-UV fits used all
30 steps and gave the following distances with `point_tol=None` for
holdout projection.

| Inferred-UV initialization | Training RMS (mm) | Holdout median (mm) | Holdout maximum (mm) |
| --- | ---: | ---: | ---: |
| Automatic plane | 0.0209390 | 0.0090800 | 0.0540132 |
| Supplied flat patch | 0.0165731 | 0.0285824 | 0.0376299 |

The flat patch reduced training RMS and the largest holdout distance,
but the automatic plane gave a smaller median distance. Which seed to
prefer depends on the error metric and the scan.

For a real scan, reserve an independently measured strip or a second pass
for validation. Without reference points inside a gap, training residuals
cannot establish the accuracy of the missing geometry.

### Scattered surface fitting

`fit_scattered_surface` takes points (M,D) and optionally nonnegative
`point_weights` (M,) with at least one positive entry. Supply both
`params_u` and `params_v` (M,) together or let the fitter initialize them.
Explicit parameters and `initial_surface` are mutually exclusive.
Use `reparam="none"` for fixed parameters. The default `"sdm"` and
`"tdm"` require D ≥ 3. A negative smoothing penalty is invalid.

The `ScatteredSurfaceFitResult` retains the fitted `surface` and read-only
`float64` parameter vectors in point order. Evaluate residuals at these
returned pairs after refinement. Check `iterations`, `converged`,
`max_error` and `rms_error` before accepting an iterative fit. These
diagnostics do not certify derivative accuracy.

Let $d_i$ be the Euclidean distance from point $i$ to the surface at its
returned parameter pair and $w_i$ its point weight (default 1).
`max_error` is the largest $d_i$ among points with $w_i > 0$.
`rms_error` is $\sqrt{\sum_i w_i d_i^2 / \sum_i w_i}$.
Both exclude zero-weight points. To check every point, recompute the
distances as in this 4 × 4 plane with one outlier.

```python
import numpy as np
import rtgeomdl as rt

t = np.linspace(0., 1., 4)
u, v = np.repeat(t, 4), np.tile(t, 4)
points = np.column_stack((u, v, np.zeros_like(u)))
points[5, 2] = 100.
weights = np.ones_like(u)
weights[5] = 0.
fit = rt.fit_scattered_surface(points, 1, 1, 2, 2, reparam="none",
                               params_u=u, params_v=v, point_weights=weights)
predicted = fit.surface.eval_batch(fit.params_u, fit.params_v)
distances = np.linalg.norm(predicted - points, axis=1)
assert fit.max_error < 1e-12
assert fit.rms_error < 1e-12
np.testing.assert_allclose(distances.max(), 100.)
np.testing.assert_allclose(np.sqrt(np.mean(distances**2)), 25.)
assert not fit.params_u.flags.writeable
```

## Geometry & Result Types

### `NurbsCurve`

::: rtgeomdl._core.NurbsCurve
    options:
      members:
        - degree
        - dim
        - num_ctrlpts
        - is_rational
        - is_clamped
        - is_periodic
        - domain
        - ctrlpts
        - knots
        - weights
        - eval
        - eval_batch
        - eval_ders
        - eval_ders_batch
        - eval_ders_via_cpts
        - deriv_ctrlpts
        - derivative_curve
        - basis_matrix_csr
        - tangent
        - tangent_batch
        - curvature
        - curvature_batch
        - signed_curvature_2d
        - signed_curvature_2d_batch
        - arc_length
        - param_at_length
        - arc_length_params
        - resample_arc_length
        - hull_aabb
        - project_point
        - project_points_batch
        - insert_knot
        - eval_corner_cut
        - refine_knots
        - split
        - decompose_bezier
        - remove_knot
        - elevate_degree
        - degree_reduce
        - clamp
        - unclamp
        - reverse
        - transform_affine
        - transform_projective
        - reparameterize_linear
        - reparameterize_mobius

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
        - degree_u
        - degree_v
        - dim
        - num_ctrlpts_u
        - num_ctrlpts_v
        - is_rational
        - is_clamped_u
        - is_clamped_v
        - is_periodic_u
        - is_periodic_v
        - domain_u
        - domain_v
        - ctrlpts
        - knots_u
        - knots_v
        - weights
        - eval
        - eval_batch
        - eval_grid
        - eval_ders
        - eval_ders_batch
        - eval_ders_via_cpts
        - normal
        - normal_batch
        - curvature
        - invert_tangent
        - tessellate_uniform
        - tessellate_adaptive
        - hull_aabb
        - project_point
        - project_points_batch
        - basis_matrices_csr
        - basis_matrix_csr
        - extract_iso_u
        - extract_iso_v
        - insert_knot_u
        - insert_knot_v
        - refine_knots_u
        - refine_knots_v
        - refine_knots
        - split_u
        - split_v
        - decompose_bezier
        - remove_knot_u
        - remove_knot_v
        - elevate_degree_u
        - elevate_degree_v
        - degree_reduce_u
        - degree_reduce_v
        - clamp_u
        - clamp_v
        - clamp
        - unclamp_u
        - unclamp_v
        - unclamp
        - reverse_u
        - reverse_v
        - swap_uv
        - reparameterize_linear_u
        - reparameterize_linear_v
        - transform_affine
        - transform_projective

Construct an immutable tensor-product B-spline or rational NURBS surface.

**Parameters**

- `degree_u, degree_v : int` — Surface degrees $p_u, p_v \ge 1$.
- `ctrlpts : ndarray of float64, shape (Nu, Nv, D)` — C-contiguous control net.
- `knots_u, knots_v : ndarray of float64` — C-contiguous non-decreasing knot vectors of length `Nu + degree_u + 1` and `Nv + degree_v + 1`.
- `weights : ndarray of float64, shape (Nu, Nv), optional` — Strictly positive finite rational weights.

**Returns**

- `eval_grid(us, vs)` returns `ndarray of float64, shape (len(us), len(vs), D)`.
- `tessellate_uniform(nu, nv)` and `tessellate_adaptive(chord_tol, max_depth)` return `TriangleMesh`.
  Fully repeated interior knots add separate one-sided vertices at the same UV coordinates, with separate face indices. The uniform mesh can therefore have more than `nu * nv` vertices. Adaptive refinement checks sampled chord errors and stops after at most `max_depth` rounds.

**Raises**

- `ValueError` — If any array input is not C-contiguous `float64`.
- `NurbsError` / `DomainError` — On invalid knot dimensions, non-positive weights, or out-of-domain parameters.

**Checking absolute projection error**

For surface projection, the default `point_tol=None` normally sets a
distance tolerance of `1e-12` times the control hull bounding-box diagonal.
Scaling a model also scales this stopping distance. For a fixed error
budget in model units, set a smaller explicit `point_tol` and reevaluate
the surface at the returned parameters. For example, when checking
a `1e-9` budget, compare the default result and `point_tol=1e-13` with
the same grid and `top_k`. Report both distances separately. An explicit
tolerance controls local termination and cannot guarantee that the search
finds the closest point. A known parameter pair supplies an independent
upper bound on the minimum distance.

**Projection near poles**

For `project_point` and `project_points_batch`, `top_k` (default 4)
sets the number of ranked grid starts per parameter cell, up to the
available samples. A fitted pole can have a small residual spread.
The search treats an edge as collapsed for choosing starts if its
sampled spread is within roundoff of the surface scale or at most
`sqrt(float64 epsilon)` times the spread on the adjacent grid line.
A noisy fit can leave a wider edge. The same fallback applies when
every sample on the edge is closer to the target than the nearest
sample on the adjacent grid line. In either case, if two or more
ranked starts all lie on that edge, the search keeps them in order
and tries the two closest starts on the adjacent line. If these are
opposite endpoints, it also tries the nearest interior sample on that
line when available. Coincident points can have different transverse
derivatives, and the two sides of a seam can allow different steps.
This costs up to three extra local solves per affected cell without
increasing grid density. With `top_k=1` there is no such fallback.
A converged local solve does not guarantee a global minimum.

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
::: rtgeomdl._core.Aabb
::: rtgeomdl._core.SurfaceCurvature
::: rtgeomdl._core.SurfaceTangentInversion
::: rtgeomdl._core.PowerBasisSegment
::: rtgeomdl._core.ConicBezierArc
::: rtgeomdl._core.FitResult
::: rtgeomdl._core.SurfaceFitResult
::: rtgeomdl._core.ScatteredSurfaceFitResult
::: rtgeomdl._core.ConicFitResult
::: rtgeomdl._core.CoonsSurfaceResult
::: rtgeomdl._core.ProjectionResult
::: rtgeomdl._core.BatchProjection
::: rtgeomdl._core.SurfaceProjectionResult
::: rtgeomdl._core.BatchSurfaceProjection

**Notes**

- Array attributes (`vertices`, `normals`, `uvs`, `faces`, `point`, `params`, `params_u`, `params_v`, `points`, `distances`) are returned read-only (`flags.writeable == False`). Call `.copy()` before mutating in place.

---

## Curve & Surface Fitting

### Global & Local Curve Fitting

::: rtgeomdl._core.interpolate_curve
::: rtgeomdl._core.interpolate_curve_end_derivs
::: rtgeomdl._core.interpolate_curve_hermite
::: rtgeomdl._core.interpolate_cubic_with_tangents
::: rtgeomdl._core.approximate_curve
::: rtgeomdl._core.approximate_curve_constrained
::: rtgeomdl._core.approximate_curve_to_tolerance
::: rtgeomdl._core.remove_knots_bounded
::: rtgeomdl._core.interp_local_cubic
::: rtgeomdl._core.interp_local_parabolic
::: rtgeomdl._core.interp_local_rat_quadratic
::: rtgeomdl._core.approx_local_cubic
::: rtgeomdl._core.approx_local_rat_quadratic
::: rtgeomdl._core.estimate_tangents

### Rational NURBS & Conic Fitting

::: rtgeomdl._core.fit_rational_curve
::: rtgeomdl._core.fit_rational_fixed_weights
::: rtgeomdl._core.rational_curve_jacobians
::: rtgeomdl._core.fit_conic_arc

### Surface Fitting

::: rtgeomdl._core.interpolate_surface
::: rtgeomdl._core.approximate_surface
::: rtgeomdl._core.local_interpolate_surface
::: rtgeomdl._core.fit_rational_surface
::: rtgeomdl._core.fit_scattered_surface

---

## Conics & Surface Construction

### Conics & Circular Arcs

::: rtgeomdl._core.make_nurbs_circle
::: rtgeomdl._core.make_higher_order_circle
::: rtgeomdl._core.make_one_conic_arc
::: rtgeomdl._core.make_open_conic
::: rtgeomdl._core.make_spherical_triangle
::: rtgeomdl._core.conic_shape_factor
::: rtgeomdl._core.classify_conic_bezier
::: rtgeomdl._core.classify_implicit_conic
::: rtgeomdl._core.implicit_to_rational_conic
::: rtgeomdl._core.rational_conic_to_implicit

### Tensor-Product Surface Constructors

::: rtgeomdl._core.make_bilinear_surface
::: rtgeomdl._core.make_ruled_surface
::: rtgeomdl._core.make_extruded_surface
::: rtgeomdl._core.make_revolved_surface
::: rtgeomdl._core.make_swung_surface
::: rtgeomdl._core.loft_curves
::: rtgeomdl._core.make_sweep_surface_translational
::: rtgeomdl._core.make_sweep_surface_interp
::: rtgeomdl._core.make_sweep_surface_noninterp
::: rtgeomdl._core.make_coons_surface
::: rtgeomdl._core.make_gordon_surface
::: rtgeomdl._core.make_compatible

---

## Shape Modification (Ch. 11)

::: rtgeomdl._core.modify_weight
::: rtgeomdl._core.modify_two_weights
::: rtgeomdl._core.modify_surface_weight
::: rtgeomdl._core.reposition_point
::: rtgeomdl._core.reposition_surface_point
::: rtgeomdl._core.constrained_modify
::: rtgeomdl._core.constrained_modify_surface
::: rtgeomdl._core.warp_curve
::: rtgeomdl._core.warp_surface
::: rtgeomdl._core.bend_curve
::: rtgeomdl._core.bend_surface
::: rtgeomdl._core.flatten_curve_to_plane
::: rtgeomdl._core.flatten_surface_to_plane
::: rtgeomdl._core.scale_surface_nonuniform

---

## Basis, Knot, Parameterization, Bézier & Exchange Primitives

### Basis & Span Evaluation

::: rtgeomdl._core.find_span
::: rtgeomdl._core.find_span_side
::: rtgeomdl._core.find_span_mult
::: rtgeomdl._core.knot_multiplicity
::: rtgeomdl._core.basis_funs
::: rtgeomdl._core.basis_matrix_csr
::: rtgeomdl._core.all_basis_funs
::: rtgeomdl._core.ders_basis_funs
::: rtgeomdl._core.one_basis_fun
::: rtgeomdl._core.ders_one_basis_fun

### Knot Vectors & Parameterization

::: rtgeomdl._core.generate_uniform_knots
::: rtgeomdl._core.generate_periodic_knots
::: rtgeomdl._core.average_knots
::: rtgeomdl._core.average_knots_with_end_ders
::: rtgeomdl._core.approx_knots
::: rtgeomdl._core.is_clamped
::: rtgeomdl._core.is_periodic_knots
::: rtgeomdl._core.greville_abscissae
::: rtgeomdl._core.merge_close_knots
::: rtgeomdl._core.parameterize_points
::: rtgeomdl._core.parameterize_closed_points
::: rtgeomdl._core.parameterize_grid
::: rtgeomdl._core.deduplicate_consecutive_points
::: rtgeomdl._core.hull_aabb
::: rtgeomdl._core.knot_removal_error_bound
::: rtgeomdl._core.solve_tridiagonal

### Bézier, Power Basis & Canonical Exchange

::: rtgeomdl._core.binomial
::: rtgeomdl._core.bernstein
::: rtgeomdl._core.all_bernstein
::: rtgeomdl._core.de_casteljau1
::: rtgeomdl._core.de_casteljau2
::: rtgeomdl._core.horner1
::: rtgeomdl._core.horner2
::: rtgeomdl._core.point_on_bezier_curve
::: rtgeomdl._core.bezier_to_power_matrix
::: rtgeomdl._core.power_to_bezier_matrix
::: rtgeomdl._core.bspline_to_piecewise_power
::: rtgeomdl._core.piecewise_power_to_bspline
::: rtgeomdl._core.canonicalize_curve_for_exchange
::: rtgeomdl._core.canonicalize_surface_for_exchange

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
- `params : ndarray of float64, shape (N,)` (`curve_eval_*`), `us, vs : ndarray of float64, shape (N,)` (`surface_eval_vjp`, `surface_eval_jvp`, `surface_eval_ders1_vjp`), or `us : ndarray of float64, shape (Nu,)`, `vs : ndarray of float64, shape (Nv,)` (`surface_eval_grid_vjp`) — Evaluation parameters inside the active domain.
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

With `pin_endpoints=True`, the first and last sample evaluations on each fitted axis are equality constraints, even for zero sample weights. At exact clamped boundaries these rows select the corresponding controls. An accepted parameter just inside a short end span can involve several controls. In this case a nonsquare pinned fit uses the actual basis rows and a banded reduced QR factorization. Storage depends on the widths of the transformed local supports and the number of data and fairness rows.

During plan construction the reduced banded QR checks the diagonal ratio and estimates the reciprocal infinity-norm condition number of its triangular factor using a signed back substitution. Either check at or below `1e-14` raises `SingularSystemError`. The estimate can miss ill-conditioning. A successful factorization or a small residual alone does not guarantee accurate control points.

**Returns**

- `CurveLsqDiffPlan.from_points(...)` returns `(plan, curve)`.
- `SurfaceLsqDiffPlan.from_grid(...)` returns `(plan, surface)`.
- `plan.solve(points)` returns fitted control points `(num_ctrlpts, D)` or `(num_ctrlpts_u, num_ctrlpts_v, D)`.
- `plan.vjp(grad_ctrlpts)` returns `grad_points` with the exact shape of `points` / `grid`.

### VJP Result Containers

::: rtgeomdl._core.CurveEvalVjp
::: rtgeomdl._core.SurfaceEvalVjp
::: rtgeomdl._core.CurveEvalBatchVjp
::: rtgeomdl._core.SurfaceEvalBatchVjp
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
