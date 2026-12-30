# API Reference

This reference follows the source tree. Generated signatures come from `python/rtgeomdl/_core.pyi` and the Python modules via `mkdocstrings[python]`. When reproducing a result from a development build, record the Git commit alongside the package version.

For the pure-Rust crate API, see [docs.rs/rtgeomdl-core](https://docs.rs/rtgeomdl-core). For a compact machine-readable index, see [`llms.txt`](../llms.txt).

---

## Modules

Run these commands from the source checkout with standard CPython 3.10–3.13 and Rust.
For the published package, replace `.` with `rtgeomdl` and retain the selected extras.

| Module | Summary | Install Command |
| :--- | :--- | :--- |
| [Core Engine (`rtgeomdl`)](core.md) | `NurbsCurve`, `NurbsSurface`, `TriangleMesh`, fitting/projection result types, analytic VJP/JVP kernels, LSQ plans, and exceptions | `python -m pip install .` |
| [PyTorch Bridge (`rtgeomdl.torch`)](torch.md) | Tier 1 layers on CPU/CUDA/MPS, eager sparse CSR on CPU/CUDA and Tier 2 dynamic eval, projection, and LSQ autograd ops (`torch>=2.4`) | `python -m pip install ".[torch]"` |
| [Batched Optimization (`rtgeomdl.optim`)](optim.md) | Trajectory bounds (`violations_and_energy`, `warm_buffers`), L-BFGS, `BatchedALMSession`, and constrained optimization with per-row diagnostics | `python -m pip install ".[torch]"` |
| [JAX Bridge (`rtgeomdl.jax`)](jax.md) | Tier 1 pure-JAX evaluators (`make_curve_eval_fn`, `make_surface_eval_fn`, `basis_matrix_jax_bcoo`), device-resident fixed-plan LSQ and projection, and Tier 2 `pure_callback` fallbacks (`jax>=0.4.38`) | `python -m pip install ".[jax]"` *(Linux GPU: `jax-cuda12` for Python 3.10+, `jax-cuda13` for 3.11+)* |
| [SciPy Interop & Mesh Adapters](interop.md) | Sparse CSR `basis_matrix` helpers, bidirectional `BSpline`/`NdBSpline` converters, and `to_trimesh` / `to_meshio` / `to_pyvista` | `python -m pip install ".[scipy,mesh]"` *(+ `pyvista` separately)* |
| [`geomdl` Compatibility (`rtgeomdl.compat`)](compat.md) | Drop-in `BSpline`, `NURBS`, `fitting`, `operations`, `knotvector`, `helpers`, and `exchange` JSON layer | `python -m pip install .` |

---

## Global Contracts

- **Python and platforms.** The next release targets standard CPython 3.10–3.13 (`>=3.10,<3.14`). Its `cp310-abi3` wheels cover Linux including WSL2 (`x86_64`, `aarch64`, `manylinux_2_28`, `musllinux_1_2`) and macOS (`arm64`, `x86_64`). Windows and free-threaded builds are outside the prebuilt wheel targets.
- **NumPy FFI (`rtgeomdl`):** For native floating-point buffers, use C-contiguous `np.float64` (`np.ascontiguousarray(arr, dtype=np.float64)`). Preallocated `out=` buffers must be writeable, C-contiguous `np.float64`, with exact output shape.
- **Tolerances:** Optional tolerance parameters (`tol=None`, `point_tol=None`, `corner_tol=None`) compute geometry-relative tolerances from the convex-hull AABB.
- **Exceptions:** All domain errors inherit from `rtgeomdl.NurbsError`, which subclasses `ValueError` (`DomainError`, `SingularSystemError`, `ConvergenceError`, `UnsupportedRationalError`).


## Migrating curve code between CPU, PyTorch and JAX

CPU fits return a curve and diagnostics. Both bridges return **(ctrlpts, knots, params)**
in that order. The last array holds the sample parameters used for fitting.
Choose new queries `u` independently of those parameters.

| Task | CPU (`rtgeomdl`) | PyTorch (`rtgeomdl.torch`) | JAX (`rtgeomdl.jax`) |
| --- | --- | --- | --- |
| Fit | `approximate_curve(points, degree, num_ctrlpts, ...)` → `FitResult`, read `.curve` | `fit_curve_lsq(points, degree, num_ctrlpts, ...)` → Tensor and two NumPy float64 arrays | `fit_curve_lsq(points, degree, num_ctrlpts, ...)` → three JAX arrays |
| Values | `curve.eval_batch(u)` | `eval_curve(u, ctrlpts, knots, degree, weights=None)` | `eval_curve(u, ctrlpts, knots, degree, weights=None)` |
| Derivatives | `curve.eval_ders_batch(u, order)` | `eval_curve_ders(u, ctrlpts, knots, degree, order=1, weights=None)` | `eval_curve_ders(u, ctrlpts, knots, degree, order=1, weights=None)` |
| Multiple curves | `eval_ders_curves_batch(knots, degree, ctrlpts_batch, params, order, ...)` shares queries | `eval_curve_ders` with batched controls or queries | `eval_curve_ders` with batched controls or queries |
| One query per curve | Evaluate each curve at its own parameter | `eval_curve_bank` or `NurbsCurveBank` | `eval_curve_bank` or `make_curve_bank_fn` |
| Polynomial basis | `curve.basis_matrix_csr(params)` | `bspline_basis(u, knots, degree, ...)` | `bspline_basis(u, knots, degree, ...)` |
| Fixed queries and knots | Reuse the basis matrix | `NurbsCurveLayer` | `make_curve_eval_fn` |

In both bridges, `point_weights` gives one fitting weight per **sample**.
CPU `approximate_curve` has no such keyword. Rational `weights` (`w`) give
one positive weight per **control point** and change the evaluated geometry.
Omit them to evaluate the polynomial fit.

- **Query grid.** For controls `[N, D]` and queries `[Q]`, values have shape
  `[Q, D]`. With `R` curves, values have shape `[R, Q, D]` and derivatives
  through order `k` have shape `[R, Q, k+1, D]`. The CPU batch function takes
  a shared `params` vector of shape `[Q]`. In either bridge, `eval_curve` also accepts
  2D `u` of shape `[R, Q]` for a different grid per curve.
- **Bank.** Both bridges expose
  `eval_curve_bank(u, ctrlpts, knots, degree, weights=None, *, order=None, input_map="none")`.
  Controls `[..., M, N, D]` and queries `[..., M]` or `[..., 1]` produce
  `[..., M, D]` after broadcasting. Here `M` counts curves and `N` counts controls.
- **Order axis.** Derivative slot zero contains values. Explicit `order=k`
  in the derivative, bank and basis functions keeps all slots through `k`
  before the final coordinate or basis axis, even for `k=0`. Bank and basis
  calls omit that axis with `order=None`. The default local basis returns
  `(span, rows)`. Use `format="dense"` for rows with all `N` columns.

### Execution and automatic differentiation

CPU calls use contiguous NumPy float64 arrays and run on the host. Use the
explicit core JVP/VJP functions for sensitivities. For resident bridge calls,
use real floating inputs on one device. Prepare constant knots outside
compilation or tracing in the promoted work dtype (at least float32, float64
for double inputs, requiring X64 in JAX). Host knot sequences can trigger setup
on each call. Keep knots fixed when differentiating.

| Path | PyTorch transfers and AD | JAX callbacks and AD |
| --- | --- | --- |
| Infer fit parameters or knots | Host float64 solve and first-order backward, accelerator copies synchronize | Requires local CPU, `pure_callback`, first-order reverse only |
| Supply both fit parameters and knots | Cached operator runs on device with `create_graph=True` | Cached operator supports callback-free JVP and VJP |
| Fixed queries | Host basis setup, weight checks can synchronize, higher-order AD in controls and weights | Host setup, callback-free JVP and VJP with higher orders |
| Raw 1D knots and 1D queries in `eval_curve` or `eval_curve_ders` | Checked CUDA path synchronizes validation, otherwise host bridge. First-order backward only | With CPU, checked reverse-only path can call the host. Eligible CPU-free calls support JVP and VJP without callbacks |
| Prepared plan, rank ≥ 2 queries or knots, bank or basis | Resident after setup, no host validation sync, `create_graph=True` and Hessian-vector products (HVPs) | Pure JAX after setup, no callbacks, JVP, VJP and HVPs |

Fixed fit plans above the 64 MiB per-axis cache limit fall back to first-order
host execution, which requires a local CPU in JAX.
Higher-order AD applies on smooth spans. A resident evaluator cannot extend
the AD order of an inferred fit upstream. See the [Torch](torch.md#dynamic-curve-banks-and-basis-functions)
and [JAX](jax.md#resident-curves-and-banks) guides for dynamic queries.

Each example runs independently on CPU. Install the Torch or JAX extra from the source checkout for the corresponding bridge.
The bridge examples duplicate the fitted curve so that one bank call samples
the first copy at 0.25 and the second at 0.75.

### CPU fit and evaluation

```python
import numpy as np
import rtgeomdl as rg

points = np.array([[0., 0.], [1., 2.], [2., 2.], [3., 0.]], dtype=np.float64)
fit = rg.approximate_curve(points=points, degree=2, num_ctrlpts=3)
curve = fit.curve
u = np.array([0.25, 0.75], dtype=np.float64)
values = curve.eval_batch(u=u)
jets = curve.eval_ders_batch(u=u, order=1)
batch = rg.eval_ders_curves_batch(
    knots=curve.knots, degree=2, ctrlpts_batch=np.stack([curve.ctrlpts, curve.ctrlpts]),
    params=u, order=1,
)
assert batch.shape == (2, 2, 2, 2)
np.testing.assert_allclose(jets[:, 0, :], values)
np.testing.assert_allclose(batch[0], jets)
```

### PyTorch fit and evaluation

```python
import torch
import rtgeomdl.torch as rt

points = torch.tensor([[0., 0.], [1., 2.], [2., 2.], [3., 0.]], dtype=torch.float32)
ctrlpts, knots, params = rt.fit_curve_lsq(points=points, degree=2, num_ctrlpts=3)
plan = rt.prepare_curve_knots(knots=knots, degree=2, dtype=ctrlpts.dtype, device=ctrlpts.device)
u = torch.tensor([0.25, 0.75], dtype=ctrlpts.dtype)
values = rt.eval_curve(u=u, ctrlpts=ctrlpts, knots=plan, degree=2)
jets = rt.eval_curve_ders(u=u, ctrlpts=ctrlpts, knots=plan, degree=2, order=1)
rows = rt.bspline_basis(u=u, knots=plan, degree=2, format="dense")
bank = rt.eval_curve_bank(
    u=u, ctrlpts=torch.stack([ctrlpts, ctrlpts]), knots=plan, degree=2, order=1
)
assert values.shape == (2, 2) and jets.shape == bank.shape == (2, 2, 2)
torch.testing.assert_close(rows @ ctrlpts, values)
torch.testing.assert_close(bank, jets)
```

### JAX fit and evaluation

```python
import jax.numpy as jnp
import rtgeomdl.jax as rt

points = jnp.array([[0., 0.], [1., 2.], [2., 2.], [3., 0.]], dtype=jnp.float32)
ctrlpts, knots, params = rt.fit_curve_lsq(points=points, degree=2, num_ctrlpts=3)
plan = rt.prepare_curve_knots(knots=knots, degree=2, dtype=ctrlpts.dtype)
u = jnp.array([0.25, 0.75], dtype=ctrlpts.dtype)
values = rt.eval_curve(u=u, ctrlpts=ctrlpts, knots=plan, degree=2)
jets = rt.eval_curve_ders(u=u, ctrlpts=ctrlpts, knots=plan, degree=2, order=1)
rows = rt.bspline_basis(u=u, knots=plan, degree=2, format="dense")
bank = rt.eval_curve_bank(
    u=u, ctrlpts=jnp.stack([ctrlpts, ctrlpts]), knots=plan, degree=2, order=1
)
assert values.shape == (2, 2) and jets.shape == bank.shape == (2, 2, 2)
assert jnp.allclose(rows @ ctrlpts, values)
assert jnp.allclose(bank, jets)
```

## Where public operations run

The table covers package exports, including constructors and configuration
types. A tensor on an accelerator alone does not establish device residency.

- **Host** covers Rust CPU kernels, NumPy objects, Python configuration and adapters.
- **Host bridge** runs automatic curve and surface LSQ fits on the CPU
  in float64, including their first-order pullbacks.
- **Conditional dispatch** selects a device implementation or a CPU fallback
  according to the operation, backend and inputs. On fallback, Torch converts
  tensors to NumPy and returns results on the input device. JAX uses host
  callbacks even under JIT. Empty batches can take validation-only
  paths. Within the `64 MiB` per-axis operator cache, `fit_curve_lsq_with_plan`
  and `fit_surface_lsq_with_plan` run device-resident on CPU/MPS/CUDA (PyTorch,
  supporting `create_graph=True`) and CPU/GPU (JAX, zero callbacks); oversized
  plans (`> 64 MiB`) fall back to the CPU.
  Eligible [dynamic JAX curves and surfaces](jax.md#dynamic-evaluation) use JAX
  operations and a conditional validation branch, and eligible JAX curve and
  surface projections run pure-JAX device-resident with custom IFT/envelope VJPs
  (zero callbacks on non-empty batches). Eligible [dynamic CUDA
  curves](torch.md#dynamic-evaluation) and surfaces compute values and VJPs on
  device after a synchronous validation check (paired `eval_surface` uses fused
  Triton kernels with deterministic-mode backward fallback). Eligible [CUDA
  curve projections](torch.md#cuda-curve-projection) run on device with a scalar
  decision per pass, and [surface projections](torch.md#cuda-and-mps-surface-projection)
  (`project_surface`, `project_surface_distance`) run device-resident on CUDA
  (fused Triton kernels, CUDA Graph capture-safe after warmup, cross-stream cache)
  and MPS (`float32`).
- **Host setup** builds an operator on the CPU before constructing framework
  tensors. Subsequent multiplies follow framework device and sparse support.
- **Framework** covers resident PyTorch and JAX math after setup, including the callables returned by JAX basis setup.
  Prepare knot plans before compilation to avoid host validation in the forward pass.
- **Conditional** covers Torch tensor computation with host planning or
  control. Fixed layers prepare basis values on the CPU. Buffer moves can
  rebuild plans, weight validation can synchronize and chunked paths
  (including deterministic MPS scattered evaluation) can build basis tiles
  on the host. Eligible CUDA curves can use Triton. Optimizers run tensor
  updates on the selected device but callbacks, setup and diagnostics may
  involve the host.

<!-- execution:start -->
| Namespace | Execution | Exports |
| --- | --- | --- |
| `rtgeomdl.torch` | Conditional | `NurbsCurveLayer`, `NurbsSurfaceLayer` |
| `rtgeomdl.torch` | Framework | `BSplineBasis`, `BoundedControlPoints`, `ConvexControlPoints`, `MonotoneControlPoints`, `NurbsCurveBank`, `bspline_basis`, `eval_curve_bank`, `input_map` |
| `rtgeomdl.torch` | Host setup | `prepare_curve_knots`, `basis_matrix_torch_csr`, `hodograph_matrix`, `hodograph_matrix_torch_csr` |
| `rtgeomdl.torch` | Conditional dispatch | `eval_curve`, `eval_curve_ders`, `eval_surface`, `eval_surface_grid`, `fit_curve_lsq_with_plan`, `fit_surface_lsq_with_plan`, `project_curve`, `project_curve_distance`, `project_surface`, `project_surface_distance` |
| `rtgeomdl.torch` | Host bridge | `fit_curve_lsq`, `fit_surface_lsq` |
| `rtgeomdl.jax` | Host setup | `basis_matrix_jax_bcoo`, `hodograph_matrix`, `hodograph_matrix_jax_bcoo`, `prepare_curve_knots` |
| `rtgeomdl.jax` | Conditional dispatch | `eval_curve`, `eval_curve_ders`, `eval_surface`, `eval_surface_grid`, `fit_curve_lsq_with_plan`, `fit_surface_lsq_with_plan`, `project_curve`, `project_curve_distance`, `project_surface`, `project_surface_distance` |
| `rtgeomdl.jax` | Host bridge | `fit_curve_lsq`, `fit_surface_lsq` |
| `rtgeomdl.jax` | Framework | `bounded_control_points`, `bspline_basis`, `convex_control_points`, `eval_curve_bank`, `input_map`, `make_curve_bank_fn`, `make_curve_eval_fn`, `make_surface_eval_fn`, `monotone_control_points` |
| `rtgeomdl.optim` | Host | `ALMConfig`, `LBFGSConfig` |
| `rtgeomdl.optim` | Conditional | `AugmentedLagrangianState`, `BatchedALMSession`, `BatchedLBFGS`, `ConvexHullBounds`, `solve_batched_alm` |
| `rtgeomdl.optim` | Host setup | `hodograph_matrix` |
| `rtgeomdl.compat` | Host | `BSpline`, `NURBS`, `exchange`, `fitting`, `helpers`, `knotvector`, `operations` |
| `rtgeomdl` | Host | `Aabb`, `BatchProjection`, `BatchSurfaceProjection`, `ConicBezierArc`, `ConicFitResult`, `ConvergenceError`, `CoonsSurfaceResult`, `CurveEvalBatchVjp`, `CurveEvalVjp`, `CurveLsqDiffPlan` |
| `rtgeomdl` | Host | `CurveProjectDistanceVjp`, `CurveProjectVjp`, `DomainError`, `FitResult`, `NurbsCurve`, `NurbsError`, `NurbsSurface`, `PowerBasisSegment`, `ProjectionResult`, `ScatteredSurfaceFitResult` |
| `rtgeomdl` | Host | `SingularSystemError`, `SurfaceCurvature`, `SurfaceEvalBatchVjp`, `SurfaceEvalVjp`, `SurfaceFitResult`, `SurfaceLsqDiffPlan`, `SurfaceProjectDistanceVjp`, `SurfaceProjectVjp`, `SurfaceProjectionResult`, `SurfaceTangentInversion` |
| `rtgeomdl` | Host | `TriangleMesh`, `UnsupportedRationalError`, `__version__`, `all_basis_funs`, `all_bernstein`, `approx_knots`, `approx_local_cubic`, `approx_local_rat_quadratic`, `approximate_curve`, `approximate_curve_constrained` |
| `rtgeomdl` | Host | `approximate_curve_to_tolerance`, `approximate_surface`, `average_knots`, `average_knots_with_end_ders`, `basis_funs`, `basis_matrix`, `basis_matrix_csr`, `bend_curve`, `bend_surface`, `bernstein` |
| `rtgeomdl` | Host | `bezier_to_power_matrix`, `binomial`, `bspline_to_piecewise_power`, `canonicalize_curve_for_exchange`, `canonicalize_surface_for_exchange`, `classify_conic_bezier`, `classify_implicit_conic`, `conic_shape_factor`, `constrained_modify`, `constrained_modify_surface` |
| `rtgeomdl` | Host | `curve_eval_ders_jvp`, `curve_eval_ders_vjp`, `curve_eval_ders_vjp_batch`, `curve_eval_jvp`, `curve_eval_vjp`, `curve_eval_vjp_batch`, `de_casteljau1`, `de_casteljau2`, `deduplicate_consecutive_points`, `ders_basis_funs` |
| `rtgeomdl` | Host | `ders_one_basis_fun`, `estimate_tangents`, `eval_ders_curves_batch`, `eval_surfaces_batch`, `eval_surfaces_grid_batch`, `find_span`, `find_span_mult`, `find_span_side`, `fit_conic_arc`, `fit_rational_curve` |
| `rtgeomdl` | Host | `fit_rational_fixed_weights`, `fit_rational_surface`, `fit_scattered_surface`, `flatten_curve_to_plane`, `flatten_surface_to_plane`, `from_scipy_bspline`, `from_scipy_ndbspline`, `generate_periodic_knots`, `generate_uniform_knots`, `greville_abscissae` |
| `rtgeomdl` | Host | `hodograph_matrix`, `hodograph_matrix_csr`, `horner1`, `horner2`, `hull_aabb`, `implicit_to_rational_conic`, `interp_local_cubic`, `interp_local_parabolic`, `interp_local_rat_quadratic`, `interpolate_cubic_with_tangents` |
| `rtgeomdl` | Host | `interpolate_curve`, `interpolate_curve_end_derivs`, `interpolate_curve_hermite`, `interpolate_surface`, `is_clamped`, `is_periodic_knots`, `knot_basis_matrix`, `knot_multiplicity`, `knot_removal_error_bound`, `local_interpolate_surface` |
| `rtgeomdl` | Host | `loft_curves`, `make_bilinear_surface`, `make_compatible`, `make_coons_surface`, `make_extruded_surface`, `make_gordon_surface`, `make_higher_order_circle`, `make_nurbs_circle`, `make_one_conic_arc`, `make_open_conic` |
| `rtgeomdl` | Host | `make_revolved_surface`, `make_ruled_surface`, `make_spherical_triangle`, `make_sweep_surface_interp`, `make_sweep_surface_noninterp`, `make_sweep_surface_translational`, `make_swung_surface`, `merge_close_knots`, `modify_surface_weight`, `modify_two_weights` |
| `rtgeomdl` | Host | `modify_weight`, `one_basis_fun`, `parameterize_closed_points`, `parameterize_grid`, `parameterize_points`, `piecewise_power_to_bspline`, `point_on_bezier_curve`, `power_to_bezier_matrix`, `project_curve_distance_vjp`, `project_curve_vjp` |
| `rtgeomdl` | Host | `project_surface_distance_vjp`, `project_surface_vjp`, `rational_conic_to_implicit`, `rational_curve_jacobians`, `remove_knots_bounded`, `reposition_point`, `reposition_surface_point`, `scale_surface_nonuniform`, `solve_tridiagonal`, `surface_basis_matrices` |
| `rtgeomdl` | Host | `surface_basis_matrix`, `surface_eval_ders1_vjp`, `surface_eval_grid_vjp`, `surface_eval_grid_vjp_batch`, `surface_eval_jvp`, `surface_eval_vjp`, `surface_eval_vjp_batch`, `to_meshio`, `to_pyvista`, `to_scipy_bspline` |
| `rtgeomdl` | Host | `to_scipy_ndbspline`, `to_trimesh`, `warp_curve`, `warp_surface` |
<!-- execution:end -->

### Dependency rules

Rust core modules depend on lower-ranked responsibilities. PyO3 bindings
depend on the core. Shared Python math and interop may use the bindings
without importing either framework. Torch and JAX adapters may use that
shared code and their own framework. Optimization may additionally use
the Torch adapter. The public source check reads Cargo manifests, explicit
Rust paths, Python imports and literal package `__all__` declarations.
It checks classification coverage. Verify transfers and synchronization
separately on the target hardware.
