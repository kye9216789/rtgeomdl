# Migrating from `geomdl`

`rtgeomdl.compat` provides a drop-in compatibility layer for common `geomdl` curve, surface, fitting, operation, knot vector, helper, and JSON exchange workflows — backed directly by `rtgeomdl-core`'s Rust kernels.

---

## One-Line Import Switch

```python
# Before
from geomdl import NURBS, exchange, fitting, helpers, knotvector, operations

# After
from rtgeomdl.compat import NURBS, exchange, fitting, helpers, knotvector, operations
```

---

## Coverage & Parity Matrix

| `geomdl` API | `rtgeomdl.compat` Equivalent | Notes |
| :--- | :--- | :--- |
| `BSpline.Curve` / `NURBS.Curve` | `compat.BSpline.Curve` / `compat.NURBS.Curve` | `evaluate`, `evaluate_single`, `evaluate_list`, `evalpts`, `derivatives`, `tangent`, `bbox`, `domain`, `weights`/`ctrlptsw` (rational), plus `to_rtgeomdl()` / `from_rtgeomdl()` |
| `BSpline.Surface` / `NURBS.Surface` | `compat.BSpline.Surface` / `compat.NURBS.Surface` | `evaluate`, `evaluate_single`, `evaluate_list`, `evalpts`, full `(order + 1) × (order + 1)` `derivatives`, `ctrlpts2d`, `set_ctrlpts`, `bbox`, `domain`, `weights`/`ctrlptsw` (rational) |
| `operations.normal(obj, param)` | `compat.operations.normal(obj, param, normalize=True)` | Free function for surface normals (not a method on `Surface`); returns `[point, normal_vec]` (or a list for multiple `(u, v)` pairs) |
| `fitting.interpolate_curve` / `approximate_curve` | `compat.fitting.*` | Backed by banded LU / Cholesky solvers; also includes `compute_params_curve` and `compute_knot_vector` |
| `fitting.interpolate_surface` / `approximate_surface` | `compat.fitting.*` | Single-factorization tensor-product solvers; also includes `compute_params_surface` |
| `operations.insert_knot` / `split_curve` / `decompose_curve` | `compat.operations.*` | Backed by homogeneous Rust kernels; also includes `split_surface_u`, `split_surface_v`, `decompose_surface`, `tangent`, `length_curve`, `translate`, `transpose` |
| `operations.remove_knot` / `elevate_degree` / `reduce_degree` | `compat.operations.*` | Implements *The NURBS Book* A5.8 / A5.9 / A5.11 without upstream `geomdl` numerical bugs |
| `knotvector.generate` / `normalize` / `check` | `compat.knotvector.*` | Uniform clamped/periodic generation, `[0, 1]` normalization (preserving exact clamped multiplicity), and validity checks |
| `helpers.find_span_binsearch` / `basis_function*` / `knot_*` | `compat.helpers.*` | `find_span_binsearch`, `basis_function`, `basis_function_ders`, `basis_function_one`, `basis_function_ders_one`, `knot_insertion`, `knot_refinement` |
| `exchange.import_json` / `export_json` | `compat.exchange.import_json` / `export_json` | Schema-compatible with `geomdl` JSON files; `export_json` also accepts native `NurbsCurve` / `NurbsSurface` objects |

---

## Known Unsupported Scope in `rtgeomdl.compat`

The compatibility layer focuses on core geometry, fitting, operations, and JSON exchange rather than mirroring every auxiliary `geomdl` subpackage:

- **Visualization (`geomdl.visualization`):** `VisMPL`, `VisPlotly`, and `VisVTK` are not implemented. For 3D surfaces, tessellate with `NurbsSurface.tessellate_uniform` or `tessellate_adaptive` and export via `to_trimesh`, `to_pyvista`, or `to_meshio` (see [Showcases & Mesh Adapters](showcases.md)).
- **Non-JSON `exchange` formats:** OBJ, STL, OFF, VTK, CSV, YAML, and CFG readers/writers are not in `compat.exchange`; use `to_meshio` or `to_trimesh` for mesh file formats.
- **Containers & shape builders:** `geomdl.multi`, `geomdl.shapes`, and `geomdl.construct` are not provided in `compat`. Use native constructors (`make_nurbs_circle`, `make_revolved_surface`, `make_ruled_surface`, `loft_curves`, `make_coons_surface`, `make_gordon_surface`).
- **Omitted curve/operation helpers:** Curve `normal` / `binormal` methods and `operations.rotate` / `scale` / `add_dimension` are not implemented in `compat` (use native `NurbsCurve.transform_affine` / `NurbsSurface.transform_affine` for general affine transformations).

---

## Moving from `compat` to the Native & Differentiable APIs

Once your existing script passes with `rtgeomdl.compat`, you can convert objects seamlessly via `.to_rtgeomdl()` to unlock 10×–1,000× native NumPy throughput and `v0.3.0` differentiation:

```python
import math
import numpy as np
from rtgeomdl.compat import NURBS

compat_curve = NURBS.Curve()
compat_curve.degree = 2
compat_curve.ctrlpts = [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
compat_curve.weights = [1.0, math.sqrt(2.0) / 2.0, 1.0]
compat_curve.knotvector = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]

# Convert to native Rust-backed NurbsCurve
native_curve = compat_curve.to_rtgeomdl()

# Zero-copy batch evaluation with preallocated out= buffer
u = np.linspace(0.0, 1.0, 10_000, dtype=np.float64)
buf = np.empty((len(u), 2), dtype=np.float64)
native_curve.eval_batch(u, out=buf)

# Need analytic gradients or PyTorch/JAX layers? Pass native ctrlpts/knots/weights:
# See docs/differentiable.md for NurbsCurveLayer, project_curve_distance, and fit_curve_lsq.
```
