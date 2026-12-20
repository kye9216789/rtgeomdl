# Migrating from `geomdl`

`rtgeomdl.compat` implements the common `geomdl` API for curves, surfaces, fitting, operations, knot vectors, helpers, and JSON exchange on top of `rtgeomdl-core`.

---

## Import Replacement

```python
# Before
from geomdl import NURBS, BSpline, fitting, operations, knotvector, helpers, exchange

# After
from rtgeomdl.compat import NURBS, BSpline, fitting, operations, knotvector, helpers, exchange
```

---

## Parity Matrix

| `geomdl` API | `rtgeomdl.compat` Equivalent | Behavior |
| :--- | :--- | :--- |
| `BSpline.Curve` / `NURBS.Curve` | `compat.BSpline.Curve` / `compat.NURBS.Curve` | `evaluate_single`, `evaluate_list`, `derivatives`, `tangent`, `normal`, `binormal`, `ctrlpts`, `ctrlptsw`, `weights`, `knotvector`, `delta`, `sample_size` |
| `BSpline.Surface` / `NURBS.Surface` | `compat.BSpline.Surface` / `compat.NURBS.Surface` | Grid and point evaluation, full `(order + 1) × (order + 1)` `derivatives(u, v, order)`, `normal`, `ctrlpts2d`, `ctrlptsw` |
| `fitting.interpolate_curve` / `approximate_curve` | `compat.fitting.*` | Backed by banded LU and Cholesky solvers |
| `fitting.interpolate_surface` / `approximate_surface` | `compat.fitting.*` | Single-factorization tensor-product solvers |
| `operations.insert_knot` / `split_curve` / `decompose_curve` | `compat.operations.*` | Backed by `curve_ops` homogeneous kernels |
| `operations.remove_knot` / `elevate_degree` / `reduce_degree` | `compat.operations.*` | Implements *The NURBS Book* A5.8, A5.9, and A5.11 |
| `knotvector.generate` / `normalize` / `check` | `compat.knotvector.*` | `normalize` preserves clamped boundary multiplicity |
| `helpers.find_span_binsearch` / `basis_function*` / `knot_insertion` | `compat.helpers.*` | Backed by Rust `find_span`, `basis_funs`, and `ders_basis_funs` |
| `exchange.import_json` / `export_json` | `compat.exchange.*` | Matches `geomdl` JSON schema; also accepts native `NurbsCurve` and `NurbsSurface` |

---

## Unsupported `geomdl` Subpackages

Per [`SCOPE.md`](https://github.com/kye9216789/rtgeomdl/blob/main/SCOPE.md), `rtgeomdl.compat` does not include:

- `geomdl.visualization` (Plotly, Matplotlib, VTK). Use `surface.tessellate_adaptive()` with `to_pyvista`, `to_trimesh`, or `to_meshio`.
- `geomdl.multi`, `geomdl.voxelize`, `geomdl.ray`, or legacy `.cfg`/`.txt`/`.csv`/`.obj`/`.stl` exchange functions. Export meshes with `to_meshio` or `to_trimesh`.
- `geomdl.BSpline.Volume` (trivariate volumes).

---

## Converting to Native `rtgeomdl` Objects

`rtgeomdl.compat` converts Python `list[list[float]]` structures at every call boundary to preserve `geomdl` compatibility. Call `.to_rtgeomdl()` once to switch to zero-copy NumPy evaluation, projection, rational fitting, and differentiable layers:

```python
import numpy as np
from rtgeomdl.compat import NURBS

compat_curve = NURBS.Curve()
compat_curve.degree = 2
compat_curve.ctrlpts = [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
compat_curve.weights = [1.0, 0.7071067811865476, 1.0]
compat_curve.knotvector = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]

native = compat_curve.to_rtgeomdl()
u = np.linspace(0.0, 1.0, 100_000, dtype=np.float64)
pts = native.eval_batch(u)
```
