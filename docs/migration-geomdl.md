# Migrating from `geomdl`

`rtgeomdl.compat` provides a drop-in compatibility layer for common `geomdl` curve, surface, fitting, operation, and JSON exchange workflows.

## One-Line Import Switch

```python
# Before
from geomdl import NURBS, fitting, operations, exchange

# After
from rtgeomdl.compat import NURBS, fitting, operations, exchange
```

## Coverage & Parity Matrix

| `geomdl` API | `rtgeomdl.compat` Equivalent | Notes |
|---|---|---|
| `BSpline.Curve` / `NURBS.Curve` | `compat.BSpline.Curve` / `compat.NURBS.Curve` | Exact `evaluate_single`, `evaluate_list`, `derivatives`, `tangent`, `normal`, `binormal` |
| `BSpline.Surface` / `NURBS.Surface` | `compat.BSpline.Surface` / `compat.NURBS.Surface` | Exact grid & point evaluation, `derivatives`, `normal`, `ctrlpts2d` |
| `fitting.interpolate_curve` / `approximate_curve` | `compat.fitting.*` | Backed by banded LU / Cholesky solvers |
| `fitting.interpolate_surface` / `approximate_surface` | `compat.fitting.*` | Single-factorization tensor-product solvers |
| `operations.insert_knot` / `split_curve` / `decompose_curve` | `compat.operations.*` | Backed by `curve_ops` homogeneous kernels |
| `operations.remove_knot` / `degree_elevate` / `degree_reduce` | `compat.operations.*` | Implements *NURBS Book* A5.8 / A5.9 / A5.11 without upstream `geomdl` bugs |
| `exchange.import_json` / `export_json` | `compat.exchange.import_json` / `export_json` | 100% schema-compatible with `geomdl` JSON files; also accepts native `NurbsCurve`/`NurbsSurface` |

For maximum throughput (10×–1,000× over pure Python), call the native NumPy API (`rg.NurbsCurve.eval_batch`, `rg.NurbsSurface.eval_grid`, `out=` preallocated buffers) directly.
