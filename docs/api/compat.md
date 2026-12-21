# `geomdl` Compatibility Layer (`rtgeomdl.compat`)

`rtgeomdl.compat` implements common `geomdl` classes and module APIs on top of `rtgeomdl-core`. See [Migrating from `geomdl`](../migration-geomdl.md) for the parity matrix and unsupported subpackages.

---

## Summary

| Submodule | Primary Symbols | Description |
| :--- | :--- | :--- |
| `rtgeomdl.compat.BSpline`, `NURBS` | `Curve`, `Surface` | Mutable `geomdl`-style curve and surface classes with `.to_rtgeomdl()` conversion to native objects. |
| `rtgeomdl.compat.operations` | `insert_knot`, `remove_knot`, `split_curve`, `decompose_curve`, `elevate_degree`, `reduce_degree`, `tangent`, `normal`, `length_curve`, `translate`, `transpose` | Curve and surface manipulation operations backed by Rust homogeneous kernels. |
| `rtgeomdl.compat.fitting` | `interpolate_curve`, `approximate_curve`, `interpolate_surface`, `approximate_surface`, `compute_params_curve`, `compute_params_surface`, `compute_knot_vector` | Banded LU / Cholesky interpolation and approximation wrappers. |
| `rtgeomdl.compat.knotvector` | `generate`, `normalize`, `check` | Knot generation, clamped-multiplicity-preserving normalization, and validation. |
| `rtgeomdl.compat.helpers` | `find_span_binsearch`, `basis_function`, `basis_function_ders`, `basis_function_one`, `basis_function_ders_one`, `knot_insertion`, `knot_refinement` | Low-level basis and knot primitives. |
| `rtgeomdl.compat.exchange` | `import_json`, `export_json` | `geomdl`-schema JSON reader and writer accepting both compat and native `NurbsCurve`/`NurbsSurface`. |

**Examples**

```python
>>> from rtgeomdl.compat import BSpline
>>> c = BSpline.Curve()
>>> c.degree = 2
>>> c.ctrlpts = [[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]]
>>> c.knotvector = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
>>> [round(x, 6) for x in c.evaluate_single(0.5)]
[1.0, 1.0]

```

---

## Geometry Classes

::: rtgeomdl.compat.BSpline
    options:
      members:
        - Curve
        - Surface

::: rtgeomdl.compat.NURBS
    options:
      members:
        - Curve
        - Surface

---

## Operations, Fitting, Knot Vectors, Helpers & JSON Exchange

::: rtgeomdl.compat.operations
    options:
      members:
        - insert_knot
        - remove_knot
        - split_curve
        - decompose_curve
        - split_surface_u
        - split_surface_v
        - decompose_surface
        - elevate_degree
        - reduce_degree
        - tangent
        - normal
        - length_curve
        - translate
        - transpose

::: rtgeomdl.compat.fitting
    options:
      members:
        - interpolate_curve
        - approximate_curve
        - interpolate_surface
        - approximate_surface
        - compute_params_curve
        - compute_params_surface
        - compute_knot_vector

::: rtgeomdl.compat.knotvector
    options:
      members:
        - generate
        - normalize
        - check

::: rtgeomdl.compat.helpers
    options:
      members:
        - find_span_binsearch
        - basis_function
        - basis_function_ders
        - basis_function_one
        - basis_function_ders_one
        - knot_insertion
        - knot_refinement

::: rtgeomdl.compat.exchange
    options:
      members:
        - import_json
        - export_json
