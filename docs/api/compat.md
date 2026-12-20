# `geomdl` Compatibility Layer (`rtgeomdl.compat`)

`rtgeomdl.compat` provides a drop-in compatibility layer for common `geomdl` workflows. See [Migrating from `geomdl`](../migration-geomdl.md) for the parity matrix, unsupported subpackages, and `.to_rtgeomdl()` conversion examples.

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
