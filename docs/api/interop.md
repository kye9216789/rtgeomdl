# SciPy Interop & Mesh Adapters

All functions below are re-exported directly on the top-level `rtgeomdl` package.

---

## Sparse CSR Basis Matrices & SciPy Converters (`rtgeomdl.interop`)

::: rtgeomdl.interop
    options:
      members:
        - basis_matrix
        - knot_basis_matrix
        - surface_basis_matrices
        - surface_basis_matrix
        - from_scipy_bspline
        - to_scipy_bspline
        - from_scipy_ndbspline
        - to_scipy_ndbspline

---

## Mesh Export Adapters (`rtgeomdl.adapters`)

::: rtgeomdl.adapters
    options:
      members:
        - to_trimesh
        - to_pyvista
        - to_meshio
