# SciPy Interop & Mesh Adapters

All functions below are re-exported at the top level of `rtgeomdl`.

---

## Summary

| Symbol | Install Extra | Description |
| :--- | :--- | :--- |
| `basis_matrix`, `knot_basis_matrix` | `rtgeomdl[scipy]` *(or none with `as_csr_tuple=True`)* | Sparse CSR curve B-spline / rational NURBS basis matrix for any derivative order `order >= 0`. |
| `surface_basis_matrices`, `surface_basis_matrix` | `rtgeomdl[scipy]` *(or none with `as_csr_tuple=True`)* | Separable `(Bu, Bv)` or Kronecker-expanded sparse CSR surface basis matrices. |
| `from_scipy_bspline`, `to_scipy_bspline` | `rtgeomdl[scipy]` | Convert between `scipy.interpolate.BSpline` and non-rational `NurbsCurve`. |
| `from_scipy_ndbspline`, `to_scipy_ndbspline` | `rtgeomdl[scipy]` | Convert between `scipy.interpolate.NdBSpline` and non-rational `NurbsSurface`. |
| `to_trimesh`, `to_meshio` | `rtgeomdl[mesh]` | Convert `TriangleMesh` or `NurbsSurface` to `trimesh.Trimesh` or `meshio.Mesh`. |
| `to_pyvista` | `pip install pyvista` *(separate)* | Convert `TriangleMesh` or `NurbsSurface` to `pyvista.PolyData`. |

---

## Sparse CSR Basis Matrices & SciPy Converters (`rtgeomdl.interop`)

::: rtgeomdl.interop
    options:
      members:
        - basis_matrix
        - hodograph_matrix
        - knot_basis_matrix
        - surface_basis_matrices
        - surface_basis_matrix
        - from_scipy_bspline
        - to_scipy_bspline
        - from_scipy_ndbspline
        - to_scipy_ndbspline

**Parameters & Returns**

- `as_csr_tuple : bool, default False` — If `False`, returns `scipy.sparse.csr_matrix` (requires `scipy`). If `True`, returns `(data, indices, indptr, shape)` NumPy arrays with zero SciPy dependency.
- `rational : bool, default False` — When `True`, computes exact rational basis functions $R_i^{(k)}(u)$.

**Raises**

- `ImportError` — If `scipy` is not installed and `as_csr_tuple=False`.
- `UnsupportedRationalError` — If `to_scipy_bspline` or `to_scipy_ndbspline` receives a rational curve or surface.

**Examples**

```python
>>> import numpy as np, rtgeomdl as rg
>>> ctrl = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]], dtype=np.float64)
>>> curve = rg.NurbsCurve(2, ctrl, rg.generate_uniform_knots(2, 3))
>>> data, indices, indptr, shape = rg.basis_matrix(curve, np.linspace(0.0, 1.0, 5), as_csr_tuple=True)
>>> shape
(5, 3)

```

---

## Mesh Export Adapters (`rtgeomdl.adapters`)

::: rtgeomdl.adapters
    options:
      members:
        - to_trimesh
        - to_pyvista
        - to_meshio

**Parameters**

- `mesh_or_surface : TriangleMesh or NurbsSurface` — If a `NurbsSurface` is passed, tessellates it first using `tessellate_adaptive(chord_tol, max_depth)` when `chord_tol is not None`, or `tessellate_uniform(nu, nv)` otherwise.
- `nu, nv : int, default 16` — Uniform tessellation grid counts when `chord_tol is None`.
- `chord_tol : float, optional` — Adaptive chord error tolerance.
- `max_depth : int, default 6` — Maximum adaptive subdivision depth.

**Raises**

- `ImportError` — If the target library (`trimesh`, `meshio`, or `pyvista`) is not installed.
