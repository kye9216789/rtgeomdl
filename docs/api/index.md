# API Reference

Explore the complete Python API reference generated directly from type stubs (`python/rtgeomdl/_core.pyi`) and module docstrings, alongside the pure-Rust documentation on [docs.rs/rtgeomdl-core](https://docs.rs/rtgeomdl-core).

---

## Module Map

| Module / Page | Contents | Install Extra |
| :--- | :--- | :--- |
| [Core Engine (`rtgeomdl`)](core.md) | `NurbsCurve`, `NurbsSurface`, `TriangleMesh`, `FitResult`, `ProjectionResult`, `v0.3.0` analytic VJP/JVP & LSQ plans, and exception hierarchy | `pip install rtgeomdl` |
| [PyTorch Bridge (`rtgeomdl.torch`)](torch.md) | Tier 1 GPU/MPS `NurbsCurveLayer` / `NurbsSurfaceLayer` / `basis_matrix_torch_csr` + Tier 2 dynamic eval, projection, and LSQ autograd ops | `pip install "rtgeomdl[torch]"` |
| [JAX Bridge (`rtgeomdl.jax`)](jax.md) | Tier 1 `make_curve_eval_fn` / `make_surface_eval_fn` / `basis_matrix_jax_bcoo` + Tier 2 `pure_callback`/`custom_vjp` eval, projection, and LSQ ops | `pip install "rtgeomdl[jax]"` |
| [SciPy Interop & Mesh Adapters](interop.md) | Sparse CSR `basis_matrix` helpers, bidirectional `BSpline`/`NdBSpline` converters, and lazy `to_trimesh` / `to_pyvista` / `to_meshio` adapters | `pip install "rtgeomdl[scipy,mesh]"` *(+ `pyvista` separately)* |
| [`geomdl` Compatibility (`rtgeomdl.compat`)](compat.md) | Drop-in `BSpline`, `NURBS`, `fitting`, `operations`, `knotvector`, `helpers`, and `exchange` JSON layer | `pip install rtgeomdl` |
| [Rust Core (`docs.rs/rtgeomdl-core`)](https://docs.rs/rtgeomdl-core) | Flat curated `rtgeomdl_core::*` crate API (`#![forbid(unsafe_code)]`, optional `parallel` feature) | `cargo add rtgeomdl-core` |

---

## Universal Input & Output Contracts

- **Core FFI (`rtgeomdl`):** All NumPy array inputs must be **C-contiguous `np.float64`**. Preallocated `out=` buffers must be writeable, C-contiguous `np.float64`, and match the exact output shape.
- **Scale-invariant defaults (`v0.3.0`):** Geometric tolerances (`tol=None`, `point_tol=None`, `corner_tol=None`) derive scale-relative tolerances automatically from the geometry's convex-hull AABB.
- **Exceptions:** Every domain error inherits from `rtgeomdl.NurbsError`, which subclasses `ValueError` (`DomainError`, `SingularSystemError`, `ConvergenceError`, `UnsupportedRationalError`). See [Core Concepts & Contracts](../concepts.md) for details.
