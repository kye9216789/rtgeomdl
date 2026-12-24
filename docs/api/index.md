# API Reference

This reference follows the source tree. Generated signatures come from `python/rtgeomdl/_core.pyi` and the Python modules via `mkdocstrings[python]`. When reproducing a result from a development build, record the Git commit alongside the package version.

For the pure-Rust crate API, see [docs.rs/rtgeomdl-core](https://docs.rs/rtgeomdl-core). For a compact machine-readable index, see [`llms.txt`](../llms.txt).

---

## Modules

Run these commands from the 0.4.1 checkout with Python 3.12 and Rust.
For the published package, replace `.` with `rtgeomdl` and retain the selected extras.

| Module | Summary | Install Command |
| :--- | :--- | :--- |
| [Core Engine (`rtgeomdl`)](core.md) | `NurbsCurve`, `NurbsSurface`, `TriangleMesh`, fitting/projection result types, analytic VJP/JVP kernels, LSQ plans, and exceptions | `python -m pip install .` |
| [PyTorch Bridge (`rtgeomdl.torch`)](torch.md) | Tier 1 GPU/MPS layers (`NurbsCurveLayer`, `NurbsSurfaceLayer`, `basis_matrix_torch_csr`) and Tier 2 dynamic eval, projection, and LSQ autograd ops | `python -m pip install ".[torch]"` |
| [Batched Optimization (`rtgeomdl.optim`)](optim.md) | Trajectory bounds, L-BFGS, and constrained optimization with per-row diagnostics | `python -m pip install ".[torch]"` |
| [JAX Bridge (`rtgeomdl.jax`)](jax.md) | Tier 1 pure-JAX evaluators (`make_curve_eval_fn`, `make_surface_eval_fn`, `basis_matrix_jax_bcoo`) and Tier 2 `pure_callback`/`custom_vjp` ops | `python -m pip install ".[jax]"` *(Linux GPU: `jax-cuda12` / `jax-cuda13`)* |
| [SciPy Interop & Mesh Adapters](interop.md) | Sparse CSR `basis_matrix` helpers, bidirectional `BSpline`/`NdBSpline` converters, and `to_trimesh` / `to_meshio` / `to_pyvista` | `python -m pip install ".[scipy,mesh]"` *(+ `pyvista` separately)* |
| [`geomdl` Compatibility (`rtgeomdl.compat`)](compat.md) | Drop-in `BSpline`, `NURBS`, `fitting`, `operations`, `knotvector`, `helpers`, and `exchange` JSON layer | `python -m pip install .` |

---

## Global Contracts

- **Python & Platforms (`v0.4.1` source):** `requires-python = ">=3.12,<3.13"`; pre-built `cp312` wheels target Linux (`x86_64`, `aarch64`) and macOS (`arm64`, `x86_64`).
- **NumPy FFI (`rtgeomdl`):** For native floating-point buffers, use C-contiguous `np.float64` (`np.ascontiguousarray(arr, dtype=np.float64)`). Preallocated `out=` buffers must be writeable, C-contiguous `np.float64`, with exact output shape.
- **Tolerances:** Optional tolerance parameters (`tol=None`, `point_tol=None`, `corner_tol=None`) compute geometry-relative tolerances from the convex-hull AABB.
- **Exceptions:** All domain errors inherit from `rtgeomdl.NurbsError`, which subclasses `ValueError` (`DomainError`, `SingularSystemError`, `ConvergenceError`, `UnsupportedRationalError`).
