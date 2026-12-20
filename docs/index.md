# rtgeomdl

**Real-time pure Rust NURBS math kernel and rational fitting library with zero-copy Python/NumPy bindings.**

> Independent clean-room Rust implementation inspired by `geomdl` and *The NURBS Book* (Piegl & Tiller, 2nd Ed.). Not affiliated with or endorsed by the original `geomdl` authors.

## Installation

### Python

```bash
pip install rtgeomdl
```

Install optional extras only for the integrations you use:

```bash
# SciPy BSpline/NdBSpline converters and scipy.sparse.csr_matrix output
pip install "rtgeomdl[scipy]"

# Mesh export adapters (installs trimesh and meshio)
pip install "rtgeomdl[mesh]"

# Both optional extras
pip install "rtgeomdl[scipy,mesh]"
```

> Note: `pyvista` is not included in the `[mesh]` extra. If you use `rtgeomdl.to_pyvista`, install it separately with `pip install pyvista`.

### Rust (`rtgeomdl-core`)

```bash
cargo add rtgeomdl-core
```

For single-threaded, `wasm32`, or embedded builds without Rayon, disable the default `parallel` feature:

```bash
cargo add rtgeomdl-core --no-default-features
```

## Four Core Verbs

1. **Evaluate:** SIMD-accelerated (`pulp` ARM64 NEON / x86_64 AVX2+FMA) curve & tensor-product surface evaluation, arbitrary-order derivatives, curvature, arc-length resampling, sparse CSR basis matrices, and uniform/adaptive untrimmed tessellation (`TriangleMesh`).
2. **Project:** Top-K AABB + safeguarded Newton foot-point projection onto curves and surfaces (`project_point`, `project_points_batch`).
3. **Fit:** Global/local B-spline interpolation & approximation (`A9.1`–`A9.12`) plus joint nonlinear **rational NURBS fitting** (VarPro / banded Levenberg–Marquardt + Schur ODR & conic fitting).
4. **Differentiate** *(planned for v0.3)*: Exact analytic sensitivities (VJP/JVP, envelope-theorem distance gradients, and differentiable linear LSQ layers) with thin optional bridges to PyTorch and JAX — building on `v0.2.0`'s sparse CSR `basis_matrix` foundation.

## Ecosystem Interoperability

Alongside the core verbs, `rtgeomdl` connects cleanly to existing Python scientific and geometry ecosystems:

- **Sparse CSR Basis & SciPy Bridge:** `basis_matrix`, `knot_basis_matrix`, `surface_basis_matrices`, `surface_basis_matrix` (returning `scipy.sparse.csr_matrix` or raw zero-dependency CSR tuples via `as_csr_tuple=True`), plus bidirectional `BSpline`/`NdBSpline` converters — see [Upgrading from SciPy](migration-scipy.md).
- **`geomdl` Migration Layer (`rtgeomdl.compat`):** Drop-in compatibility for common `geomdl` curves, surfaces, fitting, operations, knot vectors, helpers, and JSON exchange — see [Migrating from geomdl](migration-geomdl.md).
- **Untrimmed Tessellation & Mesh Adapters:** Crack-free adaptive/uniform surface tessellation (`TriangleMesh`) with lazy-import `to_trimesh`, `to_pyvista`, and `to_meshio` adapters — see [Showcases & Mesh Adapters](showcases.md).

## Quickstart

```python
import numpy as np
import rtgeomdl as rg

theta = np.linspace(0.0, np.pi, 1000, dtype=np.float64)
scan = np.ascontiguousarray(np.column_stack([2.0 * np.cos(theta), np.sin(theta)]))

fit = rg.fit_rational_curve(scan, degree=2, num_ctrlpts=9, strategy="auto", reparam="schur_odr")
u = np.linspace(0.0, 1.0, 2000, dtype=np.float64)
pts = fit.curve.eval_batch(u)
B = rg.basis_matrix(fit.curve, u, rational=True)
assert np.allclose(B @ fit.curve.ctrlpts, pts)
```

## Rust Core (`rtgeomdl-core`)

- `#![forbid(unsafe_code)]` across the entire core crate.
- Optional `parallel` Cargo feature (`default = ["parallel"]`): disable with `--no-default-features` for single-threaded or WASM/embedded builds.
- Curated flat public facade (`rtgeomdl_core::*`) guarded by snapshot tests and `cargo-deny`.
