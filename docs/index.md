# rtgeomdl

**Real-time pure Rust NURBS math kernel and rational fitting library with zero-copy Python/NumPy bindings.**

> Independent clean-room Rust implementation inspired by `geomdl` and *The NURBS Book* (Piegl & Tiller, 2nd Ed.). Not affiliated with or endorsed by the original `geomdl` authors.

## Four Core Verbs

1. **Evaluate:** SIMD-accelerated (`pulp` ARM64 NEON / x86_64 AVX2+FMA) curve & tensor-product surface evaluation, arbitrary-order derivatives, curvature, arc-length resampling, and uniform/adaptive untrimmed tessellation (`TriangleMesh`).
2. **Project:** Top-K AABB + safeguarded Newton foot-point projection onto curves and surfaces (`project_point`, `project_points_batch`).
3. **Fit:** Global/local B-spline interpolation & approximation (`A9.1`–`A9.12`) plus joint nonlinear **rational NURBS fitting** (VarPro / banded Levenberg–Marquardt + Schur ODR & conic fitting).
4. **Interoperate:** Sparse CSR `basis_matrix` export (direct SciPy / future PyTorch & JAX bridge), `scipy.interpolate` `BSpline`/`NdBSpline` converters, `rtgeomdl.compat` (`geomdl` API + JSON exchange), and thin `trimesh`/`PyVista`/`meshio` adapters.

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
