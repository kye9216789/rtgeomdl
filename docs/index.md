# rtgeomdl

**Real-time, differentiable pure-Rust NURBS math kernel and rational fitting library with zero-copy Python/NumPy, PyTorch, and JAX bindings.**

> Independent clean-room Rust implementation inspired by `geomdl` and *The NURBS Book* (Piegl & Tiller, 2nd Ed.). Not affiliated with or endorsed by the original `geomdl` authors.

---

## Installation

=== "Python"

    ```bash
    pip install rtgeomdl
    ```

    Install optional extras only for the integrations you use:

    ```bash
    # Differentiable NURBS for PyTorch (>= 2.2)
    pip install "rtgeomdl[torch]"

    # Differentiable NURBS for JAX (>= 0.4.25)
    pip install "rtgeomdl[jax]"

    # SciPy BSpline/NdBSpline converters and scipy.sparse.csr_matrix output
    pip install "rtgeomdl[scipy]"

    # Mesh export adapters (installs trimesh and meshio)
    pip install "rtgeomdl[mesh]"

    # Combine extras as needed
    pip install "rtgeomdl[torch,scipy,mesh]"
    ```

    !!! tip "PyVista installation"
        `pyvista` is not included in `rtgeomdl[mesh]`. If you call `rtgeomdl.to_pyvista`, install it separately with `pip install pyvista`.

=== "Rust (`rtgeomdl-core`)"

    ```bash
    cargo add rtgeomdl-core
    ```

    For single-threaded, `wasm32`, or embedded builds without Rayon, disable the default `parallel` feature:

    ```bash
    cargo add rtgeomdl-core --no-default-features
    ```

---

## Four Core Verbs

`rtgeomdl` is designed as a focused geometric math kernel rather than a monolithic B-Rep CAD application (see [`SCOPE.md`](https://github.com/kye9216789/rtgeomdl/blob/main/SCOPE.md)):

1. **Evaluate** — SIMD-accelerated (`pulp` ARM64 NEON / x86_64 AVX2+FMA) curve and tensor-product surface evaluation, arbitrary-order rational derivatives, curvature, arc-length resampling, sparse CSR basis matrices, and crack-free uniform/adaptive untrimmed tessellation (`TriangleMesh`).
2. **Project** — Convex-hull AABB pruning + safeguarded Newton foot-point projection onto curves and surfaces (`project_point`, `project_points_batch`) across arbitrary spatial scales.
3. **Fit** — Global/local B-spline interpolation and approximation (`A9.1`–`A9.12`) plus joint nonlinear **rational NURBS fitting** (VarPro / banded Levenberg–Marquardt + Schur ODR and conic arc fitting).
4. **Differentiate (`v0.3.0`)** — Pure-Rust analytic VJP/JVP for curve & surface evaluation/derivatives, Envelope-theorem & 4-state KKT-IFT projection gradients, and differentiable linear LSQ plans, with optional GPU/MPS/JIT-native **`rtgeomdl.torch`** and **`rtgeomdl.jax`** bridges.

---

## 5-Minute Quickstart

=== "Evaluate & Fit (Python)"

    ```python
    import numpy as np
    import rtgeomdl as rg

    theta = np.linspace(0.0, np.pi, 1000, dtype=np.float64)
    scan = np.ascontiguousarray(
        np.column_stack([2.0 * np.cos(theta), np.sin(theta)]),
        dtype=np.float64,
    )

    fit = rg.fit_rational_curve(
        scan, degree=2, num_ctrlpts=9, strategy="auto", reparam="schur_odr"
    )
    u = np.linspace(0.0, 1.0, 2000, dtype=np.float64)
    pts = fit.curve.eval_batch(u)

    # Sparse CSR rational basis matrix (requires rtgeomdl[scipy], or pass as_csr_tuple=True)
    B = rg.basis_matrix(fit.curve, u, rational=True)
    assert np.allclose(B @ fit.curve.ctrlpts, pts)
    ```

=== "Differentiate (PyTorch)"

    ```python
    import numpy as np
    import torch
    import torch.nn.functional as F
    from rtgeomdl.torch import NurbsCurveLayer, project_curve_distance

    knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    layer = NurbsCurveLayer(knots, degree=2, params=np.linspace(0.0, 1.0, 64))

    ctrlpts = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=torch.float64, requires_grad=True)
    raw_weights = torch.tensor([0.0, -0.5, 0.0], dtype=torch.float64, requires_grad=True)
    weights = F.softplus(raw_weights) + 0.1  # guarantees strictly positive weights

    pts = layer(ctrlpts, weights)  # Tier 1: GPU/MPS-native, 1st & 2nd-order AD
    targets = torch.tensor([[0.4, 0.5], [1.3, 0.8]], dtype=torch.float64)
    loss = project_curve_distance(targets, ctrlpts, knots, degree=2, weights=weights, squared=True).mean()
    loss.backward()
    ```

=== "Differentiate (JAX)"

    ```python
    import jax
    import jax.numpy as jnp
    import numpy as np
    from rtgeomdl import jax as rtj

    jax.config.update("jax_enable_x64", True)

    knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    eval_fn = jax.jit(rtj.make_curve_eval_fn(knots, degree=2, params=np.linspace(0.0, 1.0, 64)))

    ctrlpts = jnp.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=jnp.float64)
    weights = jnp.array([1.0, np.sqrt(0.5), 1.0], dtype=jnp.float64)

    grad_p, grad_w = jax.grad(lambda p, w: jnp.sum(eval_fn(p, w) ** 2), argnums=(0, 1))(ctrlpts, weights)
    ```

=== "Pure Rust (`rtgeomdl-core`)"

    ```rust
    use std::f64::consts::FRAC_1_SQRT_2;
    use rtgeomdl_core::NurbsCurve;

    fn main() -> Result<(), rtgeomdl_core::NurbsError> {
        let curve = NurbsCurve::from_points(
            2,
            &[[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            Some(vec![1.0, FRAC_1_SQRT_2, 1.0]),
        )?;
        let params: Vec<f64> = (0..1_000).map(|i| i as f64 / 999.0).collect();
        let pts = curve.eval_batch(&params)?;
        assert_eq!(pts.len(), 2_000);
        Ok(())
    }
    ```

---

## Architecture Overview

```mermaid
flowchart LR
    ML["Optional ML Bridges\nrtgeomdl.torch · rtgeomdl.jax"]
    Py["Python / NumPy\nC-contiguous float64"]
    Wrap["python/rtgeomdl\nAPI · interop · adapters · compat"]
    FFI["crates/rtgeomdl-py\nPyO3 + rust-numpy (gil_used = false)"]
    Core["crates/rtgeomdl-core\nforbid(unsafe_code) · diff · faer · pulp SIMD · optional Rayon"]

    ML --> Wrap
    Py --> Wrap --> FFI --> Core
```

---

## Guide Map

| Goal | Where to Go |
| :--- | :--- |
| Understand knots, homogeneous weights, C-contiguous `float64`/`out=` contracts, and exceptions | [Core Concepts & Contracts](concepts.md) |
| Differentiate NURBS curves/surfaces, projection distances, or LSQ fitting in PyTorch, JAX, or NumPy | [Differentiable NURBS (`v0.3.0`)](differentiable.md) |
| Switch an existing `geomdl` codebase with `rtgeomdl.compat` | [Migrating from `geomdl`](migration-geomdl.md) |
| Convert between `scipy.interpolate.BSpline`/`NdBSpline` and build sparse CSR basis matrices | [Upgrading from SciPy](migration-scipy.md) |
| Run CNC toolpath, 1 kHz robotics projection, and tessellation + mesh export pipelines | [Showcases & Mesh Adapters](showcases.md) |
| Fix common errors (`C-contiguous`, `weights <= 0`, MPS CSR, JAX `x32`, `arc_length` args) | [Troubleshooting & FAQ](troubleshooting.md) |
| Give an AI coding agent exact signatures, contracts, and gotchas | [`llms.txt`](llms.txt) |

---

## Rust Core Guarantees (`rtgeomdl-core`)

- `#![forbid(unsafe_code)]` enforced across the entire core crate.
- Optional `parallel` Cargo feature (`default = ["parallel"]`): disable with `--no-default-features` for single-threaded, `wasm32`, or embedded targets.
- Curated flat public facade (`rtgeomdl_core::*`) guarded by snapshot tests, `cargo-deny`, and nightly `cargo-fuzz` targets.
