# rtgeomdl

Pure-Rust NURBS curve and tensor-product surface engine with Python/NumPy bindings and optional PyTorch and JAX differentiation bridges.

> Independent clean-room Rust implementation inspired by `geomdl` and *The NURBS Book* (Piegl & Tiller, 2nd Ed.). Not affiliated with or endorsed by the `geomdl` authors.

---

## Installation

From the repository root with standard CPython 3.10–3.13 and Rust installed, run `python -m pip install .` or
`python -m pip install ".[torch]"` for optimization. For Rust, point a local
path dependency at `crates/rtgeomdl-core`. The registry commands below
install the latest compatible release.

### WebAssembly for JavaScript and TypeScript (0.6.0)

The CPU-only `rtgeomdl-wasm` bundle includes surface fitting. Fit a rectangular sample grid with `approximateSurface` using `method`, `pinEndpoints` and `smoothingLambda`. `WasmNurbsSurface` evaluates derivatives and curvature in batches and on grids. Download `rtgeomdl-wasm-v0.6.0.tar.gz` and `SHA256SUMS.txt` from the [GitHub release](https://github.com/kye9216789/rtgeomdl/releases/tag/v0.6.0).
Verify the archive and extract it in an empty directory.

```bash
grep '  rtgeomdl-wasm-v0.6.0.tar.gz$' SHA256SUMS.txt | shasum -a 256 -c -
tar -xzf rtgeomdl-wasm-v0.6.0.tar.gz
```

Serve the extracted files over HTTP for browsers. In a module, use
`import init from "./web/rtgeomdl_wasm.js"` and call `await init()` once.
In Node.js, `require("./node/rtgeomdl_wasm.js")` initializes synchronously.
Keep the adjacent WASM binaries and TypeScript declarations with the wrappers.
The isolated crate builds without core default features and ships separately from PyPI and crates.io.

### New in 0.5.4

The standalone Rust crate `rtgeomdl-basis` provides B-spline knots, span search, basis functions, derivatives and sparse matrices. It has zero external dependencies by default (`default = []`), forbids unsafe code (`#![forbid(unsafe_code)]`) and supports CPU execution on `wasm32-unknown-unknown`. Enable `exact-recovery` for exact arithmetic when derivative overflow is uncertain. `rtgeomdl-core` enables this feature and preserves all 175 public API entries.

### New in 0.5.0

- [GPU execution](differentiable.md) for eligible PyTorch dynamic curve and surface evaluation and curve projection on CUDA, plus surface projection and cached batched fixed-plan LSQ on CUDA and Apple MPS. JAX supports eligible operations with `JAX_PLATFORMS=cuda`. PyTorch supports `torch.compile(fullgraph=True)` on fixed layers, cached fixed-plan LSQ and selected bounds helpers.
- [Reusable `BatchedALMSession` and fused `ConvexHullBounds`](api/optim.md) (`violations_and_energy`, `warm_buffers`) with warmed CUDA Graph replay (`8.3×–12.4×` speedup over eager replay on RTX 4090).
- Stabilized FP32 rational curve/surface weight VJPs, deterministic MPS surface projection backward, and updated minimum floors (`torch>=2.4`, `jax>=0.4.38`).

### Published packages

=== "Python"

    !!! note "Python and platforms"
        The next release targets standard CPython 3.10–3.13 (`>=3.10,<3.14`). Its `cp310-abi3` wheels cover Linux including WSL2 (`x86_64`, `aarch64`, `manylinux_2_28`, `musllinux_1_2`) and macOS (`arm64`, `x86_64`). Windows and free-threaded builds are outside the prebuilt wheel targets.

    ```bash
    pip install rtgeomdl
    ```

    With uv, use `uv pip install rtgeomdl` in a virtual environment or add it to your project.

    ```bash
    uv add rtgeomdl
    ```

    The `[jax]` extra requires `scipy>=1.13`. Core and `[torch]` do not require SciPy. On Linux, `[jax-cuda12]` supports Python 3.10+ and `[jax-cuda13]` requires Python 3.11+. Selecting `[jax-cuda13]` on Python 3.10 installs no extra dependencies.

    ```bash
    pip install "rtgeomdl[torch]"        # PyTorch >= 2.4 (CPU, CUDA, Apple MPS)
    pip install "rtgeomdl[jax]"          # JAX >= 0.4.38 (CPU; installs CPU-only jaxlib on Linux)
    pip install "rtgeomdl[jax-cuda12]"   # JAX >= 0.4.38 with NVIDIA CUDA 12 on Linux
    pip install "rtgeomdl[jax-cuda13]"   # JAX >= 0.8.0 with NVIDIA CUDA 13 on Linux
    pip install "rtgeomdl[scipy]"        # SciPy >= 1.13 BSpline/NdBSpline converters & CSR matrices
    pip install "rtgeomdl[mesh]"         # trimesh >= 4.0 and meshio >= 5.3
    pip install "rtgeomdl[docs]"         # MkDocs Material and mkdocstrings[python]
    ```

    `pyvista` is not included in `rtgeomdl[mesh]`. Install it separately with `pip install pyvista` to use `rtgeomdl.to_pyvista`.

=== "Rust (`rtgeomdl-core`)"

    ```bash
    cargo add rtgeomdl-core
    ```

    Disable the default `parallel` (Rayon) and `diff` (analytic VJP/JVP & LSQ differentiation) features for single-threaded, geometry-only, `wasm32`, or embedded targets (or enable either feature individually):

    ```bash
    cargo add rtgeomdl-core --no-default-features
    cargo add rtgeomdl-core --no-default-features --features diff
    ```

---

## Core Operations

`rtgeomdl` implements four core operations (explicit non-goals are listed in [`SCOPE.md`](https://github.com/kye9216789/rtgeomdl/blob/main/SCOPE.md)):

1. **Evaluate** — SIMD-accelerated (`pulp` ARM64 NEON / x86_64 AVX2+FMA) curve and tensor-product surface evaluation, arbitrary-order rational derivatives, curvature, arc-length resampling, sparse CSR basis matrices, and untrimmed surface tessellation (`TriangleMesh`).
2. **Project** — Convex-hull AABB pruning + safeguarded Newton closest-point projection onto curves and surfaces (`project_point`, `project_points_batch`).
3. **Fit** — Global/local B-spline interpolation and approximation (`A9.1`–`A9.12`) plus joint nonlinear rational NURBS fitting (VarPro / banded Levenberg–Marquardt + Schur ODR and conic arc fitting).
4. **Differentiate** — Pure-Rust analytic VJP/JVP for evaluation and derivatives, Envelope-theorem and 4-state KKT-IFT projection gradients, exact implicit differentiable linear LSQ fitting, and optional PyTorch (`rtgeomdl.torch`) and JAX (`rtgeomdl.jax`) bridges.

---

## Quickstart

=== "Evaluate & Fit (NumPy)"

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
    weights = F.softplus(raw_weights) + 1e-4

    pts = layer(ctrlpts, weights)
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

=== "Rust (`rtgeomdl-core`)"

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

        let params: Vec<f64> = (0..10_000).map(|i| i as f64 / 9_999.0).collect();
        let flat_pts = curve.eval_batch(&params)?;
        assert_eq!(flat_pts.len(), 20_000);
        Ok(())
    }
    ```

---

## Which Module Should I Use?

| Task | Module / Entry Point |
| :--- | :--- |
| Fast NumPy curve/surface evaluation, fitting, projection, tessellation | `import rtgeomdl as rg` ([Core API](api/core.md)) |
| PyTorch training, GPU/MPS layers, 2nd-order AD, CUDA Graphs | `from rtgeomdl.torch import NurbsCurveLayer, NurbsSurfaceLayer` ([PyTorch API](api/torch.md)) |
| PyTorch dynamic `u`/`v` evaluation, point-to-NURBS distance, differentiable LSQ | `rtgeomdl.torch` Tier 2 ops ([PyTorch API](api/torch.md)) |
| JAX `jit`/`vmap`/`grad` NURBS evaluation, projection, differentiable LSQ | `from rtgeomdl import jax as rtj` ([JAX API](api/jax.md)) |
| Sparse CSR basis matrices and SciPy `BSpline`/`NdBSpline` conversion | `rtgeomdl` interop functions ([Interop API](api/interop.md)) |
| Porting existing `geomdl` scripts | `from rtgeomdl.compat import NURBS, BSpline, fitting, operations` ([Compat API](api/compat.md)) |

---

## Documentation Map

| Section | Page | Summary |
| :--- | :--- | :--- |
| **User Guide** | [Core Concepts & Contracts](concepts.md) | Knots, homogeneous weights, C-contiguous `float64` & `out=` rules, tolerances, exception hierarchy |
| **User Guide** | [Differentiable NURBS](differentiable.md) | Tier 1/2 compatibility matrix, `block_basis`, `persistent=False` checkpoints, `autocast`/`out_dtype`, `validate_weights`, math, tutorials |
| **User Guide** | [Showcases & Mesh Adapters](showcases.md) | CNC feedrate, 1 kHz robotics projection, `TriangleMesh` + `trimesh`/`meshio`/`pyvista` |
| **User Guide** | [Migrating from `geomdl`](migration-geomdl.md) | `rtgeomdl.compat` parity matrix, unsupported scope, `.to_rtgeomdl()` |
| **User Guide** | [Upgrading from SciPy](migration-scipy.md) | Bidirectional `BSpline`/`NdBSpline` converters and sparse CSR rational/derivative basis matrices |
| **User Guide** | [Troubleshooting & FAQ](troubleshooting.md) | Direct fixes for installation, FFI layout, checkpoints, `fp16`/`autocast`, `validate_weights`, MPS, JAX, and `arc_length` |
| **API Reference** | [API Overview](api/index.md) | NumPy-style parameter/return/raises documentation paired with live `mkdocstrings` signatures |
| **Benchmarks** | [Benchmarks](benchmarks.md) | Measured RTX 4090 CUDA + macOS Apple M1 Pro CPU/MPS/JAX results and 4 robotics path-planning workloads |
| **AI Reference** | [`llms.txt`](llms.txt) | Compact API signatures, shape/dtype contracts, gotchas, and runnable recipes |
