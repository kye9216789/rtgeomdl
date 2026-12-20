<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/kye9216789/rtgeomdl/main/assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/kye9216789/rtgeomdl/main/assets/logo-light.svg">
  <img alt="RTGEOMDL — Real-time pure Rust NURBS engine" src="https://raw.githubusercontent.com/kye9216789/rtgeomdl/main/assets/logo-light.svg" width="820">
</picture>

<p>
  <strong>Real-time, differentiable NURBS math kernel and rational fitting library for Python &amp; Rust — powered by a pure Rust core.</strong>
</p>

<p>
  <a href="https://github.com/kye9216789/rtgeomdl/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/kye9216789/rtgeomdl/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://kye9216789.github.io/rtgeomdl/"><img alt="Docs" src="https://img.shields.io/badge/docs-mkdocs-111827?style=flat-square&labelColor=1f2937"></a>
  <a href="https://pypi.org/project/rtgeomdl/"><img alt="PyPI" src="https://img.shields.io/pypi/v/rtgeomdl?style=flat-square&labelColor=1f2937"></a>
  <a href="https://crates.io/crates/rtgeomdl-core"><img alt="crates.io" src="https://img.shields.io/crates/v/rtgeomdl-core?style=flat-square&labelColor=1f2937"></a>
  <a href="https://docs.rs/rtgeomdl-core"><img alt="docs.rs" src="https://img.shields.io/docsrs/rtgeomdl-core?style=flat-square&labelColor=1f2937"></a>
  <a href="https://github.com/kye9216789/rtgeomdl/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-111827?style=flat-square&labelColor=1f2937"></a>
</p>

<p>
  <img alt="Rust 1.86+" src="https://img.shields.io/badge/rust-1.86%2B-111827?style=flat-square&labelColor=1f2937">
  <img alt="Python 3.10+ | 3.14t" src="https://img.shields.io/badge/python-3.10%2B%20%7C%203.14t-111827?style=flat-square&labelColor=1f2937">
  <img alt="forbid(unsafe_code)" src="https://img.shields.io/badge/core-forbid(unsafe__code)-111827?style=flat-square&labelColor=1f2937">
  <img alt="Linear Algebra: faer" src="https://img.shields.io/badge/linalg-faer%20(pure%20rust)-111827?style=flat-square&labelColor=1f2937">
</p>

<p>
  <a href="https://kye9216789.github.io/rtgeomdl/">Docs</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#why-rtgeomdl">Why rtgeomdl</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#fair-benchmark-highlights">Benchmarks</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#under-the-hood">Under the Hood</a> ·
  <a href="#roadmap">Roadmap</a> ·
  <a href="https://kye9216789.github.io/rtgeomdl/llms.txt">llms.txt</a> ·
  <a href="https://github.com/kye9216789/rtgeomdl/blob/main/CHANGELOG.md">Changelog</a>
</p>

</div>

---

> [!NOTE]
> Inspired by `geomdl`. This is an independent clean-room Rust reimplementation and is not affiliated with or endorsed by the original `geomdl` authors.

`rtgeomdl` is a pure-Rust NURBS curve and tensor-product surface math kernel with zero-copy Python (`PyO3` + `rust-numpy`) bindings and optional **differentiable PyTorch & JAX bridges** (`v0.3.0`). Built around four core verbs — **Evaluate, Project, Fit, Differentiate** — it eliminates pure-Python bottlenecks, brings real-time **rational NURBS fitting** and **exact analytic gradients** missing from `scipy.interpolate` and `geomdl`, and ships with zero external BLAS/LAPACK dependencies and full *The NURBS Book* (Piegl & Tiller, 2nd Ed.) algorithm coverage.

---

## Installation

### Python

```bash
pip install rtgeomdl
```

Install optional extras only for the integrations you need (core users pay zero extra dependency or wheel overhead):

```bash
# Differentiable NURBS for PyTorch (GPU/MPS-native Tier 1 + analytic VJP Tier 2)
pip install "rtgeomdl[torch]"

# Differentiable NURBS for JAX (jit/vmap/2nd-order AD Tier 1 + pure_callback/custom_vjp Tier 2)
pip install "rtgeomdl[jax]"

# SciPy BSpline/NdBSpline converters and scipy.sparse.csr_matrix output
pip install "rtgeomdl[scipy]"

# Mesh export adapters (installs trimesh and meshio)
pip install "rtgeomdl[mesh]"

# Combine extras as needed
pip install "rtgeomdl[torch,scipy,mesh]"
```

> [!TIP]
> `pyvista` is not included in `rtgeomdl[mesh]`. If you use `to_pyvista`, install it separately with `pip install pyvista`.

### Rust (`rtgeomdl-core`)

```bash
cargo add rtgeomdl-core
```

For single-threaded, `wasm32`, or embedded builds without Rayon, disable the default `parallel` feature:

```bash
cargo add rtgeomdl-core --no-default-features
```

---

## Documentation & Guides

- **Documentation Site:** [kye9216789.github.io/rtgeomdl](https://kye9216789.github.io/rtgeomdl/)
- **Core Concepts & Contracts:** [Core Concepts](https://kye9216789.github.io/rtgeomdl/concepts/) — knot multiplicity, homogeneous weights, zero-copy `float64`/`out=` contracts, and exception hierarchy
- **Differentiable NURBS (`v0.3.0`):** [Differentiable NURBS Guide](https://kye9216789.github.io/rtgeomdl/differentiable/) — decision matrix, math, and end-to-end PyTorch, JAX, and pure-NumPy tutorials
- **Migration & Showcases:** [Migrating from `geomdl`](https://kye9216789.github.io/rtgeomdl/migration-geomdl/) · [Upgrading from `scipy.interpolate`](https://kye9216789.github.io/rtgeomdl/migration-scipy/) · [Showcases & Mesh Adapters](https://kye9216789.github.io/rtgeomdl/showcases/) · [Troubleshooting & FAQ](https://kye9216789.github.io/rtgeomdl/troubleshooting/)
- **For AI Coding Agents:** [`llms.txt`](https://kye9216789.github.io/rtgeomdl/llms.txt) — concise signatures, shape/dtype contracts, gotchas, and copy-paste recipes
- **Governance & Releases:** [`SCOPE.md`](https://github.com/kye9216789/rtgeomdl/blob/main/SCOPE.md) · [`CHANGELOG.md`](https://github.com/kye9216789/rtgeomdl/blob/main/CHANGELOG.md) · [`CONTRIBUTING.md`](https://github.com/kye9216789/rtgeomdl/blob/main/CONTRIBUTING.md)

---

## Why `rtgeomdl`?

Most geometry pipelines are forced to choose between slow pure-Python NURBS libraries, non-rational spline wrappers, or polygonal mesh approximations when optimizing shapes with gradients. `rtgeomdl` unifies exact rational CAD geometry, real-time projection/fitting, and differentiable optimization in one zero-`unsafe` Rust core:

| Capability | `rtgeomdl` | `geomdl` | `scipy.interpolate` |
| :--- | :---: | :---: | :---: |
| **Core Engine** | Pure Rust (`rtgeomdl-core`, `pulp` SIMD) | Pure Python | Fortran / C (`FITPACK`) |
| **Rational NURBS Curves & Surfaces** | Yes *(full Ch. 1–12)* | Yes | No *(non-rational B-splines only)* |
| **Rational NURBS Fitting** | Yes *(VarPro / LM + Schur ODR + Conics)* | Limited | No |
| **Differentiable NURBS (PyTorch & JAX)** | Yes *(GPU/MPS/JIT Tier 1 + Analytic VJP/IFT/LSQ Tier 2)* | No | No |
| **Sparse CSR Basis & SciPy Bridge** | Yes *(rational & deriv CSR, `BSpline`/`NdBSpline`)* | No | Partial *(non-rational `design_matrix`)* |
| **CAD Surface Construction & Modification** | Yes *(Revolved, Loft, Sweep, Gordon, Coons, Ch. 11)* | Partial | No |
| **Untrimmed Tessellation & Mesh Adapters** | Yes *(`TriangleMesh`, `trimesh`/`PyVista`/`meshio`)* | Built-in | No |
| **Zero-Copy NumPy (`f64`, `out=`) & `3.14t`** | Yes (`PyO3` + `rust-numpy`, `gil_used = false`) | No (`list[tuple]`) | Yes |
| **Multi-Threaded Batch & Grid Evaluation** | Yes *(optional `parallel` feature via `rayon`)* | No | No |
| **Pure-Rust Linear Algebra (No BLAS/LAPACK)** | Yes (`faer` + banded solvers) | N/A | No |
| **Memory Safety (`#![forbid(unsafe_code)]`)** | Enforced in core | N/A | No |
| **Numerical Verification** | `atol=1e-9` vs `geomdl` & `scipy` + fuzzing | Reference | Reference |

---

## Computed with `rtgeomdl`

Every curved glyph in the `RTGEOMDL` wordmark above and every curve and rational basis function below is evaluated directly through `rtgeomdl.NurbsCurve` and `rtgeomdl.basis_funs` via [`scripts/generate_assets.py`](https://github.com/kye9216789/rtgeomdl/blob/main/scripts/generate_assets.py).

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/kye9216789/rtgeomdl/main/assets/rational-weights-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/kye9216789/rtgeomdl/main/assets/rational-weights-light.svg">
  <img alt="Rational NURBS weight family and basis functions generated by rtgeomdl" src="https://raw.githubusercontent.com/kye9216789/rtgeomdl/main/assets/rational-weights-light.svg" width="840">
</picture>

</div>

---

## Quickstart

### Python (Zero-Copy NumPy)

```python
import math
import numpy as np
from rtgeomdl import NurbsCurve

# Exact 90-degree rational quadratic circular arc (radius = 1.0)
ctrlpts = np.array(
    [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
    dtype=np.float64,
)
weights = np.array([1.0, math.sqrt(2.0) / 2.0, 1.0], dtype=np.float64)
knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)

curve = NurbsCurve(degree=2, ctrlpts=ctrlpts, knots=knots, weights=weights)

# Zero-copy borrow on input, SIMD + Rayon evaluation, zero-copy transfer (or reuse via out=)
u = np.linspace(0.0, 1.0, 10_000, dtype=np.float64)
pts = curve.eval_batch(u)  # shape: (10000, 2), dtype: float64
```

### Rational NURBS Fitting

```python
import numpy as np
from rtgeomdl import fit_rational_curve

theta = np.linspace(0.0, np.pi / 2.0, 100, dtype=np.float64)
samples = np.ascontiguousarray(np.column_stack([np.cos(theta), np.sin(theta)]), dtype=np.float64)

result = fit_rational_curve(samples, degree=2, num_ctrlpts=3)
# result.curve holds optimized control points and weights
print(f"max_error={result.max_error:.2e}, weights={result.curve.weights}")
```

### Tensor-Product NURBS Surfaces & Tessellation

```python
import math
import numpy as np
from rtgeomdl import (
    NurbsCurve,
    generate_uniform_knots,
    interpolate_surface,
    make_revolved_surface,
)

# Exact 360-degree rational revolved surface from a 3D cubic profile curve
profile_pts = np.array(
    [[1.0, 0.0, 0.0], [1.4, 0.0, 0.8], [1.1, 0.0, 1.8], [0.9, 0.0, 3.0]],
    dtype=np.float64,
)
profile = NurbsCurve(3, profile_pts, generate_uniform_knots(3, len(profile_pts)))
surface = make_revolved_surface(
    profile,
    axis_origin=np.array([0.0, 0.0, 0.0], dtype=np.float64),
    axis_dir=np.array([0.0, 0.0, 1.0], dtype=np.float64),
    angle=2.0 * math.pi,
)

# Separable grid evaluation (128 × 128 = 16,384 points)
u = np.linspace(0.0, 1.0, 128, dtype=np.float64)
v = np.linspace(0.0, 1.0, 128, dtype=np.float64)
grid = surface.eval_grid(u, v)  # shape: (128, 128, 3), dtype: float64

# Global bicubic surface interpolation (A9.4)
fitted = interpolate_surface(grid, degree_u=3, degree_v=3, method="centripetal")

# Crack-free adaptive (or uniform) untrimmed tessellation -> TriangleMesh
mesh = surface.tessellate_adaptive(chord_tol=1e-2, max_depth=6)
# Optional adapters: to_trimesh(mesh), to_meshio(mesh), to_pyvista(mesh)
```

### Differentiable NURBS (`rtgeomdl.torch` & `rtgeomdl.jax`)

Install optional bridges with `pip install "rtgeomdl[torch]"` or `pip install "rtgeomdl[jax]"`:

```python
import numpy as np
import torch
from rtgeomdl.torch import NurbsCurveLayer, project_curve_distance

knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
layer = NurbsCurveLayer(knots, degree=2, params=np.linspace(0.0, 1.0, 64))

ctrlpts = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=torch.float64, requires_grad=True)
weights = torch.tensor([1.0, np.sqrt(0.5), 1.0], dtype=torch.float64, requires_grad=True)

# Tier 1: GPU / Apple Silicon MPS native, batched, 1st & 2nd-order autograd
pts = layer(ctrlpts, weights)  # shape: (64, 2)

# Tier 2: Analytic Envelope-theorem point-to-NURBS distance gradient
targets = torch.tensor([[0.4, 0.5], [1.3, 0.8]], dtype=torch.float64, requires_grad=True)
loss = project_curve_distance(targets, ctrlpts, knots, degree=2, weights=weights, squared=True).mean()
loss.backward()
```

A symmetric JAX API (`make_curve_eval_fn`, `make_surface_eval_fn`, `project_curve_distance`, `fit_curve_lsq`, etc.) lives in `rtgeomdl.jax`, and framework-free analytic VJP/JVP kernels live in `rtgeomdl` / `rtgeomdl_core`. See the [Differentiable NURBS Guide](https://kye9216789.github.io/rtgeomdl/differentiable/).

### Sparse CSR Basis Matrices & SciPy Interop

```python
import numpy as np
from scipy.interpolate import BSpline
import rtgeomdl as rg

t = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
c = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 2.0], [3.0, 0.0]], dtype=np.float64)
bspl = BSpline(t, c, k=2)

curve = rg.from_scipy_bspline(bspl)
u = np.linspace(0.0, 1.0, 64, dtype=np.float64)

# Returns scipy.sparse.csr_matrix (or pass as_csr_tuple=True with no SciPy dependency)
B = rg.basis_matrix(curve, u, order=0, rational=False)
assert np.allclose(B @ curve.ctrlpts, curve.eval_batch(u))

bspl_roundtrip = rg.to_scipy_bspline(curve)
```

### `geomdl` Migration Layer (`rtgeomdl.compat`)

```python
import math
from rtgeomdl.compat import NURBS, exchange

curve = NURBS.Curve()
curve.degree = 2
curve.ctrlpts = [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
curve.weights = [1.0, math.sqrt(2.0) / 2.0, 1.0]
curve.knotvector = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]

pt = curve.evaluate_single(0.5)
exchange.export_json(curve, "arc.json")
loaded = exchange.import_json("arc.json")
```

<details>
<summary><strong>Pure Rust (<code>rtgeomdl-core</code>, no Python dependency)</strong></summary>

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

</details>

---

## Fair Benchmark Highlights

Measured on Darwin arm64 (10-core) comparing **`rtgeomdl 0.1.0`** (audited baseline), `geomdl 5.5.1`, and `scipy 1.18.1` across **35 algorithms in 11 suites** using A/B interleaved steady-state rounds with built-in numerical parity verification (`max_err <= 1e-9` / `1e-14`; see [`benchmarks/README.md`](https://github.com/kye9216789/rtgeomdl/blob/main/benchmarks/README.md) for methodology, honest small-`N` crossovers, and full scaling plots).

> [!NOTE]
> The tables below preserve the audited `v0.1.0` A/B baseline measurements. Subsequent releases (`v0.1.2`–`v0.3.0`) added safe `pulp` SIMD (NEON/AVX2+FMA), SoA 4-lane/tiled kernels, `PreparedCurve`, zero-copy `out=` buffers (2×–20× end-to-end speedups over `v0.1.0`), and GPU/MPS/JIT-native differentiable layers — see [`CHANGELOG.md`](https://github.com/kye9216789/rtgeomdl/blob/main/CHANGELOG.md).

### Curves

| Benchmark | Scale | `rtgeomdl` (`v0.1.0`) | `geomdl` | `scipy` | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `eval_batch` 3D Rational `p=3` | `N=10K` | `201 µs` | `59 ms` *(293×)* | `419 µs` *(2.08×)* | Homogeneous lift + perspective div for SciPy |
| `eval_batch` 3D Rational `p=3` | `N=300K` | `1.7 ms` | — | `11 ms` *(6.88×)* | Rayon work-stealing across 10 cores |
| `eval_batch` 3D B-Spline `p=3` | `N=1K` | `34 µs` | `5.1 ms` *(152×)* | `35 µs` *(1.04×)* | Single-thread tie at small batch |
| `eval_batch` 3D B-Spline `p=3` | `N=300K` | `1.5 ms` | — | `8.6 ms` *(5.88×)* | Parallel batch speedup at CAD scale |
| `eval_ders_batch` 3D B-Spline `order=3` | `N=1K` | `144 µs` | `14 ms` *(94.8×)* | `130 µs` *(0.91×)* | SciPy slightly faster with precomputed `derivative(0..3)` |
| `eval_ders_batch` 3D B-Spline `order=3` | `N=100K` | `2.7 ms` | — | `8.3 ms` *(3.04×)* | Rayon pulls ahead at `N >= 3K` |
| `interpolate_curve` (`A9.1`) | `N=300` | `42 µs` | `438 ms` *(10,355×)* | `232 µs` *(5.49×)* | Includes parameterization & knot averaging |
| `interpolate_curve` (`A9.1`) | `N=30K` | `2.8 ms` | — | `4.0 ms` *(1.45×)* | Banded LU without dense fill-in |
| `approximate_curve` (`§9.4.1`) | `N=1K` | `146 µs` | `627 ms` *(4,312×)* | `638 µs` *(4.38×)* | Banded normal equations + Cholesky |
| `approximate_curve` (`§9.4.1`) | `N=100K` | `10 ms` | — | `103 ms` *(9.92×)* | Scales cleanly to 100K samples |
| `project_points_batch` (`§6.1`) | `N=10K` | `5.9 ms` | — | `677 ms` *(115×)* | AABB pruning + safeguarded Newton + Rayon |
| `fit_rational_curve` (Phase 7B) | `N=500` | `8.8 ms` | — | `150 ms` *(17.1×)* | vs `scipy.least_squares` analytic Jac (`max_err = 3.6e-14`) |
| `fit_rational_curve` (Phase 7B) | `N=10K` | `191 ms` | — | `>1.0 s` | VarPro / LM with banded solves |

### Tensor-Product Surfaces

| Benchmark | Scale | `rtgeomdl` (`v0.1.0`) | `geomdl` | `scipy` | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `eval_grid` 3D B-Spline `(3,3)` (`A3.5`) | `128×128` | `209 µs` | `205 ms` *(979×)* | `208 µs` *(0.99×)* | Tie vs separable `BSpline(axis=0/1)` at 16K pts |
| `eval_grid` 3D B-Spline `(3,3)` (`A3.5`) | `512×512` | `959 µs` | — | `1.6 ms` *(1.71×)* | 262K surface pts under 1 ms (`max_err = 2.2e-15`) |
| `eval_grid` 3D Rational `(3,3)` (`A4.3`) | `128×128` | `222 µs` | `234 ms` *(1,056×)* | `421 µs` *(1.90×)* | Separable SciPy homogeneous lift + div* |
| `eval_grid` 3D Rational `(3,3)` (`A4.3`) | `512×512` | `1.1 ms` | — | `4.2 ms` *(3.67×)* | 262K rational pts (`max_err = 2.7e-15`) |
| `eval_batch` 3D Rational scattered (`A4.3`) | `N=100K` | `1.6 ms` | — | `17 ms` *(10.3×)* | vs `scipy.NdBSpline` homog* (`767×` vs `geomdl` @ 30K) |
| `eval_ders_batch` 3D Rational `order=2` (`A4.4`) | `N=3K` | `596 µs` | `238 ms` *(399×)* | — | Verified `k + l <= 2` (`3.7 ms` @ `30K`) |
| `project_points_batch` Surface (`§6.1`) | `N=300` | `3.5 ms` | — | `252 ms` *(72.8×)* | vs warm-started `scipy.minimize(L-BFGS-B)` (`max_err = 2.5e-12`) |
| `refine_knots` U+V Rational (`A5.5`) | `64×64` | `230 µs` | `228 ms` *(990×)* | — | `128×128` control net refined in `754 µs` |
| `decompose_bezier` Surface (`A5.7`) | `32×32` | `323 µs` | `220 ms` *(680×)* | — | `64×64` (`3,721` patches) in `1.2 ms` |
| `interpolate_surface` (`A9.4`) | `64×64` | `204 µs` | `571 ms` *(2,801×)* | `632 µs` *(3.10×)* | End-to-end `A9.3` + banded LU vs separable SciPy |
| `interpolate_surface` (`A9.4`) | `256×256` | `2.6 ms` | — | `7.8 ms` *(3.02×)* | 65,536 grid pts interpolated (`max_err = 9.8e-15`) |
| `approximate_surface` (`A9.7`) | `96×96` | `454 µs` | `410 ms` *(903×)* | `814 µs` *(1.79×)* | Single banded factorization per axis vs separable SciPy |
| `approximate_surface` (`A9.7`) | `320×320` | `2.9 ms` | — | `5.6 ms` *(1.92×)* | 102,400 grid pts → `32×32` (`max_err = 1.5e-14`) |
| `loft_curves` (`§10.3`) | `1.5K` sec | `1.4 ms` | — | — | 1,500 3D cubic cross-sections skinned (`max_err = 5.5e-15`) |

---

## Architecture

`rtgeomdl` is organized as a Cargo workspace with strict separation between geometry kernels, Python FFI, and optional ML bridges:

```mermaid
flowchart LR
    ML["Optional ML Bridges\nrtgeomdl.torch · rtgeomdl.jax\n(Tier 1 GPU/MPS/JIT · Tier 2 AD)"]
    Py["Python / NumPy\n(C-contiguous float64)"]
    Wrap["python/rtgeomdl\n(API, interop, adapters, compat & .pyi)"]
    Bind["crates/rtgeomdl-py\n(PyO3 + rust-numpy · gil_used = false)"]
    Core["crates/rtgeomdl-core\n(Pure Rust · diff · faer · pulp SIMD · optional Rayon)"]

    ML --> Wrap
    Py --> Wrap --> Bind --> Core
```

| Path | Role |
| :--- | :--- |
| [`crates/rtgeomdl-core`](https://github.com/kye9216789/rtgeomdl/tree/main/crates/rtgeomdl-core) | Standalone pure-Rust NURBS math, fitting, and analytic differentiation (`diff`) engine (no Python dependency, `#![forbid(unsafe_code)]`, optional `parallel` feature). |
| [`crates/rtgeomdl-py`](https://github.com/kye9216789/rtgeomdl/tree/main/crates/rtgeomdl-py) | `PyO3` + `rust-numpy` extension module (`rtgeomdl._core`, `gil_used = false`) built with `maturin`. |
| [`python/rtgeomdl`](https://github.com/kye9216789/rtgeomdl/tree/main/python/rtgeomdl) | Python wrapper, type stubs (`.pyi`), optional `torch`/`jax` bridges, SciPy interop, mesh adapters, and `rtgeomdl.compat` `geomdl` migration layer. |
| [`docs/`](https://github.com/kye9216789/rtgeomdl/tree/main/docs) | MkDocs Material documentation source (concepts, differentiable guide, migration guides, showcases, troubleshooting, `llms.txt`). |
| [`examples/`](https://github.com/kye9216789/rtgeomdl/tree/main/examples) | CI-executed domain showcases (CNC NURBS toolpath feedrate scheduling and 1 kHz robotics projection). |
| [`tests/`](https://github.com/kye9216789/rtgeomdl/tree/main/tests) | Numerical verification suite (`atol=1e-9` vs `geomdl` & `scipy`), differentiable `gradcheck`/E2E DL training suite, golden snapshots, API lock, and FFI/concurrency torture tests. |
| [`fuzz/`](https://github.com/kye9216789/rtgeomdl/tree/main/fuzz) | Standalone `cargo-fuzz` targets (`fuzz_curve_ops`, `fuzz_surface_ops`, `fuzz_rational_fit`, `fuzz_diff`) run nightly in CI. |
| [`benchmarks/`](https://github.com/kye9216789/rtgeomdl/tree/main/benchmarks) | Reproducible A/B performance and numerical parity suite (`bench_geomdl.py`, `bench_scaling.py`) with 2D log-log SVG charts. |

---

## Under the Hood

- **Safe runtime SIMD (`pulp`) & SoA kernels**: Hot curve and surface loops use `pulp` runtime SIMD dispatch (ARM64 NEON / x86_64 AVX2+FMA) while keeping `#![forbid(unsafe_code)]`, paired with SoA 4-lane curve evaluation, tiled surface evaluation, and v-first sum-factorized `eval_grid`.
- **`PreparedCurve` & `OnceLock` caching**: Repeated curve evaluations reuse span-local Bernstein `PreparedCurve` representations (guarded by $O(1)$ curve-fingerprint validation) lazily initialized via `OnceLock` on Python `NurbsCurve`, while general Cox-de Boor evaluation (`p <= 16`) uses stack-allocated scratch buffers with zero per-point heap allocation.
- **Two-tier differentiable engine (`v0.3.0`)**: Tier 1 precomputes exact basis tables for zero-callback GPU/MPS/JIT evaluation with 1st- & 2nd-order AD (`torch.compile(fullgraph=True)`, `vmap`, `amp.autocast`, `jax.jit`/`lax.scan`); Tier 2 exposes pure-Rust analytic VJP/JVP, Envelope-theorem distance gradients, 4-state KKT-IFT projection gradients, and banded LU/Cholesky/`ThinQrPlan` differentiable LSQ solvers.
- **Zero-copy Python boundary & `out=` buffers**: Input arrays are borrowed directly as `&[f64]` slices via `PyReadonlyArray` (rejecting non-contiguous views explicitly), output buffers transfer ownership from Rust `Vec<f64>` into NumPy via `into_pyarray`, and `eval_batch` / `eval_ders_batch` / `eval_grid` accept preallocated `out=` buffers.
- **Free-threaded Python `3.14t` & optional `parallel` feature**: The native module declares `#[pymodule(gil_used = false)]` and is tested under free-threaded Python `3.14t` in CI. On the Rust side, `rayon` and `faer/rayon` are gated behind `default = ["parallel"]`, so `rtgeomdl-core --no-default-features` compiles cleanly for single-threaded, `wasm32`, and embedded targets.
- **Pure-Rust linear algebra & extreme scale invariance**: Solvers are built on [`faer`](https://github.com/sarah-quinones/faer-rs) plus custom banded LU/Cholesky/thin-QR routines with zero BLAS/LAPACK linkage, and geometry/projection/derivative kernels are hardened for scale invariance across `1e-300..1e300`.

---

## Development & Verification

```bash
# 1. Sync virtual environment and development dependencies
uv sync --no-install-project --extra dev

# 2. Build and install the native extension in release mode
uv run --no-sync maturin develop --release

# 3. Check Rust lints (default and --no-default-features) and rustdoc
cargo clippy -p rtgeomdl-core --no-default-features --all-targets -- -D warnings
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p rtgeomdl-core

# 4. Run pure-Rust unit tests and Criterion microbenchmarks
cargo test -p rtgeomdl-core --no-default-features
cargo test -p rtgeomdl-core
cargo bench -p rtgeomdl-core

# 5. Run Python numerical parity tests against geomdl & scipy (atol=1e-9)
uv run --no-sync pytest -v

# 6. Build MkDocs site strictly (requires docs extra or uvx)
uvx --with "mkdocs-material>=9.5" --with "mkdocstrings[python]>=0.26" mkdocs build --strict

# 7. Run reproducible Python scaling benchmarks
uv run --no-sync python benchmarks/bench_scaling.py --quick
```

---

## Roadmap

- [x] **v0.1.0 (Phases 1–9):** Complete pure-Rust *The NURBS Book* Ch. 1–12 engine — curves & tensor-product surfaces, exact derivatives, manipulation, AABB + Newton projection, global/local interpolation & approximation, joint **Rational NURBS Fitting** (VarPro / Full-LM + Schur ODR + conics), CAD surface construction & Ch. 11 shape modification, power-basis exchange, `rtgeomdl.compat`, CI, and 35-algorithm benchmark suite.
- [x] **v0.1.1 – v0.1.2:** Free-threaded Python `3.14t` (`gil_used = false`), pickle & `__repr__`, safe `pulp` SIMD (NEON/AVX2+FMA), SoA 4-lane & tiled kernels, `PreparedCurve` + `OnceLock` caching, `out=` zero-copy buffers, and cross-OS release wheels.
- [x] **v0.2.0:** Curated flat public Rust/Python API snapshots & `cargo-deny`, optional `parallel` feature (`--no-default-features`), sparse CSR `basis_matrix` & SciPy `BSpline`/`NdBSpline` interop, uniform/adaptive untrimmed tessellation (`TriangleMesh`) & `trimesh`/`PyVista`/`meshio` adapters, `compat.exchange` JSON, property/golden/FFI/`cargo-fuzz` torture suites, executed showcases, and MkDocs site.
- [x] **v0.3.0 (Differentiable NURBS):** Pure-Rust analytic VJP/JVP for curve & surface evaluation/derivatives, Envelope-theorem & 4-state KKT-IFT projection gradients, differentiable linear LSQ fitting plans (`CurveLsqDiffPlan` / `SurfaceLsqDiffPlan`), GPU/MPS/JIT-native `rtgeomdl.torch` & `rtgeomdl.jax` bridges, `fuzz_diff`, E2E DL training suite, and 117 extreme numerical stability & scale-invariance fixes.

---

## Clean-Room Implementation & Acknowledgements

All geometric algorithms in `rtgeomdl-core` are implemented independently from first principles following ***The NURBS Book*** (Les Piegl & Wayne Tiller, 2nd Edition, Springer) in idiomatic Rust. `geomdl` is never translated line-by-line; it is used strictly as an API ergonomics reference and numerical oracle in `pytest` and benchmarks.

### Acknowledgements

- **Onur Rauf Bingol** and **[geomdl (NURBS-Python)](https://github.com/orbingol/NURBS-Python)** for pioneering NURBS tooling in the Python ecosystem and serving as an invaluable reference and verification oracle.
- **Les Piegl** and **Wayne Tiller**, authors of *The NURBS Book*, whose foundational algorithms underpin this library.

---

## License

Released under the [MIT License](https://github.com/kye9216789/rtgeomdl/blob/main/LICENSE). See [`SCOPE.md`](https://github.com/kye9216789/rtgeomdl/blob/main/SCOPE.md) for project scope and explicit non-goals, [`CONTRIBUTING.md`](https://github.com/kye9216789/rtgeomdl/blob/main/CONTRIBUTING.md) for contribution rules, and [`CITATION.cff`](https://github.com/kye9216789/rtgeomdl/blob/main/CITATION.cff) for academic citation metadata.
