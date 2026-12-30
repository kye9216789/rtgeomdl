<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/kye9216789/rtgeomdl/main/assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/kye9216789/rtgeomdl/main/assets/logo-light.svg">
  <img alt="RTGEOMDL — Pure-Rust NURBS engine" src="https://raw.githubusercontent.com/kye9216789/rtgeomdl/main/assets/logo-light.svg" width="820">
</picture>

<p>
  <strong>Pure-Rust NURBS evaluation, rational fitting, and differentiable geometry for Python, PyTorch, JAX, and Rust.</strong>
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
  <img alt="CPython 3.10–3.13 (Linux | macOS)" src="https://img.shields.io/badge/python-3.10%E2%80%933.13%20(Linux%20%7C%20macOS)-111827?style=flat-square&labelColor=1f2937">
  <img alt="forbid(unsafe_code)" src="https://img.shields.io/badge/core-forbid(unsafe__code)-111827?style=flat-square&labelColor=1f2937">
  <img alt="Linear Algebra: faer" src="https://img.shields.io/badge/linalg-faer%20(pure%20rust)-111827?style=flat-square&labelColor=1f2937">
</p>

<p>
  <a href="https://kye9216789.github.io/rtgeomdl/">Docs</a> ·
  <a href="https://github.com/kye9216789/rtgeomdl#installation">Installation</a> ·
  <a href="https://github.com/kye9216789/rtgeomdl#quickstart">Quickstart</a> ·
  <a href="https://github.com/kye9216789/rtgeomdl#feature-comparison">Comparison</a> ·
  <a href="https://github.com/kye9216789/rtgeomdl#differentiable-and-robotics-benchmarks">Benchmarks</a> ·
  <a href="https://github.com/kye9216789/rtgeomdl#architecture">Architecture</a> ·
  <a href="https://github.com/kye9216789/rtgeomdl#development-and-verification">Development</a> ·
  <a href="https://kye9216789.github.io/rtgeomdl/llms.txt">llms.txt</a> ·
  <a href="https://github.com/kye9216789/rtgeomdl/blob/main/CHANGELOG.md">Changelog</a>
</p>

</div>

---

> [!NOTE]
> Independent clean-room Rust implementation inspired by `geomdl` and *The NURBS Book* (Piegl & Tiller, 2nd Ed.). Not affiliated with or endorsed by the `geomdl` authors.

`rtgeomdl` is a pure-Rust NURBS curve and tensor-product surface library with NumPy (`PyO3` + `rust-numpy`) bindings and optional differentiable bridges for PyTorch (`rtgeomdl.torch`) and JAX (`rtgeomdl.jax`). It implements four core operations — **Evaluate**, **Project**, **Fit**, and **Differentiate** — with `#![forbid(unsafe_code)]` in `rtgeomdl-core` and zero external BLAS or LAPACK dependencies.

---

## Installation

To build the current checkout from source, use standard CPython 3.10–3.13
and a Rust toolchain, then run `python -m pip install .` from the repository
root. Use `python -m pip install ".[torch]"` for the Torch bridge and optimizer.
Rust projects can use a local path dependency on `crates/rtgeomdl-core`.

**New in 0.6.1.** On Linux and macOS, pip and uv can install the same `cp310-abi3` wheel for standard CPython 3.10–3.13 on each supported platform.

**Added in 0.6.0.** Train a neural curve bank with PyTorch `NurbsCurveBank`, or use `eval_curve_bank` with external controls in PyTorch or JAX. Pass `u[B, Q]` to `eval_curve` to sample each of B trajectories at its own Q parameters in one call. See the [migration guide](https://github.com/kye9216789/rtgeomdl/blob/main/docs/api/index.md#migrating-curve-code-between-cpu-pytorch-and-jax) and [RTX 4090 benchmarks](https://github.com/kye9216789/rtgeomdl/blob/main/docs/benchmarks/curve_training.md#rtx-4090-results).

**WebAssembly.** The separate CPU-only `rtgeomdl-wasm-v0.6.1.tar.gz` release bundle includes surface fitting, batched derivatives and curvature. See the [browser and Node.js examples](https://github.com/kye9216789/rtgeomdl/blob/main/crates/rtgeomdl-wasm/README.md).

CI runs Rust and Python on one macOS runner and tests PyTorch and JAX in parallel on Linux. The release workflow audits and packages the crates without repeating the full CI run.

**New in 0.5.4.** The standalone Rust crate `rtgeomdl-basis` provides B-spline knots, span search, basis functions, derivatives and sparse matrices. It has zero external dependencies by default (`default = []`), forbids unsafe code (`#![forbid(unsafe_code)]`) and supports CPU execution on `wasm32-unknown-unknown`. Enable `exact-recovery` for exact arithmetic when derivative overflow is uncertain. `rtgeomdl-core` enables this feature and preserves all 175 public API entries.

The [0.5.0 changes](https://github.com/kye9216789/rtgeomdl/blob/main/CHANGELOG.md) include PyTorch dynamic curve and surface
evaluation and curve projection on CUDA. Eligible surface projection and
cached batched fixed-plan least-squares fitting run on CUDA and Apple MPS.
Other additions include reusable
`BatchedALMSession` with CUDA Graph replay, `torch.compile(fullgraph=True)`
support across fixed layers, fixed-plan LSQ, and bounds, and stabilized FP32
rational weight VJPs. See [Differentiable NURBS](https://github.com/kye9216789/rtgeomdl/blob/main/docs/differentiable.md) for
device eligibility, break-even tables, and residency guarantees.
The unpinned registry commands below select the latest compatible release.

> [!IMPORTANT]
> **Python and platforms.** rtgeomdl 0.6.1 targets standard CPython 3.10–3.13 (`>=3.10,<3.14`). Its `cp310-abi3` wheels cover Linux including WSL2 (`x86_64`, `aarch64`, `manylinux_2_28`, `musllinux_1_2`) and macOS (`arm64`, `x86_64`). Windows and free-threaded builds are outside the prebuilt wheel targets.

Previous benchmarks ran on macOS arm64 M1 Pro (Python `3.12.9`, PyTorch `2.16.0`, JAX `0.12.1`) and Linux RTX 4090 (Python `3.12.3`, PyTorch `2.16.0+cu132`, Triton `3.9.0`, JAX `0.12.1`, driver `610.88`), plus isolated floor smokes at `torch 2.4.0` and `jax 0.4.38`.

### Python

```bash
pip install rtgeomdl
```

With uv, use `uv pip install rtgeomdl` in a virtual environment or add it to your project.

```bash
uv add rtgeomdl
```

The `[jax]` extra requires `scipy>=1.13`. Core and `[torch]` do not require SciPy. On Linux, `[jax-cuda12]` supports Python 3.10+ and `[jax-cuda13]` requires Python 3.11+. Selecting `[jax-cuda13]` on Python 3.10 installs no extra dependencies.

Install optional extras as needed:

```bash
pip install "rtgeomdl[torch]"        # PyTorch >= 2.4 (CPU, CUDA, Apple MPS)
pip install "rtgeomdl[jax]"          # JAX >= 0.4.38 (CPU; installs CPU-only jaxlib on Linux)
pip install "rtgeomdl[jax-cuda12]"   # JAX >= 0.4.38 with NVIDIA CUDA 12 on Linux
pip install "rtgeomdl[jax-cuda13]"   # JAX >= 0.8.0 with NVIDIA CUDA 13 on Linux
pip install "rtgeomdl[scipy]"        # SciPy >= 1.13 BSpline/NdBSpline converters & CSR matrices
pip install "rtgeomdl[mesh]"         # trimesh >= 4.0 and meshio >= 5.3 (install pyvista separately)
pip install "rtgeomdl[docs]"         # MkDocs Material and mkdocstrings[python]
```

### Rust (`rtgeomdl-core`)

```bash
cargo add rtgeomdl-core
cargo add rtgeomdl-core --no-default-features                  # disables parallel (Rayon) and diff
cargo add rtgeomdl-core --no-default-features --features diff  # single-threaded / wasm32 with analytic diff
```

---

## Documentation

| Resource | Contents |
| :--- | :--- |
| [Getting Started](https://kye9216789.github.io/rtgeomdl/) | Installation, core operations, 3-minute quickstart, guide index |
| [Core Concepts & Contracts](https://kye9216789.github.io/rtgeomdl/concepts/) | Knot multiplicity, homogeneous weights, C-contiguous `float64` & `out=` rules, tolerances, exception hierarchy |
| [Differentiable NURBS](https://kye9216789.github.io/rtgeomdl/differentiable/) | Tier 1/2 matrix, `block_basis`, `persistent=False` checkpoints, `autocast`/`out_dtype`, `validate_weights`, math, tutorials |
| [API Reference](https://kye9216789.github.io/rtgeomdl/api/) | NumPy-style parameter/return/raises reference with auto-extracted signatures (`mkdocstrings`) |
| [Benchmarks](https://kye9216789.github.io/rtgeomdl/benchmarks/) | Cross-platform RTX 4090 CUDA + macOS M1 Pro CPU/MPS/JAX results and 4 robotics path-planning workloads |
| [Migration & Showcases](https://kye9216789.github.io/rtgeomdl/migration-geomdl/) | [`geomdl` Migration](https://kye9216789.github.io/rtgeomdl/migration-geomdl/) · [SciPy Upgrade](https://kye9216789.github.io/rtgeomdl/migration-scipy/) · [Showcases](https://kye9216789.github.io/rtgeomdl/showcases/) · [Troubleshooting](https://kye9216789.github.io/rtgeomdl/troubleshooting/) |
| [AI Reference (`llms.txt`)](https://kye9216789.github.io/rtgeomdl/llms.txt) | Compact API signatures, shape/dtype rules, gotchas, and runnable recipes |
| [Governance & Releases](https://github.com/kye9216789/rtgeomdl/blob/main/CHANGELOG.md) | [`SCOPE.md`](https://github.com/kye9216789/rtgeomdl/blob/main/SCOPE.md) · [`CHANGELOG.md`](https://github.com/kye9216789/rtgeomdl/blob/main/CHANGELOG.md) · [`CONTRIBUTING.md`](https://github.com/kye9216789/rtgeomdl/blob/main/CONTRIBUTING.md) |

---

## Feature Comparison

| Capability | `rtgeomdl` | `geomdl` | `scipy.interpolate` |
| :--- | :---: | :---: | :---: |
| Core engine | Pure Rust (`rtgeomdl-core`, `pulp` SIMD) | Pure Python | Fortran / C (`FITPACK`) |
| Rational NURBS curves & surfaces | Yes (Ch. 1–12) | Yes | No |
| Joint rational NURBS fitting | Yes (VarPro / LM + Schur ODR + Conics) | Limited | No |
| Differentiable NURBS (PyTorch & JAX) | Yes (GPU/MPS/JIT Tier 1 + Analytic VJP Tier 2) | No | No |
| Sparse CSR basis & SciPy bridge | Yes (rational & derivative CSR, `BSpline`/`NdBSpline`) | No | Non-rational `design_matrix` only |
| Surface construction & Ch. 11 modification | Yes (Revolved, Loft, Sweep, Gordon, Coons) | Partial | No |
| Untrimmed tessellation & mesh adapters | Yes (`TriangleMesh`, `trimesh`/`PyVista`/`meshio`) | Built-in | No |
| NumPy input buffers (`float64`, C-contiguous) | Borrowed where supported, with owned geometry storage | No (`list[tuple]`) | Yes |
| Multi-threaded batch evaluation | Yes (`rayon`) | No | No |
| External BLAS / LAPACK required | No (`faer` + banded solvers) | No | Yes |
| Core safety (`#![forbid(unsafe_code)]`) | Enforced | N/A | No |
| Numerical comparisons | Selected tests use `atol=1e-9` vs `geomdl` & `scipy` | Reference | Reference |

---

## Computed with `rtgeomdl`

Every curved glyph in the wordmark above and every curve and rational basis function below is evaluated directly through `rtgeomdl.NurbsCurve` and `rtgeomdl.basis_funs` via [`scripts/generate_assets.py`](https://github.com/kye9216789/rtgeomdl/blob/main/scripts/generate_assets.py).

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/kye9216789/rtgeomdl/main/assets/rational-weights-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/kye9216789/rtgeomdl/main/assets/rational-weights-light.svg">
  <img alt="Rational NURBS weight family and basis functions generated by rtgeomdl" src="https://raw.githubusercontent.com/kye9216789/rtgeomdl/main/assets/rational-weights-light.svg" width="840">
</picture>

</div>

---

## Quickstart

### Curve Evaluation (Zero-Copy NumPy)

```python
import math
import numpy as np
from rtgeomdl import NurbsCurve

ctrlpts = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
weights = np.array([1.0, math.sqrt(2.0) / 2.0, 1.0], dtype=np.float64)
knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)

curve = NurbsCurve(degree=2, ctrlpts=ctrlpts, knots=knots, weights=weights)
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
print(f"max_error={result.max_error:.2e}, weights={result.curve.weights}")
```

### Tensor-Product Surfaces

```python
import math
import numpy as np
from rtgeomdl import NurbsCurve, generate_uniform_knots, interpolate_surface, make_revolved_surface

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

u = np.linspace(0.0, 1.0, 128, dtype=np.float64)
v = np.linspace(0.0, 1.0, 128, dtype=np.float64)
grid = surface.eval_grid(u, v)  # shape: (128, 128, 3), dtype: float64
fitted = interpolate_surface(grid, degree_u=3, degree_v=3, method="centripetal")
```

### Differentiable NURBS (`rtgeomdl.torch` & `rtgeomdl.jax`)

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

# Tier 1: CPU, CUDA, and Apple MPS native; supports 1st- and 2nd-order autograd
pts = layer(ctrlpts, weights)

# Tier 2: Envelope-theorem distance gradient (broadcast-batched)
targets = torch.tensor([[0.4, 0.5], [1.3, 0.8]], dtype=torch.float64, requires_grad=True)
loss = project_curve_distance(targets, ctrlpts, knots, degree=2, weights=weights, squared=True).mean()
loss.backward()
```

Symmetric JAX functions (`make_curve_eval_fn`, `make_surface_eval_fn`, `project_curve_distance`, `fit_curve_lsq`, etc.) live in `rtgeomdl.jax`. See [Differentiable NURBS](https://kye9216789.github.io/rtgeomdl/differentiable/).

### `geomdl` Compatibility (`rtgeomdl.compat`)

```python
import math
from rtgeomdl.compat import NURBS

curve = NURBS.Curve()
curve.degree = 2
curve.ctrlpts = [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
curve.weights = [1.0, math.sqrt(2.0) / 2.0, 1.0]
curve.knotvector = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
pt = curve.evaluate_single(0.5)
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

## Differentiable and Robotics Benchmarks

For the current source, see [development measurements and limitations](https://github.com/kye9216789/rtgeomdl/blob/main/docs/benchmarks.md). The following historical results cover earlier releases.

Cross-platform measurements on **WSL2 + NVIDIA RTX 4090 (CUDA 13.2, Ryzen 7 7800X3D, PyTorch `2.16.0+cu132`, JAX `0.12.1`)** and **macOS 27.3 Apple M1 Pro (10c, 16 GB, PyTorch `2.16.0` Accelerate/MPS, JAX `0.12.1` CPU)** comparing `rtgeomdl v0.3.3`–`v0.3.5` against upstream recursive Cox-de Boor (`mpd-splines`) and Fair SciPy Dense (`scipy.interpolate.BSpline.design_matrix` + packed 2D `torch.mm`). See [Benchmarks](https://kye9216789.github.io/rtgeomdl/benchmarks/) for complete tables and domain guidance.

| Workload | Platform & Backend | Measured Result | Comparison vs Baseline |
| :--- | :--- | ---: | :--- |
| Basis matrix init (`deg=7, order=4, M=160`) | CPU | `0.16–0.44 ms` | **823×–1,149×** vs recursive `mpd-splines` (`181–184 ms`); **3.3×–5.9×** vs Fair SciPy `design_matrix` (`0.44` vs `2.59 ms`) |
| Long-horizon block-banded (`M=160–256, N=1024, B=64`) | RTX 4090 CUDA Graph | `0.385 / 0.430 ms` (`fp64`)<br>`0.125 / 0.129 ms` (`fp32`) | **12×–15×** (`fp64`) / **4×+** (`fp32`) vs Fair SciPy Dense; `v0.3.5` `8 MiB` CUDA chunking keeps `fp64` separated-deriv VRAM low (`39.1 MB`, `-5.2 MB` vs unchunked) while speeding up CG **1.41×–2.70×** vs `v0.3.4` |
| Long-horizon eager single-`bmm` (`M=256, N=1024, B=64`) | RTX 4090 Eager | `0.829 ms` (sorted)<br>`0.888 ms` (unsorted) | **1.17×** (sorted) / **1.09×** (unsorted) vs Fair SciPy Dense (`v0.3.3`); `v0.3.4+` dtype-aware `fp32` auto dispatch adds **1.48×** eager speedup and `-5.5 MB` VRAM |
| Long-horizon non-CUDA (`M=256, N=1024, B=64`) | macOS Apple M1 Pro | CPU `fp64` / MPS `fp32` | **1.79×** sorted / **1.63×** unsorted (CPU `fp64`, restored in `v0.3.5` via `64 MiB` host threshold); **1.15×** (MPS `fp32`); `v0.3.4+` `fp32` auto dispatch adds **1.30×–1.85×** on CPU `fp32` (`M=128..256`) and **2.35×** on 3D Min-Snap `M=160` |
| Short/medium packed 2D GEMM (`M=18, N=128, B=64`) | macOS Apple M1 Pro | CPU / MPS | **5.39× (8t) / 11.89× (1t)** CPU `fp32`, **2.88×** CPU `fp64`, **1.23×** MPS `fp32` vs `v0.3.0`; `v0.3.5` bypasses `_NoAutocastMm` when AMP is off (`0.157 ms` 1t `fp32`, parity with plain `torch.mm`) |
| 60-epoch policy training (`mpd-splines` style) | RTX 4090 CUDA | **`15,469 traj/s`** | **+12.2%** vs baseline `13,789 traj/s` (`val_cf 93.8%`, best `98.4%`, `13.2 MB` peak VRAM, `ΔRSS +0.07 MB`) |
| 50-tick online MPC replanning (`M=48, N=256, B=16`) | RTX 4090 CUDA | **`16.01 ms/tick`** | **1.32×** vs SciPy; **`+0.01 MB`** growth vs SciPy `+483.85 MB` (220-tick soak: `0.00 MB` ΔVRAM/ΔRSS); M1 Pro CPU rebuild **2.31×** |
| 3D quadrotor Minimum-Snap (`deg=7, order=4`) | RTX 4090 CUDA (`fp64`) | `0.0434 ms` (`M=160` CG) | **4.2× lower** true Snap energy vs finite diff (`7.6%` error); 4th-derivative error `1.75e-17 ~ 2.02e-16` |
| 14-DoF dual-arm Rational NURBS | RTX 4090 CUDA | `-11.9%` VRAM (`M=160`) | **-8.8% ~ -13.0%** loss vs Polynomial B-spline |
| JAX CPU 2D trajectory opt (`B=16 / 64`, `jit+grad`) | macOS Apple M1 Pro | `0.332 / 0.799 ms` (`x32`)<br>`0.398 / 0.941 ms` (`x64`) | **2.85×–3.61× faster** than PyTorch CPU Packed 2D GEMM (`x64` gradient agreement `3.1e-16`) |

---

## Core Geometry Benchmark Highlights

Measured on Darwin arm64 (10-core) comparing `rtgeomdl`, `geomdl 5.5.1`, and `scipy 1.18.1` across 35 algorithms in 11 suites with A/B interleaved rounds and parity verification (`max_err <= 1e-9` / `1e-14`). See [`benchmarks/README.md`](https://github.com/kye9216789/rtgeomdl/blob/main/benchmarks/README.md) for methodology and scaling plots.

### Curves

| Benchmark | Scale | `rtgeomdl` | `geomdl` | `scipy` | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `eval_batch` 3D Rational `p=3` | `N=10K` | `201 µs` | `59 ms` *(293×)* | `419 µs` *(2.08×)* | Homogeneous lift + perspective div for SciPy |
| `eval_batch` 3D Rational `p=3` | `N=300K` | `1.7 ms` | — | `11 ms` *(6.88×)* | Rayon across 10 cores |
| `eval_batch` 3D B-Spline `p=3` | `N=1K` | `34 µs` | `5.1 ms` *(152×)* | `35 µs` *(1.04×)* | Single-thread parity at small batch |
| `eval_batch` 3D B-Spline `p=3` | `N=300K` | `1.5 ms` | — | `8.6 ms` *(5.88×)* | Parallel batch evaluation |
| `eval_ders_batch` 3D B-Spline `order=3` | `N=1K` | `144 µs` | `14 ms` *(94.8×)* | `130 µs` *(0.91×)* | SciPy faster with precomputed `derivative(0..3)` |
| `eval_ders_batch` 3D B-Spline `order=3` | `N=100K` | `2.7 ms` | — | `8.3 ms` *(3.04×)* | Rayon faster at `N >= 3K` |
| `interpolate_curve` (`A9.1`) | `N=300` | `42 µs` | `438 ms` *(10,355×)* | `232 µs` *(5.49×)* | Includes parameterization & knot averaging |
| `interpolate_curve` (`A9.1`) | `N=30K` | `2.8 ms` | — | `4.0 ms` *(1.45×)* | Banded LU |
| `approximate_curve` (`§9.4.1`) | `N=1K` | `146 µs` | `627 ms` *(4,312×)* | `638 µs` *(4.38×)* | Banded normal equations + Cholesky |
| `approximate_curve` (`§9.4.1`) | `N=100K` | `10 ms` | — | `103 ms` *(9.92×)* | Banded Cholesky at 100K samples |
| `project_points_batch` (`§6.1`) | `N=10K` | `5.9 ms` | — | `677 ms` *(115×)* | AABB pruning + safeguarded Newton + Rayon |
| `fit_rational_curve` (Phase 7B) | `N=500` | `8.8 ms` | — | `150 ms` *(17.1×)* | vs `scipy.least_squares` analytic Jac (`max_err = 3.6e-14`) |
| `fit_rational_curve` (Phase 7B) | `N=10K` | `191 ms` | — | `>1.0 s` | VarPro / LM with banded solves |

### Tensor-Product Surfaces

| Benchmark | Scale | `rtgeomdl` | `geomdl` | `scipy` | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `eval_grid` 3D B-Spline `(3,3)` (`A3.5`) | `128×128` | `209 µs` | `205 ms` *(979×)* | `208 µs` *(0.99×)* | Parity vs separable `BSpline(axis=0/1)` |
| `eval_grid` 3D B-Spline `(3,3)` (`A3.5`) | `512×512` | `959 µs` | — | `1.6 ms` *(1.71×)* | 262K surface points (`max_err = 2.2e-15`) |
| `eval_grid` 3D Rational `(3,3)` (`A4.3`) | `128×128` | `222 µs` | `234 ms` *(1,056×)* | `421 µs` *(1.90×)* | Separable SciPy homogeneous lift + div |
| `eval_grid` 3D Rational `(3,3)` (`A4.3`) | `512×512` | `1.1 ms` | — | `4.2 ms` *(3.67×)* | 262K rational points (`max_err = 2.7e-15`) |
| `eval_batch` 3D Rational scattered (`A4.3`) | `N=100K` | `1.6 ms` | — | `17 ms` *(10.3×)* | vs `scipy.NdBSpline` homog (`767×` vs `geomdl` @ 30K) |
| `eval_ders_batch` 3D Rational `order=2` (`A4.4`) | `N=3K` | `596 µs` | `238 ms` *(399×)* | — | Verified `k + l <= 2` (`3.7 ms` @ `30K`) |
| `project_points_batch` Surface (`§6.1`) | `N=300` | `3.5 ms` | — | `252 ms` *(72.8×)* | vs warm-started `scipy.minimize(L-BFGS-B)` (`max_err = 2.5e-12`) |
| `refine_knots` U+V Rational (`A5.5`) | `64×64` | `230 µs` | `228 ms` *(990×)* | — | `128×128` control net refined in `754 µs` |
| `decompose_bezier` Surface (`A5.7`) | `32×32` | `323 µs` | `220 ms` *(680×)* | — | `64×64` (`3,721` patches) in `1.2 ms` |
| `interpolate_surface` (`A9.4`) | `64×64` | `204 µs` | `571 ms` *(2,801×)* | `632 µs` *(3.10×)* | End-to-end `A9.3` + banded LU vs separable SciPy |
| `interpolate_surface` (`A9.4`) | `256×256` | `2.6 ms` | — | `7.8 ms` *(3.02×)* | 65,536 grid points (`max_err = 9.8e-15`) |
| `approximate_surface` (`A9.7`) | `96×96` | `454 µs` | `410 ms` *(903×)* | `814 µs` *(1.79×)* | Single banded factorization per axis |
| `approximate_surface` (`A9.7`) | `320×320` | `2.9 ms` | — | `5.6 ms` *(1.92×)* | 102,400 grid points → `32×32` (`max_err = 1.5e-14`) |
| `loft_curves` (`§10.3`) | `1.5K` sec | `1.4 ms` | — | — | 1,500 3D cubic cross-sections (`max_err = 5.5e-15`) |

---

## Architecture

```mermaid
flowchart LR
    Py["Python / NumPy / PyTorch / JAX"]
    Wrap["python/rtgeomdl (API, torch, jax, interop, compat, _core.pyi)"]
    Bind["crates/rtgeomdl-py (PyO3 + rust-numpy)"]
    Core["crates/rtgeomdl-core (Pure Rust · faer · pulp · Rayon)"]

    Py --> Wrap --> Bind --> Core
```

| Path | Role |
| :--- | :--- |
| [`crates/rtgeomdl-core`](https://github.com/kye9216789/rtgeomdl/tree/main/crates/rtgeomdl-core) | Pure-Rust NURBS math, fitting, and analytic differentiation (`#![forbid(unsafe_code)]`, optional `parallel` and `diff` Cargo features, no Python dependency). |
| [`crates/rtgeomdl-py`](https://github.com/kye9216789/rtgeomdl/tree/main/crates/rtgeomdl-py) | `PyO3` + `rust-numpy` extension module (`rtgeomdl._core`) built with `maturin`. |
| [`python/rtgeomdl`](https://github.com/kye9216789/rtgeomdl/tree/main/python/rtgeomdl) | Python facade, `.pyi` stubs, `rtgeomdl.torch`, `rtgeomdl.jax`, `rtgeomdl.interop`, `rtgeomdl.adapters`, and `rtgeomdl.compat`. |
| [`tests/`](https://github.com/kye9216789/rtgeomdl/tree/main/tests) | Numerical parity tests vs `geomdl` and `scipy.interpolate`, PyTorch `gradcheck`/`gradgradcheck`, and JAX `check_grads`. |
| [`benchmarks/`](https://github.com/kye9216789/rtgeomdl/tree/main/benchmarks) | Reproducible A/B performance and parity suite (`bench_geomdl.py`, `bench_scaling.py`). |

---

## Development and Verification

Development defaults to CPython 3.12. Set `UV_PYTHON` to select another supported minor on Linux or macOS.

```bash
# 1. Sync virtual environment
uv sync --locked --no-install-project --extra dev

# 2. Build and install the native extension in release mode
uv run --no-sync maturin develop --release

# 3. Check Rust lints and tests
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p rtgeomdl-core

# 4. Run Python test suite
uv run --no-sync pytest -v

# 5. Build documentation strictly
uv sync --locked --no-install-project --extra docs
uv run --no-sync mkdocs build --strict
```

---

## Acknowledgements and License

All algorithms in `rtgeomdl-core` are implemented independently from *The NURBS Book* (Les Piegl & Wayne Tiller, 2nd Edition, Springer). `geomdl` (Onur Rauf Bingol) is used as an API reference and numerical test oracle.

Released under the [MIT License](https://github.com/kye9216789/rtgeomdl/blob/main/LICENSE). See [`SCOPE.md`](https://github.com/kye9216789/rtgeomdl/blob/main/SCOPE.md) for scope boundaries and [`CITATION.cff`](https://github.com/kye9216789/rtgeomdl/blob/main/CITATION.cff) for citation metadata.
