# Cross-Platform Benchmarks

## Development measurements

These Apple M1 Pro results cover specific workloads on a shared host. They
do not establish a general speedup or predict CUDA performance. The first
two measurements used the RTGEOMDL-173 staged copy at `b72e530` (layer
SHA-256 prefix `8c79b86e9e32`, earlier native binary `24e5a43912cb`).
The complete native build provenance is unavailable. The RTGEOMDL-170
curve-layer measurement predates the batched VJP fix in `444f19f`.

- **CPU curve batches.** With 64 degree-five polynomial curves, 160 controls,
  seven coordinates and orders 0–4, `eval_ders_curves_batch` took 2.65 ms
  median (2.73 ms p95) for 1,024 ordered parameters. SciPy 1.18.1 took
  6.04 ms (6.10 ms p95) with prebuilt `BSpline` coefficients stacked across
  curves, five derivative calls and no output assembly. At 1,021 shuffled
  parameters the medians were 2.59 and 6.22 ms (p95 2.706 and 6.389 ms). Maximum per-order relative
  L2 difference was below `2.7e-16` on these float64 inputs.
- **Tier 2 weights.** Torch 2.16 CPU float64, 64 cubic curves or bicubic
  surfaces, 16 controls per axis, three coordinates and 1,021 paired
  samples. Median paired time ratios for distinct versus shared weights
  ranged from 1.005 to 1.015 across forward and forward plus backward
  with a sum loss. Both batch experiments used four Rayon threads, one
  OpenMP thread, six warmups and 31 measurements per variant.
- **Tier 1 curve layer.** With one Torch CPU thread, float64, 64 degree-five
  curves, 256 controls, seven coordinates and 1,024 ordered samples, the
  layer took 7.27 ms median (7.64 ms p95) versus 9.61 ms (9.87 ms p95)
  for packed dense multiplication with a precomputed SciPy basis. This
  includes backward on separate mean-square losses for orders 0–2 weighted
  by 1, 0.1 and 0.01. The median paired speedup over 40 measurements after
  eight warmups was 1.32×, below the 1.75× target in this provisional run. This comparison uses a
  different baseline and loss from the CPU batch evaluation above.

## Historical results

The original protocol for the reported 1.79× CPU speedup was unavailable
for replay. The development measurements above cannot establish a regression
against that number.

The following tables report measured cross-platform performance for **`rtgeomdl v0.3.3`–`v0.3.5`** on Linux/WSL2 NVIDIA RTX 4090 (CUDA) and macOS Apple Silicon (M1 Pro CPU, MPS, and JAX).

---

## 1. Test Environments and Baselines

| Platform | Hardware & OS | Software |
| :--- | :--- | :--- |
| **WSL2 (Linux x86_64 + CUDA)** | Ubuntu 24.04.5 LTS · AMD Ryzen 7 7800X3D · NVIDIA GeForce RTX 4090 (24 GB, CUDA 13.2) | PyTorch `2.16.0+cu132`, JAX `0.12.1` (CPU) |
| **macOS (Apple Silicon ARM64)** | macOS 27.3 · Apple M1 Pro (10-core, 16 GB) | PyTorch `2.16.0` (Accelerate / MPS), JAX `0.12.1` (CPU) |

**Comparison baselines:**

- **Upstream recursive Cox-de Boor (`mpd-splines`):** Recursive basis evaluation used in motion-planning spline baselines.
- **Fair SciPy Dense:** Basis computed with `scipy.interpolate.BSpline.design_matrix` and contracted via packed 2D `torch.mm`.

---

## 2. Basis Matrix Initialization (`v0.3.3`)

| Baseline | `rtgeomdl` | Baseline Time | Speedup |
| :--- | ---: | ---: | ---: |
| Upstream recursive Cox-de Boor (`mpd-splines`, CPU) | `0.16–0.22 ms` | `181–184 ms` | **823×–1,149×** |
| Fair SciPy `BSpline.design_matrix` (`deg=7, order=4, M=160`) | `0.44 ms` | `2.59 ms` | **3.3×–5.9×** |

---

## 3. Tier 1 Kernels (`NurbsCurveLayer` and `NurbsSurfaceLayer`)

### Long-Horizon Block-Banded SpMM (`M=160–256, N=1024, B=64`, `v0.3.3` vs Fair SciPy Dense)

| Platform & Mode | Configuration | `rtgeomdl` | Speedup vs Fair SciPy Dense | Notes |
| :--- | :--- | ---: | ---: | :--- |
| RTX 4090 CUDA Graph | `fp64` (`M=160` / `M=256`) | `0.298 ms` / `0.422 ms` | **12.45×–15.39×** | Zero host sync |
| RTX 4090 CUDA Graph | `fp32` | `0.121 ms` | **4.34×–4.56×** | `validate_weights=False` |
| RTX 4090 CUDA Graph (unsorted `params`) | `fp64` permuted block-banded | — | **14.85×** | Bijective `index_select`, no `index_add_` |
| RTX 4090 CUDA Graph (`160×160` surface) | Unsorted `params` separable grid | `0.196 ms` | — | Permuted block-banded on `u` and `v` |
| RTX 4090 Eager (`v0.3.3` single-`bmm`) | Sorted `params` | `0.829 ms` | **1.17×** | `1.54×–1.79×` faster than `v0.3.2` |
| RTX 4090 Eager (`v0.3.3` single-`bmm`) | Unsorted `params` | `0.888 ms` | **1.09×** | Faster than dense in eager mode |
| macOS M1 Pro CPU | `fp64` sorted / unsorted (`M=256`) | — | **1.79×** / **1.63×** | Non-CUDA |
| macOS M1 Pro MPS | `fp32` (`M=256, N=1024, B=64`) | — | **1.15×** | Metal backend |

### `v0.3.4` and `v0.3.5` Additions (`RTGEOMDL-144`, `RTGEOMDL-145`, `RTGEOMDL-155`)

| Improvement | Workload | Measured Gain |
| :--- | :--- | :--- |
| **Dtype-aware `block_basis="auto"` (`fp32` dense up to `M=256` / `1M` elems)** | macOS Apple Silicon CPU `fp32` (`M=128..256, N=256..1024`) | **1.30×–1.85× faster** (`M=128..256`) and **2.35× faster** on 3D Min-Snap `M=160` vs `v0.3.3` (`0.93×–0.99×` vs Fair SciPy Dense) |
| **Dtype-aware `block_basis="auto"`** | RTX 4090 `fp32` eager & CUDA Graph | **1.48× faster** eager, **-5.5 MB peak VRAM**, `0.089 ms` CG (`M=256`), preserving **12×–15×** RTX 4090 `fp64` block-banded CUDA Graph advantage |
| **Device-aware chunked `_BlockBandedBmmBwd` (`8 MiB` CUDA / `64 MiB` host, `v0.3.5`)** | RTX 4090 `fp64` & `fp32` separated-deriv / unsorted (`M=128..256, N=1024, B=64, D=7`) | Keeps `fp64` `M=256` separated-deriv peak VRAM at **`39.12 MB`** (`-5.23 MB` vs unchunked `44.35 MB`, beating `v0.3.2`) while speeding up CUDA Graph **1.41×–1.47×** (`fp64`: `0.607 -> 0.430 ms`, within `1.2%` of unchunked), **2.08×–2.21×** (`fp32` `block_basis=True`: `0.280 -> 0.129 ms`), and **1.50× / 2.70×** on unsorted contiguous `fp64`/`fp32` vs `v0.3.4`'s `2 MiB` threshold |
| **Device-aware chunked `_BlockBandedBmmBwd` (`64 MiB` host, `v0.3.5`)** | macOS M1 Pro CPU `fp64` & MPS `fp32` (`block_basis=True`, `M=160..256, N=1024, B=64, D=7`) | Removes `v0.3.4`'s `2 MiB` CPU/MPS chunking penalty (`1.49×–2.05×` backward slowdown in `v0.3.4`), restoring **`1.79×`** CPU `fp64` speedup vs Fair SciPy and speeding up MPS `block_basis=True` **1.46×–1.84×** (`1.693 -> 0.918 ms` at `M=160`, `1.468 -> 1.007 ms` at `M=256`) |
| **AMP-gated `_NoAutocastMm` bypass (`v0.3.5`)** | macOS M1 Pro CPU small dense GEMM (`M=18, N=128, B=64, D=7`) | Eliminates `+4%–21%` wrapper overhead when autocast is inactive (`1t fp32`: `0.1685 -> 0.1572 ms`, matching plain `torch.mm` `0.1567 ms`) while preserving full `RTGEOMDL-143` inside-autocast backward parity on CPU, CUDA, and MPS |

### Short / Medium-Batch Packed 2D GEMM (`M=18, N=128, B=64`, macOS M1 Pro, `v0.3.3`)

| Backend & Precision | Speedup vs `v0.3.0` | Ratio vs Fair SciPy Dense |
| :--- | ---: | ---: |
| macOS M1 Pro CPU `fp32` (8 threads) | **5.39×** | `0.94×–1.13×` |
| macOS M1 Pro CPU `fp32` (1 thread) | **11.89×** | `0.94×–1.13×` |
| macOS M1 Pro CPU `fp64` | **2.88×** | `0.94×–1.13×` |
| macOS M1 Pro MPS `fp32` | **1.23×** | `0.94×–1.13×` |

---

## 4. Robotics Path-Planning Workloads (`v0.3.3`)

### A. 60-Epoch Policy Training (`mpd-splines` Style, RTX 4090)

| Metric | `rtgeomdl v0.3.3` | Baseline | Delta |
| :--- | ---: | ---: | :--- |
| Throughput | **`15,469 traj/s`** | `13,789 traj/s` | **+12.2%** vs baseline (`+20.7%` vs initial) |
| Validation collision-free (`val_cf`) | **`93.8%`** (best **`98.4%`**) | — | 60 epochs |
| Peak VRAM | **`13.2 MB`** | — | Constant |
| Host RSS growth (`ΔRSS`) | **`+0.07 MB`** | — | No leak |

### B. 50-Tick Online MPC Replanning (`M=48, N=256, B=16`)

| Metric | `rtgeomdl v0.3.3` | SciPy Baseline | Delta |
| :--- | ---: | ---: | :--- |
| RTX 4090 latency | **`16.01 ms/tick`** | — | **1.32×** faster than SciPy |
| 50-tick memory growth | **`+0.01 MB`** | `+483.85 MB` | No allocator accumulation |
| 220-tick continuous soak | **`ΔVRAM 0.00 MB / ΔRSS 0.00 MB`** | — | Flat steady-state memory |
| macOS M1 Pro CPU layer rebuild | **`0.303 ms`** | `0.699 ms` | **2.31×** faster |

### C. 3D Quadrotor Minimum-Snap (`deg=7, order=4`)

- **`fp64` 4th-derivative accuracy:** **`1.75e-17 ~ 2.02e-16`** vs **`7.6%` error** from finite differences.
- **True Snap energy:** **4.2× lower** than finite-difference optimization.
- **Runtime (`M=160` Banded CUDA Graph):** **`0.0434 ms`**.

### D. 14-DoF Dual-Arm Coordination + Self-Collision (Rational NURBS)

- **Objective loss:** **-8.8% ~ -13.0%** lower than polynomial B-splines at equal control-point count.
- **Peak VRAM (`M=160`):** **-11.9%** lower than Fair SciPy Dense.

!!! note "Domain Selection: Rational NURBS vs Polynomial B-Splines"
    In low-dimensional 2D planar mazes with a fixed parameter budget, adding polynomial control points outperforms adding rational weights. Use rational NURBS for high-DoF manipulation (such as 14-DoF dual-arm coordination) and exact conic or CAD geometry (circles, ellipses, revolved surfaces).

---

## 5. JAX CPU Performance (`rtgeomdl.jax`, `jit + value_and_grad`)

Measured on **macOS Apple M1 Pro** for 2D trajectory optimization (`B=16` and `B=64`):

| Precision | `B=16` | `B=64` | Speedup vs PyTorch CPU Packed 2D GEMM | Gradient Parity |
| :--- | ---: | ---: | ---: | :--- |
| `x32` (`float32`) | **`0.332 ms`** | **`0.799 ms`** | **2.85×–3.61× faster** | — |
| `x64` (`float64`) | **`0.398 ms`** | **`0.941 ms`** | **2.85×–3.61× faster** | **`3.1e-16`** |

---

## 6. Known Performance Constraints

1. **`validate_weights=True` host sync:** Adds **`1.33×` (`+0.32 ms`) on Apple MPS** and **`1.04×–1.43×` on CUDA eager**. Use `validate_weights=False` + `F.softplus(raw_w) + 1e-4` in training loops.
2. **Tier 2 batched weights:** Shared and distinct weights use Rust kernels in the development tree. See the measurements above for the tested shapes.
3. **Apple MPS `LBFGS(..., line_search_fn="strong_wolfe")`:** PyTorch's Strong Wolfe line search triggers repeated CPU–GPU scalar syncs on MPS. Use Adam/AdamW on MPS or run L-BFGS on CPU/CUDA.
4. **Core Geometry Suite:** For the 35-algorithm non-differentiable NumPy/Rust benchmark suite against `geomdl` and `scipy.interpolate`, see [`benchmarks/README.md`](https://github.com/kye9216789/rtgeomdl/blob/main/benchmarks/README.md).

## Comparing weighted derivative losses

For a Torch curve layer with `deriv_order=2`, split the derivative axis
once when all three orders feed the same training step.

```python
position, velocity, acceleration = layer(controls).unbind(dim=-2)
loss = (position.square().mean() + 0.1 * velocity.square().mean()
        + 0.01 * acceleration.square().mean())
loss.backward()
```

This keeps each order's reduction and weight. On a CPU sample of shape
`(4, 57, 3, 7)`, Torch 2.16 attributed 57,456 bytes to three FP32
`select_backward` calls with indexing and 19,152 bytes to one stack with
`unbind`. These are operator allocation totals, not peak memory or
end-to-end speedups. The outputs of `unbind` are views. Avoid in-place edits.

Run `OMP_NUM_THREADS=1 python benchmarks/bench_backward_cpu.py --gate --compare-unbind`
with the Torch and SciPy extras to compare both formulations on the same
inputs. The JSON includes raw samples, median, p95 and absolute differences
from the indexed dense reference. Omit `--compare-unbind` for the original
indexed and contiguous workloads.
