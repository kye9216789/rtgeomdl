# Differentiable NURBS

`rtgeomdl` provides a pure-Rust analytic differentiation engine (`rtgeomdl_core::diff`, `#![forbid(unsafe_code)]`) and optional autograd bridges for PyTorch (`rtgeomdl.torch`) and JAX (`rtgeomdl.jax`).

This guide covers **rtgeomdl 0.5.3**. For fixed grids, Tier 1 supports
higher-order differentiation. For variable sample locations, projection and
linear least squares, Tier 2 provides first-order derivatives, with device-resident
paths for eligible CUDA/MPS/JAX workloads and host fallback where available. Within
the `64 MiB` per-axis operator cache, `fit_curve_lsq_with_plan` and
`fit_surface_lsq_with_plan` run device-resident and support exact higher-order
autograd (`create_graph=True` on PyTorch; `custom_jvp` on JAX).
Eligible [dynamic Torch CUDA curves and surfaces](api/torch.md#dynamic-evaluation)
use device computation after synchronous validation (including fused Triton
kernels for paired `eval_surface`).
At a projection tie or a change of active constraints, the selected branch
can change and a classical derivative need not exist.

For trajectory constraints and fixed-budget solving, see
[batched optimization](api/optim.md). To inspect optional CUDA fusion or
a fallback, use the [Torch backward callback](api/torch.md#inspect-a-curve-backward-pass)
in eager mode.

---

## Installation

For the source APIs below, run `python -m pip install ".[torch]"` or
`python -m pip install ".[jax]"` from the repository root with standard CPython 3.10–3.13
and Rust installed. The following commands install the latest compatible release.

```bash
pip install "rtgeomdl[torch]"        # PyTorch >= 2.4 (CPU, CUDA, Apple MPS)
pip install "rtgeomdl[jax]"          # JAX >= 0.4.38 (CPU; installs CPU-only jaxlib on Linux)
pip install "rtgeomdl[jax-cuda12]"   # JAX >= 0.4.38 on Linux NVIDIA CUDA 12
pip install "rtgeomdl[jax-cuda13]"   # JAX >= 0.8.0 on Linux NVIDIA CUDA 13
```

The `[jax]` extra requires `scipy>=1.13`. Core and `[torch]` do not require SciPy. On Linux, `[jax-cuda12]` supports Python 3.10+ and `[jax-cuda13]` requires Python 3.11+. Selecting `[jax-cuda13]` on Python 3.10 installs no extra dependencies.

Neither `torch` nor `jax` is a required dependency. The NumPy bindings include analytic VJP/JVP functions. Rust users need the `diff` feature, which is enabled by default.

---

## API Selection Matrix

| Use Case | API | Differentiable Inputs | Execution & Compilers | AD Order | Key Contracts |
| :--- | :--- | :--- | :--- | :---: | :--- |
| Fixed evaluation grid `(u, v)`; neural decoders, PINNs, batched GPU/MPS training, HVP/Hessians | **Tier 1:**<br>Torch: `NurbsCurveLayer`, `NurbsSurfaceLayer`<br>JAX: `make_curve_eval_fn`, `make_surface_eval_fn` | `ctrlpts`, `weights` | Native CPU, CUDA, Apple MPS; `torch.cuda.graph`, `torch.compile(fullgraph=True)`, `torch.func.vmap`; `jax.jit`, `jax.vmap`, `jax.lax.scan` | 1st & 2nd | Dtype-aware `block_basis` (Torch); `persistent=False` (`state_dict() == {}`); autocast-safe forward & backward (`v0.3.4`) |
| Sparse B-spline linear operators (non-rational) | **Sparse Basis:**<br>SciPy: `basis_matrix`<br>Torch: `basis_matrix_torch_csr`<br>JAX: `basis_matrix_jax_bcoo` | `ctrlpts` (via sparse matmul) | Torch CPU/CUDA eager only; JAX BCOO; SciPy CSR | Framework native | `basis_matrix_torch_csr` raises `NotImplementedError` on MPS and `RuntimeError` during CUDA Graph capture |
| Differentiate w.r.t. evaluation parameters `(u, v)` | **Tier 2 Eval:**<br>`eval_curve`, `eval_curve_ders`, `eval_surface`, `eval_surface_grid` | `u`, `v`, `ctrlpts`, `weights` | Torch: checked CUDA curves and surfaces (fused Triton for eligible paired `eval_surface`, deterministic backward fallback) or host Rust `f64` VJP<br>JAX: [checked dynamic curves and surfaces](api/jax.md#dynamic-evaluation) or host callbacks | 1st (`create_graph=True` raises `NotImplementedError`) | Batch dimensions broadcast, including empty batches. Shared and per-item weights are supported. |
| Point-to-NURBS distance loss (Chamfer, obstacle clearance) | **Tier 2 Distance:**<br>`project_curve_distance`, `project_surface_distance` | `targets`, `ctrlpts`, `weights` | Torch: CUDA curve projection; CUDA (fused Triton, CUDA Graph capture-safe) and MPS (`float32`) surface projection; host fallback otherwise<br>JAX: pure-JAX device-resident (zero callbacks on eligible non-empty batches) or host callback | 1st | **Broadcast batch dimensions**; Envelope theorem; Clarke zero subgradient at $d = 0$ if `squared=False` |
| Foot-point coordinates $C(u^*)$ or parameters $(u^*, v^*)$ in loss | **Tier 2 Projection:**<br>`project_curve`, `project_surface` | `targets`, `ctrlpts`, `weights` | Torch: CUDA curve projection; CUDA (fused Triton, CUDA Graph capture-safe) and MPS (`float32`) surface projection; host fallback otherwise<br>JAX: pure-JAX device-resident (zero callbacks on eligible non-empty batches) or host callback | 1st | **Broadcast batch dimensions**; 4-state KKT-IFT with zero-`NaN` boundary, kink, and focal-point masking |
| Differentiable linear B-spline LSQ fitting | **Tier 2 LSQ:**<br>`fit_curve_lsq`, `fit_surface_lsq`, `*_with_plan` | `points` / `grid` | Cached fixed plans run on CPU/MPS/CUDA (PyTorch) and CPU/GPU (JAX). Inferred parameters or knots and oversized operators require the host. | Higher-order on cached plans, first-order on the host bridge | Supply parameters and knots on every axis to select a fixed plan. `*_with_plan` accepts arbitrary leading batches including `B=0`. |
| Framework-free optimization (SciPy `L-BFGS-B`, IPOPT, Rust) | **Core VJP/JVP:**<br>`curve_eval_vjp`, `project_curve_distance_vjp`, `CurveLsqDiffPlan`, etc. | `u`, `v`, `ctrlpts`, `weights`, `targets`, `points` | Pure Rust / NumPy CPU `float64` | 1st (JVP + VJP) | No PyTorch or JAX dependency |

---

## Two-Tier Architecture

```mermaid
flowchart TB
    subgraph T1["Tier 1: Fixed-Parameter Accelerator Layers (1st & 2nd-Order AD)"]
        B["Precompute exact basis via basis_matrix_csr"] --> M["Dtype-Aware Dispatch: Packed 2D GEMM or Single-bmm Permuted Block-Banded SpMM (block_basis='auto'|True|False)"]
        M --> R["Packed Homogeneous Eval + Leibniz Quotient (deriv_order >= 0)"]
    end

    subgraph T2["Tier 2 & Core: Analytic Rust Kernels (1st-Order AD, float64)"]
        E["Eval / Ders VJP & JVP (batched, B=0, shared or per-item weights)"]
        P["Projection: Envelope Theorem + 4-State KKT-IFT (batched)"]
        L["Differentiable Linear LSQ (exact implicit VJP + *_with_plan)"]
    end

    T1 -->|"Host basis setup · framework contractions"| Acc["PyTorch (CPU/CUDA/MPS) & JAX (jit/vmap)"]
    T2 -->|"Device-resident (LSQ plan / CUDA-MPS proj / JAX proj) & host Rust f64 fallback"| Acc
```

---

## Backend and Feature Compatibility Matrix

Native support below refers to framework contractions. See the
[execution table](api/index.md#where-public-operations-run) for host setup,
conditional transfers and CPU callbacks. Graph capture and compilation
require a compatible prebuilt plan and workload.

| Capability | Tier 1 PyTorch | Tier 1 JAX | Tier 2 PyTorch | Tier 2 JAX |
| :--- | :---: | :---: | :---: | :---: |
| CPU `float32` / `float64` | Yes | Yes (`x32` / `x64`) | Yes | Yes (`x32` / `x64`) |
| NVIDIA CUDA | Native | Native (`jax-cuda12`/`13`) | Device-resident: checked `eval_*` (Triton scattered `eval_surface`), `project_curve*`, `project_surface*` (Triton), cached `fit_*_lsq_with_plan`; host `f64` fallback | Pure-JAX device-resident: checked `eval_*`, `project_curve*`, `project_surface*`, cached `fit_*_lsq_with_plan`; host `pure_callback` only with a local CPU |
| Apple Silicon MPS | Native (`fp32`/`fp16`/`bf16`; no `fp64`) | N/A | Device-resident `project_surface*` (incl. deterministic mode) and cached `fit_*_lsq_with_plan` (`fp32`); host bridge otherwise | N/A |
| `torch.cuda.graph` | Yes (`validate_weights=False`) | N/A | `project_surface*` (after warmup) & cached `fit_*_lsq_with_plan`; No for others | N/A |
| `torch.compile(fullgraph=True)` | Yes (`validate_weights=False`) | N/A | Cached `fit_*_lsq_with_plan` (`<= 64 MiB` per axis); `ConvexHullBounds.violations_and_energy` & `scale_derivatives` (device tensor duration); graph break otherwise | N/A |
| `torch.func.vmap` / `jax.vmap` | Yes (`validate_weights=False`) | Native | No | Mapped curves, surfaces, projections, and cached `fit_*_lsq_with_plan`; sequential callbacks otherwise |
| `torch.amp.autocast` (fwd + bwd inside block) | Yes (`v0.3.4`, CPU/CUDA/MPS) | N/A | Host `f64` (except device-resident ops) | N/A |
| 2nd-order AD (`create_graph=True`, `jax.hessian`) | Yes | Yes | Yes for cached fixed plans, including `fit_*_lsq` with explicit parameters and knots on all axes. Other paths raise `NotImplementedError`. | Cached fixed plans (including explicit `fit_*_lsq`) use `custom_jvp`. Host fits and projection use first-order `custom_vjp`. |
| Arbitrary leading batch `(*batch, ...)` & `B=0` | Yes | Yes | `eval_*`: Yes<br>`project_*`: Yes<br>`fit_*_with_plan`: Yes (`B=0` included)<br>`fit_*_lsq`: No | `eval_*`: Yes (traced empty validation requires a local CPU)<br>`project_*`: Yes<br>`fit_*_with_plan`: Yes (`B=0` included)<br>`fit_*_lsq`: No |

---

## Operational Contracts (`v0.5.0`)

### 1. `block_basis` Dispatch and Automatic Re-Planning (`RTGEOMDL-145`)

`NurbsCurveLayer` and `NurbsSurfaceLayer` accept `block_basis: bool | Literal["auto"] = "auto"`:

- **`block_basis="auto"` (default):** Plans the Torch fallback by accumulation precision. Eligible CUDA curves may use Triton before this plan runs.
  - `float32` accumulation (`float32`, `float16`, `bfloat16`): uses packed 2D dense GEMM if `n_ctrl <= 256` and `N * (deriv_order + 1) * n_ctrl <= 1_048_576` (`4 MiB`).
  - `float64` accumulation: uses packed 2D dense GEMM if `n_ctrl <= 128` and `N * (deriv_order + 1) * n_ctrl <= 262_144` (`2 MiB`).
  - Above either limit, the planner tries fixed-width BMM, variable-width blocks or chunked contraction.
  - Calling `.float()` or `.double()` on an `"auto"` layer re-plans buffers inside `_apply` automatically without adding persistent keys to `state_dict()`.
- **`block_basis=False`:** Prefers packed 2D dense GEMM up to `4_194_304` elements; falls back to chunked contraction above that limit.
- **`block_basis=True`:** Prefers block-banded SpMM when block limits hold (`<= 64` blocks and `<= 2_097_152` elements); falls back to dense or chunked contraction otherwise.
- Passing any value other than `"auto"`, `True`, or `False` (including integers `0` or `1`) raises `ValueError`.
- CPU curve backward may pack ordered, unpadded batches one window at a time. Legacy batched cotangents use BMM. See the [curve layer notes](api/torch.md) for gradient layout, dtype and batch restrictions and [measured timings](benchmarks.md) for workload details.

### 2. Checkpoints and `state_dict()` (`RTGEOMDL-141`)

All precomputed buffers on `NurbsCurveLayer` and `NurbsSurfaceLayer` are registered with `persistent=False`.

- **`layer.state_dict()` is `{}` (empty).**
- Persist layer constructor metadata `(knots, degree, params, deriv_order, ...)` separately from `model.state_dict()`.
- Reconstruct the layer from saved metadata before calling `model.load_state_dict(...)`.
- **Migrating `<= v0.3.2` checkpoints:** Checkpoints saved with `rtgeomdl <= 0.3.2` contain 4 or more legacy buffer keys per NURBS layer. Load them with `strict=False`:

```python
missing, unexpected = model.load_state_dict(old_state_dict, strict=False)
```

Within `v0.3.3+`, `load_state_dict(..., strict=True)` succeeds across re-gridded or sorted/unsorted layers.

### 3. Mixed Precision (`float16`, `bfloat16`), `out_dtype`, and `torch.amp.autocast` (`RTGEOMDL-143`)

- **Autocast-safe forward and backward (`v0.3.4` / `v0.3.5`, `RTGEOMDL-143`, `RTGEOMDL-155`):** When outer `torch.amp.autocast` is active, Tier 1 wraps dense `torch.mm`/`torch.matmul` contractions in double-backward-safe `_NoAutocastMm` / `_NoAutocastMatmulLeft2D` and guards all custom contraction kernels with `torch.amp.autocast(..., enabled=False)`. When outer autocast is inactive, dense contractions call plain `torch.mm`/`torch.matmul` directly with zero wrapper overhead (`RTGEOMDL-155`). Calling `.backward()` inside `torch.amp.autocast("mps" | "cuda" | "cpu", dtype=...)` keeps `float32` master parameter gradients finite and avoids `index_add_`/`addmm_` dtype mismatch errors. (On `v0.3.3`, calling `.backward()` inside `autocast("mps", dtype=torch.float16)` produced `w.grad = NaN`; upgrade to `v0.3.4+`.)
- **High-order `float16` overflow (`deriv_order >= 2`):** Spline derivatives scale as $O(p^k / h^k)$. Rational `deriv_order >= 2` and high-degree non-rational derivatives (such as `deg=7, deriv_order=4`) exceed `float16`'s maximum finite value (`65,504`) and overflow to `inf`.
- **`out_dtype=torch.float32` (or `jnp.float32`):** Keeps the **forward** output tensor in `float32` at zero extra compute. It does not change the dtype of backward gradients for parameters stored in `float16`.
- **Training with large derivatives (RTGEOMDL-236)** — Keep trainable controls and weights in FP32. Autocast and loss scaling cannot increase the range of an FP16 leaf gradient. A finite FP32 output can still yield an infinite FP16 gradient, especially when summing derivatives across samples or sharing weights across a batch. Gradients are never clipped to fit the leaf.

For example, create the FP32 parameters **before** constructing the optimizer and pass them directly to the layer. Casting an FP16 parameter inside the forward pass still sends its gradient back to the FP16 leaf.

```python
ctrl = torch.nn.Parameter(initial_ctrl.detach().float())
weights = torch.nn.Parameter(initial_weights.detach().float())
optimizer = torch.optim.Adam([ctrl, weights])
with torch.amp.autocast(ctrl.device.type, dtype=torch.float16):
    loss = layer(ctrl, weights).sum()  # layer configured with out_dtype=torch.float32
loss.backward()
```

### 4. Positive Weights and `validate_weights` (`RTGEOMDL-133`, `RTGEOMDL-363`)

Every rational weight must satisfy $0 < w_i < \infty$.

- **`validate_weights=False` (default):** Skips the weight-validation synchronization. Compatible with `torch.cuda.graph`, `torch.compile(fullgraph=True)`, and `torch.func.vmap`/`jvp`. Enforce positivity via `weights = F.softplus(raw_w) + 1e-4`.
- **`validate_weights=True` (eager-only):** Runs a single-pass `torch.aminmax(weights)` check and raises `ValueError` if any weight is `<= 0`, `NaN`, or `Inf`.
  - Raises `RuntimeError` immediately before syncing if invoked inside `torch.cuda.graph` capture, `torch.compile`, or `torch.func` transforms (`vmap`/`jvp`).
  - Adds host-sync overhead on ordinary eager layers (`1.33×` / `+0.32 ms` on Apple MPS; `1.04×–1.43×` on CUDA eager).
  - **Apple MPS clustered surface grids (`v0.5.0`):** Because `validate_weights=False` skips host weight checks, MPS callers on clustered rational grids use tiled evaluation (`347.58 ms` on `384²` clustered grids). Explicitly passing `validate_weights=True` unlocks the host-checked factored fast path (**`3.14 ms` median, `p95=3.17 ms`** on `f474a6a1`). CPU retains the fast factored path (**`~6.4 ms`**) in both modes. `make_surface_eval_fn` (JAX) has no validation flag.

### 5. Tier 2 Batching, Return Order, and Platform Limits

- **Tier 2 `eval_*` weights:** Curve weights end in `(M,)` and surface weights in `(Nu, Nv)`. Leading dimensions broadcast with the control batch. The host path can pack shared weights and uses batched Rust evaluation for distinct weights. Gradients sum over broadcast axes back to each input shape. Evaluation parameters are shared across the batch. For fixed samples and higher derivatives of the loss, choose Tier 1.
- **Tier 2 `project_*` batching** broadcasts leading dimensions of targets `(..., N_targets, D)`, controls `(..., M, D)` or `(..., Nu, Nv, D)`, and optional weights `(..., M)` or `(..., Nu, Nv)`. All four projection and distance functions can share one geometry across target batches.
- **Tier 2 `fit_*_lsq` return order:**
  - `fit_curve_lsq` returns `(ctrlpts, knots, params)`.
  - `fit_surface_lsq` returns `(ctrlpts, knots_u, knots_v, params_u, params_v)`.
  - Both propagate exact implicit gradients through `chord`, `centripetal`, and `uniform` auto-parameterization, auto-generated knots, and `smoothing_lambda`.
- **Tier 2 `create_graph=True`.** Cached fixed-plan LSQ (`<= 64 MiB` per axis) supports `create_graph=True`. This includes `fit_curve_lsq` with explicit `params` and `knots` and `fit_surface_lsq` with both on each axis. PyTorch raises `NotImplementedError` for higher-order derivatives through `eval_*`, `project_*` and host LSQ paths (inferred parameters or knots, or oversized plans).
- **`torch.compile(fullgraph=True)` scope:** Verified across fixed layers (`validate_weights=False`), cached `fit_curve_lsq_with_plan` / `fit_surface_lsq_with_plan`, `ConvexHullBounds.violations_and_energy`, and `ConvexHullBounds.scale_derivatives` when durations are finite positive device tensors. Changing Python `float` durations in `scale_derivatives` fail `fullgraph=True` on the `math.isfinite` guard at `python/rtgeomdl/optim/bounds.py:673`.
- **JAX projection.** Concrete eager calls reject nonfinite targets with `NurbsError`. Only eligible nonempty device projection handles traced invalid rows without callbacks, using a detached first control point to mask outputs to `NaN` and isolate shared control and weight gradients. Ineligible geometry (e.g. degree 9) uses host `pure_callback`, which rejects nonfinite targets and requires a local CPU. See [JAX mode and transform semantics](api/jax.md#jax-mode-transform-semantics-v050) for empty-batch validation.
- **Apple MPS limits:** MPS does not support `torch.float64` (`TypeError`) or sparse CSR (`basis_matrix_torch_csr` raises `NotImplementedError`). PyTorch's `LBFGS(..., line_search_fn="strong_wolfe")` triggers repeated host syncs on MPS; use Adam/AdamW on MPS or run L-BFGS on CPU/CUDA.

### 6. GPU Usage, Break-Even & Residency Guide (`v0.5.0`)

Measured on **macOS arm64 M1 Pro** (`Python 3.12.9`, `PyTorch 2.16.0`, `JAX 0.12.1`, `PYTORCH_ENABLE_MPS_FALLBACK=0`) and **Linux RTX 4090** (`Python 3.12.3`, `PyTorch 2.16.0+cu132`, `Triton 3.9.0`, `JAX 0.12.1`, driver `610.88`), plus isolated floor smokes at `torch 2.4.0` and `jax 0.4.38`. Note that a `64 MiB` per-axis operator admission limit governs fixed-plan LSQ device caching; it is not a cap on total cached memory. JAX host fallbacks require a local CPU (`JAX_PLATFORMS=cuda,cpu` or `cpu`). CPU-free `JAX_PLATFORMS=cuda` rejects oversized plans, fits that infer parameters or knots, and ineligible projection geometry.

#### Measured Speedup & Break-Even Summary (`RTGEOMDL-230`)

| Workload | Platform & Mode | Result | Break-Even / Guidance |
| :--- | :--- | :--- | :--- |
| Batched fixed-plan LSQ (`B=16 / 64`) | Apple M1 Pro MPS (`fp32`) | **`18.55×–94.83×`** vs stacked `v0.4.1` host loop (`curve B=64`: `60.47 → 0.64 ms`) | Eager won at both sampled sizes. `torch.compile(fullgraph=True)` broke even after ~7,022 iterations (curve `B=16`) and ~10,781 (surface `B=64`). No observed break-even for curve `B=64` or surface `B=16`. |
| Batched fixed-plan LSQ (`B=16 / 64`) | RTX 4090 CUDA (`fp32`) | **`3.51×–13.03×`** vs stacked `v0.4.1` host loop (`surface B=64`: `15.14 → 1.16 ms`) | Eager won at both sampled sizes. Compile break-even was ~5,017–24,663 iterations cold (`B=16`) and 2.8–10.9 with reused graphs (`B=64`). |
| `BatchedALMSession(use_cuda_graph=True)` | RTX 4090 CUDA (`fp32`) | **`8.34×–12.41×`** vs eager replay (`0.00e+00` diff) | Break-even **`< 1` replay** (`0.02–0.07` replays); CUPTI `HtoD=0 / DtoH=0 / sync=0` |
| Surface projection (`CUDA Graph`) | RTX 4090 CUDA (FP32 inputs, FP64 working precision) | **`2.9×–9.5×`** vs eager (`19.7×` vs `v0.4.1` at `rat N=4096`: `29.89 → 1.52 ms`) | Warm once eagerly before capture; eager beats CPU at `N >= 1024` (`rat`) / `N=4096` (`poly`) |
| Dynamic eval (`N=32..4096`) | RTX 4090 CUDA (`fp32`) | Flat `~2.0–5.2 ms` eager dispatch (`1.46×` faster than `v0.4.1` at `curve N=16384`) | Use Rust CPU for small `N <= 4096` unless GPU residency is required |
| Eager `project_surface` and `project_surface_distance` (`N=1..4096`) | Apple M1 Pro MPS (`fp32`) | `301–1,021 ms` default / `385–1,234 ms` deterministic (`a4315b55`; deterministic overhead `+11.3%–46.0%`) | Prefer explicit CPU (`0.16–12.30 ms`) when GPU residency is not required. |
| 500-iter MPS & CUDA leak soak | M1 Pro MPS & RTX 4090 CUDA | **`Δ 0 B`** live memory across all tested loops | Zero observed leaks over 500 consecutive iterations |

#### Calibrated CUPTI Residency Proof (RTX 4090, Single Session)

| Region | `HtoD` | `DtoH` | `sync` | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `CALIB` (positive control) | `1` | `1` | `3` | Confirms profiler captures transfers & syncs |
| `WORK_TRAIN_100` (100-step fixed rational training) | `0` | `0` | `0` | Zero-transfer capturable Adam loop |
| `WORK_COMPILED_PIPE` (`fullgraph=True` LSQ+Layer+Bounds) | `0` | `0` | `0` | Zero-transfer compiled pipeline |
| `WORK_ALM_GRAPH` (`BatchedALMSession(use_cuda_graph=True)`) | `0` | `0` | `0` | Zero-transfer CUDA Graph replay (`DtoD=2`) |
| `WORK_PROJ_PUBLIC` (eager `project_surface`) | `0` | `1` | `1` | Honest count: eager `_check_device_ok` scalar validation sync |

#### Known Precision & Overhead Trade-Offs

- **FP32 rational centering overhead (`F3`).** Non-rational layers bypass rational weight centering. Compared with `v0.4.1`, CPU overhead was `+30.8%` to `+109.0%` for ordinary and tiny rational layers and `+30.5%` for the `16×256` surface. MPS results varied by shape (`curve_ord +36.4%`, `surf_tiny +45.8%`, `surf_rect_16x256 +37.9%`, `surf_384_uniform -36.8%`).
- **Near-contact distance gradients on MPS (RTGEOMDL-364).** In 0.5.2, the FP32 backward pass for unsquared distance uses a signed unit normal at regular interior points on 3D surfaces when the projection residual is nearly normal and its sign is reliable. This limits the effect of tangential roundoff near contact. Boundary points and ill-conditioned patches retain the residual-based rule. The correction does not define a unique distance gradient at exact contact.

#### Explicitly Deferred from `v0.5.0` (P2 / Post-Release)

- **`RTGEOMDL-226`** (GPU rational surface batch fitting — nonlinear LM damping/retry not covered by fixed linear plans).
- **`RTGEOMDL-228`** (GPU uniform tessellation — one-sided seam/break topology and readback costs require a consumer workload).
- **Metal kernel fusion for eager MPS projection** and **`optim` ALM/L-BFGS kernel-launch reduction** are post-release planning targets.

#### Reproducible Device Gate Commands

```bash
uv run --no-sync python scripts/require_tests.py mps
uv run --no-sync python scripts/require_tests.py cuda
uv run --no-sync python scripts/require_jax_cuda_tests.py
```

---

## Tutorials

### PyTorch Tier 1 (1st & 2nd-Order AD)

```python
import numpy as np
import torch
import torch.nn.functional as F
from rtgeomdl.torch import NurbsCurveLayer

knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
u_grid = np.linspace(0.0, 1.0, 64, dtype=np.float64)

layer = NurbsCurveLayer(
    knots,
    degree=2,
    params=u_grid,
    deriv_order=2,
    dtype=torch.float64,
    block_basis="auto",
)

ctrlpts = torch.tensor(
    [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
    dtype=torch.float64,
    requires_grad=True,
)
raw_w = torch.zeros(3, dtype=torch.float64, requires_grad=True)
weights = F.softplus(raw_w) + 1e-4

ders = layer(ctrlpts, weights)  # shape: (64, 3, 2) -> [C(u), C'(u), C''(u)]
loss = (ders[:, 0, :].norm(dim=-1) - 1.0).pow(2).mean() + 1e-3 * ders[:, 2, :].pow(2).mean()

(g_p,) = torch.autograd.grad(loss, ctrlpts, create_graph=True)
g_p.pow(2).sum().backward()
```

### PyTorch Tier 2 (Projection Distance and Linear LSQ)

```python
import numpy as np
import torch
from rtgeomdl.torch import fit_curve_lsq, project_curve_distance

knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
ctrlpts = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=torch.float64, requires_grad=True)
weights = torch.tensor([1.0, np.sqrt(0.5), 1.0], dtype=torch.float64, requires_grad=True)

targets = torch.randn(32, 2, dtype=torch.float64, requires_grad=True)
dist_sq = project_curve_distance(targets, ctrlpts, knots, degree=2, weights=weights, squared=True)
dist_sq.mean().backward()

t = np.linspace(0.0, 1.0, 20, dtype=np.float64)
noisy_pts = torch.tensor(np.column_stack([t, np.sin(3.0 * t)]), dtype=torch.float64, requires_grad=True)
fitted_ctrlpts, fitted_knots, fitted_params = fit_curve_lsq(
    noisy_pts, degree=3, num_ctrlpts=8, method="centripetal", pin_endpoints=True, smoothing_lambda=1e-2
)
fitted_ctrlpts.pow(2).sum().backward()
```

### JAX Tier 1 and Tier 2 (`jit` + `grad`)

```python
import jax
import jax.numpy as jnp
import numpy as np
from rtgeomdl import jax as rtj

jax.config.update("jax_enable_x64", True)

knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
eval_fn = jax.jit(
    rtj.make_curve_eval_fn(knots, degree=2, params=np.linspace(0.0, 1.0, 64), deriv_order=1)
)

ctrlpts = jnp.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=jnp.float64)
weights = jnp.array([1.0, np.sqrt(0.5), 1.0], dtype=jnp.float64)

grad_p, grad_w = jax.grad(lambda p, w: jnp.sum(eval_fn(p, w) ** 2), argnums=(0, 1))(ctrlpts, weights)

targets = jnp.array([[0.3, 0.4], [1.4, 0.9]], dtype=jnp.float64)
g_x, g_p, g_w = jax.jit(
    jax.grad(
        lambda x, p, w: jnp.sum(rtj.project_curve_distance(x, p, knots, 2, w, squared=True)),
        argnums=(0, 1, 2),
    )
)(targets, ctrlpts, weights)

t = np.linspace(0.0, 1.0, 20, dtype=np.float64)
noisy = jnp.asarray(np.column_stack([t, np.sin(3.0 * t)]), dtype=jnp.float64)
g_noisy = jax.grad(lambda q: jnp.sum(rtj.fit_curve_lsq(q, 3, 8, method="chord")[0] ** 2))(noisy)
```

### Framework-Free NumPy + SciPy `L-BFGS-B`

```python
import numpy as np
from scipy.optimize import minimize
import rtgeomdl as rg

degree = 3
n_ctrl = 7
knots = rg.generate_uniform_knots(degree, n_ctrl)
start = np.array([0.0, 0.0], dtype=np.float64)
end = np.array([4.0, 0.0], dtype=np.float64)
obstacles = np.array([[2.0, 0.0]], dtype=np.float64)
min_radius = 0.8
u_sample = np.linspace(0.0, 1.0, 64, dtype=np.float64)

def assemble_ctrlpts(x_flat: np.ndarray) -> np.ndarray:
    inner = x_flat.reshape(n_ctrl - 2, 2)
    return np.ascontiguousarray(np.vstack([start, inner, end]), dtype=np.float64)

def obj_and_grad(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
    ctrl = assemble_ctrlpts(x_flat)
    curve = rg.NurbsCurve(degree, ctrl, knots)

    smooth_weight = 1e-2
    ders = curve.eval_ders_batch(u_sample, 2)
    accel = ders[:, 2, :]
    smooth_loss = float(smooth_weight * np.mean(np.sum(accel * accel, axis=-1)))
    grad_ders = np.zeros_like(ders)
    grad_ders[:, 2, :] = (2.0 * smooth_weight / len(u_sample)) * accel
    smooth_vjp = rg.curve_eval_ders_vjp(curve, u_sample, 2, grad_ders)

    proj = curve.project_points_batch(obstacles)
    pen = np.maximum(0.0, min_radius - proj.distances)
    obs_loss = float(50.0 * np.sum(pen * pen))
    grad_d = np.ascontiguousarray(-100.0 * pen, dtype=np.float64)
    obs_vjp = rg.project_curve_distance_vjp(curve, obstacles, proj.params, grad_d, squared=False)

    total_grad_ctrl = smooth_vjp.grad_ctrlpts + obs_vjp.grad_ctrlpts
    return smooth_loss + obs_loss, total_grad_ctrl[1:-1].ravel().copy()

x0 = np.column_stack([np.linspace(0.6, 3.4, n_ctrl - 2), np.full(n_ctrl - 2, 0.15)]).ravel()
res = minimize(obj_and_grad, x0, jac=True, method="L-BFGS-B")
opt_curve = rg.NurbsCurve(degree, assemble_ctrlpts(res.x), knots)
clearance = opt_curve.project_points_batch(obstacles).distances[0]
assert clearance > 0.75
```

---

## Mathematical and Singular-Set Contracts

All differentiation kernels prevent `NaN` and `Inf` propagation on singular geometries:

1. **Rational Higher-Order Derivatives (`deriv_order > degree`):**
   Polynomial B-spline basis functions vanish for $k > p$, while rational derivatives $C^{(k)}(u)$ remain nonzero for all $k > p$ via the Leibniz quotient recurrence:
   $$
   C^{(k)}(u) = \frac{1}{w(u)} \left( A^{(k)}(u) - \sum_{i=1}^{k} \binom{k}{i} w^{(i)}(u)\, C^{(k-i)}(u) \right)
   $$
   Both Rust (`curve_eval_ders_vjp` / `jvp`) and Tier 1 PyTorch/JAX layers propagate exact adjoints through the full recurrence.

2. **Projection Distance via Envelope Theorem (`project_*_distance`):**
   For $f(x, \theta) = \min_{u} \|C(u; \theta) - x\|_2^2$:
   $$
   \nabla_x f = 2\bigl(x - C(u^*)\bigr), \qquad \nabla_\theta f = 2\bigl(C(u^*) - x\bigr)^\top \partial_\theta C(u^*)
   $$
   When $d = \|C(u^*) - x\|_2 \le 10^{-14} \cdot \text{scale}$ and `squared=False`, the kernel returns the Clarke zero subgradient (`0.0`).

3. **Foot-Point and Parameter Sensitivity via 4-State KKT IFT (`project_curve`, `project_surface`):**
   - **Active boundaries** ($u^* \in \{u_{\min}, u_{\max}\}$ or surface edges/corners): parameter sensitivity is zeroed along the active constraint face (`clamped`, `clamped_u`, `clamped_v`).
   - **Interior $C^0$ kinks** (knot multiplicity $= p$): treated identically to active boundaries; one-sided derivatives use `Side::Right`.
   - **Interior $C^{-1}$ jumps** (knot multiplicity $\ge p + 1$): evaluates the actual closest branch (`Side::Left` or `Side::Right`).
   - **Degree-2 interior $C^1$ knots:** $C''$ (or $S_{uu}, S_{vv}$) has a jump discontinuity; IFT parameter sensitivity uses `Side::Right` while the Envelope distance gradient remains $C^1$-smooth.
   - **Focal points and medial axis:** When the reduced Hessian is singular or indefinite ($H = \|C'\|^2 + \langle C - x, C'' \rangle \le 0$), parameter sensitivity is zeroed and flagged in `singular`.

4. **Differentiable Linear LSQ (`fit_*_lsq*`, `CurveLsqDiffPlan`, `SurfaceLsqDiffPlan`):**
   - Backpropagates exact $\partial P / \partial Q$ through banded LU ($m = n, \lambda = 0$), banded Cholesky ($m > n$ or $\lambda > 0$, unpinned and endpoint-pinned), or `ThinQrPlan` ($\lambda \ge 10^{12}$).
   - `fit_curve_lsq` and `fit_surface_lsq` include the full implicit derivative through data-dependent parameterization, auto-generated knots, and `smoothing_lambda`.
   - `fit_curve_lsq_with_plan` and `fit_surface_lsq_with_plan` differentiate linearly at the plan's fixed `(params, knots)`.

---

## Pure-Rust Core API (`rtgeomdl_core`)

All analytic differentiation kernels are exported at the crate root of `rtgeomdl_core` behind the default `diff` Cargo feature (`default = ["parallel", "diff"]`; omit with `default-features = false` or `default-features = false, features = ["parallel"]` for minimal geometry-only Rust builds):

- **Evaluation & Derivatives:** `curve_eval_vjp`, `curve_eval_jvp`, `curve_eval_ders_vjp`, `curve_eval_ders_jvp`, `surface_eval_vjp`, `surface_eval_jvp`, `surface_eval_grid_vjp`, `surface_eval_ders1_vjp`
- **Projection:** `project_curve_distance_vjp`, `project_curve_vjp`, `project_surface_distance_vjp`, `project_surface_vjp`
- **Differentiable LSQ:** `CurveLsqDiffPlan`, `SurfaceLsqDiffPlan`
- **Result Types:** `CurveEvalVjp`, `SurfaceEvalVjp`, `ProjectDistanceVjp`, `CurveProjectVjp`, `SurfaceProjectVjp`
