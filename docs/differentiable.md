# Differentiable NURBS (PyTorch & JAX)

`rtgeomdl` ships a pure-Rust analytic differentiation engine (`rtgeomdl_core::diff`, `#![forbid(unsafe_code)]`) together with optional thin autograd bridges for **PyTorch** (`rtgeomdl.torch`) and **JAX** (`rtgeomdl.jax`).

## Installation

```bash
pip install "rtgeomdl[torch]"        # PyTorch >= 2.2
pip install "rtgeomdl[jax]"          # JAX >= 0.4.25 (CPU)
pip install "rtgeomdl[jax-cuda12]"   # JAX on Linux NVIDIA CUDA 12
pip install "rtgeomdl[jax-cuda13]"   # JAX on Linux NVIDIA CUDA 13
```

Neither `torch` nor `jax` is a hard dependency of `rtgeomdl`. Core users pay zero import or wheel overhead. On Linux CUDA hosts, `rtgeomdl[jax]` installs CPU-only `jaxlib`; use `rtgeomdl[jax-cuda12]` or `rtgeomdl[jax-cuda13]` to enable NVIDIA GPU execution.

---

## Two-Tier Architecture

Differentiable NURBS workloads split naturally into two execution tiers:

| Tier | Entry Points | Differentiable Inputs | Device / Compiler Support | Higher-Order AD | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 1** *(Fixed-parameter layers)* | **PyTorch:** `NurbsCurveLayer`, `NurbsSurfaceLayer`, `basis_matrix_torch_csr`<br>**JAX:** `make_curve_eval_fn`, `make_surface_eval_fn`, `basis_matrix_jax_bcoo` | Control points `P`, rational weights `w` | **Native CPU, CUDA, Apple Silicon MPS**; full `jax.jit` & `jax.vmap` (zero host callbacks) | **1st & 2nd order** (`gradgradcheck`, `jax.hessian`) | Neural shape decoders, PINNs, inverse design, batched GPU training loops |
| **Tier 2** *(Dynamic-parameter, projection & LSQ ops)* | `eval_curve`, `eval_curve_ders`, `eval_surface`, `eval_surface_grid`, `project_curve_distance`, `project_surface_distance`, `project_curve`, `project_surface`, `fit_curve_lsq*`, `fit_surface_lsq*` | Evaluation params `(u, v)`, control points `P`, weights `w`, target points `x`, fitting points `Q` | **PyTorch:** CPU / GPU tensors (bridges to Rust `f64` VJP on host)<br>**JAX:** `jax.pure_callback` (`vmap_method="sequential"`) + `jax.custom_vjp` (works inside `jax.jit` and `jax.vmap` via **CPU host** callbacks; not accelerator-native) | **1st order** | Dynamic parameter optimization, point-to-NURBS distance losses, differentiable CAD fitting layers |

Tier 1 precomputes exact banded B-spline basis tables of fixed width $p + 1$ per evaluation point using `rtgeomdl.basis_matrix_csr`, then evaluates curves and tensor-product surfaces via packed 2D GEMM (automatically selected up to `M <= 256` / `<= 1M` elements in `float32` and `M <= 128` / `<= 256K` elements in `float64`, with an optional `block_basis="auto" | True | False` override), zero-activation-memory batched `torch.bmm` block-banded GEMM (for larger control counts, including automatically permuted unsorted parameter sets via bijective `index_select`, batch-chunked low-VRAM backward on large separated-derivative gradients, and a variable-width fallback for heavily non-uniform knots), or chunked banded contraction (for very sparse/scattered queries) followed by the exact rational Leibniz quotient recurrence (supporting `deriv_order > degree` on rational curves). Because it avoids sparse-CSR backend restrictions, disables ambient `torch.amp.autocast` across both forward and backward contractions (CPU, CUDA, and MPS), and stores precomputed basis buffers at accumulation precision (`float32`/`float64`) with `persistent=False`, Tier 1 runs identically on CPU, CUDA (including `torch.cuda.graph` capture and `torch.compile(fullgraph=True)`), and Apple Silicon MPS (including deterministic mode), without polluting model `state_dict()` checkpoints.

> **Backend, Precision & Weight Notes**
> - **Sparse CSR (`basis_matrix_torch_csr`):** PyTorch does not support sparse CSR on Apple MPS (`NotImplementedError` is raised even when `device=None` under `torch.set_default_device("mps")`), and PyTorch's CUDA sparse CSR backward triggers host synchronization incompatible with `torch.cuda.graph` capture. Use `NurbsCurveLayer` / `NurbsSurfaceLayer` for MPS and CUDA Graphs.
> - **Checkpoints (`state_dict`), Dispatch & Compilation:** All precomputed basis, window, and permutation buffers on `NurbsCurveLayer` and `NurbsSurfaceLayer` are registered with `persistent=False` because they are deterministic functions of the layer constructor arguments (`knots`, `degree`, `params`) rather than learnable weights. `state_dict()` therefore stays empty (zero checkpoint bloat, seamless `load_state_dict(..., strict=True)` across sorted/unsorted or re-gridded evaluation layers). Pass `block_basis=True` or `block_basis=False` to override the dtype-aware `"auto"` dispatch between dense 2D GEMM and block-banded `torch.bmm`. For maximum GPU throughput at large `M`, wrap training steps with `torch.compile(fullgraph=True)` or `torch.cuda.graph` to amortize eager dispatch overhead.
> - **Rational weights (`w > 0`):** NURBS weights must be strictly positive (e.g., `F.softplus(raw_w) + 1e-4`). Tier 1 layers omit per-step host checks by default (`validate_weights=False`) to preserve `torch.compile(fullgraph=True)`, `torch.func.vmap`, and CUDA Graph compatibility. Passing `validate_weights=True` performs an **eager-only** single-pass `torch.aminmax` check that raises `ValueError` on non-positive or non-finite weights; calling a `validate_weights=True` layer inside `torch.cuda.graph` capture, `torch.compile`, or `torch.func.vmap` fails fast with `RuntimeError` before performing any host sync (avoiding CUDA stream-capture poisoning).
> - **`float16`, `autocast` & high-order derivatives (`deriv_order >= 2`):** Tier 1 disables ambient `torch.amp.autocast` inside both forward and backward contractions so `float32` master parameters remain finite even when `.backward()` is called inside `torch.amp.autocast("mps" | "cuda" | "cpu", dtype=...)`. True $k$-th spline derivatives scale as $O(p^k / h^k)$ and can exceed IEEE-754 `float16`'s maximum finite value (`65,504`) in outputs (e.g., non-rational `deg=7, deriv_order=4` minimum-snap trajectories or rational `deriv_order >= 2`). Pass `out_dtype=torch.float32` (or `out_dtype=jnp.float32` in JAX) to keep high-dynamic-range **forward** outputs in `float32` with zero extra compute. Note that `out_dtype=float32` protects the forward output tensor only: if trainable `ctrlpts`/`weights` parameters are themselves stored in `float16`, PyTorch/JAX still cast their backward parameter gradients back to `float16`, which can overflow on unscaled high-order losses. For end-to-end mixed-precision training with `deriv_order >= 2`, prefer `bfloat16` (exponent range `3.4e38`), `float32` master parameters under `torch.amp.autocast`, or explicit loss scaling (`torch.amp.GradScaler`).
> - **Tier 2 higher-order AD & batching:** Tier 2 PyTorch ops support 1st-order autograd only and raise `NotImplementedError` immediately when `create_graph=True` is requested (directing callers to Tier 1). Tier 2 `eval_curve`, `eval_curve_ders`, `eval_surface`, and `eval_surface_grid` accept arbitrary leading batch dimensions `(*batch, ...)` (including empty batches `B=0` and broadcast singleton weights `(1, N)`) in both `rtgeomdl.torch` and `rtgeomdl.jax` with a single host transfer; `project_*` and `fit_*` operate on unbatched `(M, D)` control grids in `v0.3.x`.

---

## PyTorch Quickstart (`rtgeomdl.torch`)

### Tier 1: GPU/MPS-Native Differentiable Curve & Surface Layers

```python
import numpy as np
import torch
from rtgeomdl.torch import NurbsCurveLayer, NurbsSurfaceLayer

knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
u_grid = np.linspace(0.0, 1.0, 64, dtype=np.float64)

# Supports arbitrary leading batch dims (..., n_ctrl, dim) and deriv_order >= 0
layer = NurbsCurveLayer(knots, degree=2, params=u_grid, deriv_order=1)

ctrlpts = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=torch.float64, requires_grad=True)
weights = torch.tensor([1.0, 0.7071067811865476, 1.0], dtype=torch.float64, requires_grad=True)

ders = layer(ctrlpts, weights)  # shape: (64, 2, 2) -> [C(u), C'(u)]
loss = (ders[:, 0, :].norm(dim=-1) - 1.0).pow(2).mean()
loss.backward()
```

### Tier 2: Differentiable Projection Distance & Linear LSQ Layer

```python
import numpy as np
import torch
from rtgeomdl.torch import fit_curve_lsq, project_curve_distance

# 1) Envelope-theorem point-to-curve distance gradient (no IFT linear solve needed)
targets = torch.randn(32, 2, dtype=torch.float64, requires_grad=True)
dist_sq = project_curve_distance(targets, ctrlpts, knots, degree=2, weights=weights, squared=True)
dist_sq.mean().backward()

# 2) Differentiable linear B-spline LSQ fitting (exact adjoint through banded LU / Cholesky)
t = np.linspace(0.0, 1.0, 20, dtype=np.float64)
noisy_pts = torch.tensor(np.column_stack([t, np.sin(3.0 * t)]), dtype=torch.float64, requires_grad=True)
fitted_ctrlpts, fitted_knots, fitted_params = fit_curve_lsq(
    noisy_pts, degree=3, num_ctrlpts=8, pin_endpoints=True, smoothing_lambda=1e-2
)
fitted_ctrlpts.pow(2).sum().backward()
```

For repeated fits with fixed `(params, knots)`, build a `rtgeomdl.CurveLsqDiffPlan` or `rtgeomdl.SurfaceLsqDiffPlan` once and pass it to `fit_curve_lsq_with_plan` / `fit_surface_lsq_with_plan` to reuse a single banded factorization across all forward and backward passes.

---

## JAX Quickstart (`rtgeomdl.jax`)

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

# Tier 1: pure JAX — jit, vmap, and 2nd-order derivatives all work natively
grad_p, grad_w = jax.grad(lambda p, w: jnp.sum(eval_fn(p, w) ** 2), argnums=(0, 1))(ctrlpts, weights)

# Tier 2: dynamic u, projection, and LSQ via pure_callback + custom_vjp
targets = jnp.array([[0.3, 0.4], [1.4, 0.9]], dtype=jnp.float64)
g_x, g_p, g_w = jax.jit(
    jax.grad(
        lambda x, p, w: jnp.sum(rtj.project_curve_distance(x, p, knots, 2, w, squared=True)),
        argnums=(0, 1, 2),
    )
)(targets, ctrlpts, weights)
```

---

## Mathematical & Singular-Set Contract

`rtgeomdl`'s differentiation kernels guarantee **zero `NaN` / `Inf` propagation** on singular geometries by implementing explicit geometric subgradient and KKT contracts:

1. **Rational Higher-Order Derivatives (`deriv_order > degree`):**
   - B-spline basis functions vanish identically for derivative order $k > p$, but rational curves $C(u) = A(u)/w(u)$ still have nonzero derivatives for all $k > p$. Both Rust (`curve_eval_ders_vjp`/`jvp`) and Tier 1 PyTorch/JAX layers propagate exact reverse-mode adjoints through the full Leibniz quotient recurrence.
2. **Projection Distance via Envelope Theorem (`project_*_distance`):**
   - For $f(x, \theta) = \min_{u} \|C(u; \theta) - x\|_2^2$, Danskin's / Envelope Theorem gives $\nabla_x f = 2(x - C(u^*))$ and $\nabla_\theta f = 2(C(u^*) - x)^\top \partial_\theta C(u^*)$ without computing $\partial u^*/\partial(x, \theta)$ or second derivatives.
   - When $d = \|C(u^*) - x\|_2 \le 10^{-14} \cdot \text{scale}$ and `squared=False`, the non-smooth Euclidean norm gradient returns the **Clarke zero subgradient** (`0.0`) rather than dividing by zero.
3. **Foot-Point & Parameter Sensitivity via KKT Implicit Function Theorem (`project_curve`, `project_surface`):**
   - Differentiating the first-order optimality condition $\langle C(u^*) - x, C'(u^*) \rangle = 0$ (and the $2 \times 2$ surface system) solves the exact scalar or $2 \times 2$ Hessian along the active constraint face:
     - **Active boundary clamping** ($u^* \in \{u_{\min}, u_{\max}\}$ or surface edges/corners): the constrained parameter sensitivity is clamped to zero along the active face (`clamped`, `clamped_u`, `clamped_v` masks).
     - **Interior $C^0$ kinks** (knots of multiplicity $\ge p$): treated identically to active parameter boundaries; one-sided derivatives follow the `Side::Right` convention.
     - **Degree-2 interior $C^1$ knots:** The second derivative $C''$ (or $S_{uu}, S_{vv}$) has a genuine jump discontinuity across simple interior knots of quadratic splines, so the IFT parameter gradient $\partial u^*/\partial x$ is one-sided (`Side::Right`) there while the Envelope distance gradient remains $C^1$-smooth.
     - **Focal points & medial axis:** When the reduced Hessian becomes singular or indefinite (e.g., center of curvature of a circular arc where $H = \|C'\|^2 + \langle C - x, C'' \rangle \le 0$, or a target equidistant from two lobes on the medial axis), the IFT parameter sensitivity is explicitly zeroed and flagged in the `singular` mask so downstream optimizers never receive `NaN`/`Inf`.
4. **Differentiable Linear LSQ (`fit_*_lsq*`):**
   - Backpropagates exact analytic sensitivities $\partial P / \partial Q$ through the banded LU (`m == n`, $\lambda = 0$), banded Cholesky, or stacked thin-QR solves (both unpinned and endpoint-pinned with exact endpoint cross-coupling).
   - `fit_curve_lsq` and `fit_surface_lsq` include the **full exact implicit derivative** through data-dependent chord/centripetal parameterization (`parameterize_points` / `parameterize_grid`), auto-generated knot vectors (`average_knots` / `approx_knots`), and the fairing energy matrix (`smoothing_lambda > 0`), matching central finite differences (`torch.autograd.gradcheck` and `jax.test_util.check_grads`).
   - `fit_curve_lsq_with_plan` and `fit_surface_lsq_with_plan` differentiate linearly at the pre-built plan's fixed `(params, knots)`.

---

## Pure-Rust Core API (`rtgeomdl_core`)

All analytic kernels are gated behind the Cargo `diff` feature (`default = ["parallel", "diff"]`), so they are enabled by default in `rtgeomdl-core` and can be omitted in minimal Rust builds with `default-features = false` (or `default-features = false, features = ["parallel"]`):

- **Evaluation & Derivatives:** `curve_eval_vjp`, `curve_eval_jvp`, `curve_eval_ders_vjp`, `curve_eval_ders_jvp`, `surface_eval_vjp`, `surface_eval_jvp`, `surface_eval_grid_vjp`, `surface_eval_ders1_vjp`
- **Projection:** `project_curve_distance_vjp`, `project_curve_vjp`, `project_surface_distance_vjp`, `project_surface_vjp`
- **Differentiable LSQ:** `CurveLsqDiffPlan`, `SurfaceLsqDiffPlan`
