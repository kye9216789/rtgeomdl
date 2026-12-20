# Differentiable NURBS (`v0.3.0`)

`rtgeomdl` ships a pure-Rust analytic differentiation engine (`rtgeomdl_core::diff`, `#![forbid(unsafe_code)]`) together with optional thin autograd bridges for **PyTorch** (`rtgeomdl.torch`) and **JAX** (`rtgeomdl.jax`).

Instead of tessellating geometry into dense triangle meshes or finite-differencing control points, you can backpropagate exact analytic gradients through rational NURBS evaluation, higher-order derivatives, closest-point projection, and linear least-squares fitting.

---

## Installation

```bash
pip install "rtgeomdl[torch]"   # PyTorch >= 2.2
pip install "rtgeomdl[jax]"     # JAX >= 0.4.25
```

Neither `torch` nor `jax` is a hard dependency of `rtgeomdl`. Framework-free analytic VJP/JVP kernels are always available directly in `rtgeomdl` (NumPy) and `rtgeomdl-core` (Rust).

---

## Choosing the Right API (Decision Matrix)

Differentiable NURBS workloads split cleanly across **Tier 1** (accelerator-native fixed-parameter layers), **sparse basis matrices**, **Tier 2** (dynamic-parameter, projection, and LSQ autograd ops), and **framework-free Core VJP/JVP**:

| Workload / Question | Recommended API | Differentiable Inputs | Device / Compiler | AD Order | Why Choose It |
| :--- | :--- | :--- | :--- | :---: | :--- |
| Fixed evaluation grid $(u, v)$; neural shape decoders, PINNs, batched GPU/MPS training, Hessian/L-BFGS | **Tier 1:**<br>Torch: `NurbsCurveLayer`, `NurbsSurfaceLayer`<br>JAX: `make_curve_eval_fn`, `make_surface_eval_fn` | Control points `P`, weights `w` | **Native CPU, CUDA, Apple Silicon MPS**; `torch.compile(fullgraph=True)`, `torch.func.vmap`, `torch.amp.autocast`; `jax.jit`, `jax.vmap`, `jax.lax.scan`, `jax.remat` | **1st & 2nd** | Zero host callbacks; precomputes exact basis tables, switches automatically between dense GEMM ($n_{\text{ctrl}} \le 128$, elements $\le 262{,}144$) and banded gather-contract |
| Custom sparse linear algebra with B-spline basis matrices (non-rational) | **Sparse Basis:**<br>SciPy: `basis_matrix`<br>Torch: `basis_matrix_torch_csr`<br>JAX: `basis_matrix_jax_bcoo` | Control points `P` (via sparse matmul) | Torch CPU/CUDA *(no MPS CSR)*; JAX BCOO; SciPy CSR | Framework native | Direct sparse operator for PDEs/collation; on Apple MPS use Tier 1 layers instead |
| Evaluation parameters $(u, v)$ themselves must be differentiated (adaptive sampling, trajectory timing) | **Tier 2 Eval:**<br>`eval_curve`, `eval_curve_ders`, `eval_surface`, `eval_surface_grid` | `u`, `v`, `P`, `w` | Torch: host Rust `f64` VJP bridge<br>JAX: `pure_callback(vmap_method="sequential")` + `custom_vjp` *(CPU host callback, `jax.jit`/`vmap`-compatible)* | **1st** | Exact analytic gradients w.r.t. `(u, v)` as well as `P` and `w` |
| Point-cloud-to-NURBS distance losses (Chamfer loss, obstacle clearance, inverse shape fitting) | **Tier 2 Projection Distance:**<br>`project_curve_distance`, `project_surface_distance` *(prefer `squared=True`)* | Targets `x`, `P`, `w` | Same as Tier 2 Eval | **1st** | Uses Envelope/Danskin theorem: skips IFT linear solve entirely; fastest projection gradient and smooth at $d = 0$ when `squared=True` |
| Foot-point coordinates $C(u^*)$ or optimal parameters $(u^*, v^*)$ appear directly in the loss | **Tier 2 Full Projection:**<br>`project_curve`, `project_surface` | Targets `x`, `P`, `w` | Same as Tier 2 Eval | **1st** | Exact 4-state KKT Implicit Function Theorem with zero-`NaN` boundary/kink/focal-point masking |
| Fitting noisy points to control points inside a differentiable model (autoencoders, repeated fits) | **Tier 2 Linear LSQ:**<br>`fit_curve_lsq`, `fit_surface_lsq` *(or `*_with_plan` for repeated fits)* | Data points `Q` | Same as Tier 2 Eval | **1st** | Exact banded LU / Cholesky / `ThinQrPlan` adjoint; `*_with_plan` reuses one factorization across all forward/backward steps |
| No PyTorch or JAX; driving SciPy `L-BFGS-B`, IPOPT, or pure Rust optimizers | **Core VJP/JVP:**<br>`curve_eval_vjp`, `curve_eval_ders_vjp`, `project_curve_distance_vjp`, `CurveLsqDiffPlan`, etc. | `u`, `v`, `P`, `w`, `x`, `Q` | Pure Rust / NumPy CPU `f64` (Rayon-parallel where applicable) | **1st** (forward JVP + reverse VJP) | Zero ML framework dependencies and minimal overhead |

---

## Two-Tier Architecture

```mermaid
flowchart TB
    subgraph T1["Tier 1: Fixed-Parameter Accelerator Layers (1st & 2nd-Order AD)"]
        B["Precompute exact basis via basis_matrix_csr"] --> M["Dense GEMM (small/medium) or Banded Gather-Contract (large)"]
        M --> R["Packed Homogeneous Eval + Leibniz Quotient (deriv_order >= 0)"]
    end

    subgraph T2["Tier 2 & Core: Analytic Rust Kernels (1st-Order AD, f64)"]
        E["Eval / Ders VJP & JVP"]
        P["Projection: Envelope Theorem + 4-State KKT-IFT"]
        L["Linear LSQ: Banded LU / Cholesky / ThinQrPlan Adjoint"]
    end

    User["PyTorch / JAX / NumPy / Rust Loss"] --> T1
    User --> T2
```

### Shape & Return Contracts at a Glance

| Function / Layer | Output Shape / Return Tuple |
| :--- | :--- |
| `NurbsCurveLayer(knots, degree, params, deriv_order=0)(ctrlpts, weights=None)`<br>`make_curve_eval_fn(..., deriv_order=0)(ctrlpts, weights=None)` | `(..., M, D)` when `deriv_order == 0`; `(..., M, deriv_order + 1, D)` when `deriv_order > 0` |
| `NurbsSurfaceLayer(..., grid=True)(ctrlpts, weights=None)`<br>`make_surface_eval_fn(..., grid=True)(ctrlpts, weights=None)` | `(..., Mu, Mv, D)` when `grid=True`; `(..., M, D)` when `grid=False` |
| `project_curve_distance(...)` / `project_surface_distance(...)` | `(N,)` distances (or squared distances when `squared=True`) |
| `project_curve(...)` | 3-tuple `(u_star, foot_points, dists)` with shapes `(N,)`, `(N, D)`, `(N,)` |
| `project_surface(...)` | 4-tuple `(u_star, v_star, foot_points, dists)` with shapes `(N,)`, `(N,)`, `(N, D)`, `(N,)` |
| `rtgeomdl.torch.fit_curve_lsq(...)` | `(ctrlpts: torch.Tensor, knots: np.ndarray, params: np.ndarray)` |
| `rtgeomdl.jax.fit_curve_lsq(...)` | `(ctrlpts: jax.Array, knots: jax.Array, params: jax.Array)` *(knots/params detached)* |
| `rtgeomdl.torch.fit_surface_lsq(...)` / `rtgeomdl.jax.fit_surface_lsq(...)` | `(ctrlpts, knots_u, knots_v, params_u, params_v)` *(NumPy metadata in Torch; JAX arrays in JAX)* |

---

## Step-by-Step Tutorials

All four tutorials below are self-contained and ready to copy and run.

### 1. PyTorch: Differentiable Rational Curve Fitting (Tier 1 + Tier 2)

Combine a GPU/MPS-native `NurbsCurveLayer` (for fast evaluation and 2nd-derivative smoothness regularization) with `project_curve_distance` (for parameterization-free geometric attraction to a target point cloud):

```python
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import rtgeomdl as rg
from rtgeomdl.torch import NurbsCurveLayer, project_curve_distance

torch.manual_seed(0)

# Target: noisy quarter-ellipse point cloud
theta = np.linspace(0.0, math.pi / 2.0, 40, dtype=np.float64)
target_pts = torch.tensor(
    np.column_stack([2.0 * np.cos(theta), np.sin(theta)]),
    dtype=torch.float64,
)

# Degree-3 rational NURBS with 6 control points
degree, n_ctrl = 3, 6
knots = rg.generate_uniform_knots(degree, n_ctrl)
u_grid = np.linspace(0.0, 1.0, 40, dtype=np.float64)

# Tier 1 layer computes [C(u), C'(u), C''(u)] -> shape (40, 3, 2)
curve_layer = NurbsCurveLayer(knots, degree, u_grid, deriv_order=2, dtype=torch.float64)

# Initialize control points along a straight chord and unconstrained raw weights
init_cp = np.column_stack([np.linspace(2.0, 0.0, n_ctrl), np.linspace(0.0, 1.0, n_ctrl)])
ctrlpts = nn.Parameter(torch.tensor(init_cp, dtype=torch.float64))
raw_weights = nn.Parameter(torch.zeros(n_ctrl, dtype=torch.float64))

optimizer = torch.optim.Adam([ctrlpts, raw_weights], lr=5e-2)

for step in range(120):
    optimizer.zero_grad(set_to_none=True)
    weights = F.softplus(raw_weights) + 0.1  # strictly positive weights

    ders = curve_layer(ctrlpts, weights)
    pts = ders[:, 0, :]
    second_deriv = ders[:, 2, :]

    # Parameter-free squared distance from target cloud to the NURBS curve (Envelope theorem)
    proj_loss = project_curve_distance(
        target_pts, ctrlpts, knots, degree, weights=weights, squared=True
    ).mean()

    # Endpoint pinning + fairness penalty
    end_loss = (pts[0] - target_pts[0]).pow(2).sum() + (pts[-1] - target_pts[-1]).pow(2).sum()
    smooth_loss = 1e-4 * second_deriv.pow(2).mean()

    loss = proj_loss + 0.5 * end_loss + smooth_loss
    loss.backward()
    optimizer.step()

print(f"Final loss: {loss.item():.3e}, max_proj_dist: {proj_loss.sqrt().item():.3e}")
```

!!! tip "Training best practices for PyTorch Tier 1"
    - **Positive weights:** Always map unconstrained parameters through `F.softplus(raw_w) + eps` (or `torch.exp`), never raw `nn.Parameter` values that can cross zero.
    - **Compilation, batching, AMP:** `NurbsCurveLayer` and `NurbsSurfaceLayer` support arbitrary leading batch dimensions `(B, ..., n_ctrl, dim)`, `torch.func.vmap`, `torch.compile(layer, fullgraph=True)`, and `torch.amp.autocast` (accumulating internally in `float32` when inputs are `float16`/`bfloat16`).
    - **Apple Silicon MPS:** Use `NurbsCurveLayer` / `NurbsSurfaceLayer` on MPS (including deterministic chunked-GEMM mode when `torch.use_deterministic_algorithms(True)` is active). Avoid `basis_matrix_torch_csr(..., device="mps")`, which raises `NotImplementedError` because PyTorch lacks sparse CSR kernels on MPS.

---

### 2. PyTorch: Differentiable Obstacle-Avoidance Trajectory Optimization

Optimize a smooth 2D cubic B-spline trajectory between fixed start and goal poses while keeping a safety margin around a circular obstacle using `project_curve_distance`:

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import rtgeomdl as rg
from rtgeomdl.torch import NurbsCurveLayer, project_curve_distance

degree, n_ctrl = 3, 8
knots = rg.generate_uniform_knots(degree, n_ctrl)
u_eval = np.linspace(0.0, 1.0, 64, dtype=np.float64)
traj_layer = NurbsCurveLayer(knots, degree, u_eval, deriv_order=2, dtype=torch.float64)

start = torch.tensor([0.0, 0.0], dtype=torch.float64)
goal = torch.tensor([4.0, 0.0], dtype=torch.float64)
obstacles = torch.tensor([[2.0, 0.05]], dtype=torch.float64)  # obstacle near the straight line
safe_radius = 0.75

# Optimize only interior control points so start & goal endpoints stay exact
interior_init = torch.stack(
    [torch.linspace(0.5, 3.5, n_ctrl - 2, dtype=torch.float64),
     torch.full((n_ctrl - 2,), 0.2, dtype=torch.float64)],
    dim=-1,
)
interior_cp = nn.Parameter(interior_init)
opt = torch.optim.Adam([interior_cp], lr=5e-2)

for _ in range(150):
    opt.zero_grad(set_to_none=True)
    ctrlpts = torch.cat([start[None, :], interior_cp, goal[None, :]], dim=0)

    # Exact closest distance from each obstacle center to the continuous NURBS curve
    clearance = project_curve_distance(obstacles, ctrlpts, knots, degree, squared=False)
    collision_penalty = F.relu(safe_radius - clearance).pow(2).sum()

    # Penalize path length (velocity^2) and bending energy (acceleration^2)
    ders = traj_layer(ctrlpts)
    energy = 1e-2 * ders[:, 1, :].pow(2).mean() + 5e-3 * ders[:, 2, :].pow(2).mean()

    loss = 20.0 * collision_penalty + energy
    loss.backward()
    opt.step()

with torch.no_grad():
    final_cp = torch.cat([start[None, :], interior_cp, goal[None, :]], dim=0)
    final_clearance = project_curve_distance(obstacles, final_cp, knots, degree, squared=False)
print(f"Achieved obstacle clearance: {final_clearance.item():.4f} (target >= {safe_radius})")
```

---

### 3. JAX: Batched `jit` + `vmap` + `lax.scan` Shape Optimization

Optimize a batch of rational NURBS curves simultaneously inside a single JIT-compiled `jax.lax.scan` loop combining Tier 1 evaluation and Tier 2 projection distance:

```python
import math
import jax
import jax.numpy as jnp
import numpy as np
import rtgeomdl as rg
from rtgeomdl import jax as rtj

# Enable float64 for high-precision geometry & gradcheck
jax.config.update("jax_enable_x64", True)

degree, n_ctrl = 3, 6
knots = rg.generate_uniform_knots(degree, n_ctrl)
u_eval = np.linspace(0.0, 1.0, 32, dtype=np.float64)
eval_fn = rtj.make_curve_eval_fn(knots, degree, u_eval, deriv_order=1)

# Batch of 3 target semi-ellipses with different aspect ratios
angles = np.linspace(0.0, math.pi, 32, dtype=np.float64)
targets = jnp.asarray(
    np.stack(
        [
            np.column_stack([1.0 * np.cos(angles), 1.0 * np.sin(angles)]),
            np.column_stack([1.3 * np.cos(angles), 0.7 * np.sin(angles)]),
            np.column_stack([0.8 * np.cos(angles), 1.2 * np.sin(angles)]),
        ],
        axis=0,
    ),
    dtype=jnp.float64,
)

def single_loss(cp_i, raw_w_i, tgt_i):
    w_i = jax.nn.softplus(raw_w_i) + 0.2
    ders = eval_fn(cp_i, w_i)  # shape: (32, 2, 2) -> [C(u), C'(u)]
    pts, c1 = ders[:, 0, :], ders[:, 1, :]
    d2 = rtj.project_curve_distance(tgt_i[::4], cp_i, knots, degree, weights=w_i, squared=True)
    return jnp.mean((pts - tgt_i) ** 2) + 0.2 * jnp.mean(d2) + 1e-4 * jnp.mean(c1**2)

def batch_loss(params):
    cp_b, raw_w_b = params
    return jnp.mean(jax.vmap(single_loss)(cp_b, raw_w_b, targets))

@jax.jit
def train(init_params, lr=5e-2, steps=80):
    def step(params, _):
        loss, grads = jax.value_and_grad(batch_loss)(params)
        next_params = jax.tree_util.tree_map(lambda p, g: p - lr * g, params, grads)
        return next_params, loss

    return jax.lax.scan(step, init_params, None, length=steps)

cp0 = np.tile(np.column_stack([np.linspace(1.0, -1.0, n_ctrl), np.zeros(n_ctrl)])[None], (3, 1, 1))
init_params = (jnp.asarray(cp0, dtype=jnp.float64), jnp.zeros((3, n_ctrl), dtype=jnp.float64))
final_params, loss_history = train(init_params)
print(f"Loss: {float(loss_history[0]):.4f} -> {float(loss_history[-1]):.4f}")
```

!!! note "JAX `x32` vs `x64` precision"
    JAX defaults to `float32` (`jax_enable_x64=False`). `rtgeomdl.jax` works cleanly in both `x32` and `x64` modes (including 1-ULP boundary snapping so `float32`-rounded parameters never spuriously fail domain bounds), and packs `f64` host residuals losslessly across `pure_callback`. Enable `jax_enable_x64=True` whenever you need CAD-grade tolerances or `jax.test_util.check_grads`.

---

### 4. Pure NumPy + SciPy `L-BFGS-B` (No PyTorch or JAX Required)

Use the built-in Rust VJP kernels directly from NumPy to drive `scipy.optimize.minimize` with exact analytic gradients and zero ML framework overhead:

```python
import numpy as np
from scipy.optimize import minimize
import rtgeomdl as rg

degree, n_ctrl = 3, 7
knots = rg.generate_uniform_knots(degree, n_ctrl)
u_eval = np.linspace(0.0, 1.0, 48, dtype=np.float64)

start = np.array([0.0, 0.0], dtype=np.float64)
goal = np.array([4.0, 0.0], dtype=np.float64)
obstacles = np.array([[2.0, 0.05]], dtype=np.float64)
safe_radius = 0.75

def assemble_ctrlpts(x_flat: np.ndarray) -> np.ndarray:
    interior = x_flat.reshape(n_ctrl - 2, 2)
    return np.ascontiguousarray(np.vstack([start, interior, goal]), dtype=np.float64)

def obj_and_grad(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
    ctrlpts = assemble_ctrlpts(x_flat)
    curve = rg.NurbsCurve(degree, ctrlpts, knots)

    # 1) Obstacle clearance via Envelope-theorem distance VJP
    proj = curve.project_points_batch(obstacles)
    margin = np.maximum(0.0, safe_radius - proj.distances)
    loss_obs = float(25.0 * np.sum(margin**2))
    grad_dist = np.ascontiguousarray(-50.0 * margin, dtype=np.float64)
    vjp_obs = rg.project_curve_distance_vjp(
        curve, obstacles, proj.params, grad_dist, squared=False
    )

    # 2) Bending energy via analytic 2nd-derivative VJP
    ders = curve.eval_ders_batch(u_eval, order=2)  # shape: (48, 3, 2)
    n_u = len(u_eval)
    loss_bend = float(1e-2 * np.mean(ders[:, 2, :] ** 2))
    grad_ders = np.zeros_like(ders)
    grad_ders[:, 2, :] = (2e-2 / (n_u * 2)) * ders[:, 2, :]
    vjp_bend = rg.curve_eval_ders_vjp(curve, u_eval, order=2, grad_out=grad_ders)

    total_grad_cp = vjp_obs.grad_ctrlpts + vjp_bend.grad_ctrlpts
    return loss_obs + loss_bend, total_grad_cp[1:-1].ravel().copy()

x0 = np.column_stack([np.linspace(0.6, 3.4, n_ctrl - 2), np.full(n_ctrl - 2, 0.15)]).ravel()
res = minimize(obj_and_grad, x0, jac=True, method="L-BFGS-B")

opt_curve = rg.NurbsCurve(degree, assemble_ctrlpts(res.x), knots)
clearance = opt_curve.project_points_batch(obstacles).distances[0]
print(f"Converged={res.success}, loss={res.fun:.4e}, clearance={clearance:.4f}")
```

For repeated differentiable least-squares fits with fixed `(params, knots)`, build a `rg.CurveLsqDiffPlan` or `rg.SurfaceLsqDiffPlan` once and call `.solve(points)` / `.vjp(grad_ctrlpts)` (or `fit_curve_lsq_with_plan` / `fit_surface_lsq_with_plan` in Torch/JAX) to reuse a single banded factorization across all iterations.

---

## Mathematical & Singular-Set Contract

`rtgeomdl`'s differentiation kernels guarantee **zero `NaN` / `Inf` propagation** on singular geometries by implementing explicit geometric subgradient and KKT contracts:

1. **Rational Higher-Order Derivatives (`deriv_order > degree`):**
   - Polynomial B-spline basis functions vanish identically for derivative order $k > p$, but rational curves $C(u) = A(u) / w(u)$ still have nonzero derivatives for all $k > p$ via the Leibniz rule:
     $$
     C^{(k)}(u) = \frac{1}{w(u)} \left( A^{(k)}(u) - \sum_{i=1}^{k} \binom{k}{i} w^{(i)}(u)\, C^{(k-i)}(u) \right)
     $$
   - Both Rust (`curve_eval_ders_vjp` / `jvp`) and Tier 1 PyTorch/JAX layers propagate exact reverse-mode adjoints through the full recurrence.
2. **Projection Distance via Envelope Theorem (`project_*_distance`):**
   - For $f(x, \theta) = \min_{u} \|C(u; \theta) - x\|_2^2$, Danskin's / Envelope Theorem gives:
     $$
     \nabla_x f = 2\bigl(x - C(u^*)\bigr), \qquad \nabla_\theta f = 2\bigl(C(u^*) - x\bigr)^\top \partial_\theta C(u^*)
     $$
     without computing $\partial u^* / \partial(x, \theta)$ or second derivatives.
   - When $d = \|C(u^*) - x\|_2 \le 10^{-14} \cdot \text{scale}$ and `squared=False`, the non-smooth Euclidean norm returns the **Clarke zero subgradient** (`0.0`) rather than dividing by zero.
3. **Foot-Point & Parameter Sensitivity via 4-State KKT IFT (`project_curve`, `project_surface`):**
   - Differentiating the first-order optimality condition $\langle C(u^*) - x, C'(u^*) \rangle = 0$ (and the $2 \times 2$ surface optimality system) solves the exact reduced Hessian along the active constraint face:
     - **Active boundary clamping** ($u^* \in \{u_{\min}, u_{\max}\}$ or surface edges/corners): constrained parameter sensitivity is clamped to zero along the active face (`clamped`, `clamped_u`, `clamped_v` masks).
     - **Interior $C^0$ kinks** (knot multiplicity $= p$): treated identically to active parameter boundaries; one-sided derivatives follow the `Side::Right` convention.
     - **Interior $C^{-1}$ jumps** (knot multiplicity $\ge p + 1$): all four projection VJPs evaluate the actual closest branch (`Side::Left` or `Side::Right`) consistently.
     - **Degree-2 interior $C^1$ knots:** $C''$ (or $S_{uu}, S_{vv}$) has a genuine jump across simple interior knots of quadratic splines, so the IFT parameter gradient $\partial u^*/\partial x$ is one-sided there while the Envelope distance gradient remains $C^1$-smooth.
     - **Focal points & medial axis:** When the reduced Hessian becomes singular or indefinite (e.g., center of curvature where $H = \|C'\|^2 + \langle C - x, C'' \rangle \le 0$, or a target equidistant from two lobes on the medial axis), parameter sensitivity is explicitly zeroed and flagged in `singular` so optimizers never receive `NaN`/`Inf`. Flat lines and planes use rotation-invariant tangent/normal curvature decomposition so they never falsely trigger singularity masking.
4. **Differentiable Linear LSQ (`fit_*_lsq*`, `CurveLsqDiffPlan`, `SurfaceLsqDiffPlan`):**
   - Backpropagates exact analytic sensitivities $\partial P / \partial Q$ through banded LU ($m = n, \lambda = 0$), banded Cholesky ($m > n$ or $\lambda > 0$, both unpinned and endpoint-pinned with exact endpoint cross-coupling), or `ThinQrPlan` fallback for extreme smoothing ($\lambda \ge 10^{12}$).
   - Data parameterization (`params`) and knot vectors (`knots`) are **detached** (treated as fixed during the backward pass).

---

## Pure-Rust Core API (`rtgeomdl_core`)

All analytic kernels are directly available at the crate root of `rtgeomdl_core` without Python, PyTorch, or JAX:

- **Evaluation & Derivatives:** `curve_eval_vjp`, `curve_eval_jvp`, `curve_eval_ders_vjp`, `curve_eval_ders_jvp`, `surface_eval_vjp`, `surface_eval_jvp`, `surface_eval_grid_vjp`, `surface_eval_ders1_vjp`
- **Projection:** `project_curve_distance_vjp`, `project_curve_vjp`, `project_surface_distance_vjp`, `project_surface_vjp`
- **Differentiable LSQ:** `CurveLsqDiffPlan`, `SurfaceLsqDiffPlan`
- **Result Types:** `CurveEvalVjp`, `SurfaceEvalVjp`, `ProjectDistanceVjp`, `CurveProjectVjp`, `SurfaceProjectVjp`
