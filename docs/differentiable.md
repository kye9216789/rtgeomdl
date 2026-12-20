# Differentiable NURBS (PyTorch & JAX)

`rtgeomdl` ships a pure-Rust analytic differentiation engine (`rtgeomdl_core::diff`, `#![forbid(unsafe_code)]`) together with optional thin autograd bridges for **PyTorch** (`rtgeomdl.torch`) and **JAX** (`rtgeomdl.jax`).

## Installation

```bash
pip install "rtgeomdl[torch]"   # PyTorch >= 2.2
pip install "rtgeomdl[jax]"     # JAX >= 0.4.25
```

Neither `torch` nor `jax` is a hard dependency of `rtgeomdl`. Core users pay zero import or wheel overhead.

---

## Two-Tier Architecture

Differentiable NURBS workloads split naturally into two execution tiers:

| Tier | Entry Points | Differentiable Inputs | Device / Compiler Support | Higher-Order AD | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 1** *(Fixed-parameter layers)* | **PyTorch:** `NurbsCurveLayer`, `NurbsSurfaceLayer`, `basis_matrix_torch_csr`<br>**JAX:** `make_curve_eval_fn`, `make_surface_eval_fn`, `basis_matrix_jax_bcoo` | Control points `P`, rational weights `w` | **Native CPU, CUDA, Apple Silicon MPS**; full `jax.jit` & `jax.vmap` (zero host callbacks) | **1st & 2nd order** (`gradgradcheck`, `jax.hessian`) | Neural shape decoders, PINNs, inverse design, batched GPU training loops |
| **Tier 2** *(Dynamic-parameter, projection & LSQ ops)* | `eval_curve`, `eval_curve_ders`, `eval_surface`, `eval_surface_grid`, `project_curve_distance`, `project_surface_distance`, `project_curve`, `project_surface`, `fit_curve_lsq*`, `fit_surface_lsq*` | Evaluation params `(u, v)`, control points `P`, weights `w`, target points `x`, fitting points `Q` | **PyTorch:** CPU / GPU tensors (bridges to Rust `f64` VJP on host)<br>**JAX:** `jax.pure_callback` (`vmap_method="sequential"`) + `jax.custom_vjp` (works inside `jax.jit` and `jax.vmap` via **CPU host** callbacks; not accelerator-native) | **1st order** | Dynamic parameter optimization, point-to-NURBS distance losses, differentiable CAD fitting layers |

Tier 1 precomputes exact banded B-spline basis tables of fixed width $p + 1$ per evaluation point using `rtgeomdl.basis_matrix_csr`, then evaluates curves and tensor-product surfaces purely via native tensor gather-contract (`einsum`) and the exact rational Leibniz quotient recurrence (supporting `deriv_order > degree` on rational curves). Because it avoids sparse-CSR backend restrictions, Tier 1 runs identically on CPU, CUDA, and Apple Silicon MPS.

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
   - Backpropagates exact analytic sensitivities $\partial P / \partial Q$ through the banded LU (`m == n`, $\lambda = 0$) or banded Cholesky (`m > n` or $\lambda > 0$, both unpinned and endpoint-pinned with exact endpoint cross-coupling) solves.
   - Data parameterization (`params`) and knot vectors (`knots`) are **detached** (treated as fixed during the backward pass).

---

## Pure-Rust Core API (`rtgeomdl_core`)

All analytic kernels are also directly available from Rust without Python, PyTorch, or JAX:

- **Evaluation & Derivatives:** `curve_eval_vjp`, `curve_eval_jvp`, `curve_eval_ders_vjp`, `curve_eval_ders_jvp`, `surface_eval_vjp`, `surface_eval_jvp`, `surface_eval_grid_vjp`, `surface_eval_ders1_vjp`
- **Projection:** `project_curve_distance_vjp`, `project_curve_vjp`, `project_surface_distance_vjp`, `project_surface_vjp`
- **Differentiable LSQ:** `CurveLsqDiffPlan`, `SurfaceLsqDiffPlan`
