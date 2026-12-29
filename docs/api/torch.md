# PyTorch Bridge (`rtgeomdl.torch`)

Install from the source checkout with `pip install ".[torch]"` (`torch >= 2.4`). See [Differentiable NURBS](../differentiable.md) for architecture diagrams, break-even tables, and end-to-end training guides.

---

## Summary

### Tier 1 — Fixed-Parameter Accelerator Layers (1st & 2nd-Order AD)

| Symbol | Description |
| :--- | :--- |
| `NurbsCurveLayer` | `nn.Module` evaluating batched curves and derivatives `0..deriv_order` on CPU, CUDA, and Apple MPS (`block_basis="auto" | True | False`, `persistent=False`). |
| `NurbsSurfaceLayer` | `nn.Module` evaluating batched grid (`grid=True`) or scattered (`grid=False`) tensor-product surfaces on CPU, CUDA, and Apple MPS. |
| `basis_matrix_torch_csr` | Sparse CSR B-spline basis tensor for CPU and CUDA eager execution. |
| `hodograph_matrix`, `hodograph_matrix_torch_csr` | Dense and CSR maps from polynomial control points to derivative control points. See [time scaling and bounds](optim.md). |

### Tier 2 — Dynamic Evaluation, Projection & Linear LSQ

| Symbol | Description |
| :--- | :--- |
| `eval_curve`, `eval_curve_ders` | Differentiable curve evaluation and derivatives w.r.t. `(u, ctrlpts, weights)` with arbitrary leading batch dims and `B=0`. Checked calls support first-order AD. Resident calls also support higher orders. |
| `eval_surface`, `eval_surface_grid` | Differentiable scattered and grid surface evaluation w.r.t. `(u, v, ctrlpts, weights)` with arbitrary leading batch dims and `B=0` (CUDA fused Triton kernels for eligible paired `eval_surface`; 1st-order AD). |
| `project_curve_distance`, `project_surface_distance` | Envelope-theorem distances with broadcast target and geometry batches (device-resident CUDA/MPS surface projection; 1st-order AD). |
| `project_curve`, `project_surface` | 4-state KKT-IFT foot-point projection returning `(params, points, distances)` or `(params_u, params_v, points, distances)` (device-resident CUDA/MPS surface projection; 1st-order AD). |
| `fit_curve_lsq`, `fit_surface_lsq` | Explicit parameters and knots on all axes select fixed-plan LSQ. Inferring either uses a first-order implicit VJP on the host. |
| `fit_curve_lsq_with_plan`, `fit_surface_lsq_with_plan` | Device-resident linear B-spline LSQ on CPU/MPS/CUDA (`<= 64 MiB` per-axis operator cache) supporting arbitrary leading batch dims (incl. `B=0`) and `create_graph=True` on cached device paths. |

---

## Tier 1: Accelerator-Native Layers

### Precision and device checks

For an installed release, use `python -m pip install "rtgeomdl[torch]"`.
If imports or APIs differ from this page, [check the interpreter and loaded
extension](../troubleshooting.md#1-installation-fails-or-python-imports-a-different-build).
The Torch extra requires Torch 2.4 or later. Accelerator availability also
depends on the installed Torch build and host.

| Device | First check | If it fails |
| --- | --- | --- |
| CPU | Run the example below with FP32 inputs and buffers. | Retry with FP64 inputs, buffers and output to distinguish precision loss from invalid geometry. Check finite inputs and positive weights. |
| CUDA | Inspect `torch.__version__`, `torch.version.cuda` and `torch.cuda.is_available()`. | If CUDA is unavailable, check the Torch build and driver before moving tensors. If only mixed precision fails, disable outer autocast for the reproduction and keep trainable tensors in FP32. |
| Apple MPS | Check `torch.backends.mps.is_built()` and `torch.backends.mps.is_available()`. | If built but unavailable, check the host and OS. For FP64 errors, explicitly construct the layer with `device="mps", dtype=torch.float32`. Use dense layers instead of sparse CSR on MPS. |

Keep control points and weights on the same device. Inspect their
`.device` and `.dtype` alongside the output. Both curve and surface layers
promote FP16 and BF16 to FP32 when choosing the initial floating-point
basis buffer dtype. They apply this rule to both `dtype` and `out_dtype`
(if supplied), then use the wider type. For example, `dtype=torch.float16`
alone creates FP32 buffers, while `dtype=torch.float32` with
`out_dtype=torch.float64` creates FP64 buffers.

The result uses `out_dtype` when supplied. Otherwise it uses the promoted
dtype of the control points and optional weights. A leaf tensor's gradient
uses the leaf's own dtype even when the output has higher precision.

**Compiling fixed curves and surfaces.** For repeated FP64 evaluation,
construct the layer on the input device with `dtype=torch.float64` or call
`layer.double()` before compilation. Matching FP32 buffers and inputs also
avoid mixed-precision basis transfers.

If you need to keep FP32 buffers and use FP64 inputs, run one ordinary eager
call on the final device before compiling. Use representative controls and
weights with the same dtypes as the compiled call. Omit the weights argument
for a nonrational layer.

```python
with torch.inference_mode():
    layer(ctrl64, weights64)
compiled = torch.compile(layer, fullgraph=True)
points = compiled(ctrl64, weights64)
```

The eager call caches exact FP64 coefficients from the original setup for
the selected dense, packed or banded basis. Gradients still work outside
inference mode. This cache costs eight bytes per coefficient and is excluded
from checkpoints. Repeat warmup after moving, converting or reloading the
layer. A cold compiled call leaves the cache empty, so each execution can
rebuild the basis and repeat host-to-device transfers on CUDA. Compiling
with `fullgraph=True` alone does not prevent those transfers. Warming
the cache after a compiled call can trigger recompilation and consume
another graph specialization. Triton uses
its own cache, and deterministic dense chunks are built separately.

This quadratic has control values `[0, 0, 1]` over a span of length
`h = 1/256`. Its second derivative is `2 / h**2 = 131072`, above the
FP16 maximum of 65,504. Each line prints the derivative and whether
all control-point gradients are finite.

```python
import torch
from rtgeomdl.torch import NurbsCurveLayer

def check(dtype, out_dtype=None):
    h = 1 / 256
    layer = NurbsCurveLayer(
        [0., 0., 0., h, h, h], degree=2, params=[h / 2],
        deriv_order=2, dtype=dtype, out_dtype=out_dtype, device="cpu",
    )
    ctrl = torch.tensor([[0.], [0.], [1.]], dtype=dtype, device="cpu", requires_grad=True)
    d2 = layer(ctrl)[0, 2, 0]
    d2.backward()
    return d2.item(), torch.isfinite(ctrl.grad).all().item()

print(check(torch.float16))
print(check(torch.float16, torch.float32))
print(check(torch.float32))
```

```text
(inf, False)
(131072.0, False)
(131072.0, True)
```

The middle run recovers the forward value, but backward still stores
gradients in FP16. The last run keeps the trainable tensor in FP32.
This CPU example uses no autocast or loss scaling.

### `NurbsCurveLayer`

::: rtgeomdl.torch.NurbsCurveLayer
    options:
      members:
        - __init__
        - forward

Evaluate batched B-spline or rational NURBS curves and derivatives `0..deriv_order` at fixed parameters `params`.

**Parameters**

- `knots : array_like of float64, shape (M + degree + 1,)` — Non-decreasing knot vector.
- `degree : int` — Curve degree $p \ge 1$.
- `params : array_like of float64, shape (N,)` — Fixed evaluation parameters inside the active domain.
- `deriv_order : int, default 0` — Highest derivative order $K \ge 0$ to compute.
- `dtype : torch.dtype, default torch.float64` — Initial buffer dtype (`float16`/`bfloat16` store buffers at `float32` accumulation precision).
- `device : torch.device or str, optional` — Target device. If `None`, resolves PyTorch's active default device.
- `validate_weights : bool, default False` — If `True`, checks `w > 0` and finiteness via `torch.aminmax` in eager mode only (zero-sync default is `False`; on Apple MPS clustered surface grids, passing `True` unlocks the host-checked factored fast path: `3.14 ms` vs `347.58 ms` unchecked on `384²`).
- `out_dtype : torch.dtype, optional` — Cast forward output to this floating-point dtype (e.g., `torch.float32` for high-order `float16` derivatives).
- `block_basis : {'auto', True, False}, default 'auto'` — Torch fallback planning preference. Eligible CUDA curves may use Triton first.

**Forward Inputs & Returns**

- `ctrlpts : Tensor, shape (..., M, D)` — Control points with arbitrary leading batch dimensions.
- `weights : Tensor, shape (..., M), optional` — Broadcastable strictly positive rational weights.
- **Returns:** `Tensor` of shape `(..., N, D)` when `deriv_order == 0`, or `(..., N, deriv_order + 1, D)` when `deriv_order > 0`.

**Raises**

- `ValueError` — If `block_basis` is not `"auto"`, `True`, or `False` (integers `0`/`1` are rejected); or if `validate_weights=True` detects `w <= 0`, `NaN`, or `Inf`.
- `TypeError` — If `out_dtype` is not a real floating-point `torch.dtype`, or if `float64` is requested on Apple MPS.
- `RuntimeError` — If `validate_weights=True` is invoked inside `torch.cuda.graph` capture, `torch.compile`, or `torch.func` (`vmap`/`jvp`).

**Notes**

- **Torch planning.** For `"auto"`, dense packing requires both `M <= 256` and `N * (K + 1) * M <= 1_048_576` in float32 accumulation. The float64 limits are 128 and 262,144 respectively. Otherwise the planner tries fixed-width BMM, variable-width blocks or chunked contraction. Calling `.float()` or `.double()` replans automatic layers.
- **CPU curve backward.** In eager execution, ordered, unpadded multi-item batches can pack one window at a time with nonempty contiguous gradients. For float64, flattened batch size times feature count must also reach the control count. Legacy batched cotangents (`is_grads_batched=True`) stay on BMM. Compiled CPU curves using fixed-width blocks retain the general packed BMM backward and produce contiguous block outputs to accommodate contiguous batched cotangents. This may require an output-sized copy.
- **Compiled CPU VJPs.** On macOS arm64 with PyTorch 2.16.0 and `torch.compile(..., backend="aot_eager", fullgraph=True)`, dense and packed curves can raise a vmap `aten::copy_` error with `is_grads_batched=True`. Compare each seed’s strides with the output’s strides. The entire seed batch can be contiguous and still fail, or noncontiguous and succeed. Run `python scripts/diagnose_torch_batched_vjp.py` from the checkout for a pure PyTorch example.
- **Serial alternative.** For each seed, recompute `y = compiled_layer(*inputs)` and call `torch.autograd.grad(y, inputs, grad_outputs=seed, retain_graph=False)` without `is_grads_batched`. CPU Inductor on macOS and Linux with PyTorch 2.16 showed a separate storage access error for batched VJPs even with matching strides. On Linux, reusing a retained graph also triggered a donated-buffer error for a rational curve.
- **BMM backward.** Without permutation or padding, gradients contiguous after moving sample and derivative axes first can reuse storage. Otherwise, for flattened batch size above one, the packing targets are 8 MiB on CUDA and 64 MiB on CPU/MPS. The four-chunk limit means peak storage can exceed the target.
- **Checkpoints (`persistent=False`):** `layer.state_dict()` is `{}`. Save `(knots, degree, params, deriv_order)` separately. Load `<= v0.3.2` checkpoints with `strict=False`.
- **Autocast (`v0.3.4` / `v0.3.5`):** Forward and backward contractions disable ambient `torch.amp.autocast` internally across CPU, CUDA, and MPS, while bypassing `_NoAutocastMm` completely when outer autocast is inactive (`RTGEOMDL-155`).

**Examples**

```python
>>> import numpy as np, torch
>>> from rtgeomdl.torch import NurbsCurveLayer
>>> knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
>>> layer = NurbsCurveLayer(knots, degree=2, params=np.linspace(0.0, 1.0, 16), deriv_order=1)
>>> ctrl = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=torch.float64, requires_grad=True)
>>> w = torch.tensor([1.0, np.sqrt(0.5), 1.0], dtype=torch.float64, requires_grad=True)
>>> ders = layer(ctrl, w)
>>> tuple(ders.shape)
(16, 2, 2)

```

#### Inspect a curve backward pass

Pass an optional callback to a single eager `NurbsCurveLayer` call. It runs when
the gradient reaches that call's basis contraction input, including the
homogeneous input for rational curves. The callback receives three arguments.

```python
import torch
from rtgeomdl.torch import NurbsCurveLayer

layer = NurbsCurveLayer([0., 0., 1., 1.], 1, [0.25, 0.75])
points = torch.tensor([[0., 1.], [2., 3.]], requires_grad=True)
events = []
values = layer(points, on_backward=lambda *event: events.append(event))
assert not events
values.sum().backward()
print(events)  # CPU without Triton gives [('dense', 'non_cuda', 'triton_absent')]
```

- `backend` identifies the contraction as `triton` (fused), `dense`, `dense_chunked`,
  `block`, or `banded`. These Torch fallback paths retain their labels even
  with zero-sized inputs. Only the Triton path reports `empty` with reason
  `empty_input` when zero batches, samples, or channels bypass the fused
  backward kernel. Allocating or zeroing gradients may still require work.
- `reason` is `None` for fused execution. Examples include `non_cuda`,
  `unsupported_plan`, `grid_limit`, and `legacy_batched_grad`. The last case
  uses a dense transpose for batched VJPs even after a Triton forward.
- `import_failure` is `triton_absent` for a missing top-level package,
  `triton_initialization_failed` for other exceptions during `import triton`
  or `import triton.language`, or `None` when both imports succeed. Subsequent
  kernel decorator or operator registration failures can prevent importing
  `rtgeomdl.torch` even on CPU. Compilation and launch errors also propagate.

Each traversal of the edge reports once. Inference and unused edges produce
no events. Use this for eager reverse-mode debugging only. Omit the callback
for `torch.compile`, CUDA graph capture/replay, and `torch.func` transforms.
It does not profile device completion, surface layers, or dynamic evaluation.

### `NurbsSurfaceLayer`

::: rtgeomdl.torch.NurbsSurfaceLayer
    options:
      members:
        - __init__
        - forward

Evaluate batched tensor-product B-spline or rational NURBS surfaces at fixed `(us, vs)` parameters.

**Parameters**

- `knots_u, knots_v : array_like of float64` — Non-decreasing knot vectors of length `Nu + degree_u + 1` and `Nv + degree_v + 1`.
- `degree_u, degree_v : int` — Surface degrees $\ge 1$.
- `us, vs : array_like of float64` — Evaluation parameters. When `grid=False`, `len(us)` must equal `len(vs)`.
- `grid : bool, default True` — If `True`, evaluates the Cartesian grid `(len(us), len(vs))`; if `False`, evaluates scattered pairs `(us[i], vs[i])`.
- `dtype, device, validate_weights, out_dtype, block_basis` — Identical contracts to `NurbsCurveLayer` (`block_basis` applies to `grid=True`).

**Forward Inputs & Returns**

- `ctrlpts : Tensor, shape (..., Nu, Nv, D)`
- `weights : Tensor, shape (..., Nu, Nv), optional`
- **Returns:** `Tensor` of shape `(..., len(us), len(vs), D)` if `grid=True`, else `(..., len(us), D)`.

### `basis_matrix_torch_csr`

::: rtgeomdl.torch.basis_matrix_torch_csr

Build a sparse CSR B-spline basis tensor of shape `(len(params), M)`.

**Raises**

- `NotImplementedError` — On Apple MPS (`device="mps"` or active MPS default device).
- `RuntimeError` — During `torch.cuda.graph` stream capture.

### Derivative control matrices

::: rtgeomdl.torch.hodograph_matrix
::: rtgeomdl.torch.hodograph_matrix_torch_csr

---

## Tier 2: Dynamic Evaluation, Projection & Linear LSQ

See the [CPU, PyTorch and JAX comparison](index.md#migrating-curve-code-between-cpu-pytorch-and-jax)
and [PyTorch fit example](index.md#pytorch-fit-and-evaluation). Unpack the
control tensor and two NumPy arrays, then prepare the knots on the evaluation
device. Use `NurbsCurveLayer` for fixed queries, `eval_curve` with 2D `u` for
per-curve grids, or `NurbsCurveBank` for one changing query per curve.

Passing a knot plan, rank-two or higher knots, or rank-two or higher queries
selects resident curve evaluation with `create_graph=True` support. Banks
and basis functions also support higher-order AD. Checked operations use
device paths where eligible and otherwise bridge to Rust float64 VJP kernels.
Cached fixed-plan LSQ (`<= 64 MiB` per axis) supports `create_graph=True`. This includes `fit_curve_lsq` with explicit `params` and `knots` and `fit_surface_lsq` with both on each axis. PyTorch raises `NotImplementedError` for higher-order derivatives through checked curve evaluation, surface evaluation, `project_*` and host LSQ paths (inferred parameters or knots, or oversized plans).

### Forward values used by backward

Checked evaluation, projection and host LSQ pullbacks use the values from the forward call. This includes parameters
that do not require gradients themselves, batched geometry and knots, projection
targets and automatic fit data. A later in-place write through a tensor, a view
or its NumPy backing array cannot change these saved numerical values. The
bridge snapshots borrowed CPU `float64` values where needed. Native geometry
objects and dtype or device conversions already provide independent storage.
Retained snapshots cost eight bytes per copied scalar until the graph releases
them. Full projection also isolates returned parameters used in backward.

Avoid concurrent writes during a call, resizing storage and changing tensor
metadata. External NumPy writes bypass Torch version checks. The snapshot
contract covers these Tier 2 operations only. Other operations in the same
graph and Tier 1 layers may still observe such writes.

### Dynamic Evaluation

::: rtgeomdl.torch.eval_curve
::: rtgeomdl.torch.eval_curve_ders
::: rtgeomdl.torch.eval_surface
::: rtgeomdl.torch.eval_surface_grid

Evaluate curves or surfaces with differentiable evaluation parameters `(u, v)`, control points, and optional weights.

For 1D queries with raw 1D knots, eligible CUDA curves use local FP64 basis rows for each
new parameter vector and accumulate gradients in FP64 before the leaf cast.
The checked call reads one device predicate synchronously. Use host knots
to avoid copying a CUDA knot tensor to the host on every call. The cache
holds up to eight static knot plans keyed by contents, degree, device and
stream. It never stores sample points.

The device path covers degrees 1–8 and derivative orders 0–4, including
rational derivatives above degree. It requires knot magnitudes at most
`2^64`, positive spacings at least `2^-64`, control magnitudes at most
`2^32`, and weights in `[2^-32, 2^32]`. These are dispatch bounds only.
Other cases, including endpoint snapping, retain the host Rust path.
Both paths support first-order loss differentiation only. Interior ties
use the right span and the upper endpoint uses the last nonempty left
span. A jump has no two-sided derivative. Extreme seeds, intermediate
overflow, cancellation and leaf rounding can still limit accuracy.

### Dynamic CUDA surfaces

Paired evaluation gathers the active control patch per sample. Grids expand
the two one-dimensional basis matrices and contract one axis at a time.
A grid with sample counts `m,n` and net shape `U,V` uses axis matrices of
size `m*U + n*V`, plus intermediates of size `m*V` or `n*U` per batch and
channel. For rational UV derivatives, each transverse strip is normalized
before differentiation. FP64 rational grid pullbacks separate small and
large seeds into two scaled contractions to protect intermediate range.
When any net's smallest weight is at most `sqrt(eps64) = 2^-26` times its largest,
the checked grid call uses local origins in tiles of up to 4096 pairs.
This screens ratios that can cost at least half the FP64 significand in
quotient subtraction. Checked rational surfaces also use local patches
when a nonzero FP64 control magnitude lies in `[2^-988, 2^-511)`.
This reserves exponent range for small basis factors by scaling weight
partials before contraction. A single such coordinate can trigger tiling
for the entire grid batch. Tiling bounds temporary gathers, but tracked calls can retain coefficients
for all pairs until backward. Other grids avoid per-point patches. Scattered work
scales with the number of pairs times `(degree_u+1)*(degree_v+1)` per
batch and channel. Scattered forward gathers process at most 32768 pairs
at once. Saved coefficients are joined in sample order for one backward
reduction, so retained storage and backward work still grow with sample
count. Tracked inputs retain local coefficients or evaluated
partials for backward. Each call recomputes both axes from the supplied UVs.

Both modes reuse the curve knot plans, degree and magnitude bounds, and
one synchronous validation decision. Lower-precision parameters within
the native endpoint snap tolerance use the endpoint derivative. Invalid
inputs retain native diagnostics. Rational FP64 nets with a nonzero control
magnitude below `2^-988` use native execution. To bound temporary storage,
grids also use native execution when `max(m,n)*max(U,V) > 8*(U*V+m*n)`.
These bounds do not guarantee accuracy for nearly cancelling sums, extreme
cotangents or poorly conditioned rational derivatives. Use a fixed layer
when UVs stay constant and their gradients are unnecessary.

For eligible paired `eval_surface` calls on CUDA where `u` and `v` do not
require gradients (`2 <= degree_u + 1 <= 5`, `2 <= degree_v + 1 <= 5`,
`D <= 8`, `batch <= 65535`, strided `float32`/`float64`, non-compiling,
non-functorch, non-deterministic mode), `rtgeomdl.torch` dispatches fused Triton
kernels (`_triton_scattered_surface`) without materializing per-sample control
patches. When `torch.are_deterministic_algorithms_enabled()` is active,
backward falls back to deterministic chunked/index-add reductions.

**Parameters & Returns**

- Curves take differentiable `u` of shape `(*batch, Q)`. The leading axes broadcast with the geometry batch. Checked curves use a shared `(Q,)` vector.
- Surfaces take paired `u, v` of shape `(N,)` or grid axes `us` and `vs` of shapes `(Nu,)` and `(Nv,)`. Both axes are differentiable.
- `ctrlpts : Tensor, shape (*batch, M, D)` or `(*batch, Nu, Nv, D)` — Supports arbitrary leading batch dims, including empty batches `B=0`.
- `weights : Tensor, optional` — Shape `(*batch, M)` for curves or `(*batch, Nu, Nv)` for surfaces. Leading dimensions broadcast with those of `ctrlpts`. Shared, singleton and distinct per-item weights are supported.
- **Returns:** `Tensor` with the broadcast batch dimensions. The VJP reduces each gradient to its original input shape.

**Raises**

- `NotImplementedError` — When backward runs with `create_graph=True` on checked curves or surfaces.

### Projection Distance & Full KKT-IFT Projection

::: rtgeomdl.torch.project_curve_distance
::: rtgeomdl.torch.project_surface_distance
::: rtgeomdl.torch.project_curve
::: rtgeomdl.torch.project_surface

Targets `(..., N, D)`, curve controls `(..., M, D)` or surface controls `(..., Nu, Nv, D)`, and optional weights broadcast over leading dimensions. Weights omit the coordinate axis. A single geometry can serve many target batches. Empty batches retain their leading dimensions and still undergo input validation.

For example, targets `(4, 1, N, D)` and curves `(3, M, D)` produce distances `(4, 3, N)`. Prefix every shape below with the broadcast dimensions.

**Returns**

- `project_curve_distance`, `project_surface_distance` — `Tensor` of shape `(N,)` containing distances (or squared distances when `squared=True`).
- `project_curve` — 3-tuple `(params, points, distances)` of shapes `((N,), (N, D), (N,))`.
- `project_surface` — 4-tuple `(params_u, params_v, points, distances)` of shapes `((N,), (N,), (N, D), (N,))`.

**Raises**

- `NotImplementedError` — When backward runs with `create_graph=True`.
- `RuntimeError` — Curve projection and curve distance backward now reject a nonzero
  cotangent on any row where the native solve did not converge. The error gives the
  zero-based broadcast batch index and target row. Forward still returns its last
  estimate. Unused outputs and rows with all-zero cotangents remain valid. Try
  omitting or changing `init_u` or increasing `max_iter`. A converged result may
  be a local choice, including a pinned endpoint.

#### CUDA curve projection

With default tolerances, 64 iterations allowed and no initial guess, eager
`project_curve` and `project_curve_distance` can solve changing target batches
on CUDA in float64. The bounded path accepts float32 or float64 open, clamped
linear and quadratic Bézier curves on [0, 1], including two pieces joined at
a knot of multiplicity equal to the degree in [0.125, 0.875]. It screens
dimensions 1–4, up to 262144 broadcast targets, coordinates of magnitude at
most 256, weights in [0.25, 4] and span chords of length at least 0.25.

The linear solve is analytic. Quadratics use a Bernstein sign or monotonicity
check and eight safeguarded-by-clamping Newton steps followed by a stationarity
or strict endpoint check. A failed check, near contact, a winning join or a
near tie sends the whole call to the native solver. Each accepted forward
and first-order backward reads one scalar decision on the host. Nonfinite
pullbacks delegate to native diagnostics.

A separate cubic screen supports 5–16 controls on [0, 1], simple interior
knots, spans at least 1/128 wide, at most 64 broadcast geometries and 8192
total targets. The same weight, dimension and coordinate limits apply.
Static knot operators split each span into four Bézier pieces. The search
uses Bernstein signs and control boxes to exclude competitors, then checks
the chosen root or endpoint. A single unresolved target sends the batch
to native search, which can add overhead for large interior batches.
Only static operators are cached, keyed by knot contents, device and stream.

Explicit starts, custom settings and other layouts retain the native search.
A local stationary point need not minimize distance globally. The Torch
tuple omits native convergence flags. Native forward calls retain those flags
for backward and reject seeded unresolved rows as described above. When an
accepted CUDA solve needs native backward diagnostics, the bridge reuses the
saved inputs and solved parameters without running another search.

#### CUDA and MPS surface projection

`project_surface` and `project_surface_distance` run **device-resident** on
CUDA (`float64` working precision; fused Triton kernels for `1 <= degree_u,
degree_v <= 3`, `dim in (2, 3)`, and non-deterministic mode) and Apple MPS
(`float32` working precision), for degrees `1–8`, strided `float32`/`float64`
inputs, and up to `262,144` total broadcast targets. Ineligible calls,
compilation (`torch.compile`), and CPU tensors fall back to the native Rust
solver.

- **Residency & sync note (eager vs CUDA Graph):** Eager public `project_surface`
  performs one validation scalar sync (`_check_device_ok`, `DtoH=1, sync=1` on
  CUPTI). Warmed side-stream `torch.cuda.CUDAGraph` replay bypasses that sync
  and delivers `2.9×–9.5×` speedups vs eager on RTX 4090 (`19.7×` vs `v0.4.1` at
  `rat N=4096`).
- **Deterministic Apple MPS support (`v0.5.0`).** With
  `torch.use_deterministic_algorithms(True)`, backward replaces `index_add_`
  with chunked `scatter_` and `sum`. Before batched backtracking (`a4315b55`),
  default eager timings across `project_surface` and `project_surface_distance`
  ranged from `301–1,021 ms`. Full `project_surface` started at `322.36 ms`.
  Deterministic overhead across 16 pairs was `+11.3%` to `+46.0%` (median
  `+28.1%`, polynomial `project_surface` at `N=4096` `+28.9%`). Forward
  outputs matched in these samples.
- **Batched MPS backtracking.** In a separate default-mode polynomial
  forward-only comparison (`a4315b55` to `98974c8e`), median latency fell
  from `321 to 153 ms` at `N=1` and `715 to 611 ms` at `N=4096`.
  The follow-up `f474a6a1` made dyadic halving exact. Prefer CPU for low
  eager latency when GPU residency is optional.
- **CUDA Graph capture & cross-stream cache:** Warm up once eagerly with the
  same `(knots_u, knots_v, degree_u, degree_v, device, work_dtype)` before
  capturing a CUDA Graph; attempting to capture without warmup raises
  `RuntimeError`. Warmed grids are shared across CUDA streams via
  `record_stream`, and grids used during capture are pinned separately in
  `_CAPTURED_GRIDS`.
- **Releasing captured surface-projection caches:** After stopping concurrent
  projections, destroying every live CUDA Graph that references these grids,
  and synchronizing outstanding work on each affected device, call the
  internal module helper:

```python
from rtgeomdl.torch._surface_project import clear_surface_projection_cache

clear_surface_projection_cache()
```

  Calling this helper while any affected device is actively capturing a CUDA
  Graph raises `RuntimeError`. It is kept on `rtgeomdl.torch._surface_project`
  (not exported in `rtgeomdl.torch.__all__`) to preserve the v0.4 public API
  snapshot. Warm up again before capturing a new graph.

### Differentiable Linear Least-Squares Fitting

::: rtgeomdl.torch.fit_curve_lsq
::: rtgeomdl.torch.fit_curve_lsq_with_plan
::: rtgeomdl.torch.fit_surface_lsq
::: rtgeomdl.torch.fit_surface_lsq_with_plan

Fit control points to data points with exact analytic backpropagation through the banded linear solve.

**Parameters**

- `points : Tensor, shape (..., N, D)` / `grid : Tensor, shape (..., Nu_pts, Nv_pts, D)` — Unbatched `(N, D)` / `(Nu_pts, Nv_pts, D)` for `fit_curve_lsq` and `fit_surface_lsq`; arbitrary leading batch dimensions including `B=0` for `fit_curve_lsq_with_plan` and `fit_surface_lsq_with_plan`.
- `method : {'chord', 'centripetal', 'uniform'}, default 'chord'` — Parameterization method when `params` is `None`.
- `pin_endpoints : bool, default True` — Interpolate the first and last samples along each fitted axis. At exact clamped boundaries this pins the corresponding control points directly.
- `smoothing_lambda : float, default 0.0` — Second-derivative fairness regularization weight.

**Returns**

- `fit_curve_lsq` — 3-tuple **`(ctrlpts, knots, params)`** where `ctrlpts` is a `Tensor` and `knots`, `params` are `np.ndarray` (`knots` before `params`).
- `fit_surface_lsq` — 5-tuple **`(ctrlpts, knots_u, knots_v, params_u, params_v)`**.
- `fit_curve_lsq_with_plan`, `fit_surface_lsq_with_plan` — `ctrlpts` `Tensor` differentiated linearly at the plan's fixed `(params, knots)`.

**Notes**

- Within the `64 MiB` per-axis operator cache, `fit_curve_lsq_with_plan` and `fit_surface_lsq_with_plan` execute **device-resident** on CPU, Apple MPS, and CUDA with exact higher-order autograd (`create_graph=True`) and arbitrary leading batch dimensions (including `B=0`). Oversized plans (`> 64 MiB` per axis) fall back to the host Rust bridge and raise `NotImplementedError` on `create_graph=True`.
- `fit_curve_lsq` with `params` and `knots` and `fit_surface_lsq` with `params_u`, `params_v`, `knots_u` and `knots_v` delegate to the corresponding `*_with_plan` solver. If any are omitted, the host bridge propagates first-order implicit gradients through auto-parameterization and generated knots. This path rejects `create_graph=True`.

## Dynamic curve banks and basis functions

```python
import torch
import rtgeomdl.torch as rt

bank = rt.NurbsCurveBank(3, 2, 5, 1, rational=True, learnable_weights=True,
                        parameterization=rt.MonotoneControlPoints())
u = torch.rand(3, 3, requires_grad=True)
jets = bank(u, order=2)
assert jets.shape == (3, 3, 3, 1)
jets[..., 0, :].sum().backward()
basis = rt.BSplineBasis(bank.knots, 2, layout="bank")
assert basis(u, format="dense").shape == (3, 3, 5)
```

::: rtgeomdl.torch.prepare_curve_knots
::: rtgeomdl.torch.eval_curve_bank
::: rtgeomdl.torch.NurbsCurveBank

Prepare constant knots once outside compilation. The plan works in the knots
slot of either curve evaluator and the basis function. Use the promoted work
dtype (at least float32, float64 for double inputs) and the input device.
Host sequences trigger setup. Same-device floating knot tensors are validated
on device. Invalid rows yield NaNs with zero pullback.

For controls `[..., M, N, D]`, pass queries `[..., M]` or `[..., 1]`, knots
`[L]` or `[M, L]` with `L = N + degree + 1`, and optional positive weights
`[N]` or `[..., 1 or M, N]`. Leading dimensions broadcast. Each curve gets
one query. Results have shape `[..., M, D]` or `[..., M, order + 1, D]`
for any explicit order including zero. Interior ties select the right span
and the upper endpoint selects the final nonempty left span.

The module defaults to open uniform knots on [0, 1] and owns raw `ctrlpts`
initialized uniformly within ±1/√N. Use `init="zeros"` or an in-place
initializer for other distributions. With `learnable_ctrlpts=False`, supply
raw controls on every call. `to_ctrlpts(ctrlpts=None)` applies the configured
parameterization once. Rational banks accept positive weights (default ones)
unless `learnable_weights=True` gives the module its own `weight_logits`
transformed by softplus plus machine epsilon. Knots are persistent buffers.
When converting an MPS bank to CPU double precision, move it first with
`bank.cpu().to(dtype=torch.float64)` to keep double operations off MPS.

::: rtgeomdl.torch.bspline_basis
::: rtgeomdl.torch.BSplineBasis

Degree zero is supported. The default queries layout treats the last input
axis as a shared sample axis. Bank layout pairs queries and curves as above.
Local output is `(span, B)` with columns `span-degree` through `span`.
Dense output scatters these into N columns. Explicit orders insert a derivative
axis before the columns. The module accepts `basis(u, order=None, format="local")`.

::: rtgeomdl.torch.input_map

`none` passes through. `clamp` has slope one at equality and zero outside.
`sigmoid`, `tanh`, `atan` (alias `real.arctan`), `real.rational` and
`nonneg.rational` map into a finite interval of representable positive width.
Negative inputs to the last mode yield NaN. A traceable callable must return
normalized values in [0, 1] with the input shape. Derivative rows use the
mapped parameter. Autograd includes the map's chain rule.

::: rtgeomdl.torch.MonotoneControlPoints
::: rtgeomdl.torch.BoundedControlPoints
::: rtgeomdl.torch.ConvexControlPoints

Each module transforms raw controls along N independently per coordinate
and works with `torch.nn.utils.parametrize`. Monotone controls accumulate
signed softplus steps plus a nonnegative minimum magnitude. Bounded controls
interpolate finite ordered scalar bounds with a sigmoid. Positive weights
preserve monotonicity and the convex hull. Convex controls integrate ordered
hodograph controls using the actual knot widths. They require matching
polynomial knots, degree at least two and interior multiplicity at most
degree minus one. Convexity holds in the spline parameter and can change
under nonlinear input maps. Floating-point rounding can flatten small steps
or perturb bounds and divided differences, especially near narrow spans.
