# Troubleshooting & FAQ

Direct causes and fixes for installation, NumPy FFI, PyTorch, JAX, Apple MPS, CUDA, and Rust errors.

---

## 1. Installation fails or Python imports a different build

Run this with the interpreter that launches your application or notebook.
It prints the distribution metadata before trying to load the native module,
so you can distinguish a missing package from an extension import failure.

```python
import platform
import sys
from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec

print(sys.executable, sys.version, platform.system(), platform.machine())
for name in ("rtgeomdl", "torch"):
    try:
        dist = distribution(name)
    except PackageNotFoundError:
        print(name, "no distribution metadata")
    else:
        print(name, dist.version, dist.metadata.get("Requires-Python"))
    spec = find_spec(name)
    print(name, spec.origin if spec else "not on sys.path")

import rtgeomdl
import rtgeomdl._core
print(rtgeomdl.__version__, rtgeomdl._core.__file__)
```

- **No matching distribution.** The next release targets standard CPython 3.10–3.13 (`>=3.10,<3.14`). Its `cp310-abi3` wheels cover Linux including WSL2 (`x86_64`, `aarch64`, `manylinux_2_28`, `musllinux_1_2`) and macOS (`arm64`, `x86_64`). Windows and free-threaded builds are outside the prebuilt wheel targets.
  Check that the requested release includes these wheels. Run `python -m pip debug --verbose`
  and compare the compatible tags with the wheel filename. A source build
  still has the same Python version requirement.
- **Missing package or Torch extra.** On a supported platform, create an
  isolated environment with `python -m venv .venv`, activate it with
  `source .venv/bin/activate`, then run `python -m pip install "rtgeomdl[torch]"`.
  For core-only use, install `rtgeomdl` without the extra. Select the same
  interpreter in your IDE or notebook.
- **Unexpected version or failed `_core` import.** Compare the reported
  distribution version, package path and loaded extension. A checkout on
  `PYTHONPATH` can shadow an installed wheel. Retry outside the checkout
  with `PYTHONPATH` unset, then restart the Python process. If the extension
  still fails, save the full loader error and the output above.

---

## 2. `state_dict()` is Empty or `<= v0.3.2` Checkpoint Fails `load_state_dict` (`RTGEOMDL-141`)

**Cause:** Starting in `v0.3.3`, all precomputed buffers on `NurbsCurveLayer` and `NurbsSurfaceLayer` use `persistent=False`. `layer.state_dict()` is `{}`. Checkpoints saved on `<= v0.3.2` contain 4+ legacy buffer keys per layer.

**Fix:**
- Store `(knots, degree, params, deriv_order, ...)` constructor metadata alongside `model.state_dict()`.
- Load `<= v0.3.2` checkpoints with `strict=False`:

```python
missing, unexpected = model.load_state_dict(old_ckpt, strict=False)
```

---

## 3. Nonfinite PyTorch outputs or gradients

First check `torch.isfinite(tensor).all()` on control points and weights,
then on each derivative order, the loss and the leaf gradients after
backward. Check that rational weights are strictly positive. If a leaf's
`.grad` is `None`, first verify that it requires gradients and contributes
to the loss. A missing gradient and a nonfinite gradient have different causes.

FP16 can represent finite magnitudes only up to 65,504. A short knot span
can push even a second derivative beyond that range. Tier 1 uses FP32
accumulation for half inputs, but the result can overflow when cast back.
Try `out_dtype=torch.float32` for the forward pass. If gradients still
overflow, recreate the trainable control points and weights in FP32 and
rerun from finite inputs. Casting an existing infinity to FP32 cannot
recover its value. See the [CPU reproduction and device checks](api/torch.md#precision-and-device-checks).

---

## 4. `RuntimeError: validate_weights=True ... is incompatible with CUDA Graph / torch.compile / vmap` (`RTGEOMDL-133`)

**Cause:** `validate_weights=True` performs a host-synchronized `torch.aminmax` check (`ValueError` on `w <= 0`, `NaN`, or `Inf`) and raises `RuntimeError` immediately inside `torch.cuda.graph` capture, `torch.compile`, or `torch.func` (`vmap`/`jvp`). In eager mode it adds `1.33×` (`+0.32 ms`) overhead on MPS and `1.04×–1.43×` on CUDA.

**Fix:** Keep `validate_weights=False` (default) in training loops and enforce positivity by parameterization:

```python
weights = torch.nn.functional.softplus(raw_weights) + 1e-4
```

Use `validate_weights=True` only in eager debugging or tests.

---

## 5. `ValueError: block_basis must be 'auto', True, or False` (`RTGEOMDL-145`)

**Cause:** `NurbsCurveLayer` and `NurbsSurfaceLayer` enforce strict `type(block_basis) is bool` or `block_basis == "auto"`. Integer values (`0`, `1`) are rejected.

**Fix:** Pass `"auto"`, `True`, or `False`.

---

## 6. `NotImplementedError: ... create_graph=True is not supported`

**Cause.** PyTorch dynamic evaluation, projection and host LSQ paths support first-order autograd only. LSQ uses the host when parameters or knots are inferred or an operator exceeds `64 MiB` on any axis.

**Fix.** For higher-order LSQ derivatives, use a cached `*_with_plan` operator (`<= 64 MiB` per axis) or supply both `params` and `knots` to `fit_curve_lsq` (both axes for `fit_surface_lsq`) to select the same solver. For fixed-grid evaluation use `NurbsCurveLayer` or `NurbsSurfaceLayer`.

---

## 7. `fit_curve_lsq` Unpacking Error

**Cause:** `fit_curve_lsq` returns `(ctrlpts, knots, params)` (`knots` second, `params` third). `fit_surface_lsq` returns `(ctrlpts, knots_u, knots_v, params_u, params_v)`.

**Fix:** Unpack in exact order:

```python
ctrlpts, knots, params = fit_curve_lsq(points, degree=3, num_ctrlpts=8)
```

---

## 8. Incompatible projection batches

Torch and JAX projection and distance functions broadcast leading dimensions
of targets, controls and optional weights. For example, targets `(B, N, D)`
can share one curve `(M, D)` or use controls `(B, M, D)`. For independent
target and geometry batches, insert singleton axes, such as `(B, 1, N, D)`
and `(1, G, M, D)`. The resulting distances have shape `(B, G, N)`.

---

## 9. Apple MPS Errors (`float64` `TypeError`, CSR `NotImplementedError`, Slow `LBFGS`)

- **`float64` `TypeError`:** Apple Metal does not support `torch.float64`. Pass `dtype=torch.float32` when constructing the layer on `device="mps"` and use FP32 inputs and outputs. Use CPU for an FP64 reference.
- **Sparse CSR `NotImplementedError`:** `basis_matrix_torch_csr` does not run on MPS. Use `NurbsCurveLayer` or `NurbsSurfaceLayer`.
- **Slow `LBFGS(..., line_search_fn="strong_wolfe")`:** PyTorch's Strong Wolfe line search triggers repeated CPU–GPU scalar syncs on MPS. Use Adam/AdamW on MPS or run L-BFGS on CPU/CUDA.

---

## 10. JAX Issues (Linux GPU, `x32`, `B=0` `JaxRuntimeError`)

- **JAX runs on CPU on a Linux NVIDIA GPU host:** `pip install "rtgeomdl[jax]"` installs CPU-only `jaxlib`. Install `pip install "rtgeomdl[jax-cuda12]"` or, on Python 3.11+, `pip install "rtgeomdl[jax-cuda13]"`.
- **`check_grads` fails in `x32`:** JAX defaults to `float32`. Call `jax.config.update("jax_enable_x64", True)` before constructing arrays.
- **Validation errors on empty batches inside `jax.jit`.** Valid empty evaluation and projection inputs return empty arrays. With a local CPU, `jax.debug.callback` can report invalid remaining inputs at synchronization. Inspect the chained exception for domain, control or weight errors. CPU-free `JAX_PLATFORMS=cuda` rejects dynamic checks that require a CPU callback.

---

## 11. `ValueError: ... must be a C-contiguous ... float64 numpy.ndarray`

**Cause:** Core PyO3 bindings borrow NumPy memory zero-copy as `&[f64]`. Strided slices (`pts[:, ::2]`), transposes (`.T`), Fortran-order arrays, and non-`float64` arrays are rejected.

**Fix:**

```python
arr = np.ascontiguousarray(arr, dtype=np.float64)
```

For `out=` buffers, verify `buf.flags.writeable`, `buf.flags.c_contiguous`, `buf.dtype == np.float64`, and exact shape match.

---

## 12. `curve.arc_length(1e-10)` Returns Wrong Length or `DomainError`

**Cause:** Signature is `arc_length(u0=None, u1=None, tol=None)`. Passing `1e-10` positionally sets `u0 = 1e-10`, not `tol`.

**Fix:** Pass `tol` by keyword or omit it:

```python
length_default = curve.arc_length()
length_custom = curve.arc_length(tol=1e-10)
sub_arc = curve.arc_length(0.25, 0.75, tol=1e-10)
```

---

## 13. `UnsupportedRationalError`, Zero Projection Gradients, Rust `no-default-features`, and Optional Imports

- **`UnsupportedRationalError`:** `NurbsCurve.derivative_curve`, `to_scipy_bspline`, and `to_scipy_ndbspline` accept non-rational B-splines only. Use `eval_ders` / `eval_ders_batch` (or Tier 1 `deriv_order`) for rational derivatives.
- **Zero projection gradient at a point:** `project_*_distance(..., squared=False)` returns the Clarke zero subgradient (`0.0`) when $d \le 10^{-14} \cdot \text{scale}$ (use `squared=True` for a smooth $C^1$ gradient at $d = 0$). `project_curve` / `project_surface` zero out parameter sensitivities on clamped boundaries, $C^0$ kinks, and focal-point/medial-axis singularities (`clamped`, `singular`).
- **Minimal / single-threaded / `wasm32` Rust builds:** Run `cargo add rtgeomdl-core --no-default-features` to disable both `parallel` (Rayon) and `diff` (analytic VJP/JVP & LSQ differentiation). Add `--features diff` to retain pure-Rust analytic differentiation without Rayon, or `--features parallel` for multi-threaded geometry without differentiation.
- **`ImportError` on optional modules:** Install `[scipy]`, `[mesh]` (`trimesh` + `meshio`), `pyvista` (separately), `[torch]`, `[jax]`, `[jax-cuda12]`, or `[jax-cuda13]`.
