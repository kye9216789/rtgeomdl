# Troubleshooting & FAQ

Direct causes and fixes for installation, NumPy FFI, PyTorch, JAX, Apple MPS, CUDA, and Rust errors.

---

## 1. Installation Fails on Python 3.10 / 3.11 / 3.13 or Windows (`RTGEOMDL-142`)

**Cause:** `pyproject.toml` sets `requires-python = ">=3.12,<3.13"`, and `.github/workflows/release.yml` builds `cp312` wheels for Linux (`x86_64`/`aarch64`, `manylinux_2_28`/`musllinux_1_2`) and macOS (`arm64`/`x86_64`) only (no `abi3` wheel).

**Fix:** Create a Python 3.12 environment on Linux or macOS (`uv venv --python 3.12` or `conda create -n nurbs python=3.12`).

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

## 3. `float16` Overflow (`inf` / `NaN`) on High-Order Derivatives or `autocast` (`RTGEOMDL-143`)

**Cause:**
- Rational `deriv_order >= 2` and high-degree non-rational derivatives (`deg=7, deriv_order=4`) can exceed `float16`'s maximum finite value (`65,504`).
- `out_dtype=torch.float32` protects the forward output tensor only. If trainable `weights` or `ctrlpts` themselves have `dtype=torch.float16`, PyTorch/JAX cast backward parameter gradients back to `float16`, which can overflow to `inf`.
- On `v0.3.3`, calling `.backward()` inside `torch.amp.autocast("mps", dtype=torch.float16)` produced `w.grad = NaN` in 3/5 seeds.

**Fix:**
- Upgrade to **`v0.3.4`**, which disables ambient `torch.amp.autocast` inside all Tier 1 forward and backward contractions across CPU, CUDA, and MPS.
- For `deriv_order >= 2`, use `bfloat16`, keep trainable `ctrlpts`/`weights` in `float32` master parameters under `torch.amp.autocast`, or apply `torch.amp.GradScaler`.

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

**Cause:** All 12 Tier 2 PyTorch functions (`eval_*`, `project_*`, `fit_*_lsq*`) bridge to Rust `float64` VJP kernels and support 1st-order autograd only.

**Fix:** Use Tier 1 (`NurbsCurveLayer` / `NurbsSurfaceLayer` in PyTorch; `make_curve_eval_fn` / `make_surface_eval_fn` in JAX) for 2nd-order derivatives or Hessian-vector products.

---

## 7. `fit_curve_lsq` Unpacking Error

**Cause:** `fit_curve_lsq` returns `(ctrlpts, knots, params)` (`knots` second, `params` third). `fit_surface_lsq` returns `(ctrlpts, knots_u, knots_v, params_u, params_v)`.

**Fix:** Unpack in exact order:

```python
ctrlpts, knots, params = fit_curve_lsq(points, degree=3, num_ctrlpts=8)
```

---

## 8. Batched Inputs Rejected by `project_curve_distance` / `project_surface_distance`

**Cause:** `project_curve_distance`, `project_surface_distance`, `project_curve`, and `project_surface` accept a **single unbatched curve `(M, D)` or surface `(Nu, Nv, D)`** in both `rtgeomdl.torch` and `rtgeomdl.jax`.

**Fix:** Pass `(M, D)` control points (and optional `(M,)` weights) with `targets` of shape `(N_targets, D)`.

---

## 9. Apple MPS Errors (`float64` `TypeError`, CSR `NotImplementedError`, Slow `LBFGS`)

- **`float64` `TypeError`:** Apple Metal does not support `torch.float64`. Use `dtype=torch.float32` or `torch.bfloat16` on `device="mps"`.
- **Sparse CSR `NotImplementedError`:** `basis_matrix_torch_csr` does not run on MPS. Use `NurbsCurveLayer` or `NurbsSurfaceLayer`.
- **Slow `LBFGS(..., line_search_fn="strong_wolfe")`:** PyTorch's Strong Wolfe line search triggers repeated CPU–GPU scalar syncs on MPS. Use Adam/AdamW on MPS or run L-BFGS on CPU/CUDA.

---

## 10. JAX Issues (Linux GPU, `x32`, `B=0` `JaxRuntimeError`)

- **JAX runs on CPU on a Linux NVIDIA GPU host:** `pip install "rtgeomdl[jax]"` installs CPU-only `jaxlib`. Install `pip install "rtgeomdl[jax-cuda12]"` or `pip install "rtgeomdl[jax-cuda13]"`.
- **`check_grads` fails in `x32`:** JAX defaults to `float32`. Call `jax.config.update("jax_enable_x64", True)` before constructing arrays.
- **`JaxRuntimeError` on `B=0` inside `jax.jit`:** Traced `B=0` inputs validate domain and singleton weights via `jax.debug.callback`, which XLA wraps in `JaxRuntimeError`. Inspect the chained cause message for the underlying `DomainError` or `NurbsError`.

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
