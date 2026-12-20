# Troubleshooting & FAQ

Quick fixes for the most common issues across NumPy FFI, differentiable PyTorch/JAX workflows, and Rust builds.

---

## 1. `ValueError: ... must be a C-contiguous ... float64 numpy.ndarray`

**Cause:** `rtgeomdl`'s PyO3 boundary borrows NumPy buffers zero-copy as `&[f64]`. Non-contiguous views (strided slices like `pts[:, ::2]`, transposes `.T`, Fortran-order arrays) or `float32`/`int64` arrays cannot be borrowed directly.

**Fix:** Convert explicitly once at the boundary:

```python
arr = np.ascontiguousarray(arr, dtype=np.float64)
```

For `out=` buffers on `eval_batch`, `eval_ders_batch`, and `eval_grid`, ensure the buffer is writeable (`buf.flags.writeable`), C-contiguous, `np.float64`, and matches the exact expected shape.

---

## 2. `NurbsError: weight at index ... must be finite and strictly positive`

**Cause:** Rational NURBS weights must satisfy $0 < w_i < \infty$. During gradient descent in PyTorch or JAX, optimizing raw weights directly allows a weight to step to $\le 0$.

**Fix:** Parameterize weights through a smooth strictly-positive transform:

```python
# PyTorch
weights = torch.nn.functional.softplus(raw_weights) + 0.1

# JAX
weights = jax.nn.softplus(raw_weights) + 0.1
```

---

## 3. `NotImplementedError: PyTorch does not support sparse CSR tensors on MPS`

**Cause:** Calling `rtgeomdl.torch.basis_matrix_torch_csr(..., device="mps")` hits an upstream PyTorch limitation (MPS lacks sparse CSR kernels).

**Fix:** Use `NurbsCurveLayer` or `NurbsSurfaceLayer` instead. Tier 1 layers precompute dense or banded tables and run natively on Apple Silicon MPS (including deterministic chunked-GEMM mode when `torch.use_deterministic_algorithms(True)` is enabled).

---

## 4. `curve.arc_length(1e-10)` returns an unexpected length or `DomainError`

**Cause:** The signature of `NurbsCurve.arc_length` is:

```python
curve.arc_length(u0: float | None = None, u1: float | None = None, tol: float | None = None) -> float
```

Passing `1e-10` positionally sets `u0 = 1e-10` (the integration start parameter), not `tol`.

**Fix:** Always pass `tol` as a keyword argument — or omit it to use `v0.3.0`'s scale-relative default:

```python
length_default = curve.arc_length()
length_custom = curve.arc_length(tol=1e-10)
sub_arc = curve.arc_length(0.25, 0.75, tol=1e-10)
```

---

## 5. `UnsupportedRationalError` on `derivative_curve` or `to_scipy_bspline`

**Cause:** Polynomial B-spline derivative curves (`NurbsCurve.derivative_curve`) and SciPy `BSpline`/`NdBSpline` objects are mathematically non-rational only; the derivative of a rational NURBS of degree $p$ is a rational curve of degree $2p$, not a degree-$(p-1)$ B-spline.

**Fix:**
- To compute exact rational derivatives of any order $k \ge 0$ (even $k > p$), call `curve.eval_ders(u, order)` or `curve.eval_ders_batch(u, order)`.
- For differentiable rational derivatives, use `NurbsCurveLayer(..., deriv_order=k)` (Tier 1) or `eval_curve_ders` / `curve_eval_ders_vjp` (Tier 2 / Core).

---

## 6. JAX `float32` (`x32`) precision vs `jax.test_util.check_grads`

**Cause:** JAX defaults to `float32` (`jax_enable_x64=False`). While `rtgeomdl.jax` runs cleanly in both `x32` and `x64` modes, finite-difference gradient checks with tight tolerances (`1e-6` or tighter) require `float64`.

**Fix:** Enable 64-bit mode before creating JAX arrays:

```python
import jax
jax.config.update("jax_enable_x64", True)
```

---

## 7. Why is my projection gradient `0.0` at a point?

**Cause:** By design, `rtgeomdl` guarantees **zero `NaN` / `Inf` propagation** on geometric singular sets:
- `project_*_distance(..., squared=False)` returns the Clarke zero subgradient (`0.0`) when $d \le 10^{-14} \cdot \text{scale}$. Switch to `squared=True` if you want a smooth $C^1$ gradient everywhere around $d = 0$.
- `project_curve` / `project_surface` zero out parameter sensitivities along active clamped boundaries (`clamped` / `clamped_u` / `clamped_v`), interior $C^0$ kinks, and focal points / medial-axis singularities (`singular`). Inspect `CurveProjectVjp.clamped` / `.singular` via the Core VJP API when diagnosing singular regions.

---

## 8. Building `rtgeomdl-core` for `wasm32`, embedded, or single-threaded Rust

**Cause:** By default `rtgeomdl-core` enables the `parallel` feature (`rayon` + `faer/rayon`), which requires OS threads.

**Fix:** Disable default features:

```bash
cargo add rtgeomdl-core --no-default-features
```

All core geometry, fitting, projection, and differentiation algorithms work identically without `parallel`.

---

## 9. `ImportError` when calling `to_pyvista`, `basis_matrix`, or `rtgeomdl.torch` / `rtgeomdl.jax`

**Cause:** Optional integrations are lazily imported so core users install only `numpy`.

**Fix:** Install the matching extra:

- `basis_matrix` / `from_scipy_*`: `pip install "rtgeomdl[scipy]"` (or pass `as_csr_tuple=True` for raw CSR NumPy arrays with no SciPy)
- `to_trimesh` / `to_meshio`: `pip install "rtgeomdl[mesh]"`
- `to_pyvista`: `pip install pyvista` *(not included in `[mesh]`)*
- `rtgeomdl.torch`: `pip install "rtgeomdl[torch]"`
- `rtgeomdl.jax`: `pip install "rtgeomdl[jax]"`
