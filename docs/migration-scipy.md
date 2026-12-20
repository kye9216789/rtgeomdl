# Upgrading from `scipy.interpolate`

`scipy.interpolate.BSpline` and `NdBSpline` handle non-rational B-splines. `rtgeomdl` converts to and from both classes and adds rational weights, exact conics, 3D surface construction, closest-point projection, arc-length resampling, sparse rational/derivative basis matrices, and PyTorch/JAX differentiation.

---

## Installation

```bash
pip install "rtgeomdl[scipy]"
```

Pass `as_csr_tuple=True` to `basis_matrix`, `knot_basis_matrix`, `surface_basis_matrices`, or `surface_basis_matrix` to return raw `(data, indices, indptr, shape)` NumPy arrays without installing SciPy.

---

## Bidirectional Converters

```python
import numpy as np
from scipy.interpolate import BSpline
import rtgeomdl as rg

t = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
c = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, -1.0], [3.0, 1.0], [4.0, 0.0]], dtype=np.float64)
bspl = BSpline(t, c, k=3)

curve = rg.from_scipy_bspline(bspl)
bspl_back = rg.to_scipy_bspline(curve)
```

For tensor-product surfaces, use `rg.from_scipy_ndbspline(ndbspl)` and `rg.to_scipy_ndbspline(surface)`.

!!! note "Non-rational constraint"
    `to_scipy_bspline` and `to_scipy_ndbspline` raise `rtgeomdl.UnsupportedRationalError` if the input curve or surface has rational weights.

---

## Sparse CSR Basis Matrices

`scipy.interpolate.BSpline.design_matrix` supports 0th-order non-rational curves only. `rtgeomdl.basis_matrix` supports arbitrary derivative orders (`order >= 0`), rational NURBS (`rational=True`), and tensor-product surfaces:

```python
import numpy as np
import rtgeomdl as rg

ctrlpts = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
weights = np.array([1.0, np.sqrt(0.5), 1.0], dtype=np.float64)
knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
arc = rg.NurbsCurve(2, ctrlpts, knots, weights)

u = np.linspace(0.0, 1.0, 128, dtype=np.float64)
B0 = rg.basis_matrix(arc, u, order=0, rational=True)
B1 = rg.basis_matrix(arc, u, order=1, rational=True)

assert np.allclose(B0 @ arc.ctrlpts, arc.eval_batch(u))
assert np.allclose(B1 @ arc.ctrlpts, arc.eval_ders_batch(u, 1)[:, 1, :])
```

---

## API Mapping

| `scipy.interpolate` | `rtgeomdl` | Added Capability |
| :--- | :--- | :--- |
| `BSpline(t, c, k)` | `NurbsCurve(degree, ctrlpts, knots, weights=None)` | Rational weights, exact conics, `out=` preallocated buffers |
| `NdBSpline((tu, tv), c, (ku, kv))` | `NurbsSurface(...)` | Rational surfaces, normals, curvature, adaptive tessellation |
| `BSpline.design_matrix(x, t, k)` | `basis_matrix(curve, u, order=0, rational=False)` | Arbitrary derivative order `order >= 0`, rational basis $R_i^{(k)}(u)$, separable surface `(Bu, Bv)`, 3.3×–5.9× faster initialization |
| `make_interp_spline` | `interpolate_curve` / `interpolate_surface` | Chord/centripetal parameterization, end derivatives, periodic curves |
| `make_lsq_spline` | `approximate_curve` / `approximate_curve_constrained` | Point/derivative constraints, fairness smoothing, error-bounded knot removal |
| — | `fit_rational_curve` / `fit_conic_arc` | Joint control-point, weight, and foot-point (Schur ODR) optimization |
| — | `project_point` / `project_points_batch` | AABB + safeguarded Newton closest-point projection |
| — | `curve_eval_vjp`, `project_curve_distance_vjp`, `CurveLsqDiffPlan`, `rtgeomdl.torch`, `rtgeomdl.jax` | Exact analytic gradients for SciPy, PyTorch, and JAX ([Differentiable NURBS](differentiable.md)) |
