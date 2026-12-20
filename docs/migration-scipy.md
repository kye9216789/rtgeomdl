# Upgrading from `scipy.interpolate`

`scipy.interpolate.BSpline` and `NdBSpline` are strong tools for non-rational 1D and ND polynomial B-splines. `rtgeomdl` interoperates bidirectionally with them and extends your pipeline when you need **rational weights, exact conics, 3D surfaces, foot-point projection, arc-length resampling, rational sparse basis matrices, or analytic gradients for PyTorch/JAX (`v0.3.0`)**.

---

## Bidirectional Converters

Install the SciPy extra with `pip install "rtgeomdl[scipy]"`:

```python
import numpy as np
from scipy.interpolate import BSpline, NdBSpline
import rtgeomdl as rg

# Build a 2D quadratic SciPy BSpline
t = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
c = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 2.0], [3.0, 0.0]], dtype=np.float64)
bspl = BSpline(t, c, k=2)

# Build a 3D biquadratic SciPy NdBSpline
tu = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
tv = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
ug, vg = np.meshgrid(np.linspace(0.0, 1.0, 3), np.linspace(0.0, 1.0, 3), indexing="ij")
c_surf = np.stack([ug, vg, ug * (1.0 - ug) + vg * (1.0 - vg)], axis=-1)
ndbspl = NdBSpline((tu, tv), c_surf, (2, 2))

# SciPy -> rtgeomdl
curve = rg.from_scipy_bspline(bspl)
surface = rg.from_scipy_ndbspline(ndbspl)

# rtgeomdl (non-rational) -> SciPy
bspl_back = rg.to_scipy_bspline(curve)
ndbspl_back = rg.to_scipy_ndbspline(surface)
```

!!! note "Rational curves & surfaces"
    `scipy.interpolate.BSpline` and `NdBSpline` are non-rational only. Calling `to_scipy_bspline` or `to_scipy_ndbspline` on a rational NURBS raises `UnsupportedRationalError`.

---

## Sparse CSR Basis Matrices (`surface_basis_matrices` & `as_csr_tuple`)

By default, `basis_matrix`, `knot_basis_matrix`, `surface_basis_matrices`, and `surface_basis_matrix` return `scipy.sparse.csr_matrix` objects. Pass `as_csr_tuple=True` to receive raw `(data, indices, indptr, shape)` NumPy arrays without requiring `scipy`:

```python
import numpy as np
import rtgeomdl as rg

ctrlpts_c = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 2.0], [3.0, 0.0]], dtype=np.float64)
curve = rg.NurbsCurve(2, ctrlpts_c, rg.generate_uniform_knots(2, len(ctrlpts_c)))

ug, vg = np.meshgrid(np.linspace(0.0, 1.0, 3), np.linspace(0.0, 1.0, 3), indexing="ij")
ctrlpts_s = np.ascontiguousarray(
    np.stack([ug, vg, ug * (1.0 - ug) + vg * (1.0 - vg)], axis=-1),
    dtype=np.float64,
)
knots_uv = rg.generate_uniform_knots(2, 3)
surface = rg.NurbsSurface(2, 2, ctrlpts_s, knots_uv, knots_uv)

u = np.linspace(0.0, 1.0, 64, dtype=np.float64)
v = np.linspace(0.0, 1.0, 64, dtype=np.float64)

# Curve basis matrix (arbitrary derivative order & optional rational basis R_i^(k))
B_curve = rg.basis_matrix(curve, u, order=0, rational=False)

# Knot-only basis matrix without constructing a curve object
B_knot = rg.knot_basis_matrix(curve.knots, curve.degree, u, order=1)

# Separable surface basis matrices (Bu, Bv) as scipy.sparse.csr_matrix
Bu, Bv = rg.surface_basis_matrices(surface, u, v, deriv_u=0, deriv_v=0)

# Combined (or rational) surface basis matrix at scattered (u, v) pairs
B_surf = rg.surface_basis_matrix(surface, u, v, rational=False)

# Zero-dependency raw CSR tuple (data, indices, indptr, shape) without SciPy
data, indices, indptr, shape = rg.basis_matrix(curve, u, order=1, as_csr_tuple=True)
```

---

## API Mapping

| `scipy.interpolate` | `rtgeomdl` | Added Capability |
| :--- | :--- | :--- |
| `BSpline(t, c, k)` | `NurbsCurve(degree, ctrlpts, knots, weights=None)` | Optional rational weights, exact conics, `out=` zero-copy, Rayon parallelism |
| `NdBSpline((tu, tv), c, (ku, kv))` | `NurbsSurface(...)` | Rational surfaces, normals, Gaussian/mean curvature, crack-free tessellation |
| `BSpline.design_matrix(x, t, k)` | `basis_matrix` / `knot_basis_matrix` / `surface_basis_matrices` / `surface_basis_matrix` | Arbitrary derivative orders, rational basis $R_i^{(k)}(u)$, separable `(Bu, Bv)` or combined surface CSR, optional `as_csr_tuple=True` |
| `make_interp_spline` | `interpolate_curve` / `interpolate_surface` | Chord/centripetal parameterization, end derivatives, Hermite & periodic curves |
| `make_lsq_spline` | `approximate_curve` / `approximate_curve_constrained` | Point/derivative constraints, fairness smoothing, error-bounded knot reduction |
| *(not available)* | `fit_rational_curve` / `fit_conic_arc` | Joint control-point + weight + foot-point (Schur ODR) nonlinear optimization |
| *(not available)* | `project_point` / `project_points_batch` | Real-time AABB + safeguarded Newton closest-point projection |
| *(not available)* | `curve_eval_vjp`, `project_curve_distance_vjp`, `CurveLsqDiffPlan`, `rtgeomdl.torch`, `rtgeomdl.jax` | Exact analytic gradients (`v0.3.0`) for `scipy.optimize.minimize`, PyTorch, and JAX — see [Differentiable NURBS](differentiable.md) |
