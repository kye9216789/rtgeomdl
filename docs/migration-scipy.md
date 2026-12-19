# Upgrading from `scipy.interpolate`

`scipy.interpolate.BSpline` and `NdBSpline` are excellent for non-rational 1D/ND splines. `rtgeomdl` interoperates directly with them and extends your pipeline when you need **rational weights, exact conics, 3D surfaces, foot-point projection, arc-length resampling, or sparse basis matrices**.

## Bidirectional Converters

```python
import numpy as np
from scipy.interpolate import BSpline, NdBSpline
import rtgeomdl as rg

# SciPy -> rtgeomdl
curve = rg.from_scipy_bspline(bspl)
surface = rg.from_scipy_ndbspline(ndbspl)

# rtgeomdl (non-rational) -> SciPy
bspl_back = rg.to_scipy_bspline(curve)
ndbspl_back = rg.to_scipy_ndbspline(surface)
```

## API Mapping

| `scipy.interpolate` | `rtgeomdl` | Added Capability |
|---|---|---|
| `BSpline(t, c, k)` | `NurbsCurve(degree, ctrlpts, knots, weights=None)` | Optional rational weights, exact conics, `out=` zero-copy |
| `NdBSpline((tu, tv), c, (ku, kv))` | `NurbsSurface(...)` | Rational surfaces, normals, Gaussian/mean curvature, tessellation |
| `BSpline.design_matrix(x, t, k)` | `basis_matrix(curve, u, order=0, rational=False)` | Arbitrary derivative order `order >= 0`, rational basis `R_i^(k)(u)`, separable surface `(Bu, Bv)` |
| `make_interp_spline` | `interpolate_curve` / `interpolate_surface` | Chord/centripetal parameterization, end derivatives, periodic curves |
| `make_lsq_spline` | `approximate_curve` / `approximate_curve_constrained` | Point/derivative constraints, fairness smoothing, error-bounded knot reduction |
| *(not available)* | `fit_rational_curve` / `fit_conic_arc` | Joint control-point + weight + foot-point (ODR) nonlinear optimization |
| *(not available)* | `project_point` / `project_points_batch` | Real-time AABB + Newton closest-point projection |
