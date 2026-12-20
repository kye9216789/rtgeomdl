# Showcases & Mesh Adapters

Every example in `examples/` is executed in CI (`tests/test_showcases.py`) so code and physical assertions never drift.

---

## 1. CNC NURBS Toolpath Feedrate Scheduling (`examples/cnc_toolpath_feedrate.py`)

Fits a smooth rational NURBS toolpath to a contoured pocket (`fit_rational_curve` with `reparam="schur_odr"`), resamples at constant arc length (`resample_arc_length`), computes batch curvature (`curvature_batch`), and schedules curvature- and chord-error-limited feedrates satisfying:

$$
\kappa(s)\, v(s)^2 \le a_{\text{lat},\max}
$$

everywhere along the path, emitting verified G-code lines (`G90 G21`, `G0`, `G1`).

```bash
uv run --no-sync python examples/cnc_toolpath_feedrate.py
```

---

## 2. 1 kHz Real-Time Robotics Projection (`examples/robotics_1khz_projection.py`)

Demonstrates batch path-following foot-point projection onto a 3D interpolated trajectory curve and obstacle clearance projection onto a revolved rational NURBS surface within a 1 ms (1 kHz) real-time control budget:

- Interpolates a 3D trajectory curve (`interpolate_curve`).
- Builds an exact rational obstacle surface by revolving a semicircular NURBS arc (`make_nurbs_circle` + `make_revolved_surface`).
- Runs `project_points_batch` on both curve and surface queries, verifying 100% convergence, sub-2 cm tracking error, and strictly positive obstacle clearance.

```bash
uv run --no-sync python examples/robotics_1khz_projection.py
```

---

## 3. Framework-Free Differentiable Trajectory Optimization (`examples/diff_trajectory_opt_numpy.py`)

Optimizes the interior control points of a pinned 2D cubic B-spline trajectory around circular obstacles using `scipy.optimize.minimize(..., method="L-BFGS-B")` driven exclusively by `rtgeomdl`'s pure-Rust analytic VJP kernels (`project_curve_distance_vjp` + `curve_eval_ders_vjp`) — with **zero PyTorch or JAX dependencies**:

```bash
uv run --no-sync python examples/diff_trajectory_opt_numpy.py
```

---

## 4. PyTorch Hybrid Tier 1 + Tier 2 Shape Fitting (`examples/diff_curve_fitting_torch.py`)

Combines `fit_curve_lsq_with_plan` (Tier 2 differentiable linear LSQ), `NurbsCurveLayer(..., deriv_order=2)` (Tier 1 GPU/MPS-native evaluation & fairness penalty), and `project_curve_distance(..., squared=True)` (Tier 2 Envelope-theorem projection loss) in a single end-to-end PyTorch optimization loop using `F.softplus(raw_weights) + 0.1` positive-weight parameterization:

```bash
pip install "rtgeomdl[torch]"
uv run --no-sync python examples/diff_curve_fitting_torch.py
```

---

## 5. Untrimmed Surface Tessellation & Thin Mesh Adapters

`pip install "rtgeomdl[mesh]"` installs `trimesh` and `meshio`. `pyvista` is **not** included in the `[mesh]` extra; install it separately with `pip install pyvista` if you use `rg.to_pyvista`.

All three adapters (`to_trimesh`, `to_meshio`, `to_pyvista`) accept either an already-tessellated `TriangleMesh` or a `NurbsSurface` directly (tessellating with `nu`, `nv`, or `chord_tol`/`max_depth`):

```python
import math
import numpy as np
import rtgeomdl as rg

# Build a 3D revolved rational NURBS surface
profile_pts = np.array(
    [[1.0, 0.0, 0.0], [1.4, 0.0, 0.8], [1.1, 0.0, 1.8], [0.9, 0.0, 3.0]],
    dtype=np.float64,
)
profile = rg.NurbsCurve(3, profile_pts, rg.generate_uniform_knots(3, len(profile_pts)))
surface = rg.make_revolved_surface(
    profile,
    axis_origin=np.array([0.0, 0.0, 0.0], dtype=np.float64),
    axis_dir=np.array([0.0, 0.0, 1.0], dtype=np.float64),
    angle=2.0 * math.pi,
)

# Crack-free chord-adaptive tessellation (or surface.tessellate_uniform(nu=32, nv=32))
mesh = surface.tessellate_adaptive(chord_tol=1e-2, max_depth=6)
# Zero-copy NumPy arrays: mesh.vertices (N, 3), mesh.normals (N, 3), mesh.uvs (N, 2), mesh.faces (F, 3)

# Optional lazy-import adapters (install only what you use):
tm = rg.to_trimesh(mesh)       # requires trimesh (included in rtgeomdl[mesh])
mi = rg.to_meshio(mesh)        # requires meshio  (included in rtgeomdl[mesh])
pv_poly = rg.to_pyvista(mesh)  # requires pyvista (install separately: pip install pyvista)
```
