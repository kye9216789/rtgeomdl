# Showcases & Mesh Adapters

Every example in `examples/` is executed in CI (`tests/test_showcases.py`) so code and physical assertions never drift.

## 1. CNC NURBS Toolpath Feedrate Scheduling (`examples/cnc_toolpath_feedrate.py`)

Fits a smooth rational NURBS toolpath to a contoured pocket, resamples at constant arc length (`resample_arc_length`), computes batch curvature (`curvature_batch`), and schedules curvature- and chord-error-limited feedrates satisfying $\kappa(s) v(s)^2 \le a_{\text{lat},\max}$ everywhere.

```bash
uv run python examples/cnc_toolpath_feedrate.py
```

## 2. 1 kHz Real-Time Robotics Projection (`examples/robotics_1khz_projection.py`)

Demonstrates batch path-following foot-point projection onto a 3D trajectory curve and obstacle clearance projection onto a revolved NURBS surface within a 1 ms (1 kHz) control budget.

```bash
uv run python examples/robotics_1khz_projection.py
```

## 3. Untrimmed Surface Tessellation & Thin Mesh Adapters

`pip install "rtgeomdl[mesh]"` installs `trimesh` and `meshio`. `pyvista` is **not** included in the `[mesh]` extra; install it separately with `pip install pyvista` if you use `rg.to_pyvista`.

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
