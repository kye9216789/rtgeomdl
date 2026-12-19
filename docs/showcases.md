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

```python
import rtgeomdl as rg

mesh = surface.tessellate_adaptive(chord_tol=1e-2, max_depth=6)
# Zero-copy NumPy arrays: mesh.vertices (N, 3), mesh.normals (N, 3), mesh.uvs (N, 2), mesh.faces (F, 3)

# Optional lazy-import adapters (install only what you use):
tm = rg.to_trimesh(mesh)
pv_poly = rg.to_pyvista(mesh)
mi = rg.to_meshio(mesh)
```
