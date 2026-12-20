# Showcases & Mesh Adapters

Both scripts in `examples/` run in CI via `tests/test_showcases.py`.

---

## 1. CNC NURBS Toolpath Feedrate Scheduling (`examples/cnc_toolpath_feedrate.py`)

Fits a rational NURBS toolpath to a contoured pocket (`fit_rational_curve` with `reparam="schur_odr"`), resamples at constant arc length (`resample_arc_length`), computes curvature (`curvature_batch`), and schedules feedrates satisfying:

$$
\kappa(s)\, v(s)^2 \le a_{\text{lat},\max}
$$

emitting G-code lines (`G90 G21`, `G0`, `G1`).

```bash
uv run --no-sync python examples/cnc_toolpath_feedrate.py
```

---

## 2. 1 kHz Real-Time Robotics Projection (`examples/robotics_1khz_projection.py`)

Runs batch closest-point projection onto a 3D interpolated trajectory curve and a revolved rational obstacle surface within a 1 ms (1 kHz) control budget:

- Interpolates a 3D trajectory with `interpolate_curve`.
- Constructs a rational obstacle surface with `make_nurbs_circle` and `make_revolved_surface`.
- Calls `project_points_batch` on curve and surface queries and checks convergence, tracking error, and obstacle clearance.

```bash
uv run --no-sync python examples/robotics_1khz_projection.py
```

---

## 3. Differentiable Robotics Workloads

Complete runnable differentiation examples (NumPy + SciPy `L-BFGS-B`, PyTorch Tier 1 + Tier 2, and JAX `jit + grad`) are in [Differentiable NURBS](differentiable.md). Benchmarked robotics path-planning results (60-epoch policy training, 50-tick online MPC replanning, 3D quadrotor Minimum-Snap, and 14-DoF dual-arm coordination) are in [Benchmarks](benchmarks.md).

---

## 4. Untrimmed Surface Tessellation and Mesh Adapters

`pip install "rtgeomdl[mesh]"` installs `trimesh` and `meshio`. `pyvista` is not included in `[mesh]`; install it separately with `pip install pyvista` to use `rg.to_pyvista`.

`to_trimesh`, `to_meshio`, and `to_pyvista` accept either a `TriangleMesh` or a `NurbsSurface` directly:

```python
import math
import numpy as np
import rtgeomdl as rg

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

mesh = surface.tessellate_adaptive(chord_tol=1e-2, max_depth=6)
# mesh.vertices: (N, 3), mesh.normals: (N, 3), mesh.uvs: (N, 2), mesh.faces: (F, 3)

tm = rg.to_trimesh(mesh)       # requires trimesh (in rtgeomdl[mesh])
mi = rg.to_meshio(mesh)        # requires meshio  (in rtgeomdl[mesh])
pv_poly = rg.to_pyvista(mesh)  # requires pyvista (pip install pyvista)
```
