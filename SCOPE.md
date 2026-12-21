# Scope & Explicit Non-Goals

`rtgeomdl` is **a fast, differentiable, fitting-first NURBS math kernel** for Python and Rust data, ML, robotics, and scientific computing pipelines.

## What `rtgeomdl` Owns (Four Core Verbs)

1. **Evaluate** — Exact, zero-copy, Rayon-parallel evaluation of B-spline and rational NURBS curves and tensor-product surfaces, including exact higher-order derivatives, normals, curvature, arc length, and sparse basis matrices.
2. **Project** — Fast convex-hull AABB pruning and safeguarded Newton point projection / inversion on curves and surfaces, plus transversal curve-curve and ray-surface queries.
3. **Fit** — Global and local interpolation, least-squares and constrained approximation, fairness-penalized fitting, conic arc fitting, and **real-time joint rational NURBS fitting** (simultaneous control-point and weight optimization via VarPro / banded Levenberg-Marquardt / Schur ODR).
4. **Differentiate** — Exact analytic sensitivities (VJP/JVP for curve/surface evaluation and derivatives, Envelope-theorem distance gradients, KKT/IFT projection gradients, and differentiable linear LSQ layers) with optional GPU/JIT-native PyTorch (`rtgeomdl.torch`) and JAX (`rtgeomdl.jax`) bridges.

Supporting primitives directly tied to these verbs — knot insertion/refinement/removal, degree elevation/reduction, Bezier decomposition, hodograph derivative matrices, optional robot-agnostic spline optimization helpers (`rtgeomdl.optim`: convex-hull continuous-time bounds, CUDA-Graph batched L-BFGS, and Augmented Lagrangian updates), surface construction (revolved, ruled, swept, lofted, Gordon, Coons), Chapter 11 shape modification, per-patch tessellation, `geomdl` migration (`rtgeomdl.compat`), and thin interoperability converters (`scipy`, `trimesh`, `PyVista`, `rhino3dm`, `OCP`, `splinepy`) — are in scope.

## Explicit Non-Goals

To stay numerically bulletproof, dependency-light (`#![forbid(unsafe_code)]`, zero external BLAS/LAPACK), and maintainable over the long term, `rtgeomdl` explicitly does **not** aim to become a solid CAD kernel, robotics simulator, or finite-element solver. The following are out of scope:

- **No robot URDF/MJCF parsers, FK/IK kinematics, or collision/SDF engines:** `rtgeomdl.optim` provides robot-agnostic spline math and generic batched solvers only; kinematics, robot descriptions, and scene collision checks belong in external robotics stacks (e.g. `MuJoCo`, `Pinocchio`, `Drake`, `cuRobo`, or user PyTorch modules).

- **No B-Rep solid modeling topology:** No shells, solids, Boolean operations (`union`/`cut`/`intersect`), edge filleting, chamfering, or shelling. Use `OpenCASCADE` (`OCP`/`pythonOCC`) or `truck`/`monstertruck` for B-Rep topology and interoperate via converters.
- **No general surface-surface intersection (SSI):** No general topological loop-finding, tangential contact, or singular branch-switching SSI solver.
- **No watertight multi-patch trimmed tessellation:** Per-patch untrimmed tessellation is in scope; crack-free stitching across trimmed B-Rep seam topology is not.
- **No 3D surface offset with self-intersection trimming:** Topology trimming of self-intersecting 3D offset shells belongs to B-Rep kernels.
- **No in-tree STEP or IGES readers:** Parsing arbitrary vendor dialects (SolidWorks, CATIA, NX, Creo) is out of scope in `rtgeomdl-core`. Geometry-only writers and optional bridges to dedicated Rust/Python codecs (`cadmpeg`, `rhino3dm`, `OCP`) are preferred.
- **No IGA/FEA assembly or PDE solvers:** Use `splinepy`, `GeoPDEs`, or `tIGAr` for isogeometric analysis; `rtgeomdl` provides geometry fitting and conversion.
- **No full GUI CAD application:** Interactive demos and browser playgrounds exist strictly for visualization, education, and benchmarking.

## Engineering Invariants

- **Oracle-First Development:** Every new numerical capability must have an independent verification oracle (analytic ground truth, finite-difference / `gradcheck`, geometric invariants, or cross-library parity) before merging.
- **Safety & Portability:** `#![forbid(unsafe_code)]` in `rtgeomdl-core`, pure-Rust linear algebra (`faer` + banded solvers), and strict C-contiguous `f64` zero-copy Python boundaries.
