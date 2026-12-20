# Core Engine (`rtgeomdl`)

All core classes, exceptions, and analytic differentiation functions are re-exported at the top level of `rtgeomdl` from the compiled Rust extension `rtgeomdl._core`.

---

## Differentiable NURBS (`v0.3.0`)

### Evaluation & Derivative Sensitivities (VJP / JVP)

::: rtgeomdl._core.curve_eval_vjp
::: rtgeomdl._core.curve_eval_jvp
::: rtgeomdl._core.curve_eval_ders_vjp
::: rtgeomdl._core.curve_eval_ders_jvp
::: rtgeomdl._core.surface_eval_vjp
::: rtgeomdl._core.surface_eval_jvp
::: rtgeomdl._core.surface_eval_grid_vjp
::: rtgeomdl._core.surface_eval_ders1_vjp

### Projection Sensitivities (Envelope Theorem & KKT-IFT)

::: rtgeomdl._core.project_curve_distance_vjp
::: rtgeomdl._core.project_surface_distance_vjp
::: rtgeomdl._core.project_curve_vjp
::: rtgeomdl._core.project_surface_vjp

### Differentiable Linear LSQ Plans

::: rtgeomdl._core.CurveLsqDiffPlan
    options:
      members:
        - from_points
        - solve
        - vjp
        - degree
        - num_ctrlpts
        - num_points
        - pin_endpoints
        - smoothing_lambda
        - params
        - knots

::: rtgeomdl._core.SurfaceLsqDiffPlan
    options:
      members:
        - from_grid
        - solve
        - vjp
        - degree_u
        - degree_v
        - num_ctrlpts_u
        - num_ctrlpts_v
        - num_points_u
        - num_points_v
        - pin_endpoints
        - smoothing_lambda
        - params_u
        - params_v
        - knots_u
        - knots_v

### VJP Result Containers

::: rtgeomdl._core.CurveEvalVjp
::: rtgeomdl._core.SurfaceEvalVjp
::: rtgeomdl._core.CurveProjectDistanceVjp
::: rtgeomdl._core.SurfaceProjectDistanceVjp
::: rtgeomdl._core.CurveProjectVjp
::: rtgeomdl._core.SurfaceProjectVjp

---

## Core Geometry & Result Types

::: rtgeomdl._core.NurbsCurve
    options:
      members:
        - eval
        - eval_batch
        - eval_ders
        - eval_ders_batch
        - basis_matrix_csr
        - arc_length
        - param_at_length
        - arc_length_params
        - resample_arc_length
        - project_point
        - project_points_batch

::: rtgeomdl._core.NurbsSurface
    options:
      members:
        - eval
        - eval_batch
        - eval_grid
        - eval_ders
        - eval_ders_batch
        - tessellate_uniform
        - tessellate_adaptive
        - project_point
        - project_points_batch

::: rtgeomdl._core.TriangleMesh
::: rtgeomdl._core.FitResult
::: rtgeomdl._core.ProjectionResult
::: rtgeomdl._core.BatchProjection

---

## Exceptions

::: rtgeomdl._core.NurbsError
::: rtgeomdl._core.DomainError
::: rtgeomdl._core.SingularSystemError
::: rtgeomdl._core.ConvergenceError
::: rtgeomdl._core.UnsupportedRationalError
