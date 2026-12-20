# PyTorch Bridge (`rtgeomdl.torch`)

Install with `pip install "rtgeomdl[torch]"` (requires `torch >= 2.2`). See the [Differentiable NURBS Guide](../differentiable.md) for architecture diagrams, decision tables, and end-to-end training tutorials.

---

## Tier 1: GPU / MPS-Native Fixed-Parameter Layers (1st & 2nd-Order AD)

::: rtgeomdl.torch.NurbsCurveLayer
    options:
      members:
        - forward

::: rtgeomdl.torch.NurbsSurfaceLayer
    options:
      members:
        - forward

::: rtgeomdl.torch.basis_matrix_torch_csr

---

## Tier 2: Dynamic-Parameter Evaluation, Projection & Linear LSQ (1st-Order AD)

### Dynamic Evaluation

::: rtgeomdl.torch.eval_curve
::: rtgeomdl.torch.eval_curve_ders
::: rtgeomdl.torch.eval_surface
::: rtgeomdl.torch.eval_surface_grid

### Projection Distance & Full KKT-IFT Projection

::: rtgeomdl.torch.project_curve_distance
::: rtgeomdl.torch.project_surface_distance
::: rtgeomdl.torch.project_curve
::: rtgeomdl.torch.project_surface

### Differentiable Linear Least-Squares Fitting

::: rtgeomdl.torch.fit_curve_lsq
::: rtgeomdl.torch.fit_curve_lsq_with_plan
::: rtgeomdl.torch.fit_surface_lsq
::: rtgeomdl.torch.fit_surface_lsq_with_plan
