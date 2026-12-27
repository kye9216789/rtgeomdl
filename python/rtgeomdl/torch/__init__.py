from __future__ import annotations

try:
    import torch as _torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise ImportError(
        "PyTorch is required to use rtgeomdl.torch; install with `pip install rtgeomdl[torch]`"
    ) from exc

del _torch

from rtgeomdl.torch._common import (
    basis_matrix_torch_csr,
    hodograph_matrix,
    hodograph_matrix_torch_csr,
)
from rtgeomdl.torch.layers import NurbsCurveLayer, NurbsSurfaceLayer
from rtgeomdl.torch.ops_eval import (
    eval_curve,
    eval_curve_ders,
    eval_surface,
    eval_surface_grid,
)
from rtgeomdl.torch.ops_project_fit import (
    fit_curve_lsq,
    fit_curve_lsq_with_plan,
    fit_surface_lsq,
    fit_surface_lsq_with_plan,
    project_curve,
    project_curve_distance,
    project_surface,
    project_surface_distance,
)

__all__ = [
    "NurbsCurveLayer",
    "NurbsSurfaceLayer",
    "basis_matrix_torch_csr",
    "eval_curve",
    "eval_curve_ders",
    "eval_surface",
    "eval_surface_grid",
    "fit_curve_lsq",
    "fit_curve_lsq_with_plan",
    "fit_surface_lsq",
    "fit_surface_lsq_with_plan",
    "hodograph_matrix",
    "hodograph_matrix_torch_csr",
    "project_curve",
    "project_curve_distance",
    "project_surface",
    "project_surface_distance",
]
