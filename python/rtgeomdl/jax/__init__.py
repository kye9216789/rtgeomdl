from __future__ import annotations

try:
    import jax as _jax
    import jax.numpy as _jnp
    from jax.experimental import sparse as _jsparse
except ImportError as exc:
    raise ImportError(
        "JAX is required to use rtgeomdl.jax; install with `pip install rtgeomdl[jax]`"
    ) from exc

del _jax, _jnp, _jsparse

from rtgeomdl.jax._common import (
    basis_matrix_jax_bcoo,
    hodograph_matrix,
    hodograph_matrix_jax_bcoo,
)
from rtgeomdl.jax.layers import make_curve_eval_fn, make_surface_eval_fn
from rtgeomdl.jax.ops_eval import (
    eval_curve,
    eval_curve_ders,
    eval_surface,
    eval_surface_grid,
)
from rtgeomdl.jax.ops_fit import (
    fit_curve_lsq,
    fit_curve_lsq_with_plan,
    fit_surface_lsq,
    fit_surface_lsq_with_plan,
)
from rtgeomdl.jax.ops_project import (
    project_curve,
    project_curve_distance,
    project_surface,
    project_surface_distance,
)

__all__ = [
    "basis_matrix_jax_bcoo",
    "eval_curve",
    "eval_curve_ders",
    "eval_surface",
    "eval_surface_grid",
    "fit_curve_lsq",
    "fit_curve_lsq_with_plan",
    "fit_surface_lsq",
    "fit_surface_lsq_with_plan",
    "hodograph_matrix",
    "hodograph_matrix_jax_bcoo",
    "make_curve_eval_fn",
    "make_surface_eval_fn",
    "project_curve",
    "project_curve_distance",
    "project_surface",
    "project_surface_distance",
]
