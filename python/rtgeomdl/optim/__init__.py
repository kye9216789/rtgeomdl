from __future__ import annotations

try:
    import torch as _torch
except ImportError as exc:
    raise ImportError(
        "PyTorch is required to use rtgeomdl.optim; install with `pip install rtgeomdl[torch]`"
    ) from exc

del _torch

from rtgeomdl.optim.alm import (
    ALMConfig,
    AugmentedLagrangianState,
    BatchedALMSession,
    solve_batched_alm,
)
from rtgeomdl.optim.bounds import ConvexHullBounds
from rtgeomdl.optim.lbfgs import BatchedLBFGS, LBFGSConfig
from rtgeomdl.torch._common import hodograph_matrix

__all__ = [
    "ALMConfig",
    "AugmentedLagrangianState",
    "BatchedALMSession",
    "BatchedLBFGS",
    "ConvexHullBounds",
    "LBFGSConfig",
    "hodograph_matrix",
    "solve_batched_alm",
]
