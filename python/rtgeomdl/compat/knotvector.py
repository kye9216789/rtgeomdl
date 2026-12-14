from __future__ import annotations

from collections.abc import Sequence
import math
import numpy as np
import rtgeomdl


def generate(
    degree: int,
    num_ctrlpts: int,
    clamped: bool = True,
) -> list[float]:
    deg = int(degree)
    n_pts = int(num_ctrlpts)
    if clamped:
        return rtgeomdl.generate_uniform_knots(deg, n_pts).tolist()
    periodic = rtgeomdl.generate_periodic_knots(deg, n_pts)
    return normalize(periodic)


def normalize(knot_vector: Sequence[float]) -> list[float]:
    kv = np.ascontiguousarray(knot_vector, dtype=np.float64)
    if kv.ndim != 1 or kv.size == 0:
        raise ValueError("knot_vector must be a non-empty 1D sequence")
    if not np.all(np.isfinite(kv)):
        raise ValueError("knot_vector must contain only finite values")
    if kv.size > 1 and np.any(np.diff(kv) < 0.0):
        raise ValueError("knot_vector must be non-decreasing")
    first = float(kv[0])
    last = float(kv[-1])
    span = last - first
    if span <= 0.0:
        raise ValueError("knot_vector span must be positive")
    out = ((kv - first) / span).tolist()
    out[0] = 0.0
    out[-1] = 1.0
    return out


def check(
    degree: int,
    knot_vector: Sequence[float],
    num_ctrlpts: int,
) -> bool:
    if isinstance(degree, bool) or isinstance(num_ctrlpts, bool):
        return False
    try:
        deg = int(degree)
        n_pts = int(num_ctrlpts)
    except (TypeError, ValueError):
        return False
    if deg < 1 or deg >= n_pts:
        return False
    try:
        kv = [float(k) for k in knot_vector]
    except (TypeError, ValueError):
        return False
    if len(kv) != n_pts + deg + 1:
        return False
    if not all(math.isfinite(k) for k in kv):
        return False
    if kv[deg] >= kv[n_pts]:
        return False
    run_len = 1
    for idx in range(1, len(kv)):
        if kv[idx] < kv[idx - 1]:
            return False
        if kv[idx] == kv[idx - 1]:
            run_len += 1
            if run_len > deg + 1:
                return False
        else:
            run_len = 1
    return True


__all__ = ["check", "generate", "normalize"]
