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
    if kv.size > 1 and np.any(kv[1:] < kv[:-1]):
        raise ValueError("knot_vector must be non-decreasing")
    first = float(kv[0])
    last = float(kv[-1])
    if not (first < last):
        raise ValueError("knot_vector span must be positive")
    span = last - first
    out_arr: np.ndarray | None = None
    if math.isfinite(span) and span > 0.0:
        with np.errstate(over="ignore"):
            diffs = kv - first
        if np.all(np.isfinite(diffs)):
            out_arr = diffs / span
    if out_arr is None:
        half_first = 0.5 * first
        half_last = 0.5 * last
        half_span = half_last - half_first
        if not math.isfinite(half_span) or half_span <= 0.0:
            raise ValueError("knot_vector span must be positive")
        out_arr = (0.5 * kv - half_first) / half_span
    out_arr[kv == first] = 0.0
    out_arr[kv == last] = 1.0
    return out_arr.tolist()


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
