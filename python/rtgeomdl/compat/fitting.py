from __future__ import annotations

from collections.abc import Sequence
import numpy as np
import rtgeomdl
from rtgeomdl.compat import BSpline


def _points_to_array(points: Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.ascontiguousarray(points, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("points must be a 2D sequence of coordinates")
    return arr


def compute_params_curve(
    points: Sequence[Sequence[float]],
    centripetal: bool = False,
) -> list[float]:
    pts = _points_to_array(points)
    method = "centripetal" if centripetal else "chord"
    return rtgeomdl.parameterize_points(pts, method=method).tolist()


def compute_knot_vector(
    degree: int,
    num_points: int,
    params: Sequence[float],
) -> list[float]:
    u = np.ascontiguousarray(params, dtype=np.float64)
    if u.ndim != 1:
        raise ValueError("params must be a 1D sequence")
    if len(u) != int(num_points):
        raise ValueError("params length must match num_points")
    return rtgeomdl.average_knots(int(degree), u).tolist()


def interpolate_curve(
    points: Sequence[Sequence[float]],
    degree: int,
    centripetal: bool = False,
) -> BSpline.Curve:
    pts = _points_to_array(points)
    method = "centripetal" if centripetal else "chord"
    crv = rtgeomdl.interpolate_curve(pts, int(degree), method=method)
    return BSpline.Curve.from_rtgeomdl(crv)


def approximate_curve(
    points: Sequence[Sequence[float]],
    degree: int,
    ctrlpts_size: int | None = None,
    centripetal: bool = False,
) -> BSpline.Curve:
    pts = _points_to_array(points)
    deg = int(degree)
    if ctrlpts_size is None:
        num_ctrlpts = min(len(pts), max(deg + 1, len(pts) - 1))
    else:
        num_ctrlpts = int(ctrlpts_size)
    method = "centripetal" if centripetal else "chord"
    res = rtgeomdl.approximate_curve(
        pts,
        deg,
        num_ctrlpts,
        method=method,
        pin_endpoints=True,
    )
    return BSpline.Curve.from_rtgeomdl(res.curve)


__all__ = [
    "approximate_curve",
    "compute_knot_vector",
    "compute_params_curve",
    "interpolate_curve",
]
