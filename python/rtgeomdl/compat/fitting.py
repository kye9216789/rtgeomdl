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


def _surface_points_to_grid(
    points: Sequence[Sequence[float]],
    size_u: int,
    size_v: int,
) -> np.ndarray:
    su = int(size_u)
    sv = int(size_v)
    if su <= 0 or sv <= 0:
        raise ValueError("size_u and size_v must be strictly positive")
    pts = _points_to_array(points)
    if pts.shape[0] != su * sv:
        raise ValueError("points length must equal size_u * size_v")
    return np.ascontiguousarray(pts.reshape(su, sv, pts.shape[1]), dtype=np.float64)


def compute_params_curve(
    points: Sequence[Sequence[float]],
    centripetal: bool = False,
) -> list[float]:
    pts = _points_to_array(points)
    method = "centripetal" if centripetal else "chord"
    return rtgeomdl.parameterize_points(pts, method=method).tolist()


def compute_params_surface(
    points: Sequence[Sequence[float]],
    size_u: int,
    size_v: int,
    centripetal: bool = False,
) -> tuple[list[float], list[float]]:
    grid = _surface_points_to_grid(points, size_u, size_v)
    method = "centripetal" if centripetal else "chord"
    uk, vl = rtgeomdl.parameterize_grid(grid, method=method)
    return (uk.tolist(), vl.tolist())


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


def interpolate_surface(
    points: Sequence[Sequence[float]],
    size_u: int,
    size_v: int,
    degree_u: int,
    degree_v: int,
    centripetal: bool = False,
) -> BSpline.Surface:
    grid = _surface_points_to_grid(points, size_u, size_v)
    method = "centripetal" if centripetal else "chord"
    srf = rtgeomdl.interpolate_surface(grid, int(degree_u), int(degree_v), method=method)
    return BSpline.Surface.from_rtgeomdl(srf)


def approximate_surface(
    points: Sequence[Sequence[float]],
    size_u: int,
    size_v: int,
    degree_u: int,
    degree_v: int,
    ctrlpts_size_u: int | None = None,
    ctrlpts_size_v: int | None = None,
    centripetal: bool = False,
) -> BSpline.Surface:
    grid = _surface_points_to_grid(points, size_u, size_v)
    su = int(size_u)
    sv = int(size_v)
    du = int(degree_u)
    dv = int(degree_v)
    num_u = min(su, max(du + 1, su - 1)) if ctrlpts_size_u is None else int(ctrlpts_size_u)
    num_v = min(sv, max(dv + 1, sv - 1)) if ctrlpts_size_v is None else int(ctrlpts_size_v)
    method = "centripetal" if centripetal else "chord"
    res = rtgeomdl.approximate_surface(
        grid,
        du,
        dv,
        num_u,
        num_v,
        method=method,
        pin_endpoints=True,
    )
    return BSpline.Surface.from_rtgeomdl(res.surface)


__all__ = [
    "approximate_curve",
    "approximate_surface",
    "compute_knot_vector",
    "compute_params_curve",
    "compute_params_surface",
    "interpolate_curve",
    "interpolate_surface",
]
