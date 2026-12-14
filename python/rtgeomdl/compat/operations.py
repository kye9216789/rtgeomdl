from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar, overload
import numpy as np
import rtgeomdl
from rtgeomdl.compat import BSpline

CurveT = TypeVar("CurveT", bound=BSpline.Curve)
SurfaceT = TypeVar("SurfaceT", bound=BSpline.Surface)

_SurfaceParamSpec = float | Sequence[float] | None
_SurfaceNumSpec = int | Sequence[int]


def _apply_curve(obj: CurveT, core: rtgeomdl.NurbsCurve, inplace: bool) -> CurveT:
    if inplace:
        obj._sync_from_rtgeomdl(core)
        return obj
    result = type(obj).from_rtgeomdl(core)
    result.delta = obj.delta
    return result


def _apply_surface(obj: SurfaceT, core: rtgeomdl.NurbsSurface, inplace: bool) -> SurfaceT:
    if inplace:
        obj._sync_from_rtgeomdl(core)
        return obj
    result = type(obj).from_rtgeomdl(core)
    result.delta = obj.delta
    return result


def _normalize_param_num(
    param: float | Sequence[float],
    num: int | Sequence[int],
) -> list[tuple[float, int]]:
    if isinstance(param, (list, tuple, np.ndarray)):
        params = [float(p) for p in param]
        if isinstance(num, (list, tuple, np.ndarray)):
            nums = [int(n) for n in num]
            if len(nums) != len(params):
                raise ValueError("param and num sequences must have equal length")
        else:
            nums = [int(num)] * len(params)
        return list(zip(params, nums))
    if isinstance(num, (list, tuple, np.ndarray)):
        if len(num) != 1:
            raise ValueError("num sequence must have length 1 for scalar param")
        count = int(num[0])
    else:
        count = int(num)
    return [(float(param), count)]


def _normalize_surface_param_num(
    param: Sequence[_SurfaceParamSpec],
    num: int | Sequence[_SurfaceNumSpec],
) -> tuple[list[tuple[float, int]], list[tuple[float, int]]]:
    if not isinstance(param, (list, tuple, np.ndarray)) or len(param) != 2:
        raise ValueError("surface param must be a 2-element sequence [u, v]")
    if isinstance(num, (list, tuple, np.ndarray)):
        if len(num) != 2:
            raise ValueError("surface num sequence must have length 2")
        num_u, num_v = num[0], num[1]
    else:
        num_u = num_v = int(num)
    u_ops = [] if param[0] is None else _normalize_param_num(param[0], num_u)
    v_ops = [] if param[1] is None else _normalize_param_num(param[1], num_v)
    return u_ops, v_ops


@overload
def insert_knot(
    obj: CurveT,
    param: float | Sequence[float],
    num: int | Sequence[int] = 1,
    inplace: bool = False,
) -> CurveT: ...


@overload
def insert_knot(
    obj: SurfaceT,
    param: Sequence[_SurfaceParamSpec],
    num: int | Sequence[_SurfaceNumSpec] = 1,
    inplace: bool = False,
) -> SurfaceT: ...


def insert_knot(
    obj: BSpline.Curve | BSpline.Surface,
    param: float | Sequence[float] | Sequence[_SurfaceParamSpec],
    num: int | Sequence[int] | Sequence[_SurfaceNumSpec] = 1,
    inplace: bool = False,
) -> BSpline.Curve | BSpline.Surface:
    if isinstance(obj, BSpline.Surface):
        u_ops, v_ops = _normalize_surface_param_num(param, num)
        srf = obj.to_rtgeomdl()
        for u, count in u_ops:
            srf = srf.insert_knot_u(u, count)
        for v, count in v_ops:
            srf = srf.insert_knot_v(v, count)
        return _apply_surface(obj, srf, inplace)
    crv = obj.to_rtgeomdl()
    for u, count in _normalize_param_num(param, num):
        crv = crv.insert_knot(u, count)
    return _apply_curve(obj, crv, inplace)


@overload
def remove_knot(
    obj: CurveT,
    param: float | Sequence[float],
    num: int | Sequence[int] = 1,
    tol: float = 1e-12,
    inplace: bool = False,
) -> CurveT: ...


@overload
def remove_knot(
    obj: SurfaceT,
    param: Sequence[_SurfaceParamSpec],
    num: int | Sequence[_SurfaceNumSpec] = 1,
    tol: float = 1e-12,
    inplace: bool = False,
) -> SurfaceT: ...


def remove_knot(
    obj: BSpline.Curve | BSpline.Surface,
    param: float | Sequence[float] | Sequence[_SurfaceParamSpec],
    num: int | Sequence[int] | Sequence[_SurfaceNumSpec] = 1,
    tol: float = 1e-12,
    inplace: bool = False,
) -> BSpline.Curve | BSpline.Surface:
    tolerance = float(tol)
    if isinstance(obj, BSpline.Surface):
        u_ops, v_ops = _normalize_surface_param_num(param, num)
        srf = obj.to_rtgeomdl()
        for u, count in u_ops:
            srf, _ = srf.remove_knot_u(u, count, tolerance)
        for v, count in v_ops:
            srf, _ = srf.remove_knot_v(v, count, tolerance)
        return _apply_surface(obj, srf, inplace)
    crv = obj.to_rtgeomdl()
    for u, count in _normalize_param_num(param, num):
        crv, _ = crv.remove_knot(u, count, tolerance)
    return _apply_curve(obj, crv, inplace)


def split_curve(obj: CurveT, param: float) -> list[CurveT]:
    left, right = obj.to_rtgeomdl().split(float(param))
    return [
        _apply_curve(obj, left.reparameterize_linear(0.0, 1.0), False),
        _apply_curve(obj, right.reparameterize_linear(0.0, 1.0), False),
    ]


def split_surface_u(obj: SurfaceT, param: float) -> list[SurfaceT]:
    left, right = obj.to_rtgeomdl().split_u(float(param))
    return [
        _apply_surface(obj, left.reparameterize_linear_u(0.0, 1.0), False),
        _apply_surface(obj, right.reparameterize_linear_u(0.0, 1.0), False),
    ]


def split_surface_v(obj: SurfaceT, param: float) -> list[SurfaceT]:
    left, right = obj.to_rtgeomdl().split_v(float(param))
    return [
        _apply_surface(obj, left.reparameterize_linear_v(0.0, 1.0), False),
        _apply_surface(obj, right.reparameterize_linear_v(0.0, 1.0), False),
    ]


def decompose_curve(obj: CurveT) -> list[CurveT]:
    segments = obj.to_rtgeomdl().decompose_bezier()
    return [_apply_curve(obj, seg.reparameterize_linear(0.0, 1.0), False) for seg in segments]


def decompose_surface(obj: SurfaceT) -> list[SurfaceT]:
    grid = obj.to_rtgeomdl().decompose_bezier()
    return [
        _apply_surface(
            obj,
            patch.reparameterize_linear_u(0.0, 1.0).reparameterize_linear_v(0.0, 1.0),
            False,
        )
        for row in grid
        for patch in row
    ]


def transpose(obj: SurfaceT, inplace: bool = False) -> SurfaceT:
    srf = obj.to_rtgeomdl().swap_uv()
    return _apply_surface(obj, srf, inplace)


@overload
def elevate_degree(
    obj: CurveT,
    t: int = 1,
    inplace: bool = False,
) -> CurveT: ...


@overload
def elevate_degree(
    obj: SurfaceT,
    t: int | Sequence[int] = 1,
    inplace: bool = False,
) -> SurfaceT: ...


def elevate_degree(
    obj: BSpline.Curve | BSpline.Surface,
    t: int | Sequence[int] = 1,
    inplace: bool = False,
) -> BSpline.Curve | BSpline.Surface:
    if isinstance(obj, BSpline.Surface):
        if isinstance(t, (list, tuple, np.ndarray)):
            if len(t) != 2:
                raise ValueError("surface degree elevation count must be an int or length-2 sequence")
            tu, tv = int(t[0]), int(t[1])
        else:
            tu = tv = int(t)
        if tu < 0 or tv < 0:
            raise ValueError("degree elevation count must be >= 0")
        srf = obj.to_rtgeomdl()
        if tu > 0:
            srf = srf.elevate_degree_u(tu)
        if tv > 0:
            srf = srf.elevate_degree_v(tv)
        return _apply_surface(obj, srf, inplace)
    times = int(t)
    if times < 0:
        raise ValueError("degree elevation count must be >= 0")
    crv = obj.to_rtgeomdl().elevate_degree(times)
    return _apply_curve(obj, crv, inplace)


@overload
def reduce_degree(
    obj: CurveT,
    tol: float = 1e-9,
    inplace: bool = False,
    direction: str = "uv",
) -> CurveT: ...


@overload
def reduce_degree(
    obj: SurfaceT,
    tol: float = 1e-9,
    inplace: bool = False,
    direction: str = "uv",
) -> SurfaceT: ...


def reduce_degree(
    obj: BSpline.Curve | BSpline.Surface,
    tol: float = 1e-9,
    inplace: bool = False,
    direction: str = "uv",
) -> BSpline.Curve | BSpline.Surface:
    tolerance = float(tol)
    if isinstance(obj, BSpline.Surface):
        dir_norm = direction.lower()
        if dir_norm not in ("u", "v", "uv"):
            raise ValueError("direction must be 'u', 'v', or 'uv'")
        srf = obj.to_rtgeomdl()
        if "u" in dir_norm:
            srf, _ = srf.degree_reduce_u(tolerance)
        if "v" in dir_norm:
            srf, _ = srf.degree_reduce_v(tolerance)
        return _apply_surface(obj, srf, inplace)
    crv, _ = obj.to_rtgeomdl().degree_reduce(tolerance)
    return _apply_curve(obj, crv, inplace)


def tangent(
    obj: BSpline.Curve,
    param: float | Sequence[float],
    normalize: bool = False,
) -> tuple[list[float], list[float]] | list[tuple[list[float], list[float]]]:
    if isinstance(param, (list, tuple, np.ndarray)):
        return [obj.tangent(float(u), normalize=normalize) for u in param]
    return obj.tangent(float(param), normalize=normalize)


def length_curve(obj: BSpline.Curve, tol: float = 1e-10) -> float:
    return float(obj.to_rtgeomdl().arc_length(tol=float(tol)))


def _surface_normal_single(
    srf: rtgeomdl.NurbsSurface,
    uv: Sequence[float],
    normalize: bool,
) -> list[list[float]]:
    if len(uv) != 2:
        raise ValueError("param must be a (u, v) pair")
    u = float(uv[0])
    v = float(uv[1])
    if normalize:
        pt = srf.eval(u, v).tolist()
        n_vec = srf.normal(u, v).tolist()
        return [pt, n_vec]
    ders = srf.eval_ders(u, v, 1)
    pt = ders[0, 0].tolist()
    n_vec = np.cross(ders[1, 0], ders[0, 1]).tolist()
    return [pt, n_vec]


def normal(
    obj: BSpline.Surface,
    param: Sequence[float] | Sequence[Sequence[float]],
    normalize: bool = True,
) -> list[list[float]] | list[list[list[float]]]:
    srf = obj.to_rtgeomdl()
    if len(param) == 0:
        return []
    if isinstance(param[0], (list, tuple, np.ndarray)):
        return [_surface_normal_single(srf, uv, normalize) for uv in param]
    return _surface_normal_single(srf, param, normalize)


@overload
def translate(
    obj: CurveT,
    vec: Sequence[float],
    inplace: bool = False,
) -> CurveT: ...


@overload
def translate(
    obj: SurfaceT,
    vec: Sequence[float],
    inplace: bool = False,
) -> SurfaceT: ...


def translate(
    obj: BSpline.Curve | BSpline.Surface,
    vec: Sequence[float],
    inplace: bool = False,
) -> BSpline.Curve | BSpline.Surface:
    shift = np.ascontiguousarray(vec, dtype=np.float64)
    if shift.ndim != 1:
        raise ValueError("vec must be a 1D sequence")
    if isinstance(obj, BSpline.Surface):
        srf = obj.to_rtgeomdl()
        eye = np.ascontiguousarray(np.eye(srf.dim, dtype=np.float64), dtype=np.float64)
        translated = srf.transform_affine(eye, shift)
        return _apply_surface(obj, translated, inplace)
    crv = obj.to_rtgeomdl()
    eye = np.ascontiguousarray(np.eye(crv.dim, dtype=np.float64), dtype=np.float64)
    translated = crv.transform_affine(eye, shift)
    return _apply_curve(obj, translated, inplace)


__all__ = [
    "decompose_curve",
    "decompose_surface",
    "elevate_degree",
    "insert_knot",
    "length_curve",
    "normal",
    "reduce_degree",
    "remove_knot",
    "split_curve",
    "split_surface_u",
    "split_surface_v",
    "tangent",
    "translate",
    "transpose",
]
