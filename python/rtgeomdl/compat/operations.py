from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar
import numpy as np
import rtgeomdl
from rtgeomdl.compat import BSpline

CurveT = TypeVar("CurveT", bound=BSpline.Curve)


def _apply_curve(obj: CurveT, core: rtgeomdl.NurbsCurve, inplace: bool) -> CurveT:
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


def insert_knot(
    obj: CurveT,
    param: float | Sequence[float],
    num: int | Sequence[int] = 1,
    inplace: bool = False,
) -> CurveT:
    crv = obj.to_rtgeomdl()
    for u, count in _normalize_param_num(param, num):
        crv = crv.insert_knot(u, count)
    return _apply_curve(obj, crv, inplace)


def remove_knot(
    obj: CurveT,
    param: float | Sequence[float],
    num: int | Sequence[int] = 1,
    tol: float = 1e-12,
    inplace: bool = False,
) -> CurveT:
    crv = obj.to_rtgeomdl()
    tolerance = float(tol)
    for u, count in _normalize_param_num(param, num):
        crv, _ = crv.remove_knot(u, count, tolerance)
    return _apply_curve(obj, crv, inplace)


def split_curve(obj: CurveT, param: float) -> list[CurveT]:
    left, right = obj.to_rtgeomdl().split(float(param))
    return [
        _apply_curve(obj, left.reparameterize_linear(0.0, 1.0), False),
        _apply_curve(obj, right.reparameterize_linear(0.0, 1.0), False),
    ]


def decompose_curve(obj: CurveT) -> list[CurveT]:
    segments = obj.to_rtgeomdl().decompose_bezier()
    return [_apply_curve(obj, seg.reparameterize_linear(0.0, 1.0), False) for seg in segments]


def elevate_degree(
    obj: CurveT,
    t: int = 1,
    inplace: bool = False,
) -> CurveT:
    times = int(t)
    if times < 0:
        raise ValueError("degree elevation count must be >= 0")
    crv = obj.to_rtgeomdl().elevate_degree(times)
    return _apply_curve(obj, crv, inplace)


def reduce_degree(
    obj: CurveT,
    tol: float = 1e-9,
    inplace: bool = False,
) -> CurveT:
    crv, _ = obj.to_rtgeomdl().degree_reduce(float(tol))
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


def translate(
    obj: CurveT,
    vec: Sequence[float],
    inplace: bool = False,
) -> CurveT:
    crv = obj.to_rtgeomdl()
    shift = np.ascontiguousarray(vec, dtype=np.float64)
    if shift.ndim != 1:
        raise ValueError("vec must be a 1D sequence")
    eye = np.ascontiguousarray(np.eye(crv.dim, dtype=np.float64), dtype=np.float64)
    translated = crv.transform_affine(eye, shift)
    return _apply_curve(obj, translated, inplace)


__all__ = [
    "decompose_curve",
    "elevate_degree",
    "insert_knot",
    "length_curve",
    "normal",
    "reduce_degree",
    "remove_knot",
    "split_curve",
    "tangent",
    "translate",
]
