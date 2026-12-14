from __future__ import annotations

from collections.abc import Sequence
import numpy as np
import rtgeomdl


def _knots_to_array(knot_vector: Sequence[float]) -> np.ndarray:
    kv = np.ascontiguousarray(knot_vector, dtype=np.float64)
    if kv.ndim != 1:
        raise ValueError("knot_vector must be a 1D sequence")
    return kv


def _ctrlpts_to_array(ctrlpts: Sequence[Sequence[float]]) -> np.ndarray:
    pts = np.ascontiguousarray(ctrlpts, dtype=np.float64)
    if pts.ndim != 2:
        raise ValueError("ctrlpts must be a 2D sequence of coordinates")
    return pts


def find_span_binsearch(
    degree: int,
    knot_vector: Sequence[float],
    num_ctrlpts: int,
    knot: float,
) -> int:
    n_pts = int(num_ctrlpts)
    if n_pts < 1:
        raise ValueError("num_ctrlpts must be >= 1")
    kv = _knots_to_array(knot_vector)
    return int(rtgeomdl.find_span(n_pts - 1, int(degree), float(knot), kv))


def basis_function(
    degree: int,
    knot_vector: Sequence[float],
    span: int,
    knot: float,
) -> list[float]:
    kv = _knots_to_array(knot_vector)
    return rtgeomdl.basis_funs(int(span), float(knot), int(degree), kv).tolist()


def basis_function_ders(
    degree: int,
    knot_vector: Sequence[float],
    span: int,
    knot: float,
    order: int,
) -> list[list[float]]:
    kv = _knots_to_array(knot_vector)
    return rtgeomdl.ders_basis_funs(
        int(span),
        float(knot),
        int(degree),
        int(order),
        kv,
    ).tolist()


def basis_function_one(
    degree: int,
    knot_vector: Sequence[float],
    span: int,
    knot: float,
) -> float:
    kv = _knots_to_array(knot_vector)
    return float(rtgeomdl.one_basis_fun(int(degree), kv, int(span), float(knot)))


def basis_function_ders_one(
    degree: int,
    knot_vector: Sequence[float],
    span: int,
    knot: float,
    order: int,
) -> list[float]:
    kv = _knots_to_array(knot_vector)
    return rtgeomdl.ders_one_basis_fun(
        int(degree),
        kv,
        int(span),
        float(knot),
        int(order),
    ).tolist()


def knot_insertion(
    degree: int,
    knot_vector: Sequence[float],
    ctrlpts: Sequence[Sequence[float]],
    u: float,
    num: int = 1,
) -> list[list[float]]:
    pts = _ctrlpts_to_array(ctrlpts)
    kv = _knots_to_array(knot_vector)
    crv = rtgeomdl.NurbsCurve(int(degree), pts, kv)
    return crv.insert_knot(float(u), int(num)).ctrlpts.tolist()


def knot_refinement(
    degree: int,
    knot_vector: Sequence[float],
    ctrlpts: Sequence[Sequence[float]],
    density: int = 1,
) -> tuple[list[list[float]], list[float]]:
    dens = int(density)
    if dens < 0:
        raise ValueError("density must be >= 0")
    deg = int(degree)
    pts = _ctrlpts_to_array(ctrlpts)
    kv = _knots_to_array(knot_vector)
    crv = rtgeomdl.NurbsCurve(deg, pts, kv)
    if dens == 0:
        return (crv.ctrlpts.tolist(), crv.knots.tolist())
    domain_knots = kv[deg : len(pts) + 1]
    unique: list[float] = [float(domain_knots[0])]
    for val in domain_knots[1:]:
        fval = float(val)
        if fval > unique[-1]:
            unique.append(fval)
    subdivs = 1 << dens
    new_knots: list[float] = []
    for a, b in zip(unique[:-1], unique[1:]):
        span_len = b - a
        for k in range(1, subdivs):
            new_knots.append(a + span_len * (k / subdivs))
    refined = crv.refine_knots(np.ascontiguousarray(new_knots, dtype=np.float64))
    return (refined.ctrlpts.tolist(), refined.knots.tolist())


__all__ = [
    "basis_function",
    "basis_function_ders",
    "basis_function_ders_one",
    "basis_function_one",
    "find_span_binsearch",
    "knot_insertion",
    "knot_refinement",
]
