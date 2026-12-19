from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from rtgeomdl._core import (
    NurbsCurve,
    NurbsSurface,
    UnsupportedRationalError,
    basis_matrix_csr as _core_basis_matrix_csr,
)


def _wrap_csr(
    csr_tuple: tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.int64],
        npt.NDArray[np.int64],
        tuple[int, int],
    ],
    as_csr_tuple: bool,
) -> Any:
    if as_csr_tuple:
        return csr_tuple
    try:
        from scipy.sparse import csr_matrix
    except ImportError as exc:
        raise ImportError(
            "scipy is required to return a scipy.sparse.csr_matrix; "
            "install scipy or pass as_csr_tuple=True"
        ) from exc
    data, indices, indptr, shape = csr_tuple
    return csr_matrix((data, indices, indptr), shape=shape, copy=False)


def basis_matrix(
    curve: NurbsCurve,
    params: npt.ArrayLike,
    *,
    order: int = 0,
    rational: bool = False,
    as_csr_tuple: bool = False,
) -> Any:
    u = np.ascontiguousarray(params, dtype=np.float64)
    return _wrap_csr(curve.basis_matrix_csr(u, order, rational), as_csr_tuple)


def surface_basis_matrices(
    surface: NurbsSurface,
    us: npt.ArrayLike,
    vs: npt.ArrayLike,
    *,
    deriv_u: int = 0,
    deriv_v: int = 0,
    as_csr_tuple: bool = False,
) -> tuple[Any, Any]:
    u = np.ascontiguousarray(us, dtype=np.float64)
    v = np.ascontiguousarray(vs, dtype=np.float64)
    bu, bv = surface.basis_matrices_csr(u, v, deriv_u, deriv_v)
    return (_wrap_csr(bu, as_csr_tuple), _wrap_csr(bv, as_csr_tuple))


def surface_basis_matrix(
    surface: NurbsSurface,
    us: npt.ArrayLike,
    vs: npt.ArrayLike,
    *,
    deriv_u: int = 0,
    deriv_v: int = 0,
    rational: bool = False,
    as_csr_tuple: bool = False,
) -> Any:
    u = np.ascontiguousarray(us, dtype=np.float64)
    v = np.ascontiguousarray(vs, dtype=np.float64)
    return _wrap_csr(
        surface.basis_matrix_csr(u, v, deriv_u, deriv_v, rational),
        as_csr_tuple,
    )


def knot_basis_matrix(
    knots: npt.ArrayLike,
    degree: int,
    params: npt.ArrayLike,
    *,
    order: int = 0,
    as_csr_tuple: bool = False,
) -> Any:
    kv = np.ascontiguousarray(knots, dtype=np.float64)
    u = np.ascontiguousarray(params, dtype=np.float64)
    return _wrap_csr(_core_basis_matrix_csr(kv, degree, u, order), as_csr_tuple)


def from_scipy_bspline(bspline: Any) -> NurbsCurve:
    degree = int(bspline.k)
    knots = np.ascontiguousarray(bspline.t, dtype=np.float64)
    coeffs = np.asarray(bspline.c, dtype=np.float64)
    n_ctrl = knots.shape[0] - degree - 1
    if coeffs.ndim == 1:
        ctrlpts = np.ascontiguousarray(coeffs[:n_ctrl, None], dtype=np.float64)
    elif coeffs.ndim == 2:
        ctrlpts = np.ascontiguousarray(coeffs[:n_ctrl], dtype=np.float64)
    else:
        raise ValueError(
            f"expected 1D or 2D BSpline coefficients, got ndim={coeffs.ndim}"
        )
    return NurbsCurve(degree, ctrlpts, knots)


def to_scipy_bspline(curve: NurbsCurve, *, extrapolate: bool = False) -> Any:
    if curve.is_rational:
        raise UnsupportedRationalError(
            "scipy.interpolate.BSpline does not support rational NURBS curves"
        )
    try:
        from scipy.interpolate import BSpline
    except ImportError as exc:
        raise ImportError(
            "scipy is required for to_scipy_bspline"
        ) from exc
    knots = np.asarray(curve.knots, dtype=np.float64)
    ctrlpts = np.asarray(curve.ctrlpts, dtype=np.float64)
    coeffs = ctrlpts[:, 0] if curve.dim == 1 else ctrlpts
    return BSpline(knots, coeffs, curve.degree, extrapolate=extrapolate)


def from_scipy_ndbspline(ndbspline: Any) -> NurbsSurface:
    t_tuple = ndbspline.t
    k_tuple = ndbspline.k
    if len(t_tuple) != 2 or len(k_tuple) != 2:
        raise ValueError(
            f"expected 2D NdBSpline for NurbsSurface, got ndim={len(t_tuple)}"
        )
    degree_u = int(k_tuple[0])
    degree_v = int(k_tuple[1])
    knots_u = np.ascontiguousarray(t_tuple[0], dtype=np.float64)
    knots_v = np.ascontiguousarray(t_tuple[1], dtype=np.float64)
    nu = knots_u.shape[0] - degree_u - 1
    nv = knots_v.shape[0] - degree_v - 1
    coeffs = np.asarray(ndbspline.c, dtype=np.float64)
    if coeffs.ndim == 2:
        ctrlpts = np.ascontiguousarray(coeffs[:nu, :nv, None], dtype=np.float64)
    elif coeffs.ndim == 3:
        ctrlpts = np.ascontiguousarray(coeffs[:nu, :nv, :], dtype=np.float64)
    else:
        raise ValueError(
            f"expected 2D or 3D NdBSpline coefficient array, got ndim={coeffs.ndim}"
        )
    return NurbsSurface(degree_u, degree_v, ctrlpts, knots_u, knots_v)


def to_scipy_ndbspline(surface: NurbsSurface, *, extrapolate: bool = False) -> Any:
    if surface.is_rational:
        raise UnsupportedRationalError(
            "scipy.interpolate.NdBSpline does not support rational NURBS surfaces"
        )
    try:
        from scipy.interpolate import NdBSpline
    except ImportError as exc:
        raise ImportError(
            "scipy is required for to_scipy_ndbspline"
        ) from exc
    knots_u = np.asarray(surface.knots_u, dtype=np.float64)
    knots_v = np.asarray(surface.knots_v, dtype=np.float64)
    ctrlpts = np.asarray(surface.ctrlpts, dtype=np.float64)
    coeffs = ctrlpts[:, :, 0] if surface.dim == 1 else ctrlpts
    return NdBSpline(
        (knots_u, knots_v),
        coeffs,
        (surface.degree_u, surface.degree_v),
        extrapolate=extrapolate,
    )
