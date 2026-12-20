"""Sparse CSR basis matrix builders and bidirectional SciPy spline converters.

All sparse matrix builders return ``scipy.sparse.csr_matrix`` by default, or raw
zero-dependency ``(data, indices, indptr, shape)`` NumPy tuples when
``as_csr_tuple=True``. Bidirectional converters interoperate with
``scipy.interpolate.BSpline`` and ``scipy.interpolate.NdBSpline`` for
non-rational splines.
"""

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
    """Assemble the sparse CSR basis (or derivative) matrix for a curve.

    Evaluates either the polynomial B-spline basis :math:`N_{i,p}^{(k)}(u)` or,
    when ``rational=True``, the exact rational NURBS basis :math:`R_i^{(k)}(u)`
    so that ``B @ curve.ctrlpts == curve.eval_ders_batch(params, order)[:, order, :]``.

    Parameters
    ----------
    curve : NurbsCurve
        Source curve providing degree, knot vector, and optional weights.
    params : array_like of float, shape (M,)
        Parameter values within ``curve.domain``.
    order : int, default=0
        Derivative order :math:`k \\ge 0`.
    rational : bool, default=False
        If ``True`` and ``curve.is_rational``, assemble exact rational basis
        functions :math:`R_i^{(k)}(u)` instead of B-spline basis functions.
    as_csr_tuple : bool, default=False
        If ``True``, return ``(data, indices, indptr, shape)`` NumPy arrays
        without importing ``scipy``.

    Returns
    -------
    scipy.sparse.csr_matrix or tuple
        Sparse matrix of shape ``(M, curve.num_ctrlpts)`` (or raw CSR tuple).

    Raises
    ------
    DomainError
        If any entry of ``params`` lies outside ``curve.domain``.
    ImportError
        If ``as_csr_tuple=False`` and ``scipy`` is not installed.
    """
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
    """Assemble separable U and V sparse CSR B-spline basis matrices for a surface.

    Parameters
    ----------
    surface : NurbsSurface
        Source tensor-product surface.
    us : array_like of float, shape (Mu,)
        U-direction parameter values within ``surface.domain_u``.
    vs : array_like of float, shape (Mv,)
        V-direction parameter values within ``surface.domain_v``.
    deriv_u : int, default=0
        Derivative order along U.
    deriv_v : int, default=0
        Derivative order along V.
    as_csr_tuple : bool, default=False
        If ``True``, return raw CSR tuples instead of ``scipy.sparse.csr_matrix``.

    Returns
    -------
    tuple[Any, Any]
        Pair ``(Bu, Bv)`` with shapes ``(Mu, num_ctrlpts_u)`` and
        ``(Mv, num_ctrlpts_v)``.

    Raises
    ------
    DomainError
        If any parameter lies outside ``surface.domain_u`` or ``surface.domain_v``.
    ImportError
        If ``as_csr_tuple=False`` and ``scipy`` is not installed.
    """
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
    """Assemble the combined scattered-point CSR basis matrix for a surface.

    Each row ``m`` evaluates the tensor-product basis (or exact rational surface
    partial derivative basis when ``rational=True``) at ``(us[m], vs[m])`` over
    the flattened row-major control net of length ``num_ctrlpts_u * num_ctrlpts_v``.

    Parameters
    ----------
    surface : NurbsSurface
        Source tensor-product surface.
    us : array_like of float, shape (M,)
        U-direction coordinates of scattered evaluation points.
    vs : array_like of float, shape (M,)
        V-direction coordinates of scattered evaluation points (same length as ``us``).
    deriv_u : int, default=0
        Derivative order along U.
    deriv_v : int, default=0
        Derivative order along V.
    rational : bool, default=False
        If ``True`` and ``surface.is_rational``, compute exact rational basis
        partial derivatives.
    as_csr_tuple : bool, default=False
        If ``True``, return ``(data, indices, indptr, shape)`` NumPy arrays.

    Returns
    -------
    scipy.sparse.csr_matrix or tuple
        Sparse matrix of shape ``(M, num_ctrlpts_u * num_ctrlpts_v)``.

    Raises
    ------
    NurbsError
        If ``len(us) != len(vs)`` or parameters are out of domain.
    ImportError
        If ``as_csr_tuple=False`` and ``scipy`` is not installed.
    """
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
    """Assemble a sparse CSR B-spline basis matrix directly from a knot vector.

    Parameters
    ----------
    knots : array_like of float, shape (n_ctrl + degree + 1,)
        Non-decreasing knot vector.
    degree : int
        Polynomial degree :math:`p \\ge 1`.
    params : array_like of float, shape (M,)
        Parameter values within ``[knots[degree], knots[n_ctrl]]``.
    order : int, default=0
        Derivative order :math:`k \\ge 0`.
    as_csr_tuple : bool, default=False
        If ``True``, return ``(data, indices, indptr, shape)`` NumPy arrays.

    Returns
    -------
    scipy.sparse.csr_matrix or tuple
        Sparse matrix of shape ``(M, len(knots) - degree - 1)``.

    Raises
    ------
    NurbsError
        If the knot vector, degree, or parameters are invalid.
    ImportError
        If ``as_csr_tuple=False`` and ``scipy`` is not installed.
    """
    kv = np.ascontiguousarray(knots, dtype=np.float64)
    u = np.ascontiguousarray(params, dtype=np.float64)
    return _wrap_csr(_core_basis_matrix_csr(kv, degree, u, order), as_csr_tuple)


def from_scipy_bspline(bspline: Any) -> NurbsCurve:
    """Convert a ``scipy.interpolate.BSpline`` into a non-rational ``NurbsCurve``.

    Parameters
    ----------
    bspline : scipy.interpolate.BSpline
        1D scalar (``c.ndim == 1``) or vector-valued (``c.ndim == 2``) SciPy
        B-spline instance.

    Returns
    -------
    NurbsCurve
        Non-rational ``NurbsCurve`` with ``dim == 1`` for 1D coefficients or
        ``dim == c.shape[1]`` for 2D coefficients.

    Raises
    ------
    ValueError
        If ``bspline.c`` has dimensionality other than 1 or 2.
    NurbsError
        If the knot vector or degree violates ``NurbsCurve`` invariants.
    """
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
    """Convert a non-rational ``NurbsCurve`` into a ``scipy.interpolate.BSpline``.

    Parameters
    ----------
    curve : NurbsCurve
        Non-rational curve to convert.
    extrapolate : bool, default=False
        Forwarded to ``scipy.interpolate.BSpline(..., extrapolate=extrapolate)``.

    Returns
    -------
    scipy.interpolate.BSpline
        Equivalent SciPy B-spline (1D coefficients when ``curve.dim == 1``).

    Raises
    ------
    UnsupportedRationalError
        If ``curve.is_rational`` is ``True``.
    ImportError
        If ``scipy`` is not installed.
    """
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
    """Convert a 2D ``scipy.interpolate.NdBSpline`` into a non-rational ``NurbsSurface``.

    Parameters
    ----------
    ndbspline : scipy.interpolate.NdBSpline
        Tensor-product 2-parameter SciPy ``NdBSpline`` with scalar (2D) or
        vector-valued (3D) coefficient grid.

    Returns
    -------
    NurbsSurface
        Non-rational ``NurbsSurface`` with control net shape ``(nu, nv, dim)``.

    Raises
    ------
    ValueError
        If ``ndbspline`` is not 2-parameter or ``ndbspline.c.ndim`` is not 2 or 3.
    NurbsError
        If the knot vectors or degrees violate ``NurbsSurface`` invariants.
    """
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
    """Convert a non-rational ``NurbsSurface`` into a ``scipy.interpolate.NdBSpline``.

    Parameters
    ----------
    surface : NurbsSurface
        Non-rational tensor-product surface to convert.
    extrapolate : bool, default=False
        Forwarded to ``scipy.interpolate.NdBSpline(..., extrapolate=extrapolate)``.

    Returns
    -------
    scipy.interpolate.NdBSpline
        Equivalent 2-parameter SciPy ``NdBSpline``.

    Raises
    ------
    UnsupportedRationalError
        If ``surface.is_rational`` is ``True``.
    ImportError
        If ``scipy`` is not installed.
    """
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
