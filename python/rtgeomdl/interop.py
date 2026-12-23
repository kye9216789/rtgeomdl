from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from rtgeomdl._core import (
    NurbsCurve,
    NurbsSurface,
    UnsupportedRationalError,
    basis_matrix_csr as _core_basis_matrix_csr,
    hodograph_matrix_csr as _core_hodograph_matrix_csr,
)


def _is_real_numpy_dtype(dt: Any) -> bool:
    if dt.kind in ("f", "i", "u"):
        return True
    name = getattr(dt, "name", "")
    return (
        dt.kind == "V"
        and getattr(dt, "fields", None) is None
        and getattr(dt, "subdtype", None) is None
        and isinstance(name, str)
        and (name.startswith("bfloat") or name.startswith("float8"))
    )


def _coerce_real_scalar(elem: Any, name: str) -> float:
    if isinstance(elem, (bool, np.bool_)):
        raise TypeError(f"expected real numeric elements for `{name}`, got bool")
    if isinstance(elem, (int, float)):
        return float(elem)
    if isinstance(elem, (list, tuple)):
        raise ValueError(f"expected 1D `{name}`, got nested sequence")
    if isinstance(elem, np.ndarray):
        if elem.ndim >= 1:
            raise ValueError(f"expected 1D `{name}`, got nested array of shape {elem.shape}")
        raise TypeError(f"expected real numeric elements for `{name}`, got ndarray")
    if isinstance(elem, (str, bytes, bytearray, memoryview, complex)):
        raise TypeError(f"expected real numeric elements for `{name}`, got {type(elem).__name__}")
    ndim = getattr(elem, "ndim", None)
    if ndim is not None and int(ndim) != 0:
        raise ValueError(f"expected 1D `{name}`, got nested element with ndim={ndim}")
    dt = getattr(elem, "dtype", None)
    if dt is not None:
        if hasattr(dt, "kind"):
            if not _is_real_numpy_dtype(dt):
                raise TypeError(f"expected real numeric dtype for `{name}`, got {dt}")
        elif hasattr(dt, "is_complex") or hasattr(dt, "is_floating_point"):
            if getattr(dt, "is_complex", False) or str(dt) == "torch.bool":
                raise TypeError(f"expected real numeric dtype for `{name}`, got {dt}")
        else:
            raise TypeError(f"expected real numeric dtype for `{name}`, got {dt}")
    if hasattr(elem, "__float__"):
        val = elem.__float__()
        if not isinstance(val, float):
            raise TypeError(f"expected real numeric elements for `{name}`")
        return val
    if hasattr(elem, "__index__"):
        idx = elem.__index__()
        if isinstance(idx, bool):
            raise TypeError(f"expected real numeric elements for `{name}`, got bool")
        return float(idx)
    raise TypeError(f"expected real numeric elements for `{name}`, got {type(elem).__name__}")


def _as_real_f64_1d(values: npt.ArrayLike, name: str) -> npt.NDArray[np.float64]:
    if isinstance(values, np.ndarray):
        if not _is_real_numpy_dtype(values.dtype):
            raise TypeError(f"expected real numeric dtype for `{name}`, got {values.dtype}")
        if values.ndim != 1:
            raise ValueError(f"expected 1D `{name}`, got shape {values.shape}")
        return np.ascontiguousarray(values, dtype=np.float64)
    if isinstance(values, (str, bytes, bytearray, memoryview, dict, set, frozenset)) or hasattr(
        values, "keys"
    ):
        raise TypeError(f"expected 1D numeric sequence or array for `{name}`")
    if hasattr(values, "dtype") and hasattr(values, "ndim"):
        dt = getattr(values, "dtype")
        if hasattr(dt, "kind"):
            if not _is_real_numpy_dtype(dt):
                raise TypeError(f"expected real numeric dtype for `{name}`, got {dt}")
        elif hasattr(dt, "is_complex") or hasattr(dt, "is_floating_point"):
            if getattr(dt, "is_complex", False) or str(dt) == "torch.bool":
                raise TypeError(f"expected real numeric dtype for `{name}`, got {dt}")
        else:
            raise TypeError(f"expected real numeric dtype for `{name}`, got {dt}")
        ndim = int(getattr(values, "ndim"))
        if ndim != 1:
            raise ValueError(f"expected 1D `{name}`, got ndim={ndim}")
        return np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    try:
        reported_len = len(values)
        it = iter(values)
    except TypeError as exc:
        raise TypeError(f"expected 1D numeric sequence or array for `{name}`") from exc
    items = [_coerce_real_scalar(x, name) for x in it]
    if len(items) != reported_len:
        raise ValueError(
            f"{name} sequence length mismatch: __len__() reported {reported_len}, iterated {len(items)}"
        )
    return np.ascontiguousarray(np.array(items, dtype=np.float64))


def _require_nonneg_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"expected integer for `{name}`, got {type(value).__name__}")
    iv = int(value)
    if iv < 0:
        raise ValueError(f"`{name}` must be non-negative, got {iv}")
    return iv


def _csr_to_dense(
    data: npt.NDArray[np.float64],
    indices: npt.NDArray[np.int64],
    indptr: npt.NDArray[np.int64],
    shape: tuple[int, int],
) -> npt.NDArray[np.float64]:
    nrows, ncols = shape
    out = np.zeros((nrows, ncols), dtype=np.float64)
    if data.size > 0:
        counts = np.diff(indptr)
        rows = np.repeat(np.arange(nrows, dtype=np.int64), counts)
        out[rows, indices] = data
    return out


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


def hodograph_matrix(
    knots: npt.ArrayLike,
    degree: int,
    order: int = 1,
    *,
    sparse: bool = False,
    as_csr_tuple: bool = False,
) -> Any:
    """Map B-spline controls to derivative controls of the requested order.

    For a real one-dimensional array-like knot vector and N = len(knots) -
    degree - 1, the matrix has shape (N - order, N). Orders from zero
    (identity) through degree are supported. For rational curves apply the
    matrix to homogeneous controls and use the quotient rule for derivatives
    in Euclidean coordinates.

    The default is a dense float64 array. Set sparse=True for a SciPy CSR
    matrix or as_csr_tuple=True for (data, indices, indptr, shape) without
    SciPy. Requesting both formats raises ValueError.
    """
    if sparse and as_csr_tuple:
        raise ValueError("cannot pass both sparse=True and as_csr_tuple=True")
    kv = _as_real_f64_1d(knots, "knots")
    deg = _require_nonneg_int(degree, "degree")
    ord_i = _require_nonneg_int(order, "order")
    csr = _core_hodograph_matrix_csr(kv, deg, ord_i)
    if as_csr_tuple:
        return csr
    if sparse:
        return _wrap_csr(csr, False)
    return _csr_to_dense(*csr)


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
