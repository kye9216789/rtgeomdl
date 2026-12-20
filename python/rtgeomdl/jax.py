"""Differentiable NURBS evaluation, projection, and fitting operators for JAX.

Install with ``pip install "rtgeomdl[jax]"`` (requires ``jax >= 0.4.25``).

The bridge is split into two tiers:

- **Tier 1 (pure JAX, zero host callbacks, ``jax.jit`` / ``jax.vmap`` / 2nd-order AD):**
  :func:`make_curve_eval_fn`, :func:`make_surface_eval_fn`, and
  :func:`basis_matrix_jax_bcoo`.
- **Tier 2 (``jax.pure_callback`` + ``jax.custom_vjp``, ``jax.jit`` & ``jax.vmap``
  compatible via CPU host callbacks, 1st-order AD):** :func:`eval_curve`,
  :func:`eval_curve_ders`, :func:`eval_surface`, :func:`eval_surface_grid`,
  :func:`project_curve_distance`, :func:`project_surface_distance`,
  :func:`project_curve`, :func:`project_surface`, :func:`fit_curve_lsq`,
  :func:`fit_curve_lsq_with_plan`, :func:`fit_surface_lsq`, and
  :func:`fit_surface_lsq_with_plan`.

Supports both ``x32`` (default JAX ``float32``) and ``x64``
(``jax.config.update("jax_enable_x64", True)``) modes.
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Callable

import numpy as np
import numpy.typing as npt

try:
    import jax
    import jax.numpy as jnp
    from jax.experimental import sparse as jsparse
except ImportError as exc:
    raise ImportError(
        "JAX is required to use rtgeomdl.jax; install with `pip install rtgeomdl[jax]`"
    ) from exc

from rtgeomdl._core import (
    CurveLsqDiffPlan,
    NurbsCurve,
    NurbsSurface,
    SurfaceLsqDiffPlan,
    basis_matrix_csr,
    curve_eval_ders_vjp,
    curve_eval_vjp,
    project_curve_distance_vjp,
    project_curve_vjp,
    project_surface_distance_vjp,
    project_surface_vjp,
    surface_eval_grid_vjp,
    surface_eval_vjp,
)


_HAS_VMAP_METHOD = "vmap_method" in inspect.signature(jax.pure_callback).parameters


def _pure_callback(callback: Callable[..., Any], result_shape_dtypes: Any, *args: Any) -> Any:
    if _HAS_VMAP_METHOD:
        return jax.pure_callback(callback, result_shape_dtypes, *args, vmap_method="sequential")
    return jax.pure_callback(callback, result_shape_dtypes, *args)


def _as_f64_1d(values: npt.ArrayLike) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(values, dtype=np.float64)).reshape(-1)


def _host_f64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(arr, dtype=np.float64))


def _cast_out(arr: np.ndarray, dtype: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=dtype)


def _pack_f64(arr: np.ndarray) -> np.ndarray:
    arr64 = np.ascontiguousarray(arr, dtype=np.float64)
    return np.ascontiguousarray(arr64.view(np.uint32).reshape(*arr64.shape, 2))


def _unpack_f64(packed: Any) -> np.ndarray:
    u32 = np.ascontiguousarray(np.asarray(packed, dtype=np.uint32))
    return np.ascontiguousarray(u32.view(np.float64).reshape(u32.shape[:-1]))


def _promote_jax_dtype(*arrays: jax.Array | None) -> Any:
    dtypes = []
    for arr in arrays:
        if arr is None:
            continue
        if jnp.issubdtype(arr.dtype, jnp.complexfloating) or arr.dtype == jnp.bool_:
            raise TypeError(f"expected real numeric array dtype, got {arr.dtype}")
        dtypes.append(arr.dtype)
    dtype = jnp.result_type(*dtypes)
    if not jnp.issubdtype(dtype, jnp.floating):
        return jnp.dtype(jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
    return dtype


def _accum_jax_dtype(dtype: Any) -> Any:
    if dtype in (jnp.float16, jnp.bfloat16):
        return jnp.float32
    return dtype


def _ensure_float_array(arr: jax.Array, dtype: Any) -> jax.Array:
    if jnp.issubdtype(arr.dtype, jnp.floating):
        return arr
    return arr.astype(dtype)


def _require_ndim(arr: jax.Array, expected: int, name: str) -> None:
    if arr.ndim != expected:
        raise ValueError(f"expected `{name}` with ndim={expected}, got shape {arr.shape}")


def _extract_banded_basis(
    knots: npt.ArrayLike,
    degree: int,
    params: npt.ArrayLike,
    deriv_order: int = 0,
) -> tuple[np.ndarray, np.ndarray, int]:
    kv = _as_f64_1d(knots)
    u = _as_f64_1d(params)
    p1 = int(degree) + 1
    m = u.shape[0]
    n_ctrl = kv.shape[0] - p1
    if deriv_order < 0:
        raise ValueError(f"deriv_order must be non-negative, got {deriv_order}")
    if m == 0:
        _, _, _, shape = basis_matrix_csr(kv, int(degree), u, 0)
        return (
            np.empty((0, p1), dtype=np.int64),
            np.empty((0, deriv_order + 1, p1), dtype=np.float64),
            shape[1],
        )

    vals_list: list[np.ndarray] = []
    col_indices: np.ndarray | None = None
    for k in range(deriv_order + 1):
        if k <= degree:
            data, indices, _indptr, shape = basis_matrix_csr(kv, int(degree), u, k)
            n_ctrl = shape[1]
            if col_indices is None:
                col_indices = np.ascontiguousarray(indices.reshape(m, p1), dtype=np.int64)
            vals_list.append(np.ascontiguousarray(data.reshape(m, p1), dtype=np.float64))
        else:
            vals_list.append(np.zeros((m, p1), dtype=np.float64))
    basis_vals = np.stack(vals_list, axis=1)
    assert col_indices is not None
    return col_indices, basis_vals, n_ctrl


def basis_matrix_jax_bcoo(
    knots: npt.ArrayLike,
    degree: int,
    params: npt.ArrayLike,
    *,
    order: int = 0,
    dtype: Any = None,
) -> jsparse.BCOO:
    """Build a JAX sparse BCOO B-spline basis (or derivative) matrix (Tier 1).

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
    dtype : jax.typing.DTypeLike, optional
        Output floating dtype (defaults to JAX default float dtype).

    Returns
    -------
    jax.experimental.sparse.BCOO
        Sparse BCOO matrix of shape ``(M, n_ctrl)``.
    """
    kv = _as_f64_1d(knots)
    u = _as_f64_1d(params)
    data, indices, indptr, shape = basis_matrix_csr(kv, int(degree), u, int(order))
    counts = np.diff(indptr)
    rows = np.repeat(np.arange(shape[0], dtype=np.int32), counts)
    cols = np.asarray(indices, dtype=np.int32)
    coords = jnp.asarray(np.stack([rows, cols], axis=-1), dtype=jnp.int32)
    vals = jnp.asarray(data, dtype=dtype if dtype is not None else jnp.result_type(1.0))
    return jsparse.BCOO((vals, coords), shape=shape)


_DENSE_BASIS_MAX_CTRL = 128
_DENSE_BASIS_MAX_ELEMS = 262_144


def _build_dense_basis(
    col_idx_np: np.ndarray, basis_np: np.ndarray, n_ctrl: int
) -> np.ndarray | None:
    m, k1, _ = basis_np.shape
    if m == 0 or n_ctrl == 0 or n_ctrl > _DENSE_BASIS_MAX_CTRL:
        return None
    if m * k1 * n_ctrl > _DENSE_BASIS_MAX_ELEMS:
        return None
    rows = np.arange(m, dtype=np.int64)[:, None]
    if k1 == 1:
        dense = np.zeros((m, n_ctrl), dtype=np.float64)
        dense[rows, col_idx_np] = basis_np[:, 0, :]
        return dense
    dense = np.zeros((k1, m, n_ctrl), dtype=np.float64)
    for k in range(k1):
        dense[k, rows, col_idx_np] = basis_np[:, k, :]
    return np.ascontiguousarray(dense.reshape(k1 * m, n_ctrl))


def _dtype_eps_f64(dtype: Any) -> float | None:
    dt = jnp.dtype(dtype)
    if dt == jnp.float64:
        return None
    if dt == jnp.bfloat16:
        return float(2.0**-7)
    if jnp.issubdtype(dt, jnp.floating):
        return float(jnp.finfo(dt).eps)
    return None


def _snap_params_to_domain(
    u_f64: np.ndarray, knots_np: np.ndarray, degree: int, src_dtype: Any
) -> np.ndarray:
    eps = _dtype_eps_f64(src_dtype)
    if eps is None or u_f64.size == 0:
        return u_f64
    n_ctrl = knots_np.shape[0] - degree - 1
    if n_ctrl <= degree or degree < 0:
        return u_f64
    u_min = float(knots_np[degree])
    u_max = float(knots_np[n_ctrl])
    if not (math.isfinite(u_min) and math.isfinite(u_max) and u_min < u_max):
        return u_f64
    tol_scale = 2.0 * eps
    span = u_max - u_min
    span_f = span if math.isfinite(span) else 0.0
    tol_lo = tol_scale * max(abs(u_min), span_f)
    tol_hi = tol_scale * max(abs(u_max), span_f)
    lo_mask = (u_f64 < u_min) & (u_f64 >= u_min - tol_lo)
    hi_mask = (u_f64 > u_max) & (u_f64 <= u_max + tol_hi)
    if not (np.any(lo_mask) or np.any(hi_mask)):
        return u_f64
    out = u_f64.copy()
    out[lo_mask] = u_min
    out[hi_mask] = u_max
    return out


def _normalize_weights_jax(w_w: jax.Array, axis: int | tuple[int, ...]) -> jax.Array:
    w_abs = jax.lax.stop_gradient(jnp.abs(w_w))
    w_max = jnp.max(w_abs, axis=axis, keepdims=True)
    w_min = jnp.min(w_abs, axis=axis, keepdims=True)
    w_geo = jnp.sqrt(w_max) * jnp.sqrt(w_min)
    w_scale = jnp.where(w_geo > 0, w_geo, jnp.where(w_max > 0, w_max, 1.0))
    return w_w / w_scale


def _broadcast_ctrl_and_weight(
    ctrl_w: jax.Array, w_exp: jax.Array, ctrl_nd: int
) -> tuple[jax.Array, jax.Array]:
    c_batch = ctrl_w.shape[:-ctrl_nd]
    w_batch = w_exp.shape[:-ctrl_nd]
    if c_batch == w_batch:
        return ctrl_w, w_exp
    batch_shape = jnp.broadcast_shapes(c_batch, w_batch)
    ctrl_b = (
        jnp.broadcast_to(ctrl_w, (*batch_shape, *ctrl_w.shape[-ctrl_nd:]))
        if c_batch != batch_shape
        else ctrl_w
    )
    w_b = (
        jnp.broadcast_to(w_exp, (*batch_shape, *w_exp.shape[-ctrl_nd:]))
        if w_batch != batch_shape
        else w_exp
    )
    return ctrl_b, w_b


def _leibniz_derivs_jax(ad: jax.Array, wd: jax.Array, deriv_order: int) -> jax.Array:
    w0 = wd[..., 0][..., None]
    derivs: list[jax.Array] = [ad[..., 0, :] / w0]
    for k in range(1, deriv_order + 1):
        acc = ad[..., k, :]
        for i in range(1, k + 1):
            coeff = float(math.comb(k, i))
            acc = acc - coeff * wd[..., i][..., None] * derivs[k - i]
        derivs.append(acc / w0)
    return jnp.stack(derivs, axis=-2)


def make_curve_eval_fn(
    knots: npt.ArrayLike,
    degree: int,
    params: npt.ArrayLike,
    *,
    deriv_order: int = 0,
) -> Callable[..., jax.Array]:
    """Create a pure-JAX differentiable fixed-parameter curve evaluator (Tier 1).

    Precomputes exact B-spline basis tables at ``params`` and returns a pure JAX
    callable ``eval_fn(ctrlpts, weights=None)`` compatible with ``jax.jit``,
    ``jax.vmap``, ``jax.lax.scan``, ``jax.remat``, and higher-order AD
    (``jax.hessian``), including rational derivatives for ``deriv_order > degree``.

    Parameters
    ----------
    knots : array_like of float, shape (n_ctrl + degree + 1,)
        Non-decreasing knot vector.
    degree : int
        Polynomial degree :math:`p \\ge 1`.
    params : array_like of float, shape (M,)
        Fixed evaluation parameters within the curve domain.
    deriv_order : int, default=0
        Maximum derivative order :math:`K \\ge 0`.

    Returns
    -------
    Callable[[jax.Array, jax.Array | None], jax.Array]
        Evaluator accepting ``ctrlpts`` of shape ``(..., n_ctrl, dim)`` and
        optional ``weights`` of shape ``(..., n_ctrl)``, returning shape
        ``(..., M, dim)`` when ``deriv_order == 0`` or
        ``(..., M, deriv_order + 1, dim)`` when ``deriv_order > 0``.
    """
    col_idx_np, basis_np, n_ctrl = _extract_banded_basis(knots, int(degree), params, int(deriv_order))
    col_idx = jnp.asarray(col_idx_np, dtype=jnp.int32)
    basis_f64 = basis_np
    dense_f64 = _build_dense_basis(col_idx_np, basis_np, n_ctrl)
    k_order = int(deriv_order)
    m_samples = int(col_idx_np.shape[0])

    def _contract(field: jax.Array) -> jax.Array:
        if dense_f64 is not None:
            dense = jnp.asarray(dense_f64, dtype=field.dtype)
            out = jnp.matmul(dense, field)
            if k_order == 0:
                return out
            batch = field.shape[:-2]
            dim = field.shape[-1]
            return jnp.swapaxes(out.reshape(*batch, k_order + 1, m_samples, dim), -3, -2)
        basis = jnp.asarray(basis_f64, dtype=field.dtype)
        gathered = field[..., col_idx, :]
        if k_order == 0:
            return jnp.einsum("mj,...mjd->...md", basis[:, 0, :], gathered)
        return jnp.einsum("mkj,...mjd->...mkd", basis, gathered)

    def eval_fn(ctrlpts: jax.Array, weights: jax.Array | None = None) -> jax.Array:
        if ctrlpts.ndim < 2 or ctrlpts.shape[-2] != n_ctrl:
            raise ValueError(
                f"expected ctrlpts.shape[-2] == {n_ctrl}, got shape {ctrlpts.shape}"
            )
        work_dtype = _promote_jax_dtype(ctrlpts, weights)
        acc_dtype = _accum_jax_dtype(work_dtype)
        ctrl_w = ctrlpts.astype(acc_dtype)
        if weights is None:
            return _contract(ctrl_w).astype(work_dtype)

        if weights.ndim < 1 or weights.shape[-1] != n_ctrl:
            raise ValueError(
                f"expected weights.shape[-1] == {n_ctrl}, got shape {weights.shape}"
            )
        w_w = weights.astype(acc_dtype)
        w_exp = _normalize_weights_jax(w_w, -1)[..., None]
        ctrl_b, w_b = _broadcast_ctrl_and_weight(ctrl_w, w_exp, 2)
        if m_samples == 0:
            shape = (
                (*ctrl_b.shape[:-2], 0, ctrl_b.shape[-1])
                if k_order == 0
                else (*ctrl_b.shape[:-2], 0, k_order + 1, ctrl_b.shape[-1])
            )
            return jnp.empty(shape, dtype=work_dtype)
        homog = jnp.concatenate([ctrl_b * w_b, w_b], axis=-1)
        out_h = _contract(homog)
        if k_order == 0:
            return (out_h[..., :-1] / out_h[..., -1:]).astype(work_dtype)
        return _leibniz_derivs_jax(out_h[..., :-1], out_h[..., -1], k_order).astype(work_dtype)

    return eval_fn


def make_surface_eval_fn(
    knots_u: npt.ArrayLike,
    knots_v: npt.ArrayLike,
    degree_u: int,
    degree_v: int,
    us: npt.ArrayLike,
    vs: npt.ArrayLike,
    *,
    grid: bool = True,
) -> Callable[..., jax.Array]:
    """Create a pure-JAX differentiable fixed-parameter surface evaluator (Tier 1).

    Returns a pure JAX callable ``eval_fn(ctrlpts, weights=None)`` compatible
    with ``jax.jit``, ``jax.vmap``, ``jax.lax.scan``, and higher-order AD.

    Parameters
    ----------
    knots_u : array_like of float
        Non-decreasing U-direction knot vector.
    knots_v : array_like of float
        Non-decreasing V-direction knot vector.
    degree_u : int
        Polynomial degree along U.
    degree_v : int
        Polynomial degree along V.
    us : array_like of float, shape (Mu,) or (M,)
        Fixed U evaluation parameters.
    vs : array_like of float, shape (Mv,) or (M,)
        Fixed V evaluation parameters (must match ``len(us)`` when ``grid=False``).
    grid : bool, default=True
        If ``True``, evaluate the outer grid ``us x vs``; otherwise evaluate
        paired scattered coordinates ``(us[i], vs[i])``.

    Returns
    -------
    Callable[[jax.Array, jax.Array | None], jax.Array]
        Evaluator accepting ``ctrlpts`` of shape ``(..., nu, nv, dim)`` and
        optional ``weights`` of shape ``(..., nu, nv)``, returning
        ``(..., Mu, Mv, dim)`` when ``grid=True`` or ``(..., M, dim)`` when
        ``grid=False``.
    """
    u_idx_np, u_vals_np, nu = _extract_banded_basis(knots_u, int(degree_u), us, 0)
    v_idx_np, v_vals_np, nv = _extract_banded_basis(knots_v, int(degree_v), vs, 0)
    if not grid and u_idx_np.shape[0] != v_idx_np.shape[0]:
        raise ValueError(
            f"scattered surface evaluator requires len(us) == len(vs), got {u_idx_np.shape[0]} vs {v_idx_np.shape[0]}"
        )
    mu = int(u_idx_np.shape[0])
    mv = int(v_idx_np.shape[0])
    u_idx = jnp.asarray(u_idx_np, dtype=jnp.int32)
    v_idx = jnp.asarray(v_idx_np, dtype=jnp.int32)
    u_vals_f64 = u_vals_np[:, 0, :]
    v_vals_f64 = v_vals_np[:, 0, :]
    is_grid = bool(grid)
    u_dense_f64 = _build_dense_basis(u_idx_np, u_vals_np, nu) if is_grid else None
    v_dense_f64 = _build_dense_basis(v_idx_np, v_vals_np, nv) if is_grid else None
    if u_dense_f64 is None or v_dense_f64 is None:
        u_dense_f64 = None
        v_dense_f64 = None
    flat_idx = None if is_grid else (u_idx[:, :, None] * nv + v_idx[:, None, :])

    def _contract(field: jax.Array) -> jax.Array:
        if is_grid and u_dense_f64 is not None and v_dense_f64 is not None:
            u_mat = jnp.asarray(u_dense_f64, dtype=field.dtype)
            v_mat = jnp.asarray(v_dense_f64, dtype=field.dtype)
            batch_shape = field.shape[:-3]
            dim = field.shape[-1]
            if nu * mv <= mu * nv:
                tmp = jnp.matmul(v_mat, field)
                return jnp.matmul(u_mat, tmp.reshape(*batch_shape, nu, mv * dim)).reshape(
                    *batch_shape, mu, mv, dim
                )
            tmp = jnp.matmul(u_mat, field.reshape(*batch_shape, nu, nv * dim)).reshape(
                *batch_shape, mu, nv, dim
            )
            return jnp.matmul(v_mat, tmp)
        u_val = jnp.asarray(u_vals_f64, dtype=field.dtype)
        v_val = jnp.asarray(v_vals_f64, dtype=field.dtype)
        if is_grid:
            u_gath = field[..., u_idx, :, :]
            u_red = jnp.einsum("ra,...ravd->...rvd", u_val, u_gath)
            v_gath = u_red[..., v_idx, :]
            return jnp.einsum("cb,...rcbd->...rcd", v_val, v_gath)
        assert flat_idx is not None
        batch_shape = field.shape[:-3]
        dim = field.shape[-1]
        flat_field = field.reshape(*batch_shape, nu * nv, dim)
        gath = flat_field[..., flat_idx, :]
        return jnp.einsum("ma,mb,...mabd->...md", u_val, v_val, gath)

    def eval_fn(ctrlpts: jax.Array, weights: jax.Array | None = None) -> jax.Array:
        if ctrlpts.ndim < 3 or ctrlpts.shape[-3] != nu or ctrlpts.shape[-2] != nv:
            raise ValueError(
                f"expected ctrlpts.shape[-3:-1] == ({nu}, {nv}), got shape {ctrlpts.shape}"
            )
        work_dtype = _promote_jax_dtype(ctrlpts, weights)
        acc_dtype = _accum_jax_dtype(work_dtype)
        ctrl_w = ctrlpts.astype(acc_dtype)
        if weights is None:
            return _contract(ctrl_w).astype(work_dtype)
        if weights.ndim < 2 or weights.shape[-2] != nu or weights.shape[-1] != nv:
            raise ValueError(
                f"expected weights.shape[-2:] == ({nu}, {nv}), got shape {weights.shape}"
            )
        w_w = weights.astype(acc_dtype)
        w_exp = _normalize_weights_jax(w_w, (-2, -1))[..., None]
        ctrl_b, w_b = _broadcast_ctrl_and_weight(ctrl_w, w_exp, 3)
        if mu == 0 or (is_grid and mv == 0):
            batch_shape = ctrl_b.shape[:-3]
            dim = ctrl_b.shape[-1]
            out_shape = (*batch_shape, mu, mv, dim) if is_grid else (*batch_shape, mu, dim)
            return jnp.empty(out_shape, dtype=work_dtype)
        homog = jnp.concatenate([ctrl_b * w_b, w_b], axis=-1)
        out_h = _contract(homog)
        return (out_h[..., :-1] / out_h[..., -1:]).astype(work_dtype)

    return eval_fn


def eval_curve(
    u: jax.Array,
    ctrlpts: jax.Array,
    knots: npt.ArrayLike,
    degree: int,
    weights: jax.Array | None = None,
) -> jax.Array:
    """Evaluate a NURBS curve at differentiable parameters ``u`` (Tier 2).

    Uses ``jax.pure_callback`` + ``jax.custom_vjp`` backed by
    ``rtgeomdl.curve_eval_vjp`` (works inside ``jax.jit`` and ``jax.vmap`` via
    CPU host callbacks).

    Parameters
    ----------
    u : jax.Array, shape (M,)
        Parameter values within the curve domain.
    ctrlpts : jax.Array, shape (n_ctrl, dim)
        Curve control points.
    knots : array_like of float
        Non-decreasing knot vector (treated as fixed).
    degree : int
        Curve degree :math:`p \\ge 1`.
    weights : jax.Array, shape (n_ctrl,), optional
        Strictly positive rational weights.

    Returns
    -------
    jax.Array, shape (M, dim)
        Evaluated curve points :math:`C(u_i)`.
    """
    _require_ndim(u, 1, "u")
    _require_ndim(ctrlpts, 2, "ctrlpts")
    if weights is not None:
        _require_ndim(weights, 1, "weights")
    knots_np = _as_f64_1d(knots)
    deg = int(degree)
    out_dtype = _promote_jax_dtype(u, ctrlpts, weights)
    u = _ensure_float_array(u, out_dtype)
    ctrlpts = _ensure_float_array(ctrlpts, out_dtype)
    if weights is not None:
        weights = _ensure_float_array(weights, out_dtype)
    m = u.shape[0]
    n_ctrl, dim = ctrlpts.shape

    if weights is None:

        @jax.custom_vjp
        def _fn(u_in: jax.Array, p_in: jax.Array) -> jax.Array:
            def _host_fwd(u_h: Any, p_h: Any) -> np.ndarray:
                crv = NurbsCurve(deg, _host_f64(p_h), knots_np, None)
                u_s = _snap_params_to_domain(_host_f64(u_h), knots_np, deg, u_in.dtype)
                return _cast_out(crv.eval_batch(u_s), out_dtype)

            return _pure_callback(
                _host_fwd, jax.ShapeDtypeStruct((m, dim), out_dtype), u_in, p_in
            )

        def _fwd(u_in: jax.Array, p_in: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            return _fn(u_in, p_in), (u_in, p_in)

        def _bwd(
            res: tuple[jax.Array, jax.Array], g_out: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            u_in, p_in = res

            def _host_bwd(u_h: Any, p_h: Any, g_h: Any) -> tuple[np.ndarray, np.ndarray]:
                crv = NurbsCurve(deg, _host_f64(p_h), knots_np, None)
                u_s = _snap_params_to_domain(_host_f64(u_h), knots_np, deg, u_in.dtype)
                vjp = curve_eval_vjp(crv, u_s, _host_f64(g_h))
                return _cast_out(vjp.grad_u, u_in.dtype), _cast_out(vjp.grad_ctrlpts, p_in.dtype)

            return _pure_callback(
                _host_bwd,
                (
                    jax.ShapeDtypeStruct((m,), u_in.dtype),
                    jax.ShapeDtypeStruct((n_ctrl, dim), p_in.dtype),
                ),
                u_in,
                p_in,
                g_out,
            )

        _fn.defvjp(_fwd, _bwd)
        return _fn(u, ctrlpts)

    @jax.custom_vjp
    def _fn_rat(u_in: jax.Array, p_in: jax.Array, w_in: jax.Array) -> jax.Array:
        def _host_fwd(u_h: Any, p_h: Any, w_h: Any) -> np.ndarray:
            crv = NurbsCurve(deg, _host_f64(p_h), knots_np, _host_f64(w_h))
            u_s = _snap_params_to_domain(_host_f64(u_h), knots_np, deg, u_in.dtype)
            return _cast_out(crv.eval_batch(u_s), out_dtype)

        return _pure_callback(
            _host_fwd, jax.ShapeDtypeStruct((m, dim), out_dtype), u_in, p_in, w_in
        )

    def _fwd_rat(
        u_in: jax.Array, p_in: jax.Array, w_in: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
        return _fn_rat(u_in, p_in, w_in), (u_in, p_in, w_in)

    def _bwd_rat(
        res: tuple[jax.Array, jax.Array, jax.Array], g_out: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        u_in, p_in, w_in = res

        def _host_bwd(
            u_h: Any, p_h: Any, w_h: Any, g_h: Any
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            crv = NurbsCurve(deg, _host_f64(p_h), knots_np, _host_f64(w_h))
            u_s = _snap_params_to_domain(_host_f64(u_h), knots_np, deg, u_in.dtype)
            vjp = curve_eval_vjp(crv, u_s, _host_f64(g_h))
            assert vjp.grad_weights is not None
            return (
                _cast_out(vjp.grad_u, u_in.dtype),
                _cast_out(vjp.grad_ctrlpts, p_in.dtype),
                _cast_out(vjp.grad_weights, w_in.dtype),
            )

        return _pure_callback(
            _host_bwd,
            (
                jax.ShapeDtypeStruct((m,), u_in.dtype),
                jax.ShapeDtypeStruct((n_ctrl, dim), p_in.dtype),
                jax.ShapeDtypeStruct((n_ctrl,), w_in.dtype),
            ),
            u_in,
            p_in,
            w_in,
            g_out,
        )

    _fn_rat.defvjp(_fwd_rat, _bwd_rat)
    return _fn_rat(u, ctrlpts, weights)


def eval_curve_ders(
    u: jax.Array,
    ctrlpts: jax.Array,
    knots: npt.ArrayLike,
    degree: int,
    order: int = 1,
    weights: jax.Array | None = None,
) -> jax.Array:
    """Evaluate curve derivatives up to ``order`` at differentiable ``u`` (Tier 2).

    Supports arbitrary orders :math:`K \\ge 0`, including ``order > degree`` on
    rational curves via the exact reverse Leibniz quotient recurrence.

    Parameters
    ----------
    u : jax.Array, shape (M,)
        Parameter values within the curve domain.
    ctrlpts : jax.Array, shape (n_ctrl, dim)
        Curve control points.
    knots : array_like of float
        Non-decreasing knot vector (treated as fixed).
    degree : int
        Curve degree :math:`p \\ge 1`.
    order : int, default=1
        Maximum derivative order :math:`K \\ge 0`.
    weights : jax.Array, shape (n_ctrl,), optional
        Strictly positive rational weights.

    Returns
    -------
    jax.Array, shape (M, order + 1, dim)
        Evaluated derivatives :math:`[C(u_i), C'(u_i), \\dots, C^{(K)}(u_i)]`.
    """
    _require_ndim(u, 1, "u")
    _require_ndim(ctrlpts, 2, "ctrlpts")
    if weights is not None:
        _require_ndim(weights, 1, "weights")
    knots_np = _as_f64_1d(knots)
    deg = int(degree)
    k_order = int(order)
    out_dtype = _promote_jax_dtype(u, ctrlpts, weights)
    u = _ensure_float_array(u, out_dtype)
    ctrlpts = _ensure_float_array(ctrlpts, out_dtype)
    if weights is not None:
        weights = _ensure_float_array(weights, out_dtype)
    m = u.shape[0]
    n_ctrl, dim = ctrlpts.shape

    if weights is None:

        @jax.custom_vjp
        def _fn(u_in: jax.Array, p_in: jax.Array) -> jax.Array:
            def _host_fwd(u_h: Any, p_h: Any) -> np.ndarray:
                crv = NurbsCurve(deg, _host_f64(p_h), knots_np, None)
                u_s = _snap_params_to_domain(_host_f64(u_h), knots_np, deg, u_in.dtype)
                return _cast_out(crv.eval_ders_batch(u_s, k_order), out_dtype)

            return _pure_callback(
                _host_fwd, jax.ShapeDtypeStruct((m, k_order + 1, dim), out_dtype), u_in, p_in
            )

        def _fwd(u_in: jax.Array, p_in: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            return _fn(u_in, p_in), (u_in, p_in)

        def _bwd(
            res: tuple[jax.Array, jax.Array], g_out: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            u_in, p_in = res

            def _host_bwd(u_h: Any, p_h: Any, g_h: Any) -> tuple[np.ndarray, np.ndarray]:
                crv = NurbsCurve(deg, _host_f64(p_h), knots_np, None)
                u_s = _snap_params_to_domain(_host_f64(u_h), knots_np, deg, u_in.dtype)
                vjp = curve_eval_ders_vjp(crv, u_s, k_order, _host_f64(g_h))
                return _cast_out(vjp.grad_u, u_in.dtype), _cast_out(vjp.grad_ctrlpts, p_in.dtype)

            return _pure_callback(
                _host_bwd,
                (
                    jax.ShapeDtypeStruct((m,), u_in.dtype),
                    jax.ShapeDtypeStruct((n_ctrl, dim), p_in.dtype),
                ),
                u_in,
                p_in,
                g_out,
            )

        _fn.defvjp(_fwd, _bwd)
        return _fn(u, ctrlpts)

    @jax.custom_vjp
    def _fn_rat(u_in: jax.Array, p_in: jax.Array, w_in: jax.Array) -> jax.Array:
        def _host_fwd(u_h: Any, p_h: Any, w_h: Any) -> np.ndarray:
            crv = NurbsCurve(deg, _host_f64(p_h), knots_np, _host_f64(w_h))
            u_s = _snap_params_to_domain(_host_f64(u_h), knots_np, deg, u_in.dtype)
            return _cast_out(crv.eval_ders_batch(u_s, k_order), out_dtype)

        return _pure_callback(
            _host_fwd,
            jax.ShapeDtypeStruct((m, k_order + 1, dim), out_dtype),
            u_in,
            p_in,
            w_in,
        )

    def _fwd_rat(
        u_in: jax.Array, p_in: jax.Array, w_in: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
        return _fn_rat(u_in, p_in, w_in), (u_in, p_in, w_in)

    def _bwd_rat(
        res: tuple[jax.Array, jax.Array, jax.Array], g_out: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        u_in, p_in, w_in = res

        def _host_bwd(
            u_h: Any, p_h: Any, w_h: Any, g_h: Any
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            crv = NurbsCurve(deg, _host_f64(p_h), knots_np, _host_f64(w_h))
            u_s = _snap_params_to_domain(_host_f64(u_h), knots_np, deg, u_in.dtype)
            vjp = curve_eval_ders_vjp(crv, u_s, k_order, _host_f64(g_h))
            assert vjp.grad_weights is not None
            return (
                _cast_out(vjp.grad_u, u_in.dtype),
                _cast_out(vjp.grad_ctrlpts, p_in.dtype),
                _cast_out(vjp.grad_weights, w_in.dtype),
            )

        return _pure_callback(
            _host_bwd,
            (
                jax.ShapeDtypeStruct((m,), u_in.dtype),
                jax.ShapeDtypeStruct((n_ctrl, dim), p_in.dtype),
                jax.ShapeDtypeStruct((n_ctrl,), w_in.dtype),
            ),
            u_in,
            p_in,
            w_in,
            g_out,
        )

    _fn_rat.defvjp(_fwd_rat, _bwd_rat)
    return _fn_rat(u, ctrlpts, weights)


def eval_surface(
    u: jax.Array,
    v: jax.Array,
    ctrlpts: jax.Array,
    knots_u: npt.ArrayLike,
    knots_v: npt.ArrayLike,
    degree_u: int,
    degree_v: int,
    weights: jax.Array | None = None,
) -> jax.Array:
    """Evaluate a NURBS surface at differentiable scattered ``(u, v)`` pairs (Tier 2).

    Parameters
    ----------
    u : jax.Array, shape (M,)
        U-direction parameter values.
    v : jax.Array, shape (M,)
        V-direction parameter values (same length as ``u``).
    ctrlpts : jax.Array, shape (nu, nv, dim)
        Surface control net.
    knots_u : array_like of float
        U-direction knot vector (treated as fixed).
    knots_v : array_like of float
        V-direction knot vector (treated as fixed).
    degree_u : int
        Polynomial degree along U.
    degree_v : int
        Polynomial degree along V.
    weights : jax.Array, shape (nu, nv), optional
        Strictly positive rational weights.

    Returns
    -------
    jax.Array, shape (M, dim)
        Evaluated surface points :math:`S(u_i, v_i)`.
    """
    _require_ndim(u, 1, "u")
    _require_ndim(v, 1, "v")
    _require_ndim(ctrlpts, 3, "ctrlpts")
    if weights is not None:
        _require_ndim(weights, 2, "weights")
    ku_np = _as_f64_1d(knots_u)
    kv_np = _as_f64_1d(knots_v)
    pu, pv = int(degree_u), int(degree_v)
    out_dtype = _promote_jax_dtype(u, v, ctrlpts, weights)
    u = _ensure_float_array(u, out_dtype)
    v = _ensure_float_array(v, out_dtype)
    ctrlpts = _ensure_float_array(ctrlpts, out_dtype)
    if weights is not None:
        weights = _ensure_float_array(weights, out_dtype)
    m = u.shape[0]
    nu, nv, dim = ctrlpts.shape

    if weights is None:

        @jax.custom_vjp
        def _fn(u_in: jax.Array, v_in: jax.Array, p_in: jax.Array) -> jax.Array:
            def _host_fwd(u_h: Any, v_h: Any, p_h: Any) -> np.ndarray:
                surf = NurbsSurface(pu, pv, _host_f64(p_h), ku_np, kv_np, None)
                u_s = _snap_params_to_domain(_host_f64(u_h), ku_np, pu, u_in.dtype)
                v_s = _snap_params_to_domain(_host_f64(v_h), kv_np, pv, v_in.dtype)
                return _cast_out(surf.eval_batch(u_s, v_s), out_dtype)

            return _pure_callback(
                _host_fwd, jax.ShapeDtypeStruct((m, dim), out_dtype), u_in, v_in, p_in
            )

        def _fwd(
            u_in: jax.Array, v_in: jax.Array, p_in: jax.Array
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
            return _fn(u_in, v_in, p_in), (u_in, v_in, p_in)

        def _bwd(
            res: tuple[jax.Array, jax.Array, jax.Array], g_out: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            u_in, v_in, p_in = res

            def _host_bwd(
                u_h: Any, v_h: Any, p_h: Any, g_h: Any
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                surf = NurbsSurface(pu, pv, _host_f64(p_h), ku_np, kv_np, None)
                u_s = _snap_params_to_domain(_host_f64(u_h), ku_np, pu, u_in.dtype)
                v_s = _snap_params_to_domain(_host_f64(v_h), kv_np, pv, v_in.dtype)
                vjp = surface_eval_vjp(surf, u_s, v_s, _host_f64(g_h))
                return (
                    _cast_out(vjp.grad_u, u_in.dtype),
                    _cast_out(vjp.grad_v, v_in.dtype),
                    _cast_out(vjp.grad_ctrlpts, p_in.dtype),
                )

            return _pure_callback(
                _host_bwd,
                (
                    jax.ShapeDtypeStruct((m,), u_in.dtype),
                    jax.ShapeDtypeStruct((m,), v_in.dtype),
                    jax.ShapeDtypeStruct((nu, nv, dim), p_in.dtype),
                ),
                u_in,
                v_in,
                p_in,
                g_out,
            )

        _fn.defvjp(_fwd, _bwd)
        return _fn(u, v, ctrlpts)

    @jax.custom_vjp
    def _fn_rat(
        u_in: jax.Array, v_in: jax.Array, p_in: jax.Array, w_in: jax.Array
    ) -> jax.Array:
        def _host_fwd(u_h: Any, v_h: Any, p_h: Any, w_h: Any) -> np.ndarray:
            surf = NurbsSurface(pu, pv, _host_f64(p_h), ku_np, kv_np, _host_f64(w_h))
            u_s = _snap_params_to_domain(_host_f64(u_h), ku_np, pu, u_in.dtype)
            v_s = _snap_params_to_domain(_host_f64(v_h), kv_np, pv, v_in.dtype)
            return _cast_out(surf.eval_batch(u_s, v_s), out_dtype)

        return _pure_callback(
            _host_fwd, jax.ShapeDtypeStruct((m, dim), out_dtype), u_in, v_in, p_in, w_in
        )

    def _fwd_rat(
        u_in: jax.Array, v_in: jax.Array, p_in: jax.Array, w_in: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
        return _fn_rat(u_in, v_in, p_in, w_in), (u_in, v_in, p_in, w_in)

    def _bwd_rat(
        res: tuple[jax.Array, jax.Array, jax.Array, jax.Array], g_out: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        u_in, v_in, p_in, w_in = res

        def _host_bwd(
            u_h: Any, v_h: Any, p_h: Any, w_h: Any, g_h: Any
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            surf = NurbsSurface(pu, pv, _host_f64(p_h), ku_np, kv_np, _host_f64(w_h))
            u_s = _snap_params_to_domain(_host_f64(u_h), ku_np, pu, u_in.dtype)
            v_s = _snap_params_to_domain(_host_f64(v_h), kv_np, pv, v_in.dtype)
            vjp = surface_eval_vjp(surf, u_s, v_s, _host_f64(g_h))
            assert vjp.grad_weights is not None
            return (
                _cast_out(vjp.grad_u, u_in.dtype),
                _cast_out(vjp.grad_v, v_in.dtype),
                _cast_out(vjp.grad_ctrlpts, p_in.dtype),
                _cast_out(vjp.grad_weights, w_in.dtype),
            )

        return _pure_callback(
            _host_bwd,
            (
                jax.ShapeDtypeStruct((m,), u_in.dtype),
                jax.ShapeDtypeStruct((m,), v_in.dtype),
                jax.ShapeDtypeStruct((nu, nv, dim), p_in.dtype),
                jax.ShapeDtypeStruct((nu, nv), w_in.dtype),
            ),
            u_in,
            v_in,
            p_in,
            w_in,
            g_out,
        )

    _fn_rat.defvjp(_fwd_rat, _bwd_rat)
    return _fn_rat(u, v, ctrlpts, weights)


def eval_surface_grid(
    us: jax.Array,
    vs: jax.Array,
    ctrlpts: jax.Array,
    knots_u: npt.ArrayLike,
    knots_v: npt.ArrayLike,
    degree_u: int,
    degree_v: int,
    weights: jax.Array | None = None,
) -> jax.Array:
    """Evaluate a NURBS surface on a differentiable tensor grid ``us x vs`` (Tier 2).

    Parameters
    ----------
    us : jax.Array, shape (Mu,)
        U-direction grid coordinates.
    vs : jax.Array, shape (Mv,)
        V-direction grid coordinates.
    ctrlpts : jax.Array, shape (nu, nv, dim)
        Surface control net.
    knots_u : array_like of float
        U-direction knot vector (treated as fixed).
    knots_v : array_like of float
        V-direction knot vector (treated as fixed).
    degree_u : int
        Polynomial degree along U.
    degree_v : int
        Polynomial degree along V.
    weights : jax.Array, shape (nu, nv), optional
        Strictly positive rational weights.

    Returns
    -------
    jax.Array, shape (Mu, Mv, dim)
        Evaluated surface grid :math:`S(u_i, v_j)`.
    """
    _require_ndim(us, 1, "us")
    _require_ndim(vs, 1, "vs")
    _require_ndim(ctrlpts, 3, "ctrlpts")
    if weights is not None:
        _require_ndim(weights, 2, "weights")
    ku_np = _as_f64_1d(knots_u)
    kv_np = _as_f64_1d(knots_v)
    pu, pv = int(degree_u), int(degree_v)
    out_dtype = _promote_jax_dtype(us, vs, ctrlpts, weights)
    us = _ensure_float_array(us, out_dtype)
    vs = _ensure_float_array(vs, out_dtype)
    ctrlpts = _ensure_float_array(ctrlpts, out_dtype)
    if weights is not None:
        weights = _ensure_float_array(weights, out_dtype)
    mu, mv = us.shape[0], vs.shape[0]
    nu, nv, dim = ctrlpts.shape

    if weights is None:

        @jax.custom_vjp
        def _fn(u_in: jax.Array, v_in: jax.Array, p_in: jax.Array) -> jax.Array:
            def _host_fwd(u_h: Any, v_h: Any, p_h: Any) -> np.ndarray:
                surf = NurbsSurface(pu, pv, _host_f64(p_h), ku_np, kv_np, None)
                u_s = _snap_params_to_domain(_host_f64(u_h), ku_np, pu, u_in.dtype)
                v_s = _snap_params_to_domain(_host_f64(v_h), kv_np, pv, v_in.dtype)
                return _cast_out(surf.eval_grid(u_s, v_s), out_dtype)

            return _pure_callback(
                _host_fwd, jax.ShapeDtypeStruct((mu, mv, dim), out_dtype), u_in, v_in, p_in
            )

        def _fwd(
            u_in: jax.Array, v_in: jax.Array, p_in: jax.Array
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
            return _fn(u_in, v_in, p_in), (u_in, v_in, p_in)

        def _bwd(
            res: tuple[jax.Array, jax.Array, jax.Array], g_out: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            u_in, v_in, p_in = res

            def _host_bwd(
                u_h: Any, v_h: Any, p_h: Any, g_h: Any
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                surf = NurbsSurface(pu, pv, _host_f64(p_h), ku_np, kv_np, None)
                u_s = _snap_params_to_domain(_host_f64(u_h), ku_np, pu, u_in.dtype)
                v_s = _snap_params_to_domain(_host_f64(v_h), kv_np, pv, v_in.dtype)
                vjp = surface_eval_grid_vjp(surf, u_s, v_s, _host_f64(g_h))
                return (
                    _cast_out(vjp.grad_u, u_in.dtype),
                    _cast_out(vjp.grad_v, v_in.dtype),
                    _cast_out(vjp.grad_ctrlpts, p_in.dtype),
                )

            return _pure_callback(
                _host_bwd,
                (
                    jax.ShapeDtypeStruct((mu,), u_in.dtype),
                    jax.ShapeDtypeStruct((mv,), v_in.dtype),
                    jax.ShapeDtypeStruct((nu, nv, dim), p_in.dtype),
                ),
                u_in,
                v_in,
                p_in,
                g_out,
            )

        _fn.defvjp(_fwd, _bwd)
        return _fn(us, vs, ctrlpts)

    @jax.custom_vjp
    def _fn_rat(
        u_in: jax.Array, v_in: jax.Array, p_in: jax.Array, w_in: jax.Array
    ) -> jax.Array:
        def _host_fwd(u_h: Any, v_h: Any, p_h: Any, w_h: Any) -> np.ndarray:
            surf = NurbsSurface(pu, pv, _host_f64(p_h), ku_np, kv_np, _host_f64(w_h))
            u_s = _snap_params_to_domain(_host_f64(u_h), ku_np, pu, u_in.dtype)
            v_s = _snap_params_to_domain(_host_f64(v_h), kv_np, pv, v_in.dtype)
            return _cast_out(surf.eval_grid(u_s, v_s), out_dtype)

        return _pure_callback(
            _host_fwd, jax.ShapeDtypeStruct((mu, mv, dim), out_dtype), u_in, v_in, p_in, w_in
        )

    def _fwd_rat(
        u_in: jax.Array, v_in: jax.Array, p_in: jax.Array, w_in: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
        return _fn_rat(u_in, v_in, p_in, w_in), (u_in, v_in, p_in, w_in)

    def _bwd_rat(
        res: tuple[jax.Array, jax.Array, jax.Array, jax.Array], g_out: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        u_in, v_in, p_in, w_in = res

        def _host_bwd(
            u_h: Any, v_h: Any, p_h: Any, w_h: Any, g_h: Any
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            surf = NurbsSurface(pu, pv, _host_f64(p_h), ku_np, kv_np, _host_f64(w_h))
            u_s = _snap_params_to_domain(_host_f64(u_h), ku_np, pu, u_in.dtype)
            v_s = _snap_params_to_domain(_host_f64(v_h), kv_np, pv, v_in.dtype)
            vjp = surface_eval_grid_vjp(surf, u_s, v_s, _host_f64(g_h))
            assert vjp.grad_weights is not None
            return (
                _cast_out(vjp.grad_u, u_in.dtype),
                _cast_out(vjp.grad_v, v_in.dtype),
                _cast_out(vjp.grad_ctrlpts, p_in.dtype),
                _cast_out(vjp.grad_weights, w_in.dtype),
            )

        return _pure_callback(
            _host_bwd,
            (
                jax.ShapeDtypeStruct((mu,), u_in.dtype),
                jax.ShapeDtypeStruct((mv,), v_in.dtype),
                jax.ShapeDtypeStruct((nu, nv, dim), p_in.dtype),
                jax.ShapeDtypeStruct((nu, nv), w_in.dtype),
            ),
            u_in,
            v_in,
            p_in,
            w_in,
            g_out,
        )

    _fn_rat.defvjp(_fwd_rat, _bwd_rat)
    return _fn_rat(us, vs, ctrlpts, weights)


def project_curve_distance(
    targets: jax.Array,
    ctrlpts: jax.Array,
    knots: npt.ArrayLike,
    degree: int,
    weights: jax.Array | None = None,
    *,
    squared: bool = False,
    init_u: npt.ArrayLike | None = None,
    point_tol: float | None = None,
    cosine_tol: float = 1e-12,
    max_iter: int = 64,
) -> jax.Array:
    """Compute differentiable closest-point distances from ``targets`` to a curve (Tier 2).

    Backpropagates via the Envelope / Danskin theorem without an IFT linear solve.
    When ``squared=False`` and :math:`d \\le 10^{-14} \\cdot \\text{scale}`, returns the
    Clarke zero subgradient (``0.0``).

    Parameters
    ----------
    targets : jax.Array, shape (N, dim)
        Query points to project onto the curve.
    ctrlpts : jax.Array, shape (n_ctrl, dim)
        Curve control points.
    knots : array_like of float
        Non-decreasing knot vector (treated as fixed).
    degree : int
        Curve degree :math:`p \\ge 1`.
    weights : jax.Array, shape (n_ctrl,), optional
        Strictly positive rational weights.
    squared : bool, default=False
        If ``True``, return squared Euclidean distances :math:`d^2` (smooth at :math:`d = 0`).
    init_u : array_like of float, shape (N,), optional
        Optional initial parameter guesses for Newton projection.
    point_tol : float, optional
        Spatial convergence tolerance (``None`` uses scale-relative default).
    cosine_tol : float, default=1e-12
        Orthogonality cosine tolerance.
    max_iter : int, default=64
        Maximum Newton iterations.

    Returns
    -------
    jax.Array, shape (N,)
        Closest Euclidean (or squared) distances.
    """
    _require_ndim(targets, 2, "targets")
    _require_ndim(ctrlpts, 2, "ctrlpts")
    if weights is not None:
        _require_ndim(weights, 1, "weights")
    knots_np = _as_f64_1d(knots)
    init_np = _as_f64_1d(init_u) if init_u is not None else None
    deg = int(degree)
    sq = bool(squared)
    p_tol = None if point_tol is None else float(point_tol)
    c_tol, m_iter = float(cosine_tol), int(max_iter)
    out_dtype = _promote_jax_dtype(targets, ctrlpts, weights)
    targets = _ensure_float_array(targets, out_dtype)
    ctrlpts = _ensure_float_array(ctrlpts, out_dtype)
    if weights is not None:
        weights = _ensure_float_array(weights, out_dtype)
    m, dim = targets.shape
    n_ctrl = ctrlpts.shape[0]

    def _run_proj(t_h: Any, p_h: Any, w_h: Any | None) -> tuple[np.ndarray, np.ndarray]:
        crv = NurbsCurve(deg, _host_f64(p_h), knots_np, _host_f64(w_h) if w_h is not None else None)
        proj = crv.project_points_batch(
            _host_f64(t_h), init_u=init_np, point_tol=p_tol, cosine_tol=c_tol, max_iter=m_iter
        )
        params_np = np.ascontiguousarray(proj.params, dtype=np.float64)
        dists_np = np.ascontiguousarray(proj.distances, dtype=np.float64)
        d_out = dists_np * dists_np if sq else dists_np
        return _cast_out(d_out, out_dtype), _pack_f64(params_np)

    if weights is None:

        @jax.custom_vjp
        def _fn(t_in: jax.Array, p_in: jax.Array) -> jax.Array:
            def _host_fwd(t_h: Any, p_h: Any) -> np.ndarray:
                return _run_proj(t_h, p_h, None)[0]

            return _pure_callback(
                _host_fwd, jax.ShapeDtypeStruct((m,), out_dtype), t_in, p_in
            )

        def _fwd(
            t_in: jax.Array, p_in: jax.Array
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
            d_out, u_packed = _pure_callback(
                lambda t_h, p_h: _run_proj(t_h, p_h, None),
                (
                    jax.ShapeDtypeStruct((m,), out_dtype),
                    jax.ShapeDtypeStruct((m, 2), jnp.uint32),
                ),
                t_in,
                p_in,
            )
            return d_out, (t_in, p_in, u_packed)

        def _bwd(
            res: tuple[jax.Array, jax.Array, jax.Array], g_d: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            t_in, p_in, u_packed = res

            def _host_bwd(
                t_h: Any, p_h: Any, u_h: Any, gd_h: Any
            ) -> tuple[np.ndarray, np.ndarray]:
                crv = NurbsCurve(deg, _host_f64(p_h), knots_np, None)
                vjp = project_curve_distance_vjp(
                    crv, _host_f64(t_h), _unpack_f64(u_h), _host_f64(gd_h), squared=sq
                )
                return (
                    _cast_out(vjp.grad_targets, t_in.dtype),
                    _cast_out(vjp.grad_ctrlpts, p_in.dtype),
                )

            return _pure_callback(
                _host_bwd,
                (
                    jax.ShapeDtypeStruct((m, dim), t_in.dtype),
                    jax.ShapeDtypeStruct((n_ctrl, dim), p_in.dtype),
                ),
                t_in,
                p_in,
                u_packed,
                g_d,
            )

        _fn.defvjp(_fwd, _bwd)
        return _fn(targets, ctrlpts)

    @jax.custom_vjp
    def _fn_rat(t_in: jax.Array, p_in: jax.Array, w_in: jax.Array) -> jax.Array:
        def _host_fwd(t_h: Any, p_h: Any, w_h: Any) -> np.ndarray:
            return _run_proj(t_h, p_h, w_h)[0]

        return _pure_callback(
            _host_fwd, jax.ShapeDtypeStruct((m,), out_dtype), t_in, p_in, w_in
        )

    def _fwd_rat(
        t_in: jax.Array, p_in: jax.Array, w_in: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
        d_out, u_packed = _pure_callback(
            _run_proj,
            (
                jax.ShapeDtypeStruct((m,), out_dtype),
                jax.ShapeDtypeStruct((m, 2), jnp.uint32),
            ),
            t_in,
            p_in,
            w_in,
        )
        return d_out, (t_in, p_in, w_in, u_packed)

    def _bwd_rat(
        res: tuple[jax.Array, jax.Array, jax.Array, jax.Array], g_d: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        t_in, p_in, w_in, u_packed = res

        def _host_bwd(
            t_h: Any, p_h: Any, w_h: Any, u_h: Any, gd_h: Any
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            crv = NurbsCurve(deg, _host_f64(p_h), knots_np, _host_f64(w_h))
            vjp = project_curve_distance_vjp(
                crv, _host_f64(t_h), _unpack_f64(u_h), _host_f64(gd_h), squared=sq
            )
            assert vjp.grad_weights is not None
            return (
                _cast_out(vjp.grad_targets, t_in.dtype),
                _cast_out(vjp.grad_ctrlpts, p_in.dtype),
                _cast_out(vjp.grad_weights, w_in.dtype),
            )

        return _pure_callback(
            _host_bwd,
            (
                jax.ShapeDtypeStruct((m, dim), t_in.dtype),
                jax.ShapeDtypeStruct((n_ctrl, dim), p_in.dtype),
                jax.ShapeDtypeStruct((n_ctrl,), w_in.dtype),
            ),
            t_in,
            p_in,
            w_in,
            u_packed,
            g_d,
        )

    _fn_rat.defvjp(_fwd_rat, _bwd_rat)
    return _fn_rat(targets, ctrlpts, weights)


def project_surface_distance(
    targets: jax.Array,
    ctrlpts: jax.Array,
    knots_u: npt.ArrayLike,
    knots_v: npt.ArrayLike,
    degree_u: int,
    degree_v: int,
    weights: jax.Array | None = None,
    *,
    squared: bool = False,
    point_tol: float | None = None,
    cosine_tol: float = 1e-12,
    max_iter: int = 64,
) -> jax.Array:
    """Compute differentiable closest-point distances from ``targets`` to a surface (Tier 2).

    Backpropagates via the Envelope / Danskin theorem with Clarke zero subgradient
    handling when ``squared=False`` and :math:`d \\le 10^{-14} \\cdot \\text{scale}`.

    Parameters
    ----------
    targets : jax.Array, shape (N, dim)
        Query points.
    ctrlpts : jax.Array, shape (nu, nv, dim)
        Surface control net.
    knots_u : array_like of float
        U-direction knot vector (treated as fixed).
    knots_v : array_like of float
        V-direction knot vector (treated as fixed).
    degree_u : int
        Polynomial degree along U.
    degree_v : int
        Polynomial degree along V.
    weights : jax.Array, shape (nu, nv), optional
        Strictly positive rational weights.
    squared : bool, default=False
        If ``True``, return squared Euclidean distances :math:`d^2`.
    point_tol : float, optional
        Spatial convergence tolerance (``None`` uses scale-relative default).
    cosine_tol : float, default=1e-12
        Orthogonality cosine tolerance.
    max_iter : int, default=64
        Maximum Newton iterations.

    Returns
    -------
    jax.Array, shape (N,)
        Closest Euclidean (or squared) distances to the surface.
    """
    _require_ndim(targets, 2, "targets")
    _require_ndim(ctrlpts, 3, "ctrlpts")
    if weights is not None:
        _require_ndim(weights, 2, "weights")
    ku_np = _as_f64_1d(knots_u)
    kv_np = _as_f64_1d(knots_v)
    pu, pv = int(degree_u), int(degree_v)
    sq = bool(squared)
    p_tol = None if point_tol is None else float(point_tol)
    c_tol, m_iter = float(cosine_tol), int(max_iter)
    out_dtype = _promote_jax_dtype(targets, ctrlpts, weights)
    targets = _ensure_float_array(targets, out_dtype)
    ctrlpts = _ensure_float_array(ctrlpts, out_dtype)
    if weights is not None:
        weights = _ensure_float_array(weights, out_dtype)
    m, dim = targets.shape
    nu, nv = ctrlpts.shape[0], ctrlpts.shape[1]

    def _run_proj(
        t_h: Any, p_h: Any, w_h: Any | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        surf = NurbsSurface(
            pu, pv, _host_f64(p_h), ku_np, kv_np, _host_f64(w_h) if w_h is not None else None
        )
        proj = surf.project_points_batch(
            _host_f64(t_h), point_tol=p_tol, cosine_tol=c_tol, max_iter=m_iter
        )
        pu_np = np.ascontiguousarray(proj.params_u, dtype=np.float64)
        pv_np = np.ascontiguousarray(proj.params_v, dtype=np.float64)
        dists_np = np.ascontiguousarray(proj.distances, dtype=np.float64)
        d_out = dists_np * dists_np if sq else dists_np
        return _cast_out(d_out, out_dtype), _pack_f64(pu_np), _pack_f64(pv_np)

    if weights is None:

        @jax.custom_vjp
        def _fn(t_in: jax.Array, p_in: jax.Array) -> jax.Array:
            def _host_fwd(t_h: Any, p_h: Any) -> np.ndarray:
                return _run_proj(t_h, p_h, None)[0]

            return _pure_callback(
                _host_fwd, jax.ShapeDtypeStruct((m,), out_dtype), t_in, p_in
            )

        def _fwd(
            t_in: jax.Array, p_in: jax.Array
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
            d_out, u_packed, v_packed = _pure_callback(
                lambda t_h, p_h: _run_proj(t_h, p_h, None),
                (
                    jax.ShapeDtypeStruct((m,), out_dtype),
                    jax.ShapeDtypeStruct((m, 2), jnp.uint32),
                    jax.ShapeDtypeStruct((m, 2), jnp.uint32),
                ),
                t_in,
                p_in,
            )
            return d_out, (t_in, p_in, u_packed, v_packed)

        def _bwd(
            res: tuple[jax.Array, jax.Array, jax.Array, jax.Array], g_d: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            t_in, p_in, u_packed, v_packed = res

            def _host_bwd(
                t_h: Any, p_h: Any, u_h: Any, v_h: Any, gd_h: Any
            ) -> tuple[np.ndarray, np.ndarray]:
                surf = NurbsSurface(pu, pv, _host_f64(p_h), ku_np, kv_np, None)
                vjp = project_surface_distance_vjp(
                    surf,
                    _host_f64(t_h),
                    _unpack_f64(u_h),
                    _unpack_f64(v_h),
                    _host_f64(gd_h),
                    squared=sq,
                )
                return (
                    _cast_out(vjp.grad_targets, t_in.dtype),
                    _cast_out(vjp.grad_ctrlpts, p_in.dtype),
                )

            return _pure_callback(
                _host_bwd,
                (
                    jax.ShapeDtypeStruct((m, dim), t_in.dtype),
                    jax.ShapeDtypeStruct((nu, nv, dim), p_in.dtype),
                ),
                t_in,
                p_in,
                u_packed,
                v_packed,
                g_d,
            )

        _fn.defvjp(_fwd, _bwd)
        return _fn(targets, ctrlpts)

    @jax.custom_vjp
    def _fn_rat(t_in: jax.Array, p_in: jax.Array, w_in: jax.Array) -> jax.Array:
        def _host_fwd(t_h: Any, p_h: Any, w_h: Any) -> np.ndarray:
            return _run_proj(t_h, p_h, w_h)[0]

        return _pure_callback(
            _host_fwd, jax.ShapeDtypeStruct((m,), out_dtype), t_in, p_in, w_in
        )

    def _fwd_rat(
        t_in: jax.Array, p_in: jax.Array, w_in: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]:
        d_out, u_packed, v_packed = _pure_callback(
            _run_proj,
            (
                jax.ShapeDtypeStruct((m,), out_dtype),
                jax.ShapeDtypeStruct((m, 2), jnp.uint32),
                jax.ShapeDtypeStruct((m, 2), jnp.uint32),
            ),
            t_in,
            p_in,
            w_in,
        )
        return d_out, (t_in, p_in, w_in, u_packed, v_packed)

    def _bwd_rat(
        res: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array], g_d: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        t_in, p_in, w_in, u_packed, v_packed = res

        def _host_bwd(
            t_h: Any, p_h: Any, w_h: Any, u_h: Any, v_h: Any, gd_h: Any
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            surf = NurbsSurface(pu, pv, _host_f64(p_h), ku_np, kv_np, _host_f64(w_h))
            vjp = project_surface_distance_vjp(
                surf,
                _host_f64(t_h),
                _unpack_f64(u_h),
                _unpack_f64(v_h),
                _host_f64(gd_h),
                squared=sq,
            )
            assert vjp.grad_weights is not None
            return (
                _cast_out(vjp.grad_targets, t_in.dtype),
                _cast_out(vjp.grad_ctrlpts, p_in.dtype),
                _cast_out(vjp.grad_weights, w_in.dtype),
            )

        return _pure_callback(
            _host_bwd,
            (
                jax.ShapeDtypeStruct((m, dim), t_in.dtype),
                jax.ShapeDtypeStruct((nu, nv, dim), p_in.dtype),
                jax.ShapeDtypeStruct((nu, nv), w_in.dtype),
            ),
            t_in,
            p_in,
            w_in,
            u_packed,
            v_packed,
            g_d,
        )

    _fn_rat.defvjp(_fwd_rat, _bwd_rat)
    return _fn_rat(targets, ctrlpts, weights)


def project_curve(
    targets: jax.Array,
    ctrlpts: jax.Array,
    knots: npt.ArrayLike,
    degree: int,
    weights: jax.Array | None = None,
    *,
    squared_dist: bool = False,
    init_u: npt.ArrayLike | None = None,
    point_tol: float | None = None,
    cosine_tol: float = 1e-12,
    max_iter: int = 64,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Project ``targets`` onto a NURBS curve with full KKT-IFT gradients (Tier 2).

    Parameters
    ----------
    targets : jax.Array, shape (N, dim)
        Query points.
    ctrlpts : jax.Array, shape (n_ctrl, dim)
        Curve control points.
    knots : array_like of float
        Non-decreasing knot vector (treated as fixed).
    degree : int
        Curve degree :math:`p \\ge 1`.
    weights : jax.Array, shape (n_ctrl,), optional
        Strictly positive rational weights.
    squared_dist : bool, default=False
        If ``True``, the third output contains squared distances.
    init_u : array_like of float, shape (N,), optional
        Optional initial parameter guesses.
    point_tol : float, optional
        Spatial convergence tolerance (``None`` uses scale-relative default).
    cosine_tol : float, default=1e-12
        Orthogonality cosine tolerance.
    max_iter : int, default=64
        Maximum Newton iterations.

    Returns
    -------
    tuple[jax.Array, jax.Array, jax.Array]
        ``(u_star, foot_points, dists)`` with shapes ``(N,)``, ``(N, dim)``, and ``(N,)``.
    """
    _require_ndim(targets, 2, "targets")
    _require_ndim(ctrlpts, 2, "ctrlpts")
    if weights is not None:
        _require_ndim(weights, 1, "weights")
    knots_np = _as_f64_1d(knots)
    init_np = _as_f64_1d(init_u) if init_u is not None else None
    deg = int(degree)
    sq = bool(squared_dist)
    p_tol = None if point_tol is None else float(point_tol)
    c_tol, m_iter = float(cosine_tol), int(max_iter)
    out_dtype = _promote_jax_dtype(targets, ctrlpts, weights)
    targets = _ensure_float_array(targets, out_dtype)
    ctrlpts = _ensure_float_array(ctrlpts, out_dtype)
    if weights is not None:
        weights = _ensure_float_array(weights, out_dtype)
    m, dim = targets.shape
    n_ctrl = ctrlpts.shape[0]

    def _run_proj_with_res(
        t_h: Any, p_h: Any, w_h: Any | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        crv = NurbsCurve(deg, _host_f64(p_h), knots_np, _host_f64(w_h) if w_h is not None else None)
        proj = crv.project_points_batch(
            _host_f64(t_h), init_u=init_np, point_tol=p_tol, cosine_tol=c_tol, max_iter=m_iter
        )
        params_np = np.ascontiguousarray(proj.params, dtype=np.float64)
        points_np = np.ascontiguousarray(proj.points, dtype=np.float64)
        dists_np = np.ascontiguousarray(proj.distances, dtype=np.float64)
        d_out = dists_np * dists_np if sq else dists_np
        return (
            _cast_out(params_np, out_dtype),
            _cast_out(points_np, out_dtype),
            _cast_out(d_out, out_dtype),
            _pack_f64(params_np),
        )

    out_shapes = (
        jax.ShapeDtypeStruct((m,), out_dtype),
        jax.ShapeDtypeStruct((m, dim), out_dtype),
        jax.ShapeDtypeStruct((m,), out_dtype),
    )
    fwd_shapes = (*out_shapes, jax.ShapeDtypeStruct((m, 2), jnp.uint32))

    if weights is None:

        @jax.custom_vjp
        def _fn(t_in: jax.Array, p_in: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            return _pure_callback(
                lambda t_h, p_h: _run_proj_with_res(t_h, p_h, None)[:3], out_shapes, t_in, p_in
            )

        def _fwd(
            t_in: jax.Array, p_in: jax.Array
        ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
            u_s, pts, d_out, u_packed = _pure_callback(
                lambda t_h, p_h: _run_proj_with_res(t_h, p_h, None), fwd_shapes, t_in, p_in
            )
            return (u_s, pts, d_out), (t_in, p_in, u_packed)

        def _bwd(
            res: tuple[jax.Array, jax.Array, jax.Array],
            grads: tuple[jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array]:
            t_in, p_in, u_packed = res
            g_u, g_pts, g_d = grads

            def _host_bwd(
                t_h: Any, p_h: Any, u_h: Any, gu_h: Any, gp_h: Any, gd_h: Any
            ) -> tuple[np.ndarray, np.ndarray]:
                crv = NurbsCurve(deg, _host_f64(p_h), knots_np, None)
                vjp = project_curve_vjp(
                    crv,
                    _host_f64(t_h),
                    _unpack_f64(u_h),
                    grad_u=_host_f64(gu_h),
                    grad_points=_host_f64(gp_h),
                    grad_dist=_host_f64(gd_h),
                    squared_dist=sq,
                )
                return (
                    _cast_out(vjp.grad_targets, t_in.dtype),
                    _cast_out(vjp.grad_ctrlpts, p_in.dtype),
                )

            return _pure_callback(
                _host_bwd,
                (
                    jax.ShapeDtypeStruct((m, dim), t_in.dtype),
                    jax.ShapeDtypeStruct((n_ctrl, dim), p_in.dtype),
                ),
                t_in,
                p_in,
                u_packed,
                g_u,
                g_pts,
                g_d,
            )

        _fn.defvjp(_fwd, _bwd)
        return _fn(targets, ctrlpts)

    @jax.custom_vjp
    def _fn_rat(
        t_in: jax.Array, p_in: jax.Array, w_in: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return _pure_callback(
            lambda t_h, p_h, w_h: _run_proj_with_res(t_h, p_h, w_h)[:3],
            out_shapes,
            t_in,
            p_in,
            w_in,
        )

    def _fwd_rat(
        t_in: jax.Array, p_in: jax.Array, w_in: jax.Array
    ) -> tuple[
        tuple[jax.Array, jax.Array, jax.Array],
        tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ]:
        u_s, pts, d_out, u_packed = _pure_callback(
            _run_proj_with_res, fwd_shapes, t_in, p_in, w_in
        )
        return (u_s, pts, d_out), (t_in, p_in, w_in, u_packed)

    def _bwd_rat(
        res: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        grads: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        t_in, p_in, w_in, u_packed = res
        g_u, g_pts, g_d = grads

        def _host_bwd(
            t_h: Any, p_h: Any, w_h: Any, u_h: Any, gu_h: Any, gp_h: Any, gd_h: Any
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            crv = NurbsCurve(deg, _host_f64(p_h), knots_np, _host_f64(w_h))
            vjp = project_curve_vjp(
                crv,
                _host_f64(t_h),
                _unpack_f64(u_h),
                grad_u=_host_f64(gu_h),
                grad_points=_host_f64(gp_h),
                grad_dist=_host_f64(gd_h),
                squared_dist=sq,
            )
            assert vjp.grad_weights is not None
            return (
                _cast_out(vjp.grad_targets, t_in.dtype),
                _cast_out(vjp.grad_ctrlpts, p_in.dtype),
                _cast_out(vjp.grad_weights, w_in.dtype),
            )

        return _pure_callback(
            _host_bwd,
            (
                jax.ShapeDtypeStruct((m, dim), t_in.dtype),
                jax.ShapeDtypeStruct((n_ctrl, dim), p_in.dtype),
                jax.ShapeDtypeStruct((n_ctrl,), w_in.dtype),
            ),
            t_in,
            p_in,
            w_in,
            u_packed,
            g_u,
            g_pts,
            g_d,
        )

    _fn_rat.defvjp(_fwd_rat, _bwd_rat)
    return _fn_rat(targets, ctrlpts, weights)


def project_surface(
    targets: jax.Array,
    ctrlpts: jax.Array,
    knots_u: npt.ArrayLike,
    knots_v: npt.ArrayLike,
    degree_u: int,
    degree_v: int,
    weights: jax.Array | None = None,
    *,
    squared_dist: bool = False,
    point_tol: float | None = None,
    cosine_tol: float = 1e-12,
    max_iter: int = 64,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Project ``targets`` onto a NURBS surface with full KKT-IFT gradients (Tier 2).

    Parameters
    ----------
    targets : jax.Array, shape (N, dim)
        Query points.
    ctrlpts : jax.Array, shape (nu, nv, dim)
        Surface control net.
    knots_u : array_like of float
        U-direction knot vector (treated as fixed).
    knots_v : array_like of float
        V-direction knot vector (treated as fixed).
    degree_u : int
        Polynomial degree along U.
    degree_v : int
        Polynomial degree along V.
    weights : jax.Array, shape (nu, nv), optional
        Strictly positive rational weights.
    squared_dist : bool, default=False
        If ``True``, the fourth output contains squared distances.
    point_tol : float, optional
        Spatial convergence tolerance (``None`` uses scale-relative default).
    cosine_tol : float, default=1e-12
        Orthogonality cosine tolerance.
    max_iter : int, default=64
        Maximum Newton iterations.

    Returns
    -------
    tuple[jax.Array, jax.Array, jax.Array, jax.Array]
        ``(u_star, v_star, foot_points, dists)`` with shapes ``(N,)``, ``(N,)``,
        ``(N, dim)``, and ``(N,)``.
    """
    _require_ndim(targets, 2, "targets")
    _require_ndim(ctrlpts, 3, "ctrlpts")
    if weights is not None:
        _require_ndim(weights, 2, "weights")
    ku_np = _as_f64_1d(knots_u)
    kv_np = _as_f64_1d(knots_v)
    pu, pv = int(degree_u), int(degree_v)
    sq = bool(squared_dist)
    p_tol = None if point_tol is None else float(point_tol)
    c_tol, m_iter = float(cosine_tol), int(max_iter)
    out_dtype = _promote_jax_dtype(targets, ctrlpts, weights)
    targets = _ensure_float_array(targets, out_dtype)
    ctrlpts = _ensure_float_array(ctrlpts, out_dtype)
    if weights is not None:
        weights = _ensure_float_array(weights, out_dtype)
    m, dim = targets.shape
    nu, nv = ctrlpts.shape[0], ctrlpts.shape[1]

    def _run_proj_with_res(
        t_h: Any, p_h: Any, w_h: Any | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        surf = NurbsSurface(
            pu, pv, _host_f64(p_h), ku_np, kv_np, _host_f64(w_h) if w_h is not None else None
        )
        proj = surf.project_points_batch(
            _host_f64(t_h), point_tol=p_tol, cosine_tol=c_tol, max_iter=m_iter
        )
        pu_np = np.ascontiguousarray(proj.params_u, dtype=np.float64)
        pv_np = np.ascontiguousarray(proj.params_v, dtype=np.float64)
        pts_np = np.ascontiguousarray(proj.points, dtype=np.float64)
        dists_np = np.ascontiguousarray(proj.distances, dtype=np.float64)
        d_out = dists_np * dists_np if sq else dists_np
        return (
            _cast_out(pu_np, out_dtype),
            _cast_out(pv_np, out_dtype),
            _cast_out(pts_np, out_dtype),
            _cast_out(d_out, out_dtype),
            _pack_f64(pu_np),
            _pack_f64(pv_np),
        )

    out_shapes = (
        jax.ShapeDtypeStruct((m,), out_dtype),
        jax.ShapeDtypeStruct((m,), out_dtype),
        jax.ShapeDtypeStruct((m, dim), out_dtype),
        jax.ShapeDtypeStruct((m,), out_dtype),
    )
    fwd_shapes = (
        *out_shapes,
        jax.ShapeDtypeStruct((m, 2), jnp.uint32),
        jax.ShapeDtypeStruct((m, 2), jnp.uint32),
    )

    if weights is None:

        @jax.custom_vjp
        def _fn(
            t_in: jax.Array, p_in: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return _pure_callback(
                lambda t_h, p_h: _run_proj_with_res(t_h, p_h, None)[:4], out_shapes, t_in, p_in
            )

        def _fwd(
            t_in: jax.Array, p_in: jax.Array
        ) -> tuple[
            tuple[jax.Array, jax.Array, jax.Array, jax.Array],
            tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        ]:
            u_s, v_s, pts, d_out, u_packed, v_packed = _pure_callback(
                lambda t_h, p_h: _run_proj_with_res(t_h, p_h, None), fwd_shapes, t_in, p_in
            )
            return (u_s, v_s, pts, d_out), (t_in, p_in, u_packed, v_packed)

        def _bwd(
            res: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
            grads: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array]:
            t_in, p_in, u_packed, v_packed = res
            g_u, g_v, g_pts, g_d = grads

            def _host_bwd(
                t_h: Any, p_h: Any, u_h: Any, v_h: Any, gu_h: Any, gv_h: Any, gp_h: Any, gd_h: Any
            ) -> tuple[np.ndarray, np.ndarray]:
                surf = NurbsSurface(pu, pv, _host_f64(p_h), ku_np, kv_np, None)
                vjp = project_surface_vjp(
                    surf,
                    _host_f64(t_h),
                    _unpack_f64(u_h),
                    _unpack_f64(v_h),
                    grad_u=_host_f64(gu_h),
                    grad_v=_host_f64(gv_h),
                    grad_points=_host_f64(gp_h),
                    grad_dist=_host_f64(gd_h),
                    squared_dist=sq,
                )
                return (
                    _cast_out(vjp.grad_targets, t_in.dtype),
                    _cast_out(vjp.grad_ctrlpts, p_in.dtype),
                )

            return _pure_callback(
                _host_bwd,
                (
                    jax.ShapeDtypeStruct((m, dim), t_in.dtype),
                    jax.ShapeDtypeStruct((nu, nv, dim), p_in.dtype),
                ),
                t_in,
                p_in,
                u_packed,
                v_packed,
                g_u,
                g_v,
                g_pts,
                g_d,
            )

        _fn.defvjp(_fwd, _bwd)
        return _fn(targets, ctrlpts)

    @jax.custom_vjp
    def _fn_rat(
        t_in: jax.Array, p_in: jax.Array, w_in: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return _pure_callback(
            lambda t_h, p_h, w_h: _run_proj_with_res(t_h, p_h, w_h)[:4],
            out_shapes,
            t_in,
            p_in,
            w_in,
        )

    def _fwd_rat(
        t_in: jax.Array, p_in: jax.Array, w_in: jax.Array
    ) -> tuple[
        tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ]:
        u_s, v_s, pts, d_out, u_packed, v_packed = _pure_callback(
            _run_proj_with_res, fwd_shapes, t_in, p_in, w_in
        )
        return (u_s, v_s, pts, d_out), (t_in, p_in, w_in, u_packed, v_packed)

    def _bwd_rat(
        res: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        grads: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        t_in, p_in, w_in, u_packed, v_packed = res
        g_u, g_v, g_pts, g_d = grads

        def _host_bwd(
            t_h: Any,
            p_h: Any,
            w_h: Any,
            u_h: Any,
            v_h: Any,
            gu_h: Any,
            gv_h: Any,
            gp_h: Any,
            gd_h: Any,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            surf = NurbsSurface(pu, pv, _host_f64(p_h), ku_np, kv_np, _host_f64(w_h))
            vjp = project_surface_vjp(
                surf,
                _host_f64(t_h),
                _unpack_f64(u_h),
                _unpack_f64(v_h),
                grad_u=_host_f64(gu_h),
                grad_v=_host_f64(gv_h),
                grad_points=_host_f64(gp_h),
                grad_dist=_host_f64(gd_h),
                squared_dist=sq,
            )
            assert vjp.grad_weights is not None
            return (
                _cast_out(vjp.grad_targets, t_in.dtype),
                _cast_out(vjp.grad_ctrlpts, p_in.dtype),
                _cast_out(vjp.grad_weights, w_in.dtype),
            )

        return _pure_callback(
            _host_bwd,
            (
                jax.ShapeDtypeStruct((m, dim), t_in.dtype),
                jax.ShapeDtypeStruct((nu, nv, dim), p_in.dtype),
                jax.ShapeDtypeStruct((nu, nv), w_in.dtype),
            ),
            t_in,
            p_in,
            w_in,
            u_packed,
            v_packed,
            g_u,
            g_v,
            g_pts,
            g_d,
        )

    _fn_rat.defvjp(_fwd_rat, _bwd_rat)
    return _fn_rat(targets, ctrlpts, weights)


def fit_curve_lsq_with_plan(points: jax.Array, plan: CurveLsqDiffPlan) -> jax.Array:
    """Solve a differentiable linear B-spline curve LSQ fit using a prebuilt plan (Tier 2).

    Parameters
    ----------
    points : jax.Array, shape (num_points, dim)
        Target data points to fit.
    plan : rtgeomdl.CurveLsqDiffPlan
        Pre-factorized differentiable LSQ plan matching ``points.shape[0]``.

    Returns
    -------
    jax.Array, shape (plan.num_ctrlpts, dim)
        Fitted control points differentiable with respect to ``points``.
    """
    _require_ndim(points, 2, "points")
    m, dim = points.shape
    n_ctrl = plan.num_ctrlpts
    out_dtype = _promote_jax_dtype(points)
    points = _ensure_float_array(points, out_dtype)

    @jax.custom_vjp
    def _fn(pts_in: jax.Array) -> jax.Array:
        return _pure_callback(
            lambda p_h: _cast_out(plan.solve(_host_f64(p_h)), out_dtype),
            jax.ShapeDtypeStruct((n_ctrl, dim), out_dtype),
            pts_in,
        )

    def _fwd(pts_in: jax.Array) -> tuple[jax.Array, None]:
        return _fn(pts_in), None

    def _bwd(_res: None, g_p: jax.Array) -> tuple[jax.Array]:
        g_q = _pure_callback(
            lambda gp_h: _cast_out(plan.vjp(_host_f64(gp_h)), out_dtype),
            jax.ShapeDtypeStruct((m, dim), out_dtype),
            g_p,
        )
        return (g_q,)

    _fn.defvjp(_fwd, _bwd)
    return _fn(points)


def fit_surface_lsq_with_plan(grid: jax.Array, plan: SurfaceLsqDiffPlan) -> jax.Array:
    """Solve a differentiable linear B-spline surface LSQ fit using a prebuilt plan (Tier 2).

    Parameters
    ----------
    grid : jax.Array, shape (num_points_u, num_points_v, dim)
        Target 2D grid of data points.
    plan : rtgeomdl.SurfaceLsqDiffPlan
        Pre-factorized differentiable surface LSQ plan.

    Returns
    -------
    jax.Array, shape (plan.num_ctrlpts_u, plan.num_ctrlpts_v, dim)
        Fitted control net differentiable with respect to ``grid``.
    """
    _require_ndim(grid, 3, "grid")
    nu_pts, nv_pts, dim = grid.shape
    nu_c, nv_c = plan.num_ctrlpts_u, plan.num_ctrlpts_v
    out_dtype = _promote_jax_dtype(grid)
    grid = _ensure_float_array(grid, out_dtype)

    @jax.custom_vjp
    def _fn(grid_in: jax.Array) -> jax.Array:
        return _pure_callback(
            lambda g_h: _cast_out(plan.solve(_host_f64(g_h)), out_dtype),
            jax.ShapeDtypeStruct((nu_c, nv_c, dim), out_dtype),
            grid_in,
        )

    def _fwd(grid_in: jax.Array) -> tuple[jax.Array, None]:
        return _fn(grid_in), None

    def _bwd(_res: None, g_p: jax.Array) -> tuple[jax.Array]:
        g_q = _pure_callback(
            lambda gp_h: _cast_out(plan.vjp(_host_f64(gp_h)), out_dtype),
            jax.ShapeDtypeStruct((nu_pts, nv_pts, dim), out_dtype),
            g_p,
        )
        return (g_q,)

    _fn.defvjp(_fwd, _bwd)
    return _fn(grid)


def fit_curve_lsq(
    points: jax.Array,
    degree: int,
    num_ctrlpts: int,
    *,
    method: str = "chord",
    params: npt.ArrayLike | None = None,
    knots: npt.ArrayLike | None = None,
    point_weights: npt.ArrayLike | None = None,
    pin_endpoints: bool = True,
    smoothing_lambda: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fit a differentiable linear B-spline curve to ``points`` (Tier 2).

    Backpropagates exact sensitivities ``d(ctrlpts)/d(points)`` while treating
    ``knots`` and ``params`` as detached (zero-gradient) outputs.

    Parameters
    ----------
    points : jax.Array, shape (M, dim)
        Ordered sample points to fit.
    degree : int
        Target B-spline degree :math:`p \\ge 1`.
    num_ctrlpts : int
        Number of fitted control points (:math:`p < n \\le M`).
    method : {"chord", "centripetal", "uniform"}, default="chord"
        Parameterization strategy when ``params is None``.
    params : array_like of float, shape (M,), optional
        Custom data parameters.
    knots : array_like of float, optional
        Custom knot vector.
    point_weights : array_like of float, shape (M,), optional
        Optional positive per-point least-squares weights.
    pin_endpoints : bool, default=True
        If ``True``, pin endpoints exactly with endpoint cross-coupling in VJP.
    smoothing_lambda : float, default=0.0
        Second-difference fairness regularization weight :math:`\\lambda \\ge 0`.

    Returns
    -------
    tuple[jax.Array, jax.Array, jax.Array]
        ``(ctrlpts, knots, params)`` as JAX arrays (``knots`` and ``params``
        are detached in the backward pass).
    """
    _require_ndim(points, 2, "points")
    deg = int(degree)
    n_ctrl = int(num_ctrlpts)
    pin = bool(pin_endpoints)
    lam = float(smoothing_lambda)
    pw_np = _as_f64_1d(point_weights) if point_weights is not None else None
    p_np = _as_f64_1d(params) if params is not None else None
    k_np = _as_f64_1d(knots) if knots is not None else None
    out_dtype = _promote_jax_dtype(points)
    points = _ensure_float_array(points, out_dtype)

    if p_np is not None and k_np is not None:
        plan = CurveLsqDiffPlan(
            p_np,
            k_np,
            deg,
            n_ctrl,
            point_weights=pw_np,
            pin_endpoints=pin,
            smoothing_lambda=lam,
        )
        ctrlpts = fit_curve_lsq_with_plan(points, plan)
        return (
            ctrlpts,
            jnp.asarray(plan.knots, dtype=out_dtype),
            jnp.asarray(plan.params, dtype=out_dtype),
        )

    m, dim = points.shape
    n_knots = n_ctrl + deg + 1
    out_shapes = (
        jax.ShapeDtypeStruct((n_ctrl, dim), out_dtype),
        jax.ShapeDtypeStruct((n_knots,), out_dtype),
        jax.ShapeDtypeStruct((m,), out_dtype),
    )
    fwd_shapes = (
        *out_shapes,
        jax.ShapeDtypeStruct((n_knots, 2), jnp.uint32),
        jax.ShapeDtypeStruct((m, 2), jnp.uint32),
    )

    def _run_fit(
        pts_h: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        plan, crv = CurveLsqDiffPlan.from_points(
            _host_f64(pts_h),
            deg,
            n_ctrl,
            method=method,
            point_weights=pw_np,
            pin_endpoints=pin,
            smoothing_lambda=lam,
            custom_params=p_np,
            custom_knots=k_np,
        )
        k_f64 = np.asarray(plan.knots, dtype=np.float64)
        p_f64 = np.asarray(plan.params, dtype=np.float64)
        return (
            _cast_out(np.asarray(crv.ctrlpts, dtype=np.float64), out_dtype),
            _cast_out(k_f64, out_dtype),
            _cast_out(p_f64, out_dtype),
            _pack_f64(k_f64),
            _pack_f64(p_f64),
        )

    @jax.custom_vjp
    def _fn(pts_in: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        return _pure_callback(lambda pts_h: _run_fit(pts_h)[:3], out_shapes, pts_in)

    def _fwd(
        pts_in: jax.Array,
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
        ctrl, kv, pv, k_packed, p_packed = _pure_callback(_run_fit, fwd_shapes, pts_in)
        return (ctrl, kv, pv), (k_packed, p_packed)

    def _bwd(
        res: tuple[jax.Array, jax.Array], grads: tuple[jax.Array, jax.Array, jax.Array]
    ) -> tuple[jax.Array]:
        k_packed, p_packed = res
        g_ctrl, _g_knots, _g_params = grads

        def _host_bwd(k_h: Any, p_h: Any, gp_h: Any) -> np.ndarray:
            plan = CurveLsqDiffPlan(
                _unpack_f64(p_h),
                _unpack_f64(k_h),
                deg,
                n_ctrl,
                point_weights=pw_np,
                pin_endpoints=pin,
                smoothing_lambda=lam,
            )
            return _cast_out(plan.vjp(_host_f64(gp_h)), out_dtype)

        g_q = _pure_callback(
            _host_bwd, jax.ShapeDtypeStruct((m, dim), out_dtype), k_packed, p_packed, g_ctrl
        )
        return (g_q,)

    _fn.defvjp(_fwd, _bwd)
    return _fn(points)


def fit_surface_lsq(
    grid: jax.Array,
    degree_u: int,
    degree_v: int,
    num_ctrlpts_u: int,
    num_ctrlpts_v: int,
    *,
    method: str = "chord",
    params_u: npt.ArrayLike | None = None,
    params_v: npt.ArrayLike | None = None,
    knots_u: npt.ArrayLike | None = None,
    knots_v: npt.ArrayLike | None = None,
    pin_endpoints: bool = True,
    smoothing_lambda: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fit a differentiable separable B-spline surface to a 2D point ``grid`` (Tier 2).

    Parameters
    ----------
    grid : jax.Array, shape (Mu, Mv, dim)
        Target 2D grid of sample points.
    degree_u : int
        Surface degree along U.
    degree_v : int
        Surface degree along V.
    num_ctrlpts_u : int
        Number of control points along U.
    num_ctrlpts_v : int
        Number of control points along V.
    method : {"chord", "centripetal", "uniform"}, default="chord"
        Grid parameterization method when ``params_u`` / ``params_v`` are omitted.
    params_u : array_like of float, optional
        Custom U parameters.
    params_v : array_like of float, optional
        Custom V parameters.
    knots_u : array_like of float, optional
        Custom U knot vector.
    knots_v : array_like of float, optional
        Custom V knot vector.
    pin_endpoints : bool, default=True
        If ``True``, pin boundary control curves exactly.
    smoothing_lambda : float, default=0.0
        Second-difference fairness regularization weight :math:`\\lambda \\ge 0`.

    Returns
    -------
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
        ``(ctrlpts, knots_u, knots_v, params_u, params_v)`` as JAX arrays
        (knot and parameter arrays are detached in the backward pass).
    """
    _require_ndim(grid, 3, "grid")
    pu = int(degree_u)
    pv = int(degree_v)
    nu_c = int(num_ctrlpts_u)
    nv_c = int(num_ctrlpts_v)
    pin = bool(pin_endpoints)
    lam = float(smoothing_lambda)
    pu_np = _as_f64_1d(params_u) if params_u is not None else None
    pv_np = _as_f64_1d(params_v) if params_v is not None else None
    ku_np = _as_f64_1d(knots_u) if knots_u is not None else None
    kv_np = _as_f64_1d(knots_v) if knots_v is not None else None
    out_dtype = _promote_jax_dtype(grid)
    grid = _ensure_float_array(grid, out_dtype)

    if pu_np is not None and pv_np is not None and ku_np is not None and kv_np is not None:
        plan = SurfaceLsqDiffPlan(
            pu_np,
            pv_np,
            ku_np,
            kv_np,
            pu,
            pv,
            nu_c,
            nv_c,
            pin_endpoints=pin,
            smoothing_lambda=lam,
        )
        ctrlpts = fit_surface_lsq_with_plan(grid, plan)
        return (
            ctrlpts,
            jnp.asarray(plan.knots_u, dtype=out_dtype),
            jnp.asarray(plan.knots_v, dtype=out_dtype),
            jnp.asarray(plan.params_u, dtype=out_dtype),
            jnp.asarray(plan.params_v, dtype=out_dtype),
        )

    nu_pts, nv_pts, dim = grid.shape
    out_shapes = (
        jax.ShapeDtypeStruct((nu_c, nv_c, dim), out_dtype),
        jax.ShapeDtypeStruct((nu_c + pu + 1,), out_dtype),
        jax.ShapeDtypeStruct((nv_c + pv + 1,), out_dtype),
        jax.ShapeDtypeStruct((nu_pts,), out_dtype),
        jax.ShapeDtypeStruct((nv_pts,), out_dtype),
    )
    fwd_shapes = (
        *out_shapes,
        jax.ShapeDtypeStruct((nu_c + pu + 1, 2), jnp.uint32),
        jax.ShapeDtypeStruct((nv_c + pv + 1, 2), jnp.uint32),
        jax.ShapeDtypeStruct((nu_pts, 2), jnp.uint32),
        jax.ShapeDtypeStruct((nv_pts, 2), jnp.uint32),
    )

    def _run_fit(
        g_h: Any,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        plan, surf = SurfaceLsqDiffPlan.from_grid(
            _host_f64(g_h),
            pu,
            pv,
            nu_c,
            nv_c,
            method=method,
            pin_endpoints=pin,
            smoothing_lambda=lam,
            custom_params_u=pu_np,
            custom_params_v=pv_np,
            custom_knots_u=ku_np,
            custom_knots_v=kv_np,
        )
        ku_f64 = np.asarray(plan.knots_u, dtype=np.float64)
        kv_f64 = np.asarray(plan.knots_v, dtype=np.float64)
        pu_f64 = np.asarray(plan.params_u, dtype=np.float64)
        pv_f64 = np.asarray(plan.params_v, dtype=np.float64)
        return (
            _cast_out(np.asarray(surf.ctrlpts, dtype=np.float64), out_dtype),
            _cast_out(ku_f64, out_dtype),
            _cast_out(kv_f64, out_dtype),
            _cast_out(pu_f64, out_dtype),
            _cast_out(pv_f64, out_dtype),
            _pack_f64(ku_f64),
            _pack_f64(kv_f64),
            _pack_f64(pu_f64),
            _pack_f64(pv_f64),
        )

    @jax.custom_vjp
    def _fn(
        grid_in: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        return _pure_callback(lambda g_h: _run_fit(g_h)[:5], out_shapes, grid_in)

    def _fwd(
        grid_in: jax.Array,
    ) -> tuple[
        tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ]:
        ctrl, ku_o, kv_o, pu_o, pv_o, ku_pk, kv_pk, pu_pk, pv_pk = _pure_callback(
            _run_fit, fwd_shapes, grid_in
        )
        return (ctrl, ku_o, kv_o, pu_o, pv_o), (ku_pk, kv_pk, pu_pk, pv_pk)

    def _bwd(
        res: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        grads: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array]:
        ku_pk, kv_pk, pu_pk, pv_pk = res
        g_ctrl = grads[0]

        def _host_bwd(
            ku_h: Any, kv_h: Any, pu_h: Any, pv_h: Any, gp_h: Any
        ) -> np.ndarray:
            plan = SurfaceLsqDiffPlan(
                _unpack_f64(pu_h),
                _unpack_f64(pv_h),
                _unpack_f64(ku_h),
                _unpack_f64(kv_h),
                pu,
                pv,
                nu_c,
                nv_c,
                pin_endpoints=pin,
                smoothing_lambda=lam,
            )
            return _cast_out(plan.vjp(_host_f64(gp_h)), out_dtype)

        g_q = _pure_callback(
            _host_bwd,
            jax.ShapeDtypeStruct((nu_pts, nv_pts, dim), out_dtype),
            ku_pk,
            kv_pk,
            pu_pk,
            pv_pk,
            g_ctrl,
        )
        return (g_q,)

    _fn.defvjp(_fwd, _bwd)
    return _fn(grid)


__all__ = [
    "basis_matrix_jax_bcoo",
    "eval_curve",
    "eval_curve_ders",
    "eval_surface",
    "eval_surface_grid",
    "fit_curve_lsq",
    "fit_curve_lsq_with_plan",
    "fit_surface_lsq",
    "fit_surface_lsq_with_plan",
    "make_curve_eval_fn",
    "make_surface_eval_fn",
    "project_curve",
    "project_curve_distance",
    "project_surface",
    "project_surface_distance",
]
