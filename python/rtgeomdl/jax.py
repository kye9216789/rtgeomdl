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


def _validate_out_dtype_jax(out_dtype: Any) -> Any:
    if out_dtype is None:
        return None
    dt = jnp.dtype(out_dtype)
    if not jnp.issubdtype(dt, jnp.floating):
        raise TypeError(f"expected floating-point dtype for out_dtype, got {out_dtype!r}")
    return dt


def _ensure_float_array(arr: jax.Array, dtype: Any) -> jax.Array:
    if jnp.issubdtype(arr.dtype, jnp.floating):
        return arr
    return arr.astype(dtype)


def _require_min_ndim(arr: jax.Array, min_ndim: int, name: str) -> None:
    if arr.ndim < min_ndim:
        raise ValueError(f"expected `{name}` with ndim >= {min_ndim}, got shape {arr.shape}")


def _reduce_broadcast_grad(grad: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    if grad.shape == target_shape:
        return grad
    ndim_diff = grad.ndim - len(target_shape)
    axes: list[int] = list(range(ndim_diff))
    for i, dim_size in enumerate(target_shape):
        if dim_size == 1 and grad.shape[ndim_diff + i] != 1:
            axes.append(ndim_diff + i)
    out = grad.sum(axis=tuple(axes), keepdims=True) if axes else grad
    return np.ascontiguousarray(out.reshape(target_shape), dtype=np.float64)


def _broadcast_np_batch(
    p_shape: tuple[int, ...], w_shape: tuple[int, ...] | None, ctrl_nd: int
) -> tuple[tuple[int, ...], bool]:
    p_batch = p_shape[:-ctrl_nd]
    if w_shape is None:
        return p_batch, True
    w_batch = w_shape[: -(ctrl_nd - 1)]
    return np.broadcast_shapes(p_batch, w_batch), all(d == 1 for d in w_batch)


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
    dense = np.zeros((m, k1, n_ctrl), dtype=np.float64)
    for k in range(k1):
        dense[rows, k, col_idx_np] = basis_np[:, k, :]
    return np.ascontiguousarray(dense.reshape(m * k1, n_ctrl))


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
    out_dtype: Any = None,
) -> Callable[..., jax.Array]:
    validated_out = _validate_out_dtype_jax(out_dtype)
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
            return out.reshape(*batch, m_samples, k_order + 1, dim)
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
        ret_dtype = work_dtype if validated_out is None else validated_out
        acc_dtype = jnp.result_type(_accum_jax_dtype(work_dtype), _accum_jax_dtype(ret_dtype))
        ctrl_w = ctrlpts.astype(acc_dtype)
        if weights is None:
            return _contract(ctrl_w).astype(ret_dtype)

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
            return jnp.empty(shape, dtype=ret_dtype)
        homog = jnp.concatenate([ctrl_b * w_b, w_b], axis=-1)
        out_h = _contract(homog)
        if k_order == 0:
            return (out_h[..., :-1] / out_h[..., -1:]).astype(ret_dtype)
        return _leibniz_derivs_jax(out_h[..., :-1], out_h[..., -1], k_order).astype(ret_dtype)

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
    out_dtype: Any = None,
) -> Callable[..., jax.Array]:
    validated_out = _validate_out_dtype_jax(out_dtype)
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
        ret_dtype = work_dtype if validated_out is None else validated_out
        acc_dtype = jnp.result_type(_accum_jax_dtype(work_dtype), _accum_jax_dtype(ret_dtype))
        ctrl_w = ctrlpts.astype(acc_dtype)
        if weights is None:
            return _contract(ctrl_w).astype(ret_dtype)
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
            return jnp.empty(out_shape, dtype=ret_dtype)
        homog = jnp.concatenate([ctrl_b * w_b, w_b], axis=-1)
        out_h = _contract(homog)
        return (out_h[..., :-1] / out_h[..., -1:]).astype(ret_dtype)

    return eval_fn


def _validate_empty_curve_batch(
    u_s: np.ndarray,
    n_ctrl: int,
    dim: int,
    w_np: np.ndarray | None,
    shared_w: bool,
    knots_np: np.ndarray,
    deg: int,
    order: int | None = None,
) -> None:
    if u_s.ndim != 1:
        raise ValueError(f"expected 1D u, got shape {u_s.shape}")
    if order is not None and order < 0:
        raise ValueError(f"order must be non-negative, got {order}")
    w_check: np.ndarray | None = None
    if w_np is not None:
        if shared_w:
            w_check = np.ascontiguousarray(w_np.reshape(w_np.shape[-1]))
        else:
            w_check = np.ones((w_np.shape[-1],), dtype=np.float64)
    dummy = NurbsCurve(deg, np.zeros((n_ctrl, dim), dtype=np.float64), knots_np, w_check)
    if u_s.size > 0:
        u_min = float(knots_np[deg])
        u_max = float(knots_np[n_ctrl])
        if not np.all(np.isfinite(u_s)) or float(u_s.min()) < u_min or float(u_s.max()) > u_max:
            dummy.eval_batch(u_s)


def _validate_empty_surface_batch(
    u_s: np.ndarray,
    v_s: np.ndarray,
    nu: int,
    nv: int,
    dim: int,
    w_np: np.ndarray | None,
    shared_w: bool,
    ku_np: np.ndarray,
    kv_np: np.ndarray,
    pu: int,
    pv: int,
    is_grid: bool,
) -> None:
    if u_s.ndim != 1:
        raise ValueError(f"expected 1D u, got shape {u_s.shape}")
    if v_s.ndim != 1:
        raise ValueError(f"expected 1D v, got shape {v_s.shape}")
    if not is_grid and u_s.shape[0] != v_s.shape[0]:
        raise ValueError(f"expected len(u) == len(v), got {u_s.shape[0]} vs {v_s.shape[0]}")
    w_check: np.ndarray | None = None
    if w_np is not None:
        if shared_w:
            w_check = np.ascontiguousarray(w_np.reshape(w_np.shape[-2], w_np.shape[-1]))
        else:
            w_check = np.ones((w_np.shape[-2], w_np.shape[-1]), dtype=np.float64)
    dummy = NurbsSurface(pu, pv, np.zeros((nu, nv, dim), dtype=np.float64), ku_np, kv_np, w_check)
    u_min, u_max = float(ku_np[pu]), float(ku_np[nu])
    v_min, v_max = float(kv_np[pv]), float(kv_np[nv])
    bad_u = u_s.size > 0 and (
        not np.all(np.isfinite(u_s)) or float(u_s.min()) < u_min or float(u_s.max()) > u_max
    )
    bad_v = v_s.size > 0 and (
        not np.all(np.isfinite(v_s)) or float(v_s.min()) < v_min or float(v_s.max()) > v_max
    )
    if bad_u:
        dummy.eval_batch(u_s, np.full(u_s.shape, v_min, dtype=np.float64))
    if bad_v:
        dummy.eval_batch(np.full(v_s.shape, u_min, dtype=np.float64), v_s)


def _check_empty_curve_jax(
    u: jax.Array,
    n_ctrl: int,
    dim: int,
    weights: jax.Array | None,
    w_shape: tuple[int, ...] | None,
    shared_w: bool,
    knots_np: np.ndarray,
    deg: int,
    order: int | None = None,
) -> None:
    if order is not None and order < 0:
        raise ValueError(f"order must be non-negative, got {order}")
    w_struct = None if w_shape is None else np.ones((w_shape[-1],), dtype=np.float64)
    NurbsCurve(deg, np.zeros((n_ctrl, dim), dtype=np.float64), knots_np, w_struct)
    w_val = weights if (weights is not None and shared_w) else None
    u_traced = isinstance(u, jax.core.Tracer)
    w_traced = w_val is not None and isinstance(w_val, jax.core.Tracer)
    if not u_traced and not w_traced:
        u_s = _snap_params_to_domain(_host_f64(u), knots_np, deg, u.dtype)
        w_np = None if w_val is None else _host_f64(w_val)
        _validate_empty_curve_batch(u_s, n_ctrl, dim, w_np, True, knots_np, deg, order)
        return
    u_dtype = u.dtype
    if w_val is None:

        def _cb_u(u_h: Any) -> None:
            u_s = _snap_params_to_domain(_host_f64(u_h), knots_np, deg, u_dtype)
            _validate_empty_curve_batch(u_s, n_ctrl, dim, None, True, knots_np, deg, order)

        jax.debug.callback(_cb_u, jax.lax.stop_gradient(u))
    else:

        def _cb_uw(u_h: Any, w_h: Any) -> None:
            u_s = _snap_params_to_domain(_host_f64(u_h), knots_np, deg, u_dtype)
            _validate_empty_curve_batch(
                u_s, n_ctrl, dim, _host_f64(w_h), True, knots_np, deg, order
            )

        jax.debug.callback(_cb_uw, jax.lax.stop_gradient(u), jax.lax.stop_gradient(w_val))


def _check_empty_surface_jax(
    u: jax.Array,
    v: jax.Array,
    nu: int,
    nv: int,
    dim: int,
    weights: jax.Array | None,
    w_shape: tuple[int, ...] | None,
    shared_w: bool,
    ku_np: np.ndarray,
    kv_np: np.ndarray,
    pu: int,
    pv: int,
    is_grid: bool,
) -> None:
    if not is_grid and u.shape[0] != v.shape[0]:
        raise ValueError(f"expected len(u) == len(v), got {u.shape[0]} vs {v.shape[0]}")
    w_struct = None if w_shape is None else np.ones((w_shape[-2], w_shape[-1]), dtype=np.float64)
    NurbsSurface(pu, pv, np.zeros((nu, nv, dim), dtype=np.float64), ku_np, kv_np, w_struct)
    w_val = weights if (weights is not None and shared_w) else None
    u_traced = isinstance(u, jax.core.Tracer)
    v_traced = isinstance(v, jax.core.Tracer)
    w_traced = w_val is not None and isinstance(w_val, jax.core.Tracer)
    if not u_traced and not v_traced and not w_traced:
        u_s = _snap_params_to_domain(_host_f64(u), ku_np, pu, u.dtype)
        v_s = _snap_params_to_domain(_host_f64(v), kv_np, pv, v.dtype)
        w_np = None if w_val is None else _host_f64(w_val)
        _validate_empty_surface_batch(
            u_s, v_s, nu, nv, dim, w_np, True, ku_np, kv_np, pu, pv, is_grid
        )
        return
    u_dtype = u.dtype
    v_dtype = v.dtype
    if w_val is None:

        def _cb_uv(u_h: Any, v_h: Any) -> None:
            u_s = _snap_params_to_domain(_host_f64(u_h), ku_np, pu, u_dtype)
            v_s = _snap_params_to_domain(_host_f64(v_h), kv_np, pv, v_dtype)
            _validate_empty_surface_batch(
                u_s, v_s, nu, nv, dim, None, True, ku_np, kv_np, pu, pv, is_grid
            )

        jax.debug.callback(_cb_uv, jax.lax.stop_gradient(u), jax.lax.stop_gradient(v))
    else:

        def _cb_uvw(u_h: Any, v_h: Any, w_h: Any) -> None:
            u_s = _snap_params_to_domain(_host_f64(u_h), ku_np, pu, u_dtype)
            v_s = _snap_params_to_domain(_host_f64(v_h), kv_np, pv, v_dtype)
            _validate_empty_surface_batch(
                u_s, v_s, nu, nv, dim, _host_f64(w_h), True, ku_np, kv_np, pu, pv, is_grid
            )

        jax.debug.callback(
            _cb_uvw,
            jax.lax.stop_gradient(u),
            jax.lax.stop_gradient(v),
            jax.lax.stop_gradient(w_val),
        )


def _host_eval_curve(
    u_s: np.ndarray,
    p_np: np.ndarray,
    w_np: np.ndarray | None,
    knots_np: np.ndarray,
    deg: int,
    order: int | None,
    batch: tuple[int, ...],
    shared_w: bool,
) -> np.ndarray:
    m = u_s.shape[0]
    n_ctrl, dim = p_np.shape[-2], p_np.shape[-1]
    if not batch:
        crv = NurbsCurve(deg, p_np, knots_np, w_np)
        return crv.eval_batch(u_s) if order is None else crv.eval_ders_batch(u_s, order)
    b_size = math.prod(batch)
    if b_size == 0:
        _validate_empty_curve_batch(u_s, n_ctrl, dim, w_np, shared_w, knots_np, deg, order)
        tail = (m, dim) if order is None else (m, order + 1, dim)
        return np.empty((*batch, *tail), dtype=np.float64)
    p_b = np.broadcast_to(p_np, (*batch, n_ctrl, dim)).reshape(b_size, n_ctrl, dim)
    if shared_w:
        w_shared = None if w_np is None else np.ascontiguousarray(w_np.reshape(w_np.shape[-1]))
        p_pack = np.ascontiguousarray(p_b.transpose(1, 0, 2).reshape(n_ctrl, b_size * dim))
        crv = NurbsCurve(deg, p_pack, knots_np, w_shared)
        if order is None:
            raw = crv.eval_batch(u_s)
            return np.ascontiguousarray(
                raw.reshape(m, b_size, dim).transpose(1, 0, 2).reshape(*batch, m, dim)
            )
        k1 = order + 1
        raw = crv.eval_ders_batch(u_s, order)
        return np.ascontiguousarray(
            raw.reshape(m, k1, b_size, dim).transpose(2, 0, 1, 3).reshape(*batch, m, k1, dim)
        )
    assert w_np is not None
    w_b = np.broadcast_to(w_np, (*batch, n_ctrl)).reshape(b_size, n_ctrl)
    outs = []
    for bi in range(b_size):
        crv = NurbsCurve(deg, np.ascontiguousarray(p_b[bi]), knots_np, np.ascontiguousarray(w_b[bi]))
        outs.append(crv.eval_batch(u_s) if order is None else crv.eval_ders_batch(u_s, order))
    tail = (m, dim) if order is None else (m, order + 1, dim)
    return np.stack(outs, axis=0).reshape(*batch, *tail)


def _host_eval_curve_vjp(
    u_s: np.ndarray,
    p_np: np.ndarray,
    w_np: np.ndarray | None,
    g_np: np.ndarray,
    knots_np: np.ndarray,
    deg: int,
    order: int | None,
    batch: tuple[int, ...],
    shared_w: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    m = u_s.shape[0]
    p_shape = p_np.shape
    w_shape = None if w_np is None else w_np.shape
    n_ctrl, dim = p_shape[-2], p_shape[-1]
    if not batch:
        crv = NurbsCurve(deg, p_np, knots_np, w_np)
        vjp = (
            curve_eval_vjp(crv, u_s, g_np)
            if order is None
            else curve_eval_ders_vjp(crv, u_s, order, g_np)
        )
        return vjp.grad_u, vjp.grad_ctrlpts, vjp.grad_weights
    b_size = math.prod(batch)
    if b_size == 0:
        return (
            np.zeros_like(u_s),
            np.zeros(p_shape, dtype=np.float64),
            None if w_shape is None else np.zeros(w_shape, dtype=np.float64),
        )
    p_b = np.broadcast_to(p_np, (*batch, n_ctrl, dim)).reshape(b_size, n_ctrl, dim)
    if shared_w:
        w_shared = None if w_np is None else np.ascontiguousarray(w_np.reshape(w_np.shape[-1]))
        p_pack = np.ascontiguousarray(p_b.transpose(1, 0, 2).reshape(n_ctrl, b_size * dim))
        crv = NurbsCurve(deg, p_pack, knots_np, w_shared)
        if order is None:
            g_pack = np.ascontiguousarray(
                g_np.reshape(b_size, m, dim).transpose(1, 0, 2).reshape(m, b_size * dim)
            )
            vjp = curve_eval_vjp(crv, u_s, g_pack)
        else:
            k1 = order + 1
            g_pack = np.ascontiguousarray(
                g_np.reshape(b_size, m, k1, dim).transpose(1, 2, 0, 3).reshape(m, k1, b_size * dim)
            )
            vjp = curve_eval_ders_vjp(crv, u_s, order, g_pack)
        gp_full = (
            vjp.grad_ctrlpts.reshape(n_ctrl, b_size, dim)
            .transpose(1, 0, 2)
            .reshape(*batch, n_ctrl, dim)
        )
        gw_out = (
            None
            if vjp.grad_weights is None or w_shape is None
            else np.ascontiguousarray(vjp.grad_weights.reshape(w_shape), dtype=np.float64)
        )
        return vjp.grad_u, _reduce_broadcast_grad(gp_full, p_shape), gw_out
    assert w_np is not None and w_shape is not None
    w_b = np.broadcast_to(w_np, (*batch, n_ctrl)).reshape(b_size, n_ctrl)
    g_b = (
        g_np.reshape(b_size, m, dim)
        if order is None
        else g_np.reshape(b_size, m, order + 1, dim)
    )
    gu_acc = np.zeros_like(u_s)
    gp_list: list[np.ndarray] = []
    gw_list: list[np.ndarray] = []
    for bi in range(b_size):
        crv = NurbsCurve(deg, np.ascontiguousarray(p_b[bi]), knots_np, np.ascontiguousarray(w_b[bi]))
        vjp = (
            curve_eval_vjp(crv, u_s, np.ascontiguousarray(g_b[bi]))
            if order is None
            else curve_eval_ders_vjp(crv, u_s, order, np.ascontiguousarray(g_b[bi]))
        )
        gu_acc += vjp.grad_u
        gp_list.append(vjp.grad_ctrlpts)
        assert vjp.grad_weights is not None
        gw_list.append(vjp.grad_weights)
    gp_full = np.stack(gp_list, axis=0).reshape(*batch, n_ctrl, dim)
    gw_full = np.stack(gw_list, axis=0).reshape(*batch, n_ctrl)
    return (
        gu_acc,
        _reduce_broadcast_grad(gp_full, p_shape),
        _reduce_broadcast_grad(gw_full, w_shape),
    )


def _host_eval_surface(
    u_s: np.ndarray,
    v_s: np.ndarray,
    p_np: np.ndarray,
    w_np: np.ndarray | None,
    ku_np: np.ndarray,
    kv_np: np.ndarray,
    pu: int,
    pv: int,
    is_grid: bool,
    batch: tuple[int, ...],
    shared_w: bool,
) -> np.ndarray:
    mu, mv = u_s.shape[0], v_s.shape[0]
    nu, nv, dim = p_np.shape[-3], p_np.shape[-2], p_np.shape[-1]
    if not batch:
        surf = NurbsSurface(pu, pv, p_np, ku_np, kv_np, w_np)
        return surf.eval_grid(u_s, v_s) if is_grid else surf.eval_batch(u_s, v_s)
    b_size = math.prod(batch)
    if b_size == 0:
        _validate_empty_surface_batch(
            u_s, v_s, nu, nv, dim, w_np, shared_w, ku_np, kv_np, pu, pv, is_grid
        )
        tail = (mu, mv, dim) if is_grid else (mu, dim)
        return np.empty((*batch, *tail), dtype=np.float64)
    p_b = np.broadcast_to(p_np, (*batch, nu, nv, dim)).reshape(b_size, nu, nv, dim)
    if shared_w:
        w_shared = (
            None
            if w_np is None
            else np.ascontiguousarray(w_np.reshape(w_np.shape[-2], w_np.shape[-1]))
        )
        p_pack = np.ascontiguousarray(p_b.transpose(1, 2, 0, 3).reshape(nu, nv, b_size * dim))
        surf = NurbsSurface(pu, pv, p_pack, ku_np, kv_np, w_shared)
        if is_grid:
            raw = surf.eval_grid(u_s, v_s)
            return np.ascontiguousarray(
                raw.reshape(mu, mv, b_size, dim).transpose(2, 0, 1, 3).reshape(*batch, mu, mv, dim)
            )
        raw = surf.eval_batch(u_s, v_s)
        return np.ascontiguousarray(
            raw.reshape(mu, b_size, dim).transpose(1, 0, 2).reshape(*batch, mu, dim)
        )
    assert w_np is not None
    w_b = np.broadcast_to(w_np, (*batch, nu, nv)).reshape(b_size, nu, nv)
    outs = []
    for bi in range(b_size):
        s = NurbsSurface(
            pu, pv, np.ascontiguousarray(p_b[bi]), ku_np, kv_np, np.ascontiguousarray(w_b[bi])
        )
        outs.append(s.eval_grid(u_s, v_s) if is_grid else s.eval_batch(u_s, v_s))
    tail = (mu, mv, dim) if is_grid else (mu, dim)
    return np.stack(outs, axis=0).reshape(*batch, *tail)


def _host_eval_surface_vjp(
    u_s: np.ndarray,
    v_s: np.ndarray,
    p_np: np.ndarray,
    w_np: np.ndarray | None,
    g_np: np.ndarray,
    ku_np: np.ndarray,
    kv_np: np.ndarray,
    pu: int,
    pv: int,
    is_grid: bool,
    batch: tuple[int, ...],
    shared_w: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    mu, mv = u_s.shape[0], v_s.shape[0]
    p_shape = p_np.shape
    w_shape = None if w_np is None else w_np.shape
    nu, nv, dim = p_shape[-3], p_shape[-2], p_shape[-1]
    if not batch:
        surf = NurbsSurface(pu, pv, p_np, ku_np, kv_np, w_np)
        vjp = (
            surface_eval_grid_vjp(surf, u_s, v_s, g_np)
            if is_grid
            else surface_eval_vjp(surf, u_s, v_s, g_np)
        )
        return vjp.grad_u, vjp.grad_v, vjp.grad_ctrlpts, vjp.grad_weights
    b_size = math.prod(batch)
    if b_size == 0:
        return (
            np.zeros_like(u_s),
            np.zeros_like(v_s),
            np.zeros(p_shape, dtype=np.float64),
            None if w_shape is None else np.zeros(w_shape, dtype=np.float64),
        )
    p_b = np.broadcast_to(p_np, (*batch, nu, nv, dim)).reshape(b_size, nu, nv, dim)
    if shared_w:
        w_shared = (
            None
            if w_np is None
            else np.ascontiguousarray(w_np.reshape(w_np.shape[-2], w_np.shape[-1]))
        )
        p_pack = np.ascontiguousarray(p_b.transpose(1, 2, 0, 3).reshape(nu, nv, b_size * dim))
        surf = NurbsSurface(pu, pv, p_pack, ku_np, kv_np, w_shared)
        if is_grid:
            g_pack = np.ascontiguousarray(
                g_np.reshape(b_size, mu, mv, dim).transpose(1, 2, 0, 3).reshape(mu, mv, b_size * dim)
            )
            vjp = surface_eval_grid_vjp(surf, u_s, v_s, g_pack)
        else:
            g_pack = np.ascontiguousarray(
                g_np.reshape(b_size, mu, dim).transpose(1, 0, 2).reshape(mu, b_size * dim)
            )
            vjp = surface_eval_vjp(surf, u_s, v_s, g_pack)
        gp_full = (
            vjp.grad_ctrlpts.reshape(nu, nv, b_size, dim)
            .transpose(2, 0, 1, 3)
            .reshape(*batch, nu, nv, dim)
        )
        gw_out = (
            None
            if vjp.grad_weights is None or w_shape is None
            else np.ascontiguousarray(vjp.grad_weights.reshape(w_shape), dtype=np.float64)
        )
        return vjp.grad_u, vjp.grad_v, _reduce_broadcast_grad(gp_full, p_shape), gw_out
    assert w_np is not None and w_shape is not None
    w_b = np.broadcast_to(w_np, (*batch, nu, nv)).reshape(b_size, nu, nv)
    g_b = (
        g_np.reshape(b_size, mu, mv, dim)
        if is_grid
        else g_np.reshape(b_size, mu, dim)
    )
    gu_acc = np.zeros_like(u_s)
    gv_acc = np.zeros_like(v_s)
    gp_list: list[np.ndarray] = []
    gw_list: list[np.ndarray] = []
    for bi in range(b_size):
        s = NurbsSurface(
            pu, pv, np.ascontiguousarray(p_b[bi]), ku_np, kv_np, np.ascontiguousarray(w_b[bi])
        )
        vjp = (
            surface_eval_grid_vjp(s, u_s, v_s, np.ascontiguousarray(g_b[bi]))
            if is_grid
            else surface_eval_vjp(s, u_s, v_s, np.ascontiguousarray(g_b[bi]))
        )
        gu_acc += vjp.grad_u
        gv_acc += vjp.grad_v
        gp_list.append(vjp.grad_ctrlpts)
        assert vjp.grad_weights is not None
        gw_list.append(vjp.grad_weights)
    gp_full = np.stack(gp_list, axis=0).reshape(*batch, nu, nv, dim)
    gw_full = np.stack(gw_list, axis=0).reshape(*batch, nu, nv)
    return (
        gu_acc,
        gv_acc,
        _reduce_broadcast_grad(gp_full, p_shape),
        _reduce_broadcast_grad(gw_full, w_shape),
    )


def eval_curve(
    u: jax.Array,
    ctrlpts: jax.Array,
    knots: npt.ArrayLike,
    degree: int,
    weights: jax.Array | None = None,
) -> jax.Array:
    _require_ndim(u, 1, "u")
    _require_min_ndim(ctrlpts, 2, "ctrlpts")
    if weights is not None:
        _require_min_ndim(weights, 1, "weights")
    knots_np = _as_f64_1d(knots)
    deg = int(degree)
    out_dtype = _promote_jax_dtype(u, ctrlpts, weights)
    u = _ensure_float_array(u, out_dtype)
    ctrlpts = _ensure_float_array(ctrlpts, out_dtype)
    if weights is not None:
        weights = _ensure_float_array(weights, out_dtype)
    m = u.shape[0]
    p_shape = ctrlpts.shape
    w_shape = None if weights is None else weights.shape
    batch, shared_w = _broadcast_np_batch(p_shape, w_shape, 2)
    n_ctrl, dim = p_shape[-2], p_shape[-1]
    out_shape = (*batch, m, dim)
    if batch and math.prod(batch) == 0:
        _check_empty_curve_jax(u, n_ctrl, dim, weights, w_shape, shared_w, knots_np, deg)
        return jnp.empty(out_shape, dtype=out_dtype)

    if weights is None:

        @jax.custom_vjp
        def _fn(u_in: jax.Array, p_in: jax.Array) -> jax.Array:
            def _host_fwd(u_h: Any, p_h: Any) -> np.ndarray:
                u_s = _snap_params_to_domain(_host_f64(u_h), knots_np, deg, u_in.dtype)
                return _cast_out(
                    _host_eval_curve(u_s, _host_f64(p_h), None, knots_np, deg, None, batch, True),
                    out_dtype,
                )

            return _pure_callback(
                _host_fwd, jax.ShapeDtypeStruct(out_shape, out_dtype), u_in, p_in
            )

        def _fwd(u_in: jax.Array, p_in: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            return _fn(u_in, p_in), (u_in, p_in)

        def _bwd(
            res: tuple[jax.Array, jax.Array], g_out: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            u_in, p_in = res

            def _host_bwd(u_h: Any, p_h: Any, g_h: Any) -> tuple[np.ndarray, np.ndarray]:
                u_s = _snap_params_to_domain(_host_f64(u_h), knots_np, deg, u_in.dtype)
                gu, gp, _ = _host_eval_curve_vjp(
                    u_s, _host_f64(p_h), None, _host_f64(g_h), knots_np, deg, None, batch, True
                )
                return _cast_out(gu, u_in.dtype), _cast_out(gp, p_in.dtype)

            return _pure_callback(
                _host_bwd,
                (
                    jax.ShapeDtypeStruct((m,), u_in.dtype),
                    jax.ShapeDtypeStruct(p_shape, p_in.dtype),
                ),
                u_in,
                p_in,
                g_out,
            )

        _fn.defvjp(_fwd, _bwd)
        return _fn(u, ctrlpts)

    assert w_shape is not None

    @jax.custom_vjp
    def _fn_rat(u_in: jax.Array, p_in: jax.Array, w_in: jax.Array) -> jax.Array:
        def _host_fwd(u_h: Any, p_h: Any, w_h: Any) -> np.ndarray:
            u_s = _snap_params_to_domain(_host_f64(u_h), knots_np, deg, u_in.dtype)
            return _cast_out(
                _host_eval_curve(
                    u_s, _host_f64(p_h), _host_f64(w_h), knots_np, deg, None, batch, shared_w
                ),
                out_dtype,
            )

        return _pure_callback(
            _host_fwd, jax.ShapeDtypeStruct(out_shape, out_dtype), u_in, p_in, w_in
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
            u_s = _snap_params_to_domain(_host_f64(u_h), knots_np, deg, u_in.dtype)
            gu, gp, gw = _host_eval_curve_vjp(
                u_s,
                _host_f64(p_h),
                _host_f64(w_h),
                _host_f64(g_h),
                knots_np,
                deg,
                None,
                batch,
                shared_w,
            )
            assert gw is not None
            return (
                _cast_out(gu, u_in.dtype),
                _cast_out(gp, p_in.dtype),
                _cast_out(gw, w_in.dtype),
            )

        return _pure_callback(
            _host_bwd,
            (
                jax.ShapeDtypeStruct((m,), u_in.dtype),
                jax.ShapeDtypeStruct(p_shape, p_in.dtype),
                jax.ShapeDtypeStruct(w_shape, w_in.dtype),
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
    _require_ndim(u, 1, "u")
    _require_min_ndim(ctrlpts, 2, "ctrlpts")
    if weights is not None:
        _require_min_ndim(weights, 1, "weights")
    knots_np = _as_f64_1d(knots)
    deg = int(degree)
    k_order = int(order)
    out_dtype = _promote_jax_dtype(u, ctrlpts, weights)
    u = _ensure_float_array(u, out_dtype)
    ctrlpts = _ensure_float_array(ctrlpts, out_dtype)
    if weights is not None:
        weights = _ensure_float_array(weights, out_dtype)
    m = u.shape[0]
    p_shape = ctrlpts.shape
    w_shape = None if weights is None else weights.shape
    batch, shared_w = _broadcast_np_batch(p_shape, w_shape, 2)
    n_ctrl, dim = p_shape[-2], p_shape[-1]
    if k_order < 0:
        raise ValueError(f"order must be non-negative, got {k_order}")
    out_shape = (*batch, m, k_order + 1, dim)
    if batch and math.prod(batch) == 0:
        _check_empty_curve_jax(u, n_ctrl, dim, weights, w_shape, shared_w, knots_np, deg, k_order)
        return jnp.empty(out_shape, dtype=out_dtype)

    if weights is None:

        @jax.custom_vjp
        def _fn(u_in: jax.Array, p_in: jax.Array) -> jax.Array:
            def _host_fwd(u_h: Any, p_h: Any) -> np.ndarray:
                u_s = _snap_params_to_domain(_host_f64(u_h), knots_np, deg, u_in.dtype)
                return _cast_out(
                    _host_eval_curve(u_s, _host_f64(p_h), None, knots_np, deg, k_order, batch, True),
                    out_dtype,
                )

            return _pure_callback(
                _host_fwd, jax.ShapeDtypeStruct(out_shape, out_dtype), u_in, p_in
            )

        def _fwd(u_in: jax.Array, p_in: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            return _fn(u_in, p_in), (u_in, p_in)

        def _bwd(
            res: tuple[jax.Array, jax.Array], g_out: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            u_in, p_in = res

            def _host_bwd(u_h: Any, p_h: Any, g_h: Any) -> tuple[np.ndarray, np.ndarray]:
                u_s = _snap_params_to_domain(_host_f64(u_h), knots_np, deg, u_in.dtype)
                gu, gp, _ = _host_eval_curve_vjp(
                    u_s, _host_f64(p_h), None, _host_f64(g_h), knots_np, deg, k_order, batch, True
                )
                return _cast_out(gu, u_in.dtype), _cast_out(gp, p_in.dtype)

            return _pure_callback(
                _host_bwd,
                (
                    jax.ShapeDtypeStruct((m,), u_in.dtype),
                    jax.ShapeDtypeStruct(p_shape, p_in.dtype),
                ),
                u_in,
                p_in,
                g_out,
            )

        _fn.defvjp(_fwd, _bwd)
        return _fn(u, ctrlpts)

    assert w_shape is not None

    @jax.custom_vjp
    def _fn_rat(u_in: jax.Array, p_in: jax.Array, w_in: jax.Array) -> jax.Array:
        def _host_fwd(u_h: Any, p_h: Any, w_h: Any) -> np.ndarray:
            u_s = _snap_params_to_domain(_host_f64(u_h), knots_np, deg, u_in.dtype)
            return _cast_out(
                _host_eval_curve(
                    u_s, _host_f64(p_h), _host_f64(w_h), knots_np, deg, k_order, batch, shared_w
                ),
                out_dtype,
            )

        return _pure_callback(
            _host_fwd, jax.ShapeDtypeStruct(out_shape, out_dtype), u_in, p_in, w_in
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
            u_s = _snap_params_to_domain(_host_f64(u_h), knots_np, deg, u_in.dtype)
            gu, gp, gw = _host_eval_curve_vjp(
                u_s,
                _host_f64(p_h),
                _host_f64(w_h),
                _host_f64(g_h),
                knots_np,
                deg,
                k_order,
                batch,
                shared_w,
            )
            assert gw is not None
            return (
                _cast_out(gu, u_in.dtype),
                _cast_out(gp, p_in.dtype),
                _cast_out(gw, w_in.dtype),
            )

        return _pure_callback(
            _host_bwd,
            (
                jax.ShapeDtypeStruct((m,), u_in.dtype),
                jax.ShapeDtypeStruct(p_shape, p_in.dtype),
                jax.ShapeDtypeStruct(w_shape, w_in.dtype),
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
    _require_ndim(u, 1, "u")
    _require_ndim(v, 1, "v")
    _require_min_ndim(ctrlpts, 3, "ctrlpts")
    if weights is not None:
        _require_min_ndim(weights, 2, "weights")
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
    p_shape = ctrlpts.shape
    w_shape = None if weights is None else weights.shape
    batch, shared_w = _broadcast_np_batch(p_shape, w_shape, 3)
    nu, nv, dim = p_shape[-3], p_shape[-2], p_shape[-1]
    out_shape = (*batch, m, dim)
    if batch and math.prod(batch) == 0:
        _check_empty_surface_jax(
            u, v, nu, nv, dim, weights, w_shape, shared_w, ku_np, kv_np, pu, pv, False
        )
        return jnp.empty(out_shape, dtype=out_dtype)

    if weights is None:

        @jax.custom_vjp
        def _fn(u_in: jax.Array, v_in: jax.Array, p_in: jax.Array) -> jax.Array:
            def _host_fwd(u_h: Any, v_h: Any, p_h: Any) -> np.ndarray:
                u_s = _snap_params_to_domain(_host_f64(u_h), ku_np, pu, u_in.dtype)
                v_s = _snap_params_to_domain(_host_f64(v_h), kv_np, pv, v_in.dtype)
                return _cast_out(
                    _host_eval_surface(
                        u_s, v_s, _host_f64(p_h), None, ku_np, kv_np, pu, pv, False, batch, True
                    ),
                    out_dtype,
                )

            return _pure_callback(
                _host_fwd, jax.ShapeDtypeStruct(out_shape, out_dtype), u_in, v_in, p_in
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
                u_s = _snap_params_to_domain(_host_f64(u_h), ku_np, pu, u_in.dtype)
                v_s = _snap_params_to_domain(_host_f64(v_h), kv_np, pv, v_in.dtype)
                gu, gv, gp, _ = _host_eval_surface_vjp(
                    u_s,
                    v_s,
                    _host_f64(p_h),
                    None,
                    _host_f64(g_h),
                    ku_np,
                    kv_np,
                    pu,
                    pv,
                    False,
                    batch,
                    True,
                )
                return (
                    _cast_out(gu, u_in.dtype),
                    _cast_out(gv, v_in.dtype),
                    _cast_out(gp, p_in.dtype),
                )

            return _pure_callback(
                _host_bwd,
                (
                    jax.ShapeDtypeStruct((m,), u_in.dtype),
                    jax.ShapeDtypeStruct((m,), v_in.dtype),
                    jax.ShapeDtypeStruct(p_shape, p_in.dtype),
                ),
                u_in,
                v_in,
                p_in,
                g_out,
            )

        _fn.defvjp(_fwd, _bwd)
        return _fn(u, v, ctrlpts)

    assert w_shape is not None

    @jax.custom_vjp
    def _fn_rat(
        u_in: jax.Array, v_in: jax.Array, p_in: jax.Array, w_in: jax.Array
    ) -> jax.Array:
        def _host_fwd(u_h: Any, v_h: Any, p_h: Any, w_h: Any) -> np.ndarray:
            u_s = _snap_params_to_domain(_host_f64(u_h), ku_np, pu, u_in.dtype)
            v_s = _snap_params_to_domain(_host_f64(v_h), kv_np, pv, v_in.dtype)
            return _cast_out(
                _host_eval_surface(
                    u_s,
                    v_s,
                    _host_f64(p_h),
                    _host_f64(w_h),
                    ku_np,
                    kv_np,
                    pu,
                    pv,
                    False,
                    batch,
                    shared_w,
                ),
                out_dtype,
            )

        return _pure_callback(
            _host_fwd, jax.ShapeDtypeStruct(out_shape, out_dtype), u_in, v_in, p_in, w_in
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
            u_s = _snap_params_to_domain(_host_f64(u_h), ku_np, pu, u_in.dtype)
            v_s = _snap_params_to_domain(_host_f64(v_h), kv_np, pv, v_in.dtype)
            gu, gv, gp, gw = _host_eval_surface_vjp(
                u_s,
                v_s,
                _host_f64(p_h),
                _host_f64(w_h),
                _host_f64(g_h),
                ku_np,
                kv_np,
                pu,
                pv,
                False,
                batch,
                shared_w,
            )
            assert gw is not None
            return (
                _cast_out(gu, u_in.dtype),
                _cast_out(gv, v_in.dtype),
                _cast_out(gp, p_in.dtype),
                _cast_out(gw, w_in.dtype),
            )

        return _pure_callback(
            _host_bwd,
            (
                jax.ShapeDtypeStruct((m,), u_in.dtype),
                jax.ShapeDtypeStruct((m,), v_in.dtype),
                jax.ShapeDtypeStruct(p_shape, p_in.dtype),
                jax.ShapeDtypeStruct(w_shape, w_in.dtype),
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
    _require_ndim(us, 1, "us")
    _require_ndim(vs, 1, "vs")
    _require_min_ndim(ctrlpts, 3, "ctrlpts")
    if weights is not None:
        _require_min_ndim(weights, 2, "weights")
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
    p_shape = ctrlpts.shape
    w_shape = None if weights is None else weights.shape
    batch, shared_w = _broadcast_np_batch(p_shape, w_shape, 3)
    nu, nv, dim = p_shape[-3], p_shape[-2], p_shape[-1]
    out_shape = (*batch, mu, mv, dim)
    if batch and math.prod(batch) == 0:
        _check_empty_surface_jax(
            us, vs, nu, nv, dim, weights, w_shape, shared_w, ku_np, kv_np, pu, pv, True
        )
        return jnp.empty(out_shape, dtype=out_dtype)

    if weights is None:

        @jax.custom_vjp
        def _fn(u_in: jax.Array, v_in: jax.Array, p_in: jax.Array) -> jax.Array:
            def _host_fwd(u_h: Any, v_h: Any, p_h: Any) -> np.ndarray:
                u_s = _snap_params_to_domain(_host_f64(u_h), ku_np, pu, u_in.dtype)
                v_s = _snap_params_to_domain(_host_f64(v_h), kv_np, pv, v_in.dtype)
                return _cast_out(
                    _host_eval_surface(
                        u_s, v_s, _host_f64(p_h), None, ku_np, kv_np, pu, pv, True, batch, True
                    ),
                    out_dtype,
                )

            return _pure_callback(
                _host_fwd, jax.ShapeDtypeStruct(out_shape, out_dtype), u_in, v_in, p_in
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
                u_s = _snap_params_to_domain(_host_f64(u_h), ku_np, pu, u_in.dtype)
                v_s = _snap_params_to_domain(_host_f64(v_h), kv_np, pv, v_in.dtype)
                gu, gv, gp, _ = _host_eval_surface_vjp(
                    u_s,
                    v_s,
                    _host_f64(p_h),
                    None,
                    _host_f64(g_h),
                    ku_np,
                    kv_np,
                    pu,
                    pv,
                    True,
                    batch,
                    True,
                )
                return (
                    _cast_out(gu, u_in.dtype),
                    _cast_out(gv, v_in.dtype),
                    _cast_out(gp, p_in.dtype),
                )

            return _pure_callback(
                _host_bwd,
                (
                    jax.ShapeDtypeStruct((mu,), u_in.dtype),
                    jax.ShapeDtypeStruct((mv,), v_in.dtype),
                    jax.ShapeDtypeStruct(p_shape, p_in.dtype),
                ),
                u_in,
                v_in,
                p_in,
                g_out,
            )

        _fn.defvjp(_fwd, _bwd)
        return _fn(us, vs, ctrlpts)

    assert w_shape is not None

    @jax.custom_vjp
    def _fn_rat(
        u_in: jax.Array, v_in: jax.Array, p_in: jax.Array, w_in: jax.Array
    ) -> jax.Array:
        def _host_fwd(u_h: Any, v_h: Any, p_h: Any, w_h: Any) -> np.ndarray:
            u_s = _snap_params_to_domain(_host_f64(u_h), ku_np, pu, u_in.dtype)
            v_s = _snap_params_to_domain(_host_f64(v_h), kv_np, pv, v_in.dtype)
            return _cast_out(
                _host_eval_surface(
                    u_s,
                    v_s,
                    _host_f64(p_h),
                    _host_f64(w_h),
                    ku_np,
                    kv_np,
                    pu,
                    pv,
                    True,
                    batch,
                    shared_w,
                ),
                out_dtype,
            )

        return _pure_callback(
            _host_fwd, jax.ShapeDtypeStruct(out_shape, out_dtype), u_in, v_in, p_in, w_in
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
            u_s = _snap_params_to_domain(_host_f64(u_h), ku_np, pu, u_in.dtype)
            v_s = _snap_params_to_domain(_host_f64(v_h), kv_np, pv, v_in.dtype)
            gu, gv, gp, gw = _host_eval_surface_vjp(
                u_s,
                v_s,
                _host_f64(p_h),
                _host_f64(w_h),
                _host_f64(g_h),
                ku_np,
                kv_np,
                pu,
                pv,
                True,
                batch,
                shared_w,
            )
            assert gw is not None
            return (
                _cast_out(gu, u_in.dtype),
                _cast_out(gv, v_in.dtype),
                _cast_out(gp, p_in.dtype),
                _cast_out(gw, w_in.dtype),
            )

        return _pure_callback(
            _host_bwd,
            (
                jax.ShapeDtypeStruct((mu,), u_in.dtype),
                jax.ShapeDtypeStruct((mv,), v_in.dtype),
                jax.ShapeDtypeStruct(p_shape, p_in.dtype),
                jax.ShapeDtypeStruct(w_shape, w_in.dtype),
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
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
        ctrl, kv, pv, k_packed, p_packed = _pure_callback(_run_fit, fwd_shapes, pts_in)
        return (ctrl, kv, pv), (pts_in, k_packed, p_packed)

    def _bwd(
        res: tuple[jax.Array, jax.Array, jax.Array], grads: tuple[jax.Array, jax.Array, jax.Array]
    ) -> tuple[jax.Array]:
        pts_in, k_packed, p_packed = res
        g_ctrl, g_knots, g_params = grads

        def _host_bwd(
            pts_h: Any, k_h: Any, p_h: Any, gp_h: Any, gk_h: Any, gu_h: Any
        ) -> np.ndarray:
            plan = CurveLsqDiffPlan(
                _unpack_f64(p_h),
                _unpack_f64(k_h),
                deg,
                n_ctrl,
                point_weights=pw_np,
                pin_endpoints=pin,
                smoothing_lambda=lam,
            )
            return _cast_out(
                plan._vjp_full(
                    _host_f64(pts_h),
                    _host_f64(gp_h),
                    method=method,
                    custom_params=p_np is not None,
                    custom_knots=k_np is not None,
                    grad_params=_host_f64(gu_h),
                    grad_knots=_host_f64(gk_h),
                ),
                out_dtype,
            )

        g_q = _pure_callback(
            _host_bwd,
            jax.ShapeDtypeStruct((m, dim), out_dtype),
            pts_in,
            k_packed,
            p_packed,
            g_ctrl,
            g_knots,
            g_params,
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
        tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ]:
        ctrl, ku_o, kv_o, pu_o, pv_o, ku_pk, kv_pk, pu_pk, pv_pk = _pure_callback(
            _run_fit, fwd_shapes, grid_in
        )
        return (ctrl, ku_o, kv_o, pu_o, pv_o), (grid_in, ku_pk, kv_pk, pu_pk, pv_pk)

    def _bwd(
        res: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        grads: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array]:
        grid_in, ku_pk, kv_pk, pu_pk, pv_pk = res
        g_ctrl, g_ku, g_kv, g_pu, g_pv = grads

        def _host_bwd(
            grid_h: Any,
            ku_h: Any,
            kv_h: Any,
            pu_h: Any,
            pv_h: Any,
            gp_h: Any,
            gku_h: Any,
            gkv_h: Any,
            gpu_h: Any,
            gpv_h: Any,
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
            return _cast_out(
                plan._vjp_full(
                    _host_f64(grid_h),
                    _host_f64(gp_h),
                    method=method,
                    custom_params_u=pu_np is not None,
                    custom_params_v=pv_np is not None,
                    custom_knots_u=ku_np is not None,
                    custom_knots_v=kv_np is not None,
                    grad_params_u=_host_f64(gpu_h),
                    grad_params_v=_host_f64(gpv_h),
                    grad_knots_u=_host_f64(gku_h),
                    grad_knots_v=_host_f64(gkv_h),
                ),
                out_dtype,
            )

        g_q = _pure_callback(
            _host_bwd,
            jax.ShapeDtypeStruct((nu_pts, nv_pts, dim), out_dtype),
            grid_in,
            ku_pk,
            kv_pk,
            pu_pk,
            pv_pk,
            g_ctrl,
            g_ku,
            g_kv,
            g_pu,
            g_pv,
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
