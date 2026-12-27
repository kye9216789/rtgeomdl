from __future__ import annotations

from functools import lru_cache
import inspect
from typing import Any, Callable

import jax
from jax.custom_batching import custom_vmap
import jax.numpy as jnp
from jax.experimental import sparse as jsparse
import numpy as np
import numpy.typing as npt

from rtgeomdl._core import NurbsCurve, NurbsError, NurbsSurface, basis_matrix_csr
from rtgeomdl._diff_common import (
    extract_banded_basis as _extract_banded_basis_np,
    snap_params_to_domain as _snap_params_to_domain_np,
    validate_empty_curve_batch as _validate_empty_curve_batch,
    validate_empty_project_curve as _validate_empty_project_curve,
    validate_empty_project_surface as _validate_empty_project_surface,
    validate_empty_surface_batch as _validate_empty_surface_batch,
    validate_finite_f64 as _validate_finite_f64,
    validate_positive_weights_f64 as _validate_positive_weights_f64,
)
from rtgeomdl.interop import hodograph_matrix as _interop_hodograph_matrix


_HAS_VMAP_METHOD = "vmap_method" in inspect.signature(jax.pure_callback).parameters


def _has_local_cpu() -> bool:
    try:
        return bool(jax.local_devices(backend="cpu"))
    except RuntimeError:
        return False


def _require_local_cpu() -> None:
    if not _has_local_cpu():
        raise RuntimeError(
            "This host callback requires a local JAX CPU device. "
            "Set JAX_PLATFORMS=cuda,cpu before importing JAX."
        )


def _pure_callback(callback: Callable[..., Any], result_shape_dtypes: Any, *args: Any) -> Any:
    _require_local_cpu()
    if _HAS_VMAP_METHOD:
        return jax.pure_callback(callback, result_shape_dtypes, *args, vmap_method="sequential")
    return jax.pure_callback(callback, result_shape_dtypes, *args)


def _as_f64_1d(values: npt.ArrayLike) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(values, dtype=np.float64)).reshape(-1)


def _as_f64_nd(values: npt.ArrayLike, name: str) -> np.ndarray:
    raw = np.asarray(values)
    if np.issubdtype(raw.dtype, np.complexfloating) or raw.dtype == np.bool_:
        raise TypeError(f"expected real numeric dtype for `{name}`, got {raw.dtype}")
    if raw.ndim < 1:
        raise ValueError(f"expected `{name}` with ndim >= 1, got shape {raw.shape}")
    return np.ascontiguousarray(raw, dtype=np.float64)


def _unwrap_ad_tracer(val: Any) -> Any:
    return jax.lax.stop_gradient(val) if isinstance(val, jax.core.Tracer) else val


def _batch_trace_ids(val: Any) -> set[int]:
    ids: set[int] = set()
    cur = val
    while isinstance(cur, jax.core.Tracer):
        if type(cur).__name__ != "BatchTracer":
            break
        tr = getattr(cur, "_trace", None)
        if tr is not None:
            ids.add(id(tr))
        if not hasattr(cur, "val"):
            break
        cur = _unwrap_ad_tracer(cur.val)
    return ids


def _has_empty_batch_tracer(val: Any) -> bool:
    cur = val
    while isinstance(cur, jax.core.Tracer):
        if type(cur).__name__ != "BatchTracer":
            break
        bdim = getattr(cur, "batch_dim", None)
        if bdim is not None and cur.val.shape[bdim] == 0:
            return True
        if not hasattr(cur, "val"):
            break
        cur = _unwrap_ad_tracer(cur.val)
    return False


def _is_dynamic_tracer(val: Any) -> bool:
    return isinstance(val, jax.core.Tracer) and type(val).__name__ != "BatchTracer"


def _emit_project_array_check(arr: jax.Array, kind: str) -> None:
    _require_local_cpu()
    if kind == "weights":
        jax.debug.callback(lambda x: _validate_positive_weights_f64(_host_f64(x)), arr)
    else:
        jax.debug.callback(lambda x: _validate_finite_f64(_host_f64(x), kind), arr)


def _check_concrete_array_host(arr: jax.Array, kind: str) -> None:
    if kind == "weights":
        _validate_positive_weights_f64(_host_f64(arr))
    else:
        _validate_finite_f64(_host_f64(arr), kind)


@lru_cache(maxsize=16)
def _empty_vmap_guard(kinds: tuple[str, ...]) -> Callable[..., jax.Array]:
    @custom_vmap
    def _guard(*xs: jax.Array) -> jax.Array:
        return jnp.bool_(True)

    @_guard.def_vmap
    def _guard_vmap(axis_size: int, in_batched: Any, *xs: jax.Array) -> tuple[jax.Array, bool]:
        if axis_size == 0:
            for x, batched, kind in zip(xs, in_batched, kinds):
                if not batched:
                    if isinstance(x, jax.core.Tracer):
                        _emit_project_array_check(x, kind)
                    else:
                        _check_concrete_array_host(x, kind)
        return _guard(*xs), False

    return _guard


def _check_device_project_args_jax(
    entries: tuple[tuple[jax.Array | None, str], ...],
) -> None:
    present = [(val, kind) for val, kind in entries if val is not None]
    traced: list[tuple[jax.Array, str]] = []
    concrete: list[tuple[jax.Array, str]] = []
    for val, kind in present:
        unwrapped = _unwrap_ad_tracer(val)
        if unwrapped.size == 0:
            continue
        if isinstance(unwrapped, jax.core.Tracer):
            traced.append((unwrapped, kind))
        else:
            concrete.append((unwrapped, kind))
    # Nonempty JAX weights are checked by the device kernel. Reading even a
    # single validity bit here would synchronize every eager rational vmap.
    empty_bt = any(_has_empty_batch_tracer(val) for val, _ in traced)
    has_dyn_tr = any(_is_dynamic_tracer(val) for val, _ in traced)
    for val, kind in concrete:
        if kind == "weights" and isinstance(val, np.ndarray):
            _validate_positive_weights_f64(val)
        elif empty_bt or (has_dyn_tr and kind != "weights"):
            _check_concrete_array_host(val, kind)
    if len(traced) >= 2:
        kinds = tuple(kind for _, kind in traced)
        _empty_vmap_guard(kinds)(*(val for val, _ in traced))


def _emit_traced_project_checks(
    entries: tuple[tuple[jax.Array | None, str], ...],
    *,
    only_partial_vmap: bool,
) -> None:
    traced = [
        (val, kind)
        for val, kind in entries
        if val is not None and isinstance(val, jax.core.Tracer)
    ]
    if not traced:
        return
    if not only_partial_vmap:
        for val, kind in traced:
            _emit_project_array_check(val, kind)
        return
    bt_list = [_batch_trace_ids(val) for val, _ in traced]
    all_bt: set[int] = set().union(*bt_list)
    if not all_bt:
        return
    for (val, kind), bt in zip(traced, bt_list):
        if bt != all_bt:
            _emit_project_array_check(val, kind)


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


def _broadcast_np_batch(
    p_shape: tuple[int, ...], w_shape: tuple[int, ...] | None, ctrl_nd: int
) -> tuple[tuple[int, ...], bool]:
    p_batch = p_shape[:-ctrl_nd]
    if w_shape is None:
        return p_batch, True
    w_nd = ctrl_nd - 1
    if w_shape[-w_nd:] != p_shape[-ctrl_nd:-1]:
        raise NurbsError(
            f"weights control-point shape {w_shape[-w_nd:]} does not match "
            f"ctrlpts shape {p_shape[-ctrl_nd:-1]}"
        )
    w_batch = w_shape[:-w_nd]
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
    return _extract_banded_basis_np(_as_f64_1d(knots), degree, _as_f64_1d(params), deriv_order)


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


def _normalize_knots_input_jax(knots: npt.ArrayLike) -> npt.ArrayLike:
    if isinstance(knots, jax.Array):
        if knots.dtype == jnp.bool_ or jnp.issubdtype(knots.dtype, jnp.complexfloating):
            raise TypeError(f"expected real numeric dtype for `knots`, got {knots.dtype}")
        if not (jnp.issubdtype(knots.dtype, jnp.floating) or jnp.issubdtype(knots.dtype, jnp.integer)):
            raise TypeError(f"expected real numeric dtype for `knots`, got {knots.dtype}")
        if knots.ndim != 1:
            raise ValueError(f"expected 1D `knots`, got shape {knots.shape}")
        return np.ascontiguousarray(np.asarray(knots, dtype=np.float64))
    return knots


def hodograph_matrix(
    knots: npt.ArrayLike,
    degree: int,
    order: int = 1,
    *,
    dtype: Any = None,
) -> jax.Array:
    eff_dtype = (
        _validate_out_dtype_jax(dtype)
        if dtype is not None
        else jnp.dtype(jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
    )
    dense = _interop_hodograph_matrix(_normalize_knots_input_jax(knots), degree, order)
    return jnp.asarray(dense, dtype=eff_dtype)


def hodograph_matrix_jax_bcoo(
    knots: npt.ArrayLike,
    degree: int,
    order: int = 1,
    *,
    dtype: Any = None,
) -> jsparse.BCOO:
    eff_dtype = (
        _validate_out_dtype_jax(dtype)
        if dtype is not None
        else jnp.dtype(jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
    )
    data, indices, indptr, shape = _interop_hodograph_matrix(
        _normalize_knots_input_jax(knots), degree, order, as_csr_tuple=True
    )
    counts = np.diff(indptr)
    rows = np.repeat(np.arange(shape[0], dtype=np.int32), counts)
    cols = np.asarray(indices, dtype=np.int32)
    coords = jnp.asarray(np.stack([rows, cols], axis=-1), dtype=jnp.int32)
    vals = jnp.asarray(data, dtype=eff_dtype)
    return jsparse.BCOO((vals, coords), shape=shape)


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
    return _snap_params_to_domain_np(u_f64, knots_np, degree, _dtype_eps_f64(src_dtype))


def _check_empty_curve_jax(
    u: jax.Array,
    ctrlpts: jax.Array,
    weights: jax.Array | None,
    w_shape: tuple[int, ...] | None,
    shared_w: bool,
    knots_np: np.ndarray,
    deg: int,
    order: int | None = None,
) -> None:
    if order is not None and order < 0:
        raise ValueError(f"order must be non-negative, got {order}")
    n_ctrl, dim = ctrlpts.shape[-2], ctrlpts.shape[-1]
    w_struct = None if w_shape is None else np.ones((w_shape[-1],), dtype=np.float64)
    dummy = NurbsCurve(deg, np.zeros((n_ctrl, dim), dtype=np.float64), knots_np, w_struct)
    if order is not None:
        dummy.eval_ders_batch(np.empty(0, dtype=np.float64), order)
    p_val = ctrlpts if ctrlpts.size > 0 else None
    w_val = weights if (weights is not None and weights.size > 0) else None
    u_traced = isinstance(u, jax.core.Tracer)
    p_traced = p_val is not None and isinstance(p_val, jax.core.Tracer)
    w_traced = w_val is not None and isinstance(w_val, jax.core.Tracer)
    if not u_traced and not p_traced and not w_traced:
        u_s = _snap_params_to_domain(_host_f64(u), knots_np, deg, u.dtype)
        p_np = None if p_val is None else _host_f64(p_val)
        w_np = None if w_val is None else _host_f64(w_val)
        _validate_empty_curve_batch(
            u_s, n_ctrl, dim, w_np, shared_w, knots_np, deg, order, p_np
        )
        return
    u_dtype = u.dtype
    cb_args: list[jax.Array] = [jax.lax.stop_gradient(u)]
    has_p = p_val is not None
    has_w = w_val is not None
    if p_val is not None:
        cb_args.append(jax.lax.stop_gradient(p_val))
    if w_val is not None:
        cb_args.append(jax.lax.stop_gradient(w_val))

    def _cb(*vals: Any) -> None:
        idx = 1
        u_s = _snap_params_to_domain(_host_f64(vals[0]), knots_np, deg, u_dtype)
        p_np = None
        if has_p:
            p_np = _host_f64(vals[idx])
            idx += 1
        w_np = _host_f64(vals[idx]) if has_w else None
        _validate_empty_curve_batch(
            u_s, n_ctrl, dim, w_np, shared_w, knots_np, deg, order, p_np
        )

    _require_local_cpu()
    jax.debug.callback(_cb, *cb_args)


def _check_empty_surface_jax(
    u: jax.Array,
    v: jax.Array,
    ctrlpts: jax.Array,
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
    nu, nv, dim = ctrlpts.shape[-3], ctrlpts.shape[-2], ctrlpts.shape[-1]
    w_struct = None if w_shape is None else np.ones((w_shape[-2], w_shape[-1]), dtype=np.float64)
    NurbsSurface(pu, pv, np.zeros((nu, nv, dim), dtype=np.float64), ku_np, kv_np, w_struct)
    p_val = ctrlpts if ctrlpts.size > 0 else None
    w_val = weights if (weights is not None and weights.size > 0) else None
    u_traced = isinstance(u, jax.core.Tracer)
    v_traced = isinstance(v, jax.core.Tracer)
    p_traced = p_val is not None and isinstance(p_val, jax.core.Tracer)
    w_traced = w_val is not None and isinstance(w_val, jax.core.Tracer)
    if not u_traced and not v_traced and not p_traced and not w_traced:
        u_s = _snap_params_to_domain(_host_f64(u), ku_np, pu, u.dtype)
        v_s = _snap_params_to_domain(_host_f64(v), kv_np, pv, v.dtype)
        p_np = None if p_val is None else _host_f64(p_val)
        w_np = None if w_val is None else _host_f64(w_val)
        _validate_empty_surface_batch(
            u_s, v_s, nu, nv, dim, w_np, shared_w, ku_np, kv_np, pu, pv, is_grid, p_np
        )
        return
    u_dtype = u.dtype
    v_dtype = v.dtype
    cb_args: list[jax.Array] = [jax.lax.stop_gradient(u), jax.lax.stop_gradient(v)]
    has_p = p_val is not None
    has_w = w_val is not None
    if p_val is not None:
        cb_args.append(jax.lax.stop_gradient(p_val))
    if w_val is not None:
        cb_args.append(jax.lax.stop_gradient(w_val))

    def _cb(*vals: Any) -> None:
        idx = 2
        u_s = _snap_params_to_domain(_host_f64(vals[0]), ku_np, pu, u_dtype)
        v_s = _snap_params_to_domain(_host_f64(vals[1]), kv_np, pv, v_dtype)
        p_np = None
        if has_p:
            p_np = _host_f64(vals[idx])
            idx += 1
        w_np = _host_f64(vals[idx]) if has_w else None
        _validate_empty_surface_batch(
            u_s, v_s, nu, nv, dim, w_np, shared_w, ku_np, kv_np, pu, pv, is_grid, p_np
        )

    _require_local_cpu()
    jax.debug.callback(_cb, *cb_args)


def _check_project_curve_jax(
    targets: jax.Array,
    ctrlpts: jax.Array,
    weights: jax.Array | None,
    init_u_static: np.ndarray | None,
    init_u_traced: jax.Array | None,
    knots_np: np.ndarray,
    deg: int,
    point_tol: float | None,
    cosine_tol: float,
    max_iter: int,
    *,
    only_partial_vmap: bool,
) -> None:
    if only_partial_vmap and not any(
        isinstance(v, jax.core.Tracer) for v in (targets, ctrlpts, weights, init_u_traced)
    ):
        return
    n_ctrl, dim = ctrlpts.shape[-2], ctrlpts.shape[-1]
    has_weights = weights is not None
    t_u = _unwrap_ad_tracer(targets)
    p_u = _unwrap_ad_tracer(ctrlpts)
    w_u = None if weights is None else _unwrap_ad_tracer(weights)
    u_u = None if init_u_traced is None else _unwrap_ad_tracer(init_u_traced)

    t_val = t_u if t_u.size > 0 else None
    p_val = p_u if p_u.size > 0 else None
    w_val = w_u if (w_u is not None and w_u.size > 0) else None
    u_val = u_u if (u_u is not None and u_u.size > 0) else None

    t_tr = t_val is not None and isinstance(t_val, jax.core.Tracer)
    p_tr = p_val is not None and isinstance(p_val, jax.core.Tracer)
    w_tr = w_val is not None and isinstance(w_val, jax.core.Tracer)
    u_tr = u_val is not None and isinstance(u_val, jax.core.Tracer)

    u_concrete = (
        init_u_static
        if u_val is None
        else (None if u_tr else _host_f64(u_val))
    )
    _validate_empty_project_curve(
        None if (t_val is None or t_tr) else _host_f64(t_val),
        None if (p_val is None or p_tr) else _host_f64(p_val),
        None if (w_val is None or w_tr) else _host_f64(w_val),
        u_concrete,
        n_ctrl,
        dim,
        has_weights,
        knots_np,
        deg,
        point_tol,
        cosine_tol,
        max_iter,
    )
    _emit_traced_project_checks(
        (
            (t_val, "target_point"),
            (p_val, "ctrlpts"),
            (w_val, "weights"),
            (u_val, "init_u"),
        ),
        only_partial_vmap=only_partial_vmap,
    )


def _check_project_surface_jax(
    targets: jax.Array,
    ctrlpts: jax.Array,
    weights: jax.Array | None,
    ku_np: np.ndarray,
    kv_np: np.ndarray,
    pu: int,
    pv: int,
    point_tol: float | None,
    cosine_tol: float,
    max_iter: int,
    *,
    only_partial_vmap: bool,
) -> None:
    if only_partial_vmap and not any(
        isinstance(v, jax.core.Tracer) for v in (targets, ctrlpts, weights)
    ):
        return
    nu, nv, dim = ctrlpts.shape[-3], ctrlpts.shape[-2], ctrlpts.shape[-1]
    has_weights = weights is not None
    t_u = _unwrap_ad_tracer(targets)
    p_u = _unwrap_ad_tracer(ctrlpts)
    w_u = None if weights is None else _unwrap_ad_tracer(weights)

    t_val = t_u if t_u.size > 0 else None
    p_val = p_u if p_u.size > 0 else None
    w_val = w_u if (w_u is not None and w_u.size > 0) else None

    t_tr = t_val is not None and isinstance(t_val, jax.core.Tracer)
    p_tr = p_val is not None and isinstance(p_val, jax.core.Tracer)
    w_tr = w_val is not None and isinstance(w_val, jax.core.Tracer)

    _validate_empty_project_surface(
        None if (t_val is None or t_tr) else _host_f64(t_val),
        None if (p_val is None or p_tr) else _host_f64(p_val),
        None if (w_val is None or w_tr) else _host_f64(w_val),
        nu,
        nv,
        dim,
        has_weights,
        ku_np,
        kv_np,
        pu,
        pv,
        point_tol,
        cosine_tol,
        max_iter,
    )
    _emit_traced_project_checks(
        (
            (t_val, "target_point"),
            (p_val, "ctrlpts"),
            (w_val, "weights"),
        ),
        only_partial_vmap=only_partial_vmap,
    )


def _check_static_project_curve_jax(
    targets: jax.Array,
    ctrlpts: jax.Array,
    weights: jax.Array | None,
    init_u_static: np.ndarray | None,
    init_u_traced: jax.Array | None,
    knots_np: np.ndarray,
    deg: int,
    point_tol: float | None,
    cosine_tol: float,
    max_iter: int,
) -> None:
    _check_project_curve_jax(
        targets,
        ctrlpts,
        weights,
        init_u_static,
        init_u_traced,
        knots_np,
        deg,
        point_tol,
        cosine_tol,
        max_iter,
        only_partial_vmap=True,
    )


def _check_static_project_surface_jax(
    targets: jax.Array,
    ctrlpts: jax.Array,
    weights: jax.Array | None,
    ku_np: np.ndarray,
    kv_np: np.ndarray,
    pu: int,
    pv: int,
    point_tol: float | None,
    cosine_tol: float,
    max_iter: int,
) -> None:
    _check_project_surface_jax(
        targets,
        ctrlpts,
        weights,
        ku_np,
        kv_np,
        pu,
        pv,
        point_tol,
        cosine_tol,
        max_iter,
        only_partial_vmap=True,
    )


def _check_empty_project_curve_jax(
    targets: jax.Array,
    ctrlpts: jax.Array,
    weights: jax.Array | None,
    init_u_static: np.ndarray | None,
    init_u_traced: jax.Array | None,
    knots_np: np.ndarray,
    deg: int,
    point_tol: float | None,
    cosine_tol: float,
    max_iter: int,
) -> None:
    _check_project_curve_jax(
        targets,
        ctrlpts,
        weights,
        init_u_static,
        init_u_traced,
        knots_np,
        deg,
        point_tol,
        cosine_tol,
        max_iter,
        only_partial_vmap=False,
    )


def _check_empty_project_surface_jax(
    targets: jax.Array,
    ctrlpts: jax.Array,
    weights: jax.Array | None,
    ku_np: np.ndarray,
    kv_np: np.ndarray,
    pu: int,
    pv: int,
    point_tol: float | None,
    cosine_tol: float,
    max_iter: int,
) -> None:
    _check_project_surface_jax(
        targets,
        ctrlpts,
        weights,
        ku_np,
        kv_np,
        pu,
        pv,
        point_tol,
        cosine_tol,
        max_iter,
        only_partial_vmap=False,
    )
