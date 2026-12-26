from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any
import weakref

import jax
import jax.numpy as jnp
import numpy as np

from rtgeomdl._core import CurveLsqDiffPlan, SurfaceLsqDiffPlan
from rtgeomdl.jax._common import _accum_jax_dtype

MAX_OPERATOR_BYTES = 64 * 1024 * 1024
_MISSING = object()


@dataclass
class _JaxPlanCache:
    host: Any = _MISSING
    pinned: Any = None
    typed: dict[Any, Any] = field(default_factory=dict)
    devices: dict[tuple[Any, Any], Any] = field(default_factory=dict)


def _resolve_curve_array(
    entry: _JaxPlanCache | None,
    op_np: np.ndarray,
    points: jax.Array,
    work_dtype: Any,
) -> np.ndarray | jax.Array:
    if entry is None or isinstance(points, jax.core.Tracer):
        return op_np
    target_device = points.device
    key = (target_device, np.dtype(work_dtype))
    with _CACHE_LOCK:
        cached = entry.devices.get(key)
    if cached is not None:
        return cached
    arr = jax.device_put(op_np, device=target_device)
    if not isinstance(arr, jax.core.Tracer):
        with _CACHE_LOCK:
            entry.devices.setdefault(key, arr)
    return arr


def _resolve_surface_arrays(
    entry: _JaxPlanCache | None,
    op_u_np: np.ndarray,
    op_v_np: np.ndarray,
    grid: jax.Array,
    work_dtype: Any,
) -> tuple[np.ndarray | jax.Array, np.ndarray | jax.Array]:
    if entry is None or isinstance(grid, jax.core.Tracer):
        return op_u_np, op_v_np
    target_device = grid.device
    key = (target_device, np.dtype(work_dtype))
    with _CACHE_LOCK:
        cached = entry.devices.get(key)
    if cached is not None:
        return cached
    op_u = jax.device_put(op_u_np, device=target_device)
    op_v = jax.device_put(op_v_np, device=target_device)
    if not isinstance(op_u, jax.core.Tracer) and not isinstance(op_v, jax.core.Tracer):
        with _CACHE_LOCK:
            entry.devices.setdefault(key, (op_u, op_v))
    return op_u, op_v


_CACHE_LOCK = threading.Lock()
_CURVE_CACHE: weakref.WeakKeyDictionary[CurveLsqDiffPlan, _JaxPlanCache] = (
    weakref.WeakKeyDictionary()
)
_SURFACE_CACHE: weakref.WeakKeyDictionary[SurfaceLsqDiffPlan, _JaxPlanCache] = (
    weakref.WeakKeyDictionary()
)


def _get_curve_operator_np(
    plan: CurveLsqDiffPlan,
    dtype: Any,
    max_bytes: int = MAX_OPERATOR_BYTES,
) -> tuple[_JaxPlanCache | None, np.ndarray, tuple[bool, bool]] | None:
    dt = np.dtype(dtype)
    if max_bytes != MAX_OPERATOR_BYTES:
        host_op = plan._operator_matrix(max_bytes)
        if host_op is None:
            return None
        return None, np.ascontiguousarray(host_op, dtype=dt), plan._pinned_rows()

    with _CACHE_LOCK:
        entry = _CURVE_CACHE.get(plan)
        if entry is None:
            entry = _JaxPlanCache()
            _CURVE_CACHE[plan] = entry
        if entry.host is _MISSING:
            entry.host = plan._operator_matrix(max_bytes)
            entry.pinned = plan._pinned_rows()
        if entry.host is None:
            return None
        cached = entry.typed.get(dt)
        if cached is None:
            cached = np.ascontiguousarray(entry.host, dtype=dt)
            entry.typed[dt] = cached
        return entry, cached, entry.pinned


def _get_surface_operators_np(
    plan: SurfaceLsqDiffPlan,
    dtype: Any,
    max_axis_bytes: int = MAX_OPERATOR_BYTES,
) -> tuple[_JaxPlanCache | None, tuple[np.ndarray, np.ndarray], tuple[tuple[bool, bool], tuple[bool, bool]]] | None:
    dt = np.dtype(dtype)
    if max_axis_bytes != MAX_OPERATOR_BYTES:
        host_ops = plan._operator_matrices(max_axis_bytes)
        if host_ops is None:
            return None
        op_u, op_v = host_ops
        return (
            None,
            (np.ascontiguousarray(op_u, dtype=dt), np.ascontiguousarray(op_v, dtype=dt)),
            plan._pinned_rows(),
        )

    with _CACHE_LOCK:
        entry = _SURFACE_CACHE.get(plan)
        if entry is None:
            entry = _JaxPlanCache()
            _SURFACE_CACHE[plan] = entry
        if entry.host is _MISSING:
            entry.host = plan._operator_matrices(max_axis_bytes)
            entry.pinned = plan._pinned_rows()
        if entry.host is None:
            return None
        cached = entry.typed.get(dt)
        if cached is None:
            op_u, op_v = entry.host
            cached = (np.ascontiguousarray(op_u, dtype=dt), np.ascontiguousarray(op_v, dtype=dt))
            entry.typed[dt] = cached
        return entry, cached, entry.pinned


def _center_scale_curve(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    lo = jnp.min(x, axis=-2, keepdims=True)
    hi = jnp.max(x, axis=-2, keepdims=True)
    center = 0.5 * lo + 0.5 * hi
    half_span = jnp.max(0.5 * hi - 0.5 * lo, axis=-1, keepdims=True)
    scale = jnp.where((half_span > 0) & jnp.isfinite(half_span), half_span, 1.0)
    return center, scale


def _center_scale_surface(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    lo = jnp.min(x, axis=(-3, -2), keepdims=True)
    hi = jnp.max(x, axis=(-3, -2), keepdims=True)
    center = 0.5 * lo + 0.5 * hi
    half_span = jnp.max(0.5 * hi - 0.5 * lo, axis=-1, keepdims=True)
    scale = jnp.where((half_span > 0) & jnp.isfinite(half_span), half_span, 1.0)
    return center, scale


def _matmul_surface(op_u: jax.Array, op_v: jax.Array, x: jax.Array) -> jax.Array:
    batch = x.shape[:-3]
    nu_p, nv_p, dim = x.shape[-3], x.shape[-2], x.shape[-1]
    nu_c = op_u.shape[0]
    nv_c = op_v.shape[0]
    r = jnp.matmul(op_u, x.reshape(*batch, nu_p, nv_p * dim)).reshape(
        *batch, nu_c, nv_p, dim
    )
    r_t = jnp.swapaxes(r, -3, -2).reshape(*batch, nv_p, nu_c * dim)
    p_t = jnp.matmul(op_v, r_t).reshape(*batch, nv_c, nu_c, dim)
    return jnp.swapaxes(p_t, -3, -2)


def _restore_curve_pins(
    out: jax.Array, x: jax.Array, pinned: tuple[bool, bool]
) -> jax.Array:
    pin_start, pin_end = pinned
    if pin_start:
        out = out.at[..., 0, :].set(x[..., 0, :])
    if pin_end:
        out = out.at[..., -1, :].set(x[..., -1, :])
    return out


def _restore_surface_pins(
    out: jax.Array,
    x: jax.Array,
    pinned: tuple[tuple[bool, bool], tuple[bool, bool]],
) -> jax.Array:
    (u0, u1), (v0, v1) = pinned
    for active_u, iu, ku in ((u0, 0, 0), (u1, -1, -1)):
        if active_u:
            for active_v, iv, kv in ((v0, 0, 0), (v1, -1, -1)):
                if active_v:
                    out = out.at[..., iu, iv, :].set(x[..., ku, kv, :])
    return out


def try_fit_curve_lsq_jax(
    points: jax.Array, plan: CurveLsqDiffPlan, out_dtype: Any
) -> jax.Array | None:
    if points.ndim < 2:
        raise ValueError(f"expected `points` with ndim >= 2, got shape {points.shape}")
    if points.shape[-2] != plan.num_points:
        raise ValueError(
            f"points must have {plan.num_points} rows along axis -2, got {points.shape[-2]}"
        )
    work_dtype = _accum_jax_dtype(out_dtype)
    resolved = _get_curve_operator_np(plan, work_dtype)
    if resolved is None:
        return None
    entry, op_np, pinned = resolved
    op_const = _resolve_curve_array(entry, op_np, points, work_dtype)
    x_work = points if points.dtype == work_dtype else points.astype(work_dtype)

    @jax.custom_jvp
    def _apply(x: jax.Array) -> jax.Array:
        op_arr = jnp.asarray(op_const, dtype=work_dtype)
        center, scale = _center_scale_curve(x)
        norm = (x - center) / scale
        out = jnp.matmul(op_arr, norm) * scale + center
        return _restore_curve_pins(out, x, pinned)

    @_apply.defjvp
    def _apply_jvp(
        primals: tuple[jax.Array], tangents: tuple[jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        (x,) = primals
        (tx,) = tangents
        op_arr = jnp.asarray(op_const, dtype=work_dtype)
        return _apply(x), jnp.matmul(op_arr, tx)

    out = _apply(x_work)
    return out if out.dtype == out_dtype else out.astype(out_dtype)


def try_fit_surface_lsq_jax(
    grid: jax.Array, plan: SurfaceLsqDiffPlan, out_dtype: Any
) -> jax.Array | None:
    if grid.ndim < 3:
        raise ValueError(f"expected `grid` with ndim >= 3, got shape {grid.shape}")
    if grid.shape[-3] != plan.num_points_u or grid.shape[-2] != plan.num_points_v:
        raise ValueError(
            f"grid must have shape (..., {plan.num_points_u}, {plan.num_points_v}, dim), "
            f"got {grid.shape}"
        )
    work_dtype = _accum_jax_dtype(out_dtype)
    resolved = _get_surface_operators_np(plan, work_dtype)
    if resolved is None:
        return None
    entry, (op_u_np, op_v_np), pinned = resolved
    op_u_const, op_v_const = _resolve_surface_arrays(entry, op_u_np, op_v_np, grid, work_dtype)
    x_work = grid if grid.dtype == work_dtype else grid.astype(work_dtype)

    @jax.custom_jvp
    def _apply(x: jax.Array) -> jax.Array:
        op_u = jnp.asarray(op_u_const, dtype=work_dtype)
        op_v = jnp.asarray(op_v_const, dtype=work_dtype)
        center, scale = _center_scale_surface(x)
        norm = (x - center) / scale
        out = _matmul_surface(op_u, op_v, norm) * scale + center
        return _restore_surface_pins(out, x, pinned)

    @_apply.defjvp
    def _apply_jvp(
        primals: tuple[jax.Array], tangents: tuple[jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        (x,) = primals
        (tx,) = tangents
        op_u = jnp.asarray(op_u_const, dtype=work_dtype)
        op_v = jnp.asarray(op_v_const, dtype=work_dtype)
        return _apply(x), _matmul_surface(op_u, op_v, tx)

    out = _apply(x_work)
    return out if out.dtype == out_dtype else out.astype(out_dtype)
