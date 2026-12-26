from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
import threading
from typing import Any
import weakref

import jax
import jax.numpy as jnp
import numpy as np

from rtgeomdl._core import CurveLsqDiffPlan, SurfaceLsqDiffPlan
from rtgeomdl.jax._common import _accum_jax_dtype

# Preserve IEEE FP32 in both the primal and custom JVP on TF32-capable GPUs.
_matmul = partial(jnp.matmul, precision=jax.lax.Precision.HIGHEST)
MAX_OPERATOR_BYTES = 64 * 1024 * 1024
_MISSING = object()


@dataclass
class _JaxPlanCache:
    host: Any = _MISSING
    mask: np.ndarray | None = None
    pinned: Any = None
    typed: dict[Any, Any] = field(default_factory=dict)
    devices: dict[tuple[Any, Any], Callable[[jax.Array], jax.Array]] = field(default_factory=dict)


def _curve_active_mask(op: np.ndarray, pinned: tuple[bool, bool]) -> np.ndarray:
    mask = np.any(op != 0.0, axis=0)
    pin_start, pin_end = pinned
    if pin_start:
        mask[0] = True
    if pin_end:
        mask[-1] = True
    return np.ascontiguousarray(mask, dtype=np.bool_)


def _surface_active_mask(
    op_u: np.ndarray,
    op_v: np.ndarray,
    pinned: tuple[tuple[bool, bool], tuple[bool, bool]],
) -> np.ndarray:
    mask_u = np.any(op_u != 0.0, axis=0)
    mask_v = np.any(op_v != 0.0, axis=0)
    mask = mask_u[:, None] & mask_v[None, :]
    (u0, u1), (v0, v1) = pinned
    for active_u, ku in ((u0, 0), (u1, -1)):
        if active_u:
            for active_v, kv in ((v0, 0), (v1, -1)):
                if active_v:
                    mask[ku, kv] = True
    return np.ascontiguousarray(mask, dtype=np.bool_)


def _plan_device(x: jax.Array) -> Any:
    # Eager AD exposes the primal through stop_gradient. Under staging,
    # leave constants uncommitted so the executable follows its operands.
    primal = jax.lax.stop_gradient(x) if isinstance(x, jax.core.Tracer) else x
    return None if isinstance(primal, jax.core.Tracer) else primal.device


# Keep the placed curve and surface JVPs inline so eager transposes follow
# the operator device. Stage only normalization and pinning to avoid eager
# host transfers of scalar constants and indices under the transfer guard.
def _make_curve_apply(
    op_arr: jax.Array,
    mask_arr: jax.Array,
    pinned: tuple[bool, bool],
) -> Callable[[jax.Array], jax.Array]:
    def _fwd(x: jax.Array) -> jax.Array:
        center, scale, mask_b = _center_scale_curve(x, mask_arr)
        x_clean = jnp.where(mask_b, x, center)
        norm = (x_clean - center) / scale
        out = _matmul(op_arr, norm) * scale + center
        return _restore_curve_pins(out, x, pinned)

    def _tan(tx: jax.Array) -> jax.Array:
        return _matmul(op_arr, tx)

    @jax.custom_jvp
    def _apply(x: jax.Array) -> jax.Array:
        return _fwd(x)

    @_apply.defjvp
    def _apply_jvp(
        primals: tuple[jax.Array], tangents: tuple[jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        (x,) = primals
        (tx,) = tangents
        return _fwd(x), _tan(tx)

    return _apply


def _make_curve_apply_unplaced(
    op_np: np.ndarray,
    mask_np: np.ndarray,
    pinned: tuple[bool, bool],
    work_dtype: Any,
) -> Callable[[jax.Array], jax.Array]:
    @jax.custom_jvp
    def _apply(x: jax.Array) -> jax.Array:
        op_arr = jnp.asarray(op_np, dtype=work_dtype)
        mask_arr = jnp.asarray(mask_np, dtype=jnp.bool_)
        center, scale, mask_b = _center_scale_curve(x, mask_arr)
        x_clean = jnp.where(mask_b, x, center)
        norm = (x_clean - center) / scale
        out = _matmul(op_arr, norm) * scale + center
        return _restore_curve_pins(out, x, pinned)

    @_apply.defjvp
    def _apply_jvp(
        primals: tuple[jax.Array], tangents: tuple[jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        (x,) = primals
        (tx,) = tangents
        op_arr = jnp.asarray(op_np, dtype=work_dtype)
        return _apply(x), _matmul(op_arr, tx)

    return _apply


def _make_surface_apply(
    op_u_arr: jax.Array,
    op_v_arr: jax.Array,
    mask_arr: jax.Array,
    pinned: tuple[tuple[bool, bool], tuple[bool, bool]],
) -> Callable[[jax.Array], jax.Array]:
    def _fwd(x: jax.Array) -> jax.Array:
        center, scale, mask_b = _center_scale_surface(x, mask_arr)
        x_clean = jnp.where(mask_b, x, center)
        norm = (x_clean - center) / scale
        out = _matmul_surface(op_u_arr, op_v_arr, norm) * scale + center
        return _restore_surface_pins(out, x, pinned)

    def _tan(tx: jax.Array) -> jax.Array:
        return _matmul_surface(op_u_arr, op_v_arr, tx)

    @jax.custom_jvp
    def _apply(x: jax.Array) -> jax.Array:
        return _fwd(x)

    @_apply.defjvp
    def _apply_jvp(
        primals: tuple[jax.Array], tangents: tuple[jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        (x,) = primals
        (tx,) = tangents
        return _fwd(x), _tan(tx)

    return _apply


def _make_surface_apply_unplaced(
    op_u_np: np.ndarray,
    op_v_np: np.ndarray,
    mask_np: np.ndarray,
    pinned: tuple[tuple[bool, bool], tuple[bool, bool]],
    work_dtype: Any,
) -> Callable[[jax.Array], jax.Array]:
    @jax.custom_jvp
    def _apply(x: jax.Array) -> jax.Array:
        op_u = jnp.asarray(op_u_np, dtype=work_dtype)
        op_v = jnp.asarray(op_v_np, dtype=work_dtype)
        mask_arr = jnp.asarray(mask_np, dtype=jnp.bool_)
        center, scale, mask_b = _center_scale_surface(x, mask_arr)
        x_clean = jnp.where(mask_b, x, center)
        norm = (x_clean - center) / scale
        out = _matmul_surface(op_u, op_v, norm) * scale + center
        return _restore_surface_pins(out, x, pinned)

    @_apply.defjvp
    def _apply_jvp(
        primals: tuple[jax.Array], tangents: tuple[jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        (x,) = primals
        (tx,) = tangents
        op_u = jnp.asarray(op_u_np, dtype=work_dtype)
        op_v = jnp.asarray(op_v_np, dtype=work_dtype)
        return _apply(x), _matmul_surface(op_u, op_v, tx)

    return _apply


def _resolve_curve_apply(
    entry: _JaxPlanCache | None,
    op_np: np.ndarray,
    mask_np: np.ndarray,
    pinned: tuple[bool, bool],
    points: jax.Array,
    work_dtype: Any,
) -> Callable[[jax.Array], jax.Array]:
    if entry is None:
        return _make_curve_apply_unplaced(op_np, mask_np, pinned, work_dtype)
    dt = np.dtype(work_dtype)
    target_device = _plan_device(points)
    key = (target_device, dt)
    with _CACHE_LOCK:
        cached = entry.devices.get(key)
    if cached is not None:
        return cached
    op_arr = jax.device_put(op_np, device=target_device)
    mask_arr = jax.device_put(mask_np, device=target_device)
    if isinstance(op_arr, jax.core.Tracer) or isinstance(mask_arr, jax.core.Tracer):
        return _make_curve_apply_unplaced(op_np, mask_np, pinned, work_dtype)
    fn = _make_curve_apply(op_arr, mask_arr, pinned)
    with _CACHE_LOCK:
        return entry.devices.setdefault(key, fn)


def _resolve_surface_apply(
    entry: _JaxPlanCache | None,
    op_u_np: np.ndarray,
    op_v_np: np.ndarray,
    mask_np: np.ndarray,
    pinned: tuple[tuple[bool, bool], tuple[bool, bool]],
    grid: jax.Array,
    work_dtype: Any,
) -> Callable[[jax.Array], jax.Array]:
    if entry is None:
        return _make_surface_apply_unplaced(op_u_np, op_v_np, mask_np, pinned, work_dtype)
    dt = np.dtype(work_dtype)
    target_device = _plan_device(grid)
    key = (target_device, dt)
    with _CACHE_LOCK:
        cached = entry.devices.get(key)
    if cached is not None:
        return cached
    op_u_arr = jax.device_put(op_u_np, device=target_device)
    op_v_arr = jax.device_put(op_v_np, device=target_device)
    mask_arr = jax.device_put(mask_np, device=target_device)
    if (
        isinstance(op_u_arr, jax.core.Tracer)
        or isinstance(op_v_arr, jax.core.Tracer)
        or isinstance(mask_arr, jax.core.Tracer)
    ):
        return _make_surface_apply_unplaced(op_u_np, op_v_np, mask_np, pinned, work_dtype)
    fn = _make_surface_apply(op_u_arr, op_v_arr, mask_arr, pinned)
    with _CACHE_LOCK:
        return entry.devices.setdefault(key, fn)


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
) -> tuple[_JaxPlanCache | None, np.ndarray, np.ndarray, tuple[bool, bool]] | None:
    dt = np.dtype(dtype)
    if max_bytes != MAX_OPERATOR_BYTES:
        host_op = plan._operator_matrix(max_bytes)
        if host_op is None:
            return None
        pinned = plan._pinned_rows()
        return None, np.ascontiguousarray(host_op, dtype=dt), _curve_active_mask(host_op, pinned), pinned

    with _CACHE_LOCK:
        entry = _CURVE_CACHE.get(plan)
        if entry is None:
            entry = _JaxPlanCache()
            _CURVE_CACHE[plan] = entry
        if entry.host is _MISSING:
            entry.host = plan._operator_matrix(max_bytes)
            entry.pinned = plan._pinned_rows()
            if entry.host is not None:
                entry.mask = _curve_active_mask(entry.host, entry.pinned)
        if entry.host is None or entry.mask is None:
            return None
        cached = entry.typed.get(dt)
        if cached is None:
            cached = np.ascontiguousarray(entry.host, dtype=dt)
            entry.typed[dt] = cached
        return entry, cached, entry.mask, entry.pinned


def _get_surface_operators_np(
    plan: SurfaceLsqDiffPlan,
    dtype: Any,
    max_axis_bytes: int = MAX_OPERATOR_BYTES,
) -> tuple[
    _JaxPlanCache | None,
    tuple[np.ndarray, np.ndarray],
    np.ndarray,
    tuple[tuple[bool, bool], tuple[bool, bool]],
] | None:
    dt = np.dtype(dtype)
    if max_axis_bytes != MAX_OPERATOR_BYTES:
        host_ops = plan._operator_matrices(max_axis_bytes)
        if host_ops is None:
            return None
        op_u, op_v = host_ops
        pinned = plan._pinned_rows()
        return (
            None,
            (np.ascontiguousarray(op_u, dtype=dt), np.ascontiguousarray(op_v, dtype=dt)),
            _surface_active_mask(op_u, op_v, pinned),
            pinned,
        )

    with _CACHE_LOCK:
        entry = _SURFACE_CACHE.get(plan)
        if entry is None:
            entry = _JaxPlanCache()
            _SURFACE_CACHE[plan] = entry
        if entry.host is _MISSING:
            entry.host = plan._operator_matrices(max_axis_bytes)
            entry.pinned = plan._pinned_rows()
            if entry.host is not None:
                entry.mask = _surface_active_mask(entry.host[0], entry.host[1], entry.pinned)
        if entry.host is None or entry.mask is None:
            return None
        cached = entry.typed.get(dt)
        if cached is None:
            op_u, op_v = entry.host
            cached = (np.ascontiguousarray(op_u, dtype=dt), np.ascontiguousarray(op_v, dtype=dt))
            entry.typed[dt] = cached
        return entry, cached, entry.mask, entry.pinned


@jax.jit
def _center_scale_curve(
    x: jax.Array, mask: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    mask_b = mask.reshape((1,) * (x.ndim - 2) + (mask.shape[0], 1))
    lo = jnp.min(jnp.where(mask_b, x, jnp.inf), axis=-2, keepdims=True)
    hi = jnp.max(jnp.where(mask_b, x, -jnp.inf), axis=-2, keepdims=True)
    center = 0.5 * lo + 0.5 * hi
    half_span = jnp.max(0.5 * hi - 0.5 * lo, axis=-1, keepdims=True)
    scale = jnp.where((half_span > 0) & jnp.isfinite(half_span), half_span, 1.0)
    return center, scale, mask_b


@jax.jit
def _center_scale_surface(
    x: jax.Array, mask: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    mask_b = mask.reshape((1,) * (x.ndim - 3) + (mask.shape[0], mask.shape[1], 1))
    lo = jnp.min(jnp.where(mask_b, x, jnp.inf), axis=(-3, -2), keepdims=True)
    hi = jnp.max(jnp.where(mask_b, x, -jnp.inf), axis=(-3, -2), keepdims=True)
    center = 0.5 * lo + 0.5 * hi
    half_span = jnp.max(0.5 * hi - 0.5 * lo, axis=-1, keepdims=True)
    scale = jnp.where((half_span > 0) & jnp.isfinite(half_span), half_span, 1.0)
    return center, scale, mask_b


def _matmul_surface(op_u: jax.Array, op_v: jax.Array, x: jax.Array) -> jax.Array:
    batch = x.shape[:-3]
    nu_p, nv_p, dim = x.shape[-3], x.shape[-2], x.shape[-1]
    nu_c = op_u.shape[0]
    nv_c = op_v.shape[0]
    r = _matmul(op_u, x.reshape(*batch, nu_p, nv_p * dim)).reshape(
        *batch, nu_c, nv_p, dim
    )
    r_t = jnp.swapaxes(r, -3, -2).reshape(*batch, nv_p, nu_c * dim)
    p_t = _matmul(op_v, r_t).reshape(*batch, nv_c, nu_c, dim)
    return jnp.swapaxes(p_t, -3, -2)


@partial(jax.jit, static_argnames=("pinned",))
def _restore_curve_pins(
    out: jax.Array, x: jax.Array, pinned: tuple[bool, bool]
) -> jax.Array:
    pin_start, pin_end = pinned
    if pin_start:
        out = out.at[..., 0, :].set(x[..., 0, :])
    if pin_end:
        out = out.at[..., -1, :].set(x[..., -1, :])
    return out


@partial(jax.jit, static_argnames=("pinned",))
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
    entry, op_np, mask_np, pinned = resolved
    apply_fn = _resolve_curve_apply(entry, op_np, mask_np, pinned, points, work_dtype)
    x_work = points if points.dtype == work_dtype else points.astype(work_dtype)
    out = apply_fn(x_work)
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
    entry, (op_u_np, op_v_np), mask_np, pinned = resolved
    apply_fn = _resolve_surface_apply(entry, op_u_np, op_v_np, mask_np, pinned, grid, work_dtype)
    x_work = grid if grid.dtype == work_dtype else grid.astype(work_dtype)
    out = apply_fn(x_work)
    return out if out.dtype == out_dtype else out.astype(out_dtype)
