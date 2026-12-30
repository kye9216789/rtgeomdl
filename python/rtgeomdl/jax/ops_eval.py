from __future__ import annotations

import math
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from rtgeomdl._core import (
    DomainError,
    NurbsCurve,
    NurbsError,
    NurbsSurface,
    curve_eval_ders_vjp,
    curve_eval_ders_vjp_batch,
    curve_eval_vjp,
    curve_eval_vjp_batch,
    eval_ders_curves_batch,
    eval_surfaces_batch,
    eval_surfaces_grid_batch,
    surface_eval_grid_vjp,
    surface_eval_grid_vjp_batch,
    surface_eval_vjp,
    surface_eval_vjp_batch,
)
from rtgeomdl._curve_math import host_knots
from rtgeomdl._diff_common import (
    reduce_broadcast_grad as _reduce_broadcast_grad,
    validate_empty_curve_batch as _validate_empty_curve_batch,
    validate_empty_surface_batch as _validate_empty_surface_batch,
)
from rtgeomdl.jax import _common
from rtgeomdl.jax._common import (
    _as_f64_1d,
    _broadcast_np_batch,
    _cast_out,
    _check_concrete_array_host,
    _check_empty_curve_jax,
    _check_empty_surface_jax,
    _ensure_float_array,
    _host_f64,
    _promote_jax_dtype,
    _pure_callback,
    _require_min_ndim,
    _require_ndim,
    _snap_params_to_domain,
)
from rtgeomdl.jax._dynamic_basis import PreparedCurveKnots, _resident_curve
from rtgeomdl.jax._dynamic_curve import _dispatch
from rtgeomdl.jax._dynamic_surface import _grid, _paired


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
        _validate_empty_curve_batch(u_s, n_ctrl, dim, w_np, shared_w, knots_np, deg, order, p_np)
        tail = (m, dim) if order is None else (m, order + 1, dim)
        return np.empty((*batch, *tail), dtype=np.float64)
    p_b = np.ascontiguousarray(
        np.broadcast_to(p_np, (*batch, n_ctrl, dim)).reshape(b_size, n_ctrl, dim)
    )
    w_in = (
        None
        if w_np is None
        else (
            np.ascontiguousarray(w_np.reshape(n_ctrl))
            if shared_w
            else np.ascontiguousarray(
                np.broadcast_to(w_np, (*batch, n_ctrl)).reshape(b_size, n_ctrl)
            )
        )
    )
    k = 0 if order is None else order
    raw = eval_ders_curves_batch(knots_np, deg, p_b, u_s, k, weights=w_in)
    tail = (m, dim) if order is None else (m, order + 1, dim)
    return raw.reshape(*batch, *tail)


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
    p_b = np.ascontiguousarray(
        np.broadcast_to(p_np, (*batch, n_ctrl, dim)).reshape(b_size, n_ctrl, dim)
    )
    w_in = (
        None
        if w_np is None
        else (
            np.ascontiguousarray(w_np.reshape(n_ctrl))
            if shared_w
            else np.ascontiguousarray(
                np.broadcast_to(w_np, (*batch, n_ctrl)).reshape(b_size, n_ctrl)
            )
        )
    )
    if order is None:
        g_b = np.ascontiguousarray(g_np.reshape(b_size, m, dim))
        vjp = curve_eval_vjp_batch(knots_np, deg, p_b, u_s, g_b, weights=w_in)
    else:
        g_b = np.ascontiguousarray(g_np.reshape(b_size, m, order + 1, dim))
        vjp = curve_eval_ders_vjp_batch(knots_np, deg, p_b, u_s, order, g_b, weights=w_in)
    gp_full = vjp.grad_ctrlpts.reshape(*batch, n_ctrl, dim)
    if vjp.grad_weights is None or w_shape is None:
        gw_out = None
    elif shared_w:
        gw_out = np.ascontiguousarray(vjp.grad_weights.reshape(w_shape), dtype=np.float64)
    else:
        gw_out = _reduce_broadcast_grad(vjp.grad_weights.reshape(*batch, n_ctrl), w_shape)
    return vjp.grad_u, _reduce_broadcast_grad(gp_full, p_shape), gw_out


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
            u_s, v_s, nu, nv, dim, w_np, shared_w, ku_np, kv_np, pu, pv, is_grid, p_np
        )
        tail = (mu, mv, dim) if is_grid else (mu, dim)
        return np.empty((*batch, *tail), dtype=np.float64)
    p_b = np.ascontiguousarray(
        np.broadcast_to(p_np, (*batch, nu, nv, dim)).reshape(b_size, nu, nv, dim)
    )
    w_in = (
        None
        if w_np is None
        else (
            np.ascontiguousarray(w_np.reshape(nu, nv))
            if shared_w
            else np.ascontiguousarray(
                np.broadcast_to(w_np, (*batch, nu, nv)).reshape(b_size, nu, nv)
            )
        )
    )
    if is_grid:
        return eval_surfaces_grid_batch(
            ku_np, kv_np, pu, pv, p_b, u_s, v_s, weights=w_in
        ).reshape(*batch, mu, mv, dim)
    return eval_surfaces_batch(ku_np, kv_np, pu, pv, p_b, u_s, v_s, weights=w_in).reshape(
        *batch, mu, dim
    )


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
    p_b = np.ascontiguousarray(
        np.broadcast_to(p_np, (*batch, nu, nv, dim)).reshape(b_size, nu, nv, dim)
    )
    w_in = (
        None
        if w_np is None
        else (
            np.ascontiguousarray(w_np.reshape(nu, nv))
            if shared_w
            else np.ascontiguousarray(
                np.broadcast_to(w_np, (*batch, nu, nv)).reshape(b_size, nu, nv)
            )
        )
    )
    if is_grid:
        g_b = np.ascontiguousarray(g_np.reshape(b_size, mu, mv, dim))
        vjp = surface_eval_grid_vjp_batch(
            ku_np, kv_np, pu, pv, p_b, u_s, v_s, g_b, weights=w_in
        )
    else:
        g_b = np.ascontiguousarray(g_np.reshape(b_size, mu, dim))
        vjp = surface_eval_vjp_batch(ku_np, kv_np, pu, pv, p_b, u_s, v_s, g_b, weights=w_in)
    gp_full = vjp.grad_ctrlpts.reshape(*batch, nu, nv, dim)
    if vjp.grad_weights is None or w_shape is None:
        gw_out = None
    elif shared_w:
        gw_out = np.ascontiguousarray(vjp.grad_weights.reshape(w_shape), dtype=np.float64)
    else:
        gw_out = _reduce_broadcast_grad(vjp.grad_weights.reshape(*batch, nu, nv), w_shape)
    return vjp.grad_u, vjp.grad_v, _reduce_broadcast_grad(gp_full, p_shape), gw_out


def _use_host_fallback(axes, ctrlpts, weights):
    if _common._has_local_cpu():
        return True

    def on_host(x):
        return isinstance(x, np.ndarray) or (
            not isinstance(x, jax.core.Tracer)
            and x.is_fully_addressable
            and all(d.platform == "cpu" for d in x.devices())
        )

    for x, knots, degree in axes:
        if on_host(x) and 0 <= degree < len(knots):
            samples = _snap_params_to_domain(_host_f64(x), knots, degree, x.dtype)
            lo, hi = knots[degree], knots[-degree - 1]
            if not np.all((samples >= lo) & (samples <= hi)):
                raise DomainError(f"DomainError: parameter outside the valid domain [{lo}, {hi}]")
    for x, name in ((ctrlpts, "ctrlpts"), (weights, "weights")):
        if x is not None and on_host(x):
            _check_concrete_array_host(x, name)
    return False


def _resident_inputs(u, knots):
    if u.ndim >= 2 or isinstance(knots, PreparedCurveKnots):
        return True
    if isinstance(knots, jax.Array):
        return knots.ndim >= 2
    return np.asarray(knots, dtype=object).ndim >= 2


def _curve_knots_1d(knots, degree):
    if isinstance(knots, jax.Array):
        if jnp.issubdtype(knots.dtype, jnp.floating):
            return _as_f64_1d(knots)
        if not jnp.issubdtype(knots.dtype, jnp.integer):
            raise TypeError("expected real knots")
        knots = np.asarray(knots)
    return host_knots(knots, degree, np.float64)


def eval_curve(
    u: jax.Array,
    ctrlpts: jax.Array,
    knots: npt.ArrayLike,
    degree: int,
    weights: jax.Array | None = None,
) -> jax.Array:
    if _resident_inputs(u, knots):
        return _resident_curve(u, ctrlpts, knots, degree, None, weights)
    _require_ndim(u, 1, "u")
    _require_min_ndim(ctrlpts, 2, "ctrlpts")
    if weights is not None:
        _require_min_ndim(weights, 1, "weights")
    deg = int(degree)
    knots_np = _curve_knots_1d(knots, deg)
    out_dtype = _promote_jax_dtype(u, ctrlpts, weights)
    u = _ensure_float_array(u, out_dtype)
    ctrlpts = _ensure_float_array(ctrlpts, out_dtype)
    if weights is not None:
        weights = _ensure_float_array(weights, out_dtype)
    m = u.shape[0]
    p_shape = ctrlpts.shape
    w_shape = None if weights is None else weights.shape
    batch, shared_w = _broadcast_np_batch(p_shape, w_shape, 2)
    out_shape = (*batch, m, p_shape[-1])
    if m == 0 or math.prod(batch) == 0:
        _check_empty_curve_jax(u, ctrlpts, weights, w_shape, shared_w, knots_np, deg)
        return jnp.empty(out_shape, dtype=out_dtype)

    has_cpu = _use_host_fallback(((u, knots_np, deg),), ctrlpts, weights)
    return _run_curve(u, ctrlpts, weights, knots_np.tobytes(), deg, None, has_cpu)


def eval_curve_ders(
    u: jax.Array,
    ctrlpts: jax.Array,
    knots: npt.ArrayLike,
    degree: int,
    order: int = 1,
    weights: jax.Array | None = None,
) -> jax.Array:
    if _resident_inputs(u, knots):
        if order is None:
            raise ValueError("order must be a nonnegative integer")
        return _resident_curve(u, ctrlpts, knots, degree, order, weights)
    _require_ndim(u, 1, "u")
    _require_min_ndim(ctrlpts, 2, "ctrlpts")
    if weights is not None:
        _require_min_ndim(weights, 1, "weights")
    deg = int(degree)
    knots_np = _curve_knots_1d(knots, deg)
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
    if k_order < 0:
        raise ValueError(f"order must be non-negative, got {k_order}")
    out_shape = (*batch, m, k_order + 1, p_shape[-1])
    if m == 0 or math.prod(batch) == 0:
        _check_empty_curve_jax(u, ctrlpts, weights, w_shape, shared_w, knots_np, deg, k_order)
        return jnp.empty(out_shape, dtype=out_dtype)

    has_cpu = _use_host_fallback(((u, knots_np, deg),), ctrlpts, weights)
    return _run_curve(u, ctrlpts, weights, knots_np.tobytes(), deg, k_order, has_cpu)


@partial(jax.jit, static_argnums=(3, 4, 5, 6))
def _run_curve(u, ctrlpts, weights, raw_knots, deg, order, has_cpu):
    knots = np.frombuffer(raw_knots, dtype=np.float64)

    def native(x, p, w):
        return _curve_callback(x, p, w, knots, deg, order)

    return _dispatch(u, ctrlpts, weights, knots, deg, order, native, has_cpu)


def _curve_callback(u, ctrlpts, weights, knots_np, deg, k_order):
    m = u.shape[0]
    p_shape = ctrlpts.shape
    w_shape = None if weights is None else weights.shape
    out_dtype = _promote_jax_dtype(u, ctrlpts, weights)
    batch, shared_w = _broadcast_np_batch(p_shape, w_shape, 2)
    tail = (m, p_shape[-1]) if k_order is None else (m, k_order + 1, p_shape[-1])
    out_shape = (*batch, *tail)
    # A pure callback can disappear when the caller discards its result.
    # Reuse the effectful empty-output checks on the fallback branch only.
    if any(isinstance(t, jax.core.Tracer) for t in (u, ctrlpts, weights)):
        _check_empty_curve_jax(u, ctrlpts, weights, w_shape, shared_w, knots_np, deg, k_order)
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
    dim = p_shape[-1]
    out_shape = (*batch, m, dim)
    if m == 0 or v.shape[0] == 0 or math.prod(batch) == 0:
        _check_empty_surface_jax(
            u, v, ctrlpts, weights, w_shape, shared_w, ku_np, kv_np, pu, pv, False
        )
        return jnp.empty(out_shape, dtype=out_dtype)

    if u.shape != v.shape:
        raise ValueError(f"expected len(u) == len(v), got {m} vs {v.shape[0]}")
    has_cpu = _use_host_fallback(((u, ku_np, pu), (v, kv_np, pv)), ctrlpts, weights)
    return _run_paired(u, v, ctrlpts, weights, ku_np.tobytes(), kv_np.tobytes(), pu, pv, has_cpu)


@partial(jax.jit, static_argnums=(4, 5, 6, 7, 8))
def _run_paired(u, v, ctrlpts, weights, raw_u, raw_v, pu, pv, has_cpu):
    ku_np = np.frombuffer(raw_u, dtype=np.float64)
    kv_np = np.frombuffer(raw_v, dtype=np.float64)

    def native(x, y, p, w):
        return _paired_callback(x, y, p, w, ku_np, kv_np, pu, pv)

    return _paired(u, v, ctrlpts, weights, ku_np, kv_np, pu, pv, native, has_cpu)


def _paired_callback(u, v, ctrlpts, weights, ku_np, kv_np, pu, pv):
    m = u.shape[0]
    p_shape = ctrlpts.shape
    w_shape = None if weights is None else weights.shape
    batch, shared_w = _broadcast_np_batch(p_shape, w_shape, 3)
    out_shape = (*batch, m, p_shape[-1])
    out_dtype = _promote_jax_dtype(u, v, ctrlpts, weights)
    _check_empty_surface_jax(
        u, v, ctrlpts, weights, w_shape, shared_w, ku_np, kv_np, pu, pv, False
    )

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
    dim = p_shape[-1]
    if dim == 0:
        raise NurbsError("spatial dimension must be at least 1, got 0")
    out_shape = (*batch, mu, mv, dim)
    # A zero-sized pure_callback result can be elided even when the other
    # axis still has parameters to validate.
    if mu == 0 or mv == 0 or math.prod(batch) == 0:
        _check_empty_surface_jax(
            us, vs, ctrlpts, weights, w_shape, shared_w, ku_np, kv_np, pu, pv, True
        )
        return jnp.empty(out_shape, dtype=out_dtype)

    has_cpu = _use_host_fallback(((us, ku_np, pu), (vs, kv_np, pv)), ctrlpts, weights)
    return _run_grid(us, vs, ctrlpts, weights, ku_np.tobytes(), kv_np.tobytes(), pu, pv, has_cpu)


@partial(jax.jit, static_argnums=(4, 5, 6, 7, 8))
def _run_grid(us, vs, ctrlpts, weights, raw_u, raw_v, pu, pv, has_cpu):
    ku_np = np.frombuffer(raw_u, dtype=np.float64)
    kv_np = np.frombuffer(raw_v, dtype=np.float64)

    def native(x, y, p, w):
        return _grid_callback(x, y, p, w, ku_np, kv_np, pu, pv)

    return _grid(us, vs, ctrlpts, weights, ku_np, kv_np, pu, pv, native, has_cpu)


def _grid_callback(us, vs, ctrlpts, weights, ku_np, kv_np, pu, pv):
    mu, mv = us.shape[0], vs.shape[0]
    p_shape = ctrlpts.shape
    w_shape = None if weights is None else weights.shape
    batch, shared_w = _broadcast_np_batch(p_shape, w_shape, 3)
    out_shape = (*batch, mu, mv, p_shape[-1])
    out_dtype = _promote_jax_dtype(us, vs, ctrlpts, weights)
    _check_empty_surface_jax(
        us, vs, ctrlpts, weights, w_shape, shared_w, ku_np, kv_np, pu, pv, True
    )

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
