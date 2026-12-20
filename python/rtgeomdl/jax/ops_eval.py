from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from rtgeomdl._core import (
    NurbsCurve,
    NurbsSurface,
    curve_eval_ders_vjp,
    curve_eval_vjp,
    surface_eval_grid_vjp,
    surface_eval_vjp,
)
from rtgeomdl._diff_common import (
    reduce_broadcast_grad as _reduce_broadcast_grad,
    validate_empty_curve_batch as _validate_empty_curve_batch,
    validate_empty_surface_batch as _validate_empty_surface_batch,
)
from rtgeomdl.jax._common import (
    _as_f64_1d,
    _broadcast_np_batch,
    _cast_out,
    _check_empty_curve_jax,
    _check_empty_surface_jax,
    _ensure_float_array,
    _host_f64,
    _pack_f64,
    _promote_jax_dtype,
    _pure_callback,
    _require_min_ndim,
    _require_ndim,
    _snap_params_to_domain,
    _unpack_f64,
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
