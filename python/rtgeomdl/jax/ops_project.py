from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from rtgeomdl._core import NurbsError
from rtgeomdl._diff_common import (
    broadcast_project_shapes as _broadcast_project_shapes,
    host_project_curve_backward as _host_project_curve_backward,
    host_project_curve_forward as _host_project_curve_forward,
    host_project_surface_backward as _host_project_surface_backward,
    host_project_surface_forward as _host_project_surface_forward,
)
from rtgeomdl.jax._common import (
    _as_f64_1d,
    _as_f64_nd,
    _cast_out,
    _check_concrete_array_host,
    _check_device_project_args_jax,
    _check_empty_project_curve_jax,
    _check_empty_project_surface_jax,
    _check_static_project_curve_jax,
    _check_static_project_surface_jax,
    _ensure_float_array,
    _host_f64,
    _pack_f64,
    _promote_jax_dtype,
    _pure_callback,
    _unpack_f64,
)


from rtgeomdl.jax._device_project import (
    can_use_device_project_curve as _can_use_device_project_curve,
    can_use_device_project_surface as _can_use_device_project_surface,
    project_curve_device as _project_curve_device,
    project_surface_device as _project_surface_device,
)


def _prepare_projection_targets(
    targets: jax.Array, ctrlpts: jax.Array, *inputs: jax.Array | None, surface: bool
) -> tuple[jax.Array, jax.Array | None]:
    traced = any(isinstance(x, jax.core.Tracer) for x in (targets, ctrlpts, *inputs))
    if not traced and isinstance(targets, np.ndarray):
        _check_concrete_array_host(targets, "target_point")
        return targets, None
    valid = jnp.all(jnp.isfinite(targets), axis=-1)
    if traced or isinstance(valid, jax.core.Tracer):
        p0 = ctrlpts[..., 0, 0, :] if surface else ctrlpts[..., 0, :]
        anchor = jax.lax.stop_gradient(jnp.where(jnp.isfinite(p0), p0, 0.0))
        return jnp.where(valid[..., None], targets, anchor[..., None, :]), valid
    if not bool(jnp.all(valid)):
        raise NurbsError("non-finite value encountered in target_point")
    return targets, None


def _mask_projection_rows(result: Any, valid: jax.Array | None) -> Any:
    if valid is None:
        return result
    if not isinstance(result, tuple):
        return jnp.where(valid, result, jnp.nan)
    *params, points, dist = result
    return (
        *(jnp.where(valid, value, jnp.nan) for value in params),
        jnp.where(valid[..., None], points, jnp.nan),
        jnp.where(valid, dist, jnp.nan),
    )


def _prepare_init_u_jax(
    init_u: npt.ArrayLike | None, out_dtype: Any
) -> tuple[np.ndarray | None, jax.Array | None, tuple[int, ...] | None]:
    if init_u is None:
        return None, None, None
    if isinstance(init_u, jax.Array):
        if jnp.issubdtype(init_u.dtype, jnp.complexfloating) or init_u.dtype == jnp.bool_:
            raise TypeError(f"expected real numeric dtype for `init_u`, got {init_u.dtype}")
        if init_u.ndim < 1:
            raise ValueError(f"expected `init_u` with ndim >= 1, got shape {init_u.shape}")
        dev_u = _ensure_float_array(jax.lax.stop_gradient(init_u), out_dtype)
        return None, dev_u, tuple(dev_u.shape)
    arr = _as_f64_nd(init_u, "init_u")
    return arr, None, arr.shape


def _project_curve_impl(
    targets: jax.Array,
    ctrlpts: jax.Array,
    knots: npt.ArrayLike,
    degree: int,
    weights: jax.Array | None,
    *,
    squared: bool,
    init_u: npt.ArrayLike | None,
    point_tol: float | None,
    cosine_tol: float,
    max_iter: int,
    distance_only: bool,
) -> Any:
    knots_np = _as_f64_1d(knots)
    deg = int(degree)
    sq = bool(squared)
    p_tol = None if point_tol is None else float(point_tol)
    c_tol, m_iter = float(cosine_tol), int(max_iter)
    out_dtype = _promote_jax_dtype(targets, ctrlpts, weights)
    init_static, init_traced, init_shape = _prepare_init_u_jax(init_u, out_dtype)
    targets = _ensure_float_array(targets, out_dtype)
    ctrlpts = _ensure_float_array(ctrlpts, out_dtype)
    if weights is not None:
        weights = _ensure_float_array(weights, out_dtype)

    t_shape = tuple(targets.shape)
    p_shape = tuple(ctrlpts.shape)
    w_shape = None if weights is None else tuple(weights.shape)
    batch, shared_geom = _broadcast_project_shapes(t_shape, p_shape, w_shape, 2, init_shape)
    m, dim = t_shape[-2], t_shape[-1]
    u_shape = (*batch, m)
    pts_shape = (*batch, m, dim)
    packed_shape = (*batch, m, 2)

    if m == 0 or (batch and math.prod(batch) == 0):
        _check_empty_project_curve_jax(
            targets, ctrlpts, weights, init_static, init_traced, knots_np, deg, p_tol, c_tol, m_iter
        )
        if distance_only:
            return jnp.empty(u_shape, dtype=out_dtype)
        return (
            jnp.empty(u_shape, dtype=out_dtype),
            jnp.empty(pts_shape, dtype=out_dtype),
            jnp.empty(u_shape, dtype=out_dtype),
        )
    if (
        (init_static is None or bool(np.all(np.isfinite(init_static))))
        and _can_use_device_project_curve(
            knots_np, deg, p_shape[-2], dim, out_dtype, p_tol, c_tol, m_iter
        )
    ):
        _check_device_project_args_jax(
            (
                (jax.lax.stop_gradient(targets), "target_point"),
                (ctrlpts, "ctrlpts"),
                (weights, "weights"),
                (init_traced, "init_u"),
            )
        )
        u0_arg = (
            init_traced
            if init_traced is not None
            else (None if init_static is None else jnp.asarray(init_static, dtype=out_dtype))
        )
        targets, valid = _prepare_projection_targets(
            targets, ctrlpts, weights, init_traced, surface=False
        )
        result = _project_curve_device(
            targets,
            ctrlpts,
            knots_np,
            deg,
            weights,
            u0_arg,
            squared=sq,
            point_tol=p_tol,
            cosine_tol=c_tol,
            max_iter=m_iter,
            distance_only=distance_only,
            batch=batch,
            shared_geom=shared_geom,
            out_dtype=out_dtype,
        )
        return _mask_projection_rows(result, valid)
    _check_static_project_curve_jax(
        targets, ctrlpts, weights, init_static, init_traced, knots_np, deg, p_tol, c_tol, m_iter
    )

    def _run_proj(
        t_h: Any, p_h: Any, w_h: Any | None, u0_h: Any | None
    ) -> tuple[np.ndarray, ...]:
        u0_np = init_static if u0_h is None else _host_f64(u0_h)
        params_np, points_np, d_out, _ = _host_project_curve_forward(
            _host_f64(t_h),
            _host_f64(p_h),
            None if w_h is None else _host_f64(w_h),
            knots_np,
            deg,
            sq,
            u0_np,
            p_tol,
            c_tol,
            m_iter,
            batch,
            shared_geom,
        )
        if distance_only:
            return _cast_out(d_out, out_dtype), _pack_f64(params_np)
        return (
            _cast_out(params_np, out_dtype),
            _cast_out(points_np, out_dtype),
            _cast_out(d_out, out_dtype),
            _pack_f64(params_np),
        )

    def _run_bwd(
        t_h: Any,
        p_h: Any,
        w_h: Any | None,
        u_h: Any,
        gu_h: Any | None,
        gp_h: Any | None,
        gd_h: Any | None,
        t_dt: Any,
        p_dt: Any,
        w_dt: Any | None,
    ) -> tuple[np.ndarray, ...]:
        gt, gp, gw = _host_project_curve_backward(
            _host_f64(t_h),
            _host_f64(p_h),
            None if w_h is None else _host_f64(w_h),
            _unpack_f64(u_h),
            knots_np,
            deg,
            sq,
            batch,
            shared_geom,
            None,
            grad_u=None if gu_h is None else _host_f64(gu_h),
            grad_points=None if gp_h is None else _host_f64(gp_h),
            grad_dist=None if gd_h is None else _host_f64(gd_h),
            distance_only=distance_only,
        )
        if w_dt is None:
            return _cast_out(gt, t_dt), _cast_out(gp, p_dt)
        assert gw is not None
        return _cast_out(gt, t_dt), _cast_out(gp, p_dt), _cast_out(gw, w_dt)

    if distance_only:
        out_struct: Any = jax.ShapeDtypeStruct(u_shape, out_dtype)
        fwd_structs: Any = (out_struct, jax.ShapeDtypeStruct(packed_shape, jnp.uint32))
    else:
        out_struct = (
            jax.ShapeDtypeStruct(u_shape, out_dtype),
            jax.ShapeDtypeStruct(pts_shape, out_dtype),
            jax.ShapeDtypeStruct(u_shape, out_dtype),
        )
        fwd_structs = (*out_struct, jax.ShapeDtypeStruct(packed_shape, jnp.uint32))

    if weights is None and init_traced is None:

        @jax.custom_vjp
        def _fn(t_in: jax.Array, p_in: jax.Array) -> Any:
            if distance_only:
                return _pure_callback(
                    lambda t_h, p_h: _run_proj(t_h, p_h, None, None)[0], out_struct, t_in, p_in
                )
            return _pure_callback(
                lambda t_h, p_h: _run_proj(t_h, p_h, None, None)[:3], out_struct, t_in, p_in
            )

        def _fwd(t_in: jax.Array, p_in: jax.Array) -> Any:
            res = _pure_callback(
                lambda t_h, p_h: _run_proj(t_h, p_h, None, None), fwd_structs, t_in, p_in
            )
            if distance_only:
                return res[0], (t_in, p_in, res[1])
            return res[:3], (t_in, p_in, res[3])

        def _bwd(res: Any, g: Any) -> tuple[jax.Array, jax.Array]:
            t_in, p_in, u_packed = res
            bwd_structs = (
                jax.ShapeDtypeStruct(t_shape, t_in.dtype),
                jax.ShapeDtypeStruct(p_shape, p_in.dtype),
            )
            if distance_only:
                return _pure_callback(
                    lambda t_h, p_h, u_h, gd_h: _run_bwd(
                        t_h, p_h, None, u_h, None, None, gd_h, t_in.dtype, p_in.dtype, None
                    ),
                    bwd_structs,
                    t_in,
                    p_in,
                    u_packed,
                    g,
                )
            g_u, g_pts, g_d = g
            return _pure_callback(
                lambda t_h, p_h, u_h, gu_h, gp_h, gd_h: _run_bwd(
                    t_h, p_h, None, u_h, gu_h, gp_h, gd_h, t_in.dtype, p_in.dtype, None
                ),
                bwd_structs,
                t_in,
                p_in,
                u_packed,
                g_u,
                g_pts,
                g_d,
            )

        _fn.defvjp(_fwd, _bwd)
        return _fn(targets, ctrlpts)

    if weights is not None and init_traced is None:
        assert w_shape is not None

        @jax.custom_vjp
        def _fn_rat(t_in: jax.Array, p_in: jax.Array, w_in: jax.Array) -> Any:
            if distance_only:
                return _pure_callback(
                    lambda t_h, p_h, w_h: _run_proj(t_h, p_h, w_h, None)[0],
                    out_struct,
                    t_in,
                    p_in,
                    w_in,
                )
            return _pure_callback(
                lambda t_h, p_h, w_h: _run_proj(t_h, p_h, w_h, None)[:3],
                out_struct,
                t_in,
                p_in,
                w_in,
            )

        def _fwd_rat(t_in: jax.Array, p_in: jax.Array, w_in: jax.Array) -> Any:
            res = _pure_callback(
                lambda t_h, p_h, w_h: _run_proj(t_h, p_h, w_h, None), fwd_structs, t_in, p_in, w_in
            )
            if distance_only:
                return res[0], (t_in, p_in, w_in, res[1])
            return res[:3], (t_in, p_in, w_in, res[3])

        def _bwd_rat(res: Any, g: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
            t_in, p_in, w_in, u_packed = res
            bwd_structs = (
                jax.ShapeDtypeStruct(t_shape, t_in.dtype),
                jax.ShapeDtypeStruct(p_shape, p_in.dtype),
                jax.ShapeDtypeStruct(w_shape, w_in.dtype),
            )
            if distance_only:
                return _pure_callback(
                    lambda t_h, p_h, w_h, u_h, gd_h: _run_bwd(
                        t_h, p_h, w_h, u_h, None, None, gd_h, t_in.dtype, p_in.dtype, w_in.dtype
                    ),
                    bwd_structs,
                    t_in,
                    p_in,
                    w_in,
                    u_packed,
                    g,
                )
            g_u, g_pts, g_d = g
            return _pure_callback(
                lambda t_h, p_h, w_h, u_h, gu_h, gp_h, gd_h: _run_bwd(
                    t_h, p_h, w_h, u_h, gu_h, gp_h, gd_h, t_in.dtype, p_in.dtype, w_in.dtype
                ),
                bwd_structs,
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

    assert init_traced is not None
    if weights is None:

        @jax.custom_vjp
        def _fn_u0(t_in: jax.Array, p_in: jax.Array, u0_in: jax.Array) -> Any:
            if distance_only:
                return _pure_callback(
                    lambda t_h, p_h, u0_h: _run_proj(t_h, p_h, None, u0_h)[0],
                    out_struct,
                    t_in,
                    p_in,
                    u0_in,
                )
            return _pure_callback(
                lambda t_h, p_h, u0_h: _run_proj(t_h, p_h, None, u0_h)[:3],
                out_struct,
                t_in,
                p_in,
                u0_in,
            )

        def _fwd_u0(t_in: jax.Array, p_in: jax.Array, u0_in: jax.Array) -> Any:
            res = _pure_callback(
                lambda t_h, p_h, u0_h: _run_proj(t_h, p_h, None, u0_h),
                fwd_structs,
                t_in,
                p_in,
                u0_in,
            )
            if distance_only:
                return res[0], (t_in, p_in, u0_in, res[1])
            return res[:3], (t_in, p_in, u0_in, res[3])

        def _bwd_u0(res: Any, g: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
            t_in, p_in, u0_in, u_packed = res
            bwd_structs = (
                jax.ShapeDtypeStruct(t_shape, t_in.dtype),
                jax.ShapeDtypeStruct(p_shape, p_in.dtype),
            )
            if distance_only:
                gt, gp = _pure_callback(
                    lambda t_h, p_h, u_h, gd_h: _run_bwd(
                        t_h, p_h, None, u_h, None, None, gd_h, t_in.dtype, p_in.dtype, None
                    ),
                    bwd_structs,
                    t_in,
                    p_in,
                    u_packed,
                    g,
                )
            else:
                g_u, g_pts, g_d = g
                gt, gp = _pure_callback(
                    lambda t_h, p_h, u_h, gu_h, gp_h, gd_h: _run_bwd(
                        t_h, p_h, None, u_h, gu_h, gp_h, gd_h, t_in.dtype, p_in.dtype, None
                    ),
                    bwd_structs,
                    t_in,
                    p_in,
                    u_packed,
                    g_u,
                    g_pts,
                    g_d,
                )
            return gt, gp, jnp.zeros_like(u0_in)

        _fn_u0.defvjp(_fwd_u0, _bwd_u0)
        return _fn_u0(targets, ctrlpts, init_traced)

    assert w_shape is not None

    @jax.custom_vjp
    def _fn_rat_u0(t_in: jax.Array, p_in: jax.Array, w_in: jax.Array, u0_in: jax.Array) -> Any:
        if distance_only:
            return _pure_callback(
                lambda t_h, p_h, w_h, u0_h: _run_proj(t_h, p_h, w_h, u0_h)[0],
                out_struct,
                t_in,
                p_in,
                w_in,
                u0_in,
            )
        return _pure_callback(
            lambda t_h, p_h, w_h, u0_h: _run_proj(t_h, p_h, w_h, u0_h)[:3],
            out_struct,
            t_in,
            p_in,
            w_in,
            u0_in,
        )

    def _fwd_rat_u0(t_in: jax.Array, p_in: jax.Array, w_in: jax.Array, u0_in: jax.Array) -> Any:
        res = _pure_callback(_run_proj, fwd_structs, t_in, p_in, w_in, u0_in)
        if distance_only:
            return res[0], (t_in, p_in, w_in, u0_in, res[1])
        return res[:3], (t_in, p_in, w_in, u0_in, res[3])

    def _bwd_rat_u0(res: Any, g: Any) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        t_in, p_in, w_in, u0_in, u_packed = res
        bwd_structs = (
            jax.ShapeDtypeStruct(t_shape, t_in.dtype),
            jax.ShapeDtypeStruct(p_shape, p_in.dtype),
            jax.ShapeDtypeStruct(w_shape, w_in.dtype),
        )
        if distance_only:
            gt, gp, gw = _pure_callback(
                lambda t_h, p_h, w_h, u_h, gd_h: _run_bwd(
                    t_h, p_h, w_h, u_h, None, None, gd_h, t_in.dtype, p_in.dtype, w_in.dtype
                ),
                bwd_structs,
                t_in,
                p_in,
                w_in,
                u_packed,
                g,
            )
        else:
            g_u, g_pts, g_d = g
            gt, gp, gw = _pure_callback(
                lambda t_h, p_h, w_h, u_h, gu_h, gp_h, gd_h: _run_bwd(
                    t_h, p_h, w_h, u_h, gu_h, gp_h, gd_h, t_in.dtype, p_in.dtype, w_in.dtype
                ),
                bwd_structs,
                t_in,
                p_in,
                w_in,
                u_packed,
                g_u,
                g_pts,
                g_d,
            )
        return gt, gp, gw, jnp.zeros_like(u0_in)

    _fn_rat_u0.defvjp(_fwd_rat_u0, _bwd_rat_u0)
    return _fn_rat_u0(targets, ctrlpts, weights, init_traced)


def _project_surface_impl(
    targets: jax.Array,
    ctrlpts: jax.Array,
    knots_u: npt.ArrayLike,
    knots_v: npt.ArrayLike,
    degree_u: int,
    degree_v: int,
    weights: jax.Array | None,
    *,
    squared: bool,
    point_tol: float | None,
    cosine_tol: float,
    max_iter: int,
    distance_only: bool,
) -> Any:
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

    t_shape = tuple(targets.shape)
    p_shape = tuple(ctrlpts.shape)
    w_shape = None if weights is None else tuple(weights.shape)
    batch, shared_geom = _broadcast_project_shapes(t_shape, p_shape, w_shape, 3)
    m, dim = t_shape[-2], t_shape[-1]
    u_shape = (*batch, m)
    pts_shape = (*batch, m, dim)
    packed_shape = (*batch, m, 2)

    if m == 0 or (batch and math.prod(batch) == 0):
        _check_empty_project_surface_jax(
            targets, ctrlpts, weights, ku_np, kv_np, pu, pv, p_tol, c_tol, m_iter
        )
        if distance_only:
            return jnp.empty(u_shape, dtype=out_dtype)
        return (
            jnp.empty(u_shape, dtype=out_dtype),
            jnp.empty(u_shape, dtype=out_dtype),
            jnp.empty(pts_shape, dtype=out_dtype),
            jnp.empty(u_shape, dtype=out_dtype),
        )
    if _can_use_device_project_surface(
        ku_np, kv_np, pu, pv, p_shape[-3], p_shape[-2], dim, out_dtype, p_tol, c_tol, m_iter
    ):
        _check_device_project_args_jax(
            (
                (jax.lax.stop_gradient(targets), "target_point"),
                (ctrlpts, "ctrlpts"),
                (weights, "weights"),
            )
        )
        targets, valid = _prepare_projection_targets(targets, ctrlpts, weights, surface=True)
        result = _project_surface_device(
            targets,
            ctrlpts,
            ku_np,
            kv_np,
            pu,
            pv,
            weights,
            squared=sq,
            point_tol=p_tol,
            cosine_tol=c_tol,
            max_iter=m_iter,
            distance_only=distance_only,
            batch=batch,
            shared_geom=shared_geom,
            out_dtype=out_dtype,
        )
        return _mask_projection_rows(result, valid)
    _check_static_project_surface_jax(
        targets, ctrlpts, weights, ku_np, kv_np, pu, pv, p_tol, c_tol, m_iter
    )

    def _run_proj(t_h: Any, p_h: Any, w_h: Any | None) -> tuple[np.ndarray, ...]:
        pu_np, pv_np, points_np, d_out, _ = _host_project_surface_forward(
            _host_f64(t_h),
            _host_f64(p_h),
            None if w_h is None else _host_f64(w_h),
            ku_np,
            kv_np,
            pu,
            pv,
            sq,
            p_tol,
            c_tol,
            m_iter,
            batch,
            shared_geom,
        )
        if distance_only:
            return _cast_out(d_out, out_dtype), _pack_f64(pu_np), _pack_f64(pv_np)
        return (
            _cast_out(pu_np, out_dtype),
            _cast_out(pv_np, out_dtype),
            _cast_out(points_np, out_dtype),
            _cast_out(d_out, out_dtype),
            _pack_f64(pu_np),
            _pack_f64(pv_np),
        )

    def _run_bwd(
        t_h: Any,
        p_h: Any,
        w_h: Any | None,
        u_h: Any,
        v_h: Any,
        gu_h: Any | None,
        gv_h: Any | None,
        gp_h: Any | None,
        gd_h: Any | None,
        t_dt: Any,
        p_dt: Any,
        w_dt: Any | None,
    ) -> tuple[np.ndarray, ...]:
        gt, gp, gw = _host_project_surface_backward(
            _host_f64(t_h),
            _host_f64(p_h),
            None if w_h is None else _host_f64(w_h),
            _unpack_f64(u_h),
            _unpack_f64(v_h),
            ku_np,
            kv_np,
            pu,
            pv,
            sq,
            batch,
            shared_geom,
            None,
            grad_u=None if gu_h is None else _host_f64(gu_h),
            grad_v=None if gv_h is None else _host_f64(gv_h),
            grad_points=None if gp_h is None else _host_f64(gp_h),
            grad_dist=None if gd_h is None else _host_f64(gd_h),
            distance_only=distance_only,
        )
        if w_dt is None:
            return _cast_out(gt, t_dt), _cast_out(gp, p_dt)
        assert gw is not None
        return _cast_out(gt, t_dt), _cast_out(gp, p_dt), _cast_out(gw, w_dt)

    if distance_only:
        out_struct: Any = jax.ShapeDtypeStruct(u_shape, out_dtype)
        fwd_structs: Any = (
            out_struct,
            jax.ShapeDtypeStruct(packed_shape, jnp.uint32),
            jax.ShapeDtypeStruct(packed_shape, jnp.uint32),
        )
    else:
        out_struct = (
            jax.ShapeDtypeStruct(u_shape, out_dtype),
            jax.ShapeDtypeStruct(u_shape, out_dtype),
            jax.ShapeDtypeStruct(pts_shape, out_dtype),
            jax.ShapeDtypeStruct(u_shape, out_dtype),
        )
        fwd_structs = (
            *out_struct,
            jax.ShapeDtypeStruct(packed_shape, jnp.uint32),
            jax.ShapeDtypeStruct(packed_shape, jnp.uint32),
        )

    if weights is None:

        @jax.custom_vjp
        def _fn(t_in: jax.Array, p_in: jax.Array) -> Any:
            if distance_only:
                return _pure_callback(
                    lambda t_h, p_h: _run_proj(t_h, p_h, None)[0], out_struct, t_in, p_in
                )
            return _pure_callback(
                lambda t_h, p_h: _run_proj(t_h, p_h, None)[:4], out_struct, t_in, p_in
            )

        def _fwd(t_in: jax.Array, p_in: jax.Array) -> Any:
            res = _pure_callback(
                lambda t_h, p_h: _run_proj(t_h, p_h, None), fwd_structs, t_in, p_in
            )
            if distance_only:
                return res[0], (t_in, p_in, res[1], res[2])
            return res[:4], (t_in, p_in, res[4], res[5])

        def _bwd(res: Any, g: Any) -> tuple[jax.Array, jax.Array]:
            t_in, p_in, u_packed, v_packed = res
            bwd_structs = (
                jax.ShapeDtypeStruct(t_shape, t_in.dtype),
                jax.ShapeDtypeStruct(p_shape, p_in.dtype),
            )
            if distance_only:
                return _pure_callback(
                    lambda t_h, p_h, u_h, v_h, gd_h: _run_bwd(
                        t_h, p_h, None, u_h, v_h, None, None, None, gd_h, t_in.dtype, p_in.dtype, None
                    ),
                    bwd_structs,
                    t_in,
                    p_in,
                    u_packed,
                    v_packed,
                    g,
                )
            g_u, g_v, g_pts, g_d = g
            return _pure_callback(
                lambda t_h, p_h, u_h, v_h, gu_h, gv_h, gp_h, gd_h: _run_bwd(
                    t_h, p_h, None, u_h, v_h, gu_h, gv_h, gp_h, gd_h, t_in.dtype, p_in.dtype, None
                ),
                bwd_structs,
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

    assert w_shape is not None

    @jax.custom_vjp
    def _fn_rat(t_in: jax.Array, p_in: jax.Array, w_in: jax.Array) -> Any:
        if distance_only:
            return _pure_callback(
                lambda t_h, p_h, w_h: _run_proj(t_h, p_h, w_h)[0], out_struct, t_in, p_in, w_in
            )
        return _pure_callback(
            lambda t_h, p_h, w_h: _run_proj(t_h, p_h, w_h)[:4], out_struct, t_in, p_in, w_in
        )

    def _fwd_rat(t_in: jax.Array, p_in: jax.Array, w_in: jax.Array) -> Any:
        res = _pure_callback(_run_proj, fwd_structs, t_in, p_in, w_in)
        if distance_only:
            return res[0], (t_in, p_in, w_in, res[1], res[2])
        return res[:4], (t_in, p_in, w_in, res[4], res[5])

    def _bwd_rat(res: Any, g: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
        t_in, p_in, w_in, u_packed, v_packed = res
        bwd_structs = (
            jax.ShapeDtypeStruct(t_shape, t_in.dtype),
            jax.ShapeDtypeStruct(p_shape, p_in.dtype),
            jax.ShapeDtypeStruct(w_shape, w_in.dtype),
        )
        if distance_only:
            return _pure_callback(
                lambda t_h, p_h, w_h, u_h, v_h, gd_h: _run_bwd(
                    t_h,
                    p_h,
                    w_h,
                    u_h,
                    v_h,
                    None,
                    None,
                    None,
                    gd_h,
                    t_in.dtype,
                    p_in.dtype,
                    w_in.dtype,
                ),
                bwd_structs,
                t_in,
                p_in,
                w_in,
                u_packed,
                v_packed,
                g,
            )
        g_u, g_v, g_pts, g_d = g
        return _pure_callback(
            lambda t_h, p_h, w_h, u_h, v_h, gu_h, gv_h, gp_h, gd_h: _run_bwd(
                t_h,
                p_h,
                w_h,
                u_h,
                v_h,
                gu_h,
                gv_h,
                gp_h,
                gd_h,
                t_in.dtype,
                p_in.dtype,
                w_in.dtype,
            ),
            bwd_structs,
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
    return _project_curve_impl(
        targets,
        ctrlpts,
        knots,
        degree,
        weights,
        squared=squared,
        init_u=init_u,
        point_tol=point_tol,
        cosine_tol=cosine_tol,
        max_iter=max_iter,
        distance_only=True,
    )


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
    return _project_surface_impl(
        targets,
        ctrlpts,
        knots_u,
        knots_v,
        degree_u,
        degree_v,
        weights,
        squared=squared,
        point_tol=point_tol,
        cosine_tol=cosine_tol,
        max_iter=max_iter,
        distance_only=True,
    )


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
    return _project_curve_impl(
        targets,
        ctrlpts,
        knots,
        degree,
        weights,
        squared=squared_dist,
        init_u=init_u,
        point_tol=point_tol,
        cosine_tol=cosine_tol,
        max_iter=max_iter,
        distance_only=False,
    )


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
    return _project_surface_impl(
        targets,
        ctrlpts,
        knots_u,
        knots_v,
        degree_u,
        degree_v,
        weights,
        squared=squared_dist,
        point_tol=point_tol,
        cosine_tol=cosine_tol,
        max_iter=max_iter,
        distance_only=False,
    )
