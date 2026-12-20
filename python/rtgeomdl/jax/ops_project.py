from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from rtgeomdl._core import (
    NurbsCurve,
    NurbsSurface,
    project_curve_distance_vjp,
    project_curve_vjp,
    project_surface_distance_vjp,
    project_surface_vjp,
)
from rtgeomdl.jax._common import (
    _as_f64_1d,
    _cast_out,
    _ensure_float_array,
    _host_f64,
    _pack_f64,
    _promote_jax_dtype,
    _pure_callback,
    _require_ndim,
    _unpack_f64,
)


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
