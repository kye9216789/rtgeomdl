from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from rtgeomdl._core import CurveLsqDiffPlan, SurfaceLsqDiffPlan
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


from rtgeomdl.jax._device_lsq import (
    try_fit_curve_lsq_jax as _try_fit_curve_lsq_jax,
    try_fit_surface_lsq_jax as _try_fit_surface_lsq_jax,
)


def fit_curve_lsq_with_plan(points: jax.Array, plan: CurveLsqDiffPlan) -> jax.Array:
    out_dtype = _promote_jax_dtype(points)
    points = _ensure_float_array(points, out_dtype)
    device_out = _try_fit_curve_lsq_jax(points, plan, out_dtype)
    if device_out is not None:
        return device_out
    _require_ndim(points, 2, "points")
    m, dim = points.shape
    n_ctrl = plan.num_ctrlpts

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
    out_dtype = _promote_jax_dtype(grid)
    grid = _ensure_float_array(grid, out_dtype)
    device_out = _try_fit_surface_lsq_jax(grid, plan, out_dtype)
    if device_out is not None:
        return device_out
    _require_ndim(grid, 3, "grid")
    nu_pts, nv_pts, dim = grid.shape
    nu_c, nv_c = plan.num_ctrlpts_u, plan.num_ctrlpts_v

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
