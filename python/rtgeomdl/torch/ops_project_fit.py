from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

from rtgeomdl._core import (
    CurveLsqDiffPlan,
    SurfaceLsqDiffPlan,
)
from rtgeomdl._diff_common import (
    broadcast_project_shapes as _broadcast_project_shapes,
    host_project_curve_backward as _host_project_curve_backward,
    host_project_curve_forward as _host_project_curve_forward,
    host_project_surface_backward as _host_project_surface_backward,
    host_project_surface_forward as _host_project_surface_forward,
)
from rtgeomdl.torch._common import (
    _as_f64_1d,
    _as_f64_nd,
    _from_numpy_device_dtype,
    _from_numpy_like,
    _promote_dtypes,
    _reject_higher_order_autograd,
    _require_same_device,
    _snapshot_f64,
    _to_f64_numpy,
)
from rtgeomdl.torch._device_lsq import (
    try_fit_curve_lsq_device as _try_fit_curve_lsq_device,
    try_fit_surface_lsq_device as _try_fit_surface_lsq_device,
)
from rtgeomdl.torch._dynamic_project import project_pull, try_project
from rtgeomdl.torch._layer_policy import _is_compiling
from rtgeomdl.torch._surface_project import (
    surface_project_pull,
    try_project_surface,
)


def _projection_device(targets: Tensor) -> bool:
    return targets.is_cuda and not _is_compiling()


def _surface_projection_device(targets: Tensor) -> bool:
    return targets.device.type in ("cuda", "mps") and not _is_compiling()


def _saved_projection_param(values: np.ndarray, device: torch.device, dtype: torch.dtype) -> np.ndarray:
    # _from_numpy_device_dtype can expose writable batched parameters directly
    # to the caller. Read-only native outputs and converted outputs are isolated.
    if device.type == "cpu" and dtype == torch.float64 and values.flags.writeable:
        return values.copy()
    return values


def _require_converged_rows(
    op: str,
    converged: np.ndarray,
    grad_u: np.ndarray | None,
    grad_points: np.ndarray | None,
    grad_dist: np.ndarray | None,
) -> None:
    # Check before reducing broadcast axes. Opposite seeds must not cancel.
    if converged.all():
        return
    active = np.zeros_like(converged)
    if grad_u is not None:
        active |= grad_u != 0
    if grad_points is not None:
        active |= np.any(grad_points != 0, axis=-1)
    if grad_dist is not None:
        active |= grad_dist != 0
    active &= ~converged
    if active.any():
        index = tuple(map(int, np.unravel_index(active.argmax(), active.shape)))
        raise RuntimeError(
            f"{op} backward: projection did not converge at batch {index[:-1]}, "
            f"row {index[-1]}. Omit or change init_u or increase max_iter."
        )


class _ProjectCurveDistanceFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        targets: Tensor,
        ctrlpts: Tensor,
        weights: Tensor | None,
        knots_np: np.ndarray,
        degree: int,
        squared: bool,
        init_u_np: np.ndarray | None,
        point_tol: float | None,
        cosine_tol: float,
        max_iter: int,
    ) -> Tensor:
        _require_same_device(targets, ("ctrlpts", ctrlpts), ("weights", weights))
        out_dtype = _promote_dtypes(targets, ctrlpts, weights)
        batch, shared_geom = _broadcast_project_shapes(
            tuple(targets.shape),
            tuple(ctrlpts.shape),
            None if weights is None else tuple(weights.shape),
            2,
            None if init_u_np is None else init_u_np.shape,
        )
        if _projection_device(targets):
            result = try_project(
                ctx, targets, ctrlpts, weights, knots_np, degree, init_u_np,
                point_tol, cosine_tol, max_iter, batch, squared, out_dtype,
            )
            if result is not None:
                return result[2]
        t_np = _to_f64_numpy(targets)
        p_np = _to_f64_numpy(ctrlpts)
        w_np = _to_f64_numpy(weights) if weights is not None else None
        ctx.converged = np.empty((*batch, t_np.shape[-2]), dtype=np.bool_)
        line = degree == 1 and p_np.shape[-2] == 2 and w_np is not None
        ctx.default_rows = [] if line else None
        params_np, _, out_np, curves = _host_project_curve_forward(
            t_np,
            p_np,
            w_np,
            knots_np,
            degree,
            squared,
            init_u_np,
            point_tol,
            cosine_tol,
            max_iter,
            batch,
            shared_geom,
            converged_out=ctx.converged,
            default_rows=ctx.default_rows,
        )
        ctx.set_materialize_grads(False)
        ctx.curves = curves
        ctx.t_np = _snapshot_f64(t_np, targets)
        ctx.p_np = p_np
        ctx.w_np = w_np
        ctx.params_np = params_np
        ctx.knots_np = knots_np
        ctx.degree = degree
        ctx.squared = squared
        ctx.batch = batch
        ctx.shared_geom = shared_geom
        ctx.t_spec = (targets.device, targets.dtype)
        ctx.p_spec = (ctrlpts.device, ctrlpts.dtype)
        ctx.w_spec = None if weights is None else (weights.device, weights.dtype)
        return _from_numpy_device_dtype(out_np, targets.device, out_dtype)

    @staticmethod
    def backward(ctx: Any, grad_dist: Tensor | None) -> tuple[Tensor | None, ...]:
        _reject_higher_order_autograd("project_curve_distance")
        if grad_dist is None:
            return (None,) * 10
        device_solve = hasattr(ctx, "project_state")
        if device_solve:
            result = project_pull(ctx, None, None, grad_dist, distance_only=True)
            if result is not None:
                return result
        gd_np = _to_f64_numpy(grad_dist)
        # Only a native forward produces per-row convergence flags.
        if not device_solve:
            _require_converged_rows("project_curve_distance", ctx.converged, None, None, gd_np)
        gt_np, gp_np, gw_np = _host_project_curve_backward(
            ctx.t_np,
            ctx.p_np,
            ctx.w_np,
            ctx.params_np,
            ctx.knots_np,
            ctx.degree,
            ctx.squared,
            ctx.batch,
            ctx.shared_geom,
            ctx.curves,
            default_rows=None if device_solve else ctx.default_rows,
            grad_u=None,
            grad_points=None,
            grad_dist=gd_np,
            distance_only=True,
        )
        grad_t = (
            _from_numpy_device_dtype(gt_np, *ctx.t_spec) if ctx.needs_input_grad[0] else None
        )
        grad_p = (
            _from_numpy_device_dtype(gp_np, *ctx.p_spec) if ctx.needs_input_grad[1] else None
        )
        grad_w = None
        if ctx.w_spec is not None and ctx.needs_input_grad[2] and gw_np is not None:
            grad_w = _from_numpy_device_dtype(gw_np, *ctx.w_spec)
        return grad_t, grad_p, grad_w, None, None, None, None, None, None, None


class _ProjectSurfaceDistanceFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        targets: Tensor,
        ctrlpts: Tensor,
        weights: Tensor | None,
        knots_u_np: np.ndarray,
        knots_v_np: np.ndarray,
        degree_u: int,
        degree_v: int,
        squared: bool,
        point_tol: float | None,
        cosine_tol: float,
        max_iter: int,
    ) -> Tensor:
        _require_same_device(targets, ("ctrlpts", ctrlpts), ("weights", weights))
        out_dtype = _promote_dtypes(targets, ctrlpts, weights)
        batch, shared_geom = _broadcast_project_shapes(
            tuple(targets.shape),
            tuple(ctrlpts.shape),
            None if weights is None else tuple(weights.shape),
            3,
        )
        if _surface_projection_device(targets):
            result = try_project_surface(
                ctx,
                targets,
                ctrlpts,
                weights,
                knots_u_np,
                knots_v_np,
                degree_u,
                degree_v,
                point_tol,
                cosine_tol,
                max_iter,
                batch,
                shared_geom,
                squared,
                out_dtype,
            )
            if result is not None:
                return result[3]
        t_np = _to_f64_numpy(targets)
        p_np = _to_f64_numpy(ctrlpts)
        w_np = _to_f64_numpy(weights) if weights is not None else None
        pu_np, pv_np, _, out_np, surfs = _host_project_surface_forward(
            t_np,
            p_np,
            w_np,
            knots_u_np,
            knots_v_np,
            degree_u,
            degree_v,
            squared,
            point_tol,
            cosine_tol,
            max_iter,
            batch,
            shared_geom,
        )
        ctx.set_materialize_grads(False)
        ctx.surfs = surfs
        ctx.t_np = _snapshot_f64(t_np, targets)
        ctx.p_np = p_np
        ctx.w_np = w_np
        ctx.pu_np = pu_np
        ctx.pv_np = pv_np
        ctx.ku_np = knots_u_np
        ctx.kv_np = knots_v_np
        ctx.pu = degree_u
        ctx.pv = degree_v
        ctx.squared = squared
        ctx.batch = batch
        ctx.shared_geom = shared_geom
        ctx.t_spec = (targets.device, targets.dtype)
        ctx.p_spec = (ctrlpts.device, ctrlpts.dtype)
        ctx.w_spec = None if weights is None else (weights.device, weights.dtype)
        return _from_numpy_device_dtype(out_np, targets.device, out_dtype)

    @staticmethod
    def backward(ctx: Any, grad_dist: Tensor | None) -> tuple[Tensor | None, ...]:
        _reject_higher_order_autograd("project_surface_distance")
        if grad_dist is None:
            return (None,) * 11
        if hasattr(ctx, "surface_project_state"):
            result = surface_project_pull(
                ctx, None, None, None, grad_dist, distance_only=True
            )
            if result is not None:
                return result
        gd_np = _to_f64_numpy(grad_dist)
        gt_np, gp_np, gw_np = _host_project_surface_backward(
            ctx.t_np,
            ctx.p_np,
            ctx.w_np,
            ctx.pu_np,
            ctx.pv_np,
            ctx.ku_np,
            ctx.kv_np,
            ctx.pu,
            ctx.pv,
            ctx.squared,
            ctx.batch,
            ctx.shared_geom,
            ctx.surfs,
            grad_u=None,
            grad_v=None,
            grad_points=None,
            grad_dist=gd_np,
            distance_only=True,
        )
        grad_t = (
            _from_numpy_device_dtype(gt_np, *ctx.t_spec) if ctx.needs_input_grad[0] else None
        )
        grad_p = (
            _from_numpy_device_dtype(gp_np, *ctx.p_spec) if ctx.needs_input_grad[1] else None
        )
        grad_w = None
        if ctx.w_spec is not None and ctx.needs_input_grad[2] and gw_np is not None:
            grad_w = _from_numpy_device_dtype(gw_np, *ctx.w_spec)
        return grad_t, grad_p, grad_w, None, None, None, None, None, None, None, None


class _ProjectCurveFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        targets: Tensor,
        ctrlpts: Tensor,
        weights: Tensor | None,
        knots_np: np.ndarray,
        degree: int,
        squared_dist: bool,
        init_u_np: np.ndarray | None,
        point_tol: float | None,
        cosine_tol: float,
        max_iter: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        _require_same_device(targets, ("ctrlpts", ctrlpts), ("weights", weights))
        out_dtype = _promote_dtypes(targets, ctrlpts, weights)
        batch, shared_geom = _broadcast_project_shapes(
            tuple(targets.shape),
            tuple(ctrlpts.shape),
            None if weights is None else tuple(weights.shape),
            2,
            None if init_u_np is None else init_u_np.shape,
        )
        if _projection_device(targets):
            result = try_project(
                ctx, targets, ctrlpts, weights, knots_np, degree, init_u_np,
                point_tol, cosine_tol, max_iter, batch, squared_dist, out_dtype,
            )
            if result is not None:
                return result
        t_np = _to_f64_numpy(targets)
        p_np = _to_f64_numpy(ctrlpts)
        w_np = _to_f64_numpy(weights) if weights is not None else None
        ctx.converged = np.empty((*batch, t_np.shape[-2]), dtype=np.bool_)
        line = degree == 1 and p_np.shape[-2] == 2 and w_np is not None
        ctx.default_rows = [] if line else None
        params_np, points_np, d_out_np, curves = _host_project_curve_forward(
            t_np,
            p_np,
            w_np,
            knots_np,
            degree,
            squared_dist,
            init_u_np,
            point_tol,
            cosine_tol,
            max_iter,
            batch,
            shared_geom,
            converged_out=ctx.converged,
            default_rows=ctx.default_rows,
        )
        ctx.set_materialize_grads(False)
        ctx.curves = curves
        ctx.t_np = _snapshot_f64(t_np, targets)
        ctx.p_np = p_np
        ctx.w_np = w_np
        ctx.params_np = _saved_projection_param(params_np, targets.device, out_dtype)
        ctx.knots_np = knots_np
        ctx.degree = degree
        ctx.squared_dist = squared_dist
        ctx.batch = batch
        ctx.shared_geom = shared_geom
        ctx.t_spec = (targets.device, targets.dtype)
        ctx.p_spec = (ctrlpts.device, ctrlpts.dtype)
        ctx.w_spec = None if weights is None else (weights.device, weights.dtype)
        return (
            _from_numpy_device_dtype(params_np, targets.device, out_dtype),
            _from_numpy_device_dtype(points_np, targets.device, out_dtype),
            _from_numpy_device_dtype(d_out_np, targets.device, out_dtype),
        )

    @staticmethod
    def backward(
        ctx: Any,
        grad_u: Tensor | None,
        grad_points: Tensor | None,
        grad_dist: Tensor | None,
    ) -> tuple[Tensor | None, ...]:
        _reject_higher_order_autograd("project_curve")
        if grad_u is None and grad_points is None and grad_dist is None:
            return (None,) * 10
        device_solve = hasattr(ctx, "project_state")
        if device_solve:
            result = project_pull(ctx, grad_u, grad_points, grad_dist)
            if result is not None:
                return result
        gu_np = _to_f64_numpy(grad_u) if grad_u is not None else None
        gp_np = _to_f64_numpy(grad_points) if grad_points is not None else None
        gd_np = _to_f64_numpy(grad_dist) if grad_dist is not None else None
        # Only a native forward produces per-row convergence flags.
        if not device_solve:
            _require_converged_rows("project_curve", ctx.converged, gu_np, gp_np, gd_np)
        gt_np, gctrl_np, gw_np = _host_project_curve_backward(
            ctx.t_np,
            ctx.p_np,
            ctx.w_np,
            ctx.params_np,
            ctx.knots_np,
            ctx.degree,
            ctx.squared_dist,
            ctx.batch,
            ctx.shared_geom,
            ctx.curves,
            default_rows=None if device_solve else ctx.default_rows,
            grad_u=gu_np,
            grad_points=gp_np,
            grad_dist=gd_np,
            distance_only=False,
        )
        grad_t = (
            _from_numpy_device_dtype(gt_np, *ctx.t_spec) if ctx.needs_input_grad[0] else None
        )
        grad_p = (
            _from_numpy_device_dtype(gctrl_np, *ctx.p_spec) if ctx.needs_input_grad[1] else None
        )
        grad_w = None
        if ctx.w_spec is not None and ctx.needs_input_grad[2] and gw_np is not None:
            grad_w = _from_numpy_device_dtype(gw_np, *ctx.w_spec)
        return grad_t, grad_p, grad_w, None, None, None, None, None, None, None


class _ProjectSurfaceFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        targets: Tensor,
        ctrlpts: Tensor,
        weights: Tensor | None,
        knots_u_np: np.ndarray,
        knots_v_np: np.ndarray,
        degree_u: int,
        degree_v: int,
        squared_dist: bool,
        point_tol: float | None,
        cosine_tol: float,
        max_iter: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        _require_same_device(targets, ("ctrlpts", ctrlpts), ("weights", weights))
        out_dtype = _promote_dtypes(targets, ctrlpts, weights)
        batch, shared_geom = _broadcast_project_shapes(
            tuple(targets.shape),
            tuple(ctrlpts.shape),
            None if weights is None else tuple(weights.shape),
            3,
        )
        if _surface_projection_device(targets):
            result = try_project_surface(
                ctx,
                targets,
                ctrlpts,
                weights,
                knots_u_np,
                knots_v_np,
                degree_u,
                degree_v,
                point_tol,
                cosine_tol,
                max_iter,
                batch,
                shared_geom,
                squared_dist,
                out_dtype,
            )
            if result is not None:
                return result
        t_np = _to_f64_numpy(targets)
        p_np = _to_f64_numpy(ctrlpts)
        w_np = _to_f64_numpy(weights) if weights is not None else None
        pu_np, pv_np, points_np, d_out_np, surfs = _host_project_surface_forward(
            t_np,
            p_np,
            w_np,
            knots_u_np,
            knots_v_np,
            degree_u,
            degree_v,
            squared_dist,
            point_tol,
            cosine_tol,
            max_iter,
            batch,
            shared_geom,
        )
        ctx.set_materialize_grads(False)
        ctx.surfs = surfs
        ctx.t_np = _snapshot_f64(t_np, targets)
        ctx.p_np = p_np
        ctx.w_np = w_np
        ctx.pu_np = _saved_projection_param(pu_np, targets.device, out_dtype)
        ctx.pv_np = _saved_projection_param(pv_np, targets.device, out_dtype)
        ctx.ku_np = knots_u_np
        ctx.kv_np = knots_v_np
        ctx.pu = degree_u
        ctx.pv = degree_v
        ctx.squared_dist = squared_dist
        ctx.batch = batch
        ctx.shared_geom = shared_geom
        ctx.t_spec = (targets.device, targets.dtype)
        ctx.p_spec = (ctrlpts.device, ctrlpts.dtype)
        ctx.w_spec = None if weights is None else (weights.device, weights.dtype)
        return (
            _from_numpy_device_dtype(pu_np, targets.device, out_dtype),
            _from_numpy_device_dtype(pv_np, targets.device, out_dtype),
            _from_numpy_device_dtype(points_np, targets.device, out_dtype),
            _from_numpy_device_dtype(d_out_np, targets.device, out_dtype),
        )

    @staticmethod
    def backward(
        ctx: Any,
        grad_u: Tensor | None,
        grad_v: Tensor | None,
        grad_points: Tensor | None,
        grad_dist: Tensor | None,
    ) -> tuple[Tensor | None, ...]:
        _reject_higher_order_autograd("project_surface")
        if grad_u is None and grad_v is None and grad_points is None and grad_dist is None:
            return (None,) * 11
        if hasattr(ctx, "surface_project_state"):
            result = surface_project_pull(ctx, grad_u, grad_v, grad_points, grad_dist)
            if result is not None:
                return result
        gu_np = _to_f64_numpy(grad_u) if grad_u is not None else None
        gv_np = _to_f64_numpy(grad_v) if grad_v is not None else None
        gp_np = _to_f64_numpy(grad_points) if grad_points is not None else None
        gd_np = _to_f64_numpy(grad_dist) if grad_dist is not None else None
        gt_np, gctrl_np, gw_np = _host_project_surface_backward(
            ctx.t_np,
            ctx.p_np,
            ctx.w_np,
            ctx.pu_np,
            ctx.pv_np,
            ctx.ku_np,
            ctx.kv_np,
            ctx.pu,
            ctx.pv,
            ctx.squared_dist,
            ctx.batch,
            ctx.shared_geom,
            ctx.surfs,
            grad_u=gu_np,
            grad_v=gv_np,
            grad_points=gp_np,
            grad_dist=gd_np,
            distance_only=False,
        )
        grad_t = (
            _from_numpy_device_dtype(gt_np, *ctx.t_spec) if ctx.needs_input_grad[0] else None
        )
        grad_p = (
            _from_numpy_device_dtype(gctrl_np, *ctx.p_spec) if ctx.needs_input_grad[1] else None
        )
        grad_w = None
        if ctx.w_spec is not None and ctx.needs_input_grad[2] and gw_np is not None:
            grad_w = _from_numpy_device_dtype(gw_np, *ctx.w_spec)
        return grad_t, grad_p, grad_w, None, None, None, None, None, None, None, None


def _solve_curve_plan_host(plan: CurveLsqDiffPlan, pts_np: np.ndarray) -> np.ndarray:
    if pts_np.ndim == 2:
        return plan.solve(pts_np)
    batch = pts_np.shape[:-2]
    flat = pts_np.reshape(-1, pts_np.shape[-2], pts_np.shape[-1])
    out = np.stack([plan.solve(item) for item in flat], axis=0)
    return out.reshape(*batch, plan.num_ctrlpts, pts_np.shape[-1])


def _vjp_curve_plan_host(plan: CurveLsqDiffPlan, gp_np: np.ndarray) -> np.ndarray:
    if gp_np.ndim == 2:
        return plan.vjp(gp_np)
    batch = gp_np.shape[:-2]
    flat = gp_np.reshape(-1, gp_np.shape[-2], gp_np.shape[-1])
    out = np.stack([plan.vjp(item) for item in flat], axis=0)
    return out.reshape(*batch, plan.num_points, gp_np.shape[-1])


def _solve_surface_plan_host(plan: SurfaceLsqDiffPlan, grid_np: np.ndarray) -> np.ndarray:
    if grid_np.ndim == 3:
        return plan.solve(grid_np)
    batch = grid_np.shape[:-3]
    flat = grid_np.reshape(-1, grid_np.shape[-3], grid_np.shape[-2], grid_np.shape[-1])
    out = np.stack([plan.solve(item) for item in flat], axis=0)
    return out.reshape(*batch, plan.num_ctrlpts_u, plan.num_ctrlpts_v, grid_np.shape[-1])


def _vjp_surface_plan_host(plan: SurfaceLsqDiffPlan, gp_np: np.ndarray) -> np.ndarray:
    if gp_np.ndim == 3:
        return plan.vjp(gp_np)
    batch = gp_np.shape[:-3]
    flat = gp_np.reshape(-1, gp_np.shape[-3], gp_np.shape[-2], gp_np.shape[-1])
    out = np.stack([plan.vjp(item) for item in flat], axis=0)
    return out.reshape(*batch, plan.num_points_u, plan.num_points_v, gp_np.shape[-1])


class _FitCurveLsqPlanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        points: Tensor,
        plan: CurveLsqDiffPlan,
        precomputed: np.ndarray | None,
        auto_cfg: tuple[np.ndarray, str, bool, bool] | None,
    ) -> Tensor:
        out_dtype = _promote_dtypes(points)
        ctrl_np = (
            precomputed
            if precomputed is not None
            else _solve_curve_plan_host(plan, _to_f64_numpy(points))
        )
        ctx.plan = plan
        ctx.ref = points
        ctx.auto_cfg = auto_cfg
        return _from_numpy_device_dtype(ctrl_np, points.device, out_dtype)

    @staticmethod
    def backward(ctx: Any, grad_ctrlpts: Tensor) -> tuple[Tensor | None, None, None, None]:
        _reject_higher_order_autograd("fit_curve_lsq")
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        gp_np = _to_f64_numpy(grad_ctrlpts)
        if ctx.auto_cfg is None:
            gq_np = _vjp_curve_plan_host(ctx.plan, gp_np)
        else:
            pts_np, method, custom_params, custom_knots = ctx.auto_cfg
            gq_np = ctx.plan._vjp_full(
                pts_np,
                gp_np,
                method=method,
                custom_params=custom_params,
                custom_knots=custom_knots,
            )
        return _from_numpy_like(gq_np, ctx.ref), None, None, None


class _FitSurfaceLsqPlanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        grid: Tensor,
        plan: SurfaceLsqDiffPlan,
        precomputed: np.ndarray | None,
        auto_cfg: tuple[np.ndarray, str, bool, bool, bool, bool] | None,
    ) -> Tensor:
        out_dtype = _promote_dtypes(grid)
        ctrl_np = (
            precomputed
            if precomputed is not None
            else _solve_surface_plan_host(plan, _to_f64_numpy(grid))
        )
        ctx.plan = plan
        ctx.ref = grid
        ctx.auto_cfg = auto_cfg
        return _from_numpy_device_dtype(ctrl_np, grid.device, out_dtype)

    @staticmethod
    def backward(ctx: Any, grad_ctrlpts: Tensor) -> tuple[Tensor | None, None, None, None]:
        _reject_higher_order_autograd("fit_surface_lsq")
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        gp_np = _to_f64_numpy(grad_ctrlpts)
        if ctx.auto_cfg is None:
            gq_np = _vjp_surface_plan_host(ctx.plan, gp_np)
        else:
            grid_np, method, cpu, cpv, cku, ckv = ctx.auto_cfg
            gq_np = ctx.plan._vjp_full(
                grid_np,
                gp_np,
                method=method,
                custom_params_u=cpu,
                custom_params_v=cpv,
                custom_knots_u=cku,
                custom_knots_v=ckv,
            )
        return _from_numpy_like(gq_np, ctx.ref), None, None, None


def project_curve_distance(
    targets: Tensor,
    ctrlpts: Tensor,
    knots: npt.ArrayLike,
    degree: int,
    weights: Tensor | None = None,
    *,
    squared: bool = False,
    init_u: npt.ArrayLike | None = None,
    point_tol: float | None = None,
    cosine_tol: float = 1e-12,
    max_iter: int = 64,
) -> Tensor:
    init_np = _as_f64_nd(init_u, "init_u") if init_u is not None else None
    p_tol = None if point_tol is None else float(point_tol)
    return _ProjectCurveDistanceFn.apply(
        targets,
        ctrlpts,
        weights,
        _as_f64_1d(knots),
        int(degree),
        bool(squared),
        init_np,
        p_tol,
        float(cosine_tol),
        int(max_iter),
    )


def project_surface_distance(
    targets: Tensor,
    ctrlpts: Tensor,
    knots_u: npt.ArrayLike,
    knots_v: npt.ArrayLike,
    degree_u: int,
    degree_v: int,
    weights: Tensor | None = None,
    *,
    squared: bool = False,
    point_tol: float | None = None,
    cosine_tol: float = 1e-12,
    max_iter: int = 64,
) -> Tensor:
    p_tol = None if point_tol is None else float(point_tol)
    return _ProjectSurfaceDistanceFn.apply(
        targets,
        ctrlpts,
        weights,
        _as_f64_1d(knots_u),
        _as_f64_1d(knots_v),
        int(degree_u),
        int(degree_v),
        bool(squared),
        p_tol,
        float(cosine_tol),
        int(max_iter),
    )


def project_curve(
    targets: Tensor,
    ctrlpts: Tensor,
    knots: npt.ArrayLike,
    degree: int,
    weights: Tensor | None = None,
    *,
    squared_dist: bool = False,
    init_u: npt.ArrayLike | None = None,
    point_tol: float | None = None,
    cosine_tol: float = 1e-12,
    max_iter: int = 64,
) -> tuple[Tensor, Tensor, Tensor]:
    init_np = _as_f64_nd(init_u, "init_u") if init_u is not None else None
    p_tol = None if point_tol is None else float(point_tol)
    return _ProjectCurveFn.apply(
        targets,
        ctrlpts,
        weights,
        _as_f64_1d(knots),
        int(degree),
        bool(squared_dist),
        init_np,
        p_tol,
        float(cosine_tol),
        int(max_iter),
    )


def project_surface(
    targets: Tensor,
    ctrlpts: Tensor,
    knots_u: npt.ArrayLike,
    knots_v: npt.ArrayLike,
    degree_u: int,
    degree_v: int,
    weights: Tensor | None = None,
    *,
    squared_dist: bool = False,
    point_tol: float | None = None,
    cosine_tol: float = 1e-12,
    max_iter: int = 64,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    p_tol = None if point_tol is None else float(point_tol)
    return _ProjectSurfaceFn.apply(
        targets,
        ctrlpts,
        weights,
        _as_f64_1d(knots_u),
        _as_f64_1d(knots_v),
        int(degree_u),
        int(degree_v),
        bool(squared_dist),
        p_tol,
        float(cosine_tol),
        int(max_iter),
    )


def fit_curve_lsq_with_plan(points: Tensor, plan: CurveLsqDiffPlan) -> Tensor:
    result = _try_fit_curve_lsq_device(points, plan)
    if result is not None:
        return result
    return _FitCurveLsqPlanFn.apply(points, plan, None, None)


def fit_surface_lsq_with_plan(grid: Tensor, plan: SurfaceLsqDiffPlan) -> Tensor:
    result = _try_fit_surface_lsq_device(grid, plan)
    if result is not None:
        return result
    return _FitSurfaceLsqPlanFn.apply(grid, plan, None, None)


def fit_curve_lsq(
    points: Tensor,
    degree: int,
    num_ctrlpts: int,
    *,
    method: str = "chord",
    params: npt.ArrayLike | None = None,
    knots: npt.ArrayLike | None = None,
    point_weights: npt.ArrayLike | None = None,
    pin_endpoints: bool = True,
    smoothing_lambda: float = 0.0,
) -> tuple[Tensor, np.ndarray, np.ndarray]:
    if points.ndim != 2:
        raise ValueError(f"expected `points` with ndim=2, got shape {tuple(points.shape)}")
    pw_np = _as_f64_1d(point_weights) if point_weights is not None else None
    p_np = _as_f64_1d(params) if params is not None else None
    k_np = _as_f64_1d(knots) if knots is not None else None
    if p_np is not None and k_np is not None:
        plan = CurveLsqDiffPlan(
            p_np,
            k_np,
            int(degree),
            int(num_ctrlpts),
            point_weights=pw_np,
            pin_endpoints=bool(pin_endpoints),
            smoothing_lambda=float(smoothing_lambda),
        )
        ctrlpts = fit_curve_lsq_with_plan(points, plan)
        return ctrlpts, np.asarray(plan.knots, dtype=np.float64), np.asarray(plan.params, dtype=np.float64)
    pts_np = _to_f64_numpy(points)
    plan, curve = CurveLsqDiffPlan.from_points(
        pts_np,
        int(degree),
        int(num_ctrlpts),
        method=method,
        point_weights=pw_np,
        pin_endpoints=bool(pin_endpoints),
        smoothing_lambda=float(smoothing_lambda),
        custom_params=p_np,
        custom_knots=k_np,
    )
    auto_cfg = (_snapshot_f64(pts_np, points), str(method), p_np is not None, k_np is not None)
    ctrlpts = _FitCurveLsqPlanFn.apply(
        points, plan, np.ascontiguousarray(curve.ctrlpts, dtype=np.float64), auto_cfg
    )
    return ctrlpts, np.asarray(plan.knots, dtype=np.float64), np.asarray(plan.params, dtype=np.float64)


def fit_surface_lsq(
    grid: Tensor,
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
) -> tuple[Tensor, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if grid.ndim != 3:
        raise ValueError(f"expected `grid` with ndim=3, got shape {tuple(grid.shape)}")
    pu_np = _as_f64_1d(params_u) if params_u is not None else None
    pv_np = _as_f64_1d(params_v) if params_v is not None else None
    ku_np = _as_f64_1d(knots_u) if knots_u is not None else None
    kv_np = _as_f64_1d(knots_v) if knots_v is not None else None
    if pu_np is not None and pv_np is not None and ku_np is not None and kv_np is not None:
        plan = SurfaceLsqDiffPlan(
            pu_np,
            pv_np,
            ku_np,
            kv_np,
            int(degree_u),
            int(degree_v),
            int(num_ctrlpts_u),
            int(num_ctrlpts_v),
            pin_endpoints=bool(pin_endpoints),
            smoothing_lambda=float(smoothing_lambda),
        )
        ctrlpts = fit_surface_lsq_with_plan(grid, plan)
        return (
            ctrlpts,
            np.asarray(plan.knots_u, dtype=np.float64),
            np.asarray(plan.knots_v, dtype=np.float64),
            np.asarray(plan.params_u, dtype=np.float64),
            np.asarray(plan.params_v, dtype=np.float64),
        )
    grid_np = _to_f64_numpy(grid)
    plan, surf = SurfaceLsqDiffPlan.from_grid(
        grid_np,
        int(degree_u),
        int(degree_v),
        int(num_ctrlpts_u),
        int(num_ctrlpts_v),
        method=method,
        pin_endpoints=bool(pin_endpoints),
        smoothing_lambda=float(smoothing_lambda),
        custom_params_u=pu_np,
        custom_params_v=pv_np,
        custom_knots_u=ku_np,
        custom_knots_v=kv_np,
    )
    auto_cfg = (
        _snapshot_f64(grid_np, grid),
        str(method),
        pu_np is not None,
        pv_np is not None,
        ku_np is not None,
        kv_np is not None,
    )
    ctrlpts = _FitSurfaceLsqPlanFn.apply(
        grid, plan, np.ascontiguousarray(surf.ctrlpts, dtype=np.float64), auto_cfg
    )
    return (
        ctrlpts,
        np.asarray(plan.knots_u, dtype=np.float64),
        np.asarray(plan.knots_v, dtype=np.float64),
        np.asarray(plan.params_u, dtype=np.float64),
        np.asarray(plan.params_v, dtype=np.float64),
    )
