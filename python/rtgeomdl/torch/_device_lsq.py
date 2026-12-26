from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any
import weakref

import numpy as np
import torch
from torch import Tensor

from rtgeomdl._core import CurveLsqDiffPlan, SurfaceLsqDiffPlan
from rtgeomdl.torch._common import _accum_dtype, _is_functorch_tensor, _promote_dtypes
from rtgeomdl.torch._layer_policy import _is_compiling

MAX_OPERATOR_BYTES = 64 * 1024 * 1024
_MISSING = object()


@dataclass
class _PlanCache:
    host: Any = _MISSING
    pinned: Any = None
    devices: dict[tuple[torch.device, torch.dtype], Any] = field(default_factory=dict)


_CACHE_LOCK = threading.Lock()
_CURVE_CACHE: weakref.WeakKeyDictionary[CurveLsqDiffPlan, _PlanCache] = weakref.WeakKeyDictionary()
_SURFACE_CACHE: weakref.WeakKeyDictionary[SurfaceLsqDiffPlan, _PlanCache] = weakref.WeakKeyDictionary()


def _upload_operator(arr: np.ndarray, device: torch.device, dtype: torch.dtype) -> Tensor:
    with torch.inference_mode(False):
        writable = np.array(
            arr,
            dtype=np.float64,
            order="C",
            copy=not (arr.flags.c_contiguous and arr.flags.writeable),
        )
        tensor = torch.from_numpy(writable).to(dtype=dtype, device=device)
        return tensor if device.type == "cuda" else tensor.contiguous()


def _can_cache_device_tensor(tensor: Tensor) -> bool:
    return (
        not _is_compiling()
        and type(tensor) is Tensor
        and not _is_functorch_tensor(tensor)
    )


def _get_curve_operator(
    plan: CurveLsqDiffPlan,
    device: torch.device,
    dtype: torch.dtype,
    max_bytes: int = MAX_OPERATOR_BYTES,
) -> tuple[Tensor, tuple[bool, bool]] | None:
    if device.type == "meta":
        return None
    if max_bytes != MAX_OPERATOR_BYTES:
        host_op = plan._operator_matrix(max_bytes)
        if host_op is None:
            return None
        return _upload_operator(host_op, device, dtype), plan._pinned_rows()

    key = (device, dtype)
    with _CACHE_LOCK:
        entry = _CURVE_CACHE.get(plan)
        if entry is None:
            entry = _PlanCache()
            _CURVE_CACHE[plan] = entry
        if entry.host is _MISSING:
            entry.host = plan._operator_matrix(max_bytes)
            entry.pinned = plan._pinned_rows()
        if entry.host is None:
            return None
        cached = entry.devices.get(key)
        if cached is not None:
            return cached, entry.pinned
        host_op = entry.host
        pinned = entry.pinned

    uploaded = _upload_operator(host_op, device, dtype)
    if _can_cache_device_tensor(uploaded):
        with _CACHE_LOCK:
            entry.devices.setdefault(key, uploaded)
    return uploaded, pinned


def _get_surface_operators(
    plan: SurfaceLsqDiffPlan,
    device: torch.device,
    dtype: torch.dtype,
    max_axis_bytes: int = MAX_OPERATOR_BYTES,
) -> tuple[tuple[Tensor, Tensor], tuple[tuple[bool, bool], tuple[bool, bool]]] | None:
    if device.type == "meta":
        return None
    if max_axis_bytes != MAX_OPERATOR_BYTES:
        host_ops = plan._operator_matrices(max_axis_bytes)
        if host_ops is None:
            return None
        op_u, op_v = host_ops
        return (
            (_upload_operator(op_u, device, dtype), _upload_operator(op_v, device, dtype)),
            plan._pinned_rows(),
        )

    key = (device, dtype)
    with _CACHE_LOCK:
        entry = _SURFACE_CACHE.get(plan)
        if entry is None:
            entry = _PlanCache()
            _SURFACE_CACHE[plan] = entry
        if entry.host is _MISSING:
            entry.host = plan._operator_matrices(max_axis_bytes)
            entry.pinned = plan._pinned_rows()
        if entry.host is None:
            return None
        cached = entry.devices.get(key)
        if cached is not None:
            return cached, entry.pinned
        op_u_np, op_v_np = entry.host
        pinned = entry.pinned

    op_u = _upload_operator(op_u_np, device, dtype)
    op_v = _upload_operator(op_v_np, device, dtype)
    if _can_cache_device_tensor(op_u) and _can_cache_device_tensor(op_v):
        with _CACHE_LOCK:
            entry.devices.setdefault(key, (op_u, op_v))
    return (op_u, op_v), pinned


def _center_scale_curve(x: Tensor) -> tuple[Tensor, Tensor]:
    lo = x.amin(dim=-2, keepdim=True)
    hi = x.amax(dim=-2, keepdim=True)
    center = 0.5 * lo + 0.5 * hi
    half_span = (0.5 * hi - 0.5 * lo).amax(dim=-1, keepdim=True)
    scale = torch.where(
        (half_span > 0) & torch.isfinite(half_span),
        half_span,
        torch.ones_like(half_span),
    )
    return center, scale


def _center_scale_surface(x: Tensor) -> tuple[Tensor, Tensor]:
    flat = x.reshape(*x.shape[:-3], x.shape[-3] * x.shape[-2], x.shape[-1])
    lo = flat.amin(dim=-2, keepdim=True)
    hi = flat.amax(dim=-2, keepdim=True)
    center = (0.5 * lo + 0.5 * hi).unsqueeze(-2)
    half_span = (0.5 * hi - 0.5 * lo).amax(dim=-1, keepdim=True).unsqueeze(-2)
    scale = torch.where(
        (half_span > 0) & torch.isfinite(half_span),
        half_span,
        torch.ones_like(half_span),
    )
    return center, scale


def _matmul_surface(op_u: Tensor, op_v: Tensor, x: Tensor) -> Tensor:
    batch = x.shape[:-3]
    nu_p, nv_p, dim = x.shape[-3], x.shape[-2], x.shape[-1]
    nu_c = op_u.shape[0]
    nv_c = op_v.shape[0]
    r = torch.matmul(op_u, x.reshape(*batch, nu_p, nv_p * dim)).reshape(
        *batch, nu_c, nv_p, dim
    )
    r_t = r.transpose(-3, -2).reshape(*batch, nv_p, nu_c * dim)
    p_t = torch.matmul(op_v, r_t).reshape(*batch, nv_c, nu_c, dim)
    return p_t.transpose(-3, -2).contiguous()


def _restore_curve_pins(out: Tensor, x: Tensor, pinned: tuple[bool, bool]) -> Tensor:
    pin_start, pin_end = pinned
    if not (pin_start or pin_end):
        return out
    out = out.clone()
    if pin_start:
        out[..., 0, :] = x[..., 0, :]
    if pin_end:
        out[..., -1, :] = x[..., -1, :]
    return out


def _restore_surface_pins(
    out: Tensor,
    x: Tensor,
    pinned: tuple[tuple[bool, bool], tuple[bool, bool]],
) -> Tensor:
    (u0, u1), (v0, v1) = pinned
    if not ((u0 or u1) and (v0 or v1)):
        return out
    out = out.clone()
    for active_u, iu, ku in ((u0, 0, 0), (u1, -1, -1)):
        if active_u:
            for active_v, iv, kv in ((v0, 0, 0), (v1, -1, -1)):
                if active_v:
                    out[..., iu, iv, :] = x[..., ku, kv, :]
    return out


class _DeviceCurveLsqFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        points: Tensor,
        op: Tensor,
        pinned: tuple[bool, bool],
        out_dtype: torch.dtype,
    ) -> Tensor:
        work_dtype = op.dtype
        x = points if points.dtype == work_dtype else points.to(dtype=work_dtype)
        center, scale = _center_scale_curve(x)
        norm = (x - center) / scale
        out = torch.matmul(op, norm) * scale + center
        out = _restore_curve_pins(out, x, pinned)
        ctx.op = op
        ctx.work_dtype = work_dtype
        ctx.in_dtype = points.dtype
        return out if out.dtype == out_dtype else out.to(dtype=out_dtype)

    @staticmethod
    def backward(ctx: Any, grad_ctrlpts: Tensor) -> tuple[Tensor | None, None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        g = grad_ctrlpts if grad_ctrlpts.dtype == ctx.work_dtype else grad_ctrlpts.to(dtype=ctx.work_dtype)
        gq = torch.matmul(ctx.op.mT, g)
        if gq.dtype != ctx.in_dtype:
            gq = gq.to(dtype=ctx.in_dtype)
        return gq, None, None, None


class _DeviceSurfaceLsqFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        grid: Tensor,
        op_u: Tensor,
        op_v: Tensor,
        pinned: tuple[tuple[bool, bool], tuple[bool, bool]],
        out_dtype: torch.dtype,
    ) -> Tensor:
        work_dtype = op_u.dtype
        x = grid if grid.dtype == work_dtype else grid.to(dtype=work_dtype)
        center, scale = _center_scale_surface(x)
        norm = (x - center) / scale
        out = _matmul_surface(op_u, op_v, norm) * scale + center
        out = _restore_surface_pins(out, x, pinned)
        ctx.op_u = op_u
        ctx.op_v = op_v
        ctx.work_dtype = work_dtype
        ctx.in_dtype = grid.dtype
        return out if out.dtype == out_dtype else out.to(dtype=out_dtype)

    @staticmethod
    def backward(
        ctx: Any, grad_ctrlpts: Tensor
    ) -> tuple[Tensor | None, None, None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        g = grad_ctrlpts if grad_ctrlpts.dtype == ctx.work_dtype else grad_ctrlpts.to(dtype=ctx.work_dtype)
        gq = _matmul_surface(ctx.op_u.mT, ctx.op_v.mT, g)
        if gq.dtype != ctx.in_dtype:
            gq = gq.to(dtype=ctx.in_dtype)
        return gq, None, None, None, None


def try_fit_curve_lsq_device(points: Tensor, plan: CurveLsqDiffPlan) -> Tensor | None:
    if points.ndim < 2:
        raise ValueError(f"expected `points` with ndim >= 2, got shape {tuple(points.shape)}")
    if points.shape[-2] != plan.num_points:
        raise ValueError(
            f"points must have {plan.num_points} rows along axis -2, got {points.shape[-2]}"
        )
    out_dtype = _promote_dtypes(points)
    work_dtype = _accum_dtype(out_dtype)
    resolved = _get_curve_operator(plan, points.device, work_dtype)
    if resolved is None:
        return None
    op, pinned = resolved
    return _DeviceCurveLsqFn.apply(points, op, pinned, out_dtype)


def try_fit_surface_lsq_device(grid: Tensor, plan: SurfaceLsqDiffPlan) -> Tensor | None:
    if grid.ndim < 3:
        raise ValueError(f"expected `grid` with ndim >= 3, got shape {tuple(grid.shape)}")
    if grid.shape[-3] != plan.num_points_u or grid.shape[-2] != plan.num_points_v:
        raise ValueError(
            f"grid must have shape (..., {plan.num_points_u}, {plan.num_points_v}, dim), "
            f"got {tuple(grid.shape)}"
        )
    out_dtype = _promote_dtypes(grid)
    work_dtype = _accum_dtype(out_dtype)
    resolved = _get_surface_operators(plan, grid.device, work_dtype)
    if resolved is None:
        return None
    (op_u, op_v), pinned = resolved
    return _DeviceSurfaceLsqFn.apply(grid, op_u, op_v, pinned, out_dtype)
