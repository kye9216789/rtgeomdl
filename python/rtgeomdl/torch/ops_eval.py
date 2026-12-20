from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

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
from rtgeomdl.torch._common import (
    _as_f64_1d,
    _broadcast_np_batch,
    _from_numpy_device_dtype,
    _from_numpy_like,
    _promote_dtypes,
    _reject_higher_order_autograd,
    _require_same_device,
    _snap_params_to_domain,
    _to_f64_numpy,
)


class _EvalCurveFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        u: Tensor,
        ctrlpts: Tensor,
        weights: Tensor | None,
        knots_np: np.ndarray,
        degree: int,
    ) -> Tensor:
        if ctrlpts.ndim < 2:
            raise ValueError(f"expected ctrlpts with ndim >= 2, got shape {tuple(ctrlpts.shape)}")
        if weights is not None and weights.ndim < 1:
            raise ValueError(f"expected weights with ndim >= 1, got shape {tuple(weights.shape)}")
        _require_same_device(ctrlpts, ("u", u), ("weights", weights))
        out_dtype = _promote_dtypes(u, ctrlpts, weights)
        u_np = _snap_params_to_domain(_to_f64_numpy(u), knots_np, degree, u.dtype)
        p_np = _to_f64_numpy(ctrlpts)
        w_np = _to_f64_numpy(weights) if weights is not None else None
        batch, _, _, shared_w = _broadcast_np_batch(p_np, w_np, 2)
        n_ctrl, dim = p_np.shape[-2], p_np.shape[-1]

        ctx.u_np = u_np
        ctx.u_ref = u
        ctx.p_ref = ctrlpts
        ctx.w_ref = weights
        ctx.batch = batch
        ctx.p_shape = p_np.shape
        ctx.w_shape = None if w_np is None else w_np.shape
        ctx.shared_w = shared_w

        if not batch:
            curve = NurbsCurve(degree, p_np, knots_np, w_np)
            out_np = curve.eval_batch(u_np)
            ctx.curve = curve
            ctx.curves = None
            return _from_numpy_device_dtype(out_np, ctrlpts.device, out_dtype)

        b_size = math.prod(batch)
        if b_size == 0:
            _validate_empty_curve_batch(u_np, n_ctrl, dim, w_np, shared_w, knots_np, degree)
            ctx.curve = None
            ctx.curves = None
            return ctrlpts.new_empty((*batch, u_np.shape[0], dim), dtype=out_dtype)

        p_b = np.broadcast_to(p_np, (*batch, n_ctrl, dim)).reshape(b_size, n_ctrl, dim)
        if shared_w:
            w_shared = None if w_np is None else np.ascontiguousarray(w_np.reshape(w_np.shape[-1]))
            p_pack = np.ascontiguousarray(p_b.transpose(1, 0, 2).reshape(n_ctrl, b_size * dim))
            curve = NurbsCurve(degree, p_pack, knots_np, w_shared)
            raw = curve.eval_batch(u_np)
            out_np = np.ascontiguousarray(
                raw.reshape(u_np.shape[0], b_size, dim).transpose(1, 0, 2).reshape(*batch, u_np.shape[0], dim)
            )
            ctx.curve = curve
            ctx.curves = None
            return _from_numpy_device_dtype(out_np, ctrlpts.device, out_dtype)

        assert w_np is not None
        w_b = np.broadcast_to(w_np, (*batch, n_ctrl)).reshape(b_size, n_ctrl)
        curves: list[NurbsCurve] = []
        outs: list[np.ndarray] = []
        for bi in range(b_size):
            crv = NurbsCurve(
                degree,
                np.ascontiguousarray(p_b[bi]),
                knots_np,
                np.ascontiguousarray(w_b[bi]),
            )
            curves.append(crv)
            outs.append(crv.eval_batch(u_np))
        out_np = np.stack(outs, axis=0).reshape(*batch, u_np.shape[0], dim)
        ctx.curve = None
        ctx.curves = curves
        return _from_numpy_device_dtype(out_np, ctrlpts.device, out_dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        _reject_higher_order_autograd("eval_curve", "NurbsCurveLayer")
        batch: tuple[int, ...] = ctx.batch
        if not batch:
            g_np = _to_f64_numpy(grad_out)
            vjp = curve_eval_vjp(ctx.curve, ctx.u_np, g_np)
            grad_u = _from_numpy_like(vjp.grad_u, ctx.u_ref) if ctx.needs_input_grad[0] else None
            grad_p = (
                _from_numpy_like(vjp.grad_ctrlpts, ctx.p_ref) if ctx.needs_input_grad[1] else None
            )
            grad_w = None
            if ctx.w_ref is not None and ctx.needs_input_grad[2] and vjp.grad_weights is not None:
                grad_w = _from_numpy_like(vjp.grad_weights, ctx.w_ref)
            return grad_u, grad_p, grad_w, None, None

        b_size = math.prod(batch)
        if b_size == 0:
            grad_u = torch.zeros_like(ctx.u_ref) if ctx.needs_input_grad[0] else None
            grad_p = torch.zeros_like(ctx.p_ref) if ctx.needs_input_grad[1] else None
            grad_w = (
                torch.zeros_like(ctx.w_ref)
                if ctx.w_ref is not None and ctx.needs_input_grad[2]
                else None
            )
            return grad_u, grad_p, grad_w, None, None

        g_np = _to_f64_numpy(grad_out)
        m = ctx.u_np.shape[0]
        n_ctrl, dim = ctx.p_shape[-2], ctx.p_shape[-1]
        g_b = g_np.reshape(b_size, m, dim)
        if ctx.shared_w:
            g_pack = np.ascontiguousarray(g_b.transpose(1, 0, 2).reshape(m, b_size * dim))
            vjp = curve_eval_vjp(ctx.curve, ctx.u_np, g_pack)
            grad_u = _from_numpy_like(vjp.grad_u, ctx.u_ref) if ctx.needs_input_grad[0] else None
            grad_p = None
            if ctx.needs_input_grad[1]:
                gp_full = (
                    vjp.grad_ctrlpts.reshape(n_ctrl, b_size, dim)
                    .transpose(1, 0, 2)
                    .reshape(*batch, n_ctrl, dim)
                )
                grad_p = _from_numpy_like(_reduce_broadcast_grad(gp_full, ctx.p_shape), ctx.p_ref)
            grad_w = None
            if ctx.w_ref is not None and ctx.needs_input_grad[2] and vjp.grad_weights is not None:
                grad_w = _from_numpy_like(
                    np.ascontiguousarray(vjp.grad_weights.reshape(ctx.w_shape)), ctx.w_ref
                )
            return grad_u, grad_p, grad_w, None, None

        gu_acc = np.zeros_like(ctx.u_np)
        gp_list: list[np.ndarray] = []
        gw_list: list[np.ndarray] = []
        for bi, crv in enumerate(ctx.curves):
            vjp = curve_eval_vjp(crv, ctx.u_np, np.ascontiguousarray(g_b[bi]))
            gu_acc += vjp.grad_u
            gp_list.append(vjp.grad_ctrlpts)
            assert vjp.grad_weights is not None
            gw_list.append(vjp.grad_weights)
        grad_u = _from_numpy_like(gu_acc, ctx.u_ref) if ctx.needs_input_grad[0] else None
        grad_p = None
        if ctx.needs_input_grad[1]:
            gp_full = np.stack(gp_list, axis=0).reshape(*batch, n_ctrl, dim)
            grad_p = _from_numpy_like(_reduce_broadcast_grad(gp_full, ctx.p_shape), ctx.p_ref)
        grad_w = None
        if ctx.w_ref is not None and ctx.needs_input_grad[2]:
            gw_full = np.stack(gw_list, axis=0).reshape(*batch, n_ctrl)
            grad_w = _from_numpy_like(_reduce_broadcast_grad(gw_full, ctx.w_shape), ctx.w_ref)
        return grad_u, grad_p, grad_w, None, None


class _EvalCurveDersFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        u: Tensor,
        ctrlpts: Tensor,
        weights: Tensor | None,
        knots_np: np.ndarray,
        degree: int,
        order: int,
    ) -> Tensor:
        if ctrlpts.ndim < 2:
            raise ValueError(f"expected ctrlpts with ndim >= 2, got shape {tuple(ctrlpts.shape)}")
        if weights is not None and weights.ndim < 1:
            raise ValueError(f"expected weights with ndim >= 1, got shape {tuple(weights.shape)}")
        _require_same_device(ctrlpts, ("u", u), ("weights", weights))
        out_dtype = _promote_dtypes(u, ctrlpts, weights)
        u_np = _snap_params_to_domain(_to_f64_numpy(u), knots_np, degree, u.dtype)
        p_np = _to_f64_numpy(ctrlpts)
        w_np = _to_f64_numpy(weights) if weights is not None else None
        batch, _, _, shared_w = _broadcast_np_batch(p_np, w_np, 2)
        n_ctrl, dim = p_np.shape[-2], p_np.shape[-1]
        k1 = order + 1

        ctx.u_np = u_np
        ctx.order = order
        ctx.u_ref = u
        ctx.p_ref = ctrlpts
        ctx.w_ref = weights
        ctx.batch = batch
        ctx.p_shape = p_np.shape
        ctx.w_shape = None if w_np is None else w_np.shape
        ctx.shared_w = shared_w

        if not batch:
            curve = NurbsCurve(degree, p_np, knots_np, w_np)
            out_np = curve.eval_ders_batch(u_np, order)
            ctx.curve = curve
            ctx.curves = None
            return _from_numpy_device_dtype(out_np, ctrlpts.device, out_dtype)

        b_size = math.prod(batch)
        if b_size == 0:
            _validate_empty_curve_batch(u_np, n_ctrl, dim, w_np, shared_w, knots_np, degree, order)
            ctx.curve = None
            ctx.curves = None
            return ctrlpts.new_empty((*batch, u_np.shape[0], k1, dim), dtype=out_dtype)

        p_b = np.broadcast_to(p_np, (*batch, n_ctrl, dim)).reshape(b_size, n_ctrl, dim)
        if shared_w:
            w_shared = None if w_np is None else np.ascontiguousarray(w_np.reshape(w_np.shape[-1]))
            p_pack = np.ascontiguousarray(p_b.transpose(1, 0, 2).reshape(n_ctrl, b_size * dim))
            curve = NurbsCurve(degree, p_pack, knots_np, w_shared)
            raw = curve.eval_ders_batch(u_np, order)
            out_np = np.ascontiguousarray(
                raw.reshape(u_np.shape[0], k1, b_size, dim)
                .transpose(2, 0, 1, 3)
                .reshape(*batch, u_np.shape[0], k1, dim)
            )
            ctx.curve = curve
            ctx.curves = None
            return _from_numpy_device_dtype(out_np, ctrlpts.device, out_dtype)

        assert w_np is not None
        w_b = np.broadcast_to(w_np, (*batch, n_ctrl)).reshape(b_size, n_ctrl)
        curves: list[NurbsCurve] = []
        outs: list[np.ndarray] = []
        for bi in range(b_size):
            crv = NurbsCurve(
                degree,
                np.ascontiguousarray(p_b[bi]),
                knots_np,
                np.ascontiguousarray(w_b[bi]),
            )
            curves.append(crv)
            outs.append(crv.eval_ders_batch(u_np, order))
        out_np = np.stack(outs, axis=0).reshape(*batch, u_np.shape[0], k1, dim)
        ctx.curve = None
        ctx.curves = curves
        return _from_numpy_device_dtype(out_np, ctrlpts.device, out_dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        _reject_higher_order_autograd("eval_curve_ders", "NurbsCurveLayer")
        batch: tuple[int, ...] = ctx.batch
        if not batch:
            g_np = _to_f64_numpy(grad_out)
            vjp = curve_eval_ders_vjp(ctx.curve, ctx.u_np, ctx.order, g_np)
            grad_u = _from_numpy_like(vjp.grad_u, ctx.u_ref) if ctx.needs_input_grad[0] else None
            grad_p = (
                _from_numpy_like(vjp.grad_ctrlpts, ctx.p_ref) if ctx.needs_input_grad[1] else None
            )
            grad_w = None
            if ctx.w_ref is not None and ctx.needs_input_grad[2] and vjp.grad_weights is not None:
                grad_w = _from_numpy_like(vjp.grad_weights, ctx.w_ref)
            return grad_u, grad_p, grad_w, None, None, None

        b_size = math.prod(batch)
        if b_size == 0:
            grad_u = torch.zeros_like(ctx.u_ref) if ctx.needs_input_grad[0] else None
            grad_p = torch.zeros_like(ctx.p_ref) if ctx.needs_input_grad[1] else None
            grad_w = (
                torch.zeros_like(ctx.w_ref)
                if ctx.w_ref is not None and ctx.needs_input_grad[2]
                else None
            )
            return grad_u, grad_p, grad_w, None, None, None

        g_np = _to_f64_numpy(grad_out)
        m = ctx.u_np.shape[0]
        k1 = ctx.order + 1
        n_ctrl, dim = ctx.p_shape[-2], ctx.p_shape[-1]
        g_b = g_np.reshape(b_size, m, k1, dim)
        if ctx.shared_w:
            g_pack = np.ascontiguousarray(g_b.transpose(1, 2, 0, 3).reshape(m, k1, b_size * dim))
            vjp = curve_eval_ders_vjp(ctx.curve, ctx.u_np, ctx.order, g_pack)
            grad_u = _from_numpy_like(vjp.grad_u, ctx.u_ref) if ctx.needs_input_grad[0] else None
            grad_p = None
            if ctx.needs_input_grad[1]:
                gp_full = (
                    vjp.grad_ctrlpts.reshape(n_ctrl, b_size, dim)
                    .transpose(1, 0, 2)
                    .reshape(*batch, n_ctrl, dim)
                )
                grad_p = _from_numpy_like(_reduce_broadcast_grad(gp_full, ctx.p_shape), ctx.p_ref)
            grad_w = None
            if ctx.w_ref is not None and ctx.needs_input_grad[2] and vjp.grad_weights is not None:
                grad_w = _from_numpy_like(
                    np.ascontiguousarray(vjp.grad_weights.reshape(ctx.w_shape)), ctx.w_ref
                )
            return grad_u, grad_p, grad_w, None, None, None

        gu_acc = np.zeros_like(ctx.u_np)
        gp_list: list[np.ndarray] = []
        gw_list: list[np.ndarray] = []
        for bi, crv in enumerate(ctx.curves):
            vjp = curve_eval_ders_vjp(crv, ctx.u_np, ctx.order, np.ascontiguousarray(g_b[bi]))
            gu_acc += vjp.grad_u
            gp_list.append(vjp.grad_ctrlpts)
            assert vjp.grad_weights is not None
            gw_list.append(vjp.grad_weights)
        grad_u = _from_numpy_like(gu_acc, ctx.u_ref) if ctx.needs_input_grad[0] else None
        grad_p = None
        if ctx.needs_input_grad[1]:
            gp_full = np.stack(gp_list, axis=0).reshape(*batch, n_ctrl, dim)
            grad_p = _from_numpy_like(_reduce_broadcast_grad(gp_full, ctx.p_shape), ctx.p_ref)
        grad_w = None
        if ctx.w_ref is not None and ctx.needs_input_grad[2]:
            gw_full = np.stack(gw_list, axis=0).reshape(*batch, n_ctrl)
            grad_w = _from_numpy_like(_reduce_broadcast_grad(gw_full, ctx.w_shape), ctx.w_ref)
        return grad_u, grad_p, grad_w, None, None, None


class _EvalSurfaceFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        u: Tensor,
        v: Tensor,
        ctrlpts: Tensor,
        weights: Tensor | None,
        knots_u_np: np.ndarray,
        knots_v_np: np.ndarray,
        degree_u: int,
        degree_v: int,
    ) -> Tensor:
        if ctrlpts.ndim < 3:
            raise ValueError(f"expected ctrlpts with ndim >= 3, got shape {tuple(ctrlpts.shape)}")
        if weights is not None and weights.ndim < 2:
            raise ValueError(f"expected weights with ndim >= 2, got shape {tuple(weights.shape)}")
        _require_same_device(ctrlpts, ("u", u), ("v", v), ("weights", weights))
        out_dtype = _promote_dtypes(u, v, ctrlpts, weights)
        u_np = _snap_params_to_domain(_to_f64_numpy(u), knots_u_np, degree_u, u.dtype)
        v_np = _snap_params_to_domain(_to_f64_numpy(v), knots_v_np, degree_v, v.dtype)
        p_np = _to_f64_numpy(ctrlpts)
        w_np = _to_f64_numpy(weights) if weights is not None else None
        batch, _, _, shared_w = _broadcast_np_batch(p_np, w_np, 3)
        nu, nv, dim = p_np.shape[-3], p_np.shape[-2], p_np.shape[-1]

        ctx.u_np = u_np
        ctx.v_np = v_np
        ctx.u_ref = u
        ctx.v_ref = v
        ctx.p_ref = ctrlpts
        ctx.w_ref = weights
        ctx.batch = batch
        ctx.p_shape = p_np.shape
        ctx.w_shape = None if w_np is None else w_np.shape
        ctx.shared_w = shared_w

        if not batch:
            surf = NurbsSurface(degree_u, degree_v, p_np, knots_u_np, knots_v_np, w_np)
            out_np = surf.eval_batch(u_np, v_np)
            ctx.surf = surf
            ctx.surfs = None
            return _from_numpy_device_dtype(out_np, ctrlpts.device, out_dtype)

        b_size = math.prod(batch)
        if b_size == 0:
            _validate_empty_surface_batch(
                u_np, v_np, nu, nv, dim, w_np, shared_w, knots_u_np, knots_v_np, degree_u, degree_v, False
            )
            ctx.surf = None
            ctx.surfs = None
            return ctrlpts.new_empty((*batch, u_np.shape[0], dim), dtype=out_dtype)

        p_b = np.broadcast_to(p_np, (*batch, nu, nv, dim)).reshape(b_size, nu, nv, dim)
        if shared_w:
            w_shared = (
                None
                if w_np is None
                else np.ascontiguousarray(w_np.reshape(w_np.shape[-2], w_np.shape[-1]))
            )
            p_pack = np.ascontiguousarray(p_b.transpose(1, 2, 0, 3).reshape(nu, nv, b_size * dim))
            surf = NurbsSurface(degree_u, degree_v, p_pack, knots_u_np, knots_v_np, w_shared)
            raw = surf.eval_batch(u_np, v_np)
            out_np = np.ascontiguousarray(
                raw.reshape(u_np.shape[0], b_size, dim)
                .transpose(1, 0, 2)
                .reshape(*batch, u_np.shape[0], dim)
            )
            ctx.surf = surf
            ctx.surfs = None
            return _from_numpy_device_dtype(out_np, ctrlpts.device, out_dtype)

        assert w_np is not None
        w_b = np.broadcast_to(w_np, (*batch, nu, nv)).reshape(b_size, nu, nv)
        surfs: list[NurbsSurface] = []
        outs: list[np.ndarray] = []
        for bi in range(b_size):
            s = NurbsSurface(
                degree_u,
                degree_v,
                np.ascontiguousarray(p_b[bi]),
                knots_u_np,
                knots_v_np,
                np.ascontiguousarray(w_b[bi]),
            )
            surfs.append(s)
            outs.append(s.eval_batch(u_np, v_np))
        out_np = np.stack(outs, axis=0).reshape(*batch, u_np.shape[0], dim)
        ctx.surf = None
        ctx.surfs = surfs
        return _from_numpy_device_dtype(out_np, ctrlpts.device, out_dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        _reject_higher_order_autograd("eval_surface", "NurbsSurfaceLayer")
        batch: tuple[int, ...] = ctx.batch
        if not batch:
            g_np = _to_f64_numpy(grad_out)
            vjp = surface_eval_vjp(ctx.surf, ctx.u_np, ctx.v_np, g_np)
            grad_u = _from_numpy_like(vjp.grad_u, ctx.u_ref) if ctx.needs_input_grad[0] else None
            grad_v = _from_numpy_like(vjp.grad_v, ctx.v_ref) if ctx.needs_input_grad[1] else None
            grad_p = (
                _from_numpy_like(vjp.grad_ctrlpts, ctx.p_ref) if ctx.needs_input_grad[2] else None
            )
            grad_w = None
            if ctx.w_ref is not None and ctx.needs_input_grad[3] and vjp.grad_weights is not None:
                grad_w = _from_numpy_like(vjp.grad_weights, ctx.w_ref)
            return grad_u, grad_v, grad_p, grad_w, None, None, None, None

        b_size = math.prod(batch)
        if b_size == 0:
            grad_u = torch.zeros_like(ctx.u_ref) if ctx.needs_input_grad[0] else None
            grad_v = torch.zeros_like(ctx.v_ref) if ctx.needs_input_grad[1] else None
            grad_p = torch.zeros_like(ctx.p_ref) if ctx.needs_input_grad[2] else None
            grad_w = (
                torch.zeros_like(ctx.w_ref)
                if ctx.w_ref is not None and ctx.needs_input_grad[3]
                else None
            )
            return grad_u, grad_v, grad_p, grad_w, None, None, None, None

        g_np = _to_f64_numpy(grad_out)
        m = ctx.u_np.shape[0]
        nu, nv, dim = ctx.p_shape[-3], ctx.p_shape[-2], ctx.p_shape[-1]
        g_b = g_np.reshape(b_size, m, dim)
        if ctx.shared_w:
            g_pack = np.ascontiguousarray(g_b.transpose(1, 0, 2).reshape(m, b_size * dim))
            vjp = surface_eval_vjp(ctx.surf, ctx.u_np, ctx.v_np, g_pack)
            grad_u = _from_numpy_like(vjp.grad_u, ctx.u_ref) if ctx.needs_input_grad[0] else None
            grad_v = _from_numpy_like(vjp.grad_v, ctx.v_ref) if ctx.needs_input_grad[1] else None
            grad_p = None
            if ctx.needs_input_grad[2]:
                gp_full = (
                    vjp.grad_ctrlpts.reshape(nu, nv, b_size, dim)
                    .transpose(2, 0, 1, 3)
                    .reshape(*batch, nu, nv, dim)
                )
                grad_p = _from_numpy_like(_reduce_broadcast_grad(gp_full, ctx.p_shape), ctx.p_ref)
            grad_w = None
            if ctx.w_ref is not None and ctx.needs_input_grad[3] and vjp.grad_weights is not None:
                grad_w = _from_numpy_like(
                    np.ascontiguousarray(vjp.grad_weights.reshape(ctx.w_shape)), ctx.w_ref
                )
            return grad_u, grad_v, grad_p, grad_w, None, None, None, None

        gu_acc = np.zeros_like(ctx.u_np)
        gv_acc = np.zeros_like(ctx.v_np)
        gp_list: list[np.ndarray] = []
        gw_list: list[np.ndarray] = []
        for bi, s in enumerate(ctx.surfs):
            vjp = surface_eval_vjp(s, ctx.u_np, ctx.v_np, np.ascontiguousarray(g_b[bi]))
            gu_acc += vjp.grad_u
            gv_acc += vjp.grad_v
            gp_list.append(vjp.grad_ctrlpts)
            assert vjp.grad_weights is not None
            gw_list.append(vjp.grad_weights)
        grad_u = _from_numpy_like(gu_acc, ctx.u_ref) if ctx.needs_input_grad[0] else None
        grad_v = _from_numpy_like(gv_acc, ctx.v_ref) if ctx.needs_input_grad[1] else None
        grad_p = None
        if ctx.needs_input_grad[2]:
            gp_full = np.stack(gp_list, axis=0).reshape(*batch, nu, nv, dim)
            grad_p = _from_numpy_like(_reduce_broadcast_grad(gp_full, ctx.p_shape), ctx.p_ref)
        grad_w = None
        if ctx.w_ref is not None and ctx.needs_input_grad[3]:
            gw_full = np.stack(gw_list, axis=0).reshape(*batch, nu, nv)
            grad_w = _from_numpy_like(_reduce_broadcast_grad(gw_full, ctx.w_shape), ctx.w_ref)
        return grad_u, grad_v, grad_p, grad_w, None, None, None, None


class _EvalSurfaceGridFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        us: Tensor,
        vs: Tensor,
        ctrlpts: Tensor,
        weights: Tensor | None,
        knots_u_np: np.ndarray,
        knots_v_np: np.ndarray,
        degree_u: int,
        degree_v: int,
    ) -> Tensor:
        if ctrlpts.ndim < 3:
            raise ValueError(f"expected ctrlpts with ndim >= 3, got shape {tuple(ctrlpts.shape)}")
        if weights is not None and weights.ndim < 2:
            raise ValueError(f"expected weights with ndim >= 2, got shape {tuple(weights.shape)}")
        _require_same_device(ctrlpts, ("us", us), ("vs", vs), ("weights", weights))
        out_dtype = _promote_dtypes(us, vs, ctrlpts, weights)
        u_np = _snap_params_to_domain(_to_f64_numpy(us), knots_u_np, degree_u, us.dtype)
        v_np = _snap_params_to_domain(_to_f64_numpy(vs), knots_v_np, degree_v, vs.dtype)
        p_np = _to_f64_numpy(ctrlpts)
        w_np = _to_f64_numpy(weights) if weights is not None else None
        batch, _, _, shared_w = _broadcast_np_batch(p_np, w_np, 3)
        nu, nv, dim = p_np.shape[-3], p_np.shape[-2], p_np.shape[-1]
        mu, mv = u_np.shape[0], v_np.shape[0]

        ctx.u_np = u_np
        ctx.v_np = v_np
        ctx.u_ref = us
        ctx.v_ref = vs
        ctx.p_ref = ctrlpts
        ctx.w_ref = weights
        ctx.batch = batch
        ctx.p_shape = p_np.shape
        ctx.w_shape = None if w_np is None else w_np.shape
        ctx.shared_w = shared_w

        if not batch:
            surf = NurbsSurface(degree_u, degree_v, p_np, knots_u_np, knots_v_np, w_np)
            out_np = surf.eval_grid(u_np, v_np)
            ctx.surf = surf
            ctx.surfs = None
            return _from_numpy_device_dtype(out_np, ctrlpts.device, out_dtype)

        b_size = math.prod(batch)
        if b_size == 0:
            _validate_empty_surface_batch(
                u_np, v_np, nu, nv, dim, w_np, shared_w, knots_u_np, knots_v_np, degree_u, degree_v, True
            )
            ctx.surf = None
            ctx.surfs = None
            return ctrlpts.new_empty((*batch, mu, mv, dim), dtype=out_dtype)

        p_b = np.broadcast_to(p_np, (*batch, nu, nv, dim)).reshape(b_size, nu, nv, dim)
        if shared_w:
            w_shared = (
                None
                if w_np is None
                else np.ascontiguousarray(w_np.reshape(w_np.shape[-2], w_np.shape[-1]))
            )
            p_pack = np.ascontiguousarray(p_b.transpose(1, 2, 0, 3).reshape(nu, nv, b_size * dim))
            surf = NurbsSurface(degree_u, degree_v, p_pack, knots_u_np, knots_v_np, w_shared)
            raw = surf.eval_grid(u_np, v_np)
            out_np = np.ascontiguousarray(
                raw.reshape(mu, mv, b_size, dim)
                .transpose(2, 0, 1, 3)
                .reshape(*batch, mu, mv, dim)
            )
            ctx.surf = surf
            ctx.surfs = None
            return _from_numpy_device_dtype(out_np, ctrlpts.device, out_dtype)

        assert w_np is not None
        w_b = np.broadcast_to(w_np, (*batch, nu, nv)).reshape(b_size, nu, nv)
        surfs: list[NurbsSurface] = []
        outs: list[np.ndarray] = []
        for bi in range(b_size):
            s = NurbsSurface(
                degree_u,
                degree_v,
                np.ascontiguousarray(p_b[bi]),
                knots_u_np,
                knots_v_np,
                np.ascontiguousarray(w_b[bi]),
            )
            surfs.append(s)
            outs.append(s.eval_grid(u_np, v_np))
        out_np = np.stack(outs, axis=0).reshape(*batch, mu, mv, dim)
        ctx.surf = None
        ctx.surfs = surfs
        return _from_numpy_device_dtype(out_np, ctrlpts.device, out_dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        _reject_higher_order_autograd("eval_surface_grid", "NurbsSurfaceLayer")
        batch: tuple[int, ...] = ctx.batch
        if not batch:
            g_np = _to_f64_numpy(grad_out)
            vjp = surface_eval_grid_vjp(ctx.surf, ctx.u_np, ctx.v_np, g_np)
            grad_u = _from_numpy_like(vjp.grad_u, ctx.u_ref) if ctx.needs_input_grad[0] else None
            grad_v = _from_numpy_like(vjp.grad_v, ctx.v_ref) if ctx.needs_input_grad[1] else None
            grad_p = (
                _from_numpy_like(vjp.grad_ctrlpts, ctx.p_ref) if ctx.needs_input_grad[2] else None
            )
            grad_w = None
            if ctx.w_ref is not None and ctx.needs_input_grad[3] and vjp.grad_weights is not None:
                grad_w = _from_numpy_like(vjp.grad_weights, ctx.w_ref)
            return grad_u, grad_v, grad_p, grad_w, None, None, None, None

        b_size = math.prod(batch)
        if b_size == 0:
            grad_u = torch.zeros_like(ctx.u_ref) if ctx.needs_input_grad[0] else None
            grad_v = torch.zeros_like(ctx.v_ref) if ctx.needs_input_grad[1] else None
            grad_p = torch.zeros_like(ctx.p_ref) if ctx.needs_input_grad[2] else None
            grad_w = (
                torch.zeros_like(ctx.w_ref)
                if ctx.w_ref is not None and ctx.needs_input_grad[3]
                else None
            )
            return grad_u, grad_v, grad_p, grad_w, None, None, None, None

        g_np = _to_f64_numpy(grad_out)
        mu, mv = ctx.u_np.shape[0], ctx.v_np.shape[0]
        nu, nv, dim = ctx.p_shape[-3], ctx.p_shape[-2], ctx.p_shape[-1]
        g_b = g_np.reshape(b_size, mu, mv, dim)
        if ctx.shared_w:
            g_pack = np.ascontiguousarray(g_b.transpose(1, 2, 0, 3).reshape(mu, mv, b_size * dim))
            vjp = surface_eval_grid_vjp(ctx.surf, ctx.u_np, ctx.v_np, g_pack)
            grad_u = _from_numpy_like(vjp.grad_u, ctx.u_ref) if ctx.needs_input_grad[0] else None
            grad_v = _from_numpy_like(vjp.grad_v, ctx.v_ref) if ctx.needs_input_grad[1] else None
            grad_p = None
            if ctx.needs_input_grad[2]:
                gp_full = (
                    vjp.grad_ctrlpts.reshape(nu, nv, b_size, dim)
                    .transpose(2, 0, 1, 3)
                    .reshape(*batch, nu, nv, dim)
                )
                grad_p = _from_numpy_like(_reduce_broadcast_grad(gp_full, ctx.p_shape), ctx.p_ref)
            grad_w = None
            if ctx.w_ref is not None and ctx.needs_input_grad[3] and vjp.grad_weights is not None:
                grad_w = _from_numpy_like(
                    np.ascontiguousarray(vjp.grad_weights.reshape(ctx.w_shape)), ctx.w_ref
                )
            return grad_u, grad_v, grad_p, grad_w, None, None, None, None

        gu_acc = np.zeros_like(ctx.u_np)
        gv_acc = np.zeros_like(ctx.v_np)
        gp_list: list[np.ndarray] = []
        gw_list: list[np.ndarray] = []
        for bi, s in enumerate(ctx.surfs):
            vjp = surface_eval_grid_vjp(s, ctx.u_np, ctx.v_np, np.ascontiguousarray(g_b[bi]))
            gu_acc += vjp.grad_u
            gv_acc += vjp.grad_v
            gp_list.append(vjp.grad_ctrlpts)
            assert vjp.grad_weights is not None
            gw_list.append(vjp.grad_weights)
        grad_u = _from_numpy_like(gu_acc, ctx.u_ref) if ctx.needs_input_grad[0] else None
        grad_v = _from_numpy_like(gv_acc, ctx.v_ref) if ctx.needs_input_grad[1] else None
        grad_p = None
        if ctx.needs_input_grad[2]:
            gp_full = np.stack(gp_list, axis=0).reshape(*batch, nu, nv, dim)
            grad_p = _from_numpy_like(_reduce_broadcast_grad(gp_full, ctx.p_shape), ctx.p_ref)
        grad_w = None
        if ctx.w_ref is not None and ctx.needs_input_grad[3]:
            gw_full = np.stack(gw_list, axis=0).reshape(*batch, nu, nv)
            grad_w = _from_numpy_like(_reduce_broadcast_grad(gw_full, ctx.w_shape), ctx.w_ref)
        return grad_u, grad_v, grad_p, grad_w, None, None, None, None


def eval_curve(
    u: Tensor,
    ctrlpts: Tensor,
    knots: npt.ArrayLike,
    degree: int,
    weights: Tensor | None = None,
) -> Tensor:
    return _EvalCurveFn.apply(u, ctrlpts, weights, _as_f64_1d(knots), int(degree))


def eval_curve_ders(
    u: Tensor,
    ctrlpts: Tensor,
    knots: npt.ArrayLike,
    degree: int,
    order: int = 1,
    weights: Tensor | None = None,
) -> Tensor:
    return _EvalCurveDersFn.apply(
        u, ctrlpts, weights, _as_f64_1d(knots), int(degree), int(order)
    )


def eval_surface(
    u: Tensor,
    v: Tensor,
    ctrlpts: Tensor,
    knots_u: npt.ArrayLike,
    knots_v: npt.ArrayLike,
    degree_u: int,
    degree_v: int,
    weights: Tensor | None = None,
) -> Tensor:
    return _EvalSurfaceFn.apply(
        u,
        v,
        ctrlpts,
        weights,
        _as_f64_1d(knots_u),
        _as_f64_1d(knots_v),
        int(degree_u),
        int(degree_v),
    )


def eval_surface_grid(
    us: Tensor,
    vs: Tensor,
    ctrlpts: Tensor,
    knots_u: npt.ArrayLike,
    knots_v: npt.ArrayLike,
    degree_u: int,
    degree_v: int,
    weights: Tensor | None = None,
) -> Tensor:
    return _EvalSurfaceGridFn.apply(
        us,
        vs,
        ctrlpts,
        weights,
        _as_f64_1d(knots_u),
        _as_f64_1d(knots_v),
        int(degree_u),
        int(degree_v),
    )
