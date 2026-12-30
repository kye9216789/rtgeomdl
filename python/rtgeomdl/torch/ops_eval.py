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
from rtgeomdl.torch._dynamic_curve import (
    PreparedCurveKnots, _reject_knot_grad, _resident_curve, _try_curve,
)
from rtgeomdl.torch._dynamic_surface import _try_surface
from rtgeomdl.torch._common import (
    _as_f64_1d,
    _broadcast_np_batch,
    _from_numpy_device_dtype,
    _from_numpy_like,
    _promote_dtypes,
    _reject_higher_order_autograd,
    _require_same_device,
    _snap_params_to_domain,
    _snapshot_f64,
    _to_f64_numpy,
)


def _can_pack_channels(values: np.ndarray) -> bool:
    # Packing shares the scalar kernel's scaling and sparse-support decisions.
    # Keep zeros (possible single-control axes), extreme exponents and wide
    # ranges on the member-wise path. This conservative subset of the Rust
    # cp_needs_weight_norm / wide_range limits also leaves headroom for shifts.
    if not values.size:
        return False
    magnitudes = np.abs(values)
    lo, hi = magnitudes.min(), magnitudes.max()
    return 1e-100 <= lo and hi <= 1e100 and lo >= np.sqrt(np.finfo(float).eps) * hi


def _pack_shared_channels(values: np.ndarray) -> np.ndarray:
    # One rational basis for every batch member. Keep the coordinate
    # channels adjacent so the scalar evaluator also sums shared VJPs.
    return np.ascontiguousarray(
        np.moveaxis(values, 0, -2).reshape(*values.shape[1:-1], values.shape[0] * values.shape[-1])
    )


def _unpack_shared_channels(values: np.ndarray, batch: tuple[int, ...], dim: int) -> np.ndarray:
    expanded = values.reshape(*values.shape[:-1], math.prod(batch), dim)
    return np.ascontiguousarray(
        np.moveaxis(expanded, -2, 0).reshape(*batch, *values.shape[:-1], dim)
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
        if u.ndim != 1:
            raise ValueError(f"expected 1D u, got shape {tuple(u.shape)}")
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

        ctx.u_np = _snapshot_f64(u_np, u)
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
            _validate_empty_curve_batch(
                u_np, n_ctrl, dim, w_np, shared_w, knots_np, degree, None, p_np
            )
            ctx.curve = None
            ctx.curves = None
            return ctrlpts.new_empty((*batch, u_np.shape[0], dim), dtype=out_dtype)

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
        out_np = eval_ders_curves_batch(knots_np, degree, p_b, u_np, 0, weights=w_in).reshape(
            *batch, u_np.shape[0], dim
        )
        ctx.curve = None
        ctx.knots_np = knots_np.copy()
        ctx.degree = degree
        ctx.p_b = _snapshot_f64(p_b, ctrlpts)
        ctx.w_in = _snapshot_f64(w_in, weights) if w_in is not None else None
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
        g_b = np.ascontiguousarray(g_np.reshape(b_size, m, dim))
        vjp = curve_eval_vjp_batch(
            ctx.knots_np, ctx.degree, ctx.p_b, ctx.u_np, g_b, weights=ctx.w_in
        )
        grad_u = _from_numpy_like(vjp.grad_u, ctx.u_ref) if ctx.needs_input_grad[0] else None
        grad_p = None
        if ctx.needs_input_grad[1]:
            gp_full = vjp.grad_ctrlpts.reshape(*batch, n_ctrl, dim)
            grad_p = _from_numpy_like(_reduce_broadcast_grad(gp_full, ctx.p_shape), ctx.p_ref)
        grad_w = None
        if ctx.w_ref is not None and ctx.needs_input_grad[2] and vjp.grad_weights is not None:
            if ctx.shared_w:
                grad_w = _from_numpy_like(
                    np.ascontiguousarray(vjp.grad_weights.reshape(ctx.w_shape)), ctx.w_ref
                )
            else:
                gw_full = vjp.grad_weights.reshape(*batch, n_ctrl)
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
        if u.ndim != 1:
            raise ValueError(f"expected 1D u, got shape {tuple(u.shape)}")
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

        ctx.u_np = _snapshot_f64(u_np, u)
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
            _validate_empty_curve_batch(
                u_np, n_ctrl, dim, w_np, shared_w, knots_np, degree, order, p_np
            )
            ctx.curve = None
            ctx.curves = None
            return ctrlpts.new_empty((*batch, u_np.shape[0], k1, dim), dtype=out_dtype)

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
        ctx.curve = None
        ctx.knots_np = knots_np.copy()
        ctx.degree = degree
        ctx.p_b = _snapshot_f64(p_b, ctrlpts)
        ctx.w_in = _snapshot_f64(w_in, weights) if w_in is not None else None
        if shared_w and w_in is not None and b_size > 1 and _can_pack_channels(p_b):
            ctx.curve = NurbsCurve(degree, _pack_shared_channels(p_b), knots_np, w_in)
            raw = ctx.curve.eval_ders_batch(u_np, order)
            return _from_numpy_device_dtype(
                _unpack_shared_channels(raw, batch, dim), ctrlpts.device, out_dtype
            )
        out_np = eval_ders_curves_batch(knots_np, degree, p_b, u_np, order, weights=w_in).reshape(
            *batch, u_np.shape[0], k1, dim
        )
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
        g_b = np.ascontiguousarray(g_np.reshape(b_size, m, k1, dim))
        packed = ctx.curve is not None and _can_pack_channels(g_b)
        if packed:
            vjp = curve_eval_ders_vjp(ctx.curve, ctx.u_np, ctx.order, _pack_shared_channels(g_b))
        else:
            vjp = curve_eval_ders_vjp_batch(
                ctx.knots_np, ctx.degree, ctx.p_b, ctx.u_np, ctx.order, g_b, weights=ctx.w_in
            )
        grad_u = _from_numpy_like(vjp.grad_u, ctx.u_ref) if ctx.needs_input_grad[0] else None
        grad_p = None
        if ctx.needs_input_grad[1]:
            gp_full = (
                _unpack_shared_channels(vjp.grad_ctrlpts, batch, dim)
                if packed
                else vjp.grad_ctrlpts.reshape(*batch, n_ctrl, dim)
            )
            grad_p = _from_numpy_like(_reduce_broadcast_grad(gp_full, ctx.p_shape), ctx.p_ref)
        grad_w = None
        if ctx.w_ref is not None and ctx.needs_input_grad[2] and vjp.grad_weights is not None:
            if ctx.shared_w:
                grad_w = _from_numpy_like(
                    np.ascontiguousarray(vjp.grad_weights.reshape(ctx.w_shape)), ctx.w_ref
                )
            else:
                gw_full = vjp.grad_weights.reshape(*batch, n_ctrl)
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
        if u.ndim != 1:
            raise ValueError(f"expected 1D u, got shape {tuple(u.shape)}")
        if v.ndim != 1:
            raise ValueError(f"expected 1D v, got shape {tuple(v.shape)}")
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

        ctx.u_np = _snapshot_f64(u_np, u)
        ctx.v_np = _snapshot_f64(v_np, v)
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
                u_np,
                v_np,
                nu,
                nv,
                dim,
                w_np,
                shared_w,
                knots_u_np,
                knots_v_np,
                degree_u,
                degree_v,
                False,
                p_np,
            )
            ctx.surf = None
            ctx.surfs = None
            return ctrlpts.new_empty((*batch, u_np.shape[0], dim), dtype=out_dtype)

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
        ctx.surf = None
        ctx.knots_u_np = knots_u_np.copy()
        ctx.knots_v_np = knots_v_np.copy()
        ctx.degree_u = degree_u
        ctx.degree_v = degree_v
        ctx.p_b = _snapshot_f64(p_b, ctrlpts)
        ctx.w_in = _snapshot_f64(w_in, weights) if w_in is not None else None
        if shared_w and w_in is not None and b_size > 1 and _can_pack_channels(p_b):
            ctx.surf = NurbsSurface(
                degree_u, degree_v, _pack_shared_channels(p_b), knots_u_np, knots_v_np, w_in
            )
            raw = ctx.surf.eval_batch(u_np, v_np)
            return _from_numpy_device_dtype(
                _unpack_shared_channels(raw, batch, dim), ctrlpts.device, out_dtype
            )
        out_np = eval_surfaces_batch(
            knots_u_np, knots_v_np, degree_u, degree_v, p_b, u_np, v_np, weights=w_in
        ).reshape(*batch, u_np.shape[0], dim)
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
        g_b = np.ascontiguousarray(g_np.reshape(b_size, m, dim))
        packed = ctx.surf is not None and _can_pack_channels(g_b)
        if packed:
            vjp = surface_eval_vjp(ctx.surf, ctx.u_np, ctx.v_np, _pack_shared_channels(g_b))
        else:
            vjp = surface_eval_vjp_batch(
                ctx.knots_u_np,
                ctx.knots_v_np,
                ctx.degree_u,
                ctx.degree_v,
                ctx.p_b,
                ctx.u_np,
                ctx.v_np,
                g_b,
                weights=ctx.w_in,
            )
        grad_u = _from_numpy_like(vjp.grad_u, ctx.u_ref) if ctx.needs_input_grad[0] else None
        grad_v = _from_numpy_like(vjp.grad_v, ctx.v_ref) if ctx.needs_input_grad[1] else None
        grad_p = None
        if ctx.needs_input_grad[2]:
            gp_full = (
                _unpack_shared_channels(vjp.grad_ctrlpts, batch, dim)
                if packed
                else vjp.grad_ctrlpts.reshape(*batch, nu, nv, dim)
            )
            grad_p = _from_numpy_like(_reduce_broadcast_grad(gp_full, ctx.p_shape), ctx.p_ref)
        grad_w = None
        if ctx.w_ref is not None and ctx.needs_input_grad[3] and vjp.grad_weights is not None:
            if ctx.shared_w:
                grad_w = _from_numpy_like(
                    np.ascontiguousarray(vjp.grad_weights.reshape(ctx.w_shape)), ctx.w_ref
                )
            else:
                gw_full = vjp.grad_weights.reshape(*batch, nu, nv)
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
        if us.ndim != 1:
            raise ValueError(f"expected 1D us, got shape {tuple(us.shape)}")
        if vs.ndim != 1:
            raise ValueError(f"expected 1D vs, got shape {tuple(vs.shape)}")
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

        ctx.u_np = _snapshot_f64(u_np, us)
        ctx.v_np = _snapshot_f64(v_np, vs)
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
                u_np,
                v_np,
                nu,
                nv,
                dim,
                w_np,
                shared_w,
                knots_u_np,
                knots_v_np,
                degree_u,
                degree_v,
                True,
                p_np,
            )
            ctx.surf = None
            ctx.surfs = None
            return ctrlpts.new_empty((*batch, mu, mv, dim), dtype=out_dtype)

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
        out_np = eval_surfaces_grid_batch(
            knots_u_np, knots_v_np, degree_u, degree_v, p_b, u_np, v_np, weights=w_in
        ).reshape(*batch, mu, mv, dim)
        ctx.surf = None
        ctx.knots_u_np = knots_u_np.copy()
        ctx.knots_v_np = knots_v_np.copy()
        ctx.degree_u = degree_u
        ctx.degree_v = degree_v
        ctx.p_b = _snapshot_f64(p_b, ctrlpts)
        ctx.w_in = _snapshot_f64(w_in, weights) if w_in is not None else None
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
        g_b = np.ascontiguousarray(g_np.reshape(b_size, mu, mv, dim))
        vjp = surface_eval_grid_vjp_batch(
            ctx.knots_u_np,
            ctx.knots_v_np,
            ctx.degree_u,
            ctx.degree_v,
            ctx.p_b,
            ctx.u_np,
            ctx.v_np,
            g_b,
            weights=ctx.w_in,
        )
        grad_u = _from_numpy_like(vjp.grad_u, ctx.u_ref) if ctx.needs_input_grad[0] else None
        grad_v = _from_numpy_like(vjp.grad_v, ctx.v_ref) if ctx.needs_input_grad[1] else None
        grad_p = None
        if ctx.needs_input_grad[2]:
            gp_full = vjp.grad_ctrlpts.reshape(*batch, nu, nv, dim)
            grad_p = _from_numpy_like(_reduce_broadcast_grad(gp_full, ctx.p_shape), ctx.p_ref)
        grad_w = None
        if ctx.w_ref is not None and ctx.needs_input_grad[3] and vjp.grad_weights is not None:
            if ctx.shared_w:
                grad_w = _from_numpy_like(
                    np.ascontiguousarray(vjp.grad_weights.reshape(ctx.w_shape)), ctx.w_ref
                )
            else:
                gw_full = vjp.grad_weights.reshape(*batch, nu, nv)
                grad_w = _from_numpy_like(_reduce_broadcast_grad(gw_full, ctx.w_shape), ctx.w_ref)
        return grad_u, grad_v, grad_p, grad_w, None, None, None, None


def _resident_queries(u, knots):
    if u.ndim >= 2 or isinstance(knots, PreparedCurveKnots):
        return True
    if isinstance(knots, Tensor):
        return knots.ndim >= 2
    return np.asarray(knots, dtype=object).ndim >= 2


def _curve_knots_1d(knots, degree):
    if isinstance(knots, Tensor):
        if knots.is_complex() or knots.dtype == torch.bool:
            raise TypeError("expected real knots")
        if not knots.is_floating_point():
            return host_knots(knots.detach().cpu().resolve_neg().numpy(), degree, np.float64)
        _reject_knot_grad(knots)
        return _as_f64_1d(knots)
    return host_knots(knots, degree, np.float64)


def eval_curve(
    u: Tensor,
    ctrlpts: Tensor,
    knots: npt.ArrayLike | Tensor | PreparedCurveKnots,
    degree: int,
    weights: Tensor | None = None,
) -> Tensor:
    if _resident_queries(u, knots):
        return _resident_curve(u, ctrlpts, knots, degree, 0, weights).squeeze(-2)
    k, p = _curve_knots_1d(knots, int(degree)), int(degree)
    if ctrlpts.is_cuda:
        result = _try_curve(u, ctrlpts, weights, k, p, None)
        if result is not None:
            return result
    return _EvalCurveFn.apply(u, ctrlpts, weights, k, p)


def eval_curve_ders(
    u: Tensor,
    ctrlpts: Tensor,
    knots: npt.ArrayLike | Tensor | PreparedCurveKnots,
    degree: int,
    order: int = 1,
    weights: Tensor | None = None,
) -> Tensor:
    if _resident_queries(u, knots):
        return _resident_curve(u, ctrlpts, knots, degree, order, weights)
    k, p, d = _curve_knots_1d(knots, int(degree)), int(degree), int(order)
    if ctrlpts.is_cuda:
        result = _try_curve(u, ctrlpts, weights, k, p, d)
        if result is not None:
            return result
    return _EvalCurveDersFn.apply(u, ctrlpts, weights, k, p, d)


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
    args = (_as_f64_1d(knots_u), _as_f64_1d(knots_v), int(degree_u), int(degree_v))
    if ctrlpts.is_cuda:
        result = _try_surface(u, v, ctrlpts, weights, *args)
        if result is not None:
            return result
    return _EvalSurfaceFn.apply(u, v, ctrlpts, weights, *args)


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
    args = (_as_f64_1d(knots_u), _as_f64_1d(knots_v), int(degree_u), int(degree_v))
    if ctrlpts.is_cuda:
        result = _try_surface(us, vs, ctrlpts, weights, *args, grid=True)
        if result is not None:
            return result
    return _EvalSurfaceGridFn.apply(us, vs, ctrlpts, weights, *args)
