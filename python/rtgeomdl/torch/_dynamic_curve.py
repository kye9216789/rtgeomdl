"""Local curve contractions for changing samples. No sample or control cache."""

from functools import lru_cache
from math import comb

import numpy as np
import torch
from torch import Tensor

from ._common import _promote_dtypes, _reject_higher_order_autograd
from ._dynamic_basis import _LocalBasis


def _centered_row(coeff, points, k, den, values, residual):
    value = (coeff.unsqueeze(-1) * points).sum(-2)
    if k == 1:
        value = value + (coeff.unsqueeze(-1) * residual).sum(-2)
    # Differentiate W C = A, with W/scale exactly one here.
    for i in range(1, len(den)):
        value = value - comb(k, i) * den[i] * values[k-i]
    return value


class _CurveRows(torch.autograd.Function):
    """Form local Jacobian rows before applying the incoming cotangent."""

    @staticmethod
    def forward(ctx, plan, u, ctrlpts, weights, order, scale_weights):
        x = u.to(dtype=torch.float64, copy=True)
        cols, row = plan.trusted(x)
        flat = cols.flatten()
        points = ctrlpts.double().index_select(-2, flat).unflatten(-2, cols.shape)
        w = None if weights is None else weights.double().index_select(-1, flat).unflatten(-1, cols.shape)
        # Freeze one homogeneous scale across all rows at this sample.
        unit = None if w is None else w / (row * w).sum(-1, keepdim=True)
        coeff = row if unit is None else row * unit
        anchor = coeff.argmax(-1, keepdim=True)
        _, index = torch.broadcast_tensors(points[..., :1, :], anchor.unsqueeze(-1))
        origin = points.expand(*index.shape[:-2], -1, -1).gather(-2, index).squeeze(-2)
        residual = None
        original = points
        points = points - origin.unsqueeze(-2)
        values, rows, den = [], [], []
        last = order or 0
        for k in range(last + 1 + int(ctx.needs_input_grad[1])):
            if k:
                _, row = plan.trusted(x, k)
                coeff = row if unit is None else row * unit
            if k == 1:
                # Error-free TwoDiff recovers low parts of P-origin when
                # a large value anchor contributes little to the slope.
                virtual = original - points
                residual = (original - (points + virtual)) + (virtual - origin.unsqueeze(-2))
            if unit is not None and k <= plan.degree:
                den.append(coeff.sum(-1, keepdim=True))
            value = _centered_row(coeff, points, k, den, values, residual)
            values.append(value)
            if k <= last:
                rows.append(coeff)
        ctx.order = order
        ctx.pshape = ctrlpts.shape
        ctx.wshape = None if weights is None else weights.shape
        ctx.scale_weights = scale_weights
        ctx.save_for_backward(flat, points, w, anchor, residual if scale_weights else None,
                              *values, *rows)
        result = values[0] + origin
        if order is not None:
            result = torch.stack([result, *values[1:last+1]], -2)
        return result.to(_promote_dtypes(u, ctrlpts, weights))

    @staticmethod
    def backward(ctx, grad):
        name = "eval_curve" if ctx.order is None else "eval_curve_ders"
        _reject_higher_order_autograd(name, "NurbsCurveLayer")
        flat, points, w, anchor, residual, *saved = ctx.saved_tensors
        count = (ctx.order or 0) + 1
        values, rows = saved[:-count], saved[-count:]
        seeds = grad.double().unbind(-2) if ctx.order is not None else (grad.double(),)
        _, need_u, need_p, need_w, _, _ = ctx.needs_input_grad
        du = dp = dw = None
        rational, den = [], []
        if ctx.scale_weights:
            # Lift only the weight Jacobian. 128 exponent bits cover the
            # 52-bit subnormal tail and midpoint division by 4*2**32,
            # with room for rounding. Checked coordinates are <= 2**32
            # and order <= 4, leaving headroom for the quotient recurrence.
            points = points * 2.**128
            if residual is not None:
                residual = residual * 2.**128
            weight_values = []
        else:
            weight_values = values
        for k, seed in enumerate(seeds):
            if need_u:
                term = (seed * values[k+1]).sum(-1).sum_to_size(seed.shape[-2])
                du = term if du is None else du + term
            if not (need_p or need_w):
                continue
            # D^k R_i are the control partials. The dominant derivative
            # is the negative sum of its siblings by partition of unity.
            r = rows[k]
            if w is not None:
                den.append(r.sum(-1, keepdim=True))
                for i in range(1, k+1):
                    r = r - comb(k, i) * den[i] * rational[k-i]
                if k:
                    others = r.scatter(-1, anchor, 0.)
                    r = others.scatter(-1, anchor, -others.sum(-1, keepdim=True))
            rational.append(r)
            if need_p:
                term = r.unsqueeze(-1) * seed.unsqueeze(-2)
                dp = term if dp is None else dp + term
            if need_w:
                # Differentiate w_i dC/dw_i = R_i (P_i - C). Finish
                # the coefficient, including 1/w_i, before seeding it.
                if ctx.scale_weights:
                    weight_values.append(_centered_row(rows[k], points, k, den, weight_values, residual))
                partial = r.unsqueeze(-1) * (points - weight_values[0].unsqueeze(-2))
                for i in range(1, k+1):
                    partial = partial - comb(k, i) * rational[k-i].unsqueeze(-1) * weight_values[i].unsqueeze(-2)
                jac = partial / w.unsqueeze(-1)
                if ctx.scale_weights:
                    # Remove the lift from large seeds before multiplication.
                    # For small seeds defer it until after multiplication.
                    large = seed.abs() >= 1.
                    seed = torch.where(large, seed * 2.**-128, seed)
                    product = jac * seed.unsqueeze(-2)
                    term = torch.where(large.unsqueeze(-2), product, product * 2.**-128).sum(-1)
                else:
                    term = (jac * seed.unsqueeze(-2)).sum(-1)
                dw = term if dw is None else dw + term
        if dp is not None:
            local = dp.flatten(-3, -2).sum_to_size(*ctx.pshape[:-2], flat.numel(), ctx.pshape[-1])
            dp = dp.new_zeros(ctx.pshape).index_add_(-2, flat, local)
        if dw is not None:
            local = dw.flatten(-2).sum_to_size(*ctx.wshape[:-1], flat.numel())
            dw = dw.new_zeros(ctx.wshape).index_add_(-1, flat, local)
        return None, du, dp, dw, None, None


def _curve_trusted(
    plan: _LocalBasis, u: Tensor, ctrlpts: Tensor, weights: Tensor | None,
    order: int | None, *, scale_weights: bool = False,
) -> Tensor:
    """Evaluate prevalidated inputs on the plan's device, with FP64 intermediates.

    None returns values only. An explicit order includes rows zero through
    order. Callers guarantee valid shapes, in-domain samples, finite controls,
    positive weights and representable intermediates. Recompute on every call.
    """
    # Avoid preparing an extra derivative for inference with a tracked input.
    return _CurveRows.apply(plan, u if torch.is_grad_enabled() else u.detach(), ctrlpts, weights, order, scale_weights)


@lru_cache(maxsize=8)
def _prepare(raw: bytes, degree: int, device: torch.device, stream: int) -> _LocalBasis | None:
    # Key by contents (mutable host knots) and launch stream (asynchronous
    # setup). Never cache a sample, a graph, or a caller-owned array.
    knots = np.frombuffer(raw, dtype=np.float64)
    if not np.isfinite(knots).all():
        return None
    with np.errstate(over="ignore"):
        widths = np.diff(knots)
    if (widths < 0).any() or (knots[degree+1:] == knots[:-degree-1]).any():
        return None
    if knots[degree] >= knots[-degree-1]:
        return None
    # Bound inverse widths and avoid extreme differences in the quotient
    # recurrence. Outside this fast path let the scaled Rust kernels decide.
    if (widths[widths > 0] < 2.**-64).any() or np.abs(knots).max() > 2.**64:
        return None
    return _LocalBasis(knots, degree, device)


def _try_curve(
    u: Tensor, ctrlpts: Tensor, weights: Tensor | None, knots: np.ndarray,
    degree: int, order: int | None,
) -> Tensor | None:
    """Checked dispatch. Return None to reuse native validation and range handling."""
    if (u.ndim != 1 or ctrlpts.ndim < 2 or not ctrlpts.shape[-1]
            or not 1 <= degree <= 8 or (order is not None and not 0 <= order <= 4)):
        return None
    n = ctrlpts.shape[-2]
    if n <= degree or knots.size != n + degree + 1:
        return None
    tensors = (u, ctrlpts) if weights is None else (u, ctrlpts, weights)
    supported = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    if any(t.device != u.device or t.dtype not in supported or t.layout != torch.strided
           for t in tensors):
        return None
    if weights is not None:
        if weights.shape[-1:] != (n,):
            return None
        try:
            np.broadcast_shapes(ctrlpts.shape[:-2], weights.shape[:-1])
        except ValueError:
            return None
    stream = torch.cuda.current_stream(u.device).cuda_stream if u.is_cuda else 0
    plan = _prepare(knots.tobytes(), degree, u.device, stream)
    if plan is None:
        return None
    # One synchronous decision. Out-of-domain values (including the finite
    # snap halo) go through the canonical native path with original inputs.
    # With up to five derivatives including the VJP, each inverse width
    # costs at most 64 exponent bits and a weight ratio at most 64 more.
    x = u.double()
    ok = ((x >= float(knots[degree])) & (x <= float(knots[n]))).all()
    magnitude = ctrlpts.double().abs()
    ok = ok & (magnitude <= 2.**32).all()
    tiny = None
    if weights is not None:
        if weights.requires_grad and torch.is_grad_enabled() and ctrlpts.dtype == torch.float64:
            # The unseeded midpoint weight partial can lose 32 exponent
            # bits to the weight and two to the basis and displacement.
            # Reserve that headroom even for normal inputs. Exact zero
            # needs none. This does not bound arbitrary cancellation.
            floor = torch.finfo(torch.float64).tiny * 2.**34
            tiny = ((magnitude != 0) & (magnitude < floor)).any()
        w = weights.double()
        ok = ok & ((w >= 2.**-32) & (w <= 2.**32)).all()
    # Encode invalid, ordinary and lifted in one host decision.
    mode = int(ok) if tiny is None else int(ok.to(torch.int8) + (ok & tiny))
    if not mode:
        return None
    return _curve_trusted(plan, u, ctrlpts, weights, order, scale_weights=mode == 2)
