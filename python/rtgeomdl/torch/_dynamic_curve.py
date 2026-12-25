"""Local curve contractions for changing samples. No sample or control cache."""

from functools import lru_cache
from math import comb

import numpy as np
import torch
from torch import Tensor

from ._common import _promote_dtypes, _reject_higher_order_autograd
from ._dynamic_basis import _LocalBasis


class _FirstOrder(torch.autograd.Function):
    """Keep the Tier 2 loss differentiation contract on the tensor path."""

    @staticmethod
    def forward(ctx, value, name):
        ctx.name = name
        return value.clone()

    @staticmethod
    def backward(ctx, grad):
        _reject_higher_order_autograd(ctx.name, "NurbsCurveLayer")
        return grad, None


def _curve_trusted(
    plan: _LocalBasis, u: Tensor, ctrlpts: Tensor, weights: Tensor | None,
    order: int | None,
) -> Tensor:
    """Evaluate prevalidated inputs on the plan's device, with FP64 intermediates.

    None returns values only. An explicit order includes rows zero through
    order. Callers guarantee valid shapes, in-domain samples, finite controls,
    positive weights and representable intermediates. Recompute on every call.
    """
    dtype = _promote_dtypes(u, ctrlpts, weights)
    # Own the sample snapshot. index_select owns the gathered controls and
    # weights, including when an input is an externally writable view.
    x = u.to(dtype=torch.float64, copy=True)
    cols, row = plan.trusted(x)
    flat = cols.flatten()
    # Promote before gathering so repeated indices also reduce in FP64.
    points = ctrlpts.double().index_select(-2, flat).unflatten(-2, cols.shape)
    w = None if weights is None else weights.double().index_select(-1, flat).unflatten(-1, cols.shape)
    if w is not None:
        # Use the same local scale for every homogeneous derivative row.
        # The quotient is invariant to that scale, so hold it fixed for AD.
        # This keeps the denominator near one before the incoming seed is
        # divided by it, even when inactive controls have much larger weights.
        scale = (row.detach() * w.detach()).sum(-1, keepdim=True)
        w = w / scale
    # Center on the control with largest local contribution. An inactive
    # outlier must not displace the origin at a stationary point. At an
    # interpolating endpoint this also preserves the exact endpoint value.
    # Differentiate the translation too. The anchor's own displacement
    # is identically zero. Exclude that term from both sides of the
    # subtraction so its gradient is the residual of the other controls,
    # even when the dominant coefficient rounds to one.
    influence = row.detach() if w is None else row.detach() * w.detach()
    anchor = influence.argmax(-1, keepdim=True).unsqueeze(-1)
    _, index = torch.broadcast_tensors(points[..., :1, :], anchor)
    expanded = points.expand(*index.shape[:-2], -1, -1)
    origin = expanded.gather(-2, index).squeeze(-2)
    points = (points - origin.unsqueeze(-2)).scatter(-2, index, 0.)
    derivatives: list[Tensor] = []
    denominators: list[Tensor] = []
    for k in range((order or 0) + 1):
        if k:
            _, row = plan.trusted(x, k)
        coeff = row if w is None else row * w
        value = (coeff.unsqueeze(-1) * points).sum(-2)
        if w is not None:
            # Differentiate W C = A. Above degree A and W vanish, but
            # quotient derivatives generally do not.
            den = coeff.sum(-1, keepdim=True)
            if k == 0:
                # W / scale is exactly one at this evaluation point.
                # Re-summing normalized terms can round below one and
                # overflow a maximum seed. Keep the full differential.
                den = (den - den.detach()) + 1.
            denominators.append(den)
            for i in range(1, min(k, plan.degree) + 1):
                value = value - comb(k, i) * denominators[i] * derivatives[k-i]
            value = value / denominators[0]
        derivatives.append(value)
    derivatives[0] = derivatives[0] + origin
    result = derivatives[0] if order is None else torch.stack(derivatives, -2)
    name = "eval_curve" if order is None else "eval_curve_ders"
    return _FirstOrder.apply(result.to(dtype), name)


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
    ok = ok & (ctrlpts.double().abs() <= 2.**32).all()
    if weights is not None:
        w = weights.double()
        ok = ok & ((w >= 2.**-32) & (w <= 2.**32)).all()
    if not bool(ok):
        return None
    return _curve_trusted(plan, u, ctrlpts, weights, order)
