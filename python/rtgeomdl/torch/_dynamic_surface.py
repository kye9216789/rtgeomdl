"""Dynamic surface values and first-order transposes on resident FP64 plans."""

import numpy as np
import torch

from ._common import _dtype_eps_f64, _promote_dtypes, _reject_higher_order_autograd
from ._dynamic_curve import _prepare


def _in_domain(x, plan):
    lo, hi = float(plan._host[plan.degree]), float(plan._host[plan.n_ctrl])
    # Mirror the native two-epsilon snap halo. Admitted plans have
    # bounded endpoints, so neither expanded bound can be infinite.
    tol = 2 * (_dtype_eps_f64(x.dtype) or 0.)
    z = x.double()
    return ((z >= lo - tol * max(abs(lo), hi-lo)) &
            (z <= hi + tol * max(abs(hi), hi-lo))).all()


def _axis(plan, x, differentiate):
    # Clamp inside the custom forward so the VJP uses the endpoint slope.
    if x.dtype != torch.float64:
        x = x.double().clamp(float(plan._host[plan.degree]), float(plan._host[plan.n_ctrl]))
    cols, row = plan.trusted(x.double())
    derivative = plan.trusted(x.double(), 1)[1] if differentiate else None
    return cols, row, derivative


def _outer(a, b):
    return (a.unsqueeze(-1) * b.unsqueeze(-2)).flatten(-2)


class _Scattered(torch.autograd.Function):
    """Gather only active pairs. All saved arrays own their forward data."""

    @staticmethod
    def forward(ctx, u, v, p, w, up, vp):
        i, a, da = _axis(up, u, ctx.needs_input_grad[0])
        j, b, db = _axis(vp, v, ctx.needs_input_grad[1])
        ids = (i.unsqueeze(-1) * vp.n_ctrl + j.unsqueeze(-2)).flatten()
        h = _outer(a, b)
        points = p.double().flatten(-3, -2).index_select(-2, ids).unflatten(-2, h.shape)
        local = None if w is None else w.double().flatten(-2).index_select(-1, ids).unflatten(-1, h.shape)
        factor = None if local is None else local / (h * local).sum(-1, keepdim=True)
        r = h if factor is None else h * factor
        anchor = r.argmax(-1, keepdim=True)
        points, index = torch.broadcast_tensors(points, anchor.unsqueeze(-1))
        origin = points.gather(-2, index[..., :1, :])
        centered = points - origin
        value = (r.unsqueeze(-1) * centered).sum(-2)
        delta = centered - value.unsqueeze(-2) if w is not None else centered

        def tangent(row):
            coeff = row if factor is None else row * factor
            return (coeff.unsqueeze(-1) * delta).sum(-2)

        du = tangent(_outer(da, b)) if da is not None else None
        dv = tangent(_outer(a, db)) if db is not None else None
        dw = (r / local).unsqueeze(-1) * delta if ctx.needs_input_grad[3] else None
        ctx.pshape = p.shape
        ctx.wshape = None if w is None else w.shape
        ctx.save_for_backward(ids, r, du, dv, dw)
        return (value + origin.squeeze(-2)).to(_promote_dtypes(u, v, p, w))

    @staticmethod
    def backward(ctx, grad):
        _reject_higher_order_autograd("eval_surface", "NurbsSurfaceLayer")
        ids, r, du, dv, dw = ctx.saved_tensors
        g = grad.double()

        def axis(d):
            return None if d is None else (d * g).sum(-1).sum_to_size(g.shape[-2])

        dp = None
        if ctx.needs_input_grad[2]:
            shape = ctx.pshape
            net = g.new_zeros(shape).flatten(-3, -2)
            part = (r.unsqueeze(-1) * g.unsqueeze(-2)).flatten(-3, -2)
            part = part.sum_to_size(*shape[:-3], ids.numel(), shape[-1])
            dp = net.index_add_(-2, ids, part).view(shape)
        if dw is not None:
            shape = ctx.wshape
            net = g.new_zeros(shape).flatten(-2)
            part = (dw * g.unsqueeze(-2)).sum(-1).flatten(-2)
            dw = net.index_add_(-1, ids, part.sum_to_size(*shape[:-2], ids.numel())).view(shape)
        return axis(du), axis(dv), dp, dw, None, None


def _surface_trusted(up, vp, u, v, p, w):
    """Prevalidated resident inputs. No host decision or sample caching."""
    return _Scattered.apply(u, v, p, w, up, vp)


def _try_surface(u, v, p, w, ku, kv, pu, pv):
    """One checked decision. Delegate invalid and extreme data to native."""
    if (u.ndim != 1 or v.ndim != 1 or u.numel() != v.numel()
            or p.ndim < 3 or not p.shape[-1] or not (1 <= pu <= 8 and 1 <= pv <= 8)):
        return None
    nu, nv = p.shape[-3:-1]
    if nu <= pu or nv <= pv or ku.size != nu + pu + 1 or kv.size != nv + pv + 1:
        return None
    if w is not None:
        if w.shape[-2:] != (nu, nv):
            return None
        try:
            np.broadcast_shapes(p.shape[:-3], w.shape[:-2])
        except ValueError:
            return None
    supported = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    for t in (u, v, p, w):
        if t is not None and (t.device != p.device or t.dtype not in supported or t.layout != torch.strided):
            return None
    stream = torch.cuda.current_stream(p.device).cuda_stream if p.is_cuda else 0
    up = _prepare(ku.tobytes(), pu, p.device, stream)
    vp = _prepare(kv.tobytes(), pv, p.device, stream)
    if up is None or vp is None:
        return None
    ok = _in_domain(u, up) & _in_domain(v, vp)
    magnitude = p.double().abs()
    ok = ok & (magnitude <= 2.**32).all()
    if w is not None:
        weight = w.double()
        ok = ok & ((weight >= 2.**-32) & (weight <= 2.**32)).all()
        # Keep extreme coordinates on native for all grad modes.
        if p.dtype == torch.float64:
            ok = ok & ((magnitude == 0) | (magnitude >= 2.**-988)).all()
    if not bool(ok):
        return None
    return _surface_trusted(up, vp, u, v, p, w)
