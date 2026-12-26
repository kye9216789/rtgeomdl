"""Dynamic surface values and first-order transposes on resident FP64 plans."""

import numpy as np
import torch

from ._common import (
    _dtype_eps_f64, _is_functorch_tensor, _promote_dtypes, _reject_higher_order_autograd,
)
from ._dynamic_curve import _prepare
from ._triton_scattered_surface import (
    can_use_triton_scattered_surface, centered_scattered_surface_eval,
)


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


def _translation_error(points, origin, offset):
    """TwoDiff low part for a slope whose dominant value has zero slope."""
    virtual = points - offset
    return (points - (offset + virtual)) + (virtual - origin)


def _rational_tangent(points, weights, a, da, b, *, grid):
    """Reduce transverse strips before taking the quotient derivative.

    Normalize each strip separately. Proportional weights then yield the
    same conditional coordinate, independent of the strip's total mass.
    Center across strips before dividing by a potentially tiny span.
    """
    scale = weights.amax(-1, keepdim=True)
    unit = weights / scale
    if grid:
        # (..., U, n, D), with n the number of transverse samples.
        mass = b @ unit.unsqueeze(-1)
        strips = (b @ (points * unit.unsqueeze(-1))) / mass
        mass = mass * scale.unsqueeze(-1)
        origin = strips.amin(-3, keepdim=True).clamp_min(0) + strips.amax(
            -3, keepdim=True).clamp_max(0)
        offset = (strips - origin) * mass

        def apply(row, data):
            return (row @ data.flatten(-2)).unflatten(-1, data.shape[-2:])

        den = apply(a, mass)
        value = apply(a, offset) / den
        return (apply(da, offset) - value * apply(da, mass)) / den

    coeff = unit * b.unsqueeze(-2)
    mass = coeff.sum(-1)
    strips = (points * coeff.unsqueeze(-1)).sum(-2) / mass.unsqueeze(-1)
    mass = mass * scale.squeeze(-1)
    normalized = mass / (a * mass).sum(-1, keepdim=True)
    r = a * normalized
    anchor = r.argmax(-1, keepdim=True)
    origin = strips.gather(-2, anchor.unsqueeze(-1).expand(*strips.shape[:-2], 1, strips.shape[-1]))
    offset = strips - origin
    value = (r.unsqueeze(-1) * offset).sum(-2, keepdim=True)
    slope = (da * normalized).unsqueeze(-1)
    low = _translation_error(strips, origin, offset)
    low_value = (r.unsqueeze(-1) * low).sum(-2, keepdim=True)
    return (slope * (offset - value)).sum(-2) + (slope * (low - low_value)).sum(-2)


# With checked magnitudes <= 2**32 and reciprocal weights <= 2**32,
# lifting by 896 leaves over 60 exponent bits even after subtraction
# and forming a weight partial. This is a finite range extension.
_LIFT = 2.**896


# Bound temporary patch gathers along the sample axis. At 4 nets,
# 12 active controls and 3 channels this is 36 MiB per FP64 patch array.
_SCATTERED_CHUNK = 32768


class _Scattered(torch.autograd.Function):
    """Gather only active pairs. All saved arrays own their forward data."""

    @staticmethod
    def forward(ctx, u, v, p, w, up, vp, lift):
        ctx.lift = lift
        ctx.pshape = p.shape
        ctx.wshape = None if w is None else w.shape
        if u.numel() <= _SCATTERED_CHUNK:
            result = _Scattered._patch(ctx, u, v, p, w, up, vp)
        else:
            # Reassemble coefficients in input order for one global
            # transpose. Reducing per chunk would regroup repeated IDs.
            pieces = [_Scattered._patch(ctx, x, y, p, w, up, vp)
                      for x, y in zip(u.split(_SCATTERED_CHUNK), v.split(_SCATTERED_CHUNK))]
            result = tuple(None if parts[0] is None else torch.cat(parts, dim)
                           for parts, dim in zip(zip(*pieces), (-2, 0, -2, -2, -2, -3)))
        value, ids, r, du, dv, dw = result
        ctx.save_for_backward(ids, r, du, dv, dw)
        return value

    @staticmethod
    def _patch(ctx, u, v, p, w, up, vp):
        i, a, da = _axis(up, u, ctx.needs_input_grad[0])
        j, b, db = _axis(vp, v, ctx.needs_input_grad[1])
        ids = (i.unsqueeze(-1) * vp.n_ctrl + j.unsqueeze(-2)).flatten()
        h = _outer(a, b)
        points = p.double().flatten(-3, -2).index_select(-2, ids).unflatten(-2, h.shape)
        local = None if w is None else w.double().flatten(-2).index_select(-1, ids).unflatten(-1, h.shape)
        den = None if local is None else (h * local).sum(-1, keepdim=True)
        factor = None if local is None else local / den
        r = h if factor is None else h * factor
        anchor = r.argmax(-1, keepdim=True)
        points, index = torch.broadcast_tensors(points, anchor.unsqueeze(-1))
        origin = points.gather(-2, index[..., :1, :])
        centered = points - origin
        value = (r.unsqueeze(-1) * centered).sum(-2)

        low = None
        if da is not None or db is not None:
            low = _translation_error(points, origin, centered)

        def tangent(derivative, swap):
            if derivative is None:
                return None
            if local is None:
                row = _outer(a, derivative) if swap else _outer(derivative, b)
                return (row.unsqueeze(-1) * centered).sum(-2) + (row.unsqueeze(-1) * low).sum(-2)
            shape = (a.shape[-1], b.shape[-1])
            # Translate before weighting: interpolating a nonzero constant
            # independently on each strip can introduce an ulp divided
            # by the span. Keep the translation residual as extra channels
            # until after differentiation (a large anchor can hide a slope).
            net = torch.cat((centered, low), -1).unflatten(-2, shape)
            weights = local.unflatten(-1, shape)
            if swap:
                result = _rational_tangent(net.transpose(-3, -2), weights.transpose(-2, -1),
                                           b, derivative, a, grid=False)
            else:
                result = _rational_tangent(net, weights, a, derivative, b, grid=False)
            high, correction = result.chunk(2, -1)
            return high + correction

        du = tangent(da, False)
        dv = tangent(db, True)
        dw = None
        if ctx.needs_input_grad[3]:
            # Recompute only the weight partial in lifted units. Scaling
            # the rounded output would not recover a lost small mean.
            if ctx.lift:
                centered = centered * _LIFT
                mean = (r.unsqueeze(-1) * centered).sum(-2)
            else:
                mean = value
            # h / den can round to zero before the displacement restores
            # its range. Normalize by the checked upper weight bound so
            # den is at most one (up to basis rounding). Use h directly
            # to avoid rounding through the local rational coefficient.
            unit = 2.**-32
            basis = h / (den * unit)
            # basis <= 2**64 and lifted displacement <= 2**930.
            # Restore after multiplication to retain small displacements.
            dw = (basis.unsqueeze(-1) * (centered - mean.unsqueeze(-2))).mul_(unit)
        output = (value + origin.squeeze(-2)).to(_promote_dtypes(u, v, p, w))
        return output, ids, r, du, dv, dw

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
            if ctx.lift:
                # Restore each channel independently. Downscale large
                # seeds first, but keep subnormal seeds intact until
                # after the product with the lifted Jacobian.
                large = g.abs() >= 1.
                seed = torch.where(large, g * (1 / _LIFT), g)
                product = dw * seed.unsqueeze(-2)
                product = torch.where(large.unsqueeze(-2), product, product * (1 / _LIFT))
            else:
                product = dw * g.unsqueeze(-2)
            part = product.sum(-1).flatten(-2)
            dw = net.index_add_(-1, ids, part.sum_to_size(*shape[:-2], ids.numel())).view(shape)
        return axis(du), axis(dv), dp, dw, None, None, None


def _dense_axis(plan, x, differentiate):
    ids, row, derivative = _axis(plan, x, differentiate)

    def expand(values):
        return values.new_zeros((x.numel(), plan.n_ctrl)).scatter_(1, ids, values)

    return expand(row), None if derivative is None else expand(derivative)


def _product(a, b, net, *, first=None):
    """Apply A and B along independent net axes, minimizing the first result."""
    if first == "v" or (first is None and a.shape[0] * b.shape[1] > b.shape[0] * a.shape[1]):
        return _product(b, a, net.transpose(-3, -2), first="u").transpose(-3, -2)
    tmp = (a @ net.flatten(-2)).unflatten(-1, net.shape[-2:])
    return b @ tmp


class _Grid(torch.autograd.Function):
    """Separable contractions. Never gather local patches per grid point."""

    @staticmethod
    def forward(ctx, u, v, p, w, up, vp):
        a, da = _dense_axis(up, u, ctx.needs_input_grad[0])
        b, db = _dense_axis(vp, v, ctx.needs_input_grad[1])
        net = p.double()
        weight = scale = None
        if w is not None:
            # Divide out the common scale before forming homogeneous data
            # and seeding its transpose (including equal extreme weights).
            scale = w.double().amax((-2, -1), keepdim=True)
            weight = (w.double() / scale).unsqueeze(-1)
            # Center homogeneous coordinates to avoid differentiating a
            # large constant translation. Subtraction also snapshots p.
            # Project zero onto each coordinate range. A remote large
            # control must not erase a tiny endpoint by translation.
            origin = net.amin((-3, -2), keepdim=True).clamp_min(0) + net.amax(
                (-3, -2), keepdim=True).clamp_max(0)
            net = net - origin
            weighted, channel = torch.broadcast_tensors(net * weight, weight)
            data = torch.cat((weighted, channel[..., :1]), -1)
        else:
            data = net
        value = _product(a, b, data)
        den = None
        if weight is not None:
            den = value[..., -1:]
            value = value[..., :-1] / den

        def tangent(derivative, swap):
            if derivative is None:
                return None
            if weight is None:
                if swap:
                    return _product(a, derivative, data, first="v")
                return _product(derivative, b, data, first="u")
            if swap:
                return _rational_tangent(net.transpose(-3, -2), w.double().transpose(-2, -1),
                                         b, derivative, a, grid=True).transpose(-3, -2)
            return _rational_tangent(net, w.double(), a, derivative, b, grid=True)

        du = tangent(da, False)
        dv = tangent(db, True)
        ctx.pshape = p.shape
        ctx.wshape = None if w is None else w.shape
        need_w = ctx.needs_input_grad[3]
        ctx.save_for_backward(a, b, du, dv, weight, scale, den, net if need_w else None,
                              value if need_w else None)
        result = value if weight is None else value + origin
        return result.to(_promote_dtypes(u, v, p, w))

    @staticmethod
    def backward(ctx, grad):
        _reject_higher_order_autograd("eval_surface_grid", "NurbsSurfaceLayer")
        a, b, du, dv, weight, scale, den, net, value = ctx.saved_tensors
        g = grad.double()
        if du is not None:
            du = (du * g).sum((-1, -2)).sum_to_size(a.shape[0])
        if dv is not None:
            dv = (dv * g).sum((-1, -3)).sum_to_size(b.shape[0])
        dp = dw = None
        if ctx.needs_input_grad[2] or net is not None:
            # In a rational grid the transpose applies 1/den before
            # summing and dividing by the weight scale. Separate large
            # and small FP64 seeds so a large sibling cannot flush a
            # subnormal contribution. 192 bits cover a 64-bit ratio,
            # two 32-bit factors and the 52-bit subnormal tail.
            split = den is not None and grad.dtype == torch.float64
            if split:
                large = g.abs() >= 1.
                g = torch.stack((torch.where(large, g, 0.) * 2.**-192,
                                 torch.where(large, 0., g) * 2.**192))

            def restore(part, shape):
                if split:
                    high, low = part.unbind(0)
                    return (high.sum_to_size(shape) * 2.**192 +
                            low.sum_to_size(shape) * 2.**-192)
                return part.sum_to_size(shape)

            seed = g if den is None else g / den
            adjoint = _product(a.T, b.T, seed)
            if ctx.needs_input_grad[2]:
                dp = adjoint if weight is None else adjoint * weight
                dp = restore(dp, ctx.pshape)
            if net is not None:
                scalar = (seed * value).sum(-1, keepdim=True)
                dw = (adjoint * net).sum(-1) - _product(a.T, b.T, scalar).squeeze(-1)
                dw = restore(dw / scale, ctx.wshape)
        return du, dv, dp, dw, None, None


def _contrast_grid(up, vp, u, v, p, w, *, lift=False):
    """Use local origins when a grid quotient can round to a single control.

    Bound each temporary gather to 4096 pairs. When tracking gradients the
    graph still retains the local coefficients across all tiles.
    """
    size = u.numel() * v.numel()
    tiles = []
    for start in range(0, size, 4096):
        ids = torch.arange(start, min(start + 4096, size), device=u.device)
        x = u.index_select(0, ids // v.numel())
        y = v.index_select(0, ids % v.numel())
        tiles.append(_Scattered.apply(x, y, p, w, up, vp, lift))
    return torch.cat(tiles, -2).unflatten(-2, (u.numel(), v.numel()))


def _surface_trusted(up, vp, u, v, p, w, *, grid=False, lift=False):
    """Prevalidated resident inputs. No host decision or sample caching."""
    if grid:
        return _Grid.apply(u, v, p, w, up, vp)
    # UV derivatives need the compensated strip reduction in _patch.
    # Broadcasted batches can be larger than the original control field.
    if (p.is_cuda and not (u.requires_grad or v.requires_grad)
            and not any(_is_functorch_tensor(x) for x in (u, v, w) if x is not None)):
        batch = p.shape[:-3] if w is None else torch.broadcast_shapes(p.shape[:-3], w.shape[:-2])
        field = p.expand(*batch, *p.shape[-3:])
        if can_use_triton_scattered_surface(field, up.degree + 1, vp.degree + 1, u.numel()):
            i, a, _ = _axis(up, u, False)
            j, b, _ = _axis(vp, v, False)
            out = centered_scattered_surface_eval(p, w, a, b, i, j)
            return out.to(_promote_dtypes(u, v, p, w))
    return _Scattered.apply(u, v, p, w, up, vp, lift)


def _try_surface(u, v, p, w, ku, kv, pu, pv, *, grid=False):
    """One checked decision. Delegate invalid and extreme data to native."""
    if (u.ndim != 1 or v.ndim != 1 or (not grid and u.numel() != v.numel())
            or p.ndim < 3 or not p.shape[-1] or not (1 <= pu <= 8 and 1 <= pv <= 8)):
        return None
    nu, nv = p.shape[-3:-1]
    if nu <= pu or nv <= pv or ku.size != nu + pu + 1 or kv.size != nv + pv + 1:
        return None
    if grid:
        # Bound dense axis rows and either contraction intermediate by
        # the combined net and output sizes for very thin grids.
        m, n = u.numel(), v.numel()
        if max(m, n) * max(nu, nv) > 8 * (nu*nv + m*n):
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
    contrast = tiny = None
    if w is not None:
        weight = w.double()
        ok = ok & ((weight >= 2.**-32) & (weight <= 2.**32)).all()
        if grid and u.numel() and v.numel():
            # Quotient subtraction can amplify FP64 roundoff by w_max/w_min
            # even at interior samples. Switch to local origins when this
            # factor alone can consume half the significand. This screens
            # weight contrast, not arbitrary geometric cancellation.
            limit = torch.finfo(torch.float64).eps ** 0.5
            contrast = (weight.amin((-2, -1)) <= limit * weight.amax((-2, -1))).any()
        # Keep extreme coordinates on native for all grad modes.
        if p.dtype == torch.float64:
            ok = ok & ((magnitude == 0) | (magnitude >= 2.**-988)).all()
            # If controls alone consume half the negative exponent
            # range, reserve room for small basis factors as well.
            tiny = ((magnitude > 0) & (magnitude < torch.finfo(torch.float64).tiny ** .5)).any()
    if p.is_cuda and not grid:
        with torch.cuda.device(p.device):
            if torch.cuda.is_current_stream_capturing():
                # Graph replay cannot delegate to CPU. Require the checked
                # range on every replay, including after sample updates.
                torch._assert_async(ok, "captured surface inputs outside resident range")
                return _surface_trusted(up, vp, u, v, p, w, lift=tiny is not None)
    # Checked eager callers require a synchronous None for native fallback.
    # Pack the exceptional routes into the existing single host read.
    decision = ok if contrast is None else ok.to(torch.int8) + (ok & contrast)
    if tiny is not None:
        decision = decision + 2 * (ok & tiny).to(torch.int8)
    mode = int(decision)
    if not mode:
        return None
    if mode >= 3:
        if not grid:
            return _surface_trusted(up, vp, u, v, p, w, lift=True)
        if u.numel() and v.numel():
            return _contrast_grid(up, vp, u, v, p, w, lift=True)
    if mode == 2:
        return _contrast_grid(up, vp, u, v, p, w)
    return _surface_trusted(up, vp, u, v, p, w, grid=grid)
