import math

import torch
from torch import Tensor

from ._common import _is_functorch_tensor
from ._triton_basis import search_depth
from ._triton_kernels import _HAS_TRITON, _is_triton_available, tl, triton

_FORCE_TENSOR_FALLBACK = False
_BLOCK = 64


def supported(x, points, w, knots, masks, degree, order):
    if (not x.is_cuda or torch.version.hip or _FORCE_TENSOR_FALLBACK
            or not _is_triton_available() or not 1 <= degree <= 5
            or not 0 <= order <= 3 or not 1 <= points.shape[-1] <= 8
            or not 0 < masks.numel() <= (2**31 - 1) * _BLOCK
            or points.shape[-2] >= 2**30 or x.dtype not in (torch.float32, torch.float64)):
        return False
    return all(t.layout == torch.strided and t.dtype == x.dtype
               and not _is_functorch_tensor(t)
               for t in (x, points, w, knots) if t is not None)


if _HAS_TRITON:
    from ._triton_basis import _basis

    @triton.jit
    def _offset(row, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
        offset = row * 0
        for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
            if STRIDES[axis] != 0:
                offset += row % SHAPE[axis] * STRIDES[axis]
            row = row // SHAPE[axis]
        return offset

    @triton.jit
    def _quotient(W, valid, basis, P: tl.constexpr, ORDER: tl.constexpr,
                  SW: tl.constexpr, BINOM: tl.constexpr):
        weights = ()
        for i in tl.static_range(P + 1):
            wi = tl.load(W + i * SW, valid, 1.)
            weights += (wi,)
            if i == 0:
                low = wi
                high = wi
            else:
                low = tl.minimum(low, wi)
                high = tl.maximum(high, wi)
        scale = tl.sqrt(low) * tl.sqrt(high)
        valid = valid & (scale > 0.) & (scale < float("inf"))
        ratios = ()
        for i in tl.static_range(P + 1):
            ratio = weights[i] / tl.where(valid, scale, 1.)
            valid = valid & (ratio > 0.) & (ratio < float("inf"))
            ratios += (ratio,)
        rows = ()
        sums = ()
        for j in tl.static_range(ORDER + 1):
            total = tl.full(scale.shape, 0, scale.dtype)
            terms = ()
            for i in tl.static_range(P + 1):
                term = basis[j][i] * tl.where(valid, ratios[i], 1.)
                terms += (term,)
                total += term
            sums += (total,)
            values = ()
            for i in tl.static_range(P + 1):
                acc = terms[i]
                for a in tl.static_range(1, j + 1):
                    acc -= BINOM[j][a] * sums[a] * rows[j - a][i]
                values += (acc / tl.where(valid, sums[0], 1.),)
            if j == 0:
                best = values[0]
                anchor = tl.full(scale.shape, 0, tl.int32)
                for i in tl.static_range(1, P + 1):
                    anchor = tl.where(values[i] > best, i, anchor)
                    best = tl.maximum(best, values[i])
            else:
                peers = tl.full(scale.shape, 0, scale.dtype)
                for i in tl.static_range(P + 1):
                    peers += tl.where(anchor == i, 0., values[i])
                corrected = ()
                for i in tl.static_range(P + 1):
                    corrected += (tl.where(anchor == i, -peers, values[i]),)
                values = corrected
            rows += (values,)
        return rows, weights, valid

    @triton.jit
    def _accumulate(dst, value, live, SHARED: tl.constexpr, OWNER: tl.constexpr):
        if SHARED:
            if OWNER:
                tl.store(dst, tl.load(dst, live, 0.) + value, live)
            else:
                tl.atomic_add(dst, value, live, sem="relaxed")
        else:
            tl.store(dst, value, live)

    @triton.jit
    def _curve_row(X, Points, W, K, Last, Masks, Y, G, DX, DP, DW, row, live,
                   SHAPE: tl.constexpr, SX: tl.constexpr, SP: tl.constexpr,
                   SW: tl.constexpr, SK: tl.constexpr, SL: tl.constexpr,
                   SM: tl.constexpr, SG: tl.constexpr, SDX: tl.constexpr,
                   SDP: tl.constexpr, SDW: tl.constexpr, SHARED: tl.constexpr,
                   P: tl.constexpr, DEPTH: tl.constexpr, D: tl.constexpr,
                   ORDER: tl.constexpr, RAT: tl.constexpr, BINOM: tl.constexpr,
                   BACK: tl.constexpr, OWNER: tl.constexpr):
        valid = tl.load(Masks + _offset(row, SHAPE, SM), live, 0).to(tl.int1)
        x = tl.load(X + _offset(row, SHAPE, SX), valid, 0.)
        last = tl.load(Last + _offset(row, SHAPE, SL), live, P)
        knots = K + _offset(row, SHAPE, SK)
        start, basis = _basis(knots, x, last, valid, P, DEPTH, ORDER + BACK, SK[-1])
        if RAT:
            weights = W + _offset(row, SHAPE, SW) + start * SW[-1]
            rows, local, valid = _quotient(weights, valid, basis, P, ORDER + BACK, SW[-1], BINOM)
        else:
            rows = basis
        points = Points + _offset(row, SHAPE, SP) + start * SP[-2]
        best = rows[0][0]
        anchor = start * 0
        for i in tl.static_range(1, P + 1):
            anchor = tl.where(rows[0][i] > best, i, anchor)
            best = tl.maximum(best, rows[0][i])
        zero = tl.full(x.shape, 0, x.dtype)
        dx = zero
        dw = ()
        if BACK:
            seeds = G + _offset(row, SHAPE, SG)
            dp = DP + _offset(row, SHAPE, SDP) + start * D
            for i in tl.static_range(P + 1):
                dw += (zero,)
        for c in tl.static_range(D):
            origin = tl.load(points + anchor * SP[-2] + c * SP[-1], valid, 0.)
            offsets = ()
            residuals = ()
            for i in tl.static_range(P + 1):
                point = tl.load(points + i * SP[-2] + c * SP[-1], valid, 0.)
                delta = point - origin
                virtual = point - delta
                offsets += (delta,)
                residuals += ((point - (delta + virtual)) + (virtual - origin),)
            values = ()
            for j in tl.static_range(ORDER + BACK + 1):
                hi = zero
                lo = zero
                for i in tl.static_range(P + 1):
                    hi += rows[j][i] * offsets[i]
                    lo += rows[j][i] * residuals[i]
                value = hi + lo
                values += (value,)
                if not BACK:
                    if j == 0:
                        value += origin
                    tl.store(Y + (row * (ORDER + 1) + j) * D + c,
                             tl.where(valid, value, float("nan")), live)
            if BACK:
                g = ()
                for j in tl.static_range(ORDER + 1):
                    seed = tl.load(seeds + j * SG[-2] + c * SG[-1], valid, 0.)
                    g += (seed,)
                    dx += seed * values[j + 1]
                updated = ()
                for i in tl.static_range(P + 1):
                    grad = zero
                    weight_grad = dw[i]
                    for j in tl.static_range(ORDER + 1):
                        grad += g[j] * rows[j][i]
                        if RAT and (OWNER == 0 or OWNER == 3):
                            term = rows[j][i] * (offsets[i] - values[0])
                            for a in tl.static_range(1, j + 1):
                                term -= BINOM[j][a] * rows[j - a][i] * values[a]
                            weight_grad += g[j] * term
                    updated += (weight_grad,)
                    if OWNER == 0 or OWNER == 2:
                        _accumulate(dp + i * D + c, tl.where(valid, grad, 0.), live,
                                    SHARED[1], OWNER)
                dw = updated
        if BACK:
            if OWNER == 0 or OWNER == 1:
                _accumulate(DX + _offset(row, SHAPE, SDX), tl.where(valid, dx, 0.),
                            live, SHARED[0], OWNER)
            if RAT and (OWNER == 0 or OWNER == 3):
                dest = DW + _offset(row, SHAPE, SDW) + start
                for i in tl.static_range(P + 1):
                    value = dw[i] / tl.where(valid, local[i], 1.)
                    _accumulate(dest + i, tl.where(valid, value, 0.), live, SHARED[2], OWNER)

    @triton.jit
    def _dynamic_curve(X, Points, W, K, Last, Masks, Y, G, DX, DP, DW,
                       SHAPE: tl.constexpr, SX: tl.constexpr, SP: tl.constexpr,
                       SW: tl.constexpr, SK: tl.constexpr, SL: tl.constexpr,
                       SM: tl.constexpr, SG: tl.constexpr, SDX: tl.constexpr,
                       SDP: tl.constexpr, SDW: tl.constexpr, SHARED: tl.constexpr,
                       P: tl.constexpr, DEPTH: tl.constexpr, D: tl.constexpr,
                       ORDER: tl.constexpr, RAT: tl.constexpr, BINOM: tl.constexpr,
                       BACK: tl.constexpr, OWNER: tl.constexpr, COUNT: tl.constexpr,
                       REPEATS: tl.constexpr, BASE: tl.constexpr, STEP: tl.constexpr,
                       BLOCK: tl.constexpr):
        lane = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        live = lane < COUNT
        lane = tl.where(live, lane, 0)
        for t in tl.range(REPEATS, num_stages=1):
            row = lane
            if OWNER:
                row = _offset(lane, BASE[0], BASE[1]) + _offset(lane * 0 + t, STEP[0], STEP[1])
            _curve_row(X, Points, W, K, Last, Masks, Y, G, DX, DP, DW, row, live,
                       SHAPE, SX, SP, SW, SK, SL, SM, SG, SDX, SDP, SDW, SHARED,
                       P, DEPTH, D, ORDER, RAT, BINOM, BACK, OWNER)


def _strides(tensor, rank, tail, query=False):
    if tensor is None:
        return (0,) * (rank + tail)
    prefix = tensor.ndim - tail
    strides = tuple(0 if n == 1 else s for n, s in zip(tensor.shape, tensor.stride()))
    padding = rank - prefix - int(not query)
    return (0,) * padding + strides[:prefix] + (() if query else (0,)) + strides[prefix:]


def _owner_axes(shape, strides, shared):
    sizes = []
    steps = []
    step = 1
    for size, stride in reversed(tuple(zip(shape, strides))):
        if (stride == 0) == shared and size > 1:
            sizes.append(size)
            steps.append(step)
        step *= size
    return tuple(reversed(sizes)), tuple(reversed(steps))


def _launch(x, points, w, knots, last, masks, degree, order, rat, y, g, dx, dp, dw):
    shape = tuple(masks.shape)
    rank = len(shape)
    back = g is not None
    x, points, w, knots = (t.resolve_neg() for t in (x, points, w, knots))
    if back and g.is_neg():
        g = g.resolve_neg()
    outputs = (_strides(dx, rank, 0, True), _strides(dp, rank, 2)[:rank],
               _strides(dw if rat else None, rank, 1)[:rank])
    shared = tuple(any(n > 1 and s == 0 for n, s in zip(shape, strides)) for strides in outputs)
    owners = (0,)
    if back and torch.are_deterministic_algorithms_enabled() and any(shared[:2 + rat]):
        owners = (1, 2, 3) if rat else (1, 2)
    binom = tuple(tuple(math.comb(j, a) for a in range(j + 1)) for j in range(order + 1 + back))
    with torch.cuda.device(x.device):
        for owner in owners:
            count, repeats = masks.numel(), 1
            base = step = ((), ())
            if owner:
                strides = outputs[owner - 1]
                base = _owner_axes(shape, strides, False)
                step = _owner_axes(shape, strides, True)
                count, repeats = math.prod(base[0]), math.prod(step[0])
            _dynamic_curve[(triton.cdiv(count, _BLOCK),)](
                x, points, w, knots, last, masks, y, g, dx, dp, dw, shape,
                _strides(x, rank, 0, True), _strides(points, rank, 2),
                _strides(w if rat else None, rank, 1), _strides(knots, rank, 1),
                _strides(last, rank, 0), _strides(masks, rank, 0, True),
                _strides(g, rank, 2, True), *outputs, shared, degree,
                search_depth(points.shape[-2], degree),
                points.shape[-1], order, rat, binom, back, owner, count, repeats,
                base, step, _BLOCK, num_warps=2, enable_fp_fusion=False,
            )


def _output(points, masks, k):
    return points.new_empty((*masks.shape, k + 1, points.shape[-1]))


@torch.library.custom_op("rtgeomdl::dynamic_curve_fwd", mutates_args=())
def dynamic_curve_fwd(x: Tensor, points: Tensor, w: Tensor, knots: Tensor, last: Tensor,
                      masks: Tensor, p: int, k: int, rat: bool) -> Tensor:
    y = _output(points, masks, k)
    _launch(x, points, w, knots, last, masks, p, k, rat, y, None, None, None, None)
    return y


@dynamic_curve_fwd.register_fake
def _fake_forward(x, points, w, knots, last, masks, p, k, rat):
    return _output(points, masks, k)


@torch.library.custom_op("rtgeomdl::dynamic_curve_bwd", mutates_args=())
def dynamic_curve_bwd(x: Tensor, points: Tensor, w: Tensor, knots: Tensor, last: Tensor,
                      masks: Tensor, p: int, k: int, rat: bool,
                      g: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    dx, dp, dw = (t.new_zeros(t.shape) for t in (x, points, w))
    _launch(x, points, w, knots, last, masks, p, k, rat, None, g, dx, dp, dw)
    return dx, dp, dw


@dynamic_curve_bwd.register_fake
def _fake_backward(x, points, w, knots, last, masks, p, k, rat, g):
    return tuple(t.new_empty(t.shape) for t in (x, points, w))


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:6], *inputs[9:])
    ctx.flags = inputs[6:9]


def _backward(ctx, g):
    dx, dp, dw = dynamic_curve_bwd(*ctx.saved_tensors, *ctx.flags, g)
    return dx, dp, dw if ctx.flags[2] else None, None, None, None, None, None, None


def _double_backward(ctx, hx, hp, hw):
    from ._dynamic_curve import _tensor_curve

    x, points, w, knots, last, masks, g = ctx.saved_tensors
    degree, order, rat = ctx.flags

    def reference(u, controls, weights=None):
        return _tensor_curve(u, controls, weights, knots, last, masks, degree, order)

    def pull(*args):
        return torch.func.vjp(reference, *args[:-1])[1](args[-1])

    inputs = (x, points, w, g) if rat else (x, points, g)
    seeds = (hx, hp, hw) if rat else (hx, hp)
    grads = torch.func.vjp(pull, *inputs)[1](seeds)
    return grads[0], grads[1], grads[2] if rat else None, None, None, None, None, None, None, grads[-1]


dynamic_curve_fwd.register_autograd(_backward, setup_context=_setup)
dynamic_curve_bwd.register_autograd(_double_backward, setup_context=_setup)
