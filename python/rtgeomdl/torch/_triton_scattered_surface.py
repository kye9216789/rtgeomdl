"""Local CUDA contraction for paired surface rows, with a fused transpose.

Fixed layers pass their ordinary or homogeneous field through the linear
operator. Dynamic evaluation uses FP64, local centering and an optional
weight field. Neither path materializes a (batch, samples, support, dim) net.
"""

import math

import torch

from ._common import _is_functorch_tensor, _reject_higher_order_autograd
from ._triton_kernels import _HAS_TRITON, _is_triton_available, tl, triton


def can_use_triton_scattered_surface(field, p1, q1, samples):
    """Metadata gate for prevalidated rows. Atomic scatter is unordered."""
    if (not field.is_cuda or not _is_triton_available()
            or torch.version.hip or torch.are_deterministic_algorithms_enabled()
            or torch.compiler.is_compiling() or _is_functorch_tensor(field)
            or field.dtype not in (torch.float32, torch.float64)
            or field.layout != torch.strided or not field.numel() or not samples
            or not (2 <= p1 <= 5 and 2 <= q1 <= 5)):
        return False
    batch = math.prod(field.shape[:-3])
    return (batch <= 65535 and field.shape[-1] <= 8
            and max(field.numel(), batch * samples * field.shape[-1],
                    samples * max(p1, q1)) < 2**31)


if _HAS_TRITON:

    @triton.jit
    def _paired(P, W, A, B, I, J, Y, G, DP, DW, M, NU, NV,
                D: tl.constexpr, U: tl.constexpr, V: tl.constexpr,
                CENTER: tl.constexpr, RATIONAL: tl.constexpr, BACK: tl.constexpr,
                ROWS: tl.constexpr, K: tl.constexpr):
        batch = tl.program_id(1)
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        k = tl.arange(0, K)
        active = (row[:, None] < M) & (k[None, :] < U * V)
        u = row[:, None] * U + k[None, :] // V
        v = row[:, None] * V + k[None, :] % V
        i = tl.load(I + u, active, 0)
        j = tl.load(J + v, active, 0)
        idx = (batch * NU + i) * NV + j
        h = tl.load(A + u, active, 0.) * tl.load(B + v, active, 0.)
        if RATIONAL:
            w = tl.load(W + idx, active, 0.)
            mass = tl.sum(h * w, 1)
            den = tl.where(row < M, mass, 1.)
            r = h * (w / den[:, None])
        else:
            r = h
        if CENTER and (not BACK or RATIONAL):
            # Indices need not be consecutive. Select the first maximal
            # coefficient, even at ties and repeated knots.
            anchor = tl.argmax(r, 1)
            origin_idx = tl.max(tl.where(k[None, :] == anchor[:, None], idx, 0), 1)
        out = (batch * M + row) * D
        for c in tl.static_range(D):
            if BACK:
                g = tl.load(G + out + c, row < M, 0.)
                tl.atomic_add(DP + idx * D + c, r * g[:, None], active, sem="relaxed")
            if not BACK or RATIONAL:
                x = tl.load(P + idx * D + c, active, 0.)
                if CENTER:
                    origin = tl.load(P + origin_idx * D + c, row < M, 0.)
                    x = x - origin[:, None]
                if BACK:
                    # Dynamic FP64 bounds match _Scattered._patch. Lift before
                    # averaging, retaining tiny partials for large cotangents.
                    lifted = x * 2.**896
                    mean = tl.sum(r * lifted, 1)
                    basis = h / (den[:, None] * 2.**-32)
                    partial = (basis * (lifted - mean[:, None])) * 2.**-32
                    large = tl.abs(g) >= 1.
                    seed = tl.where(large, g * 2.**-896, g)
                    term = partial * seed[:, None]
                    term = tl.where(large[:, None], term, term * 2.**-896)
                    if c == 0:
                        dw = term
                    else:
                        dw += term
                else:
                    y = tl.sum(r * x, 1)
                    if CENTER:
                        y += origin
                    tl.store(Y + out + c, y, row < M)
        if BACK and RATIONAL:
            tl.atomic_add(DW + idx, dw, active, sem="relaxed")


def _launch(field, weights, rows, centered, grad=None):
    a, b, i, j = rows
    m, u = a.shape
    v = b.shape[1]
    nu, nv, dim = field.shape[-3:]
    batch = field.shape[:-3]
    back = grad is not None
    y = None if back else field.new_empty((*batch, m, dim))
    dp = torch.zeros_like(field) if back else None
    dw = torch.zeros_like(weights) if back and weights is not None else None
    width = triton.next_power_of_2(u * v)
    tile = 128 // width
    with torch.cuda.device(field.device):
        _paired[(triton.cdiv(m, tile), math.prod(batch))](
            field, weights, a, b, i, j, y, grad, dp, dw, m, nu, nv,
            dim, u, v, centered, weights is not None, back, tile, width,
            num_warps=4,
        )
    return (dp, dw) if back else y


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, field, *rows):
        ctx.shape = field.shape
        ctx.save_for_backward(*rows)
        return _launch(field, None, rows, False)

    @staticmethod
    def backward(ctx, grad):
        dp = _Transpose.apply(grad.contiguous(), ctx.shape, *ctx.saved_tensors)
        return dp, None, None, None, None


class _Transpose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad, shape, *rows):
        ctx.save_for_backward(*rows)
        # Shape-only placeholder. The linear transpose never reads the net.
        field = grad.new_empty(()).expand(shape)
        return _launch(field, None, rows, False, grad)[0]

    @staticmethod
    def backward(ctx, grad):
        return _Linear.apply(grad.contiguous(), *ctx.saved_tensors), None, None, None, None, None


def triton_scattered_surface_eval(field, a, b, i, j):
    """Fixed plan. Rows and column indices are (M, degree+1) per axis."""
    return _Linear.apply(field.contiguous(), a.contiguous(), b.contiguous(),
                         i.contiguous(), j.contiguous())


class _Centered(torch.autograd.Function):
    @staticmethod
    def forward(ctx, field, weights, *rows):
        # Caller supplies owned FP64 buffers, including after batch expansion.
        ctx.save_for_backward(field, weights, *rows)
        return _launch(field, weights, rows, True)

    @staticmethod
    def backward(ctx, grad):
        _reject_higher_order_autograd("eval_surface", "NurbsSurfaceLayer")
        field, weights, *rows = ctx.saved_tensors
        dp, dw = _launch(field, weights, rows, True, grad.contiguous())
        return dp, dw, None, None, None, None


def centered_scattered_surface_eval(p, w, a, b, i, j):
    """Checked dynamic inputs without UV tangents. Preserve forward snapshots."""
    if w is not None:
        batch = torch.broadcast_shapes(p.shape[:-3], w.shape[:-2])
        p = p.expand(*batch, *p.shape[-3:])
        w = w.expand(*batch, *w.shape[-2:]).to(
            dtype=torch.float64, copy=True, memory_format=torch.contiguous_format)
    p = p.to(dtype=torch.float64, copy=True, memory_format=torch.contiguous_format)
    return _Centered.apply(p, w, a.contiguous(), b.contiguous(), i.contiguous(), j.contiguous())
