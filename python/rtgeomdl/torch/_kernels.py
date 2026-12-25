from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor

from rtgeomdl._diff_common import (
    DENSE_BASIS_MAX_CTRL as _DENSE_BASIS_MAX_CTRL,
    DENSE_BASIS_MAX_ELEMS as _DENSE_BASIS_MAX_ELEMS,
    build_dense_basis as _build_dense_basis,
)
from rtgeomdl.torch._common import (
    _BLOCK_BASIS_MAX_BLOCKS,
    _BLOCK_BASIS_MAX_ELEMS,
    _BLOCK_BASIS_TARGET_ROWS,
    _BLOCK_BASIS_TARGET_WIDTH,
    _BMM_BWD_CHUNK_TARGET_BYTES_CUDA,
    _BMM_BWD_CHUNK_TARGET_BYTES_HOST,
    _BMM_BWD_MAX_CHUNKS,
    _DENSE_BASIS_FORCED_MAX_ELEMS,
    _DENSE_BASIS_MAX_CTRL_F32,
    _DENSE_BASIS_MAX_ELEMS_F32,
    _accum_dtype,
    _autocast_disabled_active,
    _is_functorch_tensor,
    _is_mps_deterministic,
)


_BlockMeta = tuple[tuple[int, int, int, int, int, int], ...]
_BmmMeta = tuple[int, int, int, tuple[int, ...]]


def _build_bmm_basis(
    col_idx_np: np.ndarray,
    basis_np: np.ndarray,
    n_ctrl: int,
    *,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray, _BmmMeta, np.ndarray | None, np.ndarray | None] | None:
    m, k1, p1 = basis_np.shape
    if m == 0 or n_ctrl == 0:
        return None
    perm = np.argsort(col_idx_np[:, 0], kind="stable").astype(np.int64)
    is_id = np.array_equal(perm, np.arange(m, dtype=np.int64))
    ci = col_idx_np if is_id else col_idx_np[perm]
    bv = basis_np if is_id else basis_np[perm]
    target_w = max(40, 2 * p1)
    est = max(1, math.ceil(n_ctrl / max(1, target_w - p1)))
    k_blk = est
    for cand in range(est, min(m, est + 4) + 1):
        if m % cand == 0:
            k_blk = cand
            break
    cm = math.ceil(m / k_blk)
    k_blk = math.ceil(m / cm)
    if k_blk > _BLOCK_BASIS_MAX_BLOCKS or m < 8 * k_blk:
        return None
    blocks: list[tuple[int, int, int, int]] = []
    w_max = 0
    for bi in range(k_blk):
        s = bi * cm
        e = min(m, s + cm)
        c_lo = int(ci[s:e].min())
        c_hi = int(ci[s:e].max()) + 1
        blocks.append((c_lo, c_hi, s, e))
        if c_hi - c_lo > w_max:
            w_max = c_hi - c_lo
    total_elems = k_blk * cm * k1 * w_max
    if (
        w_max <= 0
        or w_max > n_ctrl
        or total_elems > _BLOCK_BASIS_MAX_ELEMS
        or (not force and total_elems * 2 > m * k1 * n_ctrl)
    ):
        return None
    b_pack = np.zeros((k_blk, cm * k1, w_max), dtype=np.float64)
    win_idx = np.empty((k_blk, w_max), dtype=np.int64)
    win_starts: list[int] = []
    for bi, (c_lo, _c_hi, s, e) in enumerate(blocks):
        ws = min(c_lo, n_ctrl - w_max)
        win_starts.append(ws)
        cur_m = e - s
        loc = np.zeros((cur_m, k1, w_max), dtype=np.float64)
        rr = np.arange(cur_m, dtype=np.int64)[:, None]
        for k in range(k1):
            loc[rr, k, ci[s:e] - ws] = bv[s:e, k, :]
        b_pack[bi, : cur_m * k1, :] = loc.reshape(cur_m * k1, w_max)
        win_idx[bi] = ws + np.arange(w_max, dtype=np.int64)
    inv_perm: np.ndarray | None = None
    if not is_id:
        inv_perm = np.empty(m, dtype=np.int64)
        inv_perm[perm] = np.arange(m, dtype=np.int64)
    return (
        np.ascontiguousarray(b_pack),
        np.ascontiguousarray(win_idx.reshape(-1)),
        (k_blk, cm, w_max, tuple(win_starts)),
        None if is_id else perm,
        inv_perm,
    )


def _pack_block_basis_ordered(
    col_idx_np: np.ndarray,
    basis_np: np.ndarray,
    n_ctrl: int,
    *,
    force: bool = False,
) -> tuple[np.ndarray, _BlockMeta] | None:
    m, k1, p1 = basis_np.shape
    target_w = max(_BLOCK_BASIS_TARGET_WIDTH, 2 * p1)
    max_cm = max(64, _BLOCK_BASIS_TARGET_ROWS // max(1, k1))
    meta: list[tuple[int, int, int, int, int, int]] = []
    flats: list[np.ndarray] = []
    offset = 0
    s = 0
    while s < m:
        c_lo = int(col_idx_np[s].min())
        c_hi = int(col_idx_np[s].max()) + 1
        e = s + 1
        while e < m and (e - s) < max_cm:
            n_lo = min(c_lo, int(col_idx_np[e].min()))
            n_hi = max(c_hi, int(col_idx_np[e].max()) + 1)
            if (n_hi - n_lo) > target_w:
                break
            c_lo = n_lo
            c_hi = n_hi
            e += 1
        cm = e - s
        w = c_hi - c_lo
        sz = cm * k1 * w
        if offset + sz > _BLOCK_BASIS_MAX_ELEMS or len(meta) >= _BLOCK_BASIS_MAX_BLOCKS:
            return None
        loc = np.zeros((cm, k1, w), dtype=np.float64)
        rows = np.arange(cm, dtype=np.int64)[:, None]
        for k in range(k1):
            loc[rows, k, col_idx_np[s:e] - c_lo] = basis_np[s:e, k, :]
        flat = np.ascontiguousarray(loc.reshape(-1))
        meta.append((c_lo, c_hi, s, e, offset, sz))
        flats.append(flat)
        offset += sz
        s = e
    if (not force and offset * 2 > m * k1 * n_ctrl) or m < 8 * len(meta):
        return None
    return np.concatenate(flats), tuple(meta)


def _build_block_basis(
    col_idx_np: np.ndarray,
    basis_np: np.ndarray,
    n_ctrl: int,
    *,
    force: bool = False,
) -> tuple[np.ndarray, _BlockMeta, np.ndarray | None, np.ndarray | None] | None:
    m = basis_np.shape[0]
    if m == 0 or n_ctrl == 0:
        return None
    direct = _pack_block_basis_ordered(col_idx_np, basis_np, n_ctrl, force=force)
    if direct is not None:
        return direct[0], direct[1], None, None
    if m <= 1:
        return None
    perm = np.argsort(col_idx_np[:, 0], kind="stable").astype(np.int64)
    if np.array_equal(perm, np.arange(m, dtype=np.int64)):
        return None
    permuted = _pack_block_basis_ordered(col_idx_np[perm], basis_np[perm], n_ctrl, force=force)
    if permuted is None:
        return None
    inv_perm = np.empty(m, dtype=np.int64)
    inv_perm[perm] = np.arange(m, dtype=np.int64)
    return permuted[0], permuted[1], perm, inv_perm


def _restore_buffer_from_f64(buf: Tensor, snap: np.ndarray) -> Tensor:
    if buf.device.type == "meta":
        return buf
    target_dtype = _accum_dtype(buf.dtype)
    with torch.inference_mode(False):
        if target_dtype in (torch.float32, torch.float64):
            restored = (
                torch.from_numpy(snap).to(dtype=target_dtype).to(device=buf.device).contiguous().clone()
            )
            if buf.dtype == target_dtype and not buf.is_inference():
                buf.copy_(restored)
                return buf
            return restored
        return buf.clone() if buf.is_inference() else buf


def _restore_int_buffer(buf: Tensor, snap: np.ndarray) -> Tensor:
    if buf.device.type == "meta":
        return buf
    with torch.inference_mode(False):
        return torch.from_numpy(snap).to(device=buf.device, dtype=buf.dtype).contiguous().clone()


def _select_basis_tensor(
    buf: Tensor, snap: np.ndarray, dev: torch.device, acc_dtype: torch.dtype
) -> Tensor:
    needs_snap = (
        (acc_dtype == torch.float64 and buf.dtype != torch.float64)
        or (acc_dtype == torch.float32 and buf.dtype in (torch.float16, torch.bfloat16))
    )
    if needs_snap:
        with torch.inference_mode(False):
            return torch.from_numpy(snap).to(dtype=acc_dtype).to(device=dev).contiguous().clone()
    if buf.device != dev or buf.dtype != acc_dtype:
        return buf.to(device=dev, dtype=acc_dtype)
    return buf


def _normalize_weights_torch(w_w: Tensor, dims: int | tuple[int, ...]) -> Tensor:
    w_abs = w_w.detach().abs()
    w_max = w_abs.amax(dim=dims, keepdim=True)
    w_min = w_abs.amin(dim=dims, keepdim=True)
    w_geo = w_max.sqrt() * w_min.sqrt()
    w_scale = torch.where(w_geo > 0, w_geo, torch.where(w_max > 0, w_max, 1.0))
    return w_w / w_scale


def _broadcast_ctrl_and_weight(ctrl_w: Tensor, w_exp: Tensor, ctrl_nd: int) -> tuple[Tensor, Tensor]:
    c_batch = ctrl_w.shape[:-ctrl_nd]
    w_batch = w_exp.shape[:-ctrl_nd]
    if c_batch == w_batch:
        return ctrl_w, w_exp
    batch_shape = torch.broadcast_shapes(c_batch, w_batch)
    ctrl_b = (
        ctrl_w.expand(*batch_shape, *ctrl_w.shape[-ctrl_nd:]) if c_batch != batch_shape else ctrl_w
    )
    w_b = w_exp.expand(*batch_shape, *w_exp.shape[-ctrl_nd:]) if w_batch != batch_shape else w_exp
    return ctrl_b, w_b


def _leibniz_derivs_torch(ad: Tensor, wd: Tensor, deriv_order: int) -> Tensor:
    w0 = wd[..., 0].unsqueeze(-1)
    derivs: list[Tensor] = [ad[..., 0, :] / w0]
    for k in range(1, deriv_order + 1):
        acc = ad[..., k, :]
        for i in range(1, k + 1):
            coeff = float(math.comb(k, i))
            acc = acc - coeff * wd[..., i].unsqueeze(-1) * derivs[k - i]
        derivs.append(acc / w0)
    return torch.stack(derivs, dim=-2)


class _NoAutocastMm(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, a: Tensor, b: Tensor) -> Tensor:
        ctx.save_for_backward(a, b)
        dev = a.device
        if _autocast_disabled_active(dev):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return torch.mm(a, b)
        return torch.mm(a, b)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None]:
        a, b = ctx.saved_tensors
        ga = _NoAutocastMm.apply(grad_out, b.T) if ctx.needs_input_grad[0] else None
        gb = _NoAutocastMm.apply(a.T, grad_out) if ctx.needs_input_grad[1] else None
        return ga, gb


def _mm_no_autocast(a: Tensor, b: Tensor, guard_autocast: bool = False) -> Tensor:
    dev = a.device
    if not guard_autocast and not _autocast_disabled_active(dev):
        return torch.mm(a, b)
    if _is_functorch_tensor(a) or _is_functorch_tensor(b):
        if _autocast_disabled_active(dev):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return torch.mm(a, b)
        return torch.mm(a, b)
    return _NoAutocastMm.apply(a, b)


class _NoAutocastMatmulLeft2D(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, mat: Tensor, x: Tensor) -> Tensor:
        ctx.save_for_backward(mat)
        dev = x.device
        if _autocast_disabled_active(dev):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return torch.matmul(mat, x)
        return torch.matmul(mat, x)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None]:
        (mat,) = ctx.saved_tensors
        gx = _NoAutocastMatmulLeft2D.apply(mat.T, grad_out) if ctx.needs_input_grad[1] else None
        return None, gx


def _matmul_left2d_no_autocast(mat: Tensor, x: Tensor, guard_autocast: bool = False) -> Tensor:
    dev = x.device
    if not guard_autocast and not _autocast_disabled_active(dev):
        return torch.matmul(mat, x)
    if _is_functorch_tensor(x) or _is_functorch_tensor(mat):
        if _autocast_disabled_active(dev):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return torch.matmul(mat, x)
        return torch.matmul(mat, x)
    return _NoAutocastMatmulLeft2D.apply(mat, x)


def _contract_dense_1d(
    dense: Tensor,
    field: Tensor,
    n_ctrl: int,
    n_samples: int,
    k1: int,
    guard_autocast: bool = False,
) -> Tensor:
    if field.ndim == 2:
        out = _mm_no_autocast(dense, field, guard_autocast)
        return out if k1 == 1 else out.unflatten(0, (n_samples, k1))
    batch = field.shape[:-2]
    dim = field.shape[-1]
    out = _mm_no_autocast(field.transpose(-1, -2).reshape(-1, n_ctrl), dense.T, guard_autocast)
    if k1 == 1:
        return out.reshape(*batch, dim, n_samples).movedim(-2, -1)
    return out.reshape(*batch, dim, n_samples, k1).movedim(-3, -1)


def _contract_bmm_plain(
    field: Tensor,
    b_pack: Tensor,
    win_flat: Tensor,
    inv_perm: Tensor | None,
    n_samples: int,
    k1: int,
    bmm_meta: _BmmMeta,
) -> Tensor:
    k_blk, cm, w_max, _ = bmm_meta
    batch = field.shape[:-2]
    n_ctrl = field.shape[-2]
    dim = field.shape[-1]
    if n_samples == 0 or field.numel() == 0:
        return field.new_empty(
            (*batch, n_samples, dim) if k1 == 1 else (*batch, n_samples, k1, dim)
        )
    bd = math.prod(batch) * dim
    field_m = field if not batch else field.movedim(-2, 0).reshape(n_ctrl, bd)
    x_blk = field_m.index_select(0, win_flat).view(k_blk, w_max, bd)
    y_blk = torch.bmm(b_pack, x_blk)
    if k1 == 1:
        y = y_blk.view(k_blk * cm, *batch, dim)
        if k_blk * cm != n_samples:
            y = y[:n_samples]
        if inv_perm is not None:
            y = y.index_select(0, inv_perm)
        return y if not batch else y.movedim(0, -2)
    y = y_blk.view(k_blk * cm, k1, *batch, dim)
    if k_blk * cm != n_samples:
        y = y[:n_samples]
    if inv_perm is not None:
        y = y.index_select(0, inv_perm)
    return y if not batch else y.movedim((0, 1), (-3, -2))


def _scatter_bmm_grad(
    dx: Tensor,
    win_flat: Tensor,
    win_starts: tuple[int, ...],
    n_ctrl: int,
    k_blk: int,
    w_max: int,
    cols: int,
    ref: Tensor,
) -> Tensor:
    gf = ref.new_zeros((n_ctrl, cols))
    if _is_mps_deterministic(ref.device):
        for bi, ws in enumerate(win_starts):
            gf[ws : ws + w_max].add_(dx[bi])
    else:
        gf.index_add_(0, win_flat, dx.reshape(k_blk * w_max, cols))
    return gf


def _block_bmm_bwd_impl(
    grad_out: Tensor,
    b_pack: Tensor,
    win_flat: Tensor,
    perm: Tensor | None,
    n_ctrl: int,
    n_samples: int,
    k1: int,
    bmm_meta: _BmmMeta,
) -> Tensor:
    k_blk, cm, w_max, win_starts = bmm_meta
    batch = grad_out.shape[:-2] if k1 == 1 else grad_out.shape[:-3]
    dim = grad_out.shape[-1]
    if n_samples == 0 or grad_out.numel() == 0:
        return grad_out.new_zeros((*batch, n_ctrl, dim))
    pad = k_blk * cm - n_samples
    bt = b_pack.transpose(1, 2)
    if not batch:
        g = grad_out if perm is None else grad_out.index_select(0, perm)
        if k1 == 1:
            if pad > 0:
                g = torch.nn.functional.pad(g, (0, 0, 0, pad))
            g_blk = g.reshape(k_blk, cm, dim)
        else:
            if pad > 0:
                g = torch.nn.functional.pad(g, (0, 0, 0, 0, 0, pad))
            g_blk = g.reshape(k_blk, cm * k1, dim)
        dx = torch.bmm(bt, g_blk)
        return _scatter_bmm_grad(dx, win_flat, win_starts, n_ctrl, k_blk, w_max, dim, grad_out)

    b_total = math.prod(batch)
    bd = b_total * dim
    g_reordered = grad_out.movedim(-2, 0) if k1 == 1 else grad_out.movedim((-3, -2), (0, 1))
    if (
        pad
        and perm is None
        and k1 > 1
        and b_total > 1
        and grad_out.device.type == "cpu"
        and grad_out.dtype == torch.float32
        and grad_out.nbytes <= _BMM_BWD_CHUNK_TARGET_BYTES_HOST
        and not torch._C._functorch.is_legacy_batchedtensor(grad_out)
        and (g_reordered.is_contiguous() or grad_out.is_contiguous())
    ):
        # Consume sample-major jets as-is. For batch-major cotangents,
        # group samples within channels before the transposed product.
        if g_reordered.is_contiguous():
            g = g_reordered.view(n_samples * k1, bd)
        else:
            g = grad_out.movedim(-1, -3).contiguous().view(bd, n_samples * k1).T
        # A short final product avoids padding the entire cotangent.
        full = k_blk - 1
        stop = full * cm * k1
        dx = g.new_empty((k_blk, w_max, bd))
        torch.bmm(bt[:full], g[:stop].view(full, cm * k1, bd), out=dx[:full])
        torch.mm(bt[-1, :, : (cm - pad) * k1], g[stop:], out=dx[-1])
        gf = _scatter_bmm_grad(dx, win_flat, win_starts, n_ctrl, k_blk, w_max, bd, grad_out)
        return gf.view(n_ctrl, *batch, dim).movedim(0, -2).contiguous()
    if perm is None and pad == 0 and g_reordered.is_contiguous():
        dx = torch.bmm(bt, g_reordered.view(k_blk, cm * k1, bd))
        gf = _scatter_bmm_grad(dx, win_flat, win_starts, n_ctrl, k_blk, w_max, bd, grad_out)
        return gf.view(n_ctrl, *batch, dim).movedim(0, -2).contiguous()

    nbytes = grad_out.numel() * grad_out.element_size()
    chunk_target = (
        _BMM_BWD_CHUNK_TARGET_BYTES_CUDA
        if grad_out.device.type == "cuda"
        else _BMM_BWD_CHUNK_TARGET_BYTES_HOST
    )
    if b_total > 1 and nbytes > chunk_target:
        n_chunks = min(
            _BMM_BWD_MAX_CHUNKS,
            math.ceil(nbytes / chunk_target),
        )
        if grad_out.is_contiguous():
            g_flat = (
                grad_out.view(b_total, n_samples, dim)
                if k1 == 1
                else grad_out.view(b_total, n_samples, k1, dim)
            )
            gf_out = grad_out.new_empty((b_total, n_ctrl, dim))
            b_step = max(1, (b_total + n_chunks - 1) // n_chunks)
            for b0 in range(0, b_total, b_step):
                b1 = min(b0 + b_step, b_total)
                bc = b1 - b0
                bcd = bc * dim
                sub = g_flat[b0:b1]
                g_m = (
                    sub.movedim(1, 0).reshape(n_samples, bcd)
                    if k1 == 1
                    else sub.movedim((1, 2), (0, 1)).reshape(n_samples, k1 * bcd)
                )
                if perm is not None:
                    g_m = g_m.index_select(0, perm)
                if pad > 0:
                    g_m = torch.nn.functional.pad(g_m, (0, 0, 0, pad))
                dx = torch.bmm(bt, g_m.view(k_blk, cm * k1, bcd))
                gf_c = _scatter_bmm_grad(
                    dx, win_flat, win_starts, n_ctrl, k_blk, w_max, bcd, grad_out
                )
                gf_out[b0:b1].copy_(gf_c.view(n_ctrl, bc, dim).transpose(0, 1))
            return gf_out.view(*batch, n_ctrl, dim)
        if batch[0] > 1:
            b0_n = batch[0]
            tail_batch = batch[1:]
            tail_d = math.prod(tail_batch) * dim
            gf_out = grad_out.new_empty((*batch, n_ctrl, dim))
            b_step = max(1, (b0_n + n_chunks - 1) // n_chunks)
            for b0 in range(0, b0_n, b_step):
                b1 = min(b0 + b_step, b0_n)
                bc = b1 - b0
                bcd = bc * tail_d
                sub = grad_out[b0:b1]
                g_m = (
                    sub.movedim(-2, 0).reshape(n_samples, bcd)
                    if k1 == 1
                    else sub.movedim((-3, -2), (0, 1)).reshape(n_samples, k1 * bcd)
                )
                if perm is not None:
                    g_m = g_m.index_select(0, perm)
                if pad > 0:
                    g_m = torch.nn.functional.pad(g_m, (0, 0, 0, pad))
                dx = torch.bmm(bt, g_m.view(k_blk, cm * k1, bcd))
                gf_c = _scatter_bmm_grad(
                    dx, win_flat, win_starts, n_ctrl, k_blk, w_max, bcd, grad_out
                )
                gf_out[b0:b1].copy_(gf_c.view(n_ctrl, bc, *tail_batch, dim).movedim(0, -2))
            return gf_out

    g_m = g_reordered.reshape(n_samples, bd) if k1 == 1 else g_reordered.reshape(n_samples, k1 * bd)
    if perm is not None:
        g_m = g_m.index_select(0, perm)
    if pad > 0:
        g_m = torch.nn.functional.pad(g_m, (0, 0, 0, pad))
    dx = torch.bmm(bt, g_m.view(k_blk, cm * k1, bd))
    gf = _scatter_bmm_grad(dx, win_flat, win_starts, n_ctrl, k_blk, w_max, bd, grad_out)
    return gf.view(n_ctrl, *batch, dim).movedim(0, -2).contiguous()


class _BlockBandedBmmFwd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        field: Tensor,
        b_pack: Tensor,
        win_flat: Tensor,
        perm: Tensor | None,
        inv_perm: Tensor | None,
        n_samples: int,
        k1: int,
        bmm_meta: _BmmMeta,
    ) -> Tensor:
        if perm is not None and inv_perm is not None:
            ctx.save_for_backward(b_pack, win_flat, perm, inv_perm)
        else:
            ctx.save_for_backward(b_pack, win_flat)
        ctx.n_ctrl = field.shape[-2]
        ctx.n_samples = n_samples
        ctx.k1 = k1
        ctx.bmm_meta = bmm_meta
        dev = field.device
        if _autocast_disabled_active(dev):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return _contract_bmm_plain(field, b_pack, win_flat, inv_perm, n_samples, k1, bmm_meta)
        return _contract_bmm_plain(field, b_pack, win_flat, inv_perm, n_samples, k1, bmm_meta)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        saved = ctx.saved_tensors
        b_pack, win_flat = saved[0], saved[1]
        perm = saved[2] if len(saved) == 4 else None
        inv_perm = saved[3] if len(saved) == 4 else None
        gf = _BlockBandedBmmBwd.apply(
            grad_out, b_pack, win_flat, perm, inv_perm, ctx.n_ctrl, ctx.n_samples, ctx.k1, ctx.bmm_meta
        )
        return gf, None, None, None, None, None, None, None


class _CpuBlockBmm(_BlockBandedBmmFwd):
    """Keep the batched forward, pack contiguous output gradients one window at a time."""

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        # Sample-major gradients already feed BMM directly. For batch-major
        # gradients the full transpose can displace the working set from cache.
        # Small FP64 products favor a single BMM. Use the aspect ratio of
        # the packed control matrix to keep narrow products on that path.
        if (
            # is_grads_batched uses legacy vmap, which cannot slice the
            # cotangent into windows. The original BMM supports this layout.
            torch._C._functorch.is_legacy_batchedtensor(grad_out)
            or not grad_out.is_contiguous()
            or grad_out.numel() == 0
            or (
                grad_out.dtype == torch.float64
                and grad_out.numel() < ctx.n_samples * ctx.k1 * ctx.n_ctrl
            )
        ):
            return _BlockBandedBmmFwd.backward(ctx, grad_out)
        basis, _ = ctx.saved_tensors
        _, rows, width, starts = ctx.bmm_meta
        size = rows * ctx.k1 * width
        blocks = tuple(
            (start, start + width, i * rows, (i + 1) * rows, i * size, size)
            for i, start in enumerate(starts)
        )
        grad = _BlockBandedCurveBwd.apply(
            grad_out, basis.flatten(), None, None, ctx.n_ctrl, ctx.n_samples, ctx.k1, blocks
        )
        return grad, None, None, None, None, None, None, None


class _BlockBandedBmmBwd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        grad_out: Tensor,
        b_pack: Tensor,
        win_flat: Tensor,
        perm: Tensor | None,
        inv_perm: Tensor | None,
        n_ctrl: int,
        n_samples: int,
        k1: int,
        bmm_meta: _BmmMeta,
    ) -> Tensor:
        if perm is not None and inv_perm is not None:
            ctx.save_for_backward(b_pack, win_flat, perm, inv_perm)
        else:
            ctx.save_for_backward(b_pack, win_flat)
        ctx.n_samples = n_samples
        ctx.k1 = k1
        ctx.bmm_meta = bmm_meta
        dev = grad_out.device
        if _autocast_disabled_active(dev):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return _block_bmm_bwd_impl(
                    grad_out, b_pack, win_flat, perm, n_ctrl, n_samples, k1, bmm_meta
                )
        return _block_bmm_bwd_impl(
            grad_out, b_pack, win_flat, perm, n_ctrl, n_samples, k1, bmm_meta
        )

    @staticmethod
    def backward(ctx: Any, grad_field: Tensor) -> tuple[Tensor | None, ...]:
        saved = ctx.saved_tensors
        b_pack, win_flat = saved[0], saved[1]
        perm = saved[2] if len(saved) == 4 else None
        inv_perm = saved[3] if len(saved) == 4 else None
        go = _BlockBandedBmmFwd.apply(
            grad_field, b_pack, win_flat, perm, inv_perm, ctx.n_samples, ctx.k1, ctx.bmm_meta
        )
        return go, None, None, None, None, None, None, None, None


def _contract_block_plain(
    field: Tensor,
    block_basis: Tensor,
    n_samples: int,
    k1: int,
    block_meta: _BlockMeta,
    inv_perm: Tensor | None = None,
) -> Tensor:
    batch = field.shape[:-2]
    dim = field.shape[-1]
    if n_samples == 0 or field.numel() == 0:
        return field.new_empty((*batch, n_samples, dim) if k1 == 1 else (*batch, n_samples, k1, dim))
    if field.ndim == 2:
        parts = [
            torch.mm(block_basis[off : off + sz].view((e - s) * k1, c_hi - c_lo), field[c_lo:c_hi])
            for c_lo, c_hi, s, e, off, sz in block_meta
        ]
        out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        res = out if k1 == 1 else out.unflatten(0, (n_samples, k1))
        return res if inv_perm is None else res.index_select(0, inv_perm)
    n_ctrl = field.shape[-2]
    cp_t = field.transpose(-1, -2).reshape(-1, n_ctrl)
    if k1 == 1:
        parts = [
            torch.mm(
                cp_t[:, c_lo:c_hi],
                block_basis[off : off + sz].view(e - s, c_hi - c_lo).T,
            ).reshape(*batch, dim, e - s)
            for c_lo, c_hi, s, e, off, sz in block_meta
        ]
        out = (parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)).movedim(-2, -1)
        return out if inv_perm is None else out.index_select(-2, inv_perm)
    parts = [
        torch.mm(
            cp_t[:, c_lo:c_hi],
            block_basis[off : off + sz].view((e - s) * k1, c_hi - c_lo).T,
        ).reshape(*batch, dim, e - s, k1)
        for c_lo, c_hi, s, e, off, sz in block_meta
    ]
    out = (parts[0] if len(parts) == 1 else torch.cat(parts, dim=-2)).movedim(-3, -1)
    return out if inv_perm is None else out.index_select(-3, inv_perm)


def _block_curve_fwd_impl(
    field: Tensor,
    block_basis: Tensor,
    inv_perm: Tensor | None,
    n_samples: int,
    k1: int,
    block_meta: _BlockMeta,
) -> Tensor:
    batch = field.shape[:-2]
    n_ctrl = field.shape[-2]
    dim = field.shape[-1]
    if n_samples == 0 or field.numel() == 0:
        return field.new_empty(
            (*batch, n_samples, dim) if k1 == 1 else (*batch, n_samples, k1, dim)
        )
    if field.ndim == 2:
        out = field.new_empty((n_samples * k1, dim))
        for c_lo, c_hi, s, e, off, sz in block_meta:
            b_loc = block_basis[off : off + sz].view((e - s) * k1, c_hi - c_lo)
            torch.mm(b_loc, field[c_lo:c_hi], out=out[s * k1 : e * k1])
        res = out if k1 == 1 else out.unflatten(0, (n_samples, k1))
        return res if inv_perm is None else res.index_select(0, inv_perm)
    cp_t = field.transpose(-1, -2).contiguous().reshape(-1, n_ctrl)
    if k1 == 1:
        out = field.new_empty((*batch, n_samples, dim))
        for c_lo, c_hi, s, e, off, sz in block_meta:
            b_loc = block_basis[off : off + sz].view(e - s, c_hi - c_lo)
            y = torch.mm(cp_t[:, c_lo:c_hi], b_loc.T)
            out[..., s:e, :] = y.reshape(*batch, dim, e - s).movedim(-2, -1)
        return out if inv_perm is None else out.index_select(-2, inv_perm)
    out = field.new_empty((*batch, n_samples, k1, dim))
    for c_lo, c_hi, s, e, off, sz in block_meta:
        b_loc = block_basis[off : off + sz].view((e - s) * k1, c_hi - c_lo)
        y = torch.mm(cp_t[:, c_lo:c_hi], b_loc.T)
        out[..., s:e, :, :] = y.reshape(*batch, dim, e - s, k1).movedim(-3, -1)
    return out if inv_perm is None else out.index_select(-3, inv_perm)


class _BlockBandedCurveFwd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        field: Tensor,
        block_basis: Tensor,
        perm: Tensor | None,
        inv_perm: Tensor | None,
        n_samples: int,
        k1: int,
        block_meta: _BlockMeta,
    ) -> Tensor:
        if perm is not None and inv_perm is not None:
            ctx.save_for_backward(block_basis, perm, inv_perm)
        else:
            ctx.save_for_backward(block_basis)
        ctx.n_samples = n_samples
        ctx.k1 = k1
        ctx.block_meta = block_meta
        ctx.n_ctrl = field.shape[-2]
        dev = field.device
        if _autocast_disabled_active(dev):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return _block_curve_fwd_impl(
                    field, block_basis, inv_perm, n_samples, k1, block_meta
                )
        return _block_curve_fwd_impl(field, block_basis, inv_perm, n_samples, k1, block_meta)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        saved = ctx.saved_tensors
        block_basis = saved[0]
        perm = saved[1] if len(saved) == 3 else None
        inv_perm = saved[2] if len(saved) == 3 else None
        gf = _BlockBandedCurveBwd.apply(
            grad_out, block_basis, perm, inv_perm, ctx.n_ctrl, ctx.n_samples, ctx.k1, ctx.block_meta
        )
        return gf, None, None, None, None, None, None


def _block_curve_bwd_impl(
    grad_out: Tensor,
    block_basis: Tensor,
    perm: Tensor | None,
    n_ctrl: int,
    n_samples: int,
    k1: int,
    block_meta: _BlockMeta,
) -> Tensor:
    batch = grad_out.shape[:-2] if k1 == 1 else grad_out.shape[:-3]
    dim = grad_out.shape[-1]
    if n_samples == 0 or grad_out.numel() == 0:
        return grad_out.new_zeros((*batch, n_ctrl, dim))
    if perm is not None:
        sample_axis = 0 if not batch else (-2 if k1 == 1 else -3)
        grad_out = grad_out.index_select(sample_axis, perm)
    if not batch:
        g_2d = grad_out.reshape(n_samples * k1, dim)
        gf = grad_out.new_zeros((n_ctrl, dim))
        for c_lo, c_hi, s, e, off, sz in block_meta:
            b_loc = block_basis[off : off + sz].view((e - s) * k1, c_hi - c_lo)
            gf[c_lo:c_hi].addmm_(b_loc.T, g_2d[s * k1 : e * k1])
        return gf
    bd = math.prod(batch) * dim
    gf_t = grad_out.new_zeros((bd, n_ctrl))
    if k1 == 1:
        for c_lo, c_hi, s, e, off, sz in block_meta:
            b_loc = block_basis[off : off + sz].view(e - s, c_hi - c_lo)
            g_blk = grad_out[..., s:e, :].movedim(-1, -2).contiguous().reshape(bd, e - s)
            gf_t[:, c_lo:c_hi].addmm_(g_blk, b_loc)
    else:
        for c_lo, c_hi, s, e, off, sz in block_meta:
            b_loc = block_basis[off : off + sz].view((e - s) * k1, c_hi - c_lo)
            g_blk = (
                grad_out[..., s:e, :, :]
                .movedim(-1, -3)
                .contiguous()
                .reshape(bd, (e - s) * k1)
            )
            gf_t[:, c_lo:c_hi].addmm_(g_blk, b_loc)
    return gf_t.reshape(*batch, dim, n_ctrl).transpose(-1, -2).contiguous()


class _BlockBandedCurveBwd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        grad_out: Tensor,
        block_basis: Tensor,
        perm: Tensor | None,
        inv_perm: Tensor | None,
        n_ctrl: int,
        n_samples: int,
        k1: int,
        block_meta: _BlockMeta,
    ) -> Tensor:
        if perm is not None and inv_perm is not None:
            ctx.save_for_backward(block_basis, perm, inv_perm)
        else:
            ctx.save_for_backward(block_basis)
        ctx.n_samples = n_samples
        ctx.k1 = k1
        ctx.block_meta = block_meta
        dev = grad_out.device
        if _autocast_disabled_active(dev):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return _block_curve_bwd_impl(
                    grad_out, block_basis, perm, n_ctrl, n_samples, k1, block_meta
                )
        return _block_curve_bwd_impl(grad_out, block_basis, perm, n_ctrl, n_samples, k1, block_meta)

    @staticmethod
    def backward(ctx: Any, grad_field: Tensor) -> tuple[Tensor | None, ...]:
        saved = ctx.saved_tensors
        block_basis = saved[0]
        perm = saved[1] if len(saved) == 3 else None
        inv_perm = saved[2] if len(saved) == 3 else None
        go = _BlockBandedCurveFwd.apply(
            grad_field, block_basis, perm, inv_perm, ctx.n_samples, ctx.k1, ctx.block_meta
        )
        return go, None, None, None, None, None, None, None


def _banded_curve_fwd_impl(field: Tensor, basis: Tensor, idx: Tensor, k1: int) -> Tensor:
    batch = field.shape[:-2]
    dim = field.shape[-1]
    n_samples = basis.shape[0]
    if n_samples == 0 or field.numel() == 0:
        return field.new_empty(
            (*batch, n_samples, dim) if k1 == 1 else (*batch, n_samples, k1, dim)
        )
    chunk_n = min(n_samples, max(1, 256 // max(1, k1)))
    if k1 == 1:
        out = field.new_empty((*batch, n_samples, dim))
        b0 = basis[:, 0, :]
        for s in range(0, n_samples, chunk_n):
            e = min(n_samples, s + chunk_n)
            g = field[..., idx[s:e], :]
            out[..., s:e, :] = torch.einsum("mj,...mjd->...md", b0[s:e], g)
        return out
    out = field.new_empty((*batch, n_samples, k1, dim))
    for s in range(0, n_samples, chunk_n):
        e = min(n_samples, s + chunk_n)
        g = field[..., idx[s:e], :]
        out[..., s:e, :, :] = torch.einsum("mkj,...mjd->...mkd", basis[s:e], g)
    return out


class _BandedCurveChunkedFwd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, field: Tensor, basis: Tensor, idx: Tensor, k1: int
    ) -> Tensor:
        ctx.save_for_backward(basis, idx)
        ctx.n_ctrl = field.shape[-2]
        ctx.k1 = k1
        dev = field.device
        if _autocast_disabled_active(dev):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return _banded_curve_fwd_impl(field, basis, idx, k1)
        return _banded_curve_fwd_impl(field, basis, idx, k1)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        basis, idx = ctx.saved_tensors
        gf = _BandedCurveChunkedBwd.apply(grad_out, basis, idx, ctx.n_ctrl, ctx.k1)
        return gf, None, None, None


def _banded_curve_bwd_impl(
    grad_out: Tensor, basis: Tensor, idx: Tensor, n_ctrl: int, k1: int
) -> Tensor:
    batch = grad_out.shape[:-2] if k1 == 1 else grad_out.shape[:-3]
    dim = grad_out.shape[-1]
    n_samples = basis.shape[0]
    if n_samples == 0 or grad_out.numel() == 0:
        return grad_out.new_zeros((*batch, n_ctrl, dim))
    chunk_n = min(n_samples, max(1, 256 // max(1, k1)))
    bd = math.prod(batch) * dim
    gf_t = grad_out.new_zeros((n_ctrl, bd))
    if k1 == 1:
        b0 = basis[:, 0, :]
        for s in range(0, n_samples, chunk_n):
            e = min(n_samples, s + chunk_n)
            gg = torch.einsum("mj,...md->...mjd", b0[s:e], grad_out[..., s:e, :])
            if batch:
                gg = gg.movedim((-3, -2), (0, 1))
            gf_t.index_add_(0, idx[s:e].reshape(-1), gg.reshape(-1, bd))
    else:
        for s in range(0, n_samples, chunk_n):
            e = min(n_samples, s + chunk_n)
            gg = torch.einsum("mkj,...mkd->...mjd", basis[s:e], grad_out[..., s:e, :, :])
            if batch:
                gg = gg.movedim((-3, -2), (0, 1))
            gf_t.index_add_(0, idx[s:e].reshape(-1), gg.reshape(-1, bd))
    if not batch:
        return gf_t
    return gf_t.reshape(n_ctrl, *batch, dim).movedim(0, -2).contiguous()


class _BandedCurveChunkedBwd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        grad_out: Tensor,
        basis: Tensor,
        idx: Tensor,
        n_ctrl: int,
        k1: int,
    ) -> Tensor:
        ctx.save_for_backward(basis, idx)
        ctx.k1 = k1
        dev = grad_out.device
        if _autocast_disabled_active(dev):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return _banded_curve_bwd_impl(grad_out, basis, idx, n_ctrl, k1)
        return _banded_curve_bwd_impl(grad_out, basis, idx, n_ctrl, k1)

    @staticmethod
    def backward(ctx: Any, grad_field: Tensor) -> tuple[Tensor | None, ...]:
        basis, idx = ctx.saved_tensors
        go = _BandedCurveChunkedFwd.apply(grad_field, basis, idx, ctx.k1)
        return go, None, None, None, None


def _scattered_surface_fwd_impl(
    field: Tensor, u_val: Tensor, v_val: Tensor, flat_idx: Tensor
) -> Tensor:
    nu = field.shape[-3]
    nv = field.shape[-2]
    batch = field.shape[:-3]
    dim = field.shape[-1]
    m = u_val.shape[0]
    if m == 0 or field.numel() == 0:
        return field.new_empty((*batch, m, dim))
    flat_field = field.reshape(*batch, nu * nv, dim)
    chunk_m = min(m, max(1, 1024 // max(1, u_val.shape[1] * v_val.shape[1])))
    out = field.new_empty((*batch, m, dim))
    for s in range(0, m, chunk_m):
        e = min(m, s + chunk_m)
        g = flat_field[..., flat_idx[s:e], :]
        out[..., s:e, :] = torch.einsum("ma,mb,...mabd->...md", u_val[s:e], v_val[s:e], g)
    return out


class _ScatteredSurfaceChunkedFwd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        field: Tensor,
        u_val: Tensor,
        v_val: Tensor,
        flat_idx: Tensor,
    ) -> Tensor:
        ctx.save_for_backward(u_val, v_val, flat_idx)
        ctx.nu = field.shape[-3]
        ctx.nv = field.shape[-2]
        dev = field.device
        if _autocast_disabled_active(dev):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return _scattered_surface_fwd_impl(field, u_val, v_val, flat_idx)
        return _scattered_surface_fwd_impl(field, u_val, v_val, flat_idx)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        u_val, v_val, flat_idx = ctx.saved_tensors
        gf = _ScatteredSurfaceChunkedBwd.apply(
            grad_out, u_val, v_val, flat_idx, ctx.nu, ctx.nv
        )
        return gf, None, None, None


def _scattered_surface_bwd_impl(
    grad_out: Tensor, u_val: Tensor, v_val: Tensor, flat_idx: Tensor, nu: int, nv: int
) -> Tensor:
    batch = grad_out.shape[:-2]
    dim = grad_out.shape[-1]
    m = u_val.shape[0]
    if m == 0 or grad_out.numel() == 0:
        return grad_out.new_zeros((*batch, nu, nv, dim))
    chunk_m = min(m, max(1, 1024 // max(1, u_val.shape[1] * v_val.shape[1])))
    bd = math.prod(batch) * dim
    gf_t = grad_out.new_zeros((nu * nv, bd))
    for s in range(0, m, chunk_m):
        e = min(m, s + chunk_m)
        gg = torch.einsum(
            "ma,mb,...md->...mabd", u_val[s:e], v_val[s:e], grad_out[..., s:e, :]
        )
        if batch:
            gg = gg.movedim((-4, -3, -2), (0, 1, 2))
        gf_t.index_add_(0, flat_idx[s:e].reshape(-1), gg.reshape(-1, bd))
    if not batch:
        return gf_t.reshape(nu, nv, dim)
    return gf_t.reshape(nu, nv, *batch, dim).movedim((0, 1), (-3, -2)).contiguous()


class _ScatteredSurfaceChunkedBwd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        grad_out: Tensor,
        u_val: Tensor,
        v_val: Tensor,
        flat_idx: Tensor,
        nu: int,
        nv: int,
    ) -> Tensor:
        ctx.save_for_backward(u_val, v_val, flat_idx)
        dev = grad_out.device
        if _autocast_disabled_active(dev):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return _scattered_surface_bwd_impl(grad_out, u_val, v_val, flat_idx, nu, nv)
        return _scattered_surface_bwd_impl(grad_out, u_val, v_val, flat_idx, nu, nv)

    @staticmethod
    def backward(ctx: Any, grad_field: Tensor) -> tuple[Tensor | None, ...]:
        u_val, v_val, flat_idx = ctx.saved_tensors
        go = _ScatteredSurfaceChunkedFwd.apply(grad_field, u_val, v_val, flat_idx)
        return go, None, None, None, None, None


def _contract_axis_chunked(
    idx_np: np.ndarray,
    vals_f64: np.ndarray,
    n_ctrl: int,
    field: Tensor,
    guard_autocast: bool = False,
) -> Tensor:
    m = idx_np.shape[0]
    if m == 0:
        return field.new_empty((*field.shape[:-2], 0, field.shape[-1]))
    dev = field.device
    dtype = field.dtype
    chunk_m = max(1, _DENSE_BASIS_MAX_ELEMS // max(1, n_ctrl))
    chunks: list[Tensor] = []
    for s in range(0, m, chunk_m):
        e = min(m, s + chunk_m)
        rows = np.arange(e - s, dtype=np.int64)[:, None]
        dense_np = np.zeros((e - s, n_ctrl), dtype=np.float64)
        dense_np[rows, idx_np[s:e]] = vals_f64[s:e]
        dense = torch.from_numpy(dense_np).to(dtype=dtype).to(device=dev)
        chunks.append(_matmul_left2d_no_autocast(dense, field, guard_autocast))
    return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-2)


def _select_block_plan(
    col_idx_np: np.ndarray,
    basis_np: np.ndarray,
    n_ctrl: int,
    *,
    force: bool = False,
) -> tuple[
    np.ndarray | None,
    _BmmMeta | None,
    np.ndarray | None,
    _BlockMeta | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    bmm = _build_bmm_basis(col_idx_np, basis_np, n_ctrl, force=force)
    if bmm is not None:
        return bmm[0], bmm[2], bmm[1], None, bmm[3], bmm[4]
    blk = _build_block_basis(col_idx_np, basis_np, n_ctrl, force=force)
    if blk is not None:
        return blk[0], None, None, blk[1], blk[2], blk[3]
    return None, None, None, None, None, None


def _build_1d_basis_plan(
    col_idx_np: np.ndarray,
    basis_np: np.ndarray,
    n_ctrl: int,
    buf_dtype: torch.dtype,
    block_basis: bool | Literal["auto"],
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    _BmmMeta | None,
    np.ndarray | None,
    _BlockMeta | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    if block_basis is False:
        dense = _build_dense_basis(
            col_idx_np,
            basis_np,
            n_ctrl,
            max_ctrl=None,
            max_elems=_DENSE_BASIS_FORCED_MAX_ELEMS,
        )
        return dense, None, None, None, None, None, None
    max_ctrl = _DENSE_BASIS_MAX_CTRL_F32 if buf_dtype == torch.float32 else _DENSE_BASIS_MAX_CTRL
    max_elems = _DENSE_BASIS_MAX_ELEMS_F32 if buf_dtype == torch.float32 else _DENSE_BASIS_MAX_ELEMS
    if block_basis is True:
        blk = _select_block_plan(col_idx_np, basis_np, n_ctrl, force=True)
        if blk[0] is not None:
            return None, *blk
        dense = _build_dense_basis(
            col_idx_np, basis_np, n_ctrl, max_ctrl=max_ctrl, max_elems=max_elems
        )
        return dense, None, None, None, None, None, None
    dense = _build_dense_basis(
        col_idx_np, basis_np, n_ctrl, max_ctrl=max_ctrl, max_elems=max_elems
    )
    if dense is not None:
        return dense, None, None, None, None, None, None
    return None, *_select_block_plan(col_idx_np, basis_np, n_ctrl, force=False)
