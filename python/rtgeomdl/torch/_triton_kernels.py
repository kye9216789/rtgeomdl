from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor

from rtgeomdl.torch._common import _autocast_disabled_active, _is_functorch_tensor


def _import_failure_reason(exc: Exception) -> str:
    if isinstance(exc, ModuleNotFoundError) and exc.name == "triton":
        return "triton_absent"
    return "triton_initialization_failed"


_TRITON_IMPORT_FAILURE: str | None = None
try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception as exc:
    _TRITON_IMPORT_FAILURE = _import_failure_reason(exc)
    triton = None
    tl = None
    _HAS_TRITON = False

_TRITON_ENABLED: bool = _HAS_TRITON
_TRITON_MAX_P1: int = 16
_TRITON_MAX_K1: int = 8


def _is_triton_available() -> bool:
    return bool(_HAS_TRITON and _TRITON_ENABLED)


def should_keep_curve_basis(n_ctrl: int, n_samples: int, dtype: torch.dtype) -> bool:
    """Bound the extra fixed plan to 64 * 1024 * K1 coefficients.

    Consumer GPUs have limited FP64 throughput. Keep sparse FP64 arithmetic
    until a dense crossover is measured separately for that precision.
    """
    return dtype == torch.float32 and 0 < n_ctrl <= 64 and 0 < n_samples <= 1024


def should_use_triton_curve(
    bsz: int, n_ctrl: int, n_samples: int, dim: int, k1: int, dtype: torch.dtype
) -> bool:
    """Prefer sparse work for eligible plans outside the small FP32 regime.

    Provisional occupancy proxy: at most two waves of 128 32-sample
    programs and at most 1 MiB of output. Keep the decision identical at
    warmup, compile and capture. No device queries or runtime autotuning.
    Only take the dense route when the caller has a resident alternative.
    """
    if not should_keep_curve_basis(n_ctrl, n_samples, dtype) or bsz == 0 or dim == 0:
        return True
    return bsz * ((n_samples + 31) // 32) > 256 or bsz * n_samples * k1 * dim > 262144


def select_triton_curve_tile(
    bsz: int, n_ctrl: int, n_samples: int, dim: int, p1: int, *, backward: bool
) -> tuple[int, int, int]:
    """Return sample extent, channel extent and warps for a nonempty launch."""
    block_d = min(64, 1 << (dim - 1).bit_length())
    # Double forward parallelism below one approximate SM wave. Backward
    # already has one program per control, so size it by mean CSR row length.
    if backward:
        short = n_samples * p1 <= 16 * n_ctrl
    else:
        short = bsz * ((n_samples + 31) // 32) < 128
    if short and block_d <= 16:
        return 16, block_d, 1 if block_d <= 4 else 2
    return 32, block_d, 2 if block_d <= 16 else 4


def _unsupported_curve_transform(field: Tensor) -> bool:
    # The library ops have batching rules and explicit forward-AD handling,
    # but their generated autograd.Function cannot run inside func.grad.
    if not _is_functorch_tensor(field):
        return False
    # An outer grad may be hidden by an inner vmap or JVP, even when
    # requires_grad is false on the visible wrapper.
    if torch._C._functorch.get_dynamic_layer_stack_depth() > 1:
        return True
    return not (
        torch._C._functorch.is_batchedtensor(field)
        or torch.autograd.forward_ad.unpack_dual(field).tangent is not None
    )


def _triton_fallback_reason(
    field: Tensor, n_ctrl: int, n_samples: int, k1: int, p1: int, *,
    has_basis_plan: bool = False,
) -> str | None:
    if field.device.type != "cuda":
        return "non_cuda"
    if not _is_triton_available():
        return _TRITON_IMPORT_FAILURE or "triton_disabled"
    if field.dtype not in (torch.float32, torch.float64):
        return "unsupported_dtype"
    if _unsupported_curve_transform(field):
        return "functorch"
    if n_ctrl <= 0 or not 1 <= p1 <= _TRITON_MAX_P1 or not 1 <= k1 <= _TRITON_MAX_K1:
        return "unsupported_plan"
    bsz = math.prod(field.shape[:-2]) if field.ndim > 2 else 1
    # The only smaller forward tile is used below 128 programs, so
    # splitting it in two cannot approach the grid limit.
    grid_n = (n_samples + 31) // 32
    if (n_samples * p1 >= (1 << 31) or bsz * max(n_ctrl, grid_n) >= (1 << 31)
            or field.shape[-1] > 65535 * 64):
        return "grid_limit"
    if has_basis_plan and not should_use_triton_curve(
        bsz, n_ctrl, n_samples, field.shape[-1], k1, field.dtype
    ):
        return "small_curve"
    return None


def _build_triton_csr_np(
    col_idx_np: np.ndarray, basis_np: np.ndarray, n_ctrl: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_samples, k1, p1 = basis_np.shape
    col_i32 = np.ascontiguousarray(col_idx_np, dtype=np.int32)
    flat_cols = col_idx_np.reshape(-1)
    counts = np.bincount(flat_cols, minlength=n_ctrl)
    row_ptr = np.zeros(n_ctrl + 1, dtype=np.int32)
    np.cumsum(counts, out=row_ptr[1:])
    if flat_cols.size == 0:
        sample_idx = np.empty(0, dtype=np.int32)
        cp_basis = np.empty((0, k1), dtype=np.float64)
    else:
        order = np.argsort(flat_cols, kind="stable")
        sample_idx = np.ascontiguousarray(order // p1, dtype=np.int32)
        cp_basis = np.ascontiguousarray(
            basis_np.transpose(0, 2, 1).reshape(n_samples * p1, k1)[order],
            dtype=np.float64,
        )
    return col_i32, row_ptr, sample_idx, cp_basis


if _HAS_TRITON:

    @triton.jit
    def _triton_curve_fwd_kernel(
        cp_ptr,
        col_ptr,
        basis_ptr,
        out_ptr,
        grid_n,
        n_samples,
        dim,
        s_cp_b,
        s_cp_m,
        s_cp_d,
        s_out_b,
        s_out_n,
        s_out_k,
        s_out_d,
        K1: tl.constexpr,
        P1: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bn = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        pid_b = pid_bn // grid_n
        pid_n = pid_bn % grid_n

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        mask_n = offs_n < n_samples
        mask_d = offs_d < dim
        mask_nd = mask_n[:, None] & mask_d[None, :]

        cp_base = cp_ptr + pid_b * s_cp_b
        out_base = out_ptr + pid_b * s_out_b
        s_out_k64 = tl.full((), 0, tl.int64) + s_out_k

        for k in tl.static_range(K1):
            acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=cp_ptr.dtype.element_ty)
            for j in tl.static_range(P1):
                col = tl.load(col_ptr + offs_n * P1 + j, mask=mask_n, other=0).to(tl.int64)
                w = tl.load(basis_ptr + (offs_n * K1 + k) * P1 + j, mask=mask_n, other=0.0)
                cval = tl.load(
                    cp_base + col[:, None] * s_cp_m + offs_d[None, :] * s_cp_d,
                    mask=mask_nd,
                    other=0.0,
                )
                acc += w[:, None] * cval
            tl.store(
                out_base + offs_n[:, None] * s_out_n + k * s_out_k64 + offs_d[None, :] * s_out_d,
                acc,
                mask=mask_nd,
            )

    @triton.jit
    def _triton_curve_bwd_kernel(
        go_ptr,
        row_ptr,
        sample_idx_ptr,
        cp_basis_ptr,
        gcp_ptr,
        n_ctrl,
        dim,
        s_go_b,
        s_go_n,
        s_go_k,
        s_go_d,
        s_gcp_b,
        s_gcp_m,
        s_gcp_d,
        K1: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bm = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        pid_b = pid_bm // n_ctrl
        pid_m = pid_bm % n_ctrl

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < dim

        start = tl.load(row_ptr + pid_m).to(tl.int64)
        end = tl.load(row_ptr + pid_m + 1).to(tl.int64)

        go_b_base = go_ptr + pid_b * s_go_b + offs_d[None, :] * s_go_d
        s_go_k64 = tl.full((), 0, tl.int64) + s_go_k
        acc = tl.zeros((BLOCK_S, BLOCK_D), dtype=go_ptr.dtype.element_ty)
        offs_s_init = tl.arange(0, BLOCK_S).to(tl.int64)

        s = start
        while s < end:
            offs_s = s + offs_s_init
            mask_s = offs_s < end
            mask_sd = mask_s[:, None] & mask_d[None, :]
            n = tl.load(sample_idx_ptr + offs_s, mask=mask_s, other=0).to(tl.int64)
            go_sn_base = go_b_base + n[:, None] * s_go_n
            for k in tl.static_range(K1):
                w = tl.load(cp_basis_ptr + offs_s * K1 + k, mask=mask_s, other=0.0)
                g = tl.load(go_sn_base + k * s_go_k64, mask=mask_sd, other=0.0)
                acc += w[:, None] * g
            s += BLOCK_S

        out_d = tl.sum(acc, axis=0)
        tl.store(
            gcp_ptr + pid_b * s_gcp_b + pid_m * s_gcp_m + offs_d * s_gcp_d,
            out_d,
            mask=mask_d,
        )

    @torch.library.custom_op("rtgeomdl::triton_curve_fwd", mutates_args=())
    def _triton_curve_fwd_op(
        cp: Tensor,
        col_i32: Tensor,
        basis: Tensor,
        row_ptr: Tensor,
        sample_idx: Tensor,
        cp_basis: Tensor,
        n_ctrl: int,
        k1: int,
        p1: int,
    ) -> Tensor:
        bsz, _, dim = cp.shape
        n_samples = col_i32.shape[0]
        out = cp.new_empty((bsz, n_samples, k1, dim))
        if bsz == 0 or n_samples == 0 or dim == 0:
            return out
        block_n, block_d, num_warps = select_triton_curve_tile(
            bsz, n_ctrl, n_samples, dim, p1, backward=False
        )
        grid_n = triton.cdiv(n_samples, block_n)
        grid_d = triton.cdiv(dim, block_d)
        with torch.cuda.device(cp.device):
            _triton_curve_fwd_kernel[(bsz * grid_n, grid_d)](
                cp,
                col_i32,
                basis,
                out,
                grid_n,
                n_samples,
                dim,
                cp.stride(0),
                cp.stride(1),
                cp.stride(2),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                out.stride(3),
                K1=k1,
                P1=p1,
                BLOCK_N=block_n,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
        return out

    @_triton_curve_fwd_op.register_fake
    def _triton_curve_fwd_fake(
        cp: Tensor,
        col_i32: Tensor,
        basis: Tensor,
        row_ptr: Tensor,
        sample_idx: Tensor,
        cp_basis: Tensor,
        n_ctrl: int,
        k1: int,
        p1: int,
    ) -> Tensor:
        return cp.new_empty((cp.shape[0], col_i32.shape[0], k1, cp.shape[2]))

    @_triton_curve_fwd_op.register_vmap
    def _triton_curve_fwd_vmap(
        info: Any,
        in_dims: tuple[int | None, ...],
        cp: Tensor,
        col_i32: Tensor,
        basis: Tensor,
        row_ptr: Tensor,
        sample_idx: Tensor,
        cp_basis: Tensor,
        n_ctrl: int,
        k1: int,
        p1: int,
    ) -> tuple[Tensor, int | None]:
        cp_dim = in_dims[0]
        if any(d is not None for d in in_dims[1:]):
            raise NotImplementedError("triton_curve_fwd vmap only supports batching over cp")
        if cp_dim is None:
            return (
                _triton_curve_fwd_op(
                    cp, col_i32, basis, row_ptr, sample_idx, cp_basis, n_ctrl, k1, p1
                ),
                None,
            )
        cp_m = cp.movedim(cp_dim, 0)
        vsz, bsz, m, dim = cp_m.shape
        # This batch axis was invisible to the layer's logical grid check.
        if vsz * bsz * max(n_ctrl, (col_i32.shape[0] + 31) // 32) >= (1 << 31):
            raise ValueError("batched Triton curve exceeds CUDA grid limit")
        out = _triton_curve_fwd_op(
            cp_m.reshape(vsz * bsz, m, dim),
            col_i32,
            basis,
            row_ptr,
            sample_idx,
            cp_basis,
            n_ctrl,
            k1,
            p1,
        )
        return out.reshape(vsz, bsz, col_i32.shape[0], k1, dim), 0

    @torch.library.custom_op("rtgeomdl::triton_curve_bwd", mutates_args=())
    def _triton_curve_bwd_op(
        go: Tensor,
        col_i32: Tensor,
        basis: Tensor,
        row_ptr: Tensor,
        sample_idx: Tensor,
        cp_basis: Tensor,
        n_ctrl: int,
        k1: int,
        p1: int,
    ) -> Tensor:
        bsz, n_samples, _, dim = go.shape
        gcp = go.new_empty((bsz, n_ctrl, dim))
        if bsz == 0 or dim == 0:
            return gcp
        if n_samples == 0:
            gcp.zero_()
            return gcp
        block_s, block_d, num_warps = select_triton_curve_tile(
            bsz, n_ctrl, n_samples, dim, p1, backward=True
        )
        grid_d = triton.cdiv(dim, block_d)
        with torch.cuda.device(go.device):
            _triton_curve_bwd_kernel[(bsz * n_ctrl, grid_d)](
                go,
                row_ptr,
                sample_idx,
                cp_basis,
                gcp,
                n_ctrl,
                dim,
                go.stride(0),
                go.stride(1),
                go.stride(2),
                go.stride(3),
                gcp.stride(0),
                gcp.stride(1),
                gcp.stride(2),
                K1=k1,
                BLOCK_S=block_s,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
        return gcp

    @_triton_curve_bwd_op.register_fake
    def _triton_curve_bwd_fake(
        go: Tensor,
        col_i32: Tensor,
        basis: Tensor,
        row_ptr: Tensor,
        sample_idx: Tensor,
        cp_basis: Tensor,
        n_ctrl: int,
        k1: int,
        p1: int,
    ) -> Tensor:
        return go.new_empty((go.shape[0], n_ctrl, go.shape[3]))

    @_triton_curve_bwd_op.register_vmap
    def _triton_curve_bwd_vmap(
        info: Any,
        in_dims: tuple[int | None, ...],
        go: Tensor,
        col_i32: Tensor,
        basis: Tensor,
        row_ptr: Tensor,
        sample_idx: Tensor,
        cp_basis: Tensor,
        n_ctrl: int,
        k1: int,
        p1: int,
    ) -> tuple[Tensor, int | None]:
        go_dim = in_dims[0]
        if any(d is not None for d in in_dims[1:]):
            raise NotImplementedError("triton_curve_bwd vmap only supports batching over grad_out")
        if go_dim is None:
            return (
                _triton_curve_bwd_op(
                    go, col_i32, basis, row_ptr, sample_idx, cp_basis, n_ctrl, k1, p1
                ),
                None,
            )
        go_m = go.movedim(go_dim, 0)
        vsz, bsz, n_samples, k_dim, dim = go_m.shape
        if vsz * bsz * n_ctrl >= (1 << 31):
            raise ValueError("batched Triton curve backward exceeds CUDA grid limit")
        out = _triton_curve_bwd_op(
            go_m.reshape(vsz * bsz, n_samples, k_dim, dim),
            col_i32,
            basis,
            row_ptr,
            sample_idx,
            cp_basis,
            n_ctrl,
            k1,
            p1,
        )
        return out.reshape(vsz, bsz, n_ctrl, dim), 0

    def _setup_triton_curve_ctx(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
        _, col_i32, basis, row_ptr, sample_idx, cp_basis, n_ctrl, k1, p1 = inputs
        ctx.save_for_backward(col_i32, basis, row_ptr, sample_idx, cp_basis)
        ctx.n_ctrl = n_ctrl
        ctx.k1 = k1
        ctx.p1 = p1

    def _legacy_batched_bwd(
        go: Tensor, col_i32: Tensor, basis: Tensor, n_ctrl: int, k1: int, p1: int
    ) -> Tensor:
        bsz, n_samples, _, dim = go.shape
        if bsz == 0 or n_samples == 0 or dim == 0:
            return go.new_zeros((bsz, n_ctrl, dim))
        chunk_n = max(1, 4_000_000 // max(1, k1 * n_ctrl))
        col_i64 = col_i32.to(dtype=torch.int64)
        acc: Tensor | None = None
        for s in range(0, n_samples, chunk_n):
            e = min(n_samples, s + chunk_n)
            cn = e - s
            idx_exp = col_i64[s:e].unsqueeze(1).expand(cn, k1, p1)
            mat = basis.new_zeros((cn, k1, n_ctrl))
            mat.scatter_(2, idx_exp, basis[s:e])
            go_chunk = go if s == 0 and e == n_samples else go.narrow(1, s, cn)
            part = (
                torch.mm(
                    go_chunk.reshape(bsz, cn * k1, dim).transpose(1, 2).reshape(bsz * dim, cn * k1),
                    mat.reshape(cn * k1, n_ctrl),
                )
                .reshape(bsz, dim, n_ctrl)
                .transpose(1, 2)
            )
            acc = part if acc is None else acc + part
        assert acc is not None
        return acc

    def _legacy_batched_fwd(
        cp: Tensor, col_i32: Tensor, basis: Tensor, n_ctrl: int, k1: int, p1: int
    ) -> Tensor:
        bsz, _, dim = cp.shape
        n_samples = col_i32.shape[0]
        if bsz == 0 or n_samples == 0 or dim == 0:
            return cp.new_empty((bsz, n_samples, k1, dim))
        chunk_n = max(1, 4_000_000 // max(1, k1 * n_ctrl))
        col_i64 = col_i32.to(dtype=torch.int64)
        parts: list[Tensor] = []
        for s in range(0, n_samples, chunk_n):
            e = min(n_samples, s + chunk_n)
            cn = e - s
            idx_exp = col_i64[s:e].unsqueeze(1).expand(cn, k1, p1)
            mat = basis.new_zeros((cn, k1, n_ctrl))
            mat.scatter_(2, idx_exp, basis[s:e])
            parts.append(
                torch.mm(
                    cp.transpose(1, 2).reshape(bsz * dim, n_ctrl),
                    mat.reshape(cn * k1, n_ctrl).T,
                )
                .reshape(bsz, dim, cn, k1)
                .movedim(1, -1)
            )
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

    def _call_triton_bwd_dual_safe(
        go: Tensor,
        col_i32: Tensor,
        basis: Tensor,
        row_ptr: Tensor,
        sample_idx: Tensor,
        cp_basis: Tensor,
        n_ctrl: int,
        k1: int,
        p1: int,
    ) -> Tensor:
        if not torch.compiler.is_compiling() and torch._C._functorch.is_legacy_batchedtensor(go):
            return _legacy_batched_bwd(go, col_i32, basis, n_ctrl, k1, p1)
        primal, tangent = torch.autograd.forward_ad.unpack_dual(go)
        if tangent is not None:
            gp = _call_triton_bwd_dual_safe(
                primal, col_i32, basis, row_ptr, sample_idx, cp_basis, n_ctrl, k1, p1
            )
            gt = _call_triton_bwd_dual_safe(
                tangent, col_i32, basis, row_ptr, sample_idx, cp_basis, n_ctrl, k1, p1
            )
            return torch.autograd.forward_ad.make_dual(gp, gt)
        return _triton_curve_bwd_op(
            go, col_i32, basis, row_ptr, sample_idx, cp_basis, n_ctrl, k1, p1
        )

    def _call_triton_fwd_dual_safe(
        cp: Tensor,
        col_i32: Tensor,
        basis: Tensor,
        row_ptr: Tensor,
        sample_idx: Tensor,
        cp_basis: Tensor,
        n_ctrl: int,
        k1: int,
        p1: int,
    ) -> Tensor:
        if not torch.compiler.is_compiling() and torch._C._functorch.is_legacy_batchedtensor(cp):
            return _legacy_batched_fwd(cp, col_i32, basis, n_ctrl, k1, p1)
        primal, tangent = torch.autograd.forward_ad.unpack_dual(cp)
        if tangent is not None:
            op = _call_triton_fwd_dual_safe(
                primal, col_i32, basis, row_ptr, sample_idx, cp_basis, n_ctrl, k1, p1
            )
            ot = _call_triton_fwd_dual_safe(
                tangent, col_i32, basis, row_ptr, sample_idx, cp_basis, n_ctrl, k1, p1
            )
            return torch.autograd.forward_ad.make_dual(op, ot)
        return _triton_curve_fwd_op(
            cp, col_i32, basis, row_ptr, sample_idx, cp_basis, n_ctrl, k1, p1
        )

    def _triton_curve_fwd_autograd_bwd(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        col_i32, basis, row_ptr, sample_idx, cp_basis = ctx.saved_tensors
        dev = grad_out.device
        go = grad_out if grad_out.dtype == cp_basis.dtype else grad_out.to(dtype=cp_basis.dtype)
        if _autocast_disabled_active(dev):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                gcp = _call_triton_bwd_dual_safe(
                    go, col_i32, basis, row_ptr, sample_idx, cp_basis, ctx.n_ctrl, ctx.k1, ctx.p1
                )
        else:
            gcp = _call_triton_bwd_dual_safe(
                go, col_i32, basis, row_ptr, sample_idx, cp_basis, ctx.n_ctrl, ctx.k1, ctx.p1
            )
        return gcp, None, None, None, None, None, None, None, None

    def _triton_curve_bwd_autograd_bwd(ctx: Any, grad_cp: Tensor) -> tuple[Tensor | None, ...]:
        col_i32, basis, row_ptr, sample_idx, cp_basis = ctx.saved_tensors
        dev = grad_cp.device
        gcp = grad_cp if grad_cp.dtype == basis.dtype else grad_cp.to(dtype=basis.dtype)
        if _autocast_disabled_active(dev):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                go = _call_triton_fwd_dual_safe(
                    gcp, col_i32, basis, row_ptr, sample_idx, cp_basis, ctx.n_ctrl, ctx.k1, ctx.p1
                )
        else:
            go = _call_triton_fwd_dual_safe(
                gcp, col_i32, basis, row_ptr, sample_idx, cp_basis, ctx.n_ctrl, ctx.k1, ctx.p1
            )
        return go, None, None, None, None, None, None, None, None

    _triton_curve_fwd_op.register_autograd(
        _triton_curve_fwd_autograd_bwd, setup_context=_setup_triton_curve_ctx
    )
    _triton_curve_bwd_op.register_autograd(
        _triton_curve_bwd_autograd_bwd, setup_context=_setup_triton_curve_ctx
    )


def _contract_triton_1d(
    field: Tensor,
    col_i32: Tensor,
    basis: Tensor,
    row_ptr: Tensor,
    sample_idx: Tensor,
    cp_basis: Tensor,
    n_ctrl: int,
    n_samples: int,
    k1: int,
    p1: int,
) -> Tensor:
    batch = field.shape[:-2]
    dim = field.shape[-1]
    if not batch:
        out_4d = _call_triton_fwd_dual_safe(
            field.unsqueeze(0), col_i32, basis, row_ptr, sample_idx, cp_basis, n_ctrl, k1, p1
        )
        return out_4d.squeeze(0).squeeze(-2) if k1 == 1 else out_4d.squeeze(0)
    if len(batch) == 1:
        out_4d = _call_triton_fwd_dual_safe(
            field, col_i32, basis, row_ptr, sample_idx, cp_basis, n_ctrl, k1, p1
        )
        return out_4d.squeeze(-2) if k1 == 1 else out_4d
    b_total = math.prod(batch)
    out_4d = _call_triton_fwd_dual_safe(
        field.reshape(b_total, n_ctrl, dim),
        col_i32,
        basis,
        row_ptr,
        sample_idx,
        cp_basis,
        n_ctrl,
        k1,
        p1,
    )
    if k1 == 1:
        return out_4d.view(*batch, n_samples, dim)
    return out_4d.view(*batch, n_samples, k1, dim)
