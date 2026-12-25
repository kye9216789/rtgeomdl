"""Shared buffer and precision rules for fixed-parameter Torch layers."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn

from rtgeomdl.torch._common import _accum_dtype, _promote_dtypes, _require_same_device


try:
    from torch.compiler import is_compiling as _is_compiling
except ImportError:  # Torch 2.2
    from torch._dynamo import is_compiling as _is_compiling


def _plan_dtype(dtype: torch.dtype, out_dtype: torch.dtype | None) -> torch.dtype:
    dtype = _accum_dtype(dtype)
    return dtype if out_dtype is None else torch.promote_types(dtype, _accum_dtype(out_dtype))


def _auto_plan_changed(
    mode: bool | Literal["auto"], previous: torch.dtype, current: torch.dtype
) -> bool:
    return mode == "auto" and current in (torch.float32, torch.float64) and current != previous


def _prepare_controls(
    ctrlpts: Tensor, weights: Tensor | None, out_dtype: torch.dtype | None
) -> tuple[Tensor, torch.dtype, torch.dtype]:
    if weights is not None:
        _require_same_device(ctrlpts, ("weights", weights))
    work = (
        ctrlpts.dtype
        if weights is None and ctrlpts.is_floating_point()
        else _promote_dtypes(ctrlpts, weights)
    )
    result = work if out_dtype is None else out_dtype
    acc = _plan_dtype(work, out_dtype)
    controls = ctrlpts if ctrlpts.dtype == acc else ctrlpts.to(dtype=acc)
    return controls, acc, result


def _buffer_from_numpy(
    arr: np.ndarray, dev: torch.device, dtype: torch.dtype | None = None
) -> Tensor:
    with torch.inference_mode(False):
        t = torch.from_numpy(arr)
        if dtype is not None:
            t = t.to(dtype=dtype)
        t = t.to(device=dev)
        return t if dev.type == "meta" else t.contiguous().clone()


def _select_buf(
    owner: Any, buf: Tensor, snap_attr: str, dev: torch.device, acc_dtype: torch.dtype
) -> Tensor:
    if buf.device == dev and buf.dtype == acc_dtype:
        return buf
    if not (
        (acc_dtype == torch.float64 and buf.dtype != torch.float64)
        or (acc_dtype == torch.float32 and buf.dtype in (torch.float16, torch.bfloat16))
    ):
        return buf.to(device=dev, dtype=acc_dtype)
    if buf.dtype == torch.float32 and acc_dtype == torch.float64 and dev.type != "meta":
        # A plan has one snapshot per active axis. Replace its device copy
        # rather than retaining a history of devices or caching dense chunks.
        cached = owner._fp64_basis.get(snap_attr)
        if cached is None or cached.device != dev:
            snapshot = getattr(owner, snap_attr)
            if dev.type == "cuda":
                # The blocking upload already owns storage. An extra async
                # clone could still be pending when another stream reads it.
                with torch.inference_mode(False):
                    cached = torch.from_numpy(snapshot).to(device=dev, dtype=acc_dtype)
            else:
                cached = _buffer_from_numpy(snapshot, dev, acc_dtype)
            # A compiled call can itself run under grad. Only publish plain
            # eager tensors, never trace outputs or transient wrappers.
            if (
                not _is_compiling()
                and type(cached) is Tensor
                and not torch._C._functorch.is_functorch_wrapped_tensor(cached)
            ):
                owner._fp64_basis[snap_attr] = cached
        return cached
    return _buffer_from_numpy(getattr(owner, snap_attr), dev, acc_dtype)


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


def _restore_plan_buffer(buf: Tensor, snap: np.ndarray, dtype: torch.dtype) -> Tensor:
    restored = _restore_buffer_from_f64(buf, snap)
    if restored.device.type != "meta" and restored.dtype != dtype:
        return _buffer_from_numpy(snap, restored.device, dtype)
    return restored


def _register_block_buffers(
    owner: nn.Module, prefix: str, device: torch.device, dtype: torch.dtype,
    basis: np.ndarray | None, windows: np.ndarray | None,
    perm: np.ndarray | None, inverse: np.ndarray | None,
) -> None:
    # Preserve the existing names and registration order, including absent buffers.
    if perm is None or inverse is None:
        perm = inverse = None
    for suffix, values, cast in (
        ("block_basis", basis, dtype),
        ("block_win_idx", windows, None),
        ("block_perm", perm, None),
        ("block_inv_perm", inverse, None),
    ):
        buffer = None if values is None else _buffer_from_numpy(values, device, cast)
        owner.register_buffer(prefix + suffix, buffer, persistent=False)
