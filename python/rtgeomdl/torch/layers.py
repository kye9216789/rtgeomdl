from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn

from rtgeomdl._diff_common import (
    DENSE_BASIS_MAX_ELEMS as _DENSE_BASIS_MAX_ELEMS,
)
from rtgeomdl._diff_common import extract_surface_v_basis as _extract_surface_v_basis
from rtgeomdl.torch._common import (
    _as_f64_1d,
    _extract_banded_basis,
    _is_functorch_tensor,
    _is_mps_deterministic,
    _resolve_device,
    _validate_block_basis_mode,
    _validate_out_dtype_torch,
    _validate_positive_weights_torch,
)
from rtgeomdl.torch._kernels import (
    _BandedCurveChunkedFwd,
    _BlockBandedBmmFwd,
    _BlockBandedCurveFwd,
    _CpuBlockBmm,
    _ScatteredSurfaceChunkedFwd,
    _broadcast_ctrl_and_weight,
    _build_1d_basis_plan,
    _contract_axis_chunked,
    _contract_block_plain,
    _contract_bmm_plain,
    _contract_dense_1d,
    _leibniz_derivs_torch,
    _matmul_left2d_no_autocast,
    _mm_no_autocast,
    _normalize_weights_torch,
)
from rtgeomdl.torch._layer_policy import (
    _auto_plan_changed,
    _buffer_from_numpy,
    _is_compiling,
    _plan_dtype,
    _prepare_controls,
    _register_block_buffers,
    _restore_buffer_from_f64,
    _restore_int_buffer,
    _restore_plan_buffer,
    _select_buf,
)
from rtgeomdl.torch._triton_kernels import (
    _TRITON_IMPORT_FAILURE,
    _TRITON_MAX_K1,
    _TRITON_MAX_P1,
    _build_triton_csr_np,
    _contract_triton_1d,
    _is_triton_available,
    _triton_fallback_reason,
    should_keep_curve_basis,
)
from rtgeomdl.torch._triton_scattered_surface import (
    can_use_triton_scattered_surface, triton_scattered_surface_eval,
)

_TRITON_F64_PREWARM_MAX_BYTES: int = 4 * 1024 * 1024


class _FixedBasisLayer(nn.Module):
    """Derived device copies are local to this module instance."""

    def __init__(self) -> None:
        super().__init__()
        self._fp64_basis: dict[str, Tensor] = {}

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state.pop("_fp64_basis", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        # Also accept whole-module checkpoints predating the cache.
        self._fp64_basis = {}


def _curve_box_origin(ctrl: Tensor) -> Tensor:
    with torch.no_grad():
        points = ctrl.detach()
        lo = points.amin(dim=-2, keepdim=True)
        hi = points.amax(dim=-2, keepdim=True)
        return torch.nan_to_num(
            lo.clamp(min=0.0) + hi.clamp(max=0.0), nan=0.0, posinf=0.0, neginf=0.0
        )


class _AnchorBmm(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, basis: Tensor, field: Tensor) -> Tensor:
        ctx.save_for_backward(basis)
        with torch.amp.autocast(device_type=field.device.type, enabled=False):
            return torch.bmm(basis, field)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[None, Tensor]:
        (basis,) = ctx.saved_tensors
        return None, _AnchorBmm.apply(basis.mT, grad)


def _anchor_sum(basis: Tensor, field: Tensor) -> Tensor:
    return (basis.unsqueeze(-1) * field.unsqueeze(-3)).sum(-2)


def _safe_curve_origin(points: Tensor, origin: Tensor) -> Tensor:
    safe = torch.isfinite(points.detach() - origin).all(dim=-2, keepdim=True)
    return torch.where(safe, origin, 0.0)


class NurbsCurveLayer(_FixedBasisLayer):
    merge_indices: Tensor
    exact_indices: Tensor
    anchor_indices: Tensor
    col_indices: Tensor
    basis_vals: Tensor
    dense_basis: Tensor | None
    block_basis: Tensor | None
    block_win_idx: Tensor | None
    block_perm: Tensor | None
    block_inv_perm: Tensor | None

    def __init__(
        self,
        knots: npt.ArrayLike,
        degree: int,
        params: npt.ArrayLike,
        *,
        deriv_order: int = 0,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
        validate_weights: bool = False,
        out_dtype: torch.dtype | None = None,
        block_basis: bool | Literal["auto"] = "auto",
    ) -> None:
        super().__init__()
        eff_dev = _resolve_device(device)
        validated_out = _validate_out_dtype_torch(out_dtype)
        validated_block = _validate_block_basis_mode(block_basis)
        buf_dtype = _plan_dtype(dtype, validated_out)
        col_idx_np, basis_np, n_ctrl = _extract_banded_basis(knots, degree, params, deriv_order)
        self.degree = int(degree)
        self.deriv_order = int(deriv_order)
        self.num_ctrlpts = int(n_ctrl)
        self.num_samples = int(col_idx_np.shape[0])
        self.validate_weights = bool(validate_weights)
        self.out_dtype = validated_out
        self.block_basis_mode = validated_block
        self._col_indices_np = col_idx_np
        position_basis = basis_np[:, 0]
        peak = position_basis.max(axis=-1)
        exact = (peak == 1.0) & (np.count_nonzero(position_basis, axis=-1) == 1)
        exact_rows = np.flatnonzero(exact)
        exact_cols = col_idx_np[exact_rows, position_basis[exact].argmax(axis=-1)]
        near = (peak > 0.98) & ~exact
        self._all_local = bool(self.num_samples and (near | exact).all())
        self._anchor_np = np.flatnonzero(near | exact if self.deriv_order else near)
        if self.deriv_order:
            positions = np.searchsorted(self._anchor_np, exact_rows) * (self.deriv_order + 1)
            self._merge_np = self._anchor_np
        else:
            positions = exact_rows
            self._merge_np = np.concatenate((self._anchor_np, exact_rows))
        self._exact_prefix = bool(exact_rows.size and exact_rows[-1] == exact_rows.size - 1)
        self._exact_cols = tuple(exact_cols.tolist())
        self._exact_np = np.stack((positions, exact_cols))
        self.register_buffer(
            "merge_indices", _buffer_from_numpy(self._merge_np, eff_dev), persistent=False
        )
        self.register_buffer(
            "exact_indices", _buffer_from_numpy(self._exact_np, eff_dev), persistent=False
        )
        self._anchor_starts = tuple(col_idx_np[self._anchor_np, 0].tolist())
        self.register_buffer(
            "anchor_indices", _buffer_from_numpy(self._anchor_np, eff_dev), persistent=False
        )
        self._shared_start: int | None = None
        if (
            not self.deriv_order and self._anchor_np.size > self.degree + 1
            and len(set(self._anchor_starts)) == 1
        ):
            self._shared_start = self._anchor_starts[0]
        self._basis_vals_f64 = basis_np
        self._dense_basis_f64: np.ndarray | None = None
        self._block_basis_f64: np.ndarray | None = None
        self._bmm_meta: Any = None
        self._block_meta: Any = None
        self._block_win_np: np.ndarray | None = None
        self._block_perm_np: np.ndarray | None = None
        self._block_inv_perm_np: np.ndarray | None = None
        self._plan_installed = False
        self._plan_dtype = buf_dtype
        self._triton_csr_np: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._triton_idx_cache: dict[torch.device, tuple[Tensor, Tensor, Tensor]] = {}
        self._triton_val_cache: dict[tuple[torch.device, torch.dtype], tuple[Tensor, Tensor]] = {}
        self.register_buffer(
            "col_indices",
            _buffer_from_numpy(col_idx_np, eff_dev),
            persistent=False,
        )
        self.register_buffer(
            "basis_vals",
            _buffer_from_numpy(basis_np, eff_dev, buf_dtype),
            persistent=False,
        )
        actual_dev = self.basis_vals.device
        if self._uses_triton_plan(actual_dev, buf_dtype):
            self._install_cuda_curve_plan(actual_dev, buf_dtype)
        else:
            self._install_basis_plan(actual_dev, buf_dtype)

    def _can_build_triton_csr(self) -> bool:
        p1 = self.degree + 1
        k1 = self.deriv_order + 1
        return (
            _is_triton_available()
            and self.num_ctrlpts > 0
            and 1 <= p1 <= _TRITON_MAX_P1
            and 1 <= k1 <= _TRITON_MAX_K1
            and self.num_samples * p1 < (1 << 31)
        )

    def _uses_triton_plan(self, dev: torch.device, plan_dtype: torch.dtype) -> bool:
        return (
            dev.type == "cuda"
            and plan_dtype in (torch.float32, torch.float64)
            and self._can_build_triton_csr()
        )

    def _clear_basis_plan(self, plan_dtype: torch.dtype) -> None:
        self._dense_basis_f64 = None
        self._block_basis_f64 = None
        self._bmm_meta = None
        self._block_meta = None
        self._block_win_np = None
        self._block_perm_np = None
        self._block_inv_perm_np = None
        self._plan_installed = False
        self._plan_dtype = plan_dtype
        self.register_buffer("dense_basis", None, persistent=False)
        self.register_buffer("block_basis", None, persistent=False)
        self.register_buffer("block_win_idx", None, persistent=False)
        self.register_buffer("block_perm", None, persistent=False)
        self.register_buffer("block_inv_perm", None, persistent=False)

    def _ensure_triton_tensors(
        self, dev: torch.device, acc_dtype: torch.dtype
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        idx_entry = self._triton_idx_cache.get(dev)
        val_key = (dev, acc_dtype)
        val_entry = self._triton_val_cache.get(val_key)
        if idx_entry is not None and val_entry is not None:
            col_i32, row_ptr, sample_idx = idx_entry
            basis_t, cp_basis = val_entry
            return col_i32, basis_t, row_ptr, sample_idx, cp_basis
        if (
            torch.compiler.is_compiling()
            and idx_entry is not None
            and acc_dtype == torch.float32
            and (dev, torch.float64) in self._triton_val_cache
        ):
            col_i32, row_ptr, sample_idx = idx_entry
            b64, cpb64 = self._triton_val_cache[(dev, torch.float64)]
            return (
                col_i32,
                b64.to(dtype=torch.float32),
                row_ptr,
                sample_idx,
                cpb64.to(dtype=torch.float32),
            )
        if self._triton_csr_np is None:
            self._triton_csr_np = _build_triton_csr_np(
                self._col_indices_np, self._basis_vals_f64, self.num_ctrlpts
            )
        col_i32_np, row_ptr_np, sample_idx_np, cp_basis_f64 = self._triton_csr_np
        with torch.inference_mode(False):
            if idx_entry is None:
                col_i32 = _buffer_from_numpy(col_i32_np, dev)
                row_ptr = _buffer_from_numpy(row_ptr_np, dev)
                sample_idx = _buffer_from_numpy(sample_idx_np, dev)
                idx_entry = (col_i32, row_ptr, sample_idx)
                if dev.type != "meta":
                    self._triton_idx_cache[dev] = idx_entry
            else:
                col_i32, row_ptr, sample_idx = idx_entry
            if val_entry is None:
                if (
                    self.basis_vals.device == dev
                    and self.basis_vals.dtype == acc_dtype
                    and self.basis_vals.is_contiguous()
                    and not self.basis_vals.is_inference()
                ):
                    basis_t = self.basis_vals
                else:
                    basis_t = _buffer_from_numpy(self._basis_vals_f64, dev, acc_dtype)
                cp_basis = _buffer_from_numpy(cp_basis_f64, dev, acc_dtype)
                val_entry = (basis_t, cp_basis)
                if dev.type != "meta":
                    self._triton_val_cache[val_key] = val_entry
            else:
                basis_t, cp_basis = val_entry
        return col_i32, basis_t, row_ptr, sample_idx, cp_basis

    def _can_use_triton_compiled(self, dev: torch.device, acc_dtype: torch.dtype) -> bool:
        if not torch.compiler.is_compiling():
            return True
        if dev not in self._triton_idx_cache:
            return False
        if (dev, acc_dtype) in self._triton_val_cache:
            return True
        return acc_dtype == torch.float32 and (dev, torch.float64) in self._triton_val_cache

    def _install_cuda_curve_plan(self, dev: torch.device, dtype: torch.dtype) -> None:
        if should_keep_curve_basis(self.num_ctrlpts, self.num_samples, dtype):
            self._install_basis_plan(dev, dtype)
        else:
            self._clear_basis_plan(dtype)
        self._maybe_prewarm_triton(dev, dtype)

    def _maybe_prewarm_triton(self, dev: torch.device, buf_dtype: torch.dtype) -> None:
        if self._uses_triton_plan(dev, buf_dtype):
            self._ensure_triton_tensors(dev, buf_dtype)
            if (
                buf_dtype == torch.float32
                and self._basis_vals_f64.nbytes <= _TRITON_F64_PREWARM_MAX_BYTES
            ):
                self._ensure_triton_tensors(dev, torch.float64)

    def _install_basis_plan(self, dev: torch.device, buf_dtype: torch.dtype) -> None:
        (
            self._dense_basis_f64,
            self._block_basis_f64,
            self._bmm_meta,
            block_win_np,
            self._block_meta,
            block_perm_np,
            block_inv_perm_np,
        ) = _build_1d_basis_plan(
            self._col_indices_np,
            self._basis_vals_f64,
            self.num_ctrlpts,
            buf_dtype,
            self.block_basis_mode,
        )
        self._block_win_np = block_win_np
        self._block_perm_np = block_perm_np
        self._block_inv_perm_np = block_inv_perm_np
        self._plan_installed = True
        self._plan_dtype = buf_dtype
        self.register_buffer(
            "dense_basis",
            None
            if self._dense_basis_f64 is None
            else _buffer_from_numpy(self._dense_basis_f64, dev, buf_dtype),
            persistent=False,
        )
        _register_block_buffers(
            self, "", dev, buf_dtype, self._block_basis_f64,
            block_win_np, block_perm_np, block_inv_perm_np,
        )

    def _apply(self, fn: Any, recurse: bool = True) -> NurbsCurveLayer:
        self._fp64_basis.clear()
        super()._apply(fn, recurse=recurse)
        self._triton_idx_cache.clear()
        self._triton_val_cache.clear()
        self.merge_indices = _restore_int_buffer(self.merge_indices, self._merge_np)
        self.exact_indices = _restore_int_buffer(self.exact_indices, self._exact_np)
        self.anchor_indices = _restore_int_buffer(self.anchor_indices, self._anchor_np)
        self.col_indices = _restore_int_buffer(self.col_indices, self._col_indices_np)
        self.basis_vals = _restore_buffer_from_f64(self.basis_vals, self._basis_vals_f64)
        dev = self.basis_vals.device
        new_plan_dtype = _plan_dtype(self.basis_vals.dtype, self.out_dtype)
        if dev.type != "meta" and self.basis_vals.dtype != new_plan_dtype:
            self.basis_vals = _buffer_from_numpy(self._basis_vals_f64, dev, new_plan_dtype)
        if self._uses_triton_plan(dev, new_plan_dtype):
            self._install_cuda_curve_plan(dev, new_plan_dtype)
            return self
        if dev.type != "meta" and (
            not self._plan_installed
            or _auto_plan_changed(self.block_basis_mode, self._plan_dtype, new_plan_dtype)
        ):
            self._install_basis_plan(dev, new_plan_dtype)
            return self
        if self.dense_basis is not None and self._dense_basis_f64 is not None:
            self.dense_basis = _restore_plan_buffer(
                self.dense_basis, self._dense_basis_f64, new_plan_dtype
            )
        if self.block_basis is not None and self._block_basis_f64 is not None:
            self.block_basis = _restore_plan_buffer(
                self.block_basis, self._block_basis_f64, new_plan_dtype
            )
        if self.block_win_idx is not None and self._block_win_np is not None:
            self.block_win_idx = _restore_int_buffer(self.block_win_idx, self._block_win_np)
        if self.block_perm is not None and self._block_perm_np is not None:
            self.block_perm = _restore_int_buffer(self.block_perm, self._block_perm_np)
        if self.block_inv_perm is not None and self._block_inv_perm_np is not None:
            self.block_inv_perm = _restore_int_buffer(self.block_inv_perm, self._block_inv_perm_np)
        return self

    def _contract_field_chunked(
        self, field: Tensor, basis: Tensor, idx: Tensor, guard_autocast: bool = False,
    ) -> Tensor:
        m = self.num_samples
        n_ctrl = self.num_ctrlpts
        k1 = self.deriv_order + 1
        if m == 0:
            shape = (
                (*field.shape[:-2], 0, field.shape[-1])
                if self.deriv_order == 0
                else (*field.shape[:-2], 0, k1, field.shape[-1])
            )
            return field.new_empty(shape)
        chunk_m = max(1, _DENSE_BASIS_MAX_ELEMS // max(1, n_ctrl * k1))
        chunks: list[Tensor] = []
        for s in range(0, m, chunk_m):
            e = min(m, s + chunk_m)
            # Each sample has distinct local columns. Scatter assigns each
            # coefficient once, including zeros and orders above the degree.
            local = basis[s:e]
            dense = local.new_zeros((e - s, k1, n_ctrl))
            dense.scatter_(2, idx[s:e, None, :].expand_as(local), local)
            dense = dense.flatten(0, 1)
            chunks.append(_contract_dense_1d(dense, field, n_ctrl, e - s, k1, guard_autocast))
        if len(chunks) == 1:
            return chunks[0]
        return torch.cat(chunks, dim=-2 if self.deriv_order == 0 else -3)

    def _contract_field(
        self, field: Tensor, guard_autocast: bool = False,
        on_backward: Callable[[str, str | None, str | None], None] | None = None,
    ) -> Tensor:
        acc_dtype = field.dtype
        dev = field.device
        k1 = self.deriv_order + 1
        reason = _triton_fallback_reason(
            field, self.num_ctrlpts, self.num_samples, k1, self.degree + 1,
            has_basis_plan=(
                dev == self.basis_vals.device and acc_dtype == self._plan_dtype
                and (self.dense_basis is not None or self.block_basis is not None)
            ),
        )
        if reason is None and not self._can_use_triton_compiled(dev, acc_dtype):
            reason = "compiled_plan_unavailable"
        if on_backward is not None and field.requires_grad and torch.is_grad_enabled():
            # A distinct edge keeps hooks off shared leaves and unrelated calls.
            field = field.view_as(field)
            triton_early_exit = reason is None and (field.numel() == 0 or self.num_samples == 0)

            def report(grad: Tensor) -> None:
                if triton_early_exit:
                    on_backward("empty", "empty_input", _TRITON_IMPORT_FAILURE)
                elif backend == "triton" and torch._C._functorch.is_legacy_batchedtensor(grad):
                    on_backward("dense", "legacy_batched_grad", _TRITON_IMPORT_FAILURE)
                else:
                    on_backward(backend, reason, _TRITON_IMPORT_FAILURE)

            field.register_hook(report)
        if reason is None:
            backend = "triton"
            col_i32, basis_t, row_ptr, sample_idx, cp_basis = self._ensure_triton_tensors(
                dev, acc_dtype
            )
            return _contract_triton_1d(
                field,
                col_i32,
                basis_t,
                row_ptr,
                sample_idx,
                cp_basis,
                self.num_ctrlpts,
                self.num_samples,
                k1,
                self.degree + 1,
            )
        if self.dense_basis is not None:
            backend = "dense"
            dense = _select_buf(self, self.dense_basis, "_dense_basis_f64", dev, acc_dtype)
            return _contract_dense_1d(
                dense, field, self.num_ctrlpts, self.num_samples, k1, guard_autocast
            )

        if self.block_basis is not None:
            backend = "block"
            bb = _select_buf(self, self.block_basis, "_block_basis_f64", dev, acc_dtype)
            perm = (
                None
                if self.block_perm is None
                else (self.block_perm if self.block_perm.device == dev else self.block_perm.to(device=dev))
            )
            inv_perm = (
                None
                if self.block_inv_perm is None
                else (
                    self.block_inv_perm
                    if self.block_inv_perm.device == dev
                    else self.block_inv_perm.to(device=dev)
                )
            )
            if self._bmm_meta is not None and self.block_win_idx is not None:
                win_flat = (
                    self.block_win_idx
                    if self.block_win_idx.device == dev
                    else self.block_win_idx.to(device=dev)
                )
                if _is_functorch_tensor(field):
                    return _contract_bmm_plain(
                        field, bb, win_flat, inv_perm, self.num_samples, k1, self._bmm_meta
                    )
                # The packed BMM basis is also a sequence of equal-width
                # blocks when samples are ordered and no padding was needed.
                kernel = _BlockBandedBmmFwd
                if (
                    dev.type == "cpu"
                    and field.numel() > self.num_ctrlpts * field.shape[-1]
                    and perm is None
                    and self._bmm_meta[0] * self._bmm_meta[1] == self.num_samples
                ):
                    kernel = _CpuBlockBmm
                out = kernel.apply(
                    field, bb, win_flat, perm, inv_perm, self.num_samples, k1, self._bmm_meta
                )
                # AOT otherwise restrides cotangents with an unbatched copy_,
                # which cannot accept is_grads_batched=True vectors.
                if dev.type == "cpu" and torch.compiler.is_compiling():
                    return out.contiguous()
                return out
            if self._block_meta is not None:
                if _is_functorch_tensor(field):
                    return _contract_block_plain(
                        field, bb, self.num_samples, k1, self._block_meta, inv_perm
                    )
                return _BlockBandedCurveFwd.apply(
                    field, bb, perm, inv_perm, self.num_samples, k1, self._block_meta
                )

        backend = "banded"
        if (dev, acc_dtype) in self._triton_val_cache:
            basis = self._triton_val_cache[(dev, acc_dtype)][0]
        elif acc_dtype == torch.float32 and (dev, torch.float64) in self._triton_val_cache:
            basis = self._triton_val_cache[(dev, torch.float64)][0].to(dtype=torch.float32)
        else:
            basis = _select_buf(self, self.basis_vals, "_basis_vals_f64", dev, acc_dtype)
        idx = self.col_indices if self.col_indices.device == dev else self.col_indices.to(device=dev)
        if _is_functorch_tensor(field):
            gathered = field[..., idx, :]
            if self.deriv_order == 0:
                return torch.einsum("mj,...mjd->...md", basis[:, 0, :], gathered)
            return torch.einsum("mkj,...mjd->...mkd", basis, gathered)
        if _is_mps_deterministic(dev) or (
            dev.type == "cuda" and torch.are_deterministic_algorithms_enabled()
        ):
            backend = "dense_chunked"
            return self._contract_field_chunked(field, basis, idx, guard_autocast)
        return _BandedCurveChunkedFwd.apply(field, basis, idx, k1)

    def forward(
        self, ctrlpts: Tensor, weights: Tensor | None = None, *,
        on_backward: Callable[[str, str | None, str | None], None] | None = None,
    ) -> Tensor:
        """Optionally report (backend, fallback reason, Triton import failure) in eager backward."""
        dev = ctrlpts.device
        if dev.type in ("cpu", "cuda", "mps") and torch.is_autocast_enabled(dev.type):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return self._forward_acc(ctrlpts, weights, True, on_backward)
        return self._forward_acc(ctrlpts, weights, False, on_backward)

    def _forward_acc(
        self, ctrlpts: Tensor, weights: Tensor | None = None, guard_autocast: bool = False,
        on_backward: Callable[[str, str | None, str | None], None] | None = None,
    ) -> Tensor:
        if ctrlpts.ndim < 2:
            raise ValueError(f"expected ctrlpts with ndim >= 2, got shape {tuple(ctrlpts.shape)}")
        if ctrlpts.shape[-2] != self.num_ctrlpts:
            raise ValueError(
                f"expected ctrlpts.shape[-2] == {self.num_ctrlpts}, got {ctrlpts.shape[-2]}"
            )
        ctrl_w, acc_dtype, ret_dtype = _prepare_controls(ctrlpts, weights, self.out_dtype)
        if weights is None:
            out = self._contract_field(ctrl_w, guard_autocast, on_backward)
            return out if out.dtype == ret_dtype else out.to(dtype=ret_dtype)

        if weights.ndim < 1:
            raise ValueError(f"expected weights with ndim >= 1, got shape {tuple(weights.shape)}")
        if weights.shape[-1] != self.num_ctrlpts:
            raise ValueError(
                f"expected weights.shape[-1] == {self.num_ctrlpts}, got {weights.shape[-1]}"
            )
        if self.validate_weights:
            _validate_positive_weights_torch(weights)
        w_w = weights if weights.dtype == acc_dtype else weights.to(dtype=acc_dtype)
        w_exp = _normalize_weights_torch(w_w, -1).unsqueeze(-1)
        ctrl_b, w_b = _broadcast_ctrl_and_weight(ctrl_w, w_exp, 2)
        rows = self.anchor_indices.to(device=ctrl_b.device)
        exact = self.exact_indices.to(device=ctrl_b.device)
        local = None
        if rows.numel():
            local = self._anchor_curve(ctrl_b, w_b, rows, guard_autocast)
        if exact.shape[1]:
            if _is_mps_deterministic(ctrl_b.device):
                values = torch.stack([ctrl_b[..., i, :] for i in self._exact_cols], -2)
            else:
                values = ctrl_b.index_select(-2, exact[1])
            if local is None:
                local = values
                if self._all_local:
                    local = local + w_b[..., :0, :].sum(-2, keepdim=True)
            elif self.deriv_order:
                local = local.flatten(-3, -2).index_copy(-2, exact[0], values).reshape_as(local)
            elif self._all_local and self._exact_prefix:
                local = torch.cat((values, local), dim=-2)
            else:
                local = torch.cat((local, values), dim=-2)
                if self._all_local:
                    merge = self.merge_indices.to(device=ctrl_b.device)
                    local = torch.empty_like(local).index_copy(-2, merge, local)
        if self._all_local:
            assert local is not None
            res = local
            if on_backward is not None and res.requires_grad:
                def report(grad: Tensor) -> None:
                    on_backward("banded", "local_anchor", _TRITON_IMPORT_FAILURE)

                res.register_hook(report)
        else:
            origin = _curve_box_origin(ctrl_b)
            homog = torch.cat([(ctrl_b - origin) * w_b, w_b], dim=-1)
            out_h = self._contract_field(homog, guard_autocast, on_backward)
            res = self._curve_quotient(out_h, origin)
            if local is not None:
                merge = self.merge_indices.to(device=ctrl_b.device)
                axis = -3 if self.deriv_order else -2
                if _is_compiling() or torch._C._functorch.is_functorch_wrapped_tensor(res):
                    res = res.index_copy(axis, merge, local)
                else:
                    res.index_copy_(axis, merge, local)
        return res if res.dtype == ret_dtype else res.to(dtype=ret_dtype)

    def _anchor_curve(
        self, ctrl: Tensor, weights: Tensor, rows: Tensor, guard_autocast: bool,
    ) -> Tensor:
        basis = _select_buf(self, self.basis_vals, "_basis_vals_f64", ctrl.device, ctrl.dtype)
        if rows.numel() != self.num_samples:
            basis = basis.index_select(0, rows)
        width = self.degree + 1
        deterministic = _is_mps_deterministic(ctrl.device)
        if self._shared_start is not None and not deterministic:
            start = self._shared_start
            points = ctrl[..., start:start + width, :].unsqueeze(-3)
            w = weights[..., start:start + width, :].unsqueeze(-3)
            choice = (basis[:, 0] * w.detach()[..., 0]).argmax(-1, keepdim=True)
            origin = _safe_curve_origin(points, points.detach().transpose(-3, -2))
            relative = (points - origin) * w
            homog = torch.cat([relative, w.expand(*relative.shape[:-1], 1)], dim=-1)
            if _is_compiling() or _is_functorch_tensor(homog):
                out_h = _anchor_sum(basis[:, 0], homog)
            else:
                out_h = _contract_dense_1d(basis[:, 0], homog, width, rows.numel(), 1, guard_autocast)
            select = choice.expand(*choice.shape[:-1], ctrl.shape[-1] + 1)
            out_h = out_h.gather(-3, select.unsqueeze(-3)).squeeze(-3)
            origin = origin.squeeze(-2).gather(-2, select[..., :-1])
            return self._curve_quotient(out_h, origin)
        if deterministic:
            points = torch.stack([ctrl[..., i:i + width, :] for i in self._anchor_starts], -3)
            w = torch.stack([weights[..., i:i + width, :] for i in self._anchor_starts], -3)
        else:
            columns = self.col_indices.to(device=ctrl.device)
            if rows.numel() != self.num_samples:
                columns = columns.index_select(0, rows)
            points = ctrl[..., columns, :]
            w = weights[..., columns, :]
        choice = (basis[:, 0] * w.detach()[..., 0]).argmax(-1, keepdim=True)
        origin = points.detach().gather(-2, choice.unsqueeze(-1).expand(*choice.shape, ctrl.shape[-1]))
        origin = _safe_curve_origin(points, origin)
        homog = torch.cat([(points - origin) * w, w], dim=-1)
        if _is_compiling() or _is_functorch_tensor(homog):
            out_h = _anchor_sum(basis, homog)
        elif guard_autocast:
            batch_basis = basis.expand(*homog.shape[:-2], *basis.shape[-2:])
            product = _AnchorBmm.apply(batch_basis.flatten(0, -3), homog.flatten(0, -3))
            out_h = product.reshape(*homog.shape[:-2], *product.shape[-2:])
        else:
            out_h = torch.matmul(basis, homog)
        if not self.deriv_order:
            out_h = out_h.squeeze(-2)
        return self._curve_quotient(out_h, origin.squeeze(-2))

    def _curve_quotient(self, out_h: Tensor, origin: Tensor) -> Tensor:
        if not self.deriv_order:
            return out_h[..., :-1] / out_h[..., -1:] + origin
        result = _leibniz_derivs_torch(out_h[..., :-1], out_h[..., -1], self.deriv_order)
        return result + torch.nn.functional.pad(origin.unsqueeze(-2), (0, 0, 0, self.deriv_order))


def _anchor_runs(
    rows: np.ndarray, indices: np.ndarray, basis: np.ndarray, exact: int,
) -> list[tuple[int, int, int]]:
    dominant = indices[rows, basis[rows].argmax(1)]
    cuts = np.flatnonzero(np.diff(dominant)) + 1
    if cuts.size > 7:
        return []
    bounds = sorted({0, exact, rows.size, *cuts.tolist()})
    return [(a, b, int(dominant[a])) for a, b in zip(bounds, bounds[1:])]


def _surface_rows(
    u: np.ndarray, v: np.ndarray, grid: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pu, pv = u.max(axis=1), v.max(axis=1)
    eu = (pu == 1.0) & (np.count_nonzero(u, axis=1) == 1)
    ev = (pv == 1.0) & (np.count_nonzero(v, axis=1) == 1)
    if grid:
        return (
            np.flatnonzero(eu), np.flatnonzero(ev),
            np.flatnonzero((pu > 0.98) & ~eu), np.flatnonzero((pv > 0.98) & ~ev),
        )
    i = j = np.flatnonzero(pu * pv > 0.98)
    exact = eu[i] & ev[j]
    return i[exact], j[exact], i[~exact], j[~exact]


class NurbsSurfaceLayer(_FixedBasisLayer):
    rows_u: Tensor
    rows_v: Tensor
    exact_u: Tensor
    exact_v: Tensor
    exact_controls: Tensor
    anchor_controls: Tensor
    anchor_basis: Tensor
    merge_indices: Tensor
    _scatter_basis: Tensor | None
    _scatter_windows: Tensor | None
    _scatter_order: Tensor | None
    u_indices: Tensor
    u_vals: Tensor
    v_indices: Tensor
    v_vals: Tensor
    u_dense: Tensor | None
    v_dense: Tensor | None
    u_block_basis: Tensor | None
    v_block_basis: Tensor | None
    u_block_win_idx: Tensor | None
    v_block_win_idx: Tensor | None
    u_block_perm: Tensor | None
    u_block_inv_perm: Tensor | None
    v_block_perm: Tensor | None
    v_block_inv_perm: Tensor | None

    def __init__(
        self,
        knots_u: npt.ArrayLike,
        knots_v: npt.ArrayLike,
        degree_u: int,
        degree_v: int,
        us: npt.ArrayLike,
        vs: npt.ArrayLike,
        *,
        grid: bool = True,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
        validate_weights: bool = False,
        out_dtype: torch.dtype | None = None,
        block_basis: bool | Literal["auto"] = "auto",
    ) -> None:
        super().__init__()
        eff_dev = _resolve_device(device)
        validated_out = _validate_out_dtype_torch(out_dtype)
        validated_block = _validate_block_basis_mode(block_basis)
        buf_dtype = _plan_dtype(dtype, validated_out)
        u_idx_np, u_vals_np, nu = _extract_banded_basis(knots_u, degree_u, us, 0)
        v_idx_np, v_vals_np, nv = _extract_surface_v_basis(
            _as_f64_1d(knots_v), int(degree_v), _as_f64_1d(vs)
        )
        if not grid and u_idx_np.shape[0] != v_idx_np.shape[0]:
            raise ValueError(
                f"scattered surface layer requires len(us) == len(vs), got {u_idx_np.shape[0]} vs {v_idx_np.shape[0]}"
            )
        self.degree_u = int(degree_u)
        self.degree_v = int(degree_v)
        self.num_ctrlpts_u = int(nu)
        self.num_ctrlpts_v = int(nv)
        self.num_samples_u = int(u_idx_np.shape[0])
        self.num_samples_v = int(v_idx_np.shape[0])
        self.grid = bool(grid)
        self.validate_weights = bool(validate_weights)
        self.out_dtype = validated_out
        self.block_basis_mode = validated_block
        self._u_indices_np = u_idx_np
        self._v_indices_np = v_idx_np
        self._u_vals_f64 = np.ascontiguousarray(u_vals_np[:, 0, :], dtype=np.float64)
        self._v_vals_f64 = np.ascontiguousarray(v_vals_np[:, 0, :], dtype=np.float64)
        self._u_block_win_np: np.ndarray | None = None
        self._u_block_perm_np: np.ndarray | None = None
        self._u_block_inv_perm_np: np.ndarray | None = None
        self._v_block_win_np: np.ndarray | None = None
        self._v_block_perm_np: np.ndarray | None = None
        self._v_block_inv_perm_np: np.ndarray | None = None
        self.register_buffer(
            "u_indices", _buffer_from_numpy(u_idx_np, eff_dev), persistent=False
        )
        self.register_buffer(
            "u_vals",
            _buffer_from_numpy(self._u_vals_f64, eff_dev, buf_dtype),
            persistent=False,
        )
        self.register_buffer(
            "v_indices", _buffer_from_numpy(v_idx_np, eff_dev), persistent=False
        )
        self.register_buffer(
            "v_vals",
            _buffer_from_numpy(self._v_vals_f64, eff_dev, buf_dtype),
            persistent=False,
        )
        self._install_surface_rows(eff_dev, buf_dtype)
        self._install_grid_plans(self.u_vals.device, buf_dtype)

        self.register_buffer("_scatter_basis", None, persistent=False)
        self.register_buffer("_scatter_windows", None, persistent=False)
        self.register_buffer("_scatter_order", None, persistent=False)
        if not self.grid:
            self._install_scatter_basis()

    def _install_surface_rows(self, dev: torch.device, dtype: torch.dtype) -> None:
        u, v = self._u_vals_f64, self._v_vals_f64
        ui, vi = self._u_indices_np, self._v_indices_np
        a, b, i, j = _surface_rows(u, v, self.grid)
        self._sample_count = self.num_samples_u * (self.num_samples_v if self.grid else 1)
        self._u_starts = ui[:, 0].tolist()
        self._v_starts = vi[:, 0].tolist()
        exact_u, exact_v = ui[a, u[a].argmax(1)], vi[b, v[b].argmax(1)]
        if self.grid:
            self._surface_indices = {
                "exact_u": exact_u, "exact_v": exact_v,
                "rows_u": np.concatenate((a, i)), "rows_v": np.concatenate((b, j)),
            }
            self._exact_u, self._exact_v = exact_u.tolist(), exact_v.tolist()
            self._candidate_u = ui[self._surface_indices["rows_u"], 0].tolist()
            self._candidate_v = vi[self._surface_indices["rows_v"], 0].tolist()
            self._shared_patch = len(set(self._candidate_u)) == len(set(self._candidate_v)) == 1
            self._runs_u: list[tuple[int, int, int]] = []
            self._runs_v: list[tuple[int, int, int]] = []
            count = len(self._candidate_u) * len(self._candidate_v) - a.size * b.size
            if count >= 4096 and self.num_ctrlpts_u * self.num_ctrlpts_v <= 256:
                self._runs_u = _anchor_runs(self._surface_indices["rows_u"], ui, u, a.size)
                self._runs_v = _anchor_runs(self._surface_indices["rows_v"], vi, v, b.size)
                if count < 1024 * len(self._runs_u) * len(self._runs_v):
                    self._runs_u, self._runs_v = [], []
        else:
            nv = self.num_ctrlpts_v
            exact = exact_u * nv + exact_v
            columns = ui[i, :, None] * nv + vi[j, None, :]
            width = u.shape[1] * v.shape[1]
            self._anchor_basis_f64 = (u[i, :, None] * v[j, None, :]).reshape(i.size, width)
            self._exact_flat = exact.tolist()
            self._anchor_starts = list(zip(ui[i, 0].tolist(), vi[j, 0].tolist(), strict=True))
            self._surface_indices = {
                "exact_controls": exact,
                "anchor_controls": columns.reshape(i.size, width),
                "merge_indices": np.concatenate((a, i)),
            }
            self.register_buffer(
                "anchor_basis", _buffer_from_numpy(self._anchor_basis_f64, dev, dtype), persistent=False
            )
        for name, indices in self._surface_indices.items():
            self.register_buffer(name, _buffer_from_numpy(indices, dev), persistent=False)

    def _install_scatter_basis(self) -> None:
        # Keep the original workload bounds and rebuild from FP64 on moves.
        # Check the actual packed storage separately before allocating it.
        dev, dtype = self.u_vals.device, self.u_vals.dtype
        m = self.num_samples_u
        n = self.num_ctrlpts_u * self.num_ctrlpts_v
        if (
            dev.type not in ("cpu", "mps")
            or dtype not in (torch.float32, torch.float64)
            or m < 1024
            or n > 256
            or m * n * self.u_vals.element_size() > 16 * 1024**2
        ):
            return
        # Group only identical support windows. Dense zeros outside a window
        # would spread NaN/Inf to unrelated samples and transpose gradients.
        first = self._u_indices_np[:, 0] * self.num_ctrlpts_v + self._v_indices_np[:, 0]
        counts = np.bincount(first, minlength=n)
        # A small fixed tile bounds padding for sparse and skewed windows.
        height = 16
        width = (self.degree_u + 1) * (self.degree_v + 1)
        blocks = (counts + height - 1) // height
        total = int(blocks.sum())
        size = total * height * width * self.u_vals.element_size() + 8 * (total * width + m)
        if size > 16 * 1024**2:
            return
        order = np.argsort(first, kind="stable")
        padding = blocks * height - counts
        slots = np.arange(m) + np.repeat(np.cumsum(padding) - padding, counts)
        inverse = np.empty_like(order)
        inverse[order] = slots
        starts = np.repeat(np.arange(n), blocks)
        offsets = (
            np.arange(self.degree_u + 1)[:, None] * self.num_ctrlpts_v
            + np.arange(self.degree_v + 1)
        )
        indices = starts[:, None] + offsets.reshape(1, -1)
        basis = np.zeros(
            (total * height, width), dtype=np.float64 if dtype == torch.float64 else np.float32
        )
        basis[inverse] = (self._u_vals_f64[:, :, None] * self._v_vals_f64[:, None, :]).reshape(m, width)
        with torch.inference_mode(False):
            self._scatter_basis = torch.from_numpy(basis.reshape(total, height, width)).to(device=dev)
            self._scatter_windows = torch.from_numpy(indices.ravel()).to(device=dev)
            self._scatter_order = torch.from_numpy(inverse).to(device=dev)

    def _scatter_rows(self, start: int, end: int, dtype: npt.DTypeLike) -> np.ndarray:
        basis = np.zeros((end - start, self.num_ctrlpts_u * self.num_ctrlpts_v), dtype=dtype)
        # Limit temporary products for deterministic MPS chunks.
        for offset in range(start, end, 1024):
            rows = slice(offset, min(offset + 1024, end))
            cols = (
                self._u_indices_np[rows, :, None] * self.num_ctrlpts_v
                + self._v_indices_np[rows, None, :]
            )
            values = self._u_vals_f64[rows, :, None] * self._v_vals_f64[rows, None, :]
            basis[np.arange(offset - start, rows.stop - start)[:, None, None], cols] = values
        return basis

    def _install_grid_plans(self, dev: torch.device, buf_dtype: torch.dtype) -> None:
        self._plan_dtype = buf_dtype
        if self.grid:
            (
                self._u_dense_f64,
                self._u_block_f64,
                self._u_bmm_meta,
                u_win_np,
                self._u_block_meta,
                u_perm_np,
                u_inv_perm_np,
            ) = _build_1d_basis_plan(
                self._u_indices_np,
                self._u_vals_f64[:, None, :],
                self.num_ctrlpts_u,
                buf_dtype,
                self.block_basis_mode,
            )
            (
                self._v_dense_f64,
                self._v_block_f64,
                self._v_bmm_meta,
                v_win_np,
                self._v_block_meta,
                v_perm_np,
                v_inv_perm_np,
            ) = _build_1d_basis_plan(
                self._v_indices_np,
                self._v_vals_f64[:, None, :],
                self.num_ctrlpts_v,
                buf_dtype,
                self.block_basis_mode,
            )
        else:
            self._u_dense_f64 = None
            self._u_block_f64 = None
            self._u_bmm_meta = None
            u_win_np = None
            self._u_block_meta = None
            u_perm_np = None
            u_inv_perm_np = None
            self._v_dense_f64 = None
            self._v_block_f64 = None
            self._v_bmm_meta = None
            v_win_np = None
            self._v_block_meta = None
            v_perm_np = None
            v_inv_perm_np = None
        self._u_block_win_np = u_win_np
        self._u_block_perm_np = u_perm_np
        self._u_block_inv_perm_np = u_inv_perm_np
        self._v_block_win_np = v_win_np
        self._v_block_perm_np = v_perm_np
        self._v_block_inv_perm_np = v_inv_perm_np
        self.register_buffer(
            "u_dense",
            None
            if self._u_dense_f64 is None
            else _buffer_from_numpy(self._u_dense_f64, dev, buf_dtype),
            persistent=False,
        )
        self.register_buffer(
            "v_dense",
            None
            if self._v_dense_f64 is None
            else _buffer_from_numpy(self._v_dense_f64, dev, buf_dtype),
            persistent=False,
        )
        _register_block_buffers(
            self, "u_", dev, buf_dtype, self._u_block_f64, u_win_np, u_perm_np, u_inv_perm_np,
        )
        _register_block_buffers(
            self, "v_", dev, buf_dtype, self._v_block_f64, v_win_np, v_perm_np, v_inv_perm_np,
        )

    def _apply(self, fn: Any, recurse: bool = True) -> NurbsSurfaceLayer:
        # Avoid casting or transferring a cache that may exceed the new budget.
        self._scatter_basis = None
        self._scatter_windows = None
        self._scatter_order = None
        self._fp64_basis.clear()
        super()._apply(fn, recurse=recurse)
        self.u_indices = _restore_int_buffer(self.u_indices, self._u_indices_np)
        self.v_indices = _restore_int_buffer(self.v_indices, self._v_indices_np)
        self.u_vals = _restore_buffer_from_f64(self.u_vals, self._u_vals_f64)
        self.v_vals = _restore_buffer_from_f64(self.v_vals, self._v_vals_f64)
        dev = self.u_vals.device
        new_plan_dtype = _plan_dtype(self.u_vals.dtype, self.out_dtype)
        if dev.type != "meta" and self.u_vals.dtype != new_plan_dtype:
            self.u_vals = _buffer_from_numpy(self._u_vals_f64, dev, new_plan_dtype)
            self.v_vals = _buffer_from_numpy(self._v_vals_f64, dev, new_plan_dtype)
        for name, indices in self._surface_indices.items():
            setattr(self, name, _restore_int_buffer(getattr(self, name), indices))
        if not self.grid:
            self.anchor_basis = _restore_plan_buffer(
                self.anchor_basis, self._anchor_basis_f64, new_plan_dtype
            )
            self._install_scatter_basis()
            return self
        if (
            dev.type != "meta"
            and _auto_plan_changed(self.block_basis_mode, self._plan_dtype, new_plan_dtype)
        ):
            self._install_grid_plans(dev, new_plan_dtype)
            return self
        if self.u_dense is not None and self._u_dense_f64 is not None:
            self.u_dense = _restore_plan_buffer(
                self.u_dense, self._u_dense_f64, new_plan_dtype
            )
        if self.v_dense is not None and self._v_dense_f64 is not None:
            self.v_dense = _restore_plan_buffer(
                self.v_dense, self._v_dense_f64, new_plan_dtype
            )
        if self.u_block_basis is not None and self._u_block_f64 is not None:
            self.u_block_basis = _restore_plan_buffer(
                self.u_block_basis, self._u_block_f64, new_plan_dtype
            )
        if self.v_block_basis is not None and self._v_block_f64 is not None:
            self.v_block_basis = _restore_plan_buffer(
                self.v_block_basis, self._v_block_f64, new_plan_dtype
            )
        if self.u_block_win_idx is not None and self._u_block_win_np is not None:
            self.u_block_win_idx = _restore_int_buffer(self.u_block_win_idx, self._u_block_win_np)
        if self.u_block_perm is not None and self._u_block_perm_np is not None:
            self.u_block_perm = _restore_int_buffer(self.u_block_perm, self._u_block_perm_np)
        if self.u_block_inv_perm is not None and self._u_block_inv_perm_np is not None:
            self.u_block_inv_perm = _restore_int_buffer(
                self.u_block_inv_perm, self._u_block_inv_perm_np
            )
        if self.v_block_win_idx is not None and self._v_block_win_np is not None:
            self.v_block_win_idx = _restore_int_buffer(self.v_block_win_idx, self._v_block_win_np)
        if self.v_block_perm is not None and self._v_block_perm_np is not None:
            self.v_block_perm = _restore_int_buffer(self.v_block_perm, self._v_block_perm_np)
        if self.v_block_inv_perm is not None and self._v_block_inv_perm_np is not None:
            self.v_block_inv_perm = _restore_int_buffer(
                self.v_block_inv_perm, self._v_block_inv_perm_np
            )
        return self

    def _contract_axis_1d(self, axis: str, field: Tensor, guard_autocast: bool = False) -> Tensor:
        dev = field.device
        dtype = field.dtype
        if axis == "u":
            dense_buf, dense_attr = self.u_dense, "_u_dense_f64"
            blk_buf, blk_attr = self.u_block_basis, "_u_block_f64"
            bmm_meta, win_buf, blk_meta = (
                self._u_bmm_meta,
                self.u_block_win_idx,
                self._u_block_meta,
            )
            blk_perm, blk_inv_perm = self.u_block_perm, self.u_block_inv_perm
            val_buf, val_attr = self.u_vals, "_u_vals_f64"
            idx_buf, idx_attr = self.u_indices, "_u_indices_np"
            n_ctrl, n_samples = self.num_ctrlpts_u, self.num_samples_u
        else:
            dense_buf, dense_attr = self.v_dense, "_v_dense_f64"
            blk_buf, blk_attr = self.v_block_basis, "_v_block_f64"
            bmm_meta, win_buf, blk_meta = (
                self._v_bmm_meta,
                self.v_block_win_idx,
                self._v_block_meta,
            )
            blk_perm, blk_inv_perm = self.v_block_perm, self.v_block_inv_perm
            val_buf, val_attr = self.v_vals, "_v_vals_f64"
            idx_buf, idx_attr = self.v_indices, "_v_indices_np"
            n_ctrl, n_samples = self.num_ctrlpts_v, self.num_samples_v

        if dense_buf is not None:
            dense = _select_buf(self, dense_buf, dense_attr, dev, dtype)
            return _contract_dense_1d(dense, field, n_ctrl, n_samples, 1, guard_autocast)
        if blk_buf is not None:
            bb = _select_buf(self, blk_buf, blk_attr, dev, dtype)
            perm = (
                None
                if blk_perm is None
                else (blk_perm if blk_perm.device == dev else blk_perm.to(device=dev))
            )
            inv_perm = (
                None
                if blk_inv_perm is None
                else (blk_inv_perm if blk_inv_perm.device == dev else blk_inv_perm.to(device=dev))
            )
            if bmm_meta is not None and win_buf is not None:
                win_flat = win_buf if win_buf.device == dev else win_buf.to(device=dev)
                if _is_functorch_tensor(field):
                    return _contract_bmm_plain(field, bb, win_flat, inv_perm, n_samples, 1, bmm_meta)
                return _BlockBandedBmmFwd.apply(
                    field, bb, win_flat, perm, inv_perm, n_samples, 1, bmm_meta
                )
            if blk_meta is not None:
                if _is_functorch_tensor(field):
                    return _contract_block_plain(field, bb, n_samples, 1, blk_meta, inv_perm)
                return _BlockBandedCurveFwd.apply(field, bb, perm, inv_perm, n_samples, 1, blk_meta)
        if _is_mps_deterministic(dev):
            return _contract_axis_chunked(
                getattr(self, idx_attr), getattr(self, val_attr), n_ctrl, field, guard_autocast
            )
        vals = _select_buf(self, val_buf, val_attr, dev, dtype).unsqueeze(1)
        idx = idx_buf if idx_buf.device == dev else idx_buf.to(device=dev)
        if _is_functorch_tensor(field):
            gathered = field[..., idx, :]
            return torch.einsum("mj,...mjd->...md", vals[:, 0, :], gathered)
        return _BandedCurveChunkedFwd.apply(field, vals, idx, 1)

    def _contract_scattered_chunked(self, field: Tensor, guard_autocast: bool = False) -> Tensor:
        m = self.num_samples_u
        nu = self.num_ctrlpts_u
        nv = self.num_ctrlpts_v
        n_flat = nu * nv
        dim = field.shape[-1]
        batch_shape = field.shape[:-3]
        if m == 0:
            return field.new_empty((*batch_shape, 0, dim))
        dev = field.device
        dtype = field.dtype
        flat_field = field.reshape(*batch_shape, n_flat, dim)
        chunk_m = max(1, _DENSE_BASIS_MAX_ELEMS // max(1, n_flat))
        chunks: list[Tensor] = []
        for s in range(0, m, chunk_m):
            e = min(m, s + chunk_m)
            dense_np = self._scatter_rows(s, e, np.float64)
            dense = _buffer_from_numpy(dense_np, dev, dtype)
            chunks.append(_matmul_left2d_no_autocast(dense, flat_field, guard_autocast))
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-2)

    def _contract_tensor(self, field: Tensor, guard_autocast: bool = False) -> Tensor:
        dev = field.device
        dtype = field.dtype
        if self.grid and self.u_dense is not None and self.v_dense is not None:
            u_mat = _select_buf(self, self.u_dense, "_u_dense_f64", dev, dtype)
            v_mat = _select_buf(self, self.v_dense, "_v_dense_f64", dev, dtype)
            dim = field.shape[-1]
            if field.ndim == 3:
                if self.num_ctrlpts_u * self.num_samples_v <= self.num_samples_u * self.num_ctrlpts_v:
                    tmp = _matmul_left2d_no_autocast(v_mat, field, guard_autocast)
                    return _matmul_left2d_no_autocast(
                        u_mat, tmp.flatten(-2), guard_autocast
                    ).unflatten(-1, (self.num_samples_v, dim))
                tmp = _matmul_left2d_no_autocast(
                    u_mat, field.flatten(-2), guard_autocast
                ).unflatten(-1, (self.num_ctrlpts_v, dim))
                return _matmul_left2d_no_autocast(v_mat, tmp, guard_autocast)
            batch = field.shape[:-3]
            n_batch = len(batch)
            if self.num_ctrlpts_u * self.num_samples_v <= self.num_samples_u * self.num_ctrlpts_v:
                t1 = _mm_no_autocast(
                    field.transpose(-2, -1).reshape(-1, self.num_ctrlpts_v),
                    v_mat.T,
                    guard_autocast,
                ).reshape(*batch, self.num_ctrlpts_u, dim, self.num_samples_v)
                t2 = _mm_no_autocast(
                    t1.movedim(-3, -1).reshape(-1, self.num_ctrlpts_u), u_mat.T, guard_autocast
                ).reshape(*batch, dim, self.num_samples_v, self.num_samples_u)
                return t2.permute(*range(n_batch), n_batch + 2, n_batch + 1, n_batch)
            t1 = _mm_no_autocast(
                field.movedim(-3, -1).reshape(-1, self.num_ctrlpts_u), u_mat.T, guard_autocast
            ).reshape(*batch, self.num_ctrlpts_v, dim, self.num_samples_u)
            t2 = _mm_no_autocast(
                t1.movedim(-3, -1).reshape(-1, self.num_ctrlpts_v), v_mat.T, guard_autocast
            ).reshape(*batch, dim, self.num_samples_u, self.num_samples_v)
            return t2.movedim(-3, -1)

        if self.grid:
            dim = field.shape[-1]
            if self.num_ctrlpts_u * self.num_samples_v <= self.num_samples_u * self.num_ctrlpts_v:
                tmp = self._contract_axis_1d("v", field, guard_autocast)
                return self._contract_axis_1d("u", tmp.flatten(-2), guard_autocast).unflatten(
                    -1, (self.num_samples_v, dim)
                )
            tmp = self._contract_axis_1d("u", field.flatten(-2), guard_autocast).unflatten(
                -1, (self.num_ctrlpts_v, dim)
            )
            return self._contract_axis_1d("v", tmp, guard_autocast)

        if _is_mps_deterministic(dev):
            return self._contract_scattered_chunked(field, guard_autocast)

        basis = self._scatter_basis
        if (
            basis is not None
            and basis.device == dev
            and basis.dtype == dtype
            and not guard_autocast
            and field.numel()
            # Bound the gathered windows and padded product for large batches.
            and (
                basis.shape[0] * (basis.shape[1] + basis.shape[2])
                * (field.numel() // (self.num_ctrlpts_u * self.num_ctrlpts_v))
                * field.element_size()
            ) <= 16 * 1024**2
        ):
            assert self._scatter_windows is not None and self._scatter_order is not None
            # Fold batch and coordinates into columns so each window is read once.
            flat = field.flatten(-3, -2).movedim(-2, 0)
            gathered = flat.reshape(flat.shape[0], -1).index_select(0, self._scatter_windows)
            blocks = gathered.view(basis.shape[0], basis.shape[2], -1)
            out = torch.bmm(basis, blocks).flatten(0, 1).index_select(0, self._scatter_order)
            return out.reshape(self.num_samples_u, *flat.shape[1:]).movedim(0, -2)

        u_idx = self.u_indices if self.u_indices.device == dev else self.u_indices.to(device=dev)
        v_idx = self.v_indices if self.v_indices.device == dev else self.v_indices.to(device=dev)
        u_val = _select_buf(self, self.u_vals, "_u_vals_f64", dev, dtype)
        v_val = _select_buf(self, self.v_vals, "_v_vals_f64", dev, dtype)
        if can_use_triton_scattered_surface(
            field, u_val.shape[1], v_val.shape[1], u_val.shape[0]
        ):
            return triton_scattered_surface_eval(field, u_val, v_val, u_idx, v_idx)
        flat_idx = u_idx.unsqueeze(-1) * self.num_ctrlpts_v + v_idx.unsqueeze(-2)
        if _is_functorch_tensor(field):
            batch_shape = field.shape[:-3]
            dim = field.shape[-1]
            flat_field = field.reshape(*batch_shape, self.num_ctrlpts_u * self.num_ctrlpts_v, dim)
            gath = flat_field[..., flat_idx, :]
            return torch.einsum("ma,mb,...mabd->...md", u_val, v_val, gath)
        return _ScatteredSurfaceChunkedFwd.apply(field, u_val, v_val, flat_idx)

    def _stack_surface_patches(self, field: Tensor, starts: list[tuple[int, int]]) -> Tensor:
        return torch.stack([
            field[..., i:i + self.degree_u + 1, j:j + self.degree_v + 1, :].flatten(-3, -2)
            for i, j in starts
        ], -3)

    def _anchor_surface(self, ctrl: Tensor, weights: Tensor, guard_autocast: bool) -> Tensor:
        basis = _select_buf(self, self.anchor_basis, "_anchor_basis_f64", ctrl.device, ctrl.dtype)
        if _is_mps_deterministic(ctrl.device):
            points = self._stack_surface_patches(ctrl, self._anchor_starts)
            w = self._stack_surface_patches(weights, self._anchor_starts)
        else:
            columns = self.anchor_controls.to(device=ctrl.device)
            points = ctrl.flatten(-3, -2)[..., columns, :]
            w = weights.flatten(-3, -2)[..., columns, :]
        return self._local_quotient(points, w, basis, guard_autocast)

    @staticmethod
    def _local_quotient(points: Tensor, w: Tensor, basis: Tensor, guard_autocast: bool) -> Tensor:
        magnitude = w.detach()[..., 0].abs()
        weighted = basis * w.detach()[..., 0]
        choice = weighted.argmax(-1, keepdim=True)
        patch = points.detach().expand(*choice.shape[:-1], *points.shape[-2:])
        origin = patch.gather(-2, choice.unsqueeze(-1).expand(*choice.shape, points.shape[-1]))
        mass = weighted.abs().sum(-1, keepdim=True)
        basis = torch.where(magnitude > mass, weighted.abs() / mass, basis)
        extreme = points.detach().abs() > torch.finfo(points.dtype).max / 8
        boost = torch.where(extreme.any(-1, True).any(-2, True), 4.0, 1.0).to(points.dtype)
        scale = boost * boost
        origin = origin / scale
        w = w / torch.maximum(magnitude, mass).unsqueeze(-1) * boost
        homog = torch.cat([(points / scale - origin) * w, w], dim=-1)
        if _is_compiling() or _is_functorch_tensor(homog):
            out = (basis.unsqueeze(-1) * homog).sum(-2)
        else:
            batch = basis.expand(*homog.shape[:-1]).reshape(-1, 1, basis.shape[-1])
            field = homog.flatten(0, -3)
            product = _AnchorBmm.apply(batch, field) if guard_autocast else torch.bmm(batch, field)
            out = product.reshape(*homog.shape[:-2], homog.shape[-1])
        return (out[..., :-1] / out[..., -1:] + origin.squeeze(-2)) * scale.squeeze(-2)

    def _transformed_surface(self, field: Tensor) -> Tensor:
        u = _select_buf(self, self.u_vals, "_u_vals_f64", field.device, field.dtype)
        v = _select_buf(self, self.v_vals, "_v_vals_f64", field.device, field.dtype)
        ui = self.u_indices.to(device=field.device)
        vi = self.v_indices.to(device=field.device)
        deterministic = _is_mps_deterministic(field.device) and self._sample_count > 0
        if self.grid:
            v_first = self.num_samples_u * self.num_ctrlpts_v > self.num_ctrlpts_u * self.num_samples_v
            if v_first:
                field = field.transpose(-3, -2)
                u, v, ui, vi = v, u, vi, ui
            if deterministic:
                first, second = (self._v_starts, self._u_starts) if v_first else (self._u_starts, self._v_starts)
                rows = torch.stack([field[..., i:i + u.shape[1], :, :] for i in first], -4)
            else:
                rows = field[..., ui, :, :]
            tmp = (rows * u[..., None, None]).sum(-3)
            if deterministic:
                cols = torch.stack([tmp[..., j:j + v.shape[1], :] for j in second], -3)
            else:
                cols = tmp[..., vi, :]
            out = (cols * v[..., None]).sum(-2)
            return out.transpose(-3, -2) if v_first else out
        if deterministic:
            starts = list(zip(self._u_starts, self._v_starts, strict=True))
            patches = self._stack_surface_patches(field, starts)
            basis = (u[:, :, None] * v[:, None, :]).flatten(1)
            return (patches * basis[..., None]).sum(-2)
        cols = (ui[:, :, None] * self.num_ctrlpts_v + vi[:, None, :]).flatten(1)
        basis = (u[:, :, None] * v[:, None, :]).flatten(1)
        return (field.flatten(-3, -2)[..., cols, :] * basis[..., None]).sum(-2)

    def _can_factor_anchors(self, ctrl: Tensor, w: Tensor) -> bool:
        """Each peak exceeds .98², so even fourfold contrast preserves its dominance."""
        if (
            not self._runs_u or not self._runs_v
            or self.u_dense is None or self.v_dense is None
            or ctrl.device.type not in ("cpu", "mps")
            or (ctrl.device.type == "mps" and not self.validate_weights)
            or _is_compiling() or _is_functorch_tensor(ctrl) or _is_functorch_tensor(w)
        ):
            return False
        weights = w.detach()
        safe = ((weights >= 0.5) & (weights <= 2.0)).all()
        return bool(safe & (ctrl.detach().abs() <= torch.finfo(ctrl.dtype).max / 16).all())

    def _factored_anchors(
        self, ctrl: Tensor, w: Tensor, ru: Tensor, rv: Tensor, guard: bool,
        values: list[Tensor], indices: list[Tensor],
    ) -> tuple[Tensor, Tensor]:
        u = _select_buf(self, self.u_dense, "_u_dense_f64", ctrl.device, ctrl.dtype).index_select(0, ru)
        v = _select_buf(self, self.v_dense, "_v_dense_f64", ctrl.device, ctrl.dtype).index_select(0, rv)
        for a, b, i in self._runs_u:
            for c, d, j in self._runs_v:
                if b <= len(self._exact_u) and d <= len(self._exact_v):
                    continue
                origin = ctrl[..., i:i + 1, j:j + 1, :].detach()
                scaled = w / w[..., i:i + 1, j:j + 1, :].detach()
                field = torch.cat([(ctrl - origin) * scaled, scaled], -1)
                if self.num_ctrlpts_u * (d - c) <= (b - a) * self.num_ctrlpts_v:
                    tmp = _matmul_left2d_no_autocast(v[c:d], field, guard)
                    out = _matmul_left2d_no_autocast(u[a:b], tmp.flatten(-2), guard)
                    out = out.unflatten(-1, (d - c, field.shape[-1]))
                else:
                    tmp = _matmul_left2d_no_autocast(u[a:b], field.flatten(-2), guard)
                    tmp = tmp.unflatten(-1, (self.num_ctrlpts_v, field.shape[-1]))
                    out = _matmul_left2d_no_autocast(v[c:d], tmp, guard)
                values.append((out[..., :-1] / out[..., -1:] + origin).flatten(-3, -2))
                indices.append((ru[a:b, None] * self.num_samples_v + rv[c:d]).flatten())
        return torch.cat(values, -2), torch.cat(indices)

    def _grid_anchors(
        self, ctrl: Tensor, w: Tensor, guard_autocast: bool,
    ) -> tuple[Tensor | None, Tensor | None]:
        dev = ctrl.device
        ru, rv = self.rows_u.to(dev), self.rows_v.to(dev)
        if not ru.numel() or not rv.numel():
            return None, None
        eu, ev = len(self._exact_u), len(self._exact_v)
        deterministic = _is_mps_deterministic(dev)
        values, indices = [], []
        if eu and ev:
            if deterministic and eu * self.num_ctrlpts_v <= self.num_ctrlpts_u * ev:
                rows = torch.stack([ctrl[..., i, :, :] for i in self._exact_u], -3)
                exact = torch.stack([rows[..., j, :] for j in self._exact_v], -2)
            elif deterministic:
                cols = torch.stack([ctrl[..., j, :] for j in self._exact_v], -2)
                exact = torch.stack([cols[..., i, :, :] for i in self._exact_u], -3)
            else:
                exact = ctrl[..., self.exact_u.to(dev)[:, None], self.exact_v.to(dev), :]
            if eu * ev == self._sample_count:
                return (exact + w[..., :1, :1, :] * 0.0).flatten(-3, -2), None
            values.append(exact.flatten(-3, -2))
            indices.append((ru[:eu, None] * self.num_samples_v + rv[:ev]).flatten())
            if eu == ru.numel() and ev == rv.numel():
                return values[0], indices[0]
        if self._can_factor_anchors(ctrl, w):
            return self._factored_anchors(ctrl, w, ru, rv, guard_autocast, values, indices)
        u = _select_buf(self, self.u_vals, "_u_vals_f64", dev, ctrl.dtype)
        v = _select_buf(self, self.v_vals, "_v_vals_f64", dev, ctrl.dtype)
        ui, vi = self.u_indices.to(dev), self.v_indices.to(dev)
        width = u.shape[1] * v.shape[1]
        tile = max(1, 65_536 // width)
        for lo, hi, left in ((eu, ru.numel(), 0), (0, eu, ev)):
            n = rv.numel() - left
            count = (hi - lo) * n
            for offset in range(0, count, tile):
                stop = min(count, offset + tile)
                pair = torch.arange(offset, stop, device=dev)
                a, b = ru[lo + pair // n], rv[left + pair % n]
                basis = (u[a, :, None] * v[b, None, :]).flatten(1)
                if self._shared_patch:
                    i, j = self._candidate_u[0], self._candidate_v[0]
                    patch = (..., slice(i, i + u.shape[1]), slice(j, j + v.shape[1]), slice(None))
                    points = ctrl[patch].flatten(-3, -2).unsqueeze(-3)
                    weights = w[patch].flatten(-3, -2).unsqueeze(-3)
                elif deterministic:
                    starts = [(self._candidate_u[lo + k // n], self._candidate_v[left + k % n])
                              for k in range(offset, stop)]
                    points = self._stack_surface_patches(ctrl, starts)
                    weights = self._stack_surface_patches(w, starts)
                else:
                    columns = (ui[a, :, None] * self.num_ctrlpts_v + vi[b, None, :]).flatten(1)
                    points = ctrl.flatten(-3, -2)[..., columns, :]
                    weights = w.flatten(-3, -2)[..., columns, :]
                values.append(self._local_quotient(points, weights, basis, guard_autocast))
                indices.append(a * self.num_samples_v + b)
        return torch.cat(values, -2), torch.cat(indices)

    def _rational_surface(self, ctrl: Tensor, w: Tensor, guard_autocast: bool) -> Tensor:
        if self.grid:
            local, merge = self._grid_anchors(ctrl, w, guard_autocast)
        else:
            local = self._scatter_anchors(ctrl, w, guard_autocast)
            merge = self.merge_indices.to(ctrl.device)
        if local is not None and local.shape[-2] == self._sample_count:
            result = local if merge is None else torch.empty_like(local).index_copy(-2, merge, local)
        else:
            points = ctrl.flatten(-3, -2)
            origin = _safe_curve_origin(points, _curve_box_origin(points))
            homog = torch.cat([(ctrl - origin.unsqueeze(-2)) * w, w], dim=-1)
            if guard_autocast and (_is_compiling() or _is_functorch_tensor(homog)):
                out = self._transformed_surface(homog)
            else:
                out = self._contract_tensor(homog, guard_autocast)
            result = out[..., :-1] / out[..., -1:] + (origin.unsqueeze(-2) if self.grid else origin)
            if local is None:
                return result
            if self.grid:
                result = result.flatten(-3, -2)
            assert merge is not None
            if _is_compiling() or _is_functorch_tensor(result):
                result = result.index_copy(-2, merge, local)
            else:
                result.index_copy_(-2, merge, local)
        if self.grid:
            return result.unflatten(-2, (self.num_samples_u, self.num_samples_v))
        return result

    def _scatter_anchors(self, ctrl: Tensor, w: Tensor, guard_autocast: bool) -> Tensor | None:
        local = None
        if self._exact_flat:
            flat = ctrl.flatten(-3, -2)
            if _is_mps_deterministic(ctrl.device):
                local = torch.stack([flat[..., i, :] for i in self._exact_flat], -2)
            else:
                local = flat.index_select(-2, self.exact_controls.to(device=ctrl.device))
        if self._anchor_starts:
            near = self._anchor_surface(ctrl, w, guard_autocast)
            local = near if local is None else torch.cat((local, near), -2)
        if local is not None and not self._anchor_starts and local.shape[-2] == self._sample_count:
            return local + w[..., :1, 0, :] * 0.0
        return local

    def forward(self, ctrlpts: Tensor, weights: Tensor | None = None) -> Tensor:
        dev = ctrlpts.device
        if dev.type in ("cpu", "cuda", "mps") and torch.is_autocast_enabled(dev.type):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return self._forward_acc(ctrlpts, weights, True)
        return self._forward_acc(ctrlpts, weights, False)

    def _forward_acc(
        self, ctrlpts: Tensor, weights: Tensor | None = None, guard_autocast: bool = False
    ) -> Tensor:
        if ctrlpts.ndim < 3:
            raise ValueError(f"expected ctrlpts with ndim >= 3, got shape {tuple(ctrlpts.shape)}")
        if ctrlpts.shape[-3] != self.num_ctrlpts_u or ctrlpts.shape[-2] != self.num_ctrlpts_v:
            raise ValueError(
                f"expected ctrlpts.shape[-3:-1] == ({self.num_ctrlpts_u}, {self.num_ctrlpts_v}), "
                f"got ({ctrlpts.shape[-3]}, {ctrlpts.shape[-2]})"
            )
        ctrl_w, acc_dtype, ret_dtype = _prepare_controls(ctrlpts, weights, self.out_dtype)
        if weights is None:
            out = self._contract_tensor(ctrl_w, guard_autocast)
            return out if out.dtype == ret_dtype else out.to(dtype=ret_dtype)

        if weights.ndim < 2:
            raise ValueError(f"expected weights with ndim >= 2, got shape {tuple(weights.shape)}")
        if weights.shape[-2] != self.num_ctrlpts_u or weights.shape[-1] != self.num_ctrlpts_v:
            raise ValueError(
                f"expected weights.shape[-2:] == ({self.num_ctrlpts_u}, {self.num_ctrlpts_v}), "
                f"got ({weights.shape[-2]}, {weights.shape[-1]})"
            )
        if self.validate_weights:
            _validate_positive_weights_torch(weights)
        w_w = weights if weights.dtype == acc_dtype else weights.to(dtype=acc_dtype)
        w_exp = _normalize_weights_torch(w_w, (-2, -1)).unsqueeze(-1)
        ctrl_b, w_b = _broadcast_ctrl_and_weight(ctrl_w, w_exp, 3)
        res = self._rational_surface(ctrl_b, w_b, guard_autocast)
        return res if res.dtype == ret_dtype else res.to(dtype=ret_dtype)
