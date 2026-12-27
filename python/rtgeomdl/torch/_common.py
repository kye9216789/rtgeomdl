from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

from rtgeomdl._core import NurbsError, basis_matrix_csr
from rtgeomdl._diff_common import (
    extract_banded_basis as _extract_banded_basis_np,
    snap_params_to_domain as _snap_params_to_domain_np,
)
from rtgeomdl.interop import hodograph_matrix as _interop_hodograph_matrix

try:
    from torch.compiler import is_compiling as _is_compiling
except ImportError:
    from torch._dynamo import is_compiling as _is_compiling

_DENSE_BASIS_MAX_CTRL_F32 = 256
# The measured CPU crossover for 256 controls and three jet rows is near
# 768 samples. Bound the automatic dense buffer to 2.25 MiB in FP32.
_DENSE_BASIS_MAX_ELEMS_F32 = 589_824
_DENSE_BASIS_FORCED_MAX_ELEMS = 4_194_304
_BLOCK_BASIS_MAX_ELEMS = 2_097_152
_BLOCK_BASIS_MAX_BLOCKS = 64
_BLOCK_BASIS_TARGET_WIDTH = 48
_BLOCK_BASIS_TARGET_ROWS = 384
_BMM_BWD_CHUNK_TARGET_BYTES_CUDA = 8 * 1024 * 1024
_BMM_BWD_CHUNK_TARGET_BYTES_HOST = 64 * 1024 * 1024
_BMM_BWD_MAX_CHUNKS = 4


def _to_f64_numpy(tensor: Tensor) -> np.ndarray:
    return np.ascontiguousarray(tensor.detach().cpu().to(dtype=torch.float64).numpy())


def _snapshot_f64(array: np.ndarray, source: Tensor) -> np.ndarray:
    """Keep forward values when a contiguous conversion still borrows tensor storage."""
    # A device/dtype conversion or a NumPy-owned contiguous buffer already
    # isolates the values. Torch version counters miss external NumPy writes.
    if source.dtype != torch.float64 or source.device.type != "cpu":
        return array
    # Batch reshaping can leave a view of a new, contiguous NumPy allocation.
    if array.flags.owndata or (isinstance(array.base, np.ndarray) and array.base.flags.owndata):
        return array
    return array.copy()


def _from_numpy_device_dtype(
    arr: np.ndarray, device: torch.device, dtype: torch.dtype
) -> Tensor:
    writable = np.array(
        arr,
        dtype=np.float64,
        order="C",
        copy=not (arr.flags.c_contiguous and arr.flags.writeable),
    )
    return torch.from_numpy(writable).to(dtype=dtype).to(device=device)


def _from_numpy_like(arr: np.ndarray, ref: Tensor) -> Tensor:
    return _from_numpy_device_dtype(arr, ref.device, ref.dtype)


def _promote_dtypes(*tensors: Tensor | None) -> torch.dtype:
    dtype: torch.dtype | None = None
    for t in tensors:
        if t is None:
            continue
        if t.is_complex() or t.dtype == torch.bool:
            raise TypeError(f"expected real numeric tensor dtype, got {t.dtype}")
        dtype = t.dtype if dtype is None else torch.promote_types(dtype, t.dtype)
    assert dtype is not None
    if not dtype.is_floating_point:
        return torch.get_default_dtype()
    return dtype


def _accum_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return dtype


def _validate_out_dtype_torch(out_dtype: torch.dtype | None) -> torch.dtype | None:
    if out_dtype is None:
        return None
    if not isinstance(out_dtype, torch.dtype) or not out_dtype.is_floating_point or out_dtype.is_complex:
        raise TypeError(f"expected floating-point torch.dtype for out_dtype, got {out_dtype!r}")
    return out_dtype


def _require_same_device(primary: Tensor, *named: tuple[str, Tensor | None]) -> torch.device:
    dev = primary.device
    for name, tensor in named:
        if tensor is not None and tensor.device != dev:
            raise ValueError(
                f"expected `{name}` on device {dev}, got {tensor.device}"
            )
    return dev


def _as_f64_1d(values: npt.ArrayLike) -> np.ndarray:
    if isinstance(values, Tensor):
        return _to_f64_numpy(values).reshape(-1)
    return np.ascontiguousarray(values, dtype=np.float64).reshape(-1)


def _as_f64_nd(values: npt.ArrayLike, name: str) -> np.ndarray:
    if isinstance(values, Tensor):
        if values.is_complex() or values.dtype == torch.bool:
            raise TypeError(f"expected real numeric dtype for `{name}`, got {values.dtype}")
        if values.ndim < 1:
            raise ValueError(f"expected `{name}` with ndim >= 1, got shape {tuple(values.shape)}")
        return _to_f64_numpy(values)
    raw = np.asarray(values)
    if np.issubdtype(raw.dtype, np.complexfloating) or raw.dtype == np.bool_:
        raise TypeError(f"expected real numeric dtype for `{name}`, got {raw.dtype}")
    if raw.ndim < 1:
        raise ValueError(f"expected `{name}` with ndim >= 1, got shape {raw.shape}")
    return np.ascontiguousarray(raw, dtype=np.float64)


def _extract_banded_basis(
    knots: npt.ArrayLike,
    degree: int,
    params: npt.ArrayLike,
    deriv_order: int = 0,
) -> tuple[np.ndarray, np.ndarray, int]:
    return _extract_banded_basis_np(_as_f64_1d(knots), degree, _as_f64_1d(params), deriv_order)


def _resolve_device(device: torch.device | str | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if hasattr(torch, "get_default_device"):
        return torch.get_default_device()
    return torch.empty(0).device


def _reject_higher_order_autograd(op_name: str, alternative: str | None = None) -> None:
    if torch.is_grad_enabled():
        msg = (
            f"rtgeomdl.torch.{op_name} is a Tier 2 host-bridged op and supports 1st-order "
            "autograd only (create_graph=True is not supported)"
        )
        if alternative is not None:
            msg += f"; use {alternative} for higher-order differentiation"
        raise NotImplementedError(msg)


def _validate_positive_weights_torch(weights: Tensor) -> None:
    if torch.compiler.is_compiling():
        raise RuntimeError(
            "validate_weights=True requires a host check and is incompatible with torch.compile; "
            "set validate_weights=False and enforce w > 0 via parameterization such as F.softplus(raw_w) + 1e-4"
        )
    if _is_functorch_tensor(weights):
        raise RuntimeError(
            "validate_weights=True requires a host check and is incompatible with torch.func transforms (vmap/jvp); "
            "set validate_weights=False and enforce w > 0 via parameterization such as F.softplus(raw_w) + 1e-4"
        )
    if (
        weights.device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.is_current_stream_capturing()
    ):
        raise RuntimeError(
            "validate_weights=True requires a host sync and is incompatible with CUDA Graph capture; "
            "set validate_weights=False and enforce w > 0 via parameterization such as F.softplus(raw_w) + 1e-4"
        )
    if weights.numel() == 0:
        return
    lo, hi = torch.aminmax(weights)
    if not bool(((lo > 0) & torch.isfinite(hi)).item()):
        raise ValueError("rational weights must be strictly positive and finite")


def basis_matrix_torch_csr(
    knots: npt.ArrayLike,
    degree: int,
    params: npt.ArrayLike,
    *,
    order: int = 0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> Tensor:
    eff_dev = _resolve_device(device)
    if eff_dev.type == "mps":
        raise NotImplementedError(
            "PyTorch does not support sparse CSR tensors on MPS; use device='cpu' "
            "or dense NurbsCurveLayer/NurbsSurfaceLayer on MPS"
        )
    if (
        eff_dev.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.is_current_stream_capturing()
    ):
        raise RuntimeError(
            "PyTorch CUDA sparse CSR tensors do not support CUDA Graph stream capture; "
            "use dense NurbsCurveLayer/NurbsSurfaceLayer instead"
        )
    kv = _as_f64_1d(knots)
    u = _as_f64_1d(params)
    data, indices, indptr, shape = basis_matrix_csr(kv, degree, u, order)
    crow = torch.from_numpy(np.ascontiguousarray(indptr, dtype=np.int64))
    col = torch.from_numpy(np.ascontiguousarray(indices, dtype=np.int64))
    val = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float64)).to(dtype=dtype)
    return torch.sparse_csr_tensor(
        crow, col, val, size=shape, dtype=dtype, device=eff_dev, check_invariants=False
    )


_STANDARD_TORCH_FLOAT_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)
_CSR_TORCH_FLOAT_DTYPES = (torch.float32, torch.float64)


def _normalize_knots_input_torch(knots: npt.ArrayLike | Tensor) -> npt.ArrayLike:
    if isinstance(knots, Tensor):
        if knots.dtype == torch.bool or knots.is_complex():
            raise TypeError(f"expected real numeric dtype for `knots`, got {knots.dtype}")
        if knots.ndim != 1:
            raise ValueError(f"expected 1D `knots`, got shape {tuple(knots.shape)}")
        if knots.device.type == "meta":
            raise ValueError("cannot build hodograph matrix from meta-device `knots` tensor")
        return _to_f64_numpy(knots)
    return knots


def hodograph_matrix(
    knots: npt.ArrayLike | Tensor,
    degree: int,
    order: int = 1,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> Tensor:
    eff_dev = _resolve_device(device)
    if eff_dev.type == "meta":
        raise ValueError("rtgeomdl.torch.hodograph_matrix does not support meta device")
    if dtype is None:
        eff_dtype = torch.float32 if eff_dev.type == "mps" else torch.float64
    else:
        if not isinstance(dtype, torch.dtype) or dtype not in _STANDARD_TORCH_FLOAT_DTYPES:
            raise TypeError(
                f"expected standard floating-point torch.dtype (float16/bfloat16/float32/float64), got {dtype!r}"
            )
        eff_dtype = dtype
    if eff_dev.type == "mps" and eff_dtype == torch.float64:
        raise TypeError("MPS does not support float64 tensors; pass dtype=torch.float32")
    dense = _interop_hodograph_matrix(_normalize_knots_input_torch(knots), degree, order)
    return _from_numpy_device_dtype(dense, eff_dev, eff_dtype)


def hodograph_matrix_torch_csr(
    knots: npt.ArrayLike | Tensor,
    degree: int,
    order: int = 1,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> Tensor:
    eff_dev = _resolve_device(device)
    if eff_dev.type == "meta":
        raise ValueError("rtgeomdl.torch.hodograph_matrix_torch_csr does not support meta device")
    if not isinstance(dtype, torch.dtype) or dtype not in _CSR_TORCH_FLOAT_DTYPES:
        raise TypeError(
            f"expected torch.float32 or torch.float64 for sparse CSR hodograph matrix, got {dtype!r}"
        )
    if eff_dev.type == "mps":
        raise NotImplementedError(
            "PyTorch does not support sparse CSR tensors on MPS; use device='cpu' "
            "or dense rtgeomdl.torch.hodograph_matrix on MPS"
        )
    if (
        eff_dev.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.is_current_stream_capturing()
    ):
        raise RuntimeError(
            "PyTorch CUDA sparse CSR tensors do not support CUDA Graph stream capture; "
            "use dense rtgeomdl.torch.hodograph_matrix instead"
        )
    data, indices, indptr, shape = _interop_hodograph_matrix(
        _normalize_knots_input_torch(knots), degree, order, as_csr_tuple=True
    )
    crow = torch.from_numpy(np.ascontiguousarray(indptr, dtype=np.int64))
    col = torch.from_numpy(np.ascontiguousarray(indices, dtype=np.int64))
    val = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float64)).to(dtype=dtype)
    return torch.sparse_csr_tensor(
        crow, col, val, size=shape, dtype=dtype, device=eff_dev, check_invariants=False
    )


def _validate_block_basis_mode(block_basis: bool | Literal["auto"]) -> bool | Literal["auto"]:
    if block_basis == "auto" or type(block_basis) is bool:
        return block_basis
    raise ValueError(f"block_basis must be 'auto', True, or False, got {block_basis!r}")


def _autocast_disabled_active(dev: torch.device) -> bool:
    return dev.type in ("cpu", "cuda", "mps") and torch.is_autocast_enabled(dev.type)


def _dtype_eps_f64(dtype: torch.dtype) -> float | None:
    if dtype == torch.float64:
        return None
    if dtype == torch.bfloat16:
        return float(2.0**-7)
    if dtype.is_floating_point:
        return float(torch.finfo(dtype).eps)
    return None


def _snap_params_to_domain(
    u_f64: np.ndarray, knots_np: np.ndarray, degree: int, src_dtype: torch.dtype
) -> np.ndarray:
    return _snap_params_to_domain_np(u_f64, knots_np, degree, _dtype_eps_f64(src_dtype))


def _is_mps_deterministic(dev: torch.device) -> bool:
    return dev.type == "mps" and torch.are_deterministic_algorithms_enabled()


def _is_functorch_tensor(tensor: Tensor) -> bool:
    if _is_compiling():
        return bool(
            torch._C._functorch.peek_interpreter_stack() is not None
            or torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None
        )
    return bool(
        torch._C._functorch.is_batchedtensor(tensor)
        or torch._C._functorch.is_gradtrackingtensor(tensor)
        or torch._C._functorch.is_functorch_wrapped_tensor(tensor)
        or torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None
    )


def _broadcast_np_batch(
    p_np: np.ndarray, w_np: np.ndarray | None, ctrl_nd: int
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...] | None, bool]:
    p_batch = p_np.shape[:-ctrl_nd]
    if w_np is None:
        return p_batch, p_batch, None, True
    w_nd = ctrl_nd - 1
    if w_np.shape[-w_nd:] != p_np.shape[-ctrl_nd:-1]:
        raise NurbsError(
            f"weights control-point shape {w_np.shape[-w_nd:]} does not match "
            f"ctrlpts shape {p_np.shape[-ctrl_nd:-1]}"
        )
    w_batch = w_np.shape[:-w_nd]
    batch = np.broadcast_shapes(p_batch, w_batch)
    shared_w = all(d == 1 for d in w_batch)
    return batch, p_batch, w_batch, shared_w
