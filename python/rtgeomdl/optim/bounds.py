from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rtgeomdl._core import NurbsCurve
from rtgeomdl.interop import (
    _as_real_f64_1d,
    _require_nonneg_int,
    hodograph_matrix as _interop_hodograph_matrix,
)
from rtgeomdl.torch._common import (
    _STANDARD_TORCH_FLOAT_DTYPES,
    _accum_dtype,
    _autocast_disabled_active,
    _from_numpy_device_dtype,
    _is_functorch_tensor,
    _normalize_knots_input_torch,
    _promote_dtypes,
    _require_same_device,
    _resolve_device,
    _to_f64_numpy,
)


def _require_finite_real(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"expected real number for `{name}`, got {type(value).__name__}")
    out = float(value)
    if not -sys.float_info.max <= out <= sys.float_info.max:
        raise ValueError(f"`{name}` must be finite, got {out!r}")
    return out


def _require_pos_finite_real(value: float, name: str) -> float:
    out = _require_finite_real(value, name)
    if out <= 0.0:
        raise ValueError(f"`{name}` must be strictly positive, got {out!r}")
    return out


def _require_nonneg_finite_real(value: float, name: str) -> float:
    out = _require_finite_real(value, name)
    if out < 0.0:
        raise ValueError(f"`{name}` must be non-negative, got {out!r}")
    return out


def _resolve_optim_device_dtype(
    device: torch.device | str | None,
    dtype: torch.dtype | None,
    owner: str,
) -> tuple[torch.device, torch.dtype]:
    eff_dev = _resolve_device(device)
    if eff_dev.type == "meta":
        raise ValueError(f"{owner} does not support meta device")
    if dtype is None:
        default_dt = torch.get_default_dtype()
        eff_dtype = torch.float32 if eff_dev.type == "mps" else default_dt
    else:
        if not isinstance(dtype, torch.dtype) or dtype not in _STANDARD_TORCH_FLOAT_DTYPES:
            raise TypeError(
                f"expected standard floating-point torch.dtype (float16/bfloat16/float32/float64), got {dtype!r}"
            )
        eff_dtype = dtype
    if eff_dev.type == "mps" and eff_dtype == torch.float64:
        raise TypeError("MPS does not support float64 tensors; pass dtype=torch.float32")
    return eff_dev, eff_dtype


def _as_limit_f64_1d(values: npt.ArrayLike | Tensor, name: str) -> np.ndarray:
    if isinstance(values, Tensor):
        if values.dtype == torch.bool or values.is_complex():
            raise TypeError(f"expected real numeric dtype for `{name}`, got {values.dtype}")
        if values.ndim != 1:
            raise ValueError(f"expected 1D `{name}`, got shape {tuple(values.shape)}")
        if values.device.type == "meta":
            raise ValueError(f"cannot construct `{name}` from meta-device tensor")
        arr = _to_f64_numpy(values)
    else:
        arr = _as_real_f64_1d(values, name)
    if arr.shape[0] == 0:
        raise ValueError(f"`{name}` must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"`{name}` must contain only finite values")
    return arr


def _check_finite_in_dtype(arr_f64: np.ndarray, dtype: torch.dtype, name: str) -> None:
    if not np.all(np.isfinite(arr_f64)):
        raise ValueError(f"`{name}` must contain only finite values")
    if arr_f64.size == 0:
        return
    max_val = float(torch.finfo(dtype).max)
    if float(np.max(np.abs(arr_f64))) > max_val:
        raise ValueError(f"`{name}` overflows target dtype {dtype}")


def _restore_exact_from_f64(buf: Tensor, snap: np.ndarray, name: str) -> Tensor:
    if buf.device.type == "meta":
        return buf
    if buf.dtype in _STANDARD_TORCH_FLOAT_DTYPES:
        _check_finite_in_dtype(snap, buf.dtype, name)
        with torch.inference_mode(False):
            return torch.from_numpy(snap).to(dtype=buf.dtype).to(device=buf.device).clone()
    return buf


def _bezier_extraction_local(
    kv_f64: np.ndarray, deg: int, param_span: float
) -> tuple[np.ndarray, np.ndarray, int]:
    n = int(kv_f64.shape[0]) - deg - 1
    spans = [l for l in range(deg, n) if kv_f64[l + 1] > kv_f64[l]]
    n_spans = len(spans)
    eye_p = np.eye(deg + 1, dtype=np.float64)
    bez_mat = np.zeros((n_spans * (deg + 1), n), dtype=np.float64)
    inv_hs = np.empty(n_spans, dtype=np.float64)
    for si, l in enumerate(spans):
        h_raw = float(kv_f64[l + 1] - kv_f64[l])
        raw_loc = kv_f64[l - deg : l + deg + 2]
        with np.errstate(over="ignore", invalid="ignore"):
            diff = raw_loc[1 : 2 * deg + 1] - kv_f64[l]
        if not np.all(np.isfinite(diff)):
            diff = 0.5 * raw_loc[1 : 2 * deg + 1] - 0.5 * kv_f64[l]
        h_d = float(diff[deg])
        max_d = float(np.max(np.abs(diff)))
        exp_h = -math.frexp(h_d)[1]
        exp_max = 950 - math.frexp(max_d)[1] if max_d > 0.0 else exp_h
        exp = min(exp_h, exp_max)
        scaled = np.empty(2 * deg, dtype=np.float64)
        for j in range(2 * deg):
            scaled[j] = math.ldexp(float(diff[j]), exp)
        if not (scaled[deg] > scaled[deg - 1]):
            with np.errstate(over="ignore", invalid="ignore"):
                q = diff / h_d
            scaled = np.clip(q, -1e150, 1e150)
        local_kv = np.empty(2 * deg + 2, dtype=np.float64)
        local_kv[1 : 2 * deg + 1] = scaled
        local_kv[0] = local_kv[1]
        local_kv[2 * deg + 1] = local_kv[2 * deg]
        a = float(local_kv[deg])
        b = float(local_kv[deg + 1])
        mult_a = int(np.sum(local_kv[1 : deg + 1] == a))
        mult_b = int(np.sum(local_kv[deg + 1 : 2 * deg + 1] == b))
        to_ins = [a] * max(0, deg - mult_a) + [b] * max(0, deg - mult_b)
        c = NurbsCurve(deg, eye_p, local_kv)
        if to_ins:
            c = c.refine_knots(np.array(to_ins, dtype=np.float64))
        mid_span = int(np.searchsorted(c.knots, 0.5 * a + 0.5 * b, side="right")) - 1
        c0 = l - deg
        bez_mat[si * (deg + 1) : (si + 1) * (deg + 1), c0 : c0 + deg + 1] = c.ctrlpts[
            mid_span - deg : mid_span + 1
        ]
        inv_hs[si] = param_span / h_raw
    return (
        np.ascontiguousarray(bez_mat, dtype=np.float64),
        np.ascontiguousarray(inv_hs, dtype=np.float64),
        n_spans,
    )


def _merge_span_junctions(x: Tensor) -> Tensor:
    batch = x.shape[:-3]
    s = x.shape[-3]
    q = x.shape[-2]
    dof = x.shape[-1]
    if s <= 1 or q <= 1:
        return x.reshape(*batch, s * q, dof)
    head = x[..., :1, :-1, :].reshape(*batch, q - 1, dof)
    junc = torch.maximum(x[..., :-1, -1:, :], x[..., 1:, :1, :])
    if q > 2:
        mid = torch.cat([junc, x[..., 1:, 1:-1, :]], dim=-2).reshape(*batch, (s - 1) * (q - 1), dof)
    else:
        mid = junc.reshape(*batch, s - 1, dof)
    tail = x[..., -1:, -1:, :].reshape(*batch, 1, dof)
    return torch.cat([head, mid, tail], dim=-2)


def _align_duration_tensor(
    duration: Tensor,
    batch_shape: tuple[int, ...],
    trailing_ones: int,
    dev: torch.device,
    work_dtype: torch.dtype,
) -> Tensor:
    if duration.dtype == torch.bool or duration.is_complex():
        raise TypeError(f"expected real numeric dtype for `duration`, got {duration.dtype}")
    if duration.device != dev:
        raise ValueError(f"expected `duration` on device {dev}, got {duration.device}")
    t = duration if duration.dtype == work_dtype else duration.to(dtype=work_dtype)
    total_ndim = len(batch_shape) + trailing_ones
    if t.ndim == 0:
        return t.reshape((1,) * total_ndim)
    if t.ndim >= total_ndim and t.shape[-trailing_ones:] == (1,) * trailing_ones:
        try:
            torch.broadcast_shapes(t.shape[:-trailing_ones], batch_shape)
        except RuntimeError as exc:
            raise ValueError(
                f"expected `duration` broadcastable to batch {batch_shape} or (*batch, "
                f"{', '.join(['1'] * trailing_ones)}), got {tuple(duration.shape)}"
            ) from exc
        return t
    try:
        torch.broadcast_shapes(t.shape, batch_shape)
    except RuntimeError as exc:
        raise ValueError(
            f"expected `duration` broadcastable to batch {batch_shape} or (*batch, "
            f"{', '.join(['1'] * trailing_ones)}), got {tuple(duration.shape)}"
        ) from exc
    return t.reshape(*t.shape, *([1] * trailing_ones))


def _center_for_derivatives(cp: Tensor) -> Tensor:
    # D_k annihilates translations. Remove the common offset before the rounded
    # matrix product. The origin is arbitrary, so its derivative is unnecessary.
    x = cp.detach()
    # Preserve axes that already straddle zero.
    return cp - (x.amin(dim=-2, keepdim=True).clamp_min(0) + x.amax(dim=-2, keepdim=True).clamp_max(0))


class _SafeMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
        prod = a * b
        ok = torch.isfinite(prod)
        ctx.save_for_backward(a, b, ok)
        return torch.where(ok, prod, 0.0), ok

    @staticmethod
    def backward(ctx: Any, grad: Tensor, _mask: None) -> tuple[Tensor | None, Tensor | None]:
        a, b, ok = ctx.saved_tensors
        # Mask operands before multiplication, even for zero upstream gradients.
        grad = torch.where(ok, grad, 0.0)
        da = grad * torch.where(ok, b, 0.0) if ctx.needs_input_grad[0] else None
        db = grad * torch.where(ok, a, 0.0) if ctx.needs_input_grad[1] else None
        return da, db


class _SafePosDiv(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, num: Tensor, den: Tensor) -> tuple[Tensor, Tensor]:
        ratio = num / den
        ok = torch.isfinite(ratio) & torch.isfinite(den) & (den > 0.0)
        ctx.save_for_backward(num, den, ok)
        return torch.where(ok, ratio, 0.0), ok

    @staticmethod
    def backward(ctx: Any, grad: Tensor, _mask: None) -> tuple[Tensor | None, Tensor | None]:
        num, den, ok = ctx.saved_tensors
        safe_den = torch.where(ok, den, 1.0)
        grad = torch.where(ok, grad, 0.0)
        dn = grad / safe_den if ctx.needs_input_grad[0] else None
        dd = None
        if ctx.needs_input_grad[1]:
            ratio = torch.where(ok, num, 0.0) / safe_den
            dd = -grad * (ratio / safe_den)
        return dn, dd


def _safe_square(x: Tensor) -> tuple[Tensor, Tensor]:
    ok = torch.isfinite(x * x)
    safe = torch.where(ok, x, 0.0)
    return safe * safe, ok


def _safe_mul(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    # Keep native composition for forward-mode AD and torch.func transforms.
    transformed = _is_functorch_tensor(a) or _is_functorch_tensor(b)
    if not transformed and torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        return _SafeMul.apply(a, b)
    prod = a * b
    ok = torch.isfinite(prod)
    if transformed:
        return torch.where(ok, a, 0.0) * torch.where(ok, b, 0.0), ok
    return torch.where(ok, prod, 0.0), ok


def _safe_pos_div(num: Tensor, denom: Tensor) -> tuple[Tensor, Tensor]:
    transformed = _is_functorch_tensor(num) or _is_functorch_tensor(denom)
    if not transformed and torch.is_grad_enabled() and (num.requires_grad or denom.requires_grad):
        return _SafePosDiv.apply(num, denom)
    ratio = num / denom
    ok = torch.isfinite(ratio) & torch.isfinite(denom) & (denom > 0.0)
    if transformed:
        return torch.where(ok, num, 0.0) / torch.where(ok, denom, 1.0), ok
    return torch.where(ok, ratio, 0.0), ok


def _log_ratio(hi: Tensor, lo: Tensor) -> Tensor:
    finite = torch.isfinite(hi / lo)
    raw_diff = torch.log(hi) - torch.log(lo)
    delta_ratio = torch.where(finite, hi - lo, 0.0) / torch.where(finite, lo, 1.0)
    accurate = torch.where(finite, torch.log1p(delta_ratio), raw_diff)
    return accurate.detach() + (raw_diff - raw_diff.detach())


class ConvexHullBounds(nn.Module):
    D1: Tensor
    D2: Tensor
    D3: Tensor | None
    q_lower: Tensor
    q_upper: Tensor
    v_max: Tensor
    a_max: Tensor
    j_max: Tensor | None
    _bez_mat: Tensor
    _bez_inv_h: Tensor
    _param_span: Tensor

    def __init__(
        self,
        knots: npt.ArrayLike | Tensor,
        degree: int,
        q_lower: npt.ArrayLike | Tensor,
        q_upper: npt.ArrayLike | Tensor,
        v_max: npt.ArrayLike | Tensor,
        a_max: npt.ArrayLike | Tensor,
        *,
        j_max: npt.ArrayLike | Tensor | None = None,
        pos_margin: float = 0.0,
        vel_scale: float = 1.0,
        acc_scale: float = 1.0,
        jerk_scale: float = 1.0,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        eff_dev, eff_dtype = _resolve_optim_device_dtype(device, dtype, "ConvexHullBounds")
        deg = _require_nonneg_int(degree, "degree")
        if deg < 2:
            raise ValueError(f"ConvexHullBounds requires degree >= 2, got {deg}")
        if j_max is not None and deg < 3:
            raise ValueError(f"j_max requires degree >= 3, got {deg}")

        margin = _require_finite_real(pos_margin, "pos_margin")
        v_sc = _require_pos_finite_real(vel_scale, "vel_scale")
        a_sc = _require_pos_finite_real(acc_scale, "acc_scale")
        j_sc = _require_pos_finite_real(jerk_scale, "jerk_scale")

        kv_norm = _normalize_knots_input_torch(knots)
        kv_f64 = _as_real_f64_1d(kv_norm, "knots")
        d1_np = np.ascontiguousarray(_interop_hodograph_matrix(kv_f64, deg, 1), dtype=np.float64)
        d2_np = np.ascontiguousarray(_interop_hodograph_matrix(kv_f64, deg, 2), dtype=np.float64)
        _check_finite_in_dtype(d1_np, eff_dtype, "D1")
        _check_finite_in_dtype(d2_np, eff_dtype, "D2")

        d3_np: np.ndarray | None = None
        if j_max is not None:
            d3_np = np.ascontiguousarray(_interop_hodograph_matrix(kv_f64, deg, 3), dtype=np.float64)
            _check_finite_in_dtype(d3_np, eff_dtype, "D3")

        q_lo_np = np.ascontiguousarray(_as_limit_f64_1d(q_lower, "q_lower") + margin, dtype=np.float64)
        q_hi_np = np.ascontiguousarray(_as_limit_f64_1d(q_upper, "q_upper") - margin, dtype=np.float64)
        v_max_np = np.ascontiguousarray(_as_limit_f64_1d(v_max, "v_max") * v_sc, dtype=np.float64)
        a_max_np = np.ascontiguousarray(_as_limit_f64_1d(a_max, "a_max") * a_sc, dtype=np.float64)

        dof = int(q_lo_np.shape[0])
        if q_hi_np.shape[0] != dof or v_max_np.shape[0] != dof or a_max_np.shape[0] != dof:
            raise ValueError(
                f"bound vectors must share the same length: q_lower={q_lo_np.shape[0]}, "
                f"q_upper={q_hi_np.shape[0]}, v_max={v_max_np.shape[0]}, a_max={a_max_np.shape[0]}"
            )
        if not np.all(np.isfinite(q_lo_np)) or not np.all(np.isfinite(q_hi_np)):
            raise ValueError("effective q_lower/q_upper bounds overflowed after applying pos_margin")
        if np.any(q_lo_np > q_hi_np):
            raise ValueError("effective q_lower must be <= effective q_upper elementwise")
        if not np.all(np.isfinite(v_max_np)) or np.any(v_max_np < 0.0):
            raise ValueError("v_max must be finite and non-negative")
        if not np.all(np.isfinite(a_max_np)) or np.any(a_max_np < 0.0):
            raise ValueError("a_max must be finite and non-negative")

        j_max_np: np.ndarray | None = None
        if j_max is not None:
            j_max_np = np.ascontiguousarray(_as_limit_f64_1d(j_max, "j_max") * j_sc, dtype=np.float64)
            if j_max_np.shape[0] != dof:
                raise ValueError(f"j_max length ({j_max_np.shape[0]}) must match dof ({dof})")
            if not np.all(np.isfinite(j_max_np)) or np.any(j_max_np < 0.0):
                raise ValueError("j_max must be finite and non-negative")
            _check_finite_in_dtype(j_max_np, eff_dtype, "j_max")

        _check_finite_in_dtype(q_lo_np, eff_dtype, "q_lower")
        _check_finite_in_dtype(q_hi_np, eff_dtype, "q_upper")
        _check_finite_in_dtype(v_max_np, eff_dtype, "v_max")
        _check_finite_in_dtype(a_max_np, eff_dtype, "a_max")

        n_ctrl = int(d1_np.shape[1])
        param_span = float(kv_f64[n_ctrl] - kv_f64[deg])
        if not math.isfinite(param_span) or param_span <= 0.0:
            raise ValueError(f"knot parameter domain span must be positive and finite, got {param_span!r}")

        bez_mat_np, bez_inv_h_np, n_spans = _bezier_extraction_local(kv_f64, deg, param_span)
        bez_dtype = _accum_dtype(eff_dtype)
        param_span_np = np.array([param_span], dtype=np.float64)
        _check_finite_in_dtype(bez_mat_np, bez_dtype, "_bez_mat")
        _check_finite_in_dtype(bez_inv_h_np, bez_dtype, "_bez_inv_h")
        _check_finite_in_dtype(param_span_np, bez_dtype, "_param_span")

        self.degree = deg
        self.num_ctrlpts = n_ctrl
        self.dof = dof
        self.param_span = param_span
        self._num_spans = n_spans

        self._d1_f64 = d1_np.copy()
        self._d2_f64 = d2_np.copy()
        self._d3_f64 = d3_np.copy() if d3_np is not None else None
        self._q_lower_f64 = q_lo_np.copy()
        self._q_upper_f64 = q_hi_np.copy()
        self._v_max_f64 = v_max_np.copy()
        self._a_max_f64 = a_max_np.copy()
        self._j_max_f64 = j_max_np.copy() if j_max_np is not None else None
        self._bez_mat_f64 = bez_mat_np.copy()
        self._bez_inv_h_f64 = bez_inv_h_np.reshape(-1, 1, 1).copy()
        self._param_span_f64 = param_span_np.copy()
        self._exact_cache: dict[tuple[str, torch.device, torch.dtype], Tensor] = {}

        self.register_buffer("D1", _from_numpy_device_dtype(d1_np, eff_dev, eff_dtype).clone())
        self.register_buffer("D2", _from_numpy_device_dtype(d2_np, eff_dev, eff_dtype).clone())
        if d3_np is not None and j_max_np is not None:
            self.register_buffer("D3", _from_numpy_device_dtype(d3_np, eff_dev, eff_dtype).clone())
            self.register_buffer("j_max", _from_numpy_device_dtype(j_max_np, eff_dev, eff_dtype).clone())
        else:
            self.register_buffer("D3", None)
            self.register_buffer("j_max", None)
        self.register_buffer("q_lower", _from_numpy_device_dtype(q_lo_np, eff_dev, eff_dtype).clone())
        self.register_buffer("q_upper", _from_numpy_device_dtype(q_hi_np, eff_dev, eff_dtype).clone())
        self.register_buffer("v_max", _from_numpy_device_dtype(v_max_np, eff_dev, eff_dtype).clone())
        self.register_buffer("a_max", _from_numpy_device_dtype(a_max_np, eff_dev, eff_dtype).clone())
        self.register_buffer(
            "_bez_mat",
            _from_numpy_device_dtype(bez_mat_np, eff_dev, bez_dtype).clone(),
        )
        self.register_buffer(
            "_bez_inv_h",
            _from_numpy_device_dtype(self._bez_inv_h_f64, eff_dev, bez_dtype).clone(),
        )
        self.register_buffer(
            "_param_span",
            _from_numpy_device_dtype(param_span_np, eff_dev, bez_dtype).clone(),
        )

    def _sync_snapshots_from_buffers(self) -> None:
        if self.D1.device.type == "meta":
            return
        self._d1_f64 = _to_f64_numpy(self.D1).copy()
        self._d2_f64 = _to_f64_numpy(self.D2).copy()
        self._d3_f64 = _to_f64_numpy(self.D3).copy() if self.D3 is not None else None
        self._q_lower_f64 = _to_f64_numpy(self.q_lower).copy()
        self._q_upper_f64 = _to_f64_numpy(self.q_upper).copy()
        self._v_max_f64 = _to_f64_numpy(self.v_max).copy()
        self._a_max_f64 = _to_f64_numpy(self.a_max).copy()
        self._j_max_f64 = _to_f64_numpy(self.j_max).copy() if self.j_max is not None else None
        self._bez_mat_f64 = _to_f64_numpy(self._bez_mat).copy()
        self._bez_inv_h_f64 = _to_f64_numpy(self._bez_inv_h).copy()
        self._param_span_f64 = _to_f64_numpy(self._param_span).copy()
        self.param_span = float(self._param_span_f64[0])
        self._num_spans = int(self._bez_inv_h_f64.shape[0])
        self._exact_cache.clear()

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        self._sync_snapshots_from_buffers()

    def _apply(self, fn: Any, recurse: bool = True) -> ConvexHullBounds:
        with torch.inference_mode(False):
            probe = fn(self.D1.new_empty(()))
            if (
                isinstance(probe, Tensor)
                and probe.device.type != "meta"
                and probe.dtype in _STANDARD_TORCH_FLOAT_DTYPES
            ):
                target_dt = probe.dtype
                bez_dt = _accum_dtype(target_dt)
                _check_finite_in_dtype(self._d1_f64, target_dt, "D1")
                _check_finite_in_dtype(self._d2_f64, target_dt, "D2")
                if self.D3 is not None and self._d3_f64 is not None:
                    _check_finite_in_dtype(self._d3_f64, target_dt, "D3")
                _check_finite_in_dtype(self._q_lower_f64, target_dt, "q_lower")
                _check_finite_in_dtype(self._q_upper_f64, target_dt, "q_upper")
                _check_finite_in_dtype(self._v_max_f64, target_dt, "v_max")
                _check_finite_in_dtype(self._a_max_f64, target_dt, "a_max")
                if self.j_max is not None and self._j_max_f64 is not None:
                    _check_finite_in_dtype(self._j_max_f64, target_dt, "j_max")
                _check_finite_in_dtype(self._bez_mat_f64, bez_dt, "_bez_mat")
                _check_finite_in_dtype(self._bez_inv_h_f64, bez_dt, "_bez_inv_h")
                _check_finite_in_dtype(self._param_span_f64, bez_dt, "_param_span")
            super()._apply(fn, recurse=recurse)
            self._exact_cache.clear()
            self.D1 = _restore_exact_from_f64(self.D1, self._d1_f64, "D1")
            self.D2 = _restore_exact_from_f64(self.D2, self._d2_f64, "D2")
            if self.D3 is not None and self._d3_f64 is not None:
                self.D3 = _restore_exact_from_f64(self.D3, self._d3_f64, "D3")
            self.q_lower = _restore_exact_from_f64(self.q_lower, self._q_lower_f64, "q_lower")
            self.q_upper = _restore_exact_from_f64(self.q_upper, self._q_upper_f64, "q_upper")
            self.v_max = _restore_exact_from_f64(self.v_max, self._v_max_f64, "v_max")
            self.a_max = _restore_exact_from_f64(self.a_max, self._a_max_f64, "a_max")
            if self.j_max is not None and self._j_max_f64 is not None:
                self.j_max = _restore_exact_from_f64(self.j_max, self._j_max_f64, "j_max")
            if self._bez_mat.device.type != "meta" and self.D1.dtype in _STANDARD_TORCH_FLOAT_DTYPES:
                bez_dt = _accum_dtype(self.D1.dtype)
                self._bez_mat = (
                    torch.from_numpy(self._bez_mat_f64)
                    .to(dtype=bez_dt)
                    .to(device=self.D1.device)
                    .clone()
                )
                self._bez_inv_h = (
                    torch.from_numpy(self._bez_inv_h_f64)
                    .to(dtype=bez_dt)
                    .to(device=self.D1.device)
                    .clone()
                )
                self._param_span = (
                    torch.from_numpy(self._param_span_f64)
                    .to(dtype=bez_dt)
                    .to(device=self.D1.device)
                    .clone()
                )
        return self

    def warm_buffers(self, device: torch.device | str, dtype: torch.dtype) -> None:
        """Prime polynomial and rational buffers before capture.

        Move the module first. Pass the promoted input dtype, including any
        higher-precision weights or duration. Repeat after moving or reloading.
        """
        dev, dt = _resolve_optim_device_dtype(device, dtype, "ConvexHullBounds")
        # Resolve unindexed CUDA/MPS devices to the same keys as real inputs.
        dev = torch.empty(0, device=dev, dtype=dt).device
        if dev != self.D1.device:
            raise ValueError(f"move ConvexHullBounds to {dev} before warming buffers")
        calc_dtype = _accum_dtype(torch.promote_types(self.D1.dtype, dt))
        for name, snap in (
            ("D1", self._d1_f64),
            ("D2", self._d2_f64),
            ("D3", self._d3_f64),
            ("q_lower", self._q_lower_f64),
            ("q_upper", self._q_upper_f64),
            ("v_max", self._v_max_f64),
            ("a_max", self._a_max_f64),
            ("j_max", self._j_max_f64),
            ("_bez_mat", self._bez_mat_f64),
            ("_bez_inv_h", self._bez_inv_h_f64),
        ):
            if snap is not None:
                self._select_buf(name, getattr(self, name), snap, dev, calc_dtype)

    def _select_buf(
        self, name: str, buf: Tensor, snap: np.ndarray, dev: torch.device, target_dtype: torch.dtype
    ) -> Tensor:
        if buf.device == dev and buf.dtype == target_dtype:
            return buf
        key = (name, dev, target_dtype)
        cached = self._exact_cache.get(key)
        if cached is not None:
            return cached
        needs_snap = (
            (target_dtype == torch.float64 and buf.dtype != torch.float64)
            or (target_dtype == torch.float32 and buf.dtype in (torch.float16, torch.bfloat16))
        )
        if needs_snap:
            with torch.inference_mode(False):
                out = torch.from_numpy(snap).to(dtype=target_dtype).to(device=dev).clone()
        else:
            with torch.inference_mode(False):
                out = buf.detach().to(device=dev, dtype=target_dtype)
        if dev.type != "meta":
            self._exact_cache[key] = out
        return out

    @staticmethod
    def bounded_weights(raw_u: Tensor, *, max_log_weight: float = 0.25) -> Tensor:
        if not isinstance(raw_u, Tensor):
            raise TypeError(f"expected Tensor for `raw_u`, got {type(raw_u).__name__}")
        if raw_u.dtype == torch.bool or raw_u.is_complex() or not raw_u.dtype.is_floating_point:
            raise TypeError(f"expected floating-point Tensor for `raw_u`, got {raw_u.dtype}")
        alpha = _require_nonneg_finite_real(max_log_weight, "max_log_weight")
        finfo = torch.finfo(raw_u.dtype)
        max_safe = min(math.log(finfo.max), -math.log(finfo.tiny)) * 0.99
        if alpha > max_safe:
            raise ValueError(
                f"max_log_weight ({alpha}) exceeds safe exp range ({max_safe:.2f}) for {raw_u.dtype}"
            )
        dev = raw_u.device
        if _autocast_disabled_active(dev):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return torch.exp(alpha * torch.tanh(raw_u))
        return torch.exp(alpha * torch.tanh(raw_u))

    @staticmethod
    def scale_derivatives(
        ders: Tensor,
        duration: float | Tensor = 1.0,
        *,
        param_span: float = 1.0,
    ) -> Tensor:
        if not isinstance(ders, Tensor):
            raise TypeError(f"expected Tensor for `ders`, got {type(ders).__name__}")
        if ders.dtype == torch.bool or ders.is_complex() or not ders.dtype.is_floating_point:
            raise TypeError(f"expected floating-point Tensor for `ders`, got {ders.dtype}")
        if ders.ndim < 3:
            raise ValueError(
                f"expected `ders` with shape (..., N, order+1, dof), got {tuple(ders.shape)}"
            )
        k1 = ders.shape[-2]
        if k1 < 1:
            raise ValueError(f"expected `ders` with order+1 >= 1 along dim -2, got shape {tuple(ders.shape)}")
        span = _require_pos_finite_real(param_span, "param_span")
        work_dtype = _promote_dtypes(ders, duration if isinstance(duration, Tensor) else None)
        calc_dtype = _accum_dtype(work_dtype)
        dev = ders.device

        def _impl() -> Tensor:
            ders_c = ders if ders.dtype == calc_dtype else ders.to(dtype=calc_dtype)
            batch = ders.shape[:-3]
            if isinstance(duration, Tensor):
                t = _align_duration_tensor(duration, batch, 3, dev, calc_dtype)
                out_batch = torch.broadcast_shapes(batch, t.shape[:-3])
                if k1 == 1:
                    if batch != out_batch:
                        out = ders_c.expand(*out_batch, *ders_c.shape[-3:]).clone()
                    else:
                        out = ders_c.clone()
                    return out if calc_dtype == work_dtype else out.to(dtype=work_dtype)
                # Divide directly even for subnormal equal spans. Applying one
                # factor at a time keeps both rows and cotangents in range
                # when the standalone power would overflow or underflow.
                # Normalize by a fixed local unit so division backward applies
                # the cotangent before dividing by t again (no explicit 1/t²).
                unit = torch.where(torch.isfinite(t) & (t != 0), t.detach(), 1.0)
                ratio = (torch.full_like(t, span) / unit) / (t / unit)
                position, tail = ders_c.split((1, k1 - 1), dim=-2)
                chunks = [position.expand(*out_batch, *position.shape[-3:])]
                for remaining in range(k1 - 2, 0, -1):
                    row, tail = (tail * ratio).split((1, remaining), dim=-2)
                    chunks.append(row)
                chunks.append(tail * ratio)
                out = torch.cat(chunks, dim=-2)
                return out if calc_dtype == work_dtype else out.to(dtype=work_dtype)
            t_val = _require_pos_finite_real(duration, "duration")
            if k1 == 1:
                out = ders_c.clone()
                return out if calc_dtype == work_dtype else out.to(dtype=work_dtype)
            inv_t_val = span / t_val
            max_dt = float(torch.finfo(work_dtype).max)
            chunks = [ders_c[..., 0:1, :]]
            cur_f = inv_t_val
            for k in range(1, k1):
                if not math.isfinite(cur_f) or abs(cur_f) > max_dt:
                    raise ValueError(
                        f"(param_span/duration)^{k} overflows {work_dtype} for duration={t_val}"
                    )
                row = ders_c[..., k : k + 1, :]
                if cur_f < torch.finfo(calc_dtype).tiny:
                    # A scalar power can round to zero before scaling the row.
                    for _ in range(k):
                        row = row * inv_t_val
                    chunks.append(row)
                else:
                    chunks.append(row * cur_f)
                cur_f *= inv_t_val
            out = torch.cat(chunks, dim=-2)
            return out if calc_dtype == work_dtype else out.to(dtype=work_dtype)

        if _autocast_disabled_active(dev):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return _impl()
        return _impl()

    def _validate_ctrlpts(self, ctrlpts: Tensor) -> None:
        if not isinstance(ctrlpts, Tensor):
            raise TypeError(f"expected Tensor for `ctrlpts`, got {type(ctrlpts).__name__}")
        if ctrlpts.dtype == torch.bool or ctrlpts.is_complex() or not ctrlpts.dtype.is_floating_point:
            raise TypeError(f"expected floating-point Tensor for `ctrlpts`, got {ctrlpts.dtype}")
        if ctrlpts.ndim < 2:
            raise ValueError(
                f"expected `ctrlpts` with shape (..., {self.num_ctrlpts}, {self.dof}), "
                f"got {tuple(ctrlpts.shape)}"
            )
        if ctrlpts.shape[-2] != self.num_ctrlpts or ctrlpts.shape[-1] != self.dof:
            raise ValueError(
                f"expected `ctrlpts` trailing shape ({self.num_ctrlpts}, {self.dof}), "
                f"got {tuple(ctrlpts.shape[-2:])}"
            )
        _require_same_device(self.D1, ("ctrlpts", ctrlpts))

    def _inv_time_scales(
        self,
        duration: float | Tensor,
        batch_shape: tuple[int, ...],
        dev: torch.device,
        calc_dtype: torch.dtype,
        work_dtype: torch.dtype,
        need_d3: bool,
    ) -> tuple[Tensor | float, Tensor | float, Tensor | float, Tensor | float, Tensor | None, Tensor | None]:
        span = self.param_span
        if isinstance(duration, Tensor):
            t = _align_duration_tensor(duration, batch_shape, 2, dev, calc_dtype)
            finfo = torch.finfo(calc_dtype)
            max_dt = float(finfo.max)
            p_max = 3.0 if need_d3 else 2.0
            t_min_safe = max(float(finfo.tiny) * 2.0, span / (max_dt ** (1.0 / p_max))) * 1.001
            if not math.isfinite(t_min_safe) or t_min_safe > max_dt:
                t_min_safe = max_dt
            t_fin = torch.isfinite(t)
            t_ok = t_fin & (t > t_min_safe)
            t_eff = torch.where(t_ok, t, 1.0)
            inv_dur = torch.reciprocal(t_eff)
            inv_t = span * inv_dur if span != 1.0 else inv_dur
            inv_t2 = inv_t * inv_t
            inv_t3 = inv_t2 * inv_t if need_d3 else inv_t2
            neg_pen = F.relu(-torch.where(t_fin, t, 0.0)) + 1.0
            t_bad = torch.where(
                t_fin & (t < 0.0),
                neg_pen,
                torch.where(torch.isnan(t), t, float("inf")),
            )
            return inv_dur, inv_t, inv_t2, inv_t3, t_ok, t_bad
        t_val = _require_pos_finite_real(duration, "duration")
        inv_dur_f = 1.0 / t_val
        inv_t_f = span / t_val
        inv_t2_f = inv_t_f * inv_t_f
        inv_t3_f = inv_t2_f * inv_t_f
        max_dt = float(torch.finfo(work_dtype).max)
        if (
            inv_dur_f > sys.float_info.max
            or abs(inv_t_f) > max_dt
            or abs(inv_t2_f) > max_dt
            or (need_d3 and abs(inv_t3_f) > max_dt)
        ):
            raise ValueError(
                f"(param_span/duration)^k overflows {work_dtype} for duration={t_val}"
            )
        return inv_dur_f, inv_t_f, inv_t2_f, inv_t3_f, None, None

    def derivative_ctrlpts(
        self,
        ctrlpts: Tensor,
        duration: float | Tensor = 1.0,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        self._validate_ctrlpts(ctrlpts)
        work_dtype = _promote_dtypes(
            self.D1,
            ctrlpts,
            duration if isinstance(duration, Tensor) else None,
        )
        calc_dtype = _accum_dtype(work_dtype)
        dev = ctrlpts.device

        def _impl() -> tuple[Tensor, Tensor, Tensor | None]:
            cp = ctrlpts if ctrlpts.dtype == calc_dtype else ctrlpts.to(dtype=calc_dtype)
            d1 = self._select_buf("D1", self.D1, self._d1_f64, dev, calc_dtype)
            d2 = self._select_buf("D2", self.D2, self._d2_f64, dev, calc_dtype)
            d3 = (
                self._select_buf("D3", self.D3, self._d3_f64, dev, calc_dtype)
                if self.D3 is not None and self._d3_f64 is not None
                else None
            )
            cp = _center_for_derivatives(cp)
            if isinstance(duration, Tensor):
                t = _align_duration_tensor(duration, cp.shape[:-2], 2, dev, calc_dtype)
                inv_t = self.param_span * torch.reciprocal(t) if self.param_span != 1.0 else torch.reciprocal(t)
                inv_t2 = inv_t * inv_t
                p1 = torch.matmul(d1, cp) * inv_t
                p2 = torch.matmul(d2, cp) * inv_t2
                p3 = torch.matmul(d3, cp) * (inv_t2 * inv_t) if d3 is not None else None
            else:
                _, inv_t_f, inv_t2_f, inv_t3_f, _, _ = self._inv_time_scales(
                    duration, cp.shape[:-2], dev, calc_dtype, work_dtype, d3 is not None
                )
                p1 = torch.matmul(d1, cp) * inv_t_f
                p2 = torch.matmul(d2, cp) * inv_t2_f
                p3 = torch.matmul(d3, cp) * inv_t3_f if d3 is not None else None
            if calc_dtype != work_dtype:
                p1 = p1.to(dtype=work_dtype)
                p2 = p2.to(dtype=work_dtype)
                p3 = p3.to(dtype=work_dtype) if p3 is not None else None
            return p1, p2, p3

        if _autocast_disabled_active(dev):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return _impl()
        return _impl()

    def violations(
        self,
        ctrlpts: Tensor,
        duration: float | Tensor = 1.0,
        weights: Tensor | None = None,
        *,
        rational_safety_margin: bool = True,
        max_log_weight_step: float = 0.08,
        max_log_weight_span: float = 0.25,
    ) -> dict[str, Tensor]:
        out, _ = self._evaluate_bounds(
            ctrlpts, duration, weights, rational_safety_margin, max_log_weight_step,
            max_log_weight_span, with_energy=False,
        )
        return out

    def violations_and_energy(
        self,
        ctrlpts: Tensor,
        duration: float | Tensor = 1.0,
        weights: Tensor | None = None,
        *,
        rational_safety_margin: bool = True,
        max_log_weight_step: float = 0.08,
        max_log_weight_span: float = 0.25,
    ) -> tuple[dict[str, Tensor], tuple[Tensor, Tensor]]:
        """Return violations and the two polynomial smoothness energies.

        Energy has the same batch shape and dtype as smoothness_energy, even
        when weights introduce additional batch axes or higher precision.
        """
        out, energy = self._evaluate_bounds(
            ctrlpts, duration, weights, rational_safety_margin, max_log_weight_step,
            max_log_weight_span, with_energy=True,
        )
        assert energy is not None
        return out, energy

    def _evaluate_bounds(
        self,
        ctrlpts: Tensor,
        duration: float | Tensor,
        weights: Tensor | None,
        rational_safety_margin: bool,
        max_log_weight_step: float,
        max_log_weight_span: float,
        *,
        with_energy: bool,
    ) -> tuple[dict[str, Tensor], tuple[Tensor, Tensor] | None]:
        if not isinstance(rational_safety_margin, bool):
            raise TypeError(
                f"expected bool for `rational_safety_margin`, got {type(rational_safety_margin).__name__}"
            )
        step_lim = _require_nonneg_finite_real(max_log_weight_step, "max_log_weight_step")
        span_lim = _require_nonneg_finite_real(max_log_weight_span, "max_log_weight_span")

        self._validate_ctrlpts(ctrlpts)
        dev = ctrlpts.device
        if weights is not None:
            if not isinstance(weights, Tensor):
                raise TypeError(f"expected Tensor for `weights`, got {type(weights).__name__}")
            if (
                weights.dtype == torch.bool
                or weights.is_complex()
                or not weights.dtype.is_floating_point
            ):
                raise TypeError(f"expected floating-point Tensor for `weights`, got {weights.dtype}")
            if weights.ndim < 1 or weights.shape[-1] != self.num_ctrlpts:
                raise ValueError(
                    f"expected `weights` with trailing dim {self.num_ctrlpts}, "
                    f"got shape {tuple(weights.shape)}"
                )
            _require_same_device(self.D1, ("weights", weights))

        work_dtype = _promote_dtypes(
            self.D1,
            ctrlpts,
            duration if isinstance(duration, Tensor) else None,
            weights,
        )
        calc_dtype = _accum_dtype(work_dtype)

        def _impl() -> tuple[dict[str, Tensor], tuple[Tensor, Tensor] | None]:
            cp = ctrlpts if ctrlpts.dtype == calc_dtype else ctrlpts.to(dtype=calc_dtype)
            d1 = self._select_buf("D1", self.D1, self._d1_f64, dev, calc_dtype)
            d2 = self._select_buf("D2", self.D2, self._d2_f64, dev, calc_dtype)
            d3 = (
                self._select_buf("D3", self.D3, self._d3_f64, dev, calc_dtype)
                if self.D3 is not None and self._d3_f64 is not None
                else None
            )
            inv_dur, inv_t, inv_t2, inv_t3, t_pos, t_bad = self._inv_time_scales(
                duration, cp.shape[:-2], dev, calc_dtype, work_dtype, d3 is not None
            )

            t_batch = inv_t.shape[:-2] if isinstance(inv_t, Tensor) else ()
            w_batch = weights.shape[:-1] if weights is not None else ()
            out_batch = torch.broadcast_shapes(cp.shape[:-2], t_batch, w_batch)
            energy = None
            polynomial = weights is None or not rational_safety_margin
            energy_dtype = work_dtype
            if with_energy and weights is not None:
                energy_dtype = _promote_dtypes(
                    self.D1, ctrlpts, duration if isinstance(duration, Tensor) else None
                )
            share_energy = with_energy and energy_dtype == work_dtype
            if with_energy and not share_energy:
                energy = self.smoothness_energy(ctrlpts, duration)
            if polynomial or share_energy:
                centered = _center_for_derivatives(cp)
                raw1 = torch.matmul(d1, centered)
                raw2 = torch.matmul(d2, centered)
                if polynomial:
                    p1, p2 = raw1 * inv_t, raw2 * inv_t2
                if share_energy:
                    if isinstance(duration, Tensor):
                        # Violations substitute a safe duration on invalid rows.
                        # Energy retains the unguarded derivative_ctrlpts contract.
                        t = _align_duration_tensor(duration, cp.shape[:-2], 2, dev, calc_dtype)
                        scale = torch.reciprocal(t)
                        if self.param_span != 1.0:
                            scale = self.param_span * scale
                        e1, e2 = raw1 * scale, raw2 * scale.square()
                    elif polynomial:
                        e1, e2 = p1, p2
                    else:
                        e1, e2 = raw1 * inv_t, raw2 * inv_t2
                    energy = (
                        e1.to(work_dtype).square().mean((-2, -1)),
                        e2.to(work_dtype).square().mean((-2, -1)),
                    )

            if cp.shape[:-2] != out_batch:
                cp = cp.expand(*out_batch, self.num_ctrlpts, self.dof)

            lim_shape = (*([1] * (len(out_batch) + 1)), self.dof)
            q_lo = self._select_buf("q_lower", self.q_lower, self._q_lower_f64, dev, calc_dtype).view(lim_shape)
            q_hi = self._select_buf("q_upper", self.q_upper, self._q_upper_f64, dev, calc_dtype).view(lim_shape)
            v_lim = self._select_buf("v_max", self.v_max, self._v_max_f64, dev, calc_dtype).view(lim_shape)
            a_lim = self._select_buf("a_max", self.a_max, self._a_max_f64, dev, calc_dtype).view(lim_shape)
            j_lim = (
                self._select_buf("j_max", self.j_max, self._j_max_f64, dev, calc_dtype).view(lim_shape)
                if self.j_max is not None and self._j_max_f64 is not None
                else None
            )

            g_pos_lo = (q_lo - cp).reshape(*out_batch, self.num_ctrlpts * self.dof)
            g_pos_hi = (cp - q_hi).reshape(*out_batch, self.num_ctrlpts * self.dof)
            g_pos = torch.cat([g_pos_lo, g_pos_hi], dim=-1)

            w_row_ok: Tensor | None = None
            w_bad_row: Tensor | None = None
            w_step_t: Tensor | None = None
            w_span_t: Tensor | None = None

            if weights is not None:
                w_c = weights if weights.dtype == calc_dtype else weights.to(dtype=calc_dtype)
                w_fin = torch.isfinite(w_c)
                w_pos_fin = (w_c > 0.0) & w_fin
                w_row_ok = w_pos_fin.all(dim=-1, keepdim=True)
                w_fin_row = w_fin.all(dim=-1, keepdim=True)
                w_has_nan = torch.isnan(w_c).any(dim=-1, keepdim=True)
                w_fin_safe = torch.where(w_fin, w_c, 0.0)
                w_neg_elem = F.relu(-w_fin_safe) + torch.where(w_c <= 0.0, 1.0, 0.0)
                w_neg_max = w_neg_elem.amax(dim=-1, keepdim=True)
                w_bad_row = torch.where(
                    w_fin_row,
                    w_neg_max,
                    torch.where(w_has_nan, float("nan"), float("inf")),
                )

                w_pos = torch.where(w_pos_fin, w_c, 1.0)
                left, right = w_pos[..., :-1], w_pos[..., 1:]
                dw_ok = _log_ratio(torch.maximum(left, right), torch.minimum(left, right)) - step_lim
                span_ok = _log_ratio(
                    w_pos.amax(dim=-1, keepdim=True), w_pos.amin(dim=-1, keepdim=True)
                ) - span_lim
                w_step_bad = torch.where(
                    w_fin_row,
                    w_neg_elem[..., :-1] + w_neg_elem[..., 1:] + 1.0,
                    torch.where(w_has_nan, float("nan"), float("inf")),
                )
                w_step_t = torch.where(w_row_ok, dw_ok, w_step_bad)
                w_span_t = torch.where(w_row_ok, span_ok, w_bad_row)

            if weights is not None and rational_safety_margin:
                p = self.degree
                n_spans = self._num_spans
                bez_mat = self._select_buf(
                    "_bez_mat", self._bez_mat, self._bez_mat_f64, dev, calc_dtype
                )
                bez_inv_h_raw = self._select_buf(
                    "_bez_inv_h", self._bez_inv_h, self._bez_inv_h_f64, dev, calc_dtype
                )
                time_factor = inv_dur.unsqueeze(-3) if isinstance(inv_dur, Tensor) else inv_dur
                inv_h_raw = bez_inv_h_raw * time_factor
                ok_invh = torch.isfinite(inv_h_raw)
                inv_h = torch.where(ok_invh, inv_h_raw, 1.0)

                cp_hi = cp.amax(dim=-2, keepdim=True)
                cp_lo = cp.amin(dim=-2, keepdim=True)
                p_gmid = 0.5 * cp_hi + 0.5 * cp_lo
                cp0 = cp - p_gmid
                w_max_raw = w_pos.amax(dim=-1, keepdim=True)
                sub_scale = float(2**54) if calc_dtype == torch.float64 else float(2**24)
                w_boost = torch.where(w_max_raw < 1.0, w_pos * sub_scale, w_pos)
                w_min_d = w_boost.detach().amin(dim=-1, keepdim=True)
                w_max_d = w_boost.detach().amax(dim=-1, keepdim=True)
                w_geo = w_min_d.sqrt() * w_max_d.sqrt()
                w_scale = torch.where(w_geo > 0.0, w_geo, torch.where(w_max_d > 0.0, w_max_d, 1.0))
                w_scaled = w_boost / w_scale
                w_scaled_fin = torch.isfinite(w_scaled).all(dim=-1, keepdim=True)
                w_scaled_safe = torch.where(w_scaled_fin, w_scaled, 1.0)

                w_col = w_scaled_safe.unsqueeze(-1)
                wp0_safe, ok_wp = _safe_mul(w_col, cp0)
                w_full = w_col.expand(*out_batch, self.num_ctrlpts, 1)
                homogeneous = torch.cat([wp0_safe, w_full], dim=-1)
                hw_bez = torch.matmul(bez_mat, homogeneous).unflatten(-2, (n_spans, p + 1))
                a_bez = hw_bez[..., :-1]
                w_bez = hw_bez[..., -1:]
                q_bez, ok_q = _safe_pos_div(a_bez, w_bez)
                q_hi_b = q_bez.amax(dim=-2, keepdim=True)
                q_lo_b = q_bez.amin(dim=-2, keepdim=True)
                q_mid = 0.5 * q_hi_b + 0.5 * q_lo_b
                r_q = 0.5 * q_hi_b - 0.5 * q_lo_b
                a_sh, ok_ash = _safe_mul(w_bez, q_bez - q_mid)
                w_min = w_bez.amin(dim=-2, keepdim=True)
                w_max = w_bez.amax(dim=-2, keepdim=True)

                ok_span = (
                    w_row_ok.unsqueeze(-1).unsqueeze(-1)
                    & w_scaled_fin.unsqueeze(-1).unsqueeze(-1)
                    & ok_wp.all(dim=-2, keepdim=True).unsqueeze(-3)
                    & ok_invh
                    & ok_q.all(dim=-2, keepdim=True)
                    & ok_ash.all(dim=-2, keepdim=True)
                )

                # Batch homogeneous differences. Keep degree on the difference:
                # degree * inv_h can overflow even when the derivative is finite.
                hw = torch.cat((a_sh, w_bez, q_bez), dim=-1)
                dh1, ok_dh1 = _safe_mul(float(p) * hw.diff(dim=-2), inv_h)
                sizes = (self.dof, 1, self.dof)
                da1, dw1, dq1 = dh1.split(sizes, dim=-1)
                ok_da1, ok_dw1, ok_dq1 = ok_dh1.split(sizes, dim=-1)
                abs_dw1 = dw1.abs()
                w1_bar = abs_dw1.amax(dim=-2, keepdim=True)
                dw1_rq, ok_w1r = _safe_mul(abs_dw1, r_q)
                b1_leib_j, ok_b1l = _safe_pos_div(da1.abs() + dw1_rq, w_min)
                b1_leib = b1_leib_j.amax(dim=-2, keepdim=True)

                r_loc, ok_rloc = _safe_pos_div(w_max, w_min)
                r_loc2, ok_rloc2 = _safe_square(r_loc)
                b1_fl_j, ok_b1f = _safe_mul(r_loc2, dq1.abs())
                b1_fl = b1_fl_j.amax(dim=-2, keepdim=True)

                ok_deriv_1 = ok_da1.all(dim=-2, keepdim=True) & ok_dw1.all(dim=-2, keepdim=True)
                ok_leib_1 = ok_deriv_1 & ok_w1r.all(dim=-2, keepdim=True) & ok_b1l.all(dim=-2, keepdim=True)
                ok_fl_1 = ok_dq1.all(dim=-2, keepdim=True) & ok_rloc & ok_rloc2 & ok_b1f.all(dim=-2, keepdim=True)
                use_fl = ok_fl_1 & ((~ok_leib_1) | (b1_fl < b1_leib))
                b1_j = torch.where(use_fl, b1_fl_j, b1_leib_j)
                b1 = torch.where(use_fl, b1_fl, b1_leib)
                ok1 = ok_span & (ok_fl_1 | ok_leib_1)

                dh2, ok_dh2 = _safe_mul(float(p - 1) * dh1[..., :self.dof + 1].diff(dim=-2), inv_h)
                da2, dw2 = dh2[..., :-1], dh2[..., -1:]
                ok_da2, ok_dw2 = ok_dh2[..., :-1], ok_dh2[..., -1:]
                abs_dw2 = dw2.abs()
                dw2_rq, ok_w2r = _safe_mul(abs_dw2, r_q)
                t2_w1b1, ok_2w1 = _safe_mul(2.0 * w1_bar, b1)
                b2_j, ok_b2 = _safe_pos_div(da2.abs() + dw2_rq + t2_w1b1, w_min)
                ok2 = (
                    ok1
                    & ok_deriv_1
                    & ok_da2
                    & ok_dw2
                    & ok_w2r
                    & ok_2w1
                    & ok_b2
                )
                if d3 is not None and j_lim is not None:
                    b2 = torch.where(ok2, b2_j, 0.0).amax(dim=-2, keepdim=True)

                b1_m = _merge_span_junctions(torch.where(ok1, b1_j, float("inf")))
                b2_m = _merge_span_junctions(torch.where(ok2, b2_j, float("inf")))
                v_viol = b1_m - v_lim
                a_viol = b2_m - a_lim

                j_viol: Tensor | None = None
                if d3 is not None and j_lim is not None:
                    w2_bar = abs_dw2.amax(dim=-2, keepdim=True)
                    dh3, ok_dh3 = _safe_mul(float(p - 2) * dh2.diff(dim=-2), inv_h)
                    da3, dw3 = dh3[..., :-1], dh3[..., -1:]
                    ok_da3, ok_dw3 = ok_dh3[..., :-1], ok_dh3[..., -1:]
                    dw3_rq, ok_w3r = _safe_mul(dw3.abs(), r_q)
                    t3_a, ok_3a = _safe_mul(3.0 * w1_bar, b2)
                    t3_b, ok_3b = _safe_mul(3.0 * w2_bar, b1)
                    b3_j, ok_b3 = _safe_pos_div(da3.abs() + dw3_rq + t3_a + t3_b, w_min)
                    ok3 = ok2.all(dim=-2, keepdim=True) & ok_da3 & ok_dw3 & ok_w3r & ok_3a & ok_3b & ok_b3
                    b3_m = _merge_span_junctions(torch.where(ok3, b3_j, float("inf")))
                    j_viol = b3_m - j_lim

                if w_bad_row is not None and w_row_ok is not None:
                    w_ok_3 = w_row_ok.unsqueeze(-1)
                    w_bad_3 = w_bad_row.unsqueeze(-1)
                    v_viol = torch.where(w_ok_3, v_viol, w_bad_3)
                    a_viol = torch.where(w_ok_3, a_viol, w_bad_3)
                    if j_viol is not None:
                        j_viol = torch.where(w_ok_3, j_viol, w_bad_3)
            else:
                v_viol = p1.abs() - v_lim
                a_viol = p2.abs() - a_lim
                j_viol = (
                    (torch.matmul(d3, centered) * inv_t3).abs() - j_lim
                    if d3 is not None and j_lim is not None
                    else None
                )
                if w_bad_row is not None and w_row_ok is not None:
                    w_ok_3 = w_row_ok.unsqueeze(-1)
                    w_bad_3 = w_bad_row.unsqueeze(-1)
                    v_viol = torch.where(w_ok_3, v_viol, w_bad_3)
                    a_viol = torch.where(w_ok_3, a_viol, w_bad_3)
                    if j_viol is not None:
                        j_viol = torch.where(w_ok_3, j_viol, w_bad_3)

            if t_pos is not None and t_bad is not None:
                v_viol = torch.where(t_pos, v_viol, t_bad)
                a_viol = torch.where(t_pos, a_viol, t_bad)
                if j_viol is not None:
                    j_viol = torch.where(t_pos, j_viol, t_bad)

            out: dict[str, Tensor] = {
                "pos": g_pos,
                "vel": v_viol.reshape(*out_batch, v_viol.shape[-2] * self.dof),
                "acc": a_viol.reshape(*out_batch, a_viol.shape[-2] * self.dof),
            }
            if j_viol is not None:
                out["jerk"] = j_viol.reshape(*out_batch, j_viol.shape[-2] * self.dof)
            if w_step_t is not None and w_span_t is not None:
                out["w_step"] = w_step_t.expand(*out_batch, self.num_ctrlpts - 1)
                out["w_span"] = w_span_t.expand(*out_batch, 1)

            if calc_dtype != work_dtype:
                out = {k: v.to(dtype=work_dtype) for k, v in out.items()}
            return out, energy

        if _autocast_disabled_active(dev):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return _impl()
        return _impl()

    def smoothness_energy(
        self,
        ctrlpts: Tensor,
        duration: float | Tensor = 1.0,
    ) -> tuple[Tensor, Tensor]:
        p1, p2, _ = self.derivative_ctrlpts(ctrlpts, duration)
        dev = p1.device
        if _autocast_disabled_active(dev):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return p1.pow(2).mean(dim=(-2, -1)), p2.pow(2).mean(dim=(-2, -1))
        return p1.pow(2).mean(dim=(-2, -1)), p2.pow(2).mean(dim=(-2, -1))
