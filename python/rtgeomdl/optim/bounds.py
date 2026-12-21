from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn

from rtgeomdl.interop import (
    _as_real_f64_1d,
    _require_nonneg_int,
    hodograph_matrix as _interop_hodograph_matrix,
)
from rtgeomdl.torch._common import (
    _STANDARD_TORCH_FLOAT_DTYPES,
    _from_numpy_device_dtype,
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
    if not math.isfinite(out):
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


def _restore_exact_from_f64(buf: Tensor, snap: np.ndarray) -> Tensor:
    if buf.device.type == "meta":
        return buf
    if buf.dtype in _STANDARD_TORCH_FLOAT_DTYPES:
        restored = torch.from_numpy(snap).to(dtype=buf.dtype).to(device=buf.device)
        buf.copy_(restored)
    return buf


def _select_exact_tensor(
    buf: Tensor, snap: np.ndarray, dev: torch.device, target_dtype: torch.dtype
) -> Tensor:
    if buf.device == dev and buf.dtype == target_dtype:
        return buf
    needs_snap = (
        (target_dtype == torch.float64 and buf.dtype != torch.float64)
        or (target_dtype == torch.float32 and buf.dtype in (torch.float16, torch.bfloat16))
    )
    if needs_snap:
        return torch.from_numpy(snap).to(dtype=target_dtype).to(device=dev)
    return buf.to(device=dev, dtype=target_dtype)


def _check_finite_in_dtype(arr_f64: np.ndarray, dtype: torch.dtype, name: str) -> None:
    max_val = float(torch.finfo(dtype).max)
    if float(np.max(np.abs(arr_f64))) > max_val:
        raise ValueError(f"`{name}` overflows target dtype {dtype}")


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
    if t.shape == batch_shape:
        return t.reshape(*batch_shape, *([1] * trailing_ones))
    if t.ndim == total_ndim and t.shape[-trailing_ones:] == (1,) * trailing_ones:
        torch.broadcast_shapes(t.shape[:-trailing_ones], batch_shape)
        return t
    raise ValueError(
        f"expected `duration` with shape (), {batch_shape}, or (*batch, "
        f"{', '.join(['1'] * trailing_ones)}), got {tuple(duration.shape)}"
    )


class ConvexHullBounds(nn.Module):
    D1: Tensor
    D2: Tensor
    D3: Tensor | None
    q_lower: Tensor
    q_upper: Tensor
    v_max: Tensor
    a_max: Tensor
    j_max: Tensor | None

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

        kv = _normalize_knots_input_torch(knots)
        d1_np = np.ascontiguousarray(_interop_hodograph_matrix(kv, deg, 1), dtype=np.float64)
        d2_np = np.ascontiguousarray(_interop_hodograph_matrix(kv, deg, 2), dtype=np.float64)
        _check_finite_in_dtype(d1_np, eff_dtype, "D1")
        _check_finite_in_dtype(d2_np, eff_dtype, "D2")

        d3_np: np.ndarray | None = None
        if j_max is not None:
            d3_np = np.ascontiguousarray(_interop_hodograph_matrix(kv, deg, 3), dtype=np.float64)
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

        self.degree = deg
        self.num_ctrlpts = int(d1_np.shape[1])
        self.dof = dof

        self._d1_f64 = d1_np
        self._d2_f64 = d2_np
        self._d3_f64 = d3_np
        self._q_lower_f64 = q_lo_np
        self._q_upper_f64 = q_hi_np
        self._v_max_f64 = v_max_np
        self._a_max_f64 = a_max_np
        self._j_max_f64 = j_max_np

        self.register_buffer("D1", _from_numpy_device_dtype(d1_np, eff_dev, eff_dtype))
        self.register_buffer("D2", _from_numpy_device_dtype(d2_np, eff_dev, eff_dtype))
        if d3_np is not None and j_max_np is not None:
            self.register_buffer("D3", _from_numpy_device_dtype(d3_np, eff_dev, eff_dtype))
            self.register_buffer("j_max", _from_numpy_device_dtype(j_max_np, eff_dev, eff_dtype))
        else:
            self.register_buffer("D3", None)
            self.register_buffer("j_max", None)
        self.register_buffer("q_lower", _from_numpy_device_dtype(q_lo_np, eff_dev, eff_dtype))
        self.register_buffer("q_upper", _from_numpy_device_dtype(q_hi_np, eff_dev, eff_dtype))
        self.register_buffer("v_max", _from_numpy_device_dtype(v_max_np, eff_dev, eff_dtype))
        self.register_buffer("a_max", _from_numpy_device_dtype(a_max_np, eff_dev, eff_dtype))

    def _apply(self, fn: Any, recurse: bool = True) -> ConvexHullBounds:
        super()._apply(fn, recurse=recurse)
        self.D1 = _restore_exact_from_f64(self.D1, self._d1_f64)
        self.D2 = _restore_exact_from_f64(self.D2, self._d2_f64)
        if self.D3 is not None and self._d3_f64 is not None:
            self.D3 = _restore_exact_from_f64(self.D3, self._d3_f64)
        self.q_lower = _restore_exact_from_f64(self.q_lower, self._q_lower_f64)
        self.q_upper = _restore_exact_from_f64(self.q_upper, self._q_upper_f64)
        self.v_max = _restore_exact_from_f64(self.v_max, self._v_max_f64)
        self.a_max = _restore_exact_from_f64(self.a_max, self._a_max_f64)
        if self.j_max is not None and self._j_max_f64 is not None:
            self.j_max = _restore_exact_from_f64(self.j_max, self._j_max_f64)
        return self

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
        return torch.exp(alpha * torch.tanh(raw_u))

    @staticmethod
    def scale_derivatives(ders: Tensor, duration: float | Tensor = 1.0) -> Tensor:
        if not isinstance(ders, Tensor):
            raise TypeError(f"expected Tensor for `ders`, got {type(ders).__name__}")
        if ders.dtype == torch.bool or ders.is_complex() or not ders.dtype.is_floating_point:
            raise TypeError(f"expected floating-point Tensor for `ders`, got {ders.dtype}")
        if ders.ndim < 3:
            raise ValueError(
                f"expected `ders` with shape (..., N, order+1, dof), got {tuple(ders.shape)}"
            )
        work_dtype = _promote_dtypes(ders, duration if isinstance(duration, Tensor) else None)
        ders_w = ders if ders.dtype == work_dtype else ders.to(dtype=work_dtype)
        k1 = ders.shape[-2]
        batch = ders.shape[:-3]
        if isinstance(duration, Tensor):
            t = _align_duration_tensor(duration, batch, 3, ders.device, work_dtype)
            if k1 <= 1:
                return ders_w
            inv_t = torch.reciprocal(t)
            scales = [torch.ones_like(inv_t)]
            cur = inv_t
            for _ in range(1, k1):
                scales.append(cur)
                cur = cur * inv_t
            return ders_w * torch.cat(scales, dim=-2)
        t_val = _require_pos_finite_real(duration, "duration")
        if k1 <= 1:
            return ders_w
        inv_t_val = 1.0 / t_val
        chunks = [ders_w[..., 0:1, :]]
        cur_f = inv_t_val
        for k in range(1, k1):
            if not math.isfinite(cur_f):
                raise ValueError(f"1/duration^{k} overflowed for duration={t_val}")
            chunks.append(ders_w[..., k : k + 1, :] * cur_f)
            cur_f *= inv_t_val
        return torch.cat(chunks, dim=-2)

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

    def _derivative_ctrlpts_unchecked(
        self,
        cp: Tensor,
        duration: float | Tensor,
        work_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        dev = cp.device
        d1 = _select_exact_tensor(self.D1, self._d1_f64, dev, work_dtype)
        d2 = _select_exact_tensor(self.D2, self._d2_f64, dev, work_dtype)
        d3 = (
            _select_exact_tensor(self.D3, self._d3_f64, dev, work_dtype)
            if self.D3 is not None and self._d3_f64 is not None
            else None
        )
        if isinstance(duration, Tensor):
            t = _align_duration_tensor(duration, cp.shape[:-2], 2, dev, work_dtype)
            inv_t = torch.reciprocal(t)
            inv_t2 = inv_t * inv_t
            p1 = torch.matmul(d1, cp) * inv_t
            p2 = torch.matmul(d2, cp) * inv_t2
            p3 = torch.matmul(d3, cp) * (inv_t2 * inv_t) if d3 is not None else None
            return p1, p2, p3
        t_val = _require_pos_finite_real(duration, "duration")
        inv_t_f = 1.0 / t_val
        inv_t2_f = inv_t_f * inv_t_f
        inv_t3_f = inv_t2_f * inv_t_f
        if not math.isfinite(inv_t2_f) or (d3 is not None and not math.isfinite(inv_t3_f)):
            raise ValueError(f"1/duration^k overflowed for duration={t_val}")
        p1 = torch.matmul(d1, cp) * inv_t_f
        p2 = torch.matmul(d2, cp) * inv_t2_f
        p3 = torch.matmul(d3, cp) * inv_t3_f if d3 is not None else None
        return p1, p2, p3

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
        cp = ctrlpts if ctrlpts.dtype == work_dtype else ctrlpts.to(dtype=work_dtype)
        return self._derivative_ctrlpts_unchecked(cp, duration, work_dtype)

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
        cp = ctrlpts if ctrlpts.dtype == work_dtype else ctrlpts.to(dtype=work_dtype)
        p1, p2, p3 = self._derivative_ctrlpts_unchecked(cp, duration, work_dtype)

        cp_batch = cp.shape[:-2]
        p_batch = p1.shape[:-2]
        if weights is not None:
            w = weights if weights.dtype == work_dtype else weights.to(dtype=work_dtype)
            out_batch = torch.broadcast_shapes(cp_batch, p_batch, w.shape[:-1])
            if cp_batch != out_batch:
                cp = cp.expand(*out_batch, self.num_ctrlpts, self.dof)
            if p_batch != out_batch:
                p1 = p1.expand(*out_batch, p1.shape[-2], self.dof)
                p2 = p2.expand(*out_batch, p2.shape[-2], self.dof)
                if p3 is not None:
                    p3 = p3.expand(*out_batch, p3.shape[-2], self.dof)
            if w.shape[:-1] != out_batch:
                w = w.expand(*out_batch, self.num_ctrlpts)
            tiny = torch.finfo(work_dtype).tiny
            w_safe = w.clamp_min(tiny)
            w_min = w_safe.amin(dim=-1, keepdim=True)
            w_max = w_safe.amax(dim=-1, keepdim=True)
            w_min_d = w_min.detach()
            w_max_d = w_max.detach()
            w_geo = w_min_d.sqrt() * w_max_d.sqrt()
            w_scale = torch.where(w_geo > 0, w_geo, torch.where(w_max_d > 0, w_max_d, 1.0))
            w_scaled = (w_safe / w_scale).clamp_min(tiny)
            if rational_safety_margin:
                ratio = (w_max / w_min).clamp_min(1.0).unsqueeze(-1)
                vel_amp: Tensor | float = ratio
                acc_amp: Tensor | float = ratio * ratio
                jerk_amp: Tensor | float = acc_amp * ratio
            else:
                vel_amp = 1.0
                acc_amp = 1.0
                jerk_amp = 1.0
        else:
            out_batch = torch.broadcast_shapes(cp_batch, p_batch)
            if cp_batch != out_batch:
                cp = cp.expand(*out_batch, self.num_ctrlpts, self.dof)
            if p_batch != out_batch:
                p1 = p1.expand(*out_batch, p1.shape[-2], self.dof)
                p2 = p2.expand(*out_batch, p2.shape[-2], self.dof)
                if p3 is not None:
                    p3 = p3.expand(*out_batch, p3.shape[-2], self.dof)
            w_scaled = None
            vel_amp = 1.0
            acc_amp = 1.0
            jerk_amp = 1.0

        lim_shape = (*([1] * (len(out_batch) + 1)), self.dof)
        q_lo = _select_exact_tensor(self.q_lower, self._q_lower_f64, dev, work_dtype).view(lim_shape)
        q_hi = _select_exact_tensor(self.q_upper, self._q_upper_f64, dev, work_dtype).view(lim_shape)
        v_lim = _select_exact_tensor(self.v_max, self._v_max_f64, dev, work_dtype).view(lim_shape)
        a_lim = _select_exact_tensor(self.a_max, self._a_max_f64, dev, work_dtype).view(lim_shape)

        g_pos_lo = (q_lo - cp).reshape(*out_batch, self.num_ctrlpts * self.dof)
        g_pos_hi = (cp - q_hi).reshape(*out_batch, self.num_ctrlpts * self.dof)
        g_vel = (p1.abs() * vel_amp - v_lim).reshape(*out_batch, p1.shape[-2] * self.dof)
        g_acc = (p2.abs() * acc_amp - a_lim).reshape(*out_batch, p2.shape[-2] * self.dof)

        out: dict[str, Tensor] = {
            "pos": torch.cat([g_pos_lo, g_pos_hi], dim=-1),
            "vel": g_vel,
            "acc": g_acc,
        }
        if p3 is not None and self.j_max is not None and self._j_max_f64 is not None:
            j_lim = _select_exact_tensor(self.j_max, self._j_max_f64, dev, work_dtype).view(lim_shape)
            out["jerk"] = (p3.abs() * jerk_amp - j_lim).reshape(*out_batch, p3.shape[-2] * self.dof)

        if w_scaled is not None:
            log_w = torch.log(w_scaled)
            out["w_step"] = (log_w[..., 1:] - log_w[..., :-1]).abs() - step_lim
            out["w_span"] = (
                log_w.amax(dim=-1, keepdim=True) - log_w.amin(dim=-1, keepdim=True)
            ) - span_lim

        return out

    def smoothness_energy(
        self,
        ctrlpts: Tensor,
        duration: float | Tensor = 1.0,
    ) -> tuple[Tensor, Tensor]:
        p1, p2, _ = self.derivative_ctrlpts(ctrlpts, duration)
        return p1.pow(2).mean(dim=(-2, -1)), p2.pow(2).mean(dim=(-2, -1))
