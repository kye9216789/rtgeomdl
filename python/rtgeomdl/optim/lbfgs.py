from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch import Tensor

from rtgeomdl.optim.bounds import (
    _require_finite_real,
    _require_pos_finite_real,
    _resolve_optim_device_dtype,
)


def _require_int_at_least(value: int, minimum: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"expected integer for `{name}`, got {type(value).__name__}")
    iv = int(value)
    if iv < minimum:
        raise ValueError(f"`{name}` must be >= {minimum}, got {iv}")
    return iv


@dataclass
class LBFGSConfig:
    history_size: int = 6
    alphas: tuple[float, ...] = (0.04, 0.12, 0.30, 0.60, 1.0)
    c1_armijo: float = 1e-4
    max_step_inf: float = 0.35
    sy_eps: float = 1e-10
    yy_eps: float = 1e-12
    gamma_min: float = 1e-4
    gamma_max: float = 50.0

    def __post_init__(self) -> None:
        self.history_size = _require_int_at_least(self.history_size, 1, "history_size")
        if isinstance(self.alphas, (str, bytes)) or not hasattr(self.alphas, "__iter__"):
            raise TypeError("`alphas` must be a non-empty sequence of positive finite floats")
        alpha_vals = tuple(_require_pos_finite_real(a, "alphas") for a in self.alphas)
        if not alpha_vals:
            raise ValueError("`alphas` must be non-empty")
        self.alphas = alpha_vals
        self.c1_armijo = _require_finite_real(self.c1_armijo, "c1_armijo")
        if not (0.0 <= self.c1_armijo < 1.0):
            raise ValueError(f"`c1_armijo` must lie in [0, 1), got {self.c1_armijo}")
        if isinstance(self.max_step_inf, bool) or not isinstance(
            self.max_step_inf, (int, float, np.integer, np.floating)
        ):
            raise TypeError(
                f"expected real number for `max_step_inf`, got {type(self.max_step_inf).__name__}"
            )
        max_step = float(self.max_step_inf)
        if math.isnan(max_step) or max_step <= 0.0:
            raise ValueError(f"`max_step_inf` must be > 0 or +inf, got {max_step!r}")
        self.max_step_inf = max_step
        self.sy_eps = _require_pos_finite_real(self.sy_eps, "sy_eps")
        self.yy_eps = _require_pos_finite_real(self.yy_eps, "yy_eps")
        self.gamma_min = _require_pos_finite_real(self.gamma_min, "gamma_min")
        self.gamma_max = _require_pos_finite_real(self.gamma_max, "gamma_max")
        if self.gamma_min > self.gamma_max:
            raise ValueError(
                f"`gamma_min` ({self.gamma_min}) must be <= `gamma_max` ({self.gamma_max})"
            )


class BatchedLBFGS:
    def __init__(
        self,
        batch_size: int,
        dim: int,
        cfg: LBFGSConfig | None = None,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        eff_dev, eff_dtype = _resolve_optim_device_dtype(device, dtype, "BatchedLBFGS")
        self.B = _require_int_at_least(batch_size, 0, "batch_size")
        self.D = _require_int_at_least(dim, 1, "dim")
        if cfg is not None and not isinstance(cfg, LBFGSConfig):
            raise TypeError(f"expected LBFGSConfig or None for `cfg`, got {type(cfg).__name__}")
        self.cfg = cfg if cfg is not None else LBFGSConfig()
        self.m = self.cfg.history_size
        self.K = len(self.cfg.alphas)
        self.alphas = torch.tensor(self.cfg.alphas, device=eff_dev, dtype=eff_dtype)
        self.device = self.alphas.device
        self.dtype = eff_dtype
        self._alphas_1k = self.alphas.view(1, self.K)
        self._alphas_1k1 = self.alphas.view(1, self.K, 1)
        self._ones_b = torch.ones((self.B,), device=self.device, dtype=self.dtype)
        self._zeros_b = torch.zeros((self.B,), device=self.device, dtype=self.dtype)
        self._ones_b1 = torch.ones((self.B, 1), device=self.device, dtype=self.dtype)
        self._zeros_bd = torch.zeros((self.B, self.D), device=self.device, dtype=self.dtype)
        self._inf_bk = torch.full((self.B, self.K), float("inf"), device=self.device, dtype=self.dtype)
        self.s_hist = torch.zeros((self.B, self.m, self.D), device=self.device, dtype=self.dtype)
        self.y_hist = torch.zeros((self.B, self.m, self.D), device=self.device, dtype=self.dtype)
        self.rho_hist = torch.zeros((self.B, self.m), device=self.device, dtype=self.dtype)
        self.valid_hist = torch.zeros((self.B, self.m), device=self.device, dtype=torch.bool)
        self.x_prev = torch.zeros((self.B, self.D), device=self.device, dtype=self.dtype)
        self.g_prev = torch.zeros((self.B, self.D), device=self.device, dtype=self.dtype)
        self.has_prev = torch.zeros((self.B,), device=self.device, dtype=torch.bool)

    def reset_(self) -> None:
        self.s_hist.zero_()
        self.y_hist.zero_()
        self.rho_hist.zero_()
        self.valid_hist.zero_()
        self.x_prev.zero_()
        self.g_prev.zero_()
        self.has_prev.zero_()

    def _compute_direction(self, g_safe: Tensor) -> tuple[Tensor, Tensor]:
        q = g_safe
        alpha_list: list[Tensor] = []
        for i in range(self.m):
            s_i = self.s_hist[:, i, :]
            y_i = self.y_hist[:, i, :]
            rho_i = self.rho_hist[:, i]
            a_i = rho_i * (s_i * q).sum(dim=-1)
            alpha_list.append(a_i)
            q = q - a_i.unsqueeze(-1) * y_i

        s0 = self.s_hist[:, 0, :]
        y0 = self.y_hist[:, 0, :]
        sy0 = (s0 * y0).sum(dim=-1)
        yy0 = (y0 * y0).sum(dim=-1)
        yy0_safe = torch.where(yy0 > self.cfg.yy_eps, yy0, self._ones_b)
        gamma_raw = sy0 / yy0_safe
        gamma_ok = (
            self.valid_hist[:, 0]
            & torch.isfinite(gamma_raw)
            & (yy0 > self.cfg.yy_eps)
            & (sy0 > 0.0)
        )
        gamma = torch.where(
            gamma_ok,
            gamma_raw.clamp(self.cfg.gamma_min, self.cfg.gamma_max),
            self._ones_b,
        )
        r = q * gamma.unsqueeze(-1)

        for i in range(self.m - 1, -1, -1):
            s_i = self.s_hist[:, i, :]
            y_i = self.y_hist[:, i, :]
            rho_i = self.rho_hist[:, i]
            beta = rho_i * (y_i * r).sum(dim=-1)
            r = r + s_i * (alpha_list[i] - beta).unsqueeze(-1)

        d = -r
        finite_d = torch.isfinite(d).all(dim=-1)
        dg = (d * g_safe).sum(dim=-1)
        bad = (~finite_d) | (~torch.isfinite(dg)) | (dg >= 0.0)
        d = torch.where(bad.unsqueeze(-1), -g_safe, d)

        if math.isfinite(self.cfg.max_step_inf):
            d_absmax = d.abs().amax(dim=-1, keepdim=True)
            exceeds = d_absmax > self.cfg.max_step_inf
            d_denom = torch.where(exceeds, d_absmax, self._ones_b1)
            scale = torch.where(exceeds, self.cfg.max_step_inf / d_denom, self._ones_b1)
            d = d * scale
        dg = (d * g_safe).sum(dim=-1)
        return d, dg

    def _update_history_(self, x: Tensor, g: Tensor, state_fin: Tensor) -> None:
        state_fin_2 = state_fin.unsqueeze(-1)
        s = torch.where(state_fin_2, x - self.x_prev, self._zeros_bd)
        y = torch.where(state_fin_2, g - self.g_prev, self._zeros_bd)
        sy = (s * y).sum(dim=-1)
        yy = (y * y).sum(dim=-1)
        sy_safe = torch.where(sy > self.cfg.sy_eps, sy, self._ones_b)
        rho_cand = torch.reciprocal(sy_safe)
        ok = (
            self.has_prev
            & state_fin
            & torch.isfinite(sy)
            & torch.isfinite(yy)
            & torch.isfinite(rho_cand)
            & (sy > self.cfg.sy_eps)
            & (yy > self.cfg.yy_eps)
        )
        rho_new = torch.where(ok, rho_cand, self._zeros_b)
        s_clean = torch.where(ok.unsqueeze(-1), s, self._zeros_bd)
        y_clean = torch.where(ok.unsqueeze(-1), y, self._zeros_bd)

        new_s = torch.cat([s_clean.unsqueeze(1), self.s_hist[:, :-1, :]], dim=1)
        new_y = torch.cat([y_clean.unsqueeze(1), self.y_hist[:, :-1, :]], dim=1)
        new_rho = torch.cat([rho_new.unsqueeze(1), self.rho_hist[:, :-1]], dim=1)
        new_valid = torch.cat([ok.unsqueeze(1), self.valid_hist[:, :-1]], dim=1)

        ok3 = ok.view(self.B, 1, 1)
        ok2 = ok.view(self.B, 1)
        self.s_hist.copy_(torch.where(ok3, new_s, self.s_hist))
        self.y_hist.copy_(torch.where(ok3, new_y, self.y_hist))
        self.rho_hist.copy_(torch.where(ok2, new_rho, self.rho_hist))
        self.valid_hist.copy_(torch.where(ok2, new_valid, self.valid_hist))

        self.x_prev.copy_(torch.where(state_fin_2, x, self.x_prev))
        self.g_prev.copy_(torch.where(state_fin_2, g, self.g_prev))
        self.has_prev.copy_(state_fin)

    def step_(
        self,
        x_buf: Tensor,
        loss_fn: Callable[[Tensor], Tensor],
        project_fn: Callable[[Tensor], Tensor] | None = None,
    ) -> Tensor:
        if not isinstance(x_buf, Tensor):
            raise TypeError(f"expected Tensor for `x_buf`, got {type(x_buf).__name__}")
        if x_buf.shape != (self.B, self.D):
            raise ValueError(
                f"expected `x_buf` of shape ({self.B}, {self.D}), got {tuple(x_buf.shape)}"
            )
        if x_buf.device != self.device or x_buf.dtype != self.dtype:
            raise ValueError(
                f"expected `x_buf` on ({self.device}, {self.dtype}), got ({x_buf.device}, {x_buf.dtype})"
            )
        if self.B == 0:
            return torch.empty((0,), device=self.device, dtype=self.dtype)

        with torch.enable_grad():
            x_leaf = x_buf.detach().requires_grad_(True)
            f0 = loss_fn(x_leaf)
            if not isinstance(f0, Tensor) or f0.shape != (self.B,) or f0.device != self.device:
                raise ValueError(
                    f"expected `loss_fn` to return Tensor of shape ({self.B},) on {self.device}"
                )
            if f0.dtype == torch.bool or f0.is_complex() or not f0.dtype.is_floating_point:
                raise TypeError(f"expected floating-point loss Tensor, got {f0.dtype}")
            if f0.requires_grad:
                grad_out = self._ones_b if f0.dtype == self.dtype else torch.ones_like(f0)
                g_opt = torch.autograd.grad(
                    f0,
                    x_leaf,
                    grad_outputs=grad_out,
                    allow_unused=True,
                )[0]
                g_det = self._zeros_bd if g_opt is None else g_opt.detach()
            else:
                g_det = self._zeros_bd

        f0_det = f0.detach()
        f_dtype = f0_det.dtype
        x_det = x_leaf.detach()

        with torch.no_grad():
            x_fin = torch.isfinite(x_det).all(dim=-1)
            g_fin = torch.isfinite(g_det).all(dim=-1)
            self._update_history_(x_det, g_det, x_fin & g_fin)
            g_safe = torch.where(g_fin.unsqueeze(-1), g_det, self._zeros_bd)
            d, dg = self._compute_direction(g_safe)

            cand_x = x_det.unsqueeze(1) + self._alphas_1k1 * d.unsqueeze(1)
            if project_fn is not None:
                cand_proj = project_fn(cand_x.reshape(self.B * self.K, self.D))
                if (
                    not isinstance(cand_proj, Tensor)
                    or cand_proj.shape != (self.B * self.K, self.D)
                    or cand_proj.device != self.device
                    or cand_proj.dtype != self.dtype
                ):
                    raise ValueError(
                        f"expected `project_fn` to return Tensor of shape ({self.B * self.K}, {self.D}) "
                        f"on ({self.device}, {self.dtype})"
                    )
                cand_x = cand_proj.reshape(self.B, self.K, self.D)

            f_cand_flat = loss_fn(cand_x.reshape(self.B * self.K, self.D))
            if (
                not isinstance(f_cand_flat, Tensor)
                or f_cand_flat.shape != (self.B * self.K,)
                or f_cand_flat.device != self.device
            ):
                raise ValueError(
                    f"expected `loss_fn` to return Tensor of shape ({self.B * self.K},) on {self.device}"
                )
            if (
                f_cand_flat.dtype == torch.bool
                or f_cand_flat.is_complex()
                or not f_cand_flat.dtype.is_floating_point
            ):
                raise TypeError(f"expected floating-point loss Tensor, got {f_cand_flat.dtype}")
            f_cand = (
                f_cand_flat if f_cand_flat.dtype == f_dtype else f_cand_flat.to(dtype=f_dtype)
            ).reshape(self.B, self.K)

            if f_dtype == self.dtype:
                alphas_f = self._alphas_1k
                dg_f = dg
                inf_val = self._inf_bk
            else:
                alphas_f = self._alphas_1k.to(dtype=f_dtype)
                dg_f = dg.to(dtype=f_dtype)
                inf_val = torch.full_like(f_cand, float("inf"))

            f0_fin = torch.isfinite(f0_det)
            finite_c = torch.isfinite(f_cand) & (
                torch.isfinite(cand_x).all(dim=-1)
                if project_fn is not None
                else x_fin.unsqueeze(1)
            )
            thresh = f0_det.unsqueeze(1) + self.cfg.c1_armijo * alphas_f * dg_f.unsqueeze(1)
            armijo = finite_c & f0_fin.unsqueeze(1) & (f_cand <= thresh)

            f_armijo = torch.where(armijo, f_cand, inf_val)
            _, best_armijo_idx = f_armijo.min(dim=1)
            any_armijo = armijo.any(dim=1)

            f_finite = torch.where(finite_c, f_cand, inf_val)
            best_fin_val, best_fin_idx = f_finite.min(dim=1)
            better_fin = finite_c.any(dim=1) & ((~f0_fin) | (best_fin_val < f0_det))

            chosen_idx = torch.where(any_armijo, best_armijo_idx, best_fin_idx)
            accept = any_armijo | better_fin

            if project_fn is not None:
                gather_idx = chosen_idx.view(self.B, 1, 1).expand(self.B, 1, self.D)
                x_cand_best = cand_x.gather(1, gather_idx).squeeze(1)
                x_next = torch.where(accept.unsqueeze(-1), x_cand_best, x_det)
            else:
                alpha_star = torch.where(
                    accept,
                    self.alphas.gather(0, chosen_idx),
                    self._zeros_b,
                )
                x_next = x_det + alpha_star.unsqueeze(-1) * d
            x_buf.copy_(x_next)

            keep = accept.view(self.B, 1)
            self.valid_hist.copy_(self.valid_hist & keep)
            self.rho_hist.copy_(torch.where(keep, self.rho_hist, self._zeros_b.unsqueeze(1)))
            self.has_prev.copy_(self.has_prev & accept)

            chosen_f = f_cand.gather(1, chosen_idx.unsqueeze(1)).squeeze(1)
            return torch.where(accept, chosen_f, f0_det)
