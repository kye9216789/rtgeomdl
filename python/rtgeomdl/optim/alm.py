from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from rtgeomdl.optim.bounds import (
    _require_finite_real,
    _require_nonneg_finite_real,
    _require_pos_finite_real,
    _resolve_optim_device_dtype,
)
from rtgeomdl.optim.lbfgs import (
    BatchedLBFGS,
    LBFGSConfig,
    _check_scalar_in_dtype,
    _require_int_at_least,
    _validate_lbfgs_cfg_dtype,
)
from rtgeomdl.torch._common import _accum_dtype, _autocast_disabled_active


def _validate_alm_cfg_dtype(cfg: ALMConfig, eff_dtype: torch.dtype) -> None:
    _check_scalar_in_dtype(cfg.rho_init, eff_dtype, "rho_init", require_pos=True)
    _check_scalar_in_dtype(cfg.rho_max, eff_dtype, "rho_max", require_pos=True)
    _check_scalar_in_dtype(cfg.mu_max, eff_dtype, "mu_max")
    _check_scalar_in_dtype(cfg.rho_growth, eff_dtype, "rho_growth", require_pos=True)


def _require_real_float_tensor(t: Tensor, name: str) -> None:
    if not isinstance(t, Tensor):
        raise TypeError(f"expected Tensor for `{name}`, got {type(t).__name__}")
    if t.dtype == torch.bool or t.is_complex() or not t.dtype.is_floating_point:
        raise TypeError(f"expected floating-point Tensor for `{name}`, got {t.dtype}")


@dataclass(frozen=True)
class ALMConfig:
    outer_iters: int = 4
    inner_iters: int = 25
    rho_init: float = 1.0
    rho_growth: float = 4.0
    rho_max: float = 256.0
    mu_max: float = 1e4
    viol_decrease_ratio: float = 0.5
    reset_lbfgs_on_outer: bool = True
    normalize_residuals: bool = False

    def __post_init__(self) -> None:
        out_i = _require_int_at_least(self.outer_iters, 1, "outer_iters")
        in_i = _require_int_at_least(self.inner_iters, 0, "inner_iters")
        r_init = _require_pos_finite_real(self.rho_init, "rho_init")
        r_grow = _require_finite_real(self.rho_growth, "rho_growth")
        if r_grow < 1.0:
            raise ValueError(f"`rho_growth` must be >= 1.0, got {r_grow}")
        r_max = _require_pos_finite_real(self.rho_max, "rho_max")
        if r_max < r_init:
            raise ValueError(f"`rho_max` ({r_max}) must be >= `rho_init` ({r_init})")
        m_max = _require_nonneg_finite_real(self.mu_max, "mu_max")
        v_dec = _require_finite_real(self.viol_decrease_ratio, "viol_decrease_ratio")
        if not (0.0 <= v_dec <= 1.0):
            raise ValueError(f"`viol_decrease_ratio` must lie in [0, 1], got {v_dec}")
        if not isinstance(self.reset_lbfgs_on_outer, bool):
            raise TypeError(
                f"expected bool for `reset_lbfgs_on_outer`, got {type(self.reset_lbfgs_on_outer).__name__}"
            )
        if not isinstance(self.normalize_residuals, bool):
            raise TypeError(
                f"expected bool for `normalize_residuals`, got {type(self.normalize_residuals).__name__}"
            )

        object.__setattr__(self, "outer_iters", out_i)
        object.__setattr__(self, "inner_iters", in_i)
        object.__setattr__(self, "rho_init", r_init)
        object.__setattr__(self, "rho_growth", r_grow)
        object.__setattr__(self, "rho_max", r_max)
        object.__setattr__(self, "mu_max", m_max)
        object.__setattr__(self, "viol_decrease_ratio", v_dec)


class AugmentedLagrangianState:
    def __init__(
        self,
        batch_size: int,
        num_constraints: int,
        cfg: ALMConfig | None = None,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        eff_dev, eff_dtype = _resolve_optim_device_dtype(
            device, dtype, "AugmentedLagrangianState"
        )
        self.B = _require_int_at_least(batch_size, 0, "batch_size")
        self.C = _require_int_at_least(num_constraints, 0, "num_constraints")
        if cfg is not None and not isinstance(cfg, ALMConfig):
            raise TypeError(f"expected ALMConfig or None for `cfg`, got {type(cfg).__name__}")
        self.cfg = cfg if cfg is not None else ALMConfig()
        _validate_alm_cfg_dtype(self.cfg, eff_dtype)

        self._resid_scale = (
            1.0 / math.sqrt(self.C) if (self.cfg.normalize_residuals and self.C > 0) else 1.0
        )

        self.mu = torch.zeros((self.B, self.C), device=eff_dev, dtype=eff_dtype)
        self.device = self.mu.device
        self.dtype = eff_dtype
        self.rho = torch.full((self.B, 1), self.cfg.rho_init, device=self.device, dtype=self.dtype)
        self.prev_viol = torch.full((self.B,), float("inf"), device=self.device, dtype=self.dtype)
        self._zeros_bc = torch.zeros((self.B, self.C), device=self.device, dtype=self.dtype)
        self._inf_b = torch.full((self.B,), float("inf"), device=self.device, dtype=self.dtype)

    @staticmethod
    def normalize_residual(g: Tensor) -> Tensor:
        _require_real_float_tensor(g, "g")
        if g.ndim < 1:
            raise ValueError(f"expected `g` with ndim >= 1, got shape {tuple(g.shape)}")
        n = int(g.shape[-1])
        if n <= 1:
            return g.clone()
        return g * (1.0 / math.sqrt(n))

    def reset_(self) -> None:
        self.mu.zero_()
        self.rho.fill_(self.cfg.rho_init)
        self.prev_viol.fill_(float("inf"))

    def penalty(self, g: Tensor) -> Tensor:
        _require_real_float_tensor(g, "g")
        if g.ndim != 2 or g.shape[1] != self.C:
            raise ValueError(f"expected `g` of shape (N, {self.C}), got {tuple(g.shape)}")
        if g.device != self.device:
            raise ValueError(f"expected `g` on device {self.device}, got {g.device}")
        work_dtype = torch.promote_types(self.dtype, g.dtype)
        n_total = g.shape[0]
        if self.B == 0:
            if n_total != 0:
                raise ValueError(f"expected empty `g` for batch_size=0, got shape {tuple(g.shape)}")
            return torch.zeros((0,), device=self.device, dtype=work_dtype)
        if n_total == 0 or n_total % self.B != 0:
            raise ValueError(
                f"expected `g.shape[0]` ({n_total}) to be a positive multiple of batch_size ({self.B})"
            )
        if self.C == 0:
            return torch.zeros((n_total,), device=self.device, dtype=work_dtype)

        def _impl() -> Tensor:
            calc_dtype = _accum_dtype(work_dtype)
            if n_total == self.B:
                mu_e = self.mu
                rho_e = self.rho
            else:
                k = n_total // self.B
                mu_e = self.mu.unsqueeze(1).expand(self.B, k, self.C).reshape(n_total, self.C)
                rho_e = self.rho.unsqueeze(1).expand(self.B, k, 1).reshape(n_total, 1)

            g_c = g if g.dtype == calc_dtype else g.to(dtype=calc_dtype)
            if self.dtype != calc_dtype:
                mu_e = mu_e.to(dtype=calc_dtype)
                rho_e = rho_e.to(dtype=calc_dtype)

            g_hat = g_c * self._resid_scale if self._resid_scale != 1.0 else g_c
            shifted = F.relu(g_hat + mu_e / rho_e)
            pen = 0.5 * rho_e.squeeze(-1) * shifted.pow(2).sum(dim=-1)
            return pen if calc_dtype == work_dtype else pen.to(dtype=work_dtype)

        if _autocast_disabled_active(self.device):
            with torch.amp.autocast(device_type=self.device.type, enabled=False):
                return _impl()
        return _impl()

    @torch.no_grad()
    def update_(self, g: Tensor) -> Tensor:
        _require_real_float_tensor(g, "g")
        if g.shape != (self.B, self.C):
            raise ValueError(f"expected `g` of shape ({self.B}, {self.C}), got {tuple(g.shape)}")
        if g.device != self.device:
            raise ValueError(f"expected `g` on device {self.device}, got {g.device}")
        if self.B == 0 or self.C == 0:
            return torch.zeros((self.B,), device=self.device, dtype=self.dtype)

        def _impl() -> Tensor:
            calc_dtype = _accum_dtype(self.dtype)
            g_w = g if g.dtype == self.dtype else g.to(dtype=self.dtype)
            g_fin = torch.isfinite(g_w).all(dim=-1)
            g_safe = torch.where(g_fin.unsqueeze(-1), g_w, self._zeros_bc)
            if calc_dtype != self.dtype:
                g_c = g_safe.to(dtype=calc_dtype)
                mu_c = self.mu.to(dtype=calc_dtype)
                rho_c = self.rho.to(dtype=calc_dtype)
                g_hat = g_c * self._resid_scale if self._resid_scale != 1.0 else g_c
                mu_cand = (mu_c + rho_c * g_hat).clamp(0.0, self.cfg.mu_max).to(dtype=self.dtype)
                rho_grown = (
                    (rho_c.squeeze(-1) * self.cfg.rho_growth)
                    .clamp_max(self.cfg.rho_max)
                    .to(dtype=self.dtype)
                )
            else:
                g_hat = g_safe * self._resid_scale if self._resid_scale != 1.0 else g_safe
                mu_cand = (self.mu + self.rho * g_hat).clamp(0.0, self.cfg.mu_max)
                rho_grown = (self.rho.squeeze(-1) * self.cfg.rho_growth).clamp_max(self.cfg.rho_max)
            self.mu.copy_(torch.where(g_fin.unsqueeze(-1), mu_cand, self.mu))

            max_viol_fin = F.relu(g_safe).amax(dim=-1)
            max_viol = torch.where(g_fin, max_viol_fin, self._inf_b)
            need_grow = g_fin & (max_viol_fin > (self.cfg.viol_decrease_ratio * self.prev_viol))
            rho_next = torch.where(need_grow, rho_grown, self.rho.squeeze(-1))
            self.rho.copy_(rho_next.unsqueeze(-1))
            self.prev_viol.copy_(
                torch.where(g_fin, torch.minimum(max_viol_fin, self.prev_viol), self.prev_viol)
            )
            return max_viol

        if _autocast_disabled_active(self.device):
            with torch.amp.autocast(device_type=self.device.type, enabled=False):
                return _impl()
        return _impl()


@torch.no_grad()
def _final_diagnostics(
    x: Tensor,
    objective_fn: Callable[[Tensor], Tensor],
    constraints_fn: Callable[[Tensor], Tensor] | None,
    num_constraints: int,
    tol: float,
) -> dict[str, Tensor]:
    batch = x.shape[0]
    finite = torch.isfinite(x).all(dim=1)
    violation = x.new_zeros(batch)
    if batch:
        objective = objective_fn(x.clone())
        _require_real_float_tensor(objective, "objective_fn(x)")
        if objective.shape != (batch,) or objective.device != x.device:
            raise ValueError(f"expected objective_fn output of shape ({batch},) on {x.device}")
        finite &= torch.isfinite(objective)
        if constraints_fn is not None:
            g = constraints_fn(x.clone())
            _require_real_float_tensor(g, "constraints_fn(x)")
            if g.shape != (batch, num_constraints) or g.device != x.device:
                raise ValueError(
                    f"expected constraints_fn output of shape ({batch}, {num_constraints}) on {x.device}"
                )
            if num_constraints:
                valid = torch.isfinite(g).all(dim=1)
                finite &= valid
                violation = g.amax(dim=1).clamp_min(0).masked_fill(~valid, float("inf"))
    comparison_dtype = _accum_dtype(violation.dtype)
    if comparison_dtype == torch.float32:
        # Round the host scalar down so a device cast cannot admit a residual
        # above the requested tolerance. MPS cannot promote to float64.
        threshold = np.float32(min(tol, float(np.finfo(np.float32).max)))
        if float(threshold) > tol:
            threshold = np.nextafter(threshold, np.float32(0))
        tol = float(threshold)
    return {
        "finite": finite,
        "max_violation": violation,
        "feasible": finite & (violation.to(comparison_dtype) <= tol),
        "budget_exhausted": torch.ones_like(finite),
        "convergence_known": torch.zeros_like(finite),
    }


def solve_batched_alm(
    x_init: Tensor,
    objective_fn: Callable[[Tensor], Tensor],
    constraints_fn: Callable[[Tensor], Tensor] | None = None,
    *,
    project_fn: Callable[[Tensor], Tensor] | None = None,
    lbfgs_cfg: LBFGSConfig | None = None,
    alm_cfg: ALMConfig | None = None,
    use_cuda_graph: bool = False,
    warmup_iters: int = 2,
    feasibility_tol: float | None = None,
) -> tuple[Tensor, dict[str, Any]]:
    """Run a fixed iteration budget. Set feasibility_tol to include final per-row
    diagnostics in info["diagnostics"] for raw constraints g(x) <= 0.
    Feasibility does not imply convergence. See docs/api/optim.md.
    """
    if feasibility_tol is not None:
        feasibility_tol = _require_nonneg_finite_real(feasibility_tol, "feasibility_tol")
    if torch.is_inference_mode_enabled():
        raise RuntimeError(
            "solve_batched_alm requires autograd and cannot run inside torch.inference_mode(); "
            "use torch.no_grad() instead"
        )
    if not callable(objective_fn):
        raise TypeError(f"expected callable for `objective_fn`, got {type(objective_fn).__name__}")
    if constraints_fn is not None and not callable(constraints_fn):
        raise TypeError(
            f"expected callable or None for `constraints_fn`, got {type(constraints_fn).__name__}"
        )
    if project_fn is not None and not callable(project_fn):
        raise TypeError(f"expected callable or None for `project_fn`, got {type(project_fn).__name__}")
    _require_real_float_tensor(x_init, "x_init")
    if x_init.ndim != 2 or x_init.shape[1] < 1:
        raise ValueError(f"expected 2D `x_init` of shape (B, D) with D >= 1, got {tuple(x_init.shape)}")
    if x_init.device.type == "meta":
        raise ValueError("solve_batched_alm does not support meta device")
    if not isinstance(use_cuda_graph, bool):
        raise TypeError(f"expected bool for `use_cuda_graph`, got {type(use_cuda_graph).__name__}")
    n_warmup = _require_int_at_least(warmup_iters, 0, "warmup_iters")

    device = x_init.device
    dtype = x_init.dtype
    bsz, dim = int(x_init.shape[0]), int(x_init.shape[1])
    lcfg = lbfgs_cfg if lbfgs_cfg is not None else LBFGSConfig()
    if not isinstance(lcfg, LBFGSConfig):
        raise TypeError(f"expected LBFGSConfig or None for `lbfgs_cfg`, got {type(lcfg).__name__}")
    if alm_cfg is not None:
        if not isinstance(alm_cfg, ALMConfig):
            raise TypeError(f"expected ALMConfig or None for `alm_cfg`, got {type(alm_cfg).__name__}")
        acfg = alm_cfg
    else:
        acfg = ALMConfig() if constraints_fn is not None else ALMConfig(outer_iters=1, inner_iters=40)

    _validate_lbfgs_cfg_dtype(lcfg, dtype)
    _validate_alm_cfg_dtype(acfg, dtype)

    if bsz == 0:
        info: dict[str, Any] = {
            "capture_ms": 0.0,
            "solve_ms": 0.0,
            "total_inner_steps": 0.0,
        }

        if feasibility_tol is not None:
            info["diagnostics"] = _final_diagnostics(
                x_init, objective_fn, constraints_fn, 0, feasibility_tol
            )
        return x_init.detach().clone(), info

    if use_cuda_graph and device.type != "cuda":
        use_cuda_graph = False

    def _run_guarded(fn: Callable[[], Any]) -> Any:
        if _autocast_disabled_active(device):
            with torch.amp.autocast(device_type=device.type, enabled=False):
                return fn()
        return fn()

    x0 = x_init.detach().clone()
    if project_fn is not None:
        with torch.no_grad():
            x0_proj = _run_guarded(lambda: project_fn(x0.clone()))
        if (
            not isinstance(x0_proj, Tensor)
            or x0_proj.shape != x_init.shape
            or x0_proj.device != device
            or x0_proj.dtype != dtype
        ):
            raise ValueError(
                f"expected `project_fn` to return Tensor of shape {tuple(x_init.shape)}, "
                f"device {device}, dtype {dtype}"
            )
        x0 = x0_proj.detach().clone()
    x_buf = x0.clone()
    opt = BatchedLBFGS(bsz, dim, lcfg, dtype=dtype, device=device)

    alm: AugmentedLagrangianState | None = None
    if constraints_fn is not None:
        with torch.no_grad():
            g0 = _run_guarded(lambda: constraints_fn(x_buf.clone()))
        _require_real_float_tensor(g0, "constraints_fn(x)")
        if g0.ndim != 2 or g0.shape[0] != bsz or g0.device != device:
            raise ValueError(
                f"expected `constraints_fn` to return 2D Tensor of shape ({bsz}, C) on {device}"
            )
        alm = AugmentedLagrangianState(bsz, int(g0.shape[1]), acfg, dtype=dtype, device=device)

        def total_loss(x: Tensor) -> Tensor:
            return objective_fn(x) + alm.penalty(constraints_fn(x))
    else:
        total_loss = objective_fn

    def do_one_inner() -> None:
        opt.step_(x_buf, total_loss, project_fn=project_fn)

    def do_one_outer_update() -> None:
        with torch.no_grad():
            if alm is not None and constraints_fn is not None:
                alm.update_(_run_guarded(lambda: constraints_fn(x_buf.clone())))
            if acfg.reset_lbfgs_on_outer and alm is not None:
                opt.reset_()

    n_out = acfg.outer_iters if alm is not None else 1
    capture_ms = 0.0
    if use_cuda_graph:
        if n_warmup > 0 and (acfg.inner_iters > 0 or (alm is not None and n_out > 1)):
            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device=device))
            with torch.cuda.stream(s):
                for _ in range(n_warmup):
                    if acfg.inner_iters > 0:
                        do_one_inner()
                    if alm is not None and n_out > 1:
                        do_one_outer_update()
            torch.cuda.current_stream(device=device).wait_stream(s)
            torch.cuda.synchronize(device=device)

        x_buf.copy_(x0)
        opt.reset_()
        if alm is not None:
            alm.reset_()

        t_cap0 = time.perf_counter()
        g_inner: torch.cuda.CUDAGraph | None = None
        if acfg.inner_iters > 0:
            g_inner = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_inner):
                do_one_inner()
        g_outer: torch.cuda.CUDAGraph | None = None
        if alm is not None and n_out > 1:
            g_outer = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_outer):
                do_one_outer_update()
        torch.cuda.synchronize(device=device)
        capture_ms = (time.perf_counter() - t_cap0) * 1000.0

        x_buf.copy_(x0)
        opt.reset_()
        if alm is not None:
            alm.reset_()
        torch.cuda.synchronize(device=device)
        t0 = time.perf_counter()
        for o in range(n_out):
            if g_inner is not None:
                for _ in range(acfg.inner_iters):
                    g_inner.replay()
            if g_outer is not None and o < n_out - 1:
                g_outer.replay()
        torch.cuda.synchronize(device=device)
        solve_ms = (time.perf_counter() - t0) * 1000.0
    else:
        if device.type == "cuda":
            torch.cuda.synchronize(device=device)
        t0 = time.perf_counter()
        for o in range(n_out):
            for _ in range(acfg.inner_iters):
                do_one_inner()
            if alm is not None and o < n_out - 1:
                do_one_outer_update()
        if device.type == "cuda":
            torch.cuda.synchronize(device=device)
        solve_ms = (time.perf_counter() - t0) * 1000.0

    info = {
        "capture_ms": float(capture_ms),
        "solve_ms": float(solve_ms),
        "total_inner_steps": float(n_out * acfg.inner_iters),
    }
    if feasibility_tol is not None:
        info["diagnostics"] = _run_guarded(
            lambda: _final_diagnostics(
                x_buf, objective_fn, constraints_fn, alm.C if alm is not None else 0, feasibility_tol
            )
        )
    return x_buf.detach(), info
