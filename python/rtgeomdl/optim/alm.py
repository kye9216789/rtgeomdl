from __future__ import annotations

import math
import time
from contextlib import nullcontext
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

        calc_dtype = _accum_dtype(self.dtype)
        self._mu_over_rho = torch.empty_like(self.mu, dtype=calc_dtype)
        self._half_rho = torch.empty_like(self.rho, dtype=calc_dtype)
        self._refresh_penalty_()

    def _state_versions(self) -> tuple[int, ...] | None:
        # Version counters are host metadata. Inference tensors have none.
        if self.mu.is_inference() or self.rho.is_inference():
            return None
        return id(self.mu), self.mu._version, id(self.rho), self.rho._version

    @torch.no_grad()
    def _refresh_penalty_(self) -> None:
        # Captured inner and outer graphs must retain the same buffer addresses.
        rho = self.rho.to(self._half_rho.dtype)
        torch.div(self.mu.to(rho.dtype), rho, out=self._mu_over_rho)
        torch.mul(rho, 0.5, out=self._half_rho)
        self._versions = self._state_versions()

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
        self._refresh_penalty_()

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
            if (
                calc_dtype == self._mu_over_rho.dtype
                and self._versions is not None
                and self._versions == self._state_versions()
                and not (self.mu.requires_grad or self.rho.requires_grad)
            ):
                shift = self._mu_over_rho
                # Backward may run after a later reset or outer update.
                half = self._half_rho
                if g.requires_grad and torch.is_grad_enabled():
                    half = half.clone()
            else:
                rho = self.rho.to(calc_dtype)
                shift = self.mu.to(calc_dtype) / rho
                half = 0.5 * rho

            g_c = g.to(calc_dtype)
            if n_total != self.B:
                g_c = g_c.unflatten(0, (self.B, n_total // self.B))
                shift = shift.unsqueeze(1)
                half = half.unsqueeze(1)
            # update_ already stores normalized multipliers. Keep the original
            # order of scaling before addition at the ReLU boundary.
            g_hat = g_c * self._resid_scale if self._resid_scale != 1.0 else g_c
            shifted = F.relu(g_hat + shift)
            pen = (half.squeeze(-1) * shifted.square().sum(dim=-1)).reshape(n_total)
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
            self._refresh_penalty_()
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


class BatchedALMSession:
    """Fixed-shape, single-stream solver for repeated independent problems.

    Bind callbacks and a representative input, then call warmup(), capture()
    and replay(x_init). CUDA graphs are opt-in. Keep captured tensors alive
    and update problem data in place on the binding stream before replay.
    Callback control flow, shapes, dtypes and addresses must remain fixed.
    With constraints, trial_eval_fn may return (objective, raw constraints)
    together for no-grad line-search candidates only.
    Diagnostics default to zero tolerance. Do not mutate solver storage.
    """

    def __init__(
        self,
        x_init: Tensor,
        objective_fn: Callable[[Tensor], Tensor],
        constraints_fn: Callable[[Tensor], Tensor] | None = None,
        *,
        project_fn: Callable[[Tensor], Tensor] | None = None,
        trial_eval_fn: Callable[[Tensor], tuple[Tensor, Tensor]] | None = None,
        lbfgs_cfg: LBFGSConfig | None = None,
        alm_cfg: ALMConfig | None = None,
        use_cuda_graph: bool = False,
        warmup_iters: int = 2,
        feasibility_tol: float | None = None,
    ) -> None:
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
        if trial_eval_fn is not None:
            if constraints_fn is None:
                raise ValueError("`trial_eval_fn` requires `constraints_fn`")
            if not callable(trial_eval_fn):
                raise TypeError(f"expected callable for `trial_eval_fn`, got {type(trial_eval_fn).__name__}")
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

        self.x_buf = x_init.detach().clone()
        self._objective = objective_fn
        self._constraints = constraints_fn
        self._trial_eval = trial_eval_fn
        self._project = project_fn
        self._tol = feasibility_tol if feasibility_tol is not None else 0.0
        self._warmup_iters = n_warmup
        self._autocast = _autocast_disabled_active(device)
        self._owner = torch.cuda.current_stream(device) if device.type == "cuda" else None
        self._warmed = False
        self._solved = False
        self.capture_count = 0
        self.capture_ms = 0.0
        self._inner_graph: torch.cuda.CUDAGraph | None = None
        self._outer_graph: torch.cuda.CUDAGraph | None = None
        self._outer_iters = acfg.outer_iters if constraints_fn is not None else 1
        self._inner_iters = acfg.inner_iters if bsz else 0
        self._stream = (
            torch.cuda.Stream(device=device)
            if use_cuda_graph and self._owner is not None and bsz
            and (self._inner_iters or self._outer_iters > 1)
            else None
        )
        self.alm: AugmentedLagrangianState | None = None
        self.opt = BatchedLBFGS(bsz, dim, lcfg, dtype=dtype, device=device) if bsz else None
        if bsz:
            with self._guard(), torch.no_grad():
                self._project_initial()
                if constraints_fn is not None:
                    g0 = constraints_fn(self.x_buf.clone())
                    _require_real_float_tensor(g0, "constraints_fn(x)")
                    if g0.ndim != 2 or g0.shape[0] != bsz or g0.device != device:
                        raise ValueError(
                            f"expected constraints_fn to return shape ({bsz}, C) on {device}"
                        )
                    self.alm = AugmentedLagrangianState(
                        bsz, g0.shape[1], acfg, dtype=dtype, device=device
                    )

    def _guard(self):
        device = self.x_buf.device
        if torch.is_inference_mode_enabled():
            raise RuntimeError("BatchedALMSession requires autograd outside inference_mode")
        if self._autocast != _autocast_disabled_active(device):
            raise RuntimeError("autocast mode must match session initialization")
        if self._owner is not None and torch.cuda.current_stream(device) != self._owner:
            raise RuntimeError("use the CUDA stream that initialized this session")
        if self._autocast:
            return torch.amp.autocast(device_type=device.type, enabled=False)
        return nullcontext()

    def _project_initial(self) -> None:
        if self._project is None:
            return
        x = self.x_buf
        projected = self._project(x.clone())
        if (
            not isinstance(projected, Tensor)
            or projected.shape != x.shape
            or projected.device != x.device
            or projected.dtype != x.dtype
        ):
            raise ValueError(
                f"expected `project_fn` to return Tensor of shape {tuple(x.shape)}, "
                f"device {x.device}, dtype {x.dtype}"
            )
        x.copy_(projected)

    def _reset(self) -> None:
        if self.opt is not None:
            self.opt.reset_()
        if self.alm is not None:
            self.alm.reset_()

    def _loss(self, x: Tensor) -> Tensor:
        if self._trial_eval is not None and not torch.is_grad_enabled():
            assert self.alm is not None
            result = self._trial_eval(x)
            if not isinstance(result, tuple) or len(result) != 2:
                raise TypeError("expected trial_eval_fn to return a tuple (objective, raw_constraints)")
            f, raw_g = result
            n = x.shape[0]
            for name, value, shape in (
                ("objective", f, (n,)),
                ("raw_constraints", raw_g, (n, self.alm.C)),
            ):
                _require_real_float_tensor(value, f"trial_eval_fn {name}")
                if value.shape != shape or value.device != x.device or value.dtype != x.dtype:
                    raise ValueError(
                        f"expected trial_eval_fn {name} of shape {shape} on {x.device} "
                        f"with dtype {x.dtype}, got {tuple(value.shape)} on {value.device} "
                        f"with dtype {value.dtype}"
                    )
            return f + self.alm.penalty(raw_g)
        loss = self._objective(x)
        if self.alm is not None and self._constraints is not None:
            loss = loss + self.alm.penalty(self._constraints(x))
        return loss

    def _inner(self) -> None:
        assert self.opt is not None
        self.opt.step_(self.x_buf, self._loss, project_fn=self._project)

    @torch.no_grad()
    def _outer(self) -> None:
        assert self.alm is not None and self._constraints is not None and self.opt is not None
        self.alm.update_(self._constraints(self.x_buf.clone()))
        if self.alm.cfg.reset_lbfgs_on_outer:
            self.opt.reset_()

    def warmup(self) -> None:
        """Prime callbacks on a side stream once. Eager sessions need no setup."""
        if self._stream is None or self._warmed:
            return
        assert self._owner is not None
        with self._guard():
            self._stream.wait_stream(self._owner)
            with torch.cuda.stream(self._stream):
                initial = self.x_buf.clone()
                for _ in range(self._warmup_iters):
                    if self._inner_iters:
                        self._inner()
                    if self._outer_iters > 1:
                        self._outer()
                self.x_buf.copy_(initial)
                self._reset()
            self._owner.wait_stream(self._stream)
        self._warmed = True

    def capture(self) -> None:
        """Warm if needed and capture one reusable set of step graphs."""
        if self._stream is None or self.capture_count:
            return
        self.warmup()
        with self._guard(), torch.cuda.device(self.x_buf.device):
            start = time.perf_counter()
            if self._inner_iters:
                self._inner_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._inner_graph, stream=self._stream):
                    self._inner()
            if self._outer_iters > 1:
                self._outer_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._outer_graph, stream=self._stream):
                    self._outer()
            self.capture_ms = (time.perf_counter() - start) * 1000.0
            self.capture_count += 1

    def _execute(self) -> None:
        if self.opt is None:
            return
        inner = self._inner_graph.replay if self._inner_graph is not None else self._inner
        outer = self._outer_graph.replay if self._outer_graph is not None else self._outer
        for i in range(self._outer_iters):
            for _ in range(self._inner_iters):
                inner()
            if i + 1 < self._outer_iters:
                outer()

    def replay(
        self,
        x_init: Tensor,
        *,
        compute_diagnostics: bool = False,
        timing_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Return an independent solution and optional info["diagnostics"].

        Caller-owned CUDA timing events bracket the iterations only. Wait on
        the end event and read elapsed time separately when results are needed.
        """
        _require_real_float_tensor(x_init, "x_init")
        x = self.x_buf
        if x_init.shape != x.shape or x_init.dtype != x.dtype or x_init.device != x.device:
            raise ValueError(
                f"expected x_init shape {tuple(x.shape)}, dtype {x.dtype}, device {x.device}"
            )
        if self._stream is not None and not self.capture_count:
            raise RuntimeError("call capture() before CUDA graph replay")
        if timing_events is not None and self._owner is None:
            raise ValueError("timing_events require CUDA")
        with self._guard():
            self._solved = False
            with torch.no_grad():
                x.copy_(x_init)
                if self.opt is not None:
                    self._project_initial()
                self._reset()
            if timing_events is not None:
                timing_events[0].record(self._owner)
            self._execute()
            if timing_events is not None:
                timing_events[1].record(self._owner)
            self._solved = True
            result = x.clone()
        return result, {"diagnostics": self.diagnostics()} if compute_diagnostics else {}

    def diagnostics(self) -> dict[str, Tensor]:
        """Evaluate the last solution before changing any callback inputs."""
        if not self._solved:
            raise RuntimeError("call replay() before diagnostics()")
        with self._guard():
            return _final_diagnostics(
                self.x_buf, self._objective, self._constraints,
                self.alm.C if self.alm is not None else 0, self._tol,
            )


def solve_batched_alm(
    x_init: Tensor,
    objective_fn: Callable[[Tensor], Tensor],
    constraints_fn: Callable[[Tensor], Tensor] | None = None,
    *,
    project_fn: Callable[[Tensor], Tensor] | None = None,
    trial_eval_fn: Callable[[Tensor], tuple[Tensor, Tensor]] | None = None,
    lbfgs_cfg: LBFGSConfig | None = None,
    alm_cfg: ALMConfig | None = None,
    use_cuda_graph: bool = False,
    warmup_iters: int = 2,
    feasibility_tol: float | None = None,
) -> tuple[Tensor, dict[str, Any]]:
    """Run a fixed iteration budget. Set feasibility_tol to include final per-row
    diagnostics in info["diagnostics"] for raw constraints g(x) <= 0.
    Supply trial_eval_fn to share objective and raw constraint evaluation
    for no-grad line-search candidates only.
    Feasibility does not imply convergence. See docs/api/optim.md.
    """
    session = BatchedALMSession(
        x_init, objective_fn, constraints_fn, project_fn=project_fn,
        trial_eval_fn=trial_eval_fn,
        lbfgs_cfg=lbfgs_cfg, alm_cfg=alm_cfg, use_cuda_graph=use_cuda_graph,
        warmup_iters=warmup_iters, feasibility_tol=feasibility_tol,
    )
    session.capture()
    # Binding already projected the initial point. Preserve one-shot callback
    # counts and report completed CUDA work only at this timing boundary.
    solve_ms = 0.0
    if session.opt is not None:
        with session._guard():
            if x_init.is_cuda:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record(session._owner)
                session._execute()
                end.record(session._owner)
                end.synchronize()
                solve_ms = start.elapsed_time(end)
            else:
                t0 = time.perf_counter()
                session._execute()
                solve_ms = (time.perf_counter() - t0) * 1000.0
    session._solved = True
    info: dict[str, Any] = {
        "capture_ms": session.capture_ms,
        "solve_ms": solve_ms,
        "total_inner_steps": float(session._outer_iters * session._inner_iters),
    }
    if feasibility_tol is not None:
        info["diagnostics"] = session.diagnostics()
    return session.x_buf, info
