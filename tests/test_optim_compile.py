from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from rtgeomdl.optim import (
    ALMConfig,
    BatchedALMSession,
    BatchedLBFGS,
    ConvexHullBounds,
    LBFGSConfig,
)
from torch._dynamo.testing import CompileCounterWithBackend

DEVICES = ["cpu"]
if torch.backends.mps.is_available():
    DEVICES.append("mps")
if torch.cuda.is_available():
    DEVICES.append("cuda")


def _history(opt):
    return (
        opt.s_hist,
        opt.y_hist,
        opt.rho_hist,
        opt.valid_hist,
        opt.x_prev,
        opt.g_prev,
        opt.has_prev,
        opt._gamma,
    )


def _operation(name, device):
    if name in ("bounds", "trial"):
        bounds = ConvexHullBounds(
            np.r_[np.zeros(4), 0.5, np.ones(4)],
            3,
            [-2.0],
            [2.0],
            [3.0],
            [7.0],
            device=device,
            dtype=torch.float32,
        )
        duration = torch.tensor(2.0, device=device)

        def trial(x):
            g, (v, a) = bounds.violations_and_energy(x, duration)
            return v + a, torch.cat([g[key] for key in ("pos", "vel", "acc")], -1)

        return (trial if name == "trial" else bounds.violations_and_energy), ()

    opt = BatchedLBFGS(2, 5, dtype=torch.float32, device=device)
    x = torch.ones(2, 5, device=device)
    valid = torch.tensor([True, False], device=device)
    opt._update_history_(-x, -2 * x, valid)
    opt._update_history_(x, 2 * x, valid)
    return getattr(opt, name), _history(opt)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backend", ["eager", "aot_eager", "inductor"])
@pytest.mark.parametrize(
    "name", ["_compute_direction", "_update_history_", "_select_step", "bounds", "trial"]
)
def test_isolated_fullgraph(device, backend, name):
    eager, expected_state = _operation(name, device)
    target, state = _operation(name, device)
    counter = CompileCounterWithBackend(backend)
    try:
        compiled = torch.compile(target, fullgraph=True, backend=counter)
        for sign in (1, -1):
            x = sign * torch.arange(10, device=device, dtype=torch.float32).reshape(2, 5)
            args = {
                "_compute_direction": (x,),
                "_update_history_": (x, 2 * x, x[:, 1] > 0),
                "_select_step": (x[:, 2], x.flatten(), x != 0, -x[:, 1]),
                "bounds": (x.unsqueeze(-1), x.new_tensor(2.0)),
                "trial": (x.unsqueeze(-1),),
            }[name]
            expected = eager(*args)
            torch.testing.assert_close(compiled(*args), expected)
            torch.testing.assert_close(state, expected_state)
        assert counter.frame_count == 1
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch", [1, 32])
@pytest.mark.parametrize("m", [1, 3, 6, 12])
@pytest.mark.parametrize("k", [1, 5])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), 0.0])
def test_combined_trial_decisions(device, batch, m, k, value):
    x = torch.ones(batch, 3, device=device)

    def objective(z):
        if torch.is_grad_enabled():
            return z.square().sum(-1)
        return z.new_full((len(z),), value)

    def constraints(z):
        return z[:, :1] - 2.0

    def trial(z):
        assert not torch.is_grad_enabled()
        return objective(z), constraints(z)

    def solve(callback):
        session = BatchedALMSession(
            x,
            objective,
            constraints,
            trial_eval_fn=callback,
            alm_cfg=ALMConfig(outer_iters=2, inner_iters=3),
            lbfgs_cfg=LBFGSConfig(history_size=m, alphas=LBFGSConfig().alphas[:k]),
        )
        decisions = []
        select = session.opt._select_step

        def trace(*args):
            result = select(*args)
            decisions.append(result[:2])
            return result

        session.opt._select_step = trace
        result, _ = session.replay(x)
        alm = session.alm
        return decisions, (result, alm.mu, alm.rho, alm.prev_viol, *_history(session.opt))

    expected = solve(None)
    actual = solve(trial)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
    decisions, state = actual
    assert len(decisions) == 6
    idx, accepted = decisions[0]
    assert torch.equal(idx, torch.zeros_like(idx))
    assert torch.equal(accepted, torch.full_like(accepted, value == 0.0))
    if value != 0.0:
        assert torch.equal(state[0], x)


def test_cupti_dual_annotations_use_cpu_windows():
    from pathlib import Path
    from runpy import run_path

    script = Path(__file__).resolve().parents[1] / "benchmarks/optim_cupti.py"
    analyze = run_path(str(script))["analyze"]
    events = [
        {"name": name, "cat": cat, "ph": "X", "ts": start + offset, "dur": 5}
        for name, start in (("CALIB_SPAN", 0), ("SOLVE_SPAN", 10))
        for cat, offset in (("gpu_user_annotation", 4), ("user_annotation", 0))
    ]
    events += [
        {"name": "POST_WAIT", "cat": "user_annotation", "ph": "X", "ts": 20, "dur": 5},
        {"name": "cudaDeviceSynchronize", "cat": "cuda_runtime", "ts": 1},
        {"name": "cudaGraphLaunch", "cat": "cuda_runtime", "ts": 11},
    ]

    stats = analyze(events)
    assert stats["CALIB_SPAN"]["sync"] == 1
    assert stats["SOLVE_SPAN"]["graph_launches"] == 1
