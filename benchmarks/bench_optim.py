"""Paired optimizer replay benchmark, emitting one JSON object per workload.

Run from a checkout with its matching editable install. --baseline points to
another checkout with compatible native and Torch APIs. Only its optim package
is loaded. Use a separate --log-mps pass with PYTORCH_MPS_LOG_PROFILE_INFO=7
and combine stdout and stderr to count id=K and id=G within each window.
"""

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtgeomdl
import rtgeomdl.optim as current
import torch
from rtgeomdl.torch import NurbsCurveLayer

SHAPES = {"A": (1, 16), "B": (32, 16), "C": (64, 24), "D1": (1, 16), "D32": (32, 16), "D64": (64, 16)}


def load_baseline(root):
    with (
        patch.dict(sys.modules),
        patch.object(rtgeomdl, "__path__", [str(root / "python/rtgeomdl")]),
        patch.object(rtgeomdl, "optim", current),
    ):
        for name in list(sys.modules):
            if name == "rtgeomdl.optim" or name.startswith("rtgeomdl.optim."):
                del sys.modules[name]
        return importlib.import_module("rtgeomdl.optim")


def make_session(api, case, device, dtype, graph, trial, preset):
    batch, n = SHAPES[case]
    pure = case.startswith("D")
    obstacles = preset == "obstacles"
    options = {"device": device, "dtype": dtype}
    x = torch.tensor(np.random.default_rng(380).normal(0, 0.24, (batch, n * 7)), **options)
    knots = np.r_[np.zeros(3), np.linspace(0, 1, n - 2), np.ones(3)]
    bounds = api.ConvexHullBounds(knots, 3, *([v] * 7 for v in (-0.6, 0.6, 2.0, 12.0)), **options)
    duration = x.new_tensor(2.0) if obstacles else 4.0
    if obstacles and not pure:
        layer = NurbsCurveLayer(knots, 3, np.linspace(0, 1, 32), **options)
        centers = x.new_tensor([[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, -0.2, 0.0]])

    def cost(cp, energy):
        v, a = energy
        f = 0.1 * v + 0.001 * a
        if obstacles:
            f = f + cp[:, 0].square().sum(-1) + cp[:, -1].square().sum(-1)
        return f

    def residual(cp, g):
        if obstacles:
            points = layer(cp).reshape(len(cp), 32, 7)[..., :3]
            extra = (0.01 - (points.unsqueeze(-2) - centers).square().sum(-1)).flatten(1)
        else:
            extra = cp.square().sum(-1) - 0.28
        return torch.cat([g["pos"], g["vel"], g["acc"], extra], -1)

    def objective(z):
        if pure and not obstacles:
            return z.square().sum(-1)
        cp = z.view(-1, n, 7)
        return cost(cp, bounds.smoothness_energy(cp, duration))

    def constraints(z):
        cp = z.view(-1, n, 7)
        return residual(cp, bounds.violations(cp, duration))

    def shared(z):
        cp = z.view(-1, n, 7)
        g, energy = bounds.violations_and_energy(cp, duration)
        return cost(cp, energy), residual(cp, g)

    kwargs = {"trial_eval_fn": shared} if trial and not pure else {}
    if obstacles and not pure:
        kwargs["project_fn"] = lambda z: z.clamp(-0.6, 0.6)
    session = api.BatchedALMSession(
        x,
        objective,
        None if pure else constraints,
        alm_cfg=api.ALMConfig(outer_iters=6, inner_iters=90 if pure else 15),
        use_cuda_graph=graph,
        **kwargs,
    )
    session.capture()
    return x, session


def state(session):
    opt, alm = session.opt, session.alm
    values = (
        session.x_buf,
        opt.s_hist,
        opt.y_hist,
        opt.rho_hist,
        opt.valid_hist,
        opt.x_prev,
        opt.g_prev,
        opt.has_prev,
        opt._gamma,
    )
    if alm is not None:
        values += (alm.mu, alm.rho, alm.prev_viol)
    return values


def check_state(reference, candidate):
    left, right = state(reference), state(candidate)
    assert len(left) == len(right) == (9 if reference.alm is None else 12)
    torch.testing.assert_close(left, right, atol=0, rtol=0)


def summarize(samples):
    times = np.array(samples)
    delta = times[1] - times[0]
    draws = np.random.default_rng(383).choice(delta, size=(10000, len(delta)))
    return {
        "median_ms": np.median(times, axis=1).tolist(),
        "p10_p90_ms": np.percentile(times, [10, 90], axis=1).T.tolist(),
        "delta_ms": float(np.median(delta)),
        "ci95_ms": np.percentile(np.median(draws, axis=1), [2.5, 97.5]).tolist(),
        "samples_ms": samples,
    }


def compare(args, baseline, case, path):
    device = args.device
    sync = {"cpu": lambda: None, "mps": torch.mps.synchronize, "cuda": torch.cuda.synchronize}[device]
    sessions = []
    for api, trial in ((baseline, False), (current, path == "trial")):
        x, session = make_session(
            api, case, device, getattr(torch, args.dtype), args.graph, trial, args.preset
        )
        sessions.append(session)
        for _ in range(3):
            session.replay(x)
        sync()
    if args.log_mps:
        for label, session in zip(("baseline", path), sessions):
            print("BEGIN", case, path, label, flush=True)
            session.replay(x)
            sync()
            print("END", flush=True)
        return
    samples = [[], []]
    peak = [0, 0]
    for i in range(args.pairs):
        for j in (i % 2, 1 - i % 2):
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
            start = time.perf_counter_ns()
            sessions[j].replay(x)
            sync()
            samples[j].append((time.perf_counter_ns() - start) / 1e6)
            if device == "cuda":
                peak[j] = max(peak[j], torch.cuda.max_memory_allocated() - before)
        check_state(*sessions)
    changed = -x
    for session in sessions:
        session.replay(changed)
    check_state(*sessions)
    if args.graph:
        _, eager = make_session(baseline, case, device, x.dtype, False, False, args.preset)
        eager.replay(changed)
        check_state(eager, sessions[1])
    result = summarize(samples)
    result.update(
        case=case,
        path=path,
        device=device,
        dtype=args.dtype,
        preset=args.preset,
        graph=args.graph,
        exact_states=len(state(sessions[0])),
        capture_ms=[s.capture_ms for s in sessions],
    )
    if device == "cuda":
        result["peak_extra_allocated_bytes"] = peak
    if sys.platform != "win32":
        import resource

        result["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--preset", choices=["bounds", "obstacles"], default="bounds")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--log-mps", action="store_true")
    parser.add_argument("--pairs", type=int, default=11)
    parser.add_argument("--cases", nargs="+", choices=SHAPES, default=["A", "B", "C", "D32"])
    parser.add_argument("--paths", nargs="+", choices=["split", "trial"], default=["split", "trial"])
    args = parser.parse_args()
    if args.pairs < 1 or (args.graph and args.device != "cuda"):
        parser.error("pairs must be positive and graphs require CUDA")
    if args.device == "mps" and (
        args.dtype != "float32" or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        parser.error("MPS requires float32 and PYTORCH_ENABLE_MPS_FALLBACK=0")
    if args.log_mps and (args.device != "mps" or os.getenv("PYTORCH_MPS_LOG_PROFILE_INFO") != "7"):
        parser.error("--log-mps requires MPS with PYTORCH_MPS_LOG_PROFILE_INFO=7")
    baseline = load_baseline(args.baseline.resolve()) if args.baseline else current
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "threads": torch.get_num_threads(),
                "baseline": baseline.__file__,
                "candidate": current.__file__,
                "version": rtgeomdl.__version__,
                "core": rtgeomdl._core.__file__,
            }
        ),
        flush=True,
    )
    for case in args.cases:
        for path in ["split"] if case.startswith("D") else args.paths:
            compare(args, baseline, case, path)


if __name__ == "__main__":
    main()
