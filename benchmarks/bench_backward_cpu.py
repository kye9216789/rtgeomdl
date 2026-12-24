"""Paired CPU/MPS curve benchmark. Run with OMP_NUM_THREADS=1, archive stdout as JSONL."""

import argparse
import json
import platform
import time

import numpy as np
import scipy
import torch
from scipy.interpolate import BSpline

from rtgeomdl.torch import NurbsCurveLayer

BATCHES = (1, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256)
CONTROLS = (18, 32, 64, 128, 129, 160, 256)


def plans(m, device, dtype, layers, samples=1024):
    knots = np.r_[np.zeros(5), np.linspace(0, 1, m - 4), np.ones(5)]
    u = np.linspace(0, 1, samples)
    spline = BSpline(knots, np.eye(m), 5)
    basis = np.stack(
        [
            BSpline.design_matrix(u, knots, 5).toarray(),
            spline(u, nu=1),
            spline(u, nu=2),
        ],
        axis=1,
    )
    mat = torch.tensor(basis.reshape(-1, m), device=device, dtype=dtype)

    def dense(x):
        packed = x.transpose(1, 2).reshape(-1, m)
        return (packed @ mat.T).view(len(x), -1, len(u), 3).permute(0, 2, 3, 1)

    return {
        "dense": dense,
        **{
            name: cls(
                knots, 5, u, deriv_order=2, device=device, dtype=dtype, block_basis=mode
            )
            for name, (cls, mode) in layers.items()
        },
    }


def step(fn, x, separated, *, unbind=False):
    x.grad = None
    y = fn(x)
    if separated:
        if unbind:
            pos, vel, acc = y.unbind(dim=-2)
        else:
            pos, vel, acc = y[..., 0, :], y[..., 1, :], y[..., 2, :]
        loss = (
            pos.square().mean() + 0.1 * vel.square().mean() + 0.01 * acc.square().mean()
        )
    else:
        loss = y.contiguous().square().mean()
    loss.backward()
    if x.device.type == "mps":
        torch.mps.synchronize()
    return y.detach(), loss.detach(), x.grad


def measure(fns, x, separated, warmup, repeats, *, compare_unbind=False):
    ref = step(fns["dense"], x, separated)
    unbound = set()
    if compare_unbind:
        variants = {f"{name}_unbind": fn for name, fn in fns.items()}
        unbound = set(variants)
        fns = {**fns, **variants}
    errors = {}
    for name, fn in fns.items():
        actual = step(fn, x, separated, unbind=name in unbound)
        errors[name] = []
        for a, b in zip(actual, ref, strict=True):
            assert a.shape == b.shape
            errors[name].append([(a - b).abs().max().item(), b.abs().max().item()])
    samples = ref[0].shape[1]
    del ref, actual, a, b
    raw = {name: [] for name in fns}
    for i in range(warmup + repeats):
        for name in list(fns) if i % 2 == 0 else reversed(fns):
            start = time.perf_counter_ns()
            step(fns[name], x, separated, unbind=name in unbound)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if i >= warmup:
                raw[name].append(elapsed)
    stats = {
        name: np.percentile(values, [50, 95]).tolist() for name, values in raw.items()
    }
    print(
        json.dumps(
            dict(
                device=str(x.device),
                dtype=str(x.dtype),
                B=len(x),
                N=samples,
                M=x.size(1),
                separated=separated,
                errors=errors,
                ms=stats,
                raw=raw,
            ),
            allow_nan=False,
        ),
        flush=True,
    )


def main(extra=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--gate", action="store_true", help="Only B64 M256 FP64 CPU")
    parser.add_argument(
        "--block", action="store_true", help="Also measure forced block"
    )
    parser.add_argument(
        "--compare-unbind",
        action="store_true",
        help="Pair indexed and unbind variants of the same weighted loss",
    )
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup must be nonnegative and repeats must be positive")
    if args.gate and args.device != "cpu":
        parser.error("--gate requires CPU")
    print(
        json.dumps(
            dict(
                host=platform.platform(),
                torch=torch.__version__,
                scipy=scipy.__version__,
                threads=torch.get_num_threads(),
                interop=torch.get_num_interop_threads(),
                **vars(args),
            )
        ),
        flush=True,
    )
    layers = {"auto": (NurbsCurveLayer, "auto"), **(extra or {})}
    if args.block:
        layers["block"] = (NurbsCurveLayer, True)
    dtypes = [torch.float64] if args.gate else [torch.float32, torch.float64]
    for dtype in [torch.float32] if args.device == "mps" else dtypes:
        for m in [256] if args.gate else CONTROLS:
            fns = plans(m, args.device, dtype, layers)
            for batch in [64] if args.gate else BATCHES:
                torch.manual_seed(155)
                x = (
                    torch.randn(batch, m, 7, dtype=dtype)
                    .to(args.device)
                    .requires_grad_()
                )
                for separated in (True,) if args.compare_unbind else (True, False):
                    measure(
                        fns,
                        x,
                        separated,
                        args.warmup,
                        args.repeats,
                        compare_unbind=args.compare_unbind,
                    )


if __name__ == "__main__":
    main()
