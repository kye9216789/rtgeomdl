"""Fixed-layer latency sweeps. Use --gate for CI and --compare for a matched run.

Latency includes eager dispatch and device completion. Backward reuses a retained
graph. Normalize by scalar output count, including derivative channels. RSS is
the process lifetime high-water mark, not an allocation delta.
"""

import argparse
import json
import math
import platform
import statistics
import sys
import time
from itertools import pairwise
from pathlib import Path


def cases(suite):
    """Group by sweep name so gaps between boundary windows are never gated."""

    def sweep(name, axis, values, B=8, M=256, N=1024, kind="curve"):
        for value in values:
            point = dict(sweep=name, axis=axis, kind=kind, B=B, M=M, N=N)
            point[axis] = value
            yield point

    if suite == "quick":
        yield from sweep("batch", "B", range(4, 8), M=32, N=64)
        yield from sweep("controls", "M", range(18, 21), N=64)
        yield from sweep("samples", "N", range(1365, 1369))
    elif suite == "cuda_scattered":
        for n in (64, 1024, 8192, 16384):
            yield from sweep(
                f"uv{n}", "N", range(n - 1, n + 2), B=1, M=16, kind="surface"
            )
    else:
        if suite in ("full", "cuda_curve"):
            yield from sweep("batch", "B", range(1, 257))
            yield from sweep("controls", "M", range(18, 257))
        if suite == "cuda_curve":
            yield from sweep("small", "M", range(15, 19), B=32, N=64)
        else:
            yield from sweep("batch_edge", "B", range(4, 8), N=1368)
        for n in (342, 475, 608, 712, 816, 1091, 1366, 1434, 1500):
            yield from sweep(f"samples{n}", "N", range(n - 2, n + 3))
        yield from sweep("controls64", "N", range(1364, 1369), M=64)


def summarize(samples_us, elements):
    if not samples_us or any(not math.isfinite(t) or t <= 0 for t in samples_us):
        raise ValueError("expected positive finite timings")
    median = statistics.median(samples_us)
    return dict(
        samples_us=samples_us,
        elements=elements,
        median_us=median,
        p95_us=sorted(samples_us)[math.ceil(0.95 * len(samples_us)) - 1],
        per_elem_ns=median * 1000 / elements,
    )


def evaluate(rows, measure, threshold, baseline=None):
    """Confirm only the original direction. Baseline observations stay frozen."""
    checks = []
    failures = []

    def check(left, right, comparison):
        a, b = left["per_elem_ns"], right["per_elem_ns"]
        if not all(math.isfinite(t) and t > 0 for t in (a, b)):
            raise ValueError("invalid per-element latency")
        entry = dict(
            comparison=comparison,
            left=left["case"],
            right=right["case"],
            left_ns=a,
            right_ns=b,
            forward=(b - a) / a,
            reverse=(a - b) / b,
        )
        checks.append(entry)
        reverse = comparison == "adjacent" and a > b
        direction = "reverse" if reverse else "forward"
        if entry[direction] <= threshold:
            return
        first = measure(left["case"]) if comparison == "adjacent" else left
        second = measure(right["case"])
        low, high = first["per_elem_ns"], second["per_elem_ns"]
        if reverse:
            low, high = high, low
        jump = (high - low) / low
        entry.update(
            direction=direction,
            confirmation=[first, second],
            confirmed_jump=jump,
            confirmed=jump > threshold,
        )
        if entry["confirmed"]:
            failures.append(entry)

    for left, right in pairwise(rows):
        if left["case"]["sweep"] == right["case"]["sweep"]:
            check(left, right, "adjacent")
    if baseline is not None:
        for old, new in zip(baseline, rows, strict=True):
            if old["case"] != new["case"] or old["elements"] != new["elements"]:
                raise ValueError("baseline cases or output sizes differ")
            check(old, new, "baseline")
    return dict(
        threshold=threshold, checks=checks, failures=failures, passed=not failures
    )


def workload(case, args):
    import numpy as np
    import torch
    from rtgeomdl.torch import NurbsCurveLayer, NurbsSurfaceLayer

    def knots(m, degree):
        return np.r_[
            np.zeros(degree), np.linspace(0, 1, m - degree + 1), np.ones(degree)
        ]

    b, m, n = (case[key] for key in ("B", "M", "N"))
    options = dict(device=args.device, dtype=getattr(torch, args.dtype))
    u = np.linspace(0, 1, n)
    if case["kind"] == "curve":
        layer = NurbsCurveLayer(knots(m, 5), 5, u, deriv_order=2, **options)
        shape = (b, m, 7)
    else:
        k = knots(m, 3)
        v = np.random.default_rng(265).random(n)
        layer = NurbsSurfaceLayer(k, k, 3, 3, u, v, grid=False, **options)
        shape = (b, m, m, 3)
    x = torch.randn(
        shape, generator=torch.Generator().manual_seed(265), dtype=options["dtype"]
    ).to(args.device)
    x.requires_grad_(args.mode != "forward")
    y = layer(x)
    if args.mode == "forward":
        return lambda: layer(x), y.numel()
    seed = torch.ones_like(y).contiguous()
    if args.mode == "backward":
        return lambda: torch.autograd.grad(y, x, seed, retain_graph=True), y.numel()
    return lambda: torch.autograd.grad(layer(x), x, seed), y.numel()


def measure(case, args):
    import torch

    run, elements = workload(case, args)
    sync = {
        "cpu": lambda: None,
        "cuda": torch.cuda.synchronize,
        "mps": torch.mps.synchronize,
    }[args.device]
    for _ in range(args.warmup):
        run()
    sync()
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(args.repeats):
        start = time.perf_counter_ns()
        run()
        sync()
        samples.append((time.perf_counter_ns() - start) / 1000)
    peak = torch.cuda.max_memory_allocated() if args.device == "cuda" else None
    rss = None
    if sys.platform != "win32":
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            rss *= 1024
    return dict(
        case=case, peak_mem_bytes=peak, rss_bytes=rss, **summarize(samples, elements)
    )


def main(argv=None):
    import torch
    import rtgeomdl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--mode", choices=("forward", "backward", "fwd_bwd"), default="fwd_bwd"
    )
    parser.add_argument(
        "--suite",
        choices=("quick", "full", "cpu_boundaries", "cuda_curve", "cuda_scattered"),
        default="quick",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--jump-threshold", type=float, default=0.15)
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.threads < 1 or args.warmup < 0 or args.repeats < 1:
        parser.error("threads and repeats must be positive and warmup nonnegative")
    if not math.isfinite(args.jump_threshold) or args.jump_threshold < 0:
        parser.error("expected finite nonnegative jump threshold")
    if args.device == "mps" and args.dtype == "float64":
        parser.error("MPS requires float32")
    torch.set_num_threads(args.threads)
    config = {
        k: vars(args)[k]
        for k in ("device", "dtype", "threads", "mode", "suite", "warmup", "repeats")
    }
    baseline = None
    if args.compare:
        if args.compare.resolve() == args.out.resolve():
            parser.error("output would overwrite baseline")
        previous = json.loads(args.compare.read_text())
        if previous["config"] != config or previous["schema"] != 1:
            parser.error("baseline configuration or schema differs")
        baseline = previous["points"]

    def sample(case):
        return measure(case, args)

    rows = [sample(case) for case in cases(args.suite)]
    gate = evaluate(rows, sample, args.jump_threshold, baseline)
    report = dict(
        schema=1,
        config=config,
        torch=torch.__version__,
        rtgeomdl_path=rtgeomdl.__file__,
        rtgeomdl_version=getattr(rtgeomdl, "__version__", None),
        seed=265,
        gate_enabled=args.gate,
        timer="synchronized perf_counter_ns",
        platform=platform.platform(),
        hardware=torch.cuda.get_device_name()
        if args.device == "cuda"
        else platform.machine(),
        baseline=str(args.compare) if args.compare else None,
        points=rows,
        gate=gate,
    )
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for failure in gate["failures"]:
        print(
            failure["comparison"],
            failure["left"],
            failure["right"],
            failure["direction"],
            f"{failure['confirmed_jump']:.1%}",
        )
    print(f"{len(rows)} points, {len(gate['failures'])} confirmed regressions")
    return int(args.gate and not gate["passed"])


if __name__ == "__main__":
    sys.exit(main())
