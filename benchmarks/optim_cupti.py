"""Calibrated CUDA replay audit. Each cell uses one fresh Kineto process."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def analyze(events, *, kernel_names=None):
    def span(name):
        (marker,) = [
            e
            for e in events
            if e.get("name") == name
            and e.get("ph") == "X"
            and e.get("cat") == "user_annotation"
        ]
        return marker["ts"], marker["ts"] + marker["dur"]

    windows = {key: span(key) for key in ("CALIB_SPAN", "SOLVE_SPAN", "POST_WAIT")}
    stats = {
        key: {
            "h2d": 0,
            "d2h": 0,
            "sync": 0,
            "kernels": 0,
            "kernel_us": 0.0,
            "graph_launches": 0,
        }
        for key in windows
    }
    owners = {}
    for event in events:
        if event.get("cat") not in ("cuda_runtime", "cuda_driver"):
            continue
        for key, (start, end) in windows.items():
            if start <= event["ts"] < end:
                name = event["name"]
                record = stats[key]
                record["sync"] += int("Synchronize" in name)
                record["graph_launches"] += int("GraphLaunch" in name)
                correlation = event.get("args", {}).get("correlation")
                if (
                    correlation is not None
                    and owners.setdefault(correlation, key) != key
                ):
                    raise ValueError(f"Ambiguous correlation: {correlation}")
    for event in events:
        category = event.get("cat")
        if category not in ("kernel", "gpu_memcpy"):
            continue
        owner = owners.get(event.get("args", {}).get("correlation"))
        if owner is None:
            raise ValueError(f"Unattributed GPU activity: {event['name']}")
        record = stats[owner]
        if category == "kernel":
            if owner == "SOLVE_SPAN" and kernel_names is not None:
                kernel_names.add(event["name"])
            record["kernels"] += 1
            record["kernel_us"] += event["dur"]
        else:
            name = event["name"].lower()
            if "htod" in name or "h2d" in name:
                record["h2d"] += 1
            elif "dtoh" in name or "d2h" in name:
                record["d2h"] += 1
            elif "dtod" not in name and "d2d" not in name:
                raise ValueError(f"Unknown transfer direction: {name}")
    return stats


def capture(case, dtype, mode, path, preset):
    import torch
    from bench_optim import current, make_session

    x, session = make_session(
        current,
        case,
        "cuda",
        getattr(torch, dtype),
        mode == "graph",
        path == "trial",
        preset,
    )
    for _ in range(3):
        session.replay(x)
    with tempfile.TemporaryDirectory() as folder:
        result = calibrated_trace(
            lambda: session.replay(x), x, Path(folder) / "profile.json", mode == "graph"
        )
    print(
        json.dumps(
            dict(case=case, dtype=dtype, mode=mode, path=path, preset=preset, **result)
        ),
        flush=True,
    )
    return int(not result["passed"])


def calibrated_trace(run, x, file, replay):
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function

    host = torch.empty_like(x, device="cpu", pin_memory=True)
    probe = torch.empty_like(x)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        with record_function("CALIB_SPAN"):
            probe.copy_(host, non_blocking=True)
            host.copy_(probe, non_blocking=True)
            torch.cuda.synchronize()
        with record_function("SOLVE_SPAN"):
            run()
        with record_function("POST_WAIT"):
            torch.cuda.synchronize()
    trace.export_chrome_trace(str(file))
    return assess(json.loads(file.read_text())["traceEvents"], replay)


def assess(events, replay):
    names = set()
    stats = analyze(events, kernel_names=names)
    calib, solve = stats["CALIB_SPAN"], stats["SOLVE_SPAN"]
    keys = ("h2d", "d2h", "sync")
    calibrated = all(calib[k] > 0 for k in keys) and stats["POST_WAIT"]["sync"] > 0
    passed = (
        calibrated
        and not any(solve[k] for k in keys)
        and solve["kernels"] > 0
        and solve["kernel_us"] > 0
        and bool(solve["graph_launches"]) == replay
    )
    return dict(
        calibrated=calibrated, passed=passed, kernel_names=sorted(names), **stats
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=["A", "B", "C", "D1", "D32", "D64"],
        default=["A", "B", "C", "D1", "D32", "D64"],
    )
    parser.add_argument(
        "--dtypes",
        nargs="+",
        choices=["float32", "float64"],
        default=["float32", "float64"],
    )
    parser.add_argument(
        "--modes", nargs="+", choices=["eager", "graph"], default=["eager", "graph"]
    )
    parser.add_argument("--path", choices=["trial", "split"], default="trial")
    parser.add_argument(
        "--preset", choices=["bounds", "obstacles"], default="obstacles"
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    import torch

    if not torch.cuda.is_available():
        parser.error("CUDA and CUPTI are required for the optimizer audit")
    failed = False
    for case in args.cases:
        path = "split" if case.startswith("D") else args.path
        for dtype in args.dtypes:
            for mode in args.modes:
                if args.worker:
                    return capture(case, dtype, mode, path, args.preset)
                command = [
                    sys.executable,
                    __file__,
                    "--worker",
                    "--cases",
                    case,
                    "--dtypes",
                    dtype,
                    "--modes",
                    mode,
                    "--path",
                    path,
                    "--preset",
                    args.preset,
                ]
                failed |= subprocess.run(command, check=False).returncode != 0
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
