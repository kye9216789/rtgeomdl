"""Shared paired measurements and isolated Kineto workers for cubic training."""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import BSpline

if __package__:
    from .optim_cupti import calibrated_trace
else:
    from optim_cupti import calibrated_trace


DTYPES = {"fp32": torch.float32, "fp64": torch.float64}


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--profile", choices=["quick", "full"], default="quick")
    p.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--dtypes", default="fp32,fp64")
    p.add_argument("--modes", default="eager")
    p.add_argument("--layouts", default="contiguous,strided")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=11)
    p.add_argument("--seed", type=int, default=404)
    p.add_argument("--cupti", action="store_true")
    p.add_argument("--out-json", type=Path)
    p.add_argument("--audit-cell", help=argparse.SUPPRESS)
    p.add_argument("--shard", default="0/1", help="zero-based pair partition i/count")
    return p


def settings(p):
    a = p.parse_args()
    if a.audit_cell:
        return a
    for key, choices in (
        ("dtypes", DTYPES),
        ("modes", ("eager", "inductor", "cudagraph")),
        ("layouts", ("contiguous", "strided")),
    ):
        values = getattr(a, key).split(",")
        if not all(x in choices for x in values):
            p.error(f"invalid {key}, choose from {list(choices)}")
        setattr(a, key, values)
    if a.warmup < 1 or a.repeats < 1:
        p.error("warmup and repeats must be positive")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    if a.cupti and (a.device != "cuda" or not a.out_json):
        p.error("--cupti requires CUDA and --out-json")
    try:
        a.index, a.count = map(int, a.shard.split("/"))
        if not 0 <= a.index < a.count:
            raise ValueError
    except ValueError:
        p.error("expected --shard i/count with 0 <= i < count")
    return a


def git_head(folder):
    if not (folder / ".git").exists():
        return None
    result = subprocess.run(
        ["git", "-C", str(folder), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or None


def package_info(name):
    spec = importlib.util.find_spec(name)
    if not spec or not spec.origin:
        return None
    folder = Path(spec.origin).resolve().parent
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        dist = None
    direct = json.loads(dist.read_text("direct_url.json") or "{}") if dist else {}
    binaries = {}
    commit = direct.get("vcs_info", {}).get("commit_id")
    if name in ("lieflow", "chronopath", "rtgeomdl", "torchcurves"):
        for file in folder.rglob("*"):
            if file.suffix in (".so", ".pyd", ".dylib"):
                with file.open("rb") as stream:
                    binaries[str(file)] = hashlib.file_digest(
                        stream, "sha256"
                    ).hexdigest()
        if not commit and "site-packages" not in folder.parts:
            commit = next(
                (git_head(root) for root in folder.parents if (root / ".git").exists()),
                None,
            )
    return {
        "version": dist.version if dist else None,
        "path": str(folder),
        "commit": commit,
        "declared_commit": os.getenv(name.upper() + "_COMMIT"),
        "archive": direct.get("archive_info", {}).get("hashes"),
        "binaries": binaries,
    }


def environment(a):
    packages = {
        name: package_info(name)
        for name in (
            "rtgeomdl",
            "torchcurves",
            "chronopath",
            "lieflow",
            "torch",
            "triton",
            "numpy",
            "scipy",
        )
    }
    return {
        "git_sha": git_head(Path(__file__).resolve().parents[1]),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if a.device == "cuda" else None,
        "settings": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()
        },
    }


def knots(n, dtype):
    grid = torch.linspace(0, 1, n - 2, dtype=torch.float64)
    return torch.cat((grid[:1].expand(3), grid, grid[-1:].expand(3))).to(dtype)


def leaf(x, c):
    x = x.to(device=c["device"], dtype=DTYPES[c["dtype"]])
    if c["layout"] == "strided":
        x = torch.stack((x, x), dim=-1)[..., 0]
    return x.requires_grad_()


def scipy_jets(x, points, k, order, w=None):
    """FP64 SciPy basis with local derivatives for autograd through cubic jets."""
    basis = BSpline(k.numpy(), np.eye(len(points)), 3)
    delta = x - x.detach()
    matrices = [torch.from_numpy(basis(x.detach().numpy(), nu=i)) for i in range(4)]

    def at(i):
        value = matrices[i]
        if i < 3:
            value = value + delta[:, None] * matrices[i + 1]
        if i == 0:
            value = value + 0.5 * delta[:, None].square() * matrices[2]
        return value

    if w is None:
        return torch.stack([at(i) @ points for i in range(order + 1)], 1)
    weighted = [at(i) * w for i in range(order + 1)]
    den = [v.sum(-1, keepdim=True) for v in weighted]
    jets = [weighted[0] @ points / den[0]]
    if order:
        jets.append((weighted[1] @ points - den[1] * jets[0]) / den[0])
        jets.append(
            (weighted[2] @ points - 2 * den[1] * jets[1] - den[2] * jets[0]) / den[0]
        )
    return torch.stack(jets, 1)


def evaluate(fn, inputs, action):
    y = fn()
    if action == "forward":
        return (y,)
    loss = y if y.ndim == 0 else y.square().mean()
    grads = torch.autograd.grad(loss, inputs, create_graph=action == "higher")
    if action == "higher":
        return (y, *grads, *torch.autograd.grad(sum(g.sum() for g in grads), inputs))
    return (y, *grads)


@dataclass
class Work:
    forward: Callable
    inputs: tuple
    reference: Callable
    checks: Callable | None = None


def compare(actual, expected, dtype):
    errors = []
    per_order = {}
    passed = True
    atol, rtol = (3e-5, 3e-4) if dtype == "fp32" else (2e-10, 2e-9)
    for x, y in zip(actual, expected, strict=True):
        x, y = x.detach().cpu().double(), y.detach().cpu().double()
        if (
            x.shape != y.shape
            or not torch.isfinite(x).all()
            or not torch.isfinite(y).all()
        ):
            raise ValueError(f"nonfinite or inconsistent shapes {x.shape}, {y.shape}")
        diff = (x - y).abs()
        if not errors and x.ndim == 4:
            per_order["jet_max_abs"] = diff.amax((0, 1, 3)).tolist()
        errors.append(float(diff.max()))
        passed &= torch.allclose(x, y, atol=atol, rtol=rtol)
    return {
        "max_abs": errors,
        "atol": atol,
        "rtol": rtol,
        "passed": passed,
        **per_order,
    }


def prepare(work, c, record):
    action = c["action"]
    mode = c["mode"]
    cuda = c["device"] == "cuda"
    if mode == "cudagraph" and not cuda:
        raise NotImplementedError("CUDA Graph requires CUDA")
    fn = work.forward
    if mode == "inductor":
        fn = torch.compile(fn, backend="inductor", fullgraph=True)

    def run():
        return evaluate(fn, work.inputs, action)

    if mode == "inductor":
        run()
        record["forward_graph_breaks"] = 0
    if cuda:
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
    if mode == "cudagraph":
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(c["warmup"]):
                run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = run()

        def replay():
            graph.replay()
            return outputs

        hot = replay
    else:
        hot = run
    for _ in range(c["warmup"]):
        hot()
    if cuda:
        torch.cuda.synchronize()
        record["peak_increment_bytes"] = torch.cuda.max_memory_allocated() - baseline
        record["reserved_increment_bytes"] = torch.cuda.max_memory_reserved() - reserved
    if mode == "cudagraph":
        x = work.inputs[0]
        saved = x.detach().clone()
        with torch.no_grad():
            x.mul_(0.97).add_(0.01)
        try:
            changed = evaluate(work.forward, work.inputs, action)
            record["changed_replay"] = compare(hot(), changed, c["dtype"])
            if not record["changed_replay"]["passed"]:
                raise NumericalMismatch("changed-input replay mismatch")
        finally:
            with torch.no_grad():
                x.copy_(saved)
    return hot


def measure(run, events):
    if events:
        start, end = events
        torch.cuda.synchronize()
    t = time.perf_counter_ns()
    if events:
        start.record()
    _result = run()
    if events:
        end.record()
        end.synchronize()
    wall = (time.perf_counter_ns() - t) / 1e6
    return wall, start.elapsed_time(end) if events else None


def summary(samples, queries):
    median, p95 = np.percentile(samples, [50, 95]).tolist()
    return {
        "samples_ms": samples,
        "median_ms": median,
        "p95_ms": p95,
        "queries_per_s": 1000 * queries / median if median else None,
    }


class NumericalMismatch(ValueError):
    pass


def failure(exc, c):
    if isinstance(exc, ModuleNotFoundError):
        status = "missing_dependency"
    elif isinstance(exc, NumericalMismatch):
        status = "mismatch"
    elif isinstance(exc, NotImplementedError) or (
        c.get("action") == "higher" and "support" in str(exc)
    ):
        status = "unavailable"
    elif c["workload"] == "e2e":
        status = "upstream_error"
    else:
        status = "error"
    return {"status": status, "reason": f"{type(exc).__name__}: {exc}"}


def audit_worker(payload, build):
    c = payload["cell"]
    try:
        work = build(c)
        run = prepare(work, c, {})
        result = calibrated_trace(
            run, work.inputs[0], Path(payload["trace"]), c["mode"] == "cudagraph"
        )
        if (
            c["implementation"] in ("rtgeomdl", "native", "loop", "connected")
            and c["workload"] != "map"
        ):
            result["dynamic_kernel"] = any(
                "_dynamic_curve" in name for name in result["kernel_names"]
            )
            result["passed"] &= result["dynamic_kernel"]
    except Exception as exc:  # noqa: BLE001
        result = dict(passed=False, **failure(exc, c))
    Path(payload["result"]).write_text(json.dumps(result, allow_nan=False))


def audit(script, c, path):
    folder = path.with_suffix(".traces")
    folder.mkdir(parents=True, exist_ok=True)
    trace = folder / (
        hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest() + ".json"
    )
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / "result.json"
        payload = json.dumps({"cell": c, "trace": str(trace), "result": str(result)})
        proc = subprocess.run(
            [sys.executable, str(script), "--audit-cell", payload],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode or not result.exists():
            return {
                "passed": False,
                "reason": f"worker exit {proc.returncode}: {proc.stderr[-2000:]}",
            }
        evidence = json.loads(result.read_text())
        if trace.is_file():
            with trace.open("rb") as stream:
                evidence.update(
                    trace=str(trace),
                    trace_sha256=hashlib.file_digest(stream, "sha256").hexdigest(),
                )
        elif evidence.get("passed"):
            return {"passed": False, "reason": "worker produced no trace"}
        return evidence


def paired(c, implementations, build, a, script):
    if c["mode"] == "inductor":
        torch._dynamo.reset()
    active = []
    rows = []
    cuda = c["device"] == "cuda"
    for name in implementations:
        cell = dict(c, implementation=name)
        row = {
            "cell": cell,
            "status": "ok",
            "reason": None,
            "device": None,
            "peak_increment_bytes": None,
        }
        rows.append(row)
        try:
            work = build(cell)
            if work.checks:
                row["checks"] = work.checks()
            run = prepare(work, cell, row)
            row["accuracy"] = compare(run(), work.reference(), c["dtype"])
            if not row["accuracy"]["passed"]:
                row.update(status="mismatch", reason="reference disagreement")
                continue
            active.append((row, run, [], []))
        except Exception as exc:  # noqa: BLE001
            row.update(failure(exc, cell))
    events = ()
    if cuda and active:
        events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
        for event in events:
            event.record()
    for repeat in range(a.repeats):
        for row, run, wall, device in active[:: 1 if repeat % 2 == 0 else -1]:
            if row["status"] != "ok":
                continue
            try:
                w, d = measure(run, events)
                wall.append(w)
                if cuda:
                    device.append(d)
            except Exception as exc:  # noqa: BLE001
                row.update(failure(exc, row["cell"]))
    for row, run, wall, device in active:
        if row["status"] != "ok":
            continue
        row["wall"] = summary(wall, c["queries"])
        if cuda:
            row["device"] = summary(device, c["queries"])
        if a.cupti:
            try:
                row["cupti"] = audit(script, row["cell"], a.out_json)
            except (OSError, ValueError) as exc:
                row["cupti"] = {"passed": False, "reason": str(exc)}
            if not row["cupti"]["passed"]:
                row.update(
                    status="audit_failed",
                    reason=row["cupti"].get("reason", "CUPTI gate failed"),
                )
    return rows


def sweep(a, script, cases, build, **info):
    if a.audit_cell:
        torch.manual_seed(json.loads(a.audit_cell)["cell"]["seed"])
        return audit_worker(json.loads(a.audit_cell), build)
    header = dict(schema_version=1, environment=environment(a), **info)
    torch.manual_seed(a.seed)
    if a.out_json:
        a.out_json.parent.mkdir(parents=True, exist_ok=True)
    output = a.out_json.open("w") if a.out_json else sys.stdout
    try:
        output.write(json.dumps(header, allow_nan=False)[:-1] + ',"rows":[')
        sep = ""
        for i, (case, names) in enumerate(cases):
            if i % a.count != a.index:
                continue
            c = dict(case, device=a.device, seed=a.seed, warmup=a.warmup, pair=i)
            rows = paired(c, names, build, a, script)
            for row in rows:
                output.write(sep + json.dumps(row, allow_nan=False))
                sep = ",\n"
            output.flush()
        output.write("]}\n")
    finally:
        if a.out_json:
            output.close()
