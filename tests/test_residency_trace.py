"""Offline Kineto fixtures. No framework import, GPU, or hardware skips."""

import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "audit_residency.py"
module = runpy.run_path(str(SCRIPT))
audit, PHASES, REPEATS = (module[k] for k in ("audit", "PHASES", "REPEATS"))


def fixture(extra=None, skip=None):
    events = []
    for i, phase in enumerate(sorted(PHASES)):
        e = dict(
            ph="X", pid=2, tid=5, ts=100 * i, dur=90, cat="user_annotation", name=phase
        )
        events.append(e)

        def launch(name):
            c = len(events) + 1
            events.append(
                dict(
                    e,
                    cat="cuda_runtime",
                    name=name,
                    ts=e["ts"] + 4,
                    dur=1,
                    args={"correlation": c},
                )
            )
            return c

        if phase.startswith("fixed/repeat"):
            c = launch("cudaLaunchKernel")
            events.append(
                dict(
                    e,
                    cat="kernel",
                    name="fixed",
                    pid=0,
                    tid=99,
                    ts=9900 - c,
                    args={"correlation": c},
                )
            )
        if phase == "sync":
            launch("cudaDeviceSynchronize")
        directions = []
        if phase.startswith("bridge/repeat") or phase == "roundtrip":
            directions = ["HtoD", "DtoH"]
        if phase in ("host", "scalar"):
            directions = ["DtoH"]
        if phase == "local":
            directions = ["DtoD"]
        if extra and extra[0] == phase:
            directions.append(extra[1])
        for d in directions:
            if skip == (phase, d):
                continue
            c = launch("cudaMemcpyAsync")
            # GPU activity deliberately outside the launch range and reordered.
            events.append(
                dict(
                    e,
                    cat="gpu_memcpy",
                    name="Memcpy " + d + " (test)",
                    tid=99,
                    pid=0,
                    ts=9000 - c,
                    args={"correlation": c, "bytes": 8},
                )
            )
    return events


# Use a delayed kernel and two bridge directions from autograd threads.
def worker_fixture():
    events = fixture()
    for e in events:
        if e["pid"] == 2:
            e.update(pid=193267, tid=193267)
    for phase in ("fixed/repeat1/vjp", "bridge/repeat2/vjp"):
        r = next(e for e in events if e["name"] == phase)
        op = dict(
            r,
            cat="cpu_op",
            name="autograd::engine::evaluate_function: MmBackward0",
            tid=193286,
            ts=r["ts"] + 1,
            dur=50,
        )
        for e in events:
            if e["cat"] == "cuda_runtime" and e["ts"] == r["ts"] + 4:
                e["tid"] = op["tid"]
                if e["name"] == "cudaLaunchKernel":
                    c = e["args"]["correlation"]
                    next(
                        g
                        for g in events
                        if g["cat"] == "kernel" and g["args"]["correlation"] == c
                    )["args"]["correlation"] = 301
                    e.update(
                        cat="cuda_driver",
                        name="cuLaunchKernelEx",
                        args={"External id": 529, "correlation": 301},
                    )
        events.append(op)
    events.append(
        dict(
            op,
            cat="cuda_runtime",
            name="cudaStreamSynchronize",
            ts=op["ts"] + 10,
            dur=1,
        )
    )
    return events


def test_delayed_device_events():
    result = audit(fixture()[::-1])
    assert result["counts"]["local"]["DtoD"] == 1
    assert result["counts"]["bridge/repeat2/infer"]["HtoD"] == 1


def test_autograd_worker():
    res = audit(worker_fixture()[::-1])
    assert len(res["worker_events"]) == 4
    assert res["counts"]["bridge/repeat2/vjp"]["sync"] == 1
    assert any(row[4:6] == [301, 529] for row in res["worker_events"])


def malformed():
    base = fixture()
    for phase in sorted(REPEATS):
        for d in ("HtoD", "DtoH"):
            if phase.startswith("fixed"):
                yield (fixture(extra=(phase, d)), phase + ": unexpected host copy")
            else:
                yield (fixture(skip=(phase, d)), phase + ": missing direction")
    yield (fixture(skip=("roundtrip", "DtoH")), "roundtrip: missing direction")
    yield (fixture(skip=("scalar", "DtoH")), "missing DtoH")
    yield ([e for e in base if e["name"] != "cudaDeviceSynchronize"], "missing sync")
    copy = next(e for e in base if e["cat"] == "gpu_memcpy")
    launch = next(e for e in base if e["name"] == "cudaMemcpyAsync")
    yield (base + [launch], "duplicate launch")
    yield (base + [copy], "duplicate GPU")
    yield ([e for e in base if e is not copy], "missing GPU activity")
    yield ([e for e in base if e is not launch], "unmatched")
    yield (
        [dict(e, name="Memcpy ???") if e is copy else e for e in base],
        "unknown copy direction",
    )
    yield ([dict(e, tid=7) if e is launch else e for e in base], "ambiguous or missing")
    yield ([dict(e, args={}) if e is copy else e for e in base], "missing correlation")
    yield (base + [base[0]], "duplicate CPU range")
    yield ([e for e in base if e["cat"] != "kernel"], "missing kernel evidence")

    w = worker_fixture()
    k = next(e for e in w if e["name"] == "cuLaunchKernelEx")
    op = next(e for e in w if e["cat"] == "cpu_op" and e["ts"] == k["ts"] - 3)
    g = next(e for e in w if e["cat"] == "kernel" and e["args"]["correlation"] == 301)
    sync = w[-1]

    def change(target, **kw):
        return [dict(e, **kw) if e is target else e for e in w]

    bad = "ambiguous or missing"
    for attr in [
        dict(tid=9),
        dict(pid=8),
        dict(name="aten::mm"),
        dict(cat="user_annotation"),
        dict(ts=k["ts"] + 1),
        dict(dur=3.5),
    ]:
        yield (change(op, **attr), bad)
    yield (w + [op], bad)
    yield (change(k, pid=8), bad)
    yield (change(sync, tid=101), bad)
    yield (w + [dict(sync, ts=k["ts"])], "forced sync")
    yield (w + [dict(k, tid=22, args={"correlation": 777})], bad)
    other = next(e for e in w if e["name"] == "fixed/repeat2/infer")
    yield (change(other, ts=op["ts"] - 1), bad)
    shift = other["ts"] - op["ts"] + 1
    yield ([dict(e, ts=e["ts"] + shift) if e is op or e is k else e for e in w], bad)
    yield ([e for e in w if e is not k], "orphan")
    yield ([e for e in w if e is not g], "missing kernel")
    yield (w + [g], "duplicate kernel")
    yield (w + [k], "duplicate kernel")
    yield (w + [dict(k, name="cudaMemcpyAsync")], "duplicate launch")
    for target in (k, g):
        yield (change(target, args={"External id": 529}), "missing correlation")
        yield (change(target, args={"correlation": True}), "missing correlation")


@pytest.mark.parametrize("events,expected", list(malformed()))
def test_reject_incomplete_or_unsafe_trace(events, expected):
    with pytest.raises(ValueError) as exc:
        audit(events)
    assert expected in str(exc.value)


def test_offline_replay_preserves_other_results(tmp_path):
    good = tmp_path / "good.json"
    bad = tmp_path / "bad.json"
    good.write_text(json.dumps({"traceEvents": worker_fixture()}))
    bad.write_text('{"traceEvents":[]}')
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(bad), str(good)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    first, second = map(json.loads, result.stdout.splitlines())
    assert "error" in first and "worker_events" in second


@pytest.mark.parametrize("case", ["curve", "grid", "scattered"])
def test_stale_cotangent_rejected(case):
    probe = runpy.run_path(str(SCRIPT.with_name("trace_residency.py")))
    first = probe["reference"](case)
    second = probe["reference"](case, alternate=True)
    for bridge in (False, True):
        old = probe["pullback_reference"](first, bridge)
        new = probe["pullback_reference"](second, bridge)
        # A stale result must fail for every checked leaf, including du and dv.
        pairs = zip(old, new, strict=True) if isinstance(old, tuple) else [(old, new)]
        for stale, expected in pairs:
            with pytest.raises(AssertionError, match="Arrays are not equal"):
                probe["oracle"]("repeat1", stale, expected)
