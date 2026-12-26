"""Deterministic gate tests plus a real CPU smoke run without timing assertions."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "bench_size_sweep.py"
spec = importlib.util.spec_from_file_location("size_sweep", SCRIPT)
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)


def points(*values):
    return [
        dict(case=case, **sweep.summarize([value], 1000))
        for case, value in zip(sweep.cases("quick"), values)
    ]


def test_smooth_and_exact_threshold():
    result = sweep.evaluate(points(100, 115, 110), pytest.fail, 0.15)
    assert result["passed"]
    assert len(result["checks"]) == 2
    assert sweep.summarize(list(range(1, 21)), 5) == dict(
        elements=5,
        samples_us=list(range(1, 21)),
        median_us=10.5,
        p95_us=19,
        per_elem_ns=2100,
    )


@pytest.mark.parametrize(
    "values,repeat,direction",
    [
        ((100, 130), (100, 125), "forward"),
        ((130, 100), (125, 100), "reverse"),
        ((100, 130), (100, 101), None),
        ((100, 130), (130, 100), None),
    ],
)
def test_confirmation(values, repeat, direction):
    calls = []
    fresh = iter(points(*repeat))

    def measure(case):
        calls.append(case)
        return next(fresh)

    rows = points(*values)
    result = sweep.evaluate(rows, measure, 0.15)
    assert calls == [row["case"] for row in rows]
    assert result["passed"] == (direction is None)
    if direction:
        (failure,) = result["failures"]
        assert failure["direction"] == direction
        assert failure["confirmed_jump"] == 0.25
        assert failure["confirmation"] == points(*repeat)


def test_compare_flattened_cliff(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch, "set_num_threads", lambda count: None)
    baseline, candidate = tmp_path / "old.json", tmp_path / "new.json"
    rows = points(100, 130)
    monkeypatch.setattr(sweep, "cases", lambda suite: [r["case"] for r in rows])
    monkeypatch.setattr(sweep, "measure", lambda case, args: rows[case["B"] - 4])
    assert sweep.main(["--out", str(baseline)]) == 0
    rows[0].update(sweep.summarize([130], 1000))
    assert (
        sweep.main(["--compare", str(baseline), "--out", str(candidate), "--gate"]) == 1
    )
    (failure,) = json.loads(candidate.read_text())["gate"]["failures"]
    assert failure["comparison"] == "baseline"
    assert failure["left"]["B"] == 4
    assert failure["confirmed_jump"] == 0.3


def test_continuous_ranges_and_no_cross_window_checks():
    cases = list(sweep.cases("full"))
    for name, axis, expected in [
        ("batch", "B", range(1, 257)),
        ("controls", "M", range(18, 257)),
    ]:
        assert [c[axis] for c in cases if c["sweep"] == name] == list(expected)
    rows = [dict(case=c, per_elem_ns=1) for c in cases]
    checks = sweep.evaluate(rows, pytest.fail, 0.15)["checks"]
    for check in checks:
        a, b = check["left"], check["right"]
        assert b == {**a, a["axis"]: a[a["axis"]] + 1}
    assert {342, 608, 816, 1365, 1366, 1367, 1500, 1091} <= {
        c["left"]["N"] for c in checks if c["left"]["axis"] == "N"
    }


def test_quick_cpu(tmp_path):
    pytest.importorskip("torch")
    out = tmp_path / "quick.json"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--device",
            "cpu",
            "--suite",
            "quick",
            "--out",
            str(out),
        ],
        check=True,
    )
    report = json.loads(out.read_text())
    assert report["schema"] == 1
    assert report["gate"]["passed"] == (not report["gate"]["failures"])
    assert len(report["gate"]["checks"]) == 8
    assert [p["case"] for p in report["points"]] == list(sweep.cases("quick"))
    for point in report["points"]:
        assert {"peak_mem_bytes", "rss_bytes"} <= point.keys()
        assert len(point["samples_us"]) == report["config"]["repeats"]
        assert 0 < point["median_us"] <= point["p95_us"]
        assert point["per_elem_ns"] == point["median_us"] * 1000 / point["elements"]


@pytest.fixture
def comparison(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch, "set_num_threads", lambda count: None)
    rows = points(100, 100)
    monkeypatch.setattr(sweep, "cases", lambda suite: [row["case"] for row in rows])
    monkeypatch.setattr(sweep, "measure", lambda case, args: rows[case["B"] - 4])
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    assert sweep.main(["--out", str(baseline)]) == 0
    argv = ["--compare", str(baseline), "--out", str(candidate), "--gate"]
    return baseline, candidate, rows, argv


@pytest.mark.parametrize(
    "field",
    [
        "seed",
        "hardware",
        "torch",
        "platform",
        "timer",
        "device",
        "dtype",
        "threads",
        "mode",
        "suite",
        "warmup",
        "repeats",
        "schema",
    ],
)
@pytest.mark.parametrize("missing", [False, True])
def test_compare_metadata(comparison, field, missing, capsys):
    baseline, candidate, _, argv = comparison
    report = json.loads(baseline.read_text())
    target = report["config"] if field in report["config"] else report
    old = target.pop(field)
    if not missing:
        target[field] = old + 1 if isinstance(old, int) else "other"
    baseline.write_text(json.dumps(report))
    with pytest.raises(SystemExit) as exc:
        sweep.main(argv)
    assert exc.value.code == 2
    assert field in capsys.readouterr().err
    assert not candidate.exists()


@pytest.mark.parametrize("source", ["baseline", "candidate"])
@pytest.mark.parametrize(
    "field,value",
    [
        ("per_elem_ns", 101),
        ("median_us", 0),
        ("elements", False),
        ("per_elem_ns", float("nan")),
        ("elements", 0),
    ],
)
def test_compare_invalid_point(comparison, source, field, value, capsys):
    baseline, candidate, rows, argv = comparison
    report = json.loads(baseline.read_text())
    target = report["points"] if source == "baseline" else rows
    target[-1][field] = value
    baseline.write_text(json.dumps(report))
    with pytest.raises(SystemExit) as exc:
        sweep.main(argv)
    assert exc.value.code == 2
    assert source in capsys.readouterr().err
    assert not candidate.exists()


def test_compare_recomputes_roundoff(comparison):
    baseline, candidate, rows, argv = comparison
    report = json.loads(baseline.read_text())
    report["points"][0]["per_elem_ns"] += 1e-11
    baseline.write_text(json.dumps(report))
    rows[0]["per_elem_ns"] -= 1e-11
    assert sweep.main(argv) == 0
    gate = json.loads(candidate.read_text())["gate"]
    assert gate["passed"]
    assert all(check["forward"] == check["reverse"] == 0 for check in gate["checks"])


@pytest.mark.parametrize(
    "times,classification",
    [
        ([360, 359, 361, 360, 362, 361, 360], "amortization"),
        ([360, 450], "amortization"),
        ([1000, 500], "reverse_cliff"),
    ],
)
def test_batch_classification(times, classification):
    rows = [
        dict(case=c, **sweep.summarize([t], c["B"] * c["N"] * 21))
        for c, t in zip(sweep.cases("cuda_curve"), times)
    ]
    gate = sweep.evaluate(rows, lambda c: rows[c["B"] - 1], 0.15)
    assert gate["passed"] == (classification == "amortization")
    assert len(gate["checks"]) == len(times) - 1
    for check in gate["checks"]:
        assert check["classification"] == classification
        assert check["forward"] < 0 and check["reverse"] > 0.15
        assert check["confirmed"]


def test_forward_sample_boundary():
    rows = [
        dict(case=c, **sweep.summarize([t], c["B"] * c["N"] * 21))
        for c, t in zip(list(sweep.cases("quick"))[-4:], [100, 120])
    ]
    gate = sweep.evaluate(rows, lambda c: rows[c["N"] - 1365], 0.15)
    assert not gate["passed"]
    assert gate["failures"][0]["classification"] == "forward_slowdown"


def test_compare_corrupt_confirmation(comparison, capsys):
    baseline, _, _, argv = comparison
    report = json.loads(baseline.read_text())
    report["gate"]["checks"][0]["confirmation"] = [
        report["points"][0],
        {**report["points"][1], "per_elem_ns": 42},
    ]
    baseline.write_text(json.dumps(report))
    with pytest.raises(SystemExit) as exc:
        sweep.main(argv)
    assert exc.value.code == 2
    assert "confirmation right" in capsys.readouterr().err


@pytest.mark.parametrize("repeat,passed", [(950, True), (949, False)])
def test_reverse_cliff_requires_repeated_absolute_drop(repeat, passed):
    left, right = points(1000, 500)
    right.update(sweep.summarize([500], 2000))
    fresh = iter([left, {**right, **sweep.summarize([repeat], 2000)}])
    result = sweep.evaluate([left, right], lambda case: next(fresh), 0.15)
    assert result["passed"] == passed
    assert result["checks"][0]["violation"] != passed
