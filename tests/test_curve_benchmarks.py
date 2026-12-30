import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")
pytest.importorskip("rtgeomdl.torch")


@pytest.fixture(scope="module")
def modules():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
        import bench_robotics_e2e
        import bench_vs_torchcurves
        import curve_training
        import optim_cupti

        yield curve_training, bench_vs_torchcurves, bench_robotics_e2e, optim_cupti


def config(**kwargs):
    return dict(
        B=3,
        N=8,
        D=7,
        Q=5,
        M=4,
        dtype="fp64",
        device="cpu",
        seed=404,
        layout="strided",
        queries=15,
        action="vjp",
        mode="eager",
        warmup=1,
        **kwargs,
    )


@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize("weights", ["none", "shared", "distinct"])
def test_loop_native_joint_vjp(modules, order, weights):
    bench, _, robot, _ = modules
    c = config(workload="op", order=order, weights=weights)
    results = []
    for name in ("loop", "native"):
        work = robot.build(dict(c, implementation=name))
        assert all(not v.is_contiguous() for v in work.inputs)
        actual = bench.evaluate(work.forward, work.inputs, c["action"])
        assert len(actual) == (3 if weights == "none" else 4)
        assert bench.compare(actual, work.reference(), "fp64")["passed"]
        results.append(actual)
    for x, y in zip(*results, strict=True):
        torch.testing.assert_close(x, y, atol=2e-11, rtol=2e-11)


def test_chain_rule_gradients(modules):
    _, _, robot, _ = modules
    c = config(workload="op", order=2, weights="distinct", implementation="native")
    work = robot.build(c)
    t, p, w = work.inputs
    plan = robot.rt.prepare_curve_knots(robot.bench.knots(8, t.dtype), 3, dtype=t.dtype)
    u = 0.1 + 0.7 * t.square()
    q, qd, qdd = robot.chain_rule(
        robot.jets(u, p, plan, 2, w), 1.4 * t, torch.full_like(t, 1.4)
    )
    first = torch.autograd.grad(q.sum(), t, create_graph=True)[0]
    second = torch.autograd.grad(first.sum(), t)[0]
    torch.testing.assert_close(first, qd.sum(-1))
    torch.testing.assert_close(second, qdd.sum(-1))


@pytest.mark.parametrize("workload", ["owned", "external", "map"])
@pytest.mark.parametrize("mapping", ["none", "real.rational", "real.arctan"])
def test_bank_higher(modules, workload, mapping):
    bench, bank, _, _ = modules
    c = config(workload=workload, mapping=mapping, implementation="rtgeomdl")
    work = bank.build(dict(c, action="higher"))
    result = bench.evaluate(work.forward, work.inputs, "higher")
    assert bench.compare(result, work.reference(), "fp64")["passed"]
    assert all(v.grad is None for v in work.inputs)


def test_schema_and_missing(modules, tmp_path, monkeypatch):
    bench, bank, robot, _ = modules
    for name in ("torchcurves", "chronopath.kinematics", "lieflow.torch"):
        monkeypatch.setitem(sys.modules, name, None)
    assert robot.inspect_libs()["lieflow.torch"]["status"] == "missing_dependency"
    path = tmp_path / "run.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["bench", "--out-json", str(path), "--device", "cpu", "--repeats", "2"],
    )
    args = bench.settings(bench.parser("test"))
    c = config(workload="external", mapping="none")
    bench.sweep(args, __file__, [(c, ("rtgeomdl", "torchcurves"))], bank.build)
    report = json.loads(path.read_text())
    assert report["schema_version"] == 1
    assert report["environment"]["settings"]["seed"] == 404
    ok, missing = report["rows"]
    assert ok["status"] == "ok" and ok["accuracy"]["passed"]
    assert ok["device"] is None and ok["peak_increment_bytes"] is None
    assert len(ok["wall"]["samples_ms"]) == 2
    assert ok["wall"]["p95_ms"] >= ok["wall"]["median_ms"] > 0
    assert (
        missing["status"] == "missing_dependency" and "torchcurves" in missing["reason"]
    )
    (row,) = bench.paired(
        config(workload="e2e"), ("connected",), robot.build, args, __file__
    )
    assert row["status"] == "missing_dependency" and "chronopath" in row["reason"]


def test_matrix_and_stats(modules):
    bench, bank, robot, _ = modules
    a = SimpleNamespace(
        profile="full",
        dtypes=["fp64"],
        modes=["eager"],
        layouts=["contiguous"],
        op_only=False,
        e2e=False,
    )
    assert len({(c["B"], c["M"], c["N"], c["D"]) for c, _ in bank.cases(a)}) == 54
    assert len({(c["B"], c["Q"], c["N"]) for c, _ in robot.cases(a)}) == 41
    assert bench.summary([1, 2, 4], 100)["queries_per_s"] == 50000
    with pytest.raises(ValueError, match="nonfinite"):
        bench.compare((torch.tensor(float("nan")),), (torch.tensor(0.0),), "fp64")


def test_calibrated_attribution(modules):
    *_, cupti = modules
    assert callable(cupti.calibrated_trace)
    events = [
        {"cat": "user_annotation", "ph": "X", "name": name, "ts": 10 * i, "dur": 5}
        for i, name in enumerate(("CALIB_SPAN", "SOLVE_SPAN", "POST_WAIT"))
    ]
    events.extend(
        [
            {
                "cat": "cuda_runtime",
                "name": "cudaGraphLaunch",
                "ts": 11,
                "args": {"correlation": 4},
            },
            {
                "cat": "kernel",
                "name": "_dynamic_curve",
                "ts": 25,
                "dur": 2,
                "args": {"correlation": 4},
            },
        ]
    )
    names = set()
    stats = cupti.analyze(events, kernel_names=names)
    assert stats["SOLVE_SPAN"]["kernel_us"] == 2 and names == {"_dynamic_curve"}
    events.append(
        {
            "cat": "cuda_runtime",
            "name": "cudaDeviceSynchronize",
            "ts": 21,
            "args": {"correlation": 4},
        }
    )
    with pytest.raises(ValueError, match="Ambiguous"):
        cupti.analyze(events)


def test_fresh_process_per_trace(modules, tmp_path):
    bench, *_ = modules
    script = tmp_path / "worker.py"
    script.write_text("""import json,os,sys
from pathlib import Path
data=json.loads(sys.argv[-1])
print("profiler log")
Path(data["trace"]).write_text("[]")
Path(data["result"]).write_text(json.dumps({"pid":os.getpid()}))
""")
    first, second = [
        bench.audit(script, {"pair": i}, tmp_path / "out.json") for i in range(2)
    ]
    assert first["pid"] != second["pid"]
    assert first["trace"] != second["trace"]


def test_positive_controls_required(modules):
    *_, cupti = modules
    events = [
        {"cat": "user_annotation", "ph": "X", "name": name, "ts": 10 * i, "dur": 5}
        for i, name in enumerate(("CALIB_SPAN", "SOLVE_SPAN", "POST_WAIT"))
    ]
    for i, (name, t) in enumerate(
        (
            ("cudaMemcpyAsync", 1),
            ("cudaDeviceSynchronize", 3),
            ("cudaGraphLaunch", 11),
            ("cudaDeviceSynchronize", 21),
        )
    ):
        events.append(
            {"cat": "cuda_runtime", "name": name, "ts": t, "args": {"correlation": i}}
        )
    events.append(
        {
            "cat": "kernel",
            "name": "_dynamic_curve",
            "dur": 2,
            "args": {"correlation": 2},
        }
    )
    for name in ("HtoD", "DtoH"):
        events.append({"cat": "gpu_memcpy", "name": name, "args": {"correlation": 0}})
    assert cupti.assess(events, replay=True)["passed"]
    assert not cupti.assess(events, replay=False)["passed"]
    assert not cupti.assess(events[:-1], replay=True)["calibrated"]
    events.append({"cat": "gpu_memcpy", "name": "DtoH", "args": {"correlation": 2}})
    assert not cupti.assess(events, replay=True)["passed"]
