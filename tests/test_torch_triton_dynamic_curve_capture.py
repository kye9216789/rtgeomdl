import json
import runpy
from pathlib import Path
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
api = pytest.importorskip("rtgeomdl.torch")
from rtgeomdl.torch import _triton_dynamic_curve as fused


def _audit(run, x, path, replay):
    from torch.profiler import ProfilerActivity, profile, record_function

    analyze = runpy.run_path(str(Path(__file__).parents[1] / "benchmarks/optim_cupti.py"))["analyze"]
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
    trace.export_chrome_trace(str(path))
    events = json.loads(path.read_text())["traceEvents"]
    stats = analyze(events)
    hot = stats["SOLVE_SPAN"]
    for key in ("h2d", "d2h", "sync"):
        assert stats["CALIB_SPAN"][key] > 0 and hot[key] == 0, stats
    assert stats["POST_WAIT"]["sync"] > 0, stats
    assert bool(hot["graph_launches"]) == replay, stats
    assert hot["kernels"] > 0 and hot["kernel_us"] > 0, stats
    names = [e["name"] for e in events if e.get("cat") == "kernel"]
    assert sum("_dynamic_curve" in name for name in names) >= 2, names


@pytest.mark.cuda_graph
@pytest.mark.requires_capability("cuda")
@pytest.mark.skipif(not torch.cuda.is_available() or bool(torch.version.hip) or not fused._HAS_TRITON,
                    reason="NVIDIA CUDA and Triton required")
@pytest.mark.parametrize("bank", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_changed_inputs_and_calibrated_replay(tmp_path, bank, dtype):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        plan = api.prepare_curve_knots([0.] * 4 + [.4, .7] + [1.] * 4, 3, dtype=dtype, device="cuda")
        x = torch.linspace(.05, .95, 128, device="cuda", dtype=dtype).view(32, 4)
        points = torch.linspace(-.4, .8, 168, device="cuda", dtype=dtype).view(4, 6, 7)
        weights = torch.linspace(.8, 1.2, 6, device="cuda", dtype=dtype)
        inputs = tuple(t.requires_grad_() for t in (x, points, weights))

        def run():
            if bank:
                y = api.eval_curve_bank(x, points, plan, 3, weights, order=2)
            else:
                y = api.eval_curve_ders(x.view(32, 1, 4), points, plan, 3, 2, weights)
            return y, *torch.autograd.grad(y, inputs, y.sin())

        for _ in range(3):
            run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = run()
        for shift in (.02, -.04, 0.):
            with torch.no_grad():
                x.add_(shift)
                points.mul_(1 + shift)
                weights.add_(shift)
            graph.replay()
            with patch.object(fused, "_FORCE_TENSOR_FALLBACK", True):
                expected = run()
            for actual, ref in zip(captured, expected, strict=True):
                eps = torch.finfo(dtype).eps
                torch.testing.assert_close(actual, ref, rtol=256 * eps,
                                           atol=256 * eps * max(1., ref.abs().max().item()))
        _audit(run, x, tmp_path / "eager.json", False)
        _audit(graph.replay, x, tmp_path / "graph.json", True)
    torch.cuda.current_stream().wait_stream(stream)
