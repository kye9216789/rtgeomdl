"""Verify a requested Torch device explicitly. Run with the project's ML environment."""

import argparse
import os
from pathlib import Path


def check_line(torch, device):
    from rtgeomdl.torch import NurbsCurveLayer

    # Dyadic samples and coordinates make both the forward and the summed
    # backward reference exactly representable in float32.
    layer = NurbsCurveLayer(
        [0.0, 0.0, 1.0, 1.0], 1, [0.125, 0.5, 0.75],
        dtype=torch.float32, device=device,
    )
    if device == "cpu":
        layer = torch.compile(layer, backend="aot_eager", fullgraph=True)
    points = torch.tensor([[2., -4.], [6., 4.]], device=device, requires_grad=True)
    seed = torch.tensor([[2., -1.], [-1., 4.], [3., 2.]], device=device)
    actual = layer(points)
    (gradient,) = torch.autograd.grad(actual, points, seed)
    assert actual.device.type == gradient.device.type == device
    torch.testing.assert_close(
        actual.cpu(), torch.tensor([[2.5, -3.], [4., 0.], [5., 2.]]), atol=0, rtol=0
    )
    torch.testing.assert_close(
        gradient.cpu(), torch.tensor([[2., 1.625], [2., 3.375]]), atol=0, rtol=0
    )


def check_cuda_graph():
    import pytest
    from rtgeomdl.torch import _triton_kernels

    if not _triton_kernels._is_triton_available():
        raise SystemExit("CUDA verification requires usable Triton")

    class GraphRun:
        passed = False

        def pytest_runtest_logreport(self, report):
            if report.when == "call" and report.passed:
                self.passed = True

    run = GraphRun()
    path = Path(__file__).resolve().parents[1] / "tests/test_diff_torch.py"
    result = pytest.main([
        "-q", "-rs", f"{path}::test_torch_triton_curve_layer_parity_autograd_compile_and_cudagraph",
    ], plugins=[run])
    if result or not run.passed:
        raise SystemExit(f"CUDA/Triton graph test did not pass (pytest status {result})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cpu", "cuda", "mps"])
    device = parser.parse_args().device
    if device == "mps":
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    import torch

    if device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS was requested but is unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    check_line(torch, device)
    if device == "cuda":
        check_cuda_graph()
    print(f"Verified {device} with Torch {torch.__version__}")


if __name__ == "__main__":
    main()
