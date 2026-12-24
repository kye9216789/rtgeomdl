"""Exercise CPU block packing and fallback layouts against dense autograd."""

from importlib import import_module

import numpy as np
import pytest

torch = pytest.importorskip("torch")

NurbsCurveLayer = import_module("rtgeomdl.torch").NurbsCurveLayer


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize(
    "layout", ["separated", "contiguous", "strided", "shuffled", "padded"]
)
def test_cpu_block_loss_and_second_derivative(dtype, order, layout):
    m = 256
    knots = np.r_[np.zeros(5), np.linspace(0, 1, m - 4), np.ones(5)]
    u = np.linspace(0, 1, 263 if layout == "padded" else 256)
    if layout == "shuffled":
        u = np.random.default_rng(170).permutation(u)
    generator = torch.Generator().manual_seed(170)
    controls = torch.randn(5, 8, 7, m, generator=generator, dtype=dtype).transpose(
        -1, -2
    )
    direction = torch.randn(controls.shape, generator=generator, dtype=dtype)

    def evaluate(block):
        layer = NurbsCurveLayer(
            knots, 5, u, deriv_order=order, dtype=dtype, block_basis=block
        )
        x = controls.detach().requires_grad_()
        y = layer(x)
        if layout == "strided":
            loss = y.square().mean()
        elif layout == "separated" and order:
            loss = sum(
                w * y[..., k, :].square().mean() for k, w in enumerate((1, 0.1, 0.01))
            )
        else:
            loss = y.contiguous().square().mean()
        (grad,) = torch.autograd.grad(loss, x, create_graph=True)
        (hvp,) = torch.autograd.grad(grad, x, direction)
        return y.detach(), loss.detach(), grad.detach(), hvp

    for actual, reference in zip(evaluate(True), evaluate(False), strict=True):
        # Six active basis functions and overlapping window reductions can
        # differ in summation order. Include the scale at cancellation points.
        eps = torch.finfo(dtype).eps
        torch.testing.assert_close(
            actual,
            reference,
            rtol=16 * eps,
            atol=16 * eps * reference.abs().max().item(),
        )
