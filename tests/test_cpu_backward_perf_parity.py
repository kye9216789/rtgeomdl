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

    y_block, loss_block, grad_block, hvp_block = evaluate(True)
    y_dense, loss_dense, grad_dense, hvp_dense = evaluate(False)
    # Six active basis functions and overlapping reductions can differ in
    # summation order. Keep the cancellation scale local to each component
    # and, for values, to each derivative order.
    tol = 16 * torch.finfo(dtype).eps
    for actual, reference, sample_axis in (
        (y_block, y_dense, -3 if order else -2),
        (grad_block, grad_dense, -2),
        (hvp_block, hvp_dense, -2),
    ):
        scale = reference.abs().amax(dim=sample_axis, keepdim=True)
        scale = torch.where(scale > 0, scale, 1)
        torch.testing.assert_close(actual / scale, reference / scale, rtol=tol, atol=tol)
    torch.testing.assert_close(loss_block, loss_dense, rtol=tol, atol=0)


def test_cpu_block_batched_vjp():
    from scipy.interpolate import BSpline

    knots = np.r_[np.zeros(5), np.linspace(0, 1, 14), np.ones(5)]
    params = np.linspace(0, 1, 32)
    layer = NurbsCurveLayer(knots, 5, params, dtype=torch.float64, block_basis=True)
    generator = torch.Generator().manual_seed(170)
    x = torch.randn(
        4, 18, 5, dtype=torch.float64, generator=generator, requires_grad=True
    )
    vectors = torch.randn(2, 4, 32, 5, dtype=x.dtype, generator=generator)
    basis = torch.from_numpy(BSpline.design_matrix(params, knots, 5).toarray())
    expected = torch.einsum("nm,rbnd->rbmd", basis, vectors)
    (actual,) = torch.autograd.grad(layer(x), x, vectors, is_grads_batched=True)
    torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_unbind_benchmark_preserves_weighted_loss_and_control_gradient(dtype):
    from pathlib import Path
    import runpy

    from scipy.interpolate import BSpline

    bench = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "benchmarks/bench_backward_cpu.py")
    )
    fns = bench["plans"](18, "cpu", dtype, {"auto": (NurbsCurveLayer, "auto")}, samples=37)
    x = torch.randn(3, 18, 4, dtype=dtype, generator=torch.Generator().manual_seed(183))
    x.requires_grad_()
    for fn in fns.values():
        indexed = bench["step"](fn, x, True)
        unbound = bench["step"](fn, x, True, unbind=True)
        for actual, expected in zip(unbound, indexed, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # Both benchmark paths can accidentally share a changed objective.
        # Contract the SciPy jet with the analytic weighted-square output VJP.
        y, loss, grad = indexed
        coeff = x.new_tensor([1.0, 0.1, 0.01])
        expected_loss = (coeff * y.square().mean(dim=(0, 1, 3))).sum()
        knots = np.r_[np.zeros(5), np.linspace(0, 1, x.shape[1] - 4), np.ones(5)]
        spline = BSpline(knots, np.eye(x.shape[1]), 5)
        params = np.linspace(0, 1, y.shape[1])
        basis = x.new_tensor(np.stack([spline(params, nu=k) for k in range(3)], axis=1))
        seed = 2 * y * coeff[None, None, :, None] / (y.numel() // 3)
        expected_grad = torch.einsum("nkm,bnkd->bmd", basis, seed)
        tol = 16 * torch.finfo(dtype).eps
        torch.testing.assert_close(loss, expected_loss, rtol=tol, atol=0)
        scale = expected_grad.abs().amax(dim=1, keepdim=True)
        torch.testing.assert_close(grad / scale, expected_grad / scale, rtol=tol, atol=tol)
