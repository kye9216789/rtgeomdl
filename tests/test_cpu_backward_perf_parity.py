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


@pytest.mark.parametrize("sample_major", [False, True])
def test_cpu_padded_jet_vjp_without_full_padding(monkeypatch, sample_major):
    """A partial final window must consume only the available cotangent rows."""
    from scipy.interpolate import BSpline

    m, n = 256, 263
    knots = np.r_[np.zeros(5), np.linspace(0, 1, m - 4), np.ones(5)]
    params = np.linspace(0, 1, n)
    layer = NurbsCurveLayer(
        knots, 5, params, deriv_order=2, dtype=torch.float32, block_basis=True
    )
    count, rows, _, _ = layer._bmm_meta
    assert (count - 1) * rows < n < count * rows
    rng = torch.Generator().manual_seed(234)
    x = torch.randn(2, 3, m, 7, generator=rng, requires_grad=True)
    y = layer(x)
    seed = torch.randn(y.shape, generator=rng)
    if sample_major:
        seed = seed.movedim((2, 3), (0, 1)).contiguous().movedim((0, 1), (2, 3))
    seed.requires_grad_()

    def reject_padding(*args, **kwargs):
        pytest.fail("padded CPU jet materialized a full padded cotangent")

    with monkeypatch.context() as patch:
        patch.setattr(torch.nn.functional, "pad", reject_padding)
        (vjp,) = torch.autograd.grad(y, x, seed, create_graph=True)
    direction = torch.randn(x.shape, generator=rng)
    (jvp,) = torch.autograd.grad(vjp, seed, direction)

    spline = BSpline(knots, np.eye(m), 5)
    basis = torch.from_numpy(np.stack([spline(params, nu=k) for k in range(3)], axis=1))
    expected_vjp = torch.einsum("nkm,abnkd->abmd", basis, seed.double())
    expected_jvp = torch.einsum("nkm,abmd->abnkd", basis, direction.double())
    # Allow FP32 rounding across overlapping windows without mixing channels
    # or derivative orders when scaling near-zero entries.
    tol = 16 * torch.finfo(torch.float32).eps
    for actual, expected, axis in ((vjp, expected_vjp, -2), (jvp, expected_jvp, -3)):
        scale = expected.abs().amax(dim=axis, keepdim=True)
        torch.testing.assert_close(actual.double() / scale, expected / scale, rtol=tol, atol=tol)


@pytest.mark.parametrize("controls,samples,order,dtype", [
    (128, 256, 1, torch.float64),  # ordered, complete windows
    (256, 263, 2, torch.float32),  # partial final window
])
def test_fullgraph_cpu_block_batched_cotangents(controls, samples, order, dtype):
    from scipy.interpolate import BSpline

    knots = np.r_[np.zeros(5), np.linspace(0, 1, controls - 4), np.ones(5)]
    params = np.linspace(0, 1, samples)
    layer = NurbsCurveLayer(knots, 5, params, deriv_order=order, dtype=dtype, block_basis=True)
    assert layer.dense_basis is None and layer.block_basis is not None
    assert layer.block_perm is None
    blocks, rows, width, _ = layer._bmm_meta
    assert blocks > 1 and width < controls
    assert (blocks * rows > samples) == (samples == 263)

    rng = torch.Generator().manual_seed(266)
    x = torch.randn(4, controls, 5, dtype=dtype, generator=rng, requires_grad=True)
    vectors = torch.randn(3, 4, samples, order + 1, 5, dtype=dtype, generator=rng)
    spline = BSpline(knots, np.eye(controls), 5)
    basis = torch.from_numpy(np.stack([spline(params, nu=k) for k in range(order + 1)], axis=1))
    expected = torch.einsum("mkn,bnd->bmkd", basis, x.detach().double())
    expected_vjp = torch.einsum("mkn,rbmkd->rbnd", basis, vectors.double())

    # Separate scales per derivative order for outputs and per seed/channel
    # for the transpose. The second derivatives scale as the inverse span squared.
    tol = 16 * torch.finfo(dtype).eps
    # Symbolic batch and channel sizes must also work with the partial window.
    compiled = torch.compile(layer, backend="aot_eager", fullgraph=True, dynamic=True)
    for call in (layer, torch.vmap(layer), compiled):
        y = call(x)
        (single,) = torch.autograd.grad(y, x, vectors[0], retain_graph=True)
        (batched,) = torch.autograd.grad(y, x, vectors, is_grads_batched=True)
        for actual, ref, axis in ((y, expected, -3), (single, expected_vjp[0], -2),
                                  (batched, expected_vjp, -2)):
            scale = ref.abs().amax(axis, keepdim=True)
            torch.testing.assert_close(actual.double() / scale, ref / scale, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [342, 343, 608, 609, 816, 817, 1365, 1366, 1368, 1500, 1501])
def test_cpu_uniform_windows_against_scipy(n, dtype):
    """Exercise full and partial jets independently of the auto dense cap."""
    from scipy.interpolate import BSpline

    m = 256
    knots = np.r_[np.zeros(5), np.linspace(0, 1, m - 4), np.ones(5)]
    params = np.linspace(0, 1, n)
    layer = NurbsCurveLayer(knots, 5, params, deriv_order=2, dtype=dtype, block_basis=True)
    count, rows, width, _ = layer._bmm_meta
    # For this uniform grid the block count depends only on control support.
    assert count == 8 and rows == (n + count - 1) // count
    assert width <= 40
    spline = BSpline(knots, np.eye(m), 5)
    basis = torch.from_numpy(np.stack([spline(params, nu=k) for k in range(3)], axis=1))
    rng = torch.Generator().manual_seed(262)
    for batch in (4, 5, 6):
        for dim in (5, 6, 7, 8):
            x = torch.randn(batch, m, dim, generator=rng, dtype=dtype, requires_grad=True)
            y = layer(x)
            seed = torch.randn(batch, n, 3, dim * 2, generator=rng, dtype=dtype)[..., ::2]
            expected = torch.einsum("nkm,bnkd->bmd", basis, seed.double())
            for contiguous in (True, False):
                g = seed.contiguous() if contiguous else seed
                (actual,) = torch.autograd.grad(y, x, g, retain_graph=contiguous)
                # Scale separately for each curve and component. Local support
                # spans multiple windows and may cancel at shared controls.
                scale = expected.abs().amax(dim=1, keepdim=True)
                tol = 16 * torch.finfo(dtype).eps
                torch.testing.assert_close(actual.double() / scale, expected / scale,
                                           rtol=tol, atol=tol)


@pytest.mark.parametrize("n", [1366, 1368])
@pytest.mark.parametrize("stride", [1, 2])
def test_cpu_window_vjp_scratch_budget(n, stride):
    """Bound the allocation driving peak RSS without relying on process history."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class CheckScratch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (torch.ops.aten.clone.default, torch.ops.aten.constant_pad_nd.default):
                assert args[0].nbytes <= budget, "full cotangent copy or padding"
            return func(*args, **(kwargs or {}))

    m = 256
    knots = np.r_[np.zeros(5), np.linspace(0, 1, m - 4), np.ones(5)]
    layer = NurbsCurveLayer(knots, 5, np.linspace(0, 1, n), deriv_order=2,
                            dtype=torch.float32, block_basis=True)
    x = torch.ones(5, m, 7, requires_grad=True)
    y = layer(x)
    seed = torch.ones(5, n, 3, 7 * stride)[..., ::stride]
    _, rows, _, _ = layer._bmm_meta
    budget = max(x.nbytes, rows * 3 * 5 * 7 * seed.element_size())
    with CheckScratch():
        (grad,) = torch.autograd.grad(y, x, seed)
    assert torch.isfinite(grad).all()
