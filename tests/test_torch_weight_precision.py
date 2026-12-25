import numpy as np
import pytest

torch = pytest.importorskip("torch")
rtt = pytest.importorskip("rtgeomdl.torch")


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
@pytest.mark.parametrize("amp", [False, True])
def test_half_weight_leaf_range(device, amp):
    if (
        device != "cpu"
        and not getattr(torch.backends if device == "mps" else torch, device).is_available()
    ):
        pytest.skip(f"{device} unavailable")
    BSpline = pytest.importorskip("scipy.interpolate").BSpline
    knots = np.r_[np.zeros(5), np.linspace(0.0, 1.0, 14), np.ones(5)]
    u = np.linspace(0.0, 1.0, 64)
    layer = rtt.NurbsCurveLayer(
        knots, 5, u, deriv_order=2, dtype=torch.float16, device=device, out_dtype=torch.float32
    )
    # Use the same quantized inputs on every backend. Seed 0 reproduces
    # the release probe on CPU. Compare before the final leaf cast.
    gen = torch.Generator().manual_seed(0)
    p = torch.randn(4, 18, 3, dtype=torch.float16, generator=gen)
    w = torch.rand(4, 18, dtype=torch.float16, generator=gen) + 0.5
    basis = BSpline(knots, np.eye(18), 5)
    weights = w.double().requires_grad_()
    A, B, C = (torch.tensor(basis(u, i)) * weights[:, None, :] for i in range(3))
    a, b, c = (x.sum(-1, True) for x in (A, B, C))
    x = (A @ p.double()) / a
    y = (B @ p.double() - b * x) / a
    z = (C @ p.double() - c * x - 2 * b * y) / a
    (ref,) = torch.autograd.grad((x + y + z).sum(), weights)
    assert ref.abs().max() > torch.finfo(torch.float16).max
    for dtype, scale in [(torch.float16, 1.0), (torch.float16, 1 / 16), (torch.float32, 1.0)]:
        leaf = w.detach().to(device=device, dtype=dtype).requires_grad_()
        with torch.amp.autocast(device, dtype=torch.float16, enabled=amp):
            out = layer(p.to(device), leaf)
            assert out.dtype == torch.float32 and out.isfinite().all()
            (out.sum() * scale).backward()
        expected = (ref * scale).to(dtype)
        actual = leaf.grad.cpu()
        assert torch.equal(actual.isinf(), expected.isinf())
        if scale < 1 or dtype == torch.float32:
            assert actual.isfinite().all()
        # FP32 basis contraction and quotient cancellation precede leaf rounding.
        torch.testing.assert_close(
            actual, expected, rtol=1e-3 if dtype == torch.float16 else 1e-5, atol=0.02 * scale
        )
