"""Changing surface samples against independent dense SciPy polynomial rows."""

import numpy as np
import pytest
from scipy.interpolate import BSpline

torch = pytest.importorskip("torch")
from rtgeomdl.torch._dynamic_surface import _try_surface


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def _leaf(x):
    return torch.stack((x, x), -1)[..., 0].requires_grad_()


def _basis(x, k, degree):
    spline = BSpline(k, np.eye(len(k)-degree-1), degree)
    z = x.detach().cpu().double().numpy()
    # Local affine extension supplies the exact first derivative for AD.
    row = torch.as_tensor(spline(z), device=x.device)
    slope = torch.as_tensor(spline(z, nu=1), device=x.device)
    return row + (x.double() - x.detach().double())[:, None] * slope


@pytest.mark.parametrize("layout", ["poly", "shared", "cross", "weights"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_changing_surface(device, layout, dtype):
    ku = np.array([0.]*3 + [.5, .5] + [1.]*3)
    kv = np.array([0.]*4 + [.25] + [1.]*4)
    u = _leaf(torch.tensor([0., .125, .5, 1.], device=device, dtype=dtype))
    v = _leaf(u.new_tensor([1., .5, .25, 0.]))
    p = _leaf(torch.arange(100, device=device, dtype=dtype).sin().view(2, 1, 5, 5, 2))
    w = _leaf(torch.arange(75, device=device, dtype=torch.double).cos().view(1, 3, 5, 5) + 2)
    if layout == "poly":
        w = None
    elif layout == "shared":
        w = w[0, 0].detach().requires_grad_()
    elif layout == "weights":
        p = p[0, 0].detach().requires_grad_()
    inputs = (u, v, p) if w is None else (u, v, p, w)
    for _ in range(2):
        a, b = _basis(u, ku, 2), _basis(v, kv, 3)
        h = a[:, :, None] * b[:, None, :]
        if w is not None:
            h = h * w[..., None, :, :]
            h = h / h.sum((-1, -2), keepdim=True)
        ref = (h[..., None] * p.double()[..., None, :, :, :]).sum((-2, -3))
        y = _try_surface(u, v, p, w, ku, kv, 2, 3)
        assert y.dtype == (dtype if w is None else torch.double)
        seed = torch.arange(y.numel(), device=device, dtype=y.dtype).cos().view(y.shape)
        seed = torch.stack((seed, seed), -1)[..., 0]
        expected = torch.autograd.grad(ref, inputs, seed.double())
        torch.testing.assert_close(y, ref.to(y.dtype), atol=2e-12, rtol=2e-12)
        with torch.no_grad():
            u[1] += .0625
            v[1] -= .125
            p.add_(.125)
            if w is not None:
                w.add_(.25)
        for actual, target in zip(torch.autograd.grad(y, inputs, seed), expected):
            tol = 2e-5 if target.dtype == torch.float32 else 2e-12
            torch.testing.assert_close(actual, target, atol=tol, rtol=tol)


def test_paired_surface_edges(device):
    k = np.array([0., 0., 1., 1.])
    u = torch.tensor([.5], device=device, requires_grad=True)
    p = _leaf(u.new_zeros((2, 2, 1)))
    w = _leaf(u.new_ones((2, 2)))
    for x, y, net, weights in [(u[:0], u[:0], p, w), (u, u.clone(), p[None][:0], w)]:
        z = _try_surface(x, y, net, weights, k, k, 1, 1)
        assert z.numel() == 0
        for g in torch.autograd.grad(z.sum(), (x, y, net, weights)):
            assert not g.count_nonzero()
    for bad in (u[:0], u + 1., u * float("inf")):
        assert _try_surface(u, bad, p, w, k, k, 1, 1) is None
    assert _try_surface(u, u, p, -w, k, k, 1, 1) is None
