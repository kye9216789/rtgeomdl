import numpy as np
import pytest

torch = pytest.importorskip("torch")
NurbsSurfaceLayer = pytest.importorskip("rtgeomdl.torch").NurbsSurfaceLayer


def layer(n=1024, controls=16, **kwargs):
    knots = np.r_[np.zeros(3), np.linspace(0, 1, controls - 2), np.ones(3)]
    uv = np.random.default_rng(213).random((2, n))
    uv[:, :4] = [0, 1, 0.25, 0.25]
    return NurbsSurfaceLayer(
        knots, knots, 3, 3, *uv, grid=False, dtype=torch.float32, **kwargs
    )


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("weighted", [False, True])
def test_cache_matches_local_gradients(device, weighted):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Metal unavailable")
    model = layer().to(device)
    assert model._scatter_basis is not None
    assert "_scatter_basis" not in model.state_dict()
    rng = np.random.default_rng(214)
    p = torch.tensor(
        rng.normal(size=(2, 16, 16, 3)),
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )
    w = torch.tensor(
        rng.uniform(0.5, 2, (16, 16)),
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )

    def run():
        y = model(p, w) if weighted else model(p)
        return (y, *torch.autograd.grad(y.square().sum(), (p, w) if weighted else (p,)))

    dense = run()
    model._scatter_basis = None
    for a, b in zip(dense, run(), strict=True):
        torch.testing.assert_close(a, b, atol=3e-5, rtol=2e-5)
    model.cpu().double()
    assert model._scatter_basis.dtype == torch.float64
    q = p.detach().cpu().double()
    y = model(q)
    model._scatter_basis = None
    torch.testing.assert_close(y, model(q), atol=2e-15, rtol=2e-15)


def test_cache_limit_and_determinism():
    assert layer(16384)._scatter_basis.nbytes == 16 * 1024**2
    assert layer(16385)._scatter_basis is None
    assert layer(1024, 32)._scatter_basis is None
    assert layer(1023)._scatter_basis is None
    old = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        model = layer()
        p = torch.ones(16, 16, 3, requires_grad=True)
        a, b = [torch.autograd.grad(model(p).sum(), p)[0] for _ in range(2)]
        assert torch.equal(a, b)
    finally:
        torch.use_deterministic_algorithms(old, warn_only=warn)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal unavailable")
def test_deterministic_mps_keeps_chunked_path():
    model = layer(device="mps")
    p = torch.ones(16, 16, 3, device="mps", requires_grad=True)
    old = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        model._scatter_basis.fill_(float("nan"))
        y = model(p)
        torch.testing.assert_close(y, torch.ones_like(y))
        a, b = [torch.autograd.grad(model(p).sum(), p)[0] for _ in range(2)]
        assert torch.equal(a, b)
    finally:
        torch.use_deterministic_algorithms(old, warn_only=warn)
