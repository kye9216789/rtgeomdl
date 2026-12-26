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
    model = layer(16384)
    # The packed representation also charges both index arrays to the cap.
    assert model._scatter_basis is not None
    buffers = (model._scatter_basis, model._scatter_windows, model._scatter_order)
    assert sum(x.nbytes for x in buffers) <= 16 * 1024**2
    assert model._scatter_basis.shape[-1] == 16
    assert model._scatter_order.numel() == 16384
    assert model._scatter_windows.numel() == model._scatter_basis.shape[0] * 16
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
@pytest.mark.requires_capability("mps")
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


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("weighted", [False, True])
def test_nonfinite_scattered_support_and_transpose(device, weighted):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Metal unavailable")
    model = layer(1073, device=device)
    rng = np.random.default_rng(2148)
    p = torch.tensor(
        rng.normal(size=(3, 16, 16, 3)), dtype=torch.float32, device=device
    )
    p[0, 0, 0, 0] = float("nan")
    p[0, 1, 1, 1] = float("inf")
    p[1, -1, -1, 2] = -float("inf")
    p.requires_grad_()
    weights = torch.tensor(
        rng.uniform(0.5, 2, (3, 16, 16)),
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    seed = torch.tensor(
        rng.normal(size=(3, 1073, 3)), dtype=torch.float32, device=device
    )
    seed[0, 1, 0] = float("nan")
    seed[1, 2, 1] = float("inf")
    seed[1, 3, 2] = -float("inf")

    def run():
        y = model(p, weights) if weighted else model(p)
        return (y, *torch.autograd.grad(y, (p, weights) if weighted else (p,), seed))

    assert model._scatter_basis is not None
    cached = run()
    model._scatter_basis = None
    local = run()
    for actual, expected in zip(cached, local, strict=True):
        assert torch.isfinite(actual[2]).all()
        torch.testing.assert_close(
            actual, expected, equal_nan=True, atol=3e-5, rtol=2e-5
        )


def test_irregular_support_matches_independent_spline_and_local_nan_mask():
    bspline = pytest.importorskip("scipy.interpolate").BSpline
    rng = np.random.default_rng(2148)
    u, v = rng.random((2, 1073))
    ku = np.r_[np.zeros(3), np.linspace(0, 1, 9), np.ones(3)]
    kv = np.r_[np.zeros(3), np.linspace(0, 1, 15), np.ones(3)]
    model = NurbsSurfaceLayer(ku, kv, 3, 3, u, v, grid=False)
    a = bspline.design_matrix(u, ku, 3).toarray()
    b = bspline.design_matrix(v, kv, 3).toarray()
    p = torch.from_numpy(rng.normal(size=(11, 17, 3)))
    np.testing.assert_allclose(
        model(p).numpy(),
        np.einsum("mi,mj,ijd->md", a, b, p.numpy()),
        atol=2e-15,
        rtol=2e-15,
    )
    p[0, 0, 0] = float("nan")
    actual = model(p).isnan().numpy()
    np.testing.assert_array_equal(actual[:, 0], (a[:, 0] > 0) & (b[:, 0] > 0))
    assert not actual[:, 1:].any()


def test_packed_index_storage_is_budgeted():
    # The dense coefficients alone fit exactly. Including the packed
    # control and permutation indices must reject this high-degree case.
    k = np.repeat([0.0, 1.0], 16)
    u = np.linspace(0.0, 1.0, 16384)
    model = NurbsSurfaceLayer(k, k, 15, 15, u, u, grid=False, dtype=torch.float32)
    assert model._scatter_basis is None
    assert model._scatter_windows is None
    assert model._scatter_order is None
