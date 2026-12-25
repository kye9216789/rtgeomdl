"""Exercise the accelerator fallback on small, independently checkable splines."""

import numpy as np
import pytest
from scipy.interpolate import BSpline

torch = pytest.importorskip("torch")
layers = pytest.importorskip("rtgeomdl.torch.layers")
kernels = pytest.importorskip("rtgeomdl.torch._kernels")


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("order", [0, 2, 4])
def test_resident_curve_chunks(monkeypatch, device, order):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    dtype = torch.float64 if device == "cpu" else torch.float32
    n, p = 11, 3
    knots = np.r_[np.zeros(p), np.linspace(0, 1, n - p + 1), np.ones(p)]
    # Repeated, unsorted rows and a gap leave some controls entirely unsupported.
    u = np.array([1., 0., .07, .07, .92, 0., 1.])
    width = n * (order + 1)
    monkeypatch.setattr(kernels, "_DENSE_BASIS_FORCED_MAX_ELEMS", 6 * width)
    monkeypatch.setattr(layers, "_DENSE_BASIS_MAX_ELEMS", 3 * width)
    if device == "cpu":
        # CPU normally uses the banded kernel even under deterministic mode.
        monkeypatch.setattr(layers, "_is_mps_deterministic", lambda dev: True)
    options = dict(deriv_order=order, block_basis=False, dtype=dtype, device=device)
    limit = layers.NurbsCurveLayer(knots, p, u[:-1], **options)
    layer = layers.NurbsCurveLayer(knots, p, u, **options)
    assert limit.dense_basis is not None and layer.dense_basis is None
    spline = BSpline(knots, np.eye(n), p)
    basis = np.stack([spline(u, nu=k) if k <= p else np.zeros((len(u), n))
                      for k in range(order + 1)], axis=1)
    rng = np.random.default_rng(271)
    x = torch.tensor(rng.normal(size=(2, n, 2)), device=device, dtype=dtype, requires_grad=True)
    g = torch.tensor(rng.normal(size=(2, len(u), order + 1, 2)), device=device, dtype=dtype)
    controls = x.detach().cpu().numpy()
    seed = g.cpu().numpy()
    expected = np.einsum("mkn,bnd->bmkd", basis, controls)
    pullback = np.einsum("mkn,bmkd->bnd", basis, seed)
    value_scale = np.einsum("mkn,bnd->bmkd", abs(basis), abs(controls))
    vjp_scale = np.einsum("mkn,bmkd->bnd", abs(basis), abs(seed))
    callbacks = []
    shapes = []
    contract = layers._contract_dense_1d

    def observe(dense, *args):
        assert dense.device == x.device and dense.dtype == dtype
        shapes.append(tuple(dense.shape))
        return contract(dense, *args)

    monkeypatch.setattr(layers, "_contract_dense_1d", observe)
    monkeypatch.setattr(layers, "_buffer_from_numpy", lambda *args: pytest.fail("host chunk"))
    mode = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        for repeat in range(2):
            y = layer(x, on_backward=lambda *args: callbacks.append(args[0]))
            dx, = torch.autograd.grad(y, x, g if order else g.squeeze(2))
            if repeat:
                assert torch.equal(y, previous[0]) and torch.equal(dx, previous[1])
            previous = y, dx
    finally:
        torch.set_deterministic_debug_mode(mode)
    assert callbacks == ["dense_chunked"] * 2
    assert shapes == [(rows * (order + 1), n) for rows in (3, 3, 1)] * 2
    assert not layer.state_dict()
    assert torch.count_nonzero(dx[:, 4:7]) == 0
    # Bound cancellation per component using the absolute sum of products.
    # Each output uses at most 11 columns, each VJP at most 7 * 5 terms.
    eps = torch.finfo(dtype).eps
    values = y.detach() if order else y.detach().unsqueeze(2)
    for actual, ref, scale in [(values, expected, value_scale), (dx, pullback, vjp_scale)]:
        a = actual.cpu().numpy()
        assert a.shape == ref.shape and np.isfinite(a).all()
        assert np.all(np.abs(a - ref) <= 64 * eps * scale)
