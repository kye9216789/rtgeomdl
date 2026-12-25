"""Characterize fixed-basis layer transitions independently of the contraction kernels."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ops = pytest.importorskip("rtgeomdl.torch")

K = [0., 0., 1., 1.]
U = np.array([1., .1, .25, .5, .7, .875, 0., .25, .95])
V = 1. - U[::-1]


def _layer(kind, **options):
    if kind == "curve":
        return ops.NurbsCurveLayer(K, 1, U, **options)
    return ops.NurbsSurfaceLayer(K, K, 1, 1, U, V, grid=kind == "grid", **options)


def _reference(kind, p, w):
    # Explicit rational Bernstein coefficients and quotient VJP in host FP64.
    basis = np.stack((1 - U, U), -1)
    if kind != "curve":
        b = np.stack((1 - V, V), -1)
        basis = (np.einsum("mi,nj->mnij", basis, b) if kind == "grid"
                 else np.einsum("mi,mj->mij", basis, b))
    shape = basis.shape[:2] if kind == "grid" else basis.shape[:1]
    basis = basis.reshape(-1, w.numel())
    points = p.detach().cpu().double().numpy().reshape(len(p), -1, 2)
    weights = w.detach().cpu().double().numpy().reshape(-1)
    denom = basis @ weights
    coeff = basis * weights / denom[:, None]
    y = coeff @ points
    seed = np.linspace(-.5, .75, y.size).reshape(y.shape)
    gp = coeff.T @ seed
    gw = np.einsum("mi,bmid,bmd->i", basis / denom[:, None],
                   points[:, None] - y[:, :, None], seed)
    return (y.reshape(len(p), *shape, 2), seed.reshape(len(p), *shape, 2),
            gp.reshape(p.shape), gw.reshape(w.shape))


def _check(kind, call, device, dtype):
    shape = (2,) if kind == "curve" else (2, 2)
    p = torch.linspace(-1, 1, 4 * np.prod(shape), dtype=dtype).reshape(2, *shape, 2)
    w = torch.linspace(.75, 1.5, np.prod(shape), dtype=dtype).reshape(shape)
    p, w = (x.to(device).requires_grad_() for x in (p, w))
    y, seed, gp, gw = _reference(kind, p, w)
    out = call(p, w)
    assert out.device == p.device and out.dtype == dtype
    grads = torch.autograd.grad(out, (p, w), torch.tensor(seed, device=device, dtype=dtype))
    # Small positive denominators bounded away from zero, up to 162 summed rows.
    tol = 3e-5 if dtype == torch.float32 else 2e-13
    for actual, expected in zip((out, *grads), (y, gp, gw), strict=True):
        np.testing.assert_allclose(actual.detach().cpu().numpy(), expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("kind", ["curve", "grid", "scatter"])
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_plan_roundtrip(kind, device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    layer = _layer(kind, block_basis=True)
    original = {name: x.clone() for name, x in layer.named_buffers()}
    _check(kind, layer, "cpu", torch.float64)
    layer.half().to(device)
    assert not layer.state_dict()
    assert all(x.device.type == device and (not x.is_floating_point() or x.dtype == torch.float32)
               for x in layer.buffers())
    _check(kind, layer, device, torch.float32)
    layer.cpu().double()
    assert not layer.state_dict()
    assert original.keys() == dict(layer.named_buffers()).keys()
    for name, x in layer.named_buffers():
        assert torch.equal(x, original[name])
    _check(kind, layer, "cpu", torch.float64)


@pytest.mark.parametrize("kind", ["curve", "grid", "scatter"])
def test_transformed_fixed_basis_pullbacks(kind):
    # Other tests specialize the same forward code object for unrelated plans.
    # Start cold, then exercise all shapes below with the default recompile limit.
    torch.compiler.reset()
    layer = _layer(kind, block_basis=True).float()
    # FP64 inputs must select the original basis after narrowing the buffers.
    _check(kind, torch.vmap(layer, in_dims=(0, None)), "cpu", torch.float64)
    layer.double()
    compiled = torch.compile(layer, backend="aot_eager", fullgraph=True)
    if kind == "curve":
        assert layer.dense_basis is None and layer.block_basis is not None
        assert layer._bmm_meta is not None and layer.block_perm is None
        _check(kind, compiled, "cpu", torch.float64)

        # Batched cotangents reach AOT after it has already traced backward.
        p = torch.linspace(-1, 1, 8, dtype=torch.float64).reshape(2, 2, 2).requires_grad_()
        w = torch.tensor([.75, 1.5], dtype=torch.float64, requires_grad=True)
        _, seed, gp, gw = _reference(kind, p, w)
        factors = torch.tensor([1., 0., -2.], dtype=torch.float64)
        vectors = factors[:, None, None, None] * torch.from_numpy(seed)
        grads = torch.autograd.grad(compiled(p, w), (p, w), vectors, is_grads_batched=True)
        for grad, ref in zip(grads, (gp, gw), strict=True):
            expected = factors.reshape(-1, *([1] * ref.ndim)) * torch.from_numpy(ref)
            torch.testing.assert_close(grad, expected, rtol=2e-13, atol=2e-13)

        def per_curve(p, w):
            return torch.stack([compiled(sample, w) for sample in p])

        _check(kind, per_curve, "cpu", torch.float64)
        dense = _layer(kind, block_basis=False)
        _check(kind, torch.compile(dense, backend="aot_eager", fullgraph=True), "cpu", torch.float64)
    else:
        _check(kind, compiled, "cpu", torch.float64)
    assert not layer.state_dict()


@pytest.mark.parametrize("count", [1023, 1024])
def test_scatter_plan_cache_lifetime(count):
    t = np.linspace(0., 1., count)
    layer = ops.NurbsSurfaceLayer(K, K, 1, 1, t, t[::-1], grid=False)
    initial = layer._scatter_basis
    assert (initial is not None) == (count == 1024)
    layer.float()
    if initial is not None:
        assert layer._scatter_basis is not initial
        assert torch.equal(layer._scatter_basis, initial.float())
    layer.to("meta")
    assert layer._scatter_basis is None
    layer.to_empty(device="cpu").double()
    if initial is None:
        assert layer._scatter_basis is None
    else:
        assert torch.equal(layer._scatter_basis, initial)
    assert not layer.state_dict()
