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


@pytest.mark.parametrize("kind,block", [
    ("curve", False), ("curve", True), ("grid", False), ("grid", True), ("scatter", False),
])
def test_mixed_basis_lifetime(kind, block, monkeypatch):
    import weakref
    from rtgeomdl.torch import _layer_policy as policy

    layer = _layer(kind, dtype=torch.float32, block_basis=block)
    shapes = (2, 2) if kind == "curve" else (2, 2, 2)
    original = policy._buffer_from_numpy
    copies = []

    def track(*args):
        value = original(*args)
        copies.append(weakref.ref(value))
        return value

    with monkeypatch.context() as patch:
        patch.setattr(policy, "_buffer_from_numpy", track)
        _check(kind, layer, "cpu", torch.float32)
        assert not copies
        with torch.inference_mode():
            layer(torch.ones(shapes, dtype=torch.float64))
        count = 1 if kind == "curve" else 2
        assert len(copies) == count
        for _ in range(2):
            _check(kind, layer, "cpu", torch.float64)
        assert len(copies) == count
        assert all(ref() is not None and not ref().is_inference() for ref in copies)
    assert not layer.state_dict()
    layer.double()
    assert all(ref() is None for ref in copies)
    _check(kind, layer, "cpu", torch.float64)
    layer.float()
    _check(kind, layer, "cpu", torch.float64)
    layer.to("meta").to_empty(device="cpu")
    _check(kind, layer, "cpu", torch.float64)


@pytest.mark.parametrize("kind", ["curve", "grid"])
def test_mixed_basis_fullgraph(kind):
    torch.compiler.reset()
    layer = _layer(kind, dtype=torch.float32, block_basis=False)
    compiled = torch.compile(layer, backend="aot_eager", fullgraph=True)
    for _ in range(2):
        _check(kind, compiled, "cpu", torch.float64)
    _check(kind, layer, "cpu", torch.float64)


def test_mixed_basis_transform_first():
    layer = _layer("curve", dtype=torch.float32)
    x = torch.ones(2, 2, dtype=torch.float64)
    _, tangent = torch.func.jvp(layer, (x,), (x,))
    torch.testing.assert_close(tangent, torch.ones_like(tangent))
    _check("curve", layer, "cpu", torch.float64)
    assert all(not torch._C._functorch.is_functorch_wrapped_tensor(t)
               for t in layer._fp64_basis.values())


@pytest.mark.requires_capability("cuda")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_mixed_grid_device_move():
    layer = _layer("grid", dtype=torch.float32).cuda()
    with torch.inference_mode():
        layer(torch.ones(2, 2, 2, dtype=torch.float64, device="cuda"))
    _check("grid", layer, "cuda", torch.float64)
    assert len(layer._fp64_basis) == 2
    assert all(x.is_cuda for x in layer._fp64_basis.values())
    layer.cpu()
    assert not layer._fp64_basis
    _check("grid", layer, "cpu", torch.float64)
    assert all(x.device.type == "cpu" for x in layer._fp64_basis.values())


@pytest.mark.parametrize("kind", ["curve", "grid"])
def test_mixed_basis_without_compiler_predicate(kind, monkeypatch):
    layer = _layer(kind, dtype=torch.float32)
    with monkeypatch.context() as patch:
        patch.delattr(torch.compiler, "is_compiling", raising=False)
        _check(kind, layer, "cpu", torch.float64)
        _check(kind, layer, "cpu", torch.float64)
    assert layer._fp64_basis


@pytest.mark.parametrize("kind", ["curve", "grid", "scatter"])
def test_mixed_basis_pickle(kind):
    import copy
    import io

    layer = _layer(kind, dtype=torch.float32)
    # Old whole-module checkpoints predate this transient field.
    state = layer.__getstate__()
    state.pop("_fp64_basis", None)
    legacy = type(layer).__new__(type(layer))
    legacy.__setstate__(state)
    legacy.float()
    _check(kind, legacy, "cpu", torch.float64)
    assert legacy._fp64_basis
    buf = io.BytesIO()
    torch.save(legacy, buf)
    buf.seek(0)
    for restored in (torch.load(buf, weights_only=False), copy.deepcopy(legacy)):
        assert not restored._fp64_basis
        _check(kind, restored, "cpu", torch.float64)


def test_mixed_basis_grad_around_cold_compile():
    import copy
    import io

    layer = _layer("curve", dtype=torch.float32)
    compiled = torch.compile(layer, backend="eager", fullgraph=True)
    x = torch.tensor([[2., 4.], [10., -4.]], dtype=torch.float64)
    grad = torch.func.grad(lambda z: compiled(z).sum())(x)
    basis = torch.from_numpy(np.stack((1 - U, U), -1))
    torch.testing.assert_close(grad, basis.sum(0)[:, None].expand_as(x))
    assert not layer._fp64_basis
    torch.save(layer, io.BytesIO())
    _check("curve", copy.deepcopy(layer), "cpu", torch.float64)
    _check("curve", layer, "cpu", torch.float64)


def test_mixed_basis_simulated_torch22_import():
    """Model the older predicate location before importing the layer module."""
    import subprocess
    import sys

    subprocess.run([sys.executable, "-c", """
import sys
import torch
import torch._dynamo as dynamo

assert "rtgeomdl.torch" not in sys.modules
# New Dynamo delegates to the public symbol. Give it an independent
# predicate before removing that symbol in this isolated interpreter.
if hasattr(torch.compiler, "is_compiling"):
    dynamo.is_compiling = torch.compiler.is_compiling
    del torch.compiler.is_compiling

from rtgeomdl.torch import NurbsCurveLayer, NurbsSurfaceLayer, _layer_policy
assert _layer_policy._is_compiling is dynamo.is_compiling
k = [0., 0., 1., 1.]
u = [.25, .75]
b = torch.tensor([[.75, .25], [.25, .75]], dtype=torch.float64)
curve = NurbsCurveLayer(k, 1, u, dtype=torch.float32)
grid = NurbsSurfaceLayer(k, k, 1, 1, u, u, grid=True, dtype=torch.float32)
p = torch.arange(4, dtype=torch.float64).reshape(2, 2)
for _ in range(2):
    torch.testing.assert_close(curve(p), b @ p)
    torch.testing.assert_close(grid(p[..., None])[..., 0], b @ p @ b.T)
assert len(curve._fp64_basis) == 1 and len(grid._fp64_basis) == 2
"""], check=True)


@pytest.mark.parametrize("op", ["checkpoint", "cond"])
def test_mixed_basis_cold_higher_order(op):
    from torch.utils.checkpoint import checkpoint

    left = ops.NurbsCurveLayer(K, 1, [.125, .5, .625], dtype=torch.float32)
    right = ops.NurbsCurveLayer(K, 1, [.75, .5, .25], dtype=torch.float32)

    def evaluate(x):
        if op == "checkpoint":
            return checkpoint(left, x, use_reentrant=False)
        return torch.cond(x[0, 0] > 0, left, right, (x,))

    compiled = torch.compile(evaluate, backend="aot_eager", fullgraph=True)
    for sign in (1., -1.):
        x = torch.tensor([[sign, 5.], [4., -1.]], dtype=torch.float64, requires_grad=True)
        u = [.125, .5, .625] if op == "checkpoint" or sign > 0 else [.75, .5, .25]
        b = torch.tensor([[1 - t, t] for t in u], dtype=x.dtype)
        y = compiled(x)
        seed = torch.arange(6, dtype=x.dtype).reshape_as(y) - 2
        torch.testing.assert_close(y, b @ x)
        torch.testing.assert_close(torch.autograd.grad(y, x, seed)[0], b.T @ seed)


@pytest.mark.parametrize("kind", ["curve", "grid"])
@pytest.mark.parametrize("warm", [False, True])
def test_mixed_basis_single_specialization_per_shape(kind, warm):
    torch._dynamo.reset()
    layer = _layer(kind, dtype=torch.float32, block_basis=False)
    if warm:
        shape = (2, 2) if kind == "curve" else (2, 2, 2)
        with torch.inference_mode():
            layer(torch.ones(shape, dtype=torch.float64))
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(layer, backend=backend, fullgraph=True, dynamic=False)
    seen = set()
    for n in (2, 2, 3, 4, 5, 6, 7, 8, 9, 2):
        shape = (n, 2, 2) if kind == "curve" else (n, 2, 2, 2)
        x = torch.linspace(-1, 1, int(np.prod(shape)), dtype=torch.float64).reshape(shape)
        x.requires_grad_()
        b = torch.from_numpy(np.stack((1 - U, U), -1))
        c = torch.from_numpy(np.stack((1 - V, V), -1))
        expected = b @ x if kind == "curve" else torch.einsum("mi,nj,bijc->bmnc", b, c, x)
        y = compiled(x)
        torch.testing.assert_close(y, expected)
        torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0],
                                   torch.autograd.grad(expected.sum(), x)[0])
        seen.add(n)
        assert len(graphs) == len(seen)
    assert len(graphs) == 8


def test_mixed_basis_fake_then_real():
    from torch._subclasses.fake_tensor import FakeTensorMode

    layer = _layer("curve", dtype=torch.float32)
    x = torch.ones(2, 2, dtype=torch.float64)
    with FakeTensorMode(allow_non_fake_inputs=True) as mode:
        assert layer(mode.from_tensor(x)).shape == (len(U), 2)
    assert not layer._fp64_basis
    _check("curve", layer, "cpu", torch.float64)
    assert len(layer._fp64_basis) == 1
    assert all(type(t) is torch.Tensor for t in layer._fp64_basis.values())


@pytest.mark.parametrize("kind,block", [
    ("curve", False), ("curve", True), ("grid", False), ("grid", True),
])
@pytest.mark.parametrize("setup", ["cold", "warm", "matched32", "matched64"])
def test_mixed_basis_compile_setup(kind, block, setup):
    torch._dynamo.reset()
    dtype = torch.float32 if setup == "matched32" else torch.float64
    plan = torch.float64 if setup == "matched64" else torch.float32
    layer = _layer(kind, dtype=plan, block_basis=block)
    assert not layer._fp64_basis
    if setup == "warm":
        shape = (2, 2) if kind == "curve" else (2, 2, 2)
        with torch.inference_mode():
            layer(torch.ones(shape, dtype=dtype), torch.ones(shape[:-1], dtype=dtype))
        assert len(layer._fp64_basis) == (1 if kind == "curve" else 2)
    initial = layer._fp64_basis.copy()
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(layer, backend=backend, fullgraph=True)
    for _ in range(3):
        _check(kind, compiled, "cpu", dtype)
        assert len(graphs) == 1
        assert layer._fp64_basis.keys() == initial.keys()
        for key, value in initial.items():
            assert layer._fp64_basis[key] is value
            assert not value.is_inference()
            np.testing.assert_array_equal(value.numpy(), getattr(layer, key))
    if setup != "cold":
        # No NumPy coefficient import should appear in these forward graphs.
        assert all(node.target is not torch.as_tensor for node in graphs[0].graph.nodes)
    layer.double().float()
    assert not layer._fp64_basis
