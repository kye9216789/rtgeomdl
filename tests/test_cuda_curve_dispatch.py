"""Fixed curve dispatch policy and device execution checks."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rtgeomdl.torch import NurbsCurveLayer, _triton_kernels as tk


@pytest.mark.parametrize("m,expected", [(16, False), (48, False), (64, False),
                                        (65, True), (160, True), (256, True)])
def test_curve_crossover(m, expected):
    for b, n in ((32, 64), (8, 1024)):
        assert tk.should_use_triton_curve(b, m, n, 7, 3, torch.float32) is expected
    assert tk.should_keep_curve_basis(m, 1024, torch.float32) is (not expected)
    assert tk.should_use_triton_curve(32, m, 64, 7, 3, torch.float64)


def test_curve_occupancy_limits():
    select = tk.should_use_triton_curve
    assert not select(128, 48, 64, 8, 4, torch.float32)
    assert select(129, 48, 64, 8, 4, torch.float32)
    assert select(128, 48, 64, 9, 4, torch.float32)
    assert select(1, 48, 1025, 3, 1, torch.float32)
    assert select(0, 48, 64, 3, 1, torch.float32)
    assert select(1, 48, 64, 0, 1, torch.float32)


@pytest.mark.parametrize("capturing", [False, True])
def test_curve_selector_requires_resident_plan(monkeypatch, capturing):
    from torch._subclasses.fake_tensor import FakeTensorMode

    monkeypatch.setattr(tk, "_is_triton_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    reason = tk._triton_fallback_reason
    with FakeTensorMode():
        x = torch.empty(4, 8, 16, 7, device="cuda", dtype=torch.float32)
        assert reason(x, 16, 64, 3, 6) is None
        assert reason(x, 16, 64, 3, 6, has_basis_plan=True) == "small_curve"
        assert reason(x, 16, 1024, 3, 6, has_basis_plan=True) is None
        assert reason(x, 16, 64, 9, 6, has_basis_plan=True) == "unsupported_plan"


def test_curve_tiles():
    tile = tk.select_triton_curve_tile
    assert tile(127, 160, 32, 3, 4, backward=False) == (16, 4, 1)
    assert tile(128, 160, 32, 3, 4, backward=False) == (32, 4, 2)
    assert tile(8, 256, 1024, 7, 4, backward=True) == (16, 8, 2)
    assert tile(8, 256, 1025, 7, 4, backward=True) == (32, 8, 2)
    for backward in (False, True):
        assert tile(1, 48, 64, 70, 4, backward=backward) == (32, 64, 4)


@pytest.mark.parametrize("compiled", [False, True])
def test_curve_transform_eligibility(compiled):
    # Exercise real wrappers. A grad hidden by vmap cannot safely enter
    # the library op even though the inner batched tensor has requires_grad=False.
    def apply(x):
        if tk._unsupported_curve_transform(x):
            return 2 * x
        if tk.should_use_triton_curve(32, 16, 64, 7, 3, x.dtype):
            return 4 * x
        return 3 * x

    def run(x):
        return (
            torch.vmap(apply)(x),
            torch.func.jvp(apply, (x,), (x,))[1],
            torch.func.grad(lambda t: torch.vmap(apply)(t).sum())(x),
        )

    if compiled:
        run = torch.compile(run, fullgraph=True, backend="eager")
    x = torch.ones(2, 3)
    torch.testing.assert_close(run(x), (3 * x, 3 * x, 2 * x))


@pytest.mark.requires_capability("cuda")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_curve_dispatch_transforms(monkeypatch):
    from rtgeomdl.torch import layers

    assert tk._is_triton_available()
    # Piecewise linear splines at interior points, with gaps in the CSR
    # transpose, a partial sample tile and a non-leading vmap dimension.
    m, n = 160, 67
    u = (np.arange(n) * 2 + 0.25) / (m - 1)
    knots = np.r_[0., np.linspace(0., 1., m), 1.]
    layer = NurbsCurveLayer(knots, 1, u, deriv_order=1, dtype=torch.float64, device="cuda")
    x = torch.linspace(-1., 1., 2 * m * 3, device="cuda", dtype=torch.float64).view(2, m, 3)
    v = x.cos()
    seed = torch.linspace(-1., 1., 2 * n * 2 * 3, device="cuda", dtype=x.dtype).view(2, n, 2, 3)

    def reference(t):
        a, b = t[:, :2 * n:2], t[:, 1:2 * n:2]
        return torch.stack((0.75 * a + 0.25 * b, (m - 1) * (b - a)), dim=2)

    def check(actual, expected):
        torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)

    def value_grad(fn, t):
        t = t.detach().requires_grad_()
        y = fn(t)
        return y, torch.autograd.grad(y, t, seed)[0]

    check(value_grad(layer, x), value_grad(reference, x))
    with monkeypatch.context() as patch:
        calls = []
        contract = layers._contract_triton_1d

        def record(*args):
            calls.append(True)
            return contract(*args)

        patch.setattr(layers, "_contract_triton_1d", record)
        check(torch.vmap(layer, in_dims=1)(x.transpose(0, 1)), reference(x))
        check(torch.func.jvp(layer, (x,), (v,)), (reference(x), reference(v)))
        assert len(calls) == 2

    check(value_grad(torch.compile(layer, fullgraph=True), x), value_grad(reference, x))
    compiled_jvp = torch.compile(lambda a, b: torch.func.jvp(layer, (a,), (b,)), fullgraph=True)
    check(compiled_jvp(x, v), (reference(x), reference(v)))

    # Exercise the transpose's batching and dual rules directly too.
    plan = layer._ensure_triton_tensors(x.device, x.dtype)

    def transpose(g):
        return tk._call_triton_bwd_dual_safe(g, *plan, m, 2, 2)

    expected = value_grad(reference, x)[1]
    check(torch.vmap(transpose)(torch.stack((seed, -seed))), torch.stack((expected, -expected)))
    check(torch.func.jvp(transpose, (seed,), (-seed,)), (expected, -expected))


@pytest.mark.cuda_graph
@pytest.mark.requires_capability("cuda")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_curve_graph_replay():
    assert tk._is_triton_available()
    m = 256
    knots = np.r_[0., np.linspace(0., 1., m), 1.]
    layer = NurbsCurveLayer(knots, 1, np.linspace(0., 1., 1024), device="cuda", dtype=torch.float32)
    x = torch.ones(8, m, 7, device="cuda", requires_grad=True)

    def step():
        y = layer(x)
        return y, torch.autograd.grad(y.square().sum(), x)[0]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = step()
    with torch.no_grad():
        x.copy_(torch.linspace(-1., 1., x.numel(), device=x.device).view_as(x))
    graph.replay()
    torch.testing.assert_close(captured, step(), rtol=0., atol=0.)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=[
        pytest.mark.requires_capability("mps"),
        pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable"),
    ]),
    pytest.param("cuda", marks=[
        pytest.mark.requires_capability("cuda"),
        pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
    ]),
])
def test_manual_dual_inside_curve_grad(device, monkeypatch):
    from rtgeomdl.torch import layers

    m = 129
    knots = np.r_[0., np.linspace(0., 1., m), 1.]
    samples = (np.arange(m - 1) + .25) / (m - 1)
    layer = NurbsCurveLayer(knots, 1, samples, dtype=torch.float32, device=device)
    x = torch.arange(m * 2, dtype=torch.float32, device=device).view(m, 2) / 128
    direction = x.flip(0) - .5
    ad = torch.autograd.forward_ad

    def reference(t):
        return .75 * t[:-1] + .25 * t[1:]

    def evaluate(fn, t):
        with ad.dual_level():
            dual = ad.make_dual(t, direction)
            assert tk._unsupported_curve_transform(dual)
            primal, tangent = ad.unpack_dual(fn(dual))
            return (primal * tangent).sum(), (primal, tangent)

    def run(fn):
        return torch.func.grad(lambda t: evaluate(fn, t), has_aux=True)(x)

    monkeypatch.setattr(layers, "_contract_triton_1d", lambda *args: pytest.fail("nested Triton"))
    torch.testing.assert_close(run(layer), run(reference), atol=0, rtol=0)


def test_manual_dual_vmap_eligibility():
    ad = torch.autograd.forward_ad
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)

    def apply(t):
        assert tk._unsupported_curve_transform(t)
        return t.square()

    with ad.dual_level():
        dual = ad.make_dual(x, torch.ones_like(x))
        assert not tk._unsupported_curve_transform(dual)
        primal, tangent = ad.unpack_dual(torch.vmap(apply)(dual))
        torch.testing.assert_close((primal, tangent), (x.square(), 2 * x))
