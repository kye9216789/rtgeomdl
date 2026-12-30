from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")
api = pytest.importorskip("rtgeomdl.torch")
from rtgeomdl.torch import _triton_dynamic_curve as fused
from test_curve_queries import _homogeneous

cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or bool(torch.version.hip) or not fused._HAS_TRITON,
    reason="CUDA with Triton unavailable",
)
devices = ["cpu", pytest.param("cuda", marks=cuda)]


def _case(device, dtype, rational, per_curve):
    x = torch.linspace(.14, .89, 10, device=device, dtype=dtype).reshape(1, 10)[:, ::2]
    points = torch.linspace(-1, 1, 16, device=device, dtype=dtype).sin().view(2, 2, 4).mT
    w = x.new_tensor([.9, 1., 1.25, .7]).requires_grad_() if rational else x.new_empty(0)
    knots = x.new_tensor([[0., 0., 0., t, 1., 1., 1.] for t in (.38, .6)])
    plan = api.prepare_curve_knots(knots if per_curve else knots[0], 2, dtype=dtype)
    masks = torch.ones(2, 5, device=device, dtype=torch.bool)
    return x.requires_grad_(), points.requires_grad_(), w, plan.K, plan.last, masks, 2, 1, rational


def _seed(x):
    return torch.linspace(-.2, .3, 40, device=x.device, dtype=x.dtype).view(2, 5, 2, 2).mT


def test_fake_cuda_fullgraph_dispatch(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    monkeypatch.setattr(fused, "_is_triton_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    targets = []

    def backend(graph, inputs):
        targets.extend(node.target for node in graph.graph.nodes)
        return graph.forward

    def evaluate(x, points, w, knots, last, masks):
        if fused.supported(x, points, w, knots, masks, 3, 1):
            return fused.dynamic_curve_fwd(x, points, w, knots, last, masks, 3, 1, True)
        return x

    with FakeTensorMode():
        x, points, w, knots = (torch.empty(s, device="cuda") for s in [(1, 3), (2, 5, 7), (5,), (9,)])
        masks = torch.empty((2, 3), device="cuda", dtype=torch.bool)
        last = torch.empty((), device="cuda", dtype=torch.long)
        compiled = torch.compile(evaluate, fullgraph=True, backend=backend)
        assert compiled(x, points, w, knots, last, masks).shape == (2, 3, 2, 7)
        assert torch.ops.rtgeomdl.dynamic_curve_fwd.default in targets
        assert not fused.supported(x, points, w, knots, masks, 6, 1)
        assert not fused.supported(x, points, w, knots, masks, 3, 4)
        assert not fused.supported(x, points, w, knots, torch.empty(0, device="cuda"), 3, 1)
        assert not fused.supported(x, torch.empty((5, 9), device="cuda"), w, knots, masks, 3, 1)
        monkeypatch.setattr(fused, "_FORCE_TENSOR_FALLBACK", True)
        assert not fused.supported(x, points, w, knots, masks, 3, 1)


@pytest.mark.parametrize("rat", [False, True])
def test_fake_and_registered_second_pullback(monkeypatch, rat):
    from torch._subclasses.fake_tensor import FakeTensorMode

    args = _case("cpu", torch.double, rat, True)
    x, points, w, knots, _, masks, p, k, _ = args
    assert not fused.supported(x, points, w, knots, masks, p, k)
    g = _seed(x).requires_grad_()
    with FakeTensorMode() as mode:
        fake = tuple(mode.from_tensor(t) if isinstance(t, torch.Tensor) else t for t in args)
        y = fused.dynamic_curve_fwd(*fake)
        grads = fused.dynamic_curve_bwd(*fake, mode.from_tensor(g))
        for actual, expected in zip((y, *grads), (g, x, points, w), strict=True):
            assert actual.shape == expected.shape
            assert actual.device == expected.device and actual.dtype == expected.dtype
            assert actual.stride() == torch.empty(expected.shape).stride()
    leaves = (x, points, w) if rat else (x, points)
    ref = api.eval_curve_ders(x, points, knots, p, k, w if rat else None)
    pull = torch.autograd.grad(ref, leaves, g, create_graph=True)
    seeds = tuple(t.detach().cos() for t in pull)
    expected = torch.autograd.grad(pull, (*leaves, g), seeds)

    def replay_first_order(*inputs):
        output, _, *destinations = inputs[9:]
        if output is not None:
            output.copy_(ref.detach())
        else:
            for dst, value in zip(destinations, pull):
                dst.copy_(value.detach())

    monkeypatch.setattr(fused, "_launch", replay_first_order)
    value = fused.dynamic_curve_fwd(*args)
    first = torch.autograd.grad(value, leaves, g, create_graph=True)
    torch.testing.assert_close(torch.autograd.grad(first, (*leaves, g), seeds), expected)


@cuda
@pytest.mark.requires_capability("cuda")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("rat", [False, True])
@pytest.mark.parametrize("per_curve", [False, True])
def test_opcheck(dtype, rat, per_curve):
    args = _case("cuda", dtype, rat, per_curve)
    g = _seed(args[0]).requires_grad_()
    torch.library.opcheck(fused.dynamic_curve_fwd, args)
    torch.library.opcheck(fused.dynamic_curve_bwd, (*args, g))


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("bank", [False, True])
@pytest.mark.parametrize("rat", [False, True])
@pytest.mark.parametrize("degree", range(1, 6))
def test_jets_and_strided_pullback(device, bank, rat, degree):
    dim = (degree - 1 + 4 * bank) % 8 + 1
    order = (degree + bank + rat) % 4
    dtype = torch.float32 if (degree + rat) % 2 else torch.float64
    n = degree + 3
    rng = np.random.default_rng(401 + degree)
    pts = torch.tensor(rng.normal(size=(2, dim, n)), device=device, dtype=dtype).mT.requires_grad_()
    w = torch.linspace(.75, 1.2, n, device=device, dtype=dtype).requires_grad_() if rat else None
    knots = pts.new_tensor([[0.] * (degree + 1) + [t, .7] + [1.] * (degree + 1) for t in (.3, .45)])
    x = pts.new_tensor([[0., .3], [.45, .7], [.8, 1.]]).requires_grad_()
    if not bank:
        x = x.T.detach().requires_grad_()
    leaves = (x, pts, w) if rat else (x, pts)

    def evaluate():
        if bank:
            return api.eval_curve_bank(x, pts, knots, degree, w, order=order)
        return api.eval_curve_ders(x, pts, knots, degree, order, w)

    with patch.object(fused, "_launch", wraps=fused._launch) as launch:
        y = evaluate()
        g = torch.linspace(-.1, .2, 2 * y.numel(), device=device, dtype=dtype)[::2].view_as(y)
        grads = torch.autograd.grad(y, leaves, g)
        assert launch.call_count == (2 if device == "cuda" else 0)
    with patch.object(fused, "_FORCE_TENSOR_FALLBACK", True):
        ref = evaluate()
        expected = torch.autograd.grad(ref, leaves, g)
    eps = torch.finfo(dtype).eps
    for actual, want in zip((y, *grads), (ref, *expected), strict=True):
        torch.testing.assert_close(actual, want, rtol=128 * eps,
                                   atol=128 * eps * max(1., want.detach().abs().max().item()))
    u = (x.T if bank else x).detach().cpu().double().numpy()
    for i in range(2):
        oracle = _homogeneous(u[i], pts[i].detach().cpu().double().numpy(),
                              None if w is None else w.detach().cpu().double().numpy(),
                              knots[i].cpu().double().numpy(), degree, order)
        values = (y[:, i] if bank else y[i]).detach().cpu().numpy()
        for j in range(order + 1):
            np.testing.assert_allclose(values[:, j], oracle[:, j], rtol=64 * eps,
                                       atol=32 * eps * (degree / .25) ** j)


@pytest.mark.parametrize("device", devices)
def test_invalid_rows_and_repeated_endpoint(device):
    x = torch.tensor([[.3, .5, 1., float("nan")]], dtype=torch.double, device=device, requires_grad=True)
    pts = torch.arange(10, dtype=x.dtype, device=device).view(2, 5, 1).requires_grad_()
    w = x.new_tensor([[1., 2., 3., 4., 5.], [1., 0., 1., 1., 1.]], requires_grad=True)
    knots = x.new_tensor([0., 0., 0., .5, 1., 1., 1., 2.])
    leaves = (x, pts, w)

    def run():
        y = api.eval_curve_ders(x, pts, knots, 2, 3, w)
        g = torch.where(torch.isfinite(y), 1., float("nan")).to(x.dtype)
        return y, *torch.autograd.grad(y, leaves, g)

    actual = run()
    with patch.object(fused, "_FORCE_TENSOR_FALLBACK", True):
        expected = run()
    torch.testing.assert_close(actual, expected, equal_nan=True)
    y, dx, dp, dw = actual
    assert y[0, 2, 0, 0] == 3 and y[1].isnan().all() and y[:, 3].isnan().all()
    assert dx[0, 3] == 0 and not dp[1].any() and not dw[1].any()
    empty = api.eval_curve_ders(x[:, :0], pts, knots, 2, 3, w)
    assert empty.shape == (2, 0, 4, 1)
    assert all(not t.any() for t in torch.autograd.grad(empty.sum(), leaves))


@cuda
@pytest.mark.requires_capability("cuda")
def test_deterministic_collision_owners():
    x, pts, w, knots, *_ = _case("cuda", torch.double, True, True)
    x = x.detach().repeat(23, 1, 1).requires_grad_()
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()

    def pull():
        y = api.eval_curve_ders(x, pts, knots, 2, 2, w)
        return torch.autograd.grad(y, (x, pts, w), y.cos())

    reference = pull()
    try:
        torch.use_deterministic_algorithms(True)
        first = pull()
        torch.testing.assert_close(first, reference)
        for _ in range(3):
            for a, b in zip(first, pull(), strict=True):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)


@pytest.mark.parametrize("device", devices)
def test_fullgraph_aot_gradgrad_and_composed_hvp(device):
    x, pts, w, knots, *_ = _case(device, torch.double, True, False)
    plan = api.prepare_curve_knots(knots, 2, dtype=x.dtype)
    inputs = x, pts, w

    def jets(u, points, weights):
        return api.eval_curve_ders(u, points, plan, 2, 1, weights)

    def loss(*args):
        return jets(*args).square().sum()

    def hvp(*args):
        return torch.func.jvp(torch.func.grad(loss, argnums=(0, 1, 2)), args,
                              tuple(torch.ones_like(t) for t in args))[1]

    assert torch.autograd.gradgradcheck(jets, inputs, fast_mode=True, nondet_tol=1.e-11)
    eager = loss(*inputs)
    first = torch.autograd.grad(eager, inputs, create_graph=True)
    second = torch.autograd.grad(sum(t.sum() for t in first), inputs)
    backend = "inductor" if device == "cuda" else "aot_eager"
    compiled = torch.compile(loss, fullgraph=True, backend=backend)
    actual = compiled(*inputs)
    torch.testing.assert_close(actual, eager)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs), first)
    torch.testing.assert_close(torch.compile(hvp, fullgraph=True, backend=backend)(*inputs), second)
    mapped = torch.vmap(lambda u: jets(u[None], pts, w))(x)
    torch.testing.assert_close(mapped[0], jets(*inputs))


@pytest.mark.parametrize("device", devices)
def test_long_span_search_and_full_break(device):
    grid = torch.linspace(0., 1., 4097, dtype=torch.double, device=device)
    knots = torch.cat((grid[:1], grid[:2049], grid[2048:], grid[-1:]))
    points = torch.arange(4098, device=device, dtype=grid.dtype)[:, None]
    mid = grid[2048]
    x = torch.stack((mid.nextafter(grid[0]), mid, mid.nextafter(grid[-1]), grid[-1]))[None]
    y = api.eval_curve_ders(x, points, knots, 1, 1)
    torch.testing.assert_close(y[0, :, 0, 0], x.new_tensor([2048., 2049., 2049., 4097.]),
                               atol=1.e-12, rtol=0.)
    torch.testing.assert_close(y[0, :, 1, 0], x.new_full((4,), 4096.))


@pytest.mark.parametrize("device", devices)
def test_compensated_midpoint_slope(device):
    x = torch.tensor([[.5]], device=device, dtype=torch.double, requires_grad=True)
    points = x.new_tensor([[0.], [2.**32], [2.**-32]])
    knots = x.new_tensor([0.] * 3 + [1.] * 3)
    weights = x.new_tensor([1., 2.**32, 1.])
    ref = x.new_tensor(2.**-31 / (1 + 2.**32))
    y = api.eval_curve_ders(x, points, knots, 2, 1, weights)
    dx, = torch.autograd.grad(y[..., 0, :].sum(), x)
    for actual in (y[..., 1, 0], dx):
        torch.testing.assert_close(actual, ref.expand_as(x), rtol=2.e-15, atol=0.)


@pytest.mark.parametrize(
    "device,dtype,exponent",
    [
        ("cpu", torch.float32, 26),
        ("cpu", torch.float64, 55),
        ("mps", torch.float32, 26),
        pytest.param("cuda", torch.float32, 26, marks=cuda),
        pytest.param("cuda", torch.float64, 55, marks=cuda),
    ],
)
def test_dominant_rational_slope(device, dtype, exponent):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    h = 2.0 ** -exponent
    u = torch.tensor([[h / 2]], dtype=dtype, device=device, requires_grad=True)
    p = u.new_tensor([[0.0], [1.0]], requires_grad=True)
    w = u.new_tensor([1.0, 1 / h], requires_grad=True)
    k = u.new_tensor([0.0, 0.0, h, h])
    if device == "cuda":
        assert fused.supported(u, p, w, k, torch.ones_like(u, dtype=torch.bool), 1, 1)
    slope = api.eval_curve_ders(u, p, k, 1, 1, w)[0, 0, 1, 0]
    expected = 4 / (1 + h) ** 2
    torch.testing.assert_close(slope, u.new_tensor(expected))
    dp = torch.autograd.grad(slope, p, create_graph=True)[0]
    torch.testing.assert_close(dp.flatten(), u.new_tensor([-expected, expected]))
    assert dp.sum().item() == 0
    du = torch.autograd.grad(dp[1, 0], u, retain_graph=True)[0]
    expected_du = -4 * expected * (1 - h) / (h * (1 + h))
    torch.testing.assert_close(du, torch.full_like(u, expected_du))
    mixed = torch.autograd.grad(dp.sum(), (u, w))
    for g in mixed:
        torch.testing.assert_close(g, torch.zeros_like(g))
