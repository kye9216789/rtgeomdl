from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
from torch.utils._python_dispatch import TorchDispatchMode

from rtgeomdl.optim import ALMConfig, BatchedALMSession, BatchedLBFGS, LBFGSConfig


DEVICES = ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]


def _state(opt):
    return (
        opt.s_hist,
        opt.y_hist,
        opt.rho_hist,
        opt.valid_hist,
        opt.x_prev,
        opt.g_prev,
        opt.has_prev,
        opt._gamma,
    )


def _extremes(dtype):
    limit = torch.finfo(dtype).max
    tiny = torch.nextafter(torch.zeros((), dtype=dtype), torch.ones((), dtype=dtype))
    large = 1e38 if dtype == torch.float32 else 1e308
    return torch.tensor(
        [
            -math.inf,
            -limit,
            -large,
            -2,
            -1,
            -tiny,
            -0.0,
            0.0,
            tiny,
            1,
            2,
            large,
            limit,
            math.inf,
            math.nan,
        ],
        dtype=dtype,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_history_curvature_against_finite_masks(dtype):
    values = _extremes(dtype)
    pairs = torch.cartesian_prod(values, values)
    large = 1e38 if dtype == torch.float32 else 1e308
    pairs = torch.cat((pairs, pairs.new_tensor([[large, 0.125], [-large, 0.125]])))
    x, g = pairs.repeat(3, 1).split(1, dim=1)
    n = len(pairs)
    cfg = LBFGSConfig(sy_eps=5e-324, yy_eps=5e-324)
    opt = BatchedLBFGS(len(x), 1, cfg, dtype=dtype)
    opt.has_prev[: 2 * n] = True
    opt._gamma.fill_(3)
    prev = opt.has_prev.clone()
    finite = torch.isfinite(pairs).all(1).repeat(3)
    finite[n : 2 * n] = False
    s = torch.where(finite[:, None], x, 0)
    y = torch.where(finite[:, None], g, 0)
    sy = (s * y).sum(1)
    yy = y.square().sum(1)
    rho = sy.reciprocal()
    ratio = sy / yy
    ok = prev & finite & (sy > cfg.sy_eps) & (yy > cfg.yy_eps)
    ok &= torch.isfinite(sy) & torch.isfinite(yy) & torch.isfinite(rho)
    gamma = torch.where(torch.isfinite(ratio), ratio.clamp(cfg.gamma_min, cfg.gamma_max), 1)
    opt._update_history_(x, g, finite)
    assert torch.equal(opt.valid_hist[:, 0], ok)
    assert torch.equal(opt.rho_hist[:, 0], torch.where(ok, rho, 0))
    assert torch.equal(opt._gamma, torch.where(ok, gamma, 3))
    assert torch.equal(opt.s_hist[:, 0], torch.where(ok[:, None], s, 0))
    assert torch.equal(opt.y_hist[:, 0], torch.where(ok[:, None], y, 0))
    assert torch.equal(opt.has_prev, finite)
    assert torch.equal(opt.x_prev, s)
    assert torch.equal(opt.g_prev, y)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_history_threshold_neighbors(dtype):
    opt = BatchedLBFGS(6, 1, LBFGSConfig(sy_eps=1, yy_eps=1), dtype=dtype)
    one = torch.ones((), dtype=dtype)
    neighbors = torch.stack((one.nextafter(-one), one, one.nextafter(2 * one)))
    x = torch.cat((neighbors / 2, one.expand(3) * 2))[:, None]
    g = torch.cat((one.expand(3) * 2, neighbors))[:, None]
    opt.has_prev.fill_(True)
    opt._update_history_(x, g, torch.ones(6, dtype=torch.bool))
    assert torch.equal(opt.valid_hist[:, 0], torch.tensor([False, False, True] * 2))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_direction_descent_and_post_cap_dot(dtype):
    values = _extremes(dtype)
    gamma, grad = torch.cartesian_prod(values, values[1:-2]).unbind(1)
    g = torch.stack((grad, torch.zeros_like(grad)), 1)
    opt = BatchedLBFGS(len(g), 2, dtype=dtype)
    opt._gamma.copy_(gamma)
    d = -g * gamma[:, None]
    dot = (d * g).sum(1)
    bad = ~torch.isfinite(d).all(1) | ~torch.isfinite(dot) | (dot >= 0)
    d = torch.where(bad[:, None], -g, d)
    norm = d.abs().amax(1, keepdim=True)
    cap = opt.cfg.max_step_inf
    d = d * torch.where(norm > cap, cap / norm, 1)
    actual, dg = opt._compute_direction(g)
    assert torch.equal(actual, d)
    assert torch.equal(dg, (d * g).sum(1))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("k", [1, 5])
def test_selection_against_first_finite_minima(dtype, k):
    values = _extremes(dtype)
    f0, trial = torch.cartesian_prod(values, values).unbind(1)
    cfg = LBFGSConfig(alphas=(1.0, 0.5, 0.25, 2.0, 3.0)[:k], c1_armijo=0.5)
    opt = BatchedLBFGS(len(f0), 1, cfg, dtype=torch.float32)
    f = torch.stack([trial.roll(i) for i in range(k)], 1)
    coords = torch.ones_like(f, dtype=torch.bool)
    coords[::3, 0] = False
    dg = -torch.ones_like(f0, dtype=opt.dtype)
    idx, accept, base, costs = opt._select_step(f0, f.flatten(), coords, dg)
    assert base.dtype == costs.dtype == dtype
    finite = torch.isfinite(f) & coords
    threshold = f0[:, None] + cfg.c1_armijo * opt.alphas.to(dtype) * dg[:, None]
    armijo = finite & torch.isfinite(f0[:, None]) & (f <= threshold)
    best, fallback = f.masked_fill(~finite, math.inf).min(1)
    first = f.masked_fill(~armijo, math.inf).argmin(1)
    improve = finite.any(1) & (~torch.isfinite(f0) | (best < f0))
    assert torch.equal(idx, torch.where(armijo.any(1), first, fallback))
    assert torch.equal(accept, armijo.any(1) | improve)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_armijo_adjacent_values_and_ties(dtype):
    cfg = LBFGSConfig(alphas=(1.0, 0.5, 0.25, 2.0, 3.0), c1_armijo=0.5)
    opt = BatchedLBFGS(5, 1, cfg, dtype=dtype)
    base = torch.ones(5, dtype=dtype)
    half = base[0] / 2
    trials = torch.tensor(
        [half.nextafter(-base[0]), half, half.nextafter(base[0]), 0.99, 1.0], dtype=dtype
    )[:, None].expand(-1, 5)
    idx, accept, _, _ = opt._select_step(
        base, trials.flatten(), torch.ones_like(trials, dtype=torch.bool), -base
    )
    assert torch.equal(idx, torch.tensor([0, 0, 1, 0, 0]))
    assert torch.equal(accept, torch.tensor([True, True, True, True, False]))


@pytest.mark.parametrize("m", [1, 3, 6])
def test_two_loop_against_dense_inverse(m):
    cfg = LBFGSConfig(history_size=m, max_step_inf=math.inf)
    opt = BatchedLBFGS(4, 5, cfg, dtype=torch.float64)
    rng = torch.Generator().manual_seed(380)
    eye = torch.eye(5, dtype=opt.dtype)
    history = []
    prev = None
    for _ in range(m + 3):
        x = torch.randn(4, 5, dtype=opt.dtype, generator=rng)
        g = x * torch.arange(1, 6)
        opt._update_history_(x, g, torch.ones(4, dtype=torch.bool))
        if prev is not None:
            s, y = x - prev[0], g - prev[1]
            history.append((s, y))
            scale = (s * y).sum(1) / y.square().sum(1)
            h = scale[:, None, None] * eye
            for u, v in history[-m:]:
                rho = (u * v).sum(1).reciprocal()[:, None, None]
                left = eye - rho * u[:, :, None] * v[:, None, :]
                h = left @ h @ left.mT + rho * u[:, :, None] * u[:, None, :]
            d, _ = opt._compute_direction(g)
            torch.testing.assert_close(d, -(h @ g[:, :, None]).squeeze(2), rtol=2e-13, atol=2e-13)
        prev = x, g


@pytest.mark.parametrize("batch", [1, 4, 32])
@pytest.mark.parametrize("m", [1, 3, 6, 12])
@pytest.mark.parametrize("k", [1, 5])
@pytest.mark.parametrize("reset", [False, True])
def test_replay_with_history_resets(batch, m, k, reset):
    x = torch.linspace(-2, 2, batch * 3).reshape(batch, 3)
    session = BatchedALMSession(
        x,
        lambda z: z.square().sum(1),
        lambda z: z[:, :1] - 0.1,
        alm_cfg=ALMConfig(outer_iters=2, inner_iters=3, reset_lbfgs_on_outer=reset),
        lbfgs_cfg=LBFGSConfig(history_size=m, alphas=LBFGSConfig().alphas[:k]),
    )
    first, _ = session.replay(x)
    state = tuple(t.clone() for t in _state(session.opt))
    session.replay(-x)
    again, _ = session.replay(x)
    assert torch.equal(first, again)
    for actual, expected in zip(_state(session.opt), state):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_invalid_projection_and_rejection_cleanup(device):
    opt = BatchedLBFGS(4, 1, dtype=torch.float32, device=device)
    x = torch.ones(4, 1, device=device)
    opt._update_history_(x * 0, x * 0, torch.ones(4, dtype=torch.bool, device=device))

    def project(z):
        z.view(4, -1)[0] = math.inf
        z.view(4, -1)[1] = -math.inf
        z.view(4, -1)[2] = math.nan
        return z

    def loss(z):
        if torch.is_grad_enabled():
            return z.square().sum(1)
        z.zero_()
        return z.sum(1)

    result = opt.step_(x, loss, project)
    assert torch.equal(result, x.new_tensor([1.0, 1.0, 1.0, 0.0]))
    assert torch.equal(x[:3], torch.ones_like(x[:3]))
    assert 0 < x[3, 0] < 1
    for t in (opt.s_hist, opt.y_hist, opt.valid_hist, opt.rho_hist, opt.has_prev):
        assert not t[:3].any()
        assert t[3].any()
    assert torch.equal(opt._gamma[:3], torch.ones_like(opt._gamma[:3]))


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.parametrize("method", ["_compute_direction", "_update_history_", "_select_step"])
def test_tensor_step_fullgraph(backend, method):
    from torch._dynamo.testing import CompileCounterWithBackend

    eager, compiled = (BatchedLBFGS(4, 3, dtype=torch.float32) for _ in range(2))
    x = torch.arange(12, dtype=eager.dtype).reshape(4, 3)
    finite = torch.tensor([True, False, True, True])
    for opt in (eager, compiled):
        opt._update_history_(-x, -2 * x, finite)
        opt._update_history_(x, 2 * x, finite)

    counter = CompileCounterWithBackend(backend)
    try:
        fn = torch.compile(getattr(compiled, method), fullgraph=True, backend=counter)
        for z in (x + 1, -x):
            args = {
                "_compute_direction": (z,),
                "_update_history_": (z, 2 * z, finite),
                "_select_step": (
                    z[:, 0],
                    z[:, :1].expand(-1, 5).flatten(),
                    finite[:, None].expand(-1, 5),
                    -z[:, 1],
                ),
            }[method]
            expected = getattr(eager, method)(*args)
            actual = fn(*args)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(_state(compiled), _state(eager), rtol=0, atol=0)
        assert counter.frame_count == 1
    finally:
        torch._dynamo.reset()


class _NoHostSync(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        assert func != torch.ops.aten._local_scalar_dense.default
        if func == torch.ops.aten._to_copy.default and args[0].device.type != "cpu":
            assert kwargs.get("device", args[0].device).type != "cpu"
        if func == torch.ops.aten.copy_.default and args[0].device.type == "cpu":
            assert args[1].device.type == "cpu"
        return func(*args, **kwargs)


@pytest.mark.parametrize("device", DEVICES)
def test_step_without_host_sync(device):
    opt = BatchedLBFGS(4, 3, dtype=torch.float32, device=device)
    x = torch.arange(12, device=device, dtype=opt.dtype).reshape(4, 3)
    with _NoHostSync():
        for project in (None, lambda z: z.clamp(-3, 3)):
            opt.step_(x, lambda z: z.square().sum(1), project)
