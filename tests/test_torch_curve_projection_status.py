"""Curve pullbacks need a converged local solution on each seeded output row."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ops = pytest.importorskip("rtgeomdl.torch")
K = [0., 0., 0., 1., 1., 1.]


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def inputs(device, targets):
    return tuple(torch.tensor(x, device=device, dtype=torch.float64, requires_grad=True)
                 for x in (targets, [[0., 0.], [1., 1.5], [2., 0.]], [1., 2., 1.]))


def output(args, mode, **kw):
    t, p, w = args
    if mode in ("distance", "squared"):
        return ops.project_curve_distance(t, p, K, 2, w, squared=mode == "squared", **kw)
    u, c, d = ops.project_curve(t, p, K, 2, w, squared_dist=mode == "fullsq", **kw)
    return {"u": u, "point": c[..., 0] - c[..., 1], "full": d, "fullsq": d}[mode]


@pytest.mark.parametrize("mode", ["u", "point", "full", "fullsq", "distance", "squared"])
@pytest.mark.parametrize("default", [False, True])
def test_unresolved_active_row(device, mode, default):
    if default:
        target = [1.3240211727988835, 0.09164985803938008]
        kw = dict(init_u=[np.linspace(.05, .95, 91)[24] + .001])
    else:
        target = [.55, .25]
        kw = dict(init_u=[.92], max_iter=1)
    args = inputs(device, [target])
    y = output(args, mode, **kw)
    assert y.device.type == device and torch.isfinite(y).all()
    with pytest.raises(RuntimeError, match=r"did not converge.*row 0.*init_u.*max_iter"):
        torch.autograd.grad(y.sum(), args)


@pytest.mark.parametrize("mode", ["point", "distance"])
@pytest.mark.parametrize("shared", [True, False])
def test_mixed_row_seeds(device, mode, shared):
    t, p, w = inputs(device, [[[-1., -.2], [.55, .25]], [[3., -.2], [.55, .25]]])
    if not shared:
        p = p.repeat(2, 1, 1, 1)
    args = t, p, w
    y = output(args, mode, init_u=[[.2, .92], [.8, .92]], max_iter=1)
    seed = torch.tensor([[1., 0.], [-2., 0.]], device=device, dtype=y.dtype).expand_as(y)
    got = torch.autograd.grad(y, args, seed, retain_graph=True)
    # Only the two strict pins participate. Compare with a solve excluding misses.
    pins = output((t[:, :1], p, w), mode, init_u=[[.2], [.8]], max_iter=1)
    expected = torch.autograd.grad(pins, args, seed[..., :1])
    for a, b in zip(got, expected):
        torch.testing.assert_close(a, b)
    index = r"\(1,\)" if shared else r"\(1, 1\)"
    with pytest.raises(RuntimeError, match=rf"batch {index}, row 1"):
        torch.autograd.grad(y.reshape(-1)[-1], args)


@pytest.mark.parametrize("mode", ["distance", "point", "u"])
def test_same_budget_pins_and_interior(device, mode):
    args = inputs(device, [[-1., -.2], [3., -.2], [.55, .25]])
    for budget, n in [(1, 2), (64, 3)]:
        def solve(t, p, w):
            return output((t, p, w), mode, init_u=[.2, .8, .92][:n], max_iter=budget)

        assert torch.autograd.gradcheck(solve, (args[0][:n], *args[1:]))


def test_local_choices_preserved(device):
    args = inputs(device, [[1., .1]])
    # Opposite guesses select distinct local feet for one broadcast target.
    def solve(*values):
        return output(values, "u", init_u=[[.05], [.95]])

    u = solve(*args)
    assert u[0, 0] < .2 and u[1, 0] > .8
    assert torch.autograd.gradcheck(solve, args)


@pytest.mark.parametrize("mode", ["u", "distance"])
def test_broadcast_guesses_only_one_failure(device, mode):
    args = inputs(device, [[.55, .25]])
    # The same target has a converged and an unresolved initialization.
    good = .09334088450003795
    y = output(args, mode, init_u=[[good], [.92]], max_iter=1)
    got = torch.autograd.grad(y[0].sum(), args, retain_graph=True)
    single = output(args, mode, init_u=[good], max_iter=1)
    for a, b in zip(got, torch.autograd.grad(single.sum(), args)):
        torch.testing.assert_close(a, b)
    with pytest.raises(RuntimeError, match=r"batch \(1,\), row 0"):
        torch.autograd.grad(y[1].sum(), args)
