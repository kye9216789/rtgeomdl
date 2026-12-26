"""CPU exercise of the CUDA projection arithmetic and dispatch gate."""

from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ops = pytest.importorskip("rtgeomdl.torch.ops_project_fit")
D = torch.float64
K = (0.0, 0.0, 1.0, 1.0)


def _run(x, p, w, degree, squared, distance, **opts):
    k = [0.0] * (degree + 1) + [1.0] * (degree + 1)
    if distance:
        out = (ops.project_curve_distance(x, p, k, degree, w, squared=squared, **opts),)
    else:
        out = ops.project_curve(x, p, k, degree, w, squared_dist=squared, **opts)
    seeds = tuple(
        torch.linspace(
            -1.0, 0.75, y.numel(), device=y.device, dtype=y.dtype
        ).reshape_as(y)
        for y in out
    )
    return (*out, *torch.autograd.grad(out, (x, p) if w is None else (x, p, w), seeds))


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("distance", [False, True])
def test_changing_projection(degree, rational, squared, distance, monkeypatch):
    p = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0]]
        if degree == 1
        else [[0.0, 0.0], [0.5, 0.1], [1.0, 0.0]],
        dtype=D,
    )
    p = torch.stack((p, p + 0.02))[:, None].requires_grad_()
    x = torch.tensor([[-0.3, 0.1], [0.25, 0.3], [0.75, -0.2], [1.3, 0.5]], dtype=D)
    w = (
        torch.linspace(1, 1.25, degree + 1, dtype=D).repeat(3, 1).requires_grad_()
        if rational
        else None
    )
    for step in (0.0, 0.03):
        targets = (x + step).requires_grad_()
        args = (targets, p, w, degree, squared, distance)
        with monkeypatch.context() as m:
            m.setattr(ops, "_projection_device", lambda _: False, raising=False)
            native = _run(*args)
        with monkeypatch.context() as m:
            m.setattr(ops, "_projection_device", lambda _: True, raising=False)
            with patch.object(
                ops, "_host_project_curve_forward", side_effect=AssertionError("bridge")
            ), patch.object(
                ops,
                "_host_project_curve_backward",
                side_effect=AssertionError("host VJP"),
            ):
                actual = _run(*args)
        for got, want in zip(actual, native, strict=True):
            torch.testing.assert_close(got, want, atol=2e-10, rtol=2e-10)


@pytest.mark.parametrize("squared", [False, True])
def test_rational_line_closed_form_and_snapshot(monkeypatch, squared):
    monkeypatch.setattr(ops, "_projection_device", lambda _: True)
    p = torch.tensor([[0.0, 0.0], [2.0, 0.0]], dtype=D, requires_grad=True)
    w = torch.tensor([1.0, 2.0], dtype=D, requires_grad=True)
    x = torch.tensor([[0.5, 0.5]], dtype=D, requires_grad=True)
    u, y, d = ops.project_curve(x, p, K, 1, w, squared_dist=squared)
    torch.testing.assert_close(u, torch.tensor([1 / 7], dtype=D))
    torch.testing.assert_close(y, torch.tensor([[0.5, 0.0]], dtype=D))
    torch.testing.assert_close(d, torch.tensor([0.25 if squared else 0.5], dtype=D))
    with torch.no_grad():
        for z in (x, p, w, u, y, d):
            z.fill_(47.0)
    gx, gp, gw = torch.autograd.grad(u.sum(), (x, p, w), retain_graph=True)
    torch.testing.assert_close(gx, torch.tensor([[16 / 49, 0.0]], dtype=D))
    torch.testing.assert_close(gw, torch.tensor([6 / 49, -3 / 49], dtype=D))
    torch.testing.assert_close(
        gp, torch.tensor([[-12 / 49, -4 / 49], [-4 / 49, 4 / 49]], dtype=D)
    )
    gx, gp, gw = torch.autograd.grad(d.sum(), (x, p, w))
    torch.testing.assert_close(gx, torch.tensor([[0.0, 1.0]], dtype=D))
    torch.testing.assert_close(gp, torch.tensor([[0.0, -0.75], [0.0, -0.25]], dtype=D))
    torch.testing.assert_close(gw, torch.zeros_like(w))


def test_two_spans_gradcheck(monkeypatch):
    monkeypatch.setattr(ops, "_projection_device", lambda _: True)
    p = torch.tensor(
        [[0.0, 0.0], [0.5, 0.2], [1.0, 0.25], [1.55, 0.35], [2.0, 0.15]],
        dtype=D,
        requires_grad=True,
    )
    w = torch.tensor([1.0, 1.25, 0.8, 1.3, 1.1], dtype=D, requires_grad=True)
    x = torch.tensor([[0.23, 0.5], [1.45, 0.68]], dtype=D, requires_grad=True)

    def fn(t, c, r):
        return ops.project_curve(
            t, c, [0.0, 0.0, 0.0, 0.375, 0.375, 1.0, 1.0, 1.0], 2, r
        )

    with patch.object(
        ops, "_host_project_curve_forward", side_effect=AssertionError("bridge")
    ):
        assert torch.autograd.gradcheck(fn, (x, p, w), atol=2e-7, rtol=2e-6)


@pytest.mark.parametrize(
    "case",
    [
        "multi",
        "local",
        "singular",
        "contact",
        "short",
        "weak",
        "kink",
        "empty",
        "bad",
        "invalid_iter",
        "bad_init",
    ],
)
def test_delegated_projection(monkeypatch, case):
    p = torch.tensor(
        [[-1.0, 1.0], [0.0, -1.0], [1.0, 1.0]], dtype=D, requires_grad=True
    )
    x = torch.tensor([[0.0, 1.0]], dtype=D, requires_grad=True)
    w = torch.ones(3, dtype=D, requires_grad=True)
    opts = {}
    k = [0.0] * 3 + [1.0] * 3
    degree = 2
    if case == "local":
        x = x + 0.05
        opts["init_u"] = [0.1]
    elif case == "singular":
        p = p * 0
    elif case == "contact":
        x = x * 0
    elif case == "weak":
        x = torch.tensor([[-2.0, 0.5]], dtype=D, requires_grad=True)
    elif case == "short":
        opts.update(init_u=[0.93], max_iter=1)
    elif case == "kink":
        k = [0.0, 0.0, 0.5, 1.0, 1.0]
        degree = 1
        x = -2 * x
    elif case == "empty":
        x = x[:0]
    elif case == "bad":
        w = w * 0
    elif case == "invalid_iter":
        opts["max_iter"] = 0
    elif case == "bad_init":
        opts["init_u"] = [np.nan]

    def run():
        return ops.project_curve(x, p, k, degree, w, **opts)

    if case in ("bad", "invalid_iter", "bad_init"):
        with pytest.raises(Exception) as exc:
            run()
        monkeypatch.setattr(ops, "_projection_device", lambda _: True)
        with pytest.raises(type(exc.value)) as got:
            run()
        assert str(got.value) == str(exc.value)
    else:
        expected = run()
        monkeypatch.setattr(ops, "_projection_device", lambda _: True)
        with patch.object(
            ops, "_host_project_curve_forward", wraps=ops._host_project_curve_forward
        ) as bridge:
            result = run()
            assert bridge.call_count == 1
        for actual, ref in zip(result, expected, strict=True):
            torch.testing.assert_close(actual, ref, atol=0.0, rtol=0.0)


def test_invalid_backward_and_higher_order(monkeypatch):
    monkeypatch.setattr(ops, "_projection_device", lambda _: True)
    x = torch.tensor([[0.25, 0.5]], dtype=D, requires_grad=True)
    p = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=D)
    d = ops.project_curve_distance(x, p, K, 1)
    with pytest.raises(NotImplementedError):
        torch.autograd.grad(d.sum(), x, create_graph=True)
    with pytest.raises(Exception, match="non-finite"):
        torch.autograd.grad(d, x, torch.full_like(d, float("nan")))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_strict_endpoint_and_seeded_native_search(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "cpu":
        monkeypatch.setattr(ops, "_projection_device", lambda _: True)
    x = torch.tensor(
        [[-1.0, -0.2], [3.0, -0.2]], device=device, dtype=D, requires_grad=True
    )
    p = torch.tensor(
        [[0.0, 0.0], [1.0, 1.5], [2.0, 0.0]], device=device, dtype=D, requires_grad=True
    )
    w = torch.tensor([1.0, 2.0, 1.0], device=device, dtype=D, requires_grad=True)
    k = [0.0] * 3 + [1.0] * 3
    with patch.object(
        ops, "_host_project_curve_forward", wraps=ops._host_project_curve_forward
    ) as host:
        # With explicit starts both endpoints can be reached on the last step.
        u, y, _ = ops.project_curve(x, p, k, 2, w, init_u=[0.2, 0.8], max_iter=1)
        assert host.call_count == 1
        torch.testing.assert_close(u, x.new_tensor([0.0, 1.0]))
        torch.testing.assert_close(y, p[::2])
        # Default iteration count does not make a seeded local solve global.
        t = x.new_tensor([[1.3240211727988835, 0.09164985803938008]])
        local = ops.project_curve(t, p, k, 2, w, init_u=[0.291])[0]
        assert host.call_count == 2
        torch.testing.assert_close(
            local, x.new_tensor([0.2939359898868938]), atol=1e-8, rtol=0.0
        )
        # Strict activity on a regular line fixes the endpoint independently of weights.
        u, y, d = ops.project_curve(x, p[::2], K, 1, w[::2], squared_dist=True)
        assert host.call_count == 2
        gx, gp, gw = torch.autograd.grad(u.sum() + y.sum() + d.sum(), (x, p, w))
        expected = 2 * (x - p[::2])
        torch.testing.assert_close(gx, expected)
        torch.testing.assert_close(gp[::2], 1 - expected)
        torch.testing.assert_close(gw, torch.zeros_like(w))
