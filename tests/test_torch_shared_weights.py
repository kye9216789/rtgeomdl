import numpy as np
import pytest

torch = pytest.importorskip("torch")
rtt = pytest.importorskip("rtgeomdl.torch")


@pytest.mark.parametrize("surface", [False, True])
def test_shared_rational_channels(surface):
    rng = np.random.default_rng(235)
    shape = (3, 2) if surface else (3,)
    p = torch.tensor(rng.normal(size=(2, 3, *shape, 2)), requires_grad=True)
    w = torch.tensor(rng.uniform(0.7, 1.3, (1, *shape)), requires_grad=True)
    u = torch.tensor([0.71, 0.12, 0.44], dtype=torch.double, requires_grad=True)
    v = torch.tensor([0.28, 0.55, 0.83], dtype=torch.double, requires_grad=True)
    knots = np.repeat([0.0, 1.0], 3)

    def evaluate(weights):
        if surface:
            return rtt.eval_surface(u, v, p, knots, [0.0, 0.0, 1.0, 1.0], 2, 1, weights=weights)
        return rtt.eval_curve_ders(u, p, knots, 2, 2, weights=weights)

    def reference(weights):
        # Independent Bernstein basis and quotient rule through second order.
        a = torch.stack(((1 - u) ** 2, 2 * u * (1 - u), u**2), -1)
        if surface:
            a = (a[..., None] * torch.stack((1 - v, v), -1)[:, None, :]).flatten(1)
            q = a * weights.flatten()
            return (q @ p.flatten(2, 3)) / q.sum(-1, True)
        b = torch.stack((2 * u - 2, 2 - 4 * u, 2 * u), -1)
        c = u.new_tensor([[2.0, -4.0, 2.0]])
        A, B, C = (row * weights for row in (a, b, c))
        d, e, f = (row.sum(-1, True) for row in (A, B, C))
        x = (A @ p) / d
        y = (B @ p - e * x) / d
        return torch.stack((x, y, (C @ p - 2 * e * y - f * x) / d), -2)

    args = (p, u, v) if surface else (p, u)
    for _ in range(3):
        independent = w.detach().expand(2, 3, *shape).clone().requires_grad_()
        result = evaluate(w)
        cot = torch.tensor(rng.normal(size=result.shape))
        grads = torch.autograd.grad(result, (*args, w), cot)
        for other, weights in [(evaluate(independent), independent), (reference(w), w)]:
            torch.testing.assert_close(result, other, atol=1e-12, rtol=1e-12)
            expected = torch.autograd.grad(other, (*args, weights), cot)
            for actual, target in zip(grads, expected):
                torch.testing.assert_close(
                    actual, target.sum_to_size(actual.shape), atol=1e-11, rtol=1e-12
                )
        direction = torch.tensor(rng.normal(size=w.shape))
        h = 1e-5
        fd = (reference(w + h * direction) - reference(w - h * direction)) / (2 * h)
        torch.testing.assert_close(
            (fd * cot).sum(), (direction * grads[-1]).sum(), atol=1e-7, rtol=1e-8
        )
        with torch.no_grad():
            w -= 1e-4 * grads[-1]
