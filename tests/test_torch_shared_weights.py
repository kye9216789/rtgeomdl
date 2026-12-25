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


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("outer", [False, True])
def test_shared_surface_sibling_does_not_rescale_tiny_contribution(reverse, outer):
    k = [0.0, 0.0, 1.0, 1.0]
    p = torch.zeros(2, 2, 2, 1, dtype=torch.double)
    p[0] = 1e110
    w = torch.tensor([[1e-30, 1e-30], [1e30, 1e30]], dtype=torch.double)
    if outer:
        p[1, 1, 0] = 1e-190
        w = w.T
        v, expected = 1e-80, 1e-270
    else:
        p[1, 0, 1] = 1e99
        v, expected = 1e-270, 1e-171
    if reverse:
        p = p.flip(0)
    p.requires_grad_()
    w.requires_grad_()
    u = torch.tensor([1e-80], dtype=torch.double, requires_grad=True)
    v = torch.tensor([v], dtype=torch.double, requires_grad=True)
    member = 0 if reverse else 1
    y = rtt.eval_surface(u, v, p, k, k, 1, 1, weights=w)[member]
    alone = rtt.eval_surface(u, v, p[member], k, k, 1, 1, weights=w)
    assert y.item() == pytest.approx(expected, abs=0.0, rel=1e-14)
    args = p, w, u, v
    for batched, single in zip(
        torch.autograd.grad(y.sum(), args), torch.autograd.grad(alone.sum(), args)
    ):
        torch.testing.assert_close(batched, single, atol=0.0, rtol=1e-13)


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_curve_sparse_sibling_uses_member_vjp(reverse, monkeypatch):
    import rtgeomdl.torch.ops_eval as ops

    # A single nonzero control on any axis selects scaled jets for the
    # entire packed field. Enforce isolation without timing assertions.
    def unexpected_packed_vjp(*args):
        pytest.fail("sparse member selected packed derivative VJP")

    monkeypatch.setattr(ops, "curve_eval_ders_vjp", unexpected_packed_vjp)
    p = torch.arange(1, 25, dtype=torch.double).reshape(3, 4, 2)
    p[0, :, 1] = 0
    p[0, 2, 1] = 1
    if reverse:
        p = p.flip(0)
    p.requires_grad_()
    w = torch.tensor([1.0, 1.5, 0.75, 2.0], dtype=torch.double, requires_grad=True)
    u = torch.tensor([0.2, 0.7], dtype=torch.double, requires_grad=True)
    k = [0.0] * 4 + [1.0] * 4
    independent = w.detach().repeat(3, 1).requires_grad_()
    y = rtt.eval_curve_ders(u, p, k, 3, 2, weights=w)
    ref = rtt.eval_curve_ders(u, p, k, 3, 2, weights=independent)
    torch.testing.assert_close(y, ref)
    for a, b in zip(
        torch.autograd.grad(y.sum(), (p, w, u)), torch.autograd.grad(ref.sum(), (p, independent, u))
    ):
        torch.testing.assert_close(a, b.sum_to_size(a.shape), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("surface", [False, True])
@pytest.mark.parametrize("mixed_controls", [False, True])
def test_shared_dense_mixed_exponents_match_independent_weights(surface, mixed_controls):
    # Also exercise a packed forward followed by a member-wise VJP when
    # only the incoming cotangent spans a wide exponent range.
    shape = (2, 2) if surface else (2,)
    rng = np.random.default_rng(565)
    p = torch.tensor(rng.uniform(0.5, 1.5, (3, *shape, 2)))
    scales = torch.tensor([1e150, 1e-150, 1.0], dtype=torch.double)
    if mixed_controls:
        p *= scales.reshape(3, *([1] * (p.ndim - 1)))
    p.requires_grad_()
    w = torch.tensor(rng.uniform(0.7, 1.3, shape), requires_grad=True)
    u = torch.tensor([0.23, 0.71], dtype=torch.double, requires_grad=True)
    v = torch.tensor([0.42, 0.94], dtype=torch.double, requires_grad=True)
    k = [0.0, 0.0, 1.0, 1.0]

    def evaluate(weights):
        if surface:
            return rtt.eval_surface(u, v, p, k, k, 1, 1, weights=weights)
        return rtt.eval_curve_ders(u, p, k, 1, 2, weights=weights)

    independent = w.detach().expand(3, *shape).clone().requires_grad_()
    args = (p, u, v) if surface else (p, u)
    y, ref = evaluate(w), evaluate(independent)
    torch.testing.assert_close(y, ref, atol=0.0, rtol=1e-12)
    g = torch.ones_like(y)
    if not mixed_controls:
        g *= scales.reshape(3, *([1] * (g.ndim - 1)))
    for a, b in zip(
        torch.autograd.grad(y, (*args, w), g), torch.autograd.grad(ref, (*args, independent), g)
    ):
        assert a.isfinite().all()
        torch.testing.assert_close(a, b.sum_to_size(a.shape), atol=0.0, rtol=1e-12)
