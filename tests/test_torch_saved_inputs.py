"""Forward-time values must determine the NumPy bridge pullbacks."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ops = pytest.importorskip("rtgeomdl.torch")
D = torch.float64
K = [0., 0., 1., 1.]


def test_linear_curve_forward_parameter_survives_fill():
    u = torch.tensor([.25], dtype=D)
    p = torch.tensor([[0., 0.], [1., 2.]], dtype=D, requires_grad=True)
    out = ops.eval_curve(u, p, K, 1)
    u.fill_(.75)
    out.sum().backward()
    np.testing.assert_array_equal(p.grad.numpy(), [[.75, .75], [.25, .25]])


@pytest.mark.parametrize("mode", ["unchanged", "clone", "view", "strided", "numpy"])
def test_parameter_storage_and_endpoints(mode):
    base = np.array([0., .25, 1.])
    u = torch.from_numpy(base)
    if mode == "clone":
        u = u.clone()
    elif mode == "view":
        u = u.view(-1)
    elif mode == "strided":
        u = torch.stack([u, u], dim=1)[:, 0]
    p = torch.tensor([[0.], [4.]], dtype=D, requires_grad=True)
    out = ops.eval_curve(u, p, K, 1)
    if mode in ("clone", "numpy"):
        base.fill(.75)
    elif mode in ("view", "strided"):
        u._base.fill_(.75)
    out.sum().backward()
    np.testing.assert_array_equal(p.grad.numpy(), [[1.75], [1.25]])


def _check_pullback(out, expected, inputs, refs, mutate):
    # A nonuniform seed exposes axis swaps and accidental batch reductions.
    seed = torch.arange(1, out.numel() + 1, dtype=D).reshape_as(out) / 8
    torch.testing.assert_close(out, expected, atol=2e-14, rtol=2e-14)
    reference = torch.autograd.grad(expected, refs, seed)
    with torch.no_grad():
        mutate()
    for actual, ref in zip(torch.autograd.grad(out, inputs, seed), reference, strict=True):
        # Well-conditioned, degree-one rational quotients, weights in [1, 3].
        torch.testing.assert_close(actual, ref, atol=2e-13, rtol=2e-13)


@pytest.mark.parametrize("ders", [False, True])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("change", ["none", "u", "p", "w", "knots"])
def test_batched_rational_line(ders, shared, change):
    u = torch.tensor([.25, .625], dtype=D, requires_grad=True)
    p = torch.tensor([[[0., 1.], [3., 2.]], [[2., 3.], [5., 1.]]], dtype=D, requires_grad=True)
    w = torch.tensor([1., 2.] if shared else [[1., 2.], [3., 1.]], dtype=D, requires_grad=True)
    knots = np.array(K)
    inputs = u, p, w
    refs = [x.detach().clone().requires_grad_() for x in inputs]
    t, c, a = refs
    left, right = a[..., 0, None], a[..., 1, None]
    den = (1 - t) * left + t * right
    delta = c[:, 1:2] - c[:, :1]
    y = c[:, :1] + (t * right / den)[..., None] * delta
    if ders:
        dy = (left * right / den.square())[..., None] * delta
        y = torch.stack((y, dy), dim=-2)
    evaluate = ops.eval_curve_ders if ders else ops.eval_curve
    out = evaluate(u, p, knots, 1, weights=w)

    def mutate():
        if change == "knots":
            knots[2:] = 2.
        elif change != "none":
            {"u": u, "p": p, "w": w}[change].fill_(.75)

    _check_pullback(out, y, inputs, refs, mutate)


@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("batch", [False, True])
def test_bilinear_surface_snapshot(grid, batch):
    u = torch.tensor([.25, .625], dtype=D, requires_grad=True)
    v = torch.tensor([.125, .75], dtype=D, requires_grad=True)
    p = torch.arange(16 if batch else 8, dtype=D).reshape(-1, 2, 2, 2)
    p = (p if batch else p[0]).requires_grad_()
    w = torch.tensor([[1., 2.], [3., 1.]], dtype=D, requires_grad=True)
    inputs = u, v, p, w
    refs = [x.detach().clone().requires_grad_() for x in inputs]
    s, t, c, a = refs
    if grid:
        s, t = torch.meshgrid(s, t, indexing="ij")
    basis = torch.stack(((1-s)*(1-t), (1-s)*t, s*(1-t), s*t), dim=-1)
    coeff = basis * a.flatten()
    y = torch.einsum("...i,bid->b...d", coeff / coeff.sum(-1, keepdim=True), c.reshape(-1, 4, 2))
    ku, kv = np.array(K), np.array(K)
    out = (ops.eval_surface_grid if grid else ops.eval_surface)(u, v, p, ku, kv, 1, 1, w)

    def mutate():
        for tensor in inputs:
            tensor.detach().numpy().fill(.5)
        ku[2:] = kv[2:] = 2.

    _check_pullback(out, y if batch else y[0], inputs, refs, mutate)


@pytest.mark.parametrize("surface", [False, True])
@pytest.mark.parametrize("distance_only", [False, True])
@pytest.mark.parametrize("mutation", ["tensor", "numpy"])
def test_project_snapshot_and_unused_outputs(surface, distance_only, mutation):
    # The closest point is interior to the unit segment or square.
    if surface:
        p = torch.tensor([[[0., 0., 0.], [0., 1., 0.]], [[1., 0., 0.], [1., 1., 0.]]], dtype=D)
        args = p, K, K, 1, 1
        project, distance = ops.project_surface, ops.project_surface_distance
        q = torch.tensor([[.25, .625, .5]], dtype=D, requires_grad=True)
    else:
        p = torch.tensor([[0., 0.], [1., 0.]], dtype=D)
        args = p, K, 1
        project, distance = ops.project_curve, ops.project_curve_distance
        q = torch.tensor([[.25, .5]], dtype=D, requires_grad=True)
    p.requires_grad_()
    if distance_only:
        loss = distance(q, *args, squared=True).sum()
    else:
        loss = project(q, *args, squared_dist=True)[-1].sum()
    if mutation == "numpy":
        q.detach().numpy().fill(.875)
    else:
        with torch.no_grad():
            q.fill_(.875)
    loss.backward()
    expected = torch.zeros_like(q)
    expected[:, -1] = 1.
    torch.testing.assert_close(q.grad, expected, atol=1e-14, rtol=0)
    basis = torch.tensor([.75, .25], dtype=D)
    if surface:
        basis = basis[:, None] * torch.tensor([.375, .625], dtype=D)
    torch.testing.assert_close(p.grad, -basis[..., None]*expected, atol=1e-14, rtol=0)


@pytest.mark.parametrize("surface", [False, True])
def test_batched_projection_returned_parameters_are_isolated(surface):
    p = torch.tensor([[0., 0., 0.], [1., 0., 0.]], dtype=D)
    if surface:
        p = torch.stack((p, p + torch.tensor([0., 1., 0.])), dim=1)
    p = torch.stack((p, p))
    q = torch.tensor([[.25, .625 if surface else 0., .5]], dtype=D, requires_grad=True)
    if surface:
        *params, _, dist = ops.project_surface(q, p, K, K, 1, 1, squared_dist=True)
    else:
        *params, _, dist = ops.project_curve(q, p, K, 1, squared_dist=True)
    for param in params:
        param.detach().numpy().fill(.75)
    dist.sum().backward()
    torch.testing.assert_close(q.grad, torch.tensor([[0., 0., 2.]], dtype=D), atol=1e-14, rtol=0)


@pytest.mark.parametrize("surface", [False, True])
def test_auto_fit_snapshot(surface):
    t = torch.linspace(0., 1., 5, dtype=D)
    if surface:
        u, v = torch.meshgrid(t, t, indexing="ij")
        x = torch.stack((u, v, u.square() + v.square()), dim=-1)
        fit = lambda z: ops.fit_surface_lsq(z, 2, 2, 4, 4)[0]
    else:
        x = torch.stack((t, t.square()), dim=-1)
        fit = lambda z: ops.fit_curve_lsq(z, 2, 4)[0]
    direction = torch.arange(x.numel(), dtype=D).cos().reshape_as(x)
    # Smooth nondegenerate chord lengths. Central difference of the public forward.
    h = 2.**-17
    fd = (fit(x + h*direction).square().sum() - fit(x - h*direction).square().sum()) / (2*h)
    x.requires_grad_()
    loss = fit(x).square().sum()
    x.detach().numpy()[1] *= 1.5
    loss.backward()
    torch.testing.assert_close((x.grad * direction).sum(), fd, atol=2e-8, rtol=2e-8)
