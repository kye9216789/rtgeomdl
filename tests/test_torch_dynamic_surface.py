"""Changing surface samples against independent dense SciPy polynomial rows."""

import numpy as np
import pytest
from scipy.interpolate import BSpline

torch = pytest.importorskip("torch")
from rtgeomdl.torch._dynamic_surface import _try_surface


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def _leaf(x):
    return torch.stack((x, x), -1)[..., 0].requires_grad_()


def _basis(x, k, degree):
    spline = BSpline(k, np.eye(len(k)-degree-1), degree)
    z = x.detach().cpu().double().numpy()
    # Local affine extension supplies the exact first derivative for AD.
    row = torch.as_tensor(spline(z), device=x.device)
    slope = torch.as_tensor(spline(z, nu=1), device=x.device)
    return row + (x.double() - x.detach().double())[:, None] * slope


@pytest.mark.parametrize("layout", ["poly", "shared", "cross", "weights"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("grid", [False, True])
def test_changing_surface(device, layout, dtype, grid):
    ku = np.array([0.]*3 + [.5, .5] + [1.]*3)
    kv = np.array([0.]*4 + [.25] + [1.]*4)
    u = _leaf(torch.tensor([0., .125, .5, 1.], device=device, dtype=dtype))
    v = _leaf(u.new_tensor([1., .5, .25, 0.]))
    if grid:
        v = v[:-1].detach().requires_grad_()
    p = _leaf(torch.arange(100, device=device, dtype=dtype).sin().view(2, 1, 5, 5, 2))
    w = _leaf(torch.arange(75, device=device, dtype=torch.double).cos().view(1, 3, 5, 5) + 2)
    if layout == "poly":
        w = None
    elif layout == "shared":
        w = w[0, 0].detach().requires_grad_()
    elif layout == "weights":
        p = p[0, 0].detach().requires_grad_()
    inputs = (u, v, p) if w is None else (u, v, p, w)
    for _ in range(2):
        a, b = _basis(u, ku, 2), _basis(v, kv, 3)
        h = (a[:, None, :, None] * b[None, :, None, :] if grid
             else a[:, :, None] * b[:, None, :])
        if grid:
            h = h.flatten(0, 1)
        if w is not None:
            h = h * w[..., None, :, :]
            h = h / h.sum((-1, -2), keepdim=True)
        ref = (h[..., None] * p.double()[..., None, :, :, :]).sum((-2, -3))
        if grid:
            ref = ref.unflatten(-2, (u.numel(), v.numel()))
        y = _try_surface(u, v, p, w, ku, kv, 2, 3, grid=grid)
        assert y.dtype == (dtype if w is None else torch.double)
        seed = torch.arange(y.numel(), device=device, dtype=y.dtype).cos().view(y.shape)
        seed = torch.stack((seed, seed), -1)[..., 0]
        expected = torch.autograd.grad(ref, inputs, seed.double())
        torch.testing.assert_close(y, ref.to(y.dtype), atol=2e-12, rtol=2e-12)
        with torch.no_grad():
            u[1] += .0625
            v[1] -= .125
            p.add_(.125)
            if w is not None:
                w.add_(.25)
        for actual, target in zip(torch.autograd.grad(y, inputs, seed), expected):
            tol = 2e-5 if target.dtype == torch.float32 else 2e-12
            torch.testing.assert_close(actual, target, atol=tol, rtol=tol)


def test_paired_surface_edges(device):
    k = np.array([0., 0., 1., 1.])
    u = torch.tensor([.5], device=device, requires_grad=True)
    p = _leaf(u.new_zeros((2, 2, 1)))
    w = _leaf(u.new_ones((2, 2)))
    for x, y, net, weights in [(u[:0], u[:0], p, w), (u, u.clone(), p[None][:0], w)]:
        z = _try_surface(x, y, net, weights, k, k, 1, 1)
        assert z.numel() == 0
        for g in torch.autograd.grad(z.sum(), (x, y, net, weights)):
            assert not g.count_nonzero()
    for bad in (u[:0], u + 1., u * float("inf")):
        assert _try_surface(u, bad, p, w, k, k, 1, 1) is None
    assert _try_surface(u, u, p, -w, k, k, 1, 1) is None


@pytest.mark.parametrize("grid", [False, True])
def test_surface_full_break_and_endpoint_snap(device, grid):
    k = np.array([0., 0., .5, .5, 1., 1.])
    eps = torch.finfo(torch.float32).eps
    u = torch.tensor([-2*eps, .5, 1+2*eps], device=device, requires_grad=True, dtype=torch.float32)
    v = u.detach().clone().requires_grad_()
    p = u.new_tensor(np.add.outer([0., 1., 4., 2.], [0., 2., 8., 11.]))[..., None]
    y = _try_surface(u, v, p, None, k, k, 1, 1, grid=grid)
    du, dv = torch.autograd.grad(y.sum(), (u, v))
    factor = 3 if grid else 1
    assert y.flatten()[y.numel()//2].item() == 12.
    torch.testing.assert_close(du, u.new_tensor([2., -4., -4.])*factor)
    torch.testing.assert_close(dv, v.new_tensor([4., 6., 6.])*factor)
    assert _try_surface(u - eps, v, p, None, k, k, 1, 1, grid=grid) is None


@pytest.mark.parametrize("m,n,batch", [(0, 3, 1), (2, 0, 1), (0, 0, 1), (3, 2, 0)])
def test_empty_surface_grid(device, m, n, batch):
    k = np.array([0., 0., 1., 1.])
    u = torch.zeros(m, device=device, requires_grad=True)
    v = torch.ones(n, device=device, requires_grad=True)
    p = _leaf(u.new_zeros((batch, 2, 2, 3)))
    w = _leaf(u.new_ones((2, 2)))
    y = _try_surface(u, v, p, w, k, k, 1, 1, grid=True)
    assert y.shape == (batch, m, n, 3)
    for g in torch.autograd.grad(y.sum(), (u, v, p, w)):
        assert not g.count_nonzero()
    assert _try_surface(u, v, p, -w, k, k, 1, 1, grid=True) is None


@pytest.mark.parametrize("grid", [False, True])
def test_public_surface_dispatch(device, grid, monkeypatch):
    from rtgeomdl.torch import ops_eval

    native = ops_eval._EvalSurfaceGridFn if grid else ops_eval._EvalSurfaceFn
    fn = ops_eval.eval_surface_grid if grid else ops_eval.eval_surface
    calls = []
    original = native.apply

    def bridge(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(native, "apply", bridge)
    k = np.array([0., 0., 1., 1.])
    p = torch.arange(4, device=device, dtype=torch.double).reshape(2, 2, 1)
    u = p.new_tensor([.25, .75], requires_grad=True)
    v = p.new_tensor([.5, .125], requires_grad=True)
    y = fn(u, v, p, k, k, 1, 1)
    ref = 2*u[:, None] + v if grid else 2*u + v
    torch.testing.assert_close(y[..., 0], ref)
    assert len(calls) == int(device == "cpu")
    with pytest.raises(NotImplementedError, match="1st-order"):
        torch.autograd.grad(y.sum(), u, create_graph=True)
    calls.clear()
    from rtgeomdl import DomainError

    with pytest.raises(DomainError):
        fn(u, v + 1., p, k, k, 1, 1)
    assert len(calls) == 1


@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("swap", [False, True])
def test_independent_surface_channels(device, grid, swap):
    for h in (1., 2.**-32, 2.**-64):
        k, l = np.array([0., 0., h, h]), np.array([0., 0., 1., 1.])
        u = torch.tensor([h/2], device=device, dtype=torch.double, requires_grad=True)
        v = u.new_tensor([.3], requires_grad=True)
        p = u.new_tensor([[[0., 0.], [0., 1.]], [[h, 0.], [h, 1.]]])
        for ratio in (1., 3., 7.):
            w = u.new_tensor([[1., 1.], [ratio, ratio]])
            args = (v, u, p.transpose(0, 1), w.T, l, k) if swap else (u, v, p, w, k, l)
            y = _try_surface(*args, 1, 1, grid=grid)
            assert y is not None
            # C = (h*R*t/(1+(R-1)*t), v) with t=u/h.
            slope = 4*ratio / (1+ratio)**2
            for left, right in [(1., 0.), (0., 1.), (1., 1.)]:
                seed = u.new_tensor([left, right]).view_as(y)
                gu, gv = torch.autograd.grad(y, (u, v), seed, retain_graph=True)
                torch.testing.assert_close(gu, u.new_tensor([left*slope]), rtol=2e-14, atol=0.)
                torch.testing.assert_close(gv, u.new_tensor([right]), rtol=2e-14, atol=2e-15)


@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("ratio", [None, 1., 2.**32])
def test_surface_midpoint_slope(device, grid, swap, ratio):
    h = 2.**-32
    k, l = np.array([0.]*3 + [h]*3), np.array([0., 0., 1., 1.])
    u = torch.tensor([h/2], device=device, dtype=torch.double, requires_grad=True)
    v = u.new_tensor([0., .5], requires_grad=True)
    if not grid:
        u = u.expand(2)
    for direction in (1, -1):
        p = u.new_tensor([0., 2.**32, h][::direction])[:, None, None].expand(3, 2, 1)
        w = None if ratio is None else u.new_tensor([1., ratio, 1.])[:, None].expand(3, 2)
        args = (u, v, p, w, k, l, 2, 1)
        if swap:
            args = (v, u, p.transpose(0, 1), None if w is None else w.T, l, k, 1, 2)
        y = _try_surface(*args, grid=grid)
        assert y is not None
        du, dv = torch.autograd.grad(y.sum(), (u, v))
        slope = direction * 2 / (1 + (ratio or 1.))
        torch.testing.assert_close(du, torch.full_like(u, slope * (2 if grid else 1)),
                                   rtol=2e-15, atol=0.)
        torch.testing.assert_close(dv, torch.zeros_like(v), atol=0., rtol=0.)


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_dominant_grid_weight(device, swap, reverse):
    # Exact midpoint partials rounded once, even when C rounds to D.
    h, d = 2.**-30, 2.**32
    k, l = np.array([0., 0., h, h]), np.array([0., 0., 1., 1.])
    u = torch.tensor([h/2], device=device, dtype=torch.double, requires_grad=True)
    v = u.new_tensor([0.], requires_grad=True)
    step = -1 if reverse else 1
    p = _leaf(u.new_tensor([0., d][::step])[:, None, None].expand(2, 2, 1))
    w = _leaf(u.new_tensor([2.**-32, 2.**32][::step])[:, None].expand(2, 2))
    args = (v, u, p.transpose(0, 1), w.T, l, k) if swap else (u, v, p, w, k, l)
    y = _try_surface(*args, 1, 1, grid=True)
    assert y is not None and y.shape == (1, 1, 1)
    for q in (1., -1., 2.**64, -2.**64):
        grads = torch.autograd.grad(y, (u, v, p, w), torch.full_like(y, q), retain_graph=True)
        for actual, ref in zip(grads, ([step*q], [0.], [[[q*2.**-64], [0.]], [[q], [0.]]][::step],
                                       [[-q, 0.], [q*2.**-64, 0.]][::step])):
            torch.testing.assert_close(actual, u.new_tensor(ref), rtol=0., atol=0.)


def test_contrast_grid_tile_boundary(device):
    k = np.array([0., 0., 1., 1.])
    u = torch.full((65,), .5, device=device, dtype=torch.double, requires_grad=True)
    v = torch.linspace(0., 1., 65, device=device, dtype=torch.double, requires_grad=True)
    p = u.new_tensor([0., 1.])[:, None, None].expand(2, 2, 1)
    w = u.new_tensor([2.**-32, 2.**32])[:, None].expand(2, 2)
    y = _try_surface(u, v, p, w, k, k, 1, 1, grid=True)
    assert y.shape == (65, 65, 1)
    du, dv = torch.autograd.grad(y.sum(), (u, v))
    torch.testing.assert_close(du, torch.full_like(u, 65*2.**-62), rtol=0., atol=0.)
    torch.testing.assert_close(dv, torch.zeros_like(v), rtol=0., atol=0.)


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("a,b,d,q,t", [
    (2.**-32, 2.**32, 2.**-64, 2.**990, 0.),
    (2.**-32, 2.**-32, 1., 2.**-1074, .5),
    (8., 24., 4., 2.**1023, .5),
])
def test_grid_seed_exponents(device, swap, a, b, d, q, t):
    from fractions import Fraction

    k, l = np.array([0., 0., 8., 8.]), np.array([0., 0., 1., 1.])
    u = torch.tensor([8*t], device=device, dtype=torch.double, requires_grad=True)
    v = u.new_tensor([0.], requires_grad=True)
    p = _leaf(u.new_tensor([0., d])[:, None, None].expand(2, 2, 1))
    w = _leaf(u.new_tensor([a, b])[:, None].expand(2, 2))
    args = (v, u, p.transpose(0, 1), w.T, l, k) if swap else (u, v, p, w, k, l)
    y = _try_surface(*args, 1, 1, grid=True)
    assert y is not None
    a, b, d, q, t = map(Fraction, (a, b, d, q, t))
    den = a*(1-t) + b*t
    for sign in (-1, 1):
        g = sign*q
        actual = torch.autograd.grad(y, (u, v, p, w), torch.full_like(y, float(g)), retain_graph=True)
        z = g*t*(1-t)*d/den**2
        ref = [g*a*b*d/(8*den**2), 0, g*a*(1-t)/den, 0, g*b*t/den, 0, -b*z, 0, a*z, 0]
        got = torch.cat([x.flatten() for x in actual])
        torch.testing.assert_close(got, u.new_tensor(list(map(float, ref))), atol=0., rtol=0.)


def test_grid_seed_bands_share_controls(device):
    # A huge endpoint seed gives zero weight VJP. It must not flush the
    # separate midpoint contribution to the same control weights.
    k = np.array([0., 0., 1., 1.])
    u = torch.tensor([0., .5], device=device, dtype=torch.double)
    v = u[:1]
    p = u.new_tensor([0., 1.])[:, None, None].expand(2, 2, 1)
    w = u.new_full((2, 2), 2.**-32, requires_grad=True)
    y = _try_surface(u, v, p, w, k, k, 1, 1, grid=True)
    seed = u.new_tensor([2.**1023, 2.**-1074]).view_as(y)
    dw, = torch.autograd.grad(y, w, seed)
    ref = u.new_tensor([[-2.**-1044, 0.], [2.**-1044, 0.]])
    torch.testing.assert_close(dw, ref, atol=0., rtol=0.)


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_grid_quotient_conditioning(device, swap, reverse):
    from fractions import Fraction

    h = 2.**-30
    k, l = np.array([0., 0., h, h]), np.array([0., 0., 1., 1.])
    step = -1 if reverse else 1
    v = torch.tensor([0.], device=device, dtype=torch.double, requires_grad=True)
    # Differentiate C = D*b*t / (a*(1-t) + b*t) at the rounded inputs.
    for e in (48, 49, 50, 51, 52, 53, 26, 27):
        a, b, d = 2.**(32-e), 2.**32, h*2.**e
        p = _leaf(v.new_tensor([0., d][::step])[:, None, None].expand(2, 2, 1))
        w = _leaf(v.new_tensor([a, b][::step])[:, None].expand(2, 2))
        for t in (.125, .5, np.nextafter(.875, 0.), .875, np.nextafter(.875, 1.), .9375):
            u = v.new_tensor([h*(1-t if reverse else t)], requires_grad=True)
            args = (v, u, p.transpose(0, 1), w.T, l, k) if swap else (u, v, p, w, k, l)
            y = _try_surface(*args, 1, 1, grid=True)
            assert y is not None
            du, dv, dp, dw = torch.autograd.grad(y.sum(), (u, v, p, w))
            x = Fraction(float(t))
            A, B, D, H = map(Fraction, (a, b, d, h))
            den = (1-x)*A + x*B
            z = x*(1-x)*D/den**2
            ref = [x*B*D/den, step*A*B*D/H/den**2, 0]
            for pair in ([(1-x)*A/den, x*B/den], [-B*z, A*z]):
                for value in pair[::step]:
                    ref.extend([value, 0])
            got = torch.cat([g.flatten() for g in (y, du, dv, dp, dw)])
            torch.testing.assert_close(got, v.new_tensor(list(map(float, ref))), atol=0., rtol=2e-15)


def test_grid_contrast_dispatch(device, monkeypatch):
    from rtgeomdl.torch import _dynamic_surface as surface

    calls = []
    tiled = surface._contrast_grid

    def observe(*args):
        calls.append(True)
        return tiled(*args)

    monkeypatch.setattr(surface, "_contrast_grid", observe)
    k = np.array([0., 0., 1., 1.])
    u = torch.tensor([.125, .875], device=device, dtype=torch.double, requires_grad=True)
    p = u.new_tensor([0., 1.])[:, None, None].expand(2, 2, 1)
    boundary = 2.**-26
    for low in (1., .5, np.nextafter(boundary, 1.), boundary, np.nextafter(boundary, 0.)):
        calls.clear()
        w = u.new_tensor([low, 1.])[:, None].expand(2, 2)
        y = _try_surface(u, u, p, w, k, k, 1, 1, grid=True)
        assert y is not None
        assert len(calls) == int(low <= boundary)
        den = (1-u)*low + u
        torch.testing.assert_close(y[..., 0], (u/den)[:, None].expand(2, 2),
                                   atol=0., rtol=2e-15)


@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("swap", [False, True])
def test_constant_channel_on_regular_patch(device, grid, swap):
    h = 2.**-64
    k, l = np.array([0., 0., h, h]), np.array([0., 0., 1., 1.])
    u = torch.tensor([h/2], device=device, dtype=torch.double, requires_grad=True)
    v = u.new_tensor([.3], requires_grad=True)
    for c in (.3, -.3):
        p = _leaf(u.new_tensor([[[0., c, 0.], [0., c, 1.]], [[h, c, 0.], [h, c, 1.]]]))
        for ratio in (3., 7., 13.):
            w = _leaf(u.new_tensor([[1., 1.], [1., ratio]]))
            args = (v, u, p.transpose(0, 1), w.T, l, k) if swap else (u, v, p, w, k, l)
            y = _try_surface(*args, 1, 1, grid=grid)
            assert y is not None
            gu, gv, gw = torch.autograd.grad(y[..., 1].sum(), (u, v, w), retain_graph=True)
            for g in (gu, gv, gw):
                torch.testing.assert_close(g, torch.zeros_like(g), atol=0., rtol=0.)
            # Nonconstant channels still span the tangent plane.
            a = 1 + .3*(ratio-1)
            du, = torch.autograd.grad(y[..., :2].sum(), u)
            torch.testing.assert_close(du, u.new_tensor([4*a/(1+a)**2]), rtol=2e-15, atol=0.)


def test_grid_inactive_sibling_constant_channel(device):
    h = 2.**-64
    k, l = np.array([0., 0., h, h]), np.array([0., 0., 1., 1.])
    p = torch.tensor([[[0., .3], [0., .3]], [[h, .3], [h, .3]]], device=device, dtype=torch.double)
    for m, n in [(1, 1), (63, 65), (64, 64), (65, 64)]:
        u = p.new_full((m,), h/2, requires_grad=True)
        v = p.new_full((n,), .3, requires_grad=True)
        for low, high in ((1., 1.), (2.**-32, 1.), (2.**-32, 2.**32)):
            w = _leaf(p.new_tensor([[[1., 1.], [1., 3.]], [[low, 1.], [1., high]]]))
            y = _try_surface(u, v, p, w, k, l, 1, 1, grid=True)
            assert y is not None
            for g in torch.autograd.grad(y[0, -1, -1, 1], (u, v, w)):
                torch.testing.assert_close(g, torch.zeros_like(g), atol=0., rtol=0.)


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("grid", [False, True])
def test_repeated_cubic_control_strips(device, swap, grid):
    k, l = np.array([0.]*4 + [1.]*4), np.array([0., 0., 1., 1.])
    for step in (1, -1):
        x = 0. if step == 1 else 1.
        u = torch.tensor([x], device=device, dtype=torch.double, requires_grad=True)
        v = u.new_tensor([0., .125, .3, .5], requires_grad=True)
        if not grid:
            u = u.expand_as(v)
        p = u.new_tensor(([[1.2, 1.7]]*3 + [[0., 0.]])[::step])[..., None]
        w = u.new_tensor(([[1., 1.]] + [[2.**32]*2]*3)[::step])
        args = (v, u, p.transpose(0, 1), w.T, l, k, 1, 3) if swap else (u, v, p, w, k, l, 3, 1)
        y = _try_surface(*args, grid=grid)
        assert y is not None
        du, dv = torch.autograd.grad(y.sum(), (u, v))
        torch.testing.assert_close(du, torch.zeros_like(u), atol=0., rtol=0.)
        torch.testing.assert_close(dv, torch.full_like(v, .5), atol=0., rtol=2e-15)


@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("swap", [False, True])
def test_tiny_surface_weight_partials(device, grid, swap):
    from fractions import Fraction

    k = np.array([0., 0., 1., 1.])
    x = 2.**-100
    for b in (np.nextafter(2.**26, 0.), 2.**26, np.nextafter(2.**26, np.inf), 2.**27):
        for d, t in [(2.**-980, x), (2.**-981, np.nextafter(x, 0.)),
                     (2.**-979, np.nextafter(x, np.inf)), (2.**-988, 2.**-140)]:
            u = torch.tensor([t], dtype=torch.double, device=device, requires_grad=True)
            v = u.new_zeros(1, requires_grad=True)
            p = _leaf(u.new_tensor([0., d])[:, None, None].expand(2, 2, 1))
            w = _leaf(u.new_tensor([1., b])[:, None].expand(2, 2))
            args = (v, u, p.transpose(0, 1), w.T) if swap else (u, v, p, w)
            y = _try_surface(*args, k, k, 1, 1, grid=grid)
            assert y is not None
            T, B, D = map(Fraction, (float(t), float(b), d))
            z = 1 - T + B*T
            for q in (2.**1023, -2.**1023):
                grads = torch.autograd.grad(y, (u, v, p, w), torch.full_like(y, q), retain_graph=True)
                g = Fraction(q)
                partial = g*D*T*(1-T)/z**2
                ref = [g*D*B/z**2, 0, g*(1-T)/z, 0, g*B*T/z, 0, -B*partial, 0, partial, 0]
                got = torch.cat([a.flatten() for a in grads])
                torch.testing.assert_close(got, u.new_tensor(list(map(float, ref))), rtol=2e-15, atol=0.)


@pytest.mark.parametrize("grid", [False, True])
def test_tiny_surface_mixed_seeds(device, grid):
    k = np.array([0., 0., 1., 1.])
    u = torch.tensor([2.**-100, .5], device=device, dtype=torch.double)
    v = u.new_zeros(1 if grid else 2)
    p = u.new_tensor([[0., 0.], [2.**-980, 1.]])[:, None, :].expand(2, 2, 2)
    w = u.new_full((2, 2), 2.**-32, requires_grad=True)
    y = _try_surface(u, v, p, w, k, k, 1, 1, grid=grid)
    assert y is not None
    for first, second, ref in [(2.**1023, 0., 2.**-25), (0., -2.**-1074, -2.**-1044),
                               (2.**1023, -2.**-54, -2.**-25)]:
        seed = u.new_tensor([[first, 0.], [0., second]]).view_as(y)
        dw, = torch.autograd.grad(y, w, seed, retain_graph=True)
        torch.testing.assert_close(dw, u.new_tensor([[-ref, 0.], [ref, 0.]]), atol=0., rtol=0.)


@pytest.mark.parametrize("uv", [False, True])
@pytest.mark.parametrize("layout", ["poly", "shared", "per_net", "tiny"])
def test_scattered_chunk_transpose(device, uv, layout, monkeypatch, request):
    import rtgeomdl.torch._dynamic_surface as surface

    k = np.array([0., 0., 1., 1.])
    u = torch.tensor([.25, .5, .75, .5, .5, 1., 0., .5, .25], device=device,
                     dtype=torch.double, requires_grad=uv)
    v = u.detach().flip(0).requires_grad_(uv)
    p = torch.arange(16, device=device, dtype=u.dtype).reshape(2, 2, 2, 2)
    if layout == "tiny":
        p[..., 0] *= 2.**-980
    p.requires_grad_()
    w = None
    if layout != "poly":
        w = u.new_tensor([[1., 2.], [4., 8.]]) * 2.**-32
        if layout == "per_net":
            w = torch.stack((w, w.T))
        w.requires_grad_()
    inputs = tuple(x for x in (u, v, p, w) if x is not None and x.requires_grad)
    seed = u.new_tensor([1., 0., 0., 2.**40, -2.**40, 0., 0., 0., -1.])

    def run():
        y = _try_surface(u, v, p, w, k, k, 1, 1)
        assert y is not None
        return (y, *torch.autograd.grad(y, inputs, seed[:, None].expand_as(y)))

    # Repeated CUDA index additions can otherwise use unordered atomics.
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    request.addfinalizer(lambda: torch.use_deterministic_algorithms(deterministic, warn_only=warn))
    torch.use_deterministic_algorithms(True)
    expected = run()
    lengths = []
    validations = []
    axis, domain = surface._axis, surface._in_domain

    def observe(plan, x, grad):
        lengths.append(x.numel())
        return axis(plan, x, grad)

    def check(x, plan):
        validations.append(x.numel())
        return domain(x, plan)

    monkeypatch.setattr(surface, "_SCATTERED_CHUNK", 4, raising=False)
    monkeypatch.setattr(surface, "_axis", observe)
    monkeypatch.setattr(surface, "_in_domain", check)
    actual = run()
    assert validations == [9, 9]
    assert lengths == [4, 4, 4, 4, 1, 1]
    for got, ref in zip(actual, expected):
        torch.testing.assert_close(got, ref, rtol=0., atol=0.)


def test_scattered_chunk_boundary(device, monkeypatch):
    import rtgeomdl.torch._dynamic_surface as surface

    k = np.array([0., 0., 1., 1.])
    x = torch.linspace(0., 1., 32769, dtype=torch.double, device=device, requires_grad=True)
    v = x.detach().flip(0)
    p = x.new_tensor([[0., 2.], [1., 3.]])[..., None]
    lengths = []
    axis = surface._axis

    def observe(plan, samples, grad):
        lengths.append(samples.numel())
        return axis(plan, samples, grad)

    monkeypatch.setattr(surface, "_axis", observe)
    for n, sizes in [(32768, [32768, 32768]), (32769, [32768, 32768, 1, 1])]:
        lengths.clear()
        u = x[:n]
        y = _try_surface(u, v[:n], p, None, k, k, 1, 1)
        assert lengths == sizes
        torch.testing.assert_close(y[:, 0], u + 2*v[:n], rtol=0., atol=0.)
        du, = torch.autograd.grad(y.sum(), u)
        torch.testing.assert_close(du, torch.ones_like(u), rtol=0., atol=0.)


@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("swap", [False, True])
def test_subnormal_surface_basis_weight_partial(device, grid, swap):
    h = 2.**32
    k = np.array([0., 0., h, h])
    l = np.array([0., 0., 1., 1.])
    for n in (1, 4096):
        u = torch.full((n,), 2.**-1011, device=device, dtype=torch.double, requires_grad=True)
        v = u.new_zeros(1 if grid else n, requires_grad=True)
        w = u.new_full((2, 2), h, requires_grad=True)
        for d in (0., np.nextafter(2.**-511, np.inf), 2.**-511, np.nextafter(2.**-511, 0.), 2.**-980):
            p = u.new_tensor([[0., h], [d, d]])[:, :, None, None].expand(2, 2, 2, 1)
            p.requires_grad_(n == 1)
            args = (v, u, p.transpose(-3, -2), w.T, l, k) if swap else (u, v, p, w, k, l)
            y = _try_surface(*args, 1, 1, grid=grid)
            assert y is not None
            for q in (2.**1023, -2.**1023):
                inputs = (u, v, w, p) if n == 1 else (u, v, w)
                du, dv, dw, *dp = torch.autograd.grad(y[0].sum(), inputs, u.new_tensor(q),
                                                       retain_graph=True)
                if dp:
                    ref = torch.zeros_like(p)
                    ref[0, 0, 0] = q
                    ref[0, 1, 0] = q * 2.**-1043
                    torch.testing.assert_close(dp[0], ref, rtol=0., atol=0.)
                # t=2^-1043. The correction q*t*t is below rounding.
                slope = q * 2.**-1043 * n
                torch.testing.assert_close(du, torch.full_like(u, q), rtol=0., atol=0.)
                torch.testing.assert_close(dv, torch.zeros_like(v), rtol=0., atol=0.)
                torch.testing.assert_close(dw, u.new_tensor([[-slope, 0.], [slope, 0.]]),
                                           rtol=0., atol=0.)
