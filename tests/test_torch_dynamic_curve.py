"""Dynamic samples and VJPs against independent spline and quotient formulas."""

import math

import numpy as np
import pytest
from scipy.interpolate import BSpline

torch = pytest.importorskip("torch")
from rtgeomdl import DomainError, NurbsError
from rtgeomdl import torch as api
from rtgeomdl.torch import ops_eval
from rtgeomdl.torch._dynamic_basis import _LocalBasis
from rtgeomdl.torch._dynamic_curve import _curve_trusted, _try_curve, prepare_curve_knots


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def _leaf(x):
    return torch.stack((x, x), -1)[..., 0].requires_grad_()


def _compare(y, ref, inputs):
    assert y.dtype == ref.dtype and y.device == ref.device
    seed = torch.arange(y.numel(), device=y.device, dtype=y.dtype).cos().reshape(y.shape)
    actual = torch.autograd.grad(y, inputs, seed)
    expected = torch.autograd.grad(ref, inputs, seed)
    for a, b in zip((y, *actual), (ref, *expected), strict=True):
        torch.testing.assert_close(a, b, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("mode", ["poly", "shared", "broadcast"])
@pytest.mark.parametrize("order", [None, 0, 1])
def test_changing_curve(device, mode, order, monkeypatch):
    k = np.array([0.]*3 + [.25, .5, .5, .5] + [1.]*3)
    plan = _LocalBasis(k, 2, device)
    spline = BSpline(k, np.eye(7), 2)
    p = _leaf(torch.arange(28, device=device, dtype=torch.double).sin().view(2, 1, 7, 2))
    w = None
    if mode != "poly":
        base = torch.arange(21, device=device, dtype=torch.double).view(1, 3, 7)
        w = _leaf(1.5 + (base[0, 0] if mode == "shared" else base).cos())
    if device == "cuda":
        def unexpected(*args):
            pytest.fail("valid dynamic CUDA call fell back to the host")
        monkeypatch.setattr(ops_eval, "_to_f64_numpy", unexpected)
    for points in ([0., .5, 1.], [.13, np.nextafter(.5, 0.), .25], [.93, .125, .7]):
        u = _leaf(p.new_tensor(points))
        # Attach the next SciPy derivative at each selected one-sided span.
        def basis(r):
            b = p.new_tensor(spline(points, nu=r))
            return b + (u-u.detach())[:, None] * p.new_tensor(spline(points, nu=r+1))

        b, d = basis(0), basis(1)
        if w is None:
            value, slope = b @ p, d @ p
        else:
            weighted = w[..., None] * p
            den = b @ w[..., None]
            value = (b @ weighted) / den
            slope = (d @ weighted - value * (d @ w[..., None])) / den
        ref = value if order is None else torch.stack([value, slope][:order+1], -2)
        if device == "cuda":
            y = (api.eval_curve(u, p, k, 2, w) if order is None
                 else api.eval_curve_ders(u, p, k, 2, order, w))
        else:
            y = _try_curve(u, p, w, k, 2, order)
        torch.testing.assert_close(y, _curve_trusted(plan, u, p, w, order))
        _compare(y, ref, (u, p) if w is None else (u, p, w))


def test_rational_above_degree(device):
    k = np.array([0., 0., 1., 1.])
    x = torch.tensor([0., .375, 1.], device=device, dtype=torch.double, requires_grad=True)
    p = _leaf(x.new_tensor([[2.], [5.]]))
    w = _leaf(x.new_tensor([[1., 2.], [2., 1.]]))
    a, b = w[:, :1], w[:, 1:]
    den = a + (b-a)*x
    rows = [(a*(1-x)*p[0] + b*x*p[1])/den]
    for r in range(1, 5):
        rows.append(math.factorial(r)*(p[1]-p[0])*a*b*(a-b)**(r-1)/den**(r+1))
    y = _try_curve(x, p, w, k, 1, 4)
    _compare(y, torch.stack(rows, -1).unsqueeze(-1), (x, p, w))
    assert _try_curve(x, p, w, k, 1, 5) is None
    assert api.eval_curve_ders(x, p, k, 1, 5, w).shape == (2, 3, 6, 1)


@pytest.mark.parametrize("batch,count", [(0, 3), (2, 0), (0, 0)])
def test_empty_curve_and_validation(device, batch, count):
    k = np.array([0., 0., 1., 1.])
    u = torch.zeros(count, device=device, requires_grad=True)
    p = torch.ones(batch, 2, 1, device=device, requires_grad=True)
    w = torch.ones(2, device=device, dtype=torch.double, requires_grad=True)
    y = _try_curve(u, p, w, k, 1, 1)
    assert y.shape == (batch, count, 2, 1) and y.dtype == torch.double
    for g in torch.autograd.grad(y.sum(), (u, p, w)):
        assert not g.count_nonzero()
    with pytest.raises(DomainError):
        api.eval_curve(u.new_tensor([float("inf")]), p, k, 1, w)
    with pytest.raises(NurbsError, match="weight"):
        api.eval_curve(u, p, k, 1, -w)


def test_curve_accumulation_and_snap(device):
    u = torch.full((1024,), .5, dtype=torch.float16, device=device, requires_grad=True)
    p = _leaf(u.new_tensor([[2.], [6.]]))
    k = np.array([0., 0., 1., 1.])
    y = _try_curve(u, p, None, k, 1, None)
    seed = torch.ones_like(y)
    seed[0], seed[-1] = 4096., -4096.
    gp, = torch.autograd.grad(y, p, seed)
    torch.testing.assert_close(gp, torch.full_like(p, 511.), rtol=0., atol=0.)
    x = u.new_tensor([-torch.finfo(u.dtype).eps], requires_grad=True)
    value = api.eval_curve(x, p, k, 1)
    assert value.item() == 2. and torch.autograd.grad(value.sum(), x)[0].item() == 4.
    with pytest.raises(NotImplementedError, match="create_graph"):
        torch.autograd.grad(_try_curve(u, p, None, k, 1, None).sum(), u, create_graph=True)


def test_plan_ownership_and_forward_snapshots(device):
    knots = np.array([0., 0., .5-2.**-28, .5+2.**-28, 1., 1.])
    u = torch.tensor([.5], device=device, dtype=torch.float32, requires_grad=True)
    p = _leaf(u.new_tensor([[0.], [2.], [6.], [8.]]))
    w = _leaf(u.new_ones(4))
    with torch.inference_mode():
        assert _try_curve(u, p, w, knots, 1, None).item() == 4.
    y = _try_curve(u, p, w, knots, 1, None)
    knots[2:4] = .5
    assert _try_curve(u, p, w, knots, 1, None).item() == 6.
    with torch.no_grad():
        u.fill_(.25)
        p.zero_()
        w.fill_(3.)
    gu, gp, gw = torch.autograd.grad(y.sum(), (u, p, w))
    torch.testing.assert_close(gu, u.new_tensor([2.**29]), rtol=0., atol=0.)
    torch.testing.assert_close(gp[:, 0], u.new_tensor([0., .5, .5, 0.]))
    torch.testing.assert_close(gw, u.new_tensor([0., -1., 1., 0.]))


def test_constant_and_small_endpoint(device):
    k = np.array([0., 0., 1., 1.])
    u = torch.tensor([0., .5, 1.], device=device, dtype=torch.double, requires_grad=True)
    w = _leaf(u.new_tensor([1., 1.e7]))
    p = _leaf(u.new_full((2, 1), 1.2))
    y = _try_curve(u, p, w, k, 1, 2)
    gu, gw = torch.autograd.grad(y.sum(), (u, w))
    for z in (gu, gw, y[:, 1:]):
        torch.testing.assert_close(z, torch.zeros_like(z), rtol=0., atol=0.)
    # A fixed first-control translation could erase the opposite endpoint.
    z = _try_curve(u, u.new_tensor([[1.], [1.e-20]]), w, k, 1, None)
    torch.testing.assert_close(z[-1], u.new_tensor([1.e-20]), rtol=1e-15, atol=0.)


@pytest.mark.parametrize("order", [None, 1])
@pytest.mark.parametrize("layout", ["shared", "per_curve", "broadcast"])
def test_extreme_cotangent_weight_scale(device, order, layout):
    k = np.array([0., 0., 1., 1.])
    # Zero slopes isolate the two control coefficients. Include both
    # signs, equal weights and a 1:3 ratio. Equal midpoint halves are exact.
    for exponent, power in [(-32, 1000), (-31, 1000), (31, -1050), (32, -1050)]:
        scale = 2.**exponent
        unit = scale if exponent < 31 else scale/4
        pairs = [[scale, scale], [unit, 3*unit]]
        for weights in pairs:
            p = torch.ones((2, 1, 2, 1), device=device, dtype=torch.double, requires_grad=True)
            w = p.new_tensor(weights)
            if layout == "per_curve":
                w = torch.stack((w, w.flip(0)))[:, None]
            elif layout == "broadcast":
                w = torch.stack((w, w.flip(0)))[None]
            w.requires_grad_()
            for point, sign in [(.5, 1.), (.5, -1.), (.25, 1.), (.75, -1.)]:
                u = p.new_tensor([point], requires_grad=True)
                y = _try_curve(u, p, w, k, 1, order)
                g = sign * 2.**power
                seed = torch.zeros_like(y)
                seed.reshape(-1, (order or 0)+1)[:, 0] = g
                gu, gp, gw = torch.autograd.grad(y, (u, p, w), seed)
                weighted = w.detach().cpu().numpy() * np.array([1-point, point])
                ref = weighted / weighted.sum(-1, keepdims=True)
                batch = np.broadcast_shapes(p.shape[:-2], w.shape[:-1])
                ref = np.broadcast_to(ref, (*batch, 2)) * g
                ref = ref.sum(axis=1, keepdims=True)
                torch.testing.assert_close(gp[..., 0], p.new_tensor(ref), rtol=1e-15, atol=0.)
                for z in (gu, gw):
                    torch.testing.assert_close(z, torch.zeros_like(z), rtol=0., atol=0.)


@pytest.mark.parametrize("power,unit,delta", [(1000, 2.**-32, 2.**-40), (-1050, 2.**30, 2.**24)])
def test_extreme_cotangent_nonconstant(device, power, unit, delta):
    # At the midpoint R=(1/4,3/4), dC/du=3*delta/4. Arrange products
    # in host FP64 so even the tiny final weight derivatives are exact.
    k = np.array([0., 0., 1., 1.])
    u = torch.tensor([.5], device=device, dtype=torch.double, requires_grad=True)
    p = _leaf(u.new_tensor([[0.], [delta]]))
    w = _leaf(u.new_tensor([unit, 3*unit]))
    for sign in (-1., 1.):
        g = sign * 2.**power
        y = _try_curve(u, p, w, k, 1, 1)
        gu, gp, gw = torch.autograd.grad(y, (u, p, w), u.new_tensor([[[g], [0.]]]))
        base = (g*delta/unit)/16
        for actual, ref in [(gu, [.75*(g*delta)]), (gp[:, 0], [.25*g, .75*g]),
                            (gw, [-3*base, base])]:
            torch.testing.assert_close(actual, u.new_tensor(ref), rtol=0., atol=0.)


@pytest.mark.parametrize("order", [None, 1])
def test_extreme_seed_denominator_rounding(device, order):
    k = np.array([0., 0., 1., 1.])
    for x, end, weights, g in [(.02, 1., [1., 3.], torch.finfo(torch.double).max),
                                (.5, 0., [2.**-32]*2, 2.**993)]:
        u = torch.tensor([x], dtype=torch.double, device=device, requires_grad=True)
        p = _leaf(u.new_tensor([[end], [1.]]))
        w = _leaf(u.new_tensor(weights))
        y = _try_curve(u, p, w, k, 1, order)
        seed = torch.zeros_like(y)
        seed.flatten()[0] = g
        gu, gp, gw = torch.autograd.grad(y, (u, p, w), seed)
        if end:
            fractions = np.array([1-x, 3*x]) / (1+2*x)
            torch.testing.assert_close(gp[:, 0], u.new_tensor(fractions*g), rtol=1e-15, atol=0.)
            assert gu.item() == 0. and not gw.count_nonzero()
        else:
            torch.testing.assert_close(gu, u.new_tensor([g]), rtol=0., atol=0.)
            torch.testing.assert_close(gp[:, 0], u.new_tensor([g/2]*2), rtol=0., atol=0.)
            torch.testing.assert_close(gw, u.new_tensor([-2.**1023, 2.**1023]), rtol=0., atol=0.)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("ratio", [1.e5, 2.**32])
def test_stationary_cubic_and_neighbors(device, reverse, ratio):
    k = np.array([0.]*4 + [1.]*4)
    # In distance s from the endpoint, C = a + b R s^3 / W,
    # W = 1 + (R-1)(3s-3s²+s³). The first two derivatives vanish at 0.
    samples = [0., np.nextafter(0., 1.), 2.**-53, 2.**-32, .125]
    points = [1-s if reverse else s for s in samples]
    u = torch.tensor(points, device=device, dtype=torch.double, requires_grad=True)
    direction = -1 if reverse else 1
    w = u.new_tensor([1., ratio, ratio, ratio][::direction])
    p = u.new_tensor([1.2, 1.2, 1.2, 0.][::direction])[:, None]
    y = _try_curve(u, p, w, k, 3, 1)
    gu, = torch.autograd.grad(y[:, 1].sum(), u)
    s = np.array([1-x if reverse else x for x in points])
    den = 1 + (ratio-1)*s*(3 - 3*s + s*s)
    v = -1.2*ratio/den
    log_slope = 3*(ratio-1)*(1-s)**2/den
    slope = v*s*s*(3-s*log_slope)
    second = v*s*(6 - 6*s*log_slope + s*s*(2*log_slope**2 + 6*(ratio-1)*(1-s)/den))
    torch.testing.assert_close(y[:, 0, 0], u.new_tensor(1.2 + v*s**3), rtol=1e-14, atol=0.)
    torch.testing.assert_close(y[:, 1, 0], u.new_tensor(direction*slope), rtol=2e-14, atol=0.)
    torch.testing.assert_close(gu, u.new_tensor(second), rtol=2e-14, atol=2.**-1073)
    assert y[0, 1, 0].item() == gu[0].item() == 0.

    # Perturbing the next control gives a nonzero endpoint slope and
    # curvature. The choice of numerical origin must not freeze those.
    q = p.clone()
    q[-2 if reverse else 1] += .25
    z = _try_curve(u[:1], q, w, k, 3, 1)
    gz, = torch.autograd.grad(z[0, 1, 0], u)
    torch.testing.assert_close(z[0, 1, 0], u.new_tensor(direction*.75*ratio))
    torch.testing.assert_close(gz[0], u.new_tensor(-3*ratio - 4.5*ratio*(ratio-1)))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("h", [1., 2.**-64])
def test_contrasting_endpoint_slope_pullback(device, reverse, h):
    # For C(t) = b*t / (a*(1-t)+b*t), C'(1)=a/b and
    # C''(1)=-2*(1-a/b)*a/b. Mirror t for the opposite endpoint.
    k = np.array([0., 0., h, h])
    u = torch.tensor([0. if reverse else h], dtype=torch.double, device=device, requires_grad=True)
    p = _leaf(u.new_tensor([[1.], [0.]] if reverse else [[0.], [1.]]))
    for power in (32, 53, 54, 60, 64):
        a, b = 2.**-32, 2.**(power-32)
        w = _leaf(u.new_tensor([b, a] if reverse else [a, b]))
        r = a/b
        slope = (-r if reverse else r)/h
        for sign in (1., -1.):
            y = _try_curve(u, p, w, k, 1, 1)
            du, dp, dw = torch.autograd.grad(sign*y[0, 1, 0], (u, p, w))
            weight_grad = [1/(b*h), -r/(b*h)]
            if reverse:
                weight_grad = [-weight_grad[1], -weight_grad[0]]
            torch.testing.assert_close(y[0, 1, 0], u.new_tensor(slope), rtol=0., atol=0.)
            for result, expected in [(du, [-2*(1-r)*r/h**2]), (dp[:, 0], [-r/h, r/h]),
                                     (dw, weight_grad)]:
                torch.testing.assert_close(result, sign*u.new_tensor(expected), rtol=1e-15, atol=0.)


@pytest.mark.parametrize("h,delta,unit,q", [
    (8., 2., 8., 2.**1023),
    (1., 2.**-32, 2.**-32, 2.**-1050),
    (8., 2., 8., 1.),
])
def test_signed_rational_row_transpose(device, h, delta, unit, q):
    from fractions import Fraction

    k = np.array([0., 0., h, h])
    u = torch.tensor([h/2], device=device, dtype=torch.double, requires_grad=True)
    p = _leaf(u.new_tensor([[-delta], [delta]]))
    w = _leaf(u.new_tensor([unit, 3*unit]))
    # Differentiate R(t)=3t/(1+2t) and dR/dw1=t(1-t)/(unit*(1+2t)^2)
    # at t=1/2 in exact arithmetic. Round once at each output component.
    def r(i):
        if i == 0:
            return Fraction(3, 4)
        return Fraction(3, 4)*(-1)**(i-1)*math.factorial(i)/Fraction(h)**i

    for order in (None, 0, 1, 2, 3, 4):
        y = _try_curve(u, p, w, k, 1, order)
        for j in range(y.numel()):
            for sign in (-1, 1):
                seed = Fraction(sign*q)
                z = seed*2*Fraction(delta)*math.factorial(j)*(-1)**j
                z *= (Fraction(j+1, 16) - Fraction(max(j-1, 0), 4))/Fraction(unit)/Fraction(h)**j
                ref = [seed*2*Fraction(delta)*r(j+1), seed*(int(j == 0)-r(j)), seed*r(j), -3*z, z]
                grads = torch.autograd.grad(y.flatten()[j], (u, p, w), u.new_tensor(float(seed)),
                                            retain_graph=True)
                got = torch.cat([v.flatten() for v in grads])
                torch.testing.assert_close(got, u.new_tensor(list(map(float, ref))), rtol=0., atol=0.)


@pytest.mark.parametrize("ratio", [None, 1., 2.**32])
def test_midpoint_translation(device, ratio):
    # The middle control dominates the value but has zero slope here.
    for h in (1., 2.**-32):
        u = torch.tensor([h/2], device=device, dtype=torch.double, requires_grad=True)
        w = None if ratio is None else u.new_tensor([1., ratio, 1.])
        k = np.array([0.]*3 + [h]*3)
        for sign in (1, -1):
            p = u.new_tensor([0., 2.**32, 2.**-32][::sign])[:, None]
            ref = u.new_tensor([sign * 2.**-32 / h * 2 / (1 + (ratio or 1))])
            for order in (None, 1):
                y = _try_curve(u, p, w, k, 2, order)
                if order is not None:
                    torch.testing.assert_close(y[:, 1, 0], ref, rtol=2e-15, atol=0.)
                du, = torch.autograd.grad(y.flatten()[0], u)
                torch.testing.assert_close(du, ref, rtol=2e-15, atol=0.)


@pytest.mark.parametrize("rational", [False, True])
def test_mixed_row_control_pullback(device, rational):
    for h, g in ((2.**-64, 1.), (1., 2.**60)):
        u = torch.tensor([h/2], device=device, dtype=torch.double)
        p = u.new_tensor([[0.], [1.], [2.]], requires_grad=True)
        w = u.new_ones(3) if rational else None
        y = _try_curve(u, p, w, np.array([0.]*3 + [h]*3), 2, 1)
        for b in (-g, g):
            for value, slope in ((1., 0.), (0., b), (1., b)):
                seed = u.new_tensor([value, slope]).reshape_as(y)
                dp, = torch.autograd.grad(y, p, seed, retain_graph=True)
                # Exact dyadic midpoint rows are (1,2,1)/4 and (-1,0,1)/h.
                ref = u.new_tensor([value/4 - slope/h, value/2, value/4 + slope/h])
                torch.testing.assert_close(dp[:, 0], ref, rtol=0., atol=0.)


def test_small_weight_jacobian_dispatch(device, monkeypatch):
    # A unit line at its midpoint has dw = +/- q*delta/(4*w).
    # Apply q first in the reference so no coefficient is rounded away.
    u = torch.tensor([.5], dtype=torch.double, device=device, requires_grad=True)
    w = u.new_full((2,), 2.**32, requires_grad=True)
    k = np.array([0., 0., 1., 1.])
    calls = []

    def observe(*args):
        result = _try_curve(*args)
        calls.append(result is not None)
        return result

    monkeypatch.setattr(ops_eval, "_try_curve", observe)
    samples = [2.**e for e in (-1040, -1050, -1023, -1022, -1000, -1074)]
    samples += [math.nextafter(2.**e, end) for e in (-1040, -1050)
                for end in (0., math.inf)]
    samples.extend([math.nextafter(2.**-1022, 0.), math.nextafter(2.**-1022, math.inf)])
    samples += [math.nextafter(2.**e, end) for e in (-1000, -988)
                for end in (0., math.inf)]
    samples += [2.**-988, 0., 1.]
    for delta in samples:
        p = u.new_tensor([[0.], [delta]], requires_grad=True)
        local = _try_curve(u, p, w, k, 1, None)
        assert local is not None
        assert local.grad_fn.scale_weights == (0. < delta < 2.**-988)
        calls.clear()
        y = api.eval_curve(u, p, k, 1, w)
        assert calls == ([True] if u.is_cuda else [])
        for q in (-2.**1023, 2.**1023):
            ref = q * delta / 2.**34
            for result in (local, y):
                dw, = torch.autograd.grad(result, w, torch.full_like(result, q), retain_graph=True)
                torch.testing.assert_close(dw, u.new_tensor([-ref, ref]), atol=0., rtol=0.)

    # This range check protects weight pullbacks only.
    tiny = u.new_tensor([[0.], [2.**-1050]])
    assert _try_curve(u, tiny, w.detach(), k, 1, None) is not None
    with torch.no_grad():
        assert _try_curve(u, tiny, w, k, 1, None) is not None


@pytest.mark.parametrize("reverse", [False, True])
def test_tiny_coordinate_preserves_slope(device, reverse):
    h = 2.**-64
    k = np.array([0., 0., h, h])
    u = torch.tensor([0. if reverse else h], dtype=torch.double, device=device, requires_grad=True)
    direction = -1 if reverse else 1
    w = _leaf(u.new_tensor([2.**-32, 2.**28][::direction]))
    for d in (0., 2.**-1050, -2.**-1074):
        p = _leaf(u.new_tensor([[0., d], [1., d]][::direction]))
        with torch.no_grad():
            expected = _try_curve(u, p, w, k, 1, 1)
        y = _try_curve(u, p, w, k, 1, 1)
        assert y is not None
        torch.testing.assert_close(y, expected, atol=0., rtol=0.)
        torch.testing.assert_close(y, u.new_tensor([[[1., d], [16.*direction, 0.]]]),
                                   atol=0., rtol=0.)
        du, dp, dw = torch.autograd.grad(y[0, 1, 0], (u, p, w))
        torch.testing.assert_close(du, u.new_tensor([-2.**69]), atol=0., rtol=0.)
        torch.testing.assert_close(dp, u.new_tensor([[-16., 0.], [16., 0.]]),
                                   atol=0., rtol=0.)
        ref = [direction * a for a in [2.**36, -2.**-24][::direction]]
        torch.testing.assert_close(dw, u.new_tensor(ref), atol=0., rtol=0.)


def test_mixed_weight_seed_range(device):
    u = torch.tensor([.5], device=device, dtype=torch.double)
    k = np.array([0., 0., 1., 1.])
    w = u.new_full((2,), 2.**32, requires_grad=True)
    p = u.new_tensor([[0., 0.], [2.**-1074, 2.**32]])
    y = _try_curve(u, p, w, k, 1, None)
    for seed, value in [([2.**1023, 0.], 2.**-85), ([0., -2.**-1050], -2.**-1052)]:
        dw, = torch.autograd.grad(y, w, u.new_tensor([seed]), retain_graph=True)
        torch.testing.assert_close(dw, u.new_tensor([-value, value]), atol=0., rtol=0.)


def test_small_normal_forward_and_value_pullback(device):
    d = 2.**-989
    for controls in ([[d], [1.]], [[0., d], [1., 0.]], [[0., d], [2.**32, 0.], [2.**-32, 0.]]):
        degree = len(controls) - 1
        h = 2.**-64 if degree == 1 else 2.**-32
        u = torch.tensor([h/degree], device=device, dtype=torch.double, requires_grad=True)
        k = np.array([0., h]).repeat(degree + 1)
        p = u.new_tensor(controls)
        w = _leaf(u.new_tensor([2.**-32, 2.**28] if degree == 1 else [1.]*3))
        ref = u.new_tensor(16. if degree == 1 else 1.)
        with torch.no_grad():
            baseline = _try_curve(u, p, w, k, degree, 1)
        y = _try_curve(u, p, w, k, degree, 1)
        torch.testing.assert_close(y, baseline, atol=0., rtol=0.)
        torch.testing.assert_close(y[0, 1, 0], ref, atol=0., rtol=0.)
        value = _try_curve(u, p, w, k, degree, None)
        du, = torch.autograd.grad(value[0, 0], u)
        torch.testing.assert_close(du[0], ref, atol=0., rtol=0.)


def test_prepared_queries_select_one_sided_spans():
    k = torch.tensor([0., 0., .5, .5, 1., 1.], dtype=torch.double)
    plan = prepare_curve_knots(k, 1, dtype=k.dtype)
    k.zero_()
    x = _leaf(k.new_tensor([0., math.nextafter(.5, 0.), .5, math.nextafter(.5, 1.), 1.]))
    p = _leaf(k.new_tensor([[0.], [1.], [4.], [6.]]))
    y = api.eval_curve_ders(x, p, plan, 1, 2)
    torch.testing.assert_close(y[:, 0, 0], x.new_tensor([0., 1., 4., 4., 6.]))
    torch.testing.assert_close(y[:, 1, 0], x.new_tensor([2., 2., 4., 4., 4.]))
    slope, = torch.autograd.grad(y[:, 0].sum(), x, create_graph=True)
    torch.testing.assert_close(slope, y[:, 1, 0])
    curvature, = torch.autograd.grad(slope.sum(), x)
    torch.testing.assert_close(curvature, torch.zeros_like(x))
    trailing = k.new_tensor([[0., 0., .25, 1., 1., 2.], [0., 0., .5, .5, 1., 1.]])
    jets = api.eval_curve_ders(x, p, trailing, 1)
    torch.testing.assert_close(jets[:, -1, :, 0], k.new_tensor([[4., 4.], [6., 4.]]))


@pytest.mark.parametrize("batch,q", [(0, 3), (2, 0), (0, 0)])
def test_empty_resident_pullbacks(batch, q):
    x = torch.empty(batch, 1, q, requires_grad=True)
    p = torch.ones(3, 2, 1, requires_grad=True)
    w = torch.ones(2, requires_grad=True)
    k = prepare_curve_knots([0., 0., 1., 1.], 1, dtype=x.dtype)
    y = api.eval_curve_ders(x, p, k, 1, 0, w)
    assert y.shape == (batch, 3, q, 1, 1)
    for g in torch.autograd.grad(y.sum(), (x, p, w)):
        assert not g.count_nonzero()


def test_invalid_curves_and_queries_are_isolated():
    k = torch.tensor([[0., 0., 1., 1.]] * 5, dtype=torch.double)
    k[1, 2] = float("nan")
    k[2, 1] = 2.
    p = k.new_tensor([[[1.], [2.]]] * 5)
    p[3, 0] = float("inf")
    w = k.new_ones(5, 2)
    w[4, 1] = 0.
    x = _leaf(k.new_tensor([[[.4, -.1, float("nan"), float("inf")]], [[.7, 2., -.5, 3.]]]))
    p, w = _leaf(p), _leaf(w)
    y = api.eval_curve_ders(x, p, k, 1, 2, w)
    assert y[:, 0, 0].isfinite().all() and y[:, 1:].isnan().all() and y[:, :, 1:].isnan().all()
    grads = torch.autograd.grad(y, (x, p, w), torch.ones_like(y), create_graph=True)
    ref = api.eval_curve_ders(x[:, :, :1], p[:1], k[:1], 1, 2, w[:1])
    for g, expected in zip(grads, torch.autograd.grad(ref.sum(), (x, p, w)), strict=True):
        torch.testing.assert_close(g, expected)
    assert all(g.isfinite().all() for g in torch.autograd.grad(sum(g.sum() for g in grads), (x, p, w)))


def test_plan_validation_and_work_precision():
    for knots in ([0., 0., .5, .5 + 1.e-10, 1., 1.], [0., 0., 0., 1.],
                  [0., 0., 1., .5], [-3.e38, -3.e38, 3.e38, 3.e38]):
        with pytest.raises(ValueError):
            prepare_curve_knots(knots, 1, dtype=torch.float32)
    k = torch.tensor([0., 0., 1., 1.])
    x = torch.ones(2, 1, dtype=torch.float16)
    p = torch.ones(2, 1, dtype=torch.bfloat16)
    plan = prepare_curve_knots(k, 1, dtype=torch.float32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert api.eval_curve(x, p, plan, 1).dtype == torch.float32
        assert api.eval_curve(x, p.double(), k, 1).dtype == torch.double
    with pytest.raises(ValueError, match="plan"):
        api.eval_curve(x.double(), p, plan, 1)
    with pytest.raises(ValueError, match="constant"):
        api.eval_curve(x, p, k.requires_grad_(), 1)
    for order in (-1, True, 1.5):
        with pytest.raises(ValueError, match="order"):
            api.eval_curve_ders(x, p, plan, 1, order)
    with pytest.raises(TypeError):
        api.eval_curve(x.long(), p, plan, 1)


@pytest.mark.parametrize("ratio", [None, 1., 2.**32])
def test_resident_midpoint_cancellation(ratio):
    x = torch.tensor([[.5]], dtype=torch.double, requires_grad=True)
    p = x.new_tensor([[0.], [2.**32], [2.**-32]])
    w = None if ratio is None else x.new_tensor([1., ratio, 1.])
    k = x.new_tensor([0.] * 3 + [1.] * 3)
    expected = x.new_full(x.shape, 2.**-31 / (1 + (ratio or 1)))
    y = api.eval_curve_ders(x, p, k, 2, 1, w)
    dx, = torch.autograd.grad(y[..., 0, :].sum(), x)
    for actual in (y[..., 1, 0], dx):
        torch.testing.assert_close(actual, expected, atol=0., rtol=2.e-15)


def test_strided_broadcast_leaf_pullbacks():
    base = torch.arange(24, dtype=torch.double)
    p = _leaf(base.sin().reshape(1, 3, 4, 2))
    w = _leaf((1.5 + base[:8].cos()).reshape(2, 1, 4))
    x = _leaf((base[:6] + .5).reshape(2, 3, 1) / 6)
    k = x.new_tensor([[0., 0., 0., t, 1., 1., 1.] for t in (.4, .63, .8)])
    plan = prepare_curve_knots(k, 2, dtype=x.dtype)
    actual = api.eval_curve_ders(x, p, plan, 2, 2, w)
    expected = torch.stack([
        torch.stack([api.eval_curve_ders(x[b, m], p[0, m], k[m], 2, 2, w[b, 0])
                     for m in range(3)]) for b in range(2)
    ])
    _compare(actual, expected, (x, p, w))
