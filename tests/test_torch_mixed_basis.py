"""Nested forward derivatives of nonlinear reverse-mode losses."""

import math

import numpy as np
import pytest
from scipy.interpolate import BSpline

torch = pytest.importorskip("torch")
from rtgeomdl.torch._dynamic_basis import _LocalBasis


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def _forward(f):
    return lambda x: torch.func.jvp(f, (x,), (torch.ones_like(x),))[1]


@pytest.mark.parametrize("p", [1, 2, 3, 4])
def test_squared_last_basis_third_derivative(device, p):
    plan = _LocalBasis([0.] * (p+1) + [1.] * (p+1), p, device)
    x = torch.tensor([0., .25, .5, .75, 1.], dtype=torch.double, device=device)
    loss = lambda u: plan.trusted(u)[1][:, -1].square().sum()
    result = _forward(_forward(torch.func.grad(loss)))(x)
    # The last basis squared is x**(2*p).
    n = 2*p
    expected = torch.zeros_like(x) if p == 1 else n*(n-1)*(n-2)*x**(n-3)
    torch.testing.assert_close(result, expected, rtol=0., atol=0.)


def test_nested_seed_only_keeps_scaled_pullback(device):
    plan = _LocalBasis([0.] * 4 + [1.] * 4, 3, device)
    x = torch.tensor([.5], dtype=torch.double, device=device)
    seed = x.new_full((1, 4), torch.finfo(x.dtype).max)
    pull = lambda b: torch.func.vjp(lambda u: plan.trusted(u)[1], x)[1](b)[0]
    both = lambda b: torch.func.jvp(pull, (b,), (torch.ones_like(b),))
    pairs = torch.func.jvp(both, (seed,), (torch.ones_like(seed),))
    for pair in pairs:
        for value in pair:
            torch.testing.assert_close(value, torch.zeros_like(x), rtol=0., atol=0.)


@pytest.mark.parametrize("degree", [3, 5])
@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("word", ["RFF", "SFFF", "RSFF"])
def test_nested_loss_and_seed_products(device, degree, order, word):
    k = [-1.] * (degree+1) + [-.25] + [.25] * (degree+1) + [.75] + [1.] * (degree+1)
    plan = _LocalBasis(k, degree, device)
    z = np.array([-1., -.25, .125, .25, .625, .75, 1.])
    x = torch.tensor(z, dtype=torch.double, device=device)
    weights = np.array([(-1.)**i * (i+1) for i in range(degree+1)])
    seed = x.new_tensor(np.tile(weights, (len(z), 1)))

    def loss(u, b):
        return ((plan.trusted(u, order)[1] * b).sum(1)**2).sum()

    f = torch.func.grad(loss) if word.startswith("R") else loss
    if "S" in word:
        reverse = torch.func.grad(lambda u, b: f(u, b).sum(), argnums=1)
        evaluate = lambda u: reverse(u, seed)
    else:
        evaluate = lambda u: f(u, seed)
    for _ in range(word.count("F")):
        evaluate = _forward(evaluate)
    actual = evaluate(x).detach().cpu().numpy()

    # Leibniz expansion using independent SciPy rows on each active span.
    n = len(k) - degree - 1
    spline = BSpline(k, np.eye(n), degree)
    first = np.searchsorted(k, z, side="right").clip(max=n) - degree - 1
    cols = first[:, None] + np.arange(degree+1)
    rows = [np.take_along_axis(spline(z, nu=order+i), cols, axis=1)
            if order+i <= degree else np.zeros_like(cols, dtype=float) for i in range(4)]
    values = [r @ weights for r in rows]
    if "S" in word:
        terms = [2 * math.comb(3, i) * values[i][:, None] * rows[3-i] for i in range(4)]
    else:
        terms = [math.comb(3, i) * values[i] * values[3-i] for i in range(4)]
    scale = np.maximum(1., np.abs(terms).sum(axis=0))
    assert np.all(np.abs(actual - np.sum(terms, axis=0)) <= 128 * np.finfo(float).eps * scale)


@pytest.mark.parametrize("transform", [lambda x: x.view(-1), lambda x: x+0., lambda x: x.clone()],
                         ids=["view", "add", "clone"])
@pytest.mark.parametrize("inside", [True, False])
def test_nested_seed_fixed_parameter_operations(device, transform, inside):
    maximum = torch.finfo(torch.double).max
    for h, middle, last in [(1., maximum, 1.), (2.**-1022, 4., 1.), (2.**-1024, 1., .125)]:
        plan = _LocalBasis([0.] * 3 + [h] * 3, 2, device)
        x = torch.tensor([h/2, h/2], device=device, dtype=torch.double)
        seed = x.new_tensor([[0., middle, last], [0., -middle, -last]])
        # At the midpoint the middle slope is zero. Divide once on the host.
        expected = x.new_tensor([last/h, -last/h])

        def pull(b):
            u = x if inside else transform(x)
            return torch.func.vjp(lambda z: plan.trusted(transform(z) if inside else z)[1], u)[1](b)[0]

        torch.testing.assert_close(pull(seed), expected, rtol=0., atol=0.)
        both = lambda b: torch.func.jvp(pull, (b,), (torch.zeros_like(b),))
        (primal, first), (second, mixed) = torch.func.jvp(both, (seed,), (torch.zeros_like(seed),))
        torch.testing.assert_close(primal, expected, rtol=0., atol=0.)
        for tangent in (first, second, mixed):
            torch.testing.assert_close(tangent, torch.zeros_like(x), rtol=0., atol=0.)


def test_nested_seed_tied_directions_and_parameter_duals(device):
    plan = _LocalBasis([0.] * 4 + [1.] * 4, 3, device)
    points = (.25, .5, 1.)
    x = torch.tensor(points, dtype=torch.double, device=device)
    # These dyadic values are exact. CUDA pow can round 0.5**9 down by one ULP.
    expected = x.new_tensor([1320 * u**9 for u in points])
    seed = x.new_full((len(x), 4), torch.finfo(x.dtype).max)
    for op in (lambda u: u.view(-1), lambda u: u+0., lambda u: u.clone()):
        pull = lambda b: torch.func.vjp(lambda u: plan.trusted(op(u))[1], x)[1](b)[0]
        both = lambda b: torch.func.jvp(pull, (b,), (torch.ones_like(b),))
        for pair in torch.func.jvp(both, (seed,), (torch.ones_like(seed),)):
            for value in pair:
                torch.testing.assert_close(value, torch.zeros_like(x), rtol=0., atol=0.)
        # Same operations with active parameter duals. Squaring the input
        # and last basis gives u**12 and exercises nonlinear inner tangents.
        loss = lambda u: plan.trusted(op(u.square()))[1][:, -1].square().sum()
        actual = _forward(_forward(torch.func.grad(loss)))(x)
        torch.testing.assert_close(actual, expected, rtol=0., atol=0.)


@pytest.mark.parametrize("h,middle", [(2.**-1022, 4.), (1., torch.finfo(torch.double).max)])
def test_zero_parameter_link_preserves_nested_primal_and_tangents(device, h, middle):
    plan = _LocalBasis([0.] * 3 + [h] * 3, 2, device)
    x = torch.full((3,), h/2, device=device, dtype=torch.double)
    # Also guard against unconditional downscaling losing a minimum seed.
    tiny = 2.**-1074
    seed = x.new_tensor([[0., middle, 1.], [1., -middle, 0.], [0., 0., tiny]])
    expected = x.new_tensor([1./h, -1./h, tiny/h])

    def pull(q):
        u = x + q[:, 0] * 0.
        return torch.func.vjp(lambda z: plan.trusted(z)[1], u)[1](q)[0]

    both = lambda q: torch.func.jvp(pull, (q,), (torch.zeros_like(q),))
    (primal, first), (second, mixed) = torch.func.jvp(both, (seed,), (torch.zeros_like(seed),))
    for result in (pull(seed), primal):
        torch.testing.assert_close(result, expected, rtol=0., atol=0.)
    for tangent in (first, second, mixed):
        torch.testing.assert_close(tangent, torch.zeros_like(x), rtol=0., atol=0.)


def test_tied_and_stationary_parameter_jets_in_one_batch(device):
    plan = _LocalBasis([0.] * 4 + [1.] * 4, 3, device)
    x = torch.tensor([0., 0., .25], device=device, dtype=torch.double)
    maximum = torch.finfo(x.dtype).max
    seed = x.new_tensor([[maximum]*4, [0., 0., 0., 1.], [0., 0., 0., 1.]])
    scale = x.new_tensor([0., 1., 1.])

    def pull(t):
        u = .5 + scale * t.square()
        return torch.func.vjp(lambda z: plan.trusted(z)[1], u)[1](seed)[0]

    both = lambda t: torch.func.jvp(pull, (t,), (torch.ones_like(t),))
    (primal, first), (second, mixed) = torch.func.jvp(both, (x,), (torch.ones_like(x),))
    # Tied row vanishes. Other rows give 3*(.5+t**2)**2.
    for value, ref in [(primal, [0., .75, .94921875]), (first, [0., 0., 1.6875]),
                       (second, [0., 0., 1.6875]), (mixed, [0., 6., 8.25])]:
        torch.testing.assert_close(value, x.new_tensor(ref), rtol=0., atol=0.)


def test_stationary_zero_jet_retains_outer_reverse(device):
    plan = _LocalBasis([0.] * 3 + [1.] * 3, 2, device)
    x = torch.zeros(1, device=device, dtype=torch.double)
    loss = lambda z: plan.trusted(z)[1][:, -1].square().sum()
    pull = lambda t: torch.func.grad(loss)(.5 + t**3)
    # 4*(.5+t**3)**3 has zero first and second but nonzero third derivative.
    result = torch.func.grad(lambda t: _forward(_forward(pull))(t).sum())(x)
    torch.testing.assert_close(result, torch.full_like(x, 18.), rtol=0., atol=0.)


def test_zero_link_tied_cubic_seed_directions(device):
    plan = _LocalBasis([0.] * 4 + [1.] * 4, 3, device)
    x = torch.tensor([.5], dtype=torch.double, device=device)
    seed = x.new_full((1, 4), torch.finfo(x.dtype).max)

    def pull(q):
        return torch.func.vjp(lambda z: plan.trusted(z)[1], x + q[:, 0]*0.)[1](q)[0]

    for direction in (torch.zeros_like(seed), torch.ones_like(seed)):
        both = lambda q: torch.func.jvp(pull, (q,), (direction,))
        for pair in torch.func.jvp(both, (seed,), (direction,)):
            for result in pair:
                torch.testing.assert_close(result, torch.zeros_like(x), rtol=0., atol=0.)


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("p,h", [(2, 1.), (2, 2.**-1022), (3, 1.)])
def test_nested_tracked_seed_products(device, tracked, p, h):
    plan = _LocalBasis([0.] * (p+1) + [h] * (p+1), p, device)
    maximum = torch.finfo(torch.double).max
    rows = [[maximum]*(p+1), [-maximum]*(p+1)]
    refs = [0., 0.]
    if p == 2:
        b = maximum if h == 1. else 4.
        rows.extend([[0., b, 1.], [0., -b, -1.], [1., -b, 0.], [-1., b, 0.]])
        refs.extend([1./h, -1./h, -1./h, 1./h])
    seed = torch.tensor(rows, device=device, dtype=torch.double, requires_grad=tracked)
    x = seed.new_full((len(rows),), h/2)

    def pull(q):
        u = x + q[:, 0] * 0.
        return torch.func.vjp(lambda z: plan.trusted(z.view(-1))[1], u)[1](q)[0]

    for direction in (torch.zeros_like(seed), torch.ones_like(seed)):
        first = lambda q: torch.func.jvp(pull, (q,), (direction,))
        (value, a), (b, ab) = torch.func.jvp(first, (seed,), (direction,))
        torch.testing.assert_close(value, x.new_tensor(refs), rtol=0., atol=0.)
        for tangent in (a, b, ab):
            torch.testing.assert_close(tangent, torch.zeros_like(x), rtol=0., atol=0.)


def test_nested_tracked_mixed_rows_and_outer_gradient(device):
    plan = _LocalBasis([0.] * 4 + [1.] * 4, 3, device)
    t = torch.tensor([.25, 0., .25], device=device, dtype=torch.double)
    scale = t.new_tensor([[0., 1., 1.], [1., 0., 0.]])
    seed = torch.where(scale[..., None] == 0, t.new_full((2, 3, 4), torch.finfo(t.dtype).max),
                       t.new_tensor([0., 0., 0., 1.])).requires_grad_()

    def jets(k, q):
        def pull(y):
            u = .5 + k * y.square() + q[:, 0]*0.
            return torch.func.vjp(lambda z: plan.trusted(z)[1], u)[1](q)[0]

        first = lambda y: torch.func.jvp(pull, (y,), (torch.ones_like(y),))
        return torch.func.jvp(first, (t,), (torch.ones_like(t),))

    (value, a), (b, ab) = torch.vmap(jets)(scale, seed)
    u = .5 + scale * t.square()
    for result, ref in [(value, 3*u*u*scale), (a, 12*u*t*scale), (b, 12*u*t*scale),
                        (ab, (6 + 36*t*t)*scale)]:
        torch.testing.assert_close(result, ref, rtol=0., atol=0.)
    # Cubic Bernstein slopes give the outer derivative with respect to q.
    v = 1. - u
    expected = 3 * torch.stack((-v*v, v*v-2*u*v, 2*u*v-u*u, u*u), dim=-1)
    grad, = torch.autograd.grad(value.sum(), seed)
    torch.testing.assert_close(grad, expected, rtol=0., atol=0.)
