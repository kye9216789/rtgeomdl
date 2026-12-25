"""Changing-parameter polynomial derivatives, independent of fixed-layer buffers."""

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


def _near(actual, expected, scale):
    # FP64 absolute error relative to row 1-norm (or contraction condition).
    error = np.abs(actual.detach().cpu().numpy() - expected)
    assert np.isfinite(error).all()
    assert np.all(error <= 64 * np.finfo(float).eps * scale), (error, scale)


@pytest.mark.parametrize("p", [0, 1, 2, 3, 7, 16])
def test_rows_and_products(device, p):
    k = np.array([0.] * (p + 1) + [.125, .5] + [.5] * min(p, 2) + [.75] + [1.] * (p + 1))
    plan = _LocalBasis(k, p, device)
    spline = BSpline(k, np.eye(plan.n_ctrl), p)
    rng = np.random.default_rng(218 + p)
    for points in ([0., .25, .5, 1.], [.9, np.nextafter(.5, 0.), np.nextafter(.5, 1.), .1]):
        x = torch.tensor(points, dtype=torch.double, device=device, requires_grad=True)
        tangent = rng.uniform(-1, 1, len(x))
        seed = rng.uniform(-1, 1, (len(x), p + 1))
        for order in sorted({0, 1, 2, p, p + 1}):
            cols, actual = plan.trusted(x, order)
            expected = []
            for d in (order, order + 1):
                row = np.zeros_like(seed) if d > p else np.take_along_axis(
                    spline(points, nu=d), cols.cpu().numpy(), axis=1
                )
                expected.append(row)
            row, derivative = expected
            scale = np.abs(row).sum(1)
            _near(actual, row, scale[:, None])
            _near(actual.sum(1), float(order == 0), scale)
            grad, = torch.autograd.grad(actual, x, torch.as_tensor(seed, device=device))
            _near(grad, (seed * derivative).sum(1), np.abs(seed * derivative).sum(1))
            _, jvp = torch.func.jvp(lambda u: plan.trusted(u, order)[1], (x,),
                                    (torch.as_tensor(tangent, device=device),))
            products = tangent[:, None] * derivative
            _near(jvp, products, np.abs(products).sum(1)[:, None])


def test_cubic_cluster_and_sides(device):
    h = 2.**-30
    k = [0.] * 4 + [.5, .5 + h, .5 + 2*h] + [1.] * 4
    plan = _LocalBasis(k, 3, device)
    x = torch.tensor([.5 + h], device=device, dtype=torch.double, requires_grad=True)
    cols, values = plan.trusted(x)
    assert cols.tolist() == [[2, 3, 4, 5]]
    # Exact polynomial slope for global column 3 is small but nonzero.
    slope = BSpline(k, np.eye(7), 3)(.5 + h, nu=1)[3]
    assert slope < -1e-8
    grad, = torch.autograd.grad(values[:, 1], x)
    _near(grad, slope, 1.)
    f = lambda u: plan.trusted(u)[1]
    for order in (1, 2, 3):
        prev = f
        f = lambda u, g=prev: torch.func.jvp(g, (u,), (torch.ones_like(u),))[1]
        ref = BSpline(k, np.eye(7), 3)(.5 + h, nu=order)[2:6]
        _near(f(x), ref, np.abs(ref).sum())
        _near(plan.trusted(x, order)[1], ref, np.abs(ref).sum())
    # Full break uses the right polynomial. Repeated final spans use the left.
    split = _LocalBasis([0., 0., .5, .5, 1., 1., 1.], 1, device)
    u = torch.tensor([.5, 1.], device=device)
    idx, deriv = split.checked(u, 1)
    assert idx.tolist() == [[2, 3], [2, 3]]
    assert deriv.tolist() == [[-2., 2.], [-2., 2.]]


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("exponent", [1022, 1023, 1024, 1073])
def test_tiny_contraction_before_overflow(device, p, exponent):
    h = 2.**-exponent
    plan = _LocalBasis([0.] * (p + 1) + [h] * (p + 1), p, device)
    x = torch.tensor([h / 2], dtype=torch.double, device=device, requires_grad=True)
    f = lambda u: plan.trusted(u)[1]
    y = f(x)
    assert y.tolist() == ([[.5, .5]] if p == 1 else [[.25, .5, .25]])
    for seed, target in [([2.] * (p + 1), 0.),
                         ([np.finfo(float).max] * (p + 1), 0.),
                         ([1.] * p + [1. + 2.**-52], 2.**(exponent - 52))]:
        grad, = torch.autograd.grad(y, x, x.new_tensor([seed]), retain_graph=True)
        assert grad.item() == target
    # At the midpoint, both degrees have only the two outer slopes ±1/h.
    for tangent in (0., h, 1.):
        _, jvp = torch.func.jvp(f, (x,), (torch.full_like(x, tangent),))
        slope = tangent / h
        expected = [[-slope] + [0.] * (p - 1) + [slope]]
        assert jvp.tolist() == expected
        if tangent == 1.:
            assert plan.trusted(x, 1)[1].tolist() == expected


def test_polynomial_and_empty(device):
    plan = _LocalBasis([0.] * 4 + [1.] * 4, 3, device)
    x = torch.tensor([.25, .5, .75], dtype=torch.double, device=device, requires_grad=True)
    for order, expected in enumerate((x**3, 3*x**2, 6*x, 6*torch.ones_like(x), 0*x)):
        _, basis = plan.trusted(x, order)
        torch.testing.assert_close(basis[:, 3], expected, rtol=0., atol=0.)
        cols, empty = plan.trusted(x[:0], order)
        assert cols.shape == empty.shape == (0, 4)
        assert torch.equal(torch.autograd.grad(empty.sum(), x)[0], torch.zeros_like(x))
    step = 2.**-18
    fd = (plan.trusted(x + step)[1] - plan.trusted(x - step)[1]) / (2 * step)
    torch.testing.assert_close(fd, plan.trusted(x, 1)[1], atol=2e-10, rtol=0.)
    with pytest.raises(ValueError, match="order"):
        plan.trusted(x, -1)


def test_range_safe_quadratic_products(device):
    # At the midpoint the slopes are [-1, 0, 1] / h.
    maximum = float(np.finfo(float).max)
    for h, tangent, seed, target in [
        (2.**-1022, 1., [0., 4., 1.], 2.**1022),
        (2.**-1022, 1., [0., 4., 0.], 0.),
        (2.**1023, 2.**1023, [1., 1., 1.], 0.),
        (4., maximum, [1., 1., 1.], 0.),
        (1., 1., [-maximum, maximum, -maximum], 0.),
    ]:
        plan = _LocalBasis([0.] * 3 + [h] * 3, 2, device)
        x = torch.tensor([h / 2], dtype=torch.double, device=device, requires_grad=True)
        f = lambda u: plan.trusted(u)[1]
        _, product = torch.func.jvp(f, (x,), (x.new_tensor([tangent]),))
        assert product.tolist() == [[-tangent / h, 0., tangent / h]]
        assert torch.autograd.grad(f(x), x, x.new_tensor([seed]))[0].item() == target


def test_mixed_support_products(device):
    h = 2.**-1024
    for end in (1., 2.**1000):
        # Last polynomial on the first interval is x² / (h * end).
        plan = _LocalBasis([0.] * 3 + [h] + [end] * 3, 2, device)
        x = torch.tensor([h / 2], dtype=torch.double, device=device, requires_grad=True)
        f = lambda u: plan.trusted(u)[1]
        assert plan.trusted(x, 1)[1][0, 2].item() == 1. / end
        assert torch.autograd.grad(f(x)[0, 2], x)[0].item() == 1. / end
        for tangent in (h, 4*h, 1.):
            _, product = torch.func.jvp(f, (x,), (x.new_tensor([tangent]),))
            assert product[0, 2].item() == tangent / end


def test_nested_scaled_directions(device):
    for exponent in (1022, 1023, 1024, 1073):
        h = 2.**-exponent
        x = torch.tensor([h / 2], dtype=torch.double, device=device)
        for end in (h, 1.):
            knots = [0.] * 3 + ([h] if end != h else []) + [end] * 3
            plan = _LocalBasis(knots, 2, device)
            f = lambda u: plan.trusted(u)[1]
            v = x.new_tensor([h])
            d = lambda u: torch.func.jvp(f, (u,), (v,))[1]
            _, second = torch.func.jvp(d, (x,), (v,))
            # (1-x/h)^2, remainder by partition, x^2/(h*end).
            last = 2 * h / end
            assert second.tolist() == [[2., -2. - last, last]]


def test_extreme_seed_rows(device):
    maximum = float(np.finfo(float).max)
    for h in (1., .25, 2.**-1022, 2.**-1024):
        plan = _LocalBasis([0.] * 3 + [h] * 3, 2, device)
        x = torch.tensor([0., h / 2, h / 2, h], dtype=torch.double,
                         device=device, requires_grad=True)
        seed = x.new_tensor([[maximum] * 3, [-maximum, maximum, -maximum],
                             [0., 0., 2.**-1074], [maximum] * 3])
        grad, = torch.autograd.grad(plan.trusted(x)[1], x, seed)
        assert grad.tolist() == [0., 0., 2.**-1074 / h, 0.]
    # The raw endpoint seed difference overflows before division by h.
    h = 2.**1023
    plan = _LocalBasis([0.] * 3 + [h] * 3, 2, device)
    x = torch.tensor([h / 2], dtype=torch.double, device=device, requires_grad=True)
    grad, = torch.autograd.grad(plan.trusted(x)[1], x, x.new_tensor([[-maximum, 0., maximum]]))
    assert grad.item() == 2 * (maximum / h)


def test_forward_over_reverse_hessian(device):
    k = [0.] * 4 + [.25, .5, .5, .75] + [1.] * 4
    plan = _LocalBasis(k, 3, device)
    x = torch.tensor([.125, .5, .875], dtype=torch.double, device=device)
    seed = torch.arange(12, device=device, dtype=x.dtype).reshape(3, 4).square()
    loss = lambda u: (plan.trusted(u)[1] * seed).sum()
    # Independent polynomial second derivatives at the active spans.
    d2 = BSpline(k, np.eye(8), 3)(x.cpu().numpy(), nu=2)
    active = np.stack([d2[0, :4], d2[1, 3:7], d2[2, 4:]])
    expected = (x.new_tensor(active) * seed).sum(1).diag()
    for transform in (torch.func.hessian(loss), torch.func.jacrev(torch.func.grad(loss))):
        torch.testing.assert_close(transform(x), expected, rtol=0., atol=0.)


@pytest.mark.parametrize("width,direction", [(2.**-958, 16.), (1., 2.**980)])
def test_remote_gap_nested_products(device, width, direction):
    h = 2.**-1024
    for remote in (False, True):
        # Independent quadratic Bernstein pieces, split at full multiplicity.
        k = ([-h] * 3 if remote else []) + [0.] * 3 + [width] * 3
        plan = _LocalBasis(k, 2, device)
        x = torch.tensor([width / 2], dtype=torch.double, device=device)
        if remote:
            x = x.new_tensor([width / 2, -h / 2])
        f = lambda u: plan.trusted(u)[1]
        for a, b in [(direction, width), (width, direction)]:
            v = x.new_tensor([a, h][:len(x)])
            w = x.new_tensor([b, h][:len(x)])
            first = lambda u: torch.func.jvp(f, (u,), (v,))[1]
            y, second = torch.func.jvp(first, (x,), (w,))
            r = a / width
            s = 2 * (direction / width)
            assert y.tolist() == [[-r, 0., r], [-1., 0., 1.]][:len(x)]
            assert second.tolist() == [[s, -2*s, s], [2., -4., 2.]][:len(x)]


@pytest.mark.parametrize("exponent", [1022, 1024])
def test_remote_width_minimum_seed(device, exponent):
    h = 2.**-exponent
    m = 2.**-1074
    for remote in (False, True):
        k = [0.] * 3 + [h] * 3 + ([2.] * 3 if remote else [])
        plan = _LocalBasis(k, 2, device)
        x = torch.tensor([h / 2, h / 2] + ([1.] if remote else []),
                         device=device, dtype=torch.double, requires_grad=True)
        # The middle slope vanishes exactly, even beside a nonzero seed.
        seed = x.new_tensor([[0., 0., m], [0., 1., m], [1., 1., 1.]][:len(x)])
        grad, = torch.autograd.grad(plan.trusted(x)[1], x, seed)
        assert grad.tolist() == [m / h, m / h, 0.][:len(x)]


def _check_pullbacks(plan, x, seed, expected):
    f = lambda u: plan.trusted(u)[1]
    for result in (torch.autograd.grad(f(x), x, seed)[0],
                   torch.func.vjp(f, x)[1](seed)[0]):
        torch.testing.assert_close(result, expected, rtol=0., atol=0.)


@pytest.mark.parametrize("h", [1., 2.**-60, 2.**-1022, 2.**-1024])
def test_inactive_seed_preserves_endpoint_derivative(device, h):
    plan = _LocalBasis([0.] * 3 + [h] * 3, 2, device)
    maximum = float(np.finfo(float).max)
    # Upper and lower limits have derivatives [0,-2,2]/h and [-2,2,0]/h.
    for outer in (1., h * 2.**53, h * 2.**54, maximum):
        x = torch.tensor([h, 0., h, 0., h/2], dtype=torch.double,
                         device=device, requires_grad=True)
        seed = x.new_tensor([[outer, 0., h], [h, 0., outer],
                             [outer, h, h], [h, h, outer], [h, outer, h]])
        _check_pullbacks(plan, x, seed, x.new_tensor([2., -2., 0., 0., 0.]))


def test_neighbor_shift_break_and_curvature(device):
    # A full break selects the right polynomial. The upper endpoint
    # selects the left polynomial, here with the same unit span width.
    plan = _LocalBasis([-1.] * 3 + [0.] * 3 + [1.] * 3, 2, device)
    b = 2.**54
    u = np.nextafter(1., 0.)
    x = torch.tensor([1., 0., u, 1.-u, .5], device=device,
                     dtype=torch.double, requires_grad=True)
    seed = x.new_tensor([[b, 0., 1.], [1., 0., b], [b, 0., 1.],
                         [1., 0., b], [1., b, 1.]])
    # d/dx [b(1-x)^2+x^2] = 2x - 2b(1-x) and its reflection.
    neighbor = 2*u - 2*b*(1-u)
    _check_pullbacks(plan, x, seed, x.new_tensor([2., -2., neighbor, -neighbor, 0.]))
    loss = lambda v: (plan.trusted(v)[1] * seed).sum()
    expected = x.new_tensor([2*b, 2*b, 2*b, 2*b, -4*b]).diag()
    for transform in (torch.func.hessian(loss), torch.func.jacrev(torch.func.grad(loss))):
        torch.testing.assert_close(transform(x), expected, rtol=2e-15, atol=0.)
    shifted = _LocalBasis([3.] * 3 + [4.] * 3, 2, device)
    _check_pullbacks(shifted, x.new_tensor([4., 3.], requires_grad=True),
                               seed[:2], x.new_tensor([2., -2.]))


@pytest.mark.parametrize("p", [4, 6, 8])
def test_mixed_seed_product_before_span_division(device, p):
    # At the Bernstein midpoint the central slope vanishes and the
    # outer slopes are +/- p / (2**(p-1) * h). All references are dyadic.
    maximum = float(np.finfo(float).max)
    for h in (2.**-1020, 2.**-1021, 2.**-1022, 2.**-1023):
        plan = _LocalBasis([0.] * (p + 1) + [h] * (p + 1), p, device)
        seeds, expected = [], []
        for exponent in (-1074, -1011, -1010, -1009, -1008, -960):
            for outer, orientation in [(0, -1), (p, 1)]:
                for sign in (-1., 1.):
                    for central in (0., maximum, -maximum, maximum / 2, maximum / 4):
                        seed = [0.] * (p + 1)
                        seed[p // 2] = central
                        seed[outer] = sign * 2.**exponent
                        slope = orientation * (seed[outer] / h) * p / 2**(p - 1)
                        seeds.append(seed)
                        expected.append(slope)
                        pair = seed.copy()
                        pair[p - outer] = -seed[outer]
                        seeds.append(pair)
                        expected.append(2 * slope)
        x = torch.full((len(seeds),), h/2, dtype=torch.double, device=device, requires_grad=True)
        _check_pullbacks(plan, x, x.new_tensor(seeds), x.new_tensor(expected))


@pytest.mark.parametrize("h", [2.**-1022, 2.**-1000, 1.])
def test_seed_derivative_is_independent_of_range_scaling(device, h):
    maximum = float(np.finfo(float).max)
    magnitudes = [0., 2.**-1074, maximum / 2, maximum]
    for threshold in (2.**-64, maximum / 4):
        magnitudes.extend([np.nextafter(threshold, 0.), threshold,
                           np.nextafter(threshold, np.inf)])
    # Each tied seed contracts to zero. The asymmetric rows also have
    # zero products at the selected points, with finite seed derivatives.
    rows = [(z, [sign*b] * 3) for b in magnitudes for sign in (-1., 1.)
            for z in (0., .25, .5, .75, 1.)]
    rows.extend([(0., [0., 0., maximum]), (1., [-maximum, 0., 0.]),
                 (.5, [-maximum, maximum, -maximum])])
    z = torch.tensor([r[0] for r in rows], device=device, dtype=torch.double)
    x = z * h
    seed = x.new_tensor([r[1] for r in rows], requires_grad=True)
    plan = _LocalBasis([0.] * 3 + [h] * 3, 2, device)
    f = lambda u: plan.trusted(u)[1]
    pull = lambda s: torch.func.vjp(f, x)[1](s)[0]
    # Derivative of a linear pullback w.r.t. the seed is the slope row.
    expected = torch.stack((2*z-2, 2-4*z, 2*z), dim=1) / h
    result = pull(seed)
    assert torch.equal(result, torch.zeros_like(x))
    grad, = torch.autograd.grad(result.sum(), seed)
    torch.testing.assert_close(grad, expected, rtol=0., atol=0.)
    reverse = torch.func.grad(lambda s: pull(s).sum())(seed.detach())
    torch.testing.assert_close(reverse, expected, rtol=0., atol=0.)
    for column in range(3):
        direction = torch.zeros_like(seed)
        direction[:, column] = 1.
        _, tangent = torch.func.jvp(pull, (seed,), (direction,))
        torch.testing.assert_close(tangent, expected[:, column], rtol=0., atol=0.)


def test_seed_jacobian_retains_parameter_derivative(device):
    plan = _LocalBasis([0.] * 3 + [1.] * 3, 2, device)
    x = torch.tensor([0., .25, .5, 1.], dtype=torch.double, device=device, requires_grad=True)
    seed = x.new_full((4, 3), torch.finfo(torch.double).max, requires_grad=True)
    value = plan.trusted(x)[1]
    pull, = torch.autograd.grad(value, x, seed, create_graph=True)
    slopes, = torch.autograd.grad(pull.sum(), seed, create_graph=True)
    for column, curvature in enumerate((2., -4., 2.)):
        mixed, = torch.autograd.grad(slopes[:, column].sum(), x, retain_graph=True)
        assert torch.equal(mixed, torch.full_like(x, curvature))


@pytest.mark.parametrize("p,bits", [(2, 60), (4, 20)])
def test_seed_reverse_full_rows_across_product_range(device, p, bits):
    from fractions import Fraction
    from math import comb

    # Form the complete Bernstein slope row exactly before rounding.
    t = Fraction(1, 2**bits)
    lower = [comb(p-1, i) * t**i * (1-t)**(p-1-i) for i in range(p)]
    slopes = [p * (a-b) for a, b in zip([0] + lower, lower + [0])]
    for h, exponents in [(2.**-900, [-1074, -1022, -1020, -1017, -1016, -1015, -1000]),
                         (2.**960, [960, 1022, 1023])]:
        for sign in (1, -1):
            # Reflect the domain about zero to retain offsets below one ULP at h.
            ends = (0., h) if sign == 1 else (-h, 0.)
            k = [ends[0]] * (p+1) + [ends[1]] * (p+1)
            plan = _LocalBasis(k, p, device)
            v = [s * 2.**e for e in exponents for s in (1, -1)]
            x = torch.full((len(v),), sign * float(t) * h, dtype=torch.double, device=device)
            seed = x.new_tensor([list(range(1, p+2))] * len(v), requires_grad=True)
            direction = x.new_tensor(v)
            row = slopes if sign == 1 else [-d for d in reversed(slopes)]
            target = x.new_tensor([[float(d * Fraction(w) / Fraction(h)) for d in row] for w in v])
            pull = lambda s: torch.func.vjp(lambda u: plan.trusted(u)[1], x)[1](s)[0]
            direct, = torch.autograd.grad(pull(seed), seed, direction)
            functional = torch.func.grad(lambda s: (pull(s) * direction).sum())(seed.detach())
            for result in (direct, functional):
                torch.testing.assert_close(result, target, rtol=0., atol=0.)


def test_large_seed_directions(device):
    h = 2.**-1022
    plan = _LocalBasis([0.] * 3 + [h] * 3, 2, device)
    x = torch.tensor([h, h/2, 0., h/4], device=device, dtype=torch.double)
    pull = lambda s: torch.func.vjp(lambda u: plan.trusted(u)[1], x)[1](s)[0]
    expected = x.new_tensor([2., 1., 2., 2./h])
    for large in (4., torch.finfo(torch.double).max):
        direction = x.new_tensor([[large, 0., h], [0., large, h], [0., h, large], [0., 0., 4.]])
        for track in (False, True):
            seed = x.new_full((4, 3), large, requires_grad=track)
            _, result = torch.func.jvp(pull, (seed,), (direction,))
            torch.testing.assert_close(result, expected, rtol=0., atol=0.)


def test_nonuniform_seed_reverse_near_break(device):
    from fractions import Fraction

    knots = [-2.] * 4 + [0.] * 3 + [1.] * 2 + [4.] * 4
    plan = _LocalBasis(knots, 3, device)
    z = Fraction(1) - Fraction(1, 2**53)
    # On [0,1) the quadratic Bernstein factors have support widths 1,1,4.
    a, b, c = (1-z)**2, 2*z*(1-z), z**2/4
    slopes = [-3*a, 3*(a-b), 3*(b-c), 3*c]
    maximum = torch.finfo(torch.double).max
    weights = [sign * scale * maximum for sign in (1, -1) for scale in (1., .875, .5)]
    x = torch.full((len(weights),), float(z), dtype=torch.double, device=device)
    expected = x.new_tensor([[float(Fraction(w)*d) for d in slopes] for w in weights])
    pull = lambda s: torch.func.vjp(lambda u: plan.trusted(u)[1], x)[1](s)[0]
    for base in (0., 1.):
        seed = x.new_full(expected.shape, base, requires_grad=True)
        v = x.new_tensor(weights)
        direct, = torch.autograd.grad(pull(seed), seed, v)
        functional = torch.func.grad(lambda s: (pull(s) * v).sum())(seed.detach())
        for result in (direct, functional):
            torch.testing.assert_close(result, expected, rtol=8*np.finfo(float).eps, atol=0.)


@pytest.mark.parametrize("p", [2, 3, 4])
def test_minimum_seed_direction_on_subnormal_span(device, p):
    from math import comb

    h = 2.**-1024
    plan = _LocalBasis([0.] * (p+1) + [h] * (p+1), p, device)
    # Cover each column and both signs at the first two subnormal
    # magnitudes. The cubic quarter row is [-27, 9, 15, 3] / (16*h).
    cases = [(z, base, v) for z in (0., .25, .5, .75, 1.) for base in (0., 1., -1.)
             for v in (2.**-1074, -2.**-1074, 2.**-1073, -2.**-1073)]
    z, base, v = torch.tensor(cases, dtype=torch.double, device=device).unbind(1)
    # CUDA scalar division can overflow 1/h. Divide the exact dyadic inputs
    # on the host before transferring the finite reference ratios.
    ratio = v.new_tensor([direction / h for _, _, direction in cases])
    assert torch.isfinite(ratio).all()
    x = z * h
    lower = [comb(p-1, j) * z**j * (1-z)**(p-1-j) for j in range(p)]
    zero = torch.zeros_like(z)
    pull = lambda s: torch.func.vjp(lambda u: plan.trusted(u)[1], x)[1](s)[0]
    seed = base[:, None].repeat(1, p+1)
    for j, (a, b) in enumerate(zip([zero] + lower, lower + [zero])):
        direction = torch.zeros_like(seed)
        direction[:, j] = v
        tangent = torch.func.jvp(pull, (seed,), (direction,))[1]
        torch.testing.assert_close(tangent, p * (a-b) * ratio, rtol=0., atol=0.)


@pytest.mark.parametrize("h,v", [(2.**-1024, 1.), (2.**-1022, 4.), (.75, np.finfo(float).max)])
def test_seed_reverse_finite_when_intermediate_exceeds_range(device, h, v):
    from fractions import Fraction

    # The midpoint slope magnitude is 3/(4h). Dividing v by h first
    # overflows, including on the ordinary span of width 3/4.
    plan = _LocalBasis([0.] * 4 + [h] * 4, 3, device)
    x = torch.full((2,), h/2, device=device, dtype=torch.double)
    pull = lambda s: torch.func.vjp(lambda u: plan.trusted(u)[1], x)[1](s)[0]
    seed = x.new_ones((2, 4), requires_grad=True)
    # Round the exact derivative once. CUDA scalar division may form 1/h first.
    amplitude = float(Fraction(3, 4) * Fraction(v) / Fraction(h))
    target = x.new_tensor([[-amplitude, -amplitude, amplitude, amplitude],
                           [amplitude, amplitude, -amplitude, -amplitude]])
    v = x.new_tensor([v, -v])
    assert torch.isfinite(target).all()
    value = pull(seed)
    assert torch.equal(value, torch.zeros_like(value))
    direct, = torch.autograd.grad(value, seed, v)
    functional = torch.func.grad(lambda s: (pull(s) * v).sum())(seed.detach())
    for result in (direct, functional):
        torch.testing.assert_close(result, target, rtol=0., atol=0.)


def test_reverse_derivative_jet_mixed_orders(device):
    # The last Bernstein basis is x**4, so the factorials are exact.
    plan = _LocalBasis([0.] * 5 + [1.] * 5, 4, device)
    x = torch.tensor([0., .25, .5, 1.], device=device, dtype=torch.double, requires_grad=True)
    seed = x.new_ones((4, 5), requires_grad=True)
    y = (plan.trusted(x)[1] * seed).sum()
    for expected in (4*x**3, 12*x**2, 24*x, torch.full_like(x, 24.)):
        y, = torch.autograd.grad(y.sum(), x, create_graph=True)
        mixed, = torch.autograd.grad(y.sum(), seed, retain_graph=True)
        torch.testing.assert_close(mixed[:, -1], expected, rtol=0., atol=0.)


def test_seed_reverse_unequal_support_widths(device):
    h = .75
    knots = [-2*h] * 3 + [0.] * 2 + [h] + [4*h] * 3
    plan = _LocalBasis(knots, 2, device)
    x = torch.tensor([.75*h], device=device, dtype=torch.double)
    seed = x.new_ones((1, 3), requires_grad=True)
    v = torch.full_like(x, torch.finfo(torch.double).max)
    # Linear factors 1/4 and 3/4 have widths h and 4h respectively.
    expected = x.new_tensor([[-2/3, 1/6, 1/2]]) * v
    pull = lambda s: torch.func.vjp(lambda u: plan.trusted(u)[1], x)[1](s)[0]
    direct, = torch.autograd.grad(pull(seed), seed, v)
    functional = torch.func.grad(lambda s: (pull(s) * v).sum())(seed.detach())
    for result in (direct, functional):
        torch.testing.assert_close(result, expected, rtol=4*np.finfo(float).eps, atol=0.)
