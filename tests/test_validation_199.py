import math
from fractions import Fraction

import numpy as np
import pytest

from rtgeomdl import NurbsCurve


@pytest.mark.parametrize("order", [1024, 1025])
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("with_out", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_derivative_batch_order_boundary(order, side, with_out, empty):
    # A C^-1 knot makes evaluating the requested side observable in both rows.
    curve = NurbsCurve(1, [[0.0], [1.0], [10.0], [13.0]], [0, 0, 0.5, 0.5, 1, 1])
    params = np.array([] if empty else [0.5])
    shape = (len(params), order + 1, 1)
    out = np.full(shape, np.nan) if with_out else None
    if order == 1025:
        with pytest.raises(ValueError, match="maximum supported order"):
            curve.eval_ders_batch(params, order, side=side, out=out)
        if with_out:
            assert np.isnan(out).all()
        return

    result = curve.eval_ders_batch(params, order, side=side, out=out)
    assert result.shape == shape
    assert result.dtype == np.float64
    if with_out:
        assert result is out
    expected = np.zeros(shape)
    if not empty:
        expected[0, :2, 0] = [1, 2] if side == "left" else [10, 6]
    np.testing.assert_array_equal(result, expected)


def test_short_rational_span_bounds_at_axis_extrema():
    torch = pytest.importorskip("torch")
    from numpy.polynomial import Polynomial
    from rtgeomdl.optim import ConvexHullBounds

    # Encode (3t² - 2t³, 3(4t³ - 3t⁴)) as a rational Bernstein segment by
    # multiplying each numerator by the common denominator 1 + t/16.
    degree = 5
    width = 2.0**-15
    duration = 2.0
    polynomials = [Polynomial([0, 0, 3, -2]), Polynomial([0, 0, 0, 12, -9])]
    weights = [1 + Fraction(i, 16 * degree) for i in range(degree + 1)]
    control = np.zeros((2 * degree + 1, 2))
    for axis, polynomial in enumerate(polynomials):
        numerator = polynomial * Polynomial([1, 1 / 16])
        for i in range(degree + 1):
            bernstein = sum(
                Fraction(float(power)) * Fraction(math.comb(i, k), math.comb(degree, k))
                for k, power in enumerate(numerator.coef[:i + 1])
            )
            control[i, axis] = float(bernstein / weights[i])
    np.testing.assert_array_equal(control[degree], [1.0, 3.0])
    control[degree + 1:] = control[degree]
    weights += [weights[-1]] * degree
    knots = np.repeat([0.0, width, 1.0], [degree + 1, degree, degree + 1])
    limits = [[7.0, 11.0], [13.0, 17.0], [19.0, 23.0]]
    bounds = ConvexHullBounds(knots, degree, [-2, -3], [2, 3], *limits[:2],
                              j_max=limits[2], dtype=torch.float64)
    violations = bounds.violations(
        torch.from_numpy(control), duration,
        torch.tensor([float(weight) for weight in weights], dtype=torch.float64),
    )

    for k, (name, limit) in enumerate(zip(("vel", "acc", "jerk"), limits, strict=True), 1):
        rows = violations[name].detach().numpy().reshape(-1, 2)
        assert rows.shape == (2 * (degree - k) + 1, 2)
        assert np.isfinite(rows).all()
        for axis, polynomial in enumerate(polynomials):
            derivative = polynomial.deriv(k)
            extrema = [0.0, 1.0]
            extrema.extend(
                float(root.real) for root in derivative.deriv().roots()
                if root.imag == 0.0 and 0.0 < root.real < 1.0
            )
            rate = (1 / (width * duration)) ** k
            reported = rows[:degree - k + 1, axis].max() + limit[axis]
            expected = abs(derivative(extrema)) * rate
            # Small local power polynomials and dyadic time conversion. Allow
            # rounding at the derivative's peak scale, including exact zeros.
            rounding = 128 * np.finfo(np.float64).eps * expected.max()
            assert np.all(reported + rounding >= expected), (name, axis, extrema, reported, expected)
            long_reported = rows[degree - k:, axis] + limit[axis]
            assert np.all(long_reported >= -rounding)
            # Beyond the shared junction, the second segment is exactly constant.
            np.testing.assert_allclose(long_reported[1:], 0.0, rtol=0.0, atol=1e-12)
