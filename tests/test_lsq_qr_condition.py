"""Shifted endpoint, duplicated upper bidiagonal design with known inverse."""

import numpy as np
import pytest

import rtgeomdl as rt


def design(n, a):
    k = np.r_[0.0, 0.0, np.arange(1, n + 1) / 128, 1.0, 1.0]
    samples = a * k[2:-2] + (1 - a) * k[3:-1]
    t = np.r_[1e-14, np.repeat(samples, 2), 1.0]
    return t, k


@pytest.mark.parametrize("n", [29, 40, 80])
def test_shifted_qr_rejects_growth_despite_equal_diagonals(n):
    # Removing duplicate rows gives A = .25 I + .75 S. The first row
    # of A^-1 has absolute sum 2*(3**n - 1), and ||A||_inf = 1.
    t, k = design(n, 0.25)
    with pytest.raises(rt.SingularSystemError, match="rcond"):
        rt.CurveLsqDiffPlan(t, k, 1, n + 2, None, True)


@pytest.mark.parametrize("n", [6, 20, 28])
def test_shifted_qr_accepts_below_condition_limit(n):
    # n=28 is on the accepted side of the existing 1e-14 rcond limit.
    # No forward accuracy claim for this nearly singular problem.
    t, k = design(n, 0.25)
    rt.CurveLsqDiffPlan(t, k, 1, n + 2, None, True)


@pytest.mark.parametrize("n", [6, 20, 40, 80])
def test_shifted_qr_normal_solution_and_first_control_pullback(n):
    a = 0.75
    t, k = design(n, a)
    plan = rt.CurveLsqDiffPlan(t, k, 1, n + 2, None, True)
    rhs = np.r_[0.0, np.ones(2 * n - 2), a, a, 0.0]
    beta = 128 * t[0]
    expected = np.r_[-beta / (1 - beta), np.ones(n), 0.0]
    # The inverse row sums are bounded by 2. Allow roundoff in the
    # rotations, endpoint reconstruction and geometric coefficients.
    tol = 16 * np.finfo(float).eps
    np.testing.assert_allclose(plan.solve(rhs[:, None])[:, 0], expected, atol=tol, rtol=tol)
    seed = np.zeros((n + 2, 1))
    seed[1] = 1
    # Each pair contributes its mean. Eliminate the last pinned value.
    row = (-(1 - a) / a) ** np.arange(n) / a
    pullback = np.r_[0.0, np.repeat(row / 2, 2), -(1 - a) * row[-1]]
    np.testing.assert_allclose(plan.vjp(seed)[:, 0], pullback, atol=tol, rtol=tol)
