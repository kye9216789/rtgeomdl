"""Independent QR checks for the two fixed-plan resident controls."""

import numpy as np
import pytest

import rtgeomdl as rt

BSpline = pytest.importorskip("scipy.interpolate").BSpline


def qr_map(t, k, pin, lam, weights=None):
    """Cubic LSQ map via augmented QR with explicit endpoint elimination."""
    n = len(k) - 4
    spline = BSpline(k, np.eye(n), 3)
    sw = np.ones(len(t)) if weights is None else np.sqrt(weights)
    a = spline(t) * sw[:, None]
    rhs = np.diag(sw)
    if lam:
        # Two Gauss nodes integrate squared piecewise-linear second derivatives.
        lo, hi = np.unique(k)[:-1], np.unique(k)[1:]
        half = (hi - lo) / 2
        nodes = (lo + hi) / 2 + np.array([[-1], [1]]) * half / np.sqrt(3)
        penalty = spline(nodes, nu=2) * np.sqrt(lam * half)[None, :, None]
        a = np.vstack((a, penalty.reshape(-1, n)))
        rhs = np.pad(rhs, ((0, len(a) - len(t)), (0, 0)))
    out = np.zeros((n, len(t)))
    active = slice(None)
    if pin:
        active = slice(1, -1)
        out[0, 0] = out[-1, -1] = 1
        rhs -= a @ out
    q, r = np.linalg.qr(a[:, active])
    out[active] = np.linalg.solve(r, q.T @ rhs)
    return out


@pytest.mark.parametrize(
    "pin,lam", [(False, 0.0), (True, 0.0), (True, 0.001), (False, 0.001)]
)
def test_curve_fixed_map(pin, lam):
    t = np.linspace(0, 1, 31) ** 1.4
    k = np.r_[np.zeros(4), 0.17, 0.6, np.ones(4)]
    w = np.linspace(0.25, 2, len(t))
    w[4::5] = 0
    plan = rt.CurveLsqDiffPlan(t, k, 3, 6, w, pin, lam)
    a = qr_map(t, k, pin, lam, w)
    rng = np.random.default_rng(215)
    x = rng.normal(size=(31, 7))
    g = rng.normal(size=(6, 7))
    np.testing.assert_allclose(plan.vjp(np.eye(6)).T, a, atol=1e-13, rtol=1e-12)
    np.testing.assert_allclose(plan.solve(x), a @ x, atol=1e-13, rtol=1e-12)
    np.testing.assert_allclose(plan.vjp(g), a.T @ g, atol=1e-13, rtol=1e-12)


def test_curve_rank_and_translation():
    k = np.r_[np.zeros(4), np.ones(4)]
    with pytest.raises(ValueError):
        rt.CurveLsqDiffPlan(np.zeros(10), k, 3, 4, pin_endpoints=False)
    t = np.linspace(0, 1, 32) ** 64
    plan = rt.CurveLsqDiffPlan(t, k, 3, 4, pin_endpoints=False)
    # Clustered samples yield design condition number ~1.1e3.
    a = qr_map(t, k, False, 0.0)
    np.testing.assert_allclose(plan.vjp(np.eye(4)).T, a, atol=1e-10, rtol=1e-11)
    x = np.full((len(t), 3), float(np.finfo("f").max))
    np.testing.assert_array_equal(plan.solve(x), x[:4])
    with pytest.raises(ValueError):
        plan.solve(x * np.nan)


@pytest.mark.parametrize("pin,lam", [(False, 0.0), (True, 0.0), (True, 0.001)])
def test_rectangular_fixed_map(pin, lam):
    u, v = np.linspace(0, 1, 13) ** 1.2, np.linspace(0, 1, 19) ** 1.7
    ku, kv = (
        np.r_[np.zeros(4), 0.4, np.ones(4)],
        np.r_[np.zeros(4), 0.15, 0.55, np.ones(4)],
    )
    plan = rt.SurfaceLsqDiffPlan(u, v, ku, kv, 3, 3, 5, 6, pin, lam)
    a, b = qr_map(u, ku, pin, lam), qr_map(v, kv, pin, lam)
    rng = np.random.default_rng(216)
    x = rng.normal(size=(13, 19, 3))
    g = rng.normal(size=(5, 6, 3))
    np.testing.assert_allclose(
        plan.solve(x), np.einsum("im,jn,mnd->ijd", a, b, x), atol=2e-13, rtol=2e-12
    )
    np.testing.assert_allclose(
        plan.vjp(g), np.einsum("im,jn,ijd->mnd", a, b, g), atol=2e-13, rtol=2e-12
    )
