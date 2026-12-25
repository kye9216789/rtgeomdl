"""Independent equality-constrained QR checks near clamped boundaries."""

import numpy as np
import pytest

import rtgeomdl as rt

BSpline = pytest.importorskip("scipy.interpolate").BSpline


def constrained_map(t, k, degree, pin, w, lam):
    n = len(k) - degree - 1
    spline = BSpline(k, np.eye(n), degree)
    a = spline(t)
    if pin:
        q, r = np.linalg.qr(a[[0, -1]].T, mode="complete")
        particular = q[:, :2] @ np.linalg.solve(r[:2].T, np.eye(len(t))[[0, -1]])
        z = q[:, 2:]
    else:
        particular = np.zeros((n, len(t)))
        z = np.eye(n)
    sw = np.sqrt(w)[:, None]
    design = a * sw
    rhs = np.diag(sw[:, 0])
    if lam and degree == 2:
        knots = np.unique(k)
        penalty = (
            spline((knots[:-1] + knots[1:]) / 2, nu=2)
            * np.sqrt(lam * np.diff(knots))[:, None]
        )
    elif lam and degree == 3:
        # On simple cubic spans the second derivative is linear. Integrate
        # its constant and centered linear components without sampling nodes.
        knots = np.unique(k)
        left, right = spline(knots[:-1], 2), spline(knots[1:], 2)
        scale = np.sqrt(lam * np.diff(knots))[:, None]
        penalty = np.vstack((scale * (left + right) / 2, scale * (left - right) / np.sqrt(12)))
    if lam and degree in (2, 3):
        design = np.vstack((design, penalty))
        rhs = np.pad(rhs, ((0, len(penalty)), (0, 0)))
    q, r = np.linalg.qr(design @ z)
    return particular + z @ np.linalg.solve(r, q.T @ (rhs - design @ particular))


@pytest.mark.parametrize("side", ["left", "right", "both"])
@pytest.mark.parametrize(
    "square,pin,weighted",
    [
        (True, True, False),
        (False, True, False),
        (False, True, True),
        (False, False, False),
    ],
)
def test_offset_endpoint_rows(side, square, pin, weighted):
    k = np.array([0.0, 0.0, 1e-12, 0.75, 1.0, 1.0])
    t = np.r_[5e-13, 2e-12, np.linspace(0.2, 0.6, 1 if square else 6), 1.0]
    if side == "right":
        t, k = 1 - t[::-1], 1 - k[::-1]
    if side == "both":
        k[-3] = 1 - 1e-12
        t[-1] = 1 - 7.5e-13
    w = np.ones(len(t))
    if weighted:
        w = np.linspace(0.1, 1.0, len(t))
        w[[0, 3, -1]] = 0.0
    plan = rt.CurveLsqDiffPlan(t, k, 1, 4, w, pin)
    a = BSpline.design_matrix(t, k, 1).toarray()
    op = constrained_map(t, k, 1, pin, w, 0.0)
    x = np.column_stack((np.arange(len(t)), np.sin(np.arange(len(t)))))
    y = plan.solve(x)
    if pin:
        np.testing.assert_allclose((a @ y)[[0, -1]], x[[0, -1]], atol=2e-13, rtol=2e-13)
    np.testing.assert_allclose(y, op @ x, atol=5e-13, rtol=5e-13)
    np.testing.assert_allclose(plan.vjp(np.eye(4)), op.T, atol=5e-13, rtol=5e-13)


def test_offset_rank_deficient():
    t = np.r_[5e-13, 2e-12, np.linspace(0.2, 0.6, 6), 1.0]
    k = np.array([0.0, 0.0, 1e-12, 0.75, 1.0, 1.0])
    with pytest.raises(ValueError):
        rt.CurveLsqDiffPlan(t, k, 1, 4, np.zeros(len(t)))


def test_offset_pins_are_independent_of_endpoint_weights():
    t = np.r_[5e-13, 2e-12, np.linspace(0.2, 0.6, 6), 1.0]
    k = np.array([0.0, 0.0, 1e-12, 0.75, 1.0, 1.0])
    x = np.arange(len(t), dtype=float)[:, None] + 1
    y = rt.CurveLsqDiffPlan(t, k, 1, 4)
    weights = np.ones(len(t))
    weights[[0, -1]] = 1e100
    heavy = rt.CurveLsqDiffPlan(t, k, 1, 4, weights)
    np.testing.assert_allclose(heavy.solve(x), y.solve(x), atol=2e-13, rtol=2e-13)
    np.testing.assert_allclose(
        heavy.vjp(np.eye(4)), y.vjp(np.eye(4)), atol=2e-13, rtol=2e-13
    )


def test_offset_quadratic_fairness_and_surface_transpose():
    t = np.r_[3e-13, 7e-13, 2e-12, np.linspace(0.1, 0.85, 8), 1.0]
    k = np.array([0.0, 0.0, 0.0, 1e-12, 0.4, 1.0, 1.0, 1.0])
    lam = 1e-38  # integral of squared second derivatives scales with span**-3
    w = np.linspace(0.2, 2.0, len(t))
    plan = rt.CurveLsqDiffPlan(t, k, 2, 5, w, True, lam)
    op = constrained_map(t, k, 2, True, w, lam)
    rng = np.random.default_rng(243)
    x = rng.normal(size=(len(t), 3))
    np.testing.assert_allclose(plan.solve(x), op @ x, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(plan.vjp(np.eye(5)), op.T, atol=1e-12, rtol=1e-12)
    v = np.linspace(0.0, 1.0, 7)
    kv = np.array([0.0, 0.0, 0.5, 1.0, 1.0])
    surf = rt.SurfaceLsqDiffPlan(t, v, k, kv, 2, 1, 5, 3, True, lam)
    a = constrained_map(t, k, 2, True, np.ones(len(t)), lam)
    b = constrained_map(v, kv, 1, True, np.ones(len(v)), 0.0)
    grid = rng.normal(size=(len(t), len(v), 2))
    seed = rng.normal(size=(5, 3, 2))
    np.testing.assert_allclose(
        surf.solve(grid),
        np.einsum("im,jn,mnd->ijd", a, b, grid),
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        surf.vjp(seed), np.einsum("im,jn,ijd->mnd", a, b, seed), atol=1e-12, rtol=1e-12
    )


def test_offset_auto_parameters_directional_derivative():
    # Chord parameters start at zero, halfway across the first knot span.
    k = np.array([-5e-13, -5e-13, 5e-13, 0.75, 1.0, 1.0])
    rng = np.random.default_rng(243)
    x = np.column_stack((np.arange(9.0), rng.normal(size=9)))
    tangent = rng.normal(size=x.shape)
    seed = rng.normal(size=(4, 2))
    plan, _ = rt.CurveLsqDiffPlan.from_points(x, 1, 4, custom_knots=k)
    grad = plan._vjp_full(x, seed, custom_knots=True)

    def loss(data):
        chord = np.linalg.norm(np.diff(data, axis=0), axis=1)
        t = np.r_[0.0, np.cumsum(chord)]
        t /= t[-1]
        op = constrained_map(t, k, 1, True, np.ones(len(t)), 0.0)
        return np.sum(seed * (op @ data))

    h = 2.0**-17
    fd = (loss(x + h * tangent) - loss(x - h * tangent)) / (2 * h)
    np.testing.assert_allclose(np.sum(grad * tangent), fd, rtol=2e-8, atol=2e-9)


@pytest.mark.parametrize("shift", [0.0, 32.0, 256.0])
@pytest.mark.parametrize("offset", [False, True])
def test_cubic_fairness_on_translated_short_spans(shift, offset):
    h = 2.0**-40
    k = shift + np.r_[np.zeros(4), h, 0.25, 0.75, 1 - h, np.ones(4)]
    edge = np.linspace(h / 2, h, 5)
    t = shift + np.r_[edge, np.arange(1, 16) / 16, 1 - edge[::-1]]
    if not offset:
        t[0], t[-1] = shift, shift + 1
    lam = 0.13 * h**3
    ref = constrained_map(t, k, 3, True, np.ones(len(t)), lam)
    plan = rt.CurveLsqDiffPlan(t, k, 3, 8, None, True, lam)
    np.testing.assert_allclose(plan.solve(np.eye(len(t))), ref, rtol=0, atol=5e-14)
    np.testing.assert_allclose(plan.vjp(np.eye(8)), ref.T, rtol=0, atol=5e-14)
