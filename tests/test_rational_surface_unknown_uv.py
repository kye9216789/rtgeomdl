"""Cold joint UV recovery on unit-scale revolution patches (RTGEOMDL-167)."""

import numpy as np
import pytest
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import rtgeomdl as rt
from test_rational_surface_recovery import _constructed, _samples, _xyz


def _evaluator(surface):
    """Independent homogeneous evaluation on the supplied unit knot domains."""
    net = surface.ctrlpts
    nu, nv = net.shape[:2]
    bu = BSpline(surface.knots_u, np.eye(nu), surface.degree_u, extrapolate=False)
    bv = BSpline(surface.knots_v, np.eye(nv), surface.degree_v, extrapolate=False)
    w = surface.weights.reshape(nu, nv, 1)
    assert np.all(np.isfinite(w) & (w > 0))
    hom = np.concatenate((net * w, w), axis=-1)

    def evaluate(uv, *, derivatives=False):
        u, v = uv.T
        a, b = bu(u), bv(v)
        h = np.einsum("ni,nj,ijc->nc", a, b, hom)
        p = h[:, :3] / h[:, 3:]
        if not derivatives:
            return p
        du = np.einsum("ni,nj,ijc->nc", bu(u, nu=1), b, hom)
        dv = np.einsum("ni,nj,ijc->nc", a, bv(v, nu=1), hom)
        jac = [(d[:, :3] - p * d[:, 3:]) / h[:, 3:] for d in (du, dv)]
        return p, np.stack(jac, axis=-1)

    return evaluate


def _forward(evaluate, targets):
    """Feasible upper bounds only. Retry unresolved points near folds and seams."""
    grid = np.stack(
        np.meshgrid(np.linspace(0, 1, 100), np.linspace(0, 1, 95)), axis=-1
    ).reshape(-1, 2)
    indices = cKDTree(evaluate(grid)).query(targets, k=5)[1]
    best = np.full(len(targets), np.inf)
    for seed in indices.T:
        active = np.flatnonzero(best >= 1e-12)
        uv = grid[seed[active]]
        for _ in range(15):
            if not len(active):
                break
            p, jac = evaluate(uv, derivatives=True)
            residual = p - targets[active]
            best[active] = np.minimum(best[active], np.linalg.norm(residual, axis=1))
            # Limit steps to less than a quarter-circle span and stay feasible.
            step = (np.linalg.pinv(jac) @ residual[..., None])[..., 0]
            uv = np.clip(uv - np.clip(step, -0.15, 0.15), 0, 1)
            keep = best[active] >= 1e-12
            active, uv = active[keep], uv[keep]
    return best.max()


def _reverse_lower(shape, points):
    """Lower bounds in the radial-height plane, ignoring angular extent."""
    x, y, z = points.T
    rho = np.hypot(x, y)
    if shape == "torus":
        return np.abs(np.hypot(rho - 2, z) - 0.7)
    if shape == "cone":
        return np.abs(rho + z / 2 - 1) / np.sqrt(1.25)
    assert shape == "revolved"
    # z = v + v². Extend the radius constantly outside the height interval.
    # |dr/dz| = |(2 - 5v)/(1 + 2v)| <= 2, so rho - r(z) is sqrt(5)-Lipschitz.
    v = (np.sqrt(1 + 4 * np.clip(z, 0, 2)) - 1) / 2
    return np.abs(rho - (1 + 2 * v - 2.5 * v**2)) / np.sqrt(5)


def _interior(shape):
    # Offset the middle latitude from the training grid, including at u = 1/2.
    u = np.linspace(0.025, 0.975, 33)
    v = np.linspace(0.03, 0.97, 29)
    v[len(v) // 2] += 0.01
    return _xyz(shape, u[:, None], v).reshape(-1, 3)


def _unit_samples(nu, nv):
    return np.stack(
        np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij"),
        axis=-1,
    ).reshape(-1, 2)


@pytest.mark.parametrize("shape", ["cone", "torus", "revolved"])
def test_unknown_uv_distance_controls(shape):
    evaluate = _evaluator(_constructed(shape))
    targets = _interior(shape)
    assert _forward(evaluate, targets) < 1e-11
    u, v, points = _samples(shape, True)
    observed = evaluate(np.column_stack((u, v)))
    np.testing.assert_allclose(observed, points, atol=1e-13, rtol=0)
    assert _reverse_lower(shape, observed).max() < 1e-13
    # A displaced patch must fail both directions, even with free UV.
    shift = np.array([0.0, 0.0, 0.05])
    assert _reverse_lower(shape, observed + shift).max() > 0.01
    assert _forward(evaluate, targets[::100] - shift) > 0.01


@pytest.mark.parametrize(
    "shape,sample",
    [
        ("cone", "cloud"),
        ("torus", "cloud"),
        ("revolved", "cloud"),
        ("torus", "grid"),
        ("revolved", "rigid_cloud"),
    ],
)
def test_unknown_uv_recovery(shape, sample):
    ref = _constructed(shape)
    _, _, points = _samples(shape, sample != "grid")
    targets = _interior(shape)
    rotation, offset = np.eye(3), np.zeros(3)
    if sample == "rigid_cloud":
        rotation = np.array([[0.0, -1.0, 0.0], [0.6, 0.0, -0.8], [0.8, 0.0, 0.6]])
        offset = np.array([3.0, -7.0, 4.0])
        points = points @ rotation.T + offset
        targets = targets @ rotation.T + offset

    result = rt.fit_rational_surface(
        np.ascontiguousarray(points),
        ref.degree_u,
        ref.degree_v,
        *ref.ctrlpts.shape[:2],
        knots_u=ref.knots_u,
        knots_v=ref.knots_v,
        reparameterize=True,
        max_iter=60,
        tol=1e-13,
    )
    evaluate = _evaluator(result.surface)
    observed = evaluate(np.column_stack((result.params_u, result.params_v)))
    reverse_points = (evaluate(_unit_samples(41, 37)) - offset) @ rotation
    assert np.isfinite(observed).all()
    assert np.isfinite(reverse_points).all()
    observed_residuals = _reverse_lower(shape, (observed - offset) @ rotation)
    reverse_residuals = _reverse_lower(shape, reverse_points)
    for residuals in (observed_residuals, reverse_residuals):
        assert np.isfinite(residuals).all()
        assert residuals.max() < 1e-9
    # Include finite-patch bounds that the radial-height residual omits.
    if shape in ("cone", "revolved"):
        z = reverse_points[:, 2]
        assert np.max(np.abs(z - np.clip(z, 0, 2))) < 1e-9
    if shape == "revolved":
        assert reverse_points[:, :2].min() > -1e-9
    forward = _forward(evaluate, targets)
    assert np.isfinite(forward) and forward < 1e-9, forward


@pytest.mark.parametrize("budget", [1, 2, 5, 9])
def test_revolution_initialization_shares_joint_iteration_budget(budget):
    ref = _constructed("revolved")
    _, _, points = _samples("revolved", False)
    result = rt.fit_rational_surface(
        points,
        ref.degree_u,
        ref.degree_v,
        *ref.ctrlpts.shape[:2],
        knots_u=ref.knots_u,
        knots_v=ref.knots_v,
        reparameterize=True,
        max_iter=budget,
        tol=1e-13,
    )
    assert 0 <= result.iterations <= budget
    if budget <= 2:
        assert not result.converged
    if budget == 9:
        assert result.max_error < 1e-9


def _sphere_errors(surface, rotation, center):
    evaluate = _evaluator(surface)
    # Phase-shifted interior holdouts include the gap in the missing disk.
    u = (np.arange(41) + 0.33) / 41
    v = (np.arange(37) + 0.71) / 37
    targets = _xyz("sphere", u[:, None], v).reshape(-1, 3) @ rotation.T + center
    grid = _unit_samples(101, 99)
    radial = np.abs(np.linalg.norm(evaluate(grid) - center, axis=1) - 1)
    return _forward(evaluate, targets), radial.max()


@pytest.mark.parametrize(
    "case", ["exact", "masked_cloud", "translated_tiny", "translated_seam"]
)
def test_unknown_uv_sphere_coverage(case):
    # RTGEOMDL-168. A converged spherical locus can still miss an interior cap.
    ref = _constructed("sphere")
    rotation = Rotation.from_rotvec([1.7, 0.1, -2.3]).as_matrix()
    center = np.array([-11.0, -3.0, 7.0])
    if case == "exact":
        surface = rt.NurbsSurface(
            ref.degree_u,
            ref.degree_v,
            ref.ctrlpts @ rotation.T + center,
            ref.knots_u,
            ref.knots_v,
            ref.weights.reshape(ref.ctrlpts.shape[:2]),
        )
    else:
        u, v, draw = np.random.default_rng(
            168 if case == "translated_seam" else 2531
        ).uniform(size=(3, 1900))
        keep = ((u - 0.35) ** 2 + (v - 0.65) ** 2 > 0.13**2) & (draw < 0.35 + 0.65 * v)
        points = _xyz("sphere", u[keep], v[keep]) @ rotation.T + center
        if case.startswith("translated_"):
            points = (points - center) * 1e-5 + 1e4
        masked = np.vstack((points, [[1e308] * 3, [-1e308] * 3]))
        result = rt.fit_rational_surface(
            masked,
            ref.degree_u,
            ref.degree_v,
            *ref.ctrlpts.shape[:2],
            knots_u=ref.knots_u,
            knots_v=ref.knots_v,
            point_weights=np.r_[np.ones(len(points)), 0.0, 0.0],
            reparameterize=True,
            max_iter=60,
            tol=1e-13,
        )
        surface = result.surface
        if case.startswith("translated_"):
            assert not result.converged and result.iterations < 60
    if case.startswith("translated_"):
        # Compare the represented net in radius units. Allow for input and
        # control quantization at the translation, including near the poles.
        surface = rt.NurbsSurface(
            2,
            2,
            (surface.ctrlpts - 1e4) / 1e-5,
            ref.knots_u,
            ref.knots_v,
            surface.weights.reshape(ref.ctrlpts.shape[:2]),
        )
        forward, radial = _sphere_errors(surface, rotation, np.zeros(3))
        assert max(forward, radial) * 1e-5 < 1e-9, (forward, radial)
        return
    forward, radial = _sphere_errors(surface, rotation, center)
    assert forward < 1e-9 and radial < 1e-9, (forward, radial)
