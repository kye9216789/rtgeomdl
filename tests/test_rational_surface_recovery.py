"""Independent analytic oracles for rational surface fitting (RTGEOMDL-161)."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

import rtgeomdl as rt

SHAPES = ("sphere", "torus", "cone", "cylinder", "revolved")


def _angle(t, quarters):
    # A quadratic circular arc has a linear half-angle chord before normalization.
    q = np.minimum(np.floor(t * quarters), quarters - 1)
    s = t * quarters - q
    return q * np.pi / 2 + 2 * np.arctan2(s, np.sqrt(2) * (1 - s) + s)


def _xyz(shape, u, v):
    a = _angle(u, 1 if shape == "revolved" else 4)
    if shape == "sphere":
        b = _angle(v, 2)
        radius, z = np.sin(b), -np.cos(b)
    elif shape == "torus":
        b = _angle(v, 4)
        radius, z = 2 + 0.7 * np.cos(b), 0.7 * np.sin(b)
    elif shape == "revolved":
        radius, z = 1 + 2 * v - 2.5 * v**2, v + v**2
    else:
        radius, z = (1 - v if shape == "cone" else np.ones_like(v)), 2 * v
    return np.stack(
        np.broadcast_arrays(radius * np.cos(a), radius * np.sin(a), z), axis=-1
    )


def _constructed(shape):
    origin = np.zeros(3)
    axis = np.array([0.0, 0.0, 1.0])
    x = np.array([1.0, 0.0, 0.0])
    if shape == "sphere":
        profile = rt.make_nurbs_circle(origin, -axis, x, 1.0, 0.0, np.pi)
    elif shape == "torus":
        profile = rt.make_nurbs_circle(2 * x, x, axis, 0.7, 0.0, 2 * np.pi)
    elif shape == "revolved":
        profile = rt.NurbsCurve(
            2, [x, 2 * x + 0.5 * axis, 0.5 * x + 2 * axis], [0, 0, 0, 1, 1, 1]
        )
    else:
        end = 2 * axis if shape == "cone" else x + 2 * axis
        profile = rt.NurbsCurve(1, [x, end], [0, 0, 1, 1])
    angle = np.pi / 2 if shape == "revolved" else 2 * np.pi
    return rt.make_revolved_surface(profile, origin, axis, angle)


def _samples(shape, scattered):
    if scattered:
        u, v = np.random.default_rng(161).random((2, 1600))
        keep = (u - 0.5) ** 2 + (v - 0.5) ** 2 > 0.12**2
        u, v = u[keep], v[keep]
        return u, v, _xyz(shape, u, v)
    u, v = np.linspace(0, 1, 33), np.linspace(0, 1, 29)
    return u, v, _xyz(shape, u[:, None], v)


def _held(shape):
    # Odd cell centers avoid every training grid pair and cover the missing disk.
    u, v = (np.arange(48) + 0.5) / 48, (np.arange(40) + 0.5) / 40
    return u, v, _xyz(shape, u[:, None], v)


def _errors(surface, u, v, target):
    direct = np.linalg.norm(surface.eval_grid(u, v) - target, axis=-1)
    # Near sphere poles and the cone apex, default seeds can all land on
    # the collapsed edge. Resolve the first held-out latitude in each span.
    projected = surface.project_points_batch(
        np.ascontiguousarray(target.reshape(-1, 3)), samples_per_span_v=49, top_k=8
    )
    return direct.max(), projected.distances.max()


@pytest.mark.parametrize("shape", SHAPES)
def test_revolution_oracle(shape):
    surface = _constructed(shape)
    u, v, points = _samples(shape, False)
    np.testing.assert_allclose(surface.eval_grid(u, v), points, rtol=0, atol=1e-13)
    direct, projected = _errors(surface, *_held(shape))
    assert direct < 1e-13
    assert projected < 1e-9


def _fixed_fit(shape, u, v, points, initial_surface=None):
    # Only spline space metadata is taken from the construction for cold fits.
    ref = _constructed(shape)
    result = rt.fit_rational_surface(
        np.ascontiguousarray(points),
        ref.degree_u,
        ref.degree_v,
        len(ref.knots_u) - ref.degree_u - 1,
        len(ref.knots_v) - ref.degree_v - 1,
        params_u=u,
        params_v=v,
        knots_u=ref.knots_u,
        knots_v=ref.knots_v,
        initial_surface=initial_surface,
        tol=1e-13,
    )
    expected = np.meshgrid(u, v, indexing="ij") if points.ndim == 3 else (u, v)
    np.testing.assert_array_equal(result.params_u, expected[0].ravel())
    np.testing.assert_array_equal(result.params_v, expected[1].ravel())
    assert np.all(np.isfinite(result.surface.weights) & (result.surface.weights > 0))
    return result.surface


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("scattered", [False, True], ids=["grid", "cloud_with_hole"])
def test_known_uv_cold_recovery(shape, scattered):
    fit = _fixed_fit(shape, *_samples(shape, scattered))
    direct, projected = _errors(fit, *_held(shape))
    assert direct < 1e-9
    assert projected < 1e-9


def test_known_uv_perturbed_start():
    shape = "revolved"
    u, v, points = _samples(shape, False)
    # Data-only coarse net, perturbed in both coordinates and log weights.
    rng = np.random.default_rng(162)
    net = points[::16, ::14] + rng.normal(0, 0.03, (3, 3, 3))
    knots = [0, 0, 0, 1, 1, 1]
    start = rt.NurbsSurface(2, 2, net, knots, knots, np.exp(rng.normal(0, 0.2, (3, 3))))
    assert np.linalg.norm(start.eval_grid(u, v) - points, axis=-1).max() > 0.1
    fit = _fixed_fit(shape, u, v, points, start)
    assert max(_errors(fit, *_held(shape))) < 1e-9


@pytest.mark.parametrize("scale", [1e-5, 1.0, 1e5])
def test_known_uv_similarity(scale):
    rotation = np.array([[0.0, -1.0, 0.0], [0.6, 0.0, -0.8], [0.8, 0.0, 0.6]])

    def transform(x):
        return scale * (x @ rotation.T + [3.0, -7.0, 4.0])

    u, v, points = _samples("revolved", True)
    fit = _fixed_fit("revolved", u, v, transform(points))
    hu, hv, target = _held("revolved")
    # Compare in original length units across ten orders of magnitude.
    assert max(_errors(fit, hu, hv, transform(target))) / scale < 1e-9


@pytest.mark.parametrize("scattered", [False, True])
def test_known_uv_noise(scattered):
    u, v, points = _samples("revolved", scattered)
    noise = np.random.default_rng(163).normal(0, 1e-4, points.shape)
    fit = _fixed_fit("revolved", u, v, points + noise)
    hu, hv, target = _held("revolved")
    # Denoising criterion on clean held-out data at this sampling density.
    assert np.mean((fit.eval_grid(hu, hv) - target) ** 2) < np.mean(noise**2)


def _quarter_cylinder(u, v):
    # Preserve the witness arithmetic since initialization is sensitive to rounding.
    mid = 2 * np.sqrt(0.5) * u * (1 - u)
    den = (1 - u) ** 2 + mid + u**2
    x = ((1 - u) ** 2 + mid) / den
    y = (u**2 + mid) / den
    return np.stack(np.broadcast_arrays(x, y, 2 * v), axis=-1)


def _cylinder_errors(surface, targets):
    # Independent rational Bernstein evaluation in normalized patch coordinates.
    # Closest samples seed local solves without assuming either axis orientation.
    w = surface.weights.reshape(3, 2)
    net = surface.ctrlpts.reshape(3, 2, 3)
    hom = np.concatenate((net * w[..., None], w[..., None]), axis=-1)

    def at(uv):
        u, v = uv.T
        bu = np.column_stack(((1 - u) ** 2, 2 * u * (1 - u), u**2))
        bv = np.column_stack((1 - v, v))
        h = np.einsum("ni,nj,ijc->nc", bu, bv, hom)
        return h[:, :3] / h[:, 3:]

    grid = np.stack(
        np.meshgrid(np.linspace(0, 1, 43), np.linspace(0, 1, 41)), axis=-1
    ).reshape(-1, 2)
    fitted = at(grid)
    # Distance to the infinite cylinder lower-bounds distance to the true patch.
    radial = np.abs(np.hypot(fitted[:, 0], fitted[:, 1]) - 1)
    _, indices = cKDTree(fitted).query(targets)
    uv = grid[indices]
    # Complex-step derivatives of the rational map. Clipping keeps even boundary
    # candidates feasible, so forward distances are sampled upper bounds.
    for _ in range(8):
        residual = at(uv) - targets
        jac = np.stack(
            [at(uv + step).imag / 1e-20 for step in 1e-20j * np.eye(2)], axis=-1
        )
        delta = np.linalg.pinv(jac) @ residual[..., None]
        uv = np.clip(uv - delta[..., 0], 0, 1)
    return np.linalg.norm(at(uv) - targets, axis=1).max(), radial.max()


@pytest.mark.parametrize("sample", ["grid", "cloud_with_hole", "explicit_uv_cloud"])
def test_joint_quarter_cylinder(sample):
    params = {}
    # Sol R1 witness. The interior includes the missing disk. Only the grid
    # observes the actual patch boundaries, so only it must cover all four.
    targets = _quarter_cylinder(
        np.linspace(0.025, 0.975, 33)[:, None], np.linspace(0.03, 0.97, 29)
    ).reshape(-1, 3)
    if sample == "grid":
        a = np.linspace(0, np.pi / 2, 21)[:, None]
        z = np.linspace(0, 2, 13)
        points = np.stack(np.broadcast_arrays(np.cos(a), np.sin(a), z), axis=-1)
        t = np.linspace(0, 1, 41)
        targets = np.concatenate(
            [
                targets,
                _quarter_cylinder(t, 0),
                _quarter_cylinder(t, 1),
                _quarter_cylinder(0, t),
                _quarter_cylinder(1, t),
            ]
        )
    else:
        u, v, draw = np.random.default_rng(260159).random((3, 1000))
        keep = ((u - 0.52) ** 2 + (v - 0.48) ** 2 > 0.16**2) & (draw < 0.2 + 0.8 * u)
        points = _quarter_cylinder(u[keep], v[keep])
        if sample == "explicit_uv_cloud":
            # The sample extrema do not identify the full knot domain.
            params = dict(
                params_u=u[keep],
                params_v=v[keep],
                knots_u=np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
                knots_v=np.array([0.0, 0.0, 1.0, 1.0]),
            )

    result = rt.fit_rational_surface(
        points, 2, 1, 3, 2, reparameterize=True, max_iter=60, tol=1e-13, **params
    )
    forward, radial = _cylinder_errors(result.surface, targets)
    assert forward < 1e-9 and radial < 1e-9, (forward, radial)


def test_absolute_projection_budget_on_large_exact_torus():
    # Isolate local termination from fitting and the choice of ranked starts.
    torus = _constructed("torus")

    def transform(points):
        return np.ascontiguousarray(1e5 * points[..., [1, 2, 0]] + [3e5, -2e5, 5e5])

    surface = rt.NurbsSurface(
        torus.degree_u,
        torus.degree_v,
        transform(torus.ctrlpts),
        torus.knots_u,
        torus.knots_v,
        torus.weights,
    )
    u, v = 3.5 / 48, 10.5 / 40
    target = transform(_xyz("torus", u, v))
    assert np.linalg.norm(surface.eval(u, v) - target) < 1e-9
    scalar = surface.project_point(target, point_tol=1e-13)
    batch = surface.project_points_batch(target[None, :], point_tol=1e-13)
    assert np.linalg.norm(surface.eval(scalar.u, scalar.v) - target) < 1e-9
    projected = surface.eval_batch(batch.params_u, batch.params_v)
    assert np.linalg.norm(projected[0] - target) < 1e-9
