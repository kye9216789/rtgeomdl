"""Independent thin-plate objective checks for the fixed-UV rational fit."""

import numpy as np
import pytest

import rtgeomdl as rt


def _grid(nu, nv):
    return tuple(
        x.ravel()
        for x in np.meshgrid(
            np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij"
        )
    )


def _jets(net, u, v):
    # Homogeneous bilinear polynomial A + Bu + Cv + Duv. Its pure second
    # derivatives vanish before division by the fourth coordinate.
    w = np.exp(net[..., 3:])
    h = np.concatenate((net[..., :3] * w, w), axis=-1)
    a, c, b, d = h.reshape(4, 4)
    d = d - b - c + a
    u, v = u[:, None], v[:, None]
    hu, hv = b - a + d * v, c - a + d * u
    p = a + (c - a) * v + hu * u
    den = p[:, 3:]
    s = p[:, :3] / den
    su = (hu[:, :3] - hu[:, 3:] * s) / den
    sv = (hv[:, :3] - hv[:, 3:] * s) / den
    suv = (d[:3] - d[3] * s - hu[:, 3:] * sv - hv[:, 3:] * su) / den
    return s, -2 * hu[:, 3:] * su / den, suv, -2 * hv[:, 3:] * sv / den


def _ruled_patch(ratio):
    u, v = _grid(13, 9)
    points = np.column_stack((ratio * u / (1 + (ratio - 1) * u), v, np.zeros_like(u)))
    cp = np.array(
        [[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]]
    )
    knots = np.array([0.0, 0.0, 1.0, 1.0])
    weights = np.array([[1.0, 1.0], [ratio, ratio]])
    seed = rt.NurbsSurface(1, 1, cp, knots, knots, weights)
    # Integrate (x'')² analytically to give every seed the same half-cost.
    energy = 4 * ratio**2 * (ratio - 1) * (1 - ratio**-5) / 5
    penalty = 0.05 / energy

    def fit(limit):
        result = rt.fit_rational_surface(
            points,
            1,
            1,
            2,
            2,
            params_u=u,
            params_v=v,
            initial_surface=seed,
            smoothing_lambda=penalty,
            max_iter=limit,
        )
        return _pack(result.surface)

    # Resolve the u=0 boundary layer separately from the smooth v direction.
    q, g = np.polynomial.legendre.leggauss(24)
    edges = np.array([0.0, 0.001, 0.005, 0.02, 0.08, 0.25, 1.0])
    half = np.diff(edges)[:, None] / 2
    x = (edges[:-1, None] + half * (1 + q)).ravel()
    y = (1 + q) / 2
    area = np.outer(half * g, g / 2).ravel()[:, None]
    x, y = np.repeat(x, y.size), np.tile(y, x.size)

    def cost(net):
        data = _jets(net, u, v)[0] - points
        _, uu, uv, vv = _jets(net, x, y)
        bending = np.sum(area * (uu**2 + 2 * uv**2 + vv**2))
        return (np.sum(data**2) + penalty * bending) / 2

    assert abs(cost(_pack(seed)) - 0.025) < 1e-13
    return fit, cost


def _pack(surface):
    return np.concatenate(
        (surface.ctrlpts, np.log(surface.weights)[..., None]), axis=-1
    )


@pytest.mark.parametrize("ratio", [16.0, 128.0])
def test_accepted_iterations_decrease_resolved_cost(ratio):
    fit, cost = _ruled_patch(ratio)
    first = cost(fit(1))
    assert first < 0.025
    assert cost(fit(2)) < first


def test_resolved_gradient_has_no_material_downhill_step():
    fit, cost = _ruled_patch(64.0)
    net = fit(60)
    # Complex-step differentiates the independent real sum of squares, with
    # no conjugation. Probe a short descent in physical XYZ/log-weight space.
    gradient = np.array(
        [
            cost(net + 1e-25j * direction.reshape(net.shape)).imag / 1e-25
            for direction in np.eye(net.size)
        ]
    ).reshape(net.shape)
    direction = gradient / max(np.linalg.norm(gradient), 1e-30)
    # Allow roundoff in the resolved cost and residual solver error.
    assert cost(net - 1e-4 * direction) >= cost(net) - 1e-10


@pytest.mark.parametrize("origin,width", [(0.0, 2.0**-520), (2.0**42, 1.0)])
def test_fairness_uses_normalized_knot_domain(origin, width):
    # All input UVs remain exactly representable after either dyadic map.
    u, v = _grid(17, 9)
    points = np.column_stack((u, v, u**2 + u * v / 4))
    cp = np.array(
        [
            [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[0.5, 0.0, 0.0], [0.5, 1.0, 0.125]],
            [[1.0, 0.0, 1.0], [1.0, 1.0, 1.25]],
        ]
    )

    def fit(start, span):
        seed = rt.NurbsSurface(
            2,
            1,
            cp,
            np.repeat([start, start + span], 3),
            np.array([0.0, 0.0, 1.0, 1.0]),
            np.ones((3, 2)),
        )
        return _pack(
            rt.fit_rational_surface(
                points,
                2,
                1,
                3,
                2,
                params_u=start + span * u,
                params_v=v,
                initial_surface=seed,
                smoothing_lambda=0.002,
            ).surface
        )

    np.testing.assert_allclose(fit(origin, width), fit(0.0, 1.0), atol=1e-9, rtol=0)
