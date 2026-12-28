"""Independent geometry checks for a rational freeform fit with missing data."""

import numpy as np
import pytest
from scipy.interpolate import BSpline
from scipy.optimize import least_squares


def spline_chart(knots_u, knots_v, points, weights):
    """Evaluate through an independent tensor product of SciPy B-splines."""
    nu, nv = points.shape[:2]
    u_basis = BSpline(knots_u, np.eye(nu), 3, extrapolate=False)
    v_basis = BSpline(knots_v, np.eye(nv), 2, extrapolate=False)
    weights = np.ones((nu, nv)) if weights is None else weights

    def evaluate(uv):
        u, v = np.asarray(uv).T
        basis = u_basis(u)[..., :, None] * v_basis(v)[..., None, :] * weights
        return np.einsum("...ij,ijd->...d", basis, points) / basis.sum(
            axis=(-1, -2)
        )[..., None]

    return evaluate


def directed_errors(source, destination, uv):
    # Fixed UV is already a feasible match. Where its error matters, give
    # the other chart a chance to recover via a bounded SciPy solve.
    errors = np.linalg.norm(source(uv) - destination(uv), axis=1)
    assert np.all(np.isfinite(errors))
    for i in np.flatnonzero(errors > 1e-10):
        p = source(uv[i])
        candidate = least_squares(
            lambda t: destination(t) - p, uv[i], bounds=(0, 1),
            ftol=1e-13, xtol=1e-13, gtol=1e-13,
        )
        errors[i] = min(errors[i], np.linalg.norm(candidate.fun))
    return errors


def test_freeform_hole_inside_rim_outside_and_patch_boundary(load_example):
    example = load_example("freeform_recovery.py")
    # A well-observed known-UV problem: the only missing data are in the
    # disk. Both full chart domains correspond to the same physical patch.
    x, y = example.footprint()
    xyz = np.stack((x, y, 7 * np.sin(x / 27 + y / 18) + 2 * np.cos(y / 11)), axis=-1)
    weights = np.exp(0.3 * np.sin(x / 21 - y / 37))
    reference = spline_chart(example.KU, example.KV, xyz, weights)
    rng = np.random.default_rng(198)
    uv = rng.random((500, 2))
    uv = uv[np.linalg.norm(uv - 0.5, axis=1) > 0.16]
    fit = example.recover(np.ascontiguousarray(reference(uv)), tuple(uv.T.copy()))
    assert fit.converged
    surface = fit.surface

    angle = np.arange(12) * (2 * np.pi / 12) + 0.13
    circle = np.column_stack((np.cos(angle), np.sin(angle)))
    edge = np.linspace(0, 1, 9)
    zeros, ones = np.zeros_like(edge), np.ones_like(edge)
    probes = {
        "hole": np.vstack(([0.5, 0.5], 0.5 + 0.08 * circle)),
        "rim": 0.5 + 0.16 * circle,
        "outside": 0.5 + 0.22 * circle,
        "boundary": np.column_stack((
            np.r_[edge, edge, zeros, ones], np.r_[zeros, ones, edge, edge],
        )),
    }

    def check(forward, reverse):
        for region, samples in probes.items():
            for label, source, destination in (
                ("reference-to-fit", reference, forward),
                ("fit-to-reference", reverse, reference),
            ):
                maximum = directed_errors(source, destination, samples).max()
                assert maximum < 1e-9, f"{region} {label}: {maximum:g} mm"

    def chart(points):
        return spline_chart(surface.knots_u, surface.knots_v, points, surface.weights)

    fitted = chart(surface.ctrlpts)
    check(fitted, fitted)

    # A locally deformed returned surface with unchanged diagnostics.
    # Supplying correct forward candidates cannot hide the displaced branch
    # from the reverse check. A global translation is exercised in Phase A.
    displaced = surface.ctrlpts.copy()
    displaced[3, 2, 2] += 0.4
    with pytest.raises(AssertionError, match="hole fit-to-reference"):
        check(fitted, chart(displaced))
