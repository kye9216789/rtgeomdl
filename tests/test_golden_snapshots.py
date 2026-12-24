from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import BSpline

import rtgeomdl as rg

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_numerical_snapshots.json"


def _compute_golden_metrics() -> dict[str, Any]:
    circle = rg.make_nurbs_circle(
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        2.5,
        0.0,
        math.pi * 0.75,
    )
    circle_len = float(circle.arc_length(tol=1e-12))
    circle_kappa = float(circle.curvature(0.5))

    cp3 = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 2.2, 0.4],
            [2.4, -0.8, 1.3],
            [3.9, 0.7, 2.1],
            [5.2, 1.9, 0.3],
            [6.8, -0.2, -0.6],
        ],
        dtype=np.float64,
    )
    w3 = np.array([1.0, 0.8, 1.9, 0.7, 1.4, 1.0], dtype=np.float64)
    crv = rg.NurbsCurve(3, cp3, rg.generate_uniform_knots(3, len(cp3)), w3)
    crv_eval_mid = crv.eval(0.42).tolist()
    crv_proj = crv.project_point(np.array([2.5, 0.5, 1.0], dtype=np.float64))

    theta = np.linspace(0.0, 1.2 * math.pi, 120, dtype=np.float64)
    arc_pts = np.ascontiguousarray(
        np.column_stack([2.0 * np.cos(theta), 1.3 * np.sin(theta)]),
        dtype=np.float64,
    )
    fit_vp = rg.fit_rational_curve(arc_pts, 2, 7, strategy="varpro", reparam="none")
    lm_budget = 60
    fit_lm = rg.fit_rational_curve(
        arc_pts, 2, 7, strategy="full_lm", reparam="schur_odr", max_iter=lm_budget,
    )
    conic = rg.fit_conic_arc(arc_pts[:40])

    assert isinstance(fit_vp, rg.FitResult) and fit_vp.converged
    assert isinstance(fit_lm, rg.FitResult)
    assert 0 < fit_lm.iterations <= lm_budget
    # A rejected step can end Full LM within the budget. Check the returned
    # geometry and RMS below for either convergence status.
    assert isinstance(conic, rg.ConicFitResult) and conic.converged
    assert conic.conic_type == "ellipse"
    # Rounded fixture envelopes for sampled normalized radius. The observed
    # drifts are about 4.6e-3 (fixed parameter) and 1.0e-4 (ODR).
    for result, samples, n, radial_tol in (
        (fit_vp, arc_pts, 7, 0.01),
        (fit_lm, arc_pts, 7, 0.001),
        (conic, arc_pts[:40], 3, 1e-11),
    ):
        curve = result.curve
        assert isinstance(curve, rg.NurbsCurve)
        assert (curve.degree, curve.dim, curve.num_ctrlpts, curve.domain) == (2, 2, n, (0., 1.))
        assert np.all(np.isfinite(curve.weights) & (curve.weights > 0))
        b = BSpline(curve.knots, np.eye(n), curve.degree)(np.linspace(0., 1., 257))
        bw = b * curve.weights
        xy = (bw @ curve.ctrlpts) / bw.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(xy[[0, -1]], samples[[0, -1]], rtol=0, atol=1e-11)
        # Compare the returned model to the analytic ellipse in semiaxis units.
        normalized = xy / [2.0, 1.3]
        np.testing.assert_allclose(
            np.linalg.norm(normalized, axis=1), 1.0, rtol=0, atol=radial_tol,
        )
        angles = np.unwrap(np.arctan2(normalized[:, 1], normalized[:, 0]))
        assert np.all(np.diff(angles) > 0)
        assert 0 <= result.rms_error <= result.max_error

    revolved = rg.make_revolved_surface(
        circle,
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        math.pi,
    )
    surf_mid = revolved.eval(0.35, 0.6).tolist()
    surf_curv = revolved.curvature(0.35, 0.6)
    surf_proj = revolved.project_point(np.array([1.5, 1.5, 1.5], dtype=np.float64))
    mesh = revolved.tessellate_uniform(nu=24, nv=24)
    v = mesh.vertices
    f = mesh.faces
    mesh_area = float(0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum())

    return {
        "circle_arc_length": circle_len,
        "circle_curvature": circle_kappa,
        "curve_eval_042": crv_eval_mid,
        "curve_proj_u": float(crv_proj.u),
        "curve_proj_dist": float(crv_proj.distance),
        "fit_varpro_rms": float(fit_vp.rms_error),
        "fit_fulllm_odr_rms": float(fit_lm.rms_error),
        "fit_conic_rms": float(conic.rms_error),
        "surf_eval_mid": surf_mid,
        "surf_gaussian": float(surf_curv.gaussian),
        "surf_mean": float(surf_curv.mean),
        "surf_proj_dist": float(surf_proj.distance),
        "surf_mesh_area": mesh_area,
    }


def test_numerical_golden_snapshots():
    expected = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    actual = _compute_golden_metrics()

    assert set(actual.keys()) == set(expected.keys())
    for key, exp_val in expected.items():
        act_val = actual[key]
        tol = 1e-7 if "fit_" in key else 1e-11
        if isinstance(exp_val, list):
            np.testing.assert_allclose(
                act_val, exp_val, atol=tol, rtol=tol, equal_nan=False, err_msg=key,
            )
        else:
            assert abs(act_val - exp_val) <= tol + tol * abs(exp_val), (
                f"Golden snapshot drift on {key}: actual={act_val} vs expected={exp_val}"
            )
