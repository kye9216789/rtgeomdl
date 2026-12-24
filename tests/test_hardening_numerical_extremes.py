from __future__ import annotations

import math

from geomdl import BSpline as GeomdlBSpline
from geomdl import NURBS as GeomdlNURBS
import numpy as np
import pytest
from scipy.interpolate import BSpline as ScipyBSpline

import rtgeomdl as rg
from rtgeomdl.compat import BSpline as CompatBSpline
from rtgeomdl.compat import NURBS as CompatNURBS


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("offset_mag", [0.0, 1e5])
def test_extreme_scale_and_translation_invariance_sweep(scale: float, offset_mag: float):
    offset = np.array([offset_mag, -0.7 * offset_mag, 0.3 * offset_mag], dtype=np.float64)
    theta = np.linspace(0.0, 0.75 * math.pi, 40, dtype=np.float64)
    pts_unit = np.column_stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)])
    pts = np.ascontiguousarray(pts_unit * scale + offset, dtype=np.float64)

    circle = rg.make_nurbs_circle(
        offset,
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        scale,
        0.0,
        0.75 * math.pi,
    )
    u = np.linspace(0.0, 1.0, 17, dtype=np.float64)
    ev = circle.eval_batch(u)
    radii = np.linalg.norm(ev - offset, axis=1)
    np.testing.assert_allclose(radii, scale, rtol=1e-9, atol=1e-12 * max(scale, offset_mag))

    arc_len = circle.arc_length(tol=1e-10)
    expected_len = 0.75 * math.pi * scale
    assert abs(arc_len - expected_len) <= 1e-8 * expected_len + 1e-14 * offset_mag

    proj = circle.project_point(pts[20])
    assert proj.converged
    assert proj.distance <= 1e-8 * max(scale, 1e-12) + 1e-12 * offset_mag

    ins = circle.insert_knot(0.37, 1)
    rem_tol = 1e-7 * scale + 1e-14 * offset_mag
    rem, count = ins.remove_knot(0.37, 1, tol=rem_tol)
    assert count == 1
    np.testing.assert_array_equal(rem.knots, circle.knots)
    # Use local coordinates. Allow roundoff from lifting, projection and
    # evaluation in world coordinates, measured in ULPs of the world origin.
    local_ev = ev - offset
    local_rem = rem.eval_batch(u) - offset
    world_ulp = np.spacing(np.abs(offset))
    assert local_rem.shape == local_ev.shape == (u.size, offset.size)
    removal_error = np.abs(local_rem - local_ev)
    removal_budget = 1e-6 * scale + 8 * world_ulp
    assert np.all(removal_error <= removal_budget), (
        removal_error.max(axis=0), removal_budget
    )

    b_rat = rg.basis_matrix(circle, u, order=0, rational=True)
    np.testing.assert_allclose(
        b_rat @ circle.ctrlpts,
        ev, equal_nan=False,
        rtol=0.0, atol=1e-10 * max(scale, offset_mag, 1.0),
    )

    pts_sub = np.ascontiguousarray(pts[::4], dtype=np.float64)
    interp = rg.interpolate_curve(pts_sub, 3)
    np.testing.assert_allclose(
        interp.eval(0.0), pts_sub[0], equal_nan=False, rtol=0.0, atol=1e-9 * max(scale, offset_mag, 1.0)
    )
    np.testing.assert_allclose(
        interp.eval(1.0), pts_sub[-1], equal_nan=False, rtol=0.0, atol=1e-9 * max(scale, offset_mag, 1.0)
    )

    pts_2d = np.ascontiguousarray(pts[:, :2], dtype=np.float64)
    fit = rg.fit_rational_curve(pts_2d, 2, 5, strategy="auto", reparam="schur_odr")
    assert fit.rms_error <= 1e-3 * scale + 1e-9 * offset_mag

    conic = rg.fit_conic_arc(pts_2d)
    assert conic.rms_error <= 1e-4 * scale + 1e-9 * offset_mag

    surf = rg.make_revolved_surface(
        circle,
        offset,
        np.array([0.0, 1.0, 0.0]),
        math.pi * 0.5,
    )
    mesh = surf.tessellate_uniform(nu=20, nv=20)
    assert len(mesh.faces) > 0
    assert np.all(np.isfinite(mesh.vertices))
    assert np.all(np.isfinite(mesh.normals))

    s_pt = surf.eval(0.42, 0.55)
    s_proj_default = surf.project_point(s_pt)
    assert s_proj_default.converged
    s_proj = surf.project_point(s_pt, point_tol=min(1e-12, 1e-12 * scale))
    assert s_proj.converged
    assert s_proj.distance <= 1e-8 * max(scale, 1e-12) + 1e-12 * offset_mag

    s_curv = surf.curvature(0.42, 0.55)
    assert not s_curv.degenerate
    assert np.isfinite(s_curv.gaussian) and np.isfinite(s_curv.mean)

    s_ins = surf.insert_knot_u(0.37, 1)
    _, s_rem_count = s_ins.remove_knot_u(0.37, 1, tol=rem_tol)
    assert s_rem_count >= 1


@pytest.mark.parametrize("degree", [8, 12, 17, 20])
def test_high_degree_above_stack_limit_heap_fallback(degree: int):
    n_ctrl = degree + 5
    t = np.linspace(0.0, 1.0, n_ctrl, dtype=np.float64)
    cp = np.ascontiguousarray(
        np.column_stack([t, np.sin(2.0 * math.pi * t), np.cos(math.pi * t)]),
        dtype=np.float64,
    )
    knots = rg.generate_uniform_knots(degree, n_ctrl)
    curve = rg.NurbsCurve(degree, cp, knots)
    bs_ref = ScipyBSpline(knots, cp, degree, extrapolate=False)

    u = np.linspace(0.0, 1.0, 31, dtype=np.float64)
    np.testing.assert_allclose(curve.eval_batch(u), bs_ref(u), equal_nan=False, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        curve.eval_ders_batch(u, 2)[:, 1, :],
        bs_ref.derivative(1)(u), equal_nan=False,
        rtol=0.0, atol=1e-10,
    )
    b = rg.basis_matrix(curve, u, order=0)
    np.testing.assert_allclose(b @ cp, bs_ref(u), equal_nan=False, rtol=0.0, atol=1e-12)

    w = 1.0 + 0.3 * np.sin(np.arange(n_ctrl, dtype=np.float64))
    rat_curve = rg.NurbsCurve(degree, cp, knots, w)
    b_rat = rg.basis_matrix(rat_curve, u, order=0, rational=True)
    np.testing.assert_allclose(b_rat @ cp, rat_curve.eval_batch(u), equal_nan=False, rtol=0.0, atol=1e-12)
    proj = rat_curve.project_point(rat_curve.eval(0.42), init_u=0.4)
    assert proj.distance < 1e-10

    nu = degree + 2
    nv = 4
    uu, vv = np.meshgrid(
        np.linspace(0.0, 2.0, nu, dtype=np.float64),
        np.linspace(0.0, 1.0, nv, dtype=np.float64),
        indexing="ij",
    )
    scp = np.ascontiguousarray(np.stack([uu, vv, np.sin(uu) * vv], axis=-1), dtype=np.float64)
    surf = rg.NurbsSurface(
        degree,
        2,
        scp,
        rg.generate_uniform_knots(degree, nu),
        rg.generate_uniform_knots(2, nv),
    )
    us = np.linspace(0.0, 1.0, 7, dtype=np.float64)
    vs = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    bu, bv = rg.surface_basis_matrices(surf, us, vs)
    grid_via_basis = np.einsum("iu,uvd,jv->ijd", bu.toarray(), scp, bv.toarray())
    np.testing.assert_allclose(surf.eval_grid(us, vs), grid_via_basis, equal_nan=False, rtol=0.0, atol=1e-12)


def test_degenerate_c0_kinks_extreme_weights_and_nonuniform_knots():
    cp_kink = np.array(
        [[0.0, 0.0], [1.0, 2.0], [2.0, 0.0], [3.0, 2.0], [4.0, 0.0]],
        dtype=np.float64,
    )
    kv_kink = np.array([0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
    kink = rg.NurbsCurve(2, cp_kink, kv_kink)
    np.testing.assert_allclose(kink.eval(0.5), [2.0, 0.0], equal_nan=False, rtol=0.0, atol=1e-14)
    d_left = kink.eval_ders(0.5, 1, side="left")[1]
    d_right = kink.eval_ders(0.5, 1, side="right")[1]
    assert np.dot(d_left, d_right) < 0.0

    kv_nonunif = np.array(
        [0.0, 0.0, 0.0, 0.0, 1e-4, 1e-4 + 1e-10, 1000.0, 1000.0, 1000.0, 1000.0],
        dtype=np.float64,
    )
    cp_nonunif = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 0.0, 1.0],
            [3.0, 1.0, 2.0],
            [4.0, 0.0, 1.0],
            [5.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    w_extreme = np.array([1.0, 1e-4, 1e4, 1e-3, 5e3, 1.0], dtype=np.float64)
    extreme = rg.NurbsCurve(3, cp_nonunif, kv_nonunif, w_extreme)
    u_probe = np.array([0.0, 5e-5, 1e-4, 1e-4 + 5e-11, 500.0, 1000.0], dtype=np.float64)
    pts = extreme.eval_batch(u_probe)
    assert np.all(np.isfinite(pts))
    b_rat = rg.basis_matrix(extreme, u_probe, order=0, rational=True)
    np.testing.assert_allclose(b_rat @ cp_nonunif, pts, equal_nan=False, rtol=0.0, atol=1e-11)

    theta = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False, dtype=np.float64)
    closed_pts = np.ascontiguousarray(
        np.column_stack([2.0 * np.cos(theta), np.sin(theta)]),
        dtype=np.float64,
    )
    periodic = rg.interpolate_curve(closed_pts, 3, periodic=True)
    assert rg.is_periodic_knots(periodic.knots, periodic.degree)
    u0, u1 = periodic.domain
    np.testing.assert_allclose(periodic.eval(u0), periodic.eval(u1), equal_nan=False, rtol=0.0, atol=1e-12)


def test_geomdl_cookbook_corpus_compat_parity():
    g_crv = GeomdlNURBS.Curve()
    g_crv.degree = 3
    g_crv.ctrlptsw = [
        [5.0, 5.0, 0.0, 1.0],
        [10.0, 12.0, 2.0, 1.4],
        [18.0, -4.0, 5.0, 0.7],
        [25.0, 15.0, 1.0, 2.0],
        [32.0, 3.0, -2.0, 1.0],
    ]
    g_crv.knotvector = [0.0, 0.0, 0.0, 0.0, 0.45, 1.0, 1.0, 1.0, 1.0]

    r_crv = CompatNURBS.Curve()
    r_crv.degree = g_crv.degree
    r_crv.ctrlptsw = g_crv.ctrlptsw
    r_crv.knotvector = g_crv.knotvector

    us = np.linspace(0.0, 1.0, 35, dtype=np.float64)
    for t in us:
        np.testing.assert_allclose(
            r_crv.evaluate_single(float(t)),
            g_crv.evaluate_single(float(t)), equal_nan=False,
            rtol=0.0, atol=1e-12,
        )
        np.testing.assert_allclose(
            r_crv.derivatives(float(t), order=2),
            g_crv.derivatives(float(t), order=2), equal_nan=False,
            rtol=0.0, atol=1e-11,
        )

    g_surf = GeomdlBSpline.Surface()
    g_surf.degree_u = 3
    g_surf.degree_v = 2
    g_surf.ctrlpts2d = [
        [[0.0, 0.0, 0.0], [0.0, 1.0, 0.3], [0.0, 2.0, 0.1], [0.0, 3.0, -0.2]],
        [[1.0, 0.0, 0.5], [1.0, 1.0, 1.4], [1.0, 2.0, 0.9], [1.0, 3.0, 0.2]],
        [[2.0, 0.0, 0.2], [2.0, 1.0, 0.8], [2.0, 2.0, 1.6], [2.0, 3.0, 0.4]],
        [[3.0, 0.0, -0.1], [3.0, 1.0, 0.5], [3.0, 2.0, 0.7], [3.0, 3.0, 0.0]],
        [[4.0, 0.0, 0.0], [4.0, 1.0, 0.1], [4.0, 2.0, 0.2], [4.0, 3.0, 0.0]],
    ]
    g_surf.knotvector_u = [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0]
    g_surf.knotvector_v = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]

    r_surf = CompatBSpline.Surface()
    r_surf.degree_u = g_surf.degree_u
    r_surf.degree_v = g_surf.degree_v
    r_surf.ctrlpts2d = g_surf.ctrlpts2d
    r_surf.knotvector_u = g_surf.knotvector_u
    r_surf.knotvector_v = g_surf.knotvector_v

    for ui in (0.0, 0.25, 0.5, 0.8, 1.0):
        for vi in (0.0, 0.3, 0.6, 1.0):
            np.testing.assert_allclose(
                r_surf.evaluate_single((ui, vi)),
                g_surf.evaluate_single((ui, vi)), equal_nan=False,
                rtol=0.0, atol=1e-12,
            )
            np.testing.assert_allclose(
                r_surf.derivatives(ui, vi, order=2),
                g_surf.derivatives(ui, vi, order=2), equal_nan=False,
                rtol=0.0, atol=1e-11,
            )

    g_rsurf = GeomdlNURBS.Surface()
    g_rsurf.degree_u = 2
    g_rsurf.degree_v = 2
    g_rsurf.ctrlpts_size_u = 3
    g_rsurf.ctrlpts_size_v = 3
    g_rsurf.ctrlpts = [
        [0.0, 0.0, 0.0], [0.0, 1.0, 0.5], [0.0, 2.0, 0.0],
        [1.0, 0.0, 0.4], [1.0, 1.0, 1.6], [1.0, 2.0, 0.4],
        [2.0, 0.0, 0.0], [2.0, 1.0, 0.5], [2.0, 2.0, 0.0],
    ]
    g_rsurf.weights = [1.0, 0.8, 1.0, 0.9, 1.5, 0.7, 1.0, 1.2, 1.0]
    g_rsurf.knotvector_u = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    g_rsurf.knotvector_v = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]

    r_rsurf = CompatNURBS.Surface()
    r_rsurf.degree_u = g_rsurf.degree_u
    r_rsurf.degree_v = g_rsurf.degree_v
    r_rsurf.ctrlpts_size_u = g_rsurf.ctrlpts_size_u
    r_rsurf.ctrlpts_size_v = g_rsurf.ctrlpts_size_v
    r_rsurf.ctrlpts = g_rsurf.ctrlpts
    r_rsurf.weights = g_rsurf.weights
    r_rsurf.knotvector_u = g_rsurf.knotvector_u
    r_rsurf.knotvector_v = g_rsurf.knotvector_v

    for ui in (0.0, 0.3, 0.7, 1.0):
        for vi in (0.0, 0.4, 0.8, 1.0):
            np.testing.assert_allclose(
                r_rsurf.evaluate_single((ui, vi)),
                g_rsurf.evaluate_single((ui, vi)), equal_nan=False,
                rtol=0.0, atol=1e-12,
            )
            np.testing.assert_allclose(
                r_rsurf.derivatives(ui, vi, order=2),
                g_rsurf.derivatives(ui, vi, order=2), equal_nan=False,
                rtol=0.0, atol=1e-11,
            )


def test_tessellation_nanoscale_and_tiny_knot_domain_invariance():
    scale = 1e-15
    plane_cp = np.ascontiguousarray(
        np.array(
            [
                [[0.0, 0.0, 0.0], [0.0, scale, 0.0]],
                [[scale, 0.0, 0.0], [scale, scale, 0.0]],
            ],
            dtype=np.float64,
        )
    )
    kv = np.array([0.0, 0.0, 1e-13, 1e-13], dtype=np.float64)
    nano_plane = rg.NurbsSurface(1, 1, plane_cp, kv, kv)

    u_mesh = nano_plane.tessellate_uniform(5, 5)
    assert len(u_mesh.faces) == 2 * 4 * 4
    a_mesh = nano_plane.tessellate_adaptive(chord_tol=1e-3 * scale, max_depth=4)
    assert len(a_mesh.faces) > 0
    assert np.all(np.isfinite(a_mesh.vertices))
    assert np.all(np.isfinite(a_mesh.normals))
