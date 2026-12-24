import math

import numpy as np
import pytest
from geomdl import BSpline as GeomdlBSpline
from geomdl import construct as geomdl_construct
from scipy.interpolate import make_interp_spline

import rtgeomdl as rg


def _line_curve(p0: list[float], p1: list[float], u0: float = 0.0, u1: float = 1.0) -> rg.NurbsCurve:
    return rg.NurbsCurve(
        1,
        np.array([p0, p1], dtype=np.float64),
        np.array([u0, u0, u1, u1], dtype=np.float64),
    )


def test_s8_2_to_s8_4_bilinear_extruded_and_ruled_surfaces():
    p00 = np.array([0.0, 0.0, 0.5], dtype=np.float64)
    p10 = np.array([2.0, 0.2, -0.3], dtype=np.float64)
    p01 = np.array([-0.1, 3.0, 1.1], dtype=np.float64)
    p11 = np.array([2.4, 2.8, 0.7], dtype=np.float64)
    bilin = rg.make_bilinear_surface(p00, p10, p01, p11)
    for u in np.linspace(0.0, 1.0, 6):
        for v in np.linspace(0.0, 1.0, 6):
            expected = (
                (1.0 - u) * (1.0 - v) * p00
                + u * (1.0 - v) * p10
                + (1.0 - u) * v * p01
                + u * v * p11
            )
            assert np.allclose(bilin.eval(float(u), float(v)), expected, atol=1e-14, rtol=0)

    cp = np.array(
        [[0.0, 0.0, 0.0], [1.0, 1.5, 0.2], [2.5, 1.0, -0.1], [4.0, 0.0, 0.3]],
        dtype=np.float64,
    )
    kv = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    profile = rg.NurbsCurve(3, cp, kv)
    direction = np.array([0.0, 0.5, 2.0], dtype=np.float64)
    ext = rg.make_extruded_surface(profile, direction, distance=1.5)

    g_crv = GeomdlBSpline.Curve()
    g_crv.degree = 3
    g_crv.ctrlpts = cp.tolist()
    g_crv.knotvector = kv.tolist()
    g_crv_end = GeomdlBSpline.Curve()
    g_crv_end.degree = 3
    g_crv_end.ctrlpts = (cp + direction * 1.5).tolist()
    g_crv_end.knotvector = kv.tolist()
    g_ext = geomdl_construct.construct_surface("v", g_crv, g_crv_end, degree=1)
    for u in (0.0, 0.25, 0.6, 1.0):
        for v in (0.0, 0.35, 0.8, 1.0):
            expected_ext = profile.eval(u) + v * 1.5 * direction
            assert np.allclose(ext.eval(u, v), expected_ext, atol=1e-14, rtol=0)
            assert np.allclose(
                ext.eval(u, v),
                g_ext.evaluate_single((u, v)),
                atol=1e-12, rtol=0,
            )

    with pytest.raises(rg.NurbsError):
        rg.make_extruded_surface(profile, np.array([0.0, 0.0, 0.0]), distance=1.0)
    with pytest.raises(rg.NurbsError):
        rg.make_extruded_surface(profile, direction, distance=0.0)

    c0 = rg.NurbsCurve(
        2,
        np.array([[0.0, 0.0, 0.0], [1.5, 1.2, 0.0], [3.0, 0.0, 0.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
    )
    c1 = rg.NurbsCurve(
        3,
        np.array(
            [
                [0.0, 0.0, 2.0],
                [1.0, -0.5, 2.5],
                [2.0, 0.8, 2.2],
                [2.5, 0.2, 2.0],
                [3.0, 0.0, 2.0],
            ],
            dtype=np.float64,
        ),
        np.array([-2.0, -2.0, -2.0, -2.0, 1.5, 5.0, 5.0, 5.0, 5.0], dtype=np.float64),
    )
    ruled = rg.make_ruled_surface(c0, c1)
    c1_norm = c1.reparameterize_linear(0.0, 1.0)
    for u in np.linspace(0.0, 1.0, 9):
        p0 = c0.eval(float(u))
        p1 = c1_norm.eval(float(u))
        for v in (0.0, 0.3, 0.7, 1.0):
            assert np.allclose(
                ruled.eval(float(u), float(v)),
                (1.0 - v) * p0 + v * p1,
                atol=1e-12, rtol=0,
            )

    arc = rg.make_nurbs_circle(
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        1.5,
        0.0,
        math.pi,
    )
    top_line = _line_curve([1.5, 0.0, 3.0], [-1.5, 0.0, 3.0])
    ruled_rat = rg.make_ruled_surface(arc, top_line)
    assert ruled_rat.is_rational
    for u in np.linspace(0.0, 1.0, 9):
        q0 = arc.eval(float(u))
        q1 = top_line.eval(float(u))
        assert np.allclose(ruled_rat.eval(float(u), 0.0), q0, atol=1e-12, rtol=0)
        assert np.allclose(ruled_rat.eval(float(u), 1.0), q1, atol=1e-12, rtol=0)
        qm = ruled_rat.eval(float(u), 0.5)
        cross = np.cross(qm - q0, q1 - q0)
        assert float(np.linalg.norm(cross)) < 1e-12


def test_a8_1_revolved_cylinder_cone_sphere_torus_and_partial():
    origin = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    us = np.linspace(0.0, 1.0, 17, dtype=np.float64)
    vs = np.linspace(0.0, 1.0, 13, dtype=np.float64)

    cyl_prof = _line_curve([2.0, 0.0, 0.0], [2.0, 0.0, 3.0])
    cyl = rg.make_revolved_surface(cyl_prof, origin, z_axis, math.tau)
    pts = cyl.eval_grid(us, vs)
    radii = np.hypot(pts[:, :, 0], pts[:, :, 1])
    assert float(np.max(np.abs(radii - 2.0))) < 1e-13
    assert np.allclose(pts[0], pts[-1], atol=1e-13, rtol=0)

    cone_prof = _line_curve([2.0, 0.0, 0.0], [0.0, 0.0, 4.0])
    cone = rg.make_revolved_surface(cone_prof, origin, z_axis, math.tau)
    pts_c = cone.eval_grid(us, vs)
    expected_r = 2.0 * (1.0 - pts_c[:, :, 2] / 4.0)
    assert float(np.max(np.abs(np.hypot(pts_c[:, :, 0], pts_c[:, :, 1]) - expected_r))) < 1e-13

    semi = rg.make_nurbs_circle(
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, -1.0]),
        np.array([1.0, 0.0, 0.0]),
        1.5,
        0.0,
        math.pi,
    )
    sphere = rg.make_revolved_surface(semi, origin, z_axis, math.tau)
    pts_s = sphere.eval_grid(us, vs)
    assert float(np.max(np.abs(np.linalg.norm(pts_s, axis=2) - 1.5))) < 1e-13
    assert np.allclose(pts_s[0], pts_s[-1], atol=1e-13, rtol=0)

    torus_r, torus_r_minor = 3.0, 0.8
    torus_prof = rg.make_nurbs_circle(
        np.array([torus_r, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        torus_r_minor,
        0.0,
        math.tau,
    )
    torus = rg.make_revolved_surface(torus_prof, origin, z_axis, math.tau)
    pts_t = torus.eval_grid(us, vs)
    rho = np.hypot(pts_t[:, :, 0], pts_t[:, :, 1])
    torus_res = np.hypot(rho - torus_r, pts_t[:, :, 2]) - torus_r_minor
    assert float(np.max(np.abs(torus_res))) < 1e-13

    partial = rg.make_revolved_surface(cyl_prof, origin, z_axis, 0.75 * math.pi)
    end_pt = partial.eval(1.0, 0.5)
    expected_end = np.array([2.0 * math.cos(0.75 * math.pi), 2.0 * math.sin(0.75 * math.pi), 1.5])
    assert np.allclose(end_pt, expected_end, atol=1e-13, rtol=0)


def test_a8_2_spherical_triangle_octant_arbitrary_and_errors():
    center = np.array([1.0, -2.0, 0.5], dtype=np.float64)
    radius = 2.5
    cases = [
        (
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ),
        (
            np.array([1.0, 0.2, -0.1]),
            np.array([0.1, 1.0, 0.3]),
            np.array([-0.2, 0.1, 1.0]),
        ),
    ]
    us = np.linspace(0.0, 1.0, 13, dtype=np.float64)
    vs = np.linspace(0.0, 1.0, 13, dtype=np.float64)
    for da, db, dc in cases:
        tri = rg.make_spherical_triangle(center, radius, da, db, dc)
        assert tri.degree_u == 4
        assert tri.degree_v == 2
        pts = tri.eval_grid(us, vs)
        rel = pts - center[None, None, :]
        assert float(np.max(np.abs(np.linalg.norm(rel, axis=2) - radius))) < 1e-13

        na = da / np.linalg.norm(da)
        nb = db / np.linalg.norm(db)
        nc = dc / np.linalg.norm(dc)
        n_ab = np.cross(na, nb)
        n_ab /= np.linalg.norm(n_ab)
        n_ac = np.cross(na, nc)
        n_ac /= np.linalg.norm(n_ac)
        n_bc = np.cross(nb, nc)
        n_bc /= np.linalg.norm(n_bc)

        for u in us:
            assert abs(float(np.dot(tri.eval(float(u), 0.0) - center, n_ab))) < 1e-12
            assert np.allclose(tri.eval(float(u), 1.0), center + radius * nc, atol=1e-13, rtol=0)
        for v in vs:
            assert abs(float(np.dot(tri.eval(0.0, float(v)) - center, n_ac))) < 1e-12
            assert abs(float(np.dot(tri.eval(1.0, float(v)) - center, n_bc))) < 1e-12

        near_pole_normal = tri.normal(0.5, 1.0 - 1e-6)
        assert abs(abs(float(np.dot(near_pole_normal, nc))) - 1.0) < 1e-5

    with pytest.raises(rg.NurbsError):
        rg.make_spherical_triangle(
            center,
            radius,
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([1.0, 1.0, 0.0]),
        )


def test_s8_6_scale_surface_nonuniform_ellipsoid_normals_frame_and_errors():
    semi = rg.make_nurbs_circle(
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, -1.0]),
        np.array([1.0, 0.0, 0.0]),
        1.0,
        0.0,
        math.pi,
    )
    sphere = rg.make_revolved_surface(
        semi, np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), math.tau
    )
    center = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    scales = np.array([3.0, 2.0, 1.5], dtype=np.float64)
    ellipsoid = rg.scale_surface_nonuniform(sphere, center, scales)

    us = np.linspace(0.0, 1.0, 13, dtype=np.float64)
    vs = np.linspace(0.05, 0.95, 11, dtype=np.float64)
    pts = ellipsoid.eval_grid(us, vs)
    implicit = (pts[:, :, 0] / 3.0) ** 2 + (pts[:, :, 1] / 2.0) ** 2 + (pts[:, :, 2] / 1.5) ** 2
    assert float(np.max(np.abs(implicit - 1.0))) < 1e-13

    inv_t = np.diag(1.0 / scales)
    for u in (0.15, 0.4, 0.72):
        for v in (0.25, 0.5, 0.75):
            n0 = sphere.normal(u, v)
            n_expected = inv_t @ n0
            n_expected /= np.linalg.norm(n_expected)
            n_actual = ellipsoid.normal(u, v)
            assert np.allclose(n_actual, n_expected, atol=1e-12, rtol=0)

    theta = 0.6
    frame = np.array(
        [
            [math.cos(theta), math.sin(theta), 0.0],
            [-math.sin(theta), math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rot_ell = rg.scale_surface_nonuniform(sphere, np.array([1.0, -1.0, 0.5]), scales, frame=frame)
    for u in (0.2, 0.6):
        for v in (0.3, 0.7):
            p = sphere.eval(u, v) - np.array([1.0, -1.0, 0.5])
            p_local = frame @ p
            expected = np.array([1.0, -1.0, 0.5]) + frame.T @ (scales * p_local)
            assert np.allclose(rot_ell.eval(u, v), expected, atol=1e-12, rtol=0)

    reflected = rg.scale_surface_nonuniform(
        sphere, center, np.array([-1.0, 1.0, 1.0])
    )
    p_orig = sphere.eval(0.3, 0.4)
    p_refl = reflected.eval(0.3, 0.4)
    assert np.allclose(p_refl, [-p_orig[0], p_orig[1], p_orig[2]], atol=1e-13, rtol=0)
    assert float(np.dot(reflected.normal(0.3, 0.4), np.array([-1.0, 1.0, 1.0]) * sphere.normal(0.3, 0.4))) < -0.999999

    flat_z = rg.scale_surface_nonuniform(sphere, center, np.array([1.0, 1.0, 0.0]))
    assert float(np.max(np.abs(flat_z.eval_grid(us, vs)[:, :, 2]))) < 1e-14

    bad_frame = np.array([[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    with pytest.raises(rg.NurbsError):
        rg.scale_surface_nonuniform(sphere, center, scales, frame=bad_frame)


def test_s10_2_s10_3_swung_and_loft_curves():
    profile = rg.NurbsCurve(
        2,
        np.array([[2.0, 0.0, 0.0], [2.5, 0.0, 1.5], [1.2, 0.0, 3.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
    )
    unit_circle_xy = rg.make_nurbs_circle(
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        1.0,
        0.0,
        math.tau,
    )
    swung = rg.make_swung_surface(profile, unit_circle_xy, alpha=1.0)
    revolved = rg.make_revolved_surface(
        profile, np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), math.tau
    )
    for u in np.linspace(0.0, 1.0, 7):
        for v in np.linspace(0.0, 1.0, 9):
            assert np.allclose(swung.eval(float(u), float(v)), revolved.eval(float(v), float(u)), atol=1e-12, rtol=0)

    bad_profile = _line_curve([1.0, 0.5, 0.0], [2.0, 0.5, 1.0])
    with pytest.raises(rg.NurbsError):
        rg.make_swung_surface(bad_profile, unit_circle_xy)

    sec0 = rg.NurbsCurve(
        2,
        np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
    )
    sec1 = rg.NurbsCurve(
        3,
        np.array(
            [[0.0, 0.0, 1.0], [0.7, 1.2, 1.0], [1.4, 0.8, 1.0], [2.0, 0.0, 1.0]],
            dtype=np.float64,
        ),
        np.array([0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0], dtype=np.float64),
    )
    sec2 = rg.make_nurbs_circle(
        np.array([1.0, 0.0, 2.5]),
        np.array([-1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        1.0,
        0.0,
        math.pi,
    )
    sec3 = rg.NurbsCurve(
        2,
        np.array([[0.0, 0.0, 4.0], [1.0, 0.5, 4.0], [2.0, 0.0, 4.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
    )
    v_params = np.array([0.0, 0.2, 0.65, 1.0], dtype=np.float64)
    lofted = rg.loft_curves([sec0, sec1, sec2, sec3], degree_v=3, v_params=v_params)
    assert lofted.is_rational
    secs_norm = [s.reparameterize_linear(0.0, 1.0) for s in (sec0, sec1, sec2, sec3)]
    for vk, sec in zip(v_params, secs_norm):
        for u in np.linspace(0.0, 1.0, 9):
            assert np.allclose(lofted.eval(float(u), float(vk)), sec.eval(float(u)), atol=1e-11, rtol=0)

    apex_secs = [
        _line_curve([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        _line_curve([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        _line_curve([0.0, 0.0, 0.0], [0.0, 1.0, 2.0]),
    ]
    collapsed_loft = rg.loft_curves(apex_secs, degree_v=2)
    for v in np.linspace(0.0, 1.0, 7):
        assert np.allclose(collapsed_loft.eval(0.0, float(v)), [0.0, 0.0, 0.0], atol=1e-13, rtol=0)


def test_a10_1_a10_2_sweeps_cylinder_torus_rmf_translational_and_noninterp():
    circle_xy = rg.make_nurbs_circle(
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        0.5,
        0.0,
        math.tau,
    )
    straight_z = _line_curve([0.0, 0.0, 0.0], [0.0, 0.0, 4.0])
    cyl_sweep = rg.make_sweep_surface_interp(circle_xy, straight_z, num_sections=8, degree_v=3)
    us = np.linspace(0.0, 1.0, 13, dtype=np.float64)
    vs = np.linspace(0.0, 1.0, 13, dtype=np.float64)
    pts = cyl_sweep.eval_grid(us, vs)
    assert float(np.max(np.abs(np.hypot(pts[:, :, 0], pts[:, :, 1]) - 0.5))) < 1e-12

    big_circle = rg.make_nurbs_circle(
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        3.0,
        0.0,
        math.tau,
    )
    errs = []
    for k_sec in (8, 16, 32):
        tor = rg.make_sweep_surface_interp(
            circle_xy, big_circle, num_sections=k_sec, degree_v=3, frame_mode="rmf"
        )
        tpts = tor.eval_grid(us, vs)
        rho = np.hypot(tpts[:, :, 0], tpts[:, :, 1])
        errs.append(float(np.max(np.abs(np.hypot(rho - 3.0, tpts[:, :, 2]) - 0.5))))
    assert errs[1] < errs[0]
    assert errs[2] < errs[1]
    assert errs[2] < 1e-3

    s_curve = rg.NurbsCurve(
        3,
        np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 2.0, 0.0],
                [2.0, -2.0, 0.0],
                [3.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
        np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64),
    )
    bar_sec = _line_curve([0.0, 0.0, 0.0], [0.2, 0.0, 0.0])
    rmf_sweep = rg.make_sweep_surface_interp(
        bar_sec, s_curve, num_sections=25, degree_v=3, frame_mode="rmf"
    )
    v_samples = np.linspace(0.0, 1.0, 41, dtype=np.float64)
    vecs = np.array([rmf_sweep.eval(1.0, float(v)) - rmf_sweep.eval(0.0, float(v)) for v in v_samples])
    dots = np.sum(vecs[:-1] * vecs[1:], axis=1) / (
        np.linalg.norm(vecs[:-1], axis=1) * np.linalg.norm(vecs[1:], axis=1)
    )
    assert float(np.min(dots)) > 0.9

    sec_nr = rg.NurbsCurve(
        2,
        np.array([[0.0, 0.0, 0.0], [0.5, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
    )
    traj_nr = rg.NurbsCurve(
        2,
        np.array([[1.0, 2.0, 0.0], [1.5, 2.5, 1.5], [2.0, 3.0, 3.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
    )
    trans_def = rg.make_sweep_surface_translational(sec_nr, traj_nr)
    t0 = traj_nr.eval(0.0)
    for u in (0.0, 0.35, 1.0):
        for v in (0.0, 0.45, 1.0):
            assert np.allclose(
                trans_def.eval(u, v),
                sec_nr.eval(u) + traj_nr.eval(v) - t0,
                atol=1e-14, rtol=0,
            )

    ref_pt = np.array([0.2, -0.3, 0.1], dtype=np.float64)
    trans_rat = rg.make_sweep_surface_translational(circle_xy, big_circle, ref_point=ref_pt)
    assert trans_rat.is_rational
    for u in (0.0, 0.3, 0.75):
        for v in (0.0, 0.4, 0.85):
            assert np.allclose(
                trans_rat.eval(u, v),
                circle_xy.eval(u) + big_circle.eval(v) - ref_pt,
                atol=1e-13, rtol=0,
            )

    centered_sec = rg.NurbsCurve(
        2,
        np.array([[0.0, 0.0, 0.0], [0.3, 0.2, 0.0], [0.6, 0.0, 0.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
    )
    scales = np.array([1.0, 1.4, 0.8], dtype=np.float64)
    noninterp = rg.make_sweep_surface_noninterp(
        centered_sec, s_curve, num_frames=12, frame_mode="rmf", scales=scales
    )
    for v in np.linspace(0.0, 1.0, 11):
        assert np.allclose(noninterp.eval(0.0, float(v)), s_curve.eval(float(v)), atol=1e-12, rtol=0)

    # This planar trajectory has x'(t)=3 and y'(t)=6-36t+36t². Its RMF
    # carries the initial curvature normal clockwise from the unit tangent.
    greville = np.convolve(noninterp.knots_v[1:-1], np.ones(3) / 3, mode="valid")
    tx = np.full_like(greville, 3.0)
    ty = 6.0 - 36.0 * greville * (1.0 - greville)
    x_axis = np.column_stack((ty, -tx, np.zeros_like(tx))) / np.hypot(tx, ty)[:, None]
    y_axis = np.array([0.0, 0.0, -1.0])
    frame_scales = np.interp(greville, [0.0, 0.5, 1.0], scales)[:, None]
    offsets = noninterp.ctrlpts[1:] - noninterp.ctrlpts[0]
    np.testing.assert_allclose(offsets[1], 0.6 * frame_scales * x_axis, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        offsets[0], frame_scales * (0.3 * x_axis + 0.2 * y_axis), atol=1e-12, rtol=0
    )


def test_a10_3_a10_4_coons_and_gordon_surfaces():
    base_cp = np.zeros((6, 6, 3), dtype=np.float64)
    for i in range(6):
        for j in range(6):
            u_val = i / 5.0
            v_val = j / 5.0
            base_cp[i, j] = [
                2.0 * u_val + 0.1 * v_val,
                3.0 * v_val - 0.1 * u_val,
                0.5 * math.sin(math.pi * u_val)
                + 0.4 * math.sin(math.pi * v_val)
                + 0.2 * u_val * v_val,
            ]
    ku_base = rg.generate_uniform_knots(3, 6)
    kv_base = rg.generate_uniform_knots(3, 6)
    base_srf = rg.NurbsSurface(3, 3, base_cp, ku_base, kv_base)

    u_params = np.array([0.0, 0.45, 1.0], dtype=np.float64)
    v_params = np.array([0.0, 0.3, 0.7, 1.0], dtype=np.float64)
    u_curves = [base_srf.extract_iso_v(float(vk)) for vk in v_params]
    v_curves = [base_srf.extract_iso_u(float(ul)) for ul in u_params]

    gordon = rg.make_gordon_surface(u_curves, v_curves, u_params, v_params, tol=1e-9)
    for vk, uc in zip(v_params, u_curves):
        for u in np.linspace(0.0, 1.0, 9):
            assert np.allclose(gordon.eval(float(u), float(vk)), uc.eval(float(u)), atol=1e-11, rtol=0)
    for ul, vc in zip(u_params, v_curves):
        for v in np.linspace(0.0, 1.0, 9):
            assert np.allclose(gordon.eval(float(ul), float(v)), vc.eval(float(v)), atol=1e-11, rtol=0)

    # With three and four stations the blending splines are quadratic and
    # cubic polynomials. SciPy supplies their interpolation weights.
    blend_u = make_interp_spline(u_params, np.eye(len(u_params)), k=2)
    blend_v = make_interp_spline(v_params, np.eye(len(v_params)), k=3)
    intersections = np.array([[uc.eval(u) for uc in u_curves] for u in u_params])
    for u, v in ((0.23, 0.61), (0.72, 0.38)):
        a, b = blend_u(u), blend_v(v)
        expected = (
            b @ np.array([uc.eval(u) for uc in u_curves])
            + a @ np.array([vc.eval(v) for vc in v_curves])
            - np.einsum("i,j,ijc->c", a, b, intersections)
        )
        np.testing.assert_allclose(gordon.eval(u, v), expected, atol=1e-11, rtol=0)

    bad_u = u_curves[0].transform_affine(np.eye(3), np.array([0.0, 0.0, 0.5]))
    with pytest.raises(rg.NurbsError):
        rg.make_gordon_surface([bad_u] + u_curves[1:], v_curves, u_params, v_params, tol=1e-9)

    c0 = u_curves[0]
    c1 = u_curves[-1]
    d0 = v_curves[0]
    d1 = v_curves[-1]
    coons_res = rg.make_coons_surface(c0, c1, d0, d1, corner_tol=1e-9)
    assert "CoonsSurfaceResult" in repr(coons_res)
    coons = coons_res.surface
    for t in np.linspace(0.0, 1.0, 9):
        assert np.allclose(coons.eval(float(t), 0.0), c0.eval(float(t)), atol=1e-12, rtol=0)
        assert np.allclose(coons.eval(float(t), 1.0), c1.eval(float(t)), atol=1e-12, rtol=0)
        assert np.allclose(coons.eval(0.0, float(t)), d0.eval(float(t)), atol=1e-12, rtol=0)
        assert np.allclose(coons.eval(1.0, float(t)), d1.eval(float(t)), atol=1e-12, rtol=0)

    gordon_2x2 = rg.make_gordon_surface(
        [c0, c1],
        [d0, d1],
        np.array([0.0, 1.0], dtype=np.float64),
        np.array([0.0, 1.0], dtype=np.float64),
        tol=1e-9,
    )
    us_chk = np.linspace(0.0, 1.0, 7, dtype=np.float64)
    vs_chk = np.linspace(0.0, 1.0, 7, dtype=np.float64)
    assert np.allclose(gordon_2x2.eval_grid(us_chk, vs_chk), coons.eval_grid(us_chk, vs_chk), atol=1e-11, rtol=0)
    corners = np.array([[c0.eval(0.0), c1.eval(0.0)], [c0.eval(1.0), c1.eval(1.0)]])
    for u, v in ((0.23, 0.61), (0.72, 0.38)):
        corner_blend = np.einsum("i,j,ijc->c", [1 - u, u], [1 - v, v], corners)
        expected = (
            (1 - v) * c0.eval(u) + v * c1.eval(u)
            + (1 - u) * d0.eval(v) + u * d1.eval(v) - corner_blend
        )
        np.testing.assert_allclose(coons.eval(u, v), expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(gordon_2x2.eval(u, v), expected, atol=1e-11, rtol=0)

    q00 = np.array([0.0, 0.0, 0.0])
    q10 = np.array([2.0, 0.0, 0.5])
    q01 = np.array([0.0, 3.0, -0.5])
    q11 = np.array([2.0, 3.0, 1.0])
    bilin_coons = rg.make_coons_surface(
        _line_curve(q00.tolist(), q10.tolist()),
        _line_curve(q01.tolist(), q11.tolist()),
        _line_curve(q00.tolist(), q01.tolist()),
        _line_curve(q10.tolist(), q11.tolist()),
    )
    bilin_ref = rg.make_bilinear_surface(q00, q10, q01, q11)
    assert bilin_coons.max_corner_twist_mismatch < 1e-14
    assert np.allclose(
        bilin_coons.surface.eval_grid(us_chk, vs_chk),
        bilin_ref.eval_grid(us_chk, vs_chk),
        atol=1e-13, rtol=0,
    )

    with pytest.raises(rg.NurbsError):
        rg.make_coons_surface(bad_u, c1, d0, d1, corner_tol=1e-9)

    c0_tw = _line_curve([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    c1_tw = rg.NurbsCurve(
        2,
        np.array([[0.0, 1.0, 0.0], [0.5, 1.0, 0.8], [1.0, 1.0, 0.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
    )
    d0_tw = _line_curve([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    d1_tw = _line_curve([1.0, 0.0, 0.0], [1.0, 1.0, 0.0])
    tw_res = rg.make_coons_surface(c0_tw, c1_tw, d0_tw, d1_tw)
    assert tw_res.max_corner_twist_mismatch > 0.5
