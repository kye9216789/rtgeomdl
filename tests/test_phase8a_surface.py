from __future__ import annotations

import math

import numpy as np
import pytest
from geomdl import BSpline as geomdl_BSpline
from geomdl import NURBS as geomdl_NURBS
from geomdl import operations as geomdl_operations

import rtgeomdl as rg
from rtgeomdl.compat import BSpline as compat_BSpline
from rtgeomdl.compat import NURBS as compat_NURBS
from rtgeomdl.compat import operations as compat_operations


def _unit_circle_9() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = math.sqrt(0.5)
    pts = np.array(
        [
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [-1.0, 1.0],
            [-1.0, 0.0],
            [-1.0, -1.0],
            [0.0, -1.0],
            [1.0, -1.0],
            [1.0, 0.0],
        ],
        dtype=np.float64,
    )
    weights = np.array([1.0, w, 1.0, w, 1.0, w, 1.0, w, 1.0], dtype=np.float64)
    knots = np.array(
        [0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0],
        dtype=np.float64,
    )
    return pts, weights, knots


def _make_asymmetric_bspline() -> tuple[rg.NurbsSurface, geomdl_BSpline.Surface]:
    ctrlpts = np.zeros((4, 5, 3), dtype=np.float64)
    for i in range(4):
        for j in range(5):
            x = float(i) * 1.2 + 0.15 * math.sin(float(j))
            y = float(j) * 0.8 + 0.1 * float(i)
            z = 0.4 * math.sin(0.9 * float(i) + 0.7 * float(j)) + 0.12 * float(i * j)
            ctrlpts[i, j] = [x, y, z]
    knots_u = np.array([0.0, 0.0, 0.0, 0.4, 1.0, 1.0, 1.0], dtype=np.float64)
    knots_v = np.array([0.0, 0.0, 0.0, 0.0, 0.65, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)

    rt_srf = rg.NurbsSurface(2, 3, ctrlpts, knots_u, knots_v)
    g_srf = geomdl_BSpline.Surface()
    g_srf.degree_u = 2
    g_srf.degree_v = 3
    g_srf.ctrlpts2d = ctrlpts.tolist()
    g_srf.knotvector_u = knots_u.tolist()
    g_srf.knotvector_v = knots_v.tolist()
    return rt_srf, g_srf


def _make_cylinder(
    radius: float = 2.0,
    height: float = 3.0,
) -> tuple[rg.NurbsSurface, geomdl_NURBS.Surface]:
    circ_xy, circ_w, knots_u = _unit_circle_9()
    ctrlpts = np.zeros((9, 2, 3), dtype=np.float64)
    weights = np.zeros((9, 2), dtype=np.float64)
    for i in range(9):
        for j, z in enumerate((0.0, height)):
            ctrlpts[i, j] = [radius * circ_xy[i, 0], radius * circ_xy[i, 1], z]
            weights[i, j] = circ_w[i]
    knots_v = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)

    rt_srf = rg.NurbsSurface(2, 1, ctrlpts, knots_u, knots_v, weights)
    g_srf = geomdl_NURBS.Surface()
    g_srf.degree_u = 2
    g_srf.degree_v = 1
    g_srf.ctrlpts_size_u = 9
    g_srf.ctrlpts_size_v = 2
    g_srf.ctrlpts = ctrlpts.reshape(-1, 3).tolist()
    g_srf.weights = weights.reshape(-1).tolist()
    g_srf.knotvector_u = knots_u.tolist()
    g_srf.knotvector_v = knots_v.tolist()
    return rt_srf, g_srf


def _make_sphere(radius: float = 2.5) -> tuple[rg.NurbsSurface, geomdl_NURBS.Surface]:
    circ_xy, circ_w, knots_u = _unit_circle_9()
    w_half = math.sqrt(0.5)
    semi_rz = np.array(
        [
            [0.0, -1.0],
            [1.0, -1.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=np.float64,
    )
    semi_w = np.array([1.0, w_half, 1.0, w_half, 1.0], dtype=np.float64)
    knots_v = np.array([0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)

    ctrlpts = np.zeros((9, 5, 3), dtype=np.float64)
    weights = np.zeros((9, 5), dtype=np.float64)
    for i in range(9):
        for j in range(5):
            r_lat = radius * semi_rz[j, 0]
            z_lat = radius * semi_rz[j, 1]
            ctrlpts[i, j] = [r_lat * circ_xy[i, 0], r_lat * circ_xy[i, 1], z_lat]
            weights[i, j] = circ_w[i] * semi_w[j]

    rt_srf = rg.NurbsSurface(2, 2, ctrlpts, knots_u, knots_v, weights)
    g_srf = geomdl_NURBS.Surface()
    g_srf.degree_u = 2
    g_srf.degree_v = 2
    g_srf.ctrlpts_size_u = 9
    g_srf.ctrlpts_size_v = 5
    g_srf.ctrlpts = ctrlpts.reshape(-1, 3).tolist()
    g_srf.weights = weights.reshape(-1).tolist()
    g_srf.knotvector_u = knots_u.tolist()
    g_srf.knotvector_v = knots_v.tolist()
    return rt_srf, g_srf


def _make_torus(
    major_r: float = 3.0,
    minor_r: float = 1.0,
) -> tuple[rg.NurbsSurface, geomdl_NURBS.Surface]:
    circ_xy, circ_w, knots = _unit_circle_9()
    ctrlpts = np.zeros((9, 9, 3), dtype=np.float64)
    weights = np.zeros((9, 9), dtype=np.float64)
    for i in range(9):
        for j in range(9):
            radial = major_r + minor_r * circ_xy[j, 0]
            z = minor_r * circ_xy[j, 1]
            ctrlpts[i, j] = [radial * circ_xy[i, 0], radial * circ_xy[i, 1], z]
            weights[i, j] = circ_w[i] * circ_w[j]

    rt_srf = rg.NurbsSurface(2, 2, ctrlpts, knots, knots, weights)
    g_srf = geomdl_NURBS.Surface()
    g_srf.degree_u = 2
    g_srf.degree_v = 2
    g_srf.ctrlpts_size_u = 9
    g_srf.ctrlpts_size_v = 9
    g_srf.ctrlpts = ctrlpts.reshape(-1, 3).tolist()
    g_srf.weights = weights.reshape(-1).tolist()
    g_srf.knotvector_u = knots.tolist()
    g_srf.knotvector_v = knots.tolist()
    return rt_srf, g_srf


def test_surface_metadata_validation_and_aabb():
    srf, _ = _make_asymmetric_bspline()
    assert srf.degree_u == 2
    assert srf.degree_v == 3
    assert srf.dim == 3
    assert srf.num_ctrlpts_u == 4
    assert srf.num_ctrlpts_v == 5
    assert not srf.is_rational
    assert srf.is_clamped_u
    assert srf.is_clamped_v
    assert srf.domain_u == (0.0, 1.0)
    assert srf.domain_v == (0.0, 1.0)
    assert srf.ctrlpts.shape == (4, 5, 3)
    assert srf.knots_u.shape == (7,)
    assert srf.knots_v.shape == (9,)
    assert srf.weights is None
    assert "NurbsSurface" in repr(srf)

    aabb = srf.hull_aabb()
    assert np.allclose(aabb.min, srf.ctrlpts.min(axis=(0, 1)), atol=1e-15, rtol=0)
    assert np.allclose(aabb.max, srf.ctrlpts.max(axis=(0, 1)), atol=1e-15, rtol=0)

    cyl, _ = _make_cylinder()
    assert cyl.is_rational
    assert cyl.weights is not None
    assert cyl.weights.shape == (9, 2)

    f_ctrlpts = np.asfortranarray(srf.ctrlpts)
    with pytest.raises(ValueError):
        rg.NurbsSurface(2, 3, f_ctrlpts, srf.knots_u, srf.knots_v)

    bad_weights = np.ones((5, 4), dtype=np.float64)
    with pytest.raises(ValueError):
        rg.NurbsSurface(2, 3, srf.ctrlpts, srf.knots_u, srf.knots_v, bad_weights)

    with pytest.raises(rg.DomainError):
        srf.eval(-0.01, 0.5)
    with pytest.raises(rg.DomainError):
        srf.eval(0.5, 1.01)


@pytest.mark.parametrize("factory", [_make_asymmetric_bspline, _make_cylinder, _make_sphere, _make_torus])
def test_eval_batch_grid_parity_against_geomdl(factory):
    rt_srf, g_srf = factory()
    us = np.array([0.0, 0.13, 0.25, 0.47, 0.72, 0.89, 1.0], dtype=np.float64)
    vs = np.array([0.0, 0.19, 0.5, 0.63, 0.81, 1.0], dtype=np.float64)

    grid = rt_srf.eval_grid(us, vs)
    assert grid.shape == (len(us), len(vs), 3)

    pair_us = np.repeat(us, len(vs))
    pair_vs = np.tile(vs, len(us))
    batch = rt_srf.eval_batch(pair_us, pair_vs)
    assert batch.shape == (len(us) * len(vs), 3)
    assert np.allclose(batch, grid.reshape(-1, 3), atol=1e-13, rtol=0)

    for i, u in enumerate(us):
        for j, v in enumerate(vs):
            pt_rt = rt_srf.eval(float(u), float(v))
            pt_g = np.array(g_srf.evaluate_single((float(u), float(v))), dtype=np.float64)
            assert np.allclose(pt_rt, pt_g, atol=1e-12, rtol=0)
            assert np.allclose(grid[i, j], pt_g, atol=1e-12, rtol=0)


def test_analytic_quadric_radii():
    cyl, _ = _make_cylinder(radius=2.25, height=4.0)
    us = np.linspace(0.0, 1.0, 17, dtype=np.float64)
    vs = np.linspace(0.0, 1.0, 7, dtype=np.float64)
    pts_cyl = cyl.eval_grid(us, vs)
    assert np.allclose(np.hypot(pts_cyl[:, :, 0], pts_cyl[:, :, 1]), 2.25, atol=1e-12, rtol=0)
    assert np.allclose(pts_cyl[:, :, 2], 4.0 * vs[None, :], atol=1e-12, rtol=0)

    sph, _ = _make_sphere(radius=3.5)
    pts_sph = sph.eval_grid(us, vs)
    assert np.allclose(np.linalg.norm(pts_sph, axis=2), 3.5, atol=1e-12, rtol=0)

    tor, _ = _make_torus(major_r=3.0, minor_r=1.0)
    pts_tor = tor.eval_grid(us, vs)
    rho = np.hypot(pts_tor[:, :, 0], pts_tor[:, :, 1])
    tube_dist = np.hypot(rho - 3.0, pts_tor[:, :, 2])
    assert np.allclose(tube_dist, 1.0, atol=1e-12, rtol=0)


def test_eval_ders_parity_via_cpts_batch_and_higher_order():
    bspline_rt, bspline_g = _make_asymmetric_bspline()
    tor_rt, tor_g = _make_torus(major_r=3.0, minor_r=1.0)

    samples = [(0.17, 0.23), (0.4, 0.65), (0.73, 0.88)]
    us = np.array([p[0] for p in samples], dtype=np.float64)
    vs = np.array([p[1] for p in samples], dtype=np.float64)

    for rt_srf, g_srf in ((bspline_rt, bspline_g), (tor_rt, tor_g)):
        batch_d = rt_srf.eval_ders_batch(us, vs, 2)
        assert batch_d.shape == (len(samples), 3, 3, 3)
        for idx, (u, v) in enumerate(samples):
            d_rt = rt_srf.eval_ders(u, v, 2)
            d_cpts = rt_srf.eval_ders_via_cpts(u, v, 2)
            d_g = np.array(g_srf.derivatives(u, v, 2), dtype=np.float64)
            assert np.allclose(d_rt, d_cpts, atol=1e-11, rtol=0)
            assert np.allclose(batch_d[idx], d_rt, atol=1e-12, rtol=0)
            for k in range(3):
                for l in range(3 - k):
                    assert np.allclose(d_rt[k, l], d_g[k, l], atol=1e-9, rtol=0)

    d_high_b = bspline_rt.eval_ders(0.31, 0.44, 4)
    d_high_b_cpts = bspline_rt.eval_ders_via_cpts(0.31, 0.44, 4)
    assert d_high_b.shape == (5, 5, 3)
    assert np.allclose(d_high_b, d_high_b_cpts, atol=1e-10, rtol=0)
    assert np.allclose(d_high_b[3, 0], 0.0, atol=1e-13, rtol=0)
    assert np.allclose(d_high_b[4, 0], 0.0, atol=1e-13, rtol=0)
    assert np.allclose(d_high_b[0, 4], 0.0, atol=1e-13, rtol=0)

    u0, v0 = 0.17, 0.21
    h = 1e-5
    d_high_r = tor_rt.eval_ders(u0, v0, 3)
    d_high_r_cpts = tor_rt.eval_ders_via_cpts(u0, v0, 3)
    assert d_high_r.shape == (4, 4, 3)
    assert np.allclose(d_high_r, d_high_r_cpts, atol=1e-10, rtol=0)

    fd_uuu = (tor_rt.eval_ders(u0 + h, v0, 2)[2, 0] - tor_rt.eval_ders(u0 - h, v0, 2)[2, 0]) / (2.0 * h)
    fd_uuv = (tor_rt.eval_ders(u0, v0 + h, 2)[2, 0] - tor_rt.eval_ders(u0, v0 - h, 2)[2, 0]) / (2.0 * h)
    fd_uvv = (tor_rt.eval_ders(u0 + h, v0, 2)[0, 2] - tor_rt.eval_ders(u0 - h, v0, 2)[0, 2]) / (2.0 * h)
    fd_vvv = (tor_rt.eval_ders(u0, v0 + h, 2)[0, 2] - tor_rt.eval_ders(u0, v0 - h, 2)[0, 2]) / (2.0 * h)

    assert np.linalg.norm(d_high_r[3, 0]) > 1.0
    assert np.linalg.norm(d_high_r[0, 3]) > 1.0
    assert np.allclose(d_high_r[3, 0], fd_uuu, rtol=1e-6, atol=1e-6)
    assert np.allclose(d_high_r[2, 1], fd_uuv, rtol=1e-6, atol=1e-6)
    assert np.allclose(d_high_r[1, 2], fd_uvv, rtol=1e-6, atol=1e-6)
    assert np.allclose(d_high_r[0, 3], fd_vvv, rtol=1e-6, atol=1e-6)


def test_eval_ders_one_sided_at_c0_crease():
    ctrlpts = np.array(
        [
            [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[1.0, 0.0, 1.0], [1.0, 1.0, 1.0]],
            [[2.0, 0.0, 0.0], [2.0, 1.0, 0.0]],
        ],
        dtype=np.float64,
    )
    knots_u = np.array([0.0, 0.0, 0.5, 1.0, 1.0], dtype=np.float64)
    knots_v = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    roof = rg.NurbsSurface(1, 1, ctrlpts, knots_u, knots_v)

    d_left = roof.eval_ders(0.5, 0.5, 1, side_u="left", side_v="right")
    d_right = roof.eval_ders(0.5, 0.5, 1, side_u="right", side_v="right")
    assert np.allclose(d_left[1, 0], [2.0, 0.0, 2.0], atol=1e-12, rtol=0)
    assert np.allclose(d_right[1, 0], [2.0, 0.0, -2.0], atol=1e-12, rtol=0)

    n_left = roof.normal(0.5, 0.5, side_u="left", side_v="right")
    n_right = roof.normal(0.5, 0.5, side_u="right", side_v="right")
    assert np.allclose(n_left, [-math.sqrt(0.5), 0.0, math.sqrt(0.5)], atol=1e-12, rtol=0)
    assert np.allclose(n_right, [math.sqrt(0.5), 0.0, math.sqrt(0.5)], atol=1e-12, rtol=0)


def test_normals_and_curvatures():
    bspline_rt, bspline_g = _make_asymmetric_bspline()
    cyl_rt, cyl_g = _make_cylinder(radius=2.0, height=3.0)
    sph_rt, sph_g = _make_sphere(radius=2.5)
    tor_rt, tor_g = _make_torus(major_r=3.0, minor_r=1.0)

    us = np.array([0.11, 0.37, 0.62, 0.88], dtype=np.float64)
    vs = np.array([0.21, 0.43, 0.58, 0.79], dtype=np.float64)

    for rt_srf, g_srf in (
        (bspline_rt, bspline_g),
        (cyl_rt, cyl_g),
        (sph_rt, sph_g),
        (tor_rt, tor_g),
    ):
        nb = rt_srf.normal_batch(us, vs)
        assert nb.shape == (len(us), 3)
        for idx, (u, v) in enumerate(zip(us, vs)):
            n_rt = rt_srf.normal(float(u), float(v))
            _, n_g = geomdl_operations.normal(g_srf, (float(u), float(v)), normalize=True)
            assert np.allclose(n_rt, np.array(n_g, dtype=np.float64), atol=1e-9, rtol=0)
            assert np.allclose(nb[idx], n_rt, atol=1e-12, rtol=0)

    n_south = sph_rt.normal(0.15, 0.0)
    n_north = sph_rt.normal(0.35, 1.0)
    assert np.allclose(np.abs(n_south), [0.0, 0.0, 1.0], atol=1e-12, rtol=0)
    assert np.allclose(np.abs(n_north), [0.0, 0.0, 1.0], atol=1e-12, rtol=0)
    assert np.isclose(np.linalg.norm(n_south), 1.0, atol=1e-12, rtol=0)
    assert np.isclose(np.linalg.norm(n_north), 1.0, atol=1e-12, rtol=0)

    radius = 2.5
    curv_sph = sph_rt.curvature(0.21, 0.37)
    assert not curv_sph.degenerate
    assert np.isclose(curv_sph.gaussian, 1.0 / (radius * radius), atol=1e-10, rtol=0)
    assert np.isclose(abs(curv_sph.mean), 1.0 / radius, atol=1e-10, rtol=0)
    # At an umbilic, the nearly zero H²-K discriminant has roundoff at
    # curvature-squared scale, which is amplified by the square root.
    principal_roundoff = 4 * np.sqrt(np.finfo(float).eps) / radius
    assert abs(curv_sph.principal_min - curv_sph.principal_max) < principal_roundoff
    np.testing.assert_allclose(
        [curv_sph.principal_min, curv_sph.principal_max],
        curv_sph.mean, atol=principal_roundoff, rtol=0,
    )
    assert np.allclose(curv_sph.normal, sph_rt.normal(0.21, 0.37), atol=1e-12, rtol=0)
    assert "SurfaceCurvature" in repr(curv_sph)

    curv_pole = sph_rt.curvature(0.2, 0.0)
    assert curv_pole.degenerate

    major_r, minor_r = 3.0, 1.0
    curv_outer = tor_rt.curvature(0.15, 0.0)
    curv_inner = tor_rt.curvature(0.15, 0.5)
    curv_top = tor_rt.curvature(0.15, 0.25)
    assert not curv_outer.degenerate and curv_outer.gaussian > 0.0
    assert np.isclose(curv_outer.gaussian, 1.0 / (minor_r * (major_r + minor_r)), atol=1e-10, rtol=0)
    assert not curv_inner.degenerate and curv_inner.gaussian < 0.0
    assert np.isclose(curv_inner.gaussian, -1.0 / (minor_r * (major_r - minor_r)), atol=1e-10, rtol=0)
    assert np.isclose(curv_top.gaussian, 0.0, atol=1e-10, rtol=0)


def test_invert_tangent_exact_offplane_anisotropic_and_pole():
    srf, _ = _make_asymmetric_bspline()
    u, v = 0.37, 0.52
    d1 = srf.eval_ders(u, v, 1)
    su, sv = d1[1, 0], d1[0, 1]
    n_vec = srf.normal(u, v)

    du_true, dv_true = 1.75, -0.625
    t_exact = np.ascontiguousarray(du_true * su + dv_true * sv, dtype=np.float64)
    inv_exact = srf.invert_tangent(u, v, t_exact)
    assert abs(inv_exact.du - du_true) < 1e-12
    assert abs(inv_exact.dv - dv_true) < 1e-12
    assert inv_exact.normal_residual < 1e-12
    assert "SurfaceTangentInversion" in repr(inv_exact)

    alpha = 2.35
    t_off = np.ascontiguousarray(t_exact + alpha * n_vec, dtype=np.float64)
    inv_off = srf.invert_tangent(u, v, t_off)
    assert abs(inv_off.du - du_true) < 1e-12
    assert abs(inv_off.dv - dv_true) < 1e-12
    assert abs(inv_off.normal_residual - alpha) < 1e-12

    aniso_cp = np.array(
        [
            [[0.0, 0.0, 0.0], [0.0, 1e-4, 0.0]],
            [[1.0, 0.0, 0.0], [1.0, 1e-4, 0.0]],
        ],
        dtype=np.float64,
    )
    knots = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    aniso = rg.NurbsSurface(1, 1, aniso_cp, knots, knots)
    t_aniso = np.array([0.4, 3.0e-4, 0.25], dtype=np.float64)
    inv_aniso = aniso.invert_tangent(0.5, 0.5, t_aniso)
    assert abs(inv_aniso.du - 0.4) < 1e-12
    assert abs(inv_aniso.dv - 3.0) < 1e-9
    assert abs(inv_aniso.normal_residual - 0.25) < 1e-12

    sph, _ = _make_sphere(radius=2.5)
    with pytest.raises(rg.SingularSystemError):
        sph.invert_tangent(0.2, 0.0, np.array([1.0, 0.0, 0.0], dtype=np.float64))


def test_project_point_and_batch_frozen_arrays():
    srf, _ = _make_asymmetric_bspline()
    u_true, v_true = 0.33, 0.71
    pt_on = srf.eval(u_true, v_true)
    res_on = srf.project_point(pt_on)
    assert res_on.converged
    assert res_on.distance < 1e-12
    assert abs(res_on.u - u_true) < 1e-10
    assert abs(res_on.v - v_true) < 1e-10
    assert np.allclose(res_on.point, pt_on, atol=1e-12, rtol=0)
    assert "SurfaceProjectionResult" in repr(res_on)

    assert not res_on.point.flags.writeable
    with pytest.raises(ValueError):
        res_on.point[0] = 99.0

    sph, _ = _make_sphere(radius=2.5)
    direction = np.array([1.0, 2.0, -1.5], dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    query_sph = np.ascontiguousarray(4.0 * direction, dtype=np.float64)
    res_sph = sph.project_point(query_sph)
    assert res_sph.converged
    assert abs(res_sph.distance - 1.5) < 1e-10
    assert np.allclose(res_sph.point, 2.5 * direction, atol=1e-10, rtol=0)

    plane_cp = np.array(
        [
            [[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            [[3.0, 0.0, 0.0], [3.0, 2.0, 0.0]],
        ],
        dtype=np.float64,
    )
    k01 = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    plane = rg.NurbsSurface(1, 1, plane_cp, k01, k01)

    res_edge = plane.project_point(np.array([-1.5, 1.0, 2.0], dtype=np.float64))
    assert res_edge.converged
    assert abs(res_edge.u - 0.0) < 1e-12
    assert abs(res_edge.v - 0.5) < 1e-12
    assert np.allclose(res_edge.point, [0.0, 1.0, 0.0], atol=1e-12, rtol=0)
    assert abs(res_edge.distance - math.hypot(1.5, 2.0)) < 1e-12

    res_corner = plane.project_point(np.array([5.0, 4.0, -1.0], dtype=np.float64))
    assert res_corner.converged
    assert abs(res_corner.u - 1.0) < 1e-12
    assert abs(res_corner.v - 1.0) < 1e-12
    assert np.allclose(res_corner.point, [3.0, 2.0, 0.0], atol=1e-12, rtol=0)
    assert abs(res_corner.distance - math.sqrt(4.0 + 4.0 + 1.0)) < 1e-12

    targets = np.array(
        [
            [-1.5, 1.0, 2.0],
            [1.5, 1.0, 0.5],
            [5.0, 4.0, -1.0],
        ],
        dtype=np.float64,
    )
    batch = plane.project_points_batch(targets)
    assert len(batch) == 3
    assert "BatchSurfaceProjection" in repr(batch)
    assert "3" in repr(batch)
    assert np.all(batch.converged)
    assert np.allclose(batch.params_u, [0.0, 0.5, 1.0], atol=1e-12, rtol=0)
    assert np.allclose(batch.params_v, [0.5, 0.5, 1.0], atol=1e-12, rtol=0)
    assert np.allclose(batch.points, [[0.0, 1.0, 0.0], [1.5, 1.0, 0.0], [3.0, 2.0, 0.0]], atol=1e-12, rtol=0)

    for arr in (
        batch.params_u,
        batch.params_v,
        batch.points,
        batch.distances,
        batch.iterations,
        batch.converged,
    ):
        assert not arr.flags.writeable

    with pytest.raises(ValueError):
        batch.params_u[0] = 0.2
    with pytest.raises(ValueError):
        batch.params_v[0] = 0.2
    with pytest.raises(ValueError):
        batch.points[0, 0] = 0.2
    with pytest.raises(ValueError):
        batch.distances[0] = 0.2
    with pytest.raises(ValueError):
        batch.iterations[0] = 5
    with pytest.raises(ValueError):
        batch.converged[0] = False


def test_compat_bspline_nurbs_surface_and_normal_parity():
    rt_b, g_b = _make_asymmetric_bspline()
    c_b = compat_BSpline.Surface()
    c_b.degree_u = 2
    c_b.degree_v = 3
    c_b.ctrlpts2d = rt_b.ctrlpts.tolist()
    c_b.knotvector_u = rt_b.knots_u.tolist()
    c_b.knotvector_v = rt_b.knots_v.tolist()
    c_b.delta = (0.25, 0.2)

    assert not c_b.rational
    assert c_b.ctrlpts_size_u == 4
    assert c_b.ctrlpts_size_v == 5
    assert c_b.sample_size_u == 5
    assert c_b.sample_size_v == 6
    assert c_b.domain == [(0.0, 1.0), (0.0, 1.0)]
    assert len(c_b.evalpts) == 30
    assert np.allclose(c_b.bbox[0], g_b.bbox[0], atol=1e-12, rtol=0)
    assert np.allclose(c_b.bbox[1], g_b.bbox[1], atol=1e-12, rtol=0)
    assert np.allclose(c_b.evaluate_single((0.35, 0.62)), g_b.evaluate_single((0.35, 0.62)), atol=1e-12, rtol=0)

    pairs = [(0.1, 0.2), (0.45, 0.75), (0.9, 0.15)]
    assert np.allclose(c_b.evaluate_list(pairs), g_b.evaluate_list(pairs), atol=1e-12, rtol=0)
    ders_cb = c_b.derivatives(0.35, 0.62, 2)
    ders_gb = g_b.derivatives(0.35, 0.62, 2)
    for k in range(3):
        for l in range(3 - k):
            assert np.allclose(ders_cb[k][l], ders_gb[k][l], atol=1e-9, rtol=0)

    c_b_flat = compat_BSpline.Surface()
    c_b_flat.degree_u = 2
    c_b_flat.degree_v = 3
    c_b_flat.ctrlpts_size_u = 4
    c_b_flat.ctrlpts_size_v = 5
    c_b_flat.ctrlpts = c_b.ctrlpts
    c_b_flat.knotvector_u = c_b.knotvector_u
    c_b_flat.knotvector_v = c_b.knotvector_v
    assert np.allclose(c_b_flat.evaluate_single((0.35, 0.62)), c_b.evaluate_single((0.35, 0.62)), atol=1e-13, rtol=0)

    roundtrip_b = compat_BSpline.Surface.from_rtgeomdl(c_b.to_rtgeomdl())
    assert np.allclose(roundtrip_b.evaluate_single((0.35, 0.62)), c_b.evaluate_single((0.35, 0.62)), atol=1e-13, rtol=0)

    n_compat_norm = compat_operations.normal(c_b, (0.35, 0.62), normalize=True)
    n_geomdl_norm = geomdl_operations.normal(g_b, (0.35, 0.62), normalize=True)
    assert np.allclose(n_compat_norm[0], n_geomdl_norm[0], atol=1e-12, rtol=0)
    assert np.allclose(n_compat_norm[1], n_geomdl_norm[1], atol=1e-9, rtol=0)

    n_compat_raw = compat_operations.normal(c_b, (0.35, 0.62), normalize=False)
    n_geomdl_raw = geomdl_operations.normal(g_b, (0.35, 0.62), normalize=False)
    assert np.allclose(n_compat_raw[0], n_geomdl_raw[0], atol=1e-12, rtol=0)
    assert np.allclose(n_compat_raw[1], n_geomdl_raw[1], atol=1e-9, rtol=0)

    n_compat_list = compat_operations.normal(c_b, pairs, normalize=True)
    n_geomdl_list = geomdl_operations.normal(g_b, pairs, normalize=True)
    assert len(n_compat_list) == len(pairs)
    for got, exp in zip(n_compat_list, n_geomdl_list):
        assert np.allclose(got[0], exp[0], atol=1e-12, rtol=0)
        assert np.allclose(got[1], exp[1], atol=1e-9, rtol=0)

    rt_n, g_n = _make_torus(major_r=3.0, minor_r=1.0)
    c_n = compat_NURBS.Surface()
    c_n.degree_u = 2
    c_n.degree_v = 2
    c_n.ctrlpts2d = rt_n.ctrlpts.tolist()
    assert rt_n.weights is not None
    c_n.weights = rt_n.weights.reshape(-1).tolist()
    c_n.knotvector_u = rt_n.knots_u.tolist()
    c_n.knotvector_v = rt_n.knots_v.tolist()
    c_n.sample_size_u = 6
    c_n.sample_size_v = 5

    assert c_n.rational
    assert len(c_n.evalpts) == 30
    assert np.allclose(c_n.evaluate_single((0.22, 0.68)), g_n.evaluate_single((0.22, 0.68)), atol=1e-12, rtol=0)
    assert np.allclose(c_n.evaluate_list(pairs), g_n.evaluate_list(pairs), atol=1e-12, rtol=0)
    ders_cn = c_n.derivatives(0.22, 0.68, 2)
    ders_gn = g_n.derivatives(0.22, 0.68, 2)
    for k in range(3):
        for l in range(3 - k):
            assert np.allclose(ders_cn[k][l], ders_gn[k][l], atol=1e-9, rtol=0)

    c_n_w = compat_NURBS.Surface()
    c_n_w.degree_u = 2
    c_n_w.degree_v = 2
    c_n_w.ctrlpts_size_u = 9
    c_n_w.ctrlpts_size_v = 9
    c_n_w.ctrlptsw = c_n.ctrlptsw
    c_n_w.knotvector_u = c_n.knotvector_u
    c_n_w.knotvector_v = c_n.knotvector_v
    assert np.allclose(c_n_w.evaluate_single((0.22, 0.68)), c_n.evaluate_single((0.22, 0.68)), atol=1e-12, rtol=0)

    roundtrip_n = compat_NURBS.Surface.from_rtgeomdl(c_n.to_rtgeomdl())
    assert np.allclose(roundtrip_n.evaluate_single((0.22, 0.68)), c_n.evaluate_single((0.22, 0.68)), atol=1e-12, rtol=0)

    n_tor_compat = compat_operations.normal(c_n, (0.22, 0.68), normalize=True)
    n_tor_geomdl = geomdl_operations.normal(g_n, (0.22, 0.68), normalize=True)
    assert np.allclose(n_tor_compat[0], n_tor_geomdl[0], atol=1e-12, rtol=0)
    assert np.allclose(n_tor_compat[1], n_tor_geomdl[1], atol=1e-9, rtol=0)
