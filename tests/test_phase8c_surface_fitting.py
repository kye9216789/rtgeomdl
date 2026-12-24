import math

import numpy as np
import pytest
from geomdl import fitting as geomdl_fitting

import rtgeomdl as rg
from rtgeomdl import compat


def _sample_surface_grid(nu: int, nv: int, scale_z: float = 1.0) -> np.ndarray:
    xs = np.linspace(0.0, 4.0, nu, dtype=np.float64)
    ys = np.linspace(-1.5, 2.5, nv, dtype=np.float64)
    grid = np.zeros((nu, nv, 3), dtype=np.float64)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            z = scale_z * (0.4 * math.sin(0.9 * x) * math.cos(0.7 * y) + 0.08 * x * y)
            grid[i, j] = [x, y, z]
    return np.ascontiguousarray(grid, dtype=np.float64)


def test_a9_4_interpolate_surface_exact_recovery_and_geomdl_parity():
    grid = _sample_surface_grid(6, 5)
    srf = rg.interpolate_surface(grid, 3, 2, method="chord")
    assert srf.degree_u == 3
    assert srf.degree_v == 2
    assert srf.num_ctrlpts_u == 6
    assert srf.num_ctrlpts_v == 5

    u_bar, v_bar = rg.parameterize_grid(grid, method="chord")
    eval_grid = srf.eval_grid(u_bar, v_bar)
    assert np.allclose(eval_grid, grid, atol=1e-12, rtol=0)

    nu, nv = 6, 5
    u_unif = np.linspace(0.0, 1.0, nu, dtype=np.float64)
    v_unif = np.linspace(0.0, 1.0, nv, dtype=np.float64)
    ku = rg.average_knots(3, u_unif)
    kv = rg.average_knots(2, v_unif)
    cp_true = np.zeros((nu, nv, 3), dtype=np.float64)
    for i in range(nu):
        for j in range(nv):
            cp_true[i, j] = [
                float(i) * 1.1 + 0.1 * math.sin(j),
                float(j) * 0.9 - 0.05 * math.cos(i),
                0.3 * math.sin(i + 0.5 * j) + 0.2 * math.cos(i - j),
            ]
    srf_true = rg.NurbsSurface(3, 2, cp_true, ku, kv)
    sampled = srf_true.eval_grid(u_unif, v_unif)
    recovered = rg.interpolate_surface(sampled, 3, 2, method="uniform")
    assert np.allclose(recovered.ctrlpts, cp_true, atol=1e-10, rtol=0)
    assert np.allclose(recovered.knots_u, ku, atol=1e-14, rtol=0)
    assert np.allclose(recovered.knots_v, kv, atol=1e-14, rtol=0)

    flat_pts = grid.reshape(-1, 3).tolist()
    for method, centripetal in [("chord", False), ("centripetal", True)]:
        rt_srf = rg.interpolate_surface(grid, 3, 2, method=method)
        g_srf = geomdl_fitting.interpolate_surface(
            flat_pts, 6, 5, 3, 2, centripetal=centripetal
        )
        assert np.allclose(rt_srf.knots_u, g_srf.knotvector_u, atol=1e-12, rtol=0)
        assert np.allclose(rt_srf.knots_v, g_srf.knotvector_v, atol=1e-12, rtol=0)
        assert np.allclose(rt_srf.ctrlpts.reshape(-1, 3), g_srf.ctrlpts, atol=1e-9, rtol=0)
        for u in (0.0, 0.23, 0.57, 1.0):
            for v in (0.0, 0.31, 0.79, 1.0):
                assert np.allclose(
                    rt_srf.eval(u, v),
                    g_srf.evaluate_single((u, v)),
                    atol=1e-9, rtol=0,
                )

    with pytest.raises(rg.NurbsError):
        rg.interpolate_surface(grid, 6, 2)
    with pytest.raises(rg.NurbsError):
        rg.interpolate_surface(grid, 2, 5)
    with pytest.raises(rg.NurbsError):
        rg.interpolate_surface(grid, 0, 2)


def test_a9_5_local_interpolate_surface_properties():
    nu, nv = 6, 5
    grid = _sample_surface_grid(nu, nv)
    u_bar, v_bar = rg.parameterize_grid(grid, method="chord")

    for tmethod in ("bessel", "akima"):
        srf = rg.local_interpolate_surface(grid, tangent_method=tmethod)
        assert srf.degree_u == 3
        assert srf.degree_v == 3
        assert srf.num_ctrlpts_u == 2 * nu
        assert srf.num_ctrlpts_v == 2 * nv

        for uk in u_bar[1:-1]:
            assert rg.knot_multiplicity(srf.knots_u, float(uk)) == 2
        for vk in v_bar[1:-1]:
            assert rg.knot_multiplicity(srf.knots_v, float(vk)) == 2

        assert np.allclose(srf.eval_grid(u_bar, v_bar), grid, atol=1e-12, rtol=0)

        for uk in u_bar[1:-1]:
            for v_test in (0.15, float(v_bar[2]), 0.82):
                d_left = srf.eval_ders(float(uk), v_test, 1, side_u="left", side_v="right")
                d_right = srf.eval_ders(float(uk), v_test, 1, side_u="right", side_v="right")
                assert np.allclose(d_left[1, 0], d_right[1, 0], atol=1e-11, rtol=0)
                assert np.allclose(d_left[0, 1], d_right[0, 1], atol=1e-11, rtol=0)
        for vk in v_bar[1:-1]:
            for u_test in (0.18, float(u_bar[2]), 0.77):
                d_left = srf.eval_ders(u_test, float(vk), 1, side_u="right", side_v="left")
                d_right = srf.eval_ders(u_test, float(vk), 1, side_u="right", side_v="right")
                assert np.allclose(d_left[1, 0], d_right[1, 0], atol=1e-11, rtol=0)
                assert np.allclose(d_left[0, 1], d_right[0, 1], atol=1e-11, rtol=0)

    plane_normal = np.array([0.3, -0.5, 0.8], dtype=np.float64)
    plane_normal /= np.linalg.norm(plane_normal)
    plane_d = 1.25
    planar_grid = np.zeros((5, 4, 3), dtype=np.float64)
    for i, x in enumerate(np.linspace(-1.0, 3.0, 5)):
        for j, y in enumerate(np.linspace(-2.0, 2.0, 4)):
            z = (plane_d - plane_normal[0] * x - plane_normal[1] * y) / plane_normal[2]
            planar_grid[i, j] = [x, y, z]
    planar_srf = rg.local_interpolate_surface(planar_grid, tangent_method="bessel")
    us = np.linspace(0.0, 1.0, 15, dtype=np.float64)
    vs = np.linspace(0.0, 1.0, 15, dtype=np.float64)
    pts = planar_srf.eval_grid(us, vs).reshape(-1, 3)
    residuals = np.abs(pts @ plane_normal - plane_d)
    assert float(np.max(residuals)) < 1e-13

    for small_n, small_m in ((2, 2), (3, 3)):
        small_grid = _sample_surface_grid(small_n, small_m)
        su, sv = rg.parameterize_grid(small_grid, method="chord")
        small_srf = rg.local_interpolate_surface(small_grid, tangent_method="bessel")
        assert small_srf.num_ctrlpts_u == 2 * small_n
        assert small_srf.num_ctrlpts_v == 2 * small_m
        assert np.allclose(small_srf.eval_grid(su, sv), small_grid, atol=1e-12, rtol=0)

    big_grid = _sample_surface_grid(9, 9)
    perturbed = big_grid.copy()
    perturbed[4, 4, 2] += 1.5
    base_srf = rg.local_interpolate_surface(big_grid, tangent_method="bessel")
    pert_srf = rg.local_interpolate_surface(perturbed, tangent_method="bessel")
    ub_base, vb_base = rg.parameterize_grid(big_grid, method="chord")
    ub_pert, vb_pert = rg.parameterize_grid(perturbed, method="chord")
    np.testing.assert_allclose(
        base_srf.ctrlpts[:2, :2], pert_srf.ctrlpts[:2, :2], atol=1e-12, rtol=0,
    )
    np.testing.assert_allclose(
        base_srf.ctrlpts[0, 0], pert_srf.ctrlpts[0, 0], atol=1e-14, rtol=0,
    )
    np.testing.assert_allclose(
        pert_srf.eval(float(ub_pert[4]), float(vb_pert[4]))
        - base_srf.eval(float(ub_base[4]), float(vb_base[4])),
        [0.0, 0.0, 1.5], atol=1e-12, rtol=0,
    )

    # Reflect the center across its four neighbors' common height. This
    # preserves every chord and isolates locality from reparameterization.
    center_height = big_grid[4, 4, 2]
    for i, j in ((3, 4), (5, 4), (4, 3), (4, 5)):
        big_grid[i, j, 2] = center_height + 0.75
    perturbed = big_grid.copy()
    perturbed[4, 4, 2] += 1.5
    base_srf = rg.local_interpolate_surface(big_grid, tangent_method="bessel")
    pert_srf = rg.local_interpolate_surface(perturbed, tangent_method="bessel")
    ub_base, vb_base = rg.parameterize_grid(big_grid, method="chord")
    ub_pert, vb_pert = rg.parameterize_grid(perturbed, method="chord")
    np.testing.assert_allclose(ub_base, ub_pert, atol=1e-14, rtol=0)
    np.testing.assert_allclose(vb_base, vb_pert, atol=1e-14, rtol=0)
    assert np.allclose(
        base_srf.ctrlpts[0:2, 0:2],
        pert_srf.ctrlpts[0:2, 0:2],
        atol=1e-12, rtol=0,
    )
    assert np.allclose(
        base_srf.ctrlpts[0, 0],
        pert_srf.ctrlpts[0, 0],
        atol=1e-14, rtol=0,
    )
    np.testing.assert_allclose(
        pert_srf.eval(float(ub_pert[4]), float(vb_pert[4]))
        - base_srf.eval(float(ub_base[4]), float(vb_base[4])),
        [0.0, 0.0, 1.5], atol=1e-12, rtol=0,
    )
    for s in np.linspace(0.0, 1.0, 5):
        for t in np.linspace(0.0, 1.0, 5):
            base = base_srf.eval_ders(s * ub_base[1], t * vb_base[1], 1)
            pert = pert_srf.eval_ders(s * ub_pert[1], t * vb_pert[1], 1)
            np.testing.assert_allclose(base[0, 0], pert[0, 0], atol=1e-12, rtol=0)
            np.testing.assert_allclose(base[1, 0], pert[1, 0], atol=1e-11, rtol=0)
            np.testing.assert_allclose(base[0, 1], pert[0, 1], atol=1e-11, rtol=0)


def test_a9_7_approximate_surface_parity_poles_and_smoothing():
    grid = _sample_surface_grid(10, 8)
    exact_interp = rg.interpolate_surface(grid, 3, 2, method="chord")
    exact_approx = rg.approximate_surface(grid, 3, 2, 10, 8, method="chord", pin_endpoints=True)
    assert "SurfaceFitResult" in repr(exact_approx)
    assert exact_approx.max_error < 1e-11
    assert exact_approx.rms_error < 1e-11
    assert np.allclose(exact_approx.surface.ctrlpts, exact_interp.ctrlpts, atol=1e-11, rtol=0)

    res = rg.approximate_surface(grid, 3, 2, 6, 5, method="chord", pin_endpoints=True)
    srf = res.surface
    assert np.allclose(srf.eval(0.0, 0.0), grid[0, 0], atol=1e-12, rtol=0)
    assert np.allclose(srf.eval(1.0, 0.0), grid[-1, 0], atol=1e-12, rtol=0)
    assert np.allclose(srf.eval(0.0, 1.0), grid[0, -1], atol=1e-12, rtol=0)
    assert np.allclose(srf.eval(1.0, 1.0), grid[-1, -1], atol=1e-12, rtol=0)
    assert res.rms_error <= res.max_error + 1e-15

    flat_pts = grid.reshape(-1, 3).tolist()
    for method, centripetal in [("chord", False), ("centripetal", True)]:
        rt_res = rg.approximate_surface(
            grid, 3, 2, 6, 5, method=method, pin_endpoints=True
        )
        g_srf = geomdl_fitting.approximate_surface(
            flat_pts,
            10,
            8,
            3,
            2,
            ctrlpts_size_u=6,
            ctrlpts_size_v=5,
            centripetal=centripetal,
        )
        assert np.allclose(rt_res.surface.knots_u, g_srf.knotvector_u, atol=1e-12, rtol=0)
        assert np.allclose(rt_res.surface.knots_v, g_srf.knotvector_v, atol=1e-12, rtol=0)
        assert np.allclose(
            rt_res.surface.ctrlpts.reshape(-1, 3), g_srf.ctrlpts, atol=1e-9, rtol=0
        )

    nu_p, nv_p = 8, 9
    phis = np.linspace(0.0, math.pi / 2.0, nu_p, dtype=np.float64)
    thetas = np.linspace(0.0, math.pi, nv_p, dtype=np.float64)
    pole_grid = np.zeros((nu_p, nv_p, 3), dtype=np.float64)
    for i, phi in enumerate(phis):
        for j, theta in enumerate(thetas):
            pole_grid[i, j] = [
                math.sin(phi) * math.cos(theta),
                math.sin(phi) * math.sin(theta),
                math.cos(phi),
            ]
    pole_res = rg.approximate_surface(pole_grid, 3, 3, 5, 6, method="chord")
    assert np.all(np.isfinite(pole_res.surface.ctrlpts))
    assert pole_res.max_error < 0.05

    rng = np.random.default_rng(42)
    noisy = _sample_surface_grid(12, 10)
    noisy[:, :, 2] += rng.normal(0.0, 0.05, size=(12, 10))
    raw_fit = rg.approximate_surface(noisy, 3, 3, 8, 7, smoothing_lambda=0.0)
    smooth_fit = rg.approximate_surface(noisy, 3, 3, 8, 7, smoothing_lambda=1e-2)
    raw_diff2 = np.diff(raw_fit.surface.ctrlpts[:, :, 2], n=2, axis=0)
    smooth_diff2 = np.diff(smooth_fit.surface.ctrlpts[:, :, 2], n=2, axis=0)
    assert float(np.linalg.norm(smooth_diff2)) < float(np.linalg.norm(raw_diff2))


def test_compat_fitting_surface_parity_against_geomdl():
    grid = _sample_surface_grid(8, 6)
    flat_pts = grid.reshape(-1, 3).tolist()

    for centripetal in (False, True):
        uk_rt, vl_rt = compat.fitting.compute_params_surface(
            flat_pts, 8, 6, centripetal=centripetal
        )
        uk_g, vl_g = geomdl_fitting.compute_params_surface(
            flat_pts, 8, 6, centripetal=centripetal
        )
        assert np.allclose(uk_rt, uk_g, atol=1e-12, rtol=0)
        assert np.allclose(vl_rt, vl_g, atol=1e-12, rtol=0)

        srf_i_rt = compat.fitting.interpolate_surface(
            flat_pts, 8, 6, 3, 2, centripetal=centripetal
        )
        srf_i_g = geomdl_fitting.interpolate_surface(
            flat_pts, 8, 6, 3, 2, centripetal=centripetal
        )
        assert np.allclose(srf_i_rt.ctrlpts, srf_i_g.ctrlpts, atol=1e-9, rtol=0)
        assert np.allclose(
            srf_i_rt.evaluate_single((0.35, 0.65)),
            srf_i_g.evaluate_single((0.35, 0.65)),
            atol=1e-9, rtol=0,
        )

        srf_a_rt = compat.fitting.approximate_surface(
            flat_pts,
            8,
            6,
            3,
            2,
            ctrlpts_size_u=5,
            ctrlpts_size_v=4,
            centripetal=centripetal,
        )
        srf_a_g = geomdl_fitting.approximate_surface(
            flat_pts,
            8,
            6,
            3,
            2,
            ctrlpts_size_u=5,
            ctrlpts_size_v=4,
            centripetal=centripetal,
        )
        assert np.allclose(srf_a_rt.ctrlpts, srf_a_g.ctrlpts, atol=1e-9, rtol=0)
        assert np.allclose(
            srf_a_rt.evaluate_single((0.42, 0.58)),
            srf_a_g.evaluate_single((0.42, 0.58)),
            atol=1e-9, rtol=0,
        )
