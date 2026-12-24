import numpy as np
import pytest

import rtgeomdl as rt


def _make_exact_polynomial_surface() -> rt.NurbsSurface:
    grid = np.zeros((4, 4, 3), dtype=np.float64)
    for i in range(4):
        x = i / 3.0
        for j in range(4):
            y = j / 3.0
            z = 0.35 * (x - 0.4) ** 2 - 0.25 * (y - 0.5) ** 2 + 0.30 * x * y
            grid[i, j] = [x, y, z]
    return rt.interpolate_surface(grid, 3, 3, method="uniform")


def _make_piecewise_bspline_surface() -> rt.NurbsSurface:
    ku = rt.generate_uniform_knots(3, 6)
    kv = rt.generate_uniform_knots(3, 5)
    gu = rt.greville_abscissae(3, ku)
    gv = rt.greville_abscissae(3, kv)
    cp = np.zeros((6, 5, 3), dtype=np.float64)
    for i in range(6):
        u = float(gu[i])
        for j in range(5):
            v = float(gv[j])
            z = (
                0.35 * (u - 0.4) ** 2
                - 0.25 * (v - 0.5) ** 2
                + 0.30 * u * v
                + 0.12 * (u - 0.5) ** 3
                - 0.08 * (v - 0.5) ** 3
                + 0.04 * np.sin(np.pi * u) * np.cos(np.pi * v)
            )
            cp[i, j] = [u, v, z]
    return rt.NurbsSurface(3, 3, cp, ku, kv)


def _sample_scattered_with_hole(
    surf: rt.NurbsSurface, n_raw: int, seed: int, hole_radius: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    us = rng.uniform(0.0, 1.0, size=n_raw)
    vs = rng.uniform(0.0, 1.0, size=n_raw)
    corners_u = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    corners_v = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    us = np.concatenate([corners_u, us])
    vs = np.concatenate([corners_v, vs])
    if hole_radius > 0.0:
        keep = (us - 0.5) ** 2 + (vs - 0.5) ** 2 >= hole_radius**2
        us = us[keep]
        vs = vs[keep]
    pts = surf.eval_batch(np.ascontiguousarray(us), np.ascontiguousarray(vs))
    return pts, np.ascontiguousarray(us), np.ascontiguousarray(vs)


def _held_out_max_geometric_error(
    fitted: rt.NurbsSurface, gt: rt.NurbsSurface, scale: float = 1.0, shift: float = 0.0
) -> float:
    hu = np.linspace(0.04, 0.96, 17, dtype=np.float64)
    hv = np.linspace(0.04, 0.96, 17, dtype=np.float64)
    held = gt.eval_grid(hu, hv).reshape(-1, 3) * scale + shift
    proj = fitted.project_points_batch(np.ascontiguousarray(held))
    return float(np.max(proj.distances))


def test_fit_scattered_surface_exact_polynomial_and_hole_held_out() -> None:
    gt = _make_exact_polynomial_surface()
    for hole_r in (0.0, 0.16):
        pts, _, _ = _sample_scattered_with_hole(gt, 500, seed=111, hole_radius=hole_r)
        res = rt.fit_scattered_surface(
            pts, 2, 2, 3, 3, init_mode="auto", smoothing_lambda=0.0, reparam="sdm", max_iter=30, tol=1e-10
        )
        assert res.converged
        assert res.params_u.shape == (pts.shape[0],)
        assert res.params_v.shape == (pts.shape[0],)
        assert not res.params_u.flags.writeable
        assert not res.params_v.flags.writeable
        held_err = _held_out_max_geometric_error(res.surface, gt)
        assert held_err < 1e-9, f"hole_r={hole_r} held_out max geometric error={held_err}"
        # The single-patch fit has global support, including across the hole.
        # Check the fitted surface in reverse using the analytic graph chart.
        t = np.linspace(0.0, 1.0, 23)
        x, y, z = res.surface.eval_grid(t, t).transpose(2, 0, 1)
        assert np.all(np.isfinite([x, y, z]))
        # The fit's rectangular UV domain can extend beyond the data
        # footprint. Only assert graph accuracy inside that footprint.
        inside = (0 <= x) & (x <= 1) & (0 <= y) & (y <= 1)
        assert np.count_nonzero(inside) >= t.size
        x, y, z = x[inside], y[inside], z[inside]
        expected_z = 0.35 * (x - 0.4) ** 2 - 0.25 * (y - 0.5) ** 2 + 0.30 * x * y
        np.testing.assert_allclose(z, expected_z, rtol=0, atol=1e-9)
        edge = np.linspace(0.0, 1.0, 17)
        u = np.r_[edge, edge, np.zeros_like(edge), np.ones_like(edge)]
        v = np.r_[np.zeros_like(edge), np.ones_like(edge), edge, edge]
        targets = gt.eval_batch(u, v)
        projection = res.surface.project_points_batch(targets)
        assert np.linalg.norm(projection.points - targets, axis=1).max() < 1e-9
        if hole_r:
            theta = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            radial = np.array([0.0, hole_r / 2, hole_r])[:, None]
            u = (0.5 + radial * np.cos(theta)).ravel()
            v = (0.5 + radial * np.sin(theta)).ravel()
            targets = gt.eval_batch(u, v)
            projection = res.surface.project_points_batch(targets)
            assert np.linalg.norm(projection.points - targets, axis=1).max() < 1e-9

    pts_h, _, _ = _sample_scattered_with_hole(gt, 500, seed=111, hole_radius=0.16)
    res_cubic = rt.fit_scattered_surface(
        pts_h, 3, 3, 6, 5, init_mode="auto", smoothing_lambda=0.0, reparam="sdm", max_iter=30, tol=1e-10
    )
    assert _held_out_max_geometric_error(res_cubic.surface, gt) < 5e-8


@pytest.mark.parametrize(
    ("scale", "shift"),
    [(1e-5, 0.0), (1.0, 0.0), (1e5, 0.0), (1.0, 1e4), (1e-5, 0.1), (1e5, -1e4)],
)
def test_fit_scattered_surface_scale_and_translation_invariance(scale: float, shift: float) -> None:
    gt = _make_exact_polynomial_surface()
    pts, _, _ = _sample_scattered_with_hole(gt, 450, seed=222, hole_radius=0.14)
    t_pts = np.ascontiguousarray(pts * scale + shift)
    res = rt.fit_scattered_surface(
        t_pts, 2, 2, 3, 3, init_mode="auto", smoothing_lambda=0.0, reparam="sdm", max_iter=30, tol=1e-10
    )
    assert res.converged
    held_err = _held_out_max_geometric_error(res.surface, gt, scale=scale, shift=shift)
    assert held_err / scale < 1e-9, f"scale={scale} shift={shift} rel held err={held_err / scale}"


def test_fit_scattered_surface_init_modes_reparam_modes_and_initial_surface() -> None:
    gt = _make_exact_polynomial_surface()
    rng_dist = np.random.default_rng(333)
    us_gt = np.ascontiguousarray(rng_dist.uniform(0.02, 0.98, size=450))
    vs_gt = np.ascontiguousarray(rng_dist.uniform(0.02, 0.98, size=450))
    pts = gt.eval_batch(us_gt, vs_gt)
    us_dist = np.ascontiguousarray(us_gt + 0.08 * us_gt * (1.0 - us_gt) * np.sin(2.0 * np.pi * vs_gt))
    vs_dist = np.ascontiguousarray(vs_gt + 0.08 * vs_gt * (1.0 - vs_gt) * np.cos(2.0 * np.pi * us_gt))
    ku = rt.generate_uniform_knots(2, 3)
    kv = rt.generate_uniform_knots(2, 3)

    res_none = rt.fit_scattered_surface(
        pts, 2, 2, 3, 3, reparam="none", params_u=us_dist, params_v=vs_dist, knots_u=ku, knots_v=kv
    )
    res_pdm = rt.fit_scattered_surface(
        pts, 2, 2, 3, 3, reparam="pdm", max_iter=30, tol=1e-10, params_u=us_dist, params_v=vs_dist, knots_u=ku, knots_v=kv
    )
    res_tdm = rt.fit_scattered_surface(
        pts, 2, 2, 3, 3, reparam="tdm", max_iter=30, tol=1e-10, params_u=us_dist, params_v=vs_dist, knots_u=ku, knots_v=kv
    )
    res_sdm = rt.fit_scattered_surface(
        pts, 2, 2, 3, 3, reparam="sdm", max_iter=30, tol=1e-10, params_u=us_dist, params_v=vs_dist, knots_u=ku, knots_v=kv
    )
    err_none = _held_out_max_geometric_error(res_none.surface, gt)
    err_pdm = _held_out_max_geometric_error(res_pdm.surface, gt)
    err_tdm = _held_out_max_geometric_error(res_tdm.surface, gt)
    err_sdm = _held_out_max_geometric_error(res_sdm.surface, gt)
    assert err_none > 1e-3
    assert err_pdm < err_none
    assert err_tdm < 1e-9
    assert err_sdm < 1e-9

    gt_bspl = _make_piecewise_bspline_surface()
    pts_b, _, _ = _sample_scattered_with_hole(gt_bspl, 500, seed=335)
    init_plane = rt.make_bilinear_surface(
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([1.0, 1.0, 0.0]),
    )
    res_init_s = rt.fit_scattered_surface(
        pts_b,
        3,
        3,
        6,
        5,
        initial_surface=init_plane,
        knots_u=gt_bspl.knots_u,
        knots_v=gt_bspl.knots_v,
        reparam="sdm",
        max_iter=25,
        tol=1e-11,
    )
    assert _held_out_max_geometric_error(res_init_s.surface, gt_bspl) < 1e-9

    rng = np.random.default_rng(334)
    theta = rng.uniform(2.0, 4.4, size=360)
    z = rng.uniform(-1.0, 1.5, size=360)
    r_true = 1.5
    cyl_pts = np.ascontiguousarray(np.column_stack([r_true * np.cos(theta), r_true * np.sin(theta), z]))
    res_cyl = rt.fit_scattered_surface(
        cyl_pts, 3, 2, 8, 4, init_mode="auto", reparam="sdm", max_iter=25, tol=1e-10
    )
    assert res_cyl.max_error < 5e-4

    phi = rng.uniform(-0.9, 0.9, size=400)
    el = rng.uniform(-0.7, 0.7, size=400)
    sph_pts = np.ascontiguousarray(
        np.column_stack([np.cos(el) * np.cos(phi), np.cos(el) * np.sin(phi), np.sin(el)])
    )
    res_sph = rt.fit_scattered_surface(
        sph_pts, 3, 3, 6, 6, init_mode="sphere", reparam="sdm", max_iter=25, tol=1e-10
    )
    assert res_sph.max_error < 5e-4


def test_fit_scattered_surface_noise_giant_hole_weights_and_validation() -> None:
    gt = _make_exact_polynomial_surface()
    pts, us_gt, vs_gt = _sample_scattered_with_hole(gt, 500, seed=444)
    rng = np.random.default_rng(445)
    noisy = np.ascontiguousarray(pts + rng.normal(0.0, 0.015, size=pts.shape))
    res_raw = rt.fit_scattered_surface(
        noisy, 3, 3, 9, 9, init_mode="plane", smoothing_lambda=0.0, reparam="pdm", max_iter=5
    )
    res_fair = rt.fit_scattered_surface(
        noisy, 3, 3, 9, 9, init_mode="plane", smoothing_lambda=1e-2, reparam="pdm", max_iter=5
    )
    assert _held_out_max_geometric_error(res_fair.surface, gt) < _held_out_max_geometric_error(
        res_raw.surface, gt
    )

    grid_x, grid_y = np.meshgrid(np.linspace(0.0, 1.0, 18), np.linspace(0.0, 1.0, 18), indexing="ij")
    mask = ~((np.abs(grid_x - 0.5) < 0.32) & (np.abs(grid_y - 0.5) < 0.32))
    gx, gy = grid_x[mask], grid_y[mask]
    hole_pts = np.ascontiguousarray(np.column_stack([gx, gy, 0.3 * gx - 0.2 * gy + 0.4]))
    for lam in (0.0, 1e-4):
        for mode in ("pdm", "sdm"):
            res_hole = rt.fit_scattered_surface(
                hole_pts, 2, 2, 9, 9, init_mode="plane", smoothing_lambda=lam, reparam=mode, max_iter=5
            )
            assert res_hole.max_error < 1e-9
            mid_pt = res_hole.surface.eval(0.5, 0.5)
            assert abs(mid_pt[2] - (0.3 * mid_pt[0] - 0.2 * mid_pt[1] + 0.4)) < 1e-8

    ku_unit = rt.generate_uniform_knots(2, 3)
    kv_unit = rt.generate_uniform_knots(2, 3)
    res_unit = rt.fit_scattered_surface(
        pts, 2, 2, 3, 3, init_mode="auto", reparam="sdm", max_iter=50, tol=1e-10, knots_u=ku_unit, knots_v=kv_unit
    )
    ku_big = np.ascontiguousarray(ku_unit * 1e120)
    kv_small = np.ascontiguousarray(kv_unit * 1e-120)
    res_ext = rt.fit_scattered_surface(
        pts, 2, 2, 3, 3, init_mode="auto", reparam="sdm", max_iter=50, tol=1e-10, knots_u=ku_big, knots_v=kv_small
    )
    assert res_ext.max_error < 1e-9
    assert abs(res_ext.max_error - res_unit.max_error) < 1e-9
    assert _held_out_max_geometric_error(res_ext.surface, gt) < 1e-9

    w = np.full(pts.shape[0], 1e120, dtype=np.float64)
    res_w = rt.fit_scattered_surface(
        pts, 3, 3, 6, 5, point_weights=w, params_u=us_gt, params_v=vs_gt, reparam="none"
    )
    assert res_w.max_error < 1e-11

    f_pts = np.asfortranarray(pts)
    with pytest.raises(ValueError, match="C-contiguous"):
        rt.fit_scattered_surface(f_pts, 3, 3, 6, 5)

    with pytest.raises(ValueError, match="params_u and params_v"):
        rt.fit_scattered_surface(pts, 3, 3, 6, 5, params_u=us_gt)

    with pytest.raises(rt.NurbsError):
        rt.fit_scattered_surface(pts, 3, 3, 6, 5, params_u=us_gt, params_v=vs_gt, initial_surface=gt)

    bad_pts = pts.copy()
    bad_pts[0, 0] = np.nan
    with pytest.raises(rt.NurbsError):
        rt.fit_scattered_surface(bad_pts, 3, 3, 6, 5)


def test_fit_scattered_surface_r1_numerical_stability_and_ffi_regressions() -> None:
    gt = _make_exact_polynomial_surface()
    pts, us_gt, vs_gt = _sample_scattered_with_hole(gt, 250, seed=99)
    m = pts.shape[0]

    for args in (
        (2, 2, 10**18, 3),
        (10**18, 2, 10**18 + 1, 3),
        (4_500_000, 1, 4_500_001, 2),
        (2, 2, 150_000, 150_000),
    ):
        with pytest.raises(rt.DomainError):
            rt.fit_scattered_surface(pts[:4].copy(), *args)

    ref_w = rt.fit_scattered_surface(
        pts, 2, 2, 3, 3, init_mode="plane", reparam="sdm", max_iter=30, tol=1e-10
    )
    for w_val in (1e-50, 1e-100, 1e-200, 1e200):
        w_arr = np.full(m, w_val, dtype=np.float64)
        res_w = rt.fit_scattered_surface(
            pts, 2, 2, 3, 3, init_mode="plane", reparam="sdm", max_iter=30, tol=1e-10, point_weights=w_arr
        )
        assert res_w.converged
        assert abs(res_w.max_error - ref_w.max_error) < 1e-12

    rng = np.random.default_rng(101)
    for deg_arc in (2, 5, 10):
        a = np.deg2rad(deg_arc) / 2.0
        ph = rng.uniform(-a, a, 300)
        ev = rng.uniform(-a, a, 300)
        sp = np.ascontiguousarray(
            10.0 * np.column_stack([np.cos(ev) * np.cos(ph), np.cos(ev) * np.sin(ph), np.sin(ev)])
        )
        rs = rt.fit_scattered_surface(sp, 3, 3, 6, 6, init_mode="sphere", reparam="sdm", max_iter=20, tol=1e-10)
        assert rs.max_error < 1e-6

    rng_cap = np.random.default_rng(555)
    grid = np.linspace(0.0, 1.0, 15)
    pol = rng_cap.uniform(0.0, np.deg2rad(5.5), 400)
    az = rng_cap.uniform(-np.pi, np.pi, 400)
    cap = np.ascontiguousarray(
        np.column_stack([np.sin(pol) * np.cos(az), np.sin(pol) * np.sin(az), np.cos(pol)])
    )
    res_cap = rt.fit_scattered_surface(cap, 3, 3, 5, 5, init_mode="sphere", reparam="sdm", max_iter=25)
    g_cap = res_cap.surface.eval_grid(grid, grid).reshape(-1, 3)
    assert float(np.max(np.abs(np.linalg.norm(g_cap, axis=1) - 1.0))) < 1e-4

    ku_tiny = np.array([0.0, 0.0, 0.0, 1e-160, 1.0, 1.0, 1.0], dtype=np.float64)
    kv_q = rt.generate_uniform_knots(2, 3)
    for im, lam in (("auto", 0.0), ("plane", 1e-6)):
        r_tiny = rt.fit_scattered_surface(
            pts, 2, 2, 4, 3, init_mode=im, smoothing_lambda=lam, knots_u=ku_tiny, knots_v=kv_q
        )
        assert np.all(np.isfinite(r_tiny.surface.ctrlpts))

    rng2 = np.random.default_rng(42)
    u_col = np.ascontiguousarray(rng2.uniform(0.0, 1.0, 120))
    p_col = np.ascontiguousarray(np.column_stack([u_col, u_col, rng2.normal(size=120)]))
    with pytest.raises(rt.SingularSystemError):
        rt.fit_scattered_surface(p_col, 5, 5, 8, 8, smoothing_lambda=0.0, reparam="none", params_u=u_col, params_v=u_col)

    w_one = np.zeros(m, dtype=np.float64)
    w_one[0] = 1.0
    with pytest.raises((rt.SingularSystemError, rt.NurbsError)):
        rt.fit_scattered_surface(pts, 3, 3, 6, 6, point_weights=w_one, smoothing_lambda=1e-3, reparam="none")

    us_sub = np.ascontiguousarray(rng2.uniform(0.48, 0.52, 400))
    vs_sub = np.ascontiguousarray(rng2.uniform(0.48, 0.52, 400))
    ps_sub = np.ascontiguousarray(
        np.column_stack([us_sub, vs_sub, 0.35 * us_sub**3 - 0.25 * vs_sub**3 + 0.3 * us_sub * vs_sub])
    )
    ku3 = rt.generate_uniform_knots(3, 4)
    r_sub = rt.fit_scattered_surface(
        ps_sub, 3, 3, 4, 4, smoothing_lambda=0.0, reparam="none", params_u=us_sub, params_v=vs_sub, knots_u=ku3, knots_v=ku3
    )
    assert float(np.linalg.norm(r_sub.surface.eval(0.0, 0.0))) < 1e-6

    rng_c0 = np.random.default_rng(777)
    ku_c0 = np.array([0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
    kv_c0 = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    cp_c0 = np.zeros((5, 3, 3), dtype=np.float64)
    for i, ug in enumerate(rt.greville_abscissae(2, ku_c0)):
        for j, vg in enumerate(rt.greville_abscissae(2, kv_c0)):
            cp_c0[i, j] = [2.0 * ug, vg, 0.3 - 0.6 * abs(ug - 0.5)]
    gt_c0 = rt.NurbsSurface(2, 2, cp_c0, ku_c0, kv_c0)
    ut_c0 = np.ascontiguousarray(rng_c0.uniform(0.02, 0.98, 300))
    vt_c0 = np.ascontiguousarray(rng_c0.uniform(0.02, 0.98, 300))
    ridge = np.column_stack([np.full(150, 1.04), rng_c0.uniform(0.1, 0.9, 150), np.full(150, 0.60)])
    pts_c0 = np.ascontiguousarray(np.vstack([gt_c0.eval_batch(ut_c0, vt_c0), ridge]))
    c0_costs = {}
    for mode in ("pdm", "tdm", "sdm"):
        res_c0 = rt.fit_scattered_surface(
            pts_c0, 2, 2, 5, 3, init_mode="plane", reparam=mode, max_iter=40, knots_u=ku_c0, knots_v=kv_c0
        )
        proj_c0 = res_c0.surface.project_points_batch(pts_c0, samples_per_span_u=20, samples_per_span_v=20, top_k=8)
        c0_costs[mode] = 0.5 * float(np.sum(proj_c0.distances**2))
    assert c0_costs["tdm"] < c0_costs["pdm"] * 0.05
    assert c0_costs["sdm"] < c0_costs["pdm"] * 0.05

    w_mask = np.ones(m, dtype=np.float64)
    w_mask[0] = 0.0
    pts_far = pts.copy()
    pts_far[0] = [1e18, -1e18, 1e18]
    res_mask = rt.fit_scattered_surface(pts_far, 2, 2, 3, 3, point_weights=w_mask, reparam="sdm", max_iter=25, tol=1e-10)
    assert res_mask.converged and res_mask.max_error < 1e-9

    s_sub = np.nextafter(0.0, 1.0)
    cp_sub = np.array([[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]], dtype=np.float64)
    init_sub = rt.NurbsSurface(1, 1, cp_sub, np.array([0.0, 0.0, s_sub, s_sub]), np.array([0.0, 0.0, 1.0, 1.0]))
    res_sub = rt.fit_scattered_surface(pts[:60].copy(), 2, 2, 3, 3, initial_surface=init_sub, reparam="sdm", max_iter=5)
    assert np.all(np.isfinite(res_sub.surface.ctrlpts))

    pts4 = np.ascontiguousarray(np.column_stack([us_gt, vs_gt, 0.3 * us_gt**2 - 0.2 * vs_gt**2, 0.1 * us_gt * vs_gt + 0.2 * us_gt]))
    ud4 = np.ascontiguousarray(np.clip(us_gt + 0.08 * us_gt * (1.0 - us_gt) * np.sin(2.0 * np.pi * vs_gt), 0.0, 1.0))
    vd4 = np.ascontiguousarray(np.clip(vs_gt + 0.08 * vs_gt * (1.0 - vs_gt) * np.cos(2.0 * np.pi * us_gt), 0.0, 1.0))
    r4_sdm = rt.fit_scattered_surface(pts4, 2, 2, 3, 3, reparam="sdm", params_u=ud4, params_v=vd4, knots_u=kv_q, knots_v=kv_q)
    r4_pdm = rt.fit_scattered_surface(pts4, 2, 2, 3, 3, reparam="pdm", params_u=ud4, params_v=vd4, knots_u=kv_q, knots_v=kv_q)
    assert r4_sdm.max_error < 1e-8 and r4_sdm.max_error < r4_pdm.max_error * 0.01

    with pytest.raises(rt.NurbsError, match="spatial dimension >= 3"):
        rt.fit_scattered_surface(np.ascontiguousarray(pts[:, :2]), 1, 1, 2, 2, reparam="sdm")
    with pytest.raises(rt.NurbsError, match="initial_surface dimension must match"):
        rt.fit_scattered_surface(np.ascontiguousarray(pts[:, :2]), 1, 1, 2, 2, initial_surface=gt)
    with pytest.raises(TypeError):
        rt.fit_scattered_surface(pts, True, 2, 3, 3)
    with pytest.raises(TypeError):
        rt.fit_scattered_surface(pts, 2, 2, 3, 3, smoothing_lambda=True)
    with pytest.raises(rt.DomainError, match="smoothing_lambda"):
        rt.fit_scattered_surface(pts, 2, 2, 3, 3, smoothing_lambda=1e308)
    with pytest.raises(rt.DomainError, match="smoothing_lambda"):
        rt.fit_scattered_surface(
            pts, 2, 2, 3, 3, smoothing_lambda=1e-300, point_weights=np.full(m, 1e101, dtype=np.float64)
        )

    q_rot, _ = np.linalg.qr(np.array([[1.0, 2.0, 3.0], [-2.0, 1.0, 0.5], [1.5, -1.0, 2.0]]))
    p_aniso = np.ascontiguousarray(np.column_stack([us_gt * 1e9, vs_gt, 0.25 * (us_gt - 0.5) ** 2 + 0.1 * vs_gt**2]))
    r_rot = rt.fit_scattered_surface(np.ascontiguousarray(p_aniso @ q_rot.T), 2, 2, 3, 3, init_mode="plane", reparam="sdm", max_iter=25)
    assert r_rot.max_error / 1e9 < 1e-12
    p_aniso15 = np.ascontiguousarray(np.column_stack([us_gt * 1e15, vs_gt, 0.25 * (us_gt - 0.5) ** 2 + 0.1 * vs_gt**2]))
    r_15 = rt.fit_scattered_surface(p_aniso15, 2, 2, 3, 3, init_mode="plane", reparam="sdm", max_iter=25)
    assert r_15.max_error / 1e15 < 1e-12

    rng_hd = np.random.default_rng(11)
    u_hd = np.ascontiguousarray(rng_hd.uniform(0.0, 1.0, 1204))
    v_hd = np.ascontiguousarray(rng_hd.uniform(0.0, 1.0, 1204))
    p_hd = np.ascontiguousarray(np.column_stack([u_hd, v_hd, np.sin(u_hd) * np.cos(v_hd)]))
    r_hd = rt.fit_scattered_surface(p_hd, 16, 16, 17, 17, init_mode="plane", smoothing_lambda=0.0, reparam="none")
    assert r_hd.max_error < 1e-12


def test_fit_scattered_surface_r2_double_tiny_large_lambda_grazing_and_auto_singular() -> None:
    rng = np.random.default_rng(1)
    u = np.ascontiguousarray(rng.uniform(0.0, 1.0, 200))
    v = np.ascontiguousarray(rng.uniform(0.0, 1.0, 200))
    plane_pts = np.ascontiguousarray(np.column_stack([u, v, 0.5 * u - 0.3 * v + 1.0]))
    for exp in (-9, -10, -12, -160):
        k_t = np.array([0.0, 0.0, 0.0, 10.0**exp, 1.0, 1.0, 1.0], dtype=np.float64)
        for lam in (0.0, 1e-6):
            r_dt = rt.fit_scattered_surface(
                plane_pts, 2, 2, 4, 4, init_mode="plane", smoothing_lambda=lam, reparam="none", knots_u=k_t, knots_v=k_t
            )
            assert np.all(np.isfinite(r_dt.surface.ctrlpts)) and r_dt.max_error < 1e-6

    rng2 = np.random.default_rng(2026)
    u2 = rng2.uniform(0.0, 1.0, 200)
    v2 = rng2.uniform(0.0, 1.0, 200)
    pts2 = np.ascontiguousarray(np.column_stack([u2, v2, 0.3 * u2**2 - 0.2 * v2**2 + 0.01 * rng2.normal(size=200)]))
    ref_lam = rt.fit_scattered_surface(pts2, 3, 3, 6, 6, init_mode="plane", smoothing_lambda=1e11, reparam="none")
    for lam in (1e12, 1e15, 1e100):
        for im in ("auto", "plane"):
            for rep in ("none", "pdm", "sdm"):
                res_l = rt.fit_scattered_surface(pts2, 3, 3, 6, 6, init_mode=im, smoothing_lambda=lam, reparam=rep)
                assert np.all(np.isfinite(res_l.surface.ctrlpts))
                assert abs(res_l.max_error - ref_lam.max_error) < 1e-2

    r_wbig = rt.fit_scattered_surface(
        pts2, 3, 3, 6, 6, init_mode="auto", smoothing_lambda=1e308, point_weights=np.full(200, 1e100, dtype=np.float64)
    )
    assert np.all(np.isfinite(r_wbig.surface.ctrlpts)) and abs(r_wbig.max_error - ref_lam.max_error) < 1e-2

    r_bilin = rt.fit_scattered_surface(pts2, 1, 1, 4, 4, init_mode="plane", smoothing_lambda=1e15, reparam="none")
    assert np.all(np.isfinite(r_bilin.surface.ctrlpts))

    u_col = np.ascontiguousarray(rng2.uniform(0.0, 1.0, 60))
    p_col = np.ascontiguousarray(np.column_stack([u_col, u_col, rng2.normal(size=60)]))
    with pytest.raises(rt.SingularSystemError):
        rt.fit_scattered_surface(p_col, 3, 3, 6, 6, smoothing_lambda=1e15, reparam="none", params_u=u_col, params_v=u_col)

    gx, gy = np.meshgrid(np.linspace(0.0, 2.0, 50), np.linspace(0.0, 1.0, 40), indexing="ij")
    x_lo, x_hi = 2.0 * (1.0 / 6.0 - 0.04) / 0.92, 2.0 * (5.0 / 6.0 - 0.04) / 0.92
    y_lo, y_hi = (1.0 / 6.0 - 0.04) / 0.92, (5.0 / 6.0 - 0.04) / 0.92
    mask = ~((gx > x_lo - 1e-3) & (gx < x_hi + 1e-3) & (gy > y_lo - 1e-3) & (gy < y_hi + 1e-3))
    bx, by = gx[mask], gy[mask]
    bz = 0.05 * (bx - 1.0) ** 2 - 0.04 * (by - 0.5) ** 2 + 1e-4 * rng2.normal(size=bx.shape)
    base = np.ascontiguousarray(np.column_stack([bx, by, bz]))
    r0 = rt.fit_scattered_surface(base, 3, 3, 9, 9, init_mode="plane", max_iter=0)
    u_pad, v_pad = 0.04 + 0.92 * r0.params_u, 0.04 + 0.92 * r0.params_v
    a_lin = np.column_stack([bx, by, np.ones_like(bx)])
    cu, _, _, _ = np.linalg.lstsq(a_lin, u_pad, rcond=None)
    cv, _, _, _ = np.linalg.lstsq(a_lin, v_pad, rcond=None)
    m_lin = np.array([[cu[0], cu[1]], [cv[0], cv[1]]])
    for du in (1e-2, 1e-3, 1e-5, 1e-7):
        xy = np.linalg.solve(m_lin, np.array([1.0 / 6.0 + du - cu[2], 1.0 / 6.0 + du - cv[2]]))
        graze = np.array([[xy[0], xy[1], 0.05 * (xy[0] - 1.0) ** 2 - 0.04 * (xy[1] - 0.5) ** 2 + 1e-4]])
        rg = rt.fit_scattered_surface(np.ascontiguousarray(np.vstack([base, graze])), 3, 3, 9, 9)
        assert float(np.max(np.abs(rg.surface.ctrlpts))) < 5.0
        assert abs(float(rg.surface.eval(0.5, 0.5)[2])) < 0.5

    ug, vg = np.meshgrid(np.linspace(0.0, 1.0, 27), np.linspace(0.0, 1.0, 27), indexing="ij")
    pp = np.ascontiguousarray(np.column_stack([ug.ravel(), vg.ravel(), np.sin(ug.ravel()) * np.cos(vg.ravel())]))
    for im in ("plane", "auto"):
        r22 = rt.fit_scattered_surface(pp, 22, 22, 23, 23, init_mode=im, reparam="none", smoothing_lambda=0.0)
        assert r22.max_error < 1e-12
    for im in ("plane", "auto"):
        with pytest.raises(rt.SingularSystemError):
            rt.fit_scattered_surface(pp, 30, 30, 31, 31, init_mode=im, reparam="none", smoothing_lambda=0.0)


def test_fit_scattered_surface_r3_woodbury_nonuniform_spans_and_large_creased_nullspace() -> None:
    rng = np.random.default_rng(1)
    u = np.ascontiguousarray(rng.uniform(0.0, 1.0, 200))
    v = np.ascontiguousarray(rng.uniform(0.0, 1.0, 200))
    pts = np.ascontiguousarray(np.column_stack([u, v, 0.3 * u**2 - 0.2 * v**2 + 0.1 * u * v]))
    kv = rt.generate_uniform_knots(2, 4)

    ku_f = np.array([0.0, 0.0, 0.0, 1e-4, 1.0, 1.0, 1.0], dtype=np.float64)
    prev_rms = 0.0
    for lam in (1e-3, 1e-2, 1e-1, 1.0, 1e4, 1e15):
        r = rt.fit_scattered_surface(
            pts, 2, 2, 4, 4, init_mode="plane", smoothing_lambda=lam, reparam="none", knots_u=ku_f, knots_v=kv
        )
        assert r.max_error < 0.1 and float(np.max(np.abs(r.surface.ctrlpts))) < 5.0
        assert r.rms_error >= prev_rms - 1e-12
        prev_rms = r.rms_error

    ku_6 = np.array([0.0, 0.0, 0.0, 1e-6, 1.0, 1.0, 1.0], dtype=np.float64)
    for lam in (1e-3, 1e-2, 1e-1, 1.0, 1e15):
        for im, rep in (("plane", "none"), ("auto", "sdm")):
            r = rt.fit_scattered_surface(
                pts, 2, 2, 4, 4, init_mode=im, smoothing_lambda=lam, reparam=rep, knots_u=ku_6, knots_v=ku_6
            )
            assert r.max_error < 0.1 and float(np.max(np.abs(r.surface.ctrlpts))) < 5.0

    ku_c0_6 = np.array([0.0, 0.0, 0.0, 1e-6, 0.5, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
    for lam in (1e-3, 1e-2, 1e-1, 1.0, 1e15):
        r = rt.fit_scattered_surface(
            pts, 2, 2, 6, 4, init_mode="plane", smoothing_lambda=lam, reparam="none", knots_u=ku_c0_6, knots_v=kv
        )
        assert r.max_error < 0.1 and float(np.max(np.abs(r.surface.ctrlpts))) < 5.0

    plane_pts = np.ascontiguousarray(np.column_stack([u, v, 0.5 * u - 0.3 * v + 1.0]))
    for exp in (-10, -160, -200):
        k1 = np.array([0.0, 0.0, 10.0**exp, 1.0, 1.0], dtype=np.float64)
        for lam in (0.0, 1e-6, 1e15):
            rb = rt.fit_scattered_surface(
                plane_pts, 1, 1, 3, 3, init_mode="plane", smoothing_lambda=lam, reparam="none", knots_u=k1, knots_v=k1
            )
            assert np.all(np.isfinite(rb.surface.ctrlpts)) and float(np.max(np.abs(rb.surface.ctrlpts))) < 5.0

    rng2 = np.random.default_rng(2026)
    u2 = np.ascontiguousarray(rng2.uniform(0.0, 1.0, 2000))
    v2 = np.ascontiguousarray(rng2.uniform(0.0, 1.0, 2000))
    p2 = np.ascontiguousarray(np.column_stack([u2, v2, 0.3 * u2**2 - 0.4 * v2**2]))

    prev_rms = 0.0
    for lam in (0.05, 0.2, 0.5, 1.0, 5.0, 1e6, 1e15):
        r_unif = rt.fit_scattered_surface(p2, 3, 3, 60, 4, init_mode="plane", smoothing_lambda=lam, reparam="none")
        assert r_unif.max_error < 0.2 and float(np.max(np.abs(r_unif.surface.ctrlpts))) < 5.0
        assert r_unif.rms_error >= prev_rms - 1e-12
        prev_rms = r_unif.rms_error

    ku_c0_17 = np.array(
        [0.0] * 4 + [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.5, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9] + [1.0] * 4,
        dtype=np.float64,
    )
    ku_cm1_17 = np.array(
        [0.0] * 4 + [0.1, 0.2, 0.3, 0.4, 0.5, 0.5, 0.5, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9] + [1.0] * 4,
        dtype=np.float64,
    )
    kv_17 = rt.generate_uniform_knots(3, 17)
    for du, dv, ku_c, kv_c in (
        (3, 3, ku_c0_17, kv_17),
        (3, 3, ku_cm1_17, kv_17),
        (1, 3, None, None),
        (3, 1, None, None),
        (1, 1, None, None),
    ):
        r_big = rt.fit_scattered_surface(
            p2[:800], du, dv, 17, 17, init_mode="plane", smoothing_lambda=1e15, reparam="none", knots_u=ku_c, knots_v=kv_c
        )
        assert np.all(np.isfinite(r_big.surface.ctrlpts)) and float(np.max(np.abs(r_big.surface.ctrlpts))) < 5.0

    r_lo = rt.fit_scattered_surface(pts, 3, 3, 6, 6, init_mode="plane", smoothing_lambda=9e8, reparam="none")
    r_hi = rt.fit_scattered_surface(pts, 3, 3, 6, 6, init_mode="plane", smoothing_lambda=1.1e9, reparam="none")
    assert float(np.max(np.abs(r_lo.surface.ctrlpts - r_hi.surface.ctrlpts))) < 1e-7

    th = rng2.uniform(0.2, 1.3, 250)
    ph = rng2.uniform(0.2, 1.3, 250)
    pts_cap = np.ascontiguousarray(np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]))
    mean_c = pts_cap.mean(axis=0)
    _, _, vt = np.linalg.svd(pts_cap - mean_c, full_matrices=False)
    svd_rms = float(np.sqrt(np.mean(((pts_cap - mean_c) @ vt[2]) ** 2)))
    for im, rep in (("auto", "sdm"), ("sphere", "pdm"), ("sphere", "sdm")):
        r_cap = rt.fit_scattered_surface(
            pts_cap, 3, 3, 6, 6, init_mode=im, smoothing_lambda=1e15, reparam=rep, max_iter=20
        )
        assert abs(r_cap.rms_error - svd_rms) < 1e-4


@pytest.mark.parametrize("mode", ["pdm", "tdm", "sdm"])
def test_scattered_jump_metrics_match_returned_uv(mode):
    u, v = np.random.default_rng(22452).uniform(.02, .98, (2, 500))
    points = np.c_[np.where(u < .5, u, 5 + u), v, np.where(u < .5, 0., 4.)]
    edge = np.linspace(.05, .95, 24)
    points = np.vstack([points, np.c_[np.full(24, .75), edge, np.zeros(24)]])
    result = rt.fit_scattered_surface(
        points, 2, 2, 6, 3, knots_u=np.repeat([0., .5, 1.], 3), knots_v=np.repeat([0., 1.], 3),
        params_u=np.r_[u, np.full(24, .495)], params_v=np.r_[v, edge], reparam=mode, max_iter=5,
    )
    errors = np.linalg.norm(result.surface.eval_batch(result.params_u, result.params_v) - points, axis=1)
    assert result.rms_error == pytest.approx(np.sqrt(np.mean(errors**2)), abs=1e-12, rel=0)
    assert result.max_error == pytest.approx(errors.max(), abs=1e-12, rel=0)
    assert errors.max() < .3


@pytest.mark.parametrize("value", [np.bool_(True), np.array(True), np.ma.array(False)])
def test_scattered_numpy_bool_smoothing(value):
    with pytest.raises(
        TypeError, match="bool" if isinstance(value, np.bool_) else "real numbers"
    ):
        rt.fit_scattered_surface(np.zeros((20, 3)), 2, 2, 3, 3, smoothing_lambda=value)


@pytest.mark.parametrize("eps,rho", [(1e-9, 1.0), (1e-9, 1e3), (1e-105, 1.0)])
def test_scattered_short_panel_curvature(eps, rho):
    t, w = np.polynomial.legendre.leggauss(5)
    t, w = (t + 1) / 2, w / 2
    u, v = [
        x.ravel()
        for x in np.meshgrid(np.r_[eps * t, eps + (1 - eps) * t], t, indexing="ij")
    ]
    points = np.c_[u, v, np.where(u < eps, (u / eps) ** 2, 0.0)]
    result = rt.fit_scattered_surface(
        points,
        2,
        2,
        6,
        3,
        params_u=u,
        params_v=v,
        knots_u=np.repeat([0.0, eps, 1.0], 3),
        knots_v=np.repeat([0.0, 1.0], 3),
        point_weights=np.outer(np.r_[w, w], w).ravel(),
        smoothing_lambda=rho * eps**3,
        reparam="none",
    )
    basis = np.c_[(1 - t) ** 2, 2 * t * (1 - t), t * t]
    curvature = np.array([2.0, -4.0, 2.0])
    design = np.vstack([np.sqrt(w[:, None]) * basis, np.sqrt(rho) * curvature])
    expected = np.linalg.lstsq(design, np.r_[np.sqrt(w) * t * t, 0.0], rcond=None)[0]
    np.testing.assert_allclose(
        result.surface.ctrlpts[:3, :, 2],
        np.tile(expected[:, None], (1, 3)),
        atol=1e-10,
        rtol=0,
    )


def test_scattered_short_crease_large_lambda():
    eps = 1e-11
    ku = np.r_[[0.0] * 4, [eps] * 3, np.linspace(0.08, 0.94, 10), [1.0] * 4]
    kv = np.r_[[0.0] * 4, np.linspace(0.04, 0.96, 13), [1.0] * 4]
    tu = np.r_[eps * np.linspace(0.03, 0.98, 9), np.linspace(0.04, 0.98, 32)]
    u, v = [
        x.ravel() for x in np.meshgrid(tu, np.linspace(0.006, 0.994, 33), indexing="ij")
    ]
    result = rt.fit_scattered_surface(
        np.c_[u, v, np.minimum(u / eps, 1.0) + 0.25 * v],
        3,
        3,
        17,
        17,
        knots_u=ku,
        knots_v=kv,
        params_u=u,
        params_v=v,
        reparam="none",
        smoothing_lambda=1e12,
    )
    assert result.max_error < 1e-9

    noisy = np.c_[u, v, np.sin(7 * u - 3 * v) + 0.5 * np.minimum(u / eps, 1.0)]
    fields = np.c_[np.ones(len(u)), u, v, np.minimum(u / eps, 1.0)]
    limit = fields @ np.linalg.lstsq(fields, noisy, rcond=None)[0]
    r = rt.fit_scattered_surface(
        noisy,
        3,
        3,
        17,
        17,
        knots_u=ku,
        knots_v=kv,
        params_u=u,
        params_v=v,
        reparam="none",
        smoothing_lambda=1e12,
    )
    np.testing.assert_allclose(r.surface.eval_batch(u, v), limit, rtol=0, atol=1e-9)


@pytest.mark.parametrize("q", [1, 2, 3])
@pytest.mark.parametrize("transpose", [False, True])
def test_scattered_linear_penalty_scale(q, transpose):
    h = 1e-12
    t, w = np.polynomial.legendre.leggauss(5)
    t, w = (t + 1) / 2, w / 2
    u, v = [
        x.ravel() for x in np.meshgrid(np.r_[h * t, h + (1 - h) * t], t, indexing="ij")
    ]
    points = np.c_[u, v, np.where(u < h, u / h, 0.0)]
    ku, kv = np.repeat([0.0, h, 1.0], 2), np.repeat([0.0, 1.0], q + 1)
    if transpose:
        u, v, ku, kv = v, u, kv, ku
    result = rt.fit_scattered_surface(
        points,
        *((q, 1, q + 1, 4) if transpose else (1, q, 4, q + 1)),
        params_u=u,
        params_v=v,
        knots_u=ku,
        knots_v=kv,
        point_weights=np.outer(np.r_[w, w], w).ravel(),
        smoothing_lambda=h,
        reparam="none",
    )
    # Minimizing (slope - 1)^2/12 + slope^2 gives slope 1/13 about t=1/2.
    expected = np.repeat((6 + t) / 13, len(t))
    np.testing.assert_allclose(
        result.surface.eval_batch(u, v)[:25, 2], expected, rtol=0, atol=1e-11
    )


def test_scattered_offset_creases():
    rng = np.random.default_rng(111)
    lo, hi = 0.5, 0.5 + 2.0**-45
    knots = np.r_[
        [0.0] * 4,
        np.linspace(0.06, 0.38, 3),
        [lo] * 3,
        [hi] * 3,
        np.linspace(0.6, 0.94, 4),
        [1.0] * 4,
    ]
    a, b, c = rng.random((3, 900))
    u = np.r_[lo * a, lo + (hi - lo) * b, hi + (1 - hi) * c]
    v = rng.permutation(u)

    def ramp(t):
        return np.clip((t - lo) / (hi - lo), 0.0, 1.0)

    pts = np.c_[u, v, ramp(u) - 0.47 * ramp(v)]
    r = rt.fit_scattered_surface(
        pts,
        3,
        3,
        17,
        17,
        params_u=u,
        params_v=v,
        knots_u=knots,
        knots_v=knots,
        reparam="none",
        smoothing_lambda=1e25,
    )
    assert r.max_error < 1e-10

    noisy = pts + 0.01 * rng.normal(size=pts.shape)
    fields = np.c_[
        np.ones(len(u)),
        u,
        v,
        ramp(u),
        ramp(v),
        np.maximum(u - lo, 0.0),
        np.maximum(v - lo, 0.0),
    ]
    expected = fields @ np.linalg.lstsq(fields, noisy, rcond=None)[0]
    r = rt.fit_scattered_surface(
        noisy,
        3,
        3,
        17,
        17,
        params_u=u,
        params_v=v,
        knots_u=knots,
        knots_v=knots,
        reparam="none",
        smoothing_lambda=1e25,
    )
    np.testing.assert_allclose(r.surface.eval_batch(u, v), expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("h", [1e-12, 1e-160])
def test_scattered_bilinear_endpoint_differences(h):
    # Local shape functions on two intervals, with a shared middle node.
    t, w = np.polynomial.legendre.leggauss(3)
    t, w = (t + 1) / 2, w / 2
    uv = np.r_[h * t, h + (1 - h) * t]
    u, v = [a.ravel() for a in np.meshgrid(uv, uv, indexing="ij")]
    knots = np.array([0.0, 0.0, h, 1.0, 1.0])
    basis = np.zeros((6, 3))
    basis[:3, :2] = basis[3:, 1:] = np.c_[1 - t, t]
    design = np.kron(basis, basis)
    points = np.c_[u, v, design[:, 0] + design[:, 3]]
    weights = np.tile(w, 2)
    weights = np.kron(weights, weights)
    fit = rt.fit_scattered_surface(
        points,
        1,
        1,
        3,
        3,
        params_u=u,
        params_v=v,
        knots_u=knots,
        knots_v=knots,
        point_weights=weights,
        smoothing_lambda=h,
        reparam="none",
    )
    mass = np.sqrt(np.r_[h * w, (1 - h) * w])[:, None] * basis
    deriv = np.sqrt([1.0, h / (1 - h)])[:, None] * np.diff(np.eye(3), axis=0)
    a = np.vstack(
        [np.sqrt(weights[:, None]) * design, np.kron(mass, deriv), np.kron(deriv, mass)]
    )
    b = np.zeros((len(a), 3))
    b[: len(points)] = np.sqrt(weights[:, None]) * points
    ref = np.linalg.lstsq(a, b, rcond=None)[0]
    np.testing.assert_allclose(
        fit.surface.ctrlpts.reshape(-1, 3), ref, rtol=0, atol=1e-11
    )


@pytest.mark.parametrize("scale", [1.0, 1e16, 1e80])
def test_scattered_curvature_is_independent_of_other_coordinates(scale):
    t, w = np.polynomial.legendre.leggauss(5)
    t, w = (t + 1) / 2, w / 2
    h = 1e-8
    u, v = [
        a.ravel() for a in np.meshgrid(np.r_[h * t, h + (1 - h) * t], t, indexing="ij")
    ]
    z = np.r_[np.zeros(25), np.repeat(t * t, 5)]
    result = rt.fit_scattered_surface(
        np.c_[scale * u, scale * v, z],
        2,
        2,
        6,
        3,
        knots_u=np.repeat([0.0, h, 1.0], 3),
        knots_v=np.repeat([0.0, 1.0], 3),
        params_u=u,
        params_v=v,
        point_weights=np.outer(np.r_[w, w], w).ravel(),
        smoothing_lambda=1.0,
        reparam="none",
    )
    basis = np.c_[(1 - t) ** 2, 2 * t * (1 - t), t * t]
    design = np.vstack(
        [np.sqrt(w[:, None]) * basis, np.array([2.0, -4.0, 2.0]) / (1 - h) ** 1.5]
    )
    ref = np.linalg.lstsq(design, np.r_[np.sqrt(w) * t * t, 0.0], rcond=None)[0]
    np.testing.assert_allclose(
        result.surface.ctrlpts[3:, :, 2],
        np.tile(ref[:, None], (1, 3)),
        rtol=0,
        atol=1e-11,
    )


@pytest.mark.parametrize("nv", [4, 29])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("multiplicity", [1, 3])
def test_disconnected_panel_preserves_wide_panel_objective(nv, transpose, multiplicity):
    # A full jump separates the left panel. The left panel has a
    # quadratic target independent of v, so its minimizer is a 3x3 solve.
    x, w = np.polynomial.legendre.leggauss(5)
    t, w = (x + 1) / 2, w / 2
    grid = np.array([0.0, 0.25, 0.250001, 1.0])
    cuts = np.linspace(0, 1, nv - 2)
    u, v = [(a[:-1, None] + np.diff(a)[:, None] * t).ravel() for a in (grid, cuts)]
    weights = np.outer(np.tile(w, 3), np.diff(cuts)[:, None] * w).ravel()
    z = np.repeat(np.r_[t**2, np.zeros(2 * len(t))], len(v))
    u, v = (a.ravel() for a in np.meshgrid(u, v, indexing="ij"))
    ku = np.repeat(grid, [3, 3, multiplicity, 3])
    kv = np.r_[np.zeros(3), cuts, np.ones(3)]
    nu = len(ku) - 3
    args = (3, 2, nv, nu) if transpose else (2, 3, nu, nv)
    if transpose:
        u, v, ku, kv = v, u, kv, ku
    lam = 0.001
    fit = rt.fit_scattered_surface(
        np.c_[u, v, z],
        *args,
        knots_u=ku,
        knots_v=kv,
        params_u=u,
        params_v=v,
        smoothing_lambda=lam,
        point_weights=weights,
        reparam="none",
    )
    b = np.c_[(1 - t) ** 2, 2 * t * (1 - t), t**2]
    d = np.array([2.0, -4.0, 2.0])
    ref = np.linalg.solve(
        b.T @ (w[:, None] * b) + lam / grid[1] ** 3 * np.outer(d, d), b.T @ (w * t**2)
    )
    heights = fit.surface.ctrlpts[:, :, 2]
    got = heights.T if transpose else heights
    np.testing.assert_allclose(
        got[:3], np.broadcast_to(ref[:, None], (3, nv)), atol=1e-9, rtol=0
    )


def test_unregularized_tiny_panel_does_not_require_penalty():
    h = 1e-210
    t = np.linspace(0.02, 0.98, 6)
    u, v = (a.ravel() for a in np.meshgrid(np.r_[h * t, t], t, indexing="ij"))
    z = np.r_[np.repeat(t, 6) ** 2, np.zeros(36)]
    fit = rt.fit_scattered_surface(
        np.c_[u, v, z],
        2,
        2,
        6,
        3,
        params_u=u,
        params_v=v,
        knots_u=np.repeat([0.0, h, 1.0], 3),
        knots_v=np.repeat([0.0, 1.0], 3),
        smoothing_lambda=0.0,
        reparam="none",
    )
    assert fit.max_error < 1e-12


@pytest.mark.parametrize("adjacent", [False, True])
def test_shared_narrow_panels_match_piecewise_quadratic_qr(adjacent):
    # Each span has two shared endpoint values and one independent
    # departure from its chord. Only that departure contributes to S_uu.
    h = 2.0**-45
    cuts = np.array(
        [0.0, 0.25, 0.25 + h, 0.25 + 2 * h, 1.0]
        if adjacent
        else [0.0, 0.25, 0.25 + h, 0.7, 0.7 + h, 1.0]
    )
    x, w = np.polynomial.legendre.leggauss(7)
    t, w = (1 + x) / 2, w / 2
    widths = np.diff(cuts)
    n = len(widths)
    samples = cuts[:-1, None] + widths[:, None] * t
    local = (samples - cuts[:-1, None]) / widths[:, None]
    target = (local**2 + np.arange(n)[:, None] % 2).ravel()
    design = np.zeros((samples.size, 2 * n + 1))
    for j, a in enumerate(local):
        design[j * len(t) : (j + 1) * len(t), [j, j + 1, n + 1 + j]] = np.c_[
            1 - a, a, 2 * a * (1 - a)
        ]
    root = np.sqrt(np.tile(w, n))
    penalty = np.zeros((n, 2 * n + 1))
    penalty[:, n + 1 :] = np.diag(4 / widths**1.5)
    matrix = np.vstack([design * root[:, None], penalty])
    scale = np.linalg.norm(matrix, axis=0)
    solution, _, rank, _ = np.linalg.lstsq(
        matrix / scale, np.r_[root * target, np.zeros(n)], rcond=None
    )
    assert rank == 2 * n + 1
    ref = design @ (solution / scale)
    u, v = (a.ravel() for a in np.meshgrid(samples.ravel(), t, indexing="ij"))
    fit = rt.fit_scattered_surface(
        np.c_[u, v, np.repeat(target, len(t))],
        2,
        3,
        2 * n + 1,
        4,
        knots_u=np.r_[0.0, np.repeat(cuts, 2), 1.0],
        knots_v=np.repeat([0.0, 1.0], 4),
        params_u=u,
        params_v=v,
        point_weights=np.outer(np.tile(w, n), w).ravel(),
        smoothing_lambda=1.0,
        reparam="none",
    )
    got = fit.surface.eval_batch(u, v)[:, 2]
    np.testing.assert_allclose(got, np.repeat(ref, len(t)), atol=1e-10, rtol=0)


@pytest.mark.parametrize("degree, multiplicity", [(2, 1), (3, 1), (4, 3)])
@pytest.mark.parametrize("reverse", [False, True])
def test_narrow_smooth_span_truncated_power_reference(degree, multiplicity, reverse):
    # The spline space consists of global polynomials and m truncated
    # powers supported on [0,h]. Check non-affine data on both spans.
    h = 2.0**-40
    x, w = np.polynomial.legendre.leggauss(9)
    t, w = (1 + x) / 2, w / 2
    nodes = np.r_[t * h, h + (1 - h) * t]
    samples = 1 - nodes if reverse else nodes
    # Data use the actual floating-point parameters. Integration nodes
    # stay local so their spacing survives translation to the right end.
    realized = 1 - samples if reverse else samples
    target = np.r_[np.sin(5 * t), np.cos(3 * t)]
    powers = np.arange(degree + 1)
    local = powers[-multiplicity:]
    design = np.column_stack(
        (realized[:, None] ** powers, np.maximum(1 - realized[:, None] / h, 0) ** local)
    )
    deriv = np.zeros_like(design)
    k = powers[2:]
    deriv[:, 2 : degree + 1] = k * (k - 1) * nodes[:, None] ** (k - 2)
    deriv[: len(t), degree + 1 :] = (
        local * (local - 1) * (1 - t[:, None]) ** (local - 2) / h**2
    )
    lam = h**3
    root = np.sqrt(np.tile(w, 2))
    penalty = np.sqrt(lam * np.r_[h * w, (1 - h) * w])
    matrix = np.vstack((root[:, None] * design, penalty[:, None] * deriv))
    scale = np.linalg.norm(matrix, axis=0)
    sol, _, rank, _ = np.linalg.lstsq(
        matrix / scale, np.r_[root * target, np.zeros_like(target)], rcond=None
    )
    assert rank == len(scale)
    expected = design @ (sol / scale)
    u, v = (a.ravel() for a in np.meshgrid(samples, t, indexing="ij"))
    knot = 1 - h if reverse else h
    fit = rt.fit_scattered_surface(
        np.c_[u, v, np.repeat(target, len(t))],
        degree,
        2,
        len(scale),
        3,
        knots_u=np.repeat([0.0, knot, 1.0], [degree + 1, multiplicity, degree + 1]),
        knots_v=np.repeat([0.0, 1.0], 3),
        params_u=u,
        params_v=v,
        point_weights=np.outer(np.tile(w, 2), w).ravel(),
        smoothing_lambda=lam,
        reparam="none",
    )
    # Unit-scale data, equilibrated design condition below 330.
    np.testing.assert_allclose(
        fit.surface.eval_batch(u, v)[:, 2],
        np.repeat(expected, len(t)),
        atol=1e-11,
        rtol=0,
    )


@pytest.mark.parametrize(
    "degree,edges,lam,expected",
    [
        (
            3,
            [0.0, 1e-6, 2e-6, 0.4, 1.0],
            1.0,
            [
                0.9658530212502214,
                0.9658528822831917,
                0.9658526043491321,
                0.9102657925261891,
                0.7711435425994596,
                0.6243602101561875,
                0.5358328296128482,
            ],
        ),
        (
            2,
            [0.0, 0.125, 0.125 + 1e-9, 0.125 + 2e-9, 0.4, 1.0],
            1.0,
            [
                0.9733421905141376,
                0.9459002423605171,
                0.918379888468628,
                0.9183798880283023,
                0.857835110164772,
                0.6624155674817749,
                0.5247954864405926,
            ],
        ),
        (
            2,
            [0.0, 0.125 + 1e-9, 0.125 + 2e-9, 0.125 + 3e-9, 0.125 + 4e-9, 0.4, 1.0],
            1e-27,
            [
                -0.1599923076332239,
                1.5867679275120103,
                0.9785487848421032,
                0.9391644393718368,
                0.8849708847049031,
                0.7776927725461793,
                1.0229410023117778,
                0.7511124723558129,
            ],
        ),
    ],
)
def test_clustered_smooth_controls_match_high_precision(degree, edges, lam, expected):
    # Reference is the 1D weighted normal system with integrated squared
    # second derivatives. Decimal Cox-de Boor and four-point Gauss on
    # each raw span agreed at 75 and 100 digits after conversion to f64.
    t, w = np.polynomial.legendre.leggauss(6)
    t, w = (1 + t) / 2, w / 2
    knots = np.r_[[0.0] * degree, edges, [1.0] * degree]
    samples = np.concatenate([a + (b - a) * t for a, b in zip(edges, edges[1:])])
    z = np.concatenate(
        [np.sin((i + 2) * t) + 0.17 * i + 0.4 * t * t for i in range(len(edges) - 1)]
    )
    u, v = (a.ravel() for a in np.meshgrid(samples, t, indexing="ij"))
    fit = rt.fit_scattered_surface(
        np.c_[u, v, np.repeat(z, len(t))],
        degree,
        2,
        len(expected),
        3,
        knots_u=knots,
        knots_v=np.repeat([0.0, 1.0], 3),
        params_u=u,
        params_v=v,
        point_weights=np.outer(np.tile(w, len(edges) - 1), w).ravel(),
        smoothing_lambda=lam,
        reparam="none",
    )
    np.testing.assert_allclose(
        fit.surface.ctrlpts[:, :, 2],
        np.repeat(np.array(expected)[:, None], 3, axis=1),
        rtol=0,
        atol=1e-11,
    )


@pytest.mark.parametrize("scale", [1.0, 1e-200, 1e300])
def test_offset_span_preserves_integrated_curvature(scale):
    # The normalized endpoints round to 0.5, but all raw nodes differ.
    h = 1e-20
    edges = np.array([-scale, 0.0, 2 * h * scale, scale])
    t, w = np.polynomial.legendre.leggauss(6)
    t, w = (1 + t) / 2, w / 2
    samples = np.concatenate([a + (b - a) * t for a, b in zip(edges, edges[1:])])
    u, v = (a.ravel() for a in np.meshgrid(samples, t, indexing="ij"))
    z = np.repeat(np.r_[np.zeros_like(t), t * t, np.zeros_like(t)], len(t))
    fit = rt.fit_scattered_surface(
        np.c_[np.repeat(np.tile(t, 3), len(t)), v, z],
        2,
        2,
        9,
        3,
        knots_u=np.repeat(edges, 3),
        knots_v=np.repeat([0.0, 1.0], 3),
        params_u=u,
        params_v=v,
        point_weights=np.outer(np.tile(w, 3), w).ravel(),
        smoothing_lambda=h**3,
        reparam="none",
    )
    # lambda / h^3 = 1. The affine projection of t² is t - 1/6.
    # Its orthogonal quadratic remainder shrinks by 1/(1+720).
    line = t - 1 / 6
    expected = line + (t * t - line) / 721
    actual = fit.surface.eval_batch(u, v)[:, 2].reshape(3, len(t), len(t))[1]
    np.testing.assert_allclose(
        actual, np.repeat(expected[:, None], len(t), axis=1), atol=1e-11, rtol=0
    )


def test_smooth_cluster_disconnected_wide_panel_288_controls():
    # Two short C1 spans precede a full jump. The right patch has
    # z=t² in local coordinates and the solution is constant along v.
    t, w = np.polynomial.legendre.leggauss(6)
    t, w = (1 + t) / 2, w / 2
    edges = np.array([0.0, 1e-6, 2e-6, 0.25, 1.0])
    cuts = np.linspace(0.0, 1.0, 35)
    uu, vv = [(a[:-1, None] + np.diff(a)[:, None] * t).ravel() for a in (edges, cuts)]
    u, v = (a.ravel() for a in np.meshgrid(uu, vv, indexing="ij"))
    z = np.repeat(np.r_[np.zeros(3 * len(t)), t * t], len(vv))
    lam = 0.001
    fit = rt.fit_scattered_surface(
        np.c_[u, v, z],
        2,
        2,
        8,
        36,
        knots_u=np.repeat(edges, [3, 1, 1, 3, 3]),
        knots_v=np.r_[0.0, 0.0, cuts, 1.0, 1.0],
        params_u=u,
        params_v=v,
        point_weights=np.outer(np.tile(w, 4), np.diff(cuts)[:, None] * w).ravel(),
        smoothing_lambda=lam,
        reparam="none",
    )
    affine = t - 1 / 6
    ref = affine + (t * t - affine) / (1 + 720 * lam / 0.75**3)
    count = len(t) * len(vv)
    got = fit.surface.eval_batch(u[-count:], v[-count:])[:, 2]
    np.testing.assert_allclose(got, np.repeat(ref, len(vv)), rtol=0, atol=1e-10)
