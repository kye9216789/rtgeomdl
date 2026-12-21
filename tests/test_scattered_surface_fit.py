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
