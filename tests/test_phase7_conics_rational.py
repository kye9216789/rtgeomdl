import time

import numpy as np
import pytest
from scipy.interpolate import make_lsq_spline

import rtgeomdl as rg


def test_a7_1_make_nurbs_circle_and_s7_8_higher_order():
    center = np.array([1.5, -2.0, 0.75], dtype=np.float64)
    x_ax = np.array([1.0, 2.0, 0.0], dtype=np.float64)
    y_ax = np.array([0.0, 1.0, 3.0], dtype=np.float64)
    radius = 3.25
    us = np.linspace(0.0, 1.0, 61)

    for deg_sweep, expected_arcs in (
        (30.0, 1),
        (90.0, 1),
        (91.0, 2),
        (135.0, 2),
        (180.0, 2),
        (181.0, 3),
        (270.0, 3),
        (271.0, 4),
        (360.0, 4),
    ):
        sweep = np.deg2rad(deg_sweep)
        crv = rg.make_nurbs_circle(center, x_ax, y_ax, radius, 0.4, 0.4 + sweep)
        assert crv.degree == 2
        assert crv.num_ctrlpts == 2 * expected_arcs + 1
        pts = crv.eval_batch(us)
        dists = np.linalg.norm(pts - center, axis=1)
        assert np.allclose(dists, radius, atol=1e-13)
        assert crv.arc_length(tol=1e-11) == pytest.approx(radius * sweep, rel=1e-10)
        assert crv.curvature(0.37) == pytest.approx(1.0 / radius, rel=1e-11)

    wrapped = rg.make_nurbs_circle(center, x_ax, y_ax, radius, np.deg2rad(300.0), np.deg2rad(60.0))
    assert wrapped.arc_length(tol=1e-11) == pytest.approx(radius * np.deg2rad(120.0), rel=1e-10)

    full = rg.make_nurbs_circle(center, x_ax, y_ax, radius)
    assert np.allclose(full.eval(0.0), full.eval(1.0), atol=1e-13)
    for k_u in (0.25, 0.5, 0.75):
        dl = full.eval_ders(k_u, 1, side="left")[1]
        dr = full.eval_ders(k_u, 1, side="right")[1]
        assert np.allclose(dl, dr, atol=1e-12)

    for deg in (3, 4, 5, 6):
        ho = rg.make_higher_order_circle(center, x_ax, y_ax, radius, degree=deg)
        assert ho.degree == deg
        assert np.all(ho.weights > 0.0)
        if deg == 5:
            assert ho.num_ctrlpts == 6
        pts = ho.eval_batch(us)
        assert np.allclose(np.linalg.norm(pts - center, axis=1), radius, atol=1e-12)
        assert ho.arc_length(tol=1e-10) == pytest.approx(2.0 * np.pi * radius, rel=1e-9)
        d0 = ho.eval_ders(0.0, 1)
        d1 = ho.eval_ders(1.0, 1)
        assert np.allclose(d0[0], d1[0], atol=1e-12)
        assert np.allclose(d0[1], d1[1], atol=1e-11)

    with pytest.raises(ValueError):
        rg.make_nurbs_circle(center, x_ax, y_ax, -1.0)
    with pytest.raises(ValueError):
        rg.make_nurbs_circle(center, x_ax, 2.0 * x_ax, 1.0)
    with pytest.raises(ValueError):
        rg.make_higher_order_circle(center, x_ax, y_ax, 1.0, degree=2)


def test_a7_2_a7_3_and_s7_7_conics_classification_and_roundtrip():
    def eval_imp(c: np.ndarray, pts: np.ndarray) -> np.ndarray:
        x, y = pts[:, 0], pts[:, 1]
        return c[0] * x**2 + c[1] * x * y + c[2] * y**2 + c[3] * x + c[4] * y + c[5]

    us = np.linspace(0.0, 1.0, 31)

    p0_e = np.array([3.0, 0.0])
    t0_e = np.array([0.0, 1.0])
    p2_e = np.array([0.0, 1.5])
    t2_e = np.array([-1.0, 0.0])
    pm_e = np.array([3.0 * np.cos(0.7), 1.5 * np.sin(0.7)])
    arc_e = rg.make_one_conic_arc(p0_e, t0_e, p2_e, t2_e, pm_e)
    assert 0.0 < arc_e.w1 < 1.0
    crv_e = rg.make_open_conic(p0_e, t0_e, p2_e, t2_e, pm_e)
    c_e = rg.rational_conic_to_implicit(crv_e)
    assert rg.classify_implicit_conic(c_e) == "ellipse"
    assert np.max(np.abs(eval_imp(c_e, crv_e.eval_batch(us)))) < 1e-12
    rt_e = rg.implicit_to_rational_conic(c_e, p0_e, p2_e, pm_e)
    assert np.allclose(rg.rational_conic_to_implicit(rt_e), c_e, atol=1e-12)

    p0_p = np.array([-1.0, 1.0])
    t0_p = np.array([1.0, -2.0])
    p2_p = np.array([2.0, 4.0])
    t2_p = np.array([1.0, 4.0])
    pm_p = np.array([0.5, 0.25])
    arc_p = rg.make_one_conic_arc(p0_p, t0_p, p2_p, t2_p, pm_p)
    assert arc_p.w1 == pytest.approx(1.0, abs=1e-12)
    crv_p = rg.make_open_conic(p0_p, t0_p, p2_p, t2_p, pm_p)
    c_p = rg.rational_conic_to_implicit(crv_p)
    assert rg.classify_implicit_conic(c_p) == "parabola"
    assert np.max(np.abs(eval_imp(c_p, crv_p.eval_batch(us)))) < 1e-12
    rt_p = rg.implicit_to_rational_conic(c_p, p0_p, p2_p, pm_p)
    assert np.allclose(rg.rational_conic_to_implicit(rt_p), c_p, atol=1e-12)

    t_h0, t_hm, t_h2 = -0.6, 0.2, 0.9
    p0_h = np.array([np.cosh(t_h0), np.sinh(t_h0)])
    t0_h = np.array([np.sinh(t_h0), np.cosh(t_h0)])
    p2_h = np.array([np.cosh(t_h2), np.sinh(t_h2)])
    t2_h = np.array([np.sinh(t_h2), np.cosh(t_h2)])
    pm_h = np.array([np.cosh(t_hm), np.sinh(t_hm)])
    arc_h = rg.make_one_conic_arc(p0_h, t0_h, p2_h, t2_h, pm_h)
    assert arc_h.w1 > 1.0
    crv_h = rg.make_open_conic(p0_h, t0_h, p2_h, t2_h, pm_h)
    assert crv_h.num_ctrlpts == 3
    c_h = rg.rational_conic_to_implicit(crv_h)
    assert rg.classify_implicit_conic(c_h) == "hyperbola"
    assert np.max(np.abs(eval_imp(c_h, crv_h.eval_batch(us)))) < 1e-12

    mob = crv_h.reparameterize_mobius(2.5, 0.0, 0.0, 1.0)
    k_orig = rg.conic_shape_factor(*crv_h.weights.tolist())
    k_mob = rg.conic_shape_factor(*mob.weights.tolist())
    assert k_mob == pytest.approx(k_orig, rel=1e-12)
    assert (
        rg.classify_conic_bezier(
            mob.ctrlpts[0],
            mob.ctrlpts[1],
            mob.ctrlpts[2],
            float(mob.weights[0]),
            float(mob.weights[1]),
            float(mob.weights[2]),
        )
        == "hyperbola"
    )

    for deg_sweep, comp, expected_segs in (
        (110.0, False, 1),
        (130.0, False, 2),
        (180.0, False, 2),
        (260.0, True, 2),
        (280.0, True, 4),
    ):
        a2 = np.deg2rad(deg_sweep if not comp else 360.0 - deg_sweep)
        p0 = np.array([1.0, 0.0])
        t0 = np.array([0.0, 1.0])
        p2 = np.array([np.cos(a2), np.sin(a2)])
        t2 = np.array([-np.sin(a2), np.cos(a2)])
        mid_ang = 0.5 * a2 if not comp else 0.5 * a2 + np.pi
        pm = np.array([np.cos(mid_ang), np.sin(mid_ang)])
        crv = rg.make_open_conic(p0, t0, p2, t2, pm)
        assert crv.num_ctrlpts == 2 * expected_segs + 1
        assert np.all(crv.weights > 0.0)
        pts = crv.eval_batch(us)
        assert np.allclose(np.linalg.norm(pts, axis=1), 1.0, atol=1e-12)

    semi = rg.make_one_conic_arc(
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
        np.array([-1.0, 0.0]),
        np.array([0.0, -1.0]),
        np.array([0.0, 1.0]),
    )
    assert semi.w1 == 0.0
    assert np.allclose(semi.eval(0.5), [0.0, 1.0], atol=1e-12)

    with pytest.raises(ValueError):
        rg.make_one_conic_arc(
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([1.0, 1.0, 1.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.5, 0.5, 0.5]),
        )
    assert rg.classify_implicit_conic(np.array([1.0, 0.0, -1.0, 0.0, 0.0, 0.0])) == "degenerate"


def test_s9_3_3_and_a9_11_local_rat_quadratic():
    ang = np.linspace(0.0, np.pi * 0.75, 25)
    arc = np.column_stack([2.0 * np.cos(ang), 2.0 * np.sin(ang)])

    crv_i = rg.interp_local_rat_quadratic(arc, method="akima")
    assert crv_i.degree == 2
    assert crv_i.is_rational
    assert np.all(crv_i.weights > 0.0)
    assert float(np.max(crv_i.project_points_batch(arc).distances)) < 1e-10

    arc_pert = arc.copy()
    arc_pert[20, 1] += 1.0
    crv_i2 = rg.interp_local_rat_quadratic(arc_pert, method="akima")
    assert np.array_equal(crv_i.ctrlpts[:6], crv_i2.ctrlpts[:6])

    for tol in (1e-2, 1e-4):
        res = rg.approx_local_rat_quadratic(arc, max_error=tol)
        assert res.converged
        assert res.curve.degree == 2
        assert np.all(res.curve.weights > 0.0)
        assert res.curve.num_ctrlpts < len(arc)
        assert float(np.max(res.curve.project_points_batch(arc).distances)) <= tol + 1e-10

    xs = np.linspace(0.0, 2.0 * np.pi, 41)
    s_pts = np.column_stack([xs, np.sin(xs)])
    s_res = rg.approx_local_rat_quadratic(s_pts, max_error=1e-3)
    assert s_res.converged
    assert np.all(s_res.curve.weights > 0.0)
    assert float(np.max(s_res.curve.project_points_batch(s_pts).distances)) <= 1e-3 + 1e-10

    line = np.column_stack([np.linspace(0.0, 5.0, 11), 2.0 * np.linspace(0.0, 5.0, 11)])
    l_res = rg.approx_local_rat_quadratic(line, max_error=1e-6)
    assert l_res.converged
    assert l_res.curve.num_ctrlpts == 3
    assert np.allclose(l_res.curve.weights, 1.0, atol=1e-12)


def test_phase7_jacobians_mobius_gauge_and_rational_fitting():
    arc3 = rg.make_nurbs_circle(
        np.array([1.0, -0.5, 2.0]),
        np.array([1.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        2.5,
        0.0,
        np.pi / 2.0,
    )
    us = np.linspace(0.0, 1.0, 21)
    jp, je = rg.rational_curve_jacobians(arc3, us, fix_last_weight=False)
    eps = 1e-7
    for c_idx in range(arc3.num_ctrlpts):
        for d in range(3):
            cp_p = arc3.ctrlpts.copy()
            cp_m = arc3.ctrlpts.copy()
            cp_p[c_idx, d] += eps
            cp_m[c_idx, d] -= eps
            c_p = rg.NurbsCurve(2, cp_p, arc3.knots, arc3.weights)
            c_m = rg.NurbsCurve(2, cp_m, arc3.knots, arc3.weights)
            fd = ((c_p.eval_batch(us) - c_m.eval_batch(us)) / (2.0 * eps)).ravel()
            assert np.allclose(jp[:, c_idx * 3 + d], fd, rtol=1e-6, atol=1e-7)
    for ec in range(arc3.num_ctrlpts - 1):
        w_p = arc3.weights.copy()
        w_m = arc3.weights.copy()
        w_p[ec + 1] *= np.exp(eps)
        w_m[ec + 1] *= np.exp(-eps)
        c_p = rg.NurbsCurve(2, arc3.ctrlpts, arc3.knots, w_p)
        c_m = rg.NurbsCurve(2, arc3.ctrlpts, arc3.knots, w_m)
        fd = ((c_p.eval_batch(us) - c_m.eval_batch(us)) / (2.0 * eps)).ravel()
        assert np.allclose(je[:, ec], fd, rtol=1e-6, atol=1e-7)

    mob = arc3.reparameterize_mobius(3.0, 0.0, 0.0, 1.0)
    pts3 = arc3.eval_batch(us)
    assert float(np.max(mob.project_points_batch(pts3).distances)) < 1e-12

    _, je_open = rg.rational_curve_jacobians(arc3, us, fix_last_weight=False)
    _, je_fix = rg.rational_curve_jacobians(arc3, us, fix_last_weight=True)
    tangents = arc3.tangent_batch(us)
    j_open_n = je_open.reshape(len(us), 3, -1).copy()
    j_fix_n = je_fix.reshape(len(us), 3, -1).copy()
    for k in range(len(us)):
        t_k = tangents[k]
        j_open_n[k] -= np.outer(t_k, t_k @ j_open_n[k])
        j_fix_n[k] -= np.outer(t_k, t_k @ j_fix_n[k])
    s_open = np.linalg.svd(j_open_n.reshape(-1, 2), compute_uv=False)
    s_fix = np.linalg.svd(j_fix_n.reshape(-1, 1), compute_uv=False)
    assert s_open[1] < 1e-12 * s_open[0]
    assert s_fix[0] > 1e-5

    for strat in ("varpro", "full_lm"):
        for rmode in ("tdm_sdm", "schur_odr"):
            res = rg.fit_rational_curve(
                pts3, degree=2, num_ctrlpts=3, strategy=strat, reparam=rmode
            )
            assert res.converged
            assert res.iterations <= 15
            assert res.max_error < 1e-8, f"strat={strat} rmode={rmode} err={res.max_error}"
        res_alt = rg.fit_rational_curve(
            pts3, degree=2, num_ctrlpts=3, strategy=strat, reparam="alternating", max_iter=300
        )
        assert res_alt.max_error < 1e-4

    fixed_res = rg.fit_rational_fixed_weights(
        pts3, degree=2, weights=arc3.weights, params=us, knots=arc3.knots
    )
    assert fixed_res.max_error < 1e-12

    full_circle = rg.make_nurbs_circle(
        np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), 2.0
    )
    u_fc = np.linspace(0.0, 1.0, 81)
    pts_fc = full_circle.eval_batch(u_fc)
    fc_fit = rg.fit_rational_curve(
        pts_fc,
        degree=2,
        num_ctrlpts=9,
        strategy="varpro",
        reparam="schur_odr",
        knots=full_circle.knots,
        params=u_fc,
        tol=1e-12,
    )
    assert fc_fit.converged
    assert fc_fit.max_error < 1e-12

    t_hyp = np.linspace(-1.4, 1.4, 61)
    pts_hyp = np.column_stack([np.cosh(t_hyp), np.sinh(t_hyp)])
    u_hyp = rg.parameterize_points(pts_hyp, method="chord")
    sp_nonrat = make_lsq_spline(u_hyp, pts_hyp, np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]), k=2)
    rmse_nonrat = float(np.sqrt(np.mean(np.sum((sp_nonrat(u_hyp) - pts_hyp) ** 2, axis=1))))
    rat_hyp = rg.fit_rational_curve(
        pts_hyp, degree=2, num_ctrlpts=3, strategy="varpro", reparam="schur_odr"
    )
    assert rat_hyp.converged
    assert rat_hyp.rms_error < rmse_nonrat * 1e-4

    for sc in (1e-4, 1e4):
        res_sc = rg.fit_rational_curve(
            sc * pts3, degree=2, num_ctrlpts=3, strategy="varpro", reparam="schur_odr"
        )
        assert res_sc.converged
        assert res_sc.max_error < 1e-7 * sc

    t_big = np.linspace(0.0, 4.0 * np.pi, 400)
    pts_big = np.column_stack([t_big, np.sin(t_big) / (1.0 + 0.3 * np.cos(t_big)), 0.2 * t_big])
    t0 = time.perf_counter()
    res_big = rg.fit_rational_curve(
        pts_big,
        degree=3,
        num_ctrlpts=70,
        strategy="auto",
        reparam="none",
        max_iter=15,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert res_big.rms_error < 1e-3

    no_iter = rg.fit_rational_curve(
        pts_hyp,
        degree=2,
        num_ctrlpts=3,
        strategy="varpro",
        reparam="none",
        max_iter=0,
        use_sk_init=False,
    )
    assert not no_iter.converged


def test_phase7c_fit_conic_arc_2d_3d_and_noisy():
    ang = np.linspace(0.2, 2.3, 41)
    ell_2d = np.column_stack([3.0 * np.cos(ang) + 1.0, 1.5 * np.sin(ang) - 2.0])
    res_e = rg.fit_conic_arc(ell_2d, refine=True)
    assert res_e.conic_type == "ellipse"
    assert res_e.max_error < 1e-11

    t_h = np.linspace(-1.0, 1.2, 35)
    hyp_2d = np.column_stack([2.0 * np.cosh(t_h), 1.2 * np.sinh(t_h)])
    res_h = rg.fit_conic_arc(hyp_2d, refine=True)
    assert res_h.conic_type == "hyperbola"
    assert res_h.max_error < 1e-11

    xs = np.linspace(-2.0, 3.0, 31)
    par_2d = np.column_stack([xs, 0.5 * xs**2 - xs + 1.0])
    res_p = rg.fit_conic_arc(par_2d, refine=True)
    assert res_p.conic_type == "parabola"
    assert res_p.max_error < 1e-11

    ux = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    uy = np.array([-1.0, 1.0, 2.0]) / np.sqrt(6.0)
    origin = np.array([2.0, -1.0, 3.0])
    ang3 = np.linspace(0.0, 2.0 * np.pi, 65)
    ell_3d = origin + np.outer(2.5 * np.cos(ang3), ux) + np.outer(1.2 * np.sin(ang3), uy)
    res_3d = rg.fit_conic_arc(ell_3d, refine=True)
    assert res_3d.conic_type == "ellipse"
    assert res_3d.max_error < 1e-10

    rng = np.random.default_rng(42)
    noisy_arc = ell_3d[:30] + rng.normal(scale=5e-3, size=(30, 3))
    res_n = rg.fit_conic_arc(noisy_arc, refine=True)
    assert res_n.conic_type == "ellipse"
    assert res_n.rms_error < 1e-2


def test_phase7_adversarial_conic_scales_translations_rotations_and_refine():
    th = np.linspace(0.0, 1.2, 41)
    for radius in (1e-8, 1e-4, 1.0, 1e4, 1e8):
        pts = np.column_stack([radius * np.cos(th), radius * np.sin(th)])
        res = rg.fit_conic_arc(pts, refine=False)
        assert res.conic_type == "circle"
        assert rg.classify_implicit_conic(res.implicit_coeffs) == "circle"
        assert res.max_error / radius < 1e-11

    for offset in (1e3, 1e4, 1e6):
        th_e = np.linspace(0.1, 2.0, 50)
        pts = np.column_stack([offset + 3.0 * np.cos(th_e), -2.0 * offset + 1.5 * np.sin(th_e)])
        res = rg.fit_conic_arc(pts, refine=False)
        assert res.conic_type == "ellipse"
        assert res.max_error < 1e-7

    rng = np.random.default_rng(7)
    q_mat, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    th_r = np.linspace(0.2, 2.2, 50)
    center3 = np.array([1e4, -2e4, 5e3])
    pts_rot = center3 + np.outer(4.0 * np.cos(th_r), q_mat[:, 0]) + np.outer(1.5 * np.sin(th_r), q_mat[:, 1])
    res_rot = rg.fit_conic_arc(pts_rot, refine=False)
    assert res_rot.conic_type == "ellipse"
    assert res_rot.max_error < 1e-9

    sc = 1e-8
    semi_small = rg.make_open_conic(
        np.array([sc, 0.0]),
        np.array([0.0, 1.0]),
        np.array([-sc, 0.0]),
        np.array([0.0, -1.0]),
        np.array([0.0, sc]),
    )
    ev_small = semi_small.eval_batch(np.linspace(0.0, 1.0, 41))
    assert np.max(np.abs(np.linalg.norm(ev_small, axis=1) - sc)) / sc < 1e-12

    th_big = np.linspace(0.0, 1.5 * np.pi, 100)
    pts_big = np.column_stack([2.0 * np.cos(th_big), 1.0 * np.sin(th_big)]) + rng.normal(0.0, 2e-3, (100, 2))
    res_noref = rg.fit_conic_arc(pts_big, refine=False)
    res_ref = rg.fit_conic_arc(pts_big, refine=True)
    assert res_ref.converged
    assert res_ref.rms_error < res_noref.rms_error

    assert rg.classify_implicit_conic(np.array([1.0, 0.0, 1.0, 0.0, 0.0, 1.0])) == "degenerate"
    assert rg.classify_implicit_conic(np.array([1.0, 0.0, 0.0, -10.0, 0.0, 24.0])) == "degenerate"


def test_phase7_adversarial_exact_recovery_default_fit_smoothing_and_edge_cases():
    rng = np.random.default_rng(123)
    for deg, ncp in ((2, 3), (3, 4), (2, 6), (3, 8), (4, 10), (3, 12)):
        cp = np.column_stack(
            [
                np.linspace(0.0, 4.0, ncp),
                np.sin(np.linspace(0.0, 3.0, ncp)) + 0.3 * rng.standard_normal(ncp),
                np.cos(np.linspace(0.0, 2.0, ncp)),
            ]
        )
        ws = np.exp(rng.uniform(-1.8, 1.8, ncp))
        ws /= ws[0]
        kv = rg.generate_uniform_knots(deg, ncp)
        gt = rg.NurbsCurve(deg, cp, kv, ws)
        u = np.linspace(0.0, 1.0, 200)
        pts = gt.eval_batch(u)
        for strat in ("varpro", "full_lm"):
            for pin in (True, False):
                res = rg.fit_rational_curve(
                    pts,
                    degree=deg,
                    num_ctrlpts=ncp,
                    strategy=strat,
                    reparam="none",
                    pin_endpoints=pin,
                    params=u,
                    knots=kv,
                    max_iter=100,
                )
                assert res.converged
                assert res.max_error < 1e-9, f"deg={deg} ncp={ncp} {strat} pin={pin} err={res.max_error}"

    u_nu = np.linspace(0.0, 1.0, 300) ** 1.7
    cp8 = np.column_stack([np.linspace(0.0, 5.0, 8), np.sin(np.linspace(0.0, 4.0, 8)), np.cos(np.linspace(0.0, 3.0, 8))])
    w8 = np.exp(np.array([0.0, 0.6, -0.5, 0.9, -0.7, 0.4, -0.3, 0.2]))
    kv8 = rg.generate_uniform_knots(3, 8)
    pts8 = rg.NurbsCurve(3, cp8, kv8, w8).eval_batch(u_nu)
    res_auto = rg.fit_rational_curve(pts8, degree=3, num_ctrlpts=8, max_iter=100)
    res_full = rg.fit_rational_curve(
        pts8, degree=3, num_ctrlpts=8, strategy="full_lm", reparam="tdm_sdm", max_iter=100
    )
    res_none = rg.fit_rational_curve(
        pts8, degree=3, num_ctrlpts=8, strategy="full_lm", reparam="none", max_iter=100
    )
    assert res_auto.rms_error < res_none.rms_error * 0.2
    assert res_auto.rms_error <= res_full.rms_error * 1.5

    pts8_noisy = pts8 + rng.normal(0.0, 1e-3, pts8.shape)
    for strat in ("varpro", "full_lm"):
        res_sm = rg.fit_rational_curve(
            pts8_noisy,
            degree=3,
            num_ctrlpts=8,
            strategy=strat,
            reparam="tdm_sdm",
            smoothing_lambda=1e-6,
            max_weight_ratio=100.0,
        )
        assert float(np.min(res_sm.curve.weights)) > 0.02
        assert float(np.max(res_sm.curve.weights)) < 50.0

    u_inner = np.linspace(0.05, 0.95, 60)
    pts_inner = rg.NurbsCurve(3, cp8, kv8, w8).eval_batch(u_inner)
    res_inner = rg.fit_rational_curve(
        pts_inner,
        degree=3,
        num_ctrlpts=8,
        pin_endpoints=True,
        reparam="none",
        params=u_inner,
        knots=kv8,
    )
    assert res_inner.max_error < 1e-8

    unclamped_kv = np.linspace(0.0, 1.0, 12)
    u_unc = np.linspace(unclamped_kv[3], unclamped_kv[8], 80)
    pts_unc = rg.NurbsCurve(3, cp8, unclamped_kv, w8).eval_batch(u_unc)
    res_unc = rg.fit_rational_curve(
        pts_unc,
        degree=3,
        num_ctrlpts=8,
        pin_endpoints=True,
        reparam="tdm_sdm",
        params=u_unc,
        knots=unclamped_kv,
        max_iter=40,
    )
    assert res_unc.max_error < 1e-6

    m_bench = 1000
    ncp_bench = 40
    u_b = np.linspace(0.0, 1.0, m_bench)
    pts_b = np.column_stack([u_b * 10.0, np.sin(6.0 * u_b), np.cos(4.0 * u_b)]) + rng.normal(0.0, 1e-3, (m_bench, 3))
    t0 = time.perf_counter()
    res_auto_b = rg.fit_rational_curve(pts_b, degree=3, num_ctrlpts=ncp_bench, strategy="auto", reparam="none", max_iter=15)
    t_auto = time.perf_counter() - t0
    t0 = time.perf_counter()
    res_vp_b = rg.fit_rational_curve(pts_b, degree=3, num_ctrlpts=ncp_bench, strategy="varpro", reparam="none", max_iter=15)
    t_vp = time.perf_counter() - t0
    assert t_auto < t_vp
    assert abs(res_auto_b.rms_error - res_vp_b.rms_error) < 1e-4


def test_phase7_adversarial_a9_11_closed_3d_noisy_and_scales():
    rng = np.random.default_rng(99)

    th_c = np.linspace(0.0, 2.0 * np.pi, 121)
    c_pts = np.column_stack([np.cos(th_c), np.sin(th_c)])
    r_c = rg.approx_local_rat_quadratic(c_pts, max_error=1e-3)
    assert r_c.converged
    assert r_c.curve.num_ctrlpts <= 15
    assert r_c.max_error <= 1e-3 + 1e-10

    th_h = np.linspace(0.0, 4.0 * np.pi, 400)
    h_pts = np.column_stack([np.cos(th_h), np.sin(th_h), 0.3 * th_h])
    r_h = rg.approx_local_rat_quadratic(h_pts, max_error=1e-4)
    assert r_h.converged
    assert r_h.curve.num_ctrlpts < 200
    assert r_h.max_error <= 1e-4 + 1e-10

    x_l = np.linspace(0.0, 1.0, 500)
    l_pts = np.column_stack([x_l, 2.0 * x_l]) + rng.normal(0.0, 1e-4, (500, 2))
    r_l = rg.approx_local_rat_quadratic(l_pts, max_error=1e-3)
    assert r_l.converged
    assert r_l.curve.num_ctrlpts <= 5
    assert r_l.max_error <= 1e-3 + 1e-10

    th_nc = np.linspace(0.0, 1.5 * np.pi, 200)
    nc_pts = np.column_stack([np.cos(th_nc), np.sin(th_nc)]) + rng.normal(0.0, 1e-3, (200, 2))
    r_nc = rg.approx_local_rat_quadratic(nc_pts, max_error=5e-3)
    assert r_nc.converged
    assert r_nc.curve.num_ctrlpts < 30
    assert float(np.max(r_nc.curve.weights)) <= 3.0
    assert r_nc.max_error <= 5e-3 + 1e-10

    for sc in (1e-8, 1e8):
        s_pts = sc * np.column_stack([np.cos(th_c[:60]), np.sin(th_c[:60])])
        tol = 1e-5 * sc
        r_s = rg.approx_local_rat_quadratic(s_pts, max_error=tol)
        assert r_s.converged
        assert r_s.max_error <= tol * (1.0 + 1e-9)
