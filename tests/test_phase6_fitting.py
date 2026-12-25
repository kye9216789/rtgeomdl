import numpy as np
import pytest
from geomdl import fitting as geomdl_fitting
from scipy.interpolate import BSpline, CubicHermiteSpline, CubicSpline, make_interp_spline, make_lsq_spline
from scipy.linalg import null_space

import rtgeomdl as rg


def test_a9_1_example_9_1_and_geomdl_scipy_parity():
    pts = np.array(
        [
            [0.0, 0.0],
            [3.0, 4.0],
            [-1.0, 4.0],
            [-4.0, 0.0],
            [-4.0, -3.0],
        ],
        dtype=np.float64,
    )
    crv = rg.interpolate_curve(pts, degree=3, method="chord")
    params = rg.parameterize_points(pts, method="chord")

    eval_pts = crv.eval_batch(params)
    assert np.allclose(eval_pts, pts, atol=1e-12, rtol=0)

    g_crv = geomdl_fitting.interpolate_curve(pts.tolist(), degree=3)
    us = np.linspace(0.0, 1.0, 41)
    g_pts = np.array(g_crv.evaluate_list(us.tolist()), dtype=np.float64)
    assert np.allclose(crv.eval_batch(us), g_pts, atol=1e-9, rtol=0)

    sp = make_interp_spline(params, pts, k=3, t=crv.knots)
    assert np.allclose(crv.eval_batch(us), sp(us), atol=1e-11, rtol=0)

    t = np.linspace(0.0, 2.0 * np.pi, 11)
    pts3 = np.column_stack([np.cos(t), np.sin(t), 0.25 * t])
    for degree in (1, 2, 3, 4, 5):
        c3 = rg.interpolate_curve(pts3, degree=degree, method="centripetal")
        u3 = rg.parameterize_points(pts3, method="centripetal")
        assert np.allclose(c3.eval_batch(u3), pts3, atol=1e-11, rtol=0)
        sp3 = make_interp_spline(u3, pts3, k=degree, t=c3.knots)
        assert np.allclose(c3.eval_batch(us), sp3(us), atol=1e-11, rtol=0)


def test_a9_1_periodic_and_validation_errors():
    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    ring = np.column_stack([2.0 * np.cos(angles), np.sin(angles), 0.3 * np.sin(2.0 * angles)])
    params = rg.parameterize_closed_points(ring, method="chord")

    for degree in (2, 3, 4):
        crv = rg.interpolate_curve(ring, degree=degree, method="chord", periodic=True)
        assert crv.is_periodic(1e-10)
        assert np.allclose(crv.eval_batch(params), ring, atol=1e-11, rtol=0)
        a, b = crv.domain
        d_start = crv.eval_ders(a, degree - 1, side="right")
        d_end = crv.eval_ders(b, degree - 1, side="left")
        assert np.allclose(d_start, d_end, atol=1e-9, rtol=0)

    dup = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [2.0, 1.0]], dtype=np.float64)
    with pytest.raises(ValueError):
        rg.interpolate_curve(dup, degree=2)

    pts6 = np.column_stack([np.linspace(0.0, 5.0, 6), np.linspace(0.0, 1.0, 6) ** 2])
    bad_params = np.array([0.0, 0.5, 0.6, 0.7, 0.8, 1.0], dtype=np.float64)
    bad_knots = np.array([0.0, 0.0, 0.0, 0.0, 0.1, 0.2, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    with pytest.raises(ValueError):
        rg.interpolate_curve(pts6, degree=3, params=bad_params, knots=bad_knots)

    f_pts = np.asfortranarray(pts6)
    with pytest.raises(ValueError):
        rg.interpolate_curve(f_pts, degree=3)


def test_a9_2_tridiagonal_and_clamped_cubic_spline_scipy_parity():
    rng = np.random.default_rng(7)
    for n in (1, 2, 15):
        sub = rng.uniform(-0.3, 0.3, size=max(n - 1, 0))
        sup = rng.uniform(-0.3, 0.3, size=max(n - 1, 0))
        diag = rng.uniform(3.0, 5.0, size=n)
        rhs = rng.normal(size=(n, 3))
        x = rg.solve_tridiagonal(sub, diag, sup, rhs)
        mat = np.diag(diag)
        if n > 1:
            mat += np.diag(sub, -1) + np.diag(sup, 1)
        assert np.allclose(x, np.linalg.solve(mat, rhs), atol=1e-12, rtol=0)

    params = np.array([0.0, 0.005, 0.02, 0.15, 0.65, 0.99, 1.0], dtype=np.float64)
    pts = np.column_stack([np.cos(3.0 * params), np.sin(2.5 * params), params**2 - 0.5 * params])
    d0 = np.array([0.5, 2.5, -0.5], dtype=np.float64)
    dn = np.array([-3.0 * np.sin(3.0), 2.5 * np.cos(2.5), 1.5], dtype=np.float64)

    crv = rg.interpolate_cubic_with_tangents(pts, d0, dn, params=params)
    cs = CubicSpline(params, pts, bc_type=((1, d0), (1, dn)))

    us = np.linspace(0.0, 1.0, 81)
    assert np.allclose(crv.eval_batch(us), cs(us), atol=1e-10, rtol=0)
    assert np.allclose(crv.eval_ders(0.0, 1)[1], d0, atol=1e-11, rtol=0)
    assert np.allclose(crv.eval_ders(1.0, 1)[1], dn, atol=1e-11, rtol=0)

    for count in (2, 3):
        u_small = np.linspace(0.0, 1.0, count)
        p_small = np.column_stack([u_small, np.sin(u_small)])
        t0 = np.array([1.0, 1.0], dtype=np.float64)
        tn = np.array([1.0, np.cos(1.0)], dtype=np.float64)
        c_small = rg.interpolate_cubic_with_tangents(p_small, t0, tn, params=u_small)
        cs_small = CubicSpline(u_small, p_small, bc_type=((1, t0), (1, tn)))
        assert np.allclose(c_small.eval_batch(us), cs_small(us), atol=1e-11, rtol=0)


def test_s9_2_2_end_derivs_and_s9_2_4_hermite_scipy_parity():
    params = np.array([2.0, 2.4, 3.1, 3.8, 4.5, 5.0], dtype=np.float64)
    pts = np.column_stack([np.cos(params), np.sin(params), 0.2 * params**2])
    d0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    dn = np.array([-np.sin(5.0), np.cos(5.0), 2.0], dtype=np.float64)

    for degree in (2, 3, 4, 5):
        crv = rg.interpolate_curve_end_derivs(pts, degree=degree, d0=d0, dn=dn, params=params)
        assert crv.domain == pytest.approx((2.0, 5.0))
        assert np.allclose(crv.eval_batch(params), pts, atol=1e-11, rtol=0)
        assert np.allclose(crv.eval_ders(params[0], 1)[1], d0, atol=1e-11, rtol=0)
        assert np.allclose(crv.eval_ders(params[-1], 1)[1], dn, atol=1e-11, rtol=0)

    derivs = np.column_stack([-np.sin(params), np.cos(params), 0.4 * params])
    h3 = rg.interpolate_curve_hermite(pts, derivs, degree=3, params=params)
    sp_h3 = CubicHermiteSpline(params, pts, derivs)
    us = np.linspace(2.0, 5.0, 61)
    assert np.allclose(h3.eval_batch(us), sp_h3(us), atol=1e-11, rtol=0)

    h2 = rg.interpolate_curve_hermite(pts, derivs, degree=2, params=params)
    for u_k, pt_k, d_k in zip(params, pts, derivs):
        ev = h2.eval_ders(float(u_k), 1)
        assert np.allclose(ev[0], pt_k, atol=1e-11, rtol=0)
        assert np.allclose(ev[1], d_k, atol=1e-11, rtol=0)


def test_s9_4_1_global_approx_geomdl_scipy_parity_and_fairness():
    t = np.linspace(0.0, 1.0, 41)
    pts = np.column_stack([3.0 * t, np.sin(2.0 * np.pi * t), 0.5 * np.cos(np.pi * t)])
    params = rg.parameterize_points(pts, method="chord")
    num_ctrlpts = 10

    res_pin = rg.approximate_curve(pts, degree=3, num_ctrlpts=num_ctrlpts, pin_endpoints=True)
    g_crv = geomdl_fitting.approximate_curve(pts.tolist(), degree=3, ctrlpts_size=num_ctrlpts)
    us = np.linspace(0.0, 1.0, 51)
    g_pts = np.array(g_crv.evaluate_list(us.tolist()), dtype=np.float64)
    assert np.allclose(res_pin.curve.eval_batch(us), g_pts, atol=1e-9, rtol=0)

    res_unpin = rg.approximate_curve(
        pts, degree=3, num_ctrlpts=num_ctrlpts, pin_endpoints=False, params=params
    )
    sp_lsq = make_lsq_spline(params, pts, res_unpin.curve.knots, k=3)
    assert np.allclose(res_unpin.curve.eval_batch(us), sp_lsq(us), atol=1e-10, rtol=0)

    def bending_energy(curve: rg.NurbsCurve) -> float:
        grid = np.linspace(0.0, 1.0, 201)
        d2 = curve.eval_ders_batch(grid, 2)[:, 2, :]
        return float(np.trapezoid(np.sum(d2**2, axis=1), grid))

    energies = []
    for lam in (0.0, 1e-4, 1e-2, 1.0, 1e4):
        r = rg.approximate_curve(
            pts,
            degree=3,
            num_ctrlpts=num_ctrlpts,
            pin_endpoints=True,
            smoothing_lambda=lam,
        )
        energies.append(bending_energy(r.curve))
    for prev, nxt in zip(energies, energies[1:]):
        assert nxt <= prev + 1e-10

    straight = rg.approximate_curve(
        pts, degree=3, num_ctrlpts=num_ctrlpts, pin_endpoints=True, smoothing_lambda=1e7
    ).curve
    line = (1.0 - us)[:, None] * pts[0] + us[:, None] * pts[-1]
    assert np.max(np.linalg.norm(straight.eval_batch(us) - line, axis=1)) < 1e-2

    small = pts[::8].copy()
    exact_fit = rg.approximate_curve(small, degree=3, num_ctrlpts=len(small))
    assert exact_fit.max_error < 1e-11


def test_a9_6_weighted_constrained_least_squares():
    t = np.linspace(0.0, 1.0, 51)
    pts = np.column_stack([2.0 * t, np.sin(2.0 * np.pi * t), np.cos(np.pi * t)])
    params = rg.parameterize_points(pts, method="chord")

    p_constraints = [
        (0.0, pts[0]),
        (float(params[25]), pts[25]),
        (1.0, pts[-1]),
    ]
    d0 = np.array([2.0, 2.0 * np.pi, 0.0], dtype=np.float64)
    dn = np.array([2.0, 2.0 * np.pi, 0.0], dtype=np.float64)
    d_constraints = [(0.0, d0), (1.0, dn)]

    res = rg.approximate_curve_constrained(
        pts,
        degree=3,
        num_ctrlpts=12,
        point_constraints=p_constraints,
        deriv_constraints=d_constraints,
        params=params,
    )
    assert res.converged
    for u_c, q_c in p_constraints:
        assert np.allclose(res.curve.eval(u_c), q_c, atol=1e-11, rtol=0)
    for u_d, dv in d_constraints:
        assert np.allclose(res.curve.eval_ders(u_d, 1)[1], dv, atol=1e-10, rtol=0)
    # Solve independently in the seven-dimensional constraint null space.
    basis = BSpline(res.curve.knots, np.eye(12), 3)
    design = basis(params)
    constraints = np.vstack((basis([u for u, _ in p_constraints]),
                             basis([u for u, _ in d_constraints], nu=1)))
    targets = np.array([value for _, value in p_constraints + d_constraints])
    particular = np.linalg.lstsq(constraints, targets, rcond=None)[0]
    free = null_space(constraints)
    correction = np.linalg.lstsq(design @ free, pts - design @ particular, rcond=None)[0]
    np.testing.assert_allclose(res.curve.ctrlpts, particular + free @ correction, atol=1e-11, rtol=0)

    mid = 20
    prev_err = float("inf")
    for w_val in (1.0, 100.0, 1e5):
        w = np.ones(len(pts), dtype=np.float64)
        w[mid] = w_val
        rw = rg.approximate_curve_constrained(
            pts,
            degree=3,
            num_ctrlpts=9,
            point_weights=w,
            point_constraints=[(0.0, pts[0]), (1.0, pts[-1])],
            params=params,
        )
        err = float(np.linalg.norm(rw.curve.eval(float(params[mid])) - pts[mid]))
        assert err < prev_err
        prev_err = err
    assert prev_err < 1e-4

    full_c = [(float(params[i]), pts[i]) for i in np.linspace(0, 50, 8, dtype=int)]
    pure_interp = rg.approximate_curve_constrained(
        pts, degree=3, num_ctrlpts=8, point_constraints=full_c, params=params
    )
    for u_c, q_c in full_c:
        assert np.allclose(pure_interp.curve.eval(u_c), q_c, atol=1e-11, rtol=0)

    no_c = rg.approximate_curve_constrained(pts, degree=3, num_ctrlpts=10, params=params)
    unpin = rg.approximate_curve(pts, degree=3, num_ctrlpts=10, pin_endpoints=False, params=params)
    us = np.linspace(0.0, 1.0, 31)
    assert np.allclose(no_c.curve.eval_batch(us), unpin.curve.eval_batch(us), atol=1e-11, rtol=0)

    with pytest.raises(ValueError):
        rg.approximate_curve_constrained(
            pts,
            degree=3,
            num_ctrlpts=8,
            point_constraints=[(0.5, pts[25]), (0.5, pts[25] + 1.0)],
            params=params,
        )

    with pytest.raises(ValueError):
        over = [(float(u), pts[0]) for u in np.linspace(0.0, 1.0, 9)]
        rg.approximate_curve_constrained(
            pts, degree=3, num_ctrlpts=8, point_constraints=over, params=params
        )


def test_a9_8_and_a9_9_error_bounds_and_bounded_knot_removal():
    ctrl = np.array(
        [
            [0.0, 0.0],
            [1.0, 2.0],
            [2.0, -1.0],
            [3.0, 3.0],
            [4.0, 0.5],
            [5.0, 2.5],
            [6.0, 0.0],
        ],
        dtype=np.float64,
    )
    knots_even = np.array([0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0])
    crv_even = rg.NurbsCurve(3, ctrl, knots_even)
    bnd_even = rg.knot_removal_error_bound(crv_even, 5)
    rem_even, cnt_even = crv_even.remove_knot(0.5, num=1, tol=1e9)
    assert cnt_even == 1
    grid = np.linspace(0.0, 1.0, 201)
    diff_even = np.linalg.norm(crv_even.eval_batch(grid) - rem_even.eval_batch(grid), axis=1)
    pred_even = np.array(
        [bnd_even * rg.one_basis_fun(3, knots_even, 3, float(u)) for u in grid]
    )
    assert np.allclose(diff_even, pred_even, atol=1e-11, rtol=0)

    ctrl_odd = np.vstack([ctrl, [7.0, 1.0]])
    knots_odd = np.array([0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0])
    crv_odd = rg.NurbsCurve(3, ctrl_odd, knots_odd)
    bnd_odd = rg.knot_removal_error_bound(crv_odd, 5)
    rem_odd, cnt_odd = crv_odd.remove_knot(0.5, num=1, tol=1e9)
    assert cnt_odd == 1
    diff_odd = np.linalg.norm(crv_odd.eval_batch(grid) - rem_odd.eval_batch(grid), axis=1)
    pred_odd = np.array(
        [bnd_odd * rg.one_basis_fun(3, knots_odd, 3, float(u)) for u in grid]
    )
    assert np.allclose(diff_odd, pred_odd, atol=1e-11, rtol=0)

    base = rg.NurbsCurve(
        3,
        np.array([[0.0, 0.0], [1.0, 1.5], [2.5, -1.0], [4.0, 0.5]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
    )
    refined = base.refine_knots(np.linspace(0.05, 0.95, 19))
    u_track = np.linspace(0.0, 1.0, 81)
    exact_back, errs0 = rg.remove_knots_bounded(refined, u_track, max_error=0.0)
    assert exact_back.num_ctrlpts == base.num_ctrlpts
    assert np.max(errs0) < 1e-12

    ref_ctrl = refined.ctrlpts.copy()
    ref_ctrl[5, 1] += 1e-2
    pert1 = rg.NurbsCurve(3, ref_ctrl, refined.knots)
    b1 = rg.knot_removal_error_bound(pert1, 8)
    ref_ctrl2 = refined.ctrlpts.copy()
    ref_ctrl2[5, 1] += 2e-2
    pert2 = rg.NurbsCurve(3, ref_ctrl2, refined.knots)
    b2 = rg.knot_removal_error_bound(pert2, 8)
    assert b2 == pytest.approx(2.0 * b1, rel=1e-10)

    comp, errs_f = rg.remove_knots_bounded(crv_even, u_track, max_error=0.5)
    actual_dev = np.max(
        np.linalg.norm(crv_even.eval_batch(u_track) - comp.eval_batch(u_track), axis=1)
    )
    assert actual_dev <= 0.5 + 1e-11
    assert np.all(errs_f <= 0.5 + 1e-11)

    bezier_collapse, _ = rg.remove_knots_bounded(crv_even, u_track, max_error=1e6)
    assert bezier_collapse.num_ctrlpts == crv_even.degree + 1

    rat = rg.NurbsCurve(
        2,
        np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [-1.0, 1.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]),
        weights=np.array([1.0, 0.7, 1.0, 0.8]),
    )
    with pytest.raises(ValueError):
        rg.knot_removal_error_bound(rat, 3)
    with pytest.raises(ValueError):
        rg.remove_knots_bounded(rat, u_track, 1e-2)


def test_a9_10_global_approximation_to_tolerance():
    t = np.linspace(0.0, 2.0 * np.pi, 101)
    helix = np.column_stack([np.cos(t), np.sin(t), 0.25 * t])

    for tol in (1e-2, 1e-4):
        res = rg.approximate_curve_to_tolerance(helix, degree=3, max_error=tol)
        assert res.converged
        assert res.curve.num_ctrlpts < len(helix)
        proj = res.curve.project_points_batch(helix)
        assert float(np.max(proj.distances)) <= tol + 1e-10
        assert res.max_error <= tol + 1e-10

    loose = rg.approximate_curve_to_tolerance(helix, degree=3, max_error=1e6)
    assert loose.converged
    assert loose.curve.num_ctrlpts == 4

    rng = np.random.default_rng(123)
    noisy = helix + rng.normal(scale=0.02, size=helix.shape)
    noisy_fit = rg.approximate_curve_to_tolerance(noisy, degree=3, max_error=0.08)
    assert noisy_fit.converged
    assert noisy_fit.curve.num_ctrlpts < len(noisy)
    assert float(np.max(noisy_fit.curve.project_points_batch(noisy).distances)) <= 0.08 + 1e-10

    sub_eps = rg.approximate_curve_to_tolerance(noisy, degree=3, max_error=1e-17, max_iter=2)
    assert not sub_eps.converged
    assert np.isfinite(sub_eps.max_error)
    assert sub_eps.max_error < 1e-12


def test_s9_3_local_interp_and_a9_12_local_cubic_approx():
    t = np.linspace(0.0, 1.5 * np.pi, 12)
    pts = np.column_stack([np.cos(t), np.sin(t), 0.3 * t])

    for method in ("bessel", "akima"):
        tangs = rg.estimate_tangents(pts, method=method)
        assert tangs.shape == pts.shape
        assert np.allclose(np.linalg.norm(tangs, axis=1), 1.0, atol=1e-12, rtol=0)

        p_crv = rg.interp_local_parabolic(pts, method=method)
        assert p_crv.degree == 2
        assert float(np.max(p_crv.project_points_batch(pts).distances)) < 1e-10

        c_crv = rg.interp_local_cubic(pts, method=method)
        assert c_crv.degree == 3
        assert float(np.max(c_crv.project_points_batch(pts).distances)) < 1e-10

        u_internal = np.unique(c_crv.knots)[1:-1]
        for u_k in u_internal:
            dl = c_crv.eval_ders(float(u_k), 1, side="left")
            dr = c_crv.eval_ders(float(u_k), 1, side="right")
            assert np.allclose(dl[0], dr[0], atol=1e-11, rtol=0)
            tl = dl[1] / np.linalg.norm(dl[1])
            tr = dr[1] / np.linalg.norm(dr[1])
            assert float(np.dot(tl, tr)) > 1.0 - 1e-10

    pts_mod = pts.copy()
    pts_mod[10, 1] += 2.0
    c_a = rg.interp_local_cubic(pts, method="akima")
    c_b = rg.interp_local_cubic(pts_mod, method="akima")
    assert np.array_equal(c_a.ctrlpts[:6], c_b.ctrlpts[:6])

    line_pts = np.column_stack([np.linspace(0.0, 5.0, 8), np.zeros(8)])
    for fn in (rg.interp_local_parabolic, rg.interp_local_cubic):
        lc = fn(line_pts, method="akima")
        us = np.linspace(0.0, 1.0, 51)
        assert np.max(np.abs(lc.eval_batch(us)[:, 1])) < 1e-12

    s_t = np.linspace(0.0, 3.0 * np.pi, 161)
    spiral = np.column_stack([np.cos(s_t) * (1.0 + 0.1 * s_t), np.sin(s_t), 0.2 * s_t])
    for tol in (1e-2, 1e-4):
        res = rg.approx_local_cubic(spiral, max_error=tol)
        assert res.converged
        assert res.curve.degree == 3
        assert res.curve.num_ctrlpts < len(spiral)
        assert float(np.max(res.curve.project_points_batch(spiral).distances)) <= tol + 1e-9

    l_pts = np.vstack(
        [
            np.column_stack([np.linspace(0.0, 5.0, 26), np.zeros(26)]),
            np.column_stack([np.full(25, 5.0), np.linspace(0.2, 5.0, 25)]),
        ]
    )
    l_res = rg.approx_local_cubic(l_pts, max_error=1e-3, corner_angle_deg=45.0)
    assert l_res.converged
    u_int = np.unique(l_res.curve.knots)[1:-1]
    assert any(rg.knot_multiplicity(l_res.curve.knots, float(u)) == 3 for u in u_int)
    sampled = l_res.curve.eval_batch(np.linspace(0.0, 1.0, 401))
    assert float(np.max(sampled[:, 0])) <= 5.0 + 1e-9
    assert float(np.min(sampled[:, 1])) >= -1e-9


def test_phase6_review_regressions_and_edge_cases():
    angles_closed = np.linspace(0.0, 2.0 * np.pi, 13)
    ring_closed = np.column_stack([np.cos(angles_closed), np.sin(angles_closed)])
    crv_closed = rg.interpolate_curve(ring_closed, degree=3, periodic=True)
    assert crv_closed.num_ctrlpts == 12 + 3
    assert crv_closed.is_periodic(1e-10)

    angles_big = np.linspace(0.0, 2.0 * np.pi, 2000, endpoint=False)
    ring_big = np.column_stack(
        [np.cos(angles_big), np.sin(angles_big), 0.2 * np.sin(3.0 * angles_big)]
    )
    crv_big = rg.interpolate_curve(ring_big, degree=3, periodic=True)
    params_big = rg.parameterize_closed_points(ring_big, method="chord")
    assert np.allclose(crv_big.eval_batch(params_big), ring_big, atol=1e-10, rtol=0)

    crv_big_even = rg.interpolate_curve(ring_big, degree=2, periodic=True)
    assert np.allclose(crv_big_even.eval_batch(params_big), ring_big, atol=1e-10, rtol=0)

    params_nu = np.array([10.0, 11.2, 15.0, 21.5, 29.0, 30.0], dtype=np.float64)
    pts_nu = np.column_stack([np.sin(0.2 * params_nu), np.cos(0.15 * params_nu)])
    d0_nu = np.array([0.2 * np.cos(2.0), -0.15 * np.sin(1.5)], dtype=np.float64)
    dn_nu = np.array([0.2 * np.cos(6.0), -0.15 * np.sin(4.5)], dtype=np.float64)
    c_nu = rg.interpolate_cubic_with_tangents(pts_nu, d0_nu, dn_nu, params=params_nu)
    cs_nu = CubicSpline(params_nu, pts_nu, bc_type=((1, d0_nu), (1, dn_nu)))
    us_nu = np.linspace(10.0, 30.0, 51)
    assert np.allclose(c_nu.eval_batch(us_nu), cs_nu(us_nu), atol=1e-11, rtol=0)

    a_dom, b_dom = crv_closed.domain
    u_per = np.linspace(a_dom, b_dom, 41)
    red_per, errs_per = rg.remove_knots_bounded(crv_closed, u_per, max_error=0.05)
    assert np.all(errs_per <= 0.05 + 1e-11)
    assert float(
        np.max(np.linalg.norm(crv_closed.eval_batch(u_per) - red_per.eval_batch(u_per), axis=1))
    ) <= 0.05 + 1e-10

    scale = 1e6
    base_big = rg.NurbsCurve(
        3,
        scale * np.array([[0.0, 0.0], [1.0, 1.5], [2.5, -1.0], [4.0, 0.5]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
    )
    refined_big = base_big.refine_knots(np.linspace(0.05, 0.95, 19))
    u_track = np.linspace(0.0, 1.0, 51)
    back_big, _ = rg.remove_knots_bounded(refined_big, u_track, max_error=0.0)
    assert back_big.num_ctrlpts == 4

    seed_errs = np.full(len(u_track), 0.04, dtype=np.float64)
    _, errs_seeded = rg.remove_knots_bounded(
        crv_closed, u_per[: len(u_track)] if len(u_per) >= len(u_track) else u_per,
        max_error=0.05,
        initial_errors=seed_errs[: len(u_per)],
    )
    assert np.all(errs_seeded >= 0.04 - 1e-12)
    assert np.all(errs_seeded <= 0.05 + 1e-11)

    t_pts = np.linspace(0.0, 1.0, 31)
    pts_2d = np.column_stack([2.0 * t_pts, np.sin(np.pi * t_pts)])
    unclamped_kv = np.array([-0.3, -0.2, -0.1, 0.0, 0.25, 0.5, 0.75, 1.0, 1.1, 1.2, 1.3])
    inner_u = 0.05 + 0.9 * t_pts
    fit_unclamped = rg.approximate_curve(
        pts_2d, degree=3, num_ctrlpts=7, pin_endpoints=True, params=inner_u, knots=unclamped_kv
    )
    assert np.allclose(fit_unclamped.curve.eval(float(inner_u[0])), pts_2d[0], atol=1e-11, rtol=0)
    assert np.allclose(fit_unclamped.curve.eval(float(inner_u[-1])), pts_2d[-1], atol=1e-11, rtol=0)

    with pytest.raises(ValueError):
        rg.approximate_curve_constrained(
            pts_2d, degree=3, num_ctrlpts=8, point_constraints=[(1.5, pts_2d[0])]
        )
    with pytest.raises(ValueError):
        bad_kv = np.array([0.0, 0.0, 0.0, 0.0, 0.6, 0.4, 1.0, 1.0, 1.0, 1.0])
        rg.approximate_curve_constrained(pts_2d, degree=3, num_ctrlpts=6, knots=bad_kv)

    cons_dup = rg.approximate_curve_constrained(
        pts_2d,
        degree=3,
        num_ctrlpts=8,
        point_constraints=[(0.0, pts_2d[0]), (0.0, pts_2d[0]), (1.0, pts_2d[-1])],
    )
    assert np.allclose(cons_dup.curve.eval(0.0), pts_2d[0], atol=1e-11, rtol=0)

    pts_big = scale * pts_2d
    d0_big = scale * np.array([2.0, np.pi], dtype=np.float64)
    res_big_deriv = rg.approximate_curve_constrained(
        pts_big,
        degree=3,
        num_ctrlpts=8,
        point_constraints=[(0.0, pts_big[0]), (1.0, pts_big[-1])],
        deriv_constraints=[(0.0, d0_big)],
        params=t_pts,
    )
    assert np.allclose(res_big_deriv.curve.eval_ders(0.0, 1)[1], d0_big, rtol=1e-10, atol=1e-6)

    dup_helix = np.insert(pts_2d, 5, pts_2d[5], axis=0)
    for deg in (1, 2):
        r_deg = rg.approximate_curve_to_tolerance(dup_helix, degree=deg, max_error=1e-2)
        assert r_deg.converged
        assert r_deg.curve.degree == deg

    r_zero = rg.approximate_curve_to_tolerance(pts_2d, degree=3, max_error=0.0)
    assert r_zero.converged
    assert r_zero.max_error < 1e-12

    t_sc = np.linspace(0.0, 2.0 * np.pi, 20)
    wave = np.column_stack([t_sc, np.sin(t_sc)])
    for method in ("akima", "bessel"):
        t_ref = rg.estimate_tangents(wave, method=method)
        for s in (1e-9, 1e9):
            t_s = rg.estimate_tangents(s * wave, method=method)
            assert np.allclose(t_s, t_ref, atol=1e-12, rtol=0)

    zigzag = np.array(
        [[0.0, 0.0], [1.0, 1.0], [2.0, -1.0], [3.0, 1.0], [4.0, 0.0]], dtype=np.float64
    )
    p_zig = rg.interp_local_parabolic(zigzag, method="akima")
    assert float(np.max(p_zig.project_points_batch(zigzag).distances)) < 1e-10

    a_zero = rg.approx_local_cubic(pts_2d, max_error=0.0)
    assert float(np.max(a_zero.curve.project_points_batch(pts_2d).distances)) < 1e-11



@pytest.mark.parametrize("reverse", [False, True])
def test_approximate_curve_pin_inside_tiny_end_span(reverse):
    # The endpoint parameter lies halfway across a tiny span. Its basis row
    # has two equal entries even though it is close to the domain boundary.
    u = np.array([5e-13, 2e-12, .5, 1.])
    k = np.array([0., 0., 1e-12, .5, 1., 1.])
    if reverse:
        u, k = 1 - u[::-1], 1 - k[::-1]
    x = np.arange(4.)[:, None]
    design = BSpline.design_matrix(u, k, 1).toarray()
    fit = rg.approximate_curve(x, 1, 4, params=u, knots=k)
    np.testing.assert_allclose(fit.curve.ctrlpts, np.linalg.solve(design, x), atol=2e-14, rtol=2e-14)
    np.testing.assert_allclose(fit.curve.eval_batch(u), x, atol=2e-14, rtol=2e-14)
