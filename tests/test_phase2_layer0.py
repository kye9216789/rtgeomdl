import math

import numpy as np
import pytest
from geomdl import fitting as geomdl_fitting
from geomdl import helpers as geomdl_helpers
from geomdl import knotvector as geomdl_kv

from rtgeomdl import (
    all_basis_funs,
    approx_knots,
    average_knots,
    average_knots_with_end_ders,
    basis_funs,
    deduplicate_consecutive_points,
    ders_basis_funs,
    ders_one_basis_fun,
    find_span,
    find_span_mult,
    find_span_side,
    generate_periodic_knots,
    generate_uniform_knots,
    greville_abscissae,
    is_clamped,
    knot_multiplicity,
    merge_close_knots,
    one_basis_fun,
    parameterize_closed_points,
    parameterize_grid,
    parameterize_points,
)


def test_find_span_side_and_mult():
    kv = np.array([0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
    assert find_span_side(4, 2, 0.5, kv, "right") == 4
    assert find_span_side(4, 2, 0.5, kv, "left") == 2
    assert find_span_side(4, 2, 0.0, kv, "left") == 2
    assert find_span_side(4, 2, 1.0, kv, "left") == 4

    assert find_span_mult(4, 2, 0.0, kv) == (2, 3)
    assert find_span_mult(4, 2, 0.25, kv) == (2, 0)
    assert find_span_mult(4, 2, 0.5, kv) == (4, 2)
    assert find_span_mult(4, 2, 1.0, kv) == (4, 3)

    with pytest.raises(ValueError, match="invalid side"):
        find_span_side(4, 2, 0.5, kv, "center")  # type: ignore[arg-type]


def test_all_basis_funs_matches_basis_funs():
    kv = np.array([0.0, 0.0, 0.0, 0.0, 0.3, 0.6, 0.6, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    p = 3
    n = len(kv) - p - 2
    for u in (0.0, 0.15, 0.3, 0.45, 0.6, 0.85, 1.0):
        span = find_span(n, p, u, kv)
        tbl = all_basis_funs(span, u, p, kv)
        assert tbl.shape == (p + 1, p + 1)
        for j in range(p + 1):
            expected = basis_funs(span, u, j, kv)
            assert np.allclose(tbl[: j + 1, j], expected, atol=1e-15, rtol=0.0)
            assert np.all(tbl[j + 1 :, j] == 0.0)
            assert math.isclose(float(np.sum(tbl[: j + 1, j])), 1.0, abs_tol=1e-14)


def test_ders_basis_funs_matches_geomdl_and_ex2_3_and_fd():
    # Piegl & Tiller Ex. 2.3
    kv = np.array([0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0], dtype=np.float64)
    span = find_span(7, 2, 2.5, kv)
    ders = ders_basis_funs(span, 2.5, 2, 4, kv)
    assert ders.shape == (5, 3)
    assert np.allclose(ders[0], [0.125, 0.75, 0.125], atol=1e-14, rtol=0.0)
    assert np.allclose(ders[1], [-0.5, 0.0, 0.5], atol=1e-14, rtol=0.0)
    assert np.allclose(ders[2], [1.0, -2.0, 1.0], atol=1e-14, rtol=0.0)
    assert np.array_equal(ders[3], np.zeros(3))
    assert np.array_equal(ders[4], np.zeros(3))

    # Parity with geomdl across degrees and interior/boundary points
    kv3 = np.array([0.0, 0.0, 0.0, 0.0, 0.2, 0.55, 0.8, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    kv3_list = kv3.tolist()
    n3 = len(kv3) - 3 - 2
    for u in (0.0, 0.1, 0.2, 0.37, 0.55, 0.72, 0.8, 0.95, 1.0):
        sp = find_span(n3, 3, u, kv3)
        rt_d = ders_basis_funs(sp, u, 3, 3, kv3)
        gd_d = np.asarray(geomdl_helpers.basis_function_ders(3, kv3_list, sp, u, 3), dtype=np.float64)
        assert np.allclose(rt_d, gd_d, atol=1e-12, rtol=0.0)

    # Central finite-difference check at an interior point
    u0 = 0.37
    h = 1e-6
    sp0 = find_span(n3, 3, u0, kv3)
    d_exact = ders_basis_funs(sp0, u0, 3, 2, kv3)
    b_plus = basis_funs(sp0, u0 + h, 3, kv3)
    b_minus = basis_funs(sp0, u0 - h, 3, kv3)
    b_mid = basis_funs(sp0, u0, 3, kv3)
    fd1 = (b_plus - b_minus) / (2.0 * h)
    fd2 = (b_plus - 2.0 * b_mid + b_minus) / (h * h)
    assert np.allclose(d_exact[1], fd1, rtol=1e-6, atol=1e-8)
    assert np.allclose(d_exact[2], fd2, rtol=1e-4, atol=1e-6)


def test_one_basis_fun_and_ders_one_basis_fun_match_geomdl():
    kv = np.array([0.0, 0.0, 0.0, 0.0, 0.3, 0.6, 0.6, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    kv_list = kv.tolist()
    p = 3
    n = len(kv) - p - 2

    for u in (0.0, 0.15, 0.3, 0.45, 0.6, 0.85):
        sp = find_span(n, p, u, kv)
        d_all = ders_basis_funs(sp, u, p, 4, kv)
        for i in range(n + 1):
            v = one_basis_fun(p, kv, i, u)
            gd_v = geomdl_helpers.basis_function_one(p, kv_list, i, u)
            assert math.isclose(v, gd_v, abs_tol=1e-14)

            dv = ders_one_basis_fun(p, kv, i, u, 4)
            # Note: geomdl.helpers.basis_function_ders_one crashes with IndexError when order > degree,
            # so compare orders 0..=p against geomdl and verify k > p zero-fill against A2.3 (ders_basis_funs).
            # oracle-ok: order == p <= degree
            gd_dv = np.asarray(geomdl_helpers.basis_function_ders_one(p, kv_list, i, u, p), dtype=np.float64)
            assert np.allclose(dv[: p + 1], gd_dv, atol=1e-12, rtol=0.0)
            assert dv[p + 1] == 0.0

            if sp - p <= i <= sp:
                assert np.allclose(dv, d_all[:, i - (sp - p)], atol=1e-13, rtol=0.0)
            else:
                assert np.array_equal(dv, np.zeros(5))

    # Documented A2.5 endpoint quirk at u = U[m], i = n:
    # A2.4 returns 1.0; printed A2.5 and geomdl.helpers.basis_function_ders_one return all zeros!
    assert one_basis_fun(p, kv, n, 1.0) == 1.0
    rt_end = ders_one_basis_fun(p, kv, n, 1.0, 3)
    # oracle-ok: order == 3 == p <= degree
    gd_end = np.asarray(geomdl_helpers.basis_function_ders_one(p, kv_list, n, 1.0, 3), dtype=np.float64)
    assert np.array_equal(rt_end, np.zeros(4))
    assert np.array_equal(rt_end, gd_end)


def test_knot_utilities_match_geomdl_and_identities():
    for deg in (1, 2, 3, 4):
        for ncp in (deg + 1, deg + 4, deg + 8):
            rt_u = generate_uniform_knots(deg, ncp)
            gd_u = np.asarray(geomdl_kv.generate(deg, ncp, clamped=True), dtype=np.float64)
            assert np.allclose(rt_u, gd_u, atol=1e-14, rtol=0.0)
            assert is_clamped(rt_u, deg)

            rt_p = generate_periodic_knots(deg, ncp)
            assert not is_clamped(rt_p, deg)
            assert math.isclose(rt_p[deg], 0.0, abs_tol=1e-15)
            assert math.isclose(rt_p[ncp], 1.0, abs_tol=1e-15)

    # Ex. 9.1 golden knots
    params = np.array([0.0, 5.0 / 17.0, 9.0 / 17.0, 14.0 / 17.0, 1.0], dtype=np.float64)
    u_avg = average_knots(3, params)
    assert np.allclose(u_avg, [0, 0, 0, 0, 28.0 / 51.0, 1, 1, 1, 1], atol=1e-15)

    # End-derivative knots
    u_end = average_knots_with_end_ders(3, params)
    assert len(u_end) == (len(params) + 2) + 3 + 1
    assert is_clamped(u_end, 3)

    # Approx knots (Eq. 9.68-9.69) + Greville linear precision
    rng = np.random.default_rng(7)
    p_rand = np.sort(np.concatenate([[0.0], rng.uniform(0.01, 0.99, 18), [1.0]]))
    kv_approx = approx_knots(3, 8, p_rand)
    assert is_clamped(kv_approx, 3)
    xi = greville_abscissae(3, kv_approx)
    for u in np.linspace(0.0, 1.0, 30):
        sp = find_span(7, 3, float(u), kv_approx)
        bf = basis_funs(sp, float(u), 3, kv_approx)
        assert math.isclose(float(np.dot(bf, xi[sp - 3 : sp + 1])), float(u), abs_tol=1e-14)

    # Multiplicity & merge_close_knots
    noisy = np.array([0.0, 0.0, 0.0, 0.5, 0.5 + 1e-11, 1.0, 1.0, 1.0], dtype=np.float64)
    assert knot_multiplicity(noisy, 0.5) == 1
    merged = merge_close_knots(noisy, 1e-9)
    assert knot_multiplicity(merged, 0.5) == 2


def test_parameterization_and_a9_3_surface_grid():
    # Ex. 9.1 chord length
    q = np.array([[0, 0], [3, 4], [-1, 4], [-4, 0], [-4, -3]], dtype=np.float64)
    u_chord = parameterize_points(q, "chord")
    assert np.allclose(u_chord, [0.0, 5 / 17, 9 / 17, 14 / 17, 1.0], atol=1e-15)

    # Duplicate point rejection & dedup
    q_dup = np.array([[0, 0], [1, 0], [1, 0], [2, 0]], dtype=np.float64)
    with pytest.raises(ValueError, match="duplicate"):
        parameterize_points(q_dup, "chord")
    q_clean = deduplicate_consecutive_points(q_dup, tol=1e-12)
    assert q_clean.shape == (3, 2)
    assert np.allclose(parameterize_points(q_clean, "chord"), [0.0, 0.5, 1.0], atol=1e-15)

    # Closed points
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    assert np.allclose(parameterize_closed_points(sq, "chord"), [0.0, 0.25, 0.5, 0.75], atol=1e-15)

    # Non-degenerate grid parity against geomdl.fitting.compute_params_surface
    grid = np.array(
        [
            [[0, 0, 0], [1, 0, 0.2], [3, 0, 0.1], [4, 0, 0]],
            [[0, 2, 0.3], [1, 2, 0.8], [3, 2, 0.6], [4, 2, 0.2]],
            [[0, 5, 0.1], [1, 5, 0.5], [3, 5, 0.4], [4, 5, 0.0]],
        ],
        dtype=np.float64,
    )
    rt_u, rt_v = parameterize_grid(grid, "chord")
    flat_pts = grid.reshape(-1, 3).tolist()
    # oracle-ok: non-degenerate 3x4 grid
    gd_u, gd_v = geomdl_fitting.compute_params_surface(flat_pts, 3, 4)
    assert np.allclose(rt_u, gd_u, atol=1e-12, rtol=0.0)
    assert np.allclose(rt_v, gd_v, atol=1e-12, rtol=0.0)

    # Collapsed pole row (geomdl crashes with ZeroDivisionError; verify our exact hand-computed values!)
    pole_grid = np.array(
        [
            [[0, 0, 2], [0, 0, 2], [0, 0, 2], [0, 0, 2]],  # collapsed pole row
            [[0, 0, 1], [1, 0, 1], [3, 0, 1], [4, 0, 1]],
            [[0, 0, 0], [2, 0, 0], [4, 0, 0], [6, 0, 0]],
        ],
        dtype=np.float64,
    )
    pu, pv = parameterize_grid(pole_grid, "chord")
    assert np.allclose(pv, [0.0, 7.0 / 24.0, 17.0 / 24.0, 1.0], atol=1e-14, rtol=0.0)
    assert pu[0] == 0.0 and pu[2] == 1.0
