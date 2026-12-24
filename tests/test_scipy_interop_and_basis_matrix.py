from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.interpolate import BSpline, NdBSpline
from scipy.sparse import isspmatrix_csr

import rtgeomdl as rg


def _make_bspline_curve_3d() -> rg.NurbsCurve:
    cp = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 0.5],
            [2.5, -1.0, 1.5],
            [4.0, 0.5, 2.0],
            [5.5, 1.8, 0.2],
            [7.0, 0.0, -0.5],
        ],
        dtype=np.float64,
    )
    kv = rg.generate_uniform_knots(3, len(cp))
    return rg.NurbsCurve(3, cp, kv)


def _make_rational_curve_3d() -> rg.NurbsCurve:
    c = _make_bspline_curve_3d()
    w = np.array([1.0, 0.7, 2.2, 0.9, 1.5, 1.0], dtype=np.float64)
    return rg.NurbsCurve(c.degree, c.ctrlpts, c.knots, w)


def _make_bspline_surface_3d() -> rg.NurbsSurface:
    nu, nv = 6, 5
    u = np.linspace(0.0, 4.0, nu, dtype=np.float64)
    v = np.linspace(0.0, 3.0, nv, dtype=np.float64)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    cp = np.ascontiguousarray(
        np.stack([uu, vv, np.sin(uu) * np.cos(vv) + 0.1 * uu * vv], axis=-1),
        dtype=np.float64,
    )
    return rg.NurbsSurface(
        3,
        2,
        cp,
        rg.generate_uniform_knots(3, nu),
        rg.generate_uniform_knots(2, nv),
    )


def _make_rational_surface_3d() -> rg.NurbsSurface:
    s = _make_bspline_surface_3d()
    w = np.ascontiguousarray(
        1.0 + 0.4 * np.sin(np.arange(s.num_ctrlpts_u * s.num_ctrlpts_v, dtype=np.float64)),
        dtype=np.float64,
    ).reshape(s.num_ctrlpts_u, s.num_ctrlpts_v)
    return rg.NurbsSurface(s.degree_u, s.degree_v, s.ctrlpts, s.knots_u, s.knots_v, w)


def test_curve_basis_matrix_nonrational_eval_and_ders_parity():
    curve = _make_bspline_curve_3d()
    u = np.linspace(0.0, 1.0, 41, dtype=np.float64)
    p = curve.ctrlpts

    for order in (0, 1, 2, 3, 4):
        b = rg.basis_matrix(curve, u, order=order)
        assert isspmatrix_csr(b)
        assert b.has_sorted_indices
        assert b.shape == (len(u), curve.num_ctrlpts)
        expected = curve.eval_ders_batch(u, order)[:, order, :]
        np.testing.assert_allclose(b @ p, expected, atol=1e-13, rtol=1e-13)

    b_raw = rg.knot_basis_matrix(curve.knots, curve.degree, u, order=0)
    np.testing.assert_allclose(b_raw @ p, curve.eval_batch(u), equal_nan=False, rtol=0.0, atol=1e-14)

    data, indices, indptr, shape = rg.basis_matrix(curve, u, as_csr_tuple=True)
    assert shape == (len(u), curve.num_ctrlpts)
    assert len(data) == len(u) * (curve.degree + 1)
    assert len(indices) == len(data)
    assert len(indptr) == len(u) + 1


def test_curve_basis_matrix_rational_homogeneous_and_quotient_ders():
    curve = _make_rational_curve_3d()
    u = np.linspace(0.0, 1.0, 37, dtype=np.float64)
    p = curve.ctrlpts
    w = curve.weights
    assert w is not None

    b_bs = rg.basis_matrix(curve, u, order=0, rational=False)
    homog_eval = (b_bs @ (w[:, None] * p)) / (b_bs @ w)[:, None]
    np.testing.assert_allclose(homog_eval, curve.eval_batch(u), equal_nan=False, rtol=0.0, atol=1e-14)

    for order in (0, 1, 2, 3):
        b_rat = rg.basis_matrix(curve, u, order=order, rational=True)
        assert b_rat.has_sorted_indices
        expected = curve.eval_ders_batch(u, order)[:, order, :]
        np.testing.assert_allclose(b_rat @ p, expected, atol=1e-11, rtol=1e-11)

    b_rat0 = rg.basis_matrix(curve, u, order=0, rational=True)
    np.testing.assert_allclose(np.asarray(b_rat0.sum(axis=1)).ravel(), 1.0, equal_nan=False, rtol=0.0, atol=1e-14)


def test_surface_basis_matrices_separable_and_paired_parity():
    surf_bs = _make_bspline_surface_3d()
    surf_rat = _make_rational_surface_3d()

    us = np.linspace(0.0, 1.0, 13, dtype=np.float64)
    vs = np.linspace(0.0, 1.0, 11, dtype=np.float64)

    bu, bv = rg.surface_basis_matrices(surf_bs, us, vs)
    assert isspmatrix_csr(bu) and isspmatrix_csr(bv)
    grid_bs = np.einsum("iu,uvd,jv->ijd", bu.toarray(), surf_bs.ctrlpts, bv.toarray())
    np.testing.assert_allclose(grid_bs, surf_bs.eval_grid(us, vs), equal_nan=False, rtol=0.0, atol=1e-13)

    bu_r, bv_r = rg.surface_basis_matrices(surf_rat, us, vs)
    w = surf_rat.weights
    assert w is not None
    pw = surf_rat.ctrlpts * w[:, :, None]
    num = np.einsum("iu,uvd,jv->ijd", bu_r.toarray(), pw, bv_r.toarray())
    den = np.einsum("iu,uv,jv->ij", bu_r.toarray(), w, bv_r.toarray())
    np.testing.assert_allclose(num / den[:, :, None], surf_rat.eval_grid(us, vs), equal_nan=False, rtol=0.0, atol=1e-13)

    u_pair = np.linspace(0.05, 0.95, 25, dtype=np.float64)
    v_pair = np.linspace(0.95, 0.05, 25, dtype=np.float64)
    p_flat_bs = surf_bs.ctrlpts.reshape(-1, surf_bs.dim)
    p_flat_rat = surf_rat.ctrlpts.reshape(-1, surf_rat.dim)

    for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1), (2, 0)):
        order = du + dv
        b_bs = rg.surface_basis_matrix(surf_bs, u_pair, v_pair, deriv_u=du, deriv_v=dv)
        expected_bs = surf_bs.eval_ders_batch(u_pair, v_pair, order)[:, du, dv, :]
        np.testing.assert_allclose(b_bs @ p_flat_bs, expected_bs, atol=1e-12, rtol=1e-12)

        b_rat = rg.surface_basis_matrix(
            surf_rat, u_pair, v_pair, deriv_u=du, deriv_v=dv, rational=True
        )
        expected_rat = surf_rat.eval_ders_batch(u_pair, v_pair, order)[:, du, dv, :]
        np.testing.assert_allclose(b_rat @ p_flat_rat, expected_rat, atol=1e-11, rtol=1e-11)


def test_scipy_bspline_and_ndbspline_roundtrip_parity():
    curve_3d = _make_bspline_curve_3d()
    bs_3d = rg.to_scipy_bspline(curve_3d)
    assert isinstance(bs_3d, BSpline)
    u = np.linspace(0.0, 1.0, 50, dtype=np.float64)
    np.testing.assert_allclose(bs_3d(u), curve_3d.eval_batch(u), equal_nan=False, rtol=0.0, atol=1e-13)
    back_3d = rg.from_scipy_bspline(bs_3d)
    np.testing.assert_allclose(back_3d.eval_batch(u), curve_3d.eval_batch(u), equal_nan=False, rtol=0.0, atol=1e-14)

    bs_1d = BSpline(curve_3d.knots, curve_3d.ctrlpts[:, 0], curve_3d.degree, extrapolate=False)
    c_1d = rg.from_scipy_bspline(bs_1d)
    assert c_1d.dim == 1
    np.testing.assert_allclose(c_1d.eval_batch(u)[:, 0], bs_1d(u), equal_nan=False, rtol=0.0, atol=1e-14)
    bs_1d_back = rg.to_scipy_bspline(c_1d)
    assert bs_1d_back.c.ndim == 1
    np.testing.assert_allclose(bs_1d_back(u), bs_1d(u), equal_nan=False, rtol=0.0, atol=1e-14)

    with pytest.raises(rg.UnsupportedRationalError):
        rg.to_scipy_bspline(_make_rational_curve_3d())

    surf_3d = _make_bspline_surface_3d()
    nd_3d = rg.to_scipy_ndbspline(surf_3d)
    assert isinstance(nd_3d, NdBSpline)
    us = np.linspace(0.0, 1.0, 9, dtype=np.float64)
    vs = np.linspace(0.0, 1.0, 7, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    xi = np.stack([uu, vv], axis=-1)
    np.testing.assert_allclose(nd_3d(xi), surf_3d.eval_grid(us, vs), equal_nan=False, rtol=0.0, atol=1e-13)
    back_surf = rg.from_scipy_ndbspline(nd_3d)
    np.testing.assert_allclose(back_surf.eval_grid(us, vs), surf_3d.eval_grid(us, vs), equal_nan=False, rtol=0.0, atol=1e-14)

    nd_1d = NdBSpline(
        (surf_3d.knots_u, surf_3d.knots_v),
        surf_3d.ctrlpts[:, :, 2],
        (surf_3d.degree_u, surf_3d.degree_v),
        extrapolate=False,
    )
    surf_1d = rg.from_scipy_ndbspline(nd_1d)
    assert surf_1d.dim == 1
    np.testing.assert_allclose(surf_1d.eval_grid(us, vs)[:, :, 0], nd_1d(xi), equal_nan=False, rtol=0.0, atol=1e-13)
    nd_1d_back = rg.to_scipy_ndbspline(surf_1d)
    assert nd_1d_back.c.ndim == 2
    np.testing.assert_allclose(nd_1d_back(xi), nd_1d(xi), equal_nan=False, rtol=0.0, atol=1e-13)

    with pytest.raises(rg.UnsupportedRationalError):
        rg.to_scipy_ndbspline(_make_rational_surface_3d())


def test_basis_matrix_empty_and_domain_errors():
    curve = _make_rational_curve_3d()
    empty_u = np.array([], dtype=np.float64)
    b = rg.basis_matrix(curve, empty_u, rational=True)
    assert b.shape == (0, curve.num_ctrlpts)
    assert b.nnz == 0

    with pytest.raises(rg.DomainError):
        rg.basis_matrix(curve, np.array([-0.1], dtype=np.float64))

    with pytest.raises(rg.DomainError):
        rg.basis_matrix(curve, np.array([1.5], dtype=np.float64), order=5)

    circle = rg.make_nurbs_circle(
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        2.0,
        0.0,
        math.pi,
    )
    u_c = np.linspace(0.0, 1.0, 21, dtype=np.float64)
    b_c = rg.basis_matrix(circle, u_c, order=0, rational=True)
    pts = b_c @ circle.ctrlpts
    np.testing.assert_allclose(np.linalg.norm(pts, axis=1), 2.0, equal_nan=False, rtol=0.0, atol=1e-13)
