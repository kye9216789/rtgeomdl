import math

import numpy as np
import pytest
from geomdl import BSpline as GeomdlBSpline
from geomdl import NURBS as GeomdlNURBS
from geomdl import helpers as geomdl_helpers
from scipy.interpolate import BSpline as ScipyBSpline

import rtgeomdl
from rtgeomdl import NurbsCurve, basis_funs, find_span


def _build_geomdl_nurbs(
    degree: int,
    ctrlpts: np.ndarray,
    knots: np.ndarray,
    weights: np.ndarray | None = None,
):
    if weights is None:
        crv = GeomdlBSpline.Curve()
        crv.degree = degree
        crv.ctrlpts = ctrlpts.tolist()
    else:
        crv = GeomdlNURBS.Curve()
        crv.degree = degree
        # Pass homogeneous coordinates (x*w, y*w, ..., w) directly to avoid any ambiguity.
        ctrlptsw = np.column_stack([ctrlpts * weights[:, None], weights])
        crv.ctrlptsw = ctrlptsw.tolist()
    crv.knotvector = knots.tolist()
    return crv


def test_2d_rational_quarter_circle_matches_geomdl():
    ctrlpts = np.array(
        [
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=np.float64,
    )
    weights = np.array([1.0, math.sqrt(2.0) / 2.0, 1.0], dtype=np.float64)
    knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)

    rt_crv = NurbsCurve(degree=2, ctrlpts=ctrlpts, knots=knots, weights=weights)
    gd_crv = _build_geomdl_nurbs(2, ctrlpts, knots, weights)

    u = np.linspace(0.0, 1.0, 1024, dtype=np.float64)
    rt_pts = rt_crv.eval_batch(u)
    gd_pts = np.asarray(gd_crv.evaluate_list(u.tolist()), dtype=np.float64)

    assert rt_pts.shape == (1024, 2)
    assert rt_pts.dtype == np.float64
    assert rt_pts.flags["C_CONTIGUOUS"]
    assert np.allclose(rt_pts, gd_pts, atol=1e-12, rtol=0.0)

    # Exact unit circle geometry check
    radii = np.linalg.norm(rt_pts, axis=1)
    assert np.allclose(radii, 1.0, atol=1e-12, rtol=0.0)


def test_2d_rational_full_circle_matches_geomdl():
    w = math.sqrt(2.0) / 2.0
    ctrlpts = np.array(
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

    rt_crv = NurbsCurve(degree=2, ctrlpts=ctrlpts, knots=knots, weights=weights)
    gd_crv = _build_geomdl_nurbs(2, ctrlpts, knots, weights)

    # Large batch (>512) exercises Rayon parallel evaluation
    u = np.linspace(0.0, 1.0, 2048, dtype=np.float64)
    rt_pts = rt_crv.eval_batch(u)
    gd_pts = np.asarray(gd_crv.evaluate_list(u.tolist()), dtype=np.float64)

    assert rt_pts.shape == (2048, 2)
    assert np.allclose(rt_pts, gd_pts, atol=1e-12, rtol=0.0)
    assert np.allclose(np.linalg.norm(rt_pts, axis=1), 1.0, atol=1e-12, rtol=0.0)


def test_3d_rational_nurbs_arc_and_cubic_matches_geomdl():
    # 3D rational quadratic semi-circular arc with rising Z
    w = math.sqrt(2.0) / 2.0
    ctrlpts = np.array(
        [
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.5],
            [0.0, 2.0, 1.0],
            [-2.0, 2.0, 1.5],
            [-2.0, 0.0, 2.0],
        ],
        dtype=np.float64,
    )
    weights = np.array([1.0, w, 1.0, w, 1.0], dtype=np.float64)
    knots = np.array([0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)

    rt_crv = NurbsCurve(degree=2, ctrlpts=ctrlpts, knots=knots, weights=weights)
    gd_crv = _build_geomdl_nurbs(2, ctrlpts, knots, weights)

    u = np.linspace(0.0, 1.0, 1500, dtype=np.float64)
    rt_pts = rt_crv.eval_batch(u)
    gd_pts = np.asarray(gd_crv.evaluate_list(u.tolist()), dtype=np.float64)

    assert rt_pts.shape == (1500, 3)
    assert np.allclose(rt_pts, gd_pts, atol=1e-12, rtol=0.0)
    # XY projection lies on circle of radius 2
    assert np.allclose(np.hypot(rt_pts[:, 0], rt_pts[:, 1]), 2.0, atol=1e-12, rtol=0.0)

    # 3D degree-3 non-uniform rational curve
    ctrlpts_c3 = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 2.5, 0.5],
            [2.5, 1.0, 2.0],
            [4.0, -1.0, 1.5],
            [5.5, 2.0, 3.0],
            [7.0, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    weights_c3 = np.array([1.0, 0.5, 2.5, 0.8, 1.7, 1.0], dtype=np.float64)
    knots_c3 = np.array(
        [0.0, 0.0, 0.0, 0.0, 0.3, 0.75, 1.0, 1.0, 1.0, 1.0],
        dtype=np.float64,
    )

    rt_c3 = NurbsCurve(degree=3, ctrlpts=ctrlpts_c3, knots=knots_c3, weights=weights_c3)
    gd_c3 = _build_geomdl_nurbs(3, ctrlpts_c3, knots_c3, weights_c3)

    rt_pts_c3 = rt_c3.eval_batch(u)
    gd_pts_c3 = np.asarray(gd_c3.evaluate_list(u.tolist()), dtype=np.float64)
    assert np.allclose(rt_pts_c3, gd_pts_c3, atol=1e-9, rtol=0.0)


def test_3d_non_rational_cubic_matches_geomdl_and_scipy():
    ctrlpts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 2.0, -1.0],
            [2.0, -1.0, 1.0],
            [3.0, 3.0, 2.0],
            [4.0, 0.0, 0.5],
            [5.0, 1.5, -0.5],
        ],
        dtype=np.float64,
    )
    knots = np.array([0.0, 0.0, 0.0, 0.0, 0.35, 0.7, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)

    rt_crv = NurbsCurve(degree=3, ctrlpts=ctrlpts, knots=knots)
    gd_crv = _build_geomdl_nurbs(3, ctrlpts, knots, weights=None)
    sp_crv = ScipyBSpline(knots, ctrlpts, 3)

    assert not rt_crv.is_rational
    assert rt_crv.weights is None

    u = np.linspace(0.0, 1.0, 1000, dtype=np.float64)
    rt_pts = rt_crv.eval_batch(u)
    gd_pts = np.asarray(gd_crv.evaluate_list(u.tolist()), dtype=np.float64)
    sp_pts = sp_crv(u)

    assert np.allclose(rt_pts, gd_pts, atol=1e-12, rtol=0.0)
    assert np.allclose(rt_pts, sp_pts, atol=1e-9, rtol=0.0)


def test_single_eval_empty_batch_and_properties():
    ctrlpts = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]], dtype=np.float64)
    knots = np.array([2.0, 2.0, 2.0, 5.0, 5.0, 5.0], dtype=np.float64)
    crv = NurbsCurve(degree=2, ctrlpts=ctrlpts, knots=knots)

    assert crv.degree == 2
    assert crv.dim == 2
    assert crv.num_ctrlpts == 3
    assert crv.domain == (2.0, 5.0)
    assert np.array_equal(crv.ctrlpts, ctrlpts)
    assert np.array_equal(crv.knots, knots)
    assert isinstance(rtgeomdl.__version__, str) and len(rtgeomdl.__version__) > 0
    assert crv.is_clamped

    u = np.array([2.0, 3.5, 5.0], dtype=np.float64)
    batch = crv.eval_batch(u)
    for i, ui in enumerate(u):
        assert np.allclose(crv.eval(float(ui)), batch[i], atol=1e-15, rtol=0.0)

    empty = crv.eval_batch(np.array([], dtype=np.float64))
    assert empty.shape == (0, 2)


def test_find_span_and_basis_funs():
    knots = np.array([0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0], dtype=np.float64)
    span = find_span(7, 2, 2.5, knots)
    assert span == 4

    basis = basis_funs(span, 2.5, 2, knots)
    assert np.allclose(basis, np.array([0.125, 0.75, 0.125]), atol=1e-14, rtol=0.0)
    assert math.isclose(float(np.sum(basis)), 1.0, abs_tol=1e-14)


def test_validation_and_non_contiguous_errors():
    ctrlpts = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]], dtype=np.float64)
    knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    crv = NurbsCurve(degree=2, ctrlpts=ctrlpts, knots=knots)

    with pytest.raises(ValueError, match="outside the valid domain"):
        crv.eval(1.5)

    with pytest.raises(ValueError, match="outside the valid domain"):
        crv.eval_batch(np.array([0.0, 0.5, -0.1], dtype=np.float64))

    with pytest.raises(ValueError, match="C-contiguous"):
        non_contig = np.linspace(0.0, 1.0, 10, dtype=np.float64)[::2]
        crv.eval_batch(non_contig)

    with pytest.raises(ValueError, match="strictly positive"):
        NurbsCurve(
            degree=2,
            ctrlpts=ctrlpts,
            knots=knots,
            weights=np.array([1.0, -0.5, 1.0], dtype=np.float64),
        )


def test_find_span_exhaustive_random_parity_with_geomdl():
    rng = np.random.default_rng(2026)

    for degree in range(1, 6):
        for _ in range(15):
            # Build random clamped knot vector on arbitrary non-[0, 1] domain
            a = float(rng.uniform(-5.0, 2.0))
            b = a + float(rng.uniform(0.5, 10.0))
            n_distinct = int(rng.integers(0, 6))
            interior = []
            if n_distinct > 0:
                distinct_vals = np.sort(rng.uniform(a + 1e-3, b - 1e-3, size=n_distinct))
                for v in distinct_vals:
                    mult = int(rng.integers(1, degree + 1))
                    interior.extend([float(v)] * mult)

            kv_list = [a] * (degree + 1) + interior + [b] * (degree + 1)
            kv = np.array(kv_list, dtype=np.float64)
            num_ctrlpts = len(kv_list) - degree - 1
            n = num_ctrlpts - 1

            # Test every unique knot value AND every non-empty span midpoint
            unique_vals = sorted(set(kv_list))
            test_u = list(unique_vals)
            for left_k, right_k in zip(unique_vals[:-1], unique_vals[1:]):
                test_u.append(0.5 * (left_k + right_k))

            for u in test_u:
                rt_span = find_span(n, degree, u, kv)
                gd_span = geomdl_helpers.find_span_linear(degree, kv_list, num_ctrlpts, u)
                assert rt_span == gd_span, (
                    f"span mismatch for p={degree}, n={n}, u={u}, kv={kv_list}: "
                    f"rt={rt_span} vs geomdl={gd_span}"
                )


def test_find_span_and_basis_funs_edge_cases():
    kv = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)

    for bad_u in (float("inf"), float("-inf"), float("nan"), -1e-9, 1.0 + 1e-9):
        with pytest.raises(ValueError, match="outside the valid domain"):
            find_span(2, 2, bad_u, kv)

    with pytest.raises(ValueError, match="knot vector length"):
        find_span(2, 2, 0.5, np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64))

    with pytest.raises(ValueError, match="degenerate parameter domain"):
        find_span(2, 2, 1.0, np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64))

    with pytest.raises(ValueError, match="non-decreasing"):
        find_span(4, 2, 0.5, np.array([0.0, 0.0, 0.0, 0.8, 0.2, 1.0, 1.0, 1.0], dtype=np.float64))

    # Degree p = 0 basis_funs
    kv_p0 = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    assert np.array_equal(basis_funs(0, 0.25, 0, kv_p0), np.array([1.0], dtype=np.float64))

    # C^0 multiplicity-p interior knot: exactly one basis value == 1.0 bit-exactly
    kv_c0 = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    span_c0 = find_span(6, 3, 0.5, kv_c0)
    b_c0 = basis_funs(span_c0, 0.5, 3, kv_c0)
    assert np.array_equal(b_c0, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))

    # InvalidSpan raises ValueError
    with pytest.raises(ValueError, match="invalid knot span"):
        basis_funs(1, 0.5, 2, kv)


def test_unclamped_high_degree_and_polyline_match_scipy():
    # 1. Unclamped uniform cubic B-spline vs scipy.interpolate.BSpline (native on [t_p, t_{n+1}])
    rng = np.random.default_rng(42)
    ctrlpts = rng.uniform(-3.0, 3.0, size=(8, 3)).astype(np.float64)
    knots = np.arange(len(ctrlpts) + 3 + 1, dtype=np.float64)  # [0..11], domain [3, 8]

    rt_unclamped = NurbsCurve(degree=3, ctrlpts=ctrlpts, knots=knots)
    sp_unclamped = ScipyBSpline(knots, ctrlpts, 3)

    assert rt_unclamped.domain == (3.0, 8.0)
    u = np.linspace(3.0, 8.0, 600, dtype=np.float64)
    assert np.allclose(rt_unclamped.eval_batch(u), sp_unclamped(u), atol=1e-12, rtol=0.0)

    # 2. High degree p = 17 (heap scratch path in both eval and Rayon eval_batch) vs scipy
    p = 17
    ctrlpts_hi = rng.uniform(-2.0, 2.0, size=(p + 4, 3)).astype(np.float64)
    knots_hi = np.concatenate(
        [
            np.zeros(p + 1, dtype=np.float64),
            np.array([0.25, 0.5, 0.75], dtype=np.float64),
            np.ones(p + 1, dtype=np.float64),
        ]
    )
    rt_hi = NurbsCurve(degree=p, ctrlpts=ctrlpts_hi, knots=knots_hi)
    sp_hi = ScipyBSpline(knots_hi, ctrlpts_hi, p)

    u_hi = np.linspace(0.0, 1.0, 600, dtype=np.float64)
    assert np.allclose(rt_hi.eval_batch(u_hi), sp_hi(u_hi), atol=1e-11, rtol=0.0)
    assert np.allclose(rt_hi.eval(0.42), sp_hi(0.42), atol=1e-11, rtol=0.0)

    # 3. Degree-1 polyline exact linear interpolation
    poly_pts = np.array([[0.0, 0.0], [1.0, 3.0], [4.0, 1.0]], dtype=np.float64)
    poly_kv = np.array([0.0, 0.0, 0.4, 1.0, 1.0], dtype=np.float64)
    rt_poly = NurbsCurve(degree=1, ctrlpts=poly_pts, knots=poly_kv)
    sp_poly = ScipyBSpline(poly_kv, poly_pts, 1)
    u_poly = np.linspace(0.0, 1.0, 100, dtype=np.float64)
    assert np.allclose(rt_poly.eval_batch(u_poly), sp_poly(u_poly), atol=1e-14, rtol=0.0)


def test_rational_invariants_and_extreme_weights():
    ctrlpts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 2.0, -1.0],
            [2.0, -1.0, 1.0],
            [3.0, 3.0, 2.0],
            [4.0, 0.0, 0.5],
        ],
        dtype=np.float64,
    )
    knots = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    u = np.linspace(0.0, 1.0, 600, dtype=np.float64)

    # Uniform weights == non-rational (atol=1e-15)
    nr = NurbsCurve(degree=3, ctrlpts=ctrlpts, knots=knots)
    uw = NurbsCurve(degree=3, ctrlpts=ctrlpts, knots=knots, weights=np.ones(5, dtype=np.float64))
    assert np.allclose(nr.eval_batch(u), uw.eval_batch(u), atol=1e-15, rtol=0.0)

    # Weight scale invariance: w -> c * w
    base_w = np.array([1.0, 0.5, 2.2, 0.7, 1.4], dtype=np.float64)
    c_base = NurbsCurve(degree=3, ctrlpts=ctrlpts, knots=knots, weights=base_w)
    base_pts = c_base.eval_batch(u)
    for scale in (1e-6, 4.2, 1e6):
        c_scaled = NurbsCurve(degree=3, ctrlpts=ctrlpts, knots=knots, weights=base_w * scale)
        assert np.allclose(base_pts, c_scaled.eval_batch(u), atol=1e-13, rtol=0.0)

    # Extreme weight ratio w = [1.0, 1e8, 1.0] vs geomdl & exact analytic midpoint
    ext_pts = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]], dtype=np.float64)
    ext_kv = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    ext_w = np.array([1.0, 1e8, 1.0], dtype=np.float64)
    rt_ext = NurbsCurve(degree=2, ctrlpts=ext_pts, knots=ext_kv, weights=ext_w)
    gd_ext = _build_geomdl_nurbs(2, ext_pts, ext_kv, ext_w)

    u_ext = np.linspace(0.0, 1.0, 200, dtype=np.float64)
    assert np.allclose(
        rt_ext.eval_batch(u_ext),
        np.asarray(gd_ext.evaluate_list(u_ext.tolist()), dtype=np.float64),
        atol=1e-9,
        rtol=0.0,
    )
    mid_expected = np.array(
        [(0.5 * 1e8 * 1.0 + 0.25 * 2.0) / (0.5 + 0.5 * 1e8), (0.5 * 1e8 * 2.0) / (0.5 + 0.5 * 1e8)]
    )
    assert np.allclose(rt_ext.eval(0.5), mid_expected, atol=1e-14, rtol=0.0)


def test_python_boundary_and_rayon_edge_paths():
    # 1. u_max multiplicity > p + 1 walk-left in standalone find_span
    extra_end = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    assert find_span(3, 2, 1.0, extra_end) == 2

    # 2. Constructor rejects multiplicity > p + 1
    with pytest.raises(ValueError, match="multiplicity"):
        NurbsCurve(
            degree=2,
            ctrlpts=np.zeros((4, 2), dtype=np.float64),
            knots=extra_end,
        )

    # 3. Parallel batch (>= 512) error propagation + Rayon threshold boundaries (511, 512, 513, 640)
    ctrlpts = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]], dtype=np.float64)
    knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    crv = NurbsCurve(degree=2, ctrlpts=ctrlpts, knots=knots)

    for n in (511, 512, 513, 640):
        u = np.linspace(0.0, 1.0, n, dtype=np.float64)
        batch = crv.eval_batch(u)
        assert batch.shape == (n, 2)
        for idx in (0, n // 2, n - 1):
            assert np.allclose(batch[idx], crv.eval(float(u[idx])), atol=1e-15, rtol=0.0)

    bad_u = np.linspace(0.0, 1.0, 600, dtype=np.float64)
    bad_u[420] = float("nan")
    with pytest.raises(ValueError, match="outside the valid domain"):
        crv.eval_batch(bad_u)

    # 4. dim = 1 and dim = 4 vs scipy
    for dim in (1, 4):
        pts = np.arange(5 * dim, dtype=np.float64).reshape(5, dim)
        kv = np.array([0.0, 0.0, 0.0, 0.4, 0.8, 1.0, 1.0, 1.0], dtype=np.float64)
        rt_c = NurbsCurve(degree=2, ctrlpts=pts, knots=kv)
        sp_c = ScipyBSpline(kv, pts, 2)
        u = np.linspace(0.0, 1.0, 64, dtype=np.float64)
        assert np.allclose(rt_c.eval_batch(u), sp_c(u), atol=1e-13, rtol=0.0)

    # 5. F-contiguous arrays raise ValueError; non-float64 dtypes raise TypeError (strict zero-copy contract)
    f_ctrlpts = np.asfortranarray(ctrlpts)
    with pytest.raises(ValueError, match="C-contiguous"):
        NurbsCurve(degree=2, ctrlpts=f_ctrlpts, knots=knots)

    with pytest.raises(TypeError):
        NurbsCurve(degree=2, ctrlpts=ctrlpts.astype(np.float32), knots=knots)

    with pytest.raises(TypeError):
        crv.eval_batch(np.array([0, 1], dtype=np.int64))
