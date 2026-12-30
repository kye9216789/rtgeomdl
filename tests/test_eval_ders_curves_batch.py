import numpy as np
import pytest
from scipy.interpolate import BSpline

import rtgeomdl


@pytest.mark.parametrize(
    ("degree", "num_ctrlpts", "batch_size", "dim", "order"),
    [
        (3, 12, 1, 3, 2),
        (3, 12, 16, 2, 3),
        (5, 32, 8, 7, 4),
        (5, 160, 64, 7, 4),
        (7, 24, 4, 7, 5),
        (3, 10, 4, 3, 6),
    ],
)
def test_eval_ders_curves_batch_matches_scipy_and_single_curve(
    degree: int, num_ctrlpts: int, batch_size: int, dim: int, order: int
) -> None:
    rng = np.random.default_rng(1000 + degree * 31 + batch_size * 7 + order)
    knots = rtgeomdl.generate_uniform_knots(degree, num_ctrlpts)
    ctrlpts = rng.standard_normal((batch_size, num_ctrlpts, dim))
    params = np.linspace(0.0, 1.0, 65)

    out = rtgeomdl.eval_ders_curves_batch(knots, degree, ctrlpts, params, order)
    assert out.shape == (batch_size, params.size, order + 1, dim)
    assert out.dtype == np.float64

    stacked_c = np.transpose(ctrlpts, (1, 0, 2)).reshape(num_ctrlpts, batch_size * dim)
    sp = BSpline(knots, stacked_c, degree)
    for k in range(order + 1):
        if k <= degree:
            ref_k = sp(params, nu=k).reshape(params.size, batch_size, dim)
            ref_k = np.transpose(ref_k, (1, 0, 2))
        else:
            ref_k = np.zeros((batch_size, params.size, dim), dtype=ctrlpts.dtype)
        got_k = out[:, :, k, :]
        denom = max(float(np.linalg.norm(ref_k)), 1e-15)
        rel_l2 = float(np.linalg.norm(got_k - ref_k) / denom)
        assert rel_l2 < 1e-14, f"order k={k} rel_l2={rel_l2}"

    for b in range(min(batch_size, 4)):
        crv = rtgeomdl.NurbsCurve(degree, ctrlpts[b], knots)
        ref = crv.eval_ders_batch(params, order)
        denom = max(float(np.linalg.norm(ref)), 1e-15)
        rel_l2 = float(np.linalg.norm(out[b] - ref) / denom)
        assert rel_l2 < 1e-15, f"curve b={b} rel_l2={rel_l2}"
        np.testing.assert_array_equal(out[b, 0, 0], ctrlpts[b, 0])
        np.testing.assert_array_equal(out[b, -1, 0], ctrlpts[b, -1])


@pytest.mark.parametrize("weights_mode", ["shared", "per_curve"])
def test_eval_ders_curves_batch_rational_parity(weights_mode: str) -> None:
    rng = np.random.default_rng(42)
    degree = 3
    num_ctrlpts = 14
    batch_size = 6
    dim = 4
    order = 5
    knots = rtgeomdl.generate_uniform_knots(degree, num_ctrlpts)
    ctrlpts = rng.standard_normal((batch_size, num_ctrlpts, dim))
    params = np.concatenate([np.linspace(0.0, 1.0, 33), np.array([0.73, 0.19, 0.5])])
    if weights_mode == "shared":
        weights = rng.uniform(0.3, 3.0, size=(num_ctrlpts,))
    else:
        weights = rng.uniform(0.3, 3.0, size=(batch_size, num_ctrlpts))

    out = rtgeomdl.eval_ders_curves_batch(
        knots, degree, ctrlpts, params, order, weights=weights
    )
    assert out.shape == (batch_size, params.size, order + 1, dim)
    for b in range(batch_size):
        w_b = weights if weights_mode == "shared" else weights[b]
        crv = rtgeomdl.NurbsCurve(degree, ctrlpts[b], knots, w_b)
        ref = crv.eval_ders_batch(params, order)
        np.testing.assert_allclose(out[b], ref, rtol=1e-12, atol=1e-12)


def test_eval_ders_curves_batch_one_sided_at_cminus1_knot() -> None:
    knots = np.array([0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0])
    ctrlpts = np.array(
        [
            [[0.0, 0.0], [1.0, 2.0], [2.0, 0.0], [5.0, 5.0], [6.0, 7.0], [7.0, 5.0]],
            [[1.0, -1.0], [2.0, 0.0], [3.0, -1.0], [8.0, 2.0], [9.0, 4.0], [10.0, 2.0]],
        ],
        dtype=np.float64,
    )
    params = np.array([0.0, 0.5, 1.0])
    for side in ("left", "right"):
        out = rtgeomdl.eval_ders_curves_batch(knots, 2, ctrlpts, params, 2, side=side)
        assert out.shape == (2, params.size, 3, 2)
        # Quadratic Bézier endpoint derivatives on spans of width 1/2.
        segment = ctrlpts[:, :3] if side == "left" else ctrlpts[:, 3:]
        endpoint = segment[:, -1] if side == "left" else segment[:, 0]
        edge = segment[:, -1] - segment[:, -2] if side == "left" else segment[:, 1] - segment[:, 0]
        second = 8.0 * (segment[:, 2] - 2.0 * segment[:, 1] + segment[:, 0])
        np.testing.assert_array_equal(out[:, 1], np.stack([endpoint, 4.0 * edge, second], axis=1))
        for b in range(2):
            crv = rtgeomdl.NurbsCurve(2, ctrlpts[b], knots)
            ref = crv.eval_ders_batch(params, 2, side=side)
            np.testing.assert_allclose(out[b], ref, rtol=1e-14, atol=1e-14)


def test_eval_ders_curves_batch_out_buffer_and_validation() -> None:
    knots = rtgeomdl.generate_uniform_knots(3, 8)
    ctrlpts = np.arange(3 * 8 * 4, dtype=np.float64).reshape(3, 8, 4)
    params = np.linspace(0.0, 1.0, 11)
    out_buf = np.empty((3, 11, 3, 4), dtype=np.float64)
    returned = rtgeomdl.eval_ders_curves_batch(
        knots, 3, ctrlpts, params, 2, out=out_buf
    )
    assert returned is out_buf
    ref = rtgeomdl.eval_ders_curves_batch(knots, 3, ctrlpts, params, 2)
    np.testing.assert_array_equal(out_buf, ref)

    alias_cp = out_buf[:, :8, 0, :]
    with pytest.raises(ValueError, match="alias|C-contiguous"):
        rtgeomdl.eval_ders_curves_batch(knots, 3, alias_cp, params, 2, out=out_buf)

    flat_buf = np.zeros(3 * 11 * 3 * 4, dtype=np.float64)
    cp_view = flat_buf[: 3 * 8 * 4].reshape(3, 8, 4)
    out_view = flat_buf.reshape(3, 11, 3, 4)
    with pytest.raises(ValueError, match="alias"):
        rtgeomdl.eval_ders_curves_batch(knots, 3, cp_view, params, 2, out=out_view)

    f_ctrlpts = np.asfortranarray(ctrlpts)
    with pytest.raises(ValueError, match="C-contiguous"):
        rtgeomdl.eval_ders_curves_batch(knots, 3, f_ctrlpts, params, 2)

    empty_b = rtgeomdl.eval_ders_curves_batch(
        knots, 3, np.empty((0, 8, 4), dtype=np.float64), params, 2
    )
    assert empty_b.shape == (0, 11, 3, 4)
    empty_b_w2d = rtgeomdl.eval_ders_curves_batch(
        knots,
        3,
        np.empty((0, 8, 4), dtype=np.float64),
        params,
        2,
        weights=np.empty((0, 8), dtype=np.float64),
    )
    assert empty_b_w2d.shape == (0, 11, 3, 4)
    with pytest.raises(rtgeomdl.DomainError):
        rtgeomdl.eval_ders_curves_batch(
            knots, 3, np.empty((0, 8, 4), dtype=np.float64), np.array([1.5]), 2
        )
    with pytest.raises(rtgeomdl.NurbsError):
        rtgeomdl.eval_ders_curves_batch(
            knots,
            3,
            np.empty((0, 8, 4), dtype=np.float64),
            params,
            2,
            weights=np.array([-1.0] * 8),
        )
    with pytest.raises(ValueError):
        rtgeomdl.eval_ders_curves_batch(
            knots,
            3,
            ctrlpts,
            params,
            2,
            weights=np.ones((2, 8), dtype=np.float64),
        )


def test_eval_ders_curves_batch_extreme_scales_and_weights() -> None:
    h = 1e-160
    knots = np.array([0.0, 0.0, 0.0, 0.0, h, h, h, h])
    ctrlpts = np.array(
        [
            [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
            [[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0]],
        ],
        dtype=np.float64,
    )
    out = rtgeomdl.eval_ders_curves_batch(knots, 3, ctrlpts, np.array([0.5 * h]), 2)
    np.testing.assert_array_equal(out[0, 0], [[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    np.testing.assert_allclose(out[1, 0, 0], [1.5, 3.0], rtol=1e-14)
    np.testing.assert_allclose(out[1, 0, 1], [3.0 / h, 6.0 / h], rtol=1e-14)

    knots_rat = np.array([0.0, 0.0, 0.5, 1.0, 1.0])
    cp_rat = np.array([[[0.0, 0.0], [1.0, 2.0], [3.0, 0.0]]], dtype=np.float64)
    w_extreme = np.array([[1e200, 1e-200, 1e200]], dtype=np.float64)
    out0 = rtgeomdl.eval_ders_curves_batch(
        knots_rat, 1, cp_rat, np.array([0.5]), 0, weights=w_extreme
    )
    np.testing.assert_array_equal(out0[0, 0, 0], [1.0, 2.0])

    w_sub = np.full((2, 4), np.nextafter(0.0, 1.0), dtype=np.float64)
    knots_u = rtgeomdl.generate_uniform_knots(3, 4)
    out_sub = rtgeomdl.eval_ders_curves_batch(
        knots_u, 3, ctrlpts, np.array([0.25, 0.75]), 2, weights=w_sub
    )
    ref_nonrat = rtgeomdl.eval_ders_curves_batch(
        knots_u, 3, ctrlpts, np.array([0.25, 0.75]), 2
    )
    np.testing.assert_allclose(out_sub, ref_nonrat, rtol=1e-13, atol=1e-13)


def test_eval_ders_curves_batch_round1_adversarial_regressions() -> None:
    knots2 = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    cp_const = np.array([[[1.3, 2.7], [1.3, 2.7], [1.3, 2.7]]], dtype=np.float64)
    w_const = np.array([[1.0, 1.1e200, 3.7e200]], dtype=np.float64)
    out_const = rtgeomdl.eval_ders_curves_batch(
        knots2, 2, cp_const, np.array([0.0]), 4, weights=w_const
    )
    np.testing.assert_array_equal(
        out_const[0, 0],
        [[1.3, 2.7], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
    )
    single_const = rtgeomdl.NurbsCurve(2, cp_const[0], knots2, w_const[0]).eval_ders(0.0, 4)
    np.testing.assert_array_equal(single_const, out_const[0, 0])

    cp_nonconst = np.array([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]], dtype=np.float64)
    w_ovf = np.array([[1.0, 1e200, 3e200]], dtype=np.float64)
    with pytest.raises(rtgeomdl.NurbsError):
        rtgeomdl.eval_ders_curves_batch(
            knots2, 2, cp_nonconst, np.array([0.0]), 3, weights=w_ovf
        )
    with pytest.raises(rtgeomdl.NurbsError):
        rtgeomdl.NurbsCurve(2, cp_nonconst[0], knots2, w_ovf[0]).eval_ders(0.0, 3)

    knots_p1 = np.array([0.0, 0.0, 0.5, 1.0, 1.0], dtype=np.float64)
    cp_p1 = np.array([[[0.0, 0.0], [1.0, 2.0], [3.0, 0.0]]], dtype=np.float64)
    w_p1 = np.array([[1.0, 1e300, 1.0]], dtype=np.float64)
    with pytest.raises(rtgeomdl.NurbsError):
        rtgeomdl.eval_ders_curves_batch(
            knots_p1, 1, cp_p1, np.array([0.0, 1.0]), 2, weights=w_p1
        )

    knots3 = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    cp_1e300 = np.full((1, 4, 2), 1e300, dtype=np.float64)
    out_w1e10 = rtgeomdl.eval_ders_curves_batch(
        knots3, 3, cp_1e300, np.array([0.5]), 2, weights=np.full((1, 4), 1e10)
    )
    np.testing.assert_array_equal(out_w1e10[0, 0, 0], [1e300, 1e300])
    np.testing.assert_array_equal(out_w1e10[0, 0, 1:], [[0.0, 0.0], [0.0, 0.0]])

    out_var = rtgeomdl.eval_ders_curves_batch(
        knots3,
        3,
        cp_1e300,
        np.array([0.5]),
        2,
        weights=np.array([[1.0, 2.5, 0.7, 1.3]]),
    )
    np.testing.assert_array_equal(out_var[0, 0, 0], [1e300, 1e300])
    np.testing.assert_array_equal(out_var[0, 0, 1:], [[0.0, 0.0], [0.0, 0.0]])

    for h in (1e-20, 1e-25, 1e-29, 1e-30, 1e-31):
        kh = np.array([0.0, 0.0, 0.0, 0.0, h, h, h, h], dtype=np.float64)
        cp_c = np.full((1, 4, 2), 3.0, dtype=np.float64)
        cp_l = np.array([[[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0]]], dtype=np.float64)
        uh = np.array([0.37 * h], dtype=np.float64)
        out_c = rtgeomdl.eval_ders_curves_batch(kh, 3, cp_c, uh, 3)
        np.testing.assert_array_equal(out_c[0, 0, 1:], np.zeros((3, 2)))
        out_l = rtgeomdl.eval_ders_curves_batch(kh, 3, cp_l, uh, 3)
        ref_l = rtgeomdl.NurbsCurve(3, cp_l[0], kh).eval_ders(float(uh[0]), 3)
        np.testing.assert_allclose(out_l[0, 0], ref_l, rtol=1e-14, atol=1e-14 / (h**3))
        assert abs(float(out_l[0, 0, 3, 0])) <= 1e-14 * (6.0 / (h**3))
        assert abs(float(out_l[0, 0, 3, 1])) <= 1e-14 * (12.0 / (h**3))

    rng = np.random.default_rng(999)
    ku = rtgeomdl.generate_uniform_knots(3, 8)
    cp0 = rng.standard_normal((1, 8, 3))
    cp_huge = np.full((1, 8, 3), 2e150, dtype=np.float64)
    u64 = np.linspace(0.0, 1.0, 64)
    alone = rtgeomdl.eval_ders_curves_batch(ku, 3, cp0, u64, 3)
    paired = rtgeomdl.eval_ders_curves_batch(
        ku, 3, np.concatenate([cp0, cp_huge], axis=0), u64, 3
    )
    np.testing.assert_array_equal(alone[0], paired[0])

    cp_big = np.zeros((100_000, 4, 1), dtype=np.float64)
    w2_bad = np.ones((100_000, 4), dtype=np.float64)
    w2_bad[0, 0] = -1.0
    u_big = np.linspace(0.0, 1.0, 100_000)
    with pytest.raises(rtgeomdl.NurbsError, match="strictly positive"):
        rtgeomdl.eval_ders_curves_batch(knots3, 3, cp_big, u_big, 1024, weights=w2_bad)

    cp_nan = np.zeros((100_000, 4, 1), dtype=np.float64)
    cp_nan[0, 0, 0] = np.nan
    with pytest.raises(rtgeomdl.NurbsError, match="non-finite"):
        rtgeomdl.eval_ders_curves_batch(knots3, 3, cp_nan, u_big, 1024)

    deg32, h32 = 32, 1e-10
    k32 = np.concatenate([np.zeros(deg32 + 1), np.full(deg32 + 1, h32)])
    cp32 = np.zeros((1, deg32 + 1, 2), dtype=np.float64)
    cp32[0, :, 0] = np.linspace(0.0, 1e-300, deg32 + 1)
    single32 = rtgeomdl.NurbsCurve(deg32, cp32[0], k32).eval_ders(0.5 * h32, 32)
    batch32 = rtgeomdl.eval_ders_curves_batch(k32, deg32, cp32, np.array([0.5 * h32]), 32)
    assert np.all(np.isfinite(single32))
    assert np.all(np.isfinite(batch32))
    np.testing.assert_allclose(batch32[0, 0], single32, rtol=1e-12, atol=1e-300)


@pytest.mark.parametrize("scale", [1e20, 1e200])
@pytest.mark.parametrize("rescale_weights", [False, True])
def test_rational_ders_dominant_last_control(scale, rescale_weights):
    knots = np.array([0.0, 0.0, 1.0, 1.0])
    cp = np.array([[scale, 1.0], [1.0, 1.0]])
    w = np.array([1.0, scale])
    if rescale_weights:
        w /= scale
    u = np.array([0.5, np.nextafter(1.0, 0.0), 1.0])
    # C = 1 + (1-u)(1-1/s)/(u+(1-u)/s). Differentiate the
    # quotient in this scaled form so the reference never squares s.
    q = u + (1 - u) / scale
    a = 1 - 1 / scale
    ref = np.column_stack([1 + (1 - u) * a / q, -a / q**2, 2 * a * a / q**3])
    curve = rtgeomdl.NurbsCurve(1, cp, knots, w)
    for weights in (w, np.stack([w, w])):
        result = rtgeomdl.eval_ders_curves_batch(
            knots, 1, np.stack([cp, cp]), u, 2, weights=weights
        )
        np.testing.assert_allclose(result[:, :, :, 0], np.stack([ref, ref]), rtol=2e-14)
        np.testing.assert_array_equal(result[:, :, 1:, 1], 0.0)
    single = np.stack([curve.eval_ders(float(x), 2) for x in u])
    np.testing.assert_allclose(single[:, :, 0], ref, rtol=2e-14)


@pytest.mark.parametrize("dim", [2, 3, 7])
@pytest.mark.parametrize("scale", [1e20, 1e200])
def test_cubic_endpoint_derivatives_ignore_inactive_control(dim, scale):
    cp = np.repeat(np.array([[[scale], [1.0], [2.0], [3.0]]]), dim, axis=2)
    knots = np.repeat([0.0, 1.0], 4)
    u = np.array([1.0, np.nextafter(1.0, 0.0)])
    # C(u) = 3u + s(1-u)^3. The leading control has zero first
    # and second derivative coefficients at the clamped right end.
    t = 1 - u
    ref = np.column_stack([3 * u + scale * t**3, 3 - 3 * scale * t**2, 6 * scale * t])
    for w in (None, np.ones(4)):
        got = rtgeomdl.eval_ders_curves_batch(knots, 3, cp, u, 2, weights=w)
        np.testing.assert_allclose(
            got[0], np.repeat(ref[:, :, None], dim, axis=2), rtol=2e-14, atol=1e-14
        )


@pytest.mark.parametrize("width", [1.0, 1e-100])
def test_rational_derivative_keeps_representable_weighted_products(width):
    knots = np.array([0.0, 0.0, width, width])
    cp = np.array([[1e200, 0.0], [0.0, 1.0]])
    w = np.array([1e-200, 1e200])
    u = np.array([0.5 * width])
    # The weight ratio is 1e-400. Both the x numerator and its
    # physical derivatives are normal, as is y'' on the short span.
    expected = np.array(
        [
            [1e-200, 1.0],
            [-4e-200 / width, 4e-300 if width < 1 else 0.0],
            [16e-200 / width / width, -16e-200 if width < 1 else 0.0],
        ]
    )
    result = rtgeomdl.eval_ders_curves_batch(knots, 1, cp[None], u, 2, weights=w)
    single = rtgeomdl.NurbsCurve(1, cp, knots, w).eval_ders(u[0], 2)
    for got in [result[0, 0], single]:
        np.testing.assert_allclose(got, expected, rtol=2e-14, atol=0.0)


@pytest.mark.parametrize("reverse", [False, True])
def test_derivative_recovers_underflowed_coordinate_product(reverse):
    h = 1e-100
    cp = np.array([[1e-100, 0.0], [0.0, 1.0]])
    w = np.array([1e-250, 1.0])
    if reverse:
        cp, w = cp[::-1].copy(), w[::-1].copy()
    # x itself rounds to zero, but both physical derivatives are normal.
    got = rtgeomdl.eval_ders_curves_batch(
        np.repeat([0.0, h], 2), 1, cp[None], np.array([h / 2]), 2, weights=w
    )
    ref = [0.0, 4e-250 if reverse else -4e-250, 1.6e-149]
    np.testing.assert_allclose(got[0, 0, :, 0], ref, rtol=2e-14, atol=0.0)


def _check_bezier_jet(cp, w, h, u, expected):
    p = len(cp) - 1
    knots = np.repeat([0.0, h], p + 1)
    cp = np.array(cp, dtype=float)[:, None].copy()
    w = None if w is None else np.array(w, dtype=float)
    order = len(expected) - 1
    batch = rtgeomdl.eval_ders_curves_batch(
        knots, p, cp[None], np.array([u]), order, weights=w
    )
    single = rtgeomdl.NurbsCurve(p, cp, knots, w).eval_ders(u, order)
    for jet in (batch[0, 0], single):
        np.testing.assert_allclose(jet[:, 0], expected, rtol=3e-14, atol=0.0)


@pytest.mark.parametrize("h", [1.0, 1e-80])
@pytest.mark.parametrize("middle", [None, 1.0, 2.0, 1e20])
def test_tangent_excludes_stationary_dominant_control(middle, h):
    w = None if middle is None else [1, middle, 1]
    m = middle or 1.0
    # The derivative of both the middle basis and the denominator vanishes.
    _check_bezier_jet([1, 1e20, 2], w, h, h / 2, [(1.5 + m * 1e20) / (1 + m), 2 / (1 + m) / h])


@pytest.mark.parametrize("cp,w,expected", [
    ([0, 0, 1e300], None, [1e-100]),
    ([0, 0, 0, 1e300], None, [1e-300, 3e-100]),
    ([0, 0, 1e200], [1, 1, 1e300], [1e100]),
])
def test_basis_underflow_before_contraction(cp, w, expected):
    _check_bezier_jet(cp, w, 1.0, 1e-200, expected)


@pytest.mark.parametrize("h", [1.0, 1e50])
def test_endpoint_inactive_weight_overflows_ratio(h):
    _check_bezier_jet([0, 1e-300], [1e-300, 1e300], h, 0.0, [0, 1e300 / h])
    _check_bezier_jet([1e-300, 0], [1e300, 1e-300], h, h, [0, -1e300 / h])


def test_quotient_restores_physical_units_before_rounding():
    _check_bezier_jet([0, 1e-50], [1, 1e200], 1e200, 0.0, [0, 1e-50, -2e-50])
    # C(t) = 2t/(1+t), t = u/h. All orders above three round to zero.
    _check_bezier_jet([0, 1], [1, 2], 1e100, 5e99,
                      [2/3, 8e-100/9, -32e-200/27, 64e-300/27] + [0.0] * 247)


@pytest.mark.parametrize("middle", [None, 1.0, 2.0, 1e20])
def test_tangent_neighbors_of_stationary_control(middle):
    # Differentiate the rational quadratic around its symmetry axis.
    # z = 2u - 1, W = (1+m + (1-m)z²)/2.
    from decimal import Decimal as D, localcontext

    with localcontext() as ctx:
        ctx.prec = 110
        m = D(middle or 1.0)
        for u in [np.nextafter(0.5, 0.0), np.nextafter(0.5, 1.0)]:
            z = 2 * D(float(u)) - 1
            den = 1 + m + (1 - m) * z**2
            num = D("1.5") * (1 + z**2) + z + m * D("1e20") * (1 - z**2)
            dnum = 3 * z + 1 - 2 * m * D("1e20") * z
            slope = 2 * (dnum * den - num * 2 * (1 - m) * z) / den**2
            w = None if middle is None else [1, middle, 1]
            _check_bezier_jet([1, 1e20, 2], w, 1.0, u, [float(num / den), float(slope)])


def test_nearly_stationary_basis_with_zero_outer_controls():
    u = np.nextafter(0.5, 0.0)
    for w in (None, [1, 1, 1]):
        _check_bezier_jet([0, 1, 0], w, 1.0, u, [0.5, 2 * (1 - 2 * u)])
    _check_bezier_jet([0, 1, 0], [1, 2, 1], 1.0, u, [2 / 3, 16 * (1 - 2 * u) / 9])


@pytest.mark.parametrize("weights", [None, [1.0] * 6])
def test_polynomial_products_restore_physical_units(weights):
    # C(u) = 1e-270 (u / 1e-100)^5. C and C' round to zero.
    _check_bezier_jet([0] * 5 + [1e-270], weights, 1e-100, 1e-160,
                      [0, 0, 2e-249, 6e-89, 1.2e72])
