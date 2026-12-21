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
        ref_k = sp(params, nu=k).reshape(params.size, batch_size, dim)
        ref_k = np.transpose(ref_k, (1, 0, 2))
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


def test_eval_ders_curves_batch_side_left_and_c0_cminus1_knots() -> None:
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
