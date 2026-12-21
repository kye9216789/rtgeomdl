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
