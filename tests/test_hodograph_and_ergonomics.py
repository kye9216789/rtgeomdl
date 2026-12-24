from __future__ import annotations

import array
from collections.abc import Sequence
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

import rtgeomdl as rt


@pytest.mark.parametrize(
    "degree,knots",
    [
        (1, [0.0, 0.0, 0.5, 1.0, 1.0]),
        (2, [0.0, 0.0, 0.0, 0.3, 0.7, 1.0, 1.0, 1.0]),
        (3, [0.0, 0.0, 0.0, 0.0, 0.2, 0.45, 0.45, 0.8, 1.0, 1.0, 1.0, 1.0]),
        (5, np.pad(np.linspace(0.0, 3.0, 9), 5, "edge")),
        (3, np.linspace(0.0, 7.0, 11)),
    ],
)
def test_hodograph_matrix_parity_composition_and_formats(degree: int, knots: object) -> None:
    kv = np.ascontiguousarray(knots, dtype=np.float64)
    n_ctrl = kv.shape[0] - degree - 1
    rng = np.random.default_rng(1480 + degree * 17 + n_ctrl)
    ctrlpts = rng.standard_normal((n_ctrl, 4))
    curve = rt.NurbsCurve(degree, ctrlpts, kv)
    u_min, u_max = float(kv[degree]), float(kv[n_ctrl])
    u = np.linspace(u_min + 1e-4 * (u_max - u_min), u_max - 1e-4 * (u_max - u_min), 37)

    d0 = rt.hodograph_matrix(knots, degree, 0)
    assert d0.shape == (n_ctrl, n_ctrl)
    assert d0.dtype == np.float64
    np.testing.assert_array_equal(d0, np.eye(n_ctrl, dtype=np.float64))

    ders_ref = curve.eval_ders_batch(u, degree)
    prev_d = d0
    for order in range(1, degree + 1):
        dk = rt.hodograph_matrix(knots, degree, order)
        data, indices, indptr, shape = rt.hodograph_matrix(knots, degree, order, as_csr_tuple=True)
        csr_direct = rt.hodograph_matrix_csr(kv, degree, order)
        assert shape == (n_ctrl - order, n_ctrl)
        assert dk.shape == shape
        assert dk.flags.c_contiguous
        np.testing.assert_array_equal(data, csr_direct[0])
        np.testing.assert_array_equal(indices, csr_direct[1])
        np.testing.assert_array_equal(indptr, csr_direct[2])

        sp = rt.hodograph_matrix(knots, degree, order, sparse=True)
        np.testing.assert_array_equal(sp.toarray(), dk)
        np.testing.assert_allclose(dk.sum(axis=1), 0.0, equal_nan=False, rtol=0.0, atol=1e-11)

        step1 = rt.hodograph_matrix(kv[order - 1 : kv.shape[0] - (order - 1)], degree - order + 1, 1)
        np.testing.assert_allclose(step1 @ prev_d, dk, atol=1e-11, rtol=1e-12)
        prev_d = dk

        pk = dk @ ctrlpts
        if order < degree:
            dcurve = curve.derivative_curve(order)
            np.testing.assert_allclose(pk, dcurve.ctrlpts, atol=1e-11, rtol=1e-12)
            eval_k = dcurve.eval_batch(u)
        else:
            b0 = rt.knot_basis_matrix(kv[order : kv.shape[0] - order], 0, u)
            eval_k = b0 @ pk
        scale = float(np.max(np.abs(ders_ref[:, order, :]))) + 1.0
        np.testing.assert_allclose(eval_k, ders_ref[:, order, :], atol=1e-11 * scale, rtol=1e-11)


def test_hodograph_matrix_extremes_and_validation() -> None:
    c_jump = np.array([0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
    dj = rt.hodograph_matrix(c_jump, 2, 2)
    assert np.all(np.isfinite(dj))
    np.testing.assert_allclose(dj.sum(axis=1), 0.0, equal_nan=False, rtol=0.0, atol=1e-12)

    base = 1e6
    off = base + np.array([0.0, 0.0, 0.0, 0.0, 0.4, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    unit = np.array([0.0, 0.0, 0.0, 0.0, 0.4, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    np.testing.assert_allclose(
        rt.hodograph_matrix(off, 3, 3),
        rt.hodograph_matrix(unit, 3, 3),
        atol=1e-6,
        rtol=1e-9,
    )

    huge = np.array([-1e308, -1e308, -1e308, 1e308, 1e308, 1e308], dtype=np.float64)
    dh = rt.hodograph_matrix(huge, 2, 1)
    assert np.all(np.isfinite(dh))

    tiny = np.array([0.0, 0.0, 0.0, 1e-200, 1e-200, 1e-200], dtype=np.float64)
    with pytest.raises(rt.NurbsError):
        rt.hodograph_matrix(tiny, 2, 2)

    with pytest.raises(rt.NurbsError):
        rt.hodograph_matrix(unit, 3, 4)
    with pytest.raises(ValueError, match="non-negative"):
        rt.hodograph_matrix(unit, 3, -1)
    with pytest.raises(ValueError, match="non-negative"):
        rt.hodograph_matrix(unit, -1, 1)
    with pytest.raises(TypeError, match="integer"):
        rt.hodograph_matrix(unit, 3, True)
    with pytest.raises(TypeError, match="integer"):
        rt.hodograph_matrix(unit, True, 1)
    with pytest.raises(TypeError, match="real numeric"):
        rt.hodograph_matrix([True, False, True, True], 1, 1)
    with pytest.raises(TypeError, match="real numeric"):
        rt.hodograph_matrix([0.0 + 0j, 0.0 + 0j, 1.0 + 0j, 1.0 + 0j], 1, 1)
    with pytest.raises(ValueError, match="1D"):
        rt.hodograph_matrix([[0.0, 0.0], [1.0, 1.0]], 1, 1)
    with pytest.raises(ValueError, match="both"):
        rt.hodograph_matrix(unit, 3, 1, sparse=True, as_csr_tuple=True)


def test_nurbs_curve_and_surface_arraylike_ergonomics() -> None:
    cp_list = [[0, 0], [1, 2], [2, 1], [3, 0]]
    kv_list = [0, 0, 0, 0, 1, 1, 1, 1]
    w_list = [1, 2, 2, 1]

    c_np = rt.NurbsCurve(
        3,
        np.asarray(cp_list, dtype=np.float64),
        np.asarray(kv_list, dtype=np.float64),
        np.asarray(w_list, dtype=np.float64),
    )
    c_list = rt.NurbsCurve(3, cp_list, kv_list, w_list)
    c_tuple = rt.NurbsCurve(
        3,
        tuple(tuple(row) for row in cp_list),
        tuple(kv_list),
        array.array("d", w_list),
    )
    c_row_nd = rt.NurbsCurve(
        3,
        [np.array(row, dtype=np.float64) for row in cp_list],
        kv_list,
    )
    u = np.linspace(0.0, 1.0, 17)
    np.testing.assert_allclose(c_list.eval_batch(u), c_np.eval_batch(u), equal_nan=False, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(c_tuple.eval_batch(u), c_np.eval_batch(u), equal_nan=False, rtol=0.0, atol=1e-15)
    c_nonrat = rt.NurbsCurve(3, np.asarray(cp_list, dtype=np.float64), np.asarray(kv_list, dtype=np.float64))
    np.testing.assert_allclose(c_row_nd.eval_batch(u), c_nonrat.eval_batch(u), equal_nan=False, rtol=0.0, atol=1e-15)

    scp_list = [
        [[0, 0, 0], [0, 1, 0], [0, 2, 1]],
        [[1, 0, 0], [1, 1, 1], [1, 2, 0]],
        [[2, 0, 1], [2, 1, 0], [2, 2, 0]],
    ]
    ku_list = [0, 0, 0, 1, 1, 1]
    kv_s_list = [0, 0, 0, 1, 1, 1]
    sw_list = [[1, 1.5, 1], [1.5, 2, 1.5], [1, 1.5, 1]]
    s_np = rt.NurbsSurface(
        2,
        2,
        np.asarray(scp_list, dtype=np.float64),
        np.asarray(ku_list, dtype=np.float64),
        np.asarray(kv_s_list, dtype=np.float64),
        np.asarray(sw_list, dtype=np.float64),
    )
    s_list = rt.NurbsSurface(2, 2, scp_list, ku_list, kv_s_list, sw_list)
    s_tuple = rt.NurbsSurface(
        2,
        2,
        tuple(tuple(tuple(pt) for pt in row) for row in scp_list),
        tuple(ku_list),
        tuple(kv_s_list),
        tuple(tuple(row) for row in sw_list),
    )
    us = np.linspace(0.0, 1.0, 7)
    vs = np.linspace(0.0, 1.0, 7)
    np.testing.assert_allclose(s_list.eval_grid(us, vs), s_np.eval_grid(us, vs), equal_nan=False, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(s_tuple.eval_grid(us, vs), s_np.eval_grid(us, vs), equal_nan=False, rtol=0.0, atol=1e-15)

    with pytest.raises(ValueError, match="C-contiguous"):
        rt.NurbsCurve(3, np.asfortranarray(c_np.ctrlpts), c_np.knots)
    with pytest.raises(TypeError):
        rt.NurbsCurve(3, c_np.ctrlpts.astype(np.float32), c_np.knots)
    with pytest.raises(ValueError, match="C-contiguous"):
        rt.NurbsSurface(2, 2, np.asfortranarray(s_np.ctrlpts), s_np.knots_u, s_np.knots_v)

    with pytest.raises(TypeError):
        rt.NurbsCurve(1, [[True, False], [False, True]], [0, 0, 1, 1])
    with pytest.raises(TypeError):
        rt.NurbsCurve(1, [[np.bool_(True), 0.0], [1.0, 0.0]], [0, 0, 1, 1])
    with pytest.raises(TypeError):
        rt.NurbsCurve(1, [[0 + 1j, 0.0], [1.0, 0.0]], [0, 0, 1, 1])
    with pytest.raises(TypeError):
        rt.NurbsCurve(1, "abcd", [0, 0, 1, 1])
    with pytest.raises(TypeError):
        rt.NurbsCurve(1, {0: [0.0, 0.0]}, [0, 0, 1, 1])
    with pytest.raises(ValueError, match="rectangular"):
        rt.NurbsCurve(1, [[0.0, 0.0], [1.0]], [0, 0, 1, 1])
    with pytest.raises(ValueError, match="rectangular"):
        rt.NurbsSurface(1, 1, [[[0, 0, 0], [0, 1, 0]], [[1, 0, 0]]], [0, 0, 1, 1], [0, 0, 1, 1])
    with pytest.raises(ValueError, match="weights must have shape"):
        rt.NurbsSurface(2, 2, scp_list, ku_list, kv_s_list, [[1.0, 1.0]])
    with pytest.raises(OverflowError):
        rt.NurbsCurve(1, [[10**400, 0.0], [1.0, 0.0]], [0, 0, 1, 1])

    with pytest.raises(TypeError):
        rt.NurbsCurve(1, [[np.complex64(1.5 + 99.0j), 0.0], [2.5, 1.0]], [0.0, 0.0, 1.0, 1.0])
    with pytest.raises(TypeError):
        rt.NurbsCurve(1, [[np.clongdouble(1.5 + 99.0j), 0.0], [2.5, 1.0]], [0.0, 0.0, 1.0, 1.0])
    with pytest.raises(TypeError):
        rt.NurbsCurve(1, [[0.0, 0.0], [1.0, 0.0]], memoryview(b"\x00\x00\x01\x01"))
    with pytest.raises(TypeError):
        rt.NurbsCurve(1, memoryview(np.zeros((2, 2), dtype=np.float64)), [0.0, 0.0, 1.0, 1.0])

    class _IndexBool:
        def __index__(self) -> bool:
            return True

    with pytest.raises(TypeError):
        rt.NurbsCurve(1, [[_IndexBool(), 0.0], [1.0, 0.0]], [0.0, 0.0, 1.0, 1.0])

    class _LyingList(list):
        def __init__(self, data: list, fake_len: int) -> None:
            super().__init__(data)
            self._fake_len = fake_len

        def __len__(self) -> int:
            return self._fake_len

    with pytest.raises(ValueError, match="length mismatch"):
        rt.NurbsCurve(1, [[0.0, 0.0], [1.0, 0.0]], _LyingList([0.0, 0.0, 1.0, 1.0], 10**12))
    with pytest.raises(ValueError, match="length mismatch"):
        rt.NurbsCurve(1, [_LyingList([0.0, 0.0], 10**9), [1.0, 0.0]], [0.0, 0.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="length mismatch"):
        rt.NurbsCurve(1, [[0.0, 0.0], [1.0, 0.0]], [0.0, 0.0, 1.0, 1.0], _LyingList([1.0, 2.0], 0))

    class _LyingZero(Sequence):
        def __len__(self) -> int:
            return 0

        def __getitem__(self, i: int) -> object:
            return ["not_a_number"][i]

        def __iter__(self):
            return iter(["not_a_number"])

    with pytest.raises(TypeError):
        rt.NurbsCurve(1, _LyingZero(), [0.0, 0.0, 1.0, 1.0])

    with pytest.raises(TypeError):
        rt.hodograph_matrix([False, 0, 1, True], 1, 1)
    with pytest.raises(TypeError):
        rt.hodograph_matrix_csr(np.array([0.0, 0.0, 1.0, 1.0]), True, 1)
    with pytest.raises(TypeError):
        rt.hodograph_matrix_csr(np.array([0.0, 0.0, 1.0, 1.0]), 1, True)
    with pytest.raises(TypeError):
        rt.hodograph_matrix_csr(np.array([0.0, 0.0, 1.0, 1.0]), 1, None)

    d_dec = rt.hodograph_matrix([Decimal("0"), Decimal("0"), Decimal("1"), Decimal("1")], 1, 1)
    d_frac = rt.hodograph_matrix([Fraction(0), Fraction(0), Fraction(1, 2), Fraction(1, 2)], 1, 1)
    d_big = rt.hodograph_matrix([0, 0, 2**65, 2**65], 1, 1)
    np.testing.assert_allclose(d_dec, [[-1.0, 1.0]], equal_nan=False, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(d_frac, [[-2.0, 2.0]], equal_nan=False, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(d_big, [[-1.0 / (2**65), 1.0 / (2**65)]], rtol=1e-15)

    kv_dead = np.array([-1e-308, -1e-308, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    np.testing.assert_allclose(rt.hodograph_matrix(kv_dead, 2, 2), [[0, 0, 0, 0], [0, 2, -4, 2]], equal_nan=False, rtol=0.0, atol=0.0)
    kv28 = np.array([0.0] * 6 + [1.3043816697765943e-54] + [1.2888540018765225e115] * 6)
    d28 = rt.hodograph_matrix(kv28, 5, 5)
    assert abs(d28[0, 4] - (-3.2942814345226478e-236)) < 1e-249
    kv163 = np.array([-1e150, -1e150] + [-1.0] * 6 + [0.0, 0.0] + [1e-305] * 5)
    assert np.all(np.isfinite(rt.hodograph_matrix(kv163, 5, 5)))
    with pytest.raises(TypeError):
        rt.hodograph_matrix(np.array([0, 0, 1, 1], dtype="timedelta64[ns]"), 1, 1)
    with pytest.raises(TypeError):
        rt.hodograph_matrix([np.timedelta64(0, "ns"), np.timedelta64(0, "ns"), np.timedelta64(1, "ns"), np.timedelta64(1, "ns")], 1, 1)

    from rtgeomdl.interop import _is_real_numpy_dtype

    class _FakeStructuredVoid:
        kind = "V"
        name = "bfloat16_fake"
        fields = {"x": (np.dtype("f4"), 0)}
        subdtype = None

    assert not _is_real_numpy_dtype(_FakeStructuredVoid())
