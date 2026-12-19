from __future__ import annotations

import gc
import math
import pickle
import threading
import tracemalloc

import numpy as np
import pytest

import rtgeomdl as rg


def _sample_curve() -> rg.NurbsCurve:
    cp = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 0.5],
            [2.5, -1.0, 1.5],
            [4.0, 0.8, 2.0],
            [5.5, 1.5, -0.3],
            [7.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    w = np.array([1.0, 0.7, 1.8, 0.9, 1.4, 1.0], dtype=np.float64)
    return rg.NurbsCurve(3, cp, rg.generate_uniform_knots(3, len(cp)), w)


def _sample_surface() -> rg.NurbsSurface:
    nu, nv = 5, 4
    u = np.linspace(0.0, 3.0, nu, dtype=np.float64)
    v = np.linspace(0.0, 2.0, nv, dtype=np.float64)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    cp = np.ascontiguousarray(
        np.stack([uu, vv, np.sin(uu) * np.cos(vv)], axis=-1),
        dtype=np.float64,
    )
    w = np.ascontiguousarray(
        1.0 + 0.3 * np.cos(uu + vv),
        dtype=np.float64,
    )
    return rg.NurbsSurface(
        3,
        2,
        cp,
        rg.generate_uniform_knots(3, nu),
        rg.generate_uniform_knots(2, nv),
        w,
    )


def test_ffi_rejects_f_contiguous_strided_and_wrong_dtypes():
    curve = _sample_curve()
    surf = _sample_surface()

    f_cp = np.asfortranarray(curve.ctrlpts)
    with pytest.raises(ValueError):
        rg.NurbsCurve(3, f_cp, curve.knots)

    f_surf_cp = np.asfortranarray(surf.ctrlpts)
    with pytest.raises(ValueError):
        rg.NurbsSurface(3, 2, f_surf_cp, surf.knots_u, surf.knots_v)

    u_strided = np.linspace(0.0, 1.0, 20, dtype=np.float64)[::2]
    assert not u_strided.flags.c_contiguous
    with pytest.raises(ValueError):
        curve.eval_batch(u_strided)
    with pytest.raises(ValueError):
        curve.basis_matrix_csr(u_strided)
    with pytest.raises(ValueError):
        surf.eval_grid(u_strided, np.linspace(0.0, 1.0, 5, dtype=np.float64))

    u_f32 = np.linspace(0.0, 1.0, 10, dtype=np.float32)
    with pytest.raises(TypeError):
        curve.eval_batch(u_f32)
    with pytest.raises(TypeError):
        rg.NurbsCurve(3, curve.ctrlpts.astype(np.float32), curve.knots)

    q_f = np.asfortranarray(np.array([[1.0, 0.0, 0.0], [2.0, 1.0, 0.5]], dtype=np.float64))
    with pytest.raises(ValueError):
        curve.project_points_batch(q_f)
    with pytest.raises(ValueError):
        surf.project_points_batch(q_f)
    with pytest.raises(ValueError):
        rg.fit_rational_curve(q_f, 2, 3)


def test_ffi_readonly_inputs_and_out_buffer_abuse():
    curve = _sample_curve()
    surf = _sample_surface()

    u = np.linspace(0.0, 1.0, 32, dtype=np.float64)
    u.flags.writeable = False
    pts = curve.eval_batch(u)
    assert pts.shape == (32, 3)

    v = np.linspace(0.0, 1.0, 8, dtype=np.float64)
    v.flags.writeable = False
    grid = surf.eval_grid(u[:8], v)
    assert grid.shape == (8, 8, 3)

    data, idx, ptr, shape = curve.basis_matrix_csr(u, 1, True)
    assert shape == (32, curve.num_ctrlpts) and len(data) == len(idx) and len(ptr) == 33

    ro_out = np.zeros((32, 3), dtype=np.float64)
    ro_out.flags.writeable = False
    with pytest.raises((ValueError, TypeError)):
        curve.eval_batch(u, out=ro_out)

    f_out = np.asfortranarray(np.zeros((32, 3), dtype=np.float64))
    with pytest.raises(ValueError):
        curve.eval_batch(u, out=f_out)

    bad_shape_out = np.zeros((16, 3), dtype=np.float64)
    with pytest.raises(ValueError):
        curve.eval_batch(u, out=bad_shape_out)

    bad_dtype_out = np.zeros((32, 3), dtype=np.float32)
    with pytest.raises(TypeError):
        curve.eval_batch(u, out=bad_dtype_out)

    ro_grid_out = np.zeros((8, 8, 3), dtype=np.float64)
    ro_grid_out.flags.writeable = False
    with pytest.raises((ValueError, TypeError)):
        surf.eval_grid(u[:8], v, out=ro_grid_out)

    buf = np.zeros((32, 3), dtype=np.float64)
    buf[:, 0] = np.linspace(0.0, 1.0, 32, dtype=np.float64)
    aliased_u = np.ascontiguousarray(buf[:10, 0])
    out_ok = np.empty((10, 3), dtype=np.float64)
    curve.eval_batch(aliased_u, out=out_ok)
    np.testing.assert_allclose(out_ok, curve.eval_batch(aliased_u), atol=1e-15)

    same_mem = np.zeros((10, 3), dtype=np.float64)
    same_mem[0, :3] = [0.0, 0.5, 1.0]
    u_view_in_same_mem = same_mem[0, :3]
    assert u_view_in_same_mem.flags.c_contiguous
    with pytest.raises((RuntimeError, ValueError)):
        curve.eval_batch(u_view_in_same_mem, out=same_mem[:3, :])


def test_ffi_overflow_and_empty_arrays_never_panic():
    curve = _sample_curve()
    surf = _sample_surface()

    empty_1d = np.array([], dtype=np.float64)
    empty_pts = np.zeros((0, 3), dtype=np.float64)
    assert curve.eval_batch(empty_1d).shape == (0, 3)
    assert curve.eval_ders_batch(empty_1d, 2).shape == (0, 3, 3)
    assert len(curve.project_points_batch(empty_pts)) == 0
    assert surf.eval_batch(empty_1d, empty_1d).shape == (0, 3)
    assert surf.eval_grid(empty_1d, np.array([0.5])).shape == (0, 1, 3)
    assert len(surf.project_points_batch(empty_pts)) == 0

    u = np.array([0.2, 0.8], dtype=np.float64)
    huge_orders = [10_000, 1 << 30, (1 << 62) - 1]
    curve_1d = rg.NurbsCurve(
        2,
        np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64),
        rg.generate_uniform_knots(2, 4),
    )
    for huge in huge_orders:
        with pytest.raises((rg.NurbsError, ValueError, OverflowError)):
            curve.eval_ders(0.5, huge)
        with pytest.raises((rg.NurbsError, ValueError, OverflowError)):
            curve.eval_ders_via_cpts(0.5, huge)
        with pytest.raises((rg.NurbsError, ValueError, OverflowError)):
            curve.eval_ders_batch(u, huge)
        with pytest.raises((rg.NurbsError, ValueError, OverflowError)):
            curve_1d.eval_ders_batch(u, huge)
        with pytest.raises((rg.NurbsError, ValueError, OverflowError)):
            surf.eval_ders(0.5, 0.5, huge)
        with pytest.raises((rg.NurbsError, ValueError, OverflowError)):
            surf.eval_ders_via_cpts(0.5, 0.5, huge)
        with pytest.raises((rg.NurbsError, ValueError, OverflowError)):
            surf.eval_ders_batch(u, u, huge)
        with pytest.raises((rg.NurbsError, ValueError, OverflowError)):
            curve.basis_matrix_csr(u, huge, True)
        with pytest.raises((rg.NurbsError, ValueError, OverflowError)):
            surf.basis_matrix_csr(u, u, huge, 0, True)
        with pytest.raises((rg.NurbsError, ValueError, OverflowError)):
            surf.basis_matrix_csr(u, u, 0, huge, True)
        with pytest.raises((rg.NurbsError, ValueError, OverflowError)):
            rg.ders_basis_funs(3, 0.5, 3, huge, curve.knots)
        with pytest.raises((rg.NurbsError, ValueError, OverflowError)):
            rg.ders_one_basis_fun(3, curve.knots, 0, 0.5, huge)
    with pytest.raises((rg.NurbsError, ValueError, OverflowError)):
        surf.tessellate_uniform(1 << 32, 2)
    with pytest.raises((rg.NurbsError, ValueError, OverflowError)):
        surf.tessellate_uniform(1 << 40, 2)
    with pytest.raises((rg.NurbsError, ValueError, OverflowError)):
        surf.tessellate_uniform(1 << 16, (1 << 16) - 1)
    with pytest.raises((rg.NurbsError, ValueError, OverflowError)):
        surf.tessellate_adaptive(1e-2, 999)


def test_concurrency_oncelock_hammer_16_threads_shared_objects():
    curve = _sample_curve()
    surf = _sample_surface()

    u_c = np.linspace(0.0, 1.0, 512, dtype=np.float64)
    q_c = np.ascontiguousarray(curve.eval_batch(np.linspace(0.1, 0.9, 16)) + 0.05)
    us_s = np.linspace(0.0, 1.0, 16, dtype=np.float64)
    vs_s = np.linspace(0.0, 1.0, 16, dtype=np.float64)
    q_s = np.ascontiguousarray(surf.eval_batch(us_s[:8], vs_s[:8]) + 0.05)

    ref_eval = curve.eval_batch(u_c)
    ref_ders = curve.eval_ders_batch(u_c[:64], 2)
    ref_proj = curve.project_points_batch(q_c).params
    ref_grid = surf.eval_grid(us_s, vs_s)
    ref_sproj = surf.project_points_batch(q_s).distances
    ref_mesh = surf.tessellate_adaptive(chord_tol=0.05, max_depth=4).vertices

    fresh_curve = _sample_curve()
    fresh_surf = _sample_surface()
    n_threads = 16
    barrier = threading.Barrier(n_threads)
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            barrier.wait()
            for _ in range(15):
                np.testing.assert_array_equal(fresh_curve.eval_batch(u_c), ref_eval)
                np.testing.assert_array_equal(fresh_curve.eval_ders_batch(u_c[:64], 2), ref_ders)
                np.testing.assert_array_equal(fresh_curve.project_points_batch(q_c).params, ref_proj)
                np.testing.assert_array_equal(fresh_surf.eval_grid(us_s, vs_s), ref_grid)
                np.testing.assert_array_equal(fresh_surf.project_points_batch(q_s).distances, ref_sproj)
                np.testing.assert_array_equal(
                    fresh_surf.tessellate_adaptive(chord_tol=0.05, max_depth=4).vertices,
                    ref_mesh,
                )
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"Concurrency errors: {errors!r}"


def test_memory_leak_soak_bounded_allocations():
    curve = _sample_curve()
    surf = _sample_surface()
    u = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    us = np.linspace(0.0, 1.0, 16, dtype=np.float64)
    vs = np.linspace(0.0, 1.0, 16, dtype=np.float64)
    out_c = np.empty((256, 3), dtype=np.float64)
    out_s = np.empty((16, 16, 3), dtype=np.float64)
    theta = np.linspace(0.0, math.pi / 2.0, 32, dtype=np.float64)
    arc = np.ascontiguousarray(np.column_stack([np.cos(theta), np.sin(theta)]))

    for _ in range(50):
        curve.eval_batch(u, out=out_c)
        surf.eval_grid(us, vs, out=out_s)
        rg.fit_rational_curve(arc, 2, 3)

    gc.collect()
    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()

    for _ in range(500):
        curve.eval_batch(u, out=out_c)
        surf.eval_grid(us, vs, out=out_s)
        curve.basis_matrix_csr(u, 1, True)
        surf.tessellate_uniform(8, 8)
        rg.fit_rational_curve(arc, 2, 3)
        pickle.loads(pickle.dumps(curve))

    gc.collect()
    snap_after = tracemalloc.take_snapshot()
    tracemalloc.stop()

    growth_bytes = sum(stat.size_diff for stat in snap_after.compare_to(snap_before, "filename"))
    assert growth_bytes < 2 * 1024 * 1024, f"Unexpected Python heap growth: {growth_bytes} bytes"
