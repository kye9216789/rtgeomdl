#!/usr/bin/env python3
"""Reproducible performance and numerical parity benchmarks: rtgeomdl vs geomdl (and SciPy).

Run with:
    uv run --no-sync python benchmarks/bench_geomdl.py
    uv run --no-sync python benchmarks/bench_geomdl.py --quick
    uv run --no-sync python benchmarks/bench_geomdl.py --suite curve_eval --json benchmarks/results.json
    uv run --no-sync python benchmarks/bench_geomdl.py --full --markdown benchmarks/results.md

Methodology:
- Measures steady-state evaluation / kernel time (object construction excluded from timed loops).
- Every benchmark verifies numerical parity (`max_abs_err`) against `geomdl` (and `scipy` where
  supported) before reporting speedup, ensuring speedups preserve double-precision accuracy.
- Known-broken `geomdl 5.5.1` oracles are explicitly avoided.
- Extensible by phase: add new `register_suite_*` builders as Phases 3-9 land.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import scipy
from geomdl import BSpline, NURBS, fitting as geomdl_fitting, helpers as geomdl_helpers, knotvector as geomdl_kv
from scipy.interpolate import BSpline as ScipyBSpline

import rtgeomdl
from rtgeomdl import NurbsCurve


@dataclass
class TimingStats:
    median_ms: float
    min_ms: float
    p95_ms: float
    rounds: int
    inner_loops: int

    @property
    def per_call_us(self) -> float:
        return self.median_ms * 1_000.0


@dataclass
class BenchCase:
    suite: str
    name: str
    description: str
    n_items: int
    unit: str
    rtgeomdl_fn: Callable[[], Any]
    geomdl_fn: Callable[[], Any]
    verify_fn: Callable[[Any, Any, Any], tuple[float, Optional[float]]]
    scipy_fn: Optional[Callable[[], Any]] = None
    scipy_note: str = "N/A"
    atol: float = 1e-9
    full_only: bool = False


@dataclass
class BenchResult:
    suite: str
    name: str
    description: str
    n_items: int
    unit: str
    rtgeomdl_ms: float
    rtgeomdl_min_ms: float
    rtgeomdl_p95_ms: float
    geomdl_ms: float
    geomdl_min_ms: float
    geomdl_p95_ms: float
    speedup_vs_geomdl: float
    scipy_ms: Optional[float]
    speedup_vs_scipy: Optional[float]
    scipy_note: str
    max_err_geomdl: float
    max_err_scipy: Optional[float]
    parity_ok: bool


def measure(
    fn: Callable[[], Any],
    *,
    warmup: int = 2,
    min_rounds: int = 5,
    max_rounds: int = 30,
    target_total_s: float = 0.25,
    min_sample_s: float = 0.005,
    max_wall_s: float = 4.0,
) -> TimingStats:
    """Adaptive wall-clock micro/macro benchmark harness using perf_counter_ns."""
    for _ in range(warmup):
        fn()

    # Probe one call to choose inner loop count so each sample >= min_sample_s.
    t0 = time.perf_counter_ns()
    fn()
    probe_s = max((time.perf_counter_ns() - t0) * 1e-9, 1e-9)

    if probe_s >= max_wall_s * 0.5:
        # Very slow reference call (e.g. geomdl on 100k points): keep total wait bounded.
        inner_loops = 1
        actual_min_rounds = 1
        actual_max_rounds = 3
    elif probe_s >= min_sample_s:
        inner_loops = 1
        actual_min_rounds = min_rounds
        actual_max_rounds = max_rounds
    else:
        inner_loops = max(1, min(10_000, int(math.ceil(min_sample_s / probe_s))))
        actual_min_rounds = min_rounds
        actual_max_rounds = max_rounds

    samples_ms: list[float] = []
    wall_start = time.perf_counter()

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for r in range(actual_max_rounds):
            start = time.perf_counter_ns()
            for _ in range(inner_loops):
                fn()
            elapsed_ns = time.perf_counter_ns() - start
            samples_ms.append((elapsed_ns / inner_loops) * 1e-6)

            elapsed_wall = time.perf_counter() - wall_start
            if r + 1 >= actual_min_rounds and (elapsed_wall >= target_total_s or elapsed_wall >= max_wall_s):
                break
            if elapsed_wall >= max_wall_s and r + 1 >= 1:
                break
    finally:
        if gc_was_enabled:
            gc.enable()

    samples_sorted = sorted(samples_ms)
    p95_idx = min(len(samples_sorted) - 1, int(math.ceil(0.95 * len(samples_sorted))) - 1)
    return TimingStats(
        median_ms=statistics.median(samples_sorted),
        min_ms=samples_sorted[0],
        p95_ms=samples_sorted[p95_idx],
        rounds=len(samples_sorted),
        inner_loops=inner_loops,
    )


def _max_abs_err(a: Any, b: Any) -> float:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise AssertionError(f"Shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    return float(np.max(np.abs(arr_a - arr_b)))


def _eval_scipy_homogeneous(sp_homog: ScipyBSpline, u: np.ndarray) -> np.ndarray:
    """Evaluate a rational NURBS curve via SciPy's non-rational BSpline in (d+1)D homogeneous space."""
    cw = sp_homog(u)
    return cw[:, :-1] / cw[:, -1:]


def _eval_scipy_homogeneous_single(sp_homog: ScipyBSpline, u: float) -> np.ndarray:
    cw = sp_homog(u)
    return cw[:-1] / cw[-1]


def _make_3d_curve_fixture(
    degree: int,
    num_ctrlpts: int,
    *,
    rational: bool,
    seed: int = 42,
) -> tuple[NurbsCurve, Any, ScipyBSpline, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 4.0 * math.pi, num_ctrlpts, dtype=np.float64)
    ctrlpts = np.column_stack(
        [
            np.cos(t) * (1.0 + 0.15 * rng.standard_normal(num_ctrlpts)),
            np.sin(t) * (1.0 + 0.15 * rng.standard_normal(num_ctrlpts)),
            t * 0.25 + 0.05 * rng.standard_normal(num_ctrlpts),
        ]
    )
    ctrlpts = np.ascontiguousarray(ctrlpts, dtype=np.float64)
    knots = rtgeomdl.generate_uniform_knots(degree, num_ctrlpts)
    weights = (
        np.ascontiguousarray(0.5 + 1.5 * rng.random(num_ctrlpts), dtype=np.float64)
        if rational
        else None
    )

    rt_curve = NurbsCurve(degree=degree, ctrlpts=ctrlpts, knots=knots, weights=weights)

    if rational:
        assert weights is not None
        g_curve = NURBS.Curve()
        g_curve.degree = degree
        g_curve.ctrlpts = ctrlpts.tolist()
        g_curve.weights = weights.tolist()
        g_curve.knotvector = knots.tolist()
        # SciPy has no native rational NURBS; lift to (d+1)D homogeneous B-spline for fair comparison.
        ctrlpts_w = np.ascontiguousarray(
            np.column_stack([ctrlpts * weights[:, None], weights]),
            dtype=np.float64,
        )
        sp_curve = ScipyBSpline(knots, ctrlpts_w, degree)
    else:
        g_curve = BSpline.Curve()
        g_curve.degree = degree
        g_curve.ctrlpts = ctrlpts.tolist()
        g_curve.knotvector = knots.tolist()
        sp_curve = ScipyBSpline(knots, ctrlpts, degree)

    return rt_curve, g_curve, sp_curve, knots


def _make_2d_rational_circle_fixture() -> tuple[NurbsCurve, Any, ScipyBSpline]:
    s = math.sqrt(2.0) / 2.0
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
    weights = np.array([1.0, s, 1.0, s, 1.0, s, 1.0, s, 1.0], dtype=np.float64)
    knots = np.array(
        [0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0],
        dtype=np.float64,
    )

    rt_curve = NurbsCurve(degree=2, ctrlpts=ctrlpts, knots=knots, weights=weights)
    g_curve = NURBS.Curve()
    g_curve.degree = 2
    g_curve.ctrlpts = ctrlpts.tolist()
    g_curve.weights = weights.tolist()
    g_curve.knotvector = knots.tolist()
    ctrlpts_w = np.ascontiguousarray(
        np.column_stack([ctrlpts * weights[:, None], weights]),
        dtype=np.float64,
    )
    sp_curve = ScipyBSpline(knots, ctrlpts_w, 2)
    return rt_curve, g_curve, sp_curve


def build_curve_eval_suite() -> list[BenchCase]:
    cases: list[BenchCase] = []

    def verify_pts(rt_out: Any, g_out: Any, sp_out: Any) -> tuple[float, Optional[float]]:
        err_g = _max_abs_err(rt_out, g_out)
        err_sp = _max_abs_err(rt_out, sp_out) if sp_out is not None else None
        return err_g, err_sp

    # 1. 3D Rational Cubic NURBS curve (64 ctrlpts) across batch sizes
    #    SciPy comparison uses (d+1)D homogeneous BSpline + perspective divide.
    rt_rat3, g_rat3, sp_rat3, _ = _make_3d_curve_fixture(degree=3, num_ctrlpts=64, rational=True, seed=101)
    for n, full_only in [(100, False), (1_000, False), (10_000, False), (100_000, True)]:
        u_np = np.linspace(0.0, 1.0, n, dtype=np.float64)
        u_list = u_np.tolist()
        cases.append(
            BenchCase(
                suite="curve_eval",
                name=f"rational_3d_p3_n{n}",
                description=f"3D rational NURBS (p=3, 64 ctrlpts) eval_batch({n:,})",
                n_items=n,
                unit="pts",
                rtgeomdl_fn=lambda c=rt_rat3, u=u_np: c.eval_batch(u),
                geomdl_fn=lambda c=g_rat3, u=u_list: c.evaluate_list(u),
                scipy_fn=lambda c=sp_rat3, u=u_np: _eval_scipy_homogeneous(c, u),
                scipy_note="homog*",
                verify_fn=verify_pts,
                full_only=full_only,
            )
        )

    # 2. 3D Non-Rational Cubic B-Spline (64 ctrlpts) — native 1:1 parity with scipy.interpolate.BSpline
    rt_bs3, g_bs3, sp_bs3, _ = _make_3d_curve_fixture(degree=3, num_ctrlpts=64, rational=False, seed=102)
    for n, full_only in [(100, False), (1_000, False), (10_000, False), (100_000, True)]:
        u_np = np.linspace(0.0, 1.0, n, dtype=np.float64)
        u_list = u_np.tolist()
        cases.append(
            BenchCase(
                suite="curve_eval",
                name=f"bspline_3d_p3_n{n}",
                description=f"3D B-spline (p=3, 64 ctrlpts) eval_batch({n:,})",
                n_items=n,
                unit="pts",
                rtgeomdl_fn=lambda c=rt_bs3, u=u_np: c.eval_batch(u),
                geomdl_fn=lambda c=g_bs3, u=u_list: c.evaluate_list(u),
                scipy_fn=lambda c=sp_bs3, u=u_np: c(u),
                scipy_note="native",
                verify_fn=verify_pts,
                full_only=full_only,
            )
        )

    # 3. 3D Non-Rational Quintic B-Spline (degree=5, 128 ctrlpts) — native SciPy comparison
    rt_bs5, g_bs5, sp_bs5, _ = _make_3d_curve_fixture(degree=5, num_ctrlpts=128, rational=False, seed=104)
    u_bs5_np = np.linspace(0.0, 1.0, 10_000, dtype=np.float64)
    u_bs5_list = u_bs5_np.tolist()
    cases.append(
        BenchCase(
            suite="curve_eval",
            name="bspline_3d_p5_n10000",
            description="3D B-spline (p=5, 128 ctrlpts) eval_batch(10,000)",
            n_items=10_000,
            unit="pts",
            rtgeomdl_fn=lambda: rt_bs5.eval_batch(u_bs5_np),
            geomdl_fn=lambda: g_bs5.evaluate_list(u_bs5_list),
            scipy_fn=lambda: sp_bs5(u_bs5_np),
            scipy_note="native",
            verify_fn=verify_pts,
        )
    )

    # 4. 2D Exact Rational Circle (degree=2, 9 ctrlpts)
    rt_circ, g_circ, sp_circ = _make_2d_rational_circle_fixture()
    u_circ_np = np.linspace(0.0, 1.0, 10_000, dtype=np.float64)
    u_circ_list = u_circ_np.tolist()
    cases.append(
        BenchCase(
            suite="curve_eval",
            name="rational_2d_circle_n10000",
            description="2D rational quadratic circle (p=2, 9 ctrlpts) eval_batch(10,000)",
            n_items=10_000,
            unit="pts",
            rtgeomdl_fn=lambda: rt_circ.eval_batch(u_circ_np),
            geomdl_fn=lambda: g_circ.evaluate_list(u_circ_list),
            scipy_fn=lambda: _eval_scipy_homogeneous(sp_circ, u_circ_np),
            scipy_note="homog*",
            verify_fn=verify_pts,
        )
    )

    # 5. Higher-degree 3D Rational NURBS (degree=5, 128 ctrlpts)
    rt_rat5, g_rat5, sp_rat5, _ = _make_3d_curve_fixture(degree=5, num_ctrlpts=128, rational=True, seed=103)
    u_p5_np = np.linspace(0.0, 1.0, 10_000, dtype=np.float64)
    u_p5_list = u_p5_np.tolist()
    cases.append(
        BenchCase(
            suite="curve_eval",
            name="rational_3d_p5_n10000",
            description="3D rational NURBS (p=5, 128 ctrlpts) eval_batch(10,000)",
            n_items=10_000,
            unit="pts",
            rtgeomdl_fn=lambda: rt_rat5.eval_batch(u_p5_np),
            geomdl_fn=lambda: g_rat5.evaluate_list(u_p5_list),
            scipy_fn=lambda: _eval_scipy_homogeneous(sp_rat5, u_p5_np),
            scipy_note="homog*",
            verify_fn=verify_pts,
        )
    )

    # 6. Single-point evaluation overhead (PyO3 boundary latency vs geomdl & SciPy)
    u_single = 0.37125
    cases.append(
        BenchCase(
            suite="curve_eval",
            name="bspline_3d_p3_single",
            description="3D B-spline (p=3, 64 ctrlpts) single eval(u)",
            n_items=1,
            unit="pt",
            rtgeomdl_fn=lambda: rt_bs3.eval(u_single),
            geomdl_fn=lambda: g_bs3.evaluate_single(u_single),
            scipy_fn=lambda: sp_bs3(u_single),
            scipy_note="native",
            verify_fn=verify_pts,
        )
    )
    cases.append(
        BenchCase(
            suite="curve_eval",
            name="rational_3d_p3_single",
            description="3D rational NURBS (p=3, 64 ctrlpts) single eval(u)",
            n_items=1,
            unit="pt",
            rtgeomdl_fn=lambda: rt_rat3.eval(u_single),
            geomdl_fn=lambda: g_rat3.evaluate_single(u_single),
            scipy_fn=lambda: _eval_scipy_homogeneous_single(sp_rat3, u_single),
            scipy_note="homog*",
            verify_fn=verify_pts,
        )
    )

    return cases


def build_layer0_basis_suite() -> list[BenchCase]:
    cases: list[BenchCase] = []

    p = 3
    num_ctrlpts = 200
    n_idx = num_ctrlpts - 1
    knots_np = rtgeomdl.generate_uniform_knots(p, num_ctrlpts)
    knots_list = knots_np.tolist()

    m_queries = 1_000
    u_queries = np.linspace(0.0, 1.0, m_queries, dtype=np.float64).tolist()
    spans = [rtgeomdl.find_span(n_idx, p, u, knots_np) for u in u_queries]

    # A2.1 find_span
    cases.append(
        BenchCase(
            suite="layer0_basis",
            name="a2_1_find_span_1k",
            description="A2.1 find_span (p=3, 200 ctrlpts, 1,000 queries)",
            n_items=m_queries,
            unit="ops",
            rtgeomdl_fn=lambda: [rtgeomdl.find_span(n_idx, p, u, knots_np) for u in u_queries],
            geomdl_fn=lambda: [
                geomdl_helpers.find_span_binsearch(p, knots_list, num_ctrlpts, u) for u in u_queries
            ],
            verify_fn=lambda a, b, _: (_max_abs_err(a, b), None),
        )
    )

    # A2.2 basis_funs
    cases.append(
        BenchCase(
            suite="layer0_basis",
            name="a2_2_basis_funs_p3_1k",
            description="A2.2 basis_funs (p=3, 1,000 queries)",
            n_items=m_queries,
            unit="ops",
            rtgeomdl_fn=lambda: [rtgeomdl.basis_funs(s, u, p, knots_np) for s, u in zip(spans, u_queries)],
            geomdl_fn=lambda: [
                geomdl_helpers.basis_function(p, knots_list, s, u) for s, u in zip(spans, u_queries)
            ],
            verify_fn=lambda a, b, _: (_max_abs_err(a, b), None),
        )
    )

    # A2.3 ders_basis_funs
    order = 3
    cases.append(
        BenchCase(
            suite="layer0_basis",
            name="a2_3_ders_basis_funs_p3_k3_1k",
            description="A2.3 ders_basis_funs (p=3, k=3, 1,000 queries)",
            n_items=m_queries,
            unit="ops",
            rtgeomdl_fn=lambda: [
                rtgeomdl.ders_basis_funs(s, u, p, order, knots_np) for s, u in zip(spans, u_queries)
            ],
            geomdl_fn=lambda: [
                geomdl_helpers.basis_function_ders(p, knots_list, s, u, order)
                for s, u in zip(spans, u_queries)
            ],
            verify_fn=lambda a, b, _: (_max_abs_err(a, b), None),
        )
    )

    # A2.4 one_basis_fun (interior queries)
    interior_u = np.linspace(0.05, 0.95, m_queries, dtype=np.float64).tolist()
    interior_i = [rtgeomdl.find_span(n_idx, p, u, knots_np) - 1 for u in interior_u]
    cases.append(
        BenchCase(
            suite="layer0_basis",
            name="a2_4_one_basis_fun_p3_1k",
            description="A2.4 one_basis_fun (p=3, 1,000 interior queries)",
            n_items=m_queries,
            unit="ops",
            rtgeomdl_fn=lambda: [
                rtgeomdl.one_basis_fun(p, knots_np, i, u) for i, u in zip(interior_i, interior_u)
            ],
            geomdl_fn=lambda: [
                geomdl_helpers.basis_function_one(p, knots_list, i, u)
                for i, u in zip(interior_i, interior_u)
            ],
            verify_fn=lambda a, b, _: (_max_abs_err(a, b), None),
        )
    )

    # A2.5 ders_one_basis_fun (order == p, avoiding geomdl's order > p IndexError)
    cases.append(
        BenchCase(
            suite="layer0_basis",
            name="a2_5_ders_one_basis_fun_p3_k3_1k",
            description="A2.5 ders_one_basis_fun (p=3, k=3, 1,000 interior queries)",
            n_items=m_queries,
            unit="ops",
            rtgeomdl_fn=lambda: [
                rtgeomdl.ders_one_basis_fun(p, knots_np, i, u, order)
                for i, u in zip(interior_i, interior_u)
            ],
            geomdl_fn=lambda: [
                geomdl_helpers.basis_function_ders_one(p, knots_list, i, u, order)  # oracle-ok: order == p <= degree
                for i, u in zip(interior_i, interior_u)
            ],
            verify_fn=lambda a, b, _: (_max_abs_err(a, b), None),
        )
    )

    return cases


def build_layer0_knot_param_suite() -> list[BenchCase]:
    cases: list[BenchCase] = []

    # 1. Uniform clamped knot vector generation
    cases.append(
        BenchCase(
            suite="layer0_knot_param",
            name="generate_uniform_knots_1k",
            description="generate_uniform_knots (p=3, 1,000 ctrlpts)",
            n_items=1_000,
            unit="knots",
            rtgeomdl_fn=lambda: rtgeomdl.generate_uniform_knots(3, 1_000),
            geomdl_fn=lambda: geomdl_kv.generate(3, 1_000),
            verify_fn=lambda a, b, _: (_max_abs_err(a, b), None),
        )
    )

    # 2. Eq. 9.8 knot averaging
    params_np = np.linspace(0.0, 1.0, 1_000, dtype=np.float64)
    params_list = params_np.tolist()
    cases.append(
        BenchCase(
            suite="layer0_knot_param",
            name="average_knots_1k",
            description="Eq. 9.8 average_knots (p=3, 1,000 params)",
            n_items=1_000,
            unit="params",
            rtgeomdl_fn=lambda: rtgeomdl.average_knots(3, params_np),
            geomdl_fn=lambda: geomdl_fitting.compute_knot_vector(3, 1_000, params_list),
            verify_fn=lambda a, b, _: (_max_abs_err(a, b), None),
        )
    )

    # 3. 3D curve parameterization (chord & centripetal, 10,000 points)
    rng = np.random.default_rng(202)
    t = np.linspace(0.0, 8.0 * math.pi, 10_000, dtype=np.float64)
    pts_3d = np.ascontiguousarray(
        np.column_stack(
            [
                np.cos(t) + 0.02 * rng.standard_normal(t.size),
                np.sin(t) + 0.02 * rng.standard_normal(t.size),
                t * 0.1,
            ]
        ),
        dtype=np.float64,
    )
    pts_3d_list = pts_3d.tolist()

    for method, centripetal in [("chord", False), ("centripetal", True)]:
        cases.append(
            BenchCase(
                suite="layer0_knot_param",
                name=f"param_curve_{method}_10k",
                description=f"parameterize_points ({method}, 3D, 10,000 pts)",
                n_items=10_000,
                unit="pts",
                rtgeomdl_fn=lambda m=method: rtgeomdl.parameterize_points(pts_3d, m),
                geomdl_fn=lambda c=centripetal: geomdl_fitting.compute_params_curve(
                    pts_3d_list, centripetal=c
                ),
                verify_fn=lambda a, b, _: (_max_abs_err(a, b), None),
            )
        )

    # 4. A9.3 SurfMeshParams on a non-degenerate 100x100 3D grid (avoids geomdl collapsed-pole bug)
    nu, nv = 100, 100
    uu = np.linspace(0.0, 2.0, nu, dtype=np.float64)
    vv = np.linspace(0.0, 2.0, nv, dtype=np.float64)
    ug, vg = np.meshgrid(uu, vv, indexing="ij")
    grid_3d = np.ascontiguousarray(
        np.stack([ug, vg, 0.3 * np.sin(2.0 * ug) * np.cos(2.0 * vg)], axis=-1),
        dtype=np.float64,
    )
    # geomdl compute_params_surface expects flat u-major list of points: index = v + size_v * u
    grid_flat_list = grid_3d.reshape(nu * nv, 3).tolist()

    def verify_grid(rt_out: Any, g_out: Any, _: Any) -> tuple[float, Optional[float]]:
        uk_rt, vk_rt = rt_out
        uk_g, vk_g = g_out
        return max(_max_abs_err(uk_rt, uk_g), _max_abs_err(vk_rt, vk_g)), None

    cases.append(
        BenchCase(
            suite="layer0_knot_param",
            name="a9_3_param_grid_100x100",
            description="A9.3 parameterize_grid (chord, 3D, 100x100 grid)",
            n_items=nu * nv,
            unit="pts",
            rtgeomdl_fn=lambda: rtgeomdl.parameterize_grid(grid_3d, "chord"),
            geomdl_fn=lambda: geomdl_fitting.compute_params_surface(  # oracle-ok: non-degenerate 100x100 grid
                grid_flat_list, nu, nv, centripetal=False
            ),
            verify_fn=verify_grid,
        )
    )

    return cases


def build_curve_ders_suite() -> list[BenchCase]:
    cases: list[BenchCase] = []

    def verify_ders(rt_out: Any, g_out: Any, sp_out: Any) -> tuple[float, Optional[float]]:
        err_g = _max_abs_err(rt_out, g_out)
        err_sp = _max_abs_err(rt_out, sp_out) if sp_out is not None else None
        return err_g, err_sp

    # 1. 3D Rational Cubic NURBS derivatives up to order 3 (1,000 and 10,000 points)
    rt_rat3, g_rat3, _, _ = _make_3d_curve_fixture(degree=3, num_ctrlpts=64, rational=True, seed=301)
    for n, full_only in [(1_000, False), (10_000, True)]:
        u_np = np.linspace(0.0, 1.0, n, dtype=np.float64)
        u_list = u_np.tolist()
        cases.append(
            BenchCase(
                suite="curve_ders",
                name=f"rational_3d_p3_ders3_n{n}",
                description=f"3D rational NURBS (p=3, 64 ctrlpts) eval_ders_batch({n:,}, order=3)",
                n_items=n,
                unit="pts",
                rtgeomdl_fn=lambda c=rt_rat3, u=u_np: c.eval_ders_batch(u, 3),
                geomdl_fn=lambda c=g_rat3, u=u_list: [c.derivatives(t, order=3) for t in u],
                scipy_fn=None,
                scipy_note="unsupported (rational)",
                verify_fn=verify_ders,
                atol=1e-8,
                full_only=full_only,
            )
        )

    # 2. 3D Non-Rational Cubic B-Spline derivatives up to order 3 vs geomdl & SciPy
    rt_bs3, g_bs3, sp_bs3, _ = _make_3d_curve_fixture(degree=3, num_ctrlpts=64, rational=False, seed=302)
    sp_d = [sp_bs3.derivative(k) for k in range(4)]
    for n, full_only in [(1_000, False), (10_000, True)]:
        u_np = np.linspace(0.0, 1.0, n, dtype=np.float64)
        u_list = u_np.tolist()
        cases.append(
            BenchCase(
                suite="curve_ders",
                name=f"bspline_3d_p3_ders3_n{n}",
                description=f"3D B-spline (p=3, 64 ctrlpts) eval_ders_batch({n:,}, order=3)",
                n_items=n,
                unit="pts",
                rtgeomdl_fn=lambda c=rt_bs3, u=u_np: c.eval_ders_batch(u, 3),
                geomdl_fn=lambda c=g_bs3, u=u_list: [c.derivatives(t, order=3) for t in u],
                scipy_fn=lambda d=sp_d, u=u_np: np.stack([fn(u) for fn in d], axis=1),
                scipy_note="native",
                verify_fn=verify_ders,
                atol=1e-8,
                full_only=full_only,
            )
        )

    return cases


SUITE_BUILDERS: dict[str, Callable[[], list[BenchCase]]] = {
    "curve_eval": build_curve_eval_suite,
    "curve_ders": build_curve_ders_suite,
    "layer0_basis": build_layer0_basis_suite,
    "layer0_knot_param": build_layer0_knot_param_suite,
    # Future phases plug in here:
    # "curve_ops": build_curve_ops_suite,           # Phase 4 (A5.1..A5.11, A12.1)
    # "fitting": build_fitting_suite,               # Phase 6 (A9.1, A9.2, A9.7, ...)
    # "rational_fitting": build_rational_fit_suite, # Phase 7 (LM / VarPro / Rational)
    # "surface_eval": build_surface_eval_suite,     # Phase 8 (A3.5, A3.6, A4.3, A4.4)
}


def collect_environment_info() -> dict[str, Any]:
    import geomdl

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu_count": os.cpu_count(),
        "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS", "auto"),
        "python": platform.python_version(),
        "rtgeomdl": rtgeomdl.__version__,
        "geomdl": getattr(geomdl, "__version__", "unknown"),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def _fmt_ms(ms: Optional[float]) -> str:
    if ms is None:
        return "—"
    if ms < 0.01:
        return f"{ms * 1_000.0:.2f} µs"
    if ms < 10.0:
        return f"{ms:.3f} ms"
    return f"{ms:.2f} ms"


def _fmt_speedup(x: Optional[float]) -> str:
    if x is None:
        return "—"
    if x >= 100.0:
        return f"{x:,.0f}x"
    if x >= 10.0:
        return f"{x:.1f}x"
    return f"{x:.2f}x"


def format_markdown(env: dict[str, Any], results: list[BenchResult]) -> str:
    lines = [
        "# `rtgeomdl` vs `geomdl` Benchmark Results",
        "",
        f"- **Date (UTC):** `{env['timestamp_utc']}`",
        f"- **Platform:** `{env['os']}` ({env['cpu_count']} logical cores, `RAYON_NUM_THREADS={env['rayon_num_threads']}`)",
        f"- **Versions:** `rtgeomdl {env['rtgeomdl']}` · `geomdl {env['geomdl']}` · `numpy {env['numpy']}` · `scipy {env['scipy']}` · `Python {env['python']}`",
        "",
        "| Suite | Benchmark | `rtgeomdl` (median) | `geomdl` (median) | Speedup vs `geomdl` | `scipy` (median) | vs `scipy` | Max Abs Err |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        if r.scipy_ms is not None:
            suffix = "*" if r.scipy_note == "homog*" else ""
            sp_col = f"{_fmt_ms(r.scipy_ms)}{suffix}"
        else:
            sp_col = r.scipy_note
        sp_spd = _fmt_speedup(r.speedup_vs_scipy)
        worst_err = max(r.max_err_geomdl, r.max_err_scipy) if r.max_err_scipy is not None else r.max_err_geomdl
        err_str = f"{worst_err:.2e}" + ("" if r.parity_ok else " FAIL")
        lines.append(
            f"| `{r.suite}` | {r.description} | {_fmt_ms(r.rtgeomdl_ms)} | {_fmt_ms(r.geomdl_ms)} "
            f"| **{_fmt_speedup(r.speedup_vs_geomdl)}** | {sp_col} | {sp_spd} | `{err_str}` |"
        )
    lines.append("")
    lines.append(
        "> `*` `scipy.interpolate.BSpline` does not natively support rational NURBS; "
        "rational timings use the standard `(d+1)`-D homogeneous coordinate lifting `P^w = (w*P, w)` "
        "followed by perspective division."
    )
    lines.append("")
    return "\n".join(lines)


def run_benchmarks(args: argparse.Namespace) -> tuple[dict[str, Any], list[BenchResult]]:
    selected_suites = (
        list(SUITE_BUILDERS.keys())
        if "all" in args.suite
        else [s for s in args.suite if s in SUITE_BUILDERS]
    )

    cases: list[BenchCase] = []
    for s in selected_suites:
        cases.extend(SUITE_BUILDERS[s]())

    if not args.full:
        cases = [c for c in cases if not c.full_only]
    if args.filter:
        needle = args.filter.lower()
        cases = [c for c in cases if needle in c.name.lower() or needle in c.description.lower()]

    if not cases:
        print("No benchmark cases matched selection.", file=sys.stderr)
        sys.exit(2)

    if args.quick:
        timing_kwargs = dict(warmup=1, min_rounds=3, max_rounds=10, target_total_s=0.08, max_wall_s=1.5)
    elif args.full:
        timing_kwargs = dict(warmup=3, min_rounds=7, max_rounds=40, target_total_s=0.40, max_wall_s=8.0)
    else:
        timing_kwargs = dict(warmup=2, min_rounds=5, max_rounds=25, target_total_s=0.20, max_wall_s=3.5)

    env = collect_environment_info()
    print(
        f"rtgeomdl {env['rtgeomdl']} vs geomdl {env['geomdl']} | "
        f"{env['os']} ({env['cpu_count']} cores, RAYON={env['rayon_num_threads']}) | "
        f"Python {env['python']}"
    )
    print("-" * 116)
    print(
        f"{'Benchmark':<48} {'rtgeomdl':>11} {'geomdl':>11} {'vs geomdl':>10} "
        f"{'scipy':>12} {'vs scipy':>9} {'max_err':>10}"
    )
    print("-" * 116)

    results: list[BenchResult] = []
    any_parity_fail = False

    for case in cases:
        # 1. Verify numerical parity first (before timing)
        max_err_g = float("nan")
        max_err_sp: Optional[float] = None
        parity_ok = True
        if not args.no_verify:
            rt_out = case.rtgeomdl_fn()
            g_out = case.geomdl_fn()
            sp_out = case.scipy_fn() if case.scipy_fn is not None else None
            max_err_g, max_err_sp = case.verify_fn(rt_out, g_out, sp_out)
            parity_ok = max_err_g <= case.atol and (max_err_sp is None or max_err_sp <= case.atol)
            if not parity_ok:
                any_parity_fail = True

        # 2. Measure rtgeomdl, geomdl, and optional scipy
        rt_stats = measure(case.rtgeomdl_fn, **timing_kwargs)
        g_stats = measure(case.geomdl_fn, **timing_kwargs)
        sp_stats = measure(case.scipy_fn, **timing_kwargs) if case.scipy_fn is not None else None

        speedup_g = g_stats.median_ms / rt_stats.median_ms
        speedup_sp = (sp_stats.median_ms / rt_stats.median_ms) if sp_stats is not None else None

        res = BenchResult(
            suite=case.suite,
            name=case.name,
            description=case.description,
            n_items=case.n_items,
            unit=case.unit,
            rtgeomdl_ms=rt_stats.median_ms,
            rtgeomdl_min_ms=rt_stats.min_ms,
            rtgeomdl_p95_ms=rt_stats.p95_ms,
            geomdl_ms=g_stats.median_ms,
            geomdl_min_ms=g_stats.min_ms,
            geomdl_p95_ms=g_stats.p95_ms,
            speedup_vs_geomdl=speedup_g,
            scipy_ms=sp_stats.median_ms if sp_stats is not None else None,
            speedup_vs_scipy=speedup_sp,
            scipy_note=case.scipy_note,
            max_err_geomdl=max_err_g,
            max_err_scipy=max_err_sp,
            parity_ok=parity_ok,
        )
        results.append(res)

        if res.scipy_ms is not None:
            suffix = "*" if res.scipy_note == "homog*" else ""
            sp_disp = f"{_fmt_ms(res.scipy_ms)}{suffix}"
        else:
            sp_disp = "N/A"
        worst_err = (
            max(max_err_g, max_err_sp) if max_err_sp is not None else max_err_g
        )
        err_disp = "skipped" if args.no_verify else f"{worst_err:.1e}" + ("" if parity_ok else "!")
        print(
            f"{case.name:<48} {_fmt_ms(res.rtgeomdl_ms):>11} {_fmt_ms(res.geomdl_ms):>11} "
            f"{_fmt_speedup(speedup_g):>10} {sp_disp:>12} {_fmt_speedup(speedup_sp):>9} {err_disp:>10}"
        )

    print("-" * 116)
    if any(r.scipy_note == "homog*" for r in results):
        print(
            "* scipy.interpolate.BSpline has no native rational NURBS; rational cases use "
            "(d+1)D homogeneous lifting + perspective divide."
        )
    if any_parity_fail:
        print("WARNING: One or more benchmarks exceeded numerical parity tolerance!", file=sys.stderr)

    return env, results


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark rtgeomdl against geomdl (and scipy.interpolate where supported)."
    )
    parser.add_argument(
        "--suite",
        nargs="+",
        default=["all"],
        choices=["all", *SUITE_BUILDERS.keys()],
        help="Benchmark suite(s) to run (default: all).",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default=None,
        help="Run only benchmarks whose name or description contains this substring.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="Fast mode with fewer rounds.")
    mode.add_argument(
        "--full",
        action="store_true",
        help="Full mode including 100,000-point sweeps and tighter statistical bounds.",
    )
    parser.add_argument("--no-verify", action="store_true", help="Skip numerical parity verification.")
    parser.add_argument("--json", type=Path, default=None, help="Write structured JSON output to path.")
    parser.add_argument("--markdown", type=Path, default=None, help="Write Markdown table output to path.")
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    env, results = run_benchmarks(args)

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"environment": env, "results": [asdict(r) for r in results]}
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON results to {args.json}")

    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(format_markdown(env, results), encoding="utf-8")
        print(f"Wrote Markdown report to {args.markdown}")

    return 0 if all(r.parity_ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
