#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gc
import html
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from geomdl import (
    BSpline as G_BSpline,
    NURBS as G_NURBS,
    fitting as geomdl_fitting,
    helpers as geomdl_helpers,
    knotvector as geomdl_kv,
    operations as geomdl_ops,
)
from scipy.interpolate import BSpline, NdBSpline, make_interp_spline, make_lsq_spline
from scipy.optimize import least_squares, minimize, minimize_scalar

import rtgeomdl

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bench_geomdl import (
    _eval_scipy_homogeneous,
    _make_3d_curve_fixture,
    _max_abs_err,
    collect_environment_info,
)


@dataclass
class InterleavedStats:
    median_ms: float
    min_ms: float
    p95_ms: float
    max_ms: float
    rounds: int


def _numpy_centripetal_params(pts: np.ndarray) -> np.ndarray:
    diffs = np.diff(pts, axis=0)
    seg = np.sqrt(np.linalg.norm(diffs, axis=1))
    total = float(np.sum(seg))
    u = np.empty(pts.shape[0], dtype=np.float64)
    u[0] = 0.0
    u[1:] = np.cumsum(seg) / total
    u[-1] = 1.0
    return u


def _numpy_average_knots(p: int, u: np.ndarray) -> np.ndarray:
    n = u.shape[0]
    kv = np.empty(n + p + 1, dtype=np.float64)
    kv[: p + 1] = 0.0
    kv[n:] = 1.0
    if n > p + 1:
        kv[p + 1 : n] = np.convolve(u[1 : n - 1], np.full(p, 1.0 / p), mode="valid")
    return kv


def _numpy_approx_knots(p: int, n_ctrl: int, u: np.ndarray) -> np.ndarray:
    m = u.shape[0]
    kv = np.empty(n_ctrl + p + 1, dtype=np.float64)
    kv[: p + 1] = 0.0
    kv[n_ctrl:] = 1.0
    num_internal = n_ctrl - p - 1
    if num_internal > 0:
        d = m / float(n_ctrl - p)
        j = np.arange(1, num_internal + 1, dtype=np.float64)
        jd = j * d
        i = np.floor(jd).astype(np.int64)
        alpha = jd - i
        kv[p + 1 : n_ctrl] = (1.0 - alpha) * u[i - 1] + alpha * u[i]
    return kv


def _numpy_surface_centripetal_params(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nu, nv, _ = grid.shape
    du_seg = np.sqrt(np.linalg.norm(np.diff(grid, axis=0), axis=-1))
    du_tot = np.sum(du_seg, axis=0)
    u_cols = np.zeros((nu, nv), dtype=np.float64)
    u_cols[1:] = np.cumsum(du_seg, axis=0) / du_tot[None, :]
    u_cols[-1] = 1.0
    uk = np.mean(u_cols, axis=1)
    uk[0] = 0.0
    uk[-1] = 1.0

    dv_seg = np.sqrt(np.linalg.norm(np.diff(grid, axis=1), axis=-1))
    dv_tot = np.sum(dv_seg, axis=1)
    v_rows = np.zeros((nu, nv), dtype=np.float64)
    v_rows[:, 1:] = np.cumsum(dv_seg, axis=1) / dv_tot[:, None]
    v_rows[:, -1] = 1.0
    vl = np.mean(v_rows, axis=0)
    vl[0] = 0.0
    vl[-1] = 1.0
    return uk, vl


def _make_3d_surface_fixture(
    degree_u: int,
    degree_v: int,
    nu: int,
    nv: int,
    *,
    rational: bool,
    seed: int = 801,
) -> tuple[rtgeomdl.NurbsSurface, Any, np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    u_lin = np.linspace(0.0, 4.0, nu, dtype=np.float64)
    v_lin = np.linspace(0.0, 4.0, nv, dtype=np.float64)
    uu, vv = np.meshgrid(u_lin, v_lin, indexing="ij")
    z = np.sin(uu) * np.cos(vv) + 0.15 * np.sin(2.0 * uu + vv) + rng.normal(0.0, 0.02, (nu, nv))
    cp = np.ascontiguousarray(np.stack([uu, vv, z], axis=-1), dtype=np.float64)
    kv_u = rtgeomdl.generate_uniform_knots(degree_u, nu)
    kv_v = rtgeomdl.generate_uniform_knots(degree_v, nv)
    if rational:
        w = np.ascontiguousarray(1.0 + 0.35 * np.sin(uu + 0.7 * vv) + 0.1 * rng.uniform(-1.0, 1.0, (nu, nv)), dtype=np.float64)
        rt_srf = rtgeomdl.NurbsSurface(degree_u, degree_v, cp, kv_u, kv_v, w)
        g_srf = G_NURBS.Surface()
        g_srf.degree_u = degree_u
        g_srf.degree_v = degree_v
        g_srf.ctrlpts_size_u = nu
        g_srf.ctrlpts_size_v = nv
        cpw = np.concatenate([cp * w[..., None], w[..., None]], axis=-1)
        g_srf.ctrlptsw = cpw.reshape(-1, 4).tolist()
        g_srf.knotvector_u = kv_u.tolist()
        g_srf.knotvector_v = kv_v.tolist()
        return rt_srf, g_srf, cp, w, kv_u, kv_v

    rt_srf = rtgeomdl.NurbsSurface(degree_u, degree_v, cp, kv_u, kv_v)
    g_srf = G_BSpline.Surface()
    g_srf.degree_u = degree_u
    g_srf.degree_v = degree_v
    g_srf.set_ctrlpts(cp.reshape(-1, 3).tolist(), nu, nv)
    g_srf.knotvector_u = kv_u.tolist()
    g_srf.knotvector_v = kv_v.tolist()
    return rt_srf, g_srf, cp, None, kv_u, kv_v


def _stats_from_samples(samples_s: list[float]) -> InterleavedStats:
    arr_ms = np.sort(np.asarray(samples_s, dtype=np.float64) * 1_000.0)
    return InterleavedStats(
        median_ms=float(np.median(arr_ms)),
        min_ms=float(arr_ms[0]),
        p95_ms=float(np.percentile(arr_ms, 95)),
        max_ms=float(arr_ms[-1]),
        rounds=int(arr_ms.size),
    )


def _measure_interleaved(
    fns: dict[str, Callable[[], Any]],
    warmup: int,
    min_rounds: int,
    max_rounds: int,
    target_total_s: float,
    max_wall_s: float,
) -> tuple[dict[str, InterleavedStats], dict[str, Any]]:
    keys = list(fns.keys())
    last_outputs: dict[str, Any] = {}
    for _ in range(warmup):
        for k in keys:
            last_outputs[k] = fns[k]()

    samples: dict[str, list[float]] = {k: [] for k in keys}
    wall_start = time.perf_counter()
    for r in range(max_rounds):
        order = keys if (r % 2 == 0) else list(reversed(keys))
        for k in order:
            was_enabled = gc.isenabled()
            gc.disable()
            try:
                t0 = time.perf_counter()
                out = fns[k]()
                dt = time.perf_counter() - t0
            finally:
                if was_enabled:
                    gc.enable()
            samples[k].append(dt)
            last_outputs[k] = out
        elapsed_wall = time.perf_counter() - wall_start
        if r + 1 >= min_rounds:
            rt_total = sum(samples[keys[0]])
            if rt_total >= target_total_s or elapsed_wall >= max_wall_s:
                break

    return {k: _stats_from_samples(v) for k, v in samples.items()}, last_outputs


@dataclass
class ScalePoint:
    n: int
    n_label: str
    rtgeomdl_ms: float
    rtgeomdl_min_ms: float
    rtgeomdl_p95_ms: float
    geomdl_ms: Optional[float]
    geomdl_min_ms: Optional[float]
    geomdl_p95_ms: Optional[float]
    geomdl_skipped_reason: Optional[str]
    scipy_ms: Optional[float]
    scipy_min_ms: Optional[float]
    scipy_p95_ms: Optional[float]
    speedup_vs_geomdl: Optional[float]
    speedup_vs_scipy: Optional[float]
    max_err_geomdl: Optional[float]
    max_err_scipy: Optional[float]
    parity_ok: bool


@dataclass
class AlgoScalingResult:
    algo_id: str
    suite: str
    title: str
    subtitle: str
    x_label: str
    scipy_label: Optional[str]
    points: list[ScalePoint] = field(default_factory=list)


@dataclass
class AlgoSpec:
    algo_id: str
    suite: str
    title: str
    subtitle: str
    x_label: str
    sizes: list[int]
    quick_sizes: list[int]
    scipy_label: Optional[str]
    atol: float
    build_case: Callable[
        [int],
        tuple[
            str,
            Callable[[], Any],
            Optional[Callable[[], Any]],
            Optional[Callable[[], Any]],
            Callable[[Any, Any, Any], tuple[Optional[float], Optional[float]]],
        ],
    ]
    grid_square: bool = False


def _fmt_n_short(n: int) -> str:
    if n >= 1_000_000:
        v = n / 1_000_000
        return f"{v:g}M"
    if n >= 1_000:
        v = n / 1_000
        return f"{v:g}K"
    return str(n)


def _fmt_latency(ms: float) -> str:
    if ms < 0.001:
        return f"{ms * 1_000_000:.0f} ns"
    if ms < 1.0:
        val = ms * 1_000.0
        return f"{val:.0f} µs" if val >= 10 else f"{val:.1f} µs"
    if ms < 1_000.0:
        return f"{ms:.0f} ms" if ms >= 10 else f"{ms:.1f} ms"
    s = ms / 1_000.0
    return f"{s:.0f} s" if s >= 10 else f"{s:.1f} s"


def _fmt_speedup(x: Optional[float]) -> str:
    if x is None:
        return "—"
    if x >= 100.0:
        return f"{x:,.0f}×"
    if x >= 10.0:
        return f"{x:.1f}×"
    return f"{x:.2f}×"


def _verify_std(rt_out: Any, g_out: Any, sp_out: Any) -> tuple[Optional[float], Optional[float]]:
    err_g = _max_abs_err(rt_out, g_out) if g_out is not None else None
    err_sp = _max_abs_err(rt_out, sp_out) if sp_out is not None else None
    return err_g, err_sp


def build_algo_specs() -> list[AlgoSpec]:
    specs: list[AlgoSpec] = []

    rt_rat3, g_rat3, sp_rat3, _ = _make_3d_curve_fixture(3, 64, rational=True, seed=101)
    rt_bs3, g_bs3, sp_bs3, _ = _make_3d_curve_fixture(3, 64, rational=False, seed=102)
    rt_rat5, g_rat5, sp_rat5, _ = _make_3d_curve_fixture(5, 128, rational=True, seed=103)
    sp_bs3_d = [sp_bs3.derivative(k) for k in range(4)]

    def make_rat3_eval(n: int):
        u_np = np.linspace(0.0, 1.0, n, dtype=np.float64)
        u_list = u_np.tolist()
        return (
            _fmt_n_short(n),
            lambda: rt_rat3.eval_batch(u_np),
            lambda: g_rat3.evaluate_list(u_list),
            lambda: _eval_scipy_homogeneous(sp_rat3, u_np),
            _verify_std,
        )

    specs.append(
        AlgoSpec(
            algo_id="rational_3d_p3_eval",
            suite="curve_eval",
            title="3D Rational NURBS Evaluation (A4.1)",
            subtitle="degree=3, 64 ctrlpts · eval_batch(N) · SciPy via (d+1)D homogeneous lift*",
            x_label="Evaluation Points (N)",
            sizes=[10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000],
            quick_sizes=[10, 100, 1_000, 10_000, 100_000],
            scipy_label="scipy.BSpline (homog*)",
            atol=1e-9,
            build_case=make_rat3_eval,
        )
    )

    def make_bs3_eval(n: int):
        u_np = np.linspace(0.0, 1.0, n, dtype=np.float64)
        u_list = u_np.tolist()
        return (
            _fmt_n_short(n),
            lambda: rt_bs3.eval_batch(u_np),
            lambda: g_bs3.evaluate_list(u_list),
            lambda: sp_bs3(u_np),
            _verify_std,
        )

    specs.append(
        AlgoSpec(
            algo_id="bspline_3d_p3_eval",
            suite="curve_eval",
            title="3D Non-Rational B-Spline Evaluation (A3.1)",
            subtitle="degree=3, 64 ctrlpts · eval_batch(N) · native 1:1 parity with SciPy",
            x_label="Evaluation Points (N)",
            sizes=[10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000],
            quick_sizes=[10, 100, 1_000, 10_000, 100_000],
            scipy_label="scipy.BSpline (native)",
            atol=1e-9,
            build_case=make_bs3_eval,
        )
    )

    def make_rat5_eval(n: int):
        u_np = np.linspace(0.0, 1.0, n, dtype=np.float64)
        u_list = u_np.tolist()
        return (
            _fmt_n_short(n),
            lambda: rt_rat5.eval_batch(u_np),
            lambda: g_rat5.evaluate_list(u_list),
            lambda: _eval_scipy_homogeneous(sp_rat5, u_np),
            _verify_std,
        )

    specs.append(
        AlgoSpec(
            algo_id="rational_3d_p5_eval",
            suite="curve_eval",
            title="3D High-Degree Rational NURBS Evaluation (p=5)",
            subtitle="degree=5, 128 ctrlpts · eval_batch(N) · aerospace/CAM surface-section grade",
            x_label="Evaluation Points (N)",
            sizes=[10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000],
            quick_sizes=[10, 100, 1_000, 10_000, 100_000],
            scipy_label="scipy.BSpline (homog*)",
            atol=1e-9,
            build_case=make_rat5_eval,
        )
    )

    def make_rat3_ders(n: int):
        u_np = np.linspace(0.0, 1.0, n, dtype=np.float64)
        u_list = u_np.tolist()
        return (
            _fmt_n_short(n),
            lambda: rt_rat3.eval_ders_batch(u_np, 3),
            lambda: [g_rat3.derivatives(t, order=3) for t in u_list],
            None,
            _verify_std,
        )

    specs.append(
        AlgoSpec(
            algo_id="rational_3d_p3_ders3",
            suite="curve_ders",
            title="3D Rational Curve Derivatives up to 3rd Order (A4.2)",
            subtitle="degree=3, 64 ctrlpts, order=3 (pos, tangent, curvature, jerk) · eval_ders_batch(N)",
            x_label="Evaluation Points (N)",
            sizes=[10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000],
            quick_sizes=[10, 100, 1_000, 10_000, 100_000],
            scipy_label=None,
            atol=1e-7,
            build_case=make_rat3_ders,
        )
    )

    def make_bs3_ders(n: int):
        u_np = np.linspace(0.0, 1.0, n, dtype=np.float64)
        u_list = u_np.tolist()
        return (
            _fmt_n_short(n),
            lambda: rt_bs3.eval_ders_batch(u_np, 3),
            lambda: [g_bs3.derivatives(t, order=3) for t in u_list],
            lambda: np.stack([fn(u_np) for fn in sp_bs3_d], axis=1),
            _verify_std,
        )

    specs.append(
        AlgoSpec(
            algo_id="bspline_3d_p3_ders3",
            suite="curve_ders",
            title="3D B-Spline Derivatives up to 3rd Order (A3.2)",
            subtitle="degree=3, 64 ctrlpts, order=3 · eval_ders_batch(N) vs geomdl & SciPy derivative(0..3)",
            x_label="Evaluation Points (N)",
            sizes=[10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000],
            quick_sizes=[10, 100, 1_000, 10_000, 100_000],
            scipy_label="scipy.BSpline.derivative(0..3)",
            atol=1e-7,
            build_case=make_bs3_ders,
        )
    )

    p_b = 3
    n_ctrl_b = 200
    n_idx_b = n_ctrl_b - 1
    kv_b_np = rtgeomdl.generate_uniform_knots(p_b, n_ctrl_b)
    kv_b_list = kv_b_np.tolist()

    def make_a2_1(n: int):
        uq = np.linspace(0.0, 1.0, n, dtype=np.float64).tolist()
        return (
            _fmt_n_short(n),
            lambda: [rtgeomdl.find_span(n_idx_b, p_b, u, kv_b_np) for u in uq],
            lambda: [geomdl_helpers.find_span_binsearch(p_b, kv_b_list, n_ctrl_b, u) for u in uq],
            None,
            _verify_std,
        )

    specs.append(
        AlgoSpec(
            algo_id="a2_1_find_span",
            suite="layer0_basis",
            title="A2.1 Binary Knot Span Search (find_span)",
            subtitle="degree=3, 200 ctrlpts · N Python-loop queries (includes PyO3 per-call overhead)",
            x_label="Queries (N)",
            sizes=[10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000],
            quick_sizes=[10, 100, 1_000, 10_000],
            scipy_label=None,
            atol=1e-12,
            build_case=make_a2_1,
        )
    )

    def make_a2_2(n: int):
        uq = np.linspace(0.0, 1.0, n, dtype=np.float64).tolist()
        sp_list = [rtgeomdl.find_span(n_idx_b, p_b, u, kv_b_np) for u in uq]
        return (
            _fmt_n_short(n),
            lambda: [rtgeomdl.basis_funs(s, u, p_b, kv_b_np) for s, u in zip(sp_list, uq)],
            lambda: [geomdl_helpers.basis_function(p_b, kv_b_list, s, u) for s, u in zip(sp_list, uq)],
            None,
            _verify_std,
        )

    specs.append(
        AlgoSpec(
            algo_id="a2_2_basis_funs",
            suite="layer0_basis",
            title="A2.2 Cox-de Boor Basis Functions (basis_funs)",
            subtitle="degree=3, 200 ctrlpts · N Python-loop queries",
            x_label="Queries (N)",
            sizes=[10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000],
            quick_sizes=[10, 100, 1_000, 10_000],
            scipy_label=None,
            atol=1e-12,
            build_case=make_a2_2,
        )
    )

    def make_a2_3(n: int):
        uq = np.linspace(0.0, 1.0, n, dtype=np.float64).tolist()
        sp_list = [rtgeomdl.find_span(n_idx_b, p_b, u, kv_b_np) for u in uq]
        return (
            _fmt_n_short(n),
            lambda: [rtgeomdl.ders_basis_funs(s, u, p_b, 3, kv_b_np) for s, u in zip(sp_list, uq)],
            lambda: [
                geomdl_helpers.basis_function_ders(p_b, kv_b_list, s, u, 3)
                for s, u in zip(sp_list, uq)
            ],
            None,
            _verify_std,
        )

    specs.append(
        AlgoSpec(
            algo_id="a2_3_ders_basis_funs",
            suite="layer0_basis",
            title="A2.3 Basis Functions & Derivatives (ders_basis_funs)",
            subtitle="degree=3, order=3 · N queries (collocation & fairness matrix assembly primitive)",
            x_label="Queries (N)",
            sizes=[10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000],
            quick_sizes=[10, 100, 1_000, 10_000],
            scipy_label=None,
            atol=1e-10,
            build_case=make_a2_3,
        )
    )

    def make_a2_4(n: int):
        uq = np.linspace(0.05, 0.95, n, dtype=np.float64).tolist()
        iq = [rtgeomdl.find_span(n_idx_b, p_b, u, kv_b_np) - 1 for u in uq]
        return (
            _fmt_n_short(n),
            lambda: [rtgeomdl.one_basis_fun(p_b, kv_b_np, i, u) for i, u in zip(iq, uq)],
            lambda: [geomdl_helpers.basis_function_one(p_b, kv_b_list, i, u) for i, u in zip(iq, uq)],
            None,
            _verify_std,
        )

    specs.append(
        AlgoSpec(
            algo_id="a2_4_one_basis_fun",
            suite="layer0_basis",
            title="A2.4 Single Basis Function (one_basis_fun)",
            subtitle="degree=3, interior support queries · N queries",
            x_label="Queries (N)",
            sizes=[10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000],
            quick_sizes=[10, 100, 1_000, 10_000],
            scipy_label=None,
            atol=1e-12,
            build_case=make_a2_4,
        )
    )

    def make_a2_5(n: int):
        uq = np.linspace(0.05, 0.95, n, dtype=np.float64).tolist()
        iq = [rtgeomdl.find_span(n_idx_b, p_b, u, kv_b_np) - 1 for u in uq]
        return (
            _fmt_n_short(n),
            lambda: [rtgeomdl.ders_one_basis_fun(p_b, kv_b_np, i, u, 3) for i, u in zip(iq, uq)],
            lambda: [
                geomdl_helpers.basis_function_ders_one(p_b, kv_b_list, i, u, 3)
                for i, u in zip(iq, uq)
            ],
            None,
            _verify_std,
        )

    specs.append(
        AlgoSpec(
            algo_id="a2_5_ders_one_basis_fun",
            suite="layer0_basis",
            title="A2.5 Single Basis Derivatives (ders_one_basis_fun)",
            subtitle="degree=3, order=3, interior support · N queries",
            x_label="Queries (N)",
            sizes=[10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000],
            quick_sizes=[10, 100, 1_000, 10_000],
            scipy_label=None,
            atol=1e-10,
            build_case=make_a2_5,
        )
    )

    def make_gen_knots(n: int):
        return (
            _fmt_n_short(n),
            lambda: rtgeomdl.generate_uniform_knots(3, n),
            lambda: geomdl_kv.generate(3, n),
            None,
            _verify_std,
        )

    specs.append(
        AlgoSpec(
            algo_id="generate_uniform_knots",
            suite="layer0_knot_param",
            title="Uniform Clamped Knot Generation",
            subtitle="degree=3 · N control points (N + p + 1 knots)",
            x_label="Control Points (N)",
            sizes=[10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000],
            quick_sizes=[10, 100, 1_000, 10_000, 100_000],
            scipy_label=None,
            atol=1e-12,
            build_case=make_gen_knots,
        )
    )

    def make_avg_knots(n: int):
        p_np = np.linspace(0.0, 1.0, n, dtype=np.float64)
        p_list = p_np.tolist()
        return (
            _fmt_n_short(n),
            lambda: rtgeomdl.average_knots(3, p_np),
            lambda: geomdl_fitting.compute_knot_vector(3, n, p_list),
            None,
            _verify_std,
        )

    specs.append(
        AlgoSpec(
            algo_id="average_knots",
            suite="layer0_knot_param",
            title="Eq. 9.8 Knot Averaging (average_knots)",
            subtitle="degree=3 · N data parameters (global interpolation knot vector)",
            x_label="Data Parameters (N)",
            sizes=[10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000],
            quick_sizes=[10, 100, 1_000, 10_000, 100_000],
            scipy_label=None,
            atol=1e-12,
            build_case=make_avg_knots,
        )
    )

    def make_param_curve(n: int):
        rng = np.random.default_rng(202 + n)
        t = np.linspace(0.0, 8.0 * math.pi, n, dtype=np.float64)
        pts = np.ascontiguousarray(
            np.column_stack(
                [
                    np.cos(t) + 0.02 * rng.standard_normal(n),
                    np.sin(t) + 0.02 * rng.standard_normal(n),
                    t * 0.1,
                ]
            ),
            dtype=np.float64,
        )
        pts_list = pts.tolist()
        return (
            _fmt_n_short(n),
            lambda: rtgeomdl.parameterize_points(pts, "chord"),
            lambda: geomdl_fitting.compute_params_curve(pts_list, centripetal=False),
            None,
            _verify_std,
        )

    specs.append(
        AlgoSpec(
            algo_id="param_curve_chord",
            suite="layer0_knot_param",
            title="3D Chord-Length Curve Parameterization (Eq. 9.5)",
            subtitle="3D point cloud of N points · highlights O(N) Rust vs O(N^2) geomdl prefix sum",
            x_label="3D Points (N)",
            sizes=[10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000],
            quick_sizes=[10, 100, 1_000, 3_000, 10_000, 100_000],
            scipy_label=None,
            atol=1e-9,
            build_case=make_param_curve,
        )
    )

    def make_param_grid(side: int):
        uu = np.linspace(0.0, 2.0, side, dtype=np.float64)
        vv = np.linspace(0.0, 2.0, side, dtype=np.float64)
        ug, vg = np.meshgrid(uu, vv, indexing="ij")
        grid = np.ascontiguousarray(
            np.stack([ug, vg, 0.3 * np.sin(2.0 * ug) * np.cos(2.0 * vg)], axis=-1),
            dtype=np.float64,
        )
        grid_flat = grid.reshape(side * side, 3).tolist()

        def verify_grid(rt_out: Any, g_out: Any, _: Any) -> tuple[Optional[float], Optional[float]]:
            if g_out is None:
                return None, None
            uk_rt, vk_rt = rt_out
            uk_g, vk_g = g_out
            return max(_max_abs_err(uk_rt, uk_g), _max_abs_err(vk_rt, vk_g)), None

        return (
            f"{side}×{side}",
            lambda: rtgeomdl.parameterize_grid(grid, "chord"),
            lambda: geomdl_fitting.compute_params_surface(
                grid_flat, side, side, centripetal=False
            ),
            None,
            verify_grid,
        )

    specs.append(
        AlgoSpec(
            algo_id="a9_3_param_grid",
            suite="layer0_knot_param",
            title="A9.3 Surface Grid Parameterization (SurfMeshParams)",
            subtitle="3D tensor grid (s×s = N points) · industrial scan / terrain surface fitting input",
            x_label="Total Grid Points (N = s × s)",
            sizes=[10, 20, 32, 64, 100, 200, 316],
            quick_sizes=[10, 32, 100, 200, 316],
            scipy_label=None,
            atol=1e-9,
            build_case=make_param_grid,
            grid_square=True,
        )
    )

    def make_insert_knot(n_cp: int):
        rt_c, g_c, _, _ = _make_3d_curve_fixture(3, n_cp, rational=True, seed=201)
        u_ins = 0.37123
        kv_list = list(g_c.knotvector)
        pw_list = list(g_c.ctrlptsw)

        def verify_ins(rt_out: Any, g_out: Any, _: Any) -> tuple[Optional[float], Optional[float]]:
            if g_out is None:
                return None, None
            g_pw = np.asarray(g_out, dtype=np.float64)
            g_p = g_pw[:, :3] / g_pw[:, 3:4]
            return _max_abs_err(rt_out.ctrlpts, g_p), None

        return (
            _fmt_n_short(n_cp),
            lambda: rt_c.insert_knot(u_ins, 1),
            lambda: geomdl_helpers.knot_insertion(3, kv_list, pw_list, u_ins, num=1),
            None,
            verify_ins,
        )

    specs.append(
        AlgoSpec(
            algo_id="a5_1_insert_knot",
            suite="curve_ops",
            title="A5.1 Rational Knot Insertion (CurveKnotIns)",
            subtitle="3D rational cubic NURBS · insert_knot(u, 1) across N control points",
            x_label="Control Points (N)",
            sizes=[16, 64, 256, 1_000, 4_000, 16_000],
            quick_sizes=[16, 256, 4_000, 16_000],
            scipy_label=None,
            atol=1e-9,
            build_case=make_insert_knot,
        )
    )

    def make_refine_knots(n_cp: int):
        rt_c, g_c, _, _ = _make_3d_curve_fixture(3, n_cp, rational=True, seed=202)
        kv = rt_c.knots
        u_mid = 0.5 * (kv[3:-4] + kv[4:-3])
        x_ins = np.ascontiguousarray(
            np.sort(np.concatenate([np.repeat(u_mid, 3), np.repeat(kv[4:-4], 2)])),
            dtype=np.float64,
        )
        kv_list = list(g_c.knotvector)
        pw_list = list(g_c.ctrlptsw)

        def verify_ref(rt_out: Any, g_out: Any, _: Any) -> tuple[Optional[float], Optional[float]]:
            if g_out is None:
                return None, None
            g_cp, g_kv = g_out
            g_pw = np.asarray(g_cp, dtype=np.float64)
            g_p = g_pw[:, :3] / g_pw[:, 3:4]
            return max(_max_abs_err(rt_out.ctrlpts, g_p), _max_abs_err(rt_out.knots, g_kv)), None

        return (
            _fmt_n_short(n_cp),
            lambda: rt_c.refine_knots(x_ins),
            lambda: geomdl_helpers.knot_refinement(3, kv_list, pw_list, density=1),
            None,
            verify_ref,
        )

    specs.append(
        AlgoSpec(
            algo_id="a5_4_refine_knots",
            suite="curve_ops",
            title="A5.4 Rational Knot Refinement (RefineKnotVectCurve)",
            subtitle="3D rational cubic NURBS · density=1 midpoint + C0 refinement across N ctrlpts",
            x_label="Control Points (N)",
            sizes=[16, 64, 256, 1_000, 4_000, 16_000],
            quick_sizes=[16, 256, 4_000, 16_000],
            scipy_label=None,
            atol=1e-9,
            build_case=make_refine_knots,
        )
    )

    def make_decompose_bezier(n_cp: int):
        rt_c, g_c, _, _ = _make_3d_curve_fixture(3, n_cp, rational=True, seed=203)

        def verify_dec(rt_out: Any, g_out: Any, _: Any) -> tuple[Optional[float], Optional[float]]:
            if g_out is None:
                return None, None
            if len(rt_out) != len(g_out):
                return float(abs(len(rt_out) - len(g_out))), None
            worst = 0.0
            for idx in (0, len(rt_out) // 2, len(rt_out) - 1):
                worst = max(worst, _max_abs_err(rt_out[idx].ctrlpts, g_out[idx].ctrlpts))
            return worst, None

        return (
            _fmt_n_short(n_cp),
            lambda: rt_c.decompose_bezier(),
            lambda: geomdl_ops.decompose_curve(g_c),
            None,
            verify_dec,
        )

    specs.append(
        AlgoSpec(
            algo_id="a5_6_decompose_bezier",
            suite="curve_ops",
            title="A5.6 Bézier Decomposition (DecomposeCurve)",
            subtitle="3D rational cubic NURBS · split into rational Bézier segments across N ctrlpts",
            x_label="Control Points (N)",
            sizes=[16, 64, 256, 1_000, 4_000, 16_000],
            quick_sizes=[16, 256, 4_000, 16_000],
            scipy_label=None,
            atol=1e-9,
            build_case=make_decompose_bezier,
        )
    )

    def make_elevate_degree(n_cp: int):
        rt_c, _, _, _ = _make_3d_curve_fixture(3, n_cp, rational=True, seed=204)
        u_chk = np.linspace(0.0, 1.0, 41, dtype=np.float64)
        ref_pts = rt_c.eval_batch(u_chk)

        def verify_elev(rt_out: Any, _: Any, __: Any) -> tuple[Optional[float], Optional[float]]:
            return _max_abs_err(rt_out.eval_batch(u_chk), ref_pts), None

        return (
            _fmt_n_short(n_cp),
            lambda: rt_c.elevate_degree(2),
            None,
            None,
            verify_elev,
        )

    specs.append(
        AlgoSpec(
            algo_id="a5_9_elevate_degree",
            suite="curve_ops",
            title="A5.9 Rational Degree Elevation (p=3 → p=5)",
            subtitle="3D rational NURBS · geomdl excluded (broken multi-span oracle) · eval invariance verified",
            x_label="Control Points (N)",
            sizes=[16, 64, 256, 1_000, 4_000, 16_000],
            quick_sizes=[16, 256, 4_000, 16_000],
            scipy_label=None,
            atol=1e-9,
            build_case=make_elevate_degree,
        )
    )

    def make_project_points(n_pts: int):
        rng = np.random.default_rng(301)
        u_true = rng.uniform(0.02, 0.98, size=n_pts)
        base = rt_rat3.eval_batch(np.ascontiguousarray(u_true, dtype=np.float64))
        query_pts = np.ascontiguousarray(base + rng.normal(0.0, 0.03, size=base.shape), dtype=np.float64)

        def scipy_project_all() -> np.ndarray:
            dists = np.empty(n_pts, dtype=np.float64)
            u_grid = np.linspace(0.0, 1.0, 257, dtype=np.float64)
            grid_pts = _eval_scipy_homogeneous(sp_rat3, u_grid)
            for k in range(n_pts):
                q = query_pts[k]
                i0 = int(np.argmin(np.sum((grid_pts - q) ** 2, axis=1)))
                lo = u_grid[max(0, i0 - 1)]
                hi = u_grid[min(len(u_grid) - 1, i0 + 1)]

                def obj(u_val: float, q_pt: np.ndarray = q) -> float:
                    hw = sp_rat3(u_val)
                    p = hw[:3] / hw[3]
                    diff = p - q_pt
                    return float(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2])

                res = minimize_scalar(obj, bounds=(lo, hi), method="bounded", options={"xatol": 1e-11})
                dists[k] = math.sqrt(max(0.0, float(res.fun)))
            return dists

        def verify_proj(rt_out: Any, _: Any, sp_out: Any) -> tuple[Optional[float], Optional[float]]:
            if sp_out is None:
                return None, None
            excess = np.maximum(0.0, rt_out.distances - sp_out)
            return None, float(np.max(excess)) if excess.size else 0.0

        return (
            _fmt_n_short(n_pts),
            lambda: rt_rat3.project_points_batch(query_pts),
            None,
            scipy_project_all,
            verify_proj,
        )

    specs.append(
        AlgoSpec(
            algo_id="s6_1_project_points_batch",
            suite="query",
            title="§6.1 Batch Point Projection on 3D Rational NURBS",
            subtitle="degree=3, 64 ctrlpts · AABB + bracketed Newton + Rayon vs SciPy minimize_scalar",
            x_label="Query Points (N)",
            sizes=[10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000],
            quick_sizes=[10, 100, 1_000, 10_000, 30_000],
            scipy_label="scipy.minimize_scalar",
            atol=1e-6,
            build_case=make_project_points,
        )
    )

    def make_interp_curve(n_pts: int):
        t = np.linspace(0.0, 4.0 * np.pi, n_pts, dtype=np.float64)
        pts = np.ascontiguousarray(
            np.column_stack([t, np.sin(t) + 0.25 * np.cos(2.3 * t), np.cos(0.7 * t)]),
            dtype=np.float64,
        )
        pts_list = pts.tolist()
        u_eval = np.linspace(0.0, 1.0, 33, dtype=np.float64)

        def scipy_interp() -> BSpline:
            u = _numpy_centripetal_params(pts)
            kv = _numpy_average_knots(3, u)
            return make_interp_spline(u, pts, k=3, t=kv)

        def verify_interp(rt_out: Any, g_out: Any, sp_out: Any) -> tuple[Optional[float], Optional[float]]:
            rt_v = rt_out.eval_batch(u_eval)
            err_g = _max_abs_err(rt_v, g_out.evaluate_list(u_eval.tolist())) if g_out is not None else None
            err_sp = _max_abs_err(rt_v, sp_out(u_eval)) if sp_out is not None else None
            return err_g, err_sp

        return (
            _fmt_n_short(n_pts),
            lambda: rtgeomdl.interpolate_curve(pts, 3, method="centripetal"),
            lambda: geomdl_fitting.interpolate_curve(pts_list, 3, centripetal=True),
            scipy_interp,
            verify_interp,
        )

    specs.append(
        AlgoSpec(
            algo_id="a9_1_interpolate_curve",
            suite="fitting",
            title="A9.1 Global Cubic B-Spline Interpolation",
            subtitle="3D end-to-end (centripetal params + Eq. 9.8 knots + banded solve) across all 3 libraries",
            x_label="Data Points (N)",
            sizes=[10, 30, 100, 300, 500, 1_000, 3_000, 10_000, 30_000],
            quick_sizes=[10, 100, 500, 3_000, 30_000],
            scipy_label="scipy.make_interp_spline",
            atol=1e-9,
            build_case=make_interp_curve,
        )
    )

    def make_approx_curve(n_pts: int):
        rng = np.random.default_rng(402)
        t = np.linspace(0.0, 6.0 * np.pi, n_pts, dtype=np.float64)
        pts = np.ascontiguousarray(
            np.column_stack([t, np.sin(t), np.cos(0.5 * t)]) + rng.normal(0.0, 1e-3, (n_pts, 3)),
            dtype=np.float64,
        )
        pts_list = pts.tolist()
        ncp = max(12, min(256, n_pts // 10))
        u_eval = np.linspace(0.0, 1.0, 33, dtype=np.float64)

        def scipy_lsq() -> BSpline:
            u = _numpy_centripetal_params(pts)
            kv = _numpy_approx_knots(3, ncp, u)
            return make_lsq_spline(u, pts, kv, k=3)

        def verify_approx(rt_out: Any, g_out: Any, sp_out: Any) -> tuple[Optional[float], Optional[float]]:
            rt_v = rt_out.curve.eval_batch(u_eval)
            err_sp = _max_abs_err(rt_v, sp_out(u_eval)) if sp_out is not None else None
            err_g = None
            if g_out is not None:
                rt_pin = rtgeomdl.approximate_curve(pts, 3, ncp, method="centripetal", pin_endpoints=True)
                err_g = _max_abs_err(rt_pin.curve.eval_batch(u_eval), g_out.evaluate_list(u_eval.tolist()))
            return err_g, err_sp

        return (
            _fmt_n_short(n_pts),
            lambda: rtgeomdl.approximate_curve(pts, 3, ncp, method="centripetal", pin_endpoints=False),
            lambda: geomdl_fitting.approximate_curve(pts_list, 3, ctrlpts_size=ncp, centripetal=True),
            scipy_lsq,
            verify_approx,
        )

    specs.append(
        AlgoSpec(
            algo_id="s9_4_1_approximate_curve",
            suite="fitting",
            title="§9.4.1 Global Cubic Least-Squares Approximation",
            subtitle="3D end-to-end (params + knots + LSQ, ncp=min(256, N/10)) · unpinned vs SciPy (geomdl pins ends)",
            x_label="Data Points (N)",
            sizes=[50, 200, 1_000, 3_000, 10_000, 30_000, 100_000],
            quick_sizes=[50, 1_000, 10_000, 100_000],
            scipy_label="scipy.make_lsq_spline",
            atol=1e-7,
            build_case=make_approx_curve,
        )
    )

    def make_local_cubic(n_pts: int):
        t = np.linspace(0.0, 4.0 * np.pi, n_pts, dtype=np.float64)
        pts = np.ascontiguousarray(
            np.column_stack([t, np.sin(t), np.cos(0.7 * t)]),
            dtype=np.float64,
        )

        def verify_lc(rt_out: Any, _: Any, __: Any) -> tuple[Optional[float], Optional[float]]:
            return (0.0 if rt_out.max_error <= 1e-3 + 1e-8 else rt_out.max_error), None

        return (
            _fmt_n_short(n_pts),
            lambda: rtgeomdl.approx_local_cubic(pts, 1e-3),
            None,
            None,
            verify_lc,
        )

    specs.append(
        AlgoSpec(
            algo_id="a9_12_approx_local_cubic",
            suite="fitting",
            title="A9.12 Local Cubic Approximation to Tolerance",
            subtitle="3D curve · O(N) streaming local cubic fit (tol=1e-3) · verified max_error <= tol",
            x_label="Data Points (N)",
            sizes=[50, 200, 1_000, 3_000, 10_000, 30_000],
            quick_sizes=[50, 1_000, 10_000, 30_000],
            scipy_label=None,
            atol=1e-6,
            build_case=make_local_cubic,
        )
    )

    def make_fit_rational_curve(n_pts: int):
        rng = np.random.default_rng(501)
        ncp = max(8, min(48, n_pts // 20))
        cp_gt = np.column_stack(
            [
                np.linspace(0.0, 6.0, ncp),
                np.sin(np.linspace(0.0, 4.5, ncp)),
                np.cos(np.linspace(0.0, 3.5, ncp)),
            ]
        )
        w_gt = np.exp(rng.uniform(-0.8, 0.8, size=ncp))
        w_gt /= w_gt[0]
        kv = rtgeomdl.generate_uniform_knots(3, ncp)
        gt = rtgeomdl.NurbsCurve(3, np.ascontiguousarray(cp_gt, dtype=np.float64), kv, w_gt)
        u = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
        pts = np.ascontiguousarray(gt.eval_batch(u) + rng.normal(0.0, 1e-3, (n_pts, 3)), dtype=np.float64)

        b_mat = BSpline.design_matrix(u, kv, 3).toarray()
        p_init = make_lsq_spline(u, pts, kv, k=3).c
        x0 = np.concatenate([p_init.ravel(), np.zeros(ncp - 1, dtype=np.float64)])
        lb = np.concatenate([np.full(ncp * 3, -np.inf), np.full(ncp - 1, -4.6)])
        ub = np.concatenate([np.full(ncp * 3, np.inf), np.full(ncp - 1, 4.6)])

        def scipy_rat_fit() -> Any:
            def eval_state(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                p = theta[: ncp * 3].reshape(ncp, 3)
                eta = np.empty(ncp, dtype=np.float64)
                eta[0] = 0.0
                eta[1:] = theta[ncp * 3 :]
                w = np.exp(eta)
                bw = b_mat * w[None, :]
                denom = np.sum(bw, axis=1, keepdims=True)
                r_mat = bw / denom
                evals = r_mat @ p
                return p, r_mat, evals

            def resid(theta: np.ndarray) -> np.ndarray:
                _, _, evals = eval_state(theta)
                return (evals - pts).ravel()

            def jac(theta: np.ndarray) -> np.ndarray:
                p, r_mat, evals = eval_state(theta)
                j_mat = np.zeros((n_pts * 3, ncp * 3 + ncp - 1), dtype=np.float64)
                j_mat[0::3, 0 : ncp * 3 : 3] = r_mat
                j_mat[1::3, 1 : ncp * 3 : 3] = r_mat
                j_mat[2::3, 2 : ncp * 3 : 3] = r_mat
                diff = p[None, 1:, :] - evals[:, None, :]
                j_eta = np.transpose(r_mat[:, 1:, None] * diff, (0, 2, 1)).reshape(n_pts * 3, ncp - 1)
                j_mat[:, ncp * 3 :] = j_eta
                return j_mat

            return least_squares(
                resid,
                x0,
                jac=jac,
                bounds=(lb, ub),
                method="trf",
                max_nfev=50,
                ftol=1e-10,
                xtol=1e-10,
            )

        def verify_rat(rt_out: Any, _: Any, sp_out: Any) -> tuple[Optional[float], Optional[float]]:
            if sp_out is None:
                return None, None
            sp_rms = float(np.sqrt(np.mean(sp_out.fun.reshape(n_pts, 3) ** 2) * 3.0))
            if not sp_out.success:
                return None, float("inf")
            return None, abs(rt_out.rms_error - sp_rms)

        return (
            _fmt_n_short(n_pts),
            lambda: rtgeomdl.fit_rational_curve(
                pts,
                3,
                ncp,
                strategy="auto",
                reparam="none",
                pin_endpoints=False,
                params=u,
                knots=kv,
                max_iter=25,
            ),
            None,
            scipy_rat_fit,
            verify_rat,
        )

    specs.append(
        AlgoSpec(
            algo_id="phase7_fit_rational_curve",
            suite="rational_fitting",
            title="Phase 7B Joint Rational NURBS Fitting (P & w)",
            subtitle="3D cubic rational (ncp=min(48, N/20)) · Auto VarPro/FullLM vs SciPy TRF (analytic Jac)",
            x_label="Data Points (N)",
            sizes=[50, 150, 500, 1_500, 5_000, 10_000],
            quick_sizes=[50, 500, 1_500, 5_000],
            scipy_label="scipy.least_squares (analytic Jac)",
            atol=1e-4,
            build_case=make_fit_rational_curve,
        )
    )

    def make_fit_conic_arc(n_pts: int):
        rng = np.random.default_rng(502)
        ux = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
        uy = np.array([-1.0, 1.0, 2.0]) / math.sqrt(6.0)
        ang = np.linspace(0.2, 2.6, n_pts, dtype=np.float64)
        pts = np.ascontiguousarray(
            np.array([2.0, -1.0, 3.0])
            + np.outer(3.0 * np.cos(ang), ux)
            + np.outer(1.5 * np.sin(ang), uy)
            + rng.normal(0.0, 2e-3, (n_pts, 3)),
            dtype=np.float64,
        )

        def verify_conic(rt_out: Any, _: Any, __: Any) -> tuple[Optional[float], Optional[float]]:
            return (0.0 if rt_out.rms_error < 1e-2 else rt_out.rms_error), None

        return (
            _fmt_n_short(n_pts),
            lambda: rtgeomdl.fit_conic_arc(pts, refine=True),
            None,
            None,
            verify_conic,
        )

    specs.append(
        AlgoSpec(
            algo_id="phase7c_fit_conic_arc",
            suite="rational_fitting",
            title="Phase 7C 3D Algebraic + ODR Conic Arc Fitting",
            subtitle="3D noisy ellipse · PCA plane + Hartley-Taubin + TdmSdm ODR refinement",
            x_label="Data Points (N)",
            sizes=[20, 100, 500, 2_000, 10_000, 50_000],
            quick_sizes=[20, 500, 5_000, 50_000],
            scipy_label=None,
            atol=1e-2,
            build_case=make_fit_conic_arc,
        )
    )

    def make_local_rat_quad(n_pts: int):
        th = np.linspace(0.0, 4.0 * np.pi, n_pts, dtype=np.float64)
        rad = 1.0 + 0.25 * th
        pts = np.ascontiguousarray(np.column_stack([rad * np.cos(th), rad * np.sin(th)]), dtype=np.float64)

        def verify_rq(rt_out: Any, _: Any, __: Any) -> tuple[Optional[float], Optional[float]]:
            return (0.0 if rt_out.max_error <= 1e-3 + 1e-8 else rt_out.max_error), None

        return (
            _fmt_n_short(n_pts),
            lambda: rtgeomdl.approx_local_rat_quadratic(pts, 1e-3),
            None,
            None,
            verify_rq,
        )

    specs.append(
        AlgoSpec(
            algo_id="a9_11_approx_local_rat_quadratic",
            suite="rational_fitting",
            title="A9.11 Local Rational-Quadratic Approximation",
            subtitle="2D Archimedean spiral (tol=1e-3) · adaptive conic arc fitting across N points",
            x_label="Data Points (N)",
            sizes=[50, 200, 1_000, 5_000, 20_000],
            quick_sizes=[50, 1_000, 5_000, 20_000],
            scipy_label=None,
            atol=1e-6,
            build_case=make_local_rat_quad,
        )
    )

    rt_srf_bs3, g_srf_bs3, cp_bs3, _, kvu_bs3, kvv_bs3 = _make_3d_surface_fixture(
        3, 3, 12, 12, rational=False, seed=811
    )
    rt_srf_rat3, g_srf_rat3, cp_rat3, w_rat3, kvu_rat3, kvv_rat3 = _make_3d_surface_fixture(
        3, 3, 12, 12, rational=True, seed=812
    )
    assert w_rat3 is not None
    cpw_rat3 = np.ascontiguousarray(
        np.concatenate([cp_rat3 * w_rat3[..., None], w_rat3[..., None]], axis=-1),
        dtype=np.float64,
    )
    ndb_rat3 = NdBSpline((kvu_rat3, kvv_rat3), cpw_rat3, (3, 3))

    def make_srf_bspline_grid(side: int):
        us = np.linspace(0.0, 1.0, side, dtype=np.float64)
        vs = np.linspace(0.0, 1.0, side, dtype=np.float64)
        uv_pairs = [[float(u), float(v)] for u in us for v in vs]

        def scipy_sep_grid() -> np.ndarray:
            su = BSpline(kvu_bs3, cp_bs3, 3, axis=0)(us)
            return BSpline(kvv_bs3, su, 3, axis=1)(vs)

        def verify_srf_grid(rt_out: Any, g_out: Any, sp_out: Any) -> tuple[Optional[float], Optional[float]]:
            err_g = _max_abs_err(rt_out.reshape(-1, 3), g_out) if g_out is not None else None
            err_sp = _max_abs_err(rt_out, sp_out) if sp_out is not None else None
            return err_g, err_sp

        return (
            f"{side}×{side}",
            lambda: rt_srf_bs3.eval_grid(us, vs),
            lambda: g_srf_bs3.evaluate_list(uv_pairs),
            scipy_sep_grid,
            verify_srf_grid,
        )

    specs.append(
        AlgoSpec(
            algo_id="surface_bspline_3d_eval_grid",
            suite="surface_eval",
            title="A3.5 3D Bicubic B-Spline Surface Grid Eval",
            subtitle="degree=(3,3), 12×12 ctrlpts, non-rational · eval_grid(s×s) vs geomdl & separable SciPy",
            x_label="Grid Points (N = s × s)",
            sizes=[8, 16, 32, 64, 128, 256, 512],
            quick_sizes=[8, 32, 128, 512],
            scipy_label="scipy.BSpline (separable)",
            atol=1e-9,
            build_case=make_srf_bspline_grid,
            grid_square=True,
        )
    )

    def make_srf_rational_grid(side: int):
        us = np.linspace(0.0, 1.0, side, dtype=np.float64)
        vs = np.linspace(0.0, 1.0, side, dtype=np.float64)
        uv_pairs = [[float(u), float(v)] for u in us for v in vs]

        def scipy_sep_rat_grid() -> np.ndarray:
            su = BSpline(kvu_rat3, cpw_rat3, 3, axis=0)(us)
            hw = BSpline(kvv_rat3, su, 3, axis=1)(vs)
            return hw[..., :3] / hw[..., 3:4]

        def verify_srf_grid(rt_out: Any, g_out: Any, sp_out: Any) -> tuple[Optional[float], Optional[float]]:
            err_g = _max_abs_err(rt_out.reshape(-1, 3), g_out) if g_out is not None else None
            err_sp = _max_abs_err(rt_out, sp_out) if sp_out is not None else None
            return err_g, err_sp

        return (
            f"{side}×{side}",
            lambda: rt_srf_rat3.eval_grid(us, vs),
            lambda: g_srf_rat3.evaluate_list(uv_pairs),
            scipy_sep_rat_grid,
            verify_srf_grid,
        )

    specs.append(
        AlgoSpec(
            algo_id="surface_rational_3d_eval_grid",
            suite="surface_eval",
            title="A4.3 3D Rational NURBS Surface Grid Eval",
            subtitle="degree=(3,3), 12×12 ctrlpts, rational · eval_grid(s×s) vs geomdl & separable SciPy homog*",
            x_label="Grid Points (N = s × s)",
            sizes=[8, 16, 32, 64, 128, 256, 512],
            quick_sizes=[8, 32, 128, 512],
            scipy_label="scipy.BSpline sep homog*",
            atol=1e-9,
            build_case=make_srf_rational_grid,
            grid_square=True,
        )
    )

    def make_srf_rational_batch(n: int):
        rng = np.random.default_rng(813)
        us = np.ascontiguousarray(rng.uniform(0.0, 1.0, n), dtype=np.float64)
        vs = np.ascontiguousarray(rng.uniform(0.0, 1.0, n), dtype=np.float64)
        uv_arr = np.ascontiguousarray(np.column_stack([us, vs]), dtype=np.float64)
        uv_pairs = uv_arr.tolist()

        def scipy_ndb_rat() -> np.ndarray:
            hw = ndb_rat3(uv_arr)
            return hw[:, :3] / hw[:, 3:4]

        return (
            _fmt_n_short(n),
            lambda: rt_srf_rat3.eval_batch(us, vs),
            lambda: g_srf_rat3.evaluate_list(uv_pairs),
            scipy_ndb_rat,
            _verify_std,
        )

    specs.append(
        AlgoSpec(
            algo_id="surface_rational_3d_eval_batch",
            suite="surface_eval",
            title="A4.3 3D Rational Surface Scattered Eval",
            subtitle="degree=(3,3), 12×12 ctrlpts, scattered (u_i, v_i) · eval_batch vs geomdl & SciPy NdBSpline*",
            x_label="Evaluation Points (N)",
            sizes=[10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000],
            quick_sizes=[10, 100, 1_000, 10_000, 100_000],
            scipy_label="scipy.NdBSpline homog*",
            atol=1e-9,
            build_case=make_srf_rational_batch,
        )
    )

    def make_srf_rational_ders2(n: int):
        rng = np.random.default_rng(814)
        us = np.ascontiguousarray(rng.uniform(0.02, 0.98, n), dtype=np.float64)
        vs = np.ascontiguousarray(rng.uniform(0.02, 0.98, n), dtype=np.float64)
        uv_pairs = list(zip(us.tolist(), vs.tolist()))

        def verify_srf_ders(rt_out: Any, g_out: Any, _: Any) -> tuple[Optional[float], Optional[float]]:
            if g_out is None:
                return None, None
            g_arr = np.asarray(g_out, dtype=np.float64)
            worst = 0.0
            for k in range(3):
                for l in range(3 - k):
                    worst = max(worst, _max_abs_err(rt_out[:, k, l, :], g_arr[:, k, l, :]))
            return worst, None

        return (
            _fmt_n_short(n),
            lambda: rt_srf_rat3.eval_ders_batch(us, vs, 2),
            lambda: [g_srf_rat3.derivatives(u, v, order=2) for u, v in uv_pairs],
            None,
            verify_srf_ders,
        )

    specs.append(
        AlgoSpec(
            algo_id="surface_rational_3d_ders2",
            suite="surface_eval",
            title="A4.4 3D Rational Surface Derivatives (order=2)",
            subtitle="degree=(3,3), 12×12 ctrlpts · eval_ders_batch(N, 2) vs geomdl (verified k+l <= 2)",
            x_label="Evaluation Points (N)",
            sizes=[10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000],
            quick_sizes=[10, 100, 1_000, 10_000],
            scipy_label=None,
            atol=1e-9,
            build_case=make_srf_rational_ders2,
        )
    )

    def make_srf_project_batch(n: int):
        rng = np.random.default_rng(815)
        u_true = rng.uniform(0.05, 0.95, n)
        v_true = rng.uniform(0.05, 0.95, n)
        targets = np.ascontiguousarray(
            rt_srf_rat3.eval_batch(u_true, v_true) + rng.normal(0.0, 0.02, (n, 3)),
            dtype=np.float64,
        )

        g_u = np.linspace(0.0, 1.0, 20, dtype=np.float64)
        g_v = np.linspace(0.0, 1.0, 20, dtype=np.float64)
        su = BSpline(kvu_rat3, cpw_rat3, 3, axis=0)(g_u)
        grid_w = BSpline(kvv_rat3, su, 3, axis=1)(g_v)
        grid_pts = (grid_w[..., :3] / grid_w[..., 3:4]).reshape(-1, 3)
        gu_m, gv_m = np.meshgrid(g_u, g_v, indexing="ij")
        gu_f = gu_m.ravel()
        gv_f = gv_m.ravel()

        def scipy_srf_proj() -> np.ndarray:
            dists = np.empty(n, dtype=np.float64)
            for i in range(n):
                q = targets[i]
                idx = int(np.argmin(np.sum((grid_pts - q) ** 2, axis=1)))
                x0 = np.array([gu_f[idx], gv_f[idx]], dtype=np.float64)

                def obj(uv: np.ndarray) -> float:
                    hw = ndb_rat3(uv)
                    p = hw[:3] / hw[3]
                    d = p - q
                    return float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])

                res = minimize(
                    obj,
                    x0,
                    method="L-BFGS-B",
                    bounds=[(0.0, 1.0), (0.0, 1.0)],
                    options={"ftol": 1e-15, "gtol": 1e-10},
                )
                dists[i] = math.sqrt(max(float(res.fun), 0.0))
            return dists

        def verify_srf_proj(rt_out: Any, _: Any, sp_out: Any) -> tuple[Optional[float], Optional[float]]:
            err_sp = _max_abs_err(rt_out.distances, sp_out) if sp_out is not None else None
            return None, err_sp

        return (
            _fmt_n_short(n),
            lambda: rt_srf_rat3.project_points_batch(targets),
            None,
            scipy_srf_proj,
            verify_srf_proj,
        )

    specs.append(
        AlgoSpec(
            algo_id="surface_project_points_batch",
            suite="surface_eval",
            title="§6.1 3D Rational Surface Point Projection",
            subtitle="degree=(3,3), 12×12 ctrlpts · 2D safeguarded Newton + Rayon vs SciPy L-BFGS-B*",
            x_label="Target Points (N)",
            sizes=[10, 30, 100, 300, 1_000, 3_000, 10_000],
            quick_sizes=[10, 100, 1_000, 10_000],
            scipy_label="scipy.minimize L-BFGS-B*",
            atol=1e-6,
            build_case=make_srf_project_batch,
        )
    )

    def make_srf_refine_knots(side: int):
        rt_s, g_s, _, _, kvu, kvv = _make_3d_surface_fixture(3, 3, side, side, rational=True, seed=821)
        n_ins = max(2, side // 2)
        ins_u = np.ascontiguousarray(np.linspace(0.03, 0.97, n_ins), dtype=np.float64)
        ins_v = np.ascontiguousarray(np.linspace(0.04, 0.96, n_ins), dtype=np.float64)
        ins_u_list = ins_u.tolist()
        ins_v_list = ins_v.tolist()
        cpw_list = list(g_s.ctrlptsw)
        kvu_list = list(kvu)
        kvv_list = list(kvv)

        def geomdl_srf_refine() -> Any:
            s = G_NURBS.Surface()
            s.degree_u = 3
            s.degree_v = 3
            s.ctrlpts_size_u = side
            s.ctrlpts_size_v = side
            s.ctrlptsw = [list(p) for p in cpw_list]
            s.knotvector_u = list(kvu_list)
            s.knotvector_v = list(kvv_list)
            for u_val in ins_u_list:
                geomdl_ops.insert_knot(s, [u_val, None], [1, 0])
            for v_val in ins_v_list:
                geomdl_ops.insert_knot(s, [None, v_val], [0, 1])
            return s

        def verify_srf_ref(rt_out: Any, g_out: Any, _: Any) -> tuple[Optional[float], Optional[float]]:
            u_chk = np.linspace(0.0, 1.0, 6, dtype=np.float64)
            v_chk = np.linspace(0.0, 1.0, 6, dtype=np.float64)
            err_self = _max_abs_err(rt_out.eval_grid(u_chk, v_chk), rt_s.eval_grid(u_chk, v_chk))
            if g_out is None:
                return err_self, None
            uv_chk = [[float(u), float(v)] for u in u_chk for v in v_chk]
            err_g = _max_abs_err(rt_out.eval_grid(u_chk, v_chk).reshape(-1, 3), g_out.evaluate_list(uv_chk))
            return max(err_self, err_g), None

        return (
            f"{side}×{side}",
            lambda: rt_s.refine_knots(ins_u, ins_v),
            geomdl_srf_refine,
            None,
            verify_srf_ref,
        )

    specs.append(
        AlgoSpec(
            algo_id="surface_a5_5_refine_knots",
            suite="surface_ops",
            title="A5.5 Rational Surface Knot Refinement (U + V)",
            subtitle="degree=(3,3), s×s ctrlpts · inserting s/2 knots per axis vs geomdl insert_knot",
            x_label="Control Net Size (N = s × s)",
            sizes=[8, 16, 32, 64, 128],
            quick_sizes=[8, 16, 32, 64, 128],
            scipy_label=None,
            atol=1e-9,
            build_case=make_srf_refine_knots,
            grid_square=True,
        )
    )

    def make_srf_decompose_bezier(side: int):
        rt_s, g_s, _, _, _, _ = _make_3d_surface_fixture(3, 3, side, side, rational=False, seed=822)

        def verify_dec(rt_out: Any, g_out: Any, _: Any) -> tuple[Optional[float], Optional[float]]:
            n_rt = sum(len(row) for row in rt_out)
            if g_out is not None and len(g_out) != n_rt:
                return float("inf"), None
            u0, u1 = rt_out[0][0].domain_u
            v0, v1 = rt_out[0][0].domain_v
            u_mid = 0.5 * (u0 + u1)
            v_mid = 0.5 * (v0 + v1)
            p_rt = rt_out[0][0].eval(u_mid, v_mid)
            p_orig = rt_s.eval(u_mid, v_mid)
            err = _max_abs_err(p_rt, p_orig)
            if g_out is not None:
                err = max(err, _max_abs_err(p_rt, g_out[0].evaluate_single((0.5, 0.5))))
            return err, None

        return (
            f"{side}×{side}",
            lambda: rt_s.decompose_bezier(),
            lambda: geomdl_ops.decompose_surface(g_s),
            None,
            verify_dec,
        )

    specs.append(
        AlgoSpec(
            algo_id="surface_a5_7_decompose_bezier",
            suite="surface_ops",
            title="A5.7 Surface Bezier Decomposition",
            subtitle="degree=(3,3), s×s ctrlpts -> (s-3)² bicubic Bezier patches vs geomdl",
            x_label="Control Net Size (N = s × s)",
            sizes=[8, 16, 32, 64],
            quick_sizes=[8, 16, 32, 64],
            scipy_label=None,
            atol=1e-9,
            build_case=make_srf_decompose_bezier,
            grid_square=True,
        )
    )

    def make_srf_interp(side: int):
        u_lin = np.linspace(0.0, 4.0, side, dtype=np.float64)
        v_lin = np.linspace(0.0, 4.0, side, dtype=np.float64)
        uu, vv = np.meshgrid(u_lin, v_lin, indexing="ij")
        grid = np.ascontiguousarray(
            np.stack([uu, vv, np.sin(uu) * np.cos(vv) + 0.1 * np.sin(2.0 * uu + vv)], axis=-1),
            dtype=np.float64,
        )
        grid_list = grid.reshape(-1, 3).tolist()

        def scipy_srf_interp() -> np.ndarray:
            uk, vl = _numpy_surface_centripetal_params(grid)
            kvu = _numpy_average_knots(3, uk)
            kvv = _numpy_average_knots(3, vl)
            tmp = make_interp_spline(uk, grid, k=3, t=kvu, axis=0).c
            sp_v = make_interp_spline(vl, tmp, k=3, t=kvv, axis=1)
            return np.moveaxis(sp_v.c, 0, 1)

        def verify_srf_interp(rt_out: Any, g_out: Any, sp_out: Any) -> tuple[Optional[float], Optional[float]]:
            err_sp = _max_abs_err(rt_out.ctrlpts, sp_out) if sp_out is not None else None
            err_g = None
            if g_out is not None:
                u_chk = np.linspace(0.0, 1.0, 6, dtype=np.float64)
                v_chk = np.linspace(0.0, 1.0, 6, dtype=np.float64)
                uv_chk = [[float(u), float(v)] for u in u_chk for v in v_chk]
                err_g = _max_abs_err(rt_out.eval_grid(u_chk, v_chk).reshape(-1, 3), g_out.evaluate_list(uv_chk))
            return err_g, err_sp

        return (
            f"{side}×{side}",
            lambda: rtgeomdl.interpolate_surface(grid, 3, 3, method="centripetal"),
            lambda: geomdl_fitting.interpolate_surface(grid_list, side, side, 3, 3, centripetal=True),
            scipy_srf_interp,
            verify_srf_interp,
        )

    specs.append(
        AlgoSpec(
            algo_id="surface_a9_4_interpolate",
            suite="surface_fitting",
            title="A9.4 Global Bicubic Surface Interpolation",
            subtitle="3D s×s grid · end-to-end (A9.3 params + knots + banded LU) vs geomdl & separable SciPy",
            x_label="Grid Data Points (N = s × s)",
            sizes=[8, 16, 32, 64, 128, 256],
            quick_sizes=[8, 32, 128, 256],
            scipy_label="scipy.make_interp_spline (sep)",
            atol=1e-8,
            build_case=make_srf_interp,
            grid_square=True,
        )
    )

    def make_srf_approx(side: int):
        k_cp = max(6, min(32, side // 2))
        u_lin = np.linspace(0.0, 4.0, side, dtype=np.float64)
        v_lin = np.linspace(0.0, 4.0, side, dtype=np.float64)
        uu, vv = np.meshgrid(u_lin, v_lin, indexing="ij")
        rng = np.random.default_rng(831)
        z = np.sin(uu) * np.cos(vv) + rng.normal(0.0, 0.01, (side, side))
        grid = np.ascontiguousarray(np.stack([uu, vv, z], axis=-1), dtype=np.float64)
        grid_list = grid.reshape(-1, 3).tolist()

        def scipy_srf_approx() -> np.ndarray:
            uk, vl = _numpy_surface_centripetal_params(grid)
            kvu = _numpy_approx_knots(3, k_cp, uk)
            kvv = _numpy_approx_knots(3, k_cp, vl)
            tmp = make_lsq_spline(uk, grid, t=kvu, k=3, axis=0).c
            sp_v = make_lsq_spline(vl, tmp, t=kvv, k=3, axis=1)
            return np.moveaxis(sp_v.c, 0, 1)

        def verify_srf_approx(rt_out: Any, g_out: Any, sp_out: Any) -> tuple[Optional[float], Optional[float]]:
            err_sp = _max_abs_err(rt_out.surface.ctrlpts, sp_out) if sp_out is not None else None
            err_g = None
            if g_out is not None:
                rt_pin = rtgeomdl.approximate_surface(grid, 3, 3, k_cp, k_cp, method="centripetal", pin_endpoints=True)
                u_chk = np.linspace(0.0, 1.0, 6, dtype=np.float64)
                v_chk = np.linspace(0.0, 1.0, 6, dtype=np.float64)
                uv_chk = [[float(u), float(v)] for u in u_chk for v in v_chk]
                err_g = _max_abs_err(
                    rt_pin.surface.eval_grid(u_chk, v_chk).reshape(-1, 3),
                    g_out.evaluate_list(uv_chk),
                )
            return err_g, err_sp

        return (
            f"{side}×{side}",
            lambda: rtgeomdl.approximate_surface(grid, 3, 3, k_cp, k_cp, method="centripetal", pin_endpoints=False),
            lambda: geomdl_fitting.approximate_surface(
                grid_list, side, side, 3, 3, ctrlpts_size_u=k_cp, ctrlpts_size_v=k_cp, centripetal=True
            ),
            scipy_srf_approx,
            verify_srf_approx,
        )

    specs.append(
        AlgoSpec(
            algo_id="surface_a9_7_approximate",
            suite="surface_fitting",
            title="A9.7 Global Bicubic Surface Approximation",
            subtitle="3D s×s -> K×K (K=min(32, s/2)) · unpinned vs separable SciPy (geomdl pins boundaries)",
            x_label="Grid Data Points (N = s × s)",
            sizes=[12, 24, 48, 96, 192, 320],
            quick_sizes=[12, 48, 192, 320],
            scipy_label="scipy.make_lsq_spline (sep)",
            atol=1e-7,
            build_case=make_srf_approx,
            grid_square=True,
        )
    )

    def make_srf_loft(n_sec: int):
        kv_sec = rtgeomdl.generate_uniform_knots(3, 16)
        u_c = np.linspace(0.0, 2.0 * math.pi, 16, dtype=np.float64)
        sections: list[rtgeomdl.NurbsCurve] = []
        for k in range(n_sec):
            z_val = 5.0 * k / max(1, n_sec - 1)
            r = 1.0 + 0.25 * math.sin(z_val)
            cp = np.ascontiguousarray(
                np.column_stack([r * np.cos(u_c), r * np.sin(u_c), np.full(16, z_val)]),
                dtype=np.float64,
            )
            sections.append(rtgeomdl.NurbsCurve(3, cp, kv_sec))

        def verify_loft(rt_out: Any, _: Any, __: Any) -> tuple[Optional[float], Optional[float]]:
            err = max(
                _max_abs_err(rt_out.eval(0.5, 0.0), sections[0].eval(0.5)),
                _max_abs_err(rt_out.eval(0.5, 1.0), sections[-1].eval(0.5)),
            )
            return err, None

        return (
            _fmt_n_short(n_sec),
            lambda: rtgeomdl.loft_curves(sections, degree_v=3),
            None,
            None,
            verify_loft,
        )

    specs.append(
        AlgoSpec(
            algo_id="surface_loft_curves",
            suite="surface_fitting",
            title="§10.3 Surface Skinning / Lofting (loft_curves)",
            subtitle="N 3D cubic cross-sections (16 ctrlpts each) · compatibility + v-axis interpolation",
            x_label="Section Curves (N)",
            sizes=[8, 20, 50, 150, 500, 1_500],
            quick_sizes=[8, 50, 500, 1_500],
            scipy_label=None,
            atol=1e-9,
            build_case=make_srf_loft,
        )
    )

    return specs


COLOR_BG = "#ffffff"
COLOR_PANEL_BG = "#fcfcfd"
COLOR_BORDER = "#e5e7eb"
COLOR_GRID_MAJOR = "#e5e7eb"
COLOR_GRID_MINOR = "#f3f4f6"
COLOR_TEXT = "#111827"
COLOR_MUTED = "#6b7280"
COLOR_SLA = "#9ca3af"

COLOR_RT = "#111827"
COLOR_SCIPY = "#2563eb"
COLOR_GEOMDL = "#dc2626"


def _log10_bounds(values: list[float], pad_decades: float = 0.25) -> tuple[float, float]:
    pos = [v for v in values if v is not None and math.isfinite(v) and v > 0.0]
    if not pos:
        return -3.0, 2.0
    lo = math.floor(math.log10(min(pos)) - pad_decades)
    hi = math.ceil(math.log10(max(pos)) + pad_decades)
    if hi <= lo:
        hi = lo + 1
    return float(lo), float(hi)


def _render_panel_elements(
    res: AlgoScalingResult,
    *,
    ox: float,
    oy: float,
    width: float,
    height: float,
    compact: bool = False,
) -> list[str]:
    esc = html.escape
    pad_l = 66.0 if not compact else 56.0
    pad_r = 22.0 if not compact else 16.0
    pad_t = 66.0 if not compact else 48.0
    pad_b = 58.0 if not compact else 42.0

    px0 = ox + pad_l
    py0 = oy + pad_t
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    xs = [pt.n for pt in res.points]
    all_y: list[float] = []
    for pt in res.points:
        all_y.extend([pt.rtgeomdl_min_ms, pt.rtgeomdl_p95_ms])
        if pt.geomdl_ms is not None:
            all_y.extend([pt.geomdl_min_ms or pt.geomdl_ms, pt.geomdl_p95_ms or pt.geomdl_ms])
        if pt.scipy_ms is not None:
            all_y.extend([pt.scipy_min_ms or pt.scipy_ms, pt.scipy_p95_ms or pt.scipy_ms])

    x_lo_exp = math.floor(math.log10(min(xs)))
    x_hi_exp = math.ceil(math.log10(max(xs)))
    if x_hi_exp <= x_lo_exp:
        x_hi_exp = x_lo_exp + 1
    x_min_log = float(x_lo_exp) - 0.12
    x_max_log = float(x_hi_exp) + 0.12

    y_min_log, y_max_log = _log10_bounds(all_y, pad_decades=0.22)

    def map_x(n_val: float) -> float:
        t = (math.log10(n_val) - x_min_log) / (x_max_log - x_min_log)
        return px0 + t * pw

    def map_y(ms_val: float) -> float:
        t = (math.log10(max(ms_val, 1e-9)) - y_min_log) / (y_max_log - y_min_log)
        return py0 + (1.0 - t) * ph

    els: list[str] = []

    els.append(
        f'<rect x="{ox:.1f}" y="{oy:.1f}" width="{width:.1f}" height="{height:.1f}" '
        f'rx="8" fill="{COLOR_BG}" stroke="{COLOR_BORDER}" stroke-width="1"/>'
    )
    els.append(
        f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{pw:.1f}" height="{ph:.1f}" '
        f'fill="{COLOR_PANEL_BG}" stroke="{COLOR_BORDER}" stroke-width="1"/>'
    )

    title_fs = 15 if not compact else 12
    sub_fs = 11 if not compact else 9.5
    els.append(
        f'<text x="{px0:.1f}" y="{oy + (24 if not compact else 19):.1f}" '
        f'font-size="{title_fs}" font-weight="700" fill="{COLOR_TEXT}">{esc(res.title)}</text>'
    )
    if not compact:
        els.append(
            f'<text x="{px0:.1f}" y="{oy + 42:.1f}" font-size="{sub_fs}" fill="{COLOR_MUTED}">'
            f'{esc(res.subtitle)}</text>'
        )
    else:
        best_g = max((p.speedup_vs_geomdl for p in res.points if p.speedup_vs_geomdl), default=None)
        best_s = max((p.speedup_vs_scipy for p in res.points if p.speedup_vs_scipy), default=None)
        parts: list[str] = []
        if best_g is not None:
            parts.append(f"up to {_fmt_speedup(best_g)} vs geomdl")
        if best_s is not None:
            parts.append(f"up to {_fmt_speedup(best_s)} vs scipy")
        if not parts:
            last_pt = res.points[-1]
            parts.append(f"{_fmt_latency(last_pt.rtgeomdl_ms)} @ N={last_pt.n_label}")
        badge = " · ".join(parts)
        els.append(
            f'<text x="{px0:.1f}" y="{oy + 34:.1f}" font-size="{sub_fs}" font-weight="600" '
            f'fill="{COLOR_MUTED}">{esc(badge)}</text>'
        )

    for exp in range(x_lo_exp, x_hi_exp + 1):
        for mult in (2, 3, 5):
            xv = mult * (10**exp)
            lx = math.log10(xv)
            if x_min_log <= lx <= x_max_log:
                gx = map_x(xv)
                els.append(
                    f'<line x1="{gx:.1f}" y1="{py0:.1f}" x2="{gx:.1f}" y2="{py0 + ph:.1f}" '
                    f'stroke="{COLOR_GRID_MINOR}" stroke-width="1"/>'
                )
        xv_maj = 10**exp
        gx = map_x(xv_maj)
        els.append(
            f'<line x1="{gx:.1f}" y1="{py0:.1f}" x2="{gx:.1f}" y2="{py0 + ph:.1f}" '
            f'stroke="{COLOR_GRID_MAJOR}" stroke-width="1"/>'
        )
        els.append(
            f'<text x="{gx:.1f}" y="{py0 + ph + 16:.1f}" text-anchor="middle" '
            f'font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="{10 if not compact else 9}" '
            f'fill="{COLOR_MUTED}">{esc(_fmt_n_short(xv_maj))}</text>'
        )

    for exp in range(int(y_min_log), int(y_max_log) + 1):
        for mult in (2, 5):
            yv = mult * (10.0**exp)
            ly = math.log10(yv)
            if y_min_log <= ly <= y_max_log:
                gy = map_y(yv)
                els.append(
                    f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0 + pw:.1f}" y2="{gy:.1f}" '
                    f'stroke="{COLOR_GRID_MINOR}" stroke-width="1"/>'
                )
        yv_maj = 10.0**exp
        gy = map_y(yv_maj)
        els.append(
            f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0 + pw:.1f}" y2="{gy:.1f}" '
            f'stroke="{COLOR_GRID_MAJOR}" stroke-width="1"/>'
        )
        els.append(
            f'<text x="{px0 - 8:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" '
            f'font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="{10 if not compact else 9}" '
            f'fill="{COLOR_MUTED}">{esc(_fmt_latency(yv_maj))}</text>'
        )

    for sla_ms, sla_label in [(1.0, "1 ms (1 kHz RT)"), (16.667, "16.7 ms (60 FPS)")]:
        ly = math.log10(sla_ms)
        if y_min_log + 0.05 <= ly <= y_max_log - 0.05:
            gy = map_y(sla_ms)
            els.append(
                f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0 + pw:.1f}" y2="{gy:.1f}" '
                f'stroke="{COLOR_SLA}" stroke-width="1" stroke-dasharray="4,4"/>'
            )
            if not compact:
                els.append(
                    f'<text x="{px0 + pw - 6:.1f}" y="{gy - 4:.1f}" text-anchor="end" '
                    f'font-size="9.5" fill="{COLOR_MUTED}">{esc(sla_label)}</text>'
                )

    def draw_series(
        pts_xy: list[tuple[float, float, float, float]],
        *,
        color: str,
        stroke_width: float,
        dasharray: str,
        marker: str,
    ) -> None:
        if not pts_xy:
            return
        if len(pts_xy) >= 2:
            upper = " ".join(f"{map_x(x):.1f},{map_y(hi):.1f}" for x, _, _, hi in pts_xy)
            lower = " ".join(f"{map_x(x):.1f},{map_y(lo):.1f}" for x, _, lo, _ in reversed(pts_xy))
            els.append(f'<polygon points="{upper} {lower}" fill="{color}" fill-opacity="0.10"/>')

        poly = " ".join(f"{map_x(x):.1f},{map_y(y):.1f}" for x, y, _, _ in pts_xy)
        dash_attr = f' stroke-dasharray="{dasharray}"' if dasharray else ""
        els.append(
            f'<polyline points="{poly}" fill="none" stroke="{color}" '
            f'stroke-width="{stroke_width}" stroke-linejoin="round" stroke-linecap="round"{dash_attr}/>'
        )
        r = 3.6 if not compact else 2.8
        for x, y, _, _ in pts_xy:
            cx, cy = map_x(x), map_y(y)
            if marker == "circle":
                els.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}" '
                    f'stroke="#ffffff" stroke-width="1"/>'
                )
            elif marker == "square":
                els.append(
                    f'<rect x="{cx - r:.1f}" y="{cy - r:.1f}" width="{2 * r:.1f}" height="{2 * r:.1f}" '
                    f'fill="{color}" stroke="#ffffff" stroke-width="1"/>'
                )
            elif marker == "triangle":
                p1 = f"{cx:.1f},{cy - r - 0.8:.1f}"
                p2 = f"{cx - r - 0.5:.1f},{cy + r:.1f}"
                p3 = f"{cx + r + 0.5:.1f},{cy + r:.1f}"
                els.append(
                    f'<polygon points="{p1} {p2} {p3}" fill="{color}" stroke="#ffffff" stroke-width="0.9"/>'
                )

    geomdl_series = [
        (float(p.n), p.geomdl_ms, p.geomdl_min_ms or p.geomdl_ms, p.geomdl_p95_ms or p.geomdl_ms)
        for p in res.points
        if p.geomdl_ms is not None
    ]
    scipy_series = [
        (float(p.n), p.scipy_ms, p.scipy_min_ms or p.scipy_ms, p.scipy_p95_ms or p.scipy_ms)
        for p in res.points
        if p.scipy_ms is not None
    ]
    rt_series = [
        (float(p.n), p.rtgeomdl_ms, p.rtgeomdl_min_ms, p.rtgeomdl_p95_ms)
        for p in res.points
    ]

    draw_series(geomdl_series, color=COLOR_GEOMDL, stroke_width=2.0 if not compact else 1.6, dasharray="6,3", marker="triangle")
    draw_series(scipy_series, color=COLOR_SCIPY, stroke_width=2.0 if not compact else 1.6, dasharray="3,2", marker="square")
    draw_series(rt_series, color=COLOR_RT, stroke_width=2.6 if not compact else 2.1, dasharray="", marker="circle")

    if geomdl_series and len(geomdl_series) < len(res.points):
        lx, ly, _, _ = geomdl_series[-1]
        cx, cy = map_x(lx), map_y(ly)
        if not compact:
            els.append(
                f'<text x="{cx + 7:.1f}" y="{cy + 3:.1f}" font-size="9.5" font-weight="600" '
                f'fill="{COLOR_GEOMDL}">cutoff (&gt;ref budget)</text>'
            )

    if not compact:
        shared_g = [p for p in res.points if p.speedup_vs_geomdl is not None]
        shared_s = [p for p in res.points if p.speedup_vs_scipy is not None]
        if shared_g:
            last = shared_g[-1]
            cx = map_x(float(last.n))
            cy_rt = map_y(last.rtgeomdl_ms)
            cy_g = map_y(last.geomdl_ms or last.rtgeomdl_ms)
            mid_y = 0.5 * (cy_rt + cy_g)
            els.append(
                f'<line x1="{cx:.1f}" y1="{cy_g + 5:.1f}" x2="{cx:.1f}" y2="{cy_rt - 5:.1f}" '
                f'stroke="{COLOR_RT}" stroke-width="1" stroke-dasharray="2,2" opacity="0.55"/>'
            )
            lbl = f"{_fmt_speedup(last.speedup_vs_geomdl)} faster"
            tx = cx - 8 if cx > px0 + pw * 0.72 else cx + 8
            anchor = "end" if cx > px0 + pw * 0.72 else "start"
            els.append(
                f'<text x="{tx:.1f}" y="{mid_y + 3:.1f}" text-anchor="{anchor}" '
                f'font-size="10.5" font-weight="700" fill="{COLOR_RT}">{esc(lbl)}</text>'
            )
        elif shared_s:
            last = shared_s[-1]
            cx = map_x(float(last.n))
            cy_rt = map_y(last.rtgeomdl_ms)
            cy_s = map_y(last.scipy_ms or last.rtgeomdl_ms)
            mid_y = 0.5 * (cy_rt + cy_s)
            els.append(
                f'<line x1="{cx:.1f}" y1="{cy_s + 5:.1f}" x2="{cx:.1f}" y2="{cy_rt - 5:.1f}" '
                f'stroke="{COLOR_SCIPY}" stroke-width="1" stroke-dasharray="2,2" opacity="0.55"/>'
            )
            lbl = f"{_fmt_speedup(last.speedup_vs_scipy)} vs scipy"
            tx = cx - 8 if cx > px0 + pw * 0.72 else cx + 8
            anchor = "end" if cx > px0 + pw * 0.72 else "start"
            els.append(
                f'<text x="{tx:.1f}" y="{mid_y + 3:.1f}" text-anchor="{anchor}" '
                f'font-size="10.5" font-weight="700" fill="{COLOR_SCIPY}">{esc(lbl)}</text>'
            )

    els.append(
        f'<text x="{px0 + pw / 2:.1f}" y="{py0 + ph + (38 if not compact else 31):.1f}" '
        f'text-anchor="middle" font-size="{11 if not compact else 9.5}" font-weight="600" '
        f'fill="{COLOR_TEXT}">{esc(res.x_label)}</text>'
    )
    ymid = py0 + ph / 2.0
    els.append(
        f'<text x="{ox + (16 if not compact else 14):.1f}" y="{ymid:.1f}" text-anchor="middle" '
        f'font-size="{11 if not compact else 9.5}" font-weight="600" fill="{COLOR_TEXT}" '
        f'transform="rotate(-90 {ox + (16 if not compact else 14):.1f} {ymid:.1f})">Latency (log scale, lower is better)</text>'
    )

    leg_items: list[tuple[str, str, str]] = [("rtgeomdl (Rust + Rayon)", COLOR_RT, "")]
    if res.scipy_label and scipy_series:
        leg_items.append((res.scipy_label, COLOR_SCIPY, "3,2"))
    if geomdl_series:
        leg_items.append(("geomdl (Pure Python)", COLOR_GEOMDL, "6,3"))

    if not compact:
        lx0 = px0 + 10.0
        ly0 = py0 + 10.0
        lw = 205.0
        lh = 14.0 + len(leg_items) * 18.0
        els.append(
            f'<rect x="{lx0:.1f}" y="{ly0:.1f}" width="{lw:.1f}" height="{lh:.1f}" '
            f'rx="5" fill="#ffffff" fill-opacity="0.92" stroke="{COLOR_BORDER}" stroke-width="1"/>'
        )
        for idx, (label, col, dash) in enumerate(leg_items):
            yy = ly0 + 16.0 + idx * 18.0
            da = f' stroke-dasharray="{dash}"' if dash else ""
            els.append(
                f'<line x1="{lx0 + 10:.1f}" y1="{yy:.1f}" x2="{lx0 + 30:.1f}" y2="{yy:.1f}" '
                f'stroke="{col}" stroke-width="2.4"{da}/>'
            )
            els.append(
                f'<text x="{lx0 + 38:.1f}" y="{yy + 3.5:.1f}" font-size="10.5" fill="{COLOR_TEXT}">'
                f'{esc(label)}</text>'
            )

        worst_err = max(
            (e for p in res.points for e in (p.max_err_geomdl, p.max_err_scipy) if e is not None),
            default=None,
        )
        err_txt = f"Verified parity max_abs_err <= {worst_err:.2e}" if worst_err is not None else "Parity skipped"
        els.append(
            f'<text x="{px0 + pw:.1f}" y="{oy + height - 8:.1f}" text-anchor="end" '
            f'font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="9.5" '
            f'fill="{COLOR_MUTED}">{esc(err_txt)}</text>'
        )

    return els


def render_single_svg(res: AlgoScalingResult, env: dict[str, Any]) -> str:
    w, h = 800.0, 470.0
    esc = html.escape
    body = _render_panel_elements(res, ox=10.0, oy=10.0, width=w - 20.0, height=h - 32.0, compact=False)
    footer = (
        f'{env["os"]} ({env["cpu_count"]} cores, RAYON={env["rayon_num_threads"]}) · '
        f'rtgeomdl {env["rtgeomdl"]} · geomdl {env["geomdl"]} · scipy {env["scipy"]} · Python {env["python"]}'
    )
    body.append(
        f'<text x="20" y="{h - 7:.1f}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" '
        f'font-size="9.5" fill="{COLOR_MUTED}">{esc(footer)}</text>'
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0f} {h:.0f}" '
        f'width="{w:.0f}" height="{h:.0f}" '
        'style="font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif; background: #ffffff;">\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


def render_overview_svg(results: list[AlgoScalingResult], env: dict[str, Any]) -> str:
    cols = 2
    rows = math.ceil(len(results) / cols)
    panel_w = 560.0
    panel_h = 310.0
    gap = 18.0
    header_h = 84.0
    footer_h = 32.0
    total_w = cols * panel_w + (cols + 1) * gap
    total_h = header_h + rows * panel_h + (rows + 1) * gap + footer_h
    esc = html.escape

    els: list[str] = [
        f'<rect x="0" y="0" width="{total_w:.0f}" height="{total_h:.0f}" fill="#f9fafb"/>',
        f'<text x="{gap:.0f}" y="34" font-size="22" font-weight="800" fill="{COLOR_TEXT}">'
        'rtgeomdl — Exponential Industrial Scaling Benchmarks</text>',
        f'<text x="{gap:.0f}" y="55" font-size="12" fill="{COLOR_MUTED}">'
        f'2D Log-Log Median Latency vs Problem Size (N) · Lower is Better · '
        f'{esc(env["os"])} ({env["cpu_count"]} cores, RAYON={esc(str(env["rayon_num_threads"]))})</text>',
    ]

    lx = total_w - 430.0
    ly = 36.0
    for idx, (label, col, dash) in enumerate(
        [("rtgeomdl (Rust)", COLOR_RT, ""), ("scipy.BSpline", COLOR_SCIPY, "3,2"), ("geomdl (Python)", COLOR_GEOMDL, "6,3")]
    ):
        x0 = lx + idx * 140.0
        da = f' stroke-dasharray="{dash}"' if dash else ""
        els.append(f'<line x1="{x0:.0f}" y1="{ly:.0f}" x2="{x0 + 22:.0f}" y2="{ly:.0f}" stroke="{col}" stroke-width="2.6"{da}/>')
        els.append(f'<text x="{x0 + 28:.0f}" y="{ly + 4:.0f}" font-size="11.5" font-weight="600" fill="{COLOR_TEXT}">{esc(label)}</text>')

    for idx, res in enumerate(results):
        r = idx // cols
        c = idx % cols
        ox = gap + c * (panel_w + gap)
        oy = header_h + r * (panel_h + gap)
        els.extend(_render_panel_elements(res, ox=ox, oy=oy, width=panel_w, height=panel_h, compact=True))

    els.append(
        f'<text x="{gap:.0f}" y="{total_h - 12:.0f}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" '
        f'font-size="10" fill="{COLOR_MUTED}">'
        f'rtgeomdl {esc(env["rtgeomdl"])} · geomdl {esc(env["geomdl"])} · scipy {esc(env["scipy"])} · '
        f'numpy {esc(env["numpy"])} · Python {esc(env["python"])} · *SciPy rational uses (d+1)D homogeneous lift</text>'
    )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_w:.0f} {total_h:.0f}" '
        f'width="{total_w:.0f}" height="{total_h:.0f}" '
        'style="font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif;">\n'
        + "\n".join(els)
        + "\n</svg>\n"
    )


def render_markdown_summary(results: list[AlgoScalingResult], env: dict[str, Any]) -> str:
    lines = [
        "# `rtgeomdl` Exponential-Scale Industrial Benchmark Report",
        "",
        f"- **Date (UTC):** `{env['timestamp_utc']}`",
        f"- **Platform:** `{env['os']}` ({env['cpu_count']} logical cores, `RAYON_NUM_THREADS={env['rayon_num_threads']}`)",
        f"- **Versions:** `rtgeomdl {env['rtgeomdl']}` · `geomdl {env['geomdl']}` · `scipy {env['scipy']}` · `numpy {env['numpy']}` · `Python {env['python']}`",
        "",
        "## Overview",
        "",
        "![Exponential Scaling Overview](./overview_scaling.svg)",
        "",
        "## Peak Speedup & Industrial Scale Latency Summary",
        "",
        "| Algorithm | Max Tested `N` | `rtgeomdl` @ Max `N` | Largest Shared `N` vs `geomdl` | Speedup vs `geomdl` | vs `scipy` @ Max `N` | Chart |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for r in results:
        last = r.points[-1]
        shared = [p for p in r.points if p.speedup_vs_geomdl is not None]
        if shared:
            s_last = shared[-1]
            shared_n = s_last.n_label
            g_spd = f"**{_fmt_speedup(s_last.speedup_vs_geomdl)}**"
        else:
            shared_n = "—"
            g_spd = "—"
        sp_shared = [p for p in r.points if p.speedup_vs_scipy is not None]
        if sp_shared:
            sp_last = sp_shared[-1]
            sp_spd = (
                f"**{_fmt_speedup(sp_last.speedup_vs_scipy)}**"
                if sp_last.n == last.n
                else f"**{_fmt_speedup(sp_last.speedup_vs_scipy)}** (@ `{sp_last.n_label}`)"
            )
        else:
            sp_spd = "—"
        lines.append(
            f"| `{r.algo_id}` | `{last.n_label}` | `{_fmt_latency(last.rtgeomdl_ms)}` | `{shared_n}` | {g_spd} | {sp_spd} | [`{r.algo_id}.svg`](./{r.algo_id}.svg) |"
        )

    lines.append("")
    lines.append("## Per-Algorithm 2D Log-Log Charts")
    lines.append("")
    for r in results:
        lines.append(f"### {r.title} (`{r.algo_id}`)")
        lines.append("")
        lines.append(f"![{r.title}](./{r.algo_id}.svg)")
        lines.append("")
    return "\n".join(lines)


def run_scaling(args: argparse.Namespace) -> int:
    all_specs = build_algo_specs()
    if args.suite and "all" not in args.suite:
        all_specs = [s for s in all_specs if s.suite in args.suite]
    if args.algo:
        wanted = set(args.algo)
        all_specs = [s for s in all_specs if s.algo_id in wanted]
    if not all_specs:
        print("No algorithms matched selection.", file=sys.stderr)
        return 2

    if args.quick:
        timing_kwargs = dict(warmup=1, min_rounds=3, max_rounds=10, target_total_s=0.06, max_wall_s=1.0)
    else:
        timing_kwargs = dict(warmup=2, min_rounds=5, max_rounds=20, target_total_s=0.15, max_wall_s=2.0)

    env = collect_environment_info()
    try:
        env["load_avg_1m"] = round(os.getloadavg()[0], 2)
    except (OSError, AttributeError):
        env["load_avg_1m"] = None
    env["timing_mode"] = "interleaved"
    env["min_rounds"] = timing_kwargs["min_rounds"]
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Exponential Industrial Scaling Suite (Interleaved A/B) | {env['os']} ({env['cpu_count']} cores, load1m={env.get('load_avg_1m')}) | "
        f"rtgeomdl {env['rtgeomdl']} vs geomdl {env['geomdl']} vs scipy {env['scipy']}"
    )
    print("=" * 112)

    results: list[AlgoScalingResult] = []
    any_parity_fail = False

    for spec in all_specs:
        sizes = spec.quick_sizes if args.quick else spec.sizes
        algo_res = AlgoScalingResult(
            algo_id=spec.algo_id,
            suite=spec.suite,
            title=spec.title,
            subtitle=spec.subtitle,
            x_label=spec.x_label,
            scipy_label=spec.scipy_label,
        )
        print(f"\n[{spec.algo_id}] {spec.title}")
        print(f"  {'N':>10} {'rtgeomdl':>12} {'geomdl':>14} {'vs geomdl':>11} {'scipy':>12} {'vs scipy':>10} {'max_err':>10}")

        geomdl_cutoff_hit = False
        scipy_cutoff_hit = False
        for raw_size in sizes:
            n_val = raw_size * raw_size if spec.grid_square else raw_size
            n_label, rt_fn, g_fn, sp_fn, verify_fn = spec.build_case(raw_size)

            active_fns: dict[str, Callable[[], Any]] = {"rt": rt_fn}
            g_skip_reason: Optional[str] = None
            if g_fn is None:
                g_skip_reason = "N/A"
            elif geomdl_cutoff_hit:
                g_skip_reason = f"skipped (prev N > {args.max_ref_s:.1f}s)"
            else:
                t0_g = time.perf_counter()
                _ = g_fn()
                dt_g_s = time.perf_counter() - t0_g
                if dt_g_s > args.max_ref_s:
                    geomdl_cutoff_hit = True
                    g_skip_reason = f"skipped (probe {dt_g_s:.2f}s > {args.max_ref_s:.1f}s)"
                else:
                    active_fns["g"] = g_fn

            if sp_fn is not None and not scipy_cutoff_hit:
                t0_s = time.perf_counter()
                _ = sp_fn()
                dt_s_s = time.perf_counter() - t0_s
                if dt_s_s > args.max_ref_s:
                    scipy_cutoff_hit = True
                else:
                    active_fns["sp"] = sp_fn

            stats_map, last_outputs = _measure_interleaved(active_fns, **timing_kwargs)
            rt_stats = stats_map["rt"]
            g_stats = stats_map.get("g")
            sp_stats = stats_map.get("sp")
            if g_stats is not None and g_stats.median_ms > args.max_ref_s * 1_000.0:
                geomdl_cutoff_hit = True
            if sp_stats is not None and sp_stats.median_ms > args.max_ref_s * 1_000.0:
                scipy_cutoff_hit = True

            err_g: Optional[float] = None
            err_sp: Optional[float] = None
            parity_ok = True
            if not args.no_verify:
                rt_out = last_outputs["rt"]
                g_out = last_outputs.get("g")
                sp_out = last_outputs.get("sp")
                err_g, err_sp = verify_fn(rt_out, g_out, sp_out)
                if err_g is not None and err_g > spec.atol:
                    parity_ok = False
                if err_sp is not None and err_sp > spec.atol:
                    parity_ok = False
                if not parity_ok:
                    any_parity_fail = True

            spd_g = (g_stats.median_ms / rt_stats.median_ms) if g_stats is not None else None
            spd_sp = (sp_stats.median_ms / rt_stats.median_ms) if sp_stats is not None else None

            pt = ScalePoint(
                n=n_val,
                n_label=n_label,
                rtgeomdl_ms=rt_stats.median_ms,
                rtgeomdl_min_ms=rt_stats.min_ms,
                rtgeomdl_p95_ms=rt_stats.p95_ms,
                geomdl_ms=g_stats.median_ms if g_stats is not None else None,
                geomdl_min_ms=g_stats.min_ms if g_stats is not None else None,
                geomdl_p95_ms=g_stats.p95_ms if g_stats is not None else None,
                geomdl_skipped_reason=g_skip_reason,
                scipy_ms=sp_stats.median_ms if sp_stats is not None else None,
                scipy_min_ms=sp_stats.min_ms if sp_stats is not None else None,
                scipy_p95_ms=sp_stats.p95_ms if sp_stats is not None else None,
                speedup_vs_geomdl=spd_g,
                speedup_vs_scipy=spd_sp,
                max_err_geomdl=err_g,
                max_err_scipy=err_sp,
                parity_ok=parity_ok,
            )
            algo_res.points.append(pt)

            g_disp = (
                _fmt_latency(g_stats.median_ms)
                if g_stats is not None
                else ("N/A" if g_fn is None else "cutoff (>ref)")
            )
            sp_disp = (
                _fmt_latency(sp_stats.median_ms)
                if sp_stats is not None
                else ("N/A" if sp_fn is None else "cutoff (>ref)")
            )
            worst = max((e for e in (err_g, err_sp) if e is not None), default=None)
            err_disp = f"{worst:.1e}" if worst is not None else "—"
            print(
                f"  {n_label:>10} {_fmt_latency(rt_stats.median_ms):>12} {g_disp:>14} "
                f"{_fmt_speedup(spd_g):>11} {sp_disp:>12} {_fmt_speedup(spd_sp):>10} {err_disp:>10}"
            )

        results.append(algo_res)

        svg_path = out_dir / f"{spec.algo_id}.svg"
        svg_path.write_text(render_single_svg(algo_res, env), encoding="utf-8")

    overview_path = out_dir / "overview_scaling.svg"
    overview_path.write_text(render_overview_svg(results, env), encoding="utf-8")

    json_path = out_dir / "scaling_results.json"
    json_path.write_text(
        json.dumps({"environment": env, "algorithms": [asdict(r) for r in results]}, indent=2) + "\n",
        encoding="utf-8",
    )

    md_path = out_dir / "scaling_summary.md"
    md_path.write_text(render_markdown_summary(results, env), encoding="utf-8")

    print("\n" + "=" * 112)
    print(f"Saved {len(results)} per-algorithm SVG charts + overview dashboard to: {out_dir}")
    print(f"  - Overview: {overview_path}")
    print(f"  - Summary:  {md_path}")
    print(f"  - Dataset:  {json_path}")

    return 1 if any_parity_fail else 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run exponential-scale industrial NURBS benchmarks and save 2D log-log SVG plots."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("benchmarks/charts"),
        help="Output directory for per-algorithm SVGs, overview dashboard, JSON, and Markdown (default: benchmarks/charts).",
    )
    parser.add_argument(
        "--suite",
        nargs="+",
        default=["all"],
        choices=[
            "all",
            "curve_eval",
            "curve_ders",
            "layer0_basis",
            "layer0_knot_param",
            "curve_ops",
            "query",
            "fitting",
            "rational_fitting",
            "surface_eval",
            "surface_ops",
            "surface_fitting",
        ],
        help="Filter by benchmark suite.",
    )
    parser.add_argument(
        "--algo",
        nargs="+",
        default=None,
        help="Filter by specific algorithm ID(s) (e.g. rational_3d_p3_eval param_curve_chord).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a sparser exponential grid (powers of 10) with fewer timing rounds.",
    )
    parser.add_argument(
        "--max-ref-s",
        type=float,
        default=0.8,
        help="Skip larger N for slow reference library (geomdl) once a point exceeds this median latency in seconds (default: 0.8).",
    )
    parser.add_argument("--no-verify", action="store_true", help="Skip numerical parity checks.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(run_scaling(parse_args()))
