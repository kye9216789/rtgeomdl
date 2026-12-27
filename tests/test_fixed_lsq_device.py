from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
from threading import Barrier
from unittest.mock import patch
import weakref

import numpy as np
import pytest

import rtgeomdl as rt

BSpline = pytest.importorskip("scipy.interpolate").BSpline


def _scipy_qr_map(
    t: np.ndarray,
    k: np.ndarray,
    degree: int,
    pin: bool,
    lam: float,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    n = len(k) - degree - 1
    spline = BSpline(k, np.eye(n), degree)
    sw = np.ones(len(t)) if weights is None else np.sqrt(weights)
    a = spline(t) * sw[:, None]
    rhs = np.diag(sw)
    if lam > 0.0 and degree >= 2:
        order = max(2, (degree - 1 + 1) // 2 + 1)
        xi, wi = np.polynomial.legendre.leggauss(order)
        uniq = np.unique(k)
        lo, hi = uniq[:-1], uniq[1:]
        half = 0.5 * (hi - lo)
        mid = 0.5 * (hi + lo)
        nodes = mid[:, None] + half[:, None] * xi[None, :]
        sqrt_w = np.sqrt(lam * half[:, None] * wi[None, :])
        penalty = spline(nodes.reshape(-1), nu=2) * sqrt_w.reshape(-1, 1)
        a = np.vstack((a, penalty))
        rhs = np.pad(rhs, ((0, len(a) - len(t)), (0, 0)))
    out = np.zeros((n, len(t)))
    if not pin:
        q, r = np.linalg.qr(a)
        return np.linalg.solve(r, q.T @ rhs)
    u_min, u_max = k[degree], k[n]
    exact_start = t[0] == u_min
    exact_end = t[-1] == u_max
    if exact_start and exact_end:
        out[0, 0] = 1.0
        out[-1, -1] = 1.0
        if n == 2:
            return out
        rhs = rhs - a @ out
        q, r = np.linalg.qr(a[:, 1:-1])
        out[1:-1] = np.linalg.solve(r, q.T @ rhs)
        return out
    c_start = spline(t[0])
    c_end = spline(t[-1])
    if n == 2:
        m_end = np.vstack((c_start, c_end))
        out[[0, 1], [0, -1]] = 1.0
        return np.linalg.solve(m_end, out)
    e0 = np.zeros(len(t))
    e0[0] = 1.0
    e1 = np.zeros(len(t))
    e1[-1] = 1.0
    keep = np.ones(len(t), dtype=bool)
    if not exact_start:
        keep[0] = False
    if not exact_end:
        keep[-1] = False
    a_data = a[: len(t)]
    a_pen = a[len(t) :]
    rhs_data = rhs[: len(t)]
    rhs_pen = rhs[len(t) :]
    a_use = np.vstack((a_data[keep], a_pen))
    rhs_use = np.vstack((rhs_data[keep], rhs_pen))
    ata = a_use.T @ a_use
    atb = a_use.T @ rhs_use
    c_mat = np.vstack((c_start, c_end))
    d_mat = np.vstack((e0, e1))
    kkt = np.block([[ata, c_mat.T], [c_mat, np.zeros((2, 2))]])
    sol = np.linalg.solve(kkt, np.vstack((atb, d_mat)))
    return sol[:n]


def _make_curve_cases():
    t_nonunif = np.linspace(0.0, 1.0, 29) ** 1.4
    k_nonunif = np.r_[np.zeros(4), 0.17, 0.58, np.ones(4)]
    w_zero = np.linspace(0.3, 2.1, len(t_nonunif))
    w_zero[3::5] = 0.0
    w_ratio = np.linspace(1.0, 5.0, len(t_nonunif))
    w_ratio[5] = 1e7
    t_interp = np.linspace(0.0, 1.0, 6)
    k_interp = rt.average_knots(3, t_interp)
    t_two = np.linspace(0.0, 1.0, 9)
    k_two = np.array([0.0, 0.0, 1.0, 1.0])
    t_off = t_nonunif.copy()
    t_off[0] = 1e-13
    t_off[-1] = 1.0 - 1e-13
    t_ill = np.linspace(0.0, 1.0, 32) ** 64
    k_ill = np.r_[np.zeros(4), np.ones(4)]
    return [
        ("unpinned_chol", t_nonunif, k_nonunif, 3, 6, None, False, 0.0),
        ("pinned_chol", t_nonunif, k_nonunif, 3, 6, None, True, 0.0),
        ("unpinned_smooth", t_nonunif, k_nonunif, 3, 6, w_zero, False, 1e-2),
        ("pinned_smooth_zero_w", t_nonunif, k_nonunif, 3, 6, w_zero, True, 1e-2),
        ("unpinned_high_w_qr", t_nonunif, k_nonunif, 3, 6, w_ratio, False, 0.0),
        ("pinned_high_lam_qr", t_nonunif, k_nonunif, 3, 6, None, True, 1e9),
        ("direct_interp", t_interp, k_interp, 3, 6, None, False, 0.0),
        ("pinned_two_ctrl", t_two, k_two, 1, 2, None, True, 0.0),
        ("offset_pin_qr", t_off, k_nonunif, 3, 6, w_zero, True, 1e-3),
        ("ill_conditioned", t_ill, k_ill, 3, 4, None, False, 0.0),
    ]


@pytest.mark.parametrize(
    "name,t,k,deg,n_ctrl,w,pin,lam",
    _make_curve_cases(),
    ids=[c[0] for c in _make_curve_cases()],
)
def test_curve_operator_matches_rust_and_scipy(name, t, k, deg, n_ctrl, w, pin, lam):
    plan = rt.CurveLsqDiffPlan(t, k, deg, n_ctrl, point_weights=w, pin_endpoints=pin, smoothing_lambda=lam)
    op = plan._operator_matrix()
    assert op is not None
    assert op.shape == (n_ctrl, len(t))
    ref = _scipy_qr_map(t, k, deg, pin, lam, w)
    tol = 1e-9 if name in ("ill_conditioned", "pinned_high_lam_qr", "unpinned_high_w_qr") else 1e-11
    np.testing.assert_allclose(op, ref, rtol=tol, atol=tol)
    rng = np.random.default_rng(123)
    x = rng.normal(size=(len(t), 4))
    g = rng.normal(size=(n_ctrl, 4))
    np.testing.assert_allclose(op @ x, plan.solve(x), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(op.T @ g, plan.vjp(g), rtol=1e-11, atol=1e-11)
    if name == "pinned_high_lam_qr":
        assert np.allclose(op.sum(axis=1), 1.0, atol=1e-10)
    else:
        np.testing.assert_allclose(op.sum(axis=1), 1.0, atol=1e-11)


def test_rank_deficient_and_memory_guard():
    k = np.r_[np.zeros(4), np.ones(4)]
    with pytest.raises(ValueError):
        rt.CurveLsqDiffPlan(np.zeros(10), k, 3, 4, pin_endpoints=False)

    t = np.linspace(0.0, 1.0, 17)
    kc = np.r_[np.zeros(4), 0.5, np.ones(4)]
    plan_c = rt.CurveLsqDiffPlan(t, kc, 3, 5, pin_endpoints=True, smoothing_lambda=1e-2)
    assert plan_c._operator_matrix(5 * 17 * 8 - 1) is None
    assert plan_c._operator_matrix(5 * 17 * 8) is not None

    u = np.linspace(0.0, 1.0, 11)
    v = np.linspace(0.0, 1.0, 15)
    ku = np.r_[np.zeros(3), 0.4, np.ones(3)]
    kv = np.r_[np.zeros(4), 0.5, np.ones(4)]
    plan_s = rt.SurfaceLsqDiffPlan(u, v, ku, kv, 2, 3, 4, 5, pin_endpoints=True, smoothing_lambda=1e-2)
    assert plan_s._operator_matrices(5 * 15 * 8 - 1) is None
    pair = plan_s._operator_matrices(5 * 15 * 8)
    assert pair is not None
    assert pair[0].shape == (4, 11)
    assert pair[1].shape == (5, 15)


@pytest.mark.parametrize("pin,lam", [(False, 0.0), (True, 0.0), (True, 1e-2)])
def test_torch_cpu_curve_and_surface_device_zero_roundtrip(pin, lam):
    torch = pytest.importorskip("torch")
    from rtgeomdl.torch import _device_lsq, ops_project_fit as ops

    rng = np.random.default_rng(259)
    t = np.linspace(0.0, 1.0, 23) ** 1.3
    k = np.r_[np.zeros(4), 0.25, 0.62, np.ones(4)]
    w = np.linspace(0.4, 1.8, len(t))
    w[3::6] = 0.0
    plan_c = rt.CurveLsqDiffPlan(t, k, 3, 6, point_weights=w, pin_endpoints=pin, smoothing_lambda=lam)
    ref_c = _scipy_qr_map(t, k, 3, pin, lam, w)

    pts_np = rng.normal(size=(5, len(t), 3))
    g_c_np = rng.normal(size=(5, 6, 3))
    pts = torch.tensor(pts_np, dtype=torch.float64, requires_grad=True)
    g_c = torch.tensor(g_c_np, dtype=torch.float64)

    warm = ops.fit_curve_lsq_with_plan(pts, plan_c)
    torch.autograd.grad(warm, pts, g_c)

    with (
        patch.object(ops, "_to_f64_numpy", side_effect=AssertionError("unexpected D2H")),
        patch.object(ops, "_solve_curve_plan_host", side_effect=AssertionError("unexpected host solve")),
        patch.object(ops, "_vjp_curve_plan_host", side_effect=AssertionError("unexpected host vjp")),
    ):
        out_c = ops.fit_curve_lsq_with_plan(pts, plan_c)
        (grad_c,) = torch.autograd.grad(out_c, pts, g_c)
        (grad_sq,) = torch.autograd.grad(out_c.pow(2).sum(), pts, create_graph=True)
        (hess_v,) = torch.autograd.grad(grad_sq, pts, torch.ones_like(pts))
        out_exp, _, _ = ops.fit_curve_lsq(
            pts[0], 3, 6, params=t, knots=k, point_weights=w, pin_endpoints=pin, smoothing_lambda=lam
        )
        (grad_exp,) = torch.autograd.grad(out_exp, pts, g_c[0])

    np.testing.assert_allclose(out_c.detach().numpy(), np.einsum("ij,bjd->bid", ref_c, pts_np), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(grad_c.detach().numpy(), np.einsum("ij,bid->bjd", ref_c, g_c_np), rtol=1e-11, atol=1e-11)
    expected_hv = 2.0 * np.einsum("ij,ik,bkd->bjd", ref_c, ref_c, np.ones_like(pts_np))
    np.testing.assert_allclose(hess_v.detach().numpy(), expected_hv, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(out_c[0].detach().numpy(), plan_c.solve(pts_np[0]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(grad_c[0].detach().numpy(), plan_c.vjp(g_c_np[0]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out_exp.detach().numpy(), out_c[0].detach().numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(grad_exp[0].detach().numpy(), grad_c[0].detach().numpy(), rtol=1e-12, atol=1e-12)

    u = np.linspace(0.0, 1.0, 13) ** 1.2
    v = np.linspace(0.0, 1.0, 17) ** 1.6
    ku = np.r_[np.zeros(4), 0.4, np.ones(4)]
    kv = np.r_[np.zeros(4), 0.2, 0.65, np.ones(4)]
    plan_s = rt.SurfaceLsqDiffPlan(u, v, ku, kv, 3, 3, 5, 6, pin_endpoints=pin, smoothing_lambda=lam)
    ref_u = _scipy_qr_map(u, ku, 3, pin, lam)
    ref_v = _scipy_qr_map(v, kv, 3, pin, lam)

    grid_np = rng.normal(size=(3, len(u), len(v), 4))
    g_s_np = rng.normal(size=(3, 5, 6, 4))
    grid = torch.tensor(grid_np, dtype=torch.float64, requires_grad=True)
    g_s = torch.tensor(g_s_np, dtype=torch.float64)

    warm_s = ops.fit_surface_lsq_with_plan(grid, plan_s)
    torch.autograd.grad(warm_s, grid, g_s)

    with (
        patch.object(ops, "_to_f64_numpy", side_effect=AssertionError("unexpected D2H")),
        patch.object(ops, "_solve_surface_plan_host", side_effect=AssertionError("unexpected host solve")),
        patch.object(ops, "_vjp_surface_plan_host", side_effect=AssertionError("unexpected host vjp")),
    ):
        out_s = ops.fit_surface_lsq_with_plan(grid, plan_s)
        (grad_s,) = torch.autograd.grad(out_s, grid, g_s)
        out_sexp, *_ = ops.fit_surface_lsq(
            grid[0], 3, 3, 5, 6, params_u=u, params_v=v, knots_u=ku, knots_v=kv, pin_endpoints=pin, smoothing_lambda=lam
        )
        (grad_sexp,) = torch.autograd.grad(out_sexp, grid, g_s[0])

    expected_s = np.einsum("im,jn,bmnd->bijd", ref_u, ref_v, grid_np)
    expected_gs = np.einsum("im,jn,bijd->bmnd", ref_u, ref_v, g_s_np)
    np.testing.assert_allclose(out_s.detach().numpy(), expected_s, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(grad_s.detach().numpy(), expected_gs, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(out_s[0].detach().numpy(), plan_s.solve(grid_np[0]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(grad_s[0].detach().numpy(), plan_s.vjp(g_s_np[0]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out_sexp.detach().numpy(), out_s[0].detach().numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(grad_sexp[0].detach().numpy(), grad_s[0].detach().numpy(), rtol=1e-12, atol=1e-12)

    with patch.object(_device_lsq, "MAX_OPERATOR_BYTES", 8):
        fallback_plan = rt.CurveLsqDiffPlan(t, k, 3, 6, point_weights=w, pin_endpoints=pin, smoothing_lambda=lam)
        assert _device_lsq._get_curve_operator(fallback_plan, torch.device("cpu"), torch.float64, max_bytes=8) is None
    with patch.object(_device_lsq, "_get_curve_operator", return_value=None):
        fb_out = ops.fit_curve_lsq_with_plan(pts[0], plan_c)
        np.testing.assert_allclose(fb_out.detach().numpy(), plan_c.solve(pts_np[0]), rtol=1e-12, atol=1e-12)


def test_torch_translation_extreme_and_compile():
    torch = pytest.importorskip("torch")
    from rtgeomdl.torch import ops_project_fit as ops

    t = np.linspace(0.0, 1.0, 17)
    k = np.r_[np.zeros(4), 0.5, np.ones(4)]
    plan = rt.CurveLsqDiffPlan(t, k, 3, 5, pin_endpoints=True, smoothing_lambda=1e-2)
    huge = torch.full((len(t), 3), float(np.finfo(np.float32).max), dtype=torch.float32, requires_grad=True)
    y_huge = ops.fit_curve_lsq_with_plan(huge, plan)
    assert torch.isfinite(y_huge).all()
    torch.testing.assert_close(y_huge, huge[:5], rtol=0, atol=0)
    (g_huge,) = torch.autograd.grad(y_huge.sum(), huge)
    assert torch.isfinite(g_huge).all()

    pts = torch.randn((4, len(t), 3), dtype=torch.float64, requires_grad=True)
    _ = ops.fit_curve_lsq_with_plan(pts, plan)

    def fn(x):
        return ops.fit_curve_lsq_with_plan(x, plan)

    try:
        compiled = torch.compile(fn, fullgraph=True)
        with patch.object(ops, "_to_f64_numpy", side_effect=AssertionError("unexpected D2H")):
            out = compiled(pts)
            (grad,) = torch.autograd.grad(out.sum(), pts)
    finally:
        torch._dynamo.reset()
    ref_out = fn(pts)
    (ref_grad,) = torch.autograd.grad(ref_out.sum(), pts)
    torch.testing.assert_close(out, ref_out, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(grad, ref_grad, rtol=1e-12, atol=1e-12)


@pytest.mark.mps_parity
@pytest.mark.requires_capability("mps")
def test_torch_mps_fixed_lsq_zero_roundtrip():
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    from rtgeomdl.torch import ops_project_fit as ops

    rng = np.random.default_rng(215)
    t = np.linspace(0.0, 1.0, 29) ** 1.4
    k = np.r_[np.zeros(4), 0.17, 0.6, np.ones(4)]
    w = np.linspace(0.25, 2.0, len(t))
    w[4::5] = 0.0
    for pin, lam in ((False, 0.0), (True, 0.0), (True, 1e-3)):
        plan = rt.CurveLsqDiffPlan(t, k, 3, 6, point_weights=w, pin_endpoints=pin, smoothing_lambda=lam)
        x_np = rng.normal(size=(4, len(t), 3))
        g_np = rng.normal(size=(4, 6, 3))
        x_mps = torch.tensor(x_np, dtype=torch.float32, device="mps", requires_grad=True)
        g_mps = torch.tensor(g_np, dtype=torch.float32, device="mps")

        y_w = ops.fit_curve_lsq_with_plan(x_mps, plan)
        torch.autograd.grad(y_w, x_mps, g_mps)

        with (
            patch.object(ops, "_to_f64_numpy", side_effect=AssertionError("unexpected D2H")),
            patch.object(ops, "_solve_curve_plan_host", side_effect=AssertionError("unexpected host solve")),
            patch.object(ops, "_vjp_curve_plan_host", side_effect=AssertionError("unexpected host vjp")),
        ):
            y_mps = ops.fit_curve_lsq_with_plan(x_mps, plan)
            (gx_mps,) = torch.autograd.grad(y_mps, x_mps, g_mps)

        assert y_mps.device.type == "mps" and y_mps.dtype == torch.float32
        assert gx_mps.device.type == "mps" and gx_mps.dtype == torch.float32
        ref_y = np.stack([plan.solve(item) for item in x_np], axis=0)
        ref_gx = np.stack([plan.vjp(item) for item in g_np], axis=0)
        np.testing.assert_allclose(y_mps.detach().cpu().numpy(), ref_y, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(gx_mps.detach().cpu().numpy(), ref_gx, rtol=1e-4, atol=1e-4)

    u = np.linspace(0.0, 1.0, 13) ** 1.2
    v = np.linspace(0.0, 1.0, 19) ** 1.7
    ku = np.r_[np.zeros(4), 0.4, np.ones(4)]
    kv = np.r_[np.zeros(4), 0.15, 0.55, np.ones(4)]
    for pin, lam in ((False, 0.0), (True, 1e-3)):
        plan_s = rt.SurfaceLsqDiffPlan(u, v, ku, kv, 3, 3, 5, 6, pin_endpoints=pin, smoothing_lambda=lam)
        gs_np = rng.normal(size=(2, len(u), len(v), 3))
        cot_np = rng.normal(size=(2, 5, 6, 3))
        gs_mps = torch.tensor(gs_np, dtype=torch.float32, device="mps", requires_grad=True)
        cot_mps = torch.tensor(cot_np, dtype=torch.float32, device="mps")

        ys_w = ops.fit_surface_lsq_with_plan(gs_mps, plan_s)
        torch.autograd.grad(ys_w, gs_mps, cot_mps)

        with (
            patch.object(ops, "_to_f64_numpy", side_effect=AssertionError("unexpected D2H")),
            patch.object(ops, "_solve_surface_plan_host", side_effect=AssertionError("unexpected host solve")),
            patch.object(ops, "_vjp_surface_plan_host", side_effect=AssertionError("unexpected host vjp")),
        ):
            ys_mps = ops.fit_surface_lsq_with_plan(gs_mps, plan_s)
            (ggs_mps,) = torch.autograd.grad(ys_mps, gs_mps, cot_mps)

        assert ys_mps.device.type == "mps" and ys_mps.dtype == torch.float32
        assert ggs_mps.device.type == "mps" and ggs_mps.dtype == torch.float32
        ref_ys = np.stack([plan_s.solve(item) for item in gs_np], axis=0)
        ref_ggs = np.stack([plan_s.vjp(item) for item in cot_np], axis=0)
        np.testing.assert_allclose(ys_mps.detach().cpu().numpy(), ref_ys, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(ggs_mps.detach().cpu().numpy(), ref_ggs, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("pin,lam", [(False, 0.0), (True, 0.0), (True, 1e-3)])
def test_jax_fixed_lsq_zero_callback_jit_vmap_grad_jvp(pin, lam):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    import rtgeomdl.jax as rtj

    rng = np.random.default_rng(224)
    t = np.linspace(0.0, 1.0, 23) ** 1.3
    k = np.r_[np.zeros(4), 0.2, 0.6, np.ones(4)]
    w = np.linspace(0.3, 1.9, len(t))
    w[4::6] = 0.0
    plan_c = rt.CurveLsqDiffPlan(t, k, 3, 6, point_weights=w, pin_endpoints=pin, smoothing_lambda=lam)
    ref_c = _scipy_qr_map(t, k, 3, pin, lam, w)
    pts_np = rng.normal(size=(4, len(t), 3)).astype(np.float64 if jax.config.jax_enable_x64 else np.float32)
    pts = jnp.asarray(pts_np)
    tan = jnp.asarray(rng.normal(size=pts_np.shape).astype(pts_np.dtype))
    tol = 1e-11 if jax.config.jax_enable_x64 else 1e-4

    def c_loss(x):
        return jnp.sum(rtj.fit_curve_lsq_with_plan(x, plan_c) ** 2)

    def c_explicit(x):
        return jnp.sum(
            rtj.fit_curve_lsq(
                x, 3, 6, params=t, knots=k, point_weights=w, pin_endpoints=pin, smoothing_lambda=lam
            )[0]
            ** 2
        )

    for label, fn in (("plan", c_loss), ("explicit", c_explicit)):
        vg = jax.vmap(jax.value_and_grad(fn))
        jaxpr = str(jax.make_jaxpr(vg)(pts))
        assert "pure_callback" not in jaxpr, label
        assert "debug_callback" not in jaxpr and "callback" not in jaxpr, label
        vals, grads = jax.jit(vg)(pts)
        ref_p = np.einsum("ij,bjd->bid", ref_c, pts_np)
        ref_v = np.sum(ref_p**2, axis=(1, 2))
        ref_g = 2.0 * np.einsum("ij,bid->bjd", ref_c, ref_p)
        np.testing.assert_allclose(np.asarray(vals), ref_v, rtol=tol, atol=tol)
        np.testing.assert_allclose(np.asarray(grads), ref_g, rtol=tol, atol=tol)

    prim, tang = jax.jit(
        lambda x, tx: jax.jvp(lambda z: rtj.fit_curve_lsq_with_plan(z, plan_c), (x,), (tx,))
    )(pts, tan)
    np.testing.assert_allclose(np.asarray(tang), np.einsum("ij,bjd->bid", ref_c, np.asarray(tan)), rtol=tol, atol=tol)
    assert prim.shape == (4, 6, 3)

    u = np.linspace(0.0, 1.0, 11) ** 1.2
    v = np.linspace(0.0, 1.0, 15) ** 1.6
    ku = np.r_[np.zeros(4), 0.4, np.ones(4)]
    kv = np.r_[np.zeros(4), 0.25, 0.7, np.ones(4)]
    plan_s = rt.SurfaceLsqDiffPlan(u, v, ku, kv, 3, 3, 5, 6, pin_endpoints=pin, smoothing_lambda=lam)
    ref_u = _scipy_qr_map(u, ku, 3, pin, lam)
    ref_v = _scipy_qr_map(v, kv, 3, pin, lam)
    grid_np = rng.normal(size=(2, len(u), len(v), 3)).astype(pts_np.dtype)
    grid = jnp.asarray(grid_np)

    def s_loss(x):
        return jnp.sum(rtj.fit_surface_lsq_with_plan(x, plan_s) ** 2)

    vg_s = jax.vmap(jax.value_and_grad(s_loss))
    jaxpr_s = str(jax.make_jaxpr(vg_s)(grid))
    assert "pure_callback" not in jaxpr_s
    assert "callback" not in jaxpr_s
    vals_s, grads_s = jax.jit(vg_s)(grid)
    ref_ps = np.einsum("im,jn,bmnd->bijd", ref_u, ref_v, grid_np)
    ref_vs = np.sum(ref_ps**2, axis=(1, 2, 3))
    ref_gs = 2.0 * np.einsum("im,jn,bijd->bmnd", ref_u, ref_v, ref_ps)
    np.testing.assert_allclose(np.asarray(vals_s), ref_vs, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(grads_s), ref_gs, rtol=tol, atol=tol)


def test_plan_weakref_cache_releases():
    torch = pytest.importorskip("torch")
    from rtgeomdl.torch import _device_lsq, ops_project_fit as ops

    t = np.linspace(0.0, 1.0, 12)
    k = np.r_[np.zeros(4), 0.5, np.ones(4)]
    plan = rt.CurveLsqDiffPlan(t, k, 3, 5)
    ref = weakref.ref(plan)
    x = torch.randn((len(t), 2), dtype=torch.float64)
    _ = ops.fit_curve_lsq_with_plan(x, plan)
    assert plan in _device_lsq._CURVE_CACHE
    del plan
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("pin_offset", [False, True], ids=["exact_pin", "offset_pin"])
def test_b1_zero_weight_outlier_invariant_torch_and_jax(pin_offset: bool):
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from rtgeomdl.torch import ops_project_fit as tops
    import rtgeomdl.jax as rtj

    t = np.linspace(0.0, 1.0, 17)
    if pin_offset:
        t[0] = 1e-13
        t[-1] = 1.0 - 1e-13
    k = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    w = np.ones(17, dtype=np.float64)
    w[7] = 0.0
    plan = rt.CurveLsqDiffPlan(t, k, 3, 5, point_weights=w, pin_endpoints=True)

    pts_clean = np.stack([t, t], axis=-1).astype(np.float32)
    pts_outlier = pts_clean.copy()
    pts_outlier[7, 0] = 1e6
    ref_x = plan.solve(pts_clean.astype(np.float64))[:, 0]
    expected_x = np.array([0.0, 1.0 / 6.0, 0.5, 5.0 / 6.0, 1.0], dtype=np.float64)
    if not pin_offset:
        np.testing.assert_allclose(ref_x, expected_x, rtol=1e-12, atol=1e-12)

    tc_clean_in = torch.tensor(pts_clean, requires_grad=True)
    tc_out_in = torch.tensor(pts_outlier, requires_grad=True)
    tc_clean = tops.fit_curve_lsq_with_plan(tc_clean_in, plan)
    tc_out = tops.fit_curve_lsq_with_plan(tc_out_in, plan)
    torch.testing.assert_close(tc_out, tc_clean, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(tc_out[:, 0].detach().numpy(), ref_x, rtol=1e-6, atol=1e-6)
    cot_t = torch.arange(1, tc_out.numel() + 1, dtype=torch.float32).reshape_as(tc_out)
    (g_tc_clean,) = torch.autograd.grad(tc_clean, tc_clean_in, cot_t)
    (g_tc_out,) = torch.autograd.grad(tc_out, tc_out_in, cot_t)
    torch.testing.assert_close(g_tc_out, g_tc_clean, rtol=0.0, atol=0.0)
    assert float(g_tc_out[7].abs().max()) == 0.0

    jx_clean_in = jnp.asarray(pts_clean)
    jx_out_in = jnp.asarray(pts_outlier)
    jx_clean = rtj.fit_curve_lsq_with_plan(jx_clean_in, plan)
    jx_out = rtj.fit_curve_lsq_with_plan(jx_out_in, plan)
    np.testing.assert_array_equal(np.asarray(jx_out), np.asarray(jx_clean))
    np.testing.assert_allclose(np.asarray(jx_out)[:, 0], ref_x, rtol=1e-6, atol=1e-6)
    cot_j = jnp.asarray(cot_t.numpy())
    _, vjp_clean = jax.vjp(lambda z: rtj.fit_curve_lsq_with_plan(z, plan), jx_clean_in)
    _, vjp_out = jax.vjp(lambda z: rtj.fit_curve_lsq_with_plan(z, plan), jx_out_in)
    g_jx_clean = np.asarray(vjp_clean(cot_j)[0])
    g_jx_out = np.asarray(vjp_out(cot_j)[0])
    np.testing.assert_array_equal(g_jx_out, g_jx_clean)
    assert float(np.abs(g_jx_out[7]).max()) == 0.0


def test_b1_zero_weight_endpoint_pin_retained():
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from rtgeomdl.torch import ops_project_fit as tops
    import rtgeomdl.jax as rtj

    t = np.linspace(0.0, 1.0, 17)
    k = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    w = np.ones(17, dtype=np.float64)
    w[0] = 0.0
    w[7] = 0.0
    plan = rt.CurveLsqDiffPlan(t, k, 3, 5, point_weights=w, pin_endpoints=True)
    pts = np.stack([t, t], axis=-1).astype(np.float32)
    pts[0] = [100.0, -50.0]
    pts[7, 0] = 1e6
    ref = plan.solve(pts.astype(np.float64))

    tc = tops.fit_curve_lsq_with_plan(torch.tensor(pts), plan).detach().numpy()
    jx = np.asarray(rtj.fit_curve_lsq_with_plan(jnp.asarray(pts), plan))
    np.testing.assert_allclose(tc, ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(jx, ref, rtol=1e-5, atol=1e-5)


def test_b2_jax_warmed_eager_grad_and_jit_no_reupload():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from rtgeomdl.jax import _device_lsq as jlsq
    import rtgeomdl.jax as rtj

    t = np.linspace(0.0, 1.0, 17)
    k = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    plan_c = rt.CurveLsqDiffPlan(t, k, 3, 5, point_weights=np.ones(17, dtype=np.float64))
    x_c = jnp.ones((17, 2), dtype=dtype)
    cot = jnp.ones((), dtype=dtype)
    g_c_fn = jax.grad(lambda z: jnp.sum(rtj.fit_curve_lsq_with_plan(z, plan_c)))
    jg_c_fn = jax.jit(g_c_fn)

    _ = g_c_fn(x_c)
    _ = g_c_fn(x_c)
    _ = jg_c_fn(x_c)
    _ = jax.vjp(lambda z: jnp.sum(rtj.fit_curve_lsq_with_plan(z, plan_c)), x_c)[1](cot)

    with (
        patch.object(jlsq.jnp, "asarray", side_effect=AssertionError("unexpected jnp.asarray")),
        patch.object(jlsq.jax, "device_put", side_effect=AssertionError("unexpected device_put")),
    ):
        for _ in range(2):
            _ = g_c_fn(x_c)
            _ = jg_c_fn(x_c)

    with jax.transfer_guard_host_to_device("disallow_explicit"):
        for _ in range(2):
            _, vjp_c = jax.vjp(lambda z: jnp.sum(rtj.fit_curve_lsq_with_plan(z, plan_c)), x_c)
            _ = vjp_c(cot)
            _ = jg_c_fn(x_c)

    try:
        with jax.transfer_guard_host_to_device("disallow_explicit"):
            _ = g_c_fn(x_c)
    except Exception as exc:
        assert "[5,17]" not in str(exc), str(exc)

    u = np.linspace(0.0, 1.0, 11)
    v = np.linspace(0.0, 1.0, 13)
    ku = np.r_[np.zeros(4), 0.5, np.ones(4)]
    kv = np.r_[np.zeros(4), 0.5, np.ones(4)]
    plan_s = rt.SurfaceLsqDiffPlan(u, v, ku, kv, 3, 3, 5, 5)
    x_s = jnp.ones((11, 13, 3), dtype=dtype)
    g_s_fn = jax.grad(lambda z: jnp.sum(rtj.fit_surface_lsq_with_plan(z, plan_s)))
    jg_s_fn = jax.jit(g_s_fn)

    _ = g_s_fn(x_s)
    _ = jg_s_fn(x_s)
    _ = jax.vjp(lambda z: jnp.sum(rtj.fit_surface_lsq_with_plan(z, plan_s)), x_s)[1](cot)

    with (
        patch.object(jlsq.jnp, "asarray", side_effect=AssertionError("unexpected jnp.asarray")),
        patch.object(jlsq.jax, "device_put", side_effect=AssertionError("unexpected device_put")),
    ):
        for _ in range(2):
            _ = g_s_fn(x_s)
            _ = jg_s_fn(x_s)

    with jax.transfer_guard_host_to_device("disallow_explicit"):
        for _ in range(2):
            _, vjp_s = jax.vjp(lambda z: jnp.sum(rtj.fit_surface_lsq_with_plan(z, plan_s)), x_s)
            _ = vjp_s(cot)
            _ = jg_s_fn(x_s)

    ref_c = weakref.ref(plan_c)
    ref_s = weakref.ref(plan_s)
    del g_c_fn, jg_c_fn, vjp_c, g_s_fn, jg_s_fn, vjp_s, plan_c, plan_s
    gc.collect()
    assert ref_c() is None
    assert ref_s() is None


def test_jax_fixed_plans_nondefault_device():
    import os
    import subprocess
    import sys

    pytest.importorskip("jax")
    # Device count must be set before JAX initializes its CPU backend.
    probe = """
import jax
import numpy as np
import rtgeomdl as rt
import rtgeomdl.jax as rtj

t = np.linspace(0., 1., 17)
k = np.r_[np.zeros(4), .5, np.ones(4)]
curve = rt.CurveLsqDiffPlan(t, k, 3, 5)
surface = rt.SurfaceLsqDiffPlan(t, t, k, k, 3, 3, 5, 5)
for fn, plan, shape in (
    (rtj.fit_curve_lsq_with_plan, curve, (17, 2)),
    (rtj.fit_surface_lsq_with_plan, surface, (17, 17, 3)),
):
    def fit(x):
        return fn(x, plan)

    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    def evaluate(device):
        z = jax.device_put(data, device)
        y = fit(z)
        g = jax.grad(lambda x: fit(x).sum())(z)
        update = z - g
        gs = jax.grad(lambda x: (fit(x)**2).sum())(z)
        outputs = (y, g, update, gs)
        assert all(a.device == device for a in outputs)
        return [np.asarray(a) for a in outputs]

    for ref, got in zip(evaluate(jax.devices()[0]), evaluate(jax.devices()[1])):
        np.testing.assert_allclose(got, ref, equal_nan=False)
"""
    subprocess.run(
        [sys.executable, "-c", probe], check=True,
        env=dict(os.environ, JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="2"),
    )


def _torch_plan(surface, smoothing=0.01):
    t = np.linspace(0.0, 1.0, 12)
    k = np.r_[np.zeros(4), 0.5, np.ones(4)]
    if surface:
        return rt.SurfaceLsqDiffPlan(t, np.linspace(0.0, 1.0, 9), k, k, 3, 3, 5, 5, smoothing_lambda=smoothing)
    return rt.CurveLsqDiffPlan(t, k, 3, 5, smoothing_lambda=smoothing)


@pytest.mark.parametrize("surface", [False, True], ids=["curve", "surface"])
def test_torch_concurrent_plan_cache(surface):
    torch = pytest.importorskip("torch")
    from rtgeomdl.torch import _device_lsq as lsq

    lookup = lsq._get_surface_operators if surface else lsq._get_curve_operator
    cache = lsq._SURFACE_CACHE if surface else lsq._CURVE_CACHE
    plan = _torch_plan(surface)
    ref = weakref.ref(plan)
    barrier = Barrier(8)

    def get(i):
        dtype = torch.float64 if i % 2 else torch.float32
        barrier.wait(timeout=10)
        return lookup(plan, torch.device("cpu"), dtype)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(get, range(8)))
    assert len(cache[plan].devices) == 2
    for i, (op, mask, pinned) in enumerate(results):
        expected, expected_mask, expected_pins = results[i % 2]
        assert op is expected and mask is expected_mask and pinned == expected_pins
        assert (op[0] if surface else op).dtype == (torch.float64 if i % 2 else torch.float32)
    del plan
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=[pytest.mark.requires_capability("mps"), pytest.mark.mps_parity]),
    pytest.param("cuda", marks=pytest.mark.requires_capability("cuda")),
])
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("surface", [False, True], ids=["curve", "surface"])
def test_torch_fixed_plan_fullgraph(device, backend, surface):
    torch = pytest.importorskip("torch")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from rtgeomdl.torch import ops_project_fit as ops

    fit = ops.fit_surface_lsq_with_plan if surface else ops.fit_curve_lsq_with_plan
    plan = _torch_plan(surface)
    shape = (12, 9, 2) if surface else (12, 2)
    dtype = torch.float32 if device == "mps" else torch.float64
    try:
        compiled = torch.compile(fit, backend=backend, fullgraph=True)
        for batch in (2, 0):
            x = torch.arange(batch * np.prod(shape), device=device, dtype=dtype).reshape(batch, *shape)
            x = x.sin().requires_grad_()
            expected = fit(x, plan)
            with patch.object(ops, "_to_f64_numpy", side_effect=AssertionError("unexpected D2H")):
                actual = compiled(x, plan)
                grad, = torch.autograd.grad(actual.square().sum(), x, create_graph=True)
            reference, = torch.autograd.grad(expected.square().sum(), x, create_graph=True)
            tol = 0.0
            if backend == "inductor":
                tol = 1e-12 if dtype == torch.float64 else 1e-5
            torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
            torch.testing.assert_close(grad, reference, rtol=tol, atol=tol)
            assert grad.requires_grad
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("surface", [False, True], ids=["curve", "surface"])
def test_torch_cold_fullgraph_plan_identity(surface):
    torch = pytest.importorskip("torch")
    import rtgeomdl.torch as rtt

    fit = rtt.fit_surface_lsq_with_plan if surface else rtt.fit_curve_lsq_with_plan
    shape = (12, 9, 2) if surface else (12, 2)
    x = torch.arange(np.prod(shape), dtype=torch.float64).reshape(shape).sin().requires_grad_()
    try:
        compiled = torch.compile(fit, backend="aot_eager", fullgraph=True)
        for plan in (_torch_plan(surface), _torch_plan(surface, 1.0)):
            actual = compiled(x, plan)
            expected = fit(x, plan)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(
                torch.autograd.grad(actual.sum(), x), torch.autograd.grad(expected.sum(), x),
                rtol=0, atol=0,
            )
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=[pytest.mark.requires_capability("mps"), pytest.mark.mps_parity]),
    pytest.param("cuda", marks=pytest.mark.requires_capability("cuda")),
])
@pytest.mark.parametrize("surface", [False, True], ids=["curve", "surface"])
def test_torch_fullgraph_plan_gc_during_compile(device, surface):
    torch = pytest.importorskip("torch")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from rtgeomdl.torch import ops_project_fit as ops

    fit = ops.fit_surface_lsq_with_plan if surface else ops.fit_curve_lsq_with_plan
    shape = (12, 9, 2) if surface else (12, 2)
    x = torch.arange(np.prod(shape), device=device, dtype=torch.float32).reshape(shape).sin()
    prior = [_torch_plan(surface)]
    ref = weakref.ref(prior[0])
    fit(x, prior[0])

    def release_prior(graph, inputs):
        prior.clear()
        gc.collect()
        return graph.forward

    try:
        compiled = torch.compile(fit, backend=release_prior, fullgraph=True)
        for plan in (_torch_plan(surface, 0.1), _torch_plan(surface, 1.0)):
            expected = fit(x, plan)
            torch.testing.assert_close(compiled(x, plan), expected, rtol=0, atol=0)
            assert ref() is None
    finally:
        torch._dynamo.reset()
