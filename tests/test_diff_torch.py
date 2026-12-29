from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import rtgeomdl as rt
from rtgeomdl import torch as rtt


def _curve_fixture(rational: bool = True) -> tuple[np.ndarray, int, torch.Tensor, torch.Tensor | None]:
    knots = np.array([0.0, 0.0, 0.0, 0.0, 0.45, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    ctrlpts = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.5, 1.1, 0.2],
            [1.2, 0.7, -0.3],
            [1.9, -0.4, 0.5],
            [2.5, 0.3, 0.1],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    weights = (
        torch.tensor([1.0, 1.6, 0.75, 1.3, 0.9], dtype=torch.float64, requires_grad=True)
        if rational
        else None
    )
    return knots, 3, ctrlpts, weights


def _surface_fixture(
    rational: bool = True,
) -> tuple[np.ndarray, np.ndarray, int, int, torch.Tensor, torch.Tensor | None]:
    ku = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
    kv = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    nu, nv = 4, 3
    p_np = np.zeros((nu, nv, 3), dtype=np.float64)
    w_np = np.ones((nu, nv), dtype=np.float64)
    for i in range(nu):
        u = i / (nu - 1)
        for j in range(nv):
            v = j / (nv - 1)
            p_np[i, j] = [2.0 * u - 0.2 * v, 1.6 * v + 0.15 * u, 0.3 * np.sin(3.0 * u) * np.cos(2.0 * v)]
            w_np[i, j] = 0.7 + 0.5 * abs(np.cos(i + 2 * j))
    ctrlpts = torch.tensor(p_np, dtype=torch.float64, requires_grad=True)
    weights = torch.tensor(w_np, dtype=torch.float64, requires_grad=True) if rational else None
    return ku, kv, 2, 2, ctrlpts, weights


@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("deriv_order", [0, 1, 2, 3])
def test_torch_curve_layer_gradcheck_gradgradcheck_and_tier2_parity(
    rational: bool, deriv_order: int
) -> None:
    knots, deg, ctrlpts, weights = _curve_fixture(rational)
    params_np = np.array([0.05, 0.28, 0.62, 0.91], dtype=np.float64)
    layer = rtt.NurbsCurveLayer(knots, deg, params_np, deriv_order=deriv_order)

    if rational:
        assert weights is not None
        assert torch.autograd.gradcheck(layer, (ctrlpts, weights), eps=1e-6, atol=1e-6, rtol=1e-5)
        if deriv_order <= 1:
            assert torch.autograd.gradgradcheck(
                layer, (ctrlpts, weights), eps=1e-6, atol=1e-5, rtol=1e-4
            )
    else:
        assert torch.autograd.gradcheck(layer, (ctrlpts,), eps=1e-6, atol=1e-6, rtol=1e-5)
        if deriv_order <= 1:
            assert torch.autograd.gradgradcheck(layer, (ctrlpts,), eps=1e-6, atol=1e-5, rtol=1e-4)

    u_t = torch.tensor(params_np, dtype=torch.float64, requires_grad=True)
    p1 = ctrlpts.detach().clone().requires_grad_(True)
    p2 = ctrlpts.detach().clone().requires_grad_(True)
    w1 = weights.detach().clone().requires_grad_(True) if weights is not None else None
    w2 = weights.detach().clone().requires_grad_(True) if weights is not None else None

    out_tier1 = layer(p1, w1)
    if deriv_order == 0:
        out_tier2 = rtt.eval_curve(u_t, p2, knots, deg, w2)
    else:
        out_tier2 = rtt.eval_curve_ders(u_t, p2, knots, deg, deriv_order, w2)
    torch.testing.assert_close(out_tier1, out_tier2, atol=1e-13, rtol=1e-13)

    g_out = torch.sin(torch.arange(out_tier1.numel(), dtype=torch.float64)).reshape_as(out_tier1)
    out_tier1.backward(g_out)
    out_tier2.backward(g_out)
    assert p1.grad is not None and p2.grad is not None
    torch.testing.assert_close(p1.grad, p2.grad, atol=1e-12, rtol=1e-12)
    if rational:
        assert w1 is not None and w2 is not None and w1.grad is not None and w2.grad is not None
        torch.testing.assert_close(w1.grad, w2.grad, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("rational", [False, True])
def test_torch_curve_layer_batched_and_csr_helper(rational: bool) -> None:
    knots, deg, ctrlpts, weights = _curve_fixture(rational)
    params_np = np.linspace(0.0, 1.0, 9, dtype=np.float64)
    layer = rtt.NurbsCurveLayer(knots, deg, params_np, deriv_order=0)
    p_batch = torch.stack([ctrlpts.detach(), ctrlpts.detach() * 1.5 + 0.2], dim=0).requires_grad_(
        True
    )
    w_batch = (
        torch.stack([weights.detach(), weights.detach() * 0.8 + 0.1], dim=0).requires_grad_(True)
        if weights is not None
        else None
    )
    out = layer(p_batch, w_batch)
    assert out.shape == (2, 9, 3)
    for b in range(2):
        ref = layer(p_batch[b], w_batch[b] if w_batch is not None else None)
        torch.testing.assert_close(out[b], ref, atol=1e-13, rtol=1e-13)

    if not rational:
        b_csr = rtt.basis_matrix_torch_csr(knots, deg, params_np)
        p_single = ctrlpts.detach().clone().requires_grad_(True)
        out_csr = torch.sparse.mm(b_csr, p_single)
        torch.testing.assert_close(out_csr, layer(p_single), atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("grid", [True, False])
def test_torch_surface_layer_gradcheck_and_tier2_parity(rational: bool, grid: bool) -> None:
    ku, kv, pu, pv, ctrlpts, weights = _surface_fixture(rational)
    if grid:
        us_np = np.array([0.08, 0.42, 0.88], dtype=np.float64)
        vs_np = np.array([0.15, 0.72], dtype=np.float64)
    else:
        us_np = np.array([0.08, 0.37, 0.66, 0.92], dtype=np.float64)
        vs_np = np.array([0.15, 0.51, 0.29, 0.84], dtype=np.float64)

    layer = rtt.NurbsSurfaceLayer(ku, kv, pu, pv, us_np, vs_np, grid=grid)
    if rational:
        assert weights is not None
        assert torch.autograd.gradcheck(layer, (ctrlpts, weights), eps=1e-6, atol=1e-6, rtol=1e-5)
        assert torch.autograd.gradgradcheck(
            layer, (ctrlpts, weights), eps=1e-6, atol=1e-5, rtol=1e-4
        )
    else:
        assert torch.autograd.gradcheck(layer, (ctrlpts,), eps=1e-6, atol=1e-6, rtol=1e-5)
        assert torch.autograd.gradgradcheck(layer, (ctrlpts,), eps=1e-6, atol=1e-5, rtol=1e-4)

    u_t = torch.tensor(us_np, dtype=torch.float64, requires_grad=True)
    v_t = torch.tensor(vs_np, dtype=torch.float64, requires_grad=True)
    p1 = ctrlpts.detach().clone().requires_grad_(True)
    p2 = ctrlpts.detach().clone().requires_grad_(True)
    w1 = weights.detach().clone().requires_grad_(True) if weights is not None else None
    w2 = weights.detach().clone().requires_grad_(True) if weights is not None else None

    out1 = layer(p1, w1)
    if grid:
        out2 = rtt.eval_surface_grid(u_t, v_t, p2, ku, kv, pu, pv, w2)
    else:
        out2 = rtt.eval_surface(u_t, v_t, p2, ku, kv, pu, pv, w2)
    torch.testing.assert_close(out1, out2, atol=1e-13, rtol=1e-13)

    g_out = torch.cos(torch.arange(out1.numel(), dtype=torch.float64)).reshape_as(out1)
    out1.backward(g_out)
    out2.backward(g_out)
    assert p1.grad is not None and p2.grad is not None
    torch.testing.assert_close(p1.grad, p2.grad, atol=1e-12, rtol=1e-12)
    if rational:
        assert w1 is not None and w2 is not None and w1.grad is not None and w2.grad is not None
        torch.testing.assert_close(w1.grad, w2.grad, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("rational", [False, True])
def test_torch_tier2_eval_gradcheck(rational: bool) -> None:
    knots, deg, ctrlpts, weights = _curve_fixture(rational)
    u = torch.tensor([0.11, 0.34, 0.67, 0.89], dtype=torch.float64, requires_grad=True)

    if rational:
        assert weights is not None
        assert torch.autograd.gradcheck(
            lambda u_, p_, w_: rtt.eval_curve(u_, p_, knots, deg, w_),
            (u, ctrlpts, weights),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-5,
        )
        assert torch.autograd.gradcheck(
            lambda u_, p_, w_: rtt.eval_curve_ders(u_, p_, knots, deg, 2, w_),
            (u, ctrlpts, weights),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
    else:
        assert torch.autograd.gradcheck(
            lambda u_, p_: rtt.eval_curve(u_, p_, knots, deg),
            (u, ctrlpts),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-5,
        )
        assert torch.autograd.gradcheck(
            lambda u_, p_: rtt.eval_curve_ders(u_, p_, knots, deg, 2),
            (u, ctrlpts),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

    ku, kv, pu, pv, s_ctrl, s_w = _surface_fixture(rational)
    us = torch.tensor([0.13, 0.61, 0.87], dtype=torch.float64, requires_grad=True)
    vs = torch.tensor([0.22, 0.74, 0.41], dtype=torch.float64, requires_grad=True)
    us_g = torch.tensor([0.13, 0.61, 0.87], dtype=torch.float64, requires_grad=True)
    vs_g = torch.tensor([0.22, 0.74], dtype=torch.float64, requires_grad=True)

    if rational:
        assert s_w is not None
        assert torch.autograd.gradcheck(
            lambda u_, v_, p_, w_: rtt.eval_surface(u_, v_, p_, ku, kv, pu, pv, w_),
            (us, vs, s_ctrl, s_w),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-5,
        )
        assert torch.autograd.gradcheck(
            lambda u_, v_, p_, w_: rtt.eval_surface_grid(u_, v_, p_, ku, kv, pu, pv, w_),
            (us_g, vs_g, s_ctrl, s_w),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-5,
        )
    else:
        assert torch.autograd.gradcheck(
            lambda u_, v_, p_: rtt.eval_surface(u_, v_, p_, ku, kv, pu, pv),
            (us, vs, s_ctrl),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-5,
        )
        assert torch.autograd.gradcheck(
            lambda u_, v_, p_: rtt.eval_surface_grid(u_, v_, p_, ku, kv, pu, pv),
            (us_g, vs_g, s_ctrl),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-5,
        )


@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("squared", [False, True])
def test_torch_project_curve_and_surface_gradcheck(rational: bool, squared: bool) -> None:
    knots, deg, ctrlpts, weights = _curve_fixture(rational)
    targets = torch.tensor(
        [[0.75, 0.95, 0.4], [1.7, -0.8, 0.6], [-0.5, -0.6, 0.2]],
        dtype=torch.float64,
        requires_grad=True,
    )

    if rational:
        assert weights is not None
        assert torch.autograd.gradcheck(
            lambda x_, p_, w_: rtt.project_curve_distance(
                x_, p_, knots, deg, w_, squared=squared
            ),
            (targets, ctrlpts, weights),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
        assert torch.autograd.gradcheck(
            lambda x_, p_, w_: rtt.project_curve(
                x_, p_, knots, deg, w_, squared_dist=squared
            ),
            (targets, ctrlpts, weights),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
    else:
        assert torch.autograd.gradcheck(
            lambda x_, p_: rtt.project_curve_distance(x_, p_, knots, deg, squared=squared),
            (targets, ctrlpts),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
        assert torch.autograd.gradcheck(
            lambda x_, p_: rtt.project_curve(x_, p_, knots, deg, squared_dist=squared),
            (targets, ctrlpts),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

    ku, kv, pu, pv, s_ctrl, s_w = _surface_fixture(rational)
    s_targets = torch.tensor(
        [[0.45, 0.65, 0.55], [1.55, 1.15, -0.45], [-0.8, -0.7, 0.4]],
        dtype=torch.float64,
        requires_grad=True,
    )
    if rational:
        assert s_w is not None
        assert torch.autograd.gradcheck(
            lambda x_, p_, w_: rtt.project_surface_distance(
                x_, p_, ku, kv, pu, pv, w_, squared=squared
            ),
            (s_targets, s_ctrl, s_w),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
        assert torch.autograd.gradcheck(
            lambda x_, p_, w_: rtt.project_surface(
                x_, p_, ku, kv, pu, pv, w_, squared_dist=squared
            ),
            (s_targets, s_ctrl, s_w),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
    else:
        assert torch.autograd.gradcheck(
            lambda x_, p_: rtt.project_surface_distance(
                x_, p_, ku, kv, pu, pv, squared=squared
            ),
            (s_targets, s_ctrl),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
        assert torch.autograd.gradcheck(
            lambda x_, p_: rtt.project_surface(
                x_, p_, ku, kv, pu, pv, squared_dist=squared
            ),
            (s_targets, s_ctrl),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )


def test_torch_project_partial_none_grads() -> None:
    knots, deg, ctrlpts, weights = _curve_fixture(True)
    targets = torch.tensor([[0.75, 0.95, 0.4]], dtype=torch.float64, requires_grad=True)
    u_star, pts, dists = rtt.project_curve(targets, ctrlpts, knots, deg, weights)
    dists.sum().backward()
    assert targets.grad is not None and ctrlpts.grad is not None and weights is not None
    assert weights.grad is not None
    assert torch.isfinite(targets.grad).all()
    assert torch.isfinite(ctrlpts.grad).all()
    assert torch.isfinite(weights.grad).all()


@pytest.mark.parametrize("pin_endpoints", [False, True])
@pytest.mark.parametrize("smoothing_lambda", [0.0, 0.03])
def test_torch_lsq_fit_curve_and_surface_gradcheck(
    pin_endpoints: bool, smoothing_lambda: float
) -> None:
    t = np.linspace(0.0, 1.0, 14, dtype=np.float64)
    pts_np = np.ascontiguousarray(np.column_stack([t, np.sin(3.0 * t), np.cos(2.0 * t)]))
    knots_c = rt.approx_knots(3, 7, t)
    pw = np.linspace(0.7, 1.4, 14, dtype=np.float64)
    pts = torch.tensor(pts_np, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(
        lambda q_: rtt.fit_curve_lsq(
            q_,
            3,
            7,
            params=t,
            knots=knots_c,
            point_weights=pw,
            pin_endpoints=pin_endpoints,
            smoothing_lambda=smoothing_lambda,
        )[0],
        (pts,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )

    plan = rt.CurveLsqDiffPlan(
        t, knots_c, 3, 7, point_weights=pw, pin_endpoints=pin_endpoints, smoothing_lambda=smoothing_lambda
    )
    assert torch.autograd.gradcheck(
        lambda q_: rtt.fit_curve_lsq_with_plan(q_, plan),
        (pts,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )

    u = np.linspace(0.0, 1.0, 7, dtype=np.float64)
    v = np.linspace(0.0, 1.0, 6, dtype=np.float64)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    grid_np = np.ascontiguousarray(np.stack([uu, vv, np.sin(2.0 * uu) * np.cos(2.0 * vv)], axis=-1))
    ku = rt.approx_knots(2, 5, u)
    kv = rt.approx_knots(2, 4, v)
    grid = torch.tensor(grid_np, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(
        lambda g_: rtt.fit_surface_lsq(
            g_,
            2,
            2,
            5,
            4,
            params_u=u,
            params_v=v,
            knots_u=ku,
            knots_v=kv,
            pin_endpoints=pin_endpoints,
            smoothing_lambda=smoothing_lambda,
        )[0],
        (grid,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )


def test_torch_float32_mps_device_end_to_end_optimization_and_leak_check() -> None:
    knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    theta = np.linspace(0.0, np.pi / 2.0, 25, dtype=np.float64)
    arc_targets = torch.tensor(
        np.column_stack([np.cos(theta), np.sin(theta)]), dtype=torch.float64
    )

    ctrlpts = torch.tensor(
        [[1.0, 0.0], [0.7, 0.7], [0.0, 1.0]], dtype=torch.float64, requires_grad=True
    )
    log_w = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [ctrlpts, log_w],
        lr=1.0,
        max_iter=60,
        tolerance_grad=1e-12,
        tolerance_change=1e-15,
        line_search_fn="strong_wolfe",
    )

    init_loss = float(
        rtt.project_curve_distance(
            arc_targets, ctrlpts, knots, 2, torch.exp(log_w), squared=True
        )
        .mean()
        .item()
    )

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss_val = rtt.project_curve_distance(
            arc_targets, ctrlpts, knots, 2, torch.exp(log_w), squared=True
        ).mean()
        loss_val.backward()
        return loss_val

    opt.step(closure)
    final_loss = float(
        rtt.project_curve_distance(
            arc_targets, ctrlpts, knots, 2, torch.exp(log_w), squared=True
        )
        .mean()
        .item()
    )
    assert final_loss < init_loss * 1e-6

    p32 = torch.tensor(
        [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]], dtype=torch.float32, requires_grad=True
    )
    w32 = torch.tensor([1.0, 0.8, 1.0], dtype=torch.float32, requires_grad=True)
    u32 = torch.tensor([0.2, 0.5, 0.8], dtype=torch.float32, requires_grad=True)
    y32 = rtt.eval_curve(u32, p32, knots, 2, w32)
    assert y32.dtype == torch.float32
    y32.sum().backward()
    assert p32.grad is not None and p32.grad.dtype == torch.float32
    assert w32.grad is not None and w32.grad.dtype == torch.float32
    assert u32.grad is not None and u32.grad.dtype == torch.float32

    if torch.backends.mps.is_available():
        mps = torch.device("mps")
        layer_mps = rtt.NurbsCurveLayer(
            knots, 2, np.linspace(0.0, 1.0, 17), deriv_order=1
        ).to(device=mps, dtype=torch.float32)
        pm = p32.detach().to(mps).requires_grad_(True)
        wm = w32.detach().to(mps).requires_grad_(True)
        ym = layer_mps(pm, wm)
        assert ym.device.type == "mps"
        ym.sum().backward()
        assert pm.grad is not None and pm.grad.device.type == "mps"
        assert wm.grad is not None and wm.grad.device.type == "mps"

        ku, kv, pu, pv, sc, sw = _surface_fixture(True)
        slayer_mps = rtt.NurbsSurfaceLayer(
            ku, kv, pu, pv, np.linspace(0.0, 1.0, 5), np.linspace(0.0, 1.0, 4), grid=True
        ).to(device=mps, dtype=torch.float32)
        spm = sc.detach().to(device=mps, dtype=torch.float32).requires_grad_(True)
        swm = sw.detach().to(device=mps, dtype=torch.float32).requires_grad_(True)
        sym = slayer_mps(spm, swm)
        assert sym.device.type == "mps"
        sym.sum().backward()
        assert spm.grad is not None and spm.grad.device.type == "mps"
        assert swm.grad is not None and swm.grad.device.type == "mps"

    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()
    for _ in range(200):
        p_tmp = ctrlpts.detach().clone().requires_grad_(True)
        w_tmp = torch.exp(log_w.detach()).requires_grad_(True)
        loss_tmp = rtt.project_curve_distance(arc_targets, p_tmp, knots, 2, w_tmp, squared=True).sum()
        loss_tmp.backward()
    snap_after = tracemalloc.take_snapshot()
    tracemalloc.stop()
    diff_bytes = sum(stat.size_diff for stat in snap_after.compare_to(snap_before, "lineno") if stat.size_diff > 0)
    assert diff_bytes < 4 * 1024 * 1024


def test_torch_edge_cases_high_order_noncontiguous_empty_partial_grad_and_singular() -> None:
    knots_q = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    p_circ = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=torch.float64, requires_grad=True)
    w_circ = torch.tensor([1.0, np.sqrt(0.5), 1.0], dtype=torch.float64, requires_grad=True)
    params_q = np.array([0.15, 0.5, 0.85], dtype=np.float64)

    layer_hi = rtt.NurbsCurveLayer(knots_q, 2, params_q, deriv_order=4)
    out_hi = layer_hi(p_circ, w_circ)
    u_q = torch.tensor(params_q, dtype=torch.float64, requires_grad=True)
    out_hi_t2 = rtt.eval_curve_ders(u_q, p_circ, knots_q, 2, 4, w_circ)
    torch.testing.assert_close(out_hi, out_hi_t2, atol=1e-11, rtol=1e-11)
    assert torch.autograd.gradcheck(layer_hi, (p_circ, w_circ), eps=1e-6, atol=1e-5, rtol=1e-4)

    p_big = torch.tensor(
        [[1.0, 0.0, 9.0], [1.0, 1.0, 9.0], [0.0, 1.0, 9.0]], dtype=torch.float64, requires_grad=True
    )
    p_noncontig = p_big[:, :2]
    assert not p_noncontig.is_contiguous()
    u_noncontig = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], dtype=torch.float64, requires_grad=True)[::2]
    assert not u_noncontig.is_contiguous()
    y_nc = rtt.eval_curve(u_noncontig, p_noncontig, knots_q, 2, w_circ)
    y_nc.sum().backward()
    assert p_big.grad is not None and torch.isfinite(p_big.grad).all()

    p_fixed = p_circ.detach()
    w_only = w_circ.detach().clone().requires_grad_(True)
    u_fixed = torch.tensor([0.2, 0.7], dtype=torch.float64)
    rtt.eval_curve(u_fixed, p_fixed, knots_q, 2, w_only).sum().backward()
    assert w_only.grad is not None and torch.isfinite(w_only.grad).all()

    empty_u = torch.empty((0,), dtype=torch.float64, requires_grad=True)
    empty_layer = rtt.NurbsCurveLayer(knots_q, 2, np.empty((0,), dtype=np.float64))
    assert empty_layer(p_fixed, w_circ.detach()).shape == (0, 2)
    empty_out = rtt.eval_curve(empty_u, p_fixed, knots_q, 2, w_circ.detach())
    assert empty_out.shape == (0, 2)
    empty_out.sum().backward()
    assert empty_u.grad is not None and empty_u.grad.shape == (0,)

    focal_and_on = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64, requires_grad=True)
    p_s = p_circ.detach().clone().requires_grad_(True)
    w_s = w_circ.detach().clone().requires_grad_(True)
    u_s, pts_s, d_s = rtt.project_curve(focal_and_on, p_s, knots_q, 2, w_s)
    (u_s.sum() + pts_s.sum() + d_s.sum()).backward()
    assert focal_and_on.grad is not None and torch.isfinite(focal_and_on.grad).all()
    assert p_s.grad is not None and torch.isfinite(p_s.grad).all()
    assert w_s.grad is not None and torch.isfinite(w_s.grad).all()


def test_torch_mixed_dtype_device_precision_and_tier2_promotion() -> None:
    knots, deg, p64, w64 = _curve_fixture(True)
    assert w64 is not None
    u_np = np.array([0.13, 0.57, 0.89], dtype=np.float64)
    layer = rtt.NurbsCurveLayer(knots, deg, u_np, deriv_order=2)
    ref_out = layer(p64.detach(), w64.detach())

    p32 = p64.detach().to(torch.float32).requires_grad_(True)
    w64_req = w64.detach().clone().requires_grad_(True)
    mixed_out = layer(p32, w64_req)
    assert mixed_out.dtype == torch.float64
    mixed_out.sum().backward()
    assert p32.grad is not None and p32.grad.dtype == torch.float32
    assert w64_req.grad is not None and w64_req.grad.dtype == torch.float64

    layer.to(torch.float32)
    layer.to(torch.float64)
    restored_out = layer(p64.detach(), w64.detach())
    torch.testing.assert_close(restored_out, ref_out, atol=1e-15, rtol=1e-15)

    ku, kv, pu, pv, sp64, sw64 = _surface_fixture(True)
    assert sw64 is not None
    slayer = rtt.NurbsSurfaceLayer(ku, kv, pu, pv, np.array([0.2, 0.8]), np.array([0.3, 0.7]))
    sref = slayer(sp64.detach(), sw64.detach())
    sp32 = sp64.detach().to(torch.float32).requires_grad_(True)
    smixed = slayer(sp32, sw64.detach())
    assert smixed.dtype == torch.float64
    smixed.sum().backward()
    assert sp32.grad is not None and sp32.grad.dtype == torch.float32
    slayer.to(torch.float32)
    slayer.to(torch.float64)
    torch.testing.assert_close(slayer(sp64.detach(), sw64.detach()), sref, atol=1e-15, rtol=1e-15)

    t32 = torch.tensor([[0.75, 0.95, 0.4]], dtype=torch.float32, requires_grad=True)
    p64_req = p64.detach().clone().requires_grad_(True)
    w64_req2 = w64.detach().clone().requires_grad_(True)
    d_prom = rtt.project_curve_distance(t32, p64_req, knots, deg, w64_req2, squared=True)
    assert d_prom.dtype == torch.float64
    d_prom.sum().backward()
    assert t32.grad is not None and t32.grad.dtype == torch.float32
    assert p64_req.grad is not None and p64_req.grad.dtype == torch.float64
    assert w64_req2.grad is not None and w64_req2.grad.dtype == torch.float64

    if torch.backends.mps.is_available():
        with pytest.raises(ValueError, match="device"):
            layer(p32.detach().to("mps"), w64.detach().to("cpu"))
        with pytest.raises(ValueError, match="device"):
            rtt.eval_curve(
                torch.tensor([0.2], dtype=torch.float32, device="mps"),
                p32.detach().to("cpu"),
                knots,
                deg,
            )

        u_mps = torch.tensor([0.2, 0.7], dtype=torch.float32, device="mps", requires_grad=True)
        p_mps = p64.detach().to(dtype=torch.float32, device="mps").requires_grad_(True)
        w_mps = w64.detach().to(dtype=torch.float32, device="mps").requires_grad_(True)
        y_mps = rtt.eval_curve(u_mps, p_mps, knots, deg, w_mps)
        assert y_mps.device.type == "mps" and y_mps.dtype == torch.float32
        y_mps.sum().backward()
        assert u_mps.grad is not None and u_mps.grad.device.type == "mps" and torch.isfinite(u_mps.grad).all()
        assert p_mps.grad is not None and p_mps.grad.device.type == "mps" and torch.isfinite(p_mps.grad).all()
        assert w_mps.grad is not None and w_mps.grad.device.type == "mps" and torch.isfinite(w_mps.grad).all()

        yd_mps = rtt.eval_curve_ders(u_mps.detach().requires_grad_(True), p_mps.detach().requires_grad_(True), knots, deg, 2, w_mps.detach().requires_grad_(True))
        assert yd_mps.device.type == "mps"
        yd_mps.sum().backward()

        t_mps = torch.tensor([[0.75, 0.95, 0.4]], dtype=torch.float32, device="mps", requires_grad=True)
        p_mps2 = p64.detach().to(dtype=torch.float32, device="mps").requires_grad_(True)
        w_mps2 = w64.detach().to(dtype=torch.float32, device="mps").requires_grad_(True)
        d_mps = rtt.project_curve_distance(t_mps, p_mps2, knots, deg, w_mps2, squared=True)
        assert d_mps.device.type == "mps"
        d_mps.sum().backward()
        assert t_mps.grad is not None and t_mps.grad.device.type == "mps" and torch.isfinite(t_mps.grad).all()

        t_mps3 = torch.tensor([[0.75, 0.95, 0.4]], dtype=torch.float32, device="mps", requires_grad=True)
        u_pm, pt_pm, ds_pm = rtt.project_curve(t_mps3, p_mps2.detach().requires_grad_(True), knots, deg, w_mps2.detach().requires_grad_(True))
        assert u_pm.device.type == "mps" and pt_pm.device.type == "mps" and ds_pm.device.type == "mps"
        (u_pm.sum() + pt_pm.sum() + ds_pm.sum()).backward()
        assert t_mps3.grad is not None and torch.isfinite(t_mps3.grad).all()

        us_m = torch.tensor([0.2, 0.7], dtype=torch.float32, device="mps", requires_grad=True)
        vs_m = torch.tensor([0.3, 0.8], dtype=torch.float32, device="mps", requires_grad=True)
        sp_m = sp64.detach().to(dtype=torch.float32, device="mps").requires_grad_(True)
        sw_m = sw64.detach().to(dtype=torch.float32, device="mps").requires_grad_(True)
        sy_m = rtt.eval_surface(us_m, vs_m, sp_m, ku, kv, pu, pv, sw_m)
        assert sy_m.device.type == "mps"
        sy_m.sum().backward()
        sg_m = rtt.eval_surface_grid(us_m.detach().requires_grad_(True), vs_m.detach().requires_grad_(True), sp_m.detach().requires_grad_(True), ku, kv, pu, pv, sw_m.detach().requires_grad_(True))
        assert sg_m.device.type == "mps"
        sg_m.sum().backward()

        st_m = torch.tensor([[0.45, 0.65, 0.55]], dtype=torch.float32, device="mps", requires_grad=True)
        sd_m = rtt.project_surface_distance(st_m, sp_m.detach().requires_grad_(True), ku, kv, pu, pv, sw_m.detach().requires_grad_(True), squared=True)
        assert sd_m.device.type == "mps"
        sd_m.sum().backward()
        su_p, sv_p, spt_p, sds_p = rtt.project_surface(st_m.detach().requires_grad_(True), sp_m.detach().requires_grad_(True), ku, kv, pu, pv, sw_m.detach().requires_grad_(True))
        assert su_p.device.type == "mps" and sv_p.device.type == "mps"
        (su_p.sum() + sv_p.sum() + spt_p.sum() + sds_p.sum()).backward()

        q_mps = torch.tensor(
            np.column_stack([np.linspace(0.0, 1.0, 10), np.sin(np.linspace(0.0, 2.0, 10))]),
            dtype=torch.float32,
            device="mps",
            requires_grad=True,
        )
        c_fit_m, _, _ = rtt.fit_curve_lsq(q_mps, 3, 5)
        assert c_fit_m.device.type == "mps"
        c_fit_m.sum().backward()
        assert q_mps.grad is not None and q_mps.grad.device.type == "mps" and torch.isfinite(q_mps.grad).all()

        uu_m, vv_m = np.meshgrid(np.linspace(0.0, 1.0, 6), np.linspace(0.0, 1.0, 5), indexing="ij")
        g_mps = torch.tensor(
            np.stack([uu_m, vv_m, np.sin(uu_m) * np.cos(vv_m)], axis=-1),
            dtype=torch.float32,
            device="mps",
            requires_grad=True,
        )
        s_fit_m, *_ = rtt.fit_surface_lsq(g_mps, 2, 2, 4, 4)
        assert s_fit_m.device.type == "mps"
        s_fit_m.sum().backward()
        assert g_mps.grad is not None and g_mps.grad.device.type == "mps" and torch.isfinite(g_mps.grad).all()


def test_torch_extreme_stability_int_promotion_f16_and_mps_csr_guard() -> None:
    kv = np.array([0.0, 0.0, 0.0, 2.0, 2.0, 2.0], dtype=np.float64)
    y_int = rtt.eval_curve(
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([[0, 0], [1, 3], [2, 1]], dtype=torch.int64),
        kv,
        2,
    )
    assert y_int.dtype.is_floating_point
    torch.testing.assert_close(y_int, torch.tensor([[1.0, 1.75]], dtype=y_int.dtype), atol=1e-6, rtol=1e-6)

    fit_int, _, _ = rtt.fit_curve_lsq(
        torch.tensor([[0, 0], [1, 2], [2, 1], [3, 3], [4, 0]], dtype=torch.int64), 2, 4
    )
    assert fit_int.dtype.is_floating_point
    assert torch.isfinite(fit_int).all()

    layer_int = rtt.NurbsCurveLayer(kv, 2, np.array([1.0]))
    y_t1_int = layer_int(torch.tensor([[0, 0], [1, 3], [2, 1]], dtype=torch.int64))
    assert y_t1_int.dtype.is_floating_point
    torch.testing.assert_close(y_t1_int, torch.tensor([[1.0, 1.75]], dtype=y_t1_int.dtype), atol=1e-6, rtol=1e-6)

    with pytest.raises(TypeError):
        rtt.eval_curve(
            torch.tensor([1.0], dtype=torch.float32),
            torch.tensor([[True, False], [False, True], [True, True]], dtype=torch.bool),
            kv,
            2,
        )

    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
        with pytest.raises(NotImplementedError, match="MPS"):
            rtt.basis_matrix_torch_csr(kv, 2, np.array([0.5, 1.5]), dtype=torch.float32, device="mps")
    if torch.cuda.is_available():
        devices.append("cuda")

    kv3 = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    cp_np = np.array(
        [[0.0, 0.0, 0.0], [0.5, 1.4, -0.2], [1.5, -0.6, 0.9], [2.5, 1.1, 0.3], [3.5, 0.0, 0.0]],
        dtype=np.float64,
    )
    w_np = np.array([1.0, 2.0, 0.5, 1.8, 1.0], dtype=np.float64)
    u_np = np.linspace(0.0, 1.0, 16, dtype=np.float64)

    for dev_str in devices:
        dev = torch.device(dev_str)
        for dt in (torch.float16, torch.bfloat16):
            layer = rtt.NurbsCurveLayer(kv3, 3, u_np, dtype=dt, device=dev)
            cp_hi = torch.tensor(cp_np * 1e4, dtype=dt, device=dev, requires_grad=True)
            w_hi = torch.tensor(w_np * 10.0, dtype=dt, device=dev, requires_grad=True)
            y_hi = layer(cp_hi, w_hi)
            assert y_hi.dtype == dt and torch.isfinite(y_hi).all()
            y_hi.sum().backward()
            assert cp_hi.grad is not None and torch.isfinite(cp_hi.grad).all()
            assert w_hi.grad is not None and torch.isfinite(w_hi.grad).all()

            cp_lo = torch.tensor(cp_np, dtype=dt, device=dev, requires_grad=True)
            w_lo = torch.tensor(w_np * 1e-4, dtype=dt, device=dev, requires_grad=True)
            y_lo = layer(cp_lo, w_lo)
            assert y_lo.dtype == dt and torch.isfinite(y_lo).all()
            y_lo.sum().backward()
            assert cp_lo.grad is not None and torch.isfinite(cp_lo.grad).all()
            assert w_lo.grad is not None and torch.isfinite(w_lo.grad).all()

        ku_s, kv_s, pu_s, pv_s, sp_f64, sw_f64 = _surface_fixture(True)
        assert sw_f64 is not None
        slayer = rtt.NurbsSurfaceLayer(
            ku_s, kv_s, pu_s, pv_s, np.array([0.2, 0.7]), np.array([0.3, 0.8]), dtype=torch.float16, device=dev
        )
        scp_hi = (sp_f64.detach() * 1e4).to(dtype=torch.float16, device=dev).requires_grad_(True)
        sw_hi = (sw_f64.detach() * 20.0).to(dtype=torch.float16, device=dev).requires_grad_(True)
        sy_hi = slayer(scp_hi, sw_hi)
        assert sy_hi.dtype == torch.float16 and torch.isfinite(sy_hi).all()
        sy_hi.sum().backward()
        assert scp_hi.grad is not None and torch.isfinite(scp_hi.grad).all()
        assert sw_hi.grad is not None and torch.isfinite(sw_hi.grad).all()

    for sc in (1e-200, 1e200):
        cp_sc = torch.tensor([[0.0, 0.0], [0.5, 0.5], [1.0, 0.0]], dtype=torch.float64) * sc
        cp_sc.requires_grad_(True)
        tgt_sc = torch.tensor([[0.5, 0.45]], dtype=torch.float64) * sc
        tgt_sc.requires_grad_(True)
        _, _, d_sc = rtt.project_curve(tgt_sc, cp_sc, np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]), 2)
        d_sc.sum().backward()
        assert tgt_sc.grad is not None and torch.isfinite(tgt_sc.grad).all()
        assert cp_sc.grad is not None and torch.isfinite(cp_sc.grad).all()

    n_big = 140
    kv_big = rt.generate_uniform_knots(3, n_big)
    u_big = np.linspace(0.0, 1.0, 25, dtype=np.float64)
    rng = np.random.default_rng(91)
    cp_big = torch.tensor(rng.standard_normal((n_big, 3)), dtype=torch.float64, requires_grad=True)
    w_big = torch.tensor(1.0 + 0.3 * np.abs(rng.standard_normal(n_big)), dtype=torch.float64, requires_grad=True)
    for d_ord in (0, 2):
        layer_big = rtt.NurbsCurveLayer(kv_big, 3, u_big, deriv_order=d_ord)
        assert layer_big.dense_basis is None
        out_big = layer_big(cp_big, w_big)
        ref_big = (
            rtt.eval_curve(torch.tensor(u_big), cp_big.detach(), kv_big, 3, w_big.detach())
            if d_ord == 0
            else rtt.eval_curve_ders(torch.tensor(u_big), cp_big.detach(), kv_big, 3, d_ord, w_big.detach())
        )
        torch.testing.assert_close(out_big, ref_big, atol=1e-12, rtol=1e-12)

    layer_rt = rtt.NurbsCurveLayer(kv3, 3, u_np).float().double()
    assert layer_rt.dense_basis is not None and layer_rt.dense_basis.dtype == torch.float64
    cp_d = torch.tensor(cp_np, dtype=torch.float64, requires_grad=True)
    w_d = torch.tensor(w_np, dtype=torch.float64, requires_grad=True)
    torch.testing.assert_close(
        layer_rt(cp_d, w_d),
        rtt.eval_curve(torch.tensor(u_np), cp_d.detach(), kv3, 3, w_d.detach()),
        atol=1e-14,
        rtol=1e-14,
    )

    for w_sc in (1e-200, 1e200):
        cp_e = torch.tensor(cp_np, dtype=torch.float64, requires_grad=True)
        w_e = torch.tensor(w_np * w_sc, dtype=torch.float64, requires_grad=True)
        ye = layer_rt(cp_e, w_e)
        assert torch.isfinite(ye).all()
        ye.sum().backward()
        assert cp_e.grad is not None and torch.isfinite(cp_e.grad).all()
        assert w_e.grad is not None and torch.isfinite(w_e.grad).all()

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        prev_det = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            dev_mps = torch.device("mps")
            lm = rtt.NurbsCurveLayer(kv3, 3, u_np, dtype=torch.float32, device=dev_mps)
            cm = torch.tensor(cp_np, dtype=torch.float32, device=dev_mps, requires_grad=True)
            wm = torch.tensor(w_np, dtype=torch.float32, device=dev_mps, requires_grad=True)
            lm(cm, wm).sum().backward()
            assert cm.grad is not None and wm.grad is not None
        finally:
            torch.use_deterministic_algorithms(prev_det)


def test_torch_tier1_broadcast_and_rank_validation() -> None:
    kv = rt.generate_uniform_knots(2, 4)
    u = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    rng = np.random.default_rng(17)

    lc = rtt.NurbsCurveLayer(kv, 2, u, deriv_order=0, dtype=torch.float64)
    cp_b = torch.tensor(rng.standard_normal((3, 4, 3)), dtype=torch.float64, requires_grad=True)
    w_s = torch.tensor([1.0, 1.5, 0.8, 1.2], dtype=torch.float64, requires_grad=True)
    out = lc(cp_b, w_s)
    assert out.shape == (3, 5, 3)
    for b in range(3):
        ref = lc(cp_b.detach()[b], w_s.detach())
        torch.testing.assert_close(out[b], ref, atol=1e-13, rtol=1e-13)
    out.sum().backward()
    assert cp_b.grad is not None and torch.isfinite(cp_b.grad).all()
    assert w_s.grad is not None and torch.isfinite(w_s.grad).all()

    cp_2 = torch.tensor(rng.standard_normal((2, 1, 4, 3)), dtype=torch.float64, requires_grad=True)
    w_2 = torch.tensor(1.0 + 0.3 * np.abs(rng.standard_normal((3, 4))), dtype=torch.float64, requires_grad=True)
    out_2 = lc(cp_2, w_2)
    assert out_2.shape == (2, 3, 5, 3)
    for i in range(2):
        for j in range(3):
            torch.testing.assert_close(
                out_2[i, j], lc(cp_2.detach()[i, 0], w_2.detach()[j]), atol=1e-13, rtol=1e-13
            )
    out_2.sum().backward()
    assert cp_2.grad is not None and w_2.grad is not None

    cp_rev = torch.tensor(rng.standard_normal((4, 3)), dtype=torch.float64, requires_grad=True)
    w_rev = torch.tensor(1.0 + 0.3 * np.abs(rng.standard_normal((3, 4))), dtype=torch.float64, requires_grad=True)
    out_rev = lc(cp_rev, w_rev)
    assert out_rev.shape == (3, 5, 3)
    for b in range(3):
        torch.testing.assert_close(
            out_rev[b], lc(cp_rev.detach(), w_rev.detach()[b]), atol=1e-13, rtol=1e-13
        )
    out_rev.sum().backward()
    assert cp_rev.grad is not None and w_rev.grad is not None

    for grid in (True, False):
        ls = rtt.NurbsSurfaceLayer(kv, kv, 2, 2, u, u, grid=grid, dtype=torch.float64)
        scp_b = torch.tensor(rng.standard_normal((3, 4, 4, 3)), dtype=torch.float64, requires_grad=True)
        sw_s = torch.tensor(1.0 + 0.2 * np.abs(rng.standard_normal((4, 4))), dtype=torch.float64, requires_grad=True)
        sout = ls(scp_b, sw_s)
        expected_shape = (3, 5, 5, 3) if grid else (3, 5, 3)
        assert sout.shape == expected_shape
        for b in range(3):
            torch.testing.assert_close(
                sout[b], ls(scp_b.detach()[b], sw_s.detach()), atol=1e-13, rtol=1e-13
            )
        sout.sum().backward()
        assert scp_b.grad is not None and sw_s.grad is not None

        scp_r = torch.tensor(rng.standard_normal((4, 4, 3)), dtype=torch.float64, requires_grad=True)
        sw_r = torch.tensor(1.0 + 0.2 * np.abs(rng.standard_normal((3, 4, 4))), dtype=torch.float64, requires_grad=True)
        sout_r = ls(scp_r, sw_r)
        assert sout_r.shape == expected_shape
        sout_r.sum().backward()
        assert scp_r.grad is not None and sw_r.grad is not None

    ls_g = rtt.NurbsSurfaceLayer(kv, kv, 2, 2, u, u, grid=True, dtype=torch.float64)
    with pytest.raises(ValueError):
        lc(torch.randn(4, dtype=torch.float64))
    with pytest.raises(ValueError):
        lc(torch.randn(4, 3, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64))
    with pytest.raises(ValueError):
        ls_g(torch.randn(4, 4, dtype=torch.float64))
    with pytest.raises(ValueError):
        ls_g(torch.randn(4, 4, 3, dtype=torch.float64), torch.ones(4, dtype=torch.float64))


@pytest.mark.requires_capability("mps")
def test_torch_mps_deterministic_all_tier1_paths() -> None:
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        pytest.skip("MPS not available")
    dev = torch.device("mps")
    rng = np.random.default_rng(42)
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        kv_140 = rt.generate_uniform_knots(3, 140)
        u_25 = np.linspace(0.0, 1.0, 25, dtype=np.float64)
        cp_140_np = rng.standard_normal((140, 3))
        w_140_np = 1.0 + 0.3 * np.abs(rng.standard_normal(140))
        for d_ord in (0, 2):
            lm = rtt.NurbsCurveLayer(kv_140, 3, u_25, deriv_order=d_ord, dtype=torch.float32, device=dev)
            lc = rtt.NurbsCurveLayer(kv_140, 3, u_25, deriv_order=d_ord, dtype=torch.float64)
            cm = torch.tensor(cp_140_np, dtype=torch.float32, device=dev, requires_grad=True)
            wm = torch.tensor(w_140_np, dtype=torch.float32, device=dev, requires_grad=True)
            cc = torch.tensor(cp_140_np, dtype=torch.float64, requires_grad=True)
            wc = torch.tensor(w_140_np, dtype=torch.float64, requires_grad=True)
            ym = lm(cm, wm)
            yc = lc(cc, wc)
            ym.sum().backward()
            yc.sum().backward()
            torch.testing.assert_close(ym.detach().cpu().double(), yc.detach(), atol=1e-4, rtol=1e-4)
            assert cm.grad is not None and wm.grad is not None and cc.grad is not None and wc.grad is not None
            torch.testing.assert_close(cm.grad.cpu().double(), cc.grad, atol=1e-3, rtol=1e-3)
            torch.testing.assert_close(wm.grad.cpu().double(), wc.grad, atol=1e-3, rtol=1e-3)

        kv_260 = rt.generate_uniform_knots(3, 260)
        u_120 = np.linspace(0.0, 1.0, 120, dtype=np.float64)
        cp_260_np = rng.standard_normal((260, 3))
        lm_big = rtt.NurbsCurveLayer(kv_260, 3, u_120, dtype=torch.float32, device=dev)
        assert lm_big.dense_basis is None and lm_big.block_basis is not None
        cb = torch.tensor(cp_260_np, dtype=torch.float32, device=dev, requires_grad=True)
        yb = lm_big(cb)
        yb.sum().backward()
        assert torch.isfinite(yb).all() and cb.grad is not None and torch.isfinite(cb.grad).all()

        u_16 = np.linspace(0.0, 1.0, 16, dtype=np.float64)
        lm_chunk = rtt.NurbsCurveLayer(kv_260, 3, u_16, dtype=torch.float32, device=dev)
        assert lm_chunk.dense_basis is None and lm_chunk.block_basis is None
        cb2 = torch.tensor(cp_260_np, dtype=torch.float32, device=dev, requires_grad=True)
        yb2 = lm_chunk(cb2)
        yb2.sum().backward()
        assert torch.isfinite(yb2).all() and cb2.grad is not None and torch.isfinite(cb2.grad).all()

        ku_s = rt.generate_uniform_knots(2, 4)
        kv_s = rt.generate_uniform_knots(2, 5)
        us_s = np.linspace(0.0, 1.0, 10, dtype=np.float64)
        vs_s = np.linspace(0.0, 1.0, 10, dtype=np.float64)
        scp_np = rng.standard_normal((4, 5, 3))
        sw_np = 1.0 + 0.3 * np.abs(rng.standard_normal((4, 5)))
        sm = rtt.NurbsSurfaceLayer(ku_s, kv_s, 2, 2, us_s, vs_s, grid=False, dtype=torch.float32, device=dev)
        sc_ref = rtt.NurbsSurfaceLayer(ku_s, kv_s, 2, 2, us_s, vs_s, grid=False, dtype=torch.float64)
        scm = torch.tensor(scp_np, dtype=torch.float32, device=dev, requires_grad=True)
        swm = torch.tensor(sw_np, dtype=torch.float32, device=dev, requires_grad=True)
        scc = torch.tensor(scp_np, dtype=torch.float64, requires_grad=True)
        swc = torch.tensor(sw_np, dtype=torch.float64, requires_grad=True)
        sym = sm(scm, swm)
        syc = sc_ref(scc, swc)
        sym.sum().backward()
        syc.sum().backward()
        torch.testing.assert_close(sym.detach().cpu().double(), syc.detach(), atol=1e-4, rtol=1e-4)
        assert scm.grad is not None and swm.grad is not None and scc.grad is not None and swc.grad is not None
        torch.testing.assert_close(scm.grad.cpu().double(), scc.grad, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(swm.grad.cpu().double(), swc.grad, atol=1e-3, rtol=1e-3)

        ku_130 = rt.generate_uniform_knots(2, 130)
        sg_m = rtt.NurbsSurfaceLayer(ku_130, kv_s, 2, 2, np.linspace(0.0, 1.0, 5), np.linspace(0.0, 1.0, 6), grid=True, dtype=torch.float32, device=dev)
        sg_c = rtt.NurbsSurfaceLayer(ku_130, kv_s, 2, 2, np.linspace(0.0, 1.0, 5), np.linspace(0.0, 1.0, 6), grid=True, dtype=torch.float64)
        s130_np = rng.standard_normal((130, 5, 3))
        w130_np = 1.0 + 0.3 * np.abs(rng.standard_normal((130, 5)))
        sm130 = torch.tensor(s130_np, dtype=torch.float32, device=dev, requires_grad=True)
        wm130 = torch.tensor(w130_np, dtype=torch.float32, device=dev, requires_grad=True)
        sc130 = torch.tensor(s130_np, dtype=torch.float64, requires_grad=True)
        wc130 = torch.tensor(w130_np, dtype=torch.float64, requires_grad=True)
        ym130 = sg_m(sm130, wm130)
        yc130 = sg_c(sc130, wc130)
        ym130.sum().backward()
        yc130.sum().backward()
        torch.testing.assert_close(ym130.detach().cpu().double(), yc130.detach(), atol=1e-4, rtol=1e-4)
        assert sm130.grad is not None and wm130.grad is not None and sc130.grad is not None and wc130.grad is not None
        torch.testing.assert_close(sm130.grad.cpu().double(), sc130.grad, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(wm130.grad.cpu().double(), wc130.grad, atol=1e-3, rtol=1e-3)

        kv_d = np.array([0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0], dtype=np.float64)
        u_d = np.array([0.1, 0.9], dtype=np.float64)
        w_d = np.array([1e-25, 1e-25, 1e25, 1e25], dtype=np.float32)
        cp_d = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0], [3.0, 1.0]], dtype=np.float32)
        for d_ord in (0, 1):
            lm_e = rtt.NurbsCurveLayer(kv_d, 1, u_d, deriv_order=d_ord, dtype=torch.float32, device=dev)
            ce = torch.tensor(cp_d, device=dev, requires_grad=True)
            we = torch.tensor(w_d, device=dev, requires_grad=True)
            ye = lm_e(ce, we)
            ye.sum().backward()
            assert torch.isfinite(ye).all() and ce.grad is not None and we.grad is not None
            assert torch.isfinite(ce.grad).all() and torch.isfinite(we.grad).all()
        for grid in (True, False):
            sm_e = rtt.NurbsSurfaceLayer(kv_d, kv_d, 1, 1, u_d, u_d, grid=grid, dtype=torch.float32, device=dev)
            sce = torch.ones((4, 4, 3), dtype=torch.float32, device=dev, requires_grad=True)
            swe = torch.tensor(np.outer(w_d, np.ones(4, dtype=np.float32)), device=dev, requires_grad=True)
            sye = sm_e(sce, swe)
            sye.sum().backward()
            assert torch.isfinite(sye).all() and sce.grad is not None and swe.grad is not None
            assert torch.isfinite(sce.grad).all() and torch.isfinite(swe.grad).all()
    finally:
        torch.use_deterministic_algorithms(prev_det)


def test_torch_basis_precision_restoration_and_low_precision_inputs() -> None:
    n_ctrl = 80
    deg = 3
    kv_80 = rt.generate_uniform_knots(deg, n_ctrl)
    u_16 = np.linspace(0.0, 1.0, 16, dtype=np.float64)
    cp_80 = torch.linspace(0.0, 1.0, n_ctrl * 2, dtype=torch.float32).reshape(n_ctrl, 2)
    layer_d3 = rtt.NurbsCurveLayer(kv_80, deg, u_16, deriv_order=3, dtype=torch.float32)
    ref_d3 = layer_d3(cp_80)
    layer_d3.half().float()
    assert layer_d3.dense_basis is not None and bool(torch.isfinite(layer_d3.dense_basis).all())
    torch.testing.assert_close(layer_d3(cp_80), ref_d3, atol=0.0, rtol=0.0)

    rng = np.random.default_rng(7)
    kv = rt.generate_uniform_knots(3, 6)
    u = np.linspace(0.0, 1.0, 11, dtype=np.float64)
    cp = torch.tensor(rng.standard_normal((6, 3)), dtype=torch.float32)
    ref = rtt.NurbsCurveLayer(kv, 3, u, dtype=torch.float32)(cp)
    layer_rt = rtt.NurbsCurveLayer(kv, 3, u, dtype=torch.float64).bfloat16().float()
    torch.testing.assert_close(layer_rt(cp), ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(rtt.NurbsCurveLayer(kv, 3, u, dtype=torch.bfloat16)(cp), ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(rtt.NurbsCurveLayer(kv, 3, u, dtype=torch.float16)(cp), ref, atol=0.0, rtol=0.0)

    kvu, kvv = rt.generate_uniform_knots(2, 4), rt.generate_uniform_knots(2, 5)
    us, vs = np.linspace(0.0, 1.0, 5), np.linspace(0.0, 1.0, 6)
    scp = torch.tensor(rng.standard_normal((4, 5, 3)), dtype=torch.float32)
    for grid in (True, False):
        if not grid:
            vs_use = np.linspace(0.0, 1.0, 5)
        else:
            vs_use = vs
        sref = rtt.NurbsSurfaceLayer(kvu, kvv, 2, 2, us, vs_use, grid=grid, dtype=torch.float32)(scp)
        srt = rtt.NurbsSurfaceLayer(kvu, kvv, 2, 2, us, vs_use, grid=grid, dtype=torch.float64).bfloat16().float()
        torch.testing.assert_close(srt(scp), sref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(
            rtt.NurbsSurfaceLayer(kvu, kvv, 2, 2, us, vs_use, grid=grid, dtype=torch.float16)(scp),
            sref,
            atol=0.0,
            rtol=0.0,
        )


def test_torch_subnormal_and_disjoint_span_weights() -> None:
    kv = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    u = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    cp_base = torch.tensor([[0.0, 0.0], [1.0, 2.0], [3.0, 1.0], [4.0, 0.0]], dtype=torch.float64)
    w_base = torch.tensor([1.0, 2.0, 2.0, 1.0], dtype=torch.float64)
    for d_ord in (0, 1):
        layer64 = rtt.NurbsCurveLayer(kv, 3, u, deriv_order=d_ord, dtype=torch.float64)
        ref = layer64(cp_base, w_base)
        for sc_cp, sc_w in ((1e-305, 1e-320), (1e-313, 1e-320)):
            out = layer64(cp_base * sc_cp, w_base * sc_w)
            exact = ref * sc_cp
            rel = float((out - exact).abs().max() / exact.abs().max())
            assert rel < 1e-10

    kv_d = np.array([0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0], dtype=np.float64)
    cp_f32 = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0], [3.0, 1.0]], dtype=np.float32)
    w_f32 = np.array([1e-25, 1e-25, 1e25, 1e25], dtype=np.float32)
    u_d = np.array([0.1, 0.9], dtype=np.float64)
    ref_d = rt.NurbsCurve(1, cp_f32.astype(float), kv_d, w_f32.astype(float)).eval_batch(u_d)
    for d_ord in (0, 1):
        layer_d = rtt.NurbsCurveLayer(kv_d, 1, u_d, deriv_order=d_ord, dtype=torch.float32)
        cp_t = torch.tensor(cp_f32, requires_grad=True)
        w_t = torch.tensor(w_f32, requires_grad=True)
        out_d = layer_d(cp_t, w_t)
        assert torch.isfinite(out_d).all()
        if d_ord == 0:
            np.testing.assert_allclose(out_d.detach().numpy(), ref_d, atol=1e-6, rtol=1e-6)
        out_d.sum().backward()
        assert cp_t.grad is not None and w_t.grad is not None
        assert torch.isfinite(cp_t.grad).all() and torch.isfinite(w_t.grad).all()

    for grid in (True, False):
        sl_d = rtt.NurbsSurfaceLayer(kv_d, kv_d, 1, 1, u_d, u_d, grid=grid, dtype=torch.float32)
        scp_np = np.stack(np.meshgrid(np.arange(4), np.arange(4), indexing="ij"), axis=-1).astype(np.float32)
        sw_np = np.outer(w_f32, np.ones(4, dtype=np.float32))
        surf_ref = rt.NurbsSurface(1, 1, scp_np.astype(float), kv_d, kv_d, sw_np.astype(float))
        sref = surf_ref.eval_grid(u_d, u_d) if grid else surf_ref.eval_batch(u_d, u_d)
        scp_d = torch.tensor(scp_np, requires_grad=True)
        sw_d = torch.tensor(sw_np, requires_grad=True)
        sout_d = sl_d(scp_d, sw_d)
        assert torch.isfinite(sout_d).all()
        np.testing.assert_allclose(sout_d.detach().numpy(), sref, atol=1e-6, rtol=1e-6)
        sout_d.sum().backward()
        assert scp_d.grad is not None and sw_d.grad is not None
        assert torch.isfinite(scp_d.grad).all() and torch.isfinite(sw_d.grad).all()

    kv_m = np.array([0.0, 0.0, 0.5, 1.0, 1.0], dtype=np.float64)
    lm = rtt.NurbsCurveLayer(kv_m, 1, np.array([0.5]), deriv_order=0, dtype=torch.float64)
    cpm = torch.tensor([[0.0, 0.0], [1.0, 2.0], [3.0, 0.0]], dtype=torch.float64, requires_grad=True)
    wm = torch.tensor([1e200, 1e-200, 1e200], dtype=torch.float64, requires_grad=True)
    ym = lm(cpm, wm)
    torch.testing.assert_close(ym, torch.tensor([[1.0, 2.0]], dtype=torch.float64), atol=1e-13, rtol=1e-13)
    ym.sum().backward()
    assert cpm.grad is not None and wm.grad is not None
    assert torch.isfinite(cpm.grad).all() and torch.isfinite(wm.grad).all()


def test_torch_f32_boundary_snapping_and_compat_normalize() -> None:
    from rtgeomdl.compat import knotvector

    kv_08 = np.array([0.0, 0.0, 0.0, 0.8, 0.8, 0.8], dtype=np.float64)
    cp_t = torch.tensor([[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]], dtype=torch.float32, requires_grad=True)
    tgt_t = torch.tensor([[2.0, 0.0]], dtype=torch.float32)
    u_t, _, _ = rtt.project_curve(tgt_t, cp_t.detach(), kv_08, 2)
    u_t = u_t.detach().requires_grad_(True)
    y_t = rtt.eval_curve(u_t, cp_t, kv_08, 2)
    torch.testing.assert_close(y_t, torch.tensor([[1.0, 0.0]], dtype=torch.float32), atol=1e-6, rtol=1e-6)
    y_t.sum().backward()
    assert u_t.grad is not None and cp_t.grad is not None
    assert torch.isfinite(u_t.grad).all() and torch.isfinite(cp_t.grad).all()

    yd_t = rtt.eval_curve_ders(u_t.detach().requires_grad_(True), cp_t.detach().requires_grad_(True), kv_08, 2, 1)
    assert torch.isfinite(yd_t).all()
    yd_t.sum().backward()

    ku_08 = np.array([0.0, 0.0, 0.8, 0.8], dtype=np.float64)
    scp_t = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    pu_s, pv_s, _, _ = rtt.project_surface(torch.tensor([[2.0, 2.0, 0.0]], dtype=torch.float32), scp_t.detach(), ku_08, ku_08, 1, 1)
    pu_s = pu_s.detach().requires_grad_(True)
    pv_s = pv_s.detach().requires_grad_(True)
    ys_s = rtt.eval_surface(pu_s, pv_s, scp_t, ku_08, ku_08, 1, 1)
    torch.testing.assert_close(ys_s, torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32), atol=1e-6, rtol=1e-6)
    ys_s.sum().backward()
    yg_s = rtt.eval_surface_grid(pu_s.detach().requires_grad_(True), pv_s.detach().requires_grad_(True), scp_t.detach().requires_grad_(True), ku_08, ku_08, 1, 1)
    yg_s.sum().backward()
    assert torch.isfinite(yg_s).all()

    for bad in (-1e-3, 0.801):
        with pytest.raises(rt.DomainError):
            rtt.eval_curve(torch.tensor([bad], dtype=torch.float32), cp_t.detach(), kv_08, 2)

    assert knotvector.normalize([0.0, 0.0, 5e-324, 5e-324]) == [0.0, 0.0, 1.0, 1.0]
    assert knotvector.normalize([0.0, 0.0, 5e-324, 1.5e-323, 1.5e-323]) == [
        0.0,
        0.0,
        1.0 / 3.0,
        1.0,
        1.0,
    ]
    assert knotvector.normalize([-1e308, 0.0, 1e308]) == [0.0, 0.5, 1.0]


def test_torch_lsq_auto_param_gradcheck_curve_and_surface() -> None:
    pts = torch.tensor(
        [[t, np.sin(t * np.pi), 0.2 * np.cos(t * np.pi)] for t in np.linspace(0.0, 1.0, 12)],
        dtype=torch.float64,
        requires_grad=True,
    )
    for method in ("chord", "centripetal"):
        for pin, lam in ((True, 0.0), (False, 0.04)):
            assert torch.autograd.gradcheck(
                lambda q_, m_=method, p_=pin, l_=lam: rtt.fit_curve_lsq(
                    q_, degree=3, num_ctrlpts=7, method=m_, pin_endpoints=p_, smoothing_lambda=l_
                )[0],
                (pts,),
                eps=1e-6,
                atol=1e-4,
                rtol=1e-3,
            )
    assert torch.autograd.gradcheck(
        lambda q_: rtt.fit_curve_lsq(q_, degree=3, num_ctrlpts=12, method="chord")[0],
        (pts,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    u = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    v = np.linspace(0.0, 1.0, 4, dtype=np.float64)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    grid = torch.tensor(
        np.stack([uu + 0.05 * np.sin(vv), vv + 0.05 * np.cos(uu), 0.3 * np.sin(np.pi * uu) * np.cos(np.pi * vv)], axis=-1),
        dtype=torch.float64,
        requires_grad=True,
    )
    for method in ("chord", "centripetal"):
        assert torch.autograd.gradcheck(
            lambda g_, m_=method: rtt.fit_surface_lsq(
                g_, 2, 2, 4, 3, method=m_, pin_endpoints=True, smoothing_lambda=0.02
            )[0],
            (grid,),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )


def test_torch_tier2_create_graph_raises_explicit_error_all_ops() -> None:
    knots, deg, cp_t, w_t = _curve_fixture(True)
    assert w_t is not None
    u = torch.tensor([0.2, 0.7], dtype=torch.float64, requires_grad=True)
    cp = cp_t.detach().clone().requires_grad_(True)
    w = w_t.detach().clone().requires_grad_(True)
    tgt = torch.tensor([[0.5, 0.5, 0.1]], dtype=torch.float64, requires_grad=True)
    ku, kv, pu, pv, scp_t, sw_t = _surface_fixture(True)
    assert sw_t is not None
    us = torch.tensor([0.25, 0.75], dtype=torch.float64, requires_grad=True)
    vs = torch.tensor([0.3, 0.8], dtype=torch.float64, requires_grad=True)
    scp = scp_t.detach().clone().requires_grad_(True)
    sw = sw_t.detach().clone().requires_grad_(True)
    stgt = torch.tensor([[0.5, 0.5, 0.5]], dtype=torch.float64, requires_grad=True)
    q = torch.tensor([[t, np.sin(t * np.pi)] for t in np.linspace(0.0, 1.0, 10)], dtype=torch.float64, requires_grad=True)
    uu, vv = np.meshgrid(np.linspace(0.0, 1.0, 4), np.linspace(0.0, 1.0, 4), indexing="ij")
    grid = torch.tensor(np.stack([uu, vv, np.sin(uu)], axis=-1), dtype=torch.float64, requires_grad=True)

    ops = [
        (lambda: rtt.eval_curve(u, cp, knots, deg, w).pow(2).sum(), cp),
        (lambda: rtt.eval_curve_ders(u, cp, knots, deg, 2, w).pow(2).sum(), cp),
        (lambda: rtt.eval_surface(us, vs, scp, ku, kv, pu, pv, sw).pow(2).sum(), scp),
        (lambda: rtt.eval_surface_grid(us, vs, scp, ku, kv, pu, pv, sw).pow(2).sum(), scp),
        (lambda: rtt.project_curve_distance(tgt, cp, knots, deg, w, squared=True).sum(), cp),
        (lambda: rtt.project_surface_distance(stgt, scp, ku, kv, pu, pv, sw, squared=True).sum(), scp),
        (lambda: rtt.project_curve(tgt, cp, knots, deg, w)[1].pow(2).sum(), cp),
        (lambda: rtt.project_surface(stgt, scp, ku, kv, pu, pv, sw)[2].pow(2).sum(), scp),
        (lambda: rtt.fit_curve_lsq(q, 3, 6)[0].pow(2).sum(), q),
        (lambda: rtt.fit_surface_lsq(grid, 2, 2, 3, 3)[0].pow(2).sum(), grid),
    ]
    for fn, inp in ops:
        with pytest.raises(NotImplementedError, match="create_graph=True"):
            torch.autograd.grad(fn(), inp, create_graph=True)


def test_torch_tier2_batched_eval_and_validate_weights_and_default_device() -> None:
    knots, deg, cp_t, w_t = _curve_fixture(True)
    assert w_t is not None
    cp_0 = cp_t.detach()
    w_0 = w_t.detach()
    rng = np.random.default_rng(123)
    u = torch.tensor([0.15, 0.5, 0.82], dtype=torch.float64, requires_grad=True)
    cp_b = torch.stack([cp_0, cp_0 * 1.15 + 0.1, cp_0 * 0.8 - 0.2], dim=0).requires_grad_(True)
    w_s = w_0.clone().requires_grad_(True)
    w_b = torch.stack([w_0, w_0 * 0.8 + 0.2, w_0 * 1.2 + 0.1], dim=0).requires_grad_(True)

    assert torch.autograd.gradcheck(
        lambda u_, p_: rtt.eval_curve(u_, p_, knots, deg), (u, cp_b)
    )
    assert torch.autograd.gradcheck(
        lambda u_, p_, w_: rtt.eval_curve(u_, p_, knots, deg, w_), (u, cp_b, w_s)
    )
    assert torch.autograd.gradcheck(
        lambda u_, p_, w_: rtt.eval_curve_ders(u_, p_, knots, deg, 2, w_), (u, cp_b, w_b)
    )

    ku, kv, pu, pv, scp_t, sw_t = _surface_fixture(True)
    assert sw_t is not None
    scp_0 = scp_t.detach()
    sw_0 = sw_t.detach()
    us = torch.tensor([0.2, 0.7], dtype=torch.float64, requires_grad=True)
    vs = torch.tensor([0.3, 0.8], dtype=torch.float64, requires_grad=True)
    scp_b = torch.stack([scp_0, scp_0 * 1.1 + 0.05], dim=0).requires_grad_(True)
    sw_b = torch.stack([sw_0, sw_0 * 0.9 + 0.1], dim=0).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda u_, v_, p_, w_: rtt.eval_surface(u_, v_, p_, ku, kv, pu, pv, w_), (us, vs, scp_b, sw_b)
    )
    assert torch.autograd.gradcheck(
        lambda u_, v_, p_, w_: rtt.eval_surface_grid(u_, v_, p_, ku, kv, pu, pv, w_),
        (us, vs, scp_b, sw_0.clone().requires_grad_(True)),
    )

    layer_val = rtt.NurbsCurveLayer(knots, deg, np.linspace(0.0, 1.0, 16), deriv_order=1, validate_weights=True)
    bad_w = w_0.clone()
    bad_w[0] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        layer_val(cp_0, bad_w)

    slayer_val = rtt.NurbsSurfaceLayer(ku, kv, pu, pv, np.linspace(0.0, 1.0, 5), np.linspace(0.0, 1.0, 5), validate_weights=True)
    bad_sw = sw_0.clone()
    bad_sw[0, 0] = -1.0
    with pytest.raises(ValueError, match="strictly positive"):
        slayer_val(scp_0, bad_sw)

    kv5 = np.pad(np.linspace(0.0, 1.0, 14), 5, "edge")
    l_bf16 = rtt.NurbsCurveLayer(kv5, 5, np.linspace(0.0, 1.0, 64), deriv_order=2, dtype=torch.bfloat16)
    cp_bf = torch.tensor(rng.standard_normal((4, 18, 3)), dtype=torch.bfloat16, requires_grad=True)
    w_bf = torch.tensor(rng.uniform(0.5, 1.5, (4, 18)), dtype=torch.bfloat16, requires_grad=True)
    out_bf = l_bf16(cp_bf, w_bf)
    out_bf.sum().backward()
    assert torch.isfinite(out_bf).all() and cp_bf.grad is not None and w_bf.grad is not None
    assert torch.isfinite(cp_bf.grad).all() and torch.isfinite(w_bf.grad).all()

    if torch.backends.mps.is_available():
        try:
            torch.set_default_device("mps")
            with pytest.raises(NotImplementedError, match="NurbsCurveLayer"):
                rtt.basis_matrix_torch_csr(knots, deg, np.linspace(0.0, 1.0, 8), dtype=torch.float32, device=None)
        finally:
            torch.set_default_device("cpu")


def test_torch_out_dtype_high_order_float16_curve_and_surface() -> None:
    rng = np.random.default_rng(131)
    for dom_max in (1.0, 8.0):
        knots = np.pad(np.linspace(0.0, dom_max, 48 - 7 + 1), 7, "edge")
        params = np.linspace(0.0, dom_max, 64)
        cp_np = rng.standard_normal((4, 48, 3))
        cp16 = torch.tensor(cp_np, dtype=torch.float16, requires_grad=True)
        layer_f32_out = rtt.NurbsCurveLayer(
            knots, 7, params, deriv_order=4, dtype=torch.float16, out_dtype=torch.float32
        )
        assert layer_f32_out.basis_vals.dtype == torch.float32
        assert layer_f32_out.dense_basis is not None and layer_f32_out.dense_basis.dtype == torch.float32
        out = layer_f32_out(cp16)
        assert out.dtype == torch.float32
        assert torch.isfinite(out).all()
        ref = rtt.NurbsCurveLayer(knots, 7, params, deriv_order=4, dtype=torch.float64)(
            cp16.detach().to(torch.float64)
        ).to(torch.float32)
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-3)
        snap_w = 1e-18 if dom_max == 1.0 else 1e-12
        loss = out[..., 0, :].pow(2).mean() + snap_w * out[..., 4, :].pow(2).mean()
        loss.backward()
        assert cp16.grad is not None and cp16.grad.dtype == torch.float16
        assert torch.isfinite(cp16.grad).all()

    kv5 = np.pad(np.linspace(0.0, 1.0, 14), 5, "edge")
    l_rat = rtt.NurbsCurveLayer(
        kv5, 5, np.linspace(0.0, 1.0, 64), deriv_order=2, dtype=torch.float16, out_dtype=torch.float32
    )
    cp_r = torch.tensor(rng.standard_normal((2, 18, 3)), dtype=torch.float16, requires_grad=True)
    w_r = torch.tensor(rng.uniform(0.5, 1.5, (2, 18)), dtype=torch.float16, requires_grad=True)
    out_r = l_rat(cp_r, w_r)
    assert out_r.dtype == torch.float32 and torch.isfinite(out_r).all()
    (1e-4 * out_r.pow(2).mean()).backward()
    assert cp_r.grad is not None and w_r.grad is not None
    assert torch.isfinite(cp_r.grad).all() and torch.isfinite(w_r.grad).all()

    ku = rt.generate_uniform_knots(2, 5)
    kv = rt.generate_uniform_knots(2, 6)
    sl = rtt.NurbsSurfaceLayer(
        ku, kv, 2, 2, np.linspace(0.0, 1.0, 8), np.linspace(0.0, 1.0, 8),
        dtype=torch.float16, out_dtype=torch.float32,
    )
    scp = torch.tensor(rng.standard_normal((5, 6, 3)), dtype=torch.float16, requires_grad=True)
    sout = sl(scp)
    assert sout.dtype == torch.float32 and torch.isfinite(sout).all()
    sout.pow(2).mean().backward()
    assert scp.grad is not None and torch.isfinite(scp.grad).all()

    with pytest.raises(TypeError, match="out_dtype"):
        rtt.NurbsCurveLayer(ku, 2, np.linspace(0.0, 1.0, 4), out_dtype=torch.int32)
    with pytest.raises(TypeError, match="out_dtype"):
        rtt.NurbsSurfaceLayer(ku, kv, 2, 2, np.linspace(0.0, 1.0, 4), np.linspace(0.0, 1.0, 4), out_dtype=torch.int32)


def test_torch_block_banded_and_chunked_curve_surface_autograd() -> None:
    rng = np.random.default_rng(130)
    n_ctrl = 140
    deg = 3
    kv = rt.generate_uniform_knots(deg, n_ctrl) * 10.0
    u_sorted = np.linspace(0.0, 10.0, 40, dtype=np.float64)
    u_unsorted = rng.permutation(np.linspace(0.0, 10.0, 40, dtype=np.float64))

    for d_ord in (0, 2):
        l_blk = rtt.NurbsCurveLayer(kv, deg, u_sorted, deriv_order=d_ord, dtype=torch.float64)
        assert l_blk.dense_basis is None and l_blk.block_basis is not None
        cp_2d = torch.tensor(rng.standard_normal((n_ctrl, 2)), dtype=torch.float64, requires_grad=True)
        cp_3d = torch.tensor(rng.standard_normal((2, n_ctrl, 2)), dtype=torch.float64, requires_grad=True)
        cp_4d = torch.tensor(rng.standard_normal((2, 2, n_ctrl, 2)), dtype=torch.float64, requires_grad=True)
        w_1d = torch.tensor(rng.uniform(0.5, 1.5, (n_ctrl,)), dtype=torch.float64, requires_grad=True)

        for cp_in in (cp_2d, cp_3d, cp_4d):
            out = l_blk(cp_in)
            ref = (
                rtt.eval_curve(torch.tensor(u_sorted), cp_in.detach(), kv, deg)
                if d_ord == 0
                else rtt.eval_curve_ders(torch.tensor(u_sorted), cp_in.detach(), kv, deg, d_ord)
            )
            torch.testing.assert_close(out, ref, atol=1e-12, rtol=1e-12)

        assert torch.autograd.gradcheck(lambda p: l_blk(p), (cp_2d,))
        assert torch.autograd.gradgradcheck(lambda p: l_blk(p), (cp_2d,))
        assert torch.autograd.gradcheck(lambda p, w: l_blk(p, w), (cp_3d, w_1d))
        assert torch.autograd.gradgradcheck(lambda p, w: l_blk(p, w), (cp_3d, w_1d))

        out_vm = torch.func.vmap(l_blk)(cp_3d)
        torch.testing.assert_close(out_vm, l_blk(cp_3d), atol=1e-12, rtol=1e-12)

        cp_empty = torch.empty((0, n_ctrl, 2), dtype=torch.float64, requires_grad=True)
        out_empty = l_blk(cp_empty)
        assert out_empty.shape[0] == 0
        out_empty.sum().backward()
        assert cp_empty.grad is not None and cp_empty.grad.shape == cp_empty.shape

        l_rt = rtt.NurbsCurveLayer(kv, deg, u_sorted, deriv_order=d_ord, dtype=torch.float32).half().double()
        assert l_rt.block_basis is not None and l_rt.block_basis.dtype == torch.float64
        torch.testing.assert_close(l_rt(cp_2d.detach()), l_blk(cp_2d.detach()), atol=1e-14, rtol=1e-14)

        l_uns = rtt.NurbsCurveLayer(kv, deg, u_unsorted, deriv_order=d_ord, dtype=torch.float64)
        assert (
            l_uns.dense_basis is None
            and l_uns.block_basis is not None
            and l_uns.block_perm is not None
            and l_uns.block_inv_perm is not None
        )
        ref_uns = (
            rtt.eval_curve(torch.tensor(u_unsorted), cp_3d.detach(), kv, deg)
            if d_ord == 0
            else rtt.eval_curve_ders(torch.tensor(u_unsorted), cp_3d.detach(), kv, deg, d_ord)
        )
        torch.testing.assert_close(l_uns(cp_3d), ref_uns, atol=1e-12, rtol=1e-12)
        assert torch.autograd.gradcheck(lambda p: l_uns(p), (cp_2d,))
        assert torch.autograd.gradgradcheck(lambda p: l_uns(p), (cp_2d,))
        assert torch.autograd.gradcheck(lambda p, w: l_uns(p, w), (cp_3d, w_1d))
        assert torch.autograd.gradgradcheck(lambda p, w: l_uns(p, w), (cp_3d, w_1d))
        torch.testing.assert_close(torch.func.vmap(l_uns)(cp_3d), l_uns(cp_3d), atol=1e-12, rtol=1e-12)

        u_sparse = np.linspace(0.0, 10.0, 16, dtype=np.float64)
        l_sp = rtt.NurbsCurveLayer(kv, deg, u_sparse, deriv_order=d_ord, dtype=torch.float64)
        assert l_sp.dense_basis is None and l_sp.block_basis is None
        assert torch.autograd.gradcheck(lambda p: l_sp(p), (cp_2d,))
        assert torch.autograd.gradgradcheck(lambda p: l_sp(p), (cp_2d,))
        assert torch.autograd.gradcheck(lambda p: l_sp(p), (cp_3d,))
        assert torch.autograd.gradgradcheck(lambda p: l_sp(p), (cp_3d,))
        torch.testing.assert_close(torch.func.vmap(l_sp)(cp_3d), l_sp(cp_3d), atol=1e-12, rtol=1e-12)

    kv_v = rt.generate_uniform_knots(2, 6)
    us_s = np.linspace(0.0, 10.0, 32, dtype=np.float64)
    vs_s = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    sl_mix = rtt.NurbsSurfaceLayer(kv, kv_v, deg, 2, us_s, vs_s, grid=True, dtype=torch.float64)
    assert sl_mix.u_dense is None and sl_mix.u_block_basis is not None and sl_mix.v_dense is not None
    scp_m = torch.tensor(rng.standard_normal((n_ctrl, 6, 2)), dtype=torch.float64, requires_grad=True)
    ref_sg = rtt.eval_surface_grid(torch.tensor(us_s), torch.tensor(vs_s), scp_m.detach(), kv, kv_v, deg, 2)
    torch.testing.assert_close(sl_mix(scp_m), ref_sg, atol=1e-12, rtol=1e-12)
    assert torch.autograd.gradcheck(lambda p: sl_mix(p), (scp_m,))
    assert torch.autograd.gradgradcheck(lambda p: sl_mix(p), (scp_m,))

    us_uns = rng.permutation(us_s)
    sl_uns = rtt.NurbsSurfaceLayer(kv, kv_v, deg, 2, us_uns, vs_s, grid=True, dtype=torch.float64)
    assert (
        sl_uns.u_dense is None
        and sl_uns.u_block_basis is not None
        and sl_uns.u_block_perm is not None
        and sl_uns.u_block_inv_perm is not None
    )
    ref_sg_uns = rtt.eval_surface_grid(
        torch.tensor(us_uns), torch.tensor(vs_s), scp_m.detach(), kv, kv_v, deg, 2
    )
    torch.testing.assert_close(sl_uns(scp_m), ref_sg_uns, atol=1e-12, rtol=1e-12)
    assert torch.autograd.gradcheck(lambda p: sl_uns(p), (scp_m,))
    assert torch.autograd.gradgradcheck(lambda p: sl_uns(p), (scp_m,))

    ku_sc = rt.generate_uniform_knots(2, 5)
    kv_sc = rt.generate_uniform_knots(2, 6)
    us_sc = np.linspace(0.0, 1.0, 18, dtype=np.float64)
    vs_sc = np.linspace(1.0, 0.0, 18, dtype=np.float64)
    sl_sc = rtt.NurbsSurfaceLayer(ku_sc, kv_sc, 2, 2, us_sc, vs_sc, grid=False, dtype=torch.float64)
    scp_sc = torch.tensor(rng.standard_normal((2, 5, 6, 2)), dtype=torch.float64, requires_grad=True)
    ref_sc = rtt.eval_surface(torch.tensor(us_sc), torch.tensor(vs_sc), scp_sc.detach(), ku_sc, kv_sc, 2, 2)
    torch.testing.assert_close(sl_sc(scp_sc), ref_sc, atol=1e-12, rtol=1e-12)
    assert torch.autograd.gradcheck(lambda p: sl_sc(p), (scp_sc,))
    assert torch.autograd.gradgradcheck(lambda p: sl_sc(p), (scp_sc,))
    torch.testing.assert_close(torch.func.vmap(sl_sc)(scp_sc), sl_sc(scp_sc), atol=1e-12, rtol=1e-12)


def test_torch_tier2_empty_batch_and_singleton_weights() -> None:
    rng = np.random.default_rng(132)
    deg = 3
    n_ctrl = 6
    knots = rt.generate_uniform_knots(deg, n_ctrl)
    u = torch.linspace(0.05, 0.95, 5, dtype=torch.float64, requires_grad=True)
    u_empty = torch.empty((0,), dtype=torch.float64, requires_grad=True)

    for p_shape, w_shape, expected_batch in (
        ((0, n_ctrl, 3), None, (0,)),
        ((2, 0, n_ctrl, 3), None, (2, 0)),
        ((0, n_ctrl, 3), (n_ctrl,), (0,)),
        ((0, n_ctrl, 3), (1, n_ctrl), (0,)),
        ((1, n_ctrl, 3), (0, n_ctrl), (0,)),
        ((2, 0, n_ctrl, 3), (1, 1, n_ctrl), (2, 0)),
    ):
        for u_in in (u, u_empty):
            u_t = u_in.detach().clone().requires_grad_(True)
            p_t = torch.ones(p_shape, dtype=torch.float64, requires_grad=True)
            w_t = (
                None
                if w_shape is None
                else torch.ones(w_shape, dtype=torch.float64, requires_grad=True)
            )
            out_c = rtt.eval_curve(u_t, p_t, knots, deg, w_t)
            assert out_c.shape == (*expected_batch, u_t.shape[0], 3)
            out_c.sum().backward()
            assert u_t.grad is not None and torch.equal(u_t.grad, torch.zeros_like(u_t))
            assert p_t.grad is not None and torch.equal(p_t.grad, torch.zeros_like(p_t))
            if w_t is not None:
                assert w_t.grad is not None and torch.equal(w_t.grad, torch.zeros_like(w_t))

            u_d = u_in.detach().clone().requires_grad_(True)
            p_d = torch.ones(p_shape, dtype=torch.float64, requires_grad=True)
            w_d = (
                None
                if w_shape is None
                else torch.ones(w_shape, dtype=torch.float64, requires_grad=True)
            )
            out_d = rtt.eval_curve_ders(u_d, p_d, knots, deg, 2, w_d)
            assert out_d.shape == (*expected_batch, u_d.shape[0], 3, 3)
            out_d.sum().backward()
            assert u_d.grad is not None and torch.equal(u_d.grad, torch.zeros_like(u_d))
            assert p_d.grad is not None and torch.equal(p_d.grad, torch.zeros_like(p_d))
            if w_d is not None:
                assert w_d.grad is not None and torch.equal(w_d.grad, torch.zeros_like(w_d))

    with pytest.raises(rt.NurbsError):
        rtt.eval_curve(u.detach(), torch.empty((0, n_ctrl, 0), dtype=torch.float64), knots, deg)
    with pytest.raises(rt.NurbsError):
        rtt.eval_curve(
            u.detach(),
            torch.empty((0, n_ctrl, 3), dtype=torch.float64),
            knots,
            deg,
            torch.tensor([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float64),
        )
    with pytest.raises(rt.NurbsError):
        rtt.eval_curve(
            torch.tensor([2.0], dtype=torch.float64),
            torch.empty((0, n_ctrl, 3), dtype=torch.float64),
            knots,
            deg,
        )

    pu, pv, nu, nv = 2, 2, 4, 5
    ku = rt.generate_uniform_knots(pu, nu)
    kv = rt.generate_uniform_knots(pv, nv)
    su = torch.linspace(0.1, 0.9, 4, dtype=torch.float64)
    sv = torch.linspace(0.2, 0.8, 4, dtype=torch.float64)
    sv_grid = torch.linspace(0.2, 0.8, 3, dtype=torch.float64)
    for sp_shape, sw_shape, expected_batch in (
        ((0, nu, nv, 3), None, (0,)),
        ((2, 0, nu, nv, 3), (nu, nv), (2, 0)),
        ((0, nu, nv, 3), (1, nu, nv), (0,)),
        ((1, nu, nv, 3), (0, nu, nv), (0,)),
    ):
        u_t = su.clone().requires_grad_(True)
        v_t = sv.clone().requires_grad_(True)
        p_t = torch.ones(sp_shape, dtype=torch.float64, requires_grad=True)
        w_t = (
            None
            if sw_shape is None
            else torch.ones(sw_shape, dtype=torch.float64, requires_grad=True)
        )
        out_s = rtt.eval_surface(u_t, v_t, p_t, ku, kv, pu, pv, w_t)
        assert out_s.shape == (*expected_batch, 4, 3)
        out_s.sum().backward()
        assert u_t.grad is not None and torch.equal(u_t.grad, torch.zeros_like(u_t))
        assert v_t.grad is not None and torch.equal(v_t.grad, torch.zeros_like(v_t))
        assert p_t.grad is not None and torch.equal(p_t.grad, torch.zeros_like(p_t))
        if w_t is not None:
            assert w_t.grad is not None and torch.equal(w_t.grad, torch.zeros_like(w_t))

        ug_t = su.clone().requires_grad_(True)
        vg_t = sv_grid.clone().requires_grad_(True)
        pg_t = torch.ones(sp_shape, dtype=torch.float64, requires_grad=True)
        wg_t = (
            None
            if sw_shape is None
            else torch.ones(sw_shape, dtype=torch.float64, requires_grad=True)
        )
        out_g = rtt.eval_surface_grid(ug_t, vg_t, pg_t, ku, kv, pu, pv, wg_t)
        assert out_g.shape == (*expected_batch, 4, 3, 3)
        out_g.sum().backward()
        assert ug_t.grad is not None and torch.equal(ug_t.grad, torch.zeros_like(ug_t))
        assert vg_t.grad is not None and torch.equal(vg_t.grad, torch.zeros_like(vg_t))
        assert pg_t.grad is not None and torch.equal(pg_t.grad, torch.zeros_like(pg_t))
        if wg_t is not None:
            assert wg_t.grad is not None and torch.equal(wg_t.grad, torch.zeros_like(wg_t))

    with pytest.raises(rt.NurbsError):
        rtt.eval_surface(
            su, sv, torch.empty((0, nu, nv, 0), dtype=torch.float64), ku, kv, pu, pv
        )

    cp_b = torch.tensor(rng.standard_normal((2, 3, n_ctrl, 2)), dtype=torch.float64, requires_grad=True)
    w_sing = torch.tensor(rng.uniform(0.5, 1.5, (1, 1, n_ctrl)), dtype=torch.float64, requires_grad=True)
    u_chk = torch.linspace(0.1, 0.9, 4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda u_, p_, w_: rtt.eval_curve(u_, p_, knots, deg, w_), (u_chk, cp_b, w_sing))
    assert torch.autograd.gradcheck(
        lambda u_, p_, w_: rtt.eval_curve_ders(u_, p_, knots, deg, 2, w_), (u_chk, cp_b, w_sing)
    )
    scp_b = torch.tensor(rng.standard_normal((3, nu, nv, 2)), dtype=torch.float64, requires_grad=True)
    sw_sing = torch.tensor(rng.uniform(0.5, 1.5, (1, nu, nv)), dtype=torch.float64, requires_grad=True)
    su_chk = torch.linspace(0.1, 0.9, 3, dtype=torch.float64, requires_grad=True)
    sv_chk = torch.linspace(0.2, 0.8, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda u_, v_, p_, w_: rtt.eval_surface(u_, v_, p_, ku, kv, pu, pv, w_),
        (su_chk, sv_chk, scp_b, sw_sing),
    )
    assert torch.autograd.gradcheck(
        lambda u_, v_, p_, w_: rtt.eval_surface_grid(u_, v_, p_, ku, kv, pu, pv, w_),
        (su_chk, sv_chk, scp_b, sw_sing),
    )


def test_torch_validate_weights_guards_and_aminmax() -> None:
    knots = rt.generate_uniform_knots(2, 4)
    u = np.linspace(0.0, 1.0, 8, dtype=np.float64)
    layer = rtt.NurbsCurveLayer(knots, 2, u, dtype=torch.float64, validate_weights=True)
    cp = torch.randn((2, 4, 3), dtype=torch.float64)

    for bad_val in (0.0, -0.5, float("nan"), float("inf"), float("-inf")):
        w_bad = torch.ones((2, 4), dtype=torch.float64)
        w_bad[1, 2] = bad_val
        with pytest.raises(ValueError, match="strictly positive and finite"):
            layer(cp, w_bad)

    w_empty = torch.empty((0, 4), dtype=torch.float64)
    cp_empty = torch.empty((0, 4, 3), dtype=torch.float64)
    out_empty = layer(cp_empty, w_empty)
    assert out_empty.shape == (0, 8, 3)

    w_ok = torch.ones((2, 4), dtype=torch.float64)
    with pytest.raises(RuntimeError, match="validate_weights=True"):
        torch.func.vmap(layer)(cp, w_ok)

    compiled = torch.compile(layer, backend="eager", fullgraph=True)
    with pytest.raises(RuntimeError, match="validate_weights=True"):
        compiled(cp, w_ok)

    ku = rt.generate_uniform_knots(2, 4)
    kv = rt.generate_uniform_knots(2, 4)
    slayer = rtt.NurbsSurfaceLayer(ku, kv, 2, 2, u[:4], u[:4], dtype=torch.float64, validate_weights=True)
    scp = torch.randn((2, 4, 4, 3), dtype=torch.float64)
    sw_ok = torch.ones((2, 4, 4), dtype=torch.float64)
    with pytest.raises(RuntimeError, match="validate_weights=True"):
        torch.func.vmap(slayer)(scp, sw_ok)


def test_torch_bmm_block_banded_and_non_persistent_state_dict() -> None:
    rng = np.random.default_rng(139)
    n_ctrl = 256
    deg = 5
    kv = rt.generate_uniform_knots(deg, n_ctrl)
    for m_samples in (64, 67):
        u_sorted = np.linspace(0.0, 1.0, m_samples, dtype=np.float64)
        u_unsorted = rng.permutation(u_sorted)
        for d_ord in (0, 2):
            ls = rtt.NurbsCurveLayer(kv, deg, u_sorted, deriv_order=d_ord, dtype=torch.float64)
            lu = rtt.NurbsCurveLayer(kv, deg, u_unsorted, deriv_order=d_ord, dtype=torch.float64)
            assert ls.block_basis is not None and ls.block_win_idx is not None
            assert ls.block_perm is None and ls.block_inv_perm is None
            assert lu.block_basis is not None and lu.block_win_idx is not None
            assert lu.block_perm is not None and lu.block_inv_perm is not None
            assert ls.state_dict() == {} and lu.state_dict() == {}

            cp = torch.tensor(rng.standard_normal((2, n_ctrl, 2)), dtype=torch.float64, requires_grad=True)
            ref_u = (
                rtt.eval_curve(torch.tensor(u_unsorted), cp.detach(), kv, deg)
                if d_ord == 0
                else rtt.eval_curve_ders(torch.tensor(u_unsorted), cp.detach(), kv, deg, d_ord)
            )
            lu.load_state_dict(ls.state_dict(), strict=True)
            torch.testing.assert_close(lu(cp), ref_u, atol=1e-9, rtol=1e-11)
            assert torch.autograd.gradcheck(lambda p: lu(p), (cp[:1, :, :1].detach().requires_grad_(True),))
            assert torch.autograd.gradgradcheck(lambda p: lu(p), (cp[:1, :, :1].detach().requires_grad_(True),))
            torch.testing.assert_close(torch.func.vmap(lu)(cp), lu(cp), atol=1e-11, rtol=1e-11)

            comp_u = torch.compile(lu, backend="aot_eager", fullgraph=True)
            torch.testing.assert_close(comp_u(cp), ref_u, atol=1e-9, rtol=1e-11)

    kv_v = rt.generate_uniform_knots(2, 6)
    us_s = np.linspace(0.0, 1.0, 67, dtype=np.float64)
    us_u = rng.permutation(us_s)
    vs_s = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    sls = rtt.NurbsSurfaceLayer(kv, kv_v, deg, 2, us_s, vs_s, grid=True, dtype=torch.float64)
    slu = rtt.NurbsSurfaceLayer(kv, kv_v, deg, 2, us_u, vs_s, grid=True, dtype=torch.float64)
    assert sls.u_block_win_idx is not None and slu.u_block_win_idx is not None
    assert sls.state_dict() == {} and slu.state_dict() == {}
    slu.load_state_dict(sls.state_dict(), strict=True)
    scp = torch.tensor(rng.standard_normal((n_ctrl, 6, 2)), dtype=torch.float64, requires_grad=True)
    ref_su = rtt.eval_surface_grid(torch.tensor(us_u), torch.tensor(vs_s), scp.detach(), kv, kv_v, deg, 2)
    torch.testing.assert_close(slu(scp), ref_su, atol=1e-11, rtol=1e-11)

    if torch.backends.mps.is_available():
        prev_det = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            lm = rtt.NurbsCurveLayer(
                kv,
                deg,
                np.linspace(0.0, 1.0, 67, dtype=np.float64),
                deriv_order=2,
                dtype=torch.float32,
                device="mps",
                block_basis=True,
            )
            cpm = torch.randn((2, n_ctrl, 3), device="mps", dtype=torch.float32, requires_grad=True)
            outm = lm(cpm)
            outm.square().mean().backward()
            assert cpm.grad is not None and torch.isfinite(cpm.grad).all()
        finally:
            torch.use_deterministic_algorithms(prev_det)


def test_torch_autocast_backward_inside_context_cpu_and_mps() -> None:
    deg = 3
    u_200 = np.linspace(0.0, 1.0, 200, dtype=np.float64)
    u_16 = np.linspace(0.0, 1.0, 16, dtype=np.float64)

    for m_ctrl, params, bb in (
        (16, u_200, "auto"),
        (160, u_200, True),
        (280, u_200, "auto"),
        (280, u_16, "auto"),
    ):
        kv = rt.generate_uniform_knots(deg, m_ctrl)
        layer = rtt.NurbsCurveLayer(kv, deg, params, deriv_order=2, dtype=torch.float32, block_basis=bb)
        torch.manual_seed(2)
        cp_in = torch.randn((4, m_ctrl, 3), dtype=torch.float32, requires_grad=True)
        w_in = (torch.rand((4, m_ctrl), dtype=torch.float32) * 0.5 + 0.5).requires_grad_(True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            out = layer(cp_in, w_in)
            out.square().mean().backward()
        assert out.dtype == torch.float32 and torch.isfinite(out).all()
        assert cp_in.grad is not None and torch.isfinite(cp_in.grad).all()
        assert w_in.grad is not None and torch.isfinite(w_in.grad).all()

    ku_s = rt.generate_uniform_knots(3, 16)
    kv_s = rt.generate_uniform_knots(3, 16)
    us_s = np.linspace(0.0, 1.0, 32, dtype=np.float64)
    vs_s = np.linspace(0.0, 1.0, 32, dtype=np.float64)
    for grid, bb in ((True, "auto"), (True, True), (False, "auto")):
        sl = rtt.NurbsSurfaceLayer(
            ku_s, kv_s, 3, 3, us_s, vs_s, grid=grid, dtype=torch.float32, block_basis=bb
        )
        cp_s = torch.randn((2, 16, 16, 3), dtype=torch.float32, requires_grad=True)
        w_s = (torch.rand((2, 16, 16), dtype=torch.float32) * 0.5 + 0.5).requires_grad_(True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            os_ = sl(cp_s, w_s)
            (os_ * 100.0).square().mean().backward()
        assert torch.isfinite(os_).all()
        assert cp_s.grad is not None and torch.isfinite(cp_s.grad).all()
        assert w_s.grad is not None and torch.isfinite(w_s.grad).all()

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
        for m_ctrl, bb in ((16, "auto"), (160, True), (280, "auto")):
            kv = rt.generate_uniform_knots(deg, m_ctrl)
            layer_m = rtt.NurbsCurveLayer(
                kv, deg, u_200, deriv_order=2, dtype=torch.float32, device=dev, block_basis=bb
            )
            for seed in range(5):
                torch.manual_seed(seed)
                cp0 = torch.randn((4, m_ctrl, 3), device=dev, dtype=torch.float32)
                w0 = torch.rand((4, m_ctrl), device=dev, dtype=torch.float32) * 0.5 + 0.5
                cp_in = cp0.clone().requires_grad_(True)
                w_in = w0.clone().requires_grad_(True)
                with torch.amp.autocast("mps", dtype=torch.float16):
                    out_in = layer_m(cp_in, w_in)
                    out_in.square().mean().backward()
                cp_ref = cp0.clone().requires_grad_(True)
                w_ref = w0.clone().requires_grad_(True)
                out_ref = layer_m(cp_ref, w_ref)
                out_ref.square().mean().backward()
                assert torch.isfinite(out_in).all()
                assert cp_in.grad is not None and torch.isfinite(cp_in.grad).all()
                assert w_in.grad is not None and torch.isfinite(w_in.grad).all()
                assert cp_ref.grad is not None and w_ref.grad is not None
                torch.testing.assert_close(cp_in.grad, cp_ref.grad, atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(w_in.grad, w_ref.grad, atol=1e-4, rtol=1e-4)

        for grid, bb in ((True, "auto"), (True, True), (False, "auto")):
            sl_m = rtt.NurbsSurfaceLayer(
                ku_s, kv_s, 3, 3, us_s, vs_s, grid=grid, dtype=torch.float32, device=dev, block_basis=bb
            )
            torch.manual_seed(2)
            cp_sm = torch.randn((2, 16, 16, 3), device=dev, dtype=torch.float32, requires_grad=True)
            w_sm = (torch.rand((2, 16, 16), device=dev, dtype=torch.float32) * 0.5 + 0.5).requires_grad_(True)
            with torch.amp.autocast("mps", dtype=torch.float16):
                o_sm = sl_m(cp_sm, w_sm)
                (o_sm * 200.0).square().mean().backward()
            assert torch.isfinite(o_sm).all()
            assert cp_sm.grad is not None and torch.isfinite(cp_sm.grad).all()
            assert w_sm.grad is not None and torch.isfinite(w_sm.grad).all()


def test_torch_block_basis_option_dtype_auto_dispatch_and_chunked_bmm_backward() -> None:
    rng = np.random.default_rng(145)
    deg = 3
    m_ctrl = 200
    kv = rt.generate_uniform_knots(deg, m_ctrl)
    u = np.linspace(0.0, 1.0, 512, dtype=np.float64)

    l_f32_auto = rtt.NurbsCurveLayer(kv, deg, u, deriv_order=2, dtype=torch.float32)
    l_f64_auto = rtt.NurbsCurveLayer(kv, deg, u, deriv_order=2, dtype=torch.float64)
    l_f32_blk = rtt.NurbsCurveLayer(kv, deg, u, deriv_order=2, dtype=torch.float32, block_basis=True)
    l_f64_dns = rtt.NurbsCurveLayer(kv, deg, u, deriv_order=2, dtype=torch.float64, block_basis=False)

    assert l_f32_auto.dense_basis is not None and l_f32_auto.block_basis is None
    assert l_f64_auto.dense_basis is None and l_f64_auto.block_basis is not None
    assert l_f32_blk.dense_basis is None and l_f32_blk.block_basis is not None
    assert l_f64_dns.dense_basis is not None and l_f64_dns.block_basis is None

    l_switched = rtt.NurbsCurveLayer(kv, deg, u, deriv_order=2, dtype=torch.float64).float()
    assert l_switched.dense_basis is not None and l_switched.block_basis is None
    assert l_switched.state_dict() == {}
    l_back = l_switched.double()
    assert l_back.dense_basis is None and l_back.block_basis is not None
    assert l_back.state_dict() == {}

    cp64 = torch.tensor(rng.standard_normal((2, m_ctrl, 3)), dtype=torch.float64, requires_grad=True)
    cp64_b = cp64.detach().clone().requires_grad_(True)
    o_blk = l_f64_auto(cp64)
    o_dns = l_f64_dns(cp64_b)
    torch.testing.assert_close(o_blk, o_dns, atol=1e-12, rtol=1e-12)
    o_blk.square().mean().backward()
    o_dns.square().mean().backward()
    assert cp64.grad is not None and cp64_b.grad is not None
    torch.testing.assert_close(cp64.grad, cp64_b.grad, atol=1e-12, rtol=1e-12)

    bad_modes: list[object] = ["invalid", 1, 0]
    for bad in bad_modes:
        with pytest.raises(ValueError, match="block_basis"):
            rtt.NurbsCurveLayer(kv, deg, u, block_basis=bad)
    kv_v = rt.generate_uniform_knots(2, 6)
    vs = np.linspace(0.0, 1.0, 8, dtype=np.float64)
    sl_f32 = rtt.NurbsSurfaceLayer(kv, kv_v, deg, 2, u, vs, grid=True, dtype=torch.float32)
    sl_f32_blk = rtt.NurbsSurfaceLayer(
        kv, kv_v, deg, 2, u, vs, grid=True, dtype=torch.float32, block_basis=True
    )
    assert sl_f32.u_dense is not None and sl_f32.u_block_basis is None
    assert sl_f32_blk.u_dense is None and sl_f32_blk.u_block_basis is not None
    sl_f32_to_64 = sl_f32.double()
    assert sl_f32_to_64.u_dense is None and sl_f32_to_64.u_block_basis is not None
    for bad in bad_modes:
        with pytest.raises(ValueError, match="block_basis"):
            rtt.NurbsSurfaceLayer(kv, kv_v, deg, 2, u, vs, block_basis=bad)

    from rtgeomdl.torch import _kernels as rtt_kernels

    orig_host_target = rtt_kernels._BMM_BWD_CHUNK_TARGET_BYTES_HOST
    for host_target in (orig_host_target, 1024 * 1024):
        rtt_kernels._BMM_BWD_CHUNK_TARGET_BYTES_HOST = host_target
        try:
            for m_samples in (256, 263):
                u_sep = rng.permutation(np.linspace(0.0, 1.0, m_samples, dtype=np.float64))
                l_chunk_bmm = rtt.NurbsCurveLayer(kv, deg, u_sep, deriv_order=2, dtype=torch.float64, block_basis=True)
                l_chunk_dns = rtt.NurbsCurveLayer(kv, deg, u_sep, deriv_order=2, dtype=torch.float64, block_basis=False)
                for shape in ((64, m_ctrl, 6), (8, 8, m_ctrl, 6)):
                    p1 = torch.tensor(rng.standard_normal(shape), dtype=torch.float64, requires_grad=True)
                    p2 = p1.detach().clone().requires_grad_(True)
                    y1 = l_chunk_bmm(p1)
                    y2 = l_chunk_dns(p2)
                    loss1 = (
                        y1[..., 0, :].square().mean()
                        + 0.1 * y1[..., 1, :].square().mean()
                        + 0.01 * y1[..., 2, :].square().mean()
                    )
                    loss2 = (
                        y2[..., 0, :].square().mean()
                        + 0.1 * y2[..., 1, :].square().mean()
                        + 0.01 * y2[..., 2, :].square().mean()
                    )
                    loss1.backward()
                    loss2.backward()
                    assert p1.grad is not None and p2.grad is not None
                    torch.testing.assert_close(p1.grad, p2.grad, atol=1e-11, rtol=1e-11)
        finally:
            rtt_kernels._BMM_BWD_CHUNK_TARGET_BYTES_HOST = orig_host_target

    a_plain = torch.randn((8, 6), dtype=torch.float32)
    b_plain = torch.randn((6, 4), dtype=torch.float32, requires_grad=True)
    y_plain = rtt_kernels._mm_no_autocast(a_plain, b_plain)
    assert y_plain.grad_fn is not None and "MmBackward" in type(y_plain.grad_fn).__name__
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y_amp = rtt_kernels._mm_no_autocast(a_plain, b_plain)
        assert y_amp.grad_fn is not None and "_NoAutocastMm" in type(y_amp.grad_fn).__name__


def test_torch_tier2_batch_weight_shape_empty_and_order_validation():
    deg, n_ctrl, dim = 3, 6, 3
    knots = rt.generate_uniform_knots(deg, n_ctrl)
    u = torch.linspace(0.0, 1.0, 5, dtype=torch.float64)
    p = torch.ones((2, n_ctrl, dim), dtype=torch.float64)

    with pytest.raises(rt.NurbsError):
        rtt.eval_curve(u, p, knots, deg, weights=torch.ones((2, 1), dtype=torch.float64))
    with pytest.raises(rt.NurbsError):
        rtt.eval_curve_ders(u, p, knots, deg, 1, weights=torch.ones((2, 1), dtype=torch.float64))
    torch.testing.assert_close(rtt.eval_curve(u[None], p, knots, deg), p[:, :5])
    with pytest.raises(ValueError, match="broadcast"):
        rtt.eval_curve(u.expand(3, -1), p, knots, deg)
    with pytest.raises(ValueError, match="expected 1D u"):
        rtt.eval_curve(u[0], p, knots, deg)

    pu, pv, nu, nv = 2, 2, 4, 5
    ku = rt.generate_uniform_knots(pu, nu)
    kv = rt.generate_uniform_knots(pv, nv)
    sp = torch.ones((2, nu, nv, dim), dtype=torch.float64)
    for bad_sw in ((2, 1, nv), (2, nu, 1), (2, 1, 1)):
        with pytest.raises(rt.NurbsError):
            rtt.eval_surface(u, u, sp, ku, kv, pu, pv, weights=torch.ones(bad_sw, dtype=torch.float64))
        with pytest.raises(rt.NurbsError):
            rtt.eval_surface_grid(
                u, u, sp, ku, kv, pu, pv, weights=torch.ones(bad_sw, dtype=torch.float64)
            )
    with pytest.raises(ValueError, match="expected 1D u"):
        rtt.eval_surface(torch.tensor([[0.5]], dtype=torch.float64), u, sp, ku, kv, pu, pv)

    with pytest.raises(rt.NurbsError):
        rtt.eval_curve(
            u,
            torch.empty((0, 1, n_ctrl, dim), dtype=torch.float64),
            knots,
            deg,
            weights=torch.full((1, 2, n_ctrl), -1.0, dtype=torch.float64),
        )
    with pytest.raises(rt.NurbsError):
        rtt.eval_curve(
            u,
            torch.full((1, 2, n_ctrl, dim), float("nan"), dtype=torch.float64),
            knots,
            deg,
            weights=torch.empty((0, 1, n_ctrl), dtype=torch.float64),
        )
    with pytest.raises(rt.NurbsError):
        rtt.eval_surface(
            u,
            u,
            torch.empty((0, 1, nu, nv, dim), dtype=torch.float64),
            ku,
            kv,
            pu,
            pv,
            weights=torch.full((1, 2, nu, nv), -1.0, dtype=torch.float64),
        )
    with pytest.raises(rt.NurbsError):
        rtt.eval_curve_ders(u, torch.empty((0, n_ctrl, dim), dtype=torch.float64), knots, deg, order=1025)

    kc4 = rt.generate_uniform_knots(3, 4)
    u1024 = torch.tensor([0.5], dtype=torch.float64, requires_grad=True)
    p1024 = torch.ones((1, 4, 3), dtype=torch.float64, requires_grad=True)
    o1024 = rtt.eval_curve_ders(u1024, p1024, kc4, 3, order=1024)
    assert o1024.shape == (1, 1, 1025, 3)
    o1024.sum().backward()
    assert u1024.grad is not None and p1024.grad is not None


def test_torch_batched_project_curve_and_surface_parity_gradcheck_and_empty() -> None:
    rng = np.random.default_rng(146)
    deg, n_ctrl, dim = 3, 6, 3
    knots = rt.generate_uniform_knots(deg, n_ctrl)
    base_cp = np.stack(
        [
            np.linspace(0.0, 2.0, n_ctrl),
            np.sin(np.linspace(0.0, np.pi, n_ctrl)),
            0.3 * np.cos(np.linspace(0.0, np.pi, n_ctrl)),
        ],
        axis=-1,
    )
    cp_b_np = base_cp[None, :, :] + 0.08 * rng.standard_normal((3, n_ctrl, dim))
    w_b_np = np.exp(rng.uniform(-0.3, 0.3, (3, n_ctrl)))
    t_b_np = np.stack(
        [
            np.linspace(0.2, 1.8, 4),
            np.full(4, 0.9),
            np.full(4, 0.5),
        ],
        axis=-1,
    )[None, :, :] + 0.05 * rng.standard_normal((3, 4, dim))
    init_u_b = np.broadcast_to(np.linspace(0.15, 0.85, 4), (3, 4)).copy()

    t_shared_g = torch.tensor(t_b_np, dtype=torch.float64, requires_grad=True)
    p_shared_g = torch.tensor(cp_b_np[0], dtype=torch.float64, requires_grad=True)
    w_shared_g = torch.tensor(w_b_np[0], dtype=torch.float64, requires_grad=True)
    d_sg = rtt.project_curve_distance(
        t_shared_g, p_shared_g, knots, deg, weights=w_shared_g, squared=True, init_u=init_u_b
    )
    assert d_sg.shape == (3, 4)
    d_sg.sum().backward()
    for b in range(3):
        tb = torch.tensor(t_b_np[b], dtype=torch.float64, requires_grad=True)
        pb = torch.tensor(cp_b_np[0], dtype=torch.float64, requires_grad=True)
        wb = torch.tensor(w_b_np[0], dtype=torch.float64, requires_grad=True)
        db = rtt.project_curve_distance(
            tb, pb, knots, deg, weights=wb, squared=True, init_u=init_u_b[b]
        )
        torch.testing.assert_close(d_sg[b], db, atol=1e-13, rtol=1e-13)
        db.sum().backward()
        assert t_shared_g.grad is not None and tb.grad is not None
        torch.testing.assert_close(t_shared_g.grad[b], tb.grad, atol=1e-12, rtol=1e-12)

    t_bc = torch.tensor(t_b_np[:2, None, :, :], dtype=torch.float64, requires_grad=True)
    p_bc = torch.tensor(cp_b_np[None, :2, :, :], dtype=torch.float64, requires_grad=True)
    w_bc = torch.tensor(w_b_np[None, :2, :], dtype=torch.float64, requires_grad=True)
    init_bc = torch.tensor(init_u_b[:2, None, :], dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda t_, p_, w_: rtt.project_curve_distance(
            t_, p_, knots, deg, weights=w_, squared=True, init_u=init_bc
        ),
        (t_bc, p_bc, w_bc),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    assert torch.autograd.gradcheck(
        lambda t_, p_, w_: rtt.project_curve(
            t_, p_, knots, deg, weights=w_, squared_dist=False, init_u=init_bc
        ),
        (t_bc, p_bc, w_bc),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    u_c, pts_c, dist_c = rtt.project_curve(t_bc, p_bc, knots, deg, weights=w_bc, squared_dist=True)
    assert u_c.shape == (2, 2, 4) and pts_c.shape == (2, 2, 4, dim) and dist_c.shape == (2, 2, 4)
    dist_c.sum().backward()
    assert t_bc.grad is not None and p_bc.grad is not None and w_bc.grad is not None

    pu, pv, nu, nv = 2, 2, 4, 4
    ku = rt.generate_uniform_knots(pu, nu)
    kv = rt.generate_uniform_knots(pv, nv)
    gx, gy = np.meshgrid(np.linspace(0.0, 2.0, nu), np.linspace(0.0, 2.0, nv), indexing="ij")
    gz = 0.25 * np.sin(gx) * np.cos(gy)
    sbase = np.stack([gx, gy, gz], axis=-1)
    scp_b_np = sbase[None, :, :, :] + 0.05 * rng.standard_normal((2, nu, nv, 3))
    sw_b_np = np.exp(rng.uniform(-0.2, 0.2, (2, nu, nv)))
    st_b_np = np.array(
        [[[0.6, 0.7, 0.8], [1.3, 1.1, 0.7]], [[0.5, 1.4, 0.9], [1.4, 0.6, 0.8]]], dtype=np.float64
    )

    st_sg = torch.tensor(st_b_np, dtype=torch.float64, requires_grad=True)
    sp_sg = torch.tensor(scp_b_np[0], dtype=torch.float64, requires_grad=True)
    sw_sg = torch.tensor(sw_b_np[0], dtype=torch.float64, requires_grad=True)
    sd_sg = rtt.project_surface_distance(st_sg, sp_sg, ku, kv, pu, pv, weights=sw_sg, squared=True)
    assert sd_sg.shape == (2, 2)
    sd_sg.sum().backward()
    for b in range(2):
        stb = torch.tensor(st_b_np[b], dtype=torch.float64, requires_grad=True)
        spb = torch.tensor(scp_b_np[0], dtype=torch.float64, requires_grad=True)
        swb = torch.tensor(sw_b_np[0], dtype=torch.float64, requires_grad=True)
        sdb = rtt.project_surface_distance(stb, spb, ku, kv, pu, pv, weights=swb, squared=True)
        torch.testing.assert_close(sd_sg[b], sdb, atol=1e-13, rtol=1e-13)
        sdb.sum().backward()
        assert st_sg.grad is not None and stb.grad is not None
        torch.testing.assert_close(st_sg.grad[b], stb.grad, atol=1e-12, rtol=1e-12)

    st_bc = torch.tensor(st_b_np[:, None, :, :], dtype=torch.float64, requires_grad=True)
    sp_bc = torch.tensor(scp_b_np[None, :, :, :, :], dtype=torch.float64, requires_grad=True)
    sw_bc = torch.tensor(sw_b_np[None, :, :, :], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t_, p_, w_: rtt.project_surface_distance(
            t_, p_, ku, kv, pu, pv, weights=w_, squared=True
        ),
        (st_bc, sp_bc, sw_bc),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    assert torch.autograd.gradcheck(
        lambda t_, p_, w_: rtt.project_surface(
            t_, p_, ku, kv, pu, pv, weights=w_, squared_dist=False
        ),
        (st_bc, sp_bc, sw_bc),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    for b_shape in ((0,), (2, 0)):
        t0 = torch.empty((*b_shape, 4, dim), dtype=torch.float64, requires_grad=True)
        p1 = torch.tensor(cp_b_np[0], dtype=torch.float64, requires_grad=True)
        w1 = torch.tensor(w_b_np[0], dtype=torch.float64, requires_grad=True)
        d0 = rtt.project_curve_distance(t0, p1, knots, deg, weights=w1)
        assert d0.shape == (*b_shape, 4)
        d0.sum().backward()
        assert t0.grad is not None and t0.grad.shape == t0.shape
        assert p1.grad is not None and torch.all(p1.grad == 0.0)
        assert w1.grad is not None and torch.all(w1.grad == 0.0)

        st0 = torch.empty((*b_shape, 2, 3), dtype=torch.float64, requires_grad=True)
        sp1 = torch.tensor(scp_b_np[0], dtype=torch.float64, requires_grad=True)
        sw1 = torch.tensor(sw_b_np[0], dtype=torch.float64, requires_grad=True)
        su0, sv0, spts0, sd0 = rtt.project_surface(st0, sp1, ku, kv, pu, pv, weights=sw1)
        assert su0.shape == (*b_shape, 2) and sv0.shape == (*b_shape, 2)
        assert spts0.shape == (*b_shape, 2, 3) and sd0.shape == (*b_shape, 2)
        (su0.sum() + sd0.sum()).backward()
        assert st0.grad is not None and sp1.grad is not None and sw1.grad is not None
        assert torch.all(sp1.grad == 0.0) and torch.all(sw1.grad == 0.0)

    tm0 = torch.empty((2, 0, dim), dtype=torch.float64, requires_grad=True)
    pm0 = torch.tensor(cp_b_np[:2], dtype=torch.float64, requires_grad=True)
    wm0 = torch.tensor(w_b_np[:2], dtype=torch.float64, requires_grad=True)
    dm0 = rtt.project_curve_distance(tm0, pm0, knots, deg, weights=wm0)
    assert dm0.shape == (2, 0)
    dm0.sum().backward()
    assert tm0.grad is not None and pm0.grad is not None and wm0.grad is not None
    assert torch.all(pm0.grad == 0.0) and torch.all(wm0.grad == 0.0)

    with pytest.raises(rt.NurbsError):
        rtt.project_curve_distance(
            torch.empty((0, 4, dim), dtype=torch.float64),
            torch.full((1, n_ctrl, dim), float("nan"), dtype=torch.float64),
            knots,
            deg,
        )
    with pytest.raises(rt.NurbsError):
        rtt.project_curve_distance(
            torch.empty((0, 4, dim), dtype=torch.float64),
            torch.ones((1, n_ctrl, dim), dtype=torch.float64),
            knots,
            deg,
            weights=torch.full((1, n_ctrl), -1.0, dtype=torch.float64),
        )
    with pytest.raises(rt.NurbsError):
        rtt.project_curve_distance(
            torch.full((1, 4, dim), float("nan"), dtype=torch.float64),
            torch.empty((0, n_ctrl, dim), dtype=torch.float64),
            knots,
            deg,
        )
    with pytest.raises(rt.NurbsError):
        rtt.project_curve_distance(
            torch.empty((0, 4, dim), dtype=torch.float64),
            torch.ones((1, n_ctrl, dim), dtype=torch.float64),
            knots,
            deg,
            init_u=np.array([[float("nan"), 0.2, 0.5, 0.8]]),
        )
    with pytest.raises(rt.DomainError):
        rtt.project_curve_distance(
            torch.empty((0, 4, dim), dtype=torch.float64),
            torch.ones((1, n_ctrl, dim), dtype=torch.float64),
            knots,
            deg,
            max_iter=0,
        )
    with pytest.raises(rt.NurbsError):
        rtt.project_curve_distance(
            torch.zeros((2, 4, dim), dtype=torch.float64),
            torch.ones((2, n_ctrl, dim), dtype=torch.float64),
            knots,
            deg,
            weights=torch.ones((2, 1), dtype=torch.float64),
        )
    with pytest.raises(ValueError):
        rtt.project_curve_distance(
            torch.zeros((2, 4, 2), dtype=torch.float64),
            torch.ones((2, n_ctrl, 3), dtype=torch.float64),
            knots,
            deg,
        )
    with pytest.raises(rt.NurbsError):
        rtt.project_surface_distance(
            torch.empty((0, 2, 3), dtype=torch.float64),
            torch.ones((1, nu, nv, 3), dtype=torch.float64),
            ku,
            kv,
            pu,
            pv,
            weights=torch.full((1, nu, nv), -1.0, dtype=torch.float64),
        )

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
        tm = torch.tensor(t_b_np[:2], dtype=torch.float32, device=dev, requires_grad=True)
        pm = torch.tensor(cp_b_np[:2], dtype=torch.float32, device=dev, requires_grad=True)
        wm = torch.tensor(w_b_np[:2], dtype=torch.float32, device=dev, requires_grad=True)
        dm = rtt.project_curve_distance(tm, pm, knots, deg, weights=wm, squared=True)
        assert dm.device.type == "mps" and dm.dtype == torch.float32 and dm.shape == (2, 4)
        dm.sum().backward()
        assert tm.grad is not None and pm.grad is not None and wm.grad is not None
        assert tm.grad.device.type == "mps" and torch.isfinite(tm.grad).all()
        stm = torch.tensor(st_b_np, dtype=torch.float32, device=dev, requires_grad=True)
        spm = torch.tensor(scp_b_np, dtype=torch.float32, device=dev, requires_grad=True)
        sdm = rtt.project_surface_distance(stm, spm, ku, kv, pu, pv, squared=True)
        assert sdm.device.type == "mps" and sdm.shape == (2, 2)
        sdm.sum().backward()
        assert stm.grad is not None and spm.grad is not None and torch.isfinite(spm.grad).all()

    t1 = torch.tensor([[0.5, 0.5, 0.5]], dtype=torch.float64)
    p1_1d = torch.tensor(cp_b_np[0], dtype=torch.float64)
    for bad_u0 in (0.5, np.array(0.5), torch.tensor(0.5, dtype=torch.float64)):
        with pytest.raises(ValueError, match="ndim >= 1"):
            rtt.project_curve_distance(t1, p1_1d, knots, deg, init_u=bad_u0)
        with pytest.raises(ValueError, match="ndim >= 1"):
            rtt.project_curve(t1, p1_1d, knots, deg, init_u=bad_u0)


def test_torch_hodograph_matrix_parity_and_devices() -> None:
    deg = 5
    n_ctrl = 14
    knots = np.pad(np.linspace(0.0, 2.0, n_ctrl - deg + 1), deg, "edge")
    params = np.linspace(0.0, 2.0, 41)
    rng = np.random.default_rng(1481)
    cp_np = rng.standard_normal((3, n_ctrl, 7))
    cp_t = torch.tensor(cp_np, dtype=torch.float64, requires_grad=True)

    layer = rtt.NurbsCurveLayer(knots, deg, params, deriv_order=3, dtype=torch.float64)
    ders_layer = layer(cp_t)

    for order in (1, 2, 3):
        dk = rtt.hodograph_matrix(knots, deg, order)
        dk_from_tensor = rtt.hodograph_matrix(torch.tensor(knots, dtype=torch.float64), deg, order)
        dk_csr = rtt.hodograph_matrix_torch_csr(knots, deg, order)
        assert dk.dtype == torch.float64 and dk.shape == (n_ctrl - order, n_ctrl)
        torch.testing.assert_close(dk, dk_from_tensor, atol=0.0, rtol=0.0)
        torch.testing.assert_close(dk_csr.to_dense(), dk, atol=0.0, rtol=0.0)

        pk = torch.matmul(dk, cp_t)
        layer_k = rtt.NurbsCurveLayer(
            knots[order : len(knots) - order], deg - order, params, deriv_order=0, dtype=torch.float64
        )
        eval_k = layer_k(pk)
        torch.testing.assert_close(eval_k, ders_layer[..., order, :], atol=1e-10, rtol=1e-11)

    with pytest.raises(TypeError):
        rtt.hodograph_matrix(knots, deg, 1, dtype=torch.int64)
    with pytest.raises(TypeError):
        rtt.hodograph_matrix(torch.tensor([True, False, True, True]), 1, 1)
    with pytest.raises(TypeError):
        rtt.hodograph_matrix_torch_csr(knots, deg, 1, dtype=torch.float16)
    with pytest.raises(TypeError):
        rtt.hodograph_matrix_torch_csr(knots, deg, 1, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="meta"):
        rtt.hodograph_matrix(knots, deg, 1, device="meta")
    if hasattr(torch, "float8_e4m3fn"):
        with pytest.raises(TypeError):
            rtt.hodograph_matrix(knots, deg, 1, dtype=torch.float8_e4m3fn)

    kv_bf16 = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.bfloat16)
    torch.testing.assert_close(
        rtt.hodograph_matrix(kv_bf16, 1, 1),
        torch.tensor([[-1.0, 1.0]], dtype=torch.float64),
        atol=0, rtol=0,
    )
    torch.testing.assert_close(
        rtt.hodograph_matrix_torch_csr(kv_bf16, 1, 1).to_dense(),
        torch.tensor([[-1.0, 1.0]], dtype=torch.float64),
        atol=0, rtol=0,
    )
    with pytest.raises(TypeError):
        rt.NurbsCurve(1, [[torch.tensor(True), torch.tensor(False)], [torch.tensor(False), torch.tensor(True)]], [0.0, 0.0, 1.0, 1.0])
    with pytest.raises(TypeError):
        rt.NurbsCurve(1, [[torch.tensor([[[1.0]]]), 0.0], [2.0, 3.0]], [0.0, 0.0, 1.0, 1.0])

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dm = rtt.hodograph_matrix(knots, deg, 2, device="mps")
        assert dm.device.type == "mps" and dm.dtype == torch.float32
        dm_bf = rtt.hodograph_matrix(kv_bf16.to("mps"), 1, 1, device="mps")
        assert dm_bf.device.type == "mps" and dm_bf.dtype == torch.float32
        with pytest.raises(TypeError, match="MPS"):
            rtt.hodograph_matrix(knots, deg, 2, dtype=torch.float64, device="mps")
        with pytest.raises(NotImplementedError, match="MPS"):
            rtt.hodograph_matrix_torch_csr(knots, deg, 2, dtype=torch.float32, device="mps")


def test_triton_csr_transpose_builder_invariants() -> None:
    from rtgeomdl.torch import _triton_kernels as tk

    rng = np.random.default_rng(147)
    for deg, n_ctrl, order, n_samp, permute, holes in (
        (3, 12, 2, 1021, True, False),
        (5, 32, 3, 257, False, False),
        (2, 20, 0, 15, True, True),
        (4, 10, 1, 0, False, False),
    ):
        kv = rt.generate_uniform_knots(deg, n_ctrl)
        if n_samp == 0:
            u = np.empty(0, dtype=np.float64)
        elif holes:
            u = np.linspace(0.0, 0.08, n_samp, dtype=np.float64)
        else:
            u = np.linspace(0.0, 1.0, n_samp, dtype=np.float64)
        if permute and n_samp > 1:
            u = rng.permutation(u)
        layer = rtt.NurbsCurveLayer(kv, deg, u, deriv_order=order, dtype=torch.float64, device="cpu")
        col_i32, row_ptr, sample_idx, cp_basis = tk._build_triton_csr_np(
            layer._col_indices_np, layer._basis_vals_f64, n_ctrl
        )
        assert col_i32.shape == (n_samp, deg + 1) and col_i32.dtype == np.int32
        assert row_ptr.shape == (n_ctrl + 1,) and row_ptr[0] == 0 and row_ptr[-1] == n_samp * (deg + 1)
        assert np.all(np.diff(row_ptr) >= 0)
        assert sample_idx.shape == (n_samp * (deg + 1),)
        assert cp_basis.shape == (n_samp * (deg + 1), order + 1)
        if n_samp > 0:
            g = rng.standard_normal((n_samp, order + 1, 3))
            ref = np.zeros((n_ctrl, 3), dtype=np.float64)
            for s in range(n_samp):
                for j in range(deg + 1):
                    c = int(col_i32[s, j])
                    for k in range(order + 1):
                        ref[c] += layer._basis_vals_f64[s, k, j] * g[s, k]
            got = np.zeros((n_ctrl, 3), dtype=np.float64)
            for m in range(n_ctrl):
                for idx in range(int(row_ptr[m]), int(row_ptr[m + 1])):
                    n = int(sample_idx[idx])
                    for k in range(order + 1):
                        got[m] += cp_basis[idx, k] * g[n, k]
            np.testing.assert_allclose(got, ref, atol=1e-12, rtol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.cuda_graph
def test_torch_triton_curve_layer_parity_autograd_compile_and_cudagraph() -> None:
    from rtgeomdl.torch import _triton_kernels as tk

    if not tk._HAS_TRITON:
        pytest.skip("Triton not available")

    rng = np.random.default_rng(1470)
    prev_enabled = tk._TRITON_ENABLED
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for deg, n_ctrl, order, n_samp, permute, holes in (
            (3, 18, 0, 128, False, False),
            (5, 64, 3, 1021, True, False),
            (5, 256, 2, 256, False, False),
            (3, 24, 2, 16, True, True),
            (3, 10, 1, 0, False, False),
        ):
            kv = rt.generate_uniform_knots(deg, n_ctrl)
            if n_samp == 0:
                u = np.empty(0, dtype=np.float64)
            elif holes:
                u = np.linspace(0.0, 0.08, n_samp, dtype=np.float64)
            else:
                u = np.linspace(0.0, 1.0, n_samp, dtype=np.float64)
            if permute and n_samp > 1:
                u = rng.permutation(u)

            for dtype in (torch.float32, torch.float64):
                rtol = 1e-5 if dtype == torch.float32 else 1e-11
                for bb in ("auto", True, False):
                    layer = rtt.NurbsCurveLayer(
                        kv, deg, u, deriv_order=order, dtype=dtype, device="cuda", block_basis=bb
                    )
                    for shape in ((n_ctrl, 7), (4, n_ctrl, 7), (2, 3, n_ctrl, 70), (0, n_ctrl, 7), (2, n_ctrl, 0)):
                        cp_base = torch.tensor(rng.standard_normal(shape), device="cuda", dtype=dtype)
                        cp_t = cp_base.clone().requires_grad_(True)
                        cp_p = cp_base.clone().requires_grad_(True)
                        tk._TRITON_ENABLED = True
                        yt = layer(cp_t)
                        tk._TRITON_ENABLED = False
                        yp = layer(cp_p)
                        if yp.numel():
                            sample_axis = -2 if order == 0 else -3
                            y_scale = yp.detach().abs().amax(dim=sample_axis, keepdim=True).clamp_min(1)
                            torch.testing.assert_close(yt / y_scale, yp / y_scale, atol=rtol, rtol=rtol)
                        else:
                            torch.testing.assert_close(yt, yp, atol=0, rtol=0)
                        go = torch.tensor(rng.standard_normal(tuple(yt.shape)), device="cuda", dtype=dtype)
                        tk._TRITON_ENABLED = True
                        gt, = torch.autograd.grad(yt, cp_t, go)
                        tk._TRITON_ENABLED = False
                        gp, = torch.autograd.grad(yp, cp_p, go)
                        if yp.numel():
                            g_scale = gp.abs().amax(dim=-2, keepdim=True).clamp_min(1)
                            torch.testing.assert_close(gt / g_scale, gp / g_scale, atol=rtol, rtol=rtol)
                        else:
                            torch.testing.assert_close(gt, gp, atol=0, rtol=0)

        kv = rt.generate_uniform_knots(5, 20)
        u_uns = rng.permutation(np.linspace(0.0, 1.0, 29, dtype=np.float64))
        layer64 = rtt.NurbsCurveLayer(kv, 5, u_uns, deriv_order=3, dtype=torch.float64, device="cuda")
        layer64_o2 = rtt.NurbsCurveLayer(kv, 5, u_uns, deriv_order=2, dtype=torch.float64, device="cuda")
        cp_gc = torch.randn((3, 20, 4), device="cuda", dtype=torch.float64, requires_grad=True)
        w_gc = (torch.rand((3, 20), device="cuda", dtype=torch.float64) + 0.5).requires_grad_(True)
        tk._TRITON_ENABLED = True
        # A parity comparison can pass if both calls fall back. Profile
        # the warmed nonempty CUDA launch in each direction.
        warm = layer64(cp_gc)
        torch.autograd.grad(warm, cp_gc, torch.ones_like(warm))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
            out = layer64(cp_gc)
            torch.autograd.grad(out, cp_gc, torch.ones_like(out))
            torch.cuda.synchronize()
        launched = [event.name for event in profile.events()
                    if event.device_type == torch.autograd.DeviceType.CUDA]
        for direction in ("fwd", "bwd"):
            assert any(f"_triton_curve_{direction}_kernel" in name for name in launched), launched

        assert torch.autograd.gradcheck(lambda x: layer64(x), (cp_gc,))
        assert torch.autograd.gradgradcheck(lambda x: layer64_o2(x), (cp_gc,))
        assert torch.autograd.gradgradcheck(lambda x: layer64(x), (cp_gc,), rtol=1e-4, atol=1e-3)
        assert torch.autograd.gradcheck(lambda x, w: layer64_o2(x, w), (cp_gc, w_gc), rtol=1e-4, atol=1e-4)
        assert torch.autograd.gradcheck(lambda x, w: layer64(x, w), (cp_gc, w_gc), rtol=1e-4, atol=1e-2)

        go_hvp = torch.randn((3, 29, 4, 4), device="cuda", dtype=torch.float64, requires_grad=True)
        v_hvp = torch.randn_like(cp_gc)
        tk._TRITON_ENABLED = True
        g1_t, = torch.autograd.grad(layer64(cp_gc), cp_gc, go_hvp, create_graph=True)
        hvp_t, = torch.autograd.grad((g1_t * v_hvp).sum(), go_hvp)
        tk._TRITON_ENABLED = False
        g1_p, = torch.autograd.grad(layer64(cp_gc), cp_gc, go_hvp, create_graph=True)
        hvp_p, = torch.autograd.grad((g1_p * v_hvp).sum(), go_hvp)
        h_scale = max(1.0, float(hvp_p.abs().max()))
        torch.testing.assert_close(hvp_t, hvp_p, atol=1e-11 * h_scale, rtol=1e-11)

        tk._TRITON_ENABLED = True
        prev_det = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            cp_det = cp_gc.detach().clone().requires_grad_(True)
            yd1 = layer64(cp_det)
            gd1, = torch.autograd.grad(yd1, cp_det, go_hvp.detach())
            yd2 = layer64(cp_det)
            gd2, = torch.autograd.grad(yd2, cp_det, go_hvp.detach())
            assert torch.equal(yd1, yd2)
            assert torch.equal(gd1, gd2)
        finally:
            torch.use_deterministic_algorithms(prev_det)

        yv = torch.func.vmap(lambda x: layer64(x))(cp_gc.detach())
        torch.testing.assert_close(yv, layer64(cp_gc.detach()), atol=1e-11 * h_scale, rtol=1e-11)

        cp_strided = torch.randn((4, 7, 20), device="cuda", dtype=torch.float64).transpose(1, 2).requires_grad_(True)
        cp_bcast = torch.randn((1, 20, 7), device="cuda", dtype=torch.float64).expand(4, 20, 7).clone().requires_grad_(True)
        for cp_in in (cp_strided, cp_bcast):
            cp_ref = cp_in.detach().clone().requires_grad_(True)
            tk._TRITON_ENABLED = True
            y_t = layer64(cp_in)
            l_t = y_t[..., 0, :].square().sum() + 0.1 * y_t[..., 2, :].square().sum()
            g_t, = torch.autograd.grad(l_t, cp_in)
            tk._TRITON_ENABLED = False
            y_p = layer64(cp_ref)
            l_p = y_p[..., 0, :].square().sum() + 0.1 * y_p[..., 2, :].square().sum()
            g_p, = torch.autograd.grad(l_p, cp_ref)
            torch.testing.assert_close(y_t, y_p, atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(g_t, g_p, atol=1e-11, rtol=1e-11)

        tk._TRITON_ENABLED = True
        layer32 = rtt.NurbsCurveLayer(kv, 5, u_uns, deriv_order=3, dtype=torch.float32, device="cuda")
        cp_cg_e = torch.randn((8, 20, 7), device="cuda", dtype=torch.float32, requires_grad=True)
        go_cg = torch.randn((8, 29, 4, 7), device="cuda", dtype=torch.float32)
        y_tmp = layer32(cp_cg_e)
        g_eager = torch.autograd.grad(y_tmp, cp_cg_e, go_cg)[0].detach()
        y_eager = y_tmp.detach()
        del y_tmp
        cp_cg = cp_cg_e.detach().clone().requires_grad_(True)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                yy = layer32(cp_cg)
                torch.autograd.grad(yy, cp_cg, go_cg)
                del yy
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            y_g = layer32(cp_cg)
            g_g, = torch.autograd.grad(y_g, cp_cg, go_cg)
        cg.replay()
        torch.cuda.synchronize()
        assert torch.equal(y_g, y_eager)
        assert torch.equal(g_g, g_eager)

        for amp_dt in (torch.float16, torch.bfloat16):
            cp_amp = cp_cg.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=amp_dt):
                y_amp = layer32(cp_amp)
                l_amp = y_amp[..., 0, :].square().sum() + 0.1 * y_amp[..., 1, :].square().sum()
                g_amp, = torch.autograd.grad(l_amp, cp_amp)
            cp_fp32 = cp_cg.detach().clone().requires_grad_(True)
            y_f32 = layer32(cp_fp32)
            l_f32 = y_f32[..., 0, :].square().sum() + 0.1 * y_f32[..., 1, :].square().sum()
            g_f32, = torch.autograd.grad(l_f32, cp_fp32)
            assert y_amp.dtype == torch.float32 and g_amp.dtype == torch.float32
            torch.testing.assert_close(y_amp, y_f32, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(g_amp, g_f32, atol=1e-3, rtol=1e-3)

        @torch.compile(fullgraph=True)
        def _compiled_curve(x: torch.Tensor) -> torch.Tensor:
            y = layer32(x)
            return y[..., 0, :].square().sum() + 0.1 * y[..., 2, :].square().sum()

        cp_c = cp_cg.detach().clone().requires_grad_(True)
        _compiled_curve(cp_c).backward()
        cp_e = cp_cg.detach().clone().requires_grad_(True)
        y_e = layer32(cp_e)
        (y_e[..., 0, :].square().sum() + 0.1 * y_e[..., 2, :].square().sum()).backward()
        torch.testing.assert_close(cp_c.grad, cp_e.grad, atol=1e-4, rtol=1e-4)

        layer_inf = rtt.NurbsCurveLayer(kv, 5, u_uns, deriv_order=2, dtype=torch.float32, device="cpu")
        with torch.inference_mode():
            layer_inf.to("cuda")
        cp_inf = torch.randn((2, 20, 3), device="cuda", dtype=torch.float32, requires_grad=True)
        layer_inf(cp_inf).square().sum().backward()
        assert cp_inf.grad is not None and torch.all(torch.isfinite(cp_inf.grad))
        layer_inf.cpu()
        assert len(layer_inf._triton_idx_cache) == 0 and len(layer_inf._triton_val_cache) == 0
        assert layer_inf.dense_basis is not None or layer_inf.block_basis is not None

        kv_hi = rt.generate_uniform_knots(17, 22)
        layer_hi = rtt.NurbsCurveLayer(kv_hi, 17, np.linspace(0.0, 1.0, 16), deriv_order=1, dtype=torch.float64, device="cuda")
        cp_hi = torch.randn((2, 22, 3), device="cuda", dtype=torch.float64, requires_grad=True)
        layer_hi(cp_hi).square().sum().backward()
        assert cp_hi.grad is not None and torch.all(torch.isfinite(cp_hi.grad))

        kv_ad = rt.generate_uniform_knots(5, 20)
        u_ad = np.linspace(0.0, 1.0, 11)
        layer_ad64 = rtt.NurbsCurveLayer(kv_ad, 5, u_ad, deriv_order=1, dtype=torch.float64, device="cuda")
        cp_ad = torch.randn((2, 20, 3), device="cuda", dtype=torch.float64, requires_grad=True)
        w_ad = (torch.rand((2, 20), device="cuda", dtype=torch.float64) + 0.5).requires_grad_(True)
        v_ad = torch.randn_like(cp_ad)
        with torch.autograd.forward_ad.dual_level():
            d_cp = torch.autograd.forward_ad.make_dual(cp_ad.detach(), v_ad)
            tk._TRITON_ENABLED = False
            _, tan_ref = torch.autograd.forward_ad.unpack_dual(layer_ad64(d_cp))
            tk._TRITON_ENABLED = True
            _, tan_got = torch.autograd.forward_ad.unpack_dual(layer_ad64(d_cp))
        assert tan_ref is not None and tan_got is not None
        torch.testing.assert_close(tan_got, tan_ref, atol=1e-11, rtol=1e-11)
        assert torch.autograd.gradcheck(
            lambda x: layer_ad64(x), (cp_ad,), check_forward_ad=True, check_backward_ad=True
        )
        assert torch.autograd.gradcheck(
            lambda x, w: layer_ad64(x, w), (cp_ad, w_ad), check_forward_ad=True, check_backward_ad=True
        )

        layer_ad32 = rtt.NurbsCurveLayer(kv_ad, 5, u_ad, deriv_order=1, dtype=torch.float32, device="cuda")
        x32 = torch.randn((4, 20, 5), device="cuda", dtype=torch.float32)
        v32 = torch.randn_like(x32)
        p_e, t_e = torch.func.jvp(lambda a: layer_ad32(a), (x32,), (v32,))
        p_c, t_c = torch.compile(fullgraph=True)(
            lambda a, b: torch.func.jvp(lambda t: layer_ad32(t), (a,), (b,))
        )(x32, v32)
        torch.testing.assert_close(p_c, p_e, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(t_c, t_e, atol=1e-4, rtol=1e-4)
        jf_e = torch.func.jacfwd(lambda a: layer_ad32(a))(x32[0])
        jf_c = torch.compile(fullgraph=True)(
            lambda a: torch.func.jacfwd(lambda t: layer_ad32(t))(a)
        )(x32[0])
        torch.testing.assert_close(jf_c, jf_e, atol=1e-4, rtol=1e-4)
        hs_e = torch.func.hessian(lambda a: layer_ad32(a).square().sum())(x32[0])
        hs_c = torch.compile(fullgraph=True)(
            lambda a: torch.func.hessian(lambda t: layer_ad32(t).square().sum())(a)
        )(x32[0])
        torch.testing.assert_close(hs_c, hs_e, atol=1e-3, rtol=1e-3)

        import warnings

        with warnings.catch_warnings(record=True) as w_rec:
            warnings.simplefilter("always")
            vm_c = torch.compile(fullgraph=True)(
                lambda a: torch.func.vmap(lambda t: layer_ad32(t))(a)
            )(x32)
            jac_v = torch.autograd.functional.jacobian(
                lambda a: layer_ad32(a), x32[0].clone().requires_grad_(True), vectorize=True
            )
            hess_v = torch.autograd.functional.hessian(
                lambda a: layer_ad32(a).square().sum(),
                x32[0].clone().requires_grad_(True),
                vectorize=True,
            )
            col_i32, basis_t, row_ptr, sample_idx, cp_basis = layer_ad32._ensure_triton_tensors(
                x32.device, torch.float32
            )
            vm_op = torch.func.vmap(
                lambda a: tk._triton_curve_fwd_op(
                    a.unsqueeze(0), col_i32, basis_t, row_ptr, sample_idx, cp_basis, 20, 2, 6
                ).squeeze(0)
            )(x32)
        bf_warns = [str(w_.message) for w_ in w_rec if "BatchedFallback" in str(w_.message)]
        assert bf_warns == []
        torch.testing.assert_close(vm_c, layer_ad32(x32), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(vm_op, layer_ad32(x32), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(jac_v, jf_e, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(hess_v, hs_e, atol=1e-3, rtol=1e-3)

        kv_big = rt.generate_uniform_knots(5, 256)
        u_big = np.linspace(0.0, 1.0, 1024)
        layer_def64 = rtt.NurbsCurveLayer(kv_big, 5, u_big, deriv_order=3, device="cuda")
        cp_big32 = torch.randn((4, 256, 7), device="cuda", dtype=torch.float32, requires_grad=True)
        exp_64_to_32 = torch._dynamo.explain(lambda x: layer_def64(x))(cp_big32)
        assert "triton_curve_fwd" in "\n".join(g.code for g in exp_64_to_32.graphs)
        layer_f32_cold = rtt.NurbsCurveLayer(
            kv_big, 5, u_big, deriv_order=3, dtype=torch.float32, device="cuda"
        )
        cp_big64 = torch.randn((4, 256, 7), device="cuda", dtype=torch.float64, requires_grad=True)
        exp_32_to_64 = torch._dynamo.explain(lambda x: layer_f32_cold(x))(cp_big64)
        assert "triton_curve_fwd" in "\n".join(g.code for g in exp_32_to_64.graphs)
        assert layer_f32_cold.dense_basis is None and layer_f32_cold.block_basis is None
        assert layer_f32_cold._triton_val_cache[(layer_f32_cold.basis_vals.device, torch.float32)][0] is layer_f32_cold.basis_vals

        layer_out64 = rtt.NurbsCurveLayer(
            kv_ad, 5, u_ad, deriv_order=1, dtype=torch.float64, out_dtype=torch.float64, device="cpu"
        )
        layer_out64.float().cuda()
        assert layer_out64.basis_vals.dtype == torch.float64
        exp_out64 = torch._dynamo.explain(lambda x: layer_out64(x))(x32)
        assert "triton_curve_fwd" in "\n".join(g.code for g in exp_out64.graphs)

        kv16 = rt.generate_uniform_knots(16, 22)
        u16 = np.linspace(0.0, 1.0, 16)
        with torch.inference_mode():
            l_inf_hi = rtt.NurbsCurveLayer(kv16, 16, u16, deriv_order=1, dtype=torch.float32, device="cuda")
        cp_inf_hi = torch.randn((2, 22, 3), device="cuda", dtype=torch.float32, requires_grad=True)
        l_inf_hi(cp_inf_hi).square().sum().backward()
        assert cp_inf_hi.grad is not None and torch.all(torch.isfinite(cp_inf_hi.grad))

        kv_m = rt.generate_uniform_knots(16, 40)
        u_m = rng.permutation(np.linspace(0.0, 1.0, 64))
        l_meta = rtt.NurbsCurveLayer(
            kv_m, 16, u_m, deriv_order=1, dtype=torch.float32, device="meta", block_basis=True
        )
        l_meta.to_empty(device="cuda")
        assert int(l_meta.col_indices.max()) < 40 and int(l_meta.col_indices.min()) >= 0
        l_fresh = rtt.NurbsCurveLayer(
            kv_m, 16, u_m, deriv_order=1, dtype=torch.float32, device="cuda", block_basis=True
        )
        cp_m = torch.randn((2, 40, 3), device="cuda", dtype=torch.float32, requires_grad=True)
        torch.testing.assert_close(l_meta(cp_m), l_fresh(cp_m), atol=1e-5, rtol=1e-5)
    finally:
        tk._TRITON_ENABLED = prev_enabled
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def test_torch_layers_inference_mode_meta_to_empty_and_forward_ad_cpu() -> None:
    rng = np.random.default_rng(1471)
    kv = rt.generate_uniform_knots(16, 24)
    u = rng.permutation(np.linspace(0.0, 1.0, 20))
    for bb in (True, False):
        with torch.inference_mode():
            layer = rtt.NurbsCurveLayer(kv, 16, u, deriv_order=1, dtype=torch.float64, block_basis=bb)
        cp = torch.randn((2, 24, 3), dtype=torch.float64, requires_grad=True)
        layer(cp).square().sum().backward()
        assert cp.grad is not None and torch.all(torch.isfinite(cp.grad))

    l_meta = rtt.NurbsCurveLayer(kv, 16, u, deriv_order=1, dtype=torch.float64, device="meta", block_basis=True)
    l_meta.to_empty(device="cpu")
    l_ref = rtt.NurbsCurveLayer(kv, 16, u, deriv_order=1, dtype=torch.float64, device="cpu", block_basis=True)
    assert torch.equal(l_meta.col_indices, l_ref.col_indices)
    cp_c = torch.randn((2, 24, 3), dtype=torch.float64)
    torch.testing.assert_close(l_meta(cp_c), l_ref(cp_c), atol=1e-12, rtol=1e-12)

    kv_s = rt.generate_uniform_knots(3, 12)
    us = rng.permutation(np.linspace(0.0, 1.0, 10))
    vs = rng.permutation(np.linspace(0.0, 1.0, 10))
    for grid in (True, False):
        with torch.inference_mode():
            sl = rtt.NurbsSurfaceLayer(kv_s, kv_s, 3, 3, us, vs, grid=grid, dtype=torch.float64, block_basis=True)
        cp_s = torch.randn((2, 12, 12, 3), dtype=torch.float64, requires_grad=True)
        sl(cp_s).square().sum().backward()
        assert cp_s.grad is not None and torch.all(torch.isfinite(cp_s.grad))

        sl_m = rtt.NurbsSurfaceLayer(
            kv_s, kv_s, 3, 3, us, vs, grid=grid, dtype=torch.float64, device="meta", block_basis=True
        )
        sl_m.to_empty(device="cpu")
        sl_r = rtt.NurbsSurfaceLayer(
            kv_s, kv_s, 3, 3, us, vs, grid=grid, dtype=torch.float64, device="cpu", block_basis=True
        )
        assert torch.equal(sl_m.u_indices, sl_r.u_indices)
        assert torch.equal(sl_m.v_indices, sl_r.v_indices)
        torch.testing.assert_close(sl_m(cp_s.detach()), sl_r(cp_s.detach()), atol=1e-12, rtol=1e-12)

    l_od = rtt.NurbsCurveLayer(kv_s, 3, us, deriv_order=1, dtype=torch.float64, out_dtype=torch.float64)
    l_od.float()
    assert l_od.basis_vals.dtype == torch.float64
    sl_od = rtt.NurbsSurfaceLayer(
        kv_s, kv_s, 3, 3, us, vs, grid=True, dtype=torch.float64, out_dtype=torch.float64
    )
    sl_od.float()
    assert sl_od.u_vals.dtype == torch.float64 and sl_od.v_vals.dtype == torch.float64

    l_ad = rtt.NurbsCurveLayer(kv_s, 3, us, deriv_order=1, dtype=torch.float64, block_basis=True)
    x_ad = torch.randn((2, 12, 3), dtype=torch.float64, requires_grad=True)
    v_ad = torch.randn_like(x_ad)
    assert torch.autograd.gradcheck(lambda a: l_ad(a), (x_ad,), check_forward_ad=True, check_backward_ad=True)
    p_e, t_e = torch.func.jvp(lambda a: l_ad(a), (x_ad.detach(),), (v_ad,))
    p_c, t_c = torch.compile(fullgraph=True)(
        lambda a, b: torch.func.jvp(lambda t: l_ad(t), (a,), (b,))
    )(x_ad.detach(), v_ad)
    torch.testing.assert_close(p_c, p_e, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(t_c, t_e, atol=1e-11, rtol=1e-11)
    hs_e = torch.func.hessian(lambda a: l_ad(a).square().sum())(x_ad[0].detach())
    hs_c = torch.compile(fullgraph=True)(
        lambda a: torch.func.hessian(lambda t: l_ad(t).square().sum())(a)
    )(x_ad[0].detach())
    torch.testing.assert_close(hs_c, hs_e, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_curve_backward_diagnostics(device, monkeypatch):
    from rtgeomdl.torch import _triton_kernels as tk

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    knots, degree, cp, weights = _curve_fixture()
    cp, weights = cp.to(device), weights.to(device)
    params = np.linspace(0, 1, 17)
    layer = rtt.NurbsCurveLayer(knots, degree, params, device=device, block_basis=False)
    events = []
    out = layer(cp, weights, on_backward=lambda *event: events.append(event))
    assert events == []
    with monkeypatch.context() as patch:
        patch.setattr(tk, "_TRITON_ENABLED", False)
        reference = rtt.NurbsCurveLayer(knots, degree, params, device=device, block_basis=False)
        expected = torch.autograd.grad(reference(cp, weights).square().sum(), (cp, weights))
        assert events == []
    actual = torch.autograd.grad(out.square().sum(), (cp, weights))
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=1e-12, rtol=1e-12)
    if device == "cpu":
        assert events == [("dense", "non_cuda", tk._TRITON_IMPORT_FAILURE)]
    elif tk._is_triton_available():
        assert events == [("triton", None, None)]
        events.clear()
        out = layer(cp, on_backward=lambda *event: events.append(event))
        seeds = torch.stack([torch.ones_like(out), out.detach()])
        got, = torch.autograd.grad(out, cp, seeds, is_grads_batched=True)
        assert events == [("dense", "legacy_batched_grad", None)]
        monkeypatch.setattr(tk, "_TRITON_ENABLED", False)
        want = torch.stack([torch.autograd.grad(reference(cp), cp, seed)[0] for seed in seeds])
        torch.testing.assert_close(got, want, atol=1e-12, rtol=1e-12)
    else:
        assert events == [("dense", tk._TRITON_IMPORT_FAILURE, tk._TRITON_IMPORT_FAILURE)]


def test_triton_import_failure_diagnostics():
    from rtgeomdl.torch import _triton_kernels as tk

    assert tk._import_failure_reason(ModuleNotFoundError(name="triton")) == "triton_absent"
    for exc in (ModuleNotFoundError(name="triton.language"), RuntimeError("driver")):
        assert tk._import_failure_reason(exc) == "triton_initialization_failed"


@pytest.mark.parametrize("shape, count", [((0, 2, 3), 2), ((2, 0), 2), ((2, 3), 0)])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_curve_backward_zero_extent_diagnostics(shape, count, device):
    from rtgeomdl.torch import _triton_kernels as tk

    if device == "cuda" and not (torch.cuda.is_available() and tk._is_triton_available()):
        pytest.skip("CUDA with Triton unavailable")
    params = np.array([0.25, 0.75])[:count]
    layer = rtt.NurbsCurveLayer([0., 0., 1., 1.], 1, params, block_basis=False, device=device)
    points = torch.ones(shape, dtype=torch.float64, device=device, requires_grad=True)
    events = []
    out = layer(points, on_backward=lambda *event: events.append(event))
    assert out.numel() == 0
    out.sum().backward()
    if device == "cuda":
        assert events == [("empty", "empty_input", None)]
    else:
        backend = "dense" if count else "banded"
        assert events == [(backend, "non_cuda", tk._TRITON_IMPORT_FAILURE)]
    torch.testing.assert_close(points.grad, torch.zeros_like(points), rtol=0, atol=0)
