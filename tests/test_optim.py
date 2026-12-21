from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

import rtgeomdl.optim as ropt
import rtgeomdl.torch as rtt


def _clamped_uniform_knots(n_ctrl: int, degree: int) -> np.ndarray:
    interior = np.linspace(0.0, 1.0, n_ctrl - degree + 1, dtype=np.float64)
    return np.ascontiguousarray(np.pad(interior, degree, mode="edge"), dtype=np.float64)


def test_optim_public_exports_and_zero_host_sync() -> None:
    expected = {
        "ALMConfig",
        "AugmentedLagrangianState",
        "BatchedLBFGS",
        "ConvexHullBounds",
        "LBFGSConfig",
        "hodograph_matrix",
        "solve_batched_alm",
    }
    assert set(ropt.__all__) == expected
    for name in expected:
        assert hasattr(ropt, name)

    optim_dir = Path(ropt.__file__).resolve().parent
    for py_file in sorted(optim_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "item":
                pytest.fail(f"Forbidden .item() host sync in {py_file.name}:{node.lineno}")


def test_convex_hull_bounds_continuous_time_and_gradcheck() -> None:
    degree = 5
    n_ctrl = 12
    dof = 3
    knots = _clamped_uniform_knots(n_ctrl, degree)
    q_lo = np.array([-2.0, -1.5, -1.0])
    q_hi = np.array([2.0, 1.5, 1.0])
    v_max = np.array([2.5, 2.0, 1.5])
    a_max = np.array([6.0, 5.0, 4.0])
    j_max = np.array([25.0, 20.0, 18.0])

    bounds = ropt.ConvexHullBounds(
        knots,
        degree,
        q_lo,
        q_hi,
        v_max,
        a_max,
        j_max=j_max,
        dtype=torch.float64,
        device="cpu",
    )
    assert bounds.degree == degree
    assert bounds.num_ctrlpts == n_ctrl
    assert bounds.dof == dof

    u_dense = np.linspace(0.0, 1.0, 1024, dtype=np.float64)
    layer = rtt.NurbsCurveLayer(knots, degree, u_dense, deriv_order=3, dtype=torch.float64)

    rng = np.random.default_rng(42)
    cp = torch.tensor(rng.uniform(-0.8, 0.8, size=(4, n_ctrl, dof)), dtype=torch.float64)
    dur = torch.tensor([1.5, 2.0, 2.5, 3.0], dtype=torch.float64)
    ders_s = layer(cp)
    ders_t = ropt.ConvexHullBounds.scale_derivatives(ders_s, dur)
    p1, p2, p3 = bounds.derivative_ctrlpts(cp, dur)
    assert p3 is not None

    for b in range(4):
        assert torch.all(ders_t[b, :, 0, :] <= cp[b].amax(dim=0) + 1e-12)
        assert torch.all(ders_t[b, :, 0, :] >= cp[b].amin(dim=0) - 1e-12)
        assert torch.all(ders_t[b, :, 1, :] <= p1[b].amax(dim=0) + 1e-10)
        assert torch.all(ders_t[b, :, 1, :] >= p1[b].amin(dim=0) - 1e-10)
        assert torch.all(ders_t[b, :, 2, :] <= p2[b].amax(dim=0) + 1e-9)
        assert torch.all(ders_t[b, :, 2, :] >= p2[b].amin(dim=0) - 1e-9)
        assert torch.all(ders_t[b, :, 3, :] <= p3[b].amax(dim=0) + 1e-8)
        assert torch.all(ders_t[b, :, 3, :] >= p3[b].amin(dim=0) - 1e-8)

    cp_gc = torch.tensor(
        rng.normal(0.0, 0.5, size=(2, n_ctrl, dof)), dtype=torch.float64, requires_grad=True
    )
    t_gc = torch.tensor([1.7, 2.3], dtype=torch.float64, requires_grad=True)
    raw_u_gc = torch.tensor(
        rng.normal(0.0, 0.3, size=(2, n_ctrl)), dtype=torch.float64, requires_grad=True
    )

    def _fn_all(c: torch.Tensor, t: torch.Tensor, ru: torch.Tensor) -> torch.Tensor:
        w = ropt.ConvexHullBounds.bounded_weights(ru, max_log_weight=0.25)
        viols = bounds.violations(c, t, w)
        e_v, e_a = bounds.smoothness_energy(c, t)
        ders_phys = ropt.ConvexHullBounds.scale_derivatives(layer(c, w), t)
        total = e_v.sum() + e_a.sum() + ders_phys.pow(2).mean()
        for v in viols.values():
            total = total + F.softplus(v, beta=5.0).sum()
        return total

    assert torch.autograd.gradcheck(_fn_all, (cp_gc, t_gc, raw_u_gc), eps=1e-6, atol=1e-5, rtol=1e-4)

    cp_unbatched = cp[0]
    v_unbatched = bounds.violations(cp_unbatched, 2.0)
    assert v_unbatched["pos"].ndim == 1
    assert v_unbatched["vel"].ndim == 1
    assert v_unbatched["jerk"].ndim == 1
    ev_u, ea_u = bounds.smoothness_energy(cp_unbatched, 2.0)
    assert ev_u.ndim == 0 and ea_u.ndim == 0

    cp_1 = cp[:1]
    v_bc = bounds.violations(cp_1, dur.view(4, 1, 1), weights=torch.ones(4, n_ctrl, dtype=torch.float64))
    assert all(val.shape[0] == 4 for val in v_bc.values())

    cp_empty = torch.empty((0, n_ctrl, dof), dtype=torch.float64)
    v_empty = bounds.violations(
        cp_empty,
        torch.empty((0,), dtype=torch.float64),
        torch.empty((0, n_ctrl), dtype=torch.float64),
    )
    assert all(val.shape[0] == 0 for val in v_empty.values())


def test_convex_hull_bounds_scale_invariance_and_apply() -> None:
    knots = _clamped_uniform_knots(8, 3)
    bounds = ropt.ConvexHullBounds(
        knots,
        3,
        [-1.0, -1.0],
        [1.0, 1.0],
        [2.0, 2.0],
        [4.0, 4.0],
        dtype=torch.float64,
        device="cpu",
    )
    cp = torch.linspace(-0.5, 0.5, 16, dtype=torch.float64).reshape(1, 8, 2)
    w_unit = torch.tensor([[1.0, 1.05, 1.1, 1.15, 1.2, 1.15, 1.1, 1.0]], dtype=torch.float64)
    v_unit = bounds.violations(cp, 1.5, w_unit)
    for scale in (1e-300, 1e-100, 1e100, 1e300):
        v_sc = bounds.violations(cp, 1.5, w_unit * scale)
        for key in v_unit:
            torch.testing.assert_close(v_sc[key], v_unit[key], atol=1e-12, rtol=1e-12)

    bounds_f32 = ropt.ConvexHullBounds(
        knots,
        3,
        [-1.0, -1.0],
        [1.0, 1.0],
        [2.0, 2.0],
        [4.0, 4.0],
        dtype=torch.float32,
        device="cpu",
    )
    cp_f32 = cp.to(torch.float32)
    w_f32 = w_unit.to(torch.float32)
    v_f32_1 = bounds_f32.violations(cp_f32, 1.5, w_f32)
    v_f32_tiny = bounds_f32.violations(cp_f32, 1.5, w_f32 * 1e-30)
    for key in v_f32_1:
        torch.testing.assert_close(v_f32_tiny[key], v_f32_1[key], atol=1e-5, rtol=1e-5)

    raw_extreme = torch.tensor([-1e4, -10.0, 0.0, 10.0, 1e4], dtype=torch.float64)
    bw = ropt.ConvexHullBounds.bounded_weights(raw_extreme, max_log_weight=0.25)
    assert torch.all(torch.isfinite(bw))
    assert float(bw.min()) >= np.exp(-0.25) - 1e-15
    assert float(bw.max()) <= np.exp(0.25) + 1e-15

    d1_ref = bounds.D1.clone()
    bounds.half().double()
    torch.testing.assert_close(bounds.D1, d1_ref, atol=0.0, rtol=0.0)


def test_batched_lbfgs_tight_convergence_and_seed_isolation() -> None:
    def rosenbrock(x: torch.Tensor) -> torch.Tensor:
        a = 1.0 - x[:, :-1]
        b = x[:, 1:] - x[:, :-1].pow(2)
        return (a.pow(2) + 100.0 * b.pow(2)).sum(dim=-1)

    rng = np.random.default_rng(7)
    x_init = torch.tensor(rng.uniform(-1.5, 1.5, size=(8, 4)), dtype=torch.float64)
    lcfg = ropt.LBFGSConfig(history_size=8, max_step_inf=2.0)
    acfg = ropt.ALMConfig(outer_iters=1, inner_iters=160)
    x_opt, info = ropt.solve_batched_alm(x_init, rosenbrock, None, lbfgs_cfg=lcfg, alm_cfg=acfg)
    assert info["total_inner_steps"] == 160.0
    assert float(rosenbrock(x_opt).max()) < 1e-14
    torch.testing.assert_close(x_opt, torch.ones_like(x_opt), atol=1e-7, rtol=1e-7)

    x_clean = x_init[2:].clone()
    x_dirty = x_init.clone()
    x_dirty[0] = float("nan")
    x_dirty[1] = 1e200

    x_opt_clean, _ = ropt.solve_batched_alm(
        x_clean, rosenbrock, None, lbfgs_cfg=lcfg, alm_cfg=ropt.ALMConfig(outer_iters=1, inner_iters=40)
    )
    x_opt_dirty, _ = ropt.solve_batched_alm(
        x_dirty, rosenbrock, None, lbfgs_cfg=lcfg, alm_cfg=ropt.ALMConfig(outer_iters=1, inner_iters=40)
    )
    assert torch.equal(x_opt_dirty[2:], x_opt_clean)

    const_x = torch.randn(4, 3, dtype=torch.float64)
    const_out1, _ = ropt.solve_batched_alm(
        const_x,
        lambda x: torch.ones(x.shape[0], dtype=x.dtype, device=x.device),
        None,
        alm_cfg=ropt.ALMConfig(outer_iters=1, inner_iters=5),
    )
    torch.testing.assert_close(const_out1, const_x, atol=0.0, rtol=0.0)
    const_out2, _ = ropt.solve_batched_alm(
        const_x,
        lambda x: (x * 0.0).sum(dim=-1),
        None,
        alm_cfg=ropt.ALMConfig(outer_iters=1, inner_iters=5),
    )
    torch.testing.assert_close(const_out2, const_x, atol=0.0, rtol=0.0)

    def inf_start_loss(x: torch.Tensor) -> torch.Tensor:
        out = (x - 0.25).pow(2).sum(dim=-1)
        return torch.where(x[:, 0] > 0.9, torch.full_like(out, float("inf")), out)

    x_inf = torch.tensor([[1.0, 0.0], [0.5, 0.5]], dtype=torch.float64)
    x_rec, _ = ropt.solve_batched_alm(
        x_inf,
        inf_start_loss,
        None,
        project_fn=lambda x: x.clamp(-0.8, 0.8),
        alm_cfg=ropt.ALMConfig(outer_iters=1, inner_iters=15),
    )
    assert torch.all(torch.isfinite(x_rec))
    torch.testing.assert_close(x_rec, torch.full_like(x_rec, 0.25), atol=1e-6, rtol=1e-6)


def test_alm_normalization_empty_constraints_and_nan_isolation() -> None:
    cfg_norm = ropt.ALMConfig(rho_init=2.0, normalize_residuals=True)
    cfg_raw = ropt.ALMConfig(rho_init=2.0, normalize_residuals=False)
    alm_norm = ropt.AugmentedLagrangianState(3, 16, cfg_norm, dtype=torch.float64, device="cpu")
    alm_raw = ropt.AugmentedLagrangianState(3, 16, cfg_raw, dtype=torch.float64, device="cpu")

    g = torch.full((3, 16), 0.5, dtype=torch.float64)
    torch.testing.assert_close(
        ropt.AugmentedLagrangianState.normalize_residual(g),
        g / 4.0,
    )
    torch.testing.assert_close(alm_norm.penalty(g), alm_raw.penalty(g) / 16.0)
    viol_norm = alm_norm.update_(g)
    viol_raw = alm_raw.update_(g)
    torch.testing.assert_close(viol_norm, torch.full((3,), 0.5, dtype=torch.float64))
    torch.testing.assert_close(viol_norm, viol_raw)
    torch.testing.assert_close(alm_norm.mu, alm_raw.mu / 4.0)

    g_nan = g.clone()
    g_nan[0, 3] = float("nan")
    alm_iso = ropt.AugmentedLagrangianState(3, 16, cfg_norm, dtype=torch.float64, device="cpu")
    mu_before = alm_iso.mu[0].clone()
    mv = alm_iso.update_(g_nan)
    assert math.isinf(float(mv[0]))
    torch.testing.assert_close(alm_iso.mu[0], mu_before)
    torch.testing.assert_close(mv[1:], torch.full((2,), 0.5, dtype=torch.float64))
    assert torch.all(torch.isfinite(alm_iso.mu[1:]))

    alm_empty_c = ropt.AugmentedLagrangianState(2, 0, cfg_norm, dtype=torch.float64, device="cpu")
    g_zero = torch.empty((2, 0), dtype=torch.float64)
    assert alm_empty_c.penalty(g_zero).shape == (2,)
    assert float(alm_empty_c.penalty(g_zero).abs().max()) == 0.0
    assert alm_empty_c.update_(g_zero).shape == (2,)

    x_empty = torch.empty((0, 4), dtype=torch.float64)
    out_empty, info_empty = ropt.solve_batched_alm(x_empty, lambda x: x.sum(dim=-1), None)
    assert out_empty.shape == (0, 4)
    assert info_empty["total_inner_steps"] == 0.0


def test_end_to_end_spline_trajopt_continuous_time_and_time_opt() -> None:
    degree = 5
    n_ctrl = 12
    dof = 3
    knots = _clamped_uniform_knots(n_ctrl, degree)
    q_start = torch.tensor([-0.9, -0.6, 0.3], dtype=torch.float64)
    q_goal = torch.tensor([0.9, 0.7, -0.5], dtype=torch.float64)
    q_lo = np.array([-1.2, -1.0, -1.0])
    q_hi = np.array([1.2, 1.0, 1.0])
    v_max = np.array([1.4, 1.2, 1.1])
    a_max = np.array([3.5, 3.0, 2.8])
    j_max = np.array([18.0, 16.0, 15.0])

    bounds = ropt.ConvexHullBounds(
        knots,
        degree,
        q_lo,
        q_hi,
        v_max,
        a_max,
        j_max=j_max,
        vel_scale=0.98,
        acc_scale=0.98,
        jerk_scale=0.95,
        dtype=torch.float64,
        device="cpu",
    )

    n_free = n_ctrl - 6
    dim = n_free * dof + 1

    def unpack(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = x.shape[0]
        mid = x[:, :-1].reshape(bsz, n_free, dof)
        start3 = q_start.view(1, 1, dof).expand(bsz, 3, dof)
        goal3 = q_goal.view(1, 1, dof).expand(bsz, 3, dof)
        cp = torch.cat([start3, mid, goal3], dim=1)
        dur = F.softplus(x[:, -1]) + 0.5
        return cp, dur

    def obj_fn(x: torch.Tensor) -> torch.Tensor:
        cp, dur = unpack(x)
        e_v, e_a = bounds.smoothness_energy(cp, dur)
        return 0.4 * dur + 0.05 * e_v + 0.02 * e_a

    def con_fn(x: torch.Tensor) -> torch.Tensor:
        cp, dur = unpack(x)
        viols = bounds.violations(cp, dur)
        return torch.cat(
            [viols["pos"], viols["vel"], viols["acc"] * 0.3, viols["jerk"] * 0.05], dim=-1
        )

    lo_box = torch.tensor(list(q_lo) * n_free + [-2.0], dtype=torch.float64)
    hi_box = torch.tensor(list(q_hi) * n_free + [6.0], dtype=torch.float64)

    def proj_fn(x: torch.Tensor) -> torch.Tensor:
        return x.clamp(min=lo_box, max=hi_box)

    rng = np.random.default_rng(153)
    lin = torch.linspace(0.0, 1.0, n_free + 2, dtype=torch.float64)[1:-1].unsqueeze(-1)
    mid0 = q_start + lin * (q_goal - q_start)
    x_init = torch.zeros((6, dim), dtype=torch.float64)
    x_init[:, :-1] = (
        mid0.unsqueeze(0) + torch.tensor(rng.normal(0.0, 0.3, size=(6, n_free, dof)))
    ).reshape(6, -1)
    x_init[:, -1] = 2.0
    x_init[0, 0] = 2.5

    with torch.no_grad():
        x_opt, _ = ropt.solve_batched_alm(
            x_init,
            obj_fn,
            con_fn,
            project_fn=proj_fn,
            lbfgs_cfg=ropt.LBFGSConfig(history_size=8, max_step_inf=0.5),
            alm_cfg=ropt.ALMConfig(
                outer_iters=6,
                inner_iters=50,
                rho_init=4.0,
                rho_max=1024.0,
                reset_lbfgs_on_outer=True,
            ),
        )

    cp_opt, dur_opt = unpack(x_opt)
    assert torch.all(x_opt >= lo_box - 1e-12)
    assert torch.all(x_opt <= hi_box + 1e-12)
    dur_init = float(F.softplus(torch.tensor(2.0, dtype=torch.float64)) + 0.5)
    assert float(dur_opt.max()) < dur_init - 0.3

    u_dense = np.linspace(0.0, 1.0, 1024, dtype=np.float64)
    layer = rtt.NurbsCurveLayer(knots, degree, u_dense, deriv_order=3, dtype=torch.float64)
    ders_phys = ropt.ConvexHullBounds.scale_derivatives(layer(cp_opt), dur_opt)

    q_lo_t = torch.tensor(q_lo, dtype=torch.float64)
    q_hi_t = torch.tensor(q_hi, dtype=torch.float64)
    v_lim_t = torch.tensor(v_max, dtype=torch.float64)
    a_lim_t = torch.tensor(a_max, dtype=torch.float64)
    j_lim_t = torch.tensor(j_max, dtype=torch.float64)

    assert float((q_lo_t - ders_phys[:, :, 0, :]).max()) <= 1e-3
    assert float((ders_phys[:, :, 0, :] - q_hi_t).max()) <= 1e-3
    assert float((ders_phys[:, :, 1, :].abs() - v_lim_t).max()) <= 1e-3
    assert float((ders_phys[:, :, 2, :].abs() - a_lim_t).max()) <= 1e-3
    assert float((ders_phys[:, :, 3, :].abs() - j_lim_t).max()) <= 1e-2


def test_optim_validation_errors() -> None:
    knots3 = _clamped_uniform_knots(6, 3)
    knots2 = _clamped_uniform_knots(5, 2)
    knots1 = _clamped_uniform_knots(4, 1)

    with pytest.raises(ValueError, match="degree >= 2"):
        ropt.ConvexHullBounds(knots1, 1, [-1.0], [1.0], [1.0], [1.0])
    with pytest.raises(ValueError, match="j_max requires degree >= 3"):
        ropt.ConvexHullBounds(knots2, 2, [-1.0], [1.0], [1.0], [1.0], j_max=[1.0])
    with pytest.raises(ValueError, match="q_lower must be <= effective q_upper"):
        ropt.ConvexHullBounds(knots3, 3, [1.0], [-1.0], [1.0], [1.0])
    with pytest.raises(ValueError, match="non-negative"):
        ropt.ConvexHullBounds(knots3, 3, [-1.0], [1.0], [-0.5], [1.0])
    with pytest.raises(ValueError, match="share the same length"):
        ropt.ConvexHullBounds(knots3, 3, [-1.0, -1.0], [1.0], [1.0, 1.0], [1.0, 1.0])
    with pytest.raises(TypeError):
        ropt.ConvexHullBounds(knots3, True, [-1.0], [1.0], [1.0], [1.0])
    with pytest.raises(ValueError, match="safe exp range"):
        ropt.ConvexHullBounds.bounded_weights(torch.zeros(4, dtype=torch.float32), max_log_weight=200.0)

    with pytest.raises(ValueError):
        ropt.LBFGSConfig(history_size=0)
    with pytest.raises(ValueError):
        ropt.LBFGSConfig(alphas=())
    with pytest.raises(ValueError):
        ropt.LBFGSConfig(alphas=(0.0, 1.0))
    with pytest.raises(ValueError):
        ropt.LBFGSConfig(c1_armijo=1.0)
    with pytest.raises(ValueError):
        ropt.LBFGSConfig(gamma_min=10.0, gamma_max=1.0)
    with pytest.raises(ValueError):
        ropt.ALMConfig(outer_iters=0)
    with pytest.raises(ValueError):
        ropt.ALMConfig(rho_init=10.0, rho_max=5.0)
    with pytest.raises(ValueError):
        ropt.ALMConfig(rho_growth=0.5)
    bad_flag: object = 1
    with pytest.raises(TypeError):
        ropt.ALMConfig(normalize_residuals=bad_flag)
    with pytest.raises(ValueError):
        ropt.BatchedLBFGS(4, 0, device="cpu")
    with pytest.raises(ValueError):
        ropt.solve_batched_alm(torch.zeros(4), lambda x: x, None)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_optim_mps_parity() -> None:
    knots = _clamped_uniform_knots(10, 3)
    q_lo = np.array([-1.5, -1.5])
    q_hi = np.array([1.5, 1.5])
    v_max = np.array([2.0, 2.0])
    a_max = np.array([5.0, 5.0])

    b_cpu = ropt.ConvexHullBounds(knots, 3, q_lo, q_hi, v_max, a_max, dtype=torch.float32, device="cpu")
    b_mps = ropt.ConvexHullBounds(knots, 3, q_lo, q_hi, v_max, a_max, dtype=torch.float32, device="mps")

    x0_cpu = torch.linspace(-1.2, 1.2, 4 * 10 * 2, dtype=torch.float32).reshape(4, 20)
    x0_mps = x0_cpu.to("mps")

    def make_fns(bounds: ropt.ConvexHullBounds):
        def obj(x: torch.Tensor) -> torch.Tensor:
            cp = x.reshape(-1, 10, 2)
            ev, ea = bounds.smoothness_energy(cp, 2.0)
            return ev + 0.2 * ea + (cp - 0.3).pow(2).mean(dim=(1, 2))

        def con(x: torch.Tensor) -> torch.Tensor:
            viols = bounds.violations(x.reshape(-1, 10, 2), 2.0)
            return torch.cat([viols["pos"], viols["vel"], viols["acc"]], dim=-1)

        return obj, con

    obj_c, con_c = make_fns(b_cpu)
    obj_m, con_m = make_fns(b_mps)
    opt_c = ropt.BatchedLBFGS(4, 20, dtype=torch.float32, device="cpu")
    opt_m = ropt.BatchedLBFGS(4, 20, dtype=torch.float32, device="mps")
    xc_step = x0_cpu.clone()
    xm_step = x0_mps.clone()
    fc0 = opt_c.step_(xc_step, obj_c)
    fm0 = opt_m.step_(xm_step, obj_m)
    torch.testing.assert_close(fm0.cpu(), fc0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(xm_step.cpu(), xc_step, atol=1e-5, rtol=1e-5)

    acfg = ropt.ALMConfig(outer_iters=3, inner_iters=80, reset_lbfgs_on_outer=False)
    out_cpu, _ = ropt.solve_batched_alm(x0_cpu, obj_c, con_c, alm_cfg=acfg)
    out_mps, _ = ropt.solve_batched_alm(x0_mps, obj_m, con_m, alm_cfg=acfg)
    torch.testing.assert_close(obj_m(out_mps).cpu(), obj_c(out_cpu), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out_mps.cpu(), out_cpu, atol=2e-3, rtol=2e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_optim_cuda_graph_bit_exact_with_out_of_box_project() -> None:
    knots = _clamped_uniform_knots(10, 3)
    bounds = ropt.ConvexHullBounds(
        knots,
        3,
        [-1.0, -1.0],
        [1.0, 1.0],
        [2.0, 2.0],
        [5.0, 5.0],
        dtype=torch.float32,
        device="cuda",
    )
    rng = np.random.default_rng(99)
    x0 = torch.tensor(rng.uniform(-2.5, 2.5, size=(8, 20)), dtype=torch.float32, device="cuda")

    def obj(x: torch.Tensor) -> torch.Tensor:
        cp = x.reshape(-1, 10, 2)
        ev, ea = bounds.smoothness_energy(cp, 2.0)
        return ev + 0.1 * ea + (cp - 0.4).pow(2).mean(dim=(1, 2))

    def con(x: torch.Tensor) -> torch.Tensor:
        viols = bounds.violations(x.reshape(-1, 10, 2), 2.0)
        return torch.cat([viols["pos"], viols["vel"], viols["acc"]], dim=-1)

    def proj(x: torch.Tensor) -> torch.Tensor:
        return x.clamp(-1.0, 1.0)

    acfg = ropt.ALMConfig(outer_iters=3, inner_iters=20)
    out_eager, _ = ropt.solve_batched_alm(x0, obj, con, project_fn=proj, alm_cfg=acfg, use_cuda_graph=False)
    out_graph, info = ropt.solve_batched_alm(x0, obj, con, project_fn=proj, alm_cfg=acfg, use_cuda_graph=True)
    assert info["capture_ms"] > 0.0
    assert torch.equal(out_graph, out_eager)
