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
        "BatchedALMSession",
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
        hot = {
            "replay", "_execute", "_reset", "_project_initial", "_loss", "_inner", "_outer",
            "penalty", "update_", "reset_", "step_", "_compute_direction", "_update_history_",
            "_refresh_penalty_", "violations_and_energy", "_evaluate_bounds",
            "violations", "smoothness_energy", "derivative_ctrlpts", "_inv_time_scales",
            "scale_derivatives", "_select_buf", "_guard",
        }
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef) or fn.name not in hot:
                continue
            forbidden = {"item", "cpu", "numpy", "tolist", "synchronize", "bool"}
            if fn.name == "_update_history_":
                forbidden.add("cat")
            for call in ast.walk(fn):
                if isinstance(call, ast.Call):
                    name = getattr(call.func, "attr", getattr(call.func, "id", None))
                    assert name not in forbidden, f"{py_file.name}:{call.lineno} {name}"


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


@pytest.mark.requires_capability("mps")
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
@pytest.mark.mps_parity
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
    out_mps, info = ropt.solve_batched_alm(x0_mps, obj_m, con_m, alm_cfg=acfg, feasibility_tol=0.0)
    assert all(t.device == x0_mps.device for t in info["diagnostics"].values())
    torch.testing.assert_close(info["diagnostics"]["max_violation"], con_m(out_mps).amax(1).clamp_min(0))
    torch.testing.assert_close(obj_m(out_mps).cpu(), obj_c(out_cpu), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out_mps.cpu(), out_cpu, atol=2e-3, rtol=2e-3)


@pytest.mark.requires_capability("cuda")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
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
    out_graph, info = ropt.solve_batched_alm(
        x0, obj, con, project_fn=proj, alm_cfg=acfg, use_cuda_graph=True, feasibility_tol=0.0
    )
    assert all(t.device == x0.device for t in info["diagnostics"].values())
    torch.testing.assert_close(info["diagnostics"]["max_violation"], con(out_graph).amax(1).clamp_min(0))
    assert info["capture_ms"] > 0.0
    assert torch.equal(out_graph, out_eager)


def _assert_rational_span_bounds(knots, degree, cp, weights, duration, violations, limits, atol):
    from scipy.interpolate import BPoly, BSpline

    n_ctrl, dim = cp.shape[-2:]
    knots_active = np.unique(knots[degree:n_ctrl + 1])
    param_rate = (knots_active[-1] - knots_active[0]) / duration
    homogeneous = np.concatenate((cp * weights[..., None], weights[..., None]), axis=-1)
    controls = np.moveaxis(homogeneous, 1, 0)
    spline = BSpline(knots, controls, degree)
    piecewise_bernstein = (
        np.count_nonzero(knots == knots_active[0]) == degree + 1
        and np.count_nonzero(knots == knots_active[-1]) == degree + 1
        and all(np.count_nonzero(knots == knot) == degree for knot in knots_active[1:-1])
    )
    for index, (start, stop) in enumerate(zip(knots_active[:-1], knots_active[1:], strict=True)):
        if piecewise_bernstein:
            # The clamped C0 fixture already stores one Bernstein segment per span.
            first = index * degree
            segment = BPoly(controls[first:first + degree + 1, None], [start, stop])
            params = np.linspace(start, stop, 129)
        else:
            # Take the left limit at interior right endpoints of ordinary splines.
            segment = spline
            end = np.nextafter(stop, start) if stop < knots_active[-1] else stop
            params = np.linspace(start, end, 129)
        jets = []
        homogeneous_jets = [segment(params, nu=k) for k in range(len(limits) + 1)]
        mass = homogeneous_jets[0][..., -1:]
        for order, d_h in enumerate(homogeneous_jets):
            numerator = d_h[..., :-1].copy()
            for k in range(1, order + 1):
                numerator -= math.comb(order, k) * homogeneous_jets[k][..., -1:] * jets[order - k]
            jets.append(numerator / mass)
        for order, (name, limit) in enumerate(limits.items(), start=1):
            # Neighboring spans share the maximum of the two junction coefficients.
            step = degree - order
            bound_rows = violations[name].numpy().reshape(len(cp), -1, dim)
            first = index * max(step, 1)
            reported = (bound_rows[:, first:first + step + 1] + limit).max(axis=1)
            expected = (np.abs(jets[order]) * param_rate**order).max(axis=0)
            assert np.isfinite(reported).all()
            # The local positive weights and low degree keep the quotient oracle
            # well scaled. Retain the previous absolute floors and allow for
            # roundoff at high physical derivatives on the short span.
            rounding = 128 * np.finfo(np.float64).eps * expected
            assert np.all(reported + rounding + atol[order - 1] >= expected), (
                name, (start, stop), reported, expected
            )


def test_rational_bounds_soundness_collinear_nonuniform_and_nonunit_span() -> None:
    knots5 = np.array([0.0] * 6 + [0.2, 0.4, 0.6, 0.8] + [1.0] * 6, dtype=np.float64)
    grev5 = [float(knots5[i + 1 : i + 6].mean()) for i in range(10)]
    cp_grev = torch.tensor(grev5, dtype=torch.float64).view(1, 10, 1)
    w_osc = torch.tensor([[1.0 if i % 2 == 0 else 1.08 for i in range(10)]], dtype=torch.float64)
    b5 = ropt.ConvexHullBounds(knots5, 5, [-2.0], [2.0], [100.0], [0.5], j_max=[1.0], dtype=torch.float64)
    v5 = b5.violations(cp_grev, 0.5, w_osc)
    _assert_rational_span_bounds(
        knots5, 5, cp_grev.numpy(), w_osc.numpy(), 0.5, v5,
        {"vel": [100.0], "acc": [0.5], "jerk": [1.0]}, (1e-9, 1e-8, 1e-7),
    )

    rng = np.random.default_rng(2026)
    configs = [
        (2, np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])),
        (3, np.array([0.0, 0.0, 0.0, 0.0, 0.25, 0.7, 1.0, 1.0, 1.0, 1.0])),
        (3, np.array([-2.0, -1.0, 0.0, 1.0, 2.5, 4.0, 5.0, 6.0, 7.0])),
        (3, np.r_[np.zeros(4), np.full(3, 2.0**-12), np.ones(4)]),
        (4, np.array([0.0] * 5 + [0.3, 0.65] + [1.0] * 5)),
        (5, np.array([0.0] * 6 + [1.0, 2.2, 3.0] + [3.0] * 5)),
    ]
    for deg, kv in configs:
        n_ctrl = len(kv) - deg - 1
        limits = {"vel": [0.25, 1.5], "acc": [0.5, 3.0]}
        if deg >= 3:
            limits["jerk"] = [1.0, 6.0]
        b = ropt.ConvexHullBounds(
            kv, deg, [-100.0, -100.0], [100.0, 100.0],
            limits["vel"], limits["acc"], j_max=limits.get("jerk"), dtype=torch.float64,
        )
        cp = rng.normal(0.0, 1.5, size=(12, n_ctrl, 2))
        # Give the axes distinct magnitudes and move the dominant axis between rows.
        cp[::2, :, 0] *= 0.1
        cp[1::2, :, 1] *= 0.1
        weights = np.exp(rng.uniform(-1.2, 1.2, size=(12, n_ctrl)))
        dur = 1.7
        viols = b.violations(torch.from_numpy(cp), dur, torch.from_numpy(weights))
        _assert_rational_span_bounds(kv, deg, cp, weights, dur, viols, limits, (1e-9, 1e-7, 1e-6))
        slower = b.violations(torch.from_numpy(cp), 2 * dur, torch.from_numpy(weights))
        for order, (name, limit) in enumerate(limits.items(), start=1):
            axes = np.asarray(limit)
            actual = slower[name].numpy().reshape(len(cp), -1, 2) + axes
            reference = (viols[name].numpy().reshape(len(cp), -1, 2) + axes) / 2**order
            # Powers of two are exact before adding the physical limits back.
            atol = 16 * np.finfo(np.float64).eps * max(limit)
            np.testing.assert_allclose(actual, reference, atol=atol, rtol=0, equal_nan=False)

    knots_03 = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 3.0, 3.0], dtype=np.float64)
    b03 = ropt.ConvexHullBounds(knots_03, 3, [-5.0], [5.0], [2.0], [10.0], dtype=torch.float64)
    grev03 = [float(knots_03[i + 1 : i + 4].mean()) for i in range(6)]
    p1_03, _, _ = b03.derivative_ctrlpts(torch.tensor(grev03, dtype=torch.float64).view(1, 6, 1), duration=3.0)
    torch.testing.assert_close(p1_03, torch.ones_like(p1_03), atol=1e-12, rtol=1e-12)


def test_optim_inference_mode_autocast_and_buffer_lifecycle() -> None:
    x0 = torch.tensor([[3.0, -4.0]], dtype=torch.float64)
    with torch.inference_mode():
        with pytest.raises(RuntimeError, match="inference_mode"):
            ropt.solve_batched_alm(x0, lambda x: x.pow(2).sum(-1), None)
        opt = ropt.BatchedLBFGS(1, 2, dtype=torch.float64)
        with pytest.raises(RuntimeError, match="inference_mode"):
            opt.step_(x0.clone(), lambda x: x.pow(2).sum(-1))

    knots = _clamped_uniform_knots(5, 3)
    b = ropt.ConvexHullBounds(knots, 3, [-1.0], [1.0], [2.0], [4.0], dtype=torch.float32)
    with torch.inference_mode():
        b.double()
    cp = torch.randn(1, 5, 1, dtype=torch.float64, requires_grad=True)
    sum(b.smoothness_energy(cp)).backward()
    assert cp.grad is not None and torch.all(torch.isfinite(cp.grad))

    b_a = ropt.ConvexHullBounds(knots, 3, [-1.0], [1.0], [2.0], [4.0], dtype=torch.float32)
    b_b = ropt.ConvexHullBounds(knots, 3, [-5.0], [5.0], [10.0], [20.0], dtype=torch.float32)
    b_a.load_state_dict(b_b.state_dict())
    b_a.to(dtype=torch.float64)
    torch.testing.assert_close(b_a.q_upper, torch.tensor([5.0], dtype=torch.float64))

    b64 = ropt.ConvexHullBounds(knots, 3, [-1.0], [1.0], [2.0], [4.0], dtype=torch.float64)
    b64.q_upper[0] = 999.0
    assert b64._q_upper_f64.tolist() == [1.0]

    b_big = ropt.ConvexHullBounds(knots, 3, [-1e5], [1e5], [1e5], [1e5], dtype=torch.float32)
    with pytest.raises(ValueError, match="overflows"):
        b_big.to(dtype=torch.float16)

    b32 = ropt.ConvexHullBounds(knots, 3, [-1.0], [1.0], [2.0], [4.0], dtype=torch.float32)
    b32.violations(torch.zeros((2, 5, 1), dtype=torch.float64), 1.0)
    orig_from_numpy = torch.from_numpy
    calls = 0

    def _counting_from_numpy(arr: np.ndarray) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return orig_from_numpy(arr)

    torch.from_numpy = _counting_from_numpy
    try:
        b32.violations(torch.zeros((2, 5, 1), dtype=torch.float64), 1.0)
    finally:
        torch.from_numpy = orig_from_numpy
    assert calls == 0

    eye4 = torch.eye(4, dtype=torch.float32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        p1_ac, _, _ = b32.derivative_ctrlpts(torch.ones((2, 5, 1), dtype=torch.float32))
        assert p1_ac.dtype == torch.float32
        x_ac, _ = ropt.solve_batched_alm(
            torch.ones((2, 4), dtype=torch.float32),
            lambda x: x.pow(2).sum(-1),
            None,
            project_fn=lambda x: x @ eye4,
            alm_cfg=ropt.ALMConfig(outer_iters=1, inner_iters=5),
        )
        assert x_ac.dtype == torch.float32


@pytest.mark.parametrize(
    "dtype, time_exp, span_exp, jerk_exp, cot_exp",
    [
        (torch.float32, -48, 0, -100, -40),
        (torch.float32, 52, 0, 100, 40),
        (torch.float64, -1070, -1070, -100, 0),
    ],
)
def test_scale_derivatives_finite_extreme_products(dtype, time_exp, span_exp, jerk_exp, cot_exp) -> None:
    x = torch.tensor([[[1.0], [0.0], [0.0], [2.0**jerk_exp]]], dtype=dtype, requires_grad=True)
    t = torch.tensor(2.0**time_exp, dtype=dtype, requires_grad=True)
    y = ropt.ConvexHullBounds.scale_derivatives(x, t, param_span=2.0**span_exp)
    cot = torch.zeros_like(y)
    cot[0, 3, 0] = 2.0**cot_exp
    dx, dt = torch.autograd.grad(y, (x, t), cot)
    power = 3 * (span_exp - time_exp)
    expected = x.detach().clone()
    expected[0, 3, 0] = 2.0 ** (jerk_exp + power)
    expected_dx = torch.zeros_like(x)
    expected_dx[0, 3, 0] = 2.0 ** (cot_exp + power)
    expected_dt = -3.0 * 2.0 ** (jerk_exp + power + cot_exp - time_exp)
    torch.testing.assert_close(y, expected, atol=0, rtol=0)
    torch.testing.assert_close(dx, expected_dx, atol=0, rtol=0)
    torch.testing.assert_close(dt, t.new_tensor(expected_dt), atol=0, rtol=0)
    if power > 127:
        with pytest.raises(ValueError, match="overflows"):
            ropt.ConvexHullBounds.scale_derivatives(x, 2.0**time_exp, param_span=2.0**span_exp)
    else:
        scalar = ropt.ConvexHullBounds.scale_derivatives(x, 2.0**time_exp, param_span=2.0**span_exp)
        torch.testing.assert_close(scalar, expected, atol=0, rtol=0)
        torch.testing.assert_close(torch.autograd.grad(scalar, x, cot)[0], expected_dx, atol=0, rtol=0)


@pytest.mark.parametrize("exponent", [-80, 80])
def test_scale_derivatives_duration_vjp_avoids_squared_reciprocal(exponent: int) -> None:
    t = torch.tensor(2.0**exponent, dtype=torch.float32, requires_grad=True)
    x = torch.tensor([[[1.0], [2.0**exponent]]], dtype=torch.float32)
    y = ropt.ConvexHullBounds.scale_derivatives(x, t)
    dt = torch.autograd.grad(y.sum(), t)[0]
    torch.testing.assert_close(dt, t.new_tensor(-(2.0**-exponent)), atol=0, rtol=0)


def test_optim_extreme_weights_durations_and_scale_derivatives_broadcast() -> None:
    knots = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    b16 = ropt.ConvexHullBounds(knots, 3, [-2.0], [2.0], [10.0], [20.0], j_max=[50.0], dtype=torch.float16)
    cp16 = torch.tensor([[[0.0], [0.0], [0.5], [1.0], [1.0]]], dtype=torch.float16, requires_grad=True)
    w16 = ropt.ConvexHullBounds.bounded_weights(
        torch.tensor([[-3.0, 3.0, 0.0, 0.0, 0.0]], dtype=torch.float16), max_log_weight=2.0
    )
    v16 = b16.violations(cp16, 1.0, w16)
    assert all(not torch.isnan(val).any() for val in v16.values())
    sum(t.sum() for t in v16.values()).backward()
    assert cp16.grad is not None and not torch.isnan(cp16.grad).any()

    b64 = ropt.ConvexHullBounds(knots, 3, [-2.0], [2.0], [10.0], [20.0], j_max=[50.0], dtype=torch.float64)
    cp64 = torch.tensor([[[0.0], [0.0], [0.5], [1.0], [1.0]]], dtype=torch.float64)

    t_neg = torch.tensor([-100.0], dtype=torch.float64, requires_grad=True)
    vt_neg = b64.violations(cp64, t_neg)
    assert min(float(vt_neg[k].detach().min()) for k in ("vel", "acc", "jerk")) > 0.0
    sum(vt_neg[k].sum() for k in ("vel", "acc", "jerk")).backward()
    assert t_neg.grad is not None and float(t_neg.grad[0]) < 0.0

    vt_zero = b64.violations(cp64, torch.tensor([0.0], dtype=torch.float64))
    assert all((torch.isinf(vt_zero[k]) & (vt_zero[k] > 0)).all() for k in ("vel", "acc", "jerk"))

    w_neg = torch.tensor([[-1.0, -2.0, -0.5, -1.5, -1.0]], dtype=torch.float64, requires_grad=True)
    vn = b64.violations(cp64, 1.0, w_neg)
    assert float(vn["w_span"].detach().max()) > 0.0
    assert float(vn["vel"].detach().max()) > 0.0
    sum(t.sum() for t in vn.values()).backward()
    assert w_neg.grad is not None and torch.all(torch.isfinite(w_neg.grad)) and bool((w_neg.grad < 0).any())

    w_sub = torch.tensor([[1e-320, 1e-316, 1e-320, 1e-316, 1e-320]], dtype=torch.float64)
    vsub = b64.violations(cp64, 1.0, w_sub)
    assert abs(float(vsub["w_span"]) - (math.log(1e-316 / 1e-320) - 0.25)) < 1e-12

    w_ext = torch.tensor([[1e-200, 1e200, 1.0, 1.0, 1.0]], dtype=torch.float64)
    vext = b64.violations(torch.zeros_like(cp64), 1.0, w_ext)
    assert all(not torch.isnan(val).any() for val in vext.values())

    cp_huge = torch.full((1, 5, 1), 1e308, dtype=torch.float64)
    v_huge = b64.violations(cp_huge, 1.0, torch.ones((1, 5), dtype=torch.float64))
    assert float(v_huge["vel"].max()) <= -10.0 + 1e-12

    b32 = ropt.ConvexHullBounds(knots, 3, [-2.0], [2.0], [10.0], [20.0], j_max=[50.0], dtype=torch.float32)
    with pytest.raises(ValueError, match="overflows"):
        b32.violations(torch.zeros((1, 5, 1), dtype=torch.float32), 1e-20)

    ders0 = torch.ones((1, 5, 1, 2), dtype=torch.float64)
    dur4 = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    out0 = ropt.ConvexHullBounds.scale_derivatives(ders0, dur4.view(4, 1, 1, 1))
    assert out0.shape == (4, 5, 1, 2) and out0 is not ders0
    assert ropt.ConvexHullBounds.scale_derivatives(torch.ones((1, 5, 2, 2)), dur4).shape == (4, 5, 2, 2)
    assert ropt.ConvexHullBounds.scale_derivatives(torch.ones((2, 3, 5, 2, 2)), torch.ones((2, 1))).shape == (2, 3, 5, 2, 2)
    assert ropt.ConvexHullBounds.scale_derivatives(torch.ones((5, 2, 2)), dur4).shape == (4, 5, 2, 2)
    with pytest.raises(ValueError, match="order\\+1 >= 1"):
        ropt.ConvexHullBounds.scale_derivatives(torch.ones((2, 5, 0, 2)), 2.0)


def test_lbfgs_and_alm_safety_guards_and_config_immutability() -> None:
    from rtgeomdl.optim.bounds import _check_finite_in_dtype

    with pytest.raises(ValueError, match="finite"):
        _check_finite_in_dtype(np.array([float("nan")]), torch.float64, "nan")

    alm = ropt.AugmentedLagrangianState(1, 2, ropt.ALMConfig(rho_init=0.5), dtype=torch.float64)
    for bad_g in (
        torch.tensor([[True, False]]),
        torch.tensor([[1, 2]], dtype=torch.int64),
        torch.tensor([[1 + 5j, 2 - 3j]], dtype=torch.complex64),
    ):
        with pytest.raises(TypeError):
            alm.penalty(bad_g)
        with pytest.raises(TypeError):
            alm.update_(bad_g)
    with pytest.raises(TypeError):
        ropt.solve_batched_alm(
            torch.ones((1, 2), dtype=torch.float64),
            lambda x: x.pow(2).sum(-1),
            lambda x: x > 0.0,
        )

    alm_hi = ropt.AugmentedLagrangianState(
        2, 2, ropt.ALMConfig(rho_init=1e10, rho_max=1e10, mu_max=1e10), dtype=torch.float64
    )
    alm_hi.mu.fill_(1e10)
    p_mix = alm_hi.penalty(torch.tensor([[-1.0, -1.0], [1.0, 1.0]], dtype=torch.float16))
    assert p_mix.dtype == torch.float64 and torch.all(torch.isfinite(p_mix)) and float(p_mix[0]) == 0.0

    for bad_cfg in (
        ropt.ALMConfig(rho_init=1e-8),
        ropt.ALMConfig(rho_init=1e5, rho_max=1e6),
        ropt.ALMConfig(mu_max=1e6),
    ):
        with pytest.raises(ValueError):
            ropt.AugmentedLagrangianState(2, 2, bad_cfg, dtype=torch.float16)
    with pytest.raises(ValueError):
        ropt.BatchedLBFGS(1, 2, ropt.LBFGSConfig(alphas=(1e-10,)), dtype=torch.float16)

    lcfg = ropt.LBFGSConfig()
    acfg = ropt.ALMConfig()
    with pytest.raises(AttributeError):
        setattr(lcfg, "history_size", 0)
    with pytest.raises(AttributeError):
        setattr(acfg, "rho_init", -1.0)
    bad_alphas: object = {0.5: "bad"}
    with pytest.raises(TypeError):
        ropt.LBFGSConfig(alphas=bad_alphas)

    opt16 = ropt.BatchedLBFGS(1, 1, ropt.LBFGSConfig(max_step_inf=200.0), dtype=torch.float16)
    xb16 = torch.tensor([[65408.0]], dtype=torch.float16)
    opt16.step_(xb16, lambda x: -20000.0 * torch.tanh((x[:, 0] - 65408.0) / 128.0))
    assert torch.all(torch.isfinite(xb16))

    opt_a = ropt.BatchedLBFGS(1, 2, ropt.LBFGSConfig(alphas=(1.0,)), dtype=torch.float64)
    xb = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    f_ret = opt_a.step_(xb, lambda x: (x[:, 0] + 10.0).pow(2), project_fn=lambda x: xb.copy_(x + 5.0))
    assert xb.tolist() == [[0.0, 0.0]] and f_ret.tolist() == [100.0]
    assert float(opt_a.s_hist.abs().max()) == 0.0 and float(opt_a.y_hist.abs().max()) == 0.0

    with pytest.raises(ValueError, match="require gradients"):
        opt_a.step_(torch.zeros(1, 2, dtype=torch.float64, requires_grad=True), lambda x: x.pow(2).sum(-1))

    f_prom = opt_a.step_(torch.ones(1, 2, dtype=torch.float64), lambda x: x.pow(2).sum(-1).to(torch.float16))
    assert f_prom.dtype == torch.float64

    def _mut_loss(z: torch.Tensor) -> torch.Tensor:
        out = (z - 0.5).pow(2).sum(-1)
        if not z.requires_grad:
            z.fill_(999.0)
        return out

    xm = torch.zeros(1, 2, dtype=torch.float64)
    opt_a.step_(xm, _mut_loss, project_fn=lambda z: z.clamp(-1.0, 1.0))
    assert float(xm.abs().max()) <= 1.0

    bad_obj: object = "not_callable"
    with pytest.raises(TypeError):
        ropt.solve_batched_alm(torch.empty((0, 2)), bad_obj, None)
    bad_proj: object = lambda x: None
    with pytest.raises(ValueError, match="project_fn"):
        ropt.solve_batched_alm(
            torch.ones((1, 2)),
            lambda x: x.sum(-1),
            None,
            project_fn=bad_proj,
        )


def test_optim_r2_atomic_apply_load_state_sync_fp16_alm_and_unclamped_knots() -> None:
    import warnings

    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        kv_unc = np.array(
            [-1e220, -1e220, -1e220, -1.0, 0.0, 1e-95, 1.0, 10.0, 10.0, 10.0], dtype=np.float64
        )
        b_unc = ropt.ConvexHullBounds(kv_unc, 3, [-1.0], [1.0], [1.0], [1.0], dtype=torch.float64)
    assert len(ws) == 0
    assert np.all(np.isfinite(b_unc._bez_mat_f64))
    np.testing.assert_allclose(b_unc._bez_mat_f64.sum(axis=-1), 1.0, atol=1e-13, rtol=0)

    kv_a = np.array([0.0, 0.0, 0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    kv_b = np.array([0.0, 0.0, 0.0, 0.0, 0.1, 2.9, 3.0, 3.0, 3.0, 3.0], dtype=np.float64)
    ba = ropt.ConvexHullBounds(kv_a, 3, [-5.0], [5.0], [10.0], [5.0], dtype=torch.float64)
    bb = ropt.ConvexHullBounds(kv_b, 3, [-5.0], [5.0], [10.0], [5.0], dtype=torch.float64)
    ba.load_state_dict(bb.state_dict())
    assert ba.param_span == bb.param_span == 3.0
    cp_s = torch.tensor([[[0.0], [0.5], [1.5], [2.0], [2.5], [3.0]]], dtype=torch.float64)
    w_s = torch.tensor([[1.0, 1.2, 0.9, 1.2, 0.9, 1.0]], dtype=torch.float64)
    va = ba.violations(cp_s, 3.0, w_s)
    vb = bb.violations(cp_s, 3.0, w_s)
    for key in vb:
        assert torch.equal(va[key], vb[key])

    b_at = ropt.ConvexHullBounds(
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]), 2, [-1e5], [1e5], [1e5], [1e5], dtype=torch.float64
    )
    with pytest.raises(ValueError, match="overflows"):
        b_at.to(torch.float16)
    assert b_at.D1.dtype == torch.float64
    assert b_at.q_upper.dtype == torch.float64
    assert b_at.q_upper.tolist() == [1e5]
    assert b_at._bez_mat.dtype == torch.float64

    alm1 = ropt.AugmentedLagrangianState(
        1, 1, ropt.ALMConfig(rho_init=0.01, rho_max=1.0, mu_max=10.0), dtype=torch.float16
    )
    p1 = alm1.penalty(torch.tensor([[1000.0]], dtype=torch.float16))
    alm2 = ropt.AugmentedLagrangianState(
        1, 1, ropt.ALMConfig(rho_init=1.0, rho_max=1.0, mu_max=10.0), dtype=torch.float16
    )
    p2 = alm2.penalty(torch.tensor([[300.0]], dtype=torch.float16))
    assert p1.dtype == torch.float16 and abs(float(p1[0]) - 5000.0) < 20.0
    assert p2.dtype == torch.float16 and abs(float(p2[0]) - 45000.0) < 50.0

    with pytest.raises(ValueError):
        ropt.solve_batched_alm(
            torch.empty((0, 2), dtype=torch.float16),
            lambda x: x.sum(-1),
            None,
            alm_cfg=ropt.ALMConfig(rho_init=1e-8),
        )
    with pytest.raises(ValueError):
        ropt.BatchedLBFGS(1, 2, ropt.LBFGSConfig(max_step_inf=1e-10), dtype=torch.float16)

    out16 = ropt.ConvexHullBounds.scale_derivatives(
        torch.ones((1, 1, 3, 1), dtype=torch.float16),
        torch.tensor([1e-5], dtype=torch.float16),
        param_span=1e-5,
    )
    assert out16.dtype == torch.float16 and torch.all(torch.isfinite(out16))
    torch.testing.assert_close(out16, torch.ones_like(out16), atol=5e-3, rtol=5e-3)

    b_bc = ropt.ConvexHullBounds(
        np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]), 3, [-1.0], [1.0], [2.0], [4.0], dtype=torch.float64
    )
    v_bc = b_bc.violations(
        torch.ones((1, 4, 1), dtype=torch.float64),
        torch.ones((2, 3), dtype=torch.float64),
        torch.ones((2, 3, 4), dtype=torch.float64),
    )
    assert v_bc["vel"].shape == (2, 3, 3)
    v_bc2 = b_bc.violations(
        torch.ones((4, 1), dtype=torch.float64),
        torch.ones((4, 1, 1), dtype=torch.float64),
    )
    assert v_bc2["vel"].shape == (4, 3)

    if torch.backends.mps.is_available():
        prev_det = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            kv_m = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
            bm = ropt.ConvexHullBounds(
                kv_m, 3, [-1.5], [1.5], [3.0], [8.0], j_max=[25.0], dtype=torch.float32, device="mps"
            )
            cpm = torch.linspace(-0.5, 0.5, 5, dtype=torch.float32, device="mps").view(1, 5, 1).requires_grad_(True)
            wm = torch.ones((1, 5), dtype=torch.float32, device="mps", requires_grad=True)
            sum(v.sum() for v in bm.violations(cpm, 1.5, wm).values()).backward()
            assert cpm.grad is not None and torch.all(torch.isfinite(cpm.grad))
            assert wm.grad is not None and torch.all(torch.isfinite(wm.grad))
        finally:
            torch.use_deterministic_algorithms(prev_det)


_DEVICES = [
    "cpu",
    pytest.param("mps", marks=[
        pytest.mark.requires_capability("mps"),
        pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable"),
    ]),
    pytest.param("cuda", marks=[
        pytest.mark.requires_capability("cuda"),
        pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
    ]),
]


@pytest.mark.parametrize("device", _DEVICES)
def test_translated_polynomial_derivative_bounds(device: str) -> None:
    knots = [0.0] * 4 + [0.3, 0.7] + [1.0] * 4
    bounds = ropt.ConvexHullBounds(
        knots, 3, [-2e4], [2e4], [0.0], [0.0], j_max=[16.9], dtype=torch.float32, device=device
    )
    x = torch.tensor([0, 0.1, 0.2, 0.5, 0.8, 1], dtype=torch.float32, device=device)[:, None] + 10000
    # Subtract after quantization so the two curves differ by exactly a translation.
    for cp in (x, torch.full_like(x, 10000)):
        ref = bounds.derivative_ctrlpts(cp - 10000)
        violations = bounds.violations(cp)
        for key, actual, expected in zip(
            ("vel", "acc", "jerk"), bounds.derivative_ctrlpts(cp), ref, strict=True
        ):
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-6)
            limit = 16.9 if key == "jerk" else 0.0
            torch.testing.assert_close(
                violations[key], expected.abs().flatten() - limit, atol=2e-5, rtol=2e-6
            )
    assert bounds.violations(x)["jerk"].max() > 0


def test_alm_diagnostics_fixed_budget_infeasible_solution() -> None:
    x = torch.tensor([[0.0], [1.0]], dtype=torch.float64)

    def objective(z):
        return 0.5 * (z[:, 0] - 4.0).square()

    def constraints(z):
        return z - 1.0

    baseline, timing = ropt.solve_batched_alm(x, objective, constraints)
    assert set(timing) == {"capture_ms", "solve_ms", "total_inner_steps"}
    result, info = ropt.solve_batched_alm(x, objective, constraints, feasibility_tol=1e-6)
    assert torch.equal(result, baseline)
    torch.testing.assert_close(result, torch.full_like(x, 1.1875))
    d = info["diagnostics"]
    torch.testing.assert_close(d["max_violation"], result[:, 0] - 1)
    assert d["finite"].all() and not d["feasible"].any()
    assert d["budget_exhausted"].all() and not d["convergence_known"].any()


def test_alm_diagnostics_raw_mixed_rows_and_invalid_values() -> None:
    x = torch.tensor([[0.0], [0.25], [0.5], [1.0], [2.0], [float("nan")]], requires_grad=True)

    def constraints(z):
        return torch.cat([z, torch.where(z == 1, -torch.inf, -1.0)], dim=1)

    _, info = ropt.solve_batched_alm(
        x, lambda z: 1 / (z[:, 0] - 2), constraints,
        alm_cfg=ropt.ALMConfig(outer_iters=1, inner_iters=0, normalize_residuals=True),
        feasibility_tol=0.25,
    )
    d = info["diagnostics"]
    assert all(t.shape == (6,) and t.device == x.device and not t.requires_grad for t in d.values())
    assert d["finite"].tolist() == [True, True, True, False, False, False]
    assert d["feasible"].tolist() == [True, True, False, False, False, False]
    assert d["max_violation"].tolist() == [0, 0.25, 0.5, math.inf, 2, math.inf]


@pytest.mark.parametrize("batch", [0, 2])
@pytest.mark.parametrize("unconstrained", [True, False])
def test_alm_diagnostics_empty_constraints(batch, unconstrained) -> None:
    def objective(z):
        assert batch
        return z.sum(dim=1)

    _, info = ropt.solve_batched_alm(
        torch.zeros(batch, 1), objective, None if unconstrained else lambda z: z[:, :0],
        alm_cfg=ropt.ALMConfig(inner_iters=0), feasibility_tol=0,
    )
    d = info["diagnostics"]
    assert all(t.shape == (batch,) for t in d.values())
    assert d["feasible"].all() and not d["max_violation"].any()


@pytest.mark.parametrize("tol", [-1, math.nan, math.inf, True])
def test_alm_diagnostics_invalid_tolerance(tol) -> None:
    with pytest.raises((ValueError, TypeError), match="feasibility_tol"):
        ropt.solve_batched_alm(torch.zeros(0, 1), lambda z: z[:, 0], feasibility_tol=tol)


def test_alm_diagnostics_mixed_after_iterations() -> None:
    result, info = ropt.solve_batched_alm(
        torch.tensor([[-1.0], [1.0]], dtype=torch.float64),
        lambda z: 0.5 * (z[:, 0].abs() - 4).square(),
        lambda z: z - 1,
        feasibility_tol=1e-6,
    )
    torch.testing.assert_close(result[:, 0], result.new_tensor([-4.0, 1.1875]))
    assert info["diagnostics"]["feasible"].tolist() == [True, False]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("tol", [
    1 - 2**-24, 1 - 2**-26, math.nextafter(1.0, 0.0), 1.0,
    math.nextafter(1.0, math.inf), 1 + 2**-23, 1e100,
])
def test_alm_diagnostics_fp32_threshold(device, tol) -> None:
    residuals = [1 - 2**-24, 1.0, 1 + 2**-23]
    x = torch.tensor(residuals, dtype=torch.float32, device=device)[:, None]
    _, info = ropt.solve_batched_alm(
        x, lambda z: z[:, 0].square(), lambda z: z,
        alm_cfg=ropt.ALMConfig(outer_iters=1, inner_iters=0), feasibility_tol=tol,
    )
    assert info["diagnostics"]["feasible"].tolist() == [r <= tol for r in residuals]


@pytest.mark.parametrize("jerk", [False, True])
def test_rational_repeated_knot_directional_derivatives(jerk: bool) -> None:
    knots = [0.0] * 4 + [0.375] * 3 + [1.0] * 4
    bounds = ropt.ConvexHullBounds(
        knots, 3, [-3.0], [3.0], [1.0], [2.0],
        j_max=[4.0] if jerk else None, dtype=torch.float64,
    )
    rng = np.random.default_rng(237)
    cp = torch.from_numpy(rng.normal(size=(7, 1))).requires_grad_()
    log_w = torch.from_numpy(rng.uniform(-0.4, 0.4, 7)).requires_grad_()
    duration = torch.tensor(1.7, dtype=torch.float64, requires_grad=True)
    inputs = (cp, log_w, duration)

    def evaluate(c, u, t):
        g = bounds.violations(c, t, u.exp())
        return torch.cat([g[k] for k in ("vel", "acc", "jerk") if k in g])

    values = evaluate(*inputs)
    cot = torch.from_numpy(rng.normal(size=values.shape))
    grads = torch.autograd.grad(values @ cot, inputs)
    for arg, grad in zip(inputs, grads, strict=True):
        direction = torch.as_tensor(rng.standard_normal(arg.shape))
        # Central difference near eps**(1/3) on this untied fixture.
        h = 6e-6
        plus, minus = [
            evaluate(*(x + step * direction if x is arg else x for x in inputs))
            for step in (h, -h)
        ]
        fd = ((plus - minus) @ cot) / (2 * h)
        torch.testing.assert_close((grad * direction).sum(), fd, rtol=2e-8, atol=2e-8)


def test_rational_arithmetic_masks_nonfinite_operands_and_overflow() -> None:
    from rtgeomdl.optim.bounds import _safe_mul, _safe_pos_div

    inf = float("inf")
    largest = torch.finfo(torch.float64).max
    for op, rhs in [
        (_safe_mul, [0.0, inf, 2.0, 3.0]),
        (_safe_pos_div, [1.0, inf, 0.5, 3.0]),
    ]:
        a = torch.tensor([inf, 1.0, largest, 6.0], dtype=torch.float64, requires_grad=True)
        b = torch.tensor(rhs, dtype=torch.float64, requires_grad=True)
        result, valid = op(a, b)
        assert valid.tolist() == [False, False, False, True]
        assert result.tolist() == [0.0, 0.0, 0.0, 18.0 if op is _safe_mul else 2.0]
        for grad in torch.autograd.grad(result.sum(), (a, b)):
            assert grad[:3].tolist() == [0.0] * 3


@pytest.mark.parametrize("device", _DEVICES)
def test_alm_session_independent_replays(device):
    obstacle = torch.tensor([-10.0], device=device)
    a = torch.tensor([[9.0, 7.0], [float("nan"), 0.0]], device=device)
    b = torch.tensor([[0.8, -1.4], [1.5, 0.4]], device=device, requires_grad=True)

    def objective(x):
        return (x - 0.25).square().sum(1)

    def constraints(x):
        return x[:, :1] - obstacle

    cfg = ropt.ALMConfig(outer_iters=3, inner_iters=2, reset_lbfgs_on_outer=False)
    session = ropt.BatchedALMSession(
        a, objective, constraints, alm_cfg=cfg, use_cuda_graph=True, feasibility_tol=0.01
    )
    if device == "cuda":
        with pytest.raises(RuntimeError, match="capture"):
            session.replay(a)
    session.warmup()
    session.capture()
    out_a, info = session.replay(a)
    assert info == {} and not session.diagnostics()["finite"][1]
    assert session.alm.mu[0, 0] > 0 and session.alm.rho[0, 0] > cfg.rho_init
    assert session.opt.s_hist[0].abs().max() > 0
    saved_a = out_a.clone()
    obstacle.fill_(0.1)
    session.capture()
    events = None
    if device == "cuda":
        events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
    out_b, info = session.replay(b, compute_diagnostics=True, timing_events=events)
    if events is not None:
        events[1].synchronize()
        assert events[0].elapsed_time(events[1]) > 0
    assert session.capture_count == int(device == "cuda")
    assert torch.isfinite(out_b).all()
    assert not out_b.requires_grad
    torch.testing.assert_close(out_a, saved_a, equal_nan=True, rtol=0, atol=0)
    fresh, ref = ropt.solve_batched_alm(
        b, objective, constraints, alm_cfg=cfg, feasibility_tol=0.01
    )
    assert torch.equal(out_b, fresh)
    for key, value in ref["diagnostics"].items():
        assert torch.equal(info["diagnostics"][key], value)


def test_alm_session_validation_projection_and_empty():
    x = torch.zeros(2, 1)
    session = ropt.BatchedALMSession(
        x, lambda z: z[:, 0], project_fn=lambda z: z.clamp(-1, 1),
        alm_cfg=ropt.ALMConfig(inner_iters=0),
    )
    with pytest.raises(RuntimeError, match="replay"):
        session.diagnostics()
    for bad in (x.T, x.double(), x.to("meta")):
        with pytest.raises(ValueError, match="x_init"):
            session.replay(bad)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16), pytest.raises(RuntimeError, match="autocast"):
        session.replay(x)
    with torch.inference_mode(), pytest.raises(RuntimeError, match="inference_mode"):
        session.replay(x)
    assert torch.equal(session.replay(x + 3)[0], x + 1)
    empty = ropt.BatchedALMSession(x[:0], lambda z: pytest.fail("empty callback"))
    assert empty.replay(x[:0], compute_diagnostics=True)[1]["diagnostics"]["finite"].numel() == 0


@pytest.mark.parametrize("device", _DEVICES)
def test_bounds_warm_buffers_and_dense_session_safety(device, monkeypatch):
    # One cubic rational Bezier span. Exercise snapshot promotion even on MPS.
    bounds = ropt.ConvexHullBounds(
        _clamped_uniform_knots(4, 3), 3, [-1.0], [1.0], [1.0], [2.0],
        j_max=[6.0], device=device, dtype=torch.float16,
    )
    bounds.warm_buffers(device, torch.float32)
    assert ("D1", bounds.D1.device, torch.float32) in bounds._exact_cache
    weights = torch.tensor([1.0, 1.05, 0.98, 1.02], device=device)
    x = torch.tensor([[-0.3, -0.2, 0.1, 0.3], [4.0, 4.1, 4.2, 4.3]], device=device)
    duration = 2.0

    def constraints(z):
        return torch.cat(tuple(bounds.violations(z.unsqueeze(-1), duration, weights).values()), -1)

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected NumPy conversion after warm_buffers")

    with monkeypatch.context() as m:
        m.setattr(ropt.bounds, "_to_f64_numpy", unexpected)
        m.setattr(torch, "from_numpy", unexpected)
        session = ropt.BatchedALMSession(
            x, lambda z: z.square().mean(1), constraints,
            alm_cfg=ropt.ALMConfig(outer_iters=2, inner_iters=1), use_cuda_graph=True,
        )
        session.capture()
        session.replay(-x)
        result, info = session.replay(x, compute_diagnostics=True)
        violations = bounds.violations(result.unsqueeze(-1), duration, weights)

    # Independent Bernstein polynomials and quotient derivatives in FP64.
    u = np.linspace(0.0, 1.0, 1024)
    t = np.polynomial.Polynomial([0, 1])
    basis = [math.comb(3, i) * t**i * (1 - t)**(3-i) for i in range(4)]
    w = weights.cpu().double().numpy()
    den = sum(v * p for v, p in zip(w, basis))
    dense = []
    for row in result.cpu().double().numpy():
        num = sum(v * p for v, p in zip(row * w, basis))
        derivs = []
        for k in range(4):
            value = num.deriv(k)(u)
            for j in range(1, k + 1):
                value -= math.comb(k, j) * den.deriv(j)(u) * derivs[k - j]
            derivs.append(value / den(u))
        dense.append([np.max(np.abs(d)) / duration**k for k, d in enumerate(derivs)])
    residual = np.array(dense) - [1, 1, 2, 6]
    hull = np.stack([violations[k].amax(1).cpu().numpy() for k in ("pos", "vel", "acc", "jerk")], 1)
    # Position extrema here are endpoints. The single subtraction of the
    # limit rounds to FP32 in violations. Keep derivative checks in FP64.
    np.testing.assert_array_equal(residual[:, 0].astype(np.float32), hull[:, 0])
    assert np.all(residual[:, 1:] <= hull[:, 1:])
    assert (residual <= 0).all(1).tolist() == [True, False]
    assert info["diagnostics"]["feasible"].tolist() == [True, False]


@pytest.mark.parametrize("size", [1, 4])
def test_history_shift_preserves_rejected_rows_and_storage(size):
    opt = ropt.BatchedLBFGS(3, 2, ropt.LBFGSConfig(history_size=size), dtype=torch.float64)
    histories = (opt.s_hist, opt.y_hist, opt.rho_hist, opt.valid_hist)
    pointers = [h.data_ptr() for h in histories]
    opt.has_prev.fill_(True)
    for h in histories:
        h.copy_(torch.arange(h.numel()).reshape_as(h) % 2)
    # Positive curvature, negative curvature and an invalid row respectively.
    x = torch.tensor([[1., 2.], [1., 2.], [float("nan"), 1.]], dtype=torch.float64)
    g = torch.tensor([[2., 3.], [-2., -3.], [0., 0.]], dtype=torch.float64)
    expected = [h.clone() for h in histories]
    for ref, head in zip(expected, (x[0], g[0], 1 / 8, True), strict=True):
        ref[0, 1:] = ref[0, :-1].clone()
        ref[0, 0] = head
    opt._update_history_(x, g, torch.isfinite(x).all(1))
    for got, ref, ptr in zip(histories, expected, pointers, strict=True):
        assert got.data_ptr() == ptr and torch.equal(got, ref)


@pytest.mark.parametrize("normalize", [False, True])
def test_penalty_cache_mutation_and_backward(normalize):
    cfg = ropt.ALMConfig(normalize_residuals=normalize, rho_init=3.0)
    state = ropt.AugmentedLagrangianState(2, 3, cfg, dtype=torch.float64)
    cache = (state._mu_over_rho, state._half_rho)
    g = torch.linspace(-0.7, 1.1, 18, dtype=torch.float64).view(6, 3).requires_grad_()
    for step in range(4):
        if step == 1:
            state.update_(g[:2].detach().abs())
        elif step == 2:
            state.mu.fill_(1.5)
            state.rho[1].fill_(5.0)
        elif step == 3:
            state.reset_()
        mu = state.mu.repeat_interleave(3, dim=0)
        rho = state.rho.repeat_interleave(3, dim=0)
        scaled = g * (1 / math.sqrt(3)) if normalize else g
        ref = 0.5 * rho[:, 0] * F.relu(scaled + mu / rho).square().sum(-1)
        got = state.penalty(g)
        torch.testing.assert_close(got, ref, atol=0, rtol=0)
        assert torch.autograd.gradcheck(state.penalty, (g,))
        if step == 1:
            state.reset_()
        torch.testing.assert_close(torch.autograd.grad(got.sum(), g), torch.autograd.grad(ref.sum(), g))
    assert cache[0] is state._mu_over_rho and cache[1] is state._half_rho


def test_lbfgs_cached_gamma_and_two_loop_reference():
    cfg = ropt.LBFGSConfig(history_size=3, max_step_inf=float("inf"))
    opt = ropt.BatchedLBFGS(2, 5, cfg, dtype=torch.float64)
    rng = torch.Generator().manual_seed(321)
    for i in range(7):
        x = torch.randn(2, 5, generator=rng, dtype=torch.float64)
        g = x * torch.arange(1, 6)
        opt._update_history_(x, g, torch.tensor([True, i != 4]))
        s, y = opt.s_hist[:, 0], opt.y_hist[:, 0]
        gamma = torch.where(opt.valid_hist[:, 0], (s*y).sum(1) / y.square().sum(1), 1.0)
        torch.testing.assert_close(opt._gamma, gamma, rtol=0, atol=0)
        # Independently build the inverse Hessian from oldest to newest.
        eye = torch.eye(5, dtype=x.dtype)
        h = gamma[:, None, None] * eye
        for j in reversed(range(opt.m)):
            u = opt.s_hist[:, j, :, None]
            v = opt.y_hist[:, j, :, None]
            rho = opt.rho_hist[:, j, None, None]
            left = eye - rho * u @ v.mT
            h = left @ h @ left.mT + rho * u @ u.mT
        d, dg = opt._compute_direction(g)
        torch.testing.assert_close(d, -(h @ g[..., None]).squeeze(-1), rtol=1e-13, atol=1e-14)
        torch.testing.assert_close(dg, (d * g).sum(1))
    opt.reset_()
    assert torch.equal(opt._gamma, torch.ones_like(gamma))


@pytest.mark.parametrize("name", ["_safe_mul", "_safe_pos_div"])
def test_safe_broadcast_gradcheck_and_no_grad(name):
    op = getattr(ropt.bounds, name)
    a = torch.tensor([[0.5], [-1.75]], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([0.25, 1.5, 3.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x, y: op(x, y)[0], (a, b))
    assert torch.autograd.gradgradcheck(lambda x, y: op(x, y)[0], (a, b))
    extreme = torch.tensor([0., 1e308, 1e-300, float("nan")], dtype=a.dtype, requires_grad=True)
    rhs = torch.tensor([float("inf"), 2., 0., 1.], dtype=a.dtype, requires_grad=True)
    val, ok = op(extreme, rhs)
    with torch.no_grad():
        torch.testing.assert_close(op(extreme, rhs), (val, ok))
    assert (val[~ok] == 0).all()
    for grad in torch.autograd.grad(val.sum(), (extreme, rhs)):
        assert (grad[~ok] == 0).all()


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("margin", [False, True])
def test_combined_bounds_broadcast_and_gradients(device, margin):
    b = ropt.ConvexHullBounds(
        _clamped_uniform_knots(6, 3), 3, [-2.], [2.], [3.], [7.], j_max=[10.],
        device=device, dtype=torch.float32,
    )
    cp = torch.linspace(-.3, .7, 12, device=device).reshape(2, 6, 1).requires_grad_()
    w = torch.tensor([1., 1.1, .9, .98, 1.05, 1.], device=device, requires_grad=True)
    t = torch.tensor([1.2, 2.3], device=device, requires_grad=True)
    got = b.violations_and_energy(cp, t, w, rational_safety_margin=margin)
    ref = (b.violations(cp, t, w.expand(2, 6), rational_safety_margin=margin),
           b.smoothness_energy(cp, t))
    torch.testing.assert_close(got, ref)

    def gradients(pair):
        violations, energies = pair
        loss = sum(v.sum() for v in (*violations.values(), *energies))
        return torch.autograd.grad(loss, (cp, t, w))

    torch.testing.assert_close(gradients(got), gradients(ref), atol=2e-4, rtol=2e-5)
    for duration in (2., torch.tensor([0., -2.], device=device)):
        torch.testing.assert_close(
            b.violations_and_energy(cp, duration),
            (b.violations(cp, duration), b.smoothness_energy(cp, duration)), equal_nan=True,
        )


def test_combined_bounds_gradcheck_and_weight_only_axes():
    bounds = ropt.ConvexHullBounds(
        _clamped_uniform_knots(5, 3), 3, [-2.], [2.], [3.], [7.], dtype=torch.float32,
    )
    cp = torch.tensor([-.32, .11, .26, -.19, .41], dtype=torch.float64).view(5, 1).requires_grad_()
    t = torch.tensor(1.6, dtype=torch.float64, requires_grad=True)
    w = torch.tensor([[1., 1.1, .92, .95, 1.03]], dtype=torch.float64, requires_grad=True)

    def evaluate(x, duration, weights):
        v, energy = bounds.violations_and_energy(x, duration, weights)
        return (*v.values(), *energy)

    assert torch.autograd.gradcheck(evaluate, (cp, t, w))
    for margin in (True, False):
        weights = w.expand(3, 5)
        got = bounds.violations_and_energy(cp.float(), 2., weights, rational_safety_margin=margin)
        expected = (
            bounds.violations(cp.float().expand(3, 5, 1), 2., weights, rational_safety_margin=margin),
            bounds.smoothness_energy(cp.float(), 2.),
        )
        torch.testing.assert_close(got, expected)


def _assert_fullgraph(fn, inputs, backend):
    def evaluate(f):
        outputs = f(*inputs)
        loss = sum(v.sum() for v in torch.utils._pytree.tree_leaves(outputs))
        return outputs, torch.autograd.grad(loss, inputs)

    try:
        expected = evaluate(fn)
        actual = evaluate(torch.compile(fn, backend=backend, fullgraph=True))
        torch.testing.assert_close(actual, expected)
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("scaled", [False, True])
def test_bounds_fullgraph(device, backend, rational, scaled):
    dtype = torch.float32 if device == "mps" else torch.float64
    bounds = ropt.ConvexHullBounds(
        _clamped_uniform_knots(5, 3), 3, [-2.], [2.], [3.], [7.], j_max=[10.],
        device=device, dtype=torch.float32,
    )
    bounds.warm_buffers(device, dtype)
    inputs = [torch.arange(10, device=device, dtype=dtype).cos().reshape(2, 5, 1).requires_grad_()]
    if scaled:
        inputs.append(torch.tensor([1.2, 2.3], device=device, dtype=dtype, requires_grad=True))
    if rational:
        inputs.append(torch.tensor([1., 1.1, .92, .95, 1.03], device=device, dtype=dtype, requires_grad=True))

    def evaluate(cp, *args):
        duration = args[0] if scaled else 1.0
        weights = args[-1] if rational else None
        return (
            bounds.derivative_ctrlpts(cp, duration),
            bounds.smoothness_energy(cp, duration),
            bounds.violations(cp, duration, weights),
            bounds.violations_and_energy(cp, duration, weights),
        )

    _assert_fullgraph(evaluate, inputs, backend)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_fit_layer_bounds_fullgraph(device, backend):
    import rtgeomdl as rt

    dtype = torch.float32 if device == "mps" else torch.float64
    knots = _clamped_uniform_knots(5, 3)
    plan = rt.CurveLsqDiffPlan(np.linspace(0., 1., 12), knots, 3, 5)
    layer = rtt.NurbsCurveLayer(
        knots, 3, np.linspace(0., 1., 5), deriv_order=2, device=device, dtype=dtype,
    )
    bounds = ropt.ConvexHullBounds(knots, 3, [-2.], [2.], [3.], [7.], device=device, dtype=dtype)
    x = torch.arange(24, device=device, dtype=dtype).cos().reshape(2, 12, 1).requires_grad_()

    def pipeline(points):
        cp = rtt.fit_curve_lsq_with_plan(points, plan)
        samples = layer(cp)
        return samples, bounds.violations_and_energy(samples[..., 0, :])

    _assert_fullgraph(pipeline, (x,), backend)


def test_safe_square_mask_and_higher_derivatives():
    square = ropt.bounds._safe_square
    x = torch.tensor([0., -2., 3.5], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a: square(a)[0], (x,))
    assert torch.autograd.gradgradcheck(lambda a: square(a)[0], (x,))
    bad = torch.tensor([1e308, float("nan"), float("inf")], dtype=x.dtype, requires_grad=True)
    val, ok = square(bad)
    assert not ok.any()
    assert torch.equal(val, torch.zeros_like(val))
    grad, = torch.autograd.grad(val, bad, torch.full_like(val, float("nan")))
    assert torch.equal(grad, torch.zeros_like(grad))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_bounds_changing_duration_fullgraph(device, backend):
    dtype = torch.float32 if device == "mps" else torch.float64
    b = ropt.ConvexHullBounds(
        _clamped_uniform_knots(5, 3), 3, [-2.], [2.], [3.], [7.], j_max=[10.],
        device=device, dtype=dtype,
    )
    p = torch.arange(5, device=device, dtype=dtype).cos()[:, None]
    w = torch.tensor([1., 1.1, .92, .95, 1.03], device=device, dtype=dtype)
    try:
        compiled = torch.compile(b.violations_and_energy, backend=backend, fullgraph=True)
        for t in (1., 2., p.new_tensor(1.25), 3., 2, 4):
            torch.testing.assert_close(compiled(p, t, w), b.violations_and_energy(p, t, w))
        for t in (0., -1., math.inf, -math.inf, math.nan):
            with pytest.raises(ValueError):
                b.violations_and_energy(p, t, w)
            with pytest.raises((ValueError, torch._dynamo.exc.Unsupported), match="duration|Observed exception"):
                compiled(p, t, w)
            tensor = p.new_tensor(t)
            actual = compiled(p, tensor, w)
            torch.testing.assert_close(actual, b.violations_and_energy(p, tensor, w), equal_nan=True)
            assert all(((actual[0][k] > 0) | actual[0][k].isnan()).all() for k in ("vel", "acc", "jerk"))
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("device", _DEVICES)
def test_weight_span_inductor(device):
    dtype = torch.float32 if device == "mps" else torch.float64
    b = ropt.ConvexHullBounds(
        _clamped_uniform_knots(5, 3), 3, [-2.], [2.], [3.], [7.], device=device, dtype=dtype,
    )
    p = torch.zeros((5, 1), device=device, dtype=dtype)
    info = torch.finfo(dtype)
    w = torch.tensor(
        [[1., 1.1, .92, .95, 1.03], [info.tiny, 1., 1., 1., info.max]]
        + [[bad, 1., 1., 1., 1.] for bad in (0., -0., -1., math.inf, math.nan)],
        device=device, dtype=dtype, requires_grad=True,
    )

    def span(weights):
        return b.violations(p, 1., weights, rational_safety_margin=False)["w_span"]

    try:
        actual = torch.compile(span, backend="inductor", fullgraph=True)(w)
        expected = w.new_tensor([
            math.log(1.1 / .92) - .25, math.log(info.max) - math.log(info.tiny) - .25,
            1., 1., 2., math.inf, math.nan,
        ])
        torch.testing.assert_close(actual.flatten(), expected, equal_nan=True)
        grad, = torch.autograd.grad(actual[:2].sum(), w)
        torch.testing.assert_close(grad[:2], w.new_tensor([
            [0., 1 / 1.1, -1 / .92, 0., 0.], [-1 / info.tiny, 0., 0., 0., 1 / info.max],
        ]))
        if device == "cpu":
            def step(weights):
                return b.violations(p, 1., weights, rational_safety_margin=False)["w_step"]

            for fn in (span, step):
                assert torch.autograd.gradcheck(fn, (w[:1],))
                assert torch.autograd.gradgradcheck(fn, (w[:1],))
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("device", _DEVICES)
def test_weight_log_precision(device):
    b = ropt.ConvexHullBounds(
        _clamped_uniform_knots(5, 3), 3, [-2.], [2.], [3.], [7.], device=device, dtype=torch.float32,
    )
    p = torch.zeros((5, 1), device=device, dtype=torch.float32)
    rows = []
    for scale in (1e30, 1e-30):
        rows.extend([
            [scale * math.exp(i * .250002 / 4) for i in range(5)],
            [scale * (1 + i * 5e-7) for i in range(5)],
            [scale * math.exp(i * .080002) for i in range(5)],
        ])
    info = torch.finfo(p.dtype)
    rows.append([info.tiny, 1., 1., 1., info.max])
    w = p.new_tensor(rows, requires_grad=True)
    ref = w.detach().cpu().double()
    span = (ref[:, -1] / ref[:, 0]).log() - .25
    step = (ref[:, 1:] / ref[:, :-1]).log() - .08

    def evaluate(weights):
        out = b.violations(p, 1., weights, rational_safety_margin=False)
        return out["w_span"].flatten(), out["w_step"]

    try:
        for fn in (evaluate, torch.compile(evaluate, backend="inductor", fullgraph=True)):
            actual, adjacent = fn(w)
            torch.testing.assert_close(actual[:-1].cpu().double(), span[:-1], atol=1e-7, rtol=0)
            torch.testing.assert_close(adjacent[:-1].cpu().double(), step[:-1], atol=1e-7, rtol=0)
            torch.testing.assert_close(actual[-1].cpu().double(), span[-1], atol=1e-5, rtol=1e-7)
            torch.testing.assert_close(adjacent[-1].cpu().double(), step[-1], atol=1e-5, rtol=1e-7)
            for loss in (actual.sum(), adjacent.sum()):
                grad, = torch.autograd.grad(loss, w, retain_graph=True)
                expected = w.new_tensor([[-1., 0., 0., 0., 1.]]).expand_as(w)
                torch.testing.assert_close((w * grad)[:-1], expected[:-1], atol=5e-7, rtol=5e-7)
                assert torch.isfinite(grad[-1]).all()
                torch.testing.assert_close(grad[-1, 0], w.new_tensor(-1 / info.tiny))
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("device", _DEVICES)
def test_weight_log_upper_gradient(device):
    b = ropt.ConvexHullBounds(
        _clamped_uniform_knots(5, 3), 3, [-2.], [2.], [3.], [7.], device=device, dtype=torch.float32,
    )
    p = torch.zeros((5, 1), device=device, dtype=torch.float32)
    tiny = torch.finfo(p.dtype).tiny
    highs = (1.25, 2., 3., 3.99, 4., 5.)
    w = p.new_tensor(
        [[tiny, high, 1., 1., 1.] for high in highs] + [[1e-35, 1e-20, 2e-35, 3e-35, 4e-35]],
        requires_grad=True,
    )
    seed = p.new_tensor([1.] * len(highs) + [1e-25])
    expected = p.new_tensor([1 / high for high in highs] + [1e-5])

    def evaluate(weights):
        out = b.violations(p, 1., weights, rational_safety_margin=False)
        return out["w_span"][:, 0], out["w_step"][:, 0]

    try:
        for fn in (evaluate, torch.compile(evaluate, backend="inductor", fullgraph=True)):
            for value in fn(w):
                grad, = torch.autograd.grad(value, w, seed, retain_graph=True)
                torch.testing.assert_close(grad[:, 1], expected, rtol=2e-6, atol=0)
    finally:
        torch._dynamo.reset()
