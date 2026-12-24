from __future__ import annotations

import copy
import io
import math

import numpy as np
import pytest
import rtgeomdl as rt

torch = pytest.importorskip("torch")
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt
import rtgeomdl.torch as rtt


def _available_torch_devices() -> list[torch.device]:
    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    return devices


class _CurveHeadNet(nn.Module):
    def __init__(self, in_dim: int, n_ctrl: int, dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 32),
            nn.GELU(),
        )
        self.cp_head = nn.Linear(32, n_ctrl * dim)
        self.w_head = nn.Linear(32, n_ctrl)
        self.n_ctrl = n_ctrl
        self.dim = dim

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.encoder(x)
        cp = self.cp_head(feat).view(*x.shape[:-1], self.n_ctrl, self.dim)
        w = F.softplus(self.w_head(feat)) + 0.1
        return cp, w


@pytest.mark.parametrize("device", _available_torch_devices(), ids=lambda d: d.type)
def test_torch_encoder_to_nurbs_e2e_training_grad_accum_and_partial_freeze(
    device: torch.device,
) -> None:
    torch.manual_seed(42)
    n_ctrl = 8
    degree = 3
    knots = rt.generate_uniform_knots(degree, n_ctrl)
    u_eval = np.linspace(0.0, 1.0, 48, dtype=np.float64)
    layer = rtt.NurbsCurveLayer(
        knots, degree, u_eval, deriv_order=2, dtype=torch.float32, device=device
    )

    angles = torch.linspace(0.0, math.pi, 48, device=device, dtype=torch.float32)
    target_shapes = torch.stack(
        [
            torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1),
            torch.stack([1.2 * torch.cos(angles), 0.7 * torch.sin(angles)], dim=-1),
            torch.stack([0.8 * torch.cos(angles), 1.3 * torch.sin(angles)], dim=-1),
            torch.stack([torch.cos(angles), 0.5 * torch.sin(2.0 * angles)], dim=-1),
        ],
        dim=0,
    )
    features = target_shapes[:, ::6, :].reshape(4, -1)

    net = _CurveHeadNet(features.shape[-1], n_ctrl, 2).to(device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-2, weight_decay=1e-4)

    losses: list[float] = []
    for step in range(90):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for mb in (slice(0, 2), slice(2, 4)):
            cp, w = net(features[mb])
            ders = layer(cp, w)
            pts = ders[..., 0, :]
            c2 = ders[..., 2, :]
            fit_loss = F.mse_loss(pts, target_shapes[mb])
            proj_d2 = rtt.project_curve_distance(
                target_shapes[mb][0, ::4], cp[0], knots, degree, weights=w[0], squared=True
            ).mean()
            smooth_loss = (c2.square().mean()) * 1e-4
            loss = 0.5 * (fit_loss + 0.25 * proj_d2 + smooth_loss)
            loss.backward()
            step_loss += float(loss.detach().cpu())
        grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
        assert math.isfinite(float(grad_norm))
        for p in net.parameters():
            assert p.grad is not None
            assert torch.isfinite(p.grad).all()
        if step == 0:
            assert any(float(p.grad.abs().max()) > 0.0 for p in net.encoder.parameters())
            assert float(net.w_head.weight.grad.abs().max()) > 0.0
        opt.step()
        losses.append(step_loss)

    assert all(math.isfinite(v) for v in losses)
    assert losses[-1] < 0.08 * losses[0], f"expected convergence: {losses[0]} -> {losses[-1]}"

    for p in net.encoder.parameters():
        p.requires_grad_(False)
    opt.zero_grad(set_to_none=True)
    cp_f, w_f = net(features[:2])
    loss_f = layer(cp_f, w_f)[..., 0, :].square().mean()
    loss_f.backward()
    for p in net.encoder.parameters():
        assert p.grad is None
    assert net.cp_head.weight.grad is not None and torch.isfinite(net.cp_head.weight.grad).all()
    assert net.w_head.weight.grad is not None and torch.isfinite(net.w_head.weight.grad).all()


def test_torch_surface_second_order_lbfgs_and_retain_graph() -> None:
    torch.manual_seed(7)
    ku = rt.generate_uniform_knots(3, 5)
    kv = rt.generate_uniform_knots(3, 5)
    us = np.linspace(0.0, 1.0, 9, dtype=np.float64)
    vs = np.linspace(0.0, 1.0, 9, dtype=np.float64)
    s_layer = rtt.NurbsSurfaceLayer(ku, kv, 3, 3, us, vs, grid=True, dtype=torch.float64)
    c_layer = rtt.NurbsCurveLayer(ku, 3, us, deriv_order=2, dtype=torch.float64)

    ug, vg = np.meshgrid(us, vs, indexing="ij")
    target_z = torch.tensor(
        0.35 * np.sin(math.pi * ug) * np.sin(math.pi * vg), dtype=torch.float64
    )

    grid_x = torch.linspace(0.0, 1.0, 5, dtype=torch.float64)[:, None].expand(5, 5)
    grid_y = torch.linspace(0.0, 1.0, 5, dtype=torch.float64)[None, :].expand(5, 5)
    z_param = nn.Parameter(torch.zeros((5, 5), dtype=torch.float64))
    raw_w = nn.Parameter(torch.zeros((5, 5), dtype=torch.float64))

    def _surface_loss() -> torch.Tensor:
        cp = torch.stack([grid_x, grid_y, z_param], dim=-1)
        w = F.softplus(raw_w) + 0.5
        pts = s_layer(cp, w)
        du_fd = pts[1:, :, :] - pts[:-1, :, :]
        dv_fd = pts[:, 1:, :] - pts[:, :-1, :]
        center_ders = c_layer(cp[:, 2, :], w[:, 2])
        bending = center_ders[..., 2, :].square().mean() * 1e-4
        smooth = (du_fd.square().mean() + dv_fd.square().mean()) * 1e-4
        return F.mse_loss(pts[..., 2], target_z) + smooth + bending

    init_loss = float(_surface_loss().detach())
    lbfgs = torch.optim.LBFGS([z_param, raw_w], lr=0.8, max_iter=20, line_search_fn="strong_wolfe")

    def _closure() -> torch.Tensor:
        lbfgs.zero_grad()
        loss = _surface_loss()
        loss.backward()
        return loss

    for _ in range(3):
        lbfgs.step(_closure)
    final_loss = float(_surface_loss().detach())
    assert math.isfinite(final_loss)
    assert final_loss < 0.02 * init_loss

    cp_rg = torch.stack([grid_x, grid_y, z_param.detach()], dim=-1).requires_grad_(True)
    w_rg = (F.softplus(raw_w.detach()) + 0.5).requires_grad_(True)
    out_rg = s_layer(cp_rg, w_rg)
    c_rg = c_layer(cp_rg[:, 2, :], w_rg[:, 2])
    loss_a = out_rg.square().sum()
    loss_b = c_rg[..., 2, :].square().sum()
    loss_a.backward(retain_graph=True)
    grad_a = cp_rg.grad.clone()
    loss_b.backward()
    grad_ab = cp_rg.grad.clone()

    cp_ref = cp_rg.detach().clone().requires_grad_(True)
    w_ref = w_rg.detach().clone().requires_grad_(True)
    (
        s_layer(cp_ref, w_ref).square().sum()
        + c_layer(cp_ref[:, 2, :], w_ref[:, 2])[..., 2, :].square().sum()
    ).backward()
    torch.testing.assert_close(grad_ab, cp_ref.grad, rtol=1e-12, atol=1e-12)
    assert float((grad_ab - grad_a).abs().max()) > 0.0

    t2_tgt = torch.tensor([[0.5, 0.5, 0.4]], dtype=torch.float64, requires_grad=True)
    t2_cp = cp_rg.detach().clone().requires_grad_(True)
    d2 = rtt.project_surface_distance(t2_tgt, t2_cp, ku, kv, 3, 3, squared=True)
    d2.sum().backward(retain_graph=True)
    g1 = t2_cp.grad.clone()
    d2.sum().backward()
    torch.testing.assert_close(t2_cp.grad, 2.0 * g1, rtol=1e-12, atol=1e-12)


def test_torch_amp_autocast_and_grad_scaler_tier1_and_tier2() -> None:
    torch.manual_seed(11)
    knots = rt.generate_uniform_knots(3, 8)
    u = np.linspace(0.0, 1.0, 32, dtype=np.float64)
    layer = rtt.NurbsCurveLayer(knots, 3, u, deriv_order=1, dtype=torch.float32)

    cp = nn.Parameter(torch.randn(4, 8, 3, dtype=torch.float32))
    raw_w = nn.Parameter(torch.zeros(4, 8, dtype=torch.float32))
    opt = torch.optim.Adam([cp, raw_w], lr=1e-2)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        w = F.softplus(raw_w) + 0.5
        ders = layer(cp, w)
        loss_t1 = ders[..., 0, :].square().mean() + 0.05 * ders[..., 1, :].square().mean()
    loss_t1.backward()
    assert torch.isfinite(cp.grad).all() and torch.isfinite(raw_w.grad).all()
    opt.step()

    opt.zero_grad(set_to_none=True)
    cp_t2 = torch.randn(8, 3, dtype=torch.float32, requires_grad=True)
    w_t2 = torch.ones(8, dtype=torch.float32, requires_grad=True)
    tgts = torch.randn(12, 3, dtype=torch.float32, requires_grad=True)
    scale = 65536.0
    d2_ref = rtt.project_curve_distance(tgts, cp_t2, knots, 3, weights=w_t2, squared=True).mean()
    g_ref_cp, g_ref_w, g_ref_t = torch.autograd.grad(d2_ref, (cp_t2, w_t2, tgts))

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        d2_amp = rtt.project_curve_distance(
            tgts, cp_t2, knots, 3, weights=w_t2, squared=True
        ).mean()
    scaled_loss = d2_amp.float() * scale
    g_sc_cp, g_sc_w, g_sc_t = torch.autograd.grad(scaled_loss, (cp_t2, w_t2, tgts))
    torch.testing.assert_close(g_sc_cp / scale, g_ref_cp, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(g_sc_w / scale, g_ref_w, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(g_sc_t / scale, g_ref_t, rtol=1e-2, atol=1e-2)

    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        layer_mps = rtt.NurbsCurveLayer(knots, 3, u, deriv_order=1, dtype=torch.float32, device=dev)
        cp_m = torch.randn(4, 8, 3, device=dev, dtype=torch.float32, requires_grad=True)
        w_m = (torch.rand(4, 8, device=dev, dtype=torch.float32) + 0.5).requires_grad_(True)
        with torch.autocast(device_type="mps", dtype=torch.float16):
            out_m = layer_mps(cp_m, w_m)
            loss_m = out_m.square().mean()
        (loss_m.float() * scale).backward()
        assert torch.isfinite(cp_m.grad).all() and torch.isfinite(w_m.grad).all()


def test_torch_runtime_lifecycle_compile_vmap_checkpoint_deepcopy_statedict() -> None:
    torch.manual_seed(19)
    knots = rt.generate_uniform_knots(3, 6)
    u = np.linspace(0.0, 1.0, 16, dtype=np.float64)
    c_layer = rtt.NurbsCurveLayer(knots, 3, u, deriv_order=1, dtype=torch.float64)
    s_layer = rtt.NurbsSurfaceLayer(knots, knots, 3, 3, u[:6], u[:7], grid=True, dtype=torch.float64)

    cp_c = torch.randn(6, 3, dtype=torch.float64, requires_grad=True)
    w_c = (torch.rand(6, dtype=torch.float64) + 0.5).requires_grad_(True)
    ref_c = c_layer(cp_c, w_c)
    g_ref_cp, g_ref_w = torch.autograd.grad(ref_c.square().sum(), (cp_c, w_c))

    c_copy = copy.deepcopy(c_layer)
    out_copy = c_copy(cp_c, w_c)
    torch.testing.assert_close(out_copy, ref_c, rtol=0.0, atol=0.0)

    buf = io.BytesIO()
    torch.save(c_layer.state_dict(), buf)
    buf.seek(0)
    c_loaded = rtt.NurbsCurveLayer(knots, 3, u, deriv_order=1, dtype=torch.float64)
    c_loaded.load_state_dict(torch.load(buf, weights_only=True))
    torch.testing.assert_close(c_loaded(cp_c, w_c), ref_c, rtol=0.0, atol=0.0)

    cp_ck = cp_c.detach().clone().requires_grad_(True)
    w_ck = w_c.detach().clone().requires_grad_(True)
    out_ck = ckpt.checkpoint(c_layer, cp_ck, w_ck, use_reentrant=False)
    g_ck_cp, g_ck_w = torch.autograd.grad(out_ck.square().sum(), (cp_ck, w_ck))
    torch.testing.assert_close(out_ck, ref_c, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(g_ck_cp, g_ref_cp, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(g_ck_w, g_ref_w, rtol=1e-12, atol=1e-12)

    cp_b = torch.randn(4, 6, 3, dtype=torch.float64, requires_grad=True)
    w_b = (torch.rand(4, 6, dtype=torch.float64) + 0.5).requires_grad_(True)
    vmap_out_nr = torch.func.vmap(lambda p: c_layer(p))(cp_b)
    torch.testing.assert_close(vmap_out_nr, c_layer(cp_b), rtol=1e-12, atol=1e-12)
    vmap_out_r = torch.func.vmap(lambda p, w: c_layer(p, w))(cp_b, w_b)
    torch.testing.assert_close(vmap_out_r, c_layer(cp_b, w_b), rtol=1e-12, atol=1e-12)
    g_vmap_cp, g_vmap_w = torch.autograd.grad(vmap_out_r.square().sum(), (cp_b, w_b))
    g_bat_cp, g_bat_w = torch.autograd.grad(c_layer(cp_b, w_b).square().sum(), (cp_b, w_b))
    torch.testing.assert_close(g_vmap_cp, g_bat_cp, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(g_vmap_w, g_bat_w, rtol=1e-12, atol=1e-12)

    cp_sb = torch.randn(3, 6, 6, 3, dtype=torch.float64, requires_grad=True)
    w_sb = (torch.rand(3, 6, 6, dtype=torch.float64) + 0.5).requires_grad_(True)
    vmap_s = torch.func.vmap(lambda p, w: s_layer(p, w))(cp_sb, w_sb)
    torch.testing.assert_close(vmap_s, s_layer(cp_sb, w_sb), rtol=1e-12, atol=1e-12)

    compiled_c = torch.compile(c_layer, fullgraph=True, backend="aot_eager")
    compiled_s = torch.compile(s_layer, fullgraph=True, backend="aot_eager")
    out_cc = compiled_c(cp_b, w_b)
    torch.testing.assert_close(out_cc, c_layer(cp_b, w_b), rtol=1e-12, atol=1e-12)
    g_cc_cp, g_cc_w = torch.autograd.grad(out_cc.square().sum(), (cp_b, w_b))
    torch.testing.assert_close(g_cc_cp, g_bat_cp, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(g_cc_w, g_bat_w, rtol=1e-12, atol=1e-12)
    out_cs = compiled_s(cp_sb, w_sb)
    torch.testing.assert_close(out_cs, s_layer(cp_sb, w_sb), rtol=1e-12, atol=1e-12)

    loss_h = c_layer(cp_c, w_c).square().sum()
    g1 = torch.autograd.grad(loss_h, cp_c, create_graph=True)[0]
    g2 = torch.autograd.grad(g1.square().sum(), cp_c)[0]
    assert torch.isfinite(g2).all()


def test_torch_adversarial_nan_poisoning_cusp_kink_focal_and_c_minus_1_trajectory() -> None:
    knots_c0 = np.array([0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
    cp_kink = nn.Parameter(
        torch.tensor(
            [[0.0, 0.0], [0.5, 0.0], [0.5, 0.0], [1.0, 0.0], [1.0, 1.0]],
            dtype=torch.float64,
        )
    )
    opt_k = torch.optim.Adam([cp_kink], lr=2e-2)
    for step in range(40):
        opt_k.zero_grad()
        alpha = step / 39.0
        tgt = torch.tensor(
            [[0.5, -0.2 + 0.4 * alpha], [0.5 + 0.5 * alpha, 0.5 * alpha]],
            dtype=torch.float64,
        )
        u_star, foot, dist = rtt.project_curve(tgt, cp_kink, knots_c0, 2)
        d2 = rtt.project_curve_distance(tgt, cp_kink, knots_c0, 2, squared=True)
        loss = d2.mean() + 0.1 * foot.square().mean() + 0.01 * u_star.square().mean()
        loss.backward()
        assert torch.isfinite(cp_kink.grad).all()
        opt_k.step()
        assert torch.isfinite(cp_kink).all()
        for st in opt_k.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    assert torch.isfinite(v).all()

    knots_c1 = np.array([0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
    cp_jump = nn.Parameter(
        torch.tensor(
            [[0.0, 0.0], [0.5, 0.2], [1.0, 0.0], [5.0, 0.0], [5.5, 0.2], [6.0, 0.0]],
            dtype=torch.float64,
        )
    )
    opt_j = torch.optim.Adam([cp_jump], lr=2e-2)
    for step in range(40):
        opt_j.zero_grad()
        x_pos = 1.2 + (step / 39.0) * 3.6
        tgt = torch.tensor([[x_pos, 0.0], [3.0, 0.5]], dtype=torch.float64)
        d2 = rtt.project_curve_distance(tgt, cp_jump, knots_c1, 2, squared=True)
        _, foot, _ = rtt.project_curve(tgt, cp_jump, knots_c1, 2)
        (d2.mean() + 0.1 * foot.square().mean()).backward()
        assert torch.isfinite(cp_jump.grad).all()
        opt_j.step()
        assert torch.isfinite(cp_jump).all()

    arc = rt.make_nurbs_circle(
        np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), 1.0, 0.0, math.tau
    )
    cp_f = nn.Parameter(torch.tensor(arc.ctrlpts, dtype=torch.float64))
    exact_weights = torch.tensor(arc.weights, dtype=torch.float64, requires_grad=True)
    # Opposite quadrant midpoints have known parameters and tangent directions.
    # At the center all feet are equally valid. Seed an interior branch so
    # the implicit singularity, rather than endpoint clamping, is exercised.
    radius = 1e-4
    direction = torch.full((2,), math.sqrt(0.5), dtype=torch.float64)
    target = torch.stack((radius * direction, torch.zeros_like(direction), -radius * direction))
    target.requires_grad_()
    seed_u = [0.125, 0.125, 0.625]
    u_s, foot, d2 = rtt.project_curve(
        target, cp_f, arc.knots, arc.degree, weights=exact_weights,
        init_u=seed_u, squared_dist=True,
    )
    torch.testing.assert_close(u_s[[0, 2]], target.new_tensor([seed_u[0], seed_u[2]]), atol=1e-9, rtol=0)
    assert 0 < u_s[1] < 1
    torch.testing.assert_close(foot[[0, 2]], torch.stack((direction, -direction)), atol=1e-8, rtol=0)
    torch.testing.assert_close(foot.norm(dim=-1), torch.ones_like(u_s), atol=1e-13, rtol=0)
    expected_d2 = target.new_tensor([(1 - radius)**2, 1, (1 - radius)**2])
    distance = rtt.project_curve_distance(
        target, cp_f, arc.knots, arc.degree, weights=exact_weights,
        init_u=seed_u, squared=True,
    )
    for actual in (d2, distance):
        torch.testing.assert_close(actual, expected_d2, atol=1e-13, rtol=0)

    tangent = torch.stack((-direction[1], direction[0]))
    speed = 8 * math.sqrt(2) / (1 + math.sqrt(0.5))
    uv_gradient = torch.stack((tangent, torch.zeros_like(tangent), -tangent)) / (radius * speed)
    foot_gradient = torch.stack((tangent * tangent[0], torch.zeros_like(tangent), tangent * tangent[0])) / radius
    distance_gradient = 2 * (target.detach() - foot.detach())
    for row in range(len(target)):
        center = row == 1
        # Use the known nearby minimizers and the reported center branch.
        # The center contract holds u fixed and keeps the direct geometry
        # derivatives. There is no unique classical projection derivative.
        selected_u = u_s[row].detach() if center else u_s.new_tensor(seed_u[row])
        span = min(int(4 * selected_u), 3)
        t = (4 * selected_u - span).requires_grad_()
        basis = torch.stack(((1 - t).square(), 2 * t * (1 - t), t.square()))
        controls = cp_f[2 * span:2 * span + 3]
        weighted = basis * exact_weights[2 * span:2 * span + 3]
        foot_ref = (weighted[:, None] * controls).sum(dim=0) / weighted.sum()
        torch.testing.assert_close(foot[row], foot_ref, atol=1e-8, rtol=0)
        residual = foot_ref - target[row].detach()
        distance_ref = residual.square().sum()
        # The nearby stationary equation is g = (C - target) dot C'.
        # On this unit circle dg/du = radius * |C'|² at the unique foot.
        if center:
            shift = 0 * distance_ref
            projected_x = foot_ref[0]
        else:
            (g_local,) = torch.autograd.grad(distance_ref / 2, t, create_graph=True)
            shift = -4 * g_local / (radius * speed**2)
            tangent_x = tangent[0] if row == 0 else -tangent[0]
            projected_x = foot_ref[0] + speed * tangent_x * (shift - shift.detach())
        for scalar, gx_ref, reference in (
            (u_s[row], uv_gradient[row], shift),
            (foot[row, 0], foot_gradient[row], projected_x),
            (d2[row], distance_gradient[row], distance_ref),
            (distance[row], distance_gradient[row], distance_ref),
        ):
            gx, gp, gw = torch.autograd.grad(scalar, (target, cp_f, exact_weights), retain_graph=True)
            gp_ref, gw_ref = torch.autograd.grad(reference, (cp_f, exact_weights), retain_graph=True)
            expected = torch.zeros_like(gx)
            expected[row] = gx_ref
            torch.testing.assert_close(gx, expected, atol=1e-12, rtol=1e-8)
            # Near the focus, the stationary correction is amplified by 1/radius
            # and can cancel a direct term. Scale its roundoff in original units.
            atol = 64 * torch.finfo(gp.dtype).eps / radius if not center else 1e-13
            torch.testing.assert_close(gp, gp_ref, atol=atol, rtol=1e-8)
            torch.testing.assert_close(gw, gw_ref, atol=atol, rtol=1e-8)

    # Preserve the positive-weight training loop, initialized at the same circle.
    w_f = nn.Parameter(torch.expm1(exact_weights.detach() - 0.1).log())
    opt_f = torch.optim.Adam([cp_f, w_f], lr=5e-3)
    for step in range(30):
        opt_f.zero_grad()
        delta = (step - 15) * 1e-4
        tgt = torch.tensor([[delta, delta], [0.0, 0.0]], dtype=torch.float64)
        w_pos = F.softplus(w_f) + 0.1
        u_s, ft, _ = rtt.project_curve(tgt, cp_f, arc.knots, arc.degree, weights=w_pos)
        d2 = rtt.project_curve_distance(tgt, cp_f, arc.knots, arc.degree, weights=w_pos, squared=True)
        (d2.mean() + 0.1 * ft.square().mean() + 0.01 * u_s.square().mean()).backward()
        assert torch.isfinite(cp_f.grad).all() and torch.isfinite(w_f.grad).all()
        opt_f.step()
        assert torch.isfinite(cp_f).all() and torch.isfinite(w_f).all()


def test_jax_lax_scan_vmap_remat_multistep_training_and_torch_parity() -> None:
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import rtgeomdl.jax as rtj

    knots = rt.generate_uniform_knots(3, 6)
    u_eval = np.linspace(0.0, 1.0, 24, dtype=np.float64)
    eval_fn = rtj.make_curve_eval_fn(knots, 3, u_eval, deriv_order=1)

    angles = np.linspace(0.0, math.pi, 24, dtype=np.float64)
    tgt_np = np.stack(
        [
            np.stack([np.cos(angles), np.sin(angles)], axis=-1),
            np.stack([1.2 * np.cos(angles), 0.8 * np.sin(angles)], axis=-1),
            np.stack([0.8 * np.cos(angles), 1.2 * np.sin(angles)], axis=-1),
        ],
        axis=0,
    )
    tgt_j = jnp.asarray(tgt_np, dtype=jnp.float64)

    cp0_np = np.tile(
        np.stack([np.linspace(1.0, -1.0, 6), np.zeros(6)], axis=-1)[None, :, :], (3, 1, 1)
    )
    raw_w0_np = np.zeros((3, 6), dtype=np.float64)

    @jax.remat
    def _single_loss(cp_i: jax.Array, raw_w_i: jax.Array, tgt_i: jax.Array) -> jax.Array:
        w_i = jax.nn.softplus(raw_w_i) + 0.2
        ders = eval_fn(cp_i, w_i)
        pts = ders[:, 0, :]
        c1 = ders[:, 1, :]
        proj_d2 = rtj.project_curve_distance(tgt_i[::4], cp_i, knots, 3, weights=w_i, squared=True)
        return jnp.mean((pts - tgt_i) ** 2) + 0.2 * jnp.mean(proj_d2) + 1e-4 * jnp.mean(c1**2)

    def _batch_loss(params: tuple[jax.Array, jax.Array]) -> jax.Array:
        cp_b, raw_w_b = params
        return jnp.mean(jax.vmap(_single_loss)(cp_b, raw_w_b, tgt_j))

    lr = 5e-2
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def _adam_step(
        carry: tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array], jax.Array],
        _: None,
    ):
        params, m, v, t = carry
        loss, grads = jax.value_and_grad(_batch_loss)(params)
        t_next = t + 1.0
        m_next = jax.tree_util.tree_map(lambda mi, gi: beta1 * mi + (1.0 - beta1) * gi, m, grads)
        v_next = jax.tree_util.tree_map(
            lambda vi, gi: beta2 * vi + (1.0 - beta2) * (gi * gi), v, grads
        )
        m_hat = jax.tree_util.tree_map(lambda mi: mi / (1.0 - beta1**t_next), m_next)
        v_hat = jax.tree_util.tree_map(lambda vi: vi / (1.0 - beta2**t_next), v_next)
        params_next = jax.tree_util.tree_map(
            lambda pi, mh, vh: pi - lr * mh / (jnp.sqrt(vh) + eps), params, m_hat, v_hat
        )
        return (params_next, m_next, v_next, t_next), loss

    init_params = (jnp.asarray(cp0_np), jnp.asarray(raw_w0_np))
    zeros = jax.tree_util.tree_map(jnp.zeros_like, init_params)
    (final_params, _, _, _), loss_hist = jax.jit(
        lambda p: jax.lax.scan(_adam_step, (p, zeros, zeros, jnp.array(0.0)), None, length=80)
    )(init_params)

    loss_hist_np = np.asarray(loss_hist)
    assert np.all(np.isfinite(loss_hist_np))
    assert loss_hist_np[-1] < 0.05 * loss_hist_np[0]

    j_loss0, (j_gcp0, j_gw0) = jax.value_and_grad(_batch_loss)(init_params)
    t_layer = rtt.NurbsCurveLayer(knots, 3, u_eval, deriv_order=1, dtype=torch.float64)
    t_cp0 = torch.tensor(cp0_np, dtype=torch.float64, requires_grad=True)
    t_rw0 = torch.tensor(raw_w0_np, dtype=torch.float64, requires_grad=True)
    t_tgt = torch.tensor(tgt_np, dtype=torch.float64)
    t_w0 = F.softplus(t_rw0) + 0.2
    t_ders = t_layer(t_cp0, t_w0)
    t_losses = []
    for i in range(3):
        pd2 = rtt.project_curve_distance(
            t_tgt[i, ::4], t_cp0[i], knots, 3, weights=t_w0[i], squared=True
        )
        t_losses.append(
            (t_ders[i, :, 0, :] - t_tgt[i]).square().mean()
            + 0.2 * pd2.mean()
            + 1e-4 * t_ders[i, :, 1, :].square().mean()
        )
    t_loss0 = torch.stack(t_losses).mean()
    t_loss0.backward()
    np.testing.assert_allclose(float(j_loss0), float(t_loss0.detach()), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.asarray(j_gcp0), t_cp0.grad.numpy(), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.asarray(j_gw0), t_rw0.grad.numpy(), rtol=1e-10, atol=1e-10)
