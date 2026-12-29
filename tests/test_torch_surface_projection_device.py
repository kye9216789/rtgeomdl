from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")
rt = pytest.importorskip("rtgeomdl")
ops = pytest.importorskip("rtgeomdl.torch.ops_project_fit")

F64 = torch.float64
F32 = torch.float32
MPS_AVAILABLE = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def _clamped_uniform_knots(n_ctrl: int, degree: int) -> np.ndarray:
    n_int = n_ctrl - degree - 1
    if n_int <= 0:
        return np.array([0.0] * (degree + 1) + [1.0] * (degree + 1), dtype=np.float64)
    interior = np.linspace(0.0, 1.0, n_int + 2, dtype=np.float64)[1:-1]
    return np.concatenate([np.zeros(degree + 1), interior, np.ones(degree + 1)])


def _build_surface(
    pu: int,
    pv: int,
    nu: int,
    nv: int,
    *,
    rational: bool,
    dtype: torch.dtype,
    device: torch.device | str = "cpu",
    waviness: float = 0.35,
    weight_spread: float = 0.8,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor | None]:
    ku = _clamped_uniform_knots(nu, pu)
    kv = _clamped_uniform_knots(nv, pv)
    xs = np.linspace(0.0, 2.0, nu, dtype=np.float64)
    ys = np.linspace(0.0, 2.0, nv, dtype=np.float64)
    xg, yg = np.meshgrid(xs, ys, indexing="ij")
    zg = waviness * np.sin(np.pi * xg / 2.0) * np.cos(np.pi * yg / 2.0) + 0.12 * (xg - 1.0) * (yg - 1.0)
    ctrl_np = np.stack([xg, yg, zg], axis=-1)
    ctrl = torch.tensor(ctrl_np, dtype=dtype, device=device, requires_grad=True)
    if rational:
        w_np = 1.0 + weight_spread * (
            0.5 + 0.5 * np.sin(1.7 * xg + 0.3) * np.cos(1.3 * yg - 0.2)
        )
        w = torch.tensor(w_np, dtype=dtype, device=device, requires_grad=True)
    else:
        w = None
    return ku, kv, ctrl, w


def _run_op(
    targets: torch.Tensor,
    ctrl: torch.Tensor,
    w: torch.Tensor | None,
    ku: np.ndarray,
    kv: np.ndarray,
    pu: int,
    pv: int,
    *,
    squared: bool,
    distance_only: bool,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    inputs = (targets, ctrl) if w is None else (targets, ctrl, w)
    if distance_only:
        out = (
            ops.project_surface_distance(
                targets, ctrl, ku, kv, pu, pv, w, squared=squared
            ),
        )
    else:
        out = ops.project_surface(
            targets, ctrl, ku, kv, pu, pv, w, squared_dist=squared
        )
    seeds = tuple(
        torch.linspace(0.3, 1.1, y.numel(), device=y.device, dtype=y.dtype).reshape_as(y)
        for y in out
    )
    grads = torch.autograd.grad(out, inputs, seeds)
    return out, grads


def _region_targets(dtype: torch.dtype, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    return {
        "interior": torch.tensor(
            [[0.65, 0.72, 0.75], [1.28, 1.15, -0.55], [0.95, 1.42, 0.62]],
            dtype=dtype,
            device=device,
        ),
        "edges": torch.tensor(
            [
                [-0.55, 0.85, 0.35],
                [2.55, 0.90, 0.40],
                [1.05, -0.60, 0.45],
                [0.95, 2.55, -0.45],
            ],
            dtype=dtype,
            device=device,
        ),
        "corners": torch.tensor(
            [
                [-0.6, -0.5, 0.4],
                [-0.5, 2.6, 0.5],
                [2.6, -0.6, -0.4],
                [2.55, 2.55, 0.55],
            ],
            dtype=dtype,
            device=device,
        ),
    }


def _independent_surface_distance_ref(
    ku: np.ndarray,
    kv: np.ndarray,
    pu: int,
    pv: int,
    ctrl_np: np.ndarray,
    w_np: np.ndarray | None,
    targets_np: np.ndarray,
    squared: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    surf = rt.NurbsSurface(pu, pv, ctrl_np, ku, kv, w_np)
    u_lin = np.linspace(float(ku[pu]), float(ku[-pu - 1]), 121)
    v_lin = np.linspace(float(kv[pv]), float(kv[-pv - 1]), 121)
    grid = surf.eval_grid(u_lin, v_lin)
    m = targets_np.shape[0]
    best_u = np.empty(m, dtype=np.float64)
    best_v = np.empty(m, dtype=np.float64)
    best_pt = np.empty_like(targets_np)
    best_d = np.empty(m, dtype=np.float64)
    for idx in range(m):
        tgt = targets_np[idx]
        d2 = np.sum((grid - tgt[None, None, :]) ** 2, axis=-1)
        iu, iv = np.unravel_index(int(np.argmin(d2)), d2.shape)
        u0, v0 = float(u_lin[iu]), float(v_lin[iv])
        du = float(u_lin[1] - u_lin[0])
        dv = float(v_lin[1] - v_lin[0])
        for _ in range(8):
            ul = np.linspace(max(float(ku[pu]), u0 - du), min(float(ku[-pu - 1]), u0 + du), 17)
            vl = np.linspace(max(float(kv[pv]), v0 - dv), min(float(kv[-pv - 1]), v0 + dv), 17)
            local = surf.eval_grid(ul, vl)
            ld2 = np.sum((local - tgt[None, None, :]) ** 2, axis=-1)
            liu, liv = np.unravel_index(int(np.argmin(ld2)), ld2.shape)
            u0, v0 = float(ul[liu]), float(vl[liv])
            du = float(ul[1] - ul[0])
            dv = float(vl[1] - vl[0])
        pt = np.asarray(surf.eval(u0, v0), dtype=np.float64)
        dist = float(np.linalg.norm(pt - tgt))
        best_u[idx] = u0
        best_v[idx] = v0
        best_pt[idx] = pt
        best_d[idx] = dist * dist if squared else dist
    return best_u, best_v, best_pt, best_d


@pytest.mark.parametrize("pu,pv,nu,nv", [(1, 1, 2, 2), (2, 2, 4, 4), (3, 3, 5, 5), (2, 3, 4, 5)])
@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("distance_only", [False, True])
def test_fp64_device_parity_and_zero_bridge(
    pu: int,
    pv: int,
    nu: int,
    nv: int,
    rational: bool,
    squared: bool,
    distance_only: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ku, kv, ctrl, w = _build_surface(pu, pv, nu, nv, rational=rational, dtype=F64)
    regions = _region_targets(F64)
    targets_base = torch.cat(list(regions.values()), dim=0)

    t_ref = targets_base.clone().requires_grad_(True)
    c_ref = ctrl.detach().clone().requires_grad_(True)
    w_ref = None if w is None else w.detach().clone().requires_grad_(True)
    with monkeypatch.context() as m:
        m.setattr(ops, "_surface_projection_device", lambda _: False)
        ref_out, ref_grads = _run_op(
            t_ref, c_ref, w_ref, ku, kv, pu, pv, squared=squared, distance_only=distance_only
        )

    t_dev = targets_base.clone().requires_grad_(True)
    c_dev = ctrl.detach().clone().requires_grad_(True)
    w_dev = None if w is None else w.detach().clone().requires_grad_(True)
    with monkeypatch.context() as m:
        m.setattr(ops, "_surface_projection_device", lambda _: True)
        with patch.object(
            ops, "_host_project_surface_forward", side_effect=AssertionError("unexpected host forward")
        ), patch.object(
            ops, "_host_project_surface_backward", side_effect=AssertionError("unexpected host backward")
        ):
            dev_out, dev_grads = _run_op(
                t_dev, c_dev, w_dev, ku, kv, pu, pv, squared=squared, distance_only=distance_only
            )

    for got, want in zip(dev_out, ref_out, strict=True):
        torch.testing.assert_close(got, want, atol=1e-9, rtol=1e-9)
    for got, want in zip(dev_grads, ref_grads, strict=True):
        torch.testing.assert_close(got, want, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("region", ["interior", "edges", "corners"])
@pytest.mark.parametrize("rational", [False, True])
def test_accuracy_against_independent_refinement(
    region: str,
    rational: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ku, kv, ctrl, w = _build_surface(3, 3, 5, 5, rational=rational, dtype=F64)
    targets = _region_targets(F64)[region]
    ref_u, ref_v, ref_pt, ref_d = _independent_surface_distance_ref(
        ku,
        kv,
        3,
        3,
        ctrl.detach().numpy(),
        None if w is None else w.detach().numpy(),
        targets.numpy(),
        squared=False,
    )
    monkeypatch.setattr(ops, "_surface_projection_device", lambda _: True)
    with patch.object(
        ops, "_host_project_surface_forward", side_effect=AssertionError("unexpected host forward")
    ):
        got_u, got_v, got_pt, got_d = ops.project_surface(targets, ctrl, ku, kv, 3, 3, w)
    np.testing.assert_allclose(got_u.detach().numpy(), ref_u, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(got_v.detach().numpy(), ref_v, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(got_pt.detach().numpy(), ref_pt, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(got_d.detach().numpy(), ref_d, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("distance_only", [False, True])
def test_fp32_cpu_device_parity(
    rational: bool,
    squared: bool,
    distance_only: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ku, kv, ctrl64, w64 = _build_surface(2, 2, 4, 4, rational=rational, dtype=F64)
    targets64 = torch.cat(list(_region_targets(F64).values()), dim=0)
    with monkeypatch.context() as m:
        m.setattr(ops, "_surface_projection_device", lambda _: False)
        ref_out, ref_grads = _run_op(
            targets64.clone().requires_grad_(True),
            ctrl64.detach().clone().requires_grad_(True),
            None if w64 is None else w64.detach().clone().requires_grad_(True),
            ku,
            kv,
            2,
            2,
            squared=squared,
            distance_only=distance_only,
        )
    with monkeypatch.context() as m:
        m.setattr(ops, "_surface_projection_device", lambda _: True)
        with patch.object(
            ops, "_host_project_surface_forward", side_effect=AssertionError("unexpected host forward")
        ), patch.object(
            ops, "_host_project_surface_backward", side_effect=AssertionError("unexpected host backward")
        ):
            dev_out, dev_grads = _run_op(
                targets64.to(F32).requires_grad_(True),
                ctrl64.detach().to(F32).requires_grad_(True),
                None if w64 is None else w64.detach().to(F32).requires_grad_(True),
                ku,
                kv,
                2,
                2,
                squared=squared,
                distance_only=distance_only,
            )
    for got, want in zip(dev_out, ref_out, strict=True):
        assert got.dtype == F32
        torch.testing.assert_close(got.double(), want, atol=1e-4, rtol=1e-4)
    for got, want in zip(dev_grads, ref_grads, strict=True):
        assert got.dtype == F32
        torch.testing.assert_close(got.double(), want, atol=1e-3, rtol=1e-3)


@pytest.mark.requires_capability("mps")
@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS unavailable")
@pytest.mark.parametrize("pu,pv,nu,nv", [(1, 1, 2, 2), (2, 2, 4, 4), (3, 3, 5, 5)])
@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("distance_only", [False, True])
def test_mps_resident_parity_and_zero_bridge(
    pu: int,
    pv: int,
    nu: int,
    nv: int,
    rational: bool,
    squared: bool,
    distance_only: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mps = torch.device("mps")
    ku, kv, ctrl64, w64 = _build_surface(pu, pv, nu, nv, rational=rational, dtype=F64)
    targets64 = torch.cat(list(_region_targets(F64).values()), dim=0)
    with monkeypatch.context() as m:
        m.setattr(ops, "_surface_projection_device", lambda _: False)
        ref_out, ref_grads = _run_op(
            targets64.clone().requires_grad_(True),
            ctrl64.detach().clone().requires_grad_(True),
            None if w64 is None else w64.detach().clone().requires_grad_(True),
            ku,
            kv,
            pu,
            pv,
            squared=squared,
            distance_only=distance_only,
        )

    t_mps = targets64.to(device=mps, dtype=F32).requires_grad_(True)
    c_mps = ctrl64.detach().to(device=mps, dtype=F32).requires_grad_(True)
    w_mps = None if w64 is None else w64.detach().to(device=mps, dtype=F32).requires_grad_(True)
    with patch.object(
        ops, "_host_project_surface_forward", side_effect=AssertionError("unexpected host forward")
    ), patch.object(
        ops, "_host_project_surface_backward", side_effect=AssertionError("unexpected host backward")
    ):
        mps_out, mps_grads = _run_op(
            t_mps, c_mps, w_mps, ku, kv, pu, pv, squared=squared, distance_only=distance_only
        )
    for got, want in zip(mps_out, ref_out, strict=True):
        assert got.device.type == "mps" and got.dtype == F32
        torch.testing.assert_close(got.cpu().double(), want, atol=1e-3, rtol=1e-3)
    for got, want in zip(mps_grads, ref_grads, strict=True):
        assert got.device.type == "mps" and got.dtype == F32
        torch.testing.assert_close(got.cpu().double(), want, atol=5e-3, rtol=5e-3)


@pytest.mark.parametrize("shared_geom", [True, False])
@pytest.mark.parametrize("rational", [False, True])
def test_batched_broadcast_and_gradcheck(
    shared_geom: bool,
    rational: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(259)
    ku, kv, ctrl_base, w_base = _build_surface(2, 2, 4, 4, rational=rational, dtype=F64)
    ctrl_np = ctrl_base.detach().numpy()
    if shared_geom:
        p = torch.tensor(ctrl_np, dtype=F64, requires_grad=True)
        w = None if w_base is None else w_base.detach().clone().requires_grad_(True)
        t = torch.tensor(
            [[[0.6, 0.7, 0.65], [1.4, 0.8, -0.5]], [[-0.4, 1.1, 0.45], [1.2, 2.4, 0.55]]],
            dtype=F64,
            requires_grad=True,
        )
    else:
        p_b = np.stack([ctrl_np, ctrl_np + 0.08 * rng.standard_normal(ctrl_np.shape)], axis=0)
        p = torch.tensor(p_b[:, None], dtype=F64, requires_grad=True)
        if rational and w_base is not None:
            w_np = w_base.detach().numpy()
            w_b = np.stack([w_np, w_np * 1.15], axis=0)
            w = torch.tensor(w_b[None], dtype=F64, requires_grad=True)
        else:
            w = None
        t = torch.tensor(
            [
                [[[0.6, 0.7, 0.65], [1.4, 0.8, -0.5]]],
                [[[-0.4, 1.1, 0.45], [1.2, 2.4, 0.55]]],
            ],
            dtype=F64,
            requires_grad=True,
        )

    with monkeypatch.context() as m:
        m.setattr(ops, "_surface_projection_device", lambda _: False)
        ref_out, ref_grads = _run_op(
            t.detach().clone().requires_grad_(True),
            p.detach().clone().requires_grad_(True),
            None if w is None else w.detach().clone().requires_grad_(True),
            ku,
            kv,
            2,
            2,
            squared=True,
            distance_only=False,
        )

    monkeypatch.setattr(ops, "_surface_projection_device", lambda _: True)
    with patch.object(
        ops, "_host_project_surface_forward", side_effect=AssertionError("unexpected host forward")
    ), patch.object(
        ops, "_host_project_surface_backward", side_effect=AssertionError("unexpected host backward")
    ):
        dev_out, dev_grads = _run_op(
            t, p, w, ku, kv, 2, 2, squared=True, distance_only=False
        )
        for got, want in zip(dev_out, ref_out, strict=True):
            assert got.shape == want.shape
            torch.testing.assert_close(got, want, atol=1e-9, rtol=1e-9)
        for got, want in zip(dev_grads, ref_grads, strict=True):
            assert got.shape == want.shape
            torch.testing.assert_close(got, want, atol=1e-9, rtol=1e-9)

        if rational and w is not None:
            assert torch.autograd.gradcheck(
                lambda x_, c_, r_: ops.project_surface(x_, c_, ku, kv, 2, 2, r_, squared_dist=False),
                (t, p, w),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )
            assert torch.autograd.gradcheck(
                lambda x_, c_, r_: ops.project_surface_distance(x_, c_, ku, kv, 2, 2, r_, squared=True),
                (t, p, w),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )
        else:
            assert torch.autograd.gradcheck(
                lambda x_, c_: ops.project_surface(x_, c_, ku, kv, 2, 2, squared_dist=False),
                (t, p),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )


def test_snapshot_isolation_on_device_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ops, "_surface_projection_device", lambda _: True)
    ku, kv, ctrl, w = _build_surface(2, 2, 4, 4, rational=True, dtype=F64)
    targets = torch.tensor([[0.65, 0.72, 0.75], [-0.5, 0.9, 0.4]], dtype=F64, requires_grad=True)
    with patch.object(
        ops, "_host_project_surface_forward", side_effect=AssertionError("unexpected host forward")
    ), patch.object(
        ops, "_host_project_surface_backward", side_effect=AssertionError("unexpected host backward")
    ):
        ref_t = targets.detach().clone().requires_grad_(True)
        ref_c = ctrl.detach().clone().requires_grad_(True)
        ref_w = w.detach().clone().requires_grad_(True)
        ru, rv, rp, rd = ops.project_surface(ref_t, ref_c, ku, kv, 2, 2, ref_w, squared_dist=True)
        ref_grads = torch.autograd.grad(ru.sum() + rv.sum() + rp.sum() + rd.sum(), (ref_t, ref_c, ref_w))

        u, v, pts, d = ops.project_surface(targets, ctrl, ku, kv, 2, 2, w, squared_dist=True)
        loss = u.sum() + v.sum() + pts.sum() + d.sum()
        with torch.no_grad():
            targets.fill_(99.0)
            ctrl.fill_(-42.0)
            w.fill_(5.0)
            u.fill_(7.0)
            v.fill_(8.0)
        got_grads = torch.autograd.grad(loss, (targets, ctrl, w))
    for got, want in zip(got_grads, ref_grads, strict=True):
        torch.testing.assert_close(got, want, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize(
    "case",
    ["degenerate", "contact", "periodic", "c_minus_1", "empty", "nan_target", "bad_weight", "invalid_iter"],
)
def test_fallback_and_contract_errors(case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    ku, kv, ctrl, w = _build_surface(2, 2, 4, 4, rational=True, dtype=F64)
    targets = torch.tensor([[0.65, 0.72, 0.75]], dtype=F64, requires_grad=True)
    kwargs: dict[str, object] = {}

    if case == "degenerate":
        ctrl = torch.zeros_like(ctrl).requires_grad_(True)
    elif case == "contact":
        surf = rt.NurbsSurface(2, 2, ctrl.detach().numpy(), ku, kv, w.detach().numpy())
        targets = torch.tensor([surf.eval(0.5, 0.5)], dtype=F64, requires_grad=True)
    elif case == "periodic":
        p_np = ctrl.detach().numpy().copy()
        p_np[-1] = p_np[0]
        ctrl = torch.tensor(p_np, dtype=F64, requires_grad=True)
    elif case == "c_minus_1":
        ku = np.array([0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
        ctrl = torch.zeros((6, 4, 3), dtype=F64)
        ctrl[:, :, 0] = torch.linspace(0.0, 2.0, 6)[:, None]
        ctrl[:, :, 1] = torch.linspace(0.0, 2.0, 4)[None, :]
        ctrl.requires_grad_(True)
        w = None
    elif case == "empty":
        targets = targets[:0]
    elif case == "nan_target":
        targets = torch.tensor([[float("nan"), 0.5, 0.5]], dtype=F64, requires_grad=True)
    elif case == "bad_weight":
        w = torch.zeros_like(w).requires_grad_(True)
    elif case == "invalid_iter":
        kwargs["max_iter"] = 0

    def call() -> tuple[torch.Tensor, ...]:
        return ops.project_surface(targets, ctrl, ku, kv, 2, 2, w, **kwargs)

    if case in ("nan_target", "bad_weight", "invalid_iter"):
        with monkeypatch.context() as m:
            m.setattr(ops, "_surface_projection_device", lambda _: False)
            with pytest.raises(Exception) as ref_exc:
                call()
        with monkeypatch.context() as m:
            m.setattr(ops, "_surface_projection_device", lambda _: True)
            with pytest.raises(type(ref_exc.value)) as got_exc:
                call()
        assert str(got_exc.value) == str(ref_exc.value)
    else:
        with monkeypatch.context() as m:
            m.setattr(ops, "_surface_projection_device", lambda _: False)
            expected = call()
        with monkeypatch.context() as m:
            m.setattr(ops, "_surface_projection_device", lambda _: True)
            with patch.object(
                ops, "_host_project_surface_forward", wraps=ops._host_project_surface_forward
            ) as bridge:
                actual = call()
                assert bridge.call_count == 1
        for got, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, want, atol=0.0, rtol=0.0)


def test_higher_order_and_nonfinite_backward_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ops, "_surface_projection_device", lambda _: True)
    ku, kv, ctrl, w = _build_surface(2, 2, 4, 4, rational=True, dtype=F64)
    targets = torch.tensor([[0.65, 0.72, 0.75]], dtype=F64, requires_grad=True)
    dist = ops.project_surface_distance(targets, ctrl, ku, kv, 2, 2, w)
    with pytest.raises(NotImplementedError):
        torch.autograd.grad(dist.sum(), targets, create_graph=True)
    with pytest.raises(Exception, match="non-finite"):
        torch.autograd.grad(dist, targets, torch.full_like(dist, float("nan")))


def test_b3_grid_cache_and_capture_zero_host_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    from rtgeomdl.torch import _surface_project as sp

    monkeypatch.setattr(ops, "_surface_projection_device", lambda _: True)
    ku, kv, ctrl, w = _build_surface(3, 3, 5, 5, rational=True, dtype=F64)
    targets = torch.cat(list(_region_targets(F64).values()), dim=0).requires_grad_(True)

    ref_u, ref_v, ref_p, ref_d = ops.project_surface(targets, ctrl, ku, kv, 3, 3, w)
    ref_grads = torch.autograd.grad(
        ref_u.sum() + ref_v.sum() + ref_p.sum() + ref_d.sum(), (targets, ctrl, w)
    )

    with (
        patch.object(sp, "_choose_grid_samples", side_effect=AssertionError("grid rebuilt")),
        patch.object(sp.torch, "from_numpy", side_effect=AssertionError("unexpected from_numpy")),
        patch.object(sp.torch, "tensor", side_effect=AssertionError("unexpected torch.tensor")),
        patch.object(sp._AxisBasis, "dense_0", side_effect=AssertionError("basis rebuilt")),
        patch.object(sp, "_is_stream_capturing", return_value=True),
    ):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            u, v, p, d = ops.project_surface(targets, ctrl, ku, kv, 3, 3, w)
            got_grads = torch.autograd.grad(
                u.sum() + v.sum() + p.sum() + d.sum(), (targets, ctrl, w)
            )
    op_counts = {e.key: e.count for e in prof.key_averages()}
    assert op_counts.get("aten::_local_scalar_dense", 0) == 0, op_counts
    assert op_counts.get("aten::item", 0) == 0, op_counts
    assert op_counts.get("aten::lift_fresh", 0) == 0, op_counts
    for got, want in zip((u, v, p, d), (ref_u, ref_v, ref_p, ref_d), strict=True):
        torch.testing.assert_close(got, want, atol=0.0, rtol=0.0)
    for got, want in zip(got_grads, ref_grads, strict=True):
        torch.testing.assert_close(got, want, atol=0.0, rtol=0.0)

    with (
        patch.object(sp, "_choose_grid_samples", side_effect=AssertionError("grid rebuilt")),
        patch.object(sp.torch, "from_numpy", side_effect=AssertionError("unexpected from_numpy")),
        patch.object(sp.torch, "tensor", side_effect=AssertionError("unexpected torch.tensor")),
        patch.object(sp._AxisBasis, "dense_0", side_effect=AssertionError("basis rebuilt")),
    ):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof_checked:
            u2, v2, p2, d2 = ops.project_surface(targets, ctrl, ku, kv, 3, 3, w)
            _ = torch.autograd.grad(
                u2.sum() + v2.sum() + p2.sum() + d2.sum(), (targets, ctrl, w)
            )
    checked_counts = {e.key: e.count for e in prof_checked.key_averages()}
    assert checked_counts.get("aten::_local_scalar_dense", 0) <= 2, checked_counts


@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("extra_singletons", [2, 3])
def test_b4_shared_surface_multi_singleton_axes(
    rational: bool,
    extra_singletons: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ku = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    kv = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    p_base = np.array(
        [[[i, j, 0.0] for j in range(2)] for i in range(2)],
        dtype=np.float64,
    )
    p_shape = (*([1] * extra_singletons), 2, 2, 3)
    w_shape = (*([1] * extra_singletons), 2, 2)
    t_shape = (*([1] * extra_singletons), 1, 3)
    t_base = np.array([0.3, 0.4, 0.1], dtype=np.float64).reshape(t_shape)

    def run(use_device: bool):
        p = torch.tensor(p_base.reshape(p_shape), dtype=F64, requires_grad=True)
        w = torch.ones(w_shape, dtype=F64, requires_grad=True) if rational else None
        t = torch.tensor(t_base, dtype=F64, requires_grad=True)
        with monkeypatch.context() as m:
            m.setattr(ops, "_surface_projection_device", lambda _: use_device)
            if use_device:
                with patch.object(
                    ops, "_host_project_surface_forward", side_effect=AssertionError("unexpected host forward")
                ), patch.object(
                    ops, "_host_project_surface_backward", side_effect=AssertionError("unexpected host backward")
                ):
                    d = ops.project_surface_distance(t, p, ku, kv, 1, 1, w)
                    full = ops.project_surface(t, p, ku, kv, 1, 1, w)
                    inputs = (t, p, w) if w is not None else (t, p)
                    g_dist = torch.autograd.grad(d.sum(), inputs)
                    g_full = torch.autograd.grad(
                        full[0].sum() + full[1].sum() + full[2].sum() + full[3].sum(), inputs
                    )
            else:
                d = ops.project_surface_distance(t, p, ku, kv, 1, 1, w)
                full = ops.project_surface(t, p, ku, kv, 1, 1, w)
                inputs = (t, p, w) if w is not None else (t, p)
                g_dist = torch.autograd.grad(d.sum(), inputs)
                g_full = torch.autograd.grad(
                    full[0].sum() + full[1].sum() + full[2].sum() + full[3].sum(), inputs
                )
        return (d, *full), g_dist, g_full

    ref_out, ref_gd, ref_gf = run(False)
    dev_out, dev_gd, dev_gf = run(True)
    for got, want in zip(dev_out, ref_out, strict=True):
        assert got.shape == want.shape
        torch.testing.assert_close(got, want, atol=1e-9, rtol=1e-9)
    for got, want in zip(dev_gd, ref_gd, strict=True):
        assert got.shape == want.shape
        torch.testing.assert_close(got, want, atol=1e-9, rtol=1e-9)
    for got, want in zip(dev_gf, ref_gf, strict=True):
        assert got.shape == want.shape
        torch.testing.assert_close(got, want, atol=1e-9, rtol=1e-9)


def test_triton_surface_dispatch_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    from rtgeomdl.torch import _triton_surface_project as fused

    cuda = torch.device("cuda")
    monkeypatch.setattr(fused, "_is_triton_available", lambda: True)
    monkeypatch.setattr(fused, "tl", SimpleNamespace(gather=object()))
    for pu in (1, 2, 3):
        for pv in (1, 2, 3):
            for dim in (2, 3):
                assert fused.supported(cuda, pu, pv, dim)
    for device in ("mps", "cpu"):
        assert not fused.supported(torch.device(device), 2, 3, 3)
    for pu, pv, dim in ((4, 3, 3), (3, 4, 2), (1, 1, 1), (2, 2, 4)):
        assert not fused.supported(cuda, pu, pv, dim)
    monkeypatch.setattr(fused, "tl", None)
    assert not fused.supported(cuda, 3, 3, 3)
    monkeypatch.setattr(fused, "tl", SimpleNamespace(gather=object()))
    monkeypatch.setattr(fused, "_is_triton_available", lambda: False)
    assert not fused.supported(cuda, 3, 3, 3)


@pytest.mark.cuda_graph
@pytest.mark.requires_capability("cuda")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("pu,pv,dtype,rational,distance_only", [
    (1, 1, F32, False, True), (2, 3, F64, True, False), (3, 3, F32, True, True), (3, 2, F64, False, False),
])
def test_cuda_fused_surface_projection(pu, pv, dtype, rational, distance_only):
    from rtgeomdl.torch import _surface_project as sp

    nu = 2 if pu == 1 else pu + 2
    nv = 2 if pv == 1 else pv + 2
    ku, kv, ctrl, w = _build_surface(pu, pv, nu, nv, rational=rational, dtype=dtype)
    targets = torch.cat(list(_region_targets(dtype).values())).requires_grad_()
    if pu == 1:
        ctrl = ctrl[None, None]
        targets = targets[None, None]
    elif pu == 2:
        ctrl = torch.stack((ctrl, ctrl + 0.01))
        targets = targets.expand(2, -1, -1)
    kwargs = dict(squared=distance_only, distance_only=distance_only)
    ref = _run_op(targets, ctrl, w, ku, kv, pu, pv, **kwargs)
    # Keep stream-0 transfer nodes outside the captured backward graph.
    leaves = tuple(None if t is None else t.detach().cuda().requires_grad_() for t in (targets, ctrl, w))
    args = (*leaves, ku, kv, pu, pv)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with (
        torch.cuda.stream(stream),
        patch.object(sp, "_solve_uv_chunk", side_effect=AssertionError("unexpected eager refinement")),
        patch.object(sp, "_eval_patch_ders", side_effect=AssertionError("unexpected eager pull")),
        patch.object(ops, "_host_project_surface_forward", side_effect=AssertionError("host forward")),
        patch.object(ops, "_host_project_surface_backward", side_effect=AssertionError("host backward")),
    ):
        eager = _run_op(*args, **kwargs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            replay = _run_op(*args, **kwargs)
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    tol = 1e-9 if dtype == F64 else 2e-5
    for got in (eager, replay):
        for group, expected in zip(got, ref, strict=True):
            for value, want in zip(group, expected, strict=True):
                torch.testing.assert_close(value.cpu(), want, atol=tol, rtol=tol)
    if rational:
        with torch.no_grad():
            leaves[2].fill_(-1)
        graph.replay()
        for group in replay:
            for value in group:
                assert torch.isnan(value).all()


def test_capture_invalid_surface_rows(monkeypatch):
    from rtgeomdl.torch import _surface_project as sp

    monkeypatch.setattr(ops, "_surface_projection_device", lambda _: True)
    monkeypatch.setattr(sp, "_is_stream_capturing", lambda _: True)
    k = np.array([0., 0., 1., 1.])
    plane = torch.tensor([[[0., 0., 0.], [0., 1., 0.]], [[1., 0., 0.], [1., 1., 0.]]], dtype=F64)
    p = plane.repeat(7, 1, 1, 1)
    p[5, 0, 0, 0] = torch.inf
    x = torch.tensor([[[.3, .4, .1]]], dtype=F64).repeat(7, 1, 1)
    x[6, 0, 2] = torch.nan
    w = torch.ones(7, 2, 2, dtype=F64)
    w[1] = -1
    w[2, 0, 0] = 0
    w[3, 1, 1] = torch.nan
    w[4, 1, 0] = torch.inf
    args = tuple(t.requires_grad_() for t in (x, p, w))
    out, grads = _run_op(*args, k, k, 1, 1, squared=False, distance_only=False)
    torch.testing.assert_close(out[-1][0, 0], x.new_tensor(.1))
    for a in (*out, *grads):
        assert torch.isfinite(a[0]).all()
        assert torch.isnan(a[1:]).all()


@pytest.mark.requires_capability("mps")
@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS unavailable")
def test_mps_warmed_surface_no_equal():
    k = np.array([0., 0., 1., 1.])
    p = torch.tensor([[[0., 0., 0.], [0., 1., 0.]], [[1., 0., 0.], [1., 1., 0.]]],
                     device="mps", dtype=F32, requires_grad=True)
    x = p.new_tensor([[.3, .4, .1]])

    def run():
        d = ops.project_surface_distance(x, p, k, k, 1, 1)
        return d, torch.autograd.grad(d.sum(), p)[0]

    run()
    with patch.object(torch, "equal", wraps=torch.equal) as spy:
        d, g = run()
        spy.assert_not_called()
    torch.testing.assert_close(d.cpu(), torch.tensor([.1], dtype=F32))
    torch.testing.assert_close(g[..., 2].cpu(), torch.tensor([[-.42, -.28], [-.18, -.12]], dtype=F32))


def test_capture_failed_candidate_and_singular_pull(monkeypatch):
    from rtgeomdl.torch import _surface_project as sp

    monkeypatch.setattr(ops, "_surface_projection_device", lambda _: True)
    monkeypatch.setattr(sp, "_is_stream_capturing", lambda _: True)
    pick = sp._pick_best_candidate
    multipliers = sp._hessian_multipliers

    # Isolate failure propagation from the solver's convergence thresholds.
    def fail_second(*args):
        u, v, d, ok = pick(*args)
        ok[1] = False
        return u, v, d, ok

    def singular_third(*args):
        lu, lv, singular = multipliers(*args)
        singular[2] = True
        return lu, lv, singular

    monkeypatch.setattr(sp, "_pick_best_candidate", fail_second)
    monkeypatch.setattr(sp, "_hessian_multipliers", singular_third)
    ku, kv, p, w = _build_surface(1, 1, 2, 2, rational=True, dtype=F64)
    x = _region_targets(F64)["interior"].requires_grad_()
    out, (gx, gp, gw) = _run_op(x, p, w, ku, kv, 1, 1, squared=False, distance_only=False)
    for a in out:
        assert torch.isfinite(a[[0, 2]]).all()
        assert torch.isnan(a[1]).all()
    assert torch.isfinite(gx[0]).all() and torch.isnan(gx[1:]).all()
    assert torch.isnan(gp).all() and torch.isnan(gw).all()


def test_cross_stream_projection_cache(monkeypatch):
    from collections import OrderedDict
    import weakref
    from unittest.mock import Mock

    from rtgeomdl.torch import _surface_project as sp

    device = torch.device("cuda:0")
    knots = _clamped_uniform_knots(5, 3)
    source = SimpleNamespace(cuda_stream=17)
    other = SimpleNamespace(cuda_stream=23)
    current = source
    capturing = False
    ready = Mock()
    monkeypatch.setattr(sp, "_GRID_CACHE", OrderedDict())
    monkeypatch.setattr(sp, "_CAPTURED_GRIDS", {})
    monkeypatch.setattr(sp, "_is_stream_capturing", lambda _: capturing)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: current)
    monkeypatch.setattr(torch.cuda, "Event", lambda: ready)
    build = sp._build_grid_cache

    def build_on_cpu(ku, kv, pu, pv, nu, nv, samples, dev, dtype, creator):
        assert dev == device and not capturing
        return build(ku, kv, pu, pv, nu, nv, samples, torch.device("cpu"), dtype, creator)

    monkeypatch.setattr(sp, "_build_grid_cache", build_on_cpu)

    def get():
        return sp._prepare_grid_cache(
            knots, knots, 3, 3, 5, 5, device, F64, sp._is_stream_capturing(device)
        )

    warm = get()
    assert warm.u_axis.f64_plan is not None
    ready.record.assert_called_once_with(source)
    ready.synchronize.assert_called_once_with()
    with (
        patch.object(torch, "from_numpy", side_effect=AssertionError("pageable copy")),
        patch.object(sp._GridCache, "record_stream") as record,
    ):
        assert get() is warm
        record.assert_not_called()
        current = other
        assert get() is warm
        record.assert_called_once_with(other)
        capturing = True
        current = SimpleNamespace(cuda_stream=0)
        assert get() is warm
        current = other
        assert get() is warm
        knots[4] = .375
        with pytest.raises(RuntimeError, match="warmup.*CUDA Graph capture"):
            get()
        ready.synchronize.assert_called_once_with()
        record.assert_called_once_with(other)

    pinned = weakref.ref(warm)
    del warm
    capturing = False
    for knot in np.linspace(.25, .45, sp._MAX_GRID_CACHE + 1):
        knots[4] = knot
        get()
    assert len(sp._GRID_CACHE) == sp._MAX_GRID_CACHE
    assert len(sp._CAPTURED_GRIDS) == 1
    knots[4] = .5
    capturing = True
    assert get() is pinned() is not None
    with pytest.raises(RuntimeError, match="capture"):
        sp.clear_surface_projection_cache()
    capturing = False
    sp.clear_surface_projection_cache()
    assert not sp._CAPTURED_GRIDS and not sp._GRID_CACHE
    assert pinned() is None


@pytest.mark.requires_capability("cuda")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_cross_stream_projection_capture(monkeypatch):
    from collections import OrderedDict
    from rtgeomdl.torch import _surface_project as sp

    monkeypatch.setattr(sp, "_GRID_CACHE", OrderedDict())
    monkeypatch.setattr(sp, "_CAPTURED_GRIDS", {})
    monkeypatch.setattr(sp, "_MAX_GRID_CACHE", 1)
    ku, kv, ctrl, w = _build_surface(2, 3, 4, 5, rational=True, dtype=F64)
    targets = _region_targets(F64)["interior"]
    args = tuple(t.detach().cuda().requires_grad_() for t in (targets, ctrl, w))
    warm, capture = torch.cuda.Stream(), torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())

    def run():
        return _run_op(*args, ku, kv, 2, 3, squared=False, distance_only=False)

    with torch.cuda.stream(warm):
        expected = run()
    capture.wait_stream(warm)
    graph = torch.cuda.CUDAGraph()
    with (
        torch.cuda.graph(graph, stream=capture),
        patch.object(torch, "from_numpy", side_effect=AssertionError("pageable copy")),
    ):
        actual = run()
    torch.cuda.current_stream().wait_stream(capture)
    for size in (5, 6):
        knots = _clamped_uniform_knots(size, 2)
        sp._prepare_grid_cache(knots, kv, 2, 3, size, 5, args[0].device, F64, False)
    assert len(sp._GRID_CACHE) == len(sp._CAPTURED_GRIDS) == 1
    graph.replay()
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
    with torch.no_grad():
        args[0].add_(.001)
    graph.replay()
    torch.testing.assert_close(actual, run(), atol=1e-9, rtol=1e-9)
    del graph
    torch.cuda.synchronize()
    sp.clear_surface_projection_cache()
    assert not sp._GRID_CACHE and not sp._CAPTURED_GRIDS


def test_f32_grid_records_both_axes(monkeypatch):
    from rtgeomdl.torch import _surface_project as sp

    grid = sp._build_grid_cache(
        _clamped_uniform_knots(4, 2), _clamped_uniform_knots(5, 3),
        2, 3, 4, 5, 2048, torch.device("cpu"), F32, 0,
    )
    stream = object()
    recorded = []
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda t, s: recorded.append((id(t), s)))
    grid.record_stream(stream)
    for axis in (grid.u_axis, grid.v_axis):
        assert (id(axis.f32_knots), stream) in recorded
        assert (id(axis.f32_offsets), stream) in recorded


@pytest.mark.parametrize("distance_only", [False, True])
@pytest.mark.parametrize("rational", [False, True])
def test_deterministic_projection_backward(distance_only, rational, monkeypatch):
    _check_deterministic_projection("cpu", distance_only, rational, monkeypatch)


@pytest.mark.requires_capability("cuda")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_deterministic_projection_backward():
    import os
    import subprocess
    import sys

    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")
    env.pop("PYTHONOPTIMIZE", None)
    subprocess.run(
        [sys.executable, "-c",
         "import runpy, sys; runpy.run_path(sys.argv[1])['_cuda_deterministic_projection']()",
         __file__],
        env=env, check=True,
    )


def _cuda_deterministic_projection():
    for distance_only in (False, True):
        for rational in (False, True):
            with pytest.MonkeyPatch.context() as monkeypatch:
                _check_deterministic_projection("cuda", distance_only, rational, monkeypatch)


def _check_deterministic_projection(device, distance_only, rational, monkeypatch):
    from rtgeomdl.torch import _triton_surface_project as fused

    knots = _clamped_uniform_knots(2, 1)
    ctrl = torch.tensor([[[0., 0., 0.], [0., 1., 0.]], [[1., 0., 0.], [1., 1., 0.]]],
                        dtype=F64, device=device)
    if not distance_only:
        ctrl = torch.stack((ctrl, ctrl))
    ctrl.requires_grad_()
    w = torch.ones((2, 2), dtype=F64, device=device, requires_grad=True) if rational else None
    x = torch.tensor([[.5, .5, .25]], dtype=F64, device=device).repeat(65, 1).requires_grad_()
    inputs = (x, ctrl, w) if rational else (x, ctrl)
    args = (x, ctrl, knots, knots, 1, 1, w)
    if device == "cpu":
        monkeypatch.setattr(ops, "_surface_projection_device", lambda _: True)
        supported = fused.supported
        monkeypatch.setattr(fused, "_is_triton_available", lambda: True)
        monkeypatch.setattr(fused, "tl", SimpleNamespace(gather=object()))
        monkeypatch.setattr(fused, "supported", lambda _, *a: supported(torch.device("cuda"), *a))

        def project(targets, *unused):
            points = targets.reshape(-1, 3).clone()
            points[:, 2] = 0.
            u = points[:, 0]
            return u, points[:, 1], torch.full_like(u, .25), torch.ones_like(u, dtype=torch.bool), points

        monkeypatch.setattr(fused, "project", project)
    monkeypatch.setattr(fused, "pull", lambda *a: pytest.fail("atomic pull"))
    monkeypatch.setattr(ops, "_host_project_surface_forward", lambda *a: pytest.fail("host solve"))
    monkeypatch.setattr(ops, "_host_project_surface_backward", lambda *a: pytest.fail("host pull"))

    def forward():
        if distance_only:
            return (ops.project_surface_distance(*args, squared=True),)
        return ops.project_surface(*args)

    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        with patch.object(fused, "supported", return_value=False):
            reference = forward()
        seeds = tuple(torch.linspace(.3, 1.1, t.numel(), device=device, dtype=F64).view_as(t)
                      for t in reference)
        expected = torch.autograd.grad(reference, inputs, seeds)
        for midflight in (False, True):
            torch.use_deterministic_algorithms(not midflight)
            result = forward()
            assert result[0].grad_fn.fused_surface is midflight
            torch.use_deterministic_algorithms(True, warn_only=device == "cpu" and midflight)
            for retain in (True, False):
                actual = torch.autograd.grad(result, inputs, seeds, retain_graph=retain)
                for got, want in zip(actual, expected, strict=True):
                    assert torch.equal(got.contiguous().view(torch.int64), want.contiguous().view(torch.int64))
    finally:
        torch.set_deterministic_debug_mode(previous)


@pytest.mark.requires_capability("mps")
@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS unavailable")
@pytest.mark.parametrize("distance_only", [False, True])
@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("count", [1, 3])
def test_mps_deterministic_surface_backward(distance_only, rational, count):
    k = _clamped_uniform_knots(2, 1)
    targets = [[0.31, 0.64, 0.27], [-0.2, 0.2, 0.1], [1.2, 1.1, -0.3]]
    controls = [[[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]]]
    x = torch.tensor(targets[:count], dtype=F32, device="mps", requires_grad=True)
    p = torch.tensor(controls, dtype=F32, device="mps", requires_grad=True)
    w = None
    if rational:
        w = x.new_tensor([[1, 1.2], [0.8, 1.1]], requires_grad=True)
    seed = x.new_tensor([1.0] if count == 1 else [0.9, -0.4, 0.2])

    def gradients():
        if distance_only:
            d = ops.project_surface_distance(x, p, k, k, 1, 1, w)
        else:
            u, v, _, d = ops.project_surface(x, p, k, k, 1, 1, w)
            if rational:
                d = d + 0.3 * u - 0.2 * v
        return torch.autograd.grad(d, (x, p, w) if rational else (x, p), seed)

    mode = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(False)
        expected = gradients()
        torch.use_deterministic_algorithms(True)
        actual = gradients()
        repeated = gradients()
    finally:
        torch.set_deterministic_debug_mode(mode)
    for got, ref, again in zip(actual, expected, repeated, strict=True):
        assert got.device.type == "mps"
        torch.testing.assert_close(got, ref, atol=1e-6, rtol=0)
        torch.testing.assert_close(got, again, atol=0, rtol=0)


@pytest.mark.requires_capability("mps")
@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS unavailable")
def test_mps_surface_trial_batches(monkeypatch):
    from rtgeomdl.torch import _surface_project as sp

    ku, kv, ctrl, w = _build_surface(3, 3, 8, 8, rational=True, dtype=F32, device="mps")
    x = _region_targets(F32, "mps")["interior"].requires_grad_()
    p = torch.stack((ctrl, ctrl + 0.08))
    weights = torch.stack((w, w.flip(0)))
    targets = torch.stack((x, x + 0.1))

    def solve(limit):
        monkeypatch.setattr(sp, "_MAX_TRIAL_PATCH_ELEMENTS", limit)
        return _run_op(targets, p, weights, ku, kv, 3, 3, squared=False, distance_only=False)

    mode = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        expected = solve(0)
        for width in (3, 11):
            actual = solve(width * targets.numel() * 4 * 16)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        torch.set_deterministic_debug_mode(mode)


@pytest.mark.requires_capability("mps")
@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS unavailable")
@pytest.mark.parametrize("waviness", [0.35, 1.55])
def test_mps_backtracking_matches_sequential_halving(waviness, monkeypatch):
    from rtgeomdl.torch import _surface_project as sp

    ku, kv, p, w = _build_surface(
        3, 3, 8, 8, rational=True, dtype=F32, device="mps", waviness=waviness
    )
    targets = [[0.5872915, 2.2289877, 0.5036487]]
    if waviness > 1:
        targets = np.random.default_rng(363).uniform(
            [-0.3, -0.3, -0.75], [2.3, 2.3, 0.75], (128, 3)
        )
    x = torch.tensor(targets, dtype=F32, device="mps", requires_grad=True)

    def solve():
        out, grads = _run_op(x, p, w, ku, kv, 3, 3, squared=False, distance_only=False)
        return tuple(t.detach().cpu().view(torch.int32) for t in (*out, *grads))

    mode = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        actual = solve()
        monkeypatch.setattr(sp, "_MAX_TRIAL_PATCH_ELEMENTS", 0)
        expected = solve()
    finally:
        torch.set_deterministic_debug_mode(mode)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _rt230_projection_inputs():
    rng = torch.Generator().manual_seed(290)
    axis = torch.linspace(-1, 1, 8, dtype=F64)
    u, v = torch.meshgrid(axis, axis, indexing="ij")
    ctrl = torch.stack((u, v, 0.2 * torch.sin(1.8 * u) * torch.cos(1.4 * v)), -1)
    ctrl += 0.02 * torch.randn(ctrl.shape, generator=rng, dtype=F64)
    xy = -0.8 + 1.6 * torch.rand((4096, 2), generator=rng, dtype=F64)
    z = 0.2 * torch.sin(1.8 * xy[:, 0]) * torch.cos(1.4 * xy[:, 1])
    z += 0.15 * torch.randn(4096, generator=rng, dtype=F64)
    return torch.cat((xy, z[:, None]), 1).float(), ctrl.float()


def _projection_vjp(inputs, degree, distance_only, device, *, host_fallback=False, rows=()):
    knots = _clamped_uniform_knots(inputs[1].shape[0], degree)
    args = tuple(t.to(device=device, dtype=F64 if device == "cpu" else F32).requires_grad_()
                 for t in inputs)
    x, p, *weights = args
    if distance_only:
        outputs = (ops.project_surface_distance(x, p, knots, knots, degree, degree, *weights, max_iter=32),)
    else:
        outputs = ops.project_surface(x, p, knots, knots, degree, degree, *weights, max_iter=32)
    assert hasattr(outputs[-1].grad_fn, "surface_project_state") == (device == "mps" and not host_fallback)
    loss = sum(t.sum() for t in outputs)
    if weights:
        loss = loss + outputs[-1][0]
    grads = torch.autograd.grad(loss, args, retain_graph=bool(rows))
    if rows:
        near_loss = sum(t[i].sum() for t in outputs for i in rows)
        grads += torch.autograd.grad(near_loss, p)
    return tuple(g.cpu().double() for g in grads)


@pytest.mark.requires_capability("mps")
@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS unavailable")
@pytest.mark.parametrize("distance_only", [False, True])
def test_mps_near_contact_cubic_reprojection(distance_only):
    inputs = _rt230_projection_inputs()
    rows = (3742, 839, 3715)
    expected = _projection_vjp(inputs, 3, distance_only, "cpu", rows=rows)
    mode = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        with patch.object(ops, "_host_project_surface_backward", side_effect=AssertionError):
            actual = _projection_vjp(inputs, 3, distance_only, "mps", rows=rows)
    finally:
        torch.set_deterministic_debug_mode(mode)
    torch.testing.assert_close(actual[0], expected[0], atol=5e-4, rtol=0)
    assert (actual[1] - expected[1]).abs().max() <= 1e-4 * expected[1].abs().max()
    torch.testing.assert_close(actual[2], expected[2], atol=1e-4, rtol=0)


@pytest.mark.requires_capability("mps")
@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS unavailable")
@pytest.mark.parametrize("distance_only", [False, True])
@pytest.mark.parametrize("offset", [0.99e-6, 3e-6, 1.01e-5])
def test_mps_signed_rational_projection_guards(distance_only, offset):
    ctrl = torch.tensor([[[-1, -1, .125], [-1, 1, -.0625]],
                         [[1, -1, -.0625], [1, 1, .125]]], dtype=F32)
    weights = torch.tensor([[1, 2], [2, 1]], dtype=F32)
    scale = torch.linalg.vector_norm(ctrl.amax((0, 1)) - ctrl.amin((0, 1)))
    targets = torch.zeros((2, 3), dtype=F32)
    targets[:, 2] = torch.tensor([1, -1]) * offset * scale
    inputs = targets, ctrl, weights
    expected = _projection_vjp(inputs, 1, distance_only, "cpu")
    actual = _projection_vjp(inputs, 1, distance_only, "mps", host_fallback=offset < 1e-6)
    for got, want, tol in zip(actual, expected, (5e-4, 1e-4, 1e-4), strict=True):
        torch.testing.assert_close(got, want, atol=tol, rtol=0)


@pytest.mark.requires_capability("mps")
@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS unavailable")
def test_mps_normal_mask_preserves_nonregular_rows_without_scalar_reads():
    from rtgeomdl.torch import _surface_project as sp

    axis = SimpleNamespace(u_min=0., u_max=1., dom_width=1.)
    u = torch.tensor([.5, .5, 0., 1., .5, .5, .5, .5, .5, .5, .5], device="mps", dtype=F32)
    v = torch.full_like(u, .5)
    v[3] = 0.
    scale = torch.ones_like(u)
    d = u.new_tensor([3e-6, 1e-5, 3e-6, 3e-6, 1e-6, 1.01e-5, 3e-6, 3e-6, 3e-6, 3e-6, 0.])
    su = u.new_tensor([[1., 0., 0.]]).repeat(len(u), 1)
    sv = u.new_tensor([[0., 1., 0.]]).repeat(len(u), 1)
    sv[6] = 0.
    sv[7] = u.new_tensor([1., 1e-5, 0.])
    r = torch.stack((1e-7 * scale, torch.zeros_like(u), d), -1)
    r[1, 2] *= -1
    r[8, 0] = 1e-6
    targets = torch.zeros_like(r)
    targets[9, 2] = 100.
    raw = r / d.clamp_min(1e-30)[:, None]
    raw[-1] = 0.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        result = sp._near_contact_direction(raw, targets, r, d, scale, u, v, axis, axis, su, sv)
    assert not {"aten::_local_scalar_dense", "aten::item"}.intersection(e.key for e in prof.key_averages())
    expected = raw.cpu()
    expected[:2, 0] = 0.
    torch.testing.assert_close(result.cpu(), expected, atol=0., rtol=0.)


def test_projection_static_span_metadata():
    from rtgeomdl.torch import _triton_surface_project as fused

    u = SimpleNamespace(n_ctrl=7, degree=3, f64_plan=SimpleNamespace(_stop=6))
    v = SimpleNamespace(n_ctrl=3, degree=2, f64_plan=SimpleNamespace(_stop=3))
    meta = fused._metadata(u, v, 3, True, False)
    assert meta["EU"] == (5, 2)
    assert meta["EV"] == (2, 0)
    assert fused.search_depth(4099, 2) == 13
