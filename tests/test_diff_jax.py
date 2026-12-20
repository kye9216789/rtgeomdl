from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.test_util import check_grads

import rtgeomdl as rt
from rtgeomdl import jax as rtj


def _curve_fixture(rational: bool = True) -> tuple[np.ndarray, int, jax.Array, jax.Array | None]:
    knots = np.array([0.0, 0.0, 0.0, 0.0, 0.45, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    ctrlpts = jnp.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 1.1, 0.2],
            [1.2, 0.7, -0.3],
            [1.9, -0.4, 0.5],
            [2.5, 0.3, 0.1],
        ],
        dtype=jnp.float64,
    )
    weights = jnp.array([1.0, 1.6, 0.75, 1.3, 0.9], dtype=jnp.float64) if rational else None
    return knots, 3, ctrlpts, weights


def _surface_fixture(
    rational: bool = True,
) -> tuple[np.ndarray, np.ndarray, int, int, jax.Array, jax.Array | None]:
    ku = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
    kv = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    nu, nv = 4, 3
    p_np = np.zeros((nu, nv, 3), dtype=np.float64)
    w_np = np.ones((nu, nv), dtype=np.float64)
    for i in range(nu):
        u = i / (nu - 1)
        for j in range(nv):
            v = j / (nv - 1)
            p_np[i, j] = [
                2.0 * u - 0.2 * v,
                1.6 * v + 0.15 * u,
                0.3 * np.sin(3.0 * u) * np.cos(2.0 * v),
            ]
            w_np[i, j] = 0.7 + 0.5 * abs(np.cos(i + 2 * j))
    return (
        ku,
        kv,
        2,
        2,
        jnp.array(p_np, dtype=jnp.float64),
        jnp.array(w_np, dtype=jnp.float64) if rational else None,
    )


@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("deriv_order", [0, 1, 2, 4])
def test_jax_tier1_curve_jit_vmap_check_grads_and_bcoo(rational: bool, deriv_order: int) -> None:
    knots, deg, ctrlpts, weights = _curve_fixture(rational)
    params_np = np.array([0.08, 0.33, 0.67, 0.91], dtype=np.float64)
    eval_fn = rtj.make_curve_eval_fn(knots, deg, params_np, deriv_order=deriv_order)
    jitted = jax.jit(eval_fn)

    if rational:
        assert weights is not None
        check_grads(jitted, (ctrlpts, weights), order=2 if deriv_order <= 1 else 1, modes=["rev"], eps=1e-6)
        p_batch = jnp.stack([ctrlpts, ctrlpts * 1.4 + 0.2], axis=0)
        w_batch = jnp.stack([weights, weights * 0.8 + 0.1], axis=0)
        vout = jax.jit(jax.vmap(eval_fn))(p_batch, w_batch)
        np.testing.assert_allclose(np.asarray(vout[0]), np.asarray(jitted(ctrlpts, weights)), atol=1e-13)
    else:
        check_grads(jitted, (ctrlpts,), order=2 if deriv_order <= 1 else 1, modes=["rev"], eps=1e-6)
        if deriv_order == 0:
            bcoo = rtj.basis_matrix_jax_bcoo(knots, deg, params_np)
            np.testing.assert_allclose(
                np.asarray(bcoo @ ctrlpts), np.asarray(jitted(ctrlpts)), atol=1e-13
            )


@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("grid", [True, False])
def test_jax_tier1_surface_jit_vmap_and_check_grads(rational: bool, grid: bool) -> None:
    ku, kv, pu, pv, ctrlpts, weights = _surface_fixture(rational)
    if grid:
        us_np = np.array([0.08, 0.42, 0.88], dtype=np.float64)
        vs_np = np.array([0.15, 0.72], dtype=np.float64)
    else:
        us_np = np.array([0.08, 0.37, 0.66, 0.92], dtype=np.float64)
        vs_np = np.array([0.15, 0.51, 0.29, 0.84], dtype=np.float64)

    eval_fn = jax.jit(rtj.make_surface_eval_fn(ku, kv, pu, pv, us_np, vs_np, grid=grid))
    if rational:
        assert weights is not None
        check_grads(eval_fn, (ctrlpts, weights), order=2, modes=["rev"], eps=1e-6)
    else:
        check_grads(eval_fn, (ctrlpts,), order=2, modes=["rev"], eps=1e-6)


@pytest.mark.parametrize("rational", [False, True])
def test_jax_tier2_eval_jit_and_check_grads(rational: bool) -> None:
    knots, deg, ctrlpts, weights = _curve_fixture(rational)
    u = jnp.array([0.11, 0.34, 0.67, 0.89], dtype=jnp.float64)

    if rational:
        assert weights is not None
        check_grads(
            jax.jit(lambda u_, p_, w_: rtj.eval_curve(u_, p_, knots, deg, w_)),
            (u, ctrlpts, weights),
            order=1,
            modes=["rev"],
            eps=1e-6,
        )
        check_grads(
            jax.jit(lambda u_, p_, w_: rtj.eval_curve_ders(u_, p_, knots, deg, 2, w_)),
            (u, ctrlpts, weights),
            order=1,
            modes=["rev"],
            eps=1e-6,
        )
    else:
        check_grads(
            jax.jit(lambda u_, p_: rtj.eval_curve(u_, p_, knots, deg)),
            (u, ctrlpts),
            order=1,
            modes=["rev"],
            eps=1e-6,
        )
        check_grads(
            jax.jit(lambda u_, p_: rtj.eval_curve_ders(u_, p_, knots, deg, 2)),
            (u, ctrlpts),
            order=1,
            modes=["rev"],
            eps=1e-6,
        )

    ku, kv, pu, pv, s_ctrl, s_w = _surface_fixture(rational)
    us = jnp.array([0.13, 0.61, 0.87], dtype=jnp.float64)
    vs = jnp.array([0.22, 0.74, 0.41], dtype=jnp.float64)
    us_g = jnp.array([0.13, 0.61, 0.87], dtype=jnp.float64)
    vs_g = jnp.array([0.22, 0.74], dtype=jnp.float64)

    if rational:
        assert s_w is not None
        check_grads(
            jax.jit(lambda u_, v_, p_, w_: rtj.eval_surface(u_, v_, p_, ku, kv, pu, pv, w_)),
            (us, vs, s_ctrl, s_w),
            order=1,
            modes=["rev"],
            eps=1e-6,
        )
        check_grads(
            jax.jit(lambda u_, v_, p_, w_: rtj.eval_surface_grid(u_, v_, p_, ku, kv, pu, pv, w_)),
            (us_g, vs_g, s_ctrl, s_w),
            order=1,
            modes=["rev"],
            eps=1e-6,
        )
    else:
        check_grads(
            jax.jit(lambda u_, v_, p_: rtj.eval_surface(u_, v_, p_, ku, kv, pu, pv)),
            (us, vs, s_ctrl),
            order=1,
            modes=["rev"],
            eps=1e-6,
        )
        check_grads(
            jax.jit(lambda u_, v_, p_: rtj.eval_surface_grid(u_, v_, p_, ku, kv, pu, pv)),
            (us_g, vs_g, s_ctrl),
            order=1,
            modes=["rev"],
            eps=1e-6,
        )


@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("squared", [False, True])
def test_jax_tier2_project_and_lsq_check_grads(rational: bool, squared: bool) -> None:
    knots, deg, ctrlpts, weights = _curve_fixture(rational)
    targets = jnp.array(
        [[0.75, 0.95, 0.4], [1.7, -0.8, 0.6], [-0.5, -0.6, 0.2]], dtype=jnp.float64
    )

    if rational:
        assert weights is not None
        check_grads(
            jax.jit(
                lambda x_, p_, w_: rtj.project_curve_distance(
                    x_, p_, knots, deg, w_, squared=squared
                )
            ),
            (targets, ctrlpts, weights),
            order=1,
            modes=["rev"],
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
        check_grads(
            jax.jit(
                lambda x_, p_, w_: rtj.project_curve(
                    x_, p_, knots, deg, w_, squared_dist=squared
                )
            ),
            (targets, ctrlpts, weights),
            order=1,
            modes=["rev"],
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
    else:
        check_grads(
            jax.jit(
                lambda x_, p_: rtj.project_curve_distance(x_, p_, knots, deg, squared=squared)
            ),
            (targets, ctrlpts),
            order=1,
            modes=["rev"],
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
        check_grads(
            jax.jit(lambda x_, p_: rtj.project_curve(x_, p_, knots, deg, squared_dist=squared)),
            (targets, ctrlpts),
            order=1,
            modes=["rev"],
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

    ku, kv, pu, pv, s_ctrl, s_w = _surface_fixture(rational)
    s_targets = jnp.array(
        [[0.45, 0.65, 0.55], [1.55, 1.15, -0.45], [-0.8, -0.7, 0.4]], dtype=jnp.float64
    )
    if rational:
        assert s_w is not None
        check_grads(
            jax.jit(
                lambda x_, p_, w_: rtj.project_surface_distance(
                    x_, p_, ku, kv, pu, pv, w_, squared=squared
                )
            ),
            (s_targets, s_ctrl, s_w),
            order=1,
            modes=["rev"],
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
        check_grads(
            jax.jit(
                lambda x_, p_, w_: rtj.project_surface(
                    x_, p_, ku, kv, pu, pv, w_, squared_dist=squared
                )
            ),
            (s_targets, s_ctrl, s_w),
            order=1,
            modes=["rev"],
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
    else:
        check_grads(
            jax.jit(
                lambda x_, p_: rtj.project_surface_distance(
                    x_, p_, ku, kv, pu, pv, squared=squared
                )
            ),
            (s_targets, s_ctrl),
            order=1,
            modes=["rev"],
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
        check_grads(
            jax.jit(
                lambda x_, p_: rtj.project_surface(x_, p_, ku, kv, pu, pv, squared_dist=squared)
            ),
            (s_targets, s_ctrl),
            order=1,
            modes=["rev"],
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )


def test_jax_lsq_fit_and_cross_framework_torch_parity() -> None:
    torch = pytest.importorskip("torch")
    from rtgeomdl import torch as rtt

    t = np.linspace(0.0, 1.0, 14, dtype=np.float64)
    pts_np = np.ascontiguousarray(np.column_stack([t, np.sin(3.0 * t), np.cos(2.0 * t)]))
    knots_c = rt.approx_knots(3, 7, t)
    pw = np.linspace(0.7, 1.4, 14, dtype=np.float64)
    pts_j = jnp.array(pts_np, dtype=jnp.float64)

    for pin in (False, True):
        for lam in (0.0, 0.03):
            check_grads(
                jax.jit(
                    lambda q_: rtj.fit_curve_lsq(
                        q_,
                        3,
                        7,
                        params=t,
                        knots=knots_c,
                        point_weights=pw,
                        pin_endpoints=pin,
                        smoothing_lambda=lam,
                    )[0]
                ),
                (pts_j,),
                order=1,
                modes=["rev"],
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )

    u = np.linspace(0.0, 1.0, 7, dtype=np.float64)
    v = np.linspace(0.0, 1.0, 6, dtype=np.float64)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    grid_np = np.ascontiguousarray(np.stack([uu, vv, np.sin(2.0 * uu) * np.cos(2.0 * vv)], axis=-1))
    ku = rt.approx_knots(2, 5, u)
    kv = rt.approx_knots(2, 4, v)
    grid_j = jnp.array(grid_np, dtype=jnp.float64)
    check_grads(
        jax.jit(
            lambda g_: rtj.fit_surface_lsq(
                g_,
                2,
                2,
                5,
                4,
                params_u=u,
                params_v=v,
                knots_u=ku,
                knots_v=kv,
                pin_endpoints=True,
                smoothing_lambda=0.02,
            )[0]
        ),
        (grid_j,),
        order=1,
        modes=["rev"],
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    knots, deg, p_j, w_j = _curve_fixture(True)
    assert w_j is not None
    x_np = np.array([[0.75, 0.95, 0.4], [1.7, -0.8, 0.6]], dtype=np.float64)
    x_j = jnp.array(x_np, dtype=jnp.float64)

    gx_j, gp_j, gw_j = jax.grad(
        lambda x_, p_, w_: jnp.sum(
            rtj.project_curve_distance(x_, p_, knots, deg, w_, squared=True)
        ),
        argnums=(0, 1, 2),
    )(x_j, p_j, w_j)

    x_t = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    p_t = torch.tensor(np.asarray(p_j), dtype=torch.float64, requires_grad=True)
    w_t = torch.tensor(np.asarray(w_j), dtype=torch.float64, requires_grad=True)
    rtt.project_curve_distance(x_t, p_t, knots, deg, w_t, squared=True).sum().backward()

    assert x_t.grad is not None and p_t.grad is not None and w_t.grad is not None
    np.testing.assert_allclose(np.asarray(gx_j), x_t.grad.numpy(), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(gp_j), p_t.grad.numpy(), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(gw_j), w_t.grad.numpy(), atol=1e-12, rtol=1e-12)


def test_jax_edge_cases_float32_empty_batch_singular_and_auto_lsq() -> None:
    knots, deg, p_f64, w_f64 = _curve_fixture(True)
    assert w_f64 is not None
    p_f32 = p_f64.astype(jnp.float32)
    w_f32 = w_f64.astype(jnp.float32)
    u_f32 = jnp.array([0.2, 0.7], dtype=jnp.float32)

    fn_t1 = jax.jit(rtj.make_curve_eval_fn(knots, deg, np.array([0.2, 0.7]), deriv_order=1))
    out_t1 = fn_t1(p_f32, w_f32)
    assert out_t1.dtype == jnp.float32
    gp_t1, gw_t1 = jax.grad(lambda p_, w_: jnp.sum(fn_t1(p_, w_) ** 2), argnums=(0, 1))(
        p_f32, w_f32
    )
    assert gp_t1.dtype == jnp.float32 and gw_t1.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(gp_t1))) and bool(jnp.all(jnp.isfinite(gw_t1)))

    gu_t2, gp_t2, gw_t2 = jax.jit(
        jax.grad(lambda u_, p_, w_: jnp.sum(rtj.eval_curve(u_, p_, knots, deg, w_)), argnums=(0, 1, 2))
    )(u_f32, p_f32, w_f32)
    assert gu_t2.dtype == jnp.float32 and gp_t2.dtype == jnp.float32 and gw_t2.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(gu_t2)))

    u_empty = jnp.empty((0,), dtype=jnp.float64)
    out_empty = jax.jit(lambda u_, p_: rtj.eval_curve(u_, p_, knots, deg))(u_empty, p_f64)
    assert out_empty.shape == (0, 3)
    gu_e, gp_e = jax.grad(lambda u_, p_: jnp.sum(rtj.eval_curve(u_, p_, knots, deg)), argnums=(0, 1))(
        u_empty, p_f64
    )
    assert gu_e.shape == (0,) and bool(jnp.all(gp_e == 0.0))

    fn_empty = jax.jit(rtj.make_curve_eval_fn(knots, deg, np.empty((0,), dtype=np.float64)))
    assert fn_empty(p_f64).shape == (0, 3)

    k_arc = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    p_arc_np = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    w_arc_np = np.array([1.0, np.sqrt(0.5), 1.0], dtype=np.float64)
    c_arc = rt.NurbsCurve(2, p_arc_np, k_arc, w_arc_np)
    p_arc = jnp.asarray(p_arc_np, dtype=jnp.float64)
    w_arc = jnp.asarray(w_arc_np, dtype=jnp.float64)
    on_curve = np.asarray(c_arc.eval(0.5), dtype=np.float64)
    x_sing = jnp.asarray(np.vstack([[0.0, 0.0], on_curve]), dtype=jnp.float64)

    gx_d, gp_d, gw_d = jax.grad(
        lambda x_, p_, w_: jnp.sum(rtj.project_curve_distance(x_, p_, k_arc, 2, w_, squared=False)),
        argnums=(0, 1, 2),
    )(x_sing, p_arc, w_arc)
    assert bool(jnp.all(jnp.isfinite(gx_d)))
    assert bool(jnp.all(jnp.isfinite(gp_d)))
    assert bool(jnp.all(jnp.isfinite(gw_d)))
    np.testing.assert_allclose(np.asarray(gx_d[1]), np.zeros(2), atol=1e-14)

    gx_p, gp_p, gw_p = jax.grad(
        lambda x_, p_, w_: jnp.sum(rtj.project_curve(x_, p_, k_arc, 2, w_)[0]),
        argnums=(0, 1, 2),
    )(x_sing, p_arc, w_arc)
    assert bool(jnp.all(jnp.isfinite(gx_p)))
    assert bool(jnp.all(jnp.isfinite(gp_p)))
    assert bool(jnp.all(jnp.isfinite(gw_p)))
    np.testing.assert_allclose(np.asarray(gx_p[0]), np.zeros(2), atol=1e-14)

    t = np.linspace(0.0, 1.0, 12, dtype=np.float64)
    pts_auto = jnp.array(np.column_stack([t, np.sin(2.0 * t)]), dtype=jnp.float64)
    ctrl_auto, kv_auto, pv_auto = jax.jit(lambda q_: rtj.fit_curve_lsq(q_, 3, 6))(pts_auto)
    assert ctrl_auto.shape == (6, 2)
    assert kv_auto.shape == (10,)
    assert pv_auto.shape == (12,)
    gq_auto = jax.jit(jax.grad(lambda q_: jnp.sum(rtj.fit_curve_lsq(q_, 3, 6)[0] ** 2)))(pts_auto)
    gq_fixed = jax.jit(
        jax.grad(
            lambda q_: jnp.sum(
                rtj.fit_curve_lsq(
                    q_, 3, 6, params=np.asarray(pv_auto), knots=np.asarray(kv_auto)
                )[0]
                ** 2
            )
        )
    )(pts_auto)
    np.testing.assert_allclose(np.asarray(gq_auto), np.asarray(gq_fixed), atol=1e-12, rtol=1e-12)

    u = np.linspace(0.0, 1.0, 6, dtype=np.float64)
    v = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    grid_auto = jnp.array(np.stack([uu, vv, np.sin(uu) * np.cos(vv)], axis=-1), dtype=jnp.float64)
    gs_auto = jax.jit(
        jax.grad(lambda g_: jnp.sum(rtj.fit_surface_lsq(g_, 2, 2, 4, 4)[0] ** 2))
    )(grid_auto)
    assert gs_auto.shape == (6, 5, 3) and bool(jnp.all(jnp.isfinite(gs_auto)))

    ku, kv, pu, pv, s_ctrl, s_w = _surface_fixture(True)
    assert s_w is not None
    surf_fn = rtj.make_surface_eval_fn(ku, kv, pu, pv, np.array([0.2, 0.7]), np.array([0.3, 0.8]), grid=True)
    s_out = jax.jit(jax.vmap(surf_fn))(
        jnp.stack([s_ctrl, s_ctrl * 1.2]), jnp.stack([s_w, s_w * 0.9])
    )
    np.testing.assert_allclose(np.asarray(s_out[0]), np.asarray(surf_fn(s_ctrl, s_w)), atol=1e-13)

    u_batch = jnp.array([[0.15, 0.72], [0.25, 0.81]], dtype=jnp.float64)
    p_batch = jnp.stack([p_f64, p_f64 * 1.15 + 0.1], axis=0)
    w_batch = jnp.stack([w_f64, w_f64 * 0.9 + 0.1], axis=0)
    vmap_grad_fn = jax.jit(
        jax.vmap(
            jax.grad(
                lambda u_, p_, w_: jnp.sum(rtj.eval_curve(u_, p_, knots, deg, w_) ** 2),
                argnums=(0, 1, 2),
            )
        )
    )
    gu_v, gp_v, gw_v = vmap_grad_fn(u_batch, p_batch, w_batch)
    gu_0, gp_0, gw_0 = jax.grad(
        lambda u_, p_, w_: jnp.sum(rtj.eval_curve(u_, p_, knots, deg, w_) ** 2),
        argnums=(0, 1, 2),
    )(u_batch[0], p_batch[0], w_batch[0])
    np.testing.assert_allclose(np.asarray(gu_v[0]), np.asarray(gu_0), atol=1e-12)
    np.testing.assert_allclose(np.asarray(gp_v[0]), np.asarray(gp_0), atol=1e-12)
    np.testing.assert_allclose(np.asarray(gw_v[0]), np.asarray(gw_0), atol=1e-12)

    x_mix32 = jnp.array([[0.75, 0.95, 0.4]], dtype=jnp.float32)
    d_mix = rtj.project_curve_distance(x_mix32, p_f64, knots, deg, w_f64, squared=True)
    assert d_mix.dtype == jnp.float64
    gx_m, gp_m, gw_m = jax.grad(
        lambda x_, p_, w_: jnp.sum(rtj.project_curve_distance(x_, p_, knots, deg, w_, squared=True)),
        argnums=(0, 1, 2),
    )(x_mix32, p_f64, w_f64)
    assert gx_m.dtype == jnp.float32 and gp_m.dtype == jnp.float64 and gw_m.dtype == jnp.float64


def test_jax_extreme_stability_int_promotion_f16_and_extreme_scales() -> None:
    kv = np.array([0.0, 0.0, 0.0, 2.0, 2.0, 2.0], dtype=np.float64)
    y_int = rtj.eval_curve(
        jnp.array([1], dtype=jnp.int32),
        jnp.array([[0, 0], [1, 3], [2, 1]], dtype=jnp.int32),
        kv,
        2,
    )
    assert jnp.issubdtype(y_int.dtype, jnp.floating)
    np.testing.assert_allclose(np.asarray(y_int), np.array([[1.0, 1.75]]), atol=1e-6)

    fit_int, _, _ = rtj.fit_curve_lsq(
        jnp.array([[0, 0], [1, 2], [2, 1], [3, 3], [4, 0]], dtype=jnp.int32), 2, 4
    )
    assert jnp.issubdtype(fit_int.dtype, jnp.floating)
    assert bool(jnp.all(jnp.isfinite(fit_int)))

    g_mixed_int = jax.grad(
        lambda p_: jnp.sum(rtj.eval_curve(jnp.array([1], dtype=jnp.int32), p_, kv, 2))
    )(jnp.array([[0.0, 0.0], [1.0, 3.0], [2.0, 1.0]], dtype=jnp.float64))
    assert bool(jnp.all(jnp.isfinite(g_mixed_int)))

    kv3 = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    cp_np = np.array(
        [[0.0, 0.0, 0.0], [0.5, 1.4, -0.2], [1.5, -0.6, 0.9], [2.5, 1.1, 0.3], [3.5, 0.0, 0.0]],
        dtype=np.float64,
    )
    w_np = np.array([1.0, 2.0, 0.5, 1.8, 1.0], dtype=np.float64)
    efn = rtj.make_curve_eval_fn(kv3, 3, np.linspace(0.0, 1.0, 16))
    for dt in (jnp.float16, jnp.bfloat16):
        cp_hi = jnp.asarray(cp_np * 1e4, dtype=dt)
        w_hi = jnp.asarray(w_np * 10.0, dtype=dt)
        pts_hi = efn(cp_hi, w_hi)
        assert bool(jnp.all(jnp.isfinite(pts_hi)))
        y_hi, (gcp_hi, gw_hi) = jax.value_and_grad(
            lambda c, w: jnp.mean(efn(c, w).astype(jnp.float32)), argnums=(0, 1)
        )(cp_hi, w_hi)
        assert bool(jnp.isfinite(y_hi)) and bool(jnp.all(jnp.isfinite(gcp_hi))) and bool(jnp.all(jnp.isfinite(gw_hi)))

        cp_lo = jnp.asarray(cp_np, dtype=dt)
        w_lo = jnp.asarray(w_np * 1e-4, dtype=dt)
        pts_lo = efn(cp_lo, w_lo)
        assert bool(jnp.all(jnp.isfinite(pts_lo)))
        y_lo, (gcp_lo, gw_lo) = jax.value_and_grad(
            lambda c, w: jnp.mean(efn(c, w).astype(jnp.float32)), argnums=(0, 1)
        )(cp_lo, w_lo)
        assert bool(jnp.isfinite(y_lo)) and bool(jnp.all(jnp.isfinite(gcp_lo))) and bool(jnp.all(jnp.isfinite(gw_lo)))

    for sc in (1e-200, 1e200):
        cp_sc = jnp.asarray(np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 0.0]]) * sc, dtype=jnp.float64)
        tgt_sc = jnp.asarray(np.array([[0.5, 0.45]]) * sc, dtype=jnp.float64)
        gt, gc = jax.grad(
            lambda t_, c_: jnp.sum(rtj.project_curve(t_, c_, np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]), 2)[2]),
            argnums=(0, 1),
        )(tgt_sc, cp_sc)
        assert bool(jnp.all(jnp.isfinite(gt))) and bool(jnp.all(jnp.isfinite(gc)))
