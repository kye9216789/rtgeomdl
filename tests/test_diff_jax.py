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
        np.testing.assert_allclose(np.asarray(vout[0]), np.asarray(jitted(ctrlpts, weights)), atol=1e-13, rtol=0)
    else:
        check_grads(jitted, (ctrlpts,), order=2 if deriv_order <= 1 else 1, modes=["rev"], eps=1e-6)
        if deriv_order == 0:
            bcoo = rtj.basis_matrix_jax_bcoo(knots, deg, params_np)
            np.testing.assert_allclose(
                np.asarray(bcoo @ ctrlpts), np.asarray(jitted(ctrlpts)), atol=1e-13, rtol=0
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
    np.testing.assert_allclose(np.asarray(gx_d[1]), np.zeros(2), atol=1e-14, rtol=0)

    gx_p, gp_p, gw_p = jax.grad(
        lambda x_, p_, w_: jnp.sum(rtj.project_curve(x_, p_, k_arc, 2, w_)[0]),
        argnums=(0, 1, 2),
    )(x_sing, p_arc, w_arc)
    assert bool(jnp.all(jnp.isfinite(gx_p)))
    assert bool(jnp.all(jnp.isfinite(gp_p)))
    assert bool(jnp.all(jnp.isfinite(gw_p)))
    np.testing.assert_allclose(np.asarray(gx_p[0]), np.zeros(2), atol=1e-14, rtol=0)

    t = np.linspace(0.0, 1.0, 12, dtype=np.float64)
    pts_auto = jnp.array(np.column_stack([t, np.sin(2.0 * t)]), dtype=jnp.float64)
    ctrl_auto, kv_auto, pv_auto = jax.jit(lambda q_: rtj.fit_curve_lsq(q_, 3, 6))(pts_auto)
    assert ctrl_auto.shape == (6, 2)
    assert kv_auto.shape == (10,)
    assert pv_auto.shape == (12,)
    check_grads(
        lambda q_: rtj.fit_curve_lsq(q_, 3, 6)[0],
        (pts_auto,),
        order=1,
        modes=["rev"],
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )
    check_grads(
        lambda q_: rtj.fit_curve_lsq(q_, 3, 6, method="centripetal", smoothing_lambda=0.03),
        (pts_auto,),
        order=1,
        modes=["rev"],
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    u = np.linspace(0.0, 1.0, 6, dtype=np.float64)
    v = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    grid_auto = jnp.array(np.stack([uu, vv, np.sin(uu) * np.cos(vv)], axis=-1), dtype=jnp.float64)
    check_grads(
        lambda g_: rtj.fit_surface_lsq(g_, 2, 2, 4, 4, smoothing_lambda=0.02),
        (grid_auto,),
        order=1,
        modes=["rev"],
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    ku, kv, pu, pv, s_ctrl, s_w = _surface_fixture(True)
    assert s_w is not None
    surf_fn = rtj.make_surface_eval_fn(ku, kv, pu, pv, np.array([0.2, 0.7]), np.array([0.3, 0.8]), grid=True)
    s_out = jax.jit(jax.vmap(surf_fn))(
        jnp.stack([s_ctrl, s_ctrl * 1.2]), jnp.stack([s_w, s_w * 0.9])
    )
    np.testing.assert_allclose(np.asarray(s_out[0]), np.asarray(surf_fn(s_ctrl, s_w)), atol=1e-13, rtol=0)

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
    np.testing.assert_allclose(np.asarray(gu_v[0]), np.asarray(gu_0), atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.asarray(gp_v[0]), np.asarray(gp_0), atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.asarray(gw_v[0]), np.asarray(gw_0), atol=1e-12, rtol=0)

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
    np.testing.assert_allclose(np.asarray(y_int), np.array([[1.0, 1.75]]), atol=1e-6, rtol=0)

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

    n_big = 140
    kv_big = rt.generate_uniform_knots(3, n_big)
    u_big = np.linspace(0.0, 1.0, 25, dtype=np.float64)
    rng = np.random.default_rng(91)
    cp_big = jnp.asarray(rng.standard_normal((n_big, 3)), dtype=jnp.float64)
    w_big = jnp.asarray(1.0 + 0.3 * np.abs(rng.standard_normal(n_big)), dtype=jnp.float64)
    for d_ord in (0, 2):
        fn_big = rtj.make_curve_eval_fn(kv_big, 3, u_big, deriv_order=d_ord)
        out_big = jax.jit(fn_big)(cp_big, w_big)
        ref_big = (
            rtj.eval_curve(jnp.asarray(u_big), cp_big, kv_big, 3, w_big)
            if d_ord == 0
            else rtj.eval_curve_ders(jnp.asarray(u_big), cp_big, kv_big, 3, d_ord, w_big)
        )
        np.testing.assert_allclose(np.asarray(out_big), np.asarray(ref_big), atol=1e-12, rtol=1e-12)

    for w_sc in (1e-200, 1e200):
        cp_e = jnp.asarray(cp_np, dtype=jnp.float64)
        w_e = jnp.asarray(w_np * w_sc, dtype=jnp.float64)
        ye, (ge_cp, ge_w) = jax.value_and_grad(lambda c, w: jnp.sum(efn(c, w)), argnums=(0, 1))(cp_e, w_e)
        assert bool(jnp.isfinite(ye)) and bool(jnp.all(jnp.isfinite(ge_cp))) and bool(jnp.all(jnp.isfinite(ge_w)))


def test_jax_tier1_broadcast_subnormal_and_disjoint_weights() -> None:
    kv = rt.generate_uniform_knots(2, 4)
    u = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    rng = np.random.default_rng(17)

    fc = rtj.make_curve_eval_fn(kv, 2, u)
    cp_b = jnp.asarray(rng.standard_normal((3, 4, 3)), dtype=jnp.float64)
    w_s = jnp.array([1.0, 1.5, 0.8, 1.2], dtype=jnp.float64)
    out = fc(cp_b, w_s)
    assert out.shape == (3, 5, 3)
    for b in range(3):
        np.testing.assert_allclose(np.asarray(out[b]), np.asarray(fc(cp_b[b], w_s)), atol=1e-13, rtol=0)

    cp_2 = jnp.asarray(rng.standard_normal((2, 1, 4, 3)), dtype=jnp.float64)
    w_2 = jnp.asarray(1.0 + 0.3 * np.abs(rng.standard_normal((3, 4))), dtype=jnp.float64)
    out_2 = fc(cp_2, w_2)
    assert out_2.shape == (2, 3, 5, 3)

    cp_rev = jnp.asarray(rng.standard_normal((4, 3)), dtype=jnp.float64)
    w_rev = jnp.asarray(1.0 + 0.3 * np.abs(rng.standard_normal((3, 4))), dtype=jnp.float64)
    out_rev = fc(cp_rev, w_rev)
    assert out_rev.shape == (3, 5, 3)

    for grid in (True, False):
        fs = rtj.make_surface_eval_fn(kv, kv, 2, 2, u, u, grid=grid)
        scp_b = jnp.asarray(rng.standard_normal((3, 4, 4, 3)), dtype=jnp.float64)
        sw_s = jnp.asarray(1.0 + 0.2 * np.abs(rng.standard_normal((4, 4))), dtype=jnp.float64)
        expected = (3, 5, 5, 3) if grid else (3, 5, 3)
        assert fs(scp_b, sw_s).shape == expected
        sw_r = jnp.asarray(1.0 + 0.2 * np.abs(rng.standard_normal((3, 4, 4))), dtype=jnp.float64)
        assert fs(scp_b[0], sw_r).shape == expected

    kv3 = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    cp_base = jnp.array([[0.0, 0.0], [1.0, 2.0], [3.0, 1.0], [4.0, 0.0]], dtype=jnp.float64)
    w_base = jnp.array([1.0, 2.0, 2.0, 1.0], dtype=jnp.float64)
    for d_ord in (0, 1):
        fn_sub = rtj.make_curve_eval_fn(kv3, 3, u, deriv_order=d_ord)
        ref = fn_sub(cp_base, w_base)
        for sc_cp, sc_w in ((1e-305, 1e-307), (1e-300, 1e-300)):
            res = fn_sub(
                jnp.asarray(np.asarray(cp_base) * sc_cp),
                jnp.asarray(np.asarray(w_base) * sc_w),
            )
            exact = ref * sc_cp
            rel = float(jnp.max(jnp.abs(res - exact)) / jnp.max(jnp.abs(exact)))
            assert rel < 1e-10

    kv_d = np.array([0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0], dtype=np.float64)
    cp_f32 = jnp.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0], [3.0, 1.0]], dtype=jnp.float32)
    w_f32 = jnp.array([1e-25, 1e-25, 1e25, 1e25], dtype=jnp.float32)
    u_d = np.array([0.1, 0.9], dtype=np.float64)
    ref_d = rt.NurbsCurve(1, np.asarray(cp_f32, dtype=float), kv_d, np.asarray(w_f32, dtype=float)).eval_batch(u_d)
    for d_ord in (0, 1):
        fn_d = jax.jit(rtj.make_curve_eval_fn(kv_d, 1, u_d, deriv_order=d_ord))
        out_d = fn_d(cp_f32, w_f32)
        assert bool(jnp.all(jnp.isfinite(out_d)))
        if d_ord == 0:
            np.testing.assert_allclose(np.asarray(out_d), ref_d, atol=1e-6, rtol=1e-6)
        gp_d, gw_d = jax.grad(lambda c, w: jnp.sum(fn_d(c, w)), argnums=(0, 1))(cp_f32, w_f32)
        assert bool(jnp.all(jnp.isfinite(gp_d))) and bool(jnp.all(jnp.isfinite(gw_d)))

    fn_v = rtj.make_curve_eval_fn(kv_d, 1, u_d)
    out_vm = jax.jit(jax.vmap(fn_v))(
        jnp.stack([cp_f32, cp_f32]), jnp.stack([jnp.ones(4, dtype=jnp.float32), w_f32])
    )
    assert bool(jnp.all(jnp.isfinite(out_vm)))
    np.testing.assert_allclose(np.asarray(out_vm[0]), ref_d, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(out_vm[1]), ref_d, atol=1e-6, rtol=1e-6)

    for grid in (True, False):
        fs_d = jax.jit(rtj.make_surface_eval_fn(kv_d, kv_d, 1, 1, u_d, u_d, grid=grid))
        scp_np = np.stack(np.meshgrid(np.arange(4), np.arange(4), indexing="ij"), axis=-1).astype(np.float32)
        sw_np = np.outer(np.asarray(w_f32), np.ones(4, dtype=np.float32))
        surf_ref = rt.NurbsSurface(1, 1, scp_np.astype(float), kv_d, kv_d, sw_np.astype(float))
        sref = surf_ref.eval_grid(u_d, u_d) if grid else surf_ref.eval_batch(u_d, u_d)
        scp_d = jnp.asarray(scp_np)
        sw_d = jnp.asarray(sw_np)
        sout_d = fs_d(scp_d, sw_d)
        assert bool(jnp.all(jnp.isfinite(sout_d)))
        np.testing.assert_allclose(np.asarray(sout_d), sref, atol=1e-6, rtol=1e-6)
        gsp_d, gsw_d = jax.grad(lambda c, w: jnp.sum(fs_d(c, w)), argnums=(0, 1))(scp_d, sw_d)
        assert bool(jnp.all(jnp.isfinite(gsp_d))) and bool(jnp.all(jnp.isfinite(gsw_d)))

    kv_m = np.array([0.0, 0.0, 0.5, 1.0, 1.0], dtype=np.float64)
    fn_m = jax.jit(rtj.make_curve_eval_fn(kv_m, 1, np.array([0.5]), deriv_order=0))
    cpm = jnp.array([[0.0, 0.0], [1.0, 2.0], [3.0, 0.0]], dtype=jnp.float64)
    wm = jnp.array([1e200, 1e-200, 1e200], dtype=jnp.float64)
    ym = fn_m(cpm, wm)
    np.testing.assert_allclose(np.asarray(ym), np.array([[1.0, 2.0]]), atol=1e-13, rtol=0)
    gm_p, gm_w = jax.grad(lambda c, w: jnp.sum(fn_m(c, w)), argnums=(0, 1))(cpm, wm)
    assert bool(jnp.all(jnp.isfinite(gm_p))) and bool(jnp.all(jnp.isfinite(gm_w)))


def test_jax_tier2_batched_eval_check_grads() -> None:
    knots, deg, cp_np, w_np = _curve_fixture(True)
    assert w_np is not None
    u = jnp.array([0.15, 0.5, 0.82], dtype=jnp.float64)
    cp_b = jnp.asarray(np.stack([cp_np, cp_np * 1.15 + 0.1], axis=0), dtype=jnp.float64)
    w_s = jnp.asarray(w_np, dtype=jnp.float64)
    w_b = jnp.asarray(np.stack([w_np, w_np * 0.8 + 0.2], axis=0), dtype=jnp.float64)

    check_grads(
        lambda u_, p_, w_: rtj.eval_curve(u_, p_, knots, deg, w_),
        (u, cp_b, w_s),
        order=1,
        modes=["rev"],
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    check_grads(
        lambda u_, p_, w_: rtj.eval_curve_ders(u_, p_, knots, deg, 2, w_),
        (u, cp_b, w_b),
        order=1,
        modes=["rev"],
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    ku, kv, pu, pv, scp_np, sw_np = _surface_fixture(True)
    assert sw_np is not None
    us = jnp.array([0.2, 0.7], dtype=jnp.float64)
    vs = jnp.array([0.3, 0.8], dtype=jnp.float64)
    scp_b = jnp.asarray(np.stack([scp_np, scp_np * 1.1 + 0.05], axis=0), dtype=jnp.float64)
    sw_b = jnp.asarray(np.stack([sw_np, sw_np * 0.9 + 0.1], axis=0), dtype=jnp.float64)
    check_grads(
        lambda u_, v_, p_, w_: rtj.eval_surface(u_, v_, p_, ku, kv, pu, pv, w_),
        (us, vs, scp_b, sw_b),
        order=1,
        modes=["rev"],
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    check_grads(
        lambda u_, v_, p_, w_: rtj.eval_surface_grid(u_, v_, p_, ku, kv, pu, pv, w_),
        (us, vs, scp_b, jnp.asarray(sw_np, dtype=jnp.float64)),
        order=1,
        modes=["rev"],
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_jax_out_dtype_high_order_float16_curve_and_surface() -> None:
    rng = np.random.default_rng(131)
    for dom_max in (1.0, 8.0):
        knots = np.pad(np.linspace(0.0, dom_max, 48 - 7 + 1), 7, "edge")
        params = np.linspace(0.0, dom_max, 64)
        cp16 = jnp.asarray(rng.standard_normal((2, 48, 3)), dtype=jnp.float16)
        fn_f32 = jax.jit(rtj.make_curve_eval_fn(knots, 7, params, deriv_order=4, out_dtype=jnp.float32))
        out = fn_f32(cp16)
        assert out.dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(out)))
        snap_w = 1e-18 if dom_max == 1.0 else 1e-12
        grad_p = jax.grad(lambda p: jnp.mean(fn_f32(p)[..., 0, :] ** 2) + snap_w * jnp.mean(fn_f32(p)[..., 4, :] ** 2))(cp16)
        assert grad_p.dtype == jnp.float16 and bool(jnp.all(jnp.isfinite(grad_p)))

    ku = rt.generate_uniform_knots(2, 5)
    kv = rt.generate_uniform_knots(2, 6)
    sfn = jax.jit(
        rtj.make_surface_eval_fn(
            ku, kv, 2, 2, np.linspace(0.0, 1.0, 8), np.linspace(0.0, 1.0, 8), out_dtype=jnp.float32
        )
    )
    scp16 = jnp.asarray(rng.standard_normal((5, 6, 3)), dtype=jnp.float16)
    sout = sfn(scp16)
    assert sout.dtype == jnp.float32 and bool(jnp.all(jnp.isfinite(sout)))

    with pytest.raises(TypeError, match="out_dtype"):
        rtj.make_curve_eval_fn(ku, 2, np.linspace(0.0, 1.0, 4), out_dtype=jnp.int32)
    with pytest.raises(TypeError, match="out_dtype"):
        rtj.make_surface_eval_fn(ku, kv, 2, 2, np.linspace(0.0, 1.0, 4), np.linspace(0.0, 1.0, 4), out_dtype=jnp.int32)


def test_jax_tier2_empty_batch_and_singleton_weights() -> None:
    rng = np.random.default_rng(132)
    deg = 3
    n_ctrl = 6
    knots = rt.generate_uniform_knots(deg, n_ctrl)
    u = jnp.linspace(0.05, 0.95, 5, dtype=jnp.float64)
    u_empty = jnp.empty((0,), dtype=jnp.float64)

    for p_shape, w_shape, expected_batch in (
        ((0, n_ctrl, 3), None, (0,)),
        ((2, 0, n_ctrl, 3), None, (2, 0)),
        ((0, n_ctrl, 3), (n_ctrl,), (0,)),
        ((0, n_ctrl, 3), (1, n_ctrl), (0,)),
        ((1, n_ctrl, 3), (0, n_ctrl), (0,)),
        ((2, 0, n_ctrl, 3), (1, 1, n_ctrl), (2, 0)),
    ):
        for u_in in (u, u_empty):
            p_in = jnp.ones(p_shape, dtype=jnp.float64)
            if w_shape is None:
                out_c = jax.jit(lambda u_, p_: rtj.eval_curve(u_, p_, knots, deg))(u_in, p_in)
                assert out_c.shape == (*expected_batch, u_in.shape[0], 3)
                gu, gp = jax.jit(
                    jax.grad(lambda u_, p_: jnp.sum(rtj.eval_curve(u_, p_, knots, deg)), argnums=(0, 1))
                )(u_in, p_in)
                assert gu.shape == u_in.shape and bool(jnp.all(gu == 0.0))
                assert gp.shape == p_in.shape and bool(jnp.all(gp == 0.0))

                out_d = jax.jit(lambda u_, p_: rtj.eval_curve_ders(u_, p_, knots, deg, 2))(u_in, p_in)
                assert out_d.shape == (*expected_batch, u_in.shape[0], 3, 3)
                gud, gpd = jax.jit(
                    jax.grad(
                        lambda u_, p_: jnp.sum(rtj.eval_curve_ders(u_, p_, knots, deg, 2)), argnums=(0, 1)
                    )
                )(u_in, p_in)
                assert gud.shape == u_in.shape and bool(jnp.all(gud == 0.0))
                assert gpd.shape == p_in.shape and bool(jnp.all(gpd == 0.0))
            else:
                w_in = jnp.ones(w_shape, dtype=jnp.float64)
                out_c = jax.jit(lambda u_, p_, w_: rtj.eval_curve(u_, p_, knots, deg, w_))(
                    u_in, p_in, w_in
                )
                assert out_c.shape == (*expected_batch, u_in.shape[0], 3)
                gu, gp, gw = jax.jit(
                    jax.grad(
                        lambda u_, p_, w_: jnp.sum(rtj.eval_curve(u_, p_, knots, deg, w_)),
                        argnums=(0, 1, 2),
                    )
                )(u_in, p_in, w_in)
                assert gu.shape == u_in.shape and bool(jnp.all(gu == 0.0))
                assert gp.shape == p_in.shape and bool(jnp.all(gp == 0.0))
                assert gw.shape == w_in.shape and bool(jnp.all(gw == 0.0))

                out_d = jax.jit(lambda u_, p_, w_: rtj.eval_curve_ders(u_, p_, knots, deg, 2, w_))(
                    u_in, p_in, w_in
                )
                assert out_d.shape == (*expected_batch, u_in.shape[0], 3, 3)
                gud, gpd, gwd = jax.jit(
                    jax.grad(
                        lambda u_, p_, w_: jnp.sum(rtj.eval_curve_ders(u_, p_, knots, deg, 2, w_)),
                        argnums=(0, 1, 2),
                    )
                )(u_in, p_in, w_in)
                assert gud.shape == u_in.shape and bool(jnp.all(gud == 0.0))
                assert gpd.shape == p_in.shape and bool(jnp.all(gpd == 0.0))
                assert gwd.shape == w_in.shape and bool(jnp.all(gwd == 0.0))

    with pytest.raises(rt.NurbsError):
        rtj.eval_curve(u, jnp.empty((0, n_ctrl, 0), dtype=jnp.float64), knots, deg)
    with pytest.raises(rt.NurbsError):
        rtj.eval_curve(
            u,
            jnp.empty((0, n_ctrl, 3), dtype=jnp.float64),
            knots,
            deg,
            jnp.ones((0, n_ctrl + 1), dtype=jnp.float64),
        )
    with pytest.raises(ValueError):
        rtj.eval_curve_ders(u, jnp.empty((0, n_ctrl, 3), dtype=jnp.float64), knots, deg, -1)

    p0 = jnp.zeros((0, n_ctrl, 3), dtype=jnp.float64)
    u_ood = jnp.array([1.5], dtype=jnp.float64)
    w_neg = jnp.array([[-1.0, 1.0, 1.0, 1.0, 1.0, 1.0]], dtype=jnp.float64)
    with pytest.raises(rt.NurbsError):
        rtj.eval_curve(u_ood, p0, knots, deg)
    with pytest.raises(rt.NurbsError):
        rtj.eval_curve(u, p0, knots, deg, w_neg)
    with pytest.raises(rt.NurbsError):
        rtj.eval_curve_ders(u_ood, p0, knots, deg, 2)
    with pytest.raises(rt.NurbsError):
        rtj.eval_curve_ders(u, p0, knots, deg, 2, w_neg)
    with pytest.raises(Exception):
        jax.jit(lambda u_, p_: rtj.eval_curve(u_, p_, knots, deg))(u_ood, p0).block_until_ready()
    with pytest.raises(Exception):
        jax.jit(lambda u_, p_, w_: rtj.eval_curve(u_, p_, knots, deg, w_))(
            u, p0, w_neg
        ).block_until_ready()
    with pytest.raises(Exception):
        jax.jit(lambda u_, p_: rtj.eval_curve_ders(u_, p_, knots, deg, 2))(
            u_ood, p0
        ).block_until_ready()
    with pytest.raises(Exception):
        jax.jit(lambda u_, p_, w_: rtj.eval_curve_ders(u_, p_, knots, deg, 2, w_))(
            u, p0, w_neg
        ).block_until_ready()

    pu, pv, nu, nv = 2, 2, 4, 5
    ku = rt.generate_uniform_knots(pu, nu)
    kv = rt.generate_uniform_knots(pv, nv)
    su = jnp.linspace(0.1, 0.9, 4, dtype=jnp.float64)
    sv = jnp.linspace(0.2, 0.8, 4, dtype=jnp.float64)
    sv_grid = jnp.linspace(0.2, 0.8, 3, dtype=jnp.float64)

    sp0 = jnp.zeros((0, nu, nv, 3), dtype=jnp.float64)
    su_ood = jnp.array([1.5, 0.5, 0.5, 0.5], dtype=jnp.float64)
    sw_neg = jnp.ones((1, nu, nv), dtype=jnp.float64).at[0, 1, 2].set(-0.5)
    with pytest.raises(rt.NurbsError):
        rtj.eval_surface(su_ood, sv, sp0, ku, kv, pu, pv)
    with pytest.raises(rt.NurbsError):
        rtj.eval_surface(su, sv, sp0, ku, kv, pu, pv, sw_neg)
    with pytest.raises(rt.NurbsError):
        rtj.eval_surface_grid(su_ood, sv_grid, sp0, ku, kv, pu, pv)
    with pytest.raises(rt.NurbsError):
        rtj.eval_surface_grid(su, sv_grid, sp0, ku, kv, pu, pv, sw_neg)
    with pytest.raises(Exception):
        jax.jit(lambda u_, v_, p_: rtj.eval_surface(u_, v_, p_, ku, kv, pu, pv))(
            su_ood, sv, sp0
        ).block_until_ready()
    with pytest.raises(Exception):
        jax.jit(lambda u_, v_, p_, w_: rtj.eval_surface(u_, v_, p_, ku, kv, pu, pv, w_))(
            su, sv, sp0, sw_neg
        ).block_until_ready()
    with pytest.raises(Exception):
        jax.jit(lambda u_, v_, p_: rtj.eval_surface_grid(u_, v_, p_, ku, kv, pu, pv))(
            su_ood, sv_grid, sp0
        ).block_until_ready()
    with pytest.raises(Exception):
        jax.jit(lambda u_, v_, p_, w_: rtj.eval_surface_grid(u_, v_, p_, ku, kv, pu, pv, w_))(
            su, sv_grid, sp0, sw_neg
        ).block_until_ready()

    for sp_shape, sw_shape, expected_batch in (
        ((0, nu, nv, 3), None, (0,)),
        ((2, 0, nu, nv, 3), (nu, nv), (2, 0)),
        ((0, nu, nv, 3), (1, nu, nv), (0,)),
        ((1, nu, nv, 3), (0, nu, nv), (0,)),
    ):
        sp_in = jnp.ones(sp_shape, dtype=jnp.float64)
        if sw_shape is None:
            out_s = jax.jit(lambda u_, v_, p_: rtj.eval_surface(u_, v_, p_, ku, kv, pu, pv))(
                su, sv, sp_in
            )
            assert out_s.shape == (*expected_batch, 4, 3)
            gu, gv, gp = jax.jit(
                jax.grad(
                    lambda u_, v_, p_: jnp.sum(rtj.eval_surface(u_, v_, p_, ku, kv, pu, pv)),
                    argnums=(0, 1, 2),
                )
            )(su, sv, sp_in)
            assert gu.shape == su.shape and bool(jnp.all(gu == 0.0))
            assert gv.shape == sv.shape and bool(jnp.all(gv == 0.0))
            assert gp.shape == sp_in.shape and bool(jnp.all(gp == 0.0))

            out_g = jax.jit(lambda u_, v_, p_: rtj.eval_surface_grid(u_, v_, p_, ku, kv, pu, pv))(
                su, sv_grid, sp_in
            )
            assert out_g.shape == (*expected_batch, 4, 3, 3)
            gug, gvg, gpg = jax.jit(
                jax.grad(
                    lambda u_, v_, p_: jnp.sum(rtj.eval_surface_grid(u_, v_, p_, ku, kv, pu, pv)),
                    argnums=(0, 1, 2),
                )
            )(su, sv_grid, sp_in)
            assert gug.shape == su.shape and bool(jnp.all(gug == 0.0))
            assert gvg.shape == sv_grid.shape and bool(jnp.all(gvg == 0.0))
            assert gpg.shape == sp_in.shape and bool(jnp.all(gpg == 0.0))
        else:
            sw_in = jnp.ones(sw_shape, dtype=jnp.float64)
            out_s = jax.jit(
                lambda u_, v_, p_, w_: rtj.eval_surface(u_, v_, p_, ku, kv, pu, pv, w_)
            )(su, sv, sp_in, sw_in)
            assert out_s.shape == (*expected_batch, 4, 3)
            gu, gv, gp, gw = jax.jit(
                jax.grad(
                    lambda u_, v_, p_, w_: jnp.sum(
                        rtj.eval_surface(u_, v_, p_, ku, kv, pu, pv, w_)
                    ),
                    argnums=(0, 1, 2, 3),
                )
            )(su, sv, sp_in, sw_in)
            assert gu.shape == su.shape and bool(jnp.all(gu == 0.0))
            assert gv.shape == sv.shape and bool(jnp.all(gv == 0.0))
            assert gp.shape == sp_in.shape and bool(jnp.all(gp == 0.0))
            assert gw.shape == sw_in.shape and bool(jnp.all(gw == 0.0))

            out_g = jax.jit(
                lambda u_, v_, p_, w_: rtj.eval_surface_grid(u_, v_, p_, ku, kv, pu, pv, w_)
            )(su, sv_grid, sp_in, sw_in)
            assert out_g.shape == (*expected_batch, 4, 3, 3)
            gug, gvg, gpg, gwg = jax.jit(
                jax.grad(
                    lambda u_, v_, p_, w_: jnp.sum(
                        rtj.eval_surface_grid(u_, v_, p_, ku, kv, pu, pv, w_)
                    ),
                    argnums=(0, 1, 2, 3),
                )
            )(su, sv_grid, sp_in, sw_in)
            assert gug.shape == su.shape and bool(jnp.all(gug == 0.0))
            assert gvg.shape == sv_grid.shape and bool(jnp.all(gvg == 0.0))
            assert gpg.shape == sp_in.shape and bool(jnp.all(gpg == 0.0))
            assert gwg.shape == sw_in.shape and bool(jnp.all(gwg == 0.0))

    cp_b = jnp.asarray(rng.standard_normal((2, 3, n_ctrl, 2)), dtype=jnp.float64)
    w_sing = jnp.asarray(rng.uniform(0.5, 1.5, (1, 1, n_ctrl)), dtype=jnp.float64)
    u_chk = jnp.linspace(0.1, 0.9, 4, dtype=jnp.float64)
    check_grads(
        lambda u_, p_, w_: rtj.eval_curve(u_, p_, knots, deg, w_),
        (u_chk, cp_b, w_sing),
        order=1,
        modes=["rev"],
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    check_grads(
        lambda u_, p_, w_: rtj.eval_curve_ders(u_, p_, knots, deg, 2, w_),
        (u_chk, cp_b, w_sing),
        order=1,
        modes=["rev"],
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    scp_b = jnp.asarray(rng.standard_normal((3, nu, nv, 2)), dtype=jnp.float64)
    sw_sing = jnp.asarray(rng.uniform(0.5, 1.5, (1, nu, nv)), dtype=jnp.float64)
    su_chk = jnp.linspace(0.1, 0.9, 3, dtype=jnp.float64)
    sv_chk = jnp.linspace(0.2, 0.8, 3, dtype=jnp.float64)
    check_grads(
        lambda u_, v_, p_, w_: rtj.eval_surface(u_, v_, p_, ku, kv, pu, pv, w_),
        (su_chk, sv_chk, scp_b, sw_sing),
        order=1,
        modes=["rev"],
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    check_grads(
        lambda u_, v_, p_, w_: rtj.eval_surface_grid(u_, v_, p_, ku, kv, pu, pv, w_),
        (su_chk, sv_chk, scp_b, sw_sing),
        order=1,
        modes=["rev"],
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_jax_tier2_batch_weight_shape_empty_and_order_validation():
    deg, n_ctrl, dim = 3, 6, 3
    knots = rt.generate_uniform_knots(deg, n_ctrl)
    u = jnp.linspace(0.0, 1.0, 5, dtype=jnp.float64)
    p = jnp.ones((2, n_ctrl, dim), dtype=jnp.float64)

    with pytest.raises(rt.NurbsError):
        rtj.eval_curve(u, p, knots, deg, weights=jnp.ones((2, 1), dtype=jnp.float64))
    with pytest.raises(rt.NurbsError):
        rtj.eval_curve_ders(u, p, knots, deg, 1, weights=jnp.ones((2, 1), dtype=jnp.float64))

    pu, pv, nu, nv = 2, 2, 4, 5
    ku = rt.generate_uniform_knots(pu, nu)
    kv = rt.generate_uniform_knots(pv, nv)
    sp = jnp.ones((2, nu, nv, dim), dtype=jnp.float64)
    for bad_sw in ((2, 1, nv), (2, nu, 1), (2, 1, 1)):
        with pytest.raises(rt.NurbsError):
            rtj.eval_surface(u, u, sp, ku, kv, pu, pv, weights=jnp.ones(bad_sw, dtype=jnp.float64))
        with pytest.raises(rt.NurbsError):
            rtj.eval_surface_grid(
                u, u, sp, ku, kv, pu, pv, weights=jnp.ones(bad_sw, dtype=jnp.float64)
            )

    with pytest.raises(rt.NurbsError):
        rtj.eval_curve(
            u,
            jnp.empty((0, 1, n_ctrl, dim), dtype=jnp.float64),
            knots,
            deg,
            weights=jnp.full((1, 2, n_ctrl), -1.0, dtype=jnp.float64),
        )
    with pytest.raises(rt.NurbsError):
        rtj.eval_curve(
            u,
            jnp.full((1, 2, n_ctrl, dim), jnp.nan, dtype=jnp.float64),
            knots,
            deg,
            weights=jnp.empty((0, 1, n_ctrl), dtype=jnp.float64),
        )
    with pytest.raises(rt.NurbsError):
        rtj.eval_surface(
            u,
            u,
            jnp.empty((0, 1, nu, nv, dim), dtype=jnp.float64),
            ku,
            kv,
            pu,
            pv,
            weights=jnp.full((1, 2, nu, nv), -1.0, dtype=jnp.float64),
        )
    with pytest.raises(Exception):
        jax.jit(lambda u_, p_, w_: rtj.eval_curve(u_, p_, knots, deg, w_))(
            u,
            jnp.empty((0, 1, n_ctrl, dim), dtype=jnp.float64),
            jnp.full((1, 2, n_ctrl), -1.0, dtype=jnp.float64),
        ).block_until_ready()
    with pytest.raises(rt.NurbsError):
        rtj.eval_curve_ders(
            u, jnp.empty((0, n_ctrl, dim), dtype=jnp.float64), knots, deg, order=1025
        )


def test_jax_batched_project_curve_and_surface_jit_vmap_check_grads_and_empty() -> None:
    rng = np.random.default_rng(1460)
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
    cp_b = jnp.asarray(base_cp[None, :, :] + 0.08 * rng.standard_normal((3, n_ctrl, dim)), dtype=jnp.float64)
    w_b = jnp.asarray(np.exp(rng.uniform(-0.3, 0.3, (3, n_ctrl))), dtype=jnp.float64)
    t_b = jnp.asarray(
        np.stack(
            [np.linspace(0.2, 1.8, 4), np.full(4, 0.9), np.full(4, 0.5)], axis=-1
        )[None, :, :]
        + 0.05 * rng.standard_normal((3, 4, dim)),
        dtype=jnp.float64,
    )
    init_u_b = jnp.asarray(np.broadcast_to(np.linspace(0.15, 0.85, 4), (3, 4)), dtype=jnp.float64)

    val_sg, grads_sg = jax.jit(
        jax.value_and_grad(
            lambda t_, p_, w_, u0_: jnp.sum(
                rtj.project_curve_distance(t_, p_, knots, deg, weights=w_, squared=True, init_u=u0_)
            ),
            argnums=(0, 1, 2),
        )
    )(t_b, cp_b[0], w_b[0], init_u_b)
    assert bool(jnp.isfinite(val_sg))
    assert grads_sg[0].shape == t_b.shape and grads_sg[1].shape == cp_b[0].shape
    for b in range(3):
        ref_d = rtj.project_curve_distance(t_b[b], cp_b[0], knots, deg, weights=w_b[0], squared=True, init_u=init_u_b[b])
        got_d = rtj.project_curve_distance(t_b, cp_b[0], knots, deg, weights=w_b[0], squared=True, init_u=init_u_b)[b]
        np.testing.assert_allclose(np.asarray(got_d), np.asarray(ref_d), atol=1e-13, rtol=1e-13)

    t_bc = t_b[:2, None, :, :]
    p_bc = cp_b[None, :2, :, :]
    w_bc = w_b[None, :2, :]
    check_grads(
        lambda t_, p_, w_: rtj.project_curve_distance(t_, p_, knots, deg, weights=w_, squared=True),
        (t_bc, p_bc, w_bc),
        order=1,
        modes=["rev"],
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    check_grads(
        lambda t_, p_, w_: rtj.project_curve(t_, p_, knots, deg, weights=w_, squared_dist=False),
        (t_bc, p_bc, w_bc),
        order=1,
        modes=["rev"],
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    vmap_d = jax.jit(
        jax.vmap(lambda t_, p_, w_: rtj.project_curve_distance(t_, p_, knots, deg, weights=w_, squared=True))
    )(t_b, cp_b, w_b)
    direct_d = jax.jit(
        lambda t_, p_, w_: rtj.project_curve_distance(t_, p_, knots, deg, weights=w_, squared=True)
    )(t_b, cp_b, w_b)
    np.testing.assert_allclose(np.asarray(vmap_d), np.asarray(direct_d), atol=1e-13, rtol=1e-13)

    pu, pv, nu, nv = 2, 2, 4, 4
    ku = rt.generate_uniform_knots(pu, nu)
    kv = rt.generate_uniform_knots(pv, nv)
    gx, gy = np.meshgrid(np.linspace(0.0, 2.0, nu), np.linspace(0.0, 2.0, nv), indexing="ij")
    sbase = np.stack([gx, gy, 0.25 * np.sin(gx) * np.cos(gy)], axis=-1)
    scp_b = jnp.asarray(sbase[None, :, :, :] + 0.05 * rng.standard_normal((2, nu, nv, 3)), dtype=jnp.float64)
    sw_b = jnp.asarray(np.exp(rng.uniform(-0.2, 0.2, (2, nu, nv))), dtype=jnp.float64)
    st_b = jnp.asarray(
        [[[0.6, 0.7, 0.8], [1.3, 1.1, 0.7]], [[0.5, 1.4, 0.9], [1.4, 0.6, 0.8]]], dtype=jnp.float64
    )
    check_grads(
        lambda t_, p_, w_: rtj.project_surface_distance(t_, p_, ku, kv, pu, pv, weights=w_, squared=True),
        (st_b[:, None, :, :], scp_b[None, :, :, :, :], sw_b[None, :, :, :]),
        order=1,
        modes=["rev"],
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    check_grads(
        lambda t_, p_, w_: rtj.project_surface(t_, p_, ku, kv, pu, pv, weights=w_, squared_dist=False),
        (st_b[:, None, :, :], scp_b[None, :, :, :, :], sw_b[None, :, :, :]),
        order=1,
        modes=["rev"],
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    t0 = jnp.empty((0, 4, dim), dtype=jnp.float64)
    gt0, gp0, gw0 = jax.jit(
        jax.grad(
            lambda t_, p_, w_: jnp.sum(rtj.project_curve_distance(t_, p_, knots, deg, weights=w_)),
            argnums=(0, 1, 2),
        )
    )(t0, cp_b[0], w_b[0])
    assert gt0.shape == t0.shape and bool(jnp.all(gp0 == 0.0)) and bool(jnp.all(gw0 == 0.0))

    st0 = jnp.empty((2, 0, 2, 3), dtype=jnp.float64)
    sgt0, sgp0, sgw0 = jax.jit(
        jax.grad(
            lambda t_, p_, w_: jnp.sum(rtj.project_surface(t_, p_, ku, kv, pu, pv, weights=w_)[3]),
            argnums=(0, 1, 2),
        )
    )(st0, scp_b[0], sw_b[0])
    assert sgt0.shape == st0.shape and bool(jnp.all(sgp0 == 0.0)) and bool(jnp.all(sgw0 == 0.0))

    tm0 = jnp.empty((2, 0, dim), dtype=jnp.float64)
    gtm0, gpm0, gwm0 = jax.jit(
        jax.grad(
            lambda t_, p_, w_: jnp.sum(rtj.project_curve_distance(t_, p_, knots, deg, weights=w_)),
            argnums=(0, 1, 2),
        )
    )(tm0, cp_b[:2], w_b[:2])
    assert gtm0.shape == tm0.shape and bool(jnp.all(gpm0 == 0.0)) and bool(jnp.all(gwm0 == 0.0))

    with pytest.raises(Exception):
        jax.jit(lambda t_, p_, w_: rtj.project_curve_distance(t_, p_, knots, deg, weights=w_))(
            jnp.empty((0, 4, dim), dtype=jnp.float64),
            jnp.ones((1, n_ctrl, dim), dtype=jnp.float64),
            jnp.full((1, n_ctrl), -1.0, dtype=jnp.float64),
        ).block_until_ready()
    with pytest.raises(Exception):
        jax.jit(lambda t_, p_: rtj.project_curve_distance(t_, p_, knots, deg))(
            jnp.full((1, 4, dim), jnp.nan, dtype=jnp.float64),
            jnp.empty((0, n_ctrl, dim), dtype=jnp.float64),
        ).block_until_ready()
    with pytest.raises(Exception):
        jax.jit(lambda t_, p_, u0_: rtj.project_curve_distance(t_, p_, knots, deg, init_u=u0_))(
            jnp.empty((0, 4, dim), dtype=jnp.float64),
            jnp.ones((1, n_ctrl, dim), dtype=jnp.float64),
            jnp.full((1, 4), jnp.nan, dtype=jnp.float64),
        ).block_until_ready()
    with pytest.raises(Exception):
        jax.jit(lambda t_, p_, w_: rtj.project_surface_distance(t_, p_, ku, kv, pu, pv, weights=w_))(
            jnp.empty((0, 2, 3), dtype=jnp.float64),
            jnp.ones((1, nu, nv, 3), dtype=jnp.float64),
            jnp.full((1, nu, nv), -1.0, dtype=jnp.float64),
        ).block_until_ready()

    p_nan = jnp.full((2, n_ctrl, dim), jnp.nan, dtype=jnp.float64)
    w_neg = jnp.full((2, n_ctrl), -1.0, dtype=jnp.float64)
    bad_knots = np.array([0.0, 0.0, 0.0, 0.0, 0.8, 0.2, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    with pytest.raises(rt.NurbsError):
        rtj.project_curve_distance(jnp.empty((0, dim), dtype=jnp.float64), p_nan[0], knots, deg)
    with pytest.raises(rt.DomainError):
        rtj.project_curve_distance(
            jnp.empty((0, dim), dtype=jnp.float64), cp_b[0], knots, deg, max_iter=0
        )
    with pytest.raises(Exception):
        jax.jit(lambda t_, p_: rtj.project_curve(t_, p_, knots, deg))(tm0, p_nan)[0].block_until_ready()
    with pytest.raises(Exception):
        jax.jit(lambda t_, p_, w_: rtj.project_curve_distance(t_, p_, knots, deg, weights=w_))(
            tm0, cp_b[:2], w_neg
        ).block_until_ready()
    with pytest.raises(rt.DomainError):
        jax.jit(lambda t_, p_: rtj.project_curve_distance(t_, p_, knots, deg, point_tol=-1.0))(
            tm0, cp_b[:2]
        )
    with pytest.raises(Exception):
        jax.jit(
            jax.grad(
                lambda p_: jnp.sum(rtj.project_curve_distance(tm0, p_, knots, deg)),
                argnums=0,
            )
        )(p_nan).block_until_ready()

    st_m0 = jnp.empty((2, 0, 3), dtype=jnp.float64)
    sp_nan = jnp.full((2, nu, nv, 3), jnp.nan, dtype=jnp.float64)
    with pytest.raises(rt.NurbsError):
        rtj.project_surface_distance(
            jnp.empty((0, 3), dtype=jnp.float64), sp_nan[0], ku, kv, pu, pv
        )
    with pytest.raises(Exception):
        jax.jit(lambda t_, p_: rtj.project_surface(t_, p_, ku, kv, pu, pv))(
            st_m0, sp_nan
        )[0].block_until_ready()

    t_v0 = jnp.empty((0, 4, dim), dtype=jnp.float64)
    p_v0 = jnp.empty((0, n_ctrl, dim), dtype=jnp.float64)
    with pytest.raises(rt.DomainError):
        jax.vmap(lambda t_, p_: rtj.project_curve_distance(t_, p_, knots, deg, max_iter=0))(
            t_v0, p_v0
        )
    with pytest.raises(rt.NurbsError):
        jax.vmap(lambda t_, p_: rtj.project_curve_distance(t_, p_, bad_knots, deg))(t_v0, p_v0)
    with pytest.raises(rt.NurbsError):
        jax.vmap(
            lambda t_, p_: rtj.project_curve_distance(
                t_, p_, knots, deg, init_u=np.array([np.nan, 0.2, 0.5, 0.8])
            )
        )(t_v0, p_v0)
    with pytest.raises(rt.NurbsError):
        jax.vmap(lambda t_: rtj.project_curve_distance(t_, p_nan[0], knots, deg))(t_v0)
    with pytest.raises(Exception):
        jax.jit(
            jax.vmap(
                lambda t_, p_: rtj.project_curve_distance(t_, p_, knots, deg), in_axes=(0, None)
            )
        )(t_v0, p_nan[0]).block_until_ready()
    st_v0 = jnp.empty((0, 2, 3), dtype=jnp.float64)
    sp_v0 = jnp.empty((0, nu, nv, 3), dtype=jnp.float64)
    with pytest.raises(rt.DomainError):
        jax.vmap(
            lambda t_, p_: rtj.project_surface_distance(t_, p_, ku, kv, pu, pv, max_iter=0)
        )(st_v0, sp_v0)
    with pytest.raises(Exception):
        jax.jit(
            jax.vmap(
                lambda t_, p_: rtj.project_surface(t_, p_, ku, kv, pu, pv), in_axes=(0, None)
            )
        )(st_v0, sp_nan[0])[0].block_until_ready()

    t1_j = jnp.array([[0.5, 0.5, 0.5]], dtype=jnp.float64)
    for bad_u0 in (0.5, np.array(0.5), jnp.array(0.5)):
        with pytest.raises(ValueError, match="ndim >= 1"):
            rtj.project_curve_distance(t1_j, cp_b[0], knots, deg, init_u=bad_u0)
    with pytest.raises(ValueError, match="ndim >= 1"):
        jax.jit(lambda u0_: rtj.project_curve_distance(t1_j, cp_b[0], knots, deg, init_u=u0_))(
            jnp.array(0.5)
        )

    with pytest.raises(rt.DomainError):
        jax.vmap(
            jax.grad(
                lambda t_, p_: jnp.sum(rtj.project_curve_distance(t_, p_, knots, deg, max_iter=0)),
                argnums=(0, 1),
            )
        )(t_v0, p_v0)
    with pytest.raises(rt.NurbsError):
        jax.jit(
            jax.vmap(
                jax.grad(
                    lambda t_, p_: jnp.sum(rtj.project_curve_distance(t_, p_, bad_knots, deg)),
                    argnums=(0, 1),
                )
            )
        )(t_v0, p_v0)
    p_nan0 = p_nan[0]
    with pytest.raises(rt.NurbsError):
        jax.jit(
            jax.vmap(jax.grad(lambda t_: jnp.sum(rtj.project_curve_distance(t_, p_nan0, knots, deg))))
        )(t_v0)
    with pytest.raises(Exception):
        jax.jit(
            lambda pb: jax.vmap(
                jax.grad(lambda t_: jnp.sum(rtj.project_curve_distance(t_, pb, knots, deg)))
            )(t_v0)
        )(p_nan[0]).block_until_ready()
    with pytest.raises(Exception):
        jax.jit(
            lambda wb: jax.vmap(
                jax.grad(
                    lambda t_, p_: jnp.sum(
                        rtj.project_curve_distance(t_, p_, knots, deg, weights=wb)
                    ),
                    argnums=(0, 1),
                )
            )(t_v0, p_v0)
        )(w_neg[0]).block_until_ready()
    with pytest.raises(rt.DomainError):
        jax.vmap(jax.jit(lambda t_, p_: rtj.project_curve_distance(t_, p_, knots, deg, max_iter=0)))(
            t_v0, p_v0
        )
    with pytest.raises(rt.NurbsError):
        jax.vmap(jax.jit(lambda t_: rtj.project_curve_distance(t_, p_nan0, knots, deg)))(t_v0)
    with pytest.raises(rt.DomainError):
        jax.jit(
            jax.vmap(
                jax.grad(
                    lambda t_, p_: jnp.sum(
                        rtj.project_surface_distance(t_, p_, ku, kv, pu, pv, max_iter=0)
                    ),
                    argnums=(0, 1),
                )
            )
        )(st_v0, sp_v0)
    with pytest.raises(Exception):
        jax.jit(
            lambda pb: jax.vmap(
                jax.grad(lambda t_: jnp.sum(rtj.project_surface(t_, pb, ku, kv, pu, pv)[3]))
            )(st_v0)
        )(sp_nan[0]).block_until_ready()

    with pytest.raises(Exception):
        jax.jit(
            lambda pb: jax.vmap(
                lambda ti: jax.vmap(lambda pi: rtj.project_curve_distance(ti, pi, knots, deg))(pb)
            )(t_v0)
        )(p_nan).block_until_ready()
    with pytest.raises(Exception):
        jax.jit(
            lambda tb: jax.vmap(
                lambda ti: jax.vmap(lambda pi: rtj.project_curve_distance(ti, pi, knots, deg))(p_v0)
            )(tb)
        )(jnp.full((2, 4, dim), jnp.nan, dtype=jnp.float64)).block_until_ready()
    with pytest.raises(Exception):
        jax.jit(
            lambda tb, pb: jax.vmap(
                lambda ti, pi: jax.vmap(lambda tij: rtj.project_curve_distance(tij, pi, knots, deg))(
                    ti
                )
            )(tb, pb)
        )(jnp.empty((2, 0, 4, dim), dtype=jnp.float64), p_nan).block_until_ready()

    import rtgeomdl.jax._common as _jc

    rt_calls = [0]
    orig_fin = _jc._validate_finite_f64
    orig_wt = _jc._validate_positive_weights_f64
    orig_emp = _jc._validate_empty_project_curve
    try:
        _jc._validate_finite_f64 = lambda *a, **kw: (
            rt_calls.__setitem__(0, rt_calls[0] + 1),
            orig_fin(*a, **kw),
        )[1]
        _jc._validate_positive_weights_f64 = lambda *a, **kw: (
            rt_calls.__setitem__(0, rt_calls[0] + 1),
            orig_wt(*a, **kw),
        )[1]
        _jc._validate_empty_project_curve = lambda *a, **kw: (
            rt_calls.__setitem__(0, rt_calls[0] + 1),
            orig_emp(*a, **kw),
        )[1]
        fn_vg = jax.jit(
            jax.vmap(
                jax.grad(
                    lambda t_, p_: jnp.sum(rtj.project_curve_distance(t_, p_, knots, deg)),
                    argnums=0,
                ),
                in_axes=(0, 0),
            )
        )
        _ = fn_vg(t_b, cp_b).block_until_ready()
        rt_calls[0] = 0
        _ = fn_vg(t_b, cp_b).block_until_ready()
        assert rt_calls[0] == 0
    finally:
        _jc._validate_finite_f64 = orig_fin
        _jc._validate_positive_weights_f64 = orig_wt
        _jc._validate_empty_project_curve = orig_emp


def test_jax_hodograph_matrix_parity_and_bcoo() -> None:
    deg = 5
    n_ctrl = 14
    knots = np.pad(np.linspace(0.0, 2.0, n_ctrl - deg + 1), deg, "edge")
    params = np.linspace(0.0, 2.0, 41)
    rng = np.random.default_rng(1482)
    cp = jnp.asarray(rng.standard_normal((3, n_ctrl, 7)), dtype=jnp.float64)

    fn_ders = jax.jit(rtj.make_curve_eval_fn(knots, deg, params, deriv_order=3))
    ders_ref = fn_ders(cp)
    for order in (1, 2, 3):
        dk = rtj.hodograph_matrix(knots, deg, order)
        dk_bcoo = rtj.hodograph_matrix_jax_bcoo(knots, deg, order)
        assert dk.dtype == jnp.float64 and dk.shape == (n_ctrl - order, n_ctrl)
        np.testing.assert_allclose(np.asarray(dk_bcoo.todense()), np.asarray(dk), atol=0.0, rtol=0.0)
        pk = jnp.matmul(dk, cp)
        fn_k = jax.jit(
            rtj.make_curve_eval_fn(knots[order : len(knots) - order], deg - order, params, deriv_order=0)
        )
        np.testing.assert_allclose(np.asarray(fn_k(pk)), np.asarray(ders_ref[..., order, :]), atol=1e-10, rtol=1e-11)

    with pytest.raises(TypeError):
        rtj.hodograph_matrix(knots, deg, 1, dtype=jnp.int32)

    kv_bf16 = jnp.asarray([0.0, 0.0, 1.0, 1.0], dtype=jnp.bfloat16)
    np.testing.assert_allclose(np.asarray(rtj.hodograph_matrix(kv_bf16, 1, 1)), [[-1.0, 1.0]], atol=0, rtol=0)
    np.testing.assert_allclose(
        np.asarray(rtj.hodograph_matrix_jax_bcoo(kv_bf16, 1, 1).todense()), [[-1.0, 1.0]], atol=0, rtol=0
    )
    with pytest.raises(TypeError):
        rt.NurbsCurve(
            1,
            [[jnp.array(True), jnp.array(False)], [jnp.array(False), jnp.array(True)]],
            [0.0, 0.0, 1.0, 1.0],
        )
