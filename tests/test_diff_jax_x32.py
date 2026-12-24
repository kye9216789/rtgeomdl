from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

import rtgeomdl as rt
from rtgeomdl import jax as rtj


@pytest.fixture(autouse=True)
def _force_jax_x32():
    prev = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", False)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def test_jax_x32_projection_lossless_residuals_domain_boundary_kink_and_clarke() -> None:
    assert not jax.config.jax_enable_x64
    ctrl = jnp.array([[0.0, 0.0], [0.5, 0.5], [1.0, 0.0]], dtype=jnp.float32)

    knots_01 = np.array([0.0, 0.0, 0.0, 0.1, 0.1, 0.1], dtype=np.float64)
    x_far = jnp.array([[2.0, 0.0]], dtype=jnp.float32)
    g_d01 = jax.jit(
        jax.grad(lambda x_: jnp.sum(rtj.project_curve_distance(x_, ctrl, knots_01, 2)))
    )(x_far)
    assert g_d01.dtype == jnp.float32 and bool(jnp.all(jnp.isfinite(g_d01)))
    np.testing.assert_allclose(np.asarray(g_d01), np.array([[1.0, 0.0]], dtype=np.float32), atol=1e-5, rtol=0)

    g_p01 = jax.jit(
        jax.grad(lambda x_: jnp.sum(rtj.project_curve(x_, ctrl, knots_01, 2)[0]))
    )(x_far)
    np.testing.assert_allclose(np.asarray(g_p01), np.zeros((1, 2), dtype=np.float32), atol=1e-6, rtol=0)

    knots_03 = np.array([0.3, 0.3, 0.3, 1.0, 1.0, 1.0], dtype=np.float64)
    g_bnd = jax.jit(
        jax.grad(lambda x_: jnp.sum(rtj.project_curve(x_, ctrl, knots_03, 2)[0]))
    )(jnp.array([[-1.0, 0.0]], dtype=jnp.float32))
    np.testing.assert_allclose(np.asarray(g_bnd), np.zeros((1, 2), dtype=np.float32), atol=1e-6, rtol=0)

    knots_kink = np.array([0.0, 0.0, 0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0, 1.0, 1.0], dtype=np.float64)
    p_kink = jnp.array([[0.0, 0.0], [0.5, 0.8], [1.0, 0.0], [1.5, 0.8], [2.0, 0.0]], dtype=jnp.float32)
    g_kink = jax.jit(
        jax.grad(lambda x_: jnp.sum(rtj.project_curve(x_, p_kink, knots_kink, 2)[0]))
    )(jnp.array([[1.0, -0.6]], dtype=jnp.float32))
    np.testing.assert_allclose(np.asarray(g_kink), np.zeros((1, 2), dtype=np.float32), atol=1e-6, rtol=0)

    knots_u = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    p_quad = jnp.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]], dtype=jnp.float32)
    g_on = jax.jit(
        jax.grad(lambda x_: jnp.sum(rtj.project_curve_distance(x_, p_quad, knots_u, 2, squared=False)))
    )(jnp.array([[0.5, 0.0]], dtype=jnp.float32))
    np.testing.assert_allclose(np.asarray(g_on), np.zeros((1, 2), dtype=np.float32), atol=1e-6, rtol=0)

    ku = np.array([0.0, 0.0, 0.1, 0.1], dtype=np.float64)
    kv = np.array([0.0, 0.0, 0.1, 0.1], dtype=np.float64)
    s_cp = jnp.array(
        [[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]],
        dtype=jnp.float32,
    )
    x_sfar = jnp.array([[2.0, 2.0, 0.0]], dtype=jnp.float32)
    gs_d = jax.jit(
        jax.grad(lambda x_: jnp.sum(rtj.project_surface_distance(x_, s_cp, ku, kv, 1, 1)))
    )(x_sfar)
    gs_p = jax.jit(
        jax.grad(lambda x_: jnp.sum(rtj.project_surface(x_, s_cp, ku, kv, 1, 1)[0]))
    )(x_sfar)
    assert bool(jnp.all(jnp.isfinite(gs_d)))
    np.testing.assert_allclose(np.asarray(gs_p), np.zeros((1, 3), dtype=np.float32), atol=1e-6, rtol=0)


def test_jax_x32_vmap_auto_lsq_and_ndim_checks() -> None:
    assert not jax.config.jax_enable_x64
    knots_01 = np.array([0.0, 0.0, 0.0, 0.1, 0.1, 0.1], dtype=np.float64)
    ctrl_b = jnp.stack(
        [
            jnp.array([[0.0, 0.0], [0.5, 0.5], [1.0, 0.0]], dtype=jnp.float32),
            jnp.array([[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]], dtype=jnp.float32),
        ]
    )
    x_b = jnp.array([[[2.0, 0.0]], [[0.5, 0.2]]], dtype=jnp.float32)
    g_vmap = jax.jit(
        jax.vmap(
            jax.grad(lambda x_, p_: jnp.sum(rtj.project_curve_distance(x_, p_, knots_01, 2)))
        )
    )(x_b, ctrl_b)
    assert g_vmap.shape == (2, 1, 2) and g_vmap.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(g_vmap)))

    t = np.linspace(0.0, 1.0, 12, dtype=np.float32)
    pts = jnp.array(np.column_stack([t, np.sin(2.0 * t)]), dtype=jnp.float32)
    g_lsq = jax.jit(jax.grad(lambda q_: jnp.sum(rtj.fit_curve_lsq(q_, 3, 6)[0] ** 2)))(pts)
    assert g_lsq.shape == (12, 2) and g_lsq.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(g_lsq)))

    u = np.linspace(0.0, 1.0, 6, dtype=np.float32)
    v = np.linspace(0.0, 1.0, 5, dtype=np.float32)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    grid = jnp.array(np.stack([uu, vv, np.sin(uu) * np.cos(vv)], axis=-1), dtype=jnp.float32)
    gs_lsq = jax.jit(jax.grad(lambda g_: jnp.sum(rtj.fit_surface_lsq(g_, 2, 2, 4, 4)[0] ** 2)))(grid)
    assert gs_lsq.shape == (6, 5, 3) and gs_lsq.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(gs_lsq)))

    with pytest.raises(ValueError, match="ndim=1"):
        rtj.eval_curve(jnp.zeros((2, 1), dtype=jnp.float32), ctrl_b[0], knots_01, 2)
    with pytest.raises(ValueError, match="ndim >= 2"):
        rtj.project_curve_distance(jnp.zeros((2,), dtype=jnp.float32), ctrl_b[0], knots_01, 2)
    with pytest.raises(ValueError, match="ndim=2"):
        rtj.fit_curve_lsq(jnp.zeros((12,), dtype=jnp.float32), 3, 6)


def test_jax_x32_boundary_snapping_and_disjoint_weights() -> None:
    assert not jax.config.jax_enable_x64
    kv_08 = np.array([0.0, 0.0, 0.0, 0.8, 0.8, 0.8], dtype=np.float64)
    cp = jnp.array([[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]], dtype=jnp.float32)
    u_s, _, _ = rtj.project_curve(jnp.array([[2.0, 0.0]], dtype=jnp.float32), cp, kv_08, 2)
    y = rtj.eval_curve(u_s, cp, kv_08, 2)
    np.testing.assert_allclose(np.asarray(y), np.array([[1.0, 0.0]], dtype=np.float32), atol=1e-6, rtol=0)
    gu, gp = jax.jit(jax.grad(lambda u_, p_: jnp.sum(rtj.eval_curve(u_, p_, kv_08, 2)), argnums=(0, 1)))(u_s, cp)
    assert bool(jnp.all(jnp.isfinite(gu))) and bool(jnp.all(jnp.isfinite(gp)))

    yd = rtj.eval_curve_ders(u_s, cp, kv_08, 2, 1)
    assert bool(jnp.all(jnp.isfinite(yd)))

    ku_08 = np.array([0.0, 0.0, 0.8, 0.8], dtype=np.float64)
    scp = jnp.array(
        [[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]],
        dtype=jnp.float32,
    )
    pu_s, pv_s, _, _ = rtj.project_surface(
        jnp.array([[2.0, 2.0, 0.0]], dtype=jnp.float32), scp, ku_08, ku_08, 1, 1
    )
    ys = rtj.eval_surface(pu_s, pv_s, scp, ku_08, ku_08, 1, 1)
    np.testing.assert_allclose(np.asarray(ys), np.array([[1.0, 1.0, 0.0]], dtype=np.float32), atol=1e-6, rtol=0)
    yg = rtj.eval_surface_grid(pu_s, pv_s, scp, ku_08, ku_08, 1, 1)
    assert bool(jnp.all(jnp.isfinite(yg)))

    for bad in (-1e-3, 0.801):
        with pytest.raises(Exception, match="DomainError"):
            rtj.eval_curve(jnp.array([bad], dtype=jnp.float32), cp, kv_08, 2).block_until_ready()

    kv_d = np.array([0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0], dtype=np.float64)
    cp_d = jnp.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0], [3.0, 1.0]], dtype=jnp.float32)
    w_d = jnp.array([1e-25, 1e-25, 1e25, 1e25], dtype=jnp.float32)
    fn_d = jax.jit(rtj.make_curve_eval_fn(kv_d, 1, np.array([0.1, 0.9], dtype=np.float64)))
    out_d = fn_d(cp_d, w_d)
    np.testing.assert_allclose(
        np.asarray(out_d), np.array([[0.3, 0.0], [2.7, 1.0]], dtype=np.float32), atol=1e-6, rtol=0
    )
    gp_d, gw_d = jax.grad(lambda c, w: jnp.sum(fn_d(c, w)), argnums=(0, 1))(cp_d, w_d)
    assert bool(jnp.all(jnp.isfinite(gp_d))) and bool(jnp.all(jnp.isfinite(gw_d)))


def test_jax_x32_lax_scan_multistep_training() -> None:
    assert not jax.config.jax_enable_x64
    knots = rt.generate_uniform_knots(3, 6)
    u_eval = np.linspace(0.0, 1.0, 20, dtype=np.float64)
    eval_fn = rtj.make_curve_eval_fn(knots, 3, u_eval, deriv_order=1)
    angles = np.linspace(0.0, np.pi, 20, dtype=np.float32)
    tgt = jnp.asarray(np.stack([np.cos(angles), np.sin(angles)], axis=-1), dtype=jnp.float32)

    @jax.remat
    def _loss(params: tuple[jax.Array, jax.Array]) -> jax.Array:
        cp, raw_w = params
        w = jax.nn.softplus(raw_w) + jnp.float32(0.2)
        ders = eval_fn(cp, w)
        pd2 = rtj.project_curve_distance(tgt[::4], cp, knots, 3, weights=w, squared=True)
        return jnp.mean((ders[:, 0, :] - tgt) ** 2) + jnp.float32(0.2) * jnp.mean(pd2)

    def _step(carry, _):
        params, m, v, t = carry
        loss, grads = jax.value_and_grad(_loss)(params)
        t_next = t + jnp.float32(1.0)
        m_next = jax.tree_util.tree_map(lambda a, g: jnp.float32(0.9) * a + jnp.float32(0.1) * g, m, grads)
        v_next = jax.tree_util.tree_map(lambda a, g: jnp.float32(0.999) * a + jnp.float32(0.001) * (g * g), v, grads)
        mh = jax.tree_util.tree_map(lambda a: a / (jnp.float32(1.0) - jnp.float32(0.9) ** t_next), m_next)
        vh = jax.tree_util.tree_map(lambda a: a / (jnp.float32(1.0) - jnp.float32(0.999) ** t_next), v_next)
        p_next = jax.tree_util.tree_map(
            lambda p, a, b: p - jnp.float32(5e-2) * a / (jnp.sqrt(b) + jnp.float32(1e-6)),
            params,
            mh,
            vh,
        )
        return (p_next, m_next, v_next, t_next), loss

    cp0 = jnp.asarray(np.stack([np.linspace(1.0, -1.0, 6), np.zeros(6)], axis=-1), dtype=jnp.float32)
    rw0 = jnp.zeros((6,), dtype=jnp.float32)
    zeros = jax.tree_util.tree_map(jnp.zeros_like, (cp0, rw0))
    (_, _, _, _), hist = jax.jit(
        lambda p: jax.lax.scan(_step, (p, zeros, zeros, jnp.float32(0.0)), None, length=60)
    )((cp0, rw0))
    hist_np = np.asarray(hist)
    assert hist_np.dtype == np.float32 and np.all(np.isfinite(hist_np))
    assert hist_np[-1] < 0.08 * hist_np[0]


def test_jax_x32_batched_projection_and_empty_batch() -> None:
    assert not jax.config.jax_enable_x64
    knots_01 = np.array([0.0, 0.0, 0.0, 0.1, 0.1, 0.1], dtype=np.float64)
    ctrl_b = jnp.stack(
        [
            jnp.array([[0.0, 0.0], [0.5, 0.5], [1.0, 0.0]], dtype=jnp.float32),
            jnp.array([[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]], dtype=jnp.float32),
        ]
    )
    w_b = jnp.array([[1.0, 1.5, 1.0], [1.0, 0.8, 1.0]], dtype=jnp.float32)
    x_b = jnp.array([[[2.0, 0.0], [0.5, 0.8]], [[2.0, 0.0], [0.5, 0.2]]], dtype=jnp.float32)

    gt, gp, gw = jax.jit(
        jax.grad(
            lambda x_, p_, w_: jnp.sum(rtj.project_curve_distance(x_, p_, knots_01, 2, weights=w_)),
            argnums=(0, 1, 2),
        )
    )(x_b, ctrl_b, w_b)
    assert gt.shape == x_b.shape and gt.dtype == jnp.float32
    assert gp.shape == ctrl_b.shape and gw.shape == w_b.shape
    assert bool(jnp.all(jnp.isfinite(gt))) and bool(jnp.all(jnp.isfinite(gp)))
    np.testing.assert_allclose(np.asarray(gt[0, 0]), np.array([1.0, 0.0], dtype=np.float32), atol=1e-5, rtol=0)

    gu_t = jax.jit(
        jax.grad(lambda x_: jnp.sum(rtj.project_curve(x_, ctrl_b, knots_01, 2, weights=w_b)[0]))
    )(x_b)
    np.testing.assert_allclose(np.asarray(gu_t[0, 0]), np.zeros(2, dtype=np.float32), atol=1e-6, rtol=0)

    ku = np.array([0.0, 0.0, 0.1, 0.1], dtype=np.float64)
    scp_b = jnp.stack(
        [
            jnp.array(
                [[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]],
                dtype=jnp.float32,
            ),
            jnp.array(
                [[[0.0, 0.0, 0.1], [0.0, 1.0, 0.1]], [[1.0, 0.0, 0.1], [1.0, 1.0, 0.1]]],
                dtype=jnp.float32,
            ),
        ]
    )
    xs_b = jnp.array([[[2.0, 2.0, 0.0]], [[0.5, 0.5, 0.6]]], dtype=jnp.float32)
    gs_t, gs_p = jax.jit(
        jax.grad(
            lambda x_, p_: jnp.sum(rtj.project_surface_distance(x_, p_, ku, ku, 1, 1)),
            argnums=(0, 1),
        )
    )(xs_b, scp_b)
    assert gs_t.shape == xs_b.shape and gs_p.shape == scp_b.shape
    assert bool(jnp.all(jnp.isfinite(gs_t))) and bool(jnp.all(jnp.isfinite(gs_p)))

    x0 = jnp.empty((0, 2, 2), dtype=jnp.float32)
    d0 = jax.jit(lambda x_, p_: rtj.project_curve_distance(x_, p_, knots_01, 2))(x0, ctrl_b[0])
    assert d0.shape == (0, 2) and d0.dtype == jnp.float32
