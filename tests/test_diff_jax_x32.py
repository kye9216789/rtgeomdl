from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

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
    np.testing.assert_allclose(np.asarray(g_d01), np.array([[1.0, 0.0]], dtype=np.float32), atol=1e-5)

    g_p01 = jax.jit(
        jax.grad(lambda x_: jnp.sum(rtj.project_curve(x_, ctrl, knots_01, 2)[0]))
    )(x_far)
    np.testing.assert_allclose(np.asarray(g_p01), np.zeros((1, 2), dtype=np.float32), atol=1e-6)

    knots_03 = np.array([0.3, 0.3, 0.3, 1.0, 1.0, 1.0], dtype=np.float64)
    g_bnd = jax.jit(
        jax.grad(lambda x_: jnp.sum(rtj.project_curve(x_, ctrl, knots_03, 2)[0]))
    )(jnp.array([[-1.0, 0.0]], dtype=jnp.float32))
    np.testing.assert_allclose(np.asarray(g_bnd), np.zeros((1, 2), dtype=np.float32), atol=1e-6)

    knots_kink = np.array([0.0, 0.0, 0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0, 1.0, 1.0], dtype=np.float64)
    p_kink = jnp.array([[0.0, 0.0], [0.5, 0.8], [1.0, 0.0], [1.5, 0.8], [2.0, 0.0]], dtype=jnp.float32)
    g_kink = jax.jit(
        jax.grad(lambda x_: jnp.sum(rtj.project_curve(x_, p_kink, knots_kink, 2)[0]))
    )(jnp.array([[1.0, -0.6]], dtype=jnp.float32))
    np.testing.assert_allclose(np.asarray(g_kink), np.zeros((1, 2), dtype=np.float32), atol=1e-6)

    knots_u = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    p_quad = jnp.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]], dtype=jnp.float32)
    g_on = jax.jit(
        jax.grad(lambda x_: jnp.sum(rtj.project_curve_distance(x_, p_quad, knots_u, 2, squared=False)))
    )(jnp.array([[0.5, 0.0]], dtype=jnp.float32))
    np.testing.assert_allclose(np.asarray(g_on), np.zeros((1, 2), dtype=np.float32), atol=1e-6)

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
    np.testing.assert_allclose(np.asarray(gs_p), np.zeros((1, 3), dtype=np.float32), atol=1e-6)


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
    with pytest.raises(ValueError, match="ndim=2"):
        rtj.project_curve_distance(jnp.zeros((2,), dtype=jnp.float32), ctrl_b[0], knots_01, 2)
    with pytest.raises(ValueError, match="ndim=2"):
        rtj.fit_curve_lsq(jnp.zeros((12,), dtype=jnp.float32), 3, 6)
