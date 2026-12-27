from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy
from jax.test_util import check_grads

import rtgeomdl as rt
import rtgeomdl.jax as rtj


def _collect_primitive_names(jaxpr) -> set[str]:
    names: set[str] = set()
    for eqn in jaxpr.eqns:
        names.add(eqn.primitive.name)
        for param in eqn.params.values():
            if hasattr(param, "jaxpr"):
                names.update(_collect_primitive_names(param.jaxpr))
            elif hasattr(param, "eqns"):
                names.update(_collect_primitive_names(param))
            elif isinstance(param, (tuple, list)):
                for item in param:
                    if hasattr(item, "jaxpr"):
                        names.update(_collect_primitive_names(item.jaxpr))
                    elif hasattr(item, "eqns"):
                        names.update(_collect_primitive_names(item))
    return names


def _assert_zero_callbacks(fn, *args) -> None:
    jaxpr = jax.make_jaxpr(fn)(*args)
    prims = _collect_primitive_names(jaxpr.jaxpr)
    forbidden = {p for p in prims if "callback" in p}
    assert not forbidden, f"unexpected callback primitives in jaxpr: {sorted(forbidden)}"


def _curve_fixture(rational: bool, dtype):
    knots = np.array([0.0, 0.0, 0.0, 0.0, 0.3, 0.7, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    degree = 3
    ctrl_np = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.4, 1.3, 0.2],
            [1.1, -0.5, 0.8],
            [1.8, 1.1, -0.3],
            [2.4, 0.2, 0.9],
            [3.0, -0.4, 0.1],
        ],
        dtype=np.float64,
    )
    w_np = np.array([1.0, 1.8, 0.7, 2.2, 0.9, 1.0], dtype=np.float64) if rational else None
    ctrl = jnp.asarray(ctrl_np, dtype=dtype)
    w = None if w_np is None else jnp.asarray(w_np, dtype=dtype)
    return knots, degree, ctrl_np, w_np, ctrl, w


def _surface_fixture(rational: bool, dtype):
    ku = np.array([0.0, 0.0, 0.0, 0.35, 1.0, 1.0, 1.0], dtype=np.float64)
    kv = np.array([0.0, 0.0, 0.0, 0.6, 1.0, 1.0, 1.0], dtype=np.float64)
    pu, pv = 2, 2
    gx, gy = np.meshgrid(np.linspace(0.0, 3.0, 4), np.linspace(0.0, 2.5, 4), indexing="ij")
    gz = 0.4 * np.sin(gx) * np.cos(gy) + 0.15 * gx
    ctrl_np = np.stack([gx, gy, gz], axis=-1)
    w_np = (
        np.array(
            [
                [1.0, 1.2, 0.9, 1.0],
                [1.1, 2.0, 1.4, 0.8],
                [0.9, 1.5, 2.1, 1.2],
                [1.0, 0.8, 1.3, 1.0],
            ],
            dtype=np.float64,
        )
        if rational
        else None
    )
    ctrl = jnp.asarray(ctrl_np, dtype=dtype)
    w = None if w_np is None else jnp.asarray(w_np, dtype=dtype)
    return ku, kv, pu, pv, ctrl_np, w_np, ctrl, w


@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("use_init_u", [False, True])
@pytest.mark.parametrize("dtype_name", ["f64", "f32"])
def test_curve_projection_accuracy_and_zero_callback(
    rational: bool, squared: bool, use_init_u: bool, dtype_name: str
) -> None:
    if dtype_name == "f64" and not jax.config.x64_enabled:
        pytest.skip("x64 disabled")
    dtype = jnp.float64 if dtype_name == "f64" else jnp.float32
    knots, deg, ctrl_np, w_np, ctrl, w = _curve_fixture(rational, dtype)
    curve = rt.NurbsCurve(deg, ctrl_np, knots, w_np)
    u_samples = np.array([0.0, 0.12, 0.43, 0.78, 1.0], dtype=np.float64)
    on_pts = np.asarray(curve.eval_batch(u_samples), dtype=np.float64)
    offsets = np.array(
        [
            [-0.4, -0.5, 0.1],
            [0.15, 0.35, -0.2],
            [-0.2, 0.4, 0.35],
            [0.25, -0.3, -0.25],
            [0.5, -0.3, 0.2],
        ],
        dtype=np.float64,
    )
    tgt_np = on_pts + offsets
    ref = curve.project_points_batch(
        tgt_np,
        init_u=np.array([0.05, 0.18, 0.48, 0.72, 0.94], dtype=np.float64)
        if use_init_u
        else None,
    )
    tgt = jnp.asarray(tgt_np, dtype=dtype)
    init_u = (
        jnp.array([0.05, 0.18, 0.48, 0.72, 0.94], dtype=dtype) if use_init_u else None
    )

    if rational:
        fn_full = jax.jit(
            lambda t, p, ww, u0: rtj.project_curve(
                t, p, knots, deg, ww, squared_dist=squared, init_u=u0
            )
            if use_init_u
            else rtj.project_curve(t, p, knots, deg, ww, squared_dist=squared)
        )
        fn_dist = jax.jit(
            lambda t, p, ww, u0: rtj.project_curve_distance(
                t, p, knots, deg, ww, squared=squared, init_u=u0
            )
            if use_init_u
            else rtj.project_curve_distance(t, p, knots, deg, ww, squared=squared)
        )
        fn_vg = jax.jit(
            jax.value_and_grad(
                lambda t, p, ww, u0: jnp.sum(
                    rtj.project_curve(
                        t, p, knots, deg, ww, squared_dist=squared, init_u=u0
                    )[2]
                    + rtj.project_curve(
                        t, p, knots, deg, ww, squared_dist=squared, init_u=u0
                    )[0]
                )
                if use_init_u
                else jnp.sum(
                    rtj.project_curve(t, p, knots, deg, ww, squared_dist=squared)[2]
                    + rtj.project_curve(t, p, knots, deg, ww, squared_dist=squared)[0]
                ),
                argnums=(0, 1, 2),
            )
        )
        args = (tgt, ctrl, w, init_u if use_init_u else tgt[:, 0])
        _assert_zero_callbacks(fn_full, *args)
        _assert_zero_callbacks(fn_dist, *args)
        _assert_zero_callbacks(fn_vg, *args)
        u_got, pts_got, d_got = fn_full(*args)
        d_only = fn_dist(*args)
        val, grads = fn_vg(*args)
    else:
        fn_full = jax.jit(
            lambda t, p, u0: rtj.project_curve(
                t, p, knots, deg, squared_dist=squared, init_u=u0
            )
            if use_init_u
            else rtj.project_curve(t, p, knots, deg, squared_dist=squared)
        )
        fn_dist = jax.jit(
            lambda t, p, u0: rtj.project_curve_distance(
                t, p, knots, deg, squared=squared, init_u=u0
            )
            if use_init_u
            else rtj.project_curve_distance(t, p, knots, deg, squared=squared)
        )
        fn_vg = jax.jit(
            jax.value_and_grad(
                lambda t, p, u0: jnp.sum(
                    rtj.project_curve(
                        t, p, knots, deg, squared_dist=squared, init_u=u0
                    )[2]
                    + rtj.project_curve(
                        t, p, knots, deg, squared_dist=squared, init_u=u0
                    )[0]
                )
                if use_init_u
                else jnp.sum(
                    rtj.project_curve(t, p, knots, deg, squared_dist=squared)[2]
                    + rtj.project_curve(t, p, knots, deg, squared_dist=squared)[0]
                ),
                argnums=(0, 1),
            )
        )
        args = (tgt, ctrl, init_u if use_init_u else tgt[:, 0])
        _assert_zero_callbacks(fn_full, *args)
        _assert_zero_callbacks(fn_dist, *args)
        _assert_zero_callbacks(fn_vg, *args)
        u_got, pts_got, d_got = fn_full(*args)
        d_only = fn_dist(*args)
        val, grads = fn_vg(*args)

    assert u_got.dtype == dtype and pts_got.dtype == dtype and d_got.dtype == dtype
    assert d_only.dtype == dtype
    assert bool(jnp.isfinite(val)) and all(bool(jnp.all(jnp.isfinite(g))) for g in grads)

    ref_d = np.asarray(ref.distances) ** 2 if squared else np.asarray(ref.distances)
    tol_u = 1e-10 if dtype_name == "f64" else 1e-4
    tol_p = 1e-10 if dtype_name == "f64" else 1e-4
    np.testing.assert_allclose(np.asarray(u_got), np.asarray(ref.params), atol=tol_u, rtol=tol_u)
    np.testing.assert_allclose(np.asarray(pts_got), np.asarray(ref.points), atol=tol_p, rtol=tol_p)
    np.testing.assert_allclose(np.asarray(d_got), ref_d, atol=tol_p, rtol=tol_p)
    np.testing.assert_allclose(np.asarray(d_only), ref_d, atol=tol_p, rtol=tol_p)


@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("dtype_name", ["f64", "f32"])
def test_surface_projection_accuracy_and_zero_callback(
    rational: bool, squared: bool, dtype_name: str
) -> None:
    if dtype_name == "f64" and not jax.config.x64_enabled:
        pytest.skip("x64 disabled")
    dtype = jnp.float64 if dtype_name == "f64" else jnp.float32
    ku, kv, pu, pv, ctrl_np, w_np, ctrl, w = _surface_fixture(rational, dtype)
    surf = rt.NurbsSurface(pu, pv, ctrl_np, ku, kv, w_np)
    u_s = np.array([0.0, 0.0, 0.42, 0.72, 1.0, 0.55], dtype=np.float64)
    v_s = np.array([0.0, 0.52, 0.48, 0.0, 1.0, 1.0], dtype=np.float64)
    on_pts = np.asarray(surf.eval_batch(u_s, v_s), dtype=np.float64)
    offsets = np.array(
        [
            [-0.4, -0.4, 0.3],
            [-0.5, 0.0, 0.35],
            [0.05, -0.05, 0.45],
            [0.0, -0.45, 0.3],
            [0.5, 0.45, 0.35],
            [0.0, 0.5, 0.3],
        ],
        dtype=np.float64,
    )
    tgt_np = on_pts + offsets
    ref = surf.project_points_batch(tgt_np)
    tgt = jnp.asarray(tgt_np, dtype=dtype)

    if rational:
        fn_full = jax.jit(
            lambda t, p, ww: rtj.project_surface(t, p, ku, kv, pu, pv, ww, squared_dist=squared)
        )
        fn_dist = jax.jit(
            lambda t, p, ww: rtj.project_surface_distance(t, p, ku, kv, pu, pv, ww, squared=squared)
        )
        fn_vg = jax.jit(
            jax.value_and_grad(
                lambda t, p, ww: jnp.sum(
                    rtj.project_surface(t, p, ku, kv, pu, pv, ww, squared_dist=squared)[3]
                    + rtj.project_surface(t, p, ku, kv, pu, pv, ww, squared_dist=squared)[0]
                    + rtj.project_surface(t, p, ku, kv, pu, pv, ww, squared_dist=squared)[1]
                ),
                argnums=(0, 1, 2),
            )
        )
        args = (tgt, ctrl, w)
    else:
        fn_full = jax.jit(
            lambda t, p: rtj.project_surface(t, p, ku, kv, pu, pv, squared_dist=squared)
        )
        fn_dist = jax.jit(
            lambda t, p: rtj.project_surface_distance(t, p, ku, kv, pu, pv, squared=squared)
        )
        fn_vg = jax.jit(
            jax.value_and_grad(
                lambda t, p: jnp.sum(
                    rtj.project_surface(t, p, ku, kv, pu, pv, squared_dist=squared)[3]
                    + rtj.project_surface(t, p, ku, kv, pu, pv, squared_dist=squared)[0]
                    + rtj.project_surface(t, p, ku, kv, pu, pv, squared_dist=squared)[1]
                ),
                argnums=(0, 1),
            )
        )
        args = (tgt, ctrl)

    _assert_zero_callbacks(fn_full, *args)
    _assert_zero_callbacks(fn_dist, *args)
    _assert_zero_callbacks(fn_vg, *args)
    u_got, v_got, pts_got, d_got = fn_full(*args)
    d_only = fn_dist(*args)
    val, grads = fn_vg(*args)

    assert u_got.dtype == dtype and v_got.dtype == dtype
    assert pts_got.dtype == dtype and d_got.dtype == dtype and d_only.dtype == dtype
    assert bool(jnp.isfinite(val)) and all(bool(jnp.all(jnp.isfinite(g))) for g in grads)

    ref_d = np.asarray(ref.distances) ** 2 if squared else np.asarray(ref.distances)
    tol_uv = 1e-9 if dtype_name == "f64" else 1e-3
    tol_p = 1e-9 if dtype_name == "f64" else 1e-3
    np.testing.assert_allclose(np.asarray(u_got), np.asarray(ref.params_u), atol=tol_uv, rtol=tol_uv)
    np.testing.assert_allclose(np.asarray(v_got), np.asarray(ref.params_v), atol=tol_uv, rtol=tol_uv)
    np.testing.assert_allclose(np.asarray(pts_got), np.asarray(ref.points), atol=tol_p, rtol=tol_p)
    np.testing.assert_allclose(np.asarray(d_got), ref_d, atol=tol_p, rtol=tol_p)
    np.testing.assert_allclose(np.asarray(d_only), ref_d, atol=tol_p, rtol=tol_p)


@pytest.mark.parametrize("rational", [False, True])
def test_vmap_and_grad_check_curve_and_surface(rational: bool) -> None:
    if not jax.config.x64_enabled:
        pytest.skip("x64 disabled")
    knots, deg, _, _, ctrl, w = _curve_fixture(rational, jnp.float64)
    t_curve = jnp.array(
        [[[0.6, 0.9, 0.3], [1.7, -0.2, 0.5]], [[0.3, 0.4, 0.1], [2.2, 0.6, 0.4]]],
        dtype=jnp.float64,
    )
    if rational:
        assert w is not None
        vm_partial = jax.jit(
            jax.vmap(
                jax.value_and_grad(
                    lambda t, p, ww: jnp.sum(
                        rtj.project_curve_distance(t, p, knots, deg, ww, squared=True)
                    ),
                    argnums=(0, 1, 2),
                ),
                in_axes=(0, None, None),
            )
        )
        _assert_zero_callbacks(vm_partial, t_curve, ctrl, w)
        vals, (gt, gp, gw) = vm_partial(t_curve, ctrl, w)
        assert vals.shape == (2,) and gt.shape == t_curve.shape
        assert gp.shape == (2, *ctrl.shape) and gw.shape == (2, *w.shape)

        p_b = jnp.stack([ctrl, ctrl + 0.1], axis=0)
        w_b = jnp.stack([w, w * 1.1], axis=0)
        vm_full = jax.jit(
            jax.vmap(lambda t, p, ww: rtj.project_curve(t, p, knots, deg, ww))
        )
        _assert_zero_callbacks(vm_full, t_curve, p_b, w_b)
        vm_out = vm_full(t_curve, p_b, w_b)
        ref_0 = rtj.project_curve(t_curve[0], p_b[0], knots, deg, w_b[0])
        np.testing.assert_allclose(np.asarray(vm_out[0][0]), np.asarray(ref_0[0]), atol=1e-11)

        check_grads(
            jax.jit(lambda t, p, ww: rtj.project_curve(t, p, knots, deg, ww, squared_dist=False)),
            (t_curve[0], ctrl, w),
            order=1,
            modes=["rev"],
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
    else:
        check_grads(
            jax.jit(lambda t, p: rtj.project_curve(t, p, knots, deg, squared_dist=True)),
            (t_curve[0], ctrl),
            order=1,
            modes=["rev"],
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

    ku, kv, pu, pv, _, _, s_ctrl, s_w = _surface_fixture(rational, jnp.float64)
    t_surf = jnp.array(
        [[[0.9, 0.8, 0.7], [1.9, 1.4, 0.5]], [[0.6, 1.5, 0.6], [2.1, 0.9, 0.8]]],
        dtype=jnp.float64,
    )
    if rational:
        assert s_w is not None
        vm_surf = jax.jit(
            jax.vmap(
                jax.value_and_grad(
                    lambda t, p, ww: jnp.sum(
                        rtj.project_surface_distance(t, p, ku, kv, pu, pv, ww, squared=False)
                    ),
                    argnums=(0, 1, 2),
                ),
                in_axes=(0, None, None),
            )
        )
        _assert_zero_callbacks(vm_surf, t_surf, s_ctrl, s_w)
        s_vals, (sgt, sgp, sgw) = vm_surf(t_surf, s_ctrl, s_w)
        assert s_vals.shape == (2,) and sgt.shape == t_surf.shape
        assert sgp.shape == (2, *s_ctrl.shape) and sgw.shape == (2, *s_w.shape)

        check_grads(
            jax.jit(
                lambda t, p, ww: rtj.project_surface(t, p, ku, kv, pu, pv, ww, squared_dist=True)
            ),
            (t_surf[0], s_ctrl, s_w),
            order=1,
            modes=["rev"],
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
    else:
        check_grads(
            jax.jit(
                lambda t, p: rtj.project_surface(t, p, ku, kv, pu, pv, squared_dist=False)
            ),
            (t_surf[0], s_ctrl),
            order=1,
            modes=["rev"],
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )


def test_kink_curve_and_surface_projection() -> None:
    if not jax.config.x64_enabled:
        pytest.skip("x64 disabled")
    knots = np.array([0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
    ctrl_np = np.array([[0.0, 0.0], [0.5, 0.6], [1.0, 0.0], [1.5, 0.8], [2.0, 0.0]], dtype=np.float64)
    tgt_np = np.array([[1.0, -0.5], [0.3, 0.5], [1.6, 0.6]], dtype=np.float64)
    ref = rt.NurbsCurve(2, ctrl_np, knots).project_points_batch(tgt_np)
    ctrl = jnp.asarray(ctrl_np, dtype=jnp.float64)
    tgt = jnp.asarray(tgt_np, dtype=jnp.float64)
    fn = jax.jit(lambda t, p: rtj.project_curve(t, p, knots, 2))
    _assert_zero_callbacks(fn, tgt, ctrl)
    u_got, pts_got, d_got = fn(tgt, ctrl)
    np.testing.assert_allclose(np.asarray(u_got), np.asarray(ref.params), atol=1e-10)
    np.testing.assert_allclose(np.asarray(pts_got), np.asarray(ref.points), atol=1e-10)
    np.testing.assert_allclose(np.asarray(d_got), np.asarray(ref.distances), atol=1e-10)
    gt, gp = jax.jit(
        jax.grad(lambda t, p: jnp.sum(rtj.project_curve(t, p, knots, 2)[0]), argnums=(0, 1))
    )(tgt, ctrl)
    np.testing.assert_allclose(np.asarray(gt[0]), np.zeros(2), atol=1e-12)
    assert bool(jnp.all(jnp.isfinite(gp)))


def test_runtime_monkeypatch_zero_callbacks(monkeypatch) -> None:
    if not jax.config.x64_enabled:
        pytest.skip("x64 disabled")
    hits = []
    orig_pure = jax.pure_callback
    orig_debug = jax.debug.callback

    def rec_pure(*a, **kw):
        hits.append("pure")
        return orig_pure(*a, **kw)

    def rec_debug(*a, **kw):
        hits.append("debug")
        return orig_debug(*a, **kw)

    monkeypatch.setattr(jax, "pure_callback", rec_pure)
    monkeypatch.setattr(jax.debug, "callback", rec_debug)

    knots, deg, _, _, ctrl, w = _curve_fixture(True, jnp.float64)
    tgt = jnp.array([[0.7, 0.8, 0.2], [1.9, -0.3, 0.6]], dtype=jnp.float64)
    ku, kv, pu, pv, _, _, s_ctrl, s_w = _surface_fixture(True, jnp.float64)
    s_tgt = jnp.array([[0.8, 0.9, 0.6], [1.7, 1.3, 0.7]], dtype=jnp.float64)

    jax.jit(jax.value_and_grad(lambda t, p, ww: jnp.sum(rtj.project_curve(t, p, knots, deg, ww)[2]), argnums=(0, 1, 2)))(tgt, ctrl, w)
    jax.jit(jax.value_and_grad(lambda t, p, ww: jnp.sum(rtj.project_surface(t, p, ku, kv, pu, pv, ww)[3]), argnums=(0, 1, 2)))(s_tgt, s_ctrl, s_w)
    assert hits == []


def test_extreme_scales_and_singular_contact() -> None:
    if not jax.config.x64_enabled:
        pytest.skip("x64 disabled")
    kv_q = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    for sc in (1e-200, 1e200):
        cp_sc = jnp.asarray(np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 0.0]]) * sc, dtype=jnp.float64)
        tgt_sc = jnp.asarray(np.array([[0.5, 0.45]]) * sc, dtype=jnp.float64)
        gt, gc = jax.jit(
            jax.grad(lambda t, c: jnp.sum(rtj.project_curve(t, c, kv_q, 2)[2]), argnums=(0, 1))
        )(tgt_sc, cp_sc)
        assert bool(jnp.all(jnp.isfinite(gt))) and bool(jnp.all(jnp.isfinite(gc)))

    p_arc_np = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    w_arc_np = np.array([1.0, np.sqrt(0.5), 1.0], dtype=np.float64)
    c_arc = rt.NurbsCurve(2, p_arc_np, kv_q, w_arc_np)
    on_curve = np.asarray(c_arc.eval(0.5), dtype=np.float64)
    x_sing = jnp.asarray(np.vstack([[0.0, 0.0], on_curve]), dtype=jnp.float64)
    p_arc = jnp.asarray(p_arc_np, dtype=jnp.float64)
    w_arc = jnp.asarray(w_arc_np, dtype=jnp.float64)

    gx_d, gp_d, gw_d = jax.grad(
        lambda x, p, ww: jnp.sum(rtj.project_curve_distance(x, p, kv_q, 2, ww, squared=False)),
        argnums=(0, 1, 2),
    )(x_sing, p_arc, w_arc)
    assert bool(jnp.all(jnp.isfinite(gx_d))) and bool(jnp.all(jnp.isfinite(gp_d))) and bool(jnp.all(jnp.isfinite(gw_d)))
    np.testing.assert_allclose(np.asarray(gx_d[1]), np.zeros(2), atol=1e-14)

    gx_p, gp_p, gw_p = jax.grad(
        lambda x, p, ww: jnp.sum(rtj.project_curve(x, p, kv_q, 2, ww)[0]),
        argnums=(0, 1, 2),
    )(x_sing, p_arc, w_arc)
    assert bool(jnp.all(jnp.isfinite(gx_p))) and bool(jnp.all(jnp.isfinite(gp_p))) and bool(jnp.all(jnp.isfinite(gw_p)))
    np.testing.assert_allclose(np.asarray(gx_p[0]), np.zeros(2), atol=1e-14)


def test_fallback_boundaries() -> None:
    if not jax.config.x64_enabled:
        pytest.skip("x64 disabled")
    unclamped = np.array([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    ctrl = jnp.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0]], dtype=jnp.float64)
    tgt = jnp.array([[1.5, 0.5]], dtype=jnp.float64)
    prims = _collect_primitive_names(
        jax.make_jaxpr(lambda t, p: rtj.project_curve_distance(t, p, unclamped, 2))(tgt, ctrl).jaxpr
    )
    assert "pure_callback" in prims

    clamped = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    with pytest.raises(Exception, match="max_iter"):
        rtj.project_curve_distance(tgt, ctrl[:3], clamped, 2, max_iter=0).block_until_ready()


def test_shared_geom_batched_curve_and_surface() -> None:
    if not jax.config.x64_enabled:
        pytest.skip("x64 disabled")
    knots, deg, _, _, ctrl, w = _curve_fixture(True, jnp.float64)
    assert w is not None
    t_b = jnp.array(
        [
            [[0.5, 0.6, 0.2], [1.4, 0.2, 0.3]],
            [[0.8, 0.9, 0.1], [2.1, -0.1, 0.4]],
            [[0.3, 0.4, 0.0], [2.5, 0.3, 0.2]],
        ],
        dtype=jnp.float64,
    )
    fn_c = jax.jit(
        jax.value_and_grad(
            lambda t, p, ww: jnp.sum(rtj.project_curve_distance(t, p, knots, deg, ww, squared=True)),
            argnums=(0, 1, 2),
        )
    )
    _assert_zero_callbacks(fn_c, t_b, ctrl, w)
    val_c, (gt_c, gp_c, gw_c) = fn_c(t_b, ctrl, w)
    assert bool(jnp.isfinite(val_c)) and gt_c.shape == t_b.shape
    assert gp_c.shape == ctrl.shape and gw_c.shape == w.shape

    ku, kv, pu, pv, _, _, s_ctrl, s_w = _surface_fixture(True, jnp.float64)
    assert s_w is not None
    st_b = jnp.array(
        [
            [[0.6, 0.7, 0.5], [1.5, 1.1, 0.4]],
            [[0.9, 1.2, 0.6], [2.0, 0.8, 0.7]],
            [[0.4, 0.5, 0.4], [2.2, 1.6, 0.5]],
        ],
        dtype=jnp.float64,
    )
    fn_s = jax.jit(
        jax.value_and_grad(
            lambda t, p, ww: jnp.sum(
                rtj.project_surface_distance(t, p, ku, kv, pu, pv, ww, squared=True)
            ),
            argnums=(0, 1, 2),
        )
    )
    _assert_zero_callbacks(fn_s, st_b, s_ctrl, s_w)
    val_s, (gt_s, gp_s, gw_s) = fn_s(st_b, s_ctrl, s_w)
    assert bool(jnp.isfinite(val_s)) and gt_s.shape == st_b.shape
    assert gp_s.shape == s_ctrl.shape and gw_s.shape == s_w.shape


def test_b5_rational_surface_grid_matches_local_and_extruded_polyline() -> None:
    if not jax.config.x64_enabled:
        pytest.skip("x64 disabled")
    from rtgeomdl.jax._device_project import _eval_surface_ders, _eval_surface_grid

    ku = np.array([0.0, 0.0, 0.5, 1.0, 1.0], dtype=np.float64)
    kv = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    p_np = np.array(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]],
            [[1.0, 0.0, 0.0], [1.0, 0.0, 5.0]],
            [[1.0, 1.0, 0.0], [1.0, 1.0, 5.0]],
        ],
        dtype=np.float64,
    )
    w_np = np.array([[1.0, 1.0], [1.0, 1.0], [2.0, 2.0]], dtype=np.float64)
    p = jnp.asarray(p_np, dtype=jnp.float64)
    w = jnp.asarray(w_np, dtype=jnp.float64)

    ug = jnp.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=jnp.float64)
    vg = jnp.array([0.0, 0.2, 0.65, 1.0], dtype=jnp.float64)
    grid_pts = _eval_surface_grid(ug, vg, p[None], w[None], ku, kv, 1, 1)[0]
    uu, vv = jnp.meshgrid(ug, vg, indexing="ij")
    local_pts = _eval_surface_ders(uu.reshape(-1), vv.reshape(-1), p, w, None, ku, kv, 1, 1, 0)[0]
    np.testing.assert_allclose(np.asarray(grid_pts), np.asarray(local_pts), atol=1e-13, rtol=1e-13)

    ku2, kv2, pu2, pv2, _, _, sp2, sw2 = _surface_fixture(True, jnp.float64)
    assert sw2 is not None
    ug2 = jnp.array([0.0, 0.3, 0.55, 1.0], dtype=jnp.float64)
    vg2 = jnp.array([0.0, 0.4, 0.85, 1.0], dtype=jnp.float64)
    g2 = _eval_surface_grid(ug2, vg2, sp2[None], sw2[None], ku2, kv2, pu2, pv2)[0]
    uu2, vv2 = jnp.meshgrid(ug2, vg2, indexing="ij")
    l2 = _eval_surface_ders(uu2.reshape(-1), vv2.reshape(-1), sp2, sw2, None, ku2, kv2, pu2, pv2, 0)[0]
    np.testing.assert_allclose(np.asarray(g2), np.asarray(l2), atol=1e-13, rtol=1e-13)

    tgt = jnp.array([[0.5, 0.01, 1.0]], dtype=jnp.float64)
    fn = jax.jit(lambda x, cp, ww: rtj.project_surface(x, cp, ku, kv, 1, 1, ww))
    fn_g = jax.jit(
        jax.value_and_grad(
            lambda x, cp, ww: jnp.sum(rtj.project_surface(x, cp, ku, kv, 1, 1, ww)[3]),
            argnums=(0, 1, 2),
        )
    )
    _assert_zero_callbacks(fn, tgt, p, w)
    _assert_zero_callbacks(fn_g, tgt, p, w)
    u, v, pt, d = fn(tgt, p, w)
    np.testing.assert_allclose(np.asarray(u), [0.25], atol=1e-12)
    np.testing.assert_allclose(np.asarray(v), [0.2], atol=1e-12)
    np.testing.assert_allclose(np.asarray(pt), [[0.5, 0.0, 1.0]], atol=1e-12)
    np.testing.assert_allclose(np.asarray(d), [0.01], atol=1e-12)


def test_b6_kink_corner_curve_and_extruded_surface() -> None:
    if not jax.config.x64_enabled:
        pytest.skip("x64 disabled")
    ku = np.array([0.0, 0.0, 0.5, 1.0, 1.0], dtype=np.float64)
    kv = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    p2 = jnp.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], dtype=jnp.float64)
    t2 = jnp.array([[0.98, 0.01], [0.98, 0.0]], dtype=jnp.float64)

    fn_c = jax.jit(lambda x, cp: rtj.project_curve(x, cp, ku, 1))
    fn_cu = jax.jit(jax.grad(lambda x, cp: jnp.sum(rtj.project_curve(x, cp, ku, 1)[0]), argnums=0))
    _assert_zero_callbacks(fn_c, t2, p2)
    _assert_zero_callbacks(fn_cu, t2, p2)
    u2, _, d2 = fn_c(t2, p2)
    gt2 = fn_cu(t2, p2)
    np.testing.assert_allclose(np.asarray(u2), [0.49, 0.49], atol=1e-12)
    np.testing.assert_allclose(np.asarray(d2), [0.01, 0.0], atol=1e-12)
    np.testing.assert_allclose(np.asarray(gt2), [[0.5, 0.0], [0.5, 0.0]], atol=1e-12)

    u_init_right = jnp.array([0.6, 0.6], dtype=jnp.float64)
    ur, _, dr = rtj.project_curve(t2, p2, ku, 1, init_u=u_init_right)
    np.testing.assert_allclose(np.asarray(ur), [0.505, 0.5], atol=1e-12)
    np.testing.assert_allclose(np.asarray(dr), [0.02, 0.02], atol=1e-12)

    p3 = jnp.array(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]],
            [[1.0, 0.0, 0.0], [1.0, 0.0, 5.0]],
            [[1.0, 1.0, 0.0], [1.0, 1.0, 5.0]],
        ],
        dtype=jnp.float64,
    )
    t3 = jnp.array([[0.98, 0.01, 1.0], [0.98, 0.0, 1.0]], dtype=jnp.float64)
    fn_s = jax.jit(lambda x, cp: rtj.project_surface(x, cp, ku, kv, 1, 1))
    fn_su = jax.jit(
        jax.grad(lambda x, cp: jnp.sum(rtj.project_surface(x, cp, ku, kv, 1, 1)[0]), argnums=0)
    )
    _assert_zero_callbacks(fn_s, t3, p3)
    _assert_zero_callbacks(fn_su, t3, p3)
    us, vs, _, ds = fn_s(t3, p3)
    gts = fn_su(t3, p3)
    np.testing.assert_allclose(np.asarray(us), [0.49, 0.49], atol=1e-12)
    np.testing.assert_allclose(np.asarray(vs), [0.2, 0.2], atol=1e-12)
    np.testing.assert_allclose(np.asarray(ds), [0.01, 0.0], atol=1e-12)
    np.testing.assert_allclose(np.asarray(gts), [[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]], atol=1e-12)

    p3_v = jnp.transpose(p3, (1, 0, 2))
    us_v, vs_v, _, ds_v = rtj.project_surface(t3, p3_v, kv, ku, 1, 1)
    np.testing.assert_allclose(np.asarray(us_v), [0.2, 0.2], atol=1e-12)
    np.testing.assert_allclose(np.asarray(vs_v), [0.49, 0.49], atol=1e-12)
    np.testing.assert_allclose(np.asarray(ds_v), [0.01, 0.0], atol=1e-12)

    p_both = jnp.array(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]],
            [[1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [1.0, 0.0, 2.0]],
            [[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 1.0, 2.0]],
        ],
        dtype=jnp.float64,
    )
    tb = jnp.array([[0.98, 0.01, 1.0]], dtype=jnp.float64)
    ub, vb, _, db = rtj.project_surface(tb, p_both, ku, ku, 1, 1)
    np.testing.assert_allclose(np.asarray(ub), [0.49], atol=1e-12)
    np.testing.assert_allclose(np.asarray(vb), [0.5], atol=1e-12)
    np.testing.assert_allclose(np.asarray(db), [0.01], atol=1e-12)


def test_b7_batch_independence_curve_and_surface() -> None:
    seg_k = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    seg_p = jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float32)
    t_near = jnp.array([[0.5005, 0.0001]], dtype=jnp.float32)
    t_pair = jnp.array([[0.5005, 0.0001], [1000.0, 0.0]], dtype=jnp.float32)

    u1, _, d1 = rtj.project_curve(t_near, seg_p, seg_k, 1)
    u2, _, d2 = rtj.project_curve(t_pair, seg_p, seg_k, 1)
    g1 = jax.grad(lambda x: jnp.sum(rtj.project_curve_distance(x, seg_p, seg_k, 1)))(t_near)
    g2 = jax.grad(lambda x: jnp.sum(rtj.project_curve_distance(x, seg_p, seg_k, 1)))(t_pair)
    np.testing.assert_allclose(np.asarray(u1[0]), 0.5005, atol=1e-6)
    np.testing.assert_allclose(np.asarray(d1[0]), 1e-4, atol=1e-6)
    np.testing.assert_allclose(np.asarray(u2[0]), np.asarray(u1[0]), atol=1e-7)
    np.testing.assert_allclose(np.asarray(d2[0]), np.asarray(d1[0]), atol=1e-7)
    np.testing.assert_allclose(np.asarray(g1[0]), [0.0, 1.0], atol=1e-4)
    np.testing.assert_allclose(np.asarray(g2[0]), np.asarray(g1[0]), atol=1e-5)

    p_b = jnp.stack([seg_p, seg_p], axis=0)
    t_b = jnp.stack([t_near, jnp.array([[1000.0, 0.0]], dtype=jnp.float32)], axis=0)
    ub, _, db = rtj.project_curve(t_b, p_b, seg_k, 1)
    np.testing.assert_allclose(np.asarray(ub[0, 0]), np.asarray(u1[0]), atol=1e-7)
    np.testing.assert_allclose(np.asarray(db[0, 0]), np.asarray(d1[0]), atol=1e-7)

    ku = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    kv = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    sp = jnp.array([[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]], dtype=jnp.float32)
    st_near = jnp.array([[0.3, 0.4, 0.1]], dtype=jnp.float32)
    st_pair = jnp.array([[0.3, 0.4, 0.1], [1e6, 0.0, 0.0]], dtype=jnp.float32)

    su1, sv1, _, sd1 = rtj.project_surface(st_near, sp, ku, kv, 1, 1)
    su2, sv2, _, sd2 = rtj.project_surface(st_pair, sp, ku, kv, 1, 1)
    sg1 = jax.grad(lambda x: jnp.sum(rtj.project_surface_distance(x, sp, ku, kv, 1, 1)))(st_near)
    sg2 = jax.grad(lambda x: jnp.sum(rtj.project_surface_distance(x, sp, ku, kv, 1, 1)))(st_pair)
    np.testing.assert_allclose(np.asarray(su1[0]), 0.3, atol=1e-6)
    np.testing.assert_allclose(np.asarray(sv1[0]), 0.4, atol=1e-6)
    np.testing.assert_allclose(np.asarray(su2[0]), np.asarray(su1[0]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(sv2[0]), np.asarray(sv1[0]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(sd2[0]), np.asarray(sd1[0]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(sg1[0]), [0.0, 0.0, 1.0], atol=1e-5)
    np.testing.assert_allclose(np.asarray(sg2[0]), np.asarray(sg1[0]), atol=1e-5)

    sp_b = jnp.stack([sp, sp], axis=0)
    st_b = jnp.stack([st_near, jnp.array([[1e6, 0.0, 0.0]], dtype=jnp.float32)], axis=0)
    sub, svb, _, sdb = rtj.project_surface(st_b, sp_b, ku, kv, 1, 1)
    np.testing.assert_allclose(np.asarray(sub[0, 0]), np.asarray(su1[0]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(svb[0, 0]), np.asarray(sv1[0]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(sdb[0, 0]), np.asarray(sd1[0]), atol=1e-6)

    fn_cj = jax.jit(lambda x, cp: rtj.project_curve(x, cp, seg_k, 1))
    fn_sj = jax.jit(lambda x, cp: rtj.project_surface(x, cp, ku, kv, 1, 1))
    _assert_zero_callbacks(fn_cj, t_pair, seg_p)
    _assert_zero_callbacks(fn_sj, st_pair, sp)


def test_b8_surface_ift_affine_knot_rescaling_invariance() -> None:
    sp = jnp.array([[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]], dtype=jnp.float32)
    tgt = jnp.array([[0.3, 0.4, 0.1]], dtype=jnp.float32)
    ku = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    kv = np.array([0.0, 0.0, 1000.0, 1000.0], dtype=np.float64)

    fn_u = jax.jit(lambda x, cp: rtj.project_surface(x, cp, ku, kv, 1, 1))
    fn_gu = jax.jit(jax.grad(lambda x, cp: jnp.sum(rtj.project_surface(x, cp, ku, kv, 1, 1)[0]), argnums=0))
    fn_gv = jax.jit(jax.grad(lambda x, cp: jnp.sum(rtj.project_surface(x, cp, ku, kv, 1, 1)[1]), argnums=0))
    _assert_zero_callbacks(fn_u, tgt, sp)
    _assert_zero_callbacks(fn_gu, tgt, sp)
    u, v, _, d = fn_u(tgt, sp)
    gu = fn_gu(tgt, sp)
    gv = fn_gv(tgt, sp)
    np.testing.assert_allclose(np.asarray(u), [0.3], atol=1e-5)
    np.testing.assert_allclose(np.asarray(v), [400.0], atol=1e-2)
    np.testing.assert_allclose(np.asarray(d), [0.1], atol=1e-5)
    np.testing.assert_allclose(np.asarray(gu), [[1.0, 0.0, 0.0]], atol=1e-5)
    np.testing.assert_allclose(np.asarray(gv), [[0.0, 1000.0, 0.0]], atol=1e-2)

    ku2 = np.array([0.0, 0.0, 1000.0, 1000.0], dtype=np.float64)
    kv2 = np.array([0.0, 0.0, 0.001, 0.001], dtype=np.float64)
    gu2 = jax.jit(jax.grad(lambda x, cp: jnp.sum(rtj.project_surface(x, cp, ku2, kv2, 1, 1)[0]), argnums=0))(tgt, sp)
    gv2 = jax.jit(jax.grad(lambda x, cp: jnp.sum(rtj.project_surface(x, cp, ku2, kv2, 1, 1)[1]), argnums=0))(tgt, sp)
    np.testing.assert_allclose(np.asarray(gu2), [[1000.0, 0.0, 0.0]], atol=1e-2)
    np.testing.assert_allclose(np.asarray(gv2), [[0.0, 0.001, 0.0]], atol=1e-5)


def test_b9_eager_partial_vmap_zero_host_calls_and_invalid_weights(monkeypatch) -> None:
    import rtgeomdl.jax._common as _jc

    seg_k = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    seg_p = jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float32)
    seg_w = jnp.array([1.0, 1.5], dtype=jnp.float32)
    seg_t = jnp.array([[[0.25, 0.1]], [[0.75, 0.2]]], dtype=jnp.float32)
    seg_u0 = jnp.array([0.2], dtype=jnp.float32)

    sk = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    sp = jnp.array([[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]], dtype=jnp.float32)
    sw = jnp.array([[1.0, 1.2], [0.8, 1.1]], dtype=jnp.float32)
    st = jnp.array([[[0.3, 0.4, 0.1]], [[0.6, 0.7, 0.2]]], dtype=jnp.float32)

    import sys

    mapped = jax.vmap(
        lambda x, p, w: rtj.project_curve_distance(x, p, seg_k, 1, w, init_u=seg_u0),
        in_axes=(0, None, None),
    )
    mapped(seg_t, seg_p, seg_w).block_until_ready()
    reads = []
    orig_bool = type(seg_w).__bool__

    def spy_bool(arr):
        if sys._getframe(1).f_globals.get("__name__") == _jc.__name__:
            reads.append(arr.shape)
        return orig_bool(arr)

    monkeypatch.setattr(type(seg_w), "__bool__", spy_bool)
    hf_calls = []
    np_calls = []
    orig_hf = _jc._host_f64
    orig_np = np.asarray

    def spy_hf(arr):
        hf_calls.append(getattr(arr, "shape", None))
        return orig_hf(arr)

    def spy_np(arr, *args, **kwargs):
        if isinstance(arr, jax.Array):
            np_calls.append(getattr(arr, "shape", None))
        return orig_np(arr, *args, **kwargs)

    monkeypatch.setattr(_jc, "_host_f64", spy_hf)
    monkeypatch.setattr(np, "asarray", spy_np)

    _ = jax.vmap(lambda ti: rtj.project_curve_distance(ti, seg_p, seg_k, 1))(seg_t)
    _ = jax.vmap(lambda ti: rtj.project_curve_distance(ti, seg_p, seg_k, 1, seg_w))(seg_t)
    _ = jax.vmap(lambda ti: rtj.project_curve_distance(ti, seg_p, seg_k, 1, init_u=seg_u0))(seg_t)
    _ = rtj.project_curve_distance(seg_t[0], seg_p, seg_k, 1, init_u=seg_u0)
    _ = jax.vmap(lambda ti: rtj.project_surface_distance(ti, sp, sk, sk, 1, 1))(st)
    _ = jax.vmap(lambda ti: rtj.project_surface_distance(ti, sp, sk, sk, 1, 1, sw))(st)
    for _ in range(2):
        mapped(seg_t, seg_p, seg_w).block_until_ready()
    assert reads == []
    assert hf_calls == []
    assert np_calls == []

    monkeypatch.setattr(_jc, "_host_f64", orig_hf)
    monkeypatch.setattr(np, "asarray", orig_np)

    monkeypatch.setattr(type(seg_w), "__bool__", orig_bool)
    for bad_w in ([-1.0, -1.0], [1.0, 0.0], [np.inf, 1.0], [1.0, np.nan]):
        bw = jnp.array(bad_w, dtype=jnp.float32)
        with pytest.raises(rt.NurbsError, match="weight"):
            rtj.project_curve_distance(seg_t[0], seg_p, seg_k, 1, np.asarray(bw))
        assert jnp.isnan(rtj.project_curve_distance(seg_t[0], seg_p, seg_k, 1, bw)).all()
        assert jnp.isnan(mapped(seg_t, seg_p, bw)).all()
        fn_jit_bad = jax.jit(lambda x, cp, ww: rtj.project_curve_distance(x, cp, seg_k, 1, ww))
        _assert_zero_callbacks(fn_jit_bad, seg_t[0], seg_p, bw)
        assert bool(jnp.all(jnp.isnan(fn_jit_bad(seg_t[0], seg_p, bw))))

    for bad_sw in ([[-1.0, -1.0], [1.0, 1.0]], [[1.0, 0.0], [1.0, 1.0]]):
        bsw = jnp.array(bad_sw, dtype=jnp.float32)
        with pytest.raises(rt.NurbsError, match="weight"):
            rtj.project_surface_distance(st[0], sp, sk, sk, 1, 1, np.asarray(bsw))
        assert jnp.isnan(rtj.project_surface_distance(st[0], sp, sk, sk, 1, 1, bsw)).all()
        fn_sjit_bad = jax.jit(
            lambda x, cp, ww: rtj.project_surface_distance(x, cp, sk, sk, 1, 1, ww)
        )
        _assert_zero_callbacks(fn_sjit_bad, st[0], sp, bsw)
        assert bool(jnp.all(jnp.isnan(fn_sjit_bad(st[0], sp, bsw))))

    fn_vm_grad = jax.vmap(
        jax.value_and_grad(
            lambda ti, cp, ww: jnp.sum(rtj.project_curve_distance(ti, cp, seg_k, 1, ww)),
            argnums=(0, 1, 2),
        ),
        in_axes=(0, None, None),
    )
    _assert_zero_callbacks(fn_vm_grad, seg_t, seg_p, seg_w)


def test_unequal_corner_adjacent_grid_sample():
    k = np.array([0., 0., .5, 1., 1.])
    p = jnp.array([[0., 0.], [1., 0.], [1., 2.]])
    x = jnp.array([[.94, .07], [.95, .06], [.96, .05]])
    tol = 1e-12 if jax.config.x64_enabled else 1e-6

    def project(t):
        return rtj.project_curve(t, p, k, 1)

    u, _, d = jax.jit(project)(x)
    g = jax.jit(jax.grad(lambda t: project(t)[0].sum()))(x)
    # The vertical leg is closer for every target, u = .5 + y / 4.
    np.testing.assert_allclose(u, [.5175, .515, .5125], atol=tol, rtol=0)
    np.testing.assert_allclose(d, [.06, .05, .04], atol=tol, rtol=0)
    np.testing.assert_allclose(g, [[0., .25]] * 3, atol=tol, rtol=0)
    local = rtj.project_curve(x, p, k, 1, init_u=jnp.full((3,), .45))
    np.testing.assert_allclose(local[0], [.47, .475, .48], atol=tol, rtol=0)


@pytest.mark.parametrize("surface", [False, True])
def test_nonfinite_projection_targets_eager_and_jit(surface):
    k = np.array([0.0, 0.0, 1.0, 1.0])
    p = jnp.array([[[0., 0., 0.], [0., 1., 0.]], [[1., 0., 0.], [1., 1., 0.]]])
    tol = 1e-12 if jax.config.x64_enabled else 1e-6

    def project(t):
        if surface:
            return rtj.project_surface(t, p, k, k, 1, 1)
        return rtj.project_curve(t, p[:, 0], k, 1)

    compiled = jax.jit(project)
    for bad in (np.nan, np.inf):
        t = jnp.array([[0.31, 0.64, 0.27], [-0.2, bad, 0.1], [1.2, 1.1, -0.3]])
        with pytest.raises(rt.NurbsError, match="target_point"):
            project(t)
        _assert_zero_callbacks(compiled, t)
        *params, points, dist = compiled(t)
        for value in (*params, points, dist):
            assert np.isnan(np.asarray(value[1])).all()
        finite = np.asarray(t)[::2]
        expected = np.zeros_like(finite)
        expected[:, :len(params)] = np.clip(finite[:, :len(params)], 0, 1)
        for i, param in enumerate(params):
            np.testing.assert_allclose(param[::2], expected[:, i], atol=tol, rtol=0)
        np.testing.assert_allclose(points[::2], expected, atol=tol, rtol=0)
        np.testing.assert_allclose(dist[::2], np.linalg.norm(finite - expected, axis=1), atol=tol, rtol=0)


@pytest.mark.parametrize("surface", [False, True])
@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("distance_only,squared", [(False, False), (True, False), (True, True)])
def test_projection_invalid_row_isolation(surface, rational, distance_only, squared, monkeypatch):
    k = np.array([0., 0., 1., 1.])
    p = jnp.array([[[0., 0., 0.], [0., 1., 0.]], [[1., 0., 0.], [1., 1., 0.]]])
    w = jnp.array([[1., 1.2], [.8, 1.1]])
    if not surface:
        p, w = p[:, 0], w[:, 0]
    geometry = (p, w) if rational else (p,)
    clean = jnp.array([[.31, .44, .2], [.62, .22, .3]])

    def project(t, c, *weights):
        if surface:
            if distance_only:
                return rtj.project_surface_distance(t, c, k, k, 1, 1, *weights, squared=squared)
            return rtj.project_surface(t, c, k, k, 1, 1, *weights)
        if distance_only:
            return rtj.project_curve_distance(t, c, k, 1, *weights, squared=squared)
        return rtj.project_curve(t, c, k, 1, *weights)

    def loss(t, *args):
        out = project(t, *args)
        return (out if distance_only else out[-1])[0], out

    argnums = tuple(range(1 + len(geometry)))
    evaluate = jax.jit(jax.value_and_grad(loss, argnums, has_aux=True))
    _assert_zero_callbacks(evaluate, clean, *geometry)
    (expected, _), reference = evaluate(clean, *geometry)
    for bad in (np.nan, np.inf, -np.inf):
        t = clean.at[1, 1].set(bad)
        for concrete in (t, np.asarray(t)):
            with pytest.raises(rt.NurbsError, match="target_point"):
                project(concrete, *geometry)
        (value, outputs), grads = evaluate(t, *geometry)
        for output in jax.tree_util.tree_leaves(outputs):
            assert np.isnan(np.asarray(output[1])).all()
        np.testing.assert_array_equal(value, expected)
        np.testing.assert_array_equal(grads[0][1], 0.)
        for grad, ref in zip(grads, reference):
            assert np.isfinite(grad).all()
            np.testing.assert_array_equal(grad, ref)

    closed = jax.jit(lambda c: project(t, c, *geometry[1:]))(p)
    for output in jax.tree_util.tree_leaves(closed):
        assert np.isnan(np.asarray(output[1])).all()

    def forbid_read(arr):
        pytest.fail("host scalar read during partial vmap")

    monkeypatch.setattr(type(clean), "__bool__", forbid_read)
    jax.vmap(project, (None, 0) + (None,) * int(rational))(clean, p[None], *geometry[1:])


@pytest.mark.parametrize("surface", [False, True])
@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("distance_only", [False, True])
@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_translated_projection_invalid_rows(surface, rational, batched, distance_only, squared, dtype):
    if dtype == jnp.float64 and not jax.config.x64_enabled:
        pytest.skip("x64 disabled")
    h = 1e-10
    z = 1e30 if dtype == jnp.float32 else 1e300
    k = np.array([0., 0., 1., 1.])
    p = jnp.array([[[0., 0., z], [0., h, z]], [[h, 0., z], [h, h, z]]], dtype=dtype)
    w = jnp.array([[1., 1.2], [.8, 1.1]], dtype=dtype)
    clean = jnp.array([[.31 * h, 1.2 * h, z], [.62 * h, .22 * h, z]], dtype=dtype)
    if surface:
        fn = rtj.project_surface_distance if distance_only else rtj.project_surface
        knots_degrees = (k, k, 1, 1)
    else:
        fn = rtj.project_curve_distance if distance_only else rtj.project_curve
        knots_degrees = (k, 1)
        p, w = p[:, 0], w[:, 0]
    if batched:
        p = jnp.stack((p, p.at[..., 0].add(.1 * h)))
        w = jnp.stack((w, w))
    geometry = (p, w) if rational else (p,)
    options = {"squared" if distance_only else "squared_dist": squared}

    def loss(t, c, *weights):
        out = fn(t, c, *knots_degrees, *weights, **options)
        dist = out if distance_only else out[-1]
        return dist[..., 0].sum(), out

    argnums = tuple(range(1 + len(geometry)))
    evaluate = jax.jit(jax.value_and_grad(loss, argnums, has_aux=True))
    _assert_zero_callbacks(evaluate, clean, *geometry)
    (expected, _), reference = evaluate(clean, *geometry)
    for bad in (np.nan, np.inf, -np.inf):
        t = clean.at[1, 1].set(bad)
        (value, outputs), grads = evaluate(t, *geometry)
        np.testing.assert_array_equal(value, expected)
        for output in jax.tree_util.tree_leaves(outputs):
            rows = np.asarray(output) if batched else np.asarray(output)[None]
            assert np.isfinite(rows[:, 0]).all()
            assert np.isnan(rows[:, 1]).all()
        np.testing.assert_array_equal(grads[0][1], 0.)
        for grad, ref, arg in zip(grads, reference, (t, *geometry), strict=True):
            assert grad.shape == arg.shape
            assert np.isfinite(grad).all()
            np.testing.assert_array_equal(grad, ref)
