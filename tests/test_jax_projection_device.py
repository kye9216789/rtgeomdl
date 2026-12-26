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
