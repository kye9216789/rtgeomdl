import os
import subprocess
import sys
from functools import partial

import numpy as np
import pytest

import rtgeomdl as rt

jax = pytest.importorskip("jax")
from rtgeomdl import jax as rtj  # noqa: E402
from rtgeomdl.jax import _common  # noqa: E402

jnp = jax.numpy
enable_x64 = (
    jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
)
K = np.array([0.0, 0.0, 0.0, 0.3, 1.0, 1.0, 1.0])
OPS = ("curve", 0, 1, 2, "paired", "grid")


@pytest.fixture
def device_only(monkeypatch):
    monkeypatch.setattr(_common, "_has_local_cpu", lambda: False)


def _case(op, rational):
    surface = op in ("paired", "grid")
    u = jnp.array([0.13, 0.54, 0.87])
    v = jnp.array([0.17, 0.68, 0.42])[: 2 if op == "grid" else 3]
    shape = (4, 4) if surface else (4,)
    rng = np.random.default_rng(357)
    p = jnp.asarray(rng.normal(size=(*shape, 3)))
    args = (u, v, p) if surface else (u, p)
    if rational:
        args += (jnp.asarray(rng.uniform(0.75, 1.5, size=shape)),)

    def evaluate(*xs):
        *params, points = xs[:-1] if rational else xs
        weights = xs[-1] if rational else None
        if surface:
            fn = rtj.eval_surface_grid if op == "grid" else rtj.eval_surface
            return fn(*params, points, K, K, 2, 2, weights)
        if op == "curve":
            return rtj.eval_curve(*params, points, K, 2, weights)
        return rtj.eval_curve_ders(*params, points, K, 2, op, weights)

    def reference(xs, seed=None):
        *params, points = xs[:-1] if rational else xs
        weights = xs[-1] if rational else None
        if surface:
            s = rt.NurbsSurface(2, 2, points, K, K, weights)
            if seed is None:
                return (s.eval_grid if op == "grid" else s.eval_batch)(*params)
            fn = rt.surface_eval_grid_vjp if op == "grid" else rt.surface_eval_vjp
            g = fn(s, *params, seed)
            result = (g.grad_u, g.grad_v, g.grad_ctrlpts)
        else:
            c = rt.NurbsCurve(2, points, K, weights)
            if op == "curve":
                if seed is None:
                    return c.eval_batch(*params)
                g = rt.curve_eval_vjp(c, *params, seed)
            else:
                if seed is None:
                    return c.eval_ders_batch(*params, op)
                g = rt.curve_eval_ders_vjp(c, *params, op, seed)
            result = (g.grad_u, g.grad_ctrlpts)
        return (*result, g.grad_weights) if rational else result

    return evaluate, reference, args


def _equations(graph):
    for eqn in graph.eqns:
        yield eqn
        for obj in jax.tree_util.tree_leaves(eqn.params):
            inner = getattr(obj, "jaxpr", obj)
            if hasattr(inner, "eqns"):
                yield from _equations(inner)


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("rational", [False, True])
def test_device_evaluation(device_only, op, rational, x64):
    with enable_x64(x64):
        fn, reference, args = _case(op, rational)
        host = tuple(np.asarray(x, dtype=np.float64) for x in args)
        expected = reference(host)
        rng = np.random.default_rng(901)
        seed = jnp.asarray(rng.normal(size=expected.shape))
        tangents = tuple(jnp.asarray(rng.normal(size=x.shape)) for x in args)
        grad = jax.grad(lambda *xs: (fn(*xs) * seed).sum(), tuple(range(len(args))))
        for transform in (fn, grad, jax.vmap(fn), jax.vmap(grad)):
            inputs = args if transform in (fn, grad) else tuple(x[None] for x in args)
            for eqn in _equations(jax.make_jaxpr(transform)(*inputs)):
                assert "callback" not in eqn.primitive.name
                if eqn.primitive.name == "dot_general":
                    assert eqn.params["precision"] == (jax.lax.Precision.HIGHEST,) * 2

        atol, rtol = (2e-11, 2e-11) if x64 else (4e-5, 2e-5)
        actual, pull = jax.vjp(jax.jit(fn), *args)
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
        mapped = jax.jit(jax.vmap(fn))(*(jnp.stack((x, x)) for x in args))
        np.testing.assert_allclose(
            mapped, np.stack((expected, expected)), atol=atol, rtol=rtol
        )
        gradients = reference(host, np.asarray(seed, dtype=np.float64))
        for result in (jax.jit(grad)(*args), pull(seed)):
            for observed, target in zip(result, gradients, strict=True):
                np.testing.assert_allclose(observed, target, atol=atol, rtol=rtol)
        _, tangent = jax.jvp(jax.jit(fn), args, tangents)

        def shifted(h):
            return reference(
                tuple(
                    x + h * np.asarray(t, np.float64)
                    for x, t in zip(host, tangents, strict=True)
                )
            )

        h = 1e-5
        fd = (shifted(-2 * h) - 8 * shifted(-h) + 8 * shifted(h) - shifted(2 * h)) / (
            12 * h
        )
        np.testing.assert_allclose(
            tangent, fd, atol=max(atol, 2e-8), rtol=max(rtol, 2e-9)
        )


def test_fp32_rounded_full_break(device_only):
    knots = np.repeat([0.0, 0.7, 1.0], 2)
    x = np.array([0.7, np.nextafter(np.float32(0.7), np.float32(1))], np.float32)
    p = np.array([[0.0], [1.0], [4.0], [5.0]], np.float32)
    expected = rt.NurbsCurve(1, p.astype(float), knots).eval_batch(x.astype(float))
    observed = jax.jit(lambda u, c: rtj.eval_curve(u, c, knots, 1))(x, p)
    np.testing.assert_allclose(observed, expected, atol=3e-7, rtol=0)


def test_unknown_cpu_backend(monkeypatch):
    def missing(*, backend):
        assert backend == "cpu"
        raise RuntimeError("Unknown backend cpu")

    monkeypatch.setattr(jax, "local_devices", missing)
    assert not _common._has_local_cpu()


def test_missing_cpu(device_only, monkeypatch):
    from rtgeomdl.jax import _device_lsq

    x = jnp.ones((8, 3))
    plan = rt.CurveLsqDiffPlan(np.linspace(0, 1, 8), K, 2, 4)
    knots = rt.generate_uniform_knots(6, 8)
    with pytest.raises(RuntimeError, match="JAX_PLATFORMS=cuda,cpu"):
        jax.jit(lambda z: rtj.eval_curve(z[:2, 0], z, knots, 6))(x)
    monkeypatch.setattr(_device_lsq, "_get_curve_operator_np", lambda *_: None)
    with pytest.raises(RuntimeError, match="JAX_PLATFORMS=cuda,cpu"):
        jax.jit(lambda z: rtj.fit_curve_lsq_with_plan(z, plan))(x)
    with pytest.raises(RuntimeError, match="JAX_PLATFORMS=cuda,cpu"):
        jax.jit(lambda z: rtj.fit_curve_lsq(z, 2, 4))(x)
    with pytest.raises(RuntimeError, match="JAX_PLATFORMS=cuda,cpu"):
        jax.jit(lambda z: rtj.eval_curve(z[:0, 0], z[:4], K, 2))(x)


def test_concrete_validation(device_only):
    for op in OPS:
        fn, _, args = _case(op, True)
        args = tuple(np.asarray(a) for a in args)
        with pytest.raises(rt.DomainError):
            fn(args[0] + 2, *args[1:])
        with pytest.raises(rt.NurbsError, match="weight"):
            fn(*args[:-1], -args[-1])
        with pytest.raises(rt.NurbsError, match="ctrlpts"):
            fn(*args[:-2], args[-2] * np.nan, args[-1])


@pytest.mark.parametrize("op", OPS)
def test_invalid_mapped_lanes(device_only, op):
    fn, reference, args = _case(op, True)
    expected = reference(tuple(np.asarray(x, dtype=np.float64) for x in args))
    invalid = [2.0] * (len(args) - 2) + [np.nan, 0.0]
    batch = tuple(
        jnp.stack([x] * (len(args) + 1)).at[i + 1].set(value)
        for i, (x, value) in enumerate(zip(args, invalid, strict=True))
    )
    result = jax.jit(jax.vmap(fn))(*batch)
    np.testing.assert_allclose(result[0], expected, atol=4e-5, rtol=2e-5)
    assert np.isnan(np.asarray(result[1:])).all()


def test_static_paired_mismatch(device_only):
    fn, _, (u, v, p, w) = _case("paired", True)
    with pytest.raises(ValueError, match="got 3 vs 2"):
        jax.jit(fn)(u, v[:2], p, w)


@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("transpose", [False, True])
def test_small_surface_partial(device_only, grid, transpose):
    h = 1 / 256
    knots = np.repeat([0.0, h], 2)
    fn = rtj.eval_surface_grid if grid else rtj.eval_surface
    x = jnp.array([h / 2], jnp.float32)

    def surface(t, d):
        p = jnp.array([[4096.0, 4096.0], [0.0, d]], jnp.float32)
        w = jnp.array([[1.0, 1.0], [2.0, 2.0]], jnp.float32)
        if transpose:
            return fn(t, x, p.T[..., None], knots, knots, 1, 1, w.T)
        return fn(x, t, p[..., None], knots, knots, 1, 1, w)

    @jax.jit
    def check(t, d):
        def f(z):
            return surface(z, d)

        y, tangent = jax.jvp(f, (t,), (jnp.ones_like(t),))
        return tangent, jax.vjp(f, t)[1](jnp.ones_like(y))[0]

    for d in (2**-20, 0.001):
        for result in check(x, d):
            np.testing.assert_allclose(result, 2 * d / (3 * h), rtol=3e-6, atol=0)


def _eval_along_u(op, knots, degree=1):
    def evaluate(x, p, w):
        if op == "curve":
            return rtj.eval_curve(x, p, knots, degree, w)
        if op == 2:
            return rtj.eval_curve_ders(x, p, knots, degree, 2, w)
        fn = rtj.eval_surface_grid if op == "grid" else rtj.eval_surface
        v = jnp.full_like(x, 0.5)
        return fn(x, v, jnp.stack((p, p), 1), knots, [0.0, 0.0, 1.0, 1.0], degree, 1, w)

    return evaluate


@pytest.mark.parametrize("op", ["curve", 2, "paired", "grid"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_common_scale(device_only, op, dtype):
    with enable_x64(dtype == np.float64):
        _check_scale(op, dtype)


def _check_scale(op, dtype):
    fn = _eval_along_u(op, np.repeat([0.0, 1.0], 2))
    x = jnp.array([0.25], dtype)

    @jax.jit
    def check(p, w):
        def value(t, a):
            return fn(t, p, a)

        y, tangent = jax.jvp(value, (x, w), (jnp.ones_like(x), jnp.zeros_like(w)))

        def first(t, a):
            return value(t, a).reshape(-1)[0]

        grad = jax.grad(first, (0, 1))(x, w)
        pull = jax.vjp(value, x, w)[1](
            jnp.zeros_like(y).reshape(-1).at[0].set(1).reshape(y.shape)
        )
        direction = jnp.zeros_like(w).at[1].set(w[1])
        weight_tangent = jax.jvp(lambda a: first(x, a), (w,), (direction,))[1]
        return y, tangent, grad, pull, weight_tangent

    big = 1e38 if dtype == np.float32 else 1e308 / 2
    tol = 3e-6 if dtype == np.float32 else 2e-14
    for scale in (big, 1 / big):
        for ratio in (1, 2):
            w = np.array([scale, scale * ratio], dtype)
            r = float(w[1]) / float(w[0])
            den = 0.75 + 0.25 * r
            derivatives = [
                0.25 * r / den,
                r / den**2,
                -2 * r * (r - 1) / den**3,
                6 * r * (r - 1) ** 2 / den**4,
            ]
            target = np.asarray(derivatives)
            expected = 0.1875 * np.array([-r, 1.0]) / den**2
            if op in ("paired", "grid"):
                w = np.stack((w, w), axis=1)
                expected = np.stack((expected, expected), axis=1) / 2
            for size in (1.0, 1e15):
                y, tangent, grad, pull, weight_tangent = check(
                    jnp.array([[0.0], [size]], dtype), w
                )
                np.testing.assert_allclose(
                    weight_tangent, size * 0.1875 * r / den**2, rtol=tol
                )
                n = 3 if op == 2 else 1
                np.testing.assert_allclose(y.flatten(), size * target[:n], rtol=tol)
                np.testing.assert_allclose(
                    tangent.flatten(), size * target[1 : n + 1], rtol=tol
                )
                for du, dw in (grad, pull):
                    np.testing.assert_allclose(du, size * target[1], rtol=tol)
                    if size == 1.0:
                        np.testing.assert_allclose(
                            np.asarray(dw, float) * scale, expected, rtol=tol
                        )


@pytest.mark.parametrize("op", ["curve", 2, "paired", "grid"])
def test_explicit_fp32_in_x64(device_only, op):
    knots = np.repeat([0.0, 0.7, 1.0], 2)
    fn = _eval_along_u(op, knots)
    with enable_x64(True), np.errstate(over="raise"):
        x = jnp.array([0.7, np.nextafter(np.float32(0.7), np.float32(1))], jnp.float32)
        p = jnp.array([[0.0], [1.0], [4.0], [5.0]], jnp.float32)
        w = jnp.ones((4, 2) if op in ("paired", "grid") else 4, jnp.float32)
        f = jax.jit(lambda t: fn(t, p, w))
        y, tangent = jax.jvp(f, (x,), (jnp.ones_like(x),))
        grad = jax.grad(lambda t: f(t).sum())(x)
        (pull,) = jax.vjp(f, x)[1](jnp.ones(y.shape, jnp.float32))
        for result in (y, tangent, grad, pull):
            assert result.dtype == jnp.float32
            assert np.isfinite(result).all()
        np.testing.assert_allclose(
            y.reshape(2, -1)[:, 0], [1.0, 4.0], atol=3e-7, rtol=0
        )
        np.testing.assert_allclose(grad, pull, rtol=1e-6)


@pytest.mark.parametrize("op", ["curve", 2, "paired", "grid"])
def test_inactive_weight_scale(device_only, op):
    fn = _eval_along_u(op, np.repeat([0.0, 0.5, 1.0], 2))
    x = jnp.array([0.125], jnp.float32)
    p = jnp.arange(4, dtype=x.dtype)[:, None]
    w = jnp.array([1e-38, 1e-38, 1e38, 1e38], x.dtype)
    if op in ("paired", "grid"):
        w = jnp.stack((w, w), axis=1)
    y, tangent = jax.jvp(lambda t: fn(t, p, w), (x,), (jnp.ones_like(x),))
    np.testing.assert_allclose(y.flatten()[0], 0.25, rtol=1e-6)
    np.testing.assert_allclose(tangent.flatten()[0], 2.0, rtol=1e-6)


def _cuda_probe():
    assert jax.default_backend() == "gpu"
    with pytest.raises(RuntimeError, match="JAX_PLATFORMS=cuda,cpu"):
        rtj.fit_curve_lsq(jnp.ones((8, 3)), 2, 4)

    def check(fn, *xs):
        for y in jax.tree_util.tree_leaves(jax.block_until_ready(jax.jit(fn)(*xs))):
            assert y.device.platform == "gpu"
            assert np.isfinite(np.asarray(y)).all()

    for op in OPS:
        fn, _, args = _case(op, True)
        check(fn, *args)
        check(jax.grad(lambda *xs: fn(*xs).sum(), tuple(range(len(args)))), *args)
    _, _, (u, p, w) = _case("curve", True)
    _, _, (_, _, s, sw) = _case("grid", True)
    check(lambda x, c, a: rtj.project_curve(x, c, K, 2, weights=a), p[:2], p, w)
    check(
        lambda x, c, a: rtj.project_surface(x, c, K, K, 2, 2, weights=a), p[:2], s, sw
    )
    t = np.linspace(0, 1, 9)
    curve = rt.CurveLsqDiffPlan(t, K, 2, 4)
    surface = rt.SurfaceLsqDiffPlan(t, t, K, K, 2, 2, 4, 4)
    check(lambda x: rtj.fit_curve_lsq_with_plan(x, curve), jnp.tile(u, (9, 1)))
    check(lambda x: rtj.fit_surface_lsq_with_plan(x, surface), jnp.tile(u, (9, 9, 1)))


@pytest.mark.requires_capability("cuda")
def test_cuda_only():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    subprocess.run(
        [sys.executable, __file__],
        check=True,
        env=dict(os.environ, JAX_PLATFORMS="cuda"),
    )


@pytest.mark.parametrize("op", ["curve", 2, "paired", "grid"])
def test_weight_direction_scale(device_only, op):
    fn = _eval_along_u(op, np.repeat([0.0, 1.0], 2))

    @jax.jit
    def check(p, w, dw):
        def value(a):
            return fn(jnp.array([0.25], p.dtype), p, a).flatten()

        tangent = jax.jvp(value, (w,), (dw,))[1]
        jac = jax.jacrev(value)(w)
        return tangent, jac

    cases = [(1e30, 1e38, 1, 1.0), (1e30, 1e30, 1, 1e-10), (1e30, 1e38, 2, 1.0)]
    if jax.config.x64_enabled:
        cases.append((1e40, 1e30, 1, 1e-10))
    for size, scale, ratio, delta in cases:
        dtype = jnp.float64 if size > 1e38 else jnp.float32
        p = jnp.array([[-size], [size]], dtype)
        w = jnp.array([scale, scale * ratio], dtype)
        if op in ("paired", "grid"):
            w = jnp.stack((w, w), axis=1)
        dw = jnp.zeros_like(w).at[1].set(delta)
        assert "callback" not in str(jax.make_jaxpr(check)(p, w, dw))
        tangent, jac = check(p, w, dw)
        r = ratio - 1
        d = 1 + 0.25 * r
        expected = (
            2
            * size
            * delta
            / scale
            * np.array(
                [
                    0.1875 / d**2,
                    0.5 / d**2 - 0.375 * r / d**3,
                    -2 / d**2 - 2 * r / d**3 + 1.125 * r**2 / d**4,
                ]
            )
        )
        for actual in (
            tangent,
            (np.asarray(jac, float) * np.asarray(dw)).reshape(len(jac), -1).sum(1),
        ):
            np.testing.assert_allclose(actual, expected[: len(actual)], rtol=4e-6)


@pytest.mark.parametrize("op", ["curve", 2, "paired", "grid"])
def test_disjoint_weight_scales(device_only, op):
    fn = _eval_along_u(op, np.repeat([0.0, 0.5, 1.0], 2))
    p = jnp.arange(4, dtype=jnp.float32)[:, None]
    x = jnp.array([0.125, 0.625], p.dtype)

    @jax.jit
    def check(t, w):
        def value(u, a):
            y = fn(u, p, a)
            if op == "grid":
                y = y[jnp.arange(u.size), jnp.arange(u.size)]
            return y.reshape(u.size, -1)

        y, dx = jax.jvp(lambda u: value(u, w), (t,), (jnp.ones_like(t),))
        dw = jax.jvp(lambda a: value(t, a), (w,), (w.at[::2].set(0),))[1]
        grad = jax.grad(lambda u, a: value(u, a)[:, 0].sum(), (0, 1))(t, w)
        return y, dx, dw, *grad

    for scale in (1e20, 1e38):
        w = jnp.array([1 / scale, 1 / scale, scale, scale], p.dtype)
        if op in ("paired", "grid"):
            w = jnp.stack((w, w), axis=1)
        assert "callback" not in str(jax.make_jaxpr(check)(x, w))
        joint = check(x, w)
        singles = [check(t[None], w) for t in x]
        for i, (actual, a, b) in enumerate(zip(joint, *singles, strict=True)):
            expected = (
                np.add(np.asarray(a), np.asarray(b))
                if i == 4
                else np.concatenate((a, b))
            )
            assert np.isfinite(actual).all()
            np.testing.assert_allclose(actual, expected, rtol=2e-6)
        np.testing.assert_allclose(joint[0][:, 0], [0.25, 2.25])
        np.testing.assert_allclose(joint[1][:, 0], 2.0)
        np.testing.assert_allclose(joint[2][:, 0], 0.1875)


def test_grid_checkerboard_weight_scale(device_only):
    knots = np.repeat([0.0, 0.5, 1.0], 2)
    u = jnp.array([0.125, 0.625], jnp.float32)
    v = jnp.array([0.125, 0.375, 0.875], u.dtype)
    p = jnp.asarray(np.moveaxis(np.indices((4, 4)), 0, -1), u.dtype)
    w = jnp.array([[1e-38, 1e38], [1e38, 1e-38]], u.dtype).repeat(2, 0).repeat(2, 1)

    def grid(a, b, weights):
        return rtj.eval_surface_grid(a, b, p, knots, knots, 1, 1, weights)

    check = jax.jit(jax.grad(lambda *args: grid(*args).sum(), (0, 1, 2)))
    assert "callback" not in str(jax.make_jaxpr(check)(u, v, w))
    expected = np.stack(
        np.meshgrid([0.25, 2.25], [0.25, 0.75, 2.75], indexing="ij"), -1
    )
    np.testing.assert_allclose(grid(u, v, w), expected, rtol=2e-6)
    du, dv, dw = check(u, v, w)
    np.testing.assert_allclose(du, 2 * v.size, rtol=2e-6)
    np.testing.assert_allclose(dv, 2 * u.size, rtol=2e-6)
    assert np.isfinite(dw).all()


def test_bilinear_corner_scale(device_only):
    knots = np.repeat([0.0, 1.0], 2)
    x = jnp.array([1e-20], jnp.float32)
    w = jnp.ones((2, 2), x.dtype)

    def value(u, v, p, weights):
        return rtj.eval_surface_grid(u, v, p, knots, knots, 1, 1, weights).sum()

    check = jax.jit(jax.value_and_grad(value, (0, 1, 3)))
    for size in (1e38, 1e30):
        p = jnp.zeros((2, 2, 1), x.dtype).at[1, 1, 0].set(size)
        assert "callback" not in str(jax.make_jaxpr(check)(x, x, p, w))
        y, (du, dv, dw) = check(x, x, p, w)
        target = size * 1e-40
        np.testing.assert_allclose(y, target, rtol=2e-6)
        np.testing.assert_allclose([du, dv], size * 1e-20, rtol=2e-6)
        np.testing.assert_allclose(
            dw, target * np.array([[-1.0, -1e-20], [-1e-20, 1.0]]), rtol=2e-6
        )


@pytest.mark.parametrize("op", ["curve", 2, "paired", "grid"])
def test_weight_scatter_scale(device_only, op):
    fn = _eval_along_u(op, np.repeat([0.0, 1.0], 2))
    p = jnp.array([[0.0], [0.01]], jnp.float32)
    w = jnp.array([2e-38, 1.0], p.dtype)
    if op in ("paired", "grid"):
        w = jnp.stack((w, w), axis=1)

    def values(a, x):
        return fn(x, p, a).reshape(-1, 3 if op == 2 else 1).mean(0)

    check = jax.jit(jax.jacrev(values))
    for count in (1, 3):
        x = jnp.full((count,), 0.25, p.dtype)
        assert "callback" not in str(jax.make_jaxpr(check)(w, x))
        jac = check(w, x)
        observed = jac[:, 0].reshape(len(jac), -1).sum(1)
        np.testing.assert_allclose(
            observed, [-0.03, 0.16, -1.28][: len(jac)], rtol=3e-6
        )


@pytest.mark.parametrize("op", ["curve", 2, "paired", "grid"])
def test_extreme_control_direction(device_only, op):
    fn = _eval_along_u(op, np.repeat([0.0, 1.0], 2))
    x = jnp.array([0.5], jnp.float32)

    @jax.jit
    def check(p, w, dw):
        def value(a):
            return fn(x, p, a).flatten()

        return jax.jvp(value, (w,), (dw,))[1], jax.jacrev(value)(w)

    for points, scale, direction, target in (
        ([-5e37, 5e37], 2.0**100, [-1, 1], 5e37 / 2.0**100),
        ([4e-38, 8e-38], 2e-38, [0, 1], 0.5),
    ):
        p = jnp.array(points, x.dtype)[:, None]
        w = jnp.full((2,), scale, x.dtype)
        dw = jnp.array(direction, x.dtype)
        if op in ("paired", "grid"):
            w, dw = (jnp.stack((a, a), axis=1) for a in (w, dw))
        assert "callback" not in str(jax.make_jaxpr(check)(p, w, dw))
        tangent, jac = check(p, w, dw)
        reverse = (np.asarray(jac, float) * np.asarray(dw)).reshape(len(jac), -1).sum(1)
        for actual in (tangent, reverse):
            np.testing.assert_allclose(
                actual, [target, 0, -8 * target][: len(actual)], rtol=3e-6
            )


@pytest.mark.parametrize("op", ["curve", 2, "paired", "grid"])
def test_independent_channels(device_only, op):
    fn = _eval_along_u(op, np.repeat([0.0, 1.0], 2))

    def value(x, p, w):
        if op in ("paired", "grid"):
            w = jnp.stack((w, w), 1)
        return fn(x, p, w).reshape(-1, 2)[0]

    @jax.jit
    def check(x, p, seed, dp):
        w = jnp.ones(2, x.dtype)
        y, pull = jax.vjp(value, x, p, w)
        dy = jax.jvp(lambda a: value(x, a, w), (p,), (dp,))[1]
        dw = jax.jacfwd(lambda a: value(x, p, a))(w)
        dx = jax.jvp(lambda t: value(t, p, w), (x,), (jnp.ones_like(x),))[1]
        return y, pull(seed), dy, dw, dx

    x = jnp.array([0.5], jnp.float32)
    mixed = jnp.array([[1e38, 0], [1e38, 0.01]], x.dtype)
    unit = jnp.array([[0, 0], [0, 1]], x.dtype)
    seed = jnp.array([0, 1], x.dtype)
    assert "callback" not in str(jax.make_jaxpr(check)(x, mixed, seed, unit))
    y, (du, _, dw), _, jac, dx = check(x, mixed, seed, unit)
    np.testing.assert_allclose([y[1], du[0], dx[1]], [0.005, 0.01, 0.01], rtol=2e-6)
    for weights in (dw, jac[1]):
        np.testing.assert_allclose(weights, [-0.0025, 0.0025], rtol=2e-6)
    y = check(x / 2, mixed.at[1, 1].set(1), seed, unit)[0]
    np.testing.assert_allclose(y[1], 0.25, rtol=2e-6)
    _, (du, dp, dw), dy, _, _ = check(x, unit, mixed[1], mixed)
    np.testing.assert_allclose(du, 0.01, rtol=2e-6)
    np.testing.assert_allclose(dp[:, 1], 0.005, rtol=2e-6)
    np.testing.assert_allclose(dw, [-0.0025, 0.0025], rtol=2e-6)
    np.testing.assert_allclose(dy[1], 0.005, rtol=2e-6)


@pytest.mark.parametrize("op", ["curve", 2, "paired", "grid"])
@pytest.mark.parametrize(
    "points,u,direction,target",
    [
        ([0.01, 1e38], 0.0, 1.0, 1e38),
        ([0.01, 1e38, 0.02], 0.5, 1.0, 0.01),
        ([-0.125, 0.125], 0.5, 2e38, 5e37),
        ([0, 1e-30], 0.5, 3e38, 3e8),
    ],
)
def test_parameter_scale(device_only, op, points, u, direction, target):
    n = len(points)
    fn = _eval_along_u(op, np.repeat([0.0, 1.0], n), n - 1)

    @jax.jit
    def check(x, p, dx):
        w = jnp.ones((n, 2) if op in ("paired", "grid") else n, x.dtype)

        def value(t, a):
            return fn(t, p, a).flatten()[0]

        y, dy = jax.jvp(lambda t: value(t, w), (x,), (dx,))
        du = jax.grad(value)(x, w)
        dw = jax.jvp(lambda a: value(x, a), (w,), (w.at[0].set(0),))[1]
        return y, dy, du, dw

    args = (
        jnp.array([u], jnp.float32),
        jnp.array(points, jnp.float32)[:, None],
        jnp.array([direction], jnp.float32),
    )
    assert "callback" not in str(jax.make_jaxpr(check)(*args))
    y, dy, du, dw = check(*args)
    if u == 0:
        np.testing.assert_allclose(y, 0.01, rtol=2e-6)
        np.testing.assert_array_equal(dw, 0)
    np.testing.assert_allclose(dy, target, rtol=2e-6)
    np.testing.assert_allclose(du, target / direction, rtol=2e-6)


@pytest.mark.parametrize("op", ["curve", 2, "paired", "grid"])
@pytest.mark.parametrize("h", [1, 2, 256])
def test_scaled_value_and_pull(device_only, op, h):
    fn = _eval_along_u(op, np.repeat([0.0, float(h)], 2))

    def value(x, p, w):
        if op in ("paired", "grid"):
            w = jnp.stack((w, w), 1)
        return fn(x, p, w).flatten()[0]

    @jax.jit
    def check(x, p, w, g):
        y, pull = jax.vjp(value, x, p, w)
        dx = jax.jvp(lambda t: value(t, p, w), (x,), (jnp.ones_like(x),))[1]
        dp = jax.jvp(lambda a: value(x, a, w), (p,), (p,))[1]
        return y, dx, dp, pull(g)

    cases = {
        1: [
            (0.5, [4e-38, 8e-38], 2e-38, 1),
            (0.5, [2e-38, 4e-38], 2e-38, 0.5),
            (0.5, [0, 1e-20], 1e-38, 1e-20),
            (0.5, [0, 1e20], 1e38, 1e20),
        ],
        2: [(t, [-2e38, 2e38], 1, 1) for t in (0.0, 0.25)],
        256: [
            (0.5, [-2e38, 2e38], 1, 1),
            (0.5, [2e-38, 4e-38], 1, 1),
            (0.5, [0, 1e20], 1e20, 1e20),
        ],
    }
    direct = jax.jit(value)
    for t, points, weight, seed in cases[h]:
        args = (
            jnp.array([h * t], jnp.float32),
            jnp.array(points, jnp.float32)[:, None],
            jnp.full((2,), weight, jnp.float32),
            jnp.array(seed, jnp.float32),
        )
        assert "callback" not in str(jax.make_jaxpr(check)(*args))
        y, dx, dp, (du, _, dw) = check(*args)
        target = (1 - t) * points[0] + t * points[1]
        slope = (points[1] - points[0]) / h
        np.testing.assert_allclose([direct(*args[:3]), y, dp], target, rtol=3e-6)
        if abs(slope) >= np.finfo(np.float32).tiny:
            np.testing.assert_allclose(dx, slope, rtol=3e-6)
        if (
            float(np.finfo(np.float32).tiny)
            <= abs(slope * seed)
            <= float(np.finfo(np.float32).max)
        ):
            np.testing.assert_allclose(du, slope * seed, rtol=3e-6)
        magnitude = seed * t * (1 - t) * (points[1] - points[0]) / weight
        if magnitude == 0 or abs(magnitude) >= np.finfo(np.float32).tiny:
            np.testing.assert_allclose(dw, [-magnitude, magnitude], rtol=3e-6)


@pytest.mark.parametrize("op", ["paired", "grid"])
def test_scaled_surface_weight_pull(device_only, op):
    knots = np.repeat([0.0, 1.0], 2)
    fn = rtj.eval_surface_grid if op == "grid" else rtj.eval_surface

    @jax.jit
    def check(x, p, w, seed):
        def value(a):
            return fn(x, x, p, knots, knots, 1, 1, a).reshape(())

        return jax.vjp(value, w)[1](seed)[0]

    for t, points, weight, seed, target in [
        (
            0.25,
            [[4e-38] * 2, [8e-38] * 2],
            2e-38,
            1,
            [[-0.28125, -0.09375], [0.28125, 0.09375]],
        ),
        (0.5, [[2e-38] * 2, [4e-38] * 2], 2e-38, 1, [[-0.125] * 2, [0.125] * 2]),
        (1e-20, [[0, 0], [0, 1e38]], 1, 1e-20, [[-1e-22, -1e-42], [-1e-42, 1e-22]]),
    ]:
        args = (
            jnp.array([t], jnp.float32),
            jnp.array(points, jnp.float32)[..., None],
            jnp.full((2, 2), weight, jnp.float32),
            jnp.array(seed, jnp.float32),
        )
        assert "callback" not in str(jax.make_jaxpr(check)(*args))
        np.testing.assert_allclose(check(*args), target, rtol=3e-6, atol=2**-149)


@pytest.mark.parametrize(
    "op", ["curve", "ders", "paired_u", "paired_v", "grid_u", "grid_v"]
)
@pytest.mark.parametrize("h", [1 / 256, 1.0])
def test_dominant_mass_derivatives(device_only, op, h):
    knots = np.repeat([0.0, h], 2)
    mid = jnp.array([h / 2], jnp.float32)

    def value(x, p, w):
        if op == "curve":
            return rtj.eval_curve(x, p, knots, 1, w).reshape(())
        if op == "ders":
            return rtj.eval_curve_ders(x, p, knots, 1, 1, w)[0, 1, 0]
        fn = rtj.eval_surface_grid if op.startswith("grid") else rtj.eval_surface
        axis = 1 if op.endswith("_u") else 0
        u, v = (x, mid) if axis else (mid, x)
        patch = jnp.stack((p, p), axis)
        weights = jnp.stack((w, w), axis)
        return fn(u, v, patch, knots, knots, 1, 1, weights).reshape(())

    @jax.jit
    def check(x, p, w):
        y, (dx, dw) = jax.value_and_grad(value, (0, 2))(x, p, w)
        tx = jax.jvp(lambda t: value(t, p, w), (x,), (jnp.ones_like(x),))[1]
        tw = jax.jvp(lambda a: value(x, p, a), (w,), (w.at[0].set(0),))[1]
        return y, dx[0], tx, w[1] * dw[1], tw

    cases = [(65537, 2**-12, 2**16)] if h < 1 else [(1e6, 1e-4, 1e5), (2, 1, 1e6)]
    for end, a, b in cases:
        args = mid, jnp.array([[1], [end]], jnp.float32), jnp.array([a, b], jnp.float32)
        assert "callback" not in str(jax.make_jaxpr(check)(*args))
        slope = 4 * (end - 1) * a * b / (h * (a + b) ** 2)
        y, dx, dw = (a + b * end) / (a + b), slope, h * slope / 4
        if op == "ders":
            dw = slope * (a - b) / (a + b)
            y, dx = slope, 4 * dw / h
        expected = np.array([y, dx, dx, dw, dw], np.float32)
        np.testing.assert_allclose(check(*args), expected, rtol=0 if h < 1 else 3e-6)


def test_curve_active_origin(device_only):
    knots = np.repeat([0.0, 1.0], 3)

    @jax.jit
    def check(x, p, w):
        def value(t):
            return rtj.eval_curve(t, p, knots, 2, w).reshape(())

        def slope(a):
            return rtj.eval_curve_ders(x, p, knots, 2, 1, a)[0, 1, 0]

        dx = jax.jvp(value, (x,), (jnp.ones_like(x),))[1]
        dw = jax.jvp(slope, (w,), (jnp.array([0, 1, 0], w.dtype),))[1]
        return dx, jax.grad(value)(x)[0], slope(w), dw, jax.grad(slope)(w)[1]

    for a, b, base, step in [
        (2, 5, 1e6, 0.0625),
        (1, 2, 1e6, 0.125),
        (1, 6, 1e6, 0.0625),
        (7, 7, 1e6, 0.125),
        (5, 5, 1e5, 0.015625),
        (5, 5, 1e6, 0.125),
    ]:
        for d in (0, step):
            args = (
                jnp.array([0.5], jnp.float32),
                jnp.array([[base], [base], [base + d]], jnp.float32),
                jnp.array([a, b, a], jnp.float32),
            )
            assert "callback" not in str(jax.make_jaxpr(check)(*args))
            dx = 2 * a * d / (a + b)
            dw = -dx / (a + b)
            np.testing.assert_allclose(check(*args), [dx, dx, dx, dw, dw], rtol=3e-6)


@pytest.mark.parametrize("fn", [rtj.eval_surface, rtj.eval_surface_grid])
@pytest.mark.parametrize("transpose", [False, True])
def test_surface_active_origin(device_only, fn, transpose):
    k = np.repeat([0.0, 1.0], 3)

    @jax.jit
    def check(x, y, p, w):
        degree = w.shape[1] - 1
        knots = np.repeat([0.0, 1.0], degree + 1)

        def value(t):
            if transpose:
                return fn(y, t, p.T[..., None], knots, k, degree, 2, w.T).reshape(())
            return fn(t, y, p[..., None], k, knots, 2, degree, w).reshape(())

        return jax.jvp(value, (x,), (jnp.ones_like(x),))[1], jax.grad(value)(x)[0]

    def verify(p, w, target, y=0.5):
        args = tuple(jnp.asarray(t, jnp.float32) for t in ([0.5], [y], p, w))
        assert "callback" not in str(jax.make_jaxpr(check)(*args))
        np.testing.assert_allclose(check(*args), target, rtol=3e-6, atol=0)

    for a, b in [(2, 5), (1, 6), (1, 2)]:
        for d in (0, 0.0625, 0.125):
            p = [[1e6] * 2, [1e6] * 2, [1e6 + d] * 2]
            verify(p, [[a, a], [b, b], [a, a]], 2 * a * d / (a + b))

    for mid in (1e4, 1e6):
        verify([[0.01, 1], [mid, 1], [0.02, 1]], [[1, 1], [1, 1], [1, 2]], 0.01, 0)
        for w, within, mass in [
            ([[2, 1, 5], [2, 2, 1], [2, 3, 1]], 0.0025, -0.005),
            ([[1, 1, 3], [1, 1, 1], [1, 2, 1]], 0.002, -0.004),
        ]:
            verify([[0.01, 1, 1], [mid, 1, 1], [0.02, 1, 1]], w, within)
            verify([[mid, 0.01, 0.02]] * 3, w, mass)


def test_surface_proportional_lines_rounded_products():
    from rtgeomdl.jax._dynamic_surface import _proportional_lines

    eps = np.finfo(np.float32).eps
    lines = jnp.asarray(
        [[1, 1 + eps, 1], [1 + eps, 1 + 2 * eps, 1 + eps], [2, 2 + 2 * eps, 2]],
        jnp.float32,
    )
    assert lines[0, 1] * lines[1, 0] == lines[1, 1] * lines[0, 0]
    result = jax.jit(_proportional_lines)(lines, lines[:1])
    np.testing.assert_array_equal(result, [True, False, True])


@pytest.mark.parametrize("fn", [rtj.eval_surface, rtj.eval_surface_grid])
@pytest.mark.parametrize("transpose", [False, True])
def test_surface_extrusion_stationary_row(device_only, fn, transpose):
    k = np.repeat([0.0, 1.0], 3)

    @jax.jit
    def check(x, y, p, w):
        def value(t):
            if transpose:
                return fn(y, t, p.swapaxes(0, 1), k, k, 2, 2, w.T)[..., 2].sum()
            return fn(t, y, p, k, k, 2, 2, w)[..., 2].sum()

        return jax.jvp(value, (x,), (jnp.ones_like(x),))[1], jax.grad(value)(x)[0]

    def verify(x, y, p, w, target):
        args = tuple(jnp.asarray(t, jnp.float32) for t in ([x], [y], p, w))
        assert "callback" not in str(jax.make_jaxpr(check)(*args))
        np.testing.assert_allclose(check(*args), target, rtol=3e-6, atol=0)

    i, j = np.indices((3, 3))
    for e in (0.0, -(2**-12), -0.01):
        p = np.stack((100 * i, 100 * j, np.array([0, 1024, e])[i]), axis=-1)
        for odd in (1, 297, 1535, 2045):
            verify(0.25, odd / 2048, p, 3**i, 4 * e / 3)

    p = np.stack((100 * i, 100 * j, (i == 2) & (j == 0)), axis=-1)
    verify(0.5, 0.5, p, [[1, 1, 1], [1, 3, 1], [1, 1, 1]], 1 / 6)


@pytest.mark.parametrize("fn", [rtj.eval_surface, rtj.eval_surface_grid])
@pytest.mark.parametrize("transpose", [False, True])
def test_surface_cross_product_motion(device_only, fn, transpose):
    @partial(jax.jit, static_argnums=4)
    def check(x, y, p, w, interior):
        pu = w.shape[0] - 1
        pv = 2 if interior else w.shape[1] - 1
        ku = np.repeat([0.0, 1.0], pu + 1)
        kv = np.repeat([0.0, 1.0], pv + 1)
        if interior:
            kv = np.insert(kv, 3, 0.5)

        def value(t):
            if transpose:
                return fn(y, t, p.T[..., None], kv, ku, pv, pu, w.T).reshape(())
            return fn(t, y, p[..., None], ku, kv, pu, pv, w).reshape(())

        return jax.jvp(value, (x,), (jnp.ones_like(x),))[1], jax.grad(value)(x)[0]

    def verify(p, w, target, x=0.5, *, interior=False):
        args = tuple(jnp.asarray(t, jnp.float32) for t in ([x], [0.5], p, w))
        trace = jax.make_jaxpr(check, static_argnums=4)(*args, interior)
        assert "callback" not in str(trace)
        np.testing.assert_allclose(check(*args, interior), target, rtol=3e-6, atol=0)

    for a, b, p, target in [
        (2**-12, 2**16, [[1, 1], [65537, 1]], 2**-9),
        (1e-4, 1e5, [[1, 2], [1e6, 3]], 0.007999988),
        (1e-6, 1e6, [[1, 2], [1e6, 3]], 7.999988e-6),
    ]:
        w = [[a, a], [b, a]]
        verify(p, w, target)
        verify(p[::-1], w[::-1], -target)

    for mid in (1e4, 1e6):
        for w, target in [
            ([[2, 1, 5], [2, 2, 1], [2, 3, 1]], 0.0025),
            ([[1, 1, 3], [1, 1, 1], [1, 2, 1]], 0.002),
        ]:
            for row in ([1, mid, 1], [1, 1, mid]):
                verify([[0.01, 1, 1], row, [0.02, 1, 1]], w, target)
        verify(
            [[0.01, 1, 1], [mid, 1, 1], [0.02, 1, 1]],
            [[1] * 3, [3] * 3, [9] * 3],
            0.01 / 3,
            0.25,
        )

    for w, target in [
        ([[1, 1, 2], [1, 1, 2], [2, 1, 6]], 0.00256),
        ([[1, 1, 2], [1, 1, 2], [3, 1, 10]], 0.032 / 9),
        ([[1, 1, 3], [2, 4, 2], [3, 7, 1]], -0.01 / 3),
        ([[1, 1, 2], [2, 6, 2], [3, 7, 2]], -0.01 / 7),
        ([[1, 1, 3], [3, 8, 3], [5, 13, 3]], -0.04 / 21),
    ]:
        verify([[1e6, 0.01, 0.02]] * 3, w, target)
    verify(
        [[0, 1e6, 0, 1e6]] * 3, [[1, 1, 2, 1]] * 2 + [[1, 2, 4, 1]], 0, interior=True
    )

    w = [[1, 10, 3, 9], [3, 10, 4, 4]]
    verify([[0.01, 1e6, 0.02, 0.03]] * 2, w, -0.0014285713966)
    verify([[0.01, 1e6, 0.03, 0.04]] * 4, np.repeat(w, 2, axis=0), -0.0027551019792)
    for mid in (1e4, 1e6):
        verify(
            [[0.01, mid, 0.03, 0.04]] * 3,
            [[7, 7, 5, 9], [1, 7, 2, 4], [3, 6, 8, 1]],
            -5.4869683273e-5,
        )
    for w, target in [
        ([[4, 2, 8, 8], [7, 8, 8, 7], [5, 1, 6, 3]], -0.001887179445),
        ([[5, 1, 1, 5], [6, 3, 7, 4], [1, 5, 2, 1]], -0.00154226393),
        ([[9, 8, 3, 5], [6, 2, 7, 1], [3, 8, 3, 9], [8, 3, 9, 8]], 0.00428571419),
    ]:
        verify([[0.01, 0.02, 1e6, 0.04]] * len(w), w, target)

    p = [[0.01, 1, 1], [1, 1e6, 1], [0.02, 1, 1]]
    for shift, target in [
        (22, -0.5339414721),
        (20, -2.1432658881),
        (16, -34.329754202),
    ]:
        verify(p, [[2, 1, 5], [2, 2, 1], [2, 3, 1]], target, 0.5 + 2**-shift)
    verify(p, [[2, 1, 5], [2, 2, 1], [2 + 1e-6, 3, 1]], -0.027302393087)


def test_quadratic_weight_residual(device_only):
    fn = _eval_along_u(2, np.repeat([0.0, 1.0], 3), 2)

    @jax.jit
    def check(x, p, w, direction):
        def slope(a):
            return fn(x, p, a)[0, 1, 0]

        return jax.jvp(slope, (w,), (direction,))[1], jax.grad(slope)(w)[1]

    for mid in (1e3, 1e4, 1e6, 1e8, 1e38):
        for weight in (*range(1, 11), 1e8):
            args = (
                jnp.array([0.5], jnp.float32),
                jnp.array([[0.01], [mid], [0.02]], jnp.float32),
                jnp.full(3, weight, jnp.float32),
                jnp.array([0, 1, 0], jnp.float32),
            )
            assert "callback" not in str(jax.make_jaxpr(check)(*args))
            np.testing.assert_allclose(check(*args), -0.005 / weight, rtol=3e-6)

    x = jnp.array([0.5], jnp.float32)
    p = jnp.array([[0.01], [1e6], [0.02]], jnp.float32)
    direction = jnp.array([0, 1, 0], jnp.float32)
    for a in range(1, 11):
        for b in range(1, 11):
            w = jnp.array([a, b, a], jnp.float32)
            expected = -0.02 * a / (a + b) ** 2
            np.testing.assert_allclose(check(x, p, w, direction), expected, rtol=3e-6)


def test_curve_weight_row_support(device_only):
    fn = _eval_along_u(2, np.repeat([0.0, 1.0], 3), 2)

    @jax.jit
    def check(x, p, w):
        def slope(a):
            return fn(x, p, a)[0, 1, 0]

        return jax.jacfwd(slope)(w), jax.grad(slope)(w)

    for d, end in [(0.01, 1e38), (1e-4, 1e38), (1e-8, 1e38), (1e-30, 1e10)]:
        args = (
            jnp.zeros(1, jnp.float32),
            jnp.array([[0], [d], [end]], jnp.float32),
            jnp.ones(3, jnp.float32),
        )
        assert "callback" not in str(jax.make_jaxpr(check)(*args))
        for grad in check(*args):
            np.testing.assert_allclose(grad, [-2 * d, 2 * d, 0], rtol=3e-6)


@pytest.mark.parametrize("order", [1, 2])
def test_curve_large_derivative_row(device_only, order):
    knots = np.repeat([0.0, 1.0], 2)

    @jax.jit
    def check(x, p, w):
        def value(t):
            return rtj.eval_curve_ders(t, p, knots, 1, order, w)[0, order - 1, 0]

        y = rtj.eval_curve_ders(x, p, knots, 1, order, w)[0, order, 0]
        dx = jax.jvp(value, (x,), (jnp.ones_like(x),))[1]
        return y, dx, jax.grad(value)(x)[0]

    cases = [(2e-38, 1e-35, 500), (1e-32, 1e-30, 100)]
    for weight, end, target in cases if order == 1 else [(1e-17, 1e-30, -20000)]:
        args = (
            jnp.zeros(1, jnp.float32),
            jnp.array([[0], [end]], jnp.float32),
            jnp.array([weight, 1], jnp.float32),
        )
        assert "callback" not in str(jax.make_jaxpr(check)(*args))
        np.testing.assert_allclose(check(*args), target, rtol=3e-6)


@pytest.mark.parametrize("fn", [rtj.eval_surface, rtj.eval_surface_grid])
def test_surface_corner_control_seed(device_only, fn):
    knots = np.repeat([0.0, 1.0], 2)

    @jax.jit
    def check(x, p, w, g):
        def value(a):
            return fn(x, x, a, knots, knots, 1, 1, w).reshape(())

        return jax.vjp(value, p)[1](g)[0][1, 1, 0]

    for seed in (1e38, 1e20):
        args = (
            jnp.array([1e-20], jnp.float32),
            jnp.ones((2, 2, 1), jnp.float32),
            jnp.ones((2, 2), jnp.float32),
            jnp.array(seed, jnp.float32),
        )
        assert "callback" not in str(jax.make_jaxpr(check)(*args))
        np.testing.assert_allclose(check(*args), seed * 1e-40, rtol=3e-6)


@pytest.mark.parametrize("fn", [rtj.eval_surface, rtj.eval_surface_grid])
@pytest.mark.parametrize("h", [1, 1 / 256])
def test_surface_line_scale(device_only, fn, h):
    knots = np.repeat([0.0, h], 2)

    @jax.jit
    def check(x, p, w, direction):
        def value(t):
            return fn(t[:1], t[1:], p, knots, knots, 1, 1, w).reshape(())

        dx = jax.jvp(value, (x,), (direction,))[1]
        return dx, jax.grad(value)(x)

    for d in (0.01, 1):
        p = jnp.array([[1e38, 1e38], [0, d]], jnp.float32)
        weight = 1 if h == 1 else 2
        w = jnp.array([[1, 1], [weight, weight]], jnp.float32)
        for axis in (0, 1):
            args = (
                jnp.full(2, h / 2, jnp.float32),
                (p if axis else p.T)[..., None],
                w if axis else w.T,
                jnp.eye(2, dtype=jnp.float32)[axis],
            )
            assert "callback" not in str(jax.make_jaxpr(check)(*args))
            dx, grad = check(*args)
            target = weight * d / ((1 + weight) * h)
            np.testing.assert_allclose([dx, grad[axis]], target, rtol=3e-6)


@pytest.mark.parametrize("fn", [rtj.eval_surface, rtj.eval_surface_grid])
def test_surface_small_denominator(device_only, fn):
    knots = np.repeat([0.0, 1.0], 2)

    @jax.jit
    def check(x, y, p, w):
        def value(a):
            return fn(x, y, p, knots, knots, 1, 1, a).reshape(())

        return jax.value_and_grad(value)(w)

    for u, v, weight, target, grad in [
        (1e-20, 1e-20, 1e-8, 2e-12, -2e-4),
        (1e-20, 1e-20, 2e-38, 1, -5e19),
        (0, 1e-25, 1e-30, 1e-25, -1e5),
    ]:
        args = (
            jnp.array([u], jnp.float32),
            jnp.array([v], jnp.float32),
            jnp.array([[0, 1], [1, 2] if u else [0, 1]], jnp.float32)[..., None],
            jnp.array([[weight, 1 if u else weight], [1, 1]], jnp.float32),
        )
        assert "callback" not in str(jax.make_jaxpr(check)(*args))
        y, dw = check(*args)
        np.testing.assert_allclose(y, target, rtol=3e-6)
        np.testing.assert_allclose(dw[0, 0], grad, rtol=3e-6)
        if not u:
            np.testing.assert_allclose(dw, [[grad, -grad], [0, 0]], rtol=3e-6)


if __name__ == "__main__":
    _cuda_probe()


@pytest.mark.parametrize("rational", [False, True])
def test_resident_curve_references(rational):
    from scipy.interpolate import BSpline

    rng = np.random.default_rng(402)
    k = jnp.array([[0.0] * 4 + [t, t, 0.75] + [1.0] * 4 for t in (0.25, 0.375)])
    x = jnp.array(
        [[[0.0, 0.125, 0.25, 0.375, 0.75, 1.0]], [[0.01, 0.18, 0.47, 0.56, 0.81, 0.99]]]
    )
    p = jnp.asarray(rng.uniform(-1, 1, (2, 7, 2)))
    w = jnp.asarray(rng.uniform(0.75, 1.25, (2, 1, 7))) if rational else None
    plan = rtj.prepare_curve_knots(k, 3, dtype=x.dtype)
    jets = jax.jit(lambda u, knots: rtj.eval_curve_ders(u, p, knots, 3, 3, w))
    actual = jets(x, k)
    assert actual.shape == (2, 2, 6, 4, 2)
    eps = np.finfo(x.dtype).eps
    np.testing.assert_allclose(jets(x, plan), actual, rtol=64 * eps, atol=128 * eps)
    np.testing.assert_allclose(
        rtj.eval_curve(x, p, plan, 3, w),
        actual[..., 0, :],
        atol=16 * eps,
        rtol=16 * eps,
    )
    basis = rtj.bspline_basis(x, k, 3, order=3, format="dense")
    for b, m in np.ndindex(2, 2):
        knots = np.asarray(k[m], float)
        samples = np.asarray(x[b, 0], float)
        weights = np.asarray(w[b, 0], float) if rational else None
        curve = rt.NurbsCurve(3, np.asarray(p[m], float), knots, weights)
        reference = curve.eval_ders_batch(samples, 3)
        spline = BSpline(knots, np.eye(7), 3)
        for j in range(4):
            atol = 32 * eps * 12**j
            np.testing.assert_allclose(
                actual[b, m, :, j], reference[:, j], atol=atol, rtol=64 * eps
            )
            row = basis[b, m, :, j]
            np.testing.assert_allclose(
                row, spline(samples, nu=j), atol=atol, rtol=32 * eps
            )
            np.testing.assert_allclose(row.sum(-1), float(j == 0), atol=atol)


def test_resident_curve_linear_and_cancellation():
    x = jnp.array([0.125, 0.5, 0.75])
    plan = rtj.prepare_curve_knots([0, 0, 1, 1], 1, dtype=x.dtype)
    p = jnp.array([[2.0], [5.0]])
    w = jnp.array([1.0, 2.0])
    expected = jnp.stack(
        (
            (2 + 8 * x) / (1 + x),
            6 / (1 + x) ** 2,
            -12 / (1 + x) ** 3,
            36 / (1 + x) ** 4,
        ),
        -1,
    )
    y = jax.jit(lambda u: rtj.eval_curve_ders(u, p, plan, 1, 3, w * 2.0**40))(x)
    np.testing.assert_allclose(y[..., 0], expected, rtol=32 * np.finfo(x.dtype).eps)
    k = jnp.repeat(jnp.array([0.0, 1.0]), 3)

    @jax.jit
    def check(x, p, w):
        def jets(u, weights):
            return rtj.eval_curve_ders(u, p, k, 2, 1, weights)[0, 0, :, 0]

        dx = jax.grad(lambda u: jets(u, w)[0])(x)
        dw = jax.grad(lambda a: jets(x, a)[1])(w)
        return jets(x, w)[1], dx[0, 0], dw[1]

    result = check(jnp.array([[0.5]]), jnp.array([[0.01], [1e18], [0.02]]), jnp.ones(3))
    np.testing.assert_allclose(
        result, [0.01, 0.01, -0.005], rtol=16 * np.finfo(x.dtype).eps
    )


def test_resident_basis_ties_and_degree_zero():
    mid = jnp.array(0.5)
    x = jnp.array([jnp.nextafter(mid, 0.0), mid, jnp.nextafter(mid, 1.0), 1.0])
    k = jnp.array([0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 2.0])
    plan = rtj.prepare_curve_knots(k, 1, dtype=x.dtype)
    assert plan.last.dtype == jnp.int32 and plan.last == 3
    spans, rows = jax.jit(lambda u: rtj.bspline_basis(u, plan, 1, order=2))(x)
    np.testing.assert_array_equal(spans, [1, 3, 3, 3])
    np.testing.assert_array_equal(rows[:, 1], [[-2, 2]] * 4)
    np.testing.assert_array_equal(rows[:, 2], 0.0)
    np.testing.assert_array_equal(rows[-1, 0], [0, 1])
    dense = rtj.bspline_basis(x, [0, 0.5, 1], 0, format="dense", order=1)
    np.testing.assert_array_equal(dense[:, 0], [[1, 0], [0, 1], [0, 1], [0, 1]])
    np.testing.assert_array_equal(dense[:, 1], 0.0)
    np.testing.assert_array_equal(
        jax.jacfwd(lambda t: rtj.bspline_basis(t, plan, 1, order=2)[1][:, 2])(x), 0.0
    )


def test_resident_bank_layout_and_mixed_ad():
    x = jnp.array([[0.12, 0.31], [0.52, 0.84]])
    p = jnp.array([[[0.4], [0.5], [-0.2], [0.7]], [[0.3], [-0.4], [0.8], [0.2]]])
    w = jnp.array([0.8, 0.9, 1.0, 1.1])
    k = jnp.array([[0.0, 0.0, 0.0, t, 1.0, 1.0, 1.0] for t in (0.25, 0.625)])
    plan = rtj.prepare_curve_knots(k, 2, dtype=x.dtype)
    bank = rtj.make_curve_bank_fn(plan, 2)
    y = jax.jit(bank)(x, p, w)
    assert y.shape == (2, 2, 1)
    eps = np.finfo(x.dtype).eps
    np.testing.assert_allclose(
        jax.vmap(bank, (0, None, None))(x, p, w), y, atol=8 * eps
    )
    external = jnp.stack((p, p + 1))
    jets = rtj.eval_curve_bank(x, external, k, 2, w, order=0)
    assert jets.shape == (2, 2, 1, 1)
    np.testing.assert_allclose(
        jets[..., 0, :], y + jnp.arange(2)[:, None, None], atol=8 * eps
    )
    dense = rtj.bspline_basis(x, k, 2, layout="bank", format="dense")
    span, local = rtj.bspline_basis(x, plan, 2, layout="bank")
    columns = span[..., None] + jnp.arange(-2, 1)
    np.testing.assert_allclose(
        local, jnp.take_along_axis(dense, columns, -1), atol=8 * eps
    )
    np.testing.assert_allclose(
        rtj.eval_curve_bank(x, p, k, 2), (dense[..., None] * p).sum(-2), atol=8 * eps
    )

    def loss(*args):
        return jnp.sum(bank(*args) ** 2)

    args = (x, p, w)
    direction = tuple(jnp.cos(a) / 4 for a in args)
    grad = jax.grad(loss, (0, 1, 2))

    def derivatives(*args):
        return jax.jvp(loss, args, direction)[1], jax.jvp(grad, args, direction)[1]

    for fn in (
        bank,
        grad,
        derivatives,
        lambda u, p, w: rtj.eval_curve_ders(u, p, k, 2, 2, w),
        lambda u, p, w: rtj.bspline_basis(u, k, 2, layout="bank", format="dense"),
    ):
        graph = jax.make_jaxpr(jax.jit(fn))(*args).jaxpr
        assert not any("callback" in eq.primitive.name for eq in _equations(graph))
    tangent, hvp = jax.jit(derivatives)(*args)
    h = eps ** (1 / 3)
    plus, minus = [
        tuple(a + step * d for a, d in zip(args, direction, strict=True))
        for step in (h, -h)
    ]
    tol = 48 * h**2
    np.testing.assert_allclose(
        tangent, (loss(*plus) - loss(*minus)) / (2 * h), rtol=tol, atol=tol
    )
    for actual, hi, lo in zip(hvp, grad(*plus), grad(*minus), strict=True):
        np.testing.assert_allclose(actual, (hi - lo) / (2 * h), atol=tol, rtol=tol)
    hessian = jax.jit(jax.hessian(lambda u: loss(u, p, w)))(x).reshape(4, 4)
    np.testing.assert_allclose(hessian, hessian.T, atol=64 * eps)


def test_resident_masks_and_empty_pullbacks():
    x = jnp.array([[0.25, jnp.nan, 1.1]] * 4)
    p = jnp.tile(jnp.array([[1.0], [3.0]]), (4, 1, 1)).at[1, 1, 0].set(jnp.inf)
    w = jnp.ones((4, 2)).at[2, 0].set(0.0)
    k = jnp.tile(jnp.array([0.0, 0.0, 1.0, 1.0]), (4, 1)).at[3, 2].set(jnp.nan)

    @jax.jit
    def check(x, p, w, k):
        y, pull = jax.vjp(lambda a, b, c: rtj.eval_curve(a, b, k, 1, c), x, p, w)
        return y, pull(jnp.ones_like(y))

    y, (dx, dp, dw) = check(x, p, w, k)
    assert y[0, 0, 0] == 1.5 and jnp.isnan(y.ravel()[1:]).all()
    np.testing.assert_array_equal(dx[0], [2, 0, 0])
    np.testing.assert_array_equal(dp[0, :, 0], [0.75, 0.25])
    np.testing.assert_array_equal(dw[0], [-0.375, 0.375])
    for g in (dx, dp, dw):
        np.testing.assert_array_equal(g[1:], 0.0)
    for shape in ((0, 3), (2, 0)):
        y, grads = check(jnp.empty(shape), p[0], w[0], k[0])
        assert y.shape == (*shape, 1)
        for g in grads:
            np.testing.assert_array_equal(g, 0.0)


@pytest.mark.parametrize(
    "mode",
    [
        "none",
        "clamp",
        "tanh",
        "sigmoid",
        "atan",
        "real.arctan",
        "real.rational",
        "nonneg.rational",
    ],
)
def test_resident_maps(mode):
    x = jnp.array([-jnp.inf, -2.0, -1.0, 0.0, 1.0, 2.0, jnp.inf, jnp.nan])

    def mapped(a):
        return rtj.input_map(a, -1.0, 1.0, mode)

    y, grad = jax.jit(
        jax.value_and_grad(lambda a: (mapped(a).sum(), mapped(a)), has_aux=True)
    )(x)
    y = y[1]
    assert jnp.isnan(y[-1])
    a = np.asarray(x[1:6], float)
    if mode == "none":
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(grad, 1.0)
        return
    if mode == "clamp":
        ref, slope = np.clip(a, -1, 1), (np.abs(a) <= 1).astype(float)
    elif mode == "sigmoid":
        ref, slope = np.tanh(a / 2), 0.5 / np.cosh(a / 2) ** 2
    elif mode == "tanh":
        ref, slope = np.tanh(a), 1 / np.cosh(a) ** 2
    elif mode == "real.rational":
        ref, slope = a / np.hypot(1, a), np.hypot(1, a) ** -3
    elif mode == "nonneg.rational":
        assert jnp.isnan(y[:3]).all()
        ref = np.full(5, np.nan)
        slope = np.zeros(5)
        ref[2:] = 1 - 2 / (1 + a[2:])
        slope[2:] = 2 / (1 + a[2:]) ** 2
    else:
        ref, slope = 2 * np.arctan(a) / np.pi, 2 / (np.pi * (1 + a * a))
    if mode != "nonneg.rational":
        assert y[0] == -1.0
    assert y[-2] == 1.0
    np.testing.assert_array_equal(grad[jnp.array([0, 6, 7])], 0.0)
    tol = 8 * np.finfo(x.dtype).eps
    np.testing.assert_allclose(y[1:6], ref, atol=tol, rtol=tol)
    np.testing.assert_allclose(grad[1:6], slope, atol=tol, rtol=tol)


def test_resident_control_transforms():
    k = jnp.array([0.0, 0.0, 0.0, 0.125, 0.625, 1.0, 1.0, 1.0])
    theta = jnp.linspace(-2.0, 2.0, 10).reshape(5, 2)
    plan = rtj.prepare_curve_knots(k, 2, dtype=theta.dtype)

    def transforms(t):
        return (
            rtj.monotone_control_points(t, decreasing=True, min_step=0.1),
            rtj.bounded_control_points(t, -2.0, 1.0),
            rtj.convex_control_points(t, plan, 2),
        )

    (mono, bounded, convex), pull = jax.vjp(jax.jit(transforms), theta)
    assert jnp.all(jnp.diff(mono, axis=0) <= -0.1)
    assert jnp.all((bounded >= -2.0) & (bounded <= 1.0))
    v = 2 * jnp.diff(convex, axis=0) / (k[3:-1] - k[1:-3])[:, None]
    np.testing.assert_allclose(
        jnp.diff(v, axis=0),
        jax.nn.softplus(theta[2:]),
        atol=32 * np.finfo(theta.dtype).eps,
    )
    assert jnp.isfinite(pull((mono, bounded, convex))[0]).all()
    x = jnp.array([[0.25], [-0.5]])
    bank = rtj.make_curve_bank_fn(k, 2, input_map=jax.nn.sigmoid)
    points = convex[None, ...]
    actual = jax.jit(bank)(x, points)
    expected = rtj.eval_curve(jax.nn.sigmoid(x), convex, plan, 2)
    np.testing.assert_allclose(actual, expected, atol=16 * np.finfo(x.dtype).eps)


def test_resident_dominant_rational_slope():
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    h = 2.0 ** (-55 if jax.config.jax_enable_x64 else -26)
    k = jnp.array([0, 0, h, h], dtype)
    u = jnp.array([[h / 2]], dtype)
    p = jnp.array([[0], [1]], dtype)
    w = jnp.array([1, 1 / h], dtype)

    def slope(points, x, weights):
        return rtj.eval_curve_ders(x, points, k, 1, 1, weights)[0, 0, 1, 0]

    value, dp = jax.jit(jax.value_and_grad(slope))(p, u, w)
    expected = 4 / (1 + h) ** 2
    np.testing.assert_allclose(value, expected)
    np.testing.assert_allclose(dp.ravel(), [-expected, expected])
    assert dp.sum() == 0
    mixed = jax.jvp(jax.grad(slope), (p, u, w), (jnp.zeros_like(p), u, w))[1]
    np.testing.assert_allclose(mixed.sum(), 0, atol=1e-6)
    np.testing.assert_allclose(mixed[1, 0], -2 * expected * (1 - h) / (1 + h), rtol=1e-6)


@pytest.mark.parametrize("kind", ["monotone", "bounded", "convex"])
def test_resident_invalid_raw_pullback(kind):
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    k = jnp.array([0.0] * 3 + [1.0] * 3, dtype)
    u = jnp.array([[0.4]], dtype)
    transform = {
        "monotone": rtj.monotone_control_points,
        "bounded": lambda a: rtj.bounded_control_points(a, 0, 1),
        "convex": lambda a: rtj.convex_control_points(a, k, 2),
    }[kind]

    def loss(raw):
        y = rtj.eval_curve_bank(u, transform(raw), k, 2)
        return y[0, 1, 0], y[0, 0, 0]

    evaluate = jax.jit(jax.value_and_grad(loss, has_aux=True))
    raw = jnp.zeros((2, 3, 1), dtype)
    (reference, _), expected = evaluate(raw)
    for index in range(3):
        for bad in (jnp.nan, jnp.inf, -jnp.inf):
            (value, invalid), grad = evaluate(raw.at[0, index, 0].set(bad))
            assert jnp.isnan(invalid)
            np.testing.assert_array_equal(value, reference)
            np.testing.assert_array_equal(grad, expected)
            np.testing.assert_array_equal(grad[0], 0)


@pytest.mark.parametrize("convex", [False, True])
def test_resident_invalid_control_prefix(convex):
    k = jnp.array([0.0] * 3 + [1.0] * 3)
    transform = (lambda a: rtj.convex_control_points(a, k, 2)) if convex else rtj.monotone_control_points
    clean = jnp.zeros((2, 3, 2)).at[0, 0, 0].set(10)
    reference = transform(clean)
    for index in range(3):
        expected = reference.at[0, index:, 0].set(jnp.nan)
        for bad in (jnp.nan, jnp.inf, -jnp.inf):
            y, pull = jax.vjp(transform, clean.at[0, index, 0].set(bad))
            np.testing.assert_array_equal(y, expected)
            downstream = pull(jnp.isnan(y).astype(y.dtype))[0]
            np.testing.assert_array_equal(downstream, 0)
            grad = pull(jnp.isfinite(y).astype(y.dtype))[0]
            assert jnp.isfinite(grad).all()
            np.testing.assert_array_equal(grad[0, index:, 0], 0)


@pytest.mark.parametrize("fn", [rtj.eval_curve, rtj.eval_curve_ders])
@pytest.mark.parametrize("dtype", [jnp.int64, jnp.uint64, jnp.bool_, jnp.complex128])
def test_legacy_native_knots(fn, dtype):
    u = jnp.array([0.25])
    p = jnp.arange(4, dtype=u.dtype)[:, None]
    a = 2**53
    with enable_x64(True):
        k = jnp.array([0, 0, 1, 1], dtype=dtype)
        if dtype in (jnp.int64, jnp.uint64):
            collapsed = jnp.array([0, 0, a, a + 1, 2 * a, 2 * a], dtype=dtype)
    if dtype in (jnp.bool_, jnp.complex128):
        with pytest.raises(TypeError):
            fn(u, p[:2], k, 1)
        return
    with pytest.raises(ValueError, match="spans"):
        fn(jnp.array([a], dtype=u.dtype), p, collapsed, 1)
    expected = fn(u, p[:2], jnp.array([0.0, 0.0, 1.0, 1.0]), 1)
    np.testing.assert_array_equal(fn(u, p[:2], k, 1), expected)


def test_resident_exact_host_knots():
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    a, b = 2**53, 2**63
    mixed = [0, 0, np.float64(a), a + 1, 2 * a, 2 * a]
    for knots in (
        mixed,
        [0, 0, b, b + 1, b + 4096, b + 4096],
        np.asarray(mixed, dtype=object),
        np.asarray(mixed, dtype=np.int64),
        np.asarray(mixed, dtype=np.uint64),
    ):
        with pytest.raises(ValueError):
            rtj.prepare_curve_knots(knots, 1, dtype=dtype)
    for degree, knots in (
        (0, [False, 1]),
        (1, [False, 0, 1, 1]),
        (1, [0, 0, 1j, 1]),
        (1, np.array([0, 0, 1, 1], dtype="datetime64[ns]")),
    ):
        with pytest.raises(TypeError):
            rtj.prepare_curve_knots(knots, degree, dtype=dtype)
    for shape in ((1,), (1, 1)):
        u = jnp.ones(shape, dtype=dtype)
        p = jnp.ones((4, 1), dtype=dtype)
        for fn in (rtj.eval_curve, rtj.eval_curve_ders):
            with pytest.raises(ValueError):
                fn(u, p, mixed, 1)
