"""Paired and grid changing surface parameters and checked device dispatch."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy
from rtgeomdl.jax import eval_surface, eval_surface_grid  # noqa: E402

K = (0.0, 0.0, 1.0, 1.0)


def _ready(y):
    jax.block_until_ready(y)
    jax.effects_barrier()
    return y


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("grid", [False, True])
def test_surface_execution(grid, mapped, monkeypatch):
    calls = []

    def observe(original, kind):
        def wrapper(fn, *args, **kw):
            def record(*xs, **kwargs):
                calls.append(kind)
                return fn(*xs, **kwargs)

            return original(record, *args, **kw)

        return wrapper

    monkeypatch.setattr(jax, "pure_callback", observe(jax.pure_callback, "pure"))
    monkeypatch.setattr(jax.debug, "callback", observe(jax.debug.callback, "debug"))

    def loss(u, v, p, w):
        return (eval_surface_grid if grid else eval_surface)(
            u, v, p, K, K, 1, 1, w
        ).sum()

    uv = jnp.array([[0.25, 0.75], [0.5, 1.0]])
    u, v = (uv, uv[:, ::-1]) if mapped else tuple(uv)
    if grid:
        v = v[..., :1]
    p = jnp.arange(24.0, dtype=u.dtype).reshape(2, 2, 2, 3)
    w = jnp.ones((2, 2, 2))
    joint = jax.value_and_grad(loss, argnums=(0, 1, 2, 3))
    run = jax.jit(jax.vmap(joint) if mapped else joint)
    a = _ready(run(u, v, p, w))
    b = _ready(run(u / 2, v / 4, p + 1, w.at[:, 1].set(2)))
    assert not np.array_equal(a[0], b[0])
    assert calls == []
    _ready(run(u, v, p, w.at[1].set(64)))
    assert calls.count("pure") == (4 if mapped else 2)
    assert calls.count("debug") == (2 if mapped else 1)


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("constant", [False, True])
@pytest.mark.parametrize("grid", [False, True])
def test_signed_surface_seeds(grid, swap, constant):
    q = 2.0 ** (1023 if jax.config.x64_enabled else 127)
    k = [0.0, 0.0, 8.0, 8.0]
    u, v = jnp.array([4.0]), jnp.array([0.0])
    p = jnp.array([1.0, 1.0] if constant else [-2.0, 2.0])
    w = jnp.array([0.0625, 0.0625] if constant else [4.0, 12.0])
    p = jnp.broadcast_to(p[:, None, None], (2, 2, 2))
    w = jnp.broadcast_to(w[:, None], (2, 2))

    def evaluate(u, v, p, w):
        if swap:
            return (eval_surface_grid if grid else eval_surface)(
                v, u, p.swapaxes(0, 1), K, k, 1, 1, w.T
            )
        return (eval_surface_grid if grid else eval_surface)(u, v, p, k, K, 1, 1, w)

    if grid:
        raw = evaluate

        def evaluate(*args):
            return raw(*args)[0]

    y, pull = jax.vjp(evaluate, u, v, p, w)
    np.testing.assert_array_equal(y, [[1.0, 1.0]])
    for sign in (-1, 1):
        seed = jnp.array([[sign * q, 2.0**-60]])
        du, dv, dp, dw = _ready(jax.jit(pull)(seed))
        a = 0.5 if constant else 0.25
        np.testing.assert_array_equal(
            dp[:, 0], np.array([[a], [1 - a]]) * np.asarray(seed)
        )
        np.testing.assert_array_equal(dp[:, 1], 0.0)
        np.testing.assert_array_equal(du, [0.0 if constant else sign * q * 0.375])
        np.testing.assert_array_equal(dv, [0.0])
        np.testing.assert_array_equal(
            dw[:, 0],
            [0.0, 0.0] if constant else [-sign * q * 0.1875, sign * q * 0.0625],
        )
        np.testing.assert_array_equal(dw[:, 1], 0.0)


@pytest.mark.parametrize("weight", [None, 1.0, 16.0])
@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("grid", [False, True])
def test_surface_small_seeds_and_stationary_column(grid, weight, degree):
    h = 2.0**-8
    k = (0.0,) * (degree + 1) + (h,) * (degree + 1)
    w = None if weight is None else jnp.full((degree + 1, 2), weight)
    y = jnp.array([0.0])
    x = jnp.array([h / 2])
    d = 2.0 ** (-50 if jax.config.x64_enabled else -20)
    for sign in (-1, 1):
        values = [0.0, 8.0] if degree == 1 else [0.0, 4096.0, d][::sign]
        p = jnp.broadcast_to(jnp.array(values)[:, None, None], (degree + 1, 2, 1))
        q = sign * float(np.finfo(x.dtype).tiny) if degree == 1 else h / d
        _, pull = jax.vjp(
            lambda u: (eval_surface_grid if grid else eval_surface)(
                u, y, p, k, K, degree, 1, w
            ),
            x,
        )
        (du,) = _ready(jax.jit(pull)(jnp.array([[[q]]] if grid else [[q]])))
        np.testing.assert_array_equal(du, [8 * q / h if degree == 1 else sign])


def test_paired_full_break():
    x = jnp.array([0.0, 0.5, 1.0])
    p = jnp.array([0.0, 1.0, 4.0, 7.0])[:, None] + jnp.arange(3.0)[None, :]
    p = jnp.stack((p, jnp.full_like(p, 1.2)), -1)

    def evaluate(u, v, w):
        return eval_surface(
            u,
            v,
            p,
            (0.0, 0.0, 0.5, 0.5, 1.0, 1.0),
            (0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
            1,
            2,
            w,
        )

    w = jnp.ones((4, 3))
    a, pull = jax.vjp(evaluate, x, x, w)
    np.testing.assert_array_equal(a[:, 0], [0.0, 5.0, 9.0])
    du, dv, _ = pull(jnp.ones_like(a))
    np.testing.assert_array_equal(du, [2.0, 6.0, 6.0])
    np.testing.assert_array_equal(dv, [2.0, 2.0, 2.0])
    _, pull = jax.vjp(evaluate, x, x, w + jnp.arange(12.0).reshape(4, 3))
    for grad in pull(jnp.zeros_like(a).at[:, 1].set(1)):
        np.testing.assert_array_equal(grad, 0.0)


@pytest.mark.parametrize("index", range(4))
@pytest.mark.parametrize("grid", [False, True])
def test_surface_invalid_mapped_lane(grid, index):
    u = jnp.array([[0.25], [0.75]])
    args = [u, u, jnp.ones((2, 2, 2, 1)), jnp.ones((2, 2, 2))]
    args[index] = args[index].at[1].set([2.0, -1.0, jnp.nan, 0.0][index])

    def discard(x, y, p, w):
        (eval_surface_grid if grid else eval_surface)(x, y, p, K, K, 1, 1, w)
        return x

    with pytest.raises(Exception, match="domain|finite|weight|parameter|NaN"):
        _ready(jax.jit(jax.vmap(discard))(*args))


def test_grid_full_break_rectangular():
    u, v = jnp.array([0.0, 0.5, 1.0]), jnp.array([0.25, 0.75])
    p = jnp.array([0.0, 1.0, 4.0, 7.0])[:, None] + jnp.arange(3.0)[None, :]
    p = jnp.stack((p, jnp.full_like(p, 1.2)), -1)

    def f(x, y, w):
        return eval_surface_grid(
            x,
            y,
            p,
            (0.0, 0.0, 0.5, 0.5, 1.0, 1.0),
            (0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
            1,
            2,
            w,
        )

    w = jnp.ones((4, 3))
    a, pull = jax.vjp(f, u, v, w)
    np.testing.assert_array_equal(a[..., 0], [[0.5, 1.5], [4.5, 5.5], [7.5, 8.5]])
    du, dv, _ = pull(jnp.ones_like(a))
    np.testing.assert_array_equal(du, [4.0, 12.0, 12.0])
    np.testing.assert_array_equal(dv, [6.0, 6.0])
    _, pull = jax.vjp(f, u, v, w + jnp.arange(12.0).reshape(4, 3))
    for grad in pull(jnp.zeros_like(a).at[..., 1].set(1)):
        np.testing.assert_array_equal(grad, 0.0)


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("weight", [None, 1.0, 16.0])
@pytest.mark.parametrize("cross", [False, True])
@pytest.mark.parametrize("grid", [False, True])
def test_directional_differences(swap, weight, cross, grid):
    op = eval_surface_grid if grid else eval_surface
    h = 2.0**-8
    d = 2.0 ** (-50 if jax.config.x64_enabled else -20)
    points = (
        [[4096.0, 4096.0], [0.0, d]]
        if cross
        else [[0.0, 0.0], [4096.0, 4096.0], [d, d]]
    )
    p = jnp.array(points)[..., None]
    w = None if weight is None else jnp.full(p.shape[:2], weight)
    k = [0.0] * len(points) + [h] * len(points)
    linear = [0.0, 0.0, h, h]

    def f(u, v):
        if swap:
            return op(
                v,
                u,
                p.swapaxes(0, 1),
                linear,
                k,
                1,
                len(points) - 1,
                None if w is None else w.T,
            )
        return op(u, v, p, k, linear, len(points) - 1, 1, w)

    x = jnp.array([h / 2])
    y = x
    if grid:
        x = jnp.array([h / 2, h / 4])
        y = jnp.array([h / 2, h / 4, h])
    out, pull = jax.vjp(f, x, y)
    run = jax.jit(pull)
    for sign in (-1, 1):
        q = sign * (2 if cross else 1) * h / d
        du, dv = _ready(run(jnp.zeros_like(out).at[(0,) * out.ndim].set(q)))
        if grid:
            np.testing.assert_array_equal(du[1:], 0.0)
            np.testing.assert_array_equal(dv[1:], 0.0)
            du, dv = du[:1], dv[:1]
        np.testing.assert_array_equal(dv, [sign if cross else 0.0])
        np.testing.assert_array_equal(
            du, np.array([q * (d / 2 - 4096.0) / h if cross else sign], dtype=x.dtype)
        )


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("grid", [False, True])
def test_minimum_normal_weight_pullback(swap, grid):
    op = eval_surface_grid if grid else eval_surface
    h = 2.0**-8
    k = [0.0, 0.0, h, h]
    p = jnp.array([[0.0, 0.0], [0.5, 0.5]])[..., None]
    w = jnp.full((2, 2), 1 / 16)
    u, v = jnp.array([h / 2]), jnp.array([0.0])

    def f(x, y, weights):
        if swap:
            return op(y, x, p.swapaxes(0, 1), k, k, 1, 1, weights.T)
        return op(x, y, p, k, k, 1, 1, weights)

    if grid:
        u = jnp.array([h / 2, h / 4])
        v = jnp.array([0.0, h / 4, h])
    out, pull = jax.vjp(f, u, v, w)
    run = jax.jit(pull)
    for sign in (-1, 1):
        q = sign * float(np.finfo(u.dtype).tiny)
        du, dv, dw = _ready(run(jnp.zeros_like(out).at[(0,) * out.ndim].set(q)))
        if grid:
            np.testing.assert_array_equal(du[1:], 0.0)
            np.testing.assert_array_equal(dv[1:], 0.0)
            du, dv = du[:1], dv[:1]
        np.testing.assert_array_equal(du, [128 * q])
        np.testing.assert_array_equal(dv, [0.0])
        np.testing.assert_array_equal(dw, [[-2 * q, 0.0], [2 * q, 0.0]])


@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("ratio", [1.0, 2.0, 3.0])
def test_separable_mass_slope(grid, swap, ratio):
    h = 2.0**-8
    d = 2.0 ** (-50 if jax.config.x64_enabled else -20)
    k = [0.0, 0.0, h, h]
    p = jnp.array([[4096.0, 4096.0], [0.0, d]])[..., None]
    w = jnp.array([[1.0, ratio], [2.0, 2 * ratio]])
    op = eval_surface_grid if grid else eval_surface

    def f(u, v):
        if swap:
            return op(v, u, p.swapaxes(0, 1), k, k, 1, 1, w.T)
        return op(u, v, p, k, k, 1, 1, w)

    for t in (0.5, 0.625):
        x = jnp.array([t * h, h / 4])
        y = jnp.array([h / 2, h / 4, h] if grid else [h / 2, h / 4])
        out, pull = jax.vjp(f, x, y)
        # Row 1's rational mass times the column derivative at 1/2.
        expected = 2 * t / (1 + t) * 4 * ratio / (1 + ratio) ** 2
        for sign in (-1, 1):
            q = sign * 2 * h / d
            _, dv = _ready(pull(jnp.zeros_like(out).at[(0,) * out.ndim].set(q)))
            np.testing.assert_allclose(
                dv[0], 2 * sign * expected, rtol=8 * np.finfo(x.dtype).eps, atol=0.0
            )
            np.testing.assert_array_equal(dv[1:], 0.0)


@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("swap", [False, True])
def test_relative_mass_controls(grid, swap):
    h = 2.0**-8
    k = [0.0, 0.0, h, h]
    d = 2.0 ** (-50 if jax.config.x64_enabled else -20)
    x = jnp.array([h / 2])
    p = jnp.array([[1.0, 1.0], [3.0, 3.0]])[..., None]
    op = eval_surface_grid if grid else eval_surface
    for w11 in (6.0, 4.0):
        w = jnp.array([[1.0, 3.0], [2.0, w11]])

        def f(u, v):
            if swap:
                return op(v, u, p.swapaxes(0, 1), k, k, 1, 1, w.T)
            return op(u, v, p, k, k, 1, 1, w)

        out, pull = jax.vjp(f, x, x)
        for sign in (-1, 1):
            q = sign * 2 * h / d
            du, dv = _ready(pull(jnp.full_like(out, q)))
            # At midpoint the line masses are 4 and 2+w11.
            den = 6 + w11
            expected = np.array([8 * 4 * (2 + w11), 8 * (w11 - 6)]) * q / (h * den**2)
            np.testing.assert_allclose(
                [du[0], dv[0]], expected, atol=0.0, rtol=16 * np.finfo(x.dtype).eps
            )


@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("ratio", [1.0, 3.0])
def test_small_channel_sum(grid, swap, ratio):
    h = 2.0**-8
    k = [0.0, 0.0, h, h]
    p = jnp.broadcast_to(jnp.array([0.0, h / 2])[:, None, None], (2, 2, 2))
    w = jnp.array([[1.0, ratio], [1.0, ratio]])
    op = eval_surface_grid if grid else eval_surface

    def f(u, v):
        if swap:
            return op(v, u, p.swapaxes(0, 1), k, k, 1, 1, w.T)
        return op(u, v, p, k, k, 1, 1, w)

    x = jnp.array([h / 2, h / 4])
    y = jnp.array([0.0, h / 4, h] if grid else [0.0, h / 4])
    out, pull = jax.vjp(f, x, y)
    for sign in (-1, 1):
        q = sign * float(np.finfo(x.dtype).tiny)
        du, dv = _ready(pull(jnp.zeros_like(out).at[(0,) * (out.ndim - 1)].set(q)))
        np.testing.assert_array_equal(du, [q, 0.0])
        np.testing.assert_array_equal(dv, 0.0)
