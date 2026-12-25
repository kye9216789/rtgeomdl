"""Changing curve inputs, conditional callback execution and validation."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy
from rtgeomdl.jax import ops_eval as api  # noqa: E402

K = (0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0)


@pytest.mark.parametrize("order", [None, 2])
def test_dynamic_callback_execution(order, monkeypatch):
    calls = []

    def observe(fn):
        def wrapped(*args, **kwargs):
            calls.append(fn.__name__)
            return fn(*args, **kwargs)

        return wrapped

    for name in ("_host_eval_curve", "_host_eval_curve_vjp"):
        monkeypatch.setattr(api, name, observe(getattr(api, name)))

    def loss(u, p, w):
        y = (
            api.eval_curve(u, p, K, 2, w)
            if order is None
            else api.eval_curve_ders(u, p, K, 2, order, w)
        )
        return y.sum()

    fn = jax.jit(jax.vmap(jax.value_and_grad(loss, argnums=(0, 1, 2))))
    x = jnp.array([[0.25, 0.5], [0.75, 1.0]])
    p = jnp.arange(12.0, dtype=x.dtype).reshape(2, 6, 1)
    w = jnp.ones((2, 6))
    a = jax.block_until_ready(fn(x, p, w))
    b = jax.block_until_ready(fn(x / 2, p + 1, w.at[:, 1].set(2)))
    jax.effects_barrier()
    assert not np.array_equal(a[0], b[0])
    assert calls == []
    # A valid high-contrast lane routes the entire mapped call through
    # the original sequential callbacks, including its transpose.
    jax.block_until_ready(fn(x, p, w.at[1, 2].set(2.0**20)))
    jax.effects_barrier()
    assert calls.count("_host_eval_curve") == calls.count("_host_eval_curve_vjp") == 2


@pytest.mark.parametrize("order", [None, 3])
def test_mapped_invalid_lane_and_unused_result(order):
    def evaluate(x, p, w):
        if order is None:
            return api.eval_curve(x, p, K, 2, w)
        return api.eval_curve_ders(x, p, K, 2, order, w)

    def discard(x, p, w):
        evaluate(x, p, w)
        return p.sum()

    x = jnp.array([[0.25], [0.75]])
    p = jnp.ones((2, 6, 1))
    w = jnp.ones((2, 6))
    for fn in (evaluate, discard, jax.grad(lambda *a: evaluate(*a).sum(), argnums=1)):
        mapped = jax.jit(jax.vmap(fn))
        for slot, value, message in [
            (0, 2.0, "outside"),
            (1, np.nan, "ctrlpts"),
            (2, 0.0, "weight"),
        ]:
            args = [x, p, w]
            args[slot] = args[slot].at[1].set(value)
            with pytest.raises(RuntimeError, match=message):
                jax.block_until_ready(mapped(*args))
                jax.effects_barrier()
        jax.block_until_ready(mapped(x, p, w))
        jax.effects_barrier()


def test_dynamic_rows_and_terminal_span():
    from scipy.interpolate import BSpline
    from rtgeomdl.jax._dynamic_basis import _local_rows

    # Nonuniform cubic, interior knot repeated twice.
    k = np.array([0.0] * 4 + [0.125, 0.5, 0.5, 0.75] + [1.0] * 4)
    dt = np.float64 if jax.config.x64_enabled else np.float32
    x = np.array(
        [
            0.0,
            0.125,
            np.nextafter(dt(0.5), dt(0)),
            0.5,
            np.nextafter(dt(0.5), dt(1)),
            0.875,
            1.0,
        ],
        dtype=dt,
    )
    ids, rows = jax.jit(lambda z: _local_rows(z, k, 3, 3))(jnp.asarray(x))
    spline = BSpline(k, np.eye(8), 3)
    for i, row in enumerate(rows):
        expected = np.take_along_axis(spline(x, nu=i), np.asarray(ids), axis=1)
        tol = 32 * np.finfo(dt).eps * max(1.0, abs(expected).max())
        np.testing.assert_allclose(row, expected, rtol=0.0, atol=tol)
        np.testing.assert_allclose(row.sum(1), float(i == 0), rtol=0.0, atol=tol)

    # The last nominal span is empty. The left limit uses controls 0,1.
    k = [0.0, 0.0, 1.0, 1.0, 2.0]
    p = jnp.array([[1.0], [4.0], [99.0]])
    rows = api.eval_curve_ders(jnp.array([1.0]), p, k, 1, 2)
    np.testing.assert_array_equal(rows[..., 0], [[4.0, 3.0, 0.0]])


def test_constant_rational_and_small_endpoint():
    u = jnp.array([0.0, 0.125, 0.7, 1.0])
    p = jnp.full((4, 1), 1.2)
    w = jnp.array([1.0, 3.0, 6.0, 8.0])

    def f(x):
        return api.eval_curve_ders(x, p, [0.0] * 4 + [1.0] * 4, 3, 3, w)

    np.testing.assert_array_equal(f(u)[:, 1:], 0.0)
    np.testing.assert_array_equal(jax.grad(lambda x: f(x).sum())(u), 0.0)
    small = p.at[-1].set(2.0**-70)
    np.testing.assert_array_equal(
        api.eval_curve(u, small, [0.0] * 4 + [1.0] * 4, 3, w)[-1], 2.0**-70
    )


def test_narrow_static_precision_and_mutable_knots():
    p = jnp.array([[2.0], [6.0]])
    u = jnp.array([0.5])
    k = np.repeat([0.5 - 2.0**-28, 0.5 + 2.0**-28], 2)
    y = api.eval_curve_ders(u, p, k, 1)
    np.testing.assert_array_equal(y[..., 0], [[4.0, 2.0**29]])
    k[:] = [0.0, 0.0, 2.0, 2.0]
    np.testing.assert_array_equal(api.eval_curve(u, p, k, 1), [[3.0]])


@pytest.mark.parametrize("mapped", [False, True])
def test_changing_batches_skip_validation_callback(mapped, monkeypatch):
    # Fresh signature so the wrapper records the callbacks during tracing.
    hits = []
    debug = jax.debug.callback

    def observe(fn, *args, **kwargs):
        def checked(*values):
            hits.append("validation")
            return fn(*values)

        return debug(checked, *args, **kwargs)

    monkeypatch.setattr(jax.debug, "callback", observe)
    p = jnp.arange(48.0).reshape(2, 6, 4)
    w = jnp.ones((2, 6))
    u = jnp.array([0.125, 0.5, 0.875])

    def evaluate(p, w, u):
        return api.eval_curve_ders(u, p, K, 2, 1, w).sum()

    fn = jax.vmap(evaluate, in_axes=(0, 0, None)) if mapped else evaluate
    call = jax.jit(jax.value_and_grad(lambda *args: fn(*args).sum(), argnums=(0, 1, 2)))
    for step in range(2):
        jax.block_until_ready(call(p + step, w.at[:, 1].set(1 + step), u / (1 + step)))
        jax.effects_barrier()
    assert hits == []
    jax.block_until_ready(call(p, w * 64, u))
    jax.effects_barrier()
    assert len(hits) == (2 if mapped else 1)


def test_excess_multiplicity_is_not_admitted():
    k = [0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0]
    with pytest.raises(Exception, match="multiplicity"):
        jax.block_until_ready(api.eval_curve(jnp.array([0.5]), jnp.ones((5, 1)), k, 1))
        jax.effects_barrier()


@pytest.mark.parametrize("order", [None, 1])
def test_signed_large_cotangent(order):
    q = 2.0 ** (1023 if jax.config.x64_enabled else 127)
    for width, controls, weights in [
        (1.0, [1.0, 1.0], [a, a]) for a in (0.0625, 0.25, 0.5, 1.0, 2.0, 16.0)
    ] + [(8.0, [-2.0, 2.0], [4.0, 12.0])]:
        k = [0.0, 0.0, width, width]

        def evaluate(u, p, w):
            if order is None:
                return api.eval_curve(u, p, k, 1, w)
            return api.eval_curve_ders(u, p, k, 1, order, w)

        u = jnp.array([width / 2])
        # The second channel carries a small, independent seed.
        p = jnp.repeat(jnp.array(controls)[:, None], 2, axis=1)
        w = jnp.array(weights)
        y, pull = jax.vjp(evaluate, u, p, w)
        for sign in (-1, 1):
            g = sign * q
            seed = jnp.zeros_like(y).reshape(-1, 2).at[0].set(jnp.array([g, 2.0**-60]))
            du, dp, dw = jax.jit(pull)(seed.reshape(y.shape))
            if width == 1.0:
                ref = ([0.0], [[g / 2, 2.0**-61], [g / 2, 2.0**-61]], [0.0, 0.0])
            else:
                ref = (
                    [g * 0.375],
                    [[g * 0.25, 2.0**-62], [g * 0.75, 3 * 2.0**-62]],
                    [-g * 0.1875, g * 0.0625],
                )
            for actual, expected in zip((du, dp, dw), ref, strict=True):
                np.testing.assert_array_equal(actual, expected)
