"""Validation must survive elision of empty JAX callback results."""

import numpy as np
import pytest

from rtgeomdl import NurbsError

jax = pytest.importorskip("jax")
jnp = jax.numpy
from rtgeomdl.jax import eval_curve, eval_curve_ders, eval_surface  # noqa: E402

K = [0., 0., 1., 1.]


def _ready(result):
    jax.block_until_ready(result)
    jax.effects_barrier()
    return result


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("op", ["curve", "ders", "surface"])
@pytest.mark.parametrize("layout", ["single", "shared", "batched", "mapped"])
def test_empty_samples(op, compiled, layout):
    def evaluate(u, p, w):
        if op == "curve":
            return eval_curve(u, p, K, 1, w)
        if op == "ders":
            return eval_curve_ders(u, p, K, 1, 2, w)
        return eval_surface(u, u, p, K, K, 1, 1, w)

    support = (2, 2) if op == "surface" else (2,)
    batch = () if layout == "single" else (2,)
    u = jnp.empty((0,))
    p = jnp.ones((*batch, *support, 3))
    w = jnp.ones(support if layout == "shared" else (*batch, *support))
    fn = jax.vmap(evaluate, in_axes=(None, 0, 0)) if layout == "mapped" else evaluate
    if compiled:
        fn = jax.jit(fn)
    error = RuntimeError if compiled else NurbsError
    with pytest.raises(error, match="weight"):
        _ready(fn(u, p, jnp.zeros_like(w)))
    if layout in ("batched", "mapped"):
        with pytest.raises(error, match="weight"):
            _ready(fn(u, p, w.at[-1].set(0)))
    with pytest.raises(error, match="ctrlpts"):
        _ready(fn(u, p.at[(-1,) * p.ndim].set(np.nan), w))
    y, pullback = jax.vjp(fn, u, p, w)
    _ready(y)
    expected = (0, 3, 3) if op == "ders" else (0, 3)
    assert y.shape == (*batch, *expected)
    assert y.dtype == p.dtype
    for arg, grad in zip((u, p, w), _ready(pullback(jnp.ones_like(y))), strict=True):
        assert grad.shape == arg.shape and grad.dtype == arg.dtype
        np.testing.assert_array_equal(grad, np.zeros(arg.shape))


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_empty_scattered_mismatch(compiled, reverse):
    def evaluate(u, v, p):
        return eval_surface(u, v, p, K, K, 1, 1)

    fn = jax.jit(evaluate) if compiled else evaluate
    for sample in (.5, 2., np.inf, np.nan):
        u, v = jnp.empty((0,)), jnp.array([sample])
        if reverse:
            u, v = v, u
        with pytest.raises(ValueError, match=rf"expected len.*got {len(u)} vs {len(v)}"):
            _ready(fn(u, v, jnp.ones((2, 2, 3))))


@pytest.mark.parametrize("op", ["curve", "ders", "surface"])
def test_empty_polynomial_jit_grad(op):
    def loss(u, p):
        if op == "curve":
            y = eval_curve(u, p, K, 1)
        elif op == "ders":
            y = eval_curve_ders(u, p, K, 1, 2)
        else:
            y = eval_surface(u, u, p, K, K, 1, 1)
        return y.sum()

    u = jnp.empty((0,))
    p = jnp.ones((2, 2, 3) if op == "surface" else (2, 3))
    grad = jax.jit(jax.grad(loss, argnums=(0, 1)))
    du, dp = _ready(grad(u, p))
    assert du.shape == u.shape
    np.testing.assert_array_equal(dp, np.zeros(p.shape))
    with pytest.raises(RuntimeError, match="ctrlpts"):
        _ready(grad(u, p * np.nan))
