"""An empty Cartesian product does not exempt either axis from validation."""

import numpy as np
import pytest

from rtgeomdl import DomainError, NurbsError

jax = pytest.importorskip("jax")
jnp = jax.numpy
from rtgeomdl.jax import eval_surface_grid  # noqa: E402

KNOTS = [0.0, 0.0, 1.0, 1.0]
EPS = np.finfo(np.float32).eps


def _grid(u, v, p, w=None):
    return eval_surface_grid(u, v, p, KNOTS, KNOTS, 1, 1, w)


def _ready(result):
    # An empty device result need not synchronize a pending validation effect.
    jax.block_until_ready(result)
    jax.effects_barrier()
    return result


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("batch", [(), (0,), (2,)])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_empty_grid_validates_remaining_axis(compiled, batch, reverse, weighted):
    fn = jax.jit(_grid) if compiled else _grid
    p = jnp.ones((*batch, 2, 2, 1), dtype=jnp.float32)
    w = jnp.ones((2, 2), dtype=p.dtype) if weighted else None
    empty = jnp.empty(0, dtype=p.dtype)

    def axes(last):
        axis = jnp.array([-2 * EPS, last], dtype=p.dtype)
        return (empty, axis) if reverse else (axis, empty)

    valid = axes(1 + 2 * EPS)
    for invalid, text in [
        (1 + 3 * EPS, "1[.]000"),
        (np.inf, "inf"),
        (-np.inf, "-inf"),
        (np.nan, "NaN"),
    ]:
        error = RuntimeError if compiled else DomainError
        with pytest.raises(error, match=rf"= {text}.*outside the valid domain"):
            _ready(fn(*axes(invalid), p, w))
        # The same specialization must still accept finite endpoint drift.
        y = _ready(fn(*valid, p, w))
        assert y.shape == (*batch, len(valid[0]), len(valid[1]), 1) and y.dtype == p.dtype


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("batch", [(), (0,), (2,)])
def test_empty_grid_zero_pullbacks(compiled, batch):
    p = jnp.ones((*batch, 2, 2, 2), dtype=jnp.float32)
    empty = jnp.empty(0, dtype=p.dtype)
    axis = jnp.array([0.2, 0.75], dtype=p.dtype)
    for u, v in [(empty, axis), (axis, empty), (empty, empty)]:
        for args in [(u, v, p), (u, v, p, jnp.ones((*batch, 2, 2), dtype=p.dtype))]:
            fn = jax.jit(_grid) if compiled else _grid
            y, pullback = jax.vjp(fn, *args)
            assert y.shape == (*batch, len(u), len(v), 2)
            grads = _ready(pullback(jnp.ones_like(y)))
            for arg, grad in zip(args, grads, strict=True):
                assert grad.shape == arg.shape and grad.dtype == arg.dtype
                np.testing.assert_array_equal(grad, np.zeros(arg.shape))


@pytest.mark.parametrize("compiled", [False, True])
def test_empty_grid_validates_geometry(compiled):
    fn = jax.jit(_grid) if compiled else _grid
    u = jnp.empty(0, dtype=jnp.float32)
    v = jnp.array([0.25], dtype=u.dtype)
    p = jnp.ones((2, 2, 2, 1), dtype=u.dtype)
    w = jnp.ones((2, 2, 2), dtype=u.dtype)
    error = RuntimeError if compiled else NurbsError
    for bad_p, bad_w, msg in [
        (p, w.at[1, 0, 0].set(0), "weight"),
        (p.at[1, 0, 0, 0].set(np.nan), w, "ctrlpts"),
    ]:
        with pytest.raises(error, match=msg):
            _ready(fn(u, v, bad_p, bad_w))
        assert _ready(fn(u, v, p, w)).shape == (2, 0, 1, 1)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("batch", [(), (0,), (2,)])
def test_grid_rejects_zero_spatial_dimension(compiled, batch):
    fn = jax.jit(_grid) if compiled else _grid
    p = jnp.empty((*batch, 2, 2, 0), dtype=jnp.float32)
    axis = jnp.array([0.5], dtype=p.dtype)
    empty = jnp.empty(0, dtype=p.dtype)
    for u, v in [(axis, axis), (empty, axis), (axis, empty), (empty, empty)]:
        for w in (None, jnp.ones((2, 2), dtype=p.dtype)):
            with pytest.raises(NurbsError, match="spatial dimension must be at least 1, got 0"):
                _ready(fn(u, v, p, w))
