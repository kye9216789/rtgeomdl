"""Exact changing-curve derivatives at representable range boundaries."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
from rtgeomdl.jax import ops_eval as api  # noqa: E402

H = 2.0**-8


@pytest.fixture
def callbacks(monkeypatch):
    hits = []

    def observe(fn):
        def wrapped(*args, **kwargs):
            hits.append(fn.__name__)
            return fn(*args, **kwargs)

        return wrapped

    for name in ("_host_eval_curve", "_host_eval_curve_vjp"):
        monkeypatch.setattr(api, name, observe(getattr(api, name)))
    return hits


def _joint(degree):
    knots = [0.0] * (degree + 1) + [H] * (degree + 1)

    @jax.jit
    def evaluate(u, p, w, seed):
        def curve(x, points, weights):
            return api.eval_curve(x, points, knots, degree, weights)

        y, pull = jax.vjp(curve, u, p, w)
        def derivatives(x):
            return api.eval_curve_ders(x, p, knots, degree, 1, w)

        ders, transpose = jax.vjp(derivatives, u)
        slope_seed = jax.numpy.zeros_like(ders).at[:, 1].set(1)
        return y, ders, pull(seed), transpose(slope_seed)[0]

    return evaluate


@pytest.mark.parametrize("weight", [None, 1.0, 16.0])
def test_reflected_quadratic_midpoint(weight, callbacks):
    dtype = np.float64 if jax.config.x64_enabled else np.float32
    delta = 2.0**(-50 if dtype == np.float64 else -20)
    fn = _joint(2)
    w = None if weight is None else np.full(3, weight, dtype)
    for sign in (1, -1):
        p = np.array([[0.0], [4096.0], [delta]], dtype)[::sign]
        result = fn(np.array([H / 2], dtype), p, w, np.array([[H / delta]], dtype))
        y, ders, (du, dp, _), slope_du = jax.block_until_ready(result)
        jax.effects_barrier()
        assert not callbacks
        # At half span the center derivative coefficient vanishes exactly.
        np.testing.assert_array_equal(du, [sign])
        np.testing.assert_array_equal(ders[:, 1], [[sign * delta / H]])
        # 2 * (delta - 8192) / H**2 rounds to -2**30.
        np.testing.assert_array_equal(slope_du, [-2.0**30])
        np.testing.assert_array_equal(y, [[2048.0]])
        np.testing.assert_array_equal(dp[:, 0], np.array([0.25, 0.5, 0.25]) * (H / delta))
