"""Local spline rows on changing samples, with a checked native fallback."""

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_batching import custom_vmap

from ._dynamic_basis import _local_rows


def _evaluate(u, p, w, knots, degree, order, *, part=None):
    ids, rows = _local_rows(u, knots, degree, order or 0)
    points = p[..., ids, :]
    local = None if w is None else w[..., ids]
    # Translation changes only the value row. Treat the origin as
    # constant in AD because the normalized basis sums to one. This
    # keeps the direct control transpose and exact stationary constants.
    anchor = ids[jnp.arange(u.size), jnp.argmax(rows[0], axis=-1)]
    origin = jax.lax.stop_gradient(p[..., anchor, None, :])
    centered = points - origin
    # TwoDiff retains e.g. a small endpoint offset against a large middle
    # control. Only the high part carries the control derivative.
    if part != "high":
        back = centered - points
        low = jax.lax.stop_gradient((points - (centered - back)) - (origin + back))
    # Differentiate W * R_i = w_i * N_i by the product rule before
    # applying controls. Above degree only the quotient terms survive.
    coefficients, masses = [], []
    for k in range((order or 0) + 1):
        row = rows[k] if k < len(rows) else jnp.zeros_like(rows[0])
        if local is not None:
            row = row * local
            masses.append(row.sum(-1, keepdims=True))
            for i in range(1, k + 1):
                row = row - math.comb(k, i) * masses[i] * coefficients[k - i]
            row = row / masses[0]
        coefficients.append(row)

    def contract(points):
        return [(row[..., None] * points).sum(-2) for row in coefficients]

    if part == "low":
        values = contract(low)
    else:
        values = contract(centered)
        if part is None:
            values = [a + b for a, b in zip(values, contract(low), strict=True)]
        values[0] = values[0] + origin[..., 0, :]
    return values[0] if order is None else jnp.stack(values, axis=-2)


# Vmapping a per-lane conditional would execute both branches, including
# callbacks on valid samples. Make the admission decision over the map.
@custom_vmap
def _admit(ok):
    return ok


@_admit.def_vmap
def _admit_batch(axis_size, in_batched, ok):
    return _admit(jnp.all(ok)), False


def _dispatch(u, p, w, knots, degree, order, fallback):
    # Scope bounds limit unrolled work and reserve exponent range for
    # four differentiations (order three plus its transpose).
    # Narrow or inexact knot spans retain native FP64 evaluation.
    n = p.shape[-2]
    if (
        not 1 <= degree <= 5
        or (order or 0) > 3
        or not p.shape[-1]
        or n <= degree
        or len(knots) != n + degree + 1
        or not np.isfinite(knots).all()
        or np.any(knots[1:] < knots[:-1])
        or np.any(knots[degree + 1 :] == knots[: -degree - 1])
        or knots[degree] >= knots[n]
        or np.max(np.abs(knots)) > 2.0**8
        or any(t.dtype != u.dtype for t in (p, w) if t is not None)
        or u.dtype not in (jnp.float32, jnp.float64)
    ):
        return fallback(u, p, w)
    gaps = np.diff(knots)
    if np.min(gaps[gaps > 0]) < 2.0**-8 or not np.array_equal(
        knots.astype(u.dtype), knots
    ):
        return fallback(u, p, w)
    ok = jnp.all((u >= knots[degree]) & (u <= knots[n])) & jnp.all(
        jnp.abs(p) <= 2.0**12
    )
    if w is not None:
        ok = ok & jnp.all((w >= 2.0**-4) & (w <= 2.0**4))

    def evaluate(x, points, weights):
        return _evaluate(x, points, weights, knots, degree, order)

    @jax.custom_vjp
    def device(x, points, weights):
        return evaluate(x, points, weights)

    def forward(*args):
        return evaluate(*args), args

    def backward(args, seed):
        # Transpose each component independently. Sharing the row adjoint
        # would round the low component away again before differentiating u.
        def component(part):
            return jax.vjp(
                lambda *xs: _evaluate(*xs, knots, degree, order, part=part), *args
            )[1]

        main, correction = component("high"), component("low")

        def pull(g):
            return jax.tree_util.tree_map(jnp.add, main(g), correction(g))

        # Separate extreme seeds before contracting with displacements.
        # Scaling an entire array could erase an unrelated small channel.
        # Reserve 3/4 of the binary32 exponent range for derivatives,
        # and half of binary64. Even the smallest selected seed stays
        # normal after scaling. This cannot undo final cancellation.
        shift = 96 if seed.dtype == jnp.float32 else 512
        large = jnp.abs(seed) > 2.0 ** (shift // 4)
        # A normal cotangent can flush when multiplied by a displacement
        # or divided by a weight. Lift tiny lanes separately so their
        # scaled magnitude stays below one without shifting ordinary lanes.
        tiny = (seed != 0) & (jnp.abs(seed) < 2.0**-shift)
        ordinary = ~(large | tiny)
        base = pull(jnp.where(ordinary, seed, 0.0))

        def combine(_):
            high = pull(jnp.where(large, seed, 0.0) * 2.0**-shift)
            low = pull(jnp.where(tiny, seed, 0.0) * 2.0**shift)
            return jax.tree_util.tree_map(
                lambda a, b, c: a + b * 2.0**shift + c * 2.0**-shift, base, high, low
            )

        return jax.lax.cond(_admit(jnp.all(ordinary)), lambda _: base, combine, None)

    device.defvjp(forward, backward)
    return jax.lax.cond(_admit(jax.lax.stop_gradient(ok)), device, fallback, u, p, w)
