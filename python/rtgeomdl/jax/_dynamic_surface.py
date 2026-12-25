"""Changing paired parameters. Each sample gathers only its active patch."""

import jax
import jax.numpy as jnp
import numpy as np

from ._dynamic_basis import _local_rows
from ._dynamic_curve import _admit


def _supported_axis(knots, degree, n, dtype):
    """Limit unrolled work and retain exact static knot precision."""
    if (
        not 1 <= degree <= 5
        or n <= degree
        or len(knots) != n + degree + 1
        or not np.isfinite(knots).all()
        or np.any(knots[1:] < knots[:-1])
        or np.any(knots[degree + 1 :] == knots[: -degree - 1])
        or knots[degree] >= knots[n]
        or np.max(np.abs(knots)) > 2.0**8
        or dtype not in (jnp.float32, jnp.float64)
    ):
        return False
    gaps = np.diff(knots)
    return np.min(gaps[gaps > 0]) >= 2.0**-8 and np.array_equal(
        knots.astype(dtype), knots
    )


def _in_domain(x, knots, degree):
    return jnp.all((x >= knots[degree]) & (x <= knots[-degree - 1]))


def _paired(u, v, p, w, ku, kv, pu, pv, fallback):
    if (
        u.shape != v.shape
        or not p.shape[-1]
        or any(t.dtype != u.dtype for t in (v, p, w) if t is not None)
        or not _supported_axis(ku, pu, p.shape[-3], u.dtype)
        or not _supported_axis(kv, pv, p.shape[-2], u.dtype)
    ):
        return fallback(u, v, p, w)

    def evaluate(x, y, points, weights, *, slopes=False):
        i, ar = _local_rows(x, ku, pu, int(slopes))
        j, br = _local_rows(y, kv, pv, int(slopes))
        a, b = ar[0], br[0]
        ix = i[:, :, None], j[:, None, :]
        patch = points[..., ix[0], ix[1], :]
        local = 1 if weights is None else weights[..., ix[0], ix[1]]
        row = a[:, :, None] * b[:, None, :] * local
        denom = 1 if weights is None else row.sum((-2, -1), keepdims=True)
        # Center on an edge of the patch. A stationary interior control
        # can be much larger than both controls contributing to the slope.
        ai = jnp.where(a[:, 0] >= a[:, -1], i[:, 0], i[:, -1])
        bj = jnp.where(b[:, 0] >= b[:, -1], j[:, 0], j[:, -1])
        origin = jax.lax.stop_gradient(points[..., ai, bj, :])
        offsets = patch - origin[..., None, None, :]

        def contract(r):
            return ((r / denom)[..., None] * offsets).sum((-3, -2))

        delta = contract(row)
        if not slopes:
            return origin + delta

        def partial(r):
            dr = r * local
            result = contract(dr)
            if weights is not None:
                result = (
                    result - delta * (dr.sum((-2, -1)) / denom[..., 0, 0])[..., None]
                )
            return result

        return partial(ar[1][:, :, None] * b[:, None, :]), partial(
            a[:, :, None] * br[1][:, None, :]
        )

    ok = _in_domain(u, ku, pu) & _in_domain(v, kv, pv)
    ok = ok & jnp.all(jnp.abs(p) <= 2.0**12)
    if w is not None:
        ok = ok & jnp.all((w >= 2.0**-4) & (w <= 2.0**4))

    @jax.custom_vjp
    def device(*inputs):
        return evaluate(*inputs)

    def forward(*args):
        return evaluate(*args), args

    def backward(args, seed):
        x, y, points, weights = args
        # Form UV partials before the seed. Differentiating the basis
        # recurrence backwards can lose a stationary column or a tiny seed.
        dx, dy = evaluate(*args, slopes=True)
        reduce_axes = (*range(seed.ndim - 2), -1)
        du = (seed * dx).sum(reduce_axes)
        dv = (seed * dy).sum(reduce_axes)
        _, pull = jax.vjp(lambda p, w: evaluate(x, y, p, w), points, weights)
        # Separate extreme seeds before contracting with displacements.
        # Scaling an entire array could erase an unrelated small channel.
        # Reserve 3/4 of the binary32 exponent range for derivatives,
        # and half of binary64. Even the smallest selected seed stays
        # normal after scaling. This cannot undo final cancellation.
        shift = 96 if seed.dtype == jnp.float32 else 512
        large = jnp.abs(seed) > 2.0 ** (shift // 4)
        small = pull(jnp.where(large, 0.0, seed))

        def combine(_):
            high = pull(jnp.where(large, seed * 2.0**-shift, 0.0))
            return jax.tree_util.tree_map(lambda a, b: a + b * 2.0**shift, small, high)

        dp, dw = jax.lax.cond(_admit(jnp.all(~large)), lambda _: small, combine, None)
        return du, dv, dp, dw

    device.defvjp(forward, backward)
    return jax.lax.cond(_admit(jax.lax.stop_gradient(ok)), device, fallback, u, v, p, w)
