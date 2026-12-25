"""Changing paired and grid parameters with local B-spline support."""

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


def _mass_rate(weights, basis, derivative, axis):
    """Log derivative of each line denominator, invariant to line scale."""
    pivot = weights[..., :1, :] if axis == -2 else weights[..., :1]
    relative = weights / pivot
    # Sum of basis derivatives is zero. Equal weights give exact zero.
    return (derivative * (relative - 1)).sum(axis) / (basis * relative).sum(axis)


def _paired(u, v, p, w, ku, kv, pu, pv, fallback):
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

        def partial(r, axis, edge, basis, derivative):
            # Split the quotient derivative into motion within each line
            # and the changing normalized mass of the lines. Subtract a
            # common log rate before multiplying by large line offsets:
            # for separable weights the normalized masses are stationary.
            diff = patch - edge
            result = ((r * local / denom)[..., None] * diff).sum(axis - 1)
            if weights is not None:
                rate = _mass_rate(local, basis, derivative, axis)
                normalized = row / denom
                within = (normalized[..., None] * diff).sum(axis - 1)
                result -= within * rate[..., :1, None]
                shift = (edge.squeeze(axis - 1) - origin[..., None, :]) - delta[
                    ..., None, :
                ]
                mass = normalized.sum(axis) * (rate - rate[..., :1])
                result += mass[..., None] * shift
            return result.sum(-2)

        edge_u = jnp.where(
            (a[:, 0] >= a[:, -1])[:, None, None, None],
            patch[..., :1, :, :],
            patch[..., -1:, :, :],
        )
        edge_v = jnp.where(
            (b[:, 0] >= b[:, -1])[:, None, None, None],
            patch[..., :1, :],
            patch[..., -1:, :],
        )
        return partial(
            ar[1][:, :, None] * b[:, None, :],
            -2,
            edge_u,
            a[:, :, None],
            ar[1][:, :, None],
        ), partial(
            a[:, :, None] * br[1][:, None, :],
            -1,
            edge_v,
            b[:, None, :],
            br[1][:, None, :],
        )

    return _checked(u, v, p, w, ku, kv, pu, pv, fallback, evaluate, grid=False)


def _grid(u, v, p, w, ku, kv, pu, pv, fallback):
    def evaluate(x, y, points, weights, *, slopes=False):
        i, ar = _local_rows(x, ku, pu, int(slopes))
        j, br = _local_rows(y, kv, pv, int(slopes))
        # Differentiate along each axis before averaging over the other
        # one. Differencing already rounded strip means can erase small
        # slopes. Neither pass gathers a Cartesian support patch.
        first = contract(i, ar, j, br, points, weights, slopes)
        if not slopes:
            return first
        other = contract(
            j,
            br,
            i,
            ar,
            points.swapaxes(-3, -2),
            None if weights is None else weights.swapaxes(-2, -1),
            True,
        )
        return first, other.swapaxes(-3, -2)

    def contract(i, ar, j, br, points, weights, slopes):
        strip = points[..., i, :, :]
        wu = 1 if weights is None else weights[..., i, :]
        a = ar[0][..., None] * wu
        den = 1 if weights is None else a.sum(-2, keepdims=True)
        # Favor the nearer edge so endpoint values do not require
        # subtracting and then restoring a much larger opposite edge.
        left = (ar[0][:, 0] >= ar[0][:, -1])[:, None, None, None]
        origin = jax.lax.stop_gradient(
            jnp.where(left, strip[..., :1, :, :], strip[..., -1:, :, :])
        )
        delta = strip - origin
        mean = ((a / den)[..., None] * delta).sum(-3, keepdims=True)
        line = (origin + mean).squeeze(-3)
        patch = line[..., j, :]
        wv = 1 if weights is None else den.squeeze(-2)[..., j]
        b = br[0] * wv
        total = 1 if weights is None else b.sum(-1, keepdims=True)
        low = (br[0][:, 0] >= br[0][:, -1])[:, None, None]
        base = jax.lax.stop_gradient(
            jnp.where(low, patch[..., :1, :], patch[..., -1:, :])
        )
        offset = patch - base
        value = ((b / total)[..., None] * offset).sum(-2, keepdims=True)
        if not slopes:
            return (base + value).squeeze(-2)
        # Differentiate the two normalized means. The second stage
        # depends on u through both the strip points and their weights.
        da = ar[1][..., None] * wu
        dline = ((da / den)[..., None] * delta).sum(-3)
        if weights is not None:
            rate = _mass_rate(wu, ar[0][..., None], ar[1][..., None], -2)
            dline = dline - mean.squeeze(-3) * rate[..., None]
        du = ((b / total)[..., None] * dline[..., j, :]).sum(-2)
        if weights is not None:
            active = rate[..., j]
            mass = (b / total) * (active - active[..., :1])
            du += (mass[..., None] * (offset - value)).sum(-2)
        return du

    return _checked(u, v, p, w, ku, kv, pu, pv, fallback, evaluate, grid=True)


def _checked(u, v, p, w, ku, kv, pu, pv, fallback, evaluate, *, grid):
    if (
        (not grid and u.shape != v.shape)
        or not p.shape[-1]
        or any(t.dtype != u.dtype for t in (v, p, w) if t is not None)
        or not _supported_axis(ku, pu, p.shape[-3], u.dtype)
        or not _supported_axis(kv, pv, p.shape[-2], u.dtype)
    ):
        return fallback(u, v, p, w)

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

        def parameter_pull(g):
            if grid:
                batch_axes = tuple(range(g.ndim - 3))
                return (g * dx).sum((*batch_axes, -2, -1)), (g * dy).sum(
                    (*batch_axes, -3, -1)
                )
            axes = (*range(g.ndim - 2), -1)
            return (g * dx).sum(axes), (g * dy).sum(axes)

        _, pull = jax.vjp(lambda p, w: evaluate(x, y, p, w), points, weights)
        # Separate extreme seeds before contracting with displacements.
        # Scaling an entire array could erase an unrelated small channel.
        # Reserve 3/4 of the binary32 exponent range for derivatives,
        # and half of binary64. Even the smallest selected seed stays
        # normal after scaling. This cannot undo final cancellation.
        shift = 96 if seed.dtype == jnp.float32 else 512
        large = jnp.abs(seed) > 2.0 ** (shift // 4)
        # Lift small normal seeds before multiplying by basis factors
        # or displacements. Reduce each exponent band independently so
        # neither extreme forces the other to overflow or underflow.
        tiny = (seed != 0) & (jnp.abs(seed) < 2.0 ** -(shift // 2))
        regular = pull(jnp.where(large | tiny, 0.0, seed))

        def combine_high(_):
            high = pull(jnp.where(large, seed * 2.0**-shift, 0.0))
            return jax.tree_util.tree_map(
                lambda a, b: a + b * 2.0**shift, regular, high
            )

        result = jax.lax.cond(
            _admit(jnp.all(~large)), lambda _: regular, combine_high, None
        )

        # Preserve the lift through every channel and sample reduction:
        # individually subnormal terms can have a normal aggregate.
        normal = (*parameter_pull(jnp.where(tiny, 0.0, seed)), *result)

        def combine_low(_):
            lifted = jnp.where(tiny, seed * 2.0**shift, 0.0)
            low = (*parameter_pull(lifted), *pull(lifted))
            return jax.tree_util.tree_map(lambda a, b: a + b * 2.0**-shift, normal, low)

        return jax.lax.cond(_admit(jnp.all(~tiny)), lambda _: normal, combine_low, None)

    device.defvjp(forward, backward)
    return jax.lax.cond(_admit(jax.lax.stop_gradient(ok)), device, fallback, u, v, p, w)
