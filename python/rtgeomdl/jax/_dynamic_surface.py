"""Changing paired and grid parameters with local B-spline support."""

import jax
import jax.numpy as jnp

from ._dynamic_curve import (
    _admit,
    _channel_sum,
    _local_rows,
    _normalize,
    _normalizing_shift,
    _scaled_offsets,
    _run_eval,
    _shift_float,
    _supported_axis,
    _sum_with_subnormals,
)


def _mass_rate(weights, basis, derivative, axis):
    """Log derivative of each line denominator, invariant to line scale."""
    pivot = weights[..., :1, :] if axis == -2 else weights[..., :1]
    relative = weights / pivot
    # Sum of basis derivatives is zero. Equal weights give exact zero.
    return (derivative * (relative - 1)).sum(axis) / (basis * relative).sum(axis)


def _proportional_lines(weights, reference):
    def product(a, b):
        x, sx = _normalize(a, 0)
        y, sy = _normalize(b, 0)
        unit = 1 << jnp.finfo(a.dtype).nmant
        low = (x * unit).astype(sx.dtype) * (y * unit).astype(sy.dtype)
        return x * y, low, sx + sy

    left, left_low, ls = product(weights, reference[..., :1])
    right, right_low, rs = product(reference, weights[..., :1])
    lf = 1 + (ls < rs).astype(ls.dtype)
    rf = 1 + (rs < ls).astype(rs.dtype)
    equal = (jnp.abs(ls - rs) <= 1) & (left * lf == right * rf)
    equal &= left_low * lf == right_low * rf
    return jnp.all(equal & (weights > 0) & (reference > 0), -1)


def _reference_derivative(weights, basis, derivative):
    mass = basis * weights
    d, shift = _normalize(mass.sum(-1, keepdims=True), 0)
    mass = _shift_float(mass, shift)
    change = _shift_float(derivative * weights, shift)
    dominant = mass > 0.5 * d
    rest = jnp.where(dominant, 0, mass).sum(-1, keepdims=True)
    rest_change = jnp.where(dominant, 0, change).sum(-1, keepdims=True)
    numerator = change * jnp.where(dominant, rest, d)
    numerator -= mass * jnp.where(dominant, rest_change, change.sum(-1, keepdims=True))
    return numerator / (d * d)


def _compensated_sum(x, *residuals):
    hi = x[..., 0]
    lo = jnp.zeros_like(hi)
    for terms in (x[..., 1:], *residuals):
        for i in range(terms.shape[-1]):
            term = terms[..., i]
            total = hi + term
            v = total - hi
            lo += (hi - (total - v)) + (term - v)
            hi = total
    return hi, lo


def _change_total(hi, lo):
    total, error = _compensated_sum(hi, lo)
    return (total + error)[..., None]


def _line_motion(points, mass, change, rate, denom, weights, basis, derivative):
    ds = _normalizing_shift(denom, 0) - 1
    d = _shift_float(denom, ds)
    mass = _shift_float(mass, ds[..., None])
    change = _shift_float(change, ds[..., None])
    line_mass = mass.sum(-1)
    line_hi, line_lo = _compensated_sum(change)
    line_change = line_hi + line_lo
    total_change = _change_total(line_hi, line_lo)
    column = jnp.argmax(line_mass, axis=-1)
    reference = jnp.take_along_axis(rate, column[..., None], -1)
    equal_rate = jnp.all((line_mass == 0) | (rate == reference), -1, keepdims=True)
    dom_line = line_mass > 0.5 * d
    rest_line = jnp.where(dom_line, 0, line_mass).sum(-1, keepdims=True)
    rest_line_change = _change_total(
        jnp.where(dom_line, 0, line_hi), jnp.where(dom_line, 0, line_lo)
    )
    line_num = line_change * jnp.where(dom_line, rest_line, d)
    line_num -= line_mass * jnp.where(dom_line, rest_line_change, total_change)
    ref = jnp.take_along_axis(weights, column[..., None, None], -2)
    proportional = _proportional_lines(weights, ref)
    prop_separable = jnp.all((line_mass == 0) | proportional, -1, keepdims=True)
    moving = jnp.where(equal_rate | prop_separable, 0, line_num / (d * d))

    dominant = mass.sum(-2, keepdims=True) > 0.5 * d[..., None]
    rest = jnp.where(dominant, 0, mass).sum((-2, -1), keepdims=True)
    rest_hi, rest_lo = _compensated_sum(jnp.where(dominant, 0, change))
    rest_change = _change_total(rest_hi, rest_lo)[..., None]
    numerator = change * jnp.where(dominant, rest, d[..., None])
    numerator -= mass * jnp.where(dominant, rest_change, total_change[..., None])
    coeff = numerator / (d * d)[..., None]
    slope = _reference_derivative(ref, basis, derivative)
    coeff = jnp.where(
        prop_separable[..., None], slope * (line_mass / d)[..., None], coeff
    )
    active = coeff != 0
    center = jnp.argmax(jnp.abs(coeff), axis=-1, keepdims=True)
    scaled, scale = _scaled_offsets(points, active, 1)
    origin = jnp.take_along_axis(scaled, center[..., None], -2)
    within = (coeff[..., None] * (scaled - origin)).sum(-2)

    anchors = jnp.take_along_axis(points, center[..., None], -2)[..., 0, :]
    active = moving != 0
    column = jnp.argmax(jnp.abs(moving), axis=-1, keepdims=True)
    scaled, common_scale = _scaled_offsets(anchors, active, 1)
    base = jnp.take_along_axis(scaled, column[..., None], -2)
    correction = (moving[..., None] * (scaled - base)).sum(-2, keepdims=True)
    result = jnp.concatenate((within, correction), axis=-2)
    scale = jnp.concatenate((scale, common_scale[..., None, :]), axis=-2)
    effective = scale + _normalizing_shift(result, 0)
    target = effective.min(
        -2, where=result != 0, initial=jnp.finfo(result.dtype).maxexp
    )
    aligned = _shift_float(result, target[..., None, :] - scale)
    return aligned.sum(-2), target


def _paired(u, v, p, w, ku, kv, pu, pv, fallback, has_cpu, *, grid=False):
    def evaluate(
        x, y, points, weights, *, slopes=False, weight_rows=False, adjoint=None
    ):
        i, ar = _local_rows(x, ku, pu, int(slopes))
        j, br = _local_rows(y, kv, pv, int(slopes))
        a, b = ar[0], br[0]
        ix = i[:, :, None], j[:, None, :]
        local_patch = not has_cpu and weights is not None
        patch = points if local_patch else points[..., ix[0], ix[1], :]
        local = 1 if weights is None else weights
        if has_cpu and weights is not None:
            local = weights[..., ix[0], ix[1]]
        row = a[:, :, None] * b[:, None, :] * local
        denom = 1 if weights is None else row.sum((-2, -1), keepdims=True)
        if local_patch:
            index = jnp.argmax(row.reshape(*row.shape[:-2], -1), axis=-1)
        else:
            ai = jnp.where(a[:, 0] >= a[:, -1], 0, -1)
            bj = jnp.where(b[:, 0] >= b[:, -1], 0, -1)

        def patch_origin(p):
            if local_patch:
                flat = p.reshape(*p.shape[:-3], -1, p.shape[-1])
                return jnp.take_along_axis(flat, index[..., None, None], -2)[..., 0, :]
            return p[..., jnp.arange(x.size), ai, bj, :]

        if local_patch and not slopes:
            info = jnp.finfo(x.dtype)
            lift = 0
            for basis in (a, b):
                smallest = jnp.where(basis != 0, jnp.abs(basis), 1).min(-1)
                lift += _normalizing_shift(smallest, 0)
            ds = _normalizing_shift(denom, 2)[..., 0, 0]
            lift = jnp.clip(
                2 * lift - ds + info.minexp,
                0,
                jnp.maximum(0, info.maxexp - info.nmant - ds),
            )
            active = (a[:, :, None] != 0) & (b[:, None, :] != 0)
            patch, scale = _scaled_offsets(patch, active, 2, lift[..., None])
            origin = patch_origin(patch)
            offsets = patch - origin[..., None, None, :]
            lines = ((a[..., None] * local / denom)[..., None] * offsets).sum(-3)
            delta = (lines * b[..., None]).sum(-2)
            if adjoint is not None:
                g, ss, ws = adjoint
                den = _shift_float(denom, ds[..., None, None])
                au, su = _normalize(a, 0)
                bv, sv = _normalize(b, 0)
                dp = g[..., None, None, :] * au[:, :, None, None]
                dp *= bv[:, None, :, None]
                dp *= (local / den)[..., None]
                dp = _shift_float(
                    dp,
                    (ds[..., None] - ss)[..., None, None, :]
                    - su[:, :, None, None]
                    - sv[:, None, :, None],
                )
                diff = offsets - delta[..., None, None, :]
                dw = diff * g[..., None, None, :]
                dw *= (a[..., None] / den)[..., None]
                dw *= b[..., None, :, None]
                shift = (ws + ds)[..., None] - ss - scale
                return dp, _channel_sum(_shift_float(dw, shift[..., None, None, :]), 1)
            return (
                (delta, scale) if weight_rows else _shift_float(origin + delta, -scale)
            )

        def centered_mean(p):
            origin = jax.lax.stop_gradient(patch_origin(p))
            offsets = p - origin[..., None, None, :]
            delta = ((row / denom)[..., None] * offsets).sum((-3, -2))
            return origin, delta

        if not local_patch:
            origin, delta = centered_mean(patch)
        if not slopes:
            return origin + delta

        def partial(r, axis, basis, derivative):
            # Split the quotient derivative into motion within each line
            # and the changing normalized mass of the lines. Subtract a
            # common log rate before multiplying by large line offsets:
            # for separable weights the normalized masses are stationary.
            if weights is not None:
                rate = _mass_rate(local, basis, derivative, axis)
                if local_patch:
                    return _line_motion(
                        jnp.moveaxis(patch, axis - 1, -2),
                        jnp.moveaxis(row, axis, -1),
                        jnp.moveaxis(r * local, axis, -1),
                        rate,
                        denom[..., 0],
                        jnp.moveaxis(local, axis, -1),
                        jnp.moveaxis(basis, axis, -1),
                        jnp.moveaxis(derivative, axis, -1),
                    )
            edge = select_edge(patch, axis)
            diff = patch - edge
            result = ((r * local / denom)[..., None] * diff).sum(axis - 1)
            if weights is not None:
                normalized = row / denom
                within = (normalized[..., None] * diff).sum(axis - 1)
                result -= within * rate[..., :1, None]
                mass = normalized.sum(axis) * (rate - rate[..., :1])
                shift = (edge.squeeze(axis - 1) - origin[..., None, :]) - delta[
                    ..., None, :
                ]
                correction = mass[..., None] * shift
                result += correction
            return result.sum(-2)

        def select_edge(p, axis):
            if axis == -2:
                return jnp.where(
                    (a[:, 0] >= a[:, -1])[:, None, None, None],
                    p[..., :1, :, :],
                    p[..., -1:, :, :],
                )
            return jnp.where(
                (b[:, 0] >= b[:, -1])[:, None, None, None],
                p[..., :1, :],
                p[..., -1:, :],
            )

        return partial(
            ar[1][:, :, None] * b[:, None, :],
            -2,
            a[:, :, None],
            ar[1][:, :, None],
        ), partial(
            a[:, :, None] * br[1][:, None, :],
            -1,
            b[:, None, :],
            br[1][:, None, :],
        )

    return _checked(u, v, p, w, ku, kv, pu, pv, fallback, has_cpu, evaluate, grid=grid)


def _grid_rules(value, push, pull):
    def row(t, xs):
        return (jnp.broadcast_to(t, xs[1].shape), *xs[1:])

    def grid_value(*xs):
        result = jax.lax.map(lambda t: value(*row(t, xs)), xs[0])
        return jnp.moveaxis(result, 0, -3)

    def grid_push(xs, ts):
        def tangent(pair):
            return push(row(pair[0], xs), row(pair[1], ts))

        return jnp.moveaxis(jax.lax.map(tangent, (xs[0], ts[0])), 0, -3)

    def grid_pull(xs, seed):
        def accumulate(carry, pair):
            dv, dp, dw = carry
            du_i, dv_i, dp_i, dw_i = pull(row(pair[0], xs), pair[1])
            return (dv + dv_i, dp + dp_i, _sum_with_subnormals(dw, dw_i)), du_i.sum()

        initial = tuple(jnp.zeros_like(x) for x in xs[1:])
        totals, du = jax.lax.scan(
            accumulate, initial, (xs[0], jnp.moveaxis(seed, -3, 0))
        )
        return (du, *totals)

    return grid_value, grid_push, grid_pull


def _grid(u, v, p, w, ku, kv, pu, pv, fallback, has_cpu):
    if not has_cpu and w is not None:
        return _paired(u, v, p, w, ku, kv, pu, pv, fallback, has_cpu, grid=True)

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

    return _checked(u, v, p, w, ku, kv, pu, pv, fallback, has_cpu, evaluate, grid=True)


def _checked(u, v, p, w, ku, kv, pu, pv, fallback, has_cpu, evaluate, *, grid):
    if (
        (not grid and u.shape != v.shape)
        or not p.shape[-1]
        or any(t.dtype != u.dtype for t in (v, p, w) if t is not None)
        or not _supported_axis(ku, pu, p.shape[-3], u.dtype)
        or not _supported_axis(kv, pv, p.shape[-2], u.dtype)
    ):
        return fallback(u, v, p, w)

    def directional(args, tangents):
        x, y, points, weights = args
        tx, ty, tp, tw = tangents
        dx, dy = evaluate(*args, slopes=True)
        _, controls = jax.jvp(
            lambda p, w: evaluate(x, y, p, w), (points, weights), (tp, tw)
        )
        if grid:
            tx = tx[:, None]
        return controls + dx * tx[..., None] + dy * ty[..., None]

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

    return _run_eval(
        evaluate,
        backward,
        ((u, ku, pu), (v, kv, pv)),
        p,
        w,
        fallback,
        has_cpu,
        directional=directional,
        grid=_grid_rules if grid else None,
    )
