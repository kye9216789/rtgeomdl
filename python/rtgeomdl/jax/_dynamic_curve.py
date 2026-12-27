"""Local spline rows on changing samples, with a checked native fallback."""

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_batching import custom_vmap
from jax.extend import core
from jax.interpreters import ad, batching, mlir

from ._dynamic_basis import _local_rows as _basis_rows


def _evaluate(
    u, p, w, knots, degree, order, *, part=None, local_weights=False, weight_rows=False
):
    ids, rows = _local_rows(u, knots, degree, order or 0)
    local_points = local_weights and w is not None
    points = p if local_points else p[..., ids, :]
    local = w if local_weights or w is None else w[..., ids]
    mass = rows[0] if local is None else rows[0] * local
    anchor = jnp.argmax(mass, axis=-1, keepdims=True)
    # Translation changes only the value row. Treat the origin as
    # constant in AD because the normalized basis sums to one. This
    # keeps the direct control transpose and exact stationary constants.
    if not local_points:
        batch = jnp.broadcast_shapes(points.shape[:-2], anchor.shape[:-1])
        points = jnp.broadcast_to(points, (*batch, *points.shape[-2:]))
        anchor = jnp.broadcast_to(anchor, (*batch, 1))
        origin = jax.lax.stop_gradient(
            jnp.take_along_axis(points, anchor[..., None], axis=-2)
        )
        centered = points - origin
    # TwoDiff retains e.g. a small endpoint offset against a large middle
    # control. Only the high part carries the control derivative.
    if not local_points and part != "high":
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

    if local_points:
        rows = jnp.stack(coefficients, -2)
        if weight_rows:
            return rows, anchor
        values, scale = _curve_contract(rows, points, anchor, True)
        values = _shift_float(values, -scale)
        return values if order is not None else values[..., 0, :]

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


@custom_vmap
def _admit(ok):
    return ok


@_admit.def_vmap
def _admit_batch(axis_size, in_batched, ok):
    return _admit(jnp.all(ok)), False


def _supported_axis(knots, degree, n, dtype):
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
    return np.min(gaps[gaps > 0]) >= 2.0**-8


def _local_rows(x, knots, degree, order):
    if x.dtype != jnp.float32:
        return _basis_rows(x, knots, degree, order)
    rounded = knots.astype(np.float32)
    interior = (knots > knots[degree]) & (knots < knots[-degree - 1])
    below = interior & (rounded < knots)
    rounded[below] = np.nextafter(rounded[below], np.float32(np.inf))
    return _basis_rows(x, rounded, degree, order)


def _samples(x, knots, degree):
    lo, hi = knots[degree], knots[-degree - 1]
    if x.dtype == jnp.float32:
        eps = 2 * np.finfo(np.float32).eps
        lower = lo - eps * max(abs(lo), hi - lo)
        upper = hi + eps * max(abs(hi), hi - lo)
        valid = jnp.all((x >= lower) & (x <= upper))
        clipped = jnp.clip(x, x.dtype.type(lo), x.dtype.type(hi))
        return x + jax.lax.stop_gradient(clipped - x), valid
    return x, jnp.all((x >= lo) & (x <= hi))


def _valid_controls(p, w):
    finite = jnp.all(jnp.isfinite(p))
    if w is None:
        return finite
    return finite & jnp.all(jnp.isfinite(w) & (_bits(w) > 0))


def _bits(x):
    dtype = jnp.int32 if x.dtype == jnp.float32 else jnp.int64
    return jax.lax.bitcast_convert_type(x, dtype)


def _shift_float(x, shift):
    info = jnp.finfo(x.dtype)
    bits = _bits(x)
    magnitude = bits & jnp.iinfo(bits.dtype).max
    sign = bits ^ magnitude
    exponent = magnitude >> info.nmant
    subnormal = exponent == 0
    lifted = _bits(magnitude.astype(x.dtype))
    normalized = jnp.where(subnormal, lifted, magnitude)
    adjusted = (normalized >> info.nmant) + shift
    adjusted -= jnp.where(subnormal, info.nmant - info.minexp, 0)
    unit = 1 << info.nmant
    fraction = normalized & (unit - 1)
    significand = (fraction | unit).astype(x.dtype)
    divisor = jnp.minimum(jnp.maximum(1 - adjusted, 0), info.nmant + 2)
    factor = jax.lax.bitcast_convert_type(
        (info.maxexp - 1 - divisor) << info.nmant, x.dtype
    )
    tiny = jnp.rint(significand * factor).astype(bits.dtype)
    result = jnp.where(adjusted <= 0, tiny, (adjusted << info.nmant) | fraction)
    infinity = 2 * info.maxexp - 1
    result = jnp.where(adjusted >= infinity, infinity << info.nmant, result)
    result = jnp.where((magnitude == 0) | (exponent == infinity), magnitude, result)
    return jax.lax.bitcast_convert_type(result | sign, x.dtype)


def _normalizing_shift(w, ndim):
    info = jnp.finfo(w.dtype)
    bits = _bits(jax.lax.stop_gradient(w))
    magnitude = bits & jnp.iinfo(bits.dtype).max
    peak = magnitude.max(axis=tuple(range(-ndim, 0)), keepdims=True)
    exponent = peak >> info.nmant
    subnormal = _bits(peak.astype(w.dtype)) >> info.nmant
    shift = jnp.where(
        exponent == 0,
        info.nmant - info.minexp - subnormal + info.maxexp - 1,
        info.maxexp - 1 - exponent,
    )
    return jnp.where(peak == 0, 0, shift)


_tangent = core.Primitive("rtgeomdl_eval_tangent")


def _push(*args, push, backward, output):
    n = len(args) // 2
    return push(args[:n], args[n:])


def _transpose(seed, *args, push, backward, output):
    n = len(args) // 2
    grads = backward(args[:n], seed)
    return [None] * n + [
        g if ad.is_undefined_primal(t) else None
        for g, t in zip(grads, args[n:], strict=True)
    ]


def _batch(args, dims, **params):
    size = next(x.shape[d] for x, d in zip(args, dims, strict=True) if d is not None)
    values = [
        batching.bdim_at_front(x, d, size) for x, d in zip(args, dims, strict=True)
    ]
    output = params["output"]
    return _tangent.bind(
        *values,
        push=jax.vmap(params["push"]),
        backward=jax.vmap(params["backward"]),
        output=output.update(shape=(size, *output.shape)),
    ), 0


_tangent.def_impl(_push)
_tangent.def_abstract_eval(lambda *args, output, **kwargs: output)
ad.primitive_transposes[_tangent] = _transpose
batching.primitive_batchers[_tangent] = _batch
mlir.register_lowering(_tangent, mlir.lower_fun(_push, multiple_results=False))


def _sum_with_subnormals(a, b):
    lift = jnp.finfo(a.dtype).nmant + 1
    tiny = jnp.maximum(jnp.abs(a), jnp.abs(b)) < 2.0**-lift
    lifted = _shift_float(a, lift) + _shift_float(b, lift)
    return jnp.where(tiny, _shift_float(lifted, -lift), a + b)


def _scatter_weights(scatter, local, shift):
    info = jnp.finfo(local.dtype)
    dw = _shift_float(local, shift)
    tiny = jnp.abs(dw) < info.tiny
    normal = scatter(jnp.where(tiny, 0.0, dw))
    lift = info.nmant + 1
    small = scatter(jnp.where(tiny, _shift_float(local, shift + lift), 0.0))
    return _sum_with_subnormals(normal, _shift_float(small, -lift))


def _expand(shift, ndim):
    return shift.reshape(shift.shape + (1,) * ndim)


def _normalize(x, ndim):
    shift = _normalizing_shift(x, ndim)
    return _shift_float(x, shift), shift.reshape(x.shape[:-ndim] if ndim else x.shape)


def _scaled_offsets(offsets, active, ndim, lift=0):
    selected = jnp.where(active[..., None], offsets, 0)
    channels = jnp.moveaxis(selected, -1, -ndim - 1)
    shift = _normalizing_shift(channels, ndim).reshape(channels.shape[:-ndim])
    shift += lift
    scaled = _shift_float(selected, _expand(shift, ndim).swapaxes(-1, -ndim - 1))
    return scaled, shift


def _curve_offsets(points, active, anchor):
    scaled, scale = _scaled_offsets(points, active, 1, jnp.finfo(points.dtype).nmant)
    origin = jnp.take_along_axis(scaled, anchor[..., None, None], axis=-2)
    high = scaled - origin
    back = high - scaled
    low = (scaled - (high - back)) - (origin + back)
    return high, low, origin[..., 0, :], scale


def _balanced_rows(rows, anchor, value):
    pivot = jnp.arange(rows.shape[-1]) == anchor[..., None]
    if value:
        pivot = pivot & (jnp.arange(rows.shape[-2])[:, None] != 0)
    residual = -jnp.where(pivot, 0, rows).sum(-1, keepdims=True)
    return jnp.where(pivot, residual, rows)


def _curve_contract(rows, points, anchor, value):
    rows = _balanced_rows(rows, anchor, value)
    active = rows != 0
    center = jnp.where(
        jnp.take_along_axis(active, anchor[..., None], axis=-1)[..., 0],
        anchor,
        jnp.argmax(jnp.abs(rows), axis=-1),
    )
    high, low, origin, scale = _curve_offsets(points[..., None, :, :], active, center)
    r, rs = _normalize(rows, 1)
    result = (r[..., None] * high).sum(-2) + (r[..., None] * low).sum(-2)
    if value:
        result = result.at[..., 0, :].add(_shift_float(origin[..., 0, :], rs[..., :1]))
    return result, scale + rs[..., None]


def _channel_sum(x, ndim):
    shift = _normalizing_shift(x, ndim)
    return _shift_float(
        _shift_float(x, shift).sum(tuple(range(-ndim, 0))),
        -shift.reshape(x.shape[:-ndim]),
    )


def _rational_rules(evaluate, axes, output_ndim):
    ndim = len(axes)

    def support(xs):
        rows = [
            _local_rows(x, k, d, 0) for x, (k, d) in zip(xs[:-2], axes, strict=True)
        ]
        ids = [i for i, _ in rows]
        if ndim == 2:
            ids = [ids[0][:, :, None], ids[1][:, None, :]]
        index = (Ellipsis, *ids)
        batch = jnp.broadcast_shapes(xs[-2].shape[: -ndim - 1], xs[-1].shape[:-ndim])
        shape = (*batch, xs[0].size, *(d + 1 for _, d in axes))

        def gather(p, w):
            return jnp.broadcast_to(
                p[(*index, slice(None))], (*shape, p.shape[-1])
            ), jnp.broadcast_to(w[index], shape)

        points, weights = gather(*xs[-2:])
        w, ws = _normalize(weights, ndim)
        return (*xs[:-2], points, w), ws, gather

    def value(*xs):
        inputs, _, _ = support(xs)
        return evaluate(*inputs)

    def partials(inputs):
        if ndim == 2:
            return evaluate(*inputs, slopes=True)
        x, p, w = inputs
        _, rows, anchor = jax.jvp(
            lambda t: evaluate(t, p, w, weight_rows=True),
            (x,),
            (jnp.ones_like(x),),
            has_aux=True,
        )
        slope, scale = _curve_contract(rows, p, anchor, False)
        if output_ndim == 1:
            slope, scale = slope[..., 0, :], scale[..., 0, :]
        return ((slope, scale),)

    def curve_pull(inputs, seed, g, ss, ws):
        x, p, w = inputs

        def weighted(a):
            return evaluate(x, p, a, weight_rows=True)

        rows, linear, anchor = jax.linearize(weighted, w, has_aux=True)
        if output_ndim == 1:
            seed, g, ss = (a[..., None, :] for a in (seed, g, ss))
        rows = _balanced_rows(rows, anchor, True)
        dp = (rows[..., None] * seed[..., None, :]).sum(-3)

        def weight_pull(direction):
            tangent = linear(jnp.broadcast_to(direction, w.shape))
            slope, scale = _curve_contract(tangent, p, anchor, False)
            product = jnp.where(g != 0, g * slope, 0)
            return _shift_float(product, ws[..., None, None] - ss - scale)

        dw = jax.vmap(weight_pull, out_axes=-3)(jnp.eye(w.shape[-1], dtype=w.dtype))
        return dp, _channel_sum(dw, 2)

    def pull(xs, seed):
        inputs, ws, gather = support(xs)
        coords = []
        g, ss = _normalize(seed, 0)
        for slope, scale in partials(inputs):
            product = _shift_float(jnp.where(g != 0, g * slope, 0), -ss - scale)
            grad = product.sum(tuple(range(-output_ndim, 0)))
            coords.append(grad.sum(tuple(range(grad.ndim - 1))))

        if ndim == 1:
            dp, dw = curve_pull(inputs, seed, g, ss, ws)
        else:
            dp, dw = evaluate(*inputs, adjoint=(g, ss, ws))
        scatter = jax.vjp(gather, *xs[-2:])[1]
        points = scatter((dp, jnp.zeros_like(dw)))[0]
        weights = _scatter_weights(lambda a: scatter((jnp.zeros_like(dp), a))[1], dw, 0)
        return (*coords, points, weights)

    def weight_tangent(inputs, dw, shift):
        def weighted(w):
            return evaluate(*inputs[:-1], w, weight_rows=True)

        _, tangent, aux = jax.jvp(weighted, (inputs[-1],), (dw,), has_aux=True)
        if ndim == 2:
            return _shift_float(tangent, shift[..., None] - aux)
        slope, scale = _curve_contract(tangent, inputs[-2], aux, False)
        result = _shift_float(slope, shift[..., None, None] - scale)
        return result if output_ndim == 2 else result[..., 0, :]

    def push(xs, ts):
        inputs, ws, gather = support(xs)
        dp, dw = gather(*ts[-2:])
        dw, dws = _normalize(dw, ndim)
        result = evaluate(*inputs[:-2], dp, inputs[-1])
        result += weight_tangent(inputs, dw, ws - dws)
        for (slope, scale), t in zip(partials(inputs), ts[:-2], strict=True):
            direction, ds = _normalize(t, 0)
            direction = _expand(direction, output_ndim)
            product = jnp.where(direction != 0, slope * direction, 0)
            result += _shift_float(product, -scale - _expand(ds, output_ndim))
        return result

    return value, push, pull


def _device_eval(
    evaluate, backward, ok, axes, *args, directional=None, output_ndim=1, grid=None
):
    if args[-1] is not None:
        value, push, pull = _rational_rules(evaluate, axes, output_ndim)
        if grid:
            value, push, pull = grid(value, push, pull)
    else:
        args = args[:-1]

        def value(*xs):
            return evaluate(*xs, None)

        def pull(xs, g):
            return backward((*xs, None), g)[:-1]

        def push(xs, ts):
            inputs, tangents = (*xs, None), (*ts, None)
            if directional is not None:
                return directional(inputs, tangents)
            return jax.jvp(evaluate, inputs, tangents)[1]

    device = jax.custom_jvp(value)

    @device.defjvp
    def rule(primals, tangents):
        y = value(*primals)
        dy = _tangent.bind(
            *primals,
            *tangents,
            push=push,
            backward=pull,
            output=jax.core.ShapedArray(y.shape, y.dtype),
        )
        return y, dy

    return jnp.where(ok, device(*args), jnp.nan)


def _run_eval(
    evaluate,
    backward,
    axes,
    p,
    w,
    fallback,
    has_cpu,
    *,
    directional=None,
    output_ndim=1,
    grid=None,
):
    if not has_cpu:
        samples = []
        valid = _valid_controls(p, w)
        for x, knots, degree in axes:
            snapped, in_domain = _samples(x, knots, degree)
            samples.append(snapped)
            valid = valid & in_domain
        domains = tuple((knots, degree) for _, knots, degree in axes)
        return _device_eval(
            evaluate,
            backward,
            valid,
            domains,
            *samples,
            p,
            w,
            directional=directional,
            output_ndim=output_ndim,
            grid=grid,
        )

    args = (*(x for x, _, _ in axes), p, w)
    ok = jnp.all(jnp.abs(p) <= 2.0**12)
    if w is not None:
        ok = ok & jnp.all((w >= 2.0**-4) & (w <= 2.0**4))
    for x, knots, degree in axes:
        if not np.array_equal(knots.astype(x.dtype), knots):
            return fallback(*args)
        ok = ok & jnp.all((x >= knots[degree]) & (x <= knots[-degree - 1]))

    device = jax.custom_vjp(evaluate)

    def forward(*inputs):
        return evaluate(*inputs), inputs

    device.defvjp(forward, backward)
    return jax.lax.cond(_admit(jax.lax.stop_gradient(ok)), device, fallback, *args)


def _dispatch(u, p, w, knots, degree, order, fallback, has_cpu):
    if (
        (order or 0) > 3
        or not p.shape[-1]
        or any(t.dtype != u.dtype for t in (p, w) if t is not None)
        or not _supported_axis(knots, degree, p.shape[-2], u.dtype)
    ):
        return fallback(u, p, w)

    def evaluate(x, points, weights, *, weight_rows=False):
        return _evaluate(
            x,
            points,
            weights,
            knots,
            degree,
            order,
            local_weights=not has_cpu,
            weight_rows=weight_rows,
        )

    def backward(args, seed):
        # Transpose each component independently. Sharing the row adjoint
        # would round the low component away again before differentiating u.
        def component(part):
            return jax.vjp(
                lambda *xs: _evaluate(
                    *xs, knots, degree, order, part=part, local_weights=not has_cpu
                ),
                *args,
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

    return _run_eval(
        evaluate,
        backward,
        ((u, knots, degree),),
        p,
        w,
        fallback,
        has_cpu,
        output_ndim=1 if order is None else 2,
    )
