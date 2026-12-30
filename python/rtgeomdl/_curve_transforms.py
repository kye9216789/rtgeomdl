import math


def _clamp(x, lo, hi, where):
    return where(x < lo, lo, where(x > hi, hi, x))


def _interpolate(t, lo, hi, where):
    return _clamp((1 - t) * lo + t * hi, lo, hi, where)


def input_map(x, lo, hi, mode="none", *, xp, sigmoid):
    where = xp.where
    if mode == "none":
        return x
    interval = (hi > lo) & xp.isfinite(hi - lo)
    valid = interval & ~xp.isnan(x)
    lo, hi = where(interval, lo, 0.0), where(interval, hi, 1.0)
    if mode == "clamp":
        y = _clamp(x, lo, hi, where)
    elif callable(mode):
        t = mode(where(xp.isnan(x), 0.0, x))
        if t.shape != x.shape:
            raise ValueError("input map must preserve shape")
        valid = valid & (t >= 0) & (t <= 1)
        y = _interpolate(t, lo, hi, where)
    else:
        a = where(xp.isfinite(x), x, 0.0)
        if mode == "sigmoid":
            t = sigmoid(a)
        elif mode == "tanh":
            t = (1 + xp.tanh(a)) / 2
        elif mode in ("atan", "real.arctan", "real.rational"):
            tail = xp.abs(a) > 1
            small = where(tail, 0.0, a)
            inv = 1 / where(tail, a, 1.0)
            if mode == "real.rational":
                ratio = where(
                    tail,
                    xp.sign(a) / xp.sqrt(1 + inv * inv),
                    small / xp.sqrt(1 + small * small),
                )
                t = (1 + ratio) / 2
            else:
                angle = where(
                    tail, xp.sign(a) * (math.pi / 2) - xp.atan(inv), xp.atan(small)
                )
                t = 0.5 + angle / math.pi
        elif mode == "nonneg.rational":
            valid = valid & (x >= 0)
            a = where(a >= 0, a, 0.0)
            small = where(a <= 1, a, 0.0)
            t = where(a <= 1, small / (1 + small), 1 - 1 / (1 + a))
        else:
            raise ValueError(f"unknown input map {mode!r}")
        t = where(x == math.inf, 1.0, where(x == -math.inf, 0.0, t))
        y = _interpolate(t, lo, hi, where)
    return where(valid, y, math.nan)


def _integrate(start, increments, cat, cumsum):
    return cat((start, start + cumsum(increments, -2)), -2)


def _monotone(
    theta, *, decreasing=False, min_step=0.0, softplus, cat, cumsum
):
    steps = softplus(theta[..., 1:, :]) + min_step
    return _integrate(theta[..., :1, :], -steps if decreasing else steps, cat, cumsum)


def _mask_prefix(valid, result, xp):
    prefix_valid = xp.cumsum(~valid, -2, dtype=xp.int32) == 0
    return xp.where(prefix_valid, result, math.nan)


def monotone_control_points(theta, *, xp, **kwargs):
    valid = xp.isfinite(theta)
    result = _monotone(xp.where(valid, theta, 0.0), **kwargs)
    return _mask_prefix(valid, result, xp)


def bounded_control_points(theta, low, high, *, sigmoid, xp):
    valid = xp.isfinite(theta)
    t = sigmoid(xp.where(valid, theta, 0.0))
    return xp.where(valid, _interpolate(t, low, high, xp.where), math.nan)


def convex_control_points(
    theta, knots, degree, *, concave=False, softplus, cat, cumsum, xp
):
    valid = xp.isfinite(theta)
    theta = xp.where(valid, theta, 0.0)
    v = _monotone(
        theta[..., 1:, :], decreasing=concave, softplus=softplus, cat=cat, cumsum=cumsum
    )
    widths = knots[..., degree + 1 : -1] - knots[..., 1 : -degree - 1]
    result = _integrate(theta[..., :1, :], v * (widths[..., None] / degree), cat, cumsum)
    return _mask_prefix(valid, result, xp)
