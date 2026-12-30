import math
from fractions import Fraction
from numbers import Integral

import numpy as np


def _exact_knot(value):
    if isinstance(value, (bool, np.bool_, np.timedelta64)):
        raise TypeError("expected real knots")
    if isinstance(value, Integral):
        return Fraction(int(value))
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(value):
            raise ValueError("expected finite knots")
        return Fraction(*value.as_integer_ratio())
    if isinstance(value, Fraction):
        return value
    raise TypeError("expected real knots")


def host_knots(knots, degree, dtype):
    raw = knots if isinstance(knots, np.ndarray) else np.asarray(knots, dtype=object)
    if raw.dtype.kind not in "iufO":
        raise TypeError("expected real knots")
    if degree < 0 or not raw.ndim or raw.shape[-1] < 2 * degree + 2:
        raise ValueError("insufficient knots")
    exact = np.fromiter((_exact_knot(v) for v in raw.flat), dtype=object, count=raw.size)
    exact = exact.reshape(raw.shape)
    strict = exact[..., 1:] > exact[..., :-1]
    if (
        np.any(exact[..., 1:] < exact[..., :-1])
        or np.any(exact[..., degree + 1:] <= exact[..., :-degree - 1])
        or np.any(exact[..., degree] >= exact[..., -degree - 1])
    ):
        raise ValueError("invalid knots or knot multiplicity")
    with np.errstate(over="ignore", invalid="ignore"):
        try:
            k = raw.astype(dtype)
        except OverflowError as exc:
            raise ValueError("unrepresentable knots") from exc
        if (
            not np.isfinite(k).all()
            or not np.array_equal(strict, k[..., 1:] > k[..., :-1])
            or (degree and not np.isfinite(k[..., degree:] - k[..., :-degree]).all())
        ):
            raise ValueError("invalid knots or unrepresentable knot spans")
    return k


def curve_orders(degree, order=0):
    for name, value, minimum in (("degree", degree, 1), ("order", order, 0)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")


def curve_prefix(u, points, knots, weights, degree):
    if not u or len(points) < 2 or not knots:
        raise ValueError("expected u[..., Q], ctrlpts[..., N, D], knots[..., L]")
    n, dim = points[-2:]
    if n <= degree or not dim or knots[-1] != n + degree + 1:
        raise ValueError("expected N > degree, D > 0 and L = N + degree + 1")
    prefixes = [u[:-1], points[:-2], knots[:-1]]
    if weights is not None:
        if weights[-1:] != (n,):
            raise ValueError("expected weights[..., N]")
        prefixes.append(weights[:-1])
    rank = max(map(len, prefixes))
    result = [1] * rank
    for prefix in prefixes:
        for axis, size in enumerate(prefix, rank - len(prefix)):
            if size != 1:
                if result[axis] not in (1, size):
                    raise ValueError("curve prefixes cannot broadcast")
                result[axis] = size
    return tuple(result)


def prefix_indices(prefix, rank, arange):
    return tuple(
        arange(size).reshape((size,) + (1,) * (rank - axis + 1))
        for axis, size in enumerate(prefix, rank - len(prefix))
    )


def local_rows(x, window, degree, order, *, zero, cat, stack):
    rows = [1 + zero]
    for d in range(1, degree + 1):
        lo = window[..., degree - d : degree]
        hi = window[..., degree : degree + d]
        width = hi - lo
        left = rows[0] * ((hi - x) / width)
        right = rows[0] * ((x - lo) / width)
        updated = [cat((left, zero), -1) + cat((zero, right), -1)]
        for j in range(1, min(d, order) + 1):
            flux = d * rows[j - 1] / width
            updated.append(cat((zero, flux), -1) - cat((flux, zero), -1))
        rows = updated
    if order > degree:
        rows.extend([rows[0] * 0] * (order - degree))
    return stack(rows, -2)


def rational_rows(rows, weights, *, xp, arange, leibniz):
    numerator = rows * weights[..., None, :]
    denominator = xp.sum(numerator, -1)
    result = leibniz(numerator, denominator, rows.shape[-2] - 1)
    if rows.shape[-2] == 1:
        return result
    anchor = xp.argmax(result[..., 0, :], -1)
    dominant = arange(rows.shape[-1]) == anchor[..., None, None]
    peers = xp.where(dominant, 0.0, result[..., 1:, :])
    derivatives = xp.where(dominant, -xp.sum(peers, -1)[..., None], peers)
    return xp.concatenate((result[..., :1, :], derivatives), -2)
