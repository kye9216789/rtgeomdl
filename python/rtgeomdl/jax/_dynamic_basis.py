"""Local spline rows for changing queries and constant knot vectors."""

from dataclasses import dataclass
from functools import partial
from numbers import Integral

import jax
import jax.numpy as jnp
import numpy as np

from rtgeomdl import _curve_math as math_rows
from rtgeomdl import _curve_transforms as transforms

from ._common import _accum_jax_dtype, _promote_jax_dtype
from .layers import _leibniz_derivs_jax, _normalize_weights_jax


@partial(
    jax.tree_util.register_dataclass, data_fields=["K", "last"], meta_fields=["degree"]
)
@dataclass(frozen=True)
class PreparedCurveKnots:
    K: jax.Array
    last: jax.Array
    degree: int


def _basis_orders(degree, order=0):
    if isinstance(degree, bool) or not isinstance(degree, Integral) or degree < 0:
        raise ValueError("basis degree must be a nonnegative integer")
    math_rows.curve_orders(1, order)


def _index_dtype(*sizes):
    if max(sizes) <= np.iinfo(np.int32).max:
        return np.int32
    if not jax.config.jax_enable_x64:
        raise OverflowError("curve axis requires 64-bit JAX indexing")
    return np.int64


def _work_dtype(*inputs):
    devices = set()
    for a in inputs:
        if a is None:
            continue
        if a.dtype not in (jnp.float16, jnp.bfloat16, jnp.float32, jnp.float64):
            raise TypeError("expected real floating arrays")
        if (
            isinstance(a, jax.Array)
            and not isinstance(a, jax.core.Tracer)
            and a.committed
        ):
            devices.add(frozenset(a.devices()))
    if len(devices) > 1:
        raise ValueError("expected arrays on the same device")
    return _accum_jax_dtype(_promote_jax_dtype(*inputs))


def _valid_knots(k, degree, xp):
    valid = xp.isfinite(k).all(-1)
    valid &= (k[..., 1:] >= k[..., :-1]).all(-1)
    valid &= (k[..., degree + 1 :] > k[..., : -degree - 1]).all(-1)
    valid &= k[..., degree] < k[..., -degree - 1]
    if degree:
        valid &= xp.isfinite(k[..., degree:] - k[..., :-degree]).all(-1)
    return valid


def prepare_curve_knots(knots, degree, *, dtype, device=None):
    """Validate concrete knots in work precision and place a read-only plan."""
    _basis_orders(degree)
    if dtype not in (jnp.float32, jnp.float64):
        raise TypeError("plan dtype must be float32 or float64")
    if dtype == jnp.float64 and not jax.config.jax_enable_x64:
        raise ValueError("float64 plans require JAX_ENABLE_X64=1")
    if isinstance(knots, jax.core.Tracer):
        raise TypeError("prepare concrete knots outside jit")
    if isinstance(knots, jax.Array):
        _work_dtype(knots)
        if device is None and len(knots.devices()) == 1:
            device = next(iter(knots.devices()))
    raw = np.asarray(knots)
    if raw.dtype.kind not in "iuf" and raw.dtype != jnp.bfloat16:
        raise TypeError("expected real knots")
    if not raw.ndim or raw.shape[-1] < 2 * degree + 2:
        raise ValueError("insufficient knots")
    index = _index_dtype(*raw.shape)
    with np.errstate(over="ignore", invalid="ignore"):
        k = raw.astype(dtype)
        valid = _valid_knots(k, degree, np)
    if (
        not valid.all()
        or np.any((raw[..., 1:] > raw[..., :-1]) != (k[..., 1:] > k[..., :-1]))
        or np.any(raw[..., 1:] < raw[..., :-1])
    ):
        raise ValueError("invalid knots or unrepresentable knot spans")
    last = (k < k[..., -degree - 1, None]).sum(-1, dtype=index) - 1
    with jax.ensure_compile_time_eval():
        return PreparedCurveKnots(
            jax.device_put(k, device), jax.device_put(last, device), int(degree)
        )


@jax.custom_jvp
def _constant_knots(k):
    return k


@_constant_knots.defjvp
def _reject_knot_tangent(primals, tangents):
    raise ValueError("knots must be constant")


def _knot_data(knots, degree, *arrays):
    raw = isinstance(knots, jax.Array)
    dtype = _work_dtype(*arrays, knots if raw else None)
    if not raw and not isinstance(knots, PreparedCurveKnots):
        knots = prepare_curve_knots(knots, degree, dtype=dtype)
    if isinstance(knots, PreparedCurveKnots):
        _work_dtype(*arrays, knots.K)
        if knots.degree != degree or knots.K.dtype != dtype:
            raise ValueError("knot plan degree and dtype must match the evaluation")
        return _constant_knots(knots.K), knots.last, True
    if not knots.ndim or knots.shape[-1] < 2 * degree + 2:
        raise ValueError("insufficient knots")
    index = _index_dtype(*knots.shape)
    k = _constant_knots(knots).astype(dtype)
    valid = _valid_knots(k, degree, jnp)
    k = jnp.where(valid[..., None], k, jnp.arange(k.shape[-1], dtype=dtype))
    last = (k < k[..., -degree - 1, None]).sum(-1, dtype=index) - 1
    return k, last, valid


def _indices(prefix, rank):
    return math_rows.prefix_indices(
        prefix, rank, lambda n: jnp.arange(n, dtype=_index_dtype(n))
    )


def _query_window(x, k, last, degree):
    search = partial(jnp.searchsorted, side="right")
    rank = x.ndim - 1
    if k.ndim > 1:
        vectors = jnp.squeeze(
            k, axis=tuple(i for i, n in enumerate(k.shape[:-1]) if n == 1)
        )
        for size in reversed((1,) * (rank - k.ndim + 1) + k.shape[:-1]):
            search = jax.vmap(search, in_axes=(None if size == 1 else 0, 0))
    else:
        vectors = k
    span = search(vectors, jax.lax.stop_gradient(x)) - 1
    span = jnp.clip(span, degree, last[..., None])
    columns = span[..., None] + jnp.arange(-degree, 1, dtype=span.dtype)
    offsets = span[..., None] + jnp.arange(1 - degree, degree + 1, dtype=span.dtype)
    return columns, k[_indices(k.shape[:-1], rank) + (offsets,)]


def _rows(x, window, degree, order):
    x = x[..., None]
    return math_rows.local_rows(
        x, window, degree, order, zero=0 * x, cat=jnp.concatenate, stack=jnp.stack
    )


def _local_rows(x, knots, degree, order):
    """Legacy local indices and polynomial rows through the degree."""
    last = np.searchsorted(knots, knots[-degree - 1], side="left") - 1
    columns, window = _query_window(
        x, jnp.asarray(knots, x.dtype), np.asarray(last, np.int32), degree
    )
    rows = _rows(x, window, degree, min(order, degree))
    return columns, [rows[..., j, :] for j in range(rows.shape[-2])]


def _query_rows(
    u, k, last, degree, order, valid, mode, weights=None, *, compensated=False
):
    lo, hi = k[..., degree, None], k[..., -degree - 1, None]
    x = transforms.input_map(
        u.astype(k.dtype), lo, hi, mode, xp=jnp, sigmoid=jax.nn.sigmoid
    )
    valid = jnp.asarray(valid)[..., None] & jnp.isfinite(x) & (x >= lo) & (x <= hi)
    x = jnp.where(valid, x, 0.0)
    columns, window = _query_window(x, k, last, degree)
    if weights is not None:
        indices = _indices(weights.shape[:-1], x.ndim - 1)
        w = weights.astype(k.dtype)[indices + (columns,)]
        w = _normalize_weights_jax(jnp.where(valid[..., None], w, 1.0), -1)
        valid &= (jnp.isfinite(w) & (w > 0)).all(-1)
        w = jnp.where(valid[..., None], w, 1.0)
        x = jnp.where(valid, x, 0.0)
    dummy = (jnp.arange(2 * degree) >= degree).astype(k.dtype)
    window = jnp.where(valid[..., None], window, dummy)
    if compensated:
        x = jnp.broadcast_to(x[..., None], (*x.shape, 2))
        window = window[..., None, :]
        if weights is not None:
            w = jnp.broadcast_to(w[..., None, :], (*w.shape[:-1], 2, w.shape[-1]))
    rows = _rows(x, window, degree, order)
    if weights is not None:
        rows = math_rows.rational_rows(
            rows, w, xp=jnp, arange=jnp.arange, leibniz=_leibniz_derivs_jax
        )
    return columns, rows, valid


def _contract_rows(rows, points):
    anchor = jnp.argmax(rows[..., 0, 0, :], axis=-1, keepdims=True)
    origin = jax.lax.stop_gradient(
        jnp.take_along_axis(points, anchor[..., None], axis=-2)
    )
    barrier = jax.lax.optimization_barrier
    offsets = barrier(points - origin)
    virtual = barrier(points - offsets)
    residual = jax.lax.stop_gradient(
        (points - barrier(offsets + virtual)) + (virtual - origin)
    )

    deltas = jnp.stack((offsets, residual), axis=-3)
    parts = jnp.sum(rows[..., None] * deltas[..., None, :, :], axis=-2)
    values = parts.sum(-3)
    return jnp.concatenate((values[..., :1, :] + origin, values[..., 1:, :]), axis=-2)


def _resident_curve(
    u, ctrlpts, knots, degree, order, weights, *, bank=False, mode="none"
):
    depth = 0 if order is None else order
    math_rows.curve_orders(degree, depth)
    k, last, valid = _knot_data(knots, degree, u, ctrlpts, weights)
    if bank and (k.ndim > 2 or (k.ndim == 2 and k.shape[0] != ctrlpts.shape[-3])):
        raise ValueError("expected knots[L] or knots[M, L]")
    prefix = math_rows.curve_prefix(
        u.shape,
        ctrlpts.shape,
        k.shape,
        None if weights is None else weights.shape,
        degree,
    )
    _index_dtype(*prefix, u.shape[-1])
    if 0 in prefix or not u.shape[-1]:
        shape = (*prefix, u.shape[-1], depth + 1, ctrlpts.shape[-1])
        values = jnp.empty(shape, dtype=k.dtype)
    else:
        valid = valid & jnp.isfinite(ctrlpts).all((-1, -2))
        if weights is not None:
            valid &= (jnp.isfinite(weights) & (weights > 0)).all(-1)
        columns, rows, valid = _query_rows(
            u, k, last, degree, depth, valid, mode, weights, compensated=True
        )
        indices = _indices(ctrlpts.shape[:-2], len(prefix))
        points = ctrlpts.astype(k.dtype)[indices + (columns,)]
        mask = valid[..., None, None]
        values = _contract_rows(rows, jnp.where(mask, points, 0.0))
        values = jnp.where(mask, values, jnp.nan)
    if bank:
        values = values.squeeze(-3)
    return values[..., 0, :] if order is None else values
