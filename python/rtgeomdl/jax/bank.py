"""Functional curve banks, basis rows and control parameterizations."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from rtgeomdl import _curve_transforms as transforms
from rtgeomdl._curve_math import curve_orders, curve_prefix

from ._dynamic_basis import (
    PreparedCurveKnots,
    _basis_orders,
    _index_dtype,
    _knot_data,
    _query_rows,
    _resident_curve,
    _work_dtype,
    prepare_curve_knots,
)


def input_map(x, lo, hi, mode="none"):
    """Map real inputs into an interval or pass them through unchanged."""
    dtype = _work_dtype(x)
    if mode == "none":
        return x
    return transforms.input_map(
        x.astype(dtype),
        jnp.asarray(lo, dtype),
        jnp.asarray(hi, dtype),
        mode,
        xp=jnp,
        sigmoid=jax.nn.sigmoid,
    )


def eval_curve_bank(
    u, ctrlpts, knots, degree, weights=None, *, order=None, input_map="none"
):
    """Evaluate one mapped parameter per curve along the final input axis."""
    if ctrlpts.ndim < 3 or not ctrlpts.shape[-3]:
        raise ValueError("expected ctrlpts[..., M, N, D] with M > 0")
    m = ctrlpts.shape[-3]
    if not u.ndim or u.shape[-1] not in (1, m):
        raise ValueError("expected u[..., 1 or M]")
    if weights is not None and weights.ndim > 1 and weights.shape[-2] not in (1, m):
        raise ValueError("expected weights[N] or weights[..., 1 or M, N]")
    return _resident_curve(
        u[..., None], ctrlpts, knots, degree, order, weights, bank=True, mode=input_map
    )


def make_curve_bank_fn(knots, degree, *, order=None, input_map="none"):
    """Prepare fixed knots once, keeping all trainable inputs caller-owned."""
    curve_orders(degree, 0 if order is None else order)
    if isinstance(knots, PreparedCurveKnots):
        if knots.degree != degree or isinstance(knots.K, jax.core.Tracer):
            raise ValueError("expected concrete plan with matching degree")
        plan = knots
    else:
        dtype = (
            _work_dtype(knots)
            if isinstance(knots, jax.Array)
            else jnp.asarray(0.0).dtype
        )
        plan = prepare_curve_knots(knots, degree, dtype=dtype)
    if plan.K.ndim > 2:
        raise ValueError("expected knots[L] or knots[M, L]")

    def evaluate(u, ctrlpts, weights=None):
        return eval_curve_bank(
            u, ctrlpts, plan, degree, weights, order=order, input_map=input_map
        )

    return evaluate


def bspline_basis(
    u, knots, degree, *, order=None, format="local", layout="queries", input_map="none"
):
    """Return right-tied spans and local rows, or dense rows over all controls."""
    depth = 0 if order is None else order
    _basis_orders(degree, depth)
    if layout not in ("queries", "bank") or format not in ("local", "dense"):
        raise ValueError("expected queries or bank layout and local or dense format")
    if not u.ndim:
        raise ValueError("expected at least one query axis")
    k, last, valid = _knot_data(knots, degree, u)
    if layout == "bank":
        if (
            k.ndim > 2
            or not u.shape[-1]
            or (k.ndim == 2 and (not k.shape[0] or u.shape[-1] not in (1, k.shape[0])))
        ):
            raise ValueError(
                "expected bank queries[..., 1 or M] with shared or per-curve knots"
            )
        u = u[..., None]
    n = k.shape[-1] - degree - 1
    prefix = curve_prefix(u.shape, (n, 1), k.shape, None, degree)
    _index_dtype(*prefix, u.shape[-1])
    columns, rows, valid = _query_rows(u, k, last, degree, depth, valid, input_map)
    if layout == "bank":
        columns, rows, valid = columns.squeeze(-2), rows.squeeze(-3), valid.squeeze(-1)
    if format == "dense":
        dense = jnp.zeros((*rows.shape[:-1], n), rows.dtype)
        axes = jnp.ix_(*(jnp.arange(i, dtype=_index_dtype(i)) for i in rows.shape))
        rows = dense.at[(*axes[:-1], columns[..., None, :])].set(rows)
    rows = jnp.where(valid[..., None, None], rows, jnp.nan)
    if order is None:
        rows = rows.squeeze(-2)
    return (columns[..., -1], rows) if format == "local" else rows


def _wide(theta):
    dtype = _work_dtype(theta)
    if theta.ndim < 2 or not theta.shape[-2] or not theta.shape[-1]:
        raise ValueError("expected theta[..., N, D] with N, D > 0")
    return theta.astype(jnp.float64 if jax.config.jax_enable_x64 else dtype)


def monotone_control_points(theta, *, decreasing=False, min_step=0.0):
    """Integrate signed softplus steps along the control axis."""
    wide = _wide(theta)
    if not isinstance(min_step, jax.Array) and (
        not math.isfinite(min_step) or min_step < 0
    ):
        raise ValueError("min_step must be finite and nonnegative")
    valid = jnp.isfinite(min_step) & (min_step >= 0)
    result = transforms.monotone_control_points(
        wide,
        decreasing=decreasing,
        min_step=jnp.where(valid, min_step, 0.0),
        softplus=jax.nn.softplus,
        cat=jnp.concatenate,
        cumsum=jnp.cumsum,
        xp=jnp,
    )
    return jnp.where(valid, result.astype(theta.dtype), jnp.nan)


def bounded_control_points(theta, low, high):
    """Interpolate between finite bounds with a sigmoid."""
    wide = _wide(theta)
    limit = jnp.finfo(theta.dtype).max
    if not isinstance(low, jax.Array) and not isinstance(high, jax.Array):
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ValueError("expected finite low < high")
        if max(abs(low), abs(high)) > limit:
            raise ValueError("bounds must be representable")
    valid = (low >= -limit) & (high <= limit) & (low < high)
    result = transforms.bounded_control_points(
        wide,
        jnp.where(valid, low, 0.0),
        jnp.where(valid, high, 1.0),
        sigmoid=jax.nn.sigmoid,
        xp=jnp,
    )
    return jnp.where(valid, result.astype(theta.dtype), jnp.nan)


def _convex_interiors(k, degree):
    start = k[..., : 1 - degree]
    interior = (start > k[..., degree, None]) & (start < k[..., -degree - 1, None])
    return ~(interior & (start == k[..., degree - 1 :])).any(-1)


def convex_control_points(theta, knots, degree, *, concave=False):
    """Integrate a monotone polynomial hodograph on a nonuniform knot vector."""
    curve_orders(degree)
    if degree < 2:
        raise ValueError("convex controls require degree >= 2")
    wide = _wide(theta)
    k, _, valid = _knot_data(knots, degree, theta)
    if theta.shape[-2] + degree + 1 != k.shape[-1]:
        raise ValueError("control count does not match knots")
    if jnp.broadcast_shapes(theta.shape[:-2], k.shape[:-1]) != theta.shape[:-2]:
        raise ValueError("knot prefix must broadcast to controls")
    if (
        not isinstance(knots, (PreparedCurveKnots, jax.Array))
        and not _convex_interiors(np.asarray(knots, dtype=k.dtype), degree).all()
    ):
        raise ValueError("interior knot multiplicity must be <= degree - 1")
    valid = valid & _convex_interiors(k, degree)
    result = transforms.convex_control_points(
        wide,
        k.astype(wide.dtype),
        degree,
        concave=concave,
        softplus=jax.nn.softplus,
        cat=jnp.concatenate,
        cumsum=jnp.cumsum,
        xp=jnp,
    )
    return jnp.where(valid[..., None, None], result.astype(theta.dtype), jnp.nan)
