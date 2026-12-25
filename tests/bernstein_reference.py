"""Exact single-span value and first-order VJP controls. See CONTRIBUTING.md."""

from fractions import Fraction
from math import comb, isfinite

import numpy as np


def _basis(degree, params):
    return np.array(
        [
            [comb(degree, i) * u**i * (1 - u) ** (degree - i) for i in range(degree + 1)]
            for u in params
        ],
        dtype=object,
    )


def curve_reference(controls, weights, params, seed, *, dynamic):
    """Yield (operation, exact result, absolute term scale, depth) in leaf order.

    Pass already quantized binary values as float64 arrays. The curve is a
    single Bézier span on [0,1] with optional strictly positive weights.
    """
    exact = np.vectorize(Fraction, otypes=[object])
    controls, params, seed = map(exact, (controls, params, seed))
    n, d = controls.shape
    p, m = n - 1, len(params)
    rational = weights is not None
    weights = exact(weights) if rational else np.full(n, Fraction(1), dtype=object)
    if p < 1 or weights.shape != (n,) or params.shape != (m,) or seed.shape != (m, d):
        raise ValueError("expected controls (p+1,d), weights (p+1,), params (m,), seed (m,d)")
    if not m or min(params) < 0 or max(params) > 1 or min(weights) <= 0:
        raise ValueError("expected nonempty unit-interval parameters and positive weights")

    basis = _basis(p, params)
    denom = (basis @ weights)[:, None]
    rows = basis * weights / denom
    value = rows @ controls
    magnitude = rows @ abs(controls)
    b = 4 * p + 1
    h = b + 2 * n + 5
    q = 2 * h + 2
    yield "value", value, magnitude, q if rational else b + 2 * n
    yield (
        "controls",
        rows.T @ seed,
        rows.T @ abs(seed),
        h + b + 2 * m + 6 if rational else b + 2 * m,
    )

    if rational:
        # dC_j/dw_i = B_ji (P_i - C_j) / W_j. Bound both terms before cancellation.
        transpose = (basis / denom).T
        grad = ((transpose @ seed) * controls).sum(1) - transpose @ (seed * value).sum(1)
        scale = ((transpose @ abs(seed)) * abs(controls)).sum(1)
        scale += transpose @ (abs(seed) * magnitude).sum(1)
        yield "weights", grad, scale, q + h + b + 2 * m + 2 * d + 8

    if dynamic:
        lower = _basis(p - 1, params)
        left = np.pad(lower, ((0, 0), (1, 0)))
        right = np.pad(lower, ((0, 0), (0, 1)))
        derivative = p * (left - right) * weights / denom
        envelope = p * (left + right) * weights / denom
        tangent = derivative @ controls
        scale = envelope @ abs(controls)
        if rational:
            tangent -= derivative.sum(1)[:, None] * value
            scale += envelope.sum(1)[:, None] * magnitude
        depth = q + h + b + 2 * n + 2 * d + 8 if rational else b + 2 * n + 2 * d + 3
        yield "params", (seed * tangent).sum(1), (abs(seed) * scale).sum(1), depth


def component_budget(ref, scale, depth, acc, target):
    """Return exact tolerance and diagnostic class. acc and target are finfo objects."""
    ku = depth * Fraction(acc.eps) / 2
    if not 0 < ku < 1:
        raise ValueError("gamma requires 0 < depth * unit roundoff < 1")
    error = ku * scale / (1 - ku)
    magnitude = abs(ref)
    # Keep the frozen binary64 reference allowance, even with exact comparisons.
    tolerance = error + magnitude * Fraction(1, 2**53)
    if acc.eps != target.eps:
        tolerance += Fraction(target.eps) / 2 * (magnitude + error + Fraction(target.tiny))
    if magnitude > Fraction(target.max):
        status = "overflow"
    elif 0 < magnitude < Fraction(max(acc.tiny, target.tiny)):
        status = "tiny"
    elif 0 < magnitude <= error:
        status = "unresolved"
    elif not magnitude:
        status = "cancel-zero" if scale else "structural-zero"
    else:
        status = "normal"
    return tolerance, status


def check_component(actual, ref, scale, depth, acc, target):
    """Check a normal-range component and return exact error and tolerance for diagnostics."""
    tolerance, status = component_budget(ref, scale, depth, acc, target)
    assert isfinite(actual), f"nonfinite result {actual} ({status})"
    assert status not in {"overflow", "tiny"}, f"range-sensitive reference ({status})"
    error = abs(Fraction(actual) - ref)
    assert error <= tolerance, (
        f"{status}: error={float(error):.17g} > tolerance={float(tolerance):.17g}, "
        f"{actual=}, ref={float(ref):.17g}, {depth=}"
    )
    return error, tolerance
