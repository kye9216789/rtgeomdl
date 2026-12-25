"""Local B-spline rows for validated, changing device parameters."""

import jax.numpy as jnp
import numpy as np


def _local_rows(x, knots, degree, order):
    """Local indices and derivatives at right ties and the final left span."""
    n = len(knots) - degree - 1
    last = np.searchsorted(knots, knots[n], side="left") - 1
    k = jnp.asarray(knots, dtype=x.dtype)
    span = jnp.minimum(jnp.searchsorted(k, x, side="right") - 1, int(last))
    rows = [jnp.ones_like(x[:, None])]
    zero = jnp.zeros_like(x[:, None])
    for d in range(1, degree + 1):
        # Every interval straddles the selected nonempty span, even at
        # full breaks. No zero denominator branch enters the transpose.
        idx = span[:, None] + jnp.arange(1 - d, 1)
        left, right = k[idx], k[idx + d]
        width = right - left
        lo = ((right - x[:, None]) / width) * rows[0]
        hi = ((x[:, None] - left) / width) * rows[0]
        new = [jnp.concatenate((lo, zero), 1) + jnp.concatenate((zero, hi), 1)]
        for row in rows[:order]:
            flux = row * (d / width)
            new.append(
                jnp.concatenate((zero, flux), 1) - jnp.concatenate((flux, zero), 1)
            )
        rows = new
    return span[:, None] + jnp.arange(-degree, 1), rows
