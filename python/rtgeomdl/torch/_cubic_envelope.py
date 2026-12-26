"""One compensated Newton correction for large cubic distance cotangents."""

from fractions import Fraction
from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=8)
def _basis(knots, device, stream):
    # Piecewise power coefficients about each left knot. Keep the low
    # part of each constant too, since extraction error precedes Newton.
    k = list(map(Fraction, np.frombuffer(knots, np.float64).tolist()))
    tables = []
    for span in range(3, len(k) - 4):
        rows = [[Fraction(i == span)] for i in range(len(k) - 1)]
        for d in range(1, 4):
            result = []
            for i in range(len(rows) - 1):
                a = [Fraction(0)] * (d + 1)
                for j, sign in ((i, 1), (i + 1, -1)):
                    width = k[j + d] - k[j]
                    if width:
                        origin = k[j] if sign == 1 else k[j + d]
                        for m, c in enumerate(rows[j]):
                            a[m] += sign * (k[span] - origin) * c / width
                            a[m + 1] += sign * c / width
                result.append(a)
            rows = result
        tables.append(rows[span - 3 : span + 1])
    a = np.asarray(tables, dtype=object)
    hi = a.astype(float)
    lo = (a - np.vectorize(Fraction, otypes=[object])(hi)).astype(float)
    return tuple(
        torch.tensor(t, device=device)
        for t in (hi, lo, np.frombuffer(knots, np.float64))
    )


def _add(a, b):
    x, y = a
    u, v = b
    s = x + u
    t = s - x
    e = ((x - (s - t)) + (u - t)) + (y + v)
    z = s + e
    return z, (s - z) + e


def _mul(a, b):
    # Dekker product for bounded geometric factors only, never the seed.
    x, y = a
    u, v = b
    p = x * u
    s, t = 134217729 * x, 134217729 * u
    h, k = s - (s - x), t - (t - u)
    low, m = x - h, u - k
    e = (((h * k - p) + h * m) + low * k) + low * m + (x * v + y * u)
    return p, e


def _sum(pair, axis):
    items = list(zip(*(z.unbind(axis) for z in pair)))
    total = items[0]
    for b in items[1:]:
        total = _add(total, b)
    return total


def distance_dot(knots, x, points, w, u, tangent, h, width, active):
    """Compute (C-X) dot (P_i-C) before scaling, on the selected branch."""
    stream = torch.cuda.current_stream(u.device).cuda_stream if u.is_cuda else 0
    hi, lo, k = _basis(knots.tobytes(), u.device, stream)
    span = torch.searchsorted(k[4:-4], u.contiguous(), right=True)

    # index_select avoids CPU synchronization on CUDA.
    def take(a, i):
        return a.index_select(0, i.flatten()).unflatten(0, i.shape)

    z = _add((u[..., None], 0), (-take(k[3:], span)[..., None], 0))
    coeff = list(zip(*(take(t, span).unbind(-1) for t in (hi, lo))))
    b = coeff[-1]
    for c in reversed(coeff[:-1]):
        b = _add(_mul(b, z), c)
    idx = span[..., None] + torch.arange(4, device=u.device)
    local = w.expand(*u.shape[:-1], -1).gather(-1, idx.flatten(-2)).view_as(idx)
    b = _mul(b, (local, 0))
    mass = _sum(b, -1)
    delta = _add((points.unsqueeze(-3), 0), (-x.unsqueeze(-2), 0))
    offsets = tuple(
        t.expand(*u.shape, *points.shape[-2:]).gather(
            -2, idx[..., None].expand(*idx.shape, t.size(-1))
        )
        for t in delta
    )
    num = _sum(_mul(tuple(t[..., None] for t in b), offsets), -2)
    r = num[0] / mass[0][..., None]
    err = _add(num, _mul(tuple(t[..., None] for t in mass), (-r, 0)))
    residual = (r, (err[0] + err[1]) / mass[0][..., None])
    # Derivative row evaluated at the same parameter, in global units.
    db = _mul(coeff[3], (torch.full_like(z[0], 3), 0))
    db = _add(_mul(db, z), _add(coeff[2], coeff[2]))
    db = _mul(_add(_mul(db, z), coeff[1]), (local, 0))
    centered = _add(offsets, tuple(-t.unsqueeze(-2) for t in residual))
    vel = _sum(_mul(tuple(t[..., None] for t in db), centered), -2)
    g = _sum(_mul(vel, residual), -1)
    step = ((g[0] + g[1]) * width / (mass[0] * h)).masked_fill(active, 0)
    residual = _add(residual, (-step[..., None] * tangent, 0))
    centered = _add(delta, tuple(-t.unsqueeze(-2) for t in residual))
    dot = _sum(_mul(centered, tuple(t.unsqueeze(-2) for t in residual)), -1)
    return dot[0] + dot[1], residual


def split_normal(residual, point, gain, squared, refine):
    """Remove one matching signed envelope before the implicit transpose.

    A regular foot has zero normal motion from a parameter change. At a
    pinned endpoint the parameter is fixed. Keep the actual rounded seed
    difference, including its tangential part, even for a near match.
    """
    if squared:
        direction = tuple(2 * v for v in residual)
    else:
        norm2 = _sum(_mul(residual, residual), -1)
        length = norm2[0].sqrt()
        diff = _add(norm2, _mul((-length, 0), (length, 0)))
        low = (diff[0] + diff[1]) / (2 * length)
        unit = residual[0] / length[..., None]
        err = _add(residual, _mul((-unit, 0), (length[..., None], low[..., None])))
        direction = unit, (err[0] + err[1]) / length[..., None]

    # Scale by a power of two so the compensated product never splits
    # an extreme seed and the sum of reinforcing seeds need not fit.
    mantissa, exponent = torch.frexp(gain.double().unsqueeze(-1))
    scale = torch.ldexp(torch.ones_like(mantissa), (exponent - 1).clamp_min(0))
    env = _mul(direction, (2 * mantissa, 0))
    scaled = point / scale
    sign = torch.where((scaled * env[0]).sum(-1, keepdim=True) < 0, -1.0, 1.0)
    diff = _add((scaled, 0), tuple(-sign * v for v in env))
    remainder = diff[0] + diff[1]
    # Restrict reassociation to seeds matching to at least half the
    # significand. This is a routing test, not a zeroing tolerance.
    close = remainder.abs().amax(-1, keepdim=True) <= (
        torch.finfo(point.dtype).eps ** 0.5 * env[0].abs().amax(-1, keepdim=True)
    )
    use = refine[..., None] & close
    return torch.where(use, remainder * scale, point), torch.where(use, sign, 0.0)
