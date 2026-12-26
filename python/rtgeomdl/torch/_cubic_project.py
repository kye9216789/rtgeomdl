"""Bounded stationary-point search for C2 piecewise cubic rational curves."""

from functools import lru_cache
from math import comb

import numpy as np
import torch

from rtgeomdl._core import ders_basis_funs


def _product(m, n):
    # Bernstein coefficients of products, flattened in factor order.
    a = np.zeros(((m + 1) * (n + 1), m + n + 1))
    for i in range(m + 1):
        for j in range(n + 1):
            a[i * (n + 1) + j, i + j] = comb(m, i) * comb(n, j) / comb(m + n, i + j)
    return a


@lru_cache(maxsize=8)
def _prepare(raw, device, stream):
    # Cache only static knots and launch-stream-local operators.
    k = np.frombuffer(raw, np.float64)
    n = len(k) - 4
    if not (
        np.all(k[:4] == 0)
        and np.all(k[-4:] == 1)
        and np.all(np.diff(k[3:-3]) >= 1 / 128)
    ):
        return None
    pieces = []
    intervals = []
    for span in range(3, n):
        width = (k[span + 1] - k[span]) / 4
        for j in range(4):
            a = k[span] + j * width
            b = a + width
            lo, dlo = ders_basis_funs(span, a, 3, 1, k)
            hi, dhi = ders_basis_funs(span, b, 3, 1, k)
            block = np.zeros((4, n))
            block[:, span - 3 : span + 1] = [
                lo,
                lo + width * dlo / 3,
                hi - width * dhi / 3,
                hi,
            ]
            pieces.append(block)
            intervals.append([a, width])
    power = np.zeros((9, 9))
    for i in range(9):
        for j in range(i, 9):
            power[i, j] = comb(8, i) * comb(8 - i, j - i) * (-1) ** (j - i)
    return tuple(
        torch.tensor(np.asarray(x), device=device)
        for x in (pieces, intervals, _product(2, 3), _product(3, 5), power)
    )


def cubic_origin(p, row):
    # A maximal rational basis coefficient selects a control on the
    # current span, including at clamped endpoints. Reuse this choice
    # when forming the weight pullback on broadcast geometries.
    indices = row.argmax(-1, keepdim=True).expand(*row.shape[:-1], p.shape[-1])
    return p.expand(*row.shape[:-2], *p.shape[-2:]).gather(-2, indices)


def _solve(x, p, w, plan):
    extract, intervals, prod5, prod8, power = plan
    # Fold geometry into affine stationarity coefficients before touching
    # targets. A/W is the curve, F=(A-XW).(A'W-AW') has degree at most 8.
    h = extract.flatten(0, 1) @ torch.cat((p * w.unsqueeze(-1), w.unsqueeze(-1)), -1)
    h = h.unflatten(-2, (-1, 4))
    a = h[..., :-1]
    den = h[..., -1:]
    cross = a.diff(dim=-2).unsqueeze(-2) * den.unsqueeze(-3) - den.diff(
        dim=-2
    ).unsqueeze(-2) * a.unsqueeze(-3)
    v = prod5.T @ cross.flatten(-3, -2)
    coeff = torch.cat(
        (
            (a.unsqueeze(-2) * v.unsqueeze(-3)).sum(-1, keepdim=True),
            -den.unsqueeze(-2) * v.unsqueeze(-3),
        ),
        -1,
    )
    affine = prod8.T @ coeff.flatten(-3, -2)
    query = torch.cat((torch.ones_like(x[..., :1]), x), -1)
    f = (query @ affine.flatten(-3, -2).transpose(-1, -2)).unflatten(-1, (-1, 9))
    # A sign sequence with no negative-to-positive transition cannot
    # contain a minimum. Uncertain or competing pieces need a distance bound.
    # Bound rounding even if the affine terms nearly cancel. Product
    # coefficients are convex combinations, coordinates bounded by 256,
    # weights by four. Use local absolute magnitudes before subtraction.
    magnitude = a.abs().amax((-2, -1)).unsqueeze(-2)
    wmax = den.abs().amax((-2, -1)).unsqueeze(-2)
    tol = 1e-12 * (magnitude + x.abs().amax(-1, keepdim=True) * wmax) * magnitude * wmax
    positive = f > tol.unsqueeze(-1)
    negative = f < -tol.unsqueeze(-1)
    crossing = negative[..., 0] & positive[..., -1]
    increasing = (positive.to(torch.int8).diff() >= 0).all(-1)
    definite = (positive | negative).all(-1)
    candidates = definite & increasing & crossing
    candidates[..., 0] |= positive[..., 0, 0]
    candidates[..., -1] |= negative[..., -1, -1]
    # Rank by distance to the local chord, then certify against all pieces.
    q = a / den
    start = q[..., 0, :].unsqueeze(-3)
    edge = (q[..., 3, :] - q[..., 0, :]).unsqueeze(-3)
    r = x.unsqueeze(-2) - start
    t = ((r * edge).sum(-1) / edge.square().sum(-1)).clamp(0.0, 1.0)
    score = (r - t.unsqueeze(-1) * edge).square().sum(-1)
    idx = score.masked_fill(~candidates, torch.inf).argmin(-1)
    ff = f.gather(-2, idx[..., None, None].expand(*idx.shape, 1, 9)).squeeze(-2)
    poly = (ff @ power).unbind(-1)
    z = (-ff[..., 0] / (ff[..., -1] - ff[..., 0])).clamp(0.0, 1.0)
    for _ in range(7):
        y = poly[-1]
        dy = y
        for j in range(7, 0, -1):
            y = y * z + poly[j]
            dy = dy * z + y
        z = (z - (y * z + poly[0]) / dy).clamp(0.0, 1.0)
    z = z.masked_fill(ff[..., 0] > 0, 0.0).masked_fill(ff[..., -1] < 0, 1.0)

    def gather(table):
        return table.index_select(0, idx.flatten()).unflatten(0, idx.shape)

    base, width = gather(intervals).unbind(-1)
    u = base + width * z
    t = 1 - z
    b = torch.stack((t**3, 3 * z * t * t, 3 * t * z * z, z**3), -1)
    db = 3 * torch.stack((-t * t, t * t - 2 * z * t, 2 * z * t - z * z, z * z), -1)
    ddb = 6 * torch.stack((t, z - 2 * t, t - 2 * z, z), -1)
    rows = (torch.stack((b, db, ddb), -2) @ gather(extract)) * w[..., None, None, :]
    val, d1, d2 = rows.unbind(-2)
    mass = val.sum(-1, keepdim=True)
    row = val / mass
    dr = (d1 - row * d1.sum(-1, keepdim=True)) / mass
    ddr = (
        d2 - row * d2.sum(-1, keepdim=True) - 2 * dr * d1.sum(-1, keepdim=True)
    ) / mass
    p0 = cubic_origin(p, row)
    offset = p.unsqueeze(-3) - p0.unsqueeze(-2)
    y = torch.where(
        ((idx == len(extract) - 1) & (z == 1)).unsqueeze(-1),
        p[..., -1:, :],
        p0 + (row.unsqueeze(-1) * offset).sum(-2),
    )
    tangent = (dr.unsqueeze(-1) * offset).sum(-2)
    acc = (ddr.unsqueeze(-1) * offset).sum(-2)
    residual = y - x
    dist = torch.linalg.vector_norm(residual, dim=-1)
    speed = torch.linalg.vector_norm(tangent, dim=-1)
    h = speed.square() + (acc * residual).sum(-1)
    g = (tangent * residual).sum(-1)
    scale = dist * speed
    active = ((idx == 0) & (z == 0) & (g > 1e-10 * scale)) | (
        (idx == len(extract) - 1) & (z == 1) & (g < -1e-10 * scale)
    )
    regular = h > 1e-8 * (speed.square() + dist * torch.linalg.vector_norm(acc, dim=-1))
    interior = (z > 1e-10) & (z < 1 - 1e-10) & (g.abs() <= 1e-12 * scale) & regular
    # Positive weights put every piece in the convex hull of its controls.
    gap = torch.maximum(
        q.amin(-2).unsqueeze(-3) - x.unsqueeze(-2),
        x.unsqueeze(-2) - q.amax(-2).unsqueeze(-3),
    )
    far = gap.clamp_min(0).square().sum(-1) > (dist.unsqueeze(-1) + 1e-9).square()
    safe = definite & (positive.to(torch.int8).diff() <= 0).all(-1)
    safe[..., 0] &= negative[..., 0, 0]
    safe[..., -1] &= positive[..., -1, -1]
    # A selected endpoint also needs a uniform sign throughout its piece.
    uniform = positive.all(-1) | negative.all(-1)
    selected = definite & increasing & (crossing | uniform)
    safe.scatter_(-1, idx.unsqueeze(-1), selected.gather(-1, idx.unsqueeze(-1)))
    ok = (safe | far).all() & (
        (active | interior) & (dist > 1e-7) & (speed > 1e-5)
    ).all()
    # Only after checking the original residual, enforce the interior
    # stationarity identity for the pullback. Otherwise a large distance
    # seed magnifies the rounding error along the tangent. A constrained
    # endpoint can have a genuine tangential residual.
    correction = (g / speed.square()).masked_fill(active, 0.0)
    normal = residual - correction.unsqueeze(-1) * tangent
    return ok, width, (u, y, dist, row, dr, tangent, normal, active, h)


def cubic_project(x, p, w, knots):
    if len(knots) != p.shape[-2] + 4 or not 5 <= p.shape[-2] <= 16:
        return None
    stream = torch.cuda.current_stream(x.device).cuda_stream if x.is_cuda else 0
    plan = _prepare(knots.tobytes(), x.device, stream)
    if plan is None:
        return None
    return _solve(x, p, w, plan)
