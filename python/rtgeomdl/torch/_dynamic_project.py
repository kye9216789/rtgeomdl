"""Checked piecewise Bézier curve projection. All device arithmetic uses FP64."""

import math

import numpy as np
import torch

from ._common import _to_f64_numpy


def _dot(a, b):
    return (a * b).sum(-1)


def _quadratic(x, p, w):
    # F=(A-XW).(A'W-AW') is W^3 times the stationarity residual.
    # Both factors are quadratic Bernstein polynomials. Strictly increasing
    # product coefficients certify a unique constrained minimum on [0,1].
    a, b, c = ((p - x.unsqueeze(-2)) * w.unsqueeze(-1)).unbind(-2)
    i, j, k = p.unbind(-2)
    w0, w1, w2 = w.unbind(-1)
    r = (j - i) * (2 * w0 * w1).unsqueeze(-1)
    s = (k - i) * (w0 * w2).unsqueeze(-1)
    t = (k - j) * (2 * w1 * w2).unsqueeze(-1)
    f0 = _dot(a, r)
    f1 = (_dot(a, s) + _dot(b, r)) / 2
    f2 = (_dot(a, t) + 4 * _dot(b, s) + _dot(c, r)) / 6
    f3 = (_dot(b, t) + _dot(c, s)) / 2
    f4 = _dot(c, t)
    coeff = torch.stack((f0, f1, f2, f3, f4), -1)
    # Leave a margin for coordinate products and three weights up to 4.
    scale = (p - x.unsqueeze(-2)).abs().amax((-2, -1)) * (
        p - i.unsqueeze(-2)
    ).abs().amax((-2, -1))
    # The Bernstein variation bound also admits a single - to + sign
    # change or a uniform sign. Keep a margin for rounded products.
    eps = 1e-8 * scale.unsqueeze(-1)
    monotone = (coeff.diff() > eps).all(-1)
    signs = (coeff > 0).to(torch.int8)
    one_root = (coeff.abs() > eps).all(-1) & (signs.diff() >= 0).all(-1)
    ok = (monotone | one_root).all()
    # Horner iteration has a fixed launch count. Verify its answer later
    # with direct Bernstein evaluation, including the active constraints.
    a4 = f4 - 4 * f3 + 6 * f2 - 4 * f1 + f0
    a3 = 4 * (f3 - 3 * f2 + 3 * f1 - f0)
    a2 = 6 * (f2 - 2 * f1 + f0)
    a1 = 4 * (f1 - f0)
    u = (-f0 / (f4 - f0)).clamp(0.0, 1.0)
    for _ in range(8):
        value = (((a4 * u + a3) * u + a2) * u + a1) * u + f0
        slope = ((4 * a4 * u + 3 * a3) * u + 2 * a2) * u + a1
        u = (u - value / slope).clamp(0.0, 1.0)
    return u.masked_fill(f0 >= 0, 0.0).masked_fill(f4 <= 0, 1.0), ok


def _rows(u, w, degree):
    v = 1 - u
    one = torch.ones_like(u)
    if degree == 1:
        b = torch.stack((v, u), -1)
        db = torch.stack((-one, one), -1)
        ddb = torch.zeros_like(b)
    else:
        b = torch.stack((v * v, 2 * u * v, u * u), -1)
        db = torch.stack((-2 * v, 2 * (v - u), 2 * u), -1)
        ddb = torch.stack((2 * one, -4 * one, 2 * one), -1)
    den = (b * w).sum(-1, keepdim=True)
    rate = (db * w).sum(-1, keepdim=True) / den
    row = b * w / den
    dr = db * w / den - rate * row
    ddr = ddb * w / den - 2 * rate * dr - row * ((ddb * w).sum(-1, keepdim=True) / den)
    return row, dr, ddr


def _span(x, p, w, degree):
    start = p[..., 0, :]
    chord = p[..., -1, :] - start
    length2 = _dot(chord, chord)
    ok = (length2 >= 0.0625).all()
    if degree == 1:
        # Orthogonal projection in Euclidean line coordinates followed
        # by the inverse of the rational linear reparameterization.
        t = (_dot(x - start, chord) / length2).clamp(0.0, 1.0)
        u = t * w[..., 0] / ((1 - t) * w[..., 1] + t * w[..., 0])
    else:
        u, unique = _quadratic(x, p, w)
        ok = ok & unique
    row, dr, ddr = _rows(u, w, degree)
    offset = p - start.unsqueeze(-2)
    displacement = (row.unsqueeze(-1) * offset).sum(-2)
    y = torch.where((u == 1).unsqueeze(-1), p[..., -1, :], start + displacement)
    tangent = (dr.unsqueeze(-1) * offset).sum(-2)
    acc = (ddr.unsqueeze(-1) * offset).sum(-2)
    residual = y - x
    dist = torch.linalg.vector_norm(residual, dim=-1)
    f = _dot(residual, tangent)
    speed2 = _dot(tangent, tangent)
    h = speed2 + _dot(residual, acc)
    # Strict endpoint KKT and interior certificates only. Delegate weak
    # activity, near-contact rounding, singular and unverified iterations.
    scale = dist * speed2.sqrt()
    active = ((u == 0) & (f > 1e-10 * scale)) | ((u == 1) & (f < -1e-10 * scale))
    interior = (u > 1e-10) & (u < 1 - 1e-10) & (f.abs() <= 1e-12 * scale)
    regular = h > 1e-8 * (speed2 + dist * torch.linalg.vector_norm(acc, dim=-1))
    ok = ok & ((active | (interior & regular)) & (dist > 1e-7) & (speed2 > 1e-8)).all()
    return ok, (u, y, dist, row, dr, tangent, residual, active, h)


def try_project(
    ctx,
    targets,
    controls,
    weights,
    knots,
    degree,
    init,
    tol,
    cosine,
    iterations,
    batch,
    squared,
    dtype,
):
    # The two-span layout has one C0 join. Bound FP64 intermediates
    # by the broadcast target count, rather than the input storage.
    if degree not in (1, 2):
        return None
    split = controls.shape[-2] == 2 * degree + 1
    if split:
        if len(knots) != 3 * degree + 2 or not 0.125 <= knots[degree + 1] <= 0.875:
            return None
        internal = [knots[degree + 1]] * degree
    else:
        internal = []
    if (
        controls.shape[-2] != degree + 1 + len(internal)
        or not 1 <= controls.shape[-1] <= 4
        or not np.array_equal(
            knots, [0.0] * (degree + 1) + internal + [1.0] * (degree + 1)
        )
        or init is not None
        or tol is not None
        or cosine != 1e-12
        or iterations != 64
        or any(
            z.dtype not in (torch.float32, torch.float64)
            for z in (targets, controls, weights)
            if z is not None
        )
        or not 0 < math.prod(batch) * targets.shape[-2] <= 262144
    ):
        return None
    # Snapshot even FP64 inputs. Returned parameters and points are mutable.
    x = targets.to(torch.float64, copy=True)
    points = controls.to(torch.float64, copy=True)
    raw = None if weights is None else weights.to(torch.float64, copy=True)
    p = points.unsqueeze(-3)
    w = torch.ones_like(p[..., 0]) if raw is None else raw.unsqueeze(-2)
    # Closed curves can wrap at the seam under native search.
    open_curve = (
        _dot(
            points[..., -1, :] - points[..., 0, :],
            points[..., -1, :] - points[..., 0, :],
        )
        > 1e-12
    )
    ok = open_curve.all() & (
        (x.abs() <= 256).all() & (p.abs() <= 256).all() & ((w >= 0.25) & (w <= 4)).all()
    )
    local = None
    if split:
        mid = float(knots[degree + 1])
        first, left = _span(x, p[..., : degree + 1, :], w[..., : degree + 1], degree)
        second, right = _span(x, p[..., degree:, :], w[..., degree:], degree)
        choose = left[2] < right[2]
        # Reject a winning kink or near tie: the native side choice and
        # KKT convention matter there. Do not accept a failed losing span.
        gap = (left[2] - right[2]).abs()
        ok = (
            ok
            & first
            & second
            & (
                (gap > 1e-10 * (1 + left[2] + right[2]))
                & torch.where(choose, left[0] < 1, right[0] > 0)
            ).all()
        )
        u = torch.where(choose, left[0] * mid, mid + right[0] * (1 - mid))
        if degree == 1 and raw is not None:
            local = torch.where(choose, left[0], right[0])
        width = torch.full_like(u, mid).masked_fill(~choose, 1 - mid)

        def pick(a, b):
            return torch.where(
                choose.unsqueeze(-1) if a.ndim > choose.ndim else choose, a, b
            )

        def support(a, b):
            return pick(
                torch.nn.functional.pad(a, (0, degree)),
                torch.nn.functional.pad(b, (degree, 0)),
            )

        y = pick(left[1], right[1])
        dist = pick(left[2], right[2])
        row = support(left[3], right[3])
        dr = support(left[4], right[4])
        tangent, residual, active, h = (pick(a, b) for a, b in zip(left[5:], right[5:]))
    else:
        valid, (u, y, dist, row, dr, tangent, residual, active, h) = _span(
            x, p, w, degree
        )
        width = None
        ok = ok & valid
    if not bool(ok):
        return None
    ctx.project_state = True
    ctx.save_for_backward(
        width,
        local,
        x,
        points,
        raw,
        u.clone(),
        row,
        dr,
        tangent,
        residual,
        dist.clone(),
        active,
        h,
    )
    ctx.set_materialize_grads(False)
    ctx.squared = squared
    ctx.batch = batch
    ctx.degree = degree
    ctx.knots_np = knots.copy()
    ctx.specs = [None if z is None else z.dtype for z in (targets, controls, weights)]
    return u.to(dtype), y.to(dtype), (dist.square() if squared else dist).to(dtype)


def project_pull(ctx, gu, gy, gd):
    width, local, x, points, raw, u, row, dr, tangent, r, dist, active, h = (
        ctx.saved_tensors
    )
    # The distance envelope has no implicit contribution. The active
    # endpoint is fixed for both the point and parameter pullbacks.
    g = torch.zeros_like(r) if gy is None else gy.double()
    env = torch.zeros_like(r)
    if gd is not None:
        direction = 2 * r if ctx.squared else r / dist.unsqueeze(-1)
        env = gd.double().unsqueeze(-1) * direction
    total = _dot(g, tangent)
    if gu is not None:
        total = total + (gu.double() if width is None else width * gu.double())
    multiplier = (total / h).masked_fill(active, 0.0).unsqueeze(-1)
    gx = multiplier * tangent - env
    g0 = g - gx
    g1 = -multiplier * r
    terms = row.unsqueeze(-1) * g0.unsqueeze(-2) + dr.unsqueeze(-1) * g1.unsqueeze(-2)
    gp = terms.sum(-3).sum_to_size(points.shape)
    gw = None
    if raw is not None:
        if ctx.degree == 1:
            # A positive weight change only reparameterizes a line. The
            # point and distance are invariant. Differentiate the inverse
            # rational map at fixed Euclidean fraction, including du/dz.
            if gu is None:
                gw = torch.zeros_like(raw)
            else:
                z = u if local is None else local
                slope = z * (1 - z)
                if width is not None:
                    slope = slope * width
                # -sign(dr) is +1 at the left control, -1 at the right
                # and zero off support. Endpoints have zero slope.
                part = -(gu.double() * slope).unsqueeze(-1) * dr.sign()
                gw = (part / raw.unsqueeze(-2)).sum(-2).sum_to_size(raw.shape)
        else:
            origin = points[..., :1, :]
            if width is not None:
                # Start at the chosen piece's first control. A global
                # offset can erase small differences on the second span.
                origin = torch.where(
                    (u < ctx.knots_np[ctx.degree + 1]).unsqueeze(-1),
                    origin,
                    points[..., ctx.degree : ctx.degree + 1, :],
                )
            delta = points.unsqueeze(-3) - origin.unsqueeze(-2)
            delta = delta - (row.unsqueeze(-1) * delta).sum(-2, keepdim=True)
            part = _dot(terms, delta) - row * _dot(g1, tangent).unsqueeze(-1)
            gw = (part / raw.unsqueeze(-2)).sum(-2).sum_to_size(raw.shape)
    gx = gx.sum_to_size(x.shape)
    # Match the bridge's rejection of nonfinite cotangents and gradients.
    # Only exceptional values need native diagnostics.
    ok = torch.isfinite(gx).all() & torch.isfinite(gp).all()
    if gw is not None:
        ok = ok & torch.isfinite(gw).all()
    if gu is not None:
        ok = ok & torch.isfinite(gu).all()
    if not bool(ok):
        ctx.t_np = _to_f64_numpy(x)
        ctx.p_np = _to_f64_numpy(points)
        ctx.w_np = None if raw is None else _to_f64_numpy(raw)
        ctx.params_np = _to_f64_numpy(u)
        ctx.curves = None
        ctx.shared_geom = all(n == 1 for n in points.shape[:-2]) and (
            raw is None or all(n == 1 for n in raw.shape[:-1])
        )
        ctx.t_spec = (x.device, ctx.specs[0])
        ctx.p_spec = (x.device, ctx.specs[1])
        ctx.w_spec = None if raw is None else (x.device, ctx.specs[2])
        ctx.squared_dist = ctx.squared
        return None
    return (
        tuple(
            None if z is None or not ctx.needs_input_grad[i] else z.to(ctx.specs[i])
            for i, z in enumerate((gx, gp, gw))
        )
        + (None,) * 7
    )
