"""Bounded native queue for rejected rows of a large rational cubic solve."""

from dataclasses import dataclass

import numpy as np
import torch

from rtgeomdl._diff_common import (
    host_project_curve_backward,
    host_project_curve_forward,
)

# Keep small solves on their existing scalar gate. Limit the native queue
# to at most half the smallest eligible call and 64 represented batches.
MIN_ROWS = 1024
MAX_REJECTED = 512


@dataclass
class Queue:
    index: torch.Tensor
    ids: np.ndarray
    targets: np.ndarray
    geometry: np.ndarray
    params: np.ndarray
    converged: np.ndarray
    groups: list


def delegate(index, x, points, raw, knots, u, y, dist):
    """Pack one request in increasing broadcast row order, then stitch on device."""
    batch = u.shape[:-1]
    n, d = points.shape[-2:]
    targets = x.expand(*u.shape, d).reshape(-1, d).index_select(0, index)
    packet = torch.cat((index[:, None].double(), targets), 1)
    geometry = torch.cat(
        (points.expand(*batch, n, d), raw.expand(*batch, n)[..., None]), -1
    )
    buf = torch.cat((packet.flatten(), geometry.flatten())).cpu().numpy()
    data = buf[: packet.numel()].reshape(-1, d + 1)
    geom = buf[packet.numel() :].reshape(-1, n, d + 1)
    ids = data[:, 0].astype(np.int64)
    t = np.ascontiguousarray(data[:, 1:])
    gid = ids // u.shape[-1]
    bounds = np.r_[0, np.flatnonzero(np.diff(gid)) + 1, len(ids)]
    values = np.empty((len(ids), d + 2))
    flags = np.empty(len(ids), dtype=bool)
    groups = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        sl = slice(a, b)
        j = gid[a]
        params, foot, distance, curves = host_project_curve_forward(
            t[sl],
            np.ascontiguousarray(geom[j, :, :d]),
            np.ascontiguousarray(geom[j, :, d]),
            knots,
            3,
            False,
            None,
            None,
            1e-12,
            64,
            (),
            True,
            converged_out=flags[sl],
        )
        values[sl, 0], values[sl, 1:-1], values[sl, -1] = params, foot, distance
        groups.append((j, sl, curves))
    reply = torch.from_numpy(values).to(x.device)
    for dest, src in ((u, reply[:, 0]), (y, reply[:, 1:-1]), (dist, reply[:, -1])):
        dest.view(-1, *src.shape[1:]).index_copy_(0, index, src)
    return Queue(index, ids, t, geom, values[:, 0].copy(), flags, groups)


def pull(ctx, gu, gy, gd, shape, distance_only):
    """Separate cotangents before any broadcast reduction or implicit products."""
    q = ctx.grouped
    d = q.targets.shape[-1]
    packet = []
    masked = []
    for seed, size in ((gu, 1), (gy, d), (gd, 1)):
        if seed is None:
            packet.append(q.index.new_zeros((len(q.ids), size), dtype=torch.float64))
            masked.append(None)
        else:
            flat = seed.reshape(-1, size)
            packet.append(flat.index_select(0, q.index).double())
            masked.append(flat.index_fill(0, q.index, 0.0).view_as(seed))
    seeds = torch.cat(packet, 1).cpu().numpy()
    bad = ~q.converged & (seeds != 0).any(1)
    if bad.any():
        pos = tuple(map(int, np.unravel_index(q.ids[bad.argmax()], shape)))
        op = "project_curve_distance" if distance_only else "project_curve"
        raise RuntimeError(
            f"{op} backward: projection did not converge at batch {pos[:-1]}, "
            f"row {pos[-1]}. Omit or change init_u or increase max_iter."
        )
    dx = np.empty_like(q.targets)
    dc = np.zeros_like(q.geometry)
    for j, sl, curves in q.groups:
        g = seeds[sl]
        tx, cp, wt = host_project_curve_backward(
            q.targets[sl],
            q.geometry[j, :, :d],
            q.geometry[j, :, d],
            q.params[sl],
            ctx.knots_np,
            3,
            ctx.squared,
            (),
            True,
            curves,
            grad_u=None if gu is None else np.ascontiguousarray(g[:, 0]),
            grad_points=None if gy is None else np.ascontiguousarray(g[:, 1:-1]),
            grad_dist=None if gd is None else np.ascontiguousarray(g[:, -1]),
            distance_only=distance_only,
        )
        dx[sl], dc[j, :, :d], dc[j, :, d] = tx, cp, wt
    reply = torch.from_numpy(np.r_[dx.ravel(), dc.ravel()]).to(q.index.device)
    return masked, (
        reply[: dx.size].view(-1, d),
        reply[dx.size :].view(*ctx.batch, -1, d + 1),
    )


def combine(queue, host, gx, gp, gw):
    dx, dc = host
    gx = gx.reshape(-1, dx.shape[-1]).index_copy(0, queue.index, dx).view_as(gx)
    return (
        gx,
        gp + dc[..., :-1].sum_to_size(gp.shape),
        gw + dc[..., -1].sum_to_size(gw.shape),
    )
