from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from rtgeomdl.jax._dynamic_basis import _local_rows


def _local_rows_at_span(
    x: jax.Array, span: jax.Array, knots: np.ndarray, degree: int, order: int
) -> tuple[jax.Array, list[jax.Array]]:
    k = jnp.asarray(knots, dtype=x.dtype)
    rows = [jnp.ones_like(x[:, None])]
    zero = jnp.zeros_like(x[:, None])
    for d in range(1, degree + 1):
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


def _is_supported_axis(
    knots: np.ndarray, degree: int, n_ctrl: int, out_dtype: Any
) -> bool:
    if out_dtype not in (jnp.float32, jnp.float64):
        return False
    if not 1 <= degree <= 8 or n_ctrl <= degree or knots.shape != (n_ctrl + degree + 1,):
        return False
    if not np.isfinite(knots).all():
        return False
    if np.any(knots[1:] < knots[:-1]):
        return False
    if np.any(knots[degree + 1 :] == knots[: -degree - 1]):
        return False
    if not (knots[degree] < knots[n_ctrl]):
        return False
    if not (
        np.all(knots[: degree + 1] == knots[degree])
        and np.all(knots[n_ctrl:] == knots[n_ctrl])
    ):
        return False
    interior = knots[degree + 1 : n_ctrl]
    if interior.size >= degree + 1 and np.any(interior[degree:] == interior[:-degree]):
        return False
    np_dt = np.float64 if out_dtype == jnp.float64 else np.float32
    k_dt = knots.astype(np_dt)
    if not np.isfinite(k_dt).all() or not (k_dt[degree] < k_dt[n_ctrl]):
        return False
    active_gaps = np.diff(k_dt[degree : n_ctrl + 1])
    return bool(np.any(active_gaps > 0))


def _interior_kinks(knots: np.ndarray, degree: int, n_ctrl: int) -> np.ndarray:
    interior = knots[degree + 1 : n_ctrl]
    if interior.size < degree:
        return np.empty(0, dtype=np.float64)
    mask = interior[degree - 1 :] == interior[: interior.size - degree + 1]
    return np.unique(interior[degree - 1 :][mask])


def can_use_device_project_curve(
    knots: np.ndarray,
    degree: int,
    n_ctrl: int,
    dim: int,
    out_dtype: Any,
    point_tol: float | None,
    cosine_tol: float,
    max_iter: int,
) -> bool:
    if dim < 1 or max_iter < 1:
        return False
    if not math.isfinite(cosine_tol) or cosine_tol < 0.0:
        return False
    if point_tol is not None and (not math.isfinite(point_tol) or point_tol < 0.0):
        return False
    return _is_supported_axis(knots, degree, n_ctrl, out_dtype)


def can_use_device_project_surface(
    knots_u: np.ndarray,
    knots_v: np.ndarray,
    degree_u: int,
    degree_v: int,
    nu: int,
    nv: int,
    dim: int,
    out_dtype: Any,
    point_tol: float | None,
    cosine_tol: float,
    max_iter: int,
) -> bool:
    if dim < 1 or max_iter < 1:
        return False
    if not math.isfinite(cosine_tol) or cosine_tol < 0.0:
        return False
    if point_tol is not None and (not math.isfinite(point_tol) or point_tol < 0.0):
        return False
    return _is_supported_axis(knots_u, degree_u, nu, out_dtype) and _is_supported_axis(
        knots_v, degree_v, nv, out_dtype
    )


def _axis_sample_params(
    knots: np.ndarray, degree: int, n_ctrl: int, target_total: int, max_per_span: int
) -> np.ndarray:
    unique = np.unique(knots[degree : n_ctrl + 1])
    n_spans = max(len(unique) - 1, 1)
    per_span = max(2, min(max_per_span, (target_total + n_spans - 1) // n_spans))
    parts = [
        np.linspace(unique[i], unique[i + 1], per_span + 1, dtype=np.float64)[:-1]
        for i in range(n_spans)
    ]
    parts.append(np.array([float(unique[-1])], dtype=np.float64))
    return np.concatenate(parts)


def _reduce_to_shape(grad: jax.Array, target_shape: tuple[int, ...]) -> jax.Array:
    if grad.shape == target_shape:
        return grad
    ndim_diff = grad.ndim - len(target_shape)
    axes: list[int] = list(range(ndim_diff))
    for i, dim_size in enumerate(target_shape):
        if dim_size == 1 and grad.shape[ndim_diff + i] != 1:
            axes.append(ndim_diff + i)
    out = grad.sum(axis=tuple(axes), keepdims=True) if axes else grad
    return out.reshape(target_shape)


def _eval_curve_from_rows(
    ids: jax.Array,
    rows: list[jax.Array],
    p_flat: jax.Array,
    w_flat: jax.Array | None,
    batch_idx: jax.Array | None,
    order: int,
) -> list[jax.Array]:
    if batch_idx is None:
        pts = p_flat[ids]
        lw = None if w_flat is None else w_flat[ids]
    else:
        bi = batch_idx[:, None]
        pts = p_flat[bi, ids]
        lw = None if w_flat is None else w_flat[bi, ids]
    anchor = jnp.argmax(rows[0], axis=-1)
    origin = jax.lax.stop_gradient(pts[jnp.arange(ids.shape[0]), anchor, None, :])
    centered = pts - origin
    coeffs: list[jax.Array] = []
    masses: list[jax.Array] = []
    for k in range(order + 1):
        row = rows[k] if k < len(rows) else jnp.zeros_like(rows[0])
        if lw is not None:
            row = row * lw
            masses.append(row.sum(axis=-1, keepdims=True))
            for i in range(1, k + 1):
                row = row - math.comb(k, i) * masses[i] * coeffs[k - i]
            row = row / masses[0]
        coeffs.append(row)
    vals = [(c[..., None] * centered).sum(axis=-2) for c in coeffs]
    vals[0] = vals[0] + origin[:, 0, :]
    return vals


def _eval_curve_ders(
    u: jax.Array,
    p_flat: jax.Array,
    w_flat: jax.Array | None,
    batch_idx: jax.Array | None,
    knots: np.ndarray,
    degree: int,
    order: int,
) -> list[jax.Array]:
    ids, rows = _local_rows(u, knots, degree, order)
    return _eval_curve_from_rows(ids, rows, p_flat, w_flat, batch_idx, order)


def _eval_curve_grid(
    u_grid: jax.Array,
    p_geom: jax.Array,
    w_geom: jax.Array | None,
    knots: np.ndarray,
    degree: int,
) -> jax.Array:
    ids, rows = _local_rows(u_grid, knots, degree, 0)
    b0 = rows[0]
    pts = p_geom[:, ids, :]
    if w_geom is None:
        return (b0[None, :, :, None] * pts).sum(axis=-2)
    rw = b0[None, :, :] * w_geom[:, ids]
    den = rw.sum(axis=-1, keepdims=True)
    return (rw[..., None] * pts).sum(axis=-2) / den


def _eval_surface_from_rows(
    iu: jax.Array,
    ru: list[jax.Array],
    iv: jax.Array,
    rv: list[jax.Array],
    p_flat: jax.Array,
    w_flat: jax.Array | None,
    batch_idx: jax.Array | None,
    order: int,
) -> list[jax.Array]:
    if batch_idx is None:
        patch = p_flat[iu[:, :, None], iv[:, None, :], :]
        lw = None if w_flat is None else w_flat[iu[:, :, None], iv[:, None, :]]
    else:
        bi = batch_idx[:, None, None]
        patch = p_flat[bi, iu[:, :, None], iv[:, None, :], :]
        lw = None if w_flat is None else w_flat[bi, iu[:, :, None], iv[:, None, :]]
    a0 = ru[0]
    b0 = rv[0]
    ai = jnp.argmax(a0, axis=-1)
    bj = jnp.argmax(b0, axis=-1)
    origin = jax.lax.stop_gradient(patch[jnp.arange(iu.shape[0]), ai, bj, :])
    centered = patch - origin[:, None, None, :]

    def _contract(na: jax.Array, nb: jax.Array) -> tuple[jax.Array, jax.Array]:
        raw = na[:, :, None] * nb[:, None, :]
        if lw is None:
            return (raw[..., None] * centered).sum(axis=(-3, -2)), jnp.ones(
                (iu.shape[0], 1), dtype=iu.dtype
            )
        rw = raw * lw
        return (rw[..., None] * centered).sum(axis=(-3, -2)), rw.sum(
            axis=(-2, -1), keepdims=False
        )[:, None]

    a_vec, w0 = _contract(a0, b0)
    ds = a_vec / w0
    s0 = origin + ds
    if order == 0:
        return [s0]
    a1 = ru[1] if len(ru) > 1 else jnp.zeros_like(a0)
    b1 = rv[1] if len(rv) > 1 else jnp.zeros_like(b0)
    au, wu = _contract(a1, b0)
    av, wv = _contract(a0, b1)
    su = (au - wu * ds) / w0 if lw is not None else au
    sv = (av - wv * ds) / w0 if lw is not None else av
    if order == 1:
        return [s0, su, sv]
    a2 = ru[2] if len(ru) > 2 else jnp.zeros_like(a0)
    b2 = rv[2] if len(rv) > 2 else jnp.zeros_like(b0)
    auu, wuu = _contract(a2, b0)
    auv, wuv = _contract(a1, b1)
    avv, wvv = _contract(a0, b2)
    if lw is None:
        return [s0, su, sv, auu, auv, avv]
    suu = (auu - 2.0 * wu * su - wuu * ds) / w0
    suv = (auv - wu * sv - wv * su - wuv * ds) / w0
    svv = (avv - 2.0 * wv * sv - wvv * ds) / w0
    return [s0, su, sv, suu, suv, svv]


def _eval_surface_ders(
    u: jax.Array,
    v: jax.Array,
    p_flat: jax.Array,
    w_flat: jax.Array | None,
    batch_idx: jax.Array | None,
    knots_u: np.ndarray,
    knots_v: np.ndarray,
    degree_u: int,
    degree_v: int,
    order: int,
) -> list[jax.Array]:
    iu, ru = _local_rows(u, knots_u, degree_u, order)
    iv, rv = _local_rows(v, knots_v, degree_v, order)
    return _eval_surface_from_rows(iu, ru, iv, rv, p_flat, w_flat, batch_idx, order)


def _eval_surface_grid(
    u_grid: jax.Array,
    v_grid: jax.Array,
    p_geom: jax.Array,
    w_geom: jax.Array | None,
    knots_u: np.ndarray,
    knots_v: np.ndarray,
    degree_u: int,
    degree_v: int,
) -> jax.Array:
    iu, ru = _local_rows(u_grid, knots_u, degree_u, 0)
    iv, rv = _local_rows(v_grid, knots_v, degree_v, 0)
    bu = ru[0]
    bv = rv[0]
    bg, _, _, dim = p_geom.shape
    ku, kv = u_grid.shape[0], v_grid.shape[0]
    p_u = p_geom[:, iu, :, :]
    strip_p = (bu[None, :, :, None, None] * p_u).sum(axis=2)
    if w_geom is None:
        patch_p = strip_p[:, :, iv, :]
        grid = (bv[None, None, :, :, None] * patch_p).sum(axis=3)
        return grid.reshape(bg, ku * kv, dim)
    w_u = w_geom[:, iu, :]
    bu_w = bu[None, :, :, None] * w_u
    strip_w = bu_w.sum(axis=2)
    strip_wp = (bu_w[..., None] * p_u).sum(axis=2)
    patch_w = strip_w[:, :, iv]
    patch_wp = strip_wp[:, :, iv, :]
    bv_w = bv[None, None, :, :] * patch_w
    num = (bv[None, None, :, :, None] * patch_wp).sum(axis=3)
    den = bv_w.sum(axis=3, keepdims=True)
    return (num / den).reshape(bg, ku * kv, dim)


def _safe_norm(x: jax.Array) -> jax.Array:
    xmax = jnp.max(jnp.abs(x), axis=-1)
    safe_m = jnp.where(xmax > 0, xmax, jnp.asarray(1.0, dtype=x.dtype))
    scaled = x / safe_m[..., None]
    return xmax * jnp.sqrt(jnp.sum(scaled * scaled, axis=-1))


def _nearest_grid_indices(
    targets_bm: jax.Array, grid_pts: jax.Array, shared_geom: bool
) -> jax.Array:
    t_max = jnp.max(jnp.abs(targets_bm), axis=-1, keepdims=True)
    t_div = jnp.maximum(t_max, jnp.asarray(1.0, dtype=targets_bm.dtype))
    t_u = targets_bm / t_div
    g2 = jnp.sum(grid_pts * grid_pts, axis=-1)
    if shared_geom:
        cross = jnp.einsum("bmd,kd->bmk", t_u, grid_pts[0], precision=jax.lax.Precision.HIGHEST)
        score = g2[0][None, None, :] / t_div - 2.0 * cross
    else:
        cross = jnp.einsum("bmd,bkd->bmk", t_u, grid_pts, precision=jax.lax.Precision.HIGHEST)
        score = g2[:, None, :] / t_div - 2.0 * cross
    return jnp.argmin(score, axis=-1)


def _normalize_curve_inputs(
    t: jax.Array, p: jax.Array, w: jax.Array | None, *, shared_geom: bool
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array, jax.Array, jax.Array | None]:
    origin = jax.lax.stop_gradient(p[..., :1, :])
    p_c = p - origin
    t_c = t - origin
    sp = jnp.max(jnp.abs(p_c), axis=(-2, -1), keepdims=True)
    safe_scale = jax.lax.stop_gradient(
        jnp.where(sp > 0, sp, jnp.asarray(1.0, dtype=t.dtype))
    )
    p_s = p_c / safe_scale
    t_s = t_c / safe_scale
    if w is None:
        return t_s, p_s, None, origin, safe_scale, None
    ws = jnp.max(jnp.abs(w), axis=-1, keepdims=True)
    safe_w = jax.lax.stop_gradient(
        jnp.where(ws > 0, ws, jnp.asarray(1.0, dtype=w.dtype))
    )
    return t_s, p_s, w / safe_w, origin, safe_scale, safe_w


def _normalize_surface_inputs(
    t: jax.Array, p: jax.Array, w: jax.Array | None, *, shared_geom: bool
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array, jax.Array, jax.Array | None]:
    origin = jax.lax.stop_gradient(p[..., :1, :1, :])
    p_c = p - origin
    t_c = t - origin[..., 0, :]
    sp = jnp.max(jnp.abs(p_c), axis=(-3, -2, -1), keepdims=True)
    safe_scale = jax.lax.stop_gradient(
        jnp.where(sp > 0, sp, jnp.asarray(1.0, dtype=t.dtype))
    )
    p_s = p_c / safe_scale
    t_s = t_c / safe_scale[..., 0, :]
    if w is None:
        return t_s, p_s, None, origin[..., 0, :], safe_scale[..., 0, :], None
    ws = jnp.max(jnp.abs(w), axis=(-2, -1), keepdims=True)
    safe_w = jax.lax.stop_gradient(
        jnp.where(ws > 0, ws, jnp.asarray(1.0, dtype=w.dtype))
    )
    return t_s, p_s, w / safe_w, origin[..., 0, :], safe_scale[..., 0, :], safe_w


def _safe_cos(a: jax.Array, b: jax.Array) -> jax.Array:
    an = _safe_norm(a)
    bn = _safe_norm(b)
    safe_a = jnp.where(an > 0, an, jnp.asarray(1.0, dtype=a.dtype))
    safe_b = jnp.where(bn > 0, bn, jnp.asarray(1.0, dtype=b.dtype))
    au = a / safe_a[..., None]
    bu = b / safe_b[..., None]
    valid = (an > 0) & (bn > 0)
    return jnp.where(valid, jnp.sum(au * bu, axis=-1), jnp.asarray(0.0, dtype=a.dtype))


def _equilibrate_surface_2x2(
    r: jax.Array,
    dist: jax.Array,
    su: jax.Array,
    sv: jax.Array,
    suu: jax.Array,
    suv: jax.Array,
    svv: jax.Array,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    dtype = r.dtype
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    r_div = jnp.maximum(dist, jnp.asarray(1.0, dtype=dtype))
    sqrt_r = jnp.sqrt(r_div)
    r_u = r / r_div[:, None]
    d_u = dist / r_div
    su_n = _safe_norm(su)
    sv_n = _safe_norm(sv)
    suu_n = _safe_norm(suu)
    svv_n = _safe_norm(svv)

    d0 = jnp.maximum(su_n / sqrt_r, jnp.sqrt(d_u * suu_n))
    d1 = jnp.maximum(sv_n / sqrt_r, jnp.sqrt(d_u * svv_n))
    safe_d0 = jnp.where(d0 > tiny, d0, jnp.asarray(1.0, dtype=dtype))
    safe_d1 = jnp.where(d1 > tiny, d1, jnp.asarray(1.0, dtype=dtype))

    su_hat = su / (sqrt_r * safe_d0)[:, None]
    sv_hat = sv / (sqrt_r * safe_d1)[:, None]
    tgn00 = jnp.sum(su_hat * su_hat, axis=-1)
    tgn01 = jnp.sum(su_hat * sv_hat, axis=-1)
    tgn11 = jnp.sum(sv_hat * sv_hat, axis=-1)

    th00 = tgn00 + jnp.sum(r_u * (suu / safe_d0[:, None]), axis=-1) / safe_d0
    th01 = tgn01 + jnp.sum(r_u * (suv / safe_d0[:, None]), axis=-1) / safe_d1
    th11 = tgn11 + jnp.sum(r_u * (svv / safe_d1[:, None]), axis=-1) / safe_d1
    ts00 = tgn00 + d_u * (suu_n / safe_d0) / safe_d0
    ts11 = tgn11 + d_u * (svv_n / safe_d1) / safe_d1
    return (
        r_div,
        r_u,
        d0,
        d1,
        safe_d0,
        safe_d1,
        tgn00,
        tgn01,
        tgn11,
        th00,
        th01,
        th11,
        ts00,
        ts11,
        su_n,
        sv_n,
    )


def _kink_clamped_curve(
    u: jax.Array,
    t_s: jax.Array,
    p_flat: jax.Array,
    w_flat: jax.Array | None,
    batch_idx: jax.Array | None,
    knots: np.ndarray,
    degree: int,
    kinks: np.ndarray,
    eps_u: jax.Array,
    kkt_tol: float,
) -> jax.Array:
    if kinks.size == 0:
        return jnp.zeros(u.shape, dtype=jnp.bool_)
    kinks_j = jnp.asarray(kinks, dtype=u.dtype)
    diffs = jnp.abs(u[:, None] - kinks_j[None, :])
    nearest_idx = jnp.argmin(diffs, axis=-1)
    near = jnp.min(diffs, axis=-1) <= eps_u
    kink_u = kinks_j[nearest_idx]
    k_j = jnp.asarray(knots, dtype=u.dtype)
    span_l = jnp.maximum(jnp.searchsorted(k_j, kink_u, side="left") - 1, degree)
    span_r = jnp.minimum(
        jnp.searchsorted(k_j, kink_u, side="right") - 1, len(knots) - degree - 2
    )
    il, rl = _local_rows_at_span(kink_u, span_l, knots, degree, 1)
    ir, rr = _local_rows_at_span(kink_u, span_r, knots, degree, 1)
    c0_l, c1_l = _eval_curve_from_rows(il, rl, p_flat, w_flat, batch_idx, 1)
    c0_r, c1_r = _eval_curve_from_rows(ir, rr, p_flat, w_flat, batch_idx, 1)
    cos_l = _safe_cos(c1_l, c0_l - t_s)
    cos_r = _safe_cos(c1_r, c0_r - t_s)
    tan_jump = jnp.sqrt(jnp.sum((c1_r - c1_l) ** 2, axis=-1))
    tan_scale = jnp.sqrt(jnp.sum(c1_l * c1_l, axis=-1)) + jnp.sqrt(
        jnp.sum(c1_r * c1_r, axis=-1)
    )
    return near & (tan_jump > 1e-10 * tan_scale) & (cos_l <= kkt_tol) & (cos_r >= -kkt_tol)


def _kink_clamped_surface_axis(
    u: jax.Array,
    v: jax.Array,
    t_s: jax.Array,
    p_flat: jax.Array,
    w_flat: jax.Array | None,
    batch_idx: jax.Array | None,
    knots_u: np.ndarray,
    knots_v: np.ndarray,
    degree_u: int,
    degree_v: int,
    kinks: np.ndarray,
    eps_axis: jax.Array,
    kkt_tol: float,
    axis: int,
) -> jax.Array:
    if kinks.size == 0:
        return jnp.zeros(u.shape, dtype=jnp.bool_)
    kinks_j = jnp.asarray(kinks, dtype=u.dtype)
    coord = u if axis == 0 else v
    knots_a = knots_u if axis == 0 else knots_v
    deg_a = degree_u if axis == 0 else degree_v
    diffs = jnp.abs(coord[:, None] - kinks_j[None, :])
    nearest_idx = jnp.argmin(diffs, axis=-1)
    near = jnp.min(diffs, axis=-1) <= eps_axis
    kink_a = kinks_j[nearest_idx]
    k_j = jnp.asarray(knots_a, dtype=u.dtype)
    span_l = jnp.maximum(jnp.searchsorted(k_j, kink_a, side="left") - 1, deg_a)
    span_r = jnp.minimum(
        jnp.searchsorted(k_j, kink_a, side="right") - 1, len(knots_a) - deg_a - 2
    )
    if axis == 0:
        il, rl = _local_rows_at_span(kink_a, span_l, knots_u, degree_u, 1)
        ir, rr = _local_rows_at_span(kink_a, span_r, knots_u, degree_u, 1)
        iv, rv = _local_rows(v, knots_v, degree_v, 0)
        s0_l, da_l, _ = _eval_surface_from_rows(il, rl, iv, rv, p_flat, w_flat, batch_idx, 1)
        s0_r, da_r, _ = _eval_surface_from_rows(ir, rr, iv, rv, p_flat, w_flat, batch_idx, 1)
    else:
        iu, ru = _local_rows(u, knots_u, degree_u, 0)
        il, rl = _local_rows_at_span(kink_a, span_l, knots_v, degree_v, 1)
        ir, rr = _local_rows_at_span(kink_a, span_r, knots_v, degree_v, 1)
        s0_l, _, da_l = _eval_surface_from_rows(iu, ru, il, rl, p_flat, w_flat, batch_idx, 1)
        s0_r, _, da_r = _eval_surface_from_rows(iu, ru, ir, rr, p_flat, w_flat, batch_idx, 1)
    cos_l = _safe_cos(da_l, s0_l - t_s)
    cos_r = _safe_cos(da_r, s0_r - t_s)
    tan_jump = jnp.sqrt(jnp.sum((da_r - da_l) ** 2, axis=-1))
    tan_scale = jnp.sqrt(jnp.sum(da_l * da_l, axis=-1)) + jnp.sqrt(
        jnp.sum(da_r * da_r, axis=-1)
    )
    return near & (tan_jump > 1e-10 * tan_scale) & (cos_l <= kkt_tol) & (cos_r >= -kkt_tol)


def _run_curve_lm(
    u_init: jax.Array,
    u_lo: jax.Array,
    u_hi: jax.Array,
    fixed_span: jax.Array | None,
    t_flat: jax.Array,
    p_flat: jax.Array,
    w_flat: jax.Array | None,
    batch_idx: jax.Array | None,
    knots: np.ndarray,
    degree: int,
    *,
    p_tol_lane: jax.Array | None,
    cos_eff: jax.Array,
    d2_slack: jax.Array,
    damp_min: jax.Array,
    damp_max: jax.Array,
    max_iter: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    dtype = t_flat.dtype
    eps = float(jnp.finfo(dtype).eps)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    max_step = 0.5 * (u_hi - u_lo)
    t_norm = _safe_norm(t_flat)

    def _eval(u_val: jax.Array) -> list[jax.Array]:
        if fixed_span is None:
            return _eval_curve_ders(u_val, p_flat, w_flat, batch_idx, knots, degree, 2)
        ids, rows = _local_rows_at_span(u_val, fixed_span, knots, degree, 2)
        return _eval_curve_from_rows(ids, rows, p_flat, w_flat, batch_idx, 2)

    u_start = jnp.clip(u_init, u_lo, u_hi)
    c0_0, c1_0, c2_0 = _eval(u_start)
    r0 = c0_0 - t_flat
    dist_0 = _safe_norm(r0)
    damp_0 = jnp.full_like(u_start, 1e-8 if dtype == jnp.float64 else 1e-5)

    def _body(_: int, state: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        u, c0, c1, c2, dist, damp = state
        r = c0 - t_flat
        c0_norm = _safe_norm(c0)
        zero_stop = (4.0 * eps) * jnp.maximum(t_norm, c0_norm)
        r_div = jnp.maximum(dist, jnp.asarray(1.0, dtype=dtype))
        r_u = r / r_div[:, None]
        speed = _safe_norm(c1)
        speed2_u = jnp.sum((c1 / jnp.sqrt(r_div)[:, None]) ** 2, axis=-1)
        rc2_u = jnp.sum(r_u * c2, axis=-1)
        g_u = jnp.sum(r_u * c1, axis=-1)
        h_full = speed2_u + rc2_u
        h_pos = jnp.where(
            h_full > 0.1 * speed2_u, h_full, speed2_u + 0.5 * jnp.abs(rc2_u)
        )
        denom = h_pos * (1.0 + damp)
        cos_val = jnp.abs(_safe_cos(c1, r))
        at_lo = (u <= u_lo) & (g_u >= 0)
        at_hi = (u >= u_hi) & (g_u <= 0)
        done = (cos_val <= cos_eff) | (dist <= zero_stop) | (speed <= tiny) | at_lo | at_hi
        if p_tol_lane is not None:
            done = done | (dist <= p_tol_lane)
        step_ok = (~done) & (denom > tiny)
        safe_denom = jnp.where(step_ok, denom, jnp.asarray(1.0, dtype=dtype))
        step = jnp.where(step_ok, -g_u / safe_denom, jnp.asarray(0.0, dtype=dtype))
        step = jnp.clip(step, -max_step, max_step)
        u_try = jnp.clip(u + step, u_lo, u_hi)
        nc0, nc1, nc2 = _eval(u_try)
        nr = nc0 - t_flat
        ndist = _safe_norm(nr)
        ncos = jnp.abs(_safe_cos(nc1, nr))
        improve_g = (ndist <= dist * (1.0 + d2_slack)) & (ncos < cos_val)
        accept = (~done) & ((ndist < dist) | improve_g)
        u_next = jnp.where(accept, u_try, u)
        c0_next = jnp.where(accept[:, None], nc0, c0)
        c1_next = jnp.where(accept[:, None], nc1, c1)
        c2_next = jnp.where(accept[:, None], nc2, c2)
        dist_next = jnp.where(accept, ndist, dist)
        damp_next = jnp.where(
            done,
            damp,
            jnp.where(
                accept,
                jnp.maximum(damp * 0.2, damp_min),
                jnp.minimum(damp * 4.0, damp_max),
            ),
        )
        return (u_next, c0_next, c1_next, c2_next, dist_next, damp_next)

    u_fin, c0_fin, _, _, dist_fin, _ = jax.lax.fori_loop(
        0, max_iter, _body, (u_start, c0_0, c1_0, c2_0, dist_0, damp_0)
    )
    return u_fin, c0_fin, dist_fin


def _solve_curve_forward(
    t_s: jax.Array,
    p_s: jax.Array,
    w_s: jax.Array | None,
    u0_s: jax.Array | None,
    knots: np.ndarray,
    degree: int,
    kinks: np.ndarray,
    *,
    shared_geom: bool,
    point_tol_scaled: jax.Array | None,
    cosine_tol: float,
    max_iter: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    dtype = t_s.dtype
    eps = float(jnp.finfo(dtype).eps)
    n_ctrl = p_s.shape[-2]
    b_size, m, dim = t_s.shape
    u_min = jnp.asarray(knots[degree], dtype=dtype)
    u_max = jnp.asarray(knots[n_ctrl], dtype=dtype)
    cos_eff = jnp.asarray(max(cosine_tol, 4.0 * eps), dtype=dtype)
    d2_slack = jnp.asarray(16.0 * eps, dtype=dtype)
    damp_min = jnp.asarray(1e-14 if dtype == jnp.float64 else 1e-7, dtype=dtype)
    damp_max = jnp.asarray(1e12 if dtype == jnp.float64 else 1e8, dtype=dtype)

    if shared_geom:
        p_flat = p_s[0]
        w_flat = None if w_s is None else w_s[0]
        batch_idx = None
    else:
        p_flat = p_s
        w_flat = w_s
        batch_idx = jnp.repeat(jnp.arange(b_size, dtype=jnp.int32), m)

    t_flat = t_s.reshape(b_size * m, dim)

    if u0_s is None:
        u_grid_np = _axis_sample_params(knots, degree, n_ctrl, 64, 16)
        u_grid = jnp.asarray(u_grid_np, dtype=dtype)
        c_grid = _eval_curve_grid(u_grid, p_s, w_s, knots, degree)
        idx0 = _nearest_grid_indices(t_s, c_grid, shared_geom)
        u_init = u_grid[idx0].reshape(b_size * m)
    else:
        u_init = jnp.clip(u0_s.reshape(b_size * m), u_min, u_max)

    p_tol_lane = (
        None
        if point_tol_scaled is None
        else (point_tol_scaled.reshape(b_size, 1) * jnp.ones((b_size, m), dtype=dtype)).reshape(
            b_size * m
        )
    )
    lo_all = jnp.full_like(u_init, u_min)
    hi_all = jnp.full_like(u_init, u_max)
    u_fin, c0_fin, dist_fin = _run_curve_lm(
        u_init,
        lo_all,
        hi_all,
        None,
        t_flat,
        p_flat,
        w_flat,
        batch_idx,
        knots,
        degree,
        p_tol_lane=p_tol_lane,
        cos_eff=cos_eff,
        d2_slack=d2_slack,
        damp_min=damp_min,
        damp_max=damp_max,
        max_iter=max_iter,
    )

    if u0_s is None and kinks.size > 0:
        # Unequal edge lengths can make the sample beside a corner win
        # even when the closest point lies across it. Compare grid indices
        # because neighboring knot spans need not have the same width.
        corner_ids = jnp.asarray(np.searchsorted(u_grid_np, kinks), dtype=idx0.dtype)
        offsets = jnp.abs(idx0.reshape(-1, 1) - corner_ids[None, :])
        nearest_idx = jnp.argmin(offsets, axis=-1)
        near_kink = jnp.min(offsets, axis=-1) <= 1
        kink_u = u_grid[corner_ids[nearest_idx]]

        def _refine_kink(cur: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
            bu, bc, bd = cur
            k_j = jnp.asarray(knots, dtype=dtype)
            span_l = jnp.maximum(jnp.searchsorted(k_j, kink_u, side="left") - 1, degree)
            span_r = jnp.minimum(
                jnp.searchsorted(k_j, kink_u, side="right") - 1, len(knots) - degree - 2
            )
            lo_l = k_j[span_l]
            hi_r = k_j[span_r + 1]
            c_k = _eval_curve_ders(kink_u, p_flat, w_flat, batch_idx, knots, degree, 0)[0]
            d_k = _safe_norm(c_k - t_flat)
            u_l, c_l, d_l = _run_curve_lm(
                kink_u,
                lo_l,
                kink_u,
                span_l,
                t_flat,
                p_flat,
                w_flat,
                batch_idx,
                knots,
                degree,
                p_tol_lane=p_tol_lane,
                cos_eff=cos_eff,
                d2_slack=d2_slack,
                damp_min=damp_min,
                damp_max=damp_max,
                max_iter=max_iter,
            )
            u_r, c_r, d_r = _run_curve_lm(
                kink_u,
                kink_u,
                hi_r,
                span_r,
                t_flat,
                p_flat,
                w_flat,
                batch_idx,
                knots,
                degree,
                p_tol_lane=p_tol_lane,
                cos_eff=cos_eff,
                d2_slack=d2_slack,
                damp_min=damp_min,
                damp_max=damp_max,
                max_iter=max_iter,
            )
            ku, kc, kd = kink_u, c_k, d_k
            use_l = d_l < kd
            ku = jnp.where(use_l, u_l, ku)
            kc = jnp.where(use_l[:, None], c_l, kc)
            kd = jnp.where(use_l, d_l, kd)
            use_r = d_r < kd
            ku = jnp.where(use_r, u_r, ku)
            kc = jnp.where(use_r[:, None], c_r, kc)
            kd = jnp.where(use_r, d_r, kd)
            take = near_kink & (kd <= bd)
            return (
                jnp.where(take, ku, bu),
                jnp.where(take[:, None], kc, bc),
                jnp.where(take, kd, bd),
            )

        u_fin, c0_fin, dist_fin = jax.lax.cond(
            jnp.any(near_kink),
            _refine_kink,
            lambda cur: cur,
            (u_fin, c0_fin, dist_fin),
        )

    if u0_s is None:
        end_lo = jnp.full_like(u_fin, u_min)
        end_hi = jnp.full_like(u_fin, u_max)
        c_lo = _eval_curve_ders(end_lo, p_flat, w_flat, batch_idx, knots, degree, 0)[0]
        c_hi = _eval_curve_ders(end_hi, p_flat, w_flat, batch_idx, knots, degree, 0)[0]
        d_lo = _safe_norm(c_lo - t_flat)
        d_hi = _safe_norm(c_hi - t_flat)
        use_lo = d_lo < dist_fin
        u_fin = jnp.where(use_lo, end_lo, u_fin)
        c0_fin = jnp.where(use_lo[:, None], c_lo, c0_fin)
        dist_fin = jnp.where(use_lo, d_lo, dist_fin)
        use_hi = d_hi < dist_fin
        u_fin = jnp.where(use_hi, end_hi, u_fin)
        c0_fin = jnp.where(use_hi[:, None], c_hi, c0_fin)
        dist_fin = jnp.where(use_hi, d_hi, dist_fin)

    return u_fin.reshape(b_size, m), c0_fin.reshape(b_size, m, dim), dist_fin.reshape(b_size, m)


def _run_surface_lm(
    u_init: jax.Array,
    v_init: jax.Array,
    u_lo: jax.Array,
    u_hi: jax.Array,
    v_lo: jax.Array,
    v_hi: jax.Array,
    fixed_span_u: jax.Array | None,
    fixed_span_v: jax.Array | None,
    t_flat: jax.Array,
    p_flat: jax.Array,
    w_flat: jax.Array | None,
    batch_idx: jax.Array | None,
    knots_u: np.ndarray,
    knots_v: np.ndarray,
    degree_u: int,
    degree_v: int,
    *,
    p_tol_lane: jax.Array | None,
    cos_eff: jax.Array,
    d2_slack: jax.Array,
    damp_min: jax.Array,
    damp_max: jax.Array,
    max_iter: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    dtype = t_flat.dtype
    eps = float(jnp.finfo(dtype).eps)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    max_du = 0.5 * (u_hi - u_lo)
    max_dv = 0.5 * (v_hi - v_lo)
    t_norm = _safe_norm(t_flat)

    def _eval(u_val: jax.Array, v_val: jax.Array) -> list[jax.Array]:
        if fixed_span_u is None:
            iu, ru = _local_rows(u_val, knots_u, degree_u, 2)
        else:
            iu, ru = _local_rows_at_span(u_val, fixed_span_u, knots_u, degree_u, 2)
        if fixed_span_v is None:
            iv, rv = _local_rows(v_val, knots_v, degree_v, 2)
        else:
            iv, rv = _local_rows_at_span(v_val, fixed_span_v, knots_v, degree_v, 2)
        return _eval_surface_from_rows(iu, ru, iv, rv, p_flat, w_flat, batch_idx, 2)

    u_start = jnp.clip(u_init, u_lo, u_hi)
    v_start = jnp.clip(v_init, v_lo, v_hi)
    s0_0, su_0, sv_0, suu_0, suv_0, svv_0 = _eval(u_start, v_start)
    r0 = s0_0 - t_flat
    dist_0 = _safe_norm(r0)
    damp_0 = jnp.full_like(u_start, 1e-8 if dtype == jnp.float64 else 1e-5)

    def _body(_: int, state: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        u, v, s0, su, sv, suu, suv, svv, dist, damp = state
        r = s0 - t_flat
        s0_norm = _safe_norm(s0)
        zero_stop = (4.0 * eps) * jnp.maximum(t_norm, s0_norm)
        (
            _,
            r_u,
            d0,
            d1,
            safe_d0,
            safe_d1,
            tgn00,
            tgn01,
            tgn11,
            th00,
            th01,
            th11,
            _,
            _,
            su_n,
            sv_n,
        ) = _equilibrate_surface_2x2(r, dist, su, sv, suu, suv, svv)

        tg0 = jnp.sum(r_u * su, axis=-1) / safe_d0
        tg1 = jnp.sum(r_u * sv, axis=-1) / safe_d1
        cos_u = jnp.abs(_safe_cos(su, r))
        cos_v = jnp.abs(_safe_cos(sv, r))

        act_u = ((u <= u_lo) & (tg0 >= 0)) | ((u >= u_hi) & (tg0 <= 0)) | (d0 <= tiny)
        act_v = ((v <= v_lo) & (tg1 >= 0)) | ((v >= v_hi) & (tg1 <= 0)) | (d1 <= tiny)
        ok_u = act_u | (cos_u <= cos_eff) | (su_n <= tiny)
        ok_v = act_v | (cos_v <= cos_eff) | (sv_n <= tiny)
        done = (ok_u & ok_v) | (dist <= zero_stop)
        if p_tol_lane is not None:
            done = done | (dist <= p_tol_lane)

        det_th = th00 * th11 - th01 * th01
        spd = (
            (th00 > 0.1 * tgn00)
            & (th11 > 0.1 * tgn11)
            & (det_th > 0.05 * jnp.maximum(tgn00 * tgn11, tiny))
        )
        a00 = jnp.where(spd, th00, tgn00)
        a01 = jnp.where(spd, th01, tgn01)
        a11 = jnp.where(spd, th11, tgn11)
        d00 = a00 * (1.0 + damp)
        d11 = a11 * (1.0 + damp)
        ok0 = d00 > tiny
        ok1 = d11 > tiny
        safe_d00 = jnp.where(ok0, d00, jnp.asarray(1.0, dtype=dtype))
        safe_d11 = jnp.where(ok1, d11, jnp.asarray(1.0, dtype=dtype))

        det_d = d00 * d11 - a01 * a01
        det_ok = ok0 & ok1 & (det_d > tiny * tiny)
        safe_det = jnp.where(det_ok, det_d, jnp.asarray(1.0, dtype=dtype))

        du_1d = jnp.where(ok0, -tg0 / safe_d00, jnp.asarray(0.0, dtype=dtype))
        dv_1d = jnp.where(ok1, -tg1 / safe_d11, jnp.asarray(0.0, dtype=dtype))
        du_free = jnp.where(det_ok, -(d11 * tg0 - a01 * tg1) / safe_det, du_1d)
        dv_free = jnp.where(det_ok, -(-a01 * tg0 + d00 * tg1) / safe_det, dv_1d)

        du_n = jnp.where(act_u, jnp.asarray(0.0, dtype=dtype), jnp.where(act_v, du_1d, du_free))
        dv_n = jnp.where(act_v, jnp.asarray(0.0, dtype=dtype), jnp.where(act_u, dv_1d, dv_free))
        du = jnp.where(done, jnp.asarray(0.0, dtype=dtype), jnp.clip(du_n / safe_d0, -max_du, max_du))
        dv = jnp.where(done, jnp.asarray(0.0, dtype=dtype), jnp.clip(dv_n / safe_d1, -max_dv, max_dv))

        u_try = jnp.clip(u + du, u_lo, u_hi)
        v_try = jnp.clip(v + dv, v_lo, v_hi)
        ns0, nsu, nsv, nsuu, nsuv, nsvv = _eval(u_try, v_try)
        nr = ns0 - t_flat
        ndist = _safe_norm(nr)
        ncos_u = jnp.abs(_safe_cos(nsu, nr))
        ncos_v = jnp.abs(_safe_cos(nsv, nr))
        cos_old2 = jnp.where(act_u, 0.0, cos_u * cos_u) + jnp.where(act_v, 0.0, cos_v * cos_v)
        cos_new2 = jnp.where(act_u, 0.0, ncos_u * ncos_u) + jnp.where(act_v, 0.0, ncos_v * ncos_v)
        improve_g = (ndist <= dist * (1.0 + d2_slack)) & (cos_new2 < cos_old2)
        accept = (~done) & ((ndist < dist) | improve_g)

        u_next = jnp.where(accept, u_try, u)
        v_next = jnp.where(accept, v_try, v)
        s0_next = jnp.where(accept[:, None], ns0, s0)
        su_next = jnp.where(accept[:, None], nsu, su)
        sv_next = jnp.where(accept[:, None], nsv, sv)
        suu_next = jnp.where(accept[:, None], nsuu, suu)
        suv_next = jnp.where(accept[:, None], nsuv, suv)
        svv_next = jnp.where(accept[:, None], nsvv, svv)
        dist_next = jnp.where(accept, ndist, dist)
        damp_next = jnp.where(
            done,
            damp,
            jnp.where(
                accept,
                jnp.maximum(damp * 0.2, damp_min),
                jnp.minimum(damp * 4.0, damp_max),
            ),
        )
        return (
            u_next,
            v_next,
            s0_next,
            su_next,
            sv_next,
            suu_next,
            suv_next,
            svv_next,
            dist_next,
            damp_next,
        )

    u_fin, v_fin, s0_fin, _, _, _, _, _, dist_fin, _ = jax.lax.fori_loop(
        0,
        max_iter,
        _body,
        (u_start, v_start, s0_0, su_0, sv_0, suu_0, suv_0, svv_0, dist_0, damp_0),
    )
    return u_fin, v_fin, s0_fin, dist_fin


def _solve_surface_forward(
    t_s: jax.Array,
    p_s: jax.Array,
    w_s: jax.Array | None,
    knots_u: np.ndarray,
    knots_v: np.ndarray,
    degree_u: int,
    degree_v: int,
    kinks_u: np.ndarray,
    kinks_v: np.ndarray,
    *,
    shared_geom: bool,
    point_tol_scaled: jax.Array | None,
    cosine_tol: float,
    max_iter: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    dtype = t_s.dtype
    eps = float(jnp.finfo(dtype).eps)
    nu, nv = p_s.shape[-3], p_s.shape[-2]
    b_size, m, dim = t_s.shape
    u_min = jnp.asarray(knots_u[degree_u], dtype=dtype)
    u_max = jnp.asarray(knots_u[nu], dtype=dtype)
    v_min = jnp.asarray(knots_v[degree_v], dtype=dtype)
    v_max = jnp.asarray(knots_v[nv], dtype=dtype)
    dom_u = u_max - u_min
    dom_v = v_max - v_min
    cos_eff = jnp.asarray(max(cosine_tol, 4.0 * eps), dtype=dtype)
    d2_slack = jnp.asarray(16.0 * eps, dtype=dtype)
    damp_min = jnp.asarray(1e-14 if dtype == jnp.float64 else 1e-7, dtype=dtype)
    damp_max = jnp.asarray(1e12 if dtype == jnp.float64 else 1e8, dtype=dtype)

    if shared_geom:
        p_flat = p_s[0]
        w_flat = None if w_s is None else w_s[0]
        batch_idx = None
    else:
        p_flat = p_s
        w_flat = w_s
        batch_idx = jnp.repeat(jnp.arange(b_size, dtype=jnp.int32), m)

    t_flat = t_s.reshape(b_size * m, dim)

    ug_np = _axis_sample_params(knots_u, degree_u, nu, 16, 12)
    vg_np = _axis_sample_params(knots_v, degree_v, nv, 16, 12)
    ug = jnp.asarray(ug_np, dtype=dtype)
    vg = jnp.asarray(vg_np, dtype=dtype)
    kv_len = vg_np.shape[0]
    s_grid = _eval_surface_grid(ug, vg, p_s, w_s, knots_u, knots_v, degree_u, degree_v)
    idx0 = _nearest_grid_indices(t_s, s_grid, shared_geom)
    u_init = ug[idx0 // kv_len].reshape(b_size * m)
    v_init = vg[idx0 % kv_len].reshape(b_size * m)

    p_tol_lane = (
        None
        if point_tol_scaled is None
        else (point_tol_scaled.reshape(b_size, 1) * jnp.ones((b_size, m), dtype=dtype)).reshape(
            b_size * m
        )
    )
    u_lo_all = jnp.full_like(u_init, u_min)
    u_hi_all = jnp.full_like(u_init, u_max)
    v_lo_all = jnp.full_like(v_init, v_min)
    v_hi_all = jnp.full_like(v_init, v_max)
    u_fin, v_fin, s0_fin, dist_fin = _run_surface_lm(
        u_init,
        v_init,
        u_lo_all,
        u_hi_all,
        v_lo_all,
        v_hi_all,
        None,
        None,
        t_flat,
        p_flat,
        w_flat,
        batch_idx,
        knots_u,
        knots_v,
        degree_u,
        degree_v,
        p_tol_lane=p_tol_lane,
        cos_eff=cos_eff,
        d2_slack=d2_slack,
        damp_min=damp_min,
        damp_max=damp_max,
        max_iter=max_iter,
    )

    if kinks_u.size > 0 or kinks_v.size > 0:
        ku_j = jnp.asarray(knots_u, dtype=dtype)
        kv_j = jnp.asarray(knots_v, dtype=dtype)
        if kinks_u.size > 0:
            kinks_uj = jnp.asarray(kinks_u, dtype=dtype)
            diffs_u = jnp.abs(u_init[:, None] - kinks_uj[None, :])
            at_kink_u = jnp.min(diffs_u, axis=-1) <= (4.0 * eps) * dom_u
            kink_u = kinks_uj[jnp.argmin(diffs_u, axis=-1)]
            span_lu = jnp.maximum(jnp.searchsorted(ku_j, kink_u, side="left") - 1, degree_u)
            span_ru = jnp.minimum(
                jnp.searchsorted(ku_j, kink_u, side="right") - 1, len(knots_u) - degree_u - 2
            )
            lo_lu = ku_j[span_lu]
            hi_ru = ku_j[span_ru + 1]
        else:
            at_kink_u = jnp.zeros_like(u_init, dtype=jnp.bool_)
            kink_u = u_init
            span_lu = span_ru = None
            lo_lu = hi_ru = u_init

        if kinks_v.size > 0:
            kinks_vj = jnp.asarray(kinks_v, dtype=dtype)
            diffs_v = jnp.abs(v_init[:, None] - kinks_vj[None, :])
            at_kink_v = jnp.min(diffs_v, axis=-1) <= (4.0 * eps) * dom_v
            kink_v = kinks_vj[jnp.argmin(diffs_v, axis=-1)]
            span_lv = jnp.maximum(jnp.searchsorted(kv_j, kink_v, side="left") - 1, degree_v)
            span_rv = jnp.minimum(
                jnp.searchsorted(kv_j, kink_v, side="right") - 1, len(knots_v) - degree_v - 2
            )
            lo_lv = kv_j[span_lv]
            hi_rv = kv_j[span_rv + 1]
        else:
            at_kink_v = jnp.zeros_like(v_init, dtype=jnp.bool_)
            kink_v = v_init
            span_lv = span_rv = None
            lo_lv = hi_rv = v_init

        any_kink = at_kink_u | at_kink_v

        def _update_best(
            best: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
            cand: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
            mask: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            bu, bv, bs, bd = best
            cu, cv, cs, cd = cand
            take = mask & (cd < bd)
            return (
                jnp.where(take, cu, bu),
                jnp.where(take, cv, bv),
                jnp.where(take[:, None], cs, bs),
                jnp.where(take, cd, bd),
            )

        def _refine_kink_surf(
            cur: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            bu, bv, bs, bd = cur
            ku0 = jnp.where(at_kink_u, kink_u, u_init)
            kv0 = jnp.where(at_kink_v, kink_v, v_init)
            sk = _eval_surface_ders(
                ku0, kv0, p_flat, w_flat, batch_idx, knots_u, knots_v, degree_u, degree_v, 0
            )[0]
            dk = _safe_norm(sk - t_flat)
            best = (
                jnp.where(any_kink, ku0, bu),
                jnp.where(any_kink, kv0, bv),
                jnp.where(any_kink[:, None], sk, bs),
                jnp.where(any_kink, dk, bd),
            )

            def _try_branch(
                u0_b: jax.Array,
                v0_b: jax.Array,
                ulo_b: jax.Array,
                uhi_b: jax.Array,
                vlo_b: jax.Array,
                vhi_b: jax.Array,
                su_b: jax.Array | None,
                sv_b: jax.Array | None,
                mask_b: jax.Array,
            ) -> None:
                nonlocal best
                cand = _run_surface_lm(
                    u0_b,
                    v0_b,
                    ulo_b,
                    uhi_b,
                    vlo_b,
                    vhi_b,
                    su_b,
                    sv_b,
                    t_flat,
                    p_flat,
                    w_flat,
                    batch_idx,
                    knots_u,
                    knots_v,
                    degree_u,
                    degree_v,
                    p_tol_lane=p_tol_lane,
                    cos_eff=cos_eff,
                    d2_slack=d2_slack,
                    damp_min=damp_min,
                    damp_max=damp_max,
                    max_iter=max_iter,
                )
                best = _update_best(best, cand, mask_b)

            if span_lu is not None and span_ru is not None:
                _try_branch(
                    kink_u, v_init, lo_lu, kink_u, v_lo_all, v_hi_all, span_lu, None, at_kink_u & (~at_kink_v)
                )
                _try_branch(
                    kink_u, v_init, kink_u, hi_ru, v_lo_all, v_hi_all, span_ru, None, at_kink_u & (~at_kink_v)
                )
            if span_lv is not None and span_rv is not None:
                _try_branch(
                    u_init, kink_v, u_lo_all, u_hi_all, lo_lv, kink_v, None, span_lv, at_kink_v & (~at_kink_u)
                )
                _try_branch(
                    u_init, kink_v, u_lo_all, u_hi_all, kink_v, hi_rv, None, span_rv, at_kink_v & (~at_kink_u)
                )
            if (
                span_lu is not None
                and span_ru is not None
                and span_lv is not None
                and span_rv is not None
            ):
                both = at_kink_u & at_kink_v
                for u_lo_q, u_hi_q, su_q in ((lo_lu, kink_u, span_lu), (kink_u, hi_ru, span_ru)):
                    for v_lo_q, v_hi_q, sv_q in ((lo_lv, kink_v, span_lv), (kink_v, hi_rv, span_rv)):
                        _try_branch(kink_u, kink_v, u_lo_q, u_hi_q, v_lo_q, v_hi_q, su_q, sv_q, both)

            take = any_kink & (best[3] <= bd)
            return (
                jnp.where(take, best[0], bu),
                jnp.where(take, best[1], bv),
                jnp.where(take[:, None], best[2], bs),
                jnp.where(take, best[3], bd),
            )

        u_fin, v_fin, s0_fin, dist_fin = jax.lax.cond(
            jnp.any(any_kink),
            _refine_kink_surf,
            lambda cur: cur,
            (u_fin, v_fin, s0_fin, dist_fin),
        )

    return (
        u_fin.reshape(b_size, m),
        v_fin.reshape(b_size, m),
        s0_fin.reshape(b_size, m, dim),
        dist_fin.reshape(b_size, m),
    )


def _curve_vjp_backward(
    t_s: jax.Array,
    p_s: jax.Array,
    w_s: jax.Array | None,
    u_bm: jax.Array,
    safe_scale: jax.Array,
    safe_w: jax.Array | None,
    knots: np.ndarray,
    degree: int,
    kinks: np.ndarray,
    *,
    batch: tuple[int, ...],
    shared_geom: bool,
    squared: bool,
    distance_only: bool,
    g_u: jax.Array | None,
    g_pts: jax.Array | None,
    g_d: jax.Array,
    t_shape: tuple[int, ...],
    p_shape: tuple[int, ...],
    w_shape: tuple[int, ...] | None,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    dtype = t_s.dtype
    b_size, m, dim = t_s.shape
    n_ctrl = p_s.shape[-2]
    is_f64 = dtype == jnp.float64
    u_min = jnp.asarray(knots[degree], dtype=dtype)
    u_max = jnp.asarray(knots[n_ctrl], dtype=dtype)
    dom_w = u_max - u_min
    eps_u = jnp.asarray((1e-12 if is_f64 else 1e-5), dtype=dtype) * dom_w
    kkt_tol = 1e-12 if is_f64 else 1e-5
    sing_tol = jnp.asarray(1e-10 if is_f64 else 1e-5, dtype=dtype)
    zero_rel = jnp.asarray(1e-14 if is_f64 else 1e-6, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)

    if shared_geom:
        p_flat = p_s[0]
        w_flat = None if w_s is None else w_s[0]
        batch_idx = None
    else:
        p_flat = p_s
        w_flat = w_s
        batch_idx = jnp.repeat(jnp.arange(b_size, dtype=jnp.int32), m)

    u_flat = jax.lax.stop_gradient(u_bm.reshape(b_size * m))
    t_flat = t_s.reshape(b_size * m, dim)
    gd_flat = g_d.reshape(b_size * m)
    scale_flat = (
        safe_scale.reshape(1 if shared_geom else b_size, 1) * jnp.ones((b_size, m), dtype=dtype)
    ).reshape(b_size * m)

    order = 0 if distance_only else 2
    ders = _eval_curve_ders(u_flat, p_flat, w_flat, batch_idx, knots, degree, order)
    c0 = ders[0]
    r_s = c0 - t_flat
    dist_s = _safe_norm(r_s)
    t_norm = _safe_norm(t_flat)
    c_norm = _safe_norm(c0)
    zero_tol = zero_rel * jnp.maximum(jnp.maximum(t_norm, c_norm), tiny)
    safe_d = jnp.where(dist_s > zero_tol, dist_s, jnp.asarray(1.0, dtype=dtype))
    if squared:
        env = (2.0 * gd_flat * scale_flat)[:, None] * r_s
    else:
        env = jnp.where(
            (dist_s > zero_tol)[:, None],
            gd_flat[:, None] * (r_s / safe_d[:, None]),
            jnp.asarray(0.0, dtype=dtype),
        )

    if distance_only:
        gx_flat = -env
        gc0 = env
        _, pull = jax.vjp(
            lambda pf, wf: _eval_curve_ders(u_flat, pf, wf, batch_idx, knots, degree, 0)[0],
            p_flat,
            w_flat,
        )
        gp_s, gw_s = pull(gc0)
    else:
        c1, c2 = ders[1], ders[2]
        gu_flat = (
            jnp.zeros(b_size * m, dtype=dtype) if g_u is None else g_u.reshape(b_size * m)
        )
        gp_in = (
            jnp.zeros((b_size * m, dim), dtype=dtype)
            if g_pts is None
            else g_pts.reshape(b_size * m, dim)
        )
        bar_u_pts = jnp.sum(gp_in * c1, axis=-1)
        cos_f = _safe_cos(c1, r_s)
        clamped = ((u_flat <= u_min + eps_u) & (cos_f > kkt_tol)) | (
            (u_flat >= u_max - eps_u) & (cos_f < -kkt_tol)
        )
        clamped = clamped | _kink_clamped_curve(
            u_flat, t_flat, p_flat, w_flat, batch_idx, knots, degree, kinks, eps_u, kkt_tol
        )
        speed2 = jnp.sum(c1 * c1, axis=-1)
        rc2 = jnp.sum(r_s * c2, axis=-1)
        c2_norm = _safe_norm(c2)
        h = speed2 + rc2
        s_h = speed2 + dist_s * c2_norm
        singular = (s_h <= tiny) | (h <= sing_tol * s_h)
        inactive = (~clamped) & (~singular)
        safe_h = jnp.where(inactive, h, jnp.asarray(1.0, dtype=dtype))
        lam = jnp.where(
            inactive, -(bar_u_pts + gu_flat / scale_flat) / safe_h, jnp.asarray(0.0, dtype=dtype)
        )
        tan_term = lam[:, None] * c1
        gx_flat = -(env + tan_term)
        gc0 = gp_in + env + tan_term
        gc1 = lam[:, None] * r_s
        _, pull = jax.vjp(
            lambda pf, wf: _eval_curve_ders(u_flat, pf, wf, batch_idx, knots, degree, 1),
            p_flat,
            w_flat,
        )
        gp_s, gw_s = pull([gc0, gc1])

    gt = _reduce_to_shape(gx_flat.reshape(*batch, m, dim), t_shape)
    if shared_geom:
        gp = gp_s.reshape(p_shape)
        if gw_s is None or w_shape is None or safe_w is None:
            return gt, gp, None
        gw = (gw_s * (safe_scale[0, 0, 0] / safe_w[0])).reshape(w_shape)
        return gt, gp, gw
    gp = _reduce_to_shape(gp_s.reshape(*batch, n_ctrl, dim), p_shape)
    if gw_s is None or w_shape is None or safe_w is None:
        return gt, gp, None
    gw = _reduce_to_shape(
        (gw_s * (safe_scale[:, 0, :] / safe_w)).reshape(*batch, n_ctrl), w_shape
    )
    return gt, gp, gw


def _surface_vjp_backward(
    t_s: jax.Array,
    p_s: jax.Array,
    w_s: jax.Array | None,
    u_bm: jax.Array,
    v_bm: jax.Array,
    safe_scale: jax.Array,
    safe_w: jax.Array | None,
    knots_u: np.ndarray,
    knots_v: np.ndarray,
    degree_u: int,
    degree_v: int,
    kinks_u: np.ndarray,
    kinks_v: np.ndarray,
    *,
    batch: tuple[int, ...],
    shared_geom: bool,
    squared: bool,
    distance_only: bool,
    g_u: jax.Array | None,
    g_v: jax.Array | None,
    g_pts: jax.Array | None,
    g_d: jax.Array,
    t_shape: tuple[int, ...],
    p_shape: tuple[int, ...],
    w_shape: tuple[int, ...] | None,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    dtype = t_s.dtype
    b_size, m, dim = t_s.shape
    nu, nv = p_s.shape[-3], p_s.shape[-2]
    is_f64 = dtype == jnp.float64
    u_min = jnp.asarray(knots_u[degree_u], dtype=dtype)
    u_max = jnp.asarray(knots_u[nu], dtype=dtype)
    v_min = jnp.asarray(knots_v[degree_v], dtype=dtype)
    v_max = jnp.asarray(knots_v[nv], dtype=dtype)
    eps_u = jnp.asarray((1e-12 if is_f64 else 1e-5), dtype=dtype) * (u_max - u_min)
    eps_v = jnp.asarray((1e-12 if is_f64 else 1e-5), dtype=dtype) * (v_max - v_min)
    kkt_tol = 1e-12 if is_f64 else 1e-5
    sing_tol = jnp.asarray(1e-10 if is_f64 else 1e-5, dtype=dtype)
    zero_rel = jnp.asarray(1e-14 if is_f64 else 1e-6, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)

    if shared_geom:
        p_flat = p_s[0]
        w_flat = None if w_s is None else w_s[0]
        batch_idx = None
    else:
        p_flat = p_s
        w_flat = w_s
        batch_idx = jnp.repeat(jnp.arange(b_size, dtype=jnp.int32), m)

    u_flat = jax.lax.stop_gradient(u_bm.reshape(b_size * m))
    v_flat = jax.lax.stop_gradient(v_bm.reshape(b_size * m))
    t_flat = t_s.reshape(b_size * m, dim)
    gd_flat = g_d.reshape(b_size * m)
    scale_flat = (
        safe_scale.reshape(1 if shared_geom else b_size, 1) * jnp.ones((b_size, m), dtype=dtype)
    ).reshape(b_size * m)

    order = 0 if distance_only else 2
    ders = _eval_surface_ders(
        u_flat, v_flat, p_flat, w_flat, batch_idx, knots_u, knots_v, degree_u, degree_v, order
    )
    s0 = ders[0]
    r_s = s0 - t_flat
    dist_s = _safe_norm(r_s)
    t_norm = _safe_norm(t_flat)
    s_norm = _safe_norm(s0)
    zero_tol = zero_rel * jnp.maximum(jnp.maximum(t_norm, s_norm), tiny)
    safe_d = jnp.where(dist_s > zero_tol, dist_s, jnp.asarray(1.0, dtype=dtype))
    if squared:
        env = (2.0 * gd_flat * scale_flat)[:, None] * r_s
    else:
        env = jnp.where(
            (dist_s > zero_tol)[:, None],
            gd_flat[:, None] * (r_s / safe_d[:, None]),
            jnp.asarray(0.0, dtype=dtype),
        )

    if distance_only:
        gx_flat = -env
        gs = env
        _, pull = jax.vjp(
            lambda pf, wf: _eval_surface_ders(
                u_flat, v_flat, pf, wf, batch_idx, knots_u, knots_v, degree_u, degree_v, 0
            )[0],
            p_flat,
            w_flat,
        )
        gp_s, gw_s = pull(gs)
    else:
        su, sv, suu, suv, svv = ders[1], ders[2], ders[3], ders[4], ders[5]
        gu_flat = (
            jnp.zeros(b_size * m, dtype=dtype) if g_u is None else g_u.reshape(b_size * m)
        )
        gv_flat = (
            jnp.zeros(b_size * m, dtype=dtype) if g_v is None else g_v.reshape(b_size * m)
        )
        gp_in = (
            jnp.zeros((b_size * m, dim), dtype=dtype)
            if g_pts is None
            else g_pts.reshape(b_size * m, dim)
        )
        bar_u = jnp.sum(gp_in * su, axis=-1) + gu_flat / scale_flat
        bar_v = jnp.sum(gp_in * sv, axis=-1) + gv_flat / scale_flat

        cos_u = _safe_cos(su, r_s)
        cos_v = _safe_cos(sv, r_s)
        cu = ((u_flat <= u_min + eps_u) & (cos_u > kkt_tol)) | (
            (u_flat >= u_max - eps_u) & (cos_u < -kkt_tol)
        )
        cv = ((v_flat <= v_min + eps_v) & (cos_v > kkt_tol)) | (
            (v_flat >= v_max - eps_v) & (cos_v < -kkt_tol)
        )
        cu = cu | _kink_clamped_surface_axis(
            u_flat,
            v_flat,
            t_flat,
            p_flat,
            w_flat,
            batch_idx,
            knots_u,
            knots_v,
            degree_u,
            degree_v,
            kinks_u,
            eps_u,
            kkt_tol,
            0,
        )
        cv = cv | _kink_clamped_surface_axis(
            u_flat,
            v_flat,
            t_flat,
            p_flat,
            w_flat,
            batch_idx,
            knots_u,
            knots_v,
            degree_u,
            degree_v,
            kinks_v,
            eps_v,
            kkt_tol,
            1,
        )

        (
            r_div,
            _,
            d0,
            d1,
            safe_d0,
            safe_d1,
            _,
            _,
            _,
            th00,
            th01,
            th11,
            ts00,
            ts11,
            _,
            _,
        ) = _equilibrate_surface_2x2(r_s, dist_s, su, sv, suu, suv, svv)

        ok_00 = (d0 > tiny) & (ts00 > tiny) & jnp.isfinite(th00) & (th00 > sing_tol * ts00)
        ok_11 = (d1 > tiny) & (ts11 > tiny) & jnp.isfinite(th11) & (th11 > sing_tol * ts11)
        det = th00 * th11 - th01 * th01
        norm_sc = jnp.maximum(th00 * th00 + th01 * th01, th01 * th01 + th11 * th11)
        ok_22 = ok_00 & ok_11 & (det > sing_tol * jnp.maximum(norm_sc, tiny))

        safe_th00 = jnp.where(ok_00, th00, jnp.asarray(1.0, dtype=dtype))
        safe_th11 = jnp.where(ok_11, th11, jnp.asarray(1.0, dtype=dtype))
        safe_det = jnp.where(ok_22, det, jnp.asarray(1.0, dtype=dtype))

        bu_n = (bar_u / r_div) / safe_d0
        bv_n = (bar_v / r_div) / safe_d1
        lu_2n = jnp.where(
            ok_22, -(th11 * bu_n - th01 * bv_n) / safe_det, jnp.asarray(0.0, dtype=dtype)
        )
        lv_2n = jnp.where(
            ok_22, -(-th01 * bu_n + th00 * bv_n) / safe_det, jnp.asarray(0.0, dtype=dtype)
        )
        lu_1d = jnp.where(ok_00, -bu_n / safe_th00, jnp.asarray(0.0, dtype=dtype)) / safe_d0
        lv_1d = jnp.where(ok_11, -bv_n / safe_th11, jnp.asarray(0.0, dtype=dtype)) / safe_d1

        lam_u = jnp.where(
            cu, jnp.asarray(0.0, dtype=dtype), jnp.where(cv, lu_1d, lu_2n / safe_d0)
        )
        lam_v = jnp.where(
            cv, jnp.asarray(0.0, dtype=dtype), jnp.where(cu, lv_1d, lv_2n / safe_d1)
        )

        tan_comb = lam_u[:, None] * su + lam_v[:, None] * sv
        gx_flat = -(env + tan_comb)
        gs = gp_in + env + tan_comb
        gsu = lam_u[:, None] * r_s
        gsv = lam_v[:, None] * r_s
        _, pull = jax.vjp(
            lambda pf, wf: _eval_surface_ders(
                u_flat, v_flat, pf, wf, batch_idx, knots_u, knots_v, degree_u, degree_v, 1
            ),
            p_flat,
            w_flat,
        )
        gp_s, gw_s = pull([gs, gsu, gsv])

    gt = _reduce_to_shape(gx_flat.reshape(*batch, m, dim), t_shape)
    if shared_geom:
        gp = gp_s.reshape(p_shape)
        if gw_s is None or w_shape is None or safe_w is None:
            return gt, gp, None
        gw = (gw_s * (safe_scale[0, 0, 0] / safe_w[0])).reshape(w_shape)
        return gt, gp, gw
    gp = _reduce_to_shape(gp_s.reshape(*batch, nu, nv, dim), p_shape)
    if gw_s is None or w_shape is None or safe_w is None:
        return gt, gp, None
    gw = _reduce_to_shape(
        (gw_s * (safe_scale[:, 0, :][:, None] / safe_w)).reshape(*batch, nu, nv),
        w_shape,
    )
    return gt, gp, gw


def project_curve_device(
    targets: jax.Array,
    ctrlpts: jax.Array,
    knots: np.ndarray,
    degree: int,
    weights: jax.Array | None,
    init_u: jax.Array | None,
    *,
    squared: bool,
    point_tol: float | None,
    cosine_tol: float,
    max_iter: int,
    distance_only: bool,
    batch: tuple[int, ...],
    shared_geom: bool,
    out_dtype: Any,
) -> Any:
    t_orig_dt = targets.dtype
    p_orig_dt = ctrlpts.dtype
    w_orig_dt = None if weights is None else weights.dtype
    t_shape = tuple(targets.shape)
    p_shape = tuple(ctrlpts.shape)
    w_shape = None if weights is None else tuple(weights.shape)
    m, dim = t_shape[-2], t_shape[-1]
    n_ctrl = p_shape[-2]
    b_size = math.prod(batch) if batch else 1
    u_shape = (*batch, m)
    pts_shape = (*batch, m, dim)
    kinks = _interior_kinks(knots, degree, n_ctrl)

    def _prepare(
        t_in: jax.Array, p_in: jax.Array, w_in: jax.Array | None, u0_in: jax.Array | None
    ) -> tuple[Any, ...]:
        t_w = t_in.astype(out_dtype)
        p_w = p_in.astype(out_dtype)
        w_w = None if w_in is None else w_in.astype(out_dtype)
        t_b = jnp.broadcast_to(t_w, (*batch, m, dim)).reshape(b_size, m, dim)
        if shared_geom:
            p_b = p_w.reshape(1, n_ctrl, dim)
            w_b = None if w_w is None else w_w.reshape(1, n_ctrl)
        else:
            p_b = jnp.broadcast_to(p_w, (*batch, n_ctrl, dim)).reshape(b_size, n_ctrl, dim)
            w_b = (
                None
                if w_w is None
                else jnp.broadcast_to(w_w, (*batch, n_ctrl)).reshape(b_size, n_ctrl)
            )
        u0_b = (
            None
            if u0_in is None
            else jnp.broadcast_to(u0_in.astype(out_dtype), (*batch, m)).reshape(b_size, m)
        )
        valid_w = (
            None
            if w_b is None
            else jax.lax.stop_gradient(jnp.all(jnp.isfinite(w_b) & (w_b > 0), axis=-1))
        )
        w_safe = (
            None
            if w_b is None
            else jnp.where(valid_w[..., None], w_b, jnp.ones_like(w_b))
        )
        t_s, p_s, w_s, origin, safe_scale, safe_w = _normalize_curve_inputs(
            t_b, p_b, w_safe, shared_geom=shared_geom
        )
        p_tol_s = (
            None
            if point_tol is None
            else jnp.asarray(point_tol, dtype=out_dtype) / safe_scale.reshape(b_size if not shared_geom else 1)
        )
        if point_tol is not None and shared_geom and b_size > 1:
            p_tol_s = jnp.broadcast_to(p_tol_s, (b_size,))
        return t_s, p_s, w_s, u0_b, origin, safe_scale, safe_w, p_tol_s, valid_w

    def _run_fwd(
        t_in: jax.Array, p_in: jax.Array, w_in: jax.Array | None, u0_in: jax.Array | None
    ) -> tuple[Any, Any]:
        t_s, p_s, w_s, u0_b, origin, safe_scale, safe_w, p_tol_s, valid_w = _prepare(
            t_in, p_in, w_in, u0_in
        )
        u_bm, pts_s, dist_s = _solve_curve_forward(
            t_s,
            p_s,
            w_s,
            u0_b,
            knots,
            degree,
            kinks,
            shared_geom=shared_geom,
            point_tol_scaled=p_tol_s,
            cosine_tol=cosine_tol,
            max_iter=max_iter,
        )
        dist = dist_s * safe_scale[..., 0]
        d_out = dist * dist if squared else dist
        pts_bm = origin + pts_s * safe_scale
        if valid_w is not None:
            w_mask = valid_w[:, None]
            d_out = jnp.where(w_mask, d_out, jnp.asarray(jnp.nan, dtype=out_dtype))
            u_bm = jnp.where(w_mask, u_bm, jnp.asarray(jnp.nan, dtype=out_dtype))
            pts_bm = jnp.where(w_mask[..., None], pts_bm, jnp.asarray(jnp.nan, dtype=out_dtype))
        d_out = d_out.reshape(u_shape)
        if distance_only:
            out: Any = d_out
        else:
            out = (u_bm.reshape(u_shape), pts_bm.reshape(pts_shape), d_out)
        res = (t_s, p_s, w_s, u_bm, safe_scale, safe_w, u0_in, valid_w)
        return out, res

    @jax.custom_vjp
    def _op(
        t_in: jax.Array, p_in: jax.Array, w_in: jax.Array | None, u0_in: jax.Array | None
    ) -> Any:
        return _run_fwd(t_in, p_in, w_in, u0_in)[0]

    def _op_fwd(
        t_in: jax.Array, p_in: jax.Array, w_in: jax.Array | None, u0_in: jax.Array | None
    ) -> tuple[Any, Any]:
        return _run_fwd(t_in, p_in, w_in, u0_in)

    def _op_bwd(res: Any, g: Any) -> tuple[Any, Any, Any, Any]:
        t_s, p_s, w_s, u_bm, safe_scale, safe_w, u0_in, valid_w = res
        if distance_only:
            g_u, g_pts, g_d = None, None, g.astype(out_dtype)
        else:
            g_u, g_pts, g_d = (x.astype(out_dtype) for x in g)
        gt, gp, gw = _curve_vjp_backward(
            t_s,
            p_s,
            w_s,
            u_bm,
            safe_scale,
            safe_w,
            knots,
            degree,
            kinks,
            batch=batch,
            shared_geom=shared_geom,
            squared=squared,
            distance_only=distance_only,
            g_u=g_u,
            g_pts=g_pts,
            g_d=g_d,
            t_shape=t_shape,
            p_shape=p_shape,
            w_shape=w_shape,
        )
        if valid_w is not None:
            all_ok = jnp.all(valid_w)
            gt = jnp.where(all_ok, gt, jnp.asarray(jnp.nan, dtype=out_dtype))
            gp = jnp.where(all_ok, gp, jnp.asarray(jnp.nan, dtype=out_dtype))
            if gw is not None:
                gw = jnp.where(all_ok, gw, jnp.asarray(jnp.nan, dtype=out_dtype))
        return (
            gt.astype(t_orig_dt),
            gp.astype(p_orig_dt),
            None if gw is None else gw.astype(w_orig_dt),
            None if u0_in is None else jnp.zeros_like(u0_in),
        )

    _op.defvjp(_op_fwd, _op_bwd)
    return _op(targets, ctrlpts, weights, init_u)


def project_surface_device(
    targets: jax.Array,
    ctrlpts: jax.Array,
    knots_u: np.ndarray,
    knots_v: np.ndarray,
    degree_u: int,
    degree_v: int,
    weights: jax.Array | None,
    *,
    squared: bool,
    point_tol: float | None,
    cosine_tol: float,
    max_iter: int,
    distance_only: bool,
    batch: tuple[int, ...],
    shared_geom: bool,
    out_dtype: Any,
) -> Any:
    t_orig_dt = targets.dtype
    p_orig_dt = ctrlpts.dtype
    w_orig_dt = None if weights is None else weights.dtype
    t_shape = tuple(targets.shape)
    p_shape = tuple(ctrlpts.shape)
    w_shape = None if weights is None else tuple(weights.shape)
    m, dim = t_shape[-2], t_shape[-1]
    nu, nv = p_shape[-3], p_shape[-2]
    b_size = math.prod(batch) if batch else 1
    u_shape = (*batch, m)
    pts_shape = (*batch, m, dim)
    kinks_u = _interior_kinks(knots_u, degree_u, nu)
    kinks_v = _interior_kinks(knots_v, degree_v, nv)

    def _prepare(
        t_in: jax.Array, p_in: jax.Array, w_in: jax.Array | None
    ) -> tuple[Any, ...]:
        t_w = t_in.astype(out_dtype)
        p_w = p_in.astype(out_dtype)
        w_w = None if w_in is None else w_in.astype(out_dtype)
        t_b = jnp.broadcast_to(t_w, (*batch, m, dim)).reshape(b_size, m, dim)
        if shared_geom:
            p_b = p_w.reshape(1, nu, nv, dim)
            w_b = None if w_w is None else w_w.reshape(1, nu, nv)
        else:
            p_b = jnp.broadcast_to(p_w, (*batch, nu, nv, dim)).reshape(b_size, nu, nv, dim)
            w_b = (
                None
                if w_w is None
                else jnp.broadcast_to(w_w, (*batch, nu, nv)).reshape(b_size, nu, nv)
            )
        valid_w = (
            None
            if w_b is None
            else jax.lax.stop_gradient(jnp.all(jnp.isfinite(w_b) & (w_b > 0), axis=(-2, -1)))
        )
        w_safe = (
            None
            if w_b is None
            else jnp.where(valid_w[..., None, None], w_b, jnp.ones_like(w_b))
        )
        t_s, p_s, w_s, origin, safe_scale, safe_w = _normalize_surface_inputs(
            t_b, p_b, w_safe, shared_geom=shared_geom
        )
        p_tol_s = (
            None
            if point_tol is None
            else jnp.asarray(point_tol, dtype=out_dtype)
            / safe_scale.reshape(b_size if not shared_geom else 1)
        )
        if point_tol is not None and shared_geom and b_size > 1:
            p_tol_s = jnp.broadcast_to(p_tol_s, (b_size,))
        return t_s, p_s, w_s, origin, safe_scale, safe_w, p_tol_s, valid_w

    def _run_fwd(
        t_in: jax.Array, p_in: jax.Array, w_in: jax.Array | None
    ) -> tuple[Any, Any]:
        t_s, p_s, w_s, origin, safe_scale, safe_w, p_tol_s, valid_w = _prepare(
            t_in, p_in, w_in
        )
        u_bm, v_bm, pts_s, dist_s = _solve_surface_forward(
            t_s,
            p_s,
            w_s,
            knots_u,
            knots_v,
            degree_u,
            degree_v,
            kinks_u,
            kinks_v,
            shared_geom=shared_geom,
            point_tol_scaled=p_tol_s,
            cosine_tol=cosine_tol,
            max_iter=max_iter,
        )
        dist = dist_s * safe_scale[..., 0]
        d_out = dist * dist if squared else dist
        pts_bm = origin + pts_s * safe_scale
        if valid_w is not None:
            w_mask = valid_w[:, None]
            d_out = jnp.where(w_mask, d_out, jnp.asarray(jnp.nan, dtype=out_dtype))
            u_bm = jnp.where(w_mask, u_bm, jnp.asarray(jnp.nan, dtype=out_dtype))
            v_bm = jnp.where(w_mask, v_bm, jnp.asarray(jnp.nan, dtype=out_dtype))
            pts_bm = jnp.where(w_mask[..., None], pts_bm, jnp.asarray(jnp.nan, dtype=out_dtype))
        d_out = d_out.reshape(u_shape)
        if distance_only:
            out: Any = d_out
        else:
            out = (u_bm.reshape(u_shape), v_bm.reshape(u_shape), pts_bm.reshape(pts_shape), d_out)
        res = (t_s, p_s, w_s, u_bm, v_bm, safe_scale, safe_w, valid_w)
        return out, res

    @jax.custom_vjp
    def _op(t_in: jax.Array, p_in: jax.Array, w_in: jax.Array | None) -> Any:
        return _run_fwd(t_in, p_in, w_in)[0]

    def _op_fwd(t_in: jax.Array, p_in: jax.Array, w_in: jax.Array | None) -> tuple[Any, Any]:
        return _run_fwd(t_in, p_in, w_in)

    def _op_bwd(res: Any, g: Any) -> tuple[Any, Any, Any]:
        t_s, p_s, w_s, u_bm, v_bm, safe_scale, safe_w, valid_w = res
        if distance_only:
            g_u, g_v, g_pts, g_d = None, None, None, g.astype(out_dtype)
        else:
            g_u, g_v, g_pts, g_d = (x.astype(out_dtype) for x in g)
        gt, gp, gw = _surface_vjp_backward(
            t_s,
            p_s,
            w_s,
            u_bm,
            v_bm,
            safe_scale,
            safe_w,
            knots_u,
            knots_v,
            degree_u,
            degree_v,
            kinks_u,
            kinks_v,
            batch=batch,
            shared_geom=shared_geom,
            squared=squared,
            distance_only=distance_only,
            g_u=g_u,
            g_v=g_v,
            g_pts=g_pts,
            g_d=g_d,
            t_shape=t_shape,
            p_shape=p_shape,
            w_shape=w_shape,
        )
        if valid_w is not None:
            all_ok = jnp.all(valid_w)
            gt = jnp.where(all_ok, gt, jnp.asarray(jnp.nan, dtype=out_dtype))
            gp = jnp.where(all_ok, gp, jnp.asarray(jnp.nan, dtype=out_dtype))
            if gw is not None:
                gw = jnp.where(all_ok, gw, jnp.asarray(jnp.nan, dtype=out_dtype))
        return (
            gt.astype(t_orig_dt),
            gp.astype(p_orig_dt),
            None if gw is None else gw.astype(w_orig_dt),
        )

    _op.defvjp(_op_fwd, _op_bwd)
    return _op(targets, ctrlpts, weights)
