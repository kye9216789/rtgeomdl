from __future__ import annotations

import math

import numpy as np

from rtgeomdl._core import (
    DomainError,
    NurbsCurve,
    _project_curve_vjp_saved,
    _project_curve_distance_vjp_saved,
    NurbsError,
    NurbsSurface,
    basis_matrix_csr,
    project_curve_distance_vjp,
    project_curve_vjp,
    project_surface_distance_vjp,
    project_surface_vjp,
)

DENSE_BASIS_MAX_CTRL = 128
DENSE_BASIS_MAX_ELEMS = 262_144


def reduce_broadcast_grad(grad: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    if grad.shape == target_shape:
        return grad
    ndim_diff = grad.ndim - len(target_shape)
    axes: list[int] = list(range(ndim_diff))
    for i, dim_size in enumerate(target_shape):
        if dim_size == 1 and grad.shape[ndim_diff + i] != 1:
            axes.append(ndim_diff + i)
    out = grad.sum(axis=tuple(axes), keepdims=True) if axes else grad
    return np.ascontiguousarray(out.reshape(target_shape), dtype=np.float64)


def extract_banded_basis(
    kv: np.ndarray,
    degree: int,
    u: np.ndarray,
    deriv_order: int = 0,
) -> tuple[np.ndarray, np.ndarray, int]:
    deg = int(degree)
    p1 = deg + 1
    m = u.shape[0]
    n_ctrl = kv.shape[0] - p1
    if deriv_order < 0:
        raise ValueError(f"deriv_order must be non-negative, got {deriv_order}")
    if m == 0:
        _, _, _, shape = basis_matrix_csr(kv, deg, u, 0)
        return (
            np.empty((0, p1), dtype=np.int64),
            np.empty((0, deriv_order + 1, p1), dtype=np.float64),
            shape[1],
        )

    vals_list: list[np.ndarray] = []
    col_indices: np.ndarray | None = None
    for k in range(deriv_order + 1):
        if k <= deg:
            data, indices, _indptr, shape = basis_matrix_csr(kv, deg, u, k)
            n_ctrl = shape[1]
            if col_indices is None:
                col_indices = np.ascontiguousarray(indices.reshape(m, p1), dtype=np.int64)
            vals_list.append(np.ascontiguousarray(data.reshape(m, p1), dtype=np.float64))
        else:
            vals_list.append(np.zeros((m, p1), dtype=np.float64))
    basis_vals = np.stack(vals_list, axis=1)
    assert col_indices is not None
    return col_indices, basis_vals, n_ctrl


def extract_surface_v_basis(
    knots: np.ndarray, degree: int, vs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    try:
        return extract_banded_basis(knots, degree, vs)
    except DomainError as exc:
        message = str(exc)
        if not message.startswith("parameter u = "):
            raise
        raise DomainError(message.replace("parameter u = ", "parameter v = ", 1)) from None


def build_dense_basis_chunk(
    col_idx_np: np.ndarray, basis_np: np.ndarray, n_ctrl: int
) -> np.ndarray:
    m, k1, _ = basis_np.shape
    rows = np.arange(m, dtype=np.int64)[:, None]
    if k1 == 1:
        dense = np.zeros((m, n_ctrl), dtype=np.float64)
        dense[rows, col_idx_np] = basis_np[:, 0, :]
        return dense
    dense = np.zeros((m, k1, n_ctrl), dtype=np.float64)
    for k in range(k1):
        dense[rows, k, col_idx_np] = basis_np[:, k, :]
    return np.ascontiguousarray(dense.reshape(m * k1, n_ctrl))


def build_dense_basis(
    col_idx_np: np.ndarray,
    basis_np: np.ndarray,
    n_ctrl: int,
    *,
    max_ctrl: int | None = DENSE_BASIS_MAX_CTRL,
    max_elems: int = DENSE_BASIS_MAX_ELEMS,
) -> np.ndarray | None:
    m, k1, _ = basis_np.shape
    if m == 0 or n_ctrl == 0:
        return None
    if max_ctrl is not None and n_ctrl > max_ctrl:
        return None
    if m * k1 * n_ctrl > max_elems:
        return None
    return build_dense_basis_chunk(col_idx_np, basis_np, n_ctrl)


def snap_params_to_domain(
    u_f64: np.ndarray, knots_np: np.ndarray, degree: int, eps: float | None
) -> np.ndarray:
    if eps is None or u_f64.size == 0:
        return u_f64
    n_ctrl = knots_np.shape[0] - degree - 1
    if n_ctrl <= degree or degree < 0:
        return u_f64
    u_min = float(knots_np[degree])
    u_max = float(knots_np[n_ctrl])
    if not (math.isfinite(u_min) and math.isfinite(u_max) and u_min < u_max):
        return u_f64
    tol_scale = 2.0 * eps
    span = u_max - u_min
    span_f = span if math.isfinite(span) else 0.0
    tol_lo = tol_scale * max(abs(u_min), span_f)
    tol_hi = tol_scale * max(abs(u_max), span_f)
    # The expanded bounds can overflow to infinity. Leave nonfinite
    # samples untouched for the caller's canonical domain validation.
    finite = np.isfinite(u_f64)
    lo_mask = finite & (u_f64 < u_min) & (u_f64 >= u_min - tol_lo)
    hi_mask = finite & (u_f64 > u_max) & (u_f64 <= u_max + tol_hi)
    if not (np.any(lo_mask) or np.any(hi_mask)):
        return u_f64
    out = u_f64.copy()
    out[lo_mask] = u_min
    out[hi_mask] = u_max
    return out


def validate_empty_curve_batch(
    u_np: np.ndarray,
    n_ctrl: int,
    dim: int,
    w_np: np.ndarray | None,
    shared_w: bool,
    knots_np: np.ndarray,
    degree: int,
    order: int | None = None,
    p_np: np.ndarray | None = None,
) -> None:
    if u_np.ndim != 1:
        raise ValueError(f"expected 1D u, got shape {u_np.shape}")
    if order is not None and order < 0:
        raise ValueError(f"order must be non-negative, got {order}")
    if p_np is not None and p_np.size > 0 and not bool(np.all(np.isfinite(p_np))):
        raise NurbsError("non-finite value encountered in ctrlpts")
    w_check: np.ndarray | None = None
    if w_np is not None:
        if shared_w:
            w_check = np.ascontiguousarray(w_np.reshape(w_np.shape[-1]))
        else:
            if w_np.size > 0 and not bool(np.all(np.isfinite(w_np) & (w_np > 0.0))):
                raise NurbsError("non-positive or non-finite weight encountered in weights")
            w_check = np.ones((w_np.shape[-1],), dtype=np.float64)
    dummy = NurbsCurve(degree, np.zeros((n_ctrl, dim), dtype=np.float64), knots_np, w_check)
    if order is not None:
        dummy.eval_ders_batch(np.empty(0, dtype=np.float64), order)
    if u_np.size > 0:
        u_min = float(knots_np[degree])
        u_max = float(knots_np[n_ctrl])
        if not np.all(np.isfinite(u_np)) or float(u_np.min()) < u_min or float(u_np.max()) > u_max:
            dummy.eval_batch(u_np)


def validate_empty_surface_batch(
    u_np: np.ndarray,
    v_np: np.ndarray,
    nu: int,
    nv: int,
    dim: int,
    w_np: np.ndarray | None,
    shared_w: bool,
    ku_np: np.ndarray,
    kv_np: np.ndarray,
    pu: int,
    pv: int,
    is_grid: bool,
    p_np: np.ndarray | None = None,
) -> None:
    if u_np.ndim != 1:
        raise ValueError(f"expected 1D u, got shape {u_np.shape}")
    if v_np.ndim != 1:
        raise ValueError(f"expected 1D v, got shape {v_np.shape}")
    if not is_grid and u_np.shape[0] != v_np.shape[0]:
        raise ValueError(f"expected len(u) == len(v), got {u_np.shape[0]} vs {v_np.shape[0]}")
    if p_np is not None and p_np.size > 0 and not bool(np.all(np.isfinite(p_np))):
        raise NurbsError("non-finite value encountered in ctrlpts")
    w_check: np.ndarray | None = None
    if w_np is not None:
        if shared_w:
            w_check = np.ascontiguousarray(w_np.reshape(w_np.shape[-2], w_np.shape[-1]))
        else:
            if w_np.size > 0 and not bool(np.all(np.isfinite(w_np) & (w_np > 0.0))):
                raise NurbsError("non-positive or non-finite weight encountered in weights")
            w_check = np.ones((w_np.shape[-2], w_np.shape[-1]), dtype=np.float64)
    dummy = NurbsSurface(pu, pv, np.zeros((nu, nv, dim), dtype=np.float64), ku_np, kv_np, w_check)
    u_min, u_max = float(ku_np[pu]), float(ku_np[nu])
    v_min, v_max = float(kv_np[pv]), float(kv_np[nv])
    bad_u = u_np.size > 0 and (
        not np.all(np.isfinite(u_np)) or float(u_np.min()) < u_min or float(u_np.max()) > u_max
    )
    bad_v = v_np.size > 0 and (
        not np.all(np.isfinite(v_np)) or float(v_np.min()) < v_min or float(v_np.max()) > v_max
    )
    if bad_u:
        dummy.eval_batch(u_np, np.full(u_np.shape, v_min, dtype=np.float64))
    if bad_v:
        dummy.eval_batch(np.full(v_np.shape, u_min, dtype=np.float64), v_np)


def broadcast_project_shapes(
    t_shape: tuple[int, ...],
    p_shape: tuple[int, ...],
    w_shape: tuple[int, ...] | None,
    ctrl_nd: int,
    init_u_shape: tuple[int, ...] | None = None,
) -> tuple[tuple[int, ...], bool]:
    if len(t_shape) < 2:
        raise ValueError(f"expected `targets` with ndim >= 2, got shape {t_shape}")
    if len(p_shape) < ctrl_nd:
        raise ValueError(f"expected `ctrlpts` with ndim >= {ctrl_nd}, got shape {p_shape}")
    w_nd = ctrl_nd - 1
    if w_shape is not None and len(w_shape) < w_nd:
        raise ValueError(f"expected `weights` with ndim >= {w_nd}, got shape {w_shape}")
    if t_shape[-1] != p_shape[-1]:
        raise ValueError(
            f"targets must have last dimension {p_shape[-1]}, got {t_shape[-1]}"
        )
    if w_shape is not None and w_shape[-w_nd:] != p_shape[-ctrl_nd:-1]:
        raise NurbsError(
            f"weights control-point shape {w_shape[-w_nd:]} does not match "
            f"ctrlpts shape {p_shape[-ctrl_nd:-1]}"
        )
    batch_shapes: list[tuple[int, ...]] = [t_shape[:-2], p_shape[:-ctrl_nd]]
    if w_shape is not None:
        batch_shapes.append(w_shape[:-w_nd])
    if init_u_shape is not None:
        if len(init_u_shape) < 1:
            raise ValueError(f"expected `init_u` with ndim >= 1, got shape {init_u_shape}")
        if init_u_shape[-1] != t_shape[-2]:
            raise NurbsError(
                f"init_u length mismatch: expected {t_shape[-2]}, got {init_u_shape[-1]}"
            )
        batch_shapes.append(init_u_shape[:-1])
    batch = np.broadcast_shapes(*batch_shapes)
    p_batch = p_shape[:-ctrl_nd]
    w_batch = None if w_shape is None else w_shape[:-w_nd]
    shared_geom = all(d == 1 for d in p_batch) and (
        w_batch is None or all(d == 1 for d in w_batch)
    )
    return batch, shared_geom


def validate_finite_f64(arr: np.ndarray, context: str) -> None:
    if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
        raise NurbsError(f"non-finite value encountered in {context}")


def validate_positive_weights_f64(arr: np.ndarray) -> None:
    if arr.size > 0 and not bool(np.all(np.isfinite(arr) & (arr > 0.0))):
        raise NurbsError("non-positive or non-finite weight encountered in weights")


def validate_empty_project_curve(
    t_np: np.ndarray | None,
    p_np: np.ndarray | None,
    w_np: np.ndarray | None,
    init_u_np: np.ndarray | None,
    n_ctrl: int,
    dim: int,
    has_weights: bool,
    knots_np: np.ndarray,
    degree: int,
    point_tol: float | None,
    cosine_tol: float,
    max_iter: int,
) -> None:
    if t_np is not None:
        validate_finite_f64(t_np, "target_point")
    if p_np is not None:
        validate_finite_f64(p_np, "ctrlpts")
    if w_np is not None:
        validate_positive_weights_f64(w_np)
    if init_u_np is not None:
        validate_finite_f64(init_u_np, "init_u")
    w_struct = np.ones((n_ctrl,), dtype=np.float64) if has_weights else None
    dummy = NurbsCurve(degree, np.zeros((n_ctrl, dim), dtype=np.float64), knots_np, w_struct)
    dummy.project_points_batch(
        np.empty((0, dim), dtype=np.float64),
        init_u=np.empty(0, dtype=np.float64) if init_u_np is not None else None,
        point_tol=point_tol,
        cosine_tol=cosine_tol,
        max_iter=max_iter,
    )


def validate_empty_project_surface(
    t_np: np.ndarray | None,
    p_np: np.ndarray | None,
    w_np: np.ndarray | None,
    nu: int,
    nv: int,
    dim: int,
    has_weights: bool,
    ku_np: np.ndarray,
    kv_np: np.ndarray,
    pu: int,
    pv: int,
    point_tol: float | None,
    cosine_tol: float,
    max_iter: int,
) -> None:
    if t_np is not None:
        validate_finite_f64(t_np, "target_point")
    if p_np is not None:
        validate_finite_f64(p_np, "ctrlpts")
    if w_np is not None:
        validate_positive_weights_f64(w_np)
    w_struct = np.ones((nu, nv), dtype=np.float64) if has_weights else None
    dummy = NurbsSurface(pu, pv, np.zeros((nu, nv, dim), dtype=np.float64), ku_np, kv_np, w_struct)
    dummy.project_points_batch(
        np.empty((0, dim), dtype=np.float64),
        point_tol=point_tol,
        cosine_tol=cosine_tol,
        max_iter=max_iter,
    )


def host_project_curve_forward(
    t_np: np.ndarray,
    p_np: np.ndarray,
    w_np: np.ndarray | None,
    knots_np: np.ndarray,
    degree: int,
    squared: bool,
    init_u_np: np.ndarray | None,
    point_tol: float | None,
    cosine_tol: float,
    max_iter: int,
    batch: tuple[int, ...],
    shared_geom: bool,
    *,
    converged_out: np.ndarray | None = None,
    default_rows: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[NurbsCurve]]:
    # Only record convergence from the exact default solve used by the
    # native supplied-parameter check. Alternate starts retain that check.
    if init_u_np is not None or point_tol is not None or cosine_tol != 1e-12 or max_iter != 64:
        default_rows = None
    m, dim = t_np.shape[-2], t_np.shape[-1]
    n_ctrl = p_np.shape[-2]
    if not batch:
        curve = NurbsCurve(degree, p_np, knots_np, w_np)
        proj = curve.project_points_batch(
            t_np,
            init_u=init_u_np,
            point_tol=point_tol,
            cosine_tol=cosine_tol,
            max_iter=max_iter,
        )
        if converged_out is not None:
            converged_out[...] = np.asarray(proj.converged).reshape(*batch, m)
        if default_rows is not None:
            default_rows.append(np.asarray(proj.converged))
        params_np = np.ascontiguousarray(proj.params, dtype=np.float64)
        points_np = np.ascontiguousarray(proj.points, dtype=np.float64)
        dists_np = np.ascontiguousarray(proj.distances, dtype=np.float64)
        d_out_np = dists_np * dists_np if squared else dists_np
        return params_np, points_np, d_out_np, [curve]

    b_size = math.prod(batch)
    if b_size == 0:
        validate_empty_project_curve(
            t_np,
            p_np,
            w_np,
            init_u_np,
            n_ctrl,
            dim,
            w_np is not None,
            knots_np,
            degree,
            point_tol,
            cosine_tol,
            max_iter,
        )
        return (
            np.empty((*batch, m), dtype=np.float64),
            np.empty((*batch, m, dim), dtype=np.float64),
            np.empty((*batch, m), dtype=np.float64),
            [],
        )

    if shared_geom:
        p_single = np.ascontiguousarray(p_np.reshape(n_ctrl, dim), dtype=np.float64)
        w_single = (
            None if w_np is None else np.ascontiguousarray(w_np.reshape(n_ctrl), dtype=np.float64)
        )
        curve = NurbsCurve(degree, p_single, knots_np, w_single)
        t_flat = np.ascontiguousarray(
            np.broadcast_to(t_np, (*batch, m, dim)).reshape(b_size * m, dim), dtype=np.float64
        )
        u_flat = (
            None
            if init_u_np is None
            else np.ascontiguousarray(
                np.broadcast_to(init_u_np, (*batch, m)).reshape(b_size * m), dtype=np.float64
            )
        )
        proj = curve.project_points_batch(
            t_flat,
            init_u=u_flat,
            point_tol=point_tol,
            cosine_tol=cosine_tol,
            max_iter=max_iter,
        )
        if converged_out is not None:
            converged_out[...] = np.asarray(proj.converged).reshape(*batch, m)
        if default_rows is not None:
            default_rows.append(np.asarray(proj.converged))
        params_np = np.ascontiguousarray(proj.params, dtype=np.float64).reshape(*batch, m)
        points_np = np.ascontiguousarray(proj.points, dtype=np.float64).reshape(*batch, m, dim)
        dists_np = np.ascontiguousarray(proj.distances, dtype=np.float64).reshape(*batch, m)
        d_out_np = dists_np * dists_np if squared else dists_np
        return params_np, points_np, d_out_np, [curve]

    t_b = np.ascontiguousarray(
        np.broadcast_to(t_np, (*batch, m, dim)).reshape(b_size, m, dim), dtype=np.float64
    )
    p_b = np.ascontiguousarray(
        np.broadcast_to(p_np, (*batch, n_ctrl, dim)).reshape(b_size, n_ctrl, dim), dtype=np.float64
    )
    w_b = (
        None
        if w_np is None
        else np.ascontiguousarray(
            np.broadcast_to(w_np, (*batch, n_ctrl)).reshape(b_size, n_ctrl), dtype=np.float64
        )
    )
    u_b = (
        None
        if init_u_np is None
        else np.ascontiguousarray(
            np.broadcast_to(init_u_np, (*batch, m)).reshape(b_size, m), dtype=np.float64
        )
    )
    params_b = np.empty((b_size, m), dtype=np.float64)
    points_b = np.empty((b_size, m, dim), dtype=np.float64)
    d_out_b = np.empty((b_size, m), dtype=np.float64)
    curves: list[NurbsCurve] = []
    for b in range(b_size):
        curve = NurbsCurve(degree, p_b[b], knots_np, None if w_b is None else w_b[b])
        proj = curve.project_points_batch(
            t_b[b],
            init_u=None if u_b is None else u_b[b],
            point_tol=point_tol,
            cosine_tol=cosine_tol,
            max_iter=max_iter,
        )
        if converged_out is not None:
            converged_out.reshape(b_size, m)[b] = proj.converged
        if default_rows is not None:
            default_rows.append(np.asarray(proj.converged))
        params_b[b] = proj.params
        points_b[b] = proj.points
        dists = np.asarray(proj.distances, dtype=np.float64)
        d_out_b[b] = dists * dists if squared else dists
        curves.append(curve)
    return (
        params_b.reshape(*batch, m),
        points_b.reshape(*batch, m, dim),
        d_out_b.reshape(*batch, m),
        curves,
    )


def host_project_curve_backward(
    t_np: np.ndarray,
    p_np: np.ndarray,
    w_np: np.ndarray | None,
    params_np: np.ndarray,
    knots_np: np.ndarray,
    degree: int,
    squared: bool,
    batch: tuple[int, ...],
    shared_geom: bool,
    cached_curves: list[NurbsCurve] | None,
    *,
    grad_u: np.ndarray | None,
    grad_points: np.ndarray | None,
    grad_dist: np.ndarray | None,
    distance_only: bool,
    default_rows: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    t_shape = t_np.shape
    p_shape = p_np.shape
    w_shape = None if w_np is None else w_np.shape
    m, dim = t_shape[-2], t_shape[-1]
    n_ctrl = p_shape[-2]

    def _call_vjp(
        curve: NurbsCurve,
        t_item: np.ndarray,
        u_item: np.ndarray,
        gu_item: np.ndarray | None,
        gp_item: np.ndarray | None,
        gd_item: np.ndarray | None,
        item: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if default_rows:
            rows = default_rows[item]
            if distance_only:
                assert gd_item is not None
                vjp = _project_curve_distance_vjp_saved(
                    curve, t_item, u_item, gd_item, squared, rows
                )
            else:
                vjp = _project_curve_vjp_saved(
                    curve, t_item, u_item, gu_item, gp_item, gd_item, squared, rows
                )
        elif distance_only:
            assert gd_item is not None
            vjp = project_curve_distance_vjp(curve, t_item, u_item, gd_item, squared=squared)
        else:
            vjp = project_curve_vjp(
                curve,
                t_item,
                u_item,
                grad_u=gu_item,
                grad_points=gp_item,
                grad_dist=gd_item,
                squared_dist=squared,
            )
        return vjp.grad_targets, vjp.grad_ctrlpts, vjp.grad_weights

    if not batch:
        curve = (
            cached_curves[0]
            if cached_curves
            else NurbsCurve(degree, p_np, knots_np, w_np)
        )
        return _call_vjp(curve, t_np, params_np, grad_u, grad_points, grad_dist)

    b_size = math.prod(batch)
    if b_size == 0 or m == 0:
        return (
            np.zeros(t_shape, dtype=np.float64),
            np.zeros(p_shape, dtype=np.float64),
            None if w_shape is None else np.zeros(w_shape, dtype=np.float64),
        )

    if shared_geom:
        if cached_curves:
            curve = cached_curves[0]
        else:
            p_single = np.ascontiguousarray(p_np.reshape(n_ctrl, dim), dtype=np.float64)
            w_single = (
                None
                if w_np is None
                else np.ascontiguousarray(w_np.reshape(n_ctrl), dtype=np.float64)
            )
            curve = NurbsCurve(degree, p_single, knots_np, w_single)
        t_flat = np.ascontiguousarray(
            np.broadcast_to(t_np, (*batch, m, dim)).reshape(b_size * m, dim), dtype=np.float64
        )
        u_flat = np.ascontiguousarray(params_np.reshape(b_size * m), dtype=np.float64)
        gu_flat = (
            None
            if grad_u is None
            else np.ascontiguousarray(grad_u.reshape(b_size * m), dtype=np.float64)
        )
        gp_flat = (
            None
            if grad_points is None
            else np.ascontiguousarray(grad_points.reshape(b_size * m, dim), dtype=np.float64)
        )
        gd_flat = (
            None
            if grad_dist is None
            else np.ascontiguousarray(grad_dist.reshape(b_size * m), dtype=np.float64)
        )
        gt_flat, gp_single, gw_single = _call_vjp(
            curve, t_flat, u_flat, gu_flat, gp_flat, gd_flat
        )
        gt_out = reduce_broadcast_grad(gt_flat.reshape(*batch, m, dim), t_shape)
        gp_out = np.ascontiguousarray(gp_single.reshape(p_shape), dtype=np.float64)
        gw_out = (
            None
            if gw_single is None or w_shape is None
            else np.ascontiguousarray(gw_single.reshape(w_shape), dtype=np.float64)
        )
        return gt_out, gp_out, gw_out

    t_b = np.ascontiguousarray(
        np.broadcast_to(t_np, (*batch, m, dim)).reshape(b_size, m, dim), dtype=np.float64
    )
    u_b = np.ascontiguousarray(params_np.reshape(b_size, m), dtype=np.float64)
    gu_b = (
        None if grad_u is None else np.ascontiguousarray(grad_u.reshape(b_size, m), dtype=np.float64)
    )
    gp_b_in = (
        None
        if grad_points is None
        else np.ascontiguousarray(grad_points.reshape(b_size, m, dim), dtype=np.float64)
    )
    gd_b = (
        None
        if grad_dist is None
        else np.ascontiguousarray(grad_dist.reshape(b_size, m), dtype=np.float64)
    )
    p_b = (
        None
        if cached_curves
        else np.ascontiguousarray(
            np.broadcast_to(p_np, (*batch, n_ctrl, dim)).reshape(b_size, n_ctrl, dim),
            dtype=np.float64,
        )
    )
    w_b = (
        None
        if cached_curves or w_np is None
        else np.ascontiguousarray(
            np.broadcast_to(w_np, (*batch, n_ctrl)).reshape(b_size, n_ctrl), dtype=np.float64
        )
    )
    gt_out_b = np.empty((b_size, m, dim), dtype=np.float64)
    gp_out_b = np.empty((b_size, n_ctrl, dim), dtype=np.float64)
    gw_out_b = None if w_shape is None else np.empty((b_size, n_ctrl), dtype=np.float64)
    for b in range(b_size):
        if cached_curves:
            curve = cached_curves[b]
        else:
            assert p_b is not None
            curve = NurbsCurve(degree, p_b[b], knots_np, None if w_b is None else w_b[b])
        gt_i, gp_i, gw_i = _call_vjp(
            curve,
            t_b[b],
            u_b[b],
            None if gu_b is None else gu_b[b],
            None if gp_b_in is None else gp_b_in[b],
            None if gd_b is None else gd_b[b],
            item=b,
        )
        gt_out_b[b] = gt_i
        gp_out_b[b] = gp_i
        if gw_out_b is not None and gw_i is not None:
            gw_out_b[b] = gw_i
    gt_out = reduce_broadcast_grad(gt_out_b.reshape(*batch, m, dim), t_shape)
    gp_out = reduce_broadcast_grad(gp_out_b.reshape(*batch, n_ctrl, dim), p_shape)
    gw_out = (
        None
        if gw_out_b is None or w_shape is None
        else reduce_broadcast_grad(gw_out_b.reshape(*batch, n_ctrl), w_shape)
    )
    return gt_out, gp_out, gw_out


def host_project_surface_forward(
    t_np: np.ndarray,
    p_np: np.ndarray,
    w_np: np.ndarray | None,
    ku_np: np.ndarray,
    kv_np: np.ndarray,
    pu: int,
    pv: int,
    squared: bool,
    point_tol: float | None,
    cosine_tol: float,
    max_iter: int,
    batch: tuple[int, ...],
    shared_geom: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[NurbsSurface]]:
    m, dim = t_np.shape[-2], t_np.shape[-1]
    nu, nv = p_np.shape[-3], p_np.shape[-2]
    if not batch:
        surf = NurbsSurface(pu, pv, p_np, ku_np, kv_np, w_np)
        proj = surf.project_points_batch(
            t_np, point_tol=point_tol, cosine_tol=cosine_tol, max_iter=max_iter
        )
        pu_np = np.ascontiguousarray(proj.params_u, dtype=np.float64)
        pv_np = np.ascontiguousarray(proj.params_v, dtype=np.float64)
        points_np = np.ascontiguousarray(proj.points, dtype=np.float64)
        dists_np = np.ascontiguousarray(proj.distances, dtype=np.float64)
        d_out_np = dists_np * dists_np if squared else dists_np
        return pu_np, pv_np, points_np, d_out_np, [surf]

    b_size = math.prod(batch)
    if b_size == 0:
        validate_empty_project_surface(
            t_np,
            p_np,
            w_np,
            nu,
            nv,
            dim,
            w_np is not None,
            ku_np,
            kv_np,
            pu,
            pv,
            point_tol,
            cosine_tol,
            max_iter,
        )
        return (
            np.empty((*batch, m), dtype=np.float64),
            np.empty((*batch, m), dtype=np.float64),
            np.empty((*batch, m, dim), dtype=np.float64),
            np.empty((*batch, m), dtype=np.float64),
            [],
        )

    if shared_geom:
        p_single = np.ascontiguousarray(p_np.reshape(nu, nv, dim), dtype=np.float64)
        w_single = (
            None if w_np is None else np.ascontiguousarray(w_np.reshape(nu, nv), dtype=np.float64)
        )
        surf = NurbsSurface(pu, pv, p_single, ku_np, kv_np, w_single)
        t_flat = np.ascontiguousarray(
            np.broadcast_to(t_np, (*batch, m, dim)).reshape(b_size * m, dim), dtype=np.float64
        )
        proj = surf.project_points_batch(
            t_flat, point_tol=point_tol, cosine_tol=cosine_tol, max_iter=max_iter
        )
        pu_np = np.ascontiguousarray(proj.params_u, dtype=np.float64).reshape(*batch, m)
        pv_np = np.ascontiguousarray(proj.params_v, dtype=np.float64).reshape(*batch, m)
        points_np = np.ascontiguousarray(proj.points, dtype=np.float64).reshape(*batch, m, dim)
        dists_np = np.ascontiguousarray(proj.distances, dtype=np.float64).reshape(*batch, m)
        d_out_np = dists_np * dists_np if squared else dists_np
        return pu_np, pv_np, points_np, d_out_np, [surf]

    t_b = np.ascontiguousarray(
        np.broadcast_to(t_np, (*batch, m, dim)).reshape(b_size, m, dim), dtype=np.float64
    )
    p_b = np.ascontiguousarray(
        np.broadcast_to(p_np, (*batch, nu, nv, dim)).reshape(b_size, nu, nv, dim), dtype=np.float64
    )
    w_b = (
        None
        if w_np is None
        else np.ascontiguousarray(
            np.broadcast_to(w_np, (*batch, nu, nv)).reshape(b_size, nu, nv), dtype=np.float64
        )
    )
    pu_b = np.empty((b_size, m), dtype=np.float64)
    pv_b = np.empty((b_size, m), dtype=np.float64)
    points_b = np.empty((b_size, m, dim), dtype=np.float64)
    d_out_b = np.empty((b_size, m), dtype=np.float64)
    surfs: list[NurbsSurface] = []
    for b in range(b_size):
        surf = NurbsSurface(pu, pv, p_b[b], ku_np, kv_np, None if w_b is None else w_b[b])
        proj = surf.project_points_batch(
            t_b[b], point_tol=point_tol, cosine_tol=cosine_tol, max_iter=max_iter
        )
        pu_b[b] = proj.params_u
        pv_b[b] = proj.params_v
        points_b[b] = proj.points
        dists = np.asarray(proj.distances, dtype=np.float64)
        d_out_b[b] = dists * dists if squared else dists
        surfs.append(surf)
    return (
        pu_b.reshape(*batch, m),
        pv_b.reshape(*batch, m),
        points_b.reshape(*batch, m, dim),
        d_out_b.reshape(*batch, m),
        surfs,
    )


def host_project_surface_backward(
    t_np: np.ndarray,
    p_np: np.ndarray,
    w_np: np.ndarray | None,
    pu_np: np.ndarray,
    pv_np: np.ndarray,
    ku_np: np.ndarray,
    kv_np: np.ndarray,
    pu: int,
    pv: int,
    squared: bool,
    batch: tuple[int, ...],
    shared_geom: bool,
    cached_surfs: list[NurbsSurface] | None,
    *,
    grad_u: np.ndarray | None,
    grad_v: np.ndarray | None,
    grad_points: np.ndarray | None,
    grad_dist: np.ndarray | None,
    distance_only: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    t_shape = t_np.shape
    p_shape = p_np.shape
    w_shape = None if w_np is None else w_np.shape
    m, dim = t_shape[-2], t_shape[-1]
    nu, nv = p_shape[-3], p_shape[-2]

    def _call_vjp(
        surf: NurbsSurface,
        t_item: np.ndarray,
        u_item: np.ndarray,
        v_item: np.ndarray,
        gu_item: np.ndarray | None,
        gv_item: np.ndarray | None,
        gp_item: np.ndarray | None,
        gd_item: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if distance_only:
            assert gd_item is not None
            vjp = project_surface_distance_vjp(
                surf, t_item, u_item, v_item, gd_item, squared=squared
            )
        else:
            vjp = project_surface_vjp(
                surf,
                t_item,
                u_item,
                v_item,
                grad_u=gu_item,
                grad_v=gv_item,
                grad_points=gp_item,
                grad_dist=gd_item,
                squared_dist=squared,
            )
        return vjp.grad_targets, vjp.grad_ctrlpts, vjp.grad_weights

    if not batch:
        surf = (
            cached_surfs[0]
            if cached_surfs
            else NurbsSurface(pu, pv, p_np, ku_np, kv_np, w_np)
        )
        return _call_vjp(surf, t_np, pu_np, pv_np, grad_u, grad_v, grad_points, grad_dist)

    b_size = math.prod(batch)
    if b_size == 0 or m == 0:
        return (
            np.zeros(t_shape, dtype=np.float64),
            np.zeros(p_shape, dtype=np.float64),
            None if w_shape is None else np.zeros(w_shape, dtype=np.float64),
        )

    if shared_geom:
        if cached_surfs:
            surf = cached_surfs[0]
        else:
            p_single = np.ascontiguousarray(p_np.reshape(nu, nv, dim), dtype=np.float64)
            w_single = (
                None
                if w_np is None
                else np.ascontiguousarray(w_np.reshape(nu, nv), dtype=np.float64)
            )
            surf = NurbsSurface(pu, pv, p_single, ku_np, kv_np, w_single)
        t_flat = np.ascontiguousarray(
            np.broadcast_to(t_np, (*batch, m, dim)).reshape(b_size * m, dim), dtype=np.float64
        )
        u_flat = np.ascontiguousarray(pu_np.reshape(b_size * m), dtype=np.float64)
        v_flat = np.ascontiguousarray(pv_np.reshape(b_size * m), dtype=np.float64)
        gu_flat = (
            None
            if grad_u is None
            else np.ascontiguousarray(grad_u.reshape(b_size * m), dtype=np.float64)
        )
        gv_flat = (
            None
            if grad_v is None
            else np.ascontiguousarray(grad_v.reshape(b_size * m), dtype=np.float64)
        )
        gp_flat = (
            None
            if grad_points is None
            else np.ascontiguousarray(grad_points.reshape(b_size * m, dim), dtype=np.float64)
        )
        gd_flat = (
            None
            if grad_dist is None
            else np.ascontiguousarray(grad_dist.reshape(b_size * m), dtype=np.float64)
        )
        gt_flat, gp_single, gw_single = _call_vjp(
            surf, t_flat, u_flat, v_flat, gu_flat, gv_flat, gp_flat, gd_flat
        )
        gt_out = reduce_broadcast_grad(gt_flat.reshape(*batch, m, dim), t_shape)
        gp_out = np.ascontiguousarray(gp_single.reshape(p_shape), dtype=np.float64)
        gw_out = (
            None
            if gw_single is None or w_shape is None
            else np.ascontiguousarray(gw_single.reshape(w_shape), dtype=np.float64)
        )
        return gt_out, gp_out, gw_out

    t_b = np.ascontiguousarray(
        np.broadcast_to(t_np, (*batch, m, dim)).reshape(b_size, m, dim), dtype=np.float64
    )
    u_b = np.ascontiguousarray(pu_np.reshape(b_size, m), dtype=np.float64)
    v_b = np.ascontiguousarray(pv_np.reshape(b_size, m), dtype=np.float64)
    gu_b = (
        None if grad_u is None else np.ascontiguousarray(grad_u.reshape(b_size, m), dtype=np.float64)
    )
    gv_b = (
        None if grad_v is None else np.ascontiguousarray(grad_v.reshape(b_size, m), dtype=np.float64)
    )
    gp_b_in = (
        None
        if grad_points is None
        else np.ascontiguousarray(grad_points.reshape(b_size, m, dim), dtype=np.float64)
    )
    gd_b = (
        None
        if grad_dist is None
        else np.ascontiguousarray(grad_dist.reshape(b_size, m), dtype=np.float64)
    )
    p_b = (
        None
        if cached_surfs
        else np.ascontiguousarray(
            np.broadcast_to(p_np, (*batch, nu, nv, dim)).reshape(b_size, nu, nv, dim),
            dtype=np.float64,
        )
    )
    w_b = (
        None
        if cached_surfs or w_np is None
        else np.ascontiguousarray(
            np.broadcast_to(w_np, (*batch, nu, nv)).reshape(b_size, nu, nv), dtype=np.float64
        )
    )
    gt_out_b = np.empty((b_size, m, dim), dtype=np.float64)
    gp_out_b = np.empty((b_size, nu, nv, dim), dtype=np.float64)
    gw_out_b = None if w_shape is None else np.empty((b_size, nu, nv), dtype=np.float64)
    for b in range(b_size):
        if cached_surfs:
            surf = cached_surfs[b]
        else:
            assert p_b is not None
            surf = NurbsSurface(pu, pv, p_b[b], ku_np, kv_np, None if w_b is None else w_b[b])
        gt_i, gp_i, gw_i = _call_vjp(
            surf,
            t_b[b],
            u_b[b],
            v_b[b],
            None if gu_b is None else gu_b[b],
            None if gv_b is None else gv_b[b],
            None if gp_b_in is None else gp_b_in[b],
            None if gd_b is None else gd_b[b],
        )
        gt_out_b[b] = gt_i
        gp_out_b[b] = gp_i
        if gw_out_b is not None and gw_i is not None:
            gw_out_b[b] = gw_i
    gt_out = reduce_broadcast_grad(gt_out_b.reshape(*batch, m, dim), t_shape)
    gp_out = reduce_broadcast_grad(gp_out_b.reshape(*batch, nu, nv, dim), p_shape)
    gw_out = (
        None
        if gw_out_b is None or w_shape is None
        else reduce_broadcast_grad(gw_out_b.reshape(*batch, nu, nv), w_shape)
    )
    return gt_out, gp_out, gw_out
