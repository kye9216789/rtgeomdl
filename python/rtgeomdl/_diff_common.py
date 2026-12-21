from __future__ import annotations

import math

import numpy as np

from rtgeomdl._core import NurbsCurve, NurbsError, NurbsSurface, basis_matrix_csr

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
    lo_mask = (u_f64 < u_min) & (u_f64 >= u_min - tol_lo)
    hi_mask = (u_f64 > u_max) & (u_f64 <= u_max + tol_hi)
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
