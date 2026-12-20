from __future__ import annotations

import math
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from rtgeomdl._diff_common import build_dense_basis as _build_dense_basis
from rtgeomdl.jax._common import (
    _accum_jax_dtype,
    _extract_banded_basis,
    _promote_jax_dtype,
    _validate_out_dtype_jax,
)


def _normalize_weights_jax(w_w: jax.Array, axis: int | tuple[int, ...]) -> jax.Array:
    w_abs = jax.lax.stop_gradient(jnp.abs(w_w))
    w_max = jnp.max(w_abs, axis=axis, keepdims=True)
    w_min = jnp.min(w_abs, axis=axis, keepdims=True)
    w_geo = jnp.sqrt(w_max) * jnp.sqrt(w_min)
    w_scale = jnp.where(w_geo > 0, w_geo, jnp.where(w_max > 0, w_max, 1.0))
    return w_w / w_scale


def _broadcast_ctrl_and_weight(
    ctrl_w: jax.Array, w_exp: jax.Array, ctrl_nd: int
) -> tuple[jax.Array, jax.Array]:
    c_batch = ctrl_w.shape[:-ctrl_nd]
    w_batch = w_exp.shape[:-ctrl_nd]
    if c_batch == w_batch:
        return ctrl_w, w_exp
    batch_shape = jnp.broadcast_shapes(c_batch, w_batch)
    ctrl_b = (
        jnp.broadcast_to(ctrl_w, (*batch_shape, *ctrl_w.shape[-ctrl_nd:]))
        if c_batch != batch_shape
        else ctrl_w
    )
    w_b = (
        jnp.broadcast_to(w_exp, (*batch_shape, *w_exp.shape[-ctrl_nd:]))
        if w_batch != batch_shape
        else w_exp
    )
    return ctrl_b, w_b


def _leibniz_derivs_jax(ad: jax.Array, wd: jax.Array, deriv_order: int) -> jax.Array:
    w0 = wd[..., 0][..., None]
    derivs: list[jax.Array] = [ad[..., 0, :] / w0]
    for k in range(1, deriv_order + 1):
        acc = ad[..., k, :]
        for i in range(1, k + 1):
            coeff = float(math.comb(k, i))
            acc = acc - coeff * wd[..., i][..., None] * derivs[k - i]
        derivs.append(acc / w0)
    return jnp.stack(derivs, axis=-2)


def make_curve_eval_fn(
    knots: npt.ArrayLike,
    degree: int,
    params: npt.ArrayLike,
    *,
    deriv_order: int = 0,
    out_dtype: Any = None,
) -> Callable[..., jax.Array]:
    validated_out = _validate_out_dtype_jax(out_dtype)
    col_idx_np, basis_np, n_ctrl = _extract_banded_basis(knots, int(degree), params, int(deriv_order))
    col_idx = jnp.asarray(col_idx_np, dtype=jnp.int32)
    basis_f64 = basis_np
    dense_f64 = _build_dense_basis(col_idx_np, basis_np, n_ctrl)
    k_order = int(deriv_order)
    m_samples = int(col_idx_np.shape[0])

    def _contract(field: jax.Array) -> jax.Array:
        if dense_f64 is not None:
            dense = jnp.asarray(dense_f64, dtype=field.dtype)
            out = jnp.matmul(dense, field)
            if k_order == 0:
                return out
            batch = field.shape[:-2]
            dim = field.shape[-1]
            return out.reshape(*batch, m_samples, k_order + 1, dim)
        basis = jnp.asarray(basis_f64, dtype=field.dtype)
        gathered = field[..., col_idx, :]
        if k_order == 0:
            return jnp.einsum("mj,...mjd->...md", basis[:, 0, :], gathered)
        return jnp.einsum("mkj,...mjd->...mkd", basis, gathered)

    def eval_fn(ctrlpts: jax.Array, weights: jax.Array | None = None) -> jax.Array:
        if ctrlpts.ndim < 2 or ctrlpts.shape[-2] != n_ctrl:
            raise ValueError(
                f"expected ctrlpts.shape[-2] == {n_ctrl}, got shape {ctrlpts.shape}"
            )
        work_dtype = _promote_jax_dtype(ctrlpts, weights)
        ret_dtype = work_dtype if validated_out is None else validated_out
        acc_dtype = jnp.result_type(_accum_jax_dtype(work_dtype), _accum_jax_dtype(ret_dtype))
        ctrl_w = ctrlpts.astype(acc_dtype)
        if weights is None:
            return _contract(ctrl_w).astype(ret_dtype)

        if weights.ndim < 1 or weights.shape[-1] != n_ctrl:
            raise ValueError(
                f"expected weights.shape[-1] == {n_ctrl}, got shape {weights.shape}"
            )
        w_w = weights.astype(acc_dtype)
        w_exp = _normalize_weights_jax(w_w, -1)[..., None]
        ctrl_b, w_b = _broadcast_ctrl_and_weight(ctrl_w, w_exp, 2)
        if m_samples == 0:
            shape = (
                (*ctrl_b.shape[:-2], 0, ctrl_b.shape[-1])
                if k_order == 0
                else (*ctrl_b.shape[:-2], 0, k_order + 1, ctrl_b.shape[-1])
            )
            return jnp.empty(shape, dtype=ret_dtype)
        homog = jnp.concatenate([ctrl_b * w_b, w_b], axis=-1)
        out_h = _contract(homog)
        if k_order == 0:
            return (out_h[..., :-1] / out_h[..., -1:]).astype(ret_dtype)
        return _leibniz_derivs_jax(out_h[..., :-1], out_h[..., -1], k_order).astype(ret_dtype)

    return eval_fn


def make_surface_eval_fn(
    knots_u: npt.ArrayLike,
    knots_v: npt.ArrayLike,
    degree_u: int,
    degree_v: int,
    us: npt.ArrayLike,
    vs: npt.ArrayLike,
    *,
    grid: bool = True,
    out_dtype: Any = None,
) -> Callable[..., jax.Array]:
    validated_out = _validate_out_dtype_jax(out_dtype)
    u_idx_np, u_vals_np, nu = _extract_banded_basis(knots_u, int(degree_u), us, 0)
    v_idx_np, v_vals_np, nv = _extract_banded_basis(knots_v, int(degree_v), vs, 0)
    if not grid and u_idx_np.shape[0] != v_idx_np.shape[0]:
        raise ValueError(
            f"scattered surface evaluator requires len(us) == len(vs), got {u_idx_np.shape[0]} vs {v_idx_np.shape[0]}"
        )
    mu = int(u_idx_np.shape[0])
    mv = int(v_idx_np.shape[0])
    u_idx = jnp.asarray(u_idx_np, dtype=jnp.int32)
    v_idx = jnp.asarray(v_idx_np, dtype=jnp.int32)
    u_vals_f64 = u_vals_np[:, 0, :]
    v_vals_f64 = v_vals_np[:, 0, :]
    is_grid = bool(grid)
    u_dense_f64 = _build_dense_basis(u_idx_np, u_vals_np, nu) if is_grid else None
    v_dense_f64 = _build_dense_basis(v_idx_np, v_vals_np, nv) if is_grid else None
    if u_dense_f64 is None or v_dense_f64 is None:
        u_dense_f64 = None
        v_dense_f64 = None
    flat_idx = None if is_grid else (u_idx[:, :, None] * nv + v_idx[:, None, :])

    def _contract(field: jax.Array) -> jax.Array:
        if is_grid and u_dense_f64 is not None and v_dense_f64 is not None:
            u_mat = jnp.asarray(u_dense_f64, dtype=field.dtype)
            v_mat = jnp.asarray(v_dense_f64, dtype=field.dtype)
            batch_shape = field.shape[:-3]
            dim = field.shape[-1]
            if nu * mv <= mu * nv:
                tmp = jnp.matmul(v_mat, field)
                return jnp.matmul(u_mat, tmp.reshape(*batch_shape, nu, mv * dim)).reshape(
                    *batch_shape, mu, mv, dim
                )
            tmp = jnp.matmul(u_mat, field.reshape(*batch_shape, nu, nv * dim)).reshape(
                *batch_shape, mu, nv, dim
            )
            return jnp.matmul(v_mat, tmp)
        u_val = jnp.asarray(u_vals_f64, dtype=field.dtype)
        v_val = jnp.asarray(v_vals_f64, dtype=field.dtype)
        if is_grid:
            u_gath = field[..., u_idx, :, :]
            u_red = jnp.einsum("ra,...ravd->...rvd", u_val, u_gath)
            v_gath = u_red[..., v_idx, :]
            return jnp.einsum("cb,...rcbd->...rcd", v_val, v_gath)
        assert flat_idx is not None
        batch_shape = field.shape[:-3]
        dim = field.shape[-1]
        flat_field = field.reshape(*batch_shape, nu * nv, dim)
        gath = flat_field[..., flat_idx, :]
        return jnp.einsum("ma,mb,...mabd->...md", u_val, v_val, gath)

    def eval_fn(ctrlpts: jax.Array, weights: jax.Array | None = None) -> jax.Array:
        if ctrlpts.ndim < 3 or ctrlpts.shape[-3] != nu or ctrlpts.shape[-2] != nv:
            raise ValueError(
                f"expected ctrlpts.shape[-3:-1] == ({nu}, {nv}), got shape {ctrlpts.shape}"
            )
        work_dtype = _promote_jax_dtype(ctrlpts, weights)
        ret_dtype = work_dtype if validated_out is None else validated_out
        acc_dtype = jnp.result_type(_accum_jax_dtype(work_dtype), _accum_jax_dtype(ret_dtype))
        ctrl_w = ctrlpts.astype(acc_dtype)
        if weights is None:
            return _contract(ctrl_w).astype(ret_dtype)
        if weights.ndim < 2 or weights.shape[-2] != nu or weights.shape[-1] != nv:
            raise ValueError(
                f"expected weights.shape[-2:] == ({nu}, {nv}), got shape {weights.shape}"
            )
        w_w = weights.astype(acc_dtype)
        w_exp = _normalize_weights_jax(w_w, (-2, -1))[..., None]
        ctrl_b, w_b = _broadcast_ctrl_and_weight(ctrl_w, w_exp, 3)
        if mu == 0 or (is_grid and mv == 0):
            batch_shape = ctrl_b.shape[:-3]
            dim = ctrl_b.shape[-1]
            out_shape = (*batch_shape, mu, mv, dim) if is_grid else (*batch_shape, mu, dim)
            return jnp.empty(out_shape, dtype=ret_dtype)
        homog = jnp.concatenate([ctrl_b * w_b, w_b], axis=-1)
        out_h = _contract(homog)
        return (out_h[..., :-1] / out_h[..., -1:]).astype(ret_dtype)

    return eval_fn
