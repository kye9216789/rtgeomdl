from __future__ import annotations

import math
from functools import lru_cache, partial
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from rtgeomdl._diff_common import build_dense_basis as _build_dense_basis
from rtgeomdl._diff_common import extract_surface_v_basis as _extract_surface_v_basis
from rtgeomdl.jax._common import (
    _as_f64_1d,
    _accum_jax_dtype,
    _extract_banded_basis,
    _promote_jax_dtype,
    _validate_out_dtype_jax,
)


_matmul = partial(jnp.matmul, precision=jax.lax.Precision.HIGHEST)
_einsum = partial(jnp.einsum, precision=jax.lax.Precision.HIGHEST)


@jax.jit
def _gather_pairs(field: jax.Array, u: jax.Array, v: jax.Array) -> jax.Array:
    # Gather only the local tensor-product support. A flattened offset can
    # overflow even when both valid axis indices fit comfortably in int32.
    return field[..., u[:, :, None], v[:, None, :], :]


def _fixed_array(
    source: np.ndarray, *, axis_size: int | None = None
) -> Callable[[jax.Array], jax.Array]:
    """Keep at most two concrete device/dtype copies per builder constant."""
    if axis_size is not None:
        if source.size and (source.min() < 0 or source.max() >= axis_size):
            raise ValueError("basis index outside control axis")
        if axis_size <= np.iinfo(np.int32).max:
            source = source.astype(np.int32, copy=False)

    @lru_cache(maxsize=2)
    def placed(device: jax.Device, dtype: Any) -> jax.Array:
        # Even a concrete closed-over field can be used inside a trace.
        with jax.ensure_compile_time_eval(), jax.default_device(device):
            return jnp.asarray(source, dtype=dtype)

    def get(field: jax.Array) -> jax.Array:
        dtype = source.dtype if axis_size is not None else field.dtype
        if dtype == np.int64 and not jax.config.jax_enable_x64:
            raise OverflowError("control axis requires 64-bit JAX indexing")
        # Eager AD exposes the concrete primal. Never retain a tracer or
        # impose a single device on staged, batched or sharded inputs.
        primal = jax.lax.stop_gradient(field) if isinstance(field, jax.core.Tracer) else field
        if isinstance(primal, jax.Array) and not isinstance(primal, jax.core.Tracer):
            devices = primal.devices()
            if len(devices) == 1:
                return placed(next(iter(devices)), dtype)
        return jnp.asarray(source, dtype=dtype)

    return get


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


def _curve_box_origin(ctrl: jax.Array) -> jax.Array:
    points = jax.lax.stop_gradient(ctrl)
    lo = jnp.min(points, axis=-2, keepdims=True)
    hi = jnp.max(points, axis=-2, keepdims=True)
    return jnp.nan_to_num(
        jnp.maximum(lo, 0.0) + jnp.minimum(hi, 0.0), nan=0.0, posinf=0.0, neginf=0.0
    )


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
    dense_f64 = _build_dense_basis(col_idx_np, basis_np, n_ctrl)
    coefficients = _fixed_array(basis_np if dense_f64 is None else dense_f64)
    indices = _fixed_array(col_idx_np, axis_size=n_ctrl) if dense_f64 is None else None
    k_order = int(deriv_order)
    m_samples = int(col_idx_np.shape[0])

    position_basis = basis_np[:, 0]
    peak = position_basis.max(axis=-1)
    exact = (peak == 1.0) & (np.count_nonzero(position_basis, axis=-1) == 1)
    exact_rows = np.flatnonzero(exact)
    exact_cols = col_idx_np[exact_rows, position_basis[exact].argmax(axis=-1)]
    near = (peak > 0.98) & ~exact
    anchors = np.flatnonzero(near | exact if k_order else near)
    exact_samples = _fixed_array(exact_rows, axis_size=m_samples)
    exact_controls = _fixed_array(exact_cols, axis_size=n_ctrl)
    anchor_rows = _fixed_array(anchors, axis_size=m_samples)
    anchor_cols = _fixed_array(col_idx_np[anchors], axis_size=n_ctrl)
    anchor_basis = _fixed_array(basis_np[anchors])

    def _quotient(out_h: jax.Array, origin: jax.Array) -> jax.Array:
        if not k_order:
            return out_h[..., :-1] / out_h[..., -1:] + origin
        result = _leibniz_derivs_jax(out_h[..., :-1], out_h[..., -1], k_order)
        return result.at[..., 0, :].add(origin)

    def _anchor_curve(ctrl: jax.Array, weights: jax.Array) -> jax.Array:
        basis = anchor_basis(ctrl)
        columns = anchor_cols(ctrl)
        points = jnp.take(ctrl, columns, axis=-2)
        w = jnp.take(weights, columns, axis=-2)
        choice = jnp.argmax(basis[:, 0] * w[..., 0], axis=-1)
        origin = jax.lax.stop_gradient(jnp.take_along_axis(points, choice[..., None, None], axis=-2))
        safe = jnp.all(jnp.isfinite(jax.lax.stop_gradient(points) - origin), axis=-2, keepdims=True)
        origin = jnp.where(safe, origin, 0.0)
        homog = jnp.concatenate([(points - origin) * w, w], axis=-1)
        out_h = _einsum("mkj,...mjd->...mkd", basis, homog)
        return _quotient(out_h if k_order else out_h[..., 0, :], origin[..., 0, :])

    def _contract(field: jax.Array) -> jax.Array:
        if indices is None:
            dense = coefficients(field)
            out = _matmul(dense, field)
            if k_order == 0:
                return out
            batch = field.shape[:-2]
            dim = field.shape[-1]
            return out.reshape(*batch, m_samples, k_order + 1, dim)
        basis = coefficients(field)
        gathered = jnp.take(field, indices(field), axis=-2)
        if k_order == 0:
            return _einsum("mj,...mjd->...md", basis[:, 0, :], gathered)
        return _einsum("mkj,...mjd->...mkd", basis, gathered)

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
        if anchors.size == m_samples:
            result = _anchor_curve(ctrl_b, w_b)
        else:
            if not k_order and anchors.size + exact_rows.size == m_samples:
                if not anchors.size:
                    return jnp.take(ctrl_b, exact_controls(ctrl_b), axis=-2).astype(ret_dtype)
                result = jnp.empty((*ctrl_b.shape[:-2], m_samples, ctrl_b.shape[-1]), dtype=acc_dtype)
            else:
                origin = _curve_box_origin(ctrl_b)
                homog = jnp.concatenate([(ctrl_b - origin) * w_b, w_b], axis=-1)
                result = _quotient(_contract(homog), origin)
            if anchors.size:
                local = _anchor_curve(ctrl_b, w_b)
                rows = anchor_rows(ctrl_b)
                if k_order:
                    result = result.at[..., rows, :, :].set(local, unique_indices=True)
                else:
                    result = result.at[..., rows, :].set(local, unique_indices=True)
        if exact_rows.size:
            values = jnp.take(ctrl_b, exact_controls(ctrl_b), axis=-2)
            samples = exact_samples(ctrl_b)
            if k_order:
                result = result.at[..., samples, 0, :].set(values, unique_indices=True)
            else:
                result = result.at[..., samples, :].set(values, unique_indices=True)
        return result.astype(ret_dtype)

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
    v_idx_np, v_vals_np, nv = _extract_surface_v_basis(
        _as_f64_1d(knots_v), int(degree_v), _as_f64_1d(vs)
    )
    if not grid and u_idx_np.shape[0] != v_idx_np.shape[0]:
        raise ValueError(
            f"scattered surface evaluator requires len(us) == len(vs), got {u_idx_np.shape[0]} vs {v_idx_np.shape[0]}"
        )
    mu = int(u_idx_np.shape[0])
    mv = int(v_idx_np.shape[0])
    is_grid = bool(grid)
    u_dense_f64 = _build_dense_basis(u_idx_np, u_vals_np, nu) if is_grid else None
    v_dense_f64 = _build_dense_basis(v_idx_np, v_vals_np, nv) if is_grid else None
    dense = u_dense_f64 is not None and v_dense_f64 is not None
    u_basis = _fixed_array(u_dense_f64 if dense else u_vals_np[:, 0, :])
    v_basis = _fixed_array(v_dense_f64 if dense else v_vals_np[:, 0, :])
    if not dense:
        u_indices = _fixed_array(u_idx_np, axis_size=nu)
        v_indices = _fixed_array(v_idx_np, axis_size=nv)

    def _contract(field: jax.Array) -> jax.Array:
        u_val, v_val = u_basis(field), v_basis(field)
        if dense:
            batch_shape = field.shape[:-3]
            dim = field.shape[-1]
            if nu * mv <= mu * nv:
                tmp = _matmul(v_val, field)
                return _matmul(u_val, tmp.reshape(*batch_shape, nu, mv * dim)).reshape(
                    *batch_shape, mu, mv, dim
                )
            tmp = _matmul(u_val, field.reshape(*batch_shape, nu, nv * dim)).reshape(
                *batch_shape, mu, nv, dim
            )
            return _matmul(v_val, tmp)
        if is_grid:
            u_gath = jnp.take(field, u_indices(field), axis=-3)
            u_red = _einsum("ra,...ravd->...rvd", u_val, u_gath)
            v_gath = jnp.take(u_red, v_indices(field), axis=-2)
            return _einsum("cb,...rcbd->...rcd", v_val, v_gath)
        gath = _gather_pairs(field, u_indices(field), v_indices(field))
        return _einsum("ma,mb,...mabd->...md", u_val, v_val, gath)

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
