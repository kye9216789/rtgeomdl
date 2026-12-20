"""Differentiable NURBS layers and autograd operators for PyTorch.

Install with ``pip install "rtgeomdl[torch]"`` (requires ``torch >= 2.2``).

The bridge is split into two tiers:

- **Tier 1 (GPU/MPS-native ``nn.Module`` layers, 1st- & 2nd-order AD):**
  :class:`NurbsCurveLayer`, :class:`NurbsSurfaceLayer`, and
  :func:`basis_matrix_torch_csr`. Supports ``torch.compile(fullgraph=True)``,
  ``torch.func.vmap``, arbitrary leading batch dimensions, and
  ``torch.amp.autocast``.
- **Tier 2 (Dynamic-parameter, projection, and LSQ ``autograd.Function`` ops,
  1st-order AD):** :func:`eval_curve`, :func:`eval_curve_ders`,
  :func:`eval_surface`, :func:`eval_surface_grid`,
  :func:`project_curve_distance`, :func:`project_surface_distance`,
  :func:`project_curve`, :func:`project_surface`, :func:`fit_curve_lsq`,
  :func:`fit_curve_lsq_with_plan`, :func:`fit_surface_lsq`, and
  :func:`fit_surface_lsq_with_plan`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt

try:
    import torch
    from torch import Tensor, nn
except ImportError as exc:
    raise ImportError(
        "PyTorch is required to use rtgeomdl.torch; install with `pip install rtgeomdl[torch]`"
    ) from exc

from rtgeomdl._core import (
    CurveLsqDiffPlan,
    NurbsCurve,
    NurbsSurface,
    SurfaceLsqDiffPlan,
    basis_matrix_csr,
    curve_eval_ders_vjp,
    curve_eval_vjp,
    project_curve_distance_vjp,
    project_curve_vjp,
    project_surface_distance_vjp,
    project_surface_vjp,
    surface_eval_grid_vjp,
    surface_eval_vjp,
)


def _to_f64_numpy(tensor: Tensor) -> np.ndarray:
    return np.ascontiguousarray(tensor.detach().cpu().to(dtype=torch.float64).numpy())


def _from_numpy_device_dtype(
    arr: np.ndarray, device: torch.device, dtype: torch.dtype
) -> Tensor:
    writable = np.array(
        arr,
        dtype=np.float64,
        order="C",
        copy=not (arr.flags.c_contiguous and arr.flags.writeable),
    )
    return torch.from_numpy(writable).to(dtype=dtype).to(device=device)


def _from_numpy_like(arr: np.ndarray, ref: Tensor) -> Tensor:
    return _from_numpy_device_dtype(arr, ref.device, ref.dtype)


def _promote_dtypes(*tensors: Tensor | None) -> torch.dtype:
    dtype: torch.dtype | None = None
    for t in tensors:
        if t is None:
            continue
        if t.is_complex() or t.dtype == torch.bool:
            raise TypeError(f"expected real numeric tensor dtype, got {t.dtype}")
        dtype = t.dtype if dtype is None else torch.promote_types(dtype, t.dtype)
    assert dtype is not None
    if not dtype.is_floating_point:
        return torch.get_default_dtype()
    return dtype


def _accum_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return dtype


def _require_same_device(primary: Tensor, *named: tuple[str, Tensor | None]) -> torch.device:
    dev = primary.device
    for name, tensor in named:
        if tensor is not None and tensor.device != dev:
            raise ValueError(
                f"expected `{name}` on device {dev}, got {tensor.device}"
            )
    return dev


def _as_f64_1d(values: npt.ArrayLike) -> np.ndarray:
    if isinstance(values, Tensor):
        return _to_f64_numpy(values).reshape(-1)
    return np.ascontiguousarray(values, dtype=np.float64).reshape(-1)


def _extract_banded_basis(
    knots: npt.ArrayLike,
    degree: int,
    params: npt.ArrayLike,
    deriv_order: int = 0,
) -> tuple[np.ndarray, np.ndarray, int]:
    kv = _as_f64_1d(knots)
    u = _as_f64_1d(params)
    p1 = degree + 1
    m = u.shape[0]
    n_ctrl = kv.shape[0] - p1
    if deriv_order < 0:
        raise ValueError(f"deriv_order must be non-negative, got {deriv_order}")
    if m == 0:
        _, _, _, shape = basis_matrix_csr(kv, degree, u, 0)
        return (
            np.empty((0, p1), dtype=np.int64),
            np.empty((0, deriv_order + 1, p1), dtype=np.float64),
            shape[1],
        )

    vals_list: list[np.ndarray] = []
    col_indices: np.ndarray | None = None
    for k in range(deriv_order + 1):
        if k <= degree:
            data, indices, _indptr, shape = basis_matrix_csr(kv, degree, u, k)
            n_ctrl = shape[1]
            if col_indices is None:
                col_indices = np.ascontiguousarray(indices.reshape(m, p1), dtype=np.int64)
            vals_list.append(np.ascontiguousarray(data.reshape(m, p1), dtype=np.float64))
        else:
            vals_list.append(np.zeros((m, p1), dtype=np.float64))
    basis_vals = np.stack(vals_list, axis=1)
    assert col_indices is not None
    return col_indices, basis_vals, n_ctrl


def basis_matrix_torch_csr(
    knots: npt.ArrayLike,
    degree: int,
    params: npt.ArrayLike,
    *,
    order: int = 0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> Tensor:
    """Build a PyTorch sparse CSR B-spline basis (or derivative) matrix.

    Parameters
    ----------
    knots : array_like of float, shape (n_ctrl + degree + 1,)
        Non-decreasing knot vector.
    degree : int
        Polynomial degree :math:`p \\ge 1`.
    params : array_like of float, shape (M,)
        Parameter values within ``[knots[degree], knots[n_ctrl]]``.
    order : int, default=0
        Derivative order :math:`k \\ge 0`.
    dtype : torch.dtype, default=torch.float64
        Floating-point dtype of the sparse tensor values.
    device : torch.device or str, optional
        Target device (CPU or CUDA). Apple Silicon MPS is not supported.

    Returns
    -------
    torch.Tensor
        Sparse CSR tensor of shape ``(M, n_ctrl)``.

    Raises
    ------
    NotImplementedError
        If ``device`` is Apple Silicon ``mps`` (use :class:`NurbsCurveLayer` or
        :class:`NurbsSurfaceLayer` on MPS instead).
    """
    if device is not None and torch.device(device).type == "mps":
        raise NotImplementedError(
            "PyTorch does not support sparse CSR tensors on MPS; use device='cpu' "
            "or dense NurbsCurveLayer/NurbsSurfaceLayer on MPS"
        )
    kv = _as_f64_1d(knots)
    u = _as_f64_1d(params)
    data, indices, indptr, shape = basis_matrix_csr(kv, degree, u, order)
    crow = torch.from_numpy(np.ascontiguousarray(indptr, dtype=np.int64))
    col = torch.from_numpy(np.ascontiguousarray(indices, dtype=np.int64))
    val = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float64)).to(dtype=dtype)
    return torch.sparse_csr_tensor(
        crow, col, val, size=shape, dtype=dtype, device=device, check_invariants=False
    )


_DENSE_BASIS_MAX_CTRL = 128
_DENSE_BASIS_MAX_ELEMS = 262_144


def _dtype_eps_f64(dtype: torch.dtype) -> float | None:
    if dtype == torch.float64:
        return None
    if dtype == torch.bfloat16:
        return float(2.0**-7)
    if dtype.is_floating_point:
        return float(torch.finfo(dtype).eps)
    return None


def _snap_params_to_domain(
    u_f64: np.ndarray, knots_np: np.ndarray, degree: int, src_dtype: torch.dtype
) -> np.ndarray:
    eps = _dtype_eps_f64(src_dtype)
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


def _build_dense_basis_chunk(
    col_idx_np: np.ndarray, basis_np: np.ndarray, n_ctrl: int
) -> np.ndarray:
    m, k1, _ = basis_np.shape
    rows = np.arange(m, dtype=np.int64)[:, None]
    if k1 == 1:
        dense = np.zeros((m, n_ctrl), dtype=np.float64)
        dense[rows, col_idx_np] = basis_np[:, 0, :]
        return dense
    dense = np.zeros((k1, m, n_ctrl), dtype=np.float64)
    for k in range(k1):
        dense[k, rows, col_idx_np] = basis_np[:, k, :]
    return np.ascontiguousarray(dense.reshape(k1 * m, n_ctrl))


def _build_dense_basis(
    col_idx_np: np.ndarray, basis_np: np.ndarray, n_ctrl: int
) -> np.ndarray | None:
    m, k1, _ = basis_np.shape
    if m == 0 or n_ctrl == 0 or n_ctrl > _DENSE_BASIS_MAX_CTRL:
        return None
    if m * k1 * n_ctrl > _DENSE_BASIS_MAX_ELEMS:
        return None
    return _build_dense_basis_chunk(col_idx_np, basis_np, n_ctrl)


def _is_mps_deterministic(dev: torch.device) -> bool:
    return dev.type == "mps" and torch.are_deterministic_algorithms_enabled()


def _restore_buffer_from_f64(buf: Tensor, snap: np.ndarray) -> None:
    if buf.device.type != "meta" and buf.dtype in (torch.float32, torch.float64):
        buf.copy_(torch.from_numpy(snap).to(dtype=buf.dtype).to(device=buf.device))


def _select_basis_tensor(
    buf: Tensor, snap: np.ndarray, dev: torch.device, acc_dtype: torch.dtype
) -> Tensor:
    needs_snap = (
        (acc_dtype == torch.float64 and buf.dtype != torch.float64)
        or (acc_dtype == torch.float32 and buf.dtype in (torch.float16, torch.bfloat16))
    )
    if needs_snap:
        return torch.from_numpy(snap).to(dtype=acc_dtype).to(device=dev)
    if buf.device != dev or buf.dtype != acc_dtype:
        return buf.to(device=dev, dtype=acc_dtype)
    return buf


def _normalize_weights_torch(w_w: Tensor, dims: int | tuple[int, ...]) -> Tensor:
    w_abs = w_w.detach().abs()
    w_max = w_abs.amax(dim=dims, keepdim=True)
    w_min = w_abs.amin(dim=dims, keepdim=True)
    w_geo = w_max.sqrt() * w_min.sqrt()
    w_scale = torch.where(w_geo > 0, w_geo, torch.where(w_max > 0, w_max, 1.0))
    return w_w / w_scale


def _broadcast_ctrl_and_weight(ctrl_w: Tensor, w_exp: Tensor, ctrl_nd: int) -> tuple[Tensor, Tensor]:
    c_batch = ctrl_w.shape[:-ctrl_nd]
    w_batch = w_exp.shape[:-ctrl_nd]
    if c_batch == w_batch:
        return ctrl_w, w_exp
    batch_shape = torch.broadcast_shapes(c_batch, w_batch)
    ctrl_b = (
        ctrl_w.expand(*batch_shape, *ctrl_w.shape[-ctrl_nd:]) if c_batch != batch_shape else ctrl_w
    )
    w_b = w_exp.expand(*batch_shape, *w_exp.shape[-ctrl_nd:]) if w_batch != batch_shape else w_exp
    return ctrl_b, w_b


def _leibniz_derivs_torch(ad: Tensor, wd: Tensor, deriv_order: int) -> Tensor:
    w0 = wd[..., 0].unsqueeze(-1)
    derivs: list[Tensor] = [ad[..., 0, :] / w0]
    for k in range(1, deriv_order + 1):
        acc = ad[..., k, :]
        for i in range(1, k + 1):
            coeff = float(math.comb(k, i))
            acc = acc - coeff * wd[..., i].unsqueeze(-1) * derivs[k - i]
        derivs.append(acc / w0)
    return torch.stack(derivs, dim=-2)


def _contract_axis_chunked(
    idx_np: np.ndarray,
    vals_f64: np.ndarray,
    n_ctrl: int,
    field: Tensor,
) -> Tensor:
    m = idx_np.shape[0]
    if m == 0:
        return field.new_empty((*field.shape[:-2], 0, field.shape[-1]))
    dev = field.device
    dtype = field.dtype
    chunk_m = max(1, _DENSE_BASIS_MAX_ELEMS // max(1, n_ctrl))
    chunks: list[Tensor] = []
    for s in range(0, m, chunk_m):
        e = min(m, s + chunk_m)
        rows = np.arange(e - s, dtype=np.int64)[:, None]
        dense_np = np.zeros((e - s, n_ctrl), dtype=np.float64)
        dense_np[rows, idx_np[s:e]] = vals_f64[s:e]
        dense = torch.from_numpy(dense_np).to(dtype=dtype).to(device=dev)
        chunks.append(torch.matmul(dense, field))
    return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-2)


class NurbsCurveLayer(nn.Module):
    """Differentiable fixed-parameter NURBS curve evaluation layer (Tier 1).

    Precomputes exact B-spline basis tables at ``params`` and evaluates curves
    and rational derivatives up to ``deriv_order`` (including ``deriv_order > degree``
    via the Leibniz quotient recurrence) natively on CPU, CUDA, and Apple Silicon
    MPS. Compatible with 1st- and 2nd-order autograd, ``torch.compile(fullgraph=True)``,
    ``torch.func.vmap``, and ``torch.amp.autocast``.

    Parameters
    ----------
    knots : array_like of float, shape (n_ctrl + degree + 1,)
        Non-decreasing knot vector.
    degree : int
        Polynomial degree :math:`p \\ge 1`.
    params : array_like of float, shape (M,)
        Fixed evaluation parameters within the curve domain.
    deriv_order : int, default=0
        Maximum derivative order :math:`K \\ge 0` to evaluate.
    dtype : torch.dtype, default=torch.float64
        Buffer dtype for precomputed basis tensors.
    device : torch.device or str, optional
        Target device for precomputed basis buffers.
    """

    col_indices: Tensor
    basis_vals: Tensor
    dense_basis: Tensor | None

    def __init__(
        self,
        knots: npt.ArrayLike,
        degree: int,
        params: npt.ArrayLike,
        *,
        deriv_order: int = 0,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        col_idx_np, basis_np, n_ctrl = _extract_banded_basis(knots, degree, params, deriv_order)
        self.degree = int(degree)
        self.deriv_order = int(deriv_order)
        self.num_ctrlpts = int(n_ctrl)
        self.num_samples = int(col_idx_np.shape[0])
        self._col_indices_np = col_idx_np
        self._basis_vals_f64 = basis_np
        self._dense_basis_f64 = _build_dense_basis(col_idx_np, basis_np, n_ctrl)
        self.register_buffer(
            "col_indices",
            torch.from_numpy(col_idx_np).to(device=device),
        )
        self.register_buffer(
            "basis_vals",
            torch.from_numpy(basis_np).to(device=device, dtype=dtype),
        )
        if self._dense_basis_f64 is not None:
            self.register_buffer(
                "dense_basis",
                torch.from_numpy(self._dense_basis_f64).to(device=device, dtype=dtype),
            )
        else:
            self.register_buffer("dense_basis", None)

    def _apply(self, fn: Any, recurse: bool = True) -> NurbsCurveLayer:
        super()._apply(fn, recurse=recurse)
        _restore_buffer_from_f64(self.basis_vals, self._basis_vals_f64)
        if self.dense_basis is not None and self._dense_basis_f64 is not None:
            _restore_buffer_from_f64(self.dense_basis, self._dense_basis_f64)
        return self

    def _contract_field_chunked(self, field: Tensor) -> Tensor:
        dev = field.device
        acc_dtype = field.dtype
        m = self.num_samples
        n_ctrl = self.num_ctrlpts
        k1 = self.deriv_order + 1
        if m == 0:
            shape = (
                (*field.shape[:-2], 0, field.shape[-1])
                if self.deriv_order == 0
                else (*field.shape[:-2], 0, k1, field.shape[-1])
            )
            return field.new_empty(shape)
        chunk_m = max(1, _DENSE_BASIS_MAX_ELEMS // max(1, n_ctrl * k1))
        chunks: list[Tensor] = []
        for s in range(0, m, chunk_m):
            e = min(m, s + chunk_m)
            dense_np = _build_dense_basis_chunk(
                self._col_indices_np[s:e], self._basis_vals_f64[s:e], n_ctrl
            )
            dense = torch.from_numpy(dense_np).to(dtype=acc_dtype).to(device=dev)
            out = torch.matmul(dense, field)
            if self.deriv_order > 0:
                out = out.unflatten(-2, (k1, e - s)).transpose(-3, -2)
            chunks.append(out)
        if len(chunks) == 1:
            return chunks[0]
        return torch.cat(chunks, dim=-2 if self.deriv_order == 0 else -3)

    def _contract_field(self, field: Tensor) -> Tensor:
        acc_dtype = field.dtype
        dev = field.device
        if self.dense_basis is not None and self._dense_basis_f64 is not None:
            dense = _select_basis_tensor(self.dense_basis, self._dense_basis_f64, dev, acc_dtype)
            out = torch.matmul(dense, field)
            if self.deriv_order == 0:
                return out
            return out.unflatten(-2, (self.deriv_order + 1, self.num_samples)).transpose(-3, -2)

        if _is_mps_deterministic(dev):
            return self._contract_field_chunked(field)

        basis = _select_basis_tensor(self.basis_vals, self._basis_vals_f64, dev, acc_dtype)
        idx = self.col_indices if self.col_indices.device == dev else self.col_indices.to(device=dev)
        gathered = field[..., idx, :]
        if self.deriv_order == 0:
            return torch.einsum("mj,...mjd->...md", basis[:, 0, :], gathered)
        return torch.einsum("mkj,...mjd->...mkd", basis, gathered)

    def forward(self, ctrlpts: Tensor, weights: Tensor | None = None) -> Tensor:
        """Evaluate the curve (and optional derivatives) at the precomputed parameters.

        Parameters
        ----------
        ctrlpts : torch.Tensor, shape (..., n_ctrl, dim)
            Control points with arbitrary leading batch dimensions.
        weights : torch.Tensor, shape (..., n_ctrl), optional
            Strictly positive rational weights broadcastable against ``ctrlpts``
            batch dimensions. Pass ``None`` for non-rational B-spline evaluation.

        Returns
        -------
        torch.Tensor
            Evaluated points of shape ``(..., M, dim)`` when ``deriv_order == 0``,
            or derivatives of shape ``(..., M, deriv_order + 1, dim)`` when
            ``deriv_order > 0``.
        """
        dev = ctrlpts.device
        if dev.type in ("cpu", "cuda", "mps") and torch.is_autocast_enabled(dev.type):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return self._forward_acc(ctrlpts, weights)
        return self._forward_acc(ctrlpts, weights)

    def _forward_acc(self, ctrlpts: Tensor, weights: Tensor | None = None) -> Tensor:
        if ctrlpts.ndim < 2:
            raise ValueError(f"expected ctrlpts with ndim >= 2, got shape {tuple(ctrlpts.shape)}")
        if ctrlpts.shape[-2] != self.num_ctrlpts:
            raise ValueError(
                f"expected ctrlpts.shape[-2] == {self.num_ctrlpts}, got {ctrlpts.shape[-2]}"
            )
        _require_same_device(ctrlpts, ("weights", weights))
        work_dtype = _promote_dtypes(ctrlpts, weights)
        acc_dtype = _accum_dtype(work_dtype)
        ctrl_w = ctrlpts if ctrlpts.dtype == acc_dtype else ctrlpts.to(dtype=acc_dtype)

        if weights is None:
            out = self._contract_field(ctrl_w)
            return out if out.dtype == work_dtype else out.to(dtype=work_dtype)

        if weights.ndim < 1:
            raise ValueError(f"expected weights with ndim >= 1, got shape {tuple(weights.shape)}")
        if weights.shape[-1] != self.num_ctrlpts:
            raise ValueError(
                f"expected weights.shape[-1] == {self.num_ctrlpts}, got {weights.shape[-1]}"
            )
        w_w = weights if weights.dtype == acc_dtype else weights.to(dtype=acc_dtype)
        w_exp = _normalize_weights_torch(w_w, -1).unsqueeze(-1)
        ctrl_b, w_b = _broadcast_ctrl_and_weight(ctrl_w, w_exp, 2)
        homog = torch.cat([ctrl_b * w_b, w_b], dim=-1)
        out_h = self._contract_field(homog)

        if self.deriv_order == 0:
            res = out_h[..., :-1] / out_h[..., -1:]
            return res if res.dtype == work_dtype else res.to(dtype=work_dtype)

        res = _leibniz_derivs_torch(out_h[..., :-1], out_h[..., -1], self.deriv_order)
        return res if res.dtype == work_dtype else res.to(dtype=work_dtype)


class NurbsSurfaceLayer(nn.Module):
    """Differentiable fixed-parameter tensor-product NURBS surface layer (Tier 1).

    Evaluates a tensor-product NURBS surface on either a separable ``(Mu, Mv)``
    grid (``grid=True``) or ``M`` scattered ``(u_i, v_i)`` pairs (``grid=False``)
    natively on CPU, CUDA, and Apple Silicon MPS with 1st- and 2nd-order autograd.

    Parameters
    ----------
    knots_u : array_like of float, shape (nu + degree_u + 1,)
        Non-decreasing U-direction knot vector.
    knots_v : array_like of float, shape (nv + degree_v + 1,)
        Non-decreasing V-direction knot vector.
    degree_u : int
        Polynomial degree along U.
    degree_v : int
        Polynomial degree along V.
    us : array_like of float, shape (Mu,) or (M,)
        Fixed U evaluation parameters.
    vs : array_like of float, shape (Mv,) or (M,)
        Fixed V evaluation parameters (must match ``len(us)`` when ``grid=False``).
    grid : bool, default=True
        If ``True``, evaluate on the outer product grid ``us x vs``; otherwise
        evaluate at paired coordinates ``(us[i], vs[i])``.
    dtype : torch.dtype, default=torch.float64
        Buffer dtype for precomputed basis tensors.
    device : torch.device or str, optional
        Target device for precomputed basis buffers.
    """

    u_indices: Tensor
    u_vals: Tensor
    v_indices: Tensor
    v_vals: Tensor
    u_dense: Tensor | None
    v_dense: Tensor | None

    def __init__(
        self,
        knots_u: npt.ArrayLike,
        knots_v: npt.ArrayLike,
        degree_u: int,
        degree_v: int,
        us: npt.ArrayLike,
        vs: npt.ArrayLike,
        *,
        grid: bool = True,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        u_idx_np, u_vals_np, nu = _extract_banded_basis(knots_u, degree_u, us, 0)
        v_idx_np, v_vals_np, nv = _extract_banded_basis(knots_v, degree_v, vs, 0)
        if not grid and u_idx_np.shape[0] != v_idx_np.shape[0]:
            raise ValueError(
                f"scattered surface layer requires len(us) == len(vs), got {u_idx_np.shape[0]} vs {v_idx_np.shape[0]}"
            )
        self.degree_u = int(degree_u)
        self.degree_v = int(degree_v)
        self.num_ctrlpts_u = int(nu)
        self.num_ctrlpts_v = int(nv)
        self.num_samples_u = int(u_idx_np.shape[0])
        self.num_samples_v = int(v_idx_np.shape[0])
        self.grid = bool(grid)
        self._u_indices_np = u_idx_np
        self._v_indices_np = v_idx_np
        self._u_vals_f64 = np.ascontiguousarray(u_vals_np[:, 0, :], dtype=np.float64)
        self._v_vals_f64 = np.ascontiguousarray(v_vals_np[:, 0, :], dtype=np.float64)
        u_dense_np = _build_dense_basis(u_idx_np, u_vals_np, nu) if self.grid else None
        v_dense_np = _build_dense_basis(v_idx_np, v_vals_np, nv) if self.grid else None
        if u_dense_np is None or v_dense_np is None:
            u_dense_np = None
            v_dense_np = None
        self._u_dense_f64 = u_dense_np
        self._v_dense_f64 = v_dense_np
        self.register_buffer("u_indices", torch.from_numpy(u_idx_np).to(device=device))
        self.register_buffer(
            "u_vals",
            torch.from_numpy(self._u_vals_f64).to(device=device, dtype=dtype),
        )
        self.register_buffer("v_indices", torch.from_numpy(v_idx_np).to(device=device))
        self.register_buffer(
            "v_vals",
            torch.from_numpy(self._v_vals_f64).to(device=device, dtype=dtype),
        )
        if u_dense_np is not None and v_dense_np is not None:
            self.register_buffer(
                "u_dense",
                torch.from_numpy(u_dense_np).to(device=device, dtype=dtype),
            )
            self.register_buffer(
                "v_dense",
                torch.from_numpy(v_dense_np).to(device=device, dtype=dtype),
            )
        else:
            self.register_buffer("u_dense", None)
            self.register_buffer("v_dense", None)

    def _apply(self, fn: Any, recurse: bool = True) -> NurbsSurfaceLayer:
        super()._apply(fn, recurse=recurse)
        _restore_buffer_from_f64(self.u_vals, self._u_vals_f64)
        _restore_buffer_from_f64(self.v_vals, self._v_vals_f64)
        if self.u_dense is not None and self._u_dense_f64 is not None:
            _restore_buffer_from_f64(self.u_dense, self._u_dense_f64)
        if self.v_dense is not None and self._v_dense_f64 is not None:
            _restore_buffer_from_f64(self.v_dense, self._v_dense_f64)
        return self

    def _contract_grid_chunked(self, field: Tensor) -> Tensor:
        dim = field.shape[-1]
        if self.num_ctrlpts_u * self.num_samples_v <= self.num_samples_u * self.num_ctrlpts_v:
            tmp = _contract_axis_chunked(
                self._v_indices_np, self._v_vals_f64, self.num_ctrlpts_v, field
            )
            return _contract_axis_chunked(
                self._u_indices_np, self._u_vals_f64, self.num_ctrlpts_u, tmp.flatten(-2)
            ).unflatten(-1, (self.num_samples_v, dim))
        tmp = _contract_axis_chunked(
            self._u_indices_np, self._u_vals_f64, self.num_ctrlpts_u, field.flatten(-2)
        ).unflatten(-1, (self.num_ctrlpts_v, dim))
        return _contract_axis_chunked(
            self._v_indices_np, self._v_vals_f64, self.num_ctrlpts_v, tmp
        )

    def _contract_scattered_chunked(self, field: Tensor) -> Tensor:
        m = self.num_samples_u
        nu = self.num_ctrlpts_u
        nv = self.num_ctrlpts_v
        n_flat = nu * nv
        dim = field.shape[-1]
        batch_shape = field.shape[:-3]
        if m == 0:
            return field.new_empty((*batch_shape, 0, dim))
        dev = field.device
        dtype = field.dtype
        flat_field = field.reshape(*batch_shape, n_flat, dim)
        chunk_m = max(1, _DENSE_BASIS_MAX_ELEMS // max(1, n_flat))
        chunks: list[Tensor] = []
        for s in range(0, m, chunk_m):
            e = min(m, s + chunk_m)
            cm = e - s
            u_i = self._u_indices_np[s:e]
            v_i = self._v_indices_np[s:e]
            u_v = self._u_vals_f64[s:e]
            v_v = self._v_vals_f64[s:e]
            flat_i = (u_i[:, :, None] * nv + v_i[:, None, :]).reshape(cm, -1)
            outer_w = (u_v[:, :, None] * v_v[:, None, :]).reshape(cm, -1)
            dense_np = np.zeros((cm, n_flat), dtype=np.float64)
            rows = np.arange(cm, dtype=np.int64)[:, None]
            np.add.at(dense_np, (rows, flat_i), outer_w)
            dense = torch.from_numpy(dense_np).to(dtype=dtype).to(device=dev)
            chunks.append(torch.matmul(dense, flat_field))
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-2)

    def _contract_tensor(self, field: Tensor) -> Tensor:
        dev = field.device
        dtype = field.dtype
        if (
            self.grid
            and self.u_dense is not None
            and self.v_dense is not None
            and self._u_dense_f64 is not None
            and self._v_dense_f64 is not None
        ):
            u_mat = _select_basis_tensor(self.u_dense, self._u_dense_f64, dev, dtype)
            v_mat = _select_basis_tensor(self.v_dense, self._v_dense_f64, dev, dtype)
            dim = field.shape[-1]
            if self.num_ctrlpts_u * self.num_samples_v <= self.num_samples_u * self.num_ctrlpts_v:
                tmp = torch.matmul(v_mat, field)
                return torch.matmul(u_mat, tmp.flatten(-2)).unflatten(-1, (self.num_samples_v, dim))
            tmp = torch.matmul(u_mat, field.flatten(-2)).unflatten(-1, (self.num_ctrlpts_v, dim))
            return torch.matmul(v_mat, tmp)

        if _is_mps_deterministic(dev):
            return (
                self._contract_grid_chunked(field)
                if self.grid
                else self._contract_scattered_chunked(field)
            )

        u_idx = self.u_indices if self.u_indices.device == dev else self.u_indices.to(device=dev)
        v_idx = self.v_indices if self.v_indices.device == dev else self.v_indices.to(device=dev)
        u_val = _select_basis_tensor(self.u_vals, self._u_vals_f64, dev, dtype)
        v_val = _select_basis_tensor(self.v_vals, self._v_vals_f64, dev, dtype)

        if self.grid:
            u_gath = field[..., u_idx, :, :]
            u_red = torch.einsum("ra,...ravd->...rvd", u_val, u_gath)
            v_gath = u_red[..., v_idx, :]
            return torch.einsum("cb,...rcbd->...rcd", v_val, v_gath)

        batch_shape = field.shape[:-3]
        dim = field.shape[-1]
        flat_field = field.reshape(*batch_shape, self.num_ctrlpts_u * self.num_ctrlpts_v, dim)
        flat_idx = u_idx.unsqueeze(-1) * self.num_ctrlpts_v + v_idx.unsqueeze(-2)
        gath = flat_field[..., flat_idx, :]
        return torch.einsum("ma,mb,...mabd->...md", u_val, v_val, gath)

    def forward(self, ctrlpts: Tensor, weights: Tensor | None = None) -> Tensor:
        """Evaluate the NURBS surface at the precomputed ``(us, vs)`` coordinates.

        Parameters
        ----------
        ctrlpts : torch.Tensor, shape (..., nu, nv, dim)
            Control net with arbitrary leading batch dimensions.
        weights : torch.Tensor, shape (..., nu, nv), optional
            Strictly positive rational weights broadcastable against ``ctrlpts``
            batch dimensions. Pass ``None`` for non-rational evaluation.

        Returns
        -------
        torch.Tensor
            Surface points of shape ``(..., Mu, Mv, dim)`` when ``grid=True``,
            or ``(..., M, dim)`` when ``grid=False``.
        """
        dev = ctrlpts.device
        if dev.type in ("cpu", "cuda", "mps") and torch.is_autocast_enabled(dev.type):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                return self._forward_acc(ctrlpts, weights)
        return self._forward_acc(ctrlpts, weights)

    def _forward_acc(self, ctrlpts: Tensor, weights: Tensor | None = None) -> Tensor:
        if ctrlpts.ndim < 3:
            raise ValueError(f"expected ctrlpts with ndim >= 3, got shape {tuple(ctrlpts.shape)}")
        if ctrlpts.shape[-3] != self.num_ctrlpts_u or ctrlpts.shape[-2] != self.num_ctrlpts_v:
            raise ValueError(
                f"expected ctrlpts.shape[-3:-1] == ({self.num_ctrlpts_u}, {self.num_ctrlpts_v}), "
                f"got ({ctrlpts.shape[-3]}, {ctrlpts.shape[-2]})"
            )
        _require_same_device(ctrlpts, ("weights", weights))
        work_dtype = _promote_dtypes(ctrlpts, weights)
        acc_dtype = _accum_dtype(work_dtype)
        ctrl_w = ctrlpts if ctrlpts.dtype == acc_dtype else ctrlpts.to(dtype=acc_dtype)
        if weights is None:
            out = self._contract_tensor(ctrl_w)
            return out if out.dtype == work_dtype else out.to(dtype=work_dtype)

        if weights.ndim < 2:
            raise ValueError(f"expected weights with ndim >= 2, got shape {tuple(weights.shape)}")
        if weights.shape[-2] != self.num_ctrlpts_u or weights.shape[-1] != self.num_ctrlpts_v:
            raise ValueError(
                f"expected weights.shape[-2:] == ({self.num_ctrlpts_u}, {self.num_ctrlpts_v}), "
                f"got ({weights.shape[-2]}, {weights.shape[-1]})"
            )
        w_w = weights if weights.dtype == acc_dtype else weights.to(dtype=acc_dtype)
        w_exp = _normalize_weights_torch(w_w, (-2, -1)).unsqueeze(-1)
        ctrl_b, w_b = _broadcast_ctrl_and_weight(ctrl_w, w_exp, 3)
        homog = torch.cat([ctrl_b * w_b, w_b], dim=-1)
        out_h = self._contract_tensor(homog)
        res = out_h[..., :-1] / out_h[..., -1:]
        return res if res.dtype == work_dtype else res.to(dtype=work_dtype)


class _EvalCurveFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        u: Tensor,
        ctrlpts: Tensor,
        weights: Tensor | None,
        knots_np: np.ndarray,
        degree: int,
    ) -> Tensor:
        _require_same_device(ctrlpts, ("u", u), ("weights", weights))
        out_dtype = _promote_dtypes(u, ctrlpts, weights)
        u_np = _snap_params_to_domain(_to_f64_numpy(u), knots_np, degree, u.dtype)
        p_np = _to_f64_numpy(ctrlpts)
        w_np = _to_f64_numpy(weights) if weights is not None else None
        curve = NurbsCurve(degree, p_np, knots_np, w_np)
        out_np = curve.eval_batch(u_np)
        ctx.curve = curve
        ctx.u_np = u_np
        ctx.u_ref = u
        ctx.p_ref = ctrlpts
        ctx.w_ref = weights
        return _from_numpy_device_dtype(out_np, ctrlpts.device, out_dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        g_np = _to_f64_numpy(grad_out)
        vjp = curve_eval_vjp(ctx.curve, ctx.u_np, g_np)
        grad_u = _from_numpy_like(vjp.grad_u, ctx.u_ref) if ctx.needs_input_grad[0] else None
        grad_p = (
            _from_numpy_like(vjp.grad_ctrlpts, ctx.p_ref) if ctx.needs_input_grad[1] else None
        )
        grad_w = None
        if ctx.w_ref is not None and ctx.needs_input_grad[2] and vjp.grad_weights is not None:
            grad_w = _from_numpy_like(vjp.grad_weights, ctx.w_ref)
        return grad_u, grad_p, grad_w, None, None


class _EvalCurveDersFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        u: Tensor,
        ctrlpts: Tensor,
        weights: Tensor | None,
        knots_np: np.ndarray,
        degree: int,
        order: int,
    ) -> Tensor:
        _require_same_device(ctrlpts, ("u", u), ("weights", weights))
        out_dtype = _promote_dtypes(u, ctrlpts, weights)
        u_np = _snap_params_to_domain(_to_f64_numpy(u), knots_np, degree, u.dtype)
        p_np = _to_f64_numpy(ctrlpts)
        w_np = _to_f64_numpy(weights) if weights is not None else None
        curve = NurbsCurve(degree, p_np, knots_np, w_np)
        out_np = curve.eval_ders_batch(u_np, order)
        ctx.curve = curve
        ctx.u_np = u_np
        ctx.order = order
        ctx.u_ref = u
        ctx.p_ref = ctrlpts
        ctx.w_ref = weights
        return _from_numpy_device_dtype(out_np, ctrlpts.device, out_dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        g_np = _to_f64_numpy(grad_out)
        vjp = curve_eval_ders_vjp(ctx.curve, ctx.u_np, ctx.order, g_np)
        grad_u = _from_numpy_like(vjp.grad_u, ctx.u_ref) if ctx.needs_input_grad[0] else None
        grad_p = (
            _from_numpy_like(vjp.grad_ctrlpts, ctx.p_ref) if ctx.needs_input_grad[1] else None
        )
        grad_w = None
        if ctx.w_ref is not None and ctx.needs_input_grad[2] and vjp.grad_weights is not None:
            grad_w = _from_numpy_like(vjp.grad_weights, ctx.w_ref)
        return grad_u, grad_p, grad_w, None, None, None


class _EvalSurfaceFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        u: Tensor,
        v: Tensor,
        ctrlpts: Tensor,
        weights: Tensor | None,
        knots_u_np: np.ndarray,
        knots_v_np: np.ndarray,
        degree_u: int,
        degree_v: int,
    ) -> Tensor:
        _require_same_device(ctrlpts, ("u", u), ("v", v), ("weights", weights))
        out_dtype = _promote_dtypes(u, v, ctrlpts, weights)
        u_np = _snap_params_to_domain(_to_f64_numpy(u), knots_u_np, degree_u, u.dtype)
        v_np = _snap_params_to_domain(_to_f64_numpy(v), knots_v_np, degree_v, v.dtype)
        p_np = _to_f64_numpy(ctrlpts)
        w_np = _to_f64_numpy(weights) if weights is not None else None
        surf = NurbsSurface(degree_u, degree_v, p_np, knots_u_np, knots_v_np, w_np)
        out_np = surf.eval_batch(u_np, v_np)
        ctx.surf = surf
        ctx.u_np = u_np
        ctx.v_np = v_np
        ctx.u_ref = u
        ctx.v_ref = v
        ctx.p_ref = ctrlpts
        ctx.w_ref = weights
        return _from_numpy_device_dtype(out_np, ctrlpts.device, out_dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        g_np = _to_f64_numpy(grad_out)
        vjp = surface_eval_vjp(ctx.surf, ctx.u_np, ctx.v_np, g_np)
        grad_u = _from_numpy_like(vjp.grad_u, ctx.u_ref) if ctx.needs_input_grad[0] else None
        grad_v = _from_numpy_like(vjp.grad_v, ctx.v_ref) if ctx.needs_input_grad[1] else None
        grad_p = (
            _from_numpy_like(vjp.grad_ctrlpts, ctx.p_ref) if ctx.needs_input_grad[2] else None
        )
        grad_w = None
        if ctx.w_ref is not None and ctx.needs_input_grad[3] and vjp.grad_weights is not None:
            grad_w = _from_numpy_like(vjp.grad_weights, ctx.w_ref)
        return grad_u, grad_v, grad_p, grad_w, None, None, None, None


class _EvalSurfaceGridFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        us: Tensor,
        vs: Tensor,
        ctrlpts: Tensor,
        weights: Tensor | None,
        knots_u_np: np.ndarray,
        knots_v_np: np.ndarray,
        degree_u: int,
        degree_v: int,
    ) -> Tensor:
        _require_same_device(ctrlpts, ("us", us), ("vs", vs), ("weights", weights))
        out_dtype = _promote_dtypes(us, vs, ctrlpts, weights)
        u_np = _snap_params_to_domain(_to_f64_numpy(us), knots_u_np, degree_u, us.dtype)
        v_np = _snap_params_to_domain(_to_f64_numpy(vs), knots_v_np, degree_v, vs.dtype)
        p_np = _to_f64_numpy(ctrlpts)
        w_np = _to_f64_numpy(weights) if weights is not None else None
        surf = NurbsSurface(degree_u, degree_v, p_np, knots_u_np, knots_v_np, w_np)
        out_np = surf.eval_grid(u_np, v_np)
        ctx.surf = surf
        ctx.u_np = u_np
        ctx.v_np = v_np
        ctx.u_ref = us
        ctx.v_ref = vs
        ctx.p_ref = ctrlpts
        ctx.w_ref = weights
        return _from_numpy_device_dtype(out_np, ctrlpts.device, out_dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        g_np = _to_f64_numpy(grad_out)
        vjp = surface_eval_grid_vjp(ctx.surf, ctx.u_np, ctx.v_np, g_np)
        grad_u = _from_numpy_like(vjp.grad_u, ctx.u_ref) if ctx.needs_input_grad[0] else None
        grad_v = _from_numpy_like(vjp.grad_v, ctx.v_ref) if ctx.needs_input_grad[1] else None
        grad_p = (
            _from_numpy_like(vjp.grad_ctrlpts, ctx.p_ref) if ctx.needs_input_grad[2] else None
        )
        grad_w = None
        if ctx.w_ref is not None and ctx.needs_input_grad[3] and vjp.grad_weights is not None:
            grad_w = _from_numpy_like(vjp.grad_weights, ctx.w_ref)
        return grad_u, grad_v, grad_p, grad_w, None, None, None, None


class _ProjectCurveDistanceFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        targets: Tensor,
        ctrlpts: Tensor,
        weights: Tensor | None,
        knots_np: np.ndarray,
        degree: int,
        squared: bool,
        init_u_np: np.ndarray | None,
        point_tol: float | None,
        cosine_tol: float,
        max_iter: int,
    ) -> Tensor:
        _require_same_device(targets, ("ctrlpts", ctrlpts), ("weights", weights))
        out_dtype = _promote_dtypes(targets, ctrlpts, weights)
        t_np = _to_f64_numpy(targets)
        p_np = _to_f64_numpy(ctrlpts)
        w_np = _to_f64_numpy(weights) if weights is not None else None
        curve = NurbsCurve(degree, p_np, knots_np, w_np)
        proj = curve.project_points_batch(
            t_np,
            init_u=init_u_np,
            point_tol=point_tol,
            cosine_tol=cosine_tol,
            max_iter=max_iter,
        )
        params_np = np.ascontiguousarray(proj.params, dtype=np.float64)
        dists_np = np.ascontiguousarray(proj.distances, dtype=np.float64)
        out_np = dists_np * dists_np if squared else dists_np
        ctx.curve = curve
        ctx.t_np = t_np
        ctx.params_np = params_np
        ctx.squared = squared
        ctx.t_ref = targets
        ctx.p_ref = ctrlpts
        ctx.w_ref = weights
        return _from_numpy_device_dtype(out_np, targets.device, out_dtype)

    @staticmethod
    def backward(ctx: Any, grad_dist: Tensor) -> tuple[Tensor | None, ...]:
        gd_np = _to_f64_numpy(grad_dist)
        vjp = project_curve_distance_vjp(
            ctx.curve, ctx.t_np, ctx.params_np, gd_np, squared=ctx.squared
        )
        grad_t = _from_numpy_like(vjp.grad_targets, ctx.t_ref) if ctx.needs_input_grad[0] else None
        grad_p = (
            _from_numpy_like(vjp.grad_ctrlpts, ctx.p_ref) if ctx.needs_input_grad[1] else None
        )
        grad_w = None
        if ctx.w_ref is not None and ctx.needs_input_grad[2] and vjp.grad_weights is not None:
            grad_w = _from_numpy_like(vjp.grad_weights, ctx.w_ref)
        return grad_t, grad_p, grad_w, None, None, None, None, None, None, None


class _ProjectSurfaceDistanceFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        targets: Tensor,
        ctrlpts: Tensor,
        weights: Tensor | None,
        knots_u_np: np.ndarray,
        knots_v_np: np.ndarray,
        degree_u: int,
        degree_v: int,
        squared: bool,
        point_tol: float | None,
        cosine_tol: float,
        max_iter: int,
    ) -> Tensor:
        _require_same_device(targets, ("ctrlpts", ctrlpts), ("weights", weights))
        out_dtype = _promote_dtypes(targets, ctrlpts, weights)
        t_np = _to_f64_numpy(targets)
        p_np = _to_f64_numpy(ctrlpts)
        w_np = _to_f64_numpy(weights) if weights is not None else None
        surf = NurbsSurface(degree_u, degree_v, p_np, knots_u_np, knots_v_np, w_np)
        proj = surf.project_points_batch(
            t_np,
            point_tol=point_tol,
            cosine_tol=cosine_tol,
            max_iter=max_iter,
        )
        pu_np = np.ascontiguousarray(proj.params_u, dtype=np.float64)
        pv_np = np.ascontiguousarray(proj.params_v, dtype=np.float64)
        dists_np = np.ascontiguousarray(proj.distances, dtype=np.float64)
        out_np = dists_np * dists_np if squared else dists_np
        ctx.surf = surf
        ctx.t_np = t_np
        ctx.pu_np = pu_np
        ctx.pv_np = pv_np
        ctx.squared = squared
        ctx.t_ref = targets
        ctx.p_ref = ctrlpts
        ctx.w_ref = weights
        return _from_numpy_device_dtype(out_np, targets.device, out_dtype)

    @staticmethod
    def backward(ctx: Any, grad_dist: Tensor) -> tuple[Tensor | None, ...]:
        gd_np = _to_f64_numpy(grad_dist)
        vjp = project_surface_distance_vjp(
            ctx.surf, ctx.t_np, ctx.pu_np, ctx.pv_np, gd_np, squared=ctx.squared
        )
        grad_t = _from_numpy_like(vjp.grad_targets, ctx.t_ref) if ctx.needs_input_grad[0] else None
        grad_p = (
            _from_numpy_like(vjp.grad_ctrlpts, ctx.p_ref) if ctx.needs_input_grad[1] else None
        )
        grad_w = None
        if ctx.w_ref is not None and ctx.needs_input_grad[2] and vjp.grad_weights is not None:
            grad_w = _from_numpy_like(vjp.grad_weights, ctx.w_ref)
        return grad_t, grad_p, grad_w, None, None, None, None, None, None, None, None


class _ProjectCurveFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        targets: Tensor,
        ctrlpts: Tensor,
        weights: Tensor | None,
        knots_np: np.ndarray,
        degree: int,
        squared_dist: bool,
        init_u_np: np.ndarray | None,
        point_tol: float | None,
        cosine_tol: float,
        max_iter: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        _require_same_device(targets, ("ctrlpts", ctrlpts), ("weights", weights))
        out_dtype = _promote_dtypes(targets, ctrlpts, weights)
        t_np = _to_f64_numpy(targets)
        p_np = _to_f64_numpy(ctrlpts)
        w_np = _to_f64_numpy(weights) if weights is not None else None
        curve = NurbsCurve(degree, p_np, knots_np, w_np)
        proj = curve.project_points_batch(
            t_np,
            init_u=init_u_np,
            point_tol=point_tol,
            cosine_tol=cosine_tol,
            max_iter=max_iter,
        )
        params_np = np.ascontiguousarray(proj.params, dtype=np.float64)
        points_np = np.ascontiguousarray(proj.points, dtype=np.float64)
        dists_np = np.ascontiguousarray(proj.distances, dtype=np.float64)
        d_out_np = dists_np * dists_np if squared_dist else dists_np
        ctx.curve = curve
        ctx.t_np = t_np
        ctx.params_np = params_np
        ctx.squared_dist = squared_dist
        ctx.t_ref = targets
        ctx.p_ref = ctrlpts
        ctx.w_ref = weights
        return (
            _from_numpy_device_dtype(params_np, targets.device, out_dtype),
            _from_numpy_device_dtype(points_np, targets.device, out_dtype),
            _from_numpy_device_dtype(d_out_np, targets.device, out_dtype),
        )

    @staticmethod
    def backward(
        ctx: Any,
        grad_u: Tensor | None,
        grad_points: Tensor | None,
        grad_dist: Tensor | None,
    ) -> tuple[Tensor | None, ...]:
        if grad_u is None and grad_points is None and grad_dist is None:
            return (None,) * 10
        gu_np = _to_f64_numpy(grad_u) if grad_u is not None else None
        gp_np = _to_f64_numpy(grad_points) if grad_points is not None else None
        gd_np = _to_f64_numpy(grad_dist) if grad_dist is not None else None
        vjp = project_curve_vjp(
            ctx.curve,
            ctx.t_np,
            ctx.params_np,
            grad_u=gu_np,
            grad_points=gp_np,
            grad_dist=gd_np,
            squared_dist=ctx.squared_dist,
        )
        grad_t = _from_numpy_like(vjp.grad_targets, ctx.t_ref) if ctx.needs_input_grad[0] else None
        grad_p = (
            _from_numpy_like(vjp.grad_ctrlpts, ctx.p_ref) if ctx.needs_input_grad[1] else None
        )
        grad_w = None
        if ctx.w_ref is not None and ctx.needs_input_grad[2] and vjp.grad_weights is not None:
            grad_w = _from_numpy_like(vjp.grad_weights, ctx.w_ref)
        return grad_t, grad_p, grad_w, None, None, None, None, None, None, None


class _ProjectSurfaceFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        targets: Tensor,
        ctrlpts: Tensor,
        weights: Tensor | None,
        knots_u_np: np.ndarray,
        knots_v_np: np.ndarray,
        degree_u: int,
        degree_v: int,
        squared_dist: bool,
        point_tol: float | None,
        cosine_tol: float,
        max_iter: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        _require_same_device(targets, ("ctrlpts", ctrlpts), ("weights", weights))
        out_dtype = _promote_dtypes(targets, ctrlpts, weights)
        t_np = _to_f64_numpy(targets)
        p_np = _to_f64_numpy(ctrlpts)
        w_np = _to_f64_numpy(weights) if weights is not None else None
        surf = NurbsSurface(degree_u, degree_v, p_np, knots_u_np, knots_v_np, w_np)
        proj = surf.project_points_batch(
            t_np,
            point_tol=point_tol,
            cosine_tol=cosine_tol,
            max_iter=max_iter,
        )
        pu_np = np.ascontiguousarray(proj.params_u, dtype=np.float64)
        pv_np = np.ascontiguousarray(proj.params_v, dtype=np.float64)
        points_np = np.ascontiguousarray(proj.points, dtype=np.float64)
        dists_np = np.ascontiguousarray(proj.distances, dtype=np.float64)
        d_out_np = dists_np * dists_np if squared_dist else dists_np
        ctx.surf = surf
        ctx.t_np = t_np
        ctx.pu_np = pu_np
        ctx.pv_np = pv_np
        ctx.squared_dist = squared_dist
        ctx.t_ref = targets
        ctx.p_ref = ctrlpts
        ctx.w_ref = weights
        return (
            _from_numpy_device_dtype(pu_np, targets.device, out_dtype),
            _from_numpy_device_dtype(pv_np, targets.device, out_dtype),
            _from_numpy_device_dtype(points_np, targets.device, out_dtype),
            _from_numpy_device_dtype(d_out_np, targets.device, out_dtype),
        )

    @staticmethod
    def backward(
        ctx: Any,
        grad_u: Tensor | None,
        grad_v: Tensor | None,
        grad_points: Tensor | None,
        grad_dist: Tensor | None,
    ) -> tuple[Tensor | None, ...]:
        if grad_u is None and grad_v is None and grad_points is None and grad_dist is None:
            return (None,) * 11
        gu_np = _to_f64_numpy(grad_u) if grad_u is not None else None
        gv_np = _to_f64_numpy(grad_v) if grad_v is not None else None
        gp_np = _to_f64_numpy(grad_points) if grad_points is not None else None
        gd_np = _to_f64_numpy(grad_dist) if grad_dist is not None else None
        vjp = project_surface_vjp(
            ctx.surf,
            ctx.t_np,
            ctx.pu_np,
            ctx.pv_np,
            grad_u=gu_np,
            grad_v=gv_np,
            grad_points=gp_np,
            grad_dist=gd_np,
            squared_dist=ctx.squared_dist,
        )
        grad_t = _from_numpy_like(vjp.grad_targets, ctx.t_ref) if ctx.needs_input_grad[0] else None
        grad_p = (
            _from_numpy_like(vjp.grad_ctrlpts, ctx.p_ref) if ctx.needs_input_grad[1] else None
        )
        grad_w = None
        if ctx.w_ref is not None and ctx.needs_input_grad[2] and vjp.grad_weights is not None:
            grad_w = _from_numpy_like(vjp.grad_weights, ctx.w_ref)
        return grad_t, grad_p, grad_w, None, None, None, None, None, None, None, None


class _FitCurveLsqPlanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        points: Tensor,
        plan: CurveLsqDiffPlan,
        precomputed: np.ndarray | None,
    ) -> Tensor:
        out_dtype = _promote_dtypes(points)
        ctrl_np = precomputed if precomputed is not None else plan.solve(_to_f64_numpy(points))
        ctx.plan = plan
        ctx.ref = points
        return _from_numpy_device_dtype(ctrl_np, points.device, out_dtype)

    @staticmethod
    def backward(ctx: Any, grad_ctrlpts: Tensor) -> tuple[Tensor | None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None
        gp_np = _to_f64_numpy(grad_ctrlpts)
        gq_np = ctx.plan.vjp(gp_np)
        return _from_numpy_like(gq_np, ctx.ref), None, None


class _FitSurfaceLsqPlanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        grid: Tensor,
        plan: SurfaceLsqDiffPlan,
        precomputed: np.ndarray | None,
    ) -> Tensor:
        out_dtype = _promote_dtypes(grid)
        ctrl_np = precomputed if precomputed is not None else plan.solve(_to_f64_numpy(grid))
        ctx.plan = plan
        ctx.ref = grid
        return _from_numpy_device_dtype(ctrl_np, grid.device, out_dtype)

    @staticmethod
    def backward(ctx: Any, grad_ctrlpts: Tensor) -> tuple[Tensor | None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None
        gp_np = _to_f64_numpy(grad_ctrlpts)
        gq_np = ctx.plan.vjp(gp_np)
        return _from_numpy_like(gq_np, ctx.ref), None, None


def eval_curve(
    u: Tensor,
    ctrlpts: Tensor,
    knots: npt.ArrayLike,
    degree: int,
    weights: Tensor | None = None,
) -> Tensor:
    """Evaluate a NURBS curve at differentiable parameters ``u`` (Tier 2).

    Backpropagates exact analytic 1st-order gradients with respect to ``u``,
    ``ctrlpts``, and optional ``weights`` via ``rtgeomdl.curve_eval_vjp``.

    Parameters
    ----------
    u : torch.Tensor, shape (M,)
        Parameter values within the curve domain.
    ctrlpts : torch.Tensor, shape (n_ctrl, dim)
        Curve control points.
    knots : array_like of float, shape (n_ctrl + degree + 1,)
        Non-decreasing knot vector (treated as fixed).
    degree : int
        Curve degree :math:`p \\ge 1`.
    weights : torch.Tensor, shape (n_ctrl,), optional
        Strictly positive rational weights.

    Returns
    -------
    torch.Tensor, shape (M, dim)
        Evaluated curve points :math:`C(u_i)`.
    """
    return _EvalCurveFn.apply(u, ctrlpts, weights, _as_f64_1d(knots), int(degree))


def eval_curve_ders(
    u: Tensor,
    ctrlpts: Tensor,
    knots: npt.ArrayLike,
    degree: int,
    order: int = 1,
    weights: Tensor | None = None,
) -> Tensor:
    """Evaluate curve derivatives up to ``order`` at differentiable ``u`` (Tier 2).

    Supports arbitrary derivative orders :math:`K \\ge 0`, including ``order > degree``
    on rational curves via the exact reverse Leibniz quotient recurrence.

    Parameters
    ----------
    u : torch.Tensor, shape (M,)
        Parameter values within the curve domain.
    ctrlpts : torch.Tensor, shape (n_ctrl, dim)
        Curve control points.
    knots : array_like of float, shape (n_ctrl + degree + 1,)
        Non-decreasing knot vector (treated as fixed).
    degree : int
        Curve degree :math:`p \\ge 1`.
    order : int, default=1
        Maximum derivative order :math:`K \\ge 0`.
    weights : torch.Tensor, shape (n_ctrl,), optional
        Strictly positive rational weights.

    Returns
    -------
    torch.Tensor, shape (M, order + 1, dim)
        Evaluated derivatives :math:`[C(u_i), C'(u_i), \\dots, C^{(K)}(u_i)]`.
    """
    return _EvalCurveDersFn.apply(
        u, ctrlpts, weights, _as_f64_1d(knots), int(degree), int(order)
    )


def eval_surface(
    u: Tensor,
    v: Tensor,
    ctrlpts: Tensor,
    knots_u: npt.ArrayLike,
    knots_v: npt.ArrayLike,
    degree_u: int,
    degree_v: int,
    weights: Tensor | None = None,
) -> Tensor:
    """Evaluate a NURBS surface at differentiable scattered ``(u, v)`` pairs (Tier 2).

    Parameters
    ----------
    u : torch.Tensor, shape (M,)
        U-direction parameter values.
    v : torch.Tensor, shape (M,)
        V-direction parameter values (same length as ``u``).
    ctrlpts : torch.Tensor, shape (nu, nv, dim)
        Surface control net.
    knots_u : array_like of float
        U-direction knot vector (treated as fixed).
    knots_v : array_like of float
        V-direction knot vector (treated as fixed).
    degree_u : int
        Polynomial degree along U.
    degree_v : int
        Polynomial degree along V.
    weights : torch.Tensor, shape (nu, nv), optional
        Strictly positive rational weights.

    Returns
    -------
    torch.Tensor, shape (M, dim)
        Evaluated surface points :math:`S(u_i, v_i)`.
    """
    return _EvalSurfaceFn.apply(
        u,
        v,
        ctrlpts,
        weights,
        _as_f64_1d(knots_u),
        _as_f64_1d(knots_v),
        int(degree_u),
        int(degree_v),
    )


def eval_surface_grid(
    us: Tensor,
    vs: Tensor,
    ctrlpts: Tensor,
    knots_u: npt.ArrayLike,
    knots_v: npt.ArrayLike,
    degree_u: int,
    degree_v: int,
    weights: Tensor | None = None,
) -> Tensor:
    """Evaluate a NURBS surface on a differentiable tensor grid ``us x vs`` (Tier 2).

    Uses reverse M2 sum-factorization in ``rtgeomdl.surface_eval_grid_vjp`` for
    efficient backpropagation with respect to ``us``, ``vs``, ``ctrlpts``, and
    optional ``weights``.

    Parameters
    ----------
    us : torch.Tensor, shape (Mu,)
        U-direction grid coordinates.
    vs : torch.Tensor, shape (Mv,)
        V-direction grid coordinates.
    ctrlpts : torch.Tensor, shape (nu, nv, dim)
        Surface control net.
    knots_u : array_like of float
        U-direction knot vector (treated as fixed).
    knots_v : array_like of float
        V-direction knot vector (treated as fixed).
    degree_u : int
        Polynomial degree along U.
    degree_v : int
        Polynomial degree along V.
    weights : torch.Tensor, shape (nu, nv), optional
        Strictly positive rational weights.

    Returns
    -------
    torch.Tensor, shape (Mu, Mv, dim)
        Evaluated surface grid :math:`S(u_i, v_j)`.
    """
    return _EvalSurfaceGridFn.apply(
        us,
        vs,
        ctrlpts,
        weights,
        _as_f64_1d(knots_u),
        _as_f64_1d(knots_v),
        int(degree_u),
        int(degree_v),
    )


def project_curve_distance(
    targets: Tensor,
    ctrlpts: Tensor,
    knots: npt.ArrayLike,
    degree: int,
    weights: Tensor | None = None,
    *,
    squared: bool = False,
    init_u: npt.ArrayLike | None = None,
    point_tol: float | None = None,
    cosine_tol: float = 1e-12,
    max_iter: int = 64,
) -> Tensor:
    """Compute differentiable closest-point distances from ``targets`` to a curve (Tier 2).

    Backpropagates via the Envelope / Danskin theorem without solving an IFT
    linear system. When ``squared=False`` and :math:`d \\le 10^{-14} \\cdot \\text{scale}`,
    returns the Clarke zero subgradient (``0.0``) for guaranteed zero-``NaN`` safety.

    Parameters
    ----------
    targets : torch.Tensor, shape (N, dim)
        Query points to project onto the curve.
    ctrlpts : torch.Tensor, shape (n_ctrl, dim)
        Curve control points.
    knots : array_like of float
        Non-decreasing knot vector (treated as fixed).
    degree : int
        Curve degree :math:`p \\ge 1`.
    weights : torch.Tensor, shape (n_ctrl,), optional
        Strictly positive rational weights.
    squared : bool, default=False
        If ``True``, return squared Euclidean distances :math:`d^2` (smooth at :math:`d = 0`).
    init_u : array_like of float, shape (N,), optional
        Optional initial parameter guesses for Newton projection.
    point_tol : float, optional
        Convergence tolerance in spatial units (``None`` uses scale-relative default).
    cosine_tol : float, default=1e-12
        Orthogonality cosine tolerance for Newton stopping.
    max_iter : int, default=64
        Maximum safeguarded Newton iterations.

    Returns
    -------
    torch.Tensor, shape (N,)
        Closest Euclidean (or squared) distances to the curve.
    """
    init_np = _as_f64_1d(init_u) if init_u is not None else None
    p_tol = None if point_tol is None else float(point_tol)
    return _ProjectCurveDistanceFn.apply(
        targets,
        ctrlpts,
        weights,
        _as_f64_1d(knots),
        int(degree),
        bool(squared),
        init_np,
        p_tol,
        float(cosine_tol),
        int(max_iter),
    )


def project_surface_distance(
    targets: Tensor,
    ctrlpts: Tensor,
    knots_u: npt.ArrayLike,
    knots_v: npt.ArrayLike,
    degree_u: int,
    degree_v: int,
    weights: Tensor | None = None,
    *,
    squared: bool = False,
    point_tol: float | None = None,
    cosine_tol: float = 1e-12,
    max_iter: int = 64,
) -> Tensor:
    """Compute differentiable closest-point distances from ``targets`` to a surface (Tier 2).

    Backpropagates via the Envelope / Danskin theorem with Clarke zero subgradient
    handling at :math:`d \\le 10^{-14} \\cdot \\text{scale}` when ``squared=False``.

    Parameters
    ----------
    targets : torch.Tensor, shape (N, dim)
        Query points to project onto the surface.
    ctrlpts : torch.Tensor, shape (nu, nv, dim)
        Surface control net.
    knots_u : array_like of float
        U-direction knot vector (treated as fixed).
    knots_v : array_like of float
        V-direction knot vector (treated as fixed).
    degree_u : int
        Polynomial degree along U.
    degree_v : int
        Polynomial degree along V.
    weights : torch.Tensor, shape (nu, nv), optional
        Strictly positive rational weights.
    squared : bool, default=False
        If ``True``, return squared Euclidean distances :math:`d^2`.
    point_tol : float, optional
        Spatial convergence tolerance (``None`` uses scale-relative default).
    cosine_tol : float, default=1e-12
        Orthogonality cosine tolerance.
    max_iter : int, default=64
        Maximum safeguarded Newton iterations.

    Returns
    -------
    torch.Tensor, shape (N,)
        Closest Euclidean (or squared) distances to the surface.
    """
    p_tol = None if point_tol is None else float(point_tol)
    return _ProjectSurfaceDistanceFn.apply(
        targets,
        ctrlpts,
        weights,
        _as_f64_1d(knots_u),
        _as_f64_1d(knots_v),
        int(degree_u),
        int(degree_v),
        bool(squared),
        p_tol,
        float(cosine_tol),
        int(max_iter),
    )


def project_curve(
    targets: Tensor,
    ctrlpts: Tensor,
    knots: npt.ArrayLike,
    degree: int,
    weights: Tensor | None = None,
    *,
    squared_dist: bool = False,
    init_u: npt.ArrayLike | None = None,
    point_tol: float | None = None,
    cosine_tol: float = 1e-12,
    max_iter: int = 64,
) -> tuple[Tensor, Tensor, Tensor]:
    """Project ``targets`` onto a NURBS curve with full KKT-IFT gradients (Tier 2).

    Differentiates optimal parameters ``u_star``, foot points ``C(u_star)``, and
    distances jointly via the 4-state KKT Implicit Function Theorem, clamping
    sensitivities at active boundaries, interior :math:`C^0` kinks, and focal-point
    singularities for zero-``NaN`` optimization.

    Parameters
    ----------
    targets : torch.Tensor, shape (N, dim)
        Query points.
    ctrlpts : torch.Tensor, shape (n_ctrl, dim)
        Curve control points.
    knots : array_like of float
        Non-decreasing knot vector (treated as fixed).
    degree : int
        Curve degree :math:`p \\ge 1`.
    weights : torch.Tensor, shape (n_ctrl,), optional
        Strictly positive rational weights.
    squared_dist : bool, default=False
        If ``True``, the third returned tensor contains squared distances.
    init_u : array_like of float, shape (N,), optional
        Optional initial parameter guesses.
    point_tol : float, optional
        Spatial convergence tolerance (``None`` uses scale-relative default).
    cosine_tol : float, default=1e-12
        Orthogonality cosine tolerance.
    max_iter : int, default=64
        Maximum Newton iterations.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ``(u_star, foot_points, dists)`` with shapes ``(N,)``, ``(N, dim)``, and ``(N,)``.
    """
    init_np = _as_f64_1d(init_u) if init_u is not None else None
    p_tol = None if point_tol is None else float(point_tol)
    return _ProjectCurveFn.apply(
        targets,
        ctrlpts,
        weights,
        _as_f64_1d(knots),
        int(degree),
        bool(squared_dist),
        init_np,
        p_tol,
        float(cosine_tol),
        int(max_iter),
    )


def project_surface(
    targets: Tensor,
    ctrlpts: Tensor,
    knots_u: npt.ArrayLike,
    knots_v: npt.ArrayLike,
    degree_u: int,
    degree_v: int,
    weights: Tensor | None = None,
    *,
    squared_dist: bool = False,
    point_tol: float | None = None,
    cosine_tol: float = 1e-12,
    max_iter: int = 64,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Project ``targets`` onto a NURBS surface with full KKT-IFT gradients (Tier 2).

    Differentiates ``(u_star, v_star)``, foot points ``S(u_star, v_star)``, and
    distances via the 4-state surface KKT Implicit Function Theorem (interior,
    U/V boundary edges, corners, interior kinks, and focal-point singular masking).

    Parameters
    ----------
    targets : torch.Tensor, shape (N, dim)
        Query points.
    ctrlpts : torch.Tensor, shape (nu, nv, dim)
        Surface control net.
    knots_u : array_like of float
        U-direction knot vector (treated as fixed).
    knots_v : array_like of float
        V-direction knot vector (treated as fixed).
    degree_u : int
        Polynomial degree along U.
    degree_v : int
        Polynomial degree along V.
    weights : torch.Tensor, shape (nu, nv), optional
        Strictly positive rational weights.
    squared_dist : bool, default=False
        If ``True``, the fourth returned tensor contains squared distances.
    point_tol : float, optional
        Spatial convergence tolerance (``None`` uses scale-relative default).
    cosine_tol : float, default=1e-12
        Orthogonality cosine tolerance.
    max_iter : int, default=64
        Maximum Newton iterations.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ``(u_star, v_star, foot_points, dists)`` with shapes ``(N,)``, ``(N,)``,
        ``(N, dim)``, and ``(N,)``.
    """
    p_tol = None if point_tol is None else float(point_tol)
    return _ProjectSurfaceFn.apply(
        targets,
        ctrlpts,
        weights,
        _as_f64_1d(knots_u),
        _as_f64_1d(knots_v),
        int(degree_u),
        int(degree_v),
        bool(squared_dist),
        p_tol,
        float(cosine_tol),
        int(max_iter),
    )


def fit_curve_lsq_with_plan(points: Tensor, plan: CurveLsqDiffPlan) -> Tensor:
    """Solve a differentiable linear B-spline curve LSQ fit using a prebuilt plan (Tier 2).

    Reuses the banded LU / Cholesky / thin-QR factorization stored in ``plan``
    across both forward and backward passes.

    Parameters
    ----------
    points : torch.Tensor, shape (num_points, dim)
        Target data points to fit.
    plan : rtgeomdl.CurveLsqDiffPlan
        Pre-factorized differentiable LSQ plan matching ``points.shape[0]``.

    Returns
    -------
    torch.Tensor, shape (plan.num_ctrlpts, dim)
        Fitted control points differentiable with respect to ``points``.
    """
    return _FitCurveLsqPlanFn.apply(points, plan, None)


def fit_surface_lsq_with_plan(grid: Tensor, plan: SurfaceLsqDiffPlan) -> Tensor:
    """Solve a differentiable linear B-spline surface LSQ fit using a prebuilt plan (Tier 2).

    Reuses separable U and V factorizations stored in ``plan`` across forward
    and backward passes.

    Parameters
    ----------
    grid : torch.Tensor, shape (num_points_u, num_points_v, dim)
        Target 2D grid of data points.
    plan : rtgeomdl.SurfaceLsqDiffPlan
        Pre-factorized differentiable surface LSQ plan.

    Returns
    -------
    torch.Tensor, shape (plan.num_ctrlpts_u, plan.num_ctrlpts_v, dim)
        Fitted control net differentiable with respect to ``grid``.
    """
    return _FitSurfaceLsqPlanFn.apply(grid, plan, None)


def fit_curve_lsq(
    points: Tensor,
    degree: int,
    num_ctrlpts: int,
    *,
    method: str = "chord",
    params: npt.ArrayLike | None = None,
    knots: npt.ArrayLike | None = None,
    point_weights: npt.ArrayLike | None = None,
    pin_endpoints: bool = True,
    smoothing_lambda: float = 0.0,
) -> tuple[Tensor, np.ndarray, np.ndarray]:
    """Fit a differentiable linear B-spline curve to ``points`` (Tier 2).

    Builds a :class:`rtgeomdl.CurveLsqDiffPlan` on the fly and backpropagates
    exact sensitivities ``d(ctrlpts)/d(points)`` while treating ``knots`` and
    ``params`` as detached metadata.

    Parameters
    ----------
    points : torch.Tensor, shape (M, dim)
        Ordered sample points to fit.
    degree : int
        Target B-spline degree :math:`p \\ge 1`.
    num_ctrlpts : int
        Number of fitted control points (:math:`p < n \\le M`).
    method : {"chord", "centripetal", "uniform"}, default="chord"
        Parameterization strategy when ``params is None``.
    params : array_like of float, shape (M,), optional
        Custom data parameters.
    knots : array_like of float, optional
        Custom knot vector.
    point_weights : array_like of float, shape (M,), optional
        Optional positive per-point least-squares weights.
    pin_endpoints : bool, default=True
        If ``True``, pin ``P_0 = Q_0`` and ``P_{n-1} = Q_{M-1}`` with exact
        endpoint cross-coupling in the adjoint.
    smoothing_lambda : float, default=0.0
        Second-difference fairness regularization weight :math:`\\lambda \\ge 0`.

    Returns
    -------
    tuple[torch.Tensor, numpy.ndarray, numpy.ndarray]
        ``(ctrlpts, knots, params)`` where ``ctrlpts`` is a differentiable
        ``Tensor`` of shape ``(num_ctrlpts, dim)`` and ``knots`` / ``params``
        are detached ``float64`` NumPy arrays.
    """
    pts_np = _to_f64_numpy(points)
    pw_np = _as_f64_1d(point_weights) if point_weights is not None else None
    p_np = _as_f64_1d(params) if params is not None else None
    k_np = _as_f64_1d(knots) if knots is not None else None
    plan, curve = CurveLsqDiffPlan.from_points(
        pts_np,
        int(degree),
        int(num_ctrlpts),
        method=method,
        point_weights=pw_np,
        pin_endpoints=bool(pin_endpoints),
        smoothing_lambda=float(smoothing_lambda),
        custom_params=p_np,
        custom_knots=k_np,
    )
    ctrlpts = _FitCurveLsqPlanFn.apply(
        points, plan, np.ascontiguousarray(curve.ctrlpts, dtype=np.float64)
    )
    return ctrlpts, np.asarray(plan.knots, dtype=np.float64), np.asarray(plan.params, dtype=np.float64)


def fit_surface_lsq(
    grid: Tensor,
    degree_u: int,
    degree_v: int,
    num_ctrlpts_u: int,
    num_ctrlpts_v: int,
    *,
    method: str = "chord",
    params_u: npt.ArrayLike | None = None,
    params_v: npt.ArrayLike | None = None,
    knots_u: npt.ArrayLike | None = None,
    knots_v: npt.ArrayLike | None = None,
    pin_endpoints: bool = True,
    smoothing_lambda: float = 0.0,
) -> tuple[Tensor, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit a differentiable separable B-spline surface to a 2D point ``grid`` (Tier 2).

    Parameters
    ----------
    grid : torch.Tensor, shape (Mu, Mv, dim)
        Target 2D grid of sample points.
    degree_u : int
        Surface degree along U.
    degree_v : int
        Surface degree along V.
    num_ctrlpts_u : int
        Number of control points along U.
    num_ctrlpts_v : int
        Number of control points along V.
    method : {"chord", "centripetal", "uniform"}, default="chord"
        Grid parameterization method when ``params_u`` / ``params_v`` are omitted.
    params_u : array_like of float, optional
        Custom U parameters.
    params_v : array_like of float, optional
        Custom V parameters.
    knots_u : array_like of float, optional
        Custom U knot vector.
    knots_v : array_like of float, optional
        Custom V knot vector.
    pin_endpoints : bool, default=True
        If ``True``, pin boundary control curves exactly.
    smoothing_lambda : float, default=0.0
        Second-difference fairness regularization weight :math:`\\lambda \\ge 0`.

    Returns
    -------
    tuple[torch.Tensor, numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]
        ``(ctrlpts, knots_u, knots_v, params_u, params_v)`` where ``ctrlpts``
        has shape ``(num_ctrlpts_u, num_ctrlpts_v, dim)`` and knot/parameter
        outputs are detached ``float64`` NumPy arrays.
    """
    grid_np = _to_f64_numpy(grid)
    pu_np = _as_f64_1d(params_u) if params_u is not None else None
    pv_np = _as_f64_1d(params_v) if params_v is not None else None
    ku_np = _as_f64_1d(knots_u) if knots_u is not None else None
    kv_np = _as_f64_1d(knots_v) if knots_v is not None else None
    plan, surf = SurfaceLsqDiffPlan.from_grid(
        grid_np,
        int(degree_u),
        int(degree_v),
        int(num_ctrlpts_u),
        int(num_ctrlpts_v),
        method=method,
        pin_endpoints=bool(pin_endpoints),
        smoothing_lambda=float(smoothing_lambda),
        custom_params_u=pu_np,
        custom_params_v=pv_np,
        custom_knots_u=ku_np,
        custom_knots_v=kv_np,
    )
    ctrlpts = _FitSurfaceLsqPlanFn.apply(
        grid, plan, np.ascontiguousarray(surf.ctrlpts, dtype=np.float64)
    )
    return (
        ctrlpts,
        np.asarray(plan.knots_u, dtype=np.float64),
        np.asarray(plan.knots_v, dtype=np.float64),
        np.asarray(plan.params_u, dtype=np.float64),
        np.asarray(plan.params_v, dtype=np.float64),
    )


__all__ = [
    "NurbsCurveLayer",
    "NurbsSurfaceLayer",
    "basis_matrix_torch_csr",
    "eval_curve",
    "eval_curve_ders",
    "eval_surface",
    "eval_surface_grid",
    "fit_curve_lsq",
    "fit_curve_lsq_with_plan",
    "fit_surface_lsq",
    "fit_surface_lsq_with_plan",
    "project_curve",
    "project_curve_distance",
    "project_surface",
    "project_surface_distance",
]
