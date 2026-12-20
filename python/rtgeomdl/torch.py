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


class NurbsCurveLayer(nn.Module):
    col_indices: Tensor
    basis_vals: Tensor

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
        self._basis_vals_f64 = basis_np
        self.register_buffer(
            "col_indices",
            torch.from_numpy(col_idx_np).to(device=device),
        )
        self.register_buffer(
            "basis_vals",
            torch.from_numpy(basis_np).to(device=device, dtype=dtype),
        )

    def _apply(self, fn: Any, recurse: bool = True) -> NurbsCurveLayer:
        super()._apply(fn, recurse=recurse)
        if self.basis_vals.dtype == torch.float64:
            self.basis_vals.copy_(
                torch.from_numpy(self._basis_vals_f64).to(
                    device=self.basis_vals.device, dtype=torch.float64
                )
            )
        return self

    def forward(self, ctrlpts: Tensor, weights: Tensor | None = None) -> Tensor:
        if ctrlpts.shape[-2] != self.num_ctrlpts:
            raise ValueError(
                f"expected ctrlpts.shape[-2] == {self.num_ctrlpts}, got {ctrlpts.shape[-2]}"
            )
        _require_same_device(ctrlpts, ("weights", weights))
        work_dtype = _promote_dtypes(ctrlpts, weights)
        acc_dtype = _accum_dtype(work_dtype)
        need_f64_basis = acc_dtype == torch.float64 and self.basis_vals.dtype != torch.float64
        need_hi_deriv_basis = self.deriv_order > 0 and self.basis_vals.dtype in (
            torch.float16,
            torch.bfloat16,
        )
        if need_f64_basis or need_hi_deriv_basis:
            basis = (
                torch.from_numpy(self._basis_vals_f64)
                .to(dtype=acc_dtype)
                .to(device=ctrlpts.device)
            )
        else:
            basis = self.basis_vals.to(device=ctrlpts.device, dtype=acc_dtype)
        idx = self.col_indices.to(device=ctrlpts.device)

        if weights is None:
            ctrl_w = ctrlpts.to(dtype=acc_dtype)
            gathered = ctrl_w[..., idx, :]
            if self.deriv_order == 0:
                out = torch.einsum("mj,...mjd->...md", basis[:, 0, :], gathered)
            else:
                out = torch.einsum("mkj,...mjd->...mkd", basis, gathered)
            return out.to(dtype=work_dtype)

        if weights.shape[-1] != self.num_ctrlpts:
            raise ValueError(
                f"expected weights.shape[-1] == {self.num_ctrlpts}, got {weights.shape[-1]}"
            )
        ctrl_w = ctrlpts.to(dtype=acc_dtype)
        w_w = weights.to(dtype=acc_dtype)
        w_scale = w_w.detach().abs().amax(dim=-1, keepdim=True)
        w_scale = torch.where(w_scale > 0, w_scale, torch.ones_like(w_scale))
        w_norm = w_w / w_scale
        homog = ctrl_w * w_norm.unsqueeze(-1)
        gathered_a = homog[..., idx, :]
        gathered_w = w_norm[..., idx]

        if self.deriv_order == 0:
            a0 = torch.einsum("mj,...mjd->...md", basis[:, 0, :], gathered_a)
            w0 = torch.einsum("mj,...mj->...m", basis[:, 0, :], gathered_w)
            return (a0 / w0.unsqueeze(-1)).to(dtype=work_dtype)

        ad = torch.einsum("mkj,...mjd->...mkd", basis, gathered_a)
        wd = torch.einsum("mkj,...mj->...mk", basis, gathered_w)
        inv_w0 = 1.0 / wd[..., 0].unsqueeze(-1)
        derivs: list[Tensor] = [ad[..., 0, :] * inv_w0]
        for k in range(1, self.deriv_order + 1):
            acc = ad[..., k, :]
            for i in range(1, k + 1):
                coeff = float(math.comb(k, i))
                acc = acc - coeff * wd[..., i].unsqueeze(-1) * derivs[k - i]
            derivs.append(acc * inv_w0)
        return torch.stack(derivs, dim=-2).to(dtype=work_dtype)


class NurbsSurfaceLayer(nn.Module):
    u_indices: Tensor
    u_vals: Tensor
    v_indices: Tensor
    v_vals: Tensor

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
        self.grid = bool(grid)
        self._u_vals_f64 = np.ascontiguousarray(u_vals_np[:, 0, :], dtype=np.float64)
        self._v_vals_f64 = np.ascontiguousarray(v_vals_np[:, 0, :], dtype=np.float64)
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

    def _apply(self, fn: Any, recurse: bool = True) -> NurbsSurfaceLayer:
        super()._apply(fn, recurse=recurse)
        if self.u_vals.dtype == torch.float64:
            self.u_vals.copy_(
                torch.from_numpy(self._u_vals_f64).to(
                    device=self.u_vals.device, dtype=torch.float64
                )
            )
        if self.v_vals.dtype == torch.float64:
            self.v_vals.copy_(
                torch.from_numpy(self._v_vals_f64).to(
                    device=self.v_vals.device, dtype=torch.float64
                )
            )
        return self

    def _contract_tensor(self, field: Tensor) -> Tensor:
        u_idx = self.u_indices.to(device=field.device)
        v_idx = self.v_indices.to(device=field.device)
        if field.dtype == torch.float64 and self.u_vals.dtype != torch.float64:
            u_val = torch.from_numpy(self._u_vals_f64).to(device=field.device, dtype=field.dtype)
            v_val = torch.from_numpy(self._v_vals_f64).to(device=field.device, dtype=field.dtype)
        else:
            u_val = self.u_vals.to(device=field.device, dtype=field.dtype)
            v_val = self.v_vals.to(device=field.device, dtype=field.dtype)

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
        if ctrlpts.shape[-3] != self.num_ctrlpts_u or ctrlpts.shape[-2] != self.num_ctrlpts_v:
            raise ValueError(
                f"expected ctrlpts.shape[-3:-1] == ({self.num_ctrlpts_u}, {self.num_ctrlpts_v}), "
                f"got ({ctrlpts.shape[-3]}, {ctrlpts.shape[-2]})"
            )
        _require_same_device(ctrlpts, ("weights", weights))
        work_dtype = _promote_dtypes(ctrlpts, weights)
        acc_dtype = _accum_dtype(work_dtype)
        if weights is None:
            return self._contract_tensor(ctrlpts.to(dtype=acc_dtype)).to(dtype=work_dtype)

        if weights.shape[-2] != self.num_ctrlpts_u or weights.shape[-1] != self.num_ctrlpts_v:
            raise ValueError(
                f"expected weights.shape[-2:] == ({self.num_ctrlpts_u}, {self.num_ctrlpts_v}), "
                f"got ({weights.shape[-2]}, {weights.shape[-1]})"
            )
        ctrl_w = ctrlpts.to(dtype=acc_dtype)
        w_w = weights.to(dtype=acc_dtype)
        w_scale = w_w.detach().abs().amax(dim=(-2, -1), keepdim=True)
        w_scale = torch.where(w_scale > 0, w_scale, torch.ones_like(w_scale))
        w_exp = (w_w / w_scale).unsqueeze(-1)
        homog = torch.cat([ctrl_w * w_exp, w_exp], dim=-1)
        out_h = self._contract_tensor(homog)
        return (out_h[..., :-1] / out_h[..., -1:]).to(dtype=work_dtype)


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
        u_np = _to_f64_numpy(u)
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
        u_np = _to_f64_numpy(u)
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
        u_np = _to_f64_numpy(u)
        v_np = _to_f64_numpy(v)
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
        u_np = _to_f64_numpy(us)
        v_np = _to_f64_numpy(vs)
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
    return _EvalCurveFn.apply(u, ctrlpts, weights, _as_f64_1d(knots), int(degree))


def eval_curve_ders(
    u: Tensor,
    ctrlpts: Tensor,
    knots: npt.ArrayLike,
    degree: int,
    order: int = 1,
    weights: Tensor | None = None,
) -> Tensor:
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
    return _FitCurveLsqPlanFn.apply(points, plan, None)


def fit_surface_lsq_with_plan(grid: Tensor, plan: SurfaceLsqDiffPlan) -> Tensor:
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
