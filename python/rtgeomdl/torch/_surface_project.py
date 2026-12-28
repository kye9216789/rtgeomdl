from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import math
import threading
from typing import Any

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from . import _triton_surface_project as _fused
from ._common import _is_mps_deterministic, _to_f64_numpy
from ._dynamic_basis import _LocalBasis
from ._dynamic_surface import _product as _separable_product
from ._layer_policy import _is_compiling

_MAX_TOTAL_TARGETS = 262_144
_MAX_GRID_SAMPLES = 2_048
_MAX_GRID_CACHE = 32
_DIST_CHUNK_PAIRS = 262_144
_MAX_DENSE_GRAD_ROWS = 262_144
_SOLVE_CHUNK_LANES = 65_536
_MAX_TRIAL_PATCH_ELEMENTS = 36 * 1024**2 // 4
_TOP_K = 4
_MAX_LINE_SEARCH = 16
_F32_CONTACT = 1e-6
_F32_POINT_TOL = 1e-5


@dataclass(frozen=True)
class _GridCache:
    u_grid: Tensor
    v_grid: Tensor
    basis_u: Tensor
    basis_v: Tensor
    u_axis: _AxisBasis
    v_axis: _AxisBasis
    creator: int

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        for tensor in (self.u_grid, self.v_grid, self.basis_u, self.basis_v):
            tensor.record_stream(stream)
        for axis in (self.u_axis, self.v_axis):
            plan = axis.f64_plan
            if plan is not None:
                plan._knots.record_stream(stream)
                plan._offsets.record_stream(stream)
            else:
                assert axis.f32_knots is not None and axis.f32_offsets is not None
                axis.f32_knots.record_stream(stream)
                axis.f32_offsets.record_stream(stream)


_GRID_CACHE_LOCK = threading.Lock()
_GridKey = tuple[bytes, bytes, int, int, int, torch.device, torch.dtype]
_GRID_CACHE: OrderedDict[_GridKey, _GridCache] = OrderedDict()
_CAPTURED_GRIDS: dict[_GridKey, _GridCache] = {}


def _is_stream_capturing(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def clear_surface_projection_cache() -> None:
    """Release all warmed and captured surface projection grids on all devices.

    Stop concurrent projections, destroy every CUDA graph using these grids
    and synchronize outstanding work on each affected device before calling.
    Live graphs retain raw pointers that cannot be detected here. Warm up
    again before capturing a new graph.
    """
    with _GRID_CACHE_LOCK:
        devices = {key[-2] for cache in (_GRID_CACHE, _CAPTURED_GRIDS) for key in cache}
        if any(_is_stream_capturing(device) for device in devices):
            raise RuntimeError("Cannot clear surface projection cache during CUDA graph capture")
        _CAPTURED_GRIDS.clear()
        _GRID_CACHE.clear()
        _prepare_f32_basis_cached.cache_clear()


def _check_device_ok(ok: Tensor, device: torch.device) -> bool:
    if _is_stream_capturing(device):
        return True
    return bool(ok)


@dataclass(frozen=True)
class _AxisBasis:
    degree: int
    n_ctrl: int
    host_knots: np.ndarray
    u_min: float
    u_max: float
    dom_width: float
    f64_plan: _LocalBasis | None
    f32_knots: Tensor | None
    f32_stop: int
    f32_offsets: Tensor | None

    def eval_orders(self, x: Tensor, max_order: int) -> tuple[Tensor, tuple[Tensor, ...]]:
        if self.f64_plan is not None:
            cols, b0 = self.f64_plan.trusted(x, 0)
            rows = [b0]
            for order in range(1, max_order + 1):
                rows.append(self.f64_plan.trusted(x, order)[1])
            return cols, tuple(rows)
        assert self.f32_knots is not None and self.f32_offsets is not None
        return _eval_basis_f32_orders(
            self.f32_knots, self.degree, self.f32_stop, self.f32_offsets, x, max_order
        )

    def dense_0(self, x: Tensor) -> Tensor:
        cols, (b0,) = self.eval_orders(x, 0)
        return b0.new_zeros((x.numel(), self.n_ctrl)).scatter_(1, cols, b0)


def _eval_basis_f32_single(
    knots: Tensor, p: int, local: Tensor, x: Tensor, order: int
) -> Tensor:
    q = p - order
    if q < 0:
        return x.new_zeros((x.shape[0], p + 1))
    zero = torch.zeros_like(x)
    values = torch.ones_like(x)
    for j in range(1, p + 1):
        lo = local[:, p + 1 - j : p + 1]
        hi = local[:, p + 1 : p + 1 + j]
        width = hi - lo
        if j <= q:
            left = values * ((hi - x) / width)
            right = values * ((x - lo) / width)
            values = torch.cat((left, zero), 1) + torch.cat((zero, right), 1)
        else:
            flux = values / width
            values = (torch.cat((zero, flux), 1) - torch.cat((flux, zero), 1)) * j
    return values


def _eval_basis_f32_orders(
    knots: Tensor,
    p: int,
    stop: int,
    offsets: Tensor,
    x: Tensor,
    max_order: int,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    xc = x.contiguous()
    first = torch.searchsorted(knots[p + 1 : stop], xc, right=True)
    window = first[:, None] + offsets
    cols = window[:, : p + 1]
    local = knots.index_select(0, window.flatten()).view(xc.numel(), 2 * p + 1)
    xcol = xc[:, None]
    rows = tuple(
        _eval_basis_f32_single(knots, p, local, xcol, order)
        for order in range(max_order + 1)
    )
    return cols, rows


def _build_f32_basis(raw: bytes, degree: int, device: torch.device) -> _AxisBasis:
    knots = np.frombuffer(raw, dtype=np.float64)
    n_ctrl = knots.size - degree - 1
    u_min, u_max = float(knots[degree]), float(knots[n_ctrl])
    stop = int(np.searchsorted(knots, u_max, side="left"))
    with torch.inference_mode(False):
        k_t = torch.from_numpy(knots.astype(np.float32, copy=True)).to(device)
        offsets = torch.arange(2 * degree + 1, device=device, dtype=torch.int64)
    return _AxisBasis(
        degree=degree,
        n_ctrl=n_ctrl,
        host_knots=knots.copy(),
        u_min=u_min,
        u_max=u_max,
        dom_width=u_max - u_min,
        f64_plan=None,
        f32_knots=k_t,
        f32_stop=stop,
        f32_offsets=offsets,
    )


@lru_cache(maxsize=16)
def _prepare_f32_basis_cached(
    raw: bytes, degree: int, device: torch.device
) -> _AxisBasis:
    return _build_f32_basis(raw, degree, device)


def _prepare_f32_basis(
    raw: bytes, degree: int, device: torch.device
) -> _AxisBasis:
    if _is_compiling():
        return _build_f32_basis(raw, degree, device)
    return _prepare_f32_basis_cached(raw, degree, device)


def _knots_smooth_and_bounded(
    knots: np.ndarray, degree: int, n_ctrl: int, work_dtype: torch.dtype
) -> bool:
    if n_ctrl <= degree or knots.size != n_ctrl + degree + 1:
        return False
    if not np.isfinite(knots).all():
        return False
    with np.errstate(over="ignore"):
        widths = np.diff(knots)
    if (widths < 0).any():
        return False
    u_min, u_max = float(knots[degree]), float(knots[n_ctrl])
    if not (math.isfinite(u_min) and math.isfinite(u_max) and u_max > u_min):
        return False
    if (knots[degree + 1 :] == knots[: -degree - 1]).any():
        return False
    if n_ctrl > degree + 1:
        interior = knots[degree + 1 : n_ctrl]
        if interior.size >= degree and degree >= 1:
            if (interior[degree - 1 :] == interior[: interior.size - degree + 1]).any():
                return False
    pos_widths = widths[widths > 0]
    if work_dtype == torch.float64:
        if pos_widths.size and (pos_widths < 2.0**-64).any():
            return False
        if np.abs(knots).max() > 2.0**64:
            return False
    else:
        if pos_widths.size and (pos_widths < 1e-4).any():
            return False
        if np.abs(knots).max() > 1e5:
            return False
    return True


def _prepare_axis_basis(
    knots_np: np.ndarray,
    degree: int,
    device: torch.device,
    work_dtype: torch.dtype,
) -> _AxisBasis | None:
    n_ctrl = knots_np.size - degree - 1
    if not _knots_smooth_and_bounded(knots_np, degree, n_ctrl, work_dtype):
        return None
    if work_dtype == torch.float64:
        plan = _LocalBasis(knots_np, degree, device)
        u_min = float(plan._host[degree])
        u_max = float(plan._host[n_ctrl])
        return _AxisBasis(
            degree=degree,
            n_ctrl=n_ctrl,
            host_knots=plan._host,
            u_min=u_min,
            u_max=u_max,
            dom_width=u_max - u_min,
            f64_plan=plan,
            f32_knots=None,
            f32_stop=0,
            f32_offsets=None,
        )
    return _prepare_f32_basis(knots_np.tobytes(), degree, device)


def _interval_samples(knots: np.ndarray, degree: int, n_ctrl: int, sp: int) -> np.ndarray:
    samples: list[float] = []
    last_b: float | None = None
    for i in range(degree, n_ctrl):
        a = float(knots[i])
        b = float(knots[i + 1])
        if b > a:
            step = (b - a) / float(sp)
            for k in range(sp):
                samples.append(a + float(k) * step)
            last_b = b
    if last_b is not None:
        samples.append(last_b)
    return np.asarray(samples, dtype=np.float64)


def _count_spans(knots: np.ndarray, degree: int, n_ctrl: int) -> int:
    return int(np.count_nonzero(knots[degree + 1 : n_ctrl + 1] > knots[degree:n_ctrl]))


def _choose_grid_samples(
    ku_np: np.ndarray,
    kv_np: np.ndarray,
    pu: int,
    pv: int,
    nu: int,
    nv: int,
    max_grid_samples: int = _MAX_GRID_SAMPLES,
) -> tuple[np.ndarray, np.ndarray] | None:
    spans_u = _count_spans(ku_np, pu, nu)
    spans_v = _count_spans(kv_np, pv, nv)
    if spans_u == 0 or spans_v == 0:
        return None
    sp_u = max(pu + 2, 4)
    sp_v = max(pv + 2, 4)
    while (spans_u * sp_u + 1) * (spans_v * sp_v + 1) > max_grid_samples:
        if sp_u >= sp_v and sp_u > 2:
            sp_u -= 1
        elif sp_v > 2:
            sp_v -= 1
        else:
            return None
    return (
        _interval_samples(ku_np, pu, nu, sp_u),
        _interval_samples(kv_np, pv, nv, sp_v),
    )


def _build_grid_cache(
    ku_np: np.ndarray,
    kv_np: np.ndarray,
    degree_u: int,
    degree_v: int,
    nu: int,
    nv: int,
    max_grid_samples: int,
    device: torch.device,
    work_dtype: torch.dtype,
    creator: int,
) -> _GridCache | None:
    u_axis = _prepare_axis_basis(ku_np, degree_u, device, work_dtype)
    v_axis = (u_axis if degree_u == degree_v and np.array_equal(ku_np, kv_np)
              else _prepare_axis_basis(kv_np, degree_v, device, work_dtype))
    if u_axis is None or v_axis is None:
        return None
    grid_pair = _choose_grid_samples(ku_np, kv_np, degree_u, degree_v, nu, nv, max_grid_samples)
    if grid_pair is None:
        return None
    u_grid_np, v_grid_np = grid_pair
    with torch.inference_mode(False):
        u_grid = torch.from_numpy(u_grid_np).to(device=device, dtype=work_dtype)
        v_grid = torch.from_numpy(v_grid_np).to(device=device, dtype=work_dtype)
        basis_u = u_axis.dense_0(u_grid)
        basis_v = v_axis.dense_0(v_grid)
    return _GridCache(u_grid, v_grid, basis_u, basis_v, u_axis, v_axis, creator)


def _prepare_grid_cache(
    ku_np: np.ndarray,
    kv_np: np.ndarray,
    degree_u: int,
    degree_v: int,
    nu: int,
    nv: int,
    device: torch.device,
    work_dtype: torch.dtype,
    capturing: bool,
    max_grid_samples: int = _MAX_GRID_SAMPLES,
) -> _GridCache | None:
    args = ku_np, kv_np, degree_u, degree_v, nu, nv, max_grid_samples, device, work_dtype
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    creator = stream.cuda_stream if stream is not None else 0
    if _is_compiling() and not capturing:
        return _build_grid_cache(*args, creator)
    key = (ku_np.tobytes(), kv_np.tobytes(), degree_u, degree_v, max_grid_samples, device, work_dtype)
    with _GRID_CACHE_LOCK:
        cached = _CAPTURED_GRIDS.get(key)
        if cached is not None:
            return cached
        cached = _GRID_CACHE.get(key)
        if capturing and stream is not None:
            if cached is None:
                raise RuntimeError(
                    "project_surface requires warmup with these knots and degrees on this "
                    "device before CUDA Graph capture"
                )
            _CAPTURED_GRIDS[key] = _GRID_CACHE.pop(key)
            return cached
        if cached is not None:
            _GRID_CACHE.move_to_end(key)
    if cached is not None:
        if stream is not None and cached.creator != creator:
            cached.record_stream(stream)
        return cached
    built = _build_grid_cache(*args, creator)
    if built is None:
        return None
    if stream is not None:
        ready = torch.cuda.Event()
        ready.record(stream)
        ready.synchronize()
    with _GRID_CACHE_LOCK:
        if key not in _CAPTURED_GRIDS and key not in _GRID_CACHE:
            _GRID_CACHE[key] = built
            if len(_GRID_CACHE) > _MAX_GRID_CACHE:
                _GRID_CACHE.popitem(last=False)
    return built


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum(-1)


def _eval_grid_points(
    basis_u: Tensor,
    basis_v: Tensor,
    p_b: Tensor,
    w_b: Tensor | None,
) -> Tensor:
    if w_b is None:
        return _separable_product(basis_u, basis_v, p_b)
    scale = w_b.amax((-2, -1), keepdim=True)
    w_s = (w_b / scale).unsqueeze(-1)
    origin = p_b.amin((-3, -2), keepdim=True).clamp_min(0) + p_b.amax(
        (-3, -2), keepdim=True
    ).clamp_max(0)
    centered = p_b - origin
    weighted, channel = torch.broadcast_tensors(centered * w_s, w_s)
    homog = torch.cat((weighted, channel[..., :1]), -1)
    val = _separable_product(basis_u, basis_v, homog)
    return origin + val[..., :-1] / val[..., -1:]


def _select_candidates(
    x_flat: Tensor,
    grid_pts: Tensor,
    u_grid: Tensor,
    v_grid: Tensor,
    shared_geom: bool,
    top_k: int,
) -> tuple[Tensor, Tensor]:
    b_size, m, dim = x_flat.shape
    mu = u_grid.numel()
    mv = v_grid.numel()
    grid_len = mu * mv
    grid_flat = grid_pts.reshape(grid_pts.shape[0], grid_len, dim)
    chunk_m = max(1, _DIST_CHUNK_PAIRS // max(1, b_size * grid_len))
    inf = torch.full((), float("inf"), device=x_flat.device, dtype=x_flat.dtype)
    idx_chunks: list[Tensor] = []
    for start in range(0, m, chunk_m):
        end = min(start + chunk_m, m)
        xc = x_flat[:, start:end, :]
        diff = xc.unsqueeze(2) - grid_flat.unsqueeze(1)
        d2 = (diff * diff).sum(-1)
        d2_2d = d2.view(b_size, end - start, mu, mv)
        padded = F.pad(d2_2d, (1, 1, 1, 1), value=float("inf"))
        is_min = torch.ones_like(d2_2d, dtype=torch.bool)
        for du in (0, 1, 2):
            for dv in (0, 1, 2):
                if du == 1 and dv == 1:
                    continue
                is_min = is_min & (d2_2d <= padded[:, :, du : du + mu, dv : dv + mv])
        is_min_flat = is_min.view(b_size, end - start, grid_len)
        min_d2 = torch.where(is_min_flat, d2, inf)
        non_min_d2 = torch.where(is_min_flat, inf, d2)
        loc_vals, loc_idx = torch.topk(min_d2, k=top_k, dim=-1, largest=False)
        _, other_idx = torch.topk(non_min_d2, k=top_k, dim=-1, largest=False)
        chosen = torch.where(torch.isfinite(loc_vals), loc_idx, other_idx)
        idx_chunks.append(chosen)
    flat_idx = torch.cat(idx_chunks, dim=1)
    u_init = u_grid.index_select(0, (flat_idx // mv).reshape(-1)).view(b_size, m, top_k)
    v_init = v_grid.index_select(0, (flat_idx % mv).reshape(-1)).view(b_size, m, top_k)
    return u_init, v_init


def _order_zero_point(bu: Tensor, bv: Tensor, field: Tensor) -> Tensor:
    along_v = torch.matmul(bv[:, None, None, :], field).squeeze(2)
    return torch.matmul(bu[:, None, :], along_v).squeeze(1)


def _eval_patch_ders(
    u: Tensor,
    v: Tensor,
    u_axis: _AxisBasis,
    v_axis: _AxisBasis,
    p_flat: Tensor,
    w_flat: Tensor | None,
    batch_ids: Tensor,
    shared_geom: bool,
    max_order: int,
) -> tuple[
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    tuple[Tensor, ...],
    tuple[Tensor, ...],
    Tensor,
    Tensor,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
]:
    cols_u, bu = u_axis.eval_orders(u, max_order)
    cols_v, bv = v_axis.eval_orders(v, max_order)
    nu = u_axis.n_ctrl
    nv = v_axis.n_ctrl
    pu1 = u_axis.degree + 1
    pv1 = v_axis.degree + 1
    n_samples = u.numel()
    dim = p_flat.shape[-1]

    local_ids = cols_u.unsqueeze(-1) * nv + cols_v.unsqueeze(-2)
    if shared_geom:
        gather_ids = local_ids.reshape(-1)
    else:
        gather_ids = (batch_ids[:, None, None] * (nu * nv) + local_ids).reshape(-1)

    p_local = p_flat.index_select(0, gather_ids).view(n_samples, pu1, pv1, dim)
    origin = p_local[:, :1, :1, :]
    delta = p_local - origin

    b_u = torch.stack(bu, dim=1)
    b_v = torch.stack(bv, dim=1)
    n_ord = max_order + 1

    if w_flat is None:
        tv = torch.matmul(b_v.unsqueeze(1), delta).view(n_samples, pu1, n_ord * dim)
        tu = torch.matmul(b_u, tv).view(n_samples, n_ord, n_ord, dim)
        s0 = _order_zero_point(bu[0], bv[0], delta) if max_order == 1 else tu[:, 0, 0]
        s_pt = s0 + origin.squeeze(1).squeeze(1)
        su = tu[:, 1, 0] if max_order >= 1 else s0.new_zeros((n_samples, dim))
        sv = tu[:, 0, 1] if max_order >= 1 else s0.new_zeros((n_samples, dim))
        suu = tu[:, 2, 0] if max_order >= 2 else s0.new_zeros((n_samples, dim))
        suv = tu[:, 1, 1] if max_order >= 2 else s0.new_zeros((n_samples, dim))
        svv = tu[:, 0, 2] if max_order >= 2 else s0.new_zeros((n_samples, dim))
        return (
            s_pt,
            s0,
            su,
            sv,
            suu,
            suv,
            svv,
            gather_ids,
            bu,
            bv,
            delta,
            p_local,
            None,
            None,
            None,
            None,
        )

    w_raw = w_flat.index_select(0, gather_ids).view(n_samples, pu1, pv1)
    w_scale = w_raw.amax((-2, -1), keepdim=True)
    w_s = (w_raw / w_scale).unsqueeze(-1)
    homog = torch.cat((delta * w_s, w_s), dim=-1)
    c_dim = dim + 1
    tv = torch.matmul(b_v.unsqueeze(1), homog).view(n_samples, pu1, n_ord * c_dim)
    tu = torch.matmul(b_u, tv).view(n_samples, n_ord, n_ord, c_dim)
    value = _order_zero_point(bu[0], bv[0], homog) if max_order == 1 else tu[:, 0, 0]
    w0 = value[:, dim:]
    s0 = value[:, :dim] / w0
    s_pt = s0 + origin.squeeze(1).squeeze(1)
    if max_order >= 1:
        wu = tu[:, 1, 0, dim:]
        wv = tu[:, 0, 1, dim:]
        rho_u = wu / w0
        rho_v = wv / w0
        su = tu[:, 1, 0, :dim] / w0 - rho_u * s0
        sv = tu[:, 0, 1, :dim] / w0 - rho_v * s0
    else:
        rho_u = None
        rho_v = None
        su = s0.new_zeros((n_samples, dim))
        sv = s0.new_zeros((n_samples, dim))
    if max_order >= 2:
        wuu = tu[:, 2, 0, dim:]
        wuv = tu[:, 1, 1, dim:]
        wvv = tu[:, 0, 2, dim:]
        suu = tu[:, 2, 0, :dim] / w0 - 2.0 * rho_u * su - (wuu / w0) * s0
        suv = tu[:, 1, 1, :dim] / w0 - rho_u * sv - rho_v * su - (wuv / w0) * s0
        svv = tu[:, 0, 2, :dim] / w0 - 2.0 * rho_v * sv - (wvv / w0) * s0
    else:
        suu = s0.new_zeros((n_samples, dim))
        suv = s0.new_zeros((n_samples, dim))
        svv = s0.new_zeros((n_samples, dim))
    return (
        s_pt,
        s0,
        su,
        sv,
        suu,
        suv,
        svv,
        gather_ids,
        bu,
        bv,
        delta,
        p_local,
        w_raw,
        w0 * w_scale.squeeze(-1),
        rho_u,
        rho_v,
    )


def _eval_patch_point(
    u: Tensor,
    v: Tensor,
    u_axis: _AxisBasis,
    v_axis: _AxisBasis,
    p_flat: Tensor,
    w_flat: Tensor | None,
    batch_ids: Tensor,
    shared_geom: bool,
) -> Tensor:
    return _eval_patch_ders(
        u, v, u_axis, v_axis, p_flat, w_flat, batch_ids, shared_geom, 0
    )[0]


def _surface_metrics(
    x: Tensor,
    s_pt: Tensor,
    su: Tensor,
    sv: Tensor,
    suu: Tensor,
    suv: Tensor,
    svv: Tensor,
    scale_u: Tensor,
    scale_v: Tensor,
    du_dom: float,
    dv_dom: float,
    deg_tol: float,
    eps: float,
) -> tuple[
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
]:
    r = s_pt - x
    dist = torch.linalg.vector_norm(r, dim=-1)
    su_norm = torch.linalg.vector_norm(su, dim=-1)
    sv_norm = torch.linalg.vector_norm(sv, dim=-1)
    safe_d = dist.clamp_min(eps)
    safe_su = su_norm.clamp_min(eps)
    safe_sv = sv_norm.clamp_min(eps)
    u_r = r / safe_d.unsqueeze(-1)
    u_su = su / safe_su.unsqueeze(-1)
    u_sv = sv / safe_sv.unsqueeze(-1)
    su_deg = su_norm * du_dom <= deg_tol * scale_u.clamp_min(eps)
    sv_deg = sv_norm * dv_dom <= deg_tol * scale_v.clamp_min(eps)
    zero_d = dist == 0
    cos_u = torch.where(zero_d | su_deg, torch.zeros_like(dist), _dot(u_r, u_su))
    cos_v = torch.where(zero_d | sv_deg, torch.zeros_like(dist), _dot(u_r, u_sv))
    g_uv = torch.where(su_deg | sv_deg, torch.zeros_like(dist), _dot(u_su, u_sv))
    k_uu = torch.where(
        zero_d | su_deg,
        torch.zeros_like(dist),
        _dot(u_r, suu) * (dist / (safe_su * safe_su)),
    )
    k_vv = torch.where(
        zero_d | sv_deg,
        torch.zeros_like(dist),
        _dot(u_r, svv) * (dist / (safe_sv * safe_sv)),
    )
    k_uv = torch.where(
        zero_d | su_deg | sv_deg,
        torch.zeros_like(dist),
        _dot(u_r, suv) * (dist / (safe_su * safe_sv)),
    )
    return dist, su_norm, sv_norm, su_deg, sv_deg, cos_u, cos_v, g_uv, k_uu, k_uv, k_vv, r, u_r, u_su


def _is_kkt_stationary(
    dist: Tensor,
    cos_u: Tensor,
    cos_v: Tensor,
    u: Tensor,
    v: Tensor,
    u_min: float,
    u_max: float,
    v_min: float,
    v_max: float,
    su_deg: Tensor,
    sv_deg: Tensor,
    eff_point_tol: Tensor,
    eff_cos_tol: float,
) -> Tensor:
    u_orth = su_deg | (cos_u.abs() <= eff_cos_tol)
    v_orth = sv_deg | (cos_v.abs() <= eff_cos_tol)
    u_ok = u_orth | ((u <= u_min) & (cos_u >= 0.0)) | ((u >= u_max) & (cos_u <= 0.0))
    v_ok = v_orth | ((v <= v_min) & (cos_v >= 0.0)) | ((v >= v_max) & (cos_v <= 0.0))
    return (dist <= eff_point_tol) | (u_ok & v_ok)


def _solve_2x2(
    a00: Tensor,
    a01: Tensor,
    a11: Tensor,
    b0: Tensor,
    b1: Tensor,
    rel_tol: float,
) -> tuple[Tensor, Tensor, Tensor]:
    det = a00 * a11 - a01 * a01
    scale = (a00 * a00 + a01 * a01).maximum(a01 * a01 + a11 * a11).clamp_min(1.0)
    ok = torch.isfinite(det) & (a00 > 0.0) & (a11 > 0.0) & (det > rel_tol * scale)
    safe_det = torch.where(ok, det, torch.ones_like(det))
    x0 = (a11 * b0 - a01 * b1) / safe_det
    x1 = (-a01 * b0 + a00 * b1) / safe_det
    ok = ok & torch.isfinite(x0) & torch.isfinite(x1)
    return ok, x0, x1


def _newton_direction(
    u: Tensor,
    v: Tensor,
    u_min: float,
    u_max: float,
    v_min: float,
    v_max: float,
    dist: Tensor,
    su_norm: Tensor,
    sv_norm: Tensor,
    su_deg: Tensor,
    sv_deg: Tensor,
    cos_u: Tensor,
    cos_v: Tensor,
    g_uv: Tensor,
    k_uu: Tensor,
    k_uv: Tensor,
    k_vv: Tensor,
    du_dom: float,
    dv_dom: float,
    eps: float,
    reg_tol: float,
) -> tuple[Tensor, Tensor]:
    out_u = ((u <= u_min) & (cos_u > 0.0)) | ((u >= u_max) & (cos_u < 0.0)) | su_deg
    out_v = ((v <= v_min) & (cos_v > 0.0)) | ((v >= v_max) & (cos_v < 0.0)) | sv_deg
    j00 = 1.0 + k_uu
    j01 = g_uv + k_uv
    j11 = 1.0 + k_vv

    zero = torch.zeros_like(dist)
    one = torch.ones_like(dist)

    ok_n, xn, yn = _solve_2x2(j00, j01, j11, -cos_u, -cos_v, reg_tol)
    ok_n = ok_n & (cos_u * xn + cos_v * yn < 0.0)

    ok_gn, xgn, ygn = _solve_2x2(one, g_uv, one, -cos_u, -cos_v, 1e-12 if reg_tol < 1e-10 else reg_tol)
    ok_gn = ok_gn & (cos_u * xgn + cos_v * ygn < 0.0)

    damped = one + 1e-6
    ok_dgn, xdgn, ydgn = _solve_2x2(damped, g_uv, damped, -cos_u, -cos_v, reg_tol)
    ok_dgn = ok_dgn & (cos_u * xdgn + cos_v * ydgn < 0.0)

    xt = torch.where(ok_n, xn, torch.where(ok_gn, xgn, torch.where(ok_dgn, xdgn, -cos_u)))
    yt = torch.where(ok_n, yn, torch.where(ok_gn, ygn, torch.where(ok_dgn, ydgn, -cos_v)))

    j00_1d = torch.where(j00 > reg_tol, j00, one)
    j11_1d = torch.where(j11 > reg_tol, j11, one)
    xt_1d = -cos_u / j00_1d
    yt_1d = -cos_v / j11_1d

    xt = torch.where(out_u, zero, torch.where(out_v, xt_1d, xt))
    yt = torch.where(out_v, zero, torch.where(out_u, yt_1d, yt))

    safe_su = su_norm.clamp_min(eps)
    safe_sv = sv_norm.clamp_min(eps)
    du = torch.where(su_deg, zero, xt * (dist / safe_su))
    dv = torch.where(sv_deg, zero, yt * (dist / safe_sv))
    du = torch.where(torch.isfinite(du), du, zero)
    dv = torch.where(torch.isfinite(dv), dv, zero)

    cap_u = du.abs() / max(0.5 * du_dom, eps)
    cap_v = dv.abs() / max(0.5 * dv_dom, eps)
    cap = cap_u.maximum(cap_v).clamp_min(1.0)
    return du / cap, dv / cap


def _solve_uv_chunk(
    x: Tensor,
    u_init: Tensor,
    v_init: Tensor,
    u_axis: _AxisBasis,
    v_axis: _AxisBasis,
    p_flat: Tensor,
    w_flat: Tensor | None,
    batch_ids: Tensor,
    shared_geom: bool,
    scale_u: Tensor,
    scale_v: Tensor,
    geom_scale: Tensor,
    eff_point_tol: Tensor,
    eff_cos_tol: float,
    max_iter: int,
    deg_tol: float,
    reg_tol: float,
    flat_mul: float,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    u_min, u_max, du_dom = u_axis.u_min, u_axis.u_max, u_axis.dom_width
    v_min, v_max, dv_dom = v_axis.u_min, v_axis.u_max, v_axis.dom_width
    u = u_init.clamp(u_min, u_max)
    v = v_init.clamp(v_min, v_max)
    target_scale = geom_scale.maximum(torch.linalg.vector_norm(x, dim=-1))
    machine_dist = flat_mul * target_scale
    step_tol = 1e-12 if x.dtype == torch.float64 else 1e-6
    ls_floor = 1e-15 if x.dtype == torch.float64 else 1e-7
    max_ls = _MAX_LINE_SEARCH if x.dtype == torch.float64 else 12

    def _eval_full(u_cur: Tensor, v_cur: Tensor):
        res = _eval_patch_ders(
            u_cur, v_cur, u_axis, v_axis, p_flat, w_flat, batch_ids, shared_geom, 2
        )
        return _surface_metrics(
            x,
            res[0],
            res[2],
            res[3],
            res[4],
            res[5],
            res[6],
            scale_u,
            scale_v,
            du_dom,
            dv_dom,
            deg_tol,
            eps,
        )

    dist, su_n, sv_n, su_d, sv_d, cos_u, cos_v, g_uv, k_uu, k_uv, k_vv, _, _, _ = _eval_full(u, v)
    converged = _is_kkt_stationary(
        dist, cos_u, cos_v, u, v, u_min, u_max, v_min, v_max, su_d, sv_d, eff_point_tol, eff_cos_tol
    )

    # Only eager CPU can poll without synchronizing an accelerator.
    poll = x.device.type == "cpu" and not _is_compiling() and not _is_stream_capturing(x.device)
    done = torch.ones_like(converged) if poll else None
    trial_batches = []
    if x.device.type == "mps" and x.dtype == torch.float32:
        patch_size = (u_axis.degree + 1) * (v_axis.degree + 1) * x.shape[-1]
        width = _MAX_TRIAL_PATCH_ELEMENTS // max(1, patch_size * x.shape[0])
        if width > 1:
            trials = torch.arange(max_ls - 1, device=x.device, dtype=torch.int32)
            alphas = (1 << (trials + 1)).to(x.dtype).reciprocal()
            for start in range(0, max_ls - 1, width):
                alpha_batch = alphas[start:start + width]
                ids = batch_ids if shared_geom else batch_ids.repeat_interleave(alpha_batch.numel())
                trial_batches.append((alpha_batch, trials[:alpha_batch.numel()], ids))
    for iteration in range(max_iter):
        if done is not None and iteration % 8 == 0 and torch.equal(converged, done):
            break
        du, dv = _newton_direction(
            u,
            v,
            u_min,
            u_max,
            v_min,
            v_max,
            dist,
            su_n,
            sv_n,
            su_d,
            sv_d,
            cos_u,
            cos_v,
            g_uv,
            k_uu,
            k_uv,
            k_vv,
            du_dom,
            dv_dom,
            eps,
            reg_tol,
        )
        du = torch.where(converged, torch.zeros_like(du), du)
        dv = torch.where(converged, torch.zeros_like(dv), dv)
        flat_tol = flat_mul * dist.maximum(target_scale)
        accepted = converged.clone()
        next_u = u
        next_v = v
        full_u = (u + du).clamp(u_min, u_max)
        full_v = (v + dv).clamp(v_min, v_max)
        (
            f_dist,
            _,
            _,
            f_su_d,
            f_sv_d,
            f_cos_u,
            f_cos_v,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
        ) = _eval_full(full_u, full_v)
        f_kkt = _is_kkt_stationary(
            f_dist,
            f_cos_u,
            f_cos_v,
            full_u,
            full_v,
            u_min,
            u_max,
            v_min,
            v_max,
            f_su_d,
            f_sv_d,
            eff_point_tol,
            eff_cos_tol,
        )
        cur_cos_u = torch.where(
            ((u <= u_min) & (cos_u >= 0.0)) | ((u >= u_max) & (cos_u <= 0.0)),
            torch.zeros_like(cos_u),
            cos_u,
        )
        cur_cos_v = torch.where(
            ((v <= v_min) & (cos_v >= 0.0)) | ((v >= v_max) & (cos_v <= 0.0)),
            torch.zeros_like(cos_v),
            cos_v,
        )
        new_cos_u = torch.where(
            ((full_u <= u_min) & (f_cos_u >= 0.0)) | ((full_u >= u_max) & (f_cos_u <= 0.0)),
            torch.zeros_like(f_cos_u),
            f_cos_u,
        )
        new_cos_v = torch.where(
            ((full_v <= v_min) & (f_cos_v >= 0.0)) | ((full_v >= v_max) & (f_cos_v <= 0.0)),
            torch.zeros_like(f_cos_v),
            f_cos_v,
        )
        full_better = (~accepted) & (
            (f_dist < dist)
            | (
                (f_dist <= dist + flat_tol)
                & (
                    f_kkt
                    | (torch.hypot(new_cos_u, new_cos_v) < torch.hypot(cur_cos_u, cur_cos_v))
                )
            )
        )
        next_u = torch.where(full_better, full_u, next_u)
        next_v = torch.where(full_better, full_v, next_v)
        accepted = accepted | full_better
        for steps, ranks, ids in trial_batches:
            count = steps.numel()
            cu = (u[:, None] + steps * du[:, None]).clamp(u_min, u_max)
            cv = (v[:, None] + steps * dv[:, None]).clamp(v_min, v_max)
            points = _eval_patch_point(
                cu.flatten(), cv.flatten(), u_axis, v_axis, p_flat, w_flat, ids, shared_geom
            ).view(x.shape[0], count, -1)
            improves = torch.linalg.vector_norm(points - x[:, None], dim=-1) < dist[:, None]
            first = torch.where(improves, ranks, count).amin(-1)
            take = (~accepted) & (first < count)
            index = first.clamp_max(count - 1).long()[:, None]
            next_u = torch.where(take, cu.gather(1, index).flatten(), next_u)
            next_v = torch.where(take, cv.gather(1, index).flatten(), next_v)
            accepted = accepted | take
        if not trial_batches:
            alpha = 0.5
            for trial in range(max_ls - 1):
                if done is not None and trial % 8 == 0 and torch.equal(accepted, done):
                    break
                cand_u = (u + alpha * du).clamp(u_min, u_max)
                cand_v = (v + alpha * dv).clamp(v_min, v_max)
                cand_pt = _eval_patch_point(
                    cand_u, cand_v, u_axis, v_axis, p_flat, w_flat, batch_ids, shared_geom
                )
                cand_d = torch.linalg.vector_norm(cand_pt - x, dim=-1)
                better = (~accepted) & (cand_d < dist)
                next_u = torch.where(better, cand_u, next_u)
                next_v = torch.where(better, cand_v, next_v)
                accepted = accepted | better
                alpha *= 0.5
                if alpha < ls_floor:
                    break
        step_u = (next_u - u).abs()
        step_v = (next_v - v).abs()
        step_spatial = step_u * su_n + step_v * sv_n
        norm_step = torch.hypot(step_u / du_dom, step_v / dv_dom)
        u = next_u
        v = next_v
        (
            dist,
            su_n,
            sv_n,
            su_d,
            sv_d,
            cos_u,
            cos_v,
            g_uv,
            k_uu,
            k_uv,
            k_vv,
            _,
            _,
            _,
        ) = _eval_full(u, v)
        kkt = _is_kkt_stationary(
            dist,
            cos_u,
            cos_v,
            u,
            v,
            u_min,
            u_max,
            v_min,
            v_max,
            su_d,
            sv_d,
            eff_point_tol,
            eff_cos_tol,
        )
        stalled = (~accepted) & (dist <= machine_dist + flat_tol)
        small_step = accepted & (step_spatial <= eff_point_tol) & (norm_step <= step_tol)
        converged = converged | kkt | stalled | small_step
    return u, v, dist, converged


def _pick_best_candidate(
    u: Tensor, v: Tensor, dist: Tensor, converged: Tensor, num_targets: int, top_k: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    u_k = u.view(num_targets, top_k)
    v_k = v.view(num_targets, top_k)
    d_k = dist.view(num_targets, top_k)
    c_k = converged.view(num_targets, top_k)
    penalty = torch.where(c_k, torch.zeros_like(d_k), torch.full_like(d_k, float("inf")))
    score = torch.where(torch.isfinite(d_k), d_k + penalty, torch.full_like(d_k, float("inf")))
    best_idx = score.argmin(dim=-1, keepdim=True)
    best_u = u_k.gather(1, best_idx).squeeze(1)
    best_v = v_k.gather(1, best_idx).squeeze(1)
    best_d = d_k.gather(1, best_idx).squeeze(1)
    best_c = c_k.gather(1, best_idx).squeeze(1)
    return best_u, best_v, best_d, best_c


def _surface_scales(p_b: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    lo = p_b.amin((-3, -2))
    hi = p_b.amax((-3, -2))
    geom_scale = torch.linalg.vector_norm(hi - lo, dim=-1)
    scale_u = torch.linalg.vector_norm(p_b[:, 1:, :, :] - p_b[:, :-1, :, :], dim=-1).amax((-2, -1))
    scale_v = torch.linalg.vector_norm(p_b[:, :, 1:, :] - p_b[:, :, :-1, :], dim=-1).amax((-2, -1))
    return geom_scale, scale_u, scale_v


def _is_periodic_surface(p_b: Tensor, geom_scale: Tensor, tol: float) -> Tensor:
    u_seam = torch.linalg.vector_norm(p_b[:, 0, :, :] - p_b[:, -1, :, :], dim=-1).amax(-1)
    v_seam = torch.linalg.vector_norm(p_b[:, :, 0, :] - p_b[:, :, -1, :], dim=-1).amax(-1)
    thresh = tol * geom_scale
    return ((u_seam <= thresh) | (v_seam <= thresh)).any()


def _projection_batch_ids(
    batch_size: int, targets_per_batch: int, shared_geom: bool, device: torch.device
) -> Tensor:
    if shared_geom:
        return torch.zeros(batch_size * targets_per_batch, device=device, dtype=torch.int64)
    return torch.arange(batch_size, device=device, dtype=torch.int64).repeat_interleave(targets_per_batch)


def try_project_surface(
    ctx: Any,
    targets: Tensor,
    ctrlpts: Tensor,
    weights: Tensor | None,
    knots_u_np: np.ndarray,
    knots_v_np: np.ndarray,
    degree_u: int,
    degree_v: int,
    point_tol: float | None,
    cosine_tol: float,
    max_iter: int,
    batch: tuple[int, ...],
    shared_geom: bool,
    squared: bool,
    out_dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor, Tensor] | None:
    if not (1 <= degree_u <= 8 and 1 <= degree_v <= 8):
        return None
    if ctrlpts.ndim < 3 or ctrlpts.shape[-1] < 1:
        return None
    nu, nv, dim = ctrlpts.shape[-3], ctrlpts.shape[-2], ctrlpts.shape[-1]
    if knots_u_np.size != nu + degree_u + 1 or knots_v_np.size != nv + degree_v + 1:
        return None
    if point_tol is not None and (not math.isfinite(point_tol) or point_tol < 0.0):
        return None
    if not math.isfinite(cosine_tol) or cosine_tol < 0.0 or max_iter < 1:
        return None
    supported = (torch.float32, torch.float64)
    for t in (targets, ctrlpts, weights):
        if t is not None and (t.dtype not in supported or t.layout != torch.strided):
            return None
    m = targets.shape[-2]
    b_size = math.prod(batch) if batch else 1
    total = b_size * m
    if total <= 0 or total > _MAX_TOTAL_TARGETS:
        return None

    device = targets.device
    work_dtype = torch.float32 if device.type == "mps" else torch.float64
    capture = _is_stream_capturing(device)
    grid_cache = _prepare_grid_cache(
        knots_u_np, knots_v_np, degree_u, degree_v, nu, nv, device, work_dtype, capture
    )
    if grid_cache is None:
        return None
    u_axis, v_axis = grid_cache.u_axis, grid_cache.v_axis

    x_snap = targets.to(dtype=work_dtype, copy=True)
    p_snap = ctrlpts.to(dtype=work_dtype, copy=True)
    w_snap = None if weights is None else weights.to(dtype=work_dtype, copy=True)

    g_b = 1 if shared_geom else b_size
    x_flat = x_snap.expand(*batch, m, dim).reshape(b_size, m, dim)
    p_b = (
        p_snap.reshape(1, nu, nv, dim)
        if shared_geom
        else p_snap.expand(*batch, nu, nv, dim).reshape(b_size, nu, nv, dim)
    )
    w_b = (
        None
        if w_snap is None
        else (
            w_snap.reshape(1, nu, nv)
            if shared_geom
            else w_snap.expand(*batch, nu, nv).reshape(b_size, nu, nv)
        )
    )

    if work_dtype == torch.float64:
        coord_lim = 2.0**32
        w_lo, w_hi = 2.0**-32, 2.0**32
        eps = 1e-300
        deg_tol = 1e-13
        reg_tol = 1e-14
        flat_mul = 64.0 * float(np.finfo(np.float64).eps)
        eff_cos_tol = float(cosine_tol)
        default_pt_mul = 1e-12
        contact_mul = 1e-12
        periodic_tol = 1e-12
    else:
        coord_lim = 1e6
        w_lo, w_hi = 1e-4, 1e4
        eps = 1e-30
        deg_tol = 1e-6
        reg_tol = 1e-6
        flat_mul = 64.0 * float(np.finfo(np.float32).eps)
        eff_cos_tol = max(float(cosine_tol), 1e-5)
        default_pt_mul = _F32_POINT_TOL
        contact_mul = _F32_CONTACT
        periodic_tol = 1e-6

    fused = _fused.supported(device, degree_u, degree_v, dim)
    geom_scale, scale_u, scale_v = _surface_scales(p_b)
    if not capture:
        finite_ok = torch.isfinite(x_snap).all() & torch.isfinite(p_snap).all()
        range_ok = (x_snap.abs() <= coord_lim).all() & (p_snap.abs() <= coord_lim).all()
        if w_snap is not None:
            finite_ok = finite_ok & torch.isfinite(w_snap).all()
            range_ok = range_ok & ((w_snap >= w_lo) & (w_snap <= w_hi)).all()
        periodic = _is_periodic_surface(p_b, geom_scale, periodic_tol)
        pre_ok = finite_ok & range_ok & (~periodic) & (geom_scale > 0.0).all()

    u_grid = grid_cache.u_grid
    v_grid = grid_cache.v_grid

    safe_p_b = torch.where(torch.isfinite(p_b), p_b, torch.zeros_like(p_b))
    safe_x_flat = torch.where(torch.isfinite(x_flat), x_flat, torch.zeros_like(x_flat))
    safe_w_b = (
        None
        if w_b is None
        else torch.where(torch.isfinite(w_b) & (w_b > 0), w_b, torch.ones_like(w_b))
    )
    grid_pts = _eval_grid_points(grid_cache.basis_u, grid_cache.basis_v, safe_p_b, safe_w_b)
    top_k = min(_TOP_K, u_grid.numel() * v_grid.numel())
    if fused:
        best_batch_ids = None
        best_u, best_v, best_d, best_c, best_pts = _fused.project(
            safe_x_flat, safe_p_b, safe_w_b, u_axis, v_axis, grid_cache, grid_pts,
            (geom_scale, scale_u, scale_v), shared_geom, point_tol, eff_cos_tol, max_iter,
        )
    else:
        u_init, v_init = _select_candidates(safe_x_flat, grid_pts, u_grid, v_grid, shared_geom, top_k)

        p_flat = safe_p_b.reshape(g_b * nu * nv, dim)
        w_flat = None if safe_w_b is None else safe_w_b.reshape(g_b * nu * nv)
        all_batch_ids = _projection_batch_ids(b_size, m * top_k, shared_geom, device)
        x_k = safe_x_flat.reshape(total, dim).repeat_interleave(top_k, dim=0)
        u_k = u_init.reshape(total * top_k)
        v_k = v_init.reshape(total * top_k)

        g_scale_k = (
            geom_scale.repeat_interleave(m * top_k)
            if not shared_geom
            else geom_scale.expand(total * top_k)
        )
        su_scale_k = (
            scale_u.repeat_interleave(m * top_k)
            if not shared_geom
            else scale_u.expand(total * top_k)
        )
        sv_scale_k = (
            scale_v.repeat_interleave(m * top_k)
            if not shared_geom
            else scale_v.expand(total * top_k)
        )
        if point_tol is None:
            eff_pt_tol_k = (default_pt_mul * g_scale_k).clamp_min(eps)
        else:
            eff_pt_tol_k = torch.full_like(g_scale_k, float(point_tol))

        chunk_lanes = max(top_k, (_SOLVE_CHUNK_LANES // top_k) * top_k)
        u_parts: list[Tensor] = []
        v_parts: list[Tensor] = []
        d_parts: list[Tensor] = []
        c_parts: list[Tensor] = []
        for start in range(0, total * top_k, chunk_lanes):
            end = min(start + chunk_lanes, total * top_k)
            uc, vc, dc, cc = _solve_uv_chunk(
                x_k[start:end],
                u_k[start:end],
                v_k[start:end],
                u_axis,
                v_axis,
                p_flat,
                w_flat,
                all_batch_ids[start:end],
                shared_geom,
                su_scale_k[start:end],
                sv_scale_k[start:end],
                g_scale_k[start:end],
                eff_pt_tol_k[start:end],
                eff_cos_tol,
                max_iter,
                deg_tol,
                reg_tol,
                flat_mul,
                eps,
            )
            u_parts.append(uc)
            v_parts.append(vc)
            d_parts.append(dc)
            c_parts.append(cc)

        best_u, best_v, best_d, best_c = _pick_best_candidate(
            torch.cat(u_parts),
            torch.cat(v_parts),
            torch.cat(d_parts),
            torch.cat(c_parts),
            total,
            top_k,
        )
        best_batch_ids = _projection_batch_ids(b_size, m, shared_geom, device)
        best_pts = _eval_patch_point(
            best_u, best_v, u_axis, v_axis, p_flat, w_flat, best_batch_ids, shared_geom
        )
    if capture:
        # Graph replay cannot raise or fall back. Preserve the original input
        # validity even though the solve used sanitized geometry and targets.
        geom_ok = torch.isfinite(p_b).all(dim=(-3, -2, -1))
        if w_b is not None:
            geom_ok = geom_ok & (torch.isfinite(w_b) & (w_b > 0)).all(dim=(-2, -1))
        inputs_ok = torch.isfinite(x_flat).all(dim=-1) & geom_ok[:, None]
        valid = (
            inputs_ok.reshape(total) & best_c & torch.isfinite(best_u)
            & torch.isfinite(best_v) & torch.isfinite(best_pts).all(dim=-1)
            & torch.isfinite(best_d)
        )
        # Save the failure in the distance, keeping the original UVs for
        # basis indexing in the pullback.
        best_d = best_d.masked_fill(~valid, float("nan"))
    else:
        best_g_scale = (
            geom_scale.repeat_interleave(m) if not shared_geom else geom_scale.expand(total)
        )
        contact_ok = (
            torch.ones_like(pre_ok)
            if squared
            else (best_d > contact_mul * best_g_scale).all()
        )
        ok = (
            pre_ok
            & best_c.all()
            & torch.isfinite(best_u).all()
            & torch.isfinite(best_v).all()
            & torch.isfinite(best_pts).all()
            & torch.isfinite(best_d).all()
            & contact_ok
        )
        if not _check_device_ok(ok, device):
            return None

    out_shape = (*batch, m)
    out_pt_shape = (*batch, m, dim)
    ctx.fused_surface = fused
    ctx.surface_project_state = True
    ctx.u_axis = u_axis
    ctx.v_axis = v_axis
    ctx.batch = batch
    ctx.shared_geom = shared_geom
    ctx.squared = squared
    ctx.work_dtype = work_dtype
    ctx.ku_np = knots_u_np.copy()
    ctx.kv_np = knots_v_np.copy()
    ctx.pu = degree_u
    ctx.pv = degree_v
    ctx.specs = [None if z is None else z.dtype for z in (targets, ctrlpts, weights)]
    ctx.save_for_backward(
        x_snap,
        p_snap,
        w_snap,
        best_u.clone(),
        best_v.clone(),
        best_d.clone(),
        best_batch_ids,
        geom_scale if work_dtype == torch.float32 and dim == 3 and not squared else None,
    )
    ctx.set_materialize_grads(False)
    if capture:
        best_u = best_u.masked_fill(~valid, float("nan"))
        best_v = best_v.masked_fill(~valid, float("nan"))
        best_pts = best_pts.masked_fill(~valid[:, None], float("nan"))
    d_out = best_d.square() if squared else best_d
    return (
        best_u.view(out_shape).to(out_dtype),
        best_v.view(out_shape).to(out_dtype),
        best_pts.view(out_pt_shape).to(out_dtype),
        d_out.view(out_shape).to(out_dtype),
    )


def _prepare_surface_diagnostics(
    ctx: Any, x_snap: Tensor, p_snap: Tensor, w_snap: Tensor | None, u: Tensor, v: Tensor
) -> None:
    out_shape = (*ctx.batch, x_snap.shape[-2])
    ctx.t_np = _to_f64_numpy(x_snap)
    ctx.p_np = _to_f64_numpy(p_snap)
    ctx.w_np = None if w_snap is None else _to_f64_numpy(w_snap)
    ctx.pu_np = _to_f64_numpy(u.view(out_shape))
    ctx.pv_np = _to_f64_numpy(v.view(out_shape))
    ctx.surfs = None
    ctx.t_spec = (x_snap.device, ctx.specs[0])
    ctx.p_spec = (x_snap.device, ctx.specs[1])
    ctx.w_spec = None if w_snap is None else (x_snap.device, ctx.specs[2])
    ctx.squared_dist = ctx.squared


def _hessian_multipliers(
    u: Tensor,
    v: Tensor,
    u_axis: _AxisBasis,
    v_axis: _AxisBasis,
    r: Tensor,
    dist: Tensor,
    su: Tensor,
    sv: Tensor,
    suu: Tensor,
    suv: Tensor,
    svv: Tensor,
    bar_u: Tensor,
    bar_v: Tensor,
    work_dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor]:
    eps = 1e-300 if work_dtype == torch.float64 else 1e-30
    kkt_tol = 1e-10 if work_dtype == torch.float64 else 1e-5
    sing_tol = 1e-12 if work_dtype == torch.float64 else 1e-6
    dom_eps_u = 16.0 * (np.finfo(np.float64).eps if work_dtype == torch.float64 else np.finfo(np.float32).eps) * max(
        1.0, abs(u_axis.u_min), abs(u_axis.u_max), u_axis.dom_width
    )
    dom_eps_v = 16.0 * (np.finfo(np.float64).eps if work_dtype == torch.float64 else np.finfo(np.float32).eps) * max(
        1.0, abs(v_axis.u_min), abs(v_axis.u_max), v_axis.dom_width
    )
    su_norm = torch.linalg.vector_norm(su, dim=-1)
    sv_norm = torch.linalg.vector_norm(sv, dim=-1)
    safe_d = dist.clamp_min(eps)
    safe_su = su_norm.clamp_min(eps)
    safe_sv = sv_norm.clamp_min(eps)
    cos_u = torch.where((dist == 0) | (su_norm == 0), torch.zeros_like(dist), _dot(su, r) / (safe_su * safe_d))
    cos_v = torch.where((dist == 0) | (sv_norm == 0), torch.zeros_like(dist), _dot(sv, r) / (safe_sv * safe_d))

    cu = ((u <= u_axis.u_min + dom_eps_u) & (cos_u > kkt_tol)) | (
        (u >= u_axis.u_max - dom_eps_u) & (cos_u < -kkt_tol)
    )
    cv = ((v <= v_axis.u_min + dom_eps_v) & (cos_v > kkt_tol)) | (
        (v >= v_axis.u_max - dom_eps_v) & (cos_v < -kkt_tol)
    )

    h00 = _dot(su, su) + _dot(r, suu)
    h01 = _dot(su, sv) + _dot(r, suv)
    h11 = _dot(sv, sv) + _dot(r, svv)
    s_h00 = _dot(su, su) + dist * torch.linalg.vector_norm(suu, dim=-1)
    s_h11 = _dot(sv, sv) + dist * torch.linalg.vector_norm(svv, dim=-1)

    d0 = su_norm.maximum((dist * torch.linalg.vector_norm(suu, dim=-1)).sqrt())
    d1 = sv_norm.maximum((dist * torch.linalg.vector_norm(svv, dim=-1)).sqrt())
    safe_d0 = d0.clamp_min(eps)
    safe_d1 = d1.clamp_min(eps)
    th00 = h00 / (safe_d0 * safe_d0)
    th11 = h11 / (safe_d1 * safe_d1)
    th01 = h01 / (safe_d0 * safe_d1)
    ts00 = s_h00 / (safe_d0 * safe_d0)
    ts11 = s_h11 / (safe_d1 * safe_d1)

    zero = torch.zeros_like(dist)
    active_u = (~cu) & cv
    active_v = cu & (~cv)
    active_both = (~cu) & (~cv)

    sing_u = (d0 == 0) | (ts00 == 0) | (~torch.isfinite(th00)) | (th00 <= sing_tol * ts00)
    sing_v = (d1 == 0) | (ts11 == 0) | (~torch.isfinite(th11)) | (th11 <= sing_tol * ts11)
    ok_2x2, lu_2n, lv_2n = _solve_2x2(
        th00, th01, th11, -bar_u / safe_d0, -bar_v / safe_d1, sing_tol
    )
    sing_2x2 = sing_u | sing_v | (~ok_2x2)

    lam_u_1d = torch.where(sing_u, zero, -bar_u / torch.where(sing_u, torch.ones_like(h00), h00))
    lam_v_1d = torch.where(sing_v, zero, -bar_v / torch.where(sing_v, torch.ones_like(h11), h11))
    lam_u_2d = torch.where(sing_2x2, zero, lu_2n / safe_d0)
    lam_v_2d = torch.where(sing_2x2, zero, lv_2n / safe_d1)

    lam_u = torch.where(active_both, lam_u_2d, torch.where(active_u, lam_u_1d, zero))
    lam_v = torch.where(active_both, lam_v_2d, torch.where(active_v, lam_v_1d, zero))
    singular = (active_u & sing_u) | (active_v & sing_v) | (active_both & sing_2x2)
    return lam_u, lam_v, singular


def _accumulate_patch_grad(
    ids: Tensor, local: Tensor, geometries: int, controls: int
) -> Tensor:
    acc = local.new_zeros((geometries * controls, *local.shape[2:]))
    if not _is_mps_deterministic(local.device):
        return acc.index_add_(0, ids, local.flatten(0, 1))
    if not local.numel():
        return acc
    queries = local.shape[0] // geometries
    width = local.shape[1]
    values = local.reshape(geometries, queries, width, -1)
    indices = ids.reshape(geometries, queries, width, 1).remainder(controls)
    out = acc.view(geometries, controls, -1)
    chunk = max(1, _MAX_DENSE_GRAD_ROWS // (geometries * controls))
    for start in range(0, queries, chunk):
        rows = values[:, start : start + chunk]
        cols = indices[:, start : start + chunk].expand_as(rows)
        dense = local.new_zeros((geometries, rows.size(1), controls, rows.size(3)))
        dense.scatter_(2, cols, rows)
        out.add_(dense.sum(dim=1))
    return acc


def _interior_parameter(x: Tensor, axis: _AxisBasis) -> Tensor:
    margin = 16 * torch.finfo(x.dtype).eps * max(
        1.0, abs(axis.u_min), abs(axis.u_max), axis.dom_width
    )
    return (x > axis.u_min + margin) & (x < axis.u_max - margin)


def _near_contact_direction(
    direction: Tensor,
    targets: Tensor,
    r: Tensor,
    dist: Tensor,
    scale: Tensor,
    u: Tensor,
    v: Tensor,
    u_axis: _AxisBasis,
    v_axis: _AxisBasis,
    su: Tensor,
    sv: Tensor,
) -> Tensor:
    interior = _interior_parameter(u, u_axis) & _interior_parameter(v, v_axis)
    near = (dist > _F32_CONTACT * scale) & (dist <= _F32_POINT_TOL * scale)
    tu = su * u_axis.dom_width
    tv = sv * v_axis.dom_width
    tangent_size = _dot(tu, tu) + _dot(tv, tv)
    cross = torch.linalg.cross(tu, tv)
    area = torch.linalg.vector_norm(cross, dim=-1)
    min_area_ratio = 1e-3
    regular = (
        torch.isfinite(area)
        & (area > min_area_ratio * tangent_size)
        & (area > (min_area_ratio * scale).square())
    )
    normal = torch.where(regular[:, None], cross, 0.0) / torch.where(regular, area, 1.0)[:, None]
    signed = _dot(r, normal)
    roundoff = 2 * torch.finfo(r.dtype).eps * scale
    tangent = r - signed[:, None] * normal
    coordinate_error = 2 * torch.finfo(r.dtype).eps * targets.abs().amax(dim=-1)
    reliable = (signed.abs() > coordinate_error) & ((signed.abs() - dist).abs() <= roundoff)
    aligned = torch.linalg.vector_norm(tangent, dim=-1) <= roundoff
    use_normal = near & interior & regular & reliable & aligned
    return torch.where(use_normal[:, None], signed.sign()[:, None] * normal, direction)


def surface_project_pull(
    ctx: Any,
    grad_u: Tensor | None,
    grad_v: Tensor | None,
    grad_points: Tensor | None,
    grad_dist: Tensor | None,
    *,
    distance_only: bool = False,
) -> tuple[Tensor | None, ...] | None:
    x_snap, p_snap, w_snap, u, v, dist, batch_ids, geom_scale = ctx.saved_tensors
    u_axis: _AxisBasis = ctx.u_axis
    v_axis: _AxisBasis = ctx.v_axis
    work_dtype: torch.dtype = ctx.work_dtype
    batch: tuple[int, ...] = ctx.batch
    shared_geom: bool = ctx.shared_geom
    m = x_snap.shape[-2]
    b_size = math.prod(batch) if batch else 1
    total = b_size * m
    nu, nv, dim = p_snap.shape[-3], p_snap.shape[-2], p_snap.shape[-1]
    g_b = 1 if shared_geom else b_size

    p_flat = (
        p_snap.reshape(g_b * nu * nv, dim)
        if shared_geom
        else p_snap.expand(*batch, nu, nv, dim).reshape(g_b * nu * nv, dim)
    )
    w_flat = (
        None
        if w_snap is None
        else (
            w_snap.reshape(g_b * nu * nv)
            if shared_geom
            else w_snap.expand(*batch, nu, nv).reshape(g_b * nu * nv)
        )
    )
    x_flat = x_snap.expand(*batch, m, dim).reshape(total, dim)

    need_ift = (not distance_only) and (
        grad_u is not None or grad_v is not None or grad_points is not None
    )
    if ctx.fused_surface and not torch.are_deterministic_algorithms_enabled():
        gx, gp, gw, singular = _fused.pull(
            x_flat, p_flat, w_flat, u_axis, v_axis, u, v, dist, m, shared_geom,
            ctx.squared, need_ift, grad_u, grad_v, grad_points, grad_dist,
            ctx.needs_input_grad[1], ctx.needs_input_grad[2],
        )
        # Shared geometry can retain arbitrarily many leading singleton axes.
        gp_out = None if gp is None else (
            gp.reshape(p_snap.shape) if shared_geom
            else gp.view(*batch, nu, nv, dim).sum_to_size(p_snap.shape)
        )
        gw_out = None if gw is None else (
            gw.reshape(w_snap.shape) if shared_geom
            else gw.view(*batch, nu, nv).sum_to_size(w_snap.shape)
        )
    else:
        if batch_ids is None:
            batch_ids = _projection_batch_ids(b_size, m, shared_geom, x_snap.device)
        correct_normal = geom_scale is not None and grad_dist is not None
        max_order = 2 if need_ift else int(correct_normal)
        (
            s_pt,
            s0,
            su,
            sv,
            suu,
            suv,
            svv,
            gather_ids,
            bu,
            bv,
            delta,
            _,
            w_raw,
            w_den,
            rho_u,
            rho_v,
        ) = _eval_patch_ders(
            u, v, u_axis, v_axis, p_flat, w_flat, batch_ids, shared_geom, max_order
        )

        r = s_pt - x_flat
        eps = 1e-300 if work_dtype == torch.float64 else 1e-30
        gs = torch.zeros_like(r)
        gx = torch.zeros_like(r)

        if grad_dist is not None:
            gd = grad_dist.to(work_dtype).reshape(total)
            if ctx.squared:
                direction = 2.0 * r
            else:
                direction = torch.where(
                    (dist > 0).unsqueeze(-1),
                    r / dist.clamp_min(eps).unsqueeze(-1),
                    torch.zeros_like(r),
                )
                if correct_normal:
                    scale = geom_scale.expand(total) if shared_geom else geom_scale.repeat_interleave(m)
                    direction = _near_contact_direction(
                        direction, x_flat, r, dist, scale, u, v, u_axis, v_axis, su, sv
                    )
            env = gd.unsqueeze(-1) * direction
            gs = gs + env
            gx = gx - env

        gsu = None
        gsv = None
        singular = torch.zeros_like(dist, dtype=torch.bool)
        if need_ift:
            gu = torch.zeros_like(dist) if grad_u is None else grad_u.to(work_dtype).reshape(total)
            gv = torch.zeros_like(dist) if grad_v is None else grad_v.to(work_dtype).reshape(total)
            bar_u = gu
            bar_v = gv
            if grad_points is not None:
                gy = grad_points.to(work_dtype).reshape(total, dim)
                gs = gs + gy
                bar_u = bar_u + _dot(gy, su)
                bar_v = bar_v + _dot(gy, sv)
            lam_u, lam_v, singular = _hessian_multipliers(
                u, v, u_axis, v_axis, r, dist, su, sv, suu, suv, svv, bar_u, bar_v, work_dtype
            )
            tan_comb = lam_u.unsqueeze(-1) * su + lam_v.unsqueeze(-1) * sv
            gx = gx - tan_comb
            gs = gs + tan_comb
            gsu = lam_u.unsqueeze(-1) * r
            gsv = lam_v.unsqueeze(-1) * r

        pu1 = u_axis.degree + 1
        pv1 = v_axis.degree + 1
        a00 = (bu[0].unsqueeze(-1) * bv[0].unsqueeze(-2)).reshape(total, pu1 * pv1)
        if need_ift:
            a10 = (bu[1].unsqueeze(-1) * bv[0].unsqueeze(-2)).reshape(total, pu1 * pv1)
            a01 = (bu[0].unsqueeze(-1) * bv[1].unsqueeze(-2)).reshape(total, pu1 * pv1)
        else:
            a10 = a01 = None

        gp_out: Tensor | None = None
        gw_out: Tensor | None = None
        if w_flat is None:
            if ctx.needs_input_grad[1]:
                gp_loc = a00.unsqueeze(-1) * gs.unsqueeze(-2)
                if need_ift and a10 is not None and a01 is not None and gsu is not None and gsv is not None:
                    gp_loc = (
                        gp_loc
                        + a10.unsqueeze(-1) * gsu.unsqueeze(-2)
                        + a01.unsqueeze(-1) * gsv.unsqueeze(-2)
                    )
                p_acc = _accumulate_patch_grad(gather_ids, gp_loc, g_b, nu * nv)
                if shared_geom:
                    gp_out = p_acc.reshape(p_snap.shape)
                else:
                    gp_out = p_acc.view(*batch, nu, nv, dim).sum_to_size(p_snap.shape)
        else:
            assert w_raw is not None and w_den is not None
            w_loc = w_raw.reshape(total, pu1 * pv1)
            r_w = a00 * (w_loc / w_den)
            if need_ift and a10 is not None and a01 is not None:
                assert rho_u is not None and rho_v is not None
                dru = a10 * (w_loc / w_den) - rho_u * r_w
                drv = a01 * (w_loc / w_den) - rho_v * r_w
            else:
                dru = drv = None
            if ctx.needs_input_grad[1]:
                gp_loc = r_w.unsqueeze(-1) * gs.unsqueeze(-2)
                if need_ift and dru is not None and drv is not None and gsu is not None and gsv is not None:
                    gp_loc = (
                        gp_loc
                        + dru.unsqueeze(-1) * gsu.unsqueeze(-2)
                        + drv.unsqueeze(-1) * gsv.unsqueeze(-2)
                    )
                p_acc = _accumulate_patch_grad(gather_ids, gp_loc, g_b, nu * nv)
                if shared_geom:
                    gp_out = p_acc.reshape(p_snap.shape)
                else:
                    gp_out = p_acc.view(*batch, nu, nv, dim).sum_to_size(p_snap.shape)
            if ctx.needs_input_grad[2]:
                delta_s = delta.reshape(total, pu1 * pv1, dim) - s0.unsqueeze(-2)
                part = r_w * _dot(gs.unsqueeze(-2), delta_s)
                if need_ift and dru is not None and drv is not None and gsu is not None and gsv is not None:
                    part = (
                        part
                        + dru * _dot(gsu.unsqueeze(-2), delta_s)
                        + drv * _dot(gsv.unsqueeze(-2), delta_s)
                        - r_w * (_dot(gsu, su) + _dot(gsv, sv)).unsqueeze(-1)
                    )
                gw_loc = part / w_loc
                w_acc = _accumulate_patch_grad(gather_ids, gw_loc, g_b, nu * nv)
                if shared_geom:
                    gw_out = w_acc.reshape(w_snap.shape)
                else:
                    gw_out = w_acc.view(*batch, nu, nv).sum_to_size(w_snap.shape)

    capture = _is_stream_capturing(x_snap.device)
    if capture:
        bad = singular | ~torch.isfinite(dist) | ~torch.isfinite(gx).all(dim=-1)
        gx = gx.masked_fill(bad[:, None], float("nan"))
        # Control and weight gradients aggregate targets. Mark only the
        # geometry batches that received a failed contribution.
        bad_batch = bad.view(*batch, m).any(dim=-1)
        if gp_out is not None:
            bad_p = bad_batch.sum_to_size(p_snap.shape[:-3]) > 0
            gp_out = gp_out.masked_fill(bad_p[..., None, None, None], float("nan"))
        if gw_out is not None:
            bad_w = bad_batch.sum_to_size(w_snap.shape[:-2]) > 0
            gw_out = gw_out.masked_fill(bad_w[..., None, None], float("nan"))
    gx_out = gx.view(*batch, m, dim).sum_to_size(x_snap.shape)
    if not capture:
        ok = torch.isfinite(gx_out).all() & (~singular.any())
        if gp_out is not None:
            ok = ok & torch.isfinite(gp_out).all()
        if gw_out is not None:
            ok = ok & torch.isfinite(gw_out).all()
        for g in (grad_u, grad_v, grad_points, grad_dist):
            if g is not None:
                ok = ok & torch.isfinite(g).all()
        if not _check_device_ok(ok, x_snap.device):
            _prepare_surface_diagnostics(ctx, x_snap, p_snap, w_snap, u, v)
            return None

    grad_t = gx_out.to(ctx.specs[0]) if ctx.needs_input_grad[0] else None
    grad_p = gp_out.to(ctx.specs[1]) if (ctx.needs_input_grad[1] and gp_out is not None) else None
    grad_w = (
        gw_out.to(ctx.specs[2])
        if (ctx.specs[2] is not None and ctx.needs_input_grad[2] and gw_out is not None)
        else None
    )
    return (grad_t, grad_p, grad_w) + (None,) * 8
