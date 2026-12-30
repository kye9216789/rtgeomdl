import math
from numbers import Integral

import torch
from torch import Tensor, nn
from torch.nn.functional import softplus

from rtgeomdl import _curve_transforms as transforms
from rtgeomdl._curve_math import curve_orders, curve_prefix

from ._common import _promote_dtypes
from ._dynamic_basis import _query_basis, _query_window
from ._dynamic_curve import (
    PreparedCurveKnots,
    _check_tensor,
    _host_knots,
    _knot_data,
    _reject_knot_grad,
    _resident_curve,
)
from ._dynamic_curve import prepare_curve_knots as _prepare


def _basis_orders(degree, order=0):
    if isinstance(degree, bool) or not isinstance(degree, Integral) or degree < 0:
        raise ValueError("basis degree must be a nonnegative integer")
    curve_orders(1, order)


def _basis_data(k, degree, dtype):
    if degree:
        return _knot_data(k, degree, dtype)
    _reject_knot_grad(k)
    if not k.ndim or k.shape[-1] < 2:
        raise ValueError("degree zero requires at least two constant knots")
    k = k.to(dtype)
    valid = torch.isfinite(k).all(-1) & (k[..., 1:] > k[..., :-1]).all(-1)
    last = torch.full(k.shape[:-1], k.shape[-1] - 2, dtype=torch.long, device=k.device)
    return (
        torch.where(valid[..., None], k, torch.arange(k.shape[-1], dtype=dtype, device=k.device)),
        last,
        valid,
    )


def prepare_curve_knots(knots, degree, *, dtype, device=None):
    _basis_orders(degree)
    if degree:
        return _prepare(knots, degree, dtype=dtype, device=device)
    if dtype not in (torch.float32, torch.float64):
        raise TypeError("plan dtype must be float32 or float64")
    if not isinstance(knots, Tensor):
        knots = _host_knots(knots, degree, dtype)
    _check_tensor(knots, knots.device)
    k, last, valid = _basis_data(knots, degree, dtype)
    if not valid.all():
        raise ValueError("invalid degree-zero knots")
    return PreparedCurveKnots(k.to(device=device), last.to(device=device), degree)


def _bound(value, dtype, device):
    if isinstance(value, Tensor):
        _check_tensor(value, device)
        return value.to(dtype)
    return torch.full((), value, dtype=dtype, device=device)


def input_map(x, lo, hi, mode="none"):
    _check_tensor(x, x.device)
    if mode == "none":
        return x
    dtype = torch.promote_types(x.dtype, torch.float32)
    lo = _bound(lo, dtype, x.device)
    hi = _bound(hi, dtype, x.device)
    return transforms.input_map(
        x.to(dtype), lo, hi, mode, xp=torch, sigmoid=torch.sigmoid
    )


def _query_inputs(u, knots, degree, mode, *others):
    if not u.ndim:
        raise ValueError("expected at least one query axis")
    for t in (u, *others):
        if t is not None:
            _check_tensor(t, u.device)
    raw = knots if isinstance(knots, Tensor) else None
    if raw is not None:
        _check_tensor(raw, u.device)
    dtype = torch.promote_types(torch.float32, _promote_dtypes(u, raw, *others))
    if not isinstance(knots, (PreparedCurveKnots, Tensor)):
        knots = prepare_curve_knots(knots, degree, dtype=dtype, device=u.device)
    if isinstance(knots, PreparedCurveKnots):
        k = knots.K
        _reject_knot_grad(k)
        if knots.degree != degree or k.dtype != dtype or k.device != u.device:
            raise ValueError(
                "knot plan degree, dtype and device must match the evaluation"
            )
    else:
        k = knots
    if not k.ndim or k.shape[-1] < 2 * degree + 2:
        raise ValueError("insufficient knots")
    x = input_map(u.to(dtype), k[..., degree, None], k[..., -degree - 1, None], mode)
    return x, knots, k


def eval_curve_bank(
    u, ctrlpts, knots, degree, weights=None, *, order=None, input_map="none"
):
    depth = 0 if order is None else order
    curve_orders(degree, depth)
    if ctrlpts.ndim < 3 or not ctrlpts.shape[-3]:
        raise ValueError("expected ctrlpts[..., M, N, D] with M > 0")
    m = ctrlpts.shape[-3]
    if not u.ndim or u.shape[-1] not in (1, m):
        raise ValueError("expected u[..., 1 or M]")
    if weights is not None and weights.ndim > 1 and weights.shape[-2] not in (1, m):
        raise ValueError("expected weights[N] or weights[..., 1 or M, N]")
    x, knots, k = _query_inputs(
        u.unsqueeze(-1), knots, degree, input_map, ctrlpts, weights
    )
    if k.ndim > 2 or (k.ndim == 2 and k.shape[0] != m):
        raise ValueError("expected knots[L] or knots[M, L]")
    values = _resident_curve(x, ctrlpts, knots, degree, depth, weights).squeeze(-3)
    return values.squeeze(-2) if order is None else values


def bspline_basis(
    u, knots, degree, *, order=None, format="local", layout="queries", input_map="none"
):
    depth = 0 if order is None else order
    _basis_orders(degree, depth)
    if layout not in ("queries", "bank") or format not in ("local", "dense"):
        raise ValueError("expected queries or bank layout and local or dense format")
    if not u.ndim:
        raise ValueError("expected at least one query axis")
    bank = layout == "bank"
    x, plan, k = _query_inputs(u.unsqueeze(-1) if bank else u, knots, degree, input_map)
    if bank and (
        k.ndim > 2
        or not u.shape[-1]
        or (k.ndim == 2 and (not k.shape[0] or u.shape[-1] not in (1, k.shape[0])))
    ):
        raise ValueError(
            "expected bank queries[..., 1 or M] with shared or per-curve knots"
        )
    n = k.shape[-1] - degree - 1
    curve_prefix(x.shape, (n, 1), k.shape, None, degree)
    valid = torch.isfinite(x)
    if isinstance(plan, PreparedCurveKnots):
        last = plan.last
    else:
        k, last, ok = _basis_data(k, degree, x.dtype)
        valid = valid & ok[..., None]
    valid = valid & (x >= k[..., degree, None]) & (x <= k[..., -degree - 1, None])
    x = torch.where(valid, x, 0.0)
    columns, window = _query_window(x, k, last, degree)
    rows = _query_basis(x, window, degree, depth, valid)
    if bank:
        columns, rows, valid = columns.squeeze(-2), rows.squeeze(-3), valid.squeeze(-1)
    if format == "dense":
        dense = rows.new_zeros((*rows.shape[:-1], n))
        rows = dense.scatter(-1, columns.unsqueeze(-2).expand_as(rows), rows)
    rows = torch.where(valid[..., None, None], rows, math.nan)
    if order is None:
        rows = rows.squeeze(-2)
    return (columns[..., -1], rows) if format == "local" else rows


class _KnotModule(nn.Module):
    def __init__(self, knots, degree, dtype, device):
        super().__init__()
        if dtype is None:
            dtype = (
                knots.dtype if isinstance(knots, Tensor) else torch.get_default_dtype()
            )
        plan = prepare_curve_knots(knots, degree, dtype=dtype, device=device)
        self.degree = degree
        self.register_buffer("knots", plan.K)
        self.register_buffer("_last", plan.last, persistent=False)
        self.register_load_state_dict_post_hook(self._revalidate)

    def _plan(self):
        return PreparedCurveKnots(self.knots, self._last, self.degree)

    def _revalidate(self, *args):
        self._last = prepare_curve_knots(
            self.knots, self.degree, dtype=self.knots.dtype
        ).last

    def _apply(self, fn, recurse=True):
        target = fn(self.knots.new_empty(0))
        if target.dtype != self.knots.dtype:
            prepare_curve_knots(self.knots, self.degree, dtype=target.dtype)
        super()._apply(fn, recurse)
        self._revalidate()
        return self

    def _load_from_state_dict(self, state_dict, prefix, *args):
        key = prefix + "knots"
        if key in state_dict:
            prepare_curve_knots(state_dict[key], self.degree, dtype=self.knots.dtype)
        super()._load_from_state_dict(state_dict, prefix, *args)


class BSplineBasis(_KnotModule):
    def __init__(
        self,
        knots,
        degree,
        *,
        input_map="none",
        layout="queries",
        dtype=None,
        device=None,
    ):
        super().__init__(knots, degree, dtype, device)
        self.input_map = input_map
        self.layout = layout

    def forward(self, u, *, order=None, format="local"):
        return bspline_basis(
            u,
            self._plan(),
            self.degree,
            order=order,
            format=format,
            layout=self.layout,
            input_map=self.input_map,
        )


def _check_controls(theta):
    _check_tensor(theta, theta.device)
    if theta.ndim < 2 or not theta.shape[-2] or not theta.shape[-1]:
        raise ValueError("expected theta[..., N, D] with N, D > 0")


def _wide(theta):
    _check_controls(theta)
    return theta.to(torch.float32 if theta.device.type == "mps" else torch.float64)


class MonotoneControlPoints(nn.Module):
    def __init__(self, decreasing=False, min_step=0.0):
        super().__init__()
        if not math.isfinite(min_step) or min_step < 0:
            raise ValueError("min_step must be finite and nonnegative")
        self.decreasing = decreasing
        self.min_step = float(min_step)

    def forward(self, theta):
        return transforms.monotone_control_points(
            _wide(theta),
            decreasing=self.decreasing,
            min_step=self.min_step,
            softplus=softplus,
            cat=torch.cat,
            cumsum=torch.cumsum,
            xp=torch,
        ).to(theta.dtype)


class BoundedControlPoints(nn.Module):
    def __init__(self, low, high):
        super().__init__()
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ValueError("expected finite low < high")
        self.low, self.high = float(low), float(high)

    def forward(self, theta):
        _check_controls(theta)
        if max(abs(self.low), abs(self.high)) > torch.finfo(theta.dtype).max:
            raise ValueError("bounds must be representable")
        return transforms.bounded_control_points(
            theta, self.low, self.high, sigmoid=torch.sigmoid, xp=torch
        )


class ConvexControlPoints(_KnotModule):
    def __init__(self, knots, degree, *, concave=False):
        curve_orders(degree)
        if degree < 2:
            raise ValueError("convex controls require degree >= 2")
        super().__init__(
            knots, degree, None if isinstance(knots, Tensor) else torch.float64, None
        )
        self.concave = concave
        self._validate_interiors()

    def _validate_interiors(self):
        k, p = self.knots, self.degree
        start = k[..., : 1 - p]
        interior = (start > k[..., p, None]) & (start < k[..., -p - 1, None])
        if (interior & (start == k[..., p - 1 :])).any():
            raise ValueError("interior knot multiplicity must be <= degree - 1")

    def _revalidate(self, *args):
        super()._revalidate()
        self._validate_interiors()

    def forward(self, theta):
        _check_tensor(self.knots, theta.device)
        _reject_knot_grad(self.knots)
        wide = _wide(theta)
        if theta.shape[-2] + self.degree + 1 != self.knots.shape[-1]:
            raise ValueError("control count does not match knots")
        if (
            torch.broadcast_shapes(theta.shape[:-2], self.knots.shape[:-1])
            != theta.shape[:-2]
        ):
            raise ValueError("knot prefix must broadcast to controls")
        return transforms.convex_control_points(
            wide,
            self.knots.to(wide),
            self.degree,
            concave=self.concave,
            softplus=softplus,
            cat=torch.cat,
            cumsum=torch.cumsum,
            xp=torch,
        ).to(theta.dtype)


class NurbsCurveBank(_KnotModule):
    def __init__(
        self,
        num_curves,
        degree,
        num_ctrlpts,
        dim,
        *,
        knots=None,
        rational=False,
        learnable_ctrlpts=True,
        learnable_weights=False,
        input_map="none",
        parameterization=None,
        init="uniform",
        dtype=None,
        device=None,
    ):
        curve_orders(degree)
        shape = (num_curves, num_ctrlpts, dim)
        if (
            any(
                isinstance(s, bool) or not isinstance(s, Integral) or s < 1
                for s in shape
            )
            or num_ctrlpts <= degree
        ):
            raise ValueError("expected M, D > 0 and N > degree")
        if learnable_weights and not rational:
            raise ValueError("learnable weights require a rational bank")
        if knots is None:
            knots = torch.linspace(
                0, 1, num_ctrlpts - degree + 1, dtype=torch.float64, device="cpu"
            )
            knots = torch.cat(
                (knots[:1].expand(degree), knots, knots[-1:].expand(degree))
            )
            dtype = dtype or torch.get_default_dtype()
        super().__init__(knots, degree, dtype, device)
        self.shape = shape
        self.rational = rational
        self.input_map = input_map
        self.parameterization = parameterization
        if isinstance(parameterization, ConvexControlPoints):
            parameterization.to(self.knots)
        self._validate_bank()
        raw = None
        if learnable_ctrlpts:
            raw = nn.Parameter(self.knots.new_empty(shape))
            with torch.no_grad():
                if init == "uniform":
                    scale = 1 / math.sqrt(num_ctrlpts)
                    raw.uniform_(-scale, scale)
                elif init == "zeros":
                    raw.zero_()
                elif callable(init):
                    init(raw)
                else:
                    raise ValueError(
                        "expected uniform, zeros or a callable initializer"
                    )
        self.register_parameter("ctrlpts", raw)
        logits = None
        if learnable_weights:
            unit = math.log(math.expm1(1 - torch.finfo(self.knots.dtype).eps))
            logits = nn.Parameter(self.knots.new_full(shape[:2], unit))
        self.register_parameter("weight_logits", logits)

    def _validate_bank(self):
        m, n, _ = self.shape
        length = n + self.degree + 1
        if self.knots.shape not in ((length,), (m, length)):
            raise ValueError("expected knots[L] or knots[M, L] matching bank")
        transform = self.parameterization
        if isinstance(transform, ConvexControlPoints) and (
            self.rational
            or self.degree != transform.degree
            or not torch.equal(self.knots, transform.knots)
        ):
            raise ValueError(
                "convex controls require a polynomial bank with matching knots and degree"
            )

    def _revalidate(self, *args):
        super()._revalidate()
        self._validate_bank()

    def to_ctrlpts(self, ctrlpts=None):
        if (ctrlpts is None) == (self.ctrlpts is None):
            raise ValueError("expected exactly one source of raw controls")
        raw = self.ctrlpts if ctrlpts is None else ctrlpts
        if raw.shape[-3:] != self.shape:
            raise ValueError("expected controls[..., M, N, D] matching bank")
        return raw if self.parameterization is None else self.parameterization(raw)

    def forward(self, u, ctrlpts=None, weights=None, *, order=None):
        points = self.to_ctrlpts(ctrlpts)
        if weights is not None and (
            not self.rational or self.weight_logits is not None
        ):
            raise ValueError(
                "external weights require a rational bank without owned logits"
            )
        if self.weight_logits is not None:
            valid = torch.isfinite(self.weight_logits)
            logits = torch.where(valid, self.weight_logits, 0.0)
            weights = torch.where(
                valid, softplus(logits) + torch.finfo(logits.dtype).eps, math.nan
            )
        elif self.rational and weights is None:
            weights = points.new_ones(self.shape[-2])
        return eval_curve_bank(
            u,
            points,
            self._plan(),
            self.degree,
            weights,
            order=order,
            input_map=self.input_map,
        )
