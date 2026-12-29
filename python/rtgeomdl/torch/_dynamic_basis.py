"""Local values and derivatives for changing parameters, with immutable per-device knot setup.

Device specialization of A2.1/A2.2 and the B-spline derivative identity.
The canonical Rust CSR entry point validates setup but cannot consume
accelerator tensors. Keep private pending dynamic dispatch and validation.
"""

import math
import operator

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

from rtgeomdl._core import basis_matrix_csr
from rtgeomdl._curve_math import local_rows, prefix_indices
from rtgeomdl.torch._common import _as_f64_1d, _snap_params_to_domain, _to_f64_numpy


def _difference(flux: Tensor, zero: Tensor) -> Tensor:
    return torch.cat((zero, flux), 1) - torch.cat((flux, zero), 1)


class _ParameterTangents(torch.autograd.Function):
    """Identity view that reports forward tangents and reverse tracking.

    An enclosing grad can hide duals from unpack_dual. Conversely, even
    constant views can carry transform wrappers. With materialization
    disabled, the JVP receives no tensor for an absent tangent. An explicit
    dual with a zero tangent still participates.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(u, record):
        return u.view_as(u)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.record = inputs[1]
        ctx.record(inputs[0], False)
        ctx.set_materialize_grads(False)

    @staticmethod
    def jvp(ctx, du, _record):
        if du is not None:
            ctx.record(du, True)
            return du.view_as(du)
        return None

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def _nested_parameter_jvp(u: Tensor) -> bool | Tensor:
    """Choose the scaled jet, full jet, or supply the outer parameter for both.

    setup_context sees successively wrapped primals. The input immediately
    before an inner reverse level still carries the enclosing forward and
    reverse derivatives. Keep only these two levels, without reading any
    tangent values or inferring activity from a numerical zero.
    """
    if getattr(torch.autograd.forward_ad, "_current_level", None) == -1:
        return False
    outer = inner = None
    count = 0
    last_forward = False

    def record(t, tangent):
        nonlocal outer, inner, count, last_forward
        last_forward = tangent
        if tangent:
            count += 1
        else:
            outer, inner = inner, t

    _ParameterTangents.apply(u, record)
    if count < 2:
        return False
    if not last_forward and inner is not None and inner.requires_grad and outer is not None:
        return outer
    return True


class _SpanProduct(torch.autograd.Function):
    """Zero-displacement step whose lower jet represents the derivative.

    The lower input supplies coefficients for differentiating the pullback.
    Its parameter dependence is already included in that jet.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(lower, step, gap, factor):
        return _difference(lower * (step / gap), torch.zeros_like(step)) * factor

    @staticmethod
    def setup_context(ctx, inputs, output):
        lower, step, gap, ctx.factor = inputs
        ctx.save_for_backward(lower, step, gap)

    @staticmethod
    def backward(ctx, seed):
        lower, step, gap = ctx.saved_tensors
        # The pullback is linear in the seed. Reversing through the
        # inverse scale below can overflow before the scales cancel.
        # Evaluate at a fixed seed and add its exact variation separately.
        # Higher-order transforms record this backward. Inspecting a dual
        # seed directly is unsupported inside a vmapped Hessian.
        differentiate_seed = seed.requires_grad or torch.is_grad_enabled()
        if differentiate_seed:
            base = seed.detach()
            variation = seed - base
        else:
            base = seed
        # Keep opposite extreme seeds and subnormal products in range.
        # Downscale before forming potentially overflowing differences.
        lo = base.amin(1, keepdim=True)
        hi = base.amax(1, keepdim=True)
        peak = torch.maximum(-lo, hi)
        scale = torch.where(
            peak > torch.finfo(seed.dtype).max / (2 * ctx.factor),
            torch.full_like(peak, 2.**-64),
            torch.ones_like(peak),
        )
        # Project zero onto the seed interval. This removes any common
        # offset without increasing a single magnitude or introducing a
        # contribution from a zero seed. Keep all slopes differentiable,
        # including those that vanish only at the evaluation point.
        offset = lo.clamp_min(0.) + hi.clamp_max(0.)
        centered = base - offset
        zero = torch.zeros_like(step)
        slopes = _difference(lower, zero) * ctx.factor
        # Separate small seeds before downscaling or multiplying. Even
        # an exactly scaled seed can underflow in the subsequent product.
        # The 64 bits of headroom cover degree and reduction factors.
        low = centered.abs() < 2.**-64
        small = torch.where(low, centered, zero)
        main = torch.where(low, zero, centered) * scale
        dx = (main * slopes).sum(1, keepdim=True) / gap
        # Move the small span divisor ahead of the product, limiting
        # amplification to 2^1022 and retaining any subnormal remainder.
        unit = gap.clamp(min=torch.finfo(seed.dtype).tiny, max=1.)
        tail = ((small / unit) * slopes).sum(1, keepdim=True) / (gap / unit)
        dx = dx / scale + tail
        if differentiate_seed:
            # Split slope/gap so neither AD order rounds a minimum
            # direction against a fractional scale before amplification.
            # Below eps even division by the smallest FP64 gap fits.
            # Otherwise lift tiny gaps by an exact power of two covering
            # 52 subnormal bits and 64 bits of degree headroom.
            magnitude = slopes.detach().abs()
            info = torch.finfo(seed.dtype)
            lift = (gap < info.tiny * 2.**64) & (magnitude >= info.eps)
            # On wide spans keep enough of the denominator with a large
            # slope to avoid overflowing the reverse product.
            limit = torch.where(magnitude > 1., 2.**64, 1.)
            divisor = torch.where(lift, gap.clamp_max(1.) * 2.**128, gap.minimum(limit))
            coefficient = slopes / divisor
            dx = dx + ((variation / (gap / divisor)) * coefficient).sum(1, keepdim=True)
        # Differentiating lower again here would duplicate the Taylor
        # terms and let a zero displacement multiply overflowing adjoints.
        return None, dx, None, None


class _TransformProduct(_SpanProduct):
    """Dynamo rejects custom jvp methods. Share the primal and pullback."""

    @staticmethod
    def setup_context(ctx, inputs, output):
        _SpanProduct.setup_context(ctx, inputs, output)
        lower, step, gap, _ = inputs
        ctx.save_for_forward(lower, step, gap)

    @staticmethod
    def jvp(ctx, _dl, dx, _dgap, _dfactor):
        # As in backward, lower already encodes the derivative jet.
        lower, step, gap = ctx.saved_tensors
        flux = lower * (dx / gap)
        return _difference(flux, torch.zeros_like(step)) * ctx.factor


class _LocalBasis:
    """Prepare one static FP64 knot vector on CPU or CUDA, independent of samples."""

    def __init__(self, knots: npt.ArrayLike, degree: int, device: torch.device | str):
        device = torch.device(device)
        if device.type not in ("cpu", "cuda"):
            raise ValueError("local FP64 basis requires CPU or CUDA")
        p = operator.index(degree)
        if p < 0:
            raise ValueError("degree must be nonnegative")
        k = _as_f64_1d(knots).copy()
        _, _, _, shape = basis_matrix_csr(k, p, np.empty(0), 0)
        self.degree = p
        self.n_ctrl = shape[1]
        self._host = k
        # Searching only interior boundaries gives the right-hand span at
        # ties and the last nonempty span at the upper endpoint, even when
        # repeated knots precede k[n_ctrl]. The insertion index is span - p.
        self._stop = int(np.searchsorted(k, k[self.n_ctrl], side="left"))
        self._wide = not math.isfinite(float(k[-1]) - float(k[0]))
        # Reserve headroom for differences and degree factors near the range limit.
        with np.errstate(over="ignore"):
            gaps = np.diff(k)
        self._tiny = bool(np.any((gaps > 0) & (gaps < np.finfo(float).tiny * 2.**64)))
        # Express reverse contractions in local span units when support
        # ratios stay normal. Otherwise keep separate scale groups below.
        span = float(k[-1]) - float(k[0])
        self._mixed = bool(float(gaps[gaps > 0].min()) / span < np.finfo(float).tiny)
        with torch.inference_mode(False):
            self._knots = torch.from_numpy(k).to(device)
            self._offsets = torch.arange(2 * p + 1, device=self._knots.device)

    def _check_metadata(self, u: Tensor) -> None:
        if u.ndim != 1:
            raise ValueError("expected 1D parameters")
        if u.device != self._knots.device:
            raise ValueError("parameters and knots must be on the same device")
        if not u.is_floating_point():
            raise TypeError("expected floating-point parameters")

    def checked(self, u: Tensor, order: int = 0) -> tuple[Tensor, Tensor]:
        """Synchronous validation for untrusted values, including endpoint snapping.

        This boundary copies CUDA parameters to the host. Never call it inside
        a residency-critical region. Reuse Rust errors on invalid parameters.
        """
        self._check_metadata(u)
        k = self._host
        raw = _to_f64_numpy(u)
        x = _snap_params_to_domain(raw, k, self.degree, u.dtype)
        if not ((x >= k[self.degree]) & (x <= k[self.n_ctrl])).all():
            basis_matrix_csr(k, self.degree, x, 0)
        if x is not raw:
            u = u.double().clamp(float(k[self.degree]), float(k[self.n_ctrl]))
        return self.trusted(u, order)

    def trusted(self, u: Tensor, order: int = 0) -> tuple[Tensor, Tensor]:
        """Return (int64 columns, FP64 values), each (samples, degree + 1).

        Any valid degree p >= 0, one nonnegative order per call. Use
        right limits at interior ties and the final nonempty left span at
        the upper endpoint. Above degree the row is zero, including every
        positive order for degree zero. Discontinuities have no two-sided
        derivative. Higher orders require representable intermediate rows.
        Nested products require representable intermediate contractions,
        even when the final result alone would fit. Two hidden forward
        levels with zero parameter jets retain the scaled pullback unless
        an outer reverse graph needs their derivatives.

        Requires finite parameters inside the closed domain. Only metadata
        is checked here. No host validation, fallback, or knot upload.
        """
        self._check_metadata(u)
        order = operator.index(order)
        if order < 0:
            raise ValueError("order must be nonnegative")
        p, k = self.degree, self._knots
        x = u.double().contiguous()
        first = torch.searchsorted(k[p + 1:self._stop], x, right=True)
        window = first[:, None] + self._offsets
        cols = window[:, :p + 1]
        local = k.index_select(0, window.flatten()).view(x.numel(), 2 * p + 1)
        x = x[:, None]
        if order > p:
            return cols, (x * 0.).expand(-1, p + 1)

        # Evaluate the primal at the current point. For AD, expand its
        # exact local polynomial about that same (detached) point. The
        # displacement has zero value and unit tangent. This avoids
        # differentiating unstable cancellations inside Cox-de Boor.
        forward_ad = torch.autograd.forward_ad.unpack_dual(x).tangent is not None
        # One JVP can use the custom step's tangent. Further JVPs
        # need the full value polynomial for nonlinear loss terms.
        if not forward_ad and not torch.compiler.is_compiling():
            active = _nested_parameter_jvp(u)
            if isinstance(active, Tensor):
                # Evaluate both jets only for this transform pair. The
                # common span search and knot gather above run once.
                outer = active.double().contiguous()[:, None]
                full = self._evaluate(outer, local, order, True)
                scaled = self._evaluate(x, local, order, False, outer)
                return cols, full + scaled
            forward_ad = active
        return cols, self._evaluate(x, local, order, forward_ad)

    def _evaluate(
        self, x: Tensor, local: Tensor, order: int, forward_ad: bool,
        outer: Tensor | None = None,
    ) -> Tensor:
        p = self.degree
        q = p - order
        differentiate = q > 0 and (x.requires_grad or forward_ad)
        center = x.detach()
        zero = torch.zeros_like(center)
        values = torch.ones_like(center)
        if differentiate:
            delta = x - center
            jet = values + delta * 0.
            gap = local[:, p + 1:p + 2] - local[:, p:p + 1]
            if self._wide:
                gap = torch.where(torch.isinf(gap), torch.ones_like(gap), gap)
            if self._tiny and forward_ad:
                correction = zero
                scale = torch.where(gap < torch.finfo(torch.float64).tiny * 2.**64,
                                    torch.full_like(gap, 2.**64), torch.ones_like(gap))
        for j in range(1, p + 1):
            lo = local[:, p + 1 - j:p + 1]
            hi = local[:, p + 1:p + 1 + j]
            point = center
            if self._wide:
                overflow = torch.isinf(hi - lo)
                lo = torch.where(overflow, lo * 0.5, lo)
                hi = torch.where(overflow, hi * 0.5, hi)
                point = torch.where(overflow, center * 0.5, center)
            width = hi - lo
            if j <= q:
                previous = values
                left = values * ((hi - point) / width)
                right = values * ((point - lo) / width)
                values = torch.cat((left, zero), 1) + torch.cat((zero, right), 1)
                if not differentiate:
                    continue

            # D N_j is j times the adjacent difference of N_(j-1)
            # divided by its support width. Forward AD expands the value
            # and reverse AD expands its derivative. The last order
            # steps apply the same derivative identity without integration.
            lower = jet if differentiate else values
            if self._wide:
                lower = torch.where(overflow, lower * 0.5, lower)
            if j <= q and not forward_ad:
                if j < q:
                    # Expand the derivative, whose outermost factor is
                    # q, so the remaining factorial starts at q-j.
                    jet = values + _difference((lower * delta) / width, zero) * (j / (q - j))
                    continue
                # For an inner VJP use B(outer) + (x-outer) B'(x).
                # The displacement is identically zero at outer levels,
                # but has unit inner derivative. This keeps the scaled
                # seed product and every outer derivative of B'(x).
                if outer is not None:
                    values = torch.zeros_like(values)
                    delta = x - outer
                product = _SpanProduct if torch.compiler.is_compiling() else _TransformProduct
                ratio = gap / width
                if self._mixed:
                    # A neighboring support may dwarf the active span.
                    # Use unit coordinates only for those contributions
                    # that would underflow in the active span's units.
                    far = ratio < torch.finfo(torch.float64).tiny
                    other = torch.where(far, lower, zero) / width
                    values = values + product.apply(other, delta, torch.ones_like(gap), j)
                    ratio = torch.where(far, zero, ratio)
                jet = values + product.apply(lower * ratio, delta, gap, j)
                continue
            if self._tiny:
                # Scale per support. A tiny active interval can have a
                # neighboring support almost as wide as the FP64 range.
                small = width < torch.finfo(torch.float64).tiny * 2.**64
                width = torch.where(small, width * 2.**64, width)
            if j <= q:
                factor = j / (q - j + 1)
                if self._tiny:
                    # Carry the higher terms in units of the active gap.
                    # A regular span has scale one even on a mixed chart.
                    ratio = delta / width
                    if self._wide:
                        ratio = torch.where(overflow, ratio * 0.5, ratio)
                    higher = torch.where(small, (correction * ratio) * scale,
                                         correction * (ratio * scale))
                    flux = previous * ratio + higher
                else:
                    flux = (lower * delta) / width
            else:
                flux = lower / width
            if self._tiny:
                # Restore only after cancellation within each scale group.
                tiny_diff = _difference(torch.where(small, flux, zero), zero)
                regular_diff = _difference(torch.where(small, zero, flux), zero)
                if j < q:
                    correction = (tiny_diff + regular_diff / scale) * factor
                    continue
                diff = tiny_diff * 2.**64 + regular_diff
            else:
                diff = _difference(flux, zero)
            if j <= q:
                jet = values + diff * factor
            elif differentiate:
                jet = diff * j
            else:
                values = diff * j
        if q == 0:
            # A constant polynomial has a connected zero derivative even
            # if its constant value overflowed during materialization.
            return x.expand_as(values) * 0. if outer is not None else values + x * 0.
        return jet if differentiate else values


def _support_indices(prefix, rank, device):
    return prefix_indices(prefix, rank, lambda n: torch.arange(n, device=device))


def _query_window(x, knots, last, degree):
    rank = x.ndim - 1
    indices = _support_indices(knots.shape[:-1], rank, x.device)
    query = x.detach()
    if knots.ndim == 1:
        span = torch.searchsorted(knots.contiguous(), query.contiguous(), right=True) - 1
    else:
        n = knots.shape[-1] - degree - 1
        span = torch.full_like(x, degree, dtype=torch.long)
        upper = torch.full_like(span, n)
        for _ in range((n - degree - 1).bit_length()):
            mid = (span + upper) // 2
            right = knots[indices + (mid[..., None],)].squeeze(-1) <= query
            span = torch.where(right, mid, span)
            upper = torch.where(right, upper, mid)
    span = torch.minimum(span.clamp_min(degree), last[..., None])
    columns = span[..., None] - degree + torch.arange(degree + 1, device=x.device)
    offsets = span[..., None] + torch.arange(1 - degree, degree + 1, device=x.device)
    return columns, knots[indices + (offsets,)]


def _query_basis(x, window, degree, order, valid):
    dummy = (torch.arange(2 * degree, device=x.device) >= degree).to(x.dtype)
    window = torch.where(valid[..., None], window, dummy)
    x = x[..., None]
    return local_rows(x, window, degree, order, zero=0 * x.tanh(), cat=torch.cat, stack=torch.stack)
