"""Local values for changing parameters, with immutable per-device knot setup.

Device specialization of A2.1/A2.2. The canonical Rust CSR
entry point validates setup but cannot consume accelerator tensors. Keep
this private until dynamic validation and derivative dispatch are defined.
"""

import math
import operator

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

from rtgeomdl._core import basis_matrix_csr
from rtgeomdl.torch._common import _as_f64_1d, _snap_params_to_domain, _to_f64_numpy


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

    def checked(self, u: Tensor) -> tuple[Tensor, Tensor]:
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
        return self.trusted(u)

    def trusted(self, u: Tensor) -> tuple[Tensor, Tensor]:
        """Return (int64 columns, FP64 values), each (samples, degree + 1).

        Requires finite parameters inside the closed domain. Only metadata
        is checked here. No host validation, fallback, or knot upload.
        """
        self._check_metadata(u)
        p, k = self.degree, self._knots
        x = u.double().contiguous()
        first = torch.searchsorted(k[p + 1:self._stop], x, right=True)
        window = first[:, None] + self._offsets
        cols = window[:, :p + 1]
        local = k.index_select(0, window.flatten()).view(x.numel(), 2 * p + 1)
        x = x[:, None]
        values = torch.ones_like(x)
        zero = torch.zeros_like(x)
        for j in range(1, p + 1):
            lo = local[:, p + 1 - j:p + 1]
            hi = local[:, p + 1:p + 1 + j]
            # Every pair straddles the selected nonempty span, so hi > lo.
            # Scale only overflowing differences, preserving tiny spans.
            point = x
            if self._wide:
                wide = torch.isinf(hi - lo)
                lo = torch.where(wide, lo * 0.5, lo)
                hi = torch.where(wide, hi * 0.5, hi)
                point = torch.where(wide, x * 0.5, x)
            width = hi - lo
            left = values * ((hi - point) / width)
            right = values * ((point - lo) / width)
            values = torch.cat((left, zero), 1) + torch.cat((zero, right), 1)
        return cols, values
