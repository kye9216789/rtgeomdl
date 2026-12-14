from __future__ import annotations

from collections.abc import Sequence
import math
import numpy as np
import rtgeomdl
from rtgeomdl.compat import BSpline


class Curve(BSpline.Curve):
    def __init__(self) -> None:
        super().__init__()
        self._weights: list[float] | None = None

    def _sync_from_rtgeomdl(self, crv: rtgeomdl.NurbsCurve) -> None:
        self._degree = int(crv.degree)
        self._ctrlpts = crv.ctrlpts.tolist()
        self._knotvector = crv.knots.tolist()
        if crv.weights is not None:
            self._weights = crv.weights.tolist()
            self._core = crv
        else:
            self._weights = [1.0] * crv.num_ctrlpts
            self._core = None
        self._evalpts = None

    @property
    def rational(self) -> bool:
        return True

    @property
    def ctrlpts(self) -> list[list[float]]:
        return [list(pt) for pt in self._ctrlpts]

    @ctrlpts.setter
    def ctrlpts(self, value: Sequence[Sequence[float]]) -> None:
        pts = [[float(c) for c in pt] for pt in value]
        if pts:
            dim = len(pts[0])
            if dim == 0 or any(len(pt) != dim for pt in pts):
                raise ValueError("all control points must share a positive dimension")
        self._ctrlpts = pts
        if self._weights is None or len(self._weights) != len(pts):
            self._weights = [1.0] * len(pts)
        self._invalidate()

    @property
    def weights(self) -> list[float]:
        if self._weights is None:
            return [1.0] * len(self._ctrlpts)
        return list(self._weights)

    @weights.setter
    def weights(self, value: Sequence[float]) -> None:
        ws = [float(w) for w in value]
        if self._ctrlpts and len(ws) != len(self._ctrlpts):
            raise ValueError("weights length must match number of control points")
        self._weights = ws
        self._invalidate()

    @property
    def ctrlptsw(self) -> list[list[float]]:
        ws = self.weights
        return [[c * w for c in pt] + [w] for pt, w in zip(self._ctrlpts, ws)]

    @ctrlptsw.setter
    def ctrlptsw(self, value: Sequence[Sequence[float]]) -> None:
        pts: list[list[float]] = []
        ws: list[float] = []
        dim: int | None = None
        for pw in value:
            row = [float(v) for v in pw]
            if len(row) < 2:
                raise ValueError("homogeneous control point must have at least 2 coordinates")
            w = row[-1]
            if not math.isfinite(w) or w <= 0.0:
                raise ValueError("control point weight must be finite and positive")
            cur_dim = len(row) - 1
            if dim is None:
                dim = cur_dim
            elif cur_dim != dim:
                raise ValueError("all homogeneous control points must share a dimension")
            pts.append([c / w for c in row[:-1]])
            ws.append(w)
        self._ctrlpts = pts
        self._weights = ws
        self._invalidate()

    def to_rtgeomdl(self) -> rtgeomdl.NurbsCurve:
        if self._core is not None:
            return self._core
        if not self._ctrlpts:
            raise ValueError("control points are not set")
        if not self._knotvector:
            raise ValueError("knot vector is not set")
        ctrlpts_arr = np.ascontiguousarray(self._ctrlpts, dtype=np.float64)
        knots_arr = np.ascontiguousarray(self._knotvector, dtype=np.float64)
        weights_arr = np.ascontiguousarray(self.weights, dtype=np.float64)
        self._core = rtgeomdl.NurbsCurve(
            self._degree,
            ctrlpts_arr,
            knots_arr,
            weights_arr,
        )
        return self._core


__all__ = ["Curve"]
