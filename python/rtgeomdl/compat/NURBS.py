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


class Surface(BSpline.Surface):
    def __init__(self) -> None:
        super().__init__()
        self._weights: list[float] | None = None

    def _sync_from_rtgeomdl(self, srf: rtgeomdl.NurbsSurface) -> None:
        self._degree_u = int(srf.degree_u)
        self._degree_v = int(srf.degree_v)
        self._ctrlpts_size_u = int(srf.num_ctrlpts_u)
        self._ctrlpts_size_v = int(srf.num_ctrlpts_v)
        self._ctrlpts = srf.ctrlpts.reshape(-1, srf.dim).tolist()
        self._knotvector_u = srf.knots_u.tolist()
        self._knotvector_v = srf.knots_v.tolist()
        if srf.weights is not None:
            self._weights = srf.weights.reshape(-1).tolist()
            self._core = srf
        else:
            self._weights = [1.0] * (self._ctrlpts_size_u * self._ctrlpts_size_v)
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
        BSpline.Surface.ctrlpts.fset(self, value)
        if self._weights is None or len(self._weights) != len(self._ctrlpts):
            self._weights = [1.0] * len(self._ctrlpts)

    @property
    def ctrlpts2d(self) -> list[list[list[float]]]:
        return BSpline.Surface.ctrlpts2d.fget(self)

    @ctrlpts2d.setter
    def ctrlpts2d(self, value: Sequence[Sequence[Sequence[float]]]) -> None:
        BSpline.Surface.ctrlpts2d.fset(self, value)
        if self._weights is None or len(self._weights) != len(self._ctrlpts):
            self._weights = [1.0] * len(self._ctrlpts)

    @property
    def weights(self) -> list[float]:
        if self._weights is None:
            return [1.0] * len(self._ctrlpts)
        return list(self._weights)

    @weights.setter
    def weights(self, value: Sequence[float] | Sequence[Sequence[float]]) -> None:
        if len(value) > 0 and isinstance(value[0], (list, tuple, np.ndarray)):
            ws = [float(w) for row in value for w in row]
        else:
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

    def to_rtgeomdl(self) -> rtgeomdl.NurbsSurface:
        if self._core is not None:
            return self._core
        if not self._ctrlpts:
            raise ValueError("control points are not set")
        nu = self._ctrlpts_size_u
        nv = self._ctrlpts_size_v
        if nu <= 0 or nv <= 0 or len(self._ctrlpts) != nu * nv:
            raise ValueError("ctrlpts length must equal ctrlpts_size_u * ctrlpts_size_v")
        if not self._knotvector_u or not self._knotvector_v:
            raise ValueError("knot vectors are not set")
        ws = self.weights
        if len(ws) != nu * nv:
            raise ValueError("weights length must equal ctrlpts_size_u * ctrlpts_size_v")
        dim = len(self._ctrlpts[0])
        ctrlpts_arr = np.ascontiguousarray(self._ctrlpts, dtype=np.float64).reshape(nu, nv, dim)
        knots_u_arr = np.ascontiguousarray(self._knotvector_u, dtype=np.float64)
        knots_v_arr = np.ascontiguousarray(self._knotvector_v, dtype=np.float64)
        weights_arr = np.ascontiguousarray(ws, dtype=np.float64).reshape(nu, nv)
        self._core = rtgeomdl.NurbsSurface(
            self._degree_u,
            self._degree_v,
            ctrlpts_arr,
            knots_u_arr,
            knots_v_arr,
            weights_arr,
        )
        return self._core


__all__ = ["Curve", "Surface"]
