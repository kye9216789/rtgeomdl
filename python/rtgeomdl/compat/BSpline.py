from __future__ import annotations

from collections.abc import Sequence
import math
import numpy as np
import rtgeomdl


class Curve:
    def __init__(self) -> None:
        self._degree: int = 0
        self._ctrlpts: list[list[float]] = []
        self._knotvector: list[float] = []
        self._delta: float = 0.01
        self._core: rtgeomdl.NurbsCurve | None = None
        self._evalpts: list[list[float]] | None = None

    def _invalidate(self) -> None:
        self._core = None
        self._evalpts = None

    def _get_core(self) -> rtgeomdl.NurbsCurve:
        if self._core is None:
            self._core = self.to_rtgeomdl()
        return self._core

    def _sync_from_rtgeomdl(self, crv: rtgeomdl.NurbsCurve) -> None:
        if crv.is_rational:
            raise ValueError("rational NurbsCurve requires NURBS.Curve")
        self._degree = int(crv.degree)
        self._ctrlpts = crv.ctrlpts.tolist()
        self._knotvector = crv.knots.tolist()
        self._core = crv
        self._evalpts = None

    @property
    def rational(self) -> bool:
        return False

    @property
    def degree(self) -> int:
        return self._degree

    @degree.setter
    def degree(self, value: int) -> None:
        deg = int(value)
        if deg < 0:
            raise ValueError("degree must be non-negative")
        self._degree = deg
        self._invalidate()

    @property
    def order(self) -> int:
        return self._degree + 1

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
        self._invalidate()

    @property
    def ctrlpts_size(self) -> int:
        return len(self._ctrlpts)

    @property
    def knotvector(self) -> list[float]:
        return list(self._knotvector)

    @knotvector.setter
    def knotvector(self, value: Sequence[float]) -> None:
        self._knotvector = [float(k) for k in value]
        self._invalidate()

    @property
    def delta(self) -> float:
        return self._delta

    @delta.setter
    def delta(self, value: float) -> None:
        d = float(value)
        if not math.isfinite(d) or d <= 0.0 or d > 1.0:
            raise ValueError("delta must be finite and in (0, 1]")
        self._delta = d
        self._evalpts = None

    @property
    def sample_size(self) -> int:
        return max(2, int(round(1.0 / self._delta)) + 1)

    @sample_size.setter
    def sample_size(self, value: int) -> None:
        n = int(value)
        if n < 2:
            raise ValueError("sample_size must be >= 2")
        self._delta = 1.0 / float(n - 1)
        self._evalpts = None

    @property
    def dimension(self) -> int:
        return len(self._ctrlpts[0]) if self._ctrlpts else 0

    @property
    def domain(self) -> tuple[float, float]:
        return self._get_core().domain

    @property
    def bbox(self) -> list[list[float]]:
        aabb = self._get_core().hull_aabb()
        return [aabb.min.tolist(), aabb.max.tolist()]

    @property
    def evalpts(self) -> list[list[float]]:
        if self._evalpts is None:
            self.evaluate()
        assert self._evalpts is not None
        return self._evalpts

    def evaluate(
        self,
        start: float | None = None,
        stop: float | None = None,
    ) -> None:
        crv = self._get_core()
        u_min, u_max = crv.domain
        u_start = u_min if start is None else float(start)
        u_stop = u_max if stop is None else float(stop)
        if u_start > u_stop:
            raise ValueError("start must be <= stop")
        params = np.ascontiguousarray(
            np.linspace(u_start, u_stop, self.sample_size, dtype=np.float64),
            dtype=np.float64,
        )
        self._evalpts = crv.eval_batch(params).tolist()

    def evaluate_single(self, param: float) -> list[float]:
        return self._get_core().eval(float(param)).tolist()

    def evaluate_list(self, param_list: Sequence[float]) -> list[list[float]]:
        crv = self._get_core()
        params = np.ascontiguousarray(param_list, dtype=np.float64)
        if params.ndim != 1:
            raise ValueError("param_list must be a 1D sequence")
        if params.size == 0:
            return []
        return crv.eval_batch(params).tolist()

    def derivatives(self, u: float, order: int = 0) -> list[list[float]]:
        return self._get_core().eval_ders(float(u), int(order)).tolist()

    def tangent(
        self,
        u: float,
        normalize: bool = False,
    ) -> tuple[list[float], list[float]]:
        ders = self._get_core().eval_ders(float(u), 1)
        pt = ders[0].tolist()
        vec = ders[1]
        if normalize:
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec = vec / norm
        return (pt, vec.tolist())

    def to_rtgeomdl(self) -> rtgeomdl.NurbsCurve:
        if self._core is not None:
            return self._core
        if not self._ctrlpts:
            raise ValueError("control points are not set")
        if not self._knotvector:
            raise ValueError("knot vector is not set")
        ctrlpts_arr = np.ascontiguousarray(self._ctrlpts, dtype=np.float64)
        knots_arr = np.ascontiguousarray(self._knotvector, dtype=np.float64)
        self._core = rtgeomdl.NurbsCurve(self._degree, ctrlpts_arr, knots_arr)
        return self._core

    @classmethod
    def from_rtgeomdl(cls, crv: rtgeomdl.NurbsCurve) -> Curve:
        obj = cls()
        obj._sync_from_rtgeomdl(crv)
        return obj


__all__ = ["Curve"]
