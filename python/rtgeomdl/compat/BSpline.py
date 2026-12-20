from __future__ import annotations

from collections.abc import Sequence
import math
import numpy as np
import rtgeomdl


_MAX_COMPAT_SAMPLE_SIZE = 10_000_000


def _validate_delta(value: float, name: str) -> float:
    d = float(value)
    if not math.isfinite(d) or d <= 0.0 or d > 1.0:
        raise ValueError(f"{name} must be finite and in (0, 1]")
    min_delta = 1.0 / float(_MAX_COMPAT_SAMPLE_SIZE - 1)
    if d < min_delta:
        raise ValueError(
            f"{name} is too small ({d}); sample_size would exceed {_MAX_COMPAT_SAMPLE_SIZE}"
        )
    return d


def _validate_sample_size(value: int, name: str) -> int:
    n = int(value)
    if n < 2 or n > _MAX_COMPAT_SAMPLE_SIZE:
        raise ValueError(f"{name} must be in [2, {_MAX_COMPAT_SAMPLE_SIZE}], got {n}")
    return n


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
        self._delta = _validate_delta(value, "delta")
        self._evalpts = None

    @property
    def sample_size(self) -> int:
        return max(2, int(round(1.0 / self._delta)) + 1)

    @sample_size.setter
    def sample_size(self, value: int) -> None:
        n = _validate_sample_size(value, "sample_size")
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
            max_abs = float(np.max(np.abs(vec))) if vec.size > 0 else 0.0
            if max_abs > 0.0 and math.isfinite(max_abs):
                scaled = vec / max_abs
                scaled_norm = float(np.linalg.norm(scaled))
                if scaled_norm > 0.0 and math.isfinite(scaled_norm):
                    vec = scaled / scaled_norm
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


class Surface:
    def __init__(self) -> None:
        self._degree_u: int = 0
        self._degree_v: int = 0
        self._ctrlpts: list[list[float]] = []
        self._ctrlpts_size_u: int = 0
        self._ctrlpts_size_v: int = 0
        self._knotvector_u: list[float] = []
        self._knotvector_v: list[float] = []
        self._delta_u: float = 0.05
        self._delta_v: float = 0.05
        self._core: rtgeomdl.NurbsSurface | None = None
        self._evalpts: list[list[float]] | None = None

    def _invalidate(self) -> None:
        self._core = None
        self._evalpts = None

    def _get_core(self) -> rtgeomdl.NurbsSurface:
        if self._core is None:
            self._core = self.to_rtgeomdl()
        return self._core

    def _sync_from_rtgeomdl(self, srf: rtgeomdl.NurbsSurface) -> None:
        if srf.is_rational:
            raise ValueError("rational NurbsSurface requires NURBS.Surface")
        self._degree_u = int(srf.degree_u)
        self._degree_v = int(srf.degree_v)
        self._ctrlpts_size_u = int(srf.num_ctrlpts_u)
        self._ctrlpts_size_v = int(srf.num_ctrlpts_v)
        self._ctrlpts = srf.ctrlpts.reshape(-1, srf.dim).tolist()
        self._knotvector_u = srf.knots_u.tolist()
        self._knotvector_v = srf.knots_v.tolist()
        self._core = srf
        self._evalpts = None

    @property
    def rational(self) -> bool:
        return False

    @property
    def degree_u(self) -> int:
        return self._degree_u

    @degree_u.setter
    def degree_u(self, value: int) -> None:
        deg = int(value)
        if deg < 0:
            raise ValueError("degree_u must be non-negative")
        self._degree_u = deg
        self._invalidate()

    @property
    def degree_v(self) -> int:
        return self._degree_v

    @degree_v.setter
    def degree_v(self, value: int) -> None:
        deg = int(value)
        if deg < 0:
            raise ValueError("degree_v must be non-negative")
        self._degree_v = deg
        self._invalidate()

    @property
    def order_u(self) -> int:
        return self._degree_u + 1

    @property
    def order_v(self) -> int:
        return self._degree_v + 1

    @property
    def ctrlpts_size_u(self) -> int:
        return self._ctrlpts_size_u

    @ctrlpts_size_u.setter
    def ctrlpts_size_u(self, value: int) -> None:
        size = int(value)
        if size < 0:
            raise ValueError("ctrlpts_size_u must be non-negative")
        self._ctrlpts_size_u = size
        self._invalidate()

    @property
    def ctrlpts_size_v(self) -> int:
        return self._ctrlpts_size_v

    @ctrlpts_size_v.setter
    def ctrlpts_size_v(self, value: int) -> None:
        size = int(value)
        if size < 0:
            raise ValueError("ctrlpts_size_v must be non-negative")
        self._ctrlpts_size_v = size
        self._invalidate()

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
    def ctrlpts2d(self) -> list[list[list[float]]]:
        nu = self._ctrlpts_size_u
        nv = self._ctrlpts_size_v
        if nu == 0 or nv == 0:
            return []
        if len(self._ctrlpts) != nu * nv:
            raise ValueError("ctrlpts length does not match ctrlpts_size_u * ctrlpts_size_v")
        return [
            [list(self._ctrlpts[i * nv + j]) for j in range(nv)]
            for i in range(nu)
        ]

    @ctrlpts2d.setter
    def ctrlpts2d(self, value: Sequence[Sequence[Sequence[float]]]) -> None:
        rows = [[[float(c) for c in pt] for pt in row] for row in value]
        if not rows or not rows[0]:
            self._ctrlpts = []
            self._ctrlpts_size_u = 0
            self._ctrlpts_size_v = 0
            self._invalidate()
            return
        nv = len(rows[0])
        if any(len(row) != nv for row in rows):
            raise ValueError("all rows in ctrlpts2d must have equal length")
        dim = len(rows[0][0])
        if dim == 0 or any(len(pt) != dim for row in rows for pt in row):
            raise ValueError("all control points must share a positive dimension")
        self._ctrlpts_size_u = len(rows)
        self._ctrlpts_size_v = nv
        self._ctrlpts = [pt for row in rows for pt in row]
        self._invalidate()

    def set_ctrlpts(
        self,
        ctrlpts: Sequence[Sequence[float]],
        size_u: int,
        size_v: int,
    ) -> None:
        self.ctrlpts_size_u = size_u
        self.ctrlpts_size_v = size_v
        self.ctrlpts = ctrlpts

    @property
    def knotvector_u(self) -> list[float]:
        return list(self._knotvector_u)

    @knotvector_u.setter
    def knotvector_u(self, value: Sequence[float]) -> None:
        self._knotvector_u = [float(k) for k in value]
        self._invalidate()

    @property
    def knotvector_v(self) -> list[float]:
        return list(self._knotvector_v)

    @knotvector_v.setter
    def knotvector_v(self, value: Sequence[float]) -> None:
        self._knotvector_v = [float(k) for k in value]
        self._invalidate()

    @property
    def delta_u(self) -> float:
        return self._delta_u

    @delta_u.setter
    def delta_u(self, value: float) -> None:
        self._delta_u = _validate_delta(value, "delta_u")
        self._evalpts = None

    @property
    def delta_v(self) -> float:
        return self._delta_v

    @delta_v.setter
    def delta_v(self, value: float) -> None:
        self._delta_v = _validate_delta(value, "delta_v")
        self._evalpts = None

    @property
    def delta(self) -> tuple[float, float]:
        return (self._delta_u, self._delta_v)

    @delta.setter
    def delta(self, value: float | Sequence[float]) -> None:
        if isinstance(value, (list, tuple, np.ndarray)):
            if len(value) != 2:
                raise ValueError("delta sequence must have length 2")
            self.delta_u = float(value[0])
            self.delta_v = float(value[1])
        else:
            d = float(value)
            self.delta_u = d
            self.delta_v = d

    @property
    def sample_size_u(self) -> int:
        return max(2, int(round(1.0 / self._delta_u)) + 1)

    @sample_size_u.setter
    def sample_size_u(self, value: int) -> None:
        n = _validate_sample_size(value, "sample_size_u")
        self._delta_u = 1.0 / float(n - 1)
        self._evalpts = None

    @property
    def sample_size_v(self) -> int:
        return max(2, int(round(1.0 / self._delta_v)) + 1)

    @sample_size_v.setter
    def sample_size_v(self, value: int) -> None:
        n = _validate_sample_size(value, "sample_size_v")
        self._delta_v = 1.0 / float(n - 1)
        self._evalpts = None

    @property
    def sample_size(self) -> tuple[int, int]:
        return (self.sample_size_u, self.sample_size_v)

    @sample_size.setter
    def sample_size(self, value: int | Sequence[int]) -> None:
        if isinstance(value, (list, tuple, np.ndarray)):
            if len(value) != 2:
                raise ValueError("sample_size sequence must have length 2")
            self.sample_size_u = int(value[0])
            self.sample_size_v = int(value[1])
        else:
            n = int(value)
            self.sample_size_u = n
            self.sample_size_v = n

    @property
    def dimension(self) -> int:
        return len(self._ctrlpts[0]) if self._ctrlpts else 0

    @property
    def domain(self) -> list[tuple[float, float]]:
        srf = self._get_core()
        return [srf.domain_u, srf.domain_v]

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
        start_u: float | None = None,
        stop_u: float | None = None,
        start_v: float | None = None,
        stop_v: float | None = None,
    ) -> None:
        srf = self._get_core()
        u_min, u_max = srf.domain_u
        v_min, v_max = srf.domain_v
        u0 = u_min if start_u is None else float(start_u)
        u1 = u_max if stop_u is None else float(stop_u)
        v0 = v_min if start_v is None else float(start_v)
        v1 = v_max if stop_v is None else float(stop_v)
        if u0 > u1 or v0 > v1:
            raise ValueError("start must be <= stop")
        us = np.ascontiguousarray(
            np.linspace(u0, u1, self.sample_size_u, dtype=np.float64),
            dtype=np.float64,
        )
        vs = np.ascontiguousarray(
            np.linspace(v0, v1, self.sample_size_v, dtype=np.float64),
            dtype=np.float64,
        )
        grid = srf.eval_grid(us, vs)
        self._evalpts = grid.reshape(-1, srf.dim).tolist()

    def evaluate_single(self, param: Sequence[float]) -> list[float]:
        if len(param) != 2:
            raise ValueError("param must be a (u, v) pair")
        return self._get_core().eval(float(param[0]), float(param[1])).tolist()

    def evaluate_list(self, param_list: Sequence[Sequence[float]]) -> list[list[float]]:
        srf = self._get_core()
        if len(param_list) == 0:
            return []
        params = np.ascontiguousarray(param_list, dtype=np.float64)
        if params.ndim != 2 or params.shape[1] != 2:
            raise ValueError("param_list must be a sequence of (u, v) pairs")
        us = np.ascontiguousarray(params[:, 0], dtype=np.float64)
        vs = np.ascontiguousarray(params[:, 1], dtype=np.float64)
        return srf.eval_batch(us, vs).tolist()

    def derivatives(self, u: float, v: float, order: int = 0) -> list[list[list[float]]]:
        ord_i = int(order)
        if ord_i < 0:
            raise ValueError("order must be non-negative")
        full = self._get_core().eval_ders(float(u), float(v), 2 * ord_i)
        return full[: ord_i + 1, : ord_i + 1, :].tolist()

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
        dim = len(self._ctrlpts[0])
        ctrlpts_arr = np.ascontiguousarray(self._ctrlpts, dtype=np.float64).reshape(nu, nv, dim)
        knots_u_arr = np.ascontiguousarray(self._knotvector_u, dtype=np.float64)
        knots_v_arr = np.ascontiguousarray(self._knotvector_v, dtype=np.float64)
        self._core = rtgeomdl.NurbsSurface(
            self._degree_u,
            self._degree_v,
            ctrlpts_arr,
            knots_u_arr,
            knots_v_arr,
        )
        return self._core

    @classmethod
    def from_rtgeomdl(cls, srf: rtgeomdl.NurbsSurface) -> Surface:
        obj = cls()
        obj._sync_from_rtgeomdl(srf)
        return obj


__all__ = ["Curve", "Surface"]
