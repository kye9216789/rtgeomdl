from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import numpy as np

import rtgeomdl
from rtgeomdl.compat import BSpline, NURBS

__all__ = ["export_json", "import_json"]


def _serialize_curve(obj: Any) -> dict[str, Any]:
    if isinstance(obj, rtgeomdl.NurbsCurve):
        core = obj
        delta = 0.01
    elif isinstance(obj, BSpline.Curve):
        core = obj.to_rtgeomdl()
        delta = float(obj.delta)
    else:
        raise TypeError(f"unsupported curve type for JSON export: {type(obj).__name__}")

    cp_block: dict[str, Any] = {"points": core.ctrlpts.tolist()}
    if core.is_rational and core.weights is not None:
        cp_block["weights"] = core.weights.tolist()

    return {
        "type": "spline",
        "rational": bool(core.is_rational),
        "dimension": int(core.dim),
        "degree": int(core.degree),
        "knotvector": core.knots.tolist(),
        "control_points": cp_block,
        "delta": delta,
    }


def _serialize_surface(obj: Any) -> dict[str, Any]:
    if isinstance(obj, rtgeomdl.NurbsSurface):
        core = obj
        delta = [0.05, 0.05]
    elif isinstance(obj, BSpline.Surface):
        core = obj.to_rtgeomdl()
        delta = [float(obj.delta_u), float(obj.delta_v)]
    else:
        raise TypeError(f"unsupported surface type for JSON export: {type(obj).__name__}")

    nu = int(core.num_ctrlpts_u)
    nv = int(core.num_ctrlpts_v)
    dim = int(core.dim)
    flat_pts = core.ctrlpts.reshape(nu * nv, dim).tolist()
    cp_block: dict[str, Any] = {"points": flat_pts}
    if core.is_rational and core.weights is not None:
        cp_block["weights"] = core.weights.reshape(nu * nv).tolist()

    return {
        "type": "spline",
        "rational": bool(core.is_rational),
        "dimension": dim,
        "degree_u": int(core.degree_u),
        "degree_v": int(core.degree_v),
        "knotvector_u": core.knots_u.tolist(),
        "knotvector_v": core.knots_v.tolist(),
        "size_u": nu,
        "size_v": nv,
        "control_points": cp_block,
        "delta": delta,
    }


def _is_curve(obj: Any) -> bool:
    return isinstance(obj, (rtgeomdl.NurbsCurve, BSpline.Curve))


def _is_surface(obj: Any) -> bool:
    return isinstance(obj, (rtgeomdl.NurbsSurface, BSpline.Surface))


def export_json(obj: Any, file_name: str | Path, **kwargs: Any) -> None:
    items = list(obj) if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)) else [obj]
    if not items:
        raise ValueError("export_json requires at least one curve or surface")

    if all(_is_curve(it) for it in items):
        shape_type = "curve"
        data = [_serialize_curve(it) for it in items]
    elif all(_is_surface(it) for it in items):
        shape_type = "surface"
        data = [_serialize_surface(it) for it in items]
    else:
        raise ValueError("export_json items must all be curves or all be surfaces")

    payload = {
        "shape": {
            "type": shape_type,
            "count": len(data),
            "data": data,
        }
    }
    indent = kwargs.get("indent", 4)
    Path(file_name).write_text(json.dumps(payload, indent=indent), encoding="utf-8")


def _deserialize_curve(entry: dict[str, Any]) -> BSpline.Curve:
    rational = bool(entry.get("rational", False))
    cp_block = entry["control_points"]
    points = cp_block["points"]
    if rational:
        weights = cp_block.get("weights")
        if weights is None:
            weights = [1.0] * len(points)
        crv: BSpline.Curve = NURBS.Curve()
        crv.degree = int(entry["degree"])
        crv.ctrlpts = points
        crv.weights = weights
    else:
        crv = BSpline.Curve()
        crv.degree = int(entry["degree"])
        crv.ctrlpts = points
    crv.knotvector = [float(k) for k in entry["knotvector"]]
    if "delta" in entry and entry["delta"] is not None:
        crv.delta = float(entry["delta"])
    return crv


def _deserialize_surface(entry: dict[str, Any]) -> BSpline.Surface:
    rational = bool(entry.get("rational", False))
    nu = int(entry["size_u"])
    nv = int(entry["size_v"])
    if nu <= 0 or nv <= 0:
        raise ValueError(f"surface size_u and size_v must be positive, got ({nu}, {nv})")
    cp_block = entry["control_points"]
    raw_pts = cp_block["points"]
    if not isinstance(raw_pts, Sequence) or len(raw_pts) == 0:
        raise ValueError("surface control_points.points must be a non-empty sequence")
    pts_raw = np.asarray(raw_pts, dtype=np.float64)
    if pts_raw.ndim != 2 or pts_raw.shape[0] != nu * nv or pts_raw.shape[1] == 0:
        raise ValueError(
            f"surface control_points.points must have shape ({nu * nv}, dim) with dim > 0, got {pts_raw.shape}"
        )
    pts_arr = pts_raw.reshape(nu, nv, pts_raw.shape[1])
    if rational:
        weights = cp_block.get("weights")
        if weights is None:
            w_arr = np.ones((nu, nv), dtype=np.float64)
        else:
            w_raw = np.asarray(weights, dtype=np.float64).reshape(-1)
            if w_raw.size != nu * nv:
                raise ValueError(
                    f"surface control_points.weights must have length {nu * nv}, got {w_raw.size}"
                )
            w_arr = w_raw.reshape(nu, nv)
        surf: BSpline.Surface = NURBS.Surface()
        surf.degree_u = int(entry["degree_u"])
        surf.degree_v = int(entry["degree_v"])
        surf.ctrlpts2d = pts_arr.tolist()
        surf.weights = w_arr.reshape(nu * nv).tolist()
    else:
        surf = BSpline.Surface()
        surf.degree_u = int(entry["degree_u"])
        surf.degree_v = int(entry["degree_v"])
        surf.ctrlpts2d = pts_arr.tolist()
    surf.knotvector_u = [float(k) for k in entry["knotvector_u"]]
    surf.knotvector_v = [float(k) for k in entry["knotvector_v"]]
    if "delta" in entry and entry["delta"] is not None:
        delta = entry["delta"]
        if isinstance(delta, Sequence) and len(delta) == 2:
            surf.delta = (float(delta[0]), float(delta[1]))
        else:
            surf.delta = float(delta)
    return surf


def import_json(file_name: str | Path) -> list[Any]:
    payload = json.loads(Path(file_name).read_text(encoding="utf-8"))
    shape = payload.get("shape")
    if not isinstance(shape, dict) or "type" not in shape or "data" not in shape:
        raise ValueError("invalid geomdl JSON structure: missing 'shape.type' or 'shape.data'")

    shape_type = str(shape["type"]).lower()
    entries = shape["data"]
    if shape_type == "curve":
        return [_deserialize_curve(entry) for entry in entries]
    if shape_type == "surface":
        return [_deserialize_surface(entry) for entry in entries]
    raise ValueError(f"unsupported geomdl JSON shape type: {shape_type!r}")
