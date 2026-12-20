"""Lazy-import mesh adapters for ``trimesh``, ``pyvista``, and ``meshio``.

Each adapter accepts either a pre-tessellated :class:`rtgeomdl.TriangleMesh` or
a :class:`rtgeomdl.NurbsSurface` directly (performing uniform tessellation by
default, or chord-adaptive tessellation when ``chord_tol`` is provided).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rtgeomdl._core import NurbsSurface, TriangleMesh


def _resolve_mesh(
    mesh_or_surface: TriangleMesh | NurbsSurface,
    nu: int,
    nv: int,
    chord_tol: float | None,
    max_depth: int,
) -> TriangleMesh:
    if isinstance(mesh_or_surface, TriangleMesh):
        return mesh_or_surface
    if isinstance(mesh_or_surface, NurbsSurface):
        if chord_tol is not None:
            return mesh_or_surface.tessellate_adaptive(chord_tol=chord_tol, max_depth=max_depth)
        return mesh_or_surface.tessellate_uniform(nu=nu, nv=nv)
    raise TypeError(
        f"expected TriangleMesh or NurbsSurface, got {type(mesh_or_surface).__name__}"
    )


def to_trimesh(
    mesh_or_surface: TriangleMesh | NurbsSurface,
    *,
    nu: int = 16,
    nv: int = 16,
    chord_tol: float | None = None,
    max_depth: int = 6,
    process: bool = False,
) -> Any:
    """Convert a ``TriangleMesh`` or ``NurbsSurface`` to a ``trimesh.Trimesh``.

    Requires ``trimesh`` (included in ``pip install "rtgeomdl[mesh]"``).

    Parameters
    ----------
    mesh_or_surface : TriangleMesh or NurbsSurface
        Tessellated mesh or surface to tessellate on demand.
    nu : int, default=16
        U-grid vertex count for uniform tessellation when ``chord_tol is None``.
    nv : int, default=16
        V-grid vertex count for uniform tessellation when ``chord_tol is None``.
    chord_tol : float, optional
        If provided for a ``NurbsSurface``, uses ``tessellate_adaptive`` with
        this chord tolerance instead of uniform tessellation.
    max_depth : int, default=6
        Maximum quadtree subdivision depth for adaptive tessellation.
    process : bool, default=False
        Passed to ``trimesh.Trimesh(..., process=process)``.

    Returns
    -------
    trimesh.Trimesh
        Triangle mesh populated with vertices, faces, and vertex normals.

    Raises
    ------
    ImportError
        If ``trimesh`` is not installed.
    TypeError
        If ``mesh_or_surface`` is neither ``TriangleMesh`` nor ``NurbsSurface``.
    """
    try:
        import trimesh
    except ImportError as exc:
        raise ImportError("trimesh is required for to_trimesh") from exc
    mesh = _resolve_mesh(mesh_or_surface, nu, nv, chord_tol, max_depth)
    return trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float64),
        faces=np.asarray(mesh.faces, dtype=np.int64),
        vertex_normals=np.asarray(mesh.normals, dtype=np.float64),
        process=process,
    )


def to_pyvista(
    mesh_or_surface: TriangleMesh | NurbsSurface,
    *,
    nu: int = 16,
    nv: int = 16,
    chord_tol: float | None = None,
    max_depth: int = 6,
) -> Any:
    """Convert a ``TriangleMesh`` or ``NurbsSurface`` to a ``pyvista.PolyData``.

    Requires ``pyvista`` installed separately (``pip install pyvista``; not
    included in the ``rtgeomdl[mesh]`` extra).

    Parameters
    ----------
    mesh_or_surface : TriangleMesh or NurbsSurface
        Tessellated mesh or surface to tessellate on demand.
    nu : int, default=16
        U-grid vertex count for uniform tessellation when ``chord_tol is None``.
    nv : int, default=16
        V-grid vertex count for uniform tessellation when ``chord_tol is None``.
    chord_tol : float, optional
        Chord tolerance for adaptive tessellation when given a ``NurbsSurface``.
    max_depth : int, default=6
        Maximum subdivision depth for adaptive tessellation.

    Returns
    -------
    pyvista.PolyData
        Surface mesh with ``Normals`` and ``UV`` point-data arrays attached.

    Raises
    ------
    ImportError
        If ``pyvista`` is not installed.
    TypeError
        If ``mesh_or_surface`` is neither ``TriangleMesh`` nor ``NurbsSurface``.
    """
    try:
        import pyvista as pv
    except ImportError as exc:
        raise ImportError("pyvista is required for to_pyvista") from exc
    mesh = _resolve_mesh(mesh_or_surface, nu, nv, chord_tol, max_depth)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) == 0:
        vtk_faces = np.empty(0, dtype=np.int64)
    else:
        prefix = np.full((len(faces), 1), 3, dtype=np.int64)
        vtk_faces = np.hstack([prefix, faces]).ravel()
    poly = pv.PolyData(verts, vtk_faces)
    poly.point_data["Normals"] = np.asarray(mesh.normals, dtype=np.float64)
    poly.point_data["UV"] = np.asarray(mesh.uvs, dtype=np.float64)
    return poly


def to_meshio(
    mesh_or_surface: TriangleMesh | NurbsSurface,
    *,
    nu: int = 16,
    nv: int = 16,
    chord_tol: float | None = None,
    max_depth: int = 6,
) -> Any:
    """Convert a ``TriangleMesh`` or ``NurbsSurface`` to a ``meshio.Mesh``.

    Requires ``meshio`` (included in ``pip install "rtgeomdl[mesh]"``).

    Parameters
    ----------
    mesh_or_surface : TriangleMesh or NurbsSurface
        Tessellated mesh or surface to tessellate on demand.
    nu : int, default=16
        U-grid vertex count for uniform tessellation when ``chord_tol is None``.
    nv : int, default=16
        V-grid vertex count for uniform tessellation when ``chord_tol is None``.
    chord_tol : float, optional
        Chord tolerance for adaptive tessellation when given a ``NurbsSurface``.
    max_depth : int, default=6
        Maximum subdivision depth for adaptive tessellation.

    Returns
    -------
    meshio.Mesh
        Triangle cell mesh with ``normals`` and ``uv`` point data.

    Raises
    ------
    ImportError
        If ``meshio`` is not installed.
    TypeError
        If ``mesh_or_surface`` is neither ``TriangleMesh`` nor ``NurbsSurface``.
    """
    try:
        import meshio
    except ImportError as exc:
        raise ImportError("meshio is required for to_meshio") from exc
    mesh = _resolve_mesh(mesh_or_surface, nu, nv, chord_tol, max_depth)
    return meshio.Mesh(
        points=np.asarray(mesh.vertices, dtype=np.float64),
        cells=[("triangle", np.asarray(mesh.faces, dtype=np.int64))],
        point_data={
            "normals": np.asarray(mesh.normals, dtype=np.float64),
            "uv": np.asarray(mesh.uvs, dtype=np.float64),
        },
    )
