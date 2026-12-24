from __future__ import annotations

import math
import sys
import types
from pathlib import Path

from geomdl import BSpline as GeomdlBSpline
from geomdl import NURBS as GeomdlNURBS
from geomdl import exchange as geomdl_exchange
import numpy as np
import pytest

import rtgeomdl as rg
from rtgeomdl.compat import BSpline as CompatBSpline
from rtgeomdl.compat import NURBS as CompatNURBS
from rtgeomdl.compat import exchange as compat_exchange


def _face_cross_products(triangles: np.ndarray) -> np.ndarray:
    return np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])


def _mesh_surface_area(mesh: rg.TriangleMesh) -> float:
    areas = 0.5 * np.linalg.norm(_face_cross_products(mesh.vertices[mesh.faces]), axis=1)
    assert np.isfinite(areas).all()
    return float(areas.sum())


def _make_sphere(radius: float = 2.0) -> rg.NurbsSurface:
    semicircle = rg.make_nurbs_circle(
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, -1.0]),
        np.array([1.0, 0.0, 0.0]),
        radius,
        0.0,
        math.pi,
    )
    return rg.make_revolved_surface(
        semicircle,
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        2.0 * math.pi,
    )


def _make_cylinder(radius: float = 1.5, height: float = 3.0) -> rg.NurbsSurface:
    line = rg.NurbsCurve(
        1,
        np.array([[radius, 0.0, 0.0], [radius, 0.0, height]], dtype=np.float64),
        np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64),
    )
    return rg.make_revolved_surface(
        line,
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        2.0 * math.pi,
    )


def _make_torus(major_r: float = 3.0, minor_r: float = 1.0) -> rg.NurbsSurface:
    profile = rg.make_nurbs_circle(
        np.array([major_r, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        minor_r,
        0.0,
        2.0 * math.pi,
    )
    return rg.make_revolved_surface(
        profile,
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        2.0 * math.pi,
    )


def test_tessellate_uniform_analytical_area_and_winding():
    cyl = _make_cylinder(radius=1.5, height=3.0)
    mesh = cyl.tessellate_uniform(nu=64, nv=10)
    assert mesh.vertices.shape == (64 * 10, 3)
    assert mesh.normals.shape == (64 * 10, 3)
    assert mesh.uvs.shape == (64 * 10, 2)
    assert mesh.faces.dtype == np.uint32
    assert mesh.num_vertices == 640
    assert mesh.num_faces == 2 * 63 * 9
    i00 = (10 * np.arange(63)[:, None] + np.arange(9)).ravel()
    lower = np.column_stack((i00, i00 + 10, i00 + 11))
    upper = np.column_stack((i00, i00 + 11, i00 + 1))
    np.testing.assert_array_equal(mesh.faces, np.stack((lower, upper), axis=1).reshape(-1, 3))

    expected_area = 2.0 * math.pi * 1.5 * 3.0
    assert abs(_mesh_surface_area(mesh) - expected_area) / expected_area < 2e-3

    v = mesh.vertices
    f = mesh.faces
    face_normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    face_normals /= np.linalg.norm(face_normals, axis=1, keepdims=True)
    avg_vert_normals = mesh.normals[f[:, 0]] + mesh.normals[f[:, 1]] + mesh.normals[f[:, 2]]
    dots = np.einsum("ij,ij->i", face_normals, avg_vert_normals)
    assert np.all(dots > 0.0)
    # Revolving an upward profile gives outward winding.
    face_centers = v[f].mean(axis=1)
    assert np.all(np.einsum("ij,ij->i", face_normals[:, :2], face_centers[:, :2]) > 0.0)

    sphere = _make_sphere(radius=2.0)
    s_mesh = sphere.tessellate_uniform(nu=49, nv=25)
    assert np.all(np.isfinite(s_mesh.vertices))
    assert np.all(np.isfinite(s_mesh.normals))
    expected_sphere_area = 4.0 * math.pi * 4.0
    assert abs(_mesh_surface_area(s_mesh) - expected_sphere_area) / expected_sphere_area < 5e-3


def test_tessellate_adaptive_chord_bound_and_flat_coarseness():
    plane = rg.make_bilinear_surface(
        np.array([0.0, 0.0, 0.0]),
        np.array([2.0, 0.0, 0.0]),
        np.array([0.0, 3.0, 0.0]),
        np.array([2.0, 3.0, 0.0]),
    )
    plane_mesh = plane.tessellate_adaptive(chord_tol=1e-4, max_depth=6)
    assert plane_mesh.num_vertices == 9
    assert abs(_mesh_surface_area(plane_mesh) - 6.0) < 1e-12
    plane_cross = _face_cross_products(plane_mesh.vertices[plane_mesh.faces])
    assert np.all(plane_cross[:, 2] > 0)

    major_r = 3.0
    torus = _make_torus(major_r=major_r, minor_r=1.0)
    chord_tol = 2e-2
    mesh = torus.tessellate_adaptive(chord_tol=chord_tol, max_depth=6)
    expected_torus_area = 4.0 * (math.pi**2) * 3.0 * 1.0
    assert abs(_mesh_surface_area(mesh) - expected_torus_area) / expected_torus_area < 2e-2

    uvs = mesh.uvs
    verts = mesh.vertices
    faces = mesh.faces
    triangles = verts[faces]
    centers = triangles.mean(axis=1)
    rho = np.hypot(centers[:, 0], centers[:, 1])
    assert np.all(np.isfinite(rho) & (rho > 0))
    # The vector from the torus centerline to each face center points outward.
    outward = centers.copy()
    outward[:, :2] *= (1 - major_r / rho)[:, None]
    signed = np.einsum("ij,ij->i", _face_cross_products(triangles), outward)
    assert np.all(np.isfinite(signed) & (signed > 0))
    # Probe the linear triangle interpolant at matched UVs, including its
    # diagonal and other edges. These samples give no global error bound.
    for barycentric in ([1 / 3] * 3, [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]):
        uv = barycentric @ uvs[faces]
        interpolated = barycentric @ triangles
        true_pts = torus.eval_batch(uv[:, 0].copy(), uv[:, 1].copy())
        deviations = np.linalg.norm(true_pts - interpolated, axis=1)
        assert np.isfinite(deviations).all()
        max_dev = float(deviations.max())
        assert max_dev <= chord_tol, (barycentric, max_dev)

    with pytest.raises(rg.NurbsError):
        torus.tessellate_uniform(1, 4)
    with pytest.raises(rg.NurbsError):
        torus.tessellate_adaptive(0.0, 4)


def test_compat_json_roundtrip_parity_with_geomdl(tmp_path: Path):
    g_crv = GeomdlNURBS.Curve()
    g_crv.degree = 2
    g_crv.ctrlptsw = [
        [1.0, 0.0, 0.0, 1.0],
        [math.sqrt(2.0) / 2.0, math.sqrt(2.0) / 2.0, 0.0, math.sqrt(2.0) / 2.0],
        [0.0, 1.0, 0.0, 1.0],
    ]
    g_crv.knotvector = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]

    crv_json = tmp_path / "geomdl_curve.json"
    geomdl_exchange.export_json(g_crv, str(crv_json))

    imported_curves = compat_exchange.import_json(crv_json)
    assert len(imported_curves) == 1
    assert isinstance(imported_curves[0], CompatNURBS.Curve)

    u = np.linspace(0.0, 1.0, 25, dtype=np.float64)
    rt_pts = imported_curves[0].to_rtgeomdl().eval_batch(u)
    g_pts = np.array([g_crv.evaluate_single(float(t)) for t in u], dtype=np.float64)
    np.testing.assert_allclose(rt_pts, g_pts, atol=1e-12, rtol=0)

    reexported_json = tmp_path / "rt_curve.json"
    compat_exchange.export_json(imported_curves[0].to_rtgeomdl(), reexported_json)
    g_reimported = geomdl_exchange.import_json(str(reexported_json))
    assert len(g_reimported) == 1
    g_back_pts = np.array([g_reimported[0].evaluate_single(float(t)) for t in u], dtype=np.float64)
    np.testing.assert_allclose(g_back_pts, g_pts, atol=1e-12, rtol=0)

    g_surf = GeomdlBSpline.Surface()
    g_surf.degree_u = 2
    g_surf.degree_v = 2
    g_surf.ctrlpts2d = [
        [[0.0, 0.0, 0.0], [0.0, 1.0, 0.5], [0.0, 2.0, 0.0]],
        [[1.0, 0.0, 0.4], [1.0, 1.0, 1.2], [1.0, 2.0, 0.3]],
        [[2.0, 0.0, 0.0], [2.0, 1.0, 0.6], [2.0, 2.0, 0.1]],
    ]
    g_surf.knotvector_u = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    g_surf.knotvector_v = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]

    g_rat = GeomdlNURBS.Surface()
    g_rat.degree_u, g_rat.degree_v = 1, 2
    controls = np.asarray(g_surf.ctrlpts2d, dtype=float)[:2, :, :3]
    weights = np.array([[1.0, 0.75, 1.5], [1.25, 2.0, 0.5]])
    homogeneous = np.concatenate(
        (controls * weights[..., None], weights[..., None]), axis=-1,
    )
    g_rat.set_ctrlpts(homogeneous.reshape(-1, 4).tolist(), 2, 3)
    g_rat.knotvector_u = [0.0, 0.0, 1.0, 1.0]
    g_rat.knotvector_v = g_surf.knotvector_v

    us = np.linspace(0.0, 1.0, 7, dtype=np.float64)
    vs = np.linspace(0.0, 1.0, 9, dtype=np.float64)
    for original, compat_type in ((g_surf, CompatBSpline.Surface), (g_rat, CompatNURBS.Surface)):
        surf_json = tmp_path / "geomdl_surf.json"
        geomdl_exchange.export_json(original, str(surf_json))
        imported_surfs = compat_exchange.import_json(surf_json)
        assert len(imported_surfs) == 1
        assert isinstance(imported_surfs[0], compat_type)

        native = imported_surfs[0].to_rtgeomdl()
        assert (native.degree_u, native.degree_v) == (original.degree_u, original.degree_v)
        assert native.ctrlpts.shape[:2] == (original.ctrlpts_size_u, original.ctrlpts_size_v)
        np.testing.assert_array_equal(native.knots_u, original.knotvector_u)
        np.testing.assert_array_equal(native.knots_v, original.knotvector_v)
        if original is g_rat:
            np.testing.assert_array_equal(native.weights, weights)
        g_grid = np.array(
            [[original.evaluate_single((float(ui), float(vi))) for vi in vs] for ui in us]
        )
        np.testing.assert_allclose(native.eval_grid(us, vs), g_grid, atol=1e-12, rtol=0)

        rt_surf_json = tmp_path / "rt_surf.json"
        compat_exchange.export_json(native, rt_surf_json)
        g_surf_back, = geomdl_exchange.import_json(str(rt_surf_json))
        g_grid_back = np.array(
            [[g_surf_back.evaluate_single((float(ui), float(vi))) for vi in vs] for ui in us]
        )
        np.testing.assert_allclose(g_grid_back, g_grid, atol=1e-12, rtol=0)


def test_mesh_adapters_trimesh_pyvista_meshio(monkeypatch: pytest.MonkeyPatch):
    cyl = _make_cylinder()
    mesh = cyl.tessellate_uniform(nu=6, nv=12)

    fake_trimesh = types.ModuleType("trimesh")

    class FakeTrimesh:
        def __init__(self, vertices, faces, vertex_normals, process):
            self.vertices = vertices
            self.faces = faces
            self.vertex_normals = vertex_normals
            self.process = process

    fake_trimesh.Trimesh = FakeTrimesh
    monkeypatch.setitem(sys.modules, "trimesh", fake_trimesh)
    tm = rg.to_trimesh(mesh)
    np.testing.assert_array_equal(tm.vertices, mesh.vertices)
    np.testing.assert_array_equal(tm.faces, mesh.faces)
    np.testing.assert_array_equal(tm.vertex_normals, mesh.normals)
    assert tm.process is False

    fake_pv = types.ModuleType("pyvista")

    class FakePolyData:
        def __init__(self, vertices, faces):
            self.vertices = vertices
            self.faces = faces
            self.point_data = {}

    fake_pv.PolyData = FakePolyData
    monkeypatch.setitem(sys.modules, "pyvista", fake_pv)
    pv_poly = rg.to_pyvista(cyl, nu=6, nv=12)
    np.testing.assert_array_equal(pv_poly.vertices, mesh.vertices)
    cells = pv_poly.faces.reshape(mesh.num_faces, 4)
    np.testing.assert_array_equal(cells[:, 0], np.full(mesh.num_faces, 3))
    np.testing.assert_array_equal(cells[:, 1:], mesh.faces)
    np.testing.assert_array_equal(pv_poly.point_data["Normals"], mesh.normals)
    np.testing.assert_array_equal(pv_poly.point_data["UV"], mesh.uvs)

    fake_meshio = types.ModuleType("meshio")

    class FakeMesh:
        def __init__(self, points, cells, point_data):
            self.points = points
            self.cells = cells
            self.point_data = point_data

    fake_meshio.Mesh = FakeMesh
    monkeypatch.setitem(sys.modules, "meshio", fake_meshio)
    mi = rg.to_meshio(cyl, chord_tol=0.1, max_depth=3)
    assert mi.cells[0][0] == "triangle"
    adaptive = cyl.tessellate_adaptive(chord_tol=0.1, max_depth=3)
    np.testing.assert_array_equal(mi.points, adaptive.vertices)
    np.testing.assert_array_equal(mi.cells[0][1], adaptive.faces)
    np.testing.assert_array_equal(mi.point_data["normals"], adaptive.normals)
    np.testing.assert_array_equal(mi.point_data["uv"], adaptive.uvs)
