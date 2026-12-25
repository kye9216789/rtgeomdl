from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pytest

import rtgeomdl as rg
import rtgeomdl._core as core_mod

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_compliance_module():
    script_path = REPO_ROOT / "scripts" / "check_design_compliance.py"
    spec = importlib.util.spec_from_file_location("check_design_compliance", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_sample_curve() -> rg.NurbsCurve:
    ctrlpts = np.array(
        [[0.0, 0.0], [1.0, 2.0], [2.0, -1.0], [3.0, 0.0]],
        dtype=np.float64,
    )
    knots = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    return rg.NurbsCurve(3, ctrlpts, knots)


def _make_minimal_workspace(root: Path) -> None:
    (root / "DESIGN.md").write_text(
        "<!-- design-ranks:begin -->\n"
        "error: 0\n"
        "linalg: 2\n"
        "curve: 3\n"
        "<!-- design-ranks:end -->\n",
        encoding="utf-8",
    )
    (root / "Cargo.toml").write_text(
        '[profile.release]\nstrip = "none"\n',
        encoding="utf-8",
    )
    (root / "pyproject.toml").write_text(
        "[tool.maturin]\n",
        encoding="utf-8",
    )
    core_src = root / "crates" / "rtgeomdl-core" / "src"
    core_src.mkdir(parents=True, exist_ok=True)
    (core_src / "lib.rs").write_text("#![forbid(unsafe_code)]\n", encoding="utf-8")
    (core_src / "error.rs").write_text(
        "#[non_exhaustive]\npub enum NurbsError { Empty }\n",
        encoding="utf-8",
    )
    (core_src / "linalg.rs").write_text("pub fn ok() {}\n", encoding="utf-8")
    (core_src / "curve.rs").write_text("pub fn eval() {}\n", encoding="utf-8")

    py_src = root / "crates" / "rtgeomdl-py" / "src"
    py_src.mkdir(parents=True, exist_ok=True)
    (py_src / "convert.rs").write_text(
        "pub(crate) fn as_c_slice_1d<'a>(arr: &'a PyReadonlyArray1<'_, f64>) -> Result<&'a [f64], ()> {\n"
        "    if !arr.is_c_contiguous() { return Err(()); }\n"
        "    arr.as_slice().map_err(|_| ())\n"
        "}\n"
        "pub(crate) fn as_c_slice_2d<'a>(arr: &'a PyReadonlyArray2<'_, f64>) -> Result<&'a [f64], ()> {\n"
        "    if !arr.is_c_contiguous() { return Err(()); }\n"
        "    arr.as_slice().map_err(|_| ())\n"
        "}\n"
        "pub(crate) fn as_c_slice_3d<'a>(arr: &'a PyReadonlyArray3<'_, f64>) -> Result<&'a [f64], ()> {\n"
        "    if !arr.is_c_contiguous() { return Err(()); }\n"
        "    arr.as_slice().map_err(|_| ())\n"
        "}\n",
        encoding="utf-8",
    )
    (py_src / "lib.rs").write_text("mod convert;\n", encoding="utf-8")


def test_projection_results_are_read_only_and_batch_has_repr():
    curve = _make_sample_curve()
    target = np.array([1.5, 0.5], dtype=np.float64)
    res = curve.project_point(target)

    assert not res.point.flags.writeable
    with pytest.raises(ValueError):
        res.point[0] = 0.0

    targets = np.array([[0.2, 0.1], [1.5, 0.5], [2.8, -0.2]], dtype=np.float64)
    batch = curve.project_points_batch(targets)

    assert len(batch) == 3
    assert "BatchProjection" in repr(batch)
    assert "3" in repr(batch)

    for arr in (batch.params, batch.points, batch.distances, batch.iterations, batch.converged):
        assert not arr.flags.writeable

    with pytest.raises(ValueError):
        batch.params[0] = 0.5
    with pytest.raises(ValueError):
        batch.points[0, 0] = 0.5
    with pytest.raises(ValueError):
        batch.distances[0] = 0.5
    with pytest.raises(ValueError):
        batch.iterations[0] = 1
    with pytest.raises(ValueError):
        batch.converged[0] = False


def test_nurbs_exception_hierarchy_and_variant_mapping():
    assert issubclass(rg.NurbsError, ValueError)
    for exc_cls in (
        rg.DomainError,
        rg.SingularSystemError,
        rg.ConvergenceError,
        rg.UnsupportedRationalError,
    ):
        assert issubclass(exc_cls, rg.NurbsError)
        assert issubclass(exc_cls, ValueError)

    curve = _make_sample_curve()

    with pytest.raises(rg.DomainError) as exc_info:
        curve.eval(2.0)
    assert isinstance(exc_info.value, ValueError)

    with pytest.raises(rg.DomainError):
        curve.param_at_length(-1.0)

    with pytest.raises(rg.SingularSystemError) as exc_info:
        rg.solve_tridiagonal(
            np.array([0.0], dtype=np.float64),
            np.array([0.0, 0.0], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            np.array([[1.0], [1.0]], dtype=np.float64),
        )
    assert isinstance(exc_info.value, ValueError)

    cubic = rg.NurbsCurve(
        3,
        np.array([[0.0, 0.0], [1.0, 3.0], [2.0, -3.0], [3.0, 0.0]], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64),
    )
    with pytest.raises(rg.ConvergenceError) as exc_info:
        cubic.degree_reduce(tol=1e-12)
    assert isinstance(exc_info.value, ValueError)

    circle = rg.make_nurbs_circle(
        np.array([0.0, 0.0], dtype=np.float64),
        np.array([1.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0], dtype=np.float64),
        1.0,
    )
    with pytest.raises(rg.UnsupportedRationalError) as exc_info:
        circle.derivative_curve(1)
    assert isinstance(exc_info.value, ValueError)

    with pytest.raises(rg.NurbsError) as exc_info:
        rg.NurbsCurve(
            3,
            np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], dtype=np.float64),
            np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64),
        )
    assert type(exc_info.value) is rg.NurbsError
    assert isinstance(exc_info.value, ValueError)


def test_api_symmetries_eval_ders_batch_side_and_tolerance_options():
    ctrlpts = np.array(
        [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0], [4.0, 0.0]],
        dtype=np.float64,
    )
    knots = np.array([0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
    kink_curve = rg.NurbsCurve(2, ctrlpts, knots)

    us = np.array([0.25, 0.5, 0.75], dtype=np.float64)
    left_batch = kink_curve.eval_ders_batch(us, 2, side="left")
    right_batch = kink_curve.eval_ders_batch(us, 2, side="right")

    assert left_batch.shape == (3, 3, 2)
    assert right_batch.shape == (3, 3, 2)
    # Quadratic Bernstein halves over spans of width 1/2. The second
    # derivative is constant and the two tangent limits at 1/2 differ.
    left_expected = [
        [[1, 0.5], [4, 0], [0, -16]],
        [[2, 0], [4, -4], [0, -16]],
        [[3, 0.5], [4, 0], [0, -16]],
    ]
    right_expected = np.array(left_expected)
    right_expected[1, 1] = [4, 4]
    np.testing.assert_allclose(left_batch, left_expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(right_batch, right_expected, atol=1e-12, rtol=0)
    for idx, u in enumerate(us):
        for side, expected in (("left", left_expected), ("right", right_expected)):
            np.testing.assert_allclose(
                kink_curve.eval_ders(float(u), 2, side=side), expected[idx],
                atol=1e-12, rtol=0,
            )

    t = np.linspace(0.0, np.pi, 40)
    pts = np.column_stack([t, np.sin(t)])
    fit_res = rg.approximate_curve_to_tolerance(
        pts,
        degree=3,
        max_error=1e-2,
        smoothing_lambda=1e-6,
        param_correct_iters=1,
    )
    assert fit_res.max_error <= 1e-2 + 1e-9

    c1 = _make_sample_curve()
    # Distinct geometry, degree and an interior knot, on a different domain.
    # The quadratic is the line (2 + 2t, 3 - 2t).
    c2 = rg.NurbsCurve(
        2, np.array([[2., 3.], [3., 2.], [4., 1.]]),
        np.array([-1., -1., -1., 3., 3., 3.]),
    ).insert_knot(0.0)
    compat = rg.make_compatible((c1, c2))
    assert len(compat) == 2
    t = np.linspace(0.0, 1.0, 33)
    q = 1.0 - t
    expected_c1 = np.column_stack((3 * t, 6 * q**2 * t - 3 * q * t**2))
    expected_c2 = np.column_stack((2 + 2 * t, 3 - 2 * t))
    for curve, expected in zip(compat, (expected_c1, expected_c2), strict=True):
        assert curve.degree == 3 and curve.domain == (0.0, 1.0)
        np.testing.assert_array_equal(curve.knots, [0.] * 4 + [0.25] * 2 + [1.] * 4)
        np.testing.assert_allclose(curve.eval_batch(t), expected, atol=1e-12, rtol=0)


def test_stub_runtime_and_all_ast_parity():
    stub_path = REPO_ROOT / "python" / "rtgeomdl" / "_core.pyi"
    tree = ast.parse(stub_path.read_text(encoding="utf-8"), filename=str(stub_path))

    stub_public: set[str] = set()
    stub_private: set[str] = set()
    for node in tree.body:
        names: list[str] = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.append(node.target.id)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.append(target.id)
        for name in names:
            if name == "__version__" or not name.startswith("_"):
                stub_public.add(name)
            else:
                stub_private.add(name)

    runtime_public = {
        name for name in dir(core_mod) if name == "__version__" or not name.startswith("_")
    }

    py_helper_public: set[str] = set()
    for py_mod_name in ("interop.py", "adapters.py"):
        py_mod_path = REPO_ROOT / "python" / "rtgeomdl" / py_mod_name
        if py_mod_path.exists():
            py_tree = ast.parse(py_mod_path.read_text(encoding="utf-8"), filename=str(py_mod_path))
            for node in py_tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if not node.name.startswith("_"):
                        py_helper_public.add(node.name)

    assert stub_public == runtime_public
    assert set(rg.__all__) == runtime_public | py_helper_public
    assert {
        "_SideLiteral",
        "_ParamMethodLiteral",
        "_TangentMethodLiteral",
        "_ConicTypeLiteral",
        "_RationalStrategyLiteral",
        "_ReparamModeLiteral",
    }.issubset(stub_private)


@pytest.mark.requires_capability("local_checker")
def test_compliance_script_on_synthetic_fixtures(tmp_path: Path):
    if not (REPO_ROOT / "scripts" / "check_design_compliance.py").exists():
        pytest.skip("local design compliance checker not present")
    compliance = _load_compliance_module()

    _make_minimal_workspace(tmp_path)
    assert compliance.check_workspace(tmp_path) == []

    bad_gil_file = tmp_path / "crates" / "rtgeomdl-py" / "src" / "bad_gil.rs"
    bad_gil_file.write_text(
        "fn wrapper() {\n"
        "    let _ = core_fit_rational_curve(1);\n"
        "    let _ = core_make_compatible(1);\n"
        "    let _ = core_parameterize_grid(1);\n"
        "    let _ = self.inner.arc_length(0.0, 1.0, 1e-10);\n"
        "    let _ = self.inner.param_at_length(0.5, 1e-10);\n"
        "}\n",
        encoding="utf-8",
    )
    gil_violations = [
        v for v in compliance.check_workspace(tmp_path) if v["rule"] == "py_gil_detach"
    ]
    assert len(gil_violations) == 5

    bad_gil_file.write_text(
        "fn wrapper(py: Python<'_>) {\n"
        "    let _ = py.detach(|| core_fit_rational_curve(1));\n"
        "    let _ = py.detach(|| core_make_compatible(1));\n"
        "    let _ = py.detach(|| core_parameterize_grid(1));\n"
        "    let _ = py.detach(|| self.inner.arc_length(0.0, 1.0, 1e-10));\n"
        "    let _ = py.detach(|| self.inner.param_at_length(0.5, 1e-10));\n"
        "}\n",
        encoding="utf-8",
    )
    assert compliance.check_workspace(tmp_path) == []

    curve_file = tmp_path / "crates" / "rtgeomdl-core" / "src" / "curve.rs"
    curve_file.write_text(
        "use rayon::prelude::*;\n"
        "pub fn bad(xs: &[f64]) {\n"
        "    let _ = xs.par_iter().map(|x| solve(LinalgPar::Threads(2), *x));\n"
        "}\n",
        encoding="utf-8",
    )
    par_violations = [
        v for v in compliance.check_workspace(tmp_path) if v["rule"] == "no_nested_rayon_faer"
    ]
    assert len(par_violations) == 1

    curve_file.write_text(
        "use rayon::prelude::*;\n"
        "pub fn ok(xs: &[f64]) {\n"
        "    let _ = xs.par_iter().map(|x| solve(LinalgPar::Seq, *x));\n"
        "}\n",
        encoding="utf-8",
    )
    assert compliance.check_workspace(tmp_path) == []


def test_out_buffer_parameter_and_guards():
    c = _make_sample_curve()
    u = np.linspace(0.0, 1.0, 32, dtype=np.float64)
    ref = c.eval_batch(u)
    buf = np.empty_like(ref)
    ret = c.eval_batch(u, out=buf)
    assert ret is buf
    np.testing.assert_array_equal(buf, ref)

    ref_d = c.eval_ders_batch(u, 2)
    buf_d = np.empty_like(ref_d)
    ret_d = c.eval_ders_batch(u, 2, out=buf_d)
    assert ret_d is buf_d
    np.testing.assert_array_equal(buf_d, ref_d)

    ro = np.empty_like(ref)
    ro.setflags(write=False)
    with pytest.raises(ValueError):
        c.eval_batch(u, out=ro)

    f_order = np.asfortranarray(np.empty_like(ref))
    with pytest.raises(ValueError):
        c.eval_batch(u, out=f_order)

    wrong_shape = np.empty((16, 2), dtype=np.float64)
    with pytest.raises(ValueError):
        c.eval_batch(u, out=wrong_shape)

    ug, vg = np.meshgrid(np.linspace(0.0, 1.0, 4), np.linspace(0.0, 1.0, 4), indexing="ij")
    scp = np.ascontiguousarray(np.stack([ug, vg, ug * vg], axis=-1), dtype=np.float64)
    kv = rg.generate_uniform_knots(3, 4)
    s = rg.NurbsSurface(3, 3, scp, kv, kv)
    us = np.linspace(0.0, 1.0, 10, dtype=np.float64)
    vs = np.linspace(0.0, 1.0, 10, dtype=np.float64)
    s_ref = s.eval_batch(us, vs)
    s_buf = np.empty_like(s_ref)
    assert s.eval_batch(us, vs, out=s_buf) is s_buf
    np.testing.assert_array_equal(s_buf, s_ref)

    g_ref = s.eval_grid(us, vs)
    g_buf = np.empty_like(g_ref)
    assert s.eval_grid(us, vs, out=g_buf) is g_buf
    np.testing.assert_array_equal(g_buf, g_ref)
    with pytest.raises(ValueError):
        s.eval_grid(us, vs, out=np.asfortranarray(g_buf))
