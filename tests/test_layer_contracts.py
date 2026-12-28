"""Exercise the public CI entry point on disposable source trees."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def source_copy(tmp_path):
    for folder in ("scripts", "crates", "python", "docs"):
        shutil.copytree(
            ROOT / folder,
            tmp_path / folder,
            ignore=shutil.ignore_patterns("*.so", "*.pyd", "__pycache__", "target"),
        )
    for name in ("Cargo.toml", "pyproject.toml"):
        shutil.copy(ROOT / name, tmp_path)
    return tmp_path


def run_checker(root):
    return subprocess.run(
        [sys.executable, "scripts/check_source.py"], cwd=root, text=True, capture_output=True
    )


@pytest.mark.parametrize(
    ("path", "addition", "diagnostic"),
    [
        (
            "crates/rtgeomdl-core/Cargo.toml",
            '\n[target.\'cfg(unix)\'.dependencies]\nffi = { package="pyo3", version="0.30" }',
            "pyo3",
        ),
        (
            "crates/rtgeomdl-core/src/basis.rs",
            "use crate::{curve::NurbsCurve as C, error::NurbsError};",
            "basis -> curve",
        ),
        ("crates/rtgeomdl-core/src/knot.rs", "use crate::NurbsSurface;", "knot -> surface"),
        ("crates/rtgeomdl-core/src/curve/mod.rs", "use rtgeomdl_py as ffi;", "rtgeomdl_py"),
        (
            "python/rtgeomdl/_diff_common.py",
            "def late():\n    from . import torch as backend",
            "torch",
        ),
        ("crates/rtgeomdl-py/src/lib.rs", "use faer::Mat;", "faer"),
        ("python/rtgeomdl/torch/extra.py", "from ..jax import eval_curve", "jax"),
        ("python/rtgeomdl/jax/extra.py", "import torch as t", "torch"),
        ("python/rtgeomdl/torch/extra.py", "import rtgeomdl.optim", "optim"),
        (
            "python/rtgeomdl/torch/__init__.py",
            "def new_op(): pass\n__all__.append('new_op')",
            "new_op",
        ),
        (
            "crates/rtgeomdl-core/src/basis.rs",
            "use crate as engine; fn inspect(_: &engine::NurbsSurface) {}",
            "basis -> surface",
        ),
        ("python/rtgeomdl/torch/__init__.py", "another_name = eval_curve", "another_name"),
        (
            "python/rtgeomdl/torch/__init__.py",
            "if True:\n    from .ops_eval import eval_curve as another_name",
            "another_name",
        ),
        (
            "python/rtgeomdl/torch/_other.py",
            'from importlib import import_module as load\nload("rtgeomdl.jax")',
            "jax",
        ),
        ("python/rtgeomdl/_other.py", '__import__("rtgeomdl", fromlist=["torch"])', "torch"),
    ],
)
def test_reverse_edge_or_unclassified_export(source_copy, path, addition, diagnostic):
    with (source_copy / path).open("a") as out:
        out.write(f"\n{addition}\n")
    result = run_checker(source_copy)
    assert result.returncode != 0, path
    assert diagnostic in result.stderr, result.stderr


def test_new_literal_export_needs_location(source_copy):
    package = source_copy / "python/rtgeomdl/jax/__init__.py"
    package.write_text(
        package.read_text().replace("__all__ = [", 'def fresh(): pass\n__all__ = ["fresh",')
    )
    result = run_checker(source_copy)
    assert result.returncode and "unclassified" in result.stderr and "fresh" in result.stderr


def test_bridge_mislabeled_as_framework(source_copy):
    index = source_copy / "docs/api/index.md"
    index.write_text(index.read_text().replace("| Host bridge |", "| Framework |", 1))
    result = run_checker(source_copy)
    assert result.returncode and "requires Host bridge" in result.stderr


@pytest.mark.parametrize("framework", ["torch", "jax"])
@pytest.mark.parametrize(
    "expected,wrong",
    [("Conditional dispatch", "Host bridge"), ("Host bridge", "Conditional dispatch")],
)
def test_dispatch_contract(source_copy, framework, expected, wrong):
    index = source_copy / "docs/api/index.md"
    prefix = f"| `rtgeomdl.{framework}` | "
    index.write_text(index.read_text().replace(prefix + expected, prefix + wrong))
    result = run_checker(source_copy)
    assert result.returncode and f"requires {expected}" in result.stderr


def test_internal_move_and_non_dependencies(source_copy):
    # A planner can move inside the adapter. Comments and strings are not imports.
    helper = source_copy / "python/rtgeomdl/torch/_alternate_plan.py"
    helper.write_text("from .. import _diff_common\n# import jax\nmessage = 'import jax'\n")
    rust = source_copy / "crates/rtgeomdl-core/src/basis.rs"
    with rust.open("a") as out:
        out.write('\n/* use crate::curve; */ const NOTE: &str = r#"use pyo3::Python;"#;\n')
    result = run_checker(source_copy)
    assert result.returncode == 0, result.stderr


def test_public_source_contracts():
    subprocess.run([sys.executable, "scripts/check_source.py"], cwd=ROOT, check=True)


def test_torch_fixed_and_dynamic_host_boundary(monkeypatch):
    """Observe NumPy conversion after setup, without claiming GPU residency."""
    torch = pytest.importorskip("torch")
    import rtgeomdl.torch as api

    knots = [0.0, 0.0, 1.0, 1.0]
    layer = api.NurbsCurveLayer(knots, 1, [0.25])
    p = torch.tensor([[0.0, 0.0], [4.0, 8.0]], dtype=torch.float64, requires_grad=True)
    u = p.new_tensor([0.25])
    original = torch.Tensor.numpy
    conversions = []

    def observe(tensor, *args, **kwargs):
        conversions.append(tensor.device.type)
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "numpy", observe)
    for dynamic in (False, True):
        conversions.clear()
        y = api.eval_curve(u, p, knots, 1) if dynamic else layer(p)
        assert ("cpu" in conversions) == dynamic
        conversions.clear()
        (grad,) = torch.autograd.grad(y.sum(), p)
        assert ("cpu" in conversions) == dynamic
        torch.testing.assert_close(y, p.new_tensor([[1.0, 2.0]]))
        torch.testing.assert_close(grad, p.new_tensor([[0.75, 0.75], [0.25, 0.25]]))


def test_jax_fixed_and_dynamic_host_boundary():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    import rtgeomdl.jax as api

    knots = [0.0, 0.0, 1.0, 1.0]
    fixed = api.make_curve_eval_fn(knots, 1, [0.25])
    p = jnp.array([[0.0, 0.0], [4.0, 8.0]])
    for dynamic in (False, True):

        def loss(ctrl):
            y = api.eval_curve(jnp.array([0.25]), ctrl, knots, 1) if dynamic else fixed(ctrl)
            return y.sum()

        value_grad = jax.value_and_grad(loss)
        assert ("pure_callback" in str(jax.make_jaxpr(value_grad)(p))) == dynamic
        value, grad = jax.jit(value_grad)(p)
        assert float(value) == 3.0
        assert grad.tolist() == [[0.75, 0.75], [0.25, 0.25]]


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_projection_broadcast_contract(framework):
    import numpy as np

    if framework == "torch":
        torch = pytest.importorskip("torch")
        import rtgeomdl.torch as api

        array = torch.as_tensor
    else:
        pytest.importorskip("jax")
        import jax.numpy as jnp
        import rtgeomdl.jax as api

        array = jnp.asarray

    # Two target batches against three horizontal lines, each with a unique foot.
    knots = [0.0, 0.0, 1.0, 1.0]
    controls = np.array([[[0.0, y], [1.0, y]] for y in (0.0, 1.0, 2.0)])[None]
    targets = np.array([[[[0.25, 3.0]]], [[[0.75, 4.0]]]])
    for batch in (2, 0):
        args = array(targets[:batch]), array(controls), knots, 1
        params, points, distances = api.project_curve(*args)
        expected = targets[:batch, :, :, 1] - controls[:, :, :1, 1]
        np.testing.assert_allclose(distances, expected)
        np.testing.assert_allclose(api.project_curve_distance(*args), expected)
        np.testing.assert_allclose(
            params, np.broadcast_to(targets[:batch, :, :, 0], expected.shape)
        )
        assert points.shape == (*expected.shape, 2)


@pytest.mark.parametrize("source,valid", [("basis.rs", False), ("exchange.rs", True)])
def test_reexport_destination(source_copy, source, valid):
    src = source_copy / "crates/rtgeomdl-core/src"
    with (src / "lib.rs").open("a") as out:
        out.write("\npub use surface::{NurbsSurface as Sheet};\n")
    with (src / source).open("a") as out:
        out.write("\nfn consume(_: &crate::Sheet) {}\n")
    result = run_checker(source_copy)
    assert (result.returncode == 0) == valid, result.stderr
    if not valid:
        assert "basis -> surface" in result.stderr


@pytest.mark.parametrize(
    "definition,location,valid",
    [
        ("", "Host bridge", False),
        ("other = eval_curve", "Framework", False),
        ("other = eval_curve", "Host bridge", False),
        ("other = eval_curve", "Conditional dispatch", True),
        ("from .ops_eval import eval_curve as other", "Conditional", False),
        ("from .ops_eval import eval_curve as other", "Conditional dispatch", True),
    ],
)
def test_alias_contract(source_copy, definition, location, valid):
    package = source_copy / "python/rtgeomdl/torch/__init__.py"
    package.write_text(
        package.read_text().replace("__all__ = [", f'{definition}\n__all__ = ["other",')
    )
    index = source_copy / "docs/api/index.md"
    marker = "<!-- execution:end -->"
    index.write_text(
        index.read_text().replace(marker, f"| `rtgeomdl.torch` | {location} | `other` |\n{marker}")
    )
    result = run_checker(source_copy)
    assert (result.returncode == 0) == valid, result.stderr
    if not valid:
        assert "other" in result.stderr


def test_runtime_exports_exist():
    import importlib

    pytest.importorskip("torch")
    pytest.importorskip("jax")
    import runpy

    checker = runpy.run_path(str(ROOT / "scripts/check_layers.py"))
    locations = checker["execution_locations"](ROOT)
    for package_name, documented in locations.items():
        package = importlib.import_module(package_name)
        assert set(package.__all__) == set(documented)
        aliases = {}
        for name, location in documented.items():
            assert hasattr(package, name), f"{package_name}.{name}"
            value = getattr(package, name)
            if callable(value):
                previous = aliases.setdefault(id(value), (name, location))
                assert previous[1] == location, f"{package_name}: {previous[0]} and {name}"


@pytest.mark.parametrize("source,valid", [("basis.rs", False), ("exchange.rs", True)])
@pytest.mark.parametrize("root", ["crate", "super"])
def test_multihop_root_reexport(source_copy, source, valid, root):
    src = source_copy / "crates/rtgeomdl-core/src"
    with (src / "lib.rs").open("a") as out:
        # Reverse declaration order so lookup cannot rely on a single forward pass.
        out.write(
            "\npub use self::Intermediate as Sheet;\npub use crate::NurbsSurface as Intermediate;\n"
        )
    with (src / source).open("a") as out:
        out.write(f"\nuse {root} as geometry;\nfn inspect(_: &geometry::Sheet) {{}}\n")
    result = run_checker(source_copy)
    assert (result.returncode == 0) == valid, result.stderr
    if not valid:
        assert "basis -> surface" in result.stderr


def test_root_reexport_cycle_is_reported(source_copy):
    lib = source_copy / "crates/rtgeomdl-core/src/lib.rs"
    with lib.open("a") as out:
        out.write("\npub use crate::Second as First;\npub use crate::First as Second;\n")
    result = run_checker(source_copy)
    assert result.returncode and "re-export cycle" in result.stderr


@pytest.mark.parametrize(
    "call,valid",
    [
        ('il.import_module(".jax", "rtgeomdl")', False),
        ('il.import_module(name=".jax", package="rtgeomdl")', False),
        ('il.import_module("..jax", package="rtgeomdl.torch")', False),
        ('il.import_module(".torch", package="rtgeomdl")', True),
        ('il.import_module("._diff_common", "rtgeomdl")', True),
    ],
)
def test_explicit_import_package(source_copy, call, valid):
    helper = source_copy / "python/rtgeomdl/torch/_alternate.py"
    helper.write_text(f"import importlib as il\nbackend = {call}\n")
    result = run_checker(source_copy)
    assert (result.returncode == 0) == valid, result.stderr
    if not valid:
        assert "torch -> rtgeomdl.jax" in result.stderr
