"""Check the public Python calling convention against the shipped extension stub."""

import ast
import inspect
from pathlib import Path

import pytest

import rtgeomdl as rt

NEW_EXPORTS = (
    "CurveEvalBatchVjp",
    "ScatteredSurfaceFitResult",
    "SurfaceEvalBatchVjp",
    "curve_eval_ders_vjp_batch",
    "curve_eval_vjp_batch",
    "eval_ders_curves_batch",
    "eval_surfaces_batch",
    "eval_surfaces_grid_batch",
    "fit_rational_surface",
    "fit_scattered_surface",
    "hodograph_matrix",
    "hodograph_matrix_csr",
    "surface_eval_grid_vjp_batch",
    "surface_eval_vjp_batch",
)


@pytest.mark.parametrize("name", NEW_EXPORTS)
def test_public_help(name):
    assert name in rt.__all__
    assert inspect.getdoc(getattr(rt, name))


def _stub_callables():
    stub = Path(rt.__file__).with_name("_core.pyi")
    nodes = ast.parse(stub.read_text(encoding="utf-8")).body
    declared = {n.name for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    # hodograph_matrix is implemented in Python, outside the extension.
    assert set(NEW_EXPORTS) - declared == {"hodograph_matrix"}
    for node in nodes:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            yield node.name, node, getattr(rt._core, node.name)
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            cls = getattr(rt._core, node.name)
            for method in node.body:
                if not isinstance(method, ast.FunctionDef):
                    continue
                if method.name == "__init__":
                    yield node.name, method, cls
                elif not method.name.startswith("_"):
                    name = f"{node.name}.{method.name}"
                    decorators = {
                        d.id for d in method.decorator_list if isinstance(d, ast.Name)
                    }
                    descriptor = inspect.getattr_static(cls, method.name)
                    if "property" in decorators:
                        assert inspect.isdatadescriptor(descriptor), name
                    else:
                        assert not inspect.isdatadescriptor(descriptor), name
                        assert isinstance(descriptor, staticmethod) == ("staticmethod" in decorators), name
                        assert isinstance(descriptor, classmethod) == ("classmethod" in decorators), name
                        yield name, method, getattr(cls, method.name)


def test_core_signatures_match_stub():
    param = inspect.Parameter
    opaque_defaults = {
        ("make_nurbs_circle", "theta_end"),
        ("make_revolved_surface", "angle"),
    }
    for name, node, target in _stub_callables():
        args = node.args
        positional = args.posonlyargs + args.args
        assert not args.vararg and not args.kwarg, name
        defaults = (
            [None] * (len(positional) - len(args.defaults))
            + args.defaults
            + args.kw_defaults
        )
        kinds = (
            [param.POSITIONAL_ONLY] * len(args.posonlyargs)
            + [param.POSITIONAL_OR_KEYWORD] * len(args.args)
            + [param.KEYWORD_ONLY] * len(args.kwonlyargs)
        )
        expected = [
            (
                arg.arg,
                kind,
                param.empty if default is None else ast.literal_eval(default),
            )
            for arg, kind, default in zip(
                positional + args.kwonlyargs, kinds, defaults, strict=True
            )
            if arg.arg not in ("self", "cls")
        ]
        actual = [
            (p.name, p.kind, p.default)
            for p in inspect.signature(target).parameters.values()
            if p.name not in ("self", "cls")
        ]
        assert len(actual) == len(expected), name
        for (arg, kind, value), (stub_arg, stub_kind, default) in zip(
            actual, expected, strict=True
        ):
            assert (arg, kind) == (stub_arg, stub_kind), name
            assert (value is param.empty) == (default is param.empty), (name, arg)
            # These Rust angle expressions appear as Ellipsis in PyO3.
            if default is Ellipsis or (value is Ellipsis and (name, arg) in opaque_defaults):
                continue
            assert value == default, (name, arg)
