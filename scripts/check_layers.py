"""Public, dependency-free checks of source edges and the API execution table.

These checks see explicit paths and imports, not macro expansion, method
resolution, runtime plugin loading, or device transfers.
"""

import ast
from importlib.util import resolve_name
from pathlib import Path
import re
import tomllib


# A rank belongs to a responsibility, including files split below its module.
RANKS = {
    name: rank
    for rank, group in enumerate(
        (
            "error",
            "basis knot param quad bezier roots parallel simd",
            "homog linalg",
            "curve",
            "curve_ops",
            "query",
            "conics",
            "fitting",
            "fitting::interpolate fitting::reduce",
            "fitting::approximate fitting::local",
            "fitting::rational",
            "surface",
            "surface_ops",
            "fitting::surface",
            "surface_construct modify diff",
            "exchange",
        )
    )
    for name in group.split()
}


def cargo_dependencies(root, package):
    workspace = tomllib.loads((root / "Cargo.toml").read_text())["workspace"]["dependencies"]
    manifest = root / "crates" / package / "Cargo.toml"
    data = tomllib.loads(manifest.read_text())
    for section in (data, *data.get("target", {}).values()):
        for kind in ("dependencies", "build-dependencies"):
            for alias, spec in section.get(kind, {}).items():
                if isinstance(spec, dict) and spec.get("workspace"):
                    spec = workspace[alias]
                yield spec.get("package", alias) if isinstance(spec, dict) else alias


def use_paths(tokens, prefix=()):
    """Expand grouped Rust imports, preserving the source path before aliases."""
    path = prefix
    for token in tokens:
        if token == "{":
            yield from use_paths(tokens, path)
            path = prefix
        elif token in (",", "}", ";"):
            if path != prefix:
                yield path
            if token != ",":
                return
            path = prefix
        elif token == "as":
            next(tokens)
        elif token != "::":
            path += (token,)


def production_tokens(tokens):
    """Exclude conventional inline test modules, respecting nested braces."""
    it = iter(tokens)
    for token in it:
        if token == "mod":
            name = next(it)
            if name == "tests":
                if next(it) == "{":
                    depth = 1
                    while depth:
                        item = next(it)
                        depth += (item == "{") - (item == "}")
                continue
            yield token
            yield name
        else:
            yield token


def owner(path):
    for length in (2, 1):
        name = "::".join(path[:length])
        if name in RANKS:
            return name
    return None


def check_external_paths(file, tokens, forbidden):
    for i, token in enumerate(tokens):
        if token in forbidden and (
            tokens[i + 1 : i + 2] == ["::"] or (i and tokens[i - 1] in {"use", "crate"})
        ):
            raise ValueError(f"{file}: forbidden dependency {token}")


def check_rust(root, rust_tokens):
    forbidden = {"pyo3", "numpy", "rtgeomdl-py", "tch", "torch-sys"}
    for dep in cargo_dependencies(root, "rtgeomdl-core"):
        if dep in forbidden or dep.startswith("pyo3-"):
            raise ValueError(f"Rust core -> {dep}")
    bindings = set(cargo_dependencies(root, "rtgeomdl-py"))
    if bindings & {"faer", "tch", "torch-sys"}:
        raise ValueError("bindings must delegate math to core and frameworks to Python")
    if "rtgeomdl-core" not in bindings:
        raise ValueError("bindings must depend on rtgeomdl-core")

    for file in (root / "crates/rtgeomdl-py/src").rglob("*.rs"):
        tokens = [t for t, _ in rust_tokens(file.read_text())]
        check_external_paths(file, tokens, {"faer", "tch", "torch_sys"})

    src = root / "crates/rtgeomdl-core/src"
    exports = {}
    lib = iter(t for t, _ in rust_tokens((src / "lib.rs").read_text()))
    for token in lib:
        if token == "use":
            for path in use_paths(lib):
                exports[path[-1]] = owner(path)

    for file in src.rglob("*.rs"):
        if file.name == "tests.rs":
            continue
        module = file.relative_to(src).with_suffix("").parts
        if module[-1] == "mod":
            module = module[:-1]
        source = owner(module)
        if not source and module != ("lib",):
            raise ValueError(f"{file}: unranked core module")
        tokens = list(production_tokens(t for t, _ in rust_tokens(file.read_text())))
        check_external_paths(file, tokens, {"pyo3", "numpy", "rtgeomdl_py", "tch", "torch_sys"})
        for i, token in enumerate(tokens):
            if (
                not source
                or token not in {"crate", "super", "self"}
                or tokens[i + 1 : i + 2] != ["::"]
            ):
                continue
            if i and tokens[i - 1] == "::":
                continue
            # Imports may nest braces, while expression paths stop at punctuation.
            if i and tokens[i - 1] == "use":
                paths = use_paths(iter(tokens[i : tokens.index(";", i) + 1]))
            else:
                end = i + 1
                while end < len(tokens) and tokens[end] == "::":
                    end += 2
                paths = [tuple(tokens[i:end:2])]
            for path in paths:
                base = module
                while path and path[0] in {"crate", "super", "self"}:
                    if path[0] == "crate":
                        base = ()
                    elif path[0] == "super":
                        base = base[:-1]
                    path = path[1:]
                target = owner(base + path)
                if not base and path and not target:
                    target = exports.get(path[0])
                if target and target != source and RANKS[target] >= RANKS[source]:
                    raise ValueError(f"{file}: {source} -> {target}")


def imports(tree, package):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield f"{module}.{alias.name}"
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            arg = node.args[0]
            if (
                name in {"__import__", "import_module"}
                and isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
            ):
                yield resolve_name(arg.value, package)


def public_exports(tree, file):
    """Read package declarations without importing optional frameworks."""
    declarations = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets)
    ]
    if len(declarations) != 1:
        raise ValueError(f"{file}: declare a literal __all__")
    declaration = declarations[0]
    names = ast.literal_eval(declaration.value)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "__all__" and node not in declaration.targets:
            raise ValueError(
                f"{file}: dynamic export {file.read_text().splitlines()[node.lineno-1]}"
            )
    if not isinstance(names, (list, tuple)) or not all(isinstance(n, str) for n in names):
        raise ValueError(f"{file}: expected a literal list of export names")
    if len(set(names)) != len(names):
        raise ValueError(f"{file}: duplicate public export")
    # Catch accidental public definitions and re-exports omitted from __all__.
    public = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            public.add(node.name)
        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
            public.update(a.asname or a.name for a in node.names)
    missing = {name for name in public if not name.startswith("_")} - set(names)
    if missing:
        raise ValueError(f"{file}: unclassified public definitions {sorted(missing)}")
    return set(names)


def check_python(root):
    pkg = root / "python/rtgeomdl"
    exports = {}
    for file in pkg.rglob("*.py"):
        tree = ast.parse(file.read_bytes(), filename=str(file))
        parts = file.relative_to(pkg).parts
        package = ".".join(("rtgeomdl", *parts[:-1]))
        layer = parts[0] if len(parts) > 1 else "common"
        allowed = {"torch", "optim"} if layer == "optim" else {layer}
        for dep in imports(tree, package):
            target = dep.removeprefix("rtgeomdl.").split(".")[0]
            if target in {"torch", "jax", "optim", "triton", "jaxlib"}:
                target = {"triton": "torch", "jaxlib": "jax"}.get(target, target)
                if target not in allowed:
                    raise ValueError(f"{file}: {layer} -> {dep}")
        if file.name == "__init__.py" and not any(part.startswith("_") for part in parts[:-1]):
            exports[package] = public_exports(tree, file)
    return exports


def check_layers(root: Path, rust_tokens):
    check_rust(root, rust_tokens)
    exports = check_python(root)
    index = (root / "docs/api/index.md").read_text()
    _, begin, rest = index.partition("<!-- execution:start -->")
    table, end, _ = rest.partition("<!-- execution:end -->")
    if not begin or not end:
        raise ValueError("missing public execution table")
    seen = {}
    for line in table.splitlines():
        if not line.startswith("| `rtgeomdl"):
            continue
        package, location, symbols = (s.strip() for s in line.strip("|").split("|"))
        package = package.strip("`")
        if location not in {"Host", "Host bridge", "Host setup", "Conditional", "Framework"}:
            raise ValueError(f"unknown execution location: {line}")
        for name in re.findall(r"`(\w+)`", symbols):
            if package in {"rtgeomdl", "rtgeomdl.compat"} and location != "Host":
                raise ValueError(f"{package}.{name} requires Host")
            if package != "rtgeomdl" and name.startswith(("basis_matrix", "hodograph_matrix")):
                if location != "Host setup":
                    raise ValueError(f"{package}.{name} requires Host setup")
            elif package == "rtgeomdl.optim":
                expected = "Host" if name.endswith("Config") else "Conditional"
                if location != expected:
                    raise ValueError(f"{package}.{name} requires {expected}")
            if package in {"rtgeomdl.torch", "rtgeomdl.jax"}:
                if name.startswith(("eval_", "project_", "fit_")) and location != "Host bridge":
                    raise ValueError(f"{package}.{name} requires Host bridge")
                if name.startswith("make_") and location != "Framework":
                    raise ValueError(f"{package}.{name} requires Framework")
                if name.endswith("Layer") and location != "Conditional":
                    raise ValueError(f"{package}.{name} requires Conditional")
            declared = seen.setdefault(package, set())
            if name in declared:
                raise ValueError(f"duplicate location: {package}.{name}")
            declared.add(name)
    for package in exports.keys() | seen.keys():
        delta = exports.get(package, set()) ^ seen.get(package, set())
        if delta:
            raise ValueError(f"{package}: unclassified or stale public API {sorted(delta)}")
