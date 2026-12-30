"""Public, dependency-free checks of source edges and the API execution table.

These checks see explicit paths and imports, not macro expansion, method
resolution, runtime plugin loading, or device transfers.
"""

import ast
from importlib.util import resolve_name
from pathlib import Path
import re

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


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


def cargo_dependency_specs(root, package, *, include_dev=False):
    workspace = tomllib.loads((root / "Cargo.toml").read_text())["workspace"]["dependencies"]
    manifest = root / "crates" / package / "Cargo.toml"
    data = tomllib.loads(manifest.read_text())
    kinds = ["dependencies", "build-dependencies", "build_dependencies"]
    if include_dev:
        kinds.extend(["dev-dependencies", "dev_dependencies"])
    for section in (data, *data.get("target", {}).values()):
        for kind in kinds:
            for alias, spec in section.get(kind, {}).items():
                optional = isinstance(spec, dict) and spec.get("optional") is True
                if isinstance(spec, dict) and spec.get("workspace"):
                    spec = workspace[alias]
                name = spec.get("package", alias) if isinstance(spec, dict) else alias
                yield name, optional


def cargo_dependencies(root, package):
    return (name for name, _ in cargo_dependency_specs(root, package))


def use_paths(tokens, prefix=()):
    """Expand grouped Rust imports, preserving the source path before aliases."""
    path = prefix
    alias = None
    for token in tokens:
        if token == "{":
            yield from use_paths(tokens, path)
            path = prefix
        elif token in (",", "}", ";"):
            if path != prefix:
                yield path, alias or path[-1]
                alias = None
            if token != ",":
                return
            path = prefix
        elif token == "as":
            alias = next(tokens)
        elif token != "::":
            path += (token,)


def rust_imports(tokens):
    it = iter(tokens)
    for token in it:
        if token == "use":
            yield from use_paths(it)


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


def root_exports(tokens):
    """Resolve crate-root use destinations independently of declaration order."""
    paths = {}
    for path, destination in rust_imports(tokens):
        if path[0] in {"self", "crate"}:
            path = path[1:]
        paths[destination] = path

    resolved = {}
    for name, path in paths.items():
        visited = {name}
        while path and path[0] not in RANKS and path[0] in paths:
            alias = path[0]
            if alias in visited:
                raise ValueError(f"crate-root re-export cycle at {alias}")
            visited.add(alias)
            path = paths[alias] + path[1:]
        resolved[name] = path
    return resolved


def check_external_paths(file, tokens, forbidden):
    for i, token in enumerate(tokens):
        if token in forbidden and (
            tokens[i + 1 : i + 2] == ["::"] or (i and tokens[i - 1] in {"use", "crate"})
        ):
            raise ValueError(f"{file}: forbidden dependency {token}")


def check_basis(root, rust_tokens):
    crate = root / "crates/rtgeomdl-basis"
    manifest = tomllib.loads((crate / "Cargo.toml").read_text())
    if manifest.get("features", {}).get("default", []):
        raise ValueError("rtgeomdl-basis must have no default features")
    for name, optional in cargo_dependency_specs(root, "rtgeomdl-basis"):
        if not optional or name not in {"num-bigint", "num-integer"}:
            raise ValueError(f"rtgeomdl-basis permits only optional recovery dependencies: {name}")

    src = crate / "src"
    lib = [t for t, _ in rust_tokens((src / "lib.rs").read_text())]
    if lib[:8] != ["#", "!", "[", "forbid", "(", "unsafe_code", ")", "]"]:
        raise ValueError("rtgeomdl-basis must forbid unsafe code")
    error = " ".join(t for t, _ in rust_tokens((src / "error.rs").read_text()))
    if "# [ non_exhaustive ] pub enum BasisError {" not in error:
        raise ValueError("BasisError must remain non-exhaustive")
    for file in src.rglob("*.rs"):
        tokens = [t for t, _ in rust_tokens(file.read_text())]
        check_external_paths(file, tokens, {"faer", "pulp", "rayon", "pyo3"})


def check_wasm(root, rust_tokens):
    package = "rtgeomdl-wasm"
    relative = Path("crates") / package
    workspace = tomllib.loads((root / "Cargo.toml").read_text())["workspace"]
    if relative.as_posix() not in workspace.get("exclude", []) or any(
        relative.match(pattern) for pattern in workspace.get("members", [])
    ):
        raise ValueError(f"{package} must remain excluded from the workspace")
    for name, _ in cargo_dependency_specs(root, package, include_dev=True):
        if name not in {"rtgeomdl-core", "wasm-bindgen", "js-sys"}:
            raise ValueError(f"{package}: forbidden dependency {name}")
    for file in (root / relative / "src").rglob("*.rs"):
        if any(token == "unsafe" for token, _ in rust_tokens(file.read_text())):
            raise ValueError(f"{file}: unsafe code is forbidden")


def check_rust(root, rust_tokens):
    check_wasm(root, rust_tokens)
    check_basis(root, rust_tokens)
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
    lib = production_tokens(t for t, _ in rust_tokens((src / "lib.rs").read_text()))
    exports = root_exports(lib)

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
        roots = {"crate": (), "self": module, "super": module[:-1]}
        for path, alias in rust_imports(tokens):
            if len(path) == 1 and path[0] in roots:
                roots[alias] = roots[path[0]]
        for i, token in enumerate(tokens):
            if not source or token not in roots or tokens[i + 1 : i + 2] != ["::"]:
                continue
            if i and tokens[i - 1] == "::":
                continue
            if i and tokens[i - 1] == "use":
                paths = (path for path, _ in use_paths(iter(tokens[i : tokens.index(";", i) + 1])))
            else:
                end = i + 1
                while end < len(tokens) and tokens[end] == "::":
                    end += 2
                paths = [tuple(tokens[i:end:2])]
            for path in paths:
                base = module
                if path and path[0] in roots:
                    base = roots[path[0]]
                    path = path[1:]
                while path and path[0] in {"super", "self"}:
                    if path[0] == "super":
                        base = base[:-1]
                    path = path[1:]
                if not base and path and path[0] in exports:
                    path = exports[path[0]] + path[1:]
                target = owner(base + path)
                if target and target != source and RANKS[target] >= RANKS[source]:
                    raise ValueError(f"{file}: {source} -> {target}")


def imports(tree, package):
    loaders = {"__import__": "__import__"}
    modules = {"importlib": "importlib", "builtins": "builtins"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in {"importlib", "builtins"}:
                    modules[alias.asname or alias.name] = alias.name
                yield alias.name
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                if (module, alias.name) in {
                    ("importlib", "import_module"),
                    ("builtins", "__import__"),
                }:
                    loaders[alias.asname or alias.name] = alias.name
                yield f"{module}.{alias.name}"

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            loader = loaders.get(func.id)
        elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            loader = {
                "importlib.import_module": "import_module",
                "builtins.__import__": "__import__",
            }.get(f"{modules.get(func.value.id)}.{func.attr}")
        else:
            continue
        if not loader:
            continue
        keywords = {kw.arg: kw.value for kw in node.keywords}
        arg = node.args[0] if node.args else keywords.get("name")
        if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
            continue
        anchor = package
        if loader == "import_module" and arg.value.startswith("."):
            explicit = node.args[1] if len(node.args) > 1 else keywords.get("package")
            if isinstance(explicit, ast.Constant) and isinstance(explicit.value, str):
                anchor = explicit.value
        module = resolve_name(arg.value, anchor)
        yield module
        if loader == "__import__":
            items = next(
                (kw.value for kw in node.keywords if kw.arg == "fromlist"),
                node.args[3] if len(node.args) > 3 else None,
            )
            if isinstance(items, (ast.Tuple, ast.List)):
                for item in items.elts:
                    if isinstance(item, ast.Constant) and isinstance(item.value, str):
                        yield f"{module}.{item.value}"


def module_bindings(node):
    """Visit package-scope bindings, including conditional imports, without entering functions."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        yield node.name, node.name
    elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
        for alias in node.names:
            yield alias.asname or alias.name, alias.name
    elif isinstance(node, ast.Import):
        for alias in node.names:
            yield alias.asname or alias.name.split(".")[0], alias.name
    elif isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name) and node.value is not None:
                value = node.value
                source = (
                    value.id if isinstance(value, ast.Name) else getattr(value, "attr", target.id)
                )
                yield target.id, source
    else:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case)):
                yield from module_bindings(child)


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
    bindings = dict(module_bindings(tree))
    missing = {name for name in bindings if not name.startswith("_")} - set(names)
    if missing:
        raise ValueError(f"{file}: unclassified public definitions {sorted(missing)}")
    undefined = set(names) - bindings.keys()
    if undefined:
        raise ValueError(f"{file}: undefined exports {sorted(undefined)}")
    for name in names:
        seen = set()
        source = name
        while source in bindings and source not in seen:
            seen.add(source)
            source = bindings[source]
        bindings[name] = source
    return {name: bindings[name] for name in names}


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


FRAMEWORK_DISPATCH = {
    "BSplineBasis": "Framework",
    "BoundedControlPoints": "Framework",
    "ConvexControlPoints": "Framework",
    "MonotoneControlPoints": "Framework",
    "NurbsCurveBank": "Framework",
    "bspline_basis": "Framework",
    "eval_curve_bank": "Framework",
    "input_map": "Framework",
    "prepare_curve_knots": "Host setup",
    "eval_curve": "Conditional dispatch",
    "eval_curve_ders": "Conditional dispatch",
    "eval_surface": "Conditional dispatch",
    "eval_surface_grid": "Conditional dispatch",
    "fit_curve_lsq_with_plan": "Conditional dispatch",
    "fit_surface_lsq_with_plan": "Conditional dispatch",
    "project_curve": "Conditional dispatch",
    "project_curve_distance": "Conditional dispatch",
    "project_surface": "Conditional dispatch",
    "project_surface_distance": "Conditional dispatch",
    "fit_curve_lsq": "Host bridge",
    "fit_surface_lsq": "Host bridge",
}


def execution_locations(root: Path):
    exports = check_python(root)
    index = (root / "docs/api/index.md").read_text()
    bridge = re.search(r"^- \*\*Host bridge\*\*([^.]*)", index, re.M)
    if not bridge or not re.search(r"\bCPU\b", bridge[1]):
        raise ValueError("Host bridge description must identify CPU execution")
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
        if location not in {
            "Host", "Host bridge", "Host setup", "Conditional", "Conditional dispatch", "Framework"
        }:
            raise ValueError(f"unknown execution location: {line}")
        for name in re.findall(r"`(\w+)`", symbols):
            source = exports.get(package, {}).get(name, name)
            if package in {"rtgeomdl", "rtgeomdl.compat"} and location != "Host":
                raise ValueError(f"{package}.{name} requires Host")
            if package != "rtgeomdl" and source.startswith(("basis_matrix", "hodograph_matrix")):
                if location != "Host setup":
                    raise ValueError(f"{package}.{name} requires Host setup")
            elif package == "rtgeomdl.optim":
                expected = "Host" if source.endswith("Config") else "Conditional"
                if location != expected:
                    raise ValueError(f"{package}.{name} requires {expected}")
            if package in {"rtgeomdl.torch", "rtgeomdl.jax"}:
                if source in FRAMEWORK_DISPATCH or source.startswith(("eval_", "project_", "fit_")):
                    if source not in FRAMEWORK_DISPATCH:
                        raise ValueError(f"{package}.{name} has no dispatch classification")
                    expected = FRAMEWORK_DISPATCH[source]
                    if location != expected:
                        raise ValueError(f"{package}.{name} requires {expected}")
                if source.startswith("make_") and location != "Framework":
                    raise ValueError(f"{package}.{name} requires Framework")
                if source.endswith("Layer") and location != "Conditional":
                    raise ValueError(f"{package}.{name} requires Conditional")
            declared = seen.setdefault(package, {})
            if name in declared:
                raise ValueError(f"duplicate location: {package}.{name}")
            declared[name] = location
    for package in exports.keys() | seen.keys():
        delta = set(exports.get(package, {})) ^ set(seen.get(package, {}))
        if delta:
            raise ValueError(f"{package}: unclassified or stale public API {sorted(delta)}")
        for name, source in exports.get(package, {}).items():
            locations = seen[package]
            if source in locations and locations[name] != locations[source]:
                raise ValueError(f"{package}.{name}: location differs from {source}")
    return seen


def check_layers(root: Path, rust_tokens):
    check_rust(root, rust_tokens)
    execution_locations(root)


if __name__ == "__main__":
    from check_source import ROOT, rust_tokens

    check_layers(ROOT, rust_tokens)
    print("Public layer checks passed.")
