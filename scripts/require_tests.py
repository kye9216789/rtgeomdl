import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from unittest.mock import patch

from verify_device import check_line


DISCOVERY = {
    "python_files": ["test_*.py", "*_test.py"],
    "python_classes": ["Test"],
    "python_functions": ["test"],
}


def declared_tests(body, prefix):
    seen = {}
    for node in body:
        is_class = isinstance(node, ast.ClassDef) and node.name.startswith("Test")
        is_test = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test")
        if not (is_class or is_test):
            continue
        qualified = f"{prefix}::{node.name}"
        if node.name in seen:
            raise ValueError(f"duplicate test definition {qualified} at lines "
                             f"{seen[node.name]} and {node.lineno}")
        seen[node.name] = node.lineno
        if is_class:
            yield from declared_tests(node.body, qualified)
        else:
            yield qualified


def inventory(target=None, *, framework="all"):
    files = {str(target)} if target else {
        str(p) for pattern in DISCOVERY["python_files"] for p in Path("tests").rglob(pattern)
    }
    if framework != "all":
        if framework not in ("torch", "jax"):
            raise ValueError(f"unknown framework: {framework}")
        files = {path for path in files
                 if ("jax" in Path(path).stem.split("_")) == (framework == "jax")}
        if not files:
            raise ValueError(f"empty {framework} inventory")
    declared = set()
    for path in sorted(files):
        tree = ast.parse(Path(path).read_bytes(), filename=path)
        declared.update(declared_tests(tree.body, path))
    return files, declared


TRAINING = ("tests/test_dl_training_integration.py::"
            "test_torch_encoder_to_nurbs_e2e_training_grad_accum_and_partial_freeze")
CUDA_TRAINING = "tests/test_cuda_curve_training.py::test_cuda_fixed_rational_curve_training"
PASSED = [["setup", "passed"], ["call", "passed"], ["teardown", "passed"]]
SKIPPED = (
    [["setup", "skipped"], ["teardown", "passed"]],
    [["setup", "passed"], ["call", "skipped"], ["teardown", "passed"]],
)
CAPABILITIES = {"cuda": "cuda_graph", "mps": "mps_parity", "cpu": "cpu"}
SKIP_REASONS = {
    "mps": ["MPS unavailable", "MPS not available", "Metal unavailable", "mps unavailable"],
    "cuda": ["CUDA unavailable", "CUDA not available", "cuda unavailable", "CUDA with Triton unavailable"],
    "local_checker": ["local design compliance checker not present"],
}


def training_nodes(device, nodes):
    expected = {f"{TRAINING}[cpu]": "cpu"}
    if device in ("mps", "cuda"):
        expected[f"{TRAINING}[{device}]"] = device
    if device == "cuda":
        expected[CUDA_TRAINING] = device
    result = {}
    for name, target in expected.items():
        node = nodes.get(name, {})
        if name == CUDA_TRAINING:
            bound = node.get("capability") == target
        else:
            bound = (node.get("device") == node.get("resolved_device") == target
                     and node.get("indirect") is False)
        result[name] = (bound and node.get("phases") == PASSED
                        and "skip" not in node and "failure" not in node)
    return result


def phase_counts(nodes):
    counts = {phase: dict(passed=0, failed=0, skipped=0) for phase, _ in PASSED}
    for node in nodes.values():
        for phase, outcome in node["phases"]:
            counts[phase][outcome] += 1
    return counts


def provenance():
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    return dict(git_sha=sha, dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])),
                timestamp_utc=datetime.now(timezone.utc).isoformat(), python_version=platform.python_version())


def report_id(data, label):
    stamp = data["timestamp_utc"].replace(":", "").replace("+0000", "Z")
    return f"{data['git_sha'][:12]}_{label}_{stamp}"


def check_report_path(path):
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()).resolve()
    resolved = path.resolve()
    if resolved.is_relative_to(root) and subprocess.run(
        ["git", "check-ignore", "-q", str(resolved)]
    ).returncode:
        raise ValueError(f"use a gitignored or external report path: {path}")


def record_extension(data):
    import rtgeomdl._core as core

    data["extension"] = core.__file__
    digest = hashlib.sha256()
    with open(core.__file__, "rb") as binary:
        while chunk := binary.read(1024 * 1024):
            digest.update(chunk)
    data["sha256"] = digest.hexdigest()


def exact_fields(actual, expected):
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(exact_fields(actual[k], v) for k, v in expected.items()))
    return type(actual) is type(expected) and actual == expected


def verify_run(data, expected_sha):
    if (not isinstance(data, dict) or data.get("git_sha") != expected_sha
            or data.get("dirty") is not False or not exact_fields(data.get("exit"), 0)
            or not exact_fields(data.get("pytest_exit"), 0)
            or data.get("errors") != [] or "error" in data
            or not isinstance(data.get("extension"), str) or not data["extension"].strip()
            or not isinstance(data.get("sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", data["sha256"])):
        raise ValueError("invalid revision, extension or run status")


def node_counts(nodes):
    return dict(collected=len(nodes),
                executed=sum(t["executed"] for t in nodes.values()),
                failed=sum("failure" in t for t in nodes.values()),
                skipped=sum("skip" in t for t in nodes.values()))


def allowed_skip(node, unavailable):
    capability = node.get("capability")
    if capability == "cuda_graph":
        capability = "cuda"
    return (isinstance(capability, str) and isinstance(node.get("skip"), str)
            and node["skip"] in unavailable.get(capability, ()))


def verify_nodes(data, declared, unavailable):
    nodes = data.get("nodes")
    if not isinstance(nodes, dict) or not nodes:
        raise ValueError("empty or malformed node records")
    for name, node in nodes.items():
        if not isinstance(name, str) or not name or not isinstance(node, dict) or "failure" in node:
            raise ValueError(f"invalid node: {name}")
        phases = node.get("phases")
        if not ((phases == PASSED and "skip" not in node)
                or (phases in SKIPPED and allowed_skip(node, unavailable))):
            raise ValueError(f"failed, skipped or incomplete: {name}")
        if node.get("executed") is not any(when == "call" for when, _ in phases):
            raise ValueError(f"inconsistent execution: {name}")
    if declared is not None and not declared <= {name.partition("[")[0] for name in nodes}:
        raise ValueError("missing test definitions")
    if (not exact_fields(data.get("phase_counts"), phase_counts(nodes))
            or not exact_fields(data.get("counts"), node_counts(nodes))):
        raise ValueError("inconsistent node counts")
    return nodes


def covers(node, capability):
    if capability == "mps_parity":
        return node.get("capability") == "mps" and node.get("mps_parity") is True
    return node.get("capability") == capability


def verify_report(data, expected_sha, device, declared=None, *, framework="all"):
    verify_run(data, expected_sha)
    if data.get("framework", "all") != framework or (device != "cpu" and framework != "all"):
        raise ValueError("wrong framework")
    unavailable = data.get("unavailable")
    if (data.get("revision") != expected_sha or data.get("target_device") != device
            or data.get("device") != device or device not in CAPABILITIES
            or not isinstance(unavailable, dict) or device in unavailable
            or any(key not in SKIP_REASONS or reasons != SKIP_REASONS[key]
                   for key, reasons in unavailable.items())):
        raise ValueError("invalid revision, device or unavailable capabilities")
    nodes = verify_nodes(data, declared, unavailable)
    if (not exact_fields(data.get("tests"), nodes)
            or any(not isinstance(n.get("capability"), str) for n in nodes.values())):
        raise ValueError("inconsistent node records")
    if not any(n["phases"] == PASSED and covers(n, CAPABILITIES[device]) for n in nodes.values()):
        raise ValueError(f"no passing test for {CAPABILITIES[device]}")
    required = {} if framework == "jax" else training_nodes(device, nodes)
    if not all(required.values()) or not exact_fields(data.get("required_nodes"), required):
        raise ValueError("missing, misbound or incomplete training nodes")


class Audit:
    default_capability = "cpu"

    def __init__(self, unavailable, definitions):
        self.unavailable = unavailable
        self.errors = []
        self.tests = {}
        self.files, self.declared = definitions

    def pytest_collection_finish(self, session):
        config = session.config
        for name, expected in DISCOVERY.items():
            actual = config.getini(name)
            if actual != expected:
                self.errors.append(f"unexpected {name}: {actual}")
        if config.getini("addopts") or config.getoption("runxfail"):
            self.errors.append("required mode forbids addopts and --runxfail")

    def pytest_collectreport(self, report):
        if not report.passed:
            self.errors.append(f"collection {report.outcome}: {report.nodeid}: {report.longrepr}")

    def pytest_deselected(self, items):
        self.errors.extend(f"deselected: {item.nodeid}" for item in items)

    def pytest_itemcollected(self, item):
        if item.nodeid in self.tests:
            self.errors.append(f"duplicate: {item.nodeid}")
        self.files.discard(str(item.path.relative_to(Path.cwd())))
        self.declared.discard(item.nodeid.partition("[")[0])
        marker = item.get_closest_marker("requires_capability")
        params = getattr(getattr(item, "callspec", None), "params", {})
        capability = marker.args[0] if marker else str(params.get("device", self.default_capability))
        if item.get_closest_marker("cuda_graph"):
            capability = "cuda_graph"
        self.tests[item.nodeid] = dict(capability=capability, phases=[])
        if "device" in params:
            self.tests[item.nodeid]["device"] = str(params["device"])
        if item.get_closest_marker("mps_parity") and capability == "mps":
            self.tests[item.nodeid]["mps_parity"] = True

    def pytest_runtest_call(self, item):
        if item.nodeid.partition("[")[0] == TRAINING:
            from _pytest.python import get_direct_param_fixture_func

            definitions = item._fixtureinfo.name2fixturedefs.get("device")
            direct = definitions and definitions[-1].func is get_direct_param_fixture_func
            self.tests[item.nodeid].update(indirect=not direct,
                                           resolved_device=str(item.funcargs.get("device")))

    def pytest_runtest_logreport(self, report):
        test = self.tests[report.nodeid]
        test["phases"].append([report.when, report.outcome])
        if hasattr(report, "wasxfail"):
            self.errors.append(f"unexpected xfail/xpass: {report.nodeid}")
        if report.failed:
            test["failure"] = str(report.longrepr)
        if report.skipped:
            reason = (report.longrepr[2].removeprefix("Skipped: ")
                      if isinstance(report.longrepr, tuple) else str(report.longrepr))
            test["skip"] = reason
            if not allowed_skip(test, self.unavailable):
                self.errors.append(f"unexpected skip: {report.nodeid}: {reason}")

    def finish(self, device):
        self.errors.extend(f"uncollected: {path}" for path in sorted(self.files))
        self.errors.extend(f"missing definition: {node}" for node in sorted(self.declared))
        if not self.tests:
            self.errors.append("empty collection")
        required = CAPABILITIES.get(device)
        covered = False
        for node, test in self.tests.items():
            phases = test["phases"]
            test["executed"] = any(when == "call" for when, _ in phases)
            if phases == PASSED:
                covered |= covers(test, required)
            elif phases not in SKIPPED:
                self.errors.append(f"failed or incomplete: {node}: {phases}")
        if required and not covered:
            self.errors.append(f"no passing test for {required}")
        return node_counts(self.tests)


def run(device, data, *, framework="all", require_training=True):
    definitions = inventory(framework=framework)
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    import pytest
    import geomdl
    import numpy
    import scipy
    import torch
    import jax
    import rtgeomdl.torch
    import rtgeomdl.jax

    data["versions"] = {m.__name__: m.__version__ for m in
                        (pytest, geomdl, numpy, scipy, torch, jax)}
    record_extension(data)
    unavailable = {}
    if not torch.backends.mps.is_available():
        unavailable["mps"] = SKIP_REASONS["mps"].copy()
    if not torch.cuda.is_available():
        unavailable["cuda"] = SKIP_REASONS["cuda"].copy()
    if not Path("scripts/check_design_compliance.py").exists():
        unavailable["local_checker"] = SKIP_REASONS["local_checker"].copy()
    data["unavailable"] = unavailable
    if device in unavailable:
        raise RuntimeError(f"unsupported: {device} unavailable")
    if device == "cuda":
        from rtgeomdl.torch import _triton_kernels
        if not _triton_kernels._is_triton_available():
            raise RuntimeError("unsupported: CUDA requires Triton")
        data["gpu"] = torch.cuda.get_device_name()
    check_line(torch, "cpu")
    if device != "cpu":
        check_line(torch, device)
    if jax.default_backend() != "cpu" or float(jax.jit(lambda x: x + 1)(1.0)) != 2:
        raise RuntimeError("JAX CPU execution failed")

    return run_suite(device, unavailable, data, definitions=definitions, framework=framework,
                     require_training=require_training)


def run_suite(device, unavailable, data, *, definitions=None, framework="all", require_training=True):
    audit = Audit(unavailable, definitions or inventory(framework=framework))
    args = ["tests"] if framework == "all" else sorted(audit.files)
    run_pytest(audit, data, device, args)
    data["tests"] = audit.tests
    data["required_nodes"] = (training_nodes(device, audit.tests)
                              if require_training and framework != "jax" else {})
    for node, verified in data["required_nodes"].items():
        if not verified:
            audit.errors.append(f"required training node missing, misbound or incomplete: {node}")
    print(data["counts"], *audit.errors, sep="\n")
    return int(bool(data["pytest_exit"] or audit.errors))


def run_pytest(audit, data, device, args):
    import pytest

    with patch.dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"):
        for name in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS"):
            if os.environ.pop(name, "").strip():
                audit.errors.append(f"unset {name} for required validation")
        status = pytest.main(["-ra", "--strict-markers", *args], plugins=[audit])
    data.update(pytest_exit=int(status), nodes=audit.tests, errors=audit.errors,
                counts=audit.finish(device), phase_counts=phase_counts(audit.tests))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--allow-missing-training-nodes", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("device", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--framework", choices=("all", "torch", "jax"), default="all",
                        help="CPU file partition (both frameworks required for parity tests)")
    parser.add_argument("--archive-dir", type=Path, default=Path("target/required-archive"))
    parser.add_argument("--verify-report", type=Path)
    parser.add_argument("--expected-sha")
    args = parser.parse_args()
    device = args.device
    framework = args.framework
    if framework != "all" and device != "cpu":
        parser.error("--framework torch/jax requires cpu")
    if args.verify_report:
        if not args.expected_sha:
            parser.error("--verify-report requires --expected-sha")
        try:
            verify_report(json.loads(args.verify_report.read_text()), args.expected_sha, device,
                          inventory(framework=framework)[1], framework=framework)
        except ValueError as exc:
            parser.error(str(exc))
        return 0
    label = device if framework == "all" else f"{device}-{framework}"
    path = Path(f"target/required-{label}.json")
    data = provenance()
    if framework != "all":
        data["framework"] = framework
    data.update(device=device, target_device=device, python=sys.version, platform=platform.platform(),
                revision=data["git_sha"], exit=1)
    archive = args.archive_dir / (report_id(data, label) + ".json")
    for output_path in (path, archive):
        check_report_path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        data["exit"] = run(device, data, framework=framework,
                           require_training=not args.allow_missing_training_nodes)
    except Exception as exc:
        data["error"] = repr(exc)
        raise
    finally:
        encoded = json.dumps(data, indent=2)
        with archive.open("x") as output:
            output.write(encoded)
        path.write_text(encoded)
        print("Archived", archive)
    return data["exit"]


if __name__ == "__main__":
    sys.exit(main())
