"""Require complete pytest execution from the repository root."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from verify_device import check_line


class Audit:
    def __init__(self, unavailable):
        self.unavailable = unavailable
        self.errors = []
        self.tests = {}
        self.files = {str(p) for pattern in ("test_*.py", "*_test.py")
                      for p in Path("tests").rglob(pattern)}

    def pytest_collectreport(self, report):
        if not report.passed:
            self.errors.append(f"collection {report.outcome}: {report.nodeid}: {report.longrepr}")

    def pytest_deselected(self, items):
        self.errors.extend(f"deselected: {item.nodeid}" for item in items)

    def pytest_itemcollected(self, item):
        if item.nodeid in self.tests:
            self.errors.append(f"duplicate: {item.nodeid}")
        self.files.discard(str(item.path.relative_to(Path.cwd())))
        marker = item.get_closest_marker("requires_capability")
        params = getattr(getattr(item, "callspec", None), "params", {})
        capability = marker.args[0] if marker else str(params.get("device", "cpu"))
        if item.get_closest_marker("cuda_graph"):
            capability = "cuda_graph"
        self.tests[item.nodeid] = dict(capability=capability, phases=[])

    def pytest_runtest_logreport(self, report):
        test = self.tests[report.nodeid]
        test["phases"].append([report.when, report.outcome])
        if hasattr(report, "wasxfail"):
            self.errors.append(f"unexpected xfail/xpass: {report.nodeid}")
        if report.failed:
            test["failure"] = str(report.longrepr)
        if report.skipped:
            reason = report.longrepr[2].removeprefix("Skipped: ")
            test["skip"] = reason
            capability = test["capability"]
            if capability == "cuda_graph":
                capability = "cuda"
            if reason not in self.unavailable.get(capability, ()):
                self.errors.append(f"unexpected skip: {report.nodeid}: {reason}")

    def finish(self, device):
        self.errors.extend(f"uncollected: {path}" for path in sorted(self.files))
        if not self.tests:
            self.errors.append("empty collection")
        passed = set()
        for node, test in self.tests.items():
            phases = test["phases"]
            calls = [status for when, status in phases if when == "call"]
            test["executed"] = bool(calls)
            if phases == [["setup", "passed"], ["call", "passed"], ["teardown", "passed"]]:
                passed.add(test["capability"])
            elif phases not in (
                [["setup", "skipped"], ["teardown", "passed"]],
                [["setup", "passed"], ["call", "skipped"], ["teardown", "passed"]],
            ):
                self.errors.append(f"failed or incomplete: {node}: {phases}")
        required = "cuda_graph" if device == "cuda" else device
        if required not in passed:
            self.errors.append(f"no passing test for {required}")
        return dict(collected=len(self.tests),
                    executed=sum(t["executed"] for t in self.tests.values()),
                    failed=sum("failure" in t for t in self.tests.values()),
                    skipped=sum("skip" in t for t in self.tests.values()))


def run(device, data):
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    import pytest
    import geomdl
    import numpy
    import scipy
    import torch
    import jax
    import rtgeomdl._core as core
    import rtgeomdl.torch
    import rtgeomdl.jax

    data["versions"] = {m.__name__: m.__version__ for m in
                        (pytest, geomdl, numpy, scipy, torch, jax)}
    data["extension"] = core.__file__
    with open(core.__file__, "rb") as binary:
        data["sha256"] = hashlib.file_digest(binary, "sha256").hexdigest()
    unavailable = {}
    if not torch.backends.mps.is_available():
        unavailable["mps"] = ["MPS unavailable", "MPS not available", "Metal unavailable",
                              "mps unavailable"]
    if not torch.cuda.is_available():
        unavailable["cuda"] = ["CUDA unavailable", "CUDA not available", "cuda unavailable",
                               "CUDA with Triton unavailable"]
    if not Path("scripts/check_design_compliance.py").exists():
        unavailable["local_checker"] = ["local design compliance checker not present"]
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

    return run_suite(device, unavailable, data)


def run_suite(device, unavailable, data):
    import pytest

    audit = Audit(unavailable)
    status = pytest.main(["-ra", "--strict-markers", "tests"],
                         plugins=[audit])
    data.update(pytest_exit=int(status), tests=audit.tests, errors=audit.errors,
                counts=audit.finish(device))
    print(data["counts"], *audit.errors, sep="\n")
    return int(bool(status or audit.errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cpu", "mps", "cuda"])
    device = parser.parse_args().device
    path = Path(f"target/required-{device}.json")
    path.parent.mkdir(exist_ok=True)
    data = dict(device=device, python=sys.version, platform=platform.platform(),
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])))
    try:
        data["exit"] = run(device, data)
    except Exception as exc:
        data["error"] = repr(exc)
        raise
    finally:
        path.write_text(json.dumps(data, indent=2))
    return data["exit"]


if __name__ == "__main__":
    sys.exit(main())
