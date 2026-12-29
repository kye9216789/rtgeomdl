"""Regression checks for WASM build and publication boundaries."""

import runpy
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
check = runpy.run_path(str(ROOT / "scripts/check_workflows.py"))["check"]


@pytest.fixture
def workflows():
    return {name: yaml.safe_load((ROOT / f".github/workflows/{name}.yml").read_text())
            for name in ("ci", "release")}


def test_publication_contract(workflows):
    check(**workflows)


@pytest.mark.parametrize("workflow,job,fragment", [
    ("ci", "audit", "cargo deny"),
    ("ci", "wasm", "cargo clippy"),
    ("ci", "wasm", "cargo test"),
    ("ci", "wasm", "node_parity.mjs"),
    ("ci", "wasm", '--version "$WB_VER"'),
    ("release", "wasm", "cargo metadata"),
    ("release", "wasm", "node_parity.mjs"),
    ("release", "verify", "--wasm-dist wasm-dist"),
    ("release", "publish-pypi", "-eq 7"),
    ("release", "github-release", "-eq 8"),
    ("release", "github-release", "rtgeomdl-wasm-"),
])
def test_required_commands(workflows, workflow, job, fragment):
    steps = workflows[workflow]["jobs"][job]["steps"]
    step = next(s for s in steps if fragment in s.get("run", ""))
    step["run"] = step["run"].replace(fragment, "removed")
    with pytest.raises(ValueError):
        check(**workflows)


@pytest.mark.parametrize("job", ["verify", "publish-pypi", "github-release", "wasm"])
def test_artifact_isolation(workflows, job):
    steps = workflows["release"]["jobs"][job]["steps"]
    if job == "publish-pypi":
        steps.append({"uses": "actions/download-artifact@v4", "with": {"name": "wasm-bundle", "path": "dist"}})
    else:
        wasm = next(s for s in steps if s.get("with", {}).get("name") == "wasm-bundle")
        wasm["with"]["path"] = "wasm-dist" if job == "github-release" else "dist"
    with pytest.raises(ValueError):
        check(**workflows)


@pytest.mark.parametrize("workflow", ["ci", "release"])
def test_wasm_toolchain(workflows, workflow):
    steps = workflows[workflow]["jobs"]["wasm"]["steps"]
    next(s for s in steps if "run" in s)["env"].clear()
    with pytest.raises(ValueError):
        check(**workflows)


def test_verify_requires_full_wheel_matrix(workflows):
    steps = workflows["release"]["jobs"]["verify"]["steps"]
    verify = next(s for s in steps if "check_release.py" in s.get("run", ""))
    verify["run"] = verify["run"].rstrip() + " --local-target macosx_arm64"
    with pytest.raises(ValueError):
        check(**workflows)


@pytest.mark.parametrize("toolchain", [None, "stable"])
def test_wasm_audit_toolchain(workflows, toolchain):
    steps = workflows["ci"]["jobs"]["audit"]["steps"]
    step = next(s for s in steps if "cargo deny" in s.get("run", ""))
    step["env"] = {} if toolchain is None else {"RUSTUP_TOOLCHAIN": toolchain}
    with pytest.raises(ValueError, match="WASM audit toolchain"):
        check(**workflows)
