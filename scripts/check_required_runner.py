from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

from require_tests import (
    CUDA_TRAINING, SKIP_REASONS, TRAINING, check_report_path, inventory, node_counts, phase_counts,
    training_nodes, verify_report,
)
from require_jax_cuda_tests import TARGET, verify_jax_cuda_report


@contextmanager
def chdir(directory):
    previous = Path.cwd()
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(previous)


def check_definitions(scripts):
    cases = {
        "function": "def test_same(): assert False\ndef test_same(): pass",
        "method": "class TestGroup:\n    def test_same(self): assert False\n    def test_same(self): pass",
        "async method": "class TestGroup:\n    async def test_x(self): pass\n    def test_x(self): pass",
        "async": "async def test_same(): assert False\ndef test_same(): pass",
        "class": "class TestGroup:\n    def test_first(self): assert False\n"
                 "class TestGroup:\n    def test_second(self): pass",
        "nested class": "class TestOuter:\n    class TestInner: pass\n"
                        "    class TestInner:\n        def test_ok(self): pass",
        "valid": "import pytest\nclass TestA:\n    @pytest.mark.parametrize('x', [1, 2])\n"
                 "    def test_same(self, x): assert x > 0\n"
                 "class TestB:\n    def test_same(self): pass\ndef test_same(): pass",
    }
    target = scripts.parent / "target"
    target.mkdir(exist_ok=True)
    for label, source in cases.items():
        with tempfile.TemporaryDirectory(dir=target) as root:
            Path(root, "pytest.ini").write_text("[pytest]\n")
            path = Path(root, "tests/nested/test_scope.py")
            path.parent.mkdir(parents=True)
            path.write_text("from pathlib import Path\nPath('imported').touch()\n" + source)
            result = subprocess.run([sys.executable, str(scripts / "require_tests.py"), "cpu",
                                     "--allow-missing-training-nodes"],
                                    cwd=root, capture_output=True, text=True)
            data = json.loads(Path(root, "target/required-cpu.json").read_text())
            if label == "valid":
                ok = result.returncode == 0 and data["counts"]["executed"] == 4
            else:
                ok = (result.returncode == 1 and "duplicate test definition" in data.get("error", "")
                      and not Path(root, "imported").exists())
            if not ok:
                raise RuntimeError(f"{label}: {result.stdout} {result.stderr}")
            print(label, result.returncode)


def expect_rejection(verify, *args):
    try:
        verify(*args)
    except ValueError:
        return
    raise RuntimeError(f"{verify.__name__} accepted invalid evidence")


def check_training(scripts):
    module, name = TRAINING.split("::")
    curve, curve_name = CUDA_TRAINING.split("::")
    probe = (
        "import json,sys; from require_tests import run_suite; data={}; "
        "rc=run_suite(sys.argv[1], {}, data, require_training=True); "
        "open('run.json','w').write(json.dumps(data)); sys.exit(rc)"
    )
    cases = [
        ("deleted", "cpu", [], 1),
        ("missing cpu", "mps", ["mps"], 1),
        ("missing mps", "mps", ["cpu"], 1),
        ("missing cuda", "cuda", ["cpu"], 1),
        ("renamed", "cpu", ["cpu"], 1),
        ("skip", "cpu", ["cpu"], 1),
        ("wrong device", "cuda", ["cpu", "mps"], 1),
        ("missing curve", "cuda", ["cpu", "cuda"], 1),
        ("complete", "cuda", ["cpu", "cuda"], 0),
    ]
    for label, device, params, expected in cases:
        with tempfile.TemporaryDirectory() as root:
            Path(root, "tests").mkdir()
            Path(root, "pytest.ini").write_text(
                "[pytest]\nmarkers =\n    cuda_graph\n    mps_parity\n    requires_capability(name)\n"
            )
            Path(root, "tests/test_control.py").write_text(
                "import pytest\ndef test_cpu(): pass\n@pytest.mark.cuda_graph\ndef test_graph(): pass\n"
                "@pytest.mark.mps_parity\n@pytest.mark.parametrize('device', ['mps'])\n"
                "def test_parity(device): pass"
            )
            if label != "deleted":
                ids = ", ids=['cpu','cuda']" if label == "wrong device" else ""
                body = "pytest.skip('CUDA unavailable')" if label == "skip" else "pass"
                fn = "test_renamed" if label == "renamed" else name
                Path(root, module).write_text(
                    f"import pytest\n@pytest.mark.parametrize('device', {params!r}{ids})\n"
                    f"def {fn}(device): {body}"
                )
            if label != "missing curve":
                Path(root, curve).write_text(
                    f"import pytest\n@pytest.mark.requires_capability('cuda')\ndef {curve_name}(): pass"
                )
            result = subprocess.run([sys.executable, "-c", probe, device], cwd=root,
                                    env=dict(os.environ, PYTHONPATH=str(scripts)),
                                    text=True, capture_output=True)
            data = json.loads(Path(root, "run.json").read_text())
            missing = {node for node, ok in data["required_nodes"].items() if not ok}
            target = "cpu" if label == "missing cpu" else device
            node = CUDA_TRAINING if label == "missing curve" else f"{TRAINING}[{target}]"
            if (result.returncode != expected
                    or missing != ({node} if expected else set())
                    or any("no passing test" in error for error in data["errors"])):
                raise RuntimeError(f"{label}: {result.stdout} {result.stderr}")
            if label == "skip" and data["phase_counts"]["call"]["skipped"] != 1:
                raise RuntimeError("lost call skip")
            print("training", label, result.returncode)
    data.update(git_sha="abc", revision="abc", dirty=False, device=device, target_device=device,
                exit=0, extension="fixture.so", sha256="a" * 64, unavailable={})
    check_report(data)
    verify_report(data, "abc", device)
    expect_rejection(verify_report, dict(data, dirty=True), "abc", device)
    expect_rejection(verify_report, data, "def", device)
    data["nodes"][node]["phases"][1][1] = "skipped"
    expect_rejection(verify_report, data, "abc", device)
    del data["nodes"][node]
    expect_rejection(verify_report, data, "abc", device)


def recount(data):
    data["counts"] = node_counts(data["nodes"])
    data["phase_counts"] = phase_counts(data["nodes"])


def check_report(data):
    data["tests"] = data["nodes"]
    declared = {name.partition("[")[0] for name in data["nodes"]}
    args = ("abc", "cuda", declared)
    verify_report(data, *args)
    for key, value in (
        ("exit", False), ("pytest_exit", False), ("revision", "wrong"), ("device", "cpu"),
        ("sha256", ""), ("extension", ""), ("error", None), ("unavailable", {"cuda": []}),
        ("nodes", None), ("counts", dict(data["counts"], failed=False)),
    ):
        expect_rejection(verify_report, dict(data, **{key: value}), *args)
    bad = deepcopy(data)
    bad["phase_counts"]["call"]["failed"] = False
    expect_rejection(verify_report, bad, *args)
    for change in (dict(indirect=True), dict(resolved_device="mps")):
        bad = deepcopy(data)
        bad["nodes"][f"{TRAINING}[cpu]"].update(change)
        expect_rejection(verify_report, bad, *args)
    graph = "tests/test_control.py::test_graph"
    for change in (dict(capability="cpu"), dict(failure="failure"), dict(executed=1),
                   dict(skip="invalid"), dict(phases=None)):
        bad = deepcopy(data)
        bad["nodes"][graph].update(change)
        expect_rejection(verify_report, bad, *args)
    bad = deepcopy(data)
    del bad["nodes"]["tests/test_control.py::test_cpu"]
    recount(bad)
    expect_rejection(verify_report, bad, *args)
    for setup in (True, False):
        sample = deepcopy(data)
        sample["unavailable"] = {"mps": SKIP_REASONS["mps"].copy()}
        parity = sample["nodes"]["tests/test_control.py::test_parity[mps]"]
        parity.update(executed=not setup, skip="MPS unavailable")
        parity["phases"][int(not setup)][1] = "skipped"
        if setup:
            parity["phases"].pop(1)
        recount(sample)
        verify_report(sample, *args)
        parity["skip"] = "other"
        expect_rejection(verify_report, sample, *args)
    self_authorized = deepcopy(data)
    cpu = self_authorized["nodes"]["tests/test_control.py::test_cpu"]
    cpu["phases"][1][1] = "skipped"
    cpu["skip"] = "arbitrary"
    self_authorized["unavailable"]["cpu"] = ["arbitrary"]
    recount(self_authorized)
    expect_rejection(verify_report, self_authorized, *args)

    cuda_custom = deepcopy(data)
    cuda_custom.update(device="cpu", target_device="cpu",
                       required_nodes=training_nodes("cpu", cuda_custom["nodes"]))
    cuda_custom["unavailable"]["cuda"] = SKIP_REASONS["cuda"].copy()
    skipped = cuda_custom["nodes"][graph]
    skipped["phases"][1][1] = "skipped"
    skipped["skip"] = "CUDA unavailable"
    recount(cuda_custom)
    verify_report(cuda_custom, "abc", "cpu", declared)
    skipped["skip"] = "arbitrary"
    cuda_custom["unavailable"]["cuda"].append("arbitrary")
    expect_rejection(verify_report, cuda_custom, "abc", "cpu", declared)
    print("report provenance, counts, coverage, inventory and skips")


def init_fixture():
    subprocess.run(["git", "init", "-q"], check=True)
    subprocess.run(["git", "add", "."], check=True)
    subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.org",
                    "commit", "--no-gpg-sign", "-qm", "fixture"], check=True)


def check_training_cli(scripts):
    module, name = TRAINING.split("::")
    with tempfile.TemporaryDirectory() as root, chdir(root):
        Path("tests").mkdir()
        Path("tests/test_control.py").write_text("def test_cpu(): pass")
        Path(".gitignore").write_text("target/\n__pycache__/\n")
        init_fixture()
        subprocess.run(["git", "worktree", "add", "-q", "--detach", "linked"], check=True)
        with chdir("linked"):
            for label in ("missing", "indirect"):
                if label == "indirect":
                    Path(module).write_text(
                        "import pytest\n@pytest.fixture\ndef device(request): return 'mps'\n"
                        "@pytest.mark.parametrize('device', ['cpu'], indirect=True)\n"
                        f"def {name}(device): assert device == 'mps'"
                    )
                result = subprocess.run([sys.executable, str(scripts / "require_tests.py"), "cpu"],
                                        text=True, capture_output=True)
                data = json.loads(Path("target/required-cpu.json").read_text())
                node = f"{TRAINING}[cpu]"
                if (result.returncode != 1 or data["pytest_exit"] or data["required_nodes"] != {node: False}
                        or not any("required training node" in e for e in data["errors"])):
                    raise RuntimeError(f"{label}: {result.stdout} {result.stderr}")
                if label == "indirect":
                    record = data["nodes"][node]
                    if record["indirect"] is not True or record["resolved_device"] != "mps":
                        raise RuntimeError(f"lost runtime binding: {record}")
                print("linked worktree", label, result.returncode)


FAKE_JAX = """
import os
from types import SimpleNamespace
case = os.environ.get("CASE", "pass")
assert not {"JAX_PLATFORM_NAME", "XLA_BACKEND"}.intersection(os.environ)
class Device:
    platform = "gpu"
    device_kind = "synthetic"
device = Device()
config = SimpleNamespace(jax_enable_x64=(os.environ["JAX_ENABLE_X64"] == "1") != (case == "precision"))
def local_devices(backend=None):
    if backend == "cpu" and case == "unexpected": raise RuntimeError("unexpected device failure")
    errors = {
        "absent": "Unknown backend cpu",
        "quoted": "Unknown backend 'cpu'",
        "listed": "Unknown backend cpu. Available backends are [cuda]",
        "resources": "CPU backend initialization failed: thread resources not available",
        "wrong_backend": "Unknown backend gpu. Available backends are [cpu]",
    }
    if backend == "cpu" and case in errors: raise RuntimeError(errors[case])
    return [] if backend == "cpu" and case != "cpu" else [device]
numpy = SimpleNamespace(asarray=float)
def device_put(x, d): return x
class Result(float):
    dtype = "float64" if config.jax_enable_x64 else "float32"
    def block_until_ready(self): return self
    def devices(self): return {device}
def jit(fn): return lambda x: Result(fn(x))
"""


def check_companion(scripts, root):
    Path("tests").mkdir()
    Path("rtgeomdl").mkdir()
    Path("rtgeomdl/__init__.py").touch()
    Path("rtgeomdl/_core.py").touch()
    Path("jax.py").write_text(FAKE_JAX)
    Path(".gitignore").write_text("target/\n__pycache__/\n")
    Path(TARGET).write_text(
        "import os, pytest\ncase = os.environ.get('CASE', 'pass')\n"
        "@pytest.mark.xfail(case == 'xfail', reason='fixture')\n"
        "@pytest.mark.parametrize('value', [1, 2])\ndef test_cuda_only(value):\n"
        "    if case == 'skip': pytest.skip('CUDA unavailable')\n"
        "    assert case != 'xfail'\n"
        "def test_future(): pass\ntest_future.__test__ = case != 'hidden'\n"
    )
    Path("tests/conftest.py").write_text(
        "import os\ndef pytest_collection_modifyitems(config, items):\n"
        "    if os.environ.get('CASE', 'pass') == 'deselect': config.hook.pytest_deselected(items=[items.pop()])"
    )
    init_fixture()
    alias = Path("target/alias")
    alias.parent.mkdir()
    alias.symlink_to(Path.cwd(), target_is_directory=True)
    with patch("subprocess.check_output", return_value=str(alias.absolute())):
        expect_rejection(check_report_path, alias / TARGET)
        check_report_path(alias / "target/report.json")
    cmd = [sys.executable, str(scripts / "require_jax_cuda_tests.py")]
    invalid = subprocess.run([*cmd, "--child", "0"], text=True, capture_output=True)
    if invalid.returncode != 2 or "--child requires --output" not in invalid.stderr:
        raise RuntimeError(invalid.stderr)
    Path("dirty").touch()
    result = subprocess.run(cmd, text=True, capture_output=True)
    summary, = Path("target/required-archive").glob("*/summary.json")
    if (result.returncode != 1 or "dirty checkout" not in result.stderr
            or json.loads(summary.read_text())["stages"] or list(summary.parent.glob("x64-*"))):
        raise RuntimeError(f"dirty checkout did not stop before launch: {result.stderr}")
    Path("dirty").unlink()
    print("companion paths, child guard and dirty checkout")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for case, reason in (("skip", "unexpected skip"), ("xfail", "unexpected xfail"),
                         ("deselect", "deselected:"), ("hidden", "missing definition"),
                         ("cpu", "cpu_count"), ("precision", "expected CUDA-only"),
                         ("unexpected", "unexpected device failure"),
                         ("resources", "thread resources not available"), ("wrong_backend", "Unknown backend gpu"),
                         ("absent", ""), ("quoted", ""), ("listed", ""), ("pass", "")):
        directory = Path("target", case)
        result = subprocess.run(
            [sys.executable, str(scripts / "require_jax_cuda_tests.py"), "--report-dir", str(directory)],
            env=dict(os.environ, PYTHONPATH=str(root), CASE=case, JAX_PLATFORM_NAME="cpu",
                     XLA_BACKEND="cpu"), text=True, capture_output=True,
        )
        summary, = directory.glob("*/summary.json")
        data = json.loads(summary.read_text())
        if result.returncode != int(bool(reason)) or reason not in json.dumps(data):
            raise RuntimeError(f"{case}: {result.stdout} {result.stderr} {data}")
        for mode, stage in data["stages"].items():
            if stage != json.loads((summary.parent / f"x64-{mode}.json").read_text()):
                raise RuntimeError("inconsistent stage archive")
        print("companion", case, result.returncode)
    verify_jax_cuda_report(data, sha)
    expect_rejection(verify_jax_cuda_report, dict(data, dirty=True), sha)
    expect_rejection(verify_jax_cuda_report, data, "wrong")
    expect_rejection(verify_jax_cuda_report, dict(data, stages={"0": data["stages"]["0"]}), sha)
    expect_rejection(verify_jax_cuda_report, dict(data, exit=False), sha)
    for key, value in (("exit", False), ("pytest_exit", False), ("extension", ""),
                       ("sha256", ""), ("sha256", "b" * 64), ("environment", None)):
        bad = deepcopy(data)
        bad["stages"]["0"][key] = value
        expect_rejection(verify_jax_cuda_report, bad, sha)
    for field in ("environment", "counts", "phase_counts", "executed", "removed", "bare"):
        bad = deepcopy(data)
        stage = bad["stages"]["0"]
        nodes = stage["nodes"]
        if field == "environment":
            stage[field]["cpu_count"] = False
        elif field == "counts":
            stage[field]["failed"] = False
        elif field == "phase_counts":
            stage[field]["setup"]["failed"] = False
        elif field == "executed":
            next(iter(nodes.values()))["executed"] = False
        elif field == "removed":
            del nodes[f"{TARGET}::test_cuda_only[1]"]
            recount(stage)
        else:
            stage["nodes"] = {k.partition("[")[0]: v for k, v in nodes.items()}
            recount(stage)
        expect_rejection(verify_jax_cuda_report, bad, sha)
    print("companion rejects inconsistent evidence and stripped parameter IDs")
    node = next(iter(data["stages"]["1"]["nodes"].values()))
    node["phases"].pop()
    expect_rejection(verify_jax_cuda_report, data, sha)


def check_frameworks(scripts):
    full = inventory()
    torch = inventory(framework="torch")
    jax = inventory(framework="jax")
    for total, left, right in zip(full, torch, jax):
        if left & right or left | right != total:
            raise RuntimeError("CPU partitions must cover the recursive inventory exactly once")
    if TRAINING not in torch[1] or "tests/test_diff_jax.py" not in jax[0]:
        raise RuntimeError("misassigned bridge tests")
    cmd = [sys.executable, str(scripts / "require_tests.py")]
    for device, framework in (("cuda", "torch"), ("mps", "jax"), ("cpu", "other")):
        result = subprocess.run([*cmd, device, "--framework", framework], capture_output=True)
        if result.returncode != 2:
            raise RuntimeError("accepted invalid framework")
    with tempfile.TemporaryDirectory() as root, chdir(root):
        Path("tests/nested").mkdir(parents=True)
        Path(".gitignore").write_text("target/\n__pycache__/\n")
        module, name = TRAINING.split("::")
        Path(module).write_text(
            "import pytest\n@pytest.mark.parametrize('device', ['cpu'])\n"
            f"def {name}(device): pass"
        )
        path = Path("tests/nested/jax_test.py")
        path.write_text("import pytest\n@pytest.mark.parametrize('i', [1,2])\ndef test_mixed(i): pass")
        init_fixture()
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        nodes = {}
        for framework in ("all", "torch", "jax"):
            label = "cpu" if framework == "all" else f"cpu-{framework}"
            subprocess.run([*cmd, "cpu", "--framework", framework], check=True, stdout=subprocess.DEVNULL)
            data = json.loads(Path(f"target/required-{label}.json").read_text())
            verify_report(data, sha, "cpu", inventory(framework=framework)[1], framework=framework)
            if framework != "all":
                expect_rejection(verify_report, data, sha, "cpu")
            nodes[framework] = set(data["nodes"])
        if (nodes["torch"] & nodes["jax"] or nodes["torch"] | nodes["jax"] != nodes["all"]
                or len(nodes["jax"]) != 2 or nodes["torch"] != {f"{TRAINING}[cpu]"}):
            raise RuntimeError("lost or repeated parameter IDs")
        for framework, target in (("jax", path), ("torch", Path(module))):
            target.write_text("def test_hidden(): pass\ntest_hidden.__test__ = False")
            result = subprocess.run([*cmd, "cpu", "--framework", framework], capture_output=True)
            if result.returncode != 1 or b"missing definition" not in result.stdout:
                raise RuntimeError("accepted hidden definition")
        path.unlink()
        expect_rejection(lambda: inventory(framework="jax"))
    print("CPU framework partition, parameters, reports and invalid selections")


def main():
    scripts = Path(__file__).resolve().parent
    check_frameworks(scripts)
    check_definitions(scripts)
    check_training(scripts)
    check_training_cli(scripts)
    with tempfile.TemporaryDirectory() as root, chdir(root):
        check_companion(scripts, root)
    probe = "from require_tests import run_suite; raise SystemExit(run_suite('cpu', {}, {}, require_training=False))"
    siblings = "def test_ok(): pass\ndef test_broken(): assert False"
    xpass = "@pytest.mark.xfail\ndef test_new(): pass"
    cases = [
        ("mps label alone", "def test_new(): pass", "", 1),
        ("hidden sibling", siblings + "\ntest_broken.__test__ = False", "", 1),
        ("function filter", siblings, '-o "python_functions=test_ok test_baseline"', 1),
        ("class filter", "def test_ok(): pass\nclass TestLost:\n    def test_bad(self): assert False",
         "-o python_classes=NotTest", 1),
        ("file filter", "def test_ok(): pass", "-o python_files=*.py", 1),
        ("runxfail", xpass, "--runxfail", 1),
        ("ini filter", siblings, "ini:python_functions=test_ok test_baseline", 1),
        ("ini runxfail", xpass, "ini:addopts=--runxfail", 1),
        ("ini classes", "def test_ok(): pass", "ini:python_classes=Other", 1),
        ("ini files", "def test_ok(): pass", "ini:python_files=*.py", 1),
        ("pass", "def test_new(): pass", "", 0),
        ("failure", "def test_new(): assert False", "", 1),
        ("empty file", "", "", 1),
        ("module skip", "pytest.skip('missing', allow_module_level=True)", "", 1),
        ("skip", "def test_new(): pytest.skip('CUDA unavailable')", "", 1),
        ("xfail", "@pytest.mark.xfail\ndef test_new(): assert False", "", 1),
        ("xpass", "@pytest.mark.xfail\ndef test_new(): pass", "", 1),
        ("ignored", "def test_new(): pass", "--ignore=tests/nested", 1),
        ("deselected", "def test_new(): pass", "-k baseline", 1),
        ("unexecuted", "def test_new(): pass", "--collect-only", 1),
    ]
    for label, body, options, expected in cases:
        with tempfile.TemporaryDirectory() as root:
            tests = Path(root, "tests")
            (tests / "nested").mkdir(parents=True)
            (tests / "test_future.py").write_text("def test_baseline(): pass")
            (tests / "nested/future_test.py").write_text("import pytest\n" + body)
            if options.startswith("ini:"):
                Path(root, "pytest.ini").write_text("[pytest]\n" + options[4:])
                options = ""
            env = dict(os.environ, PYTHONPATH=str(scripts), PYTEST_ADDOPTS=options)
            invocation = probe
            if label == "mps label alone":
                (tests / "nested/future_test.py").write_text(
                    "import pytest\n@pytest.mark.parametrize('device', ['mps'])\ndef test_noop(device): pass"
                )
                invocation = probe.replace("'cpu'", "'mps'")
            result = subprocess.run([sys.executable, "-c", invocation], cwd=root, env=env,
                                    capture_output=True, text=True)
            if result.returncode != expected or "executed" not in result.stdout:
                raise RuntimeError(f"{label}: {result.stdout} {result.stderr}")
            print(label, result.returncode)


if __name__ == "__main__":
    main()
