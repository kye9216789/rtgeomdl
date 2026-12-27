"""Exercise the required runner in isolated, temporary pytest projects."""

from contextlib import chdir
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from require_tests import CUDA_TRAINING, TRAINING, verify_report
from require_jax_cuda_tests import TARGET, verify_jax_cuda_report


def check_definitions(scripts):
    """Exercise the CLI inside the checkout so it can record Git provenance."""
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
            result = subprocess.run([sys.executable, str(scripts / "require_tests.py"), "cpu"],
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
    data.update(git_sha="abc", dirty=False, target_device=device, exit=0)
    verify_report(data, "abc", device)
    expect_rejection(verify_report, dict(data, dirty=True), "abc", device)
    expect_rejection(verify_report, data, "def", device)
    data["nodes"][node]["phases"][1][1] = "skipped"
    expect_rejection(verify_report, data, "abc", device)
    del data["nodes"][node]
    expect_rejection(verify_report, data, "abc", device)


FAKE_JAX = """
import os
from types import SimpleNamespace
case = os.environ["CASE"]
class Device:
    platform = "gpu"
    device_kind = "synthetic"
device = Device()
config = SimpleNamespace(jax_enable_x64=(os.environ["JAX_ENABLE_X64"] == "1") != (case == "precision"))
def local_devices(backend=None):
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
        "import os, pytest\ncase = os.environ['CASE']\n"
        "@pytest.mark.xfail(case == 'xfail', reason='fixture')\ndef test_cuda_only():\n"
        "    if case == 'skip': pytest.skip('CUDA unavailable')\n"
        "    assert case != 'xfail'\n"
        "def test_future(): pass\ntest_future.__test__ = case != 'hidden'\n"
    )
    Path("tests/conftest.py").write_text(
        "import os\ndef pytest_collection_modifyitems(config, items):\n"
        "    if os.environ['CASE'] == 'deselect': config.hook.pytest_deselected(items=[items.pop()])"
    )
    subprocess.run(["git", "init", "-q"], check=True)
    subprocess.run(["git", "add", "."], check=True)
    subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.org",
                    "commit", "--no-gpg-sign", "-qm", "fixture"], check=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for case, reason in (("skip", "unexpected skip"), ("xfail", "unexpected xfail"),
                         ("deselect", "deselected:"), ("hidden", "missing definition"),
                         ("cpu", "cpu_count"), ("precision", "expected CUDA-only"), ("pass", "")):
        directory = Path("target", case)
        result = subprocess.run(
            [sys.executable, str(scripts / "require_jax_cuda_tests.py"), "--report-dir", str(directory)],
            env=dict(os.environ, PYTHONPATH=str(root), CASE=case), text=True, capture_output=True,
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
    node = next(iter(data["stages"]["1"]["nodes"].values()))
    node["phases"].pop()
    expect_rejection(verify_jax_cuda_report, data, sha)


def main():
    scripts = Path(__file__).resolve().parent
    check_definitions(scripts)
    check_training(scripts)
    with tempfile.TemporaryDirectory() as root, chdir(root):
        check_companion(scripts, root)
    probe = "from require_tests import run_suite; raise SystemExit(run_suite('cpu', {}, {}))"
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
