"""Exercise the required runner in isolated, temporary pytest projects."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    scripts = Path(__file__).resolve().parent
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
