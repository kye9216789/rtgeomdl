"""Exercise the required runner in isolated, temporary pytest projects."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    scripts = Path(__file__).resolve().parent
    probe = "from require_tests import run_suite; raise SystemExit(run_suite('cpu', {}, {}))"
    cases = [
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
            env = dict(os.environ, PYTHONPATH=str(scripts), PYTEST_ADDOPTS=options)
            result = subprocess.run([sys.executable, "-c", probe], cwd=root, env=env,
                                    capture_output=True, text=True)
            if result.returncode != expected or "executed" not in result.stdout:
                raise RuntimeError(f"{label}: {result.stdout} {result.stderr}")
            print(label, result.returncode)


if __name__ == "__main__":
    main()
