"""Run the focused JAX CUDA suite in separate x32 and x64 interpreters."""

import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from require_tests import (
    Audit, PASSED, check_report_path, inventory, phase_counts, provenance, record_extension, report_id, run_pytest,
)

TARGET = "tests/test_jax_cuda_only_tier2.py"
MODES = ("0", "1")


class CudaAudit(Audit):
    default_capability = "cuda"

    def pytest_collection_finish(self, session):
        super().pytest_collection_finish(session)
        self.session = session
        if self.errors or self.files or self.declared or not self.tests:
            session.shouldstop = "incomplete CUDA collection"

    def pytest_runtest_logreport(self, report):
        super().pytest_runtest_logreport(report)
        if self.errors or not report.passed:
            self.session.shouldstop = f"CUDA test did not pass: {report.nodeid}"


def driver_version():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.splitlines() if result.returncode == 0 else None


def check_environment(env, mode):
    if (env["JAX_PLATFORMS"] != "cuda" or env["jax_enable_x64"] is not (mode == "1")
            or not env["devices"] or any(d["platform"] not in ("gpu", "cuda") for d in env["devices"])
            or env["cpu_count"] != 0):
        raise ValueError(f"expected CUDA-only JAX with x64={mode}: {env}")


def probe(env, mode):
    import jax

    env.update(JAX_PLATFORMS=os.environ["JAX_PLATFORMS"], jax_enable_x64=jax.config.jax_enable_x64)
    devices = jax.local_devices()
    env["devices"] = [dict(name=d.device_kind, platform=d.platform) for d in devices]
    try:
        env["cpu_count"] = len(jax.local_devices(backend="cpu"))
    except RuntimeError as exc:
        env.update(cpu_count=0, cpu_backend_error=str(exc))
    check_environment(env, mode)
    x = jax.device_put(jax.numpy.asarray(1.5), devices[0])
    y = jax.jit(lambda value: value * 2)(x).block_until_ready()
    env.update(dtype=str(y.dtype), on_gpu=y.devices() == {devices[0]}, value=float(y))
    check_computation(env, mode)


def check_computation(env, mode):
    if (env["dtype"] != ("float64" if mode == "1" else "float32")
            or env["on_gpu"] is not True or env["value"] != 3.0):
        raise ValueError(f"CUDA computation failed: {env}")


def child(mode, path):
    data = dict(provenance(), target_file=TARGET, mode=mode, environment={}, exit=1)
    try:
        definitions = inventory(TARGET)
        data["versions"] = {dist.name: dist.version for dist in metadata.distributions()
                            if dist.name and dist.name.lower().startswith(("jax", "nvidia-cuda"))}
        data["driver"] = driver_version()
        record_extension(data)
        probe(data["environment"], mode)
        audit = CudaAudit({}, definitions)
        run_pytest(audit, data, None, ["-x", TARGET])
        data["exit"] = int(bool(data["pytest_exit"] or audit.errors))
    except Exception as exc:
        data["error"] = repr(exc)
    path.write_text(json.dumps(data, indent=2))
    if data["exit"]:
        print(data.get("error") or data["errors"], file=sys.stderr)
    return data["exit"]


def verify_stage(stage, mode, sha, declared):
    if (stage["git_sha"] != sha or stage["dirty"] is not False or stage["target_file"] != TARGET
            or stage["mode"] != mode or stage["exit"] != 0 or stage["pytest_exit"] != 0
            or stage["errors"] != []):
        raise ValueError(f"invalid CUDA stage x64={mode}")
    check_environment(stage["environment"], mode)
    check_computation(stage["environment"], mode)
    nodes = stage["nodes"]
    if (not nodes or not declared or {name.partition("[")[0] for name in nodes} != declared
            or any(n["phases"] != PASSED or "skip" in n or "failure" in n for n in nodes.values())
            or stage["phase_counts"] != phase_counts(nodes)
            or stage["counts"] != dict(collected=len(nodes), executed=len(nodes), failed=0, skipped=0)):
        raise ValueError(f"incomplete CUDA execution x64={mode}")


def verify_jax_cuda_report(data, expected_sha):
    stages = data["stages"]
    if (data["git_sha"] != expected_sha or data["dirty"] is not False or data["exit"] != 0
            or data["target_file"] != TARGET or set(stages) != set(MODES)):
        raise ValueError("invalid CUDA summary revision, status or modes")
    _, declared = inventory(TARGET)
    for mode in MODES:
        verify_stage(stages[mode], mode, expected_sha, declared)
    if stages["0"]["sha256"] != stages["1"]["sha256"]:
        raise ValueError("CUDA stages used different extensions")


def run(report_dir):
    data = dict(provenance(), target_file=TARGET, stages={}, exit=1)
    directory = report_dir / report_id(data, "jax-cuda")
    summary = directory / "summary.json"
    check_report_path(summary)
    directory.mkdir(parents=True)
    try:
        _, declared = inventory(TARGET)
        for mode in MODES:
            path = directory / f"x64-{mode}.json"
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--child", mode, "--output", str(path)],
                env=dict(os.environ, JAX_PLATFORMS="cuda", JAX_ENABLE_X64=mode),
            )
            if path.exists():
                data["stages"][mode] = json.loads(path.read_text())
            result.check_returncode()
            verify_stage(data["stages"][mode], mode, data["git_sha"], declared)
        verify_jax_cuda_report(dict(data, exit=0), data["git_sha"])
        data["exit"] = 0
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        data["error"] = repr(exc)
        print(exc, file=sys.stderr)
    finally:
        summary.write_text(json.dumps(data, indent=2))
        print("Summary", summary)
    return data["exit"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=Path("target/required-archive"))
    parser.add_argument("--verify-report", type=Path)
    parser.add_argument("--expected-sha")
    parser.add_argument("--child", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        check_report_path(args.output)
        return child(args.child, args.output)
    if args.verify_report:
        if not args.expected_sha:
            parser.error("--verify-report requires --expected-sha")
        verify_jax_cuda_report(json.loads(args.verify_report.read_text()), args.expected_sha)
        return 0
    return run(args.report_dir)


if __name__ == "__main__":
    sys.exit(main())
