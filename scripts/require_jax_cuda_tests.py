import argparse
from contextlib import redirect_stdout
from importlib import metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from require_tests import (
    Audit, check_report_path, exact_fields, inventory, provenance, record_extension,
    report_id, run_pytest, verify_nodes, verify_run,
)

TARGET = "tests/test_jax_cuda_only_tier2.py"
MODES = ("0", "1")


class CudaAudit(Audit):
    default_capability = "cuda"

    def pytest_collection_finish(self, session):
        super().pytest_collection_finish(session)
        self.session = session
        selected = [item.nodeid for item in session.items]
        if len(selected) != len(self.tests) or set(selected) != self.tests.keys():
            self.errors.append("CUDA selection differs from collection")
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
    if (not isinstance(env, dict) or env.get("JAX_PLATFORMS") != "cuda"
            or env.get("jax_enable_x64") is not (mode == "1")
            or not isinstance(env.get("devices"), list) or not env["devices"]
            or any(not isinstance(d, dict) or d.get("platform") not in ("gpu", "cuda")
                   for d in env["devices"])
            or not exact_fields(env.get("cpu_count"), 0)):
        raise ValueError(f"expected CUDA-only JAX with x64={mode}: {env}")


def probe(env, mode):
    import jax

    env.update(JAX_PLATFORMS=os.environ["JAX_PLATFORMS"], jax_enable_x64=jax.config.jax_enable_x64)
    devices = jax.local_devices()
    env["devices"] = [dict(name=d.device_kind, platform=d.platform) for d in devices]
    try:
        env["cpu_count"] = len(jax.local_devices(backend="cpu"))
    except RuntimeError as exc:
        cpu = "(?:cpu|'cpu'|\"cpu\")"
        if not re.match(
            rf"^(?:unknown backend:? {cpu}|no visible {cpu} (?:devices?|backend)|"
            rf"(?:backend {cpu}|{cpu} backend) (?:is )?"
            r"(?:not available|unavailable|not in the list of known backends))(?=[ .:]|$)",
            str(exc), re.IGNORECASE,
        ):
            raise
        env.update(cpu_count=0, cpu_backend_error=str(exc))
    check_environment(env, mode)
    x = jax.device_put(jax.numpy.asarray(1.5), devices[0])
    y = jax.jit(lambda value: value * 2)(x).block_until_ready()
    env.update(dtype=str(y.dtype), on_gpu=y.devices() == {devices[0]}, value=float(y))
    check_computation(env, mode)


def check_computation(env, mode):
    if (env.get("dtype") != ("float64" if mode == "1" else "float32")
            or env.get("on_gpu") is not True or env.get("value") != 3.0):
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


def child_environment(mode):
    env = dict(os.environ, JAX_PLATFORMS="cuda", JAX_ENABLE_X64=mode)
    for key in ("JAX_PLATFORM_NAME", "XLA_BACKEND"):
        env.pop(key, None)
    return env


def collect_manifest():
    import pytest

    audit = CudaAudit({}, inventory(TARGET))
    with redirect_stdout(sys.stderr):
        status = pytest.main(["--collect-only", "--strict-markers", "-p", "no:cacheprovider",
                              "-p", "no:terminal", TARGET], plugins=[audit])
    if status or audit.errors or audit.files or audit.declared or not audit.tests:
        raise ValueError(f"incomplete CUDA collection: {status}, {audit.errors}, {audit.declared}")
    print(json.dumps(sorted(audit.tests)))


def collected_ids(mode):
    env = child_environment(mode)
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    for key in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS"):
        env.pop(key, None)
    result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--collect", mode],
                            env=env, text=True, capture_output=True)
    if result.returncode:
        raise ValueError(f"CUDA collection failed x64={mode}: {result.stderr}")
    return set(json.loads(result.stdout))


def verify_stage(stage, mode, sha, declared):
    verify_run(stage, sha)
    if stage.get("target_file") != TARGET or stage.get("mode") != mode or not declared:
        raise ValueError(f"invalid CUDA stage x64={mode}")
    check_environment(stage.get("environment"), mode)
    check_computation(stage["environment"], mode)
    nodes = verify_nodes(stage, declared, {})
    if set(nodes) != collected_ids(mode):
        raise ValueError(f"incomplete CUDA execution x64={mode}")


def verify_extensions(stages):
    if any(stages["0"][key] != stages["1"][key] for key in ("extension", "sha256")):
        raise ValueError("CUDA stages used different extensions")


def verify_jax_cuda_report(data, expected_sha):
    if (not isinstance(data, dict) or data.get("git_sha") != expected_sha
            or data.get("dirty") is not False or not exact_fields(data.get("exit"), 0)
            or "error" in data or data.get("target_file") != TARGET
            or not isinstance(data.get("stages"), dict) or set(data["stages"]) != set(MODES)):
        raise ValueError("invalid CUDA summary revision, status or modes")
    stages = data["stages"]
    _, declared = inventory(TARGET)
    for mode in MODES:
        verify_stage(stages[mode], mode, expected_sha, declared)
    verify_extensions(stages)


def run(report_dir):
    data = dict(provenance(), target_file=TARGET, stages={}, exit=1)
    directory = report_dir / report_id(data, "jax-cuda")
    summary = directory / "summary.json"
    check_report_path(summary)
    directory.mkdir(parents=True)
    try:
        if data["dirty"]:
            raise ValueError("dirty checkout")
        _, declared = inventory(TARGET)
        for mode in MODES:
            path = directory / f"x64-{mode}.json"
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--child", mode, "--output", str(path)],
                env=child_environment(mode),
            )
            if path.exists():
                data["stages"][mode] = json.loads(path.read_text())
            result.check_returncode()
            verify_stage(data["stages"][mode], mode, data["git_sha"], declared)
        verify_extensions(data["stages"])
        data["exit"] = 0
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        data["error"] = repr(exc)
        print(exc, file=sys.stderr)
    finally:
        summary.write_text(json.dumps(data, indent=2))
        print("Summary", summary)
    return data["exit"]


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--collect", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--report-dir", type=Path, default=Path("target/required-archive"))
    parser.add_argument("--verify-report", type=Path)
    parser.add_argument("--expected-sha")
    parser.add_argument("--child", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.collect:
        return collect_manifest()
    if args.child:
        if not args.output:
            parser.error("--child requires --output")
        check_report_path(args.output)
        return child(args.child, args.output)
    if args.verify_report:
        if not args.expected_sha:
            parser.error("--verify-report requires --expected-sha")
        try:
            verify_jax_cuda_report(json.loads(args.verify_report.read_text()), args.expected_sha)
        except ValueError as exc:
            parser.error(str(exc))
        return 0
    return run(args.report_dir)


if __name__ == "__main__":
    sys.exit(main())
