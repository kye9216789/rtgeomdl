"""Check the CI and publication contracts offline, including negative mutations."""

from copy import deepcopy
from pathlib import Path
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1] / ".github/workflows"
PUBLISHERS = ("publish-pypi", "publish-crates", "github-release")
CI_JOBS = ("msrv", "rust", "audit", "python", "macos", "python-torch", "python-jax", "wasm")
GATES = ("audit", "docs", "linux", "macos", "sdist", "wasm")
ML = "uv run --no-sync python scripts/require_tests.py cpu"
BUILD = "uv run --no-sync maturin develop --release"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def blocking(job, name, condition=None):
    require(job.get("if") == condition and job.get("continue-on-error", False) is False,
            f"{name} must block on failure")
    require("defaults" not in job and "shell" not in job, f"{name} must use default shell")


def command(job, expected, condition=None):
    matches = [s for s in job["steps"] if s.get("run", "").strip() == expected]
    require(len(matches) == 1, f"expected one blocking command: {expected}")
    blocking(matches[0], expected, condition)
    return matches[0]


def action(job, prefix, condition=None):
    matches = [s for s in job["steps"] if s.get("uses", "").startswith(prefix + "@")]
    require(len(matches) == 1, f"expected one action: {prefix}")
    step = matches[0]
    blocking(step, prefix, condition)
    if prefix == "astral-sh/setup-uv":
        require(step["uses"] == "astral-sh/setup-uv@v5", "wrong setup-uv version")
    return step.get("with", {})


def publishes(job):
    """Recognize the two release actions and direct Cargo publish commands we use."""
    for step in job.get("steps", []):
        action_name = step.get("uses", "").partition("@")[0].lower()
        if action_name in {"pypa/gh-action-pypi-publish", "softprops/action-gh-release"}:
            return True
        if any(line.split()[:2] == ["cargo", "publish"]
               for line in step.get("run", "").splitlines()):
            return True
    return False


def check_crates(job):
    steps = [s for s in job["steps"] if publishes({"steps": [s]})]
    names = ["Publish rtgeomdl-basis", "Publish rtgeomdl-core"]
    require([s.get("name") for s in steps] == names, "publish basis before core")
    for step, crate in zip(steps, ("rtgeomdl-basis", "rtgeomdl-core")):
        blocking(step, crate)
        require(step.get("env", {}).get("CARGO_REGISTRY_TOKEN") == "${{ secrets.CARGO_REGISTRY_TOKEN }}",
                "missing registry token binding")
        script = step["run"]
        require(script.startswith('''if [ -z "$CARGO_REGISTRY_TOKEN" ]; then
  echo "CARGO_REGISTRY_TOKEN not configured; skipping crates.io publish."
  exit 0
fi
'''), "missing explicit token skip")
        version = "${BASIS_VERSION}" if crate == "rtgeomdl-basis" else "${CORE_VERSION}"
        request = ('curl -sS --connect-timeout 10 --max-time 30 -o /dev/null -w "%{http_code}" '
                   f'-H "User-Agent: rtgeomdl-release-workflow" "https://crates.io/api/v1/crates/{crate}/{version}"')
        publish = f'''STATUS=$({request})
if [ "$STATUS" = "200" ]; then
  echo "{crate} {version} is already published; skipping."
elif [ "$STATUS" = "404" ]; then
  cargo publish -p {crate}
else
  echo "Unexpected crates.io HTTP status ${{STATUS}} for {crate}."
  exit 1
fi'''
        require(script.rstrip().endswith(publish) and script.count("cargo publish") == 1,
                f"invalid publication policy for {crate}")
    basis, core = (s["run"] for s in steps)
    require('cargo metadata --no-deps --format-version 1' in basis
            and 'if [ "$BASIS_VERSION" != "$CORE_VERSION" ]; then' in basis,
            "missing crate version comparison")
    wait = r'''if ! timeout 180s bash -eo pipefail <<'WAIT'
until [ "$(curl -sS --connect-timeout 10 --max-time 30 -o /dev/null -w "%{http_code}" -H "User-Agent: rtgeomdl-release-workflow" "https://crates.io/api/v1/crates/rtgeomdl-basis/${BASIS_VERSION}")" = "200" ] &&
  curl -fsS --connect-timeout 10 --max-time 30 -H "User-Agent: rtgeomdl-release-workflow" "https://index.crates.io/rt/ge/rtgeomdl-basis" |
  grep -F "\"vers\":\"${BASIS_VERSION}\"" >/dev/null
do
  sleep 5
done
WAIT
then
  echo "Timed out or failed waiting for rtgeomdl-basis ${BASIS_VERSION} on crates.io and its sparse index."
  exit 1
fi'''
    require(wait in core, "missing bounded API and sparse index propagation gate")


def ci_runner(name):
    if name == "macos":
        labels = '["self-hosted","macOS","ARM64","local-mac","ephemeral"]'
        hosted = "macos-latest"
    else:
        labels = '["self-hosted","Linux","X64","ubuntu-2404","ephemeral"]'
        hosted = "ubuntu-latest"
    return (
        "${{ fromJSON( "
        "github.repository == 'kye9216789/rtgeomdl' && "
        "startsWith(github.workflow_ref, 'kye9216789/rtgeomdl/.github/workflows/ci.yml@') && "
        "inputs.use_github_hosted != true && "
        "(github.event_name == 'push' || github.event_name == 'workflow_dispatch' || "
        "(github.event_name == 'pull_request' && github.event.pull_request.head.repo.full_name == 'kye9216789/rtgeomdl')) && "
        f"'{labels}' || '\"{hosted}\"') " "}}"
    )


def check_wasm(job, *, release):
    require(job["runs-on"] == ("ubuntu-latest" if release else ci_runner("wasm")), "wrong WASM runner")
    action(job, "actions/checkout")
    rust = action(job, "dtolnay/rust-toolchain")
    require(rust.get("targets") == "wasm32-unknown-unknown"
            and any(s.get("uses") == "dtolnay/rust-toolchain@1.90.0" for s in job["steps"]),
            "missing WASM toolchain")
    require(action(job, "actions/setup-node").get("node-version") in ("22", "24"), "wrong Node version")
    install = command(job, '''metadata=$(cargo metadata --manifest-path crates/rtgeomdl-wasm/Cargo.toml --format-version 1)
WB_VER=$(jq -er '.packages[] | select(.name == "wasm-bindgen") | .version' <<< "$metadata")
cargo install --locked wasm-bindgen-cli --version "$WB_VER"''')
    dist = "dist" if release else "/tmp/rtgeomdl-wasm-dist"
    build = command(job, f'''python3 scripts/build_wasm.py --stage-dir /tmp/rtgeomdl-wasm-stage --out-dir {dist}
mkdir /tmp/rtgeomdl-wasm-extract
tar -xzf {dist}/rtgeomdl-wasm-v*.tar.gz -C /tmp/rtgeomdl-wasm-extract
node crates/rtgeomdl-wasm/tests/node_parity.mjs --pkg-dir /tmp/rtgeomdl-wasm-extract''')
    require(job["steps"].index(install) < job["steps"].index(build), "install CLI before building")
    if release:
        require(action(job, "actions/upload-artifact") == {
            "name": "wasm-bundle", "path": "dist/rtgeomdl-wasm-v*.tar.gz", "if-no-files-found": "error",
        }, "upload only the WASM bundle")
    else:
        require(rust.get("components") == "clippy", "missing WASM clippy")
        command(job, '''cargo check --manifest-path crates/rtgeomdl-wasm/Cargo.toml --target wasm32-unknown-unknown
cargo clippy --manifest-path crates/rtgeomdl-wasm/Cargo.toml --all-targets -- -D warnings
cargo clippy --manifest-path crates/rtgeomdl-wasm/Cargo.toml --target wasm32-unknown-unknown -- -D warnings
cargo test --manifest-path crates/rtgeomdl-wasm/Cargo.toml --lib''')
    for step in job["steps"]:
        if "run" in step:
            require(step.get("env", {}).get("RUSTUP_TOOLCHAIN") == "1.90.0", "wrong WASM toolchain")


def check_downloads(job, wasm_path=None):
    expected = [{"pattern": "wheels-*", "merge-multiple": True, "path": "dist"}]
    if wasm_path:
        expected.append({"name": "wasm-bundle", "path": wasm_path})
    downloads = [s for s in job["steps"] if s.get("uses", "").startswith("actions/download-artifact@")]
    for step in downloads:
        blocking(step, "download")
    require([s.get("with") for s in downloads] == expected, "unexpected release downloads")


def check_rust(rust):
    require(action(rust, "dtolnay/rust-toolchain").get("components") == "clippy", "missing clippy")
    command(rust, "cargo test --workspace")
    command(rust, "cargo test -p rtgeomdl-core --test public_api_snapshot")
    basis_modes = ("--no-default-features", "--features exact-recovery")
    for flags in basis_modes:
        command(rust, f"cargo test -p rtgeomdl-basis {flags} --test alloc_count -- --test-threads=1")
    for flags in (*basis_modes, "--all-features"):
        command(rust, f"cargo test -p rtgeomdl-basis {flags}")
        command(rust, f"cargo clippy -p rtgeomdl-basis {flags} --all-targets -- -D warnings")
    basis_doc = command(rust, "cargo doc --no-deps -p rtgeomdl-basis --all-features")
    require(basis_doc.get("env", {}).get("RUSTDOCFLAGS") == "-D warnings", "basis rustdoc warnings")
    for flags in ("", " --no-default-features", " --no-default-features --features diff",
                  " --no-default-features --features parallel"):
        command(rust, "cargo test -p rtgeomdl-core" + flags)
    command(rust, "python3 scripts/check_source.py")
    command(rust, "cargo clippy --workspace --all-targets -- -D warnings")
    command(rust, "cargo check -p rtgeomdl-py --features pyo3/extension-module")
    for flags in ("", " --features diff", " --features parallel"):
        command(rust, f"cargo clippy -p rtgeomdl-core --no-default-features{flags} --all-targets -- -D warnings")
    doc = command(rust, "cargo doc --no-deps -p rtgeomdl-core")
    require(doc.get("env", {}).get("RUSTDOCFLAGS") == "-D warnings", "rustdoc warnings")


def check_audit(audit):
    action(audit, "actions/checkout")
    installs = ("dtolnay/rust-toolchain@1.90.0", "taiki-e/install-action@cargo-deny")
    for use in installs:
        action(audit, use.split("@")[0])
    for line in ("cargo deny --all-features check", "cargo deny --manifest-path crates/rtgeomdl-wasm/Cargo.toml check",
                 "cargo package -p rtgeomdl-basis -p rtgeomdl-core"):
        step = command(audit, line)
        require(step.get("env", {}).get("RUSTUP_TOOLCHAIN") == "1.90.0",
                "wrong WASM audit toolchain" if "--manifest-path" in line else "wrong audit toolchain")
        earlier = audit["steps"][:audit["steps"].index(step)]
        for use in installs:
            require(any(s.get("uses") == use for s in earlier), f"missing {use} before {line}")


MINORS = ["3.10", "3.11", "3.12", "3.13"]
MATRIX_PYTHON = "${{ matrix.python }}"
ABI_AUDIT = "uvx --python 3.12 abi3audit --strict dist/*.whl"
TARGETS = {
    "linux": [
        {"target": arch, "runner": runner, "manylinux": policy}
        for policy in ("manylinux_2_28", "musllinux_1_2")
        for arch, runner in (("x86_64", "ubuntu-latest"), ("aarch64", "ubuntu-24.04-arm"))
    ],
    "macos": [
        {"target": "aarch64-apple-darwin", "runner": "macos-15"},
        {"target": "x86_64-apple-darwin", "runner": "macos-15-intel"},
    ],
}


def wheel_smoke(directory):
    return f'''for minor in {" ".join(MINORS)}; do
  envdir="$RUNNER_TEMP/wheel-$minor"
  uv venv --python "$minor" "$envdir"
  uv pip install --python "$envdir/bin/python" --only-binary=:all: {directory}/*-cp310-abi3-*.whl
  "$envdir/bin/python" -I scripts/smoke_release.py
done'''


def check_python_matrix(job):
    require(job.get("strategy") == {"fail-fast": False, "matrix": {"python": MINORS}},
            "wrong Linux Python matrix")
    require(job.get("env", {}).get("UV_PYTHON") == MATRIX_PYTHON
            and all("UV_PYTHON" not in step.get("env", {}) for step in job["steps"]),
            "bind UV_PYTHON to the matrix")
    command(job, '''uv pip install --python .venv/bin/python "jax[cpu]==0.6.2"
uv run --no-sync pytest -v tests/test_jax_fixed_basis.py''', "matrix.python == '3.10'")
    build = ".venv/bin/maturin build --release --out dist -i .venv/bin/python"
    command(job, "\n".join((build, ABI_AUDIT, wheel_smoke("dist"))), "matrix.python == '3.12'")


def check_release_runners(jobs):
    for name, job in jobs.items():
        if name in TARGETS:
            require(job.get("runs-on") == "${{ matrix.runner }}" and job.get("strategy") == {
                "fail-fast": False, "matrix": {"include": TARGETS[name]},
            }, f"wrong hosted wheel matrix for {name}")
        else:
            require(job.get("runs-on") == "ubuntu-latest" and "strategy" not in job,
                    f"wrong hosted runner for {name}")


def check(ci, release):
    events = ci.get("on", ci.get(True, {}))
    require("workflow_call" in events, "CI must be reusable")
    dispatch = events.get("workflow_dispatch") or {}
    option = dispatch.get("inputs", {}).get("use_github_hosted", {})
    require(option.get("default") is False and option.get("required") is False
            and option.get("type") == "boolean", "missing hosted runner override")
    require("pull_request" in events and events["pull_request"] in (None, {}),
            "CI must run on unfiltered pull requests")
    require("defaults" not in ci and "defaults" not in release, "unexpected shell defaults")
    jobs = ci["jobs"]
    require(not any(publishes(job) for job in jobs.values()), "CI cannot publish")
    require(set(jobs) == set(CI_JOBS), "unexpected CI job graph")
    for name in CI_JOBS:
        job = jobs[name]
        blocking(job, name)
        require("needs" not in job, f"{name} must run independently")
        if name == "python":
            check_python_matrix(job)
        else:
            require("strategy" not in job, f"{name} must run once")
        require(job.get("timeout-minutes") == 45, f"wrong timeout for {name}")
        require(job["runs-on"] == ci_runner(name), f"wrong runner for {name}")
        action(job, "actions/checkout")
        if name in ("python", "macos", "python-torch", "python-jax"):
            version = MATRIX_PYTHON if name == "python" else "3.12"
            require(action(job, "astral-sh/setup-uv").get("python-version") == version,
                    "missing CPython")
    msrv = jobs["msrv"]
    require(msrv["runs-on"] == ci_runner("msrv"), "unexpected MSRV runner")
    action(msrv, "actions/checkout")
    action(msrv, "dtolnay/rust-toolchain")
    require(any(step.get("uses") == "dtolnay/rust-toolchain@1.86.0" for step in msrv["steps"]),
            "missing Rust 1.86.0")
    command(msrv, "cargo +1.86.0 check -p rtgeomdl-core")
    command(msrv, "cargo +1.86.0 check -p rtgeomdl-core --no-default-features")
    command(msrv, "cargo +1.86.0 check -p rtgeomdl-py --features pyo3/extension-module")
    for flags in ("--no-default-features", "--features exact-recovery"):
        command(msrv, f"cargo +1.86.0 check -p rtgeomdl-basis {flags}")
    rust = jobs["rust"]
    check_rust(rust)
    macos = jobs["macos"]
    check_rust(macos)
    prepare = command(macos, '''uv python install 3.12
interpreter=$(uv python find --system 3.12)
dirname "$interpreter" >> "$GITHUB_PATH"''')
    steps = macos["steps"]
    require(any(step.get("uses") == "astral-sh/setup-uv@v5" for step in steps[:steps.index(prepare)])
            and steps.index(prepare) < steps.index(command(macos, "python3 scripts/check_source.py")),
            "prepare macOS Python before source checks")
    install = command(rust, "rustup target add wasm32-unknown-unknown", "runner.os == 'Linux'")
    wasm = command(rust, "cargo check -p rtgeomdl-basis --no-default-features --target wasm32-unknown-unknown",
                   "runner.os == 'Linux'")
    require(rust["steps"].index(install) < rust["steps"].index(wasm), "install wasm before check")
    command(rust, "cargo test --manifest-path fuzz/Cargo.toml --lib", "runner.os == 'Linux'")
    check_wasm(jobs["wasm"], release=False)
    check_audit(jobs["audit"])
    for name in ("python", "macos"):
        command(jobs[name], "uv sync --locked --no-install-project --extra dev")
        command(jobs[name], BUILD)
        command(jobs[name], "uv run --no-sync pytest -v")
        command(jobs[name], "uv run --no-sync python scripts/check_workflows.py")
    for framework in ("torch", "jax"):
        ml = jobs[f"python-{framework}"]
        command(ml, '''uv venv --clear --python 3.12
uv sync --locked --no-install-project --extra dev
uv pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4"
uv pip install "jax[cpu]>=0.4.38"''')
        command(ml, BUILD)
        command(ml, f"{ML} --framework {framework}")
        report = action(ml, "actions/upload-artifact", "always()")
        require(report == {"name": f"required-cpu-{framework}-results",
                           "path": f"target/required-cpu-{framework}.json",
                           "if-no-files-found": "error"}, "required CPU report must be retained")
    command(jobs["python-torch"], "uv run --no-sync python scripts/check_required_runner.py")
    command(jobs["python-torch"], "uv run --no-sync python -I scripts/verify_device.py cpu")

    jobs = release["jobs"]
    check_release_runners(jobs)
    for name in (*GATES, "verify"):
        blocking(jobs[name], name)
        if name != "verify":
            require("needs" not in jobs[name], f"unexpected prerequisite for {name}")
    require(not any(job.get("uses") == "./.github/workflows/ci.yml" for job in jobs.values()),
            "release must not duplicate CI")
    audit = jobs["audit"]
    require(audit["runs-on"] == "ubuntu-latest", "wrong audit runner")
    check_audit(audit)
    require(action(jobs["docs"], "astral-sh/setup-uv").get("python-version") == "3.12",
            "wrong docs Python")
    command(jobs["docs"], "uv sync --locked --no-install-project --extra docs")
    command(jobs["docs"], "uv run --no-sync mkdocs build --strict")
    for name in ("linux", "macos", "sdist"):
        settings = action(jobs[name], "PyO3/maturin-action")
        require(settings.get("rust-toolchain") == "1.90.0", f"wrong Maturin toolchain for {name}")
        require(settings.get("command", "build") == ("sdist" if name == "sdist" else "build"),
                f"wrong build mode for {name}")
        if name in TARGETS:
            require(settings.get("args") == "--release --out dist -i python3.12"
                    and settings.get("target") == "${{ matrix.target }}", "wrong wheel build")
            if name == "linux":
                require(settings.get("manylinux") == "${{ matrix.manylinux }}", "wrong Linux policy")
        action(jobs[name], "actions/upload-artifact")
    for name in ("macos", "verify"):
        require(action(jobs[name], "actions/setup-python").get("python-version") == "3.12",
                f"wrong build Python for {name}")
        action(jobs[name], "astral-sh/setup-uv")
    command(jobs["macos"], wheel_smoke("dist"))
    glibc = "matrix.manylinux == 'manylinux_2_28'"
    action(jobs["linux"], "astral-sh/setup-uv", glibc)
    command(jobs["linux"], wheel_smoke("dist"), glibc)
    alpine = rf'''for minor in {" ".join(MINORS)}; do
  docker run --rm -v "$PWD:/checkout:ro" -w /checkout "python:$minor-alpine" \
    sh -ec 'python -m venv /tmp/smoke; /tmp/smoke/bin/python -m pip install --only-binary=:all: dist/*-cp310-abi3-*.whl; /tmp/smoke/bin/python -I scripts/smoke_release.py'
done'''
    command(jobs["linux"], alpine, "matrix.manylinux == 'musllinux_1_2'")
    check_wasm(jobs["wasm"], release=True)
    verify = jobs["verify"]
    check_downloads(verify, "wasm-dist")
    require(verify.get("needs") == list(GATES), "missing verification dependency")
    command(verify, "python -m pip wheel --no-deps --no-cache-dir --wheel-dir rebuilt dist/*.tar.gz")
    command(verify, '''args=()
if [[ "$GITHUB_REF_TYPE" == tag ]]; then
  args+=(--tag "$GITHUB_REF_NAME")
fi
python scripts/check_release.py --dist dist --rebuilt rebuilt --wasm-dist wasm-dist "${args[@]}"''')
    command(verify, ABI_AUDIT)
    command(verify, wheel_smoke("rebuilt"))
    github = jobs["github-release"]
    check_crates(jobs["publish-crates"])
    for job, name in (
        (verify, "Rebuild the sdist on Linux"),
        (verify, "Verify Cargo, tag and distribution versions"),
        (jobs["publish-crates"], "Publish rtgeomdl-basis"),
        (jobs["publish-crates"], "Publish rtgeomdl-core"),
    ):
        step, = [s for s in job["steps"] if s.get("name") == name]
        require(step.get("env", {}).get("RUSTUP_TOOLCHAIN") == "1.90.0", f"wrong toolchain for {name}")
    pypi = jobs["publish-pypi"]
    check_downloads(github, "dist")
    check_downloads(pypi)
    command(github, '''cd dist
export LC_ALL=C
files=(*)
test -f "rtgeomdl-${GITHUB_REF_NAME#v}.tar.gz"
test -f "rtgeomdl-wasm-${GITHUB_REF_NAME}.tar.gz"
test "${#files[@]}" -eq 8
sha256sum "${files[@]}" > SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt''')
    assets = action(github, "softprops/action-gh-release")
    require(assets.get("fail_on_unmatched_files") is True and
            assets.get("files", "").splitlines() == [
                "dist/*.whl", "dist/*.tar.gz", "dist/SHA256SUMS.txt",
            ], "GitHub Release must include checksums")
    command(pypi, '''mkdir packages
files=(dist/*.whl "dist/rtgeomdl-${GITHUB_REF_NAME#v}.tar.gz")
test "${#files[@]}" -eq 7
cp "${files[@]}" packages/''')
    require(action(pypi, "pypa/gh-action-pypi-publish").get("packages-dir") == "packages",
            "PyPI must publish only staged distributions")
    publishers = {name for name, job in jobs.items() if publishes(job)}
    require(set(PUBLISHERS) <= publishers, "missing publication step")
    for name in publishers:
        job = jobs[name]
        blocking(job, name, "startsWith(github.ref, 'refs/tags/v')")
        needs = job.get("needs", [])
        require(needs == "verify" or needs == ["verify"],
                f"{name} must depend on verify")


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ci, cls.release = [yaml.safe_load((ROOT / name).read_text())
                               for name in ("ci.yml", "release.yml")]

    def test_current(self):
        check(self.ci, self.release)

    def test_pull_request_and_runner_binding(self):
        for trigger in ("missing", {"paths": ["docs/**"]}, {"types": ["closed"]}):
            with self.subTest(trigger=trigger):
                ci = deepcopy(self.ci)
                events = ci.get("on", ci.get(True))
                if trigger == "missing":
                    del events["pull_request"]
                else:
                    events["pull_request"] = trigger
                with self.assertRaises(ValueError):
                    check(ci, self.release)
        expected = ci_runner("rust")
        for runner in ("macos-latest", "${{ matrix.other }}", "ubuntu-latest",
                       expected.replace("github.workflow_ref", "github.ref"),
                       expected.replace("inputs.use_github_hosted != true", "true"),
                       expected.replace("github.event.pull_request.head.repo.full_name", "github.repository")):
            with self.subTest(runner=runner):
                ci = deepcopy(self.ci)
                ci["jobs"]["rust"]["runs-on"] = runner
                with self.assertRaises(ValueError):
                    check(ci, self.release)
    def test_additional_publishers(self):
        for name in PUBLISHERS:
            with self.subTest(publisher=name):
                release = deepcopy(self.release)
                extra = release["jobs"]["extra"] = deepcopy(release["jobs"][name])
                check(self.ci, release)
                del extra["needs"]
                with self.assertRaises(ValueError):
                    check(self.ci, release)
                extra["needs"] = "verify"
                extra["if"] = "always()"
                with self.assertRaises(ValueError):
                    check(self.ci, release)
                ci = deepcopy(self.ci)
                ci["jobs"]["extra"] = deepcopy(self.release["jobs"][name])
                with self.assertRaises(ValueError):
                    check(ci, self.release)

    def test_required_report(self):
        ci = deepcopy(self.ci)
        report = action(ci["jobs"]["python-torch"], "actions/upload-artifact", "always()")
        report["if-no-files-found"] = "ignore"
        with self.assertRaises(ValueError):
            check(ci, self.release)

    def test_ml_invocation(self):
        for changes in ({"run": "echo " + ML}, {"run": ML + " || true"}, {"run": "true"},
                        {"if": "false"}, {"continue-on-error": True}, {"shell": "echo {0}"}):
            with self.subTest(changes=changes):
                ci = deepcopy(self.ci)
                step = next(s for s in ci["jobs"]["python-torch"]["steps"] if s.get("run") == ML + " --framework torch")
                step.update(changes)
                with self.assertRaises(ValueError):
                    check(ci, self.release)

    def test_jobs_cannot_skip_or_swallow_failures(self):
        for original, names in ((self.ci, CI_JOBS),
                                (self.release, (*GATES, "verify", *PUBLISHERS))):
            for name in names:
                for changes in ({"if": "always()"}, {"continue-on-error": True}):
                    with self.subTest(name=name, changes=changes):
                        ci, release = deepcopy((self.ci, self.release))
                        workflow = ci if original is self.ci else release
                        workflow["jobs"][name].update(changes)
                        with self.assertRaises(ValueError):
                            check(ci, release)

    def test_removed_and_softened_commands(self):
        for name, text in (("docs", "mkdocs"), ("verify", "check_release.py"),
                           ("verify", "smoke_release.py"), ("linux", "docker run"),
                           ("macos", "smoke_release.py"), ("rust", "--features parallel"),
                           ("msrv", "check -p rtgeomdl-core"), ("msrv", "--no-default-features"),
                           ("msrv", "extension-module"), ("msrv", "rtgeomdl-basis --features exact-recovery"),
                           ("rust", "cargo test -p rtgeomdl-basis --all-features"),
                           ("rust", "--test alloc_count"), ("rust", "rustup target add"),
                           ("rust", "--target wasm32"), ("audit", "cargo package"),
                           ("audit", "cargo deny --all-features"), ("audit", "cargo deny --manifest-path"),
                           ("python-torch", ML)):
            for remove in (True, False):
                with self.subTest(name=name, text=text, remove=remove):
                    ci, release = deepcopy((self.ci, self.release))
                    steps = (ci if name in ci["jobs"] and name != "macos" else release)["jobs"][name]["steps"]
                    step = next(s for s in steps if text in s.get("run", ""))
                    if remove:
                        steps.remove(step)
                    else:
                        step["continue-on-error"] = True
                    with self.assertRaises(ValueError):
                        check(ci, release)

    def test_crate_publication(self):
        for index, fragment in (
            (0, "cargo metadata"), (0, '!= "$CORE_VERSION"'), (1, "timeout 180s"),
            (1, "sleep 5"), (1, "index.crates.io/rt/ge/rtgeomdl-basis"), (1, "grep -F"),
            (1, ' = "200" ] &&'), (1, "--max-time 30"), (1, "exit 1"),
            (0, ' = "200"'), (1, ' = "200"'), (0, ' = "404"'), (1, ' = "404"'),
            (0, "exit 0"), (1, "exit 0"),
        ):
            with self.subTest(index=index, fragment=fragment):
                release = deepcopy(self.release)
                step = release["jobs"]["publish-crates"]["steps"][-2 + index]
                step["run"] = step["run"].replace(fragment, "removed")
                with self.assertRaises(ValueError):
                    check(self.ci, release)
        release = deepcopy(self.release)
        steps = release["jobs"]["publish-crates"]["steps"]
        steps[-2:] = reversed(steps[-2:])
        with self.assertRaises(ValueError):
            check(self.ci, release)

    def test_release_rustup_toolchain(self):
        for job, name in (
            ("verify", "Rebuild the sdist on Linux"),
            ("verify", "Verify Cargo, tag and distribution versions"),
            ("publish-crates", "Publish rtgeomdl-basis"),
            ("publish-crates", "Publish rtgeomdl-core"),
        ):
            with self.subTest(job=job, step=name):
                release = deepcopy(self.release)
                steps = release["jobs"][job]["steps"]
                step, = [s for s in steps if s.get("name") == name]
                step["env"]["RUSTUP_TOOLCHAIN"] = "stable"
                with self.assertRaises(ValueError):
                    check(self.ci, release)

    def test_release_assets(self):
        for name, key, value in (
            ("github-release", "files", "dist/*.whl\ndist/*.tar.gz"),
            ("publish-pypi", "packages-dir", "dist"),
        ):
            with self.subTest(name=name):
                release = deepcopy(self.release)
                release["jobs"][name]["steps"][-1]["with"][key] = value
                with self.assertRaises(ValueError):
                    check(self.ci, release)

    def test_release_edges(self):
        for name in GATES:
            with self.subTest(missing=name):
                release = deepcopy(self.release)
                release["jobs"]["verify"]["needs"].remove(name)
                with self.assertRaises(ValueError):
                    check(self.ci, release)
        for name in PUBLISHERS:
            with self.subTest(bypass=name):
                release = deepcopy(self.release)
                release["jobs"][name]["needs"] = "linux"
                with self.assertRaises(ValueError):
                    check(self.ci, release)


if __name__ == "__main__":
    unittest.main()
