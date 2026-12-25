# Contributing to `rtgeomdl`

Thank you for contributing to `rtgeomdl`!

## Core Engineering Rules

1. **Scope First:** Read [`SCOPE.md`](./SCOPE.md) before proposing new features. `rtgeomdl` focuses on four verbs: **Evaluate, Project, Fit, Differentiate**.
2. **Oracle-First Verification:** Every numerical feature or bug fix must include an independent verification oracle (closed-form analytical golden, cross-library parity against verified `geomdl`/`scipy` paths, geometric invariants, or finite-difference checks).
3. **Zero `unsafe` in Core:** `crates/rtgeomdl-core` enforces `#![forbid(unsafe_code)]`.
4. **Public API Discipline:**
   - All internal modules in `rtgeomdl-core` stay `pub(crate)`; public Rust items are explicitly re-exported at the crate root and locked by `crates/rtgeomdl-core/api_snapshot.txt`.
   - Public Python exports are locked by `tests/python_public_api_snapshot.json` and `tests/test_governance_and_ffi.py`.
   - Any intentional API change must update the corresponding snapshot in the same PR.

## Local Verification Checklist

```bash
python3 scripts/check_source.py
cargo clippy -p rtgeomdl-core --no-default-features --all-targets -- -D warnings
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p rtgeomdl-core
cargo test -p rtgeomdl-core --no-default-features
cargo test -p rtgeomdl-core --no-default-features --features diff
cargo test -p rtgeomdl-core --no-default-features --features parallel
cargo test -p rtgeomdl-core
uv run --no-sync maturin develop --release
uv run --no-sync pytest -v
```

## Required Python validation

The lightweight dev environment can still run pytest with optional bridges absent.
For the full gate from the checkout root, use Python 3.12 and a matching Torch build.

```bash
uv sync --locked --no-install-project --extra dev --extra torch --extra jax
uv run --no-sync maturin develop --release
uv run --no-sync python scripts/check_required_runner.py
uv run --no-sync python scripts/require_tests.py cpu
```

CI installs CPU Torch from its CPU index. The runner checks JAX CPU JIT and
Torch compiled forward/backward, then runs the entire tests tree. Use unique
module names matching `test_*.py` or `*_test.py` at any depth. Every matching
file must produce items. Helpers should use other names. Collection skips,
deselection, missing phases, unexpected skips and xfail/xpass fail the gate.
Keep optional imports for developer runs. Required dependencies must import
before collection. The x32 JAX fixture sets and restores precision per test.

Use a `device` parameter or `@pytest.mark.requires_capability("mps")` or
`"cuda"` for hardware cases. Use `@pytest.mark.cuda_graph` for actual Triton
graph parity. A skip must match the unavailable capability and its documented
reason in `scripts/require_tests.py`. The local design checker is optional
only when absent. Available devices run even during CPU validation.

Run the same command with `mps` or `cuda` on the corresponding hardware.
These modes additionally require device forward/backward and a passing MPS
case or CUDA/Triton graph case. Missing hardware fails explicitly. MPS fallback
is disabled. Hosted CPU CI does not certify accelerators.

Archive `target/required-<device>.json` before rerunning. It records revision,
dirty state, extension hash, versions and per-node outcomes. Executed counts
include call-phase skips. Failed counts include setup and teardown failures.
Collection errors are separate. CI uploads the CPU report even on test failure.
Release verification depends on reusable CI, strict docs, Linux and macOS
wheels and the sdist rebuild. All three publication jobs require verification.
Nightly fuzz campaigns and device runs remain separate.

Required runs reject inherited `PYTEST_ADDOPTS`, `PYTEST_PLUGINS`, configured
`addopts`, discovery overrides and `--runxfail`. Third-party plugin autoload is
disabled. Use ordinary pytest for developer selections. The runner also checks
directly declared test functions and Test-class methods against collection,
including definitions hidden with `__test__ = False`. Duplicate test functions,
async tests, methods and Test classes in one scope fail before module import.
Separate classes may reuse method names and one test may have many parameters. Keep helper names outside
these conventions. Generated cases are audited from collection onwards.
MPS validation requires a passing MPS case marked `mps_parity` that compares
device results with CPU results.

Run `uv run --no-sync python scripts/check_workflows.py` in the dev environment
to check the reusable CI and release jobs and exercise negative mutations.
The checker matches complete required commands and the supported conditions.
It checks unfiltered PRs, matrix runner binding and the verification dependency
of release jobs using the PyPI or GitHub release actions or direct `cargo publish`
lines. Extend the recognizer when introducing a different publication mechanism.
Update it alongside intentional workflow changes. It does not execute Actions
or establish hosted runner availability.
