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

The next release targets standard CPython 3.10–3.13 (`>=3.10,<3.14`). Its `cp310-abi3` wheels cover Linux including WSL2 (`x86_64`, `aarch64`, `manylinux_2_28`, `musllinux_1_2`) and macOS (`arm64`, `x86_64`). Windows and free-threaded builds are outside the prebuilt wheel targets.
Linux CI sets `UV_PYTHON` for each minor before the locked sync and pytest run.
Use `export UV_PYTHON=3.10` to override the checkout default of 3.12 locally.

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

All targets require CPU encoder training. MPS and CUDA also require their
own encoder training parameter, and CUDA requires fixed rational curve training.
Parametrize encoder training directly. The runner checks the resolved device
argument at call time and rejects indirect fixtures.
For CUDA release verification on Linux, install CUDA Torch with Triton and
select the matching `--extra jax-cuda12` or `--extra jax-cuda13` in place of
`--extra jax` above. CUDA 13 requires Python 3.11+. Check that the JAX CUDA plugin matches the driver.
Run both commands on the same clean checkout and build.

```bash
uv run --no-sync python scripts/require_tests.py cuda
uv run --no-sync python scripts/require_jax_cuda_tests.py
```

The full suite uses JAX CPU. The companion runs the entire CUDA-only module
in fresh processes with `JAX_PLATFORMS=cuda` and `JAX_ENABLE_X64=0` then `1`.
It rejects local CPU devices and all skips. Both commands archive revisioned
reports under `target/required-archive/`. The full suite also refreshes
`target/required-<device>.json`. Append `--verify-report PATH --expected-sha
"$(git rev-parse HEAD)"` to either command to check its device report or
companion `summary.json` against the current checkout. Start the companion
from a clean checkout. Verification collects the focused module in both
precision modes to compare all parameter IDs, so it needs the Python test
dependencies and extension. Collection alone does not require a CUDA device.

Reports record revision, dirty state, extension hash, versions and per-node
outcomes. Executed counts include call-phase skips. Use `phase_counts.call.passed`
for passing calls. Failed counts include setup and teardown failures.
Collection errors are separate. CI uploads each CPU report even on failure.
The CPU runner defaults to `--framework all`. CI runs files whose stem contains
a `jax` token with `--framework jax` and every other file, including encoder
training, with `--framework torch`. Both jobs install both frameworks because
each group includes mixed tests. Shard reports use `required-cpu-<framework>.json`
and must be verified with the same flag. MPS and CUDA require the full suite.

Tag a commit only after CI passes. Release verification depends on Cargo
audits and packaging, strict docs, Linux and macOS wheels, the extracted
WASM bundle and the sdist rebuild. Build one wheel per target with Python 3.12.
Run `abi3audit --strict` on the six wheels and smoke each wheel on all four
minors, including Alpine for musllinux. Repeat the four smokes on the wheel
rebuilt from the sdist. All three publication jobs require verification.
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
It checks unfiltered PRs, runner binding and the verification dependency
of release jobs using the PyPI or GitHub release actions or direct `cargo publish`
lines. Extend the recognizer when introducing a different publication mechanism.
Update it alongside intentional workflow changes. It does not execute Actions
or establish hosted runner availability.

## Single-span precision checks

Run `python -m pytest -q tests/test_curve_precision.py` with Torch and the
matching extension. These small CPU and MPS cases check values and first-order
pullbacks on a clamped unit Bézier span. They require no training. The
[reference](tests/bernstein_reference.py) uses exact fractions of the **quantized**
controls, weights, parameters and output cotangent. Pass the cotangent directly
to `autograd.grad` to avoid another rounded reduction. Only dynamic evaluation
has a parameter leaf. Check output and individual gradient dtypes even under AMP.

Add `--log-file=precision.log --log-file-level=INFO` to record the component
with the highest budget fraction per case and operation. The log includes its
index, absolute term scale and cancellation factor (undefined at zero).
Only the displayed numbers are rounded. Comparisons and peak selection are exact.

The prospective #252 policy uses the following componentwise screen for
ordinary, finite, normal arithmetic. For degree `p`, `n=p+1` controls, `m`
samples and `d` coordinates, charge two operations per dot-product term.
Use `b=4p+1` for basis recurrence and storage, `h=b+2n+5` for normalization,
homogeneous lift and contraction, and `q=2h+2` for the quotient. These depths
are first-order estimates, not error guarantees for arbitrary splines.

| Component | Polynomial depth | Rational depth |
| --- | --- | --- |
| Value | b+2n | q |
| Control VJP | b+2m | h+b+2m+6 |
| Weight VJP | N/A | q+h+b+2m+2d+8 |
| Parameter VJP | b+2n+2d+3 | q+h+b+2n+2d+8 |

For each component use its absolute term sum `S` before cancellation. For
example, with normalized positive basis rows `R`, the value scale is
`H=R @ abs(P)`, and the control scale is `R.T @ abs(seed)`. Bound the
weight derivative's difference by `abs(P)+H`. In the parameter derivative,
add the two lower-degree Bernstein terms when bounding their difference.

Let `u=eps/2` for each dtype and `E=S*k*u_A/(1-k*u_A)` for depth `k`
with `k*u_A < 1`. Fixed computation uses accumulation dtype `A` at least
FP32 and as wide as the inputs and requested return. The dynamic bridge uses
FP64. Compare each absolute error against `E + u64*abs(ref)`. Only for a
narrower output or leaf `T`, add `u_T*(abs(ref)+E) + minsub_T/2`. Keep the
original reference allowance even though the comparator now stays exact.
Do not tune this budget to observed maxima.

Reject nonfinite results. Classify range before converting to floats, even
when only the scale exceeds FP64. When `E >= abs(ref) > 0`, the absolute
test still applies but relative precision is unresolved. Distinguish an exact
structural zero from cancellation. Keep subnormal, overflow and extreme
intermediate cases separate. In particular, #268 tracks finite endpoints
corrupted by homogeneous overflow and gradient contamination. The normal
screen does not certify these cases or device residency.
