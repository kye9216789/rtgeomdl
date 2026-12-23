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
python3 scripts/check_design_compliance.py
cargo clippy -p rtgeomdl-core --no-default-features --all-targets -- -D warnings
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p rtgeomdl-core
cargo test -p rtgeomdl-core --no-default-features
cargo test -p rtgeomdl-core
uv run --no-sync maturin develop --release
uv run --no-sync pytest -v
```

For changes to the PyTorch bridge or optimization, run the following in a development environment with PyTorch installed. Check the skip summary to distinguish unavailable devices from a missing dependency.

```bash
uv run --no-sync pytest -v -rs tests/test_diff_torch.py tests/test_optim.py
```
