# Changelog

All notable changes to `rtgeomdl` are documented in this file.

## [0.6.1] - 2026-12-30

### Changed
- Expanded support to standard CPython 3.10–3.13 with one `cp310-abi3` wheel per Linux (including WSL2) and macOS target. The Linux `jax-cuda13` extra requires Python 3.11 or newer. CUDA 12 remains available on Python 3.10 (RTGEOMDL-142).
- CI tests all four Python minors. Release checks run `abi3audit --strict` on all six wheels and smoke-test each wheel on all four minors (24 combinations).

### Fixed
- Restored Python 3.10 compatibility for standard-library helpers, benchmark hashing and strict documentation builds. The SciPy 1.15.3 test reference now returns analytical zeros for derivatives above the spline degree.
- Fixed an unintended host-to-device transfer in JAX 0.6.2 and 0.4.38 by squeezing the singleton basis axis during curve evaluation.

## [0.6.0] - 2026-12-30

### Added
- PyTorch and JAX now share a dynamic curve interface with right-aligned broadcasting. Pass `u[B, Q]` to sample each trajectory on its own grid, or use `eval_curve_bank` for one query per curve. Both support polynomial and rational curves, values and derivatives.
- PyTorch adds `NurbsCurveBank` for learned or external controls and `BSplineBasis` for local or dense basis rows. Use `prepare_curve_knots`, `bspline_basis` and `input_map` independently. Control-point parameterizations support monotone, bounded and convex curves subject to the documented knot and weight constraints.
- Eligible PyTorch CUDA calls use fused Triton `dynamic_curve_fwd` and `dynamic_curve_bwd` operators with deterministic reduction when requested. The measured paths support CUDA Graph replay, higher-order eager AD with `create_graph=True` and separate `torch.compile(fullgraph=True)` forward and VJP workloads.
- Functional JAX equivalents support JIT, JVP and VJP without host callbacks on resident paths. The [CPU, PyTorch and JAX migration guide](docs/api/index.md#migrating-curve-code-between-cpu-pytorch-and-jax) explains shapes, fit results and differentiation limits (RTGEOMDL-398).

### Changed
- `rtgeomdl.compat.exchange.__all__` limits wildcard imports to `export_json` and `import_json` (RTGEOMDL-368).

### Benchmarks
- On an RTX 4090, identity-map bank device medians beat pinned torchcurves in every matched pair. Standalone input maps were slower in eager and CUDA Graph modes. All 128 connected ChronoPath and LieFlow eager and replay rows passed. All 120 calibrated CUPTI audits recorded 0/0/0 host-to-device transfers, device-to-host transfers and synchronizations in the measured regions. See the [results and compilation limits](docs/benchmarks/curve_training.md#rtx-4090-results).

## [0.5.6] - 2026-12-30

### Added
- `rtgeomdl-wasm` adds surface fitting. Fit a rectangular sample grid with `approximateSurface` using `method`, `pinEndpoints` and `smoothingLambda`. `WasmNurbsSurface` now evaluates derivatives and curvature in batches and on grids.

### Changed
- CI runs Rust and Python on one macOS runner and tests PyTorch and JAX in parallel on Linux. The release workflow audits and packages the crates without repeating the full CI run.

## [0.5.5] - 2026-12-29

### Added
- The CPU-only `rtgeomdl-wasm` bundle exposes curve and surface evaluation, tessellation, projection and basis functions through flat `Float64Array` and `Uint32Array` buffers. GitHub Releases include `web/` and `node/` wrappers with TypeScript declarations in `rtgeomdl-wasm-v0.5.5.tar.gz`.
- A blocking `wasm` CI job builds and tests the extracted archive. The isolated crate adds no WASM dependencies or payload to default Rust builds or Python packages.

### Fixed
- In `rtgeomdl-basis` and `rtgeomdl-core`, `one_basis_fun` and `ders_one_basis_fun` use the left limit at the right endpoint. Checked basis APIs reject overflowing `usize` dimensions. Regression tests verify that `write_csc_into` validates CSR structure and buffer sizes before writing.

## [0.5.4] - 2026-12-29

### Added
- The standalone Rust crate `rtgeomdl-basis` provides B-spline knots, span search, basis functions, derivatives and sparse matrices. It has zero external dependencies by default (`default = []`), forbids unsafe code (`#![forbid(unsafe_code)]`) and supports CPU execution on `wasm32-unknown-unknown`. Enable `exact-recovery` for exact arithmetic when derivative overflow is uncertain. `rtgeomdl-core` enables this feature and preserves all 175 public API entries.

## [0.5.3] - 2026-12-29

### Added
- Constrained batched ALM solves accept an optional `trial_eval_fn` to share objective and constraint work on no-grad line-search candidates. Gradient evaluation and the default split callbacks are unchanged (RTGEOMDL-381).
- `benchmarks/bench_optim.py` compares paired replay times and solver states. `benchmarks/optim_cupti.py` audits CUDA transfers, synchronization and kernel activity with a calibration step (RTGEOMDL-383).

### Changed
- `BatchedLBFGS` simplifies finite-value and acceptance predicates to reduce tensor operations and kernel launches. Tests cover `torch.compile(fullgraph=True)` on the isolated direction, history and selection steps. The solver loop remains eager or uses the existing opt-in CUDA Graph path (RTGEOMDL-382, RTGEOMDL-383).

## [0.5.2] - 2026-12-28

### Added

- `rtgeomdl-core` exposes borrowed CSR storage through `CsrMatrix::as_csr_slices` and writes CSC into caller-owned buffers with `write_csc_into` without new dependencies (RTGEOMDL-375).
- `NurbsSurface::project_point_local` refines a caller-supplied parameter seed without a grid search. The result is local and may depend on the seed (RTGEOMDL-376).
- Public `BasisWorkspace`, `EvalWorkspace` and `DerivWorkspace` support checked, allocation-free evaluation with reusable storage. Tests count allocations with `#[global_allocator]` (RTGEOMDL-378).

### Fixed

- PyTorch MPS uses a signed unit normal for near-contact FP32 surface distance gradients when the projection is regular, interior and reliably aligned (RTGEOMDL-364).
- README links use absolute URLs for PyPI and crates.io (RTGEOMDL-365). The layer contracts now distinguish conditional device dispatch (RTGEOMDL-366).

### Verification

- Regression tests cover singularities, parameter domains, positive weights and paths that must avoid host synchronization (RTGEOMDL-377).
- Docs CI checks rendered API coverage and internal links, runs API doctests and uses Ruff for signature formatting (RTGEOMDL-367). Example fixtures work in isolation with `--import-mode=importlib` (RTGEOMDL-370).
- The Rust API snapshot excludes `#[doc(hidden)]` re-exports (RTGEOMDL-369). Release checks compare `CITATION.cff`, `CHANGELOG.md` and `docs/llms.txt` with Cargo (RTGEOMDL-371). CI checks the minimum Rust version, 1.86.0 (RTGEOMDL-372).

## [0.5.1] - 2026-12-27

### Fixed

- JAX extras now install SciPy for sparse BCOO operators. JAX and PyTorch imports preserve errors from missing transitive dependencies (RTGEOMDL-373).
- GitHub Releases now include a verified `SHA256SUMS.txt` for the six wheels and source distribution. PyPI receives only distributions (RTGEOMDL-374).

## [0.5.0] - 2026-12-27

### Added

- **GPU-resident operations.** PyTorch runs eligible dynamic curve and surface evaluation and curve projection on CUDA. Eligible surface projection and batched fixed-plan LSQ run on CUDA and Apple MPS. Cached LSQ also runs on CPU (`64 MiB` per axis). JAX supports eligible evaluation, projection and cached LSQ with `JAX_PLATFORMS=cuda`.
- **`torch.compile(fullgraph=True)` Support Beyond Fixed Layers:** Verified fullgraph compilation across fixed layers (`validate_weights=False`), cached fixed-plan LSQ (`fit_curve_lsq_with_plan`, `fit_surface_lsq_with_plan`), `ConvexHullBounds.violations_and_energy`, and `ConvexHullBounds.scale_derivatives` with finite positive device tensor durations.
- **Reusable `BatchedALMSession` & Fused `ConvexHullBounds` Helpers:** Added `BatchedALMSession` (with warmed CUDA Graph capture/replay, `8.3×–12.4×` speedup over eager replay on RTX 4090 with `< 1` replay break-even and zero CUPTI `HtoD`/`DtoH`/`sync` during replay), `ConvexHullBounds.violations_and_energy`, and `ConvexHullBounds.warm_buffers`.
- **FP32 Rational Curve & Surface Weight VJP Stabilization (`RTGEOMDL-358`, `RTGEOMDL-359`):** Added centered/anchored rational contractions across `NurbsCurveLayer`, `NurbsSurfaceLayer`, and `make_surface_eval_fn` with `O(Nu+Nv)` separable surface plans and guarded clustered-anchor factoring (`RTGEOMDL-363`).
- **Pre-Gate Device Protection & Isolated XLA GPU Runner (`RTGEOMDL-360`):** Added mandatory device training-node verification, canonical skip-reason enforcement, revisioned report archiving under `target/required-archive/`, and `scripts/require_jax_cuda_tests.py` companion verification for `JAX_PLATFORMS=cuda` across `JAX_ENABLE_X64=0` and `1`.

### Changed

- **Minimum ML Dependency Floors:** Raised optional dependency floors to `torch>=2.4`, `jax>=0.4.38`, and `jax[cuda12]>=0.4.38` (`jax[cuda13]>=0.8.0` on Linux) after isolated floor checks showed `torch 2.2.0` lacks the `device` argument on `torch.is_autocast_enabled` and `jax 0.4.25` lacks `jax.extend.core.Primitive`. CPython `3.12` (`cp312`) packaging is retained.
- **Deterministic MPS surface projection.** With `torch.use_deterministic_algorithms(True)`, backward replaces `index_add_` with chunked `scatter_` and `sum`.
- **Batched MPS backtracking and weight checks (`RTGEOMDL-363`).** Exact dyadic steps match sequential halving bitwise. Fixed layers skip host weight checks with `validate_weights=False`. On clustered MPS grids, `validate_weights=True` enables the factored path (`3.14 ms` vs `348 ms` unchecked on `384²`).
- **JAX projection of nonfinite targets (`RTGEOMDL-362`).** Concrete eager calls raise `NurbsError`. Only eligible nonempty device projection handles traced invalid rows without callbacks, using a detached first control point to mask outputs to `NaN` and isolate shared control and weight gradients. Ineligible geometry (e.g. degree 9) uses host `pure_callback`, which rejects nonfinite targets. This fallback requires a local CPU and fails under CPU-free `JAX_PLATFORMS=cuda`.
- **Explicit Surface Projection Cache Release (`RTGEOMDL-353`):** Shared warmed CUDA surface-projection grids across streams via `record_stream`, pinned captured grids separately, and exposed internal `rtgeomdl.torch._surface_project.clear_surface_projection_cache()`.
- **Expanded Verification & Tested Platforms:** Verified on macOS arm64 M1 Pro (Python `3.12.9`, PyTorch `2.16.0`, JAX `0.12.1`) and Linux RTX 4090 (Python `3.12.3`, PyTorch `2.16.0+cu132`, Triton `3.9.0`, JAX `0.12.1`, driver `610.88`), plus isolated floor smokes at `torch 2.4.0` and `jax 0.4.38`.

### Explicitly Deferred from v0.5.0 (P2 / Post-Release)

- **`RTGEOMDL-226` (GPU rational surface batch fitting):** Deferred; nonlinear LM iterations, damping, and retry control flow are not covered by fixed linear plans.
- **`RTGEOMDL-228` (GPU uniform tessellation):** Deferred; one-sided seam/break topology and readback costs require a demand-led consumer workload.
- **`RTGEOMDL-142` (`cp310-abi3` / multi-Python wheels):** Post-release planning target; active wheels remain `cp312-cp312` on Linux and macOS.
- **`RTGEOMDL-364` (FP32 near-contact surface projection precision on MPS):** Deferred; `project_surface_poly_N4096` on Apple MPS FP32 shows `err_gt=4.06e-2` (`rel=1.51e-2`) / `err_gp=1.26e-2` (`rel=1.05e-4`) vs CPU FP32 `rel_err_gp=5.01e-8` and RTX 4090 CUDA `err_gp=4.81e-8`.
- **Metal kernel fusion for eager MPS projection** and **`optim` ALM/L-BFGS kernel-launch reduction:** Post-release planning target.

## [0.4.1] - 2026-12-24

- Improve curve fitting gradients for subnormal coordinates and numerical stability in parameterization, quadrature and rational derivatives.
- Preserve distinct patches at discontinuous knots and refine adaptive meshes on saddle surfaces.
- Improve constraint handling and parameter scaling in curve and surface fitting.

- Diagnose collision, speed and acceleration failures and retry selected paths in `examples/trajectory_retry.py`. The example checks the continuous quadratic path independently of the optimizer.
- Measure recovery across a missing region of a noisy freeform scan in `examples/freeform_recovery.py`. Compare held-out errors with training residuals and inspect convergence.
- Compare weighted derivative losses with `benchmarks/bench_backward_cpu.py --compare-unbind`. The default workloads are unchanged.
- Added installation and mixed-precision troubleshooting, including how a finite float32 output can still produce an overflowing float16 gradient.

## [0.4.0] - 2026-12-24

### Added

- Fit B-spline surfaces to scattered samples with `fit_scattered_surface`, or fit control points and positive weights together with `fit_rational_surface` on grids or point clouds. Check residuals at the returned parameters, especially when refining UVs.
- Evaluate many curves at shared parameters with `eval_ders_curves_batch`, including per-curve weights and reusable `out=` storage. Evaluate surface batches at paired samples or on a grid.
- Broadcast targets, controls and weights in Torch and JAX projection and distance functions. Tier 2 evaluation and backward passes now use batched Rust kernels for distinct weights.
- Build derivative control points with dense or CSR hodograph matrices. The optional Torch module `rtgeomdl.optim` adds trajectory bounds, batched L-BFGS and an augmented Lagrangian solver. Pass `feasibility_tol` to check each result. A fixed iteration budget does not guarantee feasibility or convergence.
- Inspect `NurbsCurveLayer` backend selection with the eager `on_backward` callback. Eligible CUDA workloads can use optional Triton kernels. Other workloads retain Torch implementations.

### Changed

- Curve and surface constructors accept array-like inputs. Low-level NumPy batch functions retain their layout and dtype requirements.
- Improved derivative and curvature calculations at extreme scales, surface projection near collapsed edges and poles, and fitting on narrow knot spans. Surface projection remains a local numerical search.
- Reduced gradient packing on eligible CPU curve workloads. Performance depends on shape, dtype and layout. See the [benchmark conditions](docs/benchmarks.md).

## [0.3.5] - 2026-12-21

### Added
- **Optional Cargo `diff` Feature Gate & Modular ML Bridge Subpackages (`RTGEOMDL-152`):** Added `diff` to `rtgeomdl-core` (`default = ["parallel", "diff"]`) so minimal Rust consumers can omit analytic differentiation with `--no-default-features` or keep single-threaded differentiation with `--no-default-features --features diff`; expanded CI to verify all 4 feature combinations; extracted shared pure-NumPy ML bridge utilities into `python/rtgeomdl/_diff_common.py` and split `python/rtgeomdl/{torch,jax}.py` into cohesive subpackages (`python/rtgeomdl/torch/` and `python/rtgeomdl/jax/`) with zero public API changes; made crates.io publishing in `.github/workflows/release.yml` idempotent.
- **NumPy-Style Human & AI Documentation Suite (`PR #3`):** Added `mkdocstrings[python]` static API reference covering all 149 top-level `rtgeomdl` public symbols plus `rtgeomdl.{torch,jax,interop,adapters,compat}`, added `docs/concepts.md`, `docs/benchmarks.md`, `docs/troubleshooting.md`, and `docs/llms.txt`, added `[project.optional-dependencies] docs`, and locked `.github/workflows/docs.yml` to `uv sync --locked --extra docs`.

### Changed
- **Device-Aware `_BlockBandedBmmBwd` Chunking & AMP-Gated `_NoAutocastMm` (`RTGEOMDL-155`):** Raised `_BlockBandedBmmBwd` chunk target from `2 MiB` uniformly to `8 MiB` on CUDA and `64 MiB` on CPU/MPS (max 4 chunks), preserving low RTX 4090 `fp64` separated-derivative peak VRAM (`39.12 MB` at `M=256`, `-5.23 MB` vs unchunked `44.35 MB`, beating `v0.3.2`) while accelerating RTX 4090 CUDA Graph `1.41–1.47×` (`fp64`: `0.607 -> 0.430 ms`), `2.08–2.21×` (`fp32` `block_basis=True`: `0.280 -> 0.129 ms`), and `1.50× / 2.70×` (unsorted `fp64` / `fp32`), recovering macOS CPU `fp64` `block_bmm` speed (`1.79×` vs Fair SciPy), and accelerating MPS `block_basis=True` `1.46–1.84×`. Threaded outer autocast status (`guard_autocast`) so `_mm_no_autocast` / `_matmul_left2d_no_autocast` call plain `torch.mm` / `torch.matmul` directly with zero wrapper overhead when AMP is inactive while retaining full `RTGEOMDL-143` inside-autocast backward parity on CPU, CUDA, and MPS.

## [0.3.4] - 2026-12-21

### Added
- **Explicit `block_basis` Override & Dtype-Aware Auto Dispatch (`RTGEOMDL-145`):** Added `block_basis: bool | Literal["auto"] = "auto"` on `NurbsCurveLayer` and `NurbsSurfaceLayer` (validated cleanly against non-bool/invalid values), raised the `float32` `"auto"` dense GEMM dispatch threshold to `M <= 256` / `<= 1,048,576` elements (`4 MB`) while keeping `float64` at `M <= 128` / `<= 262,144` elements, and enabled automatic `"auto"` re-planning in `_apply` on `.float()` / `.double()` dtype transitions without polluting `state_dict()`. Accelerates Apple Silicon CPU `fp32` by `1.69–1.91×` at `M=128..256, N=256..1024`, accelerates RTX 4090 `fp32` eager by `1.48×` while cutting peak VRAM by `5.5 MB`, and preserves the `3.3–4.2×` RTX 4090 `fp64` block-banded CUDA Graph advantage.

### Changed
- **Batch-Chunked Low-VRAM `_BlockBandedBmmBwd` (`RTGEOMDL-144`):** Added zero-copy fast-path detection on already-ordered contiguous gradients and automatic batch-chunked backward (`<= 2 MB` slices, max 4 chunks) for large non-contiguous/separated-derivative gradients (`grad_out > 2 MB`) in `_BlockBandedBmmBwd`. Cuts RTX 4090 separated-derivative peak VRAM on `M=256, N=1024, B=64, D=7, fp64` from `42.2 MB` down to `36.3 MB` (`-5.9 MB`, matching Dense `36.7 MB`) while keeping single-`bmm` contiguous-loss CUDA Graph latency untouched (`0.072–0.076 ms` fp32, `0.344 ms` fp64).

### Fixed
- **Autocast-Safe Forward & Backward Contractions Across CPU, CUDA, and MPS (`RTGEOMDL-143`):** Added double-backward-safe `_NoAutocastMm` / `_NoAutocastMatmulLeft2D` wrappers and dynamic `torch.amp.autocast(..., enabled=False)` guards across all eight custom contraction `autograd.Function` kernels (`_BlockBandedBmmFwd`/`Bwd`, `_BlockBandedCurveFwd`/`Bwd`, `_BandedCurveChunkedFwd`/`Bwd`, `_ScatteredSurfaceChunkedFwd`/`Bwd`). Eliminates `w.grad = NaN` in `MmBackward0` (Apple MPS & NVIDIA CUDA `autocast(float16)`) and `RuntimeError: index_add_(): self (Float) and source (Half/BFloat16)` crashes when `.backward()` is called inside an active `autocast` block on CPU, CUDA, or MPS.

## [0.3.3] - 2026-12-21

### Changed
- **Single-`bmm` Batched Block-Banded SpMM (`RTGEOMDL-139`):** Replaced the per-block Python loop in `NurbsCurveLayer` and `NurbsSurfaceLayer(grid=True)` (`M > 128`) with a zero-copy single-`torch.bmm` batched block-banded contraction (`_build_bmm_basis`, `_BlockBandedBmmFwd`/`_BlockBandedBmmBwd`, with exact-divisor chunking, zero duplicate clamped window columns, MPS deterministic slice-`add_` fallback, and variable-width block fallback for irregular knots) plus a streamlined `weights=None` fast path. On NVIDIA RTX 4090 (`M=256, N=1024, B=64, deg=5, deriv_order=2, fp32`), this accelerates eager mode `1.92–2.18×` (`0.667 ms` sorted / `0.727 ms` unsorted, beating Dense), accelerates CUDA Graph `2.12–2.27×` (`0.076–0.078 ms`), and cuts peak VRAM by `~9 MB` (`17.9–20.1 MB`).
- **Non-Persistent Precomputed Execution Buffers (`RTGEOMDL-141`):** Registered all deterministic precomputed basis, window, and permutation buffers on `NurbsCurveLayer` and `NurbsSurfaceLayer` with `persistent=False`, eliminating checkpoint bloat and allowing `load_state_dict(..., strict=True)` cleanly across sorted/unsorted and re-gridded evaluation layers without corrupting layer buffers.

### Fixed
- **JAX Tier 2 `B=0` Domain & Singleton-Weight Validation Parity (`RTGEOMDL-138`):** Restored full `u`/`v` domain and singleton-weight value validation on `B=0` empty batches across `eval_curve`, `eval_curve_ders`, `eval_surface`, and `eval_surface_grid` in `rtgeomdl.jax` — validating synchronously on concrete eager inputs (matching `rtgeomdl.torch`) and via non-elidable `jax.debug.callback` with `stop_gradient` inside `jax.jit` / `jax.grad` / `jax.vmap`.

## [0.3.2] - 2026-12-21

### Added
- **Permuted Block-Banded SpMM for Unsorted Parameters (`RTGEOMDL-134`):** Extended `_build_block_basis` in `rtgeomdl.torch` to stably sort unsorted sample indices into contiguous span blocks and restore output/gradient ordering via bijective `index_select` (`block_perm` / `block_inv_perm`, zero `index_add_`), bringing unsorted large-control-count `NurbsCurveLayer` and `NurbsSurfaceLayer(grid=True)` (`M > 128`) onto the zero-activation-memory block-banded GEMM kernel (`~2.08×` faster CUDA Graph fwd+bwd on RTX 4090 at `M=256, N=1024, B=64`, `16.3 MB` peak VRAM, full `gradgradcheck` / `vmap` / `torch.compile(fullgraph=True)` / MPS determinism).
- **PEP 639 Wheel License Metadata (`RTGEOMDL-137`):** Migrated `pyproject.toml` to PEP 639 `license = "MIT"` and `license-files = ["LICENSE"]` (removing the deprecated `License :: OSI Approved :: MIT License` Trove classifier; emits `Metadata-Version: 2.4` with `License-Expression: MIT`), and documented the active Python 3.12 (Linux / macOS) support target in `README.md`.

### Changed
- **Single-Pass Weight Validation & Compiler/Graph Fail-Fast Guards (`RTGEOMDL-133`):** Replaced double-reduction validation in `_validate_positive_weights_torch` with single-pass `torch.aminmax` plus explicit fail-fast `RuntimeError` guards before `.item()` when `validate_weights=True` is invoked under CUDA Graph capture (preventing stream-capture poisoning), `torch.compile`, or `torch.func.vmap`, and documented eager-only `validate_weights=True` and Forward-only `out_dtype=float32` vs `float16` backward parameter gradient guidance in `docs/differentiable.md` (`RTGEOMDL-135`).
- **Singleton-Weight Packed Tier 2 Dispatch (`RTGEOMDL-136` Part 1):** Treated broadcast singleton weight batches (`all(d == 1 for d in w_batch)`, e.g. `(1, N)` or `(1, Nu, Nv)`) as shared weights in both `rtgeomdl.torch` and `rtgeomdl.jax` across `eval_curve`, `eval_curve_ders`, `eval_surface`, and `eval_surface_grid`, routing them through the single packed Rust call instead of the per-batch Python loop.

### Fixed
- **Empty-Batch (`B=0`) Tier 2 Evaluation & Autograd (`RTGEOMDL-132`):** Fixed `NurbsError: spatial dimension must be at least 1, got 0` crashes on empty leading batches (`B=0`, `(2, 0)`, etc.) across `eval_curve`, `eval_curve_ders`, `eval_surface`, and `eval_surface_grid` in both `rtgeomdl.torch` and `rtgeomdl.jax`, preserving structural validation while returning exact empty forward tensors and zero-filled gradients matching input shapes, dtypes, and devices.

## [0.3.1] - 2026-12-21

### Added
- **Exact Implicit VJP through Auto-Parameterization, Knots & Fairness (`RTGEOMDL-118`):** Added dual-number Cox-de Boor knot tangents (`ders_basis_funs_knot_tangent`), `ThinQrPlan::solve_normal_multi`, and `CurveLsqDiffPlan::vjp_full` / `SurfaceLsqDiffPlan::vjp_full`, wired into `rtgeomdl.torch` and `rtgeomdl.jax` `fit_curve_lsq` / `fit_surface_lsq` so default chord/centripetal auto-parameterization and smoothing pass exact `gradcheck` / `check_grads`.
- **Native Batched Tier 2 Evaluation (`RTGEOMDL-123`):** Added arbitrary leading batch dimension `(*batch, ...)` support across `eval_curve`, `eval_curve_ders`, `eval_surface`, and `eval_surface_grid` in both `rtgeomdl.torch` and `rtgeomdl.jax` with single-sync packed dispatch (`12.96×` faster on Apple Silicon MPS at `B=16`).
- **Tier 1 `out_dtype`, `validate_weights` & Linux CUDA JAX Extras (`RTGEOMDL-120`, `124`, `125`, `131`):** Added `out_dtype` on `NurbsCurveLayer`, `NurbsSurfaceLayer`, `make_curve_eval_fn`, and `make_surface_eval_fn` (preserving finite `float32` outputs for high-order `float16` derivatives such as `deg=7, deriv_order=4`), opt-in `validate_weights=True` strict positivity checks on PyTorch Tier 1 layers, and `jax-cuda12` / `jax-cuda13` optional extras in `pyproject.toml`.

### Changed
- **Tier 1 Packed 2D GEMM & Zero-Activation-Memory Block-Banded Contraction (`RTGEOMDL-119`, `130`):**
  - Reordered `dense_basis` to `(N, K+1, M)` with packed 2D `torch.mm` contraction in `NurbsCurveLayer` and `NurbsSurfaceLayer` (`3.4–8.3×` CPU, `1.5–2.0×` MPS, `1.5–3.8×` CUDA Graph speedup).
  - Replaced `field[..., idx, :]` gather materialization for large control counts (`M > 128`) with reciprocal zero-activation-memory block-banded `mm`/`addmm_` and chunked linear `autograd.Function` pairs across curves and grid/scattered surfaces, reducing RTX 4090 peak VRAM below dense `B @ P` (`1.4–1.6×` lower VRAM than banded `einsum`) while accelerating CUDA Graph execution and preserving `gradgradcheck`, `torch.func.vmap`, `torch.compile(fullgraph=True)`, and MPS determinism.
  - Stored constant Tier 1 basis buffers at accumulation precision (`float32`/`float64`) across `__init__` and `_apply`, eliminating per-step CPU-to-GPU uploads and enabling `torch.cuda.graph` capture for `float16`/`bfloat16` layers.
- **Reproducible Tooling & Active Support Matrix (`RTGEOMDL-128`, `129`):** Pinned Rust toolchain to `1.90.0` (`rust-toolchain.toml` + CI/Release workflows), regenerated `uv.lock` with `uv sync --locked` CI enforcement, ignored local MkDocs `site/` in `.gitignore`, and streamlined active development/CI/release targets to Linux and macOS on Python 3.12.

### Fixed
- Fixed `clippy::int_plus_one` in `diff/project.rs` (`0a7cff4`), positional `arc_length(1e-10)` → `tol=1e-10` in `examples/cnc_toolpath_feedrate.py` and two sibling tests (`RTGEOMDL-116`), rustdoc comment false positives in `public_api_snapshot.rs` (`RTGEOMDL-117`), `device=None` default-device resolution under `torch.set_default_device("mps")` (`RTGEOMDL-121`), explicit `NotImplementedError` on `create_graph=True` across all 10 Tier 2 PyTorch ops (`RTGEOMDL-122`), and CUDA Graph capture guard in `basis_matrix_torch_csr` (`RTGEOMDL-126`).

## [0.3.0] - 2026-12-20

### Added
- **Pure-Rust Analytic Differentiation Engine (`rtgeomdl_core::diff`, `#![forbid(unsafe_code)]`):**
  - **Evaluation & Derivative Sensitivities:** `curve_eval_vjp`, `curve_eval_jvp`, `curve_eval_ders_vjp`, `curve_eval_ders_jvp` (arbitrary derivative order $K \ge 0$, including exact reverse Leibniz quotient rule for $K > p$ on rational curves), `surface_eval_vjp`, `surface_eval_jvp`, `surface_eval_grid_vjp` (reverse M2 sum-factorization), and `surface_eval_ders1_vjp`.
  - **Projection Sensitivities (Envelope Theorem + KKT IFT):** `project_curve_distance_vjp`, `project_surface_distance_vjp` (zero-derivative Envelope fast path with Clarke zero subgradient at $d \le 10^{-14} \cdot \text{scale}$), `project_curve_vjp`, and `project_surface_vjp` (4-state KKT boundary/edge/corner + interior $C^0$ kink + focal-point singular masking for guaranteed zero-`NaN` gradients).
  - **Differentiable Linear LSQ Fitting Plans:** `CurveLsqDiffPlan` (`DirectInterpolate` via `BandedLu::solve_transpose_multi`, `UnpinnedCholesky`, and `PinnedCholesky` with exact endpoint cross-coupling adjoint) and `SurfaceLsqDiffPlan` (separable 2-pass `u`/`v` factorization reuse).
- **Optional PyTorch Bridge (`rtgeomdl.torch`, `pip install "rtgeomdl[torch]"`):**
  - **Tier 1 (GPU/CUDA/MPS-native `nn.Module`, 1st & 2nd-order autograd, `torch.compile(fullgraph=True)` & `torch.func.vmap` compatible):** `NurbsCurveLayer` (dense GEMM + banded gather-contract + packed-homogeneous fast paths, batched broadcasting, `deriv_order > degree`, `torch.amp.autocast` safety, deterministic Apple MPS chunked-GEMM fallback), `NurbsSurfaceLayer` (`grid=True` separable dual-GEMM & `grid=False` scattered), and `basis_matrix_torch_csr`.
  - **Tier 2 (`torch.autograd.Function`):** `eval_curve`, `eval_curve_ders`, `eval_surface`, `eval_surface_grid`, `project_curve_distance`, `project_surface_distance`, `project_curve`, `project_surface`, `fit_curve_lsq`, `fit_curve_lsq_with_plan`, `fit_surface_lsq`, and `fit_surface_lsq_with_plan`.
- **Optional JAX Bridge (`rtgeomdl.jax`, `pip install "rtgeomdl[jax]"`):**
  - **Tier 1 (pure JAX, `jax.jit`/`vmap`/2nd-order AD):** `make_curve_eval_fn` (dense GEMM / banded / packed-homogeneous), `make_surface_eval_fn` (separable dual-GEMM / scattered), `basis_matrix_jax_bcoo`.
  - **Tier 2 (`jax.pure_callback` + `jax.custom_vjp`, `jax.jit`-compatible):** symmetric `eval_*`, `project_*`, and `fit_*_lsq*` entry points verified against `jax.test_util.check_grads` and cross-framework `rtgeomdl.torch` parity.
- **Fuzzing, End-to-End DL Integration, Docs & CI:** Added `fuzz/fuzz_targets/fuzz_diff.rs` (wired into nightly fuzz CI), `tests/test_dl_training_integration.py` (6-part E2E deep learning training suite across PyTorch CPU/MPS/CUDA and JAX `x64`/`x32`: neural MLP→NURBS shape fitting, 2D Chamfer/projection inverse shape fitting, differentiable LSQ autoencoder, AMP+`GradScaler`+`torch.compile`+`vmap`, 500-step long-horizon stability soak, and physics-informed PDE residual optimization), `docs/differentiable.md` MkDocs guide, updated `SCOPE.md` (marking **Differentiate** shipped), and added the `python-ml` CPU PyTorch + JAX CI workflow job.

### Fixed
- **Adversarial Interrogation & Training Hardening (`RTGEOMDL-114` — 17 verified findings across Rust core, diff, PyO3 FFI, PyTorch, JAX, and `compat`):**
  - Eliminated stale `DersBasisScratch` span cache corruption (`invalidate_cache`) and unified rescaled derivative evaluation (`ders_basis_funs_rescaled_with_scratch` / `eval_ders_rescaled_side_into_with_scratch` + `div_pow_k`) across `curve/ders`, `surface/ders`, `curve/geometry`, `surface/geometry`, `query/project`, and `diff/*`, eliminating `NaN`s and false convergence on subnormal (`h = 1e-310`) and huge (`1e300`) knot spans.
  - Fixed closest-branch `Side::Left`/`Side::Right` evaluation at interior $C^{-1}$ discontinuities across all 4 projection VJPs (`project_curve_vjp`, `project_curve_distance_vjp`, `project_surface_vjp`, `project_surface_distance_vjp`) and replaced the unscaled curvature term with rotation-invariant tangent/normal curvature decomposition so flat lines and planes never falsely trigger Hessian singularity masking.
  - Restricted rational weight normalization to active span weights only (avoiding `0 * Inf = NaN` from distant extreme weights) in both Rust core and PyTorch/JAX Tier 1 (using zero-sync geometric-mean pure-tensor scaling `sqrt(w_max) * sqrt(w_min)` compatible with `vmap`, `torch.compile`, `float16`/`bfloat16`, and Apple MPS).
  - Tightened `ChunkMetric` rational knot-removal / degree-reduction error bounds from $O(S^2)$ to exact $O(S)$ triangle-inequality scaling, fixed subnormal coordinate+knot rescaling in `arc_length` with exact IEEE-754 power-of-2 divisors, added scale-relative default tolerances (`tol=None`) to PyO3 arc-length/remove-knot/degree-reduce APIs, fixed `float32`/`x32` 1-ULP boundary projection clamping, validated low-rank Tier 1 inputs, and preserved exact clamped multiplicity in `compat.knotvector.normalize`.
- **Extreme Numerical Stability & Cross-Platform Hardening (`RTGEOMDL-113` — 100 confirmed defects resolved across core, diff, PyO3 FFI, PyTorch, JAX, and `compat`, verified across macOS ARM64/MPS, Linux x86_64 AVX2/SSE2/AVX-512F+FMA, NVIDIA RTX 4090 CUDA, and Windows 11 MSVC):**
  - **Rank 1–2 Math Primitives & Evaluation:** Eliminated subnormal/overflowing knot-difference reciprocal explosions in A2.2/A2.3 (`basis.rs`), added power-of-2 local weight normalization across curve/surface/PreparedCurve/diff evaluation (including hardware FTZ/DAZ subnormal survival), fixed `PreparedCurve` infinite-width span & `p=32` binomial overflow guards, made `arc_length`, `speed`, `tangent`, `signed_curvature_2d`, and `NurbsCurve::arc_length_span_with_scratch` (via affine local-window rescaling on subnormal/infinite/offset spans) scale-invariant across `1e-300..1e300`, and replaced fixed-size stack scratch arrays with heap buffers for high degrees (`p=32`) to eliminate 1 MB Windows/worker-thread stack overflows.
  - **Manipulation, Query, Conics & Surface Construction:** Preserved $C^{-1}$ discontinuities (`mult >= p + 1`) across `elevate_degree` and `degree_reduce`, fixed `transform_projective` small-weight preservation and `reparameterize_mobius` overflow at `p=30`, fixed `ChunkMetric` underflow in knot removal, fixed $C^{-1}$ jump handling and scale/anisotropy invariance in curve & surface projection (`point_tol=None` defaults to geometry-relative tolerance), fixed `invert_tangent` overflow and `build_span_aabbs` rational overflow, fixed `conic_shape_factor` / `classify_implicit_conic` / `fit_conic_arc` across `1e-160..1e160`, and hardened `make_revolved_surface`, `loft_curves`, `make_coons_surface`, and `make_gordon_surface`.
  - **Linear Algebra, Interpolation, Local & Rational Fitting:** Made `parameterize_points`, `parameterize_closed_points`, `parameterize_grid`, `deduplicate_consecutive_points`, `normalize_data`, `estimate_tangents` (Bessel & Akima), `approx_local_cubic`, `interp_local_*`, and `local_interpolate_surface` fully scale-invariant; added pivoted fallback to `solve_tridiagonal`, dense pivoted LU fallback to `solve_cyclic_banded`, and thin-QR fallbacks (`DenseQrNormal` / `ThinQrPlan`) for extreme smoothing (`lambda >= 1e12`); fixed `remove_knots_bounded` exact/translated error bounds; fixed `fit_rational_fixed_weights` weight-scale invariance; implemented exact Golub-Pereyra implicit derivatives (preserving homogeneous weight scale invariance) in `VarPro` alongside exact `FullLm` convergence checks (`lm_step_converged`).
  - **Differentiable Engine, PyO3 FFI, PyTorch, JAX & `compat`:** Scaled Hessian/tangent inner products and periodicity/jump/offset-domain thresholds in `diff/project.rs` across `1e-300..1e300`; hardened `CurveLsqDiffPlan` / `SurfaceLsqDiffPlan` with `ThinQrPlan` for `lambda=1e12` adjoint accuracy and weighted `m == n` direct solve; added strict validation and checked dimensions in `PowerBasisSegment::new`, `bezier_to_power_matrix`, `power_to_bezier_matrix`, and `curve_eval_ders_jvp`; auto-promoted integer tensors/arrays (`int32`/`int64`) to float and added `float32` accumulation + detached max-weight normalization for `float16`/`bfloat16` stability in `rtgeomdl.torch` and `rtgeomdl.jax` (plus an explicit `NotImplementedError` for PyTorch MPS sparse CSR); hardened `compat` tangent normalization, `knotvector.normalize`, sample-size bounds, and JSON surface validation.
- Added non-rational planar quadratic `(2, false, 2)` specialization in `PreparedCurve` for both single-segment and run evaluation paths.
- Guaranteed exact clamped endpoint evaluation (`eval(a) == P_0`, `eval(b) == P_n`) in both cached/scratch B-spline evaluation and `PreparedCurve`.
- Refactored `arc_length_span_prepared` to integrate in local segment parameter $t \in [0, 1]$ and added a QUADPACK offset-domain noise-floor guard in `adaptive_gauss_kronrod*`, eliminating stalls on far-offset knot domains (e.g., `[-3000, -2999.9999]`).
- Passed normalized coordinates into `parameterize_points` inside `CurveLsqDiffPlan::from_points` for consistent scale invariance.

## [0.2.0] - 2026-12-20

### Added
- **Curated Public Rust API & Snapshots:** Narrowed all internal `rtgeomdl-core` modules (`linalg`, `homog`, `roots`, `quad`, `bezier`, `basis`, `curve_ops`, `surface_ops`, `parallel`, `simd`) to `pub(crate)`, exposing a flat curated facade at `rtgeomdl_core::*`, guarded by `crates/rtgeomdl-core/tests/public_api_snapshot.rs`, `tests/test_public_api_snapshot.py`, `deny.toml` (`cargo-deny`), and `rustdoc -D warnings` CI.
- **Optional `parallel` Cargo Feature:** Gated `rayon` and `faer/rayon` behind `default = ["parallel"]` so `rtgeomdl-core --no-default-features` compiles and passes all tests without Rayon (preparing for `wasm32` and embedded targets).
- **Sparse CSR `basis_matrix` & SciPy Interop Bridge:**
  - `CsrMatrix`, `basis_matrix_csr`, `NurbsCurve.basis_matrix_csr`, `NurbsSurface.basis_matrices_csr`, `NurbsSurface.basis_matrix_csr` (supporting arbitrary derivative orders and exact rational basis derivatives).
  - Python helpers `basis_matrix`, `knot_basis_matrix`, `surface_basis_matrices`, `surface_basis_matrix` returning `scipy.sparse.csr_matrix` (or zero-dependency raw CSR tuples with `as_csr_tuple=True`).
  - Bidirectional `from_scipy_bspline` / `to_scipy_bspline` and `from_scipy_ndbspline` / `to_scipy_ndbspline` converters.
- **Untrimmed Surface Tessellation, `geomdl` JSON Exchange & Mesh Adapters:**
  - `TriangleMesh`, `NurbsSurface.tessellate_uniform(nu, nv)`, and crack-free chord-adaptive `NurbsSurface.tessellate_adaptive(chord_tol, max_depth)`.
  - `rtgeomdl.compat.exchange.import_json` / `export_json` (schema-compatible with `geomdl.exchange`).
  - Thin lazy-import adapters `to_trimesh`, `to_pyvista`, `to_meshio`.
- **Numerical Torture Suite & Golden Snapshots:**
  - Randomized geometric-invariant property tests (affine, partition of unity, convex hull, insert/remove, refine, elevate/reduce, split, double-reverse, Möbius scaling, projection inversion) + zero-panic adversarial fuzz suite.
  - Standalone `cargo-fuzz` targets (`fuzz_curve_ops`, `fuzz_surface_ops`, `fuzz_rational_fit`) + nightly CI workflow (`.github/workflows/fuzz.yml`).
  - Checked-in numerical golden snapshots (`tests/golden_numerical_snapshots.json`), FFI torture / 16-thread concurrency / `tracemalloc` soak tests, and extreme scale (`1e-15..1e6`) × translation (`1e5`) sweeps.
- **Docs & Executed Showcases:** `mkdocs.yml`, `docs/` (`geomdl` and `scipy` migration guides), GitHub Pages docs workflow, `CONTRIBUTING.md`, `examples/cnc_toolpath_feedrate.py`, and `examples/robotics_1khz_projection.py`.

### Fixed
- Fixed a 1-ULP floating-point endpoint drift in `reverse_kernel` (`(u0 + u1) - u0 != u1`) discovered by geometric-invariant property testing, guaranteeing exact domain preservation on `curve.reverse()` and `surface.reverse_u()/reverse_v()`.
- Fixed an unclamped boundary knot insertion underflow panic (`degree - j - s` when multiplicity already equals `degree`) found by live `cargo-fuzz` in `insert_knot_kernel`, plus checked multiplicity addition in `refine_knots_kernel`.
- Added strict derivative-order bounds (`MAX_DERIV_ORDER = 1024`, `MAX_SURFACE_DERIV_ORDER = 256`), tessellation grid limits (`MAX_TESSELLATION_VERTS = 16_777_216`), checked capacity multiplications, and fallible `try_reserve_exact` allocations to prevent integer/capacity overflow panics across Rust and Python FFI.
- Made curve/surface projection, normals, curvature, and tessellation degeneracy/knot filtering scale-invariant across nanoscale (`1e-15`) through megascale (`1e6`) geometries, added 1-ULP machine-precision termination guards, and centroid-centered rational knot removal / degree reduction for translation-invariant Eq. (5.30) tolerances.
- Fixed `rtgeomdl.compat.BSpline.Surface.derivatives(u, v, order)` to return the full `(order + 1) × (order + 1)` mixed-derivative grid matching `geomdl`.
- Aligned `TdmSdm` gradient assembly in `varpro` and `fulllm` to $J^\top M r$ so it matches the exact Wang–Pottmann–Liu SDM quadratic model $\tfrac{1}{2} r^\top M r$ and Gauss–Newton Hessian $J^\top M J$.
- Added $O(1)$ curve-fingerprint ownership validation to all public `PreparedCurve` entry points so mismatched handles return `NurbsError::InvalidParameters` instead of panicking or evaluating another curve, and made `resample_arc_length` bitwise deterministic across Rayon thread counts.

## [0.1.2] - 2026-12-19

### Changed
- **Mathematical Optimizations (M1–M4b):** Span-local Bernstein `PreparedCurve`, v-first sum-factorized `NurbsSurface::eval_grid`, knot-difference reciprocal hoisting in A2.2/A2.3, structured Kronecker `FullLm`, and matrix-free 4-term `VarPro` with conditioning guard.
- **Systems Optimizations (S-A/S-B/S-C):** Monomorphized rational quotient kernels, SoA 4-lane curve & tile surface evaluation, safe runtime SIMD dispatch via `pulp` (ARM64 NEON / x86_64 AVX2+FMA; scalar paths use hardware FMA where guaranteed by target), top-K surface projection, local-block fitting assembly, `OnceLock` curve caching, and zero-copy Python `out=` buffers.
- Verified across macOS ARM64 (M1 Pro), Linux x86_64 (WSL Ubuntu 7800X3D), and native Windows x86_64 (7800X3D), delivering 2×–20× end-to-end speedups over `v0.1.0`.

## [0.1.1] - 2026-12-19

### Added
- Free-threaded Python (`#[pymodule(gil_used = false)]`), pickle (`__reduce__`) and `__repr__` on `NurbsCurve` & `NurbsSurface`, `SCOPE.md`, `CITATION.cff`, and cross-OS GitHub Actions CI & wheel release workflows.

## [0.1.0] - 2026-12-18

### Added
- Initial pure-Rust implementation of *The NURBS Book* Chapters 1–12 (curves, surfaces, manipulation, projection, interpolation, approximation, joint rational NURBS fitting, surface construction, shape modification, power-basis exchange) with PyO3/NumPy bindings and `rtgeomdl.compat`.
