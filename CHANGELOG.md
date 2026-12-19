# Changelog

All notable changes to `rtgeomdl` are documented in this file.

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
