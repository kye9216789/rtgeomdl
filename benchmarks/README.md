# Benchmarks

This directory hosts reproducible Python performance and numerical parity benchmarks comparing `rtgeomdl` against `geomdl` (and `scipy.interpolate` where applicable for non-rational B-splines).

## Running Python Benchmarks

Make sure the native release extension is built first:

```bash
uv run --no-sync maturin develop --release
```

Then run the benchmark harness:

```bash
# Standard run (4 suites: curve_eval, curve_ders, layer0_basis, layer0_knot_param)
uv run --no-sync python benchmarks/bench_geomdl.py

# Quick smoke benchmark (fewer rounds)
uv run --no-sync python benchmarks/bench_geomdl.py --quick

# Full sweep (includes 100,000-point curve evaluations and tighter timing bounds)
uv run --no-sync python benchmarks/bench_geomdl.py --full

# Run a single suite or substring filter
uv run --no-sync python benchmarks/bench_geomdl.py --suite curve_eval
uv run --no-sync python benchmarks/bench_geomdl.py --filter rational_3d

# Export machine-readable JSON and GitHub-ready Markdown tables
uv run --no-sync python benchmarks/bench_geomdl.py --json benchmarks/results.json --markdown benchmarks/results.md

# Control Rayon thread count for single-threaded vs multi-threaded comparison
RAYON_NUM_THREADS=1 uv run --no-sync python benchmarks/bench_geomdl.py --suite curve_eval
```

## Exponential-Scale Industrial Benchmarks & 2D Log-Log Plots

Run `bench_scaling.py` to sweep every implemented algorithm on an exponential grid up to industrial CAD / CAM / robotics problem sizes (`10` → `300,000` curve points and `8×8` → `512×512` / `262K` surface grids) and generate per-algorithm 2D log-log latency comparison charts plus a combined dashboard (pure-Python SVG, zero external plotting dependencies):

```bash
# Full exponential sweep (35 algorithms across 11 suites) -> writes SVGs, JSON, and Markdown summary to benchmarks/charts/
uv run --no-sync python benchmarks/bench_scaling.py

# Fast power-of-10 sweep
uv run --no-sync python benchmarks/bench_scaling.py --quick

# Specific suites or algorithms
uv run --no-sync python benchmarks/bench_scaling.py --suite surface_eval surface_ops surface_fitting
uv run --no-sync python benchmarks/bench_scaling.py --algo rational_3d_p3_eval surface_a9_4_interpolate --out-dir benchmarks/charts
```

Each SVG chart overlays:
- Median latency curve + shaded `min`–`p95` stability band on log-log axes
- Industrial real-time reference lines at **1 ms (1 kHz control loop)** and **16.7 ms (60 FPS interactive CAD)**
- Direct speedup callouts and verified `max_abs_err` numerical parity footer
- Automatic reference cutoff (`--max-ref-s`) when pure-Python `geomdl` hits multi-second $O(N^2)$ scaling walls, while `rtgeomdl` and `scipy` continue to maximum industrial scale.

## Suites & Coverage

| Suite | Phase | Scope |
| :--- | :---: | :--- |
| `curve_eval` | Phase 1 | 2D/3D rational NURBS & non-rational B-spline `eval_batch` (10 to 300k pts) and single `eval(u)` |
| `curve_ders` | Phase 3 | 3D rational NURBS (`A4.2`) & non-rational B-spline (`A3.2`) `eval_ders_batch(N, order=3)` (10 to 100k pts) |
| `layer0_basis` | Phase 2 | `A2.1` `find_span`, `A2.2` `basis_funs`, `A2.3` `ders_basis_funs`, `A2.4` `one_basis_fun`, `A2.5` `ders_one_basis_fun` |
| `layer0_knot_param` | Phase 2 | Uniform knot generation, Eq. 9.8 knot averaging, chord/centripetal curve parameterization, `A9.3` surface grid parameterization |
| `curve_ops` | Phase 4 | `A5.1` `insert_knot`, `A5.4` `refine_knots`, `A5.6` `decompose_bezier`, `A5.9` `elevate_degree` (16 to 16k ctrlpts) |
| `query` | Phase 5 | `§6.1` `project_points_batch` (AABB + bracketed Newton + Rayon) vs `scipy.optimize.minimize_scalar` (10 to 30k pts) |
| `fitting` | Phase 6 | `A9.1` `interpolate_curve`, `§9.4.1` `approximate_curve` (vs `geomdl` & `scipy`), `A9.12` `approx_local_cubic` (up to 100k pts) |
| `rational_fitting` | Phase 7 | Flagship `fit_rational_curve` (vs `scipy.optimize.least_squares`), `fit_conic_arc` (PCA + Hartley-Taubin + ODR), `A9.11` `approx_local_rat_quadratic` |
| `surface_eval` | Phase 8A | `A3.5` / `A4.3` 3D bicubic B-spline & rational `eval_grid` (`8×8` to `512×512`), scattered `eval_batch` (to `100K`), `A4.4` `eval_ders_batch(order=2)`, `§6.1` `project_points_batch` (vs SciPy `L-BFGS-B`) |
| `surface_ops` | Phase 8B | `A5.5` rational `refine_knots` U+V (`8×8` to `128×128`), `A5.7` `decompose_bezier` (`8×8` to `64×64` -> `3,721` patches) |
| `surface_fitting` | Phase 8C | `A9.4` `interpolate_surface` (`8×8` to `256×256`), `A9.7` `approximate_surface` (`12×12` to `320×320`), `§10.3` `loft_curves` (up to `1.5K` sections) |

## Methodology Notes

- **Interleaved A/B steady-state measurement:** Warmup iterations run first, then `rtgeomdl`, `geomdl`, and `scipy` run in alternating interleaved rounds (`min_rounds=5`, `max_rounds=20`) with GC disabled during each timed call so thermal drift and OS scheduling jitter hit all libraries equally.
- **No cold-shot mixing:** If a reference library exceeds `--max-ref-s` on its initial probe, that size and larger sizes are skipped cleanly rather than plotting an un-warmed single-shot latency alongside warmed medians.
- **Equal end-to-end work & tuned baselines:**
  - `a9_1_interpolate_curve` and `s9_4_1_approximate_curve` include centripetal parameterization and knot computation inside both `rtgeomdl` and the `scipy` baseline (vectorized NumPy).
  - `phase7_fit_rational_curve` gives `scipy.optimize.least_squares(..., method="trf")` an exact vectorized analytic Jacobian, precomputed design matrix, and LSQ initial guess, and verifies `sol.success` with RMS parity within `atol=1e-4`.
  - `bspline_3d_p3_ders3` precomputes `sp_bs3.derivative(0..3)` outside the timer, making SciPy slightly faster at `N=1K` (`0.91×`) before Rayon parallelism pulls `rtgeomdl` ahead at `N >= 3K` (`3.04×` at `100K`).
  - `surface_bspline_3d_eval_grid` and `surface_rational_3d_eval_grid` compare against SciPy's fastest tensor-product grid path — separable `BSpline(..., axis=0)` followed by `BSpline(..., axis=1)` (~20× faster than `NdBSpline` on grids; homogeneous lift + perspective divide for rational). Non-rational `128×128` ties (`0.99×`) before Rayon pulls ahead at `512×512` (`1.71×`, `959 µs`), while rational `512×512` reaches `3.67×` (`1.1 ms`).
  - `surface_rational_3d_eval_batch` uses `scipy.interpolate.NdBSpline` homogeneous lift for scattered `(u_i, v_i)` pairs (`10.3×` at `100K`).
  - `surface_a9_4_interpolate` and `surface_a9_7_approximate` include vectorized NumPy `A9.3` centripetal parameterization + knot computation and separable `make_interp_spline` / `make_lsq_spline` along `axis=0` and `axis=1`, matching control nets within `1e-14`.
  - `surface_project_points_batch` compares against coarse-grid warm-started `scipy.optimize.minimize(..., method="L-BFGS-B")` on `NdBSpline` homogeneous lift (`72.8×` at `N=300`, `max_err = 2.5e-12`).
  - `surface_rational_3d_ders2` verifies the triangular partial table `k + l <= 2` (*The NURBS Book* `A4.4`) against `geomdl.NURBS.Surface.derivatives(..., order=2)` (which evaluates the full square `0 <= k, l <= 2`).
- **Built-in numerical parity check:** Every benchmark verifies `max_abs_err <= atol` against `geomdl` and `scipy` before accepting results.
- **SciPy rational evaluation (`homog*`):** Non-rational B-splines (`weights=None`) match `scipy.interpolate.BSpline` natively. For rational NURBS evaluation, `scipy` has no native rational API, so the benchmark lifts control points to `(d+1)`-D homogeneous coordinates `P^w = (w*P, w)`, evaluates `scipy.interpolate.BSpline` / `NdBSpline`, and performs perspective division `C^w[:-1] / C^w[-1]` (marked with `*`).
- **Known-broken `geomdl 5.5.1` oracles:** Excluded where `geomdl` exhibits numerical defects (`remove_knot`, `degree_operations`, `degree_reduction`, `ders_one_basis_fun` with `order > degree`, degenerate `compute_params_surface` grids, `sweeping.sweep_vector`).

## Pure-Rust Microbenchmarks

For pure-Rust `criterion` benchmarks (no Python/PyO3 overhead), run:

```bash
cargo bench -p rtgeomdl-core
```

See the [fixed-input transfer audit](residency.md#fixed-input-transfer-audit) for Torch and JAX trace collection and offline checks.
