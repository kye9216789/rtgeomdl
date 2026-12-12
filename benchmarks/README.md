# Benchmarks

This directory hosts reproducible Python performance and numerical parity benchmarks comparing `rtgeomdl` against `geomdl` (and `scipy.interpolate` where applicable for non-rational B-splines).

## Running Python Benchmarks

Make sure the native release extension is built first:

```bash
uv run --no-sync maturin develop --release
```

Then run the benchmark harness:

```bash
# Standard run (all currently implemented suites: curve_eval, layer0_basis, layer0_knot_param)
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

## Suites & Coverage

| Suite | Phase | Scope |
| :--- | :---: | :--- |
| `curve_eval` | Phase 1 | 2D/3D rational NURBS & non-rational B-spline `eval_batch` (100 to 100k pts) and single `eval(u)` |
| `layer0_basis` | Phase 2 | `A2.1` `find_span`, `A2.2` `basis_funs`, `A2.3` `ders_basis_funs`, `A2.4` `one_basis_fun`, `A2.5` `ders_one_basis_fun` |
| `layer0_knot_param` | Phase 2 | Uniform knot generation, Eq. 9.8 knot averaging, chord/centripetal curve parameterization, `A9.3` surface grid parameterization |
| *(planned)* `curve_ders`, `curve_ops`, `fitting`, `rational_fitting`, `surface_eval` | Phases 3–8 | Registered incrementally in `SUITE_BUILDERS` as each phase completes |

## Methodology Notes

- **Steady-state measurement:** Curve and knot objects are constructed outside the timed loop; GC is paused during timed rounds; warmup iterations run before measurement.
- **Built-in numerical parity check:** Every benchmark verifies `max_abs_err <= 1e-9` against `geomdl` and `scipy.interpolate.BSpline` before reporting speedups.
- **SciPy comparison (`native` vs `homog*`):** Non-rational B-splines (`weights=None`) match `scipy.interpolate.BSpline` natively (`0.0` error). For rational NURBS evaluation, `scipy` has no native rational API, so the benchmark lifts control points to `(d+1)`-D homogeneous coordinates `P^w = (w*P, w)`, evaluates `scipy.interpolate.BSpline`, and performs perspective division `C^w[:-1] / C^w[-1]` (marked with `*`). Note that this workaround only covers evaluation — SciPy still cannot perform **rational NURBS fitting** (weight optimization).
- **Known-broken `geomdl 5.5.1` oracles:** Excluded where `geomdl` exhibits numerical or runtime defects (e.g., `ders_one_basis_fun` is only benchmarked for `order <= degree`; `parameterize_grid` uses non-degenerate grids).

## Pure-Rust Microbenchmarks

For pure-Rust `criterion` benchmarks (no Python/PyO3 overhead), run:

```bash
cargo bench -p rtgeomdl-core
```
