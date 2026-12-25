# Host boundaries in differentiable geometry

Run from a checkout with the matching release extension, SciPy, Torch and JAX.
For a baseline use this script with v0.4.1 sources. Keep the machine idle and
repeat in a fresh process. Use --filter curve-4096-384 to narrow the run.
Use --devices cpu jax without Metal. The first device is the reference.

```sh
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 RAYON_NUM_THREADS=4 \
XLA_FLAGS=--xla_cpu_multi_thread_eigen=false PYTHONPATH=python \
python benchmarks/bench_residency.py --reps 7 > run.jsonl
```

Seed 209, FP32 inputs, 16 cubic controls per axis, fixed UV or dynamic
parameters with control gradients, fixed LSQ with data gradients, and squared
distance to a unit segment with target gradients. Targets project strictly
inside the segment, so the resident analytic control is exact for these inputs
only. Dense SciPy basis and plan VJP matrices are experimental controls.
Surface fits use two axis matrices. Each step seeds the VJP with 2y/size
(mean square loss). Rows report maximum absolute output and gradient errors
against the first fixed path. Setup excludes input placement. JAX asynchronous
setup may spill into cold time, which includes tracing and compilation.
After cold and one warmup, each sample contains forward dispatch, forward
wait, seed plus backward dispatch, backward wait in ms. Sum all four for
step latency. Host blocking inside dispatch is charged there. CPU waits are
timer overhead. RSS is cumulative process high water (bytes on macOS).
MPS live bytes are allocator snapshots, not device peak. Run cases separately
for memory comparisons. JAXPR counts are static callback sites. Torch profiler
copy events include local copies. Separate dispatch traces report explicit
cross-device _to_copy source, destination, source bytes and host duration.
Tracing perturbs latency and misses backend-internal traffic. Never divide
traced duration by uninstrumented latency.

## Release observations

c9fd9ad on M1 Pro, macOS 27.3, Torch 2.16.0, JAX 0.12.1 CPU only,
CPython 3.12.9, NumPy 2.5.5, SciPy 1.18.1. Loaded 0.4.1 extension SHA256
debc3aaa2908b6c4fd7fce004e6941d5bb95b8630e2e9f9fd76beb11968bfe4c.
Seven-step MPS medians in ms and observed explicit copies per step.

| case | existing | resident | copies | source bytes |
|---|---:|---:|---:|---:|
| grid 128² fixed | 1.38 | 1.20 | 0 | 0 |
| grid 128² dynamic | 2.22 | 1.20 | 6 | 400384 |
| scattered 1024 fixed | 7.37 | 0.94 | 0 | 0 |
| scattered 16384 fixed | 55.01 | 1.06 | 0 | 0 |
| scattered 16384 dynamic | 5.29 | 1.06 | 6 | 530432 |
| projection 16384 | 4.74 | 0.75 | 5 | 524312 |
| curve 256×3 | 1.17 | 0.55 | 4 | 6528 |
| curve 256×384 | 1.95 | 0.63 | 4 | 835584 |
| curve 4096×3 | 1.66 | 0.64 | 4 | 98688 |
| curve 4096×384 | 10.41 | 0.89 | 4 | 12632064 |
| surface 128×256×3 | 1.79 | 0.84 | 4 | 792576 |

Torch CPU 256×3 took 0.062 ms in the first run. Small MPS samples varied
by several fold. Fixed scattered cost here predominantly reflects chunking.
For #210 prioritize measuring callback removal on dynamic evaluation and
projection. The LSQ gap also includes CPU factor application and precision
changes. These comparisons cannot establish a common transfer fraction.

## Execution contract

Fixed layers precompute basis data on host. Torch buffers should match the
input device and accumulation dtype to avoid conversions. JAX fixed closures
capture basis constants. Neither showed callbacks for these unweighted cases.
Torch dynamic evaluation, projection and fixed LSQ use CPU float64 work with
results returned in the API's promoted dtype. JAX JIT showed two pure callback
sites per differentiated call for these paths. JAX x64 settings still apply.
Device availability, unsupported dtype errors, input validation and existing
deterministic routing remain framework/API specific. No automatic retry on
allocator failure. Reduce the workload or select CPU explicitly. This probe
does not qualify CUDA, JAX accelerators, low precision or all weight regimes.

## Fixed scattered selection (#213–214)

CPU and MPS layers with matching FP32/FP64 accumulation buffers, at least
1024 samples, at most 256 controls and at most 16 MiB of dense coefficients
cache a nonpersistent matrix. The size is checked before allocation. Host
construction and device storage can coexist. Moving the module regenerates
coefficients from FP64 data. Other sizes and mismatched fields retain the
local path. Deterministic MPS retains chunked dense evaluation. The bounds
are conservative sample-based choices, not universal crossovers.

| samples | CPU before → after ms | MPS before → after ms | CPU setup before → after ms | MPS setup before → after ms |
|---|---|---|---|---|
| 1024 | 3.683 → 0.075 | 7.373 → 0.608 | 0.29 → 1.11 | 1.85 → 84.73 |
| 16384 | 51.553 → 1.753 | 55.010 → 1.115 | 2.12 → 5.84 | 3.68 → 216.94 |

Before used the full matrix, after used --filter scatter --devices cpu mps.
MPS setup includes lazy initialization and varied substantially (1024 took
2.36 ms after grid warmup). At these observed costs CPU recovered setup
in one step, MPS in 13 and 4 respectively. Device live storage rose by
1 and 16 MiB. Full baseline process peak RSS was 951140352 bytes. The
128² fixed grid step on MPS was 1.38 then 0.97 ms in full Torch runs,
with high variance and unchanged grid contraction. No grid speedup claim.
Tests compare batched rational and plain values and gradients to the local
path, including repeated coordinates and endpoints.

## Fixed LSQ promotion decision (#215–216)

Run the same command with --stress-lsq for adversarial forward checks.
The experimental matrix is plan.vjp(I).T for one fixed set of parameters,
knots, weights, endpoint flags and smoothing. Regenerate on any change.
For m samples and n controls the FP32 map costs 4mn bytes, plus the FP64
identity and VJP during setup. The largest curve here needs 256 KiB for
the map. SurfaceLsqDiffPlan uses two unweighted axis plans, U then V,
with common flags. The 128×256 case needs 24 KiB for two maps. No full
Kronecker matrix is built. Auto-parameter derivatives, scattered fits and
nonseparable weights are outside this experiment.

Independent augmented QR in tests/test_fixed_lsq_reference.py covers
pinned and free endpoints, zero weights, integrated smoothness penalty
(second parameter derivative squared), clustered data, rectangular grids
and transpose application. At design condition ~1106 the curve map differed
by at most 1.57e-12 in FP64. Across ordinary FP32 resident controls relative
to Torch CPU, observed absolute maxima (output, input VJP) were
(5.01e-6, 1.87e-8) for curves and (2.87e-6, 9.32e-9) for surfaces.

On MPS the 4096×384 and 128×256×3 maps moved constant 1e8 by 104 and
64 respectively. At constant FP32 max, 4992 and 756 outputs became
nonfinite versus zero in the normalized plans. Subtracting the first point
fixes constants but overflows for opposite signs (6144 and 768 nonfinite,
versus 2688 and 336 including actual FP32 output overflow in the plans).
A raw matmul also bypasses finite input and gradient rejection. These
controls remain isolated in the benchmark. Production keeps normalized
host solves, Rust validation, first-order restrictions and JAX callbacks.
A safe accelerated implementation still needs scale and conditioning
guards, validation costs and independent remeasurement.
