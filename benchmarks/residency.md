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

The current implementation groups identical local control windows in blocks
of 16 samples and caches the local products, control indices and output
permutation. It retains the original size range and checks the actual
packed buffers against 16 MiB before allocating. Larger gathered windows
plus padded products (over 16 MiB) fall back to the existing local path.
No input scan or scalar host decision is needed. This avoids multiplying
structural zeros by NaN or infinity outside a sample's local window.
The old dense candidate spread one NaN to 1073 samples instead of 16.
The packed path and release both affected 16 on that input. Weighted and
plain mixed-batch tests also compare nonfinite transpose seeds. Existing
deterministic MPS routing is unchanged. On this Torch build, use
`.cpu().double()` when moving from Metal to CPU FP64. A single combined
conversion also fails on native `nn.Linear`.

A rotating comparison with seed 2148, random FP32 cotangents and 11
synchronized repetitions on the same machine gave these medians in ms.
Release uses the existing local path with the cache disabled. Dense is
the unsafe unshipped matrix control. Setup is the median of four builds
after the first. Packed bytes include both index arrays.

| device | samples | release | packed | dense | packed setup | packed bytes |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 1024 | 2.867 | .268 | .076 | .320 | 202880 |
| CPU | 16384 | 44.250 | 1.513 | 1.794 | 3.777 | 1399424 |
| MPS | 1024 | 3.689 | .629 | .443 | 2.217 | 202880 |
| MPS | 16384 | 48.957 | 1.314 | .793 | 5.413 | 1401728 |

First MPS setup took 87 ms at 1024 and 7.25 ms at 16384. Relative to
local evaluation the largest observed absolute differences were 4.77e-7
for values and 1.48e-5 for control VJPs. The standard mean-square probe
reported zero explicit cross-device copies on both cached MPS sizes.

### Historical dense candidate (superseded)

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

## Follow-up on binary scaling (#215–216)

**Defer both production changes.** With the same thread environment above,
run `python benchmarks/bench_scaled_lsq.py` and repeat with `--timing`.
The first run emits an endpoint check and 432 diagnostic rows. The second
uses the actual Torch fixed-plan functions for the release comparison.
This experiment uses the same extension hash and machine as above.

For each RHS independently the probe reads the maximum absolute FP32 bit
pattern and constructs a normal power of two with exponent in [-126,127].
It divides before subtracting the first point and restores translation
before multiplying back. The transpose uses its own seed scale and no
translation. The surface uses U then V and reverses these for the VJP.
The guarded variant checks finite input/output and bitwise recovery of
inputs through normalization, then falls back to host solve or VJP per
direction. One scalar check synchronizes each direction. This is an
experimental necessary check only.

Independent SciPy cubic designs and economy QR with eliminated endpoints
provide the reference. For cancellation, take the middle row of the FP64
plan map or its transpose, select its two largest absolute entries i,j,
and set x[i] = float32(row[j]) × 2^40, x[j] = −float32(row[i]) × 2^40,
all others zero. Repeat across V for surfaces. The inputs survive the
round trip. The following MPS components pass the guard without fallback.

| case | QR | release | guarded |
|---|---:|---:|---:|
| curve output [8,0] | −45.7831 | −45.7831 | +80.9146 |
| curve VJP [128,0] | 32.8885 | 32.8885 | 0 |
| surface output [4,0,0] | −543.295 | −543.295 | +2045.396 |
| surface VJP [32,0,0] | +1087.460 | +1087.460 | −1263.280 |

The curve design condition was 4.55 and surface axes 4.55 and 4.27.
A well-conditioned design does not bound relative error in a cancelling
output. For 32 samples raised to power 96 and four free controls (condition
26366), QR gave +7.50548e9, release +7.50530e9 and guarded −1.95875e10.
Scaling preserved constant maximum forward values. Opposite-sign ramps
still triggered some fallbacks. MPS flushed the smallest subnormal during
division. The guard caught all MPS subnormal and within-RHS 2^-100 to
2^100 stress cases. Separate RHS magnitudes alone did not cause this loss.
The JSON distinguishes FP32 reference overflow from finite mismatches.
An unequal rounded component alone need not imply material error.

Nine paired warm medians in ms, rotating order after each trial, two
warmups, seed 215 for data and independent cotangents. Setup is extra
map construction and transfer including separate surface axis plans.

| shape | release CPU | release MPS | scaled MPS | guarded MPS | extra setup MPS | map KiB |
|---|---:|---:|---:|---:|---:|---:|
| 256×3 | .065 | 1.016 | .875 | 2.159 | .619 | 16 |
| 256×384 | .730 | 1.860 | 1.083 | 3.102 | .294 | 16 |
| 4096×3 | .478 | 1.576 | .968 | 2.235 | .650 | 256 |
| 4096×384 | 8.242 | 11.149 | 2.060 | 10.716 | .772 | 256 |
| 32×64×3 | .108 | 1.307 | 1.200 | 3.209 | .677 | 6 |
| 128×256×3 | .796 | 1.985 | 1.289 | 3.109 | .687 | 24 |

All ordinary guarded forwards fell back and all VJPs took the candidate.
For 4096×384, release and guarded ranges overlap (9.90–11.91 and
10.06–12.26 ms). Explicit MPS waits totaled median .008, 1.499 and
.007 ms for release, scaled and guarded. Host transfers and scalar waits
already block inside dispatch. Persistent map bytes exclude temporaries.
At 4096×384 each full-size FP32 or int32 scratch array adds 6 MiB.
Shared-process RSS peaked at 589348864 bytes. Device peak was unmeasured.
No JAX accelerator or CUDA inference follows from these Torch results.

**Separate release issue.** For five uniform parameters, clamped cubic
knots [0,0,0,0,1,1,1,1], four controls and default pinned endpoints,
`plan.solve(np.array([[1.], [2.**100], [1.], [1.], [1.]]))` returns
zero at both endpoints. A 5×5×1 ones grid with [0,1,0] set to 2^100
also returns four zero corners. The expected values are one by pinning.
The probe prints both cases before the stress rows. Investigate loss of
small offsets during FP64 centering separately. Falling back to the
release implementation preserves this existing defect.

## Fixed-input transfer audit

Use `trace_residency.py` for event attribution. Keep profiling separate from
the timing benchmark above. This probe runs no training or optimizer updates.
It checks FP32 degree-one curves, grid surfaces and paired scattered surfaces
against exact dyadic values and control pullbacks. Dynamic surfaces also check
parameter pullbacks. Fixed paths serve as negative controls and dynamic host
bridges as positive controls. The Torch curve control calls the explicit
Rust bridge so that CUDA dispatch cannot remove the calibration transfers.
It does not measure the public Torch CUDA curve dispatcher. The JAX
curve and paired surface bridges use equal weights of 256 to force the host fallback while
preserving the reference polynomial. A separate dynamic case uses the
public unweighted curve or paired surface path and requires zero executed pure and validation
callbacks.

From the checkout with its matching extension, NumPy, Torch and JAX, select
`cpu` or `cuda:N` (an ordinal among visible local devices). For CUDA install
CUDA-enabled builds with working CUPTI. Set `CUDA_VISIBLE_DEVICES` before
launch if needed. Each case uses a new process and a fresh output directory.

```bash
export PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
device=cpu  # change to cuda:N for hardware review
out=$(mktemp -d)
git rev-parse HEAD > "$out/commit"
status=0
for backend in torch jax; do
  for case in curve grid scattered; do
    path="$out/$backend-$case"
    python benchmarks/trace_residency.py "$backend" "$device" "$case" "$path" \
      > "$path.jsonl" 2> "$path.stderr" || status=1
  done
done
echo "$out"
test "$status" = 0
```

Review the logged extension hash, device, versions and all six completion
records. CPU checks cannot establish GPU residency. The CUDA probe requires
the selected device and checks input and output placement. Its JAX process
uses `JAX_PLATFORMS=cuda,cpu` with a GPU default so host callbacks can run.
The regular required-test runner sets JAX to CPU.

Replay CUDA Torch traces offline and run the synthetic checks with

```bash
python benchmarks/audit_residency.py "$out"/torch-*/torch.json
python -m pytest -q tests/test_residency_trace.py
```

Kineto must correlate CPU launches to GPU activity IDs. A worker launch
requires a containing autograd CPU operation inside a unique VJP range.
Check roundtrip copies, local copy, scalar read, NumPy conversion and explicit
sync calibration. Each repeated fixed phase needs kernels and zero host
transfers or forced syncs. Each repeated bridge phase needs both directions,
including inference where Torch dispatch can miss copies. Missing or
ambiguous evidence is inconclusive and fails the audit.

JAX still requires manual XPlane review. Verify GPU kernels, explicit get/put,
scalar read and consumed callback controls. Inspect repeat launches separately
from setup, cold compilation, drains and verification. Require no host copies,
callbacks or forced sync in fixed repeats. JAXPR mentions can exceed runtime
callback counts. The probe records `pure_callback` and `debug.callback` separately. A completion
record alone cannot certify residency or cover an end-to-end training step.

The fixed linear pullback can be constant-folded when both its basis and
cotangent are closed over. A device copy of that result does not demonstrate
a contraction. The JAX probe places two distinct FP32 cotangents in setup
and passes them as runtime arguments for every fixed and bridge VJP. One
executable per phase is lowered and compiled in `/compile`. Cold, repeat1
and repeat2 call it with seed IDs 0, 1 and 0 respectively. After the drains,
`/verify` checks each result against its own analytic NumPy reference.
The fixed pullback can legitimately discard the control input.

For fresh CUDA runs, inspect each fixed VJP JAXPR for a cotangent input after
the semicolon. In XPlane correlate each repeat dispatch with its own GPU
compute kernel using launch IDs or XLA operation metadata, including work
that finishes during the drain. Reject copy-only or missing evidence.
Exclude compilation, setup, verification and calibration activity. Check
that no compilation or host transfer occurs in either fixed repeat. Retain
the callback, explicit get/put and scalar controls for trace calibration.
