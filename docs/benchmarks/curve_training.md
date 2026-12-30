# Curve training release benchmarks

On the [RTX 4090 run](#rtx-4090-results), curve banks won every matched
identity-map comparison. Standalone input maps often cost more than the
comparator. Native trajectory batches accelerated the isolated operator,
and the connected training path passed in eager and CUDA Graph modes.

## Reproduction

Run from the repository root with the target rtgeomdl build, NumPy, SciPy,
PyTorch and Triton installed. Use a CUDA-enabled ChronoPath and LieFlow build.
Record the exact wheel artifacts externally. For locally built wheels export
`RTGEOMDL_COMMIT`, `CHRONOPATH_COMMIT` and `LIEFLOW_COMMIT` from their build
records. The report distinguishes these declarations from discovered commits
and records native binary SHA-256 hashes. Install the comparator from Git so
its commit is available in distribution metadata.

```bash
python -m pip install 'torchcurves @ git+https://github.com/alexshtf/torchcurves.git@1a995547398db0277c419ebc8490fb78b6840717'
python benchmarks/bench_robotics_e2e.py --inspect-libs
python benchmarks/bench_vs_torchcurves.py --device cpu --profile quick --repeats 2 --out-json /tmp/bank-smoke.json
python benchmarks/bench_robotics_e2e.py --device cpu --op-only --profile quick --repeats 2 --out-json /tmp/op-smoke.json
```

For release evidence use a fresh output directory. Each command writes a JSON
report and a sibling directory ending in `.traces`. Run sequentially on an
idle GPU. The full sweep starts thousands of profiler processes. Use
`--shard 0/100` through `--shard 99/100` with distinct output filenames to
split a command into resumable jobs. Each shard retains both sides of a pair.
The quick profile uses one shape per suite. The default execution mode is eager.

```bash
flags="--device cuda --profile full --dtypes fp32,fp64 --modes eager,inductor,cudagraph --layouts contiguous,strided --warmup 10 --repeats 31 --seed 404 --cupti"
python benchmarks/bench_vs_torchcurves.py $flags --out-json results/bank.json
python benchmarks/bench_robotics_e2e.py --op-only $flags --out-json results/op.json
python benchmarks/bench_robotics_e2e.py --e2e $flags --out-json results/e2e.json
```

## Matched inputs and accuracy

All splines use cubic open uniform knots on [0, 1]. Seeded FP64 inputs are
cast to the cell dtype. Strided leaves use every other storage element.
Forward retains autograd recording. VJP includes forward and the joint
gradient of the mean squared output, or of the connected scalar loss.
Functional gradients avoid persistent gradient accumulators on replay.

- **Bank** uses all combinations of B = 64, 512, 4096, M = 16, 64, 256,
  N = 8, 16, 32 and D = 1, 8. Quick uses 64 × 16 × 8 × 1.
  Owned controls compare NurbsCurveBank with BSplineCurve. External controls
  compare eval_curve_bank with BSplineBasis. Both use the same [M,N,D]
  controls and [B,M] queries. Identity, real.rational and real.arctan run
  separately, including standalone map costs once per B,M. Higher AD
  differentiates the sum of all first gradients with create_graph enabled
  for the first pass. An input map named rational does not add NURBS weights.
  Weighted NURBS has no matched comparator.
- **Isolated robotics** compares a Python loop over individual curves with
  native [B,Q] queries and [B,N,7] controls. B = 1, 32, 128 and Q = 16, 128
  use N = 12. The RoboMimic chunk shape sweep adds B = 32, 64, Q = 16, 32
  and every N from 8 to 16. These are synthetic inputs at trajectory chunk
  shapes. Quick uses B = 32, Q = 16, N = 8. Both paths use the same prepared
  knots, values or jets through order two, and polynomial, shared [N] or
  distinct [B,N] positive weights. Gradients cover queries, controls and
  any weights.
- **Connected robotics** uses the same shapes with polynomial paths close
  to linear motion. ChronoPath solves a rest-to-rest problem on Q+1 nodes
  from first and second spline derivatives with unit joint speed limits,
  acceleration limits of two and smooth barrier parameter 0.004. Each
  trajectory is sampled 41% into every solved time interval. The second
  native evaluation feeds LieFlow SO(3) exponential coordinates from the
  first three components into a squared chordal residual to identity,
  four times the squared vector part of the unit quaternion. The loss adds
  mean squared remaining coordinates, velocity and acceleration with weights
  1, 0.01 and 0.001. This is a pose proxy, without robot forward kinematics.

For bank and isolated rows the reference uses FP64 SciPy basis derivatives
at the represented knots, local Taylor derivatives for autograd and the
homogeneous quotient rule. The accuracy array lists output, gradients in
input order and then Hessian-vector products where requested. The mixed
absolute and relative budgets are 3e-5 and 3e-4 for FP32, 2e-10 and 2e-9
for FP64. These screening thresholds allow accumulation and cancellation
on these seeded inputs. Inspect failures individually, especially near knots.

Connected rows check the solved clock and all perturbed statuses outside
timing. They check q̇ = C′u̇ and q̈ = C″u̇² + C′ü against centered differences
of position and velocity over 1% of each interval (absolute 0.003, relative
0.01). A centered control perturbation along the mean-centered controls
re-solves both profiles and checks that samples stay in the same smooth
segments. Steps are 0.002 for FP32 and 1e-5 for FP64 to limit roundoff in
the scalar difference. The directional budgets are respectively 2e-4 plus
2% and 1e-7 plus 2e-5 relative. The scalar reference uses the same solved
clock with SciPy FP64 jets and the half-angle formula. Full gradients are
compared to eager and separately sampled by the directional check. This
does not certify the solver or every gradient direction.

## Reading the evidence

The JSON envelope contains schema_version, environment and rows. Match
cell.pair within a run and inspect status and reason before comparing samples.
Missing libraries, unavailable features, upstream errors, mismatches and
failed audits are excluded from claims. Successful execution alone is
insufficient. Archive the JSON and raw traces with the wheels.

- Repeats alternate execution order. Wall milliseconds include waiting for
  the final event. Device milliseconds use CUDA events. Each series includes
  raw samples, median, p95 and queries per second at the median (BM or BQ).
  Peak allocated and reserved byte increments start after input setup and
  include graph capture and its private pool. CPU device metrics are null.
- Inductor requires strict fullgraph forward compilation. Autograd drives
  the backward outside that Python entry point. CUDA Graph captures the
  complete operation after side-stream warmup. Replay must match eager on
  changed in-place inputs and the original reference after restoration.
- Each audited hot region runs in its own process with one Kineto session.
  CALIB_SPAN must detect pinned H2D, D2H and synchronization. SOLVE_SPAN
  requires zero of all three, positive attributed kernel count and duration,
  and graph launches exactly for replay. POST_WAIT synchronizes separately.
  CPU annotation windows own GPU events by launch correlation. Ambiguous
  or missing attribution fails the audit. Inspect kernel_names and the
  trace for the expected operations, including the dynamic curve kernel.
  An identity map with no GPU work cannot certify a nonempty hot region.

## RTX 4090 results

These measurements come from the December 30, 2026 development build before
the 0.6.0 version bump. Each speedup divides the baseline median CUDA event
time by the rtgeomdl median for the same cell. Ranges below span group
medians unless explicitly identified as a single observation.

### Gate 1 · Curve banks against torchcurves

**Conditional pass.** With the identity map, rtgeomdl won every matched
forward and VJP pair. The initial summary reported **468/468**. Recounting
the archived JSON by pair ID with both statuses `ok`, both accuracy checks
passing, `mapping=none` and workload `owned` or `external` gives **622/622**
(456 FP32 and 166 FP64). The table uses the reproducible count. The original
summary did not specify a filter that yields 468.

| Controls | Dtype | Pairs per mode, forward / VJP | Eager, forward / VJP | CUDA Graph, forward / VJP |
| --- | --- | ---: | ---: | ---: |
| Owned | FP32 | 57 / 57 | 1.61× / 1.92× | 2.76× / 3.43× |
| External | FP32 | 57 / 57 | 1.72× / 2.00× | 2.79× / 3.41× |
| Owned | FP64 | 6 / 57 | 2.55× / 3.97× | 1.97× / 2.66× |
| External | FP64 | 6 / 14 | 1.63× / 3.95× | 1.97× / 2.06× |

The medians span **1.61×–3.97× eager** and **1.97×–3.43× CUDA Graph**.
The largest individual ratio was 22.65×. For the large owned FP32 VJP
below, torchcurves allocated about 2.3× as much peak incremental VRAM.
Across owned and external runs, maximum absolute differences from FP64
SciPy were 1.37e-6 in FP32 and 4.00e-15 in FP64 for rtgeomdl.

- Standalone FP32 `input_map` medians for `real.rational` and `real.arctan`
  were **0.01×–0.38× eager**, **0.11×–0.29× CUDA Graph** and **0.94×–1.03×
  under Inductor** (forward and VJP for Inductor). Combined map and bank
  workloads included losses of 0.45×–0.97× at small and medium shapes.
  At 4096 × 256 × 32 × 8, owned FP32 CUDA Graph VJP reached 2.01× for
  rational and 2.14× for arctan.
- rtgeomdl ran `torch.compile(backend="inductor", fullgraph=True)` forward
  and VJP with zero forward graph breaks, plus eager and CUDA Graph
  higher-order AD with `create_graph=True`. Pinned torchcurves passed
  0/72 compiled bank forward/VJP cases and 0/24 eager/replay higher-order
  bank cases. Its `BSplineCurve` lacks rational weights, so weighted
  NURBS has no speed ratio.
- Of 976 rows per implementation, rtgeomdl had 960 successes and 16
  Inductor higher-order errors (backward compiled with non-empty donated
  buffers). torchcurves had 864 successes, 72 errors and 40 unavailable
  cases. Failed and unsupported cases contribute no wins.

### Gate 2 · Batched trajectories and connected training

**Pass for eager and CUDA Graph.** All **1,188/1,188** isolated rows
passed (594 loop/native pairs). Each trajectory had seven coordinates.
The table compares a Python loop with one native `u[B, Q]` call.

| B | Median device speedups across dtypes and modes | Coverage |
| ---: | ---: | --- |
| 1 | 1.00×–1.10× | Some individual cells favored the loop |
| 32 | 24.6×–204.9× | Core and RoboMimic shapes |
| 64 | 43.5×–60.0× | RoboMimic shapes, N = 8…16, FP32 eager and replay |
| 128 | 50.9×–154.4× | Core shapes, individual Inductor forward peak of 3,583× |

Against SciPy, native maximum absolute errors for values / order-two jets
were 1.482e-7 / 5.934e-3 in FP32 and 2.290e-16 / 4.093e-12 in FP64.
All met the mixed tolerances above.

The connected rtgeomdl → ChronoPath → rtgeomdl → LieFlow loss passed
**128/128** eager and CUDA Graph rows across FP32 and FP64, forward and
VJP, contiguous and strided inputs, six core and four RoboMimic shapes.
Solver validity, velocity and acceleration chain rules and replay agreement
passed. Maximum directional gradient differences against centered finite
differences were **4.46e-12 FP64** and **7.60e-6 FP32**. All 12 additional
Inductor rows reported `upstream_error` because Dynamo rejected the custom
JVP in `chronopath.torch.Solve`. The isolated speedups do not measure
end-to-end acceleration.

### Representative contiguous FP32 CUDA Graph VJPs

The bank uses the identity map and 4096 × 256 × 32 × 8. Robotics uses
128 × 128 × 12 with polynomial controls and order-two jets. Times are
median / p95 in milliseconds. Memory is peak incremental allocation.

| Path | Device ms | Wall ms | Million queries/s | Bytes |
| --- | ---: | ---: | ---: | ---: |
| Owned bank | 0.946 / 0.952 | 2.191 / 2.646 | 1,108.2 | 135,276,032 |
| torchcurves | 5.258 / 6.125 | 6.479 / 8.162 | 199.4 | 314,844,160 |
| Loop | 4.292 / 7.584 | 4.429 / 7.716 | 3.82 | 5,580,288 |
| Native | 0.058 / 0.184 | 0.171 / 0.218 | 282.25 | 5,531,136 |
| Connected | 100.167 / 100.226 | 100.280 / 101.005 | 0.164 | 42,285,568 |

### Calibrated CUPTI audit

**120/120** sampled regions passed. H2D / D2H / synchronization counts
were `CALIB_SPAN 1/1/1` and `SOLVE_SPAN 0/0/0`. Gate 1 covered 38 rtgeomdl
and 30 torchcurves rows. All 32 rtgeomdl curve rows recorded
`dynamic_kernel=True`. The flag was inapplicable to six standalone maps
and the comparator. Gate 2 observed the dynamic kernel in all 19 loop,
19 native and 14 connected audits.

### Build and sampling record

The drivers ran sequentially on an idle NVIDIA GeForce RTX 4090 (24,564 MiB),
driver 610.88, WSL2 Linux `6.18.58.1-microsoft-standard-WSL2`, Python 3.12.3,
Torch 2.16.0+cu132, CUDA 13.2, Triton 3.9.0, JAX 0.12.1, NumPy 2.5.5 and
SciPy 1.18.1. Input bundle `v060_t6_bench.bundle` had SHA-256
`4bd3d1c29542036e477ca4fd5b6522312a2b18f8aeb38c34f6b061bc5a94402f`.

| Component | Git commit | Loaded native binary SHA-256 |
| --- | --- | --- |
| rtgeomdl 0.5.6, `_core` | `96eb049c45d2c93e58b9b9257ac7a8dcfbbe5641` | `17bcd5aba90b85c57603d5fa454abc75a4fb960aa8aa7cc02c190ae57a525d9d` |
| torchcurves | `1a995547398db0277c419ebc8490fb78b6840717` | Pure Python |
| ChronoPath CUDA, `_native` | `8ed2a1f4fe6411ea75961454a9f16cf86c5429b0` | `51730146dfd8332b666cbe6e3ee603d9b9f9e6e1316a79a708d40e28f8bfa67c` |
| LieFlow 0.1.0 CUDA, `_core` | `3dd134850e84d683f7b573ecd23bec561de83f3e` | `9efd7b4479dc2b58961240437d3a236fe60b3412a9bca9035bc73bfc0dba78d0` |

Both runs used seed 404 and sampled the full profiles above. Gate 1 used
10 warmups and 31 repeats for 976 pairs. All 54 shapes covered FP32
owned/external forward and VJP and FP64 owned VJP with identity mapping
in eager and replay. Additional factors included striding, maps and
compilation at 64 × 16 × 8 × 1, 512 × 64 × 16 × 8 and 4096 × 256 × 32 × 8.
Gate 2 used 5 warmups and 15 repeats for 1,328 rows, including all 36
synthetic RoboMimic chunk shapes in the isolated sweep.
