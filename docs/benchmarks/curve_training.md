# Curve training release benchmarks

**Awaiting the RTX 4090 live run.** Two decisions remain open. Bank performance
requires repeatable wins on matched, accurate cells. Robotics requires a
working connected training path in addition to the isolated comparison.
A faster isolated operator alone leaves the end-to-end claim on hold.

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

| Decision | Matched cells / failures | Device median / p95 | Wall median / p95 | Queries/s | Peak bytes | Max errors | CUPTI and traces |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bank owned / external / maps | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| Robotics loop / native | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| Robotics connected loss / VJP | Pending | Pending | Pending | Pending | Pending | Pending | Pending |

Publish per-cell results before drawing any conclusions. Report upstream
limitations independently and restrict any leadership claim to measured
shapes, layouts, dtypes and modes.
