# Core Concepts & Contracts

This page explains the mathematical conventions, memory/dtype rules, tolerance defaults, and exception hierarchy that govern every curve, surface, fitting, and differentiation call in `rtgeomdl`.

---

## 1. Mathematical Representation

### Parameter Domain, Clamping & Knot Multiplicity

A NURBS curve of degree $p \ge 1$ with $n$ control points requires a non-decreasing knot vector $U = [u_0, u_1, \dots, u_{m-1}]$ of length:

$$
m = n + p + 1
$$

The active parameter domain is $[u_p, u_n]$. Outside this domain, evaluation raises `DomainError` (or `NurbsError::ParameterOutOfDomain` in Rust).

- **Clamped (open) knot vector:** The first and last knots each have multiplicity $p + 1$ ($u_0 = \dots = u_p$ and $u_n = \dots = u_{n+p}$). The curve interpolates its first and last control points exactly: $C(u_p) = P_0$ and $C(u_n) = P_{n-1}$. Use `generate_uniform_knots(degree, num_ctrlpts)` to build a clamped `[0, 1]` knot vector.
- **Unclamped / periodic knot vector:** Boundary knots have multiplicity $< p + 1$. Use `generate_periodic_knots(degree, num_ctrlpts)` for periodic spline bases, or call `curve.clamp()` / `curve.unclamp()` to convert.
- **Interior knot multiplicity & continuity:** An interior knot with multiplicity $s$ reduces continuity to $C^{p-s}$:
  - $s = 1$: maximal smoothness $C^{p-1}$
  - $s = p$: **$C^0$ kink** (position continuous, tangent jumps — use `side="left"` / `side="right"` in `eval_ders` / `eval_ders_batch`)
  - $s = p + 1$: **$C^{-1}$ jump discontinuity** (position itself jumps across the knot)

Tensor-product surfaces (`NurbsSurface`) apply the exact same rules independently along $u$ and $v$, with control net shape `(num_ctrlpts_u, num_ctrlpts_v, dim)`.

### Homogeneous Coordinates & Rational Weights

A rational NURBS curve with control points $P_i \in \mathbb{R}^d$ and strictly positive weights $w_i > 0$ is evaluated in $(d+1)$-dimensional homogeneous space:

$$
C^w(u) = \sum_{i=0}^{n-1} N_{i,p}(u) \begin{bmatrix} w_i P_i \\ w_i \end{bmatrix} = \begin{bmatrix} A(u) \\ w(u) \end{bmatrix}, \qquad C(u) = \frac{A(u)}{w(u)}
$$

Key properties to keep in mind:

- **Non-rational fast path (`weights=None`):** Equivalent to all weights equal to $1$, but skips perspective division and rational derivative quotient rules.
- **Strictly positive finite weights:** Every weight must satisfy $0 < w_i < \infty$. Zero or negative weights raise `NurbsError` (`NonPositiveWeight`). In gradient-based optimization, always parameterize weights through a smooth positive map such as `softplus(raw_w) + eps` or `exp(log_w)`.
- **Scale invariance:** Multiplying all weights by any constant $\alpha > 0$ leaves the geometry $C(u)$ and all its derivatives unchanged. `rtgeomdl` normalizes active span weights internally so extreme weight scales (`1e-300..1e300`) remain overflow- and underflow-safe.

---

## 2. Memory, Dtype & Zero-Copy Python Contracts

`rtgeomdl` is built for zero-copy FFI between Python/NumPy and Rust (`PyO3` + `rust-numpy`):

| Contract | Rule | Why / What to Do |
| :--- | :--- | :--- |
| **Input dtype & layout** | All NumPy inputs to core APIs must be **C-contiguous `np.float64`** (`dtype=np.float64`, `flags.c_contiguous == True`). | Rust borrows input arrays directly as `&[f64]` slices with zero copies. Non-contiguous views (such as `pts[:, ::2]`, transposes, or Fortran-order arrays) are rejected explicitly with `ValueError`. Wrap slices with `np.ascontiguousarray(arr, dtype=np.float64)`. |
| **Preallocated `out=` buffers** | `NurbsCurve.eval_batch`, `NurbsCurve.eval_ders_batch`, `NurbsSurface.eval_batch`, and `NurbsSurface.eval_grid` accept an optional `out=` array. | Must be writeable, C-contiguous `np.float64`, and match the exact output shape; eliminates per-call allocations in real-time loops. |
| **Read-only result buffers** | Result objects such as `ProjectionResult.point`, `BatchProjection.*`, `BatchSurfaceProjection.*`, `TriangleMesh.*`, and VJP result arrays expose `flags.writeable == False` where frozen. | Prevents accidental in-place mutation of Rust-owned or cached result views. Copy explicitly with `.copy()` if you need to mutate them. |
| **Immutability & caching** | `NurbsCurve` and `NurbsSurface` are immutable value objects; manipulation methods (`insert_knot`, `elevate_degree`, `reverse`, etc.) return new instances. | Enables thread-safe lazy `OnceLock` caching of span-local Bernstein `PreparedCurve` tables and safe sharing across threads. |
| **Free-threaded Python (`3.14t`)** | `rtgeomdl._core` declares `#[pymodule(gil_used = false)]` and releases the GIL (`py.detach`) during heavy kernels. | Runs concurrently across Python threads without re-enabling the GIL, verified in CI on CPython `3.14t`. |
| **Pickling & copying** | Both `NurbsCurve` and `NurbsSurface` support `pickle` (all protocols), `copy.copy`, and `copy.deepcopy`. | Safe for multiprocessing workers, checkpointing, and caching. |

### Zero-Copy `out=` Buffer Example

```python
import numpy as np
import rtgeomdl as rg

ctrlpts = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, -1.0], [3.0, 0.0]], dtype=np.float64)
curve = rg.NurbsCurve(3, ctrlpts, rg.generate_uniform_knots(3, len(ctrlpts)))

u = np.linspace(0.0, 1.0, 4096, dtype=np.float64)
buf = np.empty((len(u), 2), dtype=np.float64)

# Writes directly into `buf` and returns `buf` with zero heap allocation
out = curve.eval_batch(u, out=buf)
assert out is buf
```

---

## 3. Scale-Invariant Default Tolerances (`v0.3.0`)

Real CAD and scientific models span nanometers (`1e-9`) to kilometers (`1e6`). Starting in `v0.3.0`, geometric tolerance parameters across curves, surfaces, projection, and surface construction default to `None` rather than a hard-coded absolute number:

- `NurbsCurve`: `arc_length(..., tol=None)`, `param_at_length(..., tol=None)`, `arc_length_params(..., tol=None)`, `resample_arc_length(..., tol=None)`, `remove_knot(..., tol=None)`, `degree_reduce(tol=None)`, `project_point(..., point_tol=None)`, `project_points_batch(..., point_tol=None)`
- `NurbsSurface`: `project_point(..., point_tol=None)`, `project_points_batch(..., point_tol=None)`, `remove_knot_u(..., tol=None)`, `remove_knot_v(..., tol=None)`, `degree_reduce_u(tol=None)`, `degree_reduce_v(tol=None)`
- Surface construction: `make_coons_surface(..., corner_tol=None)`, `make_gordon_surface(..., tol=None)`

When `None` is passed, `rtgeomdl` derives a scale-relative tolerance automatically from the geometry's convex-hull AABB scale. Pass an explicit float only when you need a domain-specific absolute tolerance.

!!! warning "Positional argument order on `arc_length`"
    `NurbsCurve.arc_length` has signature `arc_length(u0=None, u1=None, tol=None)`. Always pass tolerance as a keyword argument (`curve.arc_length(tol=1e-10)`), or omit it (`curve.arc_length()`) to use the scale-relative default. Passing `curve.arc_length(1e-10)` sets `u0=1e-10` instead of `tol`.

---

## 4. Exception Hierarchy & Error Handling

In Python, every `rtgeomdl` domain exception inherits from `rtgeomdl.NurbsError`, which in turn inherits from Python's built-in `ValueError`. Existing `except ValueError:` blocks continue to work, while callers that want fine-grained recovery can catch specific subclasses:

```mermaid
flowchart TD
    VE["ValueError (Python built-in)"]
    NE["NurbsError"]
    DE["DomainError"]
    SE["SingularSystemError"]
    CE["ConvergenceError"]
    UR["UnsupportedRationalError"]

    VE --> NE
    NE --> DE
    NE --> SE
    NE --> CE
    NE --> UR
```

| Python Exception | Mapped Rust `NurbsError` Variants | Common Causes & Recovery |
| :--- | :--- | :--- |
| `DomainError` | `ParameterOutOfDomain`, `DegenerateDomain`, `InvalidRange` | Parameter $u \notin [u_p, u_n]$ or invalid arc-length target. Clamp parameters to `curve.domain` or check `curve.arc_length()`. |
| `SingularSystemError` | `SingularSystem`, `SchoenbergWhitney` | Duplicate/collinear data points or knots violating the Schoenberg–Whitney condition. Deduplicate points with `deduplicate_consecutive_points`, use `average_knots`, or add `smoothing_lambda > 0`. |
| `ConvergenceError` | `ConvergenceFailure` | `degree_reduce` or iterative solver could not meet the requested tolerance within `max_iter`. Relax `tol` / increase `max_iter` or elevate knot count. |
| `UnsupportedRationalError` | `UnsupportedRational` | Operations defined only for polynomial B-splines (such as `derivative_curve(order)` or `to_scipy_bspline` on a rational NURBS). Use `eval_ders` / `eval_ders_batch` for exact rational derivatives instead. |
| `NurbsError` *(base)* | All remaining `NurbsError` variants (`InvalidDegree`, `InvalidKnotVectorLength`, `NonPositiveWeight`, `NonFiniteValue`, `DuplicatePoints`, `UnclampedKnots`, etc.) | Structural or numerical validation failure on inputs. Inspect the error message for exact index and bounds. |

```python
import numpy as np
import rtgeomdl as rg

ctrlpts = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]], dtype=np.float64)
curve = rg.NurbsCurve(2, ctrlpts, rg.generate_uniform_knots(2, len(ctrlpts)))

try:
    curve.eval(1.5)
except rg.DomainError as exc:
    lo, hi = curve.domain
    pt = curve.eval(min(max(1.5, lo), hi))
```

In Rust (`rtgeomdl-core`), `NurbsError` is marked `#[non_exhaustive]` and implements `std::error::Error`, `Display`, `Clone`, and `PartialEq`.
