# Core Concepts & Contracts

This page defines the mathematical conventions, NumPy memory/dtype rules, tolerance defaults, and exception hierarchy enforced by `rtgeomdl`.

---

## 1. Mathematical Representation

### Knot Vectors, Domain, and Continuity

A NURBS curve of degree $p \ge 1$ with $n$ control points requires a non-decreasing knot vector $U = [u_0, u_1, \dots, u_{m-1}]$ of length:

$$
m = n + p + 1
$$

The active parameter domain is $[u_p, u_n]$. Evaluating outside $[u_p, u_n]$ raises `DomainError` (`NurbsError::ParameterOutOfDomain` in Rust).

- **Clamped knot vector:** First and last knots each have multiplicity $p + 1$ ($u_0 = \dots = u_p$ and $u_n = \dots = u_{n+p}$). Endpoint evaluation is exact: $C(u_p) = P_0$ and $C(u_n) = P_{n-1}$. Generate clamped `[0, 1]` knots with `generate_uniform_knots(degree, num_ctrlpts)`.
- **Unclamped / periodic knot vector:** Boundary knots have multiplicity $< p + 1$. Generate periodic knots with `generate_periodic_knots(degree, num_ctrlpts)`, or convert with `curve.clamp()` and `curve.unclamp()`.
- **Interior knot multiplicity $s$:** Reduces continuity at the knot to $C^{p-s}$:
  - $s = 1$: $C^{p-1}$ continuity
  - $s = p$: $C^0$ kink (position continuous, derivative jumps; select branch via `side="left"` or `side="right"` in `eval_ders` / `eval_ders_batch`)
  - $s = p + 1$: $C^{-1}$ jump discontinuity (position jumps)

Tensor-product surfaces (`NurbsSurface`) apply these rules independently along $u$ and $v$, with control net shape `(num_ctrlpts_u, num_ctrlpts_v, dim)`.

### Homogeneous Coordinates and Rational Weights

A rational NURBS curve with control points $P_i \in \mathbb{R}^d$ and weights $w_i > 0$ is evaluated in $(d + 1)$-dimensional homogeneous space:

$$
C^w(u) = \sum_{i=0}^{n-1} N_{i,p}(u) \begin{bmatrix} w_i P_i \\ w_i \end{bmatrix} = \begin{bmatrix} A(u) \\ w(u) \end{bmatrix}, \qquad C(u) = \frac{A(u)}{w(u)}
$$

- **Non-rational path (`weights=None`):** Equivalent to all weights equal to `1.0`, skipping perspective division and rational derivative quotient rules.
- **Weight positivity:** Every weight must satisfy $0 < w_i < \infty$. Non-positive or non-finite weights raise `NurbsError` (`NonPositiveWeight` / `NonFiniteValue`). In gradient optimization, enforce positivity by parameterization (e.g., `F.softplus(raw_w) + 1e-4`).
- **Scale invariance:** Multiplying all weights by any constant $\alpha > 0$ leaves $C(u)$ and all derivatives unchanged. `rtgeomdl` normalizes active span weights internally so weight scales from `1e-300` to `1e300` do not overflow or underflow.

---

## 2. Memory, Dtype, and Zero-Copy FFI Rules

`rtgeomdl` borrows NumPy buffers directly in Rust via `PyO3` and `rust-numpy`.

| Rule | Contract | Action Required |
| :--- | :--- | :--- |
| **Input dtype & layout** | All NumPy arrays passed to core APIs must be C-contiguous `np.float64` (`dtype == np.float64` and `flags.c_contiguous is True`). | Strided views (`pts[:, ::2]`), transposes (`.T`), Fortran-order arrays, and `float32`/`int64` arrays raise `ValueError`. Convert with `np.ascontiguousarray(arr, dtype=np.float64)`. |
| **Preallocated `out=` buffers** | `NurbsCurve.eval_batch`, `NurbsCurve.eval_ders_batch`, `NurbsSurface.eval_batch`, and `NurbsSurface.eval_grid` accept `out=`. | `out` must be writeable, C-contiguous `np.float64`, and match the exact output shape. |
| **Read-only result arrays** | Array attributes on `ProjectionResult`, `BatchProjection`, `BatchSurfaceProjection`, `TriangleMesh`, and VJP result objects have `flags.writeable == False`. | Call `.copy()` before in-place mutation. |
| **Immutability** | `NurbsCurve` and `NurbsSurface` are immutable. Methods such as `insert_knot`, `elevate_degree`, and `reverse` return new instances. | Safe to share across threads; enables lazy `OnceLock` caching of span-local Bernstein `PreparedCurve` tables. |
| **Thread safety & Python target** | `rtgeomdl._core` declares `#[pymodule(gil_used = false)]` and releases the GIL (`py.detach`) during kernel execution. The `cp310-abi3` wheels target standard CPython 3.10–3.13 on Linux (including WSL2) and macOS. | Releasing the GIL during a call does not imply support for free-threaded Python. |
| **Serialization** | `NurbsCurve` and `NurbsSurface` implement `pickle` (all protocols), `copy.copy`, and `copy.deepcopy`. | Safe for multiprocessing workers and caching. |

### Preallocated `out=` Buffer Example

```python
import numpy as np
import rtgeomdl as rg

ctrlpts = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, -1.0], [3.0, 0.0]], dtype=np.float64)
curve = rg.NurbsCurve(3, ctrlpts, rg.generate_uniform_knots(3, len(ctrlpts)))

u = np.linspace(0.0, 1.0, 4096, dtype=np.float64)
buf = np.empty((len(u), 2), dtype=np.float64)

out = curve.eval_batch(u, out=buf)
assert out is buf
```

---

## 3. Scale-Relative Tolerance Defaults

Geometric tolerance parameters default to `None` and compute a scale-relative tolerance from the geometry's convex-hull AABB:

- `NurbsCurve`: `arc_length(..., tol=None)`, `param_at_length(..., tol=None)`, `arc_length_params(..., tol=None)`, `resample_arc_length(..., tol=None)`, `remove_knot(..., tol=None)`, `degree_reduce(tol=None)`, `project_point(..., point_tol=None)`, `project_points_batch(..., point_tol=None)`
- `NurbsSurface`: `project_point(..., point_tol=None)`, `project_points_batch(..., point_tol=None)`, `remove_knot_u(..., tol=None)`, `remove_knot_v(..., tol=None)`, `degree_reduce_u(tol=None)`, `degree_reduce_v(tol=None)`
- Surface construction: `make_coons_surface(..., corner_tol=None)`, `make_gordon_surface(..., tol=None)`

Pass an explicit float only when a fixed absolute tolerance is required.

!!! warning "`NurbsCurve.arc_length` parameter order"
    Signature: `arc_length(u0=None, u1=None, tol=None)`. Pass `tol` as a keyword argument (`curve.arc_length(tol=1e-10)`). Passing `curve.arc_length(1e-10)` sets `u0 = 1e-10`, not `tol`.

---

## 4. Exception Hierarchy

Every `rtgeomdl` exception inherits from `rtgeomdl.NurbsError`, which subclasses Python's `ValueError`.

```mermaid
flowchart TD
    VE["ValueError"]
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

| Python Exception | Rust `NurbsError` Variants | Trigger Condition & Recovery |
| :--- | :--- | :--- |
| `DomainError` | `ParameterOutOfDomain`, `DegenerateDomain`, `InvalidRange` | Parameter $u \notin [u_p, u_n]$ or arc-length target outside `[0, L]`. Clamp to `curve.domain`. |
| `SingularSystemError` | `SingularSystem`, `SchoenbergWhitney` | Duplicate/collinear points or knots violating the Schoenberg–Whitney condition. Call `deduplicate_consecutive_points`, use `average_knots`, or set `smoothing_lambda > 0`. |
| `ConvergenceError` | `ConvergenceFailure` | Iterative solver or `degree_reduce` did not reach tolerance within `max_iter`. Relax `tol` or increase `max_iter`. |
| `UnsupportedRationalError` | `UnsupportedRational` | Polynomial-only operation called on a rational NURBS (`derivative_curve`, `to_scipy_bspline`, `to_scipy_ndbspline`). Use `eval_ders` or `eval_ders_batch` instead. |
| `NurbsError` | `InvalidDegree`, `InvalidKnotVectorLength`, `NonPositiveWeight`, `NonFiniteValue`, `DuplicatePoints`, `UnclampedKnots`, etc. | Structural or numeric validation failure on inputs. |

```python
import numpy as np
import rtgeomdl as rg

ctrlpts = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]], dtype=np.float64)
curve = rg.NurbsCurve(2, ctrlpts, rg.generate_uniform_knots(2, len(ctrlpts)))

try:
    curve.eval(1.5)
except rg.DomainError:
    lo, hi = curve.domain
    pt = curve.eval(min(max(1.5, lo), hi))
```

In Rust (`rtgeomdl-core`), `NurbsError` is `#[non_exhaustive]` and implements `std::error::Error`, `Display`, `Clone`, and `PartialEq`.
