//! Pure-Rust NURBS curve and tensor-product surface math kernel.
//!
//! `rtgeomdl-core` enforces `#![forbid(unsafe_code)]`, has zero external
//! BLAS/LAPACK dependencies, and exposes a flat curated API at the crate root
//! organized around four core verbs:
//!
//! 1. **Evaluate** — [`NurbsCurve`], [`NurbsSurface`], [`PreparedCurve`],
//!    arbitrary-order rational derivatives, curvature, arc-length integration,
//!    sparse CSR basis matrices ([`basis_matrix_csr`], [`CsrMatrix`]), and
//!    untrimmed surface tessellation ([`TriangleMesh`]).
//! 2. **Project** — Convex-hull [`Aabb`] pruning + safeguarded Newton point
//!    projection ([`project_point`], [`project_points_batch`],
//!    [`NurbsSurface::project_point`]).
//! 3. **Fit** — Global/local B-spline interpolation and approximation
//!    ([`interpolate_curve`], [`approximate_curve`], [`interpolate_surface`],
//!    [`approximate_surface`]) plus joint nonlinear rational NURBS fitting
//!    ([`fit_rational_curve`], [`fit_conic_arc`]).
//! 4. **Differentiate** — Analytic reverse-mode (VJP) and forward-mode (JVP)
//!    sensitivities for evaluation and derivatives ([`curve_eval_vjp`],
//!    [`curve_eval_ders_vjp`], [`surface_eval_grid_vjp`]), Envelope-theorem and
//!    4-state KKT-IFT projection gradients ([`project_curve_distance_vjp`],
//!    [`project_curve_vjp`], [`project_surface_vjp`]), and pre-factorized
//!    differentiable linear LSQ plans ([`CurveLsqDiffPlan`],
//!    [`SurfaceLsqDiffPlan`]).
//!
//! ## Cargo Features
//!
//! - `parallel` *(enabled by default)*: Enables Rayon multi-threading and
//!   `faer/rayon`. Disable with `--no-default-features` for single-threaded,
//!   `wasm32`, or embedded targets.
//!
//! ## Quickstart
//!
//! ```rust
//! use std::f64::consts::FRAC_1_SQRT_2;
//! use rtgeomdl_core::{curve_eval_vjp, NurbsCurve, NurbsError};
//!
//! fn main() -> Result<(), NurbsError> {
//!     let curve = NurbsCurve::from_points(
//!         2,
//!         &[[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
//!         vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
//!         Some(vec![1.0, FRAC_1_SQRT_2, 1.0]),
//!     )?;
//!
//!     let mid = curve.eval(0.5)?;
//!     let radius = (mid[0] * mid[0] + mid[1] * mid[1]).sqrt();
//!     assert!((radius - 1.0).abs() < 1e-12);
//!
//!     let vjp = curve_eval_vjp(&curve, &[0.5], &[1.0, 0.0])?;
//!     assert_eq!(vjp.grad_ctrlpts.len(), 6);
//!     assert!(vjp.grad_weights.is_some());
//!     Ok(())
//! }
//! ```

#![forbid(unsafe_code)]

pub(crate) mod basis;
pub(crate) mod bezier;
pub(crate) mod conics;
pub(crate) mod curve;
pub(crate) mod curve_ops;
pub(crate) mod diff;
pub(crate) mod error;
pub(crate) mod exchange;
pub(crate) mod fitting;
pub(crate) mod homog;
pub(crate) mod knot;
pub(crate) mod linalg;
pub(crate) mod modify;
pub(crate) mod parallel;
pub(crate) mod param;
pub(crate) mod quad;
pub(crate) mod query;
pub(crate) mod roots;
pub(crate) mod simd;
pub(crate) mod surface;
pub(crate) mod surface_construct;
pub(crate) mod surface_ops;

pub use basis::{
    all_basis_funs, basis_funs, basis_matrix_csr, ders_basis_funs, ders_one_basis_fun, find_span,
    find_span_mult, find_span_side, one_basis_fun, CsrMatrix, Side,
};
pub use bezier::{
    all_bernstein, bernstein, bezier_to_power_matrix, binomial, de_casteljau1, de_casteljau2,
    horner1, horner2, point_on_bezier_curve, power_to_bezier_matrix,
};
pub use conics::{
    classify_conic_bezier, classify_implicit_conic, conic_shape_factor, eval_implicit_conic,
    implicit_to_rational_conic, make_higher_order_circle, make_nurbs_circle, make_one_conic_arc,
    make_open_conic, rational_conic_to_implicit, ConicBezierArc, ConicType,
};
pub use curve::{NurbsCurve, PreparedCurve};
pub use curve_ops::make_compatible;
pub use diff::{
    curve_eval_ders_jvp, curve_eval_ders_vjp, curve_eval_jvp, curve_eval_vjp,
    project_curve_distance_vjp, project_curve_vjp, project_surface_distance_vjp,
    project_surface_vjp, surface_eval_ders1_vjp, surface_eval_grid_vjp, surface_eval_jvp,
    surface_eval_vjp, CurveEvalVjp, CurveLsqDiffPlan, CurveProjectVjp, ProjectDistanceVjp,
    SurfaceEvalVjp, SurfaceLsqDiffPlan, SurfaceProjectVjp,
};
pub use error::NurbsError;
pub use exchange::{
    bspline_to_piecewise_power, canonicalize_curve_for_exchange, canonicalize_surface_for_exchange,
    piecewise_power_to_bspline, PowerBasisSegment,
};
pub use fitting::approximate::{
    approximate_curve, approximate_curve_constrained, approximate_curve_to_tolerance,
    CurveConstraint,
};
pub use fitting::interpolate::{
    interpolate_cubic_with_tangents, interpolate_curve, interpolate_curve_end_derivs,
    interpolate_curve_hermite,
};
pub use fitting::local::{
    approx_local_cubic, approx_local_rat_quadratic, estimate_tangents, interp_local_cubic,
    interp_local_parabolic, interp_local_rat_quadratic, TangentMethod,
};
pub use fitting::rational::{
    fit_conic_arc, fit_rational_curve, fit_rational_fixed_weights, rational_curve_jacobians,
    ConicFitResult, RationalFitOptions, RationalFitStrategy, ReparamMode,
};
pub use fitting::reduce::{
    knot_removal_error_bound, remove_knots_bounded, remove_knots_bounded_with_errors,
};
pub use fitting::surface::{
    approximate_surface, interpolate_surface, interpolate_surface_with_params,
    local_interpolate_surface, SurfaceFitResult,
};
pub use fitting::{FitOptions, FitResult};
pub use knot::{
    approx_knots, average_knots, average_knots_with_end_ders, generate_periodic, generate_uniform,
    greville_abscissae, is_clamped, is_periodic_knots, merge_close_knots, multiplicity, normalize,
    unique_knots_and_mults,
};
pub use linalg::solve_tridiagonal;
pub use modify::{
    bend_curve, bend_surface, constrained_modify, constrained_modify_surface,
    flatten_curve_to_plane, flatten_surface_to_plane, modify_surface_weight, modify_two_weights,
    modify_weight, reposition_point, reposition_surface_point, warp_curve, warp_surface,
    SurfaceConstraint,
};
pub use param::{
    deduplicate_consecutive_points, parameterize_closed_points, parameterize_grid,
    parameterize_points, ParamMethod,
};
pub use query::{
    hull_aabb, project_point, project_points_batch, Aabb, BatchProjection, ProjectionOptions,
    ProjectionResult,
};
pub use surface::{
    BatchSurfaceProjection, NurbsSurface, SurfaceCurvature, SurfaceProjectionOptions,
    SurfaceProjectionResult, SurfaceTangentInversion, TriangleMesh,
};
pub use surface_construct::{
    loft_curves, make_bilinear_surface, make_coons_surface, make_extruded_surface,
    make_gordon_surface, make_revolved_surface, make_ruled_surface, make_spherical_triangle,
    make_sweep_surface_interp, make_sweep_surface_noninterp, make_sweep_surface_translational,
    make_swung_surface, scale_surface_nonuniform, CoonsSurfaceResult, SweepFrameMode,
};
