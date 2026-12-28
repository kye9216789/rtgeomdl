#![forbid(unsafe_code)]

pub(crate) mod basis;
pub(crate) mod bezier;
pub(crate) mod conics;
pub(crate) mod curve;
pub(crate) mod curve_ops;
#[cfg(feature = "diff")]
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
    find_span_mult, find_span_side, hodograph_matrix_csr, one_basis_fun, BasisWorkspace, CsrMatrix,
    Side,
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
pub use curve::{
    eval_ders_curves_batch, eval_ders_curves_batch_into, eval_ders_curves_batch_side,
    DerivWorkspace, EvalWorkspace, NurbsCurve, PreparedCurve,
};
pub use curve_ops::make_compatible;
#[cfg(feature = "diff")]
#[doc(hidden)]
pub use diff::{project_curve_distance_vjp_saved, project_curve_vjp_saved};
#[cfg(feature = "diff")]
pub use diff::{
    curve_eval_ders_jvp, curve_eval_ders_vjp, curve_eval_ders_vjp_batch, curve_eval_jvp,
    curve_eval_vjp, curve_eval_vjp_batch, project_curve_distance_vjp, project_curve_vjp,
    project_surface_distance_vjp, project_surface_vjp, surface_eval_ders1_vjp,
    surface_eval_grid_vjp, surface_eval_grid_vjp_batch, surface_eval_jvp, surface_eval_vjp,
    surface_eval_vjp_batch, CurveEvalVjp, CurveLsqDiffPlan, CurveProjectVjp, ProjectDistanceVjp,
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
    approximate_surface, fit_rational_surface, fit_scattered_surface, interpolate_surface,
    interpolate_surface_with_params, local_interpolate_surface, RationalSurfaceFitOptions,
    ScatteredReparamMode,
    ScatteredSurfaceFitOptions, ScatteredSurfaceFitResult, SurfaceFitResult, SurfaceInitMode,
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
    eval_surfaces_batch, eval_surfaces_grid_batch, BatchSurfaceProjection, NurbsSurface,
    SurfaceCurvature, SurfaceProjectionOptions, SurfaceProjectionResult, SurfaceTangentInversion,
    TriangleMesh,
};
pub use surface_construct::{
    loft_curves, make_bilinear_surface, make_coons_surface, make_extruded_surface,
    make_gordon_surface, make_revolved_surface, make_ruled_surface, make_spherical_triangle,
    make_sweep_surface_interp, make_sweep_surface_noninterp, make_sweep_surface_translational,
    make_swung_surface, scale_surface_nonuniform, CoonsSurfaceResult, SweepFrameMode,
};
