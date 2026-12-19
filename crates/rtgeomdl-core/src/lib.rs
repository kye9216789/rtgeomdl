#![forbid(unsafe_code)]

pub mod basis;
pub mod bezier;
pub mod conics;
pub mod curve;
pub mod curve_ops;
pub mod error;
pub mod exchange;
pub mod fitting;
pub mod homog;
pub mod knot;
pub mod linalg;
pub mod modify;
pub(crate) mod parallel;
pub mod param;
pub mod quad;
pub mod query;
pub mod roots;
pub(crate) mod simd;
pub mod surface;
pub mod surface_construct;
pub mod surface_ops;

pub use basis::{
    all_basis_funs, all_basis_funs_into, basis_funs, basis_funs_into, ders_basis_funs,
    ders_basis_funs_into, ders_one_basis_fun, find_span, find_span_from_hint, find_span_mult,
    find_span_side, find_span_unchecked, one_basis_fun, Side,
};
pub use bezier::{
    all_bernstein, all_bernstein_into, bernstein, bezier_to_power_matrix, binomial, de_casteljau1,
    de_casteljau1_into, de_casteljau2, horner1, horner1_into, horner2, point_on_bezier_curve,
    point_on_bezier_curve_into, power_to_bezier_matrix,
};
pub use conics::{
    classify_conic_bezier, classify_implicit_conic, conic_shape_factor, eval_implicit_conic,
    implicit_to_rational_conic, make_higher_order_circle, make_nurbs_circle, make_one_conic_arc,
    make_open_conic, rational_conic_to_implicit, ConicBezierArc, ConicType,
};
pub use curve::{NurbsCurve, PreparedCurve};
pub use curve_ops::{make_compatible, BezierSegment, ChunkMetric, RemovalPlan};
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
    interpolate_curve_hermite, interpolate_multi,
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
    approximate_surface, compute_surface_eval_errors, interpolate_surface,
    interpolate_surface_with_params, local_interpolate_surface, SurfaceFitResult,
};
pub use fitting::{compute_eval_errors, normalize_data, FitOptions, FitResult, NormalizedData};
pub use homog::{
    lift_strided, project_strided, rat_deriv_quotient_1d, rat_deriv_quotient_2d, HomogCurve,
};
pub use knot::{
    approx_knots, average_knots, average_knots_with_end_ders, generate_periodic, generate_uniform,
    greville_abscissae, is_clamped, is_periodic_knots, merge_close_knots, multiplicity, normalize,
    unique_knots_and_mults,
};
pub use linalg::{
    check_schoenberg_whitney, collocation_banded, fairness_matrix_banded, normal_equations_banded,
    solve_cyclic_banded, solve_dense_llt, solve_dense_lu, solve_dense_qr_lstsq, solve_tridiagonal,
    svd_dense, symmetric_eigen_dense, BandedCholesky, BandedLu, BandedMatrix, BandedPivLu,
    LinalgPar, SvdFactors, SymBandedMatrix,
};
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
pub use quad::{adaptive_gauss_kronrod, gauss_kronrod_15_pair, gauss_legendre, QuadResult};
pub use query::{
    hull_aabb, project_point, project_points_batch, Aabb, BatchProjection, ProjectionOptions,
    ProjectionResult,
};
pub use roots::{
    safeguarded_newton_1d, safeguarded_newton_2d, solve_2x2_closed_form, RootResult1D, RootResult2D,
};
pub use surface::{
    BatchSurfaceProjection, NurbsSurface, SurfaceCurvature, SurfaceProjectionOptions,
    SurfaceProjectionResult, SurfaceTangentInversion,
};
pub use surface_construct::{
    loft_curves, make_bilinear_surface, make_coons_surface, make_extruded_surface,
    make_gordon_surface, make_revolved_surface, make_ruled_surface, make_spherical_triangle,
    make_sweep_surface_interp, make_sweep_surface_noninterp, make_sweep_surface_translational,
    make_swung_surface, scale_surface_nonuniform, CoonsSurfaceResult, SweepFrameMode,
};
