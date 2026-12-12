//! Pure Rust real-time NURBS evaluation and rational fitting engine.
//!
//! Inspired by `geomdl`. This is an independent Rust reimplementation following
//! *The NURBS Book* (Piegl & Tiller) and is not affiliated with or endorsed by
//! the original `geomdl` authors.

#![forbid(unsafe_code)]

pub mod basis;
pub mod bezier;
pub mod curve;
pub mod error;
pub mod homog;
pub mod knot;
pub mod param;
pub mod quad;
pub mod roots;

pub use basis::{
    all_basis_funs, all_basis_funs_into, basis_funs, basis_funs_into, ders_basis_funs,
    ders_basis_funs_into, ders_one_basis_fun, find_span, find_span_from_hint, find_span_mult,
    find_span_side, find_span_unchecked, one_basis_fun, Side,
};
pub use bezier::{
    all_bernstein, all_bernstein_into, bernstein, binomial, de_casteljau1, de_casteljau1_into,
    de_casteljau2, horner1, horner1_into, horner2, point_on_bezier_curve,
    point_on_bezier_curve_into,
};
pub use curve::NurbsCurve;
pub use error::NurbsError;
pub use homog::{
    lift_strided, project_strided, rat_deriv_quotient_1d, rat_deriv_quotient_2d, HomogCurve,
};
pub use knot::{
    approx_knots, average_knots, average_knots_with_end_ders, generate_periodic, generate_uniform,
    greville_abscissae, is_clamped, merge_close_knots, multiplicity, normalize,
    unique_knots_and_mults,
};
pub use param::{
    deduplicate_consecutive_points, parameterize_closed_points, parameterize_grid,
    parameterize_points, ParamMethod,
};
pub use quad::{adaptive_gauss_kronrod, gauss_kronrod_15_pair, gauss_legendre, QuadResult};
pub use roots::{
    safeguarded_newton_1d, safeguarded_newton_2d, solve_2x2_closed_form, RootResult1D,
    RootResult2D,
};
