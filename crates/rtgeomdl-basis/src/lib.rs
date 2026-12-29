#![forbid(unsafe_code)]

//! Scalar B-spline knot vectors, basis functions, derivatives and sparse matrices.
//!
//! Enable `exact-recovery` for exact arithmetic when interval bounds cannot
//! certify an overflowing derivative. Otherwise these cases return
//! [`BasisError::InvalidRange`] with reason `exact-recovery required`.
//! Discard partial output buffers on error. Workspaces remain reusable.

pub mod basis;
mod error;
pub mod knot;

pub use basis::{
    all_basis_funs, all_basis_funs_into, basis_funs, basis_funs_into, basis_matrix_csr,
    ders_basis_funs, ders_basis_funs_into, ders_one_basis_fun, find_span, find_span_mult,
    find_span_side, hodograph_matrix_csr, one_basis_fun, BasisWorkspace, CsrMatrix, Side,
    MAX_DERIV_ORDER,
};
pub use error::BasisError;
pub use knot::{
    approx_knots, average_knots, average_knots_with_end_ders, generate_periodic, generate_uniform,
    greville_abscissae, is_clamped, is_periodic_knots, merge_close_knots, multiplicity, normalize,
    unique_knots_and_mults, validate_knot_vector,
};
