mod banded;
#[cfg(feature = "diff")]
mod banded_qr;
#[cfg(feature = "diff")]
pub(crate) use banded_qr::BandedQr;
#[cfg(feature = "diff")]
pub(crate) use bspline_systems::fairness_sqrt_bands;
mod bspline_systems;
mod dense_faer;
mod sparse_faer;
#[cfg(test)]
mod tests;

pub use banded::{
    solve_cyclic_banded, solve_tridiagonal, BandedCholesky, BandedLu, BandedMatrix, BandedPivLu,
    SymBandedMatrix,
};
pub use bspline_systems::{
    check_schoenberg_whitney, collocation_banded, fairness_matrix_banded, normal_equations_banded,
};
pub(crate) use bspline_systems::{
    fairness_sqrt_rows, surface_fairness_energy_and_grad, surface_fairness_lower_triplets,
    relative_gap, SmoothRun, SpanTransform,
};
pub(crate) use dense_faer::{
    solve_dense_constrained_qr, solve_dense_minimum_norm, svd_dense, DenseQrNormal,
};
#[cfg(feature = "diff")]
pub(crate) use dense_faer::ThinQrPlan;
pub use dense_faer::{solve_dense_llt, solve_dense_lu, solve_dense_qr_lstsq, symmetric_eigen_dense};
pub(crate) use sparse_faer::{solve_sparse_spd_multi_rhs, SparseSymbolicPlan};

const PIVOT_TOL: f64 = 1e-14;
const RCOND_TOL: f64 = 1e-14;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinalgPar {
    Seq,
    #[cfg(all(test, feature = "parallel"))]
    Threads(usize),
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SvdFactors {
    pub u: Vec<f64>,
    pub s: Vec<f64>,
    pub v: Vec<f64>,
    pub m: usize,
    pub n: usize,
    pub k: usize,
}
