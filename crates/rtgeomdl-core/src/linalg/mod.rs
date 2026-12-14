mod banded;
mod bspline_systems;
mod dense_faer;
#[cfg(test)]
mod tests;

pub use banded::{
    solve_cyclic_banded, solve_tridiagonal, BandedCholesky, BandedLu, BandedMatrix, BandedPivLu,
    SymBandedMatrix,
};
pub use bspline_systems::{
    check_schoenberg_whitney, collocation_banded, fairness_matrix_banded, normal_equations_banded,
};
pub use dense_faer::{
    solve_dense_llt, solve_dense_lu, solve_dense_qr_lstsq, svd_dense, symmetric_eigen_dense,
};

const PIVOT_TOL: f64 = 1e-14;
const RCOND_TOL: f64 = 1e-14;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinalgPar {
    Seq,
    Threads(usize),
}

#[derive(Debug, Clone, PartialEq)]
pub struct SvdFactors {
    pub u: Vec<f64>,
    pub s: Vec<f64>,
    pub v: Vec<f64>,
    pub m: usize,
    pub n: usize,
    pub k: usize,
}
