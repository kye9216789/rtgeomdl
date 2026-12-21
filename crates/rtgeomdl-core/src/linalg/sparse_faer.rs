use super::dense_faer::to_faer_par;
use super::LinalgPar;
use crate::error::NurbsError;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::LltRegularization;
use faer::sparse::linalg::cholesky::{
    factorize_symbolic_cholesky, CholeskySymbolicParams, LltRef, SymbolicCholesky,
    SymmetricOrdering,
};
use faer::sparse::{SparseColMat, Triplet};
use faer::{Conj, Mat, Side, Spec};

fn build_lower_sparse(
    n: usize,
    lower_triplets: &[(usize, usize, f64)],
) -> Result<SparseColMat<usize, f64>, NurbsError> {
    let mut triplets = Vec::with_capacity(lower_triplets.len());
    for (idx, &(r, c, v)) in lower_triplets.iter().enumerate() {
        if r >= n || c >= n || r < c {
            return Err(NurbsError::InvalidRange {
                reason: "sparse lower-triangular triplet index out of bounds or upper-triangular",
            });
        }
        if !v.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "sparse_spd_matrix",
                index: idx,
                value: v,
            });
        }
        if v != 0.0 || r == c {
            triplets.push(Triplet::new(r, c, v));
        }
    }
    SparseColMat::try_new_from_triplets(n, n, &triplets).map_err(|_| NurbsError::InvalidRange {
        reason: "failed to assemble sparse matrix from triplets",
    })
}

pub(crate) struct SparseSymbolicPlan {
    n: usize,
    symbolic: SymbolicCholesky<usize>,
}

impl SparseSymbolicPlan {
    pub(crate) fn analyze_lower(
        n: usize,
        lower_triplets: &[(usize, usize, f64)],
    ) -> Result<Self, NurbsError> {
        let a = build_lower_sparse(n, lower_triplets)?;
        let symbolic = factorize_symbolic_cholesky(
            a.symbolic(),
            Side::Lower,
            SymmetricOrdering::Amd,
            CholeskySymbolicParams::default(),
        )
        .map_err(|_| NurbsError::SingularSystem { rcond: 0.0 })?;
        Ok(Self { n, symbolic })
    }

    pub(crate) fn factor_numeric(
        &self,
        lower_triplets: &[(usize, usize, f64)],
        par: LinalgPar,
    ) -> Result<SparseCholeskyFactor<'_>, NurbsError> {
        let faer_par = to_faer_par(par)?;
        let a = build_lower_sparse(self.n, lower_triplets)?;
        let mut l_values = vec![0.0_f64; self.symbolic.len_val()];
        let req = self
            .symbolic
            .factorize_numeric_llt_scratch::<f64>(faer_par, Spec::default());
        let mut mem = MemBuffer::new(req);
        let stack = MemStack::new(&mut mem);
        self.symbolic
            .factorize_numeric_llt(
                &mut l_values,
                a.as_ref(),
                Side::Lower,
                LltRegularization::default(),
                faer_par,
                stack,
                Spec::default(),
            )
            .map_err(|_| NurbsError::SingularSystem { rcond: 0.0 })?;
        if l_values.iter().any(|v| !v.is_finite()) {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
        }
        Ok(SparseCholeskyFactor {
            n: self.n,
            symbolic: &self.symbolic,
            l_values,
        })
    }
}

pub(crate) struct SparseCholeskyFactor<'a> {
    n: usize,
    symbolic: &'a SymbolicCholesky<usize>,
    l_values: Vec<f64>,
}

impl SparseCholeskyFactor<'_> {
    pub(crate) fn solve_multi(
        &self,
        rhs_row_major: &[f64],
        num_rhs: usize,
        par: LinalgPar,
    ) -> Result<Vec<f64>, NurbsError> {
        let expected = self.n.checked_mul(num_rhs).ok_or(NurbsError::InvalidRange {
            reason: "sparse solve rhs size overflows usize",
        })?;
        if rhs_row_major.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: rhs_row_major.len(),
            });
        }
        if self.n == 0 || num_rhs == 0 {
            return Ok(Vec::new());
        }
        for (idx, &v) in rhs_row_major.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "sparse_spd_rhs",
                    index: idx,
                    value: v,
                });
            }
        }
        let faer_par = to_faer_par(par)?;
        let mut b = Mat::<f64>::zeros(self.n, num_rhs);
        for i in 0..self.n {
            for c in 0..num_rhs {
                b[(i, c)] = rhs_row_major[i * num_rhs + c];
            }
        }
        let req = self.symbolic.solve_in_place_scratch::<f64>(num_rhs, faer_par);
        let mut mem = MemBuffer::new(req);
        let stack = MemStack::new(&mut mem);
        LltRef::new(self.symbolic, &self.l_values).solve_in_place_with_conj(
            Conj::No,
            b.as_mut(),
            faer_par,
            stack,
        );
        let mut out = vec![0.0_f64; expected];
        for i in 0..self.n {
            for c in 0..num_rhs {
                let v = b[(i, c)];
                if !v.is_finite() {
                    return Err(NurbsError::SingularSystem { rcond: 0.0 });
                }
                out[i * num_rhs + c] = v;
            }
        }
        Ok(out)
    }
}

pub(crate) fn solve_sparse_spd_multi_rhs(
    n: usize,
    lower_triplets: &[(usize, usize, f64)],
    rhs_row_major: &[f64],
    num_rhs: usize,
    par: LinalgPar,
) -> Result<Vec<f64>, NurbsError> {
    let expected = n.checked_mul(num_rhs).ok_or(NurbsError::InvalidRange {
        reason: "sparse solve rhs size overflows usize",
    })?;
    if rhs_row_major.len() != expected {
        return Err(NurbsError::OutputBufferMismatch {
            expected,
            actual: rhs_row_major.len(),
        });
    }
    if n == 0 || num_rhs == 0 {
        return Ok(Vec::new());
    }
    let plan = SparseSymbolicPlan::analyze_lower(n, lower_triplets)?;
    let factor = plan.factor_numeric(lower_triplets, par)?;
    factor.solve_multi(rhs_row_major, num_rhs, par)
}
