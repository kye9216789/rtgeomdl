use super::dense_faer::to_faer_par;
use super::{LinalgPar, RCOND_TOL};
use crate::error::NurbsError;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::LltRegularization;
use faer::sparse::linalg::cholesky::{
    factorize_symbolic_cholesky, supernodal, CholeskySymbolicParams, LltRef, SymbolicCholesky,
    SymbolicCholeskyRaw, SymmetricOrdering,
};
use faer::sparse::{SparseColMat, Triplet};
use faer::{Conj, Mat, Side, Spec};

fn try_vec_zero(len: usize, reason: &'static str) -> Result<Vec<f64>, NurbsError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| NurbsError::InvalidRange { reason })?;
    v.resize(len, 0.0_f64);
    Ok(v)
}

#[inline]
fn scale_triplet_val(v: f64, sr: f64, sc: f64) -> f64 {
    let (s_lo, s_hi) = if sr <= sc { (sr, sc) } else { (sc, sr) };
    if v.abs() >= 1.0 {
        (v * s_lo) * s_hi
    } else {
        (v * s_hi) * s_lo
    }
}

fn build_lower_sparse_pattern(
    n: usize,
    lower_triplets: &[(usize, usize, f64)],
) -> Result<SparseColMat<usize, f64>, NurbsError> {
    let mut triplets = Vec::new();
    triplets
        .try_reserve_exact(lower_triplets.len())
        .map_err(|_| NurbsError::InvalidRange {
            reason: "sparse triplet buffer exceeds available memory",
        })?;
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

fn build_lower_sparse_equilibrated(
    n: usize,
    lower_triplets: &[(usize, usize, f64)],
) -> Result<(SparseColMat<usize, f64>, Vec<f64>), NurbsError> {
    let mut diag = try_vec_zero(n, "sparse diagonal buffer exceeds available memory")?;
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
        if r == c {
            diag[r] += v;
        }
    }
    let mut inv_sqrt_d = try_vec_zero(n, "sparse equilibration buffer exceeds available memory")?;
    for i in 0..n {
        let d = diag[i];
        if !d.is_finite() || d <= 0.0 {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
        }
        let s = 1.0 / d.sqrt();
        if !s.is_finite() || s <= 0.0 {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
        }
        inv_sqrt_d[i] = s;
    }

    let mut triplets = Vec::new();
    triplets
        .try_reserve_exact(lower_triplets.len())
        .map_err(|_| NurbsError::InvalidRange {
            reason: "sparse triplet buffer exceeds available memory",
        })?;
    for &(r, c, v) in lower_triplets {
        if v != 0.0 || r == c {
            let scaled = scale_triplet_val(v, inv_sqrt_d[r], inv_sqrt_d[c]);
            if !scaled.is_finite() {
                return Err(NurbsError::SingularSystem { rcond: 0.0 });
            }
            triplets.push(Triplet::new(r, c, scaled));
        }
    }
    let mat = SparseColMat::try_new_from_triplets(n, n, &triplets).map_err(|_| {
        NurbsError::InvalidRange {
            reason: "failed to assemble sparse matrix from triplets",
        }
    })?;
    Ok((mat, inv_sqrt_d))
}

fn check_cholesky_conditioning(
    symbolic: &SymbolicCholesky<usize>,
    l_values: &[f64],
    a: &SparseColMat<usize, f64>,
    faer_par: faer::Par,
) -> Result<(), NurbsError> {
    let n = symbolic.nrows();
    if n == 0 {
        return Ok(());
    }
    let mut min_l = f64::INFINITY;
    let mut max_l = 0.0_f64;
    match symbolic.raw() {
        SymbolicCholeskyRaw::Simplicial(sym) => {
            let factor = sym.factor();
            for j in 0..n {
                let range = factor.col_range(j);
                if range.is_empty() {
                    return Err(NurbsError::SingularSystem { rcond: 0.0 });
                }
                let row_idx = factor.row_idx();
                let mut pivot = None;
                if row_idx[range.start] == j {
                    pivot = Some(l_values[range.start].abs());
                } else {
                    for pos in range {
                        if row_idx[pos] == j {
                            pivot = Some(l_values[pos].abs());
                            break;
                        }
                    }
                }
                let Some(d) = pivot else {
                    return Err(NurbsError::SingularSystem { rcond: 0.0 });
                };
                if !d.is_finite() || d <= 0.0 {
                    return Err(NurbsError::SingularSystem { rcond: 0.0 });
                }
                min_l = min_l.min(d);
                max_l = max_l.max(d);
            }
        }
        SymbolicCholeskyRaw::Supernodal(sym) => {
            let sup = supernodal::SupernodalLltRef::new(sym, l_values);
            for s in 0..sym.n_supernodes() {
                let node = sup.supernode(s);
                let mat = node.val();
                for k in 0..mat.ncols() {
                    let d = mat[(k, k)].abs();
                    if !d.is_finite() || d <= 0.0 {
                        return Err(NurbsError::SingularSystem { rcond: 0.0 });
                    }
                    min_l = min_l.min(d);
                    max_l = max_l.max(d);
                }
            }
        }
    }
    let pivot_rcond = (min_l / max_l.max(f64::MIN_POSITIVE)).powi(2);
    if !pivot_rcond.is_finite() || pivot_rcond <= RCOND_TOL {
        return Err(NurbsError::SingularSystem { rcond: pivot_rcond });
    }

    let mut row_sums = try_vec_zero(n, "sparse conditioning norm buffer exceeds available memory")?;
    let a_sym = a.symbolic();
    let vals = a.val();
    for j in 0..n {
        let rows_j = a_sym.row_idx_of_col_raw(j);
        let range = a_sym.col_range(j);
        for (&r, &v) in rows_j.iter().zip(&vals[range]) {
            let av = v.abs();
            row_sums[j] += av;
            if r != j {
                row_sums[r] += av;
            }
        }
    }
    let norm_1 = row_sums.into_iter().fold(1.0_f64, f64::max);

    let mut x = Mat::<f64>::zeros(n, 1);
    let mut x_sq = 0.0_f64;
    for i in 0..n {
        let v = ((i as f64 + 1.0) * 1.234567890123).cos();
        x[(i, 0)] = v;
        x_sq += v * v;
    }
    let inv_x0 = 1.0 / x_sq.sqrt().max(f64::MIN_POSITIVE);
    for i in 0..n {
        x[(i, 0)] *= inv_x0;
    }

    let req = symbolic.solve_in_place_scratch::<f64>(1, faer_par);
    let mut mem = MemBuffer::new(req);
    let stack = MemStack::new(&mut mem);
    let llt = LltRef::new(symbolic, l_values);

    let mut inv_norm_est = 0.0_f64;
    for _ in 0..2 {
        llt.solve_in_place_with_conj(Conj::No, x.as_mut(), faer_par, stack);
        let mut max_abs = 0.0_f64;
        for i in 0..n {
            let av = x[(i, 0)].abs();
            if !av.is_finite() {
                return Err(NurbsError::SingularSystem { rcond: 0.0 });
            }
            if av > max_abs {
                max_abs = av;
            }
        }
        if max_abs == 0.0 {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
        }
        let mut sq = 0.0_f64;
        for i in 0..n {
            let t = x[(i, 0)] / max_abs;
            sq += t * t;
        }
        let nrm = max_abs * sq.sqrt();
        if !nrm.is_finite() || nrm <= 0.0 {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
        }
        inv_norm_est = inv_norm_est.max(nrm);
        for i in 0..n {
            x[(i, 0)] /= nrm;
        }
    }

    let power_rcond = 1.0 / (norm_1 * inv_norm_est);
    let rcond = pivot_rcond.min(power_rcond);
    if !rcond.is_finite() || rcond <= RCOND_TOL {
        return Err(NurbsError::SingularSystem { rcond });
    }
    Ok(())
}

pub(crate) struct SparseSymbolicPlan {
    n: usize,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    symbolic: SymbolicCholesky<usize>,
}

impl SparseSymbolicPlan {
    pub(crate) fn analyze_lower(
        n: usize,
        lower_triplets: &[(usize, usize, f64)],
    ) -> Result<Self, NurbsError> {
        let a = build_lower_sparse_pattern(n, lower_triplets)?;
        let a_sym = a.symbolic();
        let col_ptr = a_sym.col_ptr().to_vec();
        let row_idx = a_sym.row_idx().to_vec();
        let symbolic = factorize_symbolic_cholesky(
            a_sym,
            Side::Lower,
            SymmetricOrdering::Amd,
            CholeskySymbolicParams::default(),
        )
        .map_err(|_| NurbsError::SingularSystem { rcond: 0.0 })?;
        Ok(Self {
            n,
            col_ptr,
            row_idx,
            symbolic,
        })
    }

    pub(crate) fn factor_numeric(
        &self,
        lower_triplets: &[(usize, usize, f64)],
        par: LinalgPar,
    ) -> Result<SparseCholeskyFactor<'_>, NurbsError> {
        let faer_par = to_faer_par(par)?;
        let (a, inv_sqrt_d) = build_lower_sparse_equilibrated(self.n, lower_triplets)?;
        let a_sym = a.symbolic();
        if a_sym.col_ptr() != self.col_ptr.as_slice() || a_sym.row_idx() != self.row_idx.as_slice()
        {
            return Err(NurbsError::InvalidRange {
                reason: "sparse numeric matrix pattern does not match symbolic plan",
            });
        }
        let mut l_values = try_vec_zero(
            self.symbolic.len_val(),
            "sparse Cholesky factor exceeds available memory",
        )?;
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
        check_cholesky_conditioning(&self.symbolic, &l_values, &a, faer_par)?;
        Ok(SparseCholeskyFactor {
            n: self.n,
            symbolic: &self.symbolic,
            l_values,
            inv_sqrt_d,
        })
    }
}

pub(crate) struct SparseCholeskyFactor<'a> {
    n: usize,
    symbolic: &'a SymbolicCholesky<usize>,
    l_values: Vec<f64>,
    inv_sqrt_d: Vec<f64>,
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
            let si = self.inv_sqrt_d[i];
            for c in 0..num_rhs {
                let v = rhs_row_major[i * num_rhs + c] * si;
                if !v.is_finite() {
                    return Err(NurbsError::SingularSystem { rcond: 0.0 });
                }
                b[(i, c)] = v;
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
        let mut out = try_vec_zero(expected, "sparse solve output exceeds available memory")?;
        for i in 0..self.n {
            let si = self.inv_sqrt_d[i];
            for c in 0..num_rhs {
                let v = b[(i, c)] * si;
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
