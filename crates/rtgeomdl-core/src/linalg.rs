use crate::basis::{basis_funs_unchecked, ders_basis_funs_into, find_span_from_hint};
use crate::error::NurbsError;
use crate::quad::gauss_legendre_half_rule;
use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::{factor as llt_factor, solve as llt_solve};
use faer::linalg::evd::{self_adjoint_evd, self_adjoint_evd_scratch, ComputeEigenvectors};
use faer::linalg::lu::partial_pivoting::{factor as plu_factor, solve as plu_solve};
use faer::linalg::qr::no_pivoting::{factor as qr_factor, solve as qr_solve};
use faer::linalg::svd::{svd as faer_svd, svd_scratch, ComputeSvdVectors};
use faer::{Mat, Par, Spec};

const PIVOT_TOL: f64 = 1e-14;
const RCOND_TOL: f64 = 1e-14;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinalgPar {
    Seq,
    Threads(usize),
}

impl LinalgPar {
    #[inline]
    fn to_faer(self) -> Result<Par, NurbsError> {
        match self {
            Self::Seq => Ok(Par::Seq),
            Self::Threads(0) => Err(NurbsError::InvalidParameters {
                reason: "LinalgPar::Threads must be at least 1",
            }),
            Self::Threads(n) => Ok(Par::rayon(n)),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BandedMatrix {
    n: usize,
    kl: usize,
    ku: usize,
    width: usize,
    data: Vec<f64>,
}

impl BandedMatrix {
    pub fn new(n: usize, kl: usize, ku: usize) -> Self {
        let width = kl + ku + 1;
        Self {
            n,
            kl,
            ku,
            width,
            data: vec![0.0_f64; n * width],
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn kl(&self) -> usize {
        self.kl
    }

    #[inline]
    pub fn ku(&self) -> usize {
        self.ku
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        if i >= self.n || j >= self.n {
            return 0.0;
        }
        if j + self.kl < i || j > i + self.ku {
            return 0.0;
        }
        self.data[i * self.width + (j + self.kl - i)]
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, val: f64) -> Result<(), NurbsError> {
        if i >= self.n || j >= self.n || j + self.kl < i || j > i + self.ku {
            return Err(NurbsError::InvalidRange {
                reason: "banded matrix index out of band bounds",
            });
        }
        self.data[i * self.width + (j + self.kl - i)] = val;
        Ok(())
    }

    #[inline]
    pub fn add_assign(&mut self, i: usize, j: usize, val: f64) -> Result<(), NurbsError> {
        if i >= self.n || j >= self.n || j + self.kl < i || j > i + self.ku {
            return Err(NurbsError::InvalidRange {
                reason: "banded matrix index out of band bounds",
            });
        }
        self.data[i * self.width + (j + self.kl - i)] += val;
        Ok(())
    }

    pub fn matvec(&self, x: &[f64], num_rhs: usize) -> Result<Vec<f64>, NurbsError> {
        let expected = self.n * num_rhs;
        if x.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: x.len(),
            });
        }
        let mut out = vec![0.0_f64; expected];
        for i in 0..self.n {
            let j_start = i.saturating_sub(self.kl);
            let j_end = (i + self.ku + 1).min(self.n);
            for j in j_start..j_end {
                let aij = self.get(i, j);
                if aij != 0.0 {
                    for c in 0..num_rhs {
                        out[i * num_rhs + c] += aij * x[j * num_rhs + c];
                    }
                }
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SymBandedMatrix {
    n: usize,
    bandwidth: usize,
    data: Vec<f64>,
}

impl SymBandedMatrix {
    pub fn new(n: usize, bandwidth: usize) -> Self {
        Self {
            n,
            bandwidth,
            data: vec![0.0_f64; n * (bandwidth + 1)],
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn bandwidth(&self) -> usize {
        self.bandwidth
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        if i >= self.n || j >= self.n {
            return 0.0;
        }
        let (row, col) = if i >= j { (i, j) } else { (j, i) };
        let diff = row - col;
        if diff > self.bandwidth {
            0.0
        } else {
            self.data[row * (self.bandwidth + 1) + diff]
        }
    }

    #[inline]
    pub fn add_lower(&mut self, row: usize, col: usize, val: f64) -> Result<(), NurbsError> {
        if row >= self.n || col > row || row - col > self.bandwidth {
            return Err(NurbsError::InvalidRange {
                reason: "symmetric banded index out of lower band bounds",
            });
        }
        self.data[row * (self.bandwidth + 1) + (row - col)] += val;
        Ok(())
    }

    pub fn add_scaled_inplace(
        &mut self,
        other: &SymBandedMatrix,
        scale: f64,
    ) -> Result<(), NurbsError> {
        if self.n != other.n {
            return Err(NurbsError::OutputBufferMismatch {
                expected: self.n,
                actual: other.n,
            });
        }
        if other.bandwidth > self.bandwidth {
            return Err(NurbsError::InvalidRange {
                reason: "source symmetric banded matrix exceeds target bandwidth",
            });
        }
        let stride_dst = self.bandwidth + 1;
        let stride_src = other.bandwidth + 1;
        for row in 0..self.n {
            for diff in 0..=other.bandwidth {
                self.data[row * stride_dst + diff] += scale * other.data[row * stride_src + diff];
            }
        }
        Ok(())
    }

    pub fn matvec(&self, x: &[f64], num_rhs: usize) -> Result<Vec<f64>, NurbsError> {
        let expected = self.n * num_rhs;
        if x.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: x.len(),
            });
        }
        let mut out = vec![0.0_f64; expected];
        for i in 0..self.n {
            let j_start = i.saturating_sub(self.bandwidth);
            let j_end = (i + self.bandwidth + 1).min(self.n);
            for j in j_start..j_end {
                let aij = self.get(i, j);
                if aij != 0.0 {
                    for c in 0..num_rhs {
                        out[i * num_rhs + c] += aij * x[j * num_rhs + c];
                    }
                }
            }
        }
        Ok(out)
    }
}

pub fn solve_tridiagonal(
    sub: &[f64],
    diag: &[f64],
    sup: &[f64],
    rhs: &[f64],
    num_rhs: usize,
) -> Result<Vec<f64>, NurbsError> {
    let n = diag.len();
    if n == 0 {
        if rhs.is_empty() {
            return Ok(Vec::new());
        }
        return Err(NurbsError::OutputBufferMismatch {
            expected: 0,
            actual: rhs.len(),
        });
    }
    if num_rhs == 0 {
        return Err(NurbsError::InvalidDimension { dim: 0 });
    }
    let expected_off = n.saturating_sub(1);
    if sub.len() != expected_off {
        return Err(NurbsError::OutputBufferMismatch {
            expected: expected_off,
            actual: sub.len(),
        });
    }
    if sup.len() != expected_off {
        return Err(NurbsError::OutputBufferMismatch {
            expected: expected_off,
            actual: sup.len(),
        });
    }
    let expected_rhs = n * num_rhs;
    if rhs.len() != expected_rhs {
        return Err(NurbsError::OutputBufferMismatch {
            expected: expected_rhs,
            actual: rhs.len(),
        });
    }

    let mut scale = 0.0_f64;
    for &v in diag.iter().chain(sub.iter()).chain(sup.iter()) {
        if !v.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "tridiagonal_matrix",
                index: 0,
                value: v,
            });
        }
        scale = scale.max(v.abs());
    }
    if scale == 0.0 {
        return Err(NurbsError::SingularSystem { rcond: 0.0 });
    }
    let pivot_eps = PIVOT_TOL * scale;

    let mut c_prime = vec![0.0_f64; n];
    let mut x = rhs.to_vec();

    let mut beta = diag[0];
    if beta.abs() <= pivot_eps {
        return Err(NurbsError::SingularSystem {
            rcond: beta.abs() / scale,
        });
    }
    for val in x.iter_mut().take(num_rhs) {
        *val /= beta;
    }

    for i in 1..n {
        c_prime[i - 1] = sup[i - 1] / beta;
        beta = diag[i] - sub[i - 1] * c_prime[i - 1];
        if !beta.is_finite() || beta.abs() <= pivot_eps {
            return Err(NurbsError::SingularSystem {
                rcond: beta.abs() / scale,
            });
        }
        let inv_beta = 1.0 / beta;
        let a_i = sub[i - 1];
        for c in 0..num_rhs {
            let prev = x[(i - 1) * num_rhs + c];
            let cur = x[i * num_rhs + c];
            x[i * num_rhs + c] = (cur - a_i * prev) * inv_beta;
        }
    }

    for i in (0..n.saturating_sub(1)).rev() {
        let cp = c_prime[i];
        for c in 0..num_rhs {
            let next = x[(i + 1) * num_rhs + c];
            x[i * num_rhs + c] -= cp * next;
        }
    }

    Ok(x)
}

#[derive(Debug, Clone)]
pub struct BandedLu {
    n: usize,
    kl: usize,
    ku: usize,
    width: usize,
    lu: Vec<f64>,
}

impl BandedLu {
    pub fn factor(matrix: &BandedMatrix) -> Result<Self, NurbsError> {
        let n = matrix.n;
        let kl = matrix.kl;
        let ku = matrix.ku;
        let width = matrix.width;
        let mut lu = matrix.data.clone();
        if n == 0 {
            return Ok(Self {
                n,
                kl,
                ku,
                width,
                lu,
            });
        }

        let mut max_entry = 0.0_f64;
        for (idx, &v) in lu.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "banded_lu",
                    index: idx,
                    value: v,
                });
            }
            max_entry = max_entry.max(v.abs());
        }
        if max_entry == 0.0 {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
        }
        let pivot_eps = PIVOT_TOL * max_entry;

        for k in 0..n {
            let pivot = lu[k * width + kl];
            if !pivot.is_finite() || pivot.abs() <= pivot_eps {
                return Err(NurbsError::SingularSystem {
                    rcond: pivot.abs() / max_entry,
                });
            }
            let inv_pivot = 1.0 / pivot;
            let i_end = (k + kl + 1).min(n);
            let j_end = (k + ku + 1).min(n);
            for i in (k + 1)..i_end {
                let mult = lu[i * width + (k + kl - i)] * inv_pivot;
                lu[i * width + (k + kl - i)] = mult;
                if mult != 0.0 {
                    for j in (k + 1)..j_end {
                        let u_kj = lu[k * width + (j + kl - k)];
                        lu[i * width + (j + kl - i)] -= mult * u_kj;
                    }
                }
            }
        }

        Ok(Self {
            n,
            kl,
            ku,
            width,
            lu,
        })
    }

    pub fn solve_multi(&self, rhs: &[f64], num_rhs: usize) -> Result<Vec<f64>, NurbsError> {
        let expected = self.n * num_rhs;
        if rhs.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: rhs.len(),
            });
        }
        if self.n == 0 || num_rhs == 0 {
            return Ok(Vec::new());
        }
        let mut x = rhs.to_vec();

        for i in 0..self.n {
            let k_start = i.saturating_sub(self.kl);
            for k in k_start..i {
                let l_ik = self.lu[i * self.width + (k + self.kl - i)];
                if l_ik != 0.0 {
                    for c in 0..num_rhs {
                        let xk = x[k * num_rhs + c];
                        x[i * num_rhs + c] -= l_ik * xk;
                    }
                }
            }
        }

        for i in (0..self.n).rev() {
            let j_end = (i + self.ku + 1).min(self.n);
            for j in (i + 1)..j_end {
                let u_ij = self.lu[i * self.width + (j + self.kl - i)];
                if u_ij != 0.0 {
                    for c in 0..num_rhs {
                        let xj = x[j * num_rhs + c];
                        x[i * num_rhs + c] -= u_ij * xj;
                    }
                }
            }
            let inv_diag = 1.0 / self.lu[i * self.width + self.kl];
            for c in 0..num_rhs {
                x[i * num_rhs + c] *= inv_diag;
            }
        }

        Ok(x)
    }
}

#[derive(Debug, Clone)]
pub struct BandedPivLu {
    n: usize,
    kl: usize,
    u_width: usize,
    u_data: Vec<f64>,
    l_data: Vec<f64>,
    piv: Vec<usize>,
}

impl BandedPivLu {
    pub fn factor(matrix: &BandedMatrix) -> Result<Self, NurbsError> {
        let n = matrix.n;
        let kl = matrix.kl;
        let ku = matrix.ku;
        let u_width = kl + ku + 1;
        let mut u_data = vec![0.0_f64; n * u_width];
        let mut l_data = vec![0.0_f64; n * kl];
        let mut piv = vec![0usize; n];
        if n == 0 {
            return Ok(Self {
                n,
                kl,
                u_width,
                u_data,
                l_data,
                piv,
            });
        }

        let mut max_entry = 0.0_f64;
        for i in 0..n {
            let j_start = i.saturating_sub(kl);
            let j_end = (i + ku + 1).min(n);
            for j in j_start..j_end {
                let v = matrix.get(i, j);
                if !v.is_finite() {
                    return Err(NurbsError::NonFiniteValue {
                        context: "banded_piv_lu",
                        index: i,
                        value: v,
                    });
                }
                max_entry = max_entry.max(v.abs());
            }
        }
        if max_entry == 0.0 {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
        }
        let pivot_eps = PIVOT_TOL * max_entry;

        let work_width = 2 * kl + ku + 1;
        let mut work = vec![0.0_f64; n * work_width];
        for i in 0..n {
            let j_start = i.saturating_sub(kl);
            let j_end = (i + ku + 1).min(n);
            for j in j_start..j_end {
                let col_off = j + kl - i;
                work[i * work_width + col_off] = matrix.get(i, j);
            }
        }

        for k in 0..n {
            let i_end = (k + kl + 1).min(n);
            let mut p_row = k;
            let mut p_val = work[k * work_width + kl].abs();
            for i in (k + 1)..i_end {
                let v = work[i * work_width + (k + kl - i)].abs();
                if v > p_val {
                    p_val = v;
                    p_row = i;
                }
            }
            if !p_val.is_finite() || p_val <= pivot_eps {
                return Err(NurbsError::SingularSystem {
                    rcond: p_val / max_entry,
                });
            }
            piv[k] = p_row;

            let j_limit = (k + kl + ku + 1).min(n);
            if p_row != k {
                for j in k..j_limit {
                    let off_k = j + kl - k;
                    let off_p = j + kl - p_row;
                    let vk = work[k * work_width + off_k];
                    let vp = work[p_row * work_width + off_p];
                    work[k * work_width + off_k] = vp;
                    work[p_row * work_width + off_p] = vk;
                }
            }

            let pivot = work[k * work_width + kl];
            let inv_pivot = 1.0 / pivot;
            for j in k..j_limit {
                u_data[k * u_width + (j - k)] = work[k * work_width + (j + kl - k)];
            }

            for i in (k + 1)..i_end {
                let mult = work[i * work_width + (k + kl - i)] * inv_pivot;
                l_data[k * kl + (i - k - 1)] = mult;
                work[i * work_width + (k + kl - i)] = 0.0;
                if mult != 0.0 {
                    for j in (k + 1)..j_limit {
                        let u_kj = u_data[k * u_width + (j - k)];
                        work[i * work_width + (j + kl - i)] -= mult * u_kj;
                    }
                }
            }
        }

        Ok(Self {
            n,
            kl,
            u_width,
            u_data,
            l_data,
            piv,
        })
    }

    pub fn solve_multi(&self, rhs: &[f64], num_rhs: usize) -> Result<Vec<f64>, NurbsError> {
        let expected = self.n * num_rhs;
        if rhs.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: rhs.len(),
            });
        }
        if self.n == 0 || num_rhs == 0 {
            return Ok(Vec::new());
        }
        let mut x = rhs.to_vec();

        for k in 0..self.n {
            let p_row = self.piv[k];
            if p_row != k {
                for c in 0..num_rhs {
                    x.swap(k * num_rhs + c, p_row * num_rhs + c);
                }
            }
            let i_end = (k + self.kl + 1).min(self.n);
            for i in (k + 1)..i_end {
                let mult = self.l_data[k * self.kl + (i - k - 1)];
                if mult != 0.0 {
                    for c in 0..num_rhs {
                        let xk = x[k * num_rhs + c];
                        x[i * num_rhs + c] -= mult * xk;
                    }
                }
            }
        }

        for i in (0..self.n).rev() {
            let max_off = self.u_width.min(self.n - i);
            for off in 1..max_off {
                let u_ij = self.u_data[i * self.u_width + off];
                if u_ij != 0.0 {
                    let j = i + off;
                    for c in 0..num_rhs {
                        let xj = x[j * num_rhs + c];
                        x[i * num_rhs + c] -= u_ij * xj;
                    }
                }
            }
            let inv_diag = 1.0 / self.u_data[i * self.u_width];
            for c in 0..num_rhs {
                x[i * num_rhs + c] *= inv_diag;
            }
        }

        Ok(x)
    }
}

#[derive(Debug, Clone)]
pub struct BandedCholesky {
    n: usize,
    bandwidth: usize,
    l: Vec<f64>,
}

impl BandedCholesky {
    pub fn factor(matrix: &SymBandedMatrix) -> Result<Self, NurbsError> {
        let n = matrix.n;
        let k = matrix.bandwidth;
        let stride = k + 1;
        let mut l = vec![0.0_f64; n * stride];
        if n == 0 {
            return Ok(Self { n, bandwidth: k, l });
        }

        let mut max_diag = 0.0_f64;
        for i in 0..n {
            let d = matrix.data[i * stride];
            if !d.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "banded_cholesky",
                    index: i,
                    value: d,
                });
            }
            max_diag = max_diag.max(d.abs());
        }
        if max_diag == 0.0 {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
        }
        let pivot_eps = PIVOT_TOL * max_diag;

        for j in 0..n {
            let mut sum = matrix.data[j * stride];
            let m_start = j.saturating_sub(k);
            for m in m_start..j {
                let l_jm = l[j * stride + (j - m)];
                sum -= l_jm * l_jm;
            }
            if !sum.is_finite() || sum <= pivot_eps {
                return Err(NurbsError::SingularSystem {
                    rcond: (sum.max(0.0) / max_diag).sqrt(),
                });
            }
            let l_jj = sum.sqrt();
            l[j * stride] = l_jj;
            let inv_jj = 1.0 / l_jj;

            let i_end = (j + k + 1).min(n);
            for i in (j + 1)..i_end {
                let mut s = matrix.data[i * stride + (i - j)];
                let m0 = i.saturating_sub(k);
                for m in m0..j {
                    s -= l[i * stride + (i - m)] * l[j * stride + (j - m)];
                }
                l[i * stride + (i - j)] = s * inv_jj;
            }
        }

        Ok(Self { n, bandwidth: k, l })
    }

    pub fn solve_multi(&self, rhs: &[f64], num_rhs: usize) -> Result<Vec<f64>, NurbsError> {
        let expected = self.n * num_rhs;
        if rhs.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: rhs.len(),
            });
        }
        if self.n == 0 || num_rhs == 0 {
            return Ok(Vec::new());
        }
        let stride = self.bandwidth + 1;
        let mut x = rhs.to_vec();

        for i in 0..self.n {
            let j_start = i.saturating_sub(self.bandwidth);
            for j in j_start..i {
                let l_ij = self.l[i * stride + (i - j)];
                if l_ij != 0.0 {
                    for c in 0..num_rhs {
                        let xj = x[j * num_rhs + c];
                        x[i * num_rhs + c] -= l_ij * xj;
                    }
                }
            }
            let inv_diag = 1.0 / self.l[i * stride];
            for c in 0..num_rhs {
                x[i * num_rhs + c] *= inv_diag;
            }
        }

        for i in (0..self.n).rev() {
            let j_end = (i + self.bandwidth + 1).min(self.n);
            for j in (i + 1)..j_end {
                let l_ji = self.l[j * stride + (j - i)];
                if l_ji != 0.0 {
                    for c in 0..num_rhs {
                        let xj = x[j * num_rhs + c];
                        x[i * num_rhs + c] -= l_ji * xj;
                    }
                }
            }
            let inv_diag = 1.0 / self.l[i * stride];
            for c in 0..num_rhs {
                x[i * num_rhs + c] *= inv_diag;
            }
        }

        Ok(x)
    }
}

pub fn solve_dense_lu(
    a_row_major: &[f64],
    n: usize,
    rhs_row_major: &[f64],
    num_rhs: usize,
    par: LinalgPar,
) -> Result<Vec<f64>, NurbsError> {
    if a_row_major.len() != n * n {
        return Err(NurbsError::OutputBufferMismatch {
            expected: n * n,
            actual: a_row_major.len(),
        });
    }
    if rhs_row_major.len() != n * num_rhs {
        return Err(NurbsError::OutputBufferMismatch {
            expected: n * num_rhs,
            actual: rhs_row_major.len(),
        });
    }
    if n == 0 || num_rhs == 0 {
        return Ok(Vec::new());
    }

    let faer_par = par.to_faer()?;
    let mut mat = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let v = a_row_major[i * n + j];
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "dense_lu_matrix",
                    index: i * n + j,
                    value: v,
                });
            }
            mat[(i, j)] = v;
        }
    }

    let mut perm = vec![0usize; n];
    let mut perm_inv = vec![0usize; n];
    let req_factor = plu_factor::lu_in_place_scratch::<usize, f64>(n, n, faer_par, Spec::default());
    let req_solve = plu_solve::solve_in_place_scratch::<usize, f64>(n, num_rhs, faer_par);
    let mut mem = MemBuffer::new(req_factor.or(req_solve));
    let stack = MemStack::new(&mut mem);

    let (_info, row_perm) = plu_factor::lu_in_place(
        mat.as_mut(),
        &mut perm,
        &mut perm_inv,
        faer_par,
        stack,
        Spec::default(),
    );

    let mut max_diag = 0.0_f64;
    let mut min_diag = f64::INFINITY;
    for i in 0..n {
        let d = mat[(i, i)].abs();
        if !d.is_finite() {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
        }
        max_diag = max_diag.max(d);
        min_diag = min_diag.min(d);
    }
    if max_diag == 0.0 || min_diag / max_diag <= RCOND_TOL {
        let rcond = if max_diag == 0.0 {
            0.0
        } else {
            min_diag / max_diag
        };
        return Err(NurbsError::SingularSystem { rcond });
    }

    let mut b = Mat::<f64>::zeros(n, num_rhs);
    for i in 0..n {
        for c in 0..num_rhs {
            b[(i, c)] = rhs_row_major[i * num_rhs + c];
        }
    }

    plu_solve::solve_in_place(
        mat.as_ref(),
        mat.as_ref(),
        row_perm,
        b.as_mut(),
        faer_par,
        stack,
    );

    let mut out = vec![0.0_f64; n * num_rhs];
    for i in 0..n {
        for c in 0..num_rhs {
            out[i * num_rhs + c] = b[(i, c)];
        }
    }
    Ok(out)
}

pub fn solve_dense_llt(
    a_row_major: &[f64],
    n: usize,
    rhs_row_major: &[f64],
    num_rhs: usize,
    par: LinalgPar,
) -> Result<Vec<f64>, NurbsError> {
    if a_row_major.len() != n * n {
        return Err(NurbsError::OutputBufferMismatch {
            expected: n * n,
            actual: a_row_major.len(),
        });
    }
    if rhs_row_major.len() != n * num_rhs {
        return Err(NurbsError::OutputBufferMismatch {
            expected: n * num_rhs,
            actual: rhs_row_major.len(),
        });
    }
    if n == 0 || num_rhs == 0 {
        return Ok(Vec::new());
    }

    let faer_par = par.to_faer()?;
    let mut mat = Mat::<f64>::zeros(n, n);
    let mut max_diag = 0.0_f64;
    for i in 0..n {
        for j in 0..=i {
            let v = a_row_major[i * n + j];
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "dense_llt_matrix",
                    index: i * n + j,
                    value: v,
                });
            }
            mat[(i, j)] = v;
        }
        max_diag = max_diag.max(mat[(i, i)].abs());
    }
    if max_diag == 0.0 {
        return Err(NurbsError::SingularSystem { rcond: 0.0 });
    }

    let req_factor = llt_factor::cholesky_in_place_scratch::<f64>(n, faer_par, Spec::default());
    let req_solve = llt_solve::solve_in_place_scratch::<f64>(n, num_rhs, faer_par);
    let mut mem = MemBuffer::new(req_factor.or(req_solve));
    let stack = MemStack::new(&mut mem);

    llt_factor::cholesky_in_place(
        mat.as_mut(),
        Default::default(),
        faer_par,
        stack,
        Spec::default(),
    )
    .map_err(|_| NurbsError::SingularSystem { rcond: 0.0 })?;

    let mut min_l = f64::INFINITY;
    let mut max_l = 0.0_f64;
    for i in 0..n {
        let d = mat[(i, i)].abs();
        min_l = min_l.min(d);
        max_l = max_l.max(d);
    }
    let rcond = (min_l / max_l.max(f64::MIN_POSITIVE)).powi(2);
    if rcond <= RCOND_TOL {
        return Err(NurbsError::SingularSystem { rcond });
    }

    let mut b = Mat::<f64>::zeros(n, num_rhs);
    for i in 0..n {
        for c in 0..num_rhs {
            b[(i, c)] = rhs_row_major[i * num_rhs + c];
        }
    }

    llt_solve::solve_in_place(mat.as_ref(), b.as_mut(), faer_par, stack);

    let mut out = vec![0.0_f64; n * num_rhs];
    for i in 0..n {
        for c in 0..num_rhs {
            out[i * num_rhs + c] = b[(i, c)];
        }
    }
    Ok(out)
}

pub fn solve_dense_qr_lstsq(
    a_row_major: &[f64],
    m: usize,
    n: usize,
    rhs_row_major: &[f64],
    num_rhs: usize,
    par: LinalgPar,
) -> Result<Vec<f64>, NurbsError> {
    if m < n {
        return Err(NurbsError::InvalidParameters {
            reason: "least-squares system requires at least as many rows as columns",
        });
    }
    if a_row_major.len() != m * n {
        return Err(NurbsError::OutputBufferMismatch {
            expected: m * n,
            actual: a_row_major.len(),
        });
    }
    if rhs_row_major.len() != m * num_rhs {
        return Err(NurbsError::OutputBufferMismatch {
            expected: m * num_rhs,
            actual: rhs_row_major.len(),
        });
    }
    if n == 0 || num_rhs == 0 {
        return Ok(Vec::new());
    }

    let faer_par = par.to_faer()?;
    let mut mat = Mat::<f64>::zeros(m, n);
    for i in 0..m {
        for j in 0..n {
            let v = a_row_major[i * n + j];
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "dense_qr_matrix",
                    index: i * n + j,
                    value: v,
                });
            }
            mat[(i, j)] = v;
        }
    }

    let block_size = qr_factor::recommended_block_size::<f64>(m, n);
    let mut householder = Mat::<f64>::zeros(block_size, n);
    let req_factor =
        qr_factor::qr_in_place_scratch::<f64>(m, n, block_size, faer_par, Spec::default());
    let req_solve =
        qr_solve::solve_lstsq_in_place_scratch::<f64>(m, n, block_size, num_rhs, faer_par);
    let mut mem = MemBuffer::new(req_factor.or(req_solve));
    let stack = MemStack::new(&mut mem);

    qr_factor::qr_in_place(
        mat.as_mut(),
        householder.as_mut(),
        faer_par,
        stack,
        Spec::default(),
    );

    let mut max_diag = 0.0_f64;
    let mut min_diag = f64::INFINITY;
    for i in 0..n {
        let d = mat[(i, i)].abs();
        max_diag = max_diag.max(d);
        min_diag = min_diag.min(d);
    }
    if max_diag == 0.0 || min_diag / max_diag <= RCOND_TOL {
        let rcond = if max_diag == 0.0 {
            0.0
        } else {
            min_diag / max_diag
        };
        return Err(NurbsError::SingularSystem { rcond });
    }

    let mut b = Mat::<f64>::zeros(m, num_rhs);
    for i in 0..m {
        for c in 0..num_rhs {
            b[(i, c)] = rhs_row_major[i * num_rhs + c];
        }
    }

    qr_solve::solve_lstsq_in_place(
        mat.as_ref(),
        householder.as_ref(),
        mat.as_ref(),
        b.as_mut(),
        faer_par,
        stack,
    );

    let mut out = vec![0.0_f64; n * num_rhs];
    for i in 0..n {
        for c in 0..num_rhs {
            out[i * num_rhs + c] = b[(i, c)];
        }
    }
    Ok(out)
}

pub fn symmetric_eigen_dense(
    a_row_major: &[f64],
    n: usize,
    par: LinalgPar,
) -> Result<(Vec<f64>, Vec<f64>), NurbsError> {
    if a_row_major.len() != n * n {
        return Err(NurbsError::OutputBufferMismatch {
            expected: n * n,
            actual: a_row_major.len(),
        });
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let faer_par = par.to_faer()?;
    let mut mat = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let v = a_row_major[i * n + j];
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "symmetric_eigen_matrix",
                    index: i * n + j,
                    value: v,
                });
            }
            mat[(i, j)] = v;
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (mat[(i, j)] + mat[(j, i)]);
            mat[(i, j)] = avg;
            mat[(j, i)] = avg;
        }
    }

    let mut s = Diag::<f64>::zeros(n);
    let mut u = Mat::<f64>::zeros(n, n);
    let req =
        self_adjoint_evd_scratch::<f64>(n, ComputeEigenvectors::Yes, faer_par, Spec::default());
    let mut mem = MemBuffer::new(req);
    let stack = MemStack::new(&mut mem);
    self_adjoint_evd(
        mat.as_ref(),
        s.as_mut(),
        Some(u.as_mut()),
        faer_par,
        stack,
        Spec::default(),
    )
    .map_err(|_| NurbsError::ConvergenceFailure {
        reason: "symmetric_eigen_dense failed to converge",
        iterations: 0,
    })?;

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| s[a].total_cmp(&s[b]));

    let mut eigenvalues = vec![0.0_f64; n];
    for (dst, &src) in order.iter().enumerate() {
        eigenvalues[dst] = s[src];
    }
    let mut eigenvectors = vec![0.0_f64; n * n];
    for i in 0..n {
        for (dst, &src) in order.iter().enumerate() {
            eigenvectors[i * n + dst] = u[(i, src)];
        }
    }
    Ok((eigenvalues, eigenvectors))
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

pub fn svd_dense(
    a_row_major: &[f64],
    m: usize,
    n: usize,
    par: LinalgPar,
) -> Result<SvdFactors, NurbsError> {
    if a_row_major.len() != m * n {
        return Err(NurbsError::OutputBufferMismatch {
            expected: m * n,
            actual: a_row_major.len(),
        });
    }
    let k = m.min(n);
    if k == 0 {
        return Ok(SvdFactors {
            u: Vec::new(),
            s: Vec::new(),
            v: Vec::new(),
            m,
            n,
            k: 0,
        });
    }
    let faer_par = par.to_faer()?;
    let mut mat = Mat::<f64>::zeros(m, n);
    for i in 0..m {
        for j in 0..n {
            let v = a_row_major[i * n + j];
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "svd_matrix",
                    index: i * n + j,
                    value: v,
                });
            }
            mat[(i, j)] = v;
        }
    }

    let mut s = Diag::<f64>::zeros(k);
    let mut u = Mat::<f64>::zeros(m, k);
    let mut v = Mat::<f64>::zeros(n, k);
    let req = svd_scratch::<f64>(
        m,
        n,
        ComputeSvdVectors::Thin,
        ComputeSvdVectors::Thin,
        faer_par,
        Spec::default(),
    );
    let mut mem = MemBuffer::new(req);
    let stack = MemStack::new(&mut mem);
    faer_svd(
        mat.as_ref(),
        s.as_mut(),
        Some(u.as_mut()),
        Some(v.as_mut()),
        faer_par,
        stack,
        Spec::default(),
    )
    .map_err(|_| NurbsError::ConvergenceFailure {
        reason: "svd_dense failed to converge",
        iterations: 0,
    })?;

    let mut u_out = vec![0.0_f64; m * k];
    for i in 0..m {
        for j in 0..k {
            u_out[i * k + j] = u[(i, j)];
        }
    }
    let mut s_out = vec![0.0_f64; k];
    for (i, slot) in s_out.iter_mut().enumerate() {
        *slot = s[i];
    }
    let mut v_out = vec![0.0_f64; n * k];
    for i in 0..n {
        for j in 0..k {
            v_out[i * k + j] = v[(i, j)];
        }
    }
    Ok(SvdFactors {
        u: u_out,
        s: s_out,
        v: v_out,
        m,
        n,
        k,
    })
}

pub fn solve_cyclic_banded(
    band: &BandedMatrix,
    wrapped_entries: &[(usize, usize, f64)],
    rhs: &[f64],
    num_rhs: usize,
) -> Result<Vec<f64>, NurbsError> {
    let n = band.dim();
    if rhs.len() != n * num_rhs {
        return Err(NurbsError::OutputBufferMismatch {
            expected: n * num_rhs,
            actual: rhs.len(),
        });
    }
    if n == 0 || num_rhs == 0 {
        return Ok(Vec::new());
    }

    let mut cols: Vec<usize> = Vec::new();
    for &(row, col, val) in wrapped_entries {
        if row >= n || col >= n {
            return Err(NurbsError::InvalidRange {
                reason: "wrapped cyclic entry index out of bounds",
            });
        }
        if !val.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "cyclic_wrapped_entry",
                index: row * n + col,
                value: val,
            });
        }
        if val != 0.0 {
            cols.push(col);
        }
    }
    cols.sort_unstable();
    cols.dedup();
    let r = cols.len();

    if r == 0 {
        return match BandedLu::factor(band) {
            Ok(lu) => lu.solve_multi(rhs, num_rhs),
            Err(_) => BandedPivLu::factor(band)?.solve_multi(rhs, num_rhs),
        };
    }

    if n <= 2 * r + 4 {
        let mut dense = vec![0.0_f64; n * n];
        for i in 0..n {
            let j_start = i.saturating_sub(band.kl);
            let j_end = (i + band.ku + 1).min(n);
            for j in j_start..j_end {
                dense[i * n + j] = band.get(i, j);
            }
        }
        for &(row, col, val) in wrapped_entries {
            dense[row * n + col] += val;
        }
        return solve_dense_lu(&dense, n, rhs, num_rhs, LinalgPar::Seq);
    }

    let mut u_mat = vec![0.0_f64; n * r];
    for &(row, col, val) in wrapped_entries {
        if val == 0.0 {
            continue;
        }
        let k = cols.binary_search(&col).unwrap();
        u_mat[row * r + k] += val;
    }

    let (y_mat, z_mat) = match BandedLu::factor(band) {
        Ok(lu) => (lu.solve_multi(&u_mat, r)?, lu.solve_multi(rhs, num_rhs)?),
        Err(_) => {
            let plu = BandedPivLu::factor(band)?;
            (plu.solve_multi(&u_mat, r)?, plu.solve_multi(rhs, num_rhs)?)
        }
    };

    let mut cap = vec![0.0_f64; r * r];
    for a in 0..r {
        let row_idx = cols[a];
        for b in 0..r {
            cap[a * r + b] = y_mat[row_idx * r + b];
        }
        cap[a * r + a] += 1.0;
    }

    let mut et_z = vec![0.0_f64; r * num_rhs];
    for a in 0..r {
        let row_idx = cols[a];
        et_z[a * num_rhs..(a + 1) * num_rhs]
            .copy_from_slice(&z_mat[row_idx * num_rhs..(row_idx + 1) * num_rhs]);
    }

    let w_mat = solve_dense_lu(&cap, r, &et_z, num_rhs, LinalgPar::Seq)?;

    let mut x_out = z_mat;
    for i in 0..n {
        for k in 0..r {
            let y_ik = y_mat[i * r + k];
            if y_ik == 0.0 {
                continue;
            }
            for d in 0..num_rhs {
                x_out[i * num_rhs + d] -= y_ik * w_mat[k * num_rhs + d];
            }
        }
    }
    Ok(x_out)
}

pub fn check_schoenberg_whitney(
    params: &[f64],
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Result<(), NurbsError> {
    if num_ctrlpts == 0 {
        return Err(NurbsError::EmptyControlPoints);
    }
    let expected_knots = num_ctrlpts + degree + 1;
    if knots.len() != expected_knots {
        return Err(NurbsError::InvalidKnotVectorLength {
            expected: expected_knots,
            actual: knots.len(),
        });
    }
    if params.len() < num_ctrlpts {
        return Err(NurbsError::InvalidParameters {
            reason: "number of parameters must be at least num_ctrlpts",
        });
    }

    let n = num_ctrlpts - 1;
    let u_min = knots[degree];
    let u_max = knots[num_ctrlpts];
    let clamped_start = knots[0] == u_min;
    let clamped_end = knots[num_ctrlpts + degree] == u_max;

    if params.len() == num_ctrlpts {
        for (i, &u) in params.iter().enumerate() {
            let left = knots[i];
            let right = knots[i + degree + 1];
            let ok = if i == 0 && clamped_start {
                u >= left && u < right
            } else if i == n && clamped_end {
                u > left && u <= right
            } else {
                u > left && u < right
            };
            if !ok {
                return Err(NurbsError::SchoenbergWhitney { index: i });
            }
        }
        return Ok(());
    }

    let mut cursor = 0usize;
    for i in 0..num_ctrlpts {
        let left = knots[i];
        let right = knots[i + degree + 1];
        let mut found = false;
        while cursor < params.len() {
            let u = params[cursor];
            let ok = if i == 0 && clamped_start {
                u >= left && u < right
            } else if i == n && clamped_end {
                u > left && u <= right
            } else {
                u > left && u < right
            };
            cursor += 1;
            if ok {
                found = true;
                break;
            }
            if u >= right {
                return Err(NurbsError::SchoenbergWhitney { index: i });
            }
        }
        if !found {
            return Err(NurbsError::SchoenbergWhitney { index: i });
        }
    }

    Ok(())
}

fn validate_knots_for_assembly(
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Result<(f64, f64), NurbsError> {
    if degree >= num_ctrlpts {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts,
        });
    }
    let expected = num_ctrlpts + degree + 1;
    if knots.len() != expected {
        return Err(NurbsError::InvalidKnotVectorLength {
            expected,
            actual: knots.len(),
        });
    }
    for (idx, &kv) in knots.iter().enumerate() {
        if !kv.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "knots",
                index: idx,
                value: kv,
            });
        }
        if idx > 0 && kv < knots[idx - 1] {
            return Err(NurbsError::NonMonotonicKnotVector {
                index: idx,
                prev: knots[idx - 1],
                next: kv,
            });
        }
    }
    let u_min = knots[degree];
    let u_max = knots[num_ctrlpts];
    if u_max <= u_min {
        return Err(NurbsError::DegenerateDomain {
            start: u_min,
            end: u_max,
        });
    }
    Ok((u_min, u_max))
}

pub fn collocation_banded(
    params: &[f64],
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Result<BandedMatrix, NurbsError> {
    if num_ctrlpts == 0 {
        return Err(NurbsError::EmptyControlPoints);
    }
    if params.len() != num_ctrlpts {
        return Err(NurbsError::OutputBufferMismatch {
            expected: num_ctrlpts,
            actual: params.len(),
        });
    }
    let (u_min, u_max) = validate_knots_for_assembly(knots, degree, num_ctrlpts)?;
    let n = num_ctrlpts - 1;
    let mut kl = 0usize;
    let mut ku = 0usize;
    let mut spans = Vec::with_capacity(num_ctrlpts);
    let mut hint = degree;
    for (row, &u) in params.iter().enumerate() {
        if !u.is_finite() || u < u_min || u > u_max {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
        let span = find_span_from_hint(n, degree, u, knots, hint);
        hint = span;
        let col_start = span - degree;
        if row > col_start {
            kl = kl.max(row - col_start);
        }
        if span > row {
            ku = ku.max(span - row);
        }
        spans.push(span);
    }

    let mut mat = BandedMatrix::new(num_ctrlpts, kl, ku);
    let mut basis = vec![0.0_f64; degree + 1];
    let mut left = vec![0.0_f64; degree + 1];
    let mut right = vec![0.0_f64; degree + 1];
    for (row, (&u, &span)) in params.iter().zip(spans.iter()).enumerate() {
        basis_funs_unchecked(span, u, degree, knots, &mut basis, &mut left, &mut right);
        let col_start = span - degree;
        let off = row * mat.width + (col_start + mat.kl - row);
        mat.data[off..off + degree + 1].copy_from_slice(&basis);
    }
    Ok(mat)
}

pub fn normal_equations_banded(
    params: &[f64],
    point_weights: Option<&[f64]>,
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Result<SymBandedMatrix, NurbsError> {
    if num_ctrlpts == 0 {
        return Err(NurbsError::EmptyControlPoints);
    }
    if let Some(ws) = point_weights {
        if ws.len() != params.len() {
            return Err(NurbsError::InvalidWeightsLength {
                expected: params.len(),
                actual: ws.len(),
            });
        }
    }
    let (u_min, u_max) = validate_knots_for_assembly(knots, degree, num_ctrlpts)?;
    let n = num_ctrlpts - 1;
    let mut ntn = SymBandedMatrix::new(num_ctrlpts, degree);
    let mut basis = vec![0.0_f64; degree + 1];
    let mut left = vec![0.0_f64; degree + 1];
    let mut right = vec![0.0_f64; degree + 1];
    let mut hint = degree;

    for (k, &u) in params.iter().enumerate() {
        let w = match point_weights {
            Some(ws) => {
                let v = ws[k];
                if !v.is_finite() || v < 0.0 {
                    return Err(NurbsError::NonPositiveWeight {
                        index: k,
                        weight: v,
                    });
                }
                v
            }
            None => 1.0,
        };
        if w == 0.0 {
            continue;
        }
        if !u.is_finite() || u < u_min || u > u_max {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
        let span = find_span_from_hint(n, degree, u, knots, hint);
        hint = span;
        basis_funs_unchecked(span, u, degree, knots, &mut basis, &mut left, &mut right);
        let col_start = span - degree;
        for a in 0..=degree {
            let row = col_start + a;
            let wa = w * basis[a];
            let base = row * (ntn.bandwidth + 1);
            for (b, &nb) in basis.iter().enumerate().take(a + 1) {
                ntn.data[base + (a - b)] += wa * nb;
            }
        }
    }
    Ok(ntn)
}

pub fn fairness_matrix_banded(
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Result<SymBandedMatrix, NurbsError> {
    if num_ctrlpts == 0 {
        return Err(NurbsError::EmptyControlPoints);
    }
    let expected_knots = num_ctrlpts + degree + 1;
    if knots.len() != expected_knots {
        return Err(NurbsError::InvalidKnotVectorLength {
            expected: expected_knots,
            actual: knots.len(),
        });
    }
    let mut energy = SymBandedMatrix::new(num_ctrlpts, degree);
    if degree <= 1 {
        return Ok(energy);
    }

    let req_order = degree - 1;
    let sub_panels = req_order.div_ceil(16);
    let gl_order = req_order.min(16);
    let half_rule = gauss_legendre_half_rule(gl_order)?;
    let mut ders = vec![0.0_f64; 3 * (degree + 1)];
    let d2_off = 2 * (degree + 1);

    let accumulate_node = |span: usize,
                           u: f64,
                           w_quad: f64,
                           ders_buf: &mut [f64],
                           out: &mut SymBandedMatrix|
     -> Result<(), NurbsError> {
        let col_start = span - degree;
        ders_basis_funs_into(span, u, degree, 2, knots, ders_buf)?;
        let d2 = &ders_buf[d2_off..d2_off + degree + 1];
        for i in 0..=degree {
            let row = col_start + i;
            let w_di = w_quad * d2[i];
            for (j, &dj) in d2.iter().enumerate().take(i + 1) {
                let col = col_start + j;
                out.add_lower(row, col, w_di * dj)?;
            }
        }
        Ok(())
    };

    for span in degree..num_ctrlpts {
        let a = knots[span];
        let b = knots[span + 1];
        if b <= a {
            continue;
        }
        let panel_len = (b - a) / sub_panels as f64;
        for panel in 0..sub_panels {
            let pa = a + panel as f64 * panel_len;
            let pb = if panel + 1 == sub_panels {
                b
            } else {
                pa + panel_len
            };
            let half = 0.5 * (pb - pa);
            let mid = 0.5 * (pa + pb);

            for &(xi, wi) in half_rule {
                let w_quad = half * wi;
                if xi == 0.0 {
                    accumulate_node(span, mid, w_quad, &mut ders, &mut energy)?;
                } else {
                    let dx = half * xi;
                    accumulate_node(span, mid - dx, w_quad, &mut ders, &mut energy)?;
                    accumulate_node(span, mid + dx, w_quad, &mut ders, &mut energy)?;
                }
            }
        }
    }

    Ok(energy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::knot::generate_uniform;

    #[test]
    fn test_tridiagonal_banded_lu_piv_lu_cholesky_and_faer_dense_solvers() {
        let sub = [1.0, 2.0, -1.0];
        let diag = [4.0, 5.0, 6.0, 3.0];
        let sup = [-1.0, 1.0, 2.0];
        let x_true = [1.0, -2.0, 3.0, 0.5, -1.5, 2.5, 4.0, -0.25];
        let mut rhs = vec![0.0; 8];
        for i in 0..4 {
            for c in 0..2 {
                let mut s = diag[i] * x_true[i * 2 + c];
                if i > 0 {
                    s += sub[i - 1] * x_true[(i - 1) * 2 + c];
                }
                if i + 1 < 4 {
                    s += sup[i] * x_true[(i + 1) * 2 + c];
                }
                rhs[i * 2 + c] = s;
            }
        }
        let x_tri = solve_tridiagonal(&sub, &diag, &sup, &rhs, 2).unwrap();
        for (a, b) in x_tri.iter().zip(x_true.iter()) {
            assert!((a - b).abs() < 1e-13);
        }

        let mut band = BandedMatrix::new(4, 1, 1);
        for i in 0..4 {
            band.set(i, i, diag[i]).unwrap();
            if i > 0 {
                band.set(i, i - 1, sub[i - 1]).unwrap();
            }
            if i + 1 < 4 {
                band.set(i, i + 1, sup[i]).unwrap();
            }
        }
        let lu = BandedLu::factor(&band).unwrap();
        let x_lu = lu.solve_multi(&rhs, 2).unwrap();
        let plu = BandedPivLu::factor(&band).unwrap();
        let x_plu = plu.solve_multi(&rhs, 2).unwrap();
        for i in 0..8 {
            assert!((x_lu[i] - x_true[i]).abs() < 1e-13);
            assert!((x_plu[i] - x_true[i]).abs() < 1e-13);
        }

        let mut zero_pivot_band = BandedMatrix::new(3, 1, 1);
        zero_pivot_band.set(0, 0, 0.0).unwrap();
        zero_pivot_band.set(0, 1, 1.0).unwrap();
        zero_pivot_band.set(1, 0, 1.0).unwrap();
        zero_pivot_band.set(1, 1, 2.0).unwrap();
        zero_pivot_band.set(1, 2, 1.0).unwrap();
        zero_pivot_band.set(2, 1, 1.0).unwrap();
        zero_pivot_band.set(2, 2, 3.0).unwrap();
        assert!(matches!(
            BandedLu::factor(&zero_pivot_band),
            Err(NurbsError::SingularSystem { .. })
        ));
        let rhs3 = [2.0, 8.0, 11.0];
        let x_piv = BandedPivLu::factor(&zero_pivot_band)
            .unwrap()
            .solve_multi(&rhs3, 1)
            .unwrap();
        let check3 = zero_pivot_band.matvec(&x_piv, 1).unwrap();
        for (a, b) in check3.iter().zip(rhs3.iter()) {
            assert!((a - b).abs() < 1e-13);
        }

        let mut sym = SymBandedMatrix::new(4, 2);
        sym.add_lower(0, 0, 6.0).unwrap();
        sym.add_lower(1, 0, 1.0).unwrap();
        sym.add_lower(1, 1, 5.0).unwrap();
        sym.add_lower(2, 0, 0.5).unwrap();
        sym.add_lower(2, 1, 1.2).unwrap();
        sym.add_lower(2, 2, 7.0).unwrap();
        sym.add_lower(3, 1, -0.4).unwrap();
        sym.add_lower(3, 2, 0.8).unwrap();
        sym.add_lower(3, 3, 4.5).unwrap();
        let rhs_sym = sym.matvec(&x_true, 2).unwrap();
        let chol = BandedCholesky::factor(&sym).unwrap();
        let x_chol = chol.solve_multi(&rhs_sym, 2).unwrap();
        for (a, b) in x_chol.iter().zip(x_true.iter()) {
            assert!((a - b).abs() < 1e-13);
        }

        let mut dense = vec![0.0_f64; 16];
        for i in 0..4 {
            for j in 0..4 {
                dense[i * 4 + j] = sym.get(i, j);
            }
        }
        let x_dense_lu = solve_dense_lu(&dense, 4, &rhs_sym, 2, LinalgPar::Seq).unwrap();
        let x_dense_llt = solve_dense_llt(&dense, 4, &rhs_sym, 2, LinalgPar::Seq).unwrap();
        let x_dense_qr = solve_dense_qr_lstsq(&dense, 4, 4, &rhs_sym, 2, LinalgPar::Seq).unwrap();
        for i in 0..8 {
            assert!((x_dense_lu[i] - x_true[i]).abs() < 1e-13);
            assert!((x_dense_llt[i] - x_true[i]).abs() < 1e-13);
            assert!((x_dense_qr[i] - x_true[i]).abs() < 1e-13);
        }
    }

    #[test]
    fn test_fairness_matrix_cubic_exact_and_degree_1_zero() {
        let kv_lin = generate_uniform(1, 4).unwrap();
        let e_lin = fairness_matrix_banded(&kv_lin, 1, 4).unwrap();
        for i in 0..4 {
            for j in 0..4 {
                assert_eq!(e_lin.get(i, j), 0.0);
            }
        }

        let kv_bezier = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let e_bez = fairness_matrix_banded(&kv_bezier, 3, 4).unwrap();
        assert!((e_bez.get(0, 0) - 12.0).abs() < 1e-12);
        assert!((e_bez.get(0, 1) - (-18.0)).abs() < 1e-12);
        assert!((e_bez.get(0, 2) - 0.0).abs() < 1e-12);
        assert!((e_bez.get(0, 3) - 6.0).abs() < 1e-12);
        assert!((e_bez.get(1, 1) - 36.0).abs() < 1e-12);
        assert!((e_bez.get(1, 2) - (-18.0)).abs() < 1e-12);

        let linear_pts = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
        let ep = e_bez.matvec(&linear_pts, 1).unwrap();
        for v in ep {
            assert!(v.abs() < 1e-12);
        }

        let kv_quad = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let e_quad = fairness_matrix_banded(&kv_quad, 2, 3).unwrap();
        assert!((e_quad.get(0, 0) - 4.0).abs() < 1e-12);
        assert!((e_quad.get(0, 1) - (-8.0)).abs() < 1e-12);
        assert!((e_quad.get(0, 2) - 4.0).abs() < 1e-12);
        assert!((e_quad.get(1, 1) - 16.0).abs() < 1e-12);

        let kv_p4 = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 1.0, 1.0, 1.0, 1.0, 1.0];
        let e_p4 = fairness_matrix_banded(&kv_p4, 4, 6).unwrap();
        let grev = crate::knot::greville_abscissae(4, &kv_p4).unwrap();
        let ep4 = e_p4.matvec(&grev, 1).unwrap();
        for v in ep4 {
            assert!(v.abs() < 1e-11);
        }

        let kv_high = generate_uniform(19, 22).unwrap();
        let e_high = fairness_matrix_banded(&kv_high, 19, 22).unwrap();
        let grev_high = crate::knot::greville_abscissae(19, &kv_high).unwrap();
        let ep_high = e_high.matvec(&grev_high, 1).unwrap();
        for v in ep_high {
            assert!(v.abs() < 1e-8);
        }
    }

    #[test]
    fn test_banded_piv_lu_wide_bands_cyclic_woodbury_and_guards() {
        assert!(matches!(
            check_schoenberg_whitney(&[], &[0.0, 1.0], 1, 0),
            Err(NurbsError::EmptyControlPoints)
        ));
        assert!(matches!(
            collocation_banded(&[], &[0.0, 1.0], 1, 0),
            Err(NurbsError::EmptyControlPoints)
        ));
        assert!(matches!(
            normal_equations_banded(&[], None, &[0.0, 1.0], 1, 0),
            Err(NurbsError::EmptyControlPoints)
        ));
        assert!(matches!(
            fairness_matrix_banded(&[0.0, 1.0], 1, 0),
            Err(NurbsError::EmptyControlPoints)
        ));
        assert!(matches!(
            solve_dense_lu(&[1.0], 1, &[1.0], 1, LinalgPar::Threads(0)),
            Err(NurbsError::InvalidParameters { .. })
        ));
        assert!(matches!(
            solve_dense_qr_lstsq(&[1.0, 2.0], 1, 2, &[1.0], 1, LinalgPar::Seq),
            Err(NurbsError::InvalidParameters { .. })
        ));
        assert!(matches!(
            solve_dense_lu(&[1.0, 2.0, 2.0, 4.0], 2, &[1.0, 2.0], 1, LinalgPar::Seq),
            Err(NurbsError::SingularSystem { .. })
        ));
        assert!(matches!(
            solve_dense_llt(&[1.0, 2.0, 2.0, 1.0], 2, &[1.0, 2.0], 1, LinalgPar::Seq),
            Err(NurbsError::SingularSystem { .. })
        ));
        assert!(matches!(
            solve_dense_qr_lstsq(
                &[1.0, 2.0, 2.0, 4.0, 3.0, 6.0],
                3,
                2,
                &[1.0, 2.0, 3.0],
                1,
                LinalgPar::Seq
            ),
            Err(NurbsError::SingularSystem { .. })
        ));

        for &(kl, ku) in &[(2usize, 2usize), (3, 2), (2, 5)] {
            let n = 18usize;
            let mut band = BandedMatrix::new(n, kl, ku);
            let mut dense = vec![0.0_f64; n * n];
            let mut state = 0x9E37_79B9_7F4A_7C15_u64 ^ ((kl as u64) << 8) ^ (ku as u64);
            let mut next_val = || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((state >> 11) as f64) / ((1_u64 << 53) as f64);
                2.0 * u - 1.0
            };
            for i in 0..n {
                let j_start = i.saturating_sub(kl);
                let j_end = (i + ku + 1).min(n);
                for j in j_start..j_end {
                    let mut v = next_val();
                    if i == j && i % 3 == 0 {
                        v = 0.0;
                    } else if i == j {
                        v += 2.0;
                    }
                    band.set(i, j, v).unwrap();
                    dense[i * n + j] = v;
                }
            }
            let x_true: Vec<f64> = (0..(n * 2)).map(|k| ((k % 7) as f64) - 3.0).collect();
            let rhs = band.matvec(&x_true, 2).unwrap();
            let x_piv = BandedPivLu::factor(&band)
                .unwrap()
                .solve_multi(&rhs, 2)
                .unwrap();
            let x_ref = solve_dense_lu(&dense, n, &rhs, 2, LinalgPar::Seq).unwrap();
            for (a, b) in x_piv.iter().zip(x_ref.iter()) {
                assert!((a - b).abs() < 1e-11);
            }
        }

        let n_cyc = 30usize;
        let mut cyc_band = BandedMatrix::new(n_cyc, 1, 1);
        let mut cyc_dense = vec![0.0_f64; n_cyc * n_cyc];
        let mut wrapped = Vec::new();
        for i in 0..n_cyc {
            cyc_band.set(i, i, 4.0).unwrap();
            cyc_dense[i * n_cyc + i] = 4.0;
            let prev = (i + n_cyc - 1) % n_cyc;
            let next = (i + 1) % n_cyc;
            if i > 0 {
                cyc_band.set(i, prev, 1.0).unwrap();
            } else {
                wrapped.push((i, prev, 1.0));
            }
            if i + 1 < n_cyc {
                cyc_band.set(i, next, 1.0).unwrap();
            } else {
                wrapped.push((i, next, 1.0));
            }
            cyc_dense[i * n_cyc + prev] += 1.0;
            cyc_dense[i * n_cyc + next] += 1.0;
        }
        let rhs_cyc: Vec<f64> = (0..n_cyc * 2).map(|k| (k as f64 * 0.3).sin()).collect();
        let x_wb = solve_cyclic_banded(&cyc_band, &wrapped, &rhs_cyc, 2).unwrap();
        let x_ref = solve_dense_lu(&cyc_dense, n_cyc, &rhs_cyc, 2, LinalgPar::Seq).unwrap();
        for (a, b) in x_wb.iter().zip(x_ref.iter()) {
            assert!((a - b).abs() < 1e-12);
        }

        let knots_rep = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0];
        let params_over = [0.0, 0.15, 0.35, 0.5, 0.65, 0.85, 1.0];
        assert!(check_schoenberg_whitney(&params_over, &knots_rep, 3, 6).is_ok());
    }
}
