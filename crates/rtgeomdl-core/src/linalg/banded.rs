use super::dense_faer::solve_dense_lu;
use super::{LinalgPar, PIVOT_TOL};
use crate::error::NurbsError;

#[inline]
fn check_rhs_len(rhs: &[f64], n: usize, num_rhs: usize) -> Result<(), NurbsError> {
    let expected = n * num_rhs;
    if rhs.len() != expected {
        return Err(NurbsError::OutputBufferMismatch {
            expected,
            actual: rhs.len(),
        });
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct BandedMatrix {
    n: usize,
    pub(super) kl: usize,
    ku: usize,
    pub(super) width: usize,
    pub(super) data: Vec<f64>,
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

    #[cfg(test)]
    pub fn matvec(&self, x: &[f64], num_rhs: usize) -> Result<Vec<f64>, NurbsError> {
        check_rhs_len(x, self.n, num_rhs)?;
        let mut out = vec![0.0_f64; self.n * num_rhs];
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
    pub(super) bandwidth: usize,
    pub(super) data: Vec<f64>,
}

impl SymBandedMatrix {
    pub fn new(n: usize, bandwidth: usize) -> Self {
        Self {
            n,
            bandwidth,
            data: vec![0.0_f64; n * (bandwidth + 1)],
        }
    }

    pub(crate) fn try_new(n: usize, bandwidth: usize) -> Result<Self, NurbsError> {
        const MAX_BANDED_ELEMS: usize = 64_000_000;
        let len = bandwidth
            .checked_add(1)
            .and_then(|w| n.checked_mul(w))
            .ok_or(NurbsError::InvalidRange {
                reason: "symmetric banded matrix size overflows usize",
            })?;
        if len > MAX_BANDED_ELEMS {
            return Err(NurbsError::InvalidRange {
                reason: "symmetric banded matrix size exceeds available memory",
            });
        }
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| NurbsError::InvalidRange {
                reason: "symmetric banded matrix size exceeds available memory",
            })?;
        data.resize(len, 0.0_f64);
        Ok(Self { n, bandwidth, data })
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

    #[inline(always)]
    pub(crate) fn add_lower_unchecked(&mut self, row: usize, col: usize, val: f64) {
        debug_assert!(row < self.n && col <= row && row - col <= self.bandwidth);
        self.data[row * (self.bandwidth + 1) + (row - col)] += val;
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
        check_rhs_len(x, self.n, num_rhs)?;
        let mut out = vec![0.0_f64; self.n * num_rhs];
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
    check_rhs_len(rhs, n, num_rhs)?;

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

    let mut rhs_scale = 0.0_f64;
    for (idx, &v) in rhs.iter().enumerate() {
        if !v.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "tridiagonal_rhs",
                index: idx,
                value: v,
            });
        }
        rhs_scale = rhs_scale.max(v.abs());
    }
    if rhs_scale == 0.0 {
        return Ok(vec![0.0_f64; n * num_rhs]);
    }

    let mut s_diag = vec![0.0_f64; n];
    let mut s_sub = vec![0.0_f64; expected_off];
    let mut s_sup = vec![0.0_f64; expected_off];
    for (dst, &v) in s_diag.iter_mut().zip(diag.iter()) {
        *dst = v / scale;
    }
    for (dst, &v) in s_sub.iter_mut().zip(sub.iter()) {
        *dst = v / scale;
    }
    for (dst, &v) in s_sup.iter_mut().zip(sup.iter()) {
        *dst = v / scale;
    }
    let mut s_rhs = vec![0.0_f64; n * num_rhs];
    for (dst, &v) in s_rhs.iter_mut().zip(rhs.iter()) {
        *dst = v / rhs_scale;
    }

    let thomas_pivot_guard = 1e-6_f64;
    let mut c_prime = vec![0.0_f64; n];
    let mut x = s_rhs.clone();
    let mut use_pivoted = false;

    let mut beta = s_diag[0];
    if !beta.is_finite() || beta.abs() <= thomas_pivot_guard {
        use_pivoted = true;
    } else {
        let inv_beta0 = 1.0 / beta;
        for val in x.iter_mut().take(num_rhs) {
            *val *= inv_beta0;
        }
        for i in 1..n {
            c_prime[i - 1] = s_sup[i - 1] / beta;
            beta = s_diag[i] - s_sub[i - 1] * c_prime[i - 1];
            if !beta.is_finite() || beta.abs() <= thomas_pivot_guard {
                use_pivoted = true;
                break;
            }
            let inv_beta = 1.0 / beta;
            let a_i = s_sub[i - 1];
            for c in 0..num_rhs {
                let prev = x[(i - 1) * num_rhs + c];
                let cur = x[i * num_rhs + c];
                x[i * num_rhs + c] = (cur - a_i * prev) * inv_beta;
            }
        }
    }

    if use_pivoted {
        let mut mat = BandedMatrix::new(n, 1, 1);
        for i in 0..n {
            mat.set(i, i, s_diag[i])?;
            if i + 1 < n {
                mat.set(i, i + 1, s_sup[i])?;
                mat.set(i + 1, i, s_sub[i])?;
            }
        }
        let plu = BandedPivLu::factor(&mat)?;
        x = plu.solve_multi(&s_rhs, num_rhs)?;
    } else {
        for i in (0..n.saturating_sub(1)).rev() {
            let cp = c_prime[i];
            for c in 0..num_rhs {
                let next = x[(i + 1) * num_rhs + c];
                x[i * num_rhs + c] -= cp * next;
            }
        }
    }

    let ratio = rhs_scale / scale;
    for val in x.iter_mut() {
        let scaled = if ratio.is_finite() {
            *val * ratio
        } else {
            (*val * rhs_scale) / scale
        };
        if !scaled.is_finite() {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
        }
        *val = scaled;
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
        check_rhs_len(rhs, self.n, num_rhs)?;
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

    #[cfg(feature = "diff")]
    pub fn solve_transpose_multi(
        &self,
        rhs: &[f64],
        num_rhs: usize,
    ) -> Result<Vec<f64>, NurbsError> {
        check_rhs_len(rhs, self.n, num_rhs)?;
        if self.n == 0 || num_rhs == 0 {
            return Ok(Vec::new());
        }
        let mut x = rhs.to_vec();

        for i in 0..self.n {
            let inv_diag = 1.0 / self.lu[i * self.width + self.kl];
            for c in 0..num_rhs {
                x[i * num_rhs + c] *= inv_diag;
            }
            let j_end = (i + self.ku + 1).min(self.n);
            for j in (i + 1)..j_end {
                let u_ij = self.lu[i * self.width + (j + self.kl - i)];
                if u_ij != 0.0 {
                    for c in 0..num_rhs {
                        let xi = x[i * num_rhs + c];
                        x[j * num_rhs + c] -= u_ij * xi;
                    }
                }
            }
        }

        for i in (0..self.n).rev() {
            let k_start = i.saturating_sub(self.kl);
            for k in k_start..i {
                let l_ik = self.lu[i * self.width + (k + self.kl - i)];
                if l_ik != 0.0 {
                    for c in 0..num_rhs {
                        let xi = x[i * num_rhs + c];
                        x[k * num_rhs + c] -= l_ik * xi;
                    }
                }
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
        check_rhs_len(rhs, self.n, num_rhs)?;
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
            let j_off = j * stride;
            let mut sum = matrix.data[j_off];
            let d_max = j.min(k);
            for &v in &l[j_off + 1..j_off + 1 + d_max] {
                sum -= v * v;
            }
            if !sum.is_finite() || sum <= pivot_eps {
                return Err(NurbsError::SingularSystem {
                    rcond: (sum.max(0.0) / max_diag).sqrt(),
                });
            }
            let l_jj = sum.sqrt();
            l[j_off] = l_jj;
            let inv_jj = 1.0 / l_jj;

            let i_end = (j + k + 1).min(n);
            for i in (j + 1)..i_end {
                let shift = i - j;
                let i_off = i * stride;
                let mut s = matrix.data[i_off + shift];
                let cnt = j.min(k - shift);
                if cnt > 0 {
                    let l_i = &l[i_off + shift + 1..i_off + shift + 1 + cnt];
                    let l_j = &l[j_off + 1..j_off + 1 + cnt];
                    for (&a, &b) in l_i.iter().zip(l_j.iter()) {
                        s -= a * b;
                    }
                }
                l[i_off + shift] = s * inv_jj;
            }
        }

        Ok(Self { n, bandwidth: k, l })
    }

    pub fn solve_multi(&self, rhs: &[f64], num_rhs: usize) -> Result<Vec<f64>, NurbsError> {
        check_rhs_len(rhs, self.n, num_rhs)?;
        if self.n == 0 || num_rhs == 0 {
            return Ok(Vec::new());
        }
        let stride = self.bandwidth + 1;
        let mut x = rhs.to_vec();

        if num_rhs == 1 {
            for i in 0..self.n {
                let i_off = i * stride;
                let d_max = i.min(self.bandwidth);
                let mut acc = x[i];
                for d in 1..=d_max {
                    acc -= self.l[i_off + d] * x[i - d];
                }
                x[i] = acc / self.l[i_off];
            }
            for i in (0..self.n).rev() {
                let j_end = (i + self.bandwidth + 1).min(self.n);
                let mut acc = x[i];
                for (off, &xj) in x[i + 1..j_end].iter().enumerate() {
                    let j = i + 1 + off;
                    acc -= self.l[j * stride + (j - i)] * xj;
                }
                x[i] = acc / self.l[i * stride];
            }
            return Ok(x);
        }

        for i in 0..self.n {
            let j_start = i.saturating_sub(self.bandwidth);
            let (before, rest) = x.split_at_mut(i * num_rhs);
            let x_i = &mut rest[..num_rhs];
            for j in j_start..i {
                let l_ij = self.l[i * stride + (i - j)];
                if l_ij != 0.0 {
                    let x_j = &before[j * num_rhs..(j + 1) * num_rhs];
                    for (dst, &xj) in x_i.iter_mut().zip(x_j.iter()) {
                        *dst -= l_ij * xj;
                    }
                }
            }
            let inv_diag = 1.0 / self.l[i * stride];
            for dst in x_i.iter_mut() {
                *dst *= inv_diag;
            }
        }

        for i in (0..self.n).rev() {
            let j_end = (i + self.bandwidth + 1).min(self.n);
            let (head, after) = x.split_at_mut((i + 1) * num_rhs);
            let x_i = &mut head[i * num_rhs..(i + 1) * num_rhs];
            for j in (i + 1)..j_end {
                let l_ji = self.l[j * stride + (j - i)];
                if l_ji != 0.0 {
                    let off = (j - i - 1) * num_rhs;
                    let x_j = &after[off..off + num_rhs];
                    for (dst, &xj) in x_i.iter_mut().zip(x_j.iter()) {
                        *dst -= l_ji * xj;
                    }
                }
            }
            let inv_diag = 1.0 / self.l[i * stride];
            for dst in x_i.iter_mut() {
                *dst *= inv_diag;
            }
        }

        Ok(x)
    }
}

pub fn solve_cyclic_banded(
    band: &BandedMatrix,
    wrapped_entries: &[(usize, usize, f64)],
    rhs: &[f64],
    num_rhs: usize,
) -> Result<Vec<f64>, NurbsError> {
    let n = band.dim();
    check_rhs_len(rhs, n, num_rhs)?;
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

    let solve_dense_cyclic = || -> Result<Vec<f64>, NurbsError> {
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
        solve_dense_lu(&dense, n, rhs, num_rhs, LinalgPar::Seq)
    };

    if n <= 2 * r + 4 {
        return solve_dense_cyclic();
    }

    let mut u_mat = vec![0.0_f64; n * r];
    for &(row, col, val) in wrapped_entries {
        if val == 0.0 {
            continue;
        }
        let k = cols.binary_search(&col).unwrap();
        u_mat[row * r + k] += val;
    }

    let woodbury = (|| -> Result<Vec<f64>, NurbsError> {
        let (y_mat, z_mat) = match BandedLu::factor(band) {
            Ok(lu) => (lu.solve_multi(&u_mat, r)?, lu.solve_multi(rhs, num_rhs)?),
            Err(_) => {
                let plu = BandedPivLu::factor(band)?;
                (plu.solve_multi(&u_mat, r)?, plu.solve_multi(rhs, num_rhs)?)
            }
        };

        let y_max = y_mat.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if !y_max.is_finite() || (n <= 2048 && y_max > 1e8) {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
        }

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
    })();

    match woodbury {
        Ok(sol) => Ok(sol),
        Err(err) if n <= 2048 => solve_dense_cyclic().or(Err(err)),
        Err(err) => Err(err),
    }
}
