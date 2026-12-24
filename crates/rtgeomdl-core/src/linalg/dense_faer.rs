use super::{LinalgPar, SvdFactors, RCOND_TOL};
use crate::error::NurbsError;
use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::{factor as llt_factor, solve as llt_solve};
use faer::linalg::evd::{self_adjoint_evd, self_adjoint_evd_scratch, ComputeEigenvectors};
#[cfg(feature = "diff")]
use faer::linalg::householder::{
    apply_block_householder_sequence_on_the_left_in_place_scratch,
    apply_block_householder_sequence_on_the_left_in_place_with_conj,
};
use faer::linalg::lu::partial_pivoting::{factor as plu_factor, solve as plu_solve};
use faer::linalg::qr::no_pivoting::{factor as qr_factor, solve as qr_solve};
use faer::linalg::svd::{svd as faer_svd, svd_scratch, ComputeSvdVectors};
#[cfg(feature = "diff")]
use faer::Conj;
use faer::{Mat, Par, Spec};

#[inline]
pub(super) fn to_faer_par(par: LinalgPar) -> Result<Par, NurbsError> {
    match par {
        LinalgPar::Seq => Ok(Par::Seq),
        #[cfg(all(test, feature = "parallel"))]
        LinalgPar::Threads(0) => Err(NurbsError::InvalidParameters {
            reason: "LinalgPar::Threads must be at least 1",
        }),
        #[cfg(all(test, feature = "parallel"))]
        LinalgPar::Threads(n) => Ok(Par::rayon(n)),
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

    let faer_par = to_faer_par(par)?;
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

    let faer_par = to_faer_par(par)?;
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

/// Solve a full-row-rank equality system for the minimum Euclidean norm.
/// Row equilibration preserves the feasible set and avoids squaring the
/// dynamic range of derivative constraints.
pub(crate) fn solve_dense_minimum_norm(
    matrix: &mut [f64],
    n: usize,
    rhs: &mut [f64],
    num_rhs: usize,
    par: LinalgPar,
) -> Result<Vec<f64>, NurbsError> {
    debug_assert_eq!(matrix.len() % n, 0);
    let m = matrix.len() / n;
    debug_assert!(0 < m && m <= n);
    debug_assert_eq!(rhs.len(), m * num_rhs);
    let singular = || NurbsError::SingularSystem { rcond: 0.0 };
    for (row, targets) in matrix
        .chunks_exact_mut(n)
        .zip(rhs.chunks_exact_mut(num_rhs))
    {
        let mut scale = 0.0_f64;
        for &v in row.iter() {
            if !v.is_finite() {
                return Err(singular());
            }
            scale = scale.max(v.abs());
        }
        if scale == 0.0 {
            return Err(singular());
        }
        for v in row {
            *v /= scale;
        }
        for t in targets {
            *t /= scale;
            if !t.is_finite() {
                return Err(singular());
            }
        }
    }
    let factors = svd_dense(matrix, m, n, par)?;
    let rcond = factors.s[m - 1] / factors.s[0];
    if !rcond.is_finite() || rcond <= RCOND_TOL {
        return Err(NurbsError::SingularSystem { rcond });
    }

    let mut solution = vec![0.0; n * num_rhs];
    for (mode, &singular_value) in factors.s.iter().enumerate() {
        for c in 0..num_rhs {
            let projection: f64 = (0..m)
                .map(|i| factors.u[i * m + mode] * rhs[i * num_rhs + c])
                .sum();
            let coefficient = projection / singular_value;
            for j in 0..n {
                solution[j * num_rhs + c] += factors.v[j * m + mode] * coefficient;
            }
        }
    }
    Ok(solution)
}

/// Solve an overdetermined least-squares system by unpivoted QR.
/// The diagonal ratio is a pivot diagnostic and can depend on column order.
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

    let faer_par = to_faer_par(par)?;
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

fn solve_rtr_multi(
    r_upper: &[f64],
    n: usize,
    rhs_row_major: &[f64],
    num_rhs: usize,
) -> Result<Vec<f64>, NurbsError> {
    if rhs_row_major.len() != n * num_rhs {
        return Err(NurbsError::OutputBufferMismatch {
            expected: n * num_rhs,
            actual: rhs_row_major.len(),
        });
    }
    if n == 0 || num_rhs == 0 {
        return Ok(Vec::new());
    }
    let mut x = rhs_row_major.to_vec();
    for i in 0..n {
        let diag = r_upper[i * n + i];
        for c in 0..num_rhs {
            let mut acc = x[i * num_rhs + c];
            for k in 0..i {
                acc -= r_upper[k * n + i] * x[k * num_rhs + c];
            }
            x[i * num_rhs + c] = acc / diag;
        }
    }
    for i in (0..n).rev() {
        let diag = r_upper[i * n + i];
        for c in 0..num_rhs {
            let mut acc = x[i * num_rhs + c];
            for k in (i + 1)..n {
                acc -= r_upper[i * n + k] * x[k * num_rhs + c];
            }
            x[i * num_rhs + c] = acc / diag;
        }
    }
    Ok(x)
}

#[derive(Debug, Clone)]
pub(crate) struct DenseQrNormal {
    n: usize,
    r_upper: Vec<f64>,
}

impl DenseQrNormal {
    pub(crate) fn factor_and_solve(
        a_row_major: &[f64],
        m: usize,
        n: usize,
        rhs_row_major: &[f64],
        num_rhs: usize,
        par: LinalgPar,
    ) -> Result<(Vec<f64>, Self), NurbsError> {
        if m < n {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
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
            return Ok((
                Vec::new(),
                Self {
                    n: 0,
                    r_upper: Vec::new(),
                },
            ));
        }

        let faer_par = to_faer_par(par)?;
        let mut mat = Mat::<f64>::zeros(m, n);
        for i in 0..m {
            for j in 0..n {
                let v = a_row_major[i * n + j];
                if !v.is_finite() {
                    return Err(NurbsError::NonFiniteValue {
                        context: "dense_qr_normal_matrix",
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

        let mut r_upper = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in i..n {
                r_upper[i * n + j] = mat[(i, j)];
            }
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
        Ok((out, Self { n, r_upper }))
    }

    pub(crate) fn solve_normal_multi(
        &self,
        rhs_row_major: &[f64],
        num_rhs: usize,
    ) -> Result<Vec<f64>, NurbsError> {
        solve_rtr_multi(&self.r_upper, self.n, rhs_row_major, num_rhs)
    }
}

#[cfg(feature = "diff")]
#[derive(Debug, Clone)]
pub(crate) struct ThinQrPlan {
    m: usize,
    n: usize,
    q_thin: Vec<f64>,
    r_upper: Vec<f64>,
}

#[cfg(feature = "diff")]
impl ThinQrPlan {
    pub(crate) fn factor(
        a_row_major: &[f64],
        m: usize,
        n: usize,
        par: LinalgPar,
    ) -> Result<Self, NurbsError> {
        if m < n {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
        }
        if a_row_major.len() != m * n {
            return Err(NurbsError::OutputBufferMismatch {
                expected: m * n,
                actual: a_row_major.len(),
            });
        }
        if n == 0 {
            return Ok(Self {
                m,
                n: 0,
                q_thin: Vec::new(),
                r_upper: Vec::new(),
            });
        }

        let faer_par = to_faer_par(par)?;
        let mut mat = Mat::<f64>::zeros(m, n);
        for i in 0..m {
            for j in 0..n {
                let v = a_row_major[i * n + j];
                if !v.is_finite() {
                    return Err(NurbsError::NonFiniteValue {
                        context: "thin_qr_matrix",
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
        let req_apply =
            apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(m, block_size, n);
        let mut mem = MemBuffer::new(req_factor.or(req_apply));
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

        let mut r_upper = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in i..n {
                r_upper[i * n + j] = mat[(i, j)];
            }
        }

        let mut q_mat = Mat::<f64>::zeros(m, n);
        for i in 0..n {
            q_mat[(i, i)] = 1.0;
        }
        apply_block_householder_sequence_on_the_left_in_place_with_conj(
            mat.as_ref(),
            householder.as_ref(),
            Conj::No,
            q_mat.as_mut(),
            faer_par,
            stack,
        );

        let mut q_thin = vec![0.0_f64; m * n];
        for i in 0..m {
            for j in 0..n {
                q_thin[i * n + j] = q_mat[(i, j)];
            }
        }

        Ok(Self {
            m,
            n,
            q_thin,
            r_upper,
        })
    }

    pub(crate) fn solve_lstsq(
        &self,
        b_row_major: &[f64],
        num_rhs: usize,
    ) -> Result<Vec<f64>, NurbsError> {
        if b_row_major.len() != self.m * num_rhs {
            return Err(NurbsError::OutputBufferMismatch {
                expected: self.m * num_rhs,
                actual: b_row_major.len(),
            });
        }
        if self.n == 0 || num_rhs == 0 {
            return Ok(Vec::new());
        }
        let m = self.m;
        let n = self.n;
        let mut y = vec![0.0_f64; n * num_rhs];
        for i in 0..m {
            let q_row = &self.q_thin[i * n..(i + 1) * n];
            let b_row = &b_row_major[i * num_rhs..(i + 1) * num_rhs];
            for j in 0..n {
                let qij = q_row[j];
                if qij != 0.0 {
                    let y_row = &mut y[j * num_rhs..(j + 1) * num_rhs];
                    for (dst, &src) in y_row.iter_mut().zip(b_row.iter()) {
                        *dst += qij * src;
                    }
                }
            }
        }
        for i in (0..n).rev() {
            let diag = self.r_upper[i * n + i];
            for c in 0..num_rhs {
                let mut acc = y[i * num_rhs + c];
                for k in (i + 1)..n {
                    acc -= self.r_upper[i * n + k] * y[k * num_rhs + c];
                }
                y[i * num_rhs + c] = acc / diag;
            }
        }
        Ok(y)
    }

    pub(crate) fn solve_normal_multi(
        &self,
        rhs_row_major: &[f64],
        num_rhs: usize,
    ) -> Result<Vec<f64>, NurbsError> {
        solve_rtr_multi(&self.r_upper, self.n, rhs_row_major, num_rhs)
    }

    pub(crate) fn apply_q_inv_rt(
        &self,
        g_row_major: &[f64],
        num_rhs: usize,
    ) -> Result<Vec<f64>, NurbsError> {
        if g_row_major.len() != self.n * num_rhs {
            return Err(NurbsError::OutputBufferMismatch {
                expected: self.n * num_rhs,
                actual: g_row_major.len(),
            });
        }
        if self.n == 0 || num_rhs == 0 {
            return Ok(vec![0.0_f64; self.m * num_rhs]);
        }
        let m = self.m;
        let n = self.n;
        let mut z = g_row_major.to_vec();
        for i in 0..n {
            let diag = self.r_upper[i * n + i];
            for c in 0..num_rhs {
                let mut acc = z[i * num_rhs + c];
                for k in 0..i {
                    acc -= self.r_upper[k * n + i] * z[k * num_rhs + c];
                }
                z[i * num_rhs + c] = acc / diag;
            }
        }
        let mut out = vec![0.0_f64; m * num_rhs];
        for i in 0..m {
            let q_row = &self.q_thin[i * n..(i + 1) * n];
            let out_row = &mut out[i * num_rhs..(i + 1) * num_rhs];
            for j in 0..n {
                let qij = q_row[j];
                if qij != 0.0 {
                    let z_row = &z[j * num_rhs..(j + 1) * num_rhs];
                    for (dst, &src) in out_row.iter_mut().zip(z_row.iter()) {
                        *dst += qij * src;
                    }
                }
            }
        }
        Ok(out)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_dense_constrained_qr(
    a_row_major: &[f64],
    m: usize,
    n: usize,
    b_row_major: &[f64],
    c_row_major: &[f64],
    k: usize,
    t_row_major: &[f64],
    num_rhs: usize,
    par: LinalgPar,
) -> Result<Vec<f64>, NurbsError> {
    if k == 0 {
        return solve_dense_qr_lstsq(a_row_major, m, n, b_row_major, num_rhs, par);
    }
    if k > n {
        return Err(NurbsError::SingularSystem { rcond: 0.0 });
    }
    let faer_par = to_faer_par(par)?;
    let mut c_mat = Mat::<f64>::zeros(k, n);
    for i in 0..k {
        for j in 0..n {
            let v = c_row_major[i * n + j];
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "constrained_qr_constraint",
                    index: i * n + j,
                    value: v,
                });
            }
            c_mat[(i, j)] = v;
        }
    }

    let mut s = Diag::<f64>::zeros(k);
    let mut u = Mat::<f64>::zeros(k, k);
    let mut v = Mat::<f64>::zeros(n, n);
    let req = svd_scratch::<f64>(
        k,
        n,
        ComputeSvdVectors::Full,
        ComputeSvdVectors::Full,
        faer_par,
        Spec::default(),
    );
    let mut mem = MemBuffer::new(req);
    let stack = MemStack::new(&mut mem);
    faer_svd(
        c_mat.as_ref(),
        s.as_mut(),
        Some(u.as_mut()),
        Some(v.as_mut()),
        faer_par,
        stack,
        Spec::default(),
    )
    .map_err(|_| NurbsError::SingularSystem { rcond: 0.0 })?;

    let s_max = s[0].abs();
    let s_min = s[k - 1].abs();
    if s_max == 0.0 || s_min / s_max <= RCOND_TOL {
        return Err(NurbsError::SingularSystem {
            rcond: if s_max == 0.0 { 0.0 } else { s_min / s_max },
        });
    }

    let mut ut_t = vec![0.0_f64; k * num_rhs];
    for r in 0..k {
        let inv_sr = 1.0 / s[r];
        for c in 0..num_rhs {
            let mut sum = 0.0;
            for i in 0..k {
                sum += u[(i, r)] * t_row_major[i * num_rhs + c];
            }
            ut_t[r * num_rhs + c] = sum * inv_sr;
        }
    }

    let mut p0 = vec![0.0_f64; n * num_rhs];
    for j in 0..n {
        for c in 0..num_rhs {
            let mut sum = 0.0;
            for r in 0..k {
                sum += v[(j, r)] * ut_t[r * num_rhs + c];
            }
            p0[j * num_rhs + c] = sum;
        }
    }

    let null_dim = n - k;
    if null_dim == 0 {
        return Ok(p0);
    }

    let mut az = vec![0.0_f64; m * null_dim];
    for i in 0..m {
        let a_row = &a_row_major[i * n..(i + 1) * n];
        for col in 0..null_dim {
            let mut sum = 0.0;
            for (j, &a_ij) in a_row.iter().enumerate() {
                sum += a_ij * v[(j, k + col)];
            }
            az[i * null_dim + col] = sum;
        }
    }

    let mut rhs_red = vec![0.0_f64; m * num_rhs];
    for i in 0..m {
        let a_row = &a_row_major[i * n..(i + 1) * n];
        for c in 0..num_rhs {
            let mut ap0 = 0.0;
            for (j, &a_ij) in a_row.iter().enumerate() {
                ap0 += a_ij * p0[j * num_rhs + c];
            }
            rhs_red[i * num_rhs + c] = b_row_major[i * num_rhs + c] - ap0;
        }
    }

    let y = solve_dense_qr_lstsq(&az, m, null_dim, &rhs_red, num_rhs, par)?;
    let mut sol = p0;
    for j in 0..n {
        for c in 0..num_rhs {
            let mut sum = 0.0;
            for col in 0..null_dim {
                sum += v[(j, k + col)] * y[col * num_rhs + c];
            }
            sol[j * num_rhs + c] += sum;
        }
    }
    Ok(sol)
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
    let faer_par = to_faer_par(par)?;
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

pub(crate) fn svd_dense(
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
    let faer_par = to_faer_par(par)?;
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
