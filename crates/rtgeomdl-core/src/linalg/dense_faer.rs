#[cfg(test)]
use super::SvdFactors;
use super::{LinalgPar, RCOND_TOL};
use crate::error::NurbsError;
use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::{factor as llt_factor, solve as llt_solve};
use faer::linalg::evd::{self_adjoint_evd, self_adjoint_evd_scratch, ComputeEigenvectors};
use faer::linalg::lu::partial_pivoting::{factor as plu_factor, solve as plu_solve};
use faer::linalg::qr::no_pivoting::{factor as qr_factor, solve as qr_solve};
#[cfg(test)]
use faer::linalg::svd::{svd as faer_svd, svd_scratch, ComputeSvdVectors};
use faer::{Mat, Par, Spec};

#[inline]
fn to_faer_par(par: LinalgPar) -> Result<Par, NurbsError> {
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

#[cfg(test)]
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
