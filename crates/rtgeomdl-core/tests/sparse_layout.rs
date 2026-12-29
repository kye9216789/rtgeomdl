#![forbid(unsafe_code)]

use rtgeomdl_core::{
    basis_funs, basis_matrix_csr, find_span, generate_uniform, hodograph_matrix_csr, CsrMatrix,
    NurbsCurve, NurbsError, NurbsSurface,
};

fn check_layout(matrix: &CsrMatrix) {
    let (data, indices, indptr) = matrix.as_csr_slices();
    assert!(std::ptr::eq(data, matrix.data.as_slice()));
    assert!(std::ptr::eq(indices, matrix.indices.as_slice()));
    assert!(std::ptr::eq(indptr, matrix.indptr.as_slice()));

    let mut dense = vec![0.0; matrix.nrows * matrix.ncols];
    for r in 0..matrix.nrows {
        for k in indptr[r]..indptr[r + 1] {
            dense[r * matrix.ncols + indices[k]] += data[k];
        }
    }

    let mut values = vec![f64::NAN; data.len()];
    let mut rows = vec![usize::MAX; data.len()];
    let mut colptr = vec![usize::MAX; matrix.ncols + 1];
    let mut cursor = vec![usize::MAX; matrix.ncols];
    matrix
        .write_csc_into(&mut values, &mut rows, &mut colptr, &mut cursor)
        .unwrap();
    assert_eq!(colptr[0], 0);
    assert_eq!(colptr[matrix.ncols], data.len());
    assert_eq!(cursor, colptr[1..]);
    let mut reconstructed = vec![0.0; dense.len()];
    for c in 0..matrix.ncols {
        let range = colptr[c]..colptr[c + 1];
        assert!(rows[range.clone()].is_sorted());
        for k in range {
            reconstructed[rows[k] * matrix.ncols + c] += values[k];
        }
    }
    assert_eq!(reconstructed, dense);
}

#[test]
fn rectangular_basis_and_hodograph() {
    let knots = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0];
    let params = [0.0, 0.125, 0.5, 0.75, 1.0];
    for order in 0..=2 {
        check_layout(&basis_matrix_csr(&knots, 2, &params, order).unwrap());
    }
    for order in 1..=2 {
        check_layout(&hodograph_matrix_csr(&knots, 2, order).unwrap());
    }
}

#[test]
fn rectangular_polynomial_and_rational_curve_and_surface() {
    let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let curve =
        NurbsCurve::new(2, 2, vec![0.0; 6], knots.clone(), Some(vec![1.0, 2.0, 0.5])).unwrap();
    let surface = NurbsSurface::new(
        2,
        1,
        3,
        2,
        3,
        vec![0.0; 18],
        knots,
        vec![0.0, 0.0, 1.0, 1.0],
        Some(vec![1.0, 2.0, 0.5, 3.0, 1.0, 1.25]),
    )
    .unwrap();
    let us = [0.0, 0.25, 0.6, 1.0];
    let vs = [0.5, 1.0, 0.125, 0.0];
    let (u, v) = surface.basis_matrices_csr(&us, &vs, 1, 0).unwrap();
    check_layout(&u);
    check_layout(&v);
    for rational in [false, true] {
        for order in 0..=1 {
            check_layout(&curve.basis_matrix_csr(&us, order, rational).unwrap());
            check_layout(
                &surface
                    .basis_matrix_csr(&us, &vs, order, order, rational)
                    .unwrap(),
            );
        }
    }
}

#[test]
fn empty_dimensions_and_empty_storage() {
    for (nrows, ncols) in [(0, 0), (0, 4), (3, 0), (3, 4)] {
        check_layout(&CsrMatrix {
            data: vec![],
            indices: vec![],
            indptr: vec![0; nrows + 1],
            nrows,
            ncols,
        });
    }
}

fn unsorted_matrix() -> CsrMatrix {
    CsrMatrix {
        data: vec![2.0, 0.0, -3.0, -0.0, 5.0],
        indices: vec![2, 0, 2, 2, 0],
        indptr: vec![0, 3, 3, 5],
        nrows: 3,
        ncols: 4,
    }
}

#[test]
fn stable_duplicates_signed_zeros_and_empty_columns() {
    let matrix = unsorted_matrix();
    check_layout(&matrix);
    let mut values = [f64::NAN; 5];
    let mut rows = [usize::MAX; 5];
    let mut colptr = [usize::MAX; 5];
    let mut cursor = [usize::MAX; 4];
    matrix
        .write_csc_into(&mut values, &mut rows, &mut colptr, &mut cursor)
        .unwrap();
    assert_eq!(colptr, [0, 2, 2, 5, 5]);
    assert_eq!(cursor, [2, 2, 5, 5]);
    assert_eq!(rows, [0, 2, 0, 0, 2]);
    assert_eq!(
        values.map(f64::to_bits),
        [0.0, 5.0, 2.0, -3.0, -0.0].map(f64::to_bits)
    );
}

fn check_untouched(matrix: &CsrMatrix, lengths: [usize; 4]) {
    let mut values = vec![-123.5; lengths[0]];
    let mut rows = vec![101; lengths[1]];
    let mut colptr = vec![102; lengths[2]];
    let mut cursor = vec![103; lengths[3]];
    assert!(matrix
        .write_csc_into(&mut values, &mut rows, &mut colptr, &mut cursor)
        .is_err());
    assert_eq!(values, vec![-123.5; lengths[0]]);
    assert_eq!(rows, vec![101; lengths[1]]);
    assert_eq!(colptr, vec![102; lengths[2]]);
    assert_eq!(cursor, vec![103; lengths[3]]);
}

#[test]
fn malformed_csr_preserves_all_buffers() {
    for indptr in [
        vec![],
        vec![0, 3, 5],
        vec![0, 3, 3, 5, 5],
        vec![1, 3, 3, 5],
        vec![0, 4, 3, 5],
        vec![0, 3, 3, 4],
        vec![0, 3, 3, 6],
    ] {
        check_untouched(
            &CsrMatrix {
                indptr,
                ..unsorted_matrix()
            },
            [5, 5, 5, 4],
        );
    }
    for indices in [
        vec![2, 0, 2, 2],
        vec![2, 0, 2, 2, 0, 1],
        vec![2, 0, 2, 2, 4],
        vec![2, 0, 2, 2, usize::MAX],
    ] {
        check_untouched(
            &CsrMatrix {
                indices,
                ..unsorted_matrix()
            },
            [5, 5, 5, 4],
        );
    }
    check_untouched(
        &CsrMatrix {
            nrows: usize::MAX,
            ..unsorted_matrix()
        },
        [5, 5, 5, 4],
    );
    check_untouched(
        &CsrMatrix {
            ncols: usize::MAX,
            ..unsorted_matrix()
        },
        [5, 5, 5, 4],
    );
}

#[test]
fn short_and_oversized_buffers_preserve_all_outputs() {
    let matrix = unsorted_matrix();
    let exact = [5, 5, 5, 4];
    for i in 0..4 {
        for len in [exact[i] - 1, exact[i] + 1] {
            let mut lengths = exact;
            lengths[i] = len;
            check_untouched(&matrix, lengths);
        }
    }
}

#[test]
#[allow(clippy::needless_question_mark)]
fn infer_collected_error() -> Result<(), NurbsError> {
    let k = generate_uniform(2, 4)?;
    let v = [0.2, 0.7]
        .into_iter()
        .map(|u| {
            let i = find_span(3, 2, u, &k)?;
            Ok(basis_funs(i, u, 2, &k)?)
        })
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(v.len(), 2);
    Ok(())
}

#[test]
#[allow(clippy::useless_conversion)]
fn infer_csr_identity_conversion() -> Result<(), NurbsError> {
    let m = basis_matrix_csr(&[0., 0., 1., 1.], 1, &[0.5], 0)?;
    let _ = CsrMatrix::from(m.into());
    Ok(())
}
