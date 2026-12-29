use crate::error::NurbsError;
#[cfg(feature = "diff")]
pub(crate) use rtgeomdl_basis::basis::ders_basis_funs_knot_tangent;
pub(crate) use rtgeomdl_basis::basis::{
    basis_funs_cached, basis_funs_deg3_with_recip, basis_funs_unchecked, basis_funs_with_recip,
    ders_basis_funs_rescaled_with_scratch, ders_basis_funs_with_scratch, div_pow_k,
    fill_span_reciprocals, find_span_from_hint, find_span_unchecked, integer_basis_jet,
    integer_grid, needs_ders_rescale, needs_scaled_basis, scaled_basis_jet, span_recip_len,
    DersBasisScratch, ScaledF64, MAX_DERIV_ORDER,
};
pub use rtgeomdl_basis::Side;
pub(crate) const MAX_SURFACE_DERIV_ORDER: usize = 256;

pub struct BasisWorkspace<'a>(rtgeomdl_basis::BasisWorkspace<'a>);

impl<'a> BasisWorkspace<'a> {
    pub fn new(knots: &'a [f64], degree: usize) -> Result<Self, NurbsError> {
        rtgeomdl_basis::BasisWorkspace::new(knots, degree)
            .map(Self)
            .map_err(Into::into)
    }

    pub fn with_max_order(
        knots: &'a [f64],
        degree: usize,
        max_order: usize,
    ) -> Result<Self, NurbsError> {
        rtgeomdl_basis::BasisWorkspace::with_max_order(knots, degree, max_order)
            .map(Self)
            .map_err(Into::into)
    }

    pub fn basis_funs_into(&mut self, u: f64, out: &mut [f64]) -> Result<usize, NurbsError> {
        self.0.basis_funs_into(u, out).map_err(Into::into)
    }

    pub fn ders_basis_funs_into(
        &mut self,
        u: f64,
        order: usize,
        out: &mut [f64],
    ) -> Result<usize, NurbsError> {
        self.0
            .ders_basis_funs_into(u, order, out)
            .map_err(Into::into)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    pub data: Vec<f64>,
    pub indices: Vec<usize>,
    pub indptr: Vec<usize>,
    pub nrows: usize,
    pub ncols: usize,
}

impl CsrMatrix {
    pub fn as_csr_slices(&self) -> (&[f64], &[usize], &[usize]) {
        (&self.data, &self.indices, &self.indptr)
    }

    pub fn write_csc_into(
        &self,
        values: &mut [f64],
        rows: &mut [usize],
        colptr: &mut [usize],
        cursor: &mut [usize],
    ) -> Result<(), NurbsError> {
        let nnz = self.data.len();
        if self.nrows.checked_add(1) != Some(self.indptr.len())
            || self.indptr[0] != 0
            || self.indptr[self.nrows] != nnz
            || self.indptr.windows(2).any(|pair| pair[0] > pair[1])
        {
            return Err(NurbsError::InvalidRange {
                reason: "invalid CSR row pointers",
            });
        }
        if self.indices.len() != nnz {
            return Err(NurbsError::InvalidRange {
                reason: "CSR column index count must match data length",
            });
        }
        let colptr_len = self.ncols.checked_add(1).ok_or(NurbsError::InvalidRange {
            reason: "column count overflows CSC pointer length",
        })?;
        for (expected, actual) in [
            (nnz, values.len()),
            (nnz, rows.len()),
            (colptr_len, colptr.len()),
            (self.ncols, cursor.len()),
        ] {
            if actual != expected {
                return Err(NurbsError::OutputBufferMismatch { expected, actual });
            }
        }
        if self.indices.iter().any(|&col| col >= self.ncols) {
            return Err(NurbsError::InvalidRange {
                reason: "CSR column index out of bounds",
            });
        }

        colptr.fill(0);
        for &col in &self.indices {
            colptr[col + 1] += 1;
        }
        for col in 0..self.ncols {
            colptr[col + 1] += colptr[col];
        }
        cursor.copy_from_slice(&colptr[..self.ncols]);
        for (row, bounds) in self.indptr.windows(2).enumerate() {
            for k in bounds[0]..bounds[1] {
                let col = self.indices[k];
                let pos = cursor[col];
                values[pos] = self.data[k];
                rows[pos] = row;
                cursor[col] += 1;
            }
        }
        Ok(())
    }
}

fn csr_from_basis(m: rtgeomdl_basis::CsrMatrix) -> CsrMatrix {
    CsrMatrix {
        data: m.data,
        indices: m.indices,
        indptr: m.indptr,
        nrows: m.nrows,
        ncols: m.ncols,
    }
}

pub fn find_span(n: usize, degree: usize, u: f64, knots: &[f64]) -> Result<usize, NurbsError> {
    rtgeomdl_basis::find_span(n, degree, u, knots).map_err(Into::into)
}

pub fn find_span_side(
    n: usize,
    degree: usize,
    u: f64,
    knots: &[f64],
    side: Side,
) -> Result<usize, NurbsError> {
    rtgeomdl_basis::find_span_side(n, degree, u, knots, side).map_err(Into::into)
}

pub fn find_span_mult(
    n: usize,
    degree: usize,
    u: f64,
    knots: &[f64],
) -> Result<(usize, usize), NurbsError> {
    rtgeomdl_basis::find_span_mult(n, degree, u, knots).map_err(Into::into)
}

pub fn basis_funs_into(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
    basis: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) -> Result<(), NurbsError> {
    rtgeomdl_basis::basis_funs_into(span, u, degree, knots, basis, left, right).map_err(Into::into)
}

pub fn basis_funs(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
) -> Result<Vec<f64>, NurbsError> {
    rtgeomdl_basis::basis_funs(span, u, degree, knots).map_err(Into::into)
}

pub fn all_basis_funs_into(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
    out: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) -> Result<(), NurbsError> {
    rtgeomdl_basis::all_basis_funs_into(span, u, degree, knots, out, left, right)
        .map_err(Into::into)
}

pub fn all_basis_funs(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
) -> Result<Vec<f64>, NurbsError> {
    rtgeomdl_basis::all_basis_funs(span, u, degree, knots).map_err(Into::into)
}

pub fn ders_basis_funs_into(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
    ders: &mut [f64],
) -> Result<(), NurbsError> {
    rtgeomdl_basis::ders_basis_funs_into(span, u, degree, order, knots, ders).map_err(Into::into)
}

pub fn ders_basis_funs(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
) -> Result<Vec<f64>, NurbsError> {
    rtgeomdl_basis::ders_basis_funs(span, u, degree, order, knots).map_err(Into::into)
}

pub fn one_basis_fun(degree: usize, knots: &[f64], i: usize, u: f64) -> Result<f64, NurbsError> {
    rtgeomdl_basis::one_basis_fun(degree, knots, i, u).map_err(Into::into)
}

pub fn ders_one_basis_fun(
    degree: usize,
    knots: &[f64],
    i: usize,
    u: f64,
    order: usize,
) -> Result<Vec<f64>, NurbsError> {
    rtgeomdl_basis::ders_one_basis_fun(degree, knots, i, u, order).map_err(Into::into)
}

pub fn basis_matrix_csr(
    knots: &[f64],
    degree: usize,
    params: &[f64],
    deriv_order: usize,
) -> Result<CsrMatrix, NurbsError> {
    rtgeomdl_basis::basis_matrix_csr(knots, degree, params, deriv_order)
        .map(csr_from_basis)
        .map_err(Into::into)
}

pub fn hodograph_matrix_csr(
    knots: &[f64],
    degree: usize,
    order: usize,
) -> Result<CsrMatrix, NurbsError> {
    rtgeomdl_basis::hodograph_matrix_csr(knots, degree, order)
        .map(csr_from_basis)
        .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_csr_and_csc_buffers_are_transactional() {
        let valid = CsrMatrix {
            data: vec![1.],
            indices: vec![0],
            indptr: vec![0, 1],
            nrows: 1,
            ncols: 1,
        };
        let check = |matrix: &CsrMatrix, [nv, nr, np, nc]: [usize; 4]| {
            let mut values = [11.; 2];
            let mut rows = [12; 2];
            let mut pointers = [13; 3];
            let mut cursor = [14; 2];
            assert!(matrix
                .write_csc_into(
                    &mut values[..nv],
                    &mut rows[..nr],
                    &mut pointers[..np],
                    &mut cursor[..nc]
                )
                .is_err());
            assert_eq!(
                (values, rows, pointers, cursor),
                ([11.; 2], [12; 2], [13; 3], [14; 2])
            );
        };
        let sizes = [1, 1, 2, 1];
        for matrix in [
            CsrMatrix {
                indices: vec![],
                ..valid.clone()
            },
            CsrMatrix {
                indptr: vec![],
                ..valid.clone()
            },
            CsrMatrix {
                indptr: vec![1, 1],
                ..valid.clone()
            },
            CsrMatrix {
                nrows: 3,
                indptr: vec![0, 1, 0, 1],
                ..valid.clone()
            },
            CsrMatrix {
                indptr: vec![0, usize::MAX],
                ..valid.clone()
            },
            CsrMatrix {
                indices: vec![1],
                ..valid.clone()
            },
            CsrMatrix {
                nrows: usize::MAX,
                ..valid.clone()
            },
            CsrMatrix {
                ncols: usize::MAX,
                ..valid.clone()
            },
        ] {
            check(&matrix, sizes);
        }
        for j in 0..4 {
            for len in [sizes[j] - 1, sizes[j] + 1] {
                let mut bad = sizes;
                bad[j] = len;
                check(&valid, bad);
            }
        }
    }

    #[test]
    fn adapter_contracts() {
        let knots = [0., 0., 1., 1.];
        let result: Result<BasisWorkspace<'_>, NurbsError> = BasisWorkspace::new(&knots, 1);
        let mut workspace = result.unwrap();
        let result: Result<usize, NurbsError> = workspace.basis_funs_into(2., &mut [0.; 2]);
        assert_eq!(
            result.unwrap_err().on_v_axis(),
            NurbsError::ParameterVOutOfDomain {
                v: 2.,
                start: 0.,
                end: 1.
            }
        );
        let result: Result<CsrMatrix, NurbsError> = basis_matrix_csr(&knots, 1, &[0.25], 0);
        assert_eq!(
            result.unwrap(),
            CsrMatrix {
                data: vec![0.75, 0.25],
                indices: vec![0, 1],
                indptr: vec![0, 2],
                nrows: 1,
                ncols: 2,
            }
        );
    }

    #[test]
    fn extrapolated_bernstein_derivatives_preserve_signed_factors() {
        for x in [2.0_f64.powi(-540), f64::from_bits(1 << 43)] {
            let h = 3. * x;
            let knots = [0., 0., 0., 0., h, h, h, h];
            for (u, sign) in [(-x, 1.), (h + x, -1.)] {
                let jet = ders_basis_funs(3, u, 3, 2, &knots).unwrap();
                for (j, s) in [sign, -sign, sign, -sign].into_iter().enumerate() {
                    let expected = s * f64::INFINITY;
                    assert_eq!(jet[8 + j], expected);
                }
            }
        }
    }

    #[test]
    fn mixed_span_preserves_overflow_signs() {
        let x = f64::from_bits(1 << 43);
        let knots: Vec<_> = (1..=25)
            .rev()
            .map(|i| -(i as f64))
            .chain(std::iter::repeat_n(0., 13))
            .chain(std::iter::repeat_n(5. * x, 13))
            .chain((1..=25).map(f64::from))
            .collect();
        let jet = ders_basis_funs(37, x, 24, 23, &knots).unwrap();
        for (i, sign) in b"-+-+-+-+-+-+-+-+-+-+--+-+".iter().enumerate() {
            assert_eq!(
                jet[23 * 25 + i],
                if *sign == b'+' {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                }
            );
        }
        assert_eq!(jet[10 * 25 + 3], f64::NEG_INFINITY);
    }

    #[test]
    fn higher_cancellation_when_first_derivative_scale_overflows() {
        let x = f64::from_bits(1 << 43); // 2^-1031
        let h = 5. * x;
        let mut knots = [0.; 12];
        knots[6..].fill(h);
        let mut scratch = DersBasisScratch::new(5);
        for (u, want) in [
            (x.next_down(), f64::INFINITY),
            (x, 0.),
            (x.next_up(), f64::NEG_INFINITY),
        ] {
            let first = ders_basis_funs(5, u, 5, 1, &knots).unwrap();
            for order in [4, 1, 7, 0, 4] {
                let mut jet = vec![f64::NAN; 6 * (order + 1)];
                ders_basis_funs_with_scratch(5, u, 5, order, &knots, &mut jet, &mut scratch);
                if order == 0 {
                    assert_eq!(jet, ders_basis_funs(5, u, 5, 0, &knots).unwrap());
                } else {
                    assert_eq!(jet[..12], first[..]);
                }
                if order >= 4 {
                    assert_eq!(jet[28], want);
                }
            }
            assert_eq!(basis_matrix_csr(&knots, 5, &[u], 4).unwrap().data[4], want);
        }
    }

    #[test]
    fn higher_derivative_overflow_preserves_cubic_zeros() {
        let x = 2.0_f64.powi(-540);
        let h = 3.0 * x;
        let knots = [0., 0., 0., 0., h, h, h, h];
        let inf = f64::INFINITY;
        let mut scratch = DersBasisScratch::new(3);
        for (u, want) in [
            (x, [inf, -inf, 0., inf]),
            (0., [inf, -inf, inf, 0.]),
            (2. * x, [inf, 0., -inf, inf]),
            (h, [0., inf, -inf, inf]),
            (x.next_down(), [inf, -inf, inf, inf]),
            (x.next_up(), [inf, -inf, -inf, inf]),
        ] {
            let first = ders_basis_funs(3, u, 3, 1, &knots).unwrap();
            assert!(first.iter().all(|v| v.is_finite()));
            for order in [0, 1, 2, 5, 1, 2] {
                let mut jet = vec![f64::NAN; 4 * (order + 1)];
                ders_basis_funs_with_scratch(3, u, 3, order, &knots, &mut jet, &mut scratch);
                assert_eq!(jet[..jet.len().min(8)], first[..jet.len().min(8)]);
                if order >= 2 {
                    assert_eq!(jet[8..12], want, "u={u:e}, order={order}");
                    assert!(jet[jet.len().min(16)..].iter().all(|v| *v == 0.));
                }
            }
            assert_eq!(basis_matrix_csr(&knots, 3, &[u], 2).unwrap().data, want);
        }
    }

    #[test]
    fn cubic_second_derivative_near_cancellation_is_representable() {
        let x = 2.0_f64.powi(-520);
        let h = 3. * x;
        let knots = [0., 0., 0., 0., h, h, h, h];
        for (u, expected) in [
            (x.next_down(), (2. / 3.) * 2.0_f64.powi(987)),
            (x.next_up(), -(2. / 3.) * 2.0_f64.powi(988)),
        ] {
            let row = ders_basis_funs(3, u, 3, 2, &knots).unwrap();
            assert_eq!(row[10], expected);
        }
    }

    #[test]
    fn quadratic_derivatives_survive_intermediate_overflow() {
        for shift in [52, 51, 50] {
            let h = f64::from_bits(1 << shift); // 2^-1022, 2^-1023, 2^-1024
            let knots = [0., 0., 0., h, h, h];
            let mid = h * 0.5;
            let expected = [-1.0 / h, 0., 1.0 / h];
            let csr = basis_matrix_csr(&knots, 2, &[mid], 1).unwrap();
            assert_eq!(csr.data, expected);
            assert_eq!(csr.indices, [0, 1, 2]);
            for order in [1, 2, 3] {
                let jet = ders_basis_funs(2, mid, 2, order, &knots).unwrap();
                assert_eq!(jet[..3], [0.25, 0.5, 0.25]);
                assert_eq!(jet[3..6], expected);
                if order > 2 {
                    assert_eq!(jet[9..], [0.; 3]);
                }
            }
        }
    }

    #[test]
    fn validation_195_stationary_middle_basis_on_subnormal_span() {
        let width = f64::from_bits(1 << 44); // 2^-1030
        let knots = [0.0, 0.0, 0.0, width, width, width];
        let mid = width * 0.5;
        for u in [mid, mid.next_down(), mid.next_up()] {
            let t = u / width;
            for order in [1, 2] {
                let ders = ders_one_basis_fun(2, &knots, 1, u, order).unwrap();
                assert_eq!(ders[0], 2.0 * t * (1.0 - t));
                assert_eq!(ders[1], (4.0 * (0.5 - t)) / width, "u={u:e}");
                if order == 2 {
                    assert_eq!(ders[2], f64::NEG_INFINITY);
                }
            }
        }
    }

    #[test]
    fn subnormal_midpoints_round_once_with_sign() {
        use ScaledF64 as S;
        let unit = f64::from_bits(1);
        for sign in [-1.0_f64, 1.0] {
            for n in [0.0_f64, 1.0, 2.0, (1_u64 << 52) as f64 - 1.0] {
                let mid = n + 0.5;
                let step = mid * 2.0_f64.powi(-60);
                for (offset, want) in [(-step, n), (0., mid.round_ties_even()), (step, n + 1.)] {
                    let x = S::from_f64(sign * mid).add(S::from_f64(sign * offset));
                    let result = x.mul(S::from_f64(unit)).to_f64();
                    assert_eq!(result.to_bits(), (sign * want * unit).to_bits());
                }
            }
        }
    }

    #[test]
    fn test_find_span_clamped_cubic() {
        let knots = [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0];
        assert_eq!(find_span(4, 3, 0.0, &knots).unwrap(), 3);
        assert_eq!(find_span(4, 3, 0.25, &knots).unwrap(), 3);
        assert_eq!(find_span(4, 3, 0.5, &knots).unwrap(), 4);
        assert_eq!(find_span(4, 3, 0.75, &knots).unwrap(), 4);
        assert_eq!(find_span(4, 3, 1.0, &knots).unwrap(), 4);

        for &u in &[0.0, 0.25, 0.5, 0.75, 1.0] {
            assert_eq!(
                find_span_unchecked(4, 3, u, &knots),
                find_span(4, 3, u, &knots).unwrap()
            );
        }
    }

    #[test]
    fn test_find_span_repeated_internal_knot_and_side_and_mult() {
        let knots = [0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0];
        assert_eq!(find_span(4, 2, 0.0, &knots).unwrap(), 2);
        assert_eq!(find_span(4, 2, 0.4999, &knots).unwrap(), 2);
        assert_eq!(find_span(4, 2, 0.5, &knots).unwrap(), 4);
        assert_eq!(find_span(4, 2, 1.0, &knots).unwrap(), 4);

        assert_eq!(find_span_side(4, 2, 0.0, &knots, Side::Left).unwrap(), 2);
        assert_eq!(find_span_side(4, 2, 0.0, &knots, Side::Right).unwrap(), 2);
        assert_eq!(find_span_side(4, 2, 0.5, &knots, Side::Left).unwrap(), 2);
        assert_eq!(find_span_side(4, 2, 0.5, &knots, Side::Right).unwrap(), 4);
        assert_eq!(find_span_side(4, 2, 0.25, &knots, Side::Left).unwrap(), 2);
        assert_eq!(find_span_side(4, 2, 1.0, &knots, Side::Left).unwrap(), 4);

        assert_eq!(find_span_mult(4, 2, 0.0, &knots).unwrap(), (2, 3));
        assert_eq!(find_span_mult(4, 2, 0.25, &knots).unwrap(), (2, 0));
        assert_eq!(find_span_mult(4, 2, 0.5, &knots).unwrap(), (4, 2));
        assert_eq!(find_span_mult(4, 2, 1.0, &knots).unwrap(), (4, 3));
    }

    #[test]
    fn test_find_span_out_of_domain() {
        let knots = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        assert!(matches!(
            find_span(2, 2, -0.01, &knots),
            Err(NurbsError::ParameterOutOfDomain { .. })
        ));
        assert!(matches!(
            find_span(2, 2, 1.01, &knots),
            Err(NurbsError::ParameterOutOfDomain { .. })
        ));
        assert!(matches!(
            find_span(2, 2, f64::NAN, &knots),
            Err(NurbsError::ParameterOutOfDomain { .. })
        ));
        assert!(matches!(
            find_span(2, 2, f64::INFINITY, &knots),
            Err(NurbsError::ParameterOutOfDomain { .. })
        ));
        assert!(matches!(
            find_span(2, 2, f64::NEG_INFINITY, &knots),
            Err(NurbsError::ParameterOutOfDomain { .. })
        ));
    }

    #[test]
    fn test_find_span_error_paths() {
        let short_knots = [0.0, 0.0, 1.0, 1.0];
        assert!(matches!(
            find_span(2, 2, 0.5, &short_knots),
            Err(NurbsError::InvalidKnotVectorLength {
                expected: 6,
                actual: 4
            })
        ));

        let equal_domain = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        assert!(matches!(
            find_span(2, 2, 1.0, &equal_domain),
            Err(NurbsError::DegenerateDomain { .. })
        ));
        let inverted_domain = [0.0, 0.0, 2.0, 1.0, 1.0, 1.0];
        assert!(matches!(
            find_span(2, 2, 1.5, &inverted_domain),
            Err(NurbsError::DegenerateDomain { .. })
        ));
        let nan_domain = [0.0, 0.0, f64::NAN, 1.0, 1.0, 1.0];
        assert!(matches!(
            find_span(2, 2, 0.5, &nan_domain),
            Err(NurbsError::DegenerateDomain { .. })
        ));
        let inf_domain = [0.0, 0.0, 0.0, f64::INFINITY, f64::INFINITY, f64::INFINITY];
        assert!(matches!(
            find_span(2, 2, 0.5, &inf_domain),
            Err(NurbsError::DegenerateDomain { .. })
        ));

        let non_monotonic = [0.0, 0.0, 0.0, 0.8, 0.2, 1.0, 1.0, 1.0];
        assert!(matches!(
            find_span(4, 2, 0.5, &non_monotonic),
            Err(NurbsError::NonMonotonicKnotVector { index: 3, .. })
        ));

        let nan_interior = [0.0, 0.0, 0.0, f64::NAN, 1.0, 1.0, 1.0];
        assert!(matches!(
            find_span(3, 2, 0.5, &nan_interior),
            Err(NurbsError::NonFiniteValue {
                context: "knots",
                index: 3,
                ..
            })
        ));
    }

    #[test]
    fn test_basis_funs_partition_of_unity_and_exact_values() {
        let knots = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0];
        let span = find_span(7, 2, 2.5, &knots).unwrap();
        assert_eq!(span, 4);

        let n = basis_funs(span, 2.5, 2, &knots).unwrap();
        assert!((n[0] - 0.125).abs() < 1e-14);
        assert!((n[1] - 0.75).abs() < 1e-14);
        assert!((n[2] - 0.125).abs() < 1e-14);
        let sum: f64 = n.iter().sum();
        assert!((sum - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_basis_funs_degree_zero_and_c0_multiplicity_exact() {
        let knots_p0 = [0.0, 0.5, 1.0];
        let span0 = find_span(1, 0, 0.25, &knots_p0).unwrap();
        assert_eq!(span0, 0);
        let b0 = basis_funs(span0, 0.25, 0, &knots_p0).unwrap();
        assert_eq!(b0, vec![1.0]);

        let knots_c0 = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0];
        let span = find_span(6, 3, 0.5, &knots_c0).unwrap();
        assert_eq!(span, 6);
        let b = basis_funs(span, 0.5, 3, &knots_c0).unwrap();
        assert_eq!(b, vec![1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_basis_funs_high_degree_above_stack_limit() {
        let p = 18;
        let mut knots = vec![0.0; p + 1];
        knots.extend(std::iter::repeat_n(1.0, p + 1));

        let u = 0.5;
        let span = find_span(p, p, u, &knots).unwrap();
        assert_eq!(span, p);
        let b = basis_funs(span, u, p, &knots).unwrap();
        assert_eq!(b.len(), p + 1);
        assert!(b.iter().all(|&v| v >= 0.0));
        let sum: f64 = b.iter().sum();
        assert!((sum - 1.0).abs() < 1e-14);
        let expected_end = 0.5_f64.powi(p as i32);
        assert!((b[0] - expected_end).abs() < 1e-15);
        assert!((b[p] - expected_end).abs() < 1e-15);
    }

    #[test]
    fn test_basis_funs_validation_errors() {
        let knots = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];

        assert!(matches!(
            basis_funs(1, 0.5, 2, &knots),
            Err(NurbsError::InvalidSpan {
                span: 1,
                degree: 2,
                knots_len: 6
            })
        ));
        assert!(matches!(
            basis_funs(4, 0.5, 2, &knots),
            Err(NurbsError::InvalidSpan {
                span: 4,
                degree: 2,
                knots_len: 6
            })
        ));

        let mut ok3 = [0.0; 3];
        let mut short2 = [0.0; 2];
        assert!(matches!(
            basis_funs_into(2, 0.5, 2, &knots, &mut short2, &mut ok3, &mut [0.0; 3]),
            Err(NurbsError::OutputBufferMismatch {
                expected: 3,
                actual: 2
            })
        ));
        assert!(matches!(
            basis_funs_into(2, 0.5, 2, &knots, &mut ok3, &mut short2, &mut [0.0; 3]),
            Err(NurbsError::OutputBufferMismatch {
                expected: 3,
                actual: 2
            })
        ));
        assert!(matches!(
            basis_funs_into(2, 0.5, 2, &knots, &mut ok3, &mut [0.0; 3], &mut short2),
            Err(NurbsError::OutputBufferMismatch {
                expected: 3,
                actual: 2
            })
        ));
    }

    #[test]
    fn test_all_basis_funs_matches_basis_funs_per_degree() {
        let knots = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0];
        let p = 2;
        let span = find_span(7, p, 2.5, &knots).unwrap();
        let tbl = all_basis_funs(span, 2.5, p, &knots).unwrap();
        let stride = p + 1;

        for j in 0..=p {
            let expected = basis_funs(span, 2.5, j, &knots).unwrap();
            let mut sum = 0.0;
            for r in 0..=j {
                let val = tbl[r * stride + j];
                assert!((val - expected[r]).abs() < 1e-15);
                assert!(val >= 0.0);
                sum += val;
            }
            assert!((sum - 1.0).abs() < 1e-14);
            for r in (j + 1)..=p {
                assert_eq!(tbl[r * stride + j], 0.0);
            }
        }

        let tbl0 = all_basis_funs(0, 0.25, 0, &[0.0, 0.5, 1.0]).unwrap();
        assert_eq!(tbl0, vec![1.0]);
    }

    #[test]
    fn test_ders_basis_funs_example_2_3_and_properties() {
        let knots = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0];
        let span = find_span(7, 2, 2.5, &knots).unwrap();

        let ders = ders_basis_funs(span, 2.5, 2, 4, &knots).unwrap();
        let stride = 3;

        assert!((ders[0] - 0.125).abs() < 1e-14);
        assert!((ders[1] - 0.75).abs() < 1e-14);
        assert!((ders[2] - 0.125).abs() < 1e-14);

        assert!((ders[stride] - (-0.5)).abs() < 1e-14);
        assert!(ders[stride + 1].abs() < 1e-14);
        assert!((ders[stride + 2] - 0.5).abs() < 1e-14);

        assert!((ders[2 * stride] - 1.0).abs() < 1e-14);
        assert!((ders[2 * stride + 1] - (-2.0)).abs() < 1e-14);
        assert!((ders[2 * stride + 2] - 1.0).abs() < 1e-14);

        let ders_other = ders_basis_funs(span, 2.8, 2, 2, &knots).unwrap();
        for j in 0..3 {
            assert!((ders_other[2 * stride + j] - ders[2 * stride + j]).abs() < 1e-14);
        }

        for k in 3..=4 {
            for j in 0..3 {
                assert_eq!(ders[k * stride + j], 0.0);
            }
        }

        for k in 1..=2 {
            let s: f64 = ders[k * stride..(k + 1) * stride].iter().sum();
            assert!(s.abs() < 1e-14);
        }

        let d0 = ders_basis_funs(span, 2.5, 2, 0, &knots).unwrap();
        let bf = basis_funs(span, 2.5, 2, &knots).unwrap();
        assert_eq!(d0, bf);
    }

    #[test]
    fn single_column_recovers_local_cancellation() {
        for x in [2.0_f64.powi(-540), f64::from_bits(1 << 43)] {
            let h = 5. * x;
            for (left, right) in [(0, 0), (0, 6), (6, 0)] {
                let mut knots = vec![-1.; left];
                knots.extend([0., 0., h, h, h, h, h]);
                knots.extend(std::iter::repeat_n(1., right));
                for (u, expected) in [
                    (x.next_down(), f64::INFINITY),
                    (x, 0.),
                    (x.next_up(), f64::NEG_INFINITY),
                ] {
                    for order in [4, 7] {
                        let jet = ders_one_basis_fun(5, &knots, left, u, order).unwrap();
                        assert_eq!(jet[4], expected);
                        assert!(jet.iter().skip(6).all(|v| *v == 0.));
                    }
                }
                let end = ders_one_basis_fun(5, &knots, left, h, 4).unwrap();
                if left == 6 && right == 0 {
                    assert_eq!(end[0], 0.);
                    assert_eq!(end[1], -5. / h);
                } else {
                    assert_eq!(end, [0.; 5]);
                }
            }
        }
        let knots = [-1., 0., 1., 2., 3.];
        assert_eq!(ders_one_basis_fun(1, &knots, 2, 2., 1).unwrap(), [1., 1.]);
        assert_eq!(ders_basis_funs(2, 2., 1, 1, &knots).unwrap()[3], 1.);
    }

    #[test]
    fn test_one_basis_fun_and_ders_one_basis_fun_parity() {
        let knots = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0];
        let p = 2;
        let n = knots.len() - p - 2;

        for &u in &[0.0, 0.5, 2.5, 4.0, 4.5] {
            let span = find_span(n, p, u, &knots).unwrap();
            let bf = basis_funs(span, u, p, &knots).unwrap();
            let ders_all = ders_basis_funs(span, u, p, 3, &knots).unwrap();
            let stride = p + 1;

            for i in 0..=n {
                let v = one_basis_fun(p, &knots, i, u).unwrap();
                let dv = ders_one_basis_fun(p, &knots, i, u, 3).unwrap();
                if i + p >= span && i <= span {
                    let j = i + p - span;
                    assert!((v - bf[j]).abs() < 1e-14, "u={u}, i={i}");
                    for k in 0..=3 {
                        assert!(
                            (dv[k] - ders_all[k * stride + j]).abs() < 1e-14,
                            "u={u}, i={i}, k={k}"
                        );
                    }
                } else {
                    assert_eq!(v, 0.0);
                    assert_eq!(dv, vec![0.0; 4]);
                }
            }
        }

        let u_max = knots[knots.len() - 1];
        assert_eq!(one_basis_fun(p, &knots, n, u_max).unwrap(), 1.0);
        assert_eq!(
            ders_one_basis_fun(p, &knots, n, u_max, 2).unwrap(),
            vec![1.0, 2.0, 2.0]
        );

        let extra_end = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        assert_eq!(find_span(3, 2, 1.0, &extra_end).unwrap(), 2);
        assert_eq!(find_span_unchecked(3, 2, 1.0, &extra_end), 2);

        let unclamped = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        assert!((one_basis_fun(2, &unclamped, 4, 5.0).unwrap() - 0.5).abs() < 1e-14);
        assert!((one_basis_fun(2, &unclamped, 3, 5.0).unwrap() - 0.5).abs() < 1e-14);
        assert_eq!(one_basis_fun(2, &unclamped, 2, 5.0).unwrap(), 0.0);
        assert_eq!(one_basis_fun(2, &unclamped, 4, 7.0).unwrap(), 0.0);

        assert!(matches!(
            one_basis_fun(p, &knots, n + 1, 2.5),
            Err(NurbsError::InvalidBasisIndex { .. })
        ));
        assert!(matches!(
            ders_one_basis_fun(p, &knots, n + 1, 2.5, 2),
            Err(NurbsError::InvalidBasisIndex { .. })
        ));
    }

    fn textbook_basis_funs(span: usize, u: f64, degree: usize, knots: &[f64]) -> Vec<f64> {
        let mut basis = vec![0.0; degree + 1];
        let mut left = vec![0.0; degree + 1];
        let mut right = vec![0.0; degree + 1];
        basis[0] = 1.0;
        for j in 1..=degree {
            left[j] = u - knots[span + 1 - j];
            right[j] = knots[span + j] - u;
            let mut saved = 0.0;
            for r in 0..j {
                let denom = right[r + 1] + left[j - r];
                let temp = if denom == 0.0 { 0.0 } else { basis[r] / denom };
                basis[r] = saved + right[r + 1] * temp;
                saved = left[j - r] * temp;
            }
            basis[j] = saved;
        }
        basis
    }

    fn textbook_ders_basis_funs(
        span: usize,
        u: f64,
        degree: usize,
        order: usize,
        knots: &[f64],
    ) -> Vec<f64> {
        let stride = degree + 1;
        let du = order.min(degree);
        let mut ders = vec![0.0; (order + 1) * stride];
        let mut ndu = vec![0.0; stride * stride];
        let mut a = vec![0.0; 2 * stride];
        let mut left = vec![0.0; stride];
        let mut right = vec![0.0; stride];
        ndu[0] = 1.0;
        for j in 1..=degree {
            left[j] = u - knots[span + 1 - j];
            right[j] = knots[span + j] - u;
            let mut saved = 0.0;
            for r in 0..j {
                let denom = right[r + 1] + left[j - r];
                ndu[j * stride + r] = denom;
                let temp = if denom == 0.0 {
                    0.0
                } else {
                    ndu[r * stride + (j - 1)] / denom
                };
                ndu[r * stride + j] = saved + right[r + 1] * temp;
                saved = left[j - r] * temp;
            }
            ndu[j * stride + j] = saved;
        }
        for j in 0..=degree {
            ders[j] = ndu[j * stride + degree];
        }
        for r in 0..=degree {
            let mut s1 = 0usize;
            let mut s2 = 1usize;
            a[0] = 1.0;
            for k in 1..=du {
                let mut d = 0.0;
                let rk = r as isize - k as isize;
                let pk = degree as isize - k as isize;
                if r >= k {
                    let rk_u = rk as usize;
                    let pk_u = pk as usize;
                    let denom = ndu[(pk_u + 1) * stride + rk_u];
                    let val = if denom == 0.0 {
                        0.0
                    } else {
                        a[s1 * stride] / denom
                    };
                    a[s2 * stride] = val;
                    d = val * ndu[rk_u * stride + pk_u];
                }
                let j1 = if rk >= -1 { 1usize } else { (-rk) as usize };
                let j2 = if (r as isize - 1) <= pk {
                    k - 1
                } else {
                    degree - r
                };
                for j in j1..=j2 {
                    let idx = (rk + j as isize) as usize;
                    let pk_u = pk as usize;
                    let denom = ndu[(pk_u + 1) * stride + idx];
                    let val = if denom == 0.0 {
                        0.0
                    } else {
                        (a[s1 * stride + j] - a[s1 * stride + j - 1]) / denom
                    };
                    a[s2 * stride + j] = val;
                    d += val * ndu[idx * stride + pk_u];
                }
                if r <= pk as usize {
                    let pk_u = pk as usize;
                    let denom = ndu[(pk_u + 1) * stride + r];
                    let val = if denom == 0.0 {
                        0.0
                    } else {
                        -a[s1 * stride + k - 1] / denom
                    };
                    a[s2 * stride + k] = val;
                    d += val * ndu[r * stride + pk_u];
                }
                ders[k * stride + r] = d;
                std::mem::swap(&mut s1, &mut s2);
            }
        }
        let mut r_fac = degree as f64;
        for k in 1..=du {
            for val in &mut ders[k * stride..(k + 1) * stride] {
                *val *= r_fac;
            }
            r_fac *= (degree - k) as f64;
        }
        ders
    }

    #[test]
    fn test_reciprocal_hoisting_matches_textbook_across_degrees_and_multiplicities() {
        for p in 1..=20 {
            let mut knots = vec![0.0; p + 1];
            knots.push(0.2);
            knots.push(0.45);
            knots.push(0.45);
            knots.extend(std::iter::repeat_n(0.7, p.min(3)));
            knots.push(0.9);
            knots.extend(std::iter::repeat_n(1.0, p + 1));

            let n = knots.len() - p - 2;
            let order = (p + 1).min(4);
            let mut scratch = DersBasisScratch::new(p);
            let mut cached_span = usize::MAX;
            let mut recip = vec![0.0; span_recip_len(p)];
            let mut left = vec![0.0; p + 1];
            let mut right = vec![0.0; p + 1];
            let mut basis_c = vec![0.0; p + 1];
            let mut ders_c = vec![0.0; (order + 1) * (p + 1)];

            for step in 0..=40 {
                let u = step as f64 / 40.0;
                let span = find_span(n, p, u, &knots).unwrap();

                let ref_b = textbook_basis_funs(span, u, p, &knots);
                let got_b = basis_funs(span, u, p, &knots).unwrap();
                basis_funs_cached(
                    span,
                    u,
                    p,
                    &knots,
                    &mut basis_c,
                    &mut left,
                    &mut right,
                    &mut recip,
                    &mut cached_span,
                );
                for j in 0..=p {
                    assert_eq!(got_b[j].to_bits(), basis_c[j].to_bits());
                    assert!(
                        (got_b[j] - ref_b[j]).abs() <= 1e-13,
                        "p={p} u={u} j={j}: {} vs {}",
                        got_b[j],
                        ref_b[j]
                    );
                }

                let ref_d = textbook_ders_basis_funs(span, u, p, order, &knots);
                let got_d = ders_basis_funs(span, u, p, order, &knots).unwrap();
                ders_basis_funs_with_scratch(span, u, p, order, &knots, &mut ders_c, &mut scratch);
                let stride = p + 1;
                for k in 0..=order {
                    let row_ref = &ref_d[k * stride..(k + 1) * stride];
                    let row_got = &got_d[k * stride..(k + 1) * stride];
                    let row_c = &ders_c[k * stride..(k + 1) * stride];
                    let row_scale = row_ref.iter().fold(1.0_f64, |acc, v| acc.max(v.abs()));
                    for j in 0..stride {
                        assert_eq!(row_got[j].to_bits(), row_c[j].to_bits());
                        assert!(
                            (row_got[j] - row_ref[j]).abs() <= 1e-11 * row_scale,
                            "p={p} u={u} k={k} j={j} scale={row_scale}: {} vs {}",
                            row_got[j],
                            row_ref[j]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_offset_domain_sterbenz_accuracy() {
        let base = 1_000_000.0_f64;
        let knots = [
            base,
            base,
            base,
            base,
            base + 0.13,
            base + 0.37,
            base + 0.71,
            base + 1.0,
            base + 1.0,
            base + 1.0,
            base + 1.0,
        ];
        let p = 3;
        let n = knots.len() - p - 2;
        for step in 0..=20 {
            let u = base + step as f64 / 20.0;
            let span = find_span(n, p, u, &knots).unwrap();
            let d = ders_basis_funs(span, u, p, 3, &knots).unwrap();
            let stride = p + 1;
            let sum0: f64 = d[..stride].iter().sum();
            assert!((sum0 - 1.0).abs() < 1e-13, "sum0={sum0}");
            for k in 1..=3 {
                let sumk: f64 = d[k * stride..(k + 1) * stride].iter().sum();
                assert!(sumk.abs() < 1e-9, "k={k} sumk={sumk}");
            }
        }
    }

    #[test]
    fn test_basis_matrix_csr_values_derivatives_and_errors() {
        let knots = [0.0, 0.0, 0.0, 0.0, 0.3, 0.7, 1.0, 1.0, 1.0, 1.0];
        let p = 3;
        let params: Vec<f64> = (0..=10).map(|i| i as f64 / 10.0).collect();

        let csr0 = basis_matrix_csr(&knots, p, &params, 0).unwrap();
        assert_eq!(csr0.nrows, params.len());
        assert_eq!(csr0.ncols, 6);
        assert_eq!(csr0.indptr.len(), params.len() + 1);
        for (row, &u) in params.iter().enumerate() {
            let start = csr0.indptr[row];
            let end = csr0.indptr[row + 1];
            assert_eq!(end - start, p + 1);
            let sum: f64 = csr0.data[start..end].iter().sum();
            assert!((sum - 1.0).abs() < 1e-14, "u={u} sum={sum}");
            for w in csr0.indices[start..end].windows(2) {
                assert!(w[0] < w[1]);
            }
        }

        let csr2 = basis_matrix_csr(&knots, p, &params, 2).unwrap();
        for row in 0..params.len() {
            let start = csr2.indptr[row];
            let end = csr2.indptr[row + 1];
            let sum: f64 = csr2.data[start..end].iter().sum();
            assert!(sum.abs() < 1e-12);
        }

        let csr_zero = basis_matrix_csr(&knots, p, &params, 4).unwrap();
        assert!(csr_zero.data.is_empty());
        assert!(csr_zero.indices.is_empty());
        assert_eq!(csr_zero.indptr, vec![0; params.len() + 1]);

        assert!(matches!(
            basis_matrix_csr(&knots, p, &[1.2], 0),
            Err(NurbsError::ParameterOutOfDomain { .. })
        ));
    }

    #[test]
    fn test_rescaled_scratch_cache_invalidation_and_extreme_spans() {
        let knots_normal = [0.0, 0.0, 0.0, 0.0, 1.0, 3.0, 7.0, 7.0, 7.0, 7.0];
        let p = 3;
        let stride = p + 1;
        let mut scratch = DersBasisScratch::new(p);
        let mut d_a = [0.0; 12];
        let mut d_b = [0.0; 12];
        let mut d_fresh = [0.0; 12];

        let s_norm = ders_basis_funs_rescaled_with_scratch(
            p,
            0.4,
            p,
            2,
            &knots_normal,
            &mut d_a,
            &mut scratch,
        );
        assert_eq!(s_norm, 1.0);

        let h1 = 1e-160_f64;
        let knots_tiny_a = [
            0.0,
            0.0,
            0.0,
            0.0,
            h1,
            3.0 * h1,
            6.0 * h1,
            6.0 * h1,
            6.0 * h1,
            6.0 * h1,
        ];
        let s1 = ders_basis_funs_rescaled_with_scratch(
            p + 1,
            2.0 * h1,
            p,
            2,
            &knots_tiny_a,
            &mut d_b,
            &mut scratch,
        );
        assert_eq!(s1, 2.0 * h1);

        let mut fresh = DersBasisScratch::new(p);
        let s1_fresh = ders_basis_funs_rescaled_with_scratch(
            p + 1,
            2.0 * h1,
            p,
            2,
            &knots_tiny_a,
            &mut d_fresh,
            &mut fresh,
        );
        assert_eq!(s1.to_bits(), s1_fresh.to_bits());
        for i in 0..d_b.len() {
            assert_eq!(d_b[i].to_bits(), d_fresh[i].to_bits());
        }

        let h2 = 1e-170_f64;
        let knots_tiny_b = [
            0.0,
            0.0,
            0.0,
            0.0,
            4.0 * h2,
            5.0 * h2,
            9.0 * h2,
            9.0 * h2,
            9.0 * h2,
            9.0 * h2,
        ];
        let s2 = ders_basis_funs_rescaled_with_scratch(
            p + 1,
            4.5 * h2,
            p,
            2,
            &knots_tiny_b,
            &mut d_b,
            &mut scratch,
        );
        assert_eq!(s2, knots_tiny_b[p + 2] - knots_tiny_b[p + 1]);
        let mut fresh2 = DersBasisScratch::new(p);
        ders_basis_funs_rescaled_with_scratch(
            p + 1,
            4.5 * h2,
            p,
            2,
            &knots_tiny_b,
            &mut d_fresh,
            &mut fresh2,
        );
        for i in 0..d_b.len() {
            assert_eq!(d_b[i].to_bits(), d_fresh[i].to_bits());
        }

        ders_basis_funs_rescaled_with_scratch(p, 0.4, p, 2, &knots_normal, &mut d_b, &mut scratch);
        for i in 0..d_b.len() {
            assert_eq!(d_b[i].to_bits(), d_a[i].to_bits());
        }

        let h_sub = 1e-310_f64;
        let knots_sub = [0.0, 0.0, h_sub, h_sub];
        let mut d_sub = [0.0; 4];
        let s_sub = ders_basis_funs_rescaled_with_scratch(
            1,
            0.5 * h_sub,
            1,
            1,
            &knots_sub,
            &mut d_sub,
            &mut scratch,
        );
        assert_eq!(s_sub, h_sub);
        assert!((d_sub[0] - 0.5).abs() < 1e-13);
        assert!((d_sub[1] - 0.5).abs() < 1e-13);
        assert_eq!(&d_sub[2..], &[-1.0, 1.0]);

        let knots_neighbor = [0.0, 0.0, 0.0, 0.0, h1, 1e200, 1e200, 1e200, 1e200];
        let mut d_nb = [0.0; 12];
        let s_nb = ders_basis_funs_rescaled_with_scratch(
            p,
            0.5 * h1,
            p,
            2,
            &knots_neighbor,
            &mut d_nb,
            &mut scratch,
        );
        assert_eq!(s_nb, h1);
        assert!(d_nb.iter().all(|v| v.is_finite()));
        assert!((d_nb[..stride].iter().sum::<f64>() - 1.0).abs() < 1e-13);

        let knots_inf = [-1.5e308, -1.5e308, 1.5e308, 1.5e308];
        let mut d_inf = [0.0; 4];
        let s_inf = ders_basis_funs_rescaled_with_scratch(
            1,
            0.0,
            1,
            1,
            &knots_inf,
            &mut d_inf,
            &mut scratch,
        );
        assert_eq!(s_inf, 1.5e308);
        assert!((d_inf[0] - 0.5).abs() < 1e-14);
        assert!((d_inf[1] - 0.5).abs() < 1e-14);
        assert!((div_pow_k(d_inf[2], s_inf, 1) - (-0.5 / 1.5e308)).abs() < 1e-320);
        assert!((div_pow_k(d_inf[3], s_inf, 1) - (0.5 / 1.5e308)).abs() < 1e-320);
    }

    #[test]
    fn test_hodograph_matrix_csr_exact_properties_and_extremes() {
        let knots = [0.0, 0.0, 0.0, 0.0, 0.2, 0.45, 0.45, 0.8, 1.0, 1.0, 1.0, 1.0];
        let p = 3;
        let ncols = knots.len() - p - 1;

        let d0 = hodograph_matrix_csr(&knots, p, 0).unwrap();
        assert_eq!(d0.nrows, ncols);
        assert_eq!(d0.ncols, ncols);
        assert_eq!(d0.data, vec![1.0; ncols]);
        assert_eq!(d0.indices, (0..ncols).collect::<Vec<_>>());
        assert_eq!(d0.indptr, (0..=ncols).collect::<Vec<_>>());

        let ctrl: Vec<f64> = (0..ncols)
            .map(|i| (i as f64 * 0.7).sin() + 0.3 * (i as f64))
            .collect();

        for order in 1..=p {
            let dk = hodograph_matrix_csr(&knots, p, order).unwrap();
            assert_eq!(dk.nrows, ncols - order);
            assert_eq!(dk.ncols, ncols);
            assert_eq!(dk.indptr.len(), dk.nrows + 1);
            assert_eq!(dk.data.len(), dk.nrows * (order + 1));

            let mut pk = vec![0.0; dk.nrows];
            for (row, pk_row) in pk.iter_mut().enumerate() {
                let s = dk.indptr[row];
                let e = dk.indptr[row + 1];
                assert_eq!(e - s, order + 1);
                let mut rsum = 0.0;
                for idx in s..e {
                    let col = dk.indices[idx];
                    let val = dk.data[idx];
                    assert!(val.is_finite());
                    rsum += val;
                    *pk_row += val * ctrl[col];
                }
                assert!(rsum.abs() < 1e-11, "order={order} row={row} rsum={rsum}");
            }

            let dk_knots = &knots[order..knots.len() - order];
            let deg_k = p - order;
            let n_k = dk.nrows - 1;
            let mut left = vec![0.0; deg_k + 1];
            let mut right = vec![0.0; deg_k + 1];
            let mut basis_k = vec![0.0; deg_k + 1];

            for &u in &[0.05, 0.25, 0.6, 0.92] {
                let span = find_span(ncols - 1, p, u, &knots).unwrap();
                let ders = ders_basis_funs(span, u, p, order, &knots).unwrap();
                let mut ref_val = 0.0;
                for j in 0..=p {
                    ref_val += ders[order * (p + 1) + j] * ctrl[span - p + j];
                }

                let span_k = find_span(n_k, deg_k, u, dk_knots).unwrap();
                basis_funs_into(
                    span_k,
                    u,
                    deg_k,
                    dk_knots,
                    &mut basis_k,
                    &mut left,
                    &mut right,
                )
                .unwrap();
                let mut got_val = 0.0;
                for j in 0..=deg_k {
                    got_val += basis_k[j] * pk[span_k - deg_k + j];
                }
                let scale = ref_val.abs().max(1.0);
                assert!(
                    (got_val - ref_val).abs() <= 1e-12 * scale,
                    "order={order} u={u}: got={got_val} ref={ref_val}"
                );
            }
        }

        let c_minus_1 = [0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0];
        let d_jump = hodograph_matrix_csr(&c_minus_1, 2, 2).unwrap();
        assert!(d_jump.data.iter().all(|v| v.is_finite()));

        let base = 1e9_f64;
        let offset_knots = [
            base,
            base,
            base,
            base + 0.5,
            base + 1.0,
            base + 1.0,
            base + 1.0,
        ];
        let d_off = hodograph_matrix_csr(&offset_knots, 2, 2).unwrap();
        let d_unit = hodograph_matrix_csr(&[0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0], 2, 2).unwrap();
        for (a, b) in d_off.data.iter().zip(d_unit.data.iter()) {
            assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0));
        }

        let huge = [-1e308, -1e308, -1e308, 1e308, 1e308, 1e308];
        let d_huge = hodograph_matrix_csr(&huge, 2, 1).unwrap();
        assert!(d_huge.data.iter().all(|v| v.is_finite()));
        assert!((d_huge.data[0] - (-1e-308)).abs() <= 1e-320);

        let tiny = [0.0, 0.0, 0.0, 1e-200, 1e-200, 1e-200];
        assert!(matches!(
            hodograph_matrix_csr(&tiny, 2, 2),
            Err(NurbsError::NonFiniteValue { .. })
        ));

        assert!(matches!(
            hodograph_matrix_csr(&knots, p, p + 1),
            Err(NurbsError::InvalidDerivativeOrder { .. })
        ));
        assert!(matches!(
            hodograph_matrix_csr(&[0.0, 0.0, 1.0], 2, 1),
            Err(NurbsError::InvalidKnotVectorLength { .. })
        ));
        assert!(matches!(
            hodograph_matrix_csr(&[0.0, 0.0, 0.5, 0.2, 1.0, 1.0], 1, 1),
            Err(NurbsError::NonMonotonicKnotVector { .. })
        ));
        assert!(matches!(
            hodograph_matrix_csr(&[0.0, 0.0, 0.0, 0.0], 1, 1),
            Err(NurbsError::DegenerateDomain { .. })
        ));
        assert!(matches!(
            hodograph_matrix_csr(&[0.0, 0.0, 1.0, 1.0], usize::MAX, 0),
            Err(NurbsError::InvalidRange { .. })
        ));

        let dead_ext = [-1e-308, -1e-308, 0.0, 0.0, 1.0, 1.0, 1.0];
        let d_dead = hodograph_matrix_csr(&dead_ext, 2, 2).unwrap();
        assert_eq!(d_dead.data, vec![0.0, 0.0, 0.0, 2.0, -4.0, 2.0]);

        let kv28 = [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.304_381_669_776_594_3e-54,
            1.288_854_001_876_522_5e115,
            1.288_854_001_876_522_5e115,
            1.288_854_001_876_522_5e115,
            1.288_854_001_876_522_5e115,
            1.288_854_001_876_522_5e115,
            1.288_854_001_876_522_5e115,
        ];
        let d28 = hodograph_matrix_csr(&kv28, 5, 5).unwrap();
        assert!((d28.data[4] - (-3.294_281_434_522_648e-236)).abs() <= 1e-249);

        let kv163 = [
            -1e150, -1e150, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 1e-305, 1e-305, 1e-305,
            1e-305, 1e-305,
        ];
        let d163 = hodograph_matrix_csr(&kv163, 5, 5).unwrap();
        assert!(d163.data.iter().all(|v| v.is_finite()));
    }
}
