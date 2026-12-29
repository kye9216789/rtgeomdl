use core::fmt;

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum BasisError {
    InvalidDegree {
        degree: usize,
        num_ctrlpts: usize,
    },
    InvalidKnotVectorLength {
        expected: usize,
        actual: usize,
    },
    NonMonotonicKnotVector {
        index: usize,
        prev: f64,
        next: f64,
    },
    KnotMultiplicityTooHigh {
        knot: f64,
        multiplicity: usize,
        max_allowed: usize,
    },
    DegenerateDomain {
        start: f64,
        end: f64,
    },
    NonFiniteValue {
        context: &'static str,
        index: usize,
        value: f64,
    },
    ParameterOutOfDomain {
        u: f64,
        start: f64,
        end: f64,
    },
    InvalidSpan {
        span: usize,
        degree: usize,
        knots_len: usize,
    },
    InvalidBasisIndex {
        index: usize,
        max_index: usize,
    },
    OutputBufferMismatch {
        expected: usize,
        actual: usize,
    },
    InvalidParameters {
        reason: &'static str,
    },
    InvalidDerivativeOrder {
        order: usize,
        min_order: usize,
        max_order: usize,
    },
    InvalidRange {
        reason: &'static str,
    },
}

impl fmt::Display for BasisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDegree { degree, num_ctrlpts } => write!(
                f,
                "invalid degree {degree} for {num_ctrlpts} control points (must satisfy 1 <= degree < num_ctrlpts)"
            ),
            Self::InvalidKnotVectorLength { expected, actual } => write!(
                f,
                "invalid knot vector length: expected {expected} (num_ctrlpts + degree + 1), got {actual}"
            ),
            Self::NonMonotonicKnotVector { index, prev, next } => write!(
                f,
                "knot vector must be non-decreasing, but knots[{index}] = {prev} > knots[{next_index}] = {next}",
                next_index = index.saturating_add(1)
            ),
            Self::KnotMultiplicityTooHigh { knot, multiplicity, max_allowed } => write!(
                f,
                "knot value {knot} has multiplicity {multiplicity}, exceeding maximum allowed {max_allowed}"
            ),
            Self::DegenerateDomain { start, end } => write!(
                f,
                "degenerate parameter domain: knots[degree] ({start}) >= knots[num_ctrlpts] ({end})"
            ),
            Self::NonFiniteValue { context, index, value } => write!(
                f,
                "non-finite value encountered in {context} at index {index}: {value}"
            ),
            Self::ParameterOutOfDomain { u, start, end } => write!(
                f,
                "parameter u = {u} is outside the valid domain [{start}, {end}]"
            ),
            Self::InvalidSpan { span, degree, knots_len } => write!(
                f,
                "invalid knot span {span} for degree {degree} and knot vector length {knots_len}"
            ),
            Self::InvalidBasisIndex { index, max_index } => write!(
                f,
                "invalid basis function index {index} (must be <= {max_index})"
            ),
            Self::OutputBufferMismatch { expected, actual } => write!(
                f,
                "output buffer length mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidParameters { reason } => write!(
                f,
                "invalid parameter array: {reason}"
            ),
            Self::InvalidDerivativeOrder { order, min_order, max_order } => write!(
                f,
                "invalid derivative order {order} (must satisfy {min_order} <= order <= {max_order})"
            ),
            Self::InvalidRange { reason } => write!(
                f,
                "invalid range or target value: {reason}"
            ),
        }
    }
}

impl std::error::Error for BasisError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_match_core() {
        for (error, message) in [
            (
                BasisError::InvalidDegree {
                    degree: 3,
                    num_ctrlpts: 2,
                },
                "invalid degree 3 for 2 control points (must satisfy 1 <= degree < num_ctrlpts)",
            ),
            (
                BasisError::InvalidKnotVectorLength {
                    expected: 7,
                    actual: 5,
                },
                "invalid knot vector length: expected 7 (num_ctrlpts + degree + 1), got 5",
            ),
            (
                BasisError::NonMonotonicKnotVector {
                    index: 2,
                    prev: 0.75,
                    next: -0.0,
                },
                "knot vector must be non-decreasing, but knots[2] = 0.75 > knots[3] = -0",
            ),
            (
                BasisError::KnotMultiplicityTooHigh {
                    knot: 0.25,
                    multiplicity: 4,
                    max_allowed: 3,
                },
                "knot value 0.25 has multiplicity 4, exceeding maximum allowed 3",
            ),
            (
                BasisError::DegenerateDomain {
                    start: 1.5,
                    end: -0.0,
                },
                "degenerate parameter domain: knots[degree] (1.5) >= knots[num_ctrlpts] (-0)",
            ),
            (
                BasisError::NonFiniteValue {
                    context: "knots",
                    index: 2,
                    value: f64::NEG_INFINITY,
                },
                "non-finite value encountered in knots at index 2: -inf",
            ),
            (
                BasisError::ParameterOutOfDomain {
                    u: 2.5,
                    start: 1.5,
                    end: -0.0,
                },
                "parameter u = 2.5 is outside the valid domain [1.5, -0]",
            ),
            (
                BasisError::InvalidSpan {
                    span: 8,
                    degree: 3,
                    knots_len: 7,
                },
                "invalid knot span 8 for degree 3 and knot vector length 7",
            ),
            (
                BasisError::InvalidBasisIndex {
                    index: 2,
                    max_index: 1,
                },
                "invalid basis function index 2 (must be <= 1)",
            ),
            (
                BasisError::OutputBufferMismatch {
                    expected: 7,
                    actual: 5,
                },
                "output buffer length mismatch: expected 7, got 5",
            ),
            (
                BasisError::InvalidParameters { reason: "test" },
                "invalid parameter array: test",
            ),
            (
                BasisError::InvalidDerivativeOrder {
                    order: 6,
                    min_order: 1,
                    max_order: 4,
                },
                "invalid derivative order 6 (must satisfy 1 <= order <= 4)",
            ),
            (
                BasisError::InvalidRange { reason: "test" },
                "invalid range or target value: test",
            ),
        ] {
            assert_eq!(error.to_string(), message);
            assert_eq!(error.clone(), error);
        }
    }

    #[test]
    fn validation_preserves_float_bits() {
        let nan = f64::from_bits(0xfff8_0000_0000_1234);
        let error =
            crate::validate_knot_vector(&[-0., nan, 1., 1.], 1, 2, false, true).unwrap_err();
        let BasisError::NonFiniteValue {
            index: 1, value, ..
        } = error
        else {
            panic!("{error}")
        };
        assert_eq!(value.to_bits(), nan.to_bits());
        let error = crate::find_span(1, 1, -1., &[-0., -0., 1., 1.]).unwrap_err();
        let BasisError::ParameterOutOfDomain { u, start, end } = error else {
            panic!("{error}")
        };
        assert_eq!(
            [u, start, end].map(f64::to_bits),
            [-1., -0., 1.].map(f64::to_bits)
        );
    }
}
