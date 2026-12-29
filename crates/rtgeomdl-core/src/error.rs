use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq)]
#[non_exhaustive]
pub enum NurbsError {
    #[error("control points must not be empty")]
    EmptyControlPoints,

    #[error("spatial dimension must be at least 1, got {dim}")]
    InvalidDimension { dim: usize },

    #[error("control points buffer length {actual} is not a multiple of dimension {dim}")]
    ControlPointsShapeMismatch { dim: usize, actual: usize },

    #[error("invalid degree {degree} for {num_ctrlpts} control points (must satisfy 1 <= degree < num_ctrlpts)")]
    InvalidDegree { degree: usize, num_ctrlpts: usize },

    #[error(
        "invalid knot vector length: expected {expected} (num_ctrlpts + degree + 1), got {actual}"
    )]
    InvalidKnotVectorLength { expected: usize, actual: usize },

    #[error("knot vector must be non-decreasing, but knots[{index}] = {prev} > knots[{next_index}] = {next}", next_index = index.saturating_add(1))]
    NonMonotonicKnotVector { index: usize, prev: f64, next: f64 },

    #[error("knot value {knot} has multiplicity {multiplicity}, exceeding maximum allowed {max_allowed}")]
    KnotMultiplicityTooHigh {
        knot: f64,
        multiplicity: usize,
        max_allowed: usize,
    },

    #[error("invalid multiplicity {multiplicity}: {reason}")]
    InvalidMultiplicity {
        multiplicity: usize,
        reason: &'static str,
    },

    #[error("unclamped knot vector is not supported by this operation")]
    UnclampedKnots,

    #[error("degenerate parameter domain: knots[degree] ({start}) >= knots[num_ctrlpts] ({end})")]
    DegenerateDomain { start: f64, end: f64 },

    #[error("invalid weights length: expected {expected}, got {actual}")]
    InvalidWeightsLength { expected: usize, actual: usize },

    #[error("weight at index {index} must be finite and strictly positive, got {weight}")]
    NonPositiveWeight { index: usize, weight: f64 },

    #[error("non-finite value encountered in {context} at index {index}: {value}")]
    NonFiniteValue {
        context: &'static str,
        index: usize,
        value: f64,
    },

    #[error("parameter u = {u} is outside the valid domain [{start}, {end}]")]
    ParameterOutOfDomain { u: f64, start: f64, end: f64 },

    #[error("parameter v = {v} is outside the valid domain [{start}, {end}]")]
    ParameterVOutOfDomain { v: f64, start: f64, end: f64 },

    #[error("invalid knot span {span} for degree {degree} and knot vector length {knots_len}")]
    InvalidSpan {
        span: usize,
        degree: usize,
        knots_len: usize,
    },

    #[error("invalid basis function index {index} (must be <= {max_index})")]
    InvalidBasisIndex { index: usize, max_index: usize },

    #[error("output buffer length mismatch: expected {expected}, got {actual}")]
    OutputBufferMismatch { expected: usize, actual: usize },

    #[error("rational evaluation denominator is zero or non-finite at u = {u}")]
    ZeroRationalDenominator { u: f64 },

    #[error("consecutive duplicate points at index {index}")]
    DuplicatePoints { index: usize },

    #[error("degenerate point set or grid: {reason}")]
    DegenerateData { reason: &'static str },

    #[error("invalid parameter array: {reason}")]
    InvalidParameters { reason: &'static str },

    #[error("invalid quadrature configuration: {reason}")]
    InvalidQuadrature { reason: &'static str },

    #[error("Schoenberg-Whitney condition violated at basis index {index}")]
    SchoenbergWhitney { index: usize },

    #[error("singular or ill-conditioned linear system (rcond = {rcond})")]
    SingularSystem { rcond: f64 },

    #[error("operation '{operation}' is not supported for rational NURBS curves")]
    UnsupportedRational { operation: &'static str },

    #[error("invalid derivative order {order} (must satisfy {min_order} <= order <= {max_order})")]
    InvalidDerivativeOrder {
        order: usize,
        min_order: usize,
        max_order: usize,
    },

    #[error("zero or non-finite tangent vector at u = {u}")]
    ZeroTangent { u: f64 },

    #[error("invalid range or target value: {reason}")]
    InvalidRange { reason: &'static str },

    #[error("iterative solver failed to converge after {iterations} iterations: {reason}")]
    ConvergenceFailure {
        reason: &'static str,
        iterations: usize,
    },
}

impl NurbsError {
    pub(crate) fn on_v_axis(self) -> Self {
        match self {
            Self::ParameterOutOfDomain { u, start, end } => {
                Self::ParameterVOutOfDomain { v: u, start, end }
            }
            other => other,
        }
    }
}

#[allow(clippy::from_over_into)]
impl Into<NurbsError> for rtgeomdl_basis::BasisError {
    fn into(self) -> NurbsError {
        use rtgeomdl_basis::BasisError;
        match self {
            BasisError::InvalidDegree {
                degree,
                num_ctrlpts,
            } => NurbsError::InvalidDegree {
                degree,
                num_ctrlpts,
            },
            BasisError::InvalidKnotVectorLength { expected, actual } => {
                NurbsError::InvalidKnotVectorLength { expected, actual }
            }
            BasisError::NonMonotonicKnotVector { index, prev, next } => {
                NurbsError::NonMonotonicKnotVector { index, prev, next }
            }
            BasisError::KnotMultiplicityTooHigh {
                knot,
                multiplicity,
                max_allowed,
            } => NurbsError::KnotMultiplicityTooHigh {
                knot,
                multiplicity,
                max_allowed,
            },
            BasisError::DegenerateDomain { start, end } => {
                NurbsError::DegenerateDomain { start, end }
            }
            BasisError::NonFiniteValue {
                context,
                index,
                value,
            } => NurbsError::NonFiniteValue {
                context,
                index,
                value,
            },
            BasisError::ParameterOutOfDomain { u, start, end } => {
                NurbsError::ParameterOutOfDomain { u, start, end }
            }
            BasisError::InvalidSpan {
                span,
                degree,
                knots_len,
            } => NurbsError::InvalidSpan {
                span,
                degree,
                knots_len,
            },
            BasisError::InvalidBasisIndex { index, max_index } => {
                NurbsError::InvalidBasisIndex { index, max_index }
            }
            BasisError::OutputBufferMismatch { expected, actual } => {
                NurbsError::OutputBufferMismatch { expected, actual }
            }
            BasisError::InvalidParameters { reason } => NurbsError::InvalidParameters { reason },
            BasisError::InvalidDerivativeOrder {
                order,
                min_order,
                max_order,
            } => NurbsError::InvalidDerivativeOrder {
                order,
                min_order,
                max_order,
            },
            BasisError::InvalidRange { reason } => NurbsError::InvalidRange { reason },
            _ => NurbsError::InvalidRange {
                reason: "unknown basis error",
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::NurbsError;
    use rtgeomdl_basis::BasisError;

    #[test]
    fn basis_error_fields_and_messages() {
        macro_rules! check {
            ($variant:ident { $($field:ident: $value:expr),* $(,)? }) => {{
                let source = BasisError::$variant { $($field: $value),* };
                let message = source.to_string();
                let mapped: NurbsError = source.into();
                assert_eq!(mapped, NurbsError::$variant { $($field: $value),* });
                assert_eq!(mapped.to_string(), message);
            }};
        }
        check!(InvalidDegree {
            degree: 3,
            num_ctrlpts: 2,
        });
        check!(InvalidKnotVectorLength {
            expected: 7,
            actual: 5,
        });
        check!(NonMonotonicKnotVector {
            index: 2,
            prev: 0.75,
            next: -0.0,
        });
        check!(KnotMultiplicityTooHigh {
            knot: 0.25,
            multiplicity: 4,
            max_allowed: 3,
        });
        check!(DegenerateDomain {
            start: 1.5,
            end: -0.0,
        });
        check!(NonFiniteValue {
            context: "knots",
            index: 2,
            value: f64::NEG_INFINITY,
        });
        check!(ParameterOutOfDomain {
            u: 2.5,
            start: 1.5,
            end: -0.0,
        });
        check!(InvalidSpan {
            span: 8,
            degree: 3,
            knots_len: 7,
        });
        check!(InvalidBasisIndex {
            index: 2,
            max_index: 1,
        });
        check!(OutputBufferMismatch {
            expected: 7,
            actual: 5,
        });
        check!(InvalidParameters { reason: "test" });
        check!(InvalidDerivativeOrder {
            order: 6,
            min_order: 1,
            max_order: 4,
        });
        check!(InvalidRange { reason: "test" });
    }

    #[test]
    fn basis_error_float_bits() {
        let nan = f64::from_bits(0xfff8_0000_0000_1234);
        let source = BasisError::NonMonotonicKnotVector {
            index: usize::MAX,
            prev: nan,
            next: -0.,
        };
        let mapped: NurbsError = source.clone().into();
        assert_eq!(mapped.to_string(), source.to_string());
        let NurbsError::NonMonotonicKnotVector { prev, next, .. } = mapped else {
            panic!("{mapped}")
        };
        assert_eq!([prev, next].map(f64::to_bits), [nan, -0.].map(f64::to_bits));
        let source = BasisError::KnotMultiplicityTooHigh {
            knot: nan,
            multiplicity: 4,
            max_allowed: 3,
        };
        let NurbsError::KnotMultiplicityTooHigh { knot, .. } = source.into() else {
            panic!()
        };
        assert_eq!(knot.to_bits(), nan.to_bits());
        let source = BasisError::DegenerateDomain {
            start: -0.,
            end: nan,
        };
        let NurbsError::DegenerateDomain { start, end } = source.into() else {
            panic!()
        };
        assert_eq!([start, end].map(f64::to_bits), [-0., nan].map(f64::to_bits));
        let source = BasisError::NonFiniteValue {
            context: "knots",
            index: 1,
            value: nan,
        };
        let mapped: NurbsError = source.clone().into();
        assert_eq!(mapped.to_string(), source.to_string());
        let NurbsError::NonFiniteValue {
            context: "knots",
            index: 1,
            value,
        } = mapped
        else {
            panic!("{mapped}")
        };
        assert_eq!(value.to_bits(), nan.to_bits());
        let source = BasisError::ParameterOutOfDomain {
            u: nan,
            start: -0.,
            end: 1.,
        };
        let NurbsError::ParameterOutOfDomain { u, start, end } = source.into() else {
            panic!()
        };
        assert_eq!(
            [u, start, end].map(f64::to_bits),
            [nan, -0., 1.].map(f64::to_bits)
        );
    }
}
