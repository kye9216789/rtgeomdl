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

    #[error("knot vector must be non-decreasing, but knots[{index}] = {prev} > knots[{next_index}] = {next}", next_index = index + 1)]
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
