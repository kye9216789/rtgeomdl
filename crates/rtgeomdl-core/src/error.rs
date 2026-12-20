use thiserror::Error;

/// Error type returned by all fallible operations in `rtgeomdl-core`.
///
/// This enum is marked `#[non_exhaustive]` so new diagnostic variants can be
/// added in minor releases without breaking downstream pattern matches.
#[derive(Debug, Error, Clone, PartialEq)]
#[non_exhaustive]
pub enum NurbsError {
    /// Control-point slice or net is empty.
    #[error("control points must not be empty")]
    EmptyControlPoints,

    /// Spatial dimension `dim` was zero.
    #[error("spatial dimension must be at least 1, got {dim}")]
    InvalidDimension { dim: usize },

    /// Flattened control-point buffer length is not divisible by `dim` (or grid size).
    #[error("control points buffer length {actual} is not a multiple of dimension {dim}")]
    ControlPointsShapeMismatch { dim: usize, actual: usize },

    /// Polynomial degree violates `1 <= degree < num_ctrlpts`.
    #[error("invalid degree {degree} for {num_ctrlpts} control points (must satisfy 1 <= degree < num_ctrlpts)")]
    InvalidDegree { degree: usize, num_ctrlpts: usize },

    /// Knot vector length does not equal `num_ctrlpts + degree + 1`.
    #[error(
        "invalid knot vector length: expected {expected} (num_ctrlpts + degree + 1), got {actual}"
    )]
    InvalidKnotVectorLength { expected: usize, actual: usize },

    /// Knot vector is not monotonically non-decreasing.
    #[error("knot vector must be non-decreasing, but knots[{index}] = {prev} > knots[{next_index}] = {next}", next_index = index + 1)]
    NonMonotonicKnotVector { index: usize, prev: f64, next: f64 },

    /// A knot value appears more times than allowed for the operation.
    #[error("knot value {knot} has multiplicity {multiplicity}, exceeding maximum allowed {max_allowed}")]
    KnotMultiplicityTooHigh {
        knot: f64,
        multiplicity: usize,
        max_allowed: usize,
    },

    /// Requested insertion/removal multiplicity is invalid.
    #[error("invalid multiplicity {multiplicity}: {reason}")]
    InvalidMultiplicity {
        multiplicity: usize,
        reason: &'static str,
    },

    /// Operation requires a clamped (open) knot vector.
    #[error("unclamped knot vector is not supported by this operation")]
    UnclampedKnots,

    /// Active parameter domain `[knots[degree], knots[num_ctrlpts]]` is empty or inverted.
    #[error("degenerate parameter domain: knots[degree] ({start}) >= knots[num_ctrlpts] ({end})")]
    DegenerateDomain { start: f64, end: f64 },

    /// Rational weight buffer length does not match the number of control points.
    #[error("invalid weights length: expected {expected}, got {actual}")]
    InvalidWeightsLength { expected: usize, actual: usize },

    /// A rational weight was non-finite or `<= 0.0`.
    #[error("weight at index {index} must be finite and strictly positive, got {weight}")]
    NonPositiveWeight { index: usize, weight: f64 },

    /// A `NaN` or infinite floating-point input was encountered.
    #[error("non-finite value encountered in {context} at index {index}: {value}")]
    NonFiniteValue {
        context: &'static str,
        index: usize,
        value: f64,
    },

    /// Query parameter lies outside `[start, end]`.
    #[error("parameter u = {u} is outside the valid domain [{start}, {end}]")]
    ParameterOutOfDomain { u: f64, start: f64, end: f64 },

    /// Knot span index is out of bounds for the given degree and knot vector.
    #[error("invalid knot span {span} for degree {degree} and knot vector length {knots_len}")]
    InvalidSpan {
        span: usize,
        degree: usize,
        knots_len: usize,
    },

    /// Basis function index exceeds the valid range `0..=max_index`.
    #[error("invalid basis function index {index} (must be <= {max_index})")]
    InvalidBasisIndex { index: usize, max_index: usize },

    /// Caller-supplied output or tangent buffer length does not match expected size.
    #[error("output buffer length mismatch: expected {expected}, got {actual}")]
    OutputBufferMismatch { expected: usize, actual: usize },

    /// Rational weight denominator evaluated to zero or non-finite at `u`.
    #[error("rational evaluation denominator is zero or non-finite at u = {u}")]
    ZeroRationalDenominator { u: f64 },

    /// Consecutive duplicate data points prevented valid chord/centripetal parameterization.
    #[error("consecutive duplicate points at index {index}")]
    DuplicatePoints { index: usize },

    /// Input point set or grid is geometrically degenerate for the requested fit.
    #[error("degenerate point set or grid: {reason}")]
    DegenerateData { reason: &'static str },

    /// Caller-provided parameter array or handle violates preconditions.
    #[error("invalid parameter array: {reason}")]
    InvalidParameters { reason: &'static str },

    /// Quadrature tolerance or integration settings are invalid.
    #[error("invalid quadrature configuration: {reason}")]
    InvalidQuadrature { reason: &'static str },

    /// Knots and parameters violate the Schoenberg–Whitney invertibility condition.
    #[error("Schoenberg-Whitney condition violated at basis index {index}")]
    SchoenbergWhitney { index: usize },

    /// Linear system is singular or numerically rank-deficient.
    #[error("singular or ill-conditioned linear system (rcond = {rcond})")]
    SingularSystem { rcond: f64 },

    /// Operation is mathematically defined for polynomial B-splines only.
    #[error("operation '{operation}' is not supported for rational NURBS curves")]
    UnsupportedRational { operation: &'static str },

    /// Requested derivative order falls outside `[min_order, max_order]`.
    #[error("invalid derivative order {order} (must satisfy {min_order} <= order <= {max_order})")]
    InvalidDerivativeOrder {
        order: usize,
        min_order: usize,
        max_order: usize,
    },

    /// Curve or surface tangent vanished or became non-finite at `u`.
    #[error("zero or non-finite tangent vector at u = {u}")]
    ZeroTangent { u: f64 },

    /// Range, target length, or size calculation overflowed or was out of bounds.
    #[error("invalid range or target value: {reason}")]
    InvalidRange { reason: &'static str },

    /// Iterative solver or degree reduction failed to meet tolerance within `iterations`.
    #[error("iterative solver failed to converge after {iterations} iterations: {reason}")]
    ConvergenceFailure {
        reason: &'static str,
        iterations: usize,
    },
}
