from collections.abc import Sequence
from typing import Any, Literal, Optional
import numpy as np
import numpy.typing as npt

__version__: str

_SideLiteral = Literal["left", "right"]
_ParamMethodLiteral = Literal["uniform", "chord", "centripetal"]
_TangentMethodLiteral = Literal["bessel", "akima"]
_ConicTypeLiteral = Literal["circle", "ellipse", "parabola", "hyperbola", "line", "degenerate"]
_RationalStrategyLiteral = Literal["auto", "varpro", "full_lm"]
_ReparamModeLiteral = Literal["none", "alternating", "tdm_sdm", "schur_odr"]
_SweepFrameModeLiteral = Literal["rmf", "rotation_minimizing", "frenet"]
_SurfaceInitModeLiteral = Literal["auto", "plane", "cylinder", "sphere"]
_ScatteredReparamModeLiteral = Literal["none", "pdm", "tdm", "sdm"]

class NurbsError(ValueError): ...
class DomainError(NurbsError): ...
class SingularSystemError(NurbsError): ...
class ConvergenceError(NurbsError): ...
class UnsupportedRationalError(NurbsError): ...

def find_span(
    n: int,
    degree: int,
    u: float,
    knots: npt.NDArray[np.float64],
) -> int: ...

def find_span_side(
    n: int,
    degree: int,
    u: float,
    knots: npt.NDArray[np.float64],
    side: _SideLiteral = "right",
) -> int: ...

def find_span_mult(
    n: int,
    degree: int,
    u: float,
    knots: npt.NDArray[np.float64],
) -> tuple[int, int]: ...

def basis_funs(
    span: int,
    u: float,
    degree: int,
    knots: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...

def all_basis_funs(
    span: int,
    u: float,
    degree: int,
    knots: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...

def ders_basis_funs(
    span: int,
    u: float,
    degree: int,
    order: int,
    knots: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...

def one_basis_fun(
    degree: int,
    knots: npt.NDArray[np.float64],
    i: int,
    u: float,
) -> float: ...

def ders_one_basis_fun(
    degree: int,
    knots: npt.NDArray[np.float64],
    i: int,
    u: float,
    order: int,
) -> npt.NDArray[np.float64]: ...

def basis_matrix_csr(
    knots: npt.NDArray[np.float64],
    degree: int,
    params: npt.NDArray[np.float64],
    order: int = 0,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    tuple[int, int],
]: ...

def hodograph_matrix_csr(
    knots: npt.NDArray[np.float64],
    degree: int,
    order: int = 1,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    tuple[int, int],
]: ...

def generate_uniform_knots(
    degree: int,
    num_ctrlpts: int,
) -> npt.NDArray[np.float64]: ...

def generate_periodic_knots(
    degree: int,
    num_ctrlpts: int,
) -> npt.NDArray[np.float64]: ...

def is_clamped(
    knots: npt.NDArray[np.float64],
    degree: int,
) -> bool: ...

def is_periodic_knots(
    knots: npt.NDArray[np.float64],
    degree: int,
    tol: float = 1e-12,
) -> bool: ...

def make_compatible(
    curves: Sequence[NurbsCurve],
    knot_tol: float = 1e-12,
) -> list[NurbsCurve]: ...

def eval_ders_curves_batch(
    knots: npt.NDArray[np.float64],
    degree: int,
    ctrlpts_batch: npt.NDArray[np.float64],
    params: npt.NDArray[np.float64],
    order: int,
    weights: Optional[npt.NDArray[np.float64]] = None,
    side: _SideLiteral = "right",
    out: Optional[npt.NDArray[np.float64]] = None,
) -> npt.NDArray[np.float64]: ...

def average_knots(
    degree: int,
    params: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...

def average_knots_with_end_ders(
    degree: int,
    params: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...

def approx_knots(
    degree: int,
    num_ctrlpts: int,
    params: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...

def greville_abscissae(
    degree: int,
    knots: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...

def knot_multiplicity(
    knots: npt.NDArray[np.float64],
    u: float,
) -> int: ...

def merge_close_knots(
    knots: npt.NDArray[np.float64],
    tol: float,
) -> npt.NDArray[np.float64]: ...

def parameterize_points(
    points: npt.NDArray[np.float64],
    method: _ParamMethodLiteral = "chord",
) -> npt.NDArray[np.float64]: ...

def parameterize_closed_points(
    points: npt.NDArray[np.float64],
    method: _ParamMethodLiteral = "chord",
) -> npt.NDArray[np.float64]: ...

def parameterize_grid(
    points: npt.NDArray[np.float64],
    method: _ParamMethodLiteral = "chord",
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...

def deduplicate_consecutive_points(
    points: npt.NDArray[np.float64],
    tol: float = 0.0,
) -> npt.NDArray[np.float64]: ...

def binomial(n: int, k: int) -> float: ...

def horner1(
    coeffs: npt.NDArray[np.float64],
    u: float,
) -> npt.NDArray[np.float64]: ...

def bernstein(i: int, n: int, u: float) -> float: ...

def all_bernstein(n: int, u: float) -> npt.NDArray[np.float64]: ...

def point_on_bezier_curve(
    ctrlpts: npt.NDArray[np.float64],
    u: float,
) -> npt.NDArray[np.float64]: ...

def de_casteljau1(
    ctrlpts: npt.NDArray[np.float64],
    u: float,
) -> npt.NDArray[np.float64]: ...

def horner2(
    coeffs: npt.NDArray[np.float64],
    u: float,
    v: float,
) -> npt.NDArray[np.float64]: ...

def de_casteljau2(
    ctrlpts: npt.NDArray[np.float64],
    u: float,
    v: float,
) -> npt.NDArray[np.float64]: ...

class Aabb:
    @property
    def min(self) -> npt.NDArray[np.float64]: ...

    @property
    def max(self) -> npt.NDArray[np.float64]: ...

    @property
    def dim(self) -> int: ...

    def distance_sq_to_point(self, point: npt.NDArray[np.float64]) -> float: ...

    def distance_to_point(self, point: npt.NDArray[np.float64]) -> float: ...

    def contains_point(self, point: npt.NDArray[np.float64]) -> bool: ...

    def intersects(self, other: Aabb) -> bool: ...

class ProjectionResult:
    @property
    def u(self) -> float: ...

    @property
    def point(self) -> npt.NDArray[np.float64]: ...

    @property
    def distance(self) -> float: ...

    @property
    def iterations(self) -> int: ...

    @property
    def converged(self) -> bool: ...

class BatchProjection:
    @property
    def params(self) -> npt.NDArray[np.float64]: ...

    @property
    def points(self) -> npt.NDArray[np.float64]: ...

    @property
    def distances(self) -> npt.NDArray[np.float64]: ...

    @property
    def iterations(self) -> npt.NDArray[np.uintp]: ...

    @property
    def converged(self) -> npt.NDArray[np.bool_]: ...

    def __len__(self) -> int: ...

def hull_aabb(curve: NurbsCurve) -> Aabb: ...

class FitResult:
    @property
    def curve(self) -> NurbsCurve: ...

    @property
    def max_error(self) -> float: ...

    @property
    def rms_error(self) -> float: ...

    @property
    def iterations(self) -> int: ...

    @property
    def converged(self) -> bool: ...

def solve_tridiagonal(
    sub: npt.NDArray[np.float64],
    diag: npt.NDArray[np.float64],
    sup: npt.NDArray[np.float64],
    rhs: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...

def interpolate_curve(
    points: npt.NDArray[np.float64],
    degree: int,
    method: _ParamMethodLiteral = "chord",
    periodic: bool = False,
    params: Optional[npt.NDArray[np.float64]] = None,
    knots: Optional[npt.NDArray[np.float64]] = None,
) -> NurbsCurve: ...

def interpolate_cubic_with_tangents(
    points: npt.NDArray[np.float64],
    d0: npt.NDArray[np.float64],
    dn: npt.NDArray[np.float64],
    method: _ParamMethodLiteral = "chord",
    params: Optional[npt.NDArray[np.float64]] = None,
) -> NurbsCurve: ...

def interpolate_curve_end_derivs(
    points: npt.NDArray[np.float64],
    degree: int,
    d0: npt.NDArray[np.float64],
    dn: npt.NDArray[np.float64],
    method: _ParamMethodLiteral = "chord",
    params: Optional[npt.NDArray[np.float64]] = None,
) -> NurbsCurve: ...

def interpolate_curve_hermite(
    points: npt.NDArray[np.float64],
    derivs: npt.NDArray[np.float64],
    degree: int = 3,
    method: _ParamMethodLiteral = "chord",
    params: Optional[npt.NDArray[np.float64]] = None,
) -> NurbsCurve: ...

def knot_removal_error_bound(
    curve: NurbsCurve,
    knot_index: int,
) -> float: ...

def remove_knots_bounded(
    curve: NurbsCurve,
    params: npt.NDArray[np.float64],
    max_error: float,
    initial_errors: Optional[npt.NDArray[np.float64]] = None,
) -> tuple[NurbsCurve, npt.NDArray[np.float64]]: ...

def approximate_curve(
    points: npt.NDArray[np.float64],
    degree: int,
    num_ctrlpts: int,
    method: _ParamMethodLiteral = "chord",
    pin_endpoints: bool = True,
    smoothing_lambda: float = 0.0,
    params: Optional[npt.NDArray[np.float64]] = None,
    knots: Optional[npt.NDArray[np.float64]] = None,
) -> FitResult: ...

def approximate_curve_constrained(
    points: npt.NDArray[np.float64],
    degree: int,
    num_ctrlpts: int,
    point_weights: Optional[npt.NDArray[np.float64]] = None,
    point_constraints: Optional[Sequence[tuple[float, npt.NDArray[np.float64]]]] = None,
    deriv_constraints: Optional[Sequence[tuple[float, npt.NDArray[np.float64]]]] = None,
    method: _ParamMethodLiteral = "chord",
    smoothing_lambda: float = 0.0,
    params: Optional[npt.NDArray[np.float64]] = None,
    knots: Optional[npt.NDArray[np.float64]] = None,
) -> FitResult: ...

def approximate_curve_to_tolerance(
    points: npt.NDArray[np.float64],
    degree: int,
    max_error: float,
    method: _ParamMethodLiteral = "chord",
    max_iter: int = 32,
    smoothing_lambda: float = 0.0,
    param_correct_iters: int = 2,
) -> FitResult: ...

def estimate_tangents(
    points: npt.NDArray[np.float64],
    method: _TangentMethodLiteral = "akima",
) -> npt.NDArray[np.float64]: ...

def interp_local_parabolic(
    points: npt.NDArray[np.float64],
    method: _TangentMethodLiteral = "akima",
) -> NurbsCurve: ...

def interp_local_cubic(
    points: npt.NDArray[np.float64],
    method: _TangentMethodLiteral = "akima",
) -> NurbsCurve: ...

def approx_local_cubic(
    points: npt.NDArray[np.float64],
    max_error: float,
    method: _TangentMethodLiteral = "akima",
    corner_angle_deg: float = 45.0,
) -> FitResult: ...

class ConicBezierArc:
    @property
    def p0(self) -> npt.NDArray[np.float64]: ...

    @property
    def p1(self) -> npt.NDArray[np.float64]: ...

    @property
    def p2(self) -> npt.NDArray[np.float64]: ...

    @property
    def w1(self) -> float: ...

    @property
    def dim(self) -> int: ...

    def eval(self, u: float) -> npt.NDArray[np.float64]: ...

    def split(self) -> tuple[ConicBezierArc, ConicBezierArc]: ...

    def to_nurbs_curve(self) -> NurbsCurve: ...

class ConicFitResult:
    @property
    def curve(self) -> NurbsCurve: ...

    @property
    def conic_type(self) -> _ConicTypeLiteral: ...

    @property
    def implicit_coeffs(self) -> npt.NDArray[np.float64]: ...

    @property
    def max_error(self) -> float: ...

    @property
    def rms_error(self) -> float: ...

    @property
    def converged(self) -> bool: ...

def make_nurbs_circle(
    center: npt.NDArray[np.float64],
    x_axis: npt.NDArray[np.float64],
    y_axis: npt.NDArray[np.float64],
    radius: float,
    theta_start: float = 0.0,
    theta_end: float = ...,
) -> NurbsCurve: ...

def make_one_conic_arc(
    p0: npt.NDArray[np.float64],
    t0: npt.NDArray[np.float64],
    p2: npt.NDArray[np.float64],
    t2: npt.NDArray[np.float64],
    p: npt.NDArray[np.float64],
) -> ConicBezierArc: ...

def make_open_conic(
    p0: npt.NDArray[np.float64],
    t0: npt.NDArray[np.float64],
    p2: npt.NDArray[np.float64],
    t2: npt.NDArray[np.float64],
    p: npt.NDArray[np.float64],
) -> NurbsCurve: ...

def conic_shape_factor(w0: float, w1: float, w2: float) -> float: ...

def classify_conic_bezier(
    p0: npt.NDArray[np.float64],
    p1: npt.NDArray[np.float64],
    p2: npt.NDArray[np.float64],
    w0: float,
    w1: float,
    w2: float,
) -> _ConicTypeLiteral: ...

def classify_implicit_conic(
    coeffs: npt.NDArray[np.float64],
) -> _ConicTypeLiteral: ...

def implicit_to_rational_conic(
    coeffs: npt.NDArray[np.float64],
    p0: npt.NDArray[np.float64],
    p2: npt.NDArray[np.float64],
    p_mid: npt.NDArray[np.float64],
) -> NurbsCurve: ...

def rational_conic_to_implicit(
    curve: NurbsCurve,
) -> npt.NDArray[np.float64]: ...

def make_higher_order_circle(
    center: npt.NDArray[np.float64],
    x_axis: npt.NDArray[np.float64],
    y_axis: npt.NDArray[np.float64],
    radius: float,
    degree: int = 5,
) -> NurbsCurve: ...

def interp_local_rat_quadratic(
    points: npt.NDArray[np.float64],
    method: _TangentMethodLiteral = "akima",
) -> NurbsCurve: ...

def approx_local_rat_quadratic(
    points: npt.NDArray[np.float64],
    max_error: float,
    method: _TangentMethodLiteral = "akima",
    corner_angle_deg: float = 45.0,
) -> FitResult: ...

def fit_rational_fixed_weights(
    points: npt.NDArray[np.float64],
    degree: int,
    weights: npt.NDArray[np.float64],
    pin_endpoints: bool = True,
    smoothing_lambda: float = 0.0,
    method: _ParamMethodLiteral = "chord",
    params: Optional[npt.NDArray[np.float64]] = None,
    knots: Optional[npt.NDArray[np.float64]] = None,
) -> FitResult: ...

def rational_curve_jacobians(
    curve: NurbsCurve,
    params: npt.NDArray[np.float64],
    fix_last_weight: bool = False,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...

def fit_rational_curve(
    points: npt.NDArray[np.float64],
    degree: int,
    num_ctrlpts: int,
    method: _ParamMethodLiteral = "chord",
    strategy: _RationalStrategyLiteral = "auto",
    reparam: _ReparamModeLiteral = "schur_odr",
    pin_endpoints: bool = True,
    smoothing_lambda: float = 0.0,
    weight_reg_lambda: float = 0.0,
    max_weight_ratio: float = 100.0,
    max_iter: int = 60,
    tol: float = 1e-10,
    use_sk_init: bool = True,
    params: Optional[npt.NDArray[np.float64]] = None,
    knots: Optional[npt.NDArray[np.float64]] = None,
    init_weights: Optional[npt.NDArray[np.float64]] = None,
) -> FitResult: ...

def fit_conic_arc(
    points: npt.NDArray[np.float64],
    refine: bool = True,
) -> ConicFitResult: ...

class NurbsCurve:
    def __init__(
        self,
        degree: int,
        ctrlpts: npt.ArrayLike,
        knots: npt.ArrayLike,
        weights: Optional[npt.ArrayLike] = None,
    ) -> None: ...

    def __repr__(self) -> str: ...

    def __reduce__(self) -> tuple[type[NurbsCurve], tuple[Any, ...]]: ...

    @property
    def degree(self) -> int: ...

    @property
    def dim(self) -> int: ...

    @property
    def num_ctrlpts(self) -> int: ...

    @property
    def is_rational(self) -> bool: ...

    @property
    def is_clamped(self) -> bool: ...

    @property
    def domain(self) -> tuple[float, float]: ...

    @property
    def ctrlpts(self) -> npt.NDArray[np.float64]: ...

    @property
    def knots(self) -> npt.NDArray[np.float64]: ...

    @property
    def weights(self) -> Optional[npt.NDArray[np.float64]]: ...

    def eval(self, u: float) -> npt.NDArray[np.float64]: ...

    def eval_batch(
        self,
        u: npt.NDArray[np.float64],
        out: Optional[npt.NDArray[np.float64]] = None,
    ) -> npt.NDArray[np.float64]: ...

    def basis_matrix_csr(
        self,
        params: npt.NDArray[np.float64],
        order: int = 0,
        rational: bool = False,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.int64],
        npt.NDArray[np.int64],
        tuple[int, int],
    ]: ...

    def eval_ders(
        self,
        u: float,
        order: int,
        side: _SideLiteral = "right",
    ) -> npt.NDArray[np.float64]: ...

    def eval_ders_batch(
        self,
        u: npt.NDArray[np.float64],
        order: int,
        side: _SideLiteral = "right",
        out: Optional[npt.NDArray[np.float64]] = None,
    ) -> npt.NDArray[np.float64]: ...

    def eval_ders_via_cpts(
        self,
        u: float,
        order: int,
        side: _SideLiteral = "right",
    ) -> npt.NDArray[np.float64]: ...

    def deriv_ctrlpts(
        self,
        order: int,
        r1: Optional[int] = None,
        r2: Optional[int] = None,
    ) -> list[npt.NDArray[np.float64]]: ...

    def derivative_curve(self, order: int) -> NurbsCurve: ...

    def tangent(
        self,
        u: float,
        side: _SideLiteral = "right",
    ) -> npt.NDArray[np.float64]: ...

    def tangent_batch(
        self,
        u: npt.NDArray[np.float64],
        side: _SideLiteral = "right",
    ) -> npt.NDArray[np.float64]: ...

    def curvature(
        self,
        u: float,
        side: _SideLiteral = "right",
    ) -> float: ...

    def curvature_batch(
        self,
        u: npt.NDArray[np.float64],
        side: _SideLiteral = "right",
    ) -> npt.NDArray[np.float64]: ...

    def signed_curvature_2d(
        self,
        u: float,
        side: _SideLiteral = "right",
    ) -> float: ...

    def signed_curvature_2d_batch(
        self,
        u: npt.NDArray[np.float64],
        side: _SideLiteral = "right",
    ) -> npt.NDArray[np.float64]: ...

    def arc_length(
        self,
        u0: Optional[float] = None,
        u1: Optional[float] = None,
        tol: Optional[float] = None,
    ) -> float: ...

    def param_at_length(
        self,
        target_length: float,
        tol: Optional[float] = None,
    ) -> float: ...

    def arc_length_params(
        self,
        num_samples: int,
        tol: Optional[float] = None,
    ) -> npt.NDArray[np.float64]: ...

    def resample_arc_length(
        self,
        num_samples: int,
        tol: Optional[float] = None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...

    def is_periodic(self, tol: float = 1e-12) -> bool: ...

    def insert_knot(self, u: float, times: int = 1) -> NurbsCurve: ...

    def eval_corner_cut(self, u: float) -> npt.NDArray[np.float64]: ...

    def refine_knots(self, new_knots: npt.NDArray[np.float64]) -> NurbsCurve: ...

    def split(self, u: float) -> tuple[NurbsCurve, NurbsCurve]: ...

    def decompose_bezier(self) -> list[NurbsCurve]: ...

    def remove_knot(
        self,
        u: float,
        num: int = 1,
        tol: Optional[float] = None,
    ) -> tuple[NurbsCurve, int]: ...

    def elevate_degree(self, times: int = 1) -> NurbsCurve: ...

    def degree_reduce(self, tol: Optional[float] = None) -> tuple[NurbsCurve, float]: ...

    def clamp(self) -> NurbsCurve: ...

    def unclamp(self) -> NurbsCurve: ...

    def reverse(self) -> NurbsCurve: ...

    def transform_affine(
        self,
        matrix: npt.NDArray[np.float64],
        translation: npt.NDArray[np.float64],
    ) -> NurbsCurve: ...

    def transform_projective(
        self,
        matrix: npt.NDArray[np.float64],
    ) -> NurbsCurve: ...

    def reparameterize_linear(
        self,
        s_min: float = 0.0,
        s_max: float = 1.0,
    ) -> NurbsCurve: ...

    def reparameterize_mobius(
        self,
        alpha: float,
        beta: float,
        gamma: float,
        delta: float,
    ) -> NurbsCurve: ...

    def hull_aabb(self) -> Aabb: ...

    def project_point(
        self,
        target: npt.NDArray[np.float64],
        init_u: Optional[float] = None,
        point_tol: Optional[float] = None,
        cosine_tol: float = 1e-12,
        max_iter: int = 64,
        samples_per_span: int = 0,
        top_k: int = 4,
        periodic: Optional[bool] = None,
    ) -> ProjectionResult: ...

    def project_points_batch(
        self,
        targets: npt.NDArray[np.float64],
        init_u: Optional[npt.NDArray[np.float64]] = None,
        point_tol: Optional[float] = None,
        cosine_tol: float = 1e-12,
        max_iter: int = 64,
        samples_per_span: int = 0,
        top_k: int = 4,
        periodic: Optional[bool] = None,
    ) -> BatchProjection: ...

class PowerBasisSegment:
    def __init__(
        self,
        degree: int,
        u_start: float,
        u_end: float,
        coeffs: npt.NDArray[np.float64],
        weight_coeffs: Optional[npt.NDArray[np.float64]] = None,
        local_domain: bool = True,
    ) -> None: ...
    @property
    def degree(self) -> int: ...
    @property
    def dim(self) -> int: ...
    @property
    def u_start(self) -> float: ...
    @property
    def u_end(self) -> float: ...
    @property
    def local_domain(self) -> bool: ...
    @property
    def coeffs(self) -> npt.NDArray[np.float64]: ...
    @property
    def weight_coeffs(self) -> Optional[npt.NDArray[np.float64]]: ...
    def eval(self, u: float) -> npt.NDArray[np.float64]: ...

def bezier_to_power_matrix(degree: int) -> npt.NDArray[np.float64]: ...

def power_to_bezier_matrix(degree: int) -> npt.NDArray[np.float64]: ...

def bspline_to_piecewise_power(
    curve: NurbsCurve,
    local_domain: bool = True,
) -> list[PowerBasisSegment]: ...

def piecewise_power_to_bspline(
    segments: Sequence[PowerBasisSegment],
    remove_tol: float = 1e-10,
) -> NurbsCurve: ...

def canonicalize_curve_for_exchange(
    curve: NurbsCurve,
    knot_tol: float = 1e-12,
) -> NurbsCurve: ...

def canonicalize_surface_for_exchange(
    surface: NurbsSurface,
    knot_tol: float = 1e-12,
) -> NurbsSurface: ...

def reposition_point(
    curve: NurbsCurve,
    u: float,
    ctrlpt_index: int,
    target: npt.NDArray[np.float64],
) -> NurbsCurve: ...

def modify_weight(
    curve: NurbsCurve,
    u: float,
    ctrlpt_index: int,
    alpha: float,
) -> NurbsCurve: ...

def modify_two_weights(
    curve: NurbsCurve,
    u: float,
    first_index: int,
    beta: float,
) -> NurbsCurve: ...

def constrained_modify(
    curve: NurbsCurve,
    point_constraints: Optional[Sequence[tuple[float, npt.NDArray[np.float64]]]] = None,
    deriv_constraints: Optional[Sequence[tuple[float, npt.NDArray[np.float64]]]] = None,
) -> NurbsCurve: ...

class SurfaceCurvature:
    @property
    def gaussian(self) -> float: ...

    @property
    def mean(self) -> float: ...

    @property
    def principal_min(self) -> float: ...

    @property
    def principal_max(self) -> float: ...

    @property
    def normal(self) -> npt.NDArray[np.float64]: ...

    @property
    def degenerate(self) -> bool: ...

class SurfaceTangentInversion:
    @property
    def du(self) -> float: ...

    @property
    def dv(self) -> float: ...

    @property
    def normal_residual(self) -> float: ...

class SurfaceProjectionResult:
    @property
    def u(self) -> float: ...

    @property
    def v(self) -> float: ...

    @property
    def point(self) -> npt.NDArray[np.float64]: ...

    @property
    def distance(self) -> float: ...

    @property
    def iterations(self) -> int: ...

    @property
    def converged(self) -> bool: ...

class BatchSurfaceProjection:
    @property
    def params_u(self) -> npt.NDArray[np.float64]: ...

    @property
    def params_v(self) -> npt.NDArray[np.float64]: ...

    @property
    def points(self) -> npt.NDArray[np.float64]: ...

    @property
    def distances(self) -> npt.NDArray[np.float64]: ...

    @property
    def iterations(self) -> npt.NDArray[np.uintp]: ...

    @property
    def converged(self) -> npt.NDArray[np.bool_]: ...

    def __len__(self) -> int: ...

class TriangleMesh:
    @property
    def vertices(self) -> npt.NDArray[np.float64]: ...

    @property
    def normals(self) -> npt.NDArray[np.float64]: ...

    @property
    def uvs(self) -> npt.NDArray[np.float64]: ...

    @property
    def faces(self) -> npt.NDArray[np.uint32]: ...

    @property
    def num_vertices(self) -> int: ...

    @property
    def num_faces(self) -> int: ...

    def __repr__(self) -> str: ...

class NurbsSurface:
    def __init__(
        self,
        degree_u: int,
        degree_v: int,
        ctrlpts: npt.ArrayLike,
        knots_u: npt.ArrayLike,
        knots_v: npt.ArrayLike,
        weights: Optional[npt.ArrayLike] = None,
    ) -> None: ...

    def __repr__(self) -> str: ...

    def __reduce__(self) -> tuple[type[NurbsSurface], tuple[Any, ...]]: ...

    @property
    def degree_u(self) -> int: ...

    @property
    def degree_v(self) -> int: ...

    @property
    def dim(self) -> int: ...

    @property
    def num_ctrlpts_u(self) -> int: ...

    @property
    def num_ctrlpts_v(self) -> int: ...

    @property
    def is_rational(self) -> bool: ...

    @property
    def is_clamped_u(self) -> bool: ...

    @property
    def is_clamped_v(self) -> bool: ...

    @property
    def domain_u(self) -> tuple[float, float]: ...

    @property
    def domain_v(self) -> tuple[float, float]: ...

    @property
    def ctrlpts(self) -> npt.NDArray[np.float64]: ...

    @property
    def knots_u(self) -> npt.NDArray[np.float64]: ...

    @property
    def knots_v(self) -> npt.NDArray[np.float64]: ...

    @property
    def weights(self) -> Optional[npt.NDArray[np.float64]]: ...

    def eval(self, u: float, v: float) -> npt.NDArray[np.float64]: ...

    def eval_batch(
        self,
        us: npt.NDArray[np.float64],
        vs: npt.NDArray[np.float64],
        out: Optional[npt.NDArray[np.float64]] = None,
    ) -> npt.NDArray[np.float64]: ...

    def eval_grid(
        self,
        us: npt.NDArray[np.float64],
        vs: npt.NDArray[np.float64],
        out: Optional[npt.NDArray[np.float64]] = None,
    ) -> npt.NDArray[np.float64]: ...

    def tessellate_uniform(
        self,
        nu: int = 16,
        nv: int = 16,
    ) -> TriangleMesh: ...

    def tessellate_adaptive(
        self,
        chord_tol: float = 1e-2,
        max_depth: int = 6,
    ) -> TriangleMesh: ...

    def eval_ders(
        self,
        u: float,
        v: float,
        order: int,
        side_u: _SideLiteral = "right",
        side_v: _SideLiteral = "right",
    ) -> npt.NDArray[np.float64]: ...

    def eval_ders_batch(
        self,
        us: npt.NDArray[np.float64],
        vs: npt.NDArray[np.float64],
        order: int,
    ) -> npt.NDArray[np.float64]: ...

    def eval_ders_via_cpts(
        self,
        u: float,
        v: float,
        order: int,
        side_u: _SideLiteral = "right",
        side_v: _SideLiteral = "right",
    ) -> npt.NDArray[np.float64]: ...

    def normal(
        self,
        u: float,
        v: float,
        side_u: _SideLiteral = "right",
        side_v: _SideLiteral = "right",
    ) -> npt.NDArray[np.float64]: ...

    def normal_batch(
        self,
        us: npt.NDArray[np.float64],
        vs: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]: ...

    def curvature(self, u: float, v: float) -> SurfaceCurvature: ...

    def invert_tangent(
        self,
        u: float,
        v: float,
        tangent: npt.NDArray[np.float64],
    ) -> SurfaceTangentInversion: ...

    def hull_aabb(self) -> Aabb: ...

    def project_point(
        self,
        target: npt.NDArray[np.float64],
        init_uv: Optional[tuple[float, float]] = None,
        point_tol: Optional[float] = None,
        cosine_tol: float = 1e-12,
        max_iter: int = 64,
        samples_per_span_u: int = 0,
        samples_per_span_v: int = 0,
        top_k: int = 4,
    ) -> SurfaceProjectionResult: ...

    def project_points_batch(
        self,
        targets: npt.NDArray[np.float64],
        point_tol: Optional[float] = None,
        cosine_tol: float = 1e-12,
        max_iter: int = 64,
        samples_per_span_u: int = 0,
        samples_per_span_v: int = 0,
        top_k: int = 4,
    ) -> BatchSurfaceProjection: ...

    def is_periodic_u(self, tol: float = 1e-12) -> bool: ...

    def is_periodic_v(self, tol: float = 1e-12) -> bool: ...

    def insert_knot_u(self, u: float, times: int = 1) -> NurbsSurface: ...

    def insert_knot_v(self, v: float, times: int = 1) -> NurbsSurface: ...

    def refine_knots_u(self, new_knots: npt.NDArray[np.float64]) -> NurbsSurface: ...

    def refine_knots_v(self, new_knots: npt.NDArray[np.float64]) -> NurbsSurface: ...

    def refine_knots(
        self,
        new_knots_u: Optional[npt.NDArray[np.float64]] = None,
        new_knots_v: Optional[npt.NDArray[np.float64]] = None,
    ) -> NurbsSurface: ...

    def split_u(self, u: float) -> tuple[NurbsSurface, NurbsSurface]: ...

    def split_v(self, v: float) -> tuple[NurbsSurface, NurbsSurface]: ...

    def decompose_bezier(self) -> list[list[NurbsSurface]]: ...

    def remove_knot_u(
        self,
        u: float,
        num: int = 1,
        tol: Optional[float] = None,
    ) -> tuple[NurbsSurface, int]: ...

    def remove_knot_v(
        self,
        v: float,
        num: int = 1,
        tol: Optional[float] = None,
    ) -> tuple[NurbsSurface, int]: ...

    def elevate_degree_u(self, times: int = 1) -> NurbsSurface: ...

    def elevate_degree_v(self, times: int = 1) -> NurbsSurface: ...

    def degree_reduce_u(self, tol: Optional[float] = None) -> tuple[NurbsSurface, float]: ...

    def degree_reduce_v(self, tol: Optional[float] = None) -> tuple[NurbsSurface, float]: ...

    def clamp_u(self) -> NurbsSurface: ...

    def clamp_v(self) -> NurbsSurface: ...

    def clamp(self) -> NurbsSurface: ...

    def unclamp_u(self) -> NurbsSurface: ...

    def unclamp_v(self) -> NurbsSurface: ...

    def unclamp(self) -> NurbsSurface: ...

    def reverse_u(self) -> NurbsSurface: ...

    def reverse_v(self) -> NurbsSurface: ...

    def swap_uv(self) -> NurbsSurface: ...

    def reparameterize_linear_u(
        self,
        s_min: float = 0.0,
        s_max: float = 1.0,
    ) -> NurbsSurface: ...

    def reparameterize_linear_v(
        self,
        t_min: float = 0.0,
        t_max: float = 1.0,
    ) -> NurbsSurface: ...

    def basis_matrices_csr(
        self,
        us: npt.NDArray[np.float64],
        vs: npt.NDArray[np.float64],
        deriv_u: int = 0,
        deriv_v: int = 0,
    ) -> tuple[
        tuple[
            npt.NDArray[np.float64],
            npt.NDArray[np.int64],
            npt.NDArray[np.int64],
            tuple[int, int],
        ],
        tuple[
            npt.NDArray[np.float64],
            npt.NDArray[np.int64],
            npt.NDArray[np.int64],
            tuple[int, int],
        ],
    ]: ...

    def basis_matrix_csr(
        self,
        us: npt.NDArray[np.float64],
        vs: npt.NDArray[np.float64],
        deriv_u: int = 0,
        deriv_v: int = 0,
        rational: bool = False,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.int64],
        npt.NDArray[np.int64],
        tuple[int, int],
    ]: ...

    def transform_affine(
        self,
        matrix: npt.NDArray[np.float64],
        translation: npt.NDArray[np.float64],
    ) -> NurbsSurface: ...

    def transform_projective(
        self,
        matrix: npt.NDArray[np.float64],
    ) -> NurbsSurface: ...

    def extract_iso_u(self, u: float) -> NurbsCurve: ...

    def extract_iso_v(self, v: float) -> NurbsCurve: ...

class SurfaceFitResult:
    @property
    def surface(self) -> NurbsSurface: ...

    @property
    def max_error(self) -> float: ...

    @property
    def rms_error(self) -> float: ...

def interpolate_surface(
    grid: npt.NDArray[np.float64],
    degree_u: int,
    degree_v: int,
    method: _ParamMethodLiteral = "chord",
) -> NurbsSurface: ...

def local_interpolate_surface(
    grid: npt.NDArray[np.float64],
    tangent_method: _TangentMethodLiteral = "bessel",
) -> NurbsSurface: ...

def approximate_surface(
    grid: npt.NDArray[np.float64],
    degree_u: int,
    degree_v: int,
    num_ctrlpts_u: int,
    num_ctrlpts_v: int,
    method: _ParamMethodLiteral = "chord",
    pin_endpoints: bool = True,
    smoothing_lambda: float = 0.0,
) -> SurfaceFitResult: ...

class ScatteredSurfaceFitResult:
    @property
    def surface(self) -> NurbsSurface: ...

    @property
    def params_u(self) -> npt.NDArray[np.float64]: ...

    @property
    def params_v(self) -> npt.NDArray[np.float64]: ...

    @property
    def max_error(self) -> float: ...

    @property
    def rms_error(self) -> float: ...

    @property
    def iterations(self) -> int: ...

    @property
    def converged(self) -> bool: ...

def fit_rational_surface(
    points: npt.NDArray[np.float64],
    degree_u: int,
    degree_v: int,
    num_ctrlpts_u: int,
    num_ctrlpts_v: int,
    *,
    init_mode: _SurfaceInitModeLiteral = "auto",
    smoothing_lambda: float = 0.0,
    reparameterize: bool = False,
    max_iter: int = 60,
    tol: float = 1e-11,
    point_weights: Optional[npt.NDArray[np.float64]] = None,
    params_u: Optional[npt.NDArray[np.float64]] = None,
    params_v: Optional[npt.NDArray[np.float64]] = None,
    initial_surface: Optional[NurbsSurface] = None,
    knots_u: Optional[npt.NDArray[np.float64]] = None,
    knots_v: Optional[npt.NDArray[np.float64]] = None,
) -> ScatteredSurfaceFitResult: ...

def fit_scattered_surface(
    points: npt.NDArray[np.float64],
    degree_u: int,
    degree_v: int,
    num_ctrlpts_u: int,
    num_ctrlpts_v: int,
    init_mode: _SurfaceInitModeLiteral = "auto",
    smoothing_lambda: float = 0.0,
    reparam: _ScatteredReparamModeLiteral = "sdm",
    max_iter: int = 20,
    tol: float = 1e-10,
    point_weights: Optional[npt.NDArray[np.float64]] = None,
    params_u: Optional[npt.NDArray[np.float64]] = None,
    params_v: Optional[npt.NDArray[np.float64]] = None,
    initial_surface: Optional[NurbsSurface] = None,
    knots_u: Optional[npt.NDArray[np.float64]] = None,
    knots_v: Optional[npt.NDArray[np.float64]] = None,
) -> ScatteredSurfaceFitResult: ...

class CoonsSurfaceResult:
    @property
    def surface(self) -> NurbsSurface: ...

    @property
    def max_corner_twist_mismatch(self) -> float: ...

def make_bilinear_surface(
    p00: npt.NDArray[np.float64],
    p10: npt.NDArray[np.float64],
    p01: npt.NDArray[np.float64],
    p11: npt.NDArray[np.float64],
) -> NurbsSurface: ...

def make_extruded_surface(
    profile: NurbsCurve,
    direction: npt.NDArray[np.float64],
    distance: float = 1.0,
) -> NurbsSurface: ...

def make_ruled_surface(
    curve0: NurbsCurve,
    curve1: NurbsCurve,
) -> NurbsSurface: ...

def make_revolved_surface(
    profile: NurbsCurve,
    axis_origin: npt.NDArray[np.float64],
    axis_dir: npt.NDArray[np.float64],
    angle: float = ...,
) -> NurbsSurface: ...

def make_spherical_triangle(
    center: npt.NDArray[np.float64],
    radius: float,
    dir_a: npt.NDArray[np.float64],
    dir_b: npt.NDArray[np.float64],
    dir_c: npt.NDArray[np.float64],
) -> NurbsSurface: ...

def scale_surface_nonuniform(
    surface: NurbsSurface,
    center: npt.NDArray[np.float64],
    scales: npt.NDArray[np.float64],
    frame: Optional[npt.NDArray[np.float64]] = None,
) -> NurbsSurface: ...

def make_swung_surface(
    profile: NurbsCurve,
    trajectory: NurbsCurve,
    alpha: float = 1.0,
) -> NurbsSurface: ...

def loft_curves(
    sections: Sequence[NurbsCurve],
    degree_v: int = 3,
    v_params: Optional[npt.NDArray[np.float64]] = None,
) -> NurbsSurface: ...

def make_sweep_surface_interp(
    section: NurbsCurve,
    trajectory: NurbsCurve,
    num_sections: int = 16,
    degree_v: int = 3,
    frame_mode: _SweepFrameModeLiteral = "rmf",
    scales: Optional[npt.NDArray[np.float64]] = None,
) -> NurbsSurface: ...

def make_sweep_surface_translational(
    section: NurbsCurve,
    trajectory: NurbsCurve,
    ref_point: Optional[npt.NDArray[np.float64]] = None,
) -> NurbsSurface: ...

def make_sweep_surface_noninterp(
    section: NurbsCurve,
    trajectory: NurbsCurve,
    num_frames: int = 16,
    frame_mode: _SweepFrameModeLiteral = "rmf",
    scales: Optional[npt.NDArray[np.float64]] = None,
) -> NurbsSurface: ...

def make_coons_surface(
    c0: NurbsCurve,
    c1: NurbsCurve,
    d0: NurbsCurve,
    d1: NurbsCurve,
    corner_tol: Optional[float] = None,
) -> CoonsSurfaceResult: ...

def make_gordon_surface(
    u_curves: Sequence[NurbsCurve],
    v_curves: Sequence[NurbsCurve],
    u_params: npt.NDArray[np.float64],
    v_params: npt.NDArray[np.float64],
    tol: Optional[float] = None,
) -> NurbsSurface: ...

def reposition_surface_point(
    surface: NurbsSurface,
    u: float,
    v: float,
    idx_u: int,
    idx_v: int,
    target: npt.NDArray[np.float64],
) -> NurbsSurface: ...

def modify_surface_weight(
    surface: NurbsSurface,
    u: float,
    v: float,
    idx_u: int,
    idx_v: int,
    alpha: float,
) -> NurbsSurface: ...

def constrained_modify_surface(
    surface: NurbsSurface,
    constraints: Sequence[tuple[float, float, int, int, npt.NDArray[np.float64]]],
) -> NurbsSurface: ...

def warp_curve(
    curve: NurbsCurve,
    u_start: float,
    u_end: float,
    direction: npt.NDArray[np.float64],
    distance: float,
    refine_knots_count: int = 0,
) -> NurbsCurve: ...

def warp_surface(
    surface: NurbsSurface,
    u_range: tuple[float, float],
    v_range: tuple[float, float],
    direction: npt.NDArray[np.float64],
    distance: float,
    refine_u: int = 0,
    refine_v: int = 0,
) -> NurbsSurface: ...

def flatten_curve_to_plane(
    curve: NurbsCurve,
    u_start: float,
    u_end: float,
    plane_origin: npt.NDArray[np.float64],
    plane_normal: npt.NDArray[np.float64],
    auto_refine: bool = True,
) -> NurbsCurve: ...

def flatten_surface_to_plane(
    surface: NurbsSurface,
    u_range: tuple[float, float],
    v_range: tuple[float, float],
    plane_origin: npt.NDArray[np.float64],
    plane_normal: npt.NDArray[np.float64],
    auto_refine: bool = True,
) -> NurbsSurface: ...

def bend_curve(
    curve: NurbsCurve,
    u_start: float,
    u_end: float,
    attractor: npt.NDArray[np.float64],
    factor: float,
    refine_knots_count: int = 0,
) -> NurbsCurve: ...

def bend_surface(
    surface: NurbsSurface,
    u_range: tuple[float, float],
    v_range: tuple[float, float],
    attractor: npt.NDArray[np.float64],
    factor: float,
    refine_u: int = 0,
    refine_v: int = 0,
) -> NurbsSurface: ...

class CurveEvalVjp:
    @property
    def grad_u(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_ctrlpts(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_weights(self) -> Optional[npt.NDArray[np.float64]]: ...

class CurveEvalBatchVjp:
    @property
    def grad_u(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_ctrlpts(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_weights(self) -> Optional[npt.NDArray[np.float64]]: ...

class SurfaceEvalVjp:
    @property
    def grad_u(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_v(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_ctrlpts(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_weights(self) -> Optional[npt.NDArray[np.float64]]: ...

class SurfaceEvalBatchVjp:
    @property
    def grad_u(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_v(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_ctrlpts(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_weights(self) -> Optional[npt.NDArray[np.float64]]: ...

class CurveProjectDistanceVjp:
    @property
    def grad_targets(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_ctrlpts(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_weights(self) -> Optional[npt.NDArray[np.float64]]: ...

class SurfaceProjectDistanceVjp:
    @property
    def grad_targets(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_ctrlpts(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_weights(self) -> Optional[npt.NDArray[np.float64]]: ...

class CurveProjectVjp:
    @property
    def grad_targets(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_ctrlpts(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_weights(self) -> Optional[npt.NDArray[np.float64]]: ...
    @property
    def clamped(self) -> npt.NDArray[np.bool_]: ...
    @property
    def singular(self) -> npt.NDArray[np.bool_]: ...

class SurfaceProjectVjp:
    @property
    def grad_targets(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_ctrlpts(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_weights(self) -> Optional[npt.NDArray[np.float64]]: ...
    @property
    def clamped_u(self) -> npt.NDArray[np.bool_]: ...
    @property
    def clamped_v(self) -> npt.NDArray[np.bool_]: ...
    @property
    def singular(self) -> npt.NDArray[np.bool_]: ...

class CurveLsqDiffPlan:
    def __init__(
        self,
        params: npt.NDArray[np.float64],
        knots: npt.NDArray[np.float64],
        degree: int,
        num_ctrlpts: int,
        point_weights: Optional[npt.NDArray[np.float64]] = None,
        pin_endpoints: bool = True,
        smoothing_lambda: float = 0.0,
    ) -> None: ...
    @staticmethod
    def from_points(
        points: npt.NDArray[np.float64],
        degree: int,
        num_ctrlpts: int,
        method: _ParamMethodLiteral = "chord",
        point_weights: Optional[npt.NDArray[np.float64]] = None,
        pin_endpoints: bool = True,
        smoothing_lambda: float = 0.0,
        custom_params: Optional[npt.NDArray[np.float64]] = None,
        custom_knots: Optional[npt.NDArray[np.float64]] = None,
    ) -> tuple[CurveLsqDiffPlan, NurbsCurve]: ...
    @property
    def degree(self) -> int: ...
    @property
    def num_ctrlpts(self) -> int: ...
    @property
    def num_points(self) -> int: ...
    @property
    def pin_endpoints(self) -> bool: ...
    @property
    def smoothing_lambda(self) -> float: ...
    @property
    def params(self) -> npt.NDArray[np.float64]: ...
    @property
    def knots(self) -> npt.NDArray[np.float64]: ...
    def solve(self, points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
    def vjp(self, grad_ctrlpts: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
    def _vjp_full(
        self,
        points: npt.NDArray[np.float64],
        grad_ctrlpts: npt.NDArray[np.float64],
        method: _ParamMethodLiteral = "chord",
        custom_params: bool = False,
        custom_knots: bool = False,
        grad_params: Optional[npt.NDArray[np.float64]] = None,
        grad_knots: Optional[npt.NDArray[np.float64]] = None,
    ) -> npt.NDArray[np.float64]: ...

class SurfaceLsqDiffPlan:
    def __init__(
        self,
        params_u: npt.NDArray[np.float64],
        params_v: npt.NDArray[np.float64],
        knots_u: npt.NDArray[np.float64],
        knots_v: npt.NDArray[np.float64],
        degree_u: int,
        degree_v: int,
        num_ctrlpts_u: int,
        num_ctrlpts_v: int,
        pin_endpoints: bool = True,
        smoothing_lambda: float = 0.0,
    ) -> None: ...
    @staticmethod
    def from_grid(
        grid: npt.NDArray[np.float64],
        degree_u: int,
        degree_v: int,
        num_ctrlpts_u: int,
        num_ctrlpts_v: int,
        method: _ParamMethodLiteral = "chord",
        pin_endpoints: bool = True,
        smoothing_lambda: float = 0.0,
        custom_params_u: Optional[npt.NDArray[np.float64]] = None,
        custom_params_v: Optional[npt.NDArray[np.float64]] = None,
        custom_knots_u: Optional[npt.NDArray[np.float64]] = None,
        custom_knots_v: Optional[npt.NDArray[np.float64]] = None,
    ) -> tuple[SurfaceLsqDiffPlan, NurbsSurface]: ...
    @property
    def degree_u(self) -> int: ...
    @property
    def degree_v(self) -> int: ...
    @property
    def num_ctrlpts_u(self) -> int: ...
    @property
    def num_ctrlpts_v(self) -> int: ...
    @property
    def num_points_u(self) -> int: ...
    @property
    def num_points_v(self) -> int: ...
    @property
    def params_u(self) -> npt.NDArray[np.float64]: ...
    @property
    def params_v(self) -> npt.NDArray[np.float64]: ...
    @property
    def knots_u(self) -> npt.NDArray[np.float64]: ...
    @property
    def knots_v(self) -> npt.NDArray[np.float64]: ...
    @property
    def pin_endpoints(self) -> bool: ...
    @property
    def smoothing_lambda(self) -> float: ...
    def solve(self, grid: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
    def vjp(self, grad_ctrlpts: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
    def _vjp_full(
        self,
        grid: npt.NDArray[np.float64],
        grad_ctrlpts: npt.NDArray[np.float64],
        method: _ParamMethodLiteral = "chord",
        custom_params_u: bool = False,
        custom_params_v: bool = False,
        custom_knots_u: bool = False,
        custom_knots_v: bool = False,
        grad_params_u: Optional[npt.NDArray[np.float64]] = None,
        grad_params_v: Optional[npt.NDArray[np.float64]] = None,
        grad_knots_u: Optional[npt.NDArray[np.float64]] = None,
        grad_knots_v: Optional[npt.NDArray[np.float64]] = None,
    ) -> npt.NDArray[np.float64]: ...

def eval_surfaces_batch(
    knots_u: npt.NDArray[np.float64],
    knots_v: npt.NDArray[np.float64],
    degree_u: int,
    degree_v: int,
    ctrlpts_batch: npt.NDArray[np.float64],
    us: npt.NDArray[np.float64],
    vs: npt.NDArray[np.float64],
    weights: Optional[npt.NDArray[np.float64]] = None,
) -> npt.NDArray[np.float64]: ...

def eval_surfaces_grid_batch(
    knots_u: npt.NDArray[np.float64],
    knots_v: npt.NDArray[np.float64],
    degree_u: int,
    degree_v: int,
    ctrlpts_batch: npt.NDArray[np.float64],
    us: npt.NDArray[np.float64],
    vs: npt.NDArray[np.float64],
    weights: Optional[npt.NDArray[np.float64]] = None,
) -> npt.NDArray[np.float64]: ...

def curve_eval_vjp(
    curve: NurbsCurve,
    params: npt.NDArray[np.float64],
    grad_out: npt.NDArray[np.float64],
) -> CurveEvalVjp: ...

def curve_eval_vjp_batch(
    knots: npt.NDArray[np.float64],
    degree: int,
    ctrlpts_batch: npt.NDArray[np.float64],
    params: npt.NDArray[np.float64],
    grad_out: npt.NDArray[np.float64],
    weights: Optional[npt.NDArray[np.float64]] = None,
) -> CurveEvalBatchVjp: ...

def curve_eval_jvp(
    curve: NurbsCurve,
    params: npt.NDArray[np.float64],
    tan_u: Optional[npt.NDArray[np.float64]] = None,
    tan_ctrlpts: Optional[npt.NDArray[np.float64]] = None,
    tan_weights: Optional[npt.NDArray[np.float64]] = None,
) -> npt.NDArray[np.float64]: ...

def curve_eval_ders_vjp(
    curve: NurbsCurve,
    params: npt.NDArray[np.float64],
    order: int,
    grad_out: npt.NDArray[np.float64],
) -> CurveEvalVjp: ...

def curve_eval_ders_vjp_batch(
    knots: npt.NDArray[np.float64],
    degree: int,
    ctrlpts_batch: npt.NDArray[np.float64],
    params: npt.NDArray[np.float64],
    order: int,
    grad_out: npt.NDArray[np.float64],
    weights: Optional[npt.NDArray[np.float64]] = None,
) -> CurveEvalBatchVjp: ...

def curve_eval_ders_jvp(
    curve: NurbsCurve,
    params: npt.NDArray[np.float64],
    order: int,
    tan_u: Optional[npt.NDArray[np.float64]] = None,
    tan_ctrlpts: Optional[npt.NDArray[np.float64]] = None,
    tan_weights: Optional[npt.NDArray[np.float64]] = None,
) -> npt.NDArray[np.float64]: ...

def surface_eval_vjp(
    surface: NurbsSurface,
    us: npt.NDArray[np.float64],
    vs: npt.NDArray[np.float64],
    grad_out: npt.NDArray[np.float64],
) -> SurfaceEvalVjp: ...

def surface_eval_vjp_batch(
    knots_u: npt.NDArray[np.float64],
    knots_v: npt.NDArray[np.float64],
    degree_u: int,
    degree_v: int,
    ctrlpts_batch: npt.NDArray[np.float64],
    us: npt.NDArray[np.float64],
    vs: npt.NDArray[np.float64],
    grad_out: npt.NDArray[np.float64],
    weights: Optional[npt.NDArray[np.float64]] = None,
) -> SurfaceEvalBatchVjp: ...

def surface_eval_jvp(
    surface: NurbsSurface,
    us: npt.NDArray[np.float64],
    vs: npt.NDArray[np.float64],
    tan_u: Optional[npt.NDArray[np.float64]] = None,
    tan_v: Optional[npt.NDArray[np.float64]] = None,
    tan_ctrlpts: Optional[npt.NDArray[np.float64]] = None,
    tan_weights: Optional[npt.NDArray[np.float64]] = None,
) -> npt.NDArray[np.float64]: ...

def surface_eval_grid_vjp(
    surface: NurbsSurface,
    us: npt.NDArray[np.float64],
    vs: npt.NDArray[np.float64],
    grad_out: npt.NDArray[np.float64],
) -> SurfaceEvalVjp: ...

def surface_eval_grid_vjp_batch(
    knots_u: npt.NDArray[np.float64],
    knots_v: npt.NDArray[np.float64],
    degree_u: int,
    degree_v: int,
    ctrlpts_batch: npt.NDArray[np.float64],
    us: npt.NDArray[np.float64],
    vs: npt.NDArray[np.float64],
    grad_out: npt.NDArray[np.float64],
    weights: Optional[npt.NDArray[np.float64]] = None,
) -> SurfaceEvalBatchVjp: ...

def surface_eval_ders1_vjp(
    surface: NurbsSurface,
    us: npt.NDArray[np.float64],
    vs: npt.NDArray[np.float64],
    grad_s: npt.NDArray[np.float64],
    grad_su: npt.NDArray[np.float64],
    grad_sv: npt.NDArray[np.float64],
) -> SurfaceEvalVjp: ...

def project_curve_distance_vjp(
    curve: NurbsCurve,
    targets: npt.NDArray[np.float64],
    params: npt.NDArray[np.float64],
    grad_dist: npt.NDArray[np.float64],
    squared: bool = False,
) -> CurveProjectDistanceVjp: ...

def project_surface_distance_vjp(
    surface: NurbsSurface,
    targets: npt.NDArray[np.float64],
    params_u: npt.NDArray[np.float64],
    params_v: npt.NDArray[np.float64],
    grad_dist: npt.NDArray[np.float64],
    squared: bool = False,
) -> SurfaceProjectDistanceVjp: ...

def project_curve_vjp(
    curve: NurbsCurve,
    targets: npt.NDArray[np.float64],
    params: npt.NDArray[np.float64],
    grad_u: Optional[npt.NDArray[np.float64]] = None,
    grad_points: Optional[npt.NDArray[np.float64]] = None,
    grad_dist: Optional[npt.NDArray[np.float64]] = None,
    squared_dist: bool = False,
) -> CurveProjectVjp: ...

def project_surface_vjp(
    surface: NurbsSurface,
    targets: npt.NDArray[np.float64],
    params_u: npt.NDArray[np.float64],
    params_v: npt.NDArray[np.float64],
    grad_u: Optional[npt.NDArray[np.float64]] = None,
    grad_v: Optional[npt.NDArray[np.float64]] = None,
    grad_points: Optional[npt.NDArray[np.float64]] = None,
    grad_dist: Optional[npt.NDArray[np.float64]] = None,
    squared_dist: bool = False,
) -> SurfaceProjectVjp: ...
