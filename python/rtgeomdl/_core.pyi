from typing import Literal, Optional
import numpy as np
import numpy.typing as npt

__version__: str

SideLiteral = Literal["left", "right"]
ParamMethodLiteral = Literal["uniform", "chord", "centripetal"]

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
    side: SideLiteral = "right",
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
    method: ParamMethodLiteral = "chord",
) -> npt.NDArray[np.float64]: ...

def parameterize_closed_points(
    points: npt.NDArray[np.float64],
    method: ParamMethodLiteral = "chord",
) -> npt.NDArray[np.float64]: ...

def parameterize_grid(
    points: npt.NDArray[np.float64],
    method: ParamMethodLiteral = "chord",
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...

def deduplicate_consecutive_points(
    points: npt.NDArray[np.float64],
    tol: float = 0.0,
) -> npt.NDArray[np.float64]: ...

class NurbsCurve:
    def __init__(
        self,
        degree: int,
        ctrlpts: npt.NDArray[np.float64],
        knots: npt.NDArray[np.float64],
        weights: Optional[npt.NDArray[np.float64]] = None,
    ) -> None: ...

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

    def eval_batch(self, u: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
