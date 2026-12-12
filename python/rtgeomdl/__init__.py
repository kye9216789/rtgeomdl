"""Real-time pure Rust NURBS evaluation and rational fitting library.

Inspired by `geomdl`. This is an independent Rust reimplementation and is not
affiliated with or endorsed by the original `geomdl` authors.
"""

from rtgeomdl._core import (
    NurbsCurve,
    __version__,
    all_basis_funs,
    approx_knots,
    average_knots,
    average_knots_with_end_ders,
    basis_funs,
    deduplicate_consecutive_points,
    ders_basis_funs,
    ders_one_basis_fun,
    find_span,
    find_span_mult,
    find_span_side,
    generate_periodic_knots,
    generate_uniform_knots,
    greville_abscissae,
    is_clamped,
    knot_multiplicity,
    merge_close_knots,
    one_basis_fun,
    parameterize_closed_points,
    parameterize_grid,
    parameterize_points,
)

__all__ = [
    "NurbsCurve",
    "__version__",
    "all_basis_funs",
    "approx_knots",
    "average_knots",
    "average_knots_with_end_ders",
    "basis_funs",
    "deduplicate_consecutive_points",
    "ders_basis_funs",
    "ders_one_basis_fun",
    "find_span",
    "find_span_mult",
    "find_span_side",
    "generate_periodic_knots",
    "generate_uniform_knots",
    "greville_abscissae",
    "is_clamped",
    "knot_multiplicity",
    "merge_close_knots",
    "one_basis_fun",
    "parameterize_closed_points",
    "parameterize_grid",
    "parameterize_points",
]
