//! Python bindings for Layer-0 basis, knot, and parameterization primitives.

use numpy::ndarray::Array2;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rtgeomdl_core::{
    all_basis_funs as core_all_basis_funs, all_bernstein as core_all_bernstein,
    approx_knots as core_approx_knots, average_knots as core_average_knots,
    average_knots_with_end_ders as core_average_knots_with_end_ders,
    basis_funs as core_basis_funs, bernstein as core_bernstein, binomial as core_binomial,
    de_casteljau1 as core_de_casteljau1, de_casteljau2 as core_de_casteljau2,
    deduplicate_consecutive_points as core_deduplicate_consecutive_points,
    ders_basis_funs as core_ders_basis_funs, ders_one_basis_fun as core_ders_one_basis_fun,
    find_span as core_find_span, find_span_mult as core_find_span_mult,
    find_span_side as core_find_span_side, generate_periodic as core_generate_periodic,
    generate_uniform as core_generate_uniform, greville_abscissae as core_greville_abscissae,
    horner1 as core_horner1, horner2 as core_horner2, is_clamped as core_is_clamped,
    merge_close_knots as core_merge_close_knots, multiplicity as core_multiplicity,
    one_basis_fun as core_one_basis_fun,
    parameterize_closed_points as core_parameterize_closed_points,
    parameterize_grid as core_parameterize_grid, parameterize_points as core_parameterize_points,
    point_on_bezier_curve as core_point_on_bezier_curve, NurbsError, ParamMethod, Side,
};

#[inline]
pub(crate) fn to_py_err(err: NurbsError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

/// Strictly borrows a 1D float64 NumPy array as a C-contiguous slice.
#[inline]
#[allow(clippy::disallowed_methods)]
pub(crate) fn as_c_slice_1d<'a>(
    arr: &'a PyReadonlyArray1<'_, f64>,
    name: &str,
) -> PyResult<&'a [f64]> {
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 1D float64 numpy.ndarray"
        )));
    }
    arr.as_slice().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be a C-contiguous 1D float64 numpy.ndarray"
        ))
    })
}

/// Strictly borrows a 2D float64 NumPy array as a C-contiguous row-major slice.
/// Rejects F-contiguous arrays (which `rust-numpy::as_slice` otherwise accepts in column-major order).
#[inline]
#[allow(clippy::disallowed_methods)]
pub(crate) fn as_c_slice_2d<'a>(
    arr: &'a PyReadonlyArray2<'_, f64>,
    name: &str,
) -> PyResult<&'a [f64]> {
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 2D float64 numpy.ndarray"
        )));
    }
    arr.as_slice().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be a C-contiguous 2D float64 numpy.ndarray"
        ))
    })
}

/// Strictly borrows a 3D float64 NumPy array as a C-contiguous row-major slice.
#[inline]
#[allow(clippy::disallowed_methods)]
pub(crate) fn as_c_slice_3d<'a>(
    arr: &'a PyReadonlyArray3<'_, f64>,
    name: &str,
) -> PyResult<&'a [f64]> {
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 3D float64 numpy.ndarray"
        )));
    }
    arr.as_slice().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be a C-contiguous 3D float64 numpy.ndarray"
        ))
    })
}

pub(crate) fn parse_side(side: &str) -> PyResult<Side> {
    match side.to_ascii_lowercase().as_str() {
        "left" => Ok(Side::Left),
        "right" => Ok(Side::Right),
        _ => Err(PyValueError::new_err(format!(
            "invalid side '{side}': expected 'left' or 'right'"
        ))),
    }
}

fn parse_param_method(method: &str) -> PyResult<ParamMethod> {
    match method.to_ascii_lowercase().as_str() {
        "uniform" => Ok(ParamMethod::Uniform),
        "chord" | "chord_length" | "chordlength" => Ok(ParamMethod::ChordLength),
        "centripetal" => Ok(ParamMethod::Centripetal),
        _ => Err(PyValueError::new_err(format!(
            "invalid parameterization method '{method}': expected 'uniform', 'chord', or 'centripetal'"
        ))),
    }
}

/// Finds the knot span index `i` such that `knots[i] <= u < knots[i + 1]`
/// (Algorithm A2.1 from *The NURBS Book*).
///
/// Note: `n` is the highest control point index (`num_ctrlpts - 1`).
#[pyfunction]
pub(crate) fn find_span(
    n: usize,
    degree: usize,
    u: f64,
    knots: PyReadonlyArray1<'_, f64>,
) -> PyResult<usize> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    core_find_span(n, degree, u, knots_slice).map_err(to_py_err)
}

/// Finds the knot span index with explicit `'left'` or `'right'` limit convention at knots.
#[pyfunction]
#[pyo3(signature = (n, degree, u, knots, side = "right"))]
pub(crate) fn find_span_side(
    n: usize,
    degree: usize,
    u: f64,
    knots: PyReadonlyArray1<'_, f64>,
    side: &str,
) -> PyResult<usize> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    let s = parse_side(side)?;
    core_find_span_side(n, degree, u, knots_slice, s).map_err(to_py_err)
}

/// Finds `(span, multiplicity)` at `u` using exact knot equality.
#[pyfunction]
pub(crate) fn find_span_mult(
    n: usize,
    degree: usize,
    u: f64,
    knots: PyReadonlyArray1<'_, f64>,
) -> PyResult<(usize, usize)> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    core_find_span_mult(n, degree, u, knots_slice).map_err(to_py_err)
}

/// Computes the `degree + 1` non-vanishing B-spline basis functions at `u`
/// (Algorithm A2.2 from *The NURBS Book*).
#[pyfunction]
pub(crate) fn basis_funs<'py>(
    py: Python<'py>,
    span: usize,
    u: f64,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    let basis = core_basis_funs(span, u, degree, knots_slice).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, basis))
}

/// Computes all non-vanishing B-spline basis functions for degrees `0..=degree` at `u`
/// (*The NURBS Book*, §2.5 `AllBasisFuns`), returning shape `(degree + 1, degree + 1)`.
#[pyfunction]
pub(crate) fn all_basis_funs<'py>(
    py: Python<'py>,
    span: usize,
    u: f64,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    let flat = core_all_basis_funs(span, u, degree, knots_slice).map_err(to_py_err)?;
    let arr = Array2::from_shape_vec((degree + 1, degree + 1), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// Computes non-vanishing B-spline basis functions and derivatives up to `order`
/// (Algorithm A2.3 from *The NURBS Book*), returning shape `(order + 1, degree + 1)`.
#[pyfunction]
pub(crate) fn ders_basis_funs<'py>(
    py: Python<'py>,
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    let flat = core_ders_basis_funs(span, u, degree, order, knots_slice).map_err(to_py_err)?;
    let arr = Array2::from_shape_vec((order + 1, degree + 1), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// Evaluates a single B-spline basis function `N_{i, degree}(u)` (Algorithm A2.4).
#[pyfunction]
pub(crate) fn one_basis_fun(
    degree: usize,
    knots: PyReadonlyArray1<'_, f64>,
    i: usize,
    u: f64,
) -> PyResult<f64> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    core_one_basis_fun(degree, knots_slice, i, u).map_err(to_py_err)
}

/// Evaluates a single B-spline basis function and its derivatives up to `order` (Algorithm A2.5).
#[pyfunction]
pub(crate) fn ders_one_basis_fun<'py>(
    py: Python<'py>,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
    i: usize,
    u: f64,
    order: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    let ders = core_ders_one_basis_fun(degree, knots_slice, i, u, order).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, ders))
}

/// Generates a clamped uniform knot vector on `[0.0, 1.0]`.
#[pyfunction]
pub(crate) fn generate_uniform_knots<'py>(
    py: Python<'py>,
    degree: usize,
    num_ctrlpts: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let kv = core_generate_uniform(degree, num_ctrlpts).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, kv))
}

/// Generates an unclamped periodic-compatible uniform knot vector with active domain `[0.0, 1.0]`.
#[pyfunction]
pub(crate) fn generate_periodic_knots<'py>(
    py: Python<'py>,
    degree: usize,
    num_ctrlpts: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let kv = core_generate_periodic(degree, num_ctrlpts).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, kv))
}

/// Returns `True` if `knots` is clamped at both ends for `degree`.
#[pyfunction]
pub(crate) fn is_clamped(knots: PyReadonlyArray1<'_, f64>, degree: usize) -> PyResult<bool> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    Ok(core_is_clamped(knots_slice, degree))
}

/// Computes an interpolation knot vector by parameter averaging (Eq. 9.8).
#[pyfunction]
pub(crate) fn average_knots<'py>(
    py: Python<'py>,
    degree: usize,
    params: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let params_slice = as_c_slice_1d(&params, "params")?;
    let kv = core_average_knots(degree, params_slice).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, kv))
}

/// Computes a clamped knot vector for end-derivative interpolation (§9.2.2, Eq. 9.11–9.12).
#[pyfunction]
pub(crate) fn average_knots_with_end_ders<'py>(
    py: Python<'py>,
    degree: usize,
    params: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let params_slice = as_c_slice_1d(&params, "params")?;
    let kv = core_average_knots_with_end_ders(degree, params_slice).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, kv))
}

/// Computes a least-squares approximation knot vector (Eq. 9.68–9.69).
#[pyfunction]
pub(crate) fn approx_knots<'py>(
    py: Python<'py>,
    degree: usize,
    num_ctrlpts: usize,
    params: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let params_slice = as_c_slice_1d(&params, "params")?;
    let kv = core_approx_knots(degree, num_ctrlpts, params_slice).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, kv))
}

/// Computes Greville abscissae for a knot vector.
#[pyfunction]
pub(crate) fn greville_abscissae<'py>(
    py: Python<'py>,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    let xi = core_greville_abscissae(degree, knots_slice).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, xi))
}

/// Returns the exact multiplicity of `u` in `knots`.
#[pyfunction]
pub(crate) fn knot_multiplicity(knots: PyReadonlyArray1<'_, f64>, u: f64) -> PyResult<usize> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    Ok(core_multiplicity(knots_slice, u))
}

/// Returns a copy of `knots` with consecutive knots within `tol` snapped together.
#[pyfunction]
pub(crate) fn merge_close_knots<'py>(
    py: Python<'py>,
    knots: PyReadonlyArray1<'py, f64>,
    tol: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let mut kv = as_c_slice_1d(&knots, "knots")?.to_vec();
    core_merge_close_knots(&mut kv, tol).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, kv))
}

/// Parameterizes an ordered 2D point array `(n_pts, dim)` using `'uniform'`, `'chord'`, or `'centripetal'`.
#[pyfunction]
#[pyo3(signature = (points, method = "chord"))]
pub(crate) fn parameterize_points<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    method: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = points.shape();
    let dim = shape[1];
    let slice = as_c_slice_2d(&points, "points")?;
    let m = parse_param_method(method)?;
    let params = core_parameterize_points(slice, dim, m).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, params))
}

/// Parameterizes a closed loop of points `(n_pts, dim)` in `[0, 1)` including the closing chord.
#[pyfunction]
#[pyo3(signature = (points, method = "chord"))]
pub(crate) fn parameterize_closed_points<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    method: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = points.shape();
    let dim = shape[1];
    let slice = as_c_slice_2d(&points, "points")?;
    let m = parse_param_method(method)?;
    let params = core_parameterize_closed_points(slice, dim, m).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, params))
}

type PyArray1Pair<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

/// Computes averaged `(u_params, v_params)` for a 3D surface grid `(nu, nv, dim)` (Algorithm A9.3).
#[pyfunction]
#[pyo3(signature = (points, method = "chord"))]
pub(crate) fn parameterize_grid<'py>(
    py: Python<'py>,
    points: PyReadonlyArray3<'py, f64>,
    method: &str,
) -> PyResult<PyArray1Pair<'py>> {
    let shape = points.shape();
    let (nu, nv, dim) = (shape[0], shape[1], shape[2]);
    let slice = as_c_slice_3d(&points, "points")?;
    let m = parse_param_method(method)?;
    let (uk, vl) = core_parameterize_grid(slice, nu, nv, dim, m).map_err(to_py_err)?;
    Ok((PyArray1::from_vec(py, uk), PyArray1::from_vec(py, vl)))
}

/// Removes consecutive points whose Euclidean distance is `<= tol`.
#[pyfunction]
#[pyo3(signature = (points, tol = 0.0))]
pub(crate) fn deduplicate_consecutive_points<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    tol: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = points.shape();
    let dim = shape[1];
    let slice = as_c_slice_2d(&points, "points")?;
    let flat = core_deduplicate_consecutive_points(slice, dim, tol).map_err(to_py_err)?;
    let kept = flat.len() / dim;
    let arr = Array2::from_shape_vec((kept, dim), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// Returns the binomial coefficient C(n, k) as float64.
#[pyfunction]
pub(crate) fn binomial(n: usize, k: usize) -> f64 {
    core_binomial(n, k)
}

/// Evaluates a power-basis curve `(n + 1, dim)` at `u` via Horner's method (Algorithm A1.1).
#[pyfunction]
pub(crate) fn horner1<'py>(
    py: Python<'py>,
    coeffs: PyReadonlyArray2<'py, f64>,
    u: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let dim = coeffs.shape()[1];
    let slice = as_c_slice_2d(&coeffs, "coeffs")?;
    let pt = core_horner1(slice, dim, u).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, pt))
}

/// Evaluates a single Bernstein polynomial B_{i,n}(u) (Algorithm A1.2).
#[pyfunction]
pub(crate) fn bernstein(i: usize, n: usize, u: f64) -> PyResult<f64> {
    core_bernstein(i, n, u).map_err(to_py_err)
}

/// Evaluates all n + 1 Bernstein polynomials B_{0..=n,n}(u) (Algorithm A1.3).
#[pyfunction]
pub(crate) fn all_bernstein<'py>(
    py: Python<'py>,
    n: usize,
    u: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let vals = core_all_bernstein(n, u).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, vals))
}

/// Evaluates a Bézier curve `(n + 1, dim)` at `u` via Bernstein basis (Algorithm A1.4).
#[pyfunction]
pub(crate) fn point_on_bezier_curve<'py>(
    py: Python<'py>,
    ctrlpts: PyReadonlyArray2<'py, f64>,
    u: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let dim = ctrlpts.shape()[1];
    let slice = as_c_slice_2d(&ctrlpts, "ctrlpts")?;
    let pt = core_point_on_bezier_curve(slice, dim, u).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, pt))
}

/// Evaluates a Bézier curve `(n + 1, dim)` at `u` via de Casteljau's algorithm (Algorithm A1.5).
#[pyfunction]
pub(crate) fn de_casteljau1<'py>(
    py: Python<'py>,
    ctrlpts: PyReadonlyArray2<'py, f64>,
    u: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let dim = ctrlpts.shape()[1];
    let slice = as_c_slice_2d(&ctrlpts, "ctrlpts")?;
    let pt = core_de_casteljau1(slice, dim, u).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, pt))
}

/// Evaluates a power-basis surface `(nu, nv, dim)` at `(u, v)` via nested Horner (Algorithm A1.6).
#[pyfunction]
pub(crate) fn horner2<'py>(
    py: Python<'py>,
    coeffs: PyReadonlyArray3<'py, f64>,
    u: f64,
    v: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = coeffs.shape();
    let (nu, nv, dim) = (shape[0], shape[1], shape[2]);
    let slice = as_c_slice_3d(&coeffs, "coeffs")?;
    let pt = core_horner2(slice, nu, nv, dim, u, v).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, pt))
}

/// Evaluates a Bézier surface `(nu, nv, dim)` at `(u, v)` via nested de Casteljau (Algorithm A1.7).
#[pyfunction]
pub(crate) fn de_casteljau2<'py>(
    py: Python<'py>,
    ctrlpts: PyReadonlyArray3<'py, f64>,
    u: f64,
    v: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = ctrlpts.shape();
    let (nu, nv, dim) = (shape[0], shape[1], shape[2]);
    let slice = as_c_slice_3d(&ctrlpts, "ctrlpts")?;
    let pt = core_de_casteljau2(slice, nu, nv, dim, u, v).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, pt))
}
