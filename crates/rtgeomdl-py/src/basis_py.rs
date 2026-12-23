use crate::convert::{
    as_c_slice_1d, as_c_slice_2d, as_c_slice_3d, csr_to_py_tuple, parse_param_method, parse_side,
    to_py_err, vec_to_pyarray2, PyCsrTuple, StrictUsize,
};
use numpy::{
    PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use rtgeomdl_core::{
    all_basis_funs as core_all_basis_funs, all_bernstein as core_all_bernstein,
    approx_knots as core_approx_knots, average_knots as core_average_knots,
    average_knots_with_end_ders as core_average_knots_with_end_ders, basis_funs as core_basis_funs,
    basis_matrix_csr as core_basis_matrix_csr, bernstein as core_bernstein,
    binomial as core_binomial, de_casteljau1 as core_de_casteljau1,
    de_casteljau2 as core_de_casteljau2,
    deduplicate_consecutive_points as core_deduplicate_consecutive_points,
    ders_basis_funs as core_ders_basis_funs, ders_one_basis_fun as core_ders_one_basis_fun,
    find_span as core_find_span, find_span_mult as core_find_span_mult,
    find_span_side as core_find_span_side, generate_periodic as core_generate_periodic,
    generate_uniform as core_generate_uniform, greville_abscissae as core_greville_abscissae,
    hodograph_matrix_csr as core_hodograph_matrix_csr, horner1 as core_horner1,
    horner2 as core_horner2, is_clamped as core_is_clamped,
    is_periodic_knots as core_is_periodic_knots, merge_close_knots as core_merge_close_knots,
    multiplicity as core_multiplicity, one_basis_fun as core_one_basis_fun,
    parameterize_closed_points as core_parameterize_closed_points,
    parameterize_grid as core_parameterize_grid, parameterize_points as core_parameterize_points,
    point_on_bezier_curve as core_point_on_bezier_curve,
};

type PyArray1Pair<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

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
    vec_to_pyarray2(py, degree + 1, degree + 1, flat)
}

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
    vec_to_pyarray2(py, order + 1, degree + 1, flat)
}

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

#[pyfunction]
pub(crate) fn generate_uniform_knots<'py>(
    py: Python<'py>,
    degree: usize,
    num_ctrlpts: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let kv = core_generate_uniform(degree, num_ctrlpts).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, kv))
}

#[pyfunction]
pub(crate) fn generate_periodic_knots<'py>(
    py: Python<'py>,
    degree: usize,
    num_ctrlpts: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let kv = core_generate_periodic(degree, num_ctrlpts).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, kv))
}

#[pyfunction]
pub(crate) fn is_clamped(knots: PyReadonlyArray1<'_, f64>, degree: usize) -> PyResult<bool> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    Ok(core_is_clamped(knots_slice, degree))
}

#[pyfunction]
#[pyo3(signature = (knots, degree, tol = 1e-12))]
pub(crate) fn is_periodic_knots(
    knots: PyReadonlyArray1<'_, f64>,
    degree: usize,
    tol: f64,
) -> PyResult<bool> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    Ok(core_is_periodic_knots(knots_slice, degree, tol))
}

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

#[pyfunction]
pub(crate) fn knot_multiplicity(knots: PyReadonlyArray1<'_, f64>, u: f64) -> PyResult<usize> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    Ok(core_multiplicity(knots_slice, u))
}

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
    let (uk, vl) = py
        .detach(|| core_parameterize_grid(slice, nu, nv, dim, m))
        .map_err(to_py_err)?;
    Ok((PyArray1::from_vec(py, uk), PyArray1::from_vec(py, vl)))
}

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
    vec_to_pyarray2(py, kept, dim, flat)
}

#[pyfunction]
pub(crate) fn binomial(n: usize, k: usize) -> f64 {
    core_binomial(n, k)
}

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

#[pyfunction]
pub(crate) fn bernstein(i: usize, n: usize, u: f64) -> PyResult<f64> {
    core_bernstein(i, n, u).map_err(to_py_err)
}

#[pyfunction]
pub(crate) fn all_bernstein<'py>(
    py: Python<'py>,
    n: usize,
    u: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let vals = core_all_bernstein(n, u).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, vals))
}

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

#[pyfunction]
#[pyo3(signature = (knots, degree, params, order = 0))]
pub(crate) fn basis_matrix_csr<'py>(
    py: Python<'py>,
    knots: PyReadonlyArray1<'py, f64>,
    degree: usize,
    params: PyReadonlyArray1<'py, f64>,
    order: usize,
) -> PyResult<PyCsrTuple<'py>> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    let params_slice = as_c_slice_1d(&params, "params")?;
    let csr = py
        .detach(|| core_basis_matrix_csr(knots_slice, degree, params_slice, order))
        .map_err(to_py_err)?;
    Ok(csr_to_py_tuple(py, csr))
}

/// Map N B-spline controls to derivative controls of order k (0 <= k <= degree).
/// Pass a C-contiguous float64 knot vector of length N + degree + 1.
/// Returns fresh CSR arrays (float64 data, int64 indices, int64 indptr)
/// and shape (N-k, N). Apply to homogeneous controls for rational curves.
#[pyfunction(text_signature = "(knots, degree, order=1)")]
#[pyo3(signature = (knots, degree, order = StrictUsize(1)))]
pub(crate) fn hodograph_matrix_csr<'py>(
    py: Python<'py>,
    knots: PyReadonlyArray1<'py, f64>,
    degree: StrictUsize,
    order: StrictUsize,
) -> PyResult<PyCsrTuple<'py>> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    let csr = py
        .detach(|| core_hodograph_matrix_csr(knots_slice, degree.0, order.0))
        .map_err(to_py_err)?;
    Ok(csr_to_py_tuple(py, csr))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(find_span, m)?)?;
    m.add_function(wrap_pyfunction!(find_span_side, m)?)?;
    m.add_function(wrap_pyfunction!(find_span_mult, m)?)?;
    m.add_function(wrap_pyfunction!(basis_funs, m)?)?;
    m.add_function(wrap_pyfunction!(basis_matrix_csr, m)?)?;
    m.add_function(wrap_pyfunction!(hodograph_matrix_csr, m)?)?;
    m.add_function(wrap_pyfunction!(all_basis_funs, m)?)?;
    m.add_function(wrap_pyfunction!(ders_basis_funs, m)?)?;
    m.add_function(wrap_pyfunction!(one_basis_fun, m)?)?;
    m.add_function(wrap_pyfunction!(ders_one_basis_fun, m)?)?;
    m.add_function(wrap_pyfunction!(generate_uniform_knots, m)?)?;
    m.add_function(wrap_pyfunction!(generate_periodic_knots, m)?)?;
    m.add_function(wrap_pyfunction!(is_clamped, m)?)?;
    m.add_function(wrap_pyfunction!(is_periodic_knots, m)?)?;
    m.add_function(wrap_pyfunction!(average_knots, m)?)?;
    m.add_function(wrap_pyfunction!(average_knots_with_end_ders, m)?)?;
    m.add_function(wrap_pyfunction!(approx_knots, m)?)?;
    m.add_function(wrap_pyfunction!(greville_abscissae, m)?)?;
    m.add_function(wrap_pyfunction!(knot_multiplicity, m)?)?;
    m.add_function(wrap_pyfunction!(merge_close_knots, m)?)?;
    m.add_function(wrap_pyfunction!(parameterize_points, m)?)?;
    m.add_function(wrap_pyfunction!(parameterize_closed_points, m)?)?;
    m.add_function(wrap_pyfunction!(parameterize_grid, m)?)?;
    m.add_function(wrap_pyfunction!(deduplicate_consecutive_points, m)?)?;
    m.add_function(wrap_pyfunction!(binomial, m)?)?;
    m.add_function(wrap_pyfunction!(horner1, m)?)?;
    m.add_function(wrap_pyfunction!(bernstein, m)?)?;
    m.add_function(wrap_pyfunction!(all_bernstein, m)?)?;
    m.add_function(wrap_pyfunction!(point_on_bezier_curve, m)?)?;
    m.add_function(wrap_pyfunction!(de_casteljau1, m)?)?;
    m.add_function(wrap_pyfunction!(horner2, m)?)?;
    m.add_function(wrap_pyfunction!(de_casteljau2, m)?)?;
    Ok(())
}
