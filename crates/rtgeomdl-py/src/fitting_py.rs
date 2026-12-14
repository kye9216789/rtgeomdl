use crate::convert::{
    as_c_slice_1d, as_c_slice_2d, opt_c_slice_1d, parse_param_method, parse_tangent_method,
    to_py_err, vec_to_pyarray2,
};
use crate::curve_py::PyNurbsCurve;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rtgeomdl_core::{
    approx_local_cubic as core_approx_local_cubic, approximate_curve as core_approximate_curve,
    approximate_curve_constrained as core_approximate_curve_constrained,
    approximate_curve_to_tolerance as core_approximate_curve_to_tolerance,
    estimate_tangents as core_estimate_tangents, interp_local_cubic as core_interp_local_cubic,
    interp_local_parabolic as core_interp_local_parabolic,
    interpolate_cubic_with_tangents as core_interpolate_cubic_with_tangents,
    interpolate_curve as core_interpolate_curve,
    interpolate_curve_end_derivs as core_interpolate_curve_end_derivs,
    interpolate_curve_hermite as core_interpolate_curve_hermite,
    knot_removal_error_bound as core_knot_removal_error_bound,
    remove_knots_bounded_with_errors as core_remove_knots_bounded_with_errors,
    solve_tridiagonal as core_solve_tridiagonal, CurveConstraint, FitOptions,
    FitResult as CoreFitResult,
};

#[pyclass(name = "FitResult", module = "rtgeomdl._core", frozen)]
pub struct PyFitResult {
    curve: Py<PyNurbsCurve>,
    max_error: f64,
    rms_error: f64,
    iterations: usize,
    converged: bool,
}

impl PyFitResult {
    pub(crate) fn from_core(py: Python<'_>, res: CoreFitResult) -> PyResult<Self> {
        let curve = Py::new(py, PyNurbsCurve::from_core(res.curve))?;
        Ok(Self {
            curve,
            max_error: res.max_error,
            rms_error: res.rms_error,
            iterations: res.iterations,
            converged: res.converged,
        })
    }
}

#[pymethods]
impl PyFitResult {
    #[getter]
    fn curve<'py>(&self, py: Python<'py>) -> Bound<'py, PyNurbsCurve> {
        self.curve.bind(py).clone()
    }

    #[getter]
    fn max_error(&self) -> f64 {
        self.max_error
    }

    #[getter]
    fn rms_error(&self) -> f64 {
        self.rms_error
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.iterations
    }

    #[getter]
    fn converged(&self) -> bool {
        self.converged
    }

    fn __repr__(&self) -> String {
        format!(
            "FitResult(max_error={}, rms_error={}, iterations={}, converged={})",
            self.max_error, self.rms_error, self.iterations, self.converged
        )
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (points, degree, method = "chord", periodic = false, params = None, knots = None))]
pub(crate) fn interpolate_curve(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    degree: usize,
    method: &str,
    periodic: bool,
    params: Option<PyReadonlyArray1<'_, f64>>,
    knots: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<PyNurbsCurve> {
    let shape = points.shape();
    let dim = shape[1];
    let pts_slice = as_c_slice_2d(&points, "points")?;
    let param_method = parse_param_method(method)?;
    let params_slice = opt_c_slice_1d(params.as_ref(), "params")?;
    let knots_slice = opt_c_slice_1d(knots.as_ref(), "knots")?;
    let curve = py
        .detach(|| {
            core_interpolate_curve(
                pts_slice,
                dim,
                degree,
                param_method,
                periodic,
                params_slice,
                knots_slice,
            )
        })
        .map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(curve))
}

#[pyfunction]
#[pyo3(signature = (points, d0, dn, method = "chord", params = None))]
pub(crate) fn interpolate_cubic_with_tangents(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    d0: PyReadonlyArray1<'_, f64>,
    dn: PyReadonlyArray1<'_, f64>,
    method: &str,
    params: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<PyNurbsCurve> {
    let dim = points.shape()[1];
    let pts_slice = as_c_slice_2d(&points, "points")?;
    let d0_slice = as_c_slice_1d(&d0, "d0")?;
    let dn_slice = as_c_slice_1d(&dn, "dn")?;
    let param_method = parse_param_method(method)?;
    let params_slice = opt_c_slice_1d(params.as_ref(), "params")?;
    let curve = py
        .detach(|| {
            core_interpolate_cubic_with_tangents(
                pts_slice,
                dim,
                d0_slice,
                dn_slice,
                param_method,
                params_slice,
            )
        })
        .map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(curve))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (points, degree, d0, dn, method = "chord", params = None))]
pub(crate) fn interpolate_curve_end_derivs(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    degree: usize,
    d0: PyReadonlyArray1<'_, f64>,
    dn: PyReadonlyArray1<'_, f64>,
    method: &str,
    params: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<PyNurbsCurve> {
    let dim = points.shape()[1];
    let pts_slice = as_c_slice_2d(&points, "points")?;
    let d0_slice = as_c_slice_1d(&d0, "d0")?;
    let dn_slice = as_c_slice_1d(&dn, "dn")?;
    let param_method = parse_param_method(method)?;
    let params_slice = opt_c_slice_1d(params.as_ref(), "params")?;
    let curve = py
        .detach(|| {
            core_interpolate_curve_end_derivs(
                pts_slice,
                dim,
                degree,
                d0_slice,
                dn_slice,
                param_method,
                params_slice,
            )
        })
        .map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(curve))
}

#[pyfunction]
#[pyo3(signature = (points, derivs, degree = 3, method = "chord", params = None))]
pub(crate) fn interpolate_curve_hermite(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    derivs: PyReadonlyArray2<'_, f64>,
    degree: usize,
    method: &str,
    params: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<PyNurbsCurve> {
    let pshape = points.shape();
    let dshape = derivs.shape();
    if pshape != dshape {
        return Err(PyValueError::new_err(format!(
            "derivs shape ({}, {}) must match points shape ({}, {})",
            dshape[0], dshape[1], pshape[0], pshape[1]
        )));
    }
    let dim = pshape[1];
    let pts_slice = as_c_slice_2d(&points, "points")?;
    let derivs_slice = as_c_slice_2d(&derivs, "derivs")?;
    let param_method = parse_param_method(method)?;
    let params_slice = opt_c_slice_1d(params.as_ref(), "params")?;
    let curve = py
        .detach(|| {
            core_interpolate_curve_hermite(
                pts_slice,
                dim,
                derivs_slice,
                degree,
                param_method,
                params_slice,
            )
        })
        .map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(curve))
}

#[pyfunction]
pub(crate) fn knot_removal_error_bound(
    py: Python<'_>,
    curve: &PyNurbsCurve,
    knot_index: usize,
) -> PyResult<f64> {
    let core_curve = curve.as_core();
    py.detach(|| core_knot_removal_error_bound(core_curve, knot_index))
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (curve, params, max_error, initial_errors = None))]
pub(crate) fn remove_knots_bounded<'py>(
    py: Python<'py>,
    curve: &PyNurbsCurve,
    params: PyReadonlyArray1<'_, f64>,
    max_error: f64,
    initial_errors: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<(PyNurbsCurve, Bound<'py, PyArray1<f64>>)> {
    let params_slice = as_c_slice_1d(&params, "params")?;
    let init_slice = opt_c_slice_1d(initial_errors.as_ref(), "initial_errors")?;
    let core_curve = curve.as_core();
    let (reduced, errs) = py
        .detach(|| {
            core_remove_knots_bounded_with_errors(core_curve, params_slice, max_error, init_slice)
        })
        .map_err(to_py_err)?;
    Ok((
        PyNurbsCurve::from_core(reduced),
        PyArray1::from_vec(py, errs),
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (points, degree, num_ctrlpts, method = "chord", pin_endpoints = true, smoothing_lambda = 0.0, params = None, knots = None))]
pub(crate) fn approximate_curve(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    degree: usize,
    num_ctrlpts: usize,
    method: &str,
    pin_endpoints: bool,
    smoothing_lambda: f64,
    params: Option<PyReadonlyArray1<'_, f64>>,
    knots: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<PyFitResult> {
    let dim = points.shape()[1];
    let pts_slice = as_c_slice_2d(&points, "points")?;
    let param_method = parse_param_method(method)?;
    let params_slice = opt_c_slice_1d(params.as_ref(), "params")?;
    let knots_slice = opt_c_slice_1d(knots.as_ref(), "knots")?;
    let opts = FitOptions {
        param_method,
        pin_endpoints,
        smoothing_lambda,
        ..FitOptions::default()
    };
    let res = py
        .detach(|| {
            core_approximate_curve(
                pts_slice,
                dim,
                degree,
                num_ctrlpts,
                Some(opts),
                params_slice,
                knots_slice,
            )
        })
        .map_err(to_py_err)?;
    PyFitResult::from_core(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (points, degree, num_ctrlpts, point_weights = None, point_constraints = None, deriv_constraints = None, method = "chord", smoothing_lambda = 0.0, params = None, knots = None))]
pub(crate) fn approximate_curve_constrained(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    degree: usize,
    num_ctrlpts: usize,
    point_weights: Option<PyReadonlyArray1<'_, f64>>,
    point_constraints: Option<Vec<(f64, PyReadonlyArray1<'_, f64>)>>,
    deriv_constraints: Option<Vec<(f64, PyReadonlyArray1<'_, f64>)>>,
    method: &str,
    smoothing_lambda: f64,
    params: Option<PyReadonlyArray1<'_, f64>>,
    knots: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<PyFitResult> {
    let dim = points.shape()[1];
    let pts_slice = as_c_slice_2d(&points, "points")?;
    let param_method = parse_param_method(method)?;
    let weights_slice = opt_c_slice_1d(point_weights.as_ref(), "point_weights")?;
    let params_slice = opt_c_slice_1d(params.as_ref(), "params")?;
    let knots_slice = opt_c_slice_1d(knots.as_ref(), "knots")?;

    let mut constraints = Vec::new();
    if let Some(pcs) = point_constraints {
        for (u, arr) in pcs {
            let coords = as_c_slice_1d(&arr, "point_constraint")?.to_vec();
            constraints.push(CurveConstraint::Point { param: u, coords });
        }
    }
    if let Some(dcs) = deriv_constraints {
        for (u, arr) in dcs {
            let deriv = as_c_slice_1d(&arr, "deriv_constraint")?.to_vec();
            constraints.push(CurveConstraint::FirstDeriv { param: u, deriv });
        }
    }

    let opts = FitOptions {
        param_method,
        smoothing_lambda,
        ..FitOptions::default()
    };
    let res = py
        .detach(|| {
            core_approximate_curve_constrained(
                pts_slice,
                dim,
                degree,
                num_ctrlpts,
                weights_slice,
                &constraints,
                Some(opts),
                params_slice,
                knots_slice,
            )
        })
        .map_err(to_py_err)?;
    PyFitResult::from_core(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (points, degree, max_error, method = "chord", max_iter = 32, smoothing_lambda = 0.0, param_correct_iters = 2))]
pub(crate) fn approximate_curve_to_tolerance(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    degree: usize,
    max_error: f64,
    method: &str,
    max_iter: usize,
    smoothing_lambda: f64,
    param_correct_iters: usize,
) -> PyResult<PyFitResult> {
    let dim = points.shape()[1];
    let pts_slice = as_c_slice_2d(&points, "points")?;
    let param_method = parse_param_method(method)?;
    let opts = FitOptions {
        param_method,
        max_iter,
        smoothing_lambda,
        param_correct_iters,
        ..FitOptions::default()
    };
    let res = py
        .detach(|| {
            core_approximate_curve_to_tolerance(pts_slice, dim, degree, max_error, Some(opts))
        })
        .map_err(to_py_err)?;
    PyFitResult::from_core(py, res)
}

#[pyfunction]
#[pyo3(signature = (points, method = "akima"))]
pub(crate) fn estimate_tangents<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'_, f64>,
    method: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = points.shape();
    let num_pts = shape[0];
    let dim = shape[1];
    let pts_slice = as_c_slice_2d(&points, "points")?;
    let t_method = parse_tangent_method(method)?;
    let flat = py
        .detach(|| core_estimate_tangents(pts_slice, dim, t_method))
        .map_err(to_py_err)?;
    vec_to_pyarray2(py, num_pts, dim, flat)
}

#[pyfunction]
#[pyo3(signature = (points, method = "akima"))]
pub(crate) fn interp_local_parabolic(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    method: &str,
) -> PyResult<PyNurbsCurve> {
    let dim = points.shape()[1];
    let pts_slice = as_c_slice_2d(&points, "points")?;
    let t_method = parse_tangent_method(method)?;
    let curve = py
        .detach(|| core_interp_local_parabolic(pts_slice, dim, t_method))
        .map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(curve))
}

#[pyfunction]
#[pyo3(signature = (points, method = "akima"))]
pub(crate) fn interp_local_cubic(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    method: &str,
) -> PyResult<PyNurbsCurve> {
    let dim = points.shape()[1];
    let pts_slice = as_c_slice_2d(&points, "points")?;
    let t_method = parse_tangent_method(method)?;
    let curve = py
        .detach(|| core_interp_local_cubic(pts_slice, dim, t_method))
        .map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(curve))
}

#[pyfunction]
#[pyo3(signature = (points, max_error, method = "akima", corner_angle_deg = 45.0))]
pub(crate) fn approx_local_cubic(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    max_error: f64,
    method: &str,
    corner_angle_deg: f64,
) -> PyResult<PyFitResult> {
    let dim = points.shape()[1];
    let pts_slice = as_c_slice_2d(&points, "points")?;
    let t_method = parse_tangent_method(method)?;
    let res = py
        .detach(|| core_approx_local_cubic(pts_slice, dim, max_error, t_method, corner_angle_deg))
        .map_err(to_py_err)?;
    PyFitResult::from_core(py, res)
}

#[pyfunction]
pub(crate) fn solve_tridiagonal<'py>(
    py: Python<'py>,
    sub: PyReadonlyArray1<'_, f64>,
    diag: PyReadonlyArray1<'_, f64>,
    sup: PyReadonlyArray1<'_, f64>,
    rhs: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let sub_slice = as_c_slice_1d(&sub, "sub")?;
    let diag_slice = as_c_slice_1d(&diag, "diag")?;
    let sup_slice = as_c_slice_1d(&sup, "sup")?;
    let rhs_shape = rhs.shape();
    let n = rhs_shape[0];
    let nrhs = rhs_shape[1];
    let rhs_slice = as_c_slice_2d(&rhs, "rhs")?;
    let flat = py
        .detach(|| core_solve_tridiagonal(sub_slice, diag_slice, sup_slice, rhs_slice, nrhs))
        .map_err(to_py_err)?;
    vec_to_pyarray2(py, n, nrhs, flat)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFitResult>()?;
    m.add_function(wrap_pyfunction!(solve_tridiagonal, m)?)?;
    m.add_function(wrap_pyfunction!(interpolate_curve, m)?)?;
    m.add_function(wrap_pyfunction!(interpolate_cubic_with_tangents, m)?)?;
    m.add_function(wrap_pyfunction!(interpolate_curve_end_derivs, m)?)?;
    m.add_function(wrap_pyfunction!(interpolate_curve_hermite, m)?)?;
    m.add_function(wrap_pyfunction!(knot_removal_error_bound, m)?)?;
    m.add_function(wrap_pyfunction!(remove_knots_bounded, m)?)?;
    m.add_function(wrap_pyfunction!(approximate_curve, m)?)?;
    m.add_function(wrap_pyfunction!(approximate_curve_constrained, m)?)?;
    m.add_function(wrap_pyfunction!(approximate_curve_to_tolerance, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_tangents, m)?)?;
    m.add_function(wrap_pyfunction!(interp_local_parabolic, m)?)?;
    m.add_function(wrap_pyfunction!(interp_local_cubic, m)?)?;
    m.add_function(wrap_pyfunction!(approx_local_cubic, m)?)?;
    Ok(())
}
