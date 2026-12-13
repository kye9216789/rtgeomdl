use crate::basis_py::{as_c_slice_1d, as_c_slice_2d, parse_param_method, to_py_err};
use crate::fitting_py::{parse_tangent_method, PyFitResult};
use crate::PyNurbsCurve;
use numpy::ndarray::Array2;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rtgeomdl_core::{
    approx_local_rat_quadratic as core_approx_local_rat_quadratic,
    classify_conic_bezier as core_classify_conic_bezier,
    classify_implicit_conic as core_classify_implicit_conic,
    conic_shape_factor as core_conic_shape_factor, fit_conic_arc as core_fit_conic_arc,
    fit_rational_curve as core_fit_rational_curve,
    fit_rational_fixed_weights as core_fit_rational_fixed_weights,
    implicit_to_rational_conic as core_implicit_to_rational_conic,
    interp_local_rat_quadratic as core_interp_local_rat_quadratic,
    make_higher_order_circle as core_make_higher_order_circle,
    make_nurbs_circle as core_make_nurbs_circle, make_one_conic_arc as core_make_one_conic_arc,
    make_open_conic as core_make_open_conic,
    rational_conic_to_implicit as core_rational_conic_to_implicit,
    rational_curve_jacobians as core_rational_curve_jacobians,
    ConicBezierArc as CoreConicBezierArc, ConicFitResult as CoreConicFitResult, ConicType,
    RationalFitOptions, RationalFitStrategy, ReparamMode,
};
use std::f64::consts::PI;

fn conic_type_to_str(kind: ConicType) -> &'static str {
    match kind {
        ConicType::Circle => "circle",
        ConicType::Ellipse => "ellipse",
        ConicType::Parabola => "parabola",
        ConicType::Hyperbola => "hyperbola",
        ConicType::Line => "line",
        ConicType::Degenerate => "degenerate",
    }
}

fn parse_strategy(strategy: &str) -> PyResult<RationalFitStrategy> {
    match strategy.to_ascii_lowercase().as_str() {
        "auto" => Ok(RationalFitStrategy::Auto),
        "varpro" | "var_pro" => Ok(RationalFitStrategy::VarPro),
        "full_lm" | "fulllm" | "lm" => Ok(RationalFitStrategy::FullLm),
        _ => Err(PyValueError::new_err(format!(
            "invalid strategy '{strategy}': expected 'auto', 'varpro', or 'full_lm'"
        ))),
    }
}

fn parse_reparam(reparam: &str) -> PyResult<ReparamMode> {
    match reparam.to_ascii_lowercase().as_str() {
        "none" | "fixed" => Ok(ReparamMode::None),
        "alternating" | "alt" => Ok(ReparamMode::Alternating),
        "tdm_sdm" | "tdm" | "sdm" => Ok(ReparamMode::TdmSdm),
        "schur_odr" | "odr" | "schur" => Ok(ReparamMode::SchurOdr),
        _ => Err(PyValueError::new_err(format!(
            "invalid reparam mode '{reparam}': expected 'none', 'alternating', 'tdm_sdm', or 'schur_odr'"
        ))),
    }
}

fn slice_to_coeffs6(arr: &PyReadonlyArray1<'_, f64>, name: &str) -> PyResult<[f64; 6]> {
    let s = as_c_slice_1d(arr, name)?;
    if s.len() != 6 {
        return Err(PyValueError::new_err(format!(
            "{name} must have length 6, got {}",
            s.len()
        )));
    }
    Ok([s[0], s[1], s[2], s[3], s[4], s[5]])
}

fn slice_to_pt2(arr: &PyReadonlyArray1<'_, f64>, name: &str) -> PyResult<[f64; 2]> {
    let s = as_c_slice_1d(arr, name)?;
    if s.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "{name} must have length 2, got {}",
            s.len()
        )));
    }
    Ok([s[0], s[1]])
}

#[pyclass(name = "ConicBezierArc", module = "rtgeomdl._core", frozen)]
pub struct PyConicBezierArc {
    inner: CoreConicBezierArc,
}

#[pymethods]
impl PyConicBezierArc {
    #[getter]
    fn p0<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.p0)
    }

    #[getter]
    fn p1<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.p1)
    }

    #[getter]
    fn p2<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.p2)
    }

    #[getter]
    fn w1(&self) -> f64 {
        self.inner.w1
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim
    }

    fn eval<'py>(&self, py: Python<'py>, u: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let pt = self.inner.eval(u).map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, pt))
    }

    fn split(&self) -> PyResult<(Self, Self)> {
        let (left, right) = self.inner.split().map_err(to_py_err)?;
        Ok((Self { inner: left }, Self { inner: right }))
    }

    fn to_nurbs_curve(&self) -> PyResult<PyNurbsCurve> {
        let curve = self.inner.to_nurbs_curve().map_err(to_py_err)?;
        Ok(PyNurbsCurve::from_core(curve))
    }

    fn __repr__(&self) -> String {
        format!(
            "ConicBezierArc(dim={}, w1={})",
            self.inner.dim, self.inner.w1
        )
    }
}

#[pyclass(name = "ConicFitResult", module = "rtgeomdl._core", frozen)]
pub struct PyConicFitResult {
    curve: Py<PyNurbsCurve>,
    conic_type: &'static str,
    implicit_coeffs: [f64; 6],
    max_error: f64,
    rms_error: f64,
    converged: bool,
}

impl PyConicFitResult {
    fn from_core(py: Python<'_>, res: CoreConicFitResult) -> PyResult<Self> {
        let curve = Py::new(py, PyNurbsCurve::from_core(res.curve))?;
        Ok(Self {
            curve,
            conic_type: conic_type_to_str(res.conic_type),
            implicit_coeffs: res.implicit_coeffs,
            max_error: res.max_error,
            rms_error: res.rms_error,
            converged: res.converged,
        })
    }
}

#[pymethods]
impl PyConicFitResult {
    #[getter]
    fn curve<'py>(&self, py: Python<'py>) -> Bound<'py, PyNurbsCurve> {
        self.curve.bind(py).clone()
    }

    #[getter]
    fn conic_type(&self) -> &'static str {
        self.conic_type
    }

    #[getter]
    fn implicit_coeffs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.implicit_coeffs)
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
    fn converged(&self) -> bool {
        self.converged
    }

    fn __repr__(&self) -> String {
        format!(
            "ConicFitResult(conic_type='{}', max_error={}, rms_error={}, converged={})",
            self.conic_type, self.max_error, self.rms_error, self.converged
        )
    }
}

#[pyfunction]
#[pyo3(signature = (center, x_axis, y_axis, radius, theta_start = 0.0, theta_end = 2.0 * PI))]
pub(crate) fn make_nurbs_circle(
    center: PyReadonlyArray1<'_, f64>,
    x_axis: PyReadonlyArray1<'_, f64>,
    y_axis: PyReadonlyArray1<'_, f64>,
    radius: f64,
    theta_start: f64,
    theta_end: f64,
) -> PyResult<PyNurbsCurve> {
    let c = as_c_slice_1d(&center, "center")?;
    let x = as_c_slice_1d(&x_axis, "x_axis")?;
    let y = as_c_slice_1d(&y_axis, "y_axis")?;
    let curve =
        core_make_nurbs_circle(c, x, y, radius, theta_start, theta_end).map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(curve))
}

#[pyfunction]
pub(crate) fn make_one_conic_arc(
    p0: PyReadonlyArray1<'_, f64>,
    t0: PyReadonlyArray1<'_, f64>,
    p2: PyReadonlyArray1<'_, f64>,
    t2: PyReadonlyArray1<'_, f64>,
    p: PyReadonlyArray1<'_, f64>,
) -> PyResult<PyConicBezierArc> {
    let p0_s = as_c_slice_1d(&p0, "p0")?;
    let t0_s = as_c_slice_1d(&t0, "t0")?;
    let p2_s = as_c_slice_1d(&p2, "p2")?;
    let t2_s = as_c_slice_1d(&t2, "t2")?;
    let p_s = as_c_slice_1d(&p, "p")?;
    let inner = core_make_one_conic_arc(p0_s, t0_s, p2_s, t2_s, p_s).map_err(to_py_err)?;
    Ok(PyConicBezierArc { inner })
}

#[pyfunction]
pub(crate) fn make_open_conic(
    p0: PyReadonlyArray1<'_, f64>,
    t0: PyReadonlyArray1<'_, f64>,
    p2: PyReadonlyArray1<'_, f64>,
    t2: PyReadonlyArray1<'_, f64>,
    p: PyReadonlyArray1<'_, f64>,
) -> PyResult<PyNurbsCurve> {
    let p0_s = as_c_slice_1d(&p0, "p0")?;
    let t0_s = as_c_slice_1d(&t0, "t0")?;
    let p2_s = as_c_slice_1d(&p2, "p2")?;
    let t2_s = as_c_slice_1d(&t2, "t2")?;
    let p_s = as_c_slice_1d(&p, "p")?;
    let curve = core_make_open_conic(p0_s, t0_s, p2_s, t2_s, p_s).map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(curve))
}

#[pyfunction]
pub(crate) fn conic_shape_factor(w0: f64, w1: f64, w2: f64) -> PyResult<f64> {
    core_conic_shape_factor(w0, w1, w2).map_err(to_py_err)
}

#[pyfunction]
pub(crate) fn classify_conic_bezier(
    p0: PyReadonlyArray1<'_, f64>,
    p1: PyReadonlyArray1<'_, f64>,
    p2: PyReadonlyArray1<'_, f64>,
    w0: f64,
    w1: f64,
    w2: f64,
) -> PyResult<&'static str> {
    let p0_s = as_c_slice_1d(&p0, "p0")?;
    let p1_s = as_c_slice_1d(&p1, "p1")?;
    let p2_s = as_c_slice_1d(&p2, "p2")?;
    let kind = core_classify_conic_bezier(p0_s, p1_s, p2_s, w0, w1, w2).map_err(to_py_err)?;
    Ok(conic_type_to_str(kind))
}

#[pyfunction]
pub(crate) fn classify_implicit_conic(coeffs: PyReadonlyArray1<'_, f64>) -> PyResult<&'static str> {
    let c = slice_to_coeffs6(&coeffs, "coeffs")?;
    let kind = core_classify_implicit_conic(c).map_err(to_py_err)?;
    Ok(conic_type_to_str(kind))
}

#[pyfunction]
pub(crate) fn implicit_to_rational_conic(
    coeffs: PyReadonlyArray1<'_, f64>,
    p0: PyReadonlyArray1<'_, f64>,
    p2: PyReadonlyArray1<'_, f64>,
    p_mid: PyReadonlyArray1<'_, f64>,
) -> PyResult<PyNurbsCurve> {
    let c = slice_to_coeffs6(&coeffs, "coeffs")?;
    let p0_v = slice_to_pt2(&p0, "p0")?;
    let p2_v = slice_to_pt2(&p2, "p2")?;
    let pm_v = slice_to_pt2(&p_mid, "p_mid")?;
    let curve = core_implicit_to_rational_conic(c, p0_v, p2_v, pm_v).map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(curve))
}

#[pyfunction]
pub(crate) fn rational_conic_to_implicit<'py>(
    py: Python<'py>,
    curve: &PyNurbsCurve,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let coeffs = core_rational_conic_to_implicit(curve.as_core()).map_err(to_py_err)?;
    Ok(PyArray1::from_slice(py, &coeffs))
}

#[pyfunction]
#[pyo3(signature = (center, x_axis, y_axis, radius, degree = 5))]
pub(crate) fn make_higher_order_circle(
    center: PyReadonlyArray1<'_, f64>,
    x_axis: PyReadonlyArray1<'_, f64>,
    y_axis: PyReadonlyArray1<'_, f64>,
    radius: f64,
    degree: usize,
) -> PyResult<PyNurbsCurve> {
    let c = as_c_slice_1d(&center, "center")?;
    let x = as_c_slice_1d(&x_axis, "x_axis")?;
    let y = as_c_slice_1d(&y_axis, "y_axis")?;
    let curve = core_make_higher_order_circle(c, x, y, radius, degree).map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(curve))
}

#[pyfunction]
#[pyo3(signature = (points, method = "akima"))]
pub(crate) fn interp_local_rat_quadratic(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    method: &str,
) -> PyResult<PyNurbsCurve> {
    let dim = points.shape()[1];
    let pts = as_c_slice_2d(&points, "points")?;
    let t_method = parse_tangent_method(method)?;
    let curve = py
        .detach(|| core_interp_local_rat_quadratic(pts, dim, t_method))
        .map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(curve))
}

#[pyfunction]
#[pyo3(signature = (points, max_error, method = "akima", corner_angle_deg = 45.0))]
pub(crate) fn approx_local_rat_quadratic(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    max_error: f64,
    method: &str,
    corner_angle_deg: f64,
) -> PyResult<PyFitResult> {
    let dim = points.shape()[1];
    let pts = as_c_slice_2d(&points, "points")?;
    let t_method = parse_tangent_method(method)?;
    let res = py
        .detach(|| core_approx_local_rat_quadratic(pts, dim, max_error, t_method, corner_angle_deg))
        .map_err(to_py_err)?;
    PyFitResult::from_core(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (points, degree, weights, pin_endpoints = true, smoothing_lambda = 0.0, method = "chord", params = None, knots = None))]
pub(crate) fn fit_rational_fixed_weights(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    degree: usize,
    weights: PyReadonlyArray1<'_, f64>,
    pin_endpoints: bool,
    smoothing_lambda: f64,
    method: &str,
    params: Option<PyReadonlyArray1<'_, f64>>,
    knots: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<PyFitResult> {
    let dim = points.shape()[1];
    let pts = as_c_slice_2d(&points, "points")?;
    let w_slice = as_c_slice_1d(&weights, "weights")?;
    let param_method = parse_param_method(method)?;
    let params_slice = match params {
        Some(ref p) => Some(as_c_slice_1d(p, "params")?),
        None => None,
    };
    let knots_slice = match knots {
        Some(ref k) => Some(as_c_slice_1d(k, "knots")?),
        None => None,
    };
    let res = py
        .detach(|| {
            core_fit_rational_fixed_weights(
                pts,
                dim,
                degree,
                w_slice,
                pin_endpoints,
                smoothing_lambda,
                param_method,
                params_slice,
                knots_slice,
            )
        })
        .map_err(to_py_err)?;
    PyFitResult::from_core(py, res)
}

type JacobianPair<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>);

#[pyfunction]
#[pyo3(signature = (curve, params, fix_last_weight = false))]
pub(crate) fn rational_curve_jacobians<'py>(
    py: Python<'py>,
    curve: &PyNurbsCurve,
    params: PyReadonlyArray1<'_, f64>,
    fix_last_weight: bool,
) -> PyResult<JacobianPair<'py>> {
    let p_slice = as_c_slice_1d(&params, "params")?;
    let core_curve = curve.as_core();
    let m = p_slice.len();
    let dim = core_curve.dim();
    let n_cp = core_curve.num_ctrlpts();
    let n_p = n_cp * dim;
    let n_e = if fix_last_weight {
        n_cp.saturating_sub(2)
    } else {
        n_cp.saturating_sub(1)
    };
    let (jp, je) = py
        .detach(|| core_rational_curve_jacobians(core_curve, p_slice, fix_last_weight))
        .map_err(to_py_err)?;
    let jp_arr = Array2::from_shape_vec((m * dim, n_p), jp)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let je_arr = Array2::from_shape_vec((m * dim, n_e), je)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((jp_arr.into_pyarray(py), je_arr.into_pyarray(py)))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (points, degree, num_ctrlpts, method = "chord", strategy = "auto", reparam = "schur_odr", pin_endpoints = true, smoothing_lambda = 0.0, weight_reg_lambda = 0.0, max_weight_ratio = 100.0, max_iter = 60, tol = 1e-10, use_sk_init = true, params = None, knots = None, init_weights = None))]
pub(crate) fn fit_rational_curve(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    degree: usize,
    num_ctrlpts: usize,
    method: &str,
    strategy: &str,
    reparam: &str,
    pin_endpoints: bool,
    smoothing_lambda: f64,
    weight_reg_lambda: f64,
    max_weight_ratio: f64,
    max_iter: usize,
    tol: f64,
    use_sk_init: bool,
    params: Option<PyReadonlyArray1<'_, f64>>,
    knots: Option<PyReadonlyArray1<'_, f64>>,
    init_weights: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<PyFitResult> {
    let dim = points.shape()[1];
    let pts = as_c_slice_2d(&points, "points")?;
    let opts = RationalFitOptions {
        param_method: parse_param_method(method)?,
        strategy: parse_strategy(strategy)?,
        reparam: parse_reparam(reparam)?,
        pin_endpoints,
        smoothing_lambda,
        weight_reg_lambda,
        max_weight_ratio,
        max_iter,
        tol,
        use_sk_init,
    };
    let params_slice = match params {
        Some(ref p) => Some(as_c_slice_1d(p, "params")?),
        None => None,
    };
    let knots_slice = match knots {
        Some(ref k) => Some(as_c_slice_1d(k, "knots")?),
        None => None,
    };
    let weights_slice = match init_weights {
        Some(ref w) => Some(as_c_slice_1d(w, "init_weights")?),
        None => None,
    };
    let res = py
        .detach(|| {
            core_fit_rational_curve(
                pts,
                dim,
                degree,
                num_ctrlpts,
                Some(opts),
                params_slice,
                knots_slice,
                weights_slice,
            )
        })
        .map_err(to_py_err)?;
    PyFitResult::from_core(py, res)
}

#[pyfunction]
#[pyo3(signature = (points, refine = true))]
pub(crate) fn fit_conic_arc(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    refine: bool,
) -> PyResult<PyConicFitResult> {
    let dim = points.shape()[1];
    let pts = as_c_slice_2d(&points, "points")?;
    let res = py
        .detach(|| core_fit_conic_arc(pts, dim, refine))
        .map_err(to_py_err)?;
    PyConicFitResult::from_core(py, res)
}
