use crate::convert::{
    as_c_slice_1d, as_c_slice_2d, as_c_slice_3d, freeze_array, opt_c_slice_1d, opt_c_slice_2d,
    opt_c_slice_3d, parse_param_method, to_py_err, vec_to_pyarray2, vec_to_pyarray3,
};
use crate::curve_py::PyNurbsCurve;
use crate::surface_py::PyNurbsSurface;
use numpy::{
    PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rtgeomdl_core::{
    curve_eval_ders_jvp as core_curve_eval_ders_jvp,
    curve_eval_ders_vjp as core_curve_eval_ders_vjp, curve_eval_jvp as core_curve_eval_jvp,
    curve_eval_vjp as core_curve_eval_vjp,
    project_curve_distance_vjp as core_project_curve_distance_vjp,
    project_curve_vjp as core_project_curve_vjp,
    project_surface_distance_vjp as core_project_surface_distance_vjp,
    project_surface_vjp as core_project_surface_vjp,
    surface_eval_ders1_vjp as core_surface_eval_ders1_vjp,
    surface_eval_grid_vjp as core_surface_eval_grid_vjp, surface_eval_jvp as core_surface_eval_jvp,
    surface_eval_vjp as core_surface_eval_vjp, CurveEvalVjp as CoreCurveEvalVjp,
    CurveLsqDiffPlan as CoreCurveLsqDiffPlan, CurveProjectVjp as CoreCurveProjectVjp,
    ProjectDistanceVjp as CoreProjectDistanceVjp, SurfaceEvalVjp as CoreSurfaceEvalVjp,
    SurfaceLsqDiffPlan as CoreSurfaceLsqDiffPlan, SurfaceProjectVjp as CoreSurfaceProjectVjp,
};

#[pyclass(name = "CurveEvalVjp", module = "rtgeomdl._core", frozen)]
pub struct PyCurveEvalVjp {
    grad_u: Py<PyArray1<f64>>,
    grad_ctrlpts: Py<PyArray2<f64>>,
    grad_weights: Option<Py<PyArray1<f64>>>,
}

impl PyCurveEvalVjp {
    fn from_core(
        py: Python<'_>,
        res: CoreCurveEvalVjp,
        num_ctrlpts: usize,
        dim: usize,
    ) -> PyResult<Self> {
        let grad_u = freeze_array(PyArray1::from_vec(py, res.grad_u))?;
        let grad_ctrlpts = freeze_array(vec_to_pyarray2(py, num_ctrlpts, dim, res.grad_ctrlpts)?)?;
        let grad_weights = res
            .grad_weights
            .map(|gw| freeze_array(PyArray1::from_vec(py, gw)))
            .transpose()?;
        Ok(Self {
            grad_u,
            grad_ctrlpts,
            grad_weights,
        })
    }
}

#[pymethods]
impl PyCurveEvalVjp {
    #[getter]
    fn grad_u<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.grad_u.bind(py).clone()
    }

    #[getter]
    fn grad_ctrlpts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.grad_ctrlpts.bind(py).clone()
    }

    #[getter]
    fn grad_weights<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.grad_weights.as_ref().map(|w| w.bind(py).clone())
    }
}

#[pyclass(name = "SurfaceEvalVjp", module = "rtgeomdl._core", frozen)]
pub struct PySurfaceEvalVjp {
    grad_u: Py<PyArray1<f64>>,
    grad_v: Py<PyArray1<f64>>,
    grad_ctrlpts: Py<PyArray3<f64>>,
    grad_weights: Option<Py<PyArray2<f64>>>,
}

impl PySurfaceEvalVjp {
    fn from_core(
        py: Python<'_>,
        res: CoreSurfaceEvalVjp,
        nu: usize,
        nv: usize,
        dim: usize,
    ) -> PyResult<Self> {
        let grad_u = freeze_array(PyArray1::from_vec(py, res.grad_u))?;
        let grad_v = freeze_array(PyArray1::from_vec(py, res.grad_v))?;
        let grad_ctrlpts =
            freeze_array(vec_to_pyarray3(py, (nu, nv, dim), res.grad_ctrlpts)?)?;
        let grad_weights = res
            .grad_weights
            .map(|gw| freeze_array(vec_to_pyarray2(py, nu, nv, gw)?))
            .transpose()?;
        Ok(Self {
            grad_u,
            grad_v,
            grad_ctrlpts,
            grad_weights,
        })
    }
}

#[pymethods]
impl PySurfaceEvalVjp {
    #[getter]
    fn grad_u<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.grad_u.bind(py).clone()
    }

    #[getter]
    fn grad_v<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.grad_v.bind(py).clone()
    }

    #[getter]
    fn grad_ctrlpts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        self.grad_ctrlpts.bind(py).clone()
    }

    #[getter]
    fn grad_weights<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.grad_weights.as_ref().map(|w| w.bind(py).clone())
    }
}

#[pyclass(name = "CurveProjectDistanceVjp", module = "rtgeomdl._core", frozen)]
pub struct PyCurveProjectDistanceVjp {
    grad_targets: Py<PyArray2<f64>>,
    grad_ctrlpts: Py<PyArray2<f64>>,
    grad_weights: Option<Py<PyArray1<f64>>>,
}

impl PyCurveProjectDistanceVjp {
    fn from_core(
        py: Python<'_>,
        res: CoreProjectDistanceVjp,
        m: usize,
        num_ctrlpts: usize,
        dim: usize,
    ) -> PyResult<Self> {
        let grad_targets = freeze_array(vec_to_pyarray2(py, m, dim, res.grad_targets)?)?;
        let grad_ctrlpts = freeze_array(vec_to_pyarray2(py, num_ctrlpts, dim, res.grad_ctrlpts)?)?;
        let grad_weights = res
            .grad_weights
            .map(|gw| freeze_array(PyArray1::from_vec(py, gw)))
            .transpose()?;
        Ok(Self {
            grad_targets,
            grad_ctrlpts,
            grad_weights,
        })
    }
}

#[pymethods]
impl PyCurveProjectDistanceVjp {
    #[getter]
    fn grad_targets<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.grad_targets.bind(py).clone()
    }

    #[getter]
    fn grad_ctrlpts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.grad_ctrlpts.bind(py).clone()
    }

    #[getter]
    fn grad_weights<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.grad_weights.as_ref().map(|w| w.bind(py).clone())
    }
}

#[pyclass(name = "SurfaceProjectDistanceVjp", module = "rtgeomdl._core", frozen)]
pub struct PySurfaceProjectDistanceVjp {
    grad_targets: Py<PyArray2<f64>>,
    grad_ctrlpts: Py<PyArray3<f64>>,
    grad_weights: Option<Py<PyArray2<f64>>>,
}

impl PySurfaceProjectDistanceVjp {
    fn from_core(
        py: Python<'_>,
        res: CoreProjectDistanceVjp,
        m: usize,
        nu: usize,
        nv: usize,
        dim: usize,
    ) -> PyResult<Self> {
        let grad_targets = freeze_array(vec_to_pyarray2(py, m, dim, res.grad_targets)?)?;
        let grad_ctrlpts =
            freeze_array(vec_to_pyarray3(py, (nu, nv, dim), res.grad_ctrlpts)?)?;
        let grad_weights = res
            .grad_weights
            .map(|gw| freeze_array(vec_to_pyarray2(py, nu, nv, gw)?))
            .transpose()?;
        Ok(Self {
            grad_targets,
            grad_ctrlpts,
            grad_weights,
        })
    }
}

#[pymethods]
impl PySurfaceProjectDistanceVjp {
    #[getter]
    fn grad_targets<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.grad_targets.bind(py).clone()
    }

    #[getter]
    fn grad_ctrlpts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        self.grad_ctrlpts.bind(py).clone()
    }

    #[getter]
    fn grad_weights<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.grad_weights.as_ref().map(|w| w.bind(py).clone())
    }
}

#[pyclass(name = "CurveProjectVjp", module = "rtgeomdl._core", frozen)]
pub struct PyCurveProjectVjp {
    grad_targets: Py<PyArray2<f64>>,
    grad_ctrlpts: Py<PyArray2<f64>>,
    grad_weights: Option<Py<PyArray1<f64>>>,
    clamped: Py<PyArray1<bool>>,
    singular: Py<PyArray1<bool>>,
}

impl PyCurveProjectVjp {
    fn from_core(
        py: Python<'_>,
        res: CoreCurveProjectVjp,
        m: usize,
        num_ctrlpts: usize,
        dim: usize,
    ) -> PyResult<Self> {
        let grad_targets = freeze_array(vec_to_pyarray2(py, m, dim, res.grad_targets)?)?;
        let grad_ctrlpts = freeze_array(vec_to_pyarray2(py, num_ctrlpts, dim, res.grad_ctrlpts)?)?;
        let grad_weights = res
            .grad_weights
            .map(|gw| freeze_array(PyArray1::from_vec(py, gw)))
            .transpose()?;
        let clamped = freeze_array(PyArray1::from_vec(py, res.clamped))?;
        let singular = freeze_array(PyArray1::from_vec(py, res.singular))?;
        Ok(Self {
            grad_targets,
            grad_ctrlpts,
            grad_weights,
            clamped,
            singular,
        })
    }
}

#[pymethods]
impl PyCurveProjectVjp {
    #[getter]
    fn grad_targets<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.grad_targets.bind(py).clone()
    }

    #[getter]
    fn grad_ctrlpts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.grad_ctrlpts.bind(py).clone()
    }

    #[getter]
    fn grad_weights<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.grad_weights.as_ref().map(|w| w.bind(py).clone())
    }

    #[getter]
    fn clamped<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        self.clamped.bind(py).clone()
    }

    #[getter]
    fn singular<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        self.singular.bind(py).clone()
    }
}

#[pyclass(name = "SurfaceProjectVjp", module = "rtgeomdl._core", frozen)]
pub struct PySurfaceProjectVjp {
    grad_targets: Py<PyArray2<f64>>,
    grad_ctrlpts: Py<PyArray3<f64>>,
    grad_weights: Option<Py<PyArray2<f64>>>,
    clamped_u: Py<PyArray1<bool>>,
    clamped_v: Py<PyArray1<bool>>,
    singular: Py<PyArray1<bool>>,
}

impl PySurfaceProjectVjp {
    fn from_core(
        py: Python<'_>,
        res: CoreSurfaceProjectVjp,
        m: usize,
        nu: usize,
        nv: usize,
        dim: usize,
    ) -> PyResult<Self> {
        let grad_targets = freeze_array(vec_to_pyarray2(py, m, dim, res.grad_targets)?)?;
        let grad_ctrlpts =
            freeze_array(vec_to_pyarray3(py, (nu, nv, dim), res.grad_ctrlpts)?)?;
        let grad_weights = res
            .grad_weights
            .map(|gw| freeze_array(vec_to_pyarray2(py, nu, nv, gw)?))
            .transpose()?;
        let clamped_u = freeze_array(PyArray1::from_vec(py, res.clamped_u))?;
        let clamped_v = freeze_array(PyArray1::from_vec(py, res.clamped_v))?;
        let singular = freeze_array(PyArray1::from_vec(py, res.singular))?;
        Ok(Self {
            grad_targets,
            grad_ctrlpts,
            grad_weights,
            clamped_u,
            clamped_v,
            singular,
        })
    }
}

#[pymethods]
impl PySurfaceProjectVjp {
    #[getter]
    fn grad_targets<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.grad_targets.bind(py).clone()
    }

    #[getter]
    fn grad_ctrlpts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        self.grad_ctrlpts.bind(py).clone()
    }

    #[getter]
    fn grad_weights<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.grad_weights.as_ref().map(|w| w.bind(py).clone())
    }

    #[getter]
    fn clamped_u<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        self.clamped_u.bind(py).clone()
    }

    #[getter]
    fn clamped_v<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        self.clamped_v.bind(py).clone()
    }

    #[getter]
    fn singular<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        self.singular.bind(py).clone()
    }
}

#[pyclass(name = "CurveLsqDiffPlan", module = "rtgeomdl._core", frozen)]
pub struct PyCurveLsqDiffPlan {
    inner: CoreCurveLsqDiffPlan,
}

#[pymethods]
impl PyCurveLsqDiffPlan {
    #[new]
    #[pyo3(signature = (params, knots, degree, num_ctrlpts, point_weights = None, pin_endpoints = true, smoothing_lambda = 0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        params: PyReadonlyArray1<'_, f64>,
        knots: PyReadonlyArray1<'_, f64>,
        degree: usize,
        num_ctrlpts: usize,
        point_weights: Option<PyReadonlyArray1<'_, f64>>,
        pin_endpoints: bool,
        smoothing_lambda: f64,
    ) -> PyResult<Self> {
        let p_slice = as_c_slice_1d(&params, "params")?;
        let k_slice = as_c_slice_1d(&knots, "knots")?;
        let w_slice = opt_c_slice_1d(point_weights.as_ref(), "point_weights")?;
        let inner = py
            .detach(|| {
                CoreCurveLsqDiffPlan::new(
                    p_slice,
                    k_slice,
                    degree,
                    num_ctrlpts,
                    w_slice,
                    pin_endpoints,
                    smoothing_lambda,
                )
            })
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (points, degree, num_ctrlpts, method = "chord", point_weights = None, pin_endpoints = true, smoothing_lambda = 0.0, custom_params = None, custom_knots = None))]
    #[allow(clippy::too_many_arguments)]
    fn from_points(
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f64>,
        degree: usize,
        num_ctrlpts: usize,
        method: &str,
        point_weights: Option<PyReadonlyArray1<'_, f64>>,
        pin_endpoints: bool,
        smoothing_lambda: f64,
        custom_params: Option<PyReadonlyArray1<'_, f64>>,
        custom_knots: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<(Self, PyNurbsCurve)> {
        let dim = points.shape()[1];
        let pts_slice = as_c_slice_2d(&points, "points")?;
        let pw_slice = opt_c_slice_1d(point_weights.as_ref(), "point_weights")?;
        let cp_slice = opt_c_slice_1d(custom_params.as_ref(), "custom_params")?;
        let ck_slice = opt_c_slice_1d(custom_knots.as_ref(), "custom_knots")?;
        let param_method = parse_param_method(method)?;
        let (plan, curve) = py
            .detach(|| {
                CoreCurveLsqDiffPlan::from_points(
                    pts_slice,
                    dim,
                    degree,
                    num_ctrlpts,
                    param_method,
                    pw_slice,
                    pin_endpoints,
                    smoothing_lambda,
                    cp_slice,
                    ck_slice,
                )
            })
            .map_err(to_py_err)?;
        Ok((Self { inner: plan }, PyNurbsCurve::from_core(curve)))
    }

    #[getter]
    fn degree(&self) -> usize {
        self.inner.degree()
    }

    #[getter]
    fn num_ctrlpts(&self) -> usize {
        self.inner.num_ctrlpts()
    }

    #[getter]
    fn num_points(&self) -> usize {
        self.inner.num_points()
    }

    #[getter]
    fn pin_endpoints(&self) -> bool {
        self.inner.pin_endpoints()
    }

    #[getter]
    fn smoothing_lambda(&self) -> f64 {
        self.inner.smoothing_lambda()
    }

    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.params())
    }

    #[getter]
    fn knots<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.knots())
    }

    fn solve<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let shape = points.shape();
        let (m, dim) = (shape[0], shape[1]);
        if m != self.inner.num_points() {
            return Err(PyValueError::new_err(format!(
                "points must have {} rows, got {m}",
                self.inner.num_points()
            )));
        }
        let pts_slice = as_c_slice_2d(&points, "points")?;
        let flat = py
            .detach(|| self.inner.solve(pts_slice, dim))
            .map_err(to_py_err)?;
        vec_to_pyarray2(py, self.inner.num_ctrlpts(), dim, flat)
    }

    fn vjp<'py>(
        &self,
        py: Python<'py>,
        grad_ctrlpts: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let shape = grad_ctrlpts.shape();
        let (n, dim) = (shape[0], shape[1]);
        if n != self.inner.num_ctrlpts() {
            return Err(PyValueError::new_err(format!(
                "grad_ctrlpts must have {} rows, got {n}",
                self.inner.num_ctrlpts()
            )));
        }
        let gp_slice = as_c_slice_2d(&grad_ctrlpts, "grad_ctrlpts")?;
        let flat = py
            .detach(|| self.inner.vjp(gp_slice, dim))
            .map_err(to_py_err)?;
        vec_to_pyarray2(py, self.inner.num_points(), dim, flat)
    }

    #[pyo3(signature = (points, grad_ctrlpts, method = "chord", custom_params = false, custom_knots = false, grad_params = None, grad_knots = None))]
    #[allow(clippy::too_many_arguments)]
    fn _vjp_full<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'_, f64>,
        grad_ctrlpts: PyReadonlyArray2<'_, f64>,
        method: &str,
        custom_params: bool,
        custom_knots: bool,
        grad_params: Option<PyReadonlyArray1<'_, f64>>,
        grad_knots: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let p_shape = points.shape();
        let g_shape = grad_ctrlpts.shape();
        let (m, dim) = (p_shape[0], p_shape[1]);
        if m != self.inner.num_points() {
            return Err(PyValueError::new_err(format!(
                "points must have {} rows, got {m}",
                self.inner.num_points()
            )));
        }
        if g_shape[0] != self.inner.num_ctrlpts() || g_shape[1] != dim {
            return Err(PyValueError::new_err(format!(
                "grad_ctrlpts must have shape ({}, {dim}), got ({}, {})",
                self.inner.num_ctrlpts(),
                g_shape[0],
                g_shape[1]
            )));
        }
        let pts_slice = as_c_slice_2d(&points, "points")?;
        let gp_slice = as_c_slice_2d(&grad_ctrlpts, "grad_ctrlpts")?;
        let ep_slice = opt_c_slice_1d(grad_params.as_ref(), "grad_params")?;
        let ek_slice = opt_c_slice_1d(grad_knots.as_ref(), "grad_knots")?;
        let param_method = parse_param_method(method)?;
        let flat = py
            .detach(|| {
                self.inner.vjp_full(
                    pts_slice,
                    gp_slice,
                    dim,
                    param_method,
                    custom_params,
                    custom_knots,
                    ep_slice,
                    ek_slice,
                )
            })
            .map_err(to_py_err)?;
        vec_to_pyarray2(py, self.inner.num_points(), dim, flat)
    }
}

#[pyclass(name = "SurfaceLsqDiffPlan", module = "rtgeomdl._core", frozen)]
pub struct PySurfaceLsqDiffPlan {
    inner: CoreSurfaceLsqDiffPlan,
}

#[pymethods]
impl PySurfaceLsqDiffPlan {
    #[new]
    #[pyo3(signature = (params_u, params_v, knots_u, knots_v, degree_u, degree_v, num_ctrlpts_u, num_ctrlpts_v, pin_endpoints = true, smoothing_lambda = 0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        params_u: PyReadonlyArray1<'_, f64>,
        params_v: PyReadonlyArray1<'_, f64>,
        knots_u: PyReadonlyArray1<'_, f64>,
        knots_v: PyReadonlyArray1<'_, f64>,
        degree_u: usize,
        degree_v: usize,
        num_ctrlpts_u: usize,
        num_ctrlpts_v: usize,
        pin_endpoints: bool,
        smoothing_lambda: f64,
    ) -> PyResult<Self> {
        let pu = as_c_slice_1d(&params_u, "params_u")?;
        let pv = as_c_slice_1d(&params_v, "params_v")?;
        let ku = as_c_slice_1d(&knots_u, "knots_u")?;
        let kv = as_c_slice_1d(&knots_v, "knots_v")?;
        let inner = py
            .detach(|| {
                CoreSurfaceLsqDiffPlan::new(
                    pu,
                    pv,
                    ku,
                    kv,
                    degree_u,
                    degree_v,
                    num_ctrlpts_u,
                    num_ctrlpts_v,
                    pin_endpoints,
                    smoothing_lambda,
                )
            })
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (grid, degree_u, degree_v, num_ctrlpts_u, num_ctrlpts_v, method = "chord", pin_endpoints = true, smoothing_lambda = 0.0, custom_params_u = None, custom_params_v = None, custom_knots_u = None, custom_knots_v = None))]
    #[allow(clippy::too_many_arguments)]
    fn from_grid(
        py: Python<'_>,
        grid: PyReadonlyArray3<'_, f64>,
        degree_u: usize,
        degree_v: usize,
        num_ctrlpts_u: usize,
        num_ctrlpts_v: usize,
        method: &str,
        pin_endpoints: bool,
        smoothing_lambda: f64,
        custom_params_u: Option<PyReadonlyArray1<'_, f64>>,
        custom_params_v: Option<PyReadonlyArray1<'_, f64>>,
        custom_knots_u: Option<PyReadonlyArray1<'_, f64>>,
        custom_knots_v: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<(Self, PyNurbsSurface)> {
        let shape = grid.shape();
        let (nu_pts, nv_pts, dim) = (shape[0], shape[1], shape[2]);
        let grid_slice = as_c_slice_3d(&grid, "grid")?;
        let cpu = opt_c_slice_1d(custom_params_u.as_ref(), "custom_params_u")?;
        let cpv = opt_c_slice_1d(custom_params_v.as_ref(), "custom_params_v")?;
        let cku = opt_c_slice_1d(custom_knots_u.as_ref(), "custom_knots_u")?;
        let ckv = opt_c_slice_1d(custom_knots_v.as_ref(), "custom_knots_v")?;
        let param_method = parse_param_method(method)?;
        let (plan, surf) = py
            .detach(|| {
                CoreSurfaceLsqDiffPlan::from_grid(
                    grid_slice,
                    nu_pts,
                    nv_pts,
                    dim,
                    degree_u,
                    degree_v,
                    num_ctrlpts_u,
                    num_ctrlpts_v,
                    param_method,
                    pin_endpoints,
                    smoothing_lambda,
                    cpu,
                    cpv,
                    cku,
                    ckv,
                )
            })
            .map_err(to_py_err)?;
        Ok((Self { inner: plan }, PyNurbsSurface::from_core(surf)))
    }

    #[getter]
    fn degree_u(&self) -> usize {
        self.inner.degree_u()
    }

    #[getter]
    fn degree_v(&self) -> usize {
        self.inner.degree_v()
    }

    #[getter]
    fn num_ctrlpts_u(&self) -> usize {
        self.inner.num_ctrlpts_u()
    }

    #[getter]
    fn num_ctrlpts_v(&self) -> usize {
        self.inner.num_ctrlpts_v()
    }

    #[getter]
    fn num_points_u(&self) -> usize {
        self.inner.num_points_u()
    }

    #[getter]
    fn num_points_v(&self) -> usize {
        self.inner.num_points_v()
    }

    #[getter]
    fn params_u<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.params_u())
    }

    #[getter]
    fn params_v<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.params_v())
    }

    #[getter]
    fn knots_u<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.knots_u())
    }

    #[getter]
    fn knots_v<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.knots_v())
    }

    #[getter]
    fn pin_endpoints(&self) -> bool {
        self.inner.pin_endpoints()
    }

    #[getter]
    fn smoothing_lambda(&self) -> f64 {
        self.inner.smoothing_lambda()
    }

    fn solve<'py>(
        &self,
        py: Python<'py>,
        grid: PyReadonlyArray3<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let shape = grid.shape();
        let (nu, nv, dim) = (shape[0], shape[1], shape[2]);
        if nu != self.inner.num_points_u() || nv != self.inner.num_points_v() {
            return Err(PyValueError::new_err(format!(
                "grid must have shape ({}, {}, dim), got ({nu}, {nv}, {dim})",
                self.inner.num_points_u(),
                self.inner.num_points_v()
            )));
        }
        let grid_slice = as_c_slice_3d(&grid, "grid")?;
        let flat = py
            .detach(|| self.inner.solve(grid_slice, dim))
            .map_err(to_py_err)?;
        vec_to_pyarray3(
            py,
            (self.inner.num_ctrlpts_u(), self.inner.num_ctrlpts_v(), dim),
            flat,
        )
    }

    fn vjp<'py>(
        &self,
        py: Python<'py>,
        grad_ctrlpts: PyReadonlyArray3<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let shape = grad_ctrlpts.shape();
        let (nu, nv, dim) = (shape[0], shape[1], shape[2]);
        if nu != self.inner.num_ctrlpts_u() || nv != self.inner.num_ctrlpts_v() {
            return Err(PyValueError::new_err(format!(
                "grad_ctrlpts must have shape ({}, {}, dim), got ({nu}, {nv}, {dim})",
                self.inner.num_ctrlpts_u(),
                self.inner.num_ctrlpts_v()
            )));
        }
        let gp_slice = as_c_slice_3d(&grad_ctrlpts, "grad_ctrlpts")?;
        let flat = py
            .detach(|| self.inner.vjp(gp_slice, dim))
            .map_err(to_py_err)?;
        vec_to_pyarray3(
            py,
            (self.inner.num_points_u(), self.inner.num_points_v(), dim),
            flat,
        )
    }

    #[pyo3(signature = (grid, grad_ctrlpts, method = "chord", custom_params_u = false, custom_params_v = false, custom_knots_u = false, custom_knots_v = false, grad_params_u = None, grad_params_v = None, grad_knots_u = None, grad_knots_v = None))]
    #[allow(clippy::too_many_arguments)]
    fn _vjp_full<'py>(
        &self,
        py: Python<'py>,
        grid: PyReadonlyArray3<'_, f64>,
        grad_ctrlpts: PyReadonlyArray3<'_, f64>,
        method: &str,
        custom_params_u: bool,
        custom_params_v: bool,
        custom_knots_u: bool,
        custom_knots_v: bool,
        grad_params_u: Option<PyReadonlyArray1<'_, f64>>,
        grad_params_v: Option<PyReadonlyArray1<'_, f64>>,
        grad_knots_u: Option<PyReadonlyArray1<'_, f64>>,
        grad_knots_v: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let g_shape = grid.shape();
        let gp_shape = grad_ctrlpts.shape();
        let (nu, nv, dim) = (g_shape[0], g_shape[1], g_shape[2]);
        if nu != self.inner.num_points_u() || nv != self.inner.num_points_v() {
            return Err(PyValueError::new_err(format!(
                "grid must have shape ({}, {}, dim), got ({nu}, {nv}, {dim})",
                self.inner.num_points_u(),
                self.inner.num_points_v()
            )));
        }
        if gp_shape[0] != self.inner.num_ctrlpts_u()
            || gp_shape[1] != self.inner.num_ctrlpts_v()
            || gp_shape[2] != dim
        {
            return Err(PyValueError::new_err(format!(
                "grad_ctrlpts must have shape ({}, {}, {dim}), got ({}, {}, {})",
                self.inner.num_ctrlpts_u(),
                self.inner.num_ctrlpts_v(),
                gp_shape[0],
                gp_shape[1],
                gp_shape[2]
            )));
        }
        let grid_slice = as_c_slice_3d(&grid, "grid")?;
        let gp_slice = as_c_slice_3d(&grad_ctrlpts, "grad_ctrlpts")?;
        let epu = opt_c_slice_1d(grad_params_u.as_ref(), "grad_params_u")?;
        let epv = opt_c_slice_1d(grad_params_v.as_ref(), "grad_params_v")?;
        let eku = opt_c_slice_1d(grad_knots_u.as_ref(), "grad_knots_u")?;
        let ekv = opt_c_slice_1d(grad_knots_v.as_ref(), "grad_knots_v")?;
        let param_method = parse_param_method(method)?;
        let flat = py
            .detach(|| {
                self.inner.vjp_full(
                    grid_slice,
                    gp_slice,
                    dim,
                    param_method,
                    custom_params_u,
                    custom_params_v,
                    custom_knots_u,
                    custom_knots_v,
                    epu,
                    epv,
                    eku,
                    ekv,
                )
            })
            .map_err(to_py_err)?;
        vec_to_pyarray3(
            py,
            (self.inner.num_points_u(), self.inner.num_points_v(), dim),
            flat,
        )
    }
}

fn check_shape_2d(shape: &[usize], r: usize, c: usize, name: &str) -> PyResult<()> {
    if shape[0] != r || shape[1] != c {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape ({r}, {c}), got ({}, {})",
            shape[0], shape[1]
        )));
    }
    Ok(())
}

fn check_shape_3d(shape: &[usize], a: usize, b: usize, c: usize, name: &str) -> PyResult<()> {
    if shape[0] != a || shape[1] != b || shape[2] != c {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape ({a}, {b}, {c}), got ({}, {}, {})",
            shape[0], shape[1], shape[2]
        )));
    }
    Ok(())
}

#[pyfunction]
fn curve_eval_vjp(
    py: Python<'_>,
    curve: &PyNurbsCurve,
    params: PyReadonlyArray1<'_, f64>,
    grad_out: PyReadonlyArray2<'_, f64>,
) -> PyResult<PyCurveEvalVjp> {
    let core = curve.as_core();
    let p_slice = as_c_slice_1d(&params, "params")?;
    let g_slice = as_c_slice_2d(&grad_out, "grad_out")?;
    check_shape_2d(grad_out.shape(), p_slice.len(), core.dim(), "grad_out")?;
    let res = py
        .detach(|| core_curve_eval_vjp(core, p_slice, g_slice))
        .map_err(to_py_err)?;
    PyCurveEvalVjp::from_core(py, res, core.num_ctrlpts(), core.dim())
}

#[pyfunction]
#[pyo3(signature = (curve, params, tan_u = None, tan_ctrlpts = None, tan_weights = None))]
fn curve_eval_jvp<'py>(
    py: Python<'py>,
    curve: &PyNurbsCurve,
    params: PyReadonlyArray1<'_, f64>,
    tan_u: Option<PyReadonlyArray1<'_, f64>>,
    tan_ctrlpts: Option<PyReadonlyArray2<'_, f64>>,
    tan_weights: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let core = curve.as_core();
    let p_slice = as_c_slice_1d(&params, "params")?;
    let tu_slice = opt_c_slice_1d(tan_u.as_ref(), "tan_u")?;
    if let Some(ref tp) = tan_ctrlpts {
        check_shape_2d(tp.shape(), core.num_ctrlpts(), core.dim(), "tan_ctrlpts")?;
    }
    let tp_slice = opt_c_slice_2d(tan_ctrlpts.as_ref(), "tan_ctrlpts")?;
    let tw_slice = opt_c_slice_1d(tan_weights.as_ref(), "tan_weights")?;
    let flat = py
        .detach(|| core_curve_eval_jvp(core, p_slice, tu_slice, tp_slice, tw_slice))
        .map_err(to_py_err)?;
    vec_to_pyarray2(py, p_slice.len(), core.dim(), flat)
}

#[pyfunction]
fn curve_eval_ders_vjp(
    py: Python<'_>,
    curve: &PyNurbsCurve,
    params: PyReadonlyArray1<'_, f64>,
    order: usize,
    grad_out: PyReadonlyArray3<'_, f64>,
) -> PyResult<PyCurveEvalVjp> {
    let core = curve.as_core();
    let p_slice = as_c_slice_1d(&params, "params")?;
    let g_slice = as_c_slice_3d(&grad_out, "grad_out")?;
    let order_p1 = order.checked_add(1).ok_or_else(|| {
        PyValueError::new_err("derivative order overflows usize")
    })?;
    check_shape_3d(grad_out.shape(), p_slice.len(), order_p1, core.dim(), "grad_out")?;
    let res = py
        .detach(|| core_curve_eval_ders_vjp(core, p_slice, order, g_slice))
        .map_err(to_py_err)?;
    PyCurveEvalVjp::from_core(py, res, core.num_ctrlpts(), core.dim())
}

#[pyfunction]
#[pyo3(signature = (curve, params, order, tan_u = None, tan_ctrlpts = None, tan_weights = None))]
fn curve_eval_ders_jvp<'py>(
    py: Python<'py>,
    curve: &PyNurbsCurve,
    params: PyReadonlyArray1<'_, f64>,
    order: usize,
    tan_u: Option<PyReadonlyArray1<'_, f64>>,
    tan_ctrlpts: Option<PyReadonlyArray2<'_, f64>>,
    tan_weights: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let core = curve.as_core();
    let order_p1 = order
        .checked_add(1)
        .ok_or_else(|| PyValueError::new_err("derivative order overflows usize"))?;
    let p_slice = as_c_slice_1d(&params, "params")?;
    let tu_slice = opt_c_slice_1d(tan_u.as_ref(), "tan_u")?;
    if let Some(ref tp) = tan_ctrlpts {
        check_shape_2d(tp.shape(), core.num_ctrlpts(), core.dim(), "tan_ctrlpts")?;
    }
    let tp_slice = opt_c_slice_2d(tan_ctrlpts.as_ref(), "tan_ctrlpts")?;
    let tw_slice = opt_c_slice_1d(tan_weights.as_ref(), "tan_weights")?;
    let flat = py
        .detach(|| core_curve_eval_ders_jvp(core, p_slice, order, tu_slice, tp_slice, tw_slice))
        .map_err(to_py_err)?;
    vec_to_pyarray3(py, (p_slice.len(), order_p1, core.dim()), flat)
}

#[pyfunction]
fn surface_eval_vjp(
    py: Python<'_>,
    surface: &PyNurbsSurface,
    us: PyReadonlyArray1<'_, f64>,
    vs: PyReadonlyArray1<'_, f64>,
    grad_out: PyReadonlyArray2<'_, f64>,
) -> PyResult<PySurfaceEvalVjp> {
    let core = surface.as_core();
    let u_slice = as_c_slice_1d(&us, "us")?;
    let v_slice = as_c_slice_1d(&vs, "vs")?;
    let g_slice = as_c_slice_2d(&grad_out, "grad_out")?;
    check_shape_2d(grad_out.shape(), u_slice.len(), core.dim(), "grad_out")?;
    let res = py
        .detach(|| core_surface_eval_vjp(core, u_slice, v_slice, g_slice))
        .map_err(to_py_err)?;
    PySurfaceEvalVjp::from_core(
        py,
        res,
        core.num_ctrlpts_u(),
        core.num_ctrlpts_v(),
        core.dim(),
    )
}

#[pyfunction]
#[pyo3(signature = (surface, us, vs, tan_u = None, tan_v = None, tan_ctrlpts = None, tan_weights = None))]
#[allow(clippy::too_many_arguments)]
fn surface_eval_jvp<'py>(
    py: Python<'py>,
    surface: &PyNurbsSurface,
    us: PyReadonlyArray1<'_, f64>,
    vs: PyReadonlyArray1<'_, f64>,
    tan_u: Option<PyReadonlyArray1<'_, f64>>,
    tan_v: Option<PyReadonlyArray1<'_, f64>>,
    tan_ctrlpts: Option<PyReadonlyArray3<'_, f64>>,
    tan_weights: Option<PyReadonlyArray2<'_, f64>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let core = surface.as_core();
    let u_slice = as_c_slice_1d(&us, "us")?;
    let v_slice = as_c_slice_1d(&vs, "vs")?;
    let tu_slice = opt_c_slice_1d(tan_u.as_ref(), "tan_u")?;
    let tv_slice = opt_c_slice_1d(tan_v.as_ref(), "tan_v")?;
    if let Some(ref tp) = tan_ctrlpts {
        check_shape_3d(
            tp.shape(),
            core.num_ctrlpts_u(),
            core.num_ctrlpts_v(),
            core.dim(),
            "tan_ctrlpts",
        )?;
    }
    if let Some(ref tw) = tan_weights {
        check_shape_2d(
            tw.shape(),
            core.num_ctrlpts_u(),
            core.num_ctrlpts_v(),
            "tan_weights",
        )?;
    }
    let tp_slice = opt_c_slice_3d(tan_ctrlpts.as_ref(), "tan_ctrlpts")?;
    let tw_slice = opt_c_slice_2d(tan_weights.as_ref(), "tan_weights")?;
    let flat = py
        .detach(|| {
            core_surface_eval_jvp(
                core, u_slice, v_slice, tu_slice, tv_slice, tp_slice, tw_slice,
            )
        })
        .map_err(to_py_err)?;
    vec_to_pyarray2(py, u_slice.len(), core.dim(), flat)
}

#[pyfunction]
fn surface_eval_grid_vjp(
    py: Python<'_>,
    surface: &PyNurbsSurface,
    us: PyReadonlyArray1<'_, f64>,
    vs: PyReadonlyArray1<'_, f64>,
    grad_out: PyReadonlyArray3<'_, f64>,
) -> PyResult<PySurfaceEvalVjp> {
    let core = surface.as_core();
    let u_slice = as_c_slice_1d(&us, "us")?;
    let v_slice = as_c_slice_1d(&vs, "vs")?;
    let g_slice = as_c_slice_3d(&grad_out, "grad_out")?;
    check_shape_3d(
        grad_out.shape(),
        u_slice.len(),
        v_slice.len(),
        core.dim(),
        "grad_out",
    )?;
    let res = py
        .detach(|| core_surface_eval_grid_vjp(core, u_slice, v_slice, g_slice))
        .map_err(to_py_err)?;
    PySurfaceEvalVjp::from_core(
        py,
        res,
        core.num_ctrlpts_u(),
        core.num_ctrlpts_v(),
        core.dim(),
    )
}

#[pyfunction]
fn surface_eval_ders1_vjp(
    py: Python<'_>,
    surface: &PyNurbsSurface,
    us: PyReadonlyArray1<'_, f64>,
    vs: PyReadonlyArray1<'_, f64>,
    grad_s: PyReadonlyArray2<'_, f64>,
    grad_su: PyReadonlyArray2<'_, f64>,
    grad_sv: PyReadonlyArray2<'_, f64>,
) -> PyResult<PySurfaceEvalVjp> {
    let core = surface.as_core();
    let u_slice = as_c_slice_1d(&us, "us")?;
    let v_slice = as_c_slice_1d(&vs, "vs")?;
    let gs_slice = as_c_slice_2d(&grad_s, "grad_s")?;
    let gsu_slice = as_c_slice_2d(&grad_su, "grad_su")?;
    let gsv_slice = as_c_slice_2d(&grad_sv, "grad_sv")?;
    check_shape_2d(grad_s.shape(), u_slice.len(), core.dim(), "grad_s")?;
    check_shape_2d(grad_su.shape(), u_slice.len(), core.dim(), "grad_su")?;
    check_shape_2d(grad_sv.shape(), u_slice.len(), core.dim(), "grad_sv")?;
    let res = py
        .detach(|| {
            core_surface_eval_ders1_vjp(core, u_slice, v_slice, gs_slice, gsu_slice, gsv_slice)
        })
        .map_err(to_py_err)?;
    PySurfaceEvalVjp::from_core(
        py,
        res,
        core.num_ctrlpts_u(),
        core.num_ctrlpts_v(),
        core.dim(),
    )
}

#[pyfunction]
#[pyo3(signature = (curve, targets, params, grad_dist, squared = false))]
fn project_curve_distance_vjp(
    py: Python<'_>,
    curve: &PyNurbsCurve,
    targets: PyReadonlyArray2<'_, f64>,
    params: PyReadonlyArray1<'_, f64>,
    grad_dist: PyReadonlyArray1<'_, f64>,
    squared: bool,
) -> PyResult<PyCurveProjectDistanceVjp> {
    let core = curve.as_core();
    let t_slice = as_c_slice_2d(&targets, "targets")?;
    let p_slice = as_c_slice_1d(&params, "params")?;
    let gd_slice = as_c_slice_1d(&grad_dist, "grad_dist")?;
    check_shape_2d(targets.shape(), p_slice.len(), core.dim(), "targets")?;
    let res = py
        .detach(|| core_project_curve_distance_vjp(core, t_slice, p_slice, gd_slice, squared))
        .map_err(to_py_err)?;
    PyCurveProjectDistanceVjp::from_core(py, res, p_slice.len(), core.num_ctrlpts(), core.dim())
}

#[pyfunction]
#[pyo3(signature = (surface, targets, params_u, params_v, grad_dist, squared = false))]
fn project_surface_distance_vjp(
    py: Python<'_>,
    surface: &PyNurbsSurface,
    targets: PyReadonlyArray2<'_, f64>,
    params_u: PyReadonlyArray1<'_, f64>,
    params_v: PyReadonlyArray1<'_, f64>,
    grad_dist: PyReadonlyArray1<'_, f64>,
    squared: bool,
) -> PyResult<PySurfaceProjectDistanceVjp> {
    let core = surface.as_core();
    let t_slice = as_c_slice_2d(&targets, "targets")?;
    let pu_slice = as_c_slice_1d(&params_u, "params_u")?;
    let pv_slice = as_c_slice_1d(&params_v, "params_v")?;
    let gd_slice = as_c_slice_1d(&grad_dist, "grad_dist")?;
    check_shape_2d(targets.shape(), pu_slice.len(), core.dim(), "targets")?;
    let res = py
        .detach(|| {
            core_project_surface_distance_vjp(core, t_slice, pu_slice, pv_slice, gd_slice, squared)
        })
        .map_err(to_py_err)?;
    PySurfaceProjectDistanceVjp::from_core(
        py,
        res,
        pu_slice.len(),
        core.num_ctrlpts_u(),
        core.num_ctrlpts_v(),
        core.dim(),
    )
}

#[pyfunction]
#[pyo3(signature = (curve, targets, params, grad_u = None, grad_points = None, grad_dist = None, squared_dist = false))]
#[allow(clippy::too_many_arguments)]
fn project_curve_vjp(
    py: Python<'_>,
    curve: &PyNurbsCurve,
    targets: PyReadonlyArray2<'_, f64>,
    params: PyReadonlyArray1<'_, f64>,
    grad_u: Option<PyReadonlyArray1<'_, f64>>,
    grad_points: Option<PyReadonlyArray2<'_, f64>>,
    grad_dist: Option<PyReadonlyArray1<'_, f64>>,
    squared_dist: bool,
) -> PyResult<PyCurveProjectVjp> {
    let core = curve.as_core();
    let t_slice = as_c_slice_2d(&targets, "targets")?;
    let p_slice = as_c_slice_1d(&params, "params")?;
    let gu_slice = opt_c_slice_1d(grad_u.as_ref(), "grad_u")?;
    if let Some(ref gp) = grad_points {
        check_shape_2d(gp.shape(), p_slice.len(), core.dim(), "grad_points")?;
    }
    let gp_slice = opt_c_slice_2d(grad_points.as_ref(), "grad_points")?;
    let gd_slice = opt_c_slice_1d(grad_dist.as_ref(), "grad_dist")?;
    check_shape_2d(targets.shape(), p_slice.len(), core.dim(), "targets")?;
    let res = py
        .detach(|| {
            core_project_curve_vjp(
                core,
                t_slice,
                p_slice,
                gu_slice,
                gp_slice,
                gd_slice,
                squared_dist,
            )
        })
        .map_err(to_py_err)?;
    PyCurveProjectVjp::from_core(py, res, p_slice.len(), core.num_ctrlpts(), core.dim())
}

#[pyfunction]
#[pyo3(signature = (surface, targets, params_u, params_v, grad_u = None, grad_v = None, grad_points = None, grad_dist = None, squared_dist = false))]
#[allow(clippy::too_many_arguments)]
fn project_surface_vjp(
    py: Python<'_>,
    surface: &PyNurbsSurface,
    targets: PyReadonlyArray2<'_, f64>,
    params_u: PyReadonlyArray1<'_, f64>,
    params_v: PyReadonlyArray1<'_, f64>,
    grad_u: Option<PyReadonlyArray1<'_, f64>>,
    grad_v: Option<PyReadonlyArray1<'_, f64>>,
    grad_points: Option<PyReadonlyArray2<'_, f64>>,
    grad_dist: Option<PyReadonlyArray1<'_, f64>>,
    squared_dist: bool,
) -> PyResult<PySurfaceProjectVjp> {
    let core = surface.as_core();
    let t_slice = as_c_slice_2d(&targets, "targets")?;
    let pu_slice = as_c_slice_1d(&params_u, "params_u")?;
    let pv_slice = as_c_slice_1d(&params_v, "params_v")?;
    let gu_slice = opt_c_slice_1d(grad_u.as_ref(), "grad_u")?;
    let gv_slice = opt_c_slice_1d(grad_v.as_ref(), "grad_v")?;
    if let Some(ref gp) = grad_points {
        check_shape_2d(gp.shape(), pu_slice.len(), core.dim(), "grad_points")?;
    }
    let gp_slice = opt_c_slice_2d(grad_points.as_ref(), "grad_points")?;
    let gd_slice = opt_c_slice_1d(grad_dist.as_ref(), "grad_dist")?;
    check_shape_2d(targets.shape(), pu_slice.len(), core.dim(), "targets")?;
    let res = py
        .detach(|| {
            core_project_surface_vjp(
                core,
                t_slice,
                pu_slice,
                pv_slice,
                gu_slice,
                gv_slice,
                gp_slice,
                gd_slice,
                squared_dist,
            )
        })
        .map_err(to_py_err)?;
    PySurfaceProjectVjp::from_core(
        py,
        res,
        pu_slice.len(),
        core.num_ctrlpts_u(),
        core.num_ctrlpts_v(),
        core.dim(),
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCurveEvalVjp>()?;
    m.add_class::<PySurfaceEvalVjp>()?;
    m.add_class::<PyCurveProjectDistanceVjp>()?;
    m.add_class::<PySurfaceProjectDistanceVjp>()?;
    m.add_class::<PyCurveProjectVjp>()?;
    m.add_class::<PySurfaceProjectVjp>()?;
    m.add_class::<PyCurveLsqDiffPlan>()?;
    m.add_class::<PySurfaceLsqDiffPlan>()?;
    m.add_function(wrap_pyfunction!(curve_eval_vjp, m)?)?;
    m.add_function(wrap_pyfunction!(curve_eval_jvp, m)?)?;
    m.add_function(wrap_pyfunction!(curve_eval_ders_vjp, m)?)?;
    m.add_function(wrap_pyfunction!(curve_eval_ders_jvp, m)?)?;
    m.add_function(wrap_pyfunction!(surface_eval_vjp, m)?)?;
    m.add_function(wrap_pyfunction!(surface_eval_jvp, m)?)?;
    m.add_function(wrap_pyfunction!(surface_eval_grid_vjp, m)?)?;
    m.add_function(wrap_pyfunction!(surface_eval_ders1_vjp, m)?)?;
    m.add_function(wrap_pyfunction!(project_curve_distance_vjp, m)?)?;
    m.add_function(wrap_pyfunction!(project_surface_distance_vjp, m)?)?;
    m.add_function(wrap_pyfunction!(project_curve_vjp, m)?)?;
    m.add_function(wrap_pyfunction!(project_surface_vjp, m)?)?;
    Ok(())
}
