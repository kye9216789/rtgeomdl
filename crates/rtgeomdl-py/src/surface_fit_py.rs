use crate::convert::{
    as_c_slice_2d, as_c_slice_3d, freeze_array, opt_c_slice_1d, parse_param_method,
    parse_scattered_reparam_mode, parse_surface_init_mode, parse_tangent_method, to_py_err,
    StrictF64, StrictUsize,
};
use crate::surface_py::PyNurbsSurface;
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rtgeomdl_core::{
    approximate_surface as core_approximate_surface,
    fit_scattered_surface as core_fit_scattered_surface,
    interpolate_surface as core_interpolate_surface,
    local_interpolate_surface as core_local_interpolate_surface, FitOptions,
    ScatteredSurfaceFitOptions, ScatteredSurfaceFitResult as CoreScatteredSurfaceFitResult,
    SurfaceFitResult as CoreSurfaceFitResult,
};

#[pyclass(name = "SurfaceFitResult", module = "rtgeomdl._core", frozen)]
pub struct PySurfaceFitResult {
    surface: Py<PyNurbsSurface>,
    max_error: f64,
    rms_error: f64,
}

impl PySurfaceFitResult {
    pub(crate) fn from_core(py: Python<'_>, res: CoreSurfaceFitResult) -> PyResult<Self> {
        let surface = Py::new(py, PyNurbsSurface::from_core(res.surface))?;
        Ok(Self {
            surface,
            max_error: res.max_error,
            rms_error: res.rms_error,
        })
    }
}

#[pymethods]
impl PySurfaceFitResult {
    #[getter]
    fn surface<'py>(&self, py: Python<'py>) -> Bound<'py, PyNurbsSurface> {
        self.surface.bind(py).clone()
    }

    #[getter]
    fn max_error(&self) -> f64 {
        self.max_error
    }

    #[getter]
    fn rms_error(&self) -> f64 {
        self.rms_error
    }

    fn __repr__(&self) -> String {
        format!(
            "SurfaceFitResult(max_error={}, rms_error={})",
            self.max_error, self.rms_error
        )
    }
}

#[pyfunction]
#[pyo3(signature = (grid, degree_u, degree_v, method = "chord"))]
pub(crate) fn interpolate_surface(
    py: Python<'_>,
    grid: PyReadonlyArray3<'_, f64>,
    degree_u: usize,
    degree_v: usize,
    method: &str,
) -> PyResult<PyNurbsSurface> {
    let shape = grid.shape();
    let (nu, nv, dim) = (shape[0], shape[1], shape[2]);
    let grid_slice = as_c_slice_3d(&grid, "grid")?;
    let param_method = parse_param_method(method)?;
    let surface = py
        .detach(|| {
            core_interpolate_surface(grid_slice, nu, nv, dim, degree_u, degree_v, param_method)
        })
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(surface))
}

#[pyfunction]
#[pyo3(signature = (grid, tangent_method = "bessel"))]
pub(crate) fn local_interpolate_surface(
    py: Python<'_>,
    grid: PyReadonlyArray3<'_, f64>,
    tangent_method: &str,
) -> PyResult<PyNurbsSurface> {
    let shape = grid.shape();
    let (nu, nv, dim) = (shape[0], shape[1], shape[2]);
    let grid_slice = as_c_slice_3d(&grid, "grid")?;
    let t_method = parse_tangent_method(tangent_method)?;
    let surface = py
        .detach(|| core_local_interpolate_surface(grid_slice, nu, nv, dim, t_method))
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(surface))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (grid, degree_u, degree_v, num_ctrlpts_u, num_ctrlpts_v, method = "chord", pin_endpoints = true, smoothing_lambda = 0.0))]
pub(crate) fn approximate_surface(
    py: Python<'_>,
    grid: PyReadonlyArray3<'_, f64>,
    degree_u: usize,
    degree_v: usize,
    num_ctrlpts_u: usize,
    num_ctrlpts_v: usize,
    method: &str,
    pin_endpoints: bool,
    smoothing_lambda: f64,
) -> PyResult<PySurfaceFitResult> {
    let shape = grid.shape();
    let (nu, nv, dim) = (shape[0], shape[1], shape[2]);
    let grid_slice = as_c_slice_3d(&grid, "grid")?;
    let param_method = parse_param_method(method)?;
    let opts = FitOptions {
        param_method,
        pin_endpoints,
        smoothing_lambda,
        ..FitOptions::default()
    };
    let res = py
        .detach(|| {
            core_approximate_surface(
                grid_slice,
                nu,
                nv,
                dim,
                degree_u,
                degree_v,
                num_ctrlpts_u,
                num_ctrlpts_v,
                &opts,
            )
        })
        .map_err(to_py_err)?;
    PySurfaceFitResult::from_core(py, res)
}

/// Fitted surface and read-only float64 params_u and params_v (M,) in input order.
/// Inspect iterations and converged before using the fit. For Euclidean
/// distances d at the returned parameter pairs and point weights w (default 1),
/// max_error is the largest d with w > 0 and rms_error is
/// sqrt(sum(w * d**2) / sum(w)). Both exclude zero-weight points.
#[pyclass(name = "ScatteredSurfaceFitResult", module = "rtgeomdl._core", frozen)]
pub struct PyScatteredSurfaceFitResult {
    surface: Py<PyNurbsSurface>,
    params_u: Py<PyArray1<f64>>,
    params_v: Py<PyArray1<f64>>,
    max_error: f64,
    rms_error: f64,
    iterations: usize,
    converged: bool,
}

impl PyScatteredSurfaceFitResult {
    pub(crate) fn from_core(
        py: Python<'_>,
        res: CoreScatteredSurfaceFitResult,
    ) -> PyResult<Self> {
        let surface = Py::new(py, PyNurbsSurface::from_core(res.surface))?;
        let params_u = freeze_array(PyArray1::from_vec(py, res.params_u))?;
        let params_v = freeze_array(PyArray1::from_vec(py, res.params_v))?;
        Ok(Self {
            surface,
            params_u,
            params_v,
            max_error: res.max_error,
            rms_error: res.rms_error,
            iterations: res.iterations,
            converged: res.converged,
        })
    }
}

#[pymethods]
impl PyScatteredSurfaceFitResult {
    #[getter]
    fn surface<'py>(&self, py: Python<'py>) -> Bound<'py, PyNurbsSurface> {
        self.surface.bind(py).clone()
    }

    #[getter]
    fn params_u<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.params_u.bind(py).clone()
    }

    #[getter]
    fn params_v<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.params_v.bind(py).clone()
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
            "ScatteredSurfaceFitResult(max_error={}, rms_error={}, iterations={}, converged={})",
            self.max_error, self.rms_error, self.iterations, self.converged
        )
    }
}

/// Fit a B-spline surface to C-contiguous float64 points (M,D).
/// Supply both parameter vectors (M,) or neither. Use reparam='none' for
/// fixed UVs. Optional point_weights (M,) must be nonnegative with positive
/// total weight. Negative smoothing is invalid. Check converged on the
/// returned ScatteredSurfaceFitResult before accepting an iterative fit.
#[pyfunction(
    text_signature = "(points, degree_u, degree_v, num_ctrlpts_u, num_ctrlpts_v, init_mode='auto', smoothing_lambda=0.0, reparam='sdm', max_iter=20, tol=1e-10, point_weights=None, params_u=None, params_v=None, initial_surface=None, knots_u=None, knots_v=None)"
)]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    points,
    degree_u,
    degree_v,
    num_ctrlpts_u,
    num_ctrlpts_v,
    init_mode = "auto",
    smoothing_lambda = StrictF64(0.0),
    reparam = "sdm",
    max_iter = StrictUsize(20),
    tol = StrictF64(1e-10),
    point_weights = None,
    params_u = None,
    params_v = None,
    initial_surface = None,
    knots_u = None,
    knots_v = None
))]
pub(crate) fn fit_scattered_surface(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    degree_u: StrictUsize,
    degree_v: StrictUsize,
    num_ctrlpts_u: StrictUsize,
    num_ctrlpts_v: StrictUsize,
    init_mode: &str,
    smoothing_lambda: StrictF64,
    reparam: &str,
    max_iter: StrictUsize,
    tol: StrictF64,
    point_weights: Option<PyReadonlyArray1<'_, f64>>,
    params_u: Option<PyReadonlyArray1<'_, f64>>,
    params_v: Option<PyReadonlyArray1<'_, f64>>,
    initial_surface: Option<&PyNurbsSurface>,
    knots_u: Option<PyReadonlyArray1<'_, f64>>,
    knots_v: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<PyScatteredSurfaceFitResult> {
    let dim = points.shape()[1];
    let pts_slice = as_c_slice_2d(&points, "points")?;
    let init_m = parse_surface_init_mode(init_mode)?;
    let reparam_m = parse_scattered_reparam_mode(reparam)?;
    let weights_slice = opt_c_slice_1d(point_weights.as_ref(), "point_weights")?;
    let pu_slice = opt_c_slice_1d(params_u.as_ref(), "params_u")?;
    let pv_slice = opt_c_slice_1d(params_v.as_ref(), "params_v")?;
    let init_params = match (pu_slice, pv_slice) {
        (Some(u), Some(v)) => Some((u, v)),
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "params_u and params_v must both be provided or both be None",
            ));
        }
    };
    let ku_slice = opt_c_slice_1d(knots_u.as_ref(), "knots_u")?;
    let kv_slice = opt_c_slice_1d(knots_v.as_ref(), "knots_v")?;
    let init_surf = initial_surface.map(|s| s.as_core());
    let opts = ScatteredSurfaceFitOptions {
        init_mode: init_m,
        smoothing_lambda: smoothing_lambda.0,
        reparam: reparam_m,
        max_iter: max_iter.0,
        tol: tol.0,
    };
    let res = py
        .detach(|| {
            core_fit_scattered_surface(
                pts_slice,
                dim,
                degree_u.0,
                degree_v.0,
                num_ctrlpts_u.0,
                num_ctrlpts_v.0,
                Some(&opts),
                weights_slice,
                init_params,
                init_surf,
                ku_slice,
                kv_slice,
            )
        })
        .map_err(to_py_err)?;
    PyScatteredSurfaceFitResult::from_core(py, res)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySurfaceFitResult>()?;
    m.add_class::<PyScatteredSurfaceFitResult>()?;
    m.add_function(wrap_pyfunction!(interpolate_surface, m)?)?;
    m.add_function(wrap_pyfunction!(local_interpolate_surface, m)?)?;
    m.add_function(wrap_pyfunction!(approximate_surface, m)?)?;
    m.add_function(wrap_pyfunction!(fit_scattered_surface, m)?)?;
    Ok(())
}
