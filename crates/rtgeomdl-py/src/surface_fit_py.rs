use crate::convert::{as_c_slice_3d, parse_param_method, parse_tangent_method, to_py_err};
use crate::surface_py::PyNurbsSurface;
use numpy::{PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rtgeomdl_core::{
    approximate_surface as core_approximate_surface,
    interpolate_surface as core_interpolate_surface,
    local_interpolate_surface as core_local_interpolate_surface, FitOptions,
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

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySurfaceFitResult>()?;
    m.add_function(wrap_pyfunction!(interpolate_surface, m)?)?;
    m.add_function(wrap_pyfunction!(local_interpolate_surface, m)?)?;
    m.add_function(wrap_pyfunction!(approximate_surface, m)?)?;
    Ok(())
}
