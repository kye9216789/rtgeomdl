use crate::convert::{
    as_c_slice_1d, as_c_slice_2d, freeze_array, opt_c_slice_1d, to_py_err, vec_to_pyarray2,
};
use crate::curve_py::PyNurbsCurve;
use numpy::{
    PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rtgeomdl_core::{
    hull_aabb as core_hull_aabb, Aabb as CoreAabb, BatchProjection as CoreBatchProjection,
    NurbsCurve as CoreNurbsCurve, ProjectionOptions as CoreProjectionOptions,
    ProjectionResult as CoreProjectionResult,
};

#[pyclass(name = "Aabb", module = "rtgeomdl._core", frozen)]
pub struct PyAabb {
    inner: CoreAabb,
}

impl PyAabb {
    pub(crate) fn from_core(inner: CoreAabb) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyAabb {
    #[getter]
    fn min<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.min)
    }

    #[getter]
    fn max<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.max)
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn distance_sq_to_point(&self, point: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let pt = as_c_slice_1d(&point, "point")?;
        self.inner.distance_sq_to_point(pt).map_err(to_py_err)
    }

    fn distance_to_point(&self, point: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let pt = as_c_slice_1d(&point, "point")?;
        self.inner.distance_to_point(pt).map_err(to_py_err)
    }

    fn contains_point(&self, point: PyReadonlyArray1<'_, f64>) -> PyResult<bool> {
        let pt = as_c_slice_1d(&point, "point")?;
        self.inner.contains_point(pt).map_err(to_py_err)
    }

    fn intersects(&self, other: &PyAabb) -> PyResult<bool> {
        self.inner.intersects(&other.inner).map_err(to_py_err)
    }

    fn __repr__(&self) -> String {
        format!("Aabb(min={:?}, max={:?})", self.inner.min, self.inner.max)
    }
}

#[pyclass(name = "ProjectionResult", module = "rtgeomdl._core", frozen)]
pub struct PyProjectionResult {
    u: f64,
    point: Py<PyArray1<f64>>,
    distance: f64,
    iterations: usize,
    converged: bool,
}

impl PyProjectionResult {
    pub(crate) fn from_core(py: Python<'_>, res: CoreProjectionResult) -> PyResult<Self> {
        Ok(Self {
            u: res.u,
            point: freeze_array(PyArray1::from_vec(py, res.point))?,
            distance: res.distance,
            iterations: res.iterations,
            converged: res.converged,
        })
    }
}

#[pymethods]
impl PyProjectionResult {
    #[getter]
    fn u(&self) -> f64 {
        self.u
    }

    #[getter]
    fn point<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.point.bind(py).clone()
    }

    #[getter]
    fn distance(&self) -> f64 {
        self.distance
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
            "ProjectionResult(u={}, distance={}, iterations={}, converged={})",
            self.u, self.distance, self.iterations, self.converged
        )
    }
}

#[pyclass(name = "BatchProjection", module = "rtgeomdl._core", frozen)]
pub struct PyBatchProjection {
    params: Py<PyArray1<f64>>,
    points: Py<PyArray2<f64>>,
    distances: Py<PyArray1<f64>>,
    iterations: Py<PyArray1<usize>>,
    converged: Py<PyArray1<bool>>,
}

impl PyBatchProjection {
    pub(crate) fn from_core(
        py: Python<'_>,
        batch: CoreBatchProjection,
        n_targets: usize,
        dim: usize,
    ) -> PyResult<Self> {
        let points_arr = vec_to_pyarray2(py, n_targets, dim, batch.points)?;
        Ok(Self {
            params: freeze_array(PyArray1::from_vec(py, batch.params))?,
            points: freeze_array(points_arr)?,
            distances: freeze_array(PyArray1::from_vec(py, batch.distances))?,
            iterations: freeze_array(PyArray1::from_vec(py, batch.iterations))?,
            converged: freeze_array(PyArray1::from_vec(py, batch.converged))?,
        })
    }
}

#[pymethods]
impl PyBatchProjection {
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.params.bind(py).clone()
    }

    #[getter]
    fn points<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.points.bind(py).clone()
    }

    #[getter]
    fn distances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.distances.bind(py).clone()
    }

    #[getter]
    fn iterations<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<usize>> {
        self.iterations.bind(py).clone()
    }

    #[getter]
    fn converged<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        self.converged.bind(py).clone()
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        self.params.bind(py).len()
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        format!("BatchProjection(len={})", self.params.bind(py).len())
    }
}

pub(crate) fn aabb_bounds_scale(lo: &[f64], hi: &[f64]) -> f64 {
    let mut half_max = 0.0_f64;
    for (&a, &b) in lo.iter().zip(hi.iter()) {
        if !a.is_finite() || !b.is_finite() {
            return 0.0;
        }
        let h = (0.5 * b - 0.5 * a).abs();
        if h > half_max {
            half_max = h;
        }
    }
    if half_max > 0.0 && half_max.is_finite() {
        let mut ssq = 0.0_f64;
        for (&a, &b) in lo.iter().zip(hi.iter()) {
            let r = (0.5 * b - 0.5 * a) / half_max;
            ssq += r * r;
        }
        let half_diag = half_max * ssq.sqrt();
        let full = 2.0 * half_diag;
        if full.is_finite() {
            full
        } else {
            half_diag
        }
    } else {
        lo.iter()
            .chain(hi.iter())
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max)
    }
}

pub(crate) fn aabb_geom_scale(aabb: &CoreAabb) -> f64 {
    aabb_bounds_scale(&aabb.min, &aabb.max)
}

pub(crate) fn default_relative_tol(scale: f64, rel: f64) -> f64 {
    if scale > 0.0 && scale.is_finite() {
        let t = rel * scale;
        if t > 0.0 {
            t
        } else {
            (scale * 1e-3).max(f64::from_bits(1))
        }
    } else {
        rel
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn project_point(
    py: Python<'_>,
    curve: &CoreNurbsCurve,
    target: PyReadonlyArray1<'_, f64>,
    init_u: Option<f64>,
    point_tol: Option<f64>,
    cosine_tol: f64,
    max_iter: usize,
    samples_per_span: usize,
    top_k: usize,
    periodic: Option<bool>,
) -> PyResult<PyProjectionResult> {
    let pt_slice = as_c_slice_1d(&target, "target")?;
    let resolved_point_tol =
        point_tol.unwrap_or_else(|| default_relative_tol(aabb_geom_scale(&curve.hull_aabb()), 1e-12));
    let opts = CoreProjectionOptions {
        point_tol: resolved_point_tol,
        cosine_tol,
        max_iter,
        samples_per_span,
        top_k,
        periodic,
    };
    let res = py
        .detach(|| curve.project_point(pt_slice, init_u, Some(opts)))
        .map_err(to_py_err)?;
    PyProjectionResult::from_core(py, res)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn project_points_batch(
    py: Python<'_>,
    curve: &CoreNurbsCurve,
    targets: PyReadonlyArray2<'_, f64>,
    init_u: Option<PyReadonlyArray1<'_, f64>>,
    point_tol: Option<f64>,
    cosine_tol: f64,
    max_iter: usize,
    samples_per_span: usize,
    top_k: usize,
    periodic: Option<bool>,
) -> PyResult<PyBatchProjection> {
    let shape = targets.shape();
    let n_targets = shape[0];
    let dim = curve.dim();
    if shape[1] != dim {
        return Err(PyValueError::new_err(format!(
            "targets must have shape (N, {dim}), got ({}, {})",
            shape[0], shape[1]
        )));
    }
    let target_slice = as_c_slice_2d(&targets, "targets")?;
    let init_slice = opt_c_slice_1d(init_u.as_ref(), "init_u")?;
    let resolved_point_tol =
        point_tol.unwrap_or_else(|| default_relative_tol(aabb_geom_scale(&curve.hull_aabb()), 1e-12));
    let opts = CoreProjectionOptions {
        point_tol: resolved_point_tol,
        cosine_tol,
        max_iter,
        samples_per_span,
        top_k,
        periodic,
    };
    let batch = py
        .detach(|| curve.project_points_batch(target_slice, init_slice, Some(opts)))
        .map_err(to_py_err)?;
    PyBatchProjection::from_core(py, batch, n_targets, dim)
}

#[pyfunction]
pub(crate) fn hull_aabb(curve: &PyNurbsCurve) -> PyAabb {
    PyAabb::from_core(core_hull_aabb(curve.as_core()))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAabb>()?;
    m.add_class::<PyProjectionResult>()?;
    m.add_class::<PyBatchProjection>()?;
    m.add_function(wrap_pyfunction!(hull_aabb, m)?)?;
    Ok(())
}
