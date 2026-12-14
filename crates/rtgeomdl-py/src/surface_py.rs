use crate::convert::{
    as_c_slice_1d, as_c_slice_2d, as_c_slice_3d, freeze_array, parse_side, to_py_err,
    vec_to_pyarray2, vec_to_pyarray3,
};
use crate::query_py::PyAabb;
use numpy::ndarray::Array4;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rtgeomdl_core::{
    BatchSurfaceProjection as CoreBatchSurfaceProjection, NurbsSurface as CoreNurbsSurface,
    SurfaceCurvature as CoreSurfaceCurvature,
    SurfaceProjectionOptions as CoreSurfaceProjectionOptions,
    SurfaceProjectionResult as CoreSurfaceProjectionResult,
    SurfaceTangentInversion as CoreSurfaceTangentInversion,
};

#[pyclass(name = "SurfaceCurvature", module = "rtgeomdl._core", frozen)]
pub struct PySurfaceCurvature {
    inner: CoreSurfaceCurvature,
}

#[pymethods]
impl PySurfaceCurvature {
    #[getter]
    fn gaussian(&self) -> f64 {
        self.inner.gaussian
    }

    #[getter]
    fn mean(&self) -> f64 {
        self.inner.mean
    }

    #[getter]
    fn principal_min(&self) -> f64 {
        self.inner.principal_min
    }

    #[getter]
    fn principal_max(&self) -> f64 {
        self.inner.principal_max
    }

    #[getter]
    fn normal<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.normal)
    }

    #[getter]
    fn degenerate(&self) -> bool {
        self.inner.degenerate
    }

    fn __repr__(&self) -> String {
        format!(
            "SurfaceCurvature(gaussian={}, mean={}, principal_min={}, principal_max={}, degenerate={})",
            self.inner.gaussian,
            self.inner.mean,
            self.inner.principal_min,
            self.inner.principal_max,
            self.inner.degenerate
        )
    }
}

#[pyclass(name = "SurfaceTangentInversion", module = "rtgeomdl._core", frozen)]
pub struct PySurfaceTangentInversion {
    inner: CoreSurfaceTangentInversion,
}

#[pymethods]
impl PySurfaceTangentInversion {
    #[getter]
    fn du(&self) -> f64 {
        self.inner.du
    }

    #[getter]
    fn dv(&self) -> f64 {
        self.inner.dv
    }

    #[getter]
    fn normal_residual(&self) -> f64 {
        self.inner.normal_residual
    }

    fn __repr__(&self) -> String {
        format!(
            "SurfaceTangentInversion(du={}, dv={}, normal_residual={})",
            self.inner.du, self.inner.dv, self.inner.normal_residual
        )
    }
}

#[pyclass(name = "SurfaceProjectionResult", module = "rtgeomdl._core", frozen)]
pub struct PySurfaceProjectionResult {
    u: f64,
    v: f64,
    point: Py<PyArray1<f64>>,
    distance: f64,
    iterations: usize,
    converged: bool,
}

impl PySurfaceProjectionResult {
    fn from_core(py: Python<'_>, res: CoreSurfaceProjectionResult) -> PyResult<Self> {
        Ok(Self {
            u: res.u,
            v: res.v,
            point: freeze_array(PyArray1::from_vec(py, res.point))?,
            distance: res.distance,
            iterations: res.iterations,
            converged: res.converged,
        })
    }
}

#[pymethods]
impl PySurfaceProjectionResult {
    #[getter]
    fn u(&self) -> f64 {
        self.u
    }

    #[getter]
    fn v(&self) -> f64 {
        self.v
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
            "SurfaceProjectionResult(u={}, v={}, distance={}, iterations={}, converged={})",
            self.u, self.v, self.distance, self.iterations, self.converged
        )
    }
}

#[pyclass(name = "BatchSurfaceProjection", module = "rtgeomdl._core", frozen)]
pub struct PyBatchSurfaceProjection {
    params_u: Py<PyArray1<f64>>,
    params_v: Py<PyArray1<f64>>,
    points: Py<PyArray2<f64>>,
    distances: Py<PyArray1<f64>>,
    iterations: Py<PyArray1<usize>>,
    converged: Py<PyArray1<bool>>,
}

impl PyBatchSurfaceProjection {
    fn from_core(
        py: Python<'_>,
        batch: CoreBatchSurfaceProjection,
        n_targets: usize,
    ) -> PyResult<Self> {
        let points_arr = vec_to_pyarray2(py, n_targets, batch.dim, batch.points)?;
        Ok(Self {
            params_u: freeze_array(PyArray1::from_vec(py, batch.params_u))?,
            params_v: freeze_array(PyArray1::from_vec(py, batch.params_v))?,
            points: freeze_array(points_arr)?,
            distances: freeze_array(PyArray1::from_vec(py, batch.distances))?,
            iterations: freeze_array(PyArray1::from_vec(py, batch.iterations))?,
            converged: freeze_array(PyArray1::from_vec(py, batch.converged))?,
        })
    }
}

#[pymethods]
impl PyBatchSurfaceProjection {
    #[getter]
    fn params_u<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.params_u.bind(py).clone()
    }

    #[getter]
    fn params_v<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.params_v.bind(py).clone()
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
        self.params_u.bind(py).len()
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        format!(
            "BatchSurfaceProjection(len={})",
            self.params_u.bind(py).len()
        )
    }
}

#[pyclass(name = "NurbsSurface", module = "rtgeomdl._core", frozen)]
pub struct PyNurbsSurface {
    inner: CoreNurbsSurface,
}

#[pymethods]
impl PyNurbsSurface {
    #[new]
    #[pyo3(signature = (degree_u, degree_v, ctrlpts, knots_u, knots_v, weights = None))]
    fn new(
        degree_u: usize,
        degree_v: usize,
        ctrlpts: PyReadonlyArray3<'_, f64>,
        knots_u: PyReadonlyArray1<'_, f64>,
        knots_v: PyReadonlyArray1<'_, f64>,
        weights: Option<PyReadonlyArray2<'_, f64>>,
    ) -> PyResult<Self> {
        let shape = ctrlpts.shape();
        let (nu, nv, dim) = (shape[0], shape[1], shape[2]);
        let ctrlpts_slice = as_c_slice_3d(&ctrlpts, "ctrlpts")?;
        let knots_u_slice = as_c_slice_1d(&knots_u, "knots_u")?;
        let knots_v_slice = as_c_slice_1d(&knots_v, "knots_v")?;
        let weights_vec = match weights.as_ref() {
            Some(w) => {
                let w_shape = w.shape();
                if w_shape[0] != nu || w_shape[1] != nv {
                    return Err(PyValueError::new_err(format!(
                        "weights must have shape ({nu}, {nv}), got ({}, {})",
                        w_shape[0], w_shape[1]
                    )));
                }
                Some(as_c_slice_2d(w, "weights")?.to_vec())
            }
            None => None,
        };

        let inner = CoreNurbsSurface::new(
            degree_u,
            degree_v,
            nu,
            nv,
            dim,
            ctrlpts_slice.to_vec(),
            knots_u_slice.to_vec(),
            knots_v_slice.to_vec(),
            weights_vec,
        )
        .map_err(to_py_err)?;

        Ok(Self { inner })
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
    fn dim(&self) -> usize {
        self.inner.dim()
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
    fn is_rational(&self) -> bool {
        self.inner.is_rational()
    }

    #[getter]
    fn is_clamped_u(&self) -> bool {
        self.inner.is_clamped_u()
    }

    #[getter]
    fn is_clamped_v(&self) -> bool {
        self.inner.is_clamped_v()
    }

    #[getter]
    fn domain_u(&self) -> (f64, f64) {
        self.inner.domain_u()
    }

    #[getter]
    fn domain_v(&self) -> (f64, f64) {
        self.inner.domain_v()
    }

    #[getter]
    fn ctrlpts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        vec_to_pyarray3(
            py,
            (
                self.inner.num_ctrlpts_u(),
                self.inner.num_ctrlpts_v(),
                self.inner.dim(),
            ),
            self.inner.ctrlpts().to_vec(),
        )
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
    fn weights<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        self.inner
            .weights()
            .map(|w| {
                vec_to_pyarray2(
                    py,
                    self.inner.num_ctrlpts_u(),
                    self.inner.num_ctrlpts_v(),
                    w.to_vec(),
                )
            })
            .transpose()
    }

    fn eval<'py>(&self, py: Python<'py>, u: f64, v: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let pt = self.inner.eval(u, v).map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, pt))
    }

    fn eval_batch<'py>(
        &self,
        py: Python<'py>,
        us: PyReadonlyArray1<'py, f64>,
        vs: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let u_slice = as_c_slice_1d(&us, "us")?;
        let v_slice = as_c_slice_1d(&vs, "vs")?;
        let n_samples = u_slice.len();
        let flat = py
            .detach(|| self.inner.eval_batch(u_slice, v_slice))
            .map_err(to_py_err)?;
        vec_to_pyarray2(py, n_samples, self.inner.dim(), flat)
    }

    fn eval_grid<'py>(
        &self,
        py: Python<'py>,
        us: PyReadonlyArray1<'py, f64>,
        vs: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let u_slice = as_c_slice_1d(&us, "us")?;
        let v_slice = as_c_slice_1d(&vs, "vs")?;
        let nu = u_slice.len();
        let nv = v_slice.len();
        let flat = py
            .detach(|| self.inner.eval_grid(u_slice, v_slice))
            .map_err(to_py_err)?;
        vec_to_pyarray3(py, (nu, nv, self.inner.dim()), flat)
    }

    #[pyo3(signature = (u, v, order, side_u = "right", side_v = "right"))]
    fn eval_ders<'py>(
        &self,
        py: Python<'py>,
        u: f64,
        v: f64,
        order: usize,
        side_u: &str,
        side_v: &str,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let su = parse_side(side_u)?;
        let sv = parse_side(side_v)?;
        let flat = self
            .inner
            .eval_ders_side(u, v, order, su, sv)
            .map_err(to_py_err)?;
        vec_to_pyarray3(py, (order + 1, order + 1, self.inner.dim()), flat)
    }

    fn eval_ders_batch<'py>(
        &self,
        py: Python<'py>,
        us: PyReadonlyArray1<'py, f64>,
        vs: PyReadonlyArray1<'py, f64>,
        order: usize,
    ) -> PyResult<Bound<'py, PyArray4<f64>>> {
        let u_slice = as_c_slice_1d(&us, "us")?;
        let v_slice = as_c_slice_1d(&vs, "vs")?;
        let n_samples = u_slice.len();
        let flat = py
            .detach(|| self.inner.eval_ders_batch(u_slice, v_slice, order))
            .map_err(to_py_err)?;
        let arr = Array4::from_shape_vec((n_samples, order + 1, order + 1, self.inner.dim()), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    #[pyo3(signature = (u, v, order, side_u = "right", side_v = "right"))]
    fn eval_ders_via_cpts<'py>(
        &self,
        py: Python<'py>,
        u: f64,
        v: f64,
        order: usize,
        side_u: &str,
        side_v: &str,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let su = parse_side(side_u)?;
        let sv = parse_side(side_v)?;
        let flat = self
            .inner
            .eval_ders_via_cpts_side(u, v, order, su, sv)
            .map_err(to_py_err)?;
        vec_to_pyarray3(py, (order + 1, order + 1, self.inner.dim()), flat)
    }

    #[pyo3(signature = (u, v, side_u = "right", side_v = "right"))]
    fn normal<'py>(
        &self,
        py: Python<'py>,
        u: f64,
        v: f64,
        side_u: &str,
        side_v: &str,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let su = parse_side(side_u)?;
        let sv = parse_side(side_v)?;
        let n = self.inner.normal_side(u, v, su, sv).map_err(to_py_err)?;
        Ok(PyArray1::from_slice(py, &n))
    }

    fn normal_batch<'py>(
        &self,
        py: Python<'py>,
        us: PyReadonlyArray1<'py, f64>,
        vs: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let u_slice = as_c_slice_1d(&us, "us")?;
        let v_slice = as_c_slice_1d(&vs, "vs")?;
        let n_samples = u_slice.len();
        let flat = py
            .detach(|| self.inner.normal_batch(u_slice, v_slice))
            .map_err(to_py_err)?;
        vec_to_pyarray2(py, n_samples, 3, flat)
    }

    fn curvature(&self, u: f64, v: f64) -> PyResult<PySurfaceCurvature> {
        let inner = self.inner.curvature(u, v).map_err(to_py_err)?;
        Ok(PySurfaceCurvature { inner })
    }

    fn invert_tangent(
        &self,
        u: f64,
        v: f64,
        tangent: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<PySurfaceTangentInversion> {
        let t_slice = as_c_slice_1d(&tangent, "tangent")?;
        let inner = self.inner.invert_tangent(u, v, t_slice).map_err(to_py_err)?;
        Ok(PySurfaceTangentInversion { inner })
    }

    fn hull_aabb(&self) -> PyResult<PyAabb> {
        let aabb = self.inner.hull_aabb().map_err(to_py_err)?;
        Ok(PyAabb::from_core(aabb))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (target, init_uv = None, point_tol = 1e-12, cosine_tol = 1e-12, max_iter = 64, samples_per_span_u = 0, samples_per_span_v = 0, top_k = 4))]
    fn project_point(
        &self,
        py: Python<'_>,
        target: PyReadonlyArray1<'_, f64>,
        init_uv: Option<(f64, f64)>,
        point_tol: f64,
        cosine_tol: f64,
        max_iter: usize,
        samples_per_span_u: usize,
        samples_per_span_v: usize,
        top_k: usize,
    ) -> PyResult<PySurfaceProjectionResult> {
        let target_slice = as_c_slice_1d(&target, "target")?;
        let opts = CoreSurfaceProjectionOptions {
            init_uv,
            point_tol,
            cosine_tol,
            max_iter,
            samples_per_span_u,
            samples_per_span_v,
            top_k,
        };
        let res = py
            .detach(|| self.inner.project_point(target_slice, Some(opts)))
            .map_err(to_py_err)?;
        PySurfaceProjectionResult::from_core(py, res)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (targets, point_tol = 1e-12, cosine_tol = 1e-12, max_iter = 64, samples_per_span_u = 0, samples_per_span_v = 0, top_k = 4))]
    fn project_points_batch(
        &self,
        py: Python<'_>,
        targets: PyReadonlyArray2<'_, f64>,
        point_tol: f64,
        cosine_tol: f64,
        max_iter: usize,
        samples_per_span_u: usize,
        samples_per_span_v: usize,
        top_k: usize,
    ) -> PyResult<PyBatchSurfaceProjection> {
        let shape = targets.shape();
        let n_targets = shape[0];
        let dim = self.inner.dim();
        if shape[1] != dim {
            return Err(PyValueError::new_err(format!(
                "targets must have shape (N, {dim}), got ({}, {})",
                shape[0], shape[1]
            )));
        }
        let targets_slice = as_c_slice_2d(&targets, "targets")?;
        let opts = CoreSurfaceProjectionOptions {
            init_uv: None,
            point_tol,
            cosine_tol,
            max_iter,
            samples_per_span_u,
            samples_per_span_v,
            top_k,
        };
        let batch = py
            .detach(|| self.inner.project_points_batch(targets_slice, Some(opts)))
            .map_err(to_py_err)?;
        PyBatchSurfaceProjection::from_core(py, batch, n_targets)
    }

    fn __repr__(&self) -> String {
        let (u0, u1) = self.inner.domain_u();
        let (v0, v1) = self.inner.domain_v();
        format!(
            "NurbsSurface(degree_u={}, degree_v={}, dim={}, shape=({}, {}), rational={}, domain_u=({u0}, {u1}), domain_v=({v0}, {v1}))",
            self.inner.degree_u(),
            self.inner.degree_v(),
            self.inner.dim(),
            self.inner.num_ctrlpts_u(),
            self.inner.num_ctrlpts_v(),
            self.inner.is_rational(),
        )
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySurfaceCurvature>()?;
    m.add_class::<PySurfaceTangentInversion>()?;
    m.add_class::<PySurfaceProjectionResult>()?;
    m.add_class::<PyBatchSurfaceProjection>()?;
    m.add_class::<PyNurbsSurface>()?;
    Ok(())
}
