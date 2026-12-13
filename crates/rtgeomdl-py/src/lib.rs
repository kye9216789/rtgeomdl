mod basis_py;
mod fitting_py;
mod rational_py;

use basis_py::{as_c_slice_1d, as_c_slice_2d, parse_side, to_py_err};
use numpy::ndarray::{Array2, Array3};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rtgeomdl_core::{
    hull_aabb as core_hull_aabb, make_compatible as core_make_compatible, Aabb as CoreAabb,
    NurbsCurve as CoreNurbsCurve, ProjectionOptions as CoreProjectionOptions,
};

type ResampledArc<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);

#[pyclass(name = "Aabb", module = "rtgeomdl._core", frozen)]
pub struct PyAabb {
    inner: CoreAabb,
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
}

#[pyclass(name = "NurbsCurve", module = "rtgeomdl._core", frozen)]
pub struct PyNurbsCurve {
    inner: CoreNurbsCurve,
}

impl PyNurbsCurve {
    pub(crate) fn from_core(inner: CoreNurbsCurve) -> Self {
        Self { inner }
    }

    pub(crate) fn as_core(&self) -> &CoreNurbsCurve {
        &self.inner
    }
}

#[pymethods]
impl PyNurbsCurve {
    #[new]
    #[pyo3(signature = (degree, ctrlpts, knots, weights = None))]
    fn new(
        degree: usize,
        ctrlpts: PyReadonlyArray2<'_, f64>,
        knots: PyReadonlyArray1<'_, f64>,
        weights: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<Self> {
        let shape = ctrlpts.shape();
        let dim = shape[1];
        let ctrlpts_slice = as_c_slice_2d(&ctrlpts, "ctrlpts")?;
        let knots_slice = as_c_slice_1d(&knots, "knots")?;
        let weights_vec = match weights {
            Some(ref w) => Some(as_c_slice_1d(w, "weights")?.to_vec()),
            None => None,
        };

        let inner = CoreNurbsCurve::new(
            degree,
            dim,
            ctrlpts_slice.to_vec(),
            knots_slice.to_vec(),
            weights_vec,
        )
        .map_err(to_py_err)?;

        Ok(Self { inner })
    }

    #[getter]
    fn degree(&self) -> usize {
        self.inner.degree()
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[getter]
    fn num_ctrlpts(&self) -> usize {
        self.inner.num_ctrlpts()
    }

    #[getter]
    fn is_rational(&self) -> bool {
        self.inner.is_rational()
    }

    #[getter]
    fn is_clamped(&self) -> bool {
        self.inner.is_clamped()
    }

    #[getter]
    fn domain(&self) -> (f64, f64) {
        self.inner.domain()
    }

    #[getter]
    fn ctrlpts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = Array2::from_shape_vec(
            (self.inner.num_ctrlpts(), self.inner.dim()),
            self.inner.ctrlpts().to_vec(),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    #[getter]
    fn knots<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.knots())
    }

    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner.weights().map(|w| PyArray1::from_slice(py, w))
    }

    fn eval<'py>(&self, py: Python<'py>, u: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let pt = self.inner.eval(u).map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, pt))
    }

    fn eval_batch<'py>(
        &self,
        py: Python<'py>,
        u: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let u_slice = as_c_slice_1d(&u, "u")?;
        let n_samples = u_slice.len();
        let flat = py
            .detach(|| self.inner.eval_batch(u_slice))
            .map_err(to_py_err)?;
        let arr = Array2::from_shape_vec((n_samples, self.inner.dim()), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    #[pyo3(signature = (u, order, side = "right"))]
    fn eval_ders<'py>(
        &self,
        py: Python<'py>,
        u: f64,
        order: usize,
        side: &str,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let s = parse_side(side)?;
        let flat = self.inner.eval_ders_side(u, order, s).map_err(to_py_err)?;
        let arr = Array2::from_shape_vec((order + 1, self.inner.dim()), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    fn eval_ders_batch<'py>(
        &self,
        py: Python<'py>,
        u: PyReadonlyArray1<'py, f64>,
        order: usize,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let u_slice = as_c_slice_1d(&u, "u")?;
        let n_samples = u_slice.len();
        let flat = py
            .detach(|| self.inner.eval_ders_batch(u_slice, order))
            .map_err(to_py_err)?;
        let arr = Array3::from_shape_vec((n_samples, order + 1, self.inner.dim()), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    #[pyo3(signature = (u, order, side = "right"))]
    fn eval_ders_via_cpts<'py>(
        &self,
        py: Python<'py>,
        u: f64,
        order: usize,
        side: &str,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let s = parse_side(side)?;
        let flat = self
            .inner
            .eval_ders_via_cpts_side(u, order, s)
            .map_err(to_py_err)?;
        let arr = Array2::from_shape_vec((order + 1, self.inner.dim()), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    #[pyo3(signature = (order, r1 = None, r2 = None))]
    fn deriv_ctrlpts<'py>(
        &self,
        py: Python<'py>,
        order: usize,
        r1: Option<usize>,
        r2: Option<usize>,
    ) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
        let lo = r1.unwrap_or(0);
        let hi = r2.unwrap_or(self.inner.num_ctrlpts() - 1);
        let ncomp = self.inner.dim() + usize::from(self.inner.is_rational());
        let rows = self.inner.deriv_ctrlpts(order, lo, hi).map_err(to_py_err)?;
        rows.into_iter()
            .map(|flat| {
                let count = flat.len() / ncomp;
                let arr = Array2::from_shape_vec((count, ncomp), flat)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                Ok(arr.into_pyarray(py))
            })
            .collect()
    }

    fn derivative_curve(&self, order: usize) -> PyResult<Self> {
        let inner = self.inner.derivative_curve(order).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (u, side = "right"))]
    fn tangent<'py>(
        &self,
        py: Python<'py>,
        u: f64,
        side: &str,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let s = parse_side(side)?;
        let t = self.inner.tangent_side(u, s).map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, t))
    }

    #[pyo3(signature = (u, side = "right"))]
    fn tangent_batch<'py>(
        &self,
        py: Python<'py>,
        u: PyReadonlyArray1<'py, f64>,
        side: &str,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let s = parse_side(side)?;
        let params = as_c_slice_1d(&u, "u")?;
        let n = params.len();
        let dim = self.inner.dim();
        let flat = py
            .detach(|| self.inner.tangent_batch_side(params, s))
            .map_err(to_py_err)?;
        let arr = Array2::from_shape_vec((n, dim), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    #[pyo3(signature = (u, side = "right"))]
    fn curvature(&self, u: f64, side: &str) -> PyResult<f64> {
        let s = parse_side(side)?;
        self.inner.curvature_side(u, s).map_err(to_py_err)
    }

    #[pyo3(signature = (u, side = "right"))]
    fn curvature_batch<'py>(
        &self,
        py: Python<'py>,
        u: PyReadonlyArray1<'py, f64>,
        side: &str,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let s = parse_side(side)?;
        let params = as_c_slice_1d(&u, "u")?;
        let values = py
            .detach(|| self.inner.curvature_batch_side(params, s))
            .map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, values))
    }

    #[pyo3(signature = (u, side = "right"))]
    fn signed_curvature_2d(&self, u: f64, side: &str) -> PyResult<f64> {
        let s = parse_side(side)?;
        self.inner.signed_curvature_2d_side(u, s).map_err(to_py_err)
    }

    #[pyo3(signature = (u, side = "right"))]
    fn signed_curvature_2d_batch<'py>(
        &self,
        py: Python<'py>,
        u: PyReadonlyArray1<'py, f64>,
        side: &str,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let s = parse_side(side)?;
        let params = as_c_slice_1d(&u, "u")?;
        let values = py
            .detach(|| self.inner.signed_curvature_2d_batch_side(params, s))
            .map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, values))
    }

    #[pyo3(signature = (u0 = None, u1 = None, tol = 1e-10))]
    fn arc_length(&self, u0: Option<f64>, u1: Option<f64>, tol: f64) -> PyResult<f64> {
        let (d0, d1) = self.inner.domain();
        let a = u0.unwrap_or(d0);
        let b = u1.unwrap_or(d1);
        self.inner.arc_length(a, b, tol).map_err(to_py_err)
    }

    #[pyo3(signature = (target_length, tol = 1e-10))]
    fn param_at_length(&self, target_length: f64, tol: f64) -> PyResult<f64> {
        self.inner
            .param_at_length(target_length, tol)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (num_samples, tol = 1e-10))]
    fn arc_length_params<'py>(
        &self,
        py: Python<'py>,
        num_samples: usize,
        tol: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let params = py
            .detach(|| self.inner.arc_length_params(num_samples, tol))
            .map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, params))
    }

    #[pyo3(signature = (num_samples, tol = 1e-10))]
    fn resample_arc_length<'py>(
        &self,
        py: Python<'py>,
        num_samples: usize,
        tol: f64,
    ) -> PyResult<ResampledArc<'py>> {
        let dim = self.inner.dim();
        let (params, flat_points) = py
            .detach(|| self.inner.resample_arc_length(num_samples, tol))
            .map_err(to_py_err)?;
        let points = Array2::from_shape_vec((params.len(), dim), flat_points)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((PyArray1::from_vec(py, params), points.into_pyarray(py)))
    }

    #[pyo3(signature = (tol = 1e-12))]
    fn is_periodic(&self, tol: f64) -> bool {
        self.inner.is_periodic(tol)
    }

    #[pyo3(signature = (u, times = 1))]
    fn insert_knot(&self, u: f64, times: usize) -> PyResult<Self> {
        let inner = self.inner.insert_knot(u, times).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn eval_corner_cut<'py>(&self, py: Python<'py>, u: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let pt = self.inner.eval_corner_cut(u).map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, pt))
    }

    fn refine_knots(&self, new_knots: PyReadonlyArray1<'_, f64>) -> PyResult<Self> {
        let knots_slice = as_c_slice_1d(&new_knots, "new_knots")?;
        let inner = self.inner.refine_knots(knots_slice).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn split(&self, u: f64) -> PyResult<(Self, Self)> {
        let (left, right) = self.inner.split(u).map_err(to_py_err)?;
        Ok((Self { inner: left }, Self { inner: right }))
    }

    fn decompose_bezier(&self) -> PyResult<Vec<Self>> {
        let segs = self.inner.decompose_bezier().map_err(to_py_err)?;
        Ok(segs.into_iter().map(|inner| Self { inner }).collect())
    }

    #[pyo3(signature = (u, num = 1, tol = 1e-10))]
    fn remove_knot(&self, u: f64, num: usize, tol: f64) -> PyResult<(Self, usize)> {
        let (inner, removed) = self.inner.remove_knot(u, num, tol).map_err(to_py_err)?;
        Ok((Self { inner }, removed))
    }

    #[pyo3(signature = (times = 1))]
    fn elevate_degree(&self, times: usize) -> PyResult<Self> {
        let inner = self.inner.elevate_degree(times).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (tol = 1e-10))]
    fn degree_reduce(&self, tol: f64) -> PyResult<(Self, f64)> {
        let (inner, err) = self.inner.degree_reduce(tol).map_err(to_py_err)?;
        Ok((Self { inner }, err))
    }

    fn clamp(&self) -> PyResult<Self> {
        let inner = self.inner.clamp().map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn unclamp(&self) -> PyResult<Self> {
        let inner = self.inner.unclamp().map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn reverse(&self) -> PyResult<Self> {
        let inner = self.inner.reverse().map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn transform_affine(
        &self,
        matrix: PyReadonlyArray2<'_, f64>,
        translation: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Self> {
        let shape = matrix.shape();
        let dim = self.inner.dim();
        if shape[0] != dim || shape[1] != dim {
            return Err(PyValueError::new_err(format!(
                "affine matrix must have shape ({dim}, {dim}), got ({}, {})",
                shape[0], shape[1]
            )));
        }
        let mat_slice = as_c_slice_2d(&matrix, "matrix")?;
        let trans_slice = as_c_slice_1d(&translation, "translation")?;
        let inner = self
            .inner
            .transform_affine(mat_slice, trans_slice)
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn transform_projective(&self, matrix: PyReadonlyArray2<'_, f64>) -> PyResult<Self> {
        let shape = matrix.shape();
        let hdim = self.inner.dim() + 1;
        if shape[0] != hdim || shape[1] != hdim {
            return Err(PyValueError::new_err(format!(
                "projective matrix must have shape ({hdim}, {hdim}), got ({}, {})",
                shape[0], shape[1]
            )));
        }
        let mat_slice = as_c_slice_2d(&matrix, "matrix")?;
        let inner = self
            .inner
            .transform_projective(mat_slice)
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (s_min = 0.0, s_max = 1.0))]
    fn reparameterize_linear(&self, s_min: f64, s_max: f64) -> PyResult<Self> {
        let inner = self
            .inner
            .reparameterize_linear(s_min, s_max)
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn reparameterize_mobius(
        &self,
        alpha: f64,
        beta: f64,
        gamma: f64,
        delta: f64,
    ) -> PyResult<Self> {
        let inner = self
            .inner
            .reparameterize_mobius(alpha, beta, gamma, delta)
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn hull_aabb(&self) -> PyAabb {
        PyAabb {
            inner: self.inner.hull_aabb(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (target, init_u = None, point_tol = 1e-12, cosine_tol = 1e-12, max_iter = 64, samples_per_span = 0, top_k = 4, periodic = None))]
    fn project_point(
        &self,
        py: Python<'_>,
        target: PyReadonlyArray1<'_, f64>,
        init_u: Option<f64>,
        point_tol: f64,
        cosine_tol: f64,
        max_iter: usize,
        samples_per_span: usize,
        top_k: usize,
        periodic: Option<bool>,
    ) -> PyResult<PyProjectionResult> {
        let pt_slice = as_c_slice_1d(&target, "target")?;
        let opts = CoreProjectionOptions {
            point_tol,
            cosine_tol,
            max_iter,
            samples_per_span,
            top_k,
            periodic,
        };
        let res = py
            .detach(|| self.inner.project_point(pt_slice, init_u, Some(opts)))
            .map_err(to_py_err)?;
        Ok(PyProjectionResult {
            u: res.u,
            point: PyArray1::from_vec(py, res.point).unbind(),
            distance: res.distance,
            iterations: res.iterations,
            converged: res.converged,
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (targets, init_u = None, point_tol = 1e-12, cosine_tol = 1e-12, max_iter = 64, samples_per_span = 0, top_k = 4, periodic = None))]
    fn project_points_batch(
        &self,
        py: Python<'_>,
        targets: PyReadonlyArray2<'_, f64>,
        init_u: Option<PyReadonlyArray1<'_, f64>>,
        point_tol: f64,
        cosine_tol: f64,
        max_iter: usize,
        samples_per_span: usize,
        top_k: usize,
        periodic: Option<bool>,
    ) -> PyResult<PyBatchProjection> {
        let shape = targets.shape();
        let n_targets = shape[0];
        let dim = self.inner.dim();
        if shape[1] != dim {
            return Err(PyValueError::new_err(format!(
                "targets must have shape (N, {dim}), got ({}, {})",
                shape[0], shape[1]
            )));
        }
        let target_slice = as_c_slice_2d(&targets, "targets")?;
        let init_slice = match init_u {
            Some(ref arr) => Some(as_c_slice_1d(arr, "init_u")?),
            None => None,
        };
        let opts = CoreProjectionOptions {
            point_tol,
            cosine_tol,
            max_iter,
            samples_per_span,
            top_k,
            periodic,
        };
        let batch = py
            .detach(|| {
                self.inner
                    .project_points_batch(target_slice, init_slice, Some(opts))
            })
            .map_err(to_py_err)?;
        let points_arr = Array2::from_shape_vec((n_targets, dim), batch.points)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyBatchProjection {
            params: PyArray1::from_vec(py, batch.params).unbind(),
            points: points_arr.into_pyarray(py).unbind(),
            distances: PyArray1::from_vec(py, batch.distances).unbind(),
            iterations: PyArray1::from_vec(py, batch.iterations).unbind(),
            converged: PyArray1::from_vec(py, batch.converged).unbind(),
        })
    }

    fn __repr__(&self) -> String {
        let (u0, u1) = self.inner.domain();
        format!(
            "NurbsCurve(degree={}, dim={}, num_ctrlpts={}, rational={}, domain=({u0}, {u1}))",
            self.inner.degree(),
            self.inner.dim(),
            self.inner.num_ctrlpts(),
            self.inner.is_rational(),
        )
    }
}

#[pyfunction]
#[pyo3(signature = (curves, knot_tol = 1e-12))]
fn make_compatible(
    curves: Vec<PyRef<'_, PyNurbsCurve>>,
    knot_tol: f64,
) -> PyResult<Vec<PyNurbsCurve>> {
    let core_curves: Vec<CoreNurbsCurve> = curves.iter().map(|c| c.inner.clone()).collect();
    let compat = core_make_compatible(&core_curves, knot_tol).map_err(to_py_err)?;
    Ok(compat
        .into_iter()
        .map(|inner| PyNurbsCurve { inner })
        .collect())
}

#[pyfunction]
fn hull_aabb(curve: &PyNurbsCurve) -> PyAabb {
    PyAabb {
        inner: core_hull_aabb(&curve.inner),
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNurbsCurve>()?;
    m.add_class::<PyAabb>()?;
    m.add_class::<PyProjectionResult>()?;
    m.add_class::<PyBatchProjection>()?;
    m.add_class::<fitting_py::PyFitResult>()?;
    m.add_class::<rational_py::PyConicBezierArc>()?;
    m.add_class::<rational_py::PyConicFitResult>()?;
    m.add_function(wrap_pyfunction!(hull_aabb, m)?)?;
    m.add_function(wrap_pyfunction!(make_compatible, m)?)?;
    m.add_function(wrap_pyfunction!(rational_py::make_nurbs_circle, m)?)?;
    m.add_function(wrap_pyfunction!(rational_py::make_one_conic_arc, m)?)?;
    m.add_function(wrap_pyfunction!(rational_py::make_open_conic, m)?)?;
    m.add_function(wrap_pyfunction!(rational_py::conic_shape_factor, m)?)?;
    m.add_function(wrap_pyfunction!(rational_py::classify_conic_bezier, m)?)?;
    m.add_function(wrap_pyfunction!(rational_py::classify_implicit_conic, m)?)?;
    m.add_function(wrap_pyfunction!(
        rational_py::implicit_to_rational_conic,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        rational_py::rational_conic_to_implicit,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(rational_py::make_higher_order_circle, m)?)?;
    m.add_function(wrap_pyfunction!(
        rational_py::interp_local_rat_quadratic,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        rational_py::approx_local_rat_quadratic,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        rational_py::fit_rational_fixed_weights,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(rational_py::rational_curve_jacobians, m)?)?;
    m.add_function(wrap_pyfunction!(rational_py::fit_rational_curve, m)?)?;
    m.add_function(wrap_pyfunction!(rational_py::fit_conic_arc, m)?)?;
    m.add_function(wrap_pyfunction!(fitting_py::solve_tridiagonal, m)?)?;
    m.add_function(wrap_pyfunction!(fitting_py::interpolate_curve, m)?)?;
    m.add_function(wrap_pyfunction!(
        fitting_py::interpolate_cubic_with_tangents,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        fitting_py::interpolate_curve_end_derivs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(fitting_py::interpolate_curve_hermite, m)?)?;
    m.add_function(wrap_pyfunction!(fitting_py::knot_removal_error_bound, m)?)?;
    m.add_function(wrap_pyfunction!(fitting_py::remove_knots_bounded, m)?)?;
    m.add_function(wrap_pyfunction!(fitting_py::approximate_curve, m)?)?;
    m.add_function(wrap_pyfunction!(
        fitting_py::approximate_curve_constrained,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        fitting_py::approximate_curve_to_tolerance,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(fitting_py::estimate_tangents, m)?)?;
    m.add_function(wrap_pyfunction!(fitting_py::interp_local_parabolic, m)?)?;
    m.add_function(wrap_pyfunction!(fitting_py::interp_local_cubic, m)?)?;
    m.add_function(wrap_pyfunction!(fitting_py::approx_local_cubic, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::find_span, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::find_span_side, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::find_span_mult, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::basis_funs, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::all_basis_funs, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::ders_basis_funs, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::one_basis_fun, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::ders_one_basis_fun, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::generate_uniform_knots, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::generate_periodic_knots, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::is_clamped, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::is_periodic_knots, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::average_knots, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::average_knots_with_end_ders, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::approx_knots, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::greville_abscissae, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::knot_multiplicity, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::merge_close_knots, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::parameterize_points, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::parameterize_closed_points, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::parameterize_grid, m)?)?;
    m.add_function(wrap_pyfunction!(
        basis_py::deduplicate_consecutive_points,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(basis_py::binomial, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::horner1, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::bernstein, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::all_bernstein, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::point_on_bezier_curve, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::de_casteljau1, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::horner2, m)?)?;
    m.add_function(wrap_pyfunction!(basis_py::de_casteljau2, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
