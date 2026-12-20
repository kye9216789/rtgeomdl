use crate::convert::{
    as_c_slice_1d, as_c_slice_2d, as_c_slice_3d, as_c_slice_mut_2d, as_c_slice_mut_3d,
    csr_to_py_tuple, opt_c_slice_1d, parse_side, to_py_err, vec_to_pyarray2, vec_to_pyarray3,
    PyCsrTuple,
};
use crate::curve_py::PyNurbsCurve;
use crate::query_py::{aabb_geom_scale, default_relative_tol, PyAabb};
use crate::surface_types_py::{
    PyBatchSurfaceProjection, PySurfaceCurvature, PySurfaceProjectionResult,
    PySurfaceTangentInversion, PyTriangleMesh,
};
use numpy::ndarray::Array4;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rtgeomdl_core::{
    NurbsSurface as CoreNurbsSurface, SurfaceProjectionOptions as CoreSurfaceProjectionOptions,
};

/// Immutable tensor-product B-spline or rational NURBS surface backed by ``rtgeomdl-core``.
#[pyclass(name = "NurbsSurface", module = "rtgeomdl._core", frozen)]
pub struct PyNurbsSurface {
    inner: CoreNurbsSurface,
}

impl PyNurbsSurface {
    pub(crate) fn from_core(inner: CoreNurbsSurface) -> Self {
        Self { inner }
    }

    pub(crate) fn as_core(&self) -> &CoreNurbsSurface {
        &self.inner
    }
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

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let cls = slf.get_type().into_any();
        let this = slf.get();
        let ctrlpts = vec_to_pyarray3(
            py,
            (
                this.inner.num_ctrlpts_u(),
                this.inner.num_ctrlpts_v(),
                this.inner.dim(),
            ),
            this.inner.ctrlpts().to_vec(),
        )?;
        let knots_u = PyArray1::from_slice(py, this.inner.knots_u());
        let knots_v = PyArray1::from_slice(py, this.inner.knots_v());
        let weights = match this.inner.weights() {
            Some(w) => Some(vec_to_pyarray2(
                py,
                this.inner.num_ctrlpts_u(),
                this.inner.num_ctrlpts_v(),
                w.to_vec(),
            )?),
            None => None,
        };
        let args = (
            this.inner.degree_u(),
            this.inner.degree_v(),
            ctrlpts,
            knots_u,
            knots_v,
            weights,
        )
            .into_pyobject(py)?
            .into_any();
        Ok((cls, args))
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

    /// Evaluate the surface at scalar ``(u, v)`` -> shape ``(dim,)``.
    fn eval<'py>(&self, py: Python<'py>, u: f64, v: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let pt = self.inner.eval(u, v).map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, pt))
    }

    /// Evaluate the surface at scattered pairs ``(us[i], vs[i])`` -> shape ``(M, dim)``.
    #[pyo3(signature = (us, vs, out = None))]
    fn eval_batch<'py>(
        &self,
        py: Python<'py>,
        us: PyReadonlyArray1<'py, f64>,
        vs: PyReadonlyArray1<'py, f64>,
        out: Option<Bound<'py, PyArray2<f64>>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let u_slice = as_c_slice_1d(&us, "us")?;
        let v_slice = as_c_slice_1d(&vs, "vs")?;
        let n_samples = u_slice.len();
        let dim = self.inner.dim();
        if let Some(out_arr) = out {
            let mut rw = out_arr
                .try_readwrite()
                .map_err(|e| PyValueError::new_err(format!("out must be writeable: {e}")))?;
            let out_slice = as_c_slice_mut_2d(&mut rw, [n_samples, dim], "out")?;
            py.detach(|| self.inner.eval_batch_into(u_slice, v_slice, out_slice))
                .map_err(to_py_err)?;
            drop(rw);
            return Ok(out_arr);
        }
        let flat = py
            .detach(|| self.inner.eval_batch(u_slice, v_slice))
            .map_err(to_py_err)?;
        vec_to_pyarray2(py, n_samples, dim, flat)
    }

    /// Evaluate the surface on the separable tensor grid ``us x vs`` -> shape ``(Mu, Mv, dim)``.
    #[pyo3(signature = (us, vs, out = None))]
    fn eval_grid<'py>(
        &self,
        py: Python<'py>,
        us: PyReadonlyArray1<'py, f64>,
        vs: PyReadonlyArray1<'py, f64>,
        out: Option<Bound<'py, PyArray3<f64>>>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let u_slice = as_c_slice_1d(&us, "us")?;
        let v_slice = as_c_slice_1d(&vs, "vs")?;
        let nu = u_slice.len();
        let nv = v_slice.len();
        let dim = self.inner.dim();
        if let Some(out_arr) = out {
            let mut rw = out_arr
                .try_readwrite()
                .map_err(|e| PyValueError::new_err(format!("out must be writeable: {e}")))?;
            let out_slice = as_c_slice_mut_3d(&mut rw, [nu, nv, dim], "out")?;
            py.detach(|| self.inner.eval_grid_into(u_slice, v_slice, out_slice))
                .map_err(to_py_err)?;
            drop(rw);
            return Ok(out_arr);
        }
        let flat = py
            .detach(|| self.inner.eval_grid(u_slice, v_slice))
            .map_err(to_py_err)?;
        vec_to_pyarray3(py, (nu, nv, dim), flat)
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
        Ok(PySurfaceCurvature::from_core(inner))
    }

    fn invert_tangent(
        &self,
        u: f64,
        v: f64,
        tangent: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<PySurfaceTangentInversion> {
        let t_slice = as_c_slice_1d(&tangent, "tangent")?;
        let inner = self.inner.invert_tangent(u, v, t_slice).map_err(to_py_err)?;
        Ok(PySurfaceTangentInversion::from_core(inner))
    }

    fn hull_aabb(&self) -> PyResult<PyAabb> {
        let aabb = self.inner.hull_aabb().map_err(to_py_err)?;
        Ok(PyAabb::from_core(aabb))
    }

    /// Project a single point ``target`` onto this surface via top-K AABB + safeguarded Newton.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (target, init_uv = None, point_tol = None, cosine_tol = 1e-12, max_iter = 64, samples_per_span_u = 0, samples_per_span_v = 0, top_k = 4))]
    fn project_point(
        &self,
        py: Python<'_>,
        target: PyReadonlyArray1<'_, f64>,
        init_uv: Option<(f64, f64)>,
        point_tol: Option<f64>,
        cosine_tol: f64,
        max_iter: usize,
        samples_per_span_u: usize,
        samples_per_span_v: usize,
        top_k: usize,
    ) -> PyResult<PySurfaceProjectionResult> {
        let target_slice = as_c_slice_1d(&target, "target")?;
        let resolved_point_tol = match point_tol {
            Some(tol) => tol,
            None => {
                let aabb = self.inner.hull_aabb().map_err(to_py_err)?;
                default_relative_tol(aabb_geom_scale(&aabb), 1e-12)
            }
        };
        let opts = CoreSurfaceProjectionOptions {
            init_uv,
            point_tol: resolved_point_tol,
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

    /// Project a batch of points ``(N, dim)`` onto this surface in parallel.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (targets, point_tol = None, cosine_tol = 1e-12, max_iter = 64, samples_per_span_u = 0, samples_per_span_v = 0, top_k = 4))]
    fn project_points_batch(
        &self,
        py: Python<'_>,
        targets: PyReadonlyArray2<'_, f64>,
        point_tol: Option<f64>,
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
        let resolved_point_tol = match point_tol {
            Some(tol) => tol,
            None => {
                let aabb = self.inner.hull_aabb().map_err(to_py_err)?;
                default_relative_tol(aabb_geom_scale(&aabb), 1e-12)
            }
        };
        let opts = CoreSurfaceProjectionOptions {
            init_uv: None,
            point_tol: resolved_point_tol,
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

    #[pyo3(signature = (tol = 1e-12))]
    fn is_periodic_u(&self, tol: f64) -> bool {
        self.inner.is_periodic_u(tol)
    }

    #[pyo3(signature = (tol = 1e-12))]
    fn is_periodic_v(&self, tol: f64) -> bool {
        self.inner.is_periodic_v(tol)
    }

    #[pyo3(signature = (u, times = 1))]
    fn insert_knot_u(&self, py: Python<'_>, u: f64, times: usize) -> PyResult<Self> {
        let inner = py
            .detach(|| self.inner.insert_knot_u(u, times))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (v, times = 1))]
    fn insert_knot_v(&self, py: Python<'_>, v: f64, times: usize) -> PyResult<Self> {
        let inner = py
            .detach(|| self.inner.insert_knot_v(v, times))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn refine_knots_u(
        &self,
        py: Python<'_>,
        new_knots: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Self> {
        let slice = as_c_slice_1d(&new_knots, "new_knots")?;
        let inner = py
            .detach(|| self.inner.refine_knots_u(slice))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn refine_knots_v(
        &self,
        py: Python<'_>,
        new_knots: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Self> {
        let slice = as_c_slice_1d(&new_knots, "new_knots")?;
        let inner = py
            .detach(|| self.inner.refine_knots_v(slice))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (new_knots_u = None, new_knots_v = None))]
    fn refine_knots(
        &self,
        py: Python<'_>,
        new_knots_u: Option<PyReadonlyArray1<'_, f64>>,
        new_knots_v: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<Self> {
        let ku = opt_c_slice_1d(new_knots_u.as_ref(), "new_knots_u")?.unwrap_or(&[]);
        let kv = opt_c_slice_1d(new_knots_v.as_ref(), "new_knots_v")?.unwrap_or(&[]);
        let inner = py
            .detach(|| self.inner.refine_knots(ku, kv))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn split_u(&self, py: Python<'_>, u: f64) -> PyResult<(Self, Self)> {
        let (left, right) = py.detach(|| self.inner.split_u(u)).map_err(to_py_err)?;
        Ok((Self { inner: left }, Self { inner: right }))
    }

    fn split_v(&self, py: Python<'_>, v: f64) -> PyResult<(Self, Self)> {
        let (left, right) = py.detach(|| self.inner.split_v(v)).map_err(to_py_err)?;
        Ok((Self { inner: left }, Self { inner: right }))
    }

    fn decompose_bezier(&self, py: Python<'_>) -> PyResult<Vec<Vec<Self>>> {
        let grid = py
            .detach(|| self.inner.decompose_bezier())
            .map_err(to_py_err)?;
        Ok(grid
            .into_iter()
            .map(|row| row.into_iter().map(Self::from_core).collect())
            .collect())
    }

    #[pyo3(signature = (u, num = 1, tol = None))]
    fn remove_knot_u(
        &self,
        py: Python<'_>,
        u: f64,
        num: usize,
        tol: Option<f64>,
    ) -> PyResult<(Self, usize)> {
        let resolved_tol = match tol {
            Some(t) => t,
            None => default_relative_tol(
                aabb_geom_scale(&self.inner.hull_aabb().map_err(to_py_err)?),
                1e-10,
            ),
        };
        let (inner, removed) = py
            .detach(|| self.inner.remove_knot_u(u, num, resolved_tol))
            .map_err(to_py_err)?;
        Ok((Self { inner }, removed))
    }

    #[pyo3(signature = (v, num = 1, tol = None))]
    fn remove_knot_v(
        &self,
        py: Python<'_>,
        v: f64,
        num: usize,
        tol: Option<f64>,
    ) -> PyResult<(Self, usize)> {
        let resolved_tol = match tol {
            Some(t) => t,
            None => default_relative_tol(
                aabb_geom_scale(&self.inner.hull_aabb().map_err(to_py_err)?),
                1e-10,
            ),
        };
        let (inner, removed) = py
            .detach(|| self.inner.remove_knot_v(v, num, resolved_tol))
            .map_err(to_py_err)?;
        Ok((Self { inner }, removed))
    }

    #[pyo3(signature = (times = 1))]
    fn elevate_degree_u(&self, py: Python<'_>, times: usize) -> PyResult<Self> {
        let inner = py
            .detach(|| self.inner.elevate_degree_u(times))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (times = 1))]
    fn elevate_degree_v(&self, py: Python<'_>, times: usize) -> PyResult<Self> {
        let inner = py
            .detach(|| self.inner.elevate_degree_v(times))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (tol = None))]
    fn degree_reduce_u(&self, py: Python<'_>, tol: Option<f64>) -> PyResult<(Self, f64)> {
        let resolved_tol = match tol {
            Some(t) => t,
            None => default_relative_tol(
                aabb_geom_scale(&self.inner.hull_aabb().map_err(to_py_err)?),
                1e-9,
            ),
        };
        let (inner, err) = py
            .detach(|| self.inner.degree_reduce_u(resolved_tol))
            .map_err(to_py_err)?;
        Ok((Self { inner }, err))
    }

    #[pyo3(signature = (tol = None))]
    fn degree_reduce_v(&self, py: Python<'_>, tol: Option<f64>) -> PyResult<(Self, f64)> {
        let resolved_tol = match tol {
            Some(t) => t,
            None => default_relative_tol(
                aabb_geom_scale(&self.inner.hull_aabb().map_err(to_py_err)?),
                1e-9,
            ),
        };
        let (inner, err) = py
            .detach(|| self.inner.degree_reduce_v(resolved_tol))
            .map_err(to_py_err)?;
        Ok((Self { inner }, err))
    }

    fn clamp_u(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = py.detach(|| self.inner.clamp_u()).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn clamp_v(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = py.detach(|| self.inner.clamp_v()).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn clamp(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = py.detach(|| self.inner.clamp()).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn unclamp_u(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = py.detach(|| self.inner.unclamp_u()).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn unclamp_v(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = py.detach(|| self.inner.unclamp_v()).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn unclamp(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = py.detach(|| self.inner.unclamp()).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn reverse_u(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = py.detach(|| self.inner.reverse_u()).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn reverse_v(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = py.detach(|| self.inner.reverse_v()).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn swap_uv(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = py.detach(|| self.inner.swap_uv()).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (s_min = 0.0, s_max = 1.0))]
    fn reparameterize_linear_u(&self, py: Python<'_>, s_min: f64, s_max: f64) -> PyResult<Self> {
        let inner = py
            .detach(|| self.inner.reparameterize_linear_u(s_min, s_max))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (t_min = 0.0, t_max = 1.0))]
    fn reparameterize_linear_v(&self, py: Python<'_>, t_min: f64, t_max: f64) -> PyResult<Self> {
        let inner = py
            .detach(|| self.inner.reparameterize_linear_v(t_min, t_max))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn transform_affine(
        &self,
        py: Python<'_>,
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
        let inner = py
            .detach(|| self.inner.transform_affine(mat_slice, trans_slice))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn transform_projective(
        &self,
        py: Python<'_>,
        matrix: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Self> {
        let shape = matrix.shape();
        let hdim = self.inner.dim() + 1;
        if shape[0] != hdim || shape[1] != hdim {
            return Err(PyValueError::new_err(format!(
                "projective matrix must have shape ({hdim}, {hdim}), got ({}, {})",
                shape[0], shape[1]
            )));
        }
        let mat_slice = as_c_slice_2d(&matrix, "matrix")?;
        let inner = py
            .detach(|| self.inner.transform_projective(mat_slice))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn extract_iso_u(&self, py: Python<'_>, u: f64) -> PyResult<PyNurbsCurve> {
        let inner = py
            .detach(|| self.inner.extract_iso_u(u))
            .map_err(to_py_err)?;
        Ok(PyNurbsCurve::from_core(inner))
    }

    fn extract_iso_v(&self, py: Python<'_>, v: f64) -> PyResult<PyNurbsCurve> {
        let inner = py
            .detach(|| self.inner.extract_iso_v(v))
            .map_err(to_py_err)?;
        Ok(PyNurbsCurve::from_core(inner))
    }

    #[pyo3(signature = (us, vs, deriv_u = 0, deriv_v = 0))]
    fn basis_matrices_csr<'py>(
        &self,
        py: Python<'py>,
        us: PyReadonlyArray1<'py, f64>,
        vs: PyReadonlyArray1<'py, f64>,
        deriv_u: usize,
        deriv_v: usize,
    ) -> PyResult<(PyCsrTuple<'py>, PyCsrTuple<'py>)> {
        let us_slice = as_c_slice_1d(&us, "us")?;
        let vs_slice = as_c_slice_1d(&vs, "vs")?;
        let (bu, bv) = py
            .detach(|| self.inner.basis_matrices_csr(us_slice, vs_slice, deriv_u, deriv_v))
            .map_err(to_py_err)?;
        Ok((csr_to_py_tuple(py, bu), csr_to_py_tuple(py, bv)))
    }

    #[pyo3(signature = (us, vs, deriv_u = 0, deriv_v = 0, rational = false))]
    fn basis_matrix_csr<'py>(
        &self,
        py: Python<'py>,
        us: PyReadonlyArray1<'py, f64>,
        vs: PyReadonlyArray1<'py, f64>,
        deriv_u: usize,
        deriv_v: usize,
        rational: bool,
    ) -> PyResult<PyCsrTuple<'py>> {
        let us_slice = as_c_slice_1d(&us, "us")?;
        let vs_slice = as_c_slice_1d(&vs, "vs")?;
        let csr = py
            .detach(|| {
                self.inner
                    .basis_matrix_csr(us_slice, vs_slice, deriv_u, deriv_v, rational)
            })
            .map_err(to_py_err)?;
        Ok(csr_to_py_tuple(py, csr))
    }

    /// Tessellate this untrimmed surface on a uniform ``nu x nv`` parameter grid.
    #[pyo3(signature = (nu = 16, nv = 16))]
    fn tessellate_uniform(&self, py: Python<'_>, nu: usize, nv: usize) -> PyResult<PyTriangleMesh> {
        let mesh = py
            .detach(|| self.inner.tessellate_uniform(nu, nv))
            .map_err(to_py_err)?;
        PyTriangleMesh::from_core(py, mesh)
    }

    /// Tessellate this untrimmed surface adaptively without T-junction cracks.
    #[pyo3(signature = (chord_tol = 1e-2, max_depth = 6))]
    fn tessellate_adaptive(
        &self,
        py: Python<'_>,
        chord_tol: f64,
        max_depth: usize,
    ) -> PyResult<PyTriangleMesh> {
        let mesh = py
            .detach(|| self.inner.tessellate_adaptive(chord_tol, max_depth))
            .map_err(to_py_err)?;
        PyTriangleMesh::from_core(py, mesh)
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
    m.add_class::<PyNurbsSurface>()?;
    Ok(())
}
