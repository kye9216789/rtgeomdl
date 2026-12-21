use std::sync::OnceLock;

use crate::convert::{
    as_c_slice_1d, as_c_slice_2d, as_c_slice_3d, as_c_slice_mut_2d, as_c_slice_mut_3d,
    as_c_slice_mut_4d, csr_to_py_tuple, ensure_non_overlapping_out, opt_c_slice_1d, parse_side,
    to_py_err, vec_to_pyarray2, vec_to_pyarray3, vec_to_pyarray4, PyCsrTuple,
};
use crate::query_py::{
    aabb_geom_scale, default_relative_tol, project_point as query_project_point,
    project_points_batch as query_project_points_batch, PyAabb, PyBatchProjection,
    PyProjectionResult,
};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArray4, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rtgeomdl_core::{
    eval_ders_curves_batch_into as core_eval_ders_curves_batch_into,
    make_compatible as core_make_compatible, NurbsCurve as CoreNurbsCurve,
    NurbsError as CoreNurbsError, PreparedCurve as CorePreparedCurve, Side,
};

type ResampledArc<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);

#[pyclass(name = "NurbsCurve", module = "rtgeomdl._core", frozen)]
pub struct PyNurbsCurve {
    inner: CoreNurbsCurve,
    prep_eval: OnceLock<Option<CorePreparedCurve>>,
    prep_ders: OnceLock<Option<CorePreparedCurve>>,
}

impl PyNurbsCurve {
    pub(crate) fn from_core(inner: CoreNurbsCurve) -> Self {
        Self {
            inner,
            prep_eval: OnceLock::new(),
            prep_ders: OnceLock::new(),
        }
    }

    pub(crate) fn as_core(&self) -> &CoreNurbsCurve {
        &self.inner
    }

    #[inline]
    fn cached_prep_eval(&self) -> Option<&CorePreparedCurve> {
        self.prep_eval
            .get_or_init(|| self.inner.prepare(0))
            .as_ref()
    }

    #[inline]
    fn cached_prep_ders(&self) -> Option<&CorePreparedCurve> {
        self.prep_ders
            .get_or_init(|| self.inner.prepare(self.inner.degree().min(3)))
            .as_ref()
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
        let weights_vec = opt_c_slice_1d(weights.as_ref(), "weights")?.map(<[f64]>::to_vec);

        let inner = CoreNurbsCurve::new(
            degree,
            dim,
            ctrlpts_slice.to_vec(),
            knots_slice.to_vec(),
            weights_vec,
        )
        .map_err(to_py_err)?;

        Ok(Self::from_core(inner))
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let cls = slf.get_type().into_any();
        let this = slf.get();
        let ctrlpts = vec_to_pyarray2(
            py,
            this.inner.num_ctrlpts(),
            this.inner.dim(),
            this.inner.ctrlpts().to_vec(),
        )?;
        let knots = PyArray1::from_slice(py, this.inner.knots());
        let weights = this.inner.weights().map(|w| PyArray1::from_slice(py, w));
        let args = (this.inner.degree(), ctrlpts, knots, weights)
            .into_pyobject(py)?
            .into_any();
        Ok((cls, args))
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
        vec_to_pyarray2(
            py,
            self.inner.num_ctrlpts(),
            self.inner.dim(),
            self.inner.ctrlpts().to_vec(),
        )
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

    #[pyo3(signature = (u, out = None))]
    fn eval_batch<'py>(
        &self,
        py: Python<'py>,
        u: PyReadonlyArray1<'py, f64>,
        out: Option<Bound<'py, PyArray2<f64>>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let u_slice = as_c_slice_1d(&u, "u")?;
        let n_samples = u_slice.len();
        let dim = self.inner.dim();
        if let Some(out_arr) = out {
            let mut rw = out_arr
                .try_readwrite()
                .map_err(|e| PyValueError::new_err(format!("out must be writeable: {e}")))?;
            let out_slice = as_c_slice_mut_2d(&mut rw, [n_samples, dim], "out")?;
            py.detach(|| match self.cached_prep_eval() {
                Some(prep) => self
                    .inner
                    .eval_batch_with_prepared_into(prep, u_slice, out_slice),
                None => self.inner.eval_batch_into(u_slice, out_slice),
            })
            .map_err(to_py_err)?;
            drop(rw);
            return Ok(out_arr);
        }
        let flat = py
            .detach(|| {
                let mut buf = vec![0.0_f64; n_samples * dim];
                match self.cached_prep_eval() {
                    Some(prep) => self
                        .inner
                        .eval_batch_with_prepared_into(prep, u_slice, &mut buf)?,
                    None => self.inner.eval_batch_into(u_slice, &mut buf)?,
                }
                Ok::<Vec<f64>, CoreNurbsError>(buf)
            })
            .map_err(to_py_err)?;
        vec_to_pyarray2(py, n_samples, dim, flat)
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
        vec_to_pyarray2(py, order + 1, self.inner.dim(), flat)
    }

    #[pyo3(signature = (u, order, side = "right", out = None))]
    fn eval_ders_batch<'py>(
        &self,
        py: Python<'py>,
        u: PyReadonlyArray1<'py, f64>,
        order: usize,
        side: &str,
        out: Option<Bound<'py, PyArray3<f64>>>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let s = parse_side(side)?;
        let u_slice = as_c_slice_1d(&u, "u")?;
        let n_samples = u_slice.len();
        let dim = self.inner.dim();
        let stride = order
            .checked_add(1)
            .and_then(|rows| rows.checked_mul(dim))
            .ok_or_else(|| {
                to_py_err(CoreNurbsError::InvalidRange {
                    reason: "derivative order or output size overflows usize",
                })
            })?;
        let eval_into_slice = |out_slice: &mut [f64]| -> Result<(), CoreNurbsError> {
            match s {
                Side::Right => {
                    if order <= 3 {
                        if let Some(prep) = self.cached_prep_ders() {
                            return self.inner.eval_ders_batch_with_prepared_into(
                                prep, u_slice, order, out_slice,
                            );
                        }
                    }
                    self.inner.eval_ders_batch_into(u_slice, order, out_slice)
                }
                Side::Left => {
                    for (&param, chunk) in u_slice.iter().zip(out_slice.chunks_exact_mut(stride)) {
                        self.inner
                            .eval_ders_side_into(param, order, Side::Left, chunk)?;
                    }
                    Ok(())
                }
            }
        };
        if let Some(out_arr) = out {
            let mut rw = out_arr
                .try_readwrite()
                .map_err(|e| PyValueError::new_err(format!("out must be writeable: {e}")))?;
            let out_slice = as_c_slice_mut_3d(&mut rw, [n_samples, order + 1, dim], "out")?;
            py.detach(|| eval_into_slice(out_slice))
                .map_err(to_py_err)?;
            drop(rw);
            return Ok(out_arr);
        }
        let total = n_samples.checked_mul(stride).ok_or_else(|| {
            to_py_err(CoreNurbsError::InvalidRange {
                reason: "derivative batch output size overflows usize",
            })
        })?;
        let flat = py
            .detach(|| {
                self.inner.eval_ders_batch(&[], order)?;
                let mut buf = Vec::new();
                buf.try_reserve_exact(total)
                    .map_err(|_| CoreNurbsError::InvalidRange {
                        reason: "derivative batch output allocation exceeds available capacity",
                    })?;
                buf.resize(total, 0.0_f64);
                eval_into_slice(&mut buf)?;
                Ok::<Vec<f64>, CoreNurbsError>(buf)
            })
            .map_err(to_py_err)?;
        vec_to_pyarray3(py, (n_samples, order + 1, dim), flat)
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
        vec_to_pyarray2(py, order + 1, self.inner.dim(), flat)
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
                vec_to_pyarray2(py, count, ncomp, flat)
            })
            .collect()
    }

    fn derivative_curve(&self, order: usize) -> PyResult<Self> {
        let inner = self.inner.derivative_curve(order).map_err(to_py_err)?;
        Ok(Self::from_core(inner))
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
        vec_to_pyarray2(py, n, dim, flat)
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

    #[pyo3(signature = (u0 = None, u1 = None, tol = None))]
    fn arc_length(
        &self,
        py: Python<'_>,
        u0: Option<f64>,
        u1: Option<f64>,
        tol: Option<f64>,
    ) -> PyResult<f64> {
        let (d0, d1) = self.inner.domain();
        let a = u0.unwrap_or(d0);
        let b = u1.unwrap_or(d1);
        let resolved_tol = tol.unwrap_or_else(|| {
            default_relative_tol(aabb_geom_scale(&self.inner.hull_aabb()), 1e-10)
        });
        py.detach(|| match self.cached_prep_ders() {
            Some(prep) => self
                .inner
                .arc_length_with_prepared(prep, a, b, resolved_tol),
            None => self.inner.arc_length(a, b, resolved_tol),
        })
        .map_err(to_py_err)
    }

    #[pyo3(signature = (target_length, tol = None))]
    fn param_at_length(
        &self,
        py: Python<'_>,
        target_length: f64,
        tol: Option<f64>,
    ) -> PyResult<f64> {
        let resolved_tol = tol.unwrap_or_else(|| {
            default_relative_tol(aabb_geom_scale(&self.inner.hull_aabb()), 1e-10)
        });
        py.detach(|| self.inner.param_at_length(target_length, resolved_tol))
            .map_err(to_py_err)
    }

    #[pyo3(signature = (num_samples, tol = None))]
    fn arc_length_params<'py>(
        &self,
        py: Python<'py>,
        num_samples: usize,
        tol: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let resolved_tol = tol.unwrap_or_else(|| {
            default_relative_tol(aabb_geom_scale(&self.inner.hull_aabb()), 1e-10)
        });
        let params = py
            .detach(|| self.inner.arc_length_params(num_samples, resolved_tol))
            .map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, params))
    }

    #[pyo3(signature = (num_samples, tol = None))]
    fn resample_arc_length<'py>(
        &self,
        py: Python<'py>,
        num_samples: usize,
        tol: Option<f64>,
    ) -> PyResult<ResampledArc<'py>> {
        let dim = self.inner.dim();
        let resolved_tol = tol.unwrap_or_else(|| {
            default_relative_tol(aabb_geom_scale(&self.inner.hull_aabb()), 1e-10)
        });
        let (params, flat_points) = py
            .detach(|| match self.cached_prep_ders() {
                Some(prep) => {
                    self.inner
                        .resample_arc_length_with_prepared(prep, num_samples, resolved_tol)
                }
                None => self.inner.resample_arc_length(num_samples, resolved_tol),
            })
            .map_err(to_py_err)?;
        let points = vec_to_pyarray2(py, params.len(), dim, flat_points)?;
        Ok((PyArray1::from_vec(py, params), points))
    }

    #[pyo3(signature = (tol = 1e-12))]
    fn is_periodic(&self, tol: f64) -> bool {
        self.inner.is_periodic(tol)
    }

    #[pyo3(signature = (u, times = 1))]
    fn insert_knot(&self, u: f64, times: usize) -> PyResult<Self> {
        let inner = self.inner.insert_knot(u, times).map_err(to_py_err)?;
        Ok(Self::from_core(inner))
    }

    fn eval_corner_cut<'py>(&self, py: Python<'py>, u: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let pt = self.inner.eval_corner_cut(u).map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, pt))
    }

    fn refine_knots(&self, new_knots: PyReadonlyArray1<'_, f64>) -> PyResult<Self> {
        let knots_slice = as_c_slice_1d(&new_knots, "new_knots")?;
        let inner = self.inner.refine_knots(knots_slice).map_err(to_py_err)?;
        Ok(Self::from_core(inner))
    }

    fn split(&self, u: f64) -> PyResult<(Self, Self)> {
        let (left, right) = self.inner.split(u).map_err(to_py_err)?;
        Ok((Self::from_core(left), Self::from_core(right)))
    }

    fn decompose_bezier(&self) -> PyResult<Vec<Self>> {
        let segs = self.inner.decompose_bezier().map_err(to_py_err)?;
        Ok(segs.into_iter().map(Self::from_core).collect())
    }

    #[pyo3(signature = (u, num = 1, tol = None))]
    fn remove_knot(&self, u: f64, num: usize, tol: Option<f64>) -> PyResult<(Self, usize)> {
        let resolved_tol = tol.unwrap_or_else(|| {
            default_relative_tol(aabb_geom_scale(&self.inner.hull_aabb()), 1e-10)
        });
        let (inner, removed) = self
            .inner
            .remove_knot(u, num, resolved_tol)
            .map_err(to_py_err)?;
        Ok((Self::from_core(inner), removed))
    }

    #[pyo3(signature = (times = 1))]
    fn elevate_degree(&self, times: usize) -> PyResult<Self> {
        let inner = self.inner.elevate_degree(times).map_err(to_py_err)?;
        Ok(Self::from_core(inner))
    }

    #[pyo3(signature = (tol = None))]
    fn degree_reduce(&self, tol: Option<f64>) -> PyResult<(Self, f64)> {
        let resolved_tol = tol.unwrap_or_else(|| {
            default_relative_tol(aabb_geom_scale(&self.inner.hull_aabb()), 1e-10)
        });
        let (inner, err) = self.inner.degree_reduce(resolved_tol).map_err(to_py_err)?;
        Ok((Self::from_core(inner), err))
    }

    fn clamp(&self) -> PyResult<Self> {
        let inner = self.inner.clamp().map_err(to_py_err)?;
        Ok(Self::from_core(inner))
    }

    fn unclamp(&self) -> PyResult<Self> {
        let inner = self.inner.unclamp().map_err(to_py_err)?;
        Ok(Self::from_core(inner))
    }

    fn reverse(&self) -> PyResult<Self> {
        let inner = self.inner.reverse().map_err(to_py_err)?;
        Ok(Self::from_core(inner))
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
        Ok(Self::from_core(inner))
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
        Ok(Self::from_core(inner))
    }

    #[pyo3(signature = (s_min = 0.0, s_max = 1.0))]
    fn reparameterize_linear(&self, s_min: f64, s_max: f64) -> PyResult<Self> {
        let inner = self
            .inner
            .reparameterize_linear(s_min, s_max)
            .map_err(to_py_err)?;
        Ok(Self::from_core(inner))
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
        Ok(Self::from_core(inner))
    }

    fn hull_aabb(&self) -> PyAabb {
        PyAabb::from_core(self.inner.hull_aabb())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (target, init_u = None, point_tol = None, cosine_tol = 1e-12, max_iter = 64, samples_per_span = 0, top_k = 4, periodic = None))]
    fn project_point(
        &self,
        py: Python<'_>,
        target: PyReadonlyArray1<'_, f64>,
        init_u: Option<f64>,
        point_tol: Option<f64>,
        cosine_tol: f64,
        max_iter: usize,
        samples_per_span: usize,
        top_k: usize,
        periodic: Option<bool>,
    ) -> PyResult<PyProjectionResult> {
        query_project_point(
            py,
            &self.inner,
            target,
            init_u,
            point_tol,
            cosine_tol,
            max_iter,
            samples_per_span,
            top_k,
            periodic,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (targets, init_u = None, point_tol = None, cosine_tol = 1e-12, max_iter = 64, samples_per_span = 0, top_k = 4, periodic = None))]
    fn project_points_batch(
        &self,
        py: Python<'_>,
        targets: PyReadonlyArray2<'_, f64>,
        init_u: Option<PyReadonlyArray1<'_, f64>>,
        point_tol: Option<f64>,
        cosine_tol: f64,
        max_iter: usize,
        samples_per_span: usize,
        top_k: usize,
        periodic: Option<bool>,
    ) -> PyResult<PyBatchProjection> {
        query_project_points_batch(
            py,
            &self.inner,
            targets,
            init_u,
            point_tol,
            cosine_tol,
            max_iter,
            samples_per_span,
            top_k,
            periodic,
        )
    }

    #[pyo3(signature = (params, order = 0, rational = false))]
    fn basis_matrix_csr<'py>(
        &self,
        py: Python<'py>,
        params: PyReadonlyArray1<'py, f64>,
        order: usize,
        rational: bool,
    ) -> PyResult<PyCsrTuple<'py>> {
        let params_slice = as_c_slice_1d(&params, "params")?;
        let csr = py
            .detach(|| self.inner.basis_matrix_csr(params_slice, order, rational))
            .map_err(to_py_err)?;
        Ok(csr_to_py_tuple(py, csr))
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
pub(crate) fn make_compatible(
    py: Python<'_>,
    curves: Vec<PyRef<'_, PyNurbsCurve>>,
    knot_tol: f64,
) -> PyResult<Vec<PyNurbsCurve>> {
    let core_curves: Vec<CoreNurbsCurve> = curves.iter().map(|c| c.inner.clone()).collect();
    drop(curves);
    let compat = py
        .detach(|| core_make_compatible(&core_curves, knot_tol))
        .map_err(to_py_err)?;
    Ok(compat.into_iter().map(PyNurbsCurve::from_core).collect())
}

#[pyfunction]
#[pyo3(signature = (knots, degree, ctrlpts_batch, params, order, weights = None, side = "right", out = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_ders_curves_batch<'py>(
    py: Python<'py>,
    knots: PyReadonlyArray1<'py, f64>,
    degree: usize,
    ctrlpts_batch: PyReadonlyArray3<'py, f64>,
    params: PyReadonlyArray1<'py, f64>,
    order: usize,
    weights: Option<Bound<'py, PyAny>>,
    side: &str,
    out: Option<Bound<'py, PyArray4<f64>>>,
) -> PyResult<Bound<'py, PyArray4<f64>>> {
    let s = parse_side(side)?;
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    let cp_shape = ctrlpts_batch.shape();
    let batch_size = cp_shape[0];
    let num_ctrlpts = cp_shape[1];
    let dim = cp_shape[2];
    let cp_slice = as_c_slice_3d(&ctrlpts_batch, "ctrlpts_batch")?;
    let params_slice = as_c_slice_1d(&params, "params")?;
    let n_samples = params_slice.len();

    enum WeightGuard<'py> {
        OneD(PyReadonlyArray1<'py, f64>),
        TwoD(PyReadonlyArray2<'py, f64>),
    }

    let w_guard: Option<WeightGuard<'py>> = match weights {
        None => None,
        Some(obj) => {
            if let Ok(arr1) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
                if arr1.shape()[0] != num_ctrlpts {
                    return Err(to_py_err(CoreNurbsError::InvalidWeightsLength {
                        expected: num_ctrlpts,
                        actual: arr1.shape()[0],
                    }));
                }
                Some(WeightGuard::OneD(arr1))
            } else if let Ok(arr2) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
                let ws = arr2.shape();
                if ws[0] != batch_size || ws[1] != num_ctrlpts {
                    return Err(PyValueError::new_err(format!(
                        "weights must have shape ({num_ctrlpts},) or ({batch_size}, {num_ctrlpts}), got ({}, {})",
                        ws[0], ws[1]
                    )));
                }
                Some(WeightGuard::TwoD(arr2))
            } else {
                return Err(PyValueError::new_err(
                    "weights must be a 1D (num_ctrlpts,) or 2D (batch_size, num_ctrlpts) C-contiguous float64 numpy.ndarray",
                ));
            }
        }
    };
    let is_w_shared = matches!(w_guard, Some(WeightGuard::OneD(_)));
    let w_slice: Option<&[f64]> = match &w_guard {
        None => None,
        Some(WeightGuard::OneD(a)) => Some(as_c_slice_1d(a, "weights")?),
        Some(WeightGuard::TwoD(a)) => Some(as_c_slice_2d(a, "weights")?),
    };

    let order_plus_one = order.checked_add(1).ok_or_else(|| {
        to_py_err(CoreNurbsError::InvalidRange {
            reason: "derivative order overflows usize",
        })
    })?;
    let total = batch_size
        .checked_mul(n_samples)
        .and_then(|v| v.checked_mul(order_plus_one))
        .and_then(|v| v.checked_mul(dim))
        .ok_or_else(|| {
            to_py_err(CoreNurbsError::InvalidRange {
                reason: "derivative batch output size overflows usize",
            })
        })?;

    if let Some(out_arr) = out {
        let expected_shape = [batch_size, n_samples, order_plus_one, dim];
        if out_arr.shape() != expected_shape {
            return Err(PyValueError::new_err(format!(
                "out must have shape ({}, {}, {}, {}), got ({}, {}, {}, {})",
                expected_shape[0],
                expected_shape[1],
                expected_shape[2],
                expected_shape[3],
                out_arr.shape()[0],
                out_arr.shape()[1],
                out_arr.shape()[2],
                out_arr.shape()[3]
            )));
        }
        if !out_arr.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "out must be a C-contiguous 4D float64 numpy.ndarray",
            ));
        }
        let out_ptr = out_arr.data() as usize;
        let mut inputs: Vec<(&[f64], &str)> = vec![
            (knots_slice, "knots"),
            (cp_slice, "ctrlpts_batch"),
            (params_slice, "params"),
        ];
        if let Some(ws) = w_slice {
            inputs.push((ws, "weights"));
        }
        ensure_non_overlapping_out(out_ptr, total, &inputs)?;
        let mut rw = out_arr
            .try_readwrite()
            .map_err(|e| PyValueError::new_err(format!("out must be writeable: {e}")))?;
        let out_slice = as_c_slice_mut_4d(&mut rw, expected_shape, "out")?;
        py.detach(|| {
            core_eval_ders_curves_batch_into(
                knots_slice,
                degree,
                cp_slice,
                batch_size,
                num_ctrlpts,
                dim,
                w_slice,
                params_slice,
                order,
                s,
                out_slice,
            )
        })
        .map_err(to_py_err)?;
        drop(rw);
        return Ok(out_arr);
    }

    let flat = py
        .detach(|| {
            let mut empty_check = Vec::<f64>::new();
            core_eval_ders_curves_batch_into(
                knots_slice,
                degree,
                &[],
                0,
                num_ctrlpts,
                dim,
                if is_w_shared { w_slice } else { None },
                params_slice,
                order,
                s,
                &mut empty_check,
            )?;
            let mut buf = Vec::new();
            buf.try_reserve_exact(total)
                .map_err(|_| CoreNurbsError::InvalidRange {
                    reason: "derivative batch output allocation exceeds available capacity",
                })?;
            buf.resize(total, 0.0_f64);
            core_eval_ders_curves_batch_into(
                knots_slice,
                degree,
                cp_slice,
                batch_size,
                num_ctrlpts,
                dim,
                w_slice,
                params_slice,
                order,
                s,
                &mut buf,
            )?;
            Ok::<Vec<f64>, CoreNurbsError>(buf)
        })
        .map_err(to_py_err)?;
    vec_to_pyarray4(py, (batch_size, n_samples, order_plus_one, dim), flat)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNurbsCurve>()?;
    m.add_function(wrap_pyfunction!(make_compatible, m)?)?;
    m.add_function(wrap_pyfunction!(eval_ders_curves_batch, m)?)?;
    Ok(())
}
