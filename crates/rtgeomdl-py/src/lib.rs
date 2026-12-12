//! PyO3 + rust-numpy Python bindings for `rtgeomdl-core`.

mod basis_py;

use basis_py::{as_c_slice_1d, as_c_slice_2d, parse_side, to_py_err};
use numpy::ndarray::{Array2, Array3};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rtgeomdl_core::NurbsCurve as CoreNurbsCurve;

/// General D-dimensional B-spline / rational NURBS curve backed by `rtgeomdl-core`.
#[pyclass(name = "NurbsCurve", module = "rtgeomdl._core", frozen)]
pub struct PyNurbsCurve {
    inner: CoreNurbsCurve,
}

#[pymethods]
impl PyNurbsCurve {
    /// Creates a new `NurbsCurve`.
    ///
    /// Parameters
    /// ----------
    /// degree : int
    ///     Polynomial degree `p >= 1`.
    /// ctrlpts : numpy.ndarray
    ///     C-contiguous float64 array of shape `(n_ctrlpts, dim)`.
    /// knots : numpy.ndarray
    ///     C-contiguous 1D float64 knot vector of length `n_ctrlpts + degree + 1`.
    /// weights : numpy.ndarray, optional
    ///     C-contiguous 1D float64 array of strictly positive weights of length `n_ctrlpts`.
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
        self.inner
            .weights()
            .map(|w| PyArray1::from_slice(py, w))
    }

    /// Evaluates the curve at a single parameter `u`, returning a 1D array of shape `(dim,)`.
    fn eval<'py>(&self, py: Python<'py>, u: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let pt = self.inner.eval(u).map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, pt))
    }

    /// Evaluates the curve at an array of parameters `u` (zero-copy input borrow, GIL-released
    /// Rayon execution, and zero-copy output transfer), returning shape `(len(u), dim)`.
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

    /// Evaluates the curve and its derivatives up to `order` at parameter `u` (A3.2 / A4.2),
    /// returning a 2D array of shape `(order + 1, dim)`.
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

    /// Evaluates curve derivatives up to `order` at an array of parameters `u` (GIL-released
    /// Rayon execution), returning a 3D array of shape `(len(u), order + 1, dim)`.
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

    /// Evaluates curve derivatives up to `order` via derivative control points (Algorithm A3.4),
    /// returning shape `(order + 1, dim)`.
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

    /// Computes derivative control point tables PK[0..=order] on index subrange `[r1, r2]`
    /// (Algorithm A3.3). For rational curves, rows contain homogeneous `Pw` of width `dim + 1`.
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

    /// Returns the `order`-th hodograph B-spline curve for a non-rational curve (`0 <= order < degree`).
    fn derivative_curve(&self, order: usize) -> PyResult<Self> {
        let inner = self.inner.derivative_curve(order).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    /// Unit tangent vector `T(u) = C'(u) / ||C'(u)||`.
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

    /// Scalar curvature `kappa(u)` (projected ND formula).
    #[pyo3(signature = (u, side = "right"))]
    fn curvature(&self, u: f64, side: &str) -> PyResult<f64> {
        let s = parse_side(side)?;
        self.inner.curvature_side(u, s).map_err(to_py_err)
    }

    /// Arc length on `[u0, u1]` (defaults to full domain) via per-span adaptive Gauss-Kronrod G7/K15.
    #[pyo3(signature = (u0 = None, u1 = None, tol = 1e-10))]
    fn arc_length(&self, u0: Option<f64>, u1: Option<f64>, tol: f64) -> PyResult<f64> {
        let (d0, d1) = self.inner.domain();
        let a = u0.unwrap_or(d0);
        let b = u1.unwrap_or(d1);
        self.inner.arc_length(a, b, tol).map_err(to_py_err)
    }

    /// Parameter `u` whose arc length from `domain[0]` equals `target_length`.
    #[pyo3(signature = (target_length, tol = 1e-10))]
    fn param_at_length(&self, target_length: f64, tol: f64) -> PyResult<f64> {
        self.inner
            .param_at_length(target_length, tol)
            .map_err(to_py_err)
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

/// Native Rust extension module `rtgeomdl._core`.
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNurbsCurve>()?;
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
