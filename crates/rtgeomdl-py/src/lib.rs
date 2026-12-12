//! PyO3 + rust-numpy Python bindings for `rtgeomdl-core`.

mod basis_py;

use basis_py::{as_c_slice_1d, as_c_slice_2d, to_py_err};
use numpy::ndarray::Array2;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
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
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
