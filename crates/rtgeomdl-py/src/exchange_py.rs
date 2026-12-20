use crate::convert::{as_c_slice_2d, opt_c_slice_1d, to_py_err, vec_to_pyarray2};
use crate::curve_py::PyNurbsCurve;
use crate::surface_py::PyNurbsSurface;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rtgeomdl_core::{
    bezier_to_power_matrix as core_bezier_to_power_matrix,
    bspline_to_piecewise_power as core_bspline_to_piecewise_power,
    canonicalize_curve_for_exchange as core_canonicalize_curve_for_exchange,
    canonicalize_surface_for_exchange as core_canonicalize_surface_for_exchange,
    piecewise_power_to_bspline as core_piecewise_power_to_bspline,
    power_to_bezier_matrix as core_power_to_bezier_matrix,
    PowerBasisSegment as CorePowerBasisSegment,
};

#[pyclass(name = "PowerBasisSegment", module = "rtgeomdl._core", frozen)]
#[derive(Clone)]
pub struct PyPowerBasisSegment {
    pub(crate) inner: CorePowerBasisSegment,
}

#[pymethods]
impl PyPowerBasisSegment {
    #[new]
    #[pyo3(signature = (degree, u_start, u_end, coeffs, weight_coeffs = None, local_domain = true))]
    fn new(
        degree: usize,
        u_start: f64,
        u_end: f64,
        coeffs: PyReadonlyArray2<'_, f64>,
        weight_coeffs: Option<PyReadonlyArray1<'_, f64>>,
        local_domain: bool,
    ) -> PyResult<Self> {
        let n_terms = degree
            .checked_add(1)
            .ok_or_else(|| PyValueError::new_err("degree overflows usize"))?;
        let shape = coeffs.shape();
        let dim = shape[1];
        if dim == 0 {
            return Err(PyValueError::new_err("coeffs must have positive dimension"));
        }
        if shape[0] != n_terms {
            return Err(PyValueError::new_err(format!(
                "coeffs must have degree + 1 ({n_terms}) rows, got {}",
                shape[0]
            )));
        }
        if !u_start.is_finite() || !u_end.is_finite() || u_start >= u_end {
            return Err(PyValueError::new_err(
                "segment domain bounds must be finite with u_start < u_end",
            ));
        }
        let coeff_slice = as_c_slice_2d(&coeffs, "coeffs")?;
        if let Some((idx, &val)) = coeff_slice.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(PyValueError::new_err(format!(
                "non-finite value in coeffs at index {idx}: {val}"
            )));
        }
        let w_vec = match opt_c_slice_1d(weight_coeffs.as_ref(), "weight_coeffs")? {
            Some(ws) => {
                if ws.len() != n_terms {
                    return Err(PyValueError::new_err(format!(
                        "weight_coeffs must have length degree + 1 ({n_terms}), got {}",
                        ws.len()
                    )));
                }
                if let Some((idx, &val)) = ws.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                    return Err(PyValueError::new_err(format!(
                        "non-finite value in weight_coeffs at index {idx}: {val}"
                    )));
                }
                Some(ws.to_vec())
            }
            None => None,
        };
        Ok(Self {
            inner: CorePowerBasisSegment {
                degree,
                dim,
                u_start,
                u_end,
                local_domain,
                coeffs: coeff_slice.to_vec(),
                weight_coeffs: w_vec,
            },
        })
    }

    #[getter]
    fn degree(&self) -> usize {
        self.inner.degree
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim
    }

    #[getter]
    fn u_start(&self) -> f64 {
        self.inner.u_start
    }

    #[getter]
    fn u_end(&self) -> f64 {
        self.inner.u_end
    }

    #[getter]
    fn local_domain(&self) -> bool {
        self.inner.local_domain
    }

    #[getter]
    fn coeffs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec_to_pyarray2(
            py,
            self.inner.degree + 1,
            self.inner.dim,
            self.inner.coeffs.clone(),
        )
    }

    #[getter]
    fn weight_coeffs<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .weight_coeffs
            .as_ref()
            .map(|w| w.clone().into_pyarray(py))
    }

    fn eval<'py>(&self, py: Python<'py>, u: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let pt = self.inner.eval(u).map_err(to_py_err)?;
        Ok(pt.into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!(
            "PowerBasisSegment(degree={}, dim={}, domain=({}, {}), local_domain={}, rational={})",
            self.inner.degree,
            self.inner.dim,
            self.inner.u_start,
            self.inner.u_end,
            self.inner.local_domain,
            self.inner.weight_coeffs.is_some()
        )
    }
}

const MAX_POWER_BASIS_MATRIX_DEGREE: usize = 512;

fn checked_matrix_dim(degree: usize) -> PyResult<usize> {
    if degree > MAX_POWER_BASIS_MATRIX_DEGREE {
        return Err(PyValueError::new_err(format!(
            "degree {degree} exceeds maximum supported power-basis matrix degree {MAX_POWER_BASIS_MATRIX_DEGREE}"
        )));
    }
    degree
        .checked_add(1)
        .ok_or_else(|| PyValueError::new_err("degree overflows usize"))
}

#[pyfunction]
fn bezier_to_power_matrix<'py>(
    py: Python<'py>,
    degree: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let n = checked_matrix_dim(degree)?;
    let mat = core_bezier_to_power_matrix(degree);
    vec_to_pyarray2(py, n, n, mat)
}

#[pyfunction]
fn power_to_bezier_matrix<'py>(
    py: Python<'py>,
    degree: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let n = checked_matrix_dim(degree)?;
    let mat = core_power_to_bezier_matrix(degree);
    vec_to_pyarray2(py, n, n, mat)
}

#[pyfunction]
#[pyo3(signature = (curve, local_domain = true))]
fn bspline_to_piecewise_power(
    py: Python<'_>,
    curve: &PyNurbsCurve,
    local_domain: bool,
) -> PyResult<Vec<PyPowerBasisSegment>> {
    let segs = py
        .detach(|| core_bspline_to_piecewise_power(curve.as_core(), local_domain))
        .map_err(to_py_err)?;
    Ok(segs
        .into_iter()
        .map(|inner| PyPowerBasisSegment { inner })
        .collect())
}

#[pyfunction]
#[pyo3(signature = (segments, remove_tol = 1e-10))]
fn piecewise_power_to_bspline(
    py: Python<'_>,
    segments: Vec<PyRef<'_, PyPowerBasisSegment>>,
    remove_tol: f64,
) -> PyResult<PyNurbsCurve> {
    let core_segs: Vec<CorePowerBasisSegment> = segments.iter().map(|s| s.inner.clone()).collect();
    drop(segments);
    let inner = py
        .detach(|| core_piecewise_power_to_bspline(&core_segs, remove_tol))
        .map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(inner))
}

#[pyfunction]
#[pyo3(signature = (curve, knot_tol = 1e-12))]
fn canonicalize_curve_for_exchange(
    py: Python<'_>,
    curve: &PyNurbsCurve,
    knot_tol: f64,
) -> PyResult<PyNurbsCurve> {
    let inner = py
        .detach(|| core_canonicalize_curve_for_exchange(curve.as_core(), knot_tol))
        .map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(inner))
}

#[pyfunction]
#[pyo3(signature = (surface, knot_tol = 1e-12))]
fn canonicalize_surface_for_exchange(
    py: Python<'_>,
    surface: &PyNurbsSurface,
    knot_tol: f64,
) -> PyResult<PyNurbsSurface> {
    let inner = py
        .detach(|| core_canonicalize_surface_for_exchange(surface.as_core(), knot_tol))
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(inner))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPowerBasisSegment>()?;
    m.add_function(wrap_pyfunction!(bezier_to_power_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(power_to_bezier_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(bspline_to_piecewise_power, m)?)?;
    m.add_function(wrap_pyfunction!(piecewise_power_to_bspline, m)?)?;
    m.add_function(wrap_pyfunction!(canonicalize_curve_for_exchange, m)?)?;
    m.add_function(wrap_pyfunction!(canonicalize_surface_for_exchange, m)?)?;
    Ok(())
}
