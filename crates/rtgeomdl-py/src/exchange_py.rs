use crate::convert::{
    as_c_slice_1d, as_c_slice_2d, opt_c_slice_1d, to_py_err, vec_to_pyarray2,
};
use crate::curve_py::PyNurbsCurve;
use crate::surface_py::PyNurbsSurface;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rtgeomdl_core::{
    bezier_to_power_matrix as core_bezier_to_power_matrix,
    bspline_to_piecewise_power as core_bspline_to_piecewise_power,
    canonicalize_curve_for_exchange as core_canonicalize_curve_for_exchange,
    canonicalize_surface_for_exchange as core_canonicalize_surface_for_exchange,
    constrained_modify as core_constrained_modify,
    modify_two_weights as core_modify_two_weights, modify_weight as core_modify_weight,
    piecewise_power_to_bspline as core_piecewise_power_to_bspline,
    power_to_bezier_matrix as core_power_to_bezier_matrix,
    reposition_point as core_reposition_point, CurveConstraint,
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
        let shape = coeffs.shape();
        let dim = shape[1];
        let coeff_slice = as_c_slice_2d(&coeffs, "coeffs")?;
        let w_vec = opt_c_slice_1d(weight_coeffs.as_ref(), "weight_coeffs")?.map(|s| s.to_vec());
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

#[pyfunction]
fn bezier_to_power_matrix<'py>(
    py: Python<'py>,
    degree: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let n = degree + 1;
    let mat = core_bezier_to_power_matrix(degree);
    vec_to_pyarray2(py, n, n, mat)
}

#[pyfunction]
fn power_to_bezier_matrix<'py>(
    py: Python<'py>,
    degree: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let n = degree + 1;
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

#[pyfunction]
fn reposition_point(
    curve: &PyNurbsCurve,
    u: f64,
    ctrlpt_index: usize,
    target: PyReadonlyArray1<'_, f64>,
) -> PyResult<PyNurbsCurve> {
    let target_slice = as_c_slice_1d(&target, "target")?;
    let inner = core_reposition_point(curve.as_core(), u, ctrlpt_index, target_slice)
        .map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(inner))
}

#[pyfunction]
fn modify_weight(
    curve: &PyNurbsCurve,
    u: f64,
    ctrlpt_index: usize,
    alpha: f64,
) -> PyResult<PyNurbsCurve> {
    let inner = core_modify_weight(curve.as_core(), u, ctrlpt_index, alpha).map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(inner))
}

#[pyfunction]
fn modify_two_weights(
    curve: &PyNurbsCurve,
    u: f64,
    first_index: usize,
    beta: f64,
) -> PyResult<PyNurbsCurve> {
    let inner = core_modify_two_weights(curve.as_core(), u, first_index, beta).map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(inner))
}

#[pyfunction]
#[pyo3(signature = (curve, point_constraints = None, deriv_constraints = None))]
fn constrained_modify(
    py: Python<'_>,
    curve: &PyNurbsCurve,
    point_constraints: Option<Vec<(f64, PyReadonlyArray1<'_, f64>)>>,
    deriv_constraints: Option<Vec<(f64, PyReadonlyArray1<'_, f64>)>>,
) -> PyResult<PyNurbsCurve> {
    let mut constraints = Vec::new();
    if let Some(pcs) = point_constraints {
        for (u, arr) in pcs {
            let coords = as_c_slice_1d(&arr, "point_constraint")?.to_vec();
            constraints.push(CurveConstraint::Point { param: u, coords });
        }
    }
    if let Some(dcs) = deriv_constraints {
        for (u, arr) in dcs {
            let deriv = as_c_slice_1d(&arr, "deriv_constraint")?.to_vec();
            constraints.push(CurveConstraint::FirstDeriv { param: u, deriv });
        }
    }
    let inner = py
        .detach(|| core_constrained_modify(curve.as_core(), &constraints))
        .map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(inner))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPowerBasisSegment>()?;
    m.add_function(wrap_pyfunction!(bezier_to_power_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(power_to_bezier_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(bspline_to_piecewise_power, m)?)?;
    m.add_function(wrap_pyfunction!(piecewise_power_to_bspline, m)?)?;
    m.add_function(wrap_pyfunction!(canonicalize_curve_for_exchange, m)?)?;
    m.add_function(wrap_pyfunction!(canonicalize_surface_for_exchange, m)?)?;
    m.add_function(wrap_pyfunction!(reposition_point, m)?)?;
    m.add_function(wrap_pyfunction!(modify_weight, m)?)?;
    m.add_function(wrap_pyfunction!(modify_two_weights, m)?)?;
    m.add_function(wrap_pyfunction!(constrained_modify, m)?)?;
    Ok(())
}
