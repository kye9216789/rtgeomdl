use crate::convert::{as_c_slice_1d, to_py_err};
use crate::curve_py::PyNurbsCurve;
use crate::surface_py::PyNurbsSurface;
use numpy::PyReadonlyArray1;
use pyo3::prelude::*;
use rtgeomdl_core::{
    bend_curve as core_bend_curve, bend_surface as core_bend_surface,
    constrained_modify as core_constrained_modify,
    constrained_modify_surface as core_constrained_modify_surface,
    flatten_curve_to_plane as core_flatten_curve_to_plane,
    flatten_surface_to_plane as core_flatten_surface_to_plane,
    modify_surface_weight as core_modify_surface_weight,
    modify_two_weights as core_modify_two_weights, modify_weight as core_modify_weight,
    reposition_point as core_reposition_point,
    reposition_surface_point as core_reposition_surface_point, warp_curve as core_warp_curve,
    warp_surface as core_warp_surface, CurveConstraint, SurfaceConstraint,
};

type SurfaceConstraintArg<'py> = (f64, f64, usize, usize, PyReadonlyArray1<'py, f64>);

#[pyfunction]
pub(crate) fn reposition_point(
    py: Python<'_>,
    curve: &PyNurbsCurve,
    u: f64,
    ctrlpt_index: usize,
    target: PyReadonlyArray1<'_, f64>,
) -> PyResult<PyNurbsCurve> {
    let target_slice = as_c_slice_1d(&target, "target")?;
    let core_curve = curve.as_core();
    let inner = py
        .detach(|| core_reposition_point(core_curve, u, ctrlpt_index, target_slice))
        .map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(inner))
}

#[pyfunction]
pub(crate) fn modify_weight(
    py: Python<'_>,
    curve: &PyNurbsCurve,
    u: f64,
    ctrlpt_index: usize,
    alpha: f64,
) -> PyResult<PyNurbsCurve> {
    let core_curve = curve.as_core();
    let inner = py
        .detach(|| core_modify_weight(core_curve, u, ctrlpt_index, alpha))
        .map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(inner))
}

#[pyfunction]
pub(crate) fn modify_two_weights(
    py: Python<'_>,
    curve: &PyNurbsCurve,
    u: f64,
    first_index: usize,
    beta: f64,
) -> PyResult<PyNurbsCurve> {
    let core_curve = curve.as_core();
    let inner = py
        .detach(|| core_modify_two_weights(core_curve, u, first_index, beta))
        .map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(inner))
}

#[pyfunction]
#[pyo3(signature = (curve, point_constraints = None, deriv_constraints = None))]
pub(crate) fn constrained_modify(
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
    let core_curve = curve.as_core();
    let inner = py
        .detach(|| core_constrained_modify(core_curve, &constraints))
        .map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(inner))
}

#[pyfunction]
pub(crate) fn reposition_surface_point(
    py: Python<'_>,
    surface: &PyNurbsSurface,
    u: f64,
    v: f64,
    idx_u: usize,
    idx_v: usize,
    target: PyReadonlyArray1<'_, f64>,
) -> PyResult<PyNurbsSurface> {
    let target_slice = as_c_slice_1d(&target, "target")?;
    let core_surface = surface.as_core();
    let inner = py
        .detach(|| core_reposition_surface_point(core_surface, u, v, idx_u, idx_v, target_slice))
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(inner))
}

#[pyfunction]
pub(crate) fn modify_surface_weight(
    py: Python<'_>,
    surface: &PyNurbsSurface,
    u: f64,
    v: f64,
    idx_u: usize,
    idx_v: usize,
    alpha: f64,
) -> PyResult<PyNurbsSurface> {
    let core_surface = surface.as_core();
    let inner = py
        .detach(|| core_modify_surface_weight(core_surface, u, v, idx_u, idx_v, alpha))
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(inner))
}

#[pyfunction]
pub(crate) fn constrained_modify_surface(
    py: Python<'_>,
    surface: &PyNurbsSurface,
    constraints: Vec<SurfaceConstraintArg<'_>>,
) -> PyResult<PyNurbsSurface> {
    let mut core_constraints = Vec::with_capacity(constraints.len());
    for (u, v, order_u, order_v, arr) in constraints {
        let target = as_c_slice_1d(&arr, "constraint_target")?.to_vec();
        core_constraints.push(SurfaceConstraint {
            u,
            v,
            order_u,
            order_v,
            target,
        });
    }
    let core_surface = surface.as_core();
    let inner = py
        .detach(|| core_constrained_modify_surface(core_surface, &core_constraints))
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(inner))
}

#[pyfunction]
#[pyo3(signature = (curve, u_start, u_end, direction, distance, refine_knots_count = 0))]
pub(crate) fn warp_curve(
    py: Python<'_>,
    curve: &PyNurbsCurve,
    u_start: f64,
    u_end: f64,
    direction: PyReadonlyArray1<'_, f64>,
    distance: f64,
    refine_knots_count: usize,
) -> PyResult<PyNurbsCurve> {
    let dir_slice = as_c_slice_1d(&direction, "direction")?;
    let core_curve = curve.as_core();
    let inner = py
        .detach(|| {
            core_warp_curve(
                core_curve,
                u_start,
                u_end,
                dir_slice,
                distance,
                refine_knots_count,
            )
        })
        .map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(inner))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (surface, u_range, v_range, direction, distance, refine_u = 0, refine_v = 0))]
pub(crate) fn warp_surface(
    py: Python<'_>,
    surface: &PyNurbsSurface,
    u_range: (f64, f64),
    v_range: (f64, f64),
    direction: PyReadonlyArray1<'_, f64>,
    distance: f64,
    refine_u: usize,
    refine_v: usize,
) -> PyResult<PyNurbsSurface> {
    let dir_slice = as_c_slice_1d(&direction, "direction")?;
    let core_surface = surface.as_core();
    let inner = py
        .detach(|| {
            core_warp_surface(
                core_surface,
                u_range,
                v_range,
                dir_slice,
                distance,
                refine_u,
                refine_v,
            )
        })
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(inner))
}

#[pyfunction]
#[pyo3(signature = (curve, u_start, u_end, plane_origin, plane_normal, auto_refine = true))]
pub(crate) fn flatten_curve_to_plane(
    py: Python<'_>,
    curve: &PyNurbsCurve,
    u_start: f64,
    u_end: f64,
    plane_origin: PyReadonlyArray1<'_, f64>,
    plane_normal: PyReadonlyArray1<'_, f64>,
    auto_refine: bool,
) -> PyResult<PyNurbsCurve> {
    let origin_slice = as_c_slice_1d(&plane_origin, "plane_origin")?;
    let normal_slice = as_c_slice_1d(&plane_normal, "plane_normal")?;
    let core_curve = curve.as_core();
    let inner = py
        .detach(|| {
            core_flatten_curve_to_plane(
                core_curve,
                u_start,
                u_end,
                origin_slice,
                normal_slice,
                auto_refine,
            )
        })
        .map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(inner))
}

#[pyfunction]
#[pyo3(signature = (surface, u_range, v_range, plane_origin, plane_normal, auto_refine = true))]
pub(crate) fn flatten_surface_to_plane(
    py: Python<'_>,
    surface: &PyNurbsSurface,
    u_range: (f64, f64),
    v_range: (f64, f64),
    plane_origin: PyReadonlyArray1<'_, f64>,
    plane_normal: PyReadonlyArray1<'_, f64>,
    auto_refine: bool,
) -> PyResult<PyNurbsSurface> {
    let origin_slice = as_c_slice_1d(&plane_origin, "plane_origin")?;
    let normal_slice = as_c_slice_1d(&plane_normal, "plane_normal")?;
    let core_surface = surface.as_core();
    let inner = py
        .detach(|| {
            core_flatten_surface_to_plane(
                core_surface,
                u_range,
                v_range,
                origin_slice,
                normal_slice,
                auto_refine,
            )
        })
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(inner))
}

#[pyfunction]
#[pyo3(signature = (curve, u_start, u_end, attractor, factor, refine_knots_count = 0))]
pub(crate) fn bend_curve(
    py: Python<'_>,
    curve: &PyNurbsCurve,
    u_start: f64,
    u_end: f64,
    attractor: PyReadonlyArray1<'_, f64>,
    factor: f64,
    refine_knots_count: usize,
) -> PyResult<PyNurbsCurve> {
    let attr_slice = as_c_slice_1d(&attractor, "attractor")?;
    let core_curve = curve.as_core();
    let inner = py
        .detach(|| {
            core_bend_curve(
                core_curve,
                u_start,
                u_end,
                attr_slice,
                factor,
                refine_knots_count,
            )
        })
        .map_err(to_py_err)?;
    Ok(PyNurbsCurve::from_core(inner))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (surface, u_range, v_range, attractor, factor, refine_u = 0, refine_v = 0))]
pub(crate) fn bend_surface(
    py: Python<'_>,
    surface: &PyNurbsSurface,
    u_range: (f64, f64),
    v_range: (f64, f64),
    attractor: PyReadonlyArray1<'_, f64>,
    factor: f64,
    refine_u: usize,
    refine_v: usize,
) -> PyResult<PyNurbsSurface> {
    let attr_slice = as_c_slice_1d(&attractor, "attractor")?;
    let core_surface = surface.as_core();
    let inner = py
        .detach(|| {
            core_bend_surface(
                core_surface,
                u_range,
                v_range,
                attr_slice,
                factor,
                refine_u,
                refine_v,
            )
        })
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(inner))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(reposition_point, m)?)?;
    m.add_function(wrap_pyfunction!(modify_weight, m)?)?;
    m.add_function(wrap_pyfunction!(modify_two_weights, m)?)?;
    m.add_function(wrap_pyfunction!(constrained_modify, m)?)?;
    m.add_function(wrap_pyfunction!(reposition_surface_point, m)?)?;
    m.add_function(wrap_pyfunction!(modify_surface_weight, m)?)?;
    m.add_function(wrap_pyfunction!(constrained_modify_surface, m)?)?;
    m.add_function(wrap_pyfunction!(warp_curve, m)?)?;
    m.add_function(wrap_pyfunction!(warp_surface, m)?)?;
    m.add_function(wrap_pyfunction!(flatten_curve_to_plane, m)?)?;
    m.add_function(wrap_pyfunction!(flatten_surface_to_plane, m)?)?;
    m.add_function(wrap_pyfunction!(bend_curve, m)?)?;
    m.add_function(wrap_pyfunction!(bend_surface, m)?)?;
    Ok(())
}
