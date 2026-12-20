use crate::convert::{as_c_slice_1d, opt_c_slice_1d, opt_c_slice_2d, to_py_err};
use crate::curve_py::PyNurbsCurve;
use crate::query_py::{aabb_bounds_scale, default_relative_tol};
use crate::surface_py::PyNurbsSurface;
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rtgeomdl_core::{
    loft_curves as core_loft_curves, make_bilinear_surface as core_make_bilinear_surface,
    make_coons_surface as core_make_coons_surface,
    make_extruded_surface as core_make_extruded_surface,
    make_gordon_surface as core_make_gordon_surface,
    make_revolved_surface as core_make_revolved_surface,
    make_ruled_surface as core_make_ruled_surface,
    make_spherical_triangle as core_make_spherical_triangle,
    make_sweep_surface_interp as core_make_sweep_surface_interp,
    make_sweep_surface_noninterp as core_make_sweep_surface_noninterp,
    make_sweep_surface_translational as core_make_sweep_surface_translational,
    make_swung_surface as core_make_swung_surface,
    scale_surface_nonuniform as core_scale_surface_nonuniform,
    CoonsSurfaceResult as CoreCoonsSurfaceResult, NurbsCurve as CoreNurbsCurve, SweepFrameMode,
};

#[pyclass(name = "CoonsSurfaceResult", module = "rtgeomdl._core", frozen)]
pub struct PyCoonsSurfaceResult {
    surface: Py<PyNurbsSurface>,
    max_corner_twist_mismatch: f64,
}

impl PyCoonsSurfaceResult {
    pub(crate) fn from_core(py: Python<'_>, res: CoreCoonsSurfaceResult) -> PyResult<Self> {
        let surface = Py::new(py, PyNurbsSurface::from_core(res.surface))?;
        Ok(Self {
            surface,
            max_corner_twist_mismatch: res.max_corner_twist_mismatch,
        })
    }
}

#[pymethods]
impl PyCoonsSurfaceResult {
    #[getter]
    fn surface<'py>(&self, py: Python<'py>) -> Bound<'py, PyNurbsSurface> {
        self.surface.bind(py).clone()
    }

    #[getter]
    fn max_corner_twist_mismatch(&self) -> f64 {
        self.max_corner_twist_mismatch
    }

    fn __repr__(&self) -> String {
        format!(
            "CoonsSurfaceResult(max_corner_twist_mismatch={})",
            self.max_corner_twist_mismatch
        )
    }
}

fn parse_sweep_frame_mode(mode: &str) -> PyResult<SweepFrameMode> {
    match mode.to_ascii_lowercase().as_str() {
        "rmf" | "rotation_minimizing" => Ok(SweepFrameMode::RotationMinimizing),
        "frenet" => Ok(SweepFrameMode::Frenet),
        _ => Err(PyValueError::new_err(format!(
            "invalid sweep frame mode '{mode}': expected 'rmf', 'rotation_minimizing', or 'frenet'"
        ))),
    }
}

#[pyfunction]
pub(crate) fn make_bilinear_surface(
    py: Python<'_>,
    p00: PyReadonlyArray1<'_, f64>,
    p10: PyReadonlyArray1<'_, f64>,
    p01: PyReadonlyArray1<'_, f64>,
    p11: PyReadonlyArray1<'_, f64>,
) -> PyResult<PyNurbsSurface> {
    let p00_s = as_c_slice_1d(&p00, "p00")?;
    let p10_s = as_c_slice_1d(&p10, "p10")?;
    let p01_s = as_c_slice_1d(&p01, "p01")?;
    let p11_s = as_c_slice_1d(&p11, "p11")?;
    let inner = py
        .detach(|| core_make_bilinear_surface(p00_s, p10_s, p01_s, p11_s))
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(inner))
}

#[pyfunction]
#[pyo3(signature = (profile, direction, distance = 1.0))]
pub(crate) fn make_extruded_surface(
    py: Python<'_>,
    profile: &PyNurbsCurve,
    direction: PyReadonlyArray1<'_, f64>,
    distance: f64,
) -> PyResult<PyNurbsSurface> {
    let dir_s = as_c_slice_1d(&direction, "direction")?;
    let core_profile = profile.as_core();
    let inner = py
        .detach(|| core_make_extruded_surface(core_profile, dir_s, distance))
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(inner))
}

#[pyfunction]
pub(crate) fn make_ruled_surface(
    py: Python<'_>,
    curve0: &PyNurbsCurve,
    curve1: &PyNurbsCurve,
) -> PyResult<PyNurbsSurface> {
    let c0 = curve0.as_core();
    let c1 = curve1.as_core();
    let inner = py
        .detach(|| core_make_ruled_surface(c0, c1))
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(inner))
}

#[pyfunction]
#[pyo3(signature = (profile, axis_origin, axis_dir, angle = std::f64::consts::TAU))]
pub(crate) fn make_revolved_surface(
    py: Python<'_>,
    profile: &PyNurbsCurve,
    axis_origin: PyReadonlyArray1<'_, f64>,
    axis_dir: PyReadonlyArray1<'_, f64>,
    angle: f64,
) -> PyResult<PyNurbsSurface> {
    let origin_s = as_c_slice_1d(&axis_origin, "axis_origin")?;
    let dir_s = as_c_slice_1d(&axis_dir, "axis_dir")?;
    let core_profile = profile.as_core();
    let inner = py
        .detach(|| core_make_revolved_surface(core_profile, origin_s, dir_s, angle))
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(inner))
}

#[pyfunction]
pub(crate) fn make_spherical_triangle(
    py: Python<'_>,
    center: PyReadonlyArray1<'_, f64>,
    radius: f64,
    dir_a: PyReadonlyArray1<'_, f64>,
    dir_b: PyReadonlyArray1<'_, f64>,
    dir_c: PyReadonlyArray1<'_, f64>,
) -> PyResult<PyNurbsSurface> {
    let center_s = as_c_slice_1d(&center, "center")?;
    let a_s = as_c_slice_1d(&dir_a, "dir_a")?;
    let b_s = as_c_slice_1d(&dir_b, "dir_b")?;
    let c_s = as_c_slice_1d(&dir_c, "dir_c")?;
    let inner = py
        .detach(|| core_make_spherical_triangle(center_s, radius, a_s, b_s, c_s))
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(inner))
}

#[pyfunction]
#[pyo3(signature = (surface, center, scales, frame = None))]
pub(crate) fn scale_surface_nonuniform(
    py: Python<'_>,
    surface: &PyNurbsSurface,
    center: PyReadonlyArray1<'_, f64>,
    scales: PyReadonlyArray1<'_, f64>,
    frame: Option<PyReadonlyArray2<'_, f64>>,
) -> PyResult<PyNurbsSurface> {
    let center_s = as_c_slice_1d(&center, "center")?;
    let scales_s = as_c_slice_1d(&scales, "scales")?;
    let dim = surface.as_core().dim();
    if let Some(ref f) = frame {
        let shape = f.shape();
        if shape[0] != dim || shape[1] != dim {
            return Err(PyValueError::new_err(format!(
                "frame must have shape ({dim}, {dim}), got ({}, {})",
                shape[0], shape[1]
            )));
        }
    }
    let frame_s = opt_c_slice_2d(frame.as_ref(), "frame")?;
    let core_surface = surface.as_core();
    let inner = py
        .detach(|| core_scale_surface_nonuniform(core_surface, center_s, scales_s, frame_s))
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(inner))
}

#[pyfunction]
#[pyo3(signature = (profile, trajectory, alpha = 1.0))]
pub(crate) fn make_swung_surface(
    py: Python<'_>,
    profile: &PyNurbsCurve,
    trajectory: &PyNurbsCurve,
    alpha: f64,
) -> PyResult<PyNurbsSurface> {
    let core_profile = profile.as_core();
    let core_traj = trajectory.as_core();
    let inner = py
        .detach(|| core_make_swung_surface(core_profile, core_traj, alpha))
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(inner))
}

#[pyfunction]
#[pyo3(signature = (sections, degree_v = 3, v_params = None))]
pub(crate) fn loft_curves(
    py: Python<'_>,
    sections: Vec<PyRef<'_, PyNurbsCurve>>,
    degree_v: usize,
    v_params: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<PyNurbsSurface> {
    let core_sections: Vec<CoreNurbsCurve> =
        sections.iter().map(|c| c.as_core().clone()).collect();
    drop(sections);
    let v_slice = opt_c_slice_1d(v_params.as_ref(), "v_params")?;
    let inner = py
        .detach(|| core_loft_curves(&core_sections, degree_v, v_slice))
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(inner))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (section, trajectory, num_sections = 16, degree_v = 3, frame_mode = "rmf", scales = None))]
pub(crate) fn make_sweep_surface_interp(
    py: Python<'_>,
    section: &PyNurbsCurve,
    trajectory: &PyNurbsCurve,
    num_sections: usize,
    degree_v: usize,
    frame_mode: &str,
    scales: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<PyNurbsSurface> {
    let mode = parse_sweep_frame_mode(frame_mode)?;
    let scales_s = opt_c_slice_1d(scales.as_ref(), "scales")?;
    let core_section = section.as_core();
    let core_traj = trajectory.as_core();
    let inner = py
        .detach(|| {
            core_make_sweep_surface_interp(
                core_section,
                core_traj,
                num_sections,
                degree_v,
                mode,
                scales_s,
            )
        })
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(inner))
}

#[pyfunction]
#[pyo3(signature = (section, trajectory, ref_point = None))]
pub(crate) fn make_sweep_surface_translational(
    py: Python<'_>,
    section: &PyNurbsCurve,
    trajectory: &PyNurbsCurve,
    ref_point: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<PyNurbsSurface> {
    let ref_s = opt_c_slice_1d(ref_point.as_ref(), "ref_point")?;
    let core_section = section.as_core();
    let core_traj = trajectory.as_core();
    let inner = py
        .detach(|| core_make_sweep_surface_translational(core_section, core_traj, ref_s))
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(inner))
}

#[pyfunction]
#[pyo3(signature = (section, trajectory, num_frames = 16, frame_mode = "rmf", scales = None))]
pub(crate) fn make_sweep_surface_noninterp(
    py: Python<'_>,
    section: &PyNurbsCurve,
    trajectory: &PyNurbsCurve,
    num_frames: usize,
    frame_mode: &str,
    scales: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<PyNurbsSurface> {
    let mode = parse_sweep_frame_mode(frame_mode)?;
    let scales_s = opt_c_slice_1d(scales.as_ref(), "scales")?;
    let core_section = section.as_core();
    let core_traj = trajectory.as_core();
    let inner = py
        .detach(|| {
            core_make_sweep_surface_noninterp(core_section, core_traj, num_frames, mode, scales_s)
        })
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(inner))
}

fn curves_bbox_scale(curves: &[&CoreNurbsCurve]) -> f64 {
    let Some(first) = curves.first() else {
        return 0.0;
    };
    let dim = first.dim();
    let mut lo = vec![f64::INFINITY; dim];
    let mut hi = vec![f64::NEG_INFINITY; dim];
    for &c in curves {
        if c.dim() != dim {
            continue;
        }
        let aabb = c.hull_aabb();
        for d in 0..dim {
            if aabb.min[d] < lo[d] {
                lo[d] = aabb.min[d];
            }
            if aabb.max[d] > hi[d] {
                hi[d] = aabb.max[d];
            }
        }
    }
    aabb_bounds_scale(&lo, &hi)
}

#[pyfunction]
#[pyo3(signature = (c0, c1, d0, d1, corner_tol = None))]
pub(crate) fn make_coons_surface(
    py: Python<'_>,
    c0: &PyNurbsCurve,
    c1: &PyNurbsCurve,
    d0: &PyNurbsCurve,
    d1: &PyNurbsCurve,
    corner_tol: Option<f64>,
) -> PyResult<PyCoonsSurfaceResult> {
    let c0_c = c0.as_core();
    let c1_c = c1.as_core();
    let d0_c = d0.as_core();
    let d1_c = d1.as_core();
    let resolved_tol = corner_tol
        .unwrap_or_else(|| default_relative_tol(curves_bbox_scale(&[c0_c, c1_c, d0_c, d1_c]), 1e-9));
    let res = py
        .detach(|| core_make_coons_surface(c0_c, c1_c, d0_c, d1_c, resolved_tol))
        .map_err(to_py_err)?;
    PyCoonsSurfaceResult::from_core(py, res)
}

#[pyfunction]
#[pyo3(signature = (u_curves, v_curves, u_params, v_params, tol = None))]
pub(crate) fn make_gordon_surface(
    py: Python<'_>,
    u_curves: Vec<PyRef<'_, PyNurbsCurve>>,
    v_curves: Vec<PyRef<'_, PyNurbsCurve>>,
    u_params: PyReadonlyArray1<'_, f64>,
    v_params: PyReadonlyArray1<'_, f64>,
    tol: Option<f64>,
) -> PyResult<PyNurbsSurface> {
    let core_u: Vec<CoreNurbsCurve> = u_curves.iter().map(|c| c.as_core().clone()).collect();
    let core_v: Vec<CoreNurbsCurve> = v_curves.iter().map(|c| c.as_core().clone()).collect();
    drop(u_curves);
    drop(v_curves);
    let u_s = as_c_slice_1d(&u_params, "u_params")?;
    let v_s = as_c_slice_1d(&v_params, "v_params")?;
    let resolved_tol = tol.unwrap_or_else(|| {
        let refs: Vec<&CoreNurbsCurve> = core_u.iter().chain(core_v.iter()).collect();
        default_relative_tol(curves_bbox_scale(&refs), 1e-9)
    });
    let inner = py
        .detach(|| core_make_gordon_surface(&core_u, &core_v, u_s, v_s, resolved_tol))
        .map_err(to_py_err)?;
    Ok(PyNurbsSurface::from_core(inner))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCoonsSurfaceResult>()?;
    m.add_function(wrap_pyfunction!(make_bilinear_surface, m)?)?;
    m.add_function(wrap_pyfunction!(make_extruded_surface, m)?)?;
    m.add_function(wrap_pyfunction!(make_ruled_surface, m)?)?;
    m.add_function(wrap_pyfunction!(make_revolved_surface, m)?)?;
    m.add_function(wrap_pyfunction!(make_spherical_triangle, m)?)?;
    m.add_function(wrap_pyfunction!(scale_surface_nonuniform, m)?)?;
    m.add_function(wrap_pyfunction!(make_swung_surface, m)?)?;
    m.add_function(wrap_pyfunction!(loft_curves, m)?)?;
    m.add_function(wrap_pyfunction!(make_sweep_surface_interp, m)?)?;
    m.add_function(wrap_pyfunction!(make_sweep_surface_translational, m)?)?;
    m.add_function(wrap_pyfunction!(make_sweep_surface_noninterp, m)?)?;
    m.add_function(wrap_pyfunction!(make_coons_surface, m)?)?;
    m.add_function(wrap_pyfunction!(make_gordon_surface, m)?)?;
    Ok(())
}
