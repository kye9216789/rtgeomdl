use crate::convert::{freeze_array, vec_to_pyarray2};
use numpy::{PyArray1, PyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rtgeomdl_core::{
    BatchSurfaceProjection as CoreBatchSurfaceProjection,
    SurfaceCurvature as CoreSurfaceCurvature,
    SurfaceProjectionResult as CoreSurfaceProjectionResult,
    SurfaceTangentInversion as CoreSurfaceTangentInversion, TriangleMesh as CoreTriangleMesh,
};

#[pyclass(name = "SurfaceCurvature", module = "rtgeomdl._core", frozen)]
pub struct PySurfaceCurvature {
    inner: CoreSurfaceCurvature,
}

impl PySurfaceCurvature {
    pub(crate) fn from_core(inner: CoreSurfaceCurvature) -> Self {
        Self { inner }
    }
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

impl PySurfaceTangentInversion {
    pub(crate) fn from_core(inner: CoreSurfaceTangentInversion) -> Self {
        Self { inner }
    }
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
    pub(crate) fn from_core(py: Python<'_>, res: CoreSurfaceProjectionResult) -> PyResult<Self> {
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
    pub(crate) fn from_core(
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

#[pyclass(name = "TriangleMesh", module = "rtgeomdl._core", frozen)]
pub struct PyTriangleMesh {
    vertices: Py<PyArray2<f64>>,
    normals: Py<PyArray2<f64>>,
    uvs: Py<PyArray2<f64>>,
    faces: Py<PyArray2<u32>>,
    num_vertices: usize,
    num_faces: usize,
}

impl PyTriangleMesh {
    pub(crate) fn from_core(py: Python<'_>, mesh: CoreTriangleMesh) -> PyResult<Self> {
        let num_vertices = mesh.vertices.len() / mesh.dim;
        let num_faces = mesh.faces.len() / 3;
        Ok(Self {
            vertices: freeze_array(vec_to_pyarray2(py, num_vertices, mesh.dim, mesh.vertices)?)?,
            normals: freeze_array(vec_to_pyarray2(py, num_vertices, 3, mesh.normals)?)?,
            uvs: freeze_array(vec_to_pyarray2(py, num_vertices, 2, mesh.uvs)?)?,
            faces: freeze_array(vec_to_pyarray2(py, num_faces, 3, mesh.faces)?)?,
            num_vertices,
            num_faces,
        })
    }
}

#[pymethods]
impl PyTriangleMesh {
    #[getter]
    fn vertices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.vertices.bind(py).clone()
    }

    #[getter]
    fn normals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.normals.bind(py).clone()
    }

    #[getter]
    fn uvs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.uvs.bind(py).clone()
    }

    #[getter]
    fn faces<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<u32>> {
        self.faces.bind(py).clone()
    }

    #[getter]
    fn num_vertices(&self) -> usize {
        self.num_vertices
    }

    #[getter]
    fn num_faces(&self) -> usize {
        self.num_faces
    }

    fn __repr__(&self) -> String {
        format!(
            "TriangleMesh(vertices={}, faces={})",
            self.num_vertices, self.num_faces
        )
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySurfaceCurvature>()?;
    m.add_class::<PySurfaceTangentInversion>()?;
    m.add_class::<PySurfaceProjectionResult>()?;
    m.add_class::<PyBatchSurfaceProjection>()?;
    m.add_class::<PyTriangleMesh>()?;
    Ok(())
}
