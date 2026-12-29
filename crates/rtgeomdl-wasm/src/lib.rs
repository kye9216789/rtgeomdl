mod basis;
mod curve;
mod ops;
mod surface;

pub use basis::*;
pub use curve::WasmNurbsCurve;
pub use surface::WasmNurbsSurface;

use js_sys::{Float64Array, Uint32Array};
use rtgeomdl_core::{
    BatchProjection, ProjectionResult, SurfaceCurvature, SurfaceProjectionResult, TriangleMesh,
};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct WasmProjectionResult(ProjectionResult);

#[wasm_bindgen]
impl WasmProjectionResult {
    #[wasm_bindgen(getter)]
    pub fn u(&self) -> f64 {
        self.0.u
    }

    #[wasm_bindgen(getter)]
    pub fn distance(&self) -> f64 {
        self.0.distance
    }

    #[wasm_bindgen(getter)]
    pub fn iterations(&self) -> usize {
        self.0.iterations
    }

    #[wasm_bindgen(getter)]
    pub fn converged(&self) -> bool {
        self.0.converged
    }

    pub fn point(&self) -> Float64Array {
        Float64Array::from(self.0.point.as_slice())
    }
}

#[wasm_bindgen]
pub struct WasmBatchCurveProjection(BatchProjection);

#[wasm_bindgen]
impl WasmBatchCurveProjection {
    pub fn params(&self) -> Float64Array {
        Float64Array::from(self.0.params.as_slice())
    }

    pub fn points(&self) -> Float64Array {
        Float64Array::from(self.0.points.as_slice())
    }

    pub fn distances(&self) -> Float64Array {
        Float64Array::from(self.0.distances.as_slice())
    }

    pub fn iterations(&self) -> Vec<u32> {
        self.0.iterations.iter().map(|&n| n as u32).collect()
    }

    pub fn converged(&self) -> Vec<u32> {
        self.0.converged.iter().copied().map(u32::from).collect()
    }
}

#[wasm_bindgen]
pub struct WasmSurfaceProjectionResult(SurfaceProjectionResult);

#[wasm_bindgen]
impl WasmSurfaceProjectionResult {
    #[wasm_bindgen(getter)]
    pub fn u(&self) -> f64 {
        self.0.u
    }

    #[wasm_bindgen(getter)]
    pub fn v(&self) -> f64 {
        self.0.v
    }

    #[wasm_bindgen(getter)]
    pub fn distance(&self) -> f64 {
        self.0.distance
    }

    #[wasm_bindgen(getter)]
    pub fn iterations(&self) -> usize {
        self.0.iterations
    }

    #[wasm_bindgen(getter)]
    pub fn converged(&self) -> bool {
        self.0.converged
    }

    pub fn point(&self) -> Float64Array {
        Float64Array::from(self.0.point.as_slice())
    }
}

#[wasm_bindgen]
pub struct WasmSurfaceCurvature(SurfaceCurvature);

#[wasm_bindgen]
impl WasmSurfaceCurvature {
    #[wasm_bindgen(getter)]
    pub fn gaussian(&self) -> f64 {
        self.0.gaussian
    }

    #[wasm_bindgen(getter)]
    pub fn mean(&self) -> f64 {
        self.0.mean
    }

    #[wasm_bindgen(getter, js_name = principalMin)]
    pub fn principal_min(&self) -> f64 {
        self.0.principal_min
    }

    #[wasm_bindgen(getter, js_name = principalMax)]
    pub fn principal_max(&self) -> f64 {
        self.0.principal_max
    }

    #[wasm_bindgen(getter)]
    pub fn degenerate(&self) -> bool {
        self.0.degenerate
    }

    pub fn normal(&self) -> Float64Array {
        Float64Array::from(self.0.normal.as_slice())
    }
}

#[wasm_bindgen]
pub struct WasmTriangleMesh(TriangleMesh);

#[wasm_bindgen]
impl WasmTriangleMesh {
    #[wasm_bindgen(getter)]
    pub fn dim(&self) -> usize {
        self.0.dim
    }

    pub fn vertices(&self) -> Float64Array {
        Float64Array::from(self.0.vertices.as_slice())
    }

    pub fn normals(&self) -> Float64Array {
        Float64Array::from(self.0.normals.as_slice())
    }

    pub fn uvs(&self) -> Float64Array {
        Float64Array::from(self.0.uvs.as_slice())
    }

    pub fn faces(&self) -> Uint32Array {
        Uint32Array::from(self.0.faces.as_slice())
    }
}

fn number(value: JsValue, name: &str) -> Result<f64, JsError> {
    value
        .as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| JsError::new(&format!("{name} must be a finite number")))
}

fn integer(value: JsValue, name: &str) -> Result<usize, JsError> {
    Ok(ops::parse_usize_arg(number(value, name)?)?)
}

fn optional_number(value: JsValue, name: &str) -> Result<Option<f64>, JsError> {
    (!value.is_undefined())
        .then(|| number(value, name))
        .transpose()
}

fn optional_integer(value: JsValue, name: &str) -> Result<Option<usize>, JsError> {
    (!value.is_undefined())
        .then(|| integer(value, name))
        .transpose()
}

fn optional_string(value: JsValue, name: &str) -> Result<Option<String>, JsError> {
    if value.is_undefined() {
        return Ok(None);
    }
    value
        .as_string()
        .map(Some)
        .ok_or_else(|| JsError::new(&format!("{name} must be a string")))
}

fn optional_bool(value: JsValue, name: &str) -> Result<Option<bool>, JsError> {
    if value.is_undefined() {
        return Ok(None);
    }
    value
        .as_bool()
        .map(Some)
        .ok_or_else(|| JsError::new(&format!("{name} must be a boolean")))
}

#[wasm_bindgen]
pub struct WasmSurfaceCurvatureBatch(ops::SurfaceCurvatureBatch);

#[wasm_bindgen]
impl WasmSurfaceCurvatureBatch {
    #[wasm_bindgen(getter)]
    pub fn count(&self) -> usize {
        self.0.gaussian.len()
    }

    pub fn gaussian(&self) -> Float64Array {
        Float64Array::from(self.0.gaussian.as_slice())
    }

    pub fn mean(&self) -> Float64Array {
        Float64Array::from(self.0.mean.as_slice())
    }

    #[wasm_bindgen(js_name = principalMin)]
    pub fn principal_min(&self) -> Float64Array {
        Float64Array::from(self.0.principal_min.as_slice())
    }

    #[wasm_bindgen(js_name = principalMax)]
    pub fn principal_max(&self) -> Float64Array {
        Float64Array::from(self.0.principal_max.as_slice())
    }

    pub fn normals(&self) -> Float64Array {
        Float64Array::from(self.0.normals.as_slice())
    }

    pub fn degenerate(&self) -> Uint32Array {
        Uint32Array::from(self.0.degenerate.as_slice())
    }
}
