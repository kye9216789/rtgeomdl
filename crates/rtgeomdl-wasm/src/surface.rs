use crate::{ops, WasmSurfaceCurvature, WasmSurfaceProjectionResult, WasmTriangleMesh};
use js_sys::Float64Array;
use rtgeomdl_core::NurbsSurface;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct WasmNurbsSurface(NurbsSurface);

#[wasm_bindgen]
impl WasmNurbsSurface {
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        degree_u: usize,
        degree_v: usize,
        num_ctrlpts_u: usize,
        num_ctrlpts_v: usize,
        dim: usize,
        ctrlpts: Vec<f64>,
        knots_u: Vec<f64>,
        knots_v: Vec<f64>,
        weights: Option<Vec<f64>>,
    ) -> Result<Self, JsError> {
        Ok(Self(NurbsSurface::new(
            degree_u,
            degree_v,
            num_ctrlpts_u,
            num_ctrlpts_v,
            dim,
            ctrlpts,
            knots_u,
            knots_v,
            weights,
        )?))
    }

    #[wasm_bindgen(getter, js_name = degreeU)]
    pub fn degree_u(&self) -> usize {
        self.0.degree_u()
    }

    #[wasm_bindgen(getter, js_name = degreeV)]
    pub fn degree_v(&self) -> usize {
        self.0.degree_v()
    }

    #[wasm_bindgen(getter)]
    pub fn dim(&self) -> usize {
        self.0.dim()
    }

    #[wasm_bindgen(getter, js_name = numCtrlptsU)]
    pub fn num_ctrlpts_u(&self) -> usize {
        self.0.num_ctrlpts_u()
    }

    #[wasm_bindgen(getter, js_name = numCtrlptsV)]
    pub fn num_ctrlpts_v(&self) -> usize {
        self.0.num_ctrlpts_v()
    }

    #[wasm_bindgen(getter, js_name = isRational)]
    pub fn is_rational(&self) -> bool {
        self.0.is_rational()
    }

    pub fn ctrlpts(&self) -> Float64Array {
        Float64Array::from(self.0.ctrlpts())
    }

    #[wasm_bindgen(js_name = knotsU)]
    pub fn knots_u(&self) -> Float64Array {
        Float64Array::from(self.0.knots_u())
    }

    #[wasm_bindgen(js_name = knotsV)]
    pub fn knots_v(&self) -> Float64Array {
        Float64Array::from(self.0.knots_v())
    }

    pub fn weights(&self) -> Option<Float64Array> {
        self.0.weights().map(Float64Array::from)
    }

    #[wasm_bindgen(js_name = domainU)]
    pub fn domain_u(&self) -> Vec<f64> {
        let (a, b) = self.0.domain_u();
        vec![a, b]
    }

    #[wasm_bindgen(js_name = domainV)]
    pub fn domain_v(&self) -> Vec<f64> {
        let (a, b) = self.0.domain_v();
        vec![a, b]
    }

    #[wasm_bindgen(js_name = hullAabb)]
    pub fn hull_aabb(&self) -> Result<Vec<f64>, JsError> {
        Ok(ops::bounds(self.0.hull_aabb()?))
    }

    pub fn eval(&self, u: f64, v: f64) -> Result<Vec<f64>, JsError> {
        Ok(self.0.eval(u, v)?)
    }

    #[wasm_bindgen(js_name = evalBatch)]
    pub fn eval_batch(&self, us: &[f64], vs: &[f64]) -> Result<Vec<f64>, JsError> {
        Ok(self.0.eval_batch(us, vs)?)
    }

    #[wasm_bindgen(js_name = evalBatchInto)]
    pub fn eval_batch_into(&self, us: &[f64], vs: &[f64], out: &mut [f64]) -> Result<(), JsError> {
        Ok(ops::surface_batch_into(&self.0, us, vs, out)?)
    }

    #[wasm_bindgen(js_name = evalGrid)]
    pub fn eval_grid(&self, us: &[f64], vs: &[f64]) -> Result<Vec<f64>, JsError> {
        Ok(ops::surface_grid(&self.0, us, vs)?)
    }

    #[wasm_bindgen(js_name = evalDers)]
    pub fn eval_ders(&self, u: f64, v: f64, order: usize) -> Result<Vec<f64>, JsError> {
        Ok(self.0.eval_ders(u, v, order)?)
    }

    pub fn normal(&self, u: f64, v: f64) -> Result<Vec<f64>, JsError> {
        Ok(self.0.normal(u, v)?.to_vec())
    }

    #[wasm_bindgen(js_name = normalBatch)]
    pub fn normal_batch(&self, us: &[f64], vs: &[f64]) -> Result<Vec<f64>, JsError> {
        Ok(self.0.normal_batch(us, vs)?)
    }

    pub fn curvature(&self, u: f64, v: f64) -> Result<WasmSurfaceCurvature, JsError> {
        Ok(WasmSurfaceCurvature(self.0.curvature(u, v)?))
    }

    #[wasm_bindgen(js_name = tessellateUniform)]
    pub fn tessellate_uniform(&self, nu: usize, nv: usize) -> Result<WasmTriangleMesh, JsError> {
        Ok(WasmTriangleMesh(self.0.tessellate_uniform(nu, nv)?))
    }

    #[wasm_bindgen(js_name = tessellateAdaptive)]
    pub fn tessellate_adaptive(
        &self,
        chord_tol: f64,
        max_depth: usize,
    ) -> Result<WasmTriangleMesh, JsError> {
        Ok(WasmTriangleMesh(
            self.0.tessellate_adaptive(chord_tol, max_depth)?,
        ))
    }

    #[wasm_bindgen(js_name = projectPoint)]
    pub fn project_point(
        &self,
        target: &[f64],
        init_u: Option<f64>,
        init_v: Option<f64>,
        max_iter: Option<usize>,
        point_tol: Option<f64>,
        cosine_tol: Option<f64>,
    ) -> Result<WasmSurfaceProjectionResult, JsError> {
        let options = ops::surface_options(init_u, init_v, max_iter, point_tol, cosine_tol)?;
        Ok(WasmSurfaceProjectionResult(
            self.0.project_point(target, Some(options))?,
        ))
    }

    #[wasm_bindgen(js_name = projectPointLocal)]
    pub fn project_point_local(
        &self,
        target: &[f64],
        init_u: f64,
        init_v: f64,
        max_iter: Option<usize>,
        point_tol: Option<f64>,
        cosine_tol: Option<f64>,
    ) -> Result<WasmSurfaceProjectionResult, JsError> {
        let options =
            ops::surface_options(Some(init_u), Some(init_v), max_iter, point_tol, cosine_tol)?;
        Ok(WasmSurfaceProjectionResult(
            self.0.project_point_local(target, options)?,
        ))
    }
}
