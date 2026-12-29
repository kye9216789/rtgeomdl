use crate::{
    ops, WasmSurfaceCurvature, WasmSurfaceCurvatureBatch, WasmSurfaceProjectionResult,
    WasmTriangleMesh,
};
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
        #[wasm_bindgen(unchecked_param_type = "number")] degree_u: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] degree_v: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] num_ctrlpts_u: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] num_ctrlpts_v: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] dim: JsValue,
        ctrlpts: Vec<f64>,
        knots_u: Vec<f64>,
        knots_v: Vec<f64>,
        weights: Option<Vec<f64>>,
    ) -> Result<Self, JsError> {
        let degree_u = crate::integer(degree_u, "degree_u")?;
        let degree_v = crate::integer(degree_v, "degree_v")?;
        let num_ctrlpts_u = crate::integer(num_ctrlpts_u, "num_ctrlpts_u")?;
        let num_ctrlpts_v = crate::integer(num_ctrlpts_v, "num_ctrlpts_v")?;
        let dim = crate::integer(dim, "dim")?;
        ops::basis_scratch(degree_u, 0)?;
        ops::basis_scratch(degree_v, 0)?;
        ops::output_len(ops::output_len(num_ctrlpts_u, num_ctrlpts_v)?, dim)?;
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

    pub fn eval(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] u: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] v: JsValue,
    ) -> Result<Vec<f64>, JsError> {
        let u = crate::number(u, "u")?;
        let v = crate::number(v, "v")?;
        Ok(self.0.eval(u, v)?)
    }

    #[wasm_bindgen(js_name = evalBatch)]
    pub fn eval_batch(&self, us: &[f64], vs: &[f64]) -> Result<Vec<f64>, JsError> {
        Ok(ops::surface_batch(&self.0, us, vs)?)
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
    pub fn eval_ders(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] u: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] v: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] order: JsValue,
    ) -> Result<Vec<f64>, JsError> {
        let u = crate::number(u, "u")?;
        let v = crate::number(v, "v")?;
        let order = crate::integer(order, "order")?;
        ops::surface_stride(&self.0, order)?;
        Ok(self.0.eval_ders(u, v, order)?)
    }

    #[wasm_bindgen(js_name = evalDersBatch)]
    pub fn eval_ders_batch(
        &self,
        us: &[f64],
        vs: &[f64],
        #[wasm_bindgen(unchecked_param_type = "number")] order: JsValue,
    ) -> Result<Float64Array, JsError> {
        let values = ops::surface_ders_batch(&self.0, us, vs, crate::integer(order, "order")?)?;
        Ok(Float64Array::from(values.as_slice()))
    }

    #[wasm_bindgen(js_name = evalDersGrid)]
    pub fn eval_ders_grid(
        &self,
        us: &[f64],
        vs: &[f64],
        #[wasm_bindgen(unchecked_param_type = "number")] order: JsValue,
    ) -> Result<Float64Array, JsError> {
        let values = ops::surface_ders_grid(&self.0, us, vs, crate::integer(order, "order")?)?;
        Ok(Float64Array::from(values.as_slice()))
    }

    pub fn normal(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] u: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] v: JsValue,
    ) -> Result<Vec<f64>, JsError> {
        let u = crate::number(u, "u")?;
        let v = crate::number(v, "v")?;
        Ok(self.0.normal(u, v)?.to_vec())
    }

    #[wasm_bindgen(js_name = normalBatch)]
    pub fn normal_batch(&self, us: &[f64], vs: &[f64]) -> Result<Vec<f64>, JsError> {
        ops::output_len(us.len(), 3)?;
        Ok(self.0.normal_batch(us, vs)?)
    }

    pub fn curvature(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] u: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] v: JsValue,
    ) -> Result<WasmSurfaceCurvature, JsError> {
        let u = crate::number(u, "u")?;
        let v = crate::number(v, "v")?;
        Ok(WasmSurfaceCurvature(self.0.curvature(u, v)?))
    }

    #[wasm_bindgen(js_name = curvatureBatch)]
    pub fn curvature_batch(
        &self,
        us: &[f64],
        vs: &[f64],
    ) -> Result<WasmSurfaceCurvatureBatch, JsError> {
        Ok(WasmSurfaceCurvatureBatch(ops::surface_curvature_batch(
            &self.0, us, vs,
        )?))
    }

    #[wasm_bindgen(js_name = curvatureGrid)]
    pub fn curvature_grid(
        &self,
        us: &[f64],
        vs: &[f64],
    ) -> Result<WasmSurfaceCurvatureBatch, JsError> {
        Ok(WasmSurfaceCurvatureBatch(ops::surface_curvature_grid(
            &self.0, us, vs,
        )?))
    }

    #[wasm_bindgen(js_name = tessellateUniform)]
    pub fn tessellate_uniform(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] nu: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] nv: JsValue,
    ) -> Result<WasmTriangleMesh, JsError> {
        let nu = crate::integer(nu, "nu")?;
        let nv = crate::integer(nv, "nv")?;
        ops::mesh_size(&self.0, Some((nu, nv)), 0)?;
        Ok(WasmTriangleMesh(self.0.tessellate_uniform(nu, nv)?))
    }

    #[wasm_bindgen(js_name = tessellateAdaptive)]
    pub fn tessellate_adaptive(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] chord_tol: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] max_depth: JsValue,
    ) -> Result<WasmTriangleMesh, JsError> {
        let chord_tol = crate::number(chord_tol, "chord_tol")?;
        let max_depth = crate::integer(max_depth, "max_depth")?;
        ops::mesh_size(&self.0, None, max_depth)?;
        Ok(WasmTriangleMesh(
            self.0.tessellate_adaptive(chord_tol, max_depth)?,
        ))
    }

    #[wasm_bindgen(js_name = projectPoint)]
    pub fn project_point(
        &self,
        target: &[f64],
        #[wasm_bindgen(unchecked_optional_param_type = "number")] init_u: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] init_v: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] max_iter: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] point_tol: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] cosine_tol: JsValue,
    ) -> Result<WasmSurfaceProjectionResult, JsError> {
        let init_u = crate::optional_number(init_u, "init_u")?;
        let init_v = crate::optional_number(init_v, "init_v")?;
        let max_iter = crate::optional_integer(max_iter, "max_iter")?;
        let point_tol = crate::optional_number(point_tol, "point_tol")?;
        let cosine_tol = crate::optional_number(cosine_tol, "cosine_tol")?;
        ops::surface_stride(&self.0, 2)?;
        ops::projection_grid(&self.0)?;
        let options = ops::surface_options(init_u, init_v, max_iter, point_tol, cosine_tol)?;
        Ok(WasmSurfaceProjectionResult(
            self.0.project_point(target, Some(options))?,
        ))
    }

    #[wasm_bindgen(js_name = projectPointLocal)]
    pub fn project_point_local(
        &self,
        target: &[f64],
        #[wasm_bindgen(unchecked_param_type = "number")] init_u: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] init_v: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] max_iter: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] point_tol: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] cosine_tol: JsValue,
    ) -> Result<WasmSurfaceProjectionResult, JsError> {
        let init_u = crate::number(init_u, "init_u")?;
        let init_v = crate::number(init_v, "init_v")?;
        let max_iter = crate::optional_integer(max_iter, "max_iter")?;
        let point_tol = crate::optional_number(point_tol, "point_tol")?;
        let cosine_tol = crate::optional_number(cosine_tol, "cosine_tol")?;
        ops::surface_stride(&self.0, 2)?;
        let options =
            ops::surface_options(Some(init_u), Some(init_v), max_iter, point_tol, cosine_tol)?;
        Ok(WasmSurfaceProjectionResult(
            self.0.project_point_local(target, options)?,
        ))
    }
}

#[wasm_bindgen(js_name = approximateSurface)]
#[allow(clippy::too_many_arguments)]
pub fn approximate_surface(
    points: &[f64],
    #[wasm_bindgen(unchecked_param_type = "number")] nu_pts: JsValue,
    #[wasm_bindgen(unchecked_param_type = "number")] nv_pts: JsValue,
    #[wasm_bindgen(unchecked_param_type = "number")] dim: JsValue,
    #[wasm_bindgen(unchecked_param_type = "number")] degree_u: JsValue,
    #[wasm_bindgen(unchecked_param_type = "number")] degree_v: JsValue,
    #[wasm_bindgen(unchecked_param_type = "number")] num_ctrlpts_u: JsValue,
    #[wasm_bindgen(unchecked_param_type = "number")] num_ctrlpts_v: JsValue,
    #[wasm_bindgen(unchecked_optional_param_type = "string")] method: JsValue,
    #[wasm_bindgen(unchecked_optional_param_type = "boolean")] pin_endpoints: JsValue,
    #[wasm_bindgen(unchecked_optional_param_type = "number")] smoothing_lambda: JsValue,
) -> Result<WasmNurbsSurface, JsError> {
    Ok(WasmNurbsSurface(ops::approximate_surface_op(
        points,
        [
            crate::integer(nu_pts, "nuPts")?,
            crate::integer(nv_pts, "nvPts")?,
        ],
        crate::integer(dim, "dim")?,
        [
            crate::integer(degree_u, "degreeU")?,
            crate::integer(degree_v, "degreeV")?,
        ],
        [
            crate::integer(num_ctrlpts_u, "numCtrlptsU")?,
            crate::integer(num_ctrlpts_v, "numCtrlptsV")?,
        ],
        crate::optional_string(method, "method")?.as_deref(),
        crate::optional_bool(pin_endpoints, "pinEndpoints")?,
        crate::optional_number(smoothing_lambda, "smoothingLambda")?,
    )?))
}
