use crate::{ops, WasmBatchCurveProjection, WasmProjectionResult};
use js_sys::Float64Array;
use rtgeomdl_core::NurbsCurve;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct WasmNurbsCurve(pub(crate) NurbsCurve);

#[wasm_bindgen]
impl WasmNurbsCurve {
    #[wasm_bindgen(constructor)]
    pub fn new(
        #[wasm_bindgen(unchecked_param_type = "number")] degree: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] dim: JsValue,
        ctrlpts: Vec<f64>,
        knots: Vec<f64>,
        weights: Option<Vec<f64>>,
    ) -> Result<Self, JsError> {
        let degree = crate::integer(degree, "degree")?;
        let dim = crate::integer(dim, "dim")?;
        ops::basis_scratch(degree, 0)?;
        ops::output_len(2, dim)?;
        Ok(Self(NurbsCurve::new(degree, dim, ctrlpts, knots, weights)?))
    }

    #[wasm_bindgen(getter)]
    pub fn degree(&self) -> usize {
        self.0.degree()
    }

    #[wasm_bindgen(getter)]
    pub fn dim(&self) -> usize {
        self.0.dim()
    }

    #[wasm_bindgen(getter, js_name = numCtrlpts)]
    pub fn num_ctrlpts(&self) -> usize {
        self.0.num_ctrlpts()
    }

    #[wasm_bindgen(getter, js_name = isRational)]
    pub fn is_rational(&self) -> bool {
        self.0.is_rational()
    }

    #[wasm_bindgen(getter, js_name = isClamped)]
    pub fn is_clamped(&self) -> bool {
        self.0.is_clamped()
    }

    pub fn ctrlpts(&self) -> Float64Array {
        Float64Array::from(self.0.ctrlpts())
    }

    pub fn knots(&self) -> Float64Array {
        Float64Array::from(self.0.knots())
    }

    pub fn weights(&self) -> Option<Float64Array> {
        self.0.weights().map(Float64Array::from)
    }

    pub fn domain(&self) -> Vec<f64> {
        let (a, b) = self.0.domain();
        vec![a, b]
    }

    #[wasm_bindgen(js_name = hullAabb)]
    pub fn hull_aabb(&self) -> Vec<f64> {
        ops::bounds(self.0.hull_aabb())
    }

    pub fn eval(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] u: JsValue,
    ) -> Result<Vec<f64>, JsError> {
        let u = crate::number(u, "u")?;
        Ok(self.0.eval(u)?)
    }

    #[wasm_bindgen(js_name = evalBatch)]
    pub fn eval_batch(&self, us: &[f64]) -> Result<Vec<f64>, JsError> {
        Ok(ops::curve_batch(&self.0, us)?)
    }

    #[wasm_bindgen(js_name = evalBatchInto)]
    pub fn eval_batch_into(&self, us: &[f64], out: &mut [f64]) -> Result<(), JsError> {
        Ok(ops::curve_batch_into(&self.0, us, out)?)
    }

    #[wasm_bindgen(js_name = evalDers)]
    pub fn eval_ders(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] u: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] order: JsValue,
    ) -> Result<Vec<f64>, JsError> {
        let u = crate::number(u, "u")?;
        let order = crate::integer(order, "order")?;
        ops::curve_stride(&self.0, order)?;
        Ok(self.0.eval_ders(u, order)?)
    }

    #[wasm_bindgen(js_name = evalDersBatch)]
    pub fn eval_ders_batch(
        &self,
        us: &[f64],
        #[wasm_bindgen(unchecked_param_type = "number")] order: JsValue,
    ) -> Result<Vec<f64>, JsError> {
        let order = crate::integer(order, "order")?;
        Ok(ops::curve_ders_batch(&self.0, us, order)?)
    }

    pub fn tangent(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] u: JsValue,
    ) -> Result<Vec<f64>, JsError> {
        let u = crate::number(u, "u")?;
        ops::curve_stride(&self.0, 1)?;
        Ok(self.0.tangent(u)?)
    }

    #[wasm_bindgen(js_name = tangentBatch)]
    pub fn tangent_batch(&self, us: &[f64]) -> Result<Vec<f64>, JsError> {
        ops::output_len(us.len(), self.0.dim())?;
        ops::curve_geometry(&self.0, 1, false)?;
        Ok(self.0.tangent_batch(us)?)
    }

    pub fn curvature(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] u: JsValue,
    ) -> Result<f64, JsError> {
        let u = crate::number(u, "u")?;
        ops::curve_stride(&self.0, 2)?;
        Ok(self.0.curvature(u)?)
    }

    #[wasm_bindgen(js_name = curvatureBatch)]
    pub fn curvature_batch(&self, us: &[f64]) -> Result<Vec<f64>, JsError> {
        ops::output_len(us.len(), 1)?;
        ops::curve_geometry(&self.0, 2, false)?;
        Ok(self.0.curvature_batch(us)?)
    }

    #[wasm_bindgen(js_name = signedCurvature2d)]
    pub fn signed_curvature_2d(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] u: JsValue,
    ) -> Result<f64, JsError> {
        let u = crate::number(u, "u")?;
        Ok(self.0.signed_curvature_2d(u)?)
    }

    #[wasm_bindgen(js_name = arcLength)]
    pub fn arc_length(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] u0: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] u1: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] tol: JsValue,
    ) -> Result<f64, JsError> {
        let u0 = crate::number(u0, "u0")?;
        let u1 = crate::number(u1, "u1")?;
        let tol = crate::number(tol, "tol")?;
        ops::curve_geometry(&self.0, 1, false)?;
        Ok(self.0.arc_length(u0, u1, tol)?)
    }

    #[wasm_bindgen(js_name = totalArcLength)]
    pub fn total_arc_length(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] tol: JsValue,
    ) -> Result<f64, JsError> {
        let tol = crate::number(tol, "tol")?;
        ops::curve_geometry(&self.0, 1, false)?;
        Ok(self.0.total_arc_length(tol)?)
    }

    #[wasm_bindgen(js_name = resampleArcLength)]
    pub fn resample_arc_length(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] num_samples: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] tol: JsValue,
    ) -> Result<Vec<f64>, JsError> {
        let num_samples = crate::integer(num_samples, "num_samples")?;
        let tol = crate::number(tol, "tol")?;
        Ok(ops::resample(&self.0, num_samples, tol)?)
    }

    #[wasm_bindgen(js_name = projectPoint)]
    pub fn project_point(
        &self,
        target: &[f64],
        #[wasm_bindgen(unchecked_optional_param_type = "number")] init_u: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] max_iter: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] point_tol: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] cosine_tol: JsValue,
    ) -> Result<WasmProjectionResult, JsError> {
        let init_u = crate::optional_number(init_u, "init_u")?;
        let max_iter = crate::optional_integer(max_iter, "max_iter")?;
        let point_tol = crate::optional_number(point_tol, "point_tol")?;
        let cosine_tol = crate::optional_number(cosine_tol, "cosine_tol")?;
        ops::curve_geometry(&self.0, 2, true)?;
        let options = ops::curve_options(max_iter, point_tol, cosine_tol);
        Ok(WasmProjectionResult(self.0.project_point(
            target,
            init_u,
            Some(options),
        )?))
    }

    #[wasm_bindgen(js_name = projectPointsBatch)]
    pub fn project_points_batch(
        &self,
        targets: &[f64],
        init_us: Option<Vec<f64>>,
    ) -> Result<WasmBatchCurveProjection, JsError> {
        ops::output_len(targets.len(), 1)?;
        ops::curve_geometry(&self.0, 2, true)?;
        Ok(WasmBatchCurveProjection(self.0.project_points_batch(
            targets,
            init_us.as_deref(),
            None,
        )?))
    }
}
