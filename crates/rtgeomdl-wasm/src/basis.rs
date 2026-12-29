use crate::WasmNurbsCurve;
use rtgeomdl_core as core_api;
use wasm_bindgen::prelude::*;

#[wasm_bindgen(js_name = findSpan)]
pub fn find_span(n: usize, degree: usize, u: f64, knots: &[f64]) -> Result<usize, JsError> {
    Ok(core_api::find_span(n, degree, u, knots)?)
}

#[wasm_bindgen(js_name = basisFuns)]
pub fn basis_funs(span: usize, u: f64, degree: usize, knots: &[f64]) -> Result<Vec<f64>, JsError> {
    Ok(core_api::basis_funs(span, u, degree, knots)?)
}

#[wasm_bindgen(js_name = dersBasisFuns)]
pub fn ders_basis_funs(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
) -> Result<Vec<f64>, JsError> {
    Ok(core_api::ders_basis_funs(span, u, degree, order, knots)?)
}

#[wasm_bindgen(js_name = generateUniformKnots)]
pub fn generate_uniform_knots(degree: usize, num_ctrlpts: usize) -> Result<Vec<f64>, JsError> {
    Ok(core_api::generate_uniform(degree, num_ctrlpts)?)
}

#[wasm_bindgen(js_name = grevilleAbscissae)]
pub fn greville_abscissae(degree: usize, knots: &[f64]) -> Result<Vec<f64>, JsError> {
    Ok(core_api::greville_abscissae(degree, knots)?)
}

#[wasm_bindgen(js_name = uniqueKnotsAndMults)]
pub fn unique_knots_and_mults(knots: &[f64]) -> Result<Vec<f64>, JsError> {
    Ok(crate::ops::knot_pairs(knots)?)
}

#[wasm_bindgen(js_name = makeNurbsCircle)]
pub fn make_nurbs_circle(
    center: &[f64],
    x_axis: &[f64],
    y_axis: &[f64],
    radius: f64,
    theta_start: f64,
    theta_end: f64,
) -> Result<WasmNurbsCurve, JsError> {
    Ok(WasmNurbsCurve(core_api::make_nurbs_circle(
        center,
        x_axis,
        y_axis,
        radius,
        theta_start,
        theta_end,
    )?))
}
