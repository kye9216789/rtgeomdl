use crate::ops;
use crate::WasmNurbsCurve;
use rtgeomdl_core as core_api;
use wasm_bindgen::prelude::*;

#[wasm_bindgen(js_name = findSpan)]
pub fn find_span(
    #[wasm_bindgen(unchecked_param_type = "number")] n: JsValue,
    #[wasm_bindgen(unchecked_param_type = "number")] degree: JsValue,
    #[wasm_bindgen(unchecked_param_type = "number")] u: JsValue,
    knots: &[f64],
) -> Result<usize, JsError> {
    let n = crate::integer(n, "n")?;
    let degree = crate::integer(degree, "degree")?;
    let u = crate::number(u, "u")?;
    if n != ops::validate_knot_vector(knots, degree)? {
        return Err(JsError::new("n must be the last control point index"));
    }
    if !(knots[degree]..=knots[n + 1]).contains(&u) {
        return Err(JsError::new("u must lie in the knot domain"));
    }
    Ok(core_api::find_span(n, degree, u, knots)?)
}

#[wasm_bindgen(js_name = basisFuns)]
pub fn basis_funs(
    #[wasm_bindgen(unchecked_param_type = "number")] span: JsValue,
    #[wasm_bindgen(unchecked_param_type = "number")] u: JsValue,
    #[wasm_bindgen(unchecked_param_type = "number")] degree: JsValue,
    knots: &[f64],
) -> Result<Vec<f64>, JsError> {
    let span = crate::integer(span, "span")?;
    let u = crate::number(u, "u")?;
    let degree = crate::integer(degree, "degree")?;
    Ok(ops::basis_values(span, u, degree, None, knots)?)
}

#[wasm_bindgen(js_name = dersBasisFuns)]
pub fn ders_basis_funs(
    #[wasm_bindgen(unchecked_param_type = "number")] span: JsValue,
    #[wasm_bindgen(unchecked_param_type = "number")] u: JsValue,
    #[wasm_bindgen(unchecked_param_type = "number")] degree: JsValue,
    #[wasm_bindgen(unchecked_param_type = "number")] order: JsValue,
    knots: &[f64],
) -> Result<Vec<f64>, JsError> {
    let span = crate::integer(span, "span")?;
    let u = crate::number(u, "u")?;
    let degree = crate::integer(degree, "degree")?;
    let order = crate::integer(order, "order")?;
    Ok(ops::basis_values(span, u, degree, Some(order), knots)?)
}

#[wasm_bindgen(js_name = generateUniformKnots)]
pub fn generate_uniform_knots(
    #[wasm_bindgen(unchecked_param_type = "number")] degree: JsValue,
    #[wasm_bindgen(unchecked_param_type = "number")] num_ctrlpts: JsValue,
) -> Result<Vec<f64>, JsError> {
    let degree = crate::integer(degree, "degree")?;
    let num_ctrlpts = crate::integer(num_ctrlpts, "num_ctrlpts")?;
    ops::output_len(1, ops::width(degree)?.saturating_add(num_ctrlpts))?;
    Ok(core_api::generate_uniform(degree, num_ctrlpts)?)
}

#[wasm_bindgen(js_name = grevilleAbscissae)]
pub fn greville_abscissae(
    #[wasm_bindgen(unchecked_param_type = "number")] degree: JsValue,
    knots: &[f64],
) -> Result<Vec<f64>, JsError> {
    let degree = crate::integer(degree, "degree")?;
    let n = ops::validate_knot_vector(knots, degree)?;
    ops::output_len(1, n + 1)?;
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
    #[wasm_bindgen(unchecked_param_type = "number")] radius: JsValue,
    #[wasm_bindgen(unchecked_param_type = "number")] theta_start: JsValue,
    #[wasm_bindgen(unchecked_param_type = "number")] theta_end: JsValue,
) -> Result<WasmNurbsCurve, JsError> {
    let radius = crate::number(radius, "radius")?;
    let theta_start = crate::number(theta_start, "theta_start")?;
    let theta_end = crate::number(theta_end, "theta_end")?;
    ops::output_len(9, center.len())?;
    Ok(WasmNurbsCurve(core_api::make_nurbs_circle(
        center,
        x_axis,
        y_axis,
        radius,
        theta_start,
        theta_end,
    )?))
}
