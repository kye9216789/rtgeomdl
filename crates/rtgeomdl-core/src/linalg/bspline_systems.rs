use super::banded::{BandedMatrix, SymBandedMatrix};
use crate::basis::{
    basis_funs_cached, ders_basis_funs_with_scratch, find_span_from_hint, span_recip_len,
    DersBasisScratch,
};
use crate::error::NurbsError;
use crate::knot::validate_knot_vector;
use crate::quad::gauss_legendre_half_rule;

pub fn check_schoenberg_whitney(
    params: &[f64],
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Result<(), NurbsError> {
    if num_ctrlpts == 0 {
        return Err(NurbsError::EmptyControlPoints);
    }
    let expected_knots = num_ctrlpts + degree + 1;
    if knots.len() != expected_knots {
        return Err(NurbsError::InvalidKnotVectorLength {
            expected: expected_knots,
            actual: knots.len(),
        });
    }
    if params.len() < num_ctrlpts {
        return Err(NurbsError::InvalidParameters {
            reason: "number of parameters must be at least num_ctrlpts",
        });
    }

    let n = num_ctrlpts - 1;
    let u_min = knots[degree];
    let u_max = knots[num_ctrlpts];
    let clamped_start = knots[0] == u_min;
    let clamped_end = knots[num_ctrlpts + degree] == u_max;

    if params.len() == num_ctrlpts {
        for (i, &u) in params.iter().enumerate() {
            let left = knots[i];
            let right = knots[i + degree + 1];
            let ok = if i == 0 && clamped_start {
                u >= left && u < right
            } else if i == n && clamped_end {
                u > left && u <= right
            } else {
                u > left && u < right
            };
            if !ok {
                return Err(NurbsError::SchoenbergWhitney { index: i });
            }
        }
        return Ok(());
    }

    let mut cursor = 0usize;
    for i in 0..num_ctrlpts {
        let left = knots[i];
        let right = knots[i + degree + 1];
        let mut found = false;
        while cursor < params.len() {
            let u = params[cursor];
            let ok = if i == 0 && clamped_start {
                u >= left && u < right
            } else if i == n && clamped_end {
                u > left && u <= right
            } else {
                u > left && u < right
            };
            cursor += 1;
            if ok {
                found = true;
                break;
            }
            if u >= right {
                return Err(NurbsError::SchoenbergWhitney { index: i });
            }
        }
        if !found {
            return Err(NurbsError::SchoenbergWhitney { index: i });
        }
    }

    Ok(())
}

fn validate_knots_for_assembly(
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Result<(f64, f64), NurbsError> {
    validate_knot_vector(knots, degree, num_ctrlpts, true, true)
}

pub fn collocation_banded(
    params: &[f64],
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Result<BandedMatrix, NurbsError> {
    if num_ctrlpts == 0 {
        return Err(NurbsError::EmptyControlPoints);
    }
    if params.len() != num_ctrlpts {
        return Err(NurbsError::OutputBufferMismatch {
            expected: num_ctrlpts,
            actual: params.len(),
        });
    }
    let (u_min, u_max) = validate_knots_for_assembly(knots, degree, num_ctrlpts)?;
    let n = num_ctrlpts - 1;
    let mut kl = 0usize;
    let mut ku = 0usize;
    let mut spans = Vec::with_capacity(num_ctrlpts);
    let mut hint = degree;
    for (row, &u) in params.iter().enumerate() {
        if !u.is_finite() || u < u_min || u > u_max {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
        let span = find_span_from_hint(n, degree, u, knots, hint);
        hint = span;
        let col_start = span - degree;
        if row > col_start {
            kl = kl.max(row - col_start);
        }
        if span > row {
            ku = ku.max(span - row);
        }
        spans.push(span);
    }

    let mut mat = BandedMatrix::new(num_ctrlpts, kl, ku);
    let mut basis = vec![0.0_f64; degree + 1];
    let mut left = vec![0.0_f64; degree + 1];
    let mut right = vec![0.0_f64; degree + 1];
    let mut recip = vec![0.0_f64; span_recip_len(degree)];
    let mut cached_span = usize::MAX;
    for (row, (&u, &span)) in params.iter().zip(spans.iter()).enumerate() {
        basis_funs_cached(
            span,
            u,
            degree,
            knots,
            &mut basis,
            &mut left,
            &mut right,
            &mut recip,
            &mut cached_span,
        );
        let col_start = span - degree;
        let off = row * mat.width + (col_start + mat.kl - row);
        mat.data[off..off + degree + 1].copy_from_slice(&basis);
    }
    Ok(mat)
}

pub fn normal_equations_banded(
    params: &[f64],
    point_weights: Option<&[f64]>,
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Result<SymBandedMatrix, NurbsError> {
    if num_ctrlpts == 0 {
        return Err(NurbsError::EmptyControlPoints);
    }
    if let Some(ws) = point_weights {
        if ws.len() != params.len() {
            return Err(NurbsError::InvalidWeightsLength {
                expected: params.len(),
                actual: ws.len(),
            });
        }
    }
    let (u_min, u_max) = validate_knots_for_assembly(knots, degree, num_ctrlpts)?;
    let n = num_ctrlpts - 1;
    let mut ntn = SymBandedMatrix::new(num_ctrlpts, degree);
    let mut basis = vec![0.0_f64; degree + 1];
    let mut left = vec![0.0_f64; degree + 1];
    let mut right = vec![0.0_f64; degree + 1];
    let mut recip = vec![0.0_f64; span_recip_len(degree)];
    let mut cached_span = usize::MAX;
    let mut hint = degree;

    for (k, &u) in params.iter().enumerate() {
        let w = match point_weights {
            Some(ws) => {
                let v = ws[k];
                if !v.is_finite() || v < 0.0 {
                    return Err(NurbsError::NonPositiveWeight {
                        index: k,
                        weight: v,
                    });
                }
                v
            }
            None => 1.0,
        };
        if w == 0.0 {
            continue;
        }
        if !u.is_finite() || u < u_min || u > u_max {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
        let span = find_span_from_hint(n, degree, u, knots, hint);
        hint = span;
        basis_funs_cached(
            span,
            u,
            degree,
            knots,
            &mut basis,
            &mut left,
            &mut right,
            &mut recip,
            &mut cached_span,
        );
        let col_start = span - degree;
        for a in 0..=degree {
            let row = col_start + a;
            let wa = w * basis[a];
            let base = row * (ntn.bandwidth + 1);
            for (b, &nb) in basis.iter().enumerate().take(a + 1) {
                ntn.data[base + (a - b)] += wa * nb;
            }
        }
    }
    Ok(ntn)
}

pub fn fairness_matrix_banded(
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Result<SymBandedMatrix, NurbsError> {
    if num_ctrlpts == 0 {
        return Err(NurbsError::EmptyControlPoints);
    }
    let expected_knots = num_ctrlpts + degree + 1;
    if knots.len() != expected_knots {
        return Err(NurbsError::InvalidKnotVectorLength {
            expected: expected_knots,
            actual: knots.len(),
        });
    }
    let mut energy = SymBandedMatrix::new(num_ctrlpts, degree);
    if degree <= 1 {
        return Ok(energy);
    }

    let req_order = degree - 1;
    let sub_panels = req_order.div_ceil(16);
    let gl_order = req_order.min(16);
    let half_rule = gauss_legendre_half_rule(gl_order)?;
    let mut ders = vec![0.0_f64; 3 * (degree + 1)];
    let mut basis_scratch = DersBasisScratch::new(degree);
    let d2_off = 2 * (degree + 1);

    let accumulate_node = |span: usize,
                           u: f64,
                           w_quad: f64,
                           ders_buf: &mut [f64],
                           scratch: &mut DersBasisScratch,
                           out: &mut SymBandedMatrix|
     -> Result<(), NurbsError> {
        let col_start = span - degree;
        ders_basis_funs_with_scratch(span, u, degree, 2, knots, ders_buf, scratch);
        let d2 = &ders_buf[d2_off..d2_off + degree + 1];
        for i in 0..=degree {
            let row = col_start + i;
            let w_di = w_quad * d2[i];
            for (j, &dj) in d2.iter().enumerate().take(i + 1) {
                let col = col_start + j;
                out.add_lower(row, col, w_di * dj)?;
            }
        }
        Ok(())
    };

    for span in degree..num_ctrlpts {
        let a = knots[span];
        let b = knots[span + 1];
        if b <= a {
            continue;
        }
        let panel_len = (b - a) / sub_panels as f64;
        for panel in 0..sub_panels {
            let pa = a + panel as f64 * panel_len;
            let pb = if panel + 1 == sub_panels {
                b
            } else {
                pa + panel_len
            };
            let half = 0.5 * (pb - pa);
            let mid = 0.5 * (pa + pb);

            for &(xi, wi) in half_rule {
                let w_quad = half * wi;
                if xi == 0.0 {
                    accumulate_node(span, mid, w_quad, &mut ders, &mut basis_scratch, &mut energy)?;
                } else {
                    let dx = half * xi;
                    accumulate_node(
                        span,
                        mid - dx,
                        w_quad,
                        &mut ders,
                        &mut basis_scratch,
                        &mut energy,
                    )?;
                    accumulate_node(
                        span,
                        mid + dx,
                        w_quad,
                        &mut ders,
                        &mut basis_scratch,
                        &mut energy,
                    )?;
                }
            }
        }
    }

    Ok(energy)
}

pub(crate) fn fairness_sqrt_rows(
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Result<(Vec<f64>, usize), NurbsError> {
    if num_ctrlpts == 0 {
        return Err(NurbsError::EmptyControlPoints);
    }
    let expected_knots = num_ctrlpts + degree + 1;
    if knots.len() != expected_knots {
        return Err(NurbsError::InvalidKnotVectorLength {
            expected: expected_knots,
            actual: knots.len(),
        });
    }
    if degree <= 1 {
        return Ok((Vec::new(), 0));
    }

    let req_order = degree - 1;
    let sub_panels = req_order.div_ceil(16);
    let gl_order = req_order.min(16);
    let half_rule = gauss_legendre_half_rule(gl_order)?;
    let mut ders = vec![0.0_f64; 3 * (degree + 1)];
    let mut basis_scratch = DersBasisScratch::new(degree);
    let d2_off = 2 * (degree + 1);
    let mut rows: Vec<f64> = Vec::new();
    let mut n_rows = 0usize;

    let mut push_node = |span: usize, u: f64, w_quad: f64| {
        let sqrt_w = w_quad.sqrt();
        let col_start = span - degree;
        ders_basis_funs_with_scratch(span, u, degree, 2, knots, &mut ders, &mut basis_scratch);
        let d2 = &ders[d2_off..d2_off + degree + 1];
        let base = rows.len();
        rows.resize(base + num_ctrlpts, 0.0);
        for (i, &di) in d2.iter().enumerate() {
            rows[base + col_start + i] = sqrt_w * di;
        }
        n_rows += 1;
    };

    for span in degree..num_ctrlpts {
        let a = knots[span];
        let b = knots[span + 1];
        if b <= a {
            continue;
        }
        let panel_len = (b - a) / sub_panels as f64;
        for panel in 0..sub_panels {
            let pa = a + panel as f64 * panel_len;
            let pb = if panel + 1 == sub_panels {
                b
            } else {
                pa + panel_len
            };
            let half = 0.5 * (pb - pa);
            let mid = 0.5 * (pa + pb);
            for &(xi, wi) in half_rule {
                let w_quad = half * wi;
                if xi == 0.0 {
                    push_node(span, mid, w_quad);
                } else {
                    let dx = half * xi;
                    push_node(span, mid - dx, w_quad);
                    push_node(span, mid + dx, w_quad);
                }
            }
        }
    }

    Ok((rows, n_rows))
}
