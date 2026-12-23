use super::banded::{BandedMatrix, SymBandedMatrix};
use crate::basis::{
    basis_funs_cached, ders_basis_funs_rescaled_with_scratch, ders_basis_funs_with_scratch,
    find_span_from_hint, span_recip_len, DersBasisScratch,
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
    let mut ntn = SymBandedMatrix::try_new(num_ctrlpts, degree)?;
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
    let mut energy = SymBandedMatrix::try_new(num_ctrlpts, degree)?;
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

/// Local coordinates ordered by knot span. A smooth join retains the
/// first two shared controls as anchors. At a crease we instead store
/// an endpoint difference and propagate it to the adjacent span.
pub(crate) struct SpanTransform {
    pub(crate) span: usize,
    pub(crate) delta: usize,
    pub(crate) shared: bool,
    pub(crate) smooth: Option<(usize, f64)>,
}

impl SpanTransform {
    pub(crate) fn index(&self, p: usize, j: usize) -> usize {
        if self.delta == 0 {
            j
        } else {
            p - j
        }
    }

    pub(crate) fn find(panels: &[Self], span: usize) -> Option<&Self> {
        panels
            .binary_search_by_key(&span, |p| p.span)
            .ok()
            .map(|i| &panels[i])
    }

    // The m exterior coefficients are departures from the line through
    // the next two Greville sites. Apply the transpose to each basis row.
    // Reconstruct the common coefficient from partition of unity to
    // avoid cancelling derivatives of size h^-2.
    pub(crate) fn set_basis(&self, values: &mut [f64], t: f64, order: usize, dt: f64) {
        let p = values.len() - 1;
        let index = |j| self.index(p, j);
        let sum = if order == 0 { 1.0 } else { 0.0 };
        if let Some((m, ratio)) = self.smooth {
            let next = index(m + 1);
            if m + 1 == p && order == 2 {
                // Only the two affine anchors remain.
                values[next] = 0.0;
            } else {
                for j in 0..m {
                    values[next] -= (m - j) as f64 * ratio * values[index(j)];
                }
            }
            values[index(m)] = sum - (m + 1..=p).map(|j| values[index(j)]).sum::<f64>();
        } else {
            values[p - self.delta] = sum;
            values[self.delta] = match order {
                0 => {
                    if self.delta == 0 {
                        1.0 - t
                    } else {
                        t
                    }
                }
                1 => {
                    if self.delta == 0 {
                        -dt
                    } else {
                        dt
                    }
                }
                _ => 0.0,
            };
        }
    }

    // A run of shared differences extends support to its leftmost anchor.
    pub(crate) fn bandwidth(panels: &[Self], p: usize, n: usize) -> usize {
        let mut extra = 0;
        let mut width = p;
        let mut last = None;
        for panel in panels.iter().filter(|panel| panel.shared) {
            extra = if last == Some(panel.span - p) {
                extra + p
            } else {
                p
            };
            width = width.max(p + extra);
            last = Some(panel.span);
        }
        width.min(n.saturating_sub(1))
    }

    // Extend a local row (value or derivative) into the common/difference
    // basis of preceding shared spans. The returned index starts the row.
    pub(crate) fn extend(panels: &[Self], start: usize, raw: &[f64], out: &mut [f64]) -> usize {
        if raw.len() == out.len() {
            out.copy_from_slice(raw);
            return start;
        }
        let p = raw.len() - 1;
        let first = (start + p + 1).saturating_sub(out.len());
        out.fill(0.0);
        out[start - first..=start - first + p].copy_from_slice(raw);
        let mut i = start;
        while let Some(panel) = Self::find(panels, i) {
            if !panel.shared {
                break;
            }
            i -= p;
            out[i - first] = raw[0];
        }
        first
    }
}

pub(crate) fn bspline_gram_matrices_banded(
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
    lambda: f64,
    panels: &[SpanTransform],
) -> Result<(SymBandedMatrix, SymBandedMatrix, SymBandedMatrix), NurbsError> {
    if num_ctrlpts == 0 {
        return Err(NurbsError::EmptyControlPoints);
    }
    let (u_min, u_max) = validate_knots_for_assembly(knots, degree, num_ctrlpts)?;
    let span_total = u_max - u_min;
    let norm_knots: Vec<f64> = if span_total.is_finite() && span_total > 0.0 {
        let inv = 1.0 / span_total;
        knots
            .iter()
            .map(|&t| {
                let d = t - u_min;
                let s = if inv.is_finite() {
                    d * inv
                } else {
                    d / span_total
                };
                if s.is_finite() {
                    s
                } else {
                    (t / span_total) - (u_min / span_total)
                }
            })
            .collect()
    } else {
        let half_min = 0.5 * u_min;
        let half_max = 0.5 * u_max;
        let half_span = half_max - half_min;
        if half_span.is_finite() && half_span > 0.0 {
            knots
                .iter()
                .map(|&t| (0.5 * t - half_min) / half_span)
                .collect()
        } else {
            knots.to_vec()
        }
    };

    let width = SpanTransform::bandwidth(panels, degree, num_ctrlpts);
    let mut m0 = SymBandedMatrix::try_new(num_ctrlpts, width)?;
    let mut e1 = SymBandedMatrix::try_new(num_ctrlpts, width)?;
    let mut e2 = SymBandedMatrix::try_new(num_ctrlpts, width)?;
    let max_order = degree.min(2);
    let req_order = degree + 1;
    let sub_panels = req_order.div_ceil(16);
    let gl_order = req_order.min(16);
    let half_rule = gauss_legendre_half_rule(gl_order)?;
    let p1 = degree + 1;
    let mut ders = vec![0.0_f64; (max_order + 1) * p1];
    let mut factor_buf = vec![0.0_f64; width + 1];
    let mut basis_scratch = DersBasisScratch::new(degree);

    // Distribute lambda across the tensor factors before forming outer products.
    // E1 receives sqrt(lambda) on each axis, E2 receives lambda on one axis.
    let root = lambda.sqrt();
    let mixed_root = root.sqrt();
    let accumulate_outer = |col_start: usize,
                            raw: &[f64],
                            sqrt_w: f64,
                            scale_h: f64,
                            power: usize,
                            buf: &mut [f64],
                            out: &mut SymBandedMatrix|
     -> Result<(), NurbsError> {
        let col_start = SpanTransform::extend(panels, col_start, raw, buf);
        for dst in buf.iter_mut() {
            let src = *dst;
            *dst = match power {
                0 => src * sqrt_w,
                1 => (src * sqrt_w / scale_h) * mixed_root,
                _ => (src * sqrt_w / scale_h) * (root / scale_h),
            };
            if !dst.is_finite() {
                return Err(NurbsError::InvalidRange {
                    reason: "non-finite weighted surface derivative",
                });
            }
        }
        for i in 0..buf.len() {
            let row = col_start + i;
            let fi = buf[i];
            if fi == 0.0 {
                continue;
            }
            for (j, &fj) in buf[..=i].iter().enumerate() {
                if fj != 0.0 {
                    out.add_lower(row, col_start + j, fi * fj)?;
                }
            }
        }
        Ok(())
    };

    #[allow(clippy::too_many_arguments)]
    let accumulate_node = |span: usize,
                           local: &[f64],
                           u: f64,
                           w_quad: f64,
                           ders_buf: &mut [f64],
                           fbuf: &mut [f64],
                           scratch: &mut DersBasisScratch,
                           out_m0: &mut SymBandedMatrix,
                           out_e1: &mut SymBandedMatrix,
                           out_e2: &mut SymBandedMatrix|
     -> Result<(), NurbsError> {
        let col_start = span - degree;
        let scale_h = ders_basis_funs_rescaled_with_scratch(
            degree, u, degree, max_order, local, ders_buf, scratch,
        );
        if let Some(panel) = SpanTransform::find(panels, span) {
            // Differentiate the chord exactly. Summing Bernstein second
            // derivatives here would leave a spurious O(eps/h²) residual.
            let h = local[degree + 1];
            let t = u / h;
            for (order, row) in ders_buf.chunks_exact_mut(p1).enumerate() {
                panel.set_basis(row, t, order, scale_h / h);
            }
        }
        let sqrt_w = w_quad.sqrt();
        accumulate_outer(
            col_start,
            &ders_buf[0..p1],
            sqrt_w,
            scale_h,
            0,
            fbuf,
            out_m0,
        )?;
        if max_order >= 1 {
            accumulate_outer(
                col_start,
                &ders_buf[p1..2 * p1],
                sqrt_w,
                scale_h,
                1,
                fbuf,
                out_e1,
            )?;
        }
        if max_order >= 2 {
            accumulate_outer(
                col_start,
                &ders_buf[2 * p1..3 * p1],
                sqrt_w,
                scale_h,
                2,
                fbuf,
                out_e2,
            )?;
        }
        Ok(())
    };

    // Translate before generating Gauss nodes. Adding an offset near one
    // first would quantize a narrow span's nodes by O(eps / h).
    let mut local = vec![0.0; 2 * p1];
    for span in degree..num_ctrlpts {
        let a = norm_knots[span];
        let b = norm_knots[span + 1];
        if b <= a {
            continue;
        }
        for (dst, &knot) in local
            .iter_mut()
            .zip(&norm_knots[span - degree..=span + degree + 1])
        {
            *dst = knot - a;
        }
        basis_scratch.invalidate_cache();
        let panel_len = (b - a) / sub_panels as f64;
        for panel in 0..sub_panels {
            let pa = panel as f64 * panel_len;
            let pb = if panel + 1 == sub_panels {
                b - a
            } else {
                pa + panel_len
            };
            let half = 0.5 * (pb - pa);
            let mid = 0.5 * (pa + pb);
            for &(xi, wi) in half_rule {
                let w_quad = half * wi;
                if xi == 0.0 {
                    accumulate_node(
                        span,
                        &local,
                        mid,
                        w_quad,
                        &mut ders,
                        &mut factor_buf,
                        &mut basis_scratch,
                        &mut m0,
                        &mut e1,
                        &mut e2,
                    )?;
                } else {
                    let dx = half * xi;
                    accumulate_node(
                        span,
                        &local,
                        mid - dx,
                        w_quad,
                        &mut ders,
                        &mut factor_buf,
                        &mut basis_scratch,
                        &mut m0,
                        &mut e1,
                        &mut e2,
                    )?;
                    accumulate_node(
                        span,
                        &local,
                        mid + dx,
                        w_quad,
                        &mut ders,
                        &mut factor_buf,
                        &mut basis_scratch,
                        &mut m0,
                        &mut e1,
                        &mut e2,
                    )?;
                }
            }
        }
    }
    Ok((m0, e1, e2))
}

pub(crate) struct SurfaceFairness {
    pub(crate) entries: Vec<(usize, usize, f64)>,
    pub(crate) multiplier: f64,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn surface_fairness_lower_triplets(
    knots_u: &[f64],
    degree_u: usize,
    nu: usize,
    knots_v: &[f64],
    degree_v: usize,
    nv: usize,
    lambda: f64,
    panels: [&[SpanTransform]; 2],
) -> Result<SurfaceFairness, NurbsError> {
    const MAX_FAIRNESS_TRIPLETS: usize = 64_000_000;
    let n_total = nu.checked_mul(nv).ok_or(NurbsError::InvalidRange {
        reason: "surface fairness size overflows usize",
    })?;
    let wu = SpanTransform::bandwidth(panels[0], degree_u, nu);
    let wv = SpanTransform::bandwidth(panels[1], degree_v, nv);
    let max_entries = wu
        .checked_add(1)
        .and_then(|du1| {
            wv.checked_mul(2)
                .and_then(|dv2| dv2.checked_add(1))
                .and_then(|wv| du1.checked_mul(wv))
        })
        .and_then(|per_row| n_total.checked_mul(per_row))
        .ok_or(NurbsError::InvalidRange {
            reason: "surface fairness triplet count overflows usize",
        })?;
    if max_entries > MAX_FAIRNESS_TRIPLETS {
        return Err(NurbsError::InvalidRange {
            reason: "surface fairness matrix exceeds available memory",
        });
    }
    let mut triplets = Vec::new();
    triplets
        .try_reserve_exact(max_entries)
        .map_err(|_| NurbsError::InvalidRange {
            reason: "surface fairness matrix exceeds available memory",
        })?;
    // An order-d derivative Gram scales as h^(1-2d). Keep the entire
    // tensor penalty in one common unit, including the mixed term.
    let mut weight = if lambda > 0.0 { lambda.min(1.0) } else { 1.0 };
    for (knots, p, n) in [(knots_u, degree_u, nu), (knots_v, degree_v, nv)] {
        let (lo, hi) = validate_knots_for_assembly(knots, p, n)?;
        let span = hi - lo;
        let min_h = knots[p..=n]
            .windows(2)
            .filter(|ab| ab[1] > ab[0])
            .map(|ab| {
                if span.is_finite() {
                    (ab[1] - ab[0]) / span
                } else {
                    (0.5 * ab[1] - 0.5 * ab[0]) / (0.5 * hi - 0.5 * lo)
                }
            })
            .fold(1.0, f64::min);
        // The squared second derivative contributes at most O(p^4/h^3).
        // Reserve headroom for quadrature sums and tensor products.
        let bound = f64::MAX / (256.0 * (p as f64).powi(4));
        weight = weight.min(if p >= 2 {
            bound * min_h * min_h * min_h
        } else {
            bound * min_h
        });
    }
    if weight == 0.0 || !(lambda / weight).is_finite() {
        return Err(NurbsError::InvalidRange {
            reason: "surface penalty exceeds scaled range",
        });
    }
    let root = weight.sqrt();
    let (m0_u, e1_u, e2_u) =
        bspline_gram_matrices_banded(knots_u, degree_u, nu, weight, panels[0])?;
    let (m0_v, e1_v, e2_v) =
        bspline_gram_matrices_banded(knots_v, degree_v, nv, weight, panels[1])?;
    for i1 in 0..nu {
        let i2_lo = i1.saturating_sub(wu);
        let i2_hi = (i1 + wu).min(nu - 1);
        for i2 in i2_lo..=i2_hi {
            let m0u = m0_u.get(i1, i2);
            let e1u = e1_u.get(i1, i2);
            let e2u = e2_u.get(i1, i2);
            for j1 in 0..nv {
                let r = i1 * nv + j1;
                let j2_lo = j1.saturating_sub(wv);
                let j2_hi = (j1 + wv).min(nv - 1);
                for j2 in j2_lo..=j2_hi {
                    let c = i2 * nv + j2;
                    if r < c {
                        continue;
                    }
                    let m0v = m0_v.get(j1, j2);
                    let e1v = e1_v.get(j1, j2);
                    let e2v = e2_v.get(j1, j2);
                    let val = match (degree_u >= 2, degree_v >= 2) {
                        (true, true) => e2u * m0v + 2.0 * e1u * e1v + m0u * e2v,
                        (false, true) => root * e1u * m0v + 2.0 * e1u * e1v + m0u * e2v,
                        (true, false) => e2u * m0v + 2.0 * e1u * e1v + m0u * (root * e1v),
                        (false, false) => root * e1u * m0v + m0u * (root * e1v),
                    };
                    if !val.is_finite() {
                        return Err(NurbsError::InvalidRange {
                            reason: "surface fairness matrix entry overflowed",
                        });
                    }
                    if val != 0.0 || r == c {
                        triplets.push((r, c, val));
                    }
                }
            }
        }
    }
    Ok(SurfaceFairness {
        entries: triplets,
        multiplier: lambda / weight,
    })
}

pub(crate) fn surface_fairness_energy_and_grad(
    ctrlpts: &[f64],
    dim: usize,
    lower_triplets: &[(usize, usize, f64)],
) -> (f64, Vec<f64>) {
    let n_ctrl = ctrlpts.len() / dim;
    let mut ep = vec![0.0_f64; ctrlpts.len()];
    for &(r, c, v) in lower_triplets {
        if v == 0.0 || r >= n_ctrl || c >= n_ctrl {
            continue;
        }
        let pr = &ctrlpts[r * dim..(r + 1) * dim];
        let pc = &ctrlpts[c * dim..(c + 1) * dim];
        if r == c {
            for d in 0..dim {
                ep[r * dim + d] += v * pr[d];
            }
        } else {
            for d in 0..dim {
                ep[r * dim + d] += v * pc[d];
                ep[c * dim + d] += v * pr[d];
            }
        }
    }
    let mut quad = 0.0_f64;
    for (&p, &g) in ctrlpts.iter().zip(ep.iter()) {
        quad += p * g;
    }
    ((0.5 * quad).max(0.0), ep)
}
