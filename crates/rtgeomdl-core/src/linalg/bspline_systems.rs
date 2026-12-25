use super::banded::{BandedMatrix, SymBandedMatrix};
use crate::basis::{
    basis_funs_cached, basis_funs_unchecked, ders_basis_funs_rescaled_with_scratch,
    ders_basis_funs_with_scratch, find_span_from_hint, span_recip_len, DersBasisScratch,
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
    let (bands, starts) = fairness_sqrt_bands(knots, degree, num_ctrlpts)?;
    let mut rows = vec![0.0; starts.len() * num_ctrlpts];
    for (r, &first) in starts.iter().enumerate() {
        let start = r * num_ctrlpts + first;
        let src = r * (degree + 1);
        rows[start..start + degree + 1].copy_from_slice(&bands[src..src + degree + 1]);
    }
    Ok((rows, starts.len()))
}

pub(crate) fn fairness_sqrt_bands(
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Result<(Vec<f64>, Vec<usize>), NurbsError> {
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
        return Ok((Vec::new(), Vec::new()));
    }

    let req_order = degree - 1;
    let sub_panels = req_order.div_ceil(16);
    let gl_order = req_order.min(16);
    let half_rule = gauss_legendre_half_rule(gl_order)?;
    let mut ders = vec![0.0_f64; 3 * (degree + 1)];
    let mut basis_scratch = DersBasisScratch::new(degree);
    let d2_off = 2 * (degree + 1);
    let mut rows: Vec<f64> = Vec::new();
    let mut starts = Vec::new();

    let mut push_node = |span: usize, u: f64, w_quad: f64| {
        let sqrt_w = w_quad.sqrt();
        let col_start = span - degree;
        ders_basis_funs_with_scratch(span, u, degree, 2, knots, &mut ders, &mut basis_scratch);
        let d2 = &ders[d2_off..d2_off + degree + 1];
        starts.push(col_start);
        rows.extend(d2.iter().map(|&di| sqrt_w * di));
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

    Ok((rows, starts))
}

/// A run of short supports of the second derivative basis. On its
/// Greville polygon, use two affine endpoints and one central tent.
/// Additional peaks ramp up from the nearest endpoint and drop to
/// zero in one interval toward the center. Full tents at nearby peaks
/// would become indistinguishable when the data term dominates.
/// Keep both cumulative distances to avoid subtracting nearly equal sums.
pub(crate) struct SmoothRun {
    pub(crate) first: usize,
    left: Vec<f64>,
    right: Vec<f64>,
    gaps: Vec<f64>,
    pivot: usize,
}

impl SmoothRun {
    pub(crate) fn new(first: usize, gaps: &[f64]) -> Self {
        let n = gaps.len();
        let mut left = vec![0.0; n + 1];
        let mut right = vec![0.0; n + 1];
        for i in 0..n {
            left[i + 1] = left[i] + gaps[i];
            right[n - 1 - i] = right[n - i] + gaps[n - 1 - i];
        }
        let pivot = (1..n)
            .max_by(|&i, &j| left[i].min(right[i]).total_cmp(&left[j].min(right[j])))
            .unwrap_or(1);
        Self {
            first,
            left,
            right,
            gaps: gaps.to_vec(),
            pivot,
        }
    }

    pub(crate) fn last(&self) -> usize {
        self.first + self.left.len() - 1
    }

    pub(crate) fn value(&self, i: usize, j: usize) -> f64 {
        let i = i - self.first;
        let j = j - self.first;
        if i == j {
            return 1.0;
        }
        if j == 0 || (j >= self.pivot && i > j) {
            self.right[i] / self.right[j]
        } else if j == self.left.len() - 1 || (j <= self.pivot && i < j) {
            self.left[i] / self.left[j]
        } else {
            0.0
        }
    }

    fn slope(&self, i: usize, j: usize) -> f64 {
        let i = i - self.first;
        let j = j - self.first;
        if j == 0 || (j >= self.pivot && i >= j) {
            -1.0 / self.right[j]
        } else if j == self.left.len() - 1 || (j <= self.pivot && i < j) {
            1.0 / self.left[j]
        } else if i == j {
            -1.0 / self.gaps[i]
        } else if i + 1 == j {
            1.0 / self.gaps[i]
        } else {
            0.0
        }
    }
}

pub(crate) fn relative_gap(a: f64, b: f64, lo: f64, hi: f64) -> f64 {
    let range = hi - lo;
    if range.is_finite() {
        if (b - a).is_finite() {
            (b - a) / range
        } else {
            b / range - a / range
        }
    } else {
        (0.5 * b - 0.5 * a) / (0.5 * hi - 0.5 * lo)
    }
}

pub(crate) struct SpanTransform {
    pub(crate) span: usize,
    pub(crate) delta: usize,
    pub(crate) shared: bool,
    pub(crate) smooth: Option<SmoothRun>,
}

impl SpanTransform {
    pub(crate) fn find(panels: &[Self], span: usize) -> Option<&Self> {
        panels
            .binary_search_by_key(&span, |p| p.span)
            .ok()
            .map(|i| &panels[i])
            .filter(|panel| panel.smooth.is_none())
    }

    pub(crate) fn set_basis(&self, values: &mut [f64], t: f64, order: usize, dt: f64) {
        let p = values.len() - 1;
        let sum = if order == 0 { 1.0 } else { 0.0 };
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
        let reach = panels
            .iter()
            .filter_map(|p| p.smooth.as_ref())
            .map(|r| r.last() - r.first - 1)
            .max()
            .unwrap_or(0);
        (width + 2 * reach).min(n.saturating_sub(1))
    }

    fn run_at(panels: &[Self], i: usize) -> Option<&SmoothRun> {
        let idx = panels.partition_point(|x| x.span <= i);
        panels.get(idx)?.smooth.as_ref().filter(|r| r.first <= i)
    }

    fn add_value(panels: &[Self], i: usize, v: f64, first: usize, out: &mut [f64]) {
        if let Some(run) = Self::run_at(panels, i).filter(|r| i > r.first) {
            for j in run.first..=run.last() {
                out[j - first] += v * run.value(i, j);
            }
        } else {
            out[i - first] += v;
        }
    }

    // Evaluate differentiated splines via their derivative control
    // polygons. Forming second differences of rounded affine controls
    // instead would amplify cancellation by the inverse span squared.
    fn add_slope(panels: &[Self], i: usize, v: f64, first: usize, out: &mut [f64], gap: f64) {
        if let Some(run) = Self::run_at(panels, i) {
            for j in run.first..=run.last() {
                out[j - first] += v * run.slope(i, j);
            }
        } else {
            Self::add_value(panels, i, -v / gap, first, out);
            Self::add_value(panels, i + 1, v / gap, first, out);
        }
    }

    fn row_start(panels: &[Self], start: usize, p: usize, width: usize) -> usize {
        let end = start + p;
        let last = Self::run_at(panels, end)
            .filter(|r| r.first < end)
            .map_or(end, SmoothRun::last);
        last.saturating_sub(width)
    }

    fn propagate(panels: &[Self], start: usize, first: usize, out: &mut [f64]) {
        let mut i = Self::run_at(panels, start).map_or(start, |r| r.first);
        while let Some(panel) = Self::find(panels, i) {
            if !panel.shared {
                break;
            }
            let value = out[i - first];
            i -= panel.delta;
            out[i - first] += value;
        }
    }

    pub(crate) fn extend(panels: &[Self], start: usize, raw: &[f64], out: &mut [f64]) -> usize {
        if raw.len() == out.len() {
            out.copy_from_slice(raw);
            return start;
        }
        let first = Self::row_start(panels, start, raw.len() - 1, out.len() - 1);
        out.fill(0.0);
        for (j, &v) in raw.iter().enumerate() {
            Self::add_value(panels, start + j, v, first, out);
        }
        Self::propagate(panels, start, first, out);
        first
    }

    #[allow(clippy::too_many_arguments)]
    fn derivative(
        panels: &[Self],
        start: usize,
        p: usize,
        order: usize,
        basis: &[f64],
        knots: &[f64],
        out: &mut [f64],
        scale: f64,
    ) -> usize {
        let first = Self::row_start(panels, start, p, out.len() - 1);
        let gap = |a: usize, b: usize| {
            relative_gap(knots[a], knots[b], knots[p], knots[knots.len() - 1 - p])
        };
        let spacing = |i: usize| gap(i + 1, i + p + 1) / p as f64;
        out.fill(0.0);
        for (k, &v) in basis.iter().enumerate() {
            let i = start + k;
            if order == 1 {
                Self::add_slope(panels, i, v * scale, first, out, spacing(i));
            } else {
                let weight = v * (p - 1) as f64 * (scale / gap(i + 2, i + p + 1)) * scale;
                if let Some(run) = Self::run_at(panels, i).filter(|r| i + 1 < r.last()) {
                    // Only the three neighboring peaks can change slope here.
                    for j in i..=i + 2 {
                        out[j - first] += weight * (run.slope(i + 1, j) - run.slope(i, j));
                    }
                } else {
                    Self::add_slope(panels, i + 1, weight, first, out, spacing(i + 1));
                    Self::add_slope(panels, i, -weight, first, out, spacing(i));
                }
            }
        }
        Self::propagate(panels, start, first, out);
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
    let has_runs = panels.iter().any(|p| p.smooth.is_some());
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
                            polygon: bool,
                            raw: &[f64],
                            sqrt_w: f64,
                            scale_h: f64,
                            power: usize,
                            buf: &mut [f64],
                            out: &mut SymBandedMatrix|
     -> Result<(), NurbsError> {
        let col_start = if polygon {
            SpanTransform::derivative(panels, col_start, degree, power, raw, knots, buf, scale_h)
        } else {
            SpanTransform::extend(panels, col_start, raw, buf)
        };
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
    let mut left = vec![0.0; p1];
    let mut right = vec![0.0; p1];
    let mut accumulate_node = |span: usize,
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
        let panel = SpanTransform::find(panels, span);
        let polygon = has_runs
            && panel.is_none()
            && (col_start..span).any(|i| SpanTransform::run_at(panels, i).is_some());
        if polygon {
            for order in 1..=max_order {
                basis_funs_unchecked(
                    degree,
                    u,
                    degree - order,
                    local,
                    &mut ders_buf[order * p1..(order + 1) * p1],
                    &mut left,
                    &mut right,
                );
            }
        }
        if let Some(panel) = panel {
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
            false,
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
                polygon,
                &ders_buf[p1..2 * p1 - usize::from(polygon)],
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
                polygon,
                &ders_buf[2 * p1..3 * p1 - 2 * usize::from(polygon)],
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
        let a = knots[span];
        let b = knots[span + 1];
        if b <= a {
            continue;
        }
        for (dst, &knot) in local
            .iter_mut()
            .zip(&knots[span - degree..=span + degree + 1])
        {
            *dst = relative_gap(a, knot, u_min, u_max);
        }
        basis_scratch.invalidate_cache();
        let width = local[degree + 1];
        let panel_len = width / sub_panels as f64;
        for panel in 0..sub_panels {
            let pa = panel as f64 * panel_len;
            let pb = if panel + 1 == sub_panels {
                width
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
