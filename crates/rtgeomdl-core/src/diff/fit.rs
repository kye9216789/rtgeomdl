use super::{checked_product_2, checked_product_3, validate_finite_slice};
use crate::basis::{
    basis_funs_unchecked, ders_basis_funs_knot_tangent, ders_basis_funs_with_scratch,
    find_span_from_hint, DersBasisScratch, ScaledF64,
};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::fitting::normalize_data;
use crate::knot::{approx_knots, average_knots, is_clamped, validate_knot_vector};
use crate::linalg::{
    check_schoenberg_whitney, collocation_banded, fairness_matrix_banded,
    fairness_sqrt_bands, BandedQr,
    normal_equations_banded, BandedCholesky, BandedLu, LinalgPar, SymBandedMatrix, ThinQrPlan,
};
use crate::param::{
    centripetal_step, chord_components, dist, half_dist, parameterize_grid, parameterize_points,
    validate_params_nondecreasing, ParamMethod,
};
use crate::quad::gauss_legendre_half_rule;
use crate::surface::NurbsSurface;

#[derive(Debug, Clone)]
enum PinnedFactor {
    Dense(ThinQrPlan),
    Local(BandedQr),
}

impl PinnedFactor {
    fn solve_lstsq(&self, rhs: &[f64], dim: usize) -> Result<Vec<f64>, NurbsError> {
        match self {
            Self::Dense(qr) => qr.solve_lstsq(rhs, dim),
            Self::Local(qr) => Ok(qr.solve_lstsq(rhs, dim)),
        }
    }

    fn apply_q_inv_rt(&self, seed: &[f64], dim: usize) -> Result<Vec<f64>, NurbsError> {
        match self {
            Self::Dense(qr) => qr.apply_q_inv_rt(seed, dim),
            Self::Local(qr) => Ok(qr.transpose(seed, dim)),
        }
    }

    fn solve_normal_multi(&self, seed: &[f64], dim: usize) -> Result<Vec<f64>, NurbsError> {
        match self {
            Self::Dense(qr) => qr.solve_normal_multi(seed, dim),
            Self::Local(qr) => Ok(qr.solve_normal(seed, dim)),
        }
    }
}

#[derive(Debug, Clone)]
enum CurveLsqSolver {
    DirectInterpolate(BandedLu),
    UnpinnedCholesky(BandedCholesky),
    PinnedCholesky {
        chol: Option<BandedCholesky>,
        a_int_0: Vec<f64>,
        a_int_last: Vec<f64>,
    },
    UnpinnedQr {
        qr: ThinQrPlan,
        total_rows: usize,
    },
    PinnedQr {
        pivots: Vec<EndpointPivot>,
        qr: Option<PinnedFactor>,
        total_rows: usize,
        col0: Vec<f64>,
        col_last: Vec<f64>,
    },
}

#[derive(Debug, Clone)]
pub struct CurveLsqDiffPlan {
    degree: usize,
    num_ctrlpts: usize,
    num_points: usize,
    params: Vec<f64>,
    knots: Vec<f64>,
    point_weights: Option<Vec<f64>>,
    pin_endpoints: bool,
    smoothing_lambda: f64,
    solver: CurveLsqSolver,
}

#[derive(Debug, Clone)]
pub struct SurfaceLsqDiffPlan {
    plan_u: CurveLsqDiffPlan,
    plan_v: CurveLsqDiffPlan,
}

pub(crate) struct RawVjpSensitivities {
    pub(crate) grad_points: Vec<f64>,
    pub(crate) grad_params: Vec<f64>,
    pub(crate) grad_knots: Vec<f64>,
}

#[inline]
fn safe_span_width(a: f64, b: f64) -> f64 {
    let w = b - a;
    if w.is_finite() {
        w
    } else {
        0.5 * b - 0.5 * a
    }
}

fn extract_interior_sym_banded(full: &SymBandedMatrix) -> Result<SymBandedMatrix, NurbsError> {
    let n_full = full.dim();
    let n_int = n_full - 2;
    let bw = full.bandwidth().min(n_int.saturating_sub(1));
    let mut sub = SymBandedMatrix::new(n_int, bw);
    for r in 0..n_int {
        let c_start = r.saturating_sub(bw);
        for c in c_start..=r {
            sub.add_lower(r, c, full.get(r + 1, c + 1))?;
        }
    }
    Ok(sub)
}

fn assemble_ntw_rhs(
    params: &[f64],
    point_weights: Option<&[f64]>,
    points: &[f64],
    n_rhs: usize,
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Vec<f64> {
    let n = num_ctrlpts - 1;
    let p1 = degree + 1;
    let mut rhs = vec![0.0_f64; num_ctrlpts * n_rhs];
    let mut basis = vec![0.0_f64; p1];
    let mut left = vec![0.0_f64; p1];
    let mut right = vec![0.0_f64; p1];
    let mut hint = degree;

    for (k, &u) in params.iter().enumerate() {
        let w = point_weights.map_or(1.0, |ws| ws[k]);
        if w == 0.0 {
            continue;
        }
        let span = find_span_from_hint(n, degree, u, knots, hint);
        hint = span;
        basis_funs_unchecked(span, u, degree, knots, &mut basis, &mut left, &mut right);
        let first = span - degree;
        let pt = &points[k * n_rhs..(k + 1) * n_rhs];
        for (a, &na) in basis.iter().enumerate() {
            let row = first + a;
            let wa = w * na;
            let dst = &mut rhs[row * n_rhs..(row + 1) * n_rhs];
            for (d_val, &p_val) in dst.iter_mut().zip(pt.iter()) {
                *d_val += wa * p_val;
            }
        }
    }
    rhs
}

fn multiply_wb_z(
    params: &[f64],
    point_weights: Option<&[f64]>,
    z: &[f64],
    n_rhs: usize,
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Vec<f64> {
    let m = params.len();
    let n = num_ctrlpts - 1;
    let p1 = degree + 1;
    let mut out = vec![0.0_f64; m * n_rhs];
    let mut basis = vec![0.0_f64; p1];
    let mut left = vec![0.0_f64; p1];
    let mut right = vec![0.0_f64; p1];
    let mut hint = degree;

    for (k, &u) in params.iter().enumerate() {
        let w = point_weights.map_or(1.0, |ws| ws[k]);
        if w == 0.0 {
            continue;
        }
        let span = find_span_from_hint(n, degree, u, knots, hint);
        hint = span;
        basis_funs_unchecked(span, u, degree, knots, &mut basis, &mut left, &mut right);
        let first = span - degree;
        let dst = &mut out[k * n_rhs..(k + 1) * n_rhs];
        for (a, &na) in basis.iter().enumerate() {
            let row = first + a;
            let wa = w * na;
            let z_row = &z[row * n_rhs..(row + 1) * n_rhs];
            for (d_val, &z_val) in dst.iter_mut().zip(z_row.iter()) {
                *d_val += wa * z_val;
            }
        }
    }
    out
}

// Replace one control coordinate by the actual endpoint evaluation. The
// largest remaining coefficient avoids dividing by a tiny outer basis value.
// If x = T y, the stacked design and reverse seeds both need T^T on columns.
#[derive(Debug, Clone)]
struct EndpointPivot {
    boundary: usize,
    pivot: usize,
    row: Vec<f64>,
}

impl EndpointPivot {
    fn transpose(&self, values: &mut [f64], dim: usize) {
        for d in 0..dim {
            let i = self.pivot * dim + d;
            let scale = values[i] / self.row[self.pivot];
            for (j, &a) in self.row.iter().enumerate() {
                if j != self.pivot && a != 0.0 {
                    values[j * dim + d] -= a * scale;
                }
            }
            values[i] = scale;
            values.swap(i, self.boundary * dim + d);
        }
    }

    fn recover(&self, values: &mut [f64], dim: usize) {
        for d in 0..dim {
            let i = self.pivot * dim + d;
            values.swap(i, self.boundary * dim + d);
            let mut rhs = values[i];
            for (j, &a) in self.row.iter().enumerate() {
                if j != self.pivot && a != 0.0 {
                    rhs -= a * values[j * dim + d];
                }
            }
            values[i] = rhs / self.row[self.pivot];
        }
    }
}

fn endpoint_pivots(
    params: &[f64],
    knots: &[f64],
    degree: usize,
    n_ctrl: usize,
) -> Result<Vec<EndpointPivot>, NurbsError> {
    let mut pivots: Vec<EndpointPivot> = Vec::new();
    let n = n_ctrl - 1;
    for (boundary, u, end) in [
        (0, params[0], knots[degree]),
        (n, params[params.len() - 1], knots[n_ctrl]),
    ] {
        if u == end {
            continue;
        }
        let mut row = vec![0.0; n_ctrl];
        let span = find_span_from_hint(n, degree, u, knots, degree);
        let mut left = vec![0.0; degree + 1];
        let mut right = vec![0.0; degree + 1];
        basis_funs_unchecked(
            span, u, degree, knots, &mut row[span - degree..=span], &mut left, &mut right,
        );
        for prior in &pivots {
            prior.transpose(&mut row, 1);
        }
        // Reserve the opposite boundary when it is already an identity row.
        let start = usize::from(boundary == n);
        let stop = if boundary == 0 && params[params.len() - 1] == knots[n_ctrl] {
            n
        } else {
            n_ctrl
        };
        let pivot = (start..stop)
            .max_by(|&i, &j| row[i].abs().total_cmp(&row[j].abs()))
            .ok_or(NurbsError::SingularSystem { rcond: 0.0 })?;
        if row[pivot] == 0.0 {
            return Err(NurbsError::SingularSystem { rcond: 0.0 });
        }
        pivots.push(EndpointPivot { boundary, pivot, row });
    }
    Ok(pivots)
}

fn transpose_seed<'a>(
    pivots: &[EndpointPivot],
    seed: &'a [f64],
    dim: usize,
) -> std::borrow::Cow<'a, [f64]> {
    let mut out = std::borrow::Cow::Borrowed(seed);
    for pivot in pivots {
        pivot.transpose(out.to_mut(), dim);
    }
    out
}

fn build_stacked_qr_solver(
    params: &[f64],
    point_weights: Option<&[f64]>,
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
    pin_endpoints: bool,
    smoothing_lambda: f64,
) -> Result<CurveLsqSolver, NurbsError> {
    let m = params.len();
    let n = num_ctrlpts - 1;
    let p1 = degree + 1;
    let (f_rows_data, starts) = if smoothing_lambda > 0.0 {
        fairness_sqrt_bands(knots, degree, num_ctrlpts)?
    } else {
        (Vec::new(), Vec::new())
    };
    let f_nrows = starts.len();
    let sqrt_lam = smoothing_lambda.sqrt();
    let total_rows = m + f_nrows;

    if pin_endpoints {
        let pivots = endpoint_pivots(params, knots, degree, num_ctrlpts)?;
        if num_ctrlpts == 2 {
            return Ok(CurveLsqSolver::PinnedQr {
                pivots,
                qr: None,
                total_rows,
                col0: Vec::new(),
                col_last: Vec::new(),
            });
        }
        let n_int = num_ctrlpts - 2;
        let last_cp = num_ctrlpts - 1;
        let mut a_int = Vec::new();
        let mut bands = Vec::new();
        if pivots.is_empty() {
            a_int.resize(total_rows * n_int, 0.0);
        } else {
            bands.reserve(total_rows);
        }
        let mut col0 = vec![0.0_f64; total_rows];
        let mut col_last = vec![0.0_f64; total_rows];
        let mut row = vec![0.0; num_ctrlpts];
        let mut left = vec![0.0_f64; p1];
        let mut right = vec![0.0_f64; p1];
        let mut hint = degree;
        for k in 0..total_rows {
            let (first, scale) = if k < m {
                let u = params[k];
                let span = find_span_from_hint(n, degree, u, knots, hint);
                hint = span;
                basis_funs_unchecked(
                    span, u, degree, knots, &mut row[span - degree..=span], &mut left, &mut right,
                );
                (span - degree, point_weights.map_or(1.0, |ws| ws[k].sqrt()))
            } else {
                let first = starts[k - m];
                let src = (k - m) * p1;
                row[first..first + p1].copy_from_slice(&f_rows_data[src..src + p1]);
                (first, sqrt_lam)
            };
            let mut lo = first;
            let mut hi = first + p1;
            for pivot in &pivots {
                if row[pivot.pivot] != 0.0 || row[pivot.boundary] != 0.0 {
                    pivot.transpose(&mut row, 1);
                    lo = lo.min(pivot.pivot).min(pivot.boundary);
                    hi = hi.max(pivot.pivot + 1).max(pivot.boundary + 1);
                    for (j, &v) in pivot.row.iter().enumerate() {
                        if v != 0.0 {
                            lo = lo.min(j);
                            hi = hi.max(j + 1);
                        }
                    }
                }
            }
            col0[k] = scale * row[0];
            col_last[k] = scale * row[last_cp];
            let free = &row[lo.max(1)..hi.min(last_cp)];
            let start = lo.max(1) - 1;
            if pivots.is_empty() {
                let base = k * n_int + start;
                for (out, &a) in a_int[base..base + free.len()].iter_mut().zip(free) {
                    *out = scale * a;
                }
            } else {
                bands.push((k, start, free.iter().map(|a| a * scale).collect()));
            }
            row[lo..hi].fill(0.0);
        }
        let qr = if pivots.is_empty() {
            PinnedFactor::Dense(ThinQrPlan::factor(&a_int, total_rows, n_int, LinalgPar::Seq)?)
        } else {
            PinnedFactor::Local(BandedQr::factor(bands, n_int)?)
        };
        Ok(CurveLsqSolver::PinnedQr {
            pivots,
            qr: Some(qr),
            total_rows,
            col0,
            col_last,
        })
    } else {
        let mut a_mat = vec![0.0_f64; total_rows * num_ctrlpts];
        let mut basis = vec![0.0_f64; p1];
        let mut left = vec![0.0_f64; p1];
        let mut right = vec![0.0_f64; p1];
        let mut hint = degree;
        for (k, &u) in params.iter().enumerate() {
            let sw = point_weights.map_or(1.0, |ws| ws[k].sqrt());
            if sw == 0.0 {
                continue;
            }
            let span = find_span_from_hint(n, degree, u, knots, hint);
            hint = span;
            basis_funs_unchecked(span, u, degree, knots, &mut basis, &mut left, &mut right);
            let first = span - degree;
            for (a, &na) in basis.iter().enumerate() {
                a_mat[k * num_ctrlpts + first + a] = sw * na;
            }
        }
        for r in 0..f_nrows {
            let f_row = &f_rows_data[r * p1..(r + 1) * p1];
            let base = (m + r) * num_ctrlpts + starts[r];
            let dst = &mut a_mat[base..base + p1];
            for (d_slot, &fv) in dst.iter_mut().zip(f_row.iter()) {
                *d_slot = sqrt_lam * fv;
            }
        }
        let qr = ThinQrPlan::factor(&a_mat, total_rows, num_ctrlpts, LinalgPar::Seq)?;
        Ok(CurveLsqSolver::UnpinnedQr { qr, total_rows })
    }
}

fn transpose_uv(buf: &[f64], nu: usize, nv: usize, dim: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; nu * nv * dim];
    for i in 0..nu {
        for j in 0..nv {
            let src = (i * nv + j) * dim;
            let dst = (j * nu + i) * dim;
            out[dst..dst + dim].copy_from_slice(&buf[src..src + dim]);
        }
    }
    out
}

fn pullback_auto_knots(
    degree: usize,
    num_ctrlpts: usize,
    num_points: usize,
    grad_knots: &[f64],
    grad_params: &mut [f64],
) {
    let n = num_ctrlpts - 1;
    if num_points == num_ctrlpts {
        let inv_p = 1.0 / degree as f64;
        for j in 1..=(n - degree) {
            let share = grad_knots[degree + j] * inv_p;
            if share != 0.0 {
                for slot in grad_params[j..(j + degree)].iter_mut() {
                    *slot += share;
                }
            }
        }
    } else {
        let num_spans = n - degree + 1;
        let d = num_points as f64 / num_spans as f64;
        for j in 1..=(n - degree) {
            let g = grad_knots[degree + j];
            if g != 0.0 {
                let jd = (j as f64) * d;
                let i = jd.floor() as usize;
                let alpha = jd - i as f64;
                grad_params[i - 1] += (1.0 - alpha) * g;
                grad_params[i] += alpha * g;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pullback_param_polyline(
    pts: &[f64],
    original: Option<(&[f64], f64)>,
    base_pt: usize,
    step_pts: usize,
    count: usize,
    dim: usize,
    method: ParamMethod,
    grad_u: &[f64],
    scale_factor: f64,
    grad_pts: &mut [f64],
) -> bool {
    if method == ParamMethod::Uniform || count < 3 || scale_factor == 0.0 {
        return false;
    }
    let centripetal = method == ParamMethod::Centripetal;
    let n_seg = count - 1;
    let mut ells = Vec::with_capacity(n_seg);
    let mut steps = Vec::with_capacity(n_seg);
    let mut use_half = false;
    for j in 0..n_seg {
        let a_off = (base_pt + j * step_pts) * dim;
        let b_off = (base_pt + (j + 1) * step_pts) * dim;
        let a = &pts[a_off..a_off + dim];
        let b = &pts[b_off..b_off + dim];
        if centripetal {
            let (scale, norm, factor) = chord_components(a, b);
            ells.push((scale, norm, factor));
            steps.push(centripetal_step(scale, norm, factor));
        } else {
            let ell = dist(a, b);
            if !ell.is_finite() {
                use_half = true;
                break;
            }
            ells.push((ell, 1.0, 1.0));
            steps.push(ell);
        }
    }
    if use_half {
        ells.clear();
        steps.clear();
        for j in 0..n_seg {
            let a_off = (base_pt + j * step_pts) * dim;
            let b_off = (base_pt + (j + 1) * step_pts) * dim;
            let ell = half_dist(&pts[a_off..a_off + dim], &pts[b_off..b_off + dim]);
            ells.push((ell, 1.0, 0.5));
            steps.push(ell);
        }
    }
    let mut max_c = 0.0_f64;
    for &c in &steps {
        if !c.is_finite() {
            return false;
        }
        if c > max_c {
            max_c = c;
        }
    }
    if max_c == 0.0 {
        return false;
    }
    let mut total = 0.0_f64;
    for &step in &steps {
        total += step / max_c;
    }
    if total == 0.0 || !total.is_finite() {
        return false;
    }

    // The normalized station and suffix sums need headroom before the
    // geometry can restore a tiny seed or shrink a large one.
    let max_seed = grad_u[1..count - 1]
        .iter()
        .map(|seed| seed.abs())
        .fold(0.0_f64, f64::max);
    let seed_scale = if max_seed > 0.0
        && (max_seed < f64::MIN_POSITIVE.sqrt() || max_seed > f64::MAX / (2.0 * count as f64))
    {
        max_seed
    } else {
        1.0
    };
    let mut s_all = 0.0_f64;
    let mut acc = 0.0_f64;
    for k in 1..(count - 1) {
        acc += steps[k - 1] / max_c;
        let uk = acc / total;
        s_all += (grad_u[k] / seed_scale) * uk;
    }

    let inv_total = scale_factor / total;
    let mut suffix = 0.0_f64;
    for j in (0..n_seg).rev() {
        if j + 1 < count - 1 {
            suffix += grad_u[j + 1] / seed_scale;
        }
        let (scale, norm, factor) = ells[j];
        if scale == 0.0 || !scale.is_finite() {
            continue;
        }
        let step_seed = suffix - s_all;
        if step_seed == 0.0 {
            continue;
        }
        // Differentiate the normalized chord step before applying its unit
        // direction. Squaring an inverse length can overflow for tiny chords.
        let (slope_numerator, slope_denominator) = if centripetal {
            (0.5, steps[j])
        } else {
            (factor, 1.0)
        };
        let step_slope = slope_numerator / slope_denominator / max_c;
        let a_off = (base_pt + j * step_pts) * dim;
        let b_off = (base_pt + (j + 1) * step_pts) * dim;
        for c in 0..dim {
            let a = pts[a_off + c];
            let b = pts[b_off + c];
            if a == b && original.is_none_or(|(raw, _)| raw[a_off + c] == raw[b_off + c]) {
                continue;
            }
            let difference = factor * b - factor * a;
            let direction = (difference / scale) / norm;
            let projected_seed = (step_seed * inv_total) * direction;
            let delta = if seed_scale == 1.0
                && direction.is_normal()
                && projected_seed.is_normal()
                && step_slope.is_normal()
            {
                projected_seed * step_slope
            } else {
                // The unit direction can round to zero even when its
                // contribution after multiplying by the seed is finite.
                // Normalization may collapse a transverse component. Recover
                // its difference in normalized units before applying the seed.
                let difference = match original {
                    Some((raw, unit)) if a == b => ScaledF64::from_f64(raw[b_off + c])
                        .sub(ScaledF64::from_f64(raw[a_off + c]))
                        .div(ScaledF64::from_f64(unit)),
                    _ => ScaledF64::from_f64(b).sub(ScaledF64::from_f64(a)),
                }
                .mul(ScaledF64::from_f64(factor));
                ScaledF64::from_f64(step_seed)
                    .mul(ScaledF64::from_f64(seed_scale))
                    .mul(ScaledF64::from_f64(inv_total))
                    .mul(difference)
                    .div(ScaledF64::from_f64(scale))
                    .div(ScaledF64::from_f64(norm))
                    .mul(ScaledF64::from_f64(slope_numerator))
                    .div(ScaledF64::from_f64(slope_denominator))
                    .div(ScaledF64::from_f64(max_c))
                    .to_f64()
            };
            grad_pts[b_off + c] += delta;
            grad_pts[a_off + c] -= delta;
        }
    }
    true
}

fn count_nondegenerate_grid_lines(
    pts: &[f64],
    nu: usize,
    nv: usize,
    dim: usize,
    along_u: bool,
) -> usize {
    let mut count = 0usize;
    if along_u {
        for l in 0..nv {
            let mut nonzero = false;
            for k in 0..(nu - 1) {
                let a = (k * nv + l) * dim;
                let b = ((k + 1) * nv + l) * dim;
                let d = dist(&pts[a..a + dim], &pts[b..b + dim]);
                if d > 0.0 {
                    nonzero = true;
                    break;
                }
            }
            if nonzero {
                count += 1;
            }
        }
    } else {
        for k in 0..nu {
            let mut nonzero = false;
            for l in 0..(nv - 1) {
                let a = (k * nv + l) * dim;
                let b = (k * nv + l + 1) * dim;
                let d = dist(&pts[a..a + dim], &pts[b..b + dim]);
                if d > 0.0 {
                    nonzero = true;
                    break;
                }
            }
            if nonzero {
                count += 1;
            }
        }
    }
    count
}

#[inline]
fn eval_comb(weights: &[f64], rows: &[f64], first_row: usize, n_rhs: usize, out: &mut [f64]) {
    out.fill(0.0);
    for (a, &wa) in weights.iter().enumerate() {
        if wa != 0.0 {
            let src = &rows[(first_row + a) * n_rhs..(first_row + a + 1) * n_rhs];
            for (dst, &sv) in out.iter_mut().zip(src.iter()) {
                *dst += wa * sv;
            }
        }
    }
}

#[inline]
fn slice_dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[allow(clippy::too_many_arguments)]
fn accumulate_fairness_knot_vjp(
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
    lam: f64,
    p_sol: &[f64],
    z_sol: &[f64],
    n_rhs: usize,
    grad_knots: &mut [f64],
) -> Result<(), NurbsError> {
    if lam == 0.0 || degree <= 1 || num_ctrlpts <= degree + 1 {
        return Ok(());
    }
    let req_order = degree - 1;
    let sub_panels = req_order.div_ceil(16);
    let gl_order = req_order.min(16);
    let half_rule = gauss_legendre_half_rule(gl_order)?;
    let p1 = degree + 1;
    let d2_off = 2 * p1;
    let mut ders_v = vec![0.0_f64; 3 * p1];
    let mut ders_t = vec![0.0_f64; 3 * p1];
    let mut c_p2 = vec![0.0_f64; n_rhs];
    let mut c_z2 = vec![0.0_f64; n_rhs];
    let mut dc_p2 = vec![0.0_f64; n_rhs];
    let mut dc_z2 = vec![0.0_f64; n_rhs];
    let inv_sub = 1.0 / sub_panels as f64;
    let r_min_all = degree + 1;
    let r_max_all = num_ctrlpts - 1;

    let mut local = Vec::with_capacity(2 * p1);
    for span in degree..num_ctrlpts {
        let a = knots[span];
        let b = knots[span + 1];
        if b <= a {
            continue;
        }
        let r_lo = (span + 1 - degree).max(r_min_all);
        let r_hi = (span + degree).min(r_max_all);
        if r_lo > r_hi {
            continue;
        }
        let first = span - degree;
        let span_len = b - a;
        // Translate primal values by a fixed origin. The knot and node
        // tangents remain in the original coordinates.
        local.clear();
        local.extend(knots[first..=span + degree + 1].iter().map(|k| k - a));

        for panel in 0..sub_panels {
            let p_a_frac = panel as f64 * inv_sub;
            let p_b_frac = if panel + 1 == sub_panels {
                1.0
            } else {
                (panel + 1) as f64 * inv_sub
            };
            let half_frac = 0.5 * (p_b_frac - p_a_frac);
            let mid_frac = 0.5 * (p_a_frac + p_b_frac);

            for &(xi, wi) in half_rule {
                let beta = half_frac * wi;
                let w_quad = beta * span_len;
                let alphas: [f64; 2] = if xi == 0.0 {
                    [mid_frac, -1.0]
                } else {
                    [mid_frac - half_frac * xi, mid_frac + half_frac * xi]
                };
                let n_nodes = if xi == 0.0 { 1 } else { 2 };
                for &alpha in &alphas[..n_nodes] {
                    let t_q = alpha * span_len;
                    for (r, gk_slot) in grad_knots.iter_mut().enumerate().take(r_hi + 1).skip(r_lo) {
                        let du_tan = if r == span {
                            1.0 - alpha
                        } else if r == span + 1 {
                            alpha
                        } else {
                            0.0
                        };
                        let dw_tan = if r == span {
                            -beta
                        } else if r == span + 1 {
                            beta
                        } else {
                            0.0
                        };
                        ders_basis_funs_knot_tangent(
                            degree,
                            t_q,
                            du_tan,
                            degree,
                            2,
                            &local,
                            r - first,
                            &mut ders_v,
                            &mut ders_t,
                        );
                        let d2_v = &ders_v[d2_off..d2_off + p1];
                        let d2_t = &ders_t[d2_off..d2_off + p1];
                        eval_comb(d2_v, p_sol, first, n_rhs, &mut c_p2);
                        eval_comb(d2_v, z_sol, first, n_rhs, &mut c_z2);
                        eval_comb(d2_t, p_sol, first, n_rhs, &mut dc_p2);
                        eval_comb(d2_t, z_sol, first, n_rhs, &mut dc_z2);
                        let d_term = dw_tan * slice_dot(&c_z2, &c_p2)
                            + w_quad * (slice_dot(&dc_z2, &c_p2) + slice_dot(&c_z2, &dc_p2));
                        *gk_slot -= lam * d_term;
                    }
                }
            }
        }
    }
    Ok(())
}

impl CurveLsqDiffPlan {
    pub fn new(
        params: &[f64],
        knots: &[f64],
        degree: usize,
        num_ctrlpts: usize,
        point_weights: Option<&[f64]>,
        pin_endpoints: bool,
        smoothing_lambda: f64,
    ) -> Result<Self, NurbsError> {
        if degree == 0 || degree >= num_ctrlpts {
            return Err(NurbsError::InvalidDegree {
                degree,
                num_ctrlpts,
            });
        }
        let m = params.len();
        if m < num_ctrlpts {
            return Err(NurbsError::InvalidParameters {
                reason: "number of data points must be at least num_ctrlpts",
            });
        }
        if !smoothing_lambda.is_finite() || smoothing_lambda < 0.0 {
            return Err(NurbsError::InvalidRange {
                reason: "smoothing_lambda must be finite and non-negative",
            });
        }
        validate_params_nondecreasing(params, m)?;
        validate_knot_vector(knots, degree, num_ctrlpts, false, true)?;

        let mut w_min_pos = f64::INFINITY;
        let mut w_max = 0.0_f64;
        if let Some(ws) = point_weights {
            if ws.len() != m {
                return Err(NurbsError::InvalidWeightsLength {
                    expected: m,
                    actual: ws.len(),
                });
            }
            for (index, &w) in ws.iter().enumerate() {
                if !w.is_finite() || w < 0.0 {
                    return Err(NurbsError::NonFiniteValue {
                        context: "point_weights",
                        index,
                        value: w,
                    });
                }
                if w > 0.0 {
                    w_min_pos = w_min_pos.min(w);
                    w_max = w_max.max(w);
                }
            }
        }

        let u_min = knots[degree];
        let u_max = knots[num_ctrlpts];
        for &u in params {
            if !(u >= u_min && u <= u_max) {
                return Err(NurbsError::ParameterOutOfDomain {
                    u,
                    start: u_min,
                    end: u_max,
                });
            }
        }

        if pin_endpoints {
            let dom_w = safe_span_width(u_min, u_max);
            let dom_tol =
                (1e-12 * dom_w).max(8.0 * f64::EPSILON * u_min.abs().max(u_max.abs()).max(dom_w));
            if !is_clamped(knots, degree)
                || (params[0] - u_min).abs() > dom_tol
                || (params[m - 1] - u_max).abs() > dom_tol
            {
                return Err(NurbsError::InvalidParameters {
                    reason: "pin_endpoints requires clamped knots with boundary params matching domain endpoints",
                });
            }
        }

        let all_pos_weights = point_weights.is_none_or(|ws| ws.iter().all(|&w| w > 0.0));
        let high_weight_ratio = w_max > 0.0 && w_min_pos < f64::INFINITY && (w_max / w_min_pos) >= 1e6;
        let offset_pin = pin_endpoints && (params[0] != u_min || params[m - 1] != u_max);
        let prefer_qr = smoothing_lambda >= 1e8 || high_weight_ratio || offset_pin;

        let direct = m == num_ctrlpts && smoothing_lambda == 0.0 && all_pos_weights;
        let mut stored_weights = point_weights.map(<[f64]>::to_vec);
        if offset_pin && !direct {
            // Hard constraints have zero residual. Omit both weighted rows
            // from the design, RHS and transpose, even at extreme weights.
            let weights = stored_weights.get_or_insert_with(|| vec![1.0; m]);
            weights[0] = 0.0;
            weights[m - 1] = 0.0;
        }
        let point_weights = stored_weights.as_deref();
        let solver = if direct {
            check_schoenberg_whitney(params, knots, degree, num_ctrlpts)?;
            let mat = collocation_banded(params, knots, degree, num_ctrlpts)?;
            CurveLsqSolver::DirectInterpolate(BandedLu::factor(&mat)?)
        } else if prefer_qr {
            build_stacked_qr_solver(
                params,
                point_weights,
                knots,
                degree,
                num_ctrlpts,
                pin_endpoints,
                smoothing_lambda,
            )?
        } else {
            let banded_attempt = (|| -> Result<CurveLsqSolver, NurbsError> {
                let mut sys =
                    normal_equations_banded(params, point_weights, knots, degree, num_ctrlpts)?;
                if smoothing_lambda > 0.0 {
                    let fairness = fairness_matrix_banded(knots, degree, num_ctrlpts)?;
                    sys.add_scaled_inplace(&fairness, smoothing_lambda)?;
                }
                if pin_endpoints {
                    if num_ctrlpts == 2 {
                        Ok(CurveLsqSolver::PinnedCholesky {
                            chol: None,
                            a_int_0: Vec::new(),
                            a_int_last: Vec::new(),
                        })
                    } else {
                        let n_int = num_ctrlpts - 2;
                        let last_cp = num_ctrlpts - 1;
                        let mut a_int_0 = Vec::with_capacity(n_int);
                        let mut a_int_last = Vec::with_capacity(n_int);
                        for r in 0..n_int {
                            let row_full = r + 1;
                            a_int_0.push(sys.get(row_full, 0));
                            a_int_last.push(sys.get(row_full, last_cp));
                        }
                        let sub_sys = extract_interior_sym_banded(&sys)?;
                        let chol = BandedCholesky::factor(&sub_sys)?;
                        Ok(CurveLsqSolver::PinnedCholesky {
                            chol: Some(chol),
                            a_int_0,
                            a_int_last,
                        })
                    }
                } else {
                    Ok(CurveLsqSolver::UnpinnedCholesky(BandedCholesky::factor(
                        &sys,
                    )?))
                }
            })();

            match banded_attempt {
                Ok(s) => s,
                Err(_) => build_stacked_qr_solver(
                    params,
                    point_weights,
                    knots,
                    degree,
                    num_ctrlpts,
                    pin_endpoints,
                    smoothing_lambda,
                )?,
            }
        };

        Ok(Self {
            degree,
            num_ctrlpts,
            num_points: m,
            params: params.to_vec(),
            knots: knots.to_vec(),
            point_weights: stored_weights,
            pin_endpoints,
            smoothing_lambda,
            solver,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_points(
        points: &[f64],
        dim: usize,
        degree: usize,
        num_ctrlpts: usize,
        param_method: ParamMethod,
        point_weights: Option<&[f64]>,
        pin_endpoints: bool,
        smoothing_lambda: f64,
        custom_params: Option<&[f64]>,
        custom_knots: Option<&[f64]>,
    ) -> Result<(Self, NurbsCurve), NurbsError> {
        let norm = normalize_data(points, dim)?;
        let num_pts = norm.points.len() / dim;
        if degree == 0 || degree >= num_ctrlpts {
            return Err(NurbsError::InvalidDegree {
                degree,
                num_ctrlpts,
            });
        }
        if num_pts < num_ctrlpts {
            return Err(NurbsError::InvalidParameters {
                reason: "number of data points must be at least num_ctrlpts",
            });
        }

        let params = match custom_params {
            Some(p) => {
                validate_params_nondecreasing(p, num_pts)?;
                p.to_vec()
            }
            None => parameterize_points(&norm.points, dim, param_method)?,
        };
        let knots = match custom_knots {
            Some(kv) => kv.to_vec(),
            None if num_pts == num_ctrlpts => average_knots(degree, &params)?,
            None => approx_knots(degree, num_ctrlpts, &params)?,
        };

        let plan = Self::new(
            &params,
            &knots,
            degree,
            num_ctrlpts,
            point_weights,
            pin_endpoints,
            smoothing_lambda,
        )?;
        let mut ctrlpts = plan.solve_raw(&norm.points, dim)?;
        norm.unscale_lsq_curve(&mut ctrlpts, points, plan.pinned_rows());
        validate_finite_slice(&ctrlpts, "solved_ctrlpts")?;
        let curve = NurbsCurve::new(degree, dim, ctrlpts, knots, None)?;
        Ok((plan, curve))
    }

    #[inline]
    pub fn degree(&self) -> usize {
        self.degree
    }

    #[inline]
    pub fn num_ctrlpts(&self) -> usize {
        self.num_ctrlpts
    }

    #[inline]
    pub fn num_points(&self) -> usize {
        self.num_points
    }

    #[inline]
    pub fn params(&self) -> &[f64] {
        &self.params
    }

    #[inline]
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    #[inline]
    pub fn pin_endpoints(&self) -> bool {
        self.pin_endpoints
    }

    #[inline]
    pub fn smoothing_lambda(&self) -> f64 {
        self.smoothing_lambda
    }

    pub fn pinned_rows(&self) -> [bool; 2] {
        if self.pin_endpoints {
            return [
                self.params[0] == self.knots[self.degree],
                self.params[self.num_points - 1] == self.knots[self.num_ctrlpts],
            ];
        }
        [false; 2]
    }

    pub fn operator_matrix(&self, max_bytes: usize) -> Result<Option<Vec<f64>>, NurbsError> {
        let n = self.num_ctrlpts;
        let m = self.num_points;
        let Some(bytes) = n
            .checked_mul(m)
            .and_then(|elems| elems.checked_mul(std::mem::size_of::<f64>()))
        else {
            return Ok(None);
        };
        if bytes > max_bytes {
            return Ok(None);
        }
        let mut eye = vec![0.0_f64; n * n];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        let mt = self.vjp(&eye, n)?;
        let mut op = vec![0.0_f64; n * m];
        for row in 0..m {
            for col in 0..n {
                op[col * m + row] = mt[row * n + col];
            }
        }
        Ok(Some(op))
    }

    pub(crate) fn solve_raw(&self, points: &[f64], n_rhs: usize) -> Result<Vec<f64>, NurbsError> {
        if n_rhs == 0 {
            return Err(NurbsError::InvalidDimension { dim: 0 });
        }
        let expected =
            checked_product_2(self.num_points, n_rhs, "LSQ solve buffer size overflows usize")?;
        if points.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: points.len(),
            });
        }
        validate_finite_slice(points, "points")?;

        match &self.solver {
            CurveLsqSolver::DirectInterpolate(lu) => lu.solve_multi(points, n_rhs),
            CurveLsqSolver::UnpinnedCholesky(chol) => {
                let rhs = assemble_ntw_rhs(
                    &self.params,
                    self.point_weights.as_deref(),
                    points,
                    n_rhs,
                    &self.knots,
                    self.degree,
                    self.num_ctrlpts,
                );
                chol.solve_multi(&rhs, n_rhs)
            }
            CurveLsqSolver::PinnedCholesky {
                chol,
                a_int_0,
                a_int_last,
            } => {
                let mut ctrlpts = vec![0.0_f64; self.num_ctrlpts * n_rhs];
                let last_pt = self.num_points - 1;
                let last_cp = self.num_ctrlpts - 1;
                ctrlpts[0..n_rhs].copy_from_slice(&points[0..n_rhs]);
                ctrlpts[last_cp * n_rhs..self.num_ctrlpts * n_rhs]
                    .copy_from_slice(&points[last_pt * n_rhs..(last_pt + 1) * n_rhs]);

                if let Some(ch) = chol {
                    let n_int = self.num_ctrlpts - 2;
                    let rhs_full = assemble_ntw_rhs(
                        &self.params,
                        self.point_weights.as_deref(),
                        points,
                        n_rhs,
                        &self.knots,
                        self.degree,
                        self.num_ctrlpts,
                    );
                    let mut rhs_int = vec![0.0_f64; n_int * n_rhs];
                    let p0 = &ctrlpts[0..n_rhs];
                    let pn = &ctrlpts[last_cp * n_rhs..self.num_ctrlpts * n_rhs];
                    for r in 0..n_int {
                        let row_full = r + 1;
                        let a0 = a_int_0[r];
                        let an = a_int_last[r];
                        let src = &rhs_full[row_full * n_rhs..(row_full + 1) * n_rhs];
                        let dst = &mut rhs_int[r * n_rhs..(r + 1) * n_rhs];
                        for c in 0..n_rhs {
                            dst[c] = src[c] - a0 * p0[c] - an * pn[c];
                        }
                    }
                    let sol = ch.solve_multi(&rhs_int, n_rhs)?;
                    ctrlpts[n_rhs..last_cp * n_rhs].copy_from_slice(&sol);
                }
                Ok(ctrlpts)
            }
            CurveLsqSolver::UnpinnedQr { qr, total_rows } => {
                let mut b_mat = vec![0.0_f64; total_rows * n_rhs];
                for k in 0..self.num_points {
                    let sw = self.point_weights.as_deref().map_or(1.0, |ws| ws[k].sqrt());
                    let src = &points[k * n_rhs..(k + 1) * n_rhs];
                    let dst = &mut b_mat[k * n_rhs..(k + 1) * n_rhs];
                    for (d_val, &p_val) in dst.iter_mut().zip(src.iter()) {
                        *d_val = sw * p_val;
                    }
                }
                qr.solve_lstsq(&b_mat, n_rhs)
            }
            CurveLsqSolver::PinnedQr {
                pivots,
                qr,
                total_rows,
                col0,
                col_last,
            } => {
                let mut ctrlpts = vec![0.0_f64; self.num_ctrlpts * n_rhs];
                let last_pt = self.num_points - 1;
                let last_cp = self.num_ctrlpts - 1;
                ctrlpts[0..n_rhs].copy_from_slice(&points[0..n_rhs]);
                ctrlpts[last_cp * n_rhs..self.num_ctrlpts * n_rhs]
                    .copy_from_slice(&points[last_pt * n_rhs..(last_pt + 1) * n_rhs]);

                if let Some(qr_plan) = qr {
                    let p0 = &ctrlpts[0..n_rhs];
                    let pn = &ctrlpts[last_cp * n_rhs..self.num_ctrlpts * n_rhs];
                    let mut b_mat = vec![0.0_f64; total_rows * n_rhs];
                    for k in 0..self.num_points {
                        let sw = self.point_weights.as_deref().map_or(1.0, |ws| ws[k].sqrt());
                        let src = &points[k * n_rhs..(k + 1) * n_rhs];
                        let dst = &mut b_mat[k * n_rhs..(k + 1) * n_rhs];
                        for (d_val, &p_val) in dst.iter_mut().zip(src.iter()) {
                            *d_val = sw * p_val;
                        }
                    }
                    for r in 0..*total_rows {
                        let c0 = col0[r];
                        let cl = col_last[r];
                        if c0 != 0.0 || cl != 0.0 {
                            let dst = &mut b_mat[r * n_rhs..(r + 1) * n_rhs];
                            for c in 0..n_rhs {
                                dst[c] -= c0 * p0[c] + cl * pn[c];
                            }
                        }
                    }
                    let sol = qr_plan.solve_lstsq(&b_mat, n_rhs)?;
                    ctrlpts[n_rhs..last_cp * n_rhs].copy_from_slice(&sol);
                }
                for pivot in pivots.iter().rev() {
                    pivot.recover(&mut ctrlpts, n_rhs);
                }
                Ok(ctrlpts)
            }
        }
    }

    pub fn solve(&self, points: &[f64], dim: usize) -> Result<Vec<f64>, NurbsError> {
        let norm = normalize_data(points, dim)?;
        let expected =
            checked_product_2(self.num_points, dim, "LSQ solve buffer size overflows usize")?;
        if points.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: points.len(),
            });
        }
        let mut ctrlpts = self.solve_raw(&norm.points, dim)?;
        norm.unscale_lsq_curve(&mut ctrlpts, points, self.pinned_rows());
        validate_finite_slice(&ctrlpts, "solved_ctrlpts")?;
        Ok(ctrlpts)
    }

    pub fn vjp(&self, grad_ctrlpts: &[f64], n_rhs: usize) -> Result<Vec<f64>, NurbsError> {
        if n_rhs == 0 {
            return Err(NurbsError::InvalidDimension { dim: 0 });
        }
        let expected =
            checked_product_2(self.num_ctrlpts, n_rhs, "LSQ VJP buffer size overflows usize")?;
        if grad_ctrlpts.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: grad_ctrlpts.len(),
            });
        }
        validate_finite_slice(grad_ctrlpts, "grad_ctrlpts")?;

        let out = match &self.solver {
            CurveLsqSolver::DirectInterpolate(lu) => lu.solve_transpose_multi(grad_ctrlpts, n_rhs)?,
            CurveLsqSolver::UnpinnedCholesky(chol) => {
                let z = chol.solve_multi(grad_ctrlpts, n_rhs)?;
                multiply_wb_z(
                    &self.params,
                    self.point_weights.as_deref(),
                    &z,
                    n_rhs,
                    &self.knots,
                    self.degree,
                    self.num_ctrlpts,
                )
            }
            CurveLsqSolver::PinnedCholesky {
                chol,
                a_int_0,
                a_int_last,
            } => {
                let last_pt = self.num_points - 1;
                let last_cp = self.num_ctrlpts - 1;
                let mut grad_q = if let Some(ch) = chol {
                    let n_int = self.num_ctrlpts - 2;
                    let z_int = ch.solve_multi(&grad_ctrlpts[n_rhs..last_cp * n_rhs], n_rhs)?;
                    let mut z_full = vec![0.0_f64; self.num_ctrlpts * n_rhs];
                    z_full[n_rhs..last_cp * n_rhs].copy_from_slice(&z_int);
                    let mut gq = multiply_wb_z(
                        &self.params,
                        self.point_weights.as_deref(),
                        &z_full,
                        n_rhs,
                        &self.knots,
                        self.degree,
                        self.num_ctrlpts,
                    );
                    for r in 0..n_int {
                        let a0 = a_int_0[r];
                        let an = a_int_last[r];
                        let zr = &z_int[r * n_rhs..(r + 1) * n_rhs];
                        for c in 0..n_rhs {
                            gq[c] -= a0 * zr[c];
                            gq[last_pt * n_rhs + c] -= an * zr[c];
                        }
                    }
                    gq
                } else {
                    vec![0.0_f64; self.num_points * n_rhs]
                };

                for c in 0..n_rhs {
                    grad_q[c] += grad_ctrlpts[c];
                    grad_q[last_pt * n_rhs + c] += grad_ctrlpts[last_cp * n_rhs + c];
                }
                grad_q
            }
            CurveLsqSolver::UnpinnedQr { qr, .. } => {
                let y = qr.apply_q_inv_rt(grad_ctrlpts, n_rhs)?;
                let mut gq = vec![0.0_f64; self.num_points * n_rhs];
                for k in 0..self.num_points {
                    let sw = self.point_weights.as_deref().map_or(1.0, |ws| ws[k].sqrt());
                    let src = &y[k * n_rhs..(k + 1) * n_rhs];
                    let dst = &mut gq[k * n_rhs..(k + 1) * n_rhs];
                    for (d_val, &y_val) in dst.iter_mut().zip(src.iter()) {
                        *d_val = sw * y_val;
                    }
                }
                gq
            }
            CurveLsqSolver::PinnedQr {
                pivots,
                qr,
                total_rows,
                col0,
                col_last,
            } => {
                let grad_ctrlpts = transpose_seed(pivots, grad_ctrlpts, n_rhs);
                let last_pt = self.num_points - 1;
                let last_cp = self.num_ctrlpts - 1;
                let mut grad_q = vec![0.0_f64; self.num_points * n_rhs];
                if let Some(qr_plan) = qr {
                    let y = qr_plan.apply_q_inv_rt(&grad_ctrlpts[n_rhs..last_cp * n_rhs], n_rhs)?;
                    for k in 0..self.num_points {
                        let sw = self.point_weights.as_deref().map_or(1.0, |ws| ws[k].sqrt());
                        let src = &y[k * n_rhs..(k + 1) * n_rhs];
                        let dst = &mut grad_q[k * n_rhs..(k + 1) * n_rhs];
                        for (d_val, &y_val) in dst.iter_mut().zip(src.iter()) {
                            *d_val = sw * y_val;
                        }
                    }
                    for r in 0..*total_rows {
                        let c0 = col0[r];
                        let cl = col_last[r];
                        if c0 != 0.0 || cl != 0.0 {
                            let y_row = &y[r * n_rhs..(r + 1) * n_rhs];
                            for c in 0..n_rhs {
                                grad_q[c] -= c0 * y_row[c];
                                grad_q[last_pt * n_rhs + c] -= cl * y_row[c];
                            }
                        }
                    }
                }
                for c in 0..n_rhs {
                    grad_q[c] += grad_ctrlpts[c];
                    grad_q[last_pt * n_rhs + c] += grad_ctrlpts[last_cp * n_rhs + c];
                }
                grad_q
            }
        };
        validate_finite_slice(&out, "grad_points")?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn vjp_raw_with_sensitivities(
        &self,
        points_norm: &[f64],
        ctrlpts_norm: &[f64],
        grad_ctrlpts: &[f64],
        n_rhs: usize,
        need_u: bool,
        need_knots: bool,
    ) -> Result<RawVjpSensitivities, NurbsError> {
        let m = self.num_points;
        let n_knots = self.knots.len();
        if !need_u && !need_knots {
            let gq = self.vjp(grad_ctrlpts, n_rhs)?;
            return Ok(RawVjpSensitivities {
                grad_points: gq,
                grad_params: vec![0.0_f64; m],
                grad_knots: vec![0.0_f64; n_knots],
            });
        }
        if n_rhs == 0 {
            return Err(NurbsError::InvalidDimension { dim: 0 });
        }
        let expected_p =
            checked_product_2(self.num_ctrlpts, n_rhs, "LSQ VJP buffer size overflows usize")?;
        if grad_ctrlpts.len() != expected_p || ctrlpts_norm.len() != expected_p {
            return Err(NurbsError::OutputBufferMismatch {
                expected: expected_p,
                actual: grad_ctrlpts.len(),
            });
        }
        let expected_q =
            checked_product_2(m, n_rhs, "LSQ VJP points buffer size overflows usize")?;
        if points_norm.len() != expected_q {
            return Err(NurbsError::OutputBufferMismatch {
                expected: expected_q,
                actual: points_norm.len(),
            });
        }
        validate_finite_slice(grad_ctrlpts, "grad_ctrlpts")?;

        let mut grad_u = vec![0.0_f64; m];
        let mut grad_knots = vec![0.0_f64; n_knots];
        let p = self.degree;
        let p1 = p + 1;
        let n = self.num_ctrlpts - 1;
        let r_min_all = p + 1;
        let r_max_all = self.num_ctrlpts.saturating_sub(1);

        if let CurveLsqSolver::DirectInterpolate(lu) = &self.solver {
            let z_row = lu.solve_transpose_multi(grad_ctrlpts, n_rhs)?;
            let mut ders1 = vec![0.0_f64; 2 * p1];
            let mut scratch = DersBasisScratch::new(p);
            let mut b_val = vec![0.0_f64; p1];
            let mut b_tan = vec![0.0_f64; p1];
            let mut c_tmp = vec![0.0_f64; n_rhs];
            let mut hint = p;

            for (k, &u_k) in self.params.iter().enumerate() {
                let span = find_span_from_hint(n, p, u_k, &self.knots, hint);
                hint = span;
                let first = span - p;
                let zk = &z_row[k * n_rhs..(k + 1) * n_rhs];

                if need_u && k > 0 && k + 1 < m {
                    ders_basis_funs_with_scratch(span, u_k, p, 1, &self.knots, &mut ders1, &mut scratch);
                    eval_comb(&ders1[p1..2 * p1], ctrlpts_norm, first, n_rhs, &mut c_tmp);
                    grad_u[k] -= slice_dot(zk, &c_tmp);
                }

                if need_knots && r_min_all <= r_max_all {
                    let r_lo = (span + 1 - p).max(r_min_all);
                    let r_hi = (span + p).min(r_max_all);
                    for (r, gk_slot) in grad_knots.iter_mut().enumerate().take(r_hi + 1).skip(r_lo) {
                        ders_basis_funs_knot_tangent(
                            span,
                            u_k,
                            0.0,
                            p,
                            0,
                            &self.knots,
                            r,
                            &mut b_val,
                            &mut b_tan,
                        );
                        eval_comb(&b_tan, ctrlpts_norm, first, n_rhs, &mut c_tmp);
                        *gk_slot -= slice_dot(zk, &c_tmp);
                    }
                }
            }
            validate_finite_slice(&z_row, "grad_points")?;
            return Ok(RawVjpSensitivities {
                grad_points: z_row,
                grad_params: grad_u,
                grad_knots,
            });
        }

        let (grad_q, z_full_opt): (Vec<f64>, Option<Vec<f64>>) = match &self.solver {
            CurveLsqSolver::DirectInterpolate(_) => unreachable!(),
            CurveLsqSolver::UnpinnedCholesky(chol) => {
                let z = chol.solve_multi(grad_ctrlpts, n_rhs)?;
                let gq = multiply_wb_z(
                    &self.params,
                    self.point_weights.as_deref(),
                    &z,
                    n_rhs,
                    &self.knots,
                    self.degree,
                    self.num_ctrlpts,
                );
                (gq, Some(z))
            }
            CurveLsqSolver::PinnedCholesky {
                chol,
                a_int_0,
                a_int_last,
            } => {
                let last_pt = m - 1;
                let last_cp = self.num_ctrlpts - 1;
                let (mut grad_q, z_opt) = if let Some(ch) = chol {
                    let n_int = self.num_ctrlpts - 2;
                    let z_int = ch.solve_multi(&grad_ctrlpts[n_rhs..last_cp * n_rhs], n_rhs)?;
                    let mut z_full = vec![0.0_f64; self.num_ctrlpts * n_rhs];
                    z_full[n_rhs..last_cp * n_rhs].copy_from_slice(&z_int);
                    let mut gq = multiply_wb_z(
                        &self.params,
                        self.point_weights.as_deref(),
                        &z_full,
                        n_rhs,
                        &self.knots,
                        self.degree,
                        self.num_ctrlpts,
                    );
                    for r in 0..n_int {
                        let a0 = a_int_0[r];
                        let an = a_int_last[r];
                        let zr = &z_int[r * n_rhs..(r + 1) * n_rhs];
                        for c in 0..n_rhs {
                            gq[c] -= a0 * zr[c];
                            gq[last_pt * n_rhs + c] -= an * zr[c];
                        }
                    }
                    (gq, Some(z_full))
                } else {
                    (vec![0.0_f64; m * n_rhs], None)
                };
                for c in 0..n_rhs {
                    grad_q[c] += grad_ctrlpts[c];
                    grad_q[last_pt * n_rhs + c] += grad_ctrlpts[last_cp * n_rhs + c];
                }
                (grad_q, z_opt)
            }
            CurveLsqSolver::UnpinnedQr { qr, .. } => {
                let y = qr.apply_q_inv_rt(grad_ctrlpts, n_rhs)?;
                let mut gq = vec![0.0_f64; m * n_rhs];
                for k in 0..m {
                    let sw = self.point_weights.as_deref().map_or(1.0, |ws| ws[k].sqrt());
                    let src = &y[k * n_rhs..(k + 1) * n_rhs];
                    let dst = &mut gq[k * n_rhs..(k + 1) * n_rhs];
                    for (d_val, &y_val) in dst.iter_mut().zip(src.iter()) {
                        *d_val = sw * y_val;
                    }
                }
                let z = qr.solve_normal_multi(grad_ctrlpts, n_rhs)?;
                (gq, Some(z))
            }
            CurveLsqSolver::PinnedQr {
                pivots,
                qr,
                total_rows,
                col0,
                col_last,
            } => {
                let grad_ctrlpts = transpose_seed(pivots, grad_ctrlpts, n_rhs);
                let last_pt = m - 1;
                let last_cp = self.num_ctrlpts - 1;
                let mut grad_q = vec![0.0_f64; m * n_rhs];
                let z_opt = if let Some(qr_plan) = qr {
                    let y = qr_plan.apply_q_inv_rt(&grad_ctrlpts[n_rhs..last_cp * n_rhs], n_rhs)?;
                    for k in 0..m {
                        let sw = self.point_weights.as_deref().map_or(1.0, |ws| ws[k].sqrt());
                        let src = &y[k * n_rhs..(k + 1) * n_rhs];
                        let dst = &mut grad_q[k * n_rhs..(k + 1) * n_rhs];
                        for (d_val, &y_val) in dst.iter_mut().zip(src.iter()) {
                            *d_val = sw * y_val;
                        }
                    }
                    for r in 0..*total_rows {
                        let c0 = col0[r];
                        let cl = col_last[r];
                        if c0 != 0.0 || cl != 0.0 {
                            let y_row = &y[r * n_rhs..(r + 1) * n_rhs];
                            for c in 0..n_rhs {
                                grad_q[c] -= c0 * y_row[c];
                                grad_q[last_pt * n_rhs + c] -= cl * y_row[c];
                            }
                        }
                    }
                    let z_int = qr_plan.solve_normal_multi(
                        &grad_ctrlpts[n_rhs..last_cp * n_rhs],
                        n_rhs,
                    )?;
                    let mut z_full = vec![0.0_f64; self.num_ctrlpts * n_rhs];
                    z_full[n_rhs..last_cp * n_rhs].copy_from_slice(&z_int);
                    for pivot in pivots.iter().rev() {
                        pivot.recover(&mut z_full, n_rhs);
                    }
                    Some(z_full)
                } else {
                    None
                };
                for c in 0..n_rhs {
                    grad_q[c] += grad_ctrlpts[c];
                    grad_q[last_pt * n_rhs + c] += grad_ctrlpts[last_cp * n_rhs + c];
                }
                (grad_q, z_opt)
            }
        };

        if let Some(z_full) = z_full_opt {
            let mut ders1 = vec![0.0_f64; 2 * p1];
            let mut scratch = DersBasisScratch::new(p);
            let mut b_val = vec![0.0_f64; p1];
            let mut b_tan = vec![0.0_f64; p1];
            let mut r_k = vec![0.0_f64; n_rhs];
            let mut zeta_k = vec![0.0_f64; n_rhs];
            let mut dc_p = vec![0.0_f64; n_rhs];
            let mut dc_z = vec![0.0_f64; n_rhs];
            let mut hint = p;

            for (k, &u_k) in self.params.iter().enumerate() {
                let w = self.point_weights.as_deref().map_or(1.0, |ws| ws[k]);
                if w == 0.0 {
                    continue;
                }
                let span = find_span_from_hint(n, p, u_k, &self.knots, hint);
                hint = span;
                let first = span - p;
                ders_basis_funs_with_scratch(span, u_k, p, 1, &self.knots, &mut ders1, &mut scratch);
                eval_comb(&ders1[..p1], ctrlpts_norm, first, n_rhs, &mut r_k);
                let qk = &points_norm[k * n_rhs..(k + 1) * n_rhs];
                for (rv, &qv) in r_k.iter_mut().zip(qk.iter()) {
                    *rv -= qv;
                }
                eval_comb(&ders1[..p1], &z_full, first, n_rhs, &mut zeta_k);

                if need_u && k > 0 && k + 1 < m {
                    eval_comb(&ders1[p1..2 * p1], ctrlpts_norm, first, n_rhs, &mut dc_p);
                    eval_comb(&ders1[p1..2 * p1], &z_full, first, n_rhs, &mut dc_z);
                    grad_u[k] -= w * (slice_dot(&dc_z, &r_k) + slice_dot(&zeta_k, &dc_p));
                }

                if need_knots && r_min_all <= r_max_all {
                    let r_lo = (span + 1 - p).max(r_min_all);
                    let r_hi = (span + p).min(r_max_all);
                    for (r, gk_slot) in grad_knots.iter_mut().enumerate().take(r_hi + 1).skip(r_lo) {
                        ders_basis_funs_knot_tangent(
                            span,
                            u_k,
                            0.0,
                            p,
                            0,
                            &self.knots,
                            r,
                            &mut b_val,
                            &mut b_tan,
                        );
                        eval_comb(&b_tan, ctrlpts_norm, first, n_rhs, &mut dc_p);
                        eval_comb(&b_tan, &z_full, first, n_rhs, &mut dc_z);
                        *gk_slot -= w * (slice_dot(&dc_z, &r_k) + slice_dot(&zeta_k, &dc_p));
                    }
                }
            }

            if need_knots && self.smoothing_lambda > 0.0 && p >= 2 {
                accumulate_fairness_knot_vjp(
                    &self.knots,
                    p,
                    self.num_ctrlpts,
                    self.smoothing_lambda,
                    ctrlpts_norm,
                    &z_full,
                    n_rhs,
                    &mut grad_knots,
                )?;
            }
        }

        validate_finite_slice(&grad_q, "grad_points")?;
        Ok(RawVjpSensitivities {
            grad_points: grad_q,
            grad_params: grad_u,
            grad_knots,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vjp_full(
        &self,
        points: &[f64],
        grad_ctrlpts: &[f64],
        dim: usize,
        param_method: ParamMethod,
        custom_params: bool,
        custom_knots: bool,
        ext_grad_params: Option<&[f64]>,
        ext_grad_knots: Option<&[f64]>,
    ) -> Result<Vec<f64>, NurbsError> {
        if param_method == ParamMethod::Uniform || custom_params {
            return self.vjp(grad_ctrlpts, dim);
        }
        let norm = normalize_data(points, dim)?;
        let expected_q =
            checked_product_2(self.num_points, dim, "LSQ full VJP points size overflows usize")?;
        if points.len() != expected_q {
            return Err(NurbsError::OutputBufferMismatch {
                expected: expected_q,
                actual: points.len(),
            });
        }
        let need_knots = !custom_knots;
        let ctrlpts_norm = self.solve_raw(&norm.points, dim)?;
        let RawVjpSensitivities {
            grad_points: mut grad_q,
            grad_params: mut grad_u,
            mut grad_knots,
        } = self.vjp_raw_with_sensitivities(
            &norm.points,
            &ctrlpts_norm,
            grad_ctrlpts,
            dim,
            true,
            need_knots,
        )?;
        let inv_scale = if norm.scale > 0.0 {
            1.0 / norm.scale
        } else {
            0.0
        };
        // A subnormal scale may have no finite reciprocal even for a finite ratio.
        let normalized_seed = |seed: f64| {
            if inv_scale.is_finite() {
                seed * inv_scale
            } else {
                seed / norm.scale
            }
        };
        if let Some(egk) = ext_grad_knots {
            if egk.len() != self.knots.len() {
                return Err(NurbsError::OutputBufferMismatch {
                    expected: self.knots.len(),
                    actual: egk.len(),
                });
            }
            validate_finite_slice(egk, "grad_knots")?;
            if need_knots && inv_scale > 0.0 {
                for (dst, &src) in grad_knots.iter_mut().zip(egk.iter()) {
                    *dst += normalized_seed(src);
                }
            }
        }
        if need_knots {
            pullback_auto_knots(
                self.degree,
                self.num_ctrlpts,
                self.num_points,
                &grad_knots,
                &mut grad_u,
            );
        }
        if let Some(egp) = ext_grad_params {
            if egp.len() != self.num_points {
                return Err(NurbsError::OutputBufferMismatch {
                    expected: self.num_points,
                    actual: egp.len(),
                });
            }
            validate_finite_slice(egp, "grad_params")?;
            if inv_scale > 0.0 {
                for (dst, &src) in grad_u.iter_mut().zip(egp.iter()) {
                    *dst += normalized_seed(src);
                }
            }
        }
        pullback_param_polyline(
            &norm.points,
            Some((points, norm.scale)),
            0,
            1,
            self.num_points,
            dim,
            param_method,
            &grad_u,
            1.0,
            &mut grad_q,
        );
        validate_finite_slice(&grad_q, "grad_points")?;
        Ok(grad_q)
    }
}

type SurfaceOperatorMatrices = (Vec<f64>, Vec<f64>);

impl SurfaceLsqDiffPlan {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        params_u: &[f64],
        params_v: &[f64],
        knots_u: &[f64],
        knots_v: &[f64],
        degree_u: usize,
        degree_v: usize,
        num_ctrlpts_u: usize,
        num_ctrlpts_v: usize,
        pin_endpoints: bool,
        smoothing_lambda: f64,
    ) -> Result<Self, NurbsError> {
        let plan_u = CurveLsqDiffPlan::new(
            params_u,
            knots_u,
            degree_u,
            num_ctrlpts_u,
            None,
            pin_endpoints,
            smoothing_lambda,
        )?;
        let plan_v = CurveLsqDiffPlan::new(
            params_v,
            knots_v,
            degree_v,
            num_ctrlpts_v,
            None,
            pin_endpoints,
            smoothing_lambda,
        ).map_err(NurbsError::on_v_axis)?;
        Ok(Self { plan_u, plan_v })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_grid(
        grid: &[f64],
        nu_pts: usize,
        nv_pts: usize,
        dim: usize,
        degree_u: usize,
        degree_v: usize,
        num_ctrlpts_u: usize,
        num_ctrlpts_v: usize,
        param_method: ParamMethod,
        pin_endpoints: bool,
        smoothing_lambda: f64,
        custom_params_u: Option<&[f64]>,
        custom_params_v: Option<&[f64]>,
        custom_knots_u: Option<&[f64]>,
        custom_knots_v: Option<&[f64]>,
    ) -> Result<(Self, NurbsSurface), NurbsError> {
        if dim == 0 {
            return Err(NurbsError::InvalidDimension { dim });
        }
        let expected =
            checked_product_3(nu_pts, nv_pts, dim, "surface LSQ grid size overflows usize")?;
        if grid.len() != expected {
            return Err(NurbsError::ControlPointsShapeMismatch {
                dim,
                actual: grid.len(),
            });
        }
        if degree_u == 0 || degree_u >= num_ctrlpts_u {
            return Err(NurbsError::InvalidDegree {
                degree: degree_u,
                num_ctrlpts: num_ctrlpts_u,
            });
        }
        if degree_v == 0 || degree_v >= num_ctrlpts_v {
            return Err(NurbsError::InvalidDegree {
                degree: degree_v,
                num_ctrlpts: num_ctrlpts_v,
            });
        }
        if nu_pts < num_ctrlpts_u || nv_pts < num_ctrlpts_v {
            return Err(NurbsError::InvalidParameters {
                reason: "number of grid points along each axis must be at least num_ctrlpts",
            });
        }

        let norm = normalize_data(grid, dim)?;
        let (params_u, params_v) = match (custom_params_u, custom_params_v) {
            (Some(pu), Some(pv)) => {
                validate_params_nondecreasing(pu, nu_pts)?;
                validate_params_nondecreasing(pv, nv_pts)?;
                (pu.to_vec(), pv.to_vec())
            }
            (pu_opt, pv_opt) => {
                let (auto_u, auto_v) =
                    parameterize_grid(&norm.points, nu_pts, nv_pts, dim, param_method)?;
                let pu = match pu_opt {
                    Some(p) => {
                        validate_params_nondecreasing(p, nu_pts)?;
                        p.to_vec()
                    }
                    None => auto_u,
                };
                let pv = match pv_opt {
                    Some(p) => {
                        validate_params_nondecreasing(p, nv_pts)?;
                        p.to_vec()
                    }
                    None => auto_v,
                };
                (pu, pv)
            }
        };

        let knots_u = match custom_knots_u {
            Some(ku) => ku.to_vec(),
            None if nu_pts == num_ctrlpts_u => average_knots(degree_u, &params_u)?,
            None => approx_knots(degree_u, num_ctrlpts_u, &params_u)?,
        };
        let knots_v = match custom_knots_v {
            Some(kv) => kv.to_vec(),
            None if nv_pts == num_ctrlpts_v => average_knots(degree_v, &params_v)?,
            None => approx_knots(degree_v, num_ctrlpts_v, &params_v)?,
        };

        let plan = Self::new(
            &params_u,
            &params_v,
            &knots_u,
            &knots_v,
            degree_u,
            degree_v,
            num_ctrlpts_u,
            num_ctrlpts_v,
            pin_endpoints,
            smoothing_lambda,
        )?;
        let r_buf = plan.plan_u.solve_raw(&norm.points, nv_pts * dim)?;
        let r_t = transpose_uv(&r_buf, num_ctrlpts_u, nv_pts, dim);
        let p_t = plan.plan_v.solve_raw(&r_t, num_ctrlpts_u * dim)?;
        let mut ctrlpts = transpose_uv(&p_t, num_ctrlpts_v, num_ctrlpts_u, dim);
        norm.unscale_lsq_surface(
            &mut ctrlpts,
            grid,
            num_ctrlpts_v,
            nv_pts,
            [plan.plan_u.pinned_rows(), plan.plan_v.pinned_rows()],
        );
        validate_finite_slice(&ctrlpts, "solved_ctrlpts")?;

        let surface = NurbsSurface::new(
            degree_u,
            degree_v,
            num_ctrlpts_u,
            num_ctrlpts_v,
            dim,
            ctrlpts,
            knots_u,
            knots_v,
            None,
        )?;
        Ok((plan, surface))
    }

    #[inline]
    pub fn degree_u(&self) -> usize {
        self.plan_u.degree()
    }

    #[inline]
    pub fn degree_v(&self) -> usize {
        self.plan_v.degree()
    }

    #[inline]
    pub fn num_ctrlpts_u(&self) -> usize {
        self.plan_u.num_ctrlpts()
    }

    #[inline]
    pub fn num_ctrlpts_v(&self) -> usize {
        self.plan_v.num_ctrlpts()
    }

    #[inline]
    pub fn num_points_u(&self) -> usize {
        self.plan_u.num_points()
    }

    #[inline]
    pub fn num_points_v(&self) -> usize {
        self.plan_v.num_points()
    }

    #[inline]
    pub fn params_u(&self) -> &[f64] {
        self.plan_u.params()
    }

    #[inline]
    pub fn params_v(&self) -> &[f64] {
        self.plan_v.params()
    }

    #[inline]
    pub fn knots_u(&self) -> &[f64] {
        self.plan_u.knots()
    }

    #[inline]
    pub fn knots_v(&self) -> &[f64] {
        self.plan_v.knots()
    }

    #[inline]
    pub fn pin_endpoints(&self) -> bool {
        self.plan_u.pin_endpoints()
    }

    #[inline]
    pub fn smoothing_lambda(&self) -> f64 {
        self.plan_u.smoothing_lambda()
    }

    #[inline]
    pub fn pinned_rows_u(&self) -> [bool; 2] {
        self.plan_u.pinned_rows()
    }

    #[inline]
    pub fn pinned_rows_v(&self) -> [bool; 2] {
        self.plan_v.pinned_rows()
    }

    pub fn operator_matrices(
        &self,
        max_axis_bytes: usize,
    ) -> Result<Option<SurfaceOperatorMatrices>, NurbsError> {
        let Some(op_u) = self.plan_u.operator_matrix(max_axis_bytes)? else {
            return Ok(None);
        };
        let Some(op_v) = self.plan_v.operator_matrix(max_axis_bytes)? else {
            return Ok(None);
        };
        Ok(Some((op_u, op_v)))
    }

    pub fn solve(&self, grid: &[f64], dim: usize) -> Result<Vec<f64>, NurbsError> {
        if dim == 0 {
            return Err(NurbsError::InvalidDimension { dim });
        }
        let nu_pts = self.plan_u.num_points();
        let nv_pts = self.plan_v.num_points();
        let nu_ctrl = self.plan_u.num_ctrlpts();
        let nv_ctrl = self.plan_v.num_ctrlpts();
        let expected =
            checked_product_3(nu_pts, nv_pts, dim, "surface LSQ solve size overflows usize")?;
        if grid.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: grid.len(),
            });
        }
        let norm = normalize_data(grid, dim)?;
        let r_buf = self.plan_u.solve_raw(&norm.points, nv_pts * dim)?;
        let r_t = transpose_uv(&r_buf, nu_ctrl, nv_pts, dim);
        let p_t = self.plan_v.solve_raw(&r_t, nu_ctrl * dim)?;
        let mut ctrlpts = transpose_uv(&p_t, nv_ctrl, nu_ctrl, dim);
        norm.unscale_lsq_surface(
            &mut ctrlpts,
            grid,
            nv_ctrl,
            nv_pts,
            [self.plan_u.pinned_rows(), self.plan_v.pinned_rows()],
        );
        validate_finite_slice(&ctrlpts, "solved_ctrlpts")?;
        Ok(ctrlpts)
    }

    pub fn vjp(&self, grad_ctrlpts: &[f64], dim: usize) -> Result<Vec<f64>, NurbsError> {
        if dim == 0 {
            return Err(NurbsError::InvalidDimension { dim });
        }
        let nu_ctrl = self.plan_u.num_ctrlpts();
        let nv_ctrl = self.plan_v.num_ctrlpts();
        let nv_pts = self.plan_v.num_points();
        let expected =
            checked_product_3(nu_ctrl, nv_ctrl, dim, "surface LSQ VJP size overflows usize")?;
        if grad_ctrlpts.len() != expected {
            return Err(NurbsError::OutputBufferMismatch {
                expected,
                actual: grad_ctrlpts.len(),
            });
        }
        validate_finite_slice(grad_ctrlpts, "grad_ctrlpts")?;

        let gp_t = transpose_uv(grad_ctrlpts, nu_ctrl, nv_ctrl, dim);
        let gr_t = self.plan_v.vjp(&gp_t, nu_ctrl * dim)?;
        let gr = transpose_uv(&gr_t, nv_pts, nu_ctrl, dim);
        self.plan_u.vjp(&gr, nv_pts * dim)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vjp_full(
        &self,
        grid: &[f64],
        grad_ctrlpts: &[f64],
        dim: usize,
        param_method: ParamMethod,
        custom_params_u: bool,
        custom_params_v: bool,
        custom_knots_u: bool,
        custom_knots_v: bool,
        ext_grad_params_u: Option<&[f64]>,
        ext_grad_params_v: Option<&[f64]>,
        ext_grad_knots_u: Option<&[f64]>,
        ext_grad_knots_v: Option<&[f64]>,
    ) -> Result<Vec<f64>, NurbsError> {
        let need_u = !custom_params_u && param_method != ParamMethod::Uniform;
        let need_v = !custom_params_v && param_method != ParamMethod::Uniform;
        if !need_u && !need_v {
            return self.vjp(grad_ctrlpts, dim);
        }
        if dim == 0 {
            return Err(NurbsError::InvalidDimension { dim });
        }
        let nu_pts = self.plan_u.num_points();
        let nv_pts = self.plan_v.num_points();
        let nu_ctrl = self.plan_u.num_ctrlpts();
        let nv_ctrl = self.plan_v.num_ctrlpts();
        let expected_g =
            checked_product_3(nu_pts, nv_pts, dim, "surface LSQ full VJP grid size overflows usize")?;
        if grid.len() != expected_g {
            return Err(NurbsError::OutputBufferMismatch {
                expected: expected_g,
                actual: grid.len(),
            });
        }
        let expected_p =
            checked_product_3(nu_ctrl, nv_ctrl, dim, "surface LSQ full VJP size overflows usize")?;
        if grad_ctrlpts.len() != expected_p {
            return Err(NurbsError::OutputBufferMismatch {
                expected: expected_p,
                actual: grad_ctrlpts.len(),
            });
        }
        validate_finite_slice(grad_ctrlpts, "grad_ctrlpts")?;

        let need_ku = need_u && !custom_knots_u;
        let need_kv = need_v && !custom_knots_v;
        let norm = normalize_data(grid, dim)?;
        let r_buf = self.plan_u.solve_raw(&norm.points, nv_pts * dim)?;
        let r_t = transpose_uv(&r_buf, nu_ctrl, nv_pts, dim);
        let p_t = self.plan_v.solve_raw(&r_t, nu_ctrl * dim)?;
        let gp_t = transpose_uv(grad_ctrlpts, nu_ctrl, nv_ctrl, dim);

        let RawVjpSensitivities {
            grad_points: gr_t,
            grad_params: mut grad_pv,
            grad_knots: mut grad_kv,
        } = self.plan_v.vjp_raw_with_sensitivities(
            &r_t,
            &p_t,
            &gp_t,
            nu_ctrl * dim,
            need_v,
            need_kv,
        )?;
        let gr = transpose_uv(&gr_t, nv_pts, nu_ctrl, dim);
        let RawVjpSensitivities {
            grad_points: mut grad_grid,
            grad_params: mut grad_pu,
            grad_knots: mut grad_ku,
        } = self.plan_u.vjp_raw_with_sensitivities(
            &norm.points,
            &r_buf,
            &gr,
            nv_pts * dim,
            need_u,
            need_ku,
        )?;

        let inv_scale = if norm.scale > 0.0 {
            1.0 / norm.scale
        } else {
            0.0
        };
        if let Some(egku) = ext_grad_knots_u {
            if egku.len() != self.plan_u.knots().len() {
                return Err(NurbsError::OutputBufferMismatch {
                    expected: self.plan_u.knots().len(),
                    actual: egku.len(),
                });
            }
            validate_finite_slice(egku, "grad_knots_u")?;
            if need_ku && inv_scale > 0.0 {
                for (dst, &src) in grad_ku.iter_mut().zip(egku.iter()) {
                    *dst += src * inv_scale;
                }
            }
        }
        if let Some(egkv) = ext_grad_knots_v {
            if egkv.len() != self.plan_v.knots().len() {
                return Err(NurbsError::OutputBufferMismatch {
                    expected: self.plan_v.knots().len(),
                    actual: egkv.len(),
                });
            }
            validate_finite_slice(egkv, "grad_knots_v")?;
            if need_kv && inv_scale > 0.0 {
                for (dst, &src) in grad_kv.iter_mut().zip(egkv.iter()) {
                    *dst += src * inv_scale;
                }
            }
        }
        if need_ku {
            pullback_auto_knots(
                self.plan_u.degree(),
                nu_ctrl,
                nu_pts,
                &grad_ku,
                &mut grad_pu,
            );
        }
        if need_kv {
            pullback_auto_knots(
                self.plan_v.degree(),
                nv_ctrl,
                nv_pts,
                &grad_kv,
                &mut grad_pv,
            );
        }
        if let Some(egpu) = ext_grad_params_u {
            if egpu.len() != nu_pts {
                return Err(NurbsError::OutputBufferMismatch {
                    expected: nu_pts,
                    actual: egpu.len(),
                });
            }
            validate_finite_slice(egpu, "grad_params_u")?;
            if need_u && inv_scale > 0.0 {
                for (dst, &src) in grad_pu.iter_mut().zip(egpu.iter()) {
                    *dst += src * inv_scale;
                }
            }
        }
        if let Some(egpv) = ext_grad_params_v {
            if egpv.len() != nv_pts {
                return Err(NurbsError::OutputBufferMismatch {
                    expected: nv_pts,
                    actual: egpv.len(),
                });
            }
            validate_finite_slice(egpv, "grad_params_v")?;
            if need_v && inv_scale > 0.0 {
                for (dst, &src) in grad_pv.iter_mut().zip(egpv.iter()) {
                    *dst += src * inv_scale;
                }
            }
        }

        if need_u {
            let num_u = count_nondegenerate_grid_lines(&norm.points, nu_pts, nv_pts, dim, true);
            if num_u > 0 {
                let scale_u = 1.0 / num_u as f64;
                for l in 0..nv_pts {
                    pullback_param_polyline(
                        &norm.points,
                        None,
                        l,
                        nv_pts,
                        nu_pts,
                        dim,
                        param_method,
                        &grad_pu,
                        scale_u,
                        &mut grad_grid,
                    );
                }
            }
        }
        if need_v {
            let num_v = count_nondegenerate_grid_lines(&norm.points, nu_pts, nv_pts, dim, false);
            if num_v > 0 {
                let scale_v = 1.0 / num_v as f64;
                for k in 0..nu_pts {
                    pullback_param_polyline(
                        &norm.points,
                        None,
                        k * nv_pts,
                        1,
                        nv_pts,
                        dim,
                        param_method,
                        &grad_pv,
                        scale_v,
                        &mut grad_grid,
                    );
                }
            }
        }

        validate_finite_slice(&grad_grid, "grad_grid")?;
        Ok(grad_grid)
    }
}

#[cfg(test)]
mod validation_199 {
    use super::*;

    fn middle_pullback(points: &[f64], dim: usize) -> Vec<f64> {
        let mut grad = vec![0.0; points.len()];
        assert!(pullback_param_polyline(
            points,
            None,
            0,
            1,
            points.len() / dim,
            dim,
            ParamMethod::Centripetal,
            &[0.0, 1.0, 0.0, 0.0][..points.len() / dim],
            1.0,
            &mut grad,
        ));
        grad
    }

    #[test]
    fn validation_199_centripetal_tiny_nonzero_chord() {
        let grad = middle_pullback(&[0.0, 0.0, 0.0, 1e-220, 1.0, 0.0], 2);
        // u1 = sqrt(y)/(sqrt(y) + (1+y²)^(1/4)).
        // At this scale all corrections to ±1/(2 sqrt(y)) round away.
        for (index, expected) in [(0, 0.0), (1, -5e109), (3, 5e109), (4, -5e-111)] {
            assert!(
                (grad[index] - expected).abs() <= 4.0 * f64::EPSILON * expected.abs(),
                "component {index}: got {:e}, expected {expected:e}",
                grad[index]
            );
        }
    }

    #[test]
    fn validation_199_centripetal_tiny_seed_and_chords() {
        let tiny = f64::from_bits(1);
        let mut grad = [0.0; 3];
        assert!(pullback_param_polyline(
            &[0.0, tiny, 2.0 * tiny],
            None,
            0,
            1,
            3,
            1,
            ParamMethod::Centripetal,
            &[0.0, 2.0 * tiny, 0.0],
            1.0,
            &mut grad,
        ));
        // Equal positive lengths d give du1/dd0=1/(8d) and du1/dd1=-1/(8d).
        assert_eq!(grad, [-0.25, 0.5, -0.25]);
    }

    #[test]
    fn validation_199_centripetal_subnormal_diagonal() {
        let tiny = f64::from_bits(1);
        let seed = 2.0_f64.powi(-1000);
        let points = [0.0, 0.0, tiny, tiny, 2.0 * tiny, tiny];
        let forward = parameterize_points(&points, 2, ParamMethod::Centripetal).unwrap();
        let mut grad = [0.0; 6];
        assert!(pullback_param_polyline(
            &points,
            None,
            0,
            1,
            3,
            2,
            ParamMethod::Centripetal,
            &[0.0, seed, 0.0],
            1.0,
            &mut grad,
        ));
        // In units of tiny, the lengths are sqrt(2) and 1. Differentiate
        // sqrt(d0)/(sqrt(d0)+sqrt(d1)) with respect to both lengths.
        let step = 2.0_f64.sqrt().sqrt();
        assert!((forward[1] - step / (1.0 + step)).abs() <= 2.0 * f64::EPSILON);
        let common = (seed / tiny) / (2.0 * (1.0 + step).powi(2));
        let first = common / (step * 2.0_f64.sqrt());
        let second = -common * step;
        for (actual, expected) in
            grad.into_iter()
                .zip([-first, -first, first - second, first, second, 0.0])
        {
            assert!(
                (actual - expected).abs() <= 8.0 * f64::EPSILON * expected.abs(),
                "{actual:e} vs {expected:e}"
            );
        }
    }

    #[test]
    fn validation_199_centripetal_tiny_and_overflowing_chords() {
        let tiny = f64::from_bits(1);
        let huge = 1e308_f64;
        // u1 = sqrt(tiny)/(sqrt(tiny) + sqrt(huge) + sqrt(2*huge)).
        // The two large distances are constant to binary64 precision here.
        let expected = 0.5 / tiny.sqrt() / (huge.sqrt() * (1.0 + 2.0_f64.sqrt()));
        let grad = middle_pullback(&[0.0, tiny, -huge, huge], 1);
        let diagonal = middle_pullback(&[0.0, 0.0, tiny, tiny, -huge, -huge, huge, huge], 2);
        // On the diagonal u1 is unchanged, and by symmetry each partial
        // derivative contributes half the derivative along the diagonal.
        for (actual, expected) in
            grad.into_iter()
                .zip([-expected, expected, 0.0, 0.0])
                .chain(diagonal.into_iter().zip([
                    -0.5 * expected,
                    -0.5 * expected,
                    0.5 * expected,
                    0.5 * expected,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ]))
        {
            assert!(
                (actual - expected).abs() <= 8.0 * f64::EPSILON * expected.abs(),
                "{actual:e} vs {expected:e}"
            );
        }
    }
    #[test]
    fn validation_199_pullback_subnormal_cotangent() {
        let r = 5.0_f64.sqrt().sqrt();
        let s = 10.0_f64.sqrt().sqrt();
        let x = s / (2.0 * r * (r + s).powi(2) * 5.0_f64.sqrt());
        let y = -r / (2.0 * s * (r + s).powi(2) * 10.0_f64.sqrt());
        let expected = [-2.0 * x, -x, 2.0 * x - y, x + 3.0 * y, y, -3.0 * y];
        for k in [
            f64::from_bits(1),
            f64::from_bits(16),
            f64::from_bits(1 << 20),
            1.0,
        ] {
            let points = [0.0, 0.0, 2.0 * k, k, 3.0 * k, -2.0 * k];
            let mut actual = [0.0; 6];
            assert!(pullback_param_polyline(
                &points,
                None,
                0,
                1,
                3,
                2,
                ParamMethod::Centripetal,
                &[0.0, k, 0.0],
                1.0,
                &mut actual,
            ));
            for (a, e) in actual.into_iter().zip(expected) {
                assert!(
                    (a - e).abs() <= 8.0 * f64::EPSILON * e.abs(),
                    "{k:e}: {a:e} vs {e:e}"
                );
            }
        }

        let k = 2.0_f64.powi(-500);
        let cotangent = f64::from_bits(2);
        let mut actual = [0.0; 6];
        assert!(pullback_param_polyline(
            &[0.0, 0.0, k, k, 2.0 * k, 2.0 * k],
            None,
            0,
            1,
            3,
            2,
            ParamMethod::Centripetal,
            &[0.0, cotangent, 0.0],
            1.0,
            &mut actual,
        ));
        let end = (cotangent / k) / 16.0;
        for (a, e) in actual
            .into_iter()
            .zip([-end, -end, 2.0 * end, 2.0 * end, -end, -end])
        {
            assert!(
                (a - e).abs() <= 8.0 * f64::EPSILON * e.abs(),
                "{a:e} vs {e:e}"
            );
        }
    }

    #[test]
    fn validation_199_pullback_transverse_product() {
        let tiny = f64::from_bits(1);
        for (method, expected) in [
            (ParamMethod::Centripetal, -2.0_f64.powi(-62)),
            (ParamMethod::ChordLength, -2.0_f64.powi(-61)),
        ] {
            let mut actual = [0.0; 6];
            assert!(pullback_param_polyline(
                &[0.0, 0.0, 16.0, tiny, 32.0, tiny],
                None,
                0,
                1,
                3,
                2,
                method,
                &[0.0, 2.0_f64.powi(1023), 0.0],
                1.0,
                &mut actual,
            ));
            assert_eq!(
                [actual[1], actual[3], actual[5]],
                [expected, -expected, 0.0]
            );
        }
    }
}
