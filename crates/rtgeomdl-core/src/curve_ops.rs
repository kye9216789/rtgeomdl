use crate::basis::{find_span, find_span_mult};
use crate::bezier::{bernstein, binomial};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::homog::{lift_strided, project_strided, HomogCurve};
use crate::knot::{is_clamped, is_periodic_knots, unique_knots_and_mults};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunkMetric {
    pub chunk_len: usize,
    pub rational: bool,
    pub global_w_min: f64,
    pub global_max_p: f64,
}

impl ChunkMetric {
    pub fn from_curve(curve: &NurbsCurve) -> Self {
        let dim = curve.dim();
        let mut max_p = 0.0_f64;
        for pt in curve.ctrlpts().chunks_exact(dim) {
            let norm = pt.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if norm > max_p {
                max_p = norm;
            }
        }
        match curve.weights() {
            Some(weights) => {
                let w_min = weights.iter().copied().fold(f64::INFINITY, f64::min);
                Self {
                    chunk_len: dim + 1,
                    rational: true,
                    global_w_min: w_min,
                    global_max_p: max_p,
                }
            }
            None => Self {
                chunk_len: dim,
                rational: false,
                global_w_min: 1.0,
                global_max_p: max_p,
            },
        }
    }

    pub fn from_homogeneous_buffer(
        pw: &[f64],
        dim: usize,
        rational: bool,
    ) -> Result<Self, NurbsError> {
        if dim == 0 {
            return Err(NurbsError::InvalidDimension { dim });
        }
        let chunk_len = dim + usize::from(rational);
        if pw.is_empty() {
            return Err(NurbsError::EmptyControlPoints);
        }
        if pw.len() % chunk_len != 0 {
            return Err(NurbsError::ControlPointsShapeMismatch {
                dim: chunk_len,
                actual: pw.len(),
            });
        }
        let mut w_min = if rational { f64::INFINITY } else { 1.0 };
        let mut max_p = 0.0_f64;
        for (idx, chunk) in pw.chunks_exact(chunk_len).enumerate() {
            if rational {
                let w = chunk[dim];
                if !w.is_finite() || w <= 0.0 {
                    return Err(NurbsError::NonPositiveWeight {
                        index: idx,
                        weight: w,
                    });
                }
                if w < w_min {
                    w_min = w;
                }
                let inv_w = 1.0 / w;
                let norm = chunk[..dim]
                    .iter()
                    .map(|&v| {
                        let p = v * inv_w;
                        p * p
                    })
                    .sum::<f64>()
                    .sqrt();
                if norm > max_p {
                    max_p = norm;
                }
            } else {
                let norm = chunk.iter().map(|&v| v * v).sum::<f64>().sqrt();
                if norm > max_p {
                    max_p = norm;
                }
            }
        }
        Ok(Self {
            chunk_len,
            rational,
            global_w_min: w_min,
            global_max_p: max_p,
        })
    }

    #[inline]
    pub fn homog_tol(&self, tol: f64) -> f64 {
        if self.rational {
            tol * self.global_w_min / (1.0 + self.global_max_p)
        } else {
            tol
        }
    }

    #[inline]
    pub fn euclidean_err_bound(&self, homog_err: f64) -> f64 {
        if self.rational {
            homog_err * (1.0 + self.global_max_p) / self.global_w_min
        } else {
            homog_err
        }
    }

    #[inline]
    pub fn max_chunk_distance(&self, a: &[f64], b: &[f64]) -> f64 {
        let mut max_d = 0.0_f64;
        for (ca, cb) in a
            .chunks_exact(self.chunk_len)
            .zip(b.chunks_exact(self.chunk_len))
        {
            let d = ca
                .iter()
                .zip(cb.iter())
                .map(|(&va, &vb)| {
                    let diff = va - vb;
                    diff * diff
                })
                .sum::<f64>()
                .sqrt();
            if d > max_d {
                max_d = d;
            }
        }
        max_d
    }

    #[inline]
    pub fn first_non_positive_weight(&self, super_pt: &[f64]) -> Option<f64> {
        if !self.rational {
            return None;
        }
        let w_idx = self.chunk_len - 1;
        super_pt
            .chunks_exact(self.chunk_len)
            .map(|chunk| chunk[w_idx])
            .find(|&w| !w.is_finite() || w <= 0.0)
    }

    #[inline]
    pub fn all_weights_positive(&self, super_pt: &[f64]) -> bool {
        self.first_non_positive_weight(super_pt).is_none()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RemovalPlan {
    pub removals: usize,
    pub r: usize,
    pub s: usize,
    pub max_homog_err: f64,
    pub pw_work: Vec<f64>,
    pub knots_work: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BezierSegment {
    pub pw: Vec<f64>,
    pub u0: f64,
    pub u1: f64,
}

fn validate_super_buffer(
    pw: &[f64],
    ncomp: usize,
    knots: &[f64],
    degree: usize,
) -> Result<(usize, usize), NurbsError> {
    if ncomp == 0 {
        return Err(NurbsError::InvalidDimension { dim: 0 });
    }
    if pw.is_empty() {
        return Err(NurbsError::EmptyControlPoints);
    }
    if pw.len() % ncomp != 0 {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim: ncomp,
            actual: pw.len(),
        });
    }
    let num_ctrlpts = pw.len() / ncomp;
    if degree == 0 || degree >= num_ctrlpts {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts,
        });
    }
    let expected_knots = num_ctrlpts + degree + 1;
    if knots.len() != expected_knots {
        return Err(NurbsError::InvalidKnotVectorLength {
            expected: expected_knots,
            actual: knots.len(),
        });
    }
    Ok((num_ctrlpts, num_ctrlpts - 1))
}

fn locate_knot_for_insertion(
    n: usize,
    degree: usize,
    u: f64,
    knots: &[f64],
) -> Result<(usize, usize), NurbsError> {
    let u_min = knots[degree];
    let u_max = knots[n + 1];
    if !u.is_finite() || u < u_min || u > u_max {
        return Err(NurbsError::ParameterOutOfDomain {
            u,
            start: u_min,
            end: u_max,
        });
    }
    if u < u_max {
        return find_span_mult(n, degree, u, knots);
    }
    let mut hi = n + 1;
    while hi + 1 < knots.len() && knots[hi + 1] == u {
        hi += 1;
    }
    let mut lo = n + 1;
    while lo > 0 && knots[lo - 1] == u {
        lo -= 1;
    }
    Ok((hi, hi - lo + 1))
}

pub fn insert_knot_kernel(
    pw: &[f64],
    ncomp: usize,
    knots: &[f64],
    degree: usize,
    u: f64,
    times: usize,
) -> Result<(Vec<f64>, Vec<f64>), NurbsError> {
    let (num_ctrlpts, n) = validate_super_buffer(pw, ncomp, knots, degree)?;
    let mp = n + degree + 1;
    let u_min = knots[degree];
    let u_max = knots[num_ctrlpts];
    if !u.is_finite() || u < u_min || u > u_max {
        return Err(NurbsError::ParameterOutOfDomain {
            u,
            start: u_min,
            end: u_max,
        });
    }
    if times == 0 {
        return Ok((pw.to_vec(), knots.to_vec()));
    }
    if is_clamped(knots, degree) && (u == u_min || u == u_max) {
        return Ok((pw.to_vec(), knots.to_vec()));
    }

    let (k, s) = locate_knot_for_insertion(n, degree, u, knots)?;
    let max_allowed = if u == u_min || u == u_max {
        degree + 1
    } else {
        degree
    };
    if s + times > max_allowed {
        return Err(NurbsError::InvalidMultiplicity {
            multiplicity: s + times,
            reason: "knot insertion would exceed allowed multiplicity",
        });
    }
    if k < degree || k - s > n {
        return Err(NurbsError::InvalidSpan {
            span: k,
            degree,
            knots_len: knots.len(),
        });
    }

    let r = times;
    let mut uq = vec![0.0_f64; mp + r + 1];
    uq[..=k].copy_from_slice(&knots[..=k]);
    for i in 1..=r {
        uq[k + i] = u;
    }
    uq[(k + 1 + r)..=(mp + r)].copy_from_slice(&knots[(k + 1)..=mp]);

    let mut qw = vec![0.0_f64; (num_ctrlpts + r) * ncomp];
    let left_end = k - degree;
    qw[..(left_end + 1) * ncomp].copy_from_slice(&pw[..(left_end + 1) * ncomp]);

    let right_start = k - s;
    for i in right_start..=n {
        let src = i * ncomp;
        let dst = (i + r) * ncomp;
        qw[dst..dst + ncomp].copy_from_slice(&pw[src..src + ncomp]);
    }

    let rw_len = right_start - left_end + 1;
    let mut rw = vec![0.0_f64; rw_len * ncomp];
    rw.copy_from_slice(&pw[left_end * ncomp..(right_start + 1) * ncomp]);

    let mut l_idx = 0usize;
    for j in 1..=r {
        l_idx = k - degree + j;
        for i in 0..=(degree - j - s) {
            let denom = knots[i + k + 1] - knots[l_idx + i];
            let alpha = (u - knots[l_idx + i]) / denom;
            let one_minus = 1.0 - alpha;
            let dst = i * ncomp;
            let nxt = (i + 1) * ncomp;
            for c in 0..ncomp {
                rw[dst + c] = alpha * rw[nxt + c] + one_minus * rw[dst + c];
            }
        }
        let q_left = l_idx * ncomp;
        qw[q_left..q_left + ncomp].copy_from_slice(&rw[..ncomp]);
        let q_right = (k + r - j - s) * ncomp;
        let rw_last = (degree - j - s) * ncomp;
        qw[q_right..q_right + ncomp].copy_from_slice(&rw[rw_last..rw_last + ncomp]);
    }

    let mid_start = l_idx + 1;
    let mid_end = k - s;
    for i in mid_start..mid_end {
        let rw_off = (i - l_idx) * ncomp;
        let dst = i * ncomp;
        qw[dst..dst + ncomp].copy_from_slice(&rw[rw_off..rw_off + ncomp]);
    }

    Ok((qw, uq))
}

pub fn eval_corner_cut_kernel(
    pw: &[f64],
    ncomp: usize,
    knots: &[f64],
    degree: usize,
    u: f64,
) -> Result<Vec<f64>, NurbsError> {
    let (num_ctrlpts, n) = validate_super_buffer(pw, ncomp, knots, degree)?;
    let u_min = knots[degree];
    let u_max = knots[num_ctrlpts];
    if !u.is_finite() || u < u_min || u > u_max {
        return Err(NurbsError::ParameterOutOfDomain {
            u,
            start: u_min,
            end: u_max,
        });
    }

    if is_clamped(knots, degree) {
        if u == u_min {
            return Ok(pw[..ncomp].to_vec());
        }
        if u == u_max {
            let off = n * ncomp;
            return Ok(pw[off..off + ncomp].to_vec());
        }
    }

    let (k, s) = locate_knot_for_insertion(n, degree, u, knots)?;
    if s >= degree {
        let idx = if u == u_max && k > n { n } else { k - degree };
        let off = idx * ncomp;
        return Ok(pw[off..off + ncomp].to_vec());
    }

    let r = degree - s;
    let start_cp = k - degree;
    let mut rw = vec![0.0_f64; (r + 1) * ncomp];
    rw.copy_from_slice(&pw[start_cp * ncomp..(start_cp + r + 1) * ncomp]);

    for j in 1..=r {
        for i in 0..=(r - j) {
            let u_lo = knots[start_cp + j + i];
            let u_hi = knots[i + k + 1];
            let alpha = (u - u_lo) / (u_hi - u_lo);
            let one_minus = 1.0 - alpha;
            let dst = i * ncomp;
            let nxt = (i + 1) * ncomp;
            for c in 0..ncomp {
                rw[dst + c] = alpha * rw[nxt + c] + one_minus * rw[dst + c];
            }
        }
    }

    Ok(rw[..ncomp].to_vec())
}

pub fn refine_knots_kernel(
    pw: &[f64],
    ncomp: usize,
    knots: &[f64],
    degree: usize,
    new_knots: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), NurbsError> {
    let (num_ctrlpts, n) = validate_super_buffer(pw, ncomp, knots, degree)?;
    if new_knots.is_empty() {
        return Ok((pw.to_vec(), knots.to_vec()));
    }

    let u_min = knots[degree];
    let u_max = knots[num_ctrlpts];
    for (idx, &x) in new_knots.iter().enumerate() {
        if !x.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "new_knots",
                index: idx,
                value: x,
            });
        }
        if x < u_min || x > u_max {
            return Err(NurbsError::ParameterOutOfDomain {
                u: x,
                start: u_min,
                end: u_max,
            });
        }
        if idx > 0 && new_knots[idx - 1] > x {
            return Err(NurbsError::NonMonotonicKnotVector {
                index: idx - 1,
                prev: new_knots[idx - 1],
                next: x,
            });
        }
    }

    let mut knot_cursor = 0usize;
    let mut run_start = 0usize;
    while run_start < new_knots.len() {
        let x = new_knots[run_start];
        let mut run_end = run_start + 1;
        while run_end < new_knots.len() && new_knots[run_end] == x {
            run_end += 1;
        }
        let add_count = run_end - run_start;
        while knot_cursor < knots.len() && knots[knot_cursor] < x {
            knot_cursor += 1;
        }
        let mut hi = knot_cursor;
        while hi < knots.len() && knots[hi] == x {
            hi += 1;
        }
        let existing = hi - knot_cursor;
        let max_allowed = if x == u_min || x == u_max {
            degree + 1
        } else {
            degree
        };
        if existing + add_count > max_allowed {
            return Err(NurbsError::InvalidMultiplicity {
                multiplicity: existing + add_count,
                reason: "knot refinement would exceed allowed multiplicity",
            });
        }
        run_start = run_end;
    }

    let m = n + degree + 1;
    let r = new_knots.len() - 1;
    let a = find_span(n, degree, new_knots[0], knots)?;
    let b = find_span(n, degree, new_knots[r], knots)? + 1;

    let mut qw = vec![0.0_f64; (num_ctrlpts + r + 1) * ncomp];
    let mut ubar = vec![0.0_f64; m + r + 2];

    qw[..(a - degree + 1) * ncomp].copy_from_slice(&pw[..(a - degree + 1) * ncomp]);
    for j in (b - 1)..=n {
        let src = j * ncomp;
        let dst = (j + r + 1) * ncomp;
        qw[dst..dst + ncomp].copy_from_slice(&pw[src..src + ncomp]);
    }

    ubar[..=a].copy_from_slice(&knots[..=a]);
    ubar[(b + degree + r + 1)..=(m + r + 1)].copy_from_slice(&knots[(b + degree)..=m]);

    let mut i = b + degree - 1;
    let mut k = b + degree + r;

    for j in (0..=r).rev() {
        let xj = new_knots[j];
        while xj <= knots[i] && i > a {
            let src = (i - degree - 1) * ncomp;
            let dst = (k - degree - 1) * ncomp;
            qw[dst..dst + ncomp].copy_from_slice(&pw[src..src + ncomp]);
            ubar[k] = knots[i];
            k -= 1;
            i -= 1;
        }

        let dst0 = (k - degree - 1) * ncomp;
        let src0 = (k - degree) * ncomp;
        qw.copy_within(src0..src0 + ncomp, dst0);

        for l in 1..=degree {
            let ind = k - degree + l;
            let mut alfa = ubar[k + l] - xj;
            let dst = (ind - 1) * ncomp;
            let src = ind * ncomp;
            if alfa.abs() == 0.0 {
                qw.copy_within(src..src + ncomp, dst);
            } else {
                alfa /= ubar[k + l] - knots[i - degree + l];
                let one_minus = 1.0 - alfa;
                for c in 0..ncomp {
                    qw[dst + c] = alfa * qw[dst + c] + one_minus * qw[src + c];
                }
            }
        }
        ubar[k] = xj;
        k -= 1;
    }

    Ok((qw, ubar))
}

pub fn decompose_bezier_kernel(
    pw: &[f64],
    ncomp: usize,
    knots: &[f64],
    degree: usize,
) -> Result<Vec<BezierSegment>, NurbsError> {
    let (_num_ctrlpts, n) = validate_super_buffer(pw, ncomp, knots, degree)?;
    if !is_clamped(knots, degree) {
        return Err(NurbsError::UnclampedKnots);
    }

    let m = n + degree + 1;
    let seg_len = (degree + 1) * ncomp;
    let mut a = degree;
    let mut b = degree + 1;
    let mut segments = Vec::new();

    let mut curr = vec![0.0_f64; seg_len];
    curr.copy_from_slice(&pw[..seg_len]);
    let mut next = vec![0.0_f64; seg_len];
    let mut alphas = vec![0.0_f64; degree];

    while b < m {
        let i_start = b;
        while b < m && knots[b + 1] == knots[b] {
            b += 1;
        }
        let mult = b - i_start + 1;
        let u_a = knots[a];
        let u_b = knots[b];

        if mult < degree {
            let numer = u_b - u_a;
            for j in ((mult + 1)..=degree).rev() {
                alphas[j - mult - 1] = numer / (knots[a + j] - u_a);
            }
            let r = degree - mult;
            for j in 1..=r {
                let save = r - j;
                let s = mult + j;
                for k in (s..=degree).rev() {
                    let alpha = alphas[k - s];
                    let one_minus = 1.0 - alpha;
                    let dst = k * ncomp;
                    let prev = (k - 1) * ncomp;
                    for c in 0..ncomp {
                        curr[dst + c] = alpha * curr[dst + c] + one_minus * curr[prev + c];
                    }
                }
                if b < m {
                    let next_off = save * ncomp;
                    let last_off = degree * ncomp;
                    next[next_off..next_off + ncomp]
                        .copy_from_slice(&curr[last_off..last_off + ncomp]);
                }
            }
        }

        segments.push(BezierSegment {
            pw: curr.clone(),
            u0: u_a,
            u1: u_b,
        });

        if b < m {
            for i in (degree - mult)..=degree {
                let src = (b - degree + i) * ncomp;
                let dst = i * ncomp;
                next[dst..dst + ncomp].copy_from_slice(&pw[src..src + ncomp]);
            }
            std::mem::swap(&mut curr, &mut next);
            a = b;
            b += 1;
        }
    }

    Ok(segments)
}

pub fn clamp_kernel(
    pw: &[f64],
    ncomp: usize,
    knots: &[f64],
    degree: usize,
) -> Result<(Vec<f64>, Vec<f64>), NurbsError> {
    let (num_ctrlpts, _n) = validate_super_buffer(pw, ncomp, knots, degree)?;
    if is_clamped(knots, degree) {
        return Ok((pw.to_vec(), knots.to_vec()));
    }

    let mut cur_pw = pw.to_vec();
    let mut cur_knots = knots.to_vec();

    let u_min = cur_knots[degree];
    let s_left = cur_knots[1..=degree]
        .iter()
        .filter(|&&u| u == u_min)
        .count();
    let r_left = degree - s_left;
    if r_left > 0 {
        let (ins_pw, ins_knots) =
            insert_knot_kernel(&cur_pw, ncomp, &cur_knots, degree, u_min, r_left)?;
        cur_pw = ins_pw[r_left * ncomp..].to_vec();
        cur_knots = ins_knots[r_left..].to_vec();
    }
    cur_knots[0] = u_min;

    let u_max = cur_knots[num_ctrlpts];
    let s_right = cur_knots[num_ctrlpts..(num_ctrlpts + degree)]
        .iter()
        .filter(|&&u| u == u_max)
        .count();
    let r_right = degree - s_right;
    if r_right > 0 {
        let (ins_pw, ins_knots) =
            insert_knot_kernel(&cur_pw, ncomp, &cur_knots, degree, u_max, r_right)?;
        cur_pw = ins_pw[..(num_ctrlpts * ncomp)].to_vec();
        cur_knots = ins_knots[..(num_ctrlpts + degree + 1)].to_vec();
    }
    cur_knots[num_ctrlpts + degree] = u_max;

    Ok((cur_pw, cur_knots))
}

pub fn unclamp_kernel(
    pw: &[f64],
    ncomp: usize,
    knots: &[f64],
    degree: usize,
) -> Result<(Vec<f64>, Vec<f64>), NurbsError> {
    let (_num_ctrlpts, n) = validate_super_buffer(pw, ncomp, knots, degree)?;
    if !is_clamped(knots, degree) {
        return Err(NurbsError::UnclampedKnots);
    }

    let mut out_pw = pw.to_vec();
    let mut out_knots = knots.to_vec();
    let fallback_left = knots[degree + 1] - knots[degree];
    let fallback_right = knots[n + 1] - knots[n];

    if degree >= 2 {
        for i in 0..=(degree - 2) {
            let mut dt = out_knots[n - i + 1] - out_knots[n - i];
            if dt <= 0.0 {
                dt = fallback_left;
            }
            out_knots[degree - i - 1] = out_knots[degree - i] - dt;
            let mut k = degree - 1;
            for j in (0..=i).rev() {
                let alpha =
                    (out_knots[degree] - out_knots[k]) / (out_knots[degree + j + 1] - out_knots[k]);
                let inv = 1.0 / (1.0 - alpha);
                let dst = j * ncomp;
                let nxt = (j + 1) * ncomp;
                for c in 0..ncomp {
                    out_pw[dst + c] = (out_pw[dst + c] - alpha * out_pw[nxt + c]) * inv;
                }
                k -= 1;
            }
        }
    }

    let mut dt0 = out_knots[n - degree + 2] - out_knots[n - degree + 1];
    if dt0 <= 0.0 {
        dt0 = fallback_left;
    }
    out_knots[0] = out_knots[1] - dt0;

    if degree >= 2 {
        for i in 0..=(degree - 2) {
            let mut dt = out_knots[degree + i + 1] - out_knots[degree + i];
            if dt <= 0.0 {
                dt = fallback_right;
            }
            out_knots[n + i + 2] = out_knots[n + i + 1] + dt;
            for j in (0..=i).rev() {
                let alpha = (out_knots[n + 1] - out_knots[n - j])
                    / (out_knots[n - j + i + 2] - out_knots[n - j]);
                let inv = 1.0 / alpha;
                let one_minus = 1.0 - alpha;
                let dst = (n - j) * ncomp;
                let prev = (n - j - 1) * ncomp;
                for c in 0..ncomp {
                    out_pw[dst + c] = (out_pw[dst + c] - one_minus * out_pw[prev + c]) * inv;
                }
            }
        }
    }

    let mut dtm = out_knots[2 * degree] - out_knots[2 * degree - 1];
    if dtm <= 0.0 {
        dtm = fallback_right;
    }
    out_knots[n + degree + 1] = out_knots[n + degree] + dtm;

    Ok((out_pw, out_knots))
}

pub fn reverse_kernel(
    pw: &[f64],
    ncomp: usize,
    knots: &[f64],
    degree: usize,
) -> Result<(Vec<f64>, Vec<f64>), NurbsError> {
    let (num_ctrlpts, n) = validate_super_buffer(pw, ncomp, knots, degree)?;
    let mut rev_pw = vec![0.0_f64; pw.len()];
    for i in 0..num_ctrlpts {
        let src = (n - i) * ncomp;
        let dst = i * ncomp;
        rev_pw[dst..dst + ncomp].copy_from_slice(&pw[src..src + ncomp]);
    }

    let m = knots.len() - 1;
    let mirror = knots[degree] + knots[n + 1];
    let mut rev_knots = vec![0.0_f64; knots.len()];
    for j in 0..=m {
        rev_knots[j] = mirror - knots[m - j];
    }

    Ok((rev_pw, rev_knots))
}

fn curve_from_homog(hc: &HomogCurve) -> Result<NurbsCurve, NurbsError> {
    let (ctrlpts, weights) = hc.to_euclidean()?;
    NurbsCurve::new(hc.degree, hc.dim, ctrlpts, hc.knots.clone(), weights)
}

fn curve_to_homog(curve: &NurbsCurve) -> Result<HomogCurve, NurbsError> {
    HomogCurve::from_euclidean(
        curve.degree(),
        curve.dim(),
        curve.ctrlpts(),
        curve.knots().to_vec(),
        curve.weights(),
    )
}

impl NurbsCurve {
    pub fn is_periodic(&self, tol: f64) -> bool {
        let p = self.degree();
        let num_ctrlpts = self.num_ctrlpts();
        if num_ctrlpts < 2 * p || !is_periodic_knots(self.knots(), p, tol) {
            return false;
        }
        let dim = self.dim();
        let ctrlpts = self.ctrlpts();
        let wrap_start = num_ctrlpts - p;
        for j in 0..p {
            let a = &ctrlpts[j * dim..(j + 1) * dim];
            let b = &ctrlpts[(wrap_start + j) * dim..(wrap_start + j + 1) * dim];
            let dist_sq: f64 = a
                .iter()
                .zip(b.iter())
                .map(|(&va, &vb)| {
                    let d = va - vb;
                    d * d
                })
                .sum();
            if dist_sq.sqrt() > tol {
                return false;
            }
        }
        if let Some(w) = self.weights() {
            for j in 0..p {
                if (w[j] - w[wrap_start + j]).abs() > tol {
                    return false;
                }
            }
        }
        true
    }

    pub fn insert_knot(&self, u: f64, times: usize) -> Result<NurbsCurve, NurbsError> {
        let (u_min, u_max) = self.domain();
        if !u.is_finite() || u < u_min || u > u_max {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
        if times == 0 || (self.is_clamped() && (u == u_min || u == u_max)) {
            return Ok(self.clone());
        }
        let hc = curve_to_homog(self)?;
        let (pw, knots) = insert_knot_kernel(&hc.pw, hc.ncomp(), &hc.knots, hc.degree, u, times)?;
        curve_from_homog(&HomogCurve {
            degree: hc.degree,
            dim: hc.dim,
            rational: hc.rational,
            pw,
            knots,
        })
    }

    pub fn eval_corner_cut(&self, u: f64) -> Result<Vec<f64>, NurbsError> {
        let hc = curve_to_homog(self)?;
        let pt_w = eval_corner_cut_kernel(&hc.pw, hc.ncomp(), &hc.knots, hc.degree, u)?;
        if !hc.rational {
            return Ok(pt_w);
        }
        let mut pt = vec![0.0_f64; hc.dim];
        let mut w = [0.0_f64; 1];
        project_strided(&pt_w, hc.dim, &mut pt, &mut w)?;
        Ok(pt)
    }

    pub fn refine_knots(&self, new_knots: &[f64]) -> Result<NurbsCurve, NurbsError> {
        if new_knots.is_empty() {
            return Ok(self.clone());
        }
        let hc = curve_to_homog(self)?;
        let (pw, knots) = refine_knots_kernel(&hc.pw, hc.ncomp(), &hc.knots, hc.degree, new_knots)?;
        curve_from_homog(&HomogCurve {
            degree: hc.degree,
            dim: hc.dim,
            rational: hc.rational,
            pw,
            knots,
        })
    }

    pub fn split(&self, u: f64) -> Result<(NurbsCurve, NurbsCurve), NurbsError> {
        let (u_min, u_max) = self.domain();
        if !u.is_finite() || u <= u_min || u >= u_max {
            return Err(NurbsError::InvalidRange {
                reason: "split parameter must lie strictly inside the curve domain",
            });
        }
        let p = self.degree();
        let n = self.num_ctrlpts() - 1;
        let (k, s) = find_span_mult(n, p, u, self.knots())?;
        let r = p.saturating_sub(s);

        let hc = curve_to_homog(self)?;
        let ncomp = hc.ncomp();
        let (ins_pw, ins_knots) = insert_knot_kernel(&hc.pw, ncomp, &hc.knots, p, u, r)?;

        let k_new = k + r;
        let split_cp = k_new - p;

        let left_pw = ins_pw[..(split_cp + 1) * ncomp].to_vec();
        let mut left_knots = Vec::with_capacity(k_new + 2);
        left_knots.extend_from_slice(&ins_knots[..=k_new]);
        left_knots.push(u);

        let right_pw = ins_pw[(split_cp * ncomp)..].to_vec();
        let mut right_knots = Vec::with_capacity(ins_knots.len() - (k_new - p + 1) + 1);
        right_knots.push(u);
        right_knots.extend_from_slice(&ins_knots[(k_new - p + 1)..]);

        let left = curve_from_homog(&HomogCurve {
            degree: p,
            dim: hc.dim,
            rational: hc.rational,
            pw: left_pw,
            knots: left_knots,
        })?;
        let right = curve_from_homog(&HomogCurve {
            degree: p,
            dim: hc.dim,
            rational: hc.rational,
            pw: right_pw,
            knots: right_knots,
        })?;
        Ok((left, right))
    }

    pub fn decompose_bezier(&self) -> Result<Vec<NurbsCurve>, NurbsError> {
        let hc = curve_to_homog(self)?;
        let p = hc.degree;
        let segments = decompose_bezier_kernel(&hc.pw, hc.ncomp(), &hc.knots, p)?;
        let mut curves = Vec::with_capacity(segments.len());
        for seg in segments {
            let mut knots = Vec::with_capacity(2 * (p + 1));
            knots.extend(std::iter::repeat_n(seg.u0, p + 1));
            knots.extend(std::iter::repeat_n(seg.u1, p + 1));
            curves.push(curve_from_homog(&HomogCurve {
                degree: p,
                dim: hc.dim,
                rational: hc.rational,
                pw: seg.pw,
                knots,
            })?);
        }
        Ok(curves)
    }

    pub fn clamp(&self) -> Result<NurbsCurve, NurbsError> {
        if self.is_clamped() {
            return Ok(self.clone());
        }
        let hc = curve_to_homog(self)?;
        let (pw, knots) = clamp_kernel(&hc.pw, hc.ncomp(), &hc.knots, hc.degree)?;
        curve_from_homog(&HomogCurve {
            degree: hc.degree,
            dim: hc.dim,
            rational: hc.rational,
            pw,
            knots,
        })
    }

    pub fn unclamp(&self) -> Result<NurbsCurve, NurbsError> {
        let hc = curve_to_homog(self)?;
        let (pw, knots) = unclamp_kernel(&hc.pw, hc.ncomp(), &hc.knots, hc.degree)?;
        curve_from_homog(&HomogCurve {
            degree: hc.degree,
            dim: hc.dim,
            rational: hc.rational,
            pw,
            knots,
        })
    }

    pub fn reverse(&self) -> Result<NurbsCurve, NurbsError> {
        let (rev_ctrlpts, rev_knots) =
            reverse_kernel(self.ctrlpts(), self.dim(), self.knots(), self.degree())?;
        let rev_weights = self.weights().map(|w| w.iter().rev().copied().collect());
        NurbsCurve::new(
            self.degree(),
            self.dim(),
            rev_ctrlpts,
            rev_knots,
            rev_weights,
        )
    }

    pub fn transform_affine(
        &self,
        matrix: &[f64],
        translation: &[f64],
    ) -> Result<NurbsCurve, NurbsError> {
        let dim = self.dim();
        if matrix.len() != dim * dim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: dim * dim,
                actual: matrix.len(),
            });
        }
        if translation.len() != dim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: dim,
                actual: translation.len(),
            });
        }
        for (idx, &v) in matrix.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "affine_matrix",
                    index: idx,
                    value: v,
                });
            }
        }
        for (idx, &v) in translation.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "translation",
                    index: idx,
                    value: v,
                });
            }
        }

        let num_ctrlpts = self.num_ctrlpts();
        let src = self.ctrlpts();
        let mut out_ctrlpts = vec![0.0_f64; src.len()];
        for i in 0..num_ctrlpts {
            let p_in = &src[i * dim..(i + 1) * dim];
            let p_out = &mut out_ctrlpts[i * dim..(i + 1) * dim];
            for r in 0..dim {
                let row = &matrix[r * dim..(r + 1) * dim];
                let mut acc = translation[r];
                for c in 0..dim {
                    acc += row[c] * p_in[c];
                }
                p_out[r] = acc;
            }
        }

        NurbsCurve::new(
            self.degree(),
            dim,
            out_ctrlpts,
            self.knots().to_vec(),
            self.weights().map(|w| w.to_vec()),
        )
    }

    pub fn transform_projective(&self, matrix: &[f64]) -> Result<NurbsCurve, NurbsError> {
        let dim = self.dim();
        let hdim = dim + 1;
        if matrix.len() != hdim * hdim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: hdim * hdim,
                actual: matrix.len(),
            });
        }
        for (idx, &v) in matrix.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "projective_matrix",
                    index: idx,
                    value: v,
                });
            }
        }

        let num_ctrlpts = self.num_ctrlpts();
        let mut pw_in = vec![0.0_f64; num_ctrlpts * hdim];
        match self.weights() {
            Some(w) => lift_strided(self.ctrlpts(), w, dim, &mut pw_in)?,
            None => {
                let ones = vec![1.0_f64; num_ctrlpts];
                lift_strided(self.ctrlpts(), &ones, dim, &mut pw_in)?;
            }
        }

        let mut pw_out = vec![0.0_f64; num_ctrlpts * hdim];
        for i in 0..num_ctrlpts {
            let v_in = &pw_in[i * hdim..(i + 1) * hdim];
            let v_out = &mut pw_out[i * hdim..(i + 1) * hdim];
            for r in 0..hdim {
                let row = &matrix[r * hdim..(r + 1) * hdim];
                let mut acc = 0.0;
                for c in 0..hdim {
                    acc += row[c] * v_in[c];
                }
                v_out[r] = acc;
            }
        }

        let mut out_ctrlpts = vec![0.0_f64; num_ctrlpts * dim];
        let mut out_weights = vec![0.0_f64; num_ctrlpts];
        project_strided(&pw_out, dim, &mut out_ctrlpts, &mut out_weights)?;

        let w0 = out_weights[0];
        let all_equal = out_weights
            .iter()
            .all(|&w| (w - w0).abs() <= 1e-14 * w0.abs().max(1.0));
        let weights_opt = if all_equal && !self.is_rational() {
            None
        } else {
            Some(out_weights)
        };

        NurbsCurve::new(
            self.degree(),
            dim,
            out_ctrlpts,
            self.knots().to_vec(),
            weights_opt,
        )
    }

    pub fn reparameterize_linear(&self, s_min: f64, s_max: f64) -> Result<NurbsCurve, NurbsError> {
        if !s_min.is_finite() || !s_max.is_finite() || s_min >= s_max {
            return Err(NurbsError::DegenerateDomain {
                start: s_min,
                end: s_max,
            });
        }
        let (u_min, u_max) = self.domain();
        let scale = (s_max - s_min) / (u_max - u_min);
        let mut new_knots: Vec<f64> = self
            .knots()
            .iter()
            .map(|&u| s_min + (u - u_min) * scale)
            .collect();
        let p = self.degree();
        let num_ctrlpts = self.num_ctrlpts();
        if is_clamped(self.knots(), p) {
            for k in &mut new_knots[..=p] {
                *k = s_min;
            }
            for k in &mut new_knots[num_ctrlpts..] {
                *k = s_max;
            }
        } else {
            new_knots[p] = s_min;
            new_knots[num_ctrlpts] = s_max;
        }
        NurbsCurve::new(
            p,
            self.dim(),
            self.ctrlpts().to_vec(),
            new_knots,
            self.weights().map(|w| w.to_vec()),
        )
    }

    pub fn reparameterize_mobius(
        &self,
        alpha: f64,
        beta: f64,
        gamma: f64,
        delta: f64,
    ) -> Result<NurbsCurve, NurbsError> {
        if !alpha.is_finite() || !beta.is_finite() || !gamma.is_finite() || !delta.is_finite() {
            return Err(NurbsError::InvalidParameters {
                reason: "Mobius coefficients must be finite",
            });
        }
        let det = alpha * delta - beta * gamma;
        if !det.is_finite() || det <= 0.0 {
            return Err(NurbsError::InvalidParameters {
                reason: "Mobius transform requires alpha * delta - beta * gamma > 0",
            });
        }

        let knots = self.knots();
        let first_denom = -gamma * knots[0] + alpha;
        if !first_denom.is_finite() || first_denom == 0.0 {
            return Err(NurbsError::InvalidRange {
                reason: "Mobius transform has a pole at a knot value",
            });
        }
        let sign = if first_denom < 0.0 { -1.0 } else { 1.0 };
        let a = alpha * sign;
        let b = beta * sign;
        let g = gamma * sign;
        let d = delta * sign;

        let mut new_knots = Vec::with_capacity(knots.len());
        for &u in knots {
            let denom = -g * u + a;
            if !denom.is_finite() || denom <= 0.0 {
                return Err(NurbsError::InvalidRange {
                    reason: "Mobius transform has a pole inside the knot span",
                });
            }
            let s = (d * u - b) / denom;
            if !s.is_finite() {
                return Err(NurbsError::InvalidRange {
                    reason: "Mobius knot mapping produced a non-finite knot",
                });
            }
            new_knots.push(s);
        }

        let p = self.degree();
        let num_ctrlpts = self.num_ctrlpts();
        let mut log_scales = Vec::with_capacity(num_ctrlpts);
        for i in 0..num_ctrlpts {
            let mut log_prod = 0.0_f64;
            for k in 1..=p {
                let factor = g * new_knots[i + k] + d;
                if !factor.is_finite() || factor <= 0.0 {
                    return Err(NurbsError::InvalidRange {
                        reason: "Mobius transform has a pole in the target parameter domain",
                    });
                }
                log_prod += factor.ln();
            }
            log_scales.push(log_prod);
        }

        let log_anchor = log_scales[0];
        let mut new_weights = Vec::with_capacity(num_ctrlpts);
        for (i, &log_s) in log_scales.iter().enumerate() {
            let base_w = self.weights().map_or(1.0, |w| w[i]);
            let w_i = base_w * (log_s - log_anchor).exp();
            if !w_i.is_finite() || w_i <= 0.0 {
                return Err(NurbsError::NonPositiveWeight {
                    index: i,
                    weight: w_i,
                });
            }
            new_weights.push(w_i);
        }

        let weights_opt = if g == 0.0 && !self.is_rational() {
            None
        } else {
            Some(new_weights)
        };

        NurbsCurve::new(
            p,
            self.dim(),
            self.ctrlpts().to_vec(),
            new_knots,
            weights_opt,
        )
    }

    pub fn remove_knot(
        &self,
        u: f64,
        num: usize,
        tol: f64,
    ) -> Result<(NurbsCurve, usize), NurbsError> {
        if !u.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "u",
                index: 0,
                value: u,
            });
        }
        if !tol.is_finite() || tol < 0.0 {
            return Err(NurbsError::InvalidRange {
                reason: "knot removal tolerance must be finite and non-negative",
            });
        }
        let (u_min, u_max) = self.domain();
        if num == 0 || u <= u_min || u >= u_max {
            return Ok((self.clone(), 0));
        }

        let p = self.degree();
        let n = self.num_ctrlpts() - 1;
        let (r, s) = find_span_mult(n, p, u, self.knots())?;
        if s == 0 || self.knots()[r] != u {
            return Ok((self.clone(), 0));
        }

        let hc = curve_to_homog(self)?;
        let metric = ChunkMetric::from_curve(self);
        let (pw, knots, removed) =
            remove_knot_kernel(&hc.pw, hc.ncomp(), &hc.knots, p, r, s, num, tol, metric)?;
        if removed == 0 {
            return Ok((self.clone(), 0));
        }
        let curve = curve_from_homog(&HomogCurve {
            degree: p,
            dim: hc.dim,
            rational: hc.rational,
            pw,
            knots,
        })?;
        Ok((curve, removed))
    }

    pub fn elevate_degree(&self, times: usize) -> Result<NurbsCurve, NurbsError> {
        if times == 0 {
            if !self.is_clamped() {
                return Err(NurbsError::UnclampedKnots);
            }
            return Ok(self.clone());
        }
        let hc = curve_to_homog(self)?;
        let metric = ChunkMetric::from_curve(self);
        let (pw, knots) =
            elevate_degree_kernel(&hc.pw, hc.ncomp(), &hc.knots, hc.degree, times, metric)?;
        curve_from_homog(&HomogCurve {
            degree: hc.degree + times,
            dim: hc.dim,
            rational: hc.rational,
            pw,
            knots,
        })
    }

    pub fn degree_reduce(&self, tol: f64) -> Result<(NurbsCurve, f64), NurbsError> {
        if !tol.is_finite() || tol < 0.0 {
            return Err(NurbsError::InvalidRange {
                reason: "degree reduction tolerance must be finite and non-negative",
            });
        }
        let hc = curve_to_homog(self)?;
        let metric = ChunkMetric::from_curve(self);
        let (pw, knots, max_err) =
            degree_reduce_kernel(&hc.pw, hc.ncomp(), &hc.knots, hc.degree, tol, metric)?;
        let curve = curve_from_homog(&HomogCurve {
            degree: hc.degree - 1,
            dim: hc.dim,
            rational: hc.rational,
            pw,
            knots,
        })?;
        Ok((curve, max_err))
    }
}

struct RemovalWindow {
    degree: usize,
    u: f64,
    first: isize,
    last: isize,
    t: isize,
}

struct RemovalStepResult {
    dist: f64,
    weights_ok: bool,
    off: isize,
}

fn eval_removal_step(
    pw_work: &[f64],
    ncomp: usize,
    knots: &[f64],
    win: RemovalWindow,
    metric: ChunkMetric,
    temp: &mut [f64],
    blended: &mut [f64],
) -> RemovalStepResult {
    let ord = (win.degree + 1) as isize;
    let off = win.first - 1;
    let first_src = (off as usize) * ncomp;
    temp[..ncomp].copy_from_slice(&pw_work[first_src..first_src + ncomp]);

    let last_idx = (win.last + 1 - off) as usize;
    let last_src = ((win.last + 1) as usize) * ncomp;
    temp[last_idx * ncomp..(last_idx + 1) * ncomp]
        .copy_from_slice(&pw_work[last_src..last_src + ncomp]);

    let mut i = win.first;
    let mut j = win.last;
    let mut ii = 1isize;
    let mut jj = win.last - off;
    let mut weights_ok = true;

    while j - i > win.t {
        let iu = i as usize;
        let ju = j as usize;
        let alfi = (win.u - knots[iu]) / (knots[(i + ord + win.t) as usize] - knots[iu]);
        let alfj = (win.u - knots[(j - win.t) as usize])
            / (knots[(j + ord) as usize] - knots[(j - win.t) as usize]);

        let dst_i = (ii as usize) * ncomp;
        let prev_i = ((ii - 1) as usize) * ncomp;
        let src_i = iu * ncomp;
        let one_minus_i = 1.0 - alfi;
        let inv_i = 1.0 / alfi;
        for c in 0..ncomp {
            temp[dst_i + c] = (pw_work[src_i + c] - one_minus_i * temp[prev_i + c]) * inv_i;
        }
        if !metric.all_weights_positive(&temp[dst_i..dst_i + ncomp]) {
            weights_ok = false;
        }

        let dst_j = (jj as usize) * ncomp;
        let next_j = ((jj + 1) as usize) * ncomp;
        let src_j = ju * ncomp;
        let inv_j = 1.0 / (1.0 - alfj);
        for c in 0..ncomp {
            temp[dst_j + c] = (pw_work[src_j + c] - alfj * temp[next_j + c]) * inv_j;
        }
        if !metric.all_weights_positive(&temp[dst_j..dst_j + ncomp]) {
            weights_ok = false;
        }

        i += 1;
        ii += 1;
        j -= 1;
        jj -= 1;
    }

    let dist = if j - i < win.t {
        let a_off = ((ii - 1) as usize) * ncomp;
        let b_off = ((jj + 1) as usize) * ncomp;
        metric.max_chunk_distance(&temp[a_off..a_off + ncomp], &temp[b_off..b_off + ncomp])
    } else {
        let iu = i as usize;
        let alfi = (win.u - knots[iu]) / (knots[(i + ord + win.t) as usize] - knots[iu]);
        let one_minus_i = 1.0 - alfi;
        let a_off = ((ii + win.t + 1) as usize) * ncomp;
        let b_off = ((ii - 1) as usize) * ncomp;
        for c in 0..ncomp {
            blended[c] = alfi * temp[a_off + c] + one_minus_i * temp[b_off + c];
        }
        let src_i = iu * ncomp;
        metric.max_chunk_distance(&pw_work[src_i..src_i + ncomp], blended)
    };

    RemovalStepResult {
        dist,
        weights_ok,
        off,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn removal_bound(
    pw: &[f64],
    ncomp: usize,
    knots: &[f64],
    degree: usize,
    r: usize,
    s: usize,
    metric: ChunkMetric,
) -> Result<f64, NurbsError> {
    let (_num_ctrlpts, n) = validate_super_buffer(pw, ncomp, knots, degree)?;
    if ncomp % metric.chunk_len != 0 {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim: metric.chunk_len,
            actual: ncomp,
        });
    }
    if s == 0 || r <= degree || r > n || r < degree + s {
        return Err(NurbsError::InvalidSpan {
            span: r,
            degree,
            knots_len: knots.len(),
        });
    }

    let u = knots[r];
    let win = RemovalWindow {
        degree,
        u,
        first: (r - degree) as isize,
        last: (r - s) as isize,
        t: 0,
    };
    let mut temp = vec![0.0_f64; (2 * degree + 1) * ncomp];
    let mut blended = vec![0.0_f64; ncomp];
    let step = eval_removal_step(pw, ncomp, knots, win, metric, &mut temp, &mut blended);
    if !step.weights_ok {
        return Ok(f64::INFINITY);
    }
    Ok(step.dist)
}

#[allow(clippy::too_many_arguments)]
pub fn removal_try(
    pw: &[f64],
    ncomp: usize,
    knots: &[f64],
    degree: usize,
    r: usize,
    s: usize,
    num: usize,
    tol: f64,
    metric: ChunkMetric,
) -> Result<RemovalPlan, NurbsError> {
    let (_num_ctrlpts, n) = validate_super_buffer(pw, ncomp, knots, degree)?;
    if ncomp % metric.chunk_len != 0 {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim: metric.chunk_len,
            actual: ncomp,
        });
    }
    if tol.is_nan() {
        return Err(NurbsError::InvalidRange {
            reason: "knot removal tolerance must not be NaN",
        });
    }
    if tol < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "knot removal tolerance must be non-negative",
        });
    }

    let pw_work = pw.to_vec();
    let knots_work = knots.to_vec();
    if num == 0 || s == 0 || r <= degree || r > n || r < degree + s {
        return Ok(RemovalPlan {
            removals: 0,
            r,
            s,
            max_homog_err: 0.0,
            pw_work,
            knots_work,
        });
    }

    let mut pw_work = pw_work;
    let u = knots[r];
    let max_removals = num.min(s);
    let tol_w = if tol.is_infinite() {
        f64::INFINITY
    } else {
        metric.homog_tol(tol)
    };

    let mut first = (r - degree) as isize;
    let mut last = (r - s) as isize;
    let mut temp = vec![0.0_f64; (2 * degree + 1) * ncomp];
    let mut blended = vec![0.0_f64; ncomp];
    let mut actual_removals = 0usize;
    let mut max_homog_err = 0.0_f64;

    for t in 0..max_removals {
        let ti = t as isize;
        let step = eval_removal_step(
            &pw_work,
            ncomp,
            &knots_work,
            RemovalWindow {
                degree,
                u,
                first,
                last,
                t: ti,
            },
            metric,
            &mut temp,
            &mut blended,
        );
        if !step.weights_ok || !step.dist.is_finite() || step.dist > tol_w {
            break;
        }
        if step.dist > max_homog_err {
            max_homog_err = step.dist;
        }

        let mut i = first;
        let mut j = last;
        while j - i > ti {
            let src_i = ((i - step.off) as usize) * ncomp;
            let dst_i = (i as usize) * ncomp;
            pw_work[dst_i..dst_i + ncomp].copy_from_slice(&temp[src_i..src_i + ncomp]);

            let src_j = ((j - step.off) as usize) * ncomp;
            let dst_j = (j as usize) * ncomp;
            pw_work[dst_j..dst_j + ncomp].copy_from_slice(&temp[src_j..src_j + ncomp]);

            i += 1;
            j -= 1;
        }

        first -= 1;
        last += 1;
        actual_removals += 1;
    }

    Ok(RemovalPlan {
        removals: actual_removals,
        r,
        s,
        max_homog_err,
        pw_work,
        knots_work,
    })
}

pub fn removal_commit(mut plan: RemovalPlan, ncomp: usize, degree: usize) -> (Vec<f64>, Vec<f64>) {
    let t = plan.removals;
    if t == 0 {
        return (plan.pw_work, plan.knots_work);
    }

    let n = plan.pw_work.len() / ncomp - 1;
    let m = plan.knots_work.len() - 1;
    for k in (plan.r + 1)..=m {
        plan.knots_work[k - t] = plan.knots_work[k];
    }
    plan.knots_work.truncate(m + 1 - t);

    let fout = (2 * plan.r - plan.s - degree) / 2;
    let mut j = fout;
    let mut i = fout;
    for k in 1..t {
        if k % 2 == 1 {
            i += 1;
        } else {
            j -= 1;
        }
    }
    for k in (i + 1)..=n {
        let src = k * ncomp;
        let dst = j * ncomp;
        plan.pw_work.copy_within(src..src + ncomp, dst);
        j += 1;
    }
    plan.pw_work.truncate((n + 1 - t) * ncomp);

    (plan.pw_work, plan.knots_work)
}

#[allow(clippy::too_many_arguments)]
pub fn remove_knot_kernel(
    pw: &[f64],
    ncomp: usize,
    knots: &[f64],
    degree: usize,
    r: usize,
    s: usize,
    num: usize,
    tol: f64,
    metric: ChunkMetric,
) -> Result<(Vec<f64>, Vec<f64>, usize), NurbsError> {
    let plan = removal_try(pw, ncomp, knots, degree, r, s, num, tol, metric)?;
    let removed = plan.removals;
    let (out_pw, out_knots) = removal_commit(plan, ncomp, degree);
    Ok((out_pw, out_knots, removed))
}

fn reassemble_with_joint_removal<F>(
    segments: &[BezierSegment],
    ncomp: usize,
    q: usize,
    mut plan_joint: F,
) -> Result<(Vec<f64>, Vec<f64>), NurbsError>
where
    F: FnMut(usize, &[f64], &[f64], usize, usize) -> Result<Option<RemovalPlan>, NurbsError>,
{
    let k_seg = segments.len();
    let mut out_pw = Vec::with_capacity((k_seg * q + 1) * ncomp);
    let mut out_kn = Vec::with_capacity(k_seg * q + q + 2);
    out_pw.extend_from_slice(&segments[0].pw);
    out_kn.extend(std::iter::repeat_n(segments[0].u0, q + 1));

    let mut wpw = Vec::with_capacity((2 * q + 1) * ncomp);
    let mut wkn = Vec::with_capacity(3 * q + 2);

    for k in 1..k_seg {
        let seg = &segments[k];
        let joint = out_pw.len() / ncomp - 1;
        let lo = joint - q;

        wpw.clear();
        wpw.extend_from_slice(&out_pw[lo * ncomp..]);
        wpw.extend_from_slice(&seg.pw[ncomp..]);

        wkn.clear();
        wkn.extend_from_slice(&out_kn[lo..]);
        wkn.extend(std::iter::repeat_n(seg.u0, q));
        wkn.extend(std::iter::repeat_n(seg.u1, q));
        wkn.push(if k + 1 < k_seg {
            segments[k + 1].u1
        } else {
            seg.u1
        });

        match plan_joint(k - 1, &wpw, &wkn, 2 * q, q)? {
            Some(plan) if plan.removals > 0 => {
                let t = plan.removals;
                let (npw, nkn) = removal_commit(plan, ncomp, q);
                out_pw.truncate(lo * ncomp);
                out_pw.extend_from_slice(&npw);
                out_kn.truncate(lo);
                out_kn.extend_from_slice(&nkn[..=2 * q - t]);
            }
            _ => {
                out_pw.extend_from_slice(&seg.pw[ncomp..]);
                out_kn.extend(std::iter::repeat_n(seg.u0, q));
            }
        }
    }

    out_kn.extend(std::iter::repeat_n(segments[k_seg - 1].u1, q + 1));
    Ok((out_pw, out_kn))
}

pub fn elevate_degree_kernel(
    pw: &[f64],
    ncomp: usize,
    knots: &[f64],
    degree: usize,
    times: usize,
    metric: ChunkMetric,
) -> Result<(Vec<f64>, Vec<f64>), NurbsError> {
    let (_num_ctrlpts, _n) = validate_super_buffer(pw, ncomp, knots, degree)?;
    if !is_clamped(knots, degree) {
        return Err(NurbsError::UnclampedKnots);
    }
    if times == 0 {
        return Ok((pw.to_vec(), knots.to_vec()));
    }

    let ph = degree + times;
    let mut bezalfs = vec![0.0_f64; (ph + 1) * (degree + 1)];
    for i in 0..=ph {
        let inv = 1.0 / binomial(ph, i);
        let j_min = i.saturating_sub(times);
        let j_max = degree.min(i);
        for j in j_min..=j_max {
            bezalfs[i * (degree + 1) + j] = inv * binomial(degree, j) * binomial(times, i - j);
        }
    }

    let unique = unique_knots_and_mults(knots)?;
    let segments = decompose_bezier_kernel(pw, ncomp, knots, degree)?;
    let mut elevated_segments = Vec::with_capacity(segments.len());
    for seg in &segments {
        let mut ebpts = vec![0.0_f64; (ph + 1) * ncomp];
        for i in 0..=ph {
            let j_min = i.saturating_sub(times);
            let j_max = degree.min(i);
            let dst = i * ncomp;
            for j in j_min..=j_max {
                let coeff = bezalfs[i * (degree + 1) + j];
                let src = j * ncomp;
                for c in 0..ncomp {
                    ebpts[dst + c] += coeff * seg.pw[src + c];
                }
            }
        }
        elevated_segments.push(BezierSegment {
            pw: ebpts,
            u0: seg.u0,
            u1: seg.u1,
        });
    }

    reassemble_with_joint_removal(&elevated_segments, ncomp, ph, |j, wpw, wkn, r, s| {
        let remove_count = degree.saturating_sub(unique[j + 1].1);
        if remove_count == 0 {
            return Ok(None);
        }
        let plan = removal_try(
            wpw,
            ncomp,
            wkn,
            ph,
            r,
            s,
            remove_count,
            f64::INFINITY,
            metric,
        )?;
        if plan.removals != remove_count {
            return Err(NurbsError::ConvergenceFailure {
                reason: "degree elevation knot re-assembly failed",
                iterations: plan.removals,
            });
        }
        Ok(Some(plan))
    })
}

pub fn degree_reduce_bezier_kernel(
    bpts: &[f64],
    ncomp: usize,
    degree: usize,
    metric: ChunkMetric,
) -> Result<(Vec<f64>, f64), NurbsError> {
    if ncomp == 0 || ncomp % metric.chunk_len != 0 {
        return Err(NurbsError::InvalidDimension { dim: ncomp });
    }
    if degree < 2 {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts: degree + 1,
        });
    }
    let expected = (degree + 1) * ncomp;
    if bpts.len() != expected {
        return Err(NurbsError::OutputBufferMismatch {
            expected,
            actual: bpts.len(),
        });
    }

    let p = degree;
    let r = (p - 1) / 2;
    let mut rbpts = vec![0.0_f64; p * ncomp];
    rbpts[..ncomp].copy_from_slice(&bpts[..ncomp]);
    rbpts[(p - 1) * ncomp..p * ncomp].copy_from_slice(&bpts[p * ncomp..(p + 1) * ncomp]);

    let pf = p as f64;
    let max_err = if p % 2 == 0 {
        for i in 1..=r {
            let alpha = i as f64 / pf;
            let inv = 1.0 / (1.0 - alpha);
            let dst = i * ncomp;
            let prev = (i - 1) * ncomp;
            for c in 0..ncomp {
                rbpts[dst + c] = (bpts[dst + c] - alpha * rbpts[prev + c]) * inv;
            }
        }
        for i in ((r + 1)..=(p - 2)).rev() {
            let alpha = (i + 1) as f64 / pf;
            let inv = 1.0 / alpha;
            let one_minus = 1.0 - alpha;
            let dst = i * ncomp;
            let next = (i + 1) * ncomp;
            for c in 0..ncomp {
                rbpts[dst + c] = (bpts[next + c] - one_minus * rbpts[next + c]) * inv;
            }
        }
        let mut mid = vec![0.0_f64; ncomp];
        let r_off = r * ncomp;
        let r1_off = (r + 1) * ncomp;
        for c in 0..ncomp {
            mid[c] = 0.5 * (rbpts[r_off + c] + rbpts[r1_off + c]);
        }
        let dist = metric.max_chunk_distance(&bpts[r1_off..r1_off + ncomp], &mid);
        dist * bernstein(r + 1, p, 0.5)?
    } else {
        for i in 1..r {
            let alpha = i as f64 / pf;
            let inv = 1.0 / (1.0 - alpha);
            let dst = i * ncomp;
            let prev = (i - 1) * ncomp;
            for c in 0..ncomp {
                rbpts[dst + c] = (bpts[dst + c] - alpha * rbpts[prev + c]) * inv;
            }
        }
        for i in ((r + 1)..=(p - 2)).rev() {
            let alpha = (i + 1) as f64 / pf;
            let inv = 1.0 / alpha;
            let one_minus = 1.0 - alpha;
            let dst = i * ncomp;
            let next = (i + 1) * ncomp;
            for c in 0..ncomp {
                rbpts[dst + c] = (bpts[next + c] - one_minus * rbpts[next + c]) * inv;
            }
        }

        let alpha_r = r as f64 / pf;
        let inv_l = 1.0 / (1.0 - alpha_r);
        let alpha_r1 = (r + 1) as f64 / pf;
        let inv_r = 1.0 / alpha_r1;
        let one_minus_r1 = 1.0 - alpha_r1;

        let mut p_left = vec![0.0_f64; ncomp];
        let mut p_right = vec![0.0_f64; ncomp];
        let r_off = r * ncomp;
        let rm1_off = (r - 1) * ncomp;
        let r1_off = (r + 1) * ncomp;
        for c in 0..ncomp {
            p_left[c] = (bpts[r_off + c] - alpha_r * rbpts[rm1_off + c]) * inv_l;
            p_right[c] = (bpts[r1_off + c] - one_minus_r1 * rbpts[r1_off + c]) * inv_r;
            rbpts[r_off + c] = 0.5 * (p_left[c] + p_right[c]);
        }

        let dist = metric.max_chunk_distance(&p_left, &p_right);
        let u_star = 0.5 * (1.0 - 1.0 / pf.sqrt());
        let b_diff = (bernstein(r, p, u_star)? - bernstein(r + 1, p, u_star)?).abs();
        0.5 * (1.0 - alpha_r) * dist * b_diff
    };

    for i in 0..p {
        if let Some(bad_w) = metric.first_non_positive_weight(&rbpts[i * ncomp..(i + 1) * ncomp]) {
            return Err(NurbsError::NonPositiveWeight {
                index: i,
                weight: bad_w,
            });
        }
    }

    Ok((rbpts, max_err))
}

pub fn degree_reduce_kernel(
    pw: &[f64],
    ncomp: usize,
    knots: &[f64],
    degree: usize,
    tol: f64,
    metric: ChunkMetric,
) -> Result<(Vec<f64>, Vec<f64>, f64), NurbsError> {
    let (num_ctrlpts, _n) = validate_super_buffer(pw, ncomp, knots, degree)?;
    if degree < 2 {
        return Err(NurbsError::InvalidDegree {
            degree,
            num_ctrlpts,
        });
    }
    if !is_clamped(knots, degree) {
        return Err(NurbsError::UnclampedKnots);
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "degree reduction tolerance must be finite and non-negative",
        });
    }

    let tol_w = metric.homog_tol(tol);
    let unique = unique_knots_and_mults(knots)?;

    let segments = decompose_bezier_kernel(pw, ncomp, knots, degree)?;
    let mut reduced_segments = Vec::with_capacity(segments.len());
    let mut max_homog_err = 0.0_f64;

    for seg in &segments {
        let (rbpts, seg_err) = degree_reduce_bezier_kernel(&seg.pw, ncomp, degree, metric)?;
        if !seg_err.is_finite() || seg_err > tol_w {
            return Err(NurbsError::ConvergenceFailure {
                reason: "curve cannot be degree-reduced within tolerance",
                iterations: 0,
            });
        }
        if seg_err > max_homog_err {
            max_homog_err = seg_err;
        }
        reduced_segments.push(BezierSegment {
            pw: rbpts,
            u0: seg.u0,
            u1: seg.u1,
        });
    }

    let p_new = degree - 1;
    let (cur_pw, cur_knots) =
        reassemble_with_joint_removal(&reduced_segments, ncomp, p_new, |j, wpw, wkn, r, s| {
            let remove_count = degree.saturating_sub(unique[j + 1].1);
            if remove_count == 0 {
                return Ok(None);
            }
            let remaining_tol = metric.euclidean_err_bound((tol_w - max_homog_err).max(0.0));
            let plan = removal_try(
                wpw,
                ncomp,
                wkn,
                p_new,
                r,
                s,
                remove_count,
                remaining_tol,
                metric,
            )?;
            if plan.removals > 0 {
                let new_err = max_homog_err + plan.max_homog_err;
                if new_err <= tol_w {
                    max_homog_err = new_err;
                    return Ok(Some(plan));
                }
            }
            Ok(None)
        })?;

    Ok((cur_pw, cur_knots, metric.euclidean_err_bound(max_homog_err)))
}

pub fn make_compatible(
    curves: &[NurbsCurve],
    knot_tol: f64,
) -> Result<Vec<NurbsCurve>, NurbsError> {
    if curves.is_empty() {
        return Err(NurbsError::DegenerateData {
            reason: "at least one curve is required for make_compatible",
        });
    }
    if !knot_tol.is_finite() || knot_tol < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "knot_tol must be finite and non-negative",
        });
    }

    let dim = curves[0].dim();
    let mut max_degree = curves[0].degree();
    let mut any_rational = curves[0].is_rational();
    for crv in &curves[1..] {
        if crv.dim() != dim {
            return Err(NurbsError::InvalidDimension { dim: crv.dim() });
        }
        if crv.degree() > max_degree {
            max_degree = crv.degree();
        }
        if crv.is_rational() {
            any_rational = true;
        }
    }

    let mut normalized = Vec::with_capacity(curves.len());
    for crv in curves {
        let clamped = crv.clamp()?;
        let unit = clamped.reparameterize_linear(0.0, 1.0)?;
        let elevated = unit.elevate_degree(max_degree - unit.degree())?;
        normalized.push(elevated);
    }

    let mut all_interior: Vec<f64> = Vec::new();
    for crv in &normalized {
        let uniq = unique_knots_and_mults(crv.knots())?;
        if uniq.len() > 2 {
            for &(u, _) in &uniq[1..uniq.len() - 1] {
                all_interior.push(u);
            }
        }
    }
    all_interior.sort_by(|a, b| a.total_cmp(b));

    let mut canonical_knots: Vec<f64> = Vec::new();
    let mut idx = 0usize;
    while idx < all_interior.len() {
        let cluster_start = all_interior[idx];
        let mut sum = cluster_start;
        let mut count = 1usize;
        idx += 1;
        while idx < all_interior.len() && (all_interior[idx] - cluster_start) <= knot_tol {
            sum += all_interior[idx];
            count += 1;
            idx += 1;
        }
        canonical_knots.push(sum / count as f64);
    }

    let mut snapped = Vec::with_capacity(normalized.len());
    let mut union_mults = vec![0usize; canonical_knots.len()];
    for crv in normalized {
        let p = crv.degree();
        let n_ctrl = crv.num_ctrlpts();
        let mut kv = crv.knots().to_vec();
        for u in &mut kv[(p + 1)..n_ctrl] {
            if let Some(&canon) = canonical_knots
                .iter()
                .min_by(|&&a, &&b| (*u - a).abs().total_cmp(&(*u - b).abs()))
            {
                if (*u - canon).abs() <= knot_tol {
                    *u = canon;
                }
            }
        }
        let snapped_crv = NurbsCurve::new(
            p,
            crv.dim(),
            crv.ctrlpts().to_vec(),
            kv,
            crv.weights().map(|w| w.to_vec()),
        )?;
        for (c_idx, &canon) in canonical_knots.iter().enumerate() {
            let mult = snapped_crv.knots().iter().filter(|&&k| k == canon).count();
            if mult > union_mults[c_idx] {
                union_mults[c_idx] = mult;
            }
        }
        snapped.push(snapped_crv);
    }

    let mut result = Vec::with_capacity(snapped.len());
    for crv in snapped {
        let mut to_insert = Vec::new();
        for (&u_target, &target_mult) in canonical_knots.iter().zip(union_mults.iter()) {
            let cur_mult = crv.knots().iter().filter(|&&k| k == u_target).count();
            if target_mult > cur_mult {
                to_insert.extend(std::iter::repeat_n(u_target, target_mult - cur_mult));
            }
        }
        let refined = if to_insert.is_empty() {
            crv
        } else {
            crv.refine_knots(&to_insert)?
        };
        if any_rational && !refined.is_rational() {
            let weights = vec![1.0_f64; refined.num_ctrlpts()];
            result.push(NurbsCurve::new(
                refined.degree(),
                refined.dim(),
                refined.ctrlpts().to_vec(),
                refined.knots().to_vec(),
                Some(weights),
            )?);
        } else {
            result.push(refined);
        }
    }

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::knot::{generate_periodic, generate_uniform};
    use std::f64::consts::FRAC_1_SQRT_2;

    fn sample_rational_cubic() -> NurbsCurve {
        NurbsCurve::from_points(
            3,
            &[
                [0.0, 0.0, 0.0],
                [0.8, 2.2, 0.5],
                [1.9, -0.7, 1.4],
                [3.4, 2.5, 2.1],
                [4.8, 0.2, 1.0],
                [6.2, -1.3, 2.9],
            ],
            vec![0.0, 0.0, 0.0, 0.0, 0.3, 0.72, 1.0, 1.0, 1.0, 1.0],
            Some(vec![1.0, 0.75, 1.4, 0.85, 1.25, 1.0]),
        )
        .unwrap()
    }

    fn sample_quarter_circle() -> NurbsCurve {
        NurbsCurve::from_points(
            2,
            &[[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            Some(vec![1.0, FRAC_1_SQRT_2, 1.0]),
        )
        .unwrap()
    }

    fn assert_curves_geometrically_equal(a: &NurbsCurve, b: &NurbsCurve, tol: f64) {
        let (u0, u1) = a.domain();
        let (v0, v1) = b.domain();
        assert!((u0 - v0).abs() < 1e-12 && (u1 - v1).abs() < 1e-12);
        let params: Vec<f64> = (0..=40)
            .map(|i| u0 + (u1 - u0) * (i as f64 / 40.0))
            .collect();
        let pa = a.eval_batch(&params).unwrap();
        let pb = b.eval_batch(&params).unwrap();
        for (va, vb) in pa.iter().zip(pb.iter()) {
            assert!((va - vb).abs() <= tol, "{va} vs {vb}");
        }
    }

    #[test]
    fn test_a5_1_insert_knot_a5_2_corner_cut_and_split() {
        let crv = sample_rational_cubic();

        assert_eq!(crv.insert_knot(0.5, 0).unwrap(), crv);
        assert_eq!(crv.insert_knot(0.0, 2).unwrap(), crv);
        assert_eq!(crv.insert_knot(1.0, 3).unwrap(), crv);

        let ins1 = crv.insert_knot(0.5, 2).unwrap();
        assert_eq!(ins1.num_ctrlpts(), crv.num_ctrlpts() + 2);
        assert_curves_geometrically_equal(&crv, &ins1, 1e-12);

        let ins_existing = crv.insert_knot(0.3, 2).unwrap();
        assert_eq!(ins_existing.num_ctrlpts(), crv.num_ctrlpts() + 2);
        assert_curves_geometrically_equal(&crv, &ins_existing, 1e-12);
        assert!(matches!(
            ins_existing.insert_knot(0.3, 1),
            Err(NurbsError::InvalidMultiplicity { .. })
        ));

        for &u in &[0.0, 0.15, 0.3, 0.5, 0.72, 1.0] {
            let p_eval = ins_existing.eval(u).unwrap();
            let p_cc = ins_existing.eval_corner_cut(u).unwrap();
            for (a, b) in p_eval.iter().zip(p_cc.iter()) {
                assert!((a - b).abs() < 1e-13, "u={u}: {a} vs {b}");
            }
        }

        let unclamped = NurbsCurve::from_points(
            3,
            &[
                [0.0, 0.0],
                [1.0, 2.0],
                [2.5, -1.0],
                [4.0, 1.5],
                [5.5, 0.0],
                [7.0, 2.0],
            ],
            generate_periodic(3, 6).unwrap(),
            Some(vec![1.0, 1.2, 0.8, 1.5, 0.9, 1.1]),
        )
        .unwrap();
        let (u0, u1) = unclamped.domain();
        for &u in &[u0, 0.5 * (u0 + u1), u1] {
            let p_eval = unclamped.eval(u).unwrap();
            let p_cc = unclamped.eval_corner_cut(u).unwrap();
            for (a, b) in p_eval.iter().zip(p_cc.iter()) {
                assert!((a - b).abs() < 1e-13, "unclamped u={u}: {a} vs {b}");
            }
        }

        let (left, right) = crv.split(0.45).unwrap();
        assert_eq!(left.domain(), (0.0, 0.45));
        assert_eq!(right.domain(), (0.45, 1.0));
        for i in 0..=20 {
            let ul = 0.45 * (i as f64 / 20.0);
            let ur = 0.45 + 0.55 * (i as f64 / 20.0);
            for (a, b) in crv
                .eval(ul)
                .unwrap()
                .iter()
                .zip(left.eval(ul).unwrap().iter())
            {
                assert!((a - b).abs() < 1e-12);
            }
            for (a, b) in crv
                .eval(ur)
                .unwrap()
                .iter()
                .zip(right.eval(ur).unwrap().iter())
            {
                assert!((a - b).abs() < 1e-12);
            }
        }

        let (ul_left, ul_right) = unclamped.split(0.5 * (u0 + u1)).unwrap();
        let mid = 0.5 * (u0 + u1);
        for (a, b) in unclamped
            .eval(mid)
            .unwrap()
            .iter()
            .zip(ul_left.eval(mid).unwrap().iter())
        {
            assert!((a - b).abs() < 1e-12);
        }
        for (a, b) in unclamped
            .eval(mid)
            .unwrap()
            .iter()
            .zip(ul_right.eval(mid).unwrap().iter())
        {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn test_a5_4_refine_knots_and_a5_6_decompose_bezier() {
        let crv = sample_rational_cubic();
        let x = [0.15, 0.3, 0.3, 0.55, 0.85];
        let refined = crv.refine_knots(&x).unwrap();

        let mut seq = crv.clone();
        for &u in &x {
            seq = seq.insert_knot(u, 1).unwrap();
        }
        assert_eq!(refined.knots(), seq.knots());
        for (a, b) in refined.ctrlpts().iter().zip(seq.ctrlpts().iter()) {
            assert!((a - b).abs() < 1e-12);
        }
        for (a, b) in refined
            .weights()
            .unwrap()
            .iter()
            .zip(seq.weights().unwrap().iter())
        {
            assert!((a - b).abs() < 1e-12);
        }

        let segs = crv.decompose_bezier().unwrap();
        assert_eq!(segs.len(), 3);
        for (idx, seg) in segs.iter().enumerate() {
            assert_eq!(seg.num_ctrlpts(), crv.degree() + 1);
            let (a, b) = seg.domain();
            for k in 0..=10 {
                let u = a + (b - a) * (k as f64 / 10.0);
                for (va, vb) in crv.eval(u).unwrap().iter().zip(seg.eval(u).unwrap().iter()) {
                    assert!((va - vb).abs() < 1e-12);
                }
            }
            if idx + 1 < segs.len() {
                let p_end = seg.eval(b).unwrap();
                let p_next = segs[idx + 1].eval(b).unwrap();
                for (va, vb) in p_end.iter().zip(p_next.iter()) {
                    assert!((va - vb).abs() < 1e-13);
                }
            }
        }

        let single = sample_quarter_circle();
        let single_segs = single.decompose_bezier().unwrap();
        assert_eq!(single_segs.len(), 1);
        assert_eq!(single_segs[0], single);
    }

    #[test]
    fn test_a5_8_remove_knot_roundtrip_compaction_and_weight_guard() {
        let crv = sample_rational_cubic();

        for &(u, r) in &[(0.5, 1usize), (0.5, 2usize), (0.5, 3usize), (0.3, 2usize)] {
            let inserted = crv.insert_knot(u, r).unwrap();
            let (recovered, removed) = inserted.remove_knot(u, r, 1e-10).unwrap();
            assert_eq!(removed, r, "u={u}, r={r}");
            assert_eq!(recovered.knots(), crv.knots());
            for (a, b) in recovered.ctrlpts().iter().zip(crv.ctrlpts().iter()) {
                assert!((a - b).abs() < 1e-10, "{a} vs {b}");
            }
            for (a, b) in recovered
                .weights()
                .unwrap()
                .iter()
                .zip(crv.weights().unwrap().iter())
            {
                assert!((a - b).abs() < 1e-10, "{a} vs {b}");
            }
        }

        let (unchanged, removed_none) = crv.remove_knot(0.3, 1, 1e-10).unwrap();
        assert_eq!(removed_none, 0);
        assert_eq!(unchanged, crv);

        let (_, removed_bound_end) = crv.remove_knot(0.0, 1, 1e-10).unwrap();
        assert_eq!(removed_bound_end, 0);
        let (_, removed_absent) = crv.remove_knot(0.41, 1, 1e-10).unwrap();
        assert_eq!(removed_absent, 0);

        let neg_weight_curve = NurbsCurve::from_points(
            2,
            &[[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0]],
            vec![0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0],
            Some(vec![10.0, 0.05, 0.05, 10.0]),
        )
        .unwrap();
        let (kept, removed_neg) = neg_weight_curve.remove_knot(0.5, 1, 1e6).unwrap();
        assert_eq!(removed_neg, 0);
        assert_eq!(kept, neg_weight_curve);

        let hc = curve_to_homog(&crv.insert_knot(0.5, 1).unwrap()).unwrap();
        let metric = ChunkMetric::from_curve(&crv);
        let (r, s) = find_span_mult(hc.num_ctrlpts() - 1, hc.degree, 0.5, &hc.knots).unwrap();
        let bnd = removal_bound(&hc.pw, hc.ncomp(), &hc.knots, hc.degree, r, s, metric).unwrap();
        assert!(bnd < 1e-12);
    }

    #[test]
    fn test_a5_9_elevate_degree_a5_11_degree_reduce_and_make_compatible() {
        let crv = sample_rational_cubic();
        let e1 = crv.elevate_degree(1).unwrap();
        let e1_twice = e1.elevate_degree(1).unwrap();
        let e2 = crv.elevate_degree(2).unwrap();

        assert_eq!(e1.degree(), 4);
        assert_eq!(e2.degree(), 5);
        assert_eq!(e1.num_ctrlpts(), crv.num_ctrlpts() + 3);
        assert_eq!(e2.num_ctrlpts(), crv.num_ctrlpts() + 6);
        assert_curves_geometrically_equal(&crv, &e1, 1e-12);
        assert_curves_geometrically_equal(&crv, &e2, 1e-12);

        assert_eq!(e1_twice.knots(), e2.knots());
        for (a, b) in e1_twice.ctrlpts().iter().zip(e2.ctrlpts().iter()) {
            assert!((a - b).abs() < 1e-11, "{a} vs {b}");
        }

        for p in 3..=8 {
            let n_pts = p + 3;
            let ctrlpts: Vec<f64> = (0..n_pts)
                .flat_map(|i| {
                    let t = i as f64;
                    [t, (t * 0.7).sin() * 2.0, (t * 0.4).cos()]
                })
                .collect();
            let weights: Vec<f64> = (0..n_pts)
                .map(|i| 0.8 + 0.3 * ((i as f64) * 1.1).sin().abs())
                .collect();
            let knots = generate_uniform(p, n_pts).unwrap();
            let base = NurbsCurve::new(p, 3, ctrlpts, knots, Some(weights)).unwrap();
            let elevated = base.elevate_degree(1).unwrap();
            let (reduced, err) = elevated.degree_reduce(1e-8).unwrap();
            assert_eq!(reduced.degree(), p);
            assert!(err < 1e-10, "p={p}: reported err={err}");
            assert_curves_geometrically_equal(&base, &reduced, 1e-10);
        }

        for p in [3usize, 5, 7] {
            let r = (p - 1) / 2;
            let mut bpts = vec![0.0_f64; (p + 1) * 2];
            for i in 0..=p {
                bpts[2 * i] = i as f64 / p as f64;
                bpts[2 * i + 1] = if i == r + 1 { 1.0 } else { 0.0 };
            }
            let mut knots = vec![0.0; p + 1];
            knots.extend(std::iter::repeat_n(1.0, p + 1));
            let orig = NurbsCurve::new(p, 2, bpts.clone(), knots, None).unwrap();
            let metric = ChunkMetric::from_curve(&orig);
            let (rbpts, bound) = degree_reduce_bezier_kernel(&bpts, 2, p, metric).unwrap();
            let mut rknots = vec![0.0; p];
            rknots.extend(std::iter::repeat_n(1.0, p));
            let red = NurbsCurve::new(p - 1, 2, rbpts, rknots, None).unwrap();

            let mut actual_dev = 0.0_f64;
            for k in 0..=400 {
                let u = k as f64 / 400.0;
                let po = orig.eval(u).unwrap();
                let pr = red.eval(u).unwrap();
                let d = ((po[0] - pr[0]).powi(2) + (po[1] - pr[1]).powi(2)).sqrt();
                if d > actual_dev {
                    actual_dev = d;
                }
            }
            assert!(
                actual_dev <= bound + 1e-12 && bound <= 1.001 * actual_dev,
                "p={p}: actual={actual_dev}, bound={bound}"
            );
        }

        let c1 = sample_quarter_circle()
            .reparameterize_linear(2.0, 5.0)
            .unwrap();
        let c2 = NurbsCurve::from_points(
            3,
            &[[0.0, 0.0], [1.0, 1.0], [2.0, -1.0], [3.0, 0.5], [4.0, 0.0]],
            vec![0.0, 0.0, 0.0, 0.0, 0.4, 1.0, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap();
        let compat = make_compatible(&[c1.clone(), c2.clone()], 1e-12).unwrap();
        assert_eq!(compat[0].degree(), 3);
        assert_eq!(compat[1].degree(), 3);
        assert_eq!(compat[0].knots(), compat[1].knots());
        assert!(compat[0].is_rational() && compat[1].is_rational());
        assert_curves_geometrically_equal(
            &c1.reparameterize_linear(0.0, 1.0).unwrap(),
            &compat[0],
            1e-12,
        );
        assert_curves_geometrically_equal(&c2, &compat[1], 1e-12);
    }

    #[test]
    fn test_a12_1_unclamp_clamp_periodic_reverse_transform_and_mobius() {
        let p = 3usize;
        let base_pts = [
            [1.0, 0.0],
            [0.5, 1.2],
            [-0.8, 0.9],
            [-1.1, -0.6],
            [0.4, -1.0],
        ];
        let mut wrapped = Vec::new();
        wrapped.extend_from_slice(&base_pts);
        wrapped.extend_from_slice(&base_pts[..p]);
        let knots = generate_periodic(p, wrapped.len()).unwrap();
        let periodic = NurbsCurve::from_points(p, &wrapped, knots, None).unwrap();
        assert!(periodic.is_periodic(1e-12));

        let clamped = periodic.clamp().unwrap();
        assert!(clamped.is_clamped());
        assert_curves_geometrically_equal(&periodic, &clamped, 1e-12);

        let unclamped = clamped.unclamp().unwrap();
        assert!(unclamped.is_periodic(1e-11));
        for (a, b) in periodic.ctrlpts().iter().zip(unclamped.ctrlpts().iter()) {
            assert!((a - b).abs() < 1e-11, "{a} vs {b}");
        }
        for (a, b) in periodic.knots().iter().zip(unclamped.knots().iter()) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }

        let poly = NurbsCurve::from_points(
            1,
            &[[0.0, 0.0], [2.0, 1.0], [4.0, 0.0]],
            vec![0.0, 0.0, 0.5, 1.0, 1.0],
            None,
        )
        .unwrap();
        let poly_unclamped = poly.unclamp().unwrap();
        assert!(poly_unclamped.knots()[0] < 0.0);
        assert!(poly_unclamped.knots()[4] > 1.0);
        assert_curves_geometrically_equal(&poly, &poly_unclamped, 1e-13);

        let crv = sample_rational_cubic()
            .reparameterize_linear(-2.5, 7.0)
            .unwrap();
        let rev = crv.reverse().unwrap();
        let (a, b) = crv.domain();
        for k in 0..=20 {
            let u = a + (b - a) * (k as f64 / 20.0);
            for (va, vb) in crv
                .eval(a + b - u)
                .unwrap()
                .iter()
                .zip(rev.eval(u).unwrap().iter())
            {
                assert!((va - vb).abs() < 1e-12);
            }
        }

        let rot_shear = [1.2, -0.5, 0.3, 0.4, 0.9, -0.2, 0.0, 0.0, 0.0];
        let trans = [1.5, -2.0, 0.75];
        let aff = crv.transform_affine(&rot_shear, &trans).unwrap();
        for k in 0..=10 {
            let u = a + (b - a) * (k as f64 / 10.0);
            let p_in = crv.eval(u).unwrap();
            let p_out = aff.eval(u).unwrap();
            let exp = [
                rot_shear[0] * p_in[0] + rot_shear[1] * p_in[1] + rot_shear[2] * p_in[2] + trans[0],
                rot_shear[3] * p_in[0] + rot_shear[4] * p_in[1] + rot_shear[5] * p_in[2] + trans[1],
                trans[2],
            ];
            for (va, vb) in p_out.iter().zip(exp.iter()) {
                assert!((va - vb).abs() < 1e-12);
            }
        }

        let proj_mat = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.25, 2.0,
        ];
        let proj = crv.transform_projective(&proj_mat).unwrap();
        for k in 0..=10 {
            let u = a + (b - a) * (k as f64 / 10.0);
            let p_in = crv.eval(u).unwrap();
            let p_out = proj.eval(u).unwrap();
            let w_p = 0.25 * p_in[2] + 2.0;
            let exp = [p_in[0] / w_p, p_in[1] / w_p, (0.5 * p_in[2] + 1.0) / w_p];
            for (va, vb) in p_out.iter().zip(exp.iter()) {
                assert!((va - vb).abs() < 1e-12);
            }
        }

        let qcirc = sample_quarter_circle();
        let c = 2.5_f64;
        let mob_single = qcirc.reparameterize_mobius(c, 0.0, c - 1.0, 1.0).unwrap();
        let w_orig = qcirc.weights().unwrap();
        let w_mob = mob_single.weights().unwrap();
        for i in 0..3 {
            let expected_ratio = c.powi(i as i32) * (w_orig[i] / w_orig[0]);
            assert!(((w_mob[i] / w_mob[0]) - expected_ratio).abs() < 1e-12);
        }

        let multi = sample_rational_cubic();
        let (ma, mb, mg, md) = (2.2, 0.1, 0.8, 1.3);
        let mob_multi = multi.reparameterize_mobius(ma, mb, mg, md).unwrap();
        let (s0, s1) = mob_multi.domain();
        for k in 0..=20 {
            let s = s0 + (s1 - s0) * (k as f64 / 20.0);
            let u = (ma * s + mb) / (mg * s + md);
            for (va, vb) in multi
                .eval(u)
                .unwrap()
                .iter()
                .zip(mob_multi.eval(s).unwrap().iter())
            {
                assert!((va - vb).abs() < 1e-12, "s={s}, u={u}: {va} vs {vb}");
            }
        }
    }

    #[test]
    fn test_phase4_review_snapping_multichunk_a5_8_odd_parity_and_edge_cases() {
        let ca = NurbsCurve::from_points(
            3,
            &[[0.0, 0.0], [1.0, 1.5], [2.0, -0.5], [3.0, 1.2], [4.0, 0.0]],
            vec![0.0, 0.0, 0.0, 0.0, 0.500_000_1, 1.0, 1.0, 1.0, 1.0],
            None,
        )
        .unwrap();
        let cb = NurbsCurve::from_points(
            2,
            &[[0.0, 1.0], [1.2, 2.4], [2.6, 0.4], [4.0, 1.0]],
            vec![2.0, 2.0, 2.0, 4.0, 6.0, 6.0, 6.0],
            Some(vec![1.0, 0.85, 1.3, 1.0]),
        )
        .unwrap();
        let ab = make_compatible(&[ca.clone(), cb.clone()], 1e-5).unwrap();
        let ba = make_compatible(&[cb.clone(), ca.clone()], 1e-5).unwrap();
        assert_eq!(ab[0].degree(), 3);
        assert_eq!(ab[1].degree(), 3);
        assert!(ab[0].is_rational() && ab[1].is_rational());
        assert_eq!(ab[0].knots(), ab[1].knots());
        assert_eq!(ab[0].knots(), ba[0].knots());
        assert_eq!(ba[0].knots(), ba[1].knots());
        assert_curves_geometrically_equal(&ca, &ab[0], 1e-5);
        assert_curves_geometrically_equal(
            &cb.reparameterize_linear(0.0, 1.0).unwrap(),
            &ab[1],
            1e-5,
        );

        let knots_shared = vec![0.0, 0.0, 0.0, 0.0, 0.35, 0.7, 1.0, 1.0, 1.0, 1.0];
        let stack_curves = [
            NurbsCurve::from_points(
                3,
                &[
                    [0.0, 0.0],
                    [0.9, 1.4],
                    [1.8, -0.6],
                    [3.1, 1.7],
                    [4.2, 0.3],
                    [5.5, -0.8],
                ],
                knots_shared.clone(),
                Some(vec![1.0, 0.8, 1.3, 0.9, 1.15, 1.0]),
            )
            .unwrap(),
            NurbsCurve::from_points(
                3,
                &[
                    [0.2, 1.0],
                    [1.1, 2.2],
                    [2.4, 0.5],
                    [3.5, 2.8],
                    [4.6, 1.1],
                    [5.8, 0.4],
                ],
                knots_shared.clone(),
                Some(vec![1.0, 1.25, 0.75, 1.4, 0.85, 1.0]),
            )
            .unwrap(),
            NurbsCurve::from_points(
                3,
                &[
                    [-0.4, -1.0],
                    [0.7, 0.3],
                    [1.9, -1.5],
                    [3.0, 0.9],
                    [4.4, -0.7],
                    [5.1, -1.9],
                ],
                knots_shared.clone(),
                Some(vec![1.0, 0.95, 1.1, 0.7, 1.35, 1.0]),
            )
            .unwrap(),
        ];
        let hcs: Vec<HomogCurve> = stack_curves
            .iter()
            .map(|c| curve_to_homog(c).unwrap())
            .collect();
        let n_pts = hcs[0].num_ctrlpts();
        let chunk_len = 3usize;
        let ncomp = chunk_len * stack_curves.len();
        let mut pw_stack = vec![0.0_f64; n_pts * ncomp];
        for i in 0..n_pts {
            for (k, hc) in hcs.iter().enumerate() {
                let src = i * chunk_len;
                let dst = i * ncomp + k * chunk_len;
                pw_stack[dst..dst + chunk_len].copy_from_slice(&hc.pw[src..src + chunk_len]);
            }
        }
        let stack_metric = ChunkMetric::from_homogeneous_buffer(&pw_stack, 2, true).unwrap();

        let (ins_stack_pw, ins_stack_kv) =
            insert_knot_kernel(&pw_stack, ncomp, &knots_shared, 3, 0.5, 2).unwrap();
        for (k, hc) in hcs.iter().enumerate() {
            let (ins_single_pw, ins_single_kv) =
                insert_knot_kernel(&hc.pw, chunk_len, &knots_shared, 3, 0.5, 2).unwrap();
            assert_eq!(ins_stack_kv, ins_single_kv);
            let n_new = ins_single_pw.len() / chunk_len;
            for i in 0..n_new {
                for c in 0..chunk_len {
                    let va = ins_stack_pw[i * ncomp + k * chunk_len + c];
                    let vb = ins_single_pw[i * chunk_len + c];
                    assert!((va - vb).abs() < 1e-12);
                }
            }
        }

        let (r_ins, s_ins) =
            find_span_mult(ins_stack_pw.len() / ncomp - 1, 3, 0.5, &ins_stack_kv).unwrap();
        let (rem_stack_pw, rem_stack_kv, rem_count) = remove_knot_kernel(
            &ins_stack_pw,
            ncomp,
            &ins_stack_kv,
            3,
            r_ins,
            s_ins,
            2,
            1e-9,
            stack_metric,
        )
        .unwrap();
        assert_eq!(rem_count, 2);
        assert_eq!(rem_stack_kv, knots_shared);
        for (va, vb) in rem_stack_pw.iter().zip(pw_stack.iter()) {
            assert!((va - vb).abs() < 1e-10);
        }

        let (elev_stack_pw, elev_stack_kv) =
            elevate_degree_kernel(&pw_stack, ncomp, &knots_shared, 3, 1, stack_metric).unwrap();
        for (k, hc) in hcs.iter().enumerate() {
            let m_k = ChunkMetric::from_curve(&stack_curves[k]);
            let (elev_single_pw, elev_single_kv) =
                elevate_degree_kernel(&hc.pw, chunk_len, &knots_shared, 3, 1, m_k).unwrap();
            assert_eq!(elev_stack_kv, elev_single_kv);
            let n_new = elev_single_pw.len() / chunk_len;
            for i in 0..n_new {
                for c in 0..chunk_len {
                    let va = elev_stack_pw[i * ncomp + k * chunk_len + c];
                    let vb = elev_single_pw[i * chunk_len + c];
                    assert!((va - vb).abs() < 1e-11);
                }
            }
        }

        let elev_metric = ChunkMetric::from_homogeneous_buffer(&elev_stack_pw, 2, true).unwrap();
        let (red_stack_pw, red_stack_kv, red_err) =
            degree_reduce_kernel(&elev_stack_pw, ncomp, &elev_stack_kv, 4, 1e-7, elev_metric)
                .unwrap();
        assert!(red_err < 1e-9);
        assert_eq!(red_stack_kv, knots_shared);
        for (va, vb) in red_stack_pw.iter().zip(pw_stack.iter()) {
            assert!((va - vb).abs() < 1e-9);
        }

        let bad_bezier_stack = vec![
            0.0, 0.0, 1.0, 0.0, 0.0, 10.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.1, 1.0, 1.0,
            1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 0.1, 2.0, 1.0, 1.0, 3.0, 0.0, 1.0, 3.0, 0.0, 10.0, 3.0,
            0.0, 1.0,
        ];
        let bad_metric = ChunkMetric::from_homogeneous_buffer(&bad_bezier_stack, 2, true).unwrap();
        let bad_res = degree_reduce_bezier_kernel(&bad_bezier_stack, 9, 3, bad_metric);
        match bad_res {
            Err(NurbsError::NonPositiveWeight { weight, .. }) => assert!(weight <= 0.0),
            other => panic!("expected NonPositiveWeight, got {other:?}"),
        }

        let base_double = sample_rational_cubic().insert_knot(0.5, 2).unwrap();
        let mut perturbed_pts = base_double.ctrlpts().to_vec();
        perturbed_pts[4 * 3 + 1] += 2e-3;
        let odd_crv = NurbsCurve::new(
            base_double.degree(),
            base_double.dim(),
            perturbed_pts,
            base_double.knots().to_vec(),
            base_double.weights().map(|w| w.to_vec()),
        )
        .unwrap();
        let odd_hc = curve_to_homog(&odd_crv).unwrap();
        let odd_metric = ChunkMetric::from_curve(&odd_crv);
        let (r_odd, s_odd) =
            find_span_mult(odd_hc.num_ctrlpts() - 1, odd_hc.degree, 0.5, &odd_hc.knots).unwrap();
        assert_eq!(s_odd, 2);
        let bnd_odd = removal_bound(
            &odd_hc.pw,
            odd_hc.ncomp(),
            &odd_hc.knots,
            odd_hc.degree,
            r_odd,
            s_odd,
            odd_metric,
        )
        .unwrap();
        assert!(bnd_odd > 1e-5 && bnd_odd < 1e-1);
        let (_, rem_tight) = odd_crv.remove_knot(0.5, 1, 1e-6).unwrap();
        assert_eq!(rem_tight, 0);
        let (odd_removed, rem_loose) = odd_crv.remove_knot(0.5, 1, 1e-1).unwrap();
        assert_eq!(rem_loose, 1);
        let mut max_dev_odd = 0.0_f64;
        for k in 0..=200 {
            let u = k as f64 / 200.0;
            let pa = odd_crv.eval(u).unwrap();
            let pb = odd_removed.eval(u).unwrap();
            let d = pa
                .iter()
                .zip(pb.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            if d > max_dev_odd {
                max_dev_odd = d;
            }
        }
        assert!(max_dev_odd > 1e-6 && max_dev_odd <= 1e-1);

        let base_triple = sample_rational_cubic().insert_knot(0.5, 3).unwrap();
        let mut triple_pts = base_triple.ctrlpts().to_vec();
        triple_pts[4 * 3] += 1.5e-3;
        let triple_crv = NurbsCurve::new(
            base_triple.degree(),
            base_triple.dim(),
            triple_pts,
            base_triple.knots().to_vec(),
            base_triple.weights().map(|w| w.to_vec()),
        )
        .unwrap();
        let (triple_removed, rem_two) = triple_crv.remove_knot(0.5, 2, 0.2).unwrap();
        assert_eq!(rem_two, 2);
        assert_eq!(triple_removed.num_ctrlpts(), triple_crv.num_ctrlpts() - 2);
        assert_curves_geometrically_equal(&triple_crv, &triple_removed, 0.2);

        let qcirc = sample_quarter_circle();
        let elev20 = qcirc.elevate_degree(18).unwrap();
        assert_eq!(elev20.degree(), 20);
        assert_curves_geometrically_equal(&qcirc, &elev20, 1e-12);

        let linear = NurbsCurve::from_points(
            1,
            &[[0.0, 0.0], [1.5, 2.0], [3.0, 0.5]],
            vec![0.0, 0.0, 0.4, 1.0, 1.0],
            None,
        )
        .unwrap();
        assert!(matches!(
            linear.degree_reduce(1.0),
            Err(NurbsError::InvalidDegree { degree: 1, .. })
        ));
        let quad_from_lin = linear.elevate_degree(1).unwrap();
        let (red_p2, err_p2) = quad_from_lin.degree_reduce(1e-8).unwrap();
        assert_eq!(red_p2.degree(), 1);
        assert!(err_p2 < 1e-12);
        assert_curves_geometrically_equal(&linear, &red_p2, 1e-12);

        let short_bezier = NurbsCurve::from_points(
            3,
            &[[0.0, 0.0], [1.0, 2.0], [2.0, -1.0], [3.0, 1.0]],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            Some(vec![1.0, 0.95, 1.05, 1.0]),
        )
        .unwrap();
        let short_unclamped = short_bezier.unclamp().unwrap();
        assert!(!short_unclamped.is_clamped());
        assert_curves_geometrically_equal(&short_bezier, &short_unclamped, 1e-12);
        let short_reclamped = short_unclamped.clamp().unwrap();
        assert!(short_reclamped.is_clamped());
        assert_curves_geometrically_equal(&short_bezier, &short_reclamped, 1e-12);

        let short_bezier_neg_unclamp = NurbsCurve::from_points(
            3,
            &[[0.0, 0.0], [1.0, 2.0], [2.0, -1.0], [3.0, 1.0]],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            Some(vec![1.0, 0.8, 1.2, 1.0]),
        )
        .unwrap();
        assert!(matches!(
            short_bezier_neg_unclamp.unclamp(),
            Err(NurbsError::NonPositiveWeight { index: 3, weight }) if weight < 0.0
        ));

        let partial_clamped = NurbsCurve::from_points(
            3,
            &[
                [0.0, 0.0],
                [1.0, 1.5],
                [2.0, -0.5],
                [3.0, 1.2],
                [4.0, 0.0],
                [5.0, 1.0],
            ],
            vec![0.0, 0.0, 0.0, 0.0, 0.4, 0.75, 1.0, 1.3, 1.6, 1.9],
            None,
        )
        .unwrap();
        assert!(!partial_clamped.is_clamped());
        let clamped_from_partial = partial_clamped.clamp().unwrap();
        assert!(clamped_from_partial.is_clamped());
        assert_curves_geometrically_equal(&partial_clamped, &clamped_from_partial, 1e-12);

        let mut near_periodic_kv = generate_periodic(3, 8).unwrap();
        near_periodic_kv[0] -= 5e-7;
        assert!(is_periodic_knots(&near_periodic_kv, 3, 1e-6));
        assert!(!is_periodic_knots(&near_periodic_kv, 3, 1e-7));

        let multi = sample_rational_cubic();
        assert!(matches!(
            multi.reparameterize_mobius(0.3, 0.0, 1.0, 1.0),
            Err(NurbsError::InvalidRange { .. })
        ));
        let extreme_c = 100.0_f64;
        let mob_extreme = qcirc
            .reparameterize_mobius(extreme_c, 0.0, extreme_c - 1.0, 1.0)
            .unwrap();
        for k in 0..=20 {
            let s = k as f64 / 20.0;
            let u = (extreme_c * s) / ((extreme_c - 1.0) * s + 1.0);
            for (va, vb) in qcirc
                .eval(u)
                .unwrap()
                .iter()
                .zip(mob_extreme.eval(s).unwrap().iter())
            {
                assert!((va - vb).abs() < 1e-11, "s={s}: {va} vs {vb}");
            }
        }
        let nonrat_lin = ca.reparameterize_mobius(2.0, 0.5, 0.0, 1.0).unwrap();
        assert!(!nonrat_lin.is_rational());
    }
}
