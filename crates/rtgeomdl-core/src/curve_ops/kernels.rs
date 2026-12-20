use super::BezierSegment;
use crate::basis::{find_span, find_span_mult};
use crate::bezier::decompose_segments_into;
use crate::error::NurbsError;
use crate::knot::is_clamped;

#[inline]
fn safe_knot_ratio(num_hi: f64, num_lo: f64, den_hi: f64, den_lo: f64) -> f64 {
    let num = num_hi - num_lo;
    let den = den_hi - den_lo;
    if num.is_finite() && den.is_finite() {
        num / den
    } else {
        (0.5 * num_hi - 0.5 * num_lo) / (0.5 * den_hi - 0.5 * den_lo)
    }
}

#[inline]
fn safe_unclamp_dt(cand: f64, fallback: f64) -> f64 {
    if cand > 0.0 && cand.is_finite() && (!fallback.is_finite() || cand <= 1e3 * fallback) {
        cand
    } else {
        fallback
    }
}

pub(super) fn validate_super_buffer(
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
    let new_mult = s.checked_add(times).ok_or(NurbsError::InvalidMultiplicity {
        multiplicity: usize::MAX,
        reason: "knot insertion would exceed allowed multiplicity",
    })?;
    if new_mult > degree {
        return Err(NurbsError::InvalidMultiplicity {
            multiplicity: new_mult,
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
            let alpha = safe_knot_ratio(u, knots[l_idx + i], knots[i + k + 1], knots[l_idx + i]);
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
            let alpha = safe_knot_ratio(u, u_lo, u_hi, u_lo);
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
        let new_mult = existing
            .checked_add(add_count)
            .ok_or(NurbsError::InvalidMultiplicity {
                multiplicity: usize::MAX,
                reason: "knot refinement would exceed allowed multiplicity",
            })?;
        if new_mult > max_allowed {
            return Err(NurbsError::InvalidMultiplicity {
                multiplicity: new_mult,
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
            let u_hi = ubar[k + l];
            let dst = (ind - 1) * ncomp;
            let src = ind * ncomp;
            if u_hi == xj {
                qw.copy_within(src..src + ncomp, dst);
            } else {
                let alfa = safe_knot_ratio(u_hi, xj, u_hi, knots[i - degree + l]);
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
    let (_num_ctrlpts, _n) = validate_super_buffer(pw, ncomp, knots, degree)?;
    if !is_clamped(knots, degree) {
        return Err(NurbsError::UnclampedKnots);
    }

    let seg_len = (degree + 1) * ncomp;
    let mut flat = Vec::new();
    let mut bounds = Vec::new();
    let n_seg = decompose_segments_into(pw, ncomp, knots, degree, &mut flat, &mut bounds);
    let mut segments = Vec::with_capacity(n_seg);
    for (s, &(u0, u1)) in bounds.iter().enumerate() {
        let base = s * seg_len;
        segments.push(BezierSegment {
            pw: flat[base..base + seg_len].to_vec(),
            u0,
            u1,
        });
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
            let dt = safe_unclamp_dt(out_knots[n - i + 1] - out_knots[n - i], fallback_left);
            out_knots[degree - i - 1] = out_knots[degree - i] - dt;
            let mut k = degree - 1;
            for j in (0..=i).rev() {
                let u_lo = out_knots[k];
                let u_c = out_knots[degree];
                let u_hi = out_knots[degree + j + 1];
                let beta = safe_knot_ratio(u_c, u_lo, u_hi, u_c);
                let dst = j * ncomp;
                let nxt = (j + 1) * ncomp;
                for c in 0..ncomp {
                    out_pw[dst + c] = out_pw[dst + c] + beta * (out_pw[dst + c] - out_pw[nxt + c]);
                }
                k -= 1;
            }
        }
    }

    let dt0 = safe_unclamp_dt(
        out_knots[n - degree + 2] - out_knots[n - degree + 1],
        fallback_left,
    );
    out_knots[0] = out_knots[1] - dt0;

    if degree >= 2 {
        for i in 0..=(degree - 2) {
            let dt = safe_unclamp_dt(out_knots[degree + i + 1] - out_knots[degree + i], fallback_right);
            out_knots[n + i + 2] = out_knots[n + i + 1] + dt;
            for j in (0..=i).rev() {
                let u_lo = out_knots[n - j];
                let u_c = out_knots[n + 1];
                let u_hi = out_knots[n - j + i + 2];
                let beta = safe_knot_ratio(u_hi, u_c, u_c, u_lo);
                let dst = (n - j) * ncomp;
                let prev = (n - j - 1) * ncomp;
                for c in 0..ncomp {
                    out_pw[dst + c] = out_pw[dst + c] + beta * (out_pw[dst + c] - out_pw[prev + c]);
                }
            }
        }
    }

    let dtm = safe_unclamp_dt(
        out_knots[2 * degree] - out_knots[2 * degree - 1],
        fallback_right,
    );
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
    let u0 = knots[degree];
    let u1 = knots[n + 1];
    let u_sum = u0 + u1;
    let mut rev_knots = vec![0.0_f64; knots.len()];
    for j in 0..=m {
        let src_idx = m - j;
        let k = knots[src_idx];
        let v = if k == u0 {
            u1
        } else if k == u1 {
            u0
        } else {
            let mapped = if u_sum.is_finite() {
                let s = u_sum - k;
                if s.is_finite() {
                    s
                } else {
                    let d = u1 - k;
                    if d.is_finite() {
                        u0 + d
                    } else {
                        u1 - (k - u0)
                    }
                }
            } else {
                let d = u1 - k;
                if d.is_finite() {
                    let s = u0 + d;
                    if s.is_finite() {
                        s
                    } else {
                        u1 - (k - u0)
                    }
                } else {
                    u1 - (k - u0)
                }
            };
            if src_idx > degree && src_idx < n + 1 {
                mapped.clamp(u0, u1)
            } else {
                mapped
            }
        };
        rev_knots[j] = if j > 0 && v < rev_knots[j - 1] {
            rev_knots[j - 1]
        } else {
            v
        };
    }

    Ok((rev_pw, rev_knots))
}
