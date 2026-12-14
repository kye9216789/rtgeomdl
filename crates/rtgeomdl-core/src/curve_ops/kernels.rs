use super::BezierSegment;
use crate::basis::{find_span, find_span_mult};
use crate::error::NurbsError;
use crate::knot::is_clamped;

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
