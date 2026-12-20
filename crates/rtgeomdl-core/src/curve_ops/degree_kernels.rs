use super::kernels::{decompose_bezier_kernel, validate_super_buffer};
use super::{BezierSegment, ChunkMetric, RemovalPlan};
use crate::basis::{basis_funs_into, find_span};
use crate::bezier::{bernstein, binomial};
use crate::error::NurbsError;
use crate::knot::{greville_abscissae, is_clamped, unique_knots_and_mults};
use crate::linalg::{collocation_banded, BandedPivLu};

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
        let alfi = safe_knot_ratio(win.u, knots[iu], knots[(i + ord + win.t) as usize], knots[iu]);
        let alfj = safe_knot_ratio(
            win.u,
            knots[(j - win.t) as usize],
            knots[(j + ord) as usize],
            knots[(j - win.t) as usize],
        );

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
        let alfi = safe_knot_ratio(win.u, knots[iu], knots[(i + ord + win.t) as usize], knots[iu]);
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

    let first_start = (r - degree) as isize;
    let last_start = (r - s) as isize;
    let mut temp = vec![0.0_f64; (2 * degree + 1) * ncomp];
    let mut blended = vec![0.0_f64; ncomp];
    let mut actual_removals = 0usize;
    let mut max_homog_err = 0.0_f64;

    for t in 0..max_removals {
        let ti = t as isize;
        let first = first_start - ti;
        let last = last_start + ti;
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
    joint_discontinuous: &[bool],
    mut plan_joint: F,
) -> Result<(Vec<f64>, Vec<f64>), NurbsError>
where
    F: FnMut(usize, &[f64], &[f64], usize, usize) -> Result<Option<RemovalPlan>, NurbsError>,
{
    let k_seg = segments.len();
    let mut out_pw = Vec::with_capacity((k_seg * (q + 1)) * ncomp);
    let mut out_kn = Vec::with_capacity(k_seg * (q + 1) + q + 2);
    out_pw.extend_from_slice(&segments[0].pw);
    out_kn.extend(std::iter::repeat_n(segments[0].u0, q + 1));

    let mut wpw = Vec::with_capacity((2 * q + 1) * ncomp);
    let mut wkn = Vec::with_capacity(3 * q + 2);

    for k in 1..k_seg {
        let seg = &segments[k];
        if joint_discontinuous[k - 1] {
            out_pw.extend_from_slice(&seg.pw);
            out_kn.extend(std::iter::repeat_n(seg.u0, q + 1));
            continue;
        }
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

fn elevate_continuous_component_collocation(
    pw: &[f64],
    ncomp: usize,
    knots: &[f64],
    degree: usize,
    times: usize,
    metric: ChunkMetric,
) -> Result<(Vec<f64>, Vec<f64>), NurbsError> {
    let ph = degree + times;
    let unique = unique_knots_and_mults(knots)?;
    let mut u_elev = Vec::with_capacity(knots.len() + unique.len() * times);
    for &(u_val, mult) in &unique {
        u_elev.extend(std::iter::repeat_n(u_val, mult + times));
    }
    let n_new = u_elev.len() - ph - 1;
    let tau = greville_abscissae(ph, &u_elev)?;

    let num_old = pw.len() / ncomp;
    let n_old = num_old - 1;
    let u_min = knots[degree];
    let u_max = knots[num_old];

    let mut basis = vec![0.0_f64; degree + 1];
    let mut left = vec![0.0_f64; degree + 1];
    let mut right = vec![0.0_f64; degree + 1];
    let mut rhs = vec![0.0_f64; n_new * ncomp];

    for (row, &u) in tau.iter().enumerate() {
        let dst = row * ncomp;
        if u == u_min {
            rhs[dst..dst + ncomp].copy_from_slice(&pw[..ncomp]);
            continue;
        }
        if u == u_max {
            rhs[dst..dst + ncomp].copy_from_slice(&pw[n_old * ncomp..]);
            continue;
        }
        let span = find_span(n_old, degree, u, knots)?;
        basis_funs_into(span, u, degree, knots, &mut basis, &mut left, &mut right)?;
        let first = span - degree;
        for (j, &nb) in basis.iter().enumerate() {
            let src = (first + j) * ncomp;
            for c in 0..ncomp {
                rhs[dst + c] += nb * pw[src + c];
            }
        }
    }

    let mat = collocation_banded(&tau, &u_elev, ph, n_new)?;
    let lu = BandedPivLu::factor(&mat)?;
    let out_pw = lu.solve_multi(&rhs, ncomp)?;
    for i in 0..n_new {
        let pt = &out_pw[i * ncomp..(i + 1) * ncomp];
        if !pt.iter().all(|v| v.is_finite()) || !metric.all_weights_positive(pt) {
            return Err(NurbsError::ConvergenceFailure {
                reason: "degree elevation collocation produced invalid control points",
                iterations: 0,
            });
        }
    }
    Ok((out_pw, u_elev))
}

fn elevate_degree_collocation(
    pw: &[f64],
    ncomp: usize,
    knots: &[f64],
    degree: usize,
    times: usize,
    metric: ChunkMetric,
) -> Result<(Vec<f64>, Vec<f64>), NurbsError> {
    let unique = unique_knots_and_mults(knots)?;
    let mut split_points = Vec::new();
    let mut cursor = unique[0].1;
    for &(u_val, mult) in &unique[1..unique.len() - 1] {
        if mult == degree + 1 {
            split_points.push((cursor, u_val));
        }
        cursor += mult;
    }

    if split_points.is_empty() {
        return elevate_continuous_component_collocation(pw, ncomp, knots, degree, times, metric);
    }

    let ph = degree + times;
    let num_ctrlpts = pw.len() / ncomp;
    let mut out_pw = Vec::new();
    let mut out_kn = Vec::new();
    let mut cp_start = 0usize;

    for (idx, &(split_lo, _)) in split_points
        .iter()
        .chain(std::iter::once(&(num_ctrlpts, 0.0)))
        .enumerate()
    {
        let sub_pw = &pw[cp_start * ncomp..split_lo * ncomp];
        let sub_knots = &knots[cp_start..split_lo + degree + 1];
        let (comp_pw, comp_kn) = elevate_continuous_component_collocation(
            sub_pw, ncomp, sub_knots, degree, times, metric,
        )?;
        out_pw.extend_from_slice(&comp_pw);
        if idx == 0 {
            out_kn.extend_from_slice(&comp_kn);
        } else {
            out_kn.extend_from_slice(&comp_kn[ph + 1..]);
        }
        cp_start = split_lo;
    }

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

    let joint_discontinuous: Vec<bool> = (0..elevated_segments.len().saturating_sub(1))
        .map(|j| unique[j + 1].1 == degree + 1)
        .collect();

    let reassembled = reassemble_with_joint_removal(
        &elevated_segments,
        ncomp,
        ph,
        &joint_discontinuous,
        |j, wpw, wkn, r, s| {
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
        },
    );

    match reassembled {
        Ok(res) => Ok(res),
        Err(NurbsError::ConvergenceFailure { .. }) => {
            elevate_degree_collocation(pw, ncomp, knots, degree, times, metric)
        }
        Err(e) => Err(e),
    }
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
    let joint_discontinuous: Vec<bool> = (0..reduced_segments.len().saturating_sub(1))
        .map(|j| unique[j + 1].1 == degree + 1)
        .collect();
    let (cur_pw, cur_knots) = reassemble_with_joint_removal(
        &reduced_segments,
        ncomp,
        p_new,
        &joint_discontinuous,
        |j, wpw, wkn, r, s| {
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
        },
    )?;

    Ok((cur_pw, cur_knots, metric.euclidean_err_bound(max_homog_err)))
}
