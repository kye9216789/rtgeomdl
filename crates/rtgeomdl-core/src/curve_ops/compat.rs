use super::degree_kernels::elevate_degree_kernel;
use super::kernels::{clamp_kernel, refine_knots_kernel};
use super::{center_points, unshift_points, ChunkMetric};
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::homog::{geometric_weight_scale, lift_strided_scaled, HomogCurve};
use crate::knot::{is_clamped, unique_knots_and_mults, validate_knot_vector};

fn lift_for_compat(
    crv: &NurbsCurve,
    rational: bool,
) -> Result<(HomogCurve, Option<Vec<f64>>, f64), NurbsError> {
    let dim = crv.dim();
    if !rational {
        let hc = HomogCurve::from_euclidean(
            crv.degree(),
            dim,
            crv.ctrlpts(),
            crv.knots().to_vec(),
            None,
        )?;
        return Ok((hc, None, 1.0));
    }
    match crv.weights() {
        Some(w) => {
            let (shifted, origin, _max_r) = center_points(crv.ctrlpts(), dim);
            let w_scale = geometric_weight_scale(w)?;
            let mut pw = vec![0.0_f64; crv.num_ctrlpts() * (dim + 1)];
            lift_strided_scaled(&shifted, w, dim, None, w_scale, &mut pw)?;
            Ok((
                HomogCurve {
                    degree: crv.degree(),
                    dim,
                    rational: true,
                    pw,
                    knots: crv.knots().to_vec(),
                },
                Some(origin),
                w_scale,
            ))
        }
        None => {
            let n_pts = crv.num_ctrlpts();
            let mut pw = Vec::with_capacity(n_pts * (dim + 1));
            for pt in crv.ctrlpts().chunks_exact(dim) {
                pw.extend_from_slice(pt);
                pw.push(1.0);
            }
            Ok((
                HomogCurve {
                    degree: crv.degree(),
                    dim,
                    rational: true,
                    pw,
                    knots: crv.knots().to_vec(),
                },
                None,
                1.0,
            ))
        }
    }
}

fn rescale_clamped_knots_unit(knots: &mut [f64], degree: usize, num_ctrlpts: usize) {
    let u_min = knots[degree];
    let u_max = knots[num_ctrlpts];
    let span = u_max - u_min;
    if span.is_finite() {
        for u in knots.iter_mut() {
            *u = (*u - u_min) / span;
        }
    } else {
        let half_span = 0.5 * u_max - 0.5 * u_min;
        for u in knots.iter_mut() {
            *u = (0.5 * *u - 0.5 * u_min) / half_span;
        }
    }
    for k in &mut knots[..=degree] {
        *k = 0.0;
    }
    for k in &mut knots[num_ctrlpts..] {
        *k = 1.0;
    }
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
        let (mut hc, origin, w_scale) = lift_for_compat(crv, any_rational)?;
        let ncomp = hc.ncomp();
        if !is_clamped(&hc.knots, hc.degree) {
            let (pw, knots) = clamp_kernel(&hc.pw, ncomp, &hc.knots, hc.degree)?;
            hc.pw = pw;
            hc.knots = knots;
        }
        let n_ctrl = hc.num_ctrlpts();
        rescale_clamped_knots_unit(&mut hc.knots, hc.degree, n_ctrl);

        let delta_deg = max_degree - hc.degree;
        if delta_deg > 0 {
            let metric = ChunkMetric::from_homogeneous_buffer(&hc.pw, hc.dim, hc.rational)?;
            let (pw, knots) =
                elevate_degree_kernel(&hc.pw, ncomp, &hc.knots, hc.degree, delta_deg, metric)?;
            hc.pw = pw;
            hc.knots = knots;
            hc.degree = max_degree;
        }
        normalized.push((hc, origin, w_scale));
    }

    let mut all_interior: Vec<f64> = Vec::new();
    for (hc, _, _) in &normalized {
        let uniq = unique_knots_and_mults(&hc.knots)?;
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

    let mut union_mults = vec![0usize; canonical_knots.len()];
    for (hc, _, _) in &mut normalized {
        let p = hc.degree;
        let n_ctrl = hc.num_ctrlpts();
        for u in &mut hc.knots[(p + 1)..n_ctrl] {
            if let Some(&canon) = canonical_knots
                .iter()
                .min_by(|&&a, &&b| (*u - a).abs().total_cmp(&(*u - b).abs()))
            {
                if (*u - canon).abs() <= knot_tol {
                    *u = canon;
                }
            }
        }
        validate_knot_vector(&hc.knots, p, n_ctrl, false, true)?;
        for (c_idx, &canon) in canonical_knots.iter().enumerate() {
            let mult = hc.knots.iter().filter(|&&k| k == canon).count();
            if mult > union_mults[c_idx] {
                union_mults[c_idx] = mult;
            }
        }
    }

    let mut result = Vec::with_capacity(normalized.len());
    for (mut hc, origin, w_scale) in normalized {
        let mut to_insert = Vec::new();
        for (&u_target, &target_mult) in canonical_knots.iter().zip(union_mults.iter()) {
            let cur_mult = hc.knots.iter().filter(|&&k| k == u_target).count();
            if target_mult > cur_mult {
                to_insert.extend(std::iter::repeat_n(u_target, target_mult - cur_mult));
            }
        }
        if !to_insert.is_empty() {
            let (pw, knots) =
                refine_knots_kernel(&hc.pw, hc.ncomp(), &hc.knots, hc.degree, &to_insert)?;
            hc.pw = pw;
            hc.knots = knots;
        }
        let (mut ctrlpts, mut weights) = hc.to_euclidean()?;
        if let Some(orig) = origin.as_deref() {
            unshift_points(&mut ctrlpts, hc.dim, orig);
        }
        if let Some(ref mut ws) = weights {
            if w_scale != 1.0
                && w_scale.is_finite()
                && w_scale > 0.0
                && ws.iter().all(|&w| {
                    let r = w * w_scale;
                    r.is_finite() && r > 0.0
                })
            {
                for w in ws.iter_mut() {
                    *w *= w_scale;
                }
            }
        }
        result.push(NurbsCurve::new(
            hc.degree,
            hc.dim,
            ctrlpts,
            hc.knots,
            weights,
        )?);
    }

    Ok(result)
}
