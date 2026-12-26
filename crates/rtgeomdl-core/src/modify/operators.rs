use super::validate_target_slice;
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::knot::{greville_abscissae, multiplicity};
use crate::param::safe_unit_vec;
use crate::surface::NurbsSurface;

fn smooth_bell(s: f64) -> f64 {
    if s <= 0.0 || s >= 1.0 {
        0.0
    } else {
        let v = (std::f64::consts::PI * s).sin();
        v * v
    }
}

#[inline]
fn safe_span_ratio(u: f64, u_start: f64, u_end: f64) -> f64 {
    let span = u_end - u_start;
    if span.is_finite() {
        let diff = u - u_start;
        if diff.is_finite() {
            diff / span
        } else {
            (0.5 * u - 0.5 * u_start) / (0.5 * span)
        }
    } else {
        (0.5 * u - 0.5 * u_start) / (0.5 * u_end - 0.5 * u_start)
    }
}

fn validate_subrange(start: f64, end: f64, dom_min: f64, dom_max: f64) -> Result<(), NurbsError> {
    if !start.is_finite() {
        return Err(NurbsError::NonFiniteValue {
            context: "range_start",
            index: 0,
            value: start,
        });
    }
    if !end.is_finite() {
        return Err(NurbsError::NonFiniteValue {
            context: "range_end",
            index: 1,
            value: end,
        });
    }
    if start < dom_min || start > dom_max {
        return Err(NurbsError::ParameterOutOfDomain {
            u: start,
            start: dom_min,
            end: dom_max,
        });
    }
    if end < dom_min || end > dom_max {
        return Err(NurbsError::ParameterOutOfDomain {
            u: end,
            start: dom_min,
            end: dom_max,
        });
    }
    if start >= end {
        return Err(NurbsError::InvalidRange {
            reason: "range start must be strictly less than range end",
        });
    }
    Ok(())
}

fn normalize_unit_vector(
    vec_slice: &[f64],
    dim: usize,
    context: &'static str,
) -> Result<Vec<f64>, NurbsError> {
    validate_target_slice(vec_slice, dim, context)?;
    let mut unit = vec![0.0_f64; dim];
    if safe_unit_vec(vec_slice, &mut unit).is_none() {
        return Err(NurbsError::InvalidRange {
            reason: "direction or normal vector must have non-zero length",
        });
    }
    Ok(unit)
}

fn refine_span_uniform(
    knots: &[f64],
    degree: usize,
    u_start: f64,
    u_end: f64,
    count: usize,
) -> Vec<f64> {
    if count == 0 {
        return Vec::new();
    }
    let denom = (count + 1) as f64;
    let diff = u_end - u_start;
    let (half_mode, step) = if diff.is_finite() {
        (false, diff / denom)
    } else {
        (true, (0.5 * u_end - 0.5 * u_start) / denom)
    };
    let pos_at = |t_steps: f64| -> f64 {
        if half_mode {
            let h = t_steps * step;
            (u_start + h) + h
        } else {
            u_start + t_steps * step
        }
    };
    let mut new_knots = Vec::with_capacity(count);
    for k in 1..=count {
        let base = pos_at(k as f64);
        let lo = pos_at((k as f64) - 0.5);
        let hi = pos_at((k as f64) + 0.5);
        let mut candidate = base;
        if multiplicity(knots, candidate) >= degree {
            let mut offset = if half_mode { 0.5 * step } else { 0.25 * step };
            let mut found = false;
            for _ in 0..16 {
                let right = base + offset;
                if right < hi && right < u_end && multiplicity(knots, right) < degree {
                    candidate = right;
                    found = true;
                    break;
                }
                let left = base - offset;
                if left > lo && left > u_start && multiplicity(knots, left) < degree {
                    candidate = left;
                    found = true;
                    break;
                }
                offset *= 0.5;
            }
            if !found {
                continue;
            }
        }
        if candidate > u_start && candidate < u_end {
            new_knots.push(candidate);
        }
    }
    new_knots
}

fn support_contained_indices(
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
    u_start: f64,
    u_end: f64,
) -> Vec<usize> {
    let diff = u_end - u_start;
    let span_scale = if diff.is_finite() {
        diff
    } else {
        0.5 * u_end - 0.5 * u_start
    };
    let bound_eps = (1e-12 * span_scale)
        .max(8.0 * f64::EPSILON * u_start.abs().max(u_end.abs()))
        .max(f64::MIN_POSITIVE);
    let mut indices = Vec::new();
    for i in 0..num_ctrlpts {
        if knots[i] >= u_start - bound_eps && knots[i + degree + 1] <= u_end + bound_eps {
            indices.push(i);
        }
    }
    indices
}

fn project_point_onto_plane(pt: &mut [f64], plane_origin: &[f64], unit_normal: &[f64]) {
    let signed_dist: f64 = pt
        .iter()
        .zip(plane_origin.iter())
        .zip(unit_normal.iter())
        .map(|((&p, &o), &n)| (p - o) * n)
        .sum();
    for (p, &n) in pt.iter_mut().zip(unit_normal.iter()) {
        *p -= signed_dist * n;
    }
}

pub fn warp_curve(
    curve: &NurbsCurve,
    u_start: f64,
    u_end: f64,
    direction: &[f64],
    distance: f64,
    refine_knots_count: usize,
) -> Result<NurbsCurve, NurbsError> {
    let (u_min, u_max) = curve.domain();
    validate_subrange(u_start, u_end, u_min, u_max)?;
    let dim = curve.dim();
    let unit_dir = normalize_unit_vector(direction, dim, "direction")?;
    if !distance.is_finite() {
        return Err(NurbsError::NonFiniteValue {
            context: "distance",
            index: 0,
            value: distance,
        });
    }

    let working = if refine_knots_count > 0 {
        let new_knots = refine_span_uniform(
            curve.knots(),
            curve.degree(),
            u_start,
            u_end,
            refine_knots_count,
        );
        curve.refine_knots(&new_knots)?
    } else {
        curve.clone()
    };

    let p = working.degree();
    let n_ctrl = working.num_ctrlpts();
    let greville = greville_abscissae(p, working.knots())?;
    let active = support_contained_indices(working.knots(), p, n_ctrl, u_start, u_end);

    let mut new_ctrlpts = working.ctrlpts().to_vec();
    for i in active {
        let s = safe_span_ratio(greville[i], u_start, u_end);
        let shift = distance * smooth_bell(s);
        if shift != 0.0 {
            let base = i * dim;
            for d in 0..dim {
                new_ctrlpts[base + d] += shift * unit_dir[d];
            }
        }
    }

    NurbsCurve::new(
        p,
        dim,
        new_ctrlpts,
        working.knots().to_vec(),
        working.weights().map(|w| w.to_vec()),
    )
}

pub fn warp_surface(
    surface: &NurbsSurface,
    u_range: (f64, f64),
    v_range: (f64, f64),
    direction: &[f64],
    distance: f64,
    refine_u: usize,
    refine_v: usize,
) -> Result<NurbsSurface, NurbsError> {
    let (u_min, u_max) = surface.domain_u();
    let (v_min, v_max) = surface.domain_v();
    validate_subrange(u_range.0, u_range.1, u_min, u_max)?;
    validate_subrange(v_range.0, v_range.1, v_min, v_max).map_err(NurbsError::on_v_axis)?;
    let dim = surface.dim();
    let unit_dir = normalize_unit_vector(direction, dim, "direction")?;
    if !distance.is_finite() {
        return Err(NurbsError::NonFiniteValue {
            context: "distance",
            index: 0,
            value: distance,
        });
    }

    let ku = refine_span_uniform(
        surface.knots_u(),
        surface.degree_u(),
        u_range.0,
        u_range.1,
        refine_u,
    );
    let kv = refine_span_uniform(
        surface.knots_v(),
        surface.degree_v(),
        v_range.0,
        v_range.1,
        refine_v,
    );
    let working = if !ku.is_empty() || !kv.is_empty() {
        surface.refine_knots(&ku, &kv)?
    } else {
        surface.clone()
    };

    let p = working.degree_u();
    let q = working.degree_v();
    let nu = working.num_ctrlpts_u();
    let nv = working.num_ctrlpts_v();
    let gu = greville_abscissae(p, working.knots_u())?;
    let gv = greville_abscissae(q, working.knots_v())?;
    let active_u = support_contained_indices(working.knots_u(), p, nu, u_range.0, u_range.1);
    let active_v = support_contained_indices(working.knots_v(), q, nv, v_range.0, v_range.1);

    let mut new_ctrlpts = working.ctrlpts().to_vec();
    for &i in &active_u {
        let bell_u = smooth_bell(safe_span_ratio(gu[i], u_range.0, u_range.1));
        if bell_u == 0.0 {
            continue;
        }
        for &j in &active_v {
            let shift = distance * bell_u * smooth_bell(safe_span_ratio(gv[j], v_range.0, v_range.1));
            if shift != 0.0 {
                let base = (i * nv + j) * dim;
                for d in 0..dim {
                    new_ctrlpts[base + d] += shift * unit_dir[d];
                }
            }
        }
    }

    NurbsSurface::new(
        p,
        q,
        nu,
        nv,
        dim,
        new_ctrlpts,
        working.knots_u().to_vec(),
        working.knots_v().to_vec(),
        working.weights().map(|w| w.to_vec()),
    )
}

pub fn flatten_curve_to_plane(
    curve: &NurbsCurve,
    u_start: f64,
    u_end: f64,
    plane_origin: &[f64],
    plane_normal: &[f64],
    auto_refine: bool,
) -> Result<NurbsCurve, NurbsError> {
    let (u_min, u_max) = curve.domain();
    validate_subrange(u_start, u_end, u_min, u_max)?;
    let dim = curve.dim();
    validate_target_slice(plane_origin, dim, "plane_origin")?;
    let unit_normal = normalize_unit_vector(plane_normal, dim, "plane_normal")?;

    let p = curve.degree();
    let working = if auto_refine {
        let initial =
            support_contained_indices(curve.knots(), p, curve.num_ctrlpts(), u_start, u_end);
        if initial.len() < p + 1 {
            let new_knots = refine_span_uniform(curve.knots(), p, u_start, u_end, 2 * p + 2);
            curve.refine_knots(&new_knots)?
        } else {
            curve.clone()
        }
    } else {
        curve.clone()
    };

    let active =
        support_contained_indices(working.knots(), p, working.num_ctrlpts(), u_start, u_end);
    let mut new_ctrlpts = working.ctrlpts().to_vec();
    for i in active {
        let base = i * dim;
        project_point_onto_plane(&mut new_ctrlpts[base..base + dim], plane_origin, &unit_normal);
    }

    NurbsCurve::new(
        p,
        dim,
        new_ctrlpts,
        working.knots().to_vec(),
        working.weights().map(|w| w.to_vec()),
    )
}

pub fn flatten_surface_to_plane(
    surface: &NurbsSurface,
    u_range: (f64, f64),
    v_range: (f64, f64),
    plane_origin: &[f64],
    plane_normal: &[f64],
    auto_refine: bool,
) -> Result<NurbsSurface, NurbsError> {
    let (u_min, u_max) = surface.domain_u();
    let (v_min, v_max) = surface.domain_v();
    validate_subrange(u_range.0, u_range.1, u_min, u_max)?;
    validate_subrange(v_range.0, v_range.1, v_min, v_max).map_err(NurbsError::on_v_axis)?;
    let dim = surface.dim();
    validate_target_slice(plane_origin, dim, "plane_origin")?;
    let unit_normal = normalize_unit_vector(plane_normal, dim, "plane_normal")?;

    let p = surface.degree_u();
    let q = surface.degree_v();
    let working = if auto_refine {
        let init_u = support_contained_indices(
            surface.knots_u(),
            p,
            surface.num_ctrlpts_u(),
            u_range.0,
            u_range.1,
        );
        let init_v = support_contained_indices(
            surface.knots_v(),
            q,
            surface.num_ctrlpts_v(),
            v_range.0,
            v_range.1,
        );
        let ku = if init_u.len() < p + 1 {
            refine_span_uniform(surface.knots_u(), p, u_range.0, u_range.1, 2 * p + 2)
        } else {
            Vec::new()
        };
        let kv = if init_v.len() < q + 1 {
            refine_span_uniform(surface.knots_v(), q, v_range.0, v_range.1, 2 * q + 2)
        } else {
            Vec::new()
        };
        if !ku.is_empty() || !kv.is_empty() {
            surface.refine_knots(&ku, &kv)?
        } else {
            surface.clone()
        }
    } else {
        surface.clone()
    };

    let nu = working.num_ctrlpts_u();
    let nv = working.num_ctrlpts_v();
    let active_u = support_contained_indices(working.knots_u(), p, nu, u_range.0, u_range.1);
    let active_v = support_contained_indices(working.knots_v(), q, nv, v_range.0, v_range.1);
    let mut new_ctrlpts = working.ctrlpts().to_vec();
    for &i in &active_u {
        for &j in &active_v {
            let base = (i * nv + j) * dim;
            project_point_onto_plane(&mut new_ctrlpts[base..base + dim], plane_origin, &unit_normal);
        }
    }

    NurbsSurface::new(
        p,
        q,
        nu,
        nv,
        dim,
        new_ctrlpts,
        working.knots_u().to_vec(),
        working.knots_v().to_vec(),
        working.weights().map(|w| w.to_vec()),
    )
}

pub fn bend_curve(
    curve: &NurbsCurve,
    u_start: f64,
    u_end: f64,
    attractor: &[f64],
    factor: f64,
    refine_knots_count: usize,
) -> Result<NurbsCurve, NurbsError> {
    let (u_min, u_max) = curve.domain();
    validate_subrange(u_start, u_end, u_min, u_max)?;
    let dim = curve.dim();
    validate_target_slice(attractor, dim, "attractor")?;
    if !factor.is_finite() {
        return Err(NurbsError::NonFiniteValue {
            context: "factor",
            index: 0,
            value: factor,
        });
    }
    if !(0.0..=1.0).contains(&factor) {
        return Err(NurbsError::InvalidRange {
            reason: "bend factor must lie in [0.0, 1.0]",
        });
    }

    let working = if refine_knots_count > 0 {
        let new_knots = refine_span_uniform(
            curve.knots(),
            curve.degree(),
            u_start,
            u_end,
            refine_knots_count,
        );
        curve.refine_knots(&new_knots)?
    } else {
        curve.clone()
    };

    let p = working.degree();
    let n_ctrl = working.num_ctrlpts();
    let greville = greville_abscissae(p, working.knots())?;
    let active = support_contained_indices(working.knots(), p, n_ctrl, u_start, u_end);

    let mut new_ctrlpts = working.ctrlpts().to_vec();
    for i in active {
        let beta = factor * smooth_bell(safe_span_ratio(greville[i], u_start, u_end));
        if beta != 0.0 {
            let one_minus = 1.0 - beta;
            let base = i * dim;
            for d in 0..dim {
                new_ctrlpts[base + d] = one_minus * new_ctrlpts[base + d] + beta * attractor[d];
            }
        }
    }

    NurbsCurve::new(
        p,
        dim,
        new_ctrlpts,
        working.knots().to_vec(),
        working.weights().map(|w| w.to_vec()),
    )
}

pub fn bend_surface(
    surface: &NurbsSurface,
    u_range: (f64, f64),
    v_range: (f64, f64),
    attractor: &[f64],
    factor: f64,
    refine_u: usize,
    refine_v: usize,
) -> Result<NurbsSurface, NurbsError> {
    let (u_min, u_max) = surface.domain_u();
    let (v_min, v_max) = surface.domain_v();
    validate_subrange(u_range.0, u_range.1, u_min, u_max)?;
    validate_subrange(v_range.0, v_range.1, v_min, v_max).map_err(NurbsError::on_v_axis)?;
    let dim = surface.dim();
    validate_target_slice(attractor, dim, "attractor")?;
    if !factor.is_finite() {
        return Err(NurbsError::NonFiniteValue {
            context: "factor",
            index: 0,
            value: factor,
        });
    }
    if !(0.0..=1.0).contains(&factor) {
        return Err(NurbsError::InvalidRange {
            reason: "bend factor must lie in [0.0, 1.0]",
        });
    }

    let ku = refine_span_uniform(
        surface.knots_u(),
        surface.degree_u(),
        u_range.0,
        u_range.1,
        refine_u,
    );
    let kv = refine_span_uniform(
        surface.knots_v(),
        surface.degree_v(),
        v_range.0,
        v_range.1,
        refine_v,
    );
    let working = if !ku.is_empty() || !kv.is_empty() {
        surface.refine_knots(&ku, &kv)?
    } else {
        surface.clone()
    };

    let p = working.degree_u();
    let q = working.degree_v();
    let nu = working.num_ctrlpts_u();
    let nv = working.num_ctrlpts_v();
    let gu = greville_abscissae(p, working.knots_u())?;
    let gv = greville_abscissae(q, working.knots_v())?;
    let active_u = support_contained_indices(working.knots_u(), p, nu, u_range.0, u_range.1);
    let active_v = support_contained_indices(working.knots_v(), q, nv, v_range.0, v_range.1);

    let mut new_ctrlpts = working.ctrlpts().to_vec();
    for &i in &active_u {
        let bell_u = smooth_bell(safe_span_ratio(gu[i], u_range.0, u_range.1));
        if bell_u == 0.0 {
            continue;
        }
        for &j in &active_v {
            let beta = factor * bell_u * smooth_bell(safe_span_ratio(gv[j], v_range.0, v_range.1));
            if beta != 0.0 {
                let one_minus = 1.0 - beta;
                let base = (i * nv + j) * dim;
                for d in 0..dim {
                    new_ctrlpts[base + d] = one_minus * new_ctrlpts[base + d] + beta * attractor[d];
                }
            }
        }
    }

    NurbsSurface::new(
        p,
        q,
        nu,
        nv,
        dim,
        new_ctrlpts,
        working.knots_u().to_vec(),
        working.knots_v().to_vec(),
        working.weights().map(|w| w.to_vec()),
    )
}
