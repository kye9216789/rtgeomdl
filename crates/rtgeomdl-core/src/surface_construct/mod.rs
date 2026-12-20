mod network;
mod primitives;
mod sweep;
#[cfg(test)]
mod tests;

pub use network::{make_coons_surface, make_gordon_surface, CoonsSurfaceResult};
pub use primitives::{
    make_bilinear_surface, make_extruded_surface, make_revolved_surface, make_ruled_surface,
    make_spherical_triangle, scale_surface_nonuniform,
};
pub use sweep::{
    loft_curves, make_sweep_surface_interp, make_sweep_surface_noninterp,
    make_sweep_surface_translational, make_swung_surface, SweepFrameMode,
};

use crate::error::NurbsError;
use crate::knot::{unique_knots_and_mults, validate_knot_vector};
use crate::param::{norm, safe_unit_vec};
use crate::surface::NurbsSurface;

pub(super) fn validate_finite_slice(
    vals: &[f64],
    context: &'static str,
) -> Result<(), NurbsError> {
    for (idx, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context,
                index: idx,
                value: v,
            });
        }
    }
    Ok(())
}

#[inline]
pub(super) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(super) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(super) fn norm3(a: [f64; 3]) -> f64 {
    norm(&a)
}

pub(super) fn normalize3(
    v: [f64; 3],
    tol: f64,
    reason: &'static str,
) -> Result<[f64; 3], NurbsError> {
    let mut out = [0.0_f64; 3];
    let Some(len) = safe_unit_vec(&v, &mut out) else {
        return Err(NurbsError::DegenerateData { reason });
    };
    if len <= tol {
        return Err(NurbsError::DegenerateData { reason });
    }
    Ok(out)
}

fn unify_axis_knots(
    knot_lists: &mut [Vec<f64>],
    degree: usize,
    knot_tol: f64,
) -> Result<(Vec<f64>, Vec<usize>), NurbsError> {
    let mut all_interior: Vec<f64> = Vec::new();
    for knots in knot_lists.iter() {
        let uniq = unique_knots_and_mults(knots)?;
        if uniq.len() > 2 {
            for &(u, _) in &uniq[1..uniq.len() - 1] {
                all_interior.push(u);
            }
        }
    }
    all_interior.sort_by(|a, b| a.total_cmp(b));

    let mut canonical: Vec<f64> = Vec::new();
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
        canonical.push(sum / count as f64);
    }

    let mut union_mults = vec![0usize; canonical.len()];
    for knots in knot_lists.iter_mut() {
        let n_ctrl = knots.len() - degree - 1;
        for u in &mut knots[(degree + 1)..n_ctrl] {
            if let Some(&canon) = canonical
                .iter()
                .min_by(|&&a, &&b| (*u - a).abs().total_cmp(&(*u - b).abs()))
            {
                if (*u - canon).abs() <= knot_tol {
                    *u = canon;
                }
            }
        }
        validate_knot_vector(knots, degree, n_ctrl, false, true)?;
        for (c_idx, &canon) in canonical.iter().enumerate() {
            let mult = knots.iter().filter(|&&k| k == canon).count();
            if mult > union_mults[c_idx] {
                union_mults[c_idx] = mult;
            }
        }
    }
    Ok((canonical, union_mults))
}

fn missing_knots(existing: &[f64], canonical: &[f64], union_mults: &[usize]) -> Vec<f64> {
    let mut to_insert = Vec::new();
    for (&u_target, &target_mult) in canonical.iter().zip(union_mults.iter()) {
        let cur_mult = existing.iter().filter(|&&k| k == u_target).count();
        if target_mult > cur_mult {
            to_insert.extend(std::iter::repeat_n(u_target, target_mult - cur_mult));
        }
    }
    to_insert
}

pub(super) fn make_surfaces_compatible(
    surfaces: &[NurbsSurface],
    knot_tol: f64,
) -> Result<Vec<NurbsSurface>, NurbsError> {
    if surfaces.is_empty() {
        return Err(NurbsError::DegenerateData {
            reason: "at least one surface is required for make_surfaces_compatible",
        });
    }
    if !knot_tol.is_finite() || knot_tol < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "knot_tol must be finite and non-negative",
        });
    }

    let dim = surfaces[0].dim();
    let mut max_p = surfaces[0].degree_u();
    let mut max_q = surfaces[0].degree_v();
    let mut any_rational = surfaces[0].is_rational();
    for srf in &surfaces[1..] {
        if srf.dim() != dim {
            return Err(NurbsError::InvalidDimension { dim: srf.dim() });
        }
        max_p = max_p.max(srf.degree_u());
        max_q = max_q.max(srf.degree_v());
        any_rational |= srf.is_rational();
    }

    let mut elevated = Vec::with_capacity(surfaces.len());
    let mut knots_u_all = Vec::with_capacity(surfaces.len());
    let mut knots_v_all = Vec::with_capacity(surfaces.len());
    for srf in surfaces {
        let mut cur = srf
            .clamp()?
            .reparameterize_linear_u(0.0, 1.0)?
            .reparameterize_linear_v(0.0, 1.0)?;
        if max_p > cur.degree_u() {
            cur = cur.elevate_degree_u(max_p - cur.degree_u())?;
        }
        if max_q > cur.degree_v() {
            cur = cur.elevate_degree_v(max_q - cur.degree_v())?;
        }
        if any_rational && !cur.is_rational() {
            let n_total = cur.num_ctrlpts_u() * cur.num_ctrlpts_v();
            cur = NurbsSurface::new(
                cur.degree_u(),
                cur.degree_v(),
                cur.num_ctrlpts_u(),
                cur.num_ctrlpts_v(),
                dim,
                cur.ctrlpts().to_vec(),
                cur.knots_u().to_vec(),
                cur.knots_v().to_vec(),
                Some(vec![1.0_f64; n_total]),
            )?;
        }
        knots_u_all.push(cur.knots_u().to_vec());
        knots_v_all.push(cur.knots_v().to_vec());
        elevated.push(cur);
    }

    let (canon_u, mults_u) = unify_axis_knots(&mut knots_u_all, max_p, knot_tol)?;
    let (canon_v, mults_v) = unify_axis_knots(&mut knots_v_all, max_q, knot_tol)?;

    let mut final_knots_u = Vec::with_capacity(2 * (max_p + 1) + mults_u.iter().sum::<usize>());
    final_knots_u.extend(std::iter::repeat_n(0.0, max_p + 1));
    for (&u, &m) in canon_u.iter().zip(mults_u.iter()) {
        final_knots_u.extend(std::iter::repeat_n(u, m));
    }
    final_knots_u.extend(std::iter::repeat_n(1.0, max_p + 1));

    let mut final_knots_v = Vec::with_capacity(2 * (max_q + 1) + mults_v.iter().sum::<usize>());
    final_knots_v.extend(std::iter::repeat_n(0.0, max_q + 1));
    for (&v, &m) in canon_v.iter().zip(mults_v.iter()) {
        final_knots_v.extend(std::iter::repeat_n(v, m));
    }
    final_knots_v.extend(std::iter::repeat_n(1.0, max_q + 1));

    let mut out = Vec::with_capacity(elevated.len());
    for ((srf, ku), kv) in elevated
        .into_iter()
        .zip(knots_u_all)
        .zip(knots_v_all)
    {
        let snapped = NurbsSurface::new(
            srf.degree_u(),
            srf.degree_v(),
            srf.num_ctrlpts_u(),
            srf.num_ctrlpts_v(),
            dim,
            srf.ctrlpts().to_vec(),
            ku,
            kv,
            srf.weights().map(|w| w.to_vec()),
        )?;
        let ins_u = missing_knots(snapped.knots_u(), &canon_u, &mults_u);
        let ins_v = missing_knots(snapped.knots_v(), &canon_v, &mults_v);
        let refined = snapped.refine_knots(&ins_u, &ins_v)?;
        let exact = NurbsSurface::new(
            refined.degree_u(),
            refined.degree_v(),
            refined.num_ctrlpts_u(),
            refined.num_ctrlpts_v(),
            dim,
            refined.ctrlpts().to_vec(),
            final_knots_u.clone(),
            final_knots_v.clone(),
            refined.weights().map(|w| w.to_vec()),
        )?;
        out.push(exact);
    }

    Ok(out)
}
