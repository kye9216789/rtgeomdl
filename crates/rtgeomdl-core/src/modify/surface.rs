use std::collections::BTreeSet;

use super::{validate_target_slice, SUPPORT_EPS};
use crate::basis::{basis_funs, ders_basis_funs_into, find_span};
use crate::error::NurbsError;
use crate::homog::{pow2_max_scale, rat_deriv_quotient_2d};
use crate::linalg::{solve_dense_minimum_norm, LinalgPar};
use crate::surface::NurbsSurface;

#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceConstraint {
    pub u: f64,
    pub v: f64,
    pub order_u: usize,
    pub order_v: usize,
    pub target: Vec<f64>,
}

#[inline]
fn patch_weight_divisor(
    weights: &[f64],
    first_u: usize,
    first_v: usize,
    p1: usize,
    q1: usize,
    nv: usize,
) -> f64 {
    let mut w_min = f64::INFINITY;
    let mut w_max = 0.0_f64;
    for r in 0..p1 {
        let row_base = (first_u + r) * nv + first_v;
        for &w in &weights[row_base..row_base + q1] {
            let a = w.abs();
            if a < w_min {
                w_min = a;
            }
            if a > w_max {
                w_max = a;
            }
        }
    }
    if w_min >= 1e-30 && w_max <= 1e30 {
        1.0
    } else {
        pow2_max_scale(w_max)
    }
}

#[inline]
fn scale_w(w: f64, divisor: f64) -> f64 {
    if divisor == 1.0 {
        w
    } else {
        w / divisor
    }
}

fn active_rational_surface_basis(
    surface: &NurbsSurface,
    u: f64,
    v: f64,
) -> Result<(usize, usize, Vec<f64>, f64), NurbsError> {
    let p = surface.degree_u();
    let q = surface.degree_v();
    let nu = surface.num_ctrlpts_u();
    let nv = surface.num_ctrlpts_v();
    let span_u = find_span(nu - 1, p, u, surface.knots_u())?;
    let span_v = find_span(nv - 1, q, v, surface.knots_v()).map_err(NurbsError::on_v_axis)?;
    let nu_vals = basis_funs(span_u, u, p, surface.knots_u())?;
    let nv_vals = basis_funs(span_v, v, q, surface.knots_v())?;

    let p1 = p + 1;
    let q1 = q + 1;
    let first_u = span_u - p;
    let first_v = span_v - q;
    let mut r_vals = vec![0.0_f64; p1 * q1];

    let w_sum = match surface.weights() {
        Some(weights) => {
            let w_div = patch_weight_divisor(weights, first_u, first_v, p1, q1, nv);
            let mut sum = 0.0_f64;
            for r in 0..p1 {
                let row_base = (first_u + r) * nv + first_v;
                let nu_r = nu_vals[r];
                for s in 0..q1 {
                    let nw = nu_r * nv_vals[s] * scale_w(weights[row_base + s], w_div);
                    r_vals[r * q1 + s] = nw;
                    sum += nw;
                }
            }
            if !sum.is_finite() || sum <= 0.0 {
                return Err(NurbsError::ZeroRationalDenominator { u });
            }
            for val in &mut r_vals {
                *val /= sum;
            }
            sum
        }
        None => {
            for r in 0..p1 {
                let nu_r = nu_vals[r];
                for s in 0..q1 {
                    r_vals[r * q1 + s] = nu_r * nv_vals[s];
                }
            }
            1.0
        }
    };

    Ok((span_u, span_v, r_vals, w_sum))
}

pub fn reposition_surface_point(
    surface: &NurbsSurface,
    u: f64,
    v: f64,
    idx_u: usize,
    idx_v: usize,
    target: &[f64],
) -> Result<NurbsSurface, NurbsError> {
    let nu = surface.num_ctrlpts_u();
    let nv = surface.num_ctrlpts_v();
    let dim = surface.dim();
    if idx_u >= nu {
        return Err(NurbsError::InvalidBasisIndex {
            index: idx_u,
            max_index: nu - 1,
        });
    }
    if idx_v >= nv {
        return Err(NurbsError::InvalidBasisIndex {
            index: idx_v,
            max_index: nv - 1,
        });
    }
    validate_target_slice(target, dim, "target")?;

    let p = surface.degree_u();
    let q = surface.degree_v();
    let (span_u, span_v, r_vals, _) = active_rational_surface_basis(surface, u, v)?;
    let first_u = span_u - p;
    let first_v = span_v - q;
    if idx_u < first_u || idx_u > span_u || idx_v < first_v || idx_v > span_v {
        return Err(NurbsError::InvalidRange {
            reason: "parameter (u, v) is outside the support of (idx_u, idx_v)",
        });
    }
    let alpha = r_vals[(idx_u - first_u) * (q + 1) + (idx_v - first_v)];
    if alpha <= SUPPORT_EPS {
        return Err(NurbsError::InvalidRange {
            reason: "rational basis function vanishes at (u, v) for (idx_u, idx_v)",
        });
    }

    let current = surface.eval(u, v)?;
    let mut new_ctrlpts = surface.ctrlpts().to_vec();
    let base = (idx_u * nv + idx_v) * dim;
    for d in 0..dim {
        new_ctrlpts[base + d] += (target[d] - current[d]) / alpha;
    }

    NurbsSurface::new(
        p,
        q,
        nu,
        nv,
        dim,
        new_ctrlpts,
        surface.knots_u().to_vec(),
        surface.knots_v().to_vec(),
        surface.weights().map(|w| w.to_vec()),
    )
}

pub fn modify_surface_weight(
    surface: &NurbsSurface,
    u: f64,
    v: f64,
    idx_u: usize,
    idx_v: usize,
    alpha: f64,
) -> Result<NurbsSurface, NurbsError> {
    let nu = surface.num_ctrlpts_u();
    let nv = surface.num_ctrlpts_v();
    if idx_u >= nu {
        return Err(NurbsError::InvalidBasisIndex {
            index: idx_u,
            max_index: nu - 1,
        });
    }
    if idx_v >= nv {
        return Err(NurbsError::InvalidBasisIndex {
            index: idx_v,
            max_index: nv - 1,
        });
    }
    if !alpha.is_finite() {
        return Err(NurbsError::NonFiniteValue {
            context: "alpha",
            index: 0,
            value: alpha,
        });
    }
    if alpha >= 1.0 {
        return Err(NurbsError::InvalidRange {
            reason: "alpha must be strictly less than 1.0 (control point is unreachable with finite weight)",
        });
    }

    let p = surface.degree_u();
    let q = surface.degree_v();
    let (span_u, span_v, r_vals, _) = active_rational_surface_basis(surface, u, v)?;
    let first_u = span_u - p;
    let first_v = span_v - q;
    if idx_u < first_u || idx_u > span_u || idx_v < first_v || idx_v > span_v {
        return Err(NurbsError::InvalidRange {
            reason: "parameter (u, v) is outside the support of (idx_u, idx_v)",
        });
    }
    let r_kl = r_vals[(idx_u - first_u) * (q + 1) + (idx_v - first_v)];
    if r_kl <= SUPPORT_EPS {
        return Err(NurbsError::InvalidRange {
            reason: "rational basis function vanishes at (u, v) for (idx_u, idx_v)",
        });
    }

    let denom = r_kl * (1.0 - alpha);
    let numer = r_kl + alpha * (1.0 - r_kl);
    if !numer.is_finite() || !denom.is_finite() || denom <= 0.0 || numer <= 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "requested alpha requires a non-positive weight",
        });
    }

    let mut weights = surface
        .weights()
        .map(|w| w.to_vec())
        .unwrap_or_else(|| vec![1.0_f64; nu * nv]);
    let flat_idx = idx_u * nv + idx_v;
    let new_w = weights[flat_idx] * (numer / denom);
    if !new_w.is_finite() || new_w <= 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "computed modified weight is non-positive or non-finite",
        });
    }
    weights[flat_idx] = new_w;

    NurbsSurface::new(
        p,
        q,
        nu,
        nv,
        surface.dim(),
        surface.ctrlpts().to_vec(),
        surface.knots_u().to_vec(),
        surface.knots_v().to_vec(),
        Some(weights),
    )
}

fn surface_constraint_row(
    surface: &NurbsSurface,
    constraint: &SurfaceConstraint,
    rhs_out: &mut [f64],
) -> Result<(usize, Vec<f64>), NurbsError> {
    let p = surface.degree_u();
    let q = surface.degree_v();
    let nu = surface.num_ctrlpts_u();
    let nv = surface.num_ctrlpts_v();
    let dim = surface.dim();
    let a = constraint.order_u;
    let b = constraint.order_v;

    validate_target_slice(&constraint.target, dim, "constraint_target")?;

    let total_order = a.checked_add(b).ok_or(NurbsError::InvalidRange {
        reason: "surface constraint derivative order overflows usize",
    })?;

    if a == 0 && b == 0 {
        let (span_u, span_v, r_vals, _) =
            active_rational_surface_basis(surface, constraint.u, constraint.v)?;
        let first_u = span_u - p;
        let first_v = span_v - q;
        let cur = surface.eval(constraint.u, constraint.v)?;
        for d in 0..dim {
            rhs_out[d] = constraint.target[d] - cur[d];
        }
        return Ok((first_u * nv + first_v, r_vals));
    }

    let span_u = find_span(nu - 1, p, constraint.u, surface.knots_u())?;
    let span_v = find_span(nv - 1, q, constraint.v, surface.knots_v()).map_err(NurbsError::on_v_axis)?;
    let p1 = p + 1;
    let q1 = q + 1;
    let first_u = span_u - p;
    let first_v = span_v - q;

    let mut ders_u = vec![0.0_f64; (a + 1) * p1];
    let mut ders_v = vec![0.0_f64; (b + 1) * q1];
    ders_basis_funs_into(span_u, constraint.u, p, a, surface.knots_u(), &mut ders_u)?;
    ders_basis_funs_into(span_v, constraint.v, q, b, surface.knots_v(), &mut ders_v)?;

    let row = match surface.weights() {
        None => {
            let du_row = &ders_u[a * p1..(a + 1) * p1];
            let dv_row = &ders_v[b * q1..(b + 1) * q1];
            du_row
                .iter()
                .flat_map(|&du| dv_row.iter().map(move |&dv| du * dv))
                .collect()
        }
        Some(weights) => {
            let w_div = patch_weight_divisor(weights, first_u, first_v, p1, q1, nv);
            let active_count = p1 * q1;
            let grid_cols = b + 1;
            let grid_len = (a + 1) * grid_cols;
            let mut ad_flat = vec![0.0_f64; grid_len * active_count];
            let mut wd_flat = vec![0.0_f64; grid_len];

            for k in 0..=a {
                let du_row = &ders_u[k * p1..(k + 1) * p1];
                for l in 0..=b {
                    let dv_row = &ders_v[l * q1..(l + 1) * q1];
                    let cell = k * grid_cols + l;
                    let dst = &mut ad_flat[cell * active_count..(cell + 1) * active_count];
                    let mut w_kl = 0.0_f64;
                    for r in 0..p1 {
                        let row_base = (first_u + r) * nv + first_v;
                        let du_r = du_row[r];
                        for s in 0..q1 {
                            let val = du_r * dv_row[s] * scale_w(weights[row_base + s], w_div);
                            dst[r * q1 + s] = val;
                            w_kl += val;
                        }
                    }
                    wd_flat[cell] = w_kl;
                }
            }

            if !wd_flat[0].is_finite() || wd_flat[0] <= 0.0 {
                return Err(NurbsError::ZeroRationalDenominator { u: constraint.u });
            }

            let mut r_ders = vec![0.0_f64; grid_len * active_count];
            rat_deriv_quotient_2d(
                &ad_flat,
                &wd_flat,
                active_count,
                a,
                b,
                constraint.u,
                &mut r_ders,
            )?;

            let target_cell = (a * grid_cols + b) * active_count;
            r_ders[target_cell..target_cell + active_count].to_vec()
        }
    };

    let cur_ders = surface.eval_ders(constraint.u, constraint.v, total_order)?;
    let rows = total_order + 1;
    let cur_off = (a * rows + b) * dim;
    for d in 0..dim {
        rhs_out[d] = constraint.target[d] - cur_ders[cur_off + d];
    }
    Ok((first_u * nv + first_v, row))
}

pub fn constrained_modify_surface(
    surface: &NurbsSurface,
    constraints: &[SurfaceConstraint],
) -> Result<NurbsSurface, NurbsError> {
    if constraints.is_empty() {
        return Ok(surface.clone());
    }

    let p = surface.degree_u();
    let q = surface.degree_v();
    let nu = surface.num_ctrlpts_u();
    let nv = surface.num_ctrlpts_v();
    let dim = surface.dim();
    let n_total = nu * nv;
    let m = constraints.len();
    if m > n_total {
        return Err(NurbsError::SingularSystem { rcond: 0.0 });
    }

    let mut delta_s = vec![0.0_f64; m * dim];
    let rows = constraints
        .iter()
        .zip(delta_s.chunks_exact_mut(dim))
        .map(|(constraint, rhs)| surface_constraint_row(surface, constraint, rhs))
        .collect::<Result<Vec<_>, _>>()?;

    let local_index = |i: usize| (i / (q + 1)) * nv + i % (q + 1);
    let active: BTreeSet<_> = rows
        .iter()
        .flat_map(|(start, row)| {
            row.iter()
                .enumerate()
                .filter(|(_, value)| **value != 0.0)
                .map(move |(i, _)| start + local_index(i))
        })
        .collect();
    let active: Vec<_> = active.into_iter().collect();
    let n_active = active.len();
    if m > n_active {
        return Err(NurbsError::SingularSystem { rcond: 0.0 });
    }

    // A zero column places no restriction on the corresponding displacement,
    // so its unique minimum-norm value is zero.
    let mut a_mat = vec![0.0; m * n_active];
    for ((start, local), row) in rows.into_iter().zip(a_mat.chunks_exact_mut(n_active)) {
        for (i, value) in local
            .into_iter()
            .enumerate()
            .filter(|(_, value)| *value != 0.0)
        {
            let col = active
                .binary_search(&(start + local_index(i)))
                .expect("active constraint column");
            row[col] = value;
        }
    }

    let displacement =
        solve_dense_minimum_norm(&mut a_mat, n_active, &mut delta_s, dim, LinalgPar::Seq)?;
    let mut new_ctrlpts = surface.ctrlpts().to_vec();
    for (site, delta) in active.into_iter().zip(displacement.chunks_exact(dim)) {
        for (point, delta) in new_ctrlpts[site * dim..][..dim].iter_mut().zip(delta) {
            *point += delta;
        }
    }

    NurbsSurface::new(
        p,
        q,
        nu,
        nv,
        dim,
        new_ctrlpts,
        surface.knots_u().to_vec(),
        surface.knots_v().to_vec(),
        surface.weights().map(|w| w.to_vec()),
    )
}
