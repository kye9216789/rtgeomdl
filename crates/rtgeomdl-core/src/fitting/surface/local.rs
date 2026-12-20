use crate::error::NurbsError;
use crate::fitting::local::{estimate_tangents, TangentMethod};
use crate::param::{dist, parameterize_grid, safe_midpoint, ParamMethod};
use crate::surface::NurbsSurface;

#[inline]
fn grid_pt(grid: &[f64], nv: usize, dim: usize, k: usize, l: usize) -> &[f64] {
    let off = (k * nv + l) * dim;
    &grid[off..off + dim]
}

#[inline]
fn build_double_interior_knots(params: &[f64]) -> Vec<f64> {
    let n = params.len();
    let mut knots = Vec::with_capacity(2 * n + 4);
    knots.extend(std::iter::repeat_n(params[0], 4));
    for &u in &params[1..n - 1] {
        knots.push(u);
        knots.push(u);
    }
    knots.extend(std::iter::repeat_n(params[n - 1], 4));
    knots
}

#[inline]
fn knot_offset(params: &[f64], idx: usize, side: usize) -> f64 {
    let last = params.len() - 1;
    match (idx, side) {
        (0, 0) => 0.0,
        (0, 1) => (params[1] - params[0]) / 3.0,
        (k, 0) if k == last => -(params[last] - params[last - 1]) / 3.0,
        (k, 1) if k == last => 0.0,
        (k, 0) => -(params[k] - params[k - 1]) / 3.0,
        (k, _) => (params[k + 1] - params[k]) / 3.0,
    }
}

fn estimate_tangents_with_duplicates(pts: &[f64], dim: usize, method: TangentMethod) -> Vec<f64> {
    let n = pts.len() / dim;
    if let Ok(tans) = estimate_tangents(pts, dim, method) {
        return tans;
    }
    let mut unique_pts = Vec::with_capacity(pts.len());
    let mut orig_to_unique = Vec::with_capacity(n);
    for k in 0..n {
        let cur = &pts[k * dim..(k + 1) * dim];
        let is_dup = if unique_pts.is_empty() {
            false
        } else {
            let prev = &unique_pts[unique_pts.len() - dim..];
            dist(cur, prev) == 0.0
        };
        if !is_dup {
            unique_pts.extend_from_slice(cur);
        }
        orig_to_unique.push(unique_pts.len() / dim - 1);
    }
    let mut out = vec![0.0_f64; pts.len()];
    if unique_pts.len() / dim < 2 {
        return out;
    }
    if let Ok(tans) = estimate_tangents(&unique_pts, dim, method) {
        for (k, &u_idx) in orig_to_unique.iter().enumerate() {
            out[k * dim..(k + 1) * dim].copy_from_slice(&tans[u_idx * dim..(u_idx + 1) * dim]);
        }
    }
    out
}

fn compute_unit_tangents_u(
    grid: &[f64],
    nu: usize,
    nv: usize,
    dim: usize,
    method: TangentMethod,
) -> Vec<f64> {
    let mut t_u = vec![0.0_f64; nu * nv * dim];
    let mut col = vec![0.0_f64; nu * dim];
    for l in 0..nv {
        for k in 0..nu {
            col[k * dim..(k + 1) * dim].copy_from_slice(grid_pt(grid, nv, dim, k, l));
        }
        let tans = estimate_tangents_with_duplicates(&col, dim, method);
        for k in 0..nu {
            let dst = (k * nv + l) * dim;
            t_u[dst..dst + dim].copy_from_slice(&tans[k * dim..(k + 1) * dim]);
        }
    }
    t_u
}

fn compute_unit_tangents_v(
    grid: &[f64],
    nu: usize,
    nv: usize,
    dim: usize,
    method: TangentMethod,
) -> Vec<f64> {
    let mut t_v = vec![0.0_f64; nu * nv * dim];
    let row_stride = nv * dim;
    for k in 0..nu {
        let row = &grid[k * row_stride..(k + 1) * row_stride];
        let tans = estimate_tangents_with_duplicates(row, dim, method);
        t_v[k * row_stride..(k + 1) * row_stride].copy_from_slice(&tans);
    }
    t_v
}

fn compute_derivs_u(
    grid: &[f64],
    t_u: &[f64],
    u_bar: &[f64],
    nu: usize,
    nv: usize,
    dim: usize,
) -> Vec<f64> {
    let mut d_u = vec![0.0_f64; nu * nv * dim];
    for k in 0..nu {
        for l in 0..nv {
            let mag = if k == 0 {
                let chord = dist(grid_pt(grid, nv, dim, 1, l), grid_pt(grid, nv, dim, 0, l));
                chord / (u_bar[1] - u_bar[0])
            } else if k + 1 == nu {
                let chord = dist(
                    grid_pt(grid, nv, dim, k, l),
                    grid_pt(grid, nv, dim, k - 1, l),
                );
                chord / (u_bar[k] - u_bar[k - 1])
            } else {
                let du_l = u_bar[k] - u_bar[k - 1];
                let du_r = u_bar[k + 1] - u_bar[k];
                let s_left = dist(
                    grid_pt(grid, nv, dim, k, l),
                    grid_pt(grid, nv, dim, k - 1, l),
                ) / du_l;
                let s_right = dist(
                    grid_pt(grid, nv, dim, k + 1, l),
                    grid_pt(grid, nv, dim, k, l),
                ) / du_r;
                let sum_du = du_l + du_r;
                (du_r / sum_du) * s_left + (du_l / sum_du) * s_right
            };
            let off = (k * nv + l) * dim;
            for d in 0..dim {
                d_u[off + d] = mag * t_u[off + d];
            }
        }
    }
    d_u
}

fn compute_derivs_v(
    grid: &[f64],
    t_v: &[f64],
    v_bar: &[f64],
    nu: usize,
    nv: usize,
    dim: usize,
) -> Vec<f64> {
    let mut d_v = vec![0.0_f64; nu * nv * dim];
    for k in 0..nu {
        for l in 0..nv {
            let mag = if l == 0 {
                let chord = dist(grid_pt(grid, nv, dim, k, 1), grid_pt(grid, nv, dim, k, 0));
                chord / (v_bar[1] - v_bar[0])
            } else if l + 1 == nv {
                let chord = dist(
                    grid_pt(grid, nv, dim, k, l),
                    grid_pt(grid, nv, dim, k, l - 1),
                );
                chord / (v_bar[l] - v_bar[l - 1])
            } else {
                let dv_l = v_bar[l] - v_bar[l - 1];
                let dv_r = v_bar[l + 1] - v_bar[l];
                let s_left = dist(
                    grid_pt(grid, nv, dim, k, l),
                    grid_pt(grid, nv, dim, k, l - 1),
                ) / dv_l;
                let s_right = dist(
                    grid_pt(grid, nv, dim, k, l + 1),
                    grid_pt(grid, nv, dim, k, l),
                ) / dv_r;
                let sum_dv = dv_l + dv_r;
                (dv_r / sum_dv) * s_left + (dv_l / sum_dv) * s_right
            };
            let off = (k * nv + l) * dim;
            for d in 0..dim {
                d_v[off + d] = mag * t_v[off + d];
            }
        }
    }
    d_v
}

fn compute_twists(
    d_u: &[f64],
    d_v: &[f64],
    u_bar: &[f64],
    v_bar: &[f64],
    nu: usize,
    nv: usize,
    dim: usize,
) -> Vec<f64> {
    let mut d_uv = vec![0.0_f64; nu * nv * dim];
    for k in 0..nu {
        for l in 0..nv {
            let off = (k * nv + l) * dim;
            for d in 0..dim {
                let du_dv = if l == 0 {
                    (d_u[(k * nv + 1) * dim + d] - d_u[off + d]) / (v_bar[1] - v_bar[0])
                } else if l + 1 == nv {
                    (d_u[off + d] - d_u[(k * nv + (l - 1)) * dim + d]) / (v_bar[l] - v_bar[l - 1])
                } else {
                    let dv_l = v_bar[l] - v_bar[l - 1];
                    let dv_r = v_bar[l + 1] - v_bar[l];
                    let diff_l = (d_u[off + d] - d_u[(k * nv + (l - 1)) * dim + d]) / dv_l;
                    let diff_r = (d_u[(k * nv + (l + 1)) * dim + d] - d_u[off + d]) / dv_r;
                    let sum_dv = dv_l + dv_r;
                    (dv_r / sum_dv) * diff_l + (dv_l / sum_dv) * diff_r
                };

                let dv_du = if k == 0 {
                    (d_v[(nv + l) * dim + d] - d_v[off + d]) / (u_bar[1] - u_bar[0])
                } else if k + 1 == nu {
                    (d_v[off + d] - d_v[((k - 1) * nv + l) * dim + d]) / (u_bar[k] - u_bar[k - 1])
                } else {
                    let du_l = u_bar[k] - u_bar[k - 1];
                    let du_r = u_bar[k + 1] - u_bar[k];
                    let diff_l = (d_v[off + d] - d_v[((k - 1) * nv + l) * dim + d]) / du_l;
                    let diff_r = (d_v[((k + 1) * nv + l) * dim + d] - d_v[off + d]) / du_r;
                    let sum_du = du_l + du_r;
                    (du_r / sum_du) * diff_l + (du_l / sum_du) * diff_r
                };

                d_uv[off + d] = safe_midpoint(du_dv, dv_du);
            }
        }
    }
    d_uv
}

pub fn local_interpolate_surface(
    grid: &[f64],
    nu: usize,
    nv: usize,
    dim: usize,
    tangent_method: TangentMethod,
) -> Result<NurbsSurface, NurbsError> {
    let (u_bar, v_bar) = parameterize_grid(grid, nu, nv, dim, ParamMethod::ChordLength)?;

    let t_u = compute_unit_tangents_u(grid, nu, nv, dim, tangent_method);
    let t_v = compute_unit_tangents_v(grid, nu, nv, dim, tangent_method);
    let d_u = compute_derivs_u(grid, &t_u, &u_bar, nu, nv, dim);
    let d_v = compute_derivs_v(grid, &t_v, &v_bar, nu, nv, dim);
    let d_uv = compute_twists(&d_u, &d_v, &u_bar, &v_bar, nu, nv, dim);

    let knots_u = build_double_interior_knots(&u_bar);
    let knots_v = build_double_interior_knots(&v_bar);

    let num_ctrlpts_u = 2 * nu;
    let num_ctrlpts_v = 2 * nv;
    let mut ctrlpts = vec![0.0_f64; num_ctrlpts_u * num_ctrlpts_v * dim];

    for k in 0..nu {
        for l in 0..nv {
            let src = (k * nv + l) * dim;
            for a in 0..2 {
                let du_off = knot_offset(&u_bar, k, a);
                let row = 2 * k + a;
                for b in 0..2 {
                    let dv_off = knot_offset(&v_bar, l, b);
                    let col = 2 * l + b;
                    let dst = (row * num_ctrlpts_v + col) * dim;
                    let uv_off = du_off * dv_off;
                    for d in 0..dim {
                        ctrlpts[dst + d] = grid[src + d]
                            + du_off * d_u[src + d]
                            + dv_off * d_v[src + d]
                            + uv_off * d_uv[src + d];
                    }
                }
            }
        }
    }

    NurbsSurface::new(
        3,
        3,
        num_ctrlpts_u,
        num_ctrlpts_v,
        dim,
        ctrlpts,
        knots_u,
        knots_v,
        None,
    )
}
