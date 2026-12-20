use super::make_surfaces_compatible;
use super::primitives::{make_bilinear_surface, make_ruled_surface};
use super::sweep::loft_curves;
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::fitting::surface::interpolate_surface_with_params;
use crate::knot::average_knots;
use crate::param::{dist, norm, safe_midpoint, validate_params_strict};
use crate::surface::NurbsSurface;

#[derive(Debug, Clone, PartialEq)]
pub struct CoonsSurfaceResult {
    pub surface: NurbsSurface,
    pub max_corner_twist_mismatch: f64,
}

fn twist_mismatch_norm(c1_d: &[f64], c0_d: &[f64], d1_d: &[f64], d0_d: &[f64]) -> f64 {
    let diffs: Vec<f64> = (0..c1_d.len())
        .map(|d| (c1_d[d] - c0_d[d]) - (d1_d[d] - d0_d[d]))
        .collect();
    norm(&diffs)
}

pub fn make_coons_surface(
    c0: &NurbsCurve,
    c1: &NurbsCurve,
    d0: &NurbsCurve,
    d1: &NurbsCurve,
    corner_tol: f64,
) -> Result<CoonsSurfaceResult, NurbsError> {
    if !corner_tol.is_finite() || corner_tol < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "corner_tol must be finite and non-negative",
        });
    }
    if c0.is_rational() || c1.is_rational() || d0.is_rational() || d1.is_rational() {
        return Err(NurbsError::UnsupportedRational {
            operation: "make_coons_surface",
        });
    }
    let dim = c0.dim();
    if c1.dim() != dim {
        return Err(NurbsError::InvalidDimension { dim: c1.dim() });
    }
    if d0.dim() != dim {
        return Err(NurbsError::InvalidDimension { dim: d0.dim() });
    }
    if d1.dim() != dim {
        return Err(NurbsError::InvalidDimension { dim: d1.dim() });
    }

    let c0_n = c0.clamp()?.reparameterize_linear(0.0, 1.0)?;
    let c1_n = c1.clamp()?.reparameterize_linear(0.0, 1.0)?;
    let d0_n = d0.clamp()?.reparameterize_linear(0.0, 1.0)?;
    let d1_n = d1.clamp()?.reparameterize_linear(0.0, 1.0)?;

    let c0_0 = c0_n.eval(0.0)?;
    let c0_1 = c0_n.eval(1.0)?;
    let c1_0 = c1_n.eval(0.0)?;
    let c1_1 = c1_n.eval(1.0)?;
    let d0_0 = d0_n.eval(0.0)?;
    let d0_1 = d0_n.eval(1.0)?;
    let d1_0 = d1_n.eval(0.0)?;
    let d1_1 = d1_n.eval(1.0)?;

    let corners = [
        (&c0_0, &d0_0),
        (&c0_1, &d1_0),
        (&c1_0, &d0_1),
        (&c1_1, &d1_1),
    ];
    for &(a, b) in &corners {
        if dist(a, b) > corner_tol {
            return Err(NurbsError::InvalidParameters {
                reason: "Coons boundary curves do not meet within corner_tol",
            });
        }
    }

    let avg = |a: &[f64], b: &[f64]| -> Vec<f64> {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| safe_midpoint(x, y))
            .collect()
    };
    let s00 = avg(&c0_0, &d0_0);
    let s10 = avg(&c0_1, &d1_0);
    let s01 = avg(&c1_0, &d0_1);
    let s11 = avg(&c1_1, &d1_1);

    let r1 = make_ruled_surface(&c0_n, &c1_n)?;
    let r2 = make_ruled_surface(&d0_n, &d1_n)?.swap_uv()?;
    let t = make_bilinear_surface(&s00, &s10, &s01, &s11)?;

    let compat = make_surfaces_compatible(&[r1, r2, t], 1e-12)?;
    let p_r1 = compat[0].ctrlpts();
    let p_r2 = compat[1].ctrlpts();
    let p_t = compat[2].ctrlpts();
    let ctrlpts: Vec<f64> = p_r1
        .iter()
        .zip(p_r2.iter())
        .zip(p_t.iter())
        .map(|((&a, &b), &c)| a + b - c)
        .collect();

    let surface = NurbsSurface::new(
        compat[0].degree_u(),
        compat[0].degree_v(),
        compat[0].num_ctrlpts_u(),
        compat[0].num_ctrlpts_v(),
        dim,
        ctrlpts,
        compat[0].knots_u().to_vec(),
        compat[0].knots_v().to_vec(),
        None,
    )?;

    let c0_d0 = &c0_n.eval_ders(0.0, 1)?[dim..2 * dim];
    let c0_d1 = &c0_n.eval_ders(1.0, 1)?[dim..2 * dim];
    let c1_d0 = &c1_n.eval_ders(0.0, 1)?[dim..2 * dim];
    let c1_d1 = &c1_n.eval_ders(1.0, 1)?[dim..2 * dim];
    let d0_d0 = &d0_n.eval_ders(0.0, 1)?[dim..2 * dim];
    let d0_d1 = &d0_n.eval_ders(1.0, 1)?[dim..2 * dim];
    let d1_d0 = &d1_n.eval_ders(0.0, 1)?[dim..2 * dim];
    let d1_d1 = &d1_n.eval_ders(1.0, 1)?[dim..2 * dim];

    let max_corner_twist_mismatch = [
        twist_mismatch_norm(c1_d0, c0_d0, d1_d0, d0_d0),
        twist_mismatch_norm(c1_d1, c0_d1, d1_d0, d0_d0),
        twist_mismatch_norm(c1_d0, c0_d0, d1_d1, d0_d1),
        twist_mismatch_norm(c1_d1, c0_d1, d1_d1, d0_d1),
    ]
    .into_iter()
    .fold(0.0_f64, f64::max);

    Ok(CoonsSurfaceResult {
        surface,
        max_corner_twist_mismatch,
    })
}

pub fn make_gordon_surface(
    u_curves: &[NurbsCurve],
    v_curves: &[NurbsCurve],
    u_params: &[f64],
    v_params: &[f64],
    tol: f64,
) -> Result<NurbsSurface, NurbsError> {
    if u_curves.len() < 2 || v_curves.len() < 2 {
        return Err(NurbsError::DegenerateData {
            reason: "Gordon surface requires at least two u-curves and two v-curves",
        });
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "Gordon intersection tolerance must be finite and non-negative",
        });
    }
    validate_params_strict(u_params, v_curves.len())?;
    validate_params_strict(v_params, u_curves.len())?;

    let dim = u_curves[0].dim();
    for crv in u_curves.iter().chain(v_curves.iter()) {
        if crv.dim() != dim {
            return Err(NurbsError::InvalidDimension { dim: crv.dim() });
        }
        if crv.is_rational() {
            return Err(NurbsError::UnsupportedRational {
                operation: "make_gordon_surface",
            });
        }
    }

    let u_min = u_params[0];
    let u_max = u_params[u_params.len() - 1];
    let v_min = v_params[0];
    let v_max = v_params[v_params.len() - 1];

    let mut u_norm = Vec::with_capacity(u_curves.len());
    for crv in u_curves {
        u_norm.push(crv.clamp()?.reparameterize_linear(u_min, u_max)?);
    }
    let mut v_norm = Vec::with_capacity(v_curves.len());
    for crv in v_curves {
        v_norm.push(crv.clamp()?.reparameterize_linear(v_min, v_max)?);
    }

    let nu_net = u_params.len();
    let nv_net = v_params.len();
    let mut q_grid = vec![0.0_f64; nu_net * nv_net * dim];
    for (l, &ul) in u_params.iter().enumerate() {
        for (k, &vk) in v_params.iter().enumerate() {
            let pc = u_norm[k].eval(ul)?;
            let pd = v_norm[l].eval(vk)?;
            if dist(&pc, &pd) > tol {
                return Err(NurbsError::DegenerateData {
                    reason: "Gordon curve network intersection mismatch exceeds tolerance",
                });
            }
            let base = (l * nv_net + k) * dim;
            for d in 0..dim {
                q_grid[base + d] = safe_midpoint(pc[d], pd[d]);
            }
        }
    }

    let p_int = 3.min(nu_net - 1);
    let q_int = 3.min(nv_net - 1);

    let l1 = loft_curves(&u_norm, q_int, Some(v_params))?;
    let l2 = loft_curves(&v_norm, p_int, Some(u_params))?.swap_uv()?;
    let knots_u_int = average_knots(p_int, u_params)?;
    let knots_v_int = average_knots(q_int, v_params)?;
    let t = interpolate_surface_with_params(
        &q_grid,
        nu_net,
        nv_net,
        dim,
        p_int,
        q_int,
        u_params,
        v_params,
        &knots_u_int,
        &knots_v_int,
    )?;

    let compat = make_surfaces_compatible(&[l1, l2, t], 1e-12)?;
    let p_l1 = compat[0].ctrlpts();
    let p_l2 = compat[1].ctrlpts();
    let p_t = compat[2].ctrlpts();
    let ctrlpts: Vec<f64> = p_l1
        .iter()
        .zip(p_l2.iter())
        .zip(p_t.iter())
        .map(|((&a, &b), &c)| a + b - c)
        .collect();

    let combined = NurbsSurface::new(
        compat[0].degree_u(),
        compat[0].degree_v(),
        compat[0].num_ctrlpts_u(),
        compat[0].num_ctrlpts_v(),
        dim,
        ctrlpts,
        compat[0].knots_u().to_vec(),
        compat[0].knots_v().to_vec(),
        None,
    )?;
    combined
        .reparameterize_linear_u(u_min, u_max)?
        .reparameterize_linear_v(v_min, v_max)
}
