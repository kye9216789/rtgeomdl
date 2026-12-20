use crate::basis::{find_span_mult, one_basis_fun};
use crate::curve::NurbsCurve;
use crate::curve_ops::{removal_bound, removal_commit, removal_try, ChunkMetric};
use crate::error::NurbsError;
use crate::knot::unique_knots_and_mults;
use crate::param::safe_midpoint;

#[inline]
fn safe_knot_ratio(num_a: f64, num_b: f64, den_a: f64, den_b: f64) -> f64 {
    let num = num_a - num_b;
    let den = den_a - den_b;
    if num.is_finite() && den.is_finite() {
        if den == 0.0 {
            0.0
        } else {
            num / den
        }
    } else {
        let hn = 0.5 * num_a - 0.5 * num_b;
        let hd = 0.5 * den_a - 0.5 * den_b;
        if hd == 0.0 {
            0.0
        } else {
            hn / hd
        }
    }
}

fn bbox_center_and_extent(ctrlpts: &[f64], dim: usize) -> (Vec<f64>, f64) {
    let mut min = vec![f64::INFINITY; dim];
    let mut max = vec![f64::NEG_INFINITY; dim];
    for pt in ctrlpts.chunks_exact(dim) {
        for d in 0..dim {
            if pt[d] < min[d] {
                min[d] = pt[d];
            }
            if pt[d] > max[d] {
                max[d] = pt[d];
            }
        }
    }
    let mut center = vec![0.0_f64; dim];
    let mut extent = 0.0_f64;
    for d in 0..dim {
        center[d] = safe_midpoint(min[d], max[d]);
        let diff = max[d] - min[d];
        let span = if diff.is_finite() {
            diff
        } else {
            2.0 * (0.5 * max[d] - 0.5 * min[d])
        };
        if span > extent {
            extent = span;
        }
    }
    (center, extent)
}

fn center_ctrlpts(ctrlpts: &[f64], center: &[f64], dim: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(ctrlpts.len());
    for pt in ctrlpts.chunks_exact(dim) {
        for d in 0..dim {
            out.push(pt[d] - center[d]);
        }
    }
    out
}

pub fn knot_removal_error_bound(curve: &NurbsCurve, knot_index: usize) -> Result<f64, NurbsError> {
    if curve.is_rational() {
        return Err(NurbsError::UnsupportedRational {
            operation: "knot_removal_error_bound",
        });
    }
    let knots = curve.knots();
    if knot_index >= knots.len() {
        return Err(NurbsError::InvalidSpan {
            span: knot_index,
            degree: curve.degree(),
            knots_len: knots.len(),
        });
    }
    let (u_min, u_max) = curve.domain();
    let u = knots[knot_index];
    if u <= u_min || u >= u_max {
        return Err(NurbsError::InvalidRange {
            reason: "knot_index must refer to a strictly interior knot",
        });
    }

    let p = curve.degree();
    let dim = curve.dim();
    let n = curve.num_ctrlpts() - 1;
    let (r, s) = find_span_mult(n, p, u, knots)?;
    let (center, _) = bbox_center_and_extent(curve.ctrlpts(), dim);
    let centered = center_ctrlpts(curve.ctrlpts(), &center, dim);
    let metric = ChunkMetric::from_curve(curve);
    let raw_bound = removal_bound(&centered, dim, knots, p, r, s, metric)?;
    if (p + s) % 2 == 0 {
        Ok(raw_bound)
    } else {
        let fout = (2 * r - s - p) / 2;
        let alpha = safe_knot_ratio(u, knots[fout], knots[fout + p + 1], knots[fout]);
        Ok(alpha * raw_bound)
    }
}

pub fn remove_knots_bounded(
    curve: &NurbsCurve,
    params: &[f64],
    max_error: f64,
) -> Result<(NurbsCurve, Vec<f64>), NurbsError> {
    remove_knots_bounded_with_errors(curve, params, max_error, None)
}

pub fn remove_knots_bounded_with_errors(
    curve: &NurbsCurve,
    params: &[f64],
    max_error: f64,
    initial_errors: Option<&[f64]>,
) -> Result<(NurbsCurve, Vec<f64>), NurbsError> {
    if curve.is_rational() {
        return Err(NurbsError::UnsupportedRational {
            operation: "remove_knots_bounded",
        });
    }
    if !max_error.is_finite() || max_error < 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "max_error must be finite and non-negative",
        });
    }
    let (u_min, u_max) = curve.domain();
    for (idx, &u) in params.iter().enumerate() {
        if !u.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "params",
                index: idx,
                value: u,
            });
        }
        if u < u_min || u > u_max {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
    }

    let mut errors = match initial_errors {
        Some(init) => {
            if init.len() != params.len() {
                return Err(NurbsError::OutputBufferMismatch {
                    expected: params.len(),
                    actual: init.len(),
                });
            }
            for (idx, &e) in init.iter().enumerate() {
                if !e.is_finite() {
                    return Err(NurbsError::NonFiniteValue {
                        context: "initial_errors",
                        index: idx,
                        value: e,
                    });
                }
                if e < 0.0 {
                    return Err(NurbsError::InvalidRange {
                        reason: "initial_errors must be non-negative",
                    });
                }
            }
            init.to_vec()
        }
        None => vec![0.0_f64; params.len()],
    };

    let p = curve.degree();
    let dim = curve.dim();
    let (center, bbox_extent) = bbox_center_and_extent(curve.ctrlpts(), dim);
    let centered_pts = center_ctrlpts(curve.ctrlpts(), &center, dim);
    let mut cur_curve = NurbsCurve::new(p, dim, centered_pts, curve.knots().to_vec(), None)?;
    let effective_tol = if max_error == 0.0 {
        1e-13_f64 * bbox_extent
    } else {
        max_error
    };

    loop {
        let knots = cur_curve.knots().to_vec();
        let (cur_u_min, cur_u_max) = cur_curve.domain();
        let unique = unique_knots_and_mults(&knots)?;
        if unique.len() <= 2 {
            break;
        }
        let n = cur_curve.num_ctrlpts() - 1;
        let metric = ChunkMetric::from_curve(&cur_curve);

        let mut candidates: Vec<(f64, usize, usize, f64)> = Vec::new();
        for &(u_int, _mult) in &unique {
            if u_int <= cur_u_min || u_int >= cur_u_max {
                continue;
            }
            let (r, s) = find_span_mult(n, p, u_int, &knots)?;
            let raw = removal_bound(cur_curve.ctrlpts(), dim, &knots, p, r, s, metric)?;
            if !raw.is_finite() {
                continue;
            }
            let fout = (2 * r - s - p) / 2;
            let coeff = if (p + s) % 2 == 0 {
                raw
            } else {
                let alpha = safe_knot_ratio(u_int, knots[fout], knots[fout + p + 1], knots[fout]);
                alpha * raw
            };
            candidates.push((coeff, r, s, u_int));
        }

        if candidates.is_empty() {
            break;
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut removed_any = false;
        for (coeff, r, s, _u_int) in candidates {
            let fout = (2 * r - s - p) / 2;
            let support_a = knots[fout];
            let support_b = knots[fout + p + 1];

            let mut feasible = true;
            let mut updates: Vec<(usize, f64)> = Vec::new();
            for (k, &uk) in params.iter().enumerate() {
                if uk >= support_a && uk <= support_b {
                    let nv = one_basis_fun(p, &knots, fout, uk)?;
                    if nv > 0.0 {
                        let next_err = errors[k] + coeff * nv;
                        if next_err > effective_tol {
                            feasible = false;
                            break;
                        }
                        updates.push((k, next_err));
                    }
                }
            }
            if !feasible && !params.is_empty() {
                continue;
            }
            if params.is_empty() && coeff > effective_tol {
                break;
            }

            let plan = removal_try(
                cur_curve.ctrlpts(),
                dim,
                &knots,
                p,
                r,
                s,
                1,
                f64::INFINITY,
                metric,
            )?;
            if plan.removals == 1 {
                let (next_pts, next_knots) = removal_commit(plan, dim, p);
                cur_curve = NurbsCurve::new(p, dim, next_pts, next_knots, None)?;
                for (k, err_val) in updates {
                    errors[k] = err_val;
                }
                removed_any = true;
                break;
            }
        }

        if !removed_any {
            break;
        }
    }

    let mut final_pts = cur_curve.ctrlpts().to_vec();
    for pt in final_pts.chunks_exact_mut(dim) {
        for (val, &c) in pt.iter_mut().zip(center.iter()) {
            *val += c;
        }
    }
    let out_curve = NurbsCurve::new(p, dim, final_pts, cur_curve.knots().to_vec(), None)?;
    Ok((out_curve, errors))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::knot::generate_uniform;

    #[test]
    fn test_a9_8_exact_deviation_both_parities_and_a9_9_compression() {
        let base = NurbsCurve::from_points(
            3,
            &[
                [0.0, 0.0],
                [1.0, 2.2],
                [2.3, -0.5],
                [3.7, 2.4],
                [5.1, 0.3],
                [6.4, 1.9],
            ],
            generate_uniform(3, 6).unwrap(),
            None,
        )
        .unwrap();

        let ins1 = base.insert_knot(0.5, 1).unwrap();
        let idx1 = ins1.knots().iter().position(|&k| k == 0.5).unwrap();
        assert!(knot_removal_error_bound(&ins1, idx1).unwrap() < 1e-12);

        for (mult, delta) in [(1usize, 0.04_f64), (2usize, 0.04_f64)] {
            let ins = base.insert_knot(0.5, mult).unwrap();
            let mut pts = ins.ctrlpts().to_vec();
            pts[3 * 2 + 1] += delta;
            let pert = NurbsCurve::new(3, 2, pts, ins.knots().to_vec(), None).unwrap();
            let idx = pert.knots().iter().position(|&k| k == 0.5).unwrap();
            let bnd = knot_removal_error_bound(&pert, idx).unwrap();
            assert!(bnd > 1e-4);

            let (rem, cnt) = pert.remove_knot(0.5, 1, 1e6).unwrap();
            assert_eq!(cnt, 1);

            let (r, s) = find_span_mult(pert.num_ctrlpts() - 1, 3, 0.5, pert.knots()).unwrap();
            let fout = (2 * r - s - 3) / 2;
            let mut max_actual = 0.0_f64;
            for k in 0..=200 {
                let u = k as f64 / 200.0;
                let pa = pert.eval(u).unwrap();
                let pb = rem.eval(u).unwrap();
                let actual = ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2)).sqrt();
                let nv = one_basis_fun(3, pert.knots(), fout, u).unwrap();
                assert!(
                    (actual - bnd * nv).abs() < 1e-12,
                    "mult={mult}, u={u}: actual={actual}, pred={}",
                    bnd * nv
                );
                if actual > max_actual {
                    max_actual = actual;
                }
            }
            assert!(max_actual <= bnd + 1e-12);
        }

        let refined = base
            .refine_knots(&[0.12, 0.25, 0.37, 0.5, 0.62, 0.75, 0.88])
            .unwrap();
        let params: Vec<f64> = (0..=40).map(|i| i as f64 / 40.0).collect();
        let (compressed_exact, errs_exact) = remove_knots_bounded(&refined, &params, 0.0).unwrap();
        assert_eq!(compressed_exact.num_ctrlpts(), base.num_ctrlpts());
        for &e in &errs_exact {
            assert!(e < 1e-11);
        }

        let (compressed_loose, errs_loose) = remove_knots_bounded(&refined, &params, 1e6).unwrap();
        assert_eq!(compressed_loose.num_ctrlpts(), 4);
        for (k, &u) in params.iter().enumerate() {
            let pa = refined.eval(u).unwrap();
            let pb = compressed_loose.eval(u).unwrap();
            let actual = ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2)).sqrt();
            assert!(actual <= errs_loose[k] + 1e-10);
        }

        let rat = NurbsCurve::from_points(
            2,
            &[[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [-1.0, 1.0]],
            vec![0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0],
            Some(vec![1.0, 0.8, 1.0, 1.0]),
        )
        .unwrap();
        assert!(matches!(
            knot_removal_error_bound(&rat, 3),
            Err(NurbsError::UnsupportedRational { .. })
        ));
        assert!(matches!(
            remove_knots_bounded(&rat, &[0.0, 0.5, 1.0], 1e-3),
            Err(NurbsError::UnsupportedRational { .. })
        ));
    }
}
