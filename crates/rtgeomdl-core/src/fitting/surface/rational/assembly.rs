//! Fixed-parameter residuals for validated 3D input. Fairness integrates
//! ordinary derivatives on open knot cells, with no jump penalty at creases.
use crate::{basis, homog, quad, NurbsError, NurbsSurface};
use std::collections::BTreeMap;

pub(super) struct System {
    pub(super) cost: f64,
    pub(super) gradient: Vec<f64>,
    pub(super) lower: Vec<(usize, usize, f64)>,
}

struct Axis {
    first: usize,
    ders: Vec<f64>,
}

fn observation(t: f64, p: usize, knots: &[f64]) -> Result<Axis, NurbsError> {
    let span = basis::find_span(knots.len() - p - 2, p, t, knots)?;
    Ok(Axis {
        first: span - p,
        ders: basis::basis_funs(span, t, p, knots)?,
    })
}

// Shift each active knot stencil before scaling. Thus even a cell near
// a huge origin retains its interior Gauss nodes, and no native derivative
// (potentially proportional to 1/domain_length^2) is ever formed.
struct Span {
    first: usize,
    degree: usize,
    knots: Vec<f64>,
}

fn spans(p: usize, knots: &[f64]) -> Vec<Span> {
    let end = knots.len() - p - 1;
    let scale = if (knots[end] - knots[p]).is_finite() {
        1.
    } else {
        0.5
    };
    let length = scale * knots[end] - scale * knots[p];
    (p..end)
        .filter(|&i| knots[i] < knots[i + 1])
        .map(|i| {
            let local = knots[i - p..=i + p + 1]
                .iter()
                .map(|&t| {
                    let delta = t - knots[i];
                    if delta.is_finite() {
                        (delta * scale) / length
                    } else {
                        (scale * t - scale * knots[i]) / length
                    }
                })
                .collect();
            Span {
                first: i - p,
                degree: p,
                knots: local,
            }
        })
        .collect()
}

impl Span {
    // W is a positive combination of the univariate denominator curves
    // (one per active control on the other axis). Check each curve so a
    // layer at a corner cannot hide behind a transverse average.
    fn variation(
        &self,
        lo: f64,
        hi: f64,
        weights: &[f64],
        stride: usize,
        count: usize,
    ) -> Result<f64, NurbsError> {
        let p = self.degree;
        let mut bounds = vec![(f64::INFINITY, 0_f64); count];
        // Linear extrema occur at endpoints. For higher degrees oversample
        // at Chebyshev extrema to also detect dips between equal endpoints.
        let steps = if p == 1 { 1 } else { 2 * p };
        for k in 0..=steps {
            let fraction = 0.5 - 0.5 * (std::f64::consts::PI * k as f64 / steps as f64).cos();
            let row = basis::basis_funs(p, lo + (hi - lo) * fraction, p, &self.knots)?;
            for (j, (min, max)) in bounds.iter_mut().enumerate() {
                let offset = if stride == 1 { j * (p + 1) } else { j };
                let value: f64 = row
                    .iter()
                    .enumerate()
                    .map(|(i, a)| a * weights[offset + i * stride])
                    .sum();
                if !value.is_finite() || value <= 0. {
                    return Err(NurbsError::InvalidRange {
                        reason: "unrepresentable local fairness denominator",
                    });
                }
                *min = min.min(value);
                *max = max.max(value);
            }
        }
        Ok(bounds
            .into_iter()
            .map(|(min, max)| max / min)
            .fold(1., f64::max))
    }

    fn nodes(
        &self,
        weights: &[f64],
        stride: usize,
        count: usize,
    ) -> Result<Vec<(f64, f64, Axis)>, NurbsError> {
        let p = self.degree;
        let mut nodes = Vec::new();
        let width = self.knots[p + 1];
        if !width.is_finite() || width <= 0. {
            return Err(NurbsError::InvalidRange {
                reason: "unrepresentable normalized fairness span",
            });
        }
        let mut pending = vec![(0., width, 0)];
        let mut panels = 1;
        while let Some((lo, hi, depth)) = pending.pop() {
            let ratio = if weights.is_empty() {
                1.
            } else {
                self.variation(lo, hi, weights, stride, count)?
            };
            // Second log-weight columns have denominator W^4, hence W^8
            // in the Gram matrix. GL10 on a linear denominator varying by
            // 1.5 resolves W^-8 to ~1e-14. This is a refinement heuristic,
            // not an error bound for arbitrary higher-degree numerators.
            if ratio > 1.5 {
                let mid = lo + 0.5 * (hi - lo);
                // Bound tensor work per cell and leave precision for the
                // interior nodes near the right endpoint. Fail explicitly.
                if depth >= 40 || panels >= 128 || mid == lo || mid == hi {
                    return Err(NurbsError::InvalidRange {
                        reason: "rational fairness quadrature subdivision limit exceeded",
                    });
                }
                panels += 1;
                pending.push((mid, hi, depth + 1));
                pending.push((lo, mid, depth + 1));
                continue;
            }
            let order = if ratio > 1. + 32. * f64::EPSILON {
                (2 * p + 8).min(16)
            } else {
                (2 * p + 2).clamp(8, 16)
            };
            for &(x, w) in quad::gauss_legendre_half_rule(order)? {
                for sign in [-1., 1.] {
                    let t = lo + (hi - lo) * (0.5 + sign * 0.5 * x);
                    let ders = basis::ders_basis_funs(p, t, p, 2, &self.knots)?;
                    nodes.push((
                        t,
                        0.5 * w * (hi - lo),
                        Axis {
                            first: self.first,
                            ders,
                        },
                    ));
                    if x == 0. {
                        break;
                    }
                }
            }
        }
        Ok(nodes)
    }
}

// Each local Jacobian block is [a I_3 | b]. Its cross product needs
// only one scalar for the three identical coordinate diagonals.
#[derive(Default)]
struct Block {
    xyz: f64,
    xyz_log: [f64; 3],
    log_xyz: [f64; 3],
    log_log: f64,
}

#[derive(Default)]
struct Normal {
    cost: f64,
    gradient: Vec<f64>,
    blocks: BTreeMap<(usize, usize), Block>,
    // All nodes of a knot cell use the same lower triangle, in control order.
    cell: Vec<((usize, usize), Block)>,
    ids: Vec<usize>,
    numerator: Vec<f64>,
    quotient: Vec<f64>,
    columns: Vec<(usize, f64, [f64; 3])>,
}

fn dot(x: [f64; 3], y: [f64; 3]) -> f64 {
    x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
}

impl Normal {
    fn support(&mut self, s: &NurbsSurface, first_u: usize, first_v: usize) {
        self.ids.clear();
        for i in first_u..=first_u + s.degree_u() {
            for j in first_v..=first_v + s.degree_v() {
                self.ids.push(i * s.num_ctrlpts_v() + j);
            }
        }
    }

    fn sample(
        &mut self,
        s: &NurbsSurface,
        u: f64,
        x: &Axis,
        y: &Axis,
        target: Option<&[f64]>,
        weight: f64,
    ) -> Result<(), NurbsError> {
        let nu = s.degree_u() + 1;
        let nv = s.degree_v() + 1;
        let n = nu * nv;
        let side = if target.is_some() { 1 } else { 3 };
        if target.is_some() {
            self.support(s, x.first, y.first);
        }
        let ids = &self.ids;
        let scale = s
            .weights()
            .map_or(1., |w| ids.iter().map(|&i| w[i]).fold(0., f64::max));
        // Treat all local basis numerators as one vector sharing W.
        let numerator = &mut self.numerator;
        // Every active row is overwritten. Higher mixed rows stay zero.
        numerator.resize(side * side * n, 0.);
        let mut denominator = [0.; 9];
        for (k, &id) in ids.iter().enumerate() {
            let w = s.weights().map_or(1., |ws| ws[id] / scale);
            for a in 0..side {
                for b in 0..side - a {
                    let d = a * side + b;
                    let value = w * x.ders[a * nu + k / nv] * y.ders[b * nv + k % nv];
                    numerator[d * n + k] = value;
                    denominator[d] += value;
                }
            }
        }
        let r = &mut self.quotient;
        r.resize(numerator.len(), 0.);
        homog::rat_deriv_quotient_2d(
            numerator,
            &denominator[..side * side],
            n,
            side - 1,
            side - 1,
            u,
            r,
        )?;
        let mut jet = [[0.; 3]; 9];
        for (d, row) in r.chunks_exact(n).enumerate() {
            if d / side + d % side > 2 {
                continue;
            }
            for (&id, &a) in ids.iter().zip(row) {
                for (c, z) in jet[d].iter_mut().enumerate() {
                    *z += a * s.ctrlpts()[3 * id + c];
                }
            }
        }
        let rows: &[usize] = if target.is_some() { &[0] } else { &[6, 4, 2] };
        for &d in rows {
            let mut residual = jet[d];
            if let Some(point) = target {
                for c in 0..3 {
                    residual[c] -= point[c];
                }
            }
            let factor = if d == 4 { 2. * weight } else { weight };
            self.cost += 0.5 * factor * dot(residual, residual);
            if self.gradient.is_empty() {
                continue;
            }
            let columns = &mut self.columns;
            columns.clear();
            let mut cell = self.cell.iter_mut();
            for (k, &id) in ids.iter().enumerate() {
                let a = r[d * n + k];
                // dS/dlog(w_i) = R_i (P_i-S). Differentiate this
                // product twice, including both first-derivative terms.
                let mut b = [0.; 3];
                for (c, z) in b.iter_mut().enumerate() {
                    *z = a * (s.ctrlpts()[3 * id + c] - jet[0][c]);
                    if d != 0 {
                        let (l, m) = match d {
                            6 => (3, 3),
                            4 => (3, 1),
                            _ => (1, 1),
                        };
                        *z -=
                            r[k] * jet[d][c] + r[l * n + k] * jet[m][c] + r[m * n + k] * jet[l][c];
                    }
                    self.gradient[4 * id + c] += factor * a * residual[c];
                }
                self.gradient[4 * id + 3] += factor * dot(b, residual);
                columns.push((id, a, b));
                for &(j, h, f) in columns.iter() {
                    let block = if target.is_some() {
                        self.blocks.entry((id, j)).or_default()
                    } else {
                        let (key, block) = cell.next().expect("complete cell triangle");
                        debug_assert_eq!(*key, (id, j));
                        block
                    };
                    block.xyz += factor * a * h;
                    block.log_log += factor * dot(b, f);
                    for c in 0..3 {
                        block.log_xyz[c] += factor * b[c] * h;
                        if id != j {
                            block.xyz_log[c] += factor * a * f[c];
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<System, NurbsError> {
        let mut lower = Vec::new();
        for ((i, j), block) in self.blocks {
            for c in 0..3 {
                lower.push((4 * i + c, 4 * j + c, block.xyz));
                lower.push((4 * i + 3, 4 * j + c, block.log_xyz[c]));
                if i != j {
                    lower.push((4 * i + c, 4 * j + 3, block.xyz_log[c]));
                }
            }
            lower.push((4 * i + 3, 4 * j + 3, block.log_log));
        }
        if !self.cost.is_finite()
            || self.gradient.iter().any(|x| !x.is_finite())
            || lower.iter().any(|x| !x.2.is_finite())
        {
            return Err(NurbsError::InvalidRange {
                reason: "non-finite rational surface normal equations",
            });
        }
        Ok(System {
            cost: self.cost,
            gradient: self.gradient,
            lower,
        })
    }
}

pub(super) fn assemble(
    surface: &NurbsSurface,
    points: &[f64],
    u: &[f64],
    v: &[f64],
    weights: &[f64],
    lambda: f64,
    linearize: bool,
) -> Result<System, NurbsError> {
    let mut normal = Normal::default();
    if linearize {
        normal.gradient = vec![0.; 4 * surface.num_ctrlpts_u() * surface.num_ctrlpts_v()];
    }
    for (i, &w) in weights.iter().enumerate() {
        if w == 0. {
            continue;
        }
        let x = observation(u[i], surface.degree_u(), surface.knots_u())?;
        let y = observation(v[i], surface.degree_v(), surface.knots_v()).map_err(NurbsError::on_v_axis)?;
        normal.sample(surface, u[i], &x, &y, Some(&points[3 * i..3 * i + 3]), w)?;
    }
    if lambda > 0. {
        let ys = spans(surface.degree_v(), surface.knots_v());
        for x in spans(surface.degree_u(), surface.knots_u()) {
            for y in &ys {
                let nu = x.degree + 1;
                let nv = y.degree + 1;
                let mut local = Vec::new();
                if let Some(ws) = surface.weights() {
                    for i in x.first..x.first + nu {
                        let start = i * surface.num_ctrlpts_v() + y.first;
                        local.extend_from_slice(&ws[start..start + nv]);
                    }
                    let max = local.iter().copied().fold(0., f64::max);
                    for w in &mut local {
                        *w /= max;
                    }
                }
                normal.support(surface, x.first, y.first);
                if linearize {
                    // Move existing sums so overlapping cells retain the exact
                    // per-node accumulation order without repeated tree searches.
                    for (k, &i) in normal.ids.iter().enumerate() {
                        for &j in &normal.ids[..=k] {
                            let key = (i, j);
                            normal
                                .cell
                                .push((key, normal.blocks.remove(&key).unwrap_or_default()));
                        }
                    }
                }
                let yn = y.nodes(&local, 1, nu)?;
                for (t, wx, xrow) in x.nodes(&local, nv, nv)? {
                    for (_, wy, yrow) in &yn {
                        normal.sample(surface, t, &xrow, yrow, None, lambda * wx * wy)?;
                    }
                }
                normal.blocks.extend(normal.cell.drain(..));
            }
        }
    }
    normal.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn patch(h: f64, dir: &[f64], scale: f64) -> NurbsSurface {
        let mut cp = Vec::new();
        let mut ws = Vec::new();
        for i in 0..10 {
            for c in 0..3 {
                cp.push(((3 * i + c) as f64).sin() + h * dir[4 * i + c]);
            }
            ws.push(scale * (0.8 + 0.05 * i as f64) * (h * dir[4 * i + 3]).exp());
        }
        NurbsSurface::new(
            2,
            1,
            5,
            2,
            3,
            cp,
            vec![2., 2., 2., 3., 3., 5., 5., 5.],
            vec![-1., -1., 1., 1.],
            Some(ws),
        )
        .unwrap()
    }

    fn evaluate(s: &NurbsSurface, points: &[f64], lambda: f64, linearize: bool) -> System {
        assemble(
            s,
            points,
            &[2., 2.4, 3., 4.3, 5.],
            &[-1., 0.2, 0.5, -0.3, 1.],
            &[0., 2., 1., 0.4, 3.],
            lambda,
            linearize,
        )
        .unwrap()
    }

    #[test]
    fn overlapping_cells_preserve_data_and_fairness_gram() {
        // With weights fixed, XYZ residuals are linear up to the data offset.
        // A full gradient difference therefore checks the accumulated XYZ block
        // exactly, including the controls shared across the interior knot.
        let dir: Vec<_> = (0..40)
            .map(|i| if i % 4 == 3 { 0. } else { (i as f64).cos() })
            .collect();
        let run = |h| evaluate(&patch(h, &dir, 1.), &[0.3; 15], 0.01, true);
        let base = run(0.);
        let shifted = run(1.);
        let mut product = [0.; 40];
        for (i, j, a) in base.lower {
            product[i] += a * dir[j];
            if i != j {
                product[j] += a * dir[i];
            }
        }
        for (i, &value) in product.iter().enumerate() {
            if i % 4 != 3 {
                let difference = shifted.gradient[i] - base.gradient[i];
                assert!((difference - value).abs() < 1e-12 * (1. + value.abs()));
            }
        }
    }

    #[test]
    fn rational_cost_direction_and_gauge() {
        for phase in [0., 1.2] {
            let dir: Vec<_> = (0..40).map(|i| 0.22 * (i as f64 + phase).cos()).collect();
            for lambda in [0., 0.01] {
                let run = |h, scale, lin| evaluate(&patch(h, &dir, scale), &[0.3; 15], lambda, lin);
                let base = run(0., 1., true);
                let scaled = run(0., 2f64.powi(300), true);
                assert_eq!(base.cost, scaled.cost);
                assert_eq!(base.gradient, scaled.gradient);
                assert_eq!(base.lower, scaled.lower);
                assert!(base.gradient.iter().skip(3).step_by(4).sum::<f64>().abs() < 1e-12);
                let predicted: f64 = base.gradient.iter().zip(&dir).map(|(a, b)| a * b).sum();
                for h in [2e-5, 5e-6] {
                    let plus = run(h, 1., false);
                    assert!(plus.gradient.is_empty() && plus.lower.is_empty());
                    let fd = (plus.cost - run(-h, 1., false).cost) / (2. * h);
                    let error = (fd - predicted).abs();
                    eprintln!("lambda={lambda} h={h} directional error={error:e}");
                    assert!(error < 2e-8 * (1. + predicted.abs()));
                }
            }
        }
    }

    #[test]
    fn gradient_direction_at_zero_residual() {
        let dir: Vec<_> = (0..40).map(|i| 0.22 * (i as f64).sin()).collect();
        let s = patch(0., &dir, 1.);
        let points: Vec<_> = [(2., -1.), (2.4, 0.2), (3., 0.5), (4.3, -0.3), (5., 1.)]
            .into_iter()
            .flat_map(|(u, v)| s.eval(u, v).unwrap())
            .collect();
        let run = |h| evaluate(&patch(h, &dir, 1.), &points, 0., true);
        let base = run(0.);
        assert!(base.cost < 1e-28);
        // At zero residual the exact Hessian reduces to J^T J.
        let mut product = [0.; 40];
        for (i, j, a) in base.lower {
            assert!(i >= j);
            product[i] += a * dir[j];
            if i != j {
                product[j] += a * dir[i];
            }
        }
        let h = 5e-6;
        let plus = run(h);
        let minus = run(-h);
        let error = product
            .iter()
            .enumerate()
            .map(|(i, x)| ((plus.gradient[i] - minus.gradient[i]) / (2. * h) - x).abs())
            .fold(0., f64::max);
        eprintln!("gradient direction max error={error:e}");
        assert!(error < 1e-9);
    }

    #[test]
    fn normalized_bilinear_mixed_term_and_affine_plane() {
        for twist in [0., 2.] {
            let s = NurbsSurface::new(
                1,
                1,
                2,
                2,
                3,
                vec![0., 0., 0., 0., 1., 0., 1., 0., 0., 1., 1., twist],
                vec![2., 2., 5., 5.],
                vec![-1., -1., 1., 1.],
                None,
            )
            .unwrap();
            let cost = |lambda| {
                assemble(&s, &[0.; 3], &[5.], &[1.], &[3.], lambda, true)
                    .unwrap()
                    .cost
            };
            let data = 1.5 * (2. + twist * twist);
            assert_eq!(cost(0.), data);
            assert!((cost(0.25) - data - 0.25 * twist * twist).abs() < 1e-13);
        }
    }

    #[test]
    fn ruled_boundary_layer_energy_and_log_derivative() {
        for ratio in [1.5_f64, 8., 16., 32., 64., 128., 1024.] {
            let knots = vec![0., 0., 1., 1.];
            let s = NurbsSurface::new(
                1,
                1,
                2,
                2,
                3,
                vec![0., 0., 0., 0., 1., 0., 1., 0., 0., 1., 1., 0.],
                knots.clone(),
                knots,
                Some(vec![1., 1., ratio, ratio]),
            )
            .unwrap();
            // S=(R*u/(1+(R-1)*u),v,0). Integrate S_uu^2 exactly,
            // then differentiate with respect to log R (two controls).
            let exact = 0.4 * ratio.powi(2) * (ratio - 1.) * (1. - ratio.powi(-5));
            let slope = exact * (2. + ratio / (ratio - 1.) + 5. / (ratio.powi(5) - 1.));
            let run = |lin| assemble(&s, &[], &[], &[], &[], 1., lin).unwrap();
            let sys = run(true);
            assert_eq!(sys.cost, run(false).cost);
            let energy = (sys.cost / exact - 1.).abs();
            let derivative = ((sys.gradient[11] + sys.gradient[15]) / slope - 1.).abs();
            // Along the same direction dS_uu = S_uu*(a+b/t),
            // where t=1+(R-1)u. Integrate its square, not the Hessian.
            let a = 1. - 2. * ratio / (ratio - 1.);
            let b = 3. * ratio / (ratio - 1.);
            let integral = |k: i32| (1. - ratio.powi(1 - k)) / f64::from(k - 1);
            let gram = 4.
                * ratio.powi(2)
                * (ratio - 1.)
                * (a * a * integral(6) + 2. * a * b * integral(7) + b * b * integral(8));
            let observed: f64 = sys
                .lower
                .iter()
                .filter(|(i, j, _)| matches!(i, 11 | 15) && matches!(j, 11 | 15))
                .map(|(i, j, v)| if i == j { *v } else { 2. * v })
                .sum();
            let gram_error = (observed / gram - 1.).abs();
            eprintln!(
                "R={ratio} relative energy={energy:e} slope={derivative:e} Gram={gram_error:e}"
            );
            assert!(gram_error < 2e-11);
            assert!(energy < 2e-11 && derivative < 2e-11);
        }
    }

    #[test]
    fn interior_variation_and_subdivision_limit() {
        let quad = spans(2, &[0., 0., 0., 1., 1., 1.]);
        // Equal endpoint values can conceal a steep interior maximum.
        let nodes = quad[0].nodes(&[0.01, 1., 0.01], 1, 1).unwrap();
        assert!(nodes.len() > 16);
        let linear = spans(1, &[0., 0., 1., 1.]);
        assert!(matches!(
            linear[0].nodes(&[1e-30, 1.], 1, 1),
            Err(NurbsError::InvalidRange { .. })
        ));
    }

    #[test]
    fn normalized_quadratic_is_independent_of_native_knots() {
        let run = |origin: f64, width: f64| {
            let s = NurbsSurface::new(
                2,
                1,
                3,
                2,
                3,
                vec![
                    0., 0., 0., 0., 1., 0., 0.5, 0., 0., 0.5, 1., 0.125, 1., 0., 1., 1., 1., 1.25,
                ],
                vec![
                    origin,
                    origin,
                    origin,
                    origin + width,
                    origin + width,
                    origin + width,
                ],
                vec![0., 0., 1., 1.],
                None,
            )
            .unwrap();
            assemble(&s, &[], &[], &[], &[], 1., true).unwrap()
        };
        let base = run(0., 1.);
        // z=u^2+uv/4 in normalized coordinates.
        assert!((base.cost - 2.0625).abs() < 1e-13);
        for (origin, width) in [
            (0., 2_f64.powi(-520)),
            (0., 2_f64.powi(520)),
            (2_f64.powi(42), 1.),
        ] {
            let other = run(origin, width);
            assert_eq!(base.cost, other.cost);
            assert_eq!(base.gradient, other.gradient);
            assert_eq!(base.lower, other.lower);
        }
    }
}
