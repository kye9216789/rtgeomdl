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

fn nodes(p: usize, knots: &[f64]) -> Result<Vec<(f64, f64, Axis)>, NurbsError> {
    let end = knots.len() - p - 1;
    let length = knots[end] - knots[p];
    // p+1 integrates polynomial squared values exactly through degree 31.
    // Oversample low degrees for rational denominators (still approximate).
    let rule = quad::gauss_legendre_half_rule((2 * p + 2).clamp(8, 16))?;
    let mut nodes = Vec::new();
    for span in p..end {
        let width = knots[span + 1] - knots[span];
        if width == 0.0 {
            continue;
        }
        for &(x, w) in rule {
            for sign in [-1., 1.] {
                let t = knots[span] + width * (0.5 + sign * 0.5 * x);
                let mut ders = basis::ders_basis_funs(span, t, p, 2, knots)?;
                // Chain rule from knot coordinates to [0,1].
                for row in ders.chunks_exact_mut(p + 1).skip(1) {
                    for d in row {
                        *d *= length;
                    }
                }
                for d in &mut ders[2 * (p + 1)..] {
                    *d *= length;
                }
                nodes.push((
                    t,
                    0.5 * w * (width / length),
                    Axis {
                        first: span - p,
                        ders,
                    },
                ));
                if x == 0.0 {
                    break;
                }
            }
        }
    }
    Ok(nodes)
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
}

fn dot(x: [f64; 3], y: [f64; 3]) -> f64 {
    x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
}

impl Normal {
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
        let mut ids = Vec::with_capacity(n);
        for i in x.first..x.first + nu {
            for j in y.first..y.first + nv {
                ids.push(i * s.num_ctrlpts_v() + j);
            }
        }
        let scale = s
            .weights()
            .map_or(1., |w| ids.iter().map(|&i| w[i]).fold(0., f64::max));
        // Treat all local basis numerators as one vector sharing W.
        let mut numerator = vec![0.; side * side * n];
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
        let mut r = vec![0.; numerator.len()];
        homog::rat_deriv_quotient_2d(
            &numerator,
            &denominator[..side * side],
            n,
            side - 1,
            side - 1,
            u,
            &mut r,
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
            let mut columns = Vec::with_capacity(n);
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
                for &(j, h, f) in &columns {
                    let block = self.blocks.entry((id, j)).or_default();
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
        let y = observation(v[i], surface.degree_v(), surface.knots_v())?;
        normal.sample(surface, u[i], &x, &y, Some(&points[3 * i..3 * i + 3]), w)?;
    }
    if lambda > 0. {
        let ys = nodes(surface.degree_v(), surface.knots_v())?;
        for (t, wx, x) in nodes(surface.degree_u(), surface.knots_u())? {
            for (_, wy, y) in &ys {
                normal.sample(surface, t, &x, y, None, lambda * wx * wy)?;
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
}
