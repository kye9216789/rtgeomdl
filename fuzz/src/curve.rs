use rtgeomdl_core::NurbsCurve;

use crate::{byte, close, coord, parameter, weight};

// Homogeneous de Casteljau is independent of the native B-spline basis and insertion.
fn bezier(points: &[[f64; 2]], weights: &[f64], t: f64) -> [f64; 2] {
    let mut h: Vec<_> = points
        .iter()
        .zip(weights)
        .map(|(p, &w)| [p[0] * w, p[1] * w, w])
        .collect();
    for n in (1..h.len()).rev() {
        for j in 0..n {
            for d in 0..3 {
                h[j][d] = (1.0 - t) * h[j][d] + t * h[j + 1][d];
            }
        }
    }
    [h[0][0] / h[0][2], h[0][1] / h[0][2]]
}

pub fn check(data: &[u8]) {
    let p = 1 + usize::from(byte(data, 0) % 5);
    let rational = byte(data, 1) & 1 != 0;
    let u = parameter(data, 2);
    let pts: Vec<_> = (0..=p)
        .map(|i| [coord(data, 3 + 3 * i), coord(data, 4 + 3 * i)])
        .collect();
    let weights: Vec<_> = (0..=p)
        .map(|i| {
            if rational {
                weight(data, 5 + 3 * i)
            } else {
                1.0
            }
        })
        .collect();
    let knots = [vec![0.0; p + 1], vec![1.0; p + 1]].concat();
    let curve = NurbsCurve::new(
        p,
        2,
        pts.iter().flatten().copied().collect(),
        knots,
        rational.then(|| weights.clone()),
    )
    .unwrap();
    let inserted = curve.insert_knot(u, p).unwrap();
    let elevated = inserted.elevate_degree(1).unwrap();
    assert_eq!(inserted.num_ctrlpts(), 2 * p + 1);
    assert_eq!(inserted.knots().iter().filter(|&&k| k == u).count(), p);
    assert_eq!(elevated.degree(), p + 1);
    assert_eq!(elevated.num_ctrlpts(), 2 * p + 3);
    // Bounded coordinates and weights, with at most five de Casteljau stages.
    for t in [0.0, 0.5 * u, u, 0.5 * (1.0 + u), 1.0] {
        let expected = bezier(&pts, &weights, t);
        for model in [&curve, &inserted, &elevated] {
            close(&model.eval(t).unwrap(), &expected, 2e-12);
        }
    }
}
