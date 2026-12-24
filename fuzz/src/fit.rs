use rtgeomdl_core::{fit_rational_curve, RationalFitOptions, ReparamMode};

use crate::{close, coord, weight};

pub fn check(data: &[u8]) {
    // An exactly realizable fixed-parameter rational line. Warm-start weights
    // so these checks concern fit consistency rather than a convergence budget.
    let a = [coord(data, 0), coord(data, 1)];
    let b = [a[0] + 2.0, coord(data, 2)];
    let w = [weight(data, 3), weight(data, 4)];
    let oracle = |t: f64| {
        let blend = t * w[1] / ((1.0 - t) * w[0] + t * w[1]);
        [a[0] + blend * (b[0] - a[0]), a[1] + blend * (b[1] - a[1])]
    };
    let params: Vec<_> = (0..=8).map(|i| f64::from(i) / 8.0).collect();
    let pts: Vec<_> = params.iter().flat_map(|&t| oracle(t)).collect();
    let options = RationalFitOptions {
        max_iter: 8,
        reparam: ReparamMode::None,
        ..RationalFitOptions::default()
    };
    let fit = fit_rational_curve(
        &pts,
        2,
        1,
        2,
        Some(options),
        Some(&params),
        Some(&[0.0, 0.0, 1.0, 1.0]),
        Some(&w),
    )
    .unwrap();
    assert_eq!(fit.curve.num_ctrlpts(), 2);
    assert!(fit
        .curve
        .weights()
        .unwrap()
        .iter()
        .all(|w| w.is_finite() && *w > 0.0));
    for t in [0.0, 0.1875, 0.5625, 0.9375, 1.0] {
        close(&fit.curve.eval(t).unwrap(), &oracle(t), 2e-9);
    }
    let residuals: Vec<_> = params
        .iter()
        .map(|&t| {
            let expected = oracle(t);
            let actual = fit.curve.eval(t).unwrap();
            (actual[0] - expected[0]).hypot(actual[1] - expected[1])
        })
        .collect();
    assert!(fit.max_error >= 0.0 && fit.rms_error >= 0.0);
    close(
        &[fit.max_error, fit.rms_error],
        &[
            residuals.iter().copied().fold(0.0, f64::max),
            (residuals.iter().map(|r| r * r).sum::<f64>() / params.len() as f64).sqrt(),
        ],
        2e-12,
    );
}
