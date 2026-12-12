use std::f64::consts::FRAC_1_SQRT_2;

use criterion::{criterion_group, criterion_main, Criterion};
use rtgeomdl_core::NurbsCurve;

fn bench_eval_batch(c: &mut Criterion) {
    let curve = NurbsCurve::from_points(
        2,
        &[
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.25],
            [0.0, 1.0, 0.5],
            [-1.0, 1.0, 0.75],
            [-1.0, 0.0, 1.0],
        ],
        vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
        Some(vec![1.0, FRAC_1_SQRT_2, 1.0, FRAC_1_SQRT_2, 1.0]),
    )
    .expect("valid curve");

    let n = 10_000;
    let params: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();

    c.bench_function("eval_batch_10k_3d_rational", |b| {
        b.iter(|| curve.eval_batch(&params).unwrap())
    });
}

criterion_group!(benches, bench_eval_batch);
criterion_main!(benches);
