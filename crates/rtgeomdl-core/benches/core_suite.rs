#![forbid(unsafe_code)]

use std::f64::consts::TAU;
use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use rtgeomdl_core::{
    approximate_curve, fit_rational_curve, generate_uniform, interpolate_curve,
    project_points_batch, FitOptions, NurbsCurve, ParamMethod, ProjectionOptions,
    RationalFitOptions, ReparamMode,
};

fn linspace(n: usize) -> Vec<f64> {
    (0..n).map(|i| i as f64 / (n - 1) as f64).collect()
}

fn make_rational_cubic_3d(num_ctrlpts: usize) -> NurbsCurve {
    let degree = 3;
    let dim = 3;
    let mut ctrlpts = Vec::with_capacity(num_ctrlpts * dim);
    let mut weights = Vec::with_capacity(num_ctrlpts);
    for i in 0..num_ctrlpts {
        let t = i as f64 / (num_ctrlpts - 1) as f64;
        let theta = TAU * 2.0 * t;
        let r = 1.0 + 0.25 * (3.0 * theta).cos();
        ctrlpts.push(r * theta.cos());
        ctrlpts.push(r * theta.sin());
        ctrlpts.push(2.0 * t + 0.15 * (2.0 * theta).sin());
        weights.push(1.0 + 0.45 * (4.0 * theta).sin());
    }
    let knots = generate_uniform(degree, num_ctrlpts).expect("valid uniform knots");
    NurbsCurve::new(degree, dim, ctrlpts, knots, Some(weights)).expect("valid rational cubic")
}

fn bench_eval_batch(c: &mut Criterion) {
    let curve = make_rational_cubic_3d(32);
    let mut group = c.benchmark_group("eval_batch");
    for &n in &[100usize, 10_000usize] {
        let params = linspace(n);
        group.bench_with_input(BenchmarkId::new("rational_cubic_3d", n), &params, |b, u| {
            b.iter(|| curve.eval_batch(black_box(u)).expect("eval_batch"))
        });
    }
    group.finish();
}

fn bench_eval_ders_batch(c: &mut Criterion) {
    let curve = make_rational_cubic_3d(32);
    let params = linspace(1_000);
    c.bench_function("eval_ders_batch/rational_cubic_3d_order3_1000", |b| {
        b.iter(|| {
            curve
                .eval_ders_batch(black_box(&params), black_box(3))
                .expect("eval_ders_batch")
        })
    });
}

fn bench_curve_ops(c: &mut Criterion) {
    let curve = make_rational_cubic_3d(256);
    let refine_list: Vec<f64> = (1..=64).map(|i| i as f64 / 65.0).collect();

    let mut group = c.benchmark_group("curve_ops");
    group.bench_function("insert_knot_256cp", |b| {
        b.iter(|| {
            curve
                .insert_knot(black_box(0.37123), black_box(1))
                .expect("insert_knot")
        })
    });
    group.bench_function("refine_knots_256cp_64", |b| {
        b.iter(|| {
            curve
                .refine_knots(black_box(&refine_list))
                .expect("refine_knots")
        })
    });
    group.bench_function("elevate_degree_256cp", |b| {
        b.iter(|| {
            curve
                .elevate_degree(black_box(1))
                .expect("elevate_degree")
        })
    });
    group.finish();
}

fn bench_project_points_batch(c: &mut Criterion) {
    let curve = make_rational_cubic_3d(32);
    let params = linspace(100);
    let mut targets = curve.eval_batch(&params).expect("eval targets");
    for (i, pt) in targets.chunks_exact_mut(3).enumerate() {
        let angle = i as f64 * 0.37;
        pt[0] += 0.02 * angle.sin();
        pt[1] += 0.02 * angle.cos();
        pt[2] += 0.015 * (2.0 * angle).sin();
    }
    let options = ProjectionOptions::default();

    c.bench_function("project_points_batch/rational_cubic_3d_100", |b| {
        b.iter(|| {
            project_points_batch(
                black_box(&curve),
                black_box(&targets),
                None,
                Some(options),
            )
            .expect("project_points_batch")
        })
    });
}

fn bench_fitting(c: &mut Criterion) {
    let source = make_rational_cubic_3d(32);
    let params = linspace(1_000);
    let points = source.eval_batch(&params).expect("eval fitting points");
    let fit_options = FitOptions::default();

    let mut group = c.benchmark_group("fitting");
    group.bench_function("interpolate_curve_1000_3d", |b| {
        b.iter(|| {
            interpolate_curve(
                black_box(&points),
                3,
                3,
                ParamMethod::Centripetal,
                false,
                None,
                None,
            )
            .expect("interpolate_curve")
        })
    });
    group.bench_function("approximate_curve_1000_to_64cp_3d", |b| {
        b.iter(|| {
            approximate_curve(
                black_box(&points),
                3,
                3,
                64,
                Some(fit_options.clone()),
                None,
                None,
            )
            .expect("approximate_curve")
        })
    });
    group.finish();
}

fn bench_fit_rational_curve(c: &mut Criterion) {
    let source = make_rational_cubic_3d(12);
    let params = linspace(150);
    let points = source.eval_batch(&params).expect("eval rational points");
    let options = RationalFitOptions {
        reparam: ReparamMode::None,
        ..RationalFitOptions::default()
    };

    c.bench_function("fit_rational_curve/150_to_12cp_3d_no_reparam", |b| {
        b.iter(|| {
            fit_rational_curve(
                black_box(&points),
                3,
                3,
                12,
                Some(options.clone()),
                None,
                None,
                None,
            )
            .expect("fit_rational_curve")
        })
    });
}

criterion_group!(
    benches,
    bench_eval_batch,
    bench_eval_ders_batch,
    bench_curve_ops,
    bench_project_points_batch,
    bench_fitting,
    bench_fit_rational_curve
);
criterion_main!(benches);
