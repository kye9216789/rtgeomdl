#![forbid(unsafe_code)]

use std::f64::consts::TAU;
use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use rtgeomdl_core::{
    approximate_curve, approximate_surface, fit_rational_curve, generate_uniform,
    interpolate_curve, interpolate_surface, loft_curves, make_gordon_surface,
    make_revolved_surface, project_points_batch, FitOptions, NurbsCurve, NurbsSurface,
    ParamMethod, ProjectionOptions, RationalFitOptions, ReparamMode, SurfaceProjectionOptions,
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

fn make_rational_bicubic_3d(nu: usize, nv: usize) -> NurbsSurface {
    let degree = 3;
    let dim = 3;
    let mut ctrlpts = Vec::with_capacity(nu * nv * dim);
    let mut weights = Vec::with_capacity(nu * nv);
    for i in 0..nu {
        let u = 4.0 * i as f64 / (nu - 1) as f64;
        for j in 0..nv {
            let v = 4.0 * j as f64 / (nv - 1) as f64;
            ctrlpts.push(u);
            ctrlpts.push(v);
            ctrlpts.push(u.sin() * v.cos() + 0.15 * (2.0 * u + v).sin());
            weights.push(1.0 + 0.35 * (u + 0.7 * v).sin());
        }
    }
    let ku = generate_uniform(degree, nu).expect("valid knots_u");
    let kv = generate_uniform(degree, nv).expect("valid knots_v");
    NurbsSurface::new(degree, degree, nu, nv, dim, ctrlpts, ku, kv, Some(weights))
        .expect("valid rational surface")
}

fn bench_surface_eval_grid(c: &mut Criterion) {
    let surface = make_rational_bicubic_3d(12, 12);
    let mut group = c.benchmark_group("surface_eval_grid");
    for &side in &[32usize, 256usize] {
        let us = linspace(side);
        let vs = linspace(side);
        group.bench_with_input(
            BenchmarkId::new("rational_bicubic_3d", side * side),
            &(us, vs),
            |b, (u, v)| b.iter(|| surface.eval_grid(black_box(u), black_box(v)).expect("eval_grid")),
        );
    }
    group.finish();
}

fn bench_surface_ops(c: &mut Criterion) {
    let surface = make_rational_bicubic_3d(24, 24);
    let ins_u: Vec<f64> = (1..=12).map(|i| i as f64 / 13.0).collect();
    let ins_v: Vec<f64> = (1..=12).map(|i| i as f64 / 13.0).collect();

    let mut group = c.benchmark_group("surface_ops");
    group.bench_function("refine_knots_24x24_12x12", |b| {
        b.iter(|| {
            surface
                .refine_knots(black_box(ins_u.as_slice()), black_box(ins_v.as_slice()))
                .expect("refine_knots")
        })
    });
    group.bench_function("elevate_degree_u_24x24", |b| {
        b.iter(|| surface.elevate_degree_u(black_box(1)).expect("elevate_degree_u"))
    });
    group.bench_function("decompose_bezier_24x24", |b| {
        b.iter(|| surface.decompose_bezier().expect("decompose_bezier"))
    });
    group.finish();
}

fn bench_surface_project(c: &mut Criterion) {
    let surface = make_rational_bicubic_3d(12, 12);
    let us: Vec<f64> = (0..100).map(|i| 0.05 + 0.9 * (i as f64 / 99.0)).collect();
    let vs: Vec<f64> = (0..100)
        .map(|i| 0.05 + 0.9 * (((i * 37) % 100) as f64 / 99.0))
        .collect();
    let mut targets = surface.eval_batch(&us, &vs).expect("eval targets");
    for (i, pt) in targets.chunks_exact_mut(3).enumerate() {
        let angle = i as f64 * 0.41;
        pt[0] += 0.015 * angle.sin();
        pt[1] += 0.015 * angle.cos();
        pt[2] += 0.02 * (1.7 * angle).sin();
    }
    let options = SurfaceProjectionOptions::default();

    c.bench_function("surface_project_points_batch/rational_bicubic_3d_100", |b| {
        b.iter(|| {
            surface
                .project_points_batch(black_box(&targets), Some(options))
                .expect("surface project_points_batch")
        })
    });
}

fn bench_surface_fitting(c: &mut Criterion) {
    let side = 64usize;
    let mut grid = Vec::with_capacity(side * side * 3);
    for i in 0..side {
        let u = 4.0 * i as f64 / (side - 1) as f64;
        for j in 0..side {
            let v = 4.0 * j as f64 / (side - 1) as f64;
            grid.push(u);
            grid.push(v);
            grid.push(u.sin() * v.cos());
        }
    }
    let fit_options = FitOptions {
        param_method: ParamMethod::Centripetal,
        ..FitOptions::default()
    };

    let mut group = c.benchmark_group("surface_fitting");
    group.bench_function("interpolate_surface_64x64_3d", |b| {
        b.iter(|| {
            interpolate_surface(
                black_box(&grid),
                side,
                side,
                3,
                3,
                3,
                ParamMethod::Centripetal,
            )
            .expect("interpolate_surface")
        })
    });
    group.bench_function("approximate_surface_64x64_to_16x16_3d", |b| {
        b.iter(|| {
            approximate_surface(
                black_box(&grid),
                side,
                side,
                3,
                3,
                3,
                16,
                16,
                &fit_options,
            )
            .expect("approximate_surface")
        })
    });
    group.finish();
}

fn bench_surface_construct(c: &mut Criterion) {
    let profile_pts = [
        [1.0, 0.0, 0.0],
        [1.4, 0.0, 0.7],
        [1.2, 0.0, 1.5],
        [0.8, 0.0, 2.2],
        [1.1, 0.0, 3.0],
    ];
    let profile = NurbsCurve::from_points(
        3,
        &profile_pts,
        generate_uniform(3, profile_pts.len()).expect("profile knots"),
        None,
    )
    .expect("profile curve");

    let kv_sec = generate_uniform(3, 12).expect("section knots");
    let sections: Vec<NurbsCurve> = (0..32)
        .map(|k| {
            let z = 4.0 * k as f64 / 31.0;
            let r = 1.0 + 0.2 * z.sin();
            let pts: Vec<[f64; 3]> = (0..12)
                .map(|i| {
                    let th = TAU * i as f64 / 11.0;
                    [r * th.cos(), r * th.sin(), z]
                })
                .collect();
            NurbsCurve::from_points(3, &pts, kv_sec.clone(), None).expect("section")
        })
        .collect();

    let net_u: Vec<f64> = (0..5).map(|i| i as f64 / 4.0).collect();
    let net_v: Vec<f64> = (0..5).map(|j| j as f64 / 4.0).collect();
    let u_curves: Vec<NurbsCurve> = net_v
        .iter()
        .map(|&v| {
            let pts: Vec<f64> = net_u
                .iter()
                .flat_map(|&u| [u, v, (2.0 * u).sin() * (2.0 * v).cos()])
                .collect();
            interpolate_curve(&pts, 3, 3, ParamMethod::Uniform, false, None, None).expect("u_curve")
        })
        .collect();
    let v_curves: Vec<NurbsCurve> = net_u
        .iter()
        .map(|&u| {
            let pts: Vec<f64> = net_v
                .iter()
                .flat_map(|&v| [u, v, (2.0 * u).sin() * (2.0 * v).cos()])
                .collect();
            interpolate_curve(&pts, 3, 3, ParamMethod::Uniform, false, None, None).expect("v_curve")
        })
        .collect();

    let mut group = c.benchmark_group("surface_construct");
    group.bench_function("make_revolved_surface_360deg", |b| {
        b.iter(|| {
            make_revolved_surface(
                black_box(&profile),
                black_box(&[0.0, 0.0, 0.0]),
                black_box(&[0.0, 0.0, 1.0]),
                black_box(TAU),
            )
            .expect("make_revolved_surface")
        })
    });
    group.bench_function("loft_curves_32_sections", |b| {
        b.iter(|| loft_curves(black_box(&sections), 3, None).expect("loft_curves"))
    });
    group.bench_function("make_gordon_surface_5x5", |b| {
        b.iter(|| {
            make_gordon_surface(
                black_box(&u_curves),
                black_box(&v_curves),
                black_box(&net_u),
                black_box(&net_v),
                1e-9,
            )
            .expect("make_gordon_surface")
        })
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_eval_batch,
    bench_eval_ders_batch,
    bench_curve_ops,
    bench_project_points_batch,
    bench_fitting,
    bench_fit_rational_curve,
    bench_surface_eval_grid,
    bench_surface_ops,
    bench_surface_project,
    bench_surface_fitting,
    bench_surface_construct
);
criterion_main!(benches);
