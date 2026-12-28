use rtgeomdl_core::{
    basis_funs, basis_matrix_csr, ders_basis_funs, generate_uniform, BasisWorkspace,
    DerivWorkspace, EvalWorkspace, NurbsCurve, Side,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

struct CountingAllocator;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

thread_local! {
    static COUNT: Cell<Option<usize>> = const { Cell::new(None) };
}

fn record_allocation() {
    COUNT.with(|count| {
        if let Some(n) = count.get() {
            count.set(Some(n + 1));
        }
    });
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_allocation();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_allocation();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record_allocation();
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn allocations(f: impl FnOnce()) -> usize {
    COUNT.set(Some(0));
    f();
    COUNT.replace(None).unwrap()
}

#[test]
fn positive_control_detects_vec() {
    assert!(
        allocations(|| {
            black_box(vec![1_u8; black_box(64)]);
        }) > 0
    );
}

fn assert_no_allocations(mut f: impl FnMut()) {
    f();
    let count = allocations(|| {
        for _ in 0..32 {
            f();
        }
    });
    assert_eq!(count, 0);
}

fn fixture(p: usize, knots: Vec<f64>, rational: bool) -> NurbsCurve {
    let n = knots.len() - p - 1;
    let points = (0..n)
        .map(|i| {
            let t = i as f64 / (n - 1) as f64;
            [t, t * t, 1.0 - t]
        })
        .collect::<Vec<_>>();
    let weights = rational.then(|| (0..n).map(|i| 1.0 + (i % 4) as f64 / 8.0).collect());
    NurbsCurve::from_points(p, &points, knots, weights).unwrap()
}

const PARAMS: [f64; 6] = [0.125, 0.375, 0.875, 0.625, 0.25, 0.75];

#[test]
fn basis_workspace_reuses_storage() {
    for p in [3, 17] {
        let knots = generate_uniform(p, p + 4).unwrap();
        let mut basis = BasisWorkspace::new(&knots, p).unwrap();
        let mut values = vec![0.0; p + 1];
        let mut jet = vec![0.0; 3 * (p + 1)];
        assert_no_allocations(|| {
            for u in black_box(PARAMS) {
                black_box(basis.basis_funs_into(u, &mut values).unwrap());
                black_box(&values);
                black_box(basis.ders_basis_funs_into(u, 2, &mut jet).unwrap());
                black_box(&jet);
            }
        });
    }
}

#[test]
fn curve_workspaces_reuse_storage() {
    for p in [3, 17] {
        for rational in [false, true] {
            let curve = fixture(p, generate_uniform(p, p + 4).unwrap(), rational);
            let mut eval = EvalWorkspace::new(&curve).unwrap();
            let mut ders = DerivWorkspace::new(&curve, 2).unwrap();
            let mut point = [0.0; 3];
            let mut jet = [0.0; 9];
            assert_no_allocations(|| {
                for u in black_box(PARAMS) {
                    eval.eval_into(u, &mut point).unwrap();
                    black_box(&point);
                }
            });
            for side in [Side::Left, Side::Right] {
                assert_no_allocations(|| {
                    for u in black_box(PARAMS) {
                        ders.eval_ders_into(u, 2, side, &mut jet).unwrap();
                        black_box(&jet);
                    }
                });
            }
        }
    }
}

#[test]
fn prepared_cubic_reuses_storage() {
    let params = std::array::from_fn::<_, 32, _>(|i| i as f64 / 31.0);
    for rational in [false, true] {
        let curve = fixture(3, generate_uniform(3, 7).unwrap(), rational);
        let prepared = curve.prepare(2).unwrap();
        let mut out = [0.0; 96];
        assert_no_allocations(|| {
            curve
                .eval_batch_with_prepared_into(&prepared, black_box(&params), &mut out)
                .unwrap();
            black_box(&out);
        });
        close(&out, &curve.eval_batch(&params).unwrap());
    }
}

#[test]
fn csc_writer_reuses_storage() {
    let matrix = basis_matrix_csr(&generate_uniform(3, 7).unwrap(), 3, &PARAMS, 0).unwrap();
    let mut values = vec![0.0; matrix.data.len()];
    let mut rows = vec![0; values.len()];
    let mut colptr = vec![0; matrix.ncols + 1];
    let mut cursor = vec![0; matrix.ncols];
    assert_no_allocations(|| {
        black_box(&matrix)
            .write_csc_into(&mut values, &mut rows, &mut colptr, &mut cursor)
            .unwrap();
        black_box((&values, &rows, &colptr));
    });
}

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!((a - b).abs() <= 1e-11 + 1e-11 * b.abs(), "{a} vs {b}");
    }
}

fn bernstein(p: usize, i: isize, u: f64) -> f64 {
    if i < 0 || i > p as isize {
        return 0.0;
    }
    let i = i as usize;
    let choose = (0..i).fold(1, |c, k| c * (p - k) / (k + 1));
    choose as f64 * u.powi(i as i32) * (1.0 - u).powi((p - i) as i32)
}

#[test]
fn unit_bernstein_and_owned_api_parity() {
    for p in [3, 17] {
        let knots = generate_uniform(p, p + 1).unwrap();
        let mut basis = BasisWorkspace::new(&knots, p).unwrap();
        let mut values = vec![0.0; p + 1];
        let mut jet = vec![0.0; 3 * (p + 1)];
        for u in [0.0, 0.125, 0.31, 0.5, 0.875, 1.0] {
            assert_eq!(basis.basis_funs_into(u, &mut values).unwrap(), p);
            assert_eq!(basis.ders_basis_funs_into(u, 2, &mut jet).unwrap(), p);
            close(&values, &basis_funs(p, u, p, &knots).unwrap());
            close(&jet, &ders_basis_funs(p, u, p, 2, &knots).unwrap());
            for (i, &value) in values.iter().enumerate() {
                let b = |k, j| bernstein(p - k, i as isize - j, u);
                close(
                    &[value, jet[i], jet[p + 1 + i], jet[2 * (p + 1) + i]],
                    &[
                        b(0, 0),
                        b(0, 0),
                        p as f64 * (b(1, 1) - b(1, 0)),
                        (p * (p - 1)) as f64 * (b(2, 2) - 2.0 * b(2, 1) + b(2, 0)),
                    ],
                );
            }
        }
        for rational in [false, true] {
            let curve = fixture(p, knots.clone(), rational);
            let mut eval = EvalWorkspace::new(&curve).unwrap();
            let mut ders = DerivWorkspace::new(&curve, 2).unwrap();
            for u in [0.0, 0.125, 0.31, 0.5, 0.875, 1.0] {
                let mut point = [0.0; 3];
                eval.eval_into(u, &mut point).unwrap();
                close(&point, &curve.eval(u).unwrap());
                for k in [2, 0, 1, 2] {
                    let mut out = vec![0.0; 3 * (k + 1)];
                    ders.eval_ders_into(u, k, Side::Right, &mut out).unwrap();
                    close(&out, &curve.eval_ders(u, k).unwrap());
                }
            }
        }
    }
}

#[test]
fn repeated_knot_switches_sides_and_spans() {
    let knots = [0., 0., 0., 0., 0.5, 0.5, 0.5, 1., 1., 1., 1.];
    let curve = fixture(3, knots.to_vec(), true);
    let mut basis = BasisWorkspace::new(&knots, 3).unwrap();
    let mut eval = EvalWorkspace::new(&curve).unwrap();
    let mut ders = DerivWorkspace::new(&curve, 2).unwrap();
    let mut jet = [0.; 9];
    let left = curve.eval_ders_side(0.5, 2, Side::Left).unwrap();
    let right = curve.eval_ders(0.5, 2).unwrap();
    assert_ne!(&left[3..6], &right[3..6]);
    for side in [Side::Left, Side::Right, Side::Left] {
        ders.eval_ders_into(0.5, 2, side, &mut jet).unwrap();
        close(&jet, if side == Side::Left { &left } else { &right });
    }
    for (u, span) in [(0.25, 3), (0.5, 6), (0.75, 6), (0.125, 3)] {
        let mut rows = [0.; 12];
        assert_eq!(basis.ders_basis_funs_into(u, 2, &mut rows).unwrap(), span);
        close(&rows, &ders_basis_funs(span, u, 3, 2, &knots).unwrap());
        let mut point = [0.; 3];
        eval.eval_into(u, &mut point).unwrap();
        close(&point, &curve.eval(u).unwrap());
    }
}

#[test]
fn checked_inputs_and_exact_output_lengths() {
    for (knots, p) in [
        (&[][..], usize::MAX),
        (&[0., 1.], 1),
        (&[0., 0., 0., 0.], 1),
        (&[0., 0., 0.7, 0.6, 1., 1.], 1),
        (&[0., 0., f64::NAN, 1., 1.], 1),
        (&[0., 0., 0., 1., 1.], 1),
    ] {
        assert!(BasisWorkspace::new(knots, p).is_err());
    }
    let curve = fixture(3, generate_uniform(3, 4).unwrap(), true);
    let knots = curve.knots();
    assert!(BasisWorkspace::with_max_order(knots, 3, 1025).is_err());
    assert!(DerivWorkspace::new(&curve, 1025).is_err());
    let mut basis = BasisWorkspace::new(knots, 3).unwrap();
    let mut eval = EvalWorkspace::new(&curve).unwrap();
    let mut ders = DerivWorkspace::new(&curve, 2).unwrap();
    assert!(basis.ders_basis_funs_into(0.25, 4, &mut [0.; 20]).is_err());
    assert!(ders
        .eval_ders_into(0.25, 3, Side::Left, &mut [0.; 12])
        .is_err());
    for u in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
        assert!(basis.basis_funs_into(u, &mut [0.; 4]).is_err());
        assert!(basis.ders_basis_funs_into(u, 2, &mut [0.; 12]).is_err());
        assert!(eval.eval_into(u, &mut [0.; 3]).is_err());
        for side in [Side::Left, Side::Right] {
            assert!(ders.eval_ders_into(u, 2, side, &mut [0.; 9]).is_err());
        }
    }
    for delta in [0, 2] {
        let mut out = [42.; 13];
        assert!(basis.basis_funs_into(0.5, &mut out[..3 + delta]).is_err());
        assert!(basis
            .ders_basis_funs_into(0.5, 2, &mut out[..11 + delta])
            .is_err());
        assert!(eval.eval_into(0.5, &mut out[..2 + delta]).is_err());
        assert!(ders
            .eval_ders_into(0.5, 2, Side::Right, &mut out[..8 + delta])
            .is_err());
        assert_eq!(out, [42.; 13]);
    }
}

#[test]
fn degree_zero_and_orders_above_degree() {
    let mut basis = BasisWorkspace::with_max_order(&[0., 0.5, 1.], 0, 1024).unwrap();
    let mut out = [1.; 1025];
    assert_eq!(basis.ders_basis_funs_into(0.5, 1024, &mut out).unwrap(), 1);
    assert_eq!(out[0], 1.);
    assert_eq!(out[1..], [0.; 1024]);
    let curve =
        NurbsCurve::new(1, 1, vec![0., 1.], vec![0., 0., 1., 1.], Some(vec![1., 2.])).unwrap();
    let mut ders = DerivWorkspace::new(&curve, 3).unwrap();
    let mut jet = [0.; 4];
    ders.eval_ders_into(0.5, 3, Side::Right, &mut jet).unwrap();
    close(&jet, &[2. / 3., 8. / 9., -32. / 27., 64. / 27.]);
}

#[test]
fn extreme_scale_recovery_outside_allocation_gate() {
    let h = f64::from_bits(1 << 51);
    let knots = [0., 0., 0., h, h, h];
    let mut basis = BasisWorkspace::new(&knots, 2).unwrap();
    let mut out = [0.; 6];
    basis.ders_basis_funs_into(h / 2., 1, &mut out).unwrap();
    assert_eq!(out, [0.25, 0.5, 0.25, -1. / h, 0., 1. / h]);
    let h = 1e-310;
    let curve = NurbsCurve::new(1, 1, vec![0., h], vec![0., 0., h, h], None).unwrap();
    let mut ders = DerivWorkspace::new(&curve, 1).unwrap();
    let mut jet = [0.; 2];
    ders.eval_ders_into(h / 2., 1, Side::Right, &mut jet)
        .unwrap();
    assert_eq!(jet, [h / 2., 1.]);
}
