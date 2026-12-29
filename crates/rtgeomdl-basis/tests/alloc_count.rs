use rtgeomdl_basis::{basis_matrix_csr, generate_uniform, BasisWorkspace};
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
fn csc_writer_reuses_storage() {
    let matrix = basis_matrix_csr(&generate_uniform(3, 7).unwrap(), 3, &PARAMS, 0).unwrap();
    let mut values = vec![0.0; matrix.data.len()];
    let mut rows = vec![0; values.len()];
    let mut colptr = vec![0; matrix.ncols + 1];
    let mut cursor = vec![0; matrix.ncols];
    assert_no_allocations(|| {
        black_box(black_box(&matrix).as_csr_slices());
        black_box(&matrix)
            .write_csc_into(&mut values, &mut rows, &mut colptr, &mut cursor)
            .unwrap();
        black_box((&values, &rows, &colptr));
    });
}
