#![no_main]

use libfuzzer_sys::fuzz_target;
use rtgeomdl_core::{fit_rational_curve, RationalFitOptions};

fuzz_target!(|data: &[u8]| {
    let Some((&mode, data)) = data.split_first() else {
        return;
    };
    if mode & 1 != 0 {
        rtgeomdl_fuzz::fit::check(data);
        return;
    }
    if data.len() < 4 {
        return;
    }
    let dim = ((data[0] as usize) % 3) + 1;
    let degree = (data[1] as usize) % 5;
    let num_ctrlpts = (data[2] as usize) % 10;
    let n_pts = (data[3] as usize) % 24;
    let bytes = &data[4..];
    let take = (n_pts * dim * 8).min(bytes.len() - (bytes.len() % 8));
    let mut pts = Vec::with_capacity(take / 8);
    for chunk in bytes[..take].chunks_exact(8) {
        pts.push(f64::from_le_bytes(chunk.try_into().unwrap()));
    }
    let opts = RationalFitOptions {
        max_iter: 8,
        ..RationalFitOptions::default()
    };
    let _ = fit_rational_curve(&pts, dim, degree, num_ctrlpts, Some(opts), None, None, None);
});
