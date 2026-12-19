#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use rtgeomdl_core::NurbsCurve;

fn read_f64_vec(bytes: &[u8], count: usize) -> (Vec<f64>, &[u8]) {
    let take = (count * 8).min(bytes.len() - (bytes.len() % 8));
    let mut out = Vec::with_capacity(take / 8);
    for chunk in bytes[..take].chunks_exact(8) {
        out.push(f64::from_le_bytes(chunk.try_into().unwrap()));
    }
    (out, &bytes[take..])
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 {
        return;
    }
    let degree = (data[0] as usize) % 7;
    let dim = (data[1] as usize) % 5;
    let n_ctrl = (data[2] as usize) % 10;
    let rational = (data[3] & 1) != 0;
    let rest = &data[4..];

    let (ctrlpts, rest) = read_f64_vec(rest, n_ctrl.saturating_mul(dim.max(1)));
    let (knots, rest) = read_f64_vec(rest, n_ctrl + degree + 1);
    let (weights, rest) = if rational {
        let (w, r) = read_f64_vec(rest, n_ctrl);
        (Some(w), r)
    } else {
        (None, rest)
    };
    let (extra, _) = read_f64_vec(rest, 3);
    let u = extra.first().copied().unwrap_or(0.5);

    if let Ok(curve) = NurbsCurve::new(degree, dim, ctrlpts, knots, weights) {
        let (u0, u1) = curve.domain();
        let u_mid = 0.5 * (u0 + u1);
        let _ = curve.eval(u);
        let _ = curve.eval(u_mid);
        let _ = curve.eval_ders(u_mid, 3);
        let _ = curve.insert_knot(u, 1);
        let _ = curve.remove_knot(u, 1, 1e-6);
        let _ = curve.elevate_degree(1);
        let _ = curve.basis_matrix_csr(&[u0, u_mid, u1], 1, true);
        let target: Vec<f64> = (0..curve.dim()).map(|_| u).collect();
        let _ = curve.project_point(&target, Some(u), None);
    }
});
