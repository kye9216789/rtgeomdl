#![no_main]

use libfuzzer_sys::fuzz_target;
use rtgeomdl_core::NurbsSurface;

fn read_f64_vec(bytes: &[u8], count: usize) -> (Vec<f64>, &[u8]) {
    let take = (count * 8).min(bytes.len() - (bytes.len() % 8));
    let mut out = Vec::with_capacity(take / 8);
    for chunk in bytes[..take].chunks_exact(8) {
        out.push(f64::from_le_bytes(chunk.try_into().unwrap()));
    }
    (out, &bytes[take..])
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 6 {
        return;
    }
    let deg_u = (data[0] as usize) % 4;
    let deg_v = (data[1] as usize) % 4;
    let nu = (data[2] as usize) % 6;
    let nv = (data[3] as usize) % 6;
    let dim = (data[4] as usize) % 4;
    let rational = (data[5] & 1) != 0;
    let rest = &data[6..];

    let n_ctrl = nu.saturating_mul(nv);
    let (ctrlpts, rest) = read_f64_vec(rest, n_ctrl.saturating_mul(dim.max(1)));
    let (ku, rest) = read_f64_vec(rest, nu + deg_u + 1);
    let (kv, rest) = read_f64_vec(rest, nv + deg_v + 1);
    let (weights, rest) = if rational {
        let (w, r) = read_f64_vec(rest, n_ctrl);
        (Some(w), r)
    } else {
        (None, rest)
    };
    let (extra, _) = read_f64_vec(rest, 3);
    let u = extra.first().copied().unwrap_or(0.5);
    let v = extra.get(1).copied().unwrap_or(0.5);

    if let Ok(surf) = NurbsSurface::new(deg_u, deg_v, nu, nv, dim, ctrlpts, ku, kv, weights) {
        let (u0, u1) = surf.domain_u();
        let (v0, v1) = surf.domain_v();
        let um = 0.5 * (u0 + u1);
        let vm = 0.5 * (v0 + v1);
        let _ = surf.eval(u, v);
        let _ = surf.eval(um, vm);
        let _ = surf.eval_grid(&[u0, um, u1], &[v0, vm, v1]);
        let _ = surf.eval_ders(um, vm, 2);
        let _ = surf.basis_matrix_csr(&[u0, um, u1], &[v0, vm, v1], 1, 1, true);
        let _ = surf.tessellate_uniform(4, 4);
        let _ = surf.tessellate_adaptive(u.abs(), 2);
        let target: Vec<f64> = (0..surf.dim()).map(|_| u).collect();
        let _ = surf.project_point(&target, None);
    }
});
