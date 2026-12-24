use rtgeomdl_core::{
    curve_eval_jvp, curve_eval_vjp, surface_eval_jvp, surface_eval_vjp, NurbsCurve, NurbsSurface,
    ParamMethod, SurfaceLsqDiffPlan,
};

use crate::{close, coord, parameter, weight};

pub fn check(data: &[u8]) {
    let params = [parameter(data, 0), 1.0 - parameter(data, 1)];
    let pts = [coord(data, 2), coord(data, 3)];
    let w = [weight(data, 4), weight(data, 5)];
    let kv = vec![0.0, 0.0, 1.0, 1.0];
    let curve = NurbsCurve::new(1, 1, pts.to_vec(), kv.clone(), Some(w.to_vec())).unwrap();
    let du = [0.5, -0.375];
    let dp = [-0.5, 0.25];
    let dw = [0.125, -0.25];
    let g = [1.25, -0.75];
    let mut expected = [0.0; 2];
    let mut grad_u = [0.0; 2];
    let mut grad_p = [0.0; 2];
    let mut grad_w = [0.0; 2];
    for (i, &t) in params.iter().enumerate() {
        let b = [1.0 - t, t];
        let den = b[0] * w[0] + b[1] * w[1];
        let blend = b[1] * w[1] / den;
        let value = pts[0] + blend * (pts[1] - pts[0]);
        close(&curve.eval(t).unwrap(), &[value], 2e-14);
        let tangent = (pts[1] - pts[0]) * w[0] * w[1] / den.powi(2);
        grad_u[i] = g[i] * tangent;
        expected[i] = du[i] * tangent;
        for j in 0..2 {
            let cp_factor = b[j] * w[j] / den;
            let w_factor = b[j] * (pts[j] - value) / den;
            expected[i] += dp[j] * cp_factor + dw[j] * w_factor;
            grad_p[j] += g[i] * cp_factor;
            grad_w[j] += g[i] * w_factor;
        }
    }
    let jvp = curve_eval_jvp(&curve, &params, Some(&du), Some(&dp), Some(&dw)).unwrap();
    let vjp = curve_eval_vjp(&curve, &params, &g).unwrap();
    close(&jvp, &expected, 2e-13);
    close(&vjp.grad_u, &grad_u, 2e-13);
    close(&vjp.grad_ctrlpts, &grad_p, 2e-13);
    close(&vjp.grad_weights.unwrap(), &grad_w, 2e-13);

    // Scalar S(u,v) = height * u*v, with independent paired samples.
    let height = coord(data, 6);
    let vs = [0.25, 0.75];
    let surf = NurbsSurface::new(
        1,
        1,
        2,
        2,
        1,
        vec![0.0, 0.0, 0.0, height],
        kv.clone(),
        kv,
        None,
    )
    .unwrap();
    let d_ctrl = [0.375, -0.625, 0.875, -0.125];
    let jvp = surface_eval_jvp(
        &surf,
        &params,
        &vs,
        Some(&du),
        Some(&dp),
        Some(&d_ctrl),
        None,
    )
    .unwrap();
    let vjp = surface_eval_vjp(&surf, &params, &vs, &g).unwrap();
    close(
        &jvp,
        &std::array::from_fn::<_, 2, _>(|i| {
            let (u, v) = (params[i], vs[i]);
            let [a, b, c, d] = d_ctrl;
            // Power-basis polynomial through the four control perturbations.
            let control_direction = a + (c - a) * u + (b - a) * v + (d - b - c + a) * u * v;
            height * (du[i] * v + dp[i] * u) + control_direction
        }),
        2e-13,
    );
    close(
        &vjp.grad_u,
        &[g[0] * height * vs[0], g[1] * height * vs[1]],
        2e-13,
    );
    close(
        &vjp.grad_v,
        &[g[0] * height * params[0], g[1] * height * params[1]],
        2e-13,
    );
    let mut grad = [0.0; 4];
    for ((u, v), seed) in params.into_iter().zip(vs).zip(g) {
        let b = [(1.0 - u) * (1.0 - v), (1.0 - u) * v, u * (1.0 - v), u * v];
        for i in 0..4 {
            grad[i] += seed * b[i];
        }
    }
    close(&vjp.grad_ctrlpts, &grad, 2e-13);
    assert!(vjp.grad_weights.is_none());

    check_surface_fit(data);
}

fn check_surface_fit(data: &[u8]) {
    let us = [0.0, 0.5, 1.0];
    let vs = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
    let knots = [0.0, 0.0, 1.0, 1.0];
    let height = coord(data, 7);
    let grid: Vec<_> = us
        .iter()
        .flat_map(|&u| vs.iter().map(move |&v| u + 2.0 * v + height * u * v))
        .collect();
    let (plan, surface) = SurfaceLsqDiffPlan::from_grid(
        &grid,
        3,
        4,
        1,
        1,
        1,
        2,
        2,
        ParamMethod::Uniform,
        false,
        0.0,
        Some(&us),
        Some(&vs),
        Some(&knots),
        Some(&knots),
    )
    .unwrap();
    let expected = [0.0, 2.0, 1.0, 3.0 + height];
    close(surface.ctrlpts(), &expected, 2e-13);
    close(&plan.solve(&grid, 1).unwrap(), &expected, 2e-13);

    // For each axis A = [1-t, t]. Inverting the two exact 2x2 Gram
    // matrices gives the rows of (A^T A)^-1 A^T at t. The full cotangent
    // is the tensor product of those rows applied to this asymmetric seed.
    let seed = [[1.0, -2.0], [3.0, 0.5]];
    let mut expected = Vec::new();
    for u in us {
        let a = [5.0 / 6.0 - u, u - 1.0 / 6.0];
        for v in vs {
            let b = [0.7 - 0.9 * v, 0.9 * v - 0.2];
            expected.push(
                a[0] * (b[0] * seed[0][0] + b[1] * seed[0][1])
                    + a[1] * (b[0] * seed[1][0] + b[1] * seed[1][1]),
            );
        }
    }
    close(
        &plan.vjp(&[1.0, -2.0, 3.0, 0.5], 1).unwrap(),
        &expected,
        2e-13,
    );
}
