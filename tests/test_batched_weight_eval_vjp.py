import json
import os
import subprocess
import sys

import numpy as np
import pytest

import rtgeomdl
from rtgeomdl import (
    NurbsCurve,
    NurbsSurface,
    curve_eval_ders_vjp,
    curve_eval_ders_vjp_batch,
    curve_eval_vjp,
    curve_eval_vjp_batch,
    eval_ders_curves_batch,
    eval_surfaces_batch,
    eval_surfaces_grid_batch,
    generate_uniform_knots,
    surface_eval_grid_vjp,
    surface_eval_grid_vjp_batch,
    surface_eval_vjp,
    surface_eval_vjp_batch,
)


def _make_curve_batch(rng: np.random.Generator, batch: int, n_ctrl: int, dim: int, deg: int):
    knots = generate_uniform_knots(deg, n_ctrl)
    ctrlpts = rng.normal(size=(batch, n_ctrl, dim)).astype(np.float64)
    w_shared = np.exp(rng.uniform(-0.7, 0.7, size=(n_ctrl,))).astype(np.float64)
    w_batch = np.exp(rng.uniform(-0.7, 0.7, size=(batch, n_ctrl))).astype(np.float64)
    return knots, ctrlpts, w_shared, w_batch


def _make_surface_batch(
    rng: np.random.Generator, batch: int, nu: int, nv: int, dim: int, pu: int, pv: int
):
    ku = generate_uniform_knots(pu, nu)
    kv = generate_uniform_knots(pv, nv)
    ctrlpts = rng.normal(size=(batch, nu, nv, dim)).astype(np.float64)
    w_shared = np.exp(rng.uniform(-0.7, 0.7, size=(nu, nv))).astype(np.float64)
    w_batch = np.exp(rng.uniform(-0.7, 0.7, size=(batch, nu, nv))).astype(np.float64)
    return ku, kv, ctrlpts, w_shared, w_batch


@pytest.mark.parametrize("w_mode", ["none", "shared", "per_curve"])
@pytest.mark.parametrize("batch", [1, 6])
def test_curve_eval_vjp_batch_and_ders_parity(w_mode: str, batch: int):
    rng = np.random.default_rng(13601)
    deg, n_ctrl, dim, m = 3, 9, 4, 21
    knots, ctrlpts, w_shared, w_batch = _make_curve_batch(rng, batch, n_ctrl, dim, deg)
    params = np.linspace(0.0, 1.0, m, dtype=np.float64)
    weights = None if w_mode == "none" else (w_shared if w_mode == "shared" else w_batch)

    g_eval = rng.normal(size=(batch, m, dim)).astype(np.float64)
    vjp = curve_eval_vjp_batch(knots, deg, ctrlpts, params, g_eval, weights=weights)
    assert vjp.grad_u.shape == (m,)
    assert vjp.grad_ctrlpts.shape == (batch, n_ctrl, dim)
    assert not vjp.grad_u.flags.writeable
    assert not vjp.grad_ctrlpts.flags.writeable

    ref_gu = np.zeros(m, dtype=np.float64)
    ref_gp = np.zeros_like(ctrlpts)
    ref_gw = (
        None
        if w_mode == "none"
        else np.zeros((n_ctrl,) if w_mode == "shared" else (batch, n_ctrl), dtype=np.float64)
    )
    for b in range(batch):
        wb = None if w_mode == "none" else (w_shared if w_mode == "shared" else w_batch[b])
        crv = NurbsCurve(deg, ctrlpts[b], knots, wb)
        r = curve_eval_vjp(crv, params, g_eval[b])
        ref_gu += r.grad_u
        ref_gp[b] = r.grad_ctrlpts
        if w_mode == "shared":
            ref_gw += r.grad_weights
        elif w_mode == "per_curve":
            ref_gw[b] = r.grad_weights

    np.testing.assert_allclose(vjp.grad_u, ref_gu, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vjp.grad_ctrlpts, ref_gp, rtol=1e-12, atol=1e-12)
    if w_mode == "none":
        assert vjp.grad_weights is None
    else:
        assert vjp.grad_weights is not None
        assert not vjp.grad_weights.flags.writeable
        assert vjp.grad_weights.shape == ref_gw.shape
        np.testing.assert_allclose(vjp.grad_weights, ref_gw, rtol=1e-12, atol=1e-12)

    for order in (0, 1, 2, 4):
        g_ders = rng.normal(size=(batch, m, order + 1, dim)).astype(np.float64)
        dvjp = curve_eval_ders_vjp_batch(
            knots, deg, ctrlpts, params, order, g_ders, weights=weights
        )
        d_gu = np.zeros(m, dtype=np.float64)
        d_gp = np.zeros_like(ctrlpts)
        d_gw = None if ref_gw is None else np.zeros_like(ref_gw)
        for b in range(batch):
            wb = None if w_mode == "none" else (w_shared if w_mode == "shared" else w_batch[b])
            crv = NurbsCurve(deg, ctrlpts[b], knots, wb)
            r = curve_eval_ders_vjp(crv, params, order, g_ders[b])
            d_gu += r.grad_u
            d_gp[b] = r.grad_ctrlpts
            if w_mode == "shared":
                d_gw += r.grad_weights
            elif w_mode == "per_curve":
                d_gw[b] = r.grad_weights
        np.testing.assert_allclose(dvjp.grad_u, d_gu, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(dvjp.grad_ctrlpts, d_gp, rtol=1e-11, atol=1e-11)
        if w_mode == "none":
            assert dvjp.grad_weights is None
        else:
            assert dvjp.grad_weights is not None
            assert dvjp.grad_weights.shape == d_gw.shape
            np.testing.assert_allclose(dvjp.grad_weights, d_gw, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("w_mode", ["none", "shared", "per_surface"])
@pytest.mark.parametrize("batch", [1, 5])
def test_surface_batch_eval_and_vjp_parity(w_mode: str, batch: int):
    rng = np.random.default_rng(13602)
    pu, pv, nu, nv, dim = 2, 3, 6, 7, 3
    ku, kv, ctrlpts, w_shared, w_batch = _make_surface_batch(rng, batch, nu, nv, dim, pu, pv)
    us = np.linspace(0.0, 1.0, 11, dtype=np.float64)
    vs = np.linspace(0.0, 1.0, 11, dtype=np.float64) ** 1.15
    vs_grid = np.linspace(0.0, 1.0, 9, dtype=np.float64)
    weights = None if w_mode == "none" else (w_shared if w_mode == "shared" else w_batch)

    pts = eval_surfaces_batch(ku, kv, pu, pv, ctrlpts, us, vs, weights=weights)
    grid = eval_surfaces_grid_batch(ku, kv, pu, pv, ctrlpts, us, vs_grid, weights=weights)
    assert pts.shape == (batch, len(us), dim)
    assert grid.shape == (batch, len(us), len(vs_grid), dim)

    g_pts = rng.normal(size=pts.shape).astype(np.float64)
    g_grid = rng.normal(size=grid.shape).astype(np.float64)
    vp = surface_eval_vjp_batch(ku, kv, pu, pv, ctrlpts, us, vs, g_pts, weights=weights)
    vg = surface_eval_grid_vjp_batch(ku, kv, pu, pv, ctrlpts, us, vs_grid, g_grid, weights=weights)

    ref_pts = np.zeros_like(pts)
    ref_grid = np.zeros_like(grid)
    ref_pu = np.zeros_like(us)
    ref_pv = np.zeros_like(vs)
    ref_pp = np.zeros_like(ctrlpts)
    ref_pw = (
        None
        if w_mode == "none"
        else np.zeros((nu, nv) if w_mode == "shared" else (batch, nu, nv), dtype=np.float64)
    )
    ref_gu = np.zeros_like(us)
    ref_gv = np.zeros_like(vs_grid)
    ref_gp = np.zeros_like(ctrlpts)
    ref_gw = None if ref_pw is None else np.zeros_like(ref_pw)

    for b in range(batch):
        wb = None if w_mode == "none" else (w_shared if w_mode == "shared" else w_batch[b])
        s = NurbsSurface(pu, pv, ctrlpts[b], ku, kv, wb)
        ref_pts[b] = s.eval_batch(us, vs)
        ref_grid[b] = s.eval_grid(us, vs_grid)
        rp = surface_eval_vjp(s, us, vs, g_pts[b])
        ref_pu += rp.grad_u
        ref_pv += rp.grad_v
        ref_pp[b] = rp.grad_ctrlpts
        rg = surface_eval_grid_vjp(s, us, vs_grid, g_grid[b])
        ref_gu += rg.grad_u
        ref_gv += rg.grad_v
        ref_gp[b] = rg.grad_ctrlpts
        if w_mode == "shared":
            ref_pw += rp.grad_weights
            ref_gw += rg.grad_weights
        elif w_mode == "per_surface":
            ref_pw[b] = rp.grad_weights
            ref_gw[b] = rg.grad_weights

    np.testing.assert_allclose(pts, ref_pts, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(grid, ref_grid, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(vp.grad_u, ref_pu, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vp.grad_v, ref_pv, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vp.grad_ctrlpts, ref_pp, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vg.grad_u, ref_gu, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vg.grad_v, ref_gv, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vg.grad_ctrlpts, ref_gp, rtol=1e-12, atol=1e-12)
    if w_mode == "none":
        assert vp.grad_weights is None
        assert vg.grad_weights is None
    else:
        assert vp.grad_weights is not None and vg.grad_weights is not None
        assert vp.grad_weights.shape == ref_pw.shape
        assert vg.grad_weights.shape == ref_gw.shape
        np.testing.assert_allclose(vp.grad_weights, ref_pw, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(vg.grad_weights, ref_gw, rtol=1e-12, atol=1e-12)


def test_batched_empty_extreme_scales_and_validation_errors():
    deg, n_ctrl, dim = 3, 6, 3
    knots = generate_uniform_knots(deg, n_ctrl)
    params = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    w_sh = np.ones((n_ctrl,), dtype=np.float64)

    res0 = curve_eval_vjp_batch(
        knots,
        deg,
        np.empty((0, n_ctrl, dim)),
        params,
        np.empty((0, 5, dim)),
        weights=np.empty((0, n_ctrl)),
    )
    assert res0.grad_u.shape == (5,)
    assert res0.grad_ctrlpts.shape == (0, n_ctrl, dim)
    assert res0.grad_weights is not None and res0.grad_weights.shape == (0, n_ctrl)

    res0_sh = curve_eval_vjp_batch(
        knots, deg, np.empty((0, n_ctrl, dim)), params, np.empty((0, 5, dim)), weights=w_sh
    )
    assert res0_sh.grad_weights is not None and res0_sh.grad_weights.shape == (n_ctrl,)

    res_m0 = curve_eval_ders_vjp_batch(
        knots,
        deg,
        np.ones((2, n_ctrl, dim)),
        np.empty((0,), dtype=np.float64),
        2,
        np.empty((2, 0, 3, dim)),
        weights=np.ones((2, n_ctrl)),
    )
    assert res_m0.grad_u.shape == (0,)
    assert res_m0.grad_ctrlpts.shape == (2, n_ctrl, dim)
    assert res_m0.grad_weights is not None and res_m0.grad_weights.shape == (2, n_ctrl)

    cp_huge = np.full((2, n_ctrl, dim), 1e300, dtype=np.float64)
    cp_huge[:, :, 0] += np.arange(n_ctrl, dtype=np.float64) * 1e290
    w_huge = np.full((2, n_ctrl), 1e10, dtype=np.float64)
    g_tiny = np.full((2, 5, dim), 1e-290, dtype=np.float64)
    v_huge = curve_eval_vjp_batch(knots, deg, cp_huge, params, g_tiny, weights=w_huge)
    assert np.all(np.isfinite(v_huge.grad_u))
    assert np.all(np.isfinite(v_huge.grad_ctrlpts))
    assert v_huge.grad_weights is not None and np.all(np.isfinite(v_huge.grad_weights))

    pu, pv, nu, nv = 2, 2, 4, 4
    ku = generate_uniform_knots(pu, nu)
    kv = generate_uniform_knots(pv, nv)
    cp_s_huge = np.full((2, nu, nv, dim), 1e300, dtype=np.float64)
    w_s_huge = np.full((2, nu, nv), 1e10, dtype=np.float64)
    pts_s = eval_surfaces_batch(ku, kv, pu, pv, cp_s_huge, params, params, weights=w_s_huge)
    grid_s = eval_surfaces_grid_batch(ku, kv, pu, pv, cp_s_huge, params, params, weights=w_s_huge)
    assert np.all(np.isfinite(pts_s))
    assert np.all(np.isfinite(grid_s))
    np.testing.assert_allclose(pts_s, 1e300, rtol=1e-14)
    np.testing.assert_allclose(grid_s, 1e300, rtol=1e-14)

    with pytest.raises(ValueError):
        eval_surfaces_batch(
            ku, kv, pu, pv, np.ones((2, nu, nv, dim))[::1, :, :, ::-1], params, params
        )
    with pytest.raises(ValueError):
        curve_eval_vjp_batch(
            knots, deg, np.ones((2, n_ctrl, dim)), params, np.ones((2, 4, dim))
        )
    with pytest.raises(rtgeomdl.NurbsError):
        surface_eval_grid_vjp_batch(
            ku,
            kv,
            pu,
            pv,
            np.ones((2, nu, nv, dim)),
            params,
            params,
            np.ones((2, 5, 5, dim)),
            weights=-np.ones((2, nu, nv)),
        )


def test_batched_vjp_bitwise_thread_determinism():
    script = """
import json
import os

thread_env = {
    name: os.environ.get(name) for name in
    ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
}

import numpy as np
import rtgeomdl as rg
from scipy.interpolate import BSpline

rng = np.random.default_rng(777)
B, n_ctrl, dim = 64, 12, 3
deg = 3
knots = rg.generate_uniform_knots(deg, n_ctrl)
cp = rng.normal(size=(B, n_ctrl, dim))
w_b = np.exp(rng.uniform(-0.5, 0.5, size=(B, n_ctrl)))
w_s = w_b[0].copy()

def threshold_samples(work_per_sample):
    # These calls have one tile. The batched point VJPs estimate work as
    # B * (64 + samples * support * per-basis cost).
    threshold = 240_000
    first_parallel = (threshold - 64 * B + B * work_per_sample - 1) // (B * work_per_sample)
    return first_parallel - 1, first_parallel

def reference(basis, basis_derivatives, controls, weights, cotangents):
    weighted_basis = basis * weights.ravel()
    controls_flat = controls.reshape(len(controls), weights.size, -1)
    mass = weighted_basis.sum(axis=-1)
    fractions = weighted_basis / mass[:, None]
    foot = np.einsum("mn,bnd->bmd", fractions, controls_flat)
    residual = controls_flat[:, None, :, :] - foot[:, :, None, :]
    contracted = np.einsum("bmnd,bmd->bmn", residual, cotangents)
    du = [
        np.einsum("mn,bmn->m", derivative * weights.ravel() / mass[:, None], contracted)
        for derivative in basis_derivatives
    ]
    dc = np.einsum("mn,bmd->bnd", fractions, cotangents)
    dw = np.einsum("mn,bmn->n", basis / mass[:, None], contracted)
    return (*du, dc.reshape(controls.shape), dw.reshape(weights.shape))

def check(actual, expected):
    for a, e in zip(actual, expected, strict=True):
        assert a.shape == e.shape
        np.testing.assert_allclose(a, e, atol=1e-11, rtol=1e-12, equal_nan=False)

curve_basis = BSpline(knots, np.eye(n_ctrl), deg)
arrays = []
for n_samples in threshold_samples((deg + 1) * (dim + 3)):
    u = np.linspace(0.0, 1.0, n_samples)
    g_c = rng.normal(size=(B, n_samples, dim))
    vc = rg.curve_eval_vjp_batch(knots, deg, cp, u, g_c, weights=w_s)
    got = (vc.grad_u, vc.grad_ctrlpts, vc.grad_weights)
    check(got, reference(curve_basis(u), [curve_basis(u, nu=1)], cp, w_s, g_c))
    arrays.extend(got)
g_d = rng.normal(size=(B, u.size, 3, dim))
vd = rg.curve_eval_ders_vjp_batch(knots, deg, cp, u, 2, g_d, weights=w_b)

pu, pv, nu, nv = 3, 3, 6, 6
ku = rg.generate_uniform_knots(pu, nu)
kv = rg.generate_uniform_knots(pv, nv)
scp = rng.normal(size=(B, nu, nv, dim))
sw_b = np.exp(rng.uniform(-0.5, 0.5, size=(B, nu, nv)))
sw_s = sw_b[0].copy()
us = np.linspace(0.0, 1.0, 16)
vs = np.linspace(0.0, 1.0, 16)
g_sg = rng.normal(size=(B, 16, 16, dim))

sp = rg.eval_surfaces_batch(ku, kv, pu, pv, scp, us, vs, weights=sw_b)
sg = rg.eval_surfaces_grid_batch(ku, kv, pu, pv, scp, us, vs, weights=sw_b)
vsg = rg.surface_eval_grid_vjp_batch(ku, kv, pu, pv, scp, us, vs, g_sg, weights=sw_s)

def tensor_basis(u, v):
    return np.einsum("mi,mj->mij", u, v).reshape(len(u), nu * nv)

bu = BSpline(ku, np.eye(nu), pu)
bv = BSpline(kv, np.eye(nv), pv)
for n_samples in threshold_samples((pu + 1) * (pv + 1) * (dim + 4)):
    u_pts = np.linspace(0.0, 1.0, n_samples)
    v_pts = rng.permutation(u_pts)
    g_sp = rng.normal(size=(B, n_samples, dim))
    vsp = rg.surface_eval_vjp_batch(ku, kv, pu, pv, scp, u_pts, v_pts, g_sp, weights=sw_s)
    got = (vsp.grad_u, vsp.grad_v, vsp.grad_ctrlpts, vsp.grad_weights)
    u_basis, v_basis = bu(u_pts), bv(v_pts)
    expected = reference(
        tensor_basis(u_basis, v_basis),
        [tensor_basis(bu(u_pts, nu=1), v_basis), tensor_basis(u_basis, bv(v_pts, nu=1))],
        scp, sw_s, g_sp,
    )
    check(got, expected)
    arrays.extend(got)

import hashlib
h = hashlib.sha256()
for arr in (
    *arrays,
    vd.grad_u, vd.grad_ctrlpts, vd.grad_weights,
    sp, sg,
    vsg.grad_u, vsg.grad_v, vsg.grad_ctrlpts, vsg.grad_weights,
):
    h.update(np.ascontiguousarray(arr).tobytes())
print(json.dumps({"environment": thread_env, "digest": h.hexdigest()}))
"""
    digests = []
    for threads in ("1", "2", "4", "8"):
        expected_env = {
            "RAYON_NUM_THREADS": threads,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
        }
        out = subprocess.check_output(
            [sys.executable, "-c", script], env={**os.environ, **expected_env}, text=True, timeout=60,
        )
        result = json.loads(out)
        assert result["environment"] == expected_env
        digests.append(result["digest"])
    # The digest verifies reproducibility under these settings. Native planner
    # coverage belongs to the feature-enabled Rust tests.
    assert len(set(digests)) == 1, f"Non-deterministic across thread settings: {digests}"


def test_batched_weight_r1_extreme_scale_translation_and_error_regressions():
    rng = np.random.default_rng(4201)

    knots_lin = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    cp_tiny = np.array([[[1e-300], [3e-300]]], dtype=np.float64)
    w_mod = np.array([[1e-30, 3e-30]], dtype=np.float64)
    vjp_tiny = curve_eval_vjp_batch(
        knots_lin, 1, cp_tiny, np.array([0.5]), np.array([[[1e300]]]), weights=w_mod
    )
    np.testing.assert_allclose(vjp_tiny.grad_u, [1.5], rtol=1e-13)
    np.testing.assert_allclose(vjp_tiny.grad_weights, [[-3.75e29, 1.25e29]], rtol=1e-13)
    assert abs(float(np.sum(w_mod[0] * vjp_tiny.grad_weights[0]))) < 1e-13

    ku2 = np.array([0.0, 0.0, 0.5, 1.0, 1.0], dtype=np.float64)
    kv2 = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    scp_tiny = np.full((1, 3, 2, 1), 1e-100, dtype=np.float64)
    sw_mixed = np.full((1, 3, 2), 1e-250, dtype=np.float64)
    sw_mixed[0, 0, 0] = 1.0
    sb = eval_surfaces_batch(
        ku2, kv2, 1, 1, scp_tiny, np.array([0.75]), np.array([0.5]), weights=sw_mixed
    )
    sg = eval_surfaces_grid_batch(
        ku2, kv2, 1, 1, scp_tiny, np.array([0.75]), np.array([0.5]), weights=sw_mixed
    )
    np.testing.assert_allclose(sb, 1e-100, rtol=1e-14)
    np.testing.assert_allclose(sg, 1e-100, rtol=1e-14)

    ku = kv = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0], dtype=np.float64)
    cp_sub = rng.uniform(-1.0, 1.0, (1, 4, 4, 3)) * 1e-300
    w_sub = np.full((1, 4, 4), 1e-25, dtype=np.float64)
    us = np.array([0.25, 0.5, 0.75])
    vs = np.array([0.2, 0.6, 0.8])
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    uf = np.ascontiguousarray(uu.ravel())
    vf = np.ascontiguousarray(vv.ravel())
    gh = rng.uniform(-1.0, 1.0, (1, 3, 3, 3))
    eg = eval_surfaces_grid_batch(ku, kv, 2, 2, cp_sub, us, vs, weights=w_sub)
    ep = eval_surfaces_batch(ku, kv, 2, 2, cp_sub, uf, vf, weights=w_sub).reshape(1, 3, 3, 3)
    s_single = NurbsSurface(2, 2, cp_sub[0], ku, kv, w_sub[0])
    np.testing.assert_allclose(eg, ep, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(s_single.eval_grid(us, vs), ep[0], rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(
        s_single.eval_batch(uf, vf).reshape(3, 3, 3), ep[0], rtol=1e-13, atol=0.0
    )
    assert np.max(np.abs(eg)) > 1e-301
    rgv = surface_eval_grid_vjp_batch(ku, kv, 2, 2, cp_sub, us, vs, gh, weights=w_sub)
    rpv = surface_eval_vjp_batch(
        ku, kv, 2, 2, cp_sub, uf, vf, np.ascontiguousarray(gh.reshape(1, 9, 3)), weights=w_sub
    )
    np.testing.assert_allclose(rgv.grad_u, rpv.grad_u.reshape(3, 3).sum(axis=1), rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(rgv.grad_v, rpv.grad_v.reshape(3, 3).sum(axis=0), rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(rgv.grad_weights, rpv.grad_weights, rtol=1e-12, atol=0.0)

    pu, pv, nu, nv = 3, 3, 5, 5
    ku3 = generate_uniform_knots(pu, nu)
    kv3 = generate_uniform_knots(pv, nv)
    base_cp = rng.uniform(0.0, 1.0, size=(2, nu, nv, 3))
    sw = np.exp(rng.uniform(-0.4, 0.4, size=(2, nu, nv)))
    us3 = np.array([0.15, 0.5, 0.85])
    vs3 = np.array([0.25, 0.75])
    gg = rng.normal(size=(2, 3, 2, 3))
    cp12 = base_cp + 1e12
    g12 = surface_eval_grid_vjp_batch(ku3, kv3, pu, pv, cp12, us3, vs3, gg, weights=sw)
    ref12 = surface_eval_grid_vjp_batch(
        ku3, kv3, pu, pv, cp12 - cp12[:, :1, :1, :], us3, vs3, gg, weights=sw
    )
    np.testing.assert_array_equal(g12.grad_weights, ref12.grad_weights)
    g16 = surface_eval_grid_vjp_batch(
        ku3, kv3, pu, pv, np.full_like(base_cp, 1e16), us3, vs3, gg, weights=sw
    )
    assert np.all(g16.grad_weights == 0.0)
    assert np.all(g16.grad_u == 0.0) and np.all(g16.grad_v == 0.0)
    r20 = surface_eval_grid_vjp_batch(
        ku3, kv3, pu, pv, 1e20 + base_cp, us3, vs3, np.full((2, 3, 2, 3), 1e300), weights=sw
    )
    assert np.all(np.isfinite(r20.grad_weights)) and np.all(np.isfinite(r20.grad_u))

    cp_c = np.full((1, 4, 4, 3), 1e90, dtype=np.float64)
    r_ca = surface_eval_grid_vjp_batch(
        ku, kv, 2, 2, cp_c, us, vs, np.full((1, 3, 3, 3), 1e300), weights=np.full((1, 4, 4), 1e30)
    )
    r_cb = surface_eval_grid_vjp_batch(
        ku, kv, 2, 2, cp_c, us, vs, np.full((1, 3, 3, 3), 1e220), weights=np.ones((1, 4, 4))
    )
    assert np.all(r_ca.grad_weights == 0.0) and np.all(r_cb.grad_weights == 0.0)

    kc3 = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    uc = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    cp_c12 = 1e12 + rng.uniform(0.0, 1.0, (1, 5, 3))
    cp_c0 = cp_c12 - cp_c12[0, 0]
    gc = rng.uniform(-1.0, 1.0, (1, 5, 3))
    gd2 = rng.uniform(-1.0, 1.0, (1, 5, 3, 3))
    np.testing.assert_array_equal(
        curve_eval_vjp_batch(kc3, 3, cp_c12, uc, gc).grad_u,
        curve_eval_vjp_batch(kc3, 3, cp_c0, uc, gc).grad_u,
    )
    np.testing.assert_array_equal(
        curve_eval_ders_vjp_batch(kc3, 3, cp_c12, uc, 2, gd2).grad_u,
        curve_eval_ders_vjp_batch(kc3, 3, cp_c0, uc, 2, gd2).grad_u,
    )

    g3 = np.zeros((1, 1, 4, 1), dtype=np.float64)
    g3[0, 0, 3, 0] = 1.0
    res_h = curve_eval_ders_vjp_batch(
        np.array([0.0, 0.0, 1e110, 1e110]),
        1,
        np.array([[[0.0], [1e300]]]),
        np.array([0.5e110]),
        3,
        g3,
        weights=np.array([[1.0, 2.0]]),
    )
    np.testing.assert_allclose(
        res_h.grad_weights, [[-5.530864197530864e-30, 2.765432098765432e-30]], rtol=1e-12
    )

    knots_q = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    cp_q = np.array([[[5.0], [5.0], [6.0]]], dtype=np.float64)
    w_q = np.array([[1e-200, 1e200, 1e-200]], dtype=np.float64)
    r0 = curve_eval_vjp_batch(knots_q, 2, cp_q, np.array([0.0]), np.array([[[1.0]]]), weights=w_q)
    r1 = curve_eval_ders_vjp_batch(
        knots_q, 2, cp_q, np.array([0.0]), 1, np.array([[[[1.0], [0.0]]]]), weights=w_q
    )
    np.testing.assert_array_equal(r0.grad_u, r1.grad_u)
    np.testing.assert_array_equal(r0.grad_weights, r1.grad_weights)

    g2_tiny = np.zeros((1, 1, 3, 1), dtype=np.float64)
    g2_tiny[0, 0, 2, 0] = 1e-50
    r4c = curve_eval_ders_vjp_batch(
        np.array([0.0, 0.0, 1e-200, 1e-200]),
        1,
        np.array([[[0.0], [1e-200]]]),
        np.array([0.5e-200]),
        2,
        g2_tiny,
        weights=np.array([[1.0, 1.0]]),
    )
    np.testing.assert_allclose(r4c.grad_weights, [[2e150, -2e150]], rtol=1e-12)
    r4c_nr = curve_eval_vjp_batch(
        np.array([0.0, 0.0, 1e200, 1e200]),
        1,
        np.array([[[0.0], [1e200]]]),
        np.array([0.5e200]),
        np.array([[[1e200]]]),
    )
    np.testing.assert_allclose(r4c_nr.grad_u, [1e200], rtol=1e-12)

    scp_max = np.array([[[[1.5e308], [1.5e308]], [[-1.5e308], [-1.5e308]]]], dtype=np.float64)
    sw_19 = np.full((1, 2, 2), 1.9, dtype=np.float64)
    np.testing.assert_allclose(
        eval_surfaces_batch(
            knots_lin, knots_lin, 1, 1, scp_max, np.array([0.01]), np.array([0.01]), weights=sw_19
        ),
        1.47e308,
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        eval_surfaces_grid_batch(
            knots_lin, knots_lin, 1, 1, scp_max, np.array([0.01]), np.array([0.01]), weights=sw_19
        ),
        1.47e308,
        rtol=1e-13,
    )

    cp300 = rng.uniform(-1.0, 1.0, (1, 5, 3)) * 1e300
    w10 = np.full((1, 5), 1e10, dtype=np.float64)
    g5 = rng.uniform(-1.0, 1.0, (1, 5, 3))
    c300 = NurbsCurve(3, cp300[0], kc3, w10[0])
    assert np.all(np.isfinite(curve_eval_vjp(c300, uc, g5[0]).grad_u))
    assert np.all(
        np.isfinite(curve_eval_ders_vjp(c300, uc, 2, np.ones((5, 3, 3)) * 1e-290).grad_u)
    )
    cp_s300 = rng.uniform(-1.0, 1.0, (4, 4, 3)) * 1e300
    w_s10 = np.full((4, 4), 1e10, dtype=np.float64)
    s300 = NurbsSurface(2, 2, cp_s300, ku, kv, w_s10)
    assert np.all(np.isfinite(surface_eval_vjp(s300, uf, vf, np.ones((9, 3)) * 1e-290).grad_u))
    assert np.all(
        np.isfinite(surface_eval_grid_vjp(s300, us, vs, np.ones((3, 3, 3)) * 1e-290).grad_u)
    )

    with pytest.raises(ValueError):
        curve_eval_vjp_batch(
            kc3, 3, np.zeros((2, 5, 3)), np.array([0.5]), np.zeros((2, 1, 3)), weights=np.ones(2)
        )


def test_r2_per_dim_order_decoupling_active_strip_and_high_n_binomial() -> None:
    knots_u = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    w_12 = np.array([[1.0, 2.0]], dtype=np.float64)
    u_mid = np.array([0.5], dtype=np.float64)

    r_1d = curve_eval_ders_vjp_batch(
        knots_u,
        1,
        np.array([[[0.0], [1e-170]]]),
        u_mid,
        1,
        np.array([[[[0.0], [1e170]]]]),
        weights=w_12,
    )
    r_2d = curve_eval_ders_vjp_batch(
        knots_u,
        1,
        np.array([[[0.0, 0.0], [1e-170, 1e170]]]),
        u_mid,
        1,
        np.array([[[[0.0, 0.0], [1e170, 0.0]]]]),
        weights=w_12,
    )
    np.testing.assert_allclose(r_2d.grad_u, r_1d.grad_u, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(r_2d.grad_weights, r_1d.grad_weights, rtol=1e-13, atol=0.0)

    cp_unit = np.array([[[0.0, 0.0], [1.0, 1.0]]], dtype=np.float64)
    r_z = curve_eval_ders_vjp_batch(
        knots_u,
        1,
        cp_unit,
        u_mid,
        1,
        np.array([[[[1e-170, 1e170], [0.0, 0.0]]]]),
        weights=w_12,
    )
    r_t = curve_eval_ders_vjp_batch(
        knots_u,
        1,
        cp_unit,
        u_mid,
        1,
        np.array([[[[1e-170, 1e170], [0.0, 1e-300]]]]),
        weights=w_12,
    )
    np.testing.assert_allclose(r_t.grad_ctrlpts[0, :, 0], r_z.grad_ctrlpts[0, :, 0], rtol=1e-13)

    knots_tiny = np.array([0.0, 0.0, 1e-200, 1e-200], dtype=np.float64)
    cp_tiny = np.array([[[0.0], [1e-200]]], dtype=np.float64)
    w_11 = np.array([[1.0, 1.0]], dtype=np.float64)
    u_tiny = np.array([0.5e-200], dtype=np.float64)
    g0 = np.array([[[[1.0], [0.0], [0.0]]]], dtype=np.float64)
    g2 = np.array([[[[0.0], [0.0], [1e-50]]]], dtype=np.float64)
    v0 = curve_eval_ders_vjp_batch(knots_tiny, 1, cp_tiny, u_tiny, 2, g0, weights=w_11)
    v2 = curve_eval_ders_vjp_batch(knots_tiny, 1, cp_tiny, u_tiny, 2, g2, weights=w_11)
    v02 = curve_eval_ders_vjp_batch(knots_tiny, 1, cp_tiny, u_tiny, 2, g0 + g2, weights=w_11)
    np.testing.assert_allclose(v02.grad_u, v0.grad_u + v2.grad_u, rtol=1e-13)
    np.testing.assert_allclose(v02.grad_ctrlpts, v0.grad_ctrlpts + v2.grad_ctrlpts, rtol=1e-13)
    np.testing.assert_allclose(v02.grad_weights, v0.grad_weights + v2.grad_weights, rtol=1e-13)

    pu, pv, nu, nv = 2, 2, 4, 6
    ku, kv = generate_uniform_knots(pu, nu), generate_uniform_knots(pv, nv)
    rng = np.random.default_rng(7)
    scp = rng.uniform(0.0, 1.0, size=(1, nu, nv, 3))
    scp[:, :, 0, :] = -1e16
    sw = np.exp(rng.uniform(-0.3, 0.3, size=(1, nu, nv)))
    us, vs = np.array([0.2]), np.array([0.9])
    g_s = rng.normal(size=(1, 1, 1, 3))

    pt_nr = surface_eval_vjp_batch(ku, kv, pu, pv, scp, us, vs, g_s.reshape(1, 1, 3))
    gr_nr = surface_eval_grid_vjp_batch(ku, kv, pu, pv, scp, us, vs, g_s)
    np.testing.assert_allclose(gr_nr.grad_u, pt_nr.grad_u, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gr_nr.grad_v, pt_nr.grad_v, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gr_nr.grad_ctrlpts, pt_nr.grad_ctrlpts, rtol=1e-13, atol=1e-13)

    pt_rat = surface_eval_vjp_batch(ku, kv, pu, pv, scp, us, vs, g_s.reshape(1, 1, 3), weights=sw)
    gr_rat = surface_eval_grid_vjp_batch(ku, kv, pu, pv, scp, us, vs, g_s, weights=sw)
    np.testing.assert_allclose(gr_rat.grad_u, pt_rat.grad_u, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gr_rat.grad_v, pt_rat.grad_v, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gr_rat.grad_weights, pt_rat.grad_weights, rtol=1e-13, atol=1e-13)

    vs_multi = np.array([0.1, 0.9])
    g_m = rng.normal(size=(1, 1, 2, 3))
    pt_m = surface_eval_vjp_batch(
        ku, kv, pu, pv, scp, np.array([0.2, 0.2]), vs_multi, g_m.reshape(1, 2, 3), weights=sw
    )
    gr_m = surface_eval_grid_vjp_batch(ku, kv, pu, pv, scp, us, vs_multi, g_m, weights=sw)
    np.testing.assert_allclose(gr_m.grad_u.sum(), pt_m.grad_u.sum(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gr_m.grad_v, pt_m.grad_v, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gr_m.grad_weights, pt_m.grad_weights, rtol=1e-12, atol=1e-12)

    cp_sub = np.array([[[0.0], [1e-180]]], dtype=np.float64)
    w_sub = np.array([[1e-250, 2e-250]], dtype=np.float64)
    r_pt = curve_eval_vjp_batch(knots_u, 1, cp_sub, u_mid, np.array([[[1e-180]]]), weights=w_sub)
    r_dr = curve_eval_ders_vjp_batch(
        knots_u, 1, cp_sub, u_mid, 1, np.array([[[[1e-180], [5e-324]]]]), weights=w_sub
    )
    np.testing.assert_allclose(r_pt.grad_weights, r_dr.grad_weights, rtol=1e-13, atol=0.0)

    knots_q = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    cp_sym = np.array([[[0.0], [1e180], [0.0]]], dtype=np.float64)
    w_sym = np.array([[1e250, 2e250, 1e250]], dtype=np.float64)
    r_sym = curve_eval_vjp_batch(knots_q, 2, cp_sym, u_mid, np.array([[[1e180]]]), weights=w_sym)
    r_sym_dr = curve_eval_ders_vjp_batch(
        knots_q, 2, cp_sym, u_mid, 1, np.array([[[[1e180], [5e-324]]]]), weights=w_sym
    )
    assert r_sym.grad_u[0] == 0.0
    np.testing.assert_allclose(r_sym.grad_weights, r_sym_dr.grad_weights, rtol=1e-13, atol=0.0)

    scp_sub = np.array([[[[0.0], [1e-180]], [[0.0], [1e-180]]]], dtype=np.float64)
    sw_sub = np.array([[[1e-250, 2e-250], [1e-250, 2e-250]]], dtype=np.float64)
    sp_sub = surface_eval_vjp_batch(
        knots_u, knots_u, 1, 1, scp_sub, u_mid, u_mid, np.array([[[1e-180]]]), weights=sw_sub
    )
    sg_sub = surface_eval_grid_vjp_batch(
        knots_u, knots_u, 1, 1, scp_sub, u_mid, u_mid, np.array([[[[1e-180]]]]), weights=sw_sub
    )
    np.testing.assert_allclose(sg_sub.grad_weights, sp_sub.grad_weights, rtol=1e-13, atol=0.0)
    assert np.max(np.abs(sp_sub.grad_weights)) > 1e-112

    p_hi, n_hi = 512, 513
    kc_hi = generate_uniform_knots(p_hi, n_hi)
    g_hi = np.zeros((1, 1, 1025, 1), dtype=np.float64)
    g_hi[0, 0, 1024, 0] = 1.0
    r_hi = curve_eval_ders_vjp_batch(
        kc_hi,
        p_hi,
        np.ones((1, n_hi, 1)),
        u_mid,
        1024,
        g_hi,
        weights=np.full((1, n_hi), 2.0),
    )
    assert r_hi.grad_u[0] == 0.0
    assert np.max(np.abs(r_hi.grad_ctrlpts)) == 0.0
    assert np.max(np.abs(r_hi.grad_weights)) == 0.0

    cp_ext = np.array([[[1.5e308], [-1.5e308], [1.5e308]]], dtype=np.float64)
    u_ext = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    g_ext = np.full((1, 5, 1), 1e-100, dtype=np.float64)
    r_ext_ref = curve_eval_ders_vjp_batch(
        knots_q,
        2,
        cp_ext,
        u_ext,
        1,
        np.concatenate([g_ext[:, :, None, :], np.zeros((1, 5, 1, 1))], axis=2),
        weights=np.ones((1, 3)),
    )
    r_ext_rat = curve_eval_vjp_batch(knots_q, 2, cp_ext, u_ext, g_ext, weights=np.ones((1, 3)))
    r_ext_nr = curve_eval_vjp_batch(knots_q, 2, cp_ext, u_ext, g_ext)
    np.testing.assert_allclose(r_ext_rat.grad_u, r_ext_ref.grad_u, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(r_ext_nr.grad_u, r_ext_ref.grad_u, rtol=1e-13, atol=0.0)
    scp_ext = np.broadcast_to(cp_ext[:, :, None, :], (1, 3, 3, 1)).copy()
    sr_ext = surface_eval_vjp_batch(
        knots_q, knots_q, 2, 2, scp_ext, u_ext, u_ext, g_ext, weights=np.ones((1, 3, 3))
    )
    sg_ext = surface_eval_grid_vjp_batch(
        knots_q,
        knots_q,
        2,
        2,
        scp_ext,
        u_ext,
        u_mid,
        np.full((1, 5, 1, 1), 1e-100),
        weights=np.ones((1, 3, 3)),
    )
    np.testing.assert_allclose(sr_ext.grad_u, r_ext_ref.grad_u, rtol=1e-13, atol=1e194)
    np.testing.assert_allclose(sg_ext.grad_u, r_ext_ref.grad_u, rtol=1e-13, atol=1e194)

    g_ext2 = np.full((1, 5, 3, 1), 1e-100, dtype=np.float64)
    r_ext2_rat = curve_eval_ders_vjp_batch(
        knots_q, 2, cp_ext, u_ext, 2, g_ext2, weights=np.ones((1, 3))
    )
    r_ext2_nr = curve_eval_ders_vjp_batch(knots_q, 2, cp_ext, u_ext, 2, g_ext2)
    np.testing.assert_allclose(r_ext2_nr.grad_u, r_ext2_rat.grad_u, rtol=1e-13, atol=0.0)

    knots_inf = np.array([0.0, 0.0, 0.0, 1e200, 1e200, 1e200], dtype=np.float64)
    u_inf = np.array([0.5e-108], dtype=np.float64)
    w_inf = np.array([[0.9, 1.5e308, 1.5e308]], dtype=np.float64)
    cp_inf = np.array([[[0.0, 0.0], [1.0, 0.0], [1.0, 1e170]]], dtype=np.float64)
    g_inf = np.array([[[1e40, 1e170]]], dtype=np.float64)
    ders_inf = eval_ders_curves_batch(knots_inf, 2, cp_inf, u_inf, 1, weights=w_inf)
    true_gu = float(np.dot(g_inf[0, 0], ders_inf[0, 0, 1]))
    res_c_inf = curve_eval_vjp_batch(knots_inf, 2, cp_inf, u_inf, g_inf, weights=w_inf)
    scp_inf = np.repeat(cp_inf[:, :, None, :], 2, axis=2)
    sw_inf = np.repeat(w_inf[:, :, None], 2, axis=2)
    res_sp_inf = surface_eval_vjp_batch(
        knots_inf, knots_u, 2, 1, scp_inf, u_inf, np.array([0.0]), g_inf, weights=sw_inf
    )
    res_sg_inf = surface_eval_grid_vjp_batch(
        knots_inf, knots_u, 2, 1, scp_inf, u_inf, np.array([0.0]), g_inf[:, :, None, :], weights=sw_inf
    )
    np.testing.assert_allclose(res_c_inf.grad_u, [true_gu], rtol=1e-12)
    np.testing.assert_allclose(res_sp_inf.grad_u, [true_gu], rtol=1e-12)
    np.testing.assert_allclose(res_sg_inf.grad_u, [true_gu], rtol=1e-12)

    kc10 = generate_uniform_knots(10, 11)
    cp10 = np.linspace(0.0, 1.0, 11, dtype=np.float64)[None, :, None]
    w10_u = np.full((1, 11), 2.0, dtype=np.float64)
    d10_batch = eval_ders_curves_batch(kc10, 10, cp10, np.array([0.37]), 1024, weights=w10_u)
    assert np.all(np.isfinite(d10_batch))
    np.testing.assert_allclose(d10_batch[0, 0, 0, 0], 0.37, rtol=1e-13)
    np.testing.assert_allclose(d10_batch[0, 0, 1, 0], 1.0, rtol=1e-12)
    assert np.max(np.abs(d10_batch[0, 0, 11:, 0])) == 0.0
    c10_single = NurbsCurve(10, cp10[0], kc10, w10_u[0])
    d10_single = c10_single.eval_ders(0.37, 1024)
    assert np.all(np.isfinite(d10_single))
    assert np.max(np.abs(d10_single[11:, 0])) == 0.0


@pytest.mark.parametrize("transpose", [False, True])
def test_underflowed_basis_vjp_preserves_tensor_and_weight_terms(transpose):
    k = np.repeat([0.0, 1.0], 3)
    l = np.repeat([0.0, 1.0], 2)
    u, v = np.array([1e-200]), np.array([0.25])
    cp = np.array([[[0.0], [0.0], [1e100]]])
    w = np.array([[1.0, 1.0, 1e200]])
    g = np.array([[[1e100]]])
    # N2 = 1e-400, W rounds to 1. The upstream gradient rescues
    # both the weight derivative and the control derivative.
    curve = curve_eval_vjp_batch(k, 2, cp, u, g, weights=w)
    np.testing.assert_allclose(curve.grad_u, [2e200], rtol=2e-14)
    np.testing.assert_allclose(curve.grad_ctrlpts[0, 2, 0], 1e-100, rtol=2e-14)
    np.testing.assert_allclose(curve.grad_weights[0, 2], 1e-200, rtol=2e-14)
    c = np.repeat(cp[:, :, None], 2, axis=2)
    weights = np.repeat(w[:, :, None], 2, axis=2)
    if transpose:
        c, weights = c.swapaxes(1, 2).copy(), weights.swapaxes(1, 2).copy()
        args = (l, k, 1, 2, c, v, u)
    else:
        args = (k, l, 2, 1, c, u, v)
    for result in (surface_eval_vjp_batch(*args, g, weights=weights),
                   surface_eval_grid_vjp_batch(*args, g[:, :, None], weights=weights)):
        np.testing.assert_allclose(result.grad_v if transpose else result.grad_u, [2e200], rtol=2e-14)
        index = (0, 1, 2) if transpose else (0, 2, 1)
        np.testing.assert_allclose(result.grad_ctrlpts[index], [2.5e-101], rtol=2e-14)
        np.testing.assert_allclose(result.grad_weights[index], 2.5e-201, rtol=2e-14)


@pytest.mark.parametrize("mode", ["polynomial", "unit", "nonuniform"])
def test_tensor_adjoint_keeps_normal_axis_products(mode):
    k = np.repeat([0.0, 1.0], 3)
    t = np.array([1e-100])
    cp = np.zeros((3, 3, 1))
    w = None if mode == "polynomial" else np.ones((3, 3))
    if mode == "nonuniform":
        w[0, 0], w[-1, -1] = 2, 1e200
    g = np.array([[1e300]])
    s = NurbsSurface(2, 2, cp, k, k, weights=w)
    expected = 5e99 if mode == "nonuniform" else 1e-100
    for result in (surface_eval_vjp(s, t, t, g), surface_eval_grid_vjp(s, t, t, g[None]),
                   surface_eval_vjp_batch(k, k, 2, 2, cp[None], t, t, g[None], weights=w),
                   surface_eval_grid_vjp_batch(k, k, 2, 2, cp[None], t, t, g[None, None], weights=w)):
        np.testing.assert_allclose(result.grad_ctrlpts.ravel()[-1], expected, rtol=2e-14)


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("other", [0.25, 1e-100, 1e-200])
def test_stationary_surface_tangent_independent_of_other_axis(transpose, rational, other):
    k = np.repeat([0.0, 1.0], 3)
    cp = np.broadcast_to(np.array([1., 1e100, 2.])[:, None, None], (3, 3, 1)).copy()
    u, v = np.array([0.5]), np.array([other])
    if transpose:
        u, v, cp = v, u, cp.swapaxes(0, 1).copy()
    w = np.ones((3, 3)) if rational else None
    s = NurbsSurface(2, 2, cp, k, k, weights=w)
    g = np.ones((1, 1))
    for result in (surface_eval_vjp(s, u, v, g), surface_eval_grid_vjp(s, u, v, g[None])):
        np.testing.assert_allclose(result.grad_v if transpose else result.grad_u, [1.0], rtol=2e-14)
        np.testing.assert_array_equal(result.grad_u if transpose else result.grad_v, [0.0])


@pytest.mark.parametrize("p,order,weight,g,expected", [
    (3, 1, None, 1e300, 3e-100), (4, 2, 1.0, 1e300, 1.2e-99), (3, 1, 1e300, 1e100, 3.0),
])
def test_curve_derivative_cotangent_before_rounding(p, order, weight, g, expected):
    k = np.repeat([0.0, 1.0], p + 1)
    cp = np.zeros((p + 1, 1))
    w = None if weight is None else np.array([1.] * p + [weight])
    u = np.array([1e-200])
    bar = np.zeros((1, order + 1, 1))
    bar[0, -1, 0] = g
    c = NurbsCurve(p, cp, k, weights=w)
    for result in (curve_eval_ders_vjp(c, u, order, bar),
                   curve_eval_ders_vjp_batch(k, p, cp[None], u, order, bar[None], weights=w)):
        np.testing.assert_allclose(result.grad_ctrlpts.ravel()[-1], expected, rtol=2e-14)


def test_scaled_derivative_vjp_weight_and_parameter_units():
    k = np.repeat([0., 1.], 4)
    cp = np.array([[0.], [0.], [0.], [1.]])
    w = np.array([1., 1., 1., 1e300])
    u = np.array([1e-200])
    bar = np.array([[[0.], [1e100]]])
    # C = w3*u^3 / (1 + (w3-1)*u^3). The correction to the
    # denominator is 1e-300, below one ulp of every reference here.
    c = NurbsCurve(3, cp, k, weights=w)
    for result in (curve_eval_ders_vjp(c, u, 1, bar),
                   curve_eval_ders_vjp_batch(k, 3, cp[None], u, 1, bar[None], weights=w)):
        np.testing.assert_allclose(result.grad_u, [6e200], rtol=2e-14)
        np.testing.assert_allclose(result.grad_weights.ravel()[[0, 3]], [-3., 3e-300], rtol=2e-14)


def test_dominant_weight_preserves_small_surface_residual():
    k = np.repeat([0.0, 1.0], 2)
    t = np.array([0.25])
    cp = np.zeros((2, 2, 1))
    cp[1, 1, 0] = 1.0
    w = np.array([[1., 1.], [1., 1e100]])
    s = NurbsSurface(1, 1, cp, k, k, weights=w)
    g = np.ones((1, 1))
    # S = w*u*v / (1 + (w-1)*u*v). Rounding S to 1 before
    # differentiation would erase the dominant corner's gradient.
    for r in (surface_eval_vjp(s, t, t, g), surface_eval_grid_vjp(s, t, t, g[None])):
        np.testing.assert_allclose(r.grad_u, [64e-100], rtol=2e-14)
        np.testing.assert_allclose(r.grad_v, [64e-100], rtol=2e-14)
        np.testing.assert_allclose(r.grad_weights[-1, -1], 15e-200, rtol=2e-14)


@pytest.mark.parametrize("peak", [1e17, 1e100])
def test_stationary_rational_curve_adjoints(peak):
    k = np.repeat([0., 1.], 3)
    u = np.array([0.25])
    cp = np.array([[1., .3], [peak, -.4], [2., 1.8]])
    w = np.array([1., 4., 9.])
    c = NurbsCurve(2, cp, k, weights=w)
    g = np.array([[1., 0.]])
    # R'(1/4) = [-8/7, 0, 8/7] independently of the controls.
    for r in (curve_eval_vjp(c, u, g),
              curve_eval_vjp_batch(k, 2, cp[None], u, g[None], weights=w)):
        np.testing.assert_allclose(r.grad_u, [8 / 7], rtol=2e-14)
    jet = np.array([[[1., 0.], [0., .125]]])
    for r in (curve_eval_ders_vjp(c, u, 1, jet),
              curve_eval_ders_vjp_batch(k, 2, cp[None], u, 1, jet[None], weights=w)):
        np.testing.assert_allclose(r.grad_u, [1.834013605442177], rtol=2e-14)


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("v", [0., .25, 1e-200])
def test_stationary_rational_tensor_adjoints(transpose, v):
    k = np.repeat([0., 1.], 3)
    cp = np.empty((3, 3, 2))
    cp[:, :, 0] = np.array([1., 1e100, 2.])[:, None]
    cp[:, :, 1] = [-1., 1., 4.]
    w = np.broadcast_to(np.array([1., 4., 9.])[:, None], (3, 3)).copy()
    u, t, g = np.array([.25]), np.array([v]), np.array([[1., 2.]])
    if transpose:
        cp, w, u, t = cp.swapaxes(0, 1).copy(), w.T.copy(), t, u
    s = NurbsSurface(2, 2, cp, k, k, weights=w)
    args = (k, k, 2, 2, cp[None], u, t)
    for r in (surface_eval_vjp(s, u, t, g), surface_eval_grid_vjp(s, u, t, g[None]),
              surface_eval_vjp_batch(*args, g[None], weights=w),
              surface_eval_grid_vjp_batch(*args, g[None, None], weights=w)):
        dx, dy = (r.grad_v, r.grad_u) if transpose else (r.grad_u, r.grad_v)
        np.testing.assert_allclose(dx, [8 / 7], rtol=2e-14)
        np.testing.assert_allclose(dy, [8 + 4 * v], rtol=2e-14)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("last", [1., 2.**25, 2.**26, 2.**27])
def test_endpoint_weight_adjoint_independent_of_position_cotangent(reverse, last):
    k = np.repeat([0., 1.], 3)
    u = np.array([0. if reverse else 1.])
    cp = np.array([[0.], [0.], [1.]])
    w = np.array([1., 1., last])
    expected = np.array([0., 2 / last, -2 / last**2])
    if reverse:
        cp, w, expected = cp[::-1].copy(), w[::-1].copy(), -expected[::-1]
    c = NurbsCurve(2, cp, k, weights=w)
    for position in (0., 1e18, 1e100):
        jet = np.array([[[position], [1.]]])
        for r in (curve_eval_ders_vjp(c, u, 1, jet),
                  curve_eval_ders_vjp_batch(k, 2, cp[None], u, 1, jet[None], weights=w)):
            np.testing.assert_allclose(r.grad_weights.ravel(), expected, rtol=2e-14)


def test_cancelling_end_controls_keep_middle_value_and_weight_adjoint():
    k = np.repeat([0., 1.], 3)
    cp = np.array([[1e100], [1.], [-1e100]])
    w = np.ones(3)
    curve = NurbsCurve(2, cp, k, weights=w)
    u = np.array([0.5])
    np.testing.assert_equal(curve.eval_ders(.5, 0)[0, 0], .5)
    np.testing.assert_equal(eval_ders_curves_batch(k, 2, cp[None], u, 0, weights=w).item(), .5)
    np.testing.assert_equal(curve_eval_vjp(curve, u, np.ones((1, 1))).grad_weights[1], .25)


@pytest.mark.parametrize("middle", [.1, 1., 2., 4., 10.])
def test_stationary_rational_peak_with_zero_neighbors(middle):
    k = np.repeat([0., 1.], 3)
    cp = np.array([[0.], [1e100], [0.]])
    w = np.array([1., middle, 9.])
    u, g = np.array([.25]), np.ones((1, 1))
    curve = NurbsCurve(2, cp, k, weights=w)
    surf = NurbsSurface(2, 2, np.repeat(cp[:, None], 3, axis=1), k, k,
                        weights=np.repeat(w[:, None], 3, axis=1))
    np.testing.assert_equal(curve.eval_ders(.25, 1)[1, 0], 0.)
    np.testing.assert_equal(eval_ders_curves_batch(k, 2, cp[None], u, 1, weights=w)[0, 0, 1, 0], 0.)
    np.testing.assert_equal(surface_eval_vjp(surf, u, np.array([.37]), g).grad_u, [0.])
    # The middle coefficient has its maximum at sqrt(w0)/(sqrt(w0)+sqrt(w2)).
    for result in (curve_eval_vjp(curve, u, g), surface_eval_vjp(surf, u, u, g),
                   surface_eval_grid_vjp(surf, u, u, g[None])):
        np.testing.assert_equal(result.grad_u, [0.])


@pytest.mark.parametrize("middle", [.1, .3, .7])
def test_non_dominant_stationary_coefficient_before_division(middle):
    k = np.repeat([0., 1.], 3)
    cp = np.array([[1.], [1e100], [2.]])
    w = np.array([1., middle, 9.])
    curve = NurbsCurve(2, cp, k, weights=w)
    u, g = np.array([.25]), np.ones((1, 1))
    expected = 8 / (3 + middle)
    for got in (curve.eval_ders(.25, 1)[1, 0],
                eval_ders_curves_batch(k, 2, cp[None], u, 1, weights=w)[0, 0, 1, 0],
                curve_eval_vjp(curve, u, g).grad_u[0]):
        np.testing.assert_allclose(got, expected, rtol=2e-14)


def test_tensor_transverse_cancellation_preserves_small_tangent():
    ku, kv = np.repeat([0., 1.], 2), np.repeat([0., 1.], 3)
    cp = np.array([[1e100, 1., -1e100], [1e100, 3., -1e100]])[:, :, None]
    s = NurbsSurface(1, 2, cp, ku, kv, weights=np.ones((2, 3)))
    u, v, g = np.array([.25]), np.array([.5]), np.ones((1, 1))
    # Transverse averages are 1/2 and 3/2.
    for r in (surface_eval_vjp(s, u, v, g), surface_eval_grid_vjp(s, u, v, g[None])):
        np.testing.assert_equal(r.grad_u, [1.])


@pytest.mark.parametrize("weights, order, expected", [
    ([1., 2., 4.], 2, -64 / 27),
    ([1., 2., 7.], 3, 32 / 3),
])
@pytest.mark.parametrize("peak", [1e33, 1e100])
def test_higher_stationary_rational_derivative(weights, order, expected, peak):
    # Differentiate the quadratic Bernstein quotient at 1/2. The last
    # coefficient vanishes before multiplication by the large control.
    k = np.repeat([0., 1.], 3)
    w = np.array(weights)
    cp = np.array([[1.], [2.], [peak]])
    u = np.array([.5])
    c = NurbsCurve(2, cp, k, weights=w)
    g = np.zeros((1, order, 1))
    g[0, -1, 0] = 1.
    for got in (c.eval_ders(.5, order)[order, 0],
                eval_ders_curves_batch(k, 2, cp[None], u, order, weights=w)[0, 0, order, 0],
                curve_eval_ders_vjp(c, u, order - 1, g).grad_u.item(),
                curve_eval_ders_vjp_batch(k, 2, cp[None], u, order - 1, g[None], weights=w).grad_u.item()):
        np.testing.assert_allclose(got, expected, rtol=2e-14)


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("v", [.37, np.nextafter(.37, 1.), 1e-200])
def test_transverse_weight_factor_cancels(transpose, v):
    k = np.repeat([0., 1.], 3)
    cp = np.repeat(np.array([1., 1e100, 2.])[:, None, None], 3, axis=1)
    w = np.outer([1., 4., 9.], [1.125, 2., .75])
    u, t = np.array([.25]), np.array([v])
    if transpose:
        cp, w, u, t = cp.swapaxes(0, 1).copy(), w.T.copy(), t, u
    s = NurbsSurface(2, 2, cp, k, k, weights=w)
    g = np.ones((1, 1))
    for r in (surface_eval_vjp(s, u, t, g), surface_eval_grid_vjp(s, u, t, g[None])):
        dx, dy = (r.grad_v, r.grad_u) if transpose else (r.grad_u, r.grad_v)
        np.testing.assert_allclose(dx, [8 / 7], rtol=2e-14)
        np.testing.assert_equal(dy, [0.])


def test_mixed_derivative_cotangent_cancellation():
    k = np.repeat([0., 1.], 4)
    cp = np.array([[0.], [2.], [5.], [10.]])
    g = np.array([[[1e100], [1.], [-1e100]]])
    c = NurbsCurve(3, cp, k, weights=np.ones(4))
    # First, second and third derivatives at the left endpoint are all 6.
    np.testing.assert_equal(curve_eval_ders_vjp(c, np.array([0.]), 2, g).grad_u, [6.])


@pytest.mark.parametrize("scale", [.1, .7, 1., 1e-250, 1e250])
@pytest.mark.parametrize("base", [0., 1.])
def test_stationary_second_derivative_weight_scale(scale, base):
    k = np.repeat([0., 1.], 3)
    w = scale * np.array([1., 2., 4.])
    cp = np.array([[base], [2 * base], [1e100]])
    c = NurbsCurve(2, cp, k, weights=w)
    u, g = np.array([.5]), np.array([[[0.], [1.]]])
    expected = -64 * base / 27
    for got in (c.eval_ders(.5, 2)[2, 0],
                eval_ders_curves_batch(k, 2, cp[None], u, 2, weights=w)[0, 0, 2, 0]):
        np.testing.assert_allclose(got, expected, rtol=2e-14)
    if scale == 1e-250:
        # The unit cotangent gives a weight gradient of order 1e350.
        with pytest.raises(rtgeomdl.NurbsError, match="grad_weights"):
            curve_eval_ders_vjp(c, u, 1, g)
        g *= 1e-100
    got = curve_eval_ders_vjp(c, u, 1, g).grad_u.item()
    np.testing.assert_allclose(got, expected * g[0, 1, 0], rtol=2e-14)


def test_almost_separable_weight_preserves_stationary_axis_only():
    k = np.repeat([0., 1.], 3)
    cp = np.repeat(np.array([1., 1e100, 2.])[:, None, None], 3, axis=1)
    w = np.outer([1., 4., 9.], [1.125, 2., .75])
    w[1, 0] = np.nextafter(w[1, 0], 0.)
    s = NurbsSurface(2, 2, cp, k, k, weights=w)
    u, v, g = np.array([.25]), np.array([.37]), np.ones((1, 1))
    # Perturbing the middle row cannot move its U maximum. Exact
    # binary-input Bernstein differentiation gives a nonzero V tangent.
    for r in (surface_eval_vjp(s, u, v, g), surface_eval_grid_vjp(s, u, v, g[None])):
        np.testing.assert_allclose(r.grad_u, [8 / 7], rtol=2e-14)
        np.testing.assert_allclose(r.grad_v, [4.7990629927906756e83], rtol=2e-14)


def test_sparse_coordinate_detection_tracks_unsorted_spans():
    k = np.repeat([0., 1., 2.], 3)
    cp = np.array([[1.], [2.], [3.], [0.], [0.], [1e100]])
    w = np.array([1., 1., 1., 1., 2., 4.])
    u = np.array([.25, 1.5, 1.5, .75, 1.5])
    got = eval_ders_curves_batch(k, 2, cp[None], u, 2, weights=w)
    np.testing.assert_equal(got[0, :, 2, 0], np.zeros(len(u)))
    np.testing.assert_equal(got[0, [0, 3], 1, 0], [2., 2.])


@pytest.mark.parametrize("width", [3., 7., .7])
@pytest.mark.parametrize("base", [0., 1.])
def test_stationary_derivative_in_physical_units(width, base):
    k = np.repeat([0., width], 3)
    cp = np.array([[base], [2 * base], [1e100]])
    w = np.array([1., 2., 4.])
    u = np.array([width / 2])
    g = np.array([[[0.], [1.]]])
    c = NurbsCurve(2, cp, k, weights=w)
    for got in (c.eval_ders(u[0], 2)[2, 0],
                eval_ders_curves_batch(k, 2, cp[None], u, 2, weights=w)[0, 0, 2, 0],
                curve_eval_ders_vjp(c, u, 1, g).grad_u.item(),
                curve_eval_ders_vjp_batch(k, 2, cp[None], u, 1, g[None], weights=w).grad_u.item()):
        np.testing.assert_allclose(got, -64 * base / (27 * width**2), rtol=2e-14)


@pytest.mark.parametrize("separable", [True, False])
def test_stationary_transverse_mass_in_physical_units(separable):
    v = float.fromhex("0x1.236789abcdef0p-1")
    hu, hv = (3., 7.) if separable else (1., 1.)
    ku, kv = np.repeat([0., hu], 3), np.repeat([0., hv], 3)
    cp = np.repeat(np.array([1., 1e100, 2.])[:, None, None], 3, axis=1)
    if separable:
        w = np.outer([1., 4., 9.], [1.125, 2., .75])
        middle = 4.
    else:
        # Affine Bernstein rows have transverse means 1, 2.5+2v and 9.
        w = np.array([[1., 1., 1.], [2.5, 3.5, 4.5], [9.-2*v, 10.-2*v, 11.-2*v]])
        middle = 2.5 + 2*v
    s = NurbsSurface(2, 2, cp, ku, kv, weights=w)
    u, t, g = np.array([hu / 4]), np.array([hv * v]), np.ones((1, 1))
    for r in (surface_eval_vjp(s, u, t, g), surface_eval_grid_vjp(s, u, t, g[None])):
        np.testing.assert_allclose(r.grad_u, [8 / ((3 + middle) * hu)], rtol=2e-14)


def test_offset_sparse_stationary_neighbor_is_not_clipped():
    origin = 2.**40
    u = np.nextafter(origin + 1.5, np.inf)
    t = (u - origin) / 3.
    cp = np.array([[0.], [0.], [1e100]])
    k = np.repeat([origin, origin + 3.], 3)
    w = np.array([1., 2., 4.])
    # Compute the small difference in original units before dividing.
    expected = 8e100 * (3 - 2 * (u - origin)) / (27 * (1 + t)**4)
    c = NurbsCurve(2, cp, k, weights=w)
    for got in (c.eval_ders(u, 2)[2, 0],
                eval_ders_curves_batch(k, 2, cp[None], np.array([u]), 2, weights=w)[0, 0, 2, 0]):
        np.testing.assert_allclose(got, expected, rtol=2e-14)


def test_wide_domain_jet_keeps_subnormals_and_recoverable_adjoint():
    # At zero, R2(t) = 4t^2/(1+t)^2 has second derivative 8 and
    # third derivative -48. A large cotangent recovers the latter
    # even after the physical forward derivative rounds to zero.
    h = 2.**538
    k = np.repeat([0., h], 3)
    w = np.array([1., 2., 4.])
    cp = np.array([[0.], [0.], [1.]])
    u = np.array([0.])
    c = NurbsCurve(2, cp, k, weights=w)
    for row in (c.eval_ders(0., 128)[:, 0],
                eval_ders_curves_batch(k, 2, cp[None], u, 128, weights=w)[0, 0, :, 0]):
        assert row[2] == np.ldexp(1., -1073)
        np.testing.assert_equal(row[3:], 0.)
    g = np.zeros((1, 129, 1))
    g[0, 2, 0] = 2.**900
    g[0, -1, 0] = 1.
    expected = np.ldexp(-48., 900 - 3 * 538)
    for r in (curve_eval_ders_vjp(c, u, 128, g),
              curve_eval_ders_vjp_batch(k, 2, cp[None], u, 128, g[None], weights=w)):
        np.testing.assert_equal(r.grad_u, [expected])


def test_high_order_quotient_does_not_reuse_rounded_subnormals():
    from fractions import Fraction
    from math import factorial

    h = 2.**17
    k = np.repeat([0., h], 3)
    cp = np.array([[0.], [0.], [2.**900]])
    w = np.array([1., 2., 4.])
    c = NurbsCurve(2, cp, k, weights=w)
    # At u=0 the order-j derivative is 4 A (-1)^j (j-1) j! / h^j.
    # Order 182 is about 0.336 of the smallest positive subnormal.
    expected = [float(Fraction((-1)**j * (j - 1) * factorial(j), 2**(17*j - 902)))
                for j in range(178, 184)]
    for row in (c.eval_ders(0., 183)[:, 0],
                eval_ders_curves_batch(k, 2, cp[None], np.zeros(1), 183, weights=w)[0, 0, :, 0]):
        np.testing.assert_array_equal(row[178:], expected)


@pytest.mark.parametrize("sign", [-1., 1.])
@pytest.mark.parametrize("exp", [53, 121, 360])
def test_subnormal_midpoint_uses_low_significand(sign, exp):
    from fractions import Fraction

    h = 2.**exp
    k = np.repeat([0., h], 3)
    w = np.array([1., 2., 4.])
    a = float(Fraction(2)**(3 * exp - 1075) / 48)
    for amp in (np.nextafter(a, 0.), a, np.nextafter(a, np.inf)):
        cp = np.array([[0.], [0.], [sign * amp]])
        curve = NurbsCurve(2, cp, k, weights=w)
        expected = float(-48 * Fraction(float(sign * amp)) / 2**(3 * exp))
        for got in (curve.eval_ders(0., 3)[3, 0],
                    eval_ders_curves_batch(k, 2, cp[None], np.zeros(1), 3, weights=w)[0, 0, 3, 0]):
            assert got.hex() == expected.hex()


def test_dense_pullback_respects_retained_jet_support():
    p = 8
    h = 2.**700
    rng = np.random.default_rng(149066)
    k = np.r_[[0.] * (p + 1), np.sort(rng.uniform(.15, .85, p + 3)), [1.] * (p + 1)] * h
    n = len(k) - p - 1
    cp = np.ones((1, n, 1))
    cp[0, n // 2, 0] = 1e30
    w = np.linspace(.75, 3., n)
    u = np.array([.37 * h])

    def pullback(order):
        g = np.ones((1, 1, order + 1, 1))
        return curve_eval_ders_vjp_batch(k, p, cp, u, order, g, weights=w)

    short, full = pullback(4), pullback(1024)
    for field in ("grad_ctrlpts", "grad_weights", "grad_u"):
        np.testing.assert_array_equal(getattr(short, field), getattr(full, field))


def test_affine_weight_denominator_high_order_jet():
    from fractions import Fraction
    from math import factorial

    s = Fraction(1, 2**20)
    w = np.array([1., float(1 + s / 2), float(1 + s)])
    cp = np.array([[0.], [0.], [1e30]])
    k = np.repeat([0., 1.], 3)
    curve = NurbsCurve(2, cp, k, weights=w)
    # C(u) = A (1+s) u^2 / (1+s*u).
    expected = [0., 0.] + [
        float(Fraction(1e30) * (1 + s) * (-s)**(i - 2) * factorial(i))
        for i in range(2, 65)
    ]
    for row in (curve.eval_ders(0., 64)[:, 0],
                eval_ders_curves_batch(k, 2, cp[None], np.zeros(1), 64, weights=w)[0, 0, :, 0]):
        np.testing.assert_allclose(row, expected, rtol=2e-15, atol=0.)


def test_equal_weights_pullback_keeps_twice_the_degree():
    k = np.repeat([0., 1.], 3)
    cp = np.array([[[0.], [0.], [1e100]]])
    g = np.zeros((1, 1, 129, 1))
    g[0, 0, [4, 128], 0] = 1.
    out = curve_eval_ders_vjp_batch(k, 2, cp, np.zeros(1), 128, g, weights=np.ones(3))
    # dC/dw_j = B_j (P_j - A u^2) has degree four even though C has degree two.
    np.testing.assert_array_equal(out.grad_ctrlpts, 0.)
    np.testing.assert_array_equal(out.grad_u, 0.)
    np.testing.assert_array_equal(out.grad_weights.ravel(), 1e100 * np.array([-24., 48., -24.]))


@pytest.mark.parametrize("sign", [-1., 1.])
@pytest.mark.parametrize("case", ["normal_boundary", "midpoint", "zero_midpoint"])
def test_physical_derivative_rounding_is_prefix_stable(sign, case):
    from fractions import Fraction as F
    from math import factorial

    if case == "normal_boundary":
        h, amp, j = 2.**17, float.fromhex("0x1.b5219f320c184p-568"), 34
        params = [h / 4]
    else:
        h = 2.**53
        amp, j = (2.**-920, 3) if case == "midpoint" else (2.**-969, 2)
        params = [0., np.nextafter(0., 1.), 2.**-80, 2.**-45]
    w = np.array([1., .75, .5] if case == "zero_midpoint" else [1., 2., 4.])
    cp = np.array([[0.], [0.], [sign * amp]])
    k = np.repeat([0., h], 3)
    curve = NurbsCurve(2, cp, k, weights=w)
    for u in params:
        t = F(float(u)) / F(h)
        if case == "zero_midpoint":
            exact = F(sign * amp) / (F(h)**2 * (1 - t / 2)**3)
        else:
            # t^2/(1+t)^2 = 1 - 2/(1+t) + 1/(1+t)^2.
            exact = (4 * F(sign * amp) * (-1)**j * factorial(j)
                     * (j - 1 - 2*t) / (F(h)**j * (1 + t)**(j + 2)))
        for order in (j, j + 1, j + 4):
            scalar = curve.eval_ders(u, order)[j, 0]
            batch = eval_ders_curves_batch(k, 2, cp[None], np.array([u]), order, weights=w)
            assert scalar.hex() == batch[0, 0, j, 0].hex() == float(exact).hex()


@pytest.mark.parametrize("dense", [False, True])
def test_affine_denominator_tail_does_not_amplify_basis_noise(dense):
    from fractions import Fraction as F
    from math import factorial

    p = 8
    k = np.repeat([0., 1.], p + 1)
    w = 1. + np.arange(p + 1) / 32768
    cp = np.full((p + 1, 1), 3. if dense else 0.)
    cp[-1] += 2.**20
    u = np.array([.37])
    curve = NurbsCurve(p, cp, k, weights=w)
    # Above degree p only the simple pole of t^p / (1+s*t) contributes.
    s = F(1, 4096)
    for j in (12, 16, 128):
        expected = float(2**20 * (1+s) * factorial(j) * (-s)**(j-p)
                         / (1+s*F(float(u[0])))**(j+1))
        for order in {j, 128}:
            batch = eval_ders_curves_batch(k, p, cp[None], u, order, weights=w)
            assert curve.eval_ders(u[0], order)[j, 0] == batch[0, 0, j, 0] == expected


@pytest.mark.parametrize("sign", [-1., 1.])
def test_polynomial_midpoint_matches_unit_weights(sign):
    h = 2.**53
    k = np.repeat([0., h], 4)
    cp = np.array([[0.], [0.], [sign * 2.**-970], [0.]])
    u = np.array([0., np.nextafter(0., 1.), 2.**-80])
    # C'' = 1.5 subnormal units times (1 - 3*u/h), up to the sign.
    expected = sign * np.nextafter(0., 1.) * np.array([2., 1., 1.])
    for w in (None, np.ones(4)):
        curve = NurbsCurve(3, cp, k, weights=w)
        batch = eval_ders_curves_batch(k, 3, cp[None], u, 2, weights=w)
        np.testing.assert_array_equal(batch[0, :, 2, 0], expected)
        np.testing.assert_array_equal([curve.eval_ders(t, 2)[2, 0] for t in u], expected)


@pytest.mark.parametrize("h", [2.**-700, 1e-160, 1., 2.**700])
@pytest.mark.parametrize("line", [False, True])
def test_refined_geometry_preserves_local_units(h, line):
    if line:
        cp, w = [[0., 0.], [1., 1.]], [1., 1. + 2.**-30]
        t, tangent, signed = .5, np.full(2, 1 / np.sqrt(2)), 0.
    else:
        # At t=1/4 the middle rational basis is stationary.
        cp, w = [[0., 0.], [0., 2.], [2., 0.]], [1., 4., 9.]
        t, tangent, signed = .25, np.array([1., 0.]), -8 / 3
    k = np.repeat([0., h], len(w))
    c = NurbsCurve(len(w) - 1, np.array(cp), k, weights=np.array(w))
    for method, batch, expected in (
        (c.tangent, c.tangent_batch, tangent),
        (c.curvature, c.curvature_batch, abs(signed)),
        (c.signed_curvature_2d, c.signed_curvature_2d_batch, signed),
    ):
        for got in (method(t*h), batch(np.array([t*h]))[0]):
            np.testing.assert_allclose(got, expected, rtol=2e-14, atol=2e-15)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_polynomial_prefix_at_smallest_normal(sign):
    from fractions import Fraction as F

    h = 2.**17
    k = np.repeat([0., h], 3)
    u = np.nextafter(h / 8, np.inf)
    amp = sign * float.fromhex("0x1.5555555555555p-1006")
    cp = np.array([[0.], [amp], [0.]])
    expected = float(2 * F(amp) * (1 - 2 * F(float(u)) / F(h)) / F(h))
    curve = NurbsCurve(2, cp, k)
    for order in (1, 2, 8):
        batch = eval_ders_curves_batch(k, 2, cp[None], np.array([u]), order)
        assert curve.eval_ders(u, order)[1, 0] == batch[0, 0, 1, 0] == expected
