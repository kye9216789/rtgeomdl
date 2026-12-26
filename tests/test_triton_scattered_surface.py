"""Paired-row regression cases for the fixed and dynamic CUDA contractions."""

import numpy as np
import pytest
from scipy.interpolate import BSpline

torch = pytest.importorskip("torch")
from rtgeomdl.torch import _triton_scattered_surface as fused
from rtgeomdl.torch._dynamic_surface import _try_surface
from rtgeomdl.torch._kernels import _ScatteredSurfaceChunkedFwd

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def _rows(rng, n, degree, count, dtype):
    knots = np.r_[np.zeros(degree), np.linspace(0, 1, count-degree+1), np.ones(degree)]
    x = rng.random(n)
    x[:4] = [0., 1., .5, .5]
    csr = BSpline.design_matrix(x, knots, degree)
    return (torch.tensor(csr.data.reshape(n, -1), dtype=dtype),
            torch.tensor(csr.indices.reshape(n, -1), dtype=torch.long))


def _case(n, degree, dtype, weighted, nonfinite=False):
    rng = np.random.default_rng(264)
    a, i = _rows(rng, n, degree, 13, dtype)
    b, j = _rows(rng, n, 3, 17, dtype)
    p = torch.tensor(rng.normal(size=(2, 13, 17, 3)), dtype=dtype)
    w = torch.tensor(rng.uniform(.5, 2., (13, 17)), dtype=dtype) if weighted else None
    seed = torch.tensor(rng.normal(size=(2, n, 3)) / 8, dtype=dtype)
    if nonfinite:
        p[0, 0, 0, 0] = float("nan")
        p[0, -1, -1, 1] = float("inf")
        seed[0, 0, 2] = -float("inf")
        seed[0, 1, 0] = float("nan")
    return p, w, seed, (a, b, i, j)


def _evaluate(case, device, mode):
    p, w, seed, rows = case
    p = p.to(device).detach().requires_grad_()
    rows = tuple(t.to(device) for t in rows)
    a, b, i, j = rows
    if w is not None:
        w = w.to(device).detach().requires_grad_()
    inputs = (p,) if w is None else (p, w)
    if mode == "dynamic":
        out = fused.centered_scattered_surface_eval(p, w, a.double(), b.double(), i, j).to(p.dtype)
        with torch.no_grad():
            for x in inputs:
                x.add_(.25)
    else:
        field = p
        if w is not None:
            z = w.expand(p.shape[:-1]).unsqueeze(-1)
            field = torch.cat((p * z, z), -1)
        if mode == "fixed":
            out = fused.triton_scattered_surface_eval(field, *rows)
        else:
            ids = i.unsqueeze(-1) * p.shape[-2] + j.unsqueeze(-2)
            if mode == "chunked":
                out = _ScatteredSurfaceChunkedFwd.apply(field, a, b, ids)
            else:
                h = a.unsqueeze(-1) * b.unsqueeze(-2)
                out = (field.flatten(1, 2)[:, ids] * h[..., None]).sum((-2, -3))
        if w is not None:
            out = out[..., :-1] / out[..., -1:]
    return (out, *torch.autograd.grad(out, inputs, seed.to(device)))


@pytest.mark.parametrize("n,degree", [(500, 1), (1024, 3), (3333, 4), (16384, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_paired_vjp(n, degree, dtype, weighted, device):
    case = _case(n, degree, dtype, weighted)
    ref = _evaluate(case, "cpu", "chunked")
    if device == "cpu":
        assert not fused.can_use_triton_scattered_surface(case[0], degree+1, 4, n)
    else:
        assert fused.can_use_triton_scattered_surface(case[0].cuda(), degree+1, 4, n)
    for mode in (("fixed", "dynamic") if device == "cuda" else ("local",)):
        got = _evaluate(case, device, mode)
        tol = 1e-5 if dtype == torch.float32 else 1e-12
        for value, expected in zip(got, ref, strict=True):
            torch.testing.assert_close(value.cpu(), expected, atol=tol, rtol=tol)


@pytest.mark.requires_capability("cuda")
@cuda
@pytest.mark.parametrize("weighted", [False, True])
def test_fixed_local_nonfinite_masks(weighted):
    case = _case(501, 4, torch.float32, weighted, nonfinite=True)
    ref = _evaluate(case, "cpu", "chunked")
    got = _evaluate(case, "cuda", "fixed")
    assert torch.isfinite(got[0][1]).all()
    for value, expected in zip(got, ref, strict=True):
        torch.testing.assert_close(value.cpu(), expected, equal_nan=True, atol=1e-5, rtol=1e-5)


@pytest.mark.cuda_graph
@pytest.mark.requires_capability("cuda")
@cuda
@pytest.mark.parametrize("uv_grad", [False, True])
def test_captured_dynamic_replay(uv_grad, monkeypatch):
    k = np.array([0., 0., 1., 1.])
    u = torch.linspace(0, 1, 501, dtype=torch.double, device="cuda", requires_grad=uv_grad)
    v = u.detach().flip(0)
    p = u.new_tensor([[0., 1.], [2., 3.]])[..., None].requires_grad_()
    w = u.new_tensor([[1., 2.], [1., 2.]], requires_grad=True)
    calls = []
    launch = fused._launch

    def record(*args):
        calls.append(True)
        return launch(*args)

    def run():
        y = _try_surface(u, v, p, w, k, k, 1, 1)
        return y, *torch.autograd.grad(y.sum(), (p, w, u) if uv_grad else (p, w))

    monkeypatch.setattr(fused, "_launch", record)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        assert len(calls) == (0 if uv_grad else 2)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = run()
        with torch.no_grad():
            u.mul_(.5)
            v.mul_(.25)
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(actual[0][:, 0], 2*u + 2*v/(1+v))
    for value, expected in zip(actual, run(), strict=True):
        torch.testing.assert_close(value, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.requires_capability("cuda")
@cuda
def test_fixed_transpose_has_linear_pullback():
    p, _, seed, rows = _case(73, 3, torch.float64, False)
    x = p.cuda().requires_grad_()
    g = seed.cuda().requires_grad_()
    y = fused.triton_scattered_surface_eval(x, *(t.cuda() for t in rows))
    dp, = torch.autograd.grad(y, x, g, create_graph=True)
    dg, = torch.autograd.grad(dp, g, x.detach())
    torch.testing.assert_close(dg, y, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[
    cuda, pytest.mark.requires_capability("cuda"),
])])
@pytest.mark.parametrize("mode", ["fixed", "centered", "rational"])
def test_deterministic_switch_before_backward(device, mode, monkeypatch):
    case = _case(73, 3, torch.float64, mode == "rational")
    p, w, seed, rows = case
    expected = _evaluate(case, "cpu", "reference")
    inputs = tuple(t.to(device).requires_grad_() for t in (p, w) if t is not None)
    rows = tuple(t.to(device) for t in rows)
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(False)
        if device == "cpu":
            monkeypatch.setattr(fused, "_launch", lambda *args: expected[0].detach().clone())
        if mode == "fixed":
            y = fused.triton_scattered_surface_eval(inputs[0], *rows)
        else:
            y = fused.centered_scattered_surface_eval(
                inputs[0], inputs[1] if w is not None else None, *rows
            )
        torch.use_deterministic_algorithms(True)
        monkeypatch.setattr(fused, "_launch", lambda *args: pytest.fail("atomic backward"))
        monkeypatch.setattr(fused._Transpose, "apply", lambda *args: pytest.fail("atomic transpose"))
        g = seed.to(device).requires_grad_()
        grads = torch.autograd.grad(y, inputs, g, create_graph=mode == "fixed")
        for actual, want in zip(grads, expected[1:], strict=True):
            torch.testing.assert_close(actual.cpu(), want, atol=1e-13, rtol=1e-13)
        if mode == "fixed":
            pull, = torch.autograd.grad(grads[0], g, inputs[0].detach())
            torch.testing.assert_close(pull.cpu(), expected[0], atol=1e-13, rtol=1e-13)
    finally:
        torch.set_deterministic_debug_mode(previous)


def test_deterministic_rational_backward_rejects_float32():
    p, w, seed, rows = _case(8, 2, torch.float32, True)
    with pytest.raises(TypeError, match="float64"):
        fused._deterministic_rational_backward(p, w.expand(p.shape[:-1]), rows, seed)
