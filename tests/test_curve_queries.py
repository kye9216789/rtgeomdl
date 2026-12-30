import math

import numpy as np
import pytest
from scipy.interpolate import BSpline

import rtgeomdl as rt

torch = pytest.importorskip("torch")
api = pytest.importorskip("rtgeomdl.torch")
prepare_curve_knots = api._dynamic_curve.prepare_curve_knots


def _homogeneous(x, p, w, k, degree, order):
    w = np.ones(len(p)) if w is None else w
    spline = BSpline(k, np.column_stack((p * w[:, None], w)), degree)
    jets = [spline(x, nu=j) for j in range(min(order, degree) + 1)]
    values = []
    for j in range(order + 1):
        a = jets[j][:, :-1].copy() if j <= degree else np.zeros_like(values[0])
        for i in range(1, min(j, degree) + 1):
            a -= math.comb(j, i) * jets[i][:, -1:] * values[j - i]
        values.append(a / jets[0][:, -1:])
    return np.stack(values, axis=-2)


def _cases(degree, rational, per_curve, layout, dtype):
    rng = np.random.default_rng(7900 + degree)
    n = degree + 4
    prefix, q = [((2,), 4), ((3,), 1), ((2, 3), 4)][layout]
    u_prefix = (2,) if layout == 0 else (2, 3)
    x = rng.uniform(0.03, 0.97, (*u_prefix, q))
    p = rng.uniform(-1.0, 1.0, (*prefix, n, 2))
    w = rng.uniform(0.75, 1.25, (prefix[-1], n)) if rational else None
    inner = np.array([[0.2, 0.48, 0.72], [0.25, 0.59, 0.78], [0.17, 0.39, 0.61]])[: prefix[-1]]
    k = np.pad(inner, ((0, 0), (degree + 1, degree + 1)), constant_values=(0.0, 1.0))
    return tuple(
        None if a is None else torch.tensor(a, dtype=dtype) for a in (x, p, w, k if per_curve else k[0])
    )


def _references(inputs, degree):
    x, p, w, k = (None if t is None else t.double().numpy() for t in inputs)
    prefix = x.shape[:-1]
    p = np.broadcast_to(p, (*prefix, *p.shape[-2:]))
    k = np.broadcast_to(k, (*prefix, k.shape[-1]))
    if w is not None:
        w = np.broadcast_to(w, (*prefix, w.shape[-1]))
    scipy, rust = [], []
    for idx in np.ndindex(prefix):
        wi = None if w is None else w[idx]
        scipy.append(_homogeneous(x[idx], p[idx], wi, k[idx], degree, 3))
        curve = rt.NurbsCurve(degree, p[idx], k[idx], wi)
        rust.append(curve.eval_ders_batch(x[idx], 3))
    return [np.stack(ref).reshape(*x.shape, 4, 2) for ref in (scipy, rust)]


@pytest.mark.parametrize("degree", range(1, 6))
@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("per_curve", [False, True])
@pytest.mark.parametrize("layout", range(3))
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_trajectory_references(degree, rational, per_curve, layout, dtype):
    inputs = _cases(degree, rational, per_curve, layout, dtype)
    x, p, w, k = inputs
    refs = _references(inputs, degree)
    for order in range(4):
        actual = api.eval_curve_ders(x, p, k, degree, order, w)
        assert actual.shape == (*x.shape, order + 1, 2)
        assert actual.dtype == dtype
        for ref in refs:
            for j in range(order + 1):
                eps = np.finfo(actual.numpy().dtype).eps
                np.testing.assert_allclose(
                    actual[..., j, :],
                    ref[..., j, :],
                    atol=32 * eps * (degree / 0.17) ** j,
                    rtol=64 * eps,
                )
    torch.testing.assert_close(api.eval_curve(x, p, k, degree, w), actual[..., 0, :])


def test_linear_quotient_and_invariances():
    x = torch.tensor([[0.125, 0.375, 0.75]], dtype=torch.double)
    p = x.new_tensor([[2.0], [5.0]])
    w = x.new_tensor([1.0, 2.0])
    k = x.new_tensor([0.0, 0.0, 1.0, 1.0])
    ref = [(2 + 8 * x) / (1 + x)]
    for j in range(1, 6):
        ref.append(6 * math.factorial(j) * (-1) ** (j - 1) / (1 + x) ** (j + 1))
    y = api.eval_curve_ders(x, p, k, 1, 5, w)
    torch.testing.assert_close(y[..., 0], torch.stack(ref, -1))
    shifted = api.eval_curve_ders(x, p + 1024, k, 1, 5, w * 2.0**400)
    shifted[..., 0, :] -= 1024
    torch.testing.assert_close(shifted, y)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("rational", [True, False])
def test_partition_and_joint_hessian(rational, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x = torch.tensor([[0.18], [0.71]], dtype=torch.double, device=device, requires_grad=True)
    p = x.new_tensor([[0.1], [0.8], [-0.4], [0.3]], requires_grad=True)
    w = x.new_tensor([0.9, 1.0, 1.2, 0.85], requires_grad=True) if rational else None
    k = x.new_tensor([[0.0, 0.0, 0.0, t, 1.0, 1.0, 1.0] for t in [0.36, 0.57]])
    plan = prepare_curve_knots(k, 2, dtype=x.dtype)
    basis = api.eval_curve_ders(x, torch.eye(4, dtype=x.dtype, device=device), plan, 2, 3, w)
    torch.testing.assert_close(basis.sum(-1), x.new_tensor([1.0, 0.0, 0.0, 0.0]).expand(2, 1, 4))

    def jets(x, p, w=None):
        return api.eval_curve_ders(x, p, plan, 2, 2, w)

    inputs = (x, p, w) if rational else (x, p)
    assert torch.autograd.gradcheck(jets, inputs)
    assert torch.autograd.gradgradcheck(
        jets, inputs, grad_outputs=torch.cos(jets(*inputs).detach()).requires_grad_()
    )
    dx = torch.autograd.grad(jets(*inputs).sum(), x, create_graph=True)[0]
    mixed = torch.autograd.grad(dx.sum(), inputs)
    step = torch.finfo(x.dtype).eps ** (1 / 3)
    plus = torch.autograd.grad(jets(x + step, *inputs[1:]).sum(), inputs)
    minus = torch.autograd.grad(jets(x - step, *inputs[1:]).sum(), inputs)
    for component, hi, lo in zip(mixed, plus, minus, strict=True):
        assert component.abs().max() > 0
        torch.testing.assert_close(component, (hi - lo) / (2 * step), atol=1.0e-8, rtol=1.0e-7)


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_resident_fullgraph(device):
    from torch.utils._python_dispatch import TorchDispatchMode

    class ResidentOnly(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            assert func != torch.ops.aten._local_scalar_dense.default
            if func == torch.ops.aten._to_copy.default:
                assert kwargs.get("device", args[0].device).type == args[0].device.type
            return func(*args, **kwargs)

    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x, p, w, k = (t.to(device) for t in _cases(3, True, True, 1, torch.float32))
    plan = prepare_curve_knots(k[0], 3, dtype=x.dtype)

    def trajectories(u, p, w, k):
        return api.eval_curve_ders(u, p, k, 3, 2, w), api.eval_curve(u, p, plan, 3, w)

    graphs = []

    def capture(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(trajectories, fullgraph=True, backend=capture)
    for tensor in (x, p, w):
        tensor.requires_grad_()
    with ResidentOnly():
        eager = trajectories(x, p, w, k)
        torch.autograd.grad(sum(y.sum() for y in eager), (x, p, w))
    for u in (x, 1 - x):
        actual = compiled(u, p, w, k)
        expected = (
            api.eval_curve_ders(u.cpu(), p.cpu(), k.cpu(), 3, 2, w.cpu()),
            api.eval_curve(u.cpu(), p.cpu(), k[0].cpu(), 3, w.cpu()),
        )
        for y, ref in zip(actual, expected, strict=True):
            torch.testing.assert_close(y.cpu(), ref, atol=2e-4, rtol=2e-5)
        grads = torch.autograd.grad(sum(y.sum() for y in actual), (u, p, w))
        refs = torch.autograd.grad(sum(y.sum() for y in expected), (u, p, w))
        for g, ref in zip(grads, refs, strict=True):
            torch.testing.assert_close(g, ref, atol=5.0e-4, rtol=5.0e-5)
    assert len(graphs) == 1
    assert all(op not in graphs[0].code for op in (".item(", ".cpu(", "_local_scalar_dense"))
