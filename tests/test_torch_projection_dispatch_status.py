"""Exercise the native convergence guard alongside the screened device solve."""
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ops = pytest.importorskip("rtgeomdl.torch.ops_project_fit")


@pytest.fixture(params=["cpu", "cuda"])
def device(request, monkeypatch):
    if request.param == "cpu":
        monkeypatch.setattr(ops, "_projection_device", lambda _: True)
    elif not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def solve(distance, x, p, w, **kw):
    degree = p.shape[-2] - 1
    k = [0.] * (degree + 1) + [1.] * (degree + 1)
    if distance:
        return ops.project_curve_distance(x, p, k, degree, w, squared=True, **kw)
    return ops.project_curve(x, p, k, degree, w, **kw)[1][..., 0]


@pytest.mark.parametrize("distance", [True, False])
def test_device_diagnostics_use_saved_solution(device, distance):
    x, p, w = [
        torch.tensor(a, device=device, dtype=torch.float64, requires_grad=True)
        for a in ([[[.5, .5]], [[1., .5]]], [[0., 0.], [2., 0.]], [1., 2.])
    ]
    with patch.object(ops, "_host_project_curve_forward", side_effect=AssertionError), \
         patch.object(ops, "_host_project_curve_backward", wraps=ops._host_project_curve_backward) as host:
        y = solve(distance, x, p, w)
        with torch.no_grad():
            x.fill_(10.)
            p.zero_()
            w.fill_(3.)
        grad = torch.autograd.grad(y.sum(), x, retain_graph=True)[0]
        ref = [0., 1.] if distance else [1., 0.]
        torch.testing.assert_close(grad, x.new_tensor(ref).expand_as(x))
        assert host.call_count == 0
        with pytest.raises(ValueError, match="non-finite"):
            torch.autograd.grad(y, x, torch.full_like(y, float("nan")), retain_graph=True)
        assert host.call_count == 1
        saved = host.call_args.args
        np.testing.assert_array_equal(saved[0], [[[.5, .5]], [[1., .5]]])
        np.testing.assert_array_equal(saved[1], [[0., 0.], [2., 0.]])
        np.testing.assert_array_equal(saved[2], [1., 2.])
        np.testing.assert_allclose(saved[3], [[1 / 7], [1 / 3]], rtol=1e-14)
        torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], grad)
        assert host.call_count == 1


@pytest.mark.parametrize("distance", [True, False])
def test_delegated_mixed_convergence(device, distance):
    x, p, w = [
        torch.tensor(a, device=device, dtype=torch.float64, requires_grad=True)
        for a in ([[-1., -.2], [.55, .25]], [[0., 0.], [1., 1.5], [2., 0.]], [1., 2., 1.])
    ]
    with patch.object(ops, "_host_project_curve_forward", wraps=ops._host_project_curve_forward) as host:
        y = solve(distance, x, p, w, init_u=[.2, .92], max_iter=1)
        assert host.call_count == 1
        np.testing.assert_array_equal(host.call_args.kwargs["converged_out"], [True, False])
    grad = torch.autograd.grad(y[0], x, retain_graph=True)[0]
    torch.testing.assert_close(grad[0], 2 * x[0] if distance else torch.zeros_like(x[0]))
    torch.testing.assert_close(grad[1], torch.zeros_like(x[1]))
    with pytest.raises(RuntimeError, match=r"did not converge.*row 1.*init_u.*max_iter"):
        torch.autograd.grad(y[1], x)


def test_finite_seed_nonfinite_distance_derivative(device):
    # Squared distance at height 2 has derivative 4, outside FP64 for this seed.
    x = torch.tensor([[.5, 2.]], device=device, dtype=torch.float64, requires_grad=True)
    p = x.new_tensor([[0., 0.], [2., 0.]])
    with patch.object(ops, "_host_project_curve_forward", side_effect=AssertionError):
        y = solve(True, x, p, None)
        with pytest.raises(ValueError, match="non-finite.*grad_targets"):
            torch.autograd.grad(y, x, torch.full_like(y, 2.**1023))
