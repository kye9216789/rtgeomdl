"""Public mixed cubic calls must preserve original indices and cotangents."""

from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ops = pytest.importorskip("rtgeomdl.torch.ops_project_fit")


@pytest.fixture(params=["cpu", "cuda"])
def device(request, monkeypatch):
    if request.param == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
    else:
        monkeypatch.setattr(ops, "_projection_device", lambda _: True)
    return request.param


def inputs(n, device):
    k = np.r_[[0.0] * 4, 0.25, 0.5, [1.0] * 4]
    p = np.column_stack((np.arange(6.0), [255.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    w = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.0])
    x = np.tile([4.21, 0.25], (1024, 1))
    x[1::2][:n] = [5.0, 0.0]
    if n == 513:
        x[0] = [5.0, 0.0]
    return k, tuple(
        torch.tensor(a, device=device, requires_grad=True) for a in (x, p, w)
    )


@pytest.mark.parametrize("n", [0, 1, 512, 513])
@pytest.mark.parametrize("full", [False, True])
def test_grouped_queue(n, full, device):
    k, args = inputs(n, device)
    x, p, w = args
    fn = ops.project_curve if full else ops.project_curve_distance
    with patch.object(
        ops, "_host_project_curve_forward", wraps=ops._host_project_curve_forward
    ) as host:
        out = fn(x, p, k, 3, w)
        assert host.call_count == int(n > 512)
    d = out[2] if full else out
    if 0 < n <= 512:
        np.testing.assert_array_equal(d.grad_fn.grouped.ids, np.arange(1, 2 * n, 2))
    loss = d[-2] * 2.0**40
    if full:
        loss = loss + out[0][-2]
    ref = torch.autograd.grad(loss, args, retain_graph=True)
    if n <= 512:
        assert abs(ref[2][4].item() - (0.0170101741976866 if full else 0.0)) < 2e-13
    with torch.no_grad():
        for a in args:
            a.fill_(9)
        if full:
            out[0].zero_()
    for a, b in zip(ref, torch.autograd.grad(loss, args)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("full", [False, True])
def test_grouped_unresolved_original_index(full, monkeypatch, device):
    from rtgeomdl.torch import _grouped_project as group

    k, (x, p, w) = inputs(2, device)
    # A noncontiguous target batch broadcast across two geometries.
    x = x.detach().T.contiguous().T.requires_grad_()
    p = p.detach().repeat(2, 1, 1).requires_grad_()
    original = group.host_project_curve_forward

    def mark(*args, **kwargs):
        result = original(*args, **kwargs)
        kwargs["converged_out"][-1] = False
        return result

    monkeypatch.setattr(group, "host_project_curve_forward", mark)
    fn = ops.project_curve if full else ops.project_curve_distance
    out = fn(x, p, k, 3, w)
    d = out[2] if full else out
    np.testing.assert_array_equal(d.grad_fn.grouped.ids, [1, 3, 1025, 1027])
    seed = torch.zeros_like(d)
    seed[1, 2] = 1.0
    grad = torch.autograd.grad(d, x, seed, retain_graph=True)[0]
    torch.testing.assert_close(grad[2], x.new_tensor([0.0, 1.0]))
    seed[1, 3] = 1.0
    with pytest.raises(RuntimeError, match=r"batch \(1,\), row 3"):
        torch.autograd.grad(d, x, seed, retain_graph=True)
    seed[0, 3] = -1.0
    with pytest.raises(RuntimeError, match=r"batch \(0,\), row 3"):
        torch.autograd.grad(d, x, seed)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_grouped_reinforcing_range(device, sign, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "cpu":
        monkeypatch.setattr(ops, "_projection_device", lambda _: True)
    k = np.r_[[0.0] * 4, np.arange(1, 8) / 8, [1.0] * 4]
    p = np.column_stack((np.arange(-1.0, 10.0), np.zeros(11)))
    p[3:7, 1] = np.array([3267.0, 0.0, -675.0, 15450.0]) / 2**19
    q = sign * 2.0**1023
    # Cardinal cubic at local 3/8. Each individual 2*q*B_i fits,
    # but summing two copies of the central coefficient must overflow.
    z = 3 / 8
    b = (
        np.array(
            [
                (1 - z) ** 3,
                3 * z**3 - 6 * z**2 + 4,
                -3 * z**3 + 3 * z**2 + 3 * z + 1,
                z**3,
            ]
        )
        / 6
    )
    for n in (1, 2):
        x = np.tile([3.375, 0.125], (1024, 1))
        x[19] = p[0]
        args = [
            torch.tensor(v, device=device, requires_grad=True)
            for v in (x, p, np.ones(11))
        ]
        with patch.object(
            ops, "_host_project_curve_forward", side_effect=AssertionError
        ):
            _, y, d = ops.project_curve(*args[:2], k, 3, args[2])
        np.testing.assert_array_equal(d.grad_fn.grouped.ids, [19])
        loss = q * (d[:n] - y[:n, 1]).sum()
        if n == 2:
            with pytest.raises(ValueError, match="non-finite.*grad_ctrlpts"):
                torch.autograd.grad(loss, args)
            continue
        with patch.object(
            ops, "_host_project_curve_backward", side_effect=AssertionError
        ):
            gx, gp, gw = torch.autograd.grad(loss, args)
        torch.testing.assert_close(
            gx[:1] / q, gx.new_tensor([[0.0, 1.0]]), atol=2e-13, rtol=0
        )
        torch.testing.assert_close(
            gp[3:7, 1] / q, gp.new_tensor(-2 * b), atol=2e-13, rtol=0
        )
        torch.testing.assert_close(
            gw[3:7] / q, gw.new_tensor(-2 * b * p[3:7, 1]), atol=2e-13, rtol=0
        )


def test_grouped_nonfinite_original_row(device):
    k, args = inputs(2, device)
    d = ops.project_curve_distance(*args[:2], k, 3, args[2])
    seed = torch.zeros_like(d)
    seed[3] = torch.inf
    with pytest.raises(ValueError, match="non-finite.*index 3"):
        torch.autograd.grad(d, args, seed)


def test_grouped_broadcast_seeds(device):
    k, (x, p, w) = inputs(2, device)
    p = p.detach().expand(2, 1, -1, -1).requires_grad_()
    w = w.detach().repeat(3, 1).requires_grad_()
    args = x, p, w

    def run():
        out = ops.project_curve(x, p, k, 3, w)
        seeds = [torch.zeros_like(z) for z in out]
        for i, seed in enumerate(seeds):
            seed[0, 1, 1] = i + 1.0
            seed[1, 2, 3] = -i - 0.5
            seed[0, 2, 6] = 1.0
        return out, torch.autograd.grad(out, args, seeds)

    got, grad = run()
    assert len(got[0].grad_fn.grouped.ids) == 12
    with patch.object(ops, "_projection_device", lambda _: False):
        ref, target = run()
    for a, b in zip((*got, *grad), (*ref, *target)):
        torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-11)
