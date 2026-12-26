"""Tangent-aligned controls have zero distance weight sensitivity."""

from unittest.mock import patch
import numpy as np
import pytest

torch = pytest.importorskip("torch")
ops = pytest.importorskip("rtgeomdl.torch.ops_project_fit")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("curved", [False, True])
def test_cubic_distance_envelope(device, reverse, curved, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "cpu":
        monkeypatch.setattr(ops, "_projection_device", lambda _: True)
    axis = np.array([3.0, 1.0])
    normal = np.array([-1.0, 3.0])
    if curved:
        k = np.r_[[0.0] * 4, np.arange(1, 8) / 8, [1.0] * 4]
        p = np.arange(-1.0, 10.0)[:, None] * axis
        # Heights are orthogonal to the cardinal basis and its derivative
        # at local 3/8, but give nonzero curvature. Control 4 lies on T.
        p[3:7] += np.array([3267.0, 0.0, -675.0, 15450.0])[:, None] * normal / 2**19
        w = np.ones(11)
        t, j, du = 3.375, 4, 0.025943152849810244
    else:
        k = np.r_[[0.0] * 4, 0.25, 0.5, [1.0] * 4]
        p = np.arange(6.0)[:, None] * axis
        p[0, 1] = 200
        w = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.0])
        t, j, du = 4.25, 5, -0.030328891923488165
    # 80-digit stationary root, du/dw_j = -R_j (P_j-C).T / (w_j H).
    if reverse:
        k, p, w, j, du = 1 - k[::-1].copy(), p[::-1].copy(), w[::-1].copy(), -1 - j, -du
    x = torch.tensor((t * axis + 0.125 * normal)[None], device=device)
    p = torch.tensor(p, device=device)
    w = torch.tensor(w, device=device, requires_grad=True)
    with patch.object(
        ops, "_host_project_curve_forward", side_effect=AssertionError
    ), patch.object(ops, "_host_project_curve_backward", side_effect=AssertionError):
        for sq in (False, True):
            u, _, d = ops.project_curve(x, p, k, 3, w, squared_dist=sq)
            only = ops.project_curve_distance(x, p, k, 3, w, squared=sq)
            for q in (1.0, 2.0**50, -(2.0**50)):
                for loss, expected in ((q * d, 0.0), (q * only, 0.0), (u + q * d, du)):
                    (grad,) = torch.autograd.grad(loss, w, retain_graph=True)
                    assert float(grad[j]) == pytest.approx(expected, abs=2e-13, rel=0)
        # Only weights carry a batch dimension. Mixed gains must leave
        # the ordinary lane on its original arithmetic path.
        weights = torch.stack((w, w))
        u, _, d = ops.project_curve(x, p, k, 3, weights)
        gains = w.new_tensor([[1.0], [2.0**50]])
        (grad,) = torch.autograd.grad((u + gains * d).sum(), weights)
        torch.testing.assert_close(grad[:, j], w.new_full((2,), du), atol=2e-13, rtol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("axis", [(1.0, 0.0), (3.0, 4.0)])
@pytest.mark.parametrize("squared", [True, False])
def test_opposing_cubic_normal(device, axis, squared, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "cpu":
        monkeypatch.setattr(ops, "_projection_device", lambda _: True)
    a = np.array(axis)
    normal = np.array([-a[1], a[0]])
    k = np.r_[[0.0] * 4, np.arange(1, 8) / 8, [1.0] * 4]
    p = np.arange(-1.0, 10.0)[:, None] * a
    p[3:7] += np.array([3267.0, 0.0, -675.0, 15450.0])[:, None] * normal / 2**19
    x, p, w = (
        torch.tensor(z, device=device, requires_grad=True)
        for z in ((3.375 * a + 0.125 * normal)[None], p, np.ones(11))
    )
    with patch.object(
        ops, "_host_project_curve_forward", side_effect=AssertionError
    ), patch.object(ops, "_host_project_curve_backward", side_effect=AssertionError):
        u, y, d = ops.project_curve(x, p, k, 3, w, squared_dist=squared)
        # Scale by the integer length so that the normal seed is exact.
        length = np.linalg.norm(a)
        for q in (2.0**50, -(2.0**50)):
            point = y.new_tensor(normal)[None] * (q / 4 if squared else q)
            gain = q if squared else q * length
            for gu in (0.0, 1.0):
                ref = torch.autograd.grad(gu * u, (x, p, w), retain_graph=True)
                actual = torch.autograd.grad(
                    (u, y, d),
                    (x, p, w),
                    (torch.full_like(u, gu), point, torch.full_like(d, gain)),
                    retain_graph=True,
                )
                for got, expected in zip(actual, (ref[0] + point, *ref[1:])):
                    torch.testing.assert_close(got, expected, atol=2e-13, rtol=2e-13)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_reinforcing_cubic_range(device, sign, monkeypatch):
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
        args = [
            torch.tensor(v, device=device, requires_grad=True)
            for v in (np.tile([3.375, 0.125], (n, 1)), p, np.ones(11))
        ]
        with patch.object(
            ops, "_host_project_curve_forward", side_effect=AssertionError
        ):
            _, y, d = ops.project_curve(*args[:2], k, 3, args[2])
        loss = q * (d - y[:, 1]).sum()
        if n == 2:
            with pytest.raises(ValueError, match="non-finite.*grad_ctrlpts"):
                torch.autograd.grad(loss, args)
            continue
        with patch.object(
            ops, "_host_project_curve_backward", side_effect=AssertionError
        ):
            gx, gp, gw = torch.autograd.grad(loss, args)
        torch.testing.assert_close(
            gx / q, gx.new_tensor([[0.0, 1.0]]), atol=2e-13, rtol=0
        )
        torch.testing.assert_close(
            gp[3:7, 1] / q, gp.new_tensor(-2 * b), atol=2e-13, rtol=0
        )
        torch.testing.assert_close(
            gw[3:7] / q, gw.new_tensor(-2 * b * p[3:7, 1]), atol=2e-13, rtol=0
        )
