"""An inactive control must not perturb a horizontal cubic piece."""

from unittest.mock import patch
import numpy as np
import pytest

torch = pytest.importorskip("torch")
ops = pytest.importorskip("rtgeomdl.torch.ops_project_fit")


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("distance", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cubic_support(monkeypatch, reverse, squared, distance, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "cpu":
        monkeypatch.setattr(ops, "_projection_device", lambda _: True)
    from scipy.interpolate import BSpline
    from scipy.optimize import brentq

    k = np.r_[[0.0] * 4, 0.25, 0.5, [1.0] * 4]
    b = BSpline(k, np.eye(6), 3)
    weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.0])
    coords = np.arange(6.0)
    displacement = coords - 4.21
    z = brentq(lambda t: b(t) @ (weights * displacement), 0.5, 1.0, xtol=1e-15)
    dw = -b(z) * displacement / (b(z, 1) @ (weights * displacement))
    # At the horizontal foot point, dx/du is nonzero. Perturbing a
    # vertical control rotates the tangent by the rational basis slope.
    row = b(z) * weights / (b(z) @ weights)
    slope = (b(z, 1) * weights - row * (b(z, 1) @ weights)) / (b(z) @ weights)
    speed = slope @ coords
    params = np.array([z, 0.50000001, 0.501])
    mass = b(params) * weights
    targets = mass @ coords / mass.sum(-1)
    targets[0] = 4.21

    def tensor(a):
        return torch.tensor(np.asarray(a).copy(), device=device, dtype=torch.float64)

    if reverse:
        k = 1 - k[::-1].copy()
        dw = -dw[::-1]
        row, slope, speed = row[::-1], -slope[::-1], -speed
        params = 1 - params
        weights = weights[::-1]
    w = tensor(weights).requires_grad_()
    x = tensor(np.column_stack((targets, np.full(3, 0.25)))).requires_grad_()
    for off, height in [(255.0, 0.0), (-255.0, 2.0**-47)]:
        net = np.column_stack((coords, [off] + [height] * 5))
        p = tensor(net[::-1] if reverse else net).requires_grad_()
        with patch.object(
            ops, "_host_project_curve_forward", side_effect=AssertionError("bridge")
        ), patch.object(
            ops, "_host_project_curve_backward", side_effect=AssertionError("bridge")
        ):
            if distance:
                d = ops.project_curve_distance(x, p, k, 3, w, squared=squared)
            else:
                u, y, d = ops.project_curve(x, p, k, 3, w, squared_dist=squared)
                torch.testing.assert_close(u, tensor(params), atol=1e-12, rtol=0.0)
                torch.testing.assert_close(
                    y[:, 1], torch.full_like(d, height), atol=0.0, rtol=0.0
                )
            torch.testing.assert_close(
                d,
                torch.full_like(d, (0.25 - height) ** (1 + squared)),
                atol=0.0,
                rtol=0.0,
            )
            for q in [1.0, -(2.0**40), 2.0**40, 2.0**50, -(2.0**50)]:
                for g in [0.0] if distance else [0.0, -1.0, 1.0]:
                    loss = q * d[0]
                    if g:
                        loss = loss + g * u[0]
                    gx, gp, grad = torch.autograd.grad(
                        loss, (x, p, w), retain_graph=True
                    )
                    vertical = q * (2 * (0.25 - height) if squared else 1.0)
                    expected = np.column_stack(
                        (
                            -g * row / speed,
                            -vertical * row + g * (0.25 - height) * slope / speed**2,
                        )
                    )
                    torch.testing.assert_close(
                        gx[0], tensor([g / speed, vertical]), atol=2e-13, rtol=2e-13
                    )
                    torch.testing.assert_close(
                        gp, tensor(expected), atol=2e-13, rtol=2e-13
                    )
                    torch.testing.assert_close(
                        grad, g * tensor(dw), atol=2e-13, rtol=0.0
                    )
