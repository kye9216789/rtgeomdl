"""Weight pullbacks must be independent of an inactive piece."""

from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
ops = pytest.importorskip("rtgeomdl.torch.ops_project_fit")


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("uniform", [False, True])
def test_projection_weight_support(degree, reverse, sign, uniform, monkeypatch):
    monkeypatch.setattr(ops, "_projection_device", lambda _: True)
    dtype = torch.float64
    seed = sign * 2.0**50
    q = 2.0**-45
    pts = (
        [[0.0, 0.0], [1.0, 0.0], [2.0, q]]
        if degree == 1
        else [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [1.5, 0.0], [2.0, q]]
    )
    k = (
        [0.0] * (degree + 1)
        + [0.625 if reverse else 0.375] * degree
        + [1.0] * (degree + 1)
    )
    w = torch.ones(len(pts), dtype=dtype)
    if not uniform:
        w[-1] = 2.0
    x = torch.tensor([[1.5 if degree == 1 else 1.4, 0.25]], dtype=dtype)
    if reverse:
        w = w.flip(0)
    w.requires_grad_()

    def run(offset):
        p = torch.tensor(pts, dtype=dtype)
        p[0, 1] = offset
        if degree == 2:
            p[1, 1] = offset * 0.5
        if reverse:
            p = p.flip(0)
        u, y, d = ops.project_curve(x, p, k, degree, w)
        only = ops.project_curve_distance(x, p, k, degree, w)

        def grad(v):
            return torch.autograd.grad(v.sum(), w, retain_graph=True)[0]

        return [
            grad(z)
            for z in (
                seed * d,
                seed * only,
                seed * y[..., 1],
                u,
                seed * d + u + seed * y[..., 1],
                seed * u,
            )
        ]

    with patch.object(
        ops, "_host_project_curve_forward", side_effect=AssertionError("bridge")
    ), patch.object(
        ops, "_host_project_curve_backward", side_effect=AssertionError("bridge")
    ):
        expected = run(0.0)
        for offset in [-256.0, 256.0]:
            for got, ref in zip(run(offset), expected, strict=True):
                torch.testing.assert_close(got, ref, atol=0.0, rtol=0.0)
        if degree == 1:
            for dw in expected[:3]:
                torch.testing.assert_close(dw, torch.zeros_like(w), rtol=0.0, atol=0.0)
            t = (0.5 + 0.25 * q) / (1 + q * q)
            z = t / ((1 - t) * (1 if uniform else 2) + t)
            ref = (
                0.625
                * z
                * (1 - z)
                * w.new_tensor([0.0, 1.0, -1.0 if uniform else -0.5])
            )
            if reverse:
                ref = -ref.flip(0)
            for dw in expected[3:5]:
                torch.testing.assert_close(dw, ref, rtol=1e-14, atol=0.0)
            torch.testing.assert_close(expected[5], seed * ref, rtol=1e-14, atol=0.0)
        else:
            # The quadratic has a genuine weight derivative. Its inactive
            # controls must remain zero while the selected piece responds.
            dw = expected[0].flip(0) if reverse else expected[0]
            torch.testing.assert_close(
                dw[:2], torch.zeros_like(dw[:2]), rtol=0.0, atol=0.0
            )
            assert dw[2:].abs().max() > 0.5
