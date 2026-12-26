"""Independent normal-offset oracle for changing rational cubic projections."""

from unittest.mock import patch
import numpy as np
import pytest

torch = pytest.importorskip("torch")
ops = pytest.importorskip("rtgeomdl.torch.ops_project_fit")


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("squared", [False, True])
def test_cubic_project(full, squared, monkeypatch):
    from scipy.interpolate import BSpline

    monkeypatch.setattr(ops, "_projection_device", lambda _: True)
    k = np.r_[[0.0] * 4, 0.13, 0.33, 0.49, 0.81, [1.0] * 4]
    s = np.linspace(0, 1, 8)
    p = np.stack((2 * s, 0.1 * np.sin(6 * s)), axis=-1)
    w = 1 + 0.25 * s
    b = BSpline(k, np.eye(8), 3)
    for u in [np.array([0.09, 0.26, 0.6, 0.92]), np.array([0.08, 0.2, 0.55, 0.89])]:
        r = b(u) * w
        y = r @ p / r.sum(-1, keepdims=True)
        v = (b(u, 1) * w) @ p - (b(u, 1) @ w)[:, None] * y
        x = y + 0.05 * v[:, ::-1] * [-1, 1] / np.linalg.norm(v, axis=-1, keepdims=True)
        z = tuple(torch.tensor(a, requires_grad=True) for a in (x, p, w))

        def fn(t, c, a):
            if full:
                return ops.project_curve(t, c, k, 3, a, squared_dist=squared)
            return (ops.project_curve_distance(t, c, k, 3, a, squared=squared),)

        with patch.object(
            ops, "_host_project_curve_forward", side_effect=AssertionError("native")
        ), patch.object(
            ops, "_host_project_curve_backward", side_effect=AssertionError("native")
        ):
            out = fn(*z)
            if full:
                np.testing.assert_allclose(out[0].detach(), u, rtol=0, atol=1e-12)
                np.testing.assert_allclose(out[1].detach(), y, rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                out[-1].detach(), 0.05 ** (1 + squared), atol=1e-12, rtol=0
            )
            assert torch.autograd.gradcheck(fn, z, fast_mode=True)


@pytest.mark.parametrize(
    "mode",
    ["regular", "seed", "contact", "closed", "tie", "repeated", "budget", "invalid"],
)
def test_cubic_scope(monkeypatch, mode):
    k = [0.0] * 4 + [0.2, 0.4, 0.6, 0.8] + [1.0] * 4
    s = torch.linspace(0.0, 1.0, 8, dtype=torch.float64)
    p = torch.stack((s, s * 0), -1)
    x = torch.tensor([[-0.25, 0.3], [1.2, 0.4]], dtype=s.dtype)
    kw = {}
    if mode == "seed":
        kw["init_u"] = [0.1, 0.8]
    if mode == "budget":
        kw["max_iter"] = 1
    if mode == "closed":
        p[-1] = p[0]
    if mode == "tie":
        p[:, 0] = (s - 0.5) ** 2
        p[:, 1] = s - 0.5
        x[:] = torch.tensor([1.0, 0.0])
    if mode == "contact":
        x[0] = p[0]
    if mode == "repeated":
        k[5] = k[4]
    if mode == "invalid":
        x[0, 1] = float("inf")

    def fn():
        return ops.project_curve(x, p, k, 3, **kw)

    if mode == "invalid":
        with pytest.raises(Exception) as error:
            fn()
        monkeypatch.setattr(ops, "_projection_device", lambda _: True)
        with pytest.raises(type(error.value)):
            fn()
        return
    expected = fn()
    monkeypatch.setattr(ops, "_projection_device", lambda _: True)
    with patch.object(
        ops, "_host_project_curve_forward", wraps=ops._host_project_curve_forward
    ) as bridge:
        result = fn()
        assert bridge.call_count == int(mode != "regular")
    for a, b in zip(result, expected, strict=True):
        torch.testing.assert_close(a, b)
