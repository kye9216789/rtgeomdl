"""Pinned coordinates are data, including when normalization loses their low bits."""

import numpy as np
import pytest

import rtgeomdl as rt


@pytest.mark.parametrize("n", [4, 5])
@pytest.mark.parametrize("kind", ["plan", "factory", "approximate"])
@pytest.mark.parametrize("surface", [False, True])
def test_lsq_original_pins(n, kind, surface):
    t = np.linspace(0.0, 1.0, 5)
    k = np.r_[np.zeros(4), t[2:3] if n == 5 else [], np.ones(4)]
    x = np.ones((5, 5, 3) if surface else (5, 3))
    x.reshape(-1, 3)[1] = [2.0**100, -(2.0**100), 7.0]
    x.reshape(-1, 3)[-1] = [-3.0, 5.0, -0.0]
    if surface:
        x[0, -1] = [9.0, -5.0, np.nextafter(0.0, 1.0)]
        x[-1, 0] = [-4.0, -2.0, 0.1]
        if kind == "plan":
            y = rt.SurfaceLsqDiffPlan(t, t, k, k, 3, 3, n, n).solve(x)
        elif kind == "factory":
            y = rt.SurfaceLsqDiffPlan.from_grid(x, 3, 3, n, n, method="uniform")[
                1
            ].ctrlpts
        else:
            y = rt.approximate_surface(x, 3, 3, n, n, method="uniform").surface.ctrlpts
        got, want = y[:: n - 1, :: n - 1], x[::4, ::4]
    else:
        if kind == "plan":
            y = rt.CurveLsqDiffPlan(t, k, 3, n).solve(x)
        elif kind == "factory":
            y = rt.CurveLsqDiffPlan.from_points(x, 3, n, method="uniform")[1].ctrlpts
        else:
            y = rt.approximate_curve(x, 3, n, method="uniform").curve.ctrlpts
        got, want = y[:: n - 1], x[::4]
    np.testing.assert_array_equal(got.view(np.uint64), want.view(np.uint64))


@pytest.mark.parametrize("surface", [False, True])
def test_ticket_239_minimal(surface):
    t = np.linspace(0.0, 1.0, 5)
    k = np.repeat([0.0, 1.0], 4)
    if surface:
        x = np.ones((5, 5, 1))
        x[0, 1] = 2.0**100
        y = rt.SurfaceLsqDiffPlan(t, t, k, k, 3, 3, 4, 4).solve(x)
        np.testing.assert_array_equal(y[::3, ::3], x[::4, ::4])
    else:
        x = np.array([[1.0], [2.0**100], [1.0], [1.0], [1.0]])
        y = rt.CurveLsqDiffPlan(t, k, 3, 4).solve(x)
        np.testing.assert_array_equal(y[::3], x[::4])


def test_square_interior_parameter_retains_collocation_and_vjp():
    # The boundary tolerance accepts this parameter, but the first row is
    # [1/2, 1/2, 0, 0]. Its control is not an input sample.
    u = np.array([5e-13, 2e-12, 0.5, 1.0])
    k = np.array([0.0, 0.0, 1e-12, 0.5, 1.0, 1.0])
    plan = rt.CurveLsqDiffPlan(u, k, 1, 4)
    x = np.arange(4.0)[:, None]
    a = np.eye(4)
    a[0, :2] = 0.5
    a[1, 2] = 1e-12 / (0.5 - 1e-12)
    a[1, 1] = 1 - a[1, 2]
    np.testing.assert_allclose(plan.solve(x), np.linalg.solve(a, x), atol=1e-15)
    np.testing.assert_allclose(
        plan.vjp(np.eye(4)), np.linalg.solve(a.T, np.eye(4)), atol=1e-15
    )


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("surface", [False, True])
def test_lsq_only_pinned_seeds_reach_their_samples(backend, surface):
    t = np.linspace(0.0, 1.0, 5)
    k = np.repeat([0.0, 1.0], 4)
    x = np.ones((5, 5, 1) if surface else (5, 1), dtype=np.float32)
    x.reshape(-1)[1] = 2.0**100
    plan = (
        rt.SurfaceLsqDiffPlan(t, t, k, k, 3, 3, 4, 4)
        if surface
        else rt.CurveLsqDiffPlan(t, k, 3, 4)
    )
    pins = (slice(None, None, 3),) * (x.ndim - 1)
    samples = (slice(None, None, 4),) * (x.ndim - 1)
    seed = np.zeros((4, 4, 1) if surface else (4, 1), dtype=np.float32)
    seed[pins] = np.arange(1, seed[pins].size + 1).reshape(seed[pins].shape)
    expected = np.zeros_like(x)
    expected[samples] = seed[pins]
    if backend == "torch":
        torch = pytest.importorskip("torch")
        ops = pytest.importorskip("rtgeomdl.torch")
        fit = ops.fit_surface_lsq_with_plan if surface else ops.fit_curve_lsq_with_plan
        data = torch.tensor(x, requires_grad=True)
        out = fit(data, plan)
        grad = torch.autograd.grad(out, data, torch.tensor(seed))[0].numpy()
        result = out.detach().numpy()
    else:
        jax = pytest.importorskip("jax")
        ops = pytest.importorskip("rtgeomdl.jax")
        fit = ops.fit_surface_lsq_with_plan if surface else ops.fit_curve_lsq_with_plan
        result, pull = jax.vjp(jax.jit(lambda z: fit(z, plan)), jax.numpy.asarray(x))
        grad = pull(jax.numpy.asarray(seed))[0]
    np.testing.assert_array_equal(np.asarray(result)[pins], x[samples])
    np.testing.assert_array_equal(grad, expected)
