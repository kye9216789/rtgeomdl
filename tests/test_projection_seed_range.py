"""An interior line foot is invariant to positive rational reparameterization."""
from fractions import Fraction

import numpy as np
import pytest

import rtgeomdl as rt


def line(length, width, weights):
    p = np.array([[0., 0.], [length, 0.]])
    t = np.array([[length / 4, length / 4]])
    k = [0., 0., width, width]
    c = rt.NurbsCurve(1, p, k, weights)
    a = c.project_points_batch(t)
    assert a.converged[0]
    return c, a.params, t, p, k


def expected(q):
    # Differentiate A + (B-A) dot(T-A, B-A) / ||B-A||^2 at a horizontal line.
    return [np.array([[q, 0.]]), np.array([[0., -q / 4], [0., q / 4]]), np.zeros(2)]


def check(actual, reference, q):
    np.testing.assert_allclose(actual / q, reference / q, atol=2e-15, rtol=0)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_native_projection_range(sign):
    for length, width, exponent in [(2., 1., 1023), (2.**1022, 1., 2),
                                     (1., 2.**-1020, 4), (1., 2.**-1020, -100),
                                     (2.**500, 1., 524), (1., 2.**-500, 524)]:
        c, u, t, _, _ = line(length, width, None)
        q = sign * 2.**exponent
        v = rt.project_curve_vjp(c, t, u, grad_points=np.array([[q, 0.]]))
        assert not v.singular[0] and not v.clamped[0]
        for actual, ref in zip([v.grad_targets, v.grad_ctrlpts], expected(q)):
            check(actual, ref, q)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("mask", [1, 2, 4, 7])
def test_projection_point_seed_masks(device, mask):
    torch = pytest.importorskip("torch")
    ops = pytest.importorskip("rtgeomdl.torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    # The tangent speed is 49/16. Probe adjacent floats about the old overflow.
    z = float(Fraction((2**1024 - 2**970) * 16, 49))
    for w in [np.array([1., 2.]), np.ones(2)]:
        c, u, t, p, k = line(2., 1., w)
        args = [torch.tensor(x, device=device, requires_grad=bool(mask & (1 << j)))
                for j, x in enumerate((t, p, w))]
        _, point, _ = ops.project_curve(*args[:2], k, 1, args[2])
        assert point.device.type == device
        for mag in [np.nextafter(z, 0), z, np.nextafter(z, np.inf), 2.**1023]:
            for q in [mag, -mag]:
                seed = np.array([[q, 0.]])
                v = rt.project_curve_vjp(c, t, u, grad_points=seed)
                assert not v.singular[0] and not v.clamped[0]
                refs = expected(q)
                for a, b in zip((v.grad_targets, v.grad_ctrlpts, v.grad_weights), refs):
                    check(a, b, q)
                active = [a for a in args if a.requires_grad]
                grads = torch.autograd.grad(point, active, torch.tensor(seed, device=device),
                                            retain_graph=True)
                for g, ref in zip(grads, [r for a, r in zip(args, refs) if a.requires_grad]):
                    check(g.cpu().numpy(), ref, q)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_pinned_singular_and_unrepresentable(sign):
    q = sign * 2.**1023
    c, _, _, _, _ = line(2., 1., None)
    seed = np.array([[q, 0.]])
    for u, x in [(0., -1.), (1., 3.)]:
        v = rt.project_curve_vjp(c, np.array([[x, .5]]), np.array([u]), grad_points=seed)
        assert v.clamped[0] and not v.singular[0]
        np.testing.assert_array_equal(v.grad_targets, [[0., 0.]])
        np.testing.assert_array_equal(v.grad_ctrlpts[int(u)], seed[0])
    # At u=1/2, C=(0,0), C'=(2,0), C''=(0,8). The focus gives H=0.
    parabola = rt.NurbsCurve(2, np.array([[-1., 1.], [0., -1.], [1., 1.]]),
                            [0., 0., 0., 1., 1., 1.])
    v = rt.project_curve_vjp(parabola, np.array([[0., .5]]), np.array([.5]), grad_points=seed)
    assert v.singular[0] and not v.clamped[0]
    np.testing.assert_array_equal(v.grad_targets, [[0., 0.]])
    # du/dx = 4, so this target gradient genuinely exceeds FP64.
    short, u, t, _, _ = line(.25, 1., None)
    with pytest.raises(ValueError, match="non-finite.*grad_targets"):
        rt.project_curve_vjp(short, t, u, grad_u=np.array([q]))


@pytest.mark.parametrize("sign", [-1., 1.])
def test_mixed_parameter_and_point_seed(sign):
    # gu + gy * C' = -q + 2q = q, although 2q alone overflows.
    q = sign * 2.**1023
    c, u, t, _, _ = line(2., 1., None)
    v = rt.project_curve_vjp(c, t, u, grad_u=np.array([-q]),
                             grad_points=np.array([[q, 0.]]))
    assert not v.singular[0] and not v.clamped[0]
    np.testing.assert_array_equal(v.grad_targets / q, [[.5, 0.]])
    np.testing.assert_array_equal(v.grad_ctrlpts / q, [[.375, -.125], [.125, .125]])
