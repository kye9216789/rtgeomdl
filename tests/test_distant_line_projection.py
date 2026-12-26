"""A huge perpendicular component must not decide the position along a line."""
import numpy as np
import pytest

import rtgeomdl as rt


@pytest.mark.parametrize("w", [[1., 1.], [2., 6.]])
@pytest.mark.parametrize("guess", [None, .5])
def test_distant_foot_and_strict_pins(w, guess):
    w = np.array(w)
    c = rt.NurbsCurve(1, np.array([[0., 0.], [1., 0.]]), [0., 0., 1., 1.], w)
    for h in (2.**37, 2.**38, -2.**42):
        for x in (.25, -.25, 1.25):
            t = np.array([[x, h]])
            a = c.project_points_batch(t, init_u=None if guess is None else np.array([guess]))
            z = np.clip(x, 0, 1)
            den = (1-z)*w[1] + z*w[0]
            u = z*w[0]/den
            assert a.converged[0]
            np.testing.assert_allclose(a.params, [u], rtol=1e-14, atol=0.)
            np.testing.assert_allclose(a.points, [[z, 0.]], rtol=1e-14, atol=0.)
            v = rt.project_curve_vjp(c, t, a.params, grad_u=np.ones(1))
            assert v.clamped[0] == (x != z) and not v.singular[0]
            dx = w.prod()/den**2 if x == z else 0.
            np.testing.assert_allclose(v.grad_targets, [[dx, 0.]], rtol=1e-14, atol=0.)
            np.testing.assert_allclose(v.grad_weights, u*(1-u)*np.array([1., -1.])/w,
                                       rtol=1e-14, atol=0.)
            if x != z:
                np.testing.assert_array_equal(v.grad_ctrlpts, np.zeros((2, 2)))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_distant_torch_seed_and_auto(device):
    torch = pytest.importorskip("torch")
    ops = pytest.importorskip("rtgeomdl.torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    p = torch.tensor([[0., 0.], [1., 0.]], device=device, dtype=torch.float64)
    w = p.new_ones(2, requires_grad=True)
    t = p.new_tensor([[.25, 2.**38], [-.25, 2.**38]], requires_grad=True)
    for init in (None, [.5, .5]):
        u, y, _ = ops.project_curve(t, p, [0., 0., 1., 1.], 1, w, init_u=init)
        torch.testing.assert_close(u, p.new_tensor([.25, 0.]))
        torch.testing.assert_close(y[:, 0], u)
        for j in range(2):
            dx, dw = torch.autograd.grad(u[j], (t, w), retain_graph=True)
            torch.testing.assert_close(dx, p.new_tensor([[1., 0.], [0., 0.]]) * (1-j))
            torch.testing.assert_close(dw, p.new_tensor([.1875, -.1875]) * (1-j))


def test_distance_tie_and_explicit_tolerances():
    h = 2.**42
    c = rt.NurbsCurve(1, np.array([[0., 0.], [1., 0.], [2., 0.]]),
                     [0., 0., .5, 1., 1.])
    # Both spans report the same rounded distance but only the right one wins.
    r = c.project_points_batch(np.array([[1.25, h], [3., h]]))
    np.testing.assert_array_equal(r.params, [.625, 1.])
    # Two genuinely tied spans retain the earlier foot.
    tied = rt.NurbsCurve(1, np.array([[0., 0.], [1., 0.], [0., 0.], [1., 0.]]),
                        [0., 0., .5, .5, 1., 1.])
    np.testing.assert_array_equal(tied.project_points_batch(np.array([[.25, h]])).params, [.125])
    line = rt.NurbsCurve(1, np.array([[0., 0.], [1., 0.]]), [0., 0., 1., 1.])
    x, init = np.array([[.25, h]]), np.array([.5])
    assert line.project_points_batch(x, init_u=init, point_tol=2*h).params[0] == .5
    assert line.project_points_batch(x, init_u=init, cosine_tol=0., max_iter=1).params[0] == .25
    with pytest.raises(ValueError):
        line.project_points_batch(x, init_u=init, max_iter=0)


def test_no_representable_interior_parameter():
    b = np.nextafter(1., 2.)
    line = rt.NurbsCurve(1, np.array([[0., 0.], [1., 0.]]), [1., 1., b, b])
    a = line.project_points_batch(np.array([[.25, 2.**38]]), init_u=np.array([1.]))
    assert not a.converged[0]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_seeded_straight_run(device):
    torch = pytest.importorskip("torch")
    ops = pytest.importorskip("rtgeomdl.torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    for n in (2, 3, 4):
        p = torch.tensor([[i, 0.] for i in range(n+1)], dtype=torch.float64, device=device)
        k = [0., *np.linspace(0., 1., n+1), 1.]
        w = p.new_ones(n+1, requires_grad=True)
        for x, start in ((n-.25, .125), (.25, .875), (-.25, .875), (n+.25, .125), (1., .125)):
            t = p.new_tensor([[x, 2.**42]], requires_grad=True)
            u, y, _ = ops.project_curve(t, p, k, 1, w, init_u=[start])
            foot = min(max(x, 0.), n)
            torch.testing.assert_close(u, p.new_tensor([foot/n]), atol=1e-15, rtol=0.)
            torch.testing.assert_close(y, p.new_tensor([[foot, 0.]]), atol=1e-15, rtol=0.)
            if x == 1.:
                continue  # the derivative at a knot is side dependent
            dx, dw = torch.autograd.grad(u.sum(), (t, w))
            ref = torch.zeros_like(w)
            if 0 < x < n:
                ref[int(x):int(x)+2] = p.new_tensor([.1875, -.1875])/n
            torch.testing.assert_close(dw, ref, atol=1e-15, rtol=0.)
            torch.testing.assert_close(dx, p.new_tensor([[float(0 < x < n)/n, 0.]]))


def test_seeded_local_basins():
    t = np.array([[1., 0., 2.**42]])
    for mid in ([1., 1., 0.], [2., 0., 0.]):
        end = [2., 0., 0.] if mid[1] else [0., 0., 0.]
        p = np.array([[0., 0., 0.], mid, end, [3., -1., 0.]])
        c = rt.NurbsCurve(1, p, [0., 0., .25, .5, 1., 1.])
        for start, expected in ((.05, .125), (.45, .375)):
            a = c.project_points_batch(t, init_u=np.array([start]))
            assert a.converged[0] and a.params[0] == expected


def test_seeded_straight_run_stops_at_break():
    # The disconnected right span has a better global foot. The left run
    # still owns the seeded local minimum, across one simple knot.
    c = rt.NurbsCurve(1, np.array([[0., 1., 0.], [1., 1., 0.], [2., 1., 0.],
                                   [1., 0., 0.], [2., 0., 0.]]),
                      [0., 0., .25, .5, .5, 1., 1.])
    t = np.array([[1.75, 0., 2.**42]])
    assert c.project_points_batch(t).params[0] == .875
    a = c.project_points_batch(t, init_u=np.array([.125]))
    assert a.converged[0] and a.params[0] == .4375
    loose = c.project_points_batch(t, init_u=np.array([.125]), point_tol=2.**43)
    assert loose.params[0] == .125
