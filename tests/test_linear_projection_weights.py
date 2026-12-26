"""Weight changes reparameterize the active line without moving its foot."""
import numpy as np
import pytest

import rtgeomdl as rt


def segment(reverse):
    p = np.array([[0., 256.], [1., 0.], [2., 0.]]) + [32., 32.]
    w = np.array([1., 1., 2.])
    if reverse:
        p, w = p[::-1].copy(), w[::-1].copy()
    x = np.array([[1.5, .25], [2.25, .25]]) + [32., 32.]
    # Non-unit domain, unequal spans. The second target is strictly pinned.
    return x, p, w, [-2., -2., .5, 2., 2.]


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("sign", [-1., 1.])
@pytest.mark.parametrize("squared", [True, False])
def test_linear_inverse_and_invariance(reverse, sign, squared):
    x, p, w, k = segment(reverse)
    c = rt.NurbsCurve(1, p, k, w)
    result = c.project_points_batch(x)
    assert all(result.converged)
    u = result.params
    gu = np.array([sign, -sign])
    gd = -gu * 2.**50
    gy = np.column_stack([-gd, gd])
    ref = sign * (2.5 if reverse else 1.5) * (2 / 9) * np.array([0., 1., -.5])
    if reverse:
        ref = -ref[::-1]
    for a, b, d in [(None, gy, None), (None, None, gd), (gu, None, None), (gu, gy, gd)]:
        v = rt.project_curve_vjp(c, x, u, grad_u=a, grad_points=b, grad_dist=d,
                                 squared_dist=squared)
        assert v.clamped.tolist() == [False, True] and not any(v.singular)
        if a is None:
            np.testing.assert_array_equal(v.grad_weights, np.zeros(3))
        else:
            np.testing.assert_allclose(v.grad_weights, ref, atol=0., rtol=2e-14)
    only = rt.project_curve_distance_vjp(c, x, u, gd, squared=squared)
    np.testing.assert_array_equal(only.grad_weights, np.zeros(3))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("mask", [4, 5, 6, 7])
def test_partial_weight_masks(device, mask):
    torch = pytest.importorskip("torch")
    ops = pytest.importorskip("rtgeomdl.torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x, p, w, k = segment(True)
    args = [torch.tensor(v, device=device, requires_grad=bool(mask & (1 << j)))
            for j, v in enumerate((x, p, w))]
    active = [a for a in args if a.requires_grad]
    u, y, d = ops.project_curve(*args[:2], k, 1, args[2])
    s = u.new_tensor([1., -1.])
    q = s * 2.**50
    dw = torch.autograd.grad((u, y, d), active, (s, torch.stack((q, -q), -1), -q))[-1]
    torch.testing.assert_close(dw, u.new_tensor([5 / 18, -5 / 9, 0.]), rtol=2e-14, atol=0.)
    only = ops.project_curve_distance(*args[:2], k, 1, args[2])
    dw = torch.autograd.grad(only, active, q)[-1]
    torch.testing.assert_close(dw, torch.zeros_like(dw), rtol=0., atol=0.)


@pytest.mark.parametrize("offset", [0., 1e-12, 1e-8, 1e-5])
def test_roundoff_at_close_line_foot(offset):
    c = rt.NurbsCurve(1, np.array([[0., 0.], [1., 0.]]), [0., 0., 1., 1.],
                     np.array([1., 2.]))
    x = np.array([[.5, offset]])
    a = c.project_points_batch(x)
    assert a.converged[0]
    v = rt.project_curve_vjp(c, x, a.params, grad_points=np.array([[2.**50, 0.]]))
    d = rt.project_curve_distance_vjp(c, x, a.params, np.array([2.**50]))
    for row in (v, d):
        np.testing.assert_array_equal(row.grad_weights, [0., 0.])


def test_arbitrary_supplied_parameter_and_collapsed_line():
    k, w = [0., 0., 1., 1.], np.array([1., 2.])
    x, u = np.array([[.1, .5]]), np.array([.25])
    line = rt.NurbsCurve(1, np.array([[0., 0.], [2., 0.]]), k, w)
    # At this unresolved parameter Cx=.8. Keep the fixed-parameter envelope.
    only = rt.project_curve_distance_vjp(line, x, u, np.ones(1))
    ref = (.7 / np.hypot(.7, .5)) * np.array([-.48, .24])
    np.testing.assert_allclose(only.grad_weights, ref, rtol=1e-14, atol=0.)
    full = rt.project_curve_vjp(line, x, u, grad_dist=np.ones(1))
    np.testing.assert_allclose(full.grad_weights, ref, rtol=1e-14, atol=0.)
    flat = rt.NurbsCurve(1, np.zeros((2, 2)), k, w)
    singular = rt.project_curve_vjp(flat, x, u, grad_u=np.ones(1))
    assert singular.singular[0]
    np.testing.assert_array_equal(singular.grad_weights, np.zeros(2))
    with pytest.raises(ValueError, match="non-finite"):
        rt.project_curve_vjp(line, x, u, grad_u=np.array([np.inf]))


def test_inverse_weight_range_and_true_overflow():
    p = np.array([[0., 0.], [1., 0.]])
    x = np.array([[.5, .25]])
    # gu * width would underflow before division by the equal weights.
    h, weight = 2.**-700, 2.**-500
    c = rt.NurbsCurve(1, p, [0., 0., h, h], np.array([weight, weight]))
    v = rt.project_curve_vjp(c, x, np.array([h / 2]), grad_u=np.array([weight]))
    assert not v.singular[0]
    np.testing.assert_array_equal(v.grad_weights, [h / 4, -h / 4])
    c = rt.NurbsCurve(1, p, [0., 0., 1., 1.], np.full(2, 2.**-1030))
    with pytest.raises(ValueError, match="non-finite.*grad_weights"):
        rt.project_curve_vjp(c, x, np.array([.5]), grad_u=np.ones(1))


@pytest.mark.parametrize("weights", [[1., 1.], [2., 6.]])
@pytest.mark.parametrize("length", [.5, 1., 8.])
def test_supplied_parameter_requires_chord_relative_stationarity(weights, length):
    w = np.array(weights)
    c = rt.NurbsCurve(1, np.array([[0., 0.], [length, 0.]]), [0., 0., 1., 1.], w)
    z = w[1] / w.sum()
    for exp in (37, 38, 40):
        x = np.array([[length * (z - .25), length * 2.**exp]])
        u = np.array([.5])
        # Differentiate the supplied point at fixed u, away from the foot.
        ref = .5 * length**2 * z * (1 - z) * np.array([-1., 1.]) / w
        only = rt.project_curve_distance_vjp(c, x, u, np.ones(1), squared=True)
        full = rt.project_curve_vjp(c, x, u, grad_dist=np.ones(1), squared_dist=True)
        for v in (only, full):
            np.testing.assert_allclose(v.grad_weights, ref, rtol=2e-15, atol=0.)


@pytest.mark.parametrize("dx", [2.**-48, 2.**-47])
def test_near_contact_supplied_parameter(dx):
    c = rt.NurbsCurve(1, np.array([[0., 0.], [1., 0.]]), [0., 0., 1., 1.], np.ones(2))
    x = np.array([[.5 - dx, 2.**-48]])
    u = np.array([.5])
    ref = .25 * np.array([-1., 1.]) * dx / np.hypot(dx, 2.**-48)
    only = rt.project_curve_distance_vjp(c, x, u, np.ones(1))
    full = rt.project_curve_vjp(c, x, u, grad_dist=np.ones(1))
    for v in (only, full):
        np.testing.assert_allclose(v.grad_weights, ref, rtol=2e-15, atol=0.)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("seed", [1., 2.**40])
def test_translated_solved_foot(device, seed):
    torch = pytest.importorskip("torch")
    ops = pytest.importorskip("rtgeomdl.torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    p = torch.tensor([[16., 0.], [17., 0.]], dtype=torch.float64, device=device)
    k = [0., 0., 1., 1.]
    w = p.new_tensor([1., 2.], requires_grad=True)
    for height in (1e-3, 1e-5, 1e-9, 2.**-48):
        t = p.new_tensor([[16.5, height]])
        u, y, d = ops.project_curve(t, p, k, 1, w)
        only = ops.project_curve_distance(t, p, k, 1, w)
        for value in (d, only, y[:, 0]):
            dw = torch.autograd.grad(value.sum() * seed, w, retain_graph=True)[0]
            torch.testing.assert_close(dw, torch.zeros_like(w), rtol=0., atol=0.)
        dw = torch.autograd.grad((u + seed * d).sum(), w)[0]
        torch.testing.assert_close(dw, p.new_tensor([2/9, -1/9]), rtol=2e-14, atol=0.)


def test_translated_manual_parameter_retains_envelope():
    c = rt.NurbsCurve(1, np.array([[16., 0.], [17., 0.]]), [0., 0., 1., 1.], np.ones(2))
    x = np.array([[16.5 - 2.**-48, 1e-3]])
    u = np.array([.5])
    assert c.project_points_batch(x).params[0] != u[0]
    ref = .25 * np.array([-1., 1.]) * (2.**-48 / np.hypot(2.**-48, 1e-3))
    for v in (rt.project_curve_distance_vjp(c, x, u, np.ones(1)),
              rt.project_curve_vjp(c, x, u, grad_dist=np.ones(1))):
        np.testing.assert_allclose(v.grad_weights, ref, rtol=2e-15, atol=0.)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_translated_weight_batches(device):
    torch = pytest.importorskip("torch")
    ops = pytest.importorskip("rtgeomdl.torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    p = torch.tensor([[16., 0.], [17., 0.]], dtype=torch.float64, device=device)
    k = [0., 0., 1., 1.]
    w = p.new_tensor([1., 2.]).repeat(127, 1).requires_grad_()
    f = torch.arange(1, 128, device=device, dtype=p.dtype) / 128
    z = f / (2 - f)
    ref = (z * (1 - z))[:, None] * p.new_tensor([1., -.5])
    for h in (1e-3, 1e-9):
        x = torch.stack((16 + f, torch.full_like(f, h)), -1)[:, None]
        u, _, d = ops.project_curve(x, p, k, 1, w)
        only = ops.project_curve_distance(x, p, k, 1, w)
        for loss in (d, only):
            dw = torch.autograd.grad(loss.sum(), w, retain_graph=True)[0]
            torch.testing.assert_close(dw, torch.zeros_like(dw), rtol=0., atol=0.)
        dw = torch.autograd.grad((u + d * 2.**40).sum(), w)[0]
        torch.testing.assert_close(dw, ref, rtol=0., atol=1e-12)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("distance_only", [False, True])
def test_saved_line_projection_matches_supplied_vjp(device, distance_only):
    torch = pytest.importorskip("torch")
    ops = pytest.importorskip("rtgeomdl.torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    fn = ops.project_curve_distance if distance_only else ops.project_curve
    p = np.array([[16., 0.], [17., 0.]])
    k, w = [0., 0., 1., 1.], np.array([1., 2.])
    x = np.array([[16.5, .001], [16.4921875, 1e-9], [16.5078125, 1e-9]])
    curve = rt.NurbsCurve(1, p, k, w)
    seed = np.array([0., 2.**40, -1.])
    for options in ({}, {"init_u": np.full(3, .5)}, {"point_tol": 2.}):
        u = curve.project_points_batch(x, **options).params
        if distance_only:
            ref = rt.project_curve_distance_vjp(curve, x, u, seed)
        else:
            ref = rt.project_curve_vjp(curve, x, u, grad_dist=seed)
        for mask in (1, 2, 3, 4, 7):
            args = [torch.tensor(v, device=device, requires_grad=bool(mask & (1 << j)))
                    for j, v in enumerate((x, p, w))]
            out = fn(*args[:2], k, 1, args[2], **options)
            d = out if distance_only else out[2]
            active = [a for a in args if a.requires_grad]
            actual = torch.autograd.grad(d, active, d.new_tensor(seed), retain_graph=True)
            expected = (ref.grad_targets, ref.grad_ctrlpts, ref.grad_weights)
            for grad, value in zip(actual, [v for a, v in zip(args, expected) if a.requires_grad]):
                torch.testing.assert_close(grad, grad.new_tensor(value), rtol=0., atol=0.)
            for grad in torch.autograd.grad(d, active, torch.zeros_like(d)):
                assert torch.count_nonzero(grad) == 0


def test_line_target_only_preserves_weight_overflow():
    torch = pytest.importorskip("torch")
    ops = pytest.importorskip("rtgeomdl.torch")
    p = torch.tensor([[0., 0.], [1., 0.]], dtype=torch.float64)
    t = p.new_tensor([[.5, .25]], requires_grad=True)
    w = p.new_full((2,), 2.**-1030)
    u, _, _ = ops.project_curve(t, p, [0., 0., 1., 1.], 1, w)
    with pytest.raises(ValueError, match="non-finite.*grad_weights"):
        torch.autograd.grad(u.sum(), t)


@pytest.mark.parametrize("distance_only", [False, True])
def test_default_line_backward_reuses_forward_status(monkeypatch, distance_only):
    torch = pytest.importorskip("torch")
    ops = pytest.importorskip("rtgeomdl.torch")
    import rtgeomdl._diff_common as common

    name = "project_curve_distance_vjp" if distance_only else "project_curve_vjp"
    original = getattr(common, name)
    calls = []

    def supplied(*args, **kwargs):
        calls.append(args[2].copy())
        return original(*args, **kwargs)

    monkeypatch.setattr(common, name, supplied)
    p = torch.tensor([[16., 0.], [17., 0.]], dtype=torch.float64)
    t = p.new_tensor([[[16.5, .001]], [[16.4921875, 1e-9]]])
    w = p.new_tensor([1., 2.], requires_grad=True)
    fn = ops.project_curve_distance if distance_only else ops.project_curve
    for opts in ({}, {"init_u": np.full((2, 1), .5)}, {"max_iter": 63}, {"max_iter": 1}):
        out = fn(t, p, [0., 0., 1., 1.], 1, w, **opts)
        d = out if distance_only else out[2]
        if opts.get("max_iter") == 1:
            # An active unconverged row fails before the supplied-u VJP.
            with pytest.raises(RuntimeError, match="did not converge"):
                torch.autograd.grad(d.sum(), w, retain_graph=True)
            assert not calls
            grad, = torch.autograd.grad(d, w, torch.zeros_like(d))
            assert torch.count_nonzero(grad) == 0
            assert len(calls) == 1
            calls.clear()
            continue
        grad, = torch.autograd.grad(d.sum(), w)
        if not opts:
            torch.testing.assert_close(grad, torch.zeros_like(w), rtol=0., atol=0.)
            assert not calls
        else:
            assert len(calls) == 1
            calls.clear()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("weight_exp,seed_exp", [(-500, 600), (-1000, 50), (-1030, 20)])
@pytest.mark.parametrize("option", ["max_iter", "init_u", "point_tol"])
def test_translated_line_confirmation_independent_of_weight_request(
    device, weight_exp, seed_exp, option
):
    """A discarded dW must not overflow when the confirmed foot has dW=0."""
    torch = pytest.importorskip("torch")
    ops = pytest.importorskip("rtgeomdl.torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    p = np.array([[16., 0.], [17., 0.]])
    t = np.array([[16.4921875, 1e-9]])
    k = [0., 0., 1., 1.]
    w = np.array([1., 2.]) * 2.**weight_exp
    curve = rt.NurbsCurve(1, p, k, w)
    default = curve.project_points_batch(t)
    opts = {"max_iter": 63, "init_u": default.params, "point_tol": 1e-12}
    kwargs = {option: opts[option]}
    solved = curve.project_points_batch(t, **kwargs)
    assert default.converged[0] and solved.converged[0]
    same_foot = np.array_equal(solved.params, default.params)
    if option != "init_u":
        assert same_foot

    x = torch.tensor(t, device=device, requires_grad=True)
    controls = torch.tensor(p, device=device)
    for fn in (ops.project_curve, ops.project_curve_distance):
        # The two evaluation paths round the translated residual differently.
        # Compare each one against its own default projection.
        def backward(track, options):
            weights = torch.tensor(w, device=device, requires_grad=track)
            out = fn(x, controls, k, 1, weights, **options)
            d = out[2] if isinstance(out, tuple) else out
            args = (x, weights) if track else (x,)
            return torch.autograd.grad(d.sum() * 2.**seed_exp, args)

        # An explicit start at the default result can take another step
        # on some platforms. Use that platform's supplied-u VJP, including
        # its overflow diagnostic, when the parameters actually differ.
        vjp = rt.project_curve_vjp if fn is ops.project_curve else rt.project_curve_distance_vjp
        try:
            ref = vjp(curve, t, solved.params, grad_dist=np.array([2.**seed_exp]))
        except ValueError as error:
            assert not same_foot and "non-finite" in str(error) and "grad_weights" in str(error)
            for track in (False, True):
                with pytest.raises(ValueError) as caught:
                    backward(track, kwargs)
                assert str(caught.value) == str(error)
            continue
        if same_foot:
            np.testing.assert_array_equal(ref.grad_weights, [0., 0.])
        assert np.isfinite(ref.grad_targets).all() and ref.grad_targets[0, 1] > 0
        dx, dw = backward(True, kwargs)
        torch.testing.assert_close(dw, dw.new_tensor(ref.grad_weights), rtol=0., atol=0.)
        torch.testing.assert_close(dx, dx.new_tensor(ref.grad_targets), rtol=0., atol=0.)
        dx_only, = backward(False, kwargs)
        torch.testing.assert_close(dx_only, dx, rtol=0., atol=0.)


@pytest.mark.parametrize("track_weights", [False, True])
def test_nondefault_line_keeps_genuine_weight_overflow(track_weights):
    torch = pytest.importorskip("torch")
    ops = pytest.importorskip("rtgeomdl.torch")
    p = torch.tensor([[0., 0.], [1., 0.]], dtype=torch.float64)
    x = p.new_tensor([[.5, .25]], requires_grad=True)
    w = p.new_full((2,), 2.**-1030, requires_grad=track_weights)
    u, _, _ = ops.project_curve(x, p, [0., 0., 1., 1.], 1, w, max_iter=63)
    with pytest.raises(ValueError, match="non-finite.*grad_weights"):
        torch.autograd.grad(u.sum(), (x, w) if track_weights else (x,))
