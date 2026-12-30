import io
import itertools
import math

import numpy as np
import pytest
from scipy.interpolate import BSpline

torch = pytest.importorskip("torch")
api = pytest.importorskip("rtgeomdl.torch")

K = [0.0, 0.0, 0.0, 0.13, 0.6, 1.0, 1.0, 1.0]
F64 = torch.float64


@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_fullgraph(owned, device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    torch.manual_seed(400)
    dtype = F64 if device == "cpu" else torch.float32
    bank = api.NurbsCurveBank(
        2,
        2,
        5,
        2,
        rational=True,
        learnable_ctrlpts=owned,
        learnable_weights=True,
        input_map="atan",
        dtype=dtype,
        device=device,
    )
    convex = api.ConvexControlPoints(torch.tensor(K, dtype=dtype, device=device), 2)
    bounded = api.BoundedControlPoints(-2, 3)
    monotone = api.MonotoneControlPoints()
    basis = api.BSplineBasis(K, 2, dtype=dtype, device=device, layout="bank")
    u = torch.tensor(
        [[0.32, 0.23], [0.45, 0.8]], dtype=dtype, device=device, requires_grad=True
    )
    theta = (
        torch.linspace(-1, 1, 20, dtype=dtype, device=device)
        .reshape(2, 5, 2)
        .requires_grad_()
    )

    def compute(x, raw):
        mapped = api.input_map(x, 0.0, 1.0, "real.rational")
        y = bank(x, None if owned else raw, order=1)
        b = basis(mapped, format="dense", order=1)
        z = api.eval_curve_bank(mapped, convex(raw), basis.knots, 2)
        return (
            y.square().sum() + b.square().sum() + z.sum() + bounded(monotone(raw)).sum()
        )

    args = (u, theta, *bank.parameters())
    expected = compute(u, theta)
    grads = torch.autograd.grad(expected, args)
    compiled = torch.compile(compute, fullgraph=True, backend="aot_eager")
    actual = compiled(u, theta)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, args), grads)


@pytest.mark.parametrize("order", [None, 0, 1, 2])
@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize(
    "batched,per_curve,single",
    [(False, False, False), (True, True, False), (False, True, True)],
)
def test_bank_against_scipy(order, rational, batched, per_curve, single):
    u = torch.tensor([[0.22, 0.31], [0.81, 0.55]], dtype=F64)
    p = torch.arange(40, dtype=F64).reshape(2, 2, 5, 2).sin()
    k = torch.tensor([K, [0.0, 0.0, 0.0, 0.24, 0.49, 1.0, 1.0, 1.0]], dtype=F64)
    w = torch.linspace(0.6, 1.5, 10, dtype=F64).reshape(2, 5) if rational else None
    if single:
        u = u[:, :1]
    if not batched:
        p = p[0]
    if not per_curve:
        k = k[0]
    actual = api.eval_curve_bank(u, p, k, 2, w, order=order)
    target = np.empty((2, 2, (order or 0) + 1, 2))
    for b, m in np.ndindex(2, 2):
        points = (p[b, m] if batched else p[m]).numpy()
        weights = np.ones(5) if w is None else w[m].numpy()
        spline = BSpline(
            (k[m] if per_curve else k).numpy(),
            np.column_stack((points * weights[:, None], weights)),
            2,
        )
        x = float(u[b, 0 if single else m])
        h = [spline(x, nu=j) for j in range(3)]
        for j in range((order or 0) + 1):
            correction = sum(
                math.comb(j, i) * h[i][-1] * target[b, m, j - i]
                for i in range(1, j + 1)
            )
            target[b, m, j] = (h[j][:-1] - correction) / h[0][-1]
    expected = target[:, :, 0] if order is None else target
    np.testing.assert_allclose(actual.numpy(), expected, rtol=2e-13, atol=2e-13)


@pytest.mark.parametrize("order", [0, 1, 2])
@pytest.mark.parametrize("rational", [False, True])
def test_bank_higher_ad(order, rational):
    plan = api.prepare_curve_knots(K, 2, dtype=F64)
    u = torch.tensor([[0.23, 0.72]], dtype=F64, requires_grad=True)
    p = torch.linspace(-0.4, 0.6, 10, dtype=F64).reshape(2, 5, 1).sin().requires_grad_()
    w = torch.linspace(0.9, 1.2, 5, dtype=F64, requires_grad=True)
    args = (u, p, w) if rational else (u, p)

    def f(x, points, weights=None):
        return api.eval_curve_bank(x, points, plan, 2, weights, order=order)

    first = torch.autograd.grad(f(*args).square().sum(), args, create_graph=True)
    assert all(
        t.isfinite().all()
        for t in torch.autograd.grad(sum(t.sum() for t in first), args)
    )
    assert torch.autograd.gradcheck(f, args)
    assert torch.autograd.gradgradcheck(f, args)


@pytest.mark.parametrize("degree", range(6))
@pytest.mark.parametrize("order", [None, 0, 1, 2])
@pytest.mark.parametrize("layout", ["queries", "bank"])
def test_basis(degree, order, layout):
    k = torch.tensor(
        [[0.0] * (degree + 1) + [mid] + [1.0] * (degree + 1) for mid in (0.2, 0.7)],
        dtype=F64,
    )
    u = torch.tensor([[0.0, 0.7], [0.2, 1.0]], dtype=F64, requires_grad=True)
    module = api.BSplineBasis(k, degree, layout=layout)
    span, local = module(u, order=order)
    dense = api.bspline_basis(u, k, degree, layout=layout, format="dense", order=order)
    assert span.shape == u.shape
    columns = span[..., None] - degree + torch.arange(degree + 1)
    if order is not None:
        columns = columns.unsqueeze(-2).expand_as(local)
    assert torch.equal(dense, torch.zeros_like(dense).scatter(-1, columns, local))
    rows = dense.unsqueeze(-2) if order is None else dense
    sums = rows.sum(-1)
    expected = torch.zeros_like(sums)
    expected[..., 0] = 1
    torch.testing.assert_close(sums, expected, rtol=0, atol=2e-13)
    for i, j in np.ndindex(2, 2):
        spline = BSpline(
            k[j if layout == "bank" else i].numpy(), np.eye(degree + 2), degree
        )
        for d in range((order or 0) + 1):
            ref = spline(u[i, j].item(), nu=d) if d <= degree else np.zeros(degree + 2)
            np.testing.assert_allclose(
                rows[i, j, d].detach().numpy(), ref, atol=2e-13, rtol=2e-13
            )
    assert torch.autograd.grad(dense.sum(), u)[0].isfinite().all()


@pytest.mark.parametrize(
    "mode",
    [
        "none",
        "clamp",
        "sigmoid",
        "tanh",
        "atan",
        "real.arctan",
        "real.rational",
        "nonneg.rational",
        torch.sigmoid,
    ],
)
def test_maps(mode):
    x = torch.tensor(
        [-math.inf, -1e6, -1.0, 0.0, 1.0, 1e6, math.inf, math.nan],
        dtype=F64,
        requires_grad=True,
    )
    result = api.input_map(x, -1.0, 1.0, mode)
    grad = torch.autograd.grad(result.sum(), x)[0]
    assert result[-1].isnan()
    if mode == "none":
        assert torch.equal(result[:-1], x[:-1])
        assert (grad == 1).all()
    else:
        start = 3 if mode == "nonneg.rational" else 0
        assert result[:start].isnan().all()
        assert result[start] == -1 and result[-2] == 1
        assert result[start:-1].isfinite().all() and (grad[start:-1] >= 0).all()
        assert grad[0] == grad[-2] == 0
        if mode == "clamp":
            assert grad[:-1].tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0]
        elif mode == "nonneg.rational":
            assert grad[3] == 2 and grad[4] == 0.5
        elif mode in ("atan", "real.arctan"):
            assert result[4] == 0.5
            assert grad[5].item() == pytest.approx(
                2 / math.pi / (1 + 1e12), rel=1e-12, abs=0
            )
        elif mode == "real.rational":
            assert grad[5].item() == pytest.approx((1 + 1e12) ** -1.5, rel=1e-12, abs=0)
    points = (
        [0.2, 1.0, 2.0] if mode == "nonneg.rational" else [-1.1, -0.8, 0.0, 0.9, 1.2]
    )
    z = torch.tensor(points, dtype=F64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a: api.input_map(a, -1.0, 1.0, mode), (z,))


@pytest.mark.parametrize(
    "mode", ["atan", "real.rational", "nonneg.rational", "sigmoid", "tanh"]
)
def test_extreme_maps(mode):
    limit = torch.finfo(F64).max
    x = torch.tensor([-limit, limit, math.nan], dtype=F64, requires_grad=True)
    y = api.input_map(x, 1.0, 3.0, mode)
    assert y[1] == 3
    assert y[0].isnan() if mode == "nonneg.rational" else y[0] == 1
    assert torch.equal(torch.autograd.grad(y.sum(), x)[0], torch.zeros_like(x))


@pytest.mark.parametrize("reverse", [False, True])
def test_structural_constraints(reverse):
    raw = torch.linspace(-2, 2, 30, dtype=F64).reshape(3, 5, 2).requires_grad_()
    k = torch.tensor(K, dtype=F64)
    sign = -1 if reverse else 1
    monotone = api.MonotoneControlPoints(decreasing=reverse, min_step=0.2)
    bounded = api.BoundedControlPoints(-0.5, 0.4)
    convex = api.ConvexControlPoints(k, 2, concave=reverse)
    assert (monotone(raw).diff(dim=-2) * sign >= 0.2).all()
    assert ((bounded(raw) >= -0.5) & (bounded(raw) <= 0.4)).all()
    p = convex(raw)
    widths = k[3:-1] - k[1:-3]
    velocities = 2 * p.diff(dim=-2) / widths[:, None]
    torch.testing.assert_close(velocities[:, 0], raw[:, 1])
    torch.testing.assert_close(
        sign * velocities.diff(dim=-2),
        torch.logaddexp(raw[:, 2:], torch.zeros_like(raw[:, 2:])),
    )
    x = torch.linspace(0.001, 0.999, 101, dtype=F64)[:, None]
    bank = api.NurbsCurveBank(
        3, 2, 5, 2, knots=k, parameterization=convex, learnable_ctrlpts=False
    )
    assert (sign * bank(x, raw, order=2)[..., 2, :] >= 0).all()
    weights = torch.linspace(0.3, 2.0, 5, dtype=F64)
    slopes = api.eval_curve_bank(x, monotone(raw), k, 2, weights, order=1)[..., 1, :]
    assert (sign * slopes >= 0).all()
    for transform in (monotone, bounded, convex):
        layer = torch.nn.Module()
        layer.register_parameter("points", torch.nn.Parameter(raw.detach().clone()))
        torch.nn.utils.parametrize.register_parametrization(layer, "points", transform)
        torch.testing.assert_close(layer.points, transform(raw))
        assert torch.autograd.gradcheck(transform, (raw,), fast_mode=True)


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("owned", [False, True])
def test_training_and_move(owned, device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    torch.manual_seed(400)
    bank = api.NurbsCurveBank(
        2,
        2,
        5,
        1,
        knots=K,
        learnable_ctrlpts=owned,
        rational=True,
        learnable_weights=True,
        input_map="sigmoid",
    )
    basis = api.BSplineBasis(K, 2, layout="bank")
    bank.to(device)
    basis.to(device)
    assert bank.knots.device.type == device
    x = torch.linspace(-1, 1, 12, device=device).reshape(6, 2).requires_grad_()
    external = (
        None if owned else torch.zeros(6, 2, 5, 1, device=device, requires_grad=True)
    )
    params = list(bank.parameters()) + ([] if owned else [external])
    optimizer = torch.optim.SGD(params, lr=0.2)
    losses = []
    for _ in range(6):
        optimizer.zero_grad()
        loss = (bank(x, external) - 1).square().mean()
        loss.backward()
        assert all(t.grad.isfinite().all() for t in [x, *params])
        optimizer.step()
        losses.append(loss.item())
    assert all(a > b for a, b in itertools.pairwise(losses))
    y = bank(x, external, order=2)
    b = basis(x.sigmoid(), order=2, format="dense")
    bank.cpu().to(dtype=F64)
    basis.cpu().to(dtype=F64)
    raw = None if owned else external.cpu().double()
    torch.testing.assert_close(
        y.cpu().double(), bank(x.cpu().double(), raw, order=2), rtol=3e-5, atol=1e-5
    )
    torch.testing.assert_close(
        b.cpu().double(),
        basis(x.cpu().double().sigmoid(), order=2, format="dense"),
        rtol=3e-5,
        atol=1e-5,
    )


def test_state_and_initializers():
    torch.manual_seed(400)
    first = api.NurbsCurveBank(2, 2, 5, 1)
    torch.manual_seed(400)
    second = api.NurbsCurveBank(2, 2, 5, 1)
    assert torch.equal(first.ctrlpts, second.ctrlpts)
    assert first.ctrlpts.abs().max() <= 1 / math.sqrt(5)
    k = [0.0, 0.0, 0.0, 0.4, 0.8, 0.8, 1.0, 1.0]
    bank = api.NurbsCurveBank(
        2,
        2,
        5,
        1,
        knots=k,
        init=lambda t: t.fill_(2.0),
        rational=True,
        learnable_weights=True,
    )
    assert (bank.ctrlpts == 2).all()
    torch.testing.assert_close(
        torch.nn.functional.softplus(bank.weight_logits)
        + torch.finfo(torch.float32).eps,
        torch.ones_like(bank.weight_logits),
    )
    saved = io.BytesIO()
    torch.save(bank.state_dict(), saved)
    saved.seek(0)
    restored = api.NurbsCurveBank(
        2, 2, 5, 1, init="zeros", rational=True, learnable_weights=True
    )
    assert (restored.ctrlpts == 0).all()
    restored.load_state_dict(torch.load(saved, weights_only=True))
    assert restored._last == 3
    u = torch.tensor([0.8, 0.31])
    torch.testing.assert_close(restored(u), bank(u))
    with pytest.raises(ValueError):
        restored.load_state_dict({**bank.state_dict(), "knots": torch.zeros(8)})
    tiny = torch.tensor([0.0, 0.0, 0.5, 0.5 + 1e-10, 1.0, 1.0], dtype=F64)
    with pytest.raises(ValueError):
        api.BSplineBasis(tiny, 1).float()
    with pytest.raises(ValueError):
        api.BSplineBasis([0.0, 0.0, 0.5, 0.6, 1.0, 1.0], 1).load_state_dict(
            {"knots": tiny}
        )


def test_invalid_inputs():
    x = torch.tensor([0.3, 0.6])
    p = torch.zeros(2, 5, 1)
    w = torch.ones(5)
    for bad in (
        lambda: api.NurbsCurveBank(2, 2, 5, 1, learnable_weights=True),
        lambda: api.NurbsCurveBank(2, 2, 5, 1)(x, weights=w),
        lambda: api.NurbsCurveBank(2, 2, 5, 1, rational=True, learnable_weights=True)(
            x, weights=w
        ),
        lambda: api.NurbsCurveBank(2, 2, 5, 1)(x, p),
        lambda: api.NurbsCurveBank(2, 2, 5, 1, learnable_ctrlpts=False)(x),
        lambda: api.NurbsCurveBank(
            2, 2, 5, 1, parameterization=api.ConvexControlPoints(K, 2)
        ),
        lambda: api.NurbsCurveBank(
            2,
            2,
            5,
            1,
            knots=K,
            rational=True,
            parameterization=api.ConvexControlPoints(K, 2),
        ),
        lambda: api.ConvexControlPoints([0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0], 2),
        lambda: api.ConvexControlPoints(K, 1),
        lambda: api.MonotoneControlPoints(min_step=-1),
        lambda: api.BoundedControlPoints(0, math.inf),
        lambda: api.eval_curve_bank(x, p[0], K, 2),
        lambda: api.eval_curve_bank(x[:1], p[:1], K, 2, w.expand(2, 5)),
        lambda: api.eval_curve_bank(x, p, K, 2, order=-1),
        lambda: api.bspline_basis(x, K, False),
        lambda: api.bspline_basis(x, K, 2, layout="auto"),
        lambda: api.bspline_basis(x, K, 2, order=1.5),
        lambda: api.input_map(x, 0.0, 1.0, "unknown"),
    ):
        with pytest.raises(ValueError):
            bad()


def test_empty_and_invalid_rows():
    p = torch.ones(2, 5, 1, requires_grad=True)
    x = torch.empty(0, 1, requires_grad=True)
    y = api.eval_curve_bank(x, p, K, 2, order=0)
    assert y.shape == (0, 2, 1, 1)
    assert api.bspline_basis(x, K, 2, layout="bank", format="dense").shape == (0, 1, 5)
    assert not torch.autograd.grad(y.sum(), p)[0].any()
    x = torch.tensor([-0.2, 0.6], requires_grad=True)
    y = api.eval_curve_bank(x, p, K, 2, input_map="nonneg.rational")
    assert y[0].isnan() and y[1].isfinite()
    dx, dp = torch.autograd.grad(y.sum(), (x, p))
    assert dx[0] == 0 and not dp[0].any()
    b = api.bspline_basis(x, K, 2, format="dense")
    assert b[0].isnan().all() and b[1].isfinite().all()


def test_distinct_domains_and_map_chain_rule():
    k = torch.tensor([[0.0, 0.0, 2.0, 2.0], [3.0, 3.0, 4.0, 4.0]], dtype=F64)
    controls = torch.tensor([[[0.0], [2.0]], [[3.0], [4.0]]], dtype=F64)
    x = torch.zeros(3, 1, dtype=F64, requires_grad=True)
    y = api.eval_curve_bank(x, controls, k, 1, order=1, input_map="sigmoid")
    torch.testing.assert_close(y[..., 0, 0], x.new_tensor([[1.0, 3.5]]).expand(3, 2))
    torch.testing.assert_close(y[..., 1, 0], torch.ones_like(y[..., 1, 0]))
    torch.testing.assert_close(
        torch.autograd.grad(y[..., 0, 0].sum(), x)[0], torch.full_like(x, 0.75)
    )
    b = api.bspline_basis(x, k, 1, layout="bank", format="dense", input_map="sigmoid")
    torch.testing.assert_close(b, x.new_full((3, 2, 2), 0.5))
    invalid = k.clone()
    invalid[1, 0] = math.nan
    z = api.eval_curve_bank(x, controls, invalid, 1, input_map="atan")
    assert z[:, 1].isnan().all() and z[:, 0].isfinite().all()
    torch.testing.assert_close(
        torch.autograd.grad(z.sum(), x)[0], torch.full_like(x, 2 / math.pi)
    )


def test_convex_checkpoint_requires_identical_knots():
    bank = api.NurbsCurveBank(
        1, 2, 5, 1, knots=K, parameterization=api.ConvexControlPoints(K, 2)
    )
    state = bank.state_dict()
    state["parameterization.knots"] = torch.tensor(
        [0.0, 0.0, 0.0, 0.1, 0.5, 1.0, 1.0, 1.0]
    )
    with pytest.raises(ValueError, match="matching knots"):
        bank.load_state_dict(state)


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("kind", ["monotone", "bounded", "convex", "logits"])
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_invalid_raw_pullback(device, kind, bad, index):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    transform = {
        "monotone": api.MonotoneControlPoints(),
        "bounded": api.BoundedControlPoints(0, 1),
        "convex": api.ConvexControlPoints([0.0] * 3 + [1.0] * 3, 2),
        "logits": None,
    }[kind]
    rational = kind == "logits"
    degree = 1 if rational else 2
    bank = api.NurbsCurveBank(
        2, degree, degree + 1, 1, device=device, init="zeros",
        rational=rational, learnable_weights=rational, parameterization=transform,
    )
    raw = bank.weight_logits if rational else bank.ctrlpts
    if rational:
        with torch.no_grad():
            bank.ctrlpts[:, 1] = 1
    u = raw.new_tensor([[0.4]])
    reference = bank(u)[0, 1]
    expected = torch.autograd.grad(reference.sum(), raw)[0]
    with torch.no_grad():
        raw[0, index % raw.shape[1]] = bad
    y = bank(u)
    assert y[0, 0].isnan().all()
    torch.testing.assert_close(y[0, 1], reference, rtol=0, atol=0)
    grad = torch.autograd.grad(y[0, 1].sum(), raw)[0]
    torch.testing.assert_close(grad, expected, rtol=0, atol=0)
    assert not grad[0].count_nonzero()


@pytest.mark.parametrize("degree", [0, 1])
def test_host_knots_preserve_topology(degree):
    a = 2**53
    values = [0, a, a + 1, 2 * a] if not degree else [0, 0, a, a + 1, 2 * a, 2 * a]
    for knots in (values, np.array(values, np.int64), np.array(values, np.uint64)):
        with pytest.raises(ValueError):
            api.prepare_curve_knots(knots, degree, dtype=F64)
    large = [0] * (degree + 1) + [2**63, 2**63 + 1] + [2**64 - 1] * (degree + 1)
    with pytest.raises(ValueError):
        api.prepare_curve_knots(large, degree, dtype=F64)
    for dtype in (bool, complex, str):
        knots = np.repeat(np.array([0, 1], dtype=dtype), degree + 1)
        with pytest.raises(TypeError):
            api.prepare_curve_knots(knots, degree, dtype=F64)
    plan = api.prepare_curve_knots([0] * (degree + 1) + [1] * (degree + 1), degree, dtype=F64)
    assert plan.K.dtype == F64


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("mode", ["jvp", "dual", "requires_grad"])
def test_active_knot_tangent(mode, device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    u = torch.tensor([[0.25]], device=device)
    p = u.new_tensor([[0.0], [1.0]])
    functions = [
        (1, lambda k: api.eval_curve(u[0], p, k, 1)),
        (1, lambda k: api.eval_curve_ders(u[0], p, k, 1)),
        (1, lambda k: api.eval_curve(u, p, k, 1)),
        (1, lambda k: api.eval_curve_ders(u, p, k, 1)),
        (1, lambda k: api.eval_curve_bank(u, p[None], k, 1)),
        (1, lambda k: api.prepare_curve_knots(k, 1, dtype=k.dtype).K),
        (1, lambda k: api.bspline_basis(u, k, 1, format="dense")),
        (0, lambda k: api.bspline_basis(u, k, 0, format="dense")),
        (0, lambda k: api.prepare_curve_knots(k, 0, dtype=k.dtype).K),
        (2, lambda k: api.ConvexControlPoints(k, 2).knots),
    ]
    for degree, fn in functions:
        k = u.new_tensor([0.0, 1.0]).repeat_interleave(degree + 1)
        tangent = torch.ones_like(k)
        with pytest.raises(ValueError, match="constant"):
            if mode == "requires_grad":
                fn(k.requires_grad_())
            elif mode == "jvp":
                torch.func.jvp(fn, (k,), (tangent,))
            else:
                with torch.autograd.forward_ad.dual_level():
                    fn(torch.autograd.forward_ad.make_dual(k, tangent))


def test_fixed_knots_transforms():
    k = torch.tensor([0.0, 0.0, 1.0, 1.0])
    args = torch.tensor([[0.25]]), torch.tensor([[0.0], [1.0]]), torch.ones(2)

    def evaluate(x, p, w):
        return api.eval_curve(x, p, k, 1, w)

    value, tangent = torch.func.jvp(evaluate, args, tuple(map(torch.ones_like, args)))
    torch.testing.assert_close(tangent, torch.full_like(value, 2.0))
    compiled = torch.compile(evaluate, fullgraph=True, backend="aot_eager")
    torch.testing.assert_close(compiled(*args), value)
    batched = torch.vmap(lambda knots: api.eval_curve(*args[:2], knots, 1, args[2]))
    torch.testing.assert_close(batched(k.expand(2, -1)), value.expand(2, *value.shape))


@pytest.mark.parametrize("device,backend", [
    ("cpu", None), ("mps", None), ("cpu", "aot_eager"), ("cpu", "inductor")
])
def test_batched_knot_jvp(device, backend):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    x = torch.tensor([[0.25]], device=device)
    p = x.new_tensor([[0.0], [1.0]])
    knots = x.new_tensor([[0, 0, 1, 1], [0, 0, 2, 2]])

    def jvp(fn, arg):
        return torch.func.jvp(fn, (arg,), (torch.ones_like(arg),))

    def evaluate(u, k):
        return api.eval_curve(u, p, k, 1)

    def batched(u, ks):
        return torch.vmap(lambda k: evaluate(u, k))(ks)

    def batch_jvp(u, ks):
        return torch.vmap(lambda k: jvp(lambda z: evaluate(z, k), u))(ks)

    def jvp_batch(u, ks):
        return jvp(lambda z: batched(z, ks), u)

    def run(fn):
        if backend:
            fn = torch.compile(fn, fullgraph=True, backend=backend)
        return fn(x, knots)

    expected = x.new_tensor([0.25, 0.125])
    torch.testing.assert_close(run(batched).flatten(), expected, rtol=0, atol=0)
    for fn in (batch_jvp, jvp_batch):
        value, tangent = run(fn)
        torch.testing.assert_close(value.flatten(), expected, rtol=0, atol=0)
        torch.testing.assert_close(tangent.flatten(), x.new_tensor([1.0, 0.5]), rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_nested_active_knots(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    x = torch.tensor([[0.5]], device=device)
    p = x.new_tensor([[0.0], [1.0], [0.0]])
    knots = x.new_tensor([[0, 0, 0.5, 1, 1], [0, 0, 1, 2, 2]])

    def jvp(fn, arg):
        return torch.func.jvp(fn, (arg,), (torch.ones_like(arg),))

    def evaluate(u, k):
        return api.eval_curve(u, p, k, 1)

    def query_grad(k):
        return torch.func.grad(lambda u: evaluate(u, k).sum())(x)

    batched = torch.vmap(evaluate, in_dims=(None, 0))
    with pytest.raises(ValueError, match="constant"):
        jvp(lambda k: batched(x, k), knots)
    with pytest.raises(ValueError, match="constant"):
        torch.vmap(lambda k: jvp(lambda a: evaluate(x, a), k))(knots)
    with pytest.raises(ValueError, match="constant"):
        torch.func.grad(lambda k: batched(x, k).sum())(knots)
    with pytest.raises(ValueError, match="constant"):
        torch.vmap(torch.func.grad(lambda k: evaluate(x, k).sum()))(knots)
    with pytest.raises(ValueError, match="constant"):
        jvp(query_grad, knots[0])
    with pytest.raises(ValueError, match="constant"):
        jvp(lambda k: jvp(lambda u: evaluate(u, k), x)[1], knots[0])
    with pytest.raises(ValueError, match="constant"):
        jvp(lambda k: torch.func.grad(lambda u: batched(u, k).sum())(x), knots)
    with pytest.raises(ValueError, match="constant"):
        torch.func.jacfwd(query_grad)(knots[0])
    with torch.autograd.forward_ad.dual_level(), pytest.raises(ValueError, match="constant"):
        query_grad(torch.autograd.forward_ad.make_dual(knots[0], torch.ones_like(knots[0])))


@pytest.mark.parametrize("fn", [api.eval_curve, api.eval_curve_ders])
@pytest.mark.parametrize("dtype", [torch.int64, torch.uint64, torch.bool, torch.complex128])
def test_legacy_native_knots(fn, dtype):
    u = torch.tensor([0.25], dtype=F64)
    p = torch.arange(4, dtype=F64)[:, None]
    k = torch.tensor([0, 0, 1, 1], dtype=dtype)
    if dtype in (torch.bool, torch.complex128):
        with pytest.raises(TypeError):
            fn(u, p[:2], k, 1)
        return
    a = 2**53
    collapsed = torch.tensor([0, 0, a, a + 1, 2 * a, 2 * a], dtype=dtype)
    with pytest.raises(ValueError, match="spans"):
        fn(u.new_tensor([a]), p, collapsed, 1)
    with torch.inference_mode():
        expected = fn(u, p[:2], k.double(), 1)
        torch.testing.assert_close(fn(u, p[:2], k, 1), expected)


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("convex", [False, True])
def test_invalid_control_prefix(device, convex):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    k = torch.tensor([0.0] * 3 + [1.0] * 3, device=device)
    transform = api.ConvexControlPoints(k, 2) if convex else api.MonotoneControlPoints()
    clean = k.new_zeros((2, 3, 2))
    clean[0, 0, 0] = 10
    reference = transform(clean)
    for index, bad in itertools.product(range(3), (math.nan, math.inf, -math.inf)):
        raw = clean.clone()
        raw[0, index, 0] = bad
        y = transform(raw.requires_grad_())
        expected = reference.clone()
        expected[0, index:, 0] = math.nan
        torch.testing.assert_close(y, expected, equal_nan=True, rtol=0, atol=0)
        downstream = torch.autograd.grad(y[0, index:, 0].sum(), raw, retain_graph=True)[0]
        assert not downstream.count_nonzero()
        grad = torch.autograd.grad(y.nansum(), raw)[0]
        assert grad.isfinite().all() and not grad[0, index:, 0].count_nonzero()


def test_resident_exact_host_knots():
    dtype = F64
    a, b = 2**53, 2**63
    mixed = [0, 0, np.float64(a), a + 1, 2 * a, 2 * a]
    for knots in (
        mixed,
        [0, 0, b, b + 1, b + 4096, b + 4096],
        np.asarray(mixed, dtype=object),
        np.asarray(mixed, dtype=np.int64),
        np.asarray(mixed, dtype=np.uint64),
    ):
        with pytest.raises(ValueError):
            api.prepare_curve_knots(knots, 1, dtype=dtype)
    for degree, knots in (
        (0, [False, 1]),
        (1, [False, 0, 1, 1]),
        (1, [0, 0, 1j, 1]),
        (1, np.array([0, 0, 1, 1], dtype="datetime64[ns]")),
    ):
        with pytest.raises(TypeError):
            api.prepare_curve_knots(knots, degree, dtype=dtype)
    for shape in ((1,), (1, 1)):
        u = torch.ones(shape, dtype=dtype)
        p = torch.ones((4, 1), dtype=dtype)
        for fn in (api.eval_curve, api.eval_curve_ders):
            with pytest.raises(ValueError):
                fn(u, p, mixed, 1)
