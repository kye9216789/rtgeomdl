import math

import numpy as np
import pytest


CTRL = np.array(
    [
        [-0.1915072649717331, -1.0879446268081665, 0.6377395391464233],
        [0.8622102737426758, 0.12416490167379379, 0.4123621881008148],
        [-0.3634571433067322, -0.5604807734489441, -2.7888739109039307],
        [0.5023143887519836, -0.27350085973739624, 1.2099498510360718],
        [1.0067683458328247, -0.06817445158958435, -0.05977378040552139],
        [0.235765278339386, 1.9173884391784668, -1.6591532230377197],
        [1.7934966087341309, 0.04121345654129982, -0.37552550435066223],
    ],
    dtype=np.float32,
)
WEIGHTS = np.array(
    [
        0.7231652736663818,
        1.0343104600906372,
        1.4141227006912231,
        1.2403093576431274,
        1.2171932458877563,
        1.2410334348678589,
        0.8127628564834595,
    ],
    dtype=np.float32,
)
UPSTREAM = np.array(
    [
        [
            [1.6415287256240845, 0.5320950746536255, -0.4916308522224426],
            [-0.34028273820877075, 1.1363608837127686, -1.412859320640564],
            [-1.0446354150772095, 0.02737102285027504, 0.5962570905685425],
            [-0.3042656183242798, -0.02193376235663891, 0.0002285333612235263],
        ],
        [
            [-1.269204020500183, 0.5615763664245605, 0.8636347055435181],
            [0.7196604609489441, 1.1387232542037964, -0.12625089287757874],
            [-0.7024895548820496, -0.1733318269252777, -0.9375243186950684],
            [0.11494661867618561, 1.28904390335083, -0.47623565793037415],
        ],
        [
            [0.6035069227218628, -0.2724059224128723, -1.2319260835647583],
            [-0.41414594650268555, -0.17095239460468292, 0.7990617752075195],
            [1.0630886554718018, -0.8678929209709167, 1.9696775674819946],
            [1.183842420578003, -1.0200965404510498, 0.0010927944676950574],
        ],
    ],
    dtype=np.float32,
)

KNOTS = [0.0] * 4 + [0.5] * 3 + [1.0] * 4
REPEAT = np.array([0.5 - 2**-24, 0.5, 0.5 + 2**-24])
EXACT = -6.418185523836804e-7


def cases():
    for d in (0, 3):
        yield f"repeat{d}", KNOTS, REPEAT, CTRL, WEIGHTS, UPSTREAM[:, : d + 1]
    smooth = [0.0] * 4 + [0.25, 0.5, 0.75] + [1.0] * 4
    grid = np.linspace(0.03, 0.97, 17)
    rng = np.random.default_rng(358)
    cot = rng.normal(size=(17, 3, 3)).astype("f")
    for offset in (-1e4, 1e4):
        yield f"shift{offset}", KNOTS, REPEAT, CTRL + offset, WEIGHTS, UPSTREAM
        yield f"smooth{offset}", smooth, grid, CTRL + offset, WEIGHTS, cot
    for scale in (0.001, 1000.0):
        yield f"scale{scale}", KNOTS, REPEAT, CTRL * scale, WEIGHTS, UPSTREAM
    for knots, centers in [
        (KNOTS, [0.5]),
        ([0.0] * 4 + [0.25] * 3 + [0.75] * 3 + [1.0] * 4, [0.25, 0.75]),
    ]:
        n = len(knots) - 4
        p = rng.normal(size=(n, 3)).astype("f")
        w = rng.uniform(0.5, 2, n).astype("f")
        for h in (2**-24, 1e-4, 1e-3):
            s = np.array([c + delta for c in centers for delta in (-h, 0, h)])
            yield (
                f"kink{n}_{h}",
                knots,
                s,
                p,
                w,
                rng.normal(size=(len(s), 4, 3)).astype("f"),
            )
    for extra in ([], [0.25]):
        s = np.r_[0.0, np.geomspace(2**-24, 0.003, 15), extra]
        w = WEIGHTS.copy()
        w[1] = 4096
        g = rng.normal(size=(len(s), 1, 3)).astype("f")
        yield f"shared_window{len(s)}", KNOTS, s, CTRL, w, g
    yield "endpoints", KNOTS, np.array([0.0, 0.5, 1.0]), CTRL, WEIGHTS, UPSTREAM
    for seed in range(20):
        rng = np.random.default_rng(seed)
        yield (
            f"random{seed}",
            smooth,
            grid,
            rng.normal(size=CTRL.shape).astype("f"),
            rng.uniform(0.5, 2, 7).astype("f"),
            cot,
        )
    yield "ratio", smooth, grid, CTRL, np.geomspace(1, 4096, 7).astype("f"), cot
    yield (
        "mixed_ratio",
        KNOTS,
        np.array([0.499, 0.5, 0.675]),
        CTRL,
        np.array([1, 1, 4096, 1, 1, 1, 1], dtype="f"),
        UPSTREAM,
    )
    for x in (1e4, 1e6):
        p = CTRL.copy()
        p[0] = x
        yield f"outlier{x}", KNOTS, REPEAT, p, WEIGHTS, UPSTREAM
        yield f"bulk{x}", smooth, grid, p, WEIGHTS, cot


def reference(knots, s, p, w, g):
    spline = pytest.importorskip("scipy.interpolate").BSpline(knots, np.eye(len(w)), 3)
    p = p.astype(float)
    basis = [spline(s, k) for k in range(g.shape[1])]
    den = [b @ w for b in basis]
    ratios = []
    differences = p[:, None] - p[None, :]
    residuals = []
    for k, b in enumerate(basis):
        r = b.copy()
        for j in range(1, k + 1):
            r -= math.comb(k, j) * den[j][:, None] * ratios[k - j]
        ratios.append(r / den[0][:, None])
        rational = ratios[k] * w
        residuals.append(np.einsum("mj,ijd->mid", rational, differences))
        dw = sum(
            math.comb(k, j) * ratios[k - j][:, :, None] * residuals[j]
            for j in range(k + 1)
        )
        yield rational @ p, rational.T @ g[:, k], np.einsum("mid,md->i", dw, g[:, k])


def evaluate(backend, knots, s, p, w, g):
    d = g.shape[1] - 1
    if backend == "jax":
        jax = pytest.importorskip("jax")
        from rtgeomdl.jax.layers import make_curve_eval_fn

        with jax.enable_x64(False):
            fn = make_curve_eval_fn(knots, 3, s, deriv_order=d)
            y, pull = jax.vjp(fn, jax.numpy.asarray(p), jax.numpy.asarray(w))
            for k in range(d + 1):
                v = np.zeros_like(g)
                v[:, k] = g[:, k]
                yield tuple(
                    map(np.asarray, (y[:, k] if d else y, *pull(v if d else v[:, 0])))
                )
    else:
        torch = pytest.importorskip("torch")
        from rtgeomdl.torch.layers import NurbsCurveLayer

        if backend == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        if backend == "mps" and not torch.backends.mps.is_available():
            pytest.skip("MPS unavailable")
        layer = NurbsCurveLayer(
            knots, 3, s, deriv_order=d, dtype=torch.float32, device=backend
        )
        inputs = tuple(
            torch.tensor(a, device=backend, requires_grad=True) for a in (p, w)
        )
        y = layer(*inputs)
        for k in range(d + 1):
            z = y[:, k] if d else y
            grads = torch.autograd.grad(
                z, inputs, torch.tensor(g[:, k], device=backend), retain_graph=k < d
            )
            yield tuple(a.detach().cpu().numpy() for a in (z, *grads))


MPS = pytest.param("mps", marks=pytest.mark.requires_capability("mps"))
BACKENDS = ["cpu", MPS, pytest.param("cuda", marks=pytest.mark.requires_capability("cuda")), "jax"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("d", [0, 3])
def test_mixed_exact_rows(backend, d):
    for outlier, scale in [(False, 1e-6), (True, 1e-3)]:
        p = CTRL.copy()
        if outlier:
            p[-1] = 1000
        previous = None
        for extra in ([], [0.49999999]):
            s = np.array([0, 0.25, 0.5, 0.75, 1, *extra])
            g = np.zeros((len(s), d + 1, 3), dtype="f")
            g[::2] = UPSTREAM[:, : d + 1]
            g[1, 0] = scale * g[0, 0]
            args = KNOTS, s, p, WEIGHTS, g
            for k, (actual, expected) in enumerate(
                zip(evaluate(backend, *args), reference(*args), strict=True)
            ):
                for a, b in zip(actual, expected, strict=True):
                    assert np.max(abs(a - b)) <= 1e-5 * np.max(abs(b))
                if k == 0:
                    y, dp, dw = actual
                    np.testing.assert_array_equal(y[::2], p[::3])
                    assert dw[-1] == 0
                    if previous is not None:
                        for a, b in zip((y[:5], dp, dw), previous, strict=True):
                            np.testing.assert_allclose(a, b, rtol=1e-5, atol=0)
                    previous = actual
            g[1] = 0
            _, dp, dw = next(evaluate(backend, *args))
            np.testing.assert_array_equal(dw, 0)
            np.testing.assert_array_equal(dp[::3], g[::2, 0])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("u", [0.0, 0.001])
def test_extreme_local_control_range(backend, u):
    p = np.array([-2e38, 2e38, 0, 0], dtype="f")[:, None]
    args = [0] * 4 + [1] * 4, [u], p, np.ones(4, "f"), np.ones((1, 1, 1), "f")
    actual = next(evaluate(backend, *args))
    expected = next(reference(*args))
    for a, b in zip(actual, expected, strict=True):
        assert np.isfinite(a).all()
        np.testing.assert_allclose(a, b, rtol=5e-5, atol=0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_curve_stability(backend):
    for name, *args in cases():
        for k, (actual, expected) in enumerate(
            zip(evaluate(backend, *args), reference(*args), strict=True)
        ):
            if name.startswith("repeat") and k == 0:
                assert abs(actual[2][3].item() - EXACT) < abs(EXACT) * 1e-6
            for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
                error = np.max(abs(a - b))
                assert error <= 1e-5 * np.max(abs(b)) + 1e-13, (
                    name,
                    k,
                    i,
                    error,
                    np.max(abs(b)),
                )


@pytest.mark.parametrize("device", ["cpu", MPS])
def test_local_autocast_backward(device):
    torch = pytest.importorskip("torch")
    from rtgeomdl.torch.layers import NurbsCurveLayer

    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    layer = NurbsCurveLayer(KNOTS, 3, REPEAT, deriv_order=3, device=device, dtype=torch.float32)
    inputs = tuple(
        torch.tensor(a, device=device).expand(2, *a.shape).clone().requires_grad_()
        for a in (CTRL, WEIGHTS)
    )
    dtype = torch.bfloat16 if device == "cpu" else torch.float16
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        expected = layer(*inputs)
        grads = torch.autograd.grad(expected.sum(), inputs)
        with torch.autocast(device, dtype=dtype):
            actual = layer(*inputs)
            amp_grads = torch.autograd.grad(actual.sum(), inputs)
        for a, b in zip((actual, *amp_grads), (expected, *grads), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def check_transformed_amp(device, precision, transform, params, order, scale=1):
    torch = pytest.importorskip("torch")
    from rtgeomdl.torch.layers import NurbsCurveLayer

    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    layer = NurbsCurveLayer(KNOTS, 3, params, deriv_order=order, device=device, dtype=torch.float32)
    inputs = tuple(
        torch.tensor(a, device=device).expand(2, *a.shape).clone().requires_grad_()
        for a in (CTRL, WEIGHTS)
    )

    def loss(p, w):
        y = layer(p, w)
        return y.sum() * scale, y

    compile_graph = transform in ("compile", "compile_vmap")
    fn = torch.vmap(layer) if transform in ("vmap", "compile_vmap") else layer

    def run(enabled):
        with torch.autocast(device, dtype=getattr(torch, precision), enabled=enabled):
            if transform == "grad":
                grads, y = torch.func.grad(loss, argnums=(0, 1), has_aux=True)(*inputs)
            else:
                y = fn(*inputs)
                grads = torch.autograd.grad(y.sum() * scale, inputs)
            return y, *grads

    if compile_graph:
        torch._dynamo.reset()
    try:
        if compile_graph:
            fn = torch.compile(fn, fullgraph=True, backend="aot_eager")
        expected = run(False)
        actual = run(True)
        for a, b in zip(actual, expected, strict=True):
            assert torch.isfinite(a).all()
            torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)
    finally:
        if compile_graph:
            torch._dynamo.reset()


@pytest.mark.parametrize("scale", [1, 16])
@pytest.mark.parametrize("device,precision", [
    ("cpu", "bfloat16"),
    pytest.param("mps", "float16", marks=pytest.mark.requires_capability("mps")),
    pytest.param("cuda", "float16", marks=pytest.mark.requires_capability("cuda")),
    pytest.param("cuda", "bfloat16", marks=pytest.mark.requires_capability("cuda")),
])
def test_local_vmap_autocast_backward(device, precision, scale):
    check_transformed_amp(device, precision, "vmap", REPEAT, 3, scale)


@pytest.mark.parametrize("device", ["cpu", MPS])
def test_local_func_grad_autocast(device):
    precision = "bfloat16" if device == "cpu" else "float16"
    check_transformed_amp(device, precision, "grad", REPEAT, 3)


@pytest.mark.parametrize("device", ["cpu", MPS])
@pytest.mark.parametrize("transform", ["compile", "vmap", "compile_vmap"])
def test_shared_support_autocast_backward(device, transform):
    precision = "bfloat16" if device == "cpu" else "float16"
    check_transformed_amp(device, precision, transform, np.linspace(0.0001, 0.003, 8), 0)


@pytest.mark.parametrize("params", [REPEAT, np.r_[REPEAT, 0.23]])
def test_torch_transforms(params):
    torch = pytest.importorskip("torch")
    from rtgeomdl.torch.layers import NurbsCurveLayer

    layer = NurbsCurveLayer(KNOTS, 3, params, deriv_order=2)
    p = torch.tensor(CTRL.T.copy(), dtype=torch.double).T.requires_grad_()
    w = (
        torch.tensor(WEIGHTS, dtype=torch.double)
        .repeat_interleave(2)[::2]
        .requires_grad_()
    )
    assert not p.is_contiguous() and not w.is_contiguous()
    assert torch.autograd.gradgradcheck(layer, (p, w), fast_mode=True)
    inputs = (torch.stack((p, p + 1)), torch.stack((w, 2 * w)))
    expected = layer(*inputs)
    torch.testing.assert_close(torch.vmap(layer)(*inputs), expected)
    torch._dynamo.reset()
    try:
        compiled = torch.compile(layer, backend="aot_eager", fullgraph=True)
        actual = compiled(*inputs)
        torch.testing.assert_close(actual, expected)
        for y, z in zip(
            torch.autograd.grad(actual.sum(), inputs),
            torch.autograd.grad(expected.sum(), inputs),
        ):
            torch.testing.assert_close(y, z)
    finally:
        torch._dynamo.reset()
    assert layer(inputs[0][:0], inputs[1][:0]).shape == (0, len(params), 3, 3)
    events = []
    layer(p, w, on_backward=lambda *args: events.append(args)).sum().backward()
    assert len(events) == 1
    assert events[0][0] == ("banded" if len(params) == 3 else "dense")


@pytest.mark.parametrize("params", [REPEAT, np.r_[REPEAT, 0.23]])
def test_jax_transforms(params):
    jax = pytest.importorskip("jax")
    from rtgeomdl.jax.layers import make_curve_eval_fn

    fn = make_curve_eval_fn(KNOTS, 3, params, deriv_order=2)
    p, w = map(jax.numpy.asarray, (CTRL, WEIGHTS))
    grad = jax.grad(lambda x, y: fn(x, y).sum(), argnums=(0, 1))
    for transform in (fn, grad):
        graph = jax.make_jaxpr(transform)(p, w)
        assert "callback" not in str(graph)
        dots = [
            e.params["precision"]
            for e in graph.jaxpr.eqns
            if e.primitive.name == "dot_general"
        ]
        assert dots and all(d == (jax.lax.Precision.HIGHEST,) * 2 for d in dots)
        batch = jax.jit(jax.vmap(transform))(p[None], w[None])
        for a, b in zip(jax.tree.leaves(batch), jax.tree.leaves(transform(p, w))):
            np.testing.assert_allclose(a[0], b, rtol=1e-5, atol=1e-4)
    assert fn(p[None][:0], w[None][:0]).shape == (0, len(params), 3, 3)


@pytest.mark.cuda_graph
@pytest.mark.requires_capability("cuda")
def test_cuda_graph():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from rtgeomdl.torch.layers import NurbsCurveLayer

    inputs = tuple(
        torch.tensor(a, device="cuda", requires_grad=True) for a in (CTRL, WEIGHTS)
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for params in (REPEAT, np.r_[REPEAT, 0.23]):
            layer = NurbsCurveLayer(
                KNOTS, 3, params, deriv_order=3, device="cuda", dtype=torch.float32
            )
            for _ in range(3):
                expected = torch.autograd.grad(layer(*inputs).sum(), inputs)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                actual = torch.autograd.grad(layer(*inputs).sum(), inputs)
            graph.replay()
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b)
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize("backend", ["cpu", "jax"])
@pytest.mark.parametrize("s", [[0.001], [0.4], [0.001, 0.4]])
def test_infinite_box_origin(backend, s):
    p = np.full((4, 2), [np.inf, -np.inf], dtype="f")
    w = np.ones(4, dtype="f")
    g = np.ones((len(s), 1, 2), dtype="f")
    y, _, _ = next(evaluate(backend, [0.0] * 4 + [1.0] * 4, s, p, w, g))
    np.testing.assert_array_equal(y, p[: len(s)])


@pytest.mark.parametrize("backend", ["cpu", MPS, "jax"])
def test_curve_box_origin(backend):
    inf = np.inf
    bounds = np.array(
        [[2, -7, -3, -inf, 5, inf, -inf, np.nan], [7, -2, 4, -5, inf, inf, -inf, 3]],
        dtype="f",
    )
    if backend == "jax":
        jax = pytest.importorskip("jax")
        from rtgeomdl.jax.layers import _curve_box_origin

        origin = _curve_box_origin(jax.numpy.asarray(bounds))
    else:
        torch = pytest.importorskip("torch")
        from rtgeomdl.torch.layers import _curve_box_origin

        if backend == "mps" and not torch.backends.mps.is_available():
            pytest.skip("MPS unavailable")
        origin = _curve_box_origin(
            torch.tensor(bounds, device=backend, requires_grad=True)
        )
        assert not origin.requires_grad
        origin = origin.cpu().numpy()
    np.testing.assert_array_equal(origin, [[2, -2, 0, -5, 5, 0, 0, 0]])


@pytest.mark.parametrize("d", [0, 2])
def test_clamped_bulk_anchor_plan(d):
    torch = pytest.importorskip("torch")
    from rtgeomdl.torch.layers import NurbsCurveLayer

    knots = np.r_[np.zeros(3), np.linspace(0, 1, 30), np.ones(3)]
    grid = np.linspace(0, 1, 1024)
    layer = NurbsCurveLayer(knots, 3, grid, deriv_order=d, dtype=torch.float32)
    assert layer.exact_indices[1].tolist() == [0, 31]
    assert layer.anchor_indices.tolist() == ([0, 1023] if d else [])
    grid[1] = 2**-24
    near = NurbsCurveLayer(knots, 3, grid, deriv_order=d, dtype=torch.float32)
    assert near.anchor_indices.tolist() == ([0, 1, 1023] if d else [1])
