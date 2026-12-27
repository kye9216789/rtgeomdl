import numpy as np
import pytest


KINK = [0.0] * 4 + [0.5] * 3 + [1.0] * 4
SMOOTH = [0.0] * 4 + [0.25, 0.5, 0.75] + [1.0] * 4
NEAR = np.array([0.5 - 2**-24, 0.5, 0.5 + 2**-24])
MPS = pytest.param("mps", marks=pytest.mark.requires_capability("mps"))
CUDA = pytest.param("cuda", marks=pytest.mark.requires_capability("cuda"))
BACKENDS = ["cpu", MPS, CUDA, "jax"]


def inputs(seed=17017):
    rng = np.random.default_rng(seed)
    return (
        rng.normal(size=(7, 7, 3)).astype("f"),
        rng.uniform(0.5, 1.5, size=(7, 7)).astype("f"),
        rng.normal(size=(3, 3, 3)).astype("f"),
    )


def cases():
    p, w, g = inputs()
    kink = (KINK, KINK, 3, 3, NEAR, NEAR)
    yield "double", kink, p, w, g
    rng = np.random.default_rng(359)
    u, v = np.linspace(0.03, 0.97, 9), np.linspace(0.08, 0.92, 7)
    smooth = (SMOOTH, SMOOTH, 3, 3, u, v)
    h = rng.normal(size=(len(u), len(v), 3)).astype("f")
    for shift in (-1e4, 1e4):
        yield f"double{shift}", kink, p + shift, w, g
        yield f"smooth{shift}", smooth, p + shift, w, h
    for scale in (1e-3, 1e3):
        yield f"scale{scale}", kink, p * scale, w, g
    yield "single", (KINK, SMOOTH, 3, 3, NEAR, v), p, w, h[:3]
    yield "edges", (KINK, KINK, 3, 3, [0, 0.001, 1], [0, 0.23, 1]), p, w, g
    yield "exact", (KINK, KINK, 3, 3, [0, 0.5, 1], [0, 0.5, 1]), p, w, g
    for seed in range(12):
        a, b, _ = inputs(seed)
        yield f"random{seed}", smooth, a, b, h
    yield "ratio", smooth, p, np.geomspace(1, 1024, 49).reshape(7, 7).astype("f"), h
    heavy = np.ones_like(w)
    heavy[1, 0] = 1024
    yield "weighted", (KINK, KINK, 3, 3, [0.001], [0.001]), p, heavy, g[:1, :1]
    outlier = p.copy()
    outlier[0, 0] = 1e6
    yield "outlier", smooth, outlier, w, h
    yield "outlier_far", kink, outlier, w, g
    for extra in ([], [0.49999999]):
        s = [0, 0.25, 0.5, 0.75, 1, *extra]
        cot = np.zeros((len(s), len(s), 3), dtype="f")
        cot[:5:2, :5:2] = g
        cot[1:5:2, 1:5:2] = h[:2, :2] * 1e-6
        outlier[0, 0] = 1000
        yield f"mixed{len(s)}", (KINK, KINK, 3, 3, s, s), outlier.copy(), w, cot
    extreme = np.zeros_like(p)
    extreme[:2, 0, 0] = [-2e38, 2e38]
    for t in (0, 0.001):
        yield (
            f"extreme{t}",
            (KINK, KINK, 3, 3, [t], [t]),
            extreme,
            np.ones_like(w),
            np.ones((1, 1, 3), "f"),
        )

    extra_weight = np.ones_like(w)
    extra_weight[2, 2] = 2
    yield (
        "extreme_weight",
        (KINK, KINK, 3, 3, [0.001], [0.001]),
        extreme,
        extra_weight,
        np.ones((1, 1, 3), "f"),
    )


def reference(args, p, w, g, grid=True):
    spline = pytest.importorskip("scipy.interpolate").BSpline
    ku, kv, du, dv, u, v = args
    bu = spline(ku, np.eye(len(p)), du)(u)
    bv = spline(kv, np.eye(p.shape[1]), dv)(v)
    basis = np.einsum("ia,jb->ijab" if grid else "ia,ib->iab", bu, bv).reshape(
        -1, w.size
    )
    points = p.astype(float).reshape(w.size, -1)
    cot = g.astype(float).reshape(-1, points.shape[-1])
    weighted = basis * w.ravel()
    denom = weighted.sum(1, keepdims=True)
    coeff = weighted / denom
    delta = points[:, None] - points[None, :]
    dw = np.einsum("ti,tj,ijd,td->i", basis / denom, coeff, delta, cot)
    return (
        (coeff @ points).reshape(g.shape),
        (coeff.T @ cot).reshape(p.shape),
        dw.reshape(w.shape),
    )


def torch_device(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    return torch


def evaluate(backend, args, p, w, g, grid=True):
    if backend == "jax":
        jax = pytest.importorskip("jax")
        from rtgeomdl.jax import make_surface_eval_fn

        with jax.enable_x64(False):
            fn = make_surface_eval_fn(*args, grid=grid)
            y, pull = jax.vjp(
                lambda a, b: fn(a[None], b[None])[0], *map(jax.numpy.asarray, (p, w))
            )
            return tuple(map(np.asarray, (y, *pull(jax.numpy.asarray(g)))))
    torch = torch_device(backend)
    from rtgeomdl.torch import NurbsSurfaceLayer

    layer = NurbsSurfaceLayer(*args, grid=grid, device=backend, dtype=torch.float32)
    a, b = (torch.tensor(x, device=backend, requires_grad=True) for x in (p, w))
    y = layer(a[None], b[None])[0]
    grads = torch.autograd.grad(y, (a, b), torch.tensor(g, device=backend))
    return tuple(x.detach().cpu().numpy() for x in (y, *grads))


@pytest.mark.parametrize("backend", BACKENDS)
def test_surface_oracle(backend):
    mixed = None
    for name, *data in cases():
        expected = reference(*data)
        actual = evaluate(backend, *data)
        for value, ref in zip(actual, expected, strict=True):
            assert np.isfinite(value).all(), name
            error = np.max(np.abs(value - ref))
            budget = 2e-5 if name.startswith("extreme") else 2e-6
            assert error <= budget * np.max(np.abs(ref)), (name, error)
        if name == "double":
            assert abs(actual[2][3, 3] / expected[2][3, 3] - 1) < 2e-6
        if name in ("exact", "extreme0"):
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_array_equal(actual[2], 0)
        if name.startswith("mixed"):
            np.testing.assert_array_equal(actual[0][:5:2, :5:2], data[1][::3, ::3])
            if mixed is not None:
                np.testing.assert_allclose(actual[2], mixed, rtol=2e-6, atol=1e-13)
            mixed = actual[2]
            args, _, weights, cot = data
            only_exact = np.zeros_like(cot)
            only_exact[:5:2, :5:2] = cot[:5:2, :5:2]
            np.testing.assert_array_equal(
                evaluate(backend, args, data[1], weights, only_exact)[2], 0
            )


@pytest.mark.parametrize("backend", BACKENDS)
def test_scattered_mixed(backend):
    p, w, g = inputs()
    args = KINK, KINK, 3, 3, [0.5, 0.4999, 0.13], [1, 0.0001, 0.47]
    expected = reference(args, p, w, g[0], False)
    actual = evaluate(backend, args, p, w, g[0], False)
    for value, ref in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value, ref, atol=2e-7, rtol=2e-6)


@pytest.mark.parametrize("s", [NEAR, np.r_[NEAR, 0.23], [0.0, 1.0], [0.001]])
def test_gradgrad_and_empty(s):
    torch = torch_device("cpu")
    from rtgeomdl.torch import NurbsSurfaceLayer

    fn = NurbsSurfaceLayer(KINK, KINK, 3, 3, s, s)
    p, w = (
        torch.tensor(x, dtype=torch.double).transpose(0, 1).requires_grad_()
        for x in inputs()[:2]
    )
    assert not p.is_contiguous() and not w.is_contiguous()
    assert torch.autograd.gradgradcheck(fn, (p, w), fast_mode=True)
    empty = fn(p[None][:0], w)
    assert empty.shape == (0, len(s), len(s), 3)
    for grad in torch.autograd.grad(empty.sum(), (p, w)):
        assert not grad.count_nonzero()


@pytest.mark.parametrize(
    "device,precision",
    [
        ("cpu", "bfloat16"),
        pytest.param("mps", "float16", marks=pytest.mark.requires_capability("mps")),
        pytest.param("cuda", "float16", marks=pytest.mark.requires_capability("cuda")),
        pytest.param("cuda", "bfloat16", marks=pytest.mark.requires_capability("cuda")),
    ],
)
@pytest.mark.parametrize("mode", ["vmap", "grad", "compile", "eager"])
def test_amp(device, precision, mode):
    check_amp(device, precision, mode)
    if mode == "vmap":
        check_amp(device, precision, mode, NEAR)


def check_amp(device, precision, mode, s=None):
    torch = torch_device(device)
    from rtgeomdl.torch import NurbsSurfaceLayer

    if s is None:
        s = np.r_[NEAR, 0.23, 0.001]
    layer = NurbsSurfaceLayer(
        KINK, KINK, 3, 3, s, s, dtype=torch.float32, device=device
    )
    values = tuple(
        torch.tensor(np.stack([x, x * 2]), device=device, requires_grad=True)
        for x in inputs()[:2]
    )
    fn = torch.vmap(layer) if mode == "vmap" else layer

    def run(enabled, scale):
        def loss(p, w):
            y = layer(p, w)
            return y.sum() * scale, y

        with torch.autocast(device, dtype=getattr(torch, precision), enabled=enabled):
            if mode == "grad":
                grads, y = torch.func.grad(loss, (0, 1), has_aux=True)(*values)
            else:
                y = fn(*values)
                grads = torch.autograd.grad(y.sum() * scale, values)
            return y, *(grad / scale for grad in grads)

    if mode == "compile":
        torch._dynamo.reset()
    try:
        if mode == "compile":
            fn = torch.compile(fn, fullgraph=True, backend="aot_eager")
        expected = run(False, 1)
        for scale in (1, 16):
            for a, b in zip(run(True, scale), expected, strict=True):
                assert a.dtype == torch.float32 and torch.isfinite(a).all()
                atol = 2e-12 if s is NEAR and a.ndim == 3 else 2e-6
                torch.testing.assert_close(a, b, rtol=2e-6, atol=atol)
    finally:
        if mode == "compile":
            torch._dynamo.reset()


@pytest.fixture
def deterministic_algorithms():
    torch = pytest.importorskip("torch")
    previous = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn)


@pytest.mark.requires_capability("mps")
def test_deterministic_mps(deterministic_algorithms):
    check_amp("mps", "float16", "vmap")
    s = np.r_[NEAR, 0.25]
    args = KINK, KINK, 3, 3, s, s
    p, w, _ = inputs()
    g = np.ones((len(s), len(s), 3), dtype="f")
    for a, b in zip(
        evaluate("mps", args, p, w, g), reference(args, p, w, g), strict=True
    ):
        np.testing.assert_allclose(a, b, rtol=2e-6, atol=2e-6)


@pytest.mark.requires_capability("cuda")
@pytest.mark.cuda_graph
def test_cuda_graph():
    torch = torch_device("cuda")
    from rtgeomdl.torch import NurbsSurfaceLayer

    values = tuple(
        torch.tensor(a, device="cuda", requires_grad=True) for a in inputs()[:2]
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for s in (NEAR, np.r_[NEAR, 0.23]):
            fn = NurbsSurfaceLayer(
                KINK, KINK, 3, 3, s, s, dtype=torch.float32, device="cuda"
            )
            for _ in range(3):
                torch.autograd.grad(fn(*values).sum(), values)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y = fn(*values)
                grads = torch.autograd.grad(y.sum(), values)
            for _ in range(2):
                with torch.no_grad():
                    values[0].add_(0.25)
                    values[1][3, 3].mul_(2)
                graph.replay()
                expected = fn(*values)
                torch.testing.assert_close(y, expected)
                for a, b in zip(
                    grads, torch.autograd.grad(expected.sum(), values), strict=True
                ):
                    torch.testing.assert_close(a, b)
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize("s", [NEAR, np.r_[NEAR, 0.23]])
def test_jax_transforms(s):
    jax = pytest.importorskip("jax")
    from rtgeomdl.jax import make_surface_eval_fn

    def equations(graph):
        for eqn in graph.eqns:
            yield eqn
            for item in jax.tree_util.tree_leaves(eqn.params):
                inner = getattr(item, "jaxpr", item)
                if hasattr(inner, "eqns"):
                    yield from equations(inner)

    args = KINK, KINK, 3, 3, s, s
    fn = make_surface_eval_fn(*args)
    p, w, _ = inputs()
    g = np.ones((len(s), len(s), 3), dtype="f")
    expected = reference(args, p, w, g)
    values = tuple(jax.numpy.asarray(np.stack([a, a])) for a in (p, w))
    grad = jax.grad(lambda x, y: fn(x, y).sum(), (0, 1))
    for transform in (jax.vmap(fn), jax.vmap(grad)):
        graph = jax.make_jaxpr(transform)(*values)
        dots = []
        for eqn in equations(graph.jaxpr):
            assert "callback" not in eqn.primitive.name
            if eqn.primitive.name == "dot_general":
                dots.append(eqn.params["precision"])
        assert dots and all(pair == (jax.lax.Precision.HIGHEST,) * 2 for pair in dots)
        out = jax.jit(transform)(*values)
        refs = expected[1:] if isinstance(out, tuple) else expected[:1]
        for a, b in zip(jax.tree_util.tree_leaves(out), refs, strict=True):
            np.testing.assert_allclose(a, np.stack([b, b]), rtol=2e-6, atol=2e-6)
    assert fn(values[0][:0], values[1][0]).shape == (0, len(s), len(s), 3)


@pytest.mark.parametrize("backend", BACKENDS)
def test_extreme_surface_pullback(backend):
    p = np.zeros((7, 7, 3), "f")
    p[:2, 0, 0] = [-2e38, 2e38]
    w = np.ones((7, 7), "f")
    for s in ([0.001], [0, 0.001, 0.3]):
        args = KINK, KINK, 3, 3, s, s
        g = np.zeros((len(s), len(s), 3), "f")
        g[s.index(0.001), s.index(0.001), 0] = 2
        for weight in (1.8, 2.0, 2.2):
            w[0, 0] = weight
            actual = evaluate(backend, args, p, w, g)
            expected = reference(args, p, w, g)
            for value, ref in zip(actual, expected, strict=True):
                assert np.isfinite(value).all()
                np.testing.assert_allclose(value, ref, rtol=2e-5, atol=0)


@pytest.mark.parametrize("backend", ["cpu", "jax"])
def test_clustered_constructor(backend):
    import tracemalloc

    if backend == "jax":
        pytest.importorskip("jax")
        from rtgeomdl.jax import make_surface_eval_fn as factory
    else:
        torch_device(backend)
        from rtgeomdl.torch import NurbsSurfaceLayer as factory

    s = np.linspace(0, 0.001, 384)
    factory(KINK, KINK, 3, 3, s[:2], s[:2])
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        layer = factory(KINK, KINK, 3, 3, s, s)
        retained, peak = tracemalloc.get_traced_memory()
        assert retained - before < 2**20
        if not tracing:
            assert peak < 2**21
        if backend == "cpu":
            assert sum(t.numel() * t.element_size() for t in layer.buffers()) < 2**20
    finally:
        if not tracing:
            tracemalloc.stop()


@pytest.mark.parametrize("backend", BACKENDS)
def test_clustered_surface_pullback(backend):
    s = np.linspace(0, 0.001, 384)
    s[1] = 0
    samples = [0, 1, 11, 383]
    args = KINK, KINK, 3, 3, s, s
    p, w, _ = inputs()
    g = np.zeros((len(s), len(s), 3), "f")
    ix = np.ix_(samples, samples)
    g[ix] = np.random.default_rng(359).normal(size=(4, 4, 3))
    y, dp, dw = evaluate(backend, args, p, w, g)
    expected = reference((*args[:4], s[samples], s[samples]), p, w, g[ix])
    assert np.isfinite(y).all()
    np.testing.assert_array_equal(y[:2, :2], np.broadcast_to(p[0, 0], (2, 2, 3)))
    for value, ref in zip((y[ix], dp, dw), expected, strict=True):
        np.testing.assert_allclose(value, ref, atol=2e-6 * np.max(np.abs(ref)), rtol=0)


@pytest.fixture
def peak_mode():
    torch = pytest.importorskip("torch")
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    class Peak(TorchDispatchMode):
        largest = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            for t in tree_leaves(result):
                if isinstance(t, torch.Tensor):
                    self.largest = max(self.largest, t.numel())
            return result

    return Peak


@pytest.mark.parametrize("device", ["cpu", MPS])
@pytest.mark.parametrize("transpose", [False, True])
def test_deterministic_exact_grid(device, transpose, deterministic_algorithms, peak_mode):
    torch = torch_device(device)
    from rtgeomdl.torch import NurbsSurfaceLayer

    ku = KINK
    kv = [0.0] * 3 + np.linspace(0, 1, 510).tolist() + [1.0] * 3
    u, v = np.resize([0.0, 0.5, 1.0], 512), np.tile([0.0, 1.0], 8)
    i, j = np.resize([0, 3, 6], 512), np.tile([0, 511], 8)
    p = np.arange(7 * 512 * 3, dtype="f").reshape(1, 7, 512, 3)
    if transpose:
        ku, kv, u, v, i, j = kv, ku, v, u, j, i
        p = p.transpose(0, 2, 1, 3)
    expected = p[:, i[:, None], j, :]
    counts = np.outer(np.bincount(i), np.bincount(j))
    layer = NurbsSurfaceLayer(ku, kv, 3, 3, u, v, device=device, dtype=torch.float32)
    ctrl = torch.tensor(p, device=device)
    w = torch.ones(p.shape[:-1], device=device, dtype=torch.float32)
    with peak_mode() as forward:
        y = layer(ctrl, w)
    with peak_mode() as backward, torch.autocast(device, dtype=torch.float16):
        dp, dw = torch.func.grad(lambda x, z: layer(x, z).sum(), (0, 1))(ctrl, w)
    np.testing.assert_array_equal(y.cpu().numpy(), expected)
    np.testing.assert_array_equal(dp.cpu().numpy(), np.broadcast_to(counts[..., None], p.shape))
    np.testing.assert_array_equal(dw.cpu().numpy(), 0)
    assert forward.largest <= expected.size
    assert backward.largest <= expected.size


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("uniform", [False, True])
def test_rectangular_transformed_amp(transpose, uniform, peak_mode):
    torch = torch_device("cpu")
    from rtgeomdl.torch import NurbsSurfaceLayer

    knots = [0.0] * 4 + [0.5] * 3 + np.linspace(0.51, 0.99, 505).tolist() + [1.0] * 4
    ku, kv = KINK, knots
    u, v = np.tile([0.125, 0.25], 256), np.tile([0.25, 0.375], 8)
    if uniform:
        u.fill(0.25)
        v.fill(0.25)
    p = torch.arange(7 * 512 * 3, dtype=torch.float32).reshape(1, 7, 512, 3) % 17
    w = torch.ones(1, 7, 512)
    if transpose:
        ku, kv, u, v = kv, ku, v, u
        p, w = p.transpose(1, 2), w.transpose(1, 2)
    layer = NurbsSurfaceLayer(ku, kv, 3, 3, u, v, dtype=torch.float32)
    def loss(x, z):
        y = layer(x, z)
        return y.sum() if uniform else y[0, 0, 1].sum()

    grad = torch.func.grad(loss, (0, 1))
    expected = grad(p, w)
    with peak_mode() as peak, torch.autocast("cpu", dtype=torch.bfloat16):
        actual = grad(p, w)
    assert peak.largest <= 512 * 16 * 4 * 4
    for value, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, ref, atol=0, rtol=0)


def test_transformed_surface_without_compiler_predicate(monkeypatch):
    torch = torch_device("cpu")
    from rtgeomdl.torch import NurbsSurfaceLayer

    s = np.r_[NEAR, 0.25]
    layer = NurbsSurfaceLayer(KINK, KINK, 3, 3, s, s)
    p, w, _ = inputs()
    grad = torch.func.grad(lambda x, z: layer(x, z).sum(), (0, 1))
    values = torch.from_numpy(p), torch.from_numpy(w)
    expected = grad(*values)
    monkeypatch.delattr(torch.compiler, "is_compiling", raising=False)
    for value, ref in zip(grad(*values), expected, strict=True):
        torch.testing.assert_close(value, ref)


@pytest.mark.parametrize("device", ["cpu", MPS])
@pytest.mark.parametrize("contrast", [1.0, 1024.0, 1e30])
def test_clustered_anchor_dominance(device, contrast, monkeypatch):
    torch = torch_device(device)
    from rtgeomdl.torch import NurbsSurfaceLayer

    u, v = np.linspace(0, 0.001, 97), np.linspace(0, 0.001, 49)
    args = KINK, KINK, 3, 3, u, v
    p, w, g = inputs()
    p += 1e4
    w[1, 0] = contrast
    if contrast == 1e30:
        w[0, 0] = 1e-30
    layer = NurbsSurfaceLayer(
        *args, grid=True, device=device, dtype=torch.float32, validate_weights=device == "mps"
    )
    a, b = (torch.tensor(z, device=device, requires_grad=True) for z in (p, w))
    seed = torch.zeros((len(u), len(v), 3), device=device)
    seed[-1, -1] = torch.tensor(g[0, 0], device=device)
    calls = []
    factor = layer._factored_anchors

    def tracked(*args):
        calls.append(True)
        return factor(*args)

    def evaluate_layer():
        y = layer(a, b)
        return y, *torch.autograd.grad(y, (a, b), seed)

    monkeypatch.setattr(layer, "_factored_anchors", tracked)
    actual = evaluate_layer()
    assert len(calls) == int(contrast == 1.0)
    monkeypatch.setattr(layer, "_runs_u", [])
    tiled = evaluate_layer()
    for value, baseline in zip(actual, tiled, strict=True):
        torch.testing.assert_close(value, baseline, rtol=1e-6, atol=1e-8)
    expected = reference((*args[:4], u[-1:], v[-1:]), p, w, g[:1, :1])
    for value, ref in zip((actual[0][-1:, -1:], *actual[1:]), expected, strict=True):
        np.testing.assert_allclose(value.detach().cpu().numpy(), ref, atol=1.16e-6 * np.max(abs(ref)), rtol=0)


@pytest.mark.parametrize("device", [MPS, CUDA])
@pytest.mark.parametrize("extreme", [False, True])
def test_clustered_surface_no_host_scalar(device, extreme):
    torch = torch_device(device)
    from torch.utils._python_dispatch import TorchDispatchMode
    from rtgeomdl.torch import NurbsSurfaceLayer

    class CountScalars(TorchDispatchMode):
        calls = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten._local_scalar_dense.default:
                self.calls += 1
            return func(*args, **(kwargs or {}))

    s = np.linspace(0, 0.001, 97)
    layer = NurbsSurfaceLayer(
        KINK, KINK, 3, 3, s, s, device=device, dtype=torch.float32, validate_weights=False
    )
    p, w, _ = inputs()
    if extreme:
        w[0, 0], w[1, 0] = 1e-30, 1e30
    a, b = (torch.tensor(z, device=device, requires_grad=True) for z in (p, w))
    with CountScalars() as forward:
        y = layer(a, b)
    with CountScalars() as backward:
        torch.autograd.grad(y.sum(), (a, b))
    assert (forward.calls, backward.calls) == (0, 0)
