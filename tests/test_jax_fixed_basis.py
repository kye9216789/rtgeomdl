"""Fixed builder constants must follow the input without retaining transformed values."""

from numbers import Integral
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from rtgeomdl.jax import make_curve_eval_fn, make_surface_eval_fn  # noqa: E402


def _linear(n, u):
    # Explicit linear hat functions on a uniform open knot vector.
    knots = np.r_[0.0, np.linspace(0, 1, n), 1.0]
    return knots, np.maximum(0, 1 - abs(u[:, None] * (n - 1) - np.arange(n)))


@pytest.mark.parametrize(
    "kind,n", [("curve", 5), ("curve", 129), ("grid", 5), ("grid", 129), ("scatter", 5)]
)
def test_fixed_eager_constants(monkeypatch, kind, n):
    u = np.array([0.0, 0.13, 0.57, 1.0])
    v = np.array([0.21, 0.57, 0.33, 0.97])
    ku, b = _linear(n, u)
    kv, c = _linear(3, v)
    if kind == "curve":
        fn = make_curve_eval_fn(ku, 1, u)
        matrix, shape = b, (n, 1)
    else:
        grid = kind == "grid"
        fn = make_surface_eval_fn(ku, kv, 1, 1, u, v, grid=grid)
        matrix = np.einsum("ui,vj->uvij" if grid else "ui,uj->uij", b, c)
        shape = (n, 3, 1)
    x = np.random.default_rng(271).normal(size=shape).astype(np.float32)
    design = matrix.reshape(-1, x.size)
    seed = np.linspace(-1, 1, len(design), dtype=np.float32)
    field = jnp.asarray(x)
    output_shape = (len(u), len(v), 1) if kind == "grid" else (len(u), 1)
    cotangent = jnp.asarray(seed.reshape(output_shape))

    def evaluate():
        y, back = jax.vjp(fn, field)
        return y, back(cotangent)[0]

    jax.block_until_ready(evaluate())
    # Gather implementations may still transfer scalar indices. Check only
    # host matrices here. Accelerator copy events require a separate profiler.
    original = jnp.asarray

    def track(a, *args, **kwargs):
        if isinstance(a, np.ndarray) and a.ndim >= 2:
            pytest.fail(f"repeated host materialization of {a.shape}")
        return original(a, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(jnp, "asarray", track)
        y, dx = jax.block_until_ready(evaluate())
    np.testing.assert_allclose(np.asarray(y).ravel(), design @ x.ravel(), atol=2e-6)
    np.testing.assert_allclose(np.asarray(dx).ravel(), design.T @ seed, atol=2e-6)


def test_fixed_trace_and_precision_transitions():
    enable_x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with enable_x64(False):
        fn = make_curve_eval_fn([0, 0, 1, 1], 1, [0.1])
        x = jnp.array([[0.0], [1.0]])
        with jax.checking_leaks():
            jax.jit(fn)(x).block_until_ready()
            jax.vmap(fn)(x[None]).block_until_ready()
            jax.jit(lambda: fn(x))().block_until_ready()
        assert fn(x).dtype == jnp.float32
    with enable_x64(True):
        wide = x.astype(jnp.float64)
        assert fn(wide).dtype == jnp.float64
        np.testing.assert_allclose(fn(wide), [[0.1]], rtol=0, atol=1e-16)
        with jax.transfer_guard_host_to_device("disallow_explicit"):
            for field in (x, wide):
                fn(field).block_until_ready()


def test_fixed_input_placement():
    devices = jax.devices()
    fn = make_curve_eval_fn([0, 0, 1, 1], 1, [0.25])
    with jax.default_device(devices[0]):
        for device in (devices[-1], devices[0], devices[-1]):
            x = jax.device_put(np.array([[0.0], [1.0]], dtype=np.float32), device)
            assert fn(x).devices() == {device}
            with jax.transfer_guard_host_to_device("disallow_explicit"):
                fn(x).block_until_ready()


@pytest.mark.parametrize("kind", ["curve", "grid", "scatter"])
def test_fixed_repeated_gather_transforms(kind):
    # Repeated samples and overlapping hat functions require scatter-add in reverse.
    u = np.array([0.0, 0.13, 0.13, 0.75, 1.0])
    v = np.array([1.0, 0.36, 0.36, 0.62, 0.0])
    ku, b = _linear(129, u)
    kv, c = _linear(3, v)
    if kind == "curve":
        fn = make_curve_eval_fn(ku, 1, u)
        matrix, shape = b, (129, 2)
    else:
        grid = kind == "grid"
        fn = make_surface_eval_fn(ku, kv, 1, 1, u, v, grid=grid)
        matrix = np.einsum("ui,vj->uvij" if grid else "ui,uj->uij", b, c)
        shape = (129, 3, 2)
    out_shape = (5, 5, 2) if kind == "grid" else (5, 2)
    design = matrix.reshape(-1, np.prod(shape[:-1]))
    rng = np.random.default_rng(928)
    x, tangent = [jnp.asarray(rng.normal(size=shape), dtype=jnp.float32) for _ in range(2)]
    seeds = [jnp.asarray(rng.normal(size=out_shape), dtype=jnp.float32) for _ in range(2)]

    def both(field, seed):
        y, back = jax.vjp(fn, field)
        return y, back(seed)[0]

    def apply(a, z, shape):
        return (a @ np.asarray(z).reshape(-1, 2)).reshape(shape)

    expected = apply(design, x, out_shape)
    for call in (both, jax.jit(both)):
        jax.block_until_ready(call(x, seeds[0]))
        for seed in seeds:
            with jax.transfer_guard_host_to_device("disallow_explicit"):
                y, dx = jax.block_until_ready(call(x, seed))
            np.testing.assert_allclose(y, expected, atol=2e-6)
            np.testing.assert_allclose(dx, apply(design.T, seed, shape), atol=2e-6)
    with jax.disable_jit():
        y, dx = both(x, seeds[1])
        np.testing.assert_allclose(y, expected, atol=2e-6)
        np.testing.assert_allclose(dx, apply(design.T, seeds[1], shape), atol=2e-6)
    dy = apply(design, tangent, out_shape)
    np.testing.assert_allclose(jax.jvp(fn, (x,), (tangent,))[1], dy, atol=2e-6)
    np.testing.assert_allclose(jax.vmap(fn)(jnp.stack([x, tangent])), [expected, dy], atol=2e-6)
    # Hessian of ||A x||² / 2 applied to t is Aᵀ A t.
    gradient = jax.grad(lambda a: jnp.sum(fn(a) ** 2) / 2)
    hv = jax.jvp(gradient, (x,), (tangent,))[1]
    np.testing.assert_allclose(hv, apply(design.T, dy, shape), atol=3e-6)


def _run_virtual_endpoint(run, a, t):
    # A missing or unknown estimate must never authorize a large allocation,
    # even when Python assertions are disabled.
    memory = run.memory_analysis()
    size = getattr(memory, "temp_size_in_bytes", None)
    if isinstance(size, bool) or not isinstance(size, Integral) or not 0 <= size < 4 * 1024**2:
        pytest.fail(
            "Refusing virtual grid execution: expected integral temp_size_in_bytes "
            f"in [0, 4 MiB), got {size!r}"
        )
    return run(a, t)


def test_virtual_endpoint_memory_guard():
    limit = 4 * 1024**2
    run = Mock()
    invalid = [None, -1, False, True, 0.0, np.nan, np.inf, "unknown", limit, limit + 1]
    for stats in [
        None,
        SimpleNamespace(),
        *(SimpleNamespace(temp_size_in_bytes=n) for n in invalid),
    ]:
        run.memory_analysis.return_value = stats
        with pytest.raises(pytest.fail.Exception, match="Refusing virtual grid execution"):
            _run_virtual_endpoint(run, 1, 2)
        run.assert_not_called()
    for size in (0, np.int64(limit - 1)):
        run.memory_analysis.return_value = SimpleNamespace(temp_size_in_bytes=size)
        _run_virtual_endpoint(run, 1, 2)
        run.assert_called_once_with(1, 2)
        run.reset_mock()


@pytest.mark.parametrize(
    "nu,nv",
    [
        (46340, 46340),
        (46341, 46341),
        (65536, 65536),
        (32768, 65536),
        (32769, 65536),
        (65536, 32769),
    ],
)
def test_scattered_large_virtual_endpoint(nu, nv):
    # The endpoint is at flattened offset nu*nv-1, reaching signed and
    # unsigned 32-bit boundaries. Only pass two vectors to the executable.
    def knots(n):
        return np.r_[0.0, np.linspace(0, 1, n), 1.0]

    enable_x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with enable_x64(False):
        fn = make_surface_eval_fn(knots(nu), knots(nv), 1, 1, [1.0], [1.0], grid=False)

    def endpoint(a, t):
        x = jnp.broadcast_to(a[:, None, None], (nu, nv, 1))
        dx = jnp.broadcast_to(t[None, :, None], (nu, nv, 1))
        return jax.jvp(fn, (x,), (dx,))

    a = np.arange(nu, dtype=np.float32)
    t = np.arange(nv, dtype=np.float32)
    for wide in (True, False):
        with enable_x64(wide), jax.disable_jit(False):
            run = jax.jit(endpoint).lower(a, t).compile()
            y, dy = _run_virtual_endpoint(run, a, t)
            assert y.item() == nu - 1 and dy.item() == nv - 1


def test_scattered_repeated_endpoint_vjp():
    # Two samples hit the same corner. The third splits its seed evenly
    # along u at the opposite v endpoint.
    k = [0.0, 0.0, 1.0, 1.0]
    fn = make_surface_eval_fn(k, k, 1, 1, [1.0, 1.0, 0.5], [1.0, 1.0, 0.0], grid=False)
    x = jnp.arange(4, dtype=jnp.float32).reshape(2, 2, 1)
    y, back = jax.vjp(fn, x)
    np.testing.assert_array_equal(y[:, 0], [3.0, 3.0, 1.0])
    (dx,) = back(jnp.array([[7.0], [-2.0], [-6.0]], dtype=x.dtype))
    np.testing.assert_array_equal(dx[..., 0], [[-3.0, 0.0], [-3.0, 5.0]])


def test_basis_index_bounds_before_conversion():
    from rtgeomdl.jax.layers import _fixed_array

    enable_x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    wide = int(np.iinfo(np.int32).max) + 1
    for invalid in (-1, 2, 2 * wide):
        with pytest.raises(ValueError, match="outside control axis"):
            _fixed_array(np.array([[invalid]], dtype=np.int64), axis_size=2)
    field = jnp.ones(1, dtype=jnp.float32)
    with enable_x64(False):
        get = _fixed_array(np.array([[wide]], dtype=np.int64), axis_size=wide + 1)
    with enable_x64(True):
        assert get(field).item() == wide
    with enable_x64(False), pytest.raises(OverflowError, match="64-bit"):
        get(field)
