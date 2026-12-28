import math

import numpy as np
import pytest

import rtgeomdl as rt

K = (1.0, 1.0, 4.0, 4.0)
P = np.array([[0.0, 0.0], [1.0, 0.0]])
S = P[:, None, :] + P[None, :, ::-1]
BAD_WEIGHTS = (0.0, -1.0, math.nan, math.inf, -math.inf)
NONFINITE = (math.nan, math.inf, -math.inf)
OUTSIDE = (
    math.nextafter(1.0, -math.inf),
    math.nextafter(4.0, math.inf),
    0.0,
    5.0,
    *NONFINITE,
)
EPS = np.finfo(np.float32).eps
HALO = np.array([1.0 - 6 * EPS, 4.0 + 8 * EPS], dtype=np.float32)
INVALID = (1.0 - 7 * EPS, 4.0 + 12 * EPS, *NONFINITE)


@pytest.mark.parametrize("bad", BAD_WEIGHTS)
def test_native_weights(bad):
    with pytest.raises(rt.NurbsError):
        rt.NurbsCurve(1, P, K, np.array([1.0, bad]))
    with pytest.raises(rt.NurbsError):
        rt.NurbsSurface(1, 1, S, K, K, np.array([[1.0, bad], [1.0, 1.0]]))


def test_native_closed_domain():
    curve = rt.NurbsCurve(1, P, K)
    surface = rt.NurbsSurface(1, 1, S, K, K)
    for i, u in enumerate((1.0, 4.0)):
        np.testing.assert_array_equal(curve.eval(u), P[i])
        for j, v in enumerate((1.0, 4.0)):
            np.testing.assert_array_equal(surface.eval(u, v), S[i, j])
    for t in OUTSIDE:
        with pytest.raises(rt.DomainError):
            curve.eval(t)
        with pytest.raises(rt.DomainError):
            surface.eval(t, 1.0)
        with pytest.raises(rt.DomainError):
            surface.eval(1.0, t)


@pytest.fixture(params=[False, True], ids=["curve", "surface"])
def surface(request):
    return request.param


def fixed(api, surface, samples, **kwargs):
    if surface:
        return api.NurbsSurfaceLayer(K, K, 1, 1, samples, samples, grid=False, **kwargs)
    return api.NurbsCurveLayer(K, 1, samples, **kwargs)


def dynamic(api, surface, samples, points, weights=None):
    if surface:
        return api.eval_surface(samples, samples, points, K, K, 1, 1, weights)
    return api.eval_curve(samples, points, K, 1, weights)


def test_torch_validation(surface):
    torch = pytest.importorskip("torch")
    api = pytest.importorskip("rtgeomdl.torch")
    p = torch.tensor(S if surface else P, dtype=torch.float32)
    expected = torch.tensor([[0.0, 0.0], [1.0, float(surface)]])
    torch.testing.assert_close(dynamic(api, surface, torch.tensor(HALO), p), expected)
    for t in OUTSIDE:
        with pytest.raises(rt.DomainError):
            fixed(api, surface, [t])
    for t in INVALID:
        with pytest.raises(ValueError):
            dynamic(api, surface, p.new_tensor([t]), p)
    checked = fixed(api, surface, [2.5], dtype=p.dtype, validate_weights=True)
    for bad in BAD_WEIGHTS:
        w = torch.ones(p.shape[:-1])
        w.flatten()[1] = bad
        with pytest.raises(ValueError, match="strictly positive and finite"):
            checked(p, w)
        with pytest.raises(rt.NurbsError):
            dynamic(api, surface, p.new_tensor([2.5]), p, w)


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_torch_warm_fixed_vjp(surface, device):
    torch = pytest.importorskip("torch")
    api = pytest.importorskip("rtgeomdl.torch")
    from torch.utils._python_dispatch import TorchDispatchMode

    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    reads = []

    class HostReads(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func == torch.ops.aten._local_scalar_dense.default:
                reads.append(func)
            if func == torch.ops.aten._to_copy.default and args[0].device.type != "cpu":
                if getattr(kwargs.get("device"), "type", None) == "cpu":
                    reads.append(func)
            return func(*args, **kwargs)

    p = torch.tensor(
        S if surface else P, dtype=torch.float32, device=device, requires_grad=True
    )
    w = torch.ones(p.shape[:-1], device=device, requires_grad=True)
    layer = fixed(api, surface, [1.0, 2.5, 4.0], dtype=p.dtype, device=device)
    assert layer.validate_weights is False

    def run():
        y = layer(p, w)
        return y, *torch.autograd.grad(y.sum(), (p, w))

    run()
    with HostReads():
        y, dp, dw = run()
    assert reads == []
    torch.testing.assert_close(y[1], p.new_tensor([0.5, 0.5 * surface]))
    torch.testing.assert_close(
        dp.sum(0).reshape(-1, 2).sum(0), p.new_tensor([3.0, 3.0])
    )
    assert torch.isfinite(dw).all()


def jax_fixed(api, surface, samples):
    if surface:
        return api.make_surface_eval_fn(K, K, 1, 1, samples, samples, grid=False)
    return api.make_curve_eval_fn(K, 1, samples)


def warm_jit(jax, fn, *args):
    compiled = jax.jit(fn)
    jax.block_until_ready(compiled(*args))
    result = jax.block_until_ready(compiled(*args))
    program = str(jax.make_jaxpr(compiled)(*args))
    for callback in ("host_callback", "pure_callback", "io_callback", "debug_callback"):
        assert callback not in program
    return result


def test_jax_fixed_vjp(surface):
    jax = pytest.importorskip("jax")
    api = pytest.importorskip("rtgeomdl.jax")
    for t in OUTSIDE:
        with pytest.raises(rt.DomainError):
            jax_fixed(api, surface, [t])
    p = jax.numpy.asarray(S if surface else P)
    w = jax.numpy.ones(p.shape[:-1])
    layer = jax_fixed(api, surface, [1.0, 2.5, 4.0])
    fn = jax.value_and_grad(lambda x, a: layer(x, a).sum(), argnums=(0, 1))
    value, (dp, dw) = warm_jit(jax, fn, p, w)
    np.testing.assert_allclose(value, 1.5 * (1 + surface))
    np.testing.assert_allclose(dp.reshape(-1, 2).sum(0), [3.0, 3.0])
    assert np.isfinite(dw).all()


def test_jax_mapped_device_masks(surface, monkeypatch):
    jax = pytest.importorskip("jax")
    api = pytest.importorskip("rtgeomdl.jax")
    from rtgeomdl.jax import _common

    monkeypatch.setattr(_common, "_has_local_cpu", lambda: False)
    jnp = jax.numpy
    p = jnp.asarray(S if surface else P, dtype=jnp.float32)
    rows = jnp.array([*HALO, *INVALID, 2.5], dtype=p.dtype).reshape(-1, 1)

    def loss(row, points):
        return dynamic(api, surface, row, points).sum()

    fn = jax.vmap(jax.value_and_grad(loss, argnums=1), in_axes=(0, None))
    values, gradients = warm_jit(jax, fn, rows, p)
    valid = np.array([0, 1, -1])
    np.testing.assert_allclose(values[valid], [0.0, 1.0 + surface, 0.5 * (1 + surface)])
    assert np.isnan(values[2:-1]).all()
    np.testing.assert_allclose(gradients[valid].reshape(3, -1, 2).sum(1), 1.0)


def test_jax_dynamic_endpoint_roundoff(surface):
    jax = pytest.importorskip("jax")
    api = pytest.importorskip("rtgeomdl.jax")
    p = jax.numpy.asarray(S if surface else P, dtype=jax.numpy.float32)
    y = dynamic(api, surface, jax.numpy.asarray(HALO), p)
    np.testing.assert_array_equal(y, [[0.0, 0.0], [1.0, float(surface)]])
