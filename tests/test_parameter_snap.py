"""Finite endpoint drift may snap, but infinity is always out of domain."""

import numpy as np
import pytest

from rtgeomdl._core import DomainError, basis_matrix_csr
from rtgeomdl._diff_common import snap_params_to_domain

MAX = float(np.finfo(np.float64).max)
UNIT = [0., 0., 1., 1.]


@pytest.mark.parametrize("sign", [-1, 1])
def test_snap_preserves_invalid_entries(sign):
    k = np.array([0., 0., MAX, MAX] if sign > 0 else [-MAX, -MAX, 0., 0.])
    raw = np.array([-sign * 1., sign * np.inf, np.nan, sign * 1.])
    snapped = snap_params_to_domain(raw, k, 1, float(np.finfo(np.float32).eps))
    # One finite value is within the scale-dependent halo of zero.
    np.testing.assert_array_equal(snapped, [0., sign * np.inf, np.nan, sign * 1.])
    assert raw[0] == -sign
    assert snap_params_to_domain(raw, k, 1, None) is raw


def _public_curve(backend, x, knots, empty):
    controls = np.array([[[2.], [6.]]], dtype=np.float32)
    if empty:
        controls = controls[:0]
    if backend == "torch":
        torch = pytest.importorskip("torch")
        from rtgeomdl import torch as rt_torch

        return rt_torch.eval_curve(
            torch.tensor(x, dtype=torch.float32), torch.from_numpy(controls), knots, 1
        ).numpy()

    jnp = pytest.importorskip("jax.numpy")
    from rtgeomdl import jax as rt_jax

    result = rt_jax.eval_curve(jnp.array(x, dtype=jnp.float32), jnp.asarray(controls), knots, 1)
    return np.asarray(result.block_until_ready())


def _expect_domain_error(backend, x, knots, empty, detail):
    # JAX may wrap Rust errors in a callback exception. Require both the
    # exception identity and the offending value, even through that wrapper.
    errors = (DomainError, RuntimeError, ValueError) if backend == "jax" else DomainError
    with pytest.raises(errors) as caught:
        _public_curve(backend, x, knots, empty)
    message = str(caught.value)
    assert isinstance(caught.value, DomainError) or "DomainError" in message
    assert detail in message


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_public_curve_snap(sign, empty, backend):
    k = [0., 0., MAX, MAX] if sign > 0 else [-MAX, -MAX, 0., 0.]
    x = [-sign * 1., sign * np.inf, 0.]
    _expect_domain_error(backend, x, k, empty, f" = {sign * np.inf} is outside")
    # The first sample alone must snap to zero, never cause the mixed error.
    actual = _public_curve(backend, [x[0], 0.], k, empty)
    expected = np.full((0 if empty else 1, 2, 1), 2. if sign > 0 else 6.)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_public_finite_snap_limit(sign, empty, backend):
    eps = float(np.finfo(np.float32).eps)
    endpoint = 0. if sign < 0 else 1.
    x = [endpoint + sign * 2 * eps, .5]
    actual = _public_curve(backend, x, UNIT, empty)
    expected = np.array([[[2. if sign < 0 else 6.], [4.]]])
    np.testing.assert_array_equal(actual, expected[:0] if empty else expected)
    bad = [endpoint + sign * 3 * eps]
    # Pin the actual rejected endpoint, including through a JAX callback.
    with pytest.raises(DomainError, match="is outside") as native:
        basis_matrix_csr(np.asarray(UNIT), 1, np.asarray(bad), 0)
    _expect_domain_error(backend, bad, UNIT, empty, str(native.value))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_checked_snap_limits(device):
    torch = pytest.importorskip("torch")
    from rtgeomdl.torch._dynamic_basis import _LocalBasis

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    unit = _LocalBasis(UNIT, 1, device)
    wide = _LocalBasis([-MAX, -MAX, MAX, MAX], 1, device)
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        eps = torch.finfo(dtype).eps
        for sign in (-1, 1):
            endpoint = 0. if sign < 0 else 1.
            for offset in (2, 3):
                x = torch.tensor([endpoint + sign * offset * eps], device=device, dtype=dtype)
                if dtype == torch.float64 or offset == 3:
                    with pytest.raises(DomainError):
                        unit.checked(x)
                else:
                    assert unit.checked(x)[1].tolist() == [[1. - endpoint, endpoint]]
            with pytest.raises(DomainError):
                wide.checked(torch.tensor([0., sign * np.inf, 1.], device=device, dtype=dtype))
