"""Empty grids still have a parameter domain on the surviving axis."""

import numpy as np
import pytest

from rtgeomdl import DomainError

torch = pytest.importorskip("torch")
rtt = pytest.importorskip("rtgeomdl.torch")


@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("empty_u", [False, True])
def test_empty_surface_grid_domain_and_zero_gradients(rational, empty_u):
    knots = np.array([0.0, 0.0, 1.0, 1.0])
    p = torch.arange(12, dtype=torch.double).reshape(2, 2, 3).requires_grad_()
    weights = (
        [torch.tensor([[1.0, 2.0], [3.0, 1.0]], dtype=torch.double, requires_grad=True)]
        if rational
        else []
    )

    def evaluate(axis):
        empty = torch.empty(0, dtype=torch.double, requires_grad=True)
        u, v = (empty, axis) if empty_u else (axis, empty)
        return rtt.eval_surface_grid(u, v, p, knots, knots, 1, 1, *weights), (
            u,
            v,
            p,
            *weights,
        )

    for bad in (-0.1, 1.1, np.inf, -np.inf, np.nan):
        with pytest.raises(DomainError):
            evaluate(torch.tensor([0.5, bad], dtype=torch.double, requires_grad=True))

    for values in ([], [0.0, 0.5, 1.0]):
        y, inputs = evaluate(
            torch.tensor(values, dtype=torch.double, requires_grad=True)
        )
        assert y.shape == (len(inputs[0]), len(inputs[1]), 3)
        grads = torch.autograd.grad(y, inputs, torch.ones_like(y))
        for grad, arg in zip(grads, inputs):
            assert torch.equal(grad, torch.zeros_like(arg))
