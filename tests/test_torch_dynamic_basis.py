"""Device-local A2.1/A2.2 controls, independent of fixed layer dispatch."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scipy.interpolate import BSpline

from rtgeomdl._core import DomainError, NurbsError, basis_matrix_csr
from rtgeomdl.torch._dynamic_basis import _LocalBasis


@pytest.mark.parametrize("degree,inner", [
    (0, [.3, .8]), (1, []), (2, [.25, .5, .75]),
    (2, [.08, .3, .3, .75]), (3, [.5] * 4), (7, [.1, .8, .8]),
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_changing_samples(degree, inner, dtype, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    knots = np.array([0.] * (degree + 1) + inner + [1.] * (degree + 1))
    with torch.inference_mode():
        plan = _LocalBasis(knots, degree, device)
    k = knots.copy()
    knots[:] = -1  # Caller storage must not affect subsequent evaluations.
    breaks = torch.tensor(inner, dtype=dtype)
    points = torch.cat((torch.tensor([0., 1.], dtype=dtype), breaks,
                        breaks.nextafter(torch.zeros_like(breaks)),
                        breaks.nextafter(torch.ones_like(breaks))))
    for x in (points, torch.linspace(1., 0., 39, dtype=dtype)[::2], points[:0]):
        samples = x.to(device)
        cols, values = plan.trusted(samples)
        assert cols.device == values.device == samples.device
        cols, values = cols.cpu(), values.cpu()
        assert cols.shape == values.shape == (len(x), degree + 1)
        assert cols.dtype == torch.int64 and values.dtype == torch.float64
        if not len(x):
            continue
        u = x.double().contiguous().numpy()
        basis = BSpline.design_matrix(u, k, degree).toarray()
        dense = torch.zeros((len(x), plan.n_ctrl), dtype=torch.float64)
        dense.scatter_(1, cols, values)
        # FP64 A2.2 with at most seven levels on a unit parameter domain.
        np.testing.assert_allclose(dense.numpy(), basis, atol=4e-15, rtol=0)
        np.testing.assert_allclose(values.sum(1).numpy(), 1., atol=4e-15, rtol=0)
        _, indices, _, _ = basis_matrix_csr(k, degree, u, 0)
        np.testing.assert_array_equal(cols.numpy().ravel(), indices)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_terminal_break_and_extreme_widths(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    # k[n_ctrl] also occurs at the preceding index. Skip the empty final span.
    plan = _LocalBasis([0., 0., .5, 1., 1., 1.], 1, device)
    cols, values = plan.trusted(torch.tensor([1.], device=device))
    assert cols.tolist() == [[1, 2]] and values.tolist() == [[0., 1.]]
    for knots in ([0., 0., .5 - 2**-28, .5 + 2**-28, 1., 1.],
                  [-1e308, -1e308, 1e308, 1e308]):
        plan = _LocalBasis(knots, 1, device)
        narrow = len(knots) == 6
        cols, vals = plan.trusted(torch.tensor([.5 if narrow else 0.], device=device))
        controls = torch.tensor([0., 2., 6., 8.] if narrow else [2., 6.], device=device)
        assert (controls[cols] * vals).sum().item() == 4.


def test_checked_boundary():
    plan = _LocalBasis([0., 0., 1., 1.], 1, "cpu")
    for invalid in [-.1, 1.1, float("nan"), float("inf"), -float("inf")]:
        with pytest.raises(DomainError):
            plan.checked(torch.tensor([invalid]))
    near = torch.tensor([0., 1.]).nextafter(torch.tensor([-1., 2.]))
    assert plan.checked(near)[1].tolist() == [[1., 0.], [0., 1.]]
    with pytest.raises(DomainError):
        plan.checked(torch.tensor([np.nextafter(1., 2.)], dtype=torch.float64))
    with pytest.raises(ValueError, match="1D"):
        plan.trusted(torch.zeros(1, 1))
    with pytest.raises(TypeError, match="floating"):
        plan.trusted(torch.tensor([0]))
    with pytest.raises(ValueError, match="same device"):
        plan.trusted(torch.empty(1, device="meta"))
    with pytest.raises(ValueError, match="CPU or CUDA"):
        _LocalBasis([0., 0., 1., 1.], 1, "mps")
    for knots in ([0., 1.], [0., 0., 0., 0.], [0., 1., .5, 1.], [0., 0., 1., np.nan]):
        with pytest.raises(NurbsError):
            _LocalBasis(knots, 1, "cpu")


def test_trusted_fullgraph_no_host_read():
    plan = _LocalBasis([0., 0., .5, .5, 1., 1.], 1, "cpu")
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(plan.trusted, backend=backend, fullgraph=True)
    with torch.profiler.profile() as profile:
        for x in (torch.tensor([.25]), torch.tensor([.5])):
            cols, values = plan.trusted(x)
    events = {e.key for e in profile.key_averages()}
    assert "aten::searchsorted" in events
    assert not {"aten::item", "aten::_local_scalar_dense"} & events
    for x, expected in [(.25, 0), (.5, 2)]:
        cols, values = compiled(torch.tensor([x]))
        assert cols[0, 0].item() == expected
    assert len(graphs) == 1
