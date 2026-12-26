"""CUDA-only neural regression through a fixed rational quadratic curve."""

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
NurbsCurveLayer = pytest.importorskip("rtgeomdl.torch").NurbsCurveLayer


def _target(params, features):
    # Explicit rational quarter circle, translated and stretched per example.
    u = torch.as_tensor(params, device=features.device, dtype=features.dtype)
    a, b, c = (1 - u).square(), math.sqrt(2) * u * (1 - u), u.square()
    arc = torch.stack((a + b, b + c), -1) / (a + b + c)[:, None]
    return arc * (1 + .2 * features[:, None]) + .25 * features[:, None]


@pytest.mark.requires_capability("cuda")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_fixed_rational_curve_training():
    device = torch.device("cuda", torch.cuda.current_device())
    train_u = np.linspace(0., 1., 33)
    eval_u = (train_u[:-1] + train_u[1:]) / 2
    assert not np.intersect1d(train_u, eval_u).size
    knots = [0., 0., 0., 1., 1., 1.]
    train, evaluate = [
        NurbsCurveLayer(knots, 2, u, dtype=torch.float32, device=device)
        for u in (train_u, eval_u)
    ]
    features = torch.tensor([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]],
                            device=device, dtype=torch.float32)
    target, held_out = (_target(u, features) for u in (train_u, eval_u))
    with torch.random.fork_rng(devices=[device.index]):
        torch.cuda.manual_seed(269)
        factory = dict(device=device, dtype=torch.float32)
        net = torch.nn.ModuleDict({
            "encoder": torch.nn.Sequential(torch.nn.Linear(2, 16, **factory), torch.nn.Tanh()),
            "controls": torch.nn.Linear(16, 6, **factory),
            "weights": torch.nn.Linear(16, 3, **factory),
        })
    heads = (net["controls"].weight, net["weights"].weight)
    initial = [p.detach().clone() for p in heads]
    optimizer = torch.optim.Adam(net.parameters(), lr=.025, weight_decay=0., capturable=True)
    assert all(x.device == device for x in (
        features, target, held_out, *net.parameters(), *train.buffers(), *evaluate.buffers()
    ))

    def predict(layer):
        z = net["encoder"](features)
        points = net["controls"](z).reshape(-1, 3, 2)
        weights = torch.nn.functional.softplus(net["weights"](z)) + .1
        result = layer(points, weights)
        assert points.device == weights.device == result.device == device
        return result

    @torch.inference_mode()
    def evaluation_loss():
        net.eval()
        evaluate.eval()
        prediction = predict(evaluate)
        assert not prediction.requires_grad
        return (prediction - held_out).square().mean()

    before = evaluation_loss()
    net.train()
    train.train()
    history = []
    for _ in range(100):
        optimizer.zero_grad(set_to_none=True)
        loss = (predict(train) - target).square().mean()
        assert loss.device == device
        loss.backward()
        norms = []
        for p in heads:
            # Preserve a disconnected head in the final report without reading a
            # device scalar or stopping the other head's updates.
            assert p.grad is None or p.grad.device == device
            norms.append(p.grad.norm() if p.grad is not None else loss.new_zeros(()))
        history.append(torch.stack((loss.detach(), *norms)))
        optimizer.step()

    after = evaluation_loss()
    changes = [(p.detach() - old).norm() for p, old in zip(heads, initial, strict=True)]
    assert all(t.device == device for state in optimizer.state.values() for t in state.values())
    # One metrics transfer after the loop. No optimizer state or input leaves CUDA.
    raw = torch.cat((torch.stack(history).flatten(), torch.stack((before, after, *changes))))
    host = raw.cpu().numpy()
    rows = host[:-4].reshape(-1, 3)
    eval_before, eval_after = host[-4:-2]
    metrics = dict(eval_before=float(eval_before), eval_after=float(eval_after),
                   head_changes=host[-2:].tolist(), train_and_grad_norms=rows.tolist())
    print("CUDA_CURVE_METRICS", json.dumps(metrics))
    assert np.isfinite(host).all(), "nonfinite loss, gradient or parameter change"
    assert (rows[:, 1:] > 0).all(), "missing or zero head gradient"
    assert (host[-2:] > 0).all(), "head parameters did not change"
    # Require a tenfold MSE reduction on both grids and held-out RMSE below
    # 0.1 coordinate units on a unit-radius arc, independent of initialization.
    assert rows[-1, 0] < .1 * rows[0, 0]
    assert eval_after < min(.01, .1 * eval_before)
