from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from torch.utils._python_dispatch import TorchDispatchMode

from rtgeomdl.optim import ALMConfig, BatchedALMSession, LBFGSConfig, solve_batched_alm


_BACKENDS = [("cpu", torch.float32), ("cpu", torch.float64)]
if torch.backends.mps.is_available():
    _BACKENDS.append(("mps", torch.float32))


def _objective(x):
    return 0.5 * x.square().sum(-1)


def _constraints(x):
    return x - 0.25


def _trial(x):
    return _objective(x), _constraints(x)


class _Decisions(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.indices = []
        self.accepted = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        assert func != torch.ops.aten._local_scalar_dense.default
        if func == torch.ops.aten.gather.default and args[0].ndim == 2:
            self.indices.append(args[2].squeeze(1).clone())
        if func == torch.ops.aten.logical_and_.default and args[0].ndim == 1:
            self.accepted.append(args[1].clone())
        return func(*args, **(kwargs or {}))


class _TracedSession(BatchedALMSession):
    def _inner(self):
        super()._inner()
        a, opt = self.alm, self.opt
        state = (
            self.x_buf, a.mu, a.rho, a.prev_viol,
            opt.s_hist, opt.y_hist, opt.rho_hist, opt.valid_hist,
            opt._gamma, opt.x_prev, opt.g_prev, opt.has_prev,
        )
        self.steps.append(tuple(t.clone() for t in state))

    def trace(self, x):
        self.steps = []
        with _Decisions() as decisions:
            result, info = self.replay(x, compute_diagnostics=True)
        assert len(decisions.indices) == len(decisions.accepted) == len(self.steps)
        return self.steps, decisions.indices, decisions.accepted, result, info["diagnostics"]


@pytest.mark.parametrize("device,dtype", _BACKENDS)
@pytest.mark.parametrize("alphas", [(1.0,), LBFGSConfig().alphas])
@pytest.mark.parametrize("project", [False, True])
def test_trial_replay_matches_every_step(device, dtype, alphas, project):
    x = torch.tensor(
        [[2.0, -0.1], [-0.6, 0.75], [0.0, float("nan")], [1.0, float("inf")]],
        device=device, dtype=dtype,
    )

    def project_fn(z):
        z[:, 0].clamp_(-0.5, 0.5)
        return z

    def mutating_trial(z):
        values = _trial(z)
        z.fill_(99)
        return values

    split, shared = [
        _TracedSession(
            x, _objective, _constraints,
            trial_eval_fn=callback, project_fn=project_fn if project else None,
            lbfgs_cfg=LBFGSConfig(alphas=alphas),
            alm_cfg=ALMConfig(outer_iters=2, inner_iters=3, normalize_residuals=True),
        )
        for callback in (None, mutating_trial)
    ]
    for start in (x, x.neg()):
        original = start.clone()
        expected = split.trace(start)
        actual = shared.trace(start)
        assert len(actual[0]) == 6
        assert actual[2][0].tolist() == [True, True, False, False]
        assert actual[-1]["finite"].tolist() == [True, True, False, False]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(start, original, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("device,dtype", _BACKENDS)
def test_exact_armijo_boundary_and_first_tie(device, dtype):
    x = torch.tensor([[1.0], [0.0]], device=device, dtype=dtype)
    cfg = LBFGSConfig(alphas=(1.0,) * 5, max_step_inf=float("inf"), c1_armijo=0.5)
    for trial in (None, lambda z: (_objective(z), z - 2)):
        session = _TracedSession(
            x, _objective, lambda z: z - 2, trial_eval_fn=trial,
            alm_cfg=ALMConfig(outer_iters=1, inner_iters=1), lbfgs_cfg=cfg,
        )
        _, indices, accepted, result, _ = session.trace(x)
        assert indices[0].tolist() == [0, 0]
        assert accepted[0].tolist() == [True, True]
        assert torch.equal(result, torch.zeros_like(x))


@pytest.mark.parametrize("k", [1, 5])
@pytest.mark.parametrize("shared", [False, True])
@torch.no_grad()
def test_wrapper_dispatch_order(k, shared):
    calls = []

    def record(fn):
        def wrapped(x):
            calls.append((fn, torch.is_grad_enabled(), len(x)))
            return fn(x)
        return wrapped

    solve_batched_alm(
        torch.ones(2, 3), record(_objective), record(_constraints),
        trial_eval_fn=record(_trial) if shared else None,
        alm_cfg=ALMConfig(outer_iters=2, inner_iters=2),
        lbfgs_cfg=LBFGSConfig(alphas=(1.0,) * k), feasibility_tol=0.0,
    )
    constraints = [(_constraints, False, 2)]
    candidates = [_trial] if shared else [_objective, _constraints]
    step = [(_objective, True, 2), (_constraints, True, 2)]
    step += [(fn, False, 2 * k) for fn in candidates]
    assert calls == constraints + step * 2 + constraints + step * 2 + [(_objective, False, 2)] + constraints


def test_empty_batch_skips_callbacks():
    def unexpected(x):
        pytest.fail("unexpected callback")

    x = torch.empty(0, 2)
    session = BatchedALMSession(x, unexpected, unexpected, trial_eval_fn=unexpected, project_fn=unexpected)
    result, info = session.replay(x, compute_diagnostics=True)
    assert result.shape == x.shape
    assert all(t.shape == (0,) for t in info["diagnostics"].values())


def test_trial_requires_constraints_and_callable():
    x = torch.ones(1, 2)
    with pytest.raises(ValueError, match="constraints_fn"):
        BatchedALMSession(x, _objective, trial_eval_fn=_trial)
    with pytest.raises(TypeError, match="trial_eval_fn"):
        BatchedALMSession(x, _objective, _constraints, trial_eval_fn=42)


@pytest.mark.parametrize("callback,error", [
    (lambda x: list(_trial(x)), TypeError),
    (lambda x: (x,), TypeError),
    (lambda x: (*_trial(x), x), TypeError),
    (lambda x: (0.0, x), TypeError),
    (lambda x: (x[:, 0].long(), x), TypeError),
    (lambda x: (_objective(x), x.bool()), TypeError),
    (lambda x: (_objective(x), x.cfloat()), TypeError),
    (lambda x: (x[:, :1], x), ValueError),
    (lambda x: (_objective(x), x[:, :1]), ValueError),
    (lambda x: (_objective(x), x[:2]), ValueError),
    (lambda x: (_objective(x).double(), x), ValueError),
    (lambda x: (_objective(x), x.double()), ValueError),
    (lambda x: (_objective(x).to("meta"), x), ValueError),
    (lambda x: (_objective(x), x.to("meta")), ValueError),
])
def test_reject_invalid_trial_outputs(callback, error):
    x = torch.ones(2, 3, dtype=torch.float32)
    session = BatchedALMSession(x, _objective, _constraints, trial_eval_fn=callback)
    with pytest.raises(error, match="trial_eval_fn"):
        session.replay(x)


def test_compiled_trial_callback():
    x = torch.tensor([[1.0, 0.25], [0.0, -0.5]])
    compiled = torch.compile(_trial, fullgraph=True, backend="eager")
    cfg = ALMConfig(outer_iters=1, inner_iters=2)
    expected = BatchedALMSession(x, _objective, _constraints, alm_cfg=cfg)
    actual = BatchedALMSession(x, _objective, _constraints, alm_cfg=cfg, trial_eval_fn=compiled)
    torch.testing.assert_close(actual.replay(x), expected.replay(x), rtol=0, atol=0)
