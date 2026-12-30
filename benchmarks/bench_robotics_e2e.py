"""Isolated batched queries and connected ChronoPath / LieFlow training."""

import importlib
import itertools
import json

import rtgeomdl.torch as rt
import torch

if __package__:
    from . import curve_training as bench
else:
    import curve_training as bench


def libraries():
    return tuple(
        importlib.import_module(name)
        for name in (
            "chronopath.kinematics",
            "chronopath.torch",
            "chronopath.clock",
            "lieflow.torch",
        )
    )


def inspect_libs():
    result = {}
    for name, attrs in (
        ("chronopath.kinematics", ("rest_to_rest", "joint_parameters")),
        ("chronopath.torch", ("solve_with_status",)),
        ("chronopath.clock", ("evaluate",)),
        ("lieflow.torch", ("so3_exp",)),
    ):
        try:
            module = importlib.import_module(name)
            for attr in attrs:
                getattr(module, attr)
            result[name] = {"status": "ok", "path": module.__file__, "functions": attrs}
        except Exception as exc:  # noqa: BLE001
            result[name] = bench.failure(exc, {"workload": "e2e"})
    return result


def cases(a):
    if a.profile == "full":
        shapes = sorted(
            set(itertools.product((1, 32, 128), (16, 128), (12,)))
            | set(itertools.product((32, 64), (16, 32), range(8, 17)))
        )
    else:
        shapes = [(32, 16, 8)]
    for (b, q, n), dtype, mode, layout, action in itertools.product(
        shapes, a.dtypes, a.modes, a.layouts, ("forward", "vjp")
    ):
        cell = {
            "B": b,
            "Q": q,
            "N": n,
            "D": 7,
            "queries": b * q,
            "dtype": dtype,
            "mode": mode,
            "layout": layout,
            "action": action,
        }
        if not a.e2e:
            for order, weights in itertools.product(
                (0, 2), ("none", "shared", "distinct")
            ):
                yield (
                    dict(cell, workload="op", order=order, weights=weights),
                    ("loop", "native"),
                )
        if not a.op_only:
            yield dict(cell, workload="e2e", order=2, weights="none"), ("connected",)


def jets(x, p, plan, order, w=None):
    if order == 0:
        return rt.eval_curve(x, p, plan, 3, w)
    return rt.eval_curve_ders(x, p, plan, 3, order, w)


def loop(x, p, plan, order, w=None):
    return torch.stack(
        [
            jets(u, points, plan, order, w if w is None or w.ndim == 1 else w[i])
            for i, (u, points) in enumerate(zip(x, p, strict=True))
        ]
    )


def chain_rule(values, speed, acceleration):
    q, first, second = values.unbind(-2)
    return (
        q,
        first * speed[..., None],
        second * speed[..., None].square() + first * acceleration[..., None],
    )


def op_reference(c, inputs, k):
    args = tuple(v.detach().cpu().double().requires_grad_() for v in inputs)
    x, p = args[:2]
    w = args[2] if len(args) > 2 else None

    def forward():
        result = torch.stack(
            [
                bench.scipy_jets(
                    u, pt, k, c["order"], w if w is None or w.ndim == 1 else w[i]
                )
                for i, (u, pt) in enumerate(zip(x, p, strict=True))
            ]
        )
        return result if c["order"] else result.squeeze(-2)

    return bench.evaluate(forward, args, c["action"])


def build(c):
    b, q, n, d = (c[key] for key in ("B", "Q", "N", "D"))
    rng = torch.Generator().manual_seed(c["seed"])
    k = bench.knots(n, bench.DTYPES[c["dtype"]])
    plan = rt.prepare_curve_knots(k, 3, dtype=k.dtype, device=c["device"])
    if c["workload"] == "e2e":
        return connected(c, k, plan, rng)
    x = bench.leaf(
        torch.rand((b, q), generator=rng, dtype=torch.float64) * 0.96 + 0.02, c
    )
    p = bench.leaf(torch.randn((b, n, d), generator=rng, dtype=torch.float64) * 0.2, c)
    w = None
    if c["weights"] != "none":
        shape = (n,) if c["weights"] == "shared" else (b, n)
        w = bench.leaf(
            0.75 + 0.5 * torch.rand(shape, generator=rng, dtype=torch.float64), c
        )
    fn = loop if c["implementation"] == "loop" else jets
    inputs = (x, p) if w is None else (x, p, w)
    return bench.Work(
        lambda: fn(x, p, plan, c["order"], w),
        inputs,
        lambda: op_reference(c, inputs, k),
    )


def loss(q, qd, qdd, rotation_error):
    return (
        rotation_error.mean()
        + q[..., 3:].square().mean()
        + 0.01 * qd.square().mean()
        + 0.001 * qdd.square().mean()
    )


def connected(c, k, plan, rng):
    kin, solver, clock, lie = libraries()
    b, q, n, d = (c[key] for key in ("B", "Q", "N", "D"))
    nodes = torch.linspace(0, 1, q + 1, dtype=torch.float64)
    spec = kin.rest_to_rest(nodes.tolist(), d, backend=c["device"], mu=0.004)
    greville = k.double()[1:-1].unfold(0, 3, 1).mean(-1)
    slopes = 0.25 + 0.4 * torch.rand((b, 1, d), generator=rng, dtype=torch.float64)
    noise = torch.randn((b, n, d), generator=rng, dtype=torch.float64) * 0.02 / n
    p = bench.leaf(slopes * greville[:, None] + noise, c)
    grid = nodes.to(p)
    v = p.new_full((d,), 1.0)
    a = p.new_full((d,), 2.0)

    def pipeline(points):
        initial = jets(grid.expand(b, -1), points, plan, 2)
        params = kin.joint_parameters(
            initial[..., 1, :], initial[..., 2, :], v, a, xp=torch
        )
        profile, ok = solver.solve_with_status(spec, params)
        prefix = clock.evaluate(grid, profile, profile[..., :1] * 0).prefix
        times = prefix[..., :-1] + 0.41 * prefix.diff(dim=-1)
        state = clock.evaluate(grid, profile, times)
        values = jets(state.s, points, plan, 2)
        pos, vel, acc = chain_rule(values, state.w, state.u)
        quat = lie.so3_exp(pos[..., :3])
        residual = 4 * quat[..., 1:].square().sum(-1)
        return loss(pos, vel, acc, residual), ok, state, profile, times, (pos, vel, acc)

    def forward():
        return pipeline(p)[0]

    def validate(result):
        _, ok, state, _, times, _ = result
        if not (ok.all() and state.valid.all() and not state.nonsmooth.any()):
            raise ValueError("failed solve or invalid/nonsmooth clock")
        idx = torch.searchsorted(
            state.prefix.contiguous(), times.contiguous(), right=True
        )
        if not torch.equal(idx, torch.arange(1, q + 1, device=p.device).expand(b, -1)):
            raise ValueError("clock segment changed")
        if b > 1 and torch.equal(state.s[0], state.s[1]):
            raise ValueError("identical retimed parameters")

    def checks():
        result = pipeline(p)
        validate(result)
        value, _, state, profile, times, actual = result
        grad = torch.autograd.grad(value, p)[0]
        direction = p.detach() - p.detach().mean(dim=1, keepdim=True)
        ad = float((grad * direction).sum())
        step = 0.002 if p.dtype == torch.float32 else 1e-5
        with torch.no_grad():
            plus, minus = (pipeline(p + s * step * direction) for s in (1, -1))
            validate(plus)
            validate(minus)
            fd = float((plus[0] - minus[0]) / (2 * step))
            if not torch.isclose(
                torch.tensor(ad, dtype=torch.float64),
                torch.tensor(fd, dtype=torch.float64),
                atol=2e-4 if p.dtype == torch.float32 else 1e-7,
                rtol=0.02 if p.dtype == torch.float32 else 2e-5,
            ):
                raise bench.NumericalMismatch(f"end gradient disagreement {ad=} {fd=}")
            h = state.prefix.diff(dim=-1) * 0.01
            earlier, later = (
                clock.evaluate(grid, profile, times + s * h) for s in (-1, 1)
            )
            if not (earlier.valid.all() and later.valid.all()):
                raise ValueError("invalid time perturbation")
            sides = [jets(s.s, p, plan, 2) for s in (earlier, later)]
            derived = [
                chain_rule(y, s.w, s.u)
                for y, s in zip(sides, (earlier, later), strict=True)
            ]
            fd_chain = tuple(
                (derived[1][i] - derived[0][i]) / (2 * h[..., None]) for i in (0, 1)
            )
            errors = [
                float((x - y).abs().max())
                for x, y in zip(actual[1:], fd_chain, strict=True)
            ]
            if not all(
                torch.allclose(x, y, rtol=0.01, atol=0.003)
                for x, y in zip(actual[1:], fd_chain, strict=True)
            ):
                raise bench.NumericalMismatch(f"time derivative disagreement {errors}")
            return {
                "valid_lanes": int(result[1].sum()),
                "gradient": ad,
                "finite_difference": fd,
                "step": step,
                "chain_max_abs": errors,
                "parameter_change": float(
                    (state.s - times / profile[..., -1:]).abs().max()
                ),
            }

    def reference():
        result = pipeline(p)
        validate(result)
        state = result[2]
        values = torch.stack(
            [
                bench.scipy_jets(u, pt, k, 2)
                for u, pt in zip(
                    state.s.detach().cpu().double(),
                    p.detach().cpu().double(),
                    strict=True,
                )
            ]
        )
        pos, vel, acc = chain_rule(
            values, state.w.detach().cpu().double(), state.u.detach().cpu().double()
        )
        ref = loss(pos, vel, acc, 4 * torch.sin(pos[..., :3].norm(dim=-1) / 2).square())
        if c["action"] == "forward":
            return (ref,)
        return ref, torch.autograd.grad(result[0], p)[0]

    return bench.Work(forward, (p,), reference, checks)


def main():
    p = bench.parser(__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--op-only", action="store_true")
    group.add_argument("--e2e", action="store_true")
    p.add_argument("--inspect-libs", action="store_true")
    a = bench.settings(p)
    if a.inspect_libs:
        print(json.dumps(inspect_libs(), indent=2))
        return
    bench.sweep(a, __file__, cases(a), build)


if __name__ == "__main__":
    main()
