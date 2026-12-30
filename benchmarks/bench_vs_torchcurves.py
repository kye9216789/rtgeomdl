"""Matched cubic curve banks against alexshtf/torchcurves."""

import importlib
import inspect
import itertools

import rtgeomdl.torch as rt
import torch

if __package__:
    from . import curve_training as bench
else:
    import curve_training as bench


PIN = "1a995547398db0277c419ebc8490fb78b6840717"


def cases(a):
    shapes = (
        itertools.product((64, 512, 4096), (16, 64, 256), (8, 16, 32), (1, 8))
        if a.profile == "full"
        else [(64, 16, 8, 1)]
    )
    for b, m, n, d in shapes:
        for dtype, mode, layout, mapping, workload, action in itertools.product(
            a.dtypes,
            a.modes,
            a.layouts,
            ("none", "real.rational", "real.arctan"),
            ("owned", "external", "map"),
            ("forward", "vjp", "higher"),
        ):
            if workload == "map" and (n, d) != (8, 1):
                continue
            yield (
                {
                    "B": b,
                    "M": m,
                    "N": n,
                    "D": d,
                    "queries": b * m,
                    "dtype": dtype,
                    "mode": mode,
                    "layout": layout,
                    "mapping": mapping,
                    "workload": workload,
                    "action": action,
                },
                ("rtgeomdl", "torchcurves"),
            )


def mapped(x, mode):
    if mode == "real.rational":
        return (1 + x / torch.sqrt(1 + x.square())) / 2
    if mode == "real.arctan":
        return 0.5 + torch.atan(x) / torch.pi
    return x


def reference(c, x, p, k):
    raw = x.detach().cpu().double()
    if c["workload"] == "map":
        raw.requires_grad_()
        return bench.evaluate(lambda: mapped(raw, c["mapping"]), (raw,), c["action"])
    points = p.detach().cpu().double()
    results = []
    for u, controls in zip(raw.T, points, strict=True):
        u.requires_grad_()
        controls.requires_grad_()

        def forward(u=u, controls=controls):
            return bench.scipy_jets(mapped(u, c["mapping"]), controls, k, 0)[:, 0]

        values = bench.evaluate(forward, (u, controls), c["action"])
        results.append(tuple(v.detach() for v in values))
    return tuple(
        torch.stack(parts, dim=1 if i == 0 or i % 2 else 0) / (1 if i == 0 else c["M"])
        for i, parts in enumerate(zip(*results, strict=True))
    )


def identity(x, lo, hi):
    return x


def comparator(c, x, p, k):
    tc = importlib.import_module("torchcurves")
    info = bench.package_info("torchcurves") or {}
    actual = info.get("commit")
    if actual != PIN:
        raise NotImplementedError(f"expected torchcurves {PIN}, discovered {actual}")
    mode = c["mapping"]
    mapping = identity if mode == "none" else mode
    if c["workload"] == "map":
        fn = tc.maps.resolve_input_map(mapping)
        return lambda: fn(x, 0.0, 1.0)
    owned = c["workload"] == "owned"
    name = "BSplineCurve" if owned else "BSplineBasis"
    cls = getattr(tc, name, None)
    if cls is None:
        raise NotImplementedError(f"torchcurves lacks {name}")
    kwargs = {"degree": 3, "knots_config": k, "input_map": mapping}
    if owned:
        kwargs.update(num_curves=c["M"], dim=c["D"])
    inspect.signature(cls).bind(**kwargs)
    model = cls(**kwargs).to(x)
    with torch.no_grad():
        model.knots.copy_(k)
    if owned:
        model.control_points = p
        return lambda: model(x)
    return lambda: model(x, p)


def build(c):
    b, m, n, d = (c[key] for key in ("B", "M", "N", "D"))
    rng = torch.Generator().manual_seed(c["seed"])
    raw = torch.rand((b, m), generator=rng, dtype=torch.float64)
    x = bench.leaf(0.02 + 0.96 * raw if c["mapping"] == "none" else 4 * raw - 2, c)
    k = bench.knots(n, x.dtype)
    p = None
    if c["workload"] != "map":
        p = bench.leaf(
            torch.randn((m, n, d), generator=rng, dtype=torch.float64) * 0.2, c
        )
        if c["workload"] == "owned":
            p = torch.nn.Parameter(p)
    if c["implementation"] == "torchcurves":
        fn = comparator(c, x, p, k)
    elif c["workload"] == "map":

        def fn():
            return rt.input_map(x, 0.0, 1.0, c["mapping"])
    elif c["workload"] == "owned":
        model = rt.NurbsCurveBank(
            m, 3, n, d, knots=k, dtype=x.dtype, device=x.device, input_map=c["mapping"]
        )
        model.ctrlpts = p

        def fn():
            return model(x)
    else:
        plan = rt.prepare_curve_knots(k, 3, dtype=x.dtype, device=x.device)

        def fn():
            return rt.eval_curve_bank(x, p, plan, 3, input_map=c["mapping"])

    return bench.Work(fn, (x,) if p is None else (x, p), lambda: reference(c, x, p, k))


def main():
    a = bench.settings(bench.parser(__doc__))
    bench.sweep(
        a,
        __file__,
        cases(a),
        build,
        torchcurves_commit=PIN,
        rational_nurbs={
            "status": "unavailable",
            "reason": "pinned TorchCurves BSplineCurve has no weights",
        },
    )


if __name__ == "__main__":
    main()
