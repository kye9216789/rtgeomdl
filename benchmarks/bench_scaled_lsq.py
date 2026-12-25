"""Experimental FP32 fixed LSQ maps. No production dispatch. See residency.md."""

import argparse
import hashlib
import json
import platform
import resource
import time
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import BSpline
from scipy.linalg import solve_triangular

import rtgeomdl as rt
import rtgeomdl.torch as rtt


def axis(m, n=16, power=1, pin=True):
    t = np.linspace(0, 1, m) ** power
    k = np.r_[np.zeros(3), np.linspace(0, 1, n - 2), np.ones(3)]
    return rt.CurveLsqDiffPlan(t, k, 3, n, pin_endpoints=pin)


def qr_map(plan):
    """Economy QR, explicit pinned columns, no square sample identity."""
    design = BSpline.design_matrix(plan.params, plan.knots, 3).toarray()
    free = slice(1, -1) if plan.pin_endpoints else slice(None)
    q, r = np.linalg.qr(design[:, free])
    out = np.zeros(design.T.shape)
    out[free] = solve_triangular(r, q.T)
    if plan.pin_endpoints:
        out[free, 0] -= solve_triangular(r, q.T @ design[:, 0])
        out[free, -1] -= solve_triangular(r, q.T @ design[:, -1])
        out[0, 0] = out[-1, -1] = 1
    return out, float(np.linalg.cond(r))


def surface(axes):
    u, v = axes
    return rt.SurfaceLsqDiffPlan(
        u.params,
        v.params,
        u.knots,
        v.knots,
        3,
        3,
        u.num_ctrlpts,
        v.num_ctrlpts,
        pin_endpoints=u.pin_endpoints,
    )


def transform(maps, x, adjoint):
    if len(maps) == 1:
        a = maps[0]
        return (a.T if adjoint else a) @ x
    a, b = maps
    # Apply U then V, reversing the order in the transpose. No Kronecker map.
    if adjoint:
        tmp = b.T @ x
        return (a.T @ tmp.reshape(a.shape[0], -1)).reshape(a.shape[1], b.shape[1], -1)
    tmp = a @ x.reshape(a.shape[1], -1)
    return b @ tmp.reshape(a.shape[0], b.shape[1], -1)


def scaled(maps, x, adjoint):
    # Order positive IEEE encodings to keep subnormal inputs visible on Metal.
    bits = x.contiguous().view(torch.int32) & 0x7FFFFFFF
    exponent = bits.reshape(-1, x.shape[-1]).amax(0) >> 23
    # Clamp the scale exponent, never the data. Zero uses the smallest normal.
    scale = (exponent.clamp(1, 254) << 23).view(torch.float32)
    z = x / scale
    origin = 0 if adjoint else z.reshape(-1, z.shape[-1])[0]
    delta = z - origin
    y = (transform(maps, delta, adjoint) + origin) * scale
    return y, bits, delta, origin, scale


def host(plan, x, adjoint):
    data = x.cpu().double().contiguous().numpy()
    y = plan.vjp(data) if adjoint else plan.solve(data)
    return torch.from_numpy(y).float().to(x.device)


def apply(mode, plan, maps, x, adjoint):
    if mode == "release":
        return host(plan, x, adjoint), False
    y, bits, delta, origin, scale = scaled(maps, x, adjoint)
    if mode == "guard":
        # A necessary check only. Even a lossless input round trip cannot
        # certify dot products with severe cancellation.
        restored = ((delta + origin) * scale).contiguous().view(torch.int32)
        bad = (
            (restored != x.contiguous().view(torch.int32)).any()
            | (~torch.isfinite(y)).any()
            | (bits >= 0x7F800000).any()
        )
        if bool(bad):
            return host(plan, x, adjoint), True
    return y, False


def stress_inputs(shape, coeff):
    limit = np.finfo("f").max
    x = np.ones(shape, dtype="f")
    yield "zero", x * 0
    yield "constant", x * limit
    yield (
        "opposite",
        np.linspace(-limit.astype("d"), float(limit), shape[0])
        .astype("f")
        .reshape((-1,) + (1,) * (len(shape) - 1))
        * x,
    )
    yield "per_rhs", x * np.array([2.0**-100, 1.0, 2.0**100], dtype="f")
    yield "subnormal", x * np.nextafter(np.float32(0), np.float32(1))
    z = x.copy()
    z.reshape(-1, shape[-1])[1] = 2.0**100
    yield "mixed", z
    z = z.copy()
    z.reshape(-1, shape[-1])[0] = 2.0**-100
    yield "range", z
    # Two nonzero samples cancel exactly for rounded map coefficients.
    # The FP64 QR map generally retains a small nonzero component.
    row = coeff.shape[0] // 2
    i, j = np.argsort(abs(coeff[row]))[-2:]
    z = np.zeros_like(x)
    z[i] = np.float32(coeff[row, j])
    z[j] = -np.float32(coeff[row, i])
    yield "cancel", z * (2.0**40)
    yield "ordinary", np.random.default_rng(215).normal(size=shape).astype("f")


def stress(name, axes, plan, device):
    refs, conds = zip(*(qr_map(a) for a in axes), strict=True)
    matrices = [a.vjp(np.eye(a.num_ctrlpts)).T.copy() for a in axes]
    maps = [torch.tensor(a, device=device, dtype=torch.float32) for a in matrices]
    for adjoint in (False, True):
        shape = tuple(a.shape[0 if adjoint else 1] for a in refs) + (3,)
        coeff = matrices[0].T if adjoint else matrices[0]
        for case, data in stress_inputs(shape, coeff):
            x = torch.tensor(data, device=device)
            ref = transform(refs, data.astype("d"), adjoint)
            with np.errstate(over="ignore"):
                rounded = ref.astype("f")
            valid = np.isfinite(rounded)
            for mode in ("release", "scaled", "guard"):
                y, fallback = apply(mode, plan, maps, x, adjoint)
                y = y.cpu().numpy().astype("d")
                ok = valid & np.isfinite(y)
                err = np.abs(y - ref)
                index = np.unravel_index(np.argmax(np.where(ok, err, -1)), err.shape)
                if case == "cancel":
                    index = (coeff.shape[0] // 2,) + (0,) * (y.ndim - 1)
                print(
                    json.dumps(
                        dict(
                            name=name,
                            device=device,
                            condition=conds,
                            adjoint=adjoint,
                            case=case,
                            mode=mode,
                            fallback=fallback,
                            finite_lost=int((valid & ~ok).sum()),
                            rounded_misses=int((ok & (y != rounded)).sum()),
                            qr_overflow=int((~valid).sum()),
                            max_abs=float(err[ok].max(initial=0)),
                            index=list(map(int, index)),
                            qr=float(ref[index]),
                            actual=float(y[index]) if np.isfinite(y[index]) else None,
                        )
                    )
                )


class Probe(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mode, plan, maps, flags):
        ctx.args = mode, plan, maps
        ctx.flags = flags
        y, flags[0] = apply(mode, plan, maps, x, False)
        return y

    @staticmethod
    def backward(ctx, g):
        gx, ctx.flags[1] = apply(*ctx.args, g, True)
        return gx, None, None, None, None


def timing(name, axes, plan, shape, device, reps, plan_ms, axes_ms=0):
    release = (
        rtt.fit_curve_lsq_with_plan if len(axes) == 1 else rtt.fit_surface_lsq_with_plan
    )

    def sync():
        if device == "mps":
            torch.mps.synchronize()

    rng = np.random.default_rng(215)
    data = rng.normal(size=shape).astype("f")
    seed = rng.normal(size=tuple(a.num_ctrlpts for a in axes) + (shape[-1],)).astype(
        "f"
    )
    x = torch.tensor(data, device=device, requires_grad=True)
    g = torch.tensor(seed, device=device)
    sync()
    t = time.perf_counter_ns()
    maps = [
        torch.tensor(
            a.vjp(np.eye(a.num_ctrlpts)).T.copy(), device=device, dtype=torch.float32
        )
        for a in axes
    ]
    sync()
    setup = (time.perf_counter_ns() - t) / 1e6
    records = {}
    for mode in ("release", "scaled", "guard"):
        records[mode] = dict(
            name=name,
            device=device,
            mode=mode,
            plan_ms=plan_ms,
            extra_setup_ms=setup + axes_ms if mode != "release" else 0,
            extra_map_bytes=sum(a.nbytes for a in maps) if mode != "release" else 0,
            samples_ms=[],
            fallback=[False, False],
        )
    # Rotate order across repetitions to reduce drift. Use an independent
    # fixed seed to separate solve and VJP cancellation.
    modes = list(records)
    for r in range(reps + 2):
        for mode in modes:
            rec = records[mode]
            sync()
            start = time.perf_counter_ns()
            if mode == "release":
                y = release(x, plan)
            else:
                y = Probe.apply(x, mode, plan, maps, rec["fallback"])
            a = time.perf_counter_ns()
            sync()
            b = time.perf_counter_ns()
            gx = torch.autograd.grad(y, x, g)[0]
            c = time.perf_counter_ns()
            sync()
            times = (np.diff([start, a, b, c, time.perf_counter_ns()]) / 1e6).tolist()
            if r == 0:
                rec["cold_ms"] = times
            if r >= 2:
                rec["samples_ms"].append(times)
            if r == 1:
                out = (y.detach().cpu().numpy(), gx.cpu().numpy())
                rec["output"] = out
        modes = modes[1:] + modes[:1]
    ref = records["release"]["output"]
    for rec in records.values():
        rec["max_abs"] = [
            float(np.max(abs(a - b)))
            for a, b in zip(rec.pop("output"), ref, strict=True)
        ]
        rec["rss_highwater"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(json.dumps(rec))


def pinned_repro():
    """Compare corners directly with input, even if normalization loses them."""
    a = axis(5, 4)
    curve = np.ones((5, 1))
    curve[1] = 2.0**100
    grid = np.ones((5, 5, 1))
    grid[0, 1] = 2.0**100
    print(
        json.dumps(
            dict(
                case="pinned",
                expected=1.0,
                curve=a.solve(curve)[::3, 0].tolist(),
                surface=surface([a, a]).solve(grid)[::3, ::3, 0].tolist(),
            )
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", nargs="+", default=["cpu", "mps"])
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--reps", type=int, default=9)
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(
        json.dumps(
            dict(
                torch=torch.__version__,
                system=platform.platform(),
                core=hashlib.sha256(Path(rt._core.__file__).read_bytes()).hexdigest(),
            )
        )
    )
    if not args.timing:
        pinned_repro()
    for device in args.devices:
        if args.timing:
            for m, d in [(256, 3), (256, 384), (4096, 3), (4096, 384)]:
                t = time.perf_counter_ns()
                plan = axis(m)
                timing(
                    f"curve-{m}-{d}",
                    [plan],
                    plan,
                    (m, d),
                    device,
                    args.reps,
                    (time.perf_counter_ns() - t) / 1e6,
                )
            for m in (32, 128):
                t = time.perf_counter_ns()
                axes = [axis(m), axis(2 * m)]
                axes_ms = (time.perf_counter_ns() - t) / 1e6
                t = time.perf_counter_ns()
                plan = surface(axes)
                timing(
                    f"surface-{m}",
                    axes,
                    plan,
                    (m, 2 * m, 3),
                    device,
                    args.reps,
                    (time.perf_counter_ns() - t) / 1e6,
                    axes_ms,
                )
            continue
        for name, a in [("curve", axis(256)), ("cluster", axis(32, 4, 96, False))]:
            stress(name, [a], a, device)
        for name, axes in [
            ("surface", [axis(64, 8, 1.25), axis(37, 6, 1.5)]),
            ("surface-cluster", [axis(32, 4, 96, False), axis(19, 5, 1.5, False)]),
        ]:
            stress(name, axes, surface(axes), device)


if __name__ == "__main__":
    main()
