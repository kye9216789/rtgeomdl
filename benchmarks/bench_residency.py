"""Paired FP32 host boundary probe. See residency.md for protocol."""

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch
from scipy.interpolate import BSpline

from torch.utils._python_dispatch import TorchDispatchMode

import rtgeomdl as rt
import rtgeomdl.jax as rj
import rtgeomdl.torch as rtorch


class CopyTrace(TorchDispatchMode):
    """Attribute explicit cross-device copies on a separate diagnostic step."""

    def __init__(self):
        super().__init__()
        self.rows = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func != torch.ops.aten._to_copy.default or "device" not in kwargs:
            return func(*args, **kwargs)
        src, dst = args[0].device.type, kwargs["device"].type
        if src == dst:
            return func(*args, **kwargs)
        start = time.perf_counter_ns()
        result = func(*args, **kwargs)
        self.rows.append(
            [
                src,
                dst,
                args[0].numel() * args[0].element_size(),
                (time.perf_counter_ns() - start) / 1e6,
            ]
        )
        return result


def cases():
    rng = np.random.default_rng(209)
    k = np.r_[np.zeros(3), np.linspace(0, 1, 14), np.ones(3)]
    for side in (32, 128):
        n = side**2
        p = rng.standard_normal((16, 16, 3))
        for grid in (True, False):
            u, v = (
                np.tile(np.linspace(0, 1, side), (2, 1)) if grid else rng.random((2, n))
            ).astype("f")
            yield f"{'grid' if grid else 'scatter'}-{n}", p, (k, u, v, grid)
        q = rng.uniform(0.1, 0.9, (n, 3))
        yield f"project-{n}", q, ()
    for m in (256, 4096):
        for d in (3, 384):
            yield f"curve-{m}-{d}", rng.standard_normal((m, d)), (k,)
    for m in (32, 128):
        yield f"surface-{m}", rng.standard_normal((m, 2 * m, 3)), (k,)


def build(name, x, args, mode, device):
    is_jax = device == "jax"
    api = rj if is_jax else rtorch

    def put(a):
        return (
            jnp.asarray(a, dtype="f")
            if is_jax
            else torch.tensor(a, dtype=torch.float32, device=device)
        )

    def axis(m):
        return rt.CurveLsqDiffPlan(np.linspace(0, 1, m), args[0], 3, 16)

    def matrix(plan):
        return put(plan.vjp(np.eye(16)).T.copy())

    if name.startswith("curve"):
        plan = axis(len(x))
        if mode == "resident":
            a = matrix(plan)
            return lambda z: a @ z
        return lambda z: api.fit_curve_lsq_with_plan(z, plan)
    if name.startswith("surface"):
        m, n = x.shape[:2]
        if mode == "resident":
            a, b = matrix(axis(m)), matrix(axis(n))
            return lambda z: (b @ (a @ z.reshape(m, -1)).reshape(16, n, -1))
        plan = rt.SurfaceLsqDiffPlan(
            np.linspace(0, 1, m), np.linspace(0, 1, n), args[0], args[0], 3, 3, 16, 16
        )
        return lambda z: api.fit_surface_lsq_with_plan(z, plan)
    if name.startswith("project"):
        if mode == "resident":
            return lambda z: (z[:, 1:] ** 2).sum(-1)
        p = put([[0, 0, 0], [1, 0, 0]])
        return lambda z: api.project_curve_distance(
            z, p, np.array([0.0, 0.0, 1.0, 1.0]), 1, squared=True
        )
    k, u, v, grid = args
    if mode == "dynamic":
        a, b = put(u), put(v)
        fn = api.eval_surface_grid if grid else api.eval_surface
        return lambda z: fn(a, b, z, k, k, 3, 3)
    if mode == "resident":
        bu, bv = [BSpline.design_matrix(t, k, 3).toarray() for t in (u, v)]
        if grid:
            a, b = put(bu), put(bv)
            return lambda z: b @ (a @ z.reshape(16, -1)).reshape(len(u), 16, -1)
        w = put((bu[:, :, None] * bv[:, None, :]).reshape(len(u), -1))
        return lambda z: w @ z.reshape(256, 3)
    if is_jax:
        return api.make_surface_eval_fn(k, k, 3, 3, u, v, grid=grid)
    return api.NurbsSurfaceLayer(
        k, k, 3, 3, u, v, grid=grid, device=device, dtype=torch.float32
    )


def measure(name, x, args, mode, device, reps):
    is_jax = device == "jax"

    def sync(y=None):
        if device == "mps":
            torch.mps.synchronize()
        if is_jax:
            jax.block_until_ready(y)

    z = jnp.asarray(x) if is_jax else torch.tensor(x, device=device, requires_grad=True)
    sync(z)
    start = time.perf_counter_ns()
    fn = build(name, x, args, mode, device)
    sync()
    setup = (time.perf_counter_ns() - start) / 1e6
    if is_jax:
        fn = jax.jit(fn)

    def step():
        t = time.perf_counter_ns()
        if is_jax:
            y, pull = jax.vjp(fn, z)
        else:
            y = fn(z)
        a = time.perf_counter_ns()
        sync(y)
        b = time.perf_counter_ns()
        seed = 2 * y / y.size if is_jax else 2 * y / y.numel()
        g = pull(seed)[0] if is_jax else torch.autograd.grad(y, z, seed)[0]
        c = time.perf_counter_ns()
        sync(g)
        return np.diff([t, a, b, c, time.perf_counter_ns()]) / 1e6, y, g

    cold, *_ = step()
    step()
    samples = []
    for _ in range(reps):
        times, y, g = step()
        samples.append(times)
    if is_jax:
        trace = str(
            jax.make_jaxpr(jax.value_and_grad(lambda t: jnp.mean(fn(t) ** 2)))(z)
        )
        events = {s: trace.count(s) for s in ("pure_callback", "debug_callback")}
        out = np.asarray(y), np.asarray(g)
    else:
        out = y.detach().cpu().numpy(), g.cpu().numpy()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            step()
        events = {
            e.key: e.count
            for e in prof.key_averages()
            if any(
                s in e.key for s in ("copy_", "local_scalar", "synchronize", "_to_copy")
            )
        }
    rec = dict(
        name=name,
        mode=mode,
        device=device,
        setup_ms=setup,
        cold_ms=cold.tolist(),
        samples_ms=np.asarray(samples).tolist(),
        events=events,
        rss_highwater=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    if device == "mps":
        with CopyTrace() as trace:
            step()
        rec["cross_device"] = trace.rows
        rec["live_bytes"] = torch.mps.current_allocated_memory()
    return rec, out


def stress_lsq(name, x, args, device):
    """Check raw and translated FP32 maps without overflowing a loss seed."""
    fixed = build(name, x, args, "fixed", device)
    resident = build(name, x, args, "resident", device)
    limit = np.finfo("f").max
    for case, value in (("translated", 1e8), ("constant", limit), ("opposite", limit)):
        data = np.full(x.shape, value, dtype="f")
        if case == "opposite":
            data[0] *= -1
        z = jnp.asarray(data) if device == "jax" else torch.tensor(data, device=device)
        origin = z.reshape(-1, z.shape[-1])[0]
        for mode, y in (
            ("fixed", fixed(z)),
            ("resident", resident(z)),
            ("centered", origin + resident(z - origin)),
        ):
            host = np.asarray(y if device == "jax" else y.cpu(), dtype=np.float64)
            print(
                json.dumps(
                    dict(
                        name=name,
                        device=device,
                        case=case,
                        mode=mode,
                        nonfinite=int(np.count_nonzero(~np.isfinite(host))),
                        constant_error=float(np.max(abs(host - float(value))))
                        if case != "opposite" and np.isfinite(host).all()
                        else None,
                    )
                )
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--filter", default="")
    parser.add_argument("--devices", nargs="+", default=["cpu", "mps", "jax"])
    parser.add_argument("--stress-lsq", action="store_true")
    opt = parser.parse_args()
    torch.set_num_threads(4)
    print(
        json.dumps(
            dict(
                head=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                core=hashlib.sha256(Path(rt._core.__file__).read_bytes()).hexdigest(),
                system=platform.platform(),
                torch=torch.__version__,
                jax=jax.__version__,
                devices=str(jax.devices()),
                threads={
                    k: v
                    for k, v in os.environ.items()
                    if k.endswith("THREADS") or k == "XLA_FLAGS"
                },
            )
        )
    )
    for name, x, args in cases():
        if opt.filter not in name:
            continue
        if opt.stress_lsq:
            if len(args) == 1:
                for dev in opt.devices:
                    stress_lsq(name, x, args, dev)
            continue
        ref = None
        for dev in opt.devices:
            for mode in (
                ["fixed", "resident", "dynamic"]
                if len(args) == 4
                else ["fixed", "resident"]
            ):
                rec, out = measure(name, x.astype("f"), args, mode, dev, opt.reps)
                if ref is None:
                    ref = out
                rec["max_abs"] = [
                    float(np.max(abs(a - b))) for a, b in zip(out, ref, strict=True)
                ]
                print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
