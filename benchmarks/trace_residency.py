"""Run each framework in its own process. No update or training loop."""

import argparse
import json
import hashlib
import os
import platform
import re
from dataclasses import dataclass
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import numpy as np


def log(stage, **fields):
    print(json.dumps(dict(stage=stage, **fields)), flush=True)


K = np.array([0.0, 0.0, 1.0, 1.0])
U = np.array([0.125, 0.5, 0.75], np.float32)


@dataclass
class Inputs:
    points: np.ndarray
    seed: np.ndarray
    v: np.ndarray
    values: np.ndarray
    controls: np.ndarray
    du: np.ndarray | None
    dv: np.ndarray | None


def reference(case, *, alternate=False):
    """Dyadic data make the linear and bilinear contractions exact in FP32."""
    P = np.array([[2.0, -4.0], [6.0, 4.0]], np.float32)
    S = np.array([[2.0, -1.0], [-1.0, 4.0], [3.0, 2.0]], np.float32)
    B = np.stack((1 - U, U), axis=1)

    GU = GV = None
    grid = case == "grid"
    surface = case != "curve"
    V = np.array([0.25, 0.875] if grid else [0.75, 0.125, 0.5], np.float32)
    if surface:
        P = np.array(
            [[[2.0, -4.0], [-2.0, 1.0]], [[6.0, 4.0], [3.0, -3.0]]], np.float32
        )
        shape = (len(U), len(V)) if grid else (len(U),)
        S = (np.arange(np.prod(shape) * 2).reshape(*shape, 2) % 7 - 3).astype(
            np.float32
        )
    if alternate:
        # A different pattern, not a scalar multiple of the first seed.
        S = np.roll(S, 1, axis=0) + np.array([1.0, -2.0], np.float32)
    if surface:
        Y = np.zeros_like(S)
        G = np.zeros_like(P)
        GU, GV = np.zeros_like(U), np.zeros_like(V)
        for idx in np.ndindex(shape):
            u, v = float(U[idx[0]]), float(V[idx[-1]])
            GU[idx[0]] += S[idx] @ (
                (1 - v) * (P[1, 0] - P[0, 0]) + v * (P[1, 1] - P[0, 1])
            )
            GV[idx[-1]] += S[idx] @ (
                (1 - u) * (P[0, 1] - P[0, 0]) + u * (P[1, 1] - P[1, 0])
            )
            for i, j in np.ndindex(2, 2):
                coeff = (u if i else 1 - u) * (v if j else 1 - v)
                Y[idx] += coeff * P[i, j]
                G[i, j] += coeff * S[idx]
    else:
        Y, G = B @ P, B.T @ S

    return Inputs(P, S, V, Y, G, GU, GV)


def dynamic(api, case, u, v, z):
    if case == "curve":
        return api.eval_curve(u, z, K, 1)
    fn = api.eval_surface_grid if case == "grid" else api.eval_surface
    return fn(u, v, z, K, K, 1, 1)


def oracle(stage, result, ref):
    np.testing.assert_array_equal(result, ref)
    log(stage, checked=True)


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def torch_probe(case, out_dir, index, data):
    import torch as t
    import rtgeomdl.torch as api
    from torch.utils._python_dispatch import TorchDispatchMode
    from unittest.mock import patch

    gpu = index is not None
    surface = case != "curve"
    grid = case == "grid"
    P, S, V = data.points, data.seed, data.v
    Y, G, GU, GV = data.values, data.controls, data.du, data.dv

    if gpu:
        require(
            t.version.cuda and t.cuda.is_available() and index < t.cuda.device_count(),
            "requested CUDA device unavailable",
        )
        t.cuda.set_device(index)
    device = t.device("cuda", index) if gpu else t.device("cpu")
    log(
        "torch",
        version=t.__version__,
        gpu=t.cuda.get_device_name(device) if gpu else None,
        selected=str(device),
        threads=t.get_num_threads(),
    )

    class Monitor(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kw = kwargs or {}
            src = dst = None
            if func == t.ops.aten._local_scalar_dense.default:
                counts["scalar"] += 1
            if func == t.ops.aten._to_copy.default and kw.get("device") is not None:
                src = args[0]
                dst = t.device(kw["device"])
            if func == t.ops.aten.copy_.default:
                src = args[1]
                dst = args[0].device
            if src is not None:
                if src.device.type != dst.type:
                    tag = src.device.type + "->" + dst.type
                    counts[tag] += 1
                    counts[tag + "_source_bytes"] += src.numel() * src.element_size()
                else:
                    counts["local_copy"] += 1
            return func(*args, **kw)

    orig = t.Tensor.numpy

    def numpy(self, *args, **kw):
        counts["numpy"] += 1
        return orig(self, *args, **kw)

    def stage(name, fn):
        nonlocal counts
        counts = Counter()
        with t.profiler.record_function(name), Monitor(), patch.object(
            t.Tensor, "numpy", numpy
        ):
            out = fn()
        log(name, dispatch=counts)
        records[name] = counts
        return out

    def setup():
        return (
            t.as_tensor(P, device=device).requires_grad_(),
            t.as_tensor(U, device=device).requires_grad_(surface),
            t.as_tensor(S, device=device),
            t.as_tensor(V, device=device).requires_grad_(surface),
            api.NurbsSurfaceLayer(
                K, K, 1, 1, U, V, grid=grid, device=device, dtype=t.float32
            )
            if surface
            else api.NurbsCurveLayer(K, 1, U, device=device, dtype=t.float32),
        )

    def bridge(z):
        if not surface:
            # Keep the transfer calibration independent of CUDA dispatch.
            from rtgeomdl.torch.ops_eval import _EvalCurveFn

            return _EvalCurveFn.apply(u, z, None, K, 1)
        from rtgeomdl.torch.ops_eval import _EvalSurfaceFn, _EvalSurfaceGridFn

        native = _EvalSurfaceGridFn if grid else _EvalSurfaceFn
        return native.apply(u, vs, z, None, K, K, 1, 1)

    counts = Counter()
    records = {}
    checks = []
    acts = [t.profiler.ProfilerActivity.CPU]
    if gpu:
        acts.append(t.profiler.ProfilerActivity.CUDA)
    with t.profiler.profile(activities=acts) as prof:
        x, u, s, vs, fixed = stage("setup", setup)
        require(
            all(v.device == device for v in (x, u, s, vs, *fixed.buffers())),
            "wrong Torch setup device",
        )
        for name, fn in [
            ("fixed", fixed),
            ("bridge", bridge),
        ]:
            for rep in ("cold", "repeat1", "repeat2"):
                prefix = name + "/" + rep + "/"
                y = stage(prefix + "forward", lambda: fn(x))
                if surface and name == "bridge":
                    g, gu, gv = stage(
                        prefix + "vjp", lambda: t.autograd.grad(y, (x, u, vs), s)
                    )
                    checks.extend([(prefix + "du", gu, GU), (prefix + "dv", gv, GV)])
                else:
                    g = stage(prefix + "vjp", lambda: t.autograd.grad(y, x, s)[0])
                with t.inference_mode():
                    v = stage(prefix + "infer", lambda: fn(x))
                checks.extend(
                    [
                        (prefix + "out", y, Y),
                        (prefix + "grad", g, G),
                        (prefix + "predict", v, Y),
                    ]
                )
        stage("local", lambda: t.empty_like(x).copy_(x.detach()))
        stage("scalar", lambda: x.reshape(-1)[0].item())
        stage("host", lambda: x.detach().cpu().numpy().copy())
        if gpu:
            stage("roundtrip", lambda: x.detach().cpu().to(device))
            stage("sync", t.cuda.synchronize)
            t.cuda.synchronize()
    prof.export_chrome_trace(str(out_dir / "torch.json"))
    for name, y, ref in checks:
        require(y.device == device, "wrong device")
        oracle(name, y.detach().cpu().numpy(), ref)
    events = prof.events()
    runtime = Counter()
    for e in events:
        parent = e.cpu_parent
        while parent is not None and parent.name not in records:
            parent = parent.cpu_parent
        if parent is not None and ("Synchronize" in e.name or "Memcpy" in e.name):
            runtime[parent.name + " " + e.name] += 1
    log("runtime", events=runtime)
    require(records["scalar"]["scalar"] and records["host"]["numpy"], "missed control")
    require(
        records["local"]["local_copy"]
        and not any("->" in key for key in records["local"]),
        "local copy misclassified",
    )
    if gpu:
        require(
            any(e.device_type == t.autograd.DeviceType.CUDA for e in events),
            "no CUDA device events",
        )
        require(
            all(records["roundtrip"][k] for k in ("cpu->cuda", "cuda->cpu")),
            "missed transfer",
        )
        require(
            any(k.startswith("sync ") for k in runtime)
            and any(k.startswith("roundtrip ") for k in runtime),
            "incomplete CUDA runtime trace",
        )
        from audit_residency import audit_file

        log("kineto", **audit_file(out_dir / "torch.json"))
    for key, c in records.items():
        if key.startswith("fixed/repeat"):
            require(
                not any(c[k] for k in ("numpy", "scalar", "cpu->cuda", "cuda->cpu")),
                key,
            )
        if key.startswith("bridge/repeat"):
            require(c["numpy"] > 0, key)
            if gpu and not key.endswith("/infer"):
                require(c["cuda->cpu"] and c["cpu->cuda"], key + " missing transfer")
    require(
        not any(k.startswith("fixed/repeat") and "Synchronize" in k for k in runtime),
        "fixed sync",
    )


def pullback_reference(data, bridge):
    if bridge and data.du is not None:
        return data.controls, data.du, data.dv
    return data.controls


def jax_probe(case, out_dir, index, data):
    import jax as j
    import rtgeomdl.jax as api
    from unittest.mock import patch

    gpu = index is not None
    surface = case != "curve"
    grid = case == "grid"
    P, V, Y = data.points, data.v, data.values
    references = (data, reference(case, alternate=True))

    devices = j.local_devices()
    require(not gpu or index < len(devices), "requested JAX device unavailable")
    device = devices[index if gpu else 0]
    require(
        j.default_backend() == ("gpu" if gpu else "cpu")
        and device.platform == ("gpu" if gpu else "cpu"),
        "wrong JAX backend or GPU",
    )
    log(
        "jax",
        version=j.__version__,
        backend=j.default_backend(),
        hardware=device.device_kind,
        selected=str(device),
    )
    if gpu:
        require(bool(j.devices("cpu")), "CPU callback backend unavailable")
    hits = []
    validations = []
    original_debug = j.debug.callback
    original = j.pure_callback

    def instrument(fn, *args, **kw):
        def observed(*xs, **kwargs):
            hits.append(getattr(fn, "__name__", "unknown"))
            return fn(*xs, **kwargs)

        return original(observed, *args, **kw)

    def instrument_debug(fn, *args, **kw):
        def observed(*xs, **kwargs):
            validations.append(getattr(fn, "__name__", "unknown"))
            return fn(*xs, **kwargs)

        return original_debug(observed, *args, **kw)

    with j.default_device(device), patch.object(j, "pure_callback", instrument), patch.object(
        j.debug, "callback", instrument_debug
    ), (
        j.profiler.trace(str(out_dir)) if gpu else nullcontext()
    ):
        with j.profiler.TraceAnnotation("setup"):
            x, u, vs = [j.device_put(v, device) for v in (P, U, V)]
            seeds = tuple(j.device_put(r.seed, device) for r in references)
            fixed = (
                api.make_surface_eval_fn(K, K, 1, 1, U, V, grid=grid)
                if surface
                else api.make_curve_eval_fn(K, 1, U)
            )
        j.block_until_ready((x, u, vs, *seeds))
        require(
            all(v.devices() == {device} for v in (x, u, vs, *seeds)),
            "wrong JAX setup device",
        )

        def injected(z):
            return j.pure_callback(
                lambda q: np.asarray(q).copy(), j.ShapeDtypeStruct(z.shape, z.dtype), z
            )

        def bridge(z, x_u=u, x_v=vs):
            if grid:
                return dynamic(api, case, x_u, x_v, z)
            # Equal weights preserve the polynomial but force fallback.
            if surface:
                weights = j.numpy.full((2, 2), 256., dtype=z.dtype)
                return api.eval_surface(x_u, x_v, z, K, K, 1, 1, weights)
            return api.eval_curve(x_u, z, K, 1, j.numpy.full((2,), 256., dtype=z.dtype))

        paths = [("fixed", fixed), ("bridge", bridge), ("injected", injected)]
        if not grid:
            def resident(z, x_u=u, x_v=vs):
                return dynamic(api, case, x_u, x_v, z)

            paths.append(("dynamic", resident))
        for name, f in paths:
            cases = [("infer", f)]
            if name in ("bridge", "dynamic") and surface:

                def pull(z, seed):
                    return j.vjp(f, z, u, vs)[1](seed)

                cases.append(("vjp", pull))
            elif name != "injected":
                cases.append(("vjp", lambda z, seed: j.vjp(f, z)[1](seed)[0]))
            for phase, fn in cases:
                label = name + "/" + phase
                vjp = phase == "vjp"
                args = [(x, seed) if vjp else (x,) for seed in seeds]
                with j.profiler.TraceAnnotation(label + "/trace"):
                    graph = str(j.make_jaxpr(fn)(*args[0]))
                    (out_dir / (name + "-" + phase + ".jaxpr")).write_text(graph)
                with j.profiler.TraceAnnotation(label + "/compile"):
                    executable = j.jit(fn).lower(*args[0]).compile()
                results = []
                for rep, seed_id in (("cold", 0), ("repeat1", 1), ("repeat2", 0)):
                    hits.clear()
                    validations.clear()
                    call_args = args[seed_id]
                    with j.profiler.TraceAnnotation(label + "/" + rep):
                        y = executable(*call_args)
                    with j.profiler.TraceAnnotation(label + "/drain"):
                        j.block_until_ready(y)
                        j.effects_barrier()
                    log(
                        label + "/" + rep,
                        seed_id=seed_id if vjp else None,
                        runtime_callbacks=hits,
                        runtime_validations=validations,
                        static_mentions=graph.count("pure_callback"),
                    )
                    require(
                        bool(hits) == (name in ("bridge", "injected")), "callback mismatch " + label
                    )
                    require(
                        bool(validations) == (name == "bridge" and not grid),
                        "validation mismatch " + label,
                    )
                    require(
                        all(leaf.devices() == {device} for leaf in j.tree.leaves(y)),
                        "wrong result device",
                    )
                    results.append((rep, seed_id, y))
                with j.profiler.TraceAnnotation(label + "/verify"):
                    for rep, seed_id, y in results:
                        if vjp:
                            ref = pullback_reference(
                                references[seed_id], name in ("bridge", "dynamic")
                            )
                        else:
                            ref = P if name == "injected" else Y
                        for i, (actual, target) in enumerate(
                            zip(j.tree.leaves(y), j.tree.leaves(ref), strict=True)
                        ):
                            oracle(f"{label}/{rep}/{i}", np.asarray(actual), target)
        with j.profiler.TraceAnnotation("explicit_get"):
            host = np.asarray(j.device_get(x))
        with j.profiler.TraceAnnotation("explicit_put"):
            copy = j.device_put(host.copy(), device)
        with j.profiler.TraceAnnotation("drain"):
            copy.block_until_ready()
        with j.profiler.TraceAnnotation("scalar"):
            scalar = float(x.reshape(-1)[0])
        require(scalar == 2.0, "scalar")
    if gpu:
        require(any(out_dir.rglob("*.xplane.pb")), "no JAX XPlane trace")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("framework", choices=("torch", "jax"))
    p.add_argument("device", help="cpu or cuda:N (visible local ordinal)")
    p.add_argument("case", choices=("curve", "grid", "scattered"))
    p.add_argument("out", type=Path, help="new trace directory")
    a = p.parse_args()
    if not re.fullmatch(r"cpu|cuda:[0-9]+", a.device):
        p.error("specify cpu or cuda:N")
    index = None if a.device == "cpu" else int(a.device.split(":")[1])
    if a.framework == "jax":
        os.environ["JAX_PLATFORMS"] = "cpu" if index is None else "cuda,cpu"
    import rtgeomdl as rt

    a.out.mkdir(parents=True, exist_ok=False)
    log(
        "env",
        python=platform.python_version(),
        numpy=np.__version__,
        core=rt._core.__file__,
        sha256=hashlib.sha256(Path(rt._core.__file__).read_bytes()).hexdigest(),
        device=a.device,
        case=a.case,
    )

    run = torch_probe if a.framework == "torch" else jax_probe
    run(a.case, a.out, index, reference(a.case))
    log("functional_controls_complete", cuda_trace_review_required=index is not None)


if __name__ == "__main__":
    main()
