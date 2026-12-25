"""Strict Kineto Chrome trace audit, for serialized phases with autograd workers."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

REPEATS = {
    f"{path}/repeat{i}/{op}"
    for path in ("fixed", "bridge")
    for i in (1, 2)
    for op in ("forward", "vjp", "infer")
}
PHASES = (
    REPEATS
    | {p.replace("repeat1", "cold") for p in REPEATS if "repeat1" in p}
    | {"roundtrip", "host", "scalar", "sync", "local", "setup"}
)
HOST = {"HtoD", "DtoH"}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit(events):
    spans = defaultdict(list)
    copies = {}
    kernels = {}
    activity = defaultdict(Counter)
    evidence = []
    complete = [e for e in events if e.get("ph") == "X"]
    for e in complete:
        if e.get("cat") == "user_annotation" and e["name"] in PHASES:
            spans[e["name"]].append(e)
    for name in PHASES:
        check(len(spans[name]) == 1, f"{name}: missing or duplicate CPU range")

    ranges = [r for (r,) in spans.values()]
    main = {(r["pid"], r["tid"]) for r in ranges}
    check(len(main) == 1, "inconsistent probe threads")
    workers = [
        r
        for r in complete
        if r.get("cat") == "cpu_op"
        and r["name"].startswith("autograd::engine::evaluate_function: ")
    ]
    attribution = []

    def encloses(r, e):
        return (
            r["ts"] <= e["ts"] < r["ts"] + r["dur"]
            and e["ts"] + e["dur"] <= r["ts"] + r["dur"]
        )

    def owner(e):
        matches = [r for r in ranges if r["pid"] == e["pid"] and encloses(r, e)]
        check(len(matches) == 1, f"ambiguous or missing range for {e}")
        r = matches[0]
        phase = r["name"]
        if r["tid"] != e["tid"]:
            ops = [
                op
                for op in workers
                if (op["pid"], op["tid"]) == (e["pid"], e["tid"])
                and encloses(op, e)
                and encloses(r, op)
            ]
            check(
                phase.endswith("/vjp") and len(ops) == 1,
                f"ambiguous or missing autograd worker evidence for {e}",
            )
            attribution.append(
                [
                    phase,
                    e["name"],
                    e["pid"],
                    e["tid"],
                    e.get("args", {}).get("correlation"),
                    e.get("args", {}).get("External id"),
                    ops[0]["name"],
                ]
            )
        return phase

    def corr(e):
        c = e.get("args", {}).get("correlation")
        check(type(c) is int and c > 0, f"missing correlation {e}")
        return c

    for e in complete:
        if e.get("cat") not in ("cuda_runtime", "cuda_driver"):
            continue
        if "LaunchKernel" in e["name"]:
            c = corr(e)
            check(
                c not in kernels and c not in copies,
                f"duplicate kernel correlation {c}",
            )
            kernels[c] = owner(e)
        elif "Memcpy" in e["name"]:
            c = corr(e)
            check(
                c not in copies and c not in kernels,
                f"duplicate launch correlation {c}",
            )
            copies[c] = owner(e)
        elif "Synchronize" in e["name"]:
            # Explicit harness drains and profiler teardown are outside phases.
            if any(
                r["ts"] <= e["ts"] < r["ts"] + r["dur"]
                or e["ts"] < r["ts"] < e["ts"] + e["dur"]
                for r in ranges
            ):
                activity[owner(e)]["sync"] += 1
    matched = set()
    executed = set()
    for e in complete:
        if e.get("cat") == "kernel":
            c = corr(e)
            check(c in kernels and c not in executed, f"orphan or duplicate kernel {c}")
            executed.add(c)
            activity[kernels[c]]["kernel"] += 1
            continue
        if e.get("cat") != "gpu_memcpy":
            continue
        c = corr(e)
        check(c in copies and c not in matched, f"unmatched or duplicate GPU copy {c}")
        matched.add(c)
        dirs = re.findall(r"\b(?:HtoD|DtoH|DtoD)\b", e["name"])
        check(len(dirs) == 1, f"unknown copy direction {e['name']}")
        phase = copies[c]
        activity[phase][dirs[0]] += 1
        evidence.append([phase, c, dirs[0], e["args"].get("bytes")])
    check(executed == set(kernels), f"missing kernel evidence {set(kernels)-executed}")
    check(matched == set(copies), f"missing GPU activity {set(copies)-matched}")
    for phase in sorted(PHASES):
        counts = activity[phase]
        directions = HOST.intersection(counts)
        if phase == "roundtrip" or phase.startswith("bridge/repeat"):
            check(directions == HOST, f"{phase}: missing direction {HOST-directions}")
        elif phase in ("scalar", "host"):
            check("DtoH" in directions, f"{phase}: missing DtoH calibration")
        elif phase == "sync":
            check(counts["sync"], "missing sync calibration")
        elif phase == "local" or phase.startswith("fixed/repeat"):
            check(not directions, f"{phase}: unexpected host copy")
            if phase != "local":
                check(counts["kernel"], f"{phase}: missing kernel evidence")
                check(not counts["sync"], f"{phase}: forced sync")
    return dict(counts=dict(activity), correlations=evidence, worker_events=attribution)


def audit_file(path):
    return audit(json.loads(Path(path).read_text())["traceEvents"])


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    failed = False
    for path in parser.parse_args().traces:
        try:
            result = audit_file(path)
        except (ValueError, KeyError, TypeError, OSError) as error:
            result = {"error": str(error)}
            failed = True
        print(json.dumps({"trace": str(path), **result}, sort_keys=True))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
