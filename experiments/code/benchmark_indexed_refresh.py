"""Replay sealed categories and benchmark exact refresh on a resident descriptor bank."""

from __future__ import annotations

import argparse
from functools import partial
import gc
from itertools import product
import os
from pathlib import Path
import platform
import resource
import time

import numpy as np
import torch
import torch.nn.functional as F

from canonical_refresh import CANDIDATE, PARENT, refresh_limits
from final_round import SEEDS, set_threads, stamp, write_csv
from fmow_confirm import SHOTS, TIMING_SEEDS, pair_key
from fmow_data import digest, json_value, save_json
from indexed_refresh import CategoryArchive, _head_bounds, _record
from naip_confirm import CACHE_METHODS, METHODS

BATCH = 2048
CPU = 18
SIBLING = 42
WARM_REPEATS = 15
COLD_REPEATS = 9
SEQUENCE_REPEATS = 9
EVICT_MIB = 128
ROUTES = ("full", "legacy", "pair", "centered")
SIZES = (570, 9120, 36480)
CLASSES = (6, 24, 64)
MAGNITUDES = (0.03125, 0.25, 1., 4.)
SEQUENCES = ((570, 6), (9120, 24), (36480, 64))
PROTOCOL = "INDEXED_REFRESH_PROTOCOL.md"
TIMERS = (
    "legacy_bound", "target_bound_inputs", "thresholds", "winner_lookup", "gap_lookup_dirty_rows",
    "descriptor_gather", "sparse_score", "sparse_argmax_guard", "reference_repair",
    "label_copy_write", "reference_score_output",
)


class FrozenBank:
    def __init__(self, source, evidence):
        self.source = source
        self.evidence = evidence
        self.score_receipt = json_value(evidence / "naip-score-complete.json")
        self.head_receipt = json_value(evidence / "naip-heads-receipt.json")
        self.feature_receipt = json_value(evidence / "naip-feature-test.json")
        path = source / "features-test.pt"
        if digest(path) != self.feature_receipt["feature_sha256"]:
            raise ValueError("Descriptor bank differs from the sealed NAIP run.")
        features = torch.load(path, map_location="cpu", weights_only=True)
        views = F.normalize(features["views"].float(), dim=-1).transpose(0, 1).contiguous()
        self.x = views[0]
        self.classes = tuple(features["classes"])
        if self.x.shape != (SIZES[0], 512) or len(self.classes) != CLASSES[0]:
            raise ValueError("Unexpected sealed bank dimensions.")

    def heads(self, key, methods):
        path = self.source / "heads" / f"{key}.pt"
        if digest(path) != self.head_receipt["heads_sha256"][key]:
            raise ValueError(f"Head {key} differs from its sealed version.")
        values = torch.load(path, map_location="cpu", weights_only=True)
        return {name: {**values[name], "class_order": self.classes} for name in methods}

    def logits(self, key):
        path = self.source / "scores" / f"{key}.npy"
        if digest(path) != self.score_receipt["scores_sha256"][key]:
            raise ValueError(f"Scores for {key} differ from the sealed score receipt.")
        return torch.from_numpy(np.load(path, allow_pickle=False))

    def receipt(self):
        names = (PROTOCOL, "naip-heads-receipt.json", "naip-feature-test.json",
                 "naip-score-complete.json")
        code = (Path(__file__), Path(__file__).with_name("indexed_refresh.py"))
        return {
            "evidence_sha256": {name: digest(self.evidence / name) for name in names},
            "code_sha256": {p.name: digest(p) for p in code},
            "scope": "sealed category replay and resident CPU timing only",
        }


def write_artifacts(output, bank, name, rows, extra):
    path = output / f"{name}.csv"
    write_csv(path, rows)
    save_json(output / f"{name}-receipt.json", {
        **bank.receipt(), **extra, "rows": len(rows), "csv_sha256": digest(path),
        "finished_utc": stamp(), "python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    })


def category_replay(bank, output):
    archive = CategoryArchive(bank.x, bank.classes, batch_size=BATCH)
    rows = []
    for shot, seed in product(SHOTS, SEEDS):
        key = pair_key(shot, seed)
        heads = bank.heads(key, (PARENT, *CACHE_METHODS))
        logits = bank.logits(key)
        index = archive.build_index(heads[PARENT])
        old = archive.rescore(heads[PARENT])
        if not torch.equal(old, logits[METHODS.index(PARENT), 0].argmax(1)):
            raise ValueError(f"Anchor and sealed argmax differ for {key}.")
        for method in CACHE_METHODS:
            target = heads[method]
            production = logits[METHODS.index(method), 0].argmax(1)
            reference = archive.rescore(target)
            if not torch.equal(production, reference):
                raise ValueError(f"Full batch and sealed argmax differ for {key}, {method}.")
            for bound in ("pair", "centered"):
                result = archive.refresh(index, target, method=bound)
                mismatches = int((result.labels != production).sum())
                if mismatches:
                    raise ValueError(f"Refresh and production argmax differ for {key}, {method}, {bound}.")
                rows.append({"shot": shot, "seed": seed, "method": method, "bound": bound,
                             "sites": len(old), "mismatches": mismatches,
                             "label_changes": int((old != production).sum()), "dirty": result.dirty,
                             "sparse_rows": result.sparse_rows, "reference_rows": result.reference_rows,
                             "reference_batches": result.reference_batches})
    write_artifacts(output, bank, "category-replay", rows, {"batch_size": BATCH})
    print(f"Replayed {len(rows)} bound/method/draw cells, {sum(r['sites'] for r in rows):,} decisions.",
          flush=True)


def legacy(archive, cache, parent, target, profile=None):
    anchor, gaps = cache
    start = _record(profile, None, 0)
    limits = refresh_limits(parent, target).numpy()
    start = _record(profile, "legacy_bound", start)
    bounds = _head_bounds(target, archive._x.shape[1], archive._classes)
    start = _record(profile, "target_bound_inputs", start)
    selected = limits[anchor.labels.numpy()]
    start = _record(profile, "winner_lookup", start)
    dirty = np.flatnonzero(gaps <= selected)
    _record(profile, "gap_lookup_dirty_rows", start)
    return archive._apply(anchor, target, bounds, dirty, profile)


def catalogue_case(bank, key, n, c):
    heads = bank.heads(key, (PARENT, CANDIDATE))
    parent, updated = heads[PARENT], heads[CANDIDATE]
    if n == len(bank.x):
        x = bank.x
    else:
        if n % len(bank.x):
            raise ValueError("Scale-up requires complete copies of the sealed descriptor bank.")
        x = bank.x.repeat((n // len(bank.x), 1))
    if c == len(bank.classes):
        return x, parent, updated
    if updated["scale"] != parent["scale"]:
        raise ValueError("Class scale-up expects a common parent/target scale.")
    old = parent["weight"]
    delta = updated["weight"] - old
    width, classes = old.shape
    rng = torch.Generator().manual_seed(73811 + c)
    size = old.norm(dim=0).median()
    noise = F.normalize(torch.randn(width, c - classes, generator=rng), dim=0)
    basis = old[:, torch.arange(c - classes) % classes]
    extra = F.normalize(.90 * basis + .30 * size * noise, dim=0) * size
    step = F.normalize(torch.randn(width, c - classes, generator=rng), dim=0) * delta.norm(dim=0).median()
    order = parent["class_order"] + tuple(f"synthetic-class-{j}" for j in range(classes, c))
    return (x, {**parent, "weight": torch.cat((old, extra), 1), "class_order": order},
            {**updated, "weight": torch.cat((updated["weight"], extra + step), 1), "class_order": order})


def interpolate(parent, target, magnitude):
    if magnitude == 1.:
        return target
    return {**target, "weight": parent["weight"] + magnitude * (target["weight"] - parent["weight"])}


def measured(fn, eviction=None, *, warm=True):
    if eviction is not None:
        # Read/write one byte per cache line in a buffer larger than either socket LLC.
        eviction[::64] += 1
    elif warm:
        fn()
    tick = time.perf_counter_ns()
    out = fn()
    return (time.perf_counter_ns() - tick) / 1e3, out


def configuration(bank, key, n, c):
    x, parent, target = catalogue_case(bank, key, n, c)
    archive = CategoryArchive(x, parent["class_order"], batch_size=BATCH)
    cache = archive._cache(parent)
    index = archive._index(cache)
    if index is None:
        raise ValueError("Benchmark input failed certificate validation.")
    return archive, parent, target, cache, index


def collect_single(bank, rng, eviction):
    cases = [("real", pair_key(s, seed), 570, 6, 1.)
             for s, seed in product((4, 8), TIMING_SEEDS)]
    cases += [("synthetic", "04-201", n, c, factor) for n, c, factor in product(SIZES, CLASSES, MAGNITUDES)]
    for kind, key, n, c, factor in cases:
        archive, parent, updated, cache, index = configuration(bank, key, n, c)
        target = interpolate(parent, updated, factor)
        primary = archive.rescore(target)
        changes = int((cache[0].labels != primary).sum())
        anchor_bytes = cache[0].head.nbytes + cache[0].labels.nbytes + cache[1].nbytes
        call = {"full": partial(archive.rescore, target),
                "legacy": partial(legacy, archive, cache, parent, target),
                "pair": partial(archive.refresh, index, target, method="pair"),
                "centered": partial(archive.refresh, index, target)}
        calls = {}
        for route, fn in call.items():
            trace = {}
            if route == "full":
                start = _record(trace, None, 0)
                labels = fn()
                _record(trace, "reference_score_output", start)
                dirty, sparse, reference, bytes_used = n, 0, n, 0
            else:
                result = fn(profile=trace)
                labels = result.labels
                dirty, sparse, reference = result.dirty, result.sparse_rows, result.reference_rows
                bytes_used = anchor_bytes if route == "legacy" else index.nbytes
            if not torch.equal(labels, primary):
                raise ValueError(f"Measured path {route} mismatches full argmax at {kind}, {key}, {n}, {c}, {factor}.")
            calls[route] = (dirty, sparse, reference, bytes_used)

        # Record stage instrumentation in separate invocations from the totals.
        phases = {}
        for route, fn in call.items():
            stage_calls = []
            for _ in range(5):
                trace = {}
                if route == "full":
                    start = _record(trace, None, 0)
                    fn()
                    _record(trace, "reference_score_output", start)
                else:
                    fn(profile=trace)
                stage_calls.append(trace)
            phases[route] = {name: round(float(np.median([r.get(name, 0) for r in stage_calls])) / 1e3, 3)
                             for name in TIMERS}

        for state, repeat in (("warm", WARM_REPEATS), ("evicted", COLD_REPEATS)):
            for i in range(repeat):
                for order, route in enumerate(rng.permutation(ROUTES)):
                    use_evict = eviction if state == "evicted" else None
                    elapsed, _ = measured(call[route], use_evict)
                    dirty, sparse, reference, store = calls[route]
                    yield {"cohort": kind, "head": key, "items": n, "classes": c, "magnitude": factor,
                           "state": state, "repeat": i, "route": route, "order": order,
                           "wall_us": round(elapsed, 3), "dirty": dirty, "sparse_rows": sparse,
                           "reference_rows": reference, "label_changes": changes, "payload_bytes": store}
        print(f"{kind} {key}: {n} rows x {c} classes, magnitude {factor:g}", flush=True)
        yield {route: {"cohort": kind, "head": key, "items": n, "classes": c, "magnitude": factor,
                       "route": route, **phase} for route, phase in phases.items()}


def collect_lifecycle(bank, rng, eviction):
    for n, c in SEQUENCES:
        archive, parent, updated, cache, index = configuration(bank, "04-201", n, c)
        reordered = CategoryArchive(archive._x.flip(0), parent["class_order"], batch_size=BATCH)
        last = interpolate(parent, updated, 1.)
        if not torch.equal(reordered.refresh(index, last).labels, reordered.rescore(last)):
            raise ValueError("A stale bank index escaped the reference fallback.")
        setup = {
            "anchor_scores_gaps": partial(archive._cache, parent),
            "sort_index": partial(archive._index, cache),
            "build_index": partial(archive.build_index, parent),
            "invalidated_full": partial(reordered.refresh, index, last),
            "reordered_full": partial(reordered.rescore, last),
            "rebuild_on_reorder": partial(reordered.build_index, parent),
        }
        for state, evict in (("warm", None), ("evicted", eviction)):
            for repeat in range(SEQUENCE_REPEATS):
                for order, name in enumerate(rng.permutation(tuple(setup))):
                    elapsed, _ = measured(setup[name], evict)
                    yield {"items": n, "classes": c, "workload": name, "updates": 0, "state": state,
                           "repeat": repeat, "route": "setup", "order": order, "wall_us": round(elapsed, 3)}
        for rate, divisor in (("small_steps", 128.), ("large_steps", 16.)):
            versions = [interpolate(parent, updated, (i + 1) / divisor) for i in range(16)]
            reference = [archive.rescore(head) for head in versions]
            for method in ("pair", "centered"):
                for head, labels in zip(versions, reference):
                    if not torch.equal(archive.refresh(index, head, method=method).labels, labels):
                        raise ValueError("Multi-version refresh differs from the fixed reference.")
            for updates in (1, 4, 16):
                targets = versions[:updates]

                def sequence(route):
                    if route == "full":
                        for head in targets:
                            result = archive.rescore(head)
                    elif route == "legacy":
                        new_cache = archive._cache(parent)
                        for head in targets:
                            result = legacy(archive, new_cache, parent, head)
                    else:
                        new_index = archive.build_index(parent)
                        for head in targets:
                            result = archive.refresh(new_index, head, method=route)
                    return result

                for repeat in range(SEQUENCE_REPEATS):
                    for order, route in enumerate(rng.permutation(ROUTES)):
                        elapsed, result = measured(partial(sequence, route), eviction)
                        labels = result if route == "full" else result.labels
                        if not torch.equal(labels, reference[updates - 1]):
                            raise ValueError("The measured sequence ended with different categories.")
                        yield {"items": n, "classes": c, "workload": rate, "updates": updates,
                               "state": "evicted", "repeat": repeat, "route": route, "order": order,
                               "wall_us": round(elapsed, 3)}
        print(f"Lifecycle complete: {n} rows x {c} classes.", flush=True)


def cpu_clock(core):
    with Path("/proc/stat").open() as system:
        fields = next(line.split()[1:9] for line in system if line.startswith(f"cpu{core} "))
    counts = [int(value) for value in fields]
    return {"total_ticks": sum(counts), "idle_ticks": counts[3] + counts[4]}


def timing(bank, output, run_id):
    if os.sched_getaffinity(0) != {CPU}:
        raise ValueError(f"Use the locked single-core timing affinity {CPU}.")
    rng = np.random.default_rng(1795348474 + run_id)
    eviction = np.zeros(EVICT_MIB * 1024 ** 2, dtype=np.uint8)
    eviction[::64] = 1
    cpu_start = {i: cpu_clock(i) for i in (CPU, SIBLING)}
    started = stamp()
    tick = time.perf_counter()
    process_start = time.process_time()
    gc.collect()
    gc.disable()
    try:
        timings, stages = [], []
        for row in collect_single(bank, rng, eviction):
            if "wall_us" in row:
                timings.append(row)
            else:
                stages.extend(row.values())
        life = list(collect_lifecycle(bank, rng, eviction))
    finally:
        gc.enable()
    extra = {"run": run_id, "started_utc": started, "batch_size": BATCH, "eviction_mib": EVICT_MIB,
             "cpu_clock_start": cpu_start, "cpu_clock_end": {i: cpu_clock(i) for i in (CPU, SIBLING)},
             "elapsed_s": time.perf_counter() - tick, "process_cpu_s": time.process_time() - process_start,
             "worker_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             "cpu_model": next(r.split(": ", 1)[1] for r in Path("/proc/cpuinfo").read_text().splitlines()
                               if r.startswith("model name")),
             "thread_environment": {k: os.environ.get(k) for k in
                                    ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}
    for name, rows in (("timing", timings), ("stages", stages), ("lifecycle", life)):
        write_artifacts(output, bank, f"{name}-{run_id}", rows, extra)
    print(f"Timing run {run_id}: {len(timings)} calls and {len(life)} lifecycle samples.", flush=True)


def rss():
    result = {}
    for row in Path("/proc/self/status").read_text().splitlines():
        if row.startswith(("VmHWM:", "VmRSS:")):
            key, value, unit = row.split()
            if unit != "kB":
                raise ValueError("Unexpected resident memory unit.")
            result[key.rstrip(":")] = int(value)
    return result


def memory(bank, output, route, n, c):
    # Run each route in a fresh process. Only the shared bank and reference input
    # heads are resident at the baseline. Reset Linux's process high-water mark.
    x, parent, target = catalogue_case(bank, "04-201", n, c)
    archive = CategoryArchive(x, parent["class_order"], batch_size=BATCH)
    del x
    archive.rescore(target)
    gc.collect()
    Path("/proc/self/clear_refs").write_text("5\n")
    before = rss()
    payload = 0
    if route == "full":
        held = archive.rescore(target)
    elif route == "legacy":
        cache = archive._cache(parent)
        held = legacy(archive, cache, parent, target)
        payload = cache[0].head.nbytes + cache[0].labels.nbytes + cache[1].nbytes
    else:
        index = archive.build_index(parent)
        held = archive.refresh(index, target, method=route)
        payload = index.nbytes
    after = rss()
    row = {"items": n, "classes": c, "route": route, "resident_before_kib": before["VmRSS"],
           "peak_during_kib": after["VmHWM"], "peak_delta_kib": max(0, after["VmHWM"] - before["VmRSS"]),
           "payload_bytes": payload, "labels": len(held if route == "full" else held.labels)}
    write_artifacts(output, bank, f"memory-{n}-{c}-{route}", [row], {"batch_size": BATCH})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("replay", "timing", "memory"))
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--evidence", type=Path, default=Path(__file__).resolve().parents[1] / "finalization")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run", choices=(1, 2), type=int, default=1)
    parser.add_argument("--route", choices=ROUTES, default="full")
    parser.add_argument("--items", type=int, choices=SIZES, default=570)
    parser.add_argument("--classes", type=int, choices=CLASSES, default=6)
    args = parser.parse_args()
    set_threads()
    torch.set_float32_matmul_precision("highest")
    args.output.mkdir(parents=True, exist_ok=True)
    bank = FrozenBank(args.source, args.evidence)
    if args.action == "replay":
        category_replay(bank, args.output)
    elif args.action == "timing":
        timing(bank, args.output, args.run)
    else:
        memory(bank, args.output, args.route, args.items, args.classes)


if __name__ == "__main__":
    main()
