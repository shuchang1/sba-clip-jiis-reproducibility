"""Controlled CPU comparison that varies new-score ambiguity at fixed dirty rates."""

from __future__ import annotations

import argparse
from functools import partial
import gc
from itertools import product
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from benchmark_indexed_refresh import (BATCH, CPU, EVICT_MIB, SIBLING, FrozenBank, cpu_clock,
                                       measured, write_artifacts)
from final_round import set_threads, stamp
from fmow_data import digest
from indexed_refresh import CategoryArchive

SHAPES = ((570, 6), (9120, 24), (36480, 64))
FRACTIONS = (0., .01, .05, .20, .70)
WA = 12
CO = 6
SEQ = 7
STUDY = "REFRESH_MARGIN_PROTOCOL.md"


def controlled(bank, n, c, fraction, with_ties):
    x = torch.zeros(n, bank.x.shape[1], dtype=torch.float32)
    residual = bank.x[:, c + 1:].repeat((n // len(bank.x), 1))
    x[:, c + 1:] = .375 * F.normalize(residual, dim=1)
    x[:, c] = .5
    ids = torch.arange(n)
    winner = ids % c
    x[ids, winner] = .75
    x[ids, (winner + 1) % c] = .125
    count = round(n * fraction)
    if count:
        probes = torch.arange(0, n, BATCH)
        allowed = ids[ids % BATCH != 0]
        rng = torch.Generator().manual_seed(30371 + n)
        selected = torch.cat((probes, allowed[torch.randperm(len(allowed), generator=rng)][:count-len(probes)]))
        x[selected, winner[selected]] = 0.
        x[selected, (winner[selected] + 1) % c] = 0.
        winners = 2 * (selected % (c // 2)) + 1
        x[selected, winners] = .5625
        x[selected, winners - 1] = .53125
        if with_ties:
            x[probes, 2 * (probes % (c // 2))] = .5
    classes = tuple(range(c))
    parent = {"kind": "linear", "scale": 64., "weight": torch.eye(x.shape[1], c), "class_order": classes}
    changed = parent["weight"].clone()
    changed[c, ::2] = .125
    return CategoryArchive(x, classes, batch_size=BATCH), parent, {**parent, "weight": changed}


def conditions(bank, rng, evict):
    for (n, c), ratio, ties in product(SHAPES, FRACTIONS, (False, True)):
        if ratio == 0 and ties:
            continue
        archive, parent, target = controlled(bank, n, c, ratio, ties)
        index = archive.build_index(parent)
        full = archive.rescore(target)
        old = archive.rescore(parent)
        replay = archive.refresh(index, target)
        repairs = n if ties else 0
        if (not torch.equal(replay.labels, full) or replay.dirty != round(ratio * n)
                or replay.reference_rows != repairs):
            raise ValueError("Constructed margin or reference premise differs from the protocol.")
        changes = int((old != full).sum())
        call = {"full": partial(archive.rescore, target),
                "centered": partial(archive.refresh, index, target),
                "setup": partial(archive.build_index, parent)}
        for state, count in (("warm", WA), ("evicted", CO)):
            for repeat in range(count):
                for order, route in enumerate(rng.permutation(tuple(call))):
                    elapsed, result = measured(call[route], evict if state == "evicted" else None)
                    if route == "setup":
                        if result.anchor_version != index.anchor_version:
                            raise ValueError("Rebuilt anchor differs.")
                    elif not torch.equal(full, result if route == "full" else result.labels):
                        raise ValueError("A measured refresh differs from full scoring.")
                    yield {"items": n, "classes": c, "target_dirty": ratio, "per_batch_tie": int(ties),
                           "dirty": replay.dirty, "reference_rows": repairs, "label_changes": changes,
                           "state": state, "repeat": repeat, "route": route, "order": order,
                           "wall_us": round(elapsed, 3)}
        print(f"Controlled margins: {n} x {c}, dirty={ratio:g}, per-batch tie={int(ties)}.", flush=True)


def lifecycle(bank, rng, evict):
    n, c = SHAPES[-1]
    for ties, updates in product((False, True), (1, 4, 16)):
        archive, parent, target = controlled(bank, n, c, .05, ties)
        delta = target["weight"] - parent["weight"]
        heads = [{**target, "weight": parent["weight"] + (1 + j / 512) * delta} for j in range(updates)]
        final = archive.rescore(heads[-1])

        def sequence(route):
            if route == "full":
                for head in heads:
                    out = archive.rescore(head)
            else:
                index = archive.build_index(parent)
                for head in heads:
                    out = archive.refresh(index, head).labels
            return out

        for repeat in range(SEQ):
            for order, route in enumerate(rng.permutation(("full", "centered"))):
                ms, labels = measured(partial(sequence, route), evict)
                if not torch.equal(labels, final):
                    raise ValueError("Sequence labels and the full oracle differ.")
                yield {"items": n, "classes": c, "target_dirty": .05, "per_batch_tie": int(ties),
                       "updates": updates, "repeat": repeat, "route": route, "order": order,
                       "wall_us": round(ms, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    if os.sched_getaffinity(0) != {CPU}:
        raise ValueError("Use the pinned physical core.")
    set_threads()
    torch.set_float32_matmul_precision("highest")
    bank = FrozenBank(args.source, Path(__file__).resolve().parents[1] / "finalization")
    eviction = np.zeros(EVICT_MIB * 1024 ** 2, dtype=np.uint8)
    eviction[::64] = 1
    rng = np.random.default_rng(40361 + args.run)
    started = stamp()
    tick = time.perf_counter()
    before = {i: cpu_clock(i) for i in (CPU, SIBLING)}
    gc.collect()
    gc.disable()
    try:
        trials = list(conditions(bank, rng, eviction))
        life = list(lifecycle(bank, rng, eviction))
    finally:
        gc.enable()
    extra = {"run": args.run, "started_utc": started, "elapsed_s": time.perf_counter() - tick,
             "batch_size": BATCH, "eviction_mib": EVICT_MIB,
             "cpu_clock_start": before, "cpu_clock_end": {i: cpu_clock(i) for i in (CPU, SIBLING)}}
    provenance = bank.receipt()
    provenance["code_sha256"][Path(__file__).name] = digest(Path(__file__))
    provenance["evidence_sha256"][STUDY] = digest(bank.evidence / STUDY)
    for name, rows in (("margin-timing", trials), ("margin-lifecycle", life)):
        write_artifacts(args.output, bank, f"{name}-{args.run}", rows, {**provenance, **extra})
    print(f"Margin run {args.run}: {len(trials)} paired trials and {len(life)} lifecycle measurements.", flush=True)


if __name__ == "__main__":
    main()
