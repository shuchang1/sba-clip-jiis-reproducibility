"""Validate and summarize the paired indexed-refresh receipts."""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from itertools import product
import math
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from benchmark_indexed_refresh import (CANDIDATE, CLASSES, COLD_REPEATS, MAGNITUDES, ROUTES,
                                       SEQUENCE_REPEATS, SEQUENCES, SIZES, TIMING_SEEDS, WARM_REPEATS)
from benchmark_refresh_margins import CO, FRACTIONS, SEQ, SHAPES, WA
from final_round import SEEDS, csv_rows
from fmow_confirm import SHOTS, pair_key
from fmow_data import digest, json_value, save_json
from naip_confirm import CACHE_METHODS

BOOTSTRAP = 4000


class Measurements:
    def __init__(self, folder, evidence):
        self.folder = folder
        self.evidence = evidence
        self.used = set()

    def read(self, name):
        path = self.folder / f"{name}.csv"
        receipt_path = self.folder / f"{name}-receipt.json"
        receipt = json_value(receipt_path)
        rows = csv_rows(path)
        if digest(path) != receipt["csv_sha256"] or len(rows) != receipt["rows"]:
            raise ValueError(f"The data and receipt disagree for {name}.")
        code = Path(__file__).resolve().parent
        for key, root in (("code_sha256", code), ("evidence_sha256", self.evidence)):
            for file, expected in receipt[key].items():
                if expected != digest(root / file):
                    raise ValueError(f"Changed benchmark input: {file}")
        self.used.update((path, receipt_path))
        return rows, receipt


def quantiles(values, probabilities):
    return [round(float(v), 6) for v in np.percentile(values, probabilities)]


def bootstrap_saving(paired, real, rng):
    if real:
        by_head = defaultdict(list)
        for (_, head, _), value in paired.items():
            by_head[head].append(value)
        values = np.array([np.median(group) for group in by_head.values()])
        centre = float(np.median(values))
        trials = rng.choice(values, size=(BOOTSTRAP, len(values)), replace=True)
        medians = np.median(trials, axis=1)
    else:
        by_run = defaultdict(list)
        for (run, _, _), value in paired.items():
            by_run[run].append(value)
        centre = float(np.median(list(paired.values())))
        trials = [rng.choice(group, size=(BOOTSTRAP, len(group)), replace=True) for group in by_run.values()]
        medians = np.median(np.concatenate(trials, axis=1), axis=1)
    return [round(centre, 6), *quantiles(medians, (2.5, 97.5))]


def paired_stats(groups, *, real, rng, routes=ROUTES):
    if set(groups) != set(routes):
        raise ValueError("Comparison routes are incomplete.")
    full = groups["full"]
    if any(set(group) != set(full) for group in groups.values()):
        raise ValueError("Unpaired timing rows.")
    summary = {}
    for route, group in groups.items():
        rows = list(group.values())
        p50, p95 = quantiles([float(r["wall_us"]) for r in rows], (50, 95))
        paired = {key: float(full[key]["wall_us"]) - float(group[key]["wall_us"]) for key in full}
        summary[route] = {"median_us": p50, "p95_us": p95, "samples": len(rows),
                          "save_us_median_ci": bootstrap_saving(paired, real, rng)}
        summary[route].update({key: round(float(np.mean([int(r[key]) / int(r["items"]) for r in rows])), 8)
                               for key in ("dirty", "sparse_rows", "reference_rows", "label_changes")
                               if key in rows[0]})
        if "payload_bytes" in rows[0]:
            summary[route]["payload_bytes"] = int(rows[0]["payload_bytes"])
    return summary


def single_key(row):
    return ("real", row["state"]) if row["cohort"] == "real" else (
        "synthetic", int(row["items"]), int(row["classes"]), float(row["magnitude"]), row["state"])


def split_by_route(rows, key):
    groups = defaultdict(lambda: defaultdict(dict))
    for run, row in rows:
        dest = groups[key(row)][row["route"]]
        unit = run, row.get("head", "04-201"), int(row["repeat"])
        if unit in dest:
            raise ValueError(f"Duplicate timing cell: {key(row)} {unit}")
        dest[unit] = row
    return groups


def archive_inputs(dest, used):
    with ZipFile(dest, "w", compression=ZIP_DEFLATED, compresslevel=9) as out:
        for path in sorted(used):
            info = ZipInfo(path.name, (2026, 11, 22, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            out.writestr(info, path.read_bytes(), compresslevel=9)


def break_even(build, saving):
    return math.floor(build / saving) + 1 if saving > 0 else None


def margin_summary(measurements, rng):
    timing, lifecycle, receipts = [], [], []
    for run in (1, 2):
        single, clock = measurements.read(f"margin-timing-{run}")
        sequence, _ = measurements.read(f"margin-lifecycle-{run}")
        if (clock["cpu_affinity"] != [18] or clock["torch_threads"] != 1
                or clock["torch_interop_threads"] != 1 or clock["float32_matmul_precision"] != "highest"):
            raise ValueError("A margin timing receipt violates affinity or precision.")
        log = measurements.folder / f"margin-contention-{run}.log"
        if log.read_text().strip():
            raise ValueError(f"Pinned contention detected in margin run {run}.")
        measurements.used.add(log)
        timing.extend((run, row) for row in single)
        lifecycle.extend((run, row) for row in sequence)
        receipts.append(clock)

    def timing_key(r):
        return int(r["items"]), int(r["classes"]), float(r["target_dirty"]), int(r["per_batch_tie"]), r["state"]

    groups = split_by_route(timing, timing_key)
    wanted = {(n, c, f, a, s) for (n, c), f, a, s in
              product(SHAPES, FRACTIONS, (0, 1), ("warm", "evicted")) if f or not a}
    if set(groups) != wanted:
        raise ValueError("Unexpected margin workload coverage.")
    result = {}
    for key, routes in sorted(groups.items()):
        n, c, fraction, tie, state = key
        units = set(product((1, 2), ("04-201",), range(WA if state == "warm" else CO)))
        if any(set(route) != units for route in routes.values()):
            raise ValueError("Unpaired margin workload.")
        for r in routes["centered"].values():
            if (int(r["dirty"]) != round(n * fraction) or int(r["reference_rows"]) != n * tie
                    or int(r["label_changes"]) != int(r["dirty"])):
                raise ValueError("The controlled cases do not have the verified margin premise.")
        latency = paired_stats(routes, real=False, rng=rng, routes=("full", "centered", "setup"))
        result[key] = {"items": n, "classes": c, "target_dirty": fraction, "per_batch_tie": tie,
                       "state": state, "routes": latency}

    for (n,c,f,a,s), row in result.items():
        if s == "warm":
            build = result[n,c,f,a,"evicted"]["routes"]["setup"]["median_us"]
            med, lo, hi = row["routes"]["centered"]["save_us_median_ci"]
            row["modeled_updates"] = break_even(build, med)
            row["modeled_updates_from_timing_interval"] = [break_even(build, hi), break_even(build, lo)]

    series = []
    series_grid = split_by_route(lifecycle, lambda r: (int(r["per_batch_tie"]), int(r["updates"])))
    units = set(product((1, 2), ("04-201",), range(SEQ)))
    if set(series_grid) != set(product((0, 1), (1, 4, 16))):
        raise ValueError("Margin sequence workload is incomplete.")
    for (tie, updates), routes in sorted(series_grid.items()):
        if any(set(group) != units for group in routes.values()):
            raise ValueError("Unpaired margin sequence.")
        series.append({"per_batch_tie": tie, "updates": updates,
                       "routes": paired_stats(routes, real=False, rng=rng, routes=("full", "centered"))})
    return {"workloads": list(result.values()), "sequences": series, "receipts": receipts}


def summarize(measurements):
    rng = np.random.default_rng(2026112248)
    replay, receipt = measurements.read("category-replay")
    pairs = set(product(SHOTS, SEEDS, CACHE_METHODS, ("pair", "centered")))
    observed = {(int(r["shot"]), int(r["seed"]), r["method"], r["bound"]) for r in replay}
    if observed != pairs or len(replay) != len(pairs) or any(
            int(r["sites"]) != 570 or int(r["mismatches"]) for r in replay):
        raise ValueError("Production categories were not fully reproduced.")
    canonical = {}
    for route in ("pair", "centered"):
        rows = [r for r in replay if int(r["shot"]) in (4, 8) and r["method"] == CANDIDATE and r["bound"] == route]
        canonical[route] = {name: sum(int(r[name]) for r in rows) / sum(int(r["sites"]) for r in rows)
                            for name in ("dirty", "sparse_rows", "reference_rows", "label_changes")}
    singles, stages, lifecycle, timing_receipts = [], [], [], []
    heads = {pair_key(s, seed) for s, seed in product((4, 8), TIMING_SEEDS)}
    repeat_counts = {"warm": WARM_REPEATS, "evicted": COLD_REPEATS}
    for run in (1, 2):
        one, clock = measurements.read(f"timing-{run}")
        phase, _ = measurements.read(f"stages-{run}")
        life, _ = measurements.read(f"lifecycle-{run}")
        if (clock["cpu_affinity"] != [18] or clock["torch_threads"] != 1
                or clock["torch_interop_threads"] != 1 or clock["float32_matmul_precision"] != "highest"):
            raise ValueError("A timing receipt violates affinity or precision.")
        monitor = measurements.folder / f"pinned-contention-{run}.log"
        if monitor.read_text().strip():
            raise ValueError(f"Pinned contention detected in run {run}.")
        measurements.used.add(monitor)
        timing_receipts.append(clock)
        singles.extend((run, row) for row in one)
        stages.extend(phase)
        lifecycle.extend((run, row) for row in life)
    groups = split_by_route(singles, single_key)
    expected = {("real", state) for state in repeat_counts}
    expected |= {("synthetic", n, c, scale, state)
                 for n, c, scale, state in product(SIZES, CLASSES, MAGNITUDES, repeat_counts)}
    if set(groups) != expected:
        raise ValueError("Missing or unforeseen timing workload.")
    real, synthetic = {}, []
    for key in sorted(groups):
        real_case = key[0] == "real"
        cases = heads if real_case else {"04-201"}
        required = set(product((1, 2), cases, range(repeat_counts[key[-1]])))
        if any(set(group) != required for group in groups[key].values()):
            raise ValueError(f"Incomplete repetition grid for {key}.")
        summary = paired_stats(groups[key], real=real_case, rng=rng)
        if real_case:
            real[key[-1]] = summary
        else:
            synthetic.append(dict(zip(("items", "classes", "magnitude", "state"), key[1:]), routes=summary))

    stage_summary = {}
    for name, select in (
        ("real", lambda r: r["cohort"] == "real"),
        ("large_small_change", lambda r: r["cohort"] == "synthetic" and r["items"] == "36480"
         and r["classes"] == "64" and float(r["magnitude"]) == 0.03125),
    ):
        stage_summary[name] = {}
        for route in ROUTES:
            rows = [r for r in stages if r["route"] == route and select(r)]
            columns = set(rows[0]) - {"cohort", "head", "items", "classes", "magnitude", "route"}
            stage_summary[name][route] = {key: quantiles([float(r[key]) for r in rows], (50,))[0]
                                          for key in sorted(columns)}

    def lifecycle_key(r):
        return int(r["items"]), int(r["classes"]), r["workload"], int(r["updates"]), r["state"]

    builds = {}
    sequences = []
    grid = split_by_route(lifecycle, lifecycle_key)
    unit_keys = set(product((1, 2), ("04-201",), range(SEQUENCE_REPEATS)))
    for key in sorted(grid):
        n, c, workload, updates, state = key
        if any(set(group) != unit_keys for group in grid[key].values()):
            raise ValueError(f"Incomplete lifecycle repetition grid for {key}.")
        if updates == 0:
            if set(grid[key]) != {"setup"}:
                raise ValueError("Invalid index build case.")
            med, p95 = quantiles([float(r["wall_us"]) for r in grid[key]["setup"].values()], (50, 95))
            builds[f"{n}-{c}/{state}/{workload}"] = {"median_us": med, "p95_us": p95}
        else:
            sequences.append({"items": n, "classes": c, "workload": workload, "updates": updates,
                              "state": state, "routes": paired_stats(grid[key], real=False, rng=rng)})
    if len(sequences) != 18 or len(builds) != 36:
        raise ValueError("Lifecycle coverage is incomplete.")

    memory = []
    for n, c in (SEQUENCES[0], SEQUENCES[-1]):
        for route in ROUTES:
            rows, _ = measurements.read(f"memory-{n}-{c}-{route}")
            if len(rows) != 1 or int(rows[0]["labels"]) != n:
                raise ValueError("Memory receipt did not materialize the whole label vector.")
            row = rows[0]
            memory.append({k: (v if k == "route" else int(v)) for k, v in row.items()})

    amortization = []
    scenarios = [("real", 570, 6, 1., real["warm"])]
    scenarios.extend(("synthetic", row["items"], row["classes"], row["magnitude"], row["routes"])
                     for row in synthetic if row["state"] == "warm" and (row["items"], row["classes"]) in SEQUENCES)
    for cohort, n, c, factor, summary in scenarios:
        for route, setup in (("legacy", "anchor_scores_gaps"), ("pair", "build_index"), ("centered", "build_index")):
            construction = builds[f"{n}-{c}/evicted/{setup}"]["median_us"]
            median, lo, hi = summary[route]["save_us_median_ci"]
            amortization.append({"cohort": cohort, "items": n, "classes": c, "magnitude": factor, "route": route,
                                 "build_us": construction, "modeled_updates": break_even(construction, median),
                                 "from_timing_interval": [break_even(construction, hi), break_even(construction, lo)]})
    margin = margin_summary(measurements, rng)
    for report in ("margin-kernel-observations.log", "timing-monitor-review.txt"):
        measurements.used.add(measurements.folder / report)
    diagnostic = measurements.folder / "directed-diagnostic.log"
    lines = diagnostic.read_text().splitlines()
    shape_mismatches = re.search(r"shape-induced mismatches (\d+)", lines[-1])
    if shape_mismatches is None or int(shape_mismatches[1]) < 1:
        raise ValueError("The directed shape diagnostic is missing.")
    pilot_stage_us = ast.literal_eval(lines[1])
    measurements.used.add(diagnostic)
    for name in ("pre-timing-inputs.sha256", "pre-margin-inputs.sha256"):
        checks = measurements.folder / name
        for line in checks.read_text().splitlines():
            sha, relative = line.split(maxsplit=1)
            if sha != digest(measurements.evidence.parent / relative):
                raise ValueError(f"Modified frozen input {relative}.")
        measurements.used.add(checks)
    return {"replay": {"rows": len(replay), "compared_categories": sum(int(r["sites"]) for r in replay),
                       "mismatches": 0, "canonical_low_shot": canonical, "source": receipt["evidence_sha256"]},
            "real": real, "stages": stage_summary, "synthetic": synthetic, "builds": builds,
            "sequences": sequences, "memory": memory, "amortization": amortization,
            "timing_receipts": timing_receipts, "controlled_margins": margin,
            "directed_diagnostic": {"shape_mismatches": int(shape_mismatches[1]), "pilot_stage_us": pilot_stage_us}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--evidence", type=Path, default=Path(__file__).resolve().parents[1] / "finalization")
    args = parser.parse_args()
    data = Measurements(args.measurements, args.evidence)
    summary = summarize(data)
    if args.raw:
        archive_inputs(args.raw, data.used)
        summary["measurements_zip_sha256"] = digest(args.raw)
    save_json(args.output, summary)


if __name__ == "__main__":
    main()
