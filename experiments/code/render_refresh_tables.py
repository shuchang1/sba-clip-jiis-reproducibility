"""Render manuscript values for the indexed-refresh evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROUTE_NAMES = {"full": "Full batch", "legacy": "Old scan", "pair": "Indexed pair",
               "centered": "Indexed centered"}


def fmt(number, digits=1):
    return format(number, f",.{digits}f").replace(",", r"\,")


def cells(values):
    return " & ".join(str(value) for value in values) + r" \\"


def values(stats):
    macros = {}

    def put(name, val):
        macros[name] = str(val)

    def put_summary(name, s, field="median_us", ms=False, digits=1):
        put(name, fmt(s[field] / (1000 if ms else 1), digits))

    replay = stats["replay"]
    put("ReplayCount", fmt(replay["compared_categories"], 0))
    put("NearTie", stats["directed_diagnostic"]["shape_mismatches"])
    center = replay["canonical_low_shot"]["centered"]
    put("CanonCertified", fmt(100 * (1 - center["dirty"])))
    put("CanonChanges", fmt(100 * center["label_changes"]))
    put("CanonRepair", fmt(100 * center["reference_rows"]))
    put("CanonScored", fmt(100 * (center["reference_rows"] + center["sparse_rows"])))
    real = stats["real"]
    put_summary("RealFullWarm", real["warm"]["full"])
    put_summary("RealCenterWarm", real["warm"]["centered"])
    put_summary("RealFullCold", real["evicted"]["full"])
    put_summary("RealCenterCold", real["evicted"]["centered"])
    save = real["warm"]["centered"]["save_us_median_ci"]
    put("RealSave", fmt(save[0]))
    put("RealSaveCI", f"[{fmt(save[1])}, {fmt(save[2])}]")
    real_lines = []
    for route, pretty in ROUTE_NAMES.items():
        row = [pretty]
        for state in ("warm", "evicted"):
            row.extend(fmt(real[state][route][field]) for field in ("median_us", "p95_us"))
        real_lines.append(cells(row))
    put("RealRows", "\n".join(real_lines))
    stages = stats["stages"]["real"]
    columns = ("legacy_bound", "target_bound_inputs", "thresholds", "winner_lookup", "gap_lookup_dirty_rows",
               "descriptor_gather", "sparse_score", "sparse_argmax_guard", "reference_repair", "label_copy_write")
    titles = ("Old bound", "Target checks", "Indexed thresholds", "Winner read", "Gap read and dirty rows",
              "Descriptor gather", "All-class sparse score", "New-gap guard", "Reference repair", "Label copy/write")
    put("PhaseRows", "\n".join(cells([title, *(fmt(stages[r][key]) for r in ("legacy", "pair", "centered"))])
                               for key, title in zip(columns, titles)))
    base = stats["builds"]
    setup_names = (("anchor_scores_gaps", "Anchor scores/gaps"), ("sort_index", "Sort index"),
                   ("build_index", "Build from anchor"), ("invalidated_full", "Stale-index fallback"),
                   ("reordered_full", "Full pass after reorder"), ("rebuild_on_reorder", "Rebuild from anchor"))
    put("SetupRows", "\n".join(cells([title, *(
        fmt(base[f"{n}-{c}/{s}/{name}"]["median_us"] / 1000, 3)
        for (n, c) in ((570, 6), (9120, 24), (36480, 64)) for s in ("warm", "evicted")
    )]) for name, title in setup_names))
    put_summary("RealSetup", base["570-6/evicted/build_index"], ms=True, digits=2)

    synthetic = {(r["items"], r["classes"], r["magnitude"], r["state"]): r["routes"]
                 for r in stats["synthetic"]}
    scale_lines = []
    for n, c in sorted({key[:2] for key in synthetic}):
        values = []
        for magnitude in (.03125, .25, 1., 4.):
            for state in ("warm", "evicted"):
                r = synthetic[n, c, magnitude, state]
                values.append(fmt(r["centered"]["median_us"] / r["full"]["median_us"], 2))
        scale_lines.append(cells([fmt(n, 0), c, *values]))
    put("ScaleRows", "\n".join(scale_lines))

    life = {(r["items"], r["classes"], r["workload"], r["updates"]): r["routes"] for r in stats["sequences"]}
    seq_lines = []
    for n, c in sorted({key[:2] for key in life}):
        for count in (1, 4, 16):
            values = []
            for rate in ("small_steps", "large_steps"):
                r = life[n,c,rate,count]
                for route in ("full", "centered"):
                    values.append(fmt(r[route]["median_us"] / 1000, 2))
            seq_lines.append(cells([fmt(n, 0), c, count, *values]))
    put("ArchiveSequenceRows", "\n".join(seq_lines))

    cond = stats["controlled_margins"]
    cases = {(r["items"], r["classes"], r["target_dirty"], r["per_batch_tie"], r["state"]): r
             for r in cond["workloads"]}
    rows = []
    for fraction in (0., .01, .05, .20, .70):
        values = []
        for tie in (0, 1):
            for state in ("warm", "evicted"):
                case = cases.get((36480, 64, fraction, tie, state))
                values.append("--" if case is None else fmt(
                    case["routes"]["centered"]["median_us"] / case["routes"]["full"]["median_us"], 2))
        rows.append(cells([fmt(100*fraction, 0), *values]))
    put("MarginRows", "\n".join(rows))
    case = cases[36480,64,.05,0,"warm"]
    control = case["routes"]
    tie = cases[36480,64,.05,1,"warm"]["routes"]
    for label, route in (("MarginFull", "full"), ("MarginCenter", "centered")):
        put_summary(label, control[route], ms=True, digits=2)
    put_summary("MarginTieCenter", tie["centered"], ms=True, digits=2)
    save = control["centered"]["save_us_median_ci"]
    put("MarginSaveCI", f"[{fmt(save[1]/1000, 2)}, {fmt(save[2]/1000, 2)}]")
    put("MarginModel", case["modeled_updates"] if case["modeled_updates"] is not None else "--")
    model_lo, model_hi = case["modeled_updates_from_timing_interval"]
    put("MarginModelRange", f"[{model_lo if model_lo is not None else '--'}, {model_hi if model_hi is not None else '--'}]")
    series = {(r["per_batch_tie"], r["updates"]): r["routes"] for r in cond["sequences"]}
    for label, route in (("MarginFourFull", "full"), ("MarginFourCenter", "centered")):
        put_summary(label, series[0,4][route], ms=True, digits=1)
    rows = []
    for count in (1, 4, 16):
        values = [fmt(series[tie, count][r]["median_us"] / 1000, 1)
                  for tie in (0, 1) for r in ("full", "centered")]
        rows.append(cells([count, *values]))
    put("MarginSequenceRows", "\n".join(rows))
    put("MemoryRows", "\n".join(cells([fmt(r["items"], 0), r["classes"], ROUTE_NAMES[r["route"]],
                                       fmt(r["payload_bytes"]/1024, 1), fmt(r["peak_delta_kib"]/1024, 1)])
                               for r in stats["memory"]))
    return macros


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("paper", type=Path)
    args = parser.parse_args()
    macros = values(json.loads(args.evidence.read_text()))
    text = "% Generated by render_refresh_tables.py from checked timing and category receipts.\n"
    text += "".join(r"\newcommand{\Refresh" + name + "}{" + value + "}\n" for name, value in macros.items())
    for folder in (args.paper, args.paper / "online_resource_1"):
        (folder / "refresh-values.tex").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
