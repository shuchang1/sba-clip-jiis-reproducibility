"""Render fixed development and geographic results as LaTeX fragments."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

NAMES = {
    "per_view_sba": "Per-view SBA", "sba": "SBA-CLIP", "residual_consistency": "Residual consistency",
    "linear_probe": "Linear probe", "text_probe": "Text-initialized probe",
    "shared_threshold": "Shared threshold", "two_sided": "Two-sided",
    "shared_denominator": "Shared denominator", "zeroshot": "Zero-shot CLIP", "taskres": "TaskRes",
    "proker_fixed": "ProKeR (fixed)", "proker_grid": "ProKeR (grid)", "clap_native": "CLAP (native)",
    "clap_selected": "CLAP (selected)", "view_shared_scale": "Separate view scales",
    "view_uniform_scale": "Constant view scale", "canonical_update": "Canonical update",
    "all_view_update": "Matched all-view update", "taskres_canonical_update": "TaskRes + canonical step",
    "transform_consistency": "Transform-weighted update", "complete": "Gated correction",
}
CANDIDATE = "canonical_update"
DISPLAY = (CANDIDATE, "taskres", "residual_consistency", "all_view_update", "taskres_canonical_update",
           "transform_consistency", "complete")


def json_read(path):
    return json.loads(path.read_text())


def tex_number(value, precision=3):
    return f"{float(value):.{precision}f}"


def signed(value):
    return f"{float(value):+.3f}"


def tex_interval(bounds):
    return "[" + r",\,".join(map(signed, bounds)) + "]"


def command(name, value):
    return r"\newcommand{\Naip" + name + "}{" + str(value) + "}\n"


def row(values):
    return " & ".join(map(str, values)) + r" \\" + "\n"


def write_results(source, paper):
    result = json_read(source/"naip-result.json")
    dev = json_read(source/"canonical-development-result.json")
    roles = json_read(source/"naip-role-receipt.json")
    contrasts = json_read(source/"naip-contrasts.json")["primary_4_8"]
    comparators = dev["difference_candidate_minus"]
    primary = result["primary"]
    timing = result["timing"]["refresh_vs_own_full_us"][CANDIDATE]
    with (source/"naip-summary.csv").open(newline="") as handle:
        summary = {(r["shot"], r["method"]): r for r in csv.DictReader(handle)}
    site_count = result["test_sites"]
    values = {
        "DevTask": signed(comparators["taskres"]["mean"]),
        "DevTaskCI": tex_interval(comparators["taskres"]["ci95"]),
        "DevParent": signed(comparators["residual_consistency"]["mean"]),
        "DevAll": signed(comparators["all_view_update"]["mean"]),
        "Sites": site_count, "Blocks": result["test_blocks"], "States": result["test_states"],
        "DrawCells": len(result["shots"]) * len(result["seeds"]),
        "TaskSeedCI": tex_interval(primary["seeds"]["ci95"]),
        "TaskStateCI": tex_interval(primary["states_sensitivity"]["ci95_pp"]),
        "TaskWTL": "/".join(map(str, primary["blocks"]["block_wtl"])),
        "TaskDifference": signed(primary["blocks"]["mean_pp"]),
        "TaskBlockCI": tex_interval(primary["blocks"]["ci95_pp"]),
        "ParentDifference": signed(contrasts["residual_consistency"]["blocks"]["mean_pp"]),
        "AllDifference": signed(contrasts["all_view_update"]["blocks"]["mean_pp"]),
        "CacheReuse": tex_number(result["cache"][CANDIDATE]["mean_reused_pct"]["4/8"],1),
        "FullTime": tex_number(timing["apply_us"]["b_median"],1),
        "ApplyTime": tex_number(timing["apply_us"]["a_median"],1),
        "TotalTime": tex_number(timing["bound_and_apply_us"]["a_median"],1),
        "PrepareTime": tex_number(timing["bank_prepare_us"]["a_median"],1),
        "FitDelta": signed(result["timing"]["fit_wall_ms"]["paired_median"]),
    }
    primary_rows = []
    for method in DISPLAY:
        compare = contrasts.get(method)
        entry = summary["4/8", method]
        cache = result["cache"].get(method, {}).get("mean_reused_pct", {}).get("4/8")
        primary_rows.append(row((NAMES[method],tex_number(entry["canonical_top1_pct"]),
            r"\(" + signed(compare["blocks"]["mean_pp"]) + r"\)" if compare else "--",
            r"\(" + tex_interval(compare["blocks"]["ci95_pp"]) + r"\)" if compare else "--",
            tex_number(cache,1) if cache is not None else "--")))
    values["MainRows"] = "\n" + "".join(primary_rows)
    geography = []
    for role in ("support","selection","test"):
        r = roles["roles"][role]
        lo, hi = min(r["classes"].values()), max(r["classes"].values())
        counts = str(lo) if lo == hi else f"{lo}--{hi}"
        geography.append(row((role.capitalize(), r["sites"], r["groups"], r["states"], counts)))
    values["RoleRows"] = "\n" + "".join(geography)
    supplement = paper/"online_resource_1"
    supplement_keys = {"RoleRows", "PrepareTime", "FitDelta"}
    (paper/"naip-values.tex").write_text("".join(
        command(name, value) for name, value in values.items() if name not in supplement_keys))
    old_refresh_times = {"FullTime", "ApplyTime", "TotalTime"}
    (supplement/"naip-values.tex").write_text("".join(
        command(name, value) for name, value in values.items() if name in supplement_keys | old_refresh_times))
    rows = []
    for method in (*DISPLAY, *(m for m in result["methods"] if m not in DISPLAY)):
        entry = summary["4/8", method]
        metrics = ("macro_f1_pct","class_map_pct","crop_correct_pct","worst_eligible_block_top1_pct")
        scores = [tex_number(summary[str(shot),method]["canonical_top1_pct"],2) for shot in (4,8,16)]
        scores.extend(tex_number(entry[key],2) if entry[key] else "--" for key in metrics)
        rows.append(row((NAMES[method], *scores)))
    (supplement/"naip-method-rows.tex").write_text(command("SupplementRows","\n"+"".join(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--paper",type=Path,required=True)
    args = parser.parse_args()
    write_results(args.results,args.paper)
