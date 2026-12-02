"""Render numerical manuscript fragments from the sealed paired tables."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from final_round import write_csv

DISPLAY = {
    "per_view_sba": "Per-view SBA", "sba": "SBA-CLIP",
    "residual_consistency": "Residual consistency", "linear_probe": "Linear probe",
    "text_probe": "Text-initialized probe", "shared_threshold": "Shared threshold",
    "two_sided": "Two-sided penalty", "shared_denominator": "Shared denominator",
    "zeroshot": "Zero-shot", "taskres": "TaskRes", "proker_fixed": "ProKeR fixed",
    "proker_grid": "ProKeR grid", "clap_native": "CLAP native", "clap_selected": "CLAP selected",
    "view_shared_scale": "Per-transform shared scale", "view_uniform_scale": "Constant scale",
    "ungated_canonical": "Canonical correction", "trust_gate": "Class gate",
    "class_shrinkage": "Class gate and shrinkage", "transform_consistency": "Transform-weighted correction",
    "complete": "Complete support correction",
}


def signed(value, digits=3):
    offset = 0.5 * 10 ** -digits
    return f"{0.0 if abs(value) < offset else value:+.{digits}f}"


def interval(values):
    return "[" + ", ".join(signed(n) for n in values) + "]"


def load_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def table(row):
    return " & ".join(row) + r" \\" + "\n"


def support_coverage(path):
    cells = [r for r in load_csv(path) if r["method"] == "complete" and int(r["shot"]) in (4, 8)]
    cells.sort(key=lambda r: (-float(r["mean_gate"]), r["dataset"], int(r["shot"]), int(r["seed"])))
    gains = [100 * int(r["method_only_correct"]) / int(r["eval_size"]) / len(cells) for r in cells]
    losses = [100 * int(r["parent_only_correct"]) / int(r["eval_size"]) / len(cells) for r in cells]
    return [{"corrected_draws_pct": 100 * i / len(cells), "gained_accuracy_pp": float(gain),
             "lost_accuracy_pp": float(loss), "net_accuracy_pp": float(gain-loss)}
            for i, (gain, loss) in enumerate(zip(np.r_[0, np.cumsum(gains)], np.r_[0, np.cumsum(losses)], strict=True))]


def figure(paired, dev, paper):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42, "svg.hashsalt": "sba-flair-20261122"})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.25, 2.75), layout="constrained")
    ax.axvline(0, lw=0.9, color="#64748b", linestyle="--")
    for y, name in enumerate(("16", "8", "4", "4/8")):
        row = paired[name]["site_bootstrap"]
        x = row["mean_pp"]
        lo, hi = row["ci95_pp"]
        ax.plot([lo, hi], [y, y], color="#1e3a5f", lw=1.6)
        ax.plot(x, y, marker="D" if name == "4/8" else "o", ms=5.1, color="#1e3a5f")
    ax.set_yticks([0, 1, 2, 3], ["16 shots", "8 shots", "4 shots", "4/8-shot mean"])
    ax.set_xlabel("Top-1 difference (pp)")
    ax.set_title("(a) Held-out airborne scenes", loc="left", fontsize=10)
    x = [r["corrected_draws_pct"] for r in dev]
    for index, (key, name, color, line) in enumerate((
            ("gained_accuracy_pp", "Corrected errors", "#087f5b", ":"),
            ("lost_accuracy_pp", "New errors", "#a53f32", "--"),
            ("net_accuracy_pp", "Net change", "#1e3a5f", "-"))):
        sign = -1 if index == 1 else 1
        bx.plot(x, [sign*r[key] for r in dev], label=name, color=color, linestyle=line, lw=1.6)
    bx.axhline(0, lw=0.9, color="#64748b")
    bx.set_xlabel("Corrected draws (%)")
    bx.set_ylabel("Accuracy change (pp)")
    bx.set_title("(b) Support-gate diagnostic", loc="left", fontsize=10)
    fig.legend(*bx.get_legend_handles_labels(), loc="outside lower center",
               ncol=3, fontsize=8.5, frameon=False)
    fig.savefig(paper / "Fig4.pdf", metadata={"CreationDate": None})
    svg = paper / "Fig4.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


def render(args):
    data = json.loads((args.report/"flair-result.json").read_text())
    historic = json.loads(args.fmow.read_text())["primary_low_shot_top1"]["country_bootstrap"]["mean"]
    grouped = data["paired_top1"]
    primary = grouped["4/8"]
    effect = primary["site_bootstrap"]
    timings = data["timing"]
    text = {"FMoWAbsDelta": f"{abs(historic):.3f}",
            "FlairSites": data["test_sites"], "FlairBlocks": data["test_blocks"],
            "FlairCompleted": f'{data["complete_cells"]:,}',
            "FlairPrimary": signed(effect["mean_pp"]), "FlairPrimaryCI": interval(effect["ci95_pp"]),
            "FlairPrimarySeedCI": interval(primary["seed_interval"]["ci95"]),
            "FlairSeedWTL": "/".join(map(str, primary["seed_interval"]["wtl"])),
            "FlairBlockWTL": "/".join(map(str, effect["block_wtl"])),
            "FlairLeaveLow": signed(effect["leave_one_block_out_pp"][0]),
            "FlairLeaveHigh": signed(effect["leave_one_block_out_pp"][1]),
            "FlairCropKeep": data["crop_preserves_site_count"],
            "FlairFitDiff": signed(timings["fit_ms"]["paired_median"]),
            "FlairInferDiff": signed(timings["batch_us"]["paired_median"])}
    rows = load_csv(args.report/"flair-summary.csv")
    by_key = {(r["shot"], r["method"]): r for r in rows}
    method, parent = data["nominee"], data["comparator"]
    main_rows = []
    for shot in ("4", "8", "16"):
        row = grouped[shot]
        diff = row["site_bootstrap"]
        main_rows.append(table([shot, f'{row["nominee_top1_pct"]:.2f}', f'{row["comparator_top1_pct"]:.2f}',
                                      rf'\({signed(diff["mean_pp"])}\)', rf'\({interval(diff["ci95_pp"])}\)',
                                      f'{float(by_key[shot,method]["macro_f1_pct"]):.2f}',
                                      f'{float(by_key[shot,parent]["macro_f1_pct"]):.2f}']))
    values = "".join(f"\\newcommand{{\\{key}}}{{{value}}}\n" for key, value in text.items())
    values += "\\newcommand{\\FlairMainRows}{%\n" + "".join(main_rows) + "}\n"
    supplement = args.paper/"online_resource_1"
    for destination in (args.paper, supplement):
        (destination/"flair-values.tex").write_text(values)
    comprehensive = []
    for name in DISPLAY:
        parts = [f"{float(by_key[s,name][field]):.2f}" for s in ("4", "8", "16")
                 for field in ("correct", "macro_f1_pct", "class_map_pct")]
        comprehensive.append(table([DISPLAY[name], *parts]))
    (supplement/"flair-method-rows.tex").write_text(
        "\\newcommand{\\FlairMethodRows}{%\n" + "".join(comprehensive) + "}\n")
    dev = support_coverage(args.development)
    write_csv(args.report/"reliability-risk-coverage.csv", dev)
    figure(grouped, dev, args.paper)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("report", "development", "paper", "fmow"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    render(parser.parse_args())
