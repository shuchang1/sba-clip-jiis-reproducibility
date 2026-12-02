"""Regenerate final audit statistics and LaTeX rows from checked observations."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
FINAL = DATA / "final"
SEEDS = list(range(201, 231))
T_30 = 2.045229642132703
BOOT_SEED = 20261121
N_BOOT = 4000


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired_by_seed(values):
    assert len(values) == 30
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    radius = T_30 * sd / np.sqrt(len(values))
    return {
        "mean_pp": mean, "seed_sd_pp": sd,
        "seed95_low_pp": mean - radius, "seed95_high_pp": mean + radius,
        "wins": int((values > 1e-9).sum()), "ties": int((np.abs(values) <= 1e-9).sum()),
        "losses": int((values < -1e-9).sum()),
    }


def image_intervals(differences, labels):
    """Reproduce the historical intervals conditional on fitted head pairs."""
    effects = np.stack([d.mean(axis=0) * 100 for d in differences], axis=1)
    rng = np.random.default_rng(BOOT_SEED)
    samples = np.zeros((N_BOOT, effects.shape[1]))
    for label in np.unique(labels):
        matrix = effects[labels == label]
        size = len(matrix)
        weights = rng.multinomial(size, np.full(size, 1.0 / size), size=N_BOOT)
        samples += weights @ matrix
    return np.percentile(samples / len(labels), (2.5, 97.5), axis=0).T


def archived_results():
    comparisons, absolute = [], []
    primary = defaultdict(list)
    with ZipFile(FINAL / "audited-prediction-correctness.zip") as archive:
        for name in sorted(archive.namelist()):
            origin, scope, *parts = Path(name).stem.split("-")
            if origin == "refit":
                dataset, encoder, shots = parts
            else:
                encoder, shots = parts
                dataset = "eurosat" if scope == "euro_novel" else "whu_rs19"
            with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as z:
                methods, labels = z["methods"].tolist(), z["labels"]
                assert z["seeds"].tolist() == SEEDS
                truth = np.unpackbits(z["correct"], axis=-1, count=len(labels)).astype(np.int8)
            n = {"origin": origin, "scope": scope, "dataset": dataset, "encoder": encoder, "shot": int(shots),
                 "n_seeds": 30, "n_images": len(labels)}
            assert truth.shape == (len(methods), 30, len(labels))
            scores = dict(zip(methods, truth, strict=True))
            for method, observation in scores.items():
                by_seed = 100 * observation.mean(axis=1)
                absolute.append({**n, "method": method, "top1_mean_pct": float(by_seed.mean()),
                                 "top1_seed_sd_pct": float(by_seed.std(ddof=1))})
            if origin == "refit":
                pairs = [(m, "residual_consistency") for m in ("sba", "sba_v2")]
            else:
                pairs = [("candidate", b) for b in methods if b != "candidate"]
                pairs.append(("legacy_sba", "legacy_residual"))
            differences = [scores[a] - scores[b] for a, b in pairs]
            intervals = image_intervals(differences, labels)
            for (a, b), delta, (lo, hi) in zip(pairs, differences, intervals, strict=True):
                comparisons.append({**n, "candidate": a, "reference": b,
                                    **paired_by_seed(delta.mean(axis=1) * 100),
                                    "image95_low_pp": float(lo), "image95_high_pp": float(hi)})
            if scope == "euro_novel":
                key = "low_shot" if int(shots) < 16 else "16_shot"
                primary[key].append((scores["candidate"] - scores["strongest"], labels))
    effects = {}
    for key, group in primary.items():
        delta = np.stack([d for d, _ in group]).mean(axis=0)
        labels = group[0][1]
        assert all(np.array_equal(y, labels) for _, y in group)
        lo, hi = image_intervals([delta], labels)[0]
        effects[key] = {**paired_by_seed(delta.mean(axis=1) * 100),
                        "image95_low_pp": float(lo), "image95_high_pp": float(hi), "images": len(labels)}
    return comparisons, absolute, effects


def development_results():
    grouped = defaultdict(dict)
    with ZipFile(FINAL / "development-per-seed.zip") as archive:
        with archive.open("development-per-seed.csv") as stream:
            by_seed = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8", newline="")))
    for row in by_seed:
        key = row["dataset"], row["encoder"], int(row["shot"]), row["method"]
        seed = int(row["seed"])
        assert seed not in grouped[key] and np.isfinite(float(row["validation_nll"]))
        assert float(row["validation_top1_pct"]) == 100 * int(row["validation_correct"]) / int(row["validation_images"])
        grouped[key][seed] = row
    absolute, comparisons, ordered = [], [], {}
    for key, group in grouped.items():
        assert sorted(group) == SEEDS
        ds, enc, shots, method = key
        ordered[key] = np.array([float(group[s]["validation_top1_pct"]) for s in SEEDS])
        masked = [float(r["support_fraction_masked"]) for r in group.values() if r["support_fraction_masked"]]
        absolute.append({"dataset": ds, "encoder": enc, "shot": shots, "method": method,
                         "validation_top1_mean": float(ordered[key].mean()),
                         "masked_support_percent": float(np.mean(masked)) * 100 if masked else "",
                         "selection_checks": group[201]["selection_checks"],
                         "optimizer_updates": group[201]["optimizer_updates"]})
    for (ds, enc, shots, method), validation in ordered.items():
        if method != "per_view_sba":
            value = ordered[ds, enc, shots, "per_view_sba"]
            comparisons.append({"dataset": ds, "encoder": enc, "shot": shots, "reference": method,
                                **paired_by_seed(value - validation)})
    primary = {}
    for method in ("sba", "residual_consistency"):
        difference = np.stack([ordered[ds, "b32", shot, "per_view_sba"] - ordered[ds, "b32", shot, method]
                               for ds in ("eurosat", "ucmerced") for shot in (4, 8)]).mean(axis=0)
        primary[method] = paired_by_seed(difference)
    passed = primary["sba"]["mean_pp"] >= 0.25 and primary["residual_consistency"]["mean_pp"] >= -0.50
    assert len(by_seed) == 2940
    return absolute, comparisons, {"paired_primary": primary, "eligible_for_nomination": passed,
                                  "fitted_cells": len(by_seed),
                                  "cpu_process_seconds": sum(float(r["cpu_process_seconds"]) for r in by_seed)}


def tex_outputs(output, contrasts, absolute, effects, dev, primary):
    def lookup(origin, scope, encoder, shot, candidate, reference, dataset=None):
        return next(x for x in contrasts if
                    (x["origin"], x["scope"], x["encoder"], x["shot"], x["candidate"], x["reference"])
                    == (origin, scope, encoder, shot, candidate, reference)
                    and (dataset is None or x["dataset"] == dataset))

    def interval(result, scope):
        return f"[{result[scope+'95_low_pp']:+.3f},{result[scope+'95_high_pp']:+.3f}]"

    def command(name, body):
        return "\\newcommand{\\" + name + "}{" + body + "}"

    def tex_row(*cells):
        return " & ".join(map(str, cells)) + r" \\"

    def math(value):
        return "$" + value + "$"

    def delta(result):
        return math(f"{result['mean_pp']:+.3f}")

    def wtl(result):
        return f"{result['wins']}/{result['ties']}/{result['losses']}"

    fresh = [lookup("refit", "fresh", "b32", shots, "sba", "residual_consistency") for shots in (4, 8, 16)]
    historical = read_csv(FINAL / "historical-30-aggregate.csv")
    original_rows, refit_rows = [], []
    for dataset, title in (("eurosat", "EuroSAT"), ("ucmerced", "UC Merced")):
        for shot in (4, 8, 16):
            old = next(r for r in historical if (r["dataset"], r["encoder"], int(r["shot"]), r["reference"])
                       == (dataset, "b32", shot, "residual_consistency"))
            new = lookup("refit", "fixed", "b32", shot, "sba", "residual_consistency", dataset)
            original_rows.append(tex_row(title, shot, math(f"{float(old['mean_pp']):+.3f}"),
                                         math(f"[{float(old['ci_low_pp']):+.3f},{float(old['ci_high_pp']):+.3f}]"),
                                         delta(new)))
            refit_rows.append(tex_row(title, "B/32", shot, delta(new), math(interval(new, "seed")), wtl(new)))
    b16 = lookup("refit", "fixed", "b16", 16, "sba", "residual_consistency", "ucmerced")
    refit_rows.append(tex_row("UC Merced", "B/16", 16, delta(b16), math(interval(b16, "seed")), wtl(b16)))
    fresh_rows = [tex_row(r["shot"], delta(r), math(interval(r, "image")), math(interval(r, "seed")), wtl(r))
                  for r in fresh]
    locked_rows = []
    for scope, title in (("euro_novel", "EuroSAT"), ("whu_novel", "WHU-RS19")):
        for encoder in ("b32", "b16"):
            for shot in (4, 8, 16):
                r = lookup("locked", scope, encoder, shot, "candidate", "strongest")
                locked_rows.append(tex_row(title, f"B/{encoder[1:]}", shot, delta(r),
                                           math(interval(r, "image")), math(interval(r, "seed")), wtl(r)))
    strong_rows = []
    auditable_methods = (
        ("candidate", "Descent-guarded SBA"), ("strongest", "Strongest selected control"),
        ("legacy_sba", "Original SBA"), ("legacy_residual", "Residual consistency"),
        ("tuned_text_probe", "Text-initialized probe"), ("tuned_linear_probe", "Linear probe"),
        ("tuned_taskres", "Cached TaskRes"), ("tuned_clap", "Cached CLAP"),
        ("tuned_proker", "Cached ProKeR"), ("tuned_zeroshot", "Zero-shot CLIP"),
    )
    for method, name in auditable_methods:
        values = [next(r["top1_mean_pct"] for r in absolute if r["scope"] == "euro_novel"
                       and (r["encoder"], r["shot"], r["method"]) == (encoder, shot, method))
                  for encoder in ("b32", "b16") for shot in (4, 8, 16)]
        strong_rows.append(tex_row(name, *(f"{value:.2f}" for value in values)))
    dev_rows = []
    for row in dev:
        if row["method"] != "per_view_sba":
            continue
        key = row["dataset"], row["encoder"], row["shot"]
        def match(method):
            return next(x for x in dev if (x["dataset"], x["encoder"], x["shot"], x["method"]) == key + (method,))
        title = "EuroSAT" if row["dataset"] == "eurosat" else "UC Merced"
        sba, res = match("sba"), match("residual_consistency")
        dev_rows.append(tex_row(title, f"B/{row['encoder'][1:]}", row["shot"],
                                f"{row['validation_top1_mean']:.3f}", f"{sba['validation_top1_mean']:.3f}",
                                f"{res['validation_top1_mean']:.3f}",
                                f"{sba['masked_support_percent']:.2f}", f"{row['masked_support_percent']:.2f}"))
    macros = []
    for name, result in zip(("Four", "Eight", "Sixteen"), fresh, strict=True):
        macros += [command(f"AuditFresh{name}", f"{result['mean_pp']:+.3f}"),
                   command(f"AuditFresh{name}Image", interval(result, "image")),
                   command(f"AuditFresh{name}Seed", interval(result, "seed"))]
    for name, result in (("GuardLow", effects["low_shot"]), ("GuardSixteen", effects["16_shot"])):
        macros += [command("Audit" + name, f"{result['mean_pp']:+.3f}"),
                   command("Audit" + name + "Image", interval(result, "image")),
                   command("Audit" + name + "Seed", interval(result, "seed"))]
    macros += [command("AuditGuardLowMagnitude", f"{abs(effects['low_shot']['mean_pp']):.3f}"),
               command("AuditDevSba", f"{primary['paired_primary']['sba']['mean_pp']:+.3f}"),
               command("AuditDevRes", f"{primary['paired_primary']['residual_consistency']['mean_pp']:+.3f}")]
    (output / "audit-values.tex").write_text("\n".join(macros) + "\n")
    all_rows = {"AuditArchiveRows": original_rows, "AuditRefitRows": refit_rows,
                "AuditFreshRows": fresh_rows, "AuditLockedRows": locked_rows, "AuditStrongRows": strong_rows,
                "AuditDevRows": dev_rows}
    (output / "audit-rows.tex").write_text("\n\n".join(command(name, "%\n" + "\n".join(rows))
                                                     for name, rows in all_rows.items()) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    contrasts, absolute, effects = archived_results()
    dev, dev_pairs, primary = development_results()
    for old in read_csv(DATA / "eurosat-full-seed-confirmation.csv"):
        regenerated = next(x for x in contrasts if (x["origin"], x["scope"], x["shot"], x["candidate"])
                           == ("refit", "fresh", int(old["shot"]), "sba"))
        for original, audit in (("mean_pp", "mean_pp"), ("image95_low_pp", "image95_low_pp"),
                                ("image95_high_pp", "image95_high_pp"), ("seed_t95_low_pp", "seed95_low_pp"),
                                ("seed_t95_high_pp", "seed95_high_pp")):
            assert np.isclose(regenerated[audit], float(old[original]), atol=1e-9), (original, regenerated)
    for name, rows in (("audited-paired.csv", contrasts), ("audited-methods.csv", absolute),
                       ("development-summary.csv", dev), ("development-paired.csv", dev_pairs)):
        write_csv(args.output / name, rows)
    receipt = {"archive_locked_guarded_vs_strongest": effects, "development_screen": primary}
    (args.output / "audit-summary.json").write_text(json.dumps(receipt, indent=2) + "\n")
    tex_outputs(args.output, contrasts, absolute, effects, dev, primary)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
