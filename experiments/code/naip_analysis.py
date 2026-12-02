"""Analyze the sealed NAIP scores and paired CPU measurements without refitting."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import itertools
from pathlib import Path

import numpy as np

from final_round import SEEDS, csv_rows, write_csv
from flair_analysis import pooled_effect
from fmow_analysis import score_metrics, top_count_interval
from fmow_confirm import SHOTS, TIMING_SEEDS, pair_key
from fmow_data import digest, json_value, save_json
from naip_confirm import (
    CACHE_METHODS, CANDIDATE, CONTINUATION, GEO_REPS, GEO_SEED, METHODS, PRIMARY_CONTROL,
    TASKRES_UPDATE, TIMING_ROUNDS,
)
from reliability_adaptation import PARENT
from run_cached import load

PERCENT_FIELDS = ("macro_f1_pct", "class_map_pct")
COUNT_FIELDS = ("correct", "reflect_correct", "crop_correct", "reflect_changes", "crop_changes")
WORST_BLOCK_MIN_SITES = 8


def sampling_weights(n, rng):
    return rng.multinomial(n, np.full(n, 1/n), size=GEO_REPS)


def summarize_panel(matrix, n, methods, shots, sizes, state_sizes, weights, state_weights):
    selected = methods[CANDIDATE]
    refs = {}
    for name, c in methods.items():
        if name == CANDIDATE:
            continue
        region = matrix["correct"][shots, :, selected, :] - matrix["correct"][shots, :, c, :]
        state = matrix["state"][shots, :, selected, :] - matrix["state"][shots, :, c, :]
        if not np.array_equal(region.sum(axis=2), state.sum(axis=2)):
            raise ValueError("State aggregation changed the paired comparison.")
        metric = {}
        for field in (*PERCENT_FIELDS, *COUNT_FIELDS[1:]):
            block = matrix[field][shots, :, selected] - matrix[field][shots, :, c]
            scale = 1 if field in PERCENT_FIELDS else 100/n
            metric[field] = float(block.mean()*scale)
        refs[name] = {"blocks": pooled_effect(region, sizes, weights),
                      "states_sensitivity": pooled_effect(state, state_sizes, state_weights),
                      "seeds": top_count_interval(region.sum(axis=(0,2)), n*region.shape[0]),
                      "secondary_paired_deltas": metric}
    return refs


def summarize_times(run):
    timing_path = run / "naip-timing-receipt.json"
    receipt = json_value(timing_path)
    refresh_path = run/"naip-refresh-timing.csv"
    fit_path = run/"naip-fit-timing.csv"
    if (receipt["confirmation_sha256"] != digest(run/"naip-confirmation-lock.json")
            or receipt["score_complete_sha256"] != digest(run/"naip-score-complete.json")
            or receipt["refresh_sha256"] != digest(refresh_path) or receipt["fit_sha256"] != digest(fit_path)):
        raise ValueError("CPU times are not linked to the scored source.")
    keys = set(itertools.product(range(TIMING_ROUNDS), SHOTS, TIMING_SEEDS))

    def grouped(path, methods):
        all_rows = csv_rows(path)
        rows = {}
        for record in all_rows:
            key = tuple(map(int, (record[x] for x in ("repeat", "shot", "seed"))))
            rows.setdefault(key, {})[record["method"]] = record
        if (set(rows) != keys or len(all_rows) != len(rows)*len(methods)
                or any(set(item) != set(methods) for item in rows.values())):
            raise ValueError("Incomplete paired warm timing matrix.")
        return tuple(rows.values())

    def paired(a, b):
        d = a-b
        return {"a_median": float(np.median(a)), "b_median": float(np.median(b)),
                "paired_median": float(np.median(d)), "paired_iqr": np.percentile(d,[25,75]).tolist(),
                "pairs": len(d)}

    rows = grouped(refresh_path,CACHE_METHODS)
    report = {}
    for name in CACHE_METHODS:
        original = np.asarray([float(b[name]["fresh_us"]) for b in rows])
        report[name] = {}
        for field in ("apply_us","bound_and_apply_us","bank_prepare_us"):
            update = np.asarray([float(b[name][field]) for b in rows])
            report[name][field] = paired(update, original)
    fits = grouped(fit_path,(CANDIDATE, PRIMARY_CONTROL))
    if any({r[CANDIDATE]["order"],r[PRIMARY_CONTROL]["order"]} != {"1","2"} for r in fits):
        raise ValueError("Fit timing order is incomplete.")
    fit_values = [np.asarray([float(r[x]["fit_wall_ms"]) for r in fits])
                  for x in (CANDIDATE,PRIMARY_CONTROL)]
    return {"refresh_vs_own_full_us": report, "fit_wall_ms": paired(*fit_values),
            "receipt_sha256": digest(timing_path)}


def analyze(args):
    run = args.run
    design_path = run / "naip-confirmation-lock.json"
    role_path = run / "naip-role-receipt.json"
    score_path = run / "naip-score-lock.json"
    completion_path = run / "naip-score-complete.json"
    heads_path = run / "naip-heads-receipt.json"
    feature_path = run / "features-test.pt"
    design, lock, done, heads = (json_value(p) for p in (design_path,score_path,completion_path,heads_path))
    if (design["code_sha256"]["naip_analysis.py"] != digest(Path(__file__))
            or design["methods"] != list(METHODS)
            or design["role_receipt_sha256"] != digest(role_path)
            or lock["confirmation_lock_sha256"] != digest(design_path)
            or lock["heads_receipt_sha256"] != digest(heads_path)
            or lock["test_feature_sha256"] != digest(feature_path)
            or done["score_lock_sha256"] != digest(score_path)
            or done["valid_cells"] != len(SHOTS)*len(SEEDS)*len(METHODS)):
        raise ValueError("The frozen analysis, roster or score identity was altered.")
    ft = load(feature_path)
    labels, air = ft["y"].numpy().astype(np.int64), ft["classes"]
    n, k = len(labels), len(air)
    classes = np.bincount(labels,minlength=k)
    block_names, block, sizes = np.unique(ft["groups"],return_inverse=True,return_counts=True)
    state_names, state, state_sizes = np.unique(ft["states"],return_inverse=True,return_counts=True)
    if sum(sizes) != n or len(sizes) != design["test_blocks"] or n != design["test_sites"] or not classes.all():
        raise ValueError("Incomplete held-out geography.")
    rng = np.random.default_rng(GEO_SEED)
    weights = sampling_weights(len(sizes),rng)
    state_weights = sampling_weights(len(state_sizes),rng)
    fit_table = run/"naip-fit-per-seed.csv"
    if heads["fit_csv_sha256"] != digest(fit_table):
        raise ValueError("The fit table is outside the sealed model panel.")
    fit = {(int(row["shot"]),int(row["seed"]),row["method"]): row for row in csv_rows(fit_table)}
    reuse_path = run/"naip-reuse-per-seed.csv"
    if done["reuse_csv_sha256"] != digest(reuse_path):
        raise ValueError("The exact-cache checks disagree with the scoring receipt.")
    reuse = defaultdict(dict)
    for row in csv_rows(reuse_path):
        method, shot, seed = row["method"], int(row["shot"]), int(row["seed"])
        if ((shot,seed) in reuse[method] or int(row["mismatches"]) or int(row["sites"]) != n):
            raise ValueError("Missing pair or categorical mismatch in archived-label reuse.")
        reuse[method][shot,seed] = row
    expected = set(itertools.product(SHOTS,SEEDS))
    if set(reuse) != set(CACHE_METHODS) or any(set(reuse[m]) != expected for m in reuse):
        raise ValueError("Incomplete archive-retention comparisons.")

    per_seed, by_group, error_counts = [], [], Counter()
    points = (len(SHOTS),len(SEEDS),len(METHODS))
    data = {key: np.empty(points,dtype=np.float64) for key in (*PERCENT_FIELDS,*COUNT_FIELDS[1:])}
    data["correct"] = np.empty((*points,len(sizes)),dtype=np.int64)
    data["state"] = np.empty((*points,len(state_sizes)),dtype=np.int64)
    class_counts = np.zeros((len(SHOTS),len(METHODS),k,2),dtype=np.float64)
    methods = {name: i for i,name in enumerate(METHODS)}
    for (a,shot),(b,seed) in itertools.product(enumerate(SHOTS),enumerate(SEEDS)):
        key = pair_key(shot,seed)
        path = run/"scores"/f"{key}.npy"
        if digest(path) != done["scores_sha256"][key]:
            raise ValueError(f"Changed scores for {key}.")
        logits = np.load(path,allow_pickle=False)
        if logits.shape != (len(METHODS),3,n,k) or not np.isfinite(logits).all():
            raise ValueError(f"Invalid score cell {key}.")
        pred = logits.argmax(axis=-1)
        for c,method in enumerate(METHODS):
            metrics, hit, f1, ap = score_metrics(logits[c,0],pred[c],labels,k)
            valid = {x:y for x,y in fit[shot,seed,method].items() if x not in ("shot","seed","method")}
            per_seed.append({"shot": shot, "seed": seed, "method": method, "sites": n, **metrics, **valid})
            for col in (*PERCENT_FIELDS,*COUNT_FIELDS[1:]):
                data[col][a,b,c] = metrics[col]
            counts = np.bincount(block[hit[0]],minlength=len(sizes))
            data["correct"][a,b,c] = counts
            data["state"][a,b,c] = np.bincount(state[hit[0]],minlength=len(state_sizes))
            class_counts[a,c] += np.stack((f1,ap),axis=1)
            by_group.extend({"shot": shot, "seed": seed, "method": method, "block": group,
                             "sites": int(size), "correct": int(count)}
                            for group,size,count in zip(block_names,sizes,counts))
        left = pred[methods[CANDIDATE],0]
        for control in (PRIMARY_CONTROL,PARENT,CONTINUATION,TASKRES_UPDATE):
            right = pred[methods[control],0]
            error_counts.update((shot,control,int(labels[i]),int(left[i]),int(right[i]))
                                for i in np.flatnonzero((left != labels) | (right != labels)))

    output = args.output
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/"naip-per-seed.csv",per_seed)
    write_csv(output/"naip-by-block.csv",by_group)
    write_csv(output/"naip-class-metrics.csv",[
        {"shot": shot,"method": method,"class": label,"sites": int(classes[c]),
         "mean_f1_pct": float(class_counts[j,m,c,0]*100/len(SEEDS)),
         "mean_ap_pct": float(class_counts[j,m,c,1]*100/len(SEEDS))}
        for j,shot in enumerate(SHOTS) for m,method in enumerate(METHODS) for c,label in enumerate(air)])
    write_csv(output/"naip-error-counts.csv",[
        {"shot": shot,"control": name,"actual": air[c],"candidate_label": air[a],
         "control_label": air[b],"seed_site_combinations": count}
        for (shot,name,c,a,b),count in sorted(error_counts.items())])
    low = slice(0,2)
    refs = summarize_panel(data,n,methods,low,sizes,state_sizes,weights,state_weights)
    panel = {}
    method_rows = []
    for i, shot in enumerate(("4/8",*SHOTS)):
        part = low if not i else slice(i-1,i)
        per_method = data["correct"][part].mean(axis=(0,1))
        valid = sizes >= WORST_BLOCK_MIN_SITES
        for name,pos in methods.items():
            entry = {"shot": shot, "method": name, "canonical_top1_pct": 100*float(per_method[pos].sum()/n),
                     **{col: float(data[col][part,:,pos].mean()) for col in PERCENT_FIELDS},
                     **{col + "_pct": 100*float(data[col][part,:,pos].mean()/n) for col in COUNT_FIELDS[1:]},
                     "worst_eligible_block_top1_pct": 100*float(np.min(per_method[pos,valid]/sizes[valid])) if valid.any() else ""}
            method_rows.append(entry)
            if not i:
                panel[name] = entry
    write_csv(output/"naip-summary.csv",method_rows)
    save_json(output/"naip-contrasts.json",
              {"primary_4_8": refs, "per_shot": {str(shot): summarize_panel(data,n,methods,slice(i,i+1),
                  sizes,state_sizes,weights,state_weights) for i,shot in enumerate(SHOTS)},
               "block_counts": dict(zip(block_names,sizes.tolist())),
               "state_counts": dict(zip(state_names,state_sizes.tolist())),
               "bootstrap_reps": GEO_REPS, "bootstrap_seed": GEO_SEED})
    cache = {}
    for method, values in reuse.items():
        cache[method] = {
            "mean_reused_pct": {str(s): 100*float(np.mean([int(row["reused"])/n
                for (shot,_),row in values.items() if s == "4/8" and shot in (4,8) or shot == s]))
                for s in ("4/8",*SHOTS)},
            "all_exact_equal": True, "max_gap_bound": max(float(row["max_gap_bound"]) for row in values.values()),
        }
    result = {"run_id": design["run_id"], "method": CANDIDATE, "comparator": PRIMARY_CONTROL,
              "test_sites": n, "test_blocks": len(sizes),"test_states": len(state_sizes),
              "test_classes": dict(zip(air,classes.tolist())), "methods": list(METHODS),
              "shots": list(SHOTS), "seeds": list(SEEDS), "valid_cells": done["valid_cells"],
              "max_missing_cells": done["missing_cells"], "nonfinite_cells": done["nonfinite_cells"],
              "primary": refs[PRIMARY_CONTROL],
              "attribution": {ref: refs[ref] for ref in (PARENT,CONTINUATION,TASKRES_UPDATE)},
              "ranking_4_8_top1_descriptive": sorted(panel.values(),key=lambda x:(-x["canonical_top1_pct"],x["method"])),
              "cache": cache, "timing": summarize_times(run),
              "roles_sha256": digest(role_path), "lock_sha256": digest(design_path),
              "score_completion_sha256": digest(completion_path),
              "external_validity": "Six sampled map-derived cover groups in 2023 NAIP; labels are not field reference observations."}
    save_json(output/"naip-result.json",result)
    print(result["primary"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    analyze(parser.parse_args())
