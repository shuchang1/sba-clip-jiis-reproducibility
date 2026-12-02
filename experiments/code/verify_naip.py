"""Independently check the release hashes and paired NAIP aggregates."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from fmow_data import digest, json_value


def checked_members(archive, expected):
    with ZipFile(archive) as source:
        if set(source.namelist()) != set(expected) or len(source.namelist()) != len(expected) or source.testzip():
            raise ValueError(f"Invalid release ZIP: {archive.name}.")
        for name, original in expected.items():
            if hashlib.sha256(source.read(name)).hexdigest() != original:
                raise ValueError(f"Bytes changed in {archive.name}/{name}.")


def verify_geography(archive, design, source):
    with ZipFile(archive) as roles:
        samples = {role: json.loads(roles.read(f"role-{role}.json"))
                   for role in design["roles"]}
    for role, items in samples.items():
        if (len(items) != design["roles"][role]["sites"]
                or len({r["group"] for r in items}) != design["roles"][role]["groups"]
                or len({r["state"] for r in items}) != design["roles"][role]["states"]
                or any(r["landcover_agreement"] < source["raster_label_min_agree"] for r in items)):
            raise ValueError(f"Changed site eligibility or roster for {role}.")
    all_rows = [row for items in samples.values() for row in items]
    if any(len({r[key] for r in all_rows}) != len(all_rows) for key in ("source_id", "catalog_id")):
        raise ValueError("A patch or source scene appears in multiple roles.")
    test = samples["test"]
    fit = samples["support"] + samples["selection"]
    if {r["group"] for r in test} & {r["group"] for r in fit}:
        raise ValueError("A test block is exposed to a fit role.")
    a,b = (np.asarray([r["xy"] for r in rows]) for rows in (test,fit))
    closest = np.min(np.linalg.norm(a[:,None] - b[None,:],axis=-1))
    if closest < 2*source["halo_m"]:
        raise ValueError("The source certificates lack the planned geographic separation.")

def verify_primary_interval(output, lock, result):
    primary = (lock["nominee"], lock["primary_control"])
    contrasts = json_value(output/"naip-contrasts.json")
    block_sizes = contrasts["block_counts"]
    groups = sorted(block_sizes)
    matched = {}
    names = {f"naip-by-block-{s:02d}.csv" for s in lock["shots"]}
    with ZipFile(output/"naip-by-block.zip") as archive:
        if set(archive.namelist()) != names or archive.testzip():
            raise ValueError("Changed released block count archive.")
        for shot in lock["primary_shots"]:
            with archive.open(f"naip-by-block-{shot:02d}.csv") as stream:
                rows = csv.DictReader(line.decode("utf-8") for line in stream)
                for row in rows:
                    if row["method"] in primary:
                        key = (shot,int(row["seed"]),row["method"],row["block"])
                        if key in matched or int(row["sites"]) != block_sizes[row["block"]]:
                            raise ValueError("Unpaired or duplicated primary geographic record.")
                        matched[key] = int(row["correct"])
    sizes = np.asarray([block_sizes[g] for g in groups])
    n_draws = len(lock["primary_shots"])*len(lock["seeds"])
    if (len(matched) != 2*n_draws*len(groups) or len(groups) != lock["test_blocks"]
            or sizes.sum() != lock["test_sites"]):
        raise ValueError("Incomplete primary geographic panel.")
    delta = np.asarray([sum(matched[s,d,primary[0],g] - matched[s,d,primary[1],g]
                for s in lock["primary_shots"] for d in lock["seeds"]) for g in groups])
    n = len(groups)
    weights = np.random.default_rng(lock["geography_seed"]).multinomial(
        n,np.full(n,1/n),size=lock["geography_reps"])
    empirical = np.percentile(100 * (weights @ delta) / (n_draws * (weights @ sizes)),[2.5,97.5])
    if not np.allclose(empirical,result["primary"]["blocks"]["ci95_pp"],rtol=0,atol=1e-10):
        raise ValueError("Primary geographic interval does not match the released block counts.")


def check_release(output):
    lock_file = output/"naip-confirmation-lock.json"
    lock = json_value(lock_file)
    checks = {
        "protocol": "CANONICAL_PROTOCOL_LOCK.md", "source": "naip-source.json",
        "role_receipt": "naip-role-receipt.json", "encoder": "naip-encoder-lock.json",
        "development_result": "canonical-development-result.json",
        "development_lock": "canonical-development-lock.json",
    }
    for key,name in checks.items():
        if digest(output/name) != lock[f"{key}_sha256"]:
            raise ValueError(f"Changed previously sealed {key}.")
    for name, expected in lock["code_sha256"].items():
        if digest(Path(__file__).resolve().parent/name) != expected:
            raise ValueError(f"Code changed since confirmation: {name}.")
    checked_members(output/"canonical-development-per-seed.zip",
                    {"canonical-development-per-seed.csv": lock["development_per_seed_sha256"]})
    design = json_value(output/"naip-role-receipt.json")
    archive = output/"naip-role-manifests.zip"
    checked_members(archive,
                    {f"role-{role}.json": value for role,value in design["role_sha256"].items()})
    verify_geography(archive,design,json_value(output/"naip-source.json"))
    fit = json_value(output/"naip-heads-receipt.json")
    score = json_value(output/"naip-score-complete.json")
    timing = json_value(output/"naip-timing-receipt.json")
    if (fit["fit_lock_sha256"] != digest(output/"naip-fit-lock.json")
            or fit["fit_csv_sha256"] != digest(output/"naip-fit-per-seed.csv")
            or timing["confirmation_sha256"] != digest(lock_file)
            or timing["score_complete_sha256"] != digest(output/"naip-score-complete.json")
            or timing["refresh_sha256"] != digest(output/"naip-refresh-timing.csv")
            or timing["fit_sha256"] != digest(output/"naip-fit-timing.csv")
            or score["score_lock_sha256"] != digest(output/"naip-score-lock.json")
            or score["reuse_csv_sha256"] != digest(output/"naip-reuse-per-seed.csv")):
        raise ValueError("The combined fit, score and timing provenance could not be verified.")
    score_lock = json_value(output/"naip-score-lock.json")
    if (score_lock["confirmation_lock_sha256"] != digest(lock_file)
            or score_lock["heads_receipt_sha256"] != digest(output/"naip-heads-receipt.json")
            or score_lock["test_feature_sha256"] != json_value(output/"naip-feature-test.json")["feature_sha256"]):
        raise ValueError("The held-out evaluation is outside the declared protocol or fitted roles.")
    names = lock["methods"]
    total = len(lock["shots"])*len(lock["seeds"])*len(names)
    if (total != fit["cells"] or total != score["valid_cells"] or score["missing_cells"]
            or score["nonfinite_cells"] or not lock["frozen_utc"] < fit["sealed_utc"] < score["finished_utc"]):
        raise ValueError("Incomplete matrix or chronology.")
    with (output/"naip-per-seed.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    roster = {(int(r["shot"]),int(r["seed"]),r["method"]): r for r in rows}
    expected = {(s,d,m) for s in lock["shots"] for d in lock["seeds"] for m in names}
    n_sites = lock["test_sites"]
    if len(rows) != total or set(roster) != expected or any(int(r["sites"]) != n_sites for r in rows):
        raise ValueError("Incomplete or unmatched published per-seed evidence.")
    test_roles = design["roles"]["test"]
    subset = lock["primary_shots"]
    mean = lambda m: np.mean([int(roster[s,d,m]["correct"]) for s in subset for d in lock["seeds"]])*100/n_sites
    result = json_value(output/"naip-result.json")
    pair = mean(lock["nominee"]) - mean(lock["primary_control"])
    if (result["test_sites"] != n_sites or result["test_blocks"] != lock["test_blocks"]
            or result["test_classes"] != test_roles["classes"] or result["valid_cells"] != total
            or result["lock_sha256"] != digest(lock_file)
            or result["score_completion_sha256"] != digest(output/"naip-score-complete.json")
            or not math.isclose(pair, result["primary"]["blocks"]["mean_pp"], abs_tol=1e-9)):
        raise ValueError("The reported primary contrast differs from its released counts.")
    verify_primary_interval(output,lock,result)
    with (output/"naip-reuse-per-seed.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    if (len(records) != len(lock["cache_methods"])*len(lock["shots"])*len(lock["seeds"])
            or sum(int(r["mismatches"]) for r in records)
            or any(int(r["sites"]) != n_sites for r in records)):
        raise ValueError("Incomplete exact-category comparison.")
    reused = np.mean([int(r["reused"]) for r in records
                      if r["method"] == lock["nominee"] and int(r["shot"]) in subset])*100/n_sites
    if not math.isclose(reused,result["cache"][lock["nominee"]]["mean_reused_pct"]["4/8"],abs_tol=1e-9):
        raise ValueError("The released exact reuse fraction does not match the raw counts.")
    print(f"{total} complete paired cells; {n_sites} sites; {pair:+.6f} pp; {reused:.6f}% labels reusable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release",type=Path)
    check_release(parser.parse_args().release)
