"""Second fit-only development comparison on the frozen first-screen draw roles."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

from audit_development import SEEDS, sha
from final_round import set_threads, stamp, write_csv, write_json
import reliability_development as development
from reliability_ridge import PARENT, RIDGE_METHODS, fit_methods


def block(job):
    # The existing runner still defaults to its original first-screen fitter.
    development.fit_reliability_methods = fit_methods
    return development.development_block(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "additional", "run", "lock", "earlier"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.run.mkdir(exist_ok=True, parents=True)
    names = (PARENT, "transform_consistency", *RIDGE_METHODS)
    earlier = json.loads(args.earlier.read_text())
    identity = development.lock_identity(args.initial, args.additional, names)
    if any(earlier[k] != identity[k] for k in ("inputs_sha256", "panels", "seeds", "evaluation_per_class")):
        raise ValueError("Second-screen roles differ from the first screen.")
    for p in (Path(__file__), Path(__file__).with_name("reliability_ridge.py")):
        identity["code_sha256"][p.name] = sha(p)
    identity["earlier_lock_sha256"] = sha(args.earlier)
    if args.lock.exists():
        saved = json.loads(args.lock.read_text())
        if any(saved.get(k) != v for k, v in identity.items()):
            raise ValueError("Second-screen lock does not match current inputs.")
    else:
        write_json(args.lock, {"frozen_utc": stamp(), **identity}, new=True)
    digest = sha(args.lock)
    jobs = [(args.initial if seed <= 215 else args.additional, dataset, shot, seed, args.run, digest, names)
            for dataset, shot in development.PANELS for seed in SEEDS]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=set_threads) as pool:
        for completed, cells in enumerate(pool.map(block, jobs), 1):
            rows.extend(cells)
            if completed % 30 == 0:
                print(f"{completed}/{len(jobs)} second-screen development blocks", flush=True)
    write_csv(args.run / "per-seed.csv", rows)
    result = development.summarize(rows, names)
    ranking = sorted(names, key=lambda n: (-result[n]["low_top1"], result[n]["low_nll"], n))
    write_json(args.run / "decision.json", {"lock_sha256": digest, "cells": len(rows),
                                           "ranked": ranking, "fit_only_evaluation": result})
    print([(n, round(result[n]["low_top1"], 4)) for n in ranking], flush=True)


if __name__ == "__main__":
    main()
