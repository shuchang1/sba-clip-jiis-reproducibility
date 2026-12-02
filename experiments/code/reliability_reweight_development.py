"""Screen changes to view influence using the previous fit-only draw roles."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from audit_development import SEEDS, sha
from final_round import set_threads, stamp, write_csv, write_json
import reliability_development as development
from reliability_reweight import PARENT, METHODS, fit_methods


def worker(job):
    development.fit_reliability_methods = fit_methods
    return development.development_block(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "additional", "run", "lock", "earlier"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.run.mkdir(exist_ok=True, parents=True)
    names = (PARENT, *METHODS)
    earlier = json.loads(args.earlier.read_text())
    identity = development.lock_identity(args.initial, args.additional, names)
    if any(earlier[k] != identity[k] for k in ("inputs_sha256", "panels", "seeds", "evaluation_per_class")):
        raise ValueError("Third-screen roles differ from the first screen.")
    for name in (Path(__file__).name, "reliability_reweight.py", "reliability_ridge.py"):
        identity["code_sha256"][name] = sha(Path(__file__).with_name(name))
    identity["earlier_lock_sha256"] = sha(args.earlier)
    if args.lock.exists():
        saved = json.loads(args.lock.read_text())
        if any(saved.get(k) != v for k, v in identity.items()):
            raise ValueError("Third-screen lock does not match current inputs.")
    else:
        write_json(args.lock, {"frozen_utc": stamp(), **identity}, new=True)
    jobs = [(args.initial if seed <= 215 else args.additional, dataset, shot, seed, args.run, sha(args.lock), names)
            for dataset, shot in development.PANELS for seed in SEEDS]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=set_threads) as pool:
        for completed, cells in enumerate(pool.map(worker, jobs), 1):
            rows.extend(cells)
            if completed % 30 == 0:
                print(f"{completed}/{len(jobs)} third-screen development blocks", flush=True)
    write_csv(args.run / "per-seed.csv", rows)
    result = development.summarize(rows, names)
    ranking = sorted(names, key=lambda n: (-result[n]["low_top1"], result[n]["low_nll"], n))
    write_json(args.run / "decision.json", {"lock_sha256": sha(args.lock), "cells": len(rows),
                                           "ranked": ranking, "fit_only_evaluation": result})
    print([(name, round(result[name]["low_top1"], 4)) for name in ranking], flush=True)


if __name__ == "__main__":
    main()
