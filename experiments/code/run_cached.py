"""Fit cached classifier heads or replay the locked predictors on cached images."""
from __future__ import annotations

import argparse
import csv
import json
import os
from functools import cache
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F
from torch.torch_version import TorchVersion

from cached_baselines import fit_cosine_head, fit_proker, score
from common import P
from src.train import fit_one_gradient_candidate, make_fit_data

DATA = Path(__file__).resolve().parents[1] / "data"


def read_json(path):
    return json.loads(path.read_text())


@cache
def load(path):
    with torch.serialization.safe_globals([TorchVersion]):
        return torch.load(path, map_location="cpu", weights_only=True)


@cache
def fit_inputs(encoder, dataset, shot, seed, device):
    roles = read_json(DATA / "fit-roles.json")[dataset][str(seed)]
    for path in (DATA / "feature-caches").glob(f"*-{dataset}-{encoder}-retained-fit.pt"):
        source = load(path)
        if seed in source["seeds"]:
            break
    else:
        raise ValueError(f"No fit cache for {encoder}/{dataset}, seed {seed}")
    indices = {image: i for i, image in enumerate(source["ids"])}
    split = {
        "train": [indices[image] for image in roles["support"][str(shot)]],
        "val": [indices[image] for image in roles["selection"]],
        "test": [],
    }
    return make_fit_data({**source, "splits": {str(seed): split}}, seed, device)


def fit(args, rows, device):
    args.output.mkdir(parents=True, exist_ok=True)
    for row in rows:
        encoder, dataset, method = (row[field] for field in ("encoder", "dataset", "method"))
        shot, seed = int(row["shot"]), int(row["seed"])
        target = args.output / f"{encoder}-{dataset}-{shot:02d}-seed-{seed}-{method}.pt"
        if target.exists():
            continue
        data = fit_inputs(encoder, dataset, shot, seed, device)
        config = {"training": P["training"], "baselines": P["baselines"]}
        if method in P["ablation"]:
            training = P["training"]
            gamma = 0.0 if method == "text_probe" else training["stability_gammas"][0]
            parameters = {"isotropic_lambda": training["isotropic_lambda"], "gamma": gamma}
            predictor, selection, history = fit_one_gradient_candidate(method, data, config, parameters, seed)
        elif method == "zeroshot":
            predictor = {"kind": "linear", "weight": data.text_features.T.cpu(), "scale": data.logit_scale}
            selection, history = {}, []
        elif method in {"proker_fixed", "proker_grid"}:
            predictor, selection, history = fit_proker(data, method == "proker_grid")
        else:
            predictor, selection, history = fit_cosine_head(method, data, seed)
        part = target.with_suffix(".part")
        torch.save({"predictor": predictor, "selection": selection, "history": history}, part)
        part.replace(target)
        print(f"Fitted {target.name}", flush=True)


@cache
def test_features(file, device):
    features = F.normalize(load(file)["x"].float().to(device), dim=-1)
    return features.split(P["score_batch_size"])


@cache
def results(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


@torch.no_grad()
def replay(rows, device, confirmation):
    comparisons = 0
    matches = 0
    for row in rows:
        encoder, dataset, method = (row[field] for field in ("encoder", "dataset", "method"))
        shot, seed = int(row["shot"]), int(row["seed"])
        scope = "confirmation" if confirmation else "fixed-test"
        prediction = "eurosat-confirmation.npz" if confirmation else f"{dataset}-{encoder}-{shot:02d}-shot.npz"
        saved = results(DATA / prediction)
        array_idx = saved["methods"].tolist().index(method), saved["seeds"].tolist().index(seed)
        original = saved["predicted"][array_idx]
        file = DATA / "feature-caches" / f"{dataset}-{encoder}-{scope}.pt"
        features = test_features(file, device)
        features_record = load(file)
        if "ids" in features_record:
            assert saved["ids"].tolist() == features_record["ids"]
        assert np.array_equal(saved["labels"], features_record["y"].numpy())
        # Heads are used once in this loop, so do not retain their tensors in the cache.
        predictor = torch.load(DATA / row["file"], map_location="cpu", weights_only=True)["predictor"]
        logits = torch.cat([score(predictor, batch) for batch in features]).cpu()
        kept = torch.as_tensor(original.astype(np.int64))
        margin = logits.max(-1).values - logits[torch.arange(len(logits)), kept]
        comparisons += len(original)
        matches += int((logits.argmax(-1) == kept).sum())
        if float(margin.max()) > 0.001:
            raise ValueError(f"Replay failed at {dataset}/{encoder}/{shot}/{seed}/{method}: {float(margin.max()):.6g}")
    print(f"{len(rows)} locked heads, {matches}/{comparisons} exact labels. All replay margins within 0.001.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "replay"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--encoder", choices=("b32", "b16"))
    parser.add_argument("--dataset", choices=("eurosat", "ucmerced"))
    parser.add_argument("--shot", type=int, choices=P["shots"])
    parser.add_argument("--seed", type=int, choices=P["seeds"])
    parser.add_argument("--method")
    parser.add_argument("--confirmation", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("refitted-heads"))
    args = parser.parse_args()
    if args.confirmation and args.action != "replay":
        parser.error("--confirmation is a scoring role")
    device = torch.device(args.device)
    torch.set_num_threads(P["training"]["cpu_threads"])
    with (DATA / "predictor-index.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    filters = {key: str(value) for key, value in vars(args).items()
               if key in {"encoder", "dataset", "shot", "seed", "method"} and value is not None}
    if args.confirmation:
        confirmation = results(DATA / "eurosat-confirmation.npz")
        records = [row for row in records if row["encoder"] == "b32" and row["dataset"] == "eurosat"
                   and row["shot"] == "16" and row["method"] in confirmation["methods"]]
    selected = [row for row in records if all(row[key] == value for key, value in filters.items())]
    if not selected:
        parser.error("No runs match the filters")
    if args.action == "fit":
        fit(args, selected, device)
    else:
        replay(selected, device, args.confirmation)


if __name__ == "__main__":
    main()
