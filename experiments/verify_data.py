"""Recompute the reported metrics from the exported prediction arrays."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

DATA=Path(__file__).resolve().parent/"data"
METRICS=("top1","macro_f1","balanced_accuracy")


def csv_rows(name):
    with (DATA/name).open(newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    with Path(path).open("rb") as f:
        digest=hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def test_metrics(y,pred):
    n=int(max(y))+1
    conf=np.bincount(y.astype(np.int64)*n+pred,minlength=n*n).reshape(n,n)
    diagonal=conf.diagonal()
    correct=int(diagonal.sum())
    return (100*correct/len(y),np.mean(200*diagonal/(conf.sum(0)+conf.sum(1)).clip(min=1)),
            np.mean(100*diagonal/conf.sum(1).clip(min=1)))


def assert_metrics(row,names,values):
    np.testing.assert_allclose([float(row[m]) for m in names],values,rtol=0,atol=1e-9)


def main():
    seeds=sorted(int(r["seed"]) for r in csv_rows("experiment-seeds.csv"))
    assert len(seeds)==len(set(seeds))==15
    records=csv_rows("classification-per-seed.csv")
    assert len(records)==960
    lookup={(r["encoder"],r["dataset"],int(r["shot"]),r["method"],int(r["seed"])):r for r in records}
    assert len(lookup)==960 and {k[-1] for k in lookup}==set(seeds)
    settings = {key[:-1] for key in lookup}
    assert len(lookup) == len(settings) * len(seeds)
    for name in sorted({r["prediction_file"] for r in records}):
        subset=[r for r in records if r["prediction_file"]==name]
        with np.load(DATA/name,allow_pickle=False) as z:
            assert z["seeds"].tolist()==seeds and len(set(z["ids"]))==len(z["ids"])
            y=z["labels"]
            predictions=z["predicted"]
            index={str(m):i for i,m in enumerate(z["methods"])}
            assert len(subset)==len(seeds)*len(index)
            for r in subset:
                pred=predictions[index[r["method"]],seeds.index(int(r["seed"]))]
                assert int(r["correct"])==int((pred==y).sum()) and int(r["n_test"])==len(y)
                assert_metrics(r,METRICS,test_metrics(y,pred))
    for row in csv_rows("classification-summary.csv"):
        tag=row["encoder"],row["dataset"],int(row["shot"]),row["method"]
        for k in METRICS:
            values=[float(lookup[(*tag,s)][k]) for s in seeds]
            assert_metrics(row,(k+"_mean",k+"_sample_sd"),(mean(values),stdev(values)))
    for row in csv_rows("descriptive-paired-differences.csv"):
        tag=row["encoder"],row["dataset"],int(row["shot"])
        k=row["metric"]
        values=[float(lookup[(*tag,"sba",s)][k])-float(lookup[(*tag,row["reference"],s)][k]) for s in seeds]
        assert_metrics(row,("mean_diff_pp","sample_sd_pp"),(mean(values),stdev(values)))
    confirm=csv_rows("confirmation-per-seed.csv")
    assert len(confirm)==75 and {int(r["seed"]) for r in confirm}==set(seeds)
    roles=json.loads((DATA/"fit-roles.json").read_text())
    assert all({int(seed) for seed in v}==set(seeds) for v in roles.values())
    with np.load(DATA/"eurosat-b32-16-shot.npz",allow_pickle=False) as z:
        main_ids=set(z["ids"])
    relevant_fit_ids={image for split in roles["eurosat"].values()
                      for image in split["support"]["16"] + split["selection"]}
    with np.load(DATA/"eurosat-confirmation.npz",allow_pickle=False) as z:
        confirmation_ids=set(z["ids"])
        assert z["seeds"].tolist()==seeds and len(confirmation_ids)==1000
        assert not confirmation_ids.intersection(main_ids | relevant_fit_ids)
        scores=z["predicted"]
        methods=z["methods"].tolist()
        for r in confirm:
            pred=scores[methods.index(r["method"]),seeds.index(int(r["seed"]))]
            assert_metrics(r,METRICS,test_metrics(z["labels"],pred))
    confirm_lookup={(r["method"],int(r["seed"])):r for r in confirm}
    for row in csv_rows("confirmation-paired-differences.csv"):
        values=[float(confirm_lookup["sba",s][row["metric"]])
                - float(confirm_lookup[row["reference"],s][row["metric"]]) for s in seeds]
        assert_metrics(row,("mean_diff_pp","sample_sd_pp"),(mean(values),stdev(values)))
    gallery=csv_rows("gallery-per-seed.csv")
    assert len(gallery)==45 and {int(r["seed"]) for r in gallery}==set(seeds)
    with np.load(DATA/"ucmerced-gallery.npz",allow_pickle=False) as z:
        assert z["seeds"].tolist()==seeds and len(set(z["ids"]))==419
        ranks=z["ranked_gallery_indices"]
        methods=z["methods"].tolist()
        y=z["labels"]
        positive_counts=np.bincount(y)
        for r in gallery:
            order=ranks[methods.index(r["method"]),seeds.index(int(r["seed"]))]
            assert np.array_equal(np.sort(order,axis=0),np.tile(np.arange(419)[:,None],(1,21)))
            matches=y[order]==np.arange(21)
            top=matches[:10].sum(0)
            avg_precision=(matches*matches.cumsum(0)/np.arange(1,420)[:,None]).sum(0)/positive_counts
            assert_metrics(r,("precision_at_k","recall_at_k","map"),
                           (100*np.mean(top/10),100*np.mean(top/positive_counts),100*avg_precision.mean()))
    index=csv_rows("predictor-index.csv")
    assert len(index)==960 and {int(r["seed"]) for r in index}==set(seeds)
    files={}
    for r in index:
        file=r["file"]
        tag=r["encoder"],r["dataset"],int(r["shot"]),r["method"],int(r["seed"])
        assert r["source_checkpoint_sha256"]==lookup[tag]["checkpoint_sha256"]
        old=files.setdefault(file,r["export_sha256"])
        assert old==r["export_sha256"]
    for file,digest in files.items():
        assert sha(DATA/file)==digest, file
    identities=json.loads((DATA/"identities.json").read_text())
    assert identities["seed_ids"]==seeds
    for cache in identities["feature_caches"]:
        assert sha(DATA/cache["file"])==cache["sha256"]
        assert set(cache.get("seeds",[]))<=set(seeds)
    print(f"Verified {len(seeds)} seeds, {len(records)} classification cells, {len(confirm)} confirmation cells, "
          f"{len(gallery)} gallery cells, {len(files)} predictor objects, and the exported feature caches.")


if __name__=="__main__":
    main()
