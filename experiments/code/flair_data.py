"""Bind a new, spatially disjoint aerial cohort from the French IGN releases."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import time
from urllib.parse import quote
import zipfile

import requests

from fmow_data import augment_image, clip_components, digest, json_value, rank, save_json


class RangeFile(io.RawIOBase):
    """Read only requested publisher bytes and reject nonmatching range responses."""
    def __init__(self, url, size):
        self.url, self.size = url, size
        self.position = 0
        self.buffer = (0, b"")
        self.session = requests.Session()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def close(self):
        self.session.close()
        super().close()

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        if self.position < 0:
            raise ValueError("Invalid remote file offset.")
        return self.position

    def fetch(self, start, end):
        wanted = f"bytes {start}-{end - 1}/{self.size}"
        for attempt in range(5):
            try:
                with self.session.get(
                    self.url, params={"download": "true", "sba_range": f"{start}-{end - 1}"},
                    headers={"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"},
                    timeout=(15, 60), stream=True,
                ) as response:
                    if response.status_code != 206 or response.headers.get("Content-Range") != wanted:
                        raise IOError(f"Publisher returned HTTP {response.status_code} for {wanted}.")
                    data = response.content
                    if len(data) != end - start:
                        raise IOError("Incomplete publisher byte range.")
                    return data
            except (IOError, requests.RequestException):
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))

    def prefetch(self, start, end):
        self.buffer = (start, self.fetch(start, end))

    def read(self, size=-1):
        start = self.position
        end = self.size if size < 0 else min(start + size, self.size)
        if end <= start:
            return b""
        offset, buffer = self.buffer
        if start >= offset and end <= offset + len(buffer):
            result = buffer[start - offset:end - offset]
        else:
            result = self.fetch(start, end)
        self.position = end
        return result


def bind(spec, publisher, path):
    repo = spec[publisher]
    return RangeFile(f"https://huggingface.co/datasets/{repo['id']}/resolve/{repo['revision']}/"
                     f"{quote(path, safe='/')}", repo["files"][path]["size"])


def column_span(column):
    offset = column.dictionary_page_offset or column.data_page_offset
    return offset, offset + column.total_compressed_size


def parse_index(job):
    import pyarrow.parquet as pq

    spec, name, runtime = job
    key = Path(name).stem
    save = runtime / f"index-{key}.json"
    if save.exists():
        return json_value(save)
    rows = []
    with bind(spec, "index", name) as source:
        table = pq.ParquetFile(source)
        for i in range(table.num_row_groups):
            group = table.metadata.row_group(i)
            columns = {group.column(j).path_in_schema: group.column(j) for j in range(group.num_columns)}
            segpath = columns["segmentation.path"]
            start = column_span(segpath)[0]
            end = max(column_span(value)[1] for key, value in columns.items() if key.startswith("class_rep."))
            source.prefetch(start, end)
            chosen = table.read_row_group(i, columns=["segmentation.path", "class_rep"], use_threads=False)
            for row in chosen.to_pylist():
                patch = Path(row["segmentation"]["path"]).stem
                matched = re.fullmatch(r"MSK_(\d{6})", patch)
                if not matched:
                    raise ValueError(f"Unexpected IGN segmentation ID: {patch}")
                proportions = row["class_rep"]["class_repartition"]
                values = {k: v or 0.0 for k, v in proportions.items()}
                if abs(sum(values.values()) - 1) > 1e-5:
                    continue
                label = max(values, key=values.__getitem__)
                if label in spec["labels"] and values[label] >= spec["min_fraction"]:
                    rows.append({"id": f"IMG_{matched[1]}", "label": label, "dominance": values[label]})
    save_json(save, rows)
    print(f"{name}: {len(rows)} dominant-class records", flush=True)
    return rows


def inspect_source(args, spec):
    import numpy as np
    from pyproj import Transformer
    from scipy.spatial import cKDTree

    official_metadata = args.run / "ign-metadata.json"
    if digest(official_metadata) != spec["metadata_sha256"]:
        raise ValueError("IGN metadata digest differs from the publisher identity.")
    metadata = json_value(official_metadata)
    excluded = []
    for role in ("support", "selection", "test"):
        excluded += [r["lon_lat"] for r in json_value(args.historical / f"role-{role}.json") if r["country"] == "FRA"]
    if not excluded:
        raise ValueError("The historical France coverage was unavailable.")
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True)
    hist_xy = cKDTree(np.column_stack(transformer.transform(*np.array(excluded).T)))
    jobs = [(spec, name, args.run) for name in spec["index"]["files"]]
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        rows = [r for batch in workers.map(parse_index, jobs) for r in batch]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated qualifying IGN patch IDs.")
    eligible = []
    grid, halo = spec["grid_m"], spec["halo_m"]
    for row in rows:
        m = metadata[row["id"]]
        if m["date"] < spec["min_date"]:
            continue
        x, y = (float(m[k]) for k in ("patch_centroid_x", "patch_centroid_y"))
        if min(x % grid, grid - x % grid, y % grid, grid - y % grid) < halo:
            continue
        if hist_xy.query((x, y))[0] < spec["min_fmow_distance_m"]:
            continue
        cell = f"{int(x // grid)}_{int(y // grid)}"
        domain = m["domain"]
        archive = f"data/train-val/{domain}.zip"
        if archive not in spec["official"]["files"]:
            raise ValueError(f"Derivative row outside the fixed publisher train/val release: {domain}.")
        row.update(group=cell, xy=[x, y], archive=archive, date=m["date"], zone=m["zone"])
        eligible.append(row)
    return eligible, len(rows), len(excluded), hist_xy


def allocate(eligible, spec):
    results = {}
    for role in ("support", "selection", "test"):
        labels = sorted(spec["labels"], key=lambda name: (len(eligible[role, name]), name))
        out = []
        for label in labels:
            by_group = defaultdict(list)
            prefix = f"{spec['salt']}/{role}/{label}/"
            for row in eligible[role, label]:
                by_group[row["group"]].append(row)
            groups = sorted(by_group, key=lambda group: rank(prefix + group))
            for group in groups:
                by_group[group].sort(key=lambda row: rank(prefix + row["id"]))
            used = Counter()
            added = 0
            while groups and added < spec["cap"][role]:
                for group in groups.copy():
                    rows = by_group[group]
                    while rows:
                        row = rows.pop()
                        x, y = row["xy"]
                        near = any((x-p["xy"][0])**2 + (y-p["xy"][1])**2 < spec["min_patch_m"]**2 for p in out)
                        if not near:
                            out.append(row)
                            used[group] += 1
                            added += 1
                            break
                    if not rows or used[group] >= spec["group_cap"][role]:
                        groups.remove(group)
                    if added >= spec["cap"][role]:
                        break
            if added < spec["minimum"][role]:
                raise ValueError(f"Insufficient {role} data for {label}: selected {added} of {len(eligible[role, label])}.")
        results[role] = sorted(out, key=lambda row: row["id"])
    return results


def prepare(args, spec):
    import numpy as np
    from scipy.spatial import cKDTree

    candidates, dominant, historical, hist_xy = inspect_source(args, spec)
    group_ids = sorted({r["group"] for r in candidates})
    rejection_reasons = Counter()
    for assignment in range(spec.get("maximum_metadata_assignments", 1)):
        salt = spec["salt"] if assignment == 0 else f"{spec['salt']}/attempt/{assignment}"
        buckets = {g: int(rank(salt + "/role/" + g)[:16], 16) % 10 for g in group_ids}
        pool = defaultdict(list)
        for row in candidates:
            bucket = buckets[row["group"]]
            role = "support" if bucket < 4 else "selection" if bucket < 6 else "test"
            pool[role, row["label"]].append(row)
        try:
            roles = allocate(pool, spec)
            if len({r["group"] for r in roles["test"]}) >= spec["minimum_test_blocks"]:
                break
            rejection_reasons["insufficient populated test blocks"] += 1
        except ValueError as err:
            rejection_reasons[str(err).split(":")[0]] += 1
    else:
        raise ValueError(f"No feasible metadata assignment: {rejection_reasons}")
    minima = {}
    for i, (a, aa) in enumerate(roles.items()):
        xy = np.array([r["xy"] for r in aa])
        distances = cKDTree(xy).query(xy, k=2)[0][:, 1]
        if min(distances) < spec["min_patch_m"]:
            raise ValueError("Selected patches overlap the within-role distance exclusion.")
        minima[f"{a}/fMoW-France"] = float(min(hist_xy.query(xy)[0]))
        for b, bb in list(roles.items())[i + 1:]:
            distance = float(min(cKDTree(xy).query([r["xy"] for r in bb])[0]))
            if distance < 2 * spec["halo_m"] or set(r["group"] for r in aa) & set(r["group"] for r in bb):
                raise ValueError("Selected geographic roles are not separated.")
            minima[f"{a}/{b}"] = distance
    paths = {}
    for role, rows in roles.items():
        path = args.run / f"role-{role}.json"
        save_json(path, rows)
        paths[role] = digest(path)
    stats = {role: {"cells": len({r["group"] for r in rows}), "rows": len(rows),
                    "class_counts": dict(Counter(r["label"] for r in rows)),
                    "departments": len({r["archive"].split("/")[-1].split("_")[0] for r in rows}),
                    "dates": [min(r["date"] for r in rows), max(r["date"] for r in rows)]}
             for role, rows in roles.items()}
    receipt = {"source_spec_sha256": digest(args.source), "role_hashes": paths, "roles": stats,
               "eligible_index_counts": {f"{r}/{k}": len(v) for (r, k), v in sorted(pool.items())},
               "dominant_records": dominant, "historical_france_sites": historical,
               "metadata_assignment": assignment, "metadata_rejection_reasons": dict(rejection_reasons),
               "historical_role_hashes": {r: digest(args.historical / f"role-{r}.json") for r in roles},
               "separation_m": minima}
    save_json(args.run / "flair-role-receipt.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "archive-smoke"))
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--historical", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    spec = json_value(args.source)
    if args.action == "prepare":
        prepare(args, spec)
    else:
        name = "data/train-val/D091_2021.zip"
        with bind(spec, "official", name) as source, zipfile.ZipFile(source) as archive:
            matches = [x for x in archive.namelist() if x.endswith(("IMG_061331.tif", "MSK_061331.tif"))]
            print(name, len(archive.infolist()), archive.namelist()[:6], matches, flush=True)


if __name__ == "__main__":
    main()
