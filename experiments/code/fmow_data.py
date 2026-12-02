"""Freeze fMoW-RGB geography and build physically separate frozen feature caches."""
from __future__ import annotations

import argparse
import bz2
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
import threading
import time
from urllib.parse import quote

ROLES = ("support", "selection", "test")
AUGMENTATION_SEED = 20261117
RADIUS_KM = 6371.0088
HERE = Path(__file__).resolve().parent
_SESSIONS = threading.local()
_DECODE_SLOTS = threading.BoundedSemaphore(2)
MAX_DECLARED_PIXELS = 300_000_000


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_value(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False, sort_keys=True)
        stream.write("\n")


def rank(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def country_role(code, spec):
    if code in spec["country_special_support"]:
        return "support"
    bucket = int(rank(spec["role_tag"] + "country/" + code)[:16], 16) % 10
    return "support" if bucket < 4 else "selection" if bucket < 6 else "test"


def xyz(point):
    lon, lat = map(math.radians, point)
    return math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)


def center(wkt):
    if not isinstance(wkt, str) or not wkt.startswith("POLYGON (("):
        raise ValueError("Expected an original WGS84 target polygon.")
    pairs = [tuple(map(float, s.split())) for s in wkt.removeprefix("POLYGON ((").removesuffix("))").split(",")]
    if len(pairs) > 1 and pairs[0] == pairs[-1]:
        pairs.pop()
    if len(pairs) < 3 or any(len(p) != 2 or not (-180 <= p[0] <= 180 and -90 <= p[1] <= 90) for p in pairs):
        raise ValueError("Invalid WGS84 target polygon.")
    vectors = list(map(xyz, pairs))
    x, y, z = (sum(a) for a in zip(*vectors))
    return math.degrees(math.atan2(y, x)), math.degrees(math.atan2(z, math.hypot(x, y)))


def parse_record(record, target, iso, role, spec):
    country = record.get("country_code")
    if country not in iso or country_role(country, spec) != role:
        return None, "country_ineligible"
    boxes = [box for box in record.get("bounding_boxes", ())
             if box.get("ID") == -1 and box.get("category") == target and str(box.get("epsg")) == "4326"]
    if len(boxes) != 1:
        return None, "target_box_missing_or_ambiguous"
    ref = boxes[0]
    try:
        point = center(ref["raw_location"])
        x, y, w, h = map(int, ref["box"])
        width, height = int(record["img_width"]), int(record["img_height"])
        if min(w, h, width, height) < 16 or not (0 <= x + w / 2 < width and 0 <= y + h / 2 < height):
            return None, "invalid_image_geometry"
    except (KeyError, TypeError, ValueError):
        return None, "invalid_image_geometry"
    catalog = record.get("catalog_id")
    if not isinstance(catalog, str) or not catalog.strip() or not record.get("timestamp"):
        return None, "missing_acquisition"
    return {"country": country, "lon_lat": point, "bbox": [x, y, w, h], "shape": [width, height],
            "catalog_id": catalog.strip().upper(), "timestamp": record["timestamp"]}, None


def read_metadata(root, spec, iso):
    source_keys = set(json.loads(bz2.decompress((root / "manifest.json.bz2").read_bytes())))
    official_roles = {role: [paths] if isinstance(paths, str) else paths
                      for role, paths in spec["roles"].items()}
    official_splits = {p for paths in official_roles.values() for p in paths}
    counters, candidates = Counter(), defaultdict(list)
    mapping = {}
    with tarfile.open(root / "groundtruth.tar.bz2", "r|bz2") as archive:
        for member in archive:
            key = member.name.removeprefix("./")
            if key == "test_gt_mapping.json":
                mapping_rows = json.load(archive.extractfile(member))
                mapping = {r["input"].removeprefix("./"): r["output"].removeprefix("./") for r in mapping_rows}
                if len(mapping) != len(mapping_rows):
                    raise ValueError("Ambiguous publisher test location mapping.")
                continue
            parts = PurePosixPath(key).parts
            if (not member.isfile() or len(parts) != 4 or parts[0] not in official_splits
                    or parts[1] not in spec["classes"] or not parts[-1].endswith("_rgb.json")):
                continue
            official, target, site, frame = parts
            meta = json.load(archive.extractfile(member))
            country = meta.get("country_code")
            if country not in iso:
                counters[f"{official}/country_code_invalid"] += 1
                continue
            role = country_role(country, spec)
            if official not in official_roles[role]:
                counters[f"{official}/country_role_ineligible"] += 1
                continue
            counters[f"{role}/metadata_frames"] += 1
            record, reason = parse_record(meta, target, iso, role, spec)
            if record is None:
                counters[f"{role}/{reason}"] += 1
                continue
            parent = "/".join(parts[:3])
            if not frame.startswith(site + "_"):
                raise ValueError(f"Publisher frame name disagrees with its location: {key}")
            candidates[(role, target, parent)].append((key, frame.removeprefix(site + "_"), record))
    if not mapping:
        raise ValueError("Missing publisher test path mapping.")
    pools = defaultdict(list)
    for (role, target, parent), frames in candidates.items():
        for key, suffix, record in sorted(frames, key=lambda f: rank(spec["role_tag"] + "frame/" + f[0])):
            destination = mapping.get(parent) if parent.startswith("test_gt/") else parent
            if destination is None:
                counters["test/missing_publisher_mapping"] += 1
                continue
            filename = destination.rsplit("/", 1)[-1] + "_" + suffix.removesuffix(".json") + ".jpg"
            image_key = destination + "/" + filename
            if image_key not in source_keys:
                counters[f"{role}/frame_not_in_publisher_image_manifest"] += 1
                continue
            record.update(key=image_key, source_id=rank(key), metadata_key=key, site=parent, label=target,
                          official_split=parent.split("/", 1)[0])
            pools[(role, target)].append(record)
            break
    return pools, counters


def country_order(sites, tag, cap=None):
    groups = defaultdict(list)
    for record in sites:
        groups[record["country"]].append(record)
    ranked = [(c, sorted(rows, key=lambda row: rank(tag + "site/" + row["metadata_key"]))[:cap])
              for c, rows in groups.items()]
    ranked.sort(key=lambda pair: rank(tag + "site-country/" + pair[0]))
    for level in range(max((len(rows) for _, rows in ranked), default=0)):
        for _, rows in ranked:
            if level < len(rows):
                yield rows[level]


def needs_buffer(role, country, other_role, other_country):
    return role != other_role or (role == "test" and country != other_country)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def allocate(pools, counters, spec):
    chosen = {role: [] for role in ROLES}
    selected = []
    catalogs = set()
    threshold = math.cos(spec["distance_km"] / RADIUS_KM)
    for role in ROLES:
        for target in spec["classes"]:
            sites = pools[(role, target)]
            counters[f"{role}/eligible_sites/{target}"] = len(sites)
            count = 0
            cap = spec["test_country_class_cap"] if role == "test" else None
            for item in country_order(sites, spec["role_tag"], cap=cap):
                if item["catalog_id"] in catalogs:
                    counters[f"{role}/catalog_exclusion"] += 1
                    continue
                vector = xyz(item["lon_lat"])
                if any(needs_buffer(role, item["country"], rr, cc) and dot(vector, vv) > threshold
                       for rr, cc, vv in selected):
                    counters[f"{role}/distance_exclusion"] += 1
                    continue
                chosen[role].append(item)
                selected.append((role, item["country"], vector))
                catalogs.add(item["catalog_id"])
                count += 1
                if count == spec["role_caps"][role]:
                    break
            if count < spec["min_by_class"][role]:
                raise ValueError(f"Insufficient independent {role} sites for {target}: {count}")
    countries = {role: {row["country"] for row in rows} for role, rows in chosen.items()}
    if len(countries["test"]) < spec["test_country_min"]:
        raise ValueError(f"Only {len(countries['test'])} confirmation countries met the criterion.")
    min_distance = {}
    for i, (role, country, vector) in enumerate(selected):
        for rr, cc, other in selected[i + 1:]:
            if needs_buffer(role, country, rr, cc):
                key = f"{role}-{rr}"
                distance = RADIUS_KM * math.acos(min(1., max(-1., dot(vector, other))))
                min_distance[key] = min(min_distance.get(key, math.inf), distance)
    if any(countries[a] & countries[b] for i, a in enumerate(ROLES) for b in ROLES[i + 1:]):
        raise ValueError("A country entered multiple roles.")
    if any(value < spec["distance_km"] - 1e-6 for value in min_distance.values()):
        raise ValueError("A buffered pair entered the cohort.")
    audit = {"role_counts": {role: len(items) for role, items in chosen.items()},
             "class_counts": {role: dict(Counter(row["label"] for row in items)) for role, items in chosen.items()},
             "country_counts": {role: len(group) for role, group in countries.items()},
             "publisher_split_counts": {role: dict(Counter(row["official_split"] for row in items))
                                        for role, items in chosen.items()},
             "unique_catalog_ids": len(catalogs), "min_buffered_target_distance_km": min_distance,
             "metadata_and_filter_counts": dict(counters)}
    return chosen, audit


def prepare(args):
    spec = json_value(args.source)
    if digest(args.protocol) != spec["protocol_sha256"] or digest(args.iso) != spec["iso_codes_sha256"]:
        raise ValueError("Source protocol or ISO data differs from the freeze.")
    for name, expected in spec["files"].items():
        if digest(args.raw / name) != expected["sha256"]:
            raise ValueError(f"Publisher file digest mismatch: {name}")
    iso = {row["alpha_3"] for row in json_value(args.iso)["3166-1"]}
    pools, counters = read_metadata(args.raw, spec, iso)
    print("Publisher metadata scanned. Building the fixed role allocation.", flush=True)
    for (role, target), rows in sorted(pools.items()):
        print(role, target, len(rows), "eligible locations", flush=True)
    chosen, audit = allocate(pools, counters, spec)
    for role, rows in chosen.items():
        save_json(args.raw / f"role-{role}.json", rows)
    record = {**audit, "source_spec_sha256": digest(args.source), "data_code_sha256": digest(Path(__file__)),
              "role_manifest_sha256": {role: digest(args.raw / f"role-{role}.json") for role in ROLES},
              "role_assignment_utc": datetime.now(timezone.utc).isoformat()}
    save_json(args.raw / "role-freeze.json", record)
    print(json.dumps(record, indent=2), flush=True)


def crop_image(image, row):
    x, y, box_w, box_h = row["bbox"]
    width, height = image.size
    if [width, height] != row["shape"]:
        raise ValueError("Actual image geometry differs from the frozen publisher metadata.")
    side = min(width, height, math.ceil(1.2 * max(box_w, box_h)))
    left = min(width - side, max(0, round(x + box_w / 2 - side / 2)))
    top = min(height - side, max(0, round(y + box_h / 2 - side / 2)))
    return image.crop((left, top, left + side, top + side))


def pixel_sha(image):
    tag = f"{image.mode}:{image.width}:{image.height}:".encode()
    hasher = hashlib.sha256(tag)
    for top in range(0, image.height, 256):
        strip = image.crop((0, top, image.width, min(top + 256, image.height)))
        hasher.update(strip.tobytes())
    return hasher.hexdigest()


def checked_rgb(image, row):
    if list(image.size) != row["shape"] or image.width * image.height > MAX_DECLARED_PIXELS:
        raise ValueError(f"Unexpected published image geometry for {row['source_id']}.")
    return image if image.mode == "RGB" else image.convert("RGB")


def download_item(raw, base, row):
    import requests
    from PIL import Image

    dest = raw / "jpeg" / (row["source_id"] + ".jpg")
    if dest.exists():
        data = dest.read_bytes()
        retrieved = 0
    else:
        if not hasattr(_SESSIONS, "http"):
            _SESSIONS.http = requests.Session()
        url = base + quote(row["key"], safe="/")
        for attempt in range(1, 5):
            try:
                with _SESSIONS.http.get(url, timeout=(12, 50)) as response:
                    response.raise_for_status()
                    data = response.content
                retrieved = attempt
                break
            except requests.RequestException as error:
                print(json.dumps({"event": "source_get_retry", "id": row["source_id"], "attempt": attempt,
                                  "error_type": type(error).__name__}), file=sys.stderr, flush=True)
                if attempt == 4:
                    raise
                time.sleep(attempt)
    with _DECODE_SLOTS, Image.open(BytesIO(data)) as source:
        image = checked_rgb(source, row)
        crop = crop_image(image, row)
        hashes = {"file_sha256": hashlib.sha256(data).hexdigest(), "full_rgb_sha256": pixel_sha(image),
                  "crop_rgb_sha256": pixel_sha(crop)}
    if retrieved:
        temp = dest.with_suffix(".part")
        temp.write_bytes(data)
        temp.replace(dest)
    return {"source_id": row["source_id"], "bytes": len(data), "http_attempt": retrieved, **hashes}


def download(args):
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = MAX_DECLARED_PIXELS
    spec = json_value(args.source)
    lock = json_value(args.raw / "role-freeze.json")
    if lock["source_spec_sha256"] != digest(args.source):
        raise ValueError("Source spec mismatch.")
    (args.raw / "jpeg").mkdir(exist_ok=True)
    roles = {}
    for role in ROLES:
        path = args.raw / f"role-{role}.json"
        if digest(path) != lock["role_manifest_sha256"][role]:
            raise ValueError(f"Altered role manifest: {role}")
        roles[role] = json_value(path)
    receipts = {}
    for role in ROLES:
        path = args.raw / f"images-{role}.json"
        if path.exists():
            raise FileExistsError(f"Acquisition already frozen for {role}: {path}")
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            rows = []
            for count, row in enumerate(executor.map(lambda r: download_item(args.raw, spec["base_url"], r), roles[role]), 1):
                rows.append(row)
                if count % 100 == 0 or count == len(roles[role]):
                    print(f"{role} {count}/{len(roles[role])} images verified", flush=True)
        receipts[role] = rows
    all_rows = [row for rows in receipts.values() for row in rows]
    for key in ("source_id", "file_sha256", "full_rgb_sha256", "crop_rgb_sha256"):
        if len({row[key] for row in all_rows}) != len(all_rows):
            raise ValueError(f"Duplicate integrity check failed for {key}.")
    for role, rows in receipts.items():
        save_json(args.raw / f"images-{role}.json", rows)
    save_json(args.raw / "images-freeze.json", {
        "role_freeze_sha256": digest(args.raw / "role-freeze.json"),
        "images_sha256": {role: digest(args.raw / f"images-{role}.json") for role in ROLES},
        "downloads": len(all_rows), "source_bytes": sum(row["bytes"] for row in all_rows),
        "retried_objects": sum(row["http_attempt"] > 1 for row in all_rows),
        "duplicate_images": 0, "finished_utc": datetime.now(timezone.utc).isoformat(),
    })


def augment_image(image, sample_id, view):
    import numpy as np
    from PIL import ImageOps

    if view == 0:
        return image
    if view == 1:
        return ImageOps.mirror(image)
    seed_bytes = hashlib.sha256(f"{AUGMENTATION_SEED}|{sample_id}|{view}|1".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "little"))
    width, height = image.size
    side = max(2, int(round(min(width, height) * rng.uniform(0.85, 1.0))))
    left = int(rng.integers(0, width - side + 1))
    top = int(rng.integers(0, height - side + 1))
    return image.crop((left, top, left + side, top + side))


def model_state_sha256(model):
    hasher = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        values = tensor.detach().cpu().contiguous()
        hasher.update(key.encode())
        hasher.update(str(tuple(values.shape)).encode())
        hasher.update(str(values.dtype).encode())
        hasher.update(memoryview(values.numpy()).cast("B"))
    return hasher.hexdigest()


def clip_components(args, spec):
    import open_clip
    import torch

    if digest(args.weights) != spec["checkpoint_sha256"]:
        raise ValueError("Unexpected frozen checkpoint.")
    if args.device == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("Expose just the allocated GPU through CUDA_VISIBLE_DEVICES.")
    name = "ViT-B-32-quickgelu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name=name, pretrained=str(args.weights), device="cpu", precision="fp32",
        force_quick_gelu=True, pretrained_hf=False, pretrained_image=False)
    if model_state_sha256(model) != spec["loaded_state_sha256"]:
        raise ValueError("Loaded state failed the historical CLIP identity check.")
    model.eval().requires_grad_(False).to(args.device)
    return model, preprocess, open_clip.get_tokenizer(name), open_clip.__version__


def encode(args):
    import os
    import PIL
    from PIL import Image
    import torch
    import torch.nn.functional as functional
    import torchvision

    Image.MAX_IMAGE_PIXELS = MAX_DECLARED_PIXELS
    execution = json_value(args.source.with_name("fmow-encoder-lock.json"))
    if (execution["source_spec_sha256"] != digest(args.source) or execution["device"] != args.device
            or execution["intraop_threads"] != args.threads or execution["batch"] != args.batch):
        raise ValueError("This encoder request differs from the final pre-score execution lock.")
    use_gpu = args.device == "cuda"
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    spec = json_value(args.source)
    role_lock = json_value(args.raw / "role-freeze.json")
    acquisition = json_value(args.raw / "images-freeze.json")
    if (role_lock["source_spec_sha256"] != digest(args.source)
            or acquisition["role_freeze_sha256"] != digest(args.raw / "role-freeze.json")):
        raise ValueError("Feature extraction received an unbound source or role manifest.")
    started = time.perf_counter()
    model, preprocess, tokenizer, clip_version = clip_components(args, spec)
    model_seconds = time.perf_counter() - started
    labels = [name.replace("_", " ") for name in spec["classes"]]
    prompts = [template.format(label) for label in labels for template in spec["templates"]]
    if use_gpu:
        torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode(), torch.autocast(args.device, dtype=torch.float16, enabled=use_gpu):
        texts = model.encode_text(tokenizer(prompts).to(args.device)).float().cpu()
    texts = functional.normalize(texts, dim=-1).reshape(len(labels), len(spec["templates"]), -1)
    texts = functional.normalize(texts.mean(dim=1), dim=-1)
    scale = float(model.logit_scale.detach().float().exp().clamp(max=100).cpu())
    if not torch.isfinite(texts).all() or not math.isfinite(scale):
        raise FloatingPointError("Invalid text features.")

    for role in args.roles:
        cache = args.raw / f"features-{role}.pt"
        if cache.exists():
            raise FileExistsError(cache)
        role_path = args.raw / f"role-{role}.json"
        image_path = args.raw / f"images-{role}.json"
        if (digest(role_path) != role_lock["role_manifest_sha256"][role]
                or digest(image_path) != acquisition["images_sha256"][role]):
            raise ValueError(f"Changed source image or role receipts for {role}.")
        records, images = json_value(role_path), json_value(image_path)
        versions = {r["source_id"]: r["file_sha256"] for r in images}
        views = 1 if role == "selection" else 3
        receipt = {"role": role, "batch": args.batch, "device": args.device, "cpu_threads": args.threads,
                   "device_precision": "autocast-float16" if use_gpu else "float32",
                   "gpu": torch.cuda.get_device_name() if use_gpu else None,
                   "visible_device": os.environ.get("CUDA_VISIBLE_DEVICES"), "model_load_s": model_seconds,
                   "torch": str(torch.__version__), "torch_cuda": torch.version.cuda, "open_clip": clip_version,
                   "torchvision": str(torchvision.__version__), "pillow": PIL.__version__,
                   "rows": len(records), "encoded_views": len(records) * views,
                   "role_manifest_sha256": digest(role_path), "image_receipt_sha256": digest(image_path)}
        if use_gpu:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        all_features = []
        image_batch = []
        for row in records:
            path = args.raw / "jpeg" / (row["source_id"] + ".jpg")
            if digest(path) != versions.get(row["source_id"]):
                raise ValueError("A downloaded source image changed.")
            with Image.open(path) as picture:
                canonical = crop_image(checked_rgb(picture, row), row)
            for view in range(views):
                image_batch.append(preprocess(augment_image(canonical, row["source_id"], view)))
                if len(image_batch) == args.batch:
                    all_features.append(encode_batch(model, image_batch, args.device))
                    image_batch.clear()
            if len(all_features) and len(all_features) % 40 == 0 and not image_batch:
                print(f"{role} encoded {len(all_features) * args.batch} views", flush=True)
        if image_batch:
            all_features.append(encode_batch(model, image_batch, args.device))
        features = torch.cat(all_features).reshape(len(records), views, -1)
        value = {"role": role, "ids": [r["source_id"] for r in records], "views": features,
                 "y": torch.tensor([spec["classes"].index(r["label"]) for r in records]),
                 "classes": spec["classes"], "text_features": texts, "logit_scale": scale}
        if role == "test":
            value["groups"] = [r["country"] for r in records]
        dest = cache.with_suffix(".part")
        torch.save(value, dest)
        dest.replace(cache)
        receipt.update(encode_wall_s=time.perf_counter() - start,
                       peak_gpu_allocated_bytes=int(torch.cuda.max_memory_allocated()) if use_gpu else 0,
                       finished_utc=datetime.now(timezone.utc).isoformat(), cache_sha256=digest(cache))
        save_json(args.raw / f"feature-{role}.json", receipt)
        print(json.dumps(receipt), flush=True)


def encode_batch(model, images, device):
    import torch
    import torch.nn.functional as functional

    with torch.inference_mode(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        result = model.encode_image(torch.stack(images).to(device)).float()
    result = functional.normalize(result, dim=-1).cpu().half()
    if not torch.isfinite(result).all() or not (result.float().norm(dim=1) > 0).all():
        raise FloatingPointError("Invalid frozen image descriptor.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "download", "encode"))
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--protocol", type=Path, default=HERE.parent / "finalization" / "PROTOCOL_LOCK.md")
    parser.add_argument("--iso", type=Path, default=Path("/usr/share/iso-codes/json/iso_3166-1.json"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--roles", nargs="+", choices=ROLES)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    if args.action == "encode" and (not args.roles or not args.weights):
        parser.error("Encoding requires explicit roles and checkpoint.")
    {"prepare": prepare, "download": download, "encode": encode}[args.action](args)


if __name__ == "__main__":
    main()
