"""Acquire guarded public NAIP windows and encode separately sealed feature roles."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from threading import Lock
import time
from urllib.parse import urlsplit

import numpy as np
from PIL import Image

from fmow_data import augment_image, clip_components, digest, encode_batch, json_value, save_json
from naip_source import ROLES, request


class PublicAssetGrant:
    def __init__(self):
        self.cache = {}
        self.guard = Lock()

    def for_asset(self, asset):
        from urllib.parse import urlunsplit

        uri = urlsplit(asset)
        account = uri.hostname.split(".", 1)[0]
        container = uri.path.split("/", 2)[1]
        key = (account, container)
        with self.guard:
            known = self.cache.get(key)
            if known is None or (known[1] - datetime.now(timezone.utc)).total_seconds() < 300:
                api = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{account}/{container}"
                grant = request(api, timeout=30).json()
                expires = datetime.fromisoformat(grant["msft:expiry"].replace("Z", "+00:00"))
                known = self.cache[key] = (grant["token"].lstrip("?"), expires)
        return urlunsplit((uri.scheme, uri.netloc, uri.path, known[0], ""))


def bound_roles(args):
    locks = json_value(args.run / "naip-role-receipt.json")
    protocol = json_value(args.run / "naip-confirmation-lock.json")
    if (locks["source_sha256"] != digest(args.source)
            or protocol["role_receipt_sha256"] != digest(args.run / "naip-role-receipt.json")):
        raise ValueError("The NAIP roles are outside the frozen confirmation design.")
    paths = {role: args.run / f"role-{role}.json" for role in args.roles}
    if any(digest(path) != locks["role_sha256"][role] for role, path in paths.items()):
        raise ValueError("A sealed NAIP role was altered.")
    if ("test" in paths and args.action == "encode"
            and not (args.run / "naip-heads-receipt.json").exists()):
        raise ValueError("Seal every fitted head before encoding any test imagery.")
    return {role: json_value(path) for role,path in paths.items()}


def local_file(run, patch):
    return run / "pixels" / (patch["source_id"] + ".npy")


def read_rgb(signed, row, width):
    import rasterio
    from pyproj import Transformer
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds

    in_crs = f"EPSG:{row['epsg']}"
    converter = Transformer.from_crs("EPSG:4326", in_crs, always_xy=True)
    x, y = converter.transform(*row["lon_lat"])
    half = width / 2.0
    try:
        # Use HTTP byte ranges and omit sidecar directory and metadata requests.
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="45",
                          GDAL_HTTP_MAX_RETRY="2", GDAL_HTTP_RETRY_DELAY="1",
                          CPL_VSIL_CURL_CHUNK_SIZE="16384", CPL_LOG_ERRORS="OFF"):
            with rasterio.open(signed) as source:
                if str(source.crs) != in_crs or source.count < 3:
                    raise ValueError("NAIP metadata do not match the source raster.")
                if [c.name for c in source.colorinterp[:3]] != ["red", "green", "blue"]:
                    raise ValueError("The first NAIP source bands are not explicitly RGB.")
                if abs(source.res[0] - row["gsd"]) > 0.015 or source.dtypes[:3] != ("uint8",)*3:
                    raise ValueError("NAIP sampling resolution or representation changed.")
                w = from_bounds(x-half, y-half, x+half, y+half, transform=source.transform)
                if (w.row_off < 0 or w.col_off < 0 or w.row_off+w.height > source.height
                        or w.col_off+w.width > source.width):
                    raise ValueError("The sealed NAIP context intersects an image edge.")
                result = source.read((1,2,3), window=w, out_shape=(3,224,224),
                                     resampling=Resampling.bilinear, masked=True)
    except rasterio.errors.RasterioIOError:
        raise OSError(f"NAIP RGB read failed for public item {row['catalog_id']}.") from None
    if result.shape != (3,224,224) or np.ma.is_masked(result):
        raise ValueError("The imagery window has an incomplete RGB footprint.")
    return np.ascontiguousarray(np.moveaxis(result.data,0,-1))


def acquire_patch(run, spec, grants, row):
    path = local_file(run, row)
    marker = path.with_suffix(".json")
    if marker.exists():
        old = json_value(marker)
        if old["catalog_id"] != row["catalog_id"] or old["npy_sha256"] != digest(path):
            raise ValueError("An existing imagery checkpoint cannot be reused.")
        return old
    for attempt in range(3):
        try:
            signed = grants.for_asset(row["asset"])
            with request(signed, headers={"Range": "bytes=0-0"}, timeout=35, stream=True) as boundary:
                etag = boundary.headers.get("ETag")
                bounds = boundary.headers.get("Content-Range", "")
                if boundary.status_code != 206 or not etag or not bounds.startswith("bytes 0-0/"):
                    raise ValueError("The NAIP raster cannot be bound as a byte-range asset.")
            picture = read_rgb(signed, row, spec["context_m"])
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(attempt+1)
    temporary = path.with_suffix(".part")
    with temporary.open("wb") as buffer:
        np.save(buffer, picture, allow_pickle=False)
    temporary.replace(path)
    out = {"source_id": row["source_id"], "catalog_id": row["catalog_id"], "asset_etag": etag,
           "asset_bytes": int(bounds.rsplit("/",1)[1]), "npy_sha256": digest(path),
           "rgb_sha256": hashlib.sha256(picture.tobytes()).hexdigest()}
    save_json(marker, out)
    return out


def acquire(args, spec):
    roles = bound_roles(args)
    grants = PublicAssetGrant()
    (args.run/"pixels").mkdir(exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        for role, rows in roles.items():
            out = args.run / f"acquisition-{role}.json"
            if out.exists():
                saved = json_value(out)
                if saved["role_sha256"] != digest(args.run/f"role-{role}.json"):
                    raise ValueError("A sealed acquisition was built from a different role.")
                continue
            confirmed = []
            for i, record in enumerate(pool.map(lambda row: acquire_patch(args.run, spec, grants, row), rows), 1):
                confirmed.append(record)
                if i % 50 == 0 or i == len(rows):
                    print(f"{role} {i}/{len(rows)} matching NAIP windows", flush=True)
            previous = [row for key in ROLES
                        if (args.run/f"acquisition-{key}.json").exists()
                        for row in json_value(args.run/f"acquisition-{key}.json")["patches"]]
            for attribute in ("catalog_id","source_id","rgb_sha256"):
                unique = {r[attribute] for r in confirmed + previous}
                if len(unique) != len(confirmed)+len(previous):
                    raise ValueError(f"Duplicate source geometry, asset or decoded RGB: {attribute}.")
            save_json(out, {"role_sha256": digest(args.run/f"role-{role}.json"), "patches": confirmed})


def encode(args, spec):
    import PIL
    import torch
    import torch.nn.functional as F
    import torchvision

    roles = bound_roles(args)
    freeze = args.run/"naip-encoder-lock.json"
    config = json_value(freeze)
    actual = {"source_sha256": digest(args.source), "device": args.device, "batch": args.batch,
              "threads": args.threads, "torch": str(torch.__version__),
              "torchvision": str(torchvision.__version__), "Pillow": PIL.__version__,
              "visible_device": os.environ.get("CUDA_VISIBLE_DEVICES")}
    if any(config[k] != value for k,value in actual.items()):
        raise ValueError("Encoder environment does not match the role lock.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    model, preprocess, tokenize, openclip = clip_components(args, spec)
    if openclip != config["open_clip"]:
        raise ValueError("OpenCLIP release differs from the lock.")
    gpu = args.device == "cuda"
    labels = list(spec["classes"])
    with torch.inference_mode(), torch.autocast(args.device, dtype=torch.float16, enabled=gpu):
        prompts = [template.format(label) for label in labels for template in spec["templates"]]
        text = model.encode_text(tokenize(prompts).to(args.device)).float().cpu()
    text = F.normalize(F.normalize(text, dim=-1).reshape(len(labels), len(spec["templates"]),-1).mean(1), dim=-1)
    scale = float(model.logit_scale.detach().float().exp().clamp(max=100).cpu())
    for role, rows in roles.items():
        destination = args.run / f"features-{role}.pt"
        if destination.exists():
            raise FileExistsError(destination)
        acquisition = args.run/f"acquisition-{role}.json"
        saved = json_value(acquisition)
        if saved["role_sha256"] != digest(args.run/f"role-{role}.json"):
            raise ValueError("The actual imagery differs from the assigned role.")
        patch_by_id = {r["source_id"]: r for r in saved["patches"]}
        before = time.perf_counter()
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        n_view = 1 if role == "selection" else 3
        block, features = [], []
        for row in rows:
            identity = row["source_id"]
            path = local_file(args.run,row)
            if patch_by_id[identity]["npy_sha256"] != digest(path):
                raise ValueError("A source image was altered after acquisition.")
            image = Image.fromarray(np.load(path, allow_pickle=False))
            for view in range(n_view):
                block.append(preprocess(augment_image(image, identity, view)))
                if len(block) == args.batch:
                    features.append(encode_batch(model, block, args.device))
                    block.clear()
        if block:
            features.append(encode_batch(model, block, args.device))
        output = {"role": role, "ids": [r["source_id"] for r in rows], "classes": labels,
                  "views": torch.cat(features).reshape(len(rows),n_view,-1),
                  "y": torch.tensor([labels.index(r["label"]) for r in rows]),
                  "text_features": text, "logit_scale": scale}
        if role == "test":
            output.update(groups=[r["group"] for r in rows], states=[r["state"] for r in rows])
        temp = destination.with_suffix(".part")
        torch.save(output,temp)
        temp.replace(destination)
        receipt = {"role": role, "rows": len(rows), "descriptors": len(rows)*n_view,
                   "feature_sha256": digest(destination), "acquisition_sha256": digest(acquisition),
                   "encoder_sha256": digest(freeze), "wall_s": time.perf_counter()-before,
                   "device": args.device, "dtype": str(output["views"].dtype),
                   "peak_gpu_bytes": torch.cuda.max_memory_allocated() if gpu else 0}
        save_json(args.run/f"feature-{role}.json",receipt)
        print(json.dumps(receipt),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acquire","encode"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--roles", choices=ROLES, nargs="+", required=True)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    dispatch = acquire if args.action=="acquire" else encode
    dispatch(args, json_value(args.source))
