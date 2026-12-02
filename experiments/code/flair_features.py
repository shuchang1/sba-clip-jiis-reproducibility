"""Acquire and encode only the frozen IGN role manifests."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import os
from pathlib import Path
import struct
import time
import zipfile
import zlib

from flair_data import bind
from fmow_data import augment_image, clip_components, digest, encode_batch, json_value, save_json

CLASSES = {"building": 1, "water": 5, "coniferous": 6, "deciduous": 7,
           "herbaceous vegetation": 10, "agricultural land": 11}
ROLES = ("support", "selection", "test")
MAX_METADATA_GAP_M = 102.4


def bytes_hash(value):
    return hashlib.sha256(value).hexdigest()


def zip_members(job):
    spec, name, rows = job
    with bind(spec, "official", name) as remote, zipfile.ZipFile(remote) as archive:
        return {r["id"]: (archive.getinfo(f"aerial/{r['zone']}/{r['id']}.tif"),
                          archive.getinfo(f"labels/{r['zone']}/MSK_{r['id'][4:]}.tif"))
                for r in rows}


def read_member(remote, member):
    if member.flag_bits & 1 or member.file_size > 10_000_000:
        raise ValueError("Unsupported original archive member.")
    start = member.header_offset
    header_and_payload = remote.fetch(start, min(remote.size, start + member.compress_size + 1024))
    if header_and_payload[:4] != b"PK\x03\x04":
        raise ValueError("Damaged remote ZIP header.")
    flags, method = struct.unpack_from("<HH", header_and_payload, 6)
    name_length, extra_length = struct.unpack_from("<HH", header_and_payload, 26)
    if flags & 1 or method != member.compress_type:
        raise ValueError("ZIP local header disagrees with publisher index.")
    name = header_and_payload[30:30 + name_length].decode("utf-8")
    if name != member.filename:
        raise ValueError("ZIP local member identity mismatch.")
    offset = 30 + name_length + extra_length
    compressed = header_and_payload[offset:offset + member.compress_size]
    if len(compressed) != member.compress_size:
        compressed = remote.fetch(start + offset, start + offset + member.compress_size)
    if method == zipfile.ZIP_DEFLATED:
        result = zlib.decompress(compressed, -15)
    elif method == zipfile.ZIP_STORED:
        result = compressed
    else:
        raise ValueError(f"Unknown IGN ZIP compression {method}")
    if len(result) != member.file_size or (zlib.crc32(result) & 0xffffffff) != member.CRC:
        raise ValueError("Publisher ZIP length or checksum failure.")
    return result


def tif_pixels(data):
    import tifffile

    with tifffile.TiffFile(io.BytesIO(data)) as tif:
        page = tif.pages[0]
        origin = page.tags["ModelTiepointTag"].value[3:5]
        scale = page.tags["ModelPixelScaleTag"].value[:2]
        center = (origin[0] + scale[0] * 256, origin[1] - scale[1] * 256)
        return page.asarray(), center


def acquire_patch(job):
    import numpy as np

    run, spec, row, image_info, mask_info = job
    dest = run / "pixels" / (row["id"] + ".npz")
    receipt = dest.with_suffix(".json")
    if receipt.exists():
        record = json_value(receipt)
        if record["data_sha256"] != digest(dest) or record["archive"] != row["archive"]:
            raise ValueError("An existing patch checkpoint changed.")
        if "verified_tif_center" in record:
            return record
    with bind(spec, "official", row["archive"]) as remote:
        rgb_tif = read_member(remote, image_info)
        mask_tif = read_member(remote, mask_info)
    rgb, center = tif_pixels(rgb_tif)
    mask, mask_center = tif_pixels(mask_tif)
    centroid_m = float(np.linalg.norm(np.array(center) - row["xy"]))
    if (rgb.shape != (512, 512, 5) or mask.shape != (512, 512)
            or rgb.dtype != np.uint8 or mask.dtype != np.uint8
            or centroid_m > MAX_METADATA_GAP_M or mask_center != center):
        raise ValueError(f"Invalid official geometry for {row['id']} (centroid gap {centroid_m:.3f} m).")
    rgb = np.ascontiguousarray(rgb[:, :, :3])
    fraction = float((mask == CLASSES[row["label"]]).mean())
    if abs(fraction - row["dominance"]) > 1e-8 or fraction < spec["min_fraction"]:
        raise ValueError(f"Official mask disagrees with the label index for {row['id']}: {fraction} vs {row['dominance']}.")
    part = dest.with_suffix(".part")
    with part.open("wb") as output:
        np.savez_compressed(output, rgb=rgb, mask=mask)
    part.replace(dest)
    record = {"id": row["id"], "archive": row["archive"], "data_sha256": digest(dest),
              "rgb_tif_sha256": bytes_hash(rgb_tif), "mask_tif_sha256": bytes_hash(mask_tif),
              "pixel_rgb_sha256": bytes_hash(rgb.tobytes()), "canonical_fraction": fraction,
              "metadata_centroid_gap_m": centroid_m, "verified_tif_center": list(center)}
    part = receipt.with_suffix(".receipt.part")
    save_json(part, record)
    part.replace(receipt)
    return record


def locked_roles(args, spec):
    locks = json_value(args.run / "flair-role-receipt.json")
    if locks["source_spec_sha256"] != digest(args.source):
        raise ValueError("A different IGN source plan selected these role manifests.")
    for role in args.roles:
        if locks["role_hashes"][role] != digest(args.run / f"role-{role}.json"):
            raise ValueError("A frozen geographic role changed.")
    if "test" in args.roles:
        decision = json_value(args.run / "flair-confirmation-lock.json")
        if decision["role_receipt_sha256"] != digest(args.run / "flair-role-receipt.json"):
            raise ValueError("Held-out pixels require the matching frozen inference design.")
    return {role: json_value(args.run / f"role-{role}.json") for role in args.roles}


def acquire(args, spec):
    from scipy.spatial import cKDTree

    roles = locked_roles(args, spec)
    (args.run / "pixels").mkdir(exist_ok=True)
    for role, rows in roles.items():
        if (args.run / f"acquisition-{role}.json").exists():
            raise FileExistsError(f"Complete acquisition already exists for {role}.")
        by_archive = {}
        for row in rows:
            checkpoint = args.run / "pixels" / (row["id"] + ".json")
            if not checkpoint.exists() or "verified_tif_center" not in json_value(checkpoint):
                by_archive.setdefault(row["archive"], []).append(row)
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            entries = {key: val for part in workers.map(zip_members, (
                (spec, name, elements) for name, elements in by_archive.items())) for key, val in part.items()}
            jobs = ((args.run, spec, row, *entries.get(row["id"], (None, None))) for row in rows)
            records = []
            for i, item in enumerate(workers.map(acquire_patch, jobs), 1):
                records.append(item)
                if i % 30 == 0 or i == len(rows):
                    print(f"{role} acquired {i}/{len(rows)} original image and mask pairs", flush=True)
        xy = [r["verified_tif_center"] for r in records]
        actual_minimum = float(cKDTree(xy).query(xy, k=2)[0][:, 1].min())
        if actual_minimum < 200 or any(
            f"{int(x // spec['grid_m'])}_{int(y // spec['grid_m'])}" != row["group"]
            for (x, y), row in zip(xy, rows, strict=True)):
            raise ValueError("Original GeoTIFF centers violate the geographic allocation.")
        previous = []
        across = {}
        for earlier in ROLES:
            path = args.run / f"acquisition-{earlier}.json"
            if path.exists():
                other = json_value(path)["records"]
                previous.extend(other)
                across[earlier] = float(cKDTree(xy).query(
                    [r["verified_tif_center"] for r in other])[0].min())
                if across[earlier] < 2 * spec["halo_m"]:
                    raise ValueError("Original GeoTIFF centers violate cross-role spacing.")
        ids = [r["id"] for r in previous + records]
        hashes = [r["pixel_rgb_sha256"] for r in previous + records]
        if len(set(ids)) != len(ids) or len(set(hashes)) != len(hashes):
            raise ValueError("Duplicate patch ID or decoded RGB across acquired roles.")
        save_json(args.run / f"acquisition-{role}.json", {
            "role_manifest_sha256": digest(args.run / f"role-{role}.json"), "records": records,
            "actual_within_role_min_m": actual_minimum, "actual_cross_role_min_m": across,
            "max_metadata_gap_m": max(r["metadata_centroid_gap_m"] for r in records)})


def encode(args, spec):
    import numpy as np
    import PIL
    from PIL import Image
    import torch
    import torch.nn.functional as F
    import torchvision

    roles = locked_roles(args, spec)
    if "test" in roles and not (args.run / "flair-heads-receipt.json").exists():
        raise ValueError("Held-out encoding requires frozen fitted heads.")
    execution = json_value(args.run / "flair-encoder-lock.json")
    observed = {"device": args.device, "threads": args.threads, "batch": args.batch,
                "visible_device": os.environ.get("CUDA_VISIBLE_DEVICES"), "torch": str(torch.__version__),
                "torchvision": str(torchvision.__version__), "pillow": PIL.__version__,
                "source_spec_sha256": digest(args.source)}
    if any(execution.get(k) != val for k, val in observed.items()):
        raise ValueError(f"Encoder execution changed: {observed}")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    model, preprocess, tokenizer, clip_version = clip_components(args, spec)
    if execution["open_clip"] != clip_version:
        raise ValueError("Unexpected OpenCLIP release.")
    class_names = list(spec["labels"])
    prompts = [template.format(spec["labels"][name]) for name in class_names for template in spec["templates"]]
    gpu = args.device == "cuda"
    with torch.inference_mode(), torch.autocast(args.device, dtype=torch.float16, enabled=gpu):
        texts = model.encode_text(tokenizer(prompts).to(args.device)).float().cpu()
    texts = F.normalize(texts, dim=-1).reshape(len(class_names), len(spec["templates"]), -1)
    texts = F.normalize(texts.mean(1), dim=-1)
    scale = float(model.logit_scale.detach().float().exp().clamp(max=100).cpu())
    for role, rows in roles.items():
        dest = args.run / f"features-{role}.pt"
        if dest.exists():
            raise FileExistsError(dest)
        acquisition = args.run / f"acquisition-{role}.json"
        got = json_value(acquisition)
        if got["role_manifest_sha256"] != digest(args.run / f"role-{role}.json"):
            raise ValueError("Acquisition does not match the locked role.")
        records = {r["id"]: r for r in got["records"]}
        before = time.perf_counter()
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        batch, features, crop_match = [], [], []
        n_view = 1 if role == "selection" else 3
        for row in rows:
            name = row["id"]
            path = args.run / "pixels" / (name + ".npz")
            if digest(path) != records[name]["data_sha256"]:
                raise ValueError("Pixel cache differs from acquisition.")
            with np.load(path, allow_pickle=False) as raw:
                image = Image.fromarray(raw["rgb"])
                if role == "test":
                    crop_mask = np.asarray(augment_image(Image.fromarray(raw["mask"]), name, 2))
                    crop_match.append(float((crop_mask == CLASSES[row["label"]]).mean()) >= spec["min_fraction"])
            for view in range(n_view):
                batch.append(preprocess(augment_image(image, name, view)))
                if len(batch) == args.batch:
                    features.append(encode_batch(model, batch, args.device))
                    batch.clear()
        if batch:
            features.append(encode_batch(model, batch, args.device))
        result = {"role": role, "ids": [r["id"] for r in rows], "classes": class_names,
                  "views": torch.cat(features).reshape(len(rows), n_view, -1),
                  "y": torch.tensor([class_names.index(r["label"]) for r in rows]),
                  "text_features": texts, "logit_scale": scale}
        if role == "test":
            result.update(groups=[r["group"] for r in rows], crop_preserves_label=crop_match)
        temporary = dest.with_suffix(".part")
        torch.save(result, temporary)
        temporary.replace(dest)
        receipt = {"role": role, "precision": execution["precision"], "feature_sha256": digest(dest),
                   "encoder_lock_sha256": digest(args.run / "flair-encoder-lock.json"),
                   "acquisition_sha256": digest(acquisition), "rows": len(rows), "descriptors": len(rows) * n_view,
                   "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated() if gpu else 0,
                   "encoding_wall_s": time.perf_counter() - before}
        save_json(args.run / f"feature-{role}.json", receipt)
        print(receipt, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acquire", "encode"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--roles", choices=ROLES, nargs="+", required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    action = acquire if args.action == "acquire" else encode
    action(args, json_value(args.source))


if __name__ == "__main__":
    main()
