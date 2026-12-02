"""Configuration, provenance, atomic outputs, and honest timing utilities."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import tempfile
import time

import numpy as np
import torch
import yaml


def deep_merge(base: dict, update: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: str | Path, _seen: tuple = ()) -> dict:
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"Circular config inheritance: {path}")
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    parent = config.pop("extends", None)
    if parent:
        config = deep_merge(load_config(path.parent / parent, _seen + (path,)), config)
    cluster_root = os.environ.get("SCI_CLUSTER_ROOT")
    datasets_root = os.environ.get("SCI_DATASETS_ROOT")
    pretrained_root = os.environ.get("SCI_PRETRAINED_ROOT")
    if datasets_root or cluster_root:
        config.setdefault("paths", {})["data_root"] = str(
            Path(datasets_root) if datasets_root else Path(cluster_root) / "datasets")
    if pretrained_root or cluster_root:
        root = Path(pretrained_root) if pretrained_root else Path(cluster_root) / "pretrained"
        config.setdefault("model", {})["cache_dir"] = str(root / "clip_vit_b32_openai")
    return config


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def fingerprint(value: dict) -> str:
    return hashlib.sha256(json.dumps(jsonable(value), sort_keys=True,
                                     ensure_ascii=False).encode()).hexdigest()


def source_digest() -> str:
    root = Path(__file__).parent
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        h.update(str(path.relative_to(root)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def atomic_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(jsonable(value), handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def atomic_torch_save(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic, warn_only=False)


def resolve_device(value: str) -> torch.device:
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Use --device cpu for the real smoke test.")
    if device.type not in {"cuda", "cpu"}:
        raise ValueError("Supported devices are cpu and cuda:N.")
    return device


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.time() >= deadline:
        raise TimeoutError("Declared computation budget reached. Completed caches/checkpoints are retained; report is incomplete.")


def environment_info() -> dict:
    versions = {}
    for name in ["torch", "torchvision", "open-clip-torch", "numpy", "scipy",
                 "scikit-learn", "matplotlib", "pandas", "PyYAML", "Pillow"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": versions, "cuda_available": torch.cuda.is_available(),
            "torch_cuda": torch.version.cuda,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}


class StageTimer:
    """CUDA synchronized wall time and allocator peaks; not whole-system power."""
    def __init__(self, device: torch.device):
        self.device = device
        self.metrics = {}

    def __enter__(self):
        sync(self.device)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        sync(self.device)
        self.metrics = {
            "wall_seconds": time.perf_counter() - self.start,
            "peak_allocated_mib": (torch.cuda.max_memory_allocated(self.device) / 2**20
                                   if self.device.type == "cuda" else None),
            "peak_reserved_mib": (torch.cuda.max_memory_reserved(self.device) / 2**20
                                  if self.device.type == "cuda" else None),
            "device": str(self.device), "completed": exc_type is None,
        }


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dataset", choices=["eurosat", "cifar100"])
    parser.add_argument("--data-root")
    parser.add_argument("--cache-root")
    parser.add_argument("--output-root")
    return parser


def apply_path_overrides(config: dict, args) -> dict:
    result = copy.deepcopy(config)
    for name in ["data_root", "cache_root", "output_root"]:
        value = getattr(args, name, None)
        if value:
            result.setdefault("paths", {})[name] = value
    return result
