"""Verify and unpack the study's GitHub Release assets into the experiment directory."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
import zipfile

EXPERIMENTS = Path(__file__).resolve().parents[1]
ROSTER = EXPERIMENTS.parent / "reproduction" / "assets.json"


def sha256(stream, output=None):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
        if output is not None:
            output.write(block)
    return digest.hexdigest()


def check_path(name):
    path = PurePosixPath(name)
    if path.is_absolute() or "\\" in name or ".." in path.parts or name != path.as_posix() or not path.parts:
        raise ValueError(f"Unsafe member path {name!r}")
    return path


def read_entries(archive, role):
    manifest_name = f"{role}.manifest.json"
    manifest = json.loads(archive.read(manifest_name))
    if manifest["schema"] != 1 or manifest["unpack_into"] != "experiments/":
        raise ValueError(f"Unsupported {role} archive")
    entries = manifest["files"]
    names = {entry["path"] for entry in entries}
    if len(names) != len(entries) or len(archive.namelist()) != len(entries) + 1:
        raise ValueError(f"Duplicate or unexpected members in {role} archive")
    if set(archive.namelist()) != names | {manifest_name}:
        raise ValueError(f"The manifest does not cover the {role} archive")
    for entry in entries:
        name = entry["path"]
        check_path(name)
        if archive.getinfo(name).file_size != entry["bytes"]:
            raise ValueError(f"Size mismatch for {name}")
    return entries


def unpack(archive, entry):
    name = entry["path"]
    target = EXPERIMENTS.joinpath(*check_path(name).parts)
    if not target.resolve().is_relative_to(EXPERIMENTS) or target.is_symlink():
        raise ValueError(f"Unsafe output path {target}")
    if target.exists():
        with target.open("rb") as current:
            if sha256(current) != entry["sha256"]:
                raise ValueError(f"Existing file differs from {name}: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
            tmp = Path(output.name)
            with archive.open(name) as source:
                if sha256(source, output) != entry["sha256"]:
                    raise ValueError(f"Checksum mismatch for {name}")
        tmp.replace(target)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing downloaded Release ZIPs.")
    parser.add_argument("--role", action="append", choices=("reproduction-data", "checkpoints"),
                        help="Process the named role. The default processes every asset.")
    parser.add_argument("--verify-only", action="store_true", help="Check all archives without writing files.")
    args = parser.parse_args()
    assets = json.loads(ROSTER.read_text())["assets"]
    if args.role and (set(args.role) - {item["role"] for item in assets}):
        parser.error("The requested role is absent from this release")
    for item in assets:
        role = item["role"]
        if args.role and role not in args.role:
            continue
        file = args.directory / item["filename"]
        with file.open("rb") as raw:
            if file.stat().st_size != item["bytes"] or sha256(raw) != item["sha256"]:
                raise ValueError(f"Release checksum mismatch for {file.name}")
        with zipfile.ZipFile(file) as archive:
            entries = read_entries(archive, role)
            if len(entries) != item["entries"]:
                raise ValueError(f"Release entry count mismatch for {file.name}")
            for entry in entries:
                if args.verify_only:
                    with archive.open(entry["path"]) as source:
                        if sha256(source) != entry["sha256"]:
                            raise ValueError(f"Checksum mismatch for {entry['path']}")
                else:
                    unpack(archive, entry)
        print(f"{file.name}: verified {len(entries)} files")


if __name__ == "__main__":
    main()
