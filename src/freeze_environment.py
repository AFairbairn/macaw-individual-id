#!/usr/bin/env python
"""
freeze_environment.py

PURPOSE
    Record the installed packages and the model weight files of one
    environment, and check a later environment against that record. A model
    weight file can change upstream while its version stays the same, and the
    md5 of each file shows that change.

    The authors run 'freeze' once, on the machine that produced the published
    results, after stage 1 has produced every embedding. run_all.sh runs
    'verify' before every run.

USAGE
    Run each profile with its own interpreter:
        .venv-extraction/bin/python src/freeze_environment.py freeze --profile extraction
        .venv-analysis/bin/python   src/freeze_environment.py freeze --profile analysis

        python src/freeze_environment.py verify --profile analysis

INPUT
    The packages of the interpreter that runs this script.
    The model weight files, for the extraction profile.
    environment.lock/<profile>/, in verify mode.

OUTPUT
    environment.lock/<profile>/packages.txt        Every package and its version.
    environment.lock/<profile>/platform.json       Python, OS, CUDA, env_hash.
    environment.lock/extraction/model_weights.csv  The md5 of every weight file.

    Only stage 1 reads model weights, so only the extraction profile records them.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import common

ROOT = common.ROOT
LOCK_ROOT = ROOT / "environment.lock"

PROFILES = ["extraction", "analysis"]

WEIGHTS_PROFILE = "extraction"


def lock_dir(profile):
    """Return the directory that holds the record of one profile."""
    return LOCK_ROOT / profile


# A weight file is found by its suffix and its size. A smaller file is a
# config file or a tokenizer.
WEIGHT_SUFFIXES = {
    ".pt",
    ".pth",
    ".ckpt",
    ".bin",
    ".safetensors",
    ".tflite",
    ".pb",
    ".h5",
    ".onnx",
    ".keras",
}
MIN_WEIGHT_BYTES = 100_000


def md5_of(path):
    """Return the md5 checksum of one file as a hexadecimal string."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


installed_packages = common.installed_packages
env_hash = common.env_hash


def weight_search_paths():
    """Return the cache directories of bacpipe and its libraries that exist.

    The directories come from the variables that the libraries read, so a cache
    moved to another disk is found.
    """
    home = Path.home()
    cache = Path(os.environ.get("XDG_CACHE_HOME", home / ".cache"))

    candidates = [
        Path(
            os.environ.get(
                "HUGGINGFACE_HUB_CACHE", os.environ.get("HF_HOME", cache / "huggingface")
            )
        ),
        Path(os.environ.get("TORCH_HOME", cache / "torch")),
        cache / "kagglehub",
        cache / "tfhub_modules",
        Path(os.environ.get("KERAS_HOME", home / ".keras")),
        ROOT / "bacpipe" / "model_checkpoints",
    ]

    try:
        import bacpipe  # noqa: F401

        candidates.append(Path(bacpipe.__file__).parent)
    except Exception as error:
        print(
            f"  bacpipe did not import, so its directory is not searched. "
            f"{type(error).__name__}: {error}"
        )

    return [p for p in candidates if p.exists()]


def find_weight_files():
    """Return every weight file with its size and md5, with paths relative to home."""
    rows = []
    for base in weight_search_paths():
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() not in WEIGHT_SUFFIXES:
                continue
            if path.stat().st_size < MIN_WEIGHT_BYTES:
                continue
            try:
                relative = path.relative_to(Path.home()).as_posix()
            except ValueError:
                relative = path.as_posix()
            rows.append({"path": relative, "bytes": path.stat().st_size, "md5": md5_of(path)})
    return sorted(rows, key=lambda r: r["path"])


def platform_record():
    """Return the Python, OS, torch, CUDA and numpy versions, and env_hash."""
    record = {
        "env_hash": env_hash(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    try:
        import torch

        record["torch"] = torch.__version__
        record["cuda_available"] = bool(torch.cuda.is_available())
        record["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            record["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        record["torch"] = None
    try:
        import numpy

        record["numpy"] = numpy.__version__
    except Exception:
        record["numpy"] = None
    return record


def do_freeze(profile):
    """Write the environment of one profile to its lock directory."""
    directory = lock_dir(profile)
    directory.mkdir(parents=True, exist_ok=True)

    packages = installed_packages()
    (directory / "packages.txt").write_text("\n".join(packages) + "\n")

    record = platform_record()
    (directory / "platform.json").write_text(json.dumps(record, indent=2) + "\n")

    print(f"Wrote {directory}")
    print(f"  packages.txt        {len(packages)} packages")
    print(f"  platform.json       env_hash {record['env_hash'][:12]}, {record['platform']}")

    if profile != WEIGHTS_PROFILE:
        return

    weights = find_weight_files()
    with open(directory / "model_weights.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "md5"])
        writer.writeheader()
        writer.writerows(weights)
    print(f"  model_weights.csv   {len(weights)} weight files")

    if not weights:
        print()
        print("  Warning: no weight file was found.")
        print("  Run this after stage 1 has produced the embeddings, so that")
        print("  every recorded checksum describes a file that works.")


def do_verify(profile, strict, missing_weights_ok=False):
    """Compare the running environment with the record of one profile.

    Return 0 when they match and 1 when they do not. With missing_weights_ok,
    an absent weight file is listed but is not a difference, because stage 1
    downloads it.
    """
    directory = lock_dir(profile)
    packages_file = directory / "packages.txt"
    weights_file = directory / "model_weights.csv"

    if not packages_file.exists():
        print(f"No record found at {directory}.")
        print(f"Create one with: python src/freeze_environment.py freeze --profile {profile}")
        return 1 if strict else 0

    problems = []

    def as_mapping(lines):
        """Turn 'name==version' lines into a name to version mapping."""
        out = {}
        for line in lines:
            if "==" in line:
                name, version = line.split("==", 1)
                out[name.strip()] = version.strip()
        return out

    recorded = as_mapping(packages_file.read_text(encoding="utf-8").splitlines())
    current = as_mapping(installed_packages())

    version_changed = sorted(
        (name, recorded[name], current[name])
        for name in recorded.keys() & current.keys()
        if recorded[name] != current[name]
    )
    only_recorded = sorted(recorded.keys() - current.keys())
    only_current = sorted(current.keys() - recorded.keys())

    if version_changed or only_recorded or only_current:
        total = len(version_changed) + len(only_recorded) + len(only_current)
        problems.append(f"{total} package difference(s)")
        print("PACKAGE DIFFERENCES")
        for name, was, now in version_changed[:20]:
            print(f"  [version ] {name}: recorded {was}, found {now}")
        for name in only_recorded[:10]:
            print(f"  [absent  ] {name}=={recorded[name]}")
        for name in only_current[:10]:
            print(f"  [added   ] {name}=={current[name]}")
        print()

    if weights_file.exists():
        with open(weights_file) as handle:
            recorded_weights = {r["path"]: r["md5"] for r in csv.DictReader(handle)}
        current_weights = {r["path"]: r["md5"] for r in find_weight_files()}

        missing = sorted(set(recorded_weights) - set(current_weights))
        altered = sorted(
            p
            for p in set(recorded_weights) & set(current_weights)
            if recorded_weights[p] != current_weights[p]
        )

        if missing:
            if not missing_weights_ok:
                problems.append(f"{len(missing)} weight file(s) missing")
            print("MISSING WEIGHT FILES")
            if missing_weights_ok:
                print("  Stage 1 downloads these. They are checked after stage 1.")
            for path in missing[:10]:
                print(f"  {path}")
            print()

        if altered:
            problems.append(f"{len(altered)} weight file(s) changed")
            print("CHANGED WEIGHT FILES")
            print("  A model weight file differs from the published version.")
            print("  Results from this environment will not match the paper.")
            for path in altered[:10]:
                print(f"  {path}")
                print(f"    recorded {recorded_weights[path]}")
                print(f"    current  {current_weights[path]}")
            print()

    if not problems:
        return 0

    print(f"SUMMARY: {', '.join(problems)} in the {profile} environment.")
    return 1


def main():
    parser = argparse.ArgumentParser(
        description="Record or verify the software and the model weights of one profile."
    )
    parser.add_argument("action", choices=["freeze", "verify"])
    parser.add_argument(
        "--profile",
        required=True,
        choices=PROFILES,
        help="Which environment. Run this with that profile's own interpreter.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat a missing record as a difference, rather than as nothing to compare.",
    )
    parser.add_argument(
        "--missing-weights-ok",
        action="store_true",
        help="List absent weight files without treating them as a difference.",
    )
    args = parser.parse_args()

    if args.action == "freeze":
        do_freeze(args.profile)
        return 0
    return do_verify(args.profile, args.strict, args.missing_weights_ok)


if __name__ == "__main__":
    sys.exit(main())
