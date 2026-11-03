#!/usr/bin/env python
"""
06_finish_run.py

PURPOSE
    Close a run.

    1. Score one feature type twice with stage 4 and compare the two results.
       A difference means that the code does not give the same numbers twice.
    2. Write the md5 of every result file to results/MANIFEST.csv.
    3. Write the two archives of the run.

USAGE
    python src/06_finish_run.py --log logs/run_<run_id>.log

INPUT
    results/            Every table of the earlier stages.
    environment.lock/   The record of the environment.
    The log named by --log.

OUTPUT
    results/determinism.json           The outcome of the comparison.
    results/MANIFEST.csv               path, bytes, md5.
    run_outputs/<run_id>_summary.zip   Every table the paper reports, the
                                       record of the run, and the log.
    run_outputs/<run_id>_full.zip      The whole results tree and the log,
                                       including the per-window predictions.
"""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

import common

ROOT = common.ROOT
RESULTS = ROOT / "results"
OUT_DIR = ROOT / "run_outputs"

# The smallest feature type on the smallest subset.
CHECK_MODEL = "mfcc_lakdari"
CHECK_SPECIES = "aa"
CHECK_SUBSET = "all"
CHECK_TABLES = ["summary.csv", "eval_B_folds.csv"]

SUMMARY_PATTERNS = [
    "results/RUN.json",
    "results/determinism.json",
    "results/MANIFEST.csv",
    "results/*/rows.csv",
    "results/*/*/metric_learning/summary.csv",
    "results/*/*/metric_learning/eval_B_folds.csv",
    "results/diagnostics/*",
    "environment.lock/*/*",
]


def score_once(destination):
    """Run stage 4 for the check model. Return its tables."""
    command = [
        sys.executable,
        str(ROOT / "src" / "04_metric_learning.py"),
        "--species",
        CHECK_SPECIES,
        "--subset",
        CHECK_SUBSET,
        "--models",
        CHECK_MODEL,
        "--device",
        "cpu",
        "--results-dir",
        str(destination),
    ]
    finished = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if finished.returncode != 0:
        lines = finished.stderr.strip().splitlines()
        raise RuntimeError(lines[-1] if lines else "stage 4 failed")
    folder = destination / CHECK_SPECIES / CHECK_SUBSET / "metric_learning"
    return {name: pd.read_csv(folder / name) for name in CHECK_TABLES}


def check_determinism():
    """Score the check model twice and compare. Return the record to write."""
    print(f"  scoring {CHECK_MODEL} on {CHECK_SPECIES}/{CHECK_SUBSET} twice")
    workspace = Path(tempfile.mkdtemp(prefix="determinism_"))
    try:
        first = score_once(workspace / "first")
        second = score_once(workspace / "second")
    except (RuntimeError, OSError) as error:
        print(f"  could not run: {error}")
        return {"outcome": "not run", "reason": str(error)}
    finally:
        shutil.rmtree(workspace, ignore_errors=True)

    differences = [name for name in CHECK_TABLES if not first[name].equals(second[name])]
    print(
        "  the two scorings " + (f"differ in {', '.join(differences)}" if differences else "match")
    )
    return {
        "outcome": "fail" if differences else "pass",
        "model": CHECK_MODEL,
        "subset": f"{CHECK_SPECIES}/{CHECK_SUBSET}",
        "tables_compared": CHECK_TABLES,
        "tables_that_differ": differences,
    }


def md5_of(path):
    """Return the md5 of one file."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest():
    """Write results/MANIFEST.csv for every file below results/."""
    manifest = RESULTS / "MANIFEST.csv"
    files = sorted(p for p in RESULTS.rglob("*") if p.is_file() and p != manifest)
    with open(manifest, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "bytes", "md5"])
        for path in files:
            writer.writerow(
                [path.relative_to(RESULTS).as_posix(), path.stat().st_size, md5_of(path)]
            )
    print(f"  results/MANIFEST.csv: {len(files)} files")


def write_archive(target, paths):
    """Write one zip of the given files, named relative to the repository."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in dict.fromkeys(paths):
            archive.write(path, path.relative_to(ROOT).as_posix())
    print(
        f"  {target.relative_to(ROOT)}: {len(dict.fromkeys(paths))} files, "
        f"{target.stat().st_size / 1e6:.1f} MB"
    )


def main():
    parser = argparse.ArgumentParser(description="Check, checksum and archive a run.")
    parser.add_argument("--log", default="", help="The log of this run.")
    parser.add_argument(
        "--skip-determinism", action="store_true", help="Do not score the check model twice."
    )
    args = parser.parse_args()

    if not RESULTS.is_dir():
        raise SystemExit("results/ not found. Run the earlier stages first.")

    print("Determinism")
    if args.skip_determinism:
        record = {"outcome": "not run", "reason": "--skip-determinism was given"}
    else:
        record = check_determinism()
    (RESULTS / "determinism.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    print("Manifest")
    write_manifest()

    print("Archives")
    log = [ROOT / args.log] if args.log and (ROOT / args.log).is_file() else []
    run_id = common.run_record()["run_id"]
    summary = [p for pattern in SUMMARY_PATTERNS for p in sorted(ROOT.glob(pattern)) if p.is_file()]
    write_archive(OUT_DIR / f"{run_id}_summary.zip", summary + log)
    write_archive(
        OUT_DIR / f"{run_id}_full.zip", [p for p in sorted(RESULTS.rglob("*")) if p.is_file()] + log
    )

    # A failed check still writes the archives, so that the record travels with them.
    return 1 if record["outcome"] == "fail" else 0


if __name__ == "__main__":
    sys.exit(main())
