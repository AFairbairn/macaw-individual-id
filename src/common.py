#!/usr/bin/env python
"""
common.py

PURPOSE
    Shared code for every stage: the settings, the master tables, the
    embeddings, the subsets, the linear probe and the run record.

USAGE
    Imported by the stages, as `import common`.

    run_all.sh also runs it directly:
        python src/common.py                  Print the environment hash.
        python src/common.py --start-run ...  Write results/RUN.json.

INPUT
    config.yaml
    data/<species>/metadata/<species>_master.csv
    bacpipe_results/<species>/embeddings/
    mfcc_results/<species>/embeddings/
    results/RUN.json

OUTPUT
    results/RUN.json, with --start-run.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.yaml"
CONFIG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
SEED = CONFIG["seed"]
N_FOLDS = CONFIG["split"]["n_folds"]

RUN_JSON = ROOT / "results" / "RUN.json"

# The dataset root holds the audio. The repository holds only the master tables.
AUDIO_MARKERS = ["aa/all_calls/single", "ag/audio/single"]

# The cell values that mean "not recorded" in the master tables. "none" is not
# one of them: in sibling_group it means the bird has no sibling in the colony.
MISSING_TOKENS = ["", "NA", "na", "N/A", "n/a", "NaN", "nan"]


# =============================================================================
# Master tables
# =============================================================================


def read_master(species):
    """Return the master table of one species, with every column as text."""
    path = ROOT / f"data/{species}/metadata/{species}_master.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found.")
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=MISSING_TOKENS)


def subset_mask(table, species, subset):
    """Return a boolean mask that selects one subset, as set in config.yaml."""
    rule = CONFIG["subsets"][species][subset]
    if rule is None:
        return pd.Series(True, index=table.index)
    column, value = next(iter(rule.items()))
    return table[column] == value


# =============================================================================
# Embeddings
# =============================================================================


def model_dirs(species):
    """Return {model name: embedding directory} for one species.

    A directory name has the form <date>___<model>-<species>. Stage 1 writes the
    pre-trained models to bacpipe_results/, and stage 2 writes the MFCC sets to
    mfcc_results/.
    """
    found = {}
    for root in (
        ROOT / f"bacpipe_results/{species}/embeddings",
        ROOT / f"mfcc_results/{species}/embeddings",
    ):
        if not root.exists():
            continue
        for directory in sorted(root.iterdir()):
            if not directory.is_dir() or "___" not in directory.name:
                continue
            if not any(directory.rglob("*.npy")):
                continue
            model = directory.name.split("___")[1].rsplit("-", 1)[0]
            if model in found:
                raise SystemExit(
                    f"Two embedding directories for {model}:\n"
                    f"  {found[model]}\n  {directory}\nMove one of them away."
                )
            found[model] = directory
    return found


def read_embeddings(species, model):
    """Yield (master record, embedding matrix) for every call of one model.

    The matrix holds one row for each embedding window. Most models return one
    window for each call. AVES and BirdAVES return more than one window for a
    call that is longer than their input. The calls come in file-name order, so
    every run builds the same folds.
    """
    directory = model_dirs(species).get(model)
    if directory is None:
        return
    records = read_master(species).set_index("original_stem", drop=False).to_dict("index")
    suffix = f"_{model}.npy"
    for path in sorted(directory.rglob(f"*{suffix}")):
        record = records.get(path.name[: -len(suffix)])
        if record is None:
            continue
        matrix = np.atleast_2d(np.load(path))
        if matrix.ndim != 2 or not np.isfinite(matrix).all():
            raise SystemExit(f"{path} does not hold a finite 2-D embedding.")
        yield record, matrix


COLUMNS = ["clip", "bird", "recording", "call_type", "environment_class"]


def describe(record):
    """Return the values of COLUMNS for one call."""
    return [
        record["original_stem"],
        record["bird"].lower(),
        record["recording_id"],
        str(record["call_type"]),
        record["environment_class"],
    ]


def load_windows(species, model):
    """Return one row for each embedding window of one model.

    The bird and the recording come from the master table, not from the file name.
    """
    rows = [
        describe(record) + [window.astype(np.float32)]
        for record, matrix in read_embeddings(species, model)
        for window in matrix
    ]
    return pd.DataFrame(rows, columns=COLUMNS + ["embedding"])


def load_clips(species, model):
    """Return one row for each call, with the mean of its embedding windows."""
    rows = [
        describe(record) + [matrix.mean(axis=0).astype(np.float32)]
        for record, matrix in read_embeddings(species, model)
    ]
    return pd.DataFrame(rows, columns=COLUMNS + ["embedding"])


# =============================================================================
# Scores and splits
# =============================================================================


def fit_probe(train_x, train_y, test_x):
    """Fit the linear probe on the training calls and predict the test calls.

    The scaler is fitted on the training calls only. The settings are the
    scikit-learn defaults (L2 penalty, C = 1), with more iterations so that the
    fit converges.
    """
    scaler = StandardScaler().fit(train_x)
    probe = LogisticRegression(max_iter=1500, random_state=SEED)
    probe.fit(scaler.transform(train_x), train_y)
    return probe.predict(scaler.transform(test_x))


def pair_scores(vectors, labels, groups):
    """Return the ROC-AUC and the equal error rate of pairwise matching.

    A same-bird pair holds two calls of one bird from different recordings.
    Same-bird pairs from one recording are left out, so that a shared recording
    cannot make two calls similar. A different-bird pair holds calls of two
    birds. The score of a pair is the cosine similarity of its two calls.
    """
    upper = np.triu_indices(len(labels), k=1)
    similarity = (vectors @ vectors.T)[upper]
    same_bird = (labels[:, None] == labels[None, :])[upper]
    same_recording = (groups[:, None] == groups[None, :])[upper]

    keep = ~same_recording | ~same_bird
    truth = same_bird[keep].astype(int)
    if truth.min() == truth.max():
        return np.nan, np.nan

    auc = roc_auc_score(truth, similarity[keep])
    false_positive, true_positive, _ = roc_curve(truth, similarity[keep])
    eer = false_positive[np.nanargmin(np.abs((1 - true_positive) - false_positive))]
    return float(auc), float(eer)


def split_known_by_recording(index, labels, groups, fraction, generator):
    """Divide the calls of the known birds into a train part and a test part.

    All calls of one recording go to the same part. For each bird, the test part
    holds `fraction` of its recordings, rounded, with at least one recording in
    each part. A recording that holds two birds is assigned by the first bird
    that reaches it, and counts for both. A bird with one recording keeps it in
    the train part, unless another bird has already put it in the test part.

    Returns (train index, test index).
    """
    part_of = {}
    for bird in np.unique(labels[index]):
        recordings = np.unique(groups[index][labels[index] == bird])
        generator.shuffle(recordings)
        n_test = min(len(recordings) - 1, max(1, int(round(len(recordings) * fraction))))
        n_assigned = sum(part_of.get(recording) == "test" for recording in recordings)
        for recording in recordings:
            if recording in part_of:
                continue
            if n_assigned < n_test:
                part_of[recording] = "test"
                n_assigned += 1
            else:
                part_of[recording] = "train"
    is_test = np.array([part_of[recording] == "test" for recording in groups[index]], bool)
    return index[~is_test], index[is_test]


# =============================================================================
# The dataset root
# =============================================================================


def resolve_data(argument=None):
    """Return the dataset root, or stop and print every path that was tried.

    The order is the --data argument, then PARROT_DATA, then dataset_path in
    config.yaml. A relative path is read from the repository root. A path may
    point at the archive root or at the data directory inside it.
    """
    tried = []

    def accept(candidate, source):
        if not candidate:
            return None
        base = Path(candidate).expanduser()
        if not base.is_absolute():
            base = (ROOT / base).resolve()
        for path in (base, base / "data"):
            tried.append(f"{path}   (from {source})")
            if all((path / marker).is_dir() for marker in AUDIO_MARKERS):
                return path
        return None

    for candidate, source in (
        (argument, "--data"),
        (os.environ.get("PARROT_DATA"), "PARROT_DATA"),
        (CONFIG.get("dataset_path"), "dataset_path in config.yaml"),
    ):
        found = accept(candidate, source)
        if found:
            return found

    message = ["The dataset was not found. These paths were tried:"]
    message += [f"  {line}" for line in tried] or ["  (no path was given)"]
    message += ["", "The dataset directory holds both of these:"]
    message += [f"  {marker}/" for marker in AUDIO_MARKERS]
    message += [
        "",
        "Give the path in one of these ways:",
        "  ./run_all.sh --data /path/to/the/dataset",
        "  export PARROT_DATA=/path/to/the/dataset",
        "  dataset_path: /path/to/the/dataset      in config.yaml",
    ]
    if CONFIG.get("dataset_doi"):
        message += ["", f"The dataset is published at {CONFIG['dataset_doi']}"]
    raise SystemExit("\n".join(message))


# =============================================================================
# The run record
# =============================================================================


def installed_packages():
    """Return every installed package as one 'name==version' line, sorted."""
    seen = {}
    for distribution in metadata.distributions():
        name = distribution.metadata["Name"]
        if name:
            key = re.sub(r"[-_.]+", "-", name).lower()
            seen[key] = f"{key}=={distribution.version}"
    return sorted(seen.values())


def env_hash():
    """Return the md5 of the packages installed in the running interpreter."""
    return hashlib.md5("\n".join(installed_packages()).encode()).hexdigest()


def config_hash():
    """Return the md5 of config.yaml."""
    return hashlib.md5(CONFIG_PATH.read_bytes()).hexdigest()


def git_commit():
    """Return the current commit, or 'unknown' outside a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run_record():
    """Return results/RUN.json, or a 'manual' record for a stage run on its own."""
    if RUN_JSON.exists():
        return json.loads(RUN_JSON.read_text(encoding="utf-8"))
    return {
        "run_id": "manual",
        "env_hash": {},
        "config_hash": config_hash(),
        "git_commit": git_commit(),
        "allow_env_drift": False,
    }


def start_run(run_id, data_argument, stages, extraction_env_hash, allow_env_drift):
    """Write results/RUN.json at the start of a run, and return the record.

    The extraction environment is a different interpreter, so run_all.sh reads
    its hash and passes it in.
    """
    environments = {"analysis": env_hash()}
    if extraction_env_hash:
        environments["extraction"] = extraction_env_hash

    record = {
        "run_id": run_id,
        "env_hash": environments,
        "config_hash": config_hash(),
        "git_commit": git_commit(),
        "dataset_path": str(resolve_data(data_argument or None)),
        "stages": stages,
        "allow_env_drift": bool(allow_env_drift),
    }
    RUN_JSON.parent.mkdir(parents=True, exist_ok=True)
    RUN_JSON.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main():
    parser = argparse.ArgumentParser(description="Print the environment, or start a run.")
    parser.add_argument("--start-run", action="store_true", help="Write results/RUN.json.")
    parser.add_argument("--run-id", default="", help="The start time, as YYYYMMDD_HHMMSS.")
    parser.add_argument("--data", default="", help="The dataset root.")
    parser.add_argument("--stages", default="", help="The stages this run covers.")
    parser.add_argument(
        "--extraction-env-hash", default="", help="The env_hash of the extraction environment."
    )
    parser.add_argument(
        "--allow-env-drift",
        action="store_true",
        help="Record that the run continued past an environment difference.",
    )
    args = parser.parse_args()

    if not args.start_run:
        print(
            json.dumps(
                {
                    "env_hash": env_hash(),
                    "config_hash": config_hash(),
                    "git_commit": git_commit(),
                    "packages": len(installed_packages()),
                    "python": sys.version.split()[0],
                },
                indent=2,
            )
        )
        return 0

    if not args.run_id:
        raise SystemExit("--start-run needs --run-id.")

    record = start_run(
        args.run_id, args.data, args.stages, args.extraction_env_hash, args.allow_env_drift
    )
    print(f"  dataset      {record['dataset_path']}")
    print(f"  run_id       {record['run_id']}")
    print(f"  git_commit   {record['git_commit'][:12]}")
    print(f"  config_hash  {record['config_hash'][:12]}")
    for profile, value in sorted(record["env_hash"].items()):
        print(f"  env_hash     {profile}: {value[:12]}")
    if record["allow_env_drift"]:
        print("  allow_env_drift  true. This run continued past an environment difference.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
