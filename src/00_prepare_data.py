#!/usr/bin/env python
"""
00_prepare_data.py

PURPOSE
    Check the master table of each species, and check that every audio file it
    names is present, holds audio, and matches CHECKSUMS.csv. Stop the run if a
    check fails.

    The master table gives the bird and the recording of every call. Every
    later stage reads them from this table, not from the file names.

USAGE
    python src/00_prepare_data.py

INPUT
    data/<species>/metadata/<species>_master.csv   In this repository.
    The audio named in rel_audio_path, below the dataset root.
    CHECKSUMS.csv, beside the data directory of the dataset, where present.

OUTPUT
    None.
"""

import hashlib
import sys

import pandas as pd
import soundfile

import common

DATA = common.resolve_data()

REQUIRED_COLUMNS = [
    "original_stem",
    "bird",
    "call_type",
    "recording_id",
    "environment_class",
    "kind",
    "rel_audio_path",
]

# The published dataset. A different count means the dataset has changed.
EXPECTED = {
    "aa": {"calls": 480, "birds": 8, "recordings": 211},
    "ag": {"calls": 1009, "birds": 16, "recordings": 76},
}


def md5_of(path, text=False):
    """Return the md5 of one file. With text=True, CRLF line endings count as LF."""
    content = path.read_bytes()
    if text:
        content = content.replace(b"\r\n", b"\n")
    return hashlib.md5(content).hexdigest()


def load_checksums():
    """Return {relative path: md5} from the CHECKSUMS.csv of the dataset, or {}."""
    for candidate in (DATA.parent / "CHECKSUMS.csv", DATA / "CHECKSUMS.csv"):
        if candidate.exists():
            table = pd.read_csv(candidate, dtype=str, header=None, names=["path", "bytes", "md5"])
            return dict(zip(table["path"], table["md5"], strict=True))
    return {}


def check_table(species):
    """Return the problems found in the master table of one species."""
    table = common.read_master(species)
    problems = []

    # The repository copy of the master table is the one the pipeline reads. A
    # different copy in the dataset would mean that the two disagree.
    repository = common.ROOT / f"data/{species}/metadata/{species}_master.csv"
    for copy in (
        DATA / f"{species}/metadata/{species}_master.csv",
        DATA.parent / f"data/{species}/metadata/{species}_master.csv",
    ):
        if copy.exists() and copy.resolve() != repository.resolve():
            if md5_of(copy, text=True) != md5_of(repository, text=True):
                problems.append(f"the master table in the dataset differs from {repository}")

    missing = [column for column in REQUIRED_COLUMNS if column not in table.columns]
    if missing:
        return problems + [f"missing column(s): {', '.join(missing)}"]

    if table["original_stem"].duplicated().any():
        problems.append("duplicated original_stem values")
    if table["recording_id"].isna().any():
        problems.append(f"{table['recording_id'].isna().sum()} call(s) have no recording_id")
    if (table["kind"] != "single").any():
        problems.append("the table holds clips that are not single calls")

    found = {
        "calls": len(table),
        "birds": table["bird"].nunique(),
        "recordings": table["recording_id"].nunique(),
    }
    for name, value in found.items():
        if value != EXPECTED[species][name]:
            problems.append(f"{value} {name}, but {EXPECTED[species][name]} were expected")
    return problems


def check_audio(species):
    """Return the problems found in the audio files of one species."""
    checksums = load_checksums()
    failed = {"not found": [], "empty": [], "unreadable": [], "changed since CHECKSUMS.csv": []}

    for relative in common.read_master(species)["rel_audio_path"]:
        # rel_audio_path starts with "data/". The dataset root may be the
        # package root or the data directory inside it.
        path = next((p for p in (DATA.parent / relative, DATA / relative) if p.exists()), None)
        if path is None:
            failed["not found"].append(relative)
            continue
        try:
            frames = soundfile.info(path).frames
        except (RuntimeError, OSError) as error:
            failed["unreadable"].append(f"{relative} ({error})")
            continue
        if frames == 0:
            failed["empty"].append(relative)
        elif relative in checksums and md5_of(path) != checksums[relative]:
            failed["changed since CHECKSUMS.csv"].append(relative)

    return [
        f"{len(files)} audio file(s) {label}, first: {files[0]}"
        for label, files in failed.items()
        if files
    ]


def main():
    print("Checking the master tables and the audio.")
    failed = False
    for species in common.CONFIG["species"]:
        problems = check_table(species)
        if not problems:
            problems = check_audio(species)
        if problems:
            failed = True
            for problem in problems:
                print(f"  [{species}] {problem}")
        else:
            table = common.read_master(species)
            calls_per_bird = table["bird"].value_counts()
            print(
                f"  [{species}] {len(table)} calls, {table['bird'].nunique()} birds, "
                f"{table['recording_id'].nunique()} recordings, "
                f"{calls_per_bird.min()} to {calls_per_bird.max()} calls per bird"
            )

    if failed:
        print(f"Check the dataset at {DATA}.")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
