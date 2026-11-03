#!/usr/bin/env python
"""
05a_leakage_experiment.py

PURPOSE
    Test whether the gap between the random split and the recording-grouped
    split depends on the number of calls taken from each recording. The birds
    and the number of calls per bird stay the same, and only the number of
    recordings those calls come from changes.

USAGE
    python src/05a_leakage_experiment.py

INPUT
    config.yaml
    data/ag/metadata/ag_master.csv
    bacpipe_results/ag/embeddings/

OUTPUT
    results/diagnostics/leakage_experiment.csv   One row for each design.

THE DESIGN
    A. glaucogularis, the birds recorded at one location, BirdNET. Each design
    takes 12 calls from each bird:

        6 recordings x 2 calls
        4 recordings x 3 calls
        3 recordings x 4 calls
        2 recordings x 6 calls

    Only the birds that can supply every design are used, so every design has
    the same birds. Each design is drawn N_DRAWS times. Each draw is scored
    with the linear probe under both splits, as balanced accuracy over the
    pooled test predictions of the folds.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

import common

SEED = common.SEED
N_FOLDS = common.N_FOLDS

SPECIES = "ag"
SUBSET = "lab"
MODEL = "birdnet"
DESIGNS = [(6, 2), (4, 3), (3, 4), (2, 6)]  # (recordings per bird, calls per recording)
N_DRAWS = 12


def score(features, labels, groups, split):
    """Return the balanced accuracy of the linear probe under one split.

    A fold whose training part lacks one of the birds is skipped. With two
    recordings per bird, both recordings of a bird can fall in one test fold,
    and that bird then has no scored call in the draw.
    """
    if split == "by_recording":
        folds = GroupKFold(N_FOLDS).split(features, labels, groups)
    else:
        folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(features, labels)

    truth, predicted = [], []
    for train, test in folds:
        if len(np.unique(labels[train])) < len(np.unique(labels)):
            continue
        predicted += list(common.fit_probe(features[train], labels[train], features[test]))
        truth += list(labels[test])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
        return balanced_accuracy_score(truth, predicted)


def can_supply_every_design(calls):
    """Return True if one bird has enough recordings with enough calls for every design."""
    counts = calls.groupby("recording").size()
    return all(
        (counts >= per_recording).sum() >= recordings for recordings, per_recording in DESIGNS
    )


def main():
    frame = common.load_clips(SPECIES, MODEL)
    frame = frame[common.subset_mask(frame, SPECIES, SUBSET)]
    birds = [bird for bird, calls in frame.groupby("bird") if can_supply_every_design(calls)]
    frame = frame[frame["bird"].isin(birds)]
    print(f"{SPECIES}/{SUBSET}, {MODEL}: {len(birds)} birds supply every design: {birds}")

    rows = []
    for recordings, per_recording in DESIGNS:
        grouped, random_split = [], []
        for draw in range(N_DRAWS):
            generator = np.random.default_rng(SEED + draw)
            chosen = []
            for _, calls in frame.groupby("bird"):
                counts = calls.groupby("recording").size()
                for recording in generator.choice(
                    counts[counts >= per_recording].index, recordings, replace=False
                ):
                    chosen.append(
                        calls[calls["recording"] == recording].sample(
                            per_recording, random_state=SEED + draw
                        )
                    )
            sample = pd.concat(chosen)
            features = np.stack(sample["embedding"].to_list())
            labels = sample["bird"].to_numpy()
            groups = sample["recording"].to_numpy()
            grouped.append(score(features, labels, groups, "by_recording"))
            random_split.append(score(features, labels, groups, "random"))

        difference = np.array(random_split) - np.array(grouped)
        rows.append(
            {
                "recordings_per_bird": recordings,
                "calls_per_recording": per_recording,
                "calls_per_bird": recordings * per_recording,
                "n_birds": len(birds),
                "n_draws": N_DRAWS,
                "balanced_accuracy_by_recording": float(np.mean(grouped)),
                "balanced_accuracy_random": float(np.mean(random_split)),
                "leakage_delta": float(difference.mean()),
                "leakage_delta_sd": float(difference.std()),
            }
        )

    table = pd.DataFrame(rows)
    out_dir = common.ROOT / "results" / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "leakage_experiment.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
