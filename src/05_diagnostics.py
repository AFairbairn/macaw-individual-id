#!/usr/bin/env python
"""
05_diagnostics.py

PURPOSE
    Run two diagnostics with the linear probe, for BirdNET, Perch, Bird-MAE and
    the two main MFCC sets.

    Source recording: within each bird, classify each call by the recording it
    came from. Every call in the test comes from one bird, so identity cannot
    contribute, and a result above chance means that a recording leaves its own
    mark on the calls.

    Learning curve: score the linear probe with the training calls reduced to
    a set number per bird, to see whether more calls per bird would raise the
    accuracy.

USAGE
    python src/05_diagnostics.py

INPUT
    config.yaml
    data/<species>/metadata/<species>_master.csv
    bacpipe_results/<species>/embeddings/
    mfcc_results/<species>/embeddings/

OUTPUT
    results/diagnostics/domain_shift.csv     Source recording. One row for each
                                             bird and feature type.
    results/diagnostics/learning_curve.csv   One row for each subset, feature
                                             type and number of training calls.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

import common

SEED = common.SEED
N_FOLDS = common.N_FOLDS

MODELS = ["birdnet", "birdmae", "perch_bird", "mfcc_lakdari", "mfcc_full"]

# A recording enters the source-recording test when it holds at least this
# many calls of the bird.
MIN_CALLS_PER_RECORDING = 3

LEARNING_CURVE_SIZES = [5, 10, 15, 20, 30, 40]
LEARNING_CURVE_DRAWS = 10


def source_recording(frame, species, model):
    """Classify each bird's calls by source recording. Return one row per bird.

    The recording is the label, so the calls cannot be grouped by recording.
    They are divided at random into up to five folds, stratified by recording.
    Chance is 1 divided by the number of recordings.
    """
    rows = []
    for bird, calls in frame.groupby("bird"):
        counts = calls["recording"].value_counts()
        usable = counts[counts >= MIN_CALLS_PER_RECORDING]
        calls = calls[calls["recording"].isin(usable.index)]
        if len(usable) < 2:
            continue

        features = np.stack(calls["embedding"].to_list())
        recordings = calls["recording"].to_numpy()
        n_folds = min(N_FOLDS, int(usable.min()))
        folds = StratifiedKFold(n_folds, shuffle=True, random_state=SEED)

        truth, predicted = [], []
        for train, test in folds.split(features, recordings):
            predicted += list(common.fit_probe(features[train], recordings[train], features[test]))
            truth += list(recordings[test])

        rows.append(
            {
                "species": species,
                "model": model,
                "bird": bird,
                "n_recordings": len(usable),
                "n_calls": len(calls),
                "chance": 1.0 / len(usable),
                "balanced_accuracy": balanced_accuracy_score(truth, predicted),
            }
        )
    return rows


def learning_curve(frame, species, model, subset):
    """Score the linear probe with fewer training calls per bird.

    The folds are the recording-grouped folds of the main analysis. In each
    fold, the training calls are reduced to the same number for every bird,
    drawn at random, and the test calls are kept in full. Each size is drawn
    LEARNING_CURVE_DRAWS times. A size is scored only if every bird has that
    many training calls in every fold. The last row uses all training calls.
    """
    features = np.stack(frame["embedding"].to_list())
    labels = frame["bird"].to_numpy()
    birds = np.unique(labels)
    folds = list(GroupKFold(N_FOLDS).split(features, labels, frame["recording"]))

    smallest = min(
        pd.Series(labels[train]).value_counts().reindex(birds, fill_value=0).min()
        for train, _ in folds
    )
    sizes = [n for n in LEARNING_CURVE_SIZES if n <= smallest] + [None]
    mean_training_calls = np.mean(
        [pd.Series(labels[train]).value_counts().mean() for train, _ in folds]
    )
    generator = np.random.default_rng(SEED)

    rows = []
    for size in sizes:
        scores = []
        for _ in range(1 if size is None else LEARNING_CURVE_DRAWS):
            truth, predicted = [], []
            for train, test in folds:
                if size is not None:
                    train = np.concatenate(
                        [
                            generator.choice(train[labels[train] == bird], size, replace=False)
                            for bird in birds
                        ]
                    )
                predicted += list(common.fit_probe(features[train], labels[train], features[test]))
                truth += list(labels[test])
            scores.append(balanced_accuracy_score(truth, predicted))

        rows.append(
            {
                "species": species,
                "subset": subset,
                "model": model,
                "calls_per_bird": "all" if size is None else size,
                "training_calls_per_bird": mean_training_calls if size is None else float(size),
                "n_birds": len(birds),
                "n_draws": len(scores),
                "balanced_accuracy": float(np.mean(scores)),
                "balanced_accuracy_sd": float(np.std(scores)),
                "chance": 1.0 / len(birds),
            }
        )
    return rows


def main():
    source_rows, curve_rows = [], []
    for species in common.CONFIG["species"]:
        for model in MODELS:
            frame = common.load_clips(species, model)
            if frame.empty:
                raise SystemExit(f"No {model} embeddings for {species}. Run stages 1 and 2.")
            print(f"  {species}/{model}: {len(frame)} calls", flush=True)

            source_rows += source_recording(frame, species, model)
            for subset in common.CONFIG["subsets"][species]:
                calls = frame[common.subset_mask(frame, species, subset)]
                curve_rows += learning_curve(calls, species, model, subset)

    out_dir = common.ROOT / "results" / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(source_rows).to_csv(out_dir / "domain_shift.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(out_dir / "learning_curve.csv", index=False)
    print(
        f"Wrote domain_shift.csv ({len(source_rows)} rows) and "
        f"learning_curve.csv ({len(curve_rows)} rows) to {out_dir}"
    )


if __name__ == "__main__":
    main()
