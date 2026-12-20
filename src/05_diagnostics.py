#!/usr/bin/env python
"""
05_diagnostics.py

PURPOSE
    Run four diagnostics. The first two use the linear probe, for BirdNET,
    Perch, Bird-MAE and the two main MFCC sets. The third uses the predictions
    of stage 4 and the fourth the predictions of stage 3, for every feature
    type.

    Source recording: within each bird, classify each call by the recording it
    came from. Every call in the test comes from one bird, so identity cannot
    contribute, and a result above chance means that a recording leaves its own
    mark on the calls.

    Learning curve: score the linear probe with the training calls reduced to
    a set number per bird, to see whether more calls per bird would raise the
    accuracy.

    Identity within a call type: compare the accuracy within each frequent call
    type of A. glaucogularis with the accuracy after the birds are shuffled
    among the recordings of that type. A classifier that recognises only the
    call type scores the same before and after the shuffle.

    Confidence intervals: a bootstrap over recordings gives a 95% interval for
    the balanced accuracy of the linear probe, and for its difference from the
    MFCC (20 + deltas) baseline.

USAGE
    python src/05_diagnostics.py

INPUT
    config.yaml
    data/<species>/metadata/<species>_master.csv
    bacpipe_results/<species>/embeddings/
    mfcc_results/<species>/embeddings/
    results/ag/lab/metric_learning/predictions.csv
    results/<species>/preds.csv
    results/<species>/rows.csv

OUTPUT
    results/diagnostics/domain_shift.csv     Source recording. One row for each
                                             bird and feature type.
    results/diagnostics/learning_curve.csv   One row for each subset, feature
                                             type and number of training calls.
    results/diagnostics/within_call_type.csv One row for each feature type and
                                             call type.
    results/diagnostics/confidence_intervals.csv
                                             One row for each subset and
                                             feature type.
"""

import collections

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

# The five most frequent call types of the A. glaucogularis birds recorded at
# one location.
FREQUENT_CALL_TYPES = ["ah", "short", "vibrato", "doubleco", "raspy"]
N_PERMUTATIONS = 2000

BASELINE = "mfcc_full"
N_BOOTSTRAP = 10000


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


def mean_per_bird(correct, codes, n_birds):
    """Return the proportion of correct calls of each bird, averaged over birds."""
    return np.mean(np.bincount(codes, correct, n_birds) / np.bincount(codes, minlength=n_birds))


def within_call_type(calls, generator):
    """Test identity within the calls of one call type. Return one row.

    The unit of the shuffle is the recording: all calls of one bird in one
    recording get the same shuffled bird. The p value is the proportion of
    shuffles that score at least as high as the true birds, with the true
    order counted as one of them.
    """
    birds, codes = np.unique(calls["bird"], return_inverse=True)
    units, unit_of_call = np.unique(calls["bird"] + "|" + calls["session"], return_inverse=True)
    bird_of_unit = np.empty(len(units), int)
    bird_of_unit[unit_of_call] = codes
    predicted = calls["pred"].to_numpy()

    observed = mean_per_bird(birds[codes] == predicted, codes, len(birds))
    shuffled = np.empty(N_PERMUTATIONS)
    for i in range(N_PERMUTATIONS):
        new_codes = generator.permutation(bird_of_unit)[unit_of_call]
        shuffled[i] = mean_per_bird(birds[new_codes] == predicted, new_codes, len(birds))
    return {
        "n_birds": len(birds),
        "n_recordings": calls["session"].nunique(),
        "n_calls": len(calls),
        "balanced_accuracy": observed,
        "shuffled_mean": shuffled.mean(),
        "p_value": (1 + np.sum(shuffled >= observed - 1e-12)) / (1 + N_PERMUTATIONS),
    }


def call_type_rows():
    """Return the within-call-type test for every feature type, frozen embeddings."""
    path = common.ROOT / "results/ag/lab/metric_learning/predictions.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run stage 4.")
    calls = pd.read_csv(path, dtype=str)
    calls = calls[calls["method"] == "frozen"]
    types = common.read_master("ag").set_index("original_stem")["call_type"]
    calls = calls.assign(call_type=calls["clip_id"].map(types))

    rows = []
    for model, by_model in calls.groupby("model"):
        for call_type in FREQUENT_CALL_TYPES:
            generator = np.random.default_rng(SEED)
            result = within_call_type(by_model[by_model["call_type"] == call_type], generator)
            rows.append({"model": model, "call_type": call_type, **result})
    return rows


def counts_per_recording(predictions, recording_of):
    """Return the correct calls of every model and the number of calls, per recording.

    The unit is the calls of one bird in one recording. A call with more than
    one window gets the majority vote over its windows, as in stage 3.
    """
    votes = predictions.groupby(["model", "clip_id", "true"], sort=False)["pred"].agg(
        lambda windows: collections.Counter(windows).most_common(1)[0][0]
    )
    calls = votes.reset_index()
    calls["correct"] = (calls["true"] == calls["pred"]).astype(float)
    calls["recording"] = calls["clip_id"].map(recording_of)
    if calls["recording"].isna().any():
        raise SystemExit("preds.csv names a call that is not in the master table. Rerun stage 3.")
    table = calls.pivot_table(
        index=["true", "recording"], columns="model", values="correct", aggfunc=["sum", "count"]
    )
    if table["count"].nunique(axis=1).ne(1).any():
        raise SystemExit("The feature types were not scored on the same calls. Rerun stage 3.")
    return table["sum"], table["count"].iloc[:, 0]


def confidence_interval_rows(species, subset):
    """Bootstrap the linear probe over recordings. Return one row per feature type.

    For each bird, its recordings are drawn with replacement, and all feature
    types are scored on the same draw, so their differences are paired. The
    predictions stay as they are: the interval describes which recordings were
    tested, and the probe is not trained again.
    """
    folder = common.ROOT / "results" / species
    predictions = pd.read_csv(folder / "preds.csv", dtype=str)
    predictions = predictions[predictions["subset"] == subset]
    recording_of = common.read_master(species).set_index("original_stem")["recording_id"]
    correct, calls = counts_per_recording(predictions, recording_of)

    generator = np.random.default_rng(SEED)
    birds = correct.index.get_level_values("true").to_numpy()
    observed = np.zeros(correct.shape[1])
    draws = np.zeros((N_BOOTSTRAP, correct.shape[1]))
    names = np.unique(birds)
    for bird in names:
        right, total = correct.to_numpy()[birds == bird], calls.to_numpy()[birds == bird]
        observed += right.sum(axis=0) / total.sum() / len(names)
        weights = generator.multinomial(
            len(total), np.full(len(total), 1 / len(total)), N_BOOTSTRAP
        )
        draws += (weights @ right) / (weights @ total)[:, None] / len(names)

    # The same accuracy as in stage 3, reached from the saved predictions.
    scored = pd.read_csv(folder / "rows.csv").query("subset == @subset").set_index("model")
    if not np.allclose(observed, scored.loc[correct.columns, "balanced_accuracy_byrec"]):
        raise SystemExit(f"{species}/{subset}: preds.csv and rows.csv do not agree.")

    base = list(correct.columns).index(BASELINE)
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    diff_low, diff_high = np.percentile(draws - draws[:, [base]], [2.5, 97.5], axis=0)
    return [
        {
            "species": species,
            "subset": subset,
            "model": model,
            "balanced_accuracy": observed[i],
            "ci_low": low[i],
            "ci_high": high[i],
            "minus_mfcc": observed[i] - observed[base],
            "minus_mfcc_low": diff_low[i],
            "minus_mfcc_high": diff_high[i],
        }
        for i, model in enumerate(correct.columns)
    ]


def main():
    source_rows, curve_rows, interval_rows = [], [], []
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
        for subset in common.CONFIG["subsets"][species]:
            interval_rows += confidence_interval_rows(species, subset)

    out_dir = common.ROOT / "results" / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(source_rows).to_csv(out_dir / "domain_shift.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(out_dir / "learning_curve.csv", index=False)
    type_rows = call_type_rows()
    pd.DataFrame(type_rows).to_csv(out_dir / "within_call_type.csv", index=False)
    pd.DataFrame(interval_rows).to_csv(out_dir / "confidence_intervals.csv", index=False)
    print(
        f"Wrote domain_shift.csv ({len(source_rows)} rows), "
        f"learning_curve.csv ({len(curve_rows)} rows), "
        f"within_call_type.csv ({len(type_rows)} rows) and "
        f"confidence_intervals.csv ({len(interval_rows)} rows) to {out_dir}"
    )


if __name__ == "__main__":
    main()
