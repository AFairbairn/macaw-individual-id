#!/usr/bin/env python
"""
03_score_frozen.py

PURPOSE
    Score every feature type at individual identification, with the frozen
    embeddings. This gives the linear-probe, pairwise-matching, clustering,
    call-type and permuted-label results of the paper.

USAGE
    python src/03_score_frozen.py --species aa
    python src/03_score_frozen.py --species ag

INPUT
    config.yaml
    data/<species>/metadata/<species>_master.csv
    bacpipe_results/<species>/embeddings/
    mfcc_results/<species>/embeddings/

OUTPUT
    results/<species>/rows.csv    One row for each subset and feature type.
    results/<species>/preds.csv   The linear-probe prediction for every window.

    The scores in rows.csv:
        balanced_accuracy_byrec      Linear probe, recording-grouped split.
        balanced_accuracy_byrec_sd   Its SD across the folds.
        balanced_accuracy_random     Linear probe, stratified random split.
        accuracy_byrec               Plain accuracy, recording-grouped split.
        macro_f1_byrec               Macro-F1, recording-grouped split.
        verification_auc, _eer       Pairwise matching, with the SD across folds.
        cluster_ami                  k-means clusters against the birds.
        call_type_balanced_byrec     Linear probe on call type (ag only).
        shuffle_balanced_byrec       Linear probe with the bird labels permuted.

    Each balanced accuracy is computed over the pooled test predictions of the
    five folds, with one prediction for each call.

RESUMING
    A feature type that already has a row in rows.csv is skipped. To score it
    again, delete its row.
"""

import argparse
import collections
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    adjusted_mutual_info_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import normalize

import common

SEED = common.SEED
N_FOLDS = common.N_FOLDS


# =============================================================================
# Scores
# =============================================================================


def run_probe(features, labels, groups, split):
    """Score the linear probe with a recording-grouped or a random split.

    A fold whose training part lacks one of the birds is skipped, because the
    probe cannot predict a bird it has not seen.

    Returns the per-fold balanced accuracy and, for every test window, its
    index, true label and predicted label.
    """
    if split == "by_recording":
        folds = GroupKFold(N_FOLDS).split(features, labels, groups)
    else:
        folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(features, labels)

    n_classes = len(np.unique(labels))
    fold_scores, tested, predicted = [], [], []
    for train, test in folds:
        if len(np.unique(labels[train])) < n_classes:
            continue
        prediction = common.fit_probe(features[train], labels[train], features[test])
        fold_scores.append(balanced_accuracy_score(labels[test], prediction))
        tested += list(test)
        predicted += list(prediction)
    return fold_scores, np.array(tested, int), np.array(predicted)


def per_call(clips, truth, predicted):
    """Return one label pair for each call, by a majority vote over its windows."""
    votes, true_label = collections.defaultdict(list), {}
    for clip, label, prediction in zip(clips, truth, predicted, strict=True):
        votes[clip].append(prediction)
        true_label[clip] = label
    calls = list(votes)
    return (
        [true_label[clip] for clip in calls],
        [collections.Counter(votes[clip]).most_common(1)[0][0] for clip in calls],
    )


def probe_scores(features, labels, groups, clips, split):
    """Return the per-call scores of the linear probe, and its predictions."""
    fold_scores, tested, predicted = run_probe(features, labels, groups, split)
    truth, prediction = per_call(clips[tested], labels[tested], predicted)
    scores = {
        "balanced": balanced_accuracy_score(truth, prediction),
        "balanced_sd": float(np.std(fold_scores)),
        "accuracy": accuracy_score(truth, prediction),
        "macro_f1": f1_score(truth, prediction, average="macro"),
    }
    return scores, tested, predicted


def pairwise_matching(features, labels, groups):
    """Score pairwise matching inside each test fold. Return means and SDs."""
    vectors = normalize(features)
    aucs, eers = [], []
    for _, test in GroupKFold(N_FOLDS).split(features, labels, groups):
        auc, eer = common.pair_scores(vectors[test], labels[test], groups[test])
        if not np.isnan(auc):
            aucs.append(auc)
            eers.append(eer)
    return {
        "verification_auc": float(np.mean(aucs)),
        "verification_auc_sd": float(np.std(aucs)),
        "verification_eer": float(np.mean(eers)),
        "verification_eer_sd": float(np.std(eers)),
    }


def clustering_ami(features, labels):
    """Cluster all calls with k-means, k = number of birds. Return the AMI."""
    n_birds = len(np.unique(labels))
    assigned = KMeans(n_birds, random_state=SEED, n_init=10).fit_predict(normalize(features))
    return float(adjusted_mutual_info_score(labels, assigned))


# =============================================================================
# One feature type
# =============================================================================


def score_model(frame, species, subset, model):
    """Return the result row and the prediction rows of one feature type."""
    features = np.stack(frame["embedding"].to_list())
    labels = frame["bird"].to_numpy()
    groups = frame["recording"].to_numpy()
    clips = frame["clip"].to_numpy()

    grouped, tested, predicted = probe_scores(features, labels, groups, clips, "by_recording")
    random_split, _, _ = probe_scores(features, labels, groups, clips, "random")

    row = {
        "species": species,
        "subset": subset,
        "model": model,
        "n_clips": frame["clip"].nunique(),
        "n_windows": len(frame),
        "n_birds": frame["bird"].nunique(),
        "n_recordings": frame["recording"].nunique(),
        "dim": features.shape[1],
        "balanced_accuracy_byrec": grouped["balanced"],
        "balanced_accuracy_byrec_sd": grouped["balanced_sd"],
        "balanced_accuracy_random": random_split["balanced"],
        "accuracy_byrec": grouped["accuracy"],
        "macro_f1_byrec": grouped["macro_f1"],
        **pairwise_matching(features, labels, groups),
        "cluster_ami": clustering_ami(features, labels),
    }

    # In these two tasks a test fold often lacks one of the labels (a rare call
    # type, or a permuted bird), and scikit-learn warns about each such fold.
    call_types = frame["call_type"].to_numpy()
    shuffled = np.random.default_rng(SEED).permutation(labels)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
        if len(np.unique(call_types)) > 1:
            call_type, _, _ = probe_scores(features, call_types, groups, clips, "by_recording")
            row["call_type_balanced_byrec"] = call_type["balanced"]
        permuted, _, _ = probe_scores(features, shuffled, groups, clips, "by_recording")
    row["shuffle_balanced_byrec"] = permuted["balanced"]

    predictions = pd.DataFrame(
        {
            "species": species,
            "subset": subset,
            "model": model,
            "clip_id": clips[tested],
            "true": labels[tested],
            "pred": predicted,
        }
    )
    return row, predictions


def main():
    parser = argparse.ArgumentParser(description="Score every feature type, frozen.")
    parser.add_argument("--species", required=True, choices=common.CONFIG["species"])
    species = parser.parse_args().species

    models = sorted(common.model_dirs(species))
    if not models:
        raise SystemExit(f"No embeddings found for {species}. Run stage 1 and stage 2 first.")

    out_dir = common.ROOT / "results" / species
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path, preds_path = out_dir / "rows.csv", out_dir / "preds.csv"

    done = set()
    if rows_path.exists():
        scored = pd.read_csv(rows_path)
        done = set(zip(scored["subset"], scored["model"], strict=True))

    master = common.read_master(species)
    for subset in common.CONFIG["subsets"][species]:
        keep = set(master.loc[common.subset_mask(master, species, subset), "original_stem"])
        for model in models:
            if (subset, model) in done:
                continue
            frame = common.load_windows(species, model)
            frame = frame[frame["clip"].isin(keep)].reset_index(drop=True)

            row, predictions = score_model(frame, species, subset, model)
            pd.DataFrame([row]).to_csv(
                rows_path, mode="a", index=False, header=not rows_path.exists()
            )
            predictions.to_csv(preds_path, mode="a", index=False, header=not preds_path.exists())
            print(
                f"  [{subset}] {model}: balanced accuracy "
                f"{row['balanced_accuracy_byrec']:.3f} grouped, "
                f"{row['balanced_accuracy_random']:.3f} random",
                flush=True,
            )

    print(f"{species}: done", flush=True)


if __name__ == "__main__":
    main()
