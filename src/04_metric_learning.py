#!/usr/bin/env python
"""
04_metric_learning.py

PURPOSE
    Score the nearest-centroid classifier on the frozen embeddings and after two
    projection heads, and test the detection of individuals absent from
    training (the open set).

USAGE
    python src/04_metric_learning.py --species aa --device cpu
    python src/04_metric_learning.py --species ag --device cpu

    --device       'cuda' or 'cpu'. run_all.sh passes 'cpu', because the CUDA
                   kernels do not give the same numbers on every run.
    --subset       Score one subset only.
    --models       Score these feature types only, separated by commas.
    --results-dir  Write below this directory instead of results/.
                   06_finish_run.py uses the last three for its determinism check.

INPUT
    config.yaml
    data/<species>/metadata/<species>_master.csv
    bacpipe_results/<species>/embeddings/
    mfcc_results/<species>/embeddings/

OUTPUT
    results/<species>/<subset>/metric_learning/
        summary.csv       Closed set: balanced accuracy of the nearest-centroid
                          classifier, for each feature type and method.
        eval_B_folds.csv  Open set: ROC-AUC and the EER among the absent
                          individuals, for each repetition.
        predictions.csv   Closed set: the prediction for every test window.
        by_model/         The same rows, one file for each feature type.

    The methods are 'frozen', 'proto' (prototypical loss) and 'supcon'
    (supervised contrastive loss).

RESUMING
    A feature type with a summary file in by_model/ is skipped. To score it
    again, delete its files from by_model/.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler, normalize

import common

SEED = common.SEED
N_FOLDS = common.N_FOLDS
SETTINGS = common.CONFIG["metric_learning"]
METHODS = ["frozen"] + SETTINGS["losses"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================================
# The projection head
# =============================================================================


class Head(nn.Module):
    """One linear layer, followed by L2 normalisation."""

    def __init__(self, input_dim, projection_dim):
        super().__init__()
        self.layer = nn.Linear(input_dim, projection_dim)

    def forward(self, x):
        return F.normalize(self.layer(x), dim=1)


def supcon_loss(z, y, temperature):
    """Supervised contrastive loss (Khosla et al. 2020).

    Pulls calls of the same bird together and pushes calls of different birds
    apart. z must be L2 normalised.
    """
    n = z.shape[0]
    similarity = (z @ z.T) / temperature
    similarity = similarity - similarity.max(dim=1, keepdim=True).values.detach()

    identity = torch.eye(n, device=z.device)
    exponent = torch.exp(similarity) * (1 - identity)
    log_probability = similarity - torch.log(exponent.sum(1, keepdim=True) + 1e-9)

    positive = (y[:, None] == y[None, :]).float() * (1 - identity)
    positive_count = positive.sum(1)

    per_sample = -(positive * log_probability).sum(1) / (positive_count + 1e-9)
    return (per_sample * (positive_count > 0)).sum() / ((positive_count > 0).sum() + 1e-9)


def proto_loss(z, y, classes, temperature, generator):
    """Prototypical loss (Snell et al. 2017).

    Each bird's calls are split at random into two halves. One half builds the
    bird's mean (its prototype), and the other half is classified by cosine
    similarity to the prototypes.
    """
    support = torch.zeros(len(y), dtype=torch.bool, device=z.device)
    for bird in classes:
        index = (y == bird).nonzero(as_tuple=True)[0]
        k = max(1, int(round(len(index) * SETTINGS["proto_support_fraction"])))
        chosen = index[torch.randperm(len(index), generator=generator, device=z.device)[:k]]
        support[chosen] = True

    prototypes = F.normalize(
        torch.stack([z[(y == bird) & support].mean(0) for bird in classes]), dim=1
    )
    query = ~support
    scores = (z[query] @ prototypes.T) / temperature
    position = {int(bird): i for i, bird in enumerate(classes)}
    target = torch.tensor([position[int(v)] for v in y[query]], device=z.device)
    return F.cross_entropy(scores, target)


def train_head(features, labels, loss_kind, classes):
    """Train one projection head on all training calls at once in each epoch.

    A share of each bird's training calls is set aside to decide when to stop.
    Training stops when the loss on those calls has not improved for
    `patience` epochs, and the weights with the lowest loss are kept.
    """
    # Every head starts from the same seed, so the result of one feature type
    # does not depend on what was trained before it.
    stopping = np.zeros(len(labels), bool)
    picker = np.random.default_rng(SEED)
    for bird in classes:
        index = np.where(labels == bird)[0]
        if len(index) < 2:
            continue
        k = min(max(1, int(round(len(index) * SETTINGS["stop_fraction"]))), len(index) - 1)
        stopping[picker.choice(index, size=k, replace=False)] = True

    position = {bird: i for i, bird in enumerate(classes)}
    codes = np.array([position[v] for v in labels], dtype=np.int64)

    x_train = torch.tensor(features[~stopping], dtype=torch.float32, device=DEVICE)
    y_train = torch.tensor(codes[~stopping], device=DEVICE)
    x_stop = torch.tensor(features[stopping], dtype=torch.float32, device=DEVICE)
    y_stop = torch.tensor(codes[stopping], device=DEVICE)

    class_index = torch.arange(len(classes), device=DEVICE)
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(SEED)
    temperature = SETTINGS["temperature"]

    def loss(z, y):
        if loss_kind == "supcon":
            return supcon_loss(z, y, temperature)
        return proto_loss(z, y, class_index, temperature, generator)

    torch.manual_seed(SEED)  # nn.Linear draws its starting weights from this.
    head = Head(features.shape[1], SETTINGS["projection_dim"]).to(DEVICE)
    optimiser = torch.optim.AdamW(
        head.parameters(), lr=SETTINGS["learning_rate"], weight_decay=SETTINGS["weight_decay"]
    )

    best_loss, best_state, since_improvement = np.inf, None, 0
    for _ in range(SETTINGS["max_epochs"]):
        head.train()
        optimiser.zero_grad()
        loss(head(x_train), y_train).backward()
        optimiser.step()

        head.eval()
        with torch.no_grad():
            stop_loss = loss(head(x_stop), y_stop).item()

        if stop_loss < best_loss - 1e-4:
            best_loss = stop_loss
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            since_improvement = 0
        else:
            since_improvement += 1
            if since_improvement >= SETTINGS["patience"]:
                break

    if best_state:
        head.load_state_dict(best_state)
    head.eval()
    return head


def embed(method, train_x, train_y, other_x, classes):
    """Return the L2 normalised training and other vectors for one method.

    The scaler is fitted on the training calls. For a projection head, the head
    is also trained on them.
    """
    scaler = StandardScaler().fit(train_x)
    x_train = scaler.transform(train_x).astype(np.float32)
    x_other = [scaler.transform(x).astype(np.float32) for x in other_x]
    if method == "frozen":
        return normalize(x_train), [normalize(x) for x in x_other]

    head = train_head(x_train, train_y, method, classes)

    def project(x):
        with torch.no_grad():
            return head(torch.tensor(x, device=DEVICE)).cpu().numpy()

    return project(x_train), [project(x) for x in x_other]


def prototypes(z, labels, classes):
    """Return the L2 normalised mean vector of each bird."""
    return normalize(np.stack([z[labels == bird].mean(0) for bird in classes]))


# =============================================================================
# The two evaluations
# =============================================================================


def closed_set(model, features, labels, groups, clips):
    """Score the nearest-centroid classifier with the recording-grouped folds.

    Every test window is assigned to the bird with the most similar prototype.
    Returns the summary rows and the prediction rows.
    """
    folds = list(GroupKFold(N_FOLDS).split(features, labels, groups))
    summary, predictions = [], []

    for method in METHODS:
        fold_scores, truth, predicted = [], [], []
        for train, test in folds:
            classes = np.unique(labels[train])
            z_train, (z_test,) = embed(
                method, features[train], labels[train], [features[test]], classes
            )
            # A bird whose calls are all in the test fold cannot be predicted.
            keep = np.isin(labels[test], classes)
            prediction = classes[
                (z_test[keep] @ prototypes(z_train, labels[train], classes).T).argmax(1)
            ]
            fold_scores.append(balanced_accuracy_score(labels[test][keep], prediction))
            truth += list(labels[test][keep])
            predicted += list(prediction)
            predictions += [
                {
                    "model": model,
                    "method": method,
                    "clip_id": clips[i],
                    "bird": labels[i],
                    "session": groups[i],
                    "pred": p,
                }
                for i, p in zip(test[keep], prediction, strict=True)
            ]

        summary.append(
            {
                "model": model,
                "method": method,
                "centroid_acc": balanced_accuracy_score(truth, predicted),
                "centroid_acc_sd": float(np.std(fold_scores)),
                "n_windows": len(labels),
                "n_birds": len(np.unique(labels)),
                "n_recordings": len(np.unique(groups)),
            }
        )
    return summary, predictions


def open_set(model, features, labels, groups):
    """Test the detection of individuals absent from training.

    In each repetition, some birds are held out and the rest are known. The
    known birds' recordings are split into training and test recordings. Each
    test call is scored by its highest cosine similarity to a known prototype,
    and the ROC-AUC measures how well that score separates known from absent
    birds. The EER is pairwise matching among the absent birds alone.

    All methods use the same held-out birds and the same recording split in
    each repetition.
    """
    birds = np.unique(labels)
    picker = np.random.default_rng(SEED)
    held_out_sets = [
        picker.choice(birds, SETTINGS["holdout_birds"], replace=False)
        for _ in range(SETTINGS["holdout_repeats"])
    ]
    splitter = np.random.default_rng(SEED + 1)
    known_splits = [
        common.split_known_by_recording(
            np.where(~np.isin(labels, held_out))[0],
            labels,
            groups,
            SETTINGS["known_test_fraction"],
            splitter,
        )
        for held_out in held_out_sets
    ]

    rows = []
    for method in METHODS:
        for repeat, (held_out, (train, known_test)) in enumerate(
            zip(held_out_sets, known_splits, strict=True)
        ):
            absent = np.isin(labels, held_out)
            classes = np.unique(labels[train])
            z_train, (z_known, z_absent) = embed(
                method,
                features[train],
                labels[train],
                [features[known_test], features[absent]],
                classes,
            )

            reference = prototypes(z_train, labels[train], classes)
            score_known = (z_known @ reference.T).max(1)
            score_absent = (z_absent @ reference.T).max(1)
            is_known = np.r_[np.ones(len(score_known)), np.zeros(len(score_absent))]
            auc = roc_auc_score(is_known, np.r_[score_known, score_absent])

            _, eer = common.pair_scores(z_absent, labels[absent], groups[absent])
            rows.append(
                {
                    "model": model,
                    "method": method,
                    "repeat": repeat,
                    "held_out": "|".join(map(str, held_out)),
                    "eer": eer,
                    "open_set_auroc": float(auc),
                }
            )
    return rows


# =============================================================================
# Entry point
# =============================================================================


def write_part(directory, model, kind, rows):
    """Write one feature type's rows for one output, through a temporary file."""
    target = directory / f"{model}.{kind}.csv"
    temporary = target.with_suffix(".csv.part")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    os.replace(temporary, target)


def join_parts(directory, kind, target):
    """Join every feature type's rows for one output, in name order."""
    parts = [pd.read_csv(path) for path in sorted(directory.glob(f"*.{kind}.csv"))]
    if parts:
        pd.concat(parts, ignore_index=True).to_csv(target, index=False)


def main():
    global DEVICE
    parser = argparse.ArgumentParser(description="Score the nearest-centroid classifier.")
    parser.add_argument("--species", required=True, choices=common.CONFIG["species"])
    parser.add_argument("--device", default="", help="'cuda' or 'cpu'.")
    parser.add_argument("--subset", default="", help="Score one subset only.")
    parser.add_argument("--models", default="", help="Feature types, separated by commas.")
    parser.add_argument("--results-dir", default="", help="Write below this directory.")
    args = parser.parse_args()
    DEVICE = args.device or DEVICE

    species = args.species
    models = sorted(common.model_dirs(species))
    if args.models:
        wanted = [name.strip() for name in args.models.split(",") if name.strip()]
        unknown = sorted(set(wanted) - set(models))
        if unknown:
            raise SystemExit(f"No embeddings for: {', '.join(unknown)}.")
        models = sorted(wanted)
    if not models:
        raise SystemExit(f"No embeddings found for {species}. Run stage 1 and stage 2 first.")

    results_root = Path(args.results_dir) if args.results_dir else common.ROOT / "results"
    subsets = [args.subset] if args.subset else list(common.CONFIG["subsets"][species])
    master = common.read_master(species)

    for subset in subsets:
        keep = set(master.loc[common.subset_mask(master, species, subset), "original_stem"])
        out_dir = results_root / species / subset / "metric_learning"
        parts = out_dir / "by_model"
        parts.mkdir(parents=True, exist_ok=True)

        for model in models:
            if (parts / f"{model}.summary.csv").exists():
                continue
            frame = common.load_windows(species, model)
            frame = frame[frame["clip"].isin(keep)].reset_index(drop=True)
            features = np.stack(frame["embedding"].to_list())
            labels = frame["bird"].to_numpy()
            groups = frame["recording"].to_numpy()

            summary, predictions = closed_set(
                model, features, labels, groups, frame["clip"].to_numpy()
            )
            folds = open_set(model, features, labels, groups)

            # The summary file marks the feature type as scored, so it is written last.
            write_part(parts, model, "predictions", predictions)
            write_part(parts, model, "folds", folds)
            write_part(parts, model, "summary", summary)
            print(
                f"  [{subset}] {model}: centroid balanced accuracy "
                + ", ".join(f"{r['method']} {r['centroid_acc']:.3f}" for r in summary),
                flush=True,
            )

        join_parts(parts, "summary", out_dir / "summary.csv")
        join_parts(parts, "folds", out_dir / "eval_B_folds.csv")
        join_parts(parts, "predictions", out_dir / "predictions.csv")


if __name__ == "__main__":
    main()
