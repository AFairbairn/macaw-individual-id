"""
Tests for the splits: no recording is on both sides of a split, and every fold
holds every bird in its training part.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())
sys.path.insert(0, str(ROOT / "src"))
import common  # noqa: E402


def load_master(species):
    """Return the master table of one species."""
    return common.read_master(species)


def subsets_for(species):
    """Yield each (name, table) subset that the pipeline scores."""
    master = load_master(species)
    for name, rule in CONFIG["subsets"][species].items():
        if rule is None:
            yield name, master
        else:
            column, value = next(iter(rule.items()))
            yield name, master[master[column] == value]


ALL_SUBSETS = [(species, name) for species in CONFIG["species"] for name, _ in subsets_for(species)]


@pytest.mark.parametrize("species,subset", ALL_SUBSETS)
def test_no_recording_spans_the_split(species, subset):
    """No recording appears in both the training part and the test part."""
    table = dict(subsets_for(species))[subset]
    labels = table["bird"].to_numpy()
    groups = table["recording_id"].to_numpy()

    splitter = GroupKFold(n_splits=CONFIG["split"]["n_folds"])
    for fold, (train, test) in enumerate(splitter.split(np.zeros(len(labels)), labels, groups)):
        shared = set(groups[train]) & set(groups[test])
        assert not shared, (
            f"{species}/{subset} fold {fold}: "
            f"{len(shared)} recording(s) appear in both the train set and the "
            f"test set. Example: {sorted(shared)[:3]}"
        )


@pytest.mark.parametrize("species,subset", ALL_SUBSETS)
def test_every_fold_is_scored(species, subset):
    """Every fold holds every bird in its training part, so no fold is skipped."""
    table = dict(subsets_for(species))[subset]
    labels = table["bird"].to_numpy()
    groups = table["recording_id"].to_numpy()
    n_birds = len(np.unique(labels))
    n_folds = CONFIG["split"]["n_folds"]

    scored = sum(
        len(np.unique(labels[train])) == n_birds
        for train, _ in GroupKFold(n_splits=n_folds).split(np.zeros(len(labels)), labels, groups)
    )
    assert scored == n_folds, (
        f"{species}/{subset}: only {scored} of {n_folds} folds are scored. "
        f"A fold was dropped because its train set is missing a bird."
    )


@pytest.mark.parametrize("species,subset", ALL_SUBSETS)
def test_known_split_keeps_recordings_apart(species, subset):
    """The open-set split of the known birds keeps each recording in one part.

    Every known call is used once, and every known bird with two or more
    recordings has calls in both parts.
    """
    table = dict(subsets_for(species))[subset]
    labels = table["bird"].to_numpy()
    groups = table["recording_id"].to_numpy()
    generator = np.random.default_rng(CONFIG["seed"])
    birds = np.unique(labels)

    for _ in range(5):
        held_out = generator.choice(birds, 3, replace=False)
        known_index = np.where(~np.isin(labels, held_out))[0]
        train, test = common.split_known_by_recording(known_index, labels, groups, 0.2, generator)

        shared = set(groups[train]) & set(groups[test])
        assert not shared, (
            f"{species}/{subset}: {len(shared)} recording(s) appear in both the "
            f"train part and the test part. Example: {sorted(shared)[:3]}"
        )
        assert sorted(np.concatenate([train, test])) == sorted(known_index), (
            f"{species}/{subset}: the two parts do not hold every known call once."
        )
        for bird in np.unique(labels[known_index]):
            n_recordings = len(np.unique(groups[known_index][labels[known_index] == bird]))
            if n_recordings >= 2:
                assert np.any(labels[train] == bird) and np.any(labels[test] == bird), (
                    f"{species}/{subset}: bird {bird} has {n_recordings} recordings "
                    f"but is missing from one part."
                )
