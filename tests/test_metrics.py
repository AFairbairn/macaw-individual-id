"""
Tests for the scores, on data whose answer is known.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import common  # noqa: E402


def load(name, filename):
    """Import a stage whose file name starts with a digit."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


score = load("score_frozen", "03_score_frozen.py")


def separable_features(n_birds=4, per_bird=24, recordings=6, dim=8, seed=0):
    """Return calls where each bird sits on its own axis, with some noise.

    Every bird appears in every recording, so every fold of the
    recording-grouped split holds every bird.
    """
    generator = np.random.default_rng(seed)
    features, labels, groups, clips = [], [], [], []
    for bird in range(n_birds):
        centre = np.zeros(dim)
        centre[bird] = 6.0
        for call in range(per_bird):
            features.append(centre + generator.normal(0, 0.3, dim))
            labels.append(f"bird{bird}")
            groups.append(f"rec{call % recordings}")
            clips.append(f"bird{bird}_call{call}")
    return np.array(features), np.array(labels), np.array(groups), np.array(clips)


def test_per_call_takes_the_majority_of_the_windows():
    truth, predicted = score.per_call(
        ["c1", "c1", "c1", "c2"], ["a", "a", "a", "b"], ["a", "b", "a", "a"]
    )
    assert truth == ["a", "b"]
    assert predicted == ["a", "a"]


def test_probe_separates_clean_birds():
    features, labels, groups, clips = separable_features()
    scores, _, _ = score.probe_scores(features, labels, groups, clips, "by_recording")
    assert scores["balanced"] > 0.9
    assert scores["accuracy"] > 0.9
    assert scores["macro_f1"] > 0.9


def test_permuted_labels_give_chance():
    features, labels, groups, clips = separable_features()
    shuffled = np.random.default_rng(0).permutation(labels)
    scores, _, _ = score.probe_scores(features, shuffled, groups, clips, "by_recording")
    assert scores["balanced"] < 1 / 4 + 0.15


def test_pair_scores_separate_clean_birds_and_not_noise():
    features, labels, groups, _ = separable_features()
    auc, eer = common.pair_scores(normalize(features), labels, groups)
    assert auc > 0.99
    assert eer < 0.05

    noise = np.random.default_rng(1).normal(0, 1, features.shape)
    auc, _ = common.pair_scores(normalize(noise), labels, groups)
    assert 0.4 < auc < 0.6


def test_pair_scores_leave_out_same_recording_pairs():
    # Two birds. The only same-bird pairs share a recording, so no pair is left.
    vectors = normalize(np.eye(4))
    labels = np.array(["a", "a", "b", "b"])
    groups = np.array(["r1", "r1", "r2", "r2"])
    auc, eer = common.pair_scores(vectors, labels, groups)
    assert np.isnan(auc) and np.isnan(eer)


def test_pairwise_matching_carries_a_fold_spread():
    features, labels, groups, _ = separable_features()
    result = score.pairwise_matching(features, labels, groups)
    assert result["verification_auc"] > 0.95
    assert np.isfinite(result["verification_auc_sd"])


def test_clustering_recovers_clean_birds():
    features, labels, _, _ = separable_features()
    assert score.clustering_ami(features, labels) > 0.9
