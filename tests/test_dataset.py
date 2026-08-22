"""Tests for dataset generation and train/val/test splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml.dataset import make_splits, select_features
from simulation.config import (
    CLASS_NAMES,
    FULL_FEATURE_NAMES,
    SELECTED_FEATURE_NAMES,
    SignalGeneratorConfig,
)
from simulation.generate_dataset import generate_dataset, save_dataset


@pytest.fixture(scope="module")
def small_dataset_path(tmp_path_factory) -> Path:
    cfg = SignalGeneratorConfig(random_seed=42)
    dataset = generate_dataset(samples_per_class=60, cfg=cfg)
    path = tmp_path_factory.mktemp("data") / "small_dataset.npz"
    save_dataset(dataset, path)
    return path


class TestGenerateDataset:
    def test_shapes_and_label_balance(self):
        cfg = SignalGeneratorConfig(random_seed=1, window_size=128)
        dataset = generate_dataset(samples_per_class=20, cfg=cfg)
        assert dataset["raw_windows"].shape == (60, 128)
        assert dataset["features"].shape == (60, len(FULL_FEATURE_NAMES))
        assert dataset["labels"].shape == (60,)
        counts = np.bincount(dataset["labels"], minlength=len(CLASS_NAMES))
        np.testing.assert_array_equal(counts, [20, 20, 20])

    def test_reproducible_with_same_seed(self):
        cfg = SignalGeneratorConfig(random_seed=99)
        a = generate_dataset(samples_per_class=10, cfg=cfg)
        b = generate_dataset(samples_per_class=10, cfg=cfg)
        np.testing.assert_array_equal(a["raw_windows"], b["raw_windows"])
        np.testing.assert_array_equal(a["labels"], b["labels"])

    def test_all_features_finite(self):
        cfg = SignalGeneratorConfig(random_seed=5)
        dataset = generate_dataset(samples_per_class=30, cfg=cfg)
        assert np.all(np.isfinite(dataset["features"]))

    def test_save_and_reload_roundtrip(self, tmp_path):
        cfg = SignalGeneratorConfig(random_seed=2)
        dataset = generate_dataset(samples_per_class=5, cfg=cfg)
        path = tmp_path / "roundtrip.npz"
        save_dataset(dataset, path)
        with np.load(path) as reloaded:
            np.testing.assert_array_equal(reloaded["labels"], dataset["labels"])
            np.testing.assert_array_equal(reloaded["raw_windows"], dataset["raw_windows"])


class TestSelectFeatures:
    def test_selects_correct_columns_in_order(self):
        stored_names = np.array(["b", "a", "c"])
        features = np.array([[10.0, 20.0, 30.0], [1.0, 2.0, 3.0]])
        selected = select_features(features, stored_names, selected_names=("a", "c", "b"))
        np.testing.assert_array_equal(selected, [[20.0, 30.0, 10.0], [2.0, 3.0, 1.0]])

    def test_raises_on_missing_feature(self):
        stored_names = np.array(["a", "b"])
        features = np.zeros((2, 2))
        with pytest.raises(KeyError):
            select_features(features, stored_names, selected_names=("a", "does_not_exist"))


class TestMakeSplits:
    def test_split_sizes_sum_to_total(self, small_dataset_path):
        splits = make_splits(small_dataset_path, val_fraction=0.2, test_fraction=0.2)
        total = len(splits.y_train) + len(splits.y_val) + len(splits.y_test)
        assert total == 180  # 60 samples/class * 3 classes

    def test_feature_dimension_matches_selected_names(self, small_dataset_path):
        splits = make_splits(small_dataset_path)
        assert splits.x_train.shape[1] == len(SELECTED_FEATURE_NAMES)
        assert splits.feature_names == SELECTED_FEATURE_NAMES

    def test_train_split_is_standardized(self, small_dataset_path):
        splits = make_splits(small_dataset_path)
        np.testing.assert_allclose(splits.x_train.mean(axis=0), 0.0, atol=1e-5)
        np.testing.assert_allclose(splits.x_train.std(axis=0), 1.0, atol=1e-4)

    def test_splits_are_stratified(self, small_dataset_path):
        splits = make_splits(small_dataset_path)
        for labels in (splits.y_train, splits.y_val, splits.y_test):
            counts = np.bincount(labels, minlength=len(CLASS_NAMES))
            # With balanced classes and stratified splitting, no class
            # should be absent or wildly over-represented in any split.
            assert np.all(counts > 0)
            assert counts.max() / counts.min() < 2.0

    def test_deterministic_given_seed(self, small_dataset_path):
        a = make_splits(small_dataset_path, random_seed=7)
        b = make_splits(small_dataset_path, random_seed=7)
        np.testing.assert_array_equal(a.x_train, b.x_train)
        np.testing.assert_array_equal(a.y_train, b.y_train)
