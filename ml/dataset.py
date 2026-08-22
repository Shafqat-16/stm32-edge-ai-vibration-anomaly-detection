"""Load a generated dataset and produce train/validation/test splits.

Standardization (z-score) is fit on the training split only and re-used
for validation/test/deployment, and its ``mean``/``std`` are treated as
model artifacts: they are saved alongside the trained model and burned
into the exported C model (see ``ml/export_tflite.py``), because the
firmware must apply the exact same normalization the model was trained
on before quantized inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from simulation.config import FULL_FEATURE_NAMES, SELECTED_FEATURE_NAMES


@dataclass
class DatasetSplits:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    feature_names: tuple[str, ...]


def load_raw_dataset(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def select_features(
    features: np.ndarray,
    stored_feature_names: np.ndarray,
    selected_names: tuple[str, ...] = SELECTED_FEATURE_NAMES,
) -> np.ndarray:
    """Pick out the deployed feature subset, in the deployed order.

    ``stored_feature_names`` comes from the ``.npz`` file (it records
    ``FULL_FEATURE_NAMES`` at generation time) so this is robust even if
    the full feature catalogue changes order in the future.
    """
    name_to_index = {name: i for i, name in enumerate(stored_feature_names)}
    missing = [n for n in selected_names if n not in name_to_index]
    if missing:
        raise KeyError(f"selected feature(s) not present in dataset: {missing}")
    indices = [name_to_index[n] for n in selected_names]
    return features[:, indices]


def make_splits(
    path: Path,
    selected_names: tuple[str, ...] = SELECTED_FEATURE_NAMES,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    random_seed: int = 42,
) -> DatasetSplits:
    raw = load_raw_dataset(path)
    stored_names = [n.decode() if isinstance(n, bytes) else str(n) for n in raw["feature_names"]]
    x = select_features(raw["features"].astype(np.float64), np.array(stored_names), selected_names)
    y = raw["labels"]

    x_train, x_rest, y_train, y_rest = train_test_split(
        x, y, test_size=val_fraction + test_fraction, random_state=random_seed, stratify=y
    )
    relative_test_fraction = test_fraction / (val_fraction + test_fraction)
    x_val, x_test, y_val, y_test = train_test_split(
        x_rest, y_rest, test_size=relative_test_fraction, random_state=random_seed, stratify=y_rest
    )

    feature_mean = x_train.mean(axis=0)
    feature_std = x_train.std(axis=0)
    feature_std = np.where(feature_std < 1e-8, 1.0, feature_std)  # guard constant features

    def normalize(arr: np.ndarray) -> np.ndarray:
        return (arr - feature_mean) / feature_std

    return DatasetSplits(
        x_train=normalize(x_train).astype(np.float32),
        y_train=y_train,
        x_val=normalize(x_val).astype(np.float32),
        y_val=y_val,
        x_test=normalize(x_test).astype(np.float32),
        y_test=y_test,
        feature_mean=feature_mean.astype(np.float32),
        feature_std=feature_std.astype(np.float32),
        feature_names=tuple(selected_names),
    )


__all__ = ["FULL_FEATURE_NAMES", "DatasetSplits", "load_raw_dataset", "make_splits", "select_features"]
