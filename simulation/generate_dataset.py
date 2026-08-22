"""CLI: generate a labeled vibration dataset (raw windows + extracted features).

Example
-------
    python -m simulation.generate_dataset \\
        --samples-per-class 2000 --seed 42 --output data/vibration_dataset.npz

Reproducibility: the dataset is fully determined by ``--seed`` and the
parameter ranges in ``simulation/config.py::SignalGeneratorConfig``. Running
the command above twice with the same arguments produces byte-identical
output.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from simulation.config import CLASS_NAMES, FULL_FEATURE_NAMES, SignalGeneratorConfig
from simulation.feature_extraction import compute_features, features_to_vector
from simulation.signal_generator import generate_window


def generate_dataset(
    samples_per_class: int,
    cfg: SignalGeneratorConfig,
) -> dict[str, np.ndarray]:
    """Generate raw windows, feature vectors, and labels for all classes.

    Returns a dict with keys ``raw_windows``, ``features``, ``labels``,
    ``feature_names`` -- the same layout persisted to the ``.npz`` file.
    """
    rng = np.random.default_rng(cfg.random_seed)

    labels = np.repeat(np.arange(len(CLASS_NAMES)), samples_per_class)
    rng.shuffle(labels)

    n = len(labels)
    raw_windows = np.empty((n, cfg.window_size), dtype=np.float64)
    features = np.empty((n, len(FULL_FEATURE_NAMES)), dtype=np.float32)

    for i, label in enumerate(labels):
        window = generate_window(int(label), cfg, rng)
        raw_windows[i] = window
        feature_dict = compute_features(window, cfg.sample_rate_hz)
        features[i] = features_to_vector(feature_dict, FULL_FEATURE_NAMES)

    return {
        "raw_windows": raw_windows,
        "features": features,
        "labels": labels.astype(np.int64),
        "feature_names": np.array(FULL_FEATURE_NAMES),
    }


def save_dataset(dataset: dict[str, np.ndarray], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **dataset)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-per-class", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-rate-hz", type=int, default=None)
    parser.add_argument("--window-size", type=int, default=None)
    parser.add_argument(
        "--output", type=Path, default=Path("data/vibration_dataset.npz")
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    cfg_kwargs = {"random_seed": args.seed}
    if args.sample_rate_hz is not None:
        cfg_kwargs["sample_rate_hz"] = args.sample_rate_hz
    if args.window_size is not None:
        cfg_kwargs["window_size"] = args.window_size
    cfg = SignalGeneratorConfig(**cfg_kwargs)

    start = time.perf_counter()
    dataset = generate_dataset(args.samples_per_class, cfg)
    elapsed_s = time.perf_counter() - start

    save_dataset(dataset, args.output)

    total = len(dataset["labels"])
    counts = np.bincount(dataset["labels"], minlength=len(CLASS_NAMES))
    print(f"Generated {total} windows in {elapsed_s:.2f}s -> {args.output}")
    for name, count in zip(CLASS_NAMES, counts):
        print(f"  {name:8s}: {count}")


if __name__ == "__main__":
    main()
