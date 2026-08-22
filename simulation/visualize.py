"""CLI: generate signal/spectrum/feature-distribution plots used in the README and docs.

Example
-------
    python -m simulation.visualize --dataset data/vibration_dataset.npz

Writes to ``results/plots/``:

- ``sample_signals.png``     -- one representative raw window per class
- ``fft_spectrum.png``       -- magnitude spectrum of the same three windows
- ``feature_distributions.png`` -- per-class distribution of the deployed features
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml.dataset import select_features
from simulation.config import CLASS_NAMES, SAMPLE_RATE_HZ, SELECTED_FEATURE_NAMES
from simulation.preprocessing import compute_fft_magnitude, preprocess_window

DEFAULT_DATASET_PATH = Path("data/vibration_dataset.npz")
PLOTS_DIR = Path("results/plots")

_CLASS_COLORS = {"NORMAL": "#2b8a3e", "WARNING": "#e8890c", "ANOMALY": "#c92a2a"}


def _load(dataset_path: Path) -> dict[str, np.ndarray]:
    with np.load(dataset_path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def _pick_one_per_class(raw_windows: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    picks = {}
    for label, name in enumerate(CLASS_NAMES):
        idx = np.where(labels == label)[0][0]
        picks[name] = raw_windows[idx]
    return picks


def plot_sample_signals(picks: dict[str, np.ndarray], sample_rate_hz: float, output_path: Path) -> None:
    fig, axes = plt.subplots(len(picks), 1, figsize=(9, 7), sharex=True)
    for ax, (name, window) in zip(axes, picks.items()):
        t_ms = np.arange(len(window)) / sample_rate_hz * 1000.0
        ax.plot(t_ms, window, color=_CLASS_COLORS[name], linewidth=1.0)
        ax.set_ylabel(name)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time (ms)")
    fig.suptitle("Representative Raw Vibration Windows per Class")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_fft_spectrum(picks: dict[str, np.ndarray], sample_rate_hz: float, output_path: Path) -> None:
    fig, axes = plt.subplots(len(picks), 1, figsize=(9, 7), sharex=True)
    for ax, (name, window) in zip(axes, picks.items()):
        preprocessed = preprocess_window(window, sample_rate_hz)
        magnitude, freqs = compute_fft_magnitude(preprocessed, sample_rate_hz)
        ax.plot(freqs, magnitude, color=_CLASS_COLORS[name], linewidth=1.0)
        ax.set_ylabel(name)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Frequency (Hz)")
    fig.suptitle("FFT Magnitude Spectrum per Class")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_feature_distributions(
    features: np.ndarray,
    labels: np.ndarray,
    feature_names: tuple[str, ...],
    output_path: Path,
) -> None:
    n_features = len(feature_names)
    n_cols = 4
    n_rows = int(np.ceil(n_features / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.2 * n_rows))
    axes = np.atleast_1d(axes).flatten()

    for i, feature_name in enumerate(feature_names):
        ax = axes[i]
        data_per_class = [features[labels == label, i] for label in range(len(CLASS_NAMES))]
        bplot = ax.boxplot(data_per_class, tick_labels=list(CLASS_NAMES), patch_artist=True)
        for patch, name in zip(bplot["boxes"], CLASS_NAMES):
            patch.set_facecolor(_CLASS_COLORS[name])
            patch.set_alpha(0.6)
        ax.set_title(feature_name)
        ax.grid(alpha=0.3)

    for j in range(n_features, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Deployed Feature Distributions by Class")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def generate_all_plots(dataset_path: Path) -> list[Path]:
    raw = _load(dataset_path)
    picks = _pick_one_per_class(raw["raw_windows"], raw["labels"])

    stored_names = [n.decode() if isinstance(n, bytes) else str(n) for n in raw["feature_names"]]
    selected_features = select_features(
        raw["features"].astype(np.float64), np.array(stored_names), SELECTED_FEATURE_NAMES
    )

    outputs = [
        PLOTS_DIR / "sample_signals.png",
        PLOTS_DIR / "fft_spectrum.png",
        PLOTS_DIR / "feature_distributions.png",
    ]
    plot_sample_signals(picks, SAMPLE_RATE_HZ, outputs[0])
    plot_fft_spectrum(picks, SAMPLE_RATE_HZ, outputs[1])
    plot_feature_distributions(selected_features, raw["labels"], SELECTED_FEATURE_NAMES, outputs[2])
    return outputs


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    outputs = generate_all_plots(args.dataset)
    for path in outputs:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
