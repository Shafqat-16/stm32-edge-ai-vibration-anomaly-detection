"""CLI: evaluate the selected model on the held-out test split.

Example
-------
    python -m ml.evaluate --dataset data/vibration_dataset.npz

Loads whichever model ``ml.train`` selected (from
``results/models/selected_model.txt``), runs it on the test split, and
writes:

- ``results/metrics/test_metrics.json`` -- accuracy, macro/weighted
  precision/recall/F1, and the full ``sklearn`` classification report.
- ``results/plots/confusion_matrix.png``

All numbers come from one execution of this script against the test
split produced by ``ml.dataset.make_splits``; nothing here is hand-edited.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from ml.dataset import make_splits
from ml.model import SmallMLP
from simulation.config import CLASS_NAMES

DEFAULT_DATASET_PATH = Path("data/vibration_dataset.npz")
RESULTS_DIR = Path("results")
MODELS_DIR = RESULTS_DIR / "models"
METRICS_DIR = RESULTS_DIR / "metrics"
PLOTS_DIR = RESULTS_DIR / "plots"


def load_selected_model():
    selected_name = (MODELS_DIR / "selected_model.txt").read_text().strip()

    if selected_name == "small_mlp":
        data = np.load(MODELS_DIR / "small_mlp.npz")
        model = SmallMLP(
            input_dim=int(data["input_dim"]),
            hidden_dim=int(data["hidden_dim"]),
            num_classes=int(data["num_classes"]),
        )
        model.w1, model.b1 = data["w1"], data["b1"]
        model.w2, model.b2 = data["w2"], data["b2"]
        return selected_name, model

    return selected_name, joblib.load(MODELS_DIR / f"{selected_name}.joblib")


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix -- Test Split")

    threshold = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > threshold else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_model(dataset_path: Path) -> dict:
    splits = make_splits(dataset_path)
    selected_name, model = load_selected_model()

    predictions = model.predict(splits.x_test)
    report = classification_report(
        splits.y_test, predictions, target_names=list(CLASS_NAMES), output_dict=True, zero_division=0
    )
    cm = confusion_matrix(splits.y_test, predictions)

    plot_confusion_matrix(cm, list(CLASS_NAMES), PLOTS_DIR / "confusion_matrix.png")

    metrics = {
        "selected_model": selected_name,
        "test_set_size": len(splits.y_test),
        "accuracy": report["accuracy"],
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {
            class_name: report[class_name] for class_name in CLASS_NAMES
        },
        "confusion_matrix": cm.tolist(),
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_DIR / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    metrics = evaluate_model(args.dataset)

    print(f"Selected model: {metrics['selected_model']}")
    print(f"Test set size:  {metrics['test_set_size']}")
    print(f"Accuracy:       {metrics['accuracy']:.4f}")
    print(f"Macro F1:       {metrics['macro_f1']:.4f}")
    print("\nPer-class:")
    for class_name in CLASS_NAMES:
        row = metrics["per_class"][class_name]
        print(
            f"  {class_name:8s} precision={row['precision']:.3f} "
            f"recall={row['recall']:.3f} f1={row['f1-score']:.3f} support={int(row['support'])}"
        )
    print(f"\nConfusion matrix plot: {PLOTS_DIR / 'confusion_matrix.png'}")
    print(f"Metrics JSON:          {METRICS_DIR / 'test_metrics.json'}")


if __name__ == "__main__":
    main()
