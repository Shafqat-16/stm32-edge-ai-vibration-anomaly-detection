"""CLI: train and compare candidate classifiers, then persist the selected model.

Example
-------
    python -m ml.train --dataset data/vibration_dataset.npz

Trains :class:`ml.model.LogisticRegressionModel`,
:class:`ml.model.DecisionTreeModel`, and :class:`ml.model.SmallMLP` on the
same train/validation split, reports validation accuracy/macro-F1 and an
approximate deployed parameter footprint for each, and selects the model
with the best macro-F1 as the deployment candidate (ties broken toward
the smaller footprint). Everything -- trained model weights, the
comparison table, and MLP training curves -- is written to ``results/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score

from ml.dataset import make_splits
from ml.model import DecisionTreeModel, LogisticRegressionModel, SmallMLP
from simulation.config import CLASS_NAMES, NUM_CLASSES, SELECTED_FEATURE_NAMES

DEFAULT_DATASET_PATH = Path("data/vibration_dataset.npz")
RESULTS_DIR = Path("results")
MODELS_DIR = RESULTS_DIR / "models"
METRICS_DIR = RESULTS_DIR / "metrics"


def _evaluate(model, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    predictions = model.predict(x)
    accuracy = float(np.mean(predictions == y))
    macro_f1 = float(f1_score(y, predictions, average="macro"))
    return {"accuracy": accuracy, "macro_f1": macro_f1}


def train_all(
    dataset_path: Path,
    mlp_hidden_dim: int = 16,
    mlp_epochs: int = 700,
    mlp_learning_rate: float = 0.3,
    random_seed: int = 42,
):
    splits = make_splits(dataset_path, random_seed=random_seed)

    logistic = LogisticRegressionModel(num_classes=NUM_CLASSES, random_seed=random_seed)
    logistic.fit(splits.x_train, splits.y_train)

    tree = DecisionTreeModel(num_classes=NUM_CLASSES, max_depth=5, random_seed=random_seed)
    tree.fit(splits.x_train, splits.y_train)

    mlp = SmallMLP(
        input_dim=len(SELECTED_FEATURE_NAMES),
        hidden_dim=mlp_hidden_dim,
        num_classes=NUM_CLASSES,
        random_seed=random_seed,
    )
    history = mlp.fit(
        splits.x_train,
        splits.y_train,
        splits.x_val,
        splits.y_val,
        epochs=mlp_epochs,
        learning_rate=mlp_learning_rate,
        verbose=False,
    )

    candidates = {
        logistic.name: logistic,
        tree.name: tree,
        mlp.name: mlp,
    }

    comparison = {}
    for model_name, model in candidates.items():
        val_metrics = _evaluate(model, splits.x_val, splits.y_val)
        comparison[model_name] = {
            **val_metrics,
            "approximate_parameter_bytes": model.approximate_parameter_bytes(),
        }

    best_name = max(
        comparison,
        key=lambda name: (comparison[name]["macro_f1"], -comparison[name]["approximate_parameter_bytes"]),
    )

    return candidates, comparison, best_name, splits, history


def save_artifacts(candidates, comparison, best_name, splits, history) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(candidates["logistic_regression"], MODELS_DIR / "logistic_regression.joblib")
    joblib.dump(candidates["decision_tree"], MODELS_DIR / "decision_tree.joblib")

    mlp = candidates["small_mlp"]
    np.savez(
        MODELS_DIR / "small_mlp.npz",
        w1=mlp.w1, b1=mlp.b1, w2=mlp.w2, b2=mlp.b2,
        input_dim=mlp.input_dim, hidden_dim=mlp.hidden_dim, num_classes=mlp.num_classes,
    )

    np.savez(
        MODELS_DIR / "normalization.npz",
        feature_mean=splits.feature_mean,
        feature_std=splits.feature_std,
        feature_names=np.array(splits.feature_names),
    )

    with open(METRICS_DIR / "model_comparison.json", "w") as f:
        json.dump({"comparison": comparison, "selected_model": best_name}, f, indent=2)

    with open(METRICS_DIR / "mlp_training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    with open(MODELS_DIR / "selected_model.txt", "w") as f:
        f.write(best_name + "\n")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=700)
    parser.add_argument("--learning-rate", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if not args.dataset.exists():
        raise SystemExit(
            f"Dataset not found at {args.dataset}. Generate it first with:\n"
            f"  python -m simulation.generate_dataset --output {args.dataset}"
        )

    candidates, comparison, best_name, splits, history = train_all(
        args.dataset,
        mlp_hidden_dim=args.hidden_dim,
        mlp_epochs=args.epochs,
        mlp_learning_rate=args.learning_rate,
        random_seed=args.seed,
    )
    save_artifacts(candidates, comparison, best_name, splits, history)

    print("Validation comparison:")
    header = f"{'model':22s} {'accuracy':>9s} {'macro_f1':>9s} {'param_bytes':>12s}"
    print(header)
    for name, metrics in comparison.items():
        marker = " *" if name == best_name else "  "
        print(
            f"{name:22s} {metrics['accuracy']:9.4f} {metrics['macro_f1']:9.4f} "
            f"{metrics['approximate_parameter_bytes']:12d}{marker}"
        )
    print(f"\nSelected model for deployment: {best_name}")
    print(f"Classes: {CLASS_NAMES}")


if __name__ == "__main__":
    main()
