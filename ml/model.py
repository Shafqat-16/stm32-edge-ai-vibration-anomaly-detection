"""Candidate classifiers evaluated for on-device deployment.

Three model families are implemented behind a common interface
(``fit``, ``predict``, ``predict_proba``, ``approximate_parameter_bytes``)
so ``ml/train.py`` can compare them on equal footing:

``LogisticRegressionModel``
    A linear baseline. Cheapest possible inference (one matrix-vector
    product), but can only express a linear decision boundary between
    classes.

``DecisionTreeModel``
    A shallow decision tree. Non-linear, very cheap to evaluate
    (a handful of comparisons), but boundaries are axis-aligned
    rectangles, which is a poor fit for features that separate classes
    jointly (e.g. crest factor *and* dominant frequency together).

``SmallMLP``
    A single-hidden-layer perceptron trained here with plain NumPy
    (forward/backward pass implemented by hand, no autodiff framework).
    Hand-rolling it keeps the exact arithmetic of the forward pass under
    our control, which matters because that same arithmetic has to be
    reproduced, instruction for instruction, by the int8 fixed-point
    engine in ``firmware/src/inference.c``. A framework-trained model
    would still need this treatment before it could be quantized and
    exported by hand.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class LogisticRegressionModel:
    """Multinomial logistic regression baseline."""

    name = "logistic_regression"

    def __init__(self, num_classes: int, random_seed: int = 42):
        self.num_classes = num_classes
        self._clf = LogisticRegression(max_iter=2000, random_state=random_seed)

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self._clf.fit(x, y)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self._clf.predict(x)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self._clf.predict_proba(x)

    def approximate_parameter_count(self) -> int:
        coef = self._clf.coef_
        intercept = self._clf.intercept_
        return int(coef.size + intercept.size)

    def approximate_parameter_bytes(self) -> int:
        return self.approximate_parameter_count() * 4  # float32 weights


class DecisionTreeModel:
    """Shallow decision tree baseline (bounded depth for embedded feasibility)."""

    name = "decision_tree"

    def __init__(self, num_classes: int, max_depth: int = 5, random_seed: int = 42):
        self.num_classes = num_classes
        self._clf = DecisionTreeClassifier(max_depth=max_depth, random_state=random_seed)

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self._clf.fit(x, y)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self._clf.predict(x)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self._clf.predict_proba(x)

    def approximate_parameter_count(self) -> int:
        return int(self._clf.tree_.node_count)

    def approximate_parameter_bytes(self) -> int:
        # Each node: feature index (uint8) + threshold (float32) + 2 child
        # indices (uint8 each, tree has < 256 nodes at this depth).
        return self.approximate_parameter_count() * (1 + 4 + 2)


@dataclass
class SmallMLP:
    """Single-hidden-layer MLP with a hand-written forward/backward pass.

    Architecture: ``input_dim -> hidden_dim (ReLU) -> num_classes (softmax)``.
    Deliberately small: with ``input_dim=7`` and ``hidden_dim=16`` this is
    ``7*16 + 16 + 16*3 + 3 = 179`` parameters, versus the thousands to
    millions typical of general-purpose TinyML image/audio models. The
    classification task here (3-class, 7 hand-engineered features) does
    not need more capacity than that, and a larger network would only add
    flash/RAM cost and inference latency with no accuracy benefit.
    """

    input_dim: int
    hidden_dim: int
    num_classes: int
    random_seed: int = 42
    name: str = field(default="small_mlp", init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.random_seed)
        # He initialization, appropriate for ReLU hidden units.
        self.w1 = rng.normal(0, np.sqrt(2.0 / self.input_dim), size=(self.hidden_dim, self.input_dim)).astype(np.float32)
        self.b1 = np.zeros(self.hidden_dim, dtype=np.float32)
        self.w2 = rng.normal(0, np.sqrt(2.0 / self.hidden_dim), size=(self.num_classes, self.hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(self.num_classes, dtype=np.float32)

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (hidden_post_relu, logits) for a batch ``x`` of shape [N, input_dim]."""
        pre_activation = x @ self.w1.T + self.b1
        hidden = np.maximum(pre_activation, 0.0)
        logits = hidden @ self.w2.T + self.b2
        return hidden, logits

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        _, logits = self.forward(x)
        return softmax(logits)

    def predict(self, x: np.ndarray) -> np.ndarray:
        _, logits = self.forward(x)
        return np.argmax(logits, axis=-1)

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        epochs: int = 200,
        batch_size: int = 32,
        learning_rate: float = 0.05,
        l2_weight_decay: float = 1e-4,
        verbose: bool = False,
    ) -> list[dict[str, float]]:
        """Train with mini-batch gradient descent on softmax cross-entropy.

        Returns the per-epoch training history (loss/accuracy, and
        validation loss/accuracy when ``x_val``/``y_val`` are given) so
        ``ml/train.py`` can plot learning curves.
        """
        rng = np.random.default_rng(self.random_seed)
        n = x.shape[0]
        one_hot = np.eye(self.num_classes, dtype=np.float32)[y]
        history: list[dict[str, float]] = []

        for epoch in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                batch_idx = order[start:start + batch_size]
                xb, yb = x[batch_idx], one_hot[batch_idx]
                batch_n = xb.shape[0]

                pre_activation = xb @ self.w1.T + self.b1
                hidden = np.maximum(pre_activation, 0.0)
                logits = hidden @ self.w2.T + self.b2
                probs = softmax(logits)

                grad_logits = (probs - yb) / batch_n
                grad_w2 = grad_logits.T @ hidden + l2_weight_decay * self.w2
                grad_b2 = grad_logits.sum(axis=0)

                grad_hidden = grad_logits @ self.w2
                grad_hidden[pre_activation <= 0] = 0.0
                grad_w1 = grad_hidden.T @ xb + l2_weight_decay * self.w1
                grad_b1 = grad_hidden.sum(axis=0)

                self.w2 -= learning_rate * grad_w2
                self.b2 -= learning_rate * grad_b2
                self.w1 -= learning_rate * grad_w1
                self.b1 -= learning_rate * grad_b1

            _, train_logits = self.forward(x)
            train_loss = _cross_entropy(train_logits, y)
            train_acc = float(np.mean(np.argmax(train_logits, axis=-1) == y))
            epoch_stats = {"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc}

            if x_val is not None and y_val is not None:
                _, val_logits = self.forward(x_val)
                epoch_stats["val_loss"] = _cross_entropy(val_logits, y_val)
                epoch_stats["val_accuracy"] = float(np.mean(np.argmax(val_logits, axis=-1) == y_val))

            history.append(epoch_stats)
            if verbose and (epoch % 20 == 0 or epoch == epochs - 1):
                print(f"epoch {epoch:4d}  {epoch_stats}")

        return history

    def approximate_parameter_count(self) -> int:
        return int(self.w1.size + self.b1.size + self.w2.size + self.b2.size)

    def approximate_parameter_bytes(self) -> int:
        # Deployed weights are int8 (1 byte); biases are int32 (4 bytes)
        # accumulator-scale values. This mirrors the layout exported by
        # ml/export_tflite.py, not the float32 training-time size.
        weight_bytes = (self.w1.size + self.w2.size) * 1
        bias_bytes = (self.b1.size + self.b2.size) * 4
        return int(weight_bytes + bias_bytes)


def _cross_entropy(logits: np.ndarray, y: np.ndarray) -> float:
    probs = softmax(logits)
    n = logits.shape[0]
    correct_probs = probs[np.arange(n), y]
    return float(-np.mean(np.log(np.clip(correct_probs, 1e-12, 1.0))))
