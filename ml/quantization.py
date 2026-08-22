"""Post-training int8 quantization for :class:`ml.model.SmallMLP`.

Quantization scheme
--------------------
Per-tensor **symmetric** int8 quantization is used for every tensor
(weights, activations): each tensor gets a single ``float32`` scale and a
zero-point fixed at 0, so a real value ``x`` maps to
``q = round(x / scale)`` clipped to ``[-127, 127]``.

This is a deliberate simplification relative to full TensorFlow Lite
Micro, which typically uses asymmetric (nonzero zero-point) activation
quantization to make better use of the int8 range after a ReLU (whose
output is one-sided). Symmetric quantization gives up a small amount of
that range utilization in exchange for removing zero-point bookkeeping
from every accumulation in the firmware inference loop -- for a network
this small (195 parameters), the accuracy cost of that trade is
negligible (measured in ``results/metrics/quantization_report.json``),
and the firmware code stays a straightforward int8 x int8 -> int32
multiply-accumulate with no zero-point cross terms.

Pipeline
--------
::

    float32 SmallMLP  -->  per-tensor scale computation  -->  int8 weights
                                                            +  int32 biases
                                                            (accumulator-scaled)

Layer 1 accumulates in units of ``input_scale * w1_scale``; the ReLU
output is requantized to int8 at ``hidden_scale`` before layer 2, which
accumulates in units of ``hidden_scale * w2_scale``. The final
classification only needs ``argmax`` of the (positively scaled) layer-2
accumulator, so the output layer is never requantized -- there is no
loss from skipping that step, since a positive common scale factor does
not change which class has the largest value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ml.model import SmallMLP

INT8_QMAX = 127


def compute_symmetric_scale(x: np.ndarray) -> float:
    """Largest-magnitude-based scale for symmetric int8 quantization."""
    max_abs = float(np.max(np.abs(x))) if x.size else 0.0
    return max(max_abs, 1e-8) / INT8_QMAX


def quantize_symmetric(x: np.ndarray, scale: float) -> np.ndarray:
    q = np.round(x / scale)
    q = np.clip(q, -INT8_QMAX, INT8_QMAX)
    return q.astype(np.int8)


def dequantize(q: np.ndarray, scale: float) -> np.ndarray:
    return q.astype(np.float32) * scale


@dataclass
class QuantizedMLP:
    """Frozen int8 representation of a trained :class:`SmallMLP`.

    Every field here has a one-to-one counterpart in the exported C
    header (see ``ml/export_tflite.py`` and
    ``firmware/include/model_data.h``), so this class is also the
    reference implementation ``firmware/src/inference.c`` is written
    against.
    """

    w1_q: np.ndarray  # int8, shape [hidden_dim, input_dim]
    w1_scale: float
    b1_q: np.ndarray  # int32, shape [hidden_dim], units of input_scale * w1_scale
    input_scale: float
    hidden_scale: float
    w2_q: np.ndarray  # int8, shape [num_classes, hidden_dim]
    w2_scale: float
    b2_q: np.ndarray  # int32, shape [num_classes], units of hidden_scale * w2_scale
    feature_mean: np.ndarray
    feature_std: np.ndarray
    feature_names: tuple[str, ...]

    def quantize_input(self, normalized_features: np.ndarray) -> np.ndarray:
        return quantize_symmetric(normalized_features, self.input_scale)

    def forward_int8(self, normalized_features: np.ndarray) -> tuple[int, np.ndarray]:
        """Run the fixed-point forward pass on one already-normalized feature vector.

        Returns ``(predicted_label, layer2_accumulator)``. Every operation
        here uses only integer arithmetic except the two rescale
        multiplications between layers, which is exactly the
        ``int32 accumulator * float32 combined-scale`` pattern CMSIS-DSP
        and TFLite Micro both use for int8 layers on Cortex-M.
        """
        x_q = self.quantize_input(normalized_features).astype(np.int32)

        acc1 = self.w1_q.astype(np.int32) @ x_q + self.b1_q
        hidden_float = acc1.astype(np.float32) * (self.input_scale * self.w1_scale)
        hidden_relu = np.maximum(hidden_float, 0.0)
        hidden_q = quantize_symmetric(hidden_relu, self.hidden_scale).astype(np.int32)

        acc2 = self.w2_q.astype(np.int32) @ hidden_q + self.b2_q
        predicted_label = int(np.argmax(acc2))
        return predicted_label, acc2

    def predict(self, normalized_feature_batch: np.ndarray) -> np.ndarray:
        return np.array([self.forward_int8(row)[0] for row in normalized_feature_batch])


def quantize_mlp(
    model: SmallMLP,
    x_train_normalized: np.ndarray,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    feature_names: tuple[str, ...],
) -> QuantizedMLP:
    """Quantize a trained :class:`SmallMLP` using activation ranges observed on the training set."""
    input_scale = compute_symmetric_scale(x_train_normalized)

    w1_scale = compute_symmetric_scale(model.w1)
    w1_q = quantize_symmetric(model.w1, w1_scale)
    b1_q = np.round(model.b1 / (input_scale * w1_scale)).astype(np.int32)

    hidden_activations, _ = model.forward(x_train_normalized)
    hidden_scale = compute_symmetric_scale(hidden_activations)

    w2_scale = compute_symmetric_scale(model.w2)
    w2_q = quantize_symmetric(model.w2, w2_scale)
    b2_q = np.round(model.b2 / (hidden_scale * w2_scale)).astype(np.int32)

    return QuantizedMLP(
        w1_q=w1_q,
        w1_scale=w1_scale,
        b1_q=b1_q,
        input_scale=input_scale,
        hidden_scale=hidden_scale,
        w2_q=w2_q,
        w2_scale=w2_scale,
        b2_q=b2_q,
        feature_mean=feature_mean.astype(np.float32),
        feature_std=feature_std.astype(np.float32),
        feature_names=feature_names,
    )
