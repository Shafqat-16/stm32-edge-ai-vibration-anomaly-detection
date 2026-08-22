"""Software-in-the-loop pipeline: raw window -> features -> classification -> alert state.

This module wires together ``preprocessing``/``feature_extraction`` with a
caller-supplied classifier and reproduces the debounce logic implemented
by the firmware application state machine
(``firmware/src/application.c``), so the full acquire -> DSP -> feature ->
inference -> alert chain can be exercised and validated without any
target hardware. It takes a ``predict_fn`` rather than importing a
concrete model class, so it works equally well with the float
:class:`ml.model.SmallMLP`, the int8 :class:`ml.quantization.QuantizedMLP`,
or a baseline sklearn model -- whatever the caller wants to validate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from simulation.config import (
    CLASS_ANOMALY,
    CLASS_NAMES,
    CLASS_NORMAL,
    CLASS_WARNING,
    SELECTED_FEATURE_NAMES,
)
from simulation.feature_extraction import compute_features, features_to_vector


class PredictFn(Protocol):
    def __call__(self, feature_vector: np.ndarray) -> int: ...


@dataclass
class ClassificationResult:
    predicted_label: int
    predicted_class_name: str
    features: dict[str, float]
    feature_vector: np.ndarray


def classify_window(
    window: np.ndarray,
    sample_rate_hz: float,
    predict_fn: PredictFn,
    feature_names: tuple[str, ...] = SELECTED_FEATURE_NAMES,
) -> ClassificationResult:
    """Run the full DSP + feature + inference chain on one raw window."""
    features = compute_features(window, sample_rate_hz)
    feature_vector = features_to_vector(features, names=feature_names)
    predicted_label = int(predict_fn(feature_vector))
    return ClassificationResult(
        predicted_label=predicted_label,
        predicted_class_name=CLASS_NAMES[predicted_label],
        features=features,
        feature_vector=feature_vector,
    )


@dataclass
class AlertStateMachine:
    """Debounced alert logic matching ``application_state_machine`` in firmware.

    A single noisy classification should not flip the reported alert
    state. ``required_consecutive`` classifications of a class in a row
    are required before the reported state changes, which is the same
    hysteresis strategy implemented by the C application state machine
    (see ``docs/firmware_architecture.md``).
    """

    required_consecutive: int = 3
    current_state: int = CLASS_NORMAL
    _pending_label: int | None = field(default=None, init=False)
    _pending_count: int = field(default=0, init=False)

    def update(self, predicted_label: int) -> int:
        """Feed one new classification result; returns the (possibly unchanged) reported state."""
        if predicted_label == self.current_state:
            self._pending_label = None
            self._pending_count = 0
            return self.current_state

        if predicted_label == self._pending_label:
            self._pending_count += 1
        else:
            self._pending_label = predicted_label
            self._pending_count = 1

        if self._pending_count >= self.required_consecutive:
            self.current_state = predicted_label
            self._pending_label = None
            self._pending_count = 0

        return self.current_state

    def reset(self) -> None:
        self.current_state = CLASS_NORMAL
        self._pending_label = None
        self._pending_count = 0


__all__ = [
    "CLASS_ANOMALY",
    "CLASS_NORMAL",
    "CLASS_WARNING",
    "AlertStateMachine",
    "ClassificationResult",
    "classify_window",
]
