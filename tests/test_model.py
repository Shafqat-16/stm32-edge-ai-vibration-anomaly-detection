"""Tests for candidate models, quantization, and the classification/alert pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from ml.model import DecisionTreeModel, LogisticRegressionModel, SmallMLP, softmax
from ml.quantization import (
    compute_symmetric_scale,
    dequantize,
    quantize_mlp,
    quantize_symmetric,
)
from simulation.config import CLASS_ANOMALY, CLASS_NORMAL, CLASS_WARNING
from simulation.inference import AlertStateMachine, classify_window
from simulation.signal_generator import SignalGeneratorConfig, generate_window


def _make_linearly_separable_data(n_per_class: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    centers = np.array([[-3.0, -3.0], [0.0, 0.0], [3.0, 3.0]])
    x = np.concatenate([centers[c] + rng.normal(scale=0.3, size=(n_per_class, 2)) for c in range(3)])
    y = np.concatenate([np.full(n_per_class, c) for c in range(3)])
    return x.astype(np.float32), y.astype(np.int64)


class TestSoftmax:
    def test_rows_sum_to_one(self):
        logits = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
        probs = softmax(logits)
        np.testing.assert_allclose(probs.sum(axis=1), [1.0, 1.0], atol=1e-6)

    def test_is_shift_invariant(self):
        logits = np.array([[1.0, 2.0, 3.0]])
        np.testing.assert_allclose(softmax(logits), softmax(logits + 100.0), atol=1e-6)


class TestSmallMLP:
    def test_forward_shapes(self):
        model = SmallMLP(input_dim=8, hidden_dim=16, num_classes=3)
        x = np.zeros((5, 8), dtype=np.float32)
        hidden, logits = model.forward(x)
        assert hidden.shape == (5, 16)
        assert logits.shape == (5, 3)

    def test_training_reduces_loss_on_separable_data(self):
        x, y = _make_linearly_separable_data()
        model = SmallMLP(input_dim=2, hidden_dim=8, num_classes=3, random_seed=0)
        history = model.fit(x, y, epochs=150, learning_rate=0.2)
        assert history[-1]["train_loss"] < history[0]["train_loss"]
        assert history[-1]["train_accuracy"] > 0.95

    def test_predict_matches_argmax_of_forward(self):
        model = SmallMLP(input_dim=8, hidden_dim=16, num_classes=3)
        x = np.random.default_rng(0).normal(size=(10, 8)).astype(np.float32)
        _, logits = model.forward(x)
        np.testing.assert_array_equal(model.predict(x), np.argmax(logits, axis=1))

    def test_parameter_accounting(self):
        model = SmallMLP(input_dim=8, hidden_dim=16, num_classes=3)
        assert model.approximate_parameter_count() == 8 * 16 + 16 + 16 * 3 + 3

    def test_zero_input_does_not_produce_nan(self):
        model = SmallMLP(input_dim=8, hidden_dim=16, num_classes=3)
        prediction = model.predict(np.zeros((1, 8), dtype=np.float32))
        assert prediction.shape == (1,)
        assert np.isfinite(prediction).all()

    def test_extreme_input_does_not_overflow(self):
        model = SmallMLP(input_dim=8, hidden_dim=16, num_classes=3)
        x = np.full((1, 8), 1e6, dtype=np.float32)
        _, logits = model.forward(x)
        assert np.all(np.isfinite(logits))


class TestBaselineModels:
    def test_logistic_regression_fits_separable_data(self):
        x, y = _make_linearly_separable_data()
        model = LogisticRegressionModel(num_classes=3)
        model.fit(x, y)
        assert np.mean(model.predict(x) == y) > 0.95

    def test_decision_tree_fits_separable_data(self):
        x, y = _make_linearly_separable_data()
        model = DecisionTreeModel(num_classes=3, max_depth=4)
        model.fit(x, y)
        assert np.mean(model.predict(x) == y) > 0.95

    def test_parameter_byte_estimates_are_positive(self):
        x, y = _make_linearly_separable_data()
        logistic = LogisticRegressionModel(num_classes=3)
        logistic.fit(x, y)
        tree = DecisionTreeModel(num_classes=3)
        tree.fit(x, y)
        assert logistic.approximate_parameter_bytes() > 0
        assert tree.approximate_parameter_bytes() > 0


class TestQuantization:
    def test_symmetric_scale_uses_max_abs(self):
        x = np.array([-2.0, 1.0, 5.0])
        scale = compute_symmetric_scale(x)
        assert scale == pytest.approx(5.0 / 127)

    def test_quantize_dequantize_roundtrip_error_is_small(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=1000).astype(np.float32)
        scale = compute_symmetric_scale(x)
        q = quantize_symmetric(x, scale)
        recovered = dequantize(q, scale)
        assert np.max(np.abs(recovered - x)) < scale  # within one quantization step

    def test_quantized_values_are_int8_range(self):
        x = np.array([100.0, -100.0, 0.0])
        scale = compute_symmetric_scale(x)
        q = quantize_symmetric(x, scale)
        assert q.dtype == np.int8
        assert np.all(q >= -127) and np.all(q <= 127)

    def test_quantize_mlp_predictions_closely_match_float_model(self):
        x, y = _make_linearly_separable_data(n_per_class=60)
        model = SmallMLP(input_dim=2, hidden_dim=8, num_classes=3, random_seed=1)
        model.fit(x, y, epochs=150, learning_rate=0.2)

        feature_mean = x.mean(axis=0)
        feature_std = x.std(axis=0)
        quantized = quantize_mlp(
            model, x, feature_mean=feature_mean, feature_std=feature_std, feature_names=("f0", "f1")
        )

        float_predictions = model.predict(x)
        quantized_predictions = quantized.predict(x)
        agreement = np.mean(float_predictions == quantized_predictions)
        assert agreement > 0.95

    def test_forward_int8_is_deterministic(self):
        x, y = _make_linearly_separable_data(n_per_class=20)
        model = SmallMLP(input_dim=2, hidden_dim=8, num_classes=3, random_seed=2)
        model.fit(x, y, epochs=50)
        quantized = quantize_mlp(model, x, x.mean(axis=0), x.std(axis=0), ("f0", "f1"))
        pred_a, acc_a = quantized.forward_int8(x[0])
        pred_b, acc_b = quantized.forward_int8(x[0])
        assert pred_a == pred_b
        np.testing.assert_array_equal(acc_a, acc_b)


class TestClassifyWindowPipeline:
    def test_classify_window_returns_consistent_result(self):
        cfg = SignalGeneratorConfig()
        rng = np.random.default_rng(0)
        window = generate_window(CLASS_NORMAL, cfg, rng)

        def always_normal(_feature_vector: np.ndarray) -> int:
            return CLASS_NORMAL

        result = classify_window(window, cfg.sample_rate_hz, always_normal)
        assert result.predicted_label == CLASS_NORMAL
        assert result.predicted_class_name == "NORMAL"
        assert result.feature_vector.ndim == 1


class TestAlertStateMachine:
    def test_single_transient_misclassification_does_not_trigger_alert(self):
        sm = AlertStateMachine(required_consecutive=3)
        sm.update(CLASS_ANOMALY)
        sm.update(CLASS_NORMAL)
        assert sm.current_state == CLASS_NORMAL

    def test_consecutive_anomalies_trigger_alert(self):
        sm = AlertStateMachine(required_consecutive=3)
        sm.update(CLASS_ANOMALY)
        sm.update(CLASS_ANOMALY)
        state = sm.update(CLASS_ANOMALY)
        assert state == CLASS_ANOMALY

    def test_reset_returns_to_normal(self):
        sm = AlertStateMachine(required_consecutive=2)
        sm.update(CLASS_WARNING)
        sm.update(CLASS_WARNING)
        assert sm.current_state == CLASS_WARNING
        sm.reset()
        assert sm.current_state == CLASS_NORMAL

    def test_interrupted_streak_does_not_accumulate(self):
        sm = AlertStateMachine(required_consecutive=3)
        sm.update(CLASS_ANOMALY)
        sm.update(CLASS_WARNING)  # different class breaks the streak
        sm.update(CLASS_ANOMALY)
        assert sm.current_state == CLASS_NORMAL  # only 1 consecutive ANOMALY so far
