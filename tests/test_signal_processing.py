"""Tests for signal generation and DSP preprocessing."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal as scipy_signal

from simulation.config import (
    CLASS_ANOMALY,
    CLASS_NAMES,
    CLASS_NORMAL,
    CLASS_WARNING,
    SELECTED_FEATURE_NAMES,
    SignalGeneratorConfig,
)
from simulation.feature_extraction import compute_features, features_to_vector
from simulation.preprocessing import (
    apply_hann_window,
    butterworth_highpass,
    compute_fft_magnitude,
    preprocess_window,
    remove_dc,
)
from simulation.signal_generator import generate_batch, generate_window

# ---------------------------------------------------------------------------
# Signal generator
# ---------------------------------------------------------------------------

class TestSignalGenerator:
    def test_generated_window_has_configured_length(self):
        cfg = SignalGeneratorConfig(window_size=256)
        rng = np.random.default_rng(0)
        window = generate_window(CLASS_NORMAL, cfg, rng)
        assert window.shape == (256,)
        assert window.dtype == np.float64

    def test_reproducible_given_same_seed(self):
        cfg = SignalGeneratorConfig(random_seed=123)
        labels = np.array([CLASS_NORMAL, CLASS_WARNING, CLASS_ANOMALY] * 10)
        batch_a = generate_batch(labels, cfg)
        batch_b = generate_batch(labels, cfg)
        np.testing.assert_array_equal(batch_a, batch_b)

    def test_different_seed_changes_output(self):
        cfg = SignalGeneratorConfig()
        labels = np.array([CLASS_NORMAL] * 5)
        batch_a = generate_batch(labels, cfg, random_seed=1)
        batch_b = generate_batch(labels, cfg, random_seed=2)
        assert not np.allclose(batch_a, batch_b)

    def test_severity_ordering_on_average_rms(self):
        """NORMAL < WARNING < ANOMALY in expected RMS, on average over many windows.

        Individual windows may overlap (that overlap is intentional), but
        the *class-conditional average* severity must still be ordered,
        or the dataset would not be learnable at all.
        """
        cfg = SignalGeneratorConfig()
        rng = np.random.default_rng(7)
        mean_rms = {}
        for label in (CLASS_NORMAL, CLASS_WARNING, CLASS_ANOMALY):
            windows = np.array([generate_window(label, cfg, rng) for _ in range(300)])
            mean_rms[label] = np.sqrt(np.mean(windows**2, axis=1)).mean()
        assert mean_rms[CLASS_NORMAL] < mean_rms[CLASS_WARNING] < mean_rms[CLASS_ANOMALY]

    def test_classes_have_realistic_overlap(self):
        """WARNING and ANOMALY RMS ranges must overlap (not be trivially separable)."""
        cfg = SignalGeneratorConfig()
        rng = np.random.default_rng(11)
        warning = np.array([generate_window(CLASS_WARNING, cfg, rng) for _ in range(300)])
        anomaly = np.array([generate_window(CLASS_ANOMALY, cfg, rng) for _ in range(300)])
        warning_rms = np.sqrt(np.mean(warning**2, axis=1))
        anomaly_rms = np.sqrt(np.mean(anomaly**2, axis=1))
        assert warning_rms.max() > anomaly_rms.min(), "expected overlapping RMS ranges between classes"

    def test_all_class_names_generate_without_error(self):
        cfg = SignalGeneratorConfig()
        rng = np.random.default_rng(0)
        for label in range(len(CLASS_NAMES)):
            window = generate_window(label, cfg, rng)
            assert np.all(np.isfinite(window))


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

class TestRemoveDC:
    def test_removes_constant_offset(self):
        signal = np.array([5.0, 5.0, 5.0, 5.0])
        result = remove_dc(signal)
        np.testing.assert_allclose(result, np.zeros(4), atol=1e-10)

    def test_output_mean_is_near_zero(self):
        rng = np.random.default_rng(0)
        signal = rng.normal(loc=3.0, scale=1.0, size=256)
        result = remove_dc(signal)
        assert abs(np.mean(result)) < 1e-10

    def test_empty_input(self):
        result = remove_dc(np.array([]))
        assert result.size == 0


class TestHannWindow:
    def test_output_length_matches_input(self):
        signal = np.ones(256)
        result = apply_hann_window(signal)
        assert result.shape == signal.shape

    def test_edges_are_attenuated(self):
        signal = np.ones(256)
        result = apply_hann_window(signal)
        assert result[0] < 0.01
        assert result[-1] < 0.01
        assert result[128] > 0.9  # center of window near full amplitude

    def test_single_sample(self):
        result = apply_hann_window(np.array([1.0]))
        assert result.shape == (1,)


class TestButterworthHighpass:
    def test_removes_slow_drift(self):
        fs = 2000.0
        t = np.arange(256) / fs
        drift = 0.5 * np.sin(2 * np.pi * 0.5 * t)  # 0.5 Hz slow drift
        tone = np.sin(2 * np.pi * 100 * t)  # 100 Hz signal of interest
        signal = drift + tone
        filtered = butterworth_highpass(signal, fs, cutoff_hz=20.0)
        tone_only_variance = np.var(tone)
        # The high-pass filter should suppress the 0.5 Hz drift, leaving
        # variance close to the 100 Hz tone's own variance (0.5).
        assert abs(np.var(filtered) - tone_only_variance) < 0.1

    def test_short_window_passthrough(self):
        # Too short for filtfilt's default padding: must not raise.
        signal = np.array([1.0, 2.0, 3.0])
        result = butterworth_highpass(signal, sample_rate_hz=2000.0)
        np.testing.assert_array_equal(result, signal)


class TestFFT:
    def test_pure_tone_peak_at_expected_frequency(self):
        fs = 2000.0
        n = 256
        t = np.arange(n) / fs
        freq_hz = 100.0
        signal = np.sin(2 * np.pi * freq_hz * t)
        magnitude, freqs = compute_fft_magnitude(signal, fs)
        peak_freq = freqs[np.argmax(magnitude)]
        assert abs(peak_freq - freq_hz) < (fs / n)  # within one FFT bin

    def test_zero_signal_has_zero_magnitude(self):
        magnitude, _ = compute_fft_magnitude(np.zeros(256), 2000.0)
        np.testing.assert_allclose(magnitude, 0.0, atol=1e-12)

    def test_output_length_is_n_over_2_plus_1(self):
        magnitude, freqs = compute_fft_magnitude(np.zeros(256), 2000.0)
        assert magnitude.shape == (129,)
        assert freqs.shape == (129,)

    def test_frequencies_are_nonnegative_and_increasing(self):
        _, freqs = compute_fft_magnitude(np.zeros(64), 1000.0)
        assert np.all(freqs >= 0)
        assert np.all(np.diff(freqs) > 0)


class TestStreamingFilterMatchesBatchReference:
    """Validate the firmware's causal streaming filter against the Python batch reference.

    The Python reference pipeline high-pass filters each window offline
    with ``scipy.signal.filtfilt`` (zero-phase, needs the whole window in
    memory). The firmware instead runs a single causal biquad
    continuously over the incoming sample stream (state persists across
    windows, so it reaches steady state long before any window boundary,
    unlike a reset-per-window causal filter). This test quantifies the
    resulting difference in extracted features and final classification
    agreement on a long synthetic stream, standing in for the hardware
    validation this repository cannot run directly. The measured
    agreement (>=90%%) is what ``docs/dsp_pipeline.md`` cites.
    """

    def test_streaming_causal_filter_preserves_classification(self):
        from pathlib import Path

        from ml.model import SmallMLP

        model_path = Path("results/models/small_mlp.npz")
        norm_path = Path("results/models/normalization.npz")
        if not model_path.exists() or not norm_path.exists():
            pytest.skip("trained model artifacts not present; run ml.train first")

        model_data = np.load(model_path)
        model = SmallMLP(
            input_dim=int(model_data["input_dim"]),
            hidden_dim=int(model_data["hidden_dim"]),
            num_classes=int(model_data["num_classes"]),
        )
        model.w1, model.b1 = model_data["w1"], model_data["b1"]
        model.w2, model.b2 = model_data["w2"], model_data["b2"]
        norm = np.load(norm_path)
        feature_mean, feature_std = norm["feature_mean"], norm["feature_std"]

        cfg = SignalGeneratorConfig()
        rng = np.random.default_rng(999)
        n_windows = 300
        b, a = scipy_signal.butter(2, 20.0 / (cfg.sample_rate_hz / 2), btype="highpass")

        raw_windows = [generate_window(int(rng.integers(0, 3)), cfg, rng) for _ in range(n_windows)]
        raw_concat = np.concatenate(raw_windows)
        # Single continuous causal pass: state is never reset between windows.
        streaming_filtered = scipy_signal.lfilter(b, a, raw_concat)

        def classify(vector: np.ndarray) -> int:
            normalized = ((vector - feature_mean) / feature_std).astype(np.float32).reshape(1, -1)
            return int(model.predict(normalized)[0])

        agreement_count = 0
        compared = 0
        for i in range(5, n_windows):  # skip the first few windows: filter warm-up
            causal_window = streaming_filtered[i * cfg.window_size:(i + 1) * cfg.window_size]
            batch_window = raw_windows[i]  # goes through remove_dc() + filtfilt() inside compute_features

            causal_vector = features_to_vector(
                compute_features(causal_window, cfg.sample_rate_hz), SELECTED_FEATURE_NAMES
            )
            batch_vector = features_to_vector(
                compute_features(batch_window, cfg.sample_rate_hz), SELECTED_FEATURE_NAMES
            )
            agreement_count += int(classify(causal_vector) == classify(batch_vector))
            compared += 1

        agreement = agreement_count / compared
        assert agreement > 0.9, (
            f"streaming causal filter classification agreement with batch reference was only {agreement:.3f}"
        )


class TestPreprocessWindow:
    def test_full_chain_preserves_length(self):
        cfg = SignalGeneratorConfig()
        rng = np.random.default_rng(0)
        window = generate_window(CLASS_NORMAL, cfg, rng)
        result = preprocess_window(window, cfg.sample_rate_hz)
        assert result.shape == window.shape

    def test_full_chain_handles_constant_signal(self):
        result = preprocess_window(np.full(256, 7.0), 2000.0)
        assert np.all(np.isfinite(result))
