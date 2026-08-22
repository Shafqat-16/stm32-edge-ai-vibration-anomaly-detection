"""Tests for feature extraction, including defensive/edge-case handling."""

from __future__ import annotations

import numpy as np
import pytest

from simulation.config import FULL_FEATURE_NAMES, SELECTED_FEATURE_NAMES
from simulation.feature_extraction import (
    InvalidSignalError,
    compute_feature_vector,
    compute_features,
    features_to_vector,
)

SAMPLE_RATE_HZ = 2000.0


class TestTimeDomainFeatures:
    def test_rms_of_known_sine_amplitude(self):
        fs = SAMPLE_RATE_HZ
        t = np.arange(256) / fs
        amplitude = 2.0
        signal = amplitude * np.sin(2 * np.pi * 50 * t)
        features = compute_features(signal, fs)
        # RMS of a pure sine of amplitude A is A / sqrt(2).
        assert features["rms"] == pytest.approx(amplitude / np.sqrt(2), rel=0.05)

    def test_variance_equals_std_squared(self):
        rng = np.random.default_rng(0)
        signal = rng.normal(size=256)
        features = compute_features(signal, SAMPLE_RATE_HZ)
        assert features["variance"] == pytest.approx(features["std"] ** 2, rel=1e-5)

    def test_peak_to_peak_of_known_signal(self):
        t = np.arange(256) / SAMPLE_RATE_HZ
        signal = 3.0 * np.sin(2 * np.pi * 50 * t)
        features = compute_features(signal, SAMPLE_RATE_HZ)
        assert features["peak_to_peak"] == pytest.approx(6.0, rel=0.05)

    def test_crest_factor_of_sine_near_sqrt2(self):
        # 256 samples at 50 Hz / 2000 Hz does not divide into a whole
        # number of cycles, and the high-pass filter has a short edge
        # transient, so this is bounded at ~12% rather than the ~1%
        # tolerance an idealized continuous sine would allow.
        t = np.arange(256) / SAMPLE_RATE_HZ
        signal = np.sin(2 * np.pi * 50 * t)
        features = compute_features(signal, SAMPLE_RATE_HZ)
        assert features["crest_factor"] == pytest.approx(np.sqrt(2), rel=0.12)

    def test_crest_factor_is_higher_for_impulsive_signal(self):
        t = np.arange(256) / SAMPLE_RATE_HZ
        sine = np.sin(2 * np.pi * 50 * t)
        impulsive = sine.copy()
        impulsive[10] += 8.0  # one large spike, same overall energy contribution is small
        sine_features = compute_features(sine, SAMPLE_RATE_HZ)
        impulsive_features = compute_features(impulsive, SAMPLE_RATE_HZ)
        assert impulsive_features["crest_factor"] > sine_features["crest_factor"]

    def test_zero_signal_gives_zero_crest_factor_not_nan(self):
        features = compute_features(np.zeros(256), SAMPLE_RATE_HZ)
        assert features["crest_factor"] == 0.0
        assert np.isfinite(features["crest_factor"])

    def test_constant_signal_has_zero_variance_after_dc_removal(self):
        features = compute_features(np.full(256, 42.0), SAMPLE_RATE_HZ)
        assert features["std"] == pytest.approx(0.0, abs=1e-6)


class TestFrequencyDomainFeatures:
    def test_dominant_frequency_matches_known_tone(self):
        fs = SAMPLE_RATE_HZ
        t = np.arange(256) / fs
        signal = np.sin(2 * np.pi * 100 * t)
        features = compute_features(signal, fs)
        assert abs(features["dominant_frequency_hz"] - 100.0) < (fs / 256) * 2

    def test_spectral_energy_increases_with_amplitude(self):
        t = np.arange(256) / SAMPLE_RATE_HZ
        low = compute_features(1.0 * np.sin(2 * np.pi * 50 * t), SAMPLE_RATE_HZ)
        high = compute_features(3.0 * np.sin(2 * np.pi * 50 * t), SAMPLE_RATE_HZ)
        assert high["spectral_energy"] > low["spectral_energy"]

    def test_band_energies_sum_close_to_total_for_narrowband_signal(self):
        t = np.arange(256) / SAMPLE_RATE_HZ
        signal = np.sin(2 * np.pi * 50 * t)
        features = compute_features(signal, SAMPLE_RATE_HZ)
        band_total = sum(v for k, v in features.items() if k.startswith("band_energy_"))
        assert band_total <= features["spectral_energy"] * 1.01


class TestFeatureVectorAssembly:
    def test_full_feature_vector_has_expected_names_and_length(self):
        features = compute_features(np.random.default_rng(0).normal(size=256), SAMPLE_RATE_HZ)
        assert set(features.keys()) == set(FULL_FEATURE_NAMES)
        vector = features_to_vector(features)
        assert vector.shape == (len(FULL_FEATURE_NAMES),)
        assert vector.dtype == np.float32

    def test_selected_feature_vector_matches_deployed_size(self):
        signal = np.random.default_rng(0).normal(size=256)
        vector = compute_feature_vector(signal, SAMPLE_RATE_HZ)
        assert vector.shape == (len(SELECTED_FEATURE_NAMES),)


class TestDefensiveValidation:
    def test_rejects_nan_input(self):
        signal = np.full(256, np.nan)
        with pytest.raises(InvalidSignalError):
            compute_features(signal, SAMPLE_RATE_HZ)

    def test_rejects_infinite_input(self):
        signal = np.full(256, np.inf)
        with pytest.raises(InvalidSignalError):
            compute_features(signal, SAMPLE_RATE_HZ)

    def test_rejects_partial_nan(self):
        signal = np.zeros(256)
        signal[100] = np.nan
        with pytest.raises(InvalidSignalError):
            compute_features(signal, SAMPLE_RATE_HZ)

    def test_rejects_empty_window(self):
        with pytest.raises(ValueError):
            compute_features(np.array([]), SAMPLE_RATE_HZ)

    def test_rejects_2d_input(self):
        with pytest.raises(ValueError):
            compute_features(np.zeros((4, 4)), SAMPLE_RATE_HZ)

    def test_handles_extreme_amplitude_without_overflow(self):
        signal = np.full(256, 1.0)
        signal[0] = 1e30
        features = compute_features(signal, SAMPLE_RATE_HZ)
        assert np.isfinite(features["rms"])
        assert np.isfinite(features["peak"])

    def test_handles_short_signal(self):
        signal = np.array([1.0, -1.0, 1.0, -1.0])
        features = compute_features(signal, SAMPLE_RATE_HZ)
        assert np.isfinite(features["rms"])
        assert np.isfinite(features["dominant_frequency_hz"])

    def test_handles_single_sample(self):
        features = compute_features(np.array([1.0]), SAMPLE_RATE_HZ)
        assert features["peak_to_peak"] == 0.0
