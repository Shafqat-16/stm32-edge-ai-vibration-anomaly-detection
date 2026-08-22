"""Feature extraction: time-domain statistics + frequency-domain energy features.

Every feature below is O(N) or O(N log N) (via the FFT) in the window
size, uses only accumulator arithmetic (sums, sums-of-squares, a single
max-search), and needs no more working memory than the window itself plus
the magnitude spectrum -- the same budget available in
``firmware/src/feature_extraction.c``.

Feature catalogue
------------------
``mean``                    DC level after high-pass filtering (near zero by
                             construction; retained as a sanity feature).
``variance`` / ``std``      Overall vibration energy spread; std is the
                             more directly interpretable (same units as the
                             signal) and variance is its square -- see
                             ``docs/ml_pipeline.md`` for why the final model
                             drops both in favor of ``rms`` alone.
``rms``                     Standard vibration severity metric (ISO 10816
                             uses RMS velocity/acceleration bands); the
                             single strongest amplitude-based indicator of
                             overall severity.
``peak`` / ``peak_to_peak``  Sensitive to short, high-amplitude events
                             (impulsive bearing faults) that RMS, being an
                             average, dilutes.
``crest_factor``             ``peak / rms``. A healthy sinusoid has a crest
                             factor near sqrt(2); impulsive/anomalous
                             signals have a much higher crest factor for
                             the same RMS, making this a strong,
                             amplitude-scale-invariant impulsiveness
                             indicator.
``dominant_frequency_hz``    Tracks fundamental-frequency drift (bearing
                             slip, load changes) independent of amplitude.
``spectral_energy``          Total energy in the magnitude spectrum;
                             complements RMS with a frequency-domain
                             amplitude view.
``band_energy_0..3``         Energy distribution across
                             ``config.FREQUENCY_BANDS_HZ``. Harmonic
                             distortion and impulsive high-frequency
                             content shift energy from the fundamental
                             band into the surrounding bands well before
                             they show up in a broadband metric like RMS.
"""

from __future__ import annotations

import numpy as np

from simulation.config import (
    FEATURE_VECTOR_SIZE,  # noqa: F401  (re-exported for callers)
    FREQUENCY_BANDS_HZ,
    FULL_FEATURE_NAMES,
    SELECTED_FEATURE_NAMES,
)
from simulation.preprocessing import (
    apply_hann_window,
    butterworth_highpass,
    compute_fft_magnitude,
    remove_dc,
)


class InvalidSignalError(ValueError):
    """Raised when a window contains non-finite values (NaN/Inf).

    Mirrors the defensive check the firmware performs before running DSP
    on a buffer: fixed-point/embedded code has no representation for NaN
    that behaves usefully downstream, so invalid samples are rejected at
    the boundary rather than silently propagated into a classification
    decision.
    """


def _validate(window: np.ndarray) -> None:
    if window.ndim != 1:
        raise ValueError(f"expected a 1-D window, got shape {window.shape}")
    if window.size == 0:
        raise ValueError("window must contain at least one sample")
    if not np.all(np.isfinite(window)):
        raise InvalidSignalError("window contains NaN or infinite values")


def _time_domain_features(filtered: np.ndarray) -> dict[str, float]:
    mean = float(np.mean(filtered))
    variance = float(np.var(filtered))
    std = float(np.sqrt(variance))
    rms = float(np.sqrt(np.mean(np.square(filtered))))
    peak = float(np.max(np.abs(filtered)))
    peak_to_peak = float(np.max(filtered) - np.min(filtered))
    crest_factor = float(peak / rms) if rms > 1e-12 else 0.0
    return {
        "mean": mean,
        "variance": variance,
        "std": std,
        "rms": rms,
        "peak": peak,
        "peak_to_peak": peak_to_peak,
        "crest_factor": crest_factor,
    }


def _frequency_domain_features(
    windowed: np.ndarray, sample_rate_hz: float
) -> dict[str, float]:
    magnitude, frequencies_hz = compute_fft_magnitude(windowed, sample_rate_hz)
    power = np.square(magnitude)

    if len(power) > 1:
        # Skip bin 0 (DC) when searching for the dominant frequency: after
        # high-pass filtering it carries no physical information and would
        # otherwise dominate low-noise windows.
        dominant_idx = int(np.argmax(power[1:]) + 1)
    else:
        dominant_idx = 0
    dominant_frequency_hz = float(frequencies_hz[dominant_idx])
    spectral_energy = float(np.sum(power))

    band_energies: dict[str, float] = {}
    for band_index, (low_hz, high_hz) in enumerate(FREQUENCY_BANDS_HZ):
        band_mask = (frequencies_hz >= low_hz) & (frequencies_hz < high_hz)
        band_energies[f"band_energy_{band_index}"] = float(np.sum(power[band_mask]))

    return {
        "dominant_frequency_hz": dominant_frequency_hz,
        "spectral_energy": spectral_energy,
        **band_energies,
    }


def compute_features(
    window: np.ndarray,
    sample_rate_hz: float,
    highpass_cutoff_hz: float = 20.0,
) -> dict[str, float]:
    """Compute the full feature dictionary for one raw window.

    Time-domain statistics are computed on the DC-removed, high-pass
    filtered signal (unwindowed, so amplitude statistics like RMS/peak are
    not distorted by Hann tapering). The Hann window is applied only for
    the FFT-based frequency features, where it controls spectral leakage.

    Raises
    ------
    ValueError
        If ``window`` is empty or not 1-D.
    InvalidSignalError
        If ``window`` contains NaN or infinite values.
    """
    _validate(window)

    filtered = remove_dc(window)
    filtered = butterworth_highpass(filtered, sample_rate_hz, cutoff_hz=highpass_cutoff_hz)

    features = _time_domain_features(filtered)

    windowed = apply_hann_window(filtered)
    features.update(_frequency_domain_features(windowed, sample_rate_hz))

    return features


def features_to_vector(features: dict[str, float], names: tuple[str, ...] = FULL_FEATURE_NAMES) -> np.ndarray:
    """Order a feature dict into a fixed-order ``float32`` vector."""
    return np.array([features[name] for name in names], dtype=np.float32)


def compute_feature_vector(
    window: np.ndarray,
    sample_rate_hz: float,
    names: tuple[str, ...] = SELECTED_FEATURE_NAMES,
    highpass_cutoff_hz: float = 20.0,
) -> np.ndarray:
    """Convenience wrapper: raw window in, ordered selected-feature vector out."""
    features = compute_features(window, sample_rate_hz, highpass_cutoff_hz=highpass_cutoff_hz)
    return features_to_vector(features, names=names)
