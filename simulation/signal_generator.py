"""Synthetic vibration signal generator.

Generates single-axis vibration windows for three operating conditions:

``NORMAL``
    Stable periodic vibration dominated by a single fundamental frequency,
    small stable harmonic content, low broadband noise.

``WARNING``
    Elevated amplitude and harmonic distortion consistent with developing
    mechanical wear (e.g. early bearing wear, mild misalignment), moderate
    noise, slow frequency drift.

``ANOMALY``
    Irregular vibration with impulsive events (bearing-fault-like
    transients), strong amplitude and frequency variation, high broadband
    noise, and elevated high-order harmonic content.

The three classes are generated from overlapping parameter distributions
(see ``SignalGeneratorConfig``) rather than disjoint fixed thresholds, so a
classifier trained on this data has to learn genuine separating structure
instead of a lookup on a single hand-picked feature. This mirrors real
vibration data, where "WARNING" and "ANOMALY" severity is a continuum, not
a clean boundary.
"""

from __future__ import annotations

import numpy as np

from simulation.config import CLASS_NAMES, SignalGeneratorConfig


def _sample_uniform(rng: np.random.Generator, low_high: tuple[float, float]) -> float:
    low, high = low_high
    return float(rng.uniform(low, high))


def _time_vector(cfg: SignalGeneratorConfig) -> np.ndarray:
    return np.arange(cfg.window_size, dtype=np.float64) / cfg.sample_rate_hz


def _synthesize_harmonics(
    t: np.ndarray,
    base_frequency_hz: float,
    amplitude: float,
    harmonic_ratio: float,
    frequency_jitter: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Fundamental + 2nd/3rd harmonics with slow within-window frequency drift."""
    # A single low-frequency drift term perturbs instantaneous frequency
    # smoothly across the window instead of jumping discontinuously.
    drift = np.sin(2.0 * np.pi * 0.5 * t + rng.uniform(0, 2 * np.pi))
    instantaneous_freq = base_frequency_hz * (1.0 + frequency_jitter * drift)
    dt = t[1] - t[0] if len(t) > 1 else 1.0
    phase = 2.0 * np.pi * np.cumsum(instantaneous_freq) * dt
    phase0 = rng.uniform(0, 2 * np.pi)

    fundamental = amplitude * np.sin(phase + phase0)
    second_harmonic = (amplitude * harmonic_ratio) * np.sin(2.0 * phase + phase0 + rng.uniform(0, 0.5))
    third_harmonic = (amplitude * harmonic_ratio * 0.5) * np.sin(3.0 * phase + phase0 + rng.uniform(0, 0.5))
    return fundamental + second_harmonic + third_harmonic


def _add_impulses(
    signal: np.ndarray,
    sample_rate_hz: float,
    max_impulses: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Superimpose exponentially-decaying impulsive transients (bearing-fault-like)."""
    n_impulses = rng.integers(1, max_impulses + 1)
    n = len(signal)
    out = signal.copy()
    for _ in range(n_impulses):
        center = rng.integers(0, n)
        impulse_amplitude = rng.uniform(1.5, 4.0)
        decay_samples = rng.uniform(0.002, 0.015) * sample_rate_hz
        ring_freq = rng.uniform(200.0, 600.0)
        idx = np.arange(n)
        envelope = np.exp(-np.abs(idx - center) / max(decay_samples, 1e-6))
        # Only apply forward-in-time decay to mimic a physical impulse response.
        envelope = np.where(idx >= center, envelope, envelope * 0.15)
        ringing = np.sin(2.0 * np.pi * ring_freq * idx / sample_rate_hz)
        out = out + impulse_amplitude * envelope * ringing
    return out


def generate_window(label: int, cfg: SignalGeneratorConfig, rng: np.random.Generator) -> np.ndarray:
    """Generate a single vibration window for the given class label.

    Parameters
    ----------
    label:
        One of ``simulation.config.CLASS_NORMAL/WARNING/ANOMALY``.
    cfg:
        Generator configuration (sample rate, window size, per-class
        parameter ranges).
    rng:
        NumPy random generator. Callers own seeding so dataset generation
        stays reproducible end to end.

    Returns
    -------
    np.ndarray
        ``float64`` array of length ``cfg.window_size``.
    """
    class_name = CLASS_NAMES[label]
    t = _time_vector(cfg)

    amplitude = cfg.base_amplitude * _sample_uniform(rng, cfg.amplitude_scale_ranges[class_name])
    harmonic_ratio = _sample_uniform(rng, cfg.harmonic_ratio_ranges[class_name])
    noise_std = _sample_uniform(rng, cfg.noise_std_ranges[class_name])
    freq_jitter = _sample_uniform(rng, cfg.frequency_jitter_ranges[class_name])

    signal = _synthesize_harmonics(
        t=t,
        base_frequency_hz=cfg.base_frequency_hz,
        amplitude=amplitude,
        harmonic_ratio=harmonic_ratio,
        frequency_jitter=freq_jitter,
        rng=rng,
    )

    impulse_roll = rng.uniform(0.0, 1.0)
    if impulse_roll < cfg.impulse_probability[class_name]:
        signal = _add_impulses(
            signal,
            sample_rate_hz=cfg.sample_rate_hz,
            max_impulses=cfg.max_impulses_per_window,
            rng=rng,
        )

    noise = rng.normal(loc=0.0, scale=noise_std, size=cfg.window_size)
    # Small DC offset representative of sensor/ADC bias; the DSP pipeline's
    # DC-removal stage is responsible for removing it.
    dc_offset = rng.uniform(-0.05, 0.05)

    return signal + noise + dc_offset


def generate_batch(
    labels: np.ndarray,
    cfg: SignalGeneratorConfig | None = None,
    random_seed: int | None = None,
) -> np.ndarray:
    """Generate one window per entry in ``labels``.

    Parameters
    ----------
    labels:
        1-D integer array of class labels.
    cfg:
        Generator configuration; defaults to ``SignalGeneratorConfig()``.
    random_seed:
        Overrides ``cfg.random_seed`` when provided, without mutating
        ``cfg``.

    Returns
    -------
    np.ndarray
        Shape ``(len(labels), cfg.window_size)``.
    """
    cfg = cfg or SignalGeneratorConfig()
    seed = cfg.random_seed if random_seed is None else random_seed
    rng = np.random.default_rng(seed)
    windows = np.empty((len(labels), cfg.window_size), dtype=np.float64)
    for i, label in enumerate(labels):
        windows[i] = generate_window(int(label), cfg, rng)
    return windows
